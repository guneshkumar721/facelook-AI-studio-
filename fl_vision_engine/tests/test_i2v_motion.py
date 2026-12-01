"""
Verification Suite for FaceLook Image-to-Video Motion, Anti-Zoom-Only Gate, & Optional GPU Diffusers Worker.
Tests:
1. Minar-e-Pakistan reference image -> FL-MicroNet I2V generates genuine non-affine frames and passes I2V QC
2. Pure Ken Burns zoom/pan MP4 and static repeated-frame MP4 are rejected by inspect_video_quality(mode="image2video")
3. Worker /api/v1/health exposes i2v_backends & honest neural_i2v_ready=False when GPU Diffusers weights are absent
4. Optional diffusers_i2v backend fails closed cleanly when torch/diffusers/CUDA are not installed
"""

import json
import os
import subprocess
import tempfile
import threading
import unittest
import urllib.request

from fl_vision.engines.cinema_engine import inspect_video_quality
from fl_vision.engines.diffusers_i2v import generate_diffusers_i2v, probe_diffusers_i2v_status
from fl_vision.engines.micro_infer import run_learned_micro_inference
from fl_vision.model.fl_micro_net import write_ppm_rgb
from fl_vision.worker.server import WorkerRuntimeState, create_stdlib_server


REPO_CKPT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "checkpoints"))
TRAINED_CKPT = os.path.join(REPO_CKPT_DIR, "fl_micronet_v1.0.0.flckpt.json")


def _write_minar_reference_ppm(path: str, w: int = 128, h: int = 72) -> None:
    pixels = [0.0] * (w * h * 3)
    for y in range(h):
        ny = y / float(h - 1)
        for x in range(w):
            nx = x / float(w - 1)
            idx = (y * w + x) * 3
            # Centered Minar-e-Pakistan marble spire silhouette
            half_tower_w = 0.015 + max(0.0, (ny - 0.14)) * 0.08
            in_tower = (0.14 <= ny <= 0.62) and (abs(nx - 0.5) <= half_tower_w)
            in_base = (0.60 <= ny <= 0.72) and (abs(nx - 0.5) <= 0.12)
            if in_tower or in_base:
                pixels[idx], pixels[idx + 1], pixels[idx + 2] = 0.94, 0.93, 0.91
            elif ny < 0.52:
                # Blue sky + white cloud patch on left
                in_cloud = (0.12 <= nx <= 0.34 and 0.14 <= ny <= 0.28)
                if in_cloud:
                    pixels[idx], pixels[idx + 1], pixels[idx + 2] = 0.95, 0.97, 0.99
                else:
                    pixels[idx], pixels[idx + 1], pixels[idx + 2] = 0.25 + 0.35 * ny, 0.55 + 0.25 * ny, 0.92
            elif ny > 0.76 and 0.22 <= nx <= 0.78:
                # Foreground reflecting pool water
                pixels[idx], pixels[idx + 1], pixels[idx + 2] = 0.18, 0.48, 0.78
            else:
                # Green park trees & lawns
                pixels[idx], pixels[idx + 1], pixels[idx + 2] = 0.15, 0.58 - 0.15 * ny, 0.20
    write_ppm_rgb(path, w, h, pixels)


class TestI2vMotionVerification(unittest.TestCase):
    def test_minar_reference_micronet_i2v_passes_non_affine_qc(self):
        with tempfile.TemporaryDirectory() as tmp:
            ref_ppm = os.path.join(tmp, "minar.ppm")
            _write_minar_reference_ppm(ref_ppm)
            out_mp4 = os.path.join(tmp, "minar_i2v.mp4")

            res = run_learned_micro_inference(
                checkpoint_path=TRAINED_CKPT,
                prompt="Clouds drifting behind Minar-e-Pakistan, park foliage swaying and pool water shimmering.",
                output_mp4_path=out_mp4,
                duration_sec=2,
                fps=24,
                export_width=480,
                export_height=270,
                ref_image_path=ref_ppm,
                camera_preset="dolly_movement",
                color_grade="golden_hour",
            )
            self.assertTrue(res.mp4_valid)
            self.assertIsNotNone(res.qc_report)
            qc = res.qc_report
            self.assertTrue(qc.passed, qc.findings)
            self.assertEqual(qc.duplicate_frame_count, 0)
            self.assertEqual(qc.engine_kind, "neural_micronet_cpu")
            self.assertGreaterEqual(qc.mean_frame_delta, 0.004)
            self.assertGreaterEqual(qc.non_affine_motion_score, 0.020)
            self.assertGreater(qc.subject_identity_score, 0.40)

    def test_i2v_qc_rejects_ken_burns_zoom_only_and_static_mp4(self):
        with tempfile.TemporaryDirectory() as tmp:
            ref_ppm = os.path.join(tmp, "minar.ppm")
            _write_minar_reference_ppm(ref_ppm, w=320, h=180)

            # 1. Ken Burns zoom-only video using ffmpeg zoompan
            zoom_mp4 = os.path.join(tmp, "zoom_only.mp4")
            subprocess.run(
                [
                    "ffmpeg", "-y", "-i", ref_ppm,
                    "-vf", "zoompan=z='min(zoom+0.0025,1.12)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d=48:s=320x180:fps=24",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", zoom_mp4,
                ],
                capture_output=True, check=True,
            )
            qc_zoom = inspect_video_quality(zoom_mp4, native_width=320, native_height=180, mode="image2video")
            self.assertFalse(
                qc_zoom.passed,
                f"Pure Ken Burns zoompan must be rejected by I2V QC (non_affine={qc_zoom.non_affine_motion_score})",
            )
            self.assertTrue(any("zoom" in f.lower() for f in qc_zoom.findings))

            # 2. Static frozen reference video
            static_mp4 = os.path.join(tmp, "static_ref.mp4")
            subprocess.run(
                [
                    "ffmpeg", "-y", "-loop", "1", "-i", ref_ppm,
                    "-t", "2", "-r", "24", "-c:v", "libx264", "-pix_fmt", "yuv420p", static_mp4,
                ],
                capture_output=True, check=True,
            )
            qc_static = inspect_video_quality(static_mp4, native_width=320, native_height=180, mode="image2video")
            self.assertFalse(qc_static.passed)
            self.assertGreater(qc_static.duplicate_frame_ratio, 0.25)

    def test_worker_health_and_diffusers_fail_closed_without_gpu(self):
        status = probe_diffusers_i2v_status()
        self.assertFalse(status["ready"])
        with self.assertRaises((RuntimeError, FileNotFoundError)):
            generate_diffusers_i2v("/nonexistent/minar.png", "prompt", "/tmp/out.mp4")

        with tempfile.TemporaryDirectory() as tmp:
            state = WorkerRuntimeState(
                storage_dir=os.path.join(tmp, "storage"),
                checkpoint_dir=REPO_CKPT_DIR,
                expected_token="i2v-token",
            )
            server = create_stdlib_server("127.0.0.1", 0, state)
            port = server.server_address[1]
            threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/v1/health",
                    headers={"Authorization": "Bearer i2v-token"},
                )
                with urllib.request.urlopen(req) as resp:
                    health = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(health["active_i2v_engine"], "fl-micronet-1.0-cpu")
                self.assertFalse(health["neural_i2v_ready"])
                backend_ids = {b["id"] for b in health["i2v_backends"]}
                self.assertEqual(backend_ids, {"fl-micronet-1.0-cpu", "fl-dit-1.0-gpu", "diffusers-i2v"})
            finally:
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
