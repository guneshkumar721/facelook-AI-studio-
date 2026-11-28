"""
Round 3 Verification Suite: FL-Cinema Engine
Tests:
1. Honest resolution gating (480p CPU allowed; 720p/1080p/1440p/2160p 4K strictly locked without trained DiT + GPU VRAM)
2. All 10 cinematic camera presets and unique non-duplicate temporal phases at 24/25/30/60 FPS
3. Pure-Python multi-layer cinematic audio mixer (voice + ambient + music pad + soft limiter)
4. End-to-end 24 FPS cinematic inference with color grading, AAC audio muxing, and QC report
5. Pre-export QC duplicate-frame detector catches frozen/duplicated frame videos honestly
6. Worker server enforces resolution lock, returns supported_resolutions/FPS, and serves /qc endpoint
"""

import json
import os
import subprocess
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
import wave

from fl_vision.engines.cinema_engine import (
    CINEMATIC_CAMERAS,
    SUPPORTED_FPS,
    get_supported_resolutions,
    inspect_video_quality,
    mix_cinematic_audio_wav,
    warp_temporal_phase,
)
from fl_vision.engines.micro_infer import run_learned_micro_inference
from fl_vision.worker.server import WorkerRuntimeState, create_stdlib_server


REPO_CKPT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "checkpoints"))
TRAINED_CKPT = os.path.join(REPO_CKPT_DIR, "fl_micronet_v1.0.0.flckpt.json")


class TestRound3CinemaEngine(unittest.TestCase):
    def test_resolution_gating_never_falsely_enables_4k_on_cpu(self):
        cpu_specs = get_supported_resolutions(has_trained_dit=False, gpu_available=False, vram_mb=0)
        by_id = {s["id"]: s for s in cpu_specs}
        self.assertTrue(by_id["480p"]["supported"])
        for locked in ("720p", "1080p", "1440p", "2160p"):
            self.assertFalse(by_id[locked]["supported"], f"{locked} must be locked on CPU")

        mid_gpu = get_supported_resolutions(has_trained_dit=True, gpu_available=True, vram_mb=8192)
        by_mid = {s["id"]: s for s in mid_gpu}
        self.assertTrue(by_mid["720p"]["supported"])
        self.assertFalse(by_mid["1080p"]["supported"])
        self.assertFalse(by_mid["2160p"]["supported"])

        hi_gpu = get_supported_resolutions(has_trained_dit=True, gpu_available=True, vram_mb=24576)
        self.assertTrue(all(s["supported"] for s in hi_gpu))

    def test_all_10_cinematic_cameras_and_non_duplicate_phases(self):
        expected_cameras = {
            "wide_angle", "close_up", "medium_shot", "aerial_shot", "tracking_shot",
            "dolly_movement", "pan_and_tilt", "slow_motion", "cinematic_zoom", "depth_of_field",
        }
        self.assertEqual(set(CINEMATIC_CAMERAS.keys()), expected_cameras)
        self.assertEqual(SUPPORTED_FPS, (24, 25, 30, 60))

        for fps in SUPPORTED_FPS:
            phases = [warp_temporal_phase(i, fps * 2, "slow_motion") for i in range(fps * 2)]
            # Strict monotonicity -> no duplicate temporal phase frames
            for a, b in zip(phases, phases[1:]):
                self.assertLess(a, b)

    def test_cinematic_audio_mixer_produces_valid_wav(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_wav = os.path.join(tmp, "mix.wav")
            mix_cinematic_audio_wav(
                output_wav=out_wav,
                duration_sec=2.0,
                ambient_kind="mountain_wind",
                music_mood="ambient_cinema",
                sample_rate=16000,
            )
            self.assertTrue(os.path.exists(out_wav))
            with wave.open(out_wav, "rb") as wf:
                self.assertEqual(wf.getnchannels(), 1)
                self.assertEqual(wf.getframerate(), 16000)
                self.assertGreaterEqual(wf.getnframes(), 31900)

    def test_learned_24fps_cinematic_inference_and_honest_qc_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_mp4 = os.path.join(tmp, "cinema_24fps.mp4")
            res = run_learned_micro_inference(
                checkpoint_path=TRAINED_CKPT,
                prompt="Snowy mountain sunrise with cyan mist",
                output_mp4_path=out_mp4,
                duration_sec=2,
                fps=24,
                export_width=480,
                export_height=270,
                camera_preset="tracking_shot",
                color_grade="teal_orange",
                include_cinematic_audio=True,
                ambient_kind="mountain_wind",
                music_mood="ambient_cinema",
            )
            self.assertTrue(res.mp4_valid)
            self.assertEqual(res.fps, 24)
            self.assertEqual(res.frame_count, 48)
            self.assertIsNotNone(res.qc_report)
            qc = res.qc_report
            self.assertTrue(qc.passed)
            self.assertEqual(qc.codec, "h264")
            self.assertTrue(qc.audio_present)
            self.assertEqual(qc.duplicate_frame_count, 0)
            self.assertTrue(qc.is_upscaled_output)
            self.assertEqual(qc.native_model_resolution, "32x32")
            self.assertTrue(any("upscaled" in f.lower() for f in qc.findings))

    def test_qc_inspector_flags_duplicate_static_frames(self):
        with tempfile.TemporaryDirectory() as tmp:
            static_mp4 = os.path.join(tmp, "frozen.mp4")
            subprocess.run(
                [
                    "ffmpeg", "-y", "-f", "lavfi", "-i", "color=c=#112233:s=128x128:r=24:d=1",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", static_mp4,
                ],
                capture_output=True, check=True,
            )
            qc = inspect_video_quality(static_mp4, native_width=128, native_height=128)
            self.assertFalse(qc.passed)
            self.assertGreater(qc.duplicate_frame_ratio, 0.25)
            self.assertTrue(any("duplicate" in f.lower() for f in qc.findings))

    def test_worker_server_gates_4k_and_exposes_qc_endpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = WorkerRuntimeState(
                storage_dir=os.path.join(tmp, "storage"),
                checkpoint_dir=REPO_CKPT_DIR,
                expected_token="round3-token",
            )
            server = create_stdlib_server("127.0.0.1", 0, state)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{port}"
            headers = {"Authorization": "Bearer round3-token", "Content-Type": "application/json"}

            try:
                with urllib.request.urlopen(urllib.request.Request(f"{base}/api/v1/health", headers=headers)) as resp:
                    health = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(health["supported_fps"], [24, 25, 30, 60])
                res_map = {r["id"]: r["supported"] for r in health["supported_resolutions"]}
                self.assertTrue(res_map["480p"])
                self.assertFalse(res_map["2160p"])

                submit_body = json.dumps({
                    "project_id": "proj_cinema_qc",
                    "title": "Cinema QC",
                    "prompt": "Golden dawn light over desert dunes",
                    "mode": "text2video",
                    "target_minutes": 1,
                    "scene_duration_sec": 4,
                    "scenes": [
                        {
                            "scene_id": "sc_c1",
                            "title": "Dune Reveal",
                            "visual_prompt": "Golden dawn light over desert dunes",
                            "camera_motion": "aerial_shot",
                            "duration_sec": 2,
                        }
                    ],
                }).encode("utf-8")
                urllib.request.urlopen(
                    urllib.request.Request(f"{base}/api/v1/projects/submit", data=submit_body, headers=headers, method="POST")
                ).read()

                # Attempt 4K 2160p on CPU worker -> rejected 400
                bad_start = json.dumps({"project_id": "proj_cinema_qc", "width": 3840, "height": 2160, "fps": 24}).encode("utf-8")
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(
                        urllib.request.Request(f"{base}/api/v1/jobs/start", data=bad_start, headers=headers, method="POST")
                    )
                self.assertEqual(ctx.exception.code, 400)

                # Valid 480p 24fps job -> completes with QC report
                ok_start = json.dumps({
                    "project_id": "proj_cinema_qc",
                    "width": 480,
                    "height": 270,
                    "fps": 24,
                    "camera_preset": "aerial_shot",
                    "color_grade": "golden_hour",
                    "ambient_kind": "desert_breeze",
                    "music_mood": "ambient_cinema",
                }).encode("utf-8")
                with urllib.request.urlopen(
                    urllib.request.Request(f"{base}/api/v1/jobs/start", data=ok_start, headers=headers, method="POST")
                ) as resp:
                    job = json.loads(resp.read().decode("utf-8"))
                job_id = job["job_id"]

                for _ in range(200):
                    with urllib.request.urlopen(urllib.request.Request(f"{base}/api/v1/jobs/{job_id}", headers=headers)) as resp:
                        jstate = json.loads(resp.read().decode("utf-8"))
                    if jstate["status"] in ("completed", "failed"):
                        break
                    time.sleep(0.1)
                self.assertEqual(jstate["status"], "completed")
                self.assertIn("qc_report", jstate)
                self.assertTrue(jstate["qc_report"]["audio_present"])

                with urllib.request.urlopen(urllib.request.Request(f"{base}/api/v1/exports/proj_cinema_qc/qc", headers=headers)) as resp:
                    qc_json = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(qc_json["width"], 480)
                self.assertEqual(qc_json["fps"], 24.0)
                self.assertTrue(qc_json["is_upscaled_output"])
            finally:
                server.shutdown()
                server.server_close()

    def test_worker_jpg_i2v_and_multiscene_audio_concat(self):
        import base64

        with tempfile.TemporaryDirectory() as tmp:
            # Create a real textured JPEG image via ffmpeg (mimicking Android Photo Picker JPEG upload)
            jpg_path = os.path.join(tmp, "sample.jpg")
            subprocess.run(
                ["ffmpeg", "-y", "-f", "lavfi", "-i", "testsrc=s=128x128:d=1", "-frames:v", "1", jpg_path],
                capture_output=True, check=True,
            )
            with open(jpg_path, "rb") as jfh:
                jpg_b64 = base64.b64encode(jfh.read()).decode("ascii")

            state = WorkerRuntimeState(
                storage_dir=os.path.join(tmp, "storage"),
                checkpoint_dir=REPO_CKPT_DIR,
                expected_token="round4-token",
            )
            server = create_stdlib_server("127.0.0.1", 0, state)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{port}"
            headers = {"Authorization": "Bearer round4-token", "Content-Type": "application/json"}

            try:
                submit_body = json.dumps({
                    "project_id": "proj_jpg_i2v",
                    "title": "JPG I2V MultiScene",
                    "prompt": "Sunrise mountain valley. River flows past clouds.",
                    "mode": "image2video",
                    "target_minutes": 1,
                    "scene_duration_sec": 4,
                    "reference_image_base64": jpg_b64,
                    "scenes": [
                        {
                            "scene_id": "sc_j1",
                            "title": "Scene 1",
                            "visual_prompt": "Sunrise mountain valley",
                            "camera_motion": "dolly_movement",
                            "transition_in": "dip_to_black",
                            "duration_sec": 2,
                        },
                        {
                            "scene_id": "sc_j2",
                            "title": "Scene 2",
                            "visual_prompt": "River flows past clouds",
                            "camera_motion": "tracking_shot",
                            "transition_in": "crossfade",
                            "duration_sec": 2,
                        },
                    ],
                }).encode("utf-8")
                urllib.request.urlopen(
                    urllib.request.Request(f"{base}/api/v1/projects/submit", data=submit_body, headers=headers, method="POST")
                ).read()

                start_body = json.dumps({
                    "project_id": "proj_jpg_i2v",
                    "width": 480,
                    "height": 270,
                    "fps": 24,
                    "color_grade": "golden_hour",
                }).encode("utf-8")
                with urllib.request.urlopen(
                    urllib.request.Request(f"{base}/api/v1/jobs/start", data=start_body, headers=headers, method="POST")
                ) as resp:
                    job_id = json.loads(resp.read().decode("utf-8"))["job_id"]

                for _ in range(120):
                    with urllib.request.urlopen(urllib.request.Request(f"{base}/api/v1/jobs/{job_id}", headers=headers)) as resp:
                        jstate = json.loads(resp.read().decode("utf-8"))
                    if jstate["status"] in ("completed", "failed"):
                        break
                    time.sleep(0.5)

                self.assertEqual(jstate["status"], "completed", jstate.get("error_message"))
                self.assertTrue(jstate["export_ready"])
                qc = jstate["qc_report"]
                self.assertTrue(qc["passed"])
                self.assertTrue(qc["audio_present"])
                self.assertGreater(qc["subject_identity_score"], 0.0)
                self.assertLessEqual(qc["duplicate_frame_ratio"], 0.05)
            finally:
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
