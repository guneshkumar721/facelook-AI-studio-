"""
Tests for Photorealistic Bollywood Live-Action GPU backend gating, short actor proof
verifier (/api/v1/proof), and fail-closed refusal of 32x32 FL-MicroNet / cartoon fallbacks.
"""

import json
import os
import shutil
import tempfile
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from fl_vision.core.checkpoint_manager import ModelCheckpointRecord
from fl_vision.engines.diffusers_cinema import (
    inspect_photorealistic_frame_texture,
    probe_photorealistic_cinema_status,
    run_short_actor_visual_proof,
)
from fl_vision.model.fl_micro_net import FLMicroNet
from fl_vision.worker.server import WorkerRuntimeState, create_stdlib_server


def _write_ppm(path: str, width: int, height: int, rgb_bytes: bytes) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    header = f"P6\n{width} {height}\n255\n".encode("ascii")
    with open(path, "wb") as fh:
        fh.write(header + rgb_bytes)


class PhotorealisticCinemaGateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.mkdtemp(prefix="fl_photoreal_test_")
        self.storage_dir = os.path.join(self.tmp_dir, "storage")
        self.ckpt_dir = os.path.join(self.tmp_dir, "ckpts")
        os.makedirs(self.storage_dir, exist_ok=True)
        os.makedirs(self.ckpt_dir, exist_ok=True)

        # Register a real FL-MicroNet checkpoint so we prove photorealistic mode NEVER falls back to it!
        ckpt_path = os.path.join(self.ckpt_dir, "fl_micronet_v1.0.0.flckpt.json")
        FLMicroNet(seed=7).save_checkpoint(ckpt_path)
        self.state = WorkerRuntimeState(
            storage_dir=self.storage_dir,
            checkpoint_dir=self.ckpt_dir,
            expected_token="test-token-123",
        )
        self.state.ckpt_mgr.register_checkpoint(
            ModelCheckpointRecord(
                model_id="fl-micronet-1.0",
                version="1.0.0",
                architecture="FL-MicroNet 32x32 CPU",
                ownership="facelook_owned",
                license_spdx="Apache-2.0",
                is_trained=True,
                training_steps=50,
                checkpoint_path=ckpt_path,
                sha256=self.state.ckpt_mgr.compute_sha256(ckpt_path),
                quantization="fp32",
            )
        )
        self.server = create_stdlib_server("127.0.0.1", 0, self.state)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def _request(self, method: str, path: str, body=None):
        url = f"http://127.0.0.1:{self.port}{path}"
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = Request(
            url,
            data=data,
            method=method,
            headers={
                "Authorization": "Bearer test-token-123",
                "Content-Type": "application/json",
            },
        )
        try:
            with urlopen(req, timeout=10) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    def test_probe_reports_missing_gpu_and_diffusers_honestly_on_cpu(self) -> None:
        status = probe_photorealistic_cinema_status(self.storage_dir)
        self.assertFalse(status.ready)
        self.assertFalse(status.gpu_available)
        self.assertEqual(status.vram_mb, 0)
        joined = " ".join(status.missing_requirements).lower()
        self.assertIn("cuda gpu", joined)
        self.assertIn("weights", joined)

    def test_health_and_proof_endpoint_fail_closed_on_cpu(self) -> None:
        code, health = self._request("GET", "/api/v1/health")
        self.assertEqual(code, 200)
        self.assertTrue(health["learned_model_ready"])  # FL-MicroNet exists
        self.assertFalse(health["photorealistic_ready"])
        self.assertGreater(len(health["photorealistic_missing"]), 0)

        code_p, proof = self._request(
            "POST",
            "/api/v1/proof",
            {
                "project_id": "proof_test_1",
                "prompt": "Photorealistic Bollywood hero and heroine talking in rain-lit Mumbai street.",
                "visual_style": "Photorealistic Bollywood Live-Action",
                "width": 1920,
                "height": 1080,
                "fps": 24,
            },
        )
        self.assertEqual(code_p, 200)
        self.assertFalse(proof["verified"])
        self.assertFalse(proof["is_photorealistic"])
        self.assertGreater(len(proof["blockers"]), 0)
        self.assertIn("blocked before inference", proof["message"].lower())

        local_proof = run_short_actor_visual_proof(
            prompt="Bollywood actor dialogue shot",
            out_mp4_path=os.path.join(self.tmp_dir, "should_not_exist.mp4"),
            storage_dir=self.storage_dir,
        )
        self.assertFalse(local_proof["verified"])
        self.assertFalse(os.path.exists(os.path.join(self.tmp_dir, "should_not_exist.mp4")))

    def test_generate_blocks_cartoon_or_micronet_fallback_for_bollywood_live_action(self) -> None:
        code, payload = self._request(
            "POST",
            "/api/v1/generate",
            {
                "project_id": "bollywood_1080p_req",
                "title": "Tum Meri Duniya Ho",
                "prompt": "Make a 3-minute photorealistic Bollywood live-action movie with real Hindi dialogue and actors.",
                "visual_style": "Photorealistic Bollywood Live-Action",
                "resolution": "1080p",
                "target_minutes": 3,
                "require_photorealistic": True,
            },
        )
        self.assertEqual(code, 503)
        self.assertIn("photorealistic", payload["detail"].lower())
        self.assertIn("disabled", payload["detail"].lower())

    def test_texture_inspector_distinguishes_flat_cartoon_from_natural_micro_texture(self) -> None:
        flat_ppm = os.path.join(self.tmp_dir, "flat_cartoon.ppm")
        w, h = 160, 90
        # Flat solid blue & peach blocks (typical 2D flat cartoon fills)
        flat_buf = bytearray(w * h * 3)
        for y in range(h):
            for x in range(w):
                idx = (y * w + x) * 3
                if x < w // 2:
                    flat_buf[idx], flat_buf[idx + 1], flat_buf[idx + 2] = 35, 110, 220
                else:
                    flat_buf[idx], flat_buf[idx + 1], flat_buf[idx + 2] = 240, 200, 170
        _write_ppm(flat_ppm, w, h, bytes(flat_buf))
        flat_audit = inspect_photorealistic_frame_texture(flat_ppm)
        self.assertFalse(flat_audit["is_photorealistic"])
        self.assertGreater(flat_audit["flat_fill_ratio"], 0.85)

        # High-frequency natural skin/fabric micro-texture across every pixel
        photo_ppm = os.path.join(self.tmp_dir, "rich_photo.ppm")
        photo_buf = bytearray(w * h * 3)
        state = 1337
        for y in range(h):
            for x in range(w):
                state = (1103515245 * state + 12345) & 0x7FFFFFFF
                grain = (state >> 16) % 45
                base_r = int(110 + 40 * ((x / w) - 0.5) + grain)
                base_g = int(85 + 30 * ((y / h) - 0.5) + (grain * 0.8))
                base_b = int(70 + ((x + y) % 25) + (grain * 0.6))
                idx = (y * w + x) * 3
                photo_buf[idx] = max(0, min(255, base_r))
                photo_buf[idx + 1] = max(0, min(255, base_g))
                photo_buf[idx + 2] = max(0, min(255, base_b))
        _write_ppm(photo_ppm, w, h, bytes(photo_buf))
        photo_audit = inspect_photorealistic_frame_texture(photo_ppm)
        self.assertTrue(photo_audit["is_photorealistic"])
        self.assertGreaterEqual(photo_audit["texture_detail_score"], 0.024)


if __name__ == "__main__":
    unittest.main()
