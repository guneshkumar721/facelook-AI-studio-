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

        # Real 35mm shallow-DOF diffusion output (e.g. Wan2.1 1.3B detail ~0.020-0.023, low flat_fill <= 0.25)
        bokeh_ppm = os.path.join(self.tmp_dir, "shallow_dof_cinema.ppm")
        bokeh_buf = bytearray(w * h * 3)
        for y in range(h):
            for x in range(w):
                # Continuous soft lighting + subtle film texture (no solid cartoon bands)
                r = int(95 + 55 * (x / w) + ((x * 7 + y * 5) % 14))
                g = int(75 + 45 * (y / h) + ((x * 5 + y * 9) % 12))
                b = int(65 + 40 * ((x + y) / (w + h)) + ((x * 3 + y * 7) % 10))
                idx = (y * w + x) * 3
                bokeh_buf[idx] = max(0, min(255, r))
                bokeh_buf[idx + 1] = max(0, min(255, g))
                bokeh_buf[idx + 2] = max(0, min(255, b))
        _write_ppm(bokeh_ppm, w, h, bytes(bokeh_buf))
        bokeh_audit = inspect_photorealistic_frame_texture(bokeh_ppm)
        self.assertTrue(bokeh_audit["is_photorealistic"], f"Expected shallow-DOF cinema pass: {bokeh_audit}")
        self.assertLessEqual(bokeh_audit["flat_fill_ratio"], 0.42)

        # Smooth plastic/untextured CGI gradient must still be blocked
        plastic_ppm = os.path.join(self.tmp_dir, "smooth_plastic.ppm")
        plastic_buf = bytearray(w * h * 3)
        for y in range(h):
            for x in range(w):
                idx = (y * w + x) * 3
                plastic_buf[idx] = int(80 + 40 * (x / w))
                plastic_buf[idx + 1] = int(100 + 30 * (y / h))
                plastic_buf[idx + 2] = 140
        _write_ppm(plastic_ppm, w, h, bytes(plastic_buf))
        plastic_audit = inspect_photorealistic_frame_texture(plastic_ppm)
        self.assertFalse(plastic_audit["is_photorealistic"], f"Expected smooth plastic reject: {plastic_audit}")

    def test_colab_notebook_and_t4_model_autoconfig_and_proof_video_endpoint(self) -> None:
        from colab.colab_launch import ColabHardwareProfile, select_colab_model_profile

        t4_hw = ColabHardwareProfile(
            gpu_available=True, gpu_name="Tesla T4", vram_mb=15360, system_ram_gb=12.67, free_disk_gb=48.0
        )
        t4_key, t4_spec = select_colab_model_profile("auto", t4_hw)
        self.assertEqual(t4_key, "wan2.1-1.3b")
        self.assertEqual(t4_spec["t2v_model"], "Wan-AI/Wan2.1-T2V-1.3B-Diffusers")

        a100_hw = ColabHardwareProfile(
            gpu_available=True, gpu_name="NVIDIA A100-SXM4-40GB", vram_mb=40960, system_ram_gb=83.5, free_disk_gb=120.0
        )
        a100_key, a100_spec = select_colab_model_profile("auto", a100_hw)
        self.assertEqual(a100_key, "wan2.1-14b")
        self.assertEqual(a100_spec["t2v_model"], "Wan-AI/Wan2.1-T2V-14B-Diffusers")

        nb_path = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "colab", "FaceLook_Colab_GPU_Worker.ipynb")
        )
        self.assertTrue(os.path.exists(nb_path))
        with open(nb_path, "r", encoding="utf-8") as fh:
            nb = json.load(fh)
        self.assertEqual(nb["nbformat"], 4)
        self.assertGreaterEqual(len(nb["cells"]), 7)
        joined_src = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
        self.assertIn("nvidia-smi", joined_src)
        self.assertIn("ENGINE_TAR_GZ_B64", joined_src)
        self.assertIn("run_colab_proof_gate", joined_src)
        self.assertIn("launch_ngrok_tunnel", joined_src)
        self.assertIn("NGROK_AUTHTOKEN", joined_src)
        self.assertNotIn("launch_cloudflared_tunnel", joined_src)
        self.assertNotIn("trycloudflare", joined_src)
        self.assertNotIn("cloudflared", joined_src)

        # Verify embedded base64 tarball actually extracts fl_vision & colab launcher cleanly
        import base64
        import io
        import tarfile

        step2_src = "".join(nb["cells"][2]["source"])
        b64_payload = step2_src.split('ENGINE_TAR_GZ_B64 = """\n')[1].split('\n"""')[0].replace("\n", "")
        with tarfile.open(fileobj=io.BytesIO(base64.b64decode(b64_payload)), mode="r:gz") as tar:
            names = set(tar.getnames())
            self.assertIn("fl_vision/worker/server.py", names)
            self.assertIn("fl_vision/engines/diffusers_cinema.py", names)
            self.assertIn("colab/colab_launch.py", names)

        # Proof MP4 stream endpoint returns 404 when missing and 200 video/mp4 when present
        code_404, _ = self._request("GET", "/api/v1/proof/proof_missing_1/video")
        self.assertEqual(code_404, 404)

        proof_dir = os.path.join(self.storage_dir, "proof_dl_test")
        os.makedirs(proof_dir, exist_ok=True)
        proof_mp4 = os.path.join(proof_dir, "actor_proof.mp4")
        with open(proof_mp4, "wb") as mfh:
            mfh.write(b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom")
        req = Request(
            f"http://127.0.0.1:{self.port}/api/v1/proof/proof_dl_test/video",
            headers={"Authorization": "Bearer test-token-123"},
        )
        with urlopen(req, timeout=10) as resp:
            self.assertEqual(resp.status, 200)
            self.assertEqual(resp.headers.get("Content-Type"), "video/mp4")
            self.assertIn(b"ftypmp42", resp.read())

    def test_colab_step4_creates_missing_dirs_and_reruns_idempotently(self) -> None:
        from colab.colab_launch import configure_colab_env, detect_colab_hardware

        env_keys = (
            "FL_STORAGE_DIR",
            "FL_CHECKPOINT_DIR",
            "FL_WORKER_TOKEN",
            "FL_PHOTOREAL_T2V_MODEL",
            "FL_PHOTOREAL_I2V_MODEL",
            "FL_DIFFUSERS_I2V_MODEL",
        )
        saved_env = {k: os.environ.get(k) for k in env_keys}
        try:
            # Regression test for Colab Step 4 failure: storage_dir & checkpoint_dir do not exist yet
            non_existent_storage = os.path.join(self.tmp_dir, "nested", "fl_worker_storage")
            non_existent_ckpts = os.path.join(self.tmp_dir, "nested", "fl_vision_engine", "checkpoints")
            self.assertFalse(os.path.exists(non_existent_storage))
            self.assertFalse(os.path.exists(non_existent_ckpts))

            cfg1 = configure_colab_env(
                storage_dir=non_existent_storage,
                checkpoint_dir=non_existent_ckpts,
                profile_name="auto",
            )
            self.assertTrue(os.path.isdir(non_existent_storage))
            self.assertTrue(os.path.isdir(non_existent_ckpts))
            self.assertGreater(float(cfg1["free_disk_gb"]), 0.0)

            # Idempotent rerun must succeed without error and preserve token
            cfg2 = configure_colab_env(
                storage_dir=non_existent_storage,
                checkpoint_dir=non_existent_ckpts,
                profile_name="auto",
            )
            self.assertEqual(cfg1["token"], cfg2["token"])

            # detect_colab_hardware & probe_photorealistic_cinema_status must also handle brand-new paths
            brand_new = os.path.join(self.tmp_dir, "brand_new_probe_dir")
            hw = detect_colab_hardware(brand_new)
            self.assertTrue(os.path.isdir(brand_new))
            self.assertGreater(hw.free_disk_gb, 0.0)
            st = probe_photorealistic_cinema_status(os.path.join(self.tmp_dir, "brand_new_status_dir"))
            self.assertFalse(st.ready)  # CPU host
        finally:
            for k, val in saved_env.items():
                if val is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = val

        # Verify all 6 code cells compile cleanly and execute Cell 2 twice in an isolated temp cwd
        nb_path = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "colab", "FaceLook_Colab_GPU_Worker.ipynb")
        )
        with open(nb_path, "r", encoding="utf-8") as fh:
            nb = json.load(fh)
        code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
        self.assertEqual(len(code_cells), 6)
        for idx, cell in enumerate(code_cells):
            src = "".join(cell.get("source", []))
            compile(src, f"colab_cell_{idx + 1}.py", "exec")

        cell2_src = "".join(code_cells[1]["source"])
        orig_cwd = os.getcwd()
        orig_sys_path = list(os.sys.path)
        try:
            with tempfile.TemporaryDirectory() as sandbox:
                # Execute Cell 2 twice inside sandbox (patch /content check to sandbox when running as test)
                patched_cell2 = cell2_src.replace('"/content"', f'"{sandbox}"')
                ns = {}
                exec(compile(patched_cell2, "cell2_run1.py", "exec"), ns)
                exec(compile(patched_cell2, "cell2_run2.py", "exec"), ns)
                self.assertTrue(os.path.isdir(os.path.join(sandbox, "fl_vision_engine", "fl_vision")))
                self.assertTrue(os.path.isdir(os.path.join(sandbox, "fl_worker_storage")))
                self.assertTrue(os.path.isdir(os.path.join(sandbox, "fl_vision_engine", "checkpoints")))
        finally:
            os.chdir(orig_cwd)
            os.sys.path[:] = orig_sys_path

    def test_feature_length_over_30_minutes_up_to_180_minutes_supported(self) -> None:
        from fl_vision.engines.long_context import FLLongContext
        from fl_vision.engines.scene_intelligence import FLSceneIntelligence
        from fl_vision.engines.hd_pipeline import estimate_1080p_budget

        intel = FLSceneIntelligence()
        plan_120 = intel.plan_storyboard(
            project_id="bollywood_2hr",
            title="Mohabbat Ki Kahani",
            prompt="Hero and heroine reunite across snow mountains and Mumbai rain.",
            target_minutes=120,
            scene_duration_sec=12,
            visual_style="Photorealistic Bollywood Live-Action",
        )
        self.assertEqual(len(plan_120.scenes), 600)
        self.assertEqual(sum(s.duration_sec for s in plan_120.scenes), 7200)

        plan_180 = intel.plan_storyboard(
            project_id="bollywood_3hr",
            title="Dastaan",
            prompt="Epic 3 hour Bollywood cinema journey.",
            target_minutes=180,
            scene_duration_sec=30,
            visual_style="Photorealistic Bollywood Live-Action",
        )
        self.assertEqual(len(plan_180.scenes), 360)
        self.assertEqual(sum(s.duration_sec for s in plan_180.scenes), 10800)

        long_ctx = FLLongContext()
        windows = long_ctx.build_window_plan(
            prompt="Hero rides motorcycle across neon bridge into dawn.",
            total_duration_sec=10800,
            window_sec=30,
        )
        self.assertEqual(len(windows), 360)
        self.assertEqual(windows[-1].end_sec, 10800.0)

        budget_180 = estimate_1080p_budget(10800, 24)
        self.assertEqual(budget_180.total_frames, 259200)

        code_h, health = self._request("GET", "/api/v1/health")
        self.assertEqual(code_h, 200)
        self.assertEqual(health.get("max_duration_minutes"), 180)
        self.assertIn("budget_1080p_180m", health)

        code_sb, sb = self._request(
            "POST",
            "/api/v1/storyboard",
            {
                "project_id": "sb_120m",
                "title": "Two Hour Film",
                "prompt": "Photorealistic Bollywood family drama.",
                "mode": "story2video",
                "target_minutes": 120,
                "scene_duration_sec": 12,
                "visual_style": "Photorealistic Bollywood Live-Action",
            },
        )
        self.assertEqual(code_sb, 200)
        self.assertEqual(sb["scene_count"], 600)

    def test_wan_low_ram_two_stage_separates_text_encoder_from_transformer(self) -> None:
        import struct
        import sys
        import types
        import zlib
        from unittest.mock import patch
        import fl_vision.engines.diffusers_cinema as dc

        calls = []

        def _make_valid_png(w: int, h: int, r: int, g: int, b: int) -> bytes:
            raw_rows = b"".join(b"\x00" + bytes([r, g, b]) * w for _ in range(h))

            def _chunk(tag: bytes, data: bytes) -> bytes:
                return (
                    struct.pack(">I", len(data))
                    + tag
                    + data
                    + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
                )

            ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
            return (
                b"\x89PNG\r\n\x1a\n"
                + _chunk(b"IHDR", ihdr)
                + _chunk(b"IDAT", zlib.compress(raw_rows))
                + _chunk(b"IEND", b"")
            )

        class FakeImageObj:
            def __init__(self, w: int, h: int, rgb: tuple[int, int, int]):
                self.w, self.h, self.rgb = w, h, rgb

            def convert(self, mode: str):
                return self

            def resize(self, size):
                return FakeImageObj(size[0], size[1], self.rgb)

            def save(self, path: str) -> None:
                with open(path, "wb") as fh:
                    fh.write(_make_valid_png(self.w, self.h, *self.rgb))

        fake_pil_image = types.ModuleType("PIL.Image")
        fake_pil_image.new = lambda mode, size, color=(0, 0, 0): FakeImageObj(size[0], size[1], color)
        fake_pil_image.open = lambda path: FakeImageObj(64, 48, (80, 90, 140))
        fake_pil = types.ModuleType("PIL")
        fake_pil.Image = fake_pil_image

        class FakeTensor:
            def __init__(self, name):
                self.name = name
            def detach(self):
                return self
            def cpu(self):
                return self
            def to(self, **kwargs):
                return self

        class FakeTorch(types.ModuleType):
            float16 = "fp16"
            bfloat16 = "bf16"
            float32 = "fp32"

            class cuda:
                @staticmethod
                def is_available():
                    return True
                @staticmethod
                def get_device_capability(idx):
                    return (7, 5)
                @staticmethod
                def is_bf16_supported():
                    return False
                @staticmethod
                def empty_cache():
                    pass
                @staticmethod
                def ipc_collect():
                    pass

            class Generator:
                def __init__(self, device="cuda"):
                    self.device = device
                def manual_seed(self, seed):
                    return self

            @staticmethod
            def device(name):
                return name

        class FakeUMT5:
            @classmethod
            def from_pretrained(cls, model_id, **kwargs):
                calls.append(("UMT5", dict(kwargs)))
                return cls()

        class FakeBnBConfig:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

        class FakeVAE:
            @classmethod
            def from_pretrained(cls, model_id, **kwargs):
                calls.append(("VAE", dict(kwargs)))
                return cls()
            def enable_tiling(self):
                pass
            def enable_slicing(self):
                pass

        class FakeWanPipeline:
            def __init__(self, mode, vae=None):
                self.mode = mode
                self.vae = vae
                self._execution_device = "cuda"
                self.scheduler = type("S", (), {"config": {}})()

            @classmethod
            def from_pretrained(cls, model_id, **kwargs):
                calls.append(("WanPipeline", dict(kwargs)))
                mode = "encode" if kwargs.get("transformer") is None else "video"
                return cls(mode=mode, vae=kwargs.get("vae"))

            def to(self, dev):
                return self

            def enable_model_cpu_offload(self):
                pass

            def encode_prompt(self, **kwargs):
                return (FakeTensor("pos"), FakeTensor("neg"))

            def __call__(self, **kwargs):
                calls.append(("WanCall", set(kwargs.keys())))
                frames = [FakeImageObj(64, 48, (40 + (i % 50), 90, 140)) for i in range(81)]
                return type("Out", (), {"frames": [frames]})()

        fake_torch = FakeTorch("torch")
        fake_diffusers = types.ModuleType("diffusers")
        fake_diffusers.AutoencoderKLWan = FakeVAE
        fake_diffusers.WanPipeline = FakeWanPipeline
        fake_diffusers.WanImageToVideoPipeline = FakeWanPipeline
        fake_transformers = types.ModuleType("transformers")
        fake_transformers.UMT5EncoderModel = FakeUMT5
        fake_transformers.BitsAndBytesConfig = FakeBnBConfig
        fake_bnb = types.ModuleType("bitsandbytes")

        fake_status = dc.PhotorealisticBackendStatus(
            ready=True,
            backend_name="GPU Video Diffusion (Wan-AI/Wan2.1-T2V-1.3B-Diffusers)",
            t2v_model="Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
            i2v_model="",
            portrait_model="",
            gpu_available=True,
            vram_mb=15360,
            free_disk_gb=48.0,
            torch_installed=True,
            diffusers_installed=True,
            transformers_installed=True,
            pil_installed=True,
            missing_requirements=[],
        )

        out_mp4 = os.path.join(self.tmp_dir, "low_ram_proof.mp4")
        dc._PIPELINE_CACHE.clear()
        with patch.dict(
            sys.modules,
            {
                "PIL": fake_pil,
                "PIL.Image": fake_pil_image,
                "torch": fake_torch,
                "diffusers": fake_diffusers,
                "transformers": fake_transformers,
                "bitsandbytes": fake_bnb,
            },
        ), patch.dict(os.environ, {"FL_LOW_RAM_MODE": "1"}, clear=False), patch.object(
            dc, "probe_photorealistic_cinema_status", return_value=fake_status
        ):
            info = dc.generate_photorealistic_cinema_clip(
                prompt="Photorealistic Bollywood hero walking in Mumbai.",
                out_mp4_path=out_mp4,
                width=832,
                height=480,
                fps=24,
                duration_sec=5,
                storage_dir=self.storage_dir,
            )

        self.assertTrue(os.path.exists(out_mp4))
        self.assertEqual(info["native_width"], 832)
        self.assertEqual(info["native_height"], 480)
        umt5_calls = [c for c in calls if c[0] == "UMT5"]
        self.assertEqual(len(umt5_calls), 1)
        self.assertTrue(umt5_calls[0][1].get("low_cpu_mem_usage"))
        pipe_calls = [c for c in calls if c[0] == "WanPipeline"]
        self.assertEqual(len(pipe_calls), 2)
        # Stage 1: encoder-only (transformer=None, vae=None)
        self.assertIsNone(pipe_calls[0][1].get("transformer"))
        self.assertIsNone(pipe_calls[0][1].get("vae"))
        # Stage 2: video-only (text_encoder=None, tokenizer=None)
        self.assertIsNone(pipe_calls[1][1].get("text_encoder"))
        self.assertIsNone(pipe_calls[1][1].get("tokenizer"))
        call_keys = [c[1] for c in calls if c[0] == "WanCall"][0]
        self.assertIn("prompt_embeds", call_keys)
        self.assertIn("negative_prompt_embeds", call_keys)
        self.assertNotIn("prompt", call_keys)
        dc._PIPELINE_CACHE.clear()

    def test_trailing_slash_routes_and_t2v_vs_i2v_separation_and_2s_trimmed_proof(self) -> None:
        import struct
        import sys
        import types
        import zlib
        from unittest.mock import patch
        import fl_vision.engines.diffusers_cinema as dc
        from fl_vision.engines.cinema_engine import inspect_video_quality

        # 1. Trailing slash on /api/v1/health/ must succeed directly without 404 or redirect stripping auth
        code_slash, health_slash = self._request("GET", "/api/v1/health/")
        self.assertEqual(code_slash, 200)
        self.assertEqual(health_slash["status"], "ok")
        self.assertFalse(health_slash["cuda_available"])
        self.assertFalse(health_slash["t2v_ready"])
        self.assertFalse(health_slash["i2v_ready"])

        # 2. HuggingFace hub cache detection accurately identifies downloaded model weights
        fake_hf_cache = os.path.join(self.tmp_dir, "hf_hub")
        snap_dir = os.path.join(fake_hf_cache, "models--Wan-AI--Wan2.1-T2V-1.3B-Diffusers", "snapshots", "rev1")
        os.makedirs(snap_dir, exist_ok=True)
        with open(os.path.join(snap_dir, "model_index.json"), "w", encoding="utf-8") as fh:
            fh.write("{}")
        with patch.dict(os.environ, {"HF_HUB_CACHE": fake_hf_cache}, clear=False):
            self.assertTrue(dc.is_hf_model_cached("Wan-AI/Wan2.1-T2V-1.3B-Diffusers"))
            self.assertFalse(dc.is_hf_model_cached("Wan-AI/Wan2.1-I2V-14B-480P-Diffusers"))

        # 3. T2V-only CUDA configuration never falsely marks neural_i2v_ready / i2v_ready as True
        t2v_only_status = dc.PhotorealisticBackendStatus(
            ready=True,
            backend_name="GPU Video Diffusion (Wan-AI/Wan2.1-T2V-1.3B-Diffusers)",
            t2v_model="Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
            i2v_model="",
            portrait_model="",
            gpu_available=True,
            vram_mb=15360,
            free_disk_gb=48.0,
            torch_installed=True,
            diffusers_installed=True,
            transformers_installed=True,
            pil_installed=True,
            missing_requirements=[],
            cuda_available=True,
            weights_downloaded=True,
            model_loaded=True,
            inference_ready=True,
            t2v_ready=True,
            i2v_ready=False,
            gpu_device="Tesla T4",
            diagnostic_note="Text-to-Video model only; Image-to-Video uses CPU procedural fallback.",
        )
        with patch("fl_vision.worker.server.probe_photorealistic_cinema_status", return_value=t2v_only_status):
            payload = self.state.health_payload()
        self.assertTrue(payload["photorealistic_ready"])
        self.assertTrue(payload["t2v_ready"])
        self.assertFalse(payload["i2v_ready"])
        self.assertFalse(payload["neural_i2v_ready"])
        self.assertEqual(payload["active_i2v_engine"], "fl-micronet-1.0-cpu")
        self.assertEqual(payload["gpu_device"], "Tesla T4")

        # 4. Simulated 2-second Wan2.1 proof passes shortest valid latent frames (33) and trims MP4 to exact ~2.0s
        wan_calls = []

        def _make_textured_png(w: int, h: int, seed_offset: int) -> bytes:
            raw_rows = bytearray()
            for y in range(h):
                raw_rows.append(0)
                for x in range(w):
                    r = (95 + ((x * 7 + y * 5 + seed_offset) % 60)) % 256
                    g = (75 + ((x * 5 + y * 9 + seed_offset) % 50)) % 256
                    b = (65 + ((x * 3 + y * 7 + seed_offset) % 45)) % 256
                    raw_rows.extend((r, g, b))

            def _chunk(tag: bytes, data: bytes) -> bytes:
                return (
                    struct.pack(">I", len(data))
                    + tag
                    + data
                    + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
                )

            ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
            return (
                b"\x89PNG\r\n\x1a\n"
                + _chunk(b"IHDR", ihdr)
                + _chunk(b"IDAT", zlib.compress(bytes(raw_rows)))
                + _chunk(b"IEND", b"")
            )

        class TexturedImage:
            def __init__(self, w: int, h: int, seed_offset: int):
                self.w, self.h, self.seed_offset = w, h, seed_offset

            def convert(self, mode: str):
                return self

            def resize(self, size):
                return TexturedImage(size[0], size[1], self.seed_offset)

            def save(self, path: str) -> None:
                with open(path, "wb") as fh:
                    fh.write(_make_textured_png(self.w, self.h, self.seed_offset))

        fake_pil_image = types.ModuleType("PIL.Image")
        fake_pil_image.new = lambda mode, size, color=(0, 0, 0): TexturedImage(size[0], size[1], 1)
        fake_pil_image.open = lambda path: TexturedImage(160, 90, 5)
        fake_pil = types.ModuleType("PIL")
        fake_pil.Image = fake_pil_image

        class FakeTorch(types.ModuleType):
            float16 = "fp16"
            bfloat16 = "bf16"
            float32 = "fp32"

            class cuda:
                @staticmethod
                def is_available():
                    return True
                @staticmethod
                def get_device_capability(idx):
                    return (7, 5)
                @staticmethod
                def is_bf16_supported():
                    return False
                @staticmethod
                def empty_cache():
                    pass
                @staticmethod
                def ipc_collect():
                    pass

            class Generator:
                def __init__(self, device="cuda"):
                    self.device = device
                def manual_seed(self, seed):
                    return self

            @staticmethod
            def device(name):
                return name

        class FakeWanPipe2s:
            def __init__(self):
                self._execution_device = "cuda"
                self.scheduler = type("S", (), {"config": {}})()
                self.vae = type("V", (), {"enable_tiling": lambda self: None, "enable_slicing": lambda self: None})()

            @classmethod
            def from_pretrained(cls, model_id, **kwargs):
                return cls()

            def to(self, dev):
                return self

            def enable_model_cpu_offload(self):
                pass

            def __call__(self, **kwargs):
                wan_calls.append(dict(kwargs))
                num_frames = int(kwargs.get("num_frames", 33))
                frames = [TexturedImage(160, 90, i * 11) for i in range(num_frames)]
                return type("Out", (), {"frames": [frames]})()

        fake_torch = FakeTorch("torch")
        fake_diffusers = types.ModuleType("diffusers")
        fake_diffusers.AutoencoderKLWan = type("V", (), {"from_pretrained": classmethod(lambda cls, m, **kw: cls())})
        fake_diffusers.WanPipeline = FakeWanPipe2s
        fake_diffusers.WanImageToVideoPipeline = FakeWanPipe2s
        fake_transformers = types.ModuleType("transformers")
        fake_transformers.UMT5EncoderModel = type("U", (), {"from_pretrained": classmethod(lambda cls, m, **kw: cls())})
        fake_transformers.BitsAndBytesConfig = type("B", (), {"__init__": lambda self, **kw: None})

        out_2s = os.path.join(self.tmp_dir, "actor_proof_2s.mp4")
        dc._PIPELINE_CACHE.clear()
        with patch.dict(
            sys.modules,
            {
                "PIL": fake_pil,
                "PIL.Image": fake_pil_image,
                "torch": fake_torch,
                "diffusers": fake_diffusers,
                "transformers": fake_transformers,
            },
        ), patch.dict(os.environ, {"FL_LOW_RAM_MODE": "0"}, clear=False), patch.object(
            dc, "probe_photorealistic_cinema_status", return_value=t2v_only_status
        ):
            proof_2s = dc.run_short_actor_visual_proof(
                prompt="Photorealistic Bollywood hero speaking in sunlit courtyard.",
                out_mp4_path=out_2s,
                duration_sec=2,
                storage_dir=self.storage_dir,
            )

        self.assertTrue(proof_2s["verified"], proof_2s)
        self.assertTrue(proof_2s["is_photorealistic"], proof_2s)
        self.assertEqual(wan_calls[0]["num_frames"], 33)
        self.assertTrue(os.path.exists(out_2s))
        self.assertAlmostEqual(float(proof_2s["final_duration_sec"]), 2.0, delta=0.25)
        self.assertEqual(proof_2s["model_name"], "Wan-AI/Wan2.1-T2V-1.3B-Diffusers")
        self.assertEqual(proof_2s["gpu_device"], "Tesla T4")
        qc_2s = inspect_video_quality(out_2s, native_width=832, native_height=480)
        self.assertGreaterEqual(qc_2s.duration_sec, 1.75)
        self.assertLessEqual(qc_2s.duration_sec, 2.25)
        dc._PIPELINE_CACHE.clear()

    def test_async_proof_start_and_polling_and_180m_bollywood_window_duration(self) -> None:
        import time
        from unittest.mock import patch
        import fl_vision.engines.diffusers_cinema as dc

        # 1. Async POST /api/v1/proof/start on CPU fails closed via job status + proof_result
        code_start, job_init = self._request(
            "POST",
            "/api/v1/proof/start",
            {
                "project_id": "async_proof_cpu",
                "prompt": "Photorealistic Bollywood hero in rain.",
                "visual_style": "Photorealistic Bollywood Live-Action",
                "width": 854,
                "height": 480,
                "fps": 24,
                "duration_sec": 2,
            },
        )
        self.assertEqual(code_start, 202)
        job_id = job_init["job_id"]
        final_job = job_init
        for _ in range(40):
            _, final_job = self._request("GET", f"/api/v1/jobs/{job_id}")
            if final_job["status"] in ("completed", "failed"):
                break
            time.sleep(0.05)
        self.assertEqual(final_job["status"], "failed")
        self.assertIsNotNone(final_job["proof_result"])
        self.assertFalse(final_job["proof_result"]["verified"])

        # 2. Async POST /api/v1/proof/start succeeds when CUDA proof succeeds and writes downloadable MP4
        def _fake_proof(prompt, out_mp4_path, **kwargs):
            os.makedirs(os.path.dirname(os.path.abspath(out_mp4_path)), exist_ok=True)
            with open(out_mp4_path, "wb") as fh:
                fh.write(b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isommoov" + b"\x00" * 64)
            return {
                "verified": True,
                "is_photorealistic": True,
                "backend_used": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
                "model_name": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
                "gpu_device": "Tesla T4",
                "native_resolution": "832x480",
                "frame_count": 48,
                "duration_sec": 2.0,
                "final_duration_sec": 2.0,
                "generation_duration_sec": 12.0,
                "fps": 24.0,
                "texture_detail_score": 0.04,
                "flat_fill_ratio": 0.2,
                "mean_frame_delta": 0.02,
                "proof_mp4_path": out_mp4_path,
                "verification_result": "PASSED",
                "blockers": [],
                "message": "Verified 2.00s photorealistic actor proof.",
            }

        with patch("fl_vision.worker.server.run_short_actor_visual_proof", side_effect=_fake_proof):
            code_ok, job_ok_init = self._request(
                "POST",
                "/api/v1/proof/start",
                {
                    "project_id": "async_proof_gpu",
                    "prompt": "Photorealistic Bollywood hero smiling.",
                    "visual_style": "Photorealistic Bollywood Live-Action",
                    "width": 832,
                    "height": 480,
                    "fps": 24,
                    "duration_sec": 2,
                },
            )
            self.assertEqual(code_ok, 202)
            ok_job_id = job_ok_init["job_id"]
            ok_job = job_ok_init
            for _ in range(40):
                _, ok_job = self._request("GET", f"/api/v1/jobs/{ok_job_id}")
                if ok_job["status"] in ("completed", "failed"):
                    break
                time.sleep(0.05)
            self.assertEqual(ok_job["status"], "completed")
            self.assertTrue(ok_job["proof_result"]["verified"])
            self.assertEqual(ok_job["proof_result"]["proof_video_url"], "/api/v1/proof/async_proof_gpu/video")

        # 3. 180-minute Bollywood generate_unified keeps window_sec=8 and per_window_duration_cap=8 (no 60m truncation)
        ready_status = dc.PhotorealisticBackendStatus(
            ready=True,
            backend_name="GPU Video Diffusion (Wan-AI/Wan2.1-T2V-1.3B-Diffusers)",
            t2v_model="Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
            i2v_model="",
            portrait_model="",
            gpu_available=True,
            vram_mb=15360,
            free_disk_gb=48.0,
            torch_installed=True,
            diffusers_installed=True,
            transformers_installed=True,
            pil_installed=True,
            missing_requirements=[],
            cuda_available=True,
            weights_downloaded=True,
            model_loaded=True,
            inference_ready=True,
            t2v_ready=True,
            i2v_ready=False,
            gpu_device="Tesla T4",
            diagnostic_note="Ready",
        )
        captured_start = {}

        def _fake_start_job(start_payload):
            captured_start.update(start_payload)
            return {"job_id": "wjob_180m_check", "project_id": start_payload["project_id"], "status": "running"}

        with patch("fl_vision.worker.server.probe_photorealistic_cinema_status", return_value=ready_status), patch.object(
            self.state, "start_job", side_effect=_fake_start_job
        ):
            code_gen, _ = self._request(
                "POST",
                "/api/v1/generate",
                {
                    "project_id": "bollywood_180m_cap_test",
                    "title": "Dil Ki Dastaan",
                    "prompt": "3 hour photorealistic Bollywood feature film.",
                    "visual_style": "Photorealistic Bollywood Live-Action",
                    "resolution": "480p",
                    "target_minutes": 180,
                    "window_sec": 12,
                    "require_photorealistic": True,
                },
            )
        self.assertEqual(code_gen, 202)
        self.assertEqual(captured_start.get("per_window_duration_cap"), 8)
        plan = self.state.orchestrator.load_storyboard("bollywood_180m_cap_test")
        self.assertEqual(plan.scene_duration_sec, 8)
        total_plan_sec = sum(sc.duration_sec for sc in plan.scenes)
        self.assertGreaterEqual(total_plan_sec, 10800)


if __name__ == "__main__":
    unittest.main()
