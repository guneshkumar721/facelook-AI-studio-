"""
Comprehensive tests for FaceLook VISION AI Colab Ngrok Worker Launcher,
Colab Secrets resolution (never printing secrets), static domain reuse,
tunnel auto-reconnection, single-use pairing code exchange, token rotation,
and video-generation API over live HTTP server.
"""

import asyncio
import contextlib
import io
import json
import os
import sys
import tempfile
import threading
import types
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from colab import colab_launch
from fl_vision.core.checkpoint_manager import ModelCheckpointRecord
from fl_vision.model.fl_micro_net import FLMicroNet
from fl_vision.worker.server import WorkerRuntimeState, create_stdlib_server, token_fingerprint


class ColabNgrokWorkerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.mkdtemp(prefix="fl_ngrok_test_")
        self.storage_dir = os.path.join(self.tmp_dir, "storage")
        self.ckpt_dir = os.path.join(self.tmp_dir, "ckpts")
        os.makedirs(self.storage_dir, exist_ok=True)
        os.makedirs(self.ckpt_dir, exist_ok=True)

        self._saved_env = {
            k: os.environ.get(k)
            for k in (
                "NGROK_AUTHTOKEN",
                "NGROK_DOMAIN",
                "NGROK_API_KEY",
                "FL_WORKER_TOKEN",
                "FL_STORAGE_DIR",
                "FL_CHECKPOINT_DIR",
                "FL_PHOTOREAL_T2V_MODEL",
                "FL_PHOTOREAL_I2V_MODEL",
                "FL_DIFFUSERS_I2V_MODEL",
                "FL_PHOTOREAL_STEPS",
            )
        }
        for k in self._saved_env:
            os.environ.pop(k, None)

    def tearDown(self) -> None:
        for k, val in self._saved_env.items():
            if val is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = val
        import shutil

        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_resolve_ngrok_authtoken_prefers_colab_userdata_and_never_leaks_secret(self) -> None:
        secret_value = "2qFakeNgrokAuthTokenSecret987654321"
        fake_userdata = types.ModuleType("google.colab.userdata")
        fake_userdata.get = lambda name: secret_value if name == "NGROK_AUTHTOKEN" else ""
        fake_colab = types.ModuleType("google.colab")
        fake_colab.userdata = fake_userdata
        fake_google = types.ModuleType("google")
        fake_google.colab = fake_colab

        stdout_buf = io.StringIO()
        with patch.dict(
            sys.modules,
            {
                "google": fake_google,
                "google.colab": fake_colab,
                "google.colab.userdata": fake_userdata,
            },
        ), contextlib.redirect_stdout(stdout_buf):
            resolved = colab_launch.resolve_ngrok_authtoken()
            cfg = colab_launch.configure_colab_env(self.storage_dir, self.ckpt_dir, profile_name="auto")

        self.assertEqual(resolved, secret_value)
        self.assertEqual(cfg["ngrok_authtoken_configured"], "yes")
        self.assertNotIn(secret_value, stdout_buf.getvalue())
        self.assertNotIn(cfg["token"], stdout_buf.getvalue())

    def test_missing_ngrok_authtoken_raises_clear_error_without_secret_values(self) -> None:
        with self.assertRaises(RuntimeError) as ctx:
            colab_launch.resolve_ngrok_authtoken()
        self.assertIn("NGROK_AUTHTOKEN", str(ctx.exception))
        self.assertIn("Secrets", str(ctx.exception))

    def test_launch_ngrok_tunnel_works_with_official_sdk_and_static_domain_and_async_loop(self) -> None:
        secret_token = "2qMockedNgrokSecretABCXYZ"
        static_domain = "facelook-t4-static.ngrok-free.app"
        recorded_calls = []

        class FakeListener:
            def __init__(self, bound_url: str):
                self._url = bound_url
                self.closed = False

            def url(self) -> str:
                return self._url

            def close(self) -> None:
                self.closed = True

        async def fake_async_forward(**kwargs):
            recorded_calls.append(("forward", dict(kwargs)))
            dom = kwargs.get("domain") or "ephemeral-node-99.ngrok-free.app"
            return FakeListener(f"https://{dom}")

        def fake_disconnect(url=None):
            recorded_calls.append(("disconnect", url))

        fake_ngrok = types.ModuleType("ngrok")
        fake_ngrok.forward = fake_async_forward
        fake_ngrok.disconnect = fake_disconnect

        async def run_inside_active_event_loop():
            # Simulates Google Colab IPython's running asyncio event loop
            return colab_launch.launch_ngrok_tunnel(
                port=8787,
                authtoken=secret_token,
                domain=static_domain,
            )

        with patch.dict(sys.modules, {"ngrok": fake_ngrok}):
            listener, public_url, meta = asyncio.run(run_inside_active_event_loop())

        self.assertEqual(public_url, f"https://{static_domain}")
        self.assertTrue(meta["is_static_domain"])
        self.assertEqual(meta["static_domain"], static_domain)
        self.assertEqual(recorded_calls[0], ("disconnect", None))
        self.assertEqual(recorded_calls[1][0], "forward")
        self.assertEqual(recorded_calls[1][1]["addr"], "127.0.0.1:8787")
        self.assertEqual(recorded_calls[1][1]["authtoken"], secret_token)
        self.assertEqual(recorded_calls[1][1]["domain"], static_domain)

        # Clean close
        with patch.dict(sys.modules, {"ngrok": fake_ngrok}):
            colab_launch.close_ngrok_tunnel(listener, public_url)
        self.assertTrue(listener.closed)

    def test_launch_ngrok_tunnel_without_static_domain_never_guesses_domain(self) -> None:
        recorded_forward = []

        class FakeListener:
            def url(self):
                return "https://auto-assigned-1234.ngrok-free.app"

            def close(self):
                pass

        def fake_forward(**kwargs):
            recorded_forward.append(dict(kwargs))
            return FakeListener()

        fake_ngrok = types.ModuleType("ngrok")
        fake_ngrok.forward = fake_forward
        fake_ngrok.disconnect = lambda url=None: None

        with patch.dict(sys.modules, {"ngrok": fake_ngrok}):
            _, url, meta = colab_launch.launch_ngrok_tunnel(
                port=8787,
                authtoken="2qMockedSecretOnly",
                domain=None,
            )

        self.assertEqual(url, "https://auto-assigned-1234.ngrok-free.app")
        self.assertFalse(meta["is_static_domain"])
        self.assertEqual(meta["static_domain"], "")
        self.assertNotIn("domain", recorded_forward[0])

    def test_pairing_code_rotation_auth_health_and_video_generation_e2e(self) -> None:
        # Register FL-MicroNet checkpoint to verify /api/v1/generate completes video cleanly
        ckpt_path = os.path.join(self.ckpt_dir, "fl_micronet_v1.0.0.flckpt.json")
        FLMicroNet(seed=11).save_checkpoint(ckpt_path)

        cfg = colab_launch.configure_colab_env(
            storage_dir=self.storage_dir,
            checkpoint_dir=self.ckpt_dir,
            profile_name="auto",
            rotate_token=True,
        )
        initial_token = cfg["token"]
        self.assertTrue(initial_token.startswith("flk_"))
        self.assertGreaterEqual(len(initial_token), 24)
        self.assertEqual(cfg["token_fingerprint"], token_fingerprint(initial_token))

        server, state, _ = colab_launch.start_background_worker(
            host="127.0.0.1",
            port=0,
            storage_dir=self.storage_dir,
            checkpoint_dir=self.ckpt_dir,
            token=initial_token,
        )
        state.ckpt_mgr.register_checkpoint(
            ModelCheckpointRecord(
                model_id="fl-micronet-1.0",
                version="1.0.0",
                architecture="FL-MicroNet 32x32 CPU",
                ownership="facelook_owned",
                license_spdx="Apache-2.0",
                is_trained=True,
                training_steps=25,
                checkpoint_path=ckpt_path,
                sha256=state.ckpt_mgr.compute_sha256(ckpt_path),
                quantization="fp32",
            )
        )
        port = server.server_address[1]
        base_url = f"http://127.0.0.1:{port}"

        try:
            # 1. Previously exposed token is strictly rejected (401)
            old_req = Request(
                f"{base_url}/api/v1/health",
                headers={"Authorization": "Bearer flk_Z2KEp-ku4VHQHO_Q077bSfMo"},
            )
            with self.assertRaises(HTTPError) as ctx_old:
                urlopen(old_req, timeout=5)
            self.assertEqual(ctx_old.exception.code, 401)

            # 2. Public health helper succeeds with rotated token
            health = colab_launch.verify_worker_public_health(base_url, initial_token, timeout_sec=5, attempts=1)
            self.assertEqual(health["status"], "ok")
            self.assertEqual(health["token_fingerprint"], token_fingerprint(initial_token))

            # 3. Single-use pairing code exchanges cleanly once, then burns immediately
            pair_info = state.issue_pairing_code(public_url=base_url, ttl_sec=300)
            self.assertNotIn(initial_token, pair_info["code"])

            pair_req = Request(
                f"{base_url}/api/v1/pairing/exchange",
                method="POST",
                data=json.dumps({"pairing_code": pair_info["code"]}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urlopen(pair_req, timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                exchanged = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(exchanged["paired"])
            self.assertEqual(exchanged["token"], initial_token)
            self.assertEqual(exchanged["worker_url"], base_url)

            # Reusing the same pairing code must fail with 401
            reuse_req = Request(
                f"{base_url}/api/v1/pairing/exchange",
                method="POST",
                data=json.dumps({"pairing_code": pair_info["code"]}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with self.assertRaises(HTTPError) as ctx_reuse:
                urlopen(reuse_req, timeout=5)
            self.assertEqual(ctx_reuse.exception.code, 401)

            # 4. Authenticated token rotation invalidates old token & activates new one
            rot_req = Request(
                f"{base_url}/api/v1/auth/rotate",
                method="POST",
                data=b"{}",
                headers={"Authorization": f"Bearer {initial_token}", "Content-Type": "application/json"},
            )
            with urlopen(rot_req, timeout=5) as resp:
                rot_payload = json.loads(resp.read().decode("utf-8"))
            rotated_token = rot_payload["token"]
            self.assertNotEqual(rotated_token, initial_token)

            with self.assertRaises(HTTPError) as ctx_stale:
                urlopen(
                    Request(f"{base_url}/api/v1/health", headers={"Authorization": f"Bearer {initial_token}"}),
                    timeout=5,
                )
            self.assertEqual(ctx_stale.exception.code, 401)

            new_health = colab_launch.verify_worker_public_health(base_url, rotated_token, timeout_sec=5, attempts=1)
            self.assertEqual(new_health["token_fingerprint"], rot_payload["token_fingerprint"])

            # 5. Video generation job succeeds using rotated token
            gen_req = Request(
                f"{base_url}/api/v1/generate",
                method="POST",
                data=json.dumps(
                    {
                        "project_id": "ngrok_gen_test",
                        "title": "Ngrok Auth Gen Test",
                        "prompt": "Warm sunrise glowing over mountain lake.",
                        "visual_style": "Cinematic Realism",
                        "width": 128,
                        "height": 72,
                        "total_duration_sec": 2,
                        "window_sec": 2,
                        "require_photorealistic": False,
                    }
                ).encode("utf-8"),
                headers={
                    "Authorization": f"Bearer {rotated_token}",
                    "Content-Type": "application/json",
                },
            )
            with urlopen(gen_req, timeout=10) as resp:
                self.assertEqual(resp.status, 202)
                job = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(job["job_id"].startswith("wjob_"))
        finally:
            server.shutdown()
            server.server_close()

    def test_managed_tunnel_reconnects_and_reuses_static_domain_without_leaking_secrets(self) -> None:
        server, state, _ = colab_launch.start_background_worker(
            host="127.0.0.1",
            port=0,
            storage_dir=self.storage_dir,
            checkpoint_dir=self.ckpt_dir,
            token="flk_ManagedReconnectTestToken1234",
        )
        port = server.server_address[1]
        real_local_url = f"http://127.0.0.1:{port}"
        static_domain = "stable-facelook.ngrok-free.app"
        secret_ngrok = "2qTopSecretNgrokReconnectToken"

        health_calls = {"count": 0}
        launch_calls = []

        class MockListener:
            def __init__(self, idx: int):
                self.idx = idx
                self.closed = False

            def close(self):
                self.closed = True

        orig_verify = colab_launch.verify_worker_public_health

        def fake_verify(url, tok, timeout_sec=20, attempts=4, retry_delay_sec=1.5):
            health_calls["count"] += 1
            if health_calls["count"] == 1:
                raise RuntimeError("Simulated tunnel drop")
            # Confirm HTTP worker on real port is actually healthy
            return orig_verify(real_local_url, tok, timeout_sec=5, attempts=1)

        def fake_launch(port=8787, authtoken=None, domain=None, timeout_sec=30):
            launch_calls.append({"port": port, "authtoken": authtoken, "domain": domain})
            return MockListener(len(launch_calls)), f"https://{domain}", {
                "static_domain": domain,
                "is_static_domain": True,
            }

        stdout_buf = io.StringIO()
        with patch.object(colab_launch, "verify_worker_public_health", side_effect=fake_verify), patch.object(
            colab_launch, "launch_ngrok_tunnel", side_effect=fake_launch
        ), patch.object(colab_launch, "close_ngrok_tunnel"), contextlib.redirect_stdout(stdout_buf):
            summary = colab_launch.run_managed_worker_tunnel(
                server=server,
                state=state,
                listener=MockListener(0),
                public_url=f"https://{static_domain}",
                port=port,
                authtoken=secret_ngrok,
                domain=static_domain,
                poll_interval_sec=0.0,
                max_cycles=2,
                sleep_fn=lambda _: None,
            )

        self.assertEqual(summary["reconnects"], 1)
        self.assertEqual(summary["public_url"], f"https://{static_domain}")
        self.assertEqual(len(launch_calls), 1)
        self.assertEqual(launch_calls[0]["domain"], static_domain)
        self.assertNotIn(secret_ngrok, stdout_buf.getvalue())
        self.assertNotIn("flk_ManagedReconnectTestToken1234", stdout_buf.getvalue())

    def test_notebook_never_prints_tokens_and_step2_preserves_checkpoints_and_videos(self) -> None:
        nb_path = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "colab", "FaceLook_Colab_GPU_Worker.ipynb")
        )
        with open(nb_path, "r", encoding="utf-8") as fh:
            nb = json.load(fh)
        joined = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
        self.assertNotIn('print("Worker Token   :", cfg["token"])', joined)
        self.assertNotIn('print("Bearer Token    :", cfg["token"])', joined)
        self.assertNotIn("{cfg['token']}", joined)
        self.assertNotIn("cloudflared", joined)
        self.assertNotIn("trycloudflare", joined)
        self.assertIn("facelook://pair", joined)
        self.assertIn("NGROK_AUTHTOKEN", joined)

        # Execute Step 2 cell twice and ensure existing checkpoints and videos survive intact
        code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
        cell2_src = "".join(code_cells[1]["source"])
        orig_cwd = os.getcwd()
        orig_sys_path = list(sys.path)
        try:
            with tempfile.TemporaryDirectory() as sandbox:
                patched = cell2_src.replace('"/content"', f'"{sandbox}"')
                exec(compile(patched, "cell2_pass1.py", "exec"), {})
                ckpt_marker = os.path.join(sandbox, "fl_vision_engine", "checkpoints", "cached_model.bin")
                video_marker = os.path.join(sandbox, "fl_worker_storage", "colab_actor_proof.mp4")
                with open(ckpt_marker, "wb") as fh:
                    fh.write(b"WAN21_WEIGHTS_KEEP")
                with open(video_marker, "wb") as fh:
                    fh.write(b"MP4_VIDEO_KEEP")

                exec(compile(patched, "cell2_pass2.py", "exec"), {})
                with open(ckpt_marker, "rb") as fh:
                    self.assertEqual(fh.read(), b"WAN21_WEIGHTS_KEEP")
                with open(video_marker, "rb") as fh:
                    self.assertEqual(fh.read(), b"MP4_VIDEO_KEEP")
        finally:
            os.chdir(orig_cwd)
            sys.path[:] = orig_sys_path

    def test_bearer_token_never_stored_in_google_drive_and_route_diagnostics_work(self) -> None:
        with self.assertRaises(ValueError):
            colab_launch.load_or_rotate_worker_token(
                storage_dir="/content/drive/MyDrive/fl_worker_storage",
                force_rotate=True,
            )

        tok, _ = colab_launch.load_or_rotate_worker_token(
            storage_dir=self.storage_dir,
            force_rotate=True,
        )
        server, _, _ = colab_launch.start_background_worker(
            host="127.0.0.1",
            port=0,
            storage_dir=self.storage_dir,
            checkpoint_dir=self.ckpt_dir,
            token=tok,
        )
        port = server.server_address[1]
        base_url = f"http://127.0.0.1:{port}"
        try:
            diag = colab_launch.diagnose_worker_routes(base_url, tok, timeout_sec=5)
            self.assertTrue(diag["worker_connected"])
            self.assertEqual(diag["routes"]["/api/v1/health"], 200)
            self.assertEqual(diag["routes"]["/api/v1/health/"], 200)
            self.assertIn("t2v_ready", diag)
            self.assertIn("i2v_ready", diag)
            self.assertNotIn(tok, json.dumps(diag))
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
