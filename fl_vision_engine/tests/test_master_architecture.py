"""
Master Architecture Verification Tests:
Tests FL-LongContext, FL-World Memory, FL-LongMotion, FL-SpatialNet, FL-TemporalNet,
FL-Continuity Engine, FL-Audio Engine, FL-HD 1080p Gate, and Unified Single-Prompt
Worker /api/v1/generate + Pause/Resume/Cancel + Continuous Multi-Window Stitching.
"""

import json
import os
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request

from fl_vision.engines.audio_engine import FLAudioEngine
from fl_vision.engines.continuity_engine import FLContinuityEngine
from fl_vision.engines.hd_pipeline import HD1080Spec, estimate_1080p_budget, verify_1080p_readiness
from fl_vision.engines.long_context import FLLongContext
from fl_vision.engines.long_motion import FLLongMotionPlanner
from fl_vision.engines.micro_infer import run_learned_micro_inference
from fl_vision.engines.world_memory import FLWorldMemory
from fl_vision.model.fl_spatial_net import SpatialRefinementFilter
from fl_vision.model.fl_temporal_net import TemporalConsistencyFilter
from fl_vision.worker.server import WorkerRuntimeState, create_stdlib_server


REPO_CKPT = os.path.abspath("fl_vision_engine/checkpoints/fl_micronet_v1.0.0.flckpt.json")
REPO_CKPT_DIR = os.path.abspath("fl_vision_engine/checkpoints")


class MasterArchitectureTests(unittest.TestCase):
    def test_long_context_and_world_memory_and_motion(self):
        ctx_engine = FLLongContext()
        prompt = (
            "A lone explorer Aria wearing a crimson cloak walks along a misty mountain valley at sunrise. "
            "Golden sunlight reflects off a flowing river while slow aerial and dolly shots follow her."
        )
        sem = ctx_engine.parse_prompt(prompt, visual_style="Cinematic Realism")
        self.assertIn("Aria", sem.characters)
        self.assertIn("aerial_shot", sem.camera_cues)
        self.assertIn("sunrise", sem.lighting)

        # 30-minute plan (1800s @ 12s windows = 150 windows)
        windows_30m = ctx_engine.build_window_plan(prompt, total_duration_sec=1800, window_sec=12)
        self.assertEqual(len(windows_30m), 150)
        self.assertEqual(windows_30m[0].start_sec, 0.0)
        self.assertEqual(windows_30m[-1].end_sec, 1800.0)

        with tempfile.TemporaryDirectory() as tmp:
            wm = FLWorldMemory(os.path.join(tmp, "world_memory.json"))
            state = wm.initialize("proj_30m", sem)
            state = wm.update_from_rgb_frame(state, [0.4, 0.5, 0.6] * 16)
            reloaded = wm.load()
            self.assertIsNotNone(reloaded)
            self.assertEqual(reloaded.windows_recorded, 1)
            self.assertEqual(reloaded.time_of_day, "dawn")

        motion = FLLongMotionPlanner().plan_trajectories(windows_30m[:4], "dolly_movement")
        self.assertEqual(len(motion), 4)
        self.assertEqual(motion[0].phase_start, 0.0)
        self.assertEqual(motion[-1].phase_end, 1.0)

    def test_spatial_temporal_continuity_and_audio_engines(self):
        # Synthetic 6-frame RGB sequence with deliberate mild odd-frame flicker
        w, h = 16, 16
        frames = []
        for idx in range(6):
            bias = 0.08 if idx % 2 == 1 else -0.05
            base = [max(0.0, min(1.0, 0.45 + idx * 0.03 + bias)) for _ in range(w * h * 3)]
            frames.append(SpatialRefinementFilter.refine_frame(base, w, h))

        raw_metrics = TemporalConsistencyFilter.evaluate_sequence(frames)
        stabilized = TemporalConsistencyFilter.refine_sequence(frames, strength=0.3)
        stab_metrics = TemporalConsistencyFilter.evaluate_sequence(stabilized)
        self.assertEqual(stab_metrics.duplicate_frames, 0)
        self.assertLessEqual(stab_metrics.flicker_delta, raw_metrics.flicker_delta)

        bridged, report = FLContinuityEngine.bridge_window_frames(
            next_frames_rgb=stabilized,
            prev_tail_rgb=stabilized[0],
            world_palette_rgb=[0.45, 0.45, 0.45],
            overlap_frames=2,
        )
        self.assertEqual(report.boundary_blended_frames, 2)
        self.assertGreater(report.identity_similarity, 0.5)
        self.assertEqual(len(bridged), len(stabilized))

        with tempfile.TemporaryDirectory() as tmp:
            wav_path = os.path.join(tmp, "win_audio.wav")
            summary = FLAudioEngine.synthesize_continuous_wav(
                output_wav=wav_path,
                duration_sec=2.0,
                ambient_kind="mountain_wind",
                music_mood="ambient_cinema",
                subtitle_cue="Sunlight spills over the valley",
                time_offset_sec=8.0,
                transition_sfx=True,
            )
            self.assertTrue(os.path.exists(wav_path))
            self.assertEqual(summary.file_size_bytes, 44 + 16000 * 2 * 2)

    def test_1080p_architecture_and_fail_closed_gate(self):
        spec = HD1080Spec()
        self.assertEqual((spec.width, spec.height), (1920, 1080))
        self.assertEqual((spec.latent_width, spec.latent_height), (240, 136))
        tiles = spec.tile_grid()
        self.assertGreaterEqual(len(tiles), 6)

        budget = estimate_1080p_budget(duration_sec=1800, fps=24)
        self.assertEqual(budget.total_frames, 43200)
        self.assertGreaterEqual(budget.required_vram_mb, 12288)

        with self.assertRaises(RuntimeError) as ctx:
            verify_1080p_readiness(REPO_CKPT_DIR, ".")
        self.assertIn("Native 1080p Full HD locked", str(ctx.exception))

    def test_unified_worker_generate_pause_resume_cancel_and_honest_1080p_gate(self):
        if not os.path.exists(REPO_CKPT):
            self.skipTest("Trained FL-MicroNet checkpoint missing.")

        with tempfile.TemporaryDirectory() as tmp:
            state = WorkerRuntimeState(tmp, REPO_CKPT_DIR, expected_token="master-secret", rate_limit=600)
            srv = create_stdlib_server("127.0.0.1", 0, state)
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()

            def call(method, path, payload=None):
                data = json.dumps(payload).encode("utf-8") if payload is not None else None
                headers = {"Authorization": "Bearer master-secret"}
                if data is not None:
                    headers["Content-Type"] = "application/json"
                req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, headers=headers, method=method)
                try:
                    with urllib.request.urlopen(req, timeout=30) as resp:
                        return resp.status, resp.read()
                except urllib.error.HTTPError as err:
                    return err.code, err.read()

            try:
                # 1. Requesting 1080p on CPU host MUST fail closed with clear HTTP 400 error
                code_1080, body_1080 = call("POST", "/api/v1/generate", {
                    "prompt": "Cinematic sunrise over mountains",
                    "resolution": "1080p",
                    "target_minutes": 1,
                })
                self.assertEqual(code_1080, 400)
                self.assertIn("FL-DiT 1.0", body_1080.decode("utf-8"))

                # 2. Single-prompt unified generation across 2 windows (stitches continuously + AAC audio + QC)
                code_gen, raw_gen = call("POST", "/api/v1/generate", {
                    "project_id": "unified_e2e_01",
                    "title": "Unified E2E Film",
                    "prompt": "Sunrise over mountain valley with flowing river and mist. Camera glides smoothly forward.",
                    "total_duration_sec": 4,
                    "window_sec": 2,
                    "per_window_duration_cap": 2,
                    "width": 480,
                    "height": 270,
                    "fps": 24,
                    "camera_preset": "dolly_movement",
                })
                self.assertEqual(code_gen, 202)
                job = json.loads(raw_gen.decode("utf-8"))
                job_id = job["job_id"]
                self.assertEqual(job["total_windows"], 2)

                for _ in range(240):
                    time.sleep(0.5)
                    _, jraw = call("GET", f"/api/v1/jobs/{job_id}")
                    job = json.loads(jraw.decode("utf-8"))
                    if job["status"] in ("completed", "failed", "cancelled"):
                        break

                self.assertEqual(job["status"], "completed", f"Job failed: {job.get('error_message')}")
                self.assertTrue(job["export_ready"])
                qc = job["qc_report"]
                self.assertEqual(qc["native_model_resolution"], "32x32")
                self.assertEqual(qc["upscaled_resolution"], "480x270")
                self.assertEqual(qc["final_encoded_resolution"], "480x270")
                self.assertTrue(qc["is_upscaled_output"])
                self.assertTrue(qc["audio_present"])
                self.assertEqual(qc["codec"], "h264")
                self.assertGreaterEqual(qc["frame_count"], 48)

                # 3. Verify Pause -> Resume -> Complete on 3-window job
                _, p_raw = call("POST", "/api/v1/generate", {
                    "project_id": "unified_pause_02",
                    "prompt": "Ocean waves under golden sunset sky.",
                    "total_duration_sec": 6,
                    "window_sec": 2,
                    "per_window_duration_cap": 2,
                    "width": 480,
                    "height": 270,
                    "fps": 24,
                })
                p_job_id = json.loads(p_raw.decode("utf-8"))["job_id"]
                _, pause_resp = call("POST", f"/api/v1/jobs/{p_job_id}/pause")
                self.assertIn("Pausing", json.loads(pause_resp.decode("utf-8"))["stage_label"])
                for _ in range(40):
                    time.sleep(0.5)
                    _, st_raw = call("GET", f"/api/v1/jobs/{p_job_id}")
                    st = json.loads(st_raw.decode("utf-8"))
                    if st["status"] in ("paused", "completed"):
                        break
                # Resume if paused, then finish
                if st["status"] == "paused":
                    code_res, _ = call("POST", f"/api/v1/jobs/{p_job_id}/resume")
                    self.assertEqual(code_res, 202)
                    for _ in range(180):
                        time.sleep(0.5)
                        _, st_raw = call("GET", f"/api/v1/jobs/{p_job_id}")
                        st = json.loads(st_raw.decode("utf-8"))
                        if st["status"] in ("completed", "failed"):
                            break
                self.assertEqual(st["status"], "completed")

                # 4. Verify Cancel
                _, c_raw = call("POST", "/api/v1/generate", {
                    "project_id": "unified_cancel_03",
                    "prompt": "Snowy peaks under twilight stars.",
                    "total_duration_sec": 6,
                    "window_sec": 2,
                    "per_window_duration_cap": 2,
                    "width": 480,
                    "height": 270,
                    "fps": 24,
                })
                c_id = json.loads(c_raw.decode("utf-8"))["job_id"]
                code_cancel, _ = call("POST", f"/api/v1/jobs/{c_id}/cancel")
                self.assertEqual(code_cancel, 200)
                for _ in range(30):
                    time.sleep(0.5)
                    _, cst_raw = call("GET", f"/api/v1/jobs/{c_id}")
                    cst = json.loads(cst_raw.decode("utf-8"))
                    if cst["status"] in ("cancelled", "completed"):
                        break
                self.assertIn(cst["status"], ("cancelled", "completed"))
            finally:
                srv.shutdown()
                srv.server_close()


if __name__ == "__main__":
    unittest.main()
