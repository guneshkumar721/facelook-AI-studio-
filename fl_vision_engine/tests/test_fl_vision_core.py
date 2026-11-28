"""
Unit and Integration Tests for FL-Vision Engine 1.0 (Pure Python + Hardware/Checkpoint/Orchestrator).
Distinguishes clearly between unit tests, integration tests, and PyTorch GPU tests.
"""

import os
import tempfile
import unittest

from fl_vision.core.checkpoint_manager import CheckpointManager, ModelCheckpointRecord
from fl_vision.core.hardware import probe_compute_capabilities
from fl_vision.core.orchestrator import FLVisionOrchestrator
from fl_vision.data.dataset_tools import prepare_and_validate_dataset
from fl_vision.engines.render import build_srt_subtitles, validate_mp4_container, write_pcm_wav_bed
from fl_vision.engines.scene_intelligence import FLSceneIntelligence
from fl_vision.model.fl_conditioning import deterministic_prompt_tokens
from fl_vision.training.benchmark import run_architecture_benchmark
from fl_vision.worker.server import SlidingWindowRateLimiter, sanitize_id, verify_bearer_token


class TestFLVisionEngine(unittest.TestCase):
    def test_30_minute_storyboard_150_scenes(self):
        intel = FLSceneIntelligence()
        plan = intel.plan_storyboard(
            project_id="proj_30m",
            title="Dawn Over Karakoram",
            prompt="A lone traveler crosses snowy mountain passes at sunrise. Lanterns glow in the valley.",
            mode="story2video",
            target_minutes=30,
            scene_duration_sec=12,
            visual_style="Cinematic Realism",
        )
        self.assertEqual(len(plan.scenes), 150)
        self.assertEqual(sum(s.duration_sec for s in plan.scenes), 1800)
        anchors = {s.continuity_anchor for s in plan.scenes}
        self.assertEqual(len(anchors), 1)

    def test_prompt_tokenization_deterministic(self):
        t1 = deterministic_prompt_tokens("Neon rain over Tokyo street")
        t2 = deterministic_prompt_tokens("Neon rain over Tokyo street")
        self.assertEqual(len(t1), 77)
        self.assertEqual(t1, t2)
        self.assertEqual(t1[0], 1)

    def test_resumable_orchestrator_retry_and_pause(self):
        with tempfile.TemporaryDirectory() as tmp:
            intel = FLSceneIntelligence()
            plan = intel.plan_storyboard("proj_resume", "Test Film", "Ocean waves at twilight.", target_minutes=1, scene_duration_sec=20)
            orch = FLVisionOrchestrator(tmp)
            attempts = {"sc1": 0}

            def flaky_gen(scene, proj_dir):
                clip_path = os.path.join(proj_dir, f"{scene.scene_id}.mp4")
                if scene.scene_index == 0 and attempts["sc1"] == 0:
                    attempts["sc1"] += 1
                    raise RuntimeError("Transient CUDA OOM")
                with open(clip_path, "wb") as fh:
                    fh.write(b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isommoov")
                return clip_path

            state = orch.run_resumable_scenes(plan, flaky_gen, max_retries=1)
            self.assertEqual(state.status, "ready_to_render")
            self.assertEqual(state.completed_scenes, 3)
            self.assertEqual(plan.scenes[0].retry_count, 1)

    def test_srt_wav_and_mp4_validation(self):
        intel = FLSceneIntelligence()
        plan = intel.plan_storyboard("proj_srt", "Sub Test", "First shot. Second shot.", target_minutes=1, scene_duration_sec=20)
        srt = build_srt_subtitles(plan.scenes)
        self.assertIn("00:00:00,000 --> 00:00:20,000", srt)
        self.assertIn("00:00:20,000 --> 00:00:40,000", srt)

        with tempfile.TemporaryDirectory() as tmp:
            wav_path = os.path.join(tmp, "voice.wav")
            write_pcm_wav_bed(wav_path, 1.0)
            self.assertTrue(os.path.exists(wav_path) and os.path.getsize(wav_path) > 44)

            bad_mp4 = os.path.join(tmp, "bad.mp4")
            with open(bad_mp4, "wb") as fh:
                fh.write(b"not a real mp4")
            self.assertFalse(validate_mp4_container(bad_mp4))

            good_mp4 = os.path.join(tmp, "good.mp4")
            with open(good_mp4, "wb") as fh:
                fh.write(b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isommoov\x00\x00")
            self.assertTrue(validate_mp4_container(good_mp4))

    def test_dataset_validation_and_checkpoints(self):
        with tempfile.TemporaryDirectory() as tmp:
            v1 = os.path.join(tmp, "clip_01.mp4")
            t1 = os.path.join(tmp, "clip_01.txt")
            with open(v1, "wb") as fh:
                fh.write(b"0" * 2048)
            with open(t1, "w", encoding="utf-8") as fh:
                fh.write("Mountain river flowing fast")

            manifest = os.path.join(tmp, "out", "manifest.jsonl")
            rep = prepare_and_validate_dataset(tmp, manifest)
            self.assertEqual(rep.valid_samples, 1)
            self.assertEqual(rep.missing_captions, 0)

            mgr = CheckpointManager(os.path.join(tmp, "ckpts"))
            sha = mgr.compute_sha256(v1)
            mgr.register_checkpoint(
                ModelCheckpointRecord(
                    model_id="fl-dit-1.0",
                    version="1.0.0",
                    architecture="FL-DiT",
                    ownership="facelook_owned",
                    license_spdx="Apache-2.0",
                    is_trained=False,
                    training_steps=0,
                    checkpoint_path=v1,
                    sha256=sha,
                    quantization="fp32",
                )
            )
            loaded = mgr.get_checkpoint("fl-dit-1.0")
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded.sha256, sha)

    def test_worker_security_and_hardware_probe(self):
        self.assertTrue(verify_bearer_token("Bearer secret123", "secret123"))
        self.assertFalse(verify_bearer_token("Bearer wrong", "secret123"))
        self.assertEqual(sanitize_id("proj_01-abc"), "proj_01-abc")
        with self.assertRaises(ValueError):
            sanitize_id("../etc/passwd")

        limiter = SlidingWindowRateLimiter(max_per_minute=2)
        self.assertTrue(limiter.allow("127.0.0.1"))
        self.assertTrue(limiter.allow("127.0.0.1"))
        self.assertFalse(limiter.allow("127.0.0.1"))

        caps = probe_compute_capabilities(".")
        self.assertGreaterEqual(caps.cpu_cores, 1)
        bench = run_architecture_benchmark()
        self.assertEqual(bench["engine"], "FL-Vision Engine 1.0")


if __name__ == "__main__":
    unittest.main()
