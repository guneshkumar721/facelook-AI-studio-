"""
Round 2 Verification Suite:
1. Learned Neural Video Inference (Text-to-Video & Image-to-Video from restored trained checkpoint)
2. Live Self-Hosted Worker HTTP Server (Auth, Submit, Progress, Fail+Retry, MP4 Export)
3. 30-Minute (150-Scene) Pipeline Scheduling, Pause, Resume, Scene Regen, and Real FFmpeg MP4 Assembly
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

from fl_vision.core.orchestrator import FLVisionOrchestrator
from fl_vision.data.dataset_tools import extract_frames_ffmpeg
from fl_vision.engines.micro_infer import run_learned_micro_inference
from fl_vision.engines.render import FLRenderEngine, validate_mp4_container
from fl_vision.engines.scene_intelligence import FLSceneIntelligence
from fl_vision.model.fl_micro_net import FLMicroNet
from fl_vision.training.train_micro import build_reproducible_video_dataset, train_micro_model
from fl_vision.worker.server import WorkerRuntimeState, create_stdlib_server


REPO_CKPT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "checkpoints"))
TRAINED_CKPT = os.path.join(REPO_CKPT_DIR, "fl_micronet_v1.0.0.flckpt.json")


class TestRound2LearnedAndPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not os.path.exists(TRAINED_CKPT):
            ds = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "experiments", "micro_dataset"))
            manifest = build_reproducible_video_dataset(ds)
            train_micro_model(manifest, REPO_CKPT_DIR, epochs=10)

    def test_learned_text2video_and_image2video_mp4_export(self):
        restored = FLMicroNet.load_checkpoint(TRAINED_CKPT)
        self.assertTrue(restored.is_trained)
        self.assertGreater(restored.training_steps, 100)

        with tempfile.TemporaryDirectory() as tmp:
            # 1. Text-to-Video learned inference
            t2v_mp4 = os.path.join(tmp, "learned_t2v.mp4")
            res_t2v = run_learned_micro_inference(
                checkpoint_path=TRAINED_CKPT,
                prompt="Glowing cyan orb drifting right over dark navy horizon",
                output_mp4_path=t2v_mp4,
                duration_sec=2,
                fps=8,
                export_width=256,
                export_height=256,
            )
            self.assertTrue(res_t2v.mp4_valid)
            self.assertEqual(res_t2v.ffprobe_codec, "h264")
            self.assertGreater(res_t2v.temporal_consistency_psnr, 20.0)
            self.assertGreater(res_t2v.file_size_bytes, 1000)

            # 2. Image-to-Video learned inference conditioned on extracted frame
            ds_clip = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "experiments", "micro_dataset", "indigo_wave_up.mp4"))
            ref_frames = extract_frames_ffmpeg(ds_clip, os.path.join(tmp, "ref"), fps=8, width=32, height=32, fmt="ppm")
            i2v_mp4 = os.path.join(tmp, "learned_i2v.mp4")
            res_i2v = run_learned_micro_inference(
                checkpoint_path=TRAINED_CKPT,
                prompt="Luminous indigo aurora rising upward",
                output_mp4_path=i2v_mp4,
                duration_sec=2,
                fps=8,
                export_width=256,
                export_height=256,
                ref_image_path=ref_frames[0],
            )
            self.assertEqual(res_i2v.mode, "image2video")
            self.assertTrue(res_i2v.mp4_valid)
            self.assertEqual(res_i2v.ffprobe_codec, "h264")

    def test_live_worker_http_auth_fail_retry_and_mp4_download(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = WorkerRuntimeState(
                storage_dir=os.path.join(tmp, "storage"),
                checkpoint_dir=REPO_CKPT_DIR,
                expected_token="test-token-round2",
                rate_limit=600,
            )
            server = create_stdlib_server("127.0.0.1", 0, state)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{port}"
            headers = {"Authorization": "Bearer test-token-round2", "Content-Type": "application/json"}

            try:
                # Unauthorized check
                req_unauth = urllib.request.Request(f"{base}/api/v1/health")
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(req_unauth)
                self.assertEqual(ctx.exception.code, 401)

                # Health check
                req_health = urllib.request.Request(f"{base}/api/v1/health", headers=headers)
                with urllib.request.urlopen(req_health) as resp:
                    health = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(health["learned_model_ready"])

                # Submit 2-scene project
                submit_body = json.dumps({
                    "project_id": "proj_live_01",
                    "title": "Live Worker Film",
                    "prompt": "Glowing cyan orb drifting right. Warm amber sun pulsing.",
                    "mode": "text2video",
                    "target_minutes": 1,
                    "scene_duration_sec": 4,
                    "scenes": [
                        {"scene_id": "sc_1", "title": "Scene 1", "visual_prompt": "Glowing cyan orb drifting right", "duration_sec": 2},
                        {"scene_id": "sc_2", "title": "Scene 2", "visual_prompt": "Warm amber sun pulsing", "duration_sec": 2},
                    ],
                }).encode("utf-8")
                req_sub = urllib.request.Request(f"{base}/api/v1/projects/submit", data=submit_body, headers=headers, method="POST")
                with urllib.request.urlopen(req_sub) as resp:
                    sub_res = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(sub_res["scene_count"], 2)

                # Start job with intentional failure on scene index 1
                start_body = json.dumps({"project_id": "proj_live_01", "simulate_fail_scene_index": 1, "width": 128, "height": 128}).encode("utf-8")
                req_start = urllib.request.Request(f"{base}/api/v1/jobs/start", data=start_body, headers=headers, method="POST")
                with urllib.request.urlopen(req_start) as resp:
                    job = json.loads(resp.read().decode("utf-8"))
                job_id = job["job_id"]

                # Poll until failed
                for _ in range(180):
                    with urllib.request.urlopen(urllib.request.Request(f"{base}/api/v1/jobs/{job_id}", headers=headers)) as resp:
                        job_state = json.loads(resp.read().decode("utf-8"))
                    if job_state["status"] in ("failed", "completed"):
                        break
                    time.sleep(0.5)
                self.assertEqual(job_state["status"], "failed")
                self.assertEqual(job_state["scenes"][0]["status"], "completed")
                self.assertEqual(job_state["scenes"][1]["status"], "failed")

                # Retry failed job
                req_retry = urllib.request.Request(f"{base}/api/v1/jobs/{job_id}/retry", data=b"{}", headers=headers, method="POST")
                urllib.request.urlopen(req_retry).read()

                for _ in range(180):
                    with urllib.request.urlopen(urllib.request.Request(f"{base}/api/v1/jobs/{job_id}", headers=headers)) as resp:
                        job_state = json.loads(resp.read().decode("utf-8"))
                    if job_state["status"] == "completed":
                        break
                    time.sleep(0.5)
                self.assertEqual(job_state["status"], "completed")
                self.assertTrue(job_state["export_ready"])

                # Download MP4 and verify
                dl_mp4 = os.path.join(tmp, "downloaded_worker.mp4")
                with urllib.request.urlopen(urllib.request.Request(f"{base}/api/v1/exports/proj_live_01", headers=headers)) as resp:
                    with open(dl_mp4, "wb") as fh:
                        fh.write(resp.read())
                self.assertTrue(validate_mp4_container(dl_mp4))
            finally:
                server.shutdown()
                server.server_close()

    def test_30_minute_150_scene_pause_resume_regen_and_ffmpeg_concat(self):
        intel = FLSceneIntelligence()
        plan = intel.plan_storyboard(
            project_id="proj_30m_e2e",
            title="30 Min Verification",
            prompt="Dawn over snowy peaks. River winds through pine valley.",
            mode="story2video",
            target_minutes=30,
            scene_duration_sec=12,
        )
        self.assertEqual(len(plan.scenes), 150)

        # Build one real 12-second valid H.264 clip via ffmpeg and reuse it as test asset for 150-scene assembly
        with tempfile.TemporaryDirectory() as tmp:
            seed_clip = os.path.join(tmp, "seed_12s.mp4")
            subprocess.run(
                [
                    "ffmpeg", "-y", "-f", "lavfi", "-i", "color=c=#0B1020:s=128x128:r=4:d=12",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", seed_clip,
                ],
                capture_output=True, check=True,
            )
            orch = FLVisionOrchestrator(tmp)
            state_flags = {"paused_once": False, "failed_75": False}

            def should_pause():
                done = sum(1 for s in plan.scenes if s.status == "completed")
                if done == 40 and not state_flags["paused_once"]:
                    state_flags["paused_once"] = True
                    return True
                return False

            def asset_gen(scene, proj_dir):
                if scene.scene_index == 74 and not state_flags["failed_75"]:
                    state_flags["failed_75"] = True
                    raise RuntimeError("Simulated transient OOM at scene 75")
                out = os.path.join(proj_dir, f"{scene.scene_id}.mp4")
                with open(seed_clip, "rb") as src, open(out, "wb") as dst:
                    dst.write(src.read())
                return out

            # Phase 1: stops at 40 scenes (paused)
            res1 = orch.run_resumable_scenes(plan, asset_gen, max_retries=1, should_pause=should_pause)
            self.assertEqual(res1.status, "paused")
            self.assertEqual(res1.completed_scenes, 40)

            # Phase 2: resumes from disk and finishes all 150 scenes (auto-retrying scene 75)
            reloaded = orch.load_storyboard("proj_30m_e2e")
            res2 = orch.run_resumable_scenes(reloaded, asset_gen, max_retries=1)
            self.assertEqual(res2.status, "ready_to_render")
            self.assertEqual(res2.completed_scenes, 150)

            # Phase 3: single-scene regeneration on scene 10
            reloaded.scenes[9].status = "pending"
            res3 = orch.run_resumable_scenes(reloaded, asset_gen, max_retries=1)
            self.assertEqual(res3.completed_scenes, 150)

            # Phase 4: real FFmpeg concatenation into 1800-second (30-min) MP4
            final_mp4 = os.path.join(tmp, "proj_30m_final.mp4")
            clips = [s.clip_path for s in reloaded.scenes]
            FLRenderEngine().concat_scenes_ffmpeg(clips, final_mp4)
            self.assertTrue(validate_mp4_container(final_mp4))
            probe = subprocess.run(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", final_mp4],
                capture_output=True, text=True, check=True,
            )
            dur = float(json.loads(probe.stdout)["format"]["duration"])
            self.assertGreaterEqual(dur, 1795.0)


if __name__ == "__main__":
    unittest.main()
