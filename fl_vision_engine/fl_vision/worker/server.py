"""
FL-Vision Self-Hosted Worker HTTP Server (Zero-Budget GPU/CPU Node).
Supports both:
  1) Zero-dependency Python stdlib ThreadingHTTPServer (runs out-of-the-box on Python 3.10+)
  2) FastAPI ASGI app (`create_app()`) for production uvicorn workers

Endpoints:
  GET  /api/v1/health
  POST /api/v1/proof                     (Short Human-Actor Photorealistic Visual Proof)
  POST /api/v1/proof/start               (Async Background 2s Actor Proof Job -> /api/v1/jobs/{job_id})
  POST /api/v1/generate                  (Unified Single-Prompt Continuous Video Job)
  POST /api/v1/storyboard
  POST /api/v1/projects/submit
  POST /api/v1/jobs/start
  GET  /api/v1/jobs/{job_id}
  POST /api/v1/jobs/{job_id}/pause
  POST /api/v1/jobs/{job_id}/resume
  POST /api/v1/jobs/{job_id}/cancel
  POST /api/v1/jobs/{job_id}/retry
  GET  /api/v1/exports/{project_id}
  GET  /api/v1/exports/{project_id}/qc

Security:
  - Constant-time Bearer token check (FL_WORKER_TOKEN)
  - Sliding-window per-IP rate limiting
  - Upload/prompt size limits & strict ID sanitization
  - Fail-closed 720p/1080p/1440p/2160p hardware & trained checkpoint gate
"""

import base64
from collections import defaultdict, deque
import hashlib
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import re
import secrets
import threading
import time
from typing import Any, Dict, List, Optional
import uuid

from fl_vision.core.checkpoint_manager import CheckpointManager
from fl_vision.core.hardware import probe_compute_capabilities
from fl_vision.core.orchestrator import FLVisionOrchestrator
from fl_vision.engines.cinema_engine import (
    CINEMATIC_CAMERAS,
    CINEMATIC_RESOLUTIONS,
    SUPPORTED_FPS,
    get_supported_resolutions,
    inspect_video_quality,
)
from fl_vision.engines.diffusers_i2v import generate_diffusers_i2v, probe_diffusers_i2v_status
from fl_vision.engines.diffusers_cinema import (
    generate_photorealistic_cinema_clip,
    inspect_photorealistic_frame_texture,
    probe_photorealistic_cinema_status,
    run_short_actor_visual_proof,
)
from fl_vision.engines.hd_pipeline import estimate_1080p_budget
from fl_vision.engines.long_context import FLLongContext
from fl_vision.engines.long_motion import FLLongMotionPlanner
from fl_vision.engines.micro_infer import run_learned_micro_inference
from fl_vision.engines.render import FLRenderEngine, validate_mp4_container
from fl_vision.engines.scene_intelligence import FLSceneIntelligence, ScenePlan, StoryboardPlan
from fl_vision.engines.world_memory import FLWorldMemory


SAFE_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{3,64}$")
MAX_BODY_BYTES = 10 * 1024 * 1024  # 10 MB limit for project + ref image JSON
PHOTOREALISTIC_KEYWORDS = (
    "photoreal",
    "live-action",
    "live action",
    "bollywood",
    "real human",
    "real actor",
    "real actors",
    "lifelike human",
    "not cartoon",
    "no cartoon",
)


def _requires_photorealistic_backend(visual_style: str, prompt: str, explicit_flag: bool = False) -> bool:
    if explicit_flag:
        return True
    combined = f"{visual_style} {prompt}".lower()
    return any(kw in combined for kw in PHOTOREALISTIC_KEYWORDS)


def sanitize_id(raw: str) -> str:
    if not SAFE_ID_RE.match(raw):
        raise ValueError("Invalid identifier format.")
    return raw


class SlidingWindowRateLimiter:
    def __init__(self, max_per_minute: int = 300):
        self.max_per_minute = max_per_minute
        self._hits: Dict[str, deque] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, client_ip: str) -> bool:
        now = time.time()
        with self._lock:
            q = self._hits[client_ip]
            while q and (now - q[0]) > 60.0:
                q.popleft()
            if len(q) >= self.max_per_minute:
                return False
            q.append(now)
            return True


def token_fingerprint(token: str) -> str:
    if not token:
        return "none"
    digest = hashlib.sha256(token.encode("utf-8")).hexdigest()[:12]
    return f"sha256:{digest}"


def verify_bearer_token(auth_header: str, expected_token: str) -> bool:
    if not expected_token:
        return False
    if not auth_header or not auth_header.startswith("Bearer "):
        return False
    provided = auth_header[len("Bearer "):].strip()
    return hmac.compare_digest(provided, expected_token)


class WorkerRuntimeState:
    """Thread-safe job scheduler & persistent cross-window runner backed by disk checkpoints."""

    def __init__(self, storage_dir: str, checkpoint_dir: str, expected_token: str, rate_limit: int = 300):
        self.storage_dir = os.path.abspath(storage_dir)
        self.checkpoint_dir = os.path.abspath(checkpoint_dir)
        os.makedirs(self.storage_dir, exist_ok=True)
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        self.expected_token = expected_token
        self.limiter = SlidingWindowRateLimiter(rate_limit)
        self.scene_intel = FLSceneIntelligence()
        self.long_context = FLLongContext()
        self.long_motion = FLLongMotionPlanner()
        self.orchestrator = FLVisionOrchestrator(self.storage_dir)
        self.render_engine = FLRenderEngine()
        self.ckpt_mgr = CheckpointManager(self.checkpoint_dir)
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._job_flags: Dict[str, Dict[str, bool]] = {}
        self._pairing_codes: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()

    def issue_pairing_code(self, public_url: str = "", ttl_sec: int = 300) -> Dict[str, Any]:
        alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
        raw = "".join(secrets.choice(alphabet) for _ in range(16))
        formatted = f"{raw[0:4]}-{raw[4:8]}-{raw[8:12]}-{raw[12:16]}"
        ttl = max(60, min(900, int(ttl_sec)))
        now = time.time()
        with self._lock:
            self._pairing_codes = {
                k: v for k, v in self._pairing_codes.items() if v["expires_at"] > now
            }
            if len(self._pairing_codes) >= 3:
                oldest = min(self._pairing_codes.keys(), key=lambda k: self._pairing_codes[k]["created_at"])
                self._pairing_codes.pop(oldest, None)
            pid = uuid.uuid4().hex
            self._pairing_codes[pid] = {
                "normalized_code": raw,
                "worker_url": public_url.strip().rstrip("/"),
                "created_at": now,
                "expires_at": now + ttl,
                "failed_attempts": 0,
            }
        return {
            "code": formatted,
            "expires_in_sec": ttl,
            "worker_url": public_url.strip().rstrip("/"),
            "token_fingerprint": token_fingerprint(self.expected_token),
        }

    def exchange_pairing_code(self, provided_code: str) -> Dict[str, Any]:
        normalized = re.sub(r"[^A-Z0-9]", "", str(provided_code or "").upper())
        if len(normalized) < 8:
            raise PermissionError("Invalid or malformed pairing code.")
        now = time.time()
        with self._lock:
            self._pairing_codes = {
                k: v
                for k, v in self._pairing_codes.items()
                if v["expires_at"] > now and v["failed_attempts"] < 5
            }
            matched_id: Optional[str] = None
            for pid, entry in self._pairing_codes.items():
                if hmac.compare_digest(normalized, entry["normalized_code"]):
                    matched_id = pid
            if matched_id is not None:
                entry = self._pairing_codes.pop(matched_id)
                return {
                    "worker_url": entry["worker_url"],
                    "token": self.expected_token,
                    "token_fingerprint": token_fingerprint(self.expected_token),
                    "paired": True,
                }
            for entry in self._pairing_codes.values():
                entry["failed_attempts"] += 1
            self._pairing_codes = {
                k: v for k, v in self._pairing_codes.items() if v["failed_attempts"] < 5
            }
        raise PermissionError("Invalid, expired, or already used pairing code.")

    def rotate_token(self, new_token: Optional[str] = None) -> Dict[str, Any]:
        candidate = (new_token or "").strip() or f"flk_{secrets.token_urlsafe(24)}"
        if len(candidate) < 16:
            raise ValueError("Rotated worker token must be at least 16 characters.")
        with self._lock:
            self.expected_token = candidate
            os.environ["FL_WORKER_TOKEN"] = candidate
            self._pairing_codes.clear()
            secret_path = os.path.join(self.storage_dir, ".fl_worker_token")
            tmp_path = f"{secret_path}.tmp"
            with open(tmp_path, "w", encoding="utf-8") as fh:
                fh.write(candidate)
            try:
                os.chmod(tmp_path, 0o600)
            except OSError:
                pass
            os.replace(tmp_path, secret_path)
            try:
                os.chmod(secret_path, 0o600)
            except OSError:
                pass
        return {
            "token": candidate,
            "token_fingerprint": token_fingerprint(candidate),
            "rotated": True,
        }

    def get_active_learned_checkpoint(self) -> Optional[str]:
        records = self.ckpt_mgr.load_registry()
        for rec in reversed(records):
            if rec.is_trained and os.path.exists(rec.checkpoint_path):
                return rec.checkpoint_path
        return None

    def get_checkpoint_sha(self, ckpt_path: str) -> str:
        for rec in self.ckpt_mgr.load_registry():
            if os.path.abspath(rec.checkpoint_path) == os.path.abspath(ckpt_path):
                return rec.sha256
        return self.ckpt_mgr.compute_sha256(ckpt_path) if os.path.exists(ckpt_path) else ""

    def health_payload(self) -> Dict[str, Any]:
        caps = probe_compute_capabilities(self.storage_dir)
        records = [r.to_dict() for r in self.ckpt_mgr.load_registry() if r.is_trained]
        has_dit = any(r["model_id"] == "fl-dit-1.0" and r["is_trained"] for r in records)
        diffusers_status = probe_diffusers_i2v_status()
        photoreal_status = probe_photorealistic_cinema_status(self.storage_dir)

        # Keep T2V and I2V strictly separated so a T2V-only checkpoint (e.g. Wan2.1-T2V-1.3B)
        # never falsely reports GPU Neural I2V as READY.
        photoreal_i2v_ready = bool(photoreal_status.ready and photoreal_status.i2v_model)
        if diffusers_status["ready"]:
            active_i2v = f"diffusers_gpu ({diffusers_status['configured_model']})"
        elif photoreal_i2v_ready:
            active_i2v = f"GPU I2V Diffusion ({photoreal_status.i2v_model})"
        elif has_dit and caps.gpu_available:
            active_i2v = "fl-dit-1.0-gpu"
        else:
            active_i2v = "fl-micronet-1.0-cpu"

        neural_i2v_ready = bool(diffusers_status["ready"] or photoreal_i2v_ready or (has_dit and caps.gpu_available))
        t2v_ready = bool(photoreal_status.t2v_ready or (has_dit and caps.gpu_available))
        cuda_available = bool((caps.backend == "cuda" and caps.gpu_available) or photoreal_status.cuda_available)
        gpu_device_name = photoreal_status.gpu_device or caps.device_name
        gpu_vram_mb = int(photoreal_status.vram_mb or caps.vram_mb)
        weights_downloaded = bool(
            photoreal_status.weights_downloaded
            or diffusers_status["ready"]
            or has_dit
        )
        inference_ready = bool(photoreal_status.ready or diffusers_status["ready"] or (has_dit and caps.gpu_available))

        return {
            "status": "ok",
            "engine": "FL-Vision Engine 1.0 (Unified Long-Context & FL-Cinema)",
            "token_fingerprint": token_fingerprint(self.expected_token),
            "capabilities": caps.to_dict(),
            "cuda_available": cuda_available,
            "gpu_device": gpu_device_name,
            "vram_mb": gpu_vram_mb,
            "weights_downloaded": weights_downloaded,
            "model_loaded": photoreal_status.model_loaded,
            "inference_ready": inference_ready,
            "t2v_ready": t2v_ready,
            "i2v_ready": neural_i2v_ready,
            "t2v_model": photoreal_status.t2v_model,
            "i2v_model": photoreal_status.i2v_model or diffusers_status.get("configured_model", ""),
            "diagnostic_note": photoreal_status.diagnostic_note,
            "trained_models": records,
            "learned_model_ready": self.get_active_learned_checkpoint() is not None,
            "supported_resolutions": get_supported_resolutions(has_dit or photoreal_status.ready, caps.gpu_available, caps.vram_mb),
            "supported_fps": [24, 25, 30, 60],
            "max_duration_minutes": 180,
            "budget_1080p_30m": estimate_1080p_budget(1800, 24).to_dict(),
            "budget_1080p_180m": estimate_1080p_budget(10800, 24).to_dict(),
            "active_i2v_engine": active_i2v,
            "neural_i2v_ready": neural_i2v_ready,
            "photorealistic_ready": photoreal_status.ready,
            "photorealistic_backend": photoreal_status.backend_name,
            "photorealistic_missing": photoreal_status.missing_requirements,
            "photorealistic_spec": photoreal_status.to_dict(),
            "i2v_backends": [
                {
                    "id": "fl-micronet-1.0-cpu",
                    "ready": self.get_active_learned_checkpoint() is not None,
                    "reason": "32x32 CPU spatio-temporal prototype (non-photorealistic structural test only).",
                },
                {
                    "id": "fl-dit-1.0-gpu",
                    "ready": bool(has_dit and caps.gpu_available),
                    "reason": "Requires trained FL-DiT 1.0 + FL-3DVAE weights and CUDA GPU.",
                },
                {
                    "id": "diffusers-i2v",
                    "ready": bool(diffusers_status["ready"] or photoreal_i2v_ready),
                    "reason": diffusers_status["reason"] if not photoreal_i2v_ready else f"Configured: {photoreal_status.i2v_model}",
                },
            ],
        }

    def run_proof(self, body: Dict[str, Any]) -> Dict[str, Any]:
        pid = sanitize_id(str(body.get("project_id", f"proof_{uuid.uuid4().hex[:8]}")))
        prompt = str(body.get("prompt", "")).strip() or "Photorealistic Bollywood live-action human actor speaking expressively in cinematic lighting."
        width = max(64, int(body.get("width", 854)))
        height = max(64, int(body.get("height", 480)))
        fps = int(body.get("fps", 24))
        duration_sec = max(2, min(10, int(body.get("duration_sec", 2))))
        proj_dir = os.path.join(self.storage_dir, pid)
        os.makedirs(proj_dir, exist_ok=True)
        ref_path = self._save_reference_image(proj_dir, body.get("reference_image_base64"))
        proof_mp4 = os.path.join(proj_dir, "actor_proof.mp4")
        result = run_short_actor_visual_proof(
            prompt=prompt,
            out_mp4_path=proof_mp4,
            width=width,
            height=height,
            fps=fps,
            duration_sec=duration_sec,
            ref_image_path=ref_path,
            storage_dir=self.storage_dir,
        )
        result["project_id"] = pid
        result["proof_video_url"] = f"/api/v1/proof/{pid}/video" if result.get("verified") else ""
        return result

    def start_proof_job(self, body: Dict[str, Any]) -> Dict[str, Any]:
        pid = sanitize_id(str(body.get("project_id", f"proof_{uuid.uuid4().hex[:8]}")))
        prompt = str(body.get("prompt", "")).strip() or "Photorealistic Bollywood live-action human actor speaking expressively in cinematic lighting."
        width = max(64, int(body.get("width", 854)))
        height = max(64, int(body.get("height", 480)))
        fps = int(body.get("fps", 24))
        duration_sec = max(2, min(10, int(body.get("duration_sec", 2))))
        proj_dir = os.path.join(self.storage_dir, pid)
        os.makedirs(proj_dir, exist_ok=True)
        ref_path = self._save_reference_image(proj_dir, body.get("reference_image_base64"))

        job_id = f"wproof_{uuid.uuid4().hex[:10]}"
        job_record = {
            "job_id": job_id,
            "project_id": pid,
            "status": "queued",
            "stage_label": "Starting 2-second photorealistic human-actor proof...",
            "progress": 0.05,
            "completed_scenes": 0,
            "total_scenes": 1,
            "current_window": 1,
            "total_windows": 1,
            "model_checkpoint": "photorealistic_proof",
            "native_model_resolution": f"{width}x{height}",
            "upscaled_resolution": f"{width}x{height}",
            "final_encoded_resolution": f"{width}x{height}",
            "world_memory_summary": "",
            "error_message": "",
            "export_ready": False,
            "scenes": [],
            "proof_result": None,
        }
        with self._lock:
            self._jobs[job_id] = job_record
            self._job_flags[job_id] = {"pause": False, "cancel": False}

        t = threading.Thread(
            target=self._execute_proof_job,
            args=(job_id, pid, prompt, width, height, fps, duration_sec, ref_path),
            daemon=True,
        )
        t.start()
        return self.get_job(job_id)

    def _execute_proof_job(
        self,
        job_id: str,
        pid: str,
        prompt: str,
        width: int,
        height: int,
        fps: int,
        duration_sec: int,
        ref_path: Optional[str],
    ) -> None:
        with self._lock:
            rec = self._jobs[job_id]
            rec["status"] = "running"
            rec["stage_label"] = "Loading CUDA diffusion pipeline & generating 2s actor proof..."
            rec["progress"] = 0.25
        try:
            proj_dir = os.path.join(self.storage_dir, pid)
            os.makedirs(proj_dir, exist_ok=True)
            proof_mp4 = os.path.join(proj_dir, "actor_proof.mp4")
            result = run_short_actor_visual_proof(
                prompt=prompt,
                out_mp4_path=proof_mp4,
                width=width,
                height=height,
                fps=fps,
                duration_sec=duration_sec,
                ref_image_path=ref_path,
                storage_dir=self.storage_dir,
            )
            result["project_id"] = pid
            result["proof_video_url"] = f"/api/v1/proof/{pid}/video" if result.get("verified") else ""
            verified = bool(result.get("verified")) and bool(result.get("is_photorealistic"))
            with self._lock:
                rec["proof_result"] = result
                rec["model_checkpoint"] = str(result.get("model_name") or result.get("backend_used") or "photorealistic_proof")
                rec["native_model_resolution"] = str(result.get("native_resolution") or f"{width}x{height}")
                rec["completed_scenes"] = 1 if verified else 0
                rec["export_ready"] = verified
                rec["progress"] = 1.0
                rec["status"] = "completed" if verified else "failed"
                rec["stage_label"] = "2s Actor Proof PASSED" if verified else "2s Actor Proof Blocked/Failed"
                rec["error_message"] = "" if verified else str(result.get("message", "Photorealistic proof failed."))
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                rec["status"] = "failed"
                rec["stage_label"] = "2s Actor Proof Failed"
                rec["error_message"] = str(exc)

    def _validate_resolution_gate(self, export_width: int, export_height: int) -> None:
        caps = probe_compute_capabilities(self.storage_dir)
        records = [r for r in self.ckpt_mgr.load_registry() if r.is_trained]
        has_dit = any(r.model_id == "fl-dit-1.0" and r.is_trained for r in records)
        photoreal_ready = probe_photorealistic_cinema_status(self.storage_dir).ready
        short_side = min(export_width, export_height)
        long_side = max(export_width, export_height)
        if short_side > 480 or long_side > 854:
            allowed_specs = get_supported_resolutions(has_dit or photoreal_ready, caps.gpu_available, caps.vram_mb)
            matching_allowed = any(
                s["supported"] and short_side <= min(s["width"], s["height"]) and long_side <= max(s["width"], s["height"])
                for s in allowed_specs
            )
            if not matching_allowed:
                raise ValueError(
                    f"Requested resolution {export_width}x{export_height} is locked: "
                    "requires trained FL-DiT 1.0 or Diffusers GPU + VRAM (>=12288 MB for 1080p Full HD). "
                    "Never substituting upscaled low-res as native HD/1080p."
                )

    def _save_reference_image(self, proj_dir: str, ref_b64: Optional[str]) -> Optional[str]:
        if not isinstance(ref_b64, str) or not ref_b64.strip():
            return None
        raw = base64.b64decode(ref_b64.strip(), validate=True)
        if len(raw) > 5 * 1024 * 1024:
            raise ValueError("Reference image exceeds 5 MB limit.")
        ext = ".png" if raw.startswith(b"\x89PNG") else ".jpg"
        if raw.startswith(b"P6"):
            ext = ".ppm"
        ref_path = os.path.join(proj_dir, f"reference_input{ext}")
        with open(ref_path, "wb") as fh:
            fh.write(raw)
        return ref_path

    def submit_project(self, body: Dict[str, Any]) -> Dict[str, Any]:
        pid = sanitize_id(str(body.get("project_id", f"fl_{uuid.uuid4().hex[:8]}")))
        title = str(body.get("title", "FaceLook Film"))[:120]
        prompt = str(body.get("prompt", "")).strip()
        if len(prompt) < 3 or len(prompt) > 4000:
            raise ValueError("Prompt must be between 3 and 4000 characters.")
        mode = str(body.get("mode", "text2video"))
        target_minutes = max(1, min(180, int(body.get("target_minutes", 1))))
        scene_duration_sec = max(4, min(30, int(body.get("scene_duration_sec", 12))))
        visual_style = str(body.get("visual_style", "Cinematic Realism"))

        plan = self.scene_intel.plan_storyboard(
            project_id=pid,
            title=title,
            prompt=prompt,
            mode=mode,
            target_minutes=target_minutes,
            scene_duration_sec=scene_duration_sec,
            visual_style=visual_style,
        )
        custom_scenes = body.get("scenes")
        if isinstance(custom_scenes, list) and custom_scenes:
            plan.scenes = [
                ScenePlan(
                    scene_index=idx,
                    scene_id=sanitize_id(str(sc.get("scene_id", f"{pid}_sc_{idx + 1:03d}"))),
                    title=str(sc.get("title", f"Scene {idx + 1}"))[:120],
                    visual_prompt=str(sc.get("visual_prompt", prompt))[:2000],
                    continuity_anchor=str(sc.get("continuity_anchor", plan.scenes[0].continuity_anchor)),
                    camera_motion=str(sc.get("camera_motion", "dolly_movement")),
                    transition_in=str(sc.get("transition_in", "crossfade")),
                    duration_sec=max(2, min(30, int(sc.get("duration_sec", 4)))),
                    subtitle_text=str(sc.get("subtitle_text", title))[:200],
                )
                for idx, sc in enumerate(custom_scenes)
            ]

        proj_dir = os.path.join(self.storage_dir, pid)
        os.makedirs(proj_dir, exist_ok=True)
        self._save_reference_image(proj_dir, body.get("reference_image_base64"))
        self.orchestrator.save_storyboard(plan)
        return plan.to_dict()

    def generate_unified(self, body: Dict[str, Any]) -> Dict[str, Any]:
        """
        Unified Single-Prompt Pipeline:
        ONE prompt (+ optional ref image) -> FL-LongContext -> FL-World Memory -> FL-LongMotion ->
        internal checkpointed windows -> FL-MicroNet/FL-DiT + FL-SpatialNet + FL-TemporalNet +
        FL-Continuity Engine + FL-Audio Engine -> seamless MP4 + QC.
        """
        pid = sanitize_id(str(body.get("project_id", f"fl_{uuid.uuid4().hex[:8]}")))
        title = str(body.get("title", "FaceLook Continuous Film"))[:120]
        prompt = str(body.get("prompt", "")).strip()
        if len(prompt) < 3 or len(prompt) > 4000:
            raise ValueError("Prompt must be between 3 and 4000 characters.")

        mode = str(body.get("mode", "image2video" if body.get("reference_image_base64") else "text2video"))
        visual_style = str(body.get("visual_style", "Cinematic Realism"))
        require_photorealistic = _requires_photorealistic_backend(
            visual_style, prompt, bool(body.get("require_photorealistic", False))
        )

        if require_photorealistic:
            photoreal_status = probe_photorealistic_cinema_status(self.storage_dir)
            if not photoreal_status.ready:
                raise RuntimeError(
                    "Photorealistic Bollywood live-action cinema blocked (32x32 FL-MicroNet / 2.5D cartoons disabled): "
                    + " | ".join(photoreal_status.missing_requirements)
                )
            ckpt_path = self.get_active_learned_checkpoint() or "diffusers_photorealistic_gpu"
        else:
            ckpt_path = self.get_active_learned_checkpoint()
            if not ckpt_path:
                raise RuntimeError("No trained neural checkpoint registered on worker. Run training before learned inference.")

        res_tier = str(body.get("resolution", "")).lower().strip()
        if res_tier in CINEMATIC_RESOLUTIONS:
            spec = CINEMATIC_RESOLUTIONS[res_tier]
            export_width = spec.width
            export_height = spec.height
        else:
            export_width = max(64, int(body.get("width", 480)))
            export_height = max(64, int(body.get("height", 270)))

        # Fail-closed resolution gate BEFORE launching background threads
        if not require_photorealistic:
            self._validate_resolution_gate(export_width, export_height)

        target_minutes = max(1, min(180, int(body.get("target_minutes", 1))))
        total_duration_sec = int(body.get("total_duration_sec", target_minutes * 60))
        total_duration_sec = max(2, min(10800, total_duration_sec))
        window_sec = max(2, min(30, int(body.get("window_sec", 8))))
        if require_photorealistic:
            # Wan2.1 supports <=129 frames cleanly (~5-8s); keep each window <=8s so 180m (10,800s) is never truncated to 60m
            window_sec = min(window_sec, 8)
        max_windows_override = body.get("max_windows_override")
        if max_windows_override is not None:
            max_windows_override = int(max_windows_override)

        camera_preset = str(body.get("camera_preset", "dolly_movement"))
        if camera_preset not in CINEMATIC_CAMERAS:
            camera_preset = "dolly_movement"

        semantics = self.long_context.parse_prompt(prompt, visual_style=visual_style)
        windows = self.long_context.build_window_plan(
            prompt=prompt,
            total_duration_sec=total_duration_sec,
            window_sec=window_sec,
            visual_style=visual_style,
            preferred_camera=camera_preset,
            max_windows_override=max_windows_override,
        )
        motion_plans = self.long_motion.plan_trajectories(windows, base_camera_preset=camera_preset)

        proj_dir = os.path.join(self.storage_dir, pid)
        os.makedirs(proj_dir, exist_ok=True)
        self._save_reference_image(proj_dir, body.get("reference_image_base64"))

        world_mgr = FLWorldMemory(os.path.join(proj_dir, "world_memory.json"))
        world_state = world_mgr.initialize(pid, semantics)

        scenes = [
            ScenePlan(
                scene_index=w.window_index,
                scene_id=f"{pid}_win_{w.window_index + 1:03d}",
                title=f"Window {w.window_index + 1}: {w.narrative_phase.split(' ')[0]}",
                visual_prompt=w.window_prompt,
                continuity_anchor=w.continuity_anchor,
                camera_motion=w.camera_preset,
                transition_in=w.transition_in,
                duration_sec=w.duration_sec,
                subtitle_text=w.subtitle_text,
            )
            for w in windows
        ]
        plan = StoryboardPlan(
            project_id=pid,
            title=title,
            source_prompt=prompt,
            mode=mode,
            target_minutes=target_minutes,
            scene_duration_sec=window_sec,
            visual_style=visual_style,
            character_bible=world_state.summary(),
            scenes=scenes,
        )
        self.orchestrator.save_storyboard(plan)

        motion_path = os.path.join(proj_dir, "long_motion.json")
        with open(motion_path, "w", encoding="utf-8") as mfh:
            json.dump([mp.to_dict() for mp in motion_plans], mfh, indent=2)

        default_dur_cap = window_sec if require_photorealistic else 4
        start_payload = {
            "project_id": pid,
            "width": export_width,
            "height": export_height,
            "fps": int(body.get("fps", 24)),
            "camera_preset": camera_preset,
            "color_grade": body.get("color_grade", "teal_orange"),
            "ambient_kind": body.get("ambient_kind", "mountain_wind"),
            "music_mood": body.get("music_mood", "ambient_cinema"),
            "simulate_fail_scene_index": body.get("simulate_fail_scene_index"),
            "unified_mode": True,
            "per_window_duration_cap": int(body.get("per_window_duration_cap", default_dur_cap)),
            "world_memory_summary": world_state.summary(),
            "require_photorealistic": require_photorealistic,
        }
        return self.start_job(start_payload)

    def start_job(self, body: Dict[str, Any]) -> Dict[str, Any]:
        pid = sanitize_id(str(body.get("project_id", "")))
        plan = self.orchestrator.load_storyboard(pid)
        require_photorealistic = _requires_photorealistic_backend(
            plan.visual_style, plan.source_prompt, bool(body.get("require_photorealistic", False))
        )
        if require_photorealistic:
            photoreal_status = probe_photorealistic_cinema_status(self.storage_dir)
            if not photoreal_status.ready:
                raise RuntimeError(
                    "Photorealistic Bollywood live-action cinema blocked (32x32 FL-MicroNet / 2.5D cartoons disabled): "
                    + " | ".join(photoreal_status.missing_requirements)
                )
            ckpt_path = photoreal_status.t2v_model or photoreal_status.i2v_model
        else:
            ckpt_path = self.get_active_learned_checkpoint()
            if not ckpt_path:
                raise RuntimeError("No trained neural checkpoint registered on worker. Run training before learned inference.")

        simulate_fail_idx = body.get("simulate_fail_scene_index")
        only_scene_id = body.get("only_scene_id")
        export_width = max(64, int(body.get("width", 480)))
        export_height = max(64, int(body.get("height", 270)))
        if not require_photorealistic:
            self._validate_resolution_gate(export_width, export_height)

        req_fps = int(body.get("fps", 24))
        safe_fps = req_fps if req_fps in SUPPORTED_FPS else 24
        camera_preset = str(body.get("camera_preset", "dolly_movement"))
        if camera_preset not in CINEMATIC_CAMERAS:
            camera_preset = "dolly_movement"
        color_grade = str(body.get("color_grade", "teal_orange"))[:40]
        ambient_kind = str(body.get("ambient_kind", "mountain_wind"))[:40]
        music_mood = str(body.get("music_mood", "ambient_cinema"))[:40]

        job_id = f"wjob_{uuid.uuid4().hex[:10]}"
        job_record = {
            "job_id": job_id,
            "project_id": pid,
            "status": "queued",
            "stage_label": "Planning Context & World Memory",
            "progress": 0.0,
            "completed_scenes": 0,
            "total_scenes": len(plan.scenes),
            "current_window": 0,
            "total_windows": len(plan.scenes),
            "model_checkpoint": os.path.basename(ckpt_path),
            "native_model_resolution": f"{export_width}x{export_height}" if require_photorealistic else "32x32",
            "upscaled_resolution": f"{export_width}x{export_height}",
            "final_encoded_resolution": f"{export_width}x{export_height}",
            "world_memory_summary": str(body.get("world_memory_summary", plan.character_bible)),
            "error_message": "",
            "export_ready": False,
            "scenes": [s.to_dict() for s in plan.scenes],
            "simulate_fail_scene_index": simulate_fail_idx,
            "only_scene_id": only_scene_id,
            "width": export_width,
            "height": export_height,
            "fps": safe_fps,
            "camera_preset": camera_preset,
            "color_grade": color_grade,
            "ambient_kind": ambient_kind,
            "music_mood": music_mood,
            "per_window_duration_cap": int(body.get("per_window_duration_cap", 4)),
            "require_photorealistic": require_photorealistic,
        }
        with self._lock:
            self._jobs[job_id] = job_record
            self._job_flags[job_id] = {"pause": False, "cancel": False}

        t = threading.Thread(target=self._execute_job, args=(job_id, ckpt_path), daemon=True)
        t.start()
        return self.get_job(job_id)

    def pause_job(self, job_id: str) -> Dict[str, Any]:
        jid = sanitize_id(job_id)
        with self._lock:
            rec = self._jobs.get(jid)
            if not rec:
                raise KeyError("Job not found")
            if rec["status"] in ("completed", "cancelled"):
                return json.loads(json.dumps(rec))
            self._job_flags.setdefault(jid, {"pause": False, "cancel": False})["pause"] = True
            rec["stage_label"] = "Pausing after active window checkpoint..."
            return json.loads(json.dumps(rec))

    def resume_job(self, job_id: str) -> Dict[str, Any]:
        jid = sanitize_id(job_id)
        with self._lock:
            rec = self._jobs.get(jid)
            if not rec:
                raise KeyError("Job not found")
            if rec["status"] == "cancelled":
                raise ValueError("Cannot resume a cancelled job.")
            if rec["status"] == "running":
                return json.loads(json.dumps(rec))
            require_photoreal = bool(rec.get("require_photorealistic", False))
            self._job_flags[jid] = {"pause": False, "cancel": False}
            rec["simulate_fail_scene_index"] = None
            rec["error_message"] = ""
            rec["status"] = "queued"
            rec["stage_label"] = "Resuming from saved window checkpoint"
        if require_photoreal:
            photoreal_status = probe_photorealistic_cinema_status(self.storage_dir)
            if not photoreal_status.ready:
                raise RuntimeError("Photorealistic GPU diffusion backend unavailable.")
            ckpt_path = photoreal_status.t2v_model or photoreal_status.i2v_model
        else:
            ckpt_path = self.get_active_learned_checkpoint()
            if not ckpt_path:
                raise RuntimeError("No trained neural checkpoint registered on worker.")
        t = threading.Thread(target=self._execute_job, args=(jid, ckpt_path), daemon=True)
        t.start()
        return self.get_job(jid)

    def cancel_job(self, job_id: str) -> Dict[str, Any]:
        jid = sanitize_id(job_id)
        with self._lock:
            rec = self._jobs.get(jid)
            if not rec:
                raise KeyError("Job not found")
            self._job_flags.setdefault(jid, {"pause": False, "cancel": False})["cancel"] = True
            if rec["status"] in ("queued", "paused", "failed"):
                rec["status"] = "cancelled"
                rec["stage_label"] = "Cancelled by user"
            else:
                rec["stage_label"] = "Cancelling..."
            return json.loads(json.dumps(rec))

    def retry_job(self, job_id: str) -> Dict[str, Any]:
        return self.resume_job(job_id)

    def get_job(self, job_id: str) -> Dict[str, Any]:
        jid = sanitize_id(job_id)
        with self._lock:
            rec = self._jobs.get(jid)
            if not rec:
                raise KeyError("Job not found")
            return json.loads(json.dumps(rec))

    def _save_window_state(self, proj_dir: str, state: Dict[str, Any]) -> None:
        with open(os.path.join(proj_dir, "window_state.json"), "w", encoding="utf-8") as fh:
            json.dump(state, fh, indent=2)

    def _load_window_state(self, proj_dir: str) -> Dict[str, Any]:
        path = os.path.join(proj_dir, "window_state.json")
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as fh:
                return json.load(fh)
        return {}

    def _execute_job(self, job_id: str, ckpt_path: str) -> None:
        with self._lock:
            rec = self._jobs[job_id]
            rec["status"] = "running"
            rec["stage_label"] = "Synthesizing Continuous Neural Windows"
            pid = rec["project_id"]
            fail_idx = rec.get("simulate_fail_scene_index")
            only_scene = rec.get("only_scene_id")
            width = rec["width"]
            height = rec["height"]
            fps = rec.get("fps", 24)
            default_camera = rec.get("camera_preset", "dolly_movement")
            color_grade = rec.get("color_grade", "teal_orange")
            ambient_kind = rec.get("ambient_kind", "mountain_wind")
            music_mood = rec.get("music_mood", "ambient_cinema")
            dur_cap = max(2, int(rec.get("per_window_duration_cap", 4)))

        try:
            plan = self.orchestrator.load_storyboard(pid)
            proj_dir = os.path.join(self.storage_dir, pid)
            ref_path = None
            for ext in (".ppm", ".png", ".jpg"):
                cand = os.path.join(proj_dir, f"reference_input{ext}")
                if os.path.exists(cand):
                    ref_path = cand
                    break

            world_mgr = FLWorldMemory(os.path.join(proj_dir, "world_memory.json"))
            world_state = world_mgr.load()
            win_state = self._load_window_state(proj_dir)
            prev_tail_rgb = win_state.get("last_tail_rgb")
            audio_offset = float(win_state.get("audio_offset_sec", 0.0))

            motion_file = os.path.join(proj_dir, "long_motion.json")
            motion_list = []
            if os.path.exists(motion_file):
                with open(motion_file, "r", encoding="utf-8") as mfh:
                    motion_list = json.load(mfh)

            for idx, sc in enumerate(plan.scenes):
                # Check cooperative Pause / Cancel flags before each window
                with self._lock:
                    flags = self._job_flags.get(job_id, {})
                    want_cancel = flags.get("cancel", False)
                    want_pause = flags.get("pause", False)
                if want_cancel:
                    with self._lock:
                        rec["status"] = "cancelled"
                        rec["stage_label"] = "Cancelled by user"
                    return
                if want_pause:
                    done_so_far = sum(1 for s in plan.scenes if s.status == "completed")
                    with self._lock:
                        rec["status"] = "paused"
                        rec["stage_label"] = f"Paused cleanly after {done_so_far}/{len(plan.scenes)} windows"
                        rec["completed_scenes"] = done_so_far
                    return

                if only_scene and sc.scene_id != only_scene:
                    continue
                if sc.status == "completed" and sc.clip_path and os.path.exists(sc.clip_path) and not only_scene:
                    continue

                if fail_idx is not None and idx == int(fail_idx):
                    sc.status = "failed"
                    sc.retry_count += 1
                    self.orchestrator.save_storyboard(plan)
                    with self._lock:
                        rec["status"] = "failed"
                        rec["stage_label"] = f"Window {idx + 1} Error (Retryable)"
                        rec["error_message"] = f"Scene {idx + 1} inference error (retryable)."
                        rec["scenes"] = [s.to_dict() for s in plan.scenes]
                    return

                sc.status = "running"
                with self._lock:
                    rec["current_window"] = idx + 1
                    rec["stage_label"] = f"Generating Window {idx + 1}/{len(plan.scenes)} • FL-SpatialNet + FL-TemporalNet"
                    rec["scenes"] = [s.to_dict() for s in plan.scenes]

                clip_out = os.path.join(proj_dir, f"{sc.scene_id}.mp4")
                cam_id = sc.camera_motion if sc.camera_motion in CINEMATIC_CAMERAS else default_camera
                win_dur = min(dur_cap, max(2, sc.duration_sec))

                vec = None
                if idx < len(motion_list) and isinstance(motion_list[idx].get("motion_vector"), list):
                    from fl_vision.model.fl_conditioning import MotionControlVector
                    mv = motion_list[idx]["motion_vector"]
                    if len(mv) == 4:
                        vec = MotionControlVector(mv[0], mv[1], mv[2], mv[3])

                # Automatic recovery (1 internal retry on transient runtime error)
                require_photoreal = _requires_photorealistic_backend(
                    plan.visual_style, plan.source_prompt, bool(rec.get("require_photorealistic", False))
                )
                diffusers_status = probe_diffusers_i2v_status()
                use_diffusers_i2v = bool(plan.mode == "image2video" and ref_path and diffusers_status["ready"])
                inf_res = None
                photoreal_info: Optional[Dict[str, Any]] = None
                last_err: Optional[Exception] = None
                for attempt in range(2):
                    try:
                        if require_photoreal:
                            photoreal_info = generate_photorealistic_cinema_clip(
                                prompt=sc.visual_prompt,
                                out_mp4_path=clip_out,
                                width=width,
                                height=height,
                                fps=fps,
                                duration_sec=win_dur,
                                ref_image_path=ref_path,
                                seed=42 + idx,
                                storage_dir=self.storage_dir,
                            )
                            tex = inspect_photorealistic_frame_texture(clip_out)
                            if not tex["is_photorealistic"]:
                                raise RuntimeError(f"Window {sc.scene_id} failed photorealistic proof: {tex['reason']}")
                            if validate_mp4_container(clip_out):
                                break
                        elif use_diffusers_i2v and ref_path:
                            generate_diffusers_i2v(
                                ref_image_path=ref_path,
                                prompt=sc.visual_prompt,
                                output_mp4_path=clip_out,
                                width=width,
                                height=height,
                                fps=fps,
                                duration_sec=win_dur,
                            )
                            if validate_mp4_container(clip_out):
                                break
                        else:
                            inf_res = run_learned_micro_inference(
                                checkpoint_path=ckpt_path,
                                prompt=sc.visual_prompt,
                                output_mp4_path=clip_out,
                                duration_sec=win_dur,
                                fps=fps,
                                export_width=width,
                                export_height=height,
                                ref_image_path=ref_path,
                                camera_preset=cam_id,
                                color_grade=color_grade,
                                include_cinematic_audio=True,
                                ambient_kind=ambient_kind,
                                music_mood=music_mood,
                                motion=vec,
                                transition_in=sc.transition_in,
                                prev_tail_rgb=prev_tail_rgb,
                                world_palette_rgb=world_state.baseline_palette_rgb if world_state else None,
                                subtitle_cue=sc.subtitle_text,
                                audio_time_offset_sec=audio_offset,
                            )
                            if inf_res.mp4_valid:
                                break
                    except Exception as exc:  # noqa: BLE001
                        last_err = exc
                        sc.retry_count += 1
                if not validate_mp4_container(clip_out) or (not require_photoreal and not use_diffusers_i2v and (inf_res is None or not inf_res.mp4_valid)):
                    raise RuntimeError(f"Window {sc.scene_id} failed after retry: {last_err}")

                audio_offset += float(win_dur)
                if inf_res is not None and inf_res.tail_frame_rgb:
                    prev_tail_rgb = inf_res.tail_frame_rgb
                    if world_state is not None:
                        world_state = world_mgr.update_from_rgb_frame(world_state, prev_tail_rgb)

                self._save_window_state(
                    proj_dir,
                    {
                        "last_completed_index": idx,
                        "audio_offset_sec": audio_offset,
                        "last_tail_rgb": prev_tail_rgb,
                    },
                )

                sc.clip_path = clip_out
                sc.status = "completed"
                self.orchestrator.save_storyboard(plan)

                done = sum(1 for s in plan.scenes if s.status == "completed")
                with self._lock:
                    rec["completed_scenes"] = done
                    rec["progress"] = round(done / max(1, len(plan.scenes)) * 0.9, 3)
                    if world_state is not None:
                        rec["world_memory_summary"] = world_state.summary()
                    rec["scenes"] = [s.to_dict() for s in plan.scenes]

            clip_paths = [s.clip_path for s in plan.scenes if s.clip_path and os.path.exists(s.clip_path)]
            if len(clip_paths) == len(plan.scenes) and clip_paths:
                with self._lock:
                    rec["stage_label"] = "Finalizing Continuous MP4 & Running QC Inspection"
                final_mp4 = os.path.join(proj_dir, "final_export.mp4")
                if len(clip_paths) == 1:
                    with open(clip_paths[0], "rb") as src, open(final_mp4, "wb") as dst:
                        dst.write(src.read())
                else:
                    self.render_engine.concat_scenes_ffmpeg(clip_paths, final_mp4)
                if not validate_mp4_container(final_mp4):
                    raise RuntimeError("Final assembled MP4 failed validation.")
                ckpt_sha = self.get_checkpoint_sha(ckpt_path) if os.path.exists(ckpt_path) else "external-diffusers"
                require_photoreal_final = _requires_photorealistic_backend(
                    plan.visual_style, plan.source_prompt, bool(rec.get("require_photorealistic", False))
                )
                final_diff_ready = bool(plan.mode == "image2video" and ref_path and probe_diffusers_i2v_status()["ready"])
                if require_photoreal_final:
                    qc_native_w = width
                    qc_native_h = height
                    qc_engine_kind = "neural_photorealistic_gpu"
                elif final_diff_ready:
                    qc_native_w = width
                    qc_native_h = height
                    qc_engine_kind = "neural_diffusers_gpu"
                else:
                    qc_native_w = 32
                    qc_native_h = 32
                    qc_engine_kind = "neural_micronet_cpu"
                qc = inspect_video_quality(
                    final_mp4,
                    native_width=qc_native_w,
                    native_height=qc_native_h,
                    ref_image_ppm=ref_path,
                    hardware_used="cuda" if qc_engine_kind in ("neural_diffusers_gpu", "neural_photorealistic_gpu") else "cpu",
                    checkpoint_sha256=ckpt_sha,
                    mode=plan.mode,
                    engine_kind=qc_engine_kind,
                )
                qc_path = os.path.join(proj_dir, "qc_report.json")
                with open(qc_path, "w", encoding="utf-8") as qfh:
                    json.dump(qc.to_dict(), qfh, indent=2)
                with self._lock:
                    rec["export_ready"] = True
                    rec["status"] = "completed"
                    rec["stage_label"] = "Completed & Verified"
                    rec["progress"] = 1.0
                    rec["native_model_resolution"] = qc.native_model_resolution
                    rec["upscaled_resolution"] = qc.upscaled_resolution
                    rec["final_encoded_resolution"] = qc.final_encoded_resolution
                    rec["qc_report"] = qc.to_dict()
            else:
                with self._lock:
                    rec["status"] = "completed"
                    rec["stage_label"] = "Window Completed"
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                rec["status"] = "failed"
                rec["stage_label"] = "Failed"
                rec["error_message"] = str(exc)


def create_stdlib_server(host: str, port: int, state: WorkerRuntimeState) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A003
            return

        def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _authorize(self) -> bool:
            ip = self.client_address[0] if self.client_address else "unknown"
            if not state.limiter.allow(ip):
                self._send_json(429, {"detail": "Rate limit exceeded"})
                return False
            auth = self.headers.get("Authorization", "")
            if not verify_bearer_token(auth, state.expected_token):
                self._send_json(401, {"detail": "Unauthorized worker token"})
                return False
            return True

        def _read_json(self) -> Dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > MAX_BODY_BYTES:
                raise ValueError("Invalid or oversized payload.")
            raw = self.rfile.read(length)
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:  # noqa: N802
            if not self._authorize():
                return
            path = self.path.split("?", 1)[0].rstrip("/") or "/"
            try:
                if path == "/api/v1/health":
                    self._send_json(200, state.health_payload())
                elif path.startswith("/api/v1/jobs/"):
                    job_id = path.split("/api/v1/jobs/", 1)[1]
                    self._send_json(200, state.get_job(job_id))
                elif path.startswith("/api/v1/exports/") and path.endswith("/qc"):
                    pid = sanitize_id(path[len("/api/v1/exports/") : -len("/qc")])
                    qc_path = os.path.join(state.storage_dir, pid, "qc_report.json")
                    if os.path.exists(qc_path):
                        with open(qc_path, "r", encoding="utf-8") as qfh:
                            self._send_json(200, json.load(qfh))
                        return
                    mp4_path = os.path.join(state.storage_dir, pid, "final_export.mp4")
                    if not os.path.exists(mp4_path):
                        self._send_json(404, {"detail": "Final MP4 export not found"})
                        return
                    self._send_json(200, inspect_video_quality(mp4_path).to_dict())
                elif path.startswith("/api/v1/proof/") and path.endswith("/video"):
                    pid = sanitize_id(path[len("/api/v1/proof/") : -len("/video")])
                    proof_mp4 = os.path.join(state.storage_dir, pid, "actor_proof.mp4")
                    if not os.path.exists(proof_mp4):
                        self._send_json(404, {"detail": "Actor proof MP4 not found"})
                        return
                    size = os.path.getsize(proof_mp4)
                    self.send_response(200)
                    self.send_header("Content-Type", "video/mp4")
                    self.send_header("Content-Length", str(size))
                    self.end_headers()
                    with open(proof_mp4, "rb") as fh:
                        while True:
                            chunk = fh.read(65536)
                            if not chunk:
                                break
                            self.wfile.write(chunk)
                elif path.startswith("/api/v1/exports/"):
                    pid = sanitize_id(path.split("/api/v1/exports/", 1)[1])
                    mp4_path = os.path.join(state.storage_dir, pid, "final_export.mp4")
                    if not os.path.exists(mp4_path):
                        self._send_json(404, {"detail": "Final MP4 export not found"})
                        return
                    size = os.path.getsize(mp4_path)
                    self.send_response(200)
                    self.send_header("Content-Type", "video/mp4")
                    self.send_header("Content-Length", str(size))
                    self.end_headers()
                    with open(mp4_path, "rb") as fh:
                        while True:
                            chunk = fh.read(65536)
                            if not chunk:
                                break
                            self.wfile.write(chunk)
                else:
                    self._send_json(404, {"detail": f"Unknown GET route: {path}"})
            except KeyError:
                self._send_json(404, {"detail": "Resource not found"})
            except ValueError as err:
                self._send_json(400, {"detail": str(err)})

        def do_POST(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0].rstrip("/") or "/"
            if path == "/api/v1/pairing/exchange":
                ip = self.client_address[0] if self.client_address else "unknown"
                if not state.limiter.allow(ip):
                    self._send_json(429, {"detail": "Rate limit exceeded"})
                    return
                try:
                    body = self._read_json()
                    res = state.exchange_pairing_code(str(body.get("pairing_code", "")))
                    self._send_json(200, res)
                except PermissionError as err:
                    self._send_json(401, {"detail": str(err)})
                except ValueError as err:
                    self._send_json(400, {"detail": str(err)})
                return

            if not self._authorize():
                return
            try:
                if path == "/api/v1/auth/rotate":
                    body = self._read_json() if int(self.headers.get("Content-Length", "0") or "0") > 0 else {}
                    self._send_json(200, state.rotate_token(body.get("new_token")))
                elif path == "/api/v1/proof":
                    body = self._read_json()
                    self._send_json(200, state.run_proof(body))
                elif path == "/api/v1/proof/start":
                    body = self._read_json()
                    self._send_json(202, state.start_proof_job(body))
                elif path == "/api/v1/generate":
                    body = self._read_json()
                    self._send_json(202, state.generate_unified(body))
                elif path == "/api/v1/storyboard":
                    body = self._read_json()
                    self._send_json(200, state.submit_project(body))
                elif path == "/api/v1/projects/submit":
                    body = self._read_json()
                    self._send_json(200, state.submit_project(body))
                elif path == "/api/v1/jobs/start":
                    body = self._read_json()
                    self._send_json(202, state.start_job(body))
                elif path.startswith("/api/v1/jobs/") and path.endswith("/pause"):
                    job_id = path[len("/api/v1/jobs/") : -len("/pause")]
                    self._send_json(200, state.pause_job(job_id))
                elif path.startswith("/api/v1/jobs/") and path.endswith("/resume"):
                    job_id = path[len("/api/v1/jobs/") : -len("/resume")]
                    self._send_json(202, state.resume_job(job_id))
                elif path.startswith("/api/v1/jobs/") and path.endswith("/cancel"):
                    job_id = path[len("/api/v1/jobs/") : -len("/cancel")]
                    self._send_json(200, state.cancel_job(job_id))
                elif path.startswith("/api/v1/jobs/") and path.endswith("/retry"):
                    job_id = path[len("/api/v1/jobs/") : -len("/retry")]
                    self._send_json(202, state.retry_job(job_id))
                else:
                    self._send_json(404, {"detail": f"Unknown POST route: {path}"})
            except KeyError:
                self._send_json(404, {"detail": "Resource not found"})
            except ValueError as err:
                self._send_json(400, {"detail": str(err)})
            except RuntimeError as err:
                self._send_json(503, {"detail": str(err)})

    class ReusableThreadingHTTPServer(ThreadingHTTPServer):
        allow_reuse_address = True
        daemon_threads = True

    return ReusableThreadingHTTPServer((host, port), Handler)


def create_app():
    from fastapi import FastAPI, Header, HTTPException, Request
    from fastapi.responses import FileResponse

    storage_dir = os.environ.get("FL_STORAGE_DIR", "./fl_worker_storage")
    ckpt_dir = os.environ.get("FL_CHECKPOINT_DIR", "./checkpoints")
    expected_token = os.environ.get("FL_WORKER_TOKEN", "")
    rate_limit = int(os.environ.get("FL_RATE_LIMIT_PER_MIN", "300"))
    state = WorkerRuntimeState(storage_dir, ckpt_dir, expected_token, rate_limit)

    app = FastAPI(title="FL-Vision Engine 1.0 Worker", version="1.0.0")

    def enforce(request: Request, authorization: str = ""):
        ip = request.client.host if request.client else "unknown"
        if not state.limiter.allow(ip):
            raise HTTPException(status_code=429, detail="Rate limit exceeded")
        if not verify_bearer_token(authorization, state.expected_token):
            raise HTTPException(status_code=401, detail="Unauthorized worker token")

    @app.post("/api/v1/pairing/exchange")
    async def exchange_pairing(request: Request):
        ip = request.client.host if request.client else "unknown"
        if not state.limiter.allow(ip):
            raise HTTPException(status_code=429, detail="Rate limit exceeded")
        try:
            body = await request.json()
            return state.exchange_pairing_code(str(body.get("pairing_code", "")))
        except PermissionError as exc:
            raise HTTPException(status_code=401, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/v1/auth/rotate")
    async def rotate_auth(request: Request, authorization: str = Header(default="")):
        enforce(request, authorization)
        try:
            raw_body = await request.body()
            body = json.loads(raw_body.decode("utf-8")) if raw_body else {}
            return state.rotate_token(body.get("new_token"))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/v1/health")
    @app.get("/api/v1/health/")
    def health(request: Request, authorization: str = Header(default="")):
        enforce(request, authorization)
        return state.health_payload()

    @app.post("/api/v1/proof")
    @app.post("/api/v1/proof/")
    async def run_proof(request: Request, authorization: str = Header(default="")):
        enforce(request, authorization)
        try:
            return state.run_proof(await request.json())
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.post("/api/v1/proof/start", status_code=202)
    @app.post("/api/v1/proof/start/", status_code=202)
    async def start_proof_job(request: Request, authorization: str = Header(default="")):
        enforce(request, authorization)
        try:
            return state.start_proof_job(await request.json())
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.post("/api/v1/generate")
    async def generate_unified(request: Request, authorization: str = Header(default="")):
        enforce(request, authorization)
        try:
            return state.generate_unified(await request.json())
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.post("/api/v1/storyboard")
    async def build_storyboard(request: Request, authorization: str = Header(default="")):
        enforce(request, authorization)
        return state.submit_project(await request.json())

    @app.post("/api/v1/projects/submit")
    async def submit_project(request: Request, authorization: str = Header(default="")):
        enforce(request, authorization)
        return state.submit_project(await request.json())

    @app.post("/api/v1/jobs/start")
    async def start_job(request: Request, authorization: str = Header(default="")):
        enforce(request, authorization)
        try:
            return state.start_job(await request.json())
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.get("/api/v1/jobs/{job_id}")
    def get_job(job_id: str, request: Request, authorization: str = Header(default="")):
        enforce(request, authorization)
        try:
            return state.get_job(job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Job not found") from exc

    @app.post("/api/v1/jobs/{job_id}/pause")
    def pause_job(job_id: str, request: Request, authorization: str = Header(default="")):
        enforce(request, authorization)
        try:
            return state.pause_job(job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Job not found") from exc

    @app.post("/api/v1/jobs/{job_id}/resume")
    def resume_job(job_id: str, request: Request, authorization: str = Header(default="")):
        enforce(request, authorization)
        try:
            return state.resume_job(job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Job not found") from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/v1/jobs/{job_id}/cancel")
    def cancel_job(job_id: str, request: Request, authorization: str = Header(default="")):
        enforce(request, authorization)
        try:
            return state.cancel_job(job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Job not found") from exc

    @app.post("/api/v1/jobs/{job_id}/retry")
    def retry_job(job_id: str, request: Request, authorization: str = Header(default="")):
        enforce(request, authorization)
        try:
            return state.retry_job(job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Job not found") from exc

    @app.get("/api/v1/exports/{project_id}/qc")
    def get_export_qc(project_id: str, request: Request, authorization: str = Header(default="")):
        enforce(request, authorization)
        pid = sanitize_id(project_id)
        qc_path = os.path.join(state.storage_dir, pid, "qc_report.json")
        if os.path.exists(qc_path):
            with open(qc_path, "r", encoding="utf-8") as qfh:
                return json.load(qfh)
        mp4_path = os.path.join(state.storage_dir, pid, "final_export.mp4")
        if not os.path.exists(mp4_path):
            raise HTTPException(status_code=404, detail="Final MP4 export not found")
        return inspect_video_quality(mp4_path).to_dict()

    @app.get("/api/v1/proof/{project_id}/video")
    def download_proof_video(project_id: str, request: Request, authorization: str = Header(default="")):
        enforce(request, authorization)
        pid = sanitize_id(project_id)
        proof_mp4 = os.path.join(state.storage_dir, pid, "actor_proof.mp4")
        if not os.path.exists(proof_mp4):
            raise HTTPException(status_code=404, detail="Actor proof MP4 not found")
        return FileResponse(proof_mp4, media_type="video/mp4", filename=f"{pid}_actor_proof.mp4")

    @app.get("/api/v1/exports/{project_id}")
    def download_export(project_id: str, request: Request, authorization: str = Header(default="")):
        enforce(request, authorization)
        pid = sanitize_id(project_id)
        mp4_path = os.path.join(state.storage_dir, pid, "final_export.mp4")
        if not os.path.exists(mp4_path):
            raise HTTPException(status_code=404, detail="Final MP4 export not found")
        return FileResponse(mp4_path, media_type="video/mp4", filename=f"{pid}.mp4")

    return app


if __name__ == "__main__":
    host = os.environ.get("FL_WORKER_HOST", "127.0.0.1")
    port = int(os.environ.get("FL_WORKER_PORT", "8787"))
    token = os.environ.get("FL_WORKER_TOKEN", "dev-local-token")
    storage = os.environ.get("FL_STORAGE_DIR", "./fl_worker_storage")
    ckpts = os.environ.get("FL_CHECKPOINT_DIR", "./checkpoints")
    runtime = WorkerRuntimeState(storage, ckpts, token)
    srv = create_stdlib_server(host, port, runtime)
    print(f"FL-Vision Worker listening on http://{host}:{port} (learned_model_ready={runtime.get_active_learned_checkpoint() is not None})")
    srv.serve_forever()
