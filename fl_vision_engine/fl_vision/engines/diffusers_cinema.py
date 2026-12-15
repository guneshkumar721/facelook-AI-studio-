"""
FL-Photorealistic Bollywood Live-Action Cinema Backend (External GPU Worker).
Ownership: Original FaceLook Architecture (Apache-2.0).

Supports real open-weights live-action human video synthesis on a CUDA GPU node
(Google Colab T4/L4/A100, Kaggle, or local RTX workstation):
  - Free Colab T4 (15 GB VRAM / 12.7 GB RAM):
      * Wan-AI/Wan2.1-T2V-1.3B-Diffusers (recommended default for T4)
      * THUDM/CogVideoX-2b
  - Colab Pro L4 / A100 / Workstation (>=22 GB VRAM):
      * Wan-AI/Wan2.1-T2V-14B-Diffusers / Wan-AI/Wan2.1-I2V-14B-720P-Diffusers
      * THUDM/CogVideoX-5b / THUDM/CogVideoX-5b-I2V
  - Optional: Lightricks/LTX-Video-0.9.5

Fail-Closed Honesty Guarantee:
  - NEVER fakes photorealistic inference when CUDA GPU, torch, diffusers, or model weights are absent.
  - Runs a 5-10 second human-actor visual proof check and validates natural micro-texture entropy,
    non-zero temporal motion, zero excessive duplicate frames, and real stream duration
    before committing to a full 180s (or multi-minute) generation.
"""

from dataclasses import dataclass, asdict
import ctypes
import gc
import os
import shutil
import subprocess
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from fl_vision.core.hardware import probe_compute_capabilities
from fl_vision.engines.cinema_engine import inspect_video_quality
from fl_vision.engines.render import validate_mp4_container
from fl_vision.model.fl_micro_net import read_ppm_rgb


DEFAULT_RECOMMENDED_T2V_T4 = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
DEFAULT_RECOMMENDED_T2V = "Wan-AI/Wan2.1-T2V-14B-Diffusers"
DEFAULT_RECOMMENDED_I2V = "Wan-AI/Wan2.1-I2V-14B-720P-Diffusers"
DEFAULT_RECOMMENDED_PORTRAIT = "stabilityai/stable-diffusion-xl-base-1.0"

_PIPELINE_CACHE: Dict[Tuple[str, bool, bool], Any] = {}
_PIPELINE_LOCK = threading.Lock()


def is_hf_model_cached(model_id: str) -> bool:
    """Checks whether HuggingFace model weights exist on disk (local dir or HF cache)."""
    cleaned = (model_id or "").strip()
    if not cleaned:
        return False
    if os.path.isdir(cleaned):
        for root, _, files in os.walk(cleaned):
            if any(f.endswith((".safetensors", ".bin")) or f == "model_index.json" for f in files):
                return True
        return False
    hub_cache = os.environ.get("HF_HUB_CACHE", "").strip()
    if not hub_cache:
        hf_home = os.environ.get("HF_HOME", "").strip()
        hub_cache = os.path.join(hf_home, "hub") if hf_home else os.path.expanduser("~/.cache/huggingface/hub")
    model_dir = os.path.join(hub_cache, f"models--{cleaned.replace('/', '--')}")
    snapshots_dir = os.path.join(model_dir, "snapshots")
    if not os.path.isdir(snapshots_dir):
        return False
    for entry in os.listdir(snapshots_dir):
        snap_path = os.path.join(snapshots_dir, entry)
        if os.path.isdir(snap_path):
            for root, _, files in os.walk(snap_path):
                if any(f.endswith((".safetensors", ".bin", ".safetensors.index.json")) or f == "model_index.json" for f in files):
                    return True
    return False


def is_pipeline_loaded(model_id: str) -> bool:
    """Checks whether the diffusion pipeline is currently warm in _PIPELINE_CACHE."""
    cleaned = (model_id or "").strip()
    if not cleaned:
        return False
    with _PIPELINE_LOCK:
        return any(key[0] == cleaned for key in _PIPELINE_CACHE)


@dataclass
class PhotorealisticBackendStatus:
    ready: bool
    backend_name: str
    t2v_model: str
    i2v_model: str
    portrait_model: str
    gpu_available: bool
    vram_mb: int
    free_disk_gb: float
    torch_installed: bool
    diffusers_installed: bool
    transformers_installed: bool
    pil_installed: bool
    missing_requirements: List[str]
    cuda_available: bool = False
    weights_downloaded: bool = False
    model_loaded: bool = False
    inference_ready: bool = False
    t2v_ready: bool = False
    i2v_ready: bool = False
    gpu_device: str = ""
    diagnostic_note: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def probe_photorealistic_cinema_status(storage_dir: str = ".") -> PhotorealisticBackendStatus:
    abs_storage = os.path.abspath(storage_dir or ".")
    os.makedirs(abs_storage, exist_ok=True)
    caps = probe_compute_capabilities(abs_storage)
    usage = shutil.disk_usage(abs_storage)
    free_disk_gb = round(usage.free / (1024.0 ** 3), 2)

    t2v_model = os.environ.get("FL_PHOTOREAL_T2V_MODEL", "").strip()
    i2v_model = (
        os.environ.get("FL_PHOTOREAL_I2V_MODEL", "").strip()
        or os.environ.get("FL_DIFFUSERS_I2V_MODEL", "").strip()
    )
    portrait_model = os.environ.get("FL_PORTRAIT_T2I_MODEL", "").strip()

    torch_ok = False
    diffusers_ok = False
    transformers_ok = False
    pil_ok = False

    try:
        import torch  # noqa: F401  # type: ignore
        torch_ok = True
    except ImportError:
        pass
    try:
        import diffusers  # noqa: F401  # type: ignore
        diffusers_ok = True
    except ImportError:
        pass
    try:
        import transformers  # noqa: F401  # type: ignore
        transformers_ok = True
    except ImportError:
        pass
    try:
        import PIL  # noqa: F401  # type: ignore
        pil_ok = True
    except ImportError:
        pass

    missing: List[str] = []
    if not torch_ok:
        missing.append("PyTorch (torch>=2.3 with CUDA) not installed.")
    if not diffusers_ok or not transformers_ok:
        missing.append("HuggingFace diffusers + transformers + accelerate packages missing.")
    if not pil_ok:
        missing.append("Pillow (PIL) package missing.")
    if not caps.gpu_available:
        missing.append("CUDA GPU not available on host (requires >=12 GB VRAM for 1080p or Colab T4 >=8 GB for 480p/720p).")
    elif caps.vram_mb < 8192:
        missing.append(f"GPU VRAM too low ({caps.vram_mb} MB < 8192 MB minimum for video diffusion).")
    if not t2v_model and not i2v_model:
        missing.append(
            f"No photorealistic video diffusion weights configured "
            f"(set FL_PHOTOREAL_T2V_MODEL={DEFAULT_RECOMMENDED_T2V_T4} for T4 15GB or {DEFAULT_RECOMMENDED_T2V} for 24GB+)."
        )
    if free_disk_gb < 15.0 and not (t2v_model or i2v_model):
        missing.append(f"Low disk ({free_disk_gb} GB free < 15 GB minimum for open-weights diffusion checkpoints).")

    ready = bool(
        torch_ok
        and diffusers_ok
        and transformers_ok
        and pil_ok
        and caps.gpu_available
        and caps.vram_mb >= 8192
        and (t2v_model or i2v_model)
    )
    primary_model = t2v_model or i2v_model
    cuda_available = bool(caps.backend == "cuda" and caps.gpu_available)
    gpu_device = caps.device_name if caps.gpu_available else f"CPU-only ({caps.device_name})"
    weights_downloaded = bool(
        (t2v_model and (is_hf_model_cached(t2v_model) or is_pipeline_loaded(t2v_model)))
        or (i2v_model and (is_hf_model_cached(i2v_model) or is_pipeline_loaded(i2v_model)))
    )
    model_loaded = bool(
        (t2v_model and is_pipeline_loaded(t2v_model))
        or (i2v_model and is_pipeline_loaded(i2v_model))
    )
    t2v_ready = bool(ready and t2v_model)
    i2v_ready = bool(ready and i2v_model)
    backend_name = (
        f"GPU Video Diffusion ({primary_model})"
        if ready
        else "unavailable (CPU-only / missing trained diffusion weights)"
    )
    diagnostic_note = (
        f"CUDA={'ON' if cuda_available else 'OFF'} ({gpu_device}, {caps.vram_mb} MB VRAM) | "
        f"Weights Cached={'YES' if weights_downloaded else 'DOWNLOAD_ON_FIRST_RUN'} | "
        f"Model Loaded={'YES' if model_loaded else 'LAZY_LOAD_ON_JOB'} | "
        f"T2V={'READY' if t2v_ready else 'UNAVAILABLE'} | I2V={'READY' if i2v_ready else 'UNAVAILABLE'}"
        if ready
        else "; ".join(missing)
    )

    return PhotorealisticBackendStatus(
        ready=ready,
        backend_name=backend_name,
        t2v_model=t2v_model,
        i2v_model=i2v_model,
        portrait_model=portrait_model,
        gpu_available=caps.gpu_available,
        vram_mb=caps.vram_mb,
        free_disk_gb=free_disk_gb,
        torch_installed=torch_ok,
        diffusers_installed=diffusers_ok,
        transformers_installed=transformers_ok,
        pil_installed=pil_ok,
        missing_requirements=missing,
        cuda_available=cuda_available,
        weights_downloaded=weights_downloaded,
        model_loaded=model_loaded,
        inference_ready=ready,
        t2v_ready=t2v_ready,
        i2v_ready=i2v_ready,
        gpu_device=gpu_device,
        diagnostic_note=diagnostic_note,
    )


def inspect_photorealistic_frame_texture(mp4_or_image_path: str) -> Dict[str, Any]:
    """
    Uses ffmpeg PPM decoding on real video frames to measure micro-texture detail vs flat vector fills.
    Stops cartoon/flat-illustrated outputs from passing photorealistic actor proofs.
    """
    if not os.path.exists(mp4_or_image_path):
        return {
            "is_photorealistic": False,
            "frame_count": 0,
            "texture_detail_score": 0.0,
            "flat_fill_ratio": 1.0,
            "reason": f"Visual file not found: {mp4_or_image_path}",
        }

    with tempfile.TemporaryDirectory() as tmp:
        pat = os.path.join(tmp, "proof_%04d.ppm")
        proc = subprocess.run(
            ["ffmpeg", "-y", "-i", mp4_or_image_path, "-vf", "fps=2,scale=160:90", "-frames:v", "12", pat],
            capture_output=True,
            text=True,
            check=False,
        )
        files = sorted(os.path.join(tmp, f) for f in os.listdir(tmp) if f.endswith(".ppm"))
        if proc.returncode != 0 or not files:
            # Retry single-image decode without fps filter if input is an image (e.g. .ppm/.png)
            proc2 = subprocess.run(
                ["ffmpeg", "-y", "-i", mp4_or_image_path, "-vf", "scale=160:90", "-frames:v", "6", pat],
                capture_output=True,
                text=True,
                check=False,
            )
            files = sorted(os.path.join(tmp, f) for f in os.listdir(tmp) if f.endswith(".ppm"))
            if proc2.returncode != 0 or not files:
                return {
                    "is_photorealistic": False,
                    "frame_count": 0,
                    "texture_detail_score": 0.0,
                    "flat_fill_ratio": 1.0,
                    "reason": "Unable to decode frames for photorealistic proof check.",
                }

        hf_scores: List[float] = []
        flat_ratios: List[float] = []
        for fpath in files:
            w, h, px = read_ppm_rgb(fpath)
            hf_sum = 0.0
            flat = 0
            cnt = 0
            for y in range(1, h - 1):
                for x in range(1, w - 1):
                    idx = (y * w + x) * 3
                    idx_r = (y * w + (x + 1)) * 3
                    idx_d = ((y + 1) * w + x) * 3
                    grad = (
                        abs(px[idx] - px[idx_r]) + abs(px[idx] - px[idx_d])
                        + abs(px[idx + 1] - px[idx_r + 1]) + abs(px[idx + 1] - px[idx_d + 1])
                        + abs(px[idx + 2] - px[idx_r + 2]) + abs(px[idx + 2] - px[idx_d + 2])
                    ) / 6.0
                    hf_sum += grad
                    if grad < 0.0045:
                        flat += 1
                    cnt += 1
            hf_scores.append(hf_sum / max(1, cnt))
            flat_ratios.append(flat / max(1, cnt))

        mean_hf = round(sum(hf_scores) / max(1, len(hf_scores)), 4)
        mean_flat = round(sum(flat_ratios) / max(1, len(flat_ratios)), 4)
        # Photorealistic cinema (including shallow-DOF 35mm live-action) has continuous tonal gradients across
        # most pixels (flat_fill <= 0.42 even when soft bokeh brings detail to ~0.018-0.023), whereas flat/cartoon
        # renders exhibit large solid regions (flat_fill > 0.58) or smooth plastic shading (< 0.018).
        is_photoreal = bool(
            (mean_hf >= 0.024 and mean_flat <= 0.58)
            or (mean_hf >= 0.018 and mean_flat <= 0.42)
        )
        reason = (
            f"Verified natural micro-texture (detail={mean_hf}, flat_fill={mean_flat:.2f})."
            if is_photoreal
            else f"Rejected flat/cartoon frame profile (detail={mean_hf}, flat_fill={mean_flat:.2f})."
        )
        return {
            "is_photorealistic": is_photoreal,
            "frame_count": len(files),
            "texture_detail_score": mean_hf,
            "flat_fill_ratio": mean_flat,
            "reason": reason,
        }


def run_short_actor_visual_proof(
    prompt: str,
    out_mp4_path: str,
    width: int = 854,
    height: int = 480,
    fps: int = 24,
    duration_sec: int = 2,
    ref_image_path: Optional[str] = None,
    storage_dir: str = ".",
) -> Dict[str, Any]:
    """
    Renders a genuine 2-10 second photorealistic human-actor visual proof clip
    via verified open-weights GPU video diffusion, FFmpeg-trims (video + audio) to the
    exact target proof length, checks natural micro-texture stats, temporal motion delta,
    duplicate frame ratio, container validity, and stream duration BEFORE full movie rendering.
    Never substitutes cartoon or CPU fallback renders.
    """
    clamped_duration = max(2, min(10, int(duration_sec)))
    abs_storage = os.path.abspath(storage_dir or ".")
    os.makedirs(abs_storage, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(out_mp4_path)), exist_ok=True)
    status = probe_photorealistic_cinema_status(abs_storage)
    if not status.ready:
        return {
            "verified": False,
            "is_photorealistic": False,
            "backend_used": status.backend_name,
            "model_name": status.t2v_model or status.i2v_model or "unavailable",
            "gpu_device": status.gpu_device or "CPU-only",
            "native_resolution": "0x0",
            "frame_count": 0,
            "duration_sec": 0.0,
            "final_duration_sec": 0.0,
            "generation_duration_sec": 0.0,
            "fps": 0.0,
            "texture_detail_score": 0.0,
            "flat_fill_ratio": 1.0,
            "mean_frame_delta": 0.0,
            "proof_mp4_path": "",
            "verification_result": "FAILED",
            "blockers": status.missing_requirements,
            "message": "Short visual proof blocked before inference: " + " | ".join(status.missing_requirements),
        }

    clip_info = generate_photorealistic_cinema_clip(
        prompt=prompt,
        out_mp4_path=out_mp4_path,
        width=width,
        height=height,
        fps=fps,
        duration_sec=clamped_duration,
        ref_image_path=ref_image_path,
        storage_dir=storage_dir,
    )
    container_ok = validate_mp4_container(out_mp4_path)
    tex_audit = inspect_photorealistic_frame_texture(out_mp4_path)
    qc = inspect_video_quality(
        out_mp4_path,
        native_width=clip_info["native_width"],
        native_height=clip_info["native_height"],
        ref_image_ppm=ref_image_path,
        hardware_used="cuda",
        checkpoint_sha256="external-diffusers",
        mode="image2video" if ref_image_path else "text2video",
        engine_kind="neural_photorealistic_gpu",
        expected_duration_sec=float(clamped_duration),
    )

    blockers: List[str] = []
    if not container_ok:
        blockers.append("Proof MP4 container failed ISO-BMFF playability validation.")
    if not tex_audit["is_photorealistic"]:
        blockers.append(tex_audit["reason"])
    min_acceptable_dur = max(1.6, float(clamped_duration) - 0.45)
    if qc.duration_sec < min_acceptable_dur:
        blockers.append(
            f"Proof clip too short ({qc.duration_sec:.2f}s < {min_acceptable_dur:.2f}s minimum live-action proof)."
        )
    if qc.duplicate_frame_ratio > 0.25:
        blockers.append(f"Static/duplicate frames too high ({qc.duplicate_frame_ratio * 100:.1f}% > 25%).")
    if qc.mean_frame_delta < 0.003:
        blockers.append(f"Insufficient human/scene motion in proof clip (mean_frame_delta={qc.mean_frame_delta}).")

    verified = len(blockers) == 0 and qc.passed and container_ok
    if not verified and not blockers:
        blockers.extend(qc.findings)

    verdict = "PASSED" if verified else "FAILED"
    gen_dur = float(clip_info.get("generation_duration_sec", 0.0))
    summary_msg = (
        f"Verified {qc.duration_sec:.2f}s photorealistic actor proof via {clip_info['model_id']} "
        f"on {status.gpu_device or 'CUDA GPU'} (gen={gen_dur:.1f}s, native={clip_info['native_width']}x{clip_info['native_height']}, "
        f"texture={tex_audit['texture_detail_score']}, motion={qc.mean_frame_delta})."
        if verified
        else " | ".join(blockers)
    )

    return {
        "verified": verified,
        "is_photorealistic": bool(tex_audit["is_photorealistic"]),
        "backend_used": status.backend_name,
        "model_name": clip_info["model_id"],
        "gpu_device": status.gpu_device or "CUDA GPU",
        "native_resolution": f"{clip_info['native_width']}x{clip_info['native_height']}",
        "frame_count": qc.frame_count or clip_info["frame_count"],
        "duration_sec": qc.duration_sec,
        "final_duration_sec": qc.duration_sec,
        "generation_duration_sec": gen_dur,
        "fps": qc.fps,
        "texture_detail_score": tex_audit["texture_detail_score"],
        "flat_fill_ratio": tex_audit["flat_fill_ratio"],
        "mean_frame_delta": qc.mean_frame_delta,
        "proof_mp4_path": os.path.abspath(out_mp4_path),
        "verification_result": verdict,
        "blockers": blockers,
        "message": summary_msg,
    }


def _get_system_ram_gb() -> float:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    return round(kb / (1024.0 * 1024.0), 2)
    except OSError:
        pass
    return 0.0


def _should_use_low_ram_mode() -> bool:
    flag = os.environ.get("FL_LOW_RAM_MODE", "").strip().lower()
    if flag in ("1", "true", "yes"):
        return True
    if flag in ("0", "false", "no"):
        return False
    ram_gb = _get_system_ram_gb()
    return ram_gb <= 0.0 or ram_gb < 24.0


def _release_memory(torch_mod: Any) -> None:
    gc.collect()
    try:
        if torch_mod.cuda.is_available():
            torch_mod.cuda.empty_cache()
            if hasattr(torch_mod.cuda, "ipc_collect"):
                torch_mod.cuda.ipc_collect()
    except Exception:
        pass
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def _select_cuda_dtype(torch_mod: Any) -> Any:
    """Uses bfloat16 on Ampere/Ada/Hopper (compute capability >= 8.0) and float16 on T4/Volta."""
    try:
        major, _ = torch_mod.cuda.get_device_capability(0)
        if major >= 8 and torch_mod.cuda.is_bf16_supported():
            return torch_mod.bfloat16
    except Exception:
        pass
    return torch_mod.float16


def _encode_wan_prompt_low_ram(
    model_id: str,
    use_i2v: bool,
    cinematic_prompt: str,
    negative_prompt: str,
    dtype: Any,
    torch_mod: Any,
    diffusers_mod: Any,
) -> Tuple[Any, Any]:
    """
    Encodes Wan prompt into lightweight CPU prompt_embeds & negative_prompt_embeds
    without holding the video transformer/VAE in RAM at the same time.
    Uses 4-bit UMT5 quantization when bitsandbytes is present, else direct CUDA shard placement.
    """
    # Clear any cached video transformer before loading the 11 GB UMT5 text encoder on 12.7 GB Colab hosts
    with _PIPELINE_LOCK:
        if _PIPELINE_CACHE:
            _PIPELINE_CACHE.clear()
    _release_memory(torch_mod)

    text_encoder = None
    pipe_enc = None
    try:
        try:
            from transformers import BitsAndBytesConfig, UMT5EncoderModel  # type: ignore

            use_4bit = False
            try:
                import bitsandbytes  # noqa: F401  # type: ignore
                use_4bit = True
            except ImportError:
                use_4bit = False

            if use_4bit:
                try:
                    bnb_cfg = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_compute_dtype=dtype,
                    )
                    text_encoder = UMT5EncoderModel.from_pretrained(
                        model_id,
                        subfolder="text_encoder",
                        quantization_config=bnb_cfg,
                        torch_dtype=dtype,
                        low_cpu_mem_usage=True,
                        device_map="auto",
                    )
                except Exception:
                    text_encoder = None

            if text_encoder is None:
                text_encoder = UMT5EncoderModel.from_pretrained(
                    model_id,
                    subfolder="text_encoder",
                    torch_dtype=dtype,
                    low_cpu_mem_usage=True,
                    device_map="auto",
                )
        except Exception:
            text_encoder = None

        pipe_cls = (
            diffusers_mod.WanImageToVideoPipeline
            if use_i2v
            else diffusers_mod.WanPipeline
        )
        enc_kwargs: Dict[str, Any] = {
            "transformer": None,
            "vae": None,
            "torch_dtype": dtype,
            "low_cpu_mem_usage": True,
        }
        if use_i2v:
            enc_kwargs["image_encoder"] = None
        if text_encoder is not None:
            enc_kwargs["text_encoder"] = text_encoder
        pipe_enc = pipe_cls.from_pretrained(model_id, **enc_kwargs)
        if text_encoder is None and hasattr(pipe_enc, "to"):
            pipe_enc.to("cuda")

        encoded = pipe_enc.encode_prompt(
            prompt=cinematic_prompt,
            negative_prompt=negative_prompt,
            do_classifier_free_guidance=True,
            device=torch_mod.device("cuda"),
            dtype=dtype,
        )
        prompt_embeds = encoded[0].detach().cpu()
        negative_prompt_embeds = encoded[1].detach().cpu()
        return prompt_embeds, negative_prompt_embeds
    finally:
        if pipe_enc is not None:
            del pipe_enc
        if text_encoder is not None:
            del text_encoder
        _release_memory(torch_mod)


def _get_or_load_pipeline(
    model_id: str,
    use_i2v: bool,
    torch_mod: Any,
    diffusers_mod: Any,
    exclude_text_encoder: bool = False,
) -> Any:
    key = (model_id, use_i2v, exclude_text_encoder)
    with _PIPELINE_LOCK:
        cached = _PIPELINE_CACHE.get(key)
        if cached is not None:
            return cached

        # Evict any previous pipeline so Colab 12.7 GB system RAM stays clean
        if _PIPELINE_CACHE:
            _PIPELINE_CACHE.clear()
            _release_memory(torch_mod)

        lower_id = model_id.lower()
        dtype = _select_cuda_dtype(torch_mod)

        if "wan" in lower_id:
            # Load Wan VAE in float32 if AutoencoderKLWan is available for crisp skin/color fidelity
            vae = None
            if hasattr(diffusers_mod, "AutoencoderKLWan"):
                try:
                    vae = diffusers_mod.AutoencoderKLWan.from_pretrained(
                        model_id,
                        subfolder="vae",
                        torch_dtype=torch_mod.float32,
                        low_cpu_mem_usage=True,
                    )
                except Exception:
                    vae = None
            pipe_cls = (
                diffusers_mod.WanImageToVideoPipeline
                if use_i2v
                else diffusers_mod.WanPipeline
            )
            kwargs: Dict[str, Any] = {
                "torch_dtype": dtype,
                "low_cpu_mem_usage": True,
            }
            if vae is not None:
                kwargs["vae"] = vae
            if exclude_text_encoder:
                kwargs["text_encoder"] = None
                kwargs["tokenizer"] = None
            pipe = pipe_cls.from_pretrained(model_id, **kwargs)
            if hasattr(diffusers_mod, "UniPCMultistepScheduler") and hasattr(pipe, "scheduler"):
                try:
                    pipe.scheduler = diffusers_mod.UniPCMultistepScheduler.from_config(
                        pipe.scheduler.config, flow_shift=3.0
                    )
                except Exception:
                    pass
        elif "ltx" in lower_id:
            pipe_cls = (
                diffusers_mod.LTXImageToVideoPipeline
                if use_i2v and hasattr(diffusers_mod, "LTXImageToVideoPipeline")
                else diffusers_mod.LTXPipeline
            )
            pipe = pipe_cls.from_pretrained(model_id, torch_dtype=dtype, low_cpu_mem_usage=True)
        else:
            pipe_cls = (
                diffusers_mod.CogVideoXImageToVideoPipeline
                if use_i2v
                else diffusers_mod.CogVideoXPipeline
            )
            pipe = pipe_cls.from_pretrained(model_id, torch_dtype=dtype, low_cpu_mem_usage=True)

        if _should_use_low_ram_mode() and hasattr(pipe, "enable_sequential_cpu_offload") and "wan" not in lower_id:
            pipe.enable_sequential_cpu_offload()
        elif hasattr(pipe, "enable_model_cpu_offload"):
            pipe.enable_model_cpu_offload()
        if hasattr(pipe, "vae"):
            if hasattr(pipe.vae, "enable_tiling"):
                pipe.vae.enable_tiling()
            if hasattr(pipe.vae, "enable_slicing"):
                pipe.vae.enable_slicing()

        _PIPELINE_CACHE[key] = pipe
        return pipe


def generate_photorealistic_cinema_clip(
    prompt: str,
    out_mp4_path: str,
    width: int = 1920,
    height: int = 1080,
    fps: int = 24,
    duration_sec: int = 5,
    ref_image_path: Optional[str] = None,
    seed: int = 42,
    audio_wav_path: Optional[str] = None,
    storage_dir: str = ".",
) -> Dict[str, Any]:
    """
    Executes real HuggingFace Diffusers photorealistic GPU video diffusion (`Wan2.1`, `CogVideoX`, or `LTX-Video`)
    for Hindi/Bollywood live-action scene synthesis. Strictly raises RuntimeError if GPU or trained
    model weights are missing.
    """
    status = probe_photorealistic_cinema_status(storage_dir)
    if not status.ready:
        raise RuntimeError(
            "Photorealistic live-action GPU backend unavailable: "
            + " | ".join(status.missing_requirements)
        )

    clamped_duration = max(2, min(10, int(duration_sec)))
    gen_started = time.monotonic()

    import torch  # type: ignore
    import diffusers  # type: ignore
    from PIL import Image  # type: ignore

    use_i2v = bool(ref_image_path and os.path.exists(ref_image_path) and status.i2v_model)
    model_id = status.i2v_model if use_i2v else (status.t2v_model or status.i2v_model)
    lower_id = model_id.lower()
    generator = torch.Generator(device="cuda").manual_seed(seed)

    cinematic_prompt = (
        f"Photorealistic 35mm live-action Bollywood cinema film footage, real Indian human actors with natural skin pores, "
        f"expressive facial acting, dynamic natural motion, naturalistic film lighting, shallow depth of field, high detail: {prompt}"
    )
    negative_prompt = (
        "cartoon, anime, 2d drawing, illustration, vector art, 3d render, cgi puppet, avatar, "
        "claymation, plastic skin, blurry faces, deformed anatomy, static slideshow, frozen image"
    )

    # Size natively to what fits VRAM cleanly without OOM
    is_small_vram = status.vram_mb < 22000
    is_wan_1_3b = "wan" in lower_id and "1.3b" in lower_id
    if is_wan_1_3b or (is_small_vram and "wan" in lower_id):
        # Wan2.1 1.3B native 480p (832x480 landscape or 480x832 portrait)
        gen_w = 480 if height > width else 832
        gen_h = 832 if height > width else 480
    elif "cogvideox-2b" in lower_id:
        gen_w = 720 if width >= height else 480
        gen_h = 480 if width >= height else 720
    else:
        gen_w = min(width, 1280) if status.vram_mb < 24576 else width
        gen_h = min(height, 720) if status.vram_mb < 24576 else height

    gen_w = max(256, (gen_w // 16) * 16)
    gen_h = max(256, (gen_h // 16) * 16)
    out_w = max(256, (width // 2) * 2)
    out_h = max(256, (height // 2) * 2)

    low_ram_wan = ("wan" in lower_id) and _should_use_low_ram_mode()
    dtype = _select_cuda_dtype(torch)
    prompt_embeds = None
    negative_prompt_embeds = None
    if low_ram_wan:
        prompt_embeds, negative_prompt_embeds = _encode_wan_prompt_low_ram(
            model_id=model_id,
            use_i2v=use_i2v,
            cinematic_prompt=cinematic_prompt,
            negative_prompt=negative_prompt,
            dtype=dtype,
            torch_mod=torch,
            diffusers_mod=diffusers,
        )

    pipe = _get_or_load_pipeline(
        model_id,
        use_i2v,
        torch,
        diffusers,
        exclude_text_encoder=low_ram_wan,
    )
    steps = int(os.environ.get("FL_PHOTOREAL_STEPS", "28"))

    if "wan" in lower_id:
        native_fps = 16
        # Wan requires (num_frames - 1) % 4 == 0: 33 frames @ 16fps = 2.0625s (shortest valid 2s proof), up to 129 frames (8.06s).
        raw_frames = max(33, min(129, int(round(clamped_duration * native_fps)) + 1))
        num_frames = ((raw_frames - 1) // 4) * 4 + 1
        call_kwargs: Dict[str, Any] = {
            "height": gen_h,
            "width": gen_w,
            "num_frames": num_frames,
            "num_inference_steps": steps,
            "guidance_scale": 5.0,
            "generator": generator,
        }
        if low_ram_wan and prompt_embeds is not None and negative_prompt_embeds is not None:
            exec_dev = getattr(pipe, "_execution_device", torch.device("cuda"))
            call_kwargs["prompt_embeds"] = prompt_embeds.to(device=exec_dev, dtype=dtype)
            call_kwargs["negative_prompt_embeds"] = negative_prompt_embeds.to(device=exec_dev, dtype=dtype)
        else:
            call_kwargs["prompt"] = cinematic_prompt
            call_kwargs["negative_prompt"] = negative_prompt
        if use_i2v and ref_image_path:
            call_kwargs["image"] = Image.open(ref_image_path).convert("RGB").resize((gen_w, gen_h))
        out = pipe(**call_kwargs)
        frames = out.frames[0]
    elif "ltx" in lower_id:
        native_fps = 24
        raw_frames = max(49, min(241, clamped_duration * native_fps + 1))
        num_frames = ((raw_frames - 1) // 8) * 8 + 1
        call_kwargs = {
            "prompt": cinematic_prompt,
            "negative_prompt": negative_prompt,
            "width": (gen_w // 32) * 32,
            "height": (gen_h // 32) * 32,
            "num_frames": num_frames,
            "num_inference_steps": steps,
            "guidance_scale": 3.0,
            "generator": generator,
        }
        if use_i2v and ref_image_path:
            call_kwargs["image"] = Image.open(ref_image_path).convert("RGB").resize((call_kwargs["width"], call_kwargs["height"]))
        out = pipe(**call_kwargs)
        frames = out.frames[0]
    else:
        native_fps = 8 if "2b" in lower_id else 16
        # CogVideoX-2b / 5b: shortest valid real sequence >=49 frames; FFmpeg trims cleanly to requested proof length.
        num_frames = 49 if "2b" in lower_id or native_fps == 8 else max(49, min(81, clamped_duration * native_fps + 1))
        call_kwargs = {
            "prompt": cinematic_prompt,
            "num_frames": num_frames,
            "num_inference_steps": steps,
            "guidance_scale": 6.0,
            "generator": generator,
        }
        if use_i2v and ref_image_path:
            call_kwargs["image"] = Image.open(ref_image_path).convert("RGB").resize((gen_w, gen_h))
        out = pipe(**call_kwargs)
        frames = out.frames[0]

    os.makedirs(os.path.dirname(os.path.abspath(out_mp4_path)), exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        for idx, frm in enumerate(frames):
            if hasattr(frm, "save"):
                pil_frm = frm.convert("RGB")
            else:
                arr = frm.detach().cpu().numpy() if hasattr(frm, "detach") else frm
                if getattr(arr, "dtype", None) is not None and arr.dtype.kind == "f":
                    max_v = float(arr.max()) if getattr(arr, "size", 0) else 1.0
                    scale = 255.0 if max_v <= 1.05 else 1.0
                    arr = (arr * scale).clip(0, 255).astype("uint8")
                elif getattr(arr, "dtype", None) is not None and str(arr.dtype) != "uint8":
                    arr = arr.clip(0, 255).astype("uint8")
                pil_frm = Image.fromarray(arr).convert("RGB")
            pil_frm.save(os.path.join(tmp, f"frame_{idx + 1:05d}.png"))

        # Preserve smooth real diffusion motion without duplicate frames, then trim video (+ audio if present)
        # to the exact requested duration (e.g. 2.00s proof clip).
        target_fps = max(native_fps, int(fps))
        vf_parts: List[str] = []
        if target_fps > native_fps:
            vf_parts.append(f"minterpolate=fps={target_fps}:mi_mode=blend")
        vf_parts.append(f"scale={out_w}:{out_h}:flags=lanczos")
        vf_chain = ",".join(vf_parts)

        cmd = ["ffmpeg", "-y", "-framerate", str(native_fps), "-i", os.path.join(tmp, "frame_%05d.png")]
        if audio_wav_path and os.path.exists(audio_wav_path):
            cmd.extend(["-i", audio_wav_path])
        cmd.extend(["-vf", vf_chain, "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p"])
        if audio_wav_path and os.path.exists(audio_wav_path):
            cmd.extend(["-c:a", "aac", "-b:a", "192k", "-shortest"])
        cmd.extend(["-t", f"{float(clamped_duration):.3f}", "-movflags", "+faststart", out_mp4_path])
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"Photorealistic MP4 encode failed: {proc.stderr[-300:]}")

    gen_elapsed = round(max(0.0, time.monotonic() - gen_started), 2)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "model_id": model_id,
        "gpu_device": status.gpu_device,
        "generation_duration_sec": gen_elapsed,
        "native_width": gen_w,
        "native_height": gen_h,
        "width": out_w,
        "height": out_h,
        "frame_count": len(frames),
        "native_fps": native_fps,
        "fps": target_fps,
        "is_upscaled": (gen_w != out_w or gen_h != out_h),
        "engine_kind": "neural_photorealistic_gpu",
    }

