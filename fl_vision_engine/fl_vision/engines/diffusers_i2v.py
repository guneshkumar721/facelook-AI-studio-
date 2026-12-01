"""
Optional Compatible GPU Diffusers Image-to-Video (I2V) Backend Adapter.
Ownership: Original FaceLook Worker Adapter (Apache-2.0).

Supports real open-weights Image-to-Video video diffusion models on a user-hosted
GPU worker (CUDA VRAM >= 8-24 GB) when PyTorch + HuggingFace Diffusers + CUDA are
installed and `FL_DIFFUSERS_I2V_MODEL` is configured, for example:
  - stabilityai/stable-video-diffusion-img2vid-xt
  - THUDM/CogVideoX-5b-I2V
  - Wan-AI/Wan2.1-I2V-14B-480P-Diffusers

Fail-closed guarantee:
Never fakes neural inference on CPU hosts where torch/diffusers/CUDA are absent.
"""

import os
import subprocess
import tempfile
from typing import Any, Dict, Optional


def probe_diffusers_i2v_status() -> Dict[str, Any]:
    configured_model = os.environ.get("FL_DIFFUSERS_I2V_MODEL", "").strip()
    torch_installed = False
    diffusers_installed = False
    pil_installed = False
    cuda_available = False
    vram_mb = 0

    try:
        import torch  # type: ignore

        torch_installed = True
        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            props = torch.cuda.get_device_properties(0)
            vram_mb = int(props.total_memory // (1024 * 1024))
    except ImportError:
        pass

    try:
        import diffusers  # noqa: F401  # type: ignore

        diffusers_installed = True
    except ImportError:
        pass

    try:
        import PIL  # noqa: F401  # type: ignore

        pil_installed = True
    except ImportError:
        pass

    ready = bool(
        torch_installed
        and diffusers_installed
        and pil_installed
        and cuda_available
        and configured_model
    )

    if not torch_installed or not diffusers_installed:
        reason = (
            "Unavailable: install torch + diffusers + pillow + transformers + accelerate "
            "on a CUDA GPU host and set FL_DIFFUSERS_I2V_MODEL."
        )
    elif not cuda_available:
        reason = "Unavailable: CUDA GPU not detected on this worker."
    elif not configured_model:
        reason = "Ready to configure: set FL_DIFFUSERS_I2V_MODEL (e.g. THUDM/CogVideoX-5b-I2V)."
    else:
        reason = f"GPU Diffusers I2V Ready ({configured_model}, {vram_mb} MB VRAM)."

    return {
        "torch_installed": torch_installed,
        "diffusers_installed": diffusers_installed,
        "cuda_available": cuda_available,
        "vram_mb": vram_mb,
        "configured_model": configured_model,
        "ready": ready,
        "reason": reason,
    }


def generate_diffusers_i2v(
    ref_image_path: str,
    prompt: str,
    output_mp4_path: str,
    width: int = 854,
    height: int = 480,
    fps: int = 24,
    duration_sec: int = 4,
    seed: int = 42,
    audio_wav_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Runs real Diffusers GPU Image-to-Video inference from `ref_image_path` + `prompt`.
    Raises RuntimeError immediately if Diffusers/CUDA/model config are unavailable.
    """
    status = probe_diffusers_i2v_status()
    if not status["ready"]:
        raise RuntimeError(f"Diffusers I2V backend unavailable: {status['reason']}")
    if not ref_image_path or not os.path.exists(ref_image_path):
        raise FileNotFoundError(f"Reference image not found: {ref_image_path}")

    import torch  # type: ignore
    from PIL import Image  # type: ignore
    import diffusers  # type: ignore

    model_id = status["configured_model"]
    lower_id = model_id.lower()
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    image = Image.open(ref_image_path).convert("RGB").resize((width, height))
    generator = torch.Generator(device="cuda").manual_seed(seed)

    frames = []
    if "stable-video-diffusion" in lower_id or "svd" in lower_id:
        pipe = diffusers.StableVideoDiffusionPipeline.from_pretrained(
            model_id, torch_dtype=dtype
        ).to("cuda")
        num_frames = max(14, min(25, duration_sec * min(fps, 12)))
        result = pipe(
            image,
            num_frames=num_frames,
            decode_chunk_size=8,
            motion_bucket_id=127,
            noise_aug_strength=0.02,
            generator=generator,
        )
        frames = result.frames[0]
    elif "wan" in lower_id:
        pipe = diffusers.WanImageToVideoPipeline.from_pretrained(
            model_id, torch_dtype=dtype
        ).to("cuda")
        num_frames = max(17, min(81, duration_sec * min(fps, 16)))
        result = pipe(
            image=image,
            prompt=prompt,
            height=height,
            width=width,
            num_frames=num_frames,
            guidance_scale=5.0,
            generator=generator,
        )
        frames = result.frames[0]
    else:
        pipe = diffusers.CogVideoXImageToVideoPipeline.from_pretrained(
            model_id, torch_dtype=dtype
        ).to("cuda")
        num_frames = max(17, min(49, duration_sec * min(fps, 12)))
        result = pipe(
            image=image,
            prompt=prompt,
            num_frames=num_frames,
            num_inference_steps=30,
            guidance_scale=6.0,
            generator=generator,
        )
        frames = result.frames[0]

    if not frames or len(frames) < 2:
        raise RuntimeError("Diffusers I2V pipeline returned fewer than 2 generated frames.")

    os.makedirs(os.path.dirname(os.path.abspath(output_mp4_path)), exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        for idx, pil_frame in enumerate(frames):
            if hasattr(pil_frame, "save"):
                pil_frame.save(os.path.join(tmp, f"frame_{idx + 1:05d}.png"))
            else:
                Image.fromarray(pil_frame).save(os.path.join(tmp, f"frame_{idx + 1:05d}.png"))

        out_w = (width // 2) * 2
        out_h = (height // 2) * 2
        cmd = [
            "ffmpeg", "-y", "-framerate", str(fps),
            "-i", os.path.join(tmp, "frame_%05d.png"),
        ]
        if audio_wav_path and os.path.exists(audio_wav_path):
            cmd.extend(["-i", audio_wav_path])
        cmd.extend(["-vf", f"scale={out_w}:{out_h}:flags=bicubic", "-c:v", "libx264", "-pix_fmt", "yuv420p"])
        if audio_wav_path and os.path.exists(audio_wav_path):
            cmd.extend(["-c:a", "aac", "-b:a", "128k", "-shortest"])
        cmd.extend(["-movflags", "+faststart", output_mp4_path])
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"Diffusers I2V MP4 mux failed: {proc.stderr[-300:]}")

    return {
        "model_id": model_id,
        "frame_count": len(frames),
        "output_mp4_path": os.path.abspath(output_mp4_path),
        "width": out_w,
        "height": out_h,
        "fps": fps,
        "engine_kind": "neural_diffusers_gpu",
    }
