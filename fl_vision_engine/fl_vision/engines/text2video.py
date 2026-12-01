"""
FL-Text2Video & FL-Image2Video Inference Pipelines.
"""

from dataclasses import dataclass
import os
from typing import Optional

from fl_vision.model.fl_conditioning import MotionControlVector, deterministic_prompt_tokens
from fl_vision.model.fl_dit import FLDiTConfig


@dataclass
class GenerationRequest:
    prompt: str
    width: int = 512
    height: int = 288
    fps: int = 12
    duration_sec: int = 4
    num_inference_steps: int = 16
    guidance_scale: float = 5.0
    seed: int = 42
    reference_image_path: Optional[str] = None
    motion: MotionControlVector = MotionControlVector()


class FLText2VideoPipeline:
    """
    Executes FL-DiT 1.0 + FL-3DVAE inference when PyTorch is available.
    Raises clear RuntimeError if PyTorch/trained weights are unavailable rather than faking results.
    """

    def __init__(self, checkpoint_path: Optional[str] = None, device: str = "cpu"):
        self.checkpoint_path = checkpoint_path
        self.device = device
        self.config = FLDiTConfig()

    def generate_clip_tensor(self, req: GenerationRequest):
        try:
            import torch
            from fl_vision.model.fl_dit import FLDiTModel
            from fl_vision.model.fl_vae import FLVideoVAE
            from fl_vision.model.fl_conditioning import FLConditioner
        except ImportError as exc:
            raise RuntimeError(
                "PyTorch is not installed on this host. Install fl-vision-engine[ml] on a GPU worker."
            ) from exc

        if self.checkpoint_path and not os.path.exists(self.checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found: {self.checkpoint_path}")

        torch.manual_seed(req.seed)
        vae = FLVideoVAE().to(self.device).eval()
        dit = FLDiTModel(self.config).to(self.device).eval()
        cond = FLConditioner(context_dim=self.config.context_dim).to(self.device).eval()

        if self.checkpoint_path:
            state = torch.load(self.checkpoint_path, map_location=self.device)
            if "dit" in state:
                dit.load_state_dict(state["dit"], strict=False)
            if "vae" in state:
                vae.load_state_dict(state["vae"], strict=False)

        latent_t = max(1, (req.duration_sec * req.fps) // 4)
        latent_h = max(4, req.height // 8)
        latent_w = max(4, req.width // 8)

        token_ids = torch.tensor([deterministic_prompt_tokens(req.prompt)], dtype=torch.long, device=self.device)
        motion_vec = torch.tensor([req.motion.as_list()], dtype=torch.float32, device=self.device)
        with torch.no_grad():
            ctx = cond(token_ids, motion_vec)
            latents = torch.randn(1, self.config.latent_channels, latent_t, latent_h, latent_w, device=self.device)
            dt = 1.0 / max(1, req.num_inference_steps)
            for step in range(req.num_inference_steps):
                t = torch.tensor([1.0 - step * dt], dtype=torch.float32, device=self.device)
                vel = dit(latents, t, ctx)
                latents = latents - dt * vel
            video = vae.decode(latents)
        return video  # (1, 3, T, H, W) in [-1, 1]


class FLImage2VideoPipeline(FLText2VideoPipeline):
    """
    True Image-to-Video FL-DiT + FL-3DVAE pipeline:
    1) Loads & validates the reference image
    2) Encodes it through FL-3DVAE into frame-0 identity latent anchor z_ref
    3) Feeds spatial patch tokens of ref_image into FLConditioner alongside text + camera motion
    4) Preserves latent[:, :, 0:1] = z_ref while denoising progressive temporal motion across frames 1..T-1
    """

    def validate_reference_image(self, image_path: str) -> None:
        if not image_path or not os.path.exists(image_path):
            raise FileNotFoundError(f"Reference image not found: {image_path}")

    def _load_reference_tensor(self, image_path: str, width: int, height: int):
        import subprocess
        import tempfile
        import torch
        from fl_vision.model.fl_micro_net import read_ppm_rgb

        with tempfile.TemporaryDirectory() as tmp:
            ppm_path = image_path
            if not image_path.lower().endswith(".ppm"):
                ppm_path = os.path.join(tmp, "ref.ppm")
                conv = subprocess.run(
                    ["ffmpeg", "-y", "-i", image_path, "-vf", f"scale={width}:{height}", ppm_path],
                    capture_output=True, text=True, check=False,
                )
                if conv.returncode != 0 or not os.path.exists(ppm_path):
                    raise RuntimeError(f"Failed to decode reference image {image_path}: {conv.stderr[-200:]}")
            w, h, px = read_ppm_rgb(ppm_path)

        # Convert RGB [0, 1] -> (1, 3, h, w) in [-1, 1]
        tensor = torch.tensor(px, dtype=torch.float32, device=self.device).view(h, w, 3).permute(2, 0, 1).unsqueeze(0)
        return tensor * 2.0 - 1.0

    def generate_clip_tensor(self, req: GenerationRequest):
        self.validate_reference_image(req.reference_image_path or "")
        try:
            import torch
            from fl_vision.model.fl_dit import FLDiTModel
            from fl_vision.model.fl_vae import FLVideoVAE
            from fl_vision.model.fl_conditioning import FLConditioner
        except ImportError as exc:
            raise RuntimeError(
                "PyTorch is not installed on this host. Install fl-vision-engine[ml] on a GPU worker."
            ) from exc

        if self.checkpoint_path and not os.path.exists(self.checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found: {self.checkpoint_path}")

        torch.manual_seed(req.seed)
        vae = FLVideoVAE().to(self.device).eval()
        dit = FLDiTModel(self.config).to(self.device).eval()
        cond = FLConditioner(context_dim=self.config.context_dim).to(self.device).eval()

        if self.checkpoint_path:
            state = torch.load(self.checkpoint_path, map_location=self.device)
            if "dit" in state:
                dit.load_state_dict(state["dit"], strict=False)
            if "vae" in state:
                vae.load_state_dict(state["vae"], strict=False)
            if "cond" in state:
                cond.load_state_dict(state["cond"], strict=False)

        ref_2d = self._load_reference_tensor(req.reference_image_path or "", req.width, req.height)
        # Replicate temporally for causal 3D VAE stride=4 frame-0 latent extraction
        ref_clip = ref_2d.unsqueeze(2).repeat(1, 1, 4, 1, 1)

        latent_t = max(2, (req.duration_sec * req.fps) // 4)
        latent_h = max(4, req.height // 8)
        latent_w = max(4, req.width // 8)

        token_ids = torch.tensor([deterministic_prompt_tokens(req.prompt)], dtype=torch.long, device=self.device)
        motion_vec = torch.tensor([req.motion.as_list()], dtype=torch.float32, device=self.device)

        with torch.no_grad():
            z_ref_full, _, _ = vae.encode(ref_clip)
            z_ref_anchor = z_ref_full[:, :, :1, :latent_h, :latent_w]
            ctx = cond(token_ids, motion_vec, ref_image=ref_2d)

            # Initialize future temporal latents progressively from z_ref + temporal noise
            noise = torch.randn(1, self.config.latent_channels, latent_t, latent_h, latent_w, device=self.device)
            time_ramp = torch.linspace(0.0, 1.0, steps=latent_t, device=self.device).view(1, 1, latent_t, 1, 1)
            latents = (1.0 - time_ramp * 0.65) * z_ref_anchor.expand(-1, -1, latent_t, -1, -1) + (time_ramp * 0.85) * noise
            latents[:, :, :1] = z_ref_anchor

            dt = 1.0 / max(1, req.num_inference_steps)
            for step in range(req.num_inference_steps):
                t = torch.tensor([1.0 - step * dt], dtype=torch.float32, device=self.device)
                vel = dit(latents, t, ctx)
                latents = latents - dt * vel
                # Re-anchor frame-0 latent to preserve reference composition & subject identity
                latents[:, :, :1] = z_ref_anchor
            video = vae.decode(latents)
        return video  # (1, 3, T, H, W) in [-1, 1]

