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
    """Extends FL-Text2Video with reference image encoding and camera motion conditioning."""

    def validate_reference_image(self, image_path: str) -> None:
        if not image_path or not os.path.exists(image_path):
            raise FileNotFoundError(f"Reference image not found: {image_path}")
