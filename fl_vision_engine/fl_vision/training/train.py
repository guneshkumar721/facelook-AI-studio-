"""
FL-Vision PyTorch Multi-Stage Training & Validation Pipeline (Rectified Flow / Velocity Matching).
Supports curriculum scaling: 256p -> 480p -> 720p -> 1080p Full HD (1920x1080 padded 1920x1088)
with FL-DiT 1.0 + FL-3DVAE + FL-TemporalNet + FL-SpatialNet.
Loads real extracted video frames via ffmpeg + PPM parser (no dummy random target tensors).
"""

import argparse
from dataclasses import dataclass
import json
import os
import tempfile
import time
from typing import Dict, List

from fl_vision.core.checkpoint_manager import CheckpointManager, ModelCheckpointRecord
from fl_vision.data.dataset_tools import extract_frames_ffmpeg
from fl_vision.model.fl_conditioning import MotionControlVector, deterministic_prompt_tokens
from fl_vision.model.fl_dit import FLDiTConfig
from fl_vision.model.fl_micro_net import read_ppm_rgb


STAGE_RESOLUTIONS: Dict[str, tuple] = {
    "256p": (256, 144),
    "480p": (854, 480),
    "720p": (1280, 720),
    "1080p": (1920, 1088),
}


@dataclass
class TrainingConfig:
    manifest_path: str
    checkpoint_dir: str
    epochs: int = 5
    batch_size: int = 1
    learning_rate: float = 1e-4
    frames_per_clip: int = 16
    height: int = 64
    width: int = 64
    model_version: str = "1.0.0-alpha"
    val_split: float = 0.2
    stage: str = "custom"          # "custom" | "256p" | "480p" | "720p" | "1080p"
    use_amp: bool = True
    resume_checkpoint: str = ""

    def resolved_dimensions(self) -> tuple:
        if self.stage in STAGE_RESOLUTIONS:
            return STAGE_RESOLUTIONS[self.stage]
        return (self.width, self.height)


def _load_video_tensor_from_mp4(video_path: str, frames_per_clip: int, width: int, height: int):
    import torch

    with tempfile.TemporaryDirectory() as tmp:
        frame_files = extract_frames_ffmpeg(video_path, tmp, fps=8, width=width, height=height, fmt="ppm")
        if not frame_files:
            raise RuntimeError(f"No frames extracted from {video_path}")
        chosen = frame_files[:frames_per_clip]
        while len(chosen) < frames_per_clip:
            chosen.append(chosen[-1])
        clip_frames: List[List[float]] = []
        for fpath in chosen:
            _, _, px = read_ppm_rgb(fpath)
            clip_frames.append([v * 2.0 - 1.0 for v in px])
        t_tensor = torch.tensor(clip_frames, dtype=torch.float32).view(1, frames_per_clip, height, width, 3)
        return t_tensor.permute(0, 4, 1, 2, 3)


def train_fl_vision(cfg: TrainingConfig) -> Dict:
    try:
        import torch
        import torch.nn.functional as F
        from fl_vision.model.fl_dit import FLDiTModel
        from fl_vision.model.fl_vae import FLVideoVAE
        from fl_vision.model.fl_conditioning import FLConditioner
        from fl_vision.model.fl_temporal_net import FLTemporalNet
        from fl_vision.model.fl_spatial_net import FLSpatialNet
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is not installed on this host. Use fl_vision.training.train_micro for CPU pure-Python training or install fl-vision-engine[ml] on a GPU host."
        ) from exc

    if not os.path.exists(cfg.manifest_path):
        raise FileNotFoundError(f"Dataset manifest not found: {cfg.manifest_path}")

    with open(cfg.manifest_path, "r", encoding="utf-8") as fh:
        samples = [json.loads(line) for line in fh if line.strip()]
    if not samples:
        raise ValueError("Dataset manifest is empty.")

    target_w, target_h = cfg.resolved_dimensions()
    val_count = max(1, int(len(samples) * cfg.val_split)) if len(samples) > 1 else 0
    train_samples = samples[:-val_count] if val_count > 0 else samples
    val_samples = samples[-val_count:] if val_count > 0 else samples

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dit_cfg = FLDiTConfig.for_1080p() if cfg.stage == "1080p" else FLDiTConfig()
    vae = FLVideoVAE().to(device).train()
    dit = FLDiTModel(dit_cfg).to(device).train()
    cond = FLConditioner(context_dim=dit_cfg.context_dim).to(device).train()
    temporal_net = FLTemporalNet(channels=dit_cfg.latent_channels).to(device).train()
    spatial_net = FLSpatialNet(channels=dit_cfg.latent_channels).to(device).train()

    if cfg.resume_checkpoint and os.path.exists(cfg.resume_checkpoint):
        ckpt = torch.load(cfg.resume_checkpoint, map_location=device)
        for key, mod in (("dit", dit), ("vae", vae), ("cond", cond), ("temporal_net", temporal_net), ("spatial_net", spatial_net)):
            if key in ckpt:
                mod.load_state_dict(ckpt[key], strict=False)

    all_params = (
        list(vae.parameters())
        + list(dit.parameters())
        + list(cond.parameters())
        + list(temporal_net.parameters())
        + list(spatial_net.parameters())
    )
    optimizer = torch.optim.AdamW(all_params, lr=cfg.learning_rate)
    amp_enabled = cfg.use_amp and device == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)

    os.makedirs(cfg.checkpoint_dir, exist_ok=True)
    mgr = CheckpointManager(cfg.checkpoint_dir)

    train_losses: List[float] = []
    val_losses: List[float] = []
    steps = 0

    for _ in range(cfg.epochs):
        for m in (dit, vae, cond, temporal_net, spatial_net):
            m.train()
        epoch_loss = 0.0
        for item in train_samples:
            video = _load_video_tensor_from_mp4(item["video_path"], cfg.frames_per_clip, target_w, target_h).to(device)
            with torch.cuda.amp.autocast(enabled=amp_enabled):
                recon, mean, logvar = vae(video)
                vae_loss = F.mse_loss(recon, video) + 1e-6 * (-0.5 * torch.mean(1 + logvar - mean.pow(2) - logvar.exp()))

                z0 = mean.detach()
                noise = torch.randn_like(z0)
                t = torch.rand(1, device=device)
                zt = (1.0 - t.view(1, 1, 1, 1, 1)) * z0 + t.view(1, 1, 1, 1, 1) * noise
                target_vel = noise - z0

                tokens = torch.tensor([deterministic_prompt_tokens(item["caption"])], dtype=torch.long, device=device)
                motion = torch.tensor([MotionControlVector().as_list()], dtype=torch.float32, device=device)
                ref_img = video[:, :, 0, :, :]
                ctx = cond(tokens, motion, ref_image=ref_img)
                pred_vel = spatial_net(temporal_net(dit(zt, t, ctx)))
                dit_loss = F.mse_loss(pred_vel, target_vel)
                loss = vae_loss + dit_loss

            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            epoch_loss += float(loss.item())
            steps += 1
        train_losses.append(round(epoch_loss / max(1, len(train_samples)), 6))

        for m in (dit, vae, cond, temporal_net, spatial_net):
            m.eval()
        val_acc = 0.0
        with torch.no_grad():
            for item in val_samples:
                video = _load_video_tensor_from_mp4(item["video_path"], cfg.frames_per_clip, target_w, target_h).to(device)
                recon, _, _ = vae(video)
                val_acc += float(F.mse_loss(recon, video).item())
        val_losses.append(round(val_acc / max(1, len(val_samples)), 6))

    ckpt_file = os.path.join(cfg.checkpoint_dir, f"fl_dit_{cfg.stage}_{cfg.model_version}.pt")
    torch.save(
        {
            "dit": dit.state_dict(),
            "cond": cond.state_dict(),
            "vae": vae.state_dict(),
            "temporal_net": temporal_net.state_dict(),
            "spatial_net": spatial_net.state_dict(),
            "stage": cfg.stage,
            "resolution": [target_w, target_h],
            "steps": steps,
        },
        ckpt_file,
    )
    sha = mgr.compute_sha256(ckpt_file)
    mgr.register_checkpoint(
        ModelCheckpointRecord(
            model_id="fl-dit-1.0",
            version=cfg.model_version,
            architecture=f"FL-DiT-1.0-FactorizedST-{cfg.stage}",
            ownership="facelook_owned",
            license_spdx="Apache-2.0",
            is_trained=True,
            training_steps=steps,
            checkpoint_path=os.path.abspath(ckpt_file),
            sha256=sha,
            quantization="fp16" if amp_enabled else "fp32",
        )
    )
    return {
        "checkpoint": ckpt_file,
        "stage": cfg.stage,
        "resolution": f"{target_w}x{target_h}",
        "steps": steps,
        "train_losses": train_losses,
        "val_losses": val_losses,
        "device": device,
        "timestamp": time.time(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train FL-DiT 1.0 + FL-3DVAE on a CUDA GPU host.")
    parser.add_argument("--manifest", required=True, help="Path to JSONL dataset manifest.")
    parser.add_argument("--ckpt-dir", default="fl_vision_engine/checkpoints")
    parser.add_argument("--stage", default="1080p", choices=["custom", "256p", "480p", "720p", "1080p"])
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--frames", type=int, default=16)
    parser.add_argument("--version", default="1.0.0-1080p")
    parser.add_argument("--resume", default="")
    args = parser.parse_args()
    result = train_fl_vision(
        TrainingConfig(
            manifest_path=args.manifest,
            checkpoint_dir=args.ckpt_dir,
            stage=args.stage,
            epochs=args.epochs,
            learning_rate=args.lr,
            frames_per_clip=args.frames,
            model_version=args.version,
            resume_checkpoint=args.resume,
        )
    )
    print(json.dumps(result, indent=2))
