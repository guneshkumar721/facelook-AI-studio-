"""
FL-MicroNet 1.0 Reproducible CPU Dataset Generator, Trainer, Validator & Checkpoint Registrar.
Executes genuine neural network training over real MP4-extracted video frames using pure Python 3.11 + ffmpeg.
"""

from dataclasses import dataclass, asdict
import json
import math
import os
import random
import subprocess
import tempfile
from typing import Dict, List, Tuple

from fl_vision.core.checkpoint_manager import CheckpointManager, ModelCheckpointRecord
from fl_vision.data.dataset_tools import extract_frames_ffmpeg, prepare_and_validate_dataset
from fl_vision.model.fl_conditioning import MotionControlVector, prompt_bow_features
from fl_vision.model.fl_micro_net import (
    FLMicroNet,
    MicroNetConfig,
    read_ppm_rgb,
    summarize_reference_image,
    write_ppm_rgb,
)


DATASET_SAMPLES_SPEC = [
    ("cyan_orb_right", "Glowing cyan orb drifting right over dark navy horizon", (0.05, 0.12, 0.25), (0.13, 0.85, 0.94), (0.8, 0.0)),
    ("indigo_wave_up", "Luminous indigo aurora rising upward across night sky", (0.06, 0.06, 0.18), (0.45, 0.42, 0.96), (0.0, -0.7)),
    ("amber_sun_glow", "Warm amber sun pulsing above volcanic ridge", (0.18, 0.08, 0.05), (0.96, 0.62, 0.07), (0.0, 0.2)),
    ("emerald_comet_diag", "Emerald comet streaking diagonally across deep space", (0.03, 0.14, 0.12), (0.07, 0.85, 0.55), (0.6, 0.5)),
    ("violet_nebula_pulse", "Violet nebula expanding gently over obsidian clouds", (0.12, 0.05, 0.20), (0.68, 0.54, 0.98), (-0.5, 0.0)),
]


def build_reproducible_video_dataset(dataset_dir: str, width: int = 32, height: int = 32, frames: int = 8) -> str:
    """
    Creates real H.264 MP4 clips + matching .txt captions on disk using ffmpeg from ground-truth
    analytical motion trajectories, then builds manifest.jsonl via dataset_tools.
    """
    os.makedirs(dataset_dir, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        for slug, caption, bg_rgb, fg_rgb, vel in DATASET_SAMPLES_SPEC:
            clip_tmp = os.path.join(tmp, slug)
            os.makedirs(clip_tmp, exist_ok=True)
            for f_idx in range(frames):
                nt = f_idx / max(1, frames - 1)
                cx = vel[0] * (nt - 0.5)
                cy = vel[1] * (nt - 0.5)
                pixels: List[float] = []
                for y in range(height):
                    ny = (2.0 * y / max(1, height - 1)) - 1.0
                    for x in range(width):
                        nx = (2.0 * x / max(1, width - 1)) - 1.0
                        dist2 = (nx - cx) ** 2 + (ny - cy) ** 2
                        glow = math.exp(-dist2 * 5.5)
                        r = bg_rgb[0] * (1.0 - glow) + fg_rgb[0] * glow
                        g = bg_rgb[1] * (1.0 - glow) + fg_rgb[1] * glow
                        b = bg_rgb[2] * (1.0 - glow) + fg_rgb[2] * glow
                        pixels.extend([r, g, b])
                write_ppm_rgb(os.path.join(clip_tmp, f"frame_{f_idx + 1:05d}.ppm"), width, height, pixels)

            mp4_out = os.path.join(dataset_dir, f"{slug}.mp4")
            cmd = [
                "ffmpeg", "-y", "-framerate", "8",
                "-i", os.path.join(clip_tmp, "frame_%05d.ppm"),
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                mp4_out,
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise RuntimeError(f"ffmpeg dataset clip build failed: {proc.stderr[-300:]}")
            with open(os.path.join(dataset_dir, f"{slug}.txt"), "w", encoding="utf-8") as fh:
                fh.write(caption + "\n")

    manifest_path = os.path.join(dataset_dir, "manifest.jsonl")
    prepare_and_validate_dataset(dataset_dir, manifest_path)
    return manifest_path


@dataclass
class MicroTrainReport:
    checkpoint_path: str
    checkpoint_sha256: str
    epochs: int
    steps: int
    train_loss_history: List[float]
    val_loss_history: List[float]
    restored_val_loss: float
    train_samples: int
    val_samples: int

    def to_dict(self) -> Dict:
        return asdict(self)


def _extract_feature_targets(
    model: FLMicroNet,
    video_path: str,
    caption: str,
    width: int,
    height: int,
    sample_pixels_per_frame: int = 48,
    seed: int = 7,
) -> List[Tuple[List[float], List[float]]]:
    rng = random.Random(seed)
    text_vec = prompt_bow_features(caption, dim=16)
    motion = MotionControlVector()
    pairs: List[Tuple[List[float], List[float]]] = []
    with tempfile.TemporaryDirectory() as tmp:
        frames = extract_frames_ffmpeg(video_path, tmp, fps=8, width=width, height=height, fmt="ppm")
        if not frames:
            raise RuntimeError(f"No frames extracted from {video_path}")
        ref_summary, ref_img = summarize_reference_image(frames[0])
        for f_idx, fpath in enumerate(frames):
            nt = f_idx / max(1, len(frames) - 1)
            _, _, px = read_ppm_rgb(fpath)
            coords = [(rng.randrange(width), rng.randrange(height)) for _ in range(sample_pixels_per_frame)]
            for x, y in coords:
                nx = (2.0 * x / max(1, width - 1)) - 1.0
                ny = (2.0 * y / max(1, height - 1)) - 1.0
                idx = (y * width + x) * 3
                target = [px[idx], px[idx + 1], px[idx + 2]]
                # Train both text-only (no ref) and image-conditioned branches
                use_img = (f_idx % 2 == 1)
                feat = model.build_features(
                    nx, ny, nt, text_vec,
                    ref_summary if use_img else [0.0, 0.0, 0.0, 0.0],
                    ref_img if use_img else None,
                    motion,
                )
                pairs.append((feat, target))
    return pairs


def evaluate_micro_loss(model: FLMicroNet, samples: List[Tuple[List[float], List[float]]]) -> float:
    total = 0.0
    for feat, target in samples:
        pred, _ = model.forward_single(feat)
        for k in range(3):
            diff = pred[k] - target[k]
            total += diff * diff
    return total / (3.0 * max(1, len(samples)))


def train_micro_model(
    manifest_path: str,
    checkpoint_dir: str,
    epochs: int = 12,
    lr: float = 0.04,
    batch_size: int = 32,
    version: str = "1.0.0",
) -> MicroTrainReport:
    with open(manifest_path, "r", encoding="utf-8") as fh:
        entries = [json.loads(line) for line in fh if line.strip()]
    if len(entries) < 2:
        raise ValueError("Need at least 2 dataset entries for train/validation split.")

    cfg = MicroNetConfig()
    model = FLMicroNet(cfg, seed=1337)

    train_entries = entries[:-1]
    val_entries = entries[-1:]

    train_pairs: List[Tuple[List[float], List[float]]] = []
    for idx, item in enumerate(train_entries):
        train_pairs.extend(_extract_feature_targets(model, item["video_path"], item["caption"], cfg.frame_width, cfg.frame_height, seed=10 + idx))

    val_pairs: List[Tuple[List[float], List[float]]] = []
    for idx, item in enumerate(val_entries):
        val_pairs.extend(_extract_feature_targets(model, item["video_path"], item["caption"], cfg.frame_width, cfg.frame_height, seed=99 + idx))

    rng = random.Random(42)
    train_losses: List[float] = []
    val_losses: List[float] = []

    for _ in range(epochs):
        rng.shuffle(train_pairs)
        ep_loss = 0.0
        batches = 0
        for start in range(0, len(train_pairs), batch_size):
            batch = train_pairs[start : start + batch_size]
            ep_loss += model.train_batch(batch, lr=lr)
            batches += 1
        train_losses.append(round(ep_loss / max(1, batches), 6))
        val_losses.append(round(evaluate_micro_loss(model, val_pairs), 6))

    os.makedirs(checkpoint_dir, exist_ok=True)
    ckpt_path = os.path.join(checkpoint_dir, f"fl_micronet_v{version}.flckpt.json")
    model.save_checkpoint(
        ckpt_path,
        metadata={"train_losses": train_losses, "val_losses": val_losses},
    )

    mgr = CheckpointManager(checkpoint_dir)
    sha = mgr.compute_sha256(ckpt_path)
    mgr.register_checkpoint(
        ModelCheckpointRecord(
            model_id="fl-micronet-1.0",
            version=version,
            architecture="FL-MicroNet-1.0-CPU-NeuralField",
            ownership="facelook_owned",
            license_spdx="Apache-2.0",
            is_trained=True,
            training_steps=model.training_steps,
            checkpoint_path=os.path.abspath(ckpt_path),
            sha256=sha,
            quantization="fp32",
        )
    )

    restored = FLMicroNet.load_checkpoint(ckpt_path)
    restored_val = round(evaluate_micro_loss(restored, val_pairs), 6)

    return MicroTrainReport(
        checkpoint_path=os.path.abspath(ckpt_path),
        checkpoint_sha256=sha,
        epochs=epochs,
        steps=model.training_steps,
        train_loss_history=train_losses,
        val_loss_history=val_losses,
        restored_val_loss=restored_val,
        train_samples=len(train_entries),
        val_samples=len(val_entries),
    )


if __name__ == "__main__":
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "experiments"))
    ds_dir = os.path.join(base_dir, "micro_dataset")
    ckpt_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "checkpoints"))
    manifest = build_reproducible_video_dataset(ds_dir)
    report = train_micro_model(manifest, ckpt_dir, epochs=14)
    print(json.dumps(report.to_dict(), indent=2))
