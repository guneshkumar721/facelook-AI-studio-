"""
FL-Vision Validation & Checkpoint Restoration Script.
Loads a registered FaceLook checkpoint, verifies SHA-256 integrity, and evaluates validation loss.
"""

import argparse
import json
import os
import random

from fl_vision.core.checkpoint_manager import CheckpointManager
from fl_vision.model.fl_micro_net import FLMicroNet
from fl_vision.training.train_micro import _extract_feature_targets, evaluate_micro_loss


def validate_micro_checkpoint(manifest_path: str, checkpoint_dir: str, checkpoint_path: str) -> dict:
    mgr = CheckpointManager(checkpoint_dir)
    actual_sha = mgr.compute_sha256(checkpoint_path)
    records = [r for r in mgr.load_registry() if os.path.abspath(r.checkpoint_path) == os.path.abspath(checkpoint_path)]
    sha_matched = bool(records and records[-1].sha256 == actual_sha)

    restored = FLMicroNet.load_checkpoint(checkpoint_path)
    with open(manifest_path, "r", encoding="utf-8") as fh:
        entries = [json.loads(line) for line in fh if line.strip()]
    val_entry = entries[-1]
    val_video = val_entry["video_path"]
    if not os.path.exists(val_video):
        candidate_video = os.path.join(os.path.dirname(os.path.abspath(manifest_path)), os.path.basename(val_video))
        if os.path.exists(candidate_video):
            val_video = candidate_video
    val_pairs = _extract_feature_targets(
        restored,
        val_video,
        val_entry["caption"],
        restored.cfg.frame_width,
        restored.cfg.frame_height,
        seed=99 + len(entries) - 1,
    )
    random.seed(42)
    val_loss = round(evaluate_micro_loss(restored, val_pairs), 6)
    return {
        "checkpoint_path": os.path.abspath(checkpoint_path),
        "sha256": actual_sha,
        "registry_sha256_match": sha_matched,
        "is_trained": restored.is_trained,
        "training_steps": restored.training_steps,
        "validation_loss": val_loss,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validate FaceLook FL-MicroNet checkpoint integrity and val loss.")
    parser.add_argument("--manifest", default="fl_vision_engine/experiments/micro_dataset/manifest.jsonl")
    parser.add_argument("--ckpt-dir", default="fl_vision_engine/checkpoints")
    parser.add_argument("--ckpt", default="fl_vision_engine/checkpoints/fl_micronet_v1.0.0.flckpt.json")
    args = parser.parse_args()
    print(json.dumps(validate_micro_checkpoint(args.manifest, args.ckpt_dir, args.ckpt), indent=2))
