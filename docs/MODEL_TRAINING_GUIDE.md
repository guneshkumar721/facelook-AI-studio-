# FaceLook VISION AI — Reproducible Model Training Guide

## 1. Reproducible CPU Experiment (`FL-MicroNet 1.0`) — Verified in Container
Zero external pip packages required (uses Python 3.11 + `ffmpeg`):

```bash
# Step 1: Generate real MP4 video dataset + manifest, train 14 epochs (672 steps),
# evaluate validation split, and save/register SHA-256 checkpoint:
PYTHONPATH=fl_vision_engine python3 -m fl_vision.training.train_micro

# Step 2: Verify checkpoint SHA-256 integrity and restored validation loss:
PYTHONPATH=fl_vision_engine python3 -m fl_vision.training.validate

# Step 3: Run Text-to-Video & Image-to-Video learned inference -> H.264 MP4:
PYTHONPATH=fl_vision_engine python3 -c '
from fl_vision.engines.micro_infer import run_learned_micro_inference
res = run_learned_micro_inference(
    checkpoint_path="fl_vision_engine/checkpoints/fl_micronet_v1.0.0.flckpt.json",
    prompt="Glowing cyan orb drifting right over dark navy horizon",
    output_mp4_path="fl_vision_engine/experiments/outputs/demo_t2v.mp4",
)
print(res.to_dict())
'
```

### Observed CPU Experiment Results
- **Checkpoint**: `fl_vision_engine/checkpoints/fl_micronet_v1.0.0.flckpt.json`
- **Training Loss**: `0.108766 -> 0.020037` (14 epochs, 672 steps)
- **Validation Loss**: `0.079253 -> 0.020546` (restored val loss `0.020546` exact match)
- **Limitations**: `FL-MicroNet 1.0` is a 32x32 coordinate neural field upscaled to 256x256 via `ffmpeg` for CPU reproducibility; it proves end-to-end training, checkpoint restoration, text/image conditioning, and MP4 decoding, not photorealistic general-domain video synthesis.

## 2. Full GPU Training (`FL-DiT 1.0` + `FL-3DVAE`)
On a Linux/Windows GPU workstation with CUDA + PyTorch >= 2.2:
```bash
cd fl_vision_engine
pip install -e ".[ml,worker,media]"
python3 -c '
from fl_vision.data.dataset_tools import prepare_and_validate_dataset
from fl_vision.training.train import TrainingConfig, train_fl_vision

manifest = prepare_and_validate_dataset("./open_video_dataset", "./out/manifest.jsonl").manifest_path
report = train_fl_vision(TrainingConfig(
    manifest_path=manifest,
    checkpoint_dir="./checkpoints",
    epochs=50,
    frames_per_clip=16,
    height=128,
    width=128,
))
print(report)
'
```
