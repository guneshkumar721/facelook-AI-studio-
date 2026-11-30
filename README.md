# FaceLook VISION AI (`FL-Vision Engine 1.0`)

Independent zero-budget AI video generation platform and native Android Jetpack Compose studio (`com.aistudio.facelookvision.flvx9k`).

## Key Capabilities
- **One Prompt -> One Continuous Film (`Generate Continuous Film`)**: Enter a single story/visual prompt (plus optional Photo Picker reference image), pick duration (up to 30 minutes) and resolution tier, and run automated internal windowing with checkpointing, Pause/Resume/Cancel, recovery, continuous audio, MP4 assembly, and pre-export QC.
- **Modular Independent Python Engine (`fl_vision_engine/`)**:
  - `FL-MicroNet 1.0`: Trained CPU pure-Python neural video model (`32x32` native neural field upscaled to `854x480` H.264+AAC MP4 previews).
  - `FL-LongContext` (`long_context.py`), `FL-World Memory` (`world_memory.py`), `FL-LongMotion` (`long_motion.py`)
  - `FL-SpatialNet` (`fl_spatial_net.py`), `FL-TemporalNet` (`fl_temporal_net.py`), `FL-Continuity Engine` (`continuity_engine.py`)
  - `FL-Audio Engine` (`audio_engine.py`), `FL-Cinema Engine` (`cinema_engine.py`), `FL-Render Engine` (`render.py`)
  - `FL-DiT 1.0` (`fl_dit.py`), `FL-3DVAE` (`fl_vae.py`), `FL-HD Pipeline` (`hd_pipeline.py`) — gated until trained GPU weights (`>=12 GB` VRAM for 1080p) are connected.
- **Native Android App (`app/`)**: Jetpack Compose Material 3, Room DB (`version = 3`, `MIGRATION_1_2` + `MIGRATION_2_3`), DataStore settings, Photo Picker, in-app `VideoView` MP4 preview player, offline `FL-Tiny` `MediaCodec` baseline, and Self-Hosted Worker HTTP client (`/api/v1/generate`, `/pause`, `/resume`, `/cancel`, `/export`, `/qc`).

## Honest Hardware & Resolution Gating
- **CPU / On-Device:** Supports up to **480p SD (`854x480`)** upscaled preview (`native_model_resolution: 32x32` on `FL-MicroNet 1.0`), never falsely claiming native HD/4K.
- **Native 720p – 4K (`1080p Full HD`):** Strictly fail-closed until PyTorch + CUDA GPU (`>=12,288 MB` VRAM for 1080p) + trained `FL-DiT 1.0` checkpoints are available.

## Quick Start & Verification
```bash
# 1. Verify Python engine & run all 20 tests
python3 -m compileall -q fl_vision_engine/fl_vision
PYTHONPATH=fl_vision_engine python3 -m fl_vision.training.validate
PYTHONPATH=fl_vision_engine python3 -m unittest discover -s fl_vision_engine/tests -v

# 2. Run Android unit, Room, Robolectric & Compose tests + build APK
gradle :app:testDebugUnitTest :app:assembleDebug

# 3. Start local Self-Hosted Python Worker
PYTHONPATH=fl_vision_engine python3 -m fl_vision.worker.server --host 0.0.0.0 --port 8765 --token YOUR_SECRET
```

## Pre-Built Deliverables (`delivery/`)
- `delivery/facelook-vision-debug.apk` — Installable Android Debug APK
- `delivery/facelook-vision-source.zip` — Complete self-contained source archive
- `delivery/sample-text-to-video.mp4` — Verified unified T2V H.264+AAC MP4 sample (`854x480`, 24 FPS)
- `delivery/sample-image-to-video.mp4` — Verified unified I2V H.264+AAC MP4 sample (`854x480`, 24 FPS)
- `delivery/SHA256SUMS.txt` — SHA-256 checksums

See [`docs/MASTER_COMPLETION_REPORT.md`](docs/MASTER_COMPLETION_REPORT.md) for complete architecture, training instructions, and measured verification telemetry.
