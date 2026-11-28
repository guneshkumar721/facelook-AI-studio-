# FaceLook VISION AI — Round 2 Technical Audit Report

## 1. Component-by-Component Audit (Learned vs Structural vs Unexecuted)

| Component | Location | Status | Reality Assessment |
|---|---|---|---|
| **FL-MicroNet 1.0** | `fl_vision_engine/fl_vision/model/fl_micro_net.py` | **Trained & Verified (CPU)** | Pure-Python 3.11 gradient-trained spacetime neural video field (31 -> 32 -> 32 -> 3). Trained 14 epochs (672 steps) on real FFmpeg-extracted video frames; train loss `0.108766 -> 0.020037`, val loss `0.079253 -> 0.020546`. Generates real learned frames decoded to H.264 MP4. |
| **FL-DiT 1.0** | `fl_vision_engine/fl_vision/model/fl_dit.py` | **Architecture Complete (Untrained)** | Original FaceLook factorized Spatial+Temporal Diffusion Transformer (`FactorizedSTDiTBlock`). Untrained because PyTorch (`torch`) and CUDA GPU are absent in this build container. |
| **FL-3DVAE** | `fl_vision_engine/fl_vision/model/fl_vae.py` | **Architecture Complete (Untrained)** | Causal 3D spatio-temporal autoencoder (`CausalConv3d`, 4x8x8 compression). Untrained due to missing PyTorch/GPU in build container. |
| **FL-Conditioning** | `fl_vision_engine/fl_vision/model/fl_conditioning.py` | **Active (MicroNet) + Ready (PyTorch)** | Semantic prompt embedding + camera motion vector + reference image patch conditioning. Active in `FL-MicroNet` and wired into `FLDiTModel` training/inference. |
| **FL-Tiny Structural Synth** | `app/src/main/java/com/example/engine/FlRenderEngine.kt` | **Baseline Structural Only** | On-device deterministic `Canvas` + `Bitmap` pan/zoom + `MediaCodec` H.264 MP4 encoder. **NOT a learned AI model**; strictly separated in UI/code as an on-device structural preview/baseline. |
| **Training & Dataset Tools** | `fl_vision_engine/fl_vision/data/dataset_tools.py`, `training/train.py`, `training/train_micro.py` | **Executed (`train_micro.py`) + Ready (`train.py`)** | `train.py` upgraded to load real FFmpeg-extracted RGB frames (no `torch.randn` targets) with train/val split. `train_micro.py` executed end-to-end and registered `fl_micronet_v1.0.0.flckpt.json`. |
| **Python Worker API** | `fl_vision_engine/fl_vision/worker/server.py` | **Live & Verified** | Zero-dependency stdlib `ThreadingHTTPServer` + FastAPI ASGI app with Bearer auth, rate limiting, `/projects/submit`, `/jobs/start`, `/jobs/{id}`, `/jobs/{id}/retry`, `/exports/{id}`, refusing inference if no trained checkpoint is present. |
| **Android Integration** | `app/src/main/java/com/example/data/remote/FlWorkerApi.kt`, `VisionRepository.kt`, `TimelineWorkspaceScreen.kt` | **Connected & Verified** | Full Retrofit client supporting health/auth, project + reference image submission, job polling, Room scene sync, failed job retry, MP4 streaming download, and ISO-BMFF validation. |

## 2. Explicit Boundaries
- **No Silent Fallback**: `VisionRepository.runLearnedWorkerGeneration` explicitly checks `health.learnedModelReady` and fails cleanly if no trained model checkpoint exists on the worker—it never substitutes `FL-Tiny Structural Synth`.
- **30-Minute (150-Scene) Pipeline vs Model Capacity**: Scene decomposition, pause/resume, failure retry, single-scene regeneration, and FFmpeg 1800-second MP4 assembly are verified end-to-end. Photorealistic 30-minute HD video synthesis requires training `FL-DiT 1.0` + `FL-3DVAE` on multi-GPU hardware with large open-licensed video corpora.
