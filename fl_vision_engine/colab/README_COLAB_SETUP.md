# FaceLook VISION AI — Google Colab Photorealistic GPU Deployment Guide

This folder provides the ready-to-run Google Colab GPU worker for **FaceLook VISION AI** (`FL-Vision Engine 1.0`).

## Why a Colab GPU Node is Required
- Photorealistic live-action Bollywood human acting cannot run on mobile CPUs or this 4-core CPU build container (`nvidia-smi: not found`, `0 MB VRAM`).
- FaceLook VISION AI enforces a **strict fail-closed Anti-Cartoon Guard**: `FlCharacterStageRenderer` (2.5D cartoons) and `FL-MicroNet` (`32x32` blobs) are blocked whenever Photorealistic Bollywood Live-Action mode is active.

## Compatible Open-Weights Pretrained Models
| Colab GPU Tier | VRAM / System RAM | Configured Pretrained Model | Native Output |
|---|---|---|---|
| **Free Colab T4** | 15 GB VRAM / ~12.7 GB RAM | `Wan-AI/Wan2.1-T2V-1.3B-Diffusers` (default) or `THUDM/CogVideoX-2b` | `832x480` @ 16 FPS (interpolated cleanly to 24 FPS) |
| **Colab Pro L4 / A100** | >=22 GB VRAM / >=28 GB RAM | `Wan-AI/Wan2.1-T2V-14B-Diffusers` + `Wan-AI/Wan2.1-I2V-14B-720P-Diffusers` | `1280x720` / `1920x1080` |

> Note: `Wan2.1-T2V-14B` requires >=28 GB CPU RAM even with offloading; on free 15 GB T4 (12.7 GB CPU RAM), `colab_launch.py` automatically selects `Wan-AI/Wan2.1-T2V-1.3B-Diffusers` so it runs cleanly without crashing.

## Step-by-Step Usage
1. Open [Google Colab](https://colab.research.google.com/) and upload **`FaceLook_Colab_GPU_Worker.ipynb`**.
2. Set **Runtime -> Change runtime type -> T4 GPU** (or L4 / A100).
3. In Colab **Secrets** (key icon on left sidebar):
   - Add **`NGROK_AUTHTOKEN`** and enable **Notebook access**.
   - *(Optional, recommended for zero-copy restarts)*: Add **`NGROK_DOMAIN`** (your reserved static Ngrok domain) and **`FL_WORKER_TOKEN`** (any private 16+ char passphrase).
4. Run Cells 1–4 to verify CUDA VRAM, unpack `fl_vision_engine` cleanly (preserving existing checkpoints & videos), install `diffusers >= 0.33.0` + official `ngrok` SDK, and configure the pretrained model.
5. **Run Cell 5 (Mandatory 5–10s Actor Proof Gate FIRST)**:
   - Generates a genuine **5–10 second** live-action human-actor test clip on GPU.
   - Runs `inspect_photorealistic_frame_texture` + `inspect_video_quality` (rejects cartoon/flat fills, static frames, or `< 4.5s` clips).
   - Plays the proof MP4 inline in Colab so you can visually inspect skin texture, human motion, and realism **before** starting any full movie.
6. **Run Cell 6 (Connect to Android App via Ngrok HTTPS)**:
   - Starts `fl_vision.worker.server` on port `8787` + a verified public HTTPS **Ngrok** tunnel (reusing your static domain when configured) and automatically reconnects if the tunnel drops.
   - Never prints raw secrets or tokens in notebook output.
   - Tap **1-Tap Auto-Pair in FaceLook App** or enter the **Worker URL** + **5-Min One-Time Pairing Code** in FaceLook VISION AI -> **Engine -> Compute & Settings**.
   - Once paired with a static Ngrok domain + persisted `FL_WORKER_TOKEN`, future Colab runs reconnect automatically.
