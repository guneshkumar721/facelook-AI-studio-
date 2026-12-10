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
1. Open [Google Colab](https://colab.research.google.com/) and upload **`fl_vision_engine/colab/FaceLook_Colab_GPU_Worker.ipynb`**.
2. Set **Runtime -> Change runtime type -> T4 GPU** (or L4 / A100).
3. Run Cells 1–4 to verify CUDA VRAM, load `fl_vision_engine`, install `diffusers >= 0.33.0`, and configure the pretrained model.
4. **Run Cell 5 (Mandatory 5–10s Actor Proof Gate FIRST)**:
   - Generates a genuine **5–10 second** live-action human-actor test clip on GPU.
   - Runs `inspect_photorealistic_frame_texture` + `inspect_video_quality` (rejects cartoon/flat fills, static frames, or `< 4.5s` clips).
   - Plays the proof MP4 inline in Colab so you can visually inspect skin texture, human motion, and realism **before** starting any full movie.
5. **Run Cell 6 (Connect to Android App)**:
   - Starts `fl_vision.worker.server` + a public HTTPS Cloudflare Quick Tunnel (`https://xxxx.trycloudflare.com`).
   - Copy the printed **Worker Base URL** and **Bearer Token** into FaceLook VISION AI -> **Engine -> Compute & Settings -> Test Health**.
   - Tap **Run Short Human-Actor Proof Check First** in Create Studio to pull and inspect the 5–10s live-action proof inside the app before running a full movie.
