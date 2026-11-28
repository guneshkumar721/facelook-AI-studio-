# FaceLook VISION AI — FL-Vision Engine 1.0 Architecture

## 1. Repository Audit Summary
Before implementation, the repository was audited:
- **Actual Workspace Stack**: Native Android Kotlin + Jetpack Compose (`com.example`, AGP 9.1.1, Kotlin 2.4.21, Room + KSP, DataStore, Retrofit/OkHttp/Moshi, Robolectric).
- **Absent Components**: No React/TypeScript/Vite/Express/Capacitor files and no pre-provisioned `google-services.json` / Firestore database existed on disk.
- **Architectural Decision**: Built a 100% independent, zero-budget native Android studio (`app/`) backed by Room + local file storage + Android `MediaCodec`/`MediaMuxer`, paired with FaceLook's self-contained Python/PyTorch neural architecture, training pipeline, dataset tools, and self-hosted worker (`fl_vision_engine/`).

## 2. Core FaceLook Engine Modules

### A. FL-Vision Core (`FlVisionCore.kt` / `fl_vision/core/`)
- Probes real device CPU cores, available/total RAM, free disk storage (`StatFs`), Vulkan hardware support, and hardware `video/avc` (`MediaCodecList`) encoders.
- Manages project directories, temporary file cleanup, checkpoint SHA-256 verification, and resumable scene-by-scene orchestration (`FLVisionOrchestrator`).

### B. FL-Scene Intelligence (`FlSceneIntelligence.kt` / `fl_vision/engines/scene_intelligence.py`)
- Decomposes prompts into 1, 5, 10, 15, 20, or 30-minute timelines (e.g., **30 minutes = 150 scenes x 12 seconds**).
- Computes a deterministic SHA-256 continuity anchor (`[ANCHOR:xxxxxxxx]`) and character/lighting bible shared across all scenes.
- Assigns narrative arc beats, camera motions (`dolly_in`, `slow_pan_right`, `orbit_subtle`, `tilt_up`, `static_locked`), transitions (`dip_to_black`, `crossfade`, `cut`), and subtitle lines.

### C. Original Neural Video Architecture (`fl_vision/model/`)
1. **FL-3DVAE (`fl_vae.py`)**: Causal 3D spatio-temporal video autoencoder using past-only temporal padding (`CausalConv3d`) and 3D residual blocks with 4x8x8 spatio-temporal latent compression.
2. **FL-Conditioning (`fl_conditioning.py`)**: Deterministic prompt token pipeline + 4-layer Transformer encoder + camera motion MLP `[pan_x, tilt_y, zoom, motion_strength]`.
3. **FL-DiT 1.0 (`fl_dit.py`)**: Factorized Spatio-Temporal Diffusion Transformer (`FactorizedSTDiTBlock`) alternating Spatial Self-Attention, Temporal Self-Attention, Cross-Attention conditioning, and AdaLN-Zero timestep modulation.

### D. Weight Ownership & Licensing Boundaries
- **FaceLook-Owned Source & Architecture**: All Kotlin studio code (`app/`) and `fl_vision_engine/` Python code (Apache-2.0).
- **Honesty & Training Status**: `FL-DiT 1.0` and `FL-3DVAE` are explicitly marked **Untrained (`isTrained = false`)** until trained on open-licensed datasets via `fl_vision.training.train` on user-owned GPU hardware.
- **On-Device Baseline**: `FL-Tiny Structural Synth` uses Android `MediaCodec` (`video/avc`) + `Canvas` / reference `Bitmap` pan-zoom transforms + `MediaMuxer` to produce real, playable, validated MP4 files on-device with zero paid APIs.

### E. FL-Render & FL-Voice (`FlRenderEngine.kt`, `FlVoiceAndSubtitleEngine.kt`)
- **FL-Render**: Encodes H.264 MP4 clips per scene, concatenates multi-scene clips via `MediaExtractor` + `MediaMuxer`, and validates ISO-BMFF `ftyp`/`moov`/`mdat` atoms + video track presence before marking a project completed.
- **FL-Voice**: Generates synchronized `.srt` subtitles and synthesizes `.wav` voice-over tracks via Android `TextToSpeech` (English, Urdu, Hindi when device TTS language packs are installed), falling back to a synchronized PCM WAV audio bed.
