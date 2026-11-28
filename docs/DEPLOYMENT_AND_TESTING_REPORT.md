# FaceLook VISION AI — Security, Deployment & Testing Guide

## 1. Security Architecture
- **Bearer Worker Authentication**: Self-hosted worker (`fl_vision/worker/server.py`) enforces constant-time `hmac.compare_digest` Bearer token validation (`FL_WORKER_TOKEN`).
- **Rate Limiting & Upload Validation**: Sliding-window per-IP rate limiting (`FL_RATE_LIMIT_PER_MIN`), strict regex ID sanitization (`SAFE_ID_RE`), and upload size limits prevent path traversal and abuse.
- **No Arbitrary Shell Execution**: Neither the Android app nor the Python worker passes user-supplied strings to shell interpreters.
- **Android Network Security**: `network_security_config.xml` enforces HTTPS globally while allowing cleartext only for local loopback/emulator testing (`localhost`, `127.0.0.1`, `10.0.2.2`).
- **Zero-Permission Photo Picker**: Image-to-Video uses `ActivityResultContracts.PickVisualMedia` without broad `READ_EXTERNAL_STORAGE` / `READ_MEDIA_IMAGES` permissions.
- **Private FileProvider Sharing**: Exported MP4s are shared strictly via `FileProvider` scoped to `files/facelook_vision/`.

## 2. Production Deployment (Zero-Budget Self-Hosted)
1. **Android Release APK / AAB**: Build signed release artifacts with `gradle :app:bundleRelease` or `gradle :app:assembleRelease` using AI Studio signing/build configuration.
2. **Self-Hosted Worker Deployment**: Host `fl_vision_engine` behind an HTTPS reverse proxy (Caddy/Nginx/Cloudflare Tunnel) on a workstation or GPU node with `FL_WORKER_TOKEN` set in `.env`.
3. **Training Before Production AI Video**: Before enabling photorealistic `FL-DiT 1.0` generation, train checkpoints on verified open-licensed datasets (`fl_vision/training/train.py`) and register SHA-256 checksums in `checkpoints_manifest.json`.

## 3. Verification & Blocker Summary
- **Verified**:
  - Python FL-Vision Engine unit/integration tests (`python3 -m unittest discover -s fl_vision_engine/tests -v`)
  - Android compilation (`compile_applet`)
  - Android JVM + Robolectric CUJ tests (`gradle :app:testDebugUnitTest`)
- **Environment / Hardware Blockers Documented Honestly**:
  - PyTorch (`torch`) and CUDA GPU hardware are not installed in this cloud build container, so `FL-DiT 1.0` / `FL-3DVAE` neural training and GPU inference could not be executed in the container; they are implemented and ready to run on a PyTorch GPU host.
  - Android `MediaCodec` hardware H.264 encoding runs on real Android devices/emulators (no ADB/emulator access inside the build agent container).
