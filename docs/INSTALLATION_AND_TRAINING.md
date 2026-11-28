# FaceLook VISION AI — Installation, Training & Worker Guide

## 1. Android Application Setup
- **Application ID**: `com.aistudio.facelookvision.flvx9k`
- **Minimum SDK**: Android 7.0 (API 24), Target SDK 36.
- **Zero Paid APIs**: Requires no API keys, subscriptions, or paid cloud services.
- **Build APK**:
  ```bash
  gradle :app:assembleDebug
  ```
- **Run Unit & Robolectric Tests**:
  ```bash
  gradle :app:testDebugUnitTest
  ```

## 2. Self-Hosted FL-Vision Engine & GPU Worker (Zero Budget)
Run the Python engine on your own Linux/Windows/macOS workstation or free GPU host:
```bash
cd fl_vision_engine
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[ml,worker,media]"
```

Run the pure-Python engine test suite (works even without PyTorch):
```bash
PYTHONPATH=fl_vision_engine python3 -m unittest discover -s fl_vision_engine/tests -v
```

Start the self-hosted worker server:
```bash
cp fl_vision_engine/.env.worker.example fl_vision_engine/.env
# Edit FL_WORKER_TOKEN to a strong random secret
export FL_WORKER_TOKEN="your-strong-random-token"
uvicorn fl_vision.worker.server:create_app --factory --host 0.0.0.0 --port 8787
```
In the Android app (`Engine -> Compute & Settings`), enter your Worker URL (e.g., `http://10.0.2.2:8787` from Android emulator or HTTPS reverse-proxy URL over LAN/WAN) and Bearer token, then tap **Test Health**.

## 3. Dataset Preparation & Model Training Guide
1. **Collect Open-Licensed Video + Caption Pairs**: Place `.mp4` clips alongside matching `.txt` caption files in a directory (verify dataset license before training).
2. **Prepare & Validate Manifest**:
   ```python
   from fl_vision.data.dataset_tools import prepare_and_validate_dataset
   report = prepare_and_validate_dataset("./my_dataset", "./out/manifest.jsonl")
   print(report.to_dict())
   ```
3. **Train FL-DiT 1.0 (Rectified Flow)**:
   ```python
   from fl_vision.training.train import TrainingConfig, train_fl_vision
   result = train_fl_vision(TrainingConfig(
       manifest_path="./out/manifest.jsonl",
       checkpoint_dir="./checkpoints",
       epochs=20
   ))
   print(result)
   ```
4. **Benchmark & Quantize (INT8 Dynamic)**:
   ```python
   from fl_vision.training.benchmark import run_architecture_benchmark
   print(run_architecture_benchmark())
   ```
