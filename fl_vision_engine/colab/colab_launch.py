"""
FaceLook VISION AI — Google Colab GPU Worker Launcher & Pretrained Model Auto-Configurator.
Ownership: Original FaceLook Architecture (Apache-2.0).

Auto-detects Colab GPU VRAM & System RAM, configures a compatible open-weights
photorealistic video diffusion model (Wan2.1-T2V-1.3B for free 15GB T4, or
Wan2.1-T2V-14B / CogVideoX-5b for L4/A100 22GB+), enforces the 5-10s human-actor
visual proof gate before serving full-film jobs, and launches the HTTP worker.
"""

from dataclasses import dataclass
import os
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
from typing import Dict, Optional, Tuple


MODEL_PROFILES: Dict[str, Dict[str, str]] = {
    "wan2.1-1.3b": {
        "t2v_model": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        "i2v_model": "",
        "tier": "Free Colab T4 (15 GB VRAM / 12.7 GB RAM)",
        "native_res": "832x480 @ 16 FPS",
    },
    "cogvideox-2b": {
        "t2v_model": "THUDM/CogVideoX-2b",
        "i2v_model": "",
        "tier": "Free Colab T4 (15 GB VRAM / 12.7 GB RAM)",
        "native_res": "720x480 @ 8 FPS",
    },
    "wan2.1-14b": {
        "t2v_model": "Wan-AI/Wan2.1-T2V-14B-Diffusers",
        "i2v_model": "Wan-AI/Wan2.1-I2V-14B-720P-Diffusers",
        "tier": "Colab Pro L4 / A100 (>=22 GB VRAM & >=32 GB RAM)",
        "native_res": "1280x720 @ 16 FPS",
    },
    "cogvideox-5b": {
        "t2v_model": "THUDM/CogVideoX-5b",
        "i2v_model": "THUDM/CogVideoX-5b-I2V",
        "tier": "Colab Pro L4 / A100 (>=22 GB VRAM & >=28 GB RAM)",
        "native_res": "720x480 / 1280x720",
    },
    "ltx-video": {
        "t2v_model": "Lightricks/LTX-Video-0.9.5",
        "i2v_model": "Lightricks/LTX-Video-0.9.5",
        "tier": "Colab T4 / L4 / A100",
        "native_res": "768x512 @ 24 FPS",
    },
}


@dataclass(frozen=True)
class ColabHardwareProfile:
    gpu_available: bool
    gpu_name: str
    vram_mb: int
    system_ram_gb: float
    free_disk_gb: float


def detect_colab_hardware(storage_dir: str = ".") -> ColabHardwareProfile:
    abs_storage = os.path.abspath(storage_dir or ".")
    os.makedirs(abs_storage, exist_ok=True)
    usage = shutil.disk_usage(abs_storage)
    free_disk_gb = round(usage.free / (1024.0 ** 3), 2)

    system_ram_gb = 0.0
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    system_ram_gb = round(kb / (1024.0 * 1024.0), 2)
                    break
    except OSError:
        system_ram_gb = 0.0

    gpu_available = False
    gpu_name = "CPU-only (No CUDA GPU)"
    vram_mb = 0
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            gpu_available = True
            gpu_name = props.name
            vram_mb = int(props.total_memory // (1024 * 1024))
    except ImportError:
        pass

    return ColabHardwareProfile(
        gpu_available=gpu_available,
        gpu_name=gpu_name,
        vram_mb=vram_mb,
        system_ram_gb=system_ram_gb,
        free_disk_gb=free_disk_gb,
    )


def select_colab_model_profile(
    profile_name: str,
    hw: ColabHardwareProfile,
) -> Tuple[str, Dict[str, str]]:
    """
    Chooses a compatible open-weights photorealistic video diffusion model.
    On Free Colab T4 (15 GB VRAM / ~12.7 GB CPU RAM), forces Wan2.1-1.3B (not 14B) to avoid OOM.
    """
    norm = profile_name.strip().lower()
    if norm and norm != "auto" and norm in MODEL_PROFILES:
        return norm, MODEL_PROFILES[norm]

    if hw.gpu_available and hw.vram_mb >= 22000 and hw.system_ram_gb >= 28.0:
        return "wan2.1-14b", MODEL_PROFILES["wan2.1-14b"]
    return "wan2.1-1.3b", MODEL_PROFILES["wan2.1-1.3b"]


def configure_colab_env(
    storage_dir: str,
    checkpoint_dir: str,
    profile_name: str = "auto",
    worker_token: str = "",
    hw: Optional[ColabHardwareProfile] = None,
) -> Dict[str, str]:
    abs_storage = os.path.abspath(storage_dir)
    abs_ckpt = os.path.abspath(checkpoint_dir)
    os.makedirs(abs_storage, exist_ok=True)
    os.makedirs(abs_ckpt, exist_ok=True)

    hw_info = hw or detect_colab_hardware(abs_storage)
    selected_key, spec = select_colab_model_profile(profile_name, hw_info)
    token = worker_token.strip() or os.environ.get("FL_WORKER_TOKEN", "").strip() or f"flk_{secrets.token_urlsafe(18)}"

    os.environ["FL_STORAGE_DIR"] = abs_storage
    os.environ["FL_CHECKPOINT_DIR"] = abs_ckpt
    os.environ["FL_WORKER_TOKEN"] = token
    os.environ["FL_PHOTOREAL_T2V_MODEL"] = spec["t2v_model"]
    if spec["i2v_model"]:
        os.environ["FL_PHOTOREAL_I2V_MODEL"] = spec["i2v_model"]
        os.environ["FL_DIFFUSERS_I2V_MODEL"] = spec["i2v_model"]
    else:
        os.environ.pop("FL_PHOTOREAL_I2V_MODEL", None)

    return {
        "profile_key": selected_key,
        "t2v_model": spec["t2v_model"],
        "i2v_model": spec["i2v_model"],
        "tier": spec["tier"],
        "native_res": spec["native_res"],
        "token": token,
        "gpu_name": hw_info.gpu_name,
        "vram_mb": str(hw_info.vram_mb),
        "system_ram_gb": str(hw_info.system_ram_gb),
        "free_disk_gb": str(hw_info.free_disk_gb),
        "storage_dir": abs_storage,
        "checkpoint_dir": abs_ckpt,
    }


def run_colab_proof_gate(
    prompt: str = "Photorealistic Bollywood live-action scene: young Indian actor and actress standing in warm golden dusk light on a Mumbai rooftop, natural blinking, head turn, expressive smiling dialogue, realistic skin pores, 35mm cinema lens.",
    out_mp4_path: str = "/content/fl_worker_storage/colab_actor_proof.mp4",
    duration_sec: int = 5,
    width: int = 832,
    height: int = 480,
    fps: int = 24,
    storage_dir: str = "/content/fl_worker_storage",
) -> Dict[str, object]:
    from fl_vision.engines.diffusers_cinema import run_short_actor_visual_proof

    abs_storage = os.path.abspath(storage_dir)
    os.makedirs(abs_storage, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(out_mp4_path)), exist_ok=True)
    clamped = max(5, min(10, int(duration_sec)))
    return run_short_actor_visual_proof(
        prompt=prompt,
        out_mp4_path=out_mp4_path,
        width=width,
        height=height,
        fps=fps,
        duration_sec=clamped,
        storage_dir=abs_storage,
    )


def start_background_worker(
    host: str = "127.0.0.1",
    port: int = 8787,
    storage_dir: Optional[str] = None,
    checkpoint_dir: Optional[str] = None,
    token: Optional[str] = None,
):
    from fl_vision.worker.server import WorkerRuntimeState, create_stdlib_server

    s_dir = storage_dir or os.environ.get("FL_STORAGE_DIR", "./fl_worker_storage")
    c_dir = checkpoint_dir or os.environ.get("FL_CHECKPOINT_DIR", "./checkpoints")
    tok = token or os.environ.get("FL_WORKER_TOKEN", "")
    if not tok:
        raise ValueError("FL_WORKER_TOKEN must be set before starting worker.")

    state = WorkerRuntimeState(s_dir, c_dir, tok)
    server = create_stdlib_server(host, port, state)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, state, thread


def launch_cloudflared_tunnel(port: int = 8787, timeout_sec: int = 30) -> Tuple[subprocess.Popen, str]:
    """Starts a zero-account Cloudflare Quick Tunnel pointing to the local FL-Vision worker."""
    cf_bin = shutil.which("cloudflared")
    if not cf_bin:
        raise FileNotFoundError("cloudflared binary not found in PATH.")
    proc = subprocess.Popen(
        [cf_bin, "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{port}"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    deadline = time.time() + timeout_sec
    url_re = re.compile(r"(https://[a-zA-Z0-9-]+\.trycloudflare\.com)")
    public_url = ""
    while time.time() < deadline:
        line = proc.stdout.readline() if proc.stdout else ""
        if not line:
            if proc.poll() is not None:
                break
            time.sleep(0.2)
            continue
        match = url_re.search(line)
        if match:
            public_url = match.group(1)
            break
    if not public_url:
        proc.terminate()
        raise RuntimeError("Timed out waiting for Cloudflare Quick Tunnel URL.")
    return proc, public_url


if __name__ == "__main__":
    s_dir = os.environ.get("FL_STORAGE_DIR", "./fl_worker_storage")
    c_dir = os.environ.get("FL_CHECKPOINT_DIR", "./checkpoints")
    cfg = configure_colab_env(s_dir, c_dir)
    print("Configured FL-Vision GPU Worker:", cfg)
    srv, _, _ = start_background_worker("0.0.0.0", int(os.environ.get("FL_WORKER_PORT", "8787")))
    print(f"Worker listening on port {os.environ.get('FL_WORKER_PORT', '8787')} with token: {cfg['token']}")
    try:
        while True:
            time.sleep(60)
    except KeyboardInterrupt:
        srv.shutdown()
        sys.exit(0)
