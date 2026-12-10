"""
FL-Vision Core: Hardware & Compute Capability Detection.
Zero-budget probe: detects CUDA GPU, Apple MPS, CPU threads, RAM, and disk space.
"""

from dataclasses import dataclass, asdict
import os
import platform
import shutil
from typing import Dict, Any


@dataclass(frozen=True)
class ComputeCapabilities:
    backend: str               # "cuda" | "mps" | "cpu"
    device_name: str
    gpu_available: bool
    vram_mb: int
    cpu_cores: int
    free_disk_mb: int
    supports_fp16: bool
    supports_int8: bool
    heavy_generation_ready: bool
    recommendation: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def probe_compute_capabilities(storage_dir: str = ".") -> ComputeCapabilities:
    cpu_cores = os.cpu_count() or 1
    abs_storage = os.path.abspath(storage_dir or ".")
    try:
        os.makedirs(abs_storage, exist_ok=True)
        disk_target = abs_storage
    except OSError:
        disk_target = "."
    usage = shutil.disk_usage(disk_target)
    free_disk_mb = int(usage.free // (1024 * 1024))

    try:
        import torch
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            vram_mb = int(props.total_memory // (1024 * 1024))
            heavy_ready = vram_mb >= 6144
            return ComputeCapabilities(
                backend="cuda",
                device_name=props.name,
                gpu_available=True,
                vram_mb=vram_mb,
                cpu_cores=cpu_cores,
                free_disk_mb=free_disk_mb,
                supports_fp16=True,
                supports_int8=True,
                heavy_generation_ready=heavy_ready,
                recommendation=(
                    "Full FL-DiT 1.0 CUDA inference ready."
                    if heavy_ready
                    else "Low VRAM GPU detected (<6GB). Enable INT8 quantization and frame chunking."
                ),
            )
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return ComputeCapabilities(
                backend="mps",
                device_name="Apple Silicon MPS",
                gpu_available=True,
                vram_mb=0,
                cpu_cores=cpu_cores,
                free_disk_mb=free_disk_mb,
                supports_fp16=True,
                supports_int8=False,
                heavy_generation_ready=True,
                recommendation="MPS hardware acceleration enabled for FL-Vision.",
            )
    except ImportError:
        pass

    return ComputeCapabilities(
        backend="cpu",
        device_name=f"{platform.machine()} CPU ({cpu_cores} cores)",
        gpu_available=False,
        vram_mb=0,
        cpu_cores=cpu_cores,
        free_disk_mb=free_disk_mb,
        supports_fp16=False,
        supports_int8=True,
        heavy_generation_ready=False,
        recommendation="No GPU detected. Suitable for storyboard, dataset prep, and tiny structural validation; connect self-hosted GPU worker for neural video synthesis.",
    )
