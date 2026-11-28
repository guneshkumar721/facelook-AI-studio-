"""
FL-Vision Evaluation Benchmark & Dynamic INT8 Quantization Helper.
"""

import time
from typing import Dict

from fl_vision.core.hardware import probe_compute_capabilities
from fl_vision.model.fl_dit import FLDiTConfig


def run_architecture_benchmark() -> Dict:
    hw = probe_compute_capabilities(".")
    cfg = FLDiTConfig()
    report = {
        "engine": "FL-Vision Engine 1.0",
        "architecture": "FL-DiT-1.0 + FL-3DVAE",
        "estimated_params_millions": cfg.estimated_params_millions,
        "hardware": hw.to_dict(),
        "torch_forward_ms": None,
        "quantized_int8_tested": False,
    }
    try:
        import torch
        from fl_vision.model.fl_dit import FLDiTModel

        model = FLDiTModel(cfg).eval()
        latents = torch.randn(1, cfg.latent_channels, 2, 16, 16)
        t = torch.tensor([0.5])
        ctx = torch.randn(1, 16, cfg.context_dim)
        start = time.perf_counter()
        with torch.no_grad():
            _ = model(latents, t, ctx)
        report["torch_forward_ms"] = round((time.perf_counter() - start) * 1000.0, 2)

        q_model = torch.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
        _ = q_model(latents, t, ctx)
        report["quantized_int8_tested"] = True
    except ImportError:
        report["note"] = "PyTorch not installed; returned static architecture & hardware telemetry."
    return report
