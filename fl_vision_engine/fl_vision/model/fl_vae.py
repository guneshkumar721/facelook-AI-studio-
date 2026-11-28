"""
FL-3DVAE: FaceLook Causal 3D Video Latent Autoencoder.
Ownership: Original FaceLook Architecture (Apache-2.0).
Note: Model weights are randomly initialized until trained with fl_vision.training.train.
"""

from dataclasses import dataclass
from typing import Tuple

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover - allows pure-Python orchestration on CPU/minimal hosts
    TORCH_AVAILABLE = False
    torch = None
    nn = object


@dataclass(frozen=True)
class FLVaeConfig:
    in_channels: int = 3
    latent_channels: int = 16
    base_channels: int = 64
    temporal_downsample: int = 4
    spatial_downsample: int = 8
    kl_weight: float = 1e-6


if TORCH_AVAILABLE:
    class CausalConv3d(nn.Module):
        """Causal 3D convolution padding past frames only to preserve temporal causality."""

        def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, stride: Tuple[int, int, int] = (1, 1, 1)):
            super().__init__()
            self.pad_t = kernel_size - 1
            self.pad_hw = kernel_size // 2
            self.conv = nn.Conv3d(
                in_ch,
                out_ch,
                kernel_size=kernel_size,
                stride=stride,
                padding=(0, self.pad_hw, self.pad_hw),
            )

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            x = F.pad(x, (0, 0, 0, 0, self.pad_t, 0), mode="replicate")
            return self.conv(x)


    class ResBlock3D(nn.Module):
        def __init__(self, channels: int):
            super().__init__()
            groups = min(32, channels)
            self.norm1 = nn.GroupNorm(groups, channels)
            self.conv1 = CausalConv3d(channels, channels, 3)
            self.norm2 = nn.GroupNorm(groups, channels)
            self.conv2 = CausalConv3d(channels, channels, 3)

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            h = self.conv1(F.silu(self.norm1(x)))
            h = self.conv2(F.silu(self.norm2(h)))
            return x + h


    class FLVideoVAE(nn.Module):
        """Compresses video clips (B, 3, T, H, W) into compact spatio-temporal latents."""

        def __init__(self, cfg: FLVaeConfig = FLVaeConfig()):
            super().__init__()
            self.cfg = cfg
            c = cfg.base_channels
            self.encoder = nn.Sequential(
                CausalConv3d(cfg.in_channels, c, 3),
                ResBlock3D(c),
                CausalConv3d(c, c * 2, 3, stride=(2, 2, 2)),
                ResBlock3D(c * 2),
                CausalConv3d(c * 2, c * 4, 3, stride=(2, 2, 2)),
                ResBlock3D(c * 4),
                CausalConv3d(c * 4, c * 4, 3, stride=(1, 2, 2)),
                nn.GroupNorm(32, c * 4),
                nn.SiLU(),
                CausalConv3d(c * 4, cfg.latent_channels * 2, 3),
            )
            self.decoder = nn.Sequential(
                CausalConv3d(cfg.latent_channels, c * 4, 3),
                ResBlock3D(c * 4),
                nn.Upsample(scale_factor=(1, 2, 2), mode="nearest"),
                CausalConv3d(c * 4, c * 4, 3),
                ResBlock3D(c * 4),
                nn.Upsample(scale_factor=(2, 2, 2), mode="nearest"),
                CausalConv3d(c * 4, c * 2, 3),
                ResBlock3D(c * 2),
                nn.Upsample(scale_factor=(2, 2, 2), mode="nearest"),
                CausalConv3d(c * 2, c, 3),
                nn.GroupNorm(min(32, c), c),
                nn.SiLU(),
                CausalConv3d(c, cfg.in_channels, 3),
            )

        def encode(self, video: "torch.Tensor") -> Tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]:
            stats = self.encoder(video)
            mean, logvar = torch.chunk(stats, 2, dim=1)
            logvar = torch.clamp(logvar, -30.0, 20.0)
            std = torch.exp(0.5 * logvar)
            z = mean + std * torch.randn_like(std)
            return z, mean, logvar

        def decode(self, latents: "torch.Tensor") -> "torch.Tensor":
            return torch.tanh(self.decoder(latents))

        def decode_tiled(self, latents: "torch.Tensor", tile_latent_h: int = 68, tile_latent_w: int = 80, overlap_latent: int = 8) -> "torch.Tensor":
            """Decodes high-resolution (e.g. 1080p = 136x240 latent) clips using feathered spatial tiles."""
            _, _, _, lh, lw = latents.shape
            if lh <= tile_latent_h and lw <= tile_latent_w:
                return self.decode(latents)

            scale_h = self.cfg.spatial_downsample
            scale_w = self.cfg.spatial_downsample
            sample_t = max(1, latents.shape[2] * self.cfg.temporal_downsample)
            out_canvas = torch.zeros(
                (latents.shape[0], self.cfg.in_channels, sample_t, lh * scale_h, lw * scale_w),
                dtype=latents.dtype,
                device=latents.device,
            )
            weight_canvas = torch.zeros_like(out_canvas)
            step_h = max(1, tile_latent_h - overlap_latent)
            step_w = max(1, tile_latent_w - overlap_latent)

            y = 0
            while y < lh:
                y2 = min(lh, y + tile_latent_h)
                x = 0
                while x < lw:
                    x2 = min(lw, x + tile_latent_w)
                    decoded_tile = self.decode(latents[:, :, :, y:y2, x:x2])
                    t_out = decoded_tile.shape[2]
                    py1, py2 = y * scale_h, y2 * scale_h
                    px1, px2 = x * scale_w, x2 * scale_w
                    out_canvas[:, :, :t_out, py1:py2, px1:px2] += decoded_tile
                    weight_canvas[:, :, :t_out, py1:py2, px1:px2] += 1.0
                    if x2 >= lw:
                        break
                    x += step_w
                if y2 >= lh:
                    break
                y += step_h

            return out_canvas / torch.clamp(weight_canvas, min=1.0)

        def forward(self, video: "torch.Tensor") -> Tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]:
            z, mean, logvar = self.encode(video)
            recon = self.decode(z)
            return recon, mean, logvar
