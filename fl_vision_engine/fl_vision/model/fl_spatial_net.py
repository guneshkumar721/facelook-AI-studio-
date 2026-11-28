"""
FL-SpatialNet: Spatial Detail, Perspective Depth, and Horizon Refinement Network.
Provides:
  1) PyTorch FLSpatialNet module (multi-scale spatial residual refinement) for GPU pipeline
  2) Pure-Python SpatialRefinementFilter for CPU/FL-MicroNet local micro-contrast & depth perspective
"""

from typing import List

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover
    TORCH_AVAILABLE = False


class SpatialRefinementFilter:
    """
    Pure-Python spatial structure & atmospheric depth refinement for generated RGB frames.
    Applies edge-preserving micro-contrast + subtle perspective depth without blowing out highlights.
    """

    @staticmethod
    def refine_frame(
        rgb: List[float],
        width: int,
        height: int,
        detail_strength: float = 0.14,
        depth_haze: float = 0.06,
    ) -> List[float]:
        if width < 3 or height < 3 or len(rgb) != width * height * 3:
            return list(rgb)

        out = list(rgb)
        for y in range(1, height - 1):
            # Mild vertical horizon atmospheric depth weighting
            ny = y / float(max(1, height - 1))
            horizon_factor = max(0.0, 1.0 - abs(ny - 0.45) * 2.2)
            for x in range(1, width - 1):
                c_idx = (y * width + x) * 3
                u_idx = ((y - 1) * width + x) * 3
                d_idx = ((y + 1) * width + x) * 3
                l_idx = (y * width + (x - 1)) * 3
                r_idx = (y * width + (x + 1)) * 3
                for ch in range(3):
                    center = rgb[c_idx + ch]
                    blur = 0.25 * (rgb[u_idx + ch] + rgb[d_idx + ch] + rgb[l_idx + ch] + rgb[r_idx + ch])
                    sharpened = center + detail_strength * (center - blur)
                    # Atmospheric perspective scatter tint near horizon
                    haze_target = 0.56 if ch < 2 else 0.64
                    val = sharpened * (1.0 - depth_haze * horizon_factor) + haze_target * (depth_haze * horizon_factor)
                    out[c_idx + ch] = max(0.0, min(1.0, val))
        return out


if TORCH_AVAILABLE:
    class FLSpatialNet(nn.Module):
        """PyTorch multi-scale spatial refinement residual network over (B, C, T, H, W)."""

        def __init__(self, channels: int = 16):
            super().__init__()
            self.norm = nn.GroupNorm(min(8, channels), channels)
            self.conv_local = nn.Conv3d(channels, channels, kernel_size=(1, 3, 3), padding=(0, 1, 1))
            self.conv_wide = nn.Conv3d(channels, channels, kernel_size=(1, 3, 3), padding=(0, 2, 2), dilation=(1, 2, 2))
            self.fuse = nn.Conv3d(channels * 2, channels, kernel_size=1)
            nn.init.zeros_(self.fuse.weight)
            nn.init.zeros_(self.fuse.bias)

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            h = F.silu(self.norm(x))
            a = F.silu(self.conv_local(h))
            b = F.silu(self.conv_wide(h))
            return x + self.fuse(torch.cat([a, b], dim=1))
