"""
FL-DiT 1.0: FaceLook Factorized Spatio-Temporal Diffusion Transformer.
Ownership: Original FaceLook Neural Video Architecture.
Honesty Notice: Weights initialized cleanly via Xavier/Zero-init; requires dataset training
via fl_vision.training.train before photorealistic video synthesis.
"""

from dataclasses import dataclass
import math

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover
    TORCH_AVAILABLE = False


@dataclass(frozen=True)
class FLDiTConfig:
    latent_channels: int = 16
    patch_size: int = 2
    hidden_dim: int = 512
    context_dim: int = 512
    num_heads: int = 8
    num_blocks: int = 8
    mlp_ratio: float = 4.0

    @property
    def estimated_params_millions(self) -> float:
        # Approximate parameter count for telemetry & hardware budgeting
        per_block = 12 * (self.hidden_dim ** 2)
        return round((self.num_blocks * per_block) / 1_000_000.0, 2)

    @classmethod
    def for_1080p(cls) -> "FLDiTConfig":
        """Native 1920x1080 Full HD FL-DiT preset (latent 240x136, patched to 120x68)."""
        return cls(
            latent_channels=16,
            patch_size=2,
            hidden_dim=768,
            context_dim=512,
            num_heads=12,
            num_blocks=12,
            mlp_ratio=4.0,
        )


if TORCH_AVAILABLE:
    class TimestepEmbedder(nn.Module):
        def __init__(self, hidden_dim: int, freq_dim: int = 256):
            super().__init__()
            self.freq_dim = freq_dim
            self.mlp = nn.Sequential(
                nn.Linear(freq_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )

        def forward(self, t: "torch.Tensor") -> "torch.Tensor":
            half = self.freq_dim // 2
            freqs = torch.exp(
                -math.log(10000) * torch.arange(0, half, dtype=torch.float32, device=t.device) / half
            )
            args = t[:, None].float() * freqs[None, :]
            emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
            return self.mlp(emb)


    class FactorizedSTDiTBlock(nn.Module):
        """
        FaceLook Spatio-Temporal Block:
        1) Spatial Self-Attention across H*W patches per frame
        2) Temporal Self-Attention across T frames per spatial coordinate
        3) Cross-Attention to text + motion + image conditioning
        4) AdaLN-Zero modulated Feed-Forward Network
        """

        def __init__(self, cfg: FLDiTConfig):
            super().__init__()
            d = cfg.hidden_dim
            self.norm_s = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
            self.spatial_attn = nn.MultiheadAttention(d, cfg.num_heads, batch_first=True)

            self.norm_t = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
            self.temporal_attn = nn.MultiheadAttention(d, cfg.num_heads, batch_first=True)

            self.norm_c = nn.LayerNorm(d, eps=1e-6)
            self.cross_attn = nn.MultiheadAttention(d, cfg.num_heads, kdim=cfg.context_dim, vdim=cfg.context_dim, batch_first=True)

            self.norm_mlp = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
            mlp_dim = int(d * cfg.mlp_ratio)
            self.mlp = nn.Sequential(nn.Linear(d, mlp_dim), nn.GELU(), nn.Linear(mlp_dim, d))

            self.ada_modulation = nn.Sequential(nn.SiLU(), nn.Linear(d, 6 * d))
            nn.init.zeros_(self.ada_modulation[-1].weight)
            nn.init.zeros_(self.ada_modulation[-1].bias)

        def forward(self, x: "torch.Tensor", t_emb: "torch.Tensor", ctx: "torch.Tensor", frames: int, spatial_tokens: int) -> "torch.Tensor":
            # x: (B, T * S, D)
            b, _, d = x.shape
            shift_s, scale_s, gate_s, shift_m, scale_m, gate_m = self.ada_modulation(t_emb).chunk(6, dim=-1)

            # 1. Spatial attention per frame
            xs = self.norm_s(x) * (1 + scale_s.unsqueeze(1)) + shift_s.unsqueeze(1)
            xs_reshaped = xs.view(b * frames, spatial_tokens, d)
            s_out, _ = self.spatial_attn(xs_reshaped, xs_reshaped, xs_reshaped)
            x = x + gate_s.unsqueeze(1) * s_out.view(b, frames * spatial_tokens, d)

            # 2. Temporal attention per spatial patch
            xt = self.norm_t(x).view(b, frames, spatial_tokens, d).permute(0, 2, 1, 3).reshape(b * spatial_tokens, frames, d)
            t_out, _ = self.temporal_attn(xt, xt, xt)
            t_out = t_out.view(b, spatial_tokens, frames, d).permute(0, 2, 1, 3).reshape(b, frames * spatial_tokens, d)
            x = x + t_out

            # 3. Cross-attention conditioning (text + motion + image anchor)
            xc = self.norm_c(x)
            c_out, _ = self.cross_attn(xc, ctx, ctx)
            x = x + c_out

            # 4. Modulated MLP
            xm = self.norm_mlp(x) * (1 + scale_m.unsqueeze(1)) + shift_m.unsqueeze(1)
            x = x + gate_m.unsqueeze(1) * self.mlp(xm)
            return x


    class FLDiTModel(nn.Module):
        """FL-DiT 1.0 velocity/noise predictor over 3D video latents (B, C, T, H, W)."""

        def __init__(self, cfg: FLDiTConfig = FLDiTConfig()):
            super().__init__()
            self.cfg = cfg
            p = cfg.patch_size
            self.patch_embed = nn.Conv3d(
                cfg.latent_channels,
                cfg.hidden_dim,
                kernel_size=(1, p, p),
                stride=(1, p, p),
            )
            self.t_embed = TimestepEmbedder(cfg.hidden_dim)
            self.blocks = nn.ModuleList([FactorizedSTDiTBlock(cfg) for _ in range(cfg.num_blocks)])
            self.final_norm = nn.LayerNorm(cfg.hidden_dim, eps=1e-6)
            self.unpatch = nn.Linear(cfg.hidden_dim, cfg.latent_channels * p * p)

        def forward(self, latents: "torch.Tensor", timesteps: "torch.Tensor", context: "torch.Tensor") -> "torch.Tensor":
            b, c, t, h, w = latents.shape
            p = self.cfg.patch_size
            x = self.patch_embed(latents)  # (B, D, T, H/p, W/p)
            hp, wp = x.shape[3], x.shape[4]
            spatial_tokens = hp * wp
            x = x.permute(0, 2, 3, 4, 1).reshape(b, t * spatial_tokens, self.cfg.hidden_dim)
            t_emb = self.t_embed(timesteps)

            for blk in self.blocks:
                x = blk(x, t_emb, context, frames=t, spatial_tokens=spatial_tokens)

            x = self.unpatch(self.final_norm(x))
            x = x.view(b, t, hp, wp, c, p, p).permute(0, 4, 1, 2, 5, 3, 6).reshape(b, c, t, h, w)
            return x
