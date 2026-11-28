"""
FL-Conditioning: FaceLook Text, Reference Image, Motion, and Continuity Conditioning.
Ownership: Original FaceLook implementation.
"""

from dataclasses import dataclass
import hashlib
from typing import List, Optional


@dataclass(frozen=True)
class MotionControlVector:
    pan_x: float = 0.0       # -1.0 (left) .. +1.0 (right)
    tilt_y: float = 0.0      # -1.0 (down) .. +1.0 (up)
    zoom: float = 0.0        # -1.0 (out)  .. +1.0 (in)
    motion_strength: float = 0.5  # 0.0 .. 1.0

    def as_list(self) -> List[float]:
        return [
            max(-1.0, min(1.0, self.pan_x)),
            max(-1.0, min(1.0, self.tilt_y)),
            max(-1.0, min(1.0, self.zoom)),
            max(0.0, min(1.0, self.motion_strength)),
        ]


def deterministic_prompt_tokens(prompt: str, max_len: int = 77, vocab_size: int = 32000) -> List[int]:
    """Deterministic subword-hash token ID mapper for independent offline training & inference."""
    words = [w.strip().lower() for w in prompt.split() if w.strip()]
    tokens: List[int] = [1]  # BOS
    for w in words[: max_len - 2]:
        digest = hashlib.sha256(w.encode("utf-8")).digest()
        token_id = 3 + (int.from_bytes(digest[:4], "big") % (vocab_size - 4))
        tokens.append(token_id)
    tokens.append(2)  # EOS
    while len(tokens) < max_len:
        tokens.append(0)  # PAD
    return tokens[:max_len]


def prompt_bow_features(prompt: str, dim: int = 16) -> List[float]:
    """Fixed-length L2-normalized semantic hash embedding for pure-Python micro neural networks."""
    vec = [0.0] * dim
    words = [w.strip(".,!?;:\"'").lower() for w in prompt.split() if w.strip()]
    if not words:
        return vec
    for w in words:
        h = hashlib.sha256(w.encode("utf-8")).digest()
        idx = h[0] % dim
        sign = 1.0 if (h[1] % 2 == 0) else -1.0
        vec[idx] += sign
    norm = sum(v * v for v in vec) ** 0.5
    if norm > 1e-8:
        vec = [v / norm for v in vec]
    return vec


try:
    import torch
    import torch.nn as nn

    class FLConditioner(nn.Module):
        """Encodes text tokens, camera motion vector, and optional reference image into DiT context."""

        def __init__(self, vocab_size: int = 32000, context_dim: int = 512, max_tokens: int = 77):
            super().__init__()
            self.token_emb = nn.Embedding(vocab_size, context_dim)
            self.pos_emb = nn.Parameter(torch.randn(1, max_tokens, context_dim) * 0.02)
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=context_dim,
                nhead=8,
                dim_feedforward=context_dim * 4,
                batch_first=True,
                activation="gelu",
            )
            self.text_encoder = nn.TransformerEncoder(encoder_layer, num_layers=4)
            self.motion_mlp = nn.Sequential(
                nn.Linear(4, context_dim),
                nn.SiLU(),
                nn.Linear(context_dim, context_dim),
            )
            self.image_patch_proj = nn.Sequential(
                nn.Conv2d(3, context_dim, kernel_size=16, stride=16),
            )

        def forward(
            self,
            token_ids: "torch.Tensor",
            motion_vec: "torch.Tensor",
            ref_image: Optional["torch.Tensor"] = None,
        ) -> "torch.Tensor":
            x = self.token_emb(token_ids) + self.pos_emb[:, : token_ids.shape[1], :]
            text_ctx = self.text_encoder(x)
            motion_ctx = self.motion_mlp(motion_vec).unsqueeze(1)
            parts = [motion_ctx, text_ctx]
            if ref_image is not None:
                # ref_image: (B, 3, H, W) in [-1, 1] -> spatial conditioning tokens
                img_feat = self.image_patch_proj(ref_image)
                b, c, h, w = img_feat.shape
                parts.append(img_feat.view(b, c, h * w).permute(0, 2, 1))
            return torch.cat(parts, dim=1)
except ImportError:  # pragma: no cover
    pass
