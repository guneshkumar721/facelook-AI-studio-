"""
FL-Continuity Engine: Cross-Window Subject Identity & Boundary Frame Blending.
Bridges internal generation windows using boundary frame blending and reference RGB
identity anchoring so characters, backgrounds, and lighting stay consistent over long durations.
"""

from dataclasses import dataclass, asdict
import math
from typing import Dict, List, Optional, Tuple


@dataclass
class ContinuityBridgeReport:
    window_index: int
    boundary_blended_frames: int
    identity_similarity: float
    world_palette_rgb: List[float]

    def to_dict(self) -> Dict:
        return asdict(self)


class FLContinuityEngine:
    """Bridges sequential internal generation windows with smooth boundary transitions and identity anchoring."""

    @staticmethod
    def compute_mean_rgb(rgb_flat: List[float]) -> List[float]:
        if not rgb_flat:
            return [0.5, 0.5, 0.5]
        n = max(1, len(rgb_flat) // 3)
        return [
            round(sum(rgb_flat[0::3]) / n, 4),
            round(sum(rgb_flat[1::3]) / n, 4),
            round(sum(rgb_flat[2::3]) / n, 4),
        ]

    @staticmethod
    def compute_identity_similarity(frame_rgb: List[float], anchor_mean_rgb: List[float]) -> float:
        if not frame_rgb or len(anchor_mean_rgb) != 3:
            return 1.0
        curr = FLContinuityEngine.compute_mean_rgb(frame_rgb)
        dist = math.sqrt(sum((a - b) ** 2 for a, b in zip(curr, anchor_mean_rgb)))
        return round(max(0.0, min(1.0, 1.0 - dist)), 4)

    @staticmethod
    def bridge_window_frames(
        next_frames_rgb: List[List[float]],
        prev_tail_rgb: Optional[List[float]],
        world_palette_rgb: Optional[List[float]] = None,
        overlap_frames: int = 4,
    ) -> Tuple[List[List[float]], ContinuityBridgeReport]:
        """
        Smoothly bridges the start of a new generation window with the final frame of the previous window,
        plus applies gentle global palette anchoring to prevent long-horizon color drift.
        """
        if not next_frames_rgb:
            return [], ContinuityBridgeReport(0, 0, 1.0, world_palette_rgb or [0.5, 0.5, 0.5])

        bridged = [list(f) for f in next_frames_rgb]
        blended_count = 0

        if prev_tail_rgb and len(prev_tail_rgb) == len(bridged[0]):
            k = min(overlap_frames, len(bridged))
            for idx in range(k):
                # Cosine-eased blend from previous window tail into new window opening
                alpha = 0.65 * (1.0 - (idx + 1) / float(k + 1))
                bridged[idx] = [
                    max(0.0, min(1.0, (1.0 - alpha) * c + alpha * p))
                    for p, c in zip(prev_tail_rgb, bridged[idx])
                ]
                blended_count += 1

        # Mild world palette stabilization (5%) so 30-min brightness/tint never runs away
        if world_palette_rgb and len(world_palette_rgb) == 3:
            for f_idx, frame in enumerate(bridged):
                curr_mean = FLContinuityEngine.compute_mean_rgb(frame)
                deltas = [0.08 * (w - c) for w, c in zip(world_palette_rgb, curr_mean)]
                adjusted = list(frame)
                for p_idx in range(0, len(adjusted), 3):
                    adjusted[p_idx] = max(0.0, min(1.0, adjusted[p_idx] + deltas[0]))
                    adjusted[p_idx + 1] = max(0.0, min(1.0, adjusted[p_idx + 1] + deltas[1]))
                    adjusted[p_idx + 2] = max(0.0, min(1.0, adjusted[p_idx + 2] + deltas[2]))
                bridged[f_idx] = adjusted

        anchor = world_palette_rgb or FLContinuityEngine.compute_mean_rgb(bridged[-1])
        sim = FLContinuityEngine.compute_identity_similarity(bridged[-1], anchor)
        return bridged, ContinuityBridgeReport(
            window_index=0,
            boundary_blended_frames=blended_count,
            identity_similarity=sim,
            world_palette_rgb=anchor,
        )
