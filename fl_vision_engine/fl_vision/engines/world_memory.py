"""
FL-World Memory: Persistent Cross-Window Scene, Character, Palette, and Lighting State.
Maintains visual world consistency across feature-length continuous generations (up to 180 minutes / 3 hours).
"""

from dataclasses import dataclass, asdict, field
import json
import os
from typing import Dict, List, Optional, Tuple

from fl_vision.engines.long_context import PromptSemantics


@dataclass
class WorldMemoryState:
    project_id: str
    anchor_id: str
    environment: str
    lighting: str
    visual_style: str
    characters: List[str]
    objects: List[str]
    time_of_day: str
    weather_atmosphere: str
    baseline_palette_rgb: List[float] = field(default_factory=lambda: [0.42, 0.45, 0.50])
    last_window_palette_rgb: List[float] = field(default_factory=lambda: [0.42, 0.45, 0.50])
    windows_recorded: int = 0
    drift_score: float = 0.0

    def to_dict(self) -> Dict:
        return asdict(self)

    def summary(self) -> str:
        return (
            f"World[{self.anchor_id}] env='{self.environment[:40]}', light='{self.lighting}', "
            f"chars={len(self.characters)}, windows={self.windows_recorded}, drift={self.drift_score:.3f}"
        )


class FLWorldMemory:
    """Reads, updates, and persists FL-World Memory state between continuous windows."""

    def __init__(self, state_path: Optional[str] = None):
        self.state_path = state_path

    def initialize(self, project_id: str, semantics: PromptSemantics) -> WorldMemoryState:
        lower = semantics.raw_prompt.lower()
        time_of_day = "dawn" if any(k in lower for k in ("sunrise", "dawn", "morning")) else (
            "night" if any(k in lower for k in ("night", "moon", "neon", "midnight")) else
            "golden_hour" if any(k in lower for k in ("sunset", "dusk", "twilight")) else "daylight"
        )
        weather = "rain" if "rain" in lower else (
            "mist" if any(k in lower for k in ("mist", "fog", "cloud")) else
            "snow" if "snow" in lower else "clear"
        )
        state = WorldMemoryState(
            project_id=project_id,
            anchor_id=semantics.anchor_id,
            environment=semantics.environment,
            lighting=semantics.lighting,
            visual_style=semantics.visual_style,
            characters=list(semantics.characters),
            objects=list(semantics.keywords[:6]),
            time_of_day=time_of_day,
            weather_atmosphere=weather,
        )
        self.save(state)
        return state

    def update_from_rgb_frame(
        self,
        state: WorldMemoryState,
        rgb_flat: List[float],
    ) -> WorldMemoryState:
        if not rgb_flat:
            return state
        n_px = max(1, len(rgb_flat) // 3)
        mr = sum(rgb_flat[0::3]) / n_px
        mg = sum(rgb_flat[1::3]) / n_px
        mb = sum(rgb_flat[2::3]) / n_px
        curr = [round(mr, 4), round(mg, 4), round(mb, 4)]

        if state.windows_recorded == 0:
            state.baseline_palette_rgb = list(curr)
        else:
            # Running exponential memory anchor so global lighting shifts gracefully instead of drifting wildly
            state.baseline_palette_rgb = [
                round(0.85 * b + 0.15 * c, 4) for b, c in zip(state.baseline_palette_rgb, curr)
            ]

        drift = sum(abs(b - c) for b, c in zip(state.baseline_palette_rgb, curr)) / 3.0
        state.last_window_palette_rgb = curr
        state.windows_recorded += 1
        state.drift_score = round(drift, 4)
        self.save(state)
        return state

    def save(self, state: WorldMemoryState) -> None:
        if not self.state_path:
            return
        os.makedirs(os.path.dirname(os.path.abspath(self.state_path)), exist_ok=True)
        with open(self.state_path, "w", encoding="utf-8") as fh:
            json.dump(state.to_dict(), fh, indent=2)

    def load(self) -> Optional[WorldMemoryState]:
        if not self.state_path or not os.path.exists(self.state_path):
            return None
        with open(self.state_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return WorldMemoryState(**data)
