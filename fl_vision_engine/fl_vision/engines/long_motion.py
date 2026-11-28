"""
FL-LongMotion: Continuous Cross-Window Camera & Subject Motion Trajectory Planner.
Plans smooth C1-continuous camera velocities (pan, tilt, zoom, motion_strength, phase offset)
across internal windows so multi-minute continuous videos flow naturally without motion snaps.
"""

from dataclasses import dataclass, asdict
import math
from typing import Dict, List

from fl_vision.engines.cinema_engine import CINEMATIC_CAMERAS
from fl_vision.engines.long_context import WindowContext
from fl_vision.model.fl_conditioning import MotionControlVector


@dataclass
class WindowMotionPlan:
    window_index: int
    camera_preset: str
    motion_vector: MotionControlVector
    phase_start: float
    phase_end: float

    def to_dict(self) -> Dict:
        d = asdict(self)
        d["motion_vector"] = self.motion_vector.as_list()
        return d


class FLLongMotionPlanner:
    """Computes continuous camera trajectories across all internal processing windows."""

    def plan_trajectories(
        self,
        windows: List[WindowContext],
        base_camera_preset: str = "dolly_movement",
    ) -> List[WindowMotionPlan]:
        if not windows:
            return []

        plans: List[WindowMotionPlan] = []
        total_dur = max(1.0, sum(w.duration_sec for w in windows))
        prev_vec = CINEMATIC_CAMERAS.get(base_camera_preset, MotionControlVector())
        elapsed = 0.0

        for idx, win in enumerate(windows):
            target = CINEMATIC_CAMERAS.get(win.camera_preset, prev_vec)
            # Damped smoothing toward target camera preset so velocity transitions gradually across windows
            alpha = 0.55 if idx > 0 else 1.0
            breathe = 0.06 * math.sin(2.0 * math.pi * (elapsed / total_dur))
            blended = MotionControlVector(
                pan_x=round((1.0 - alpha) * prev_vec.pan_x + alpha * target.pan_x + breathe, 4),
                tilt_y=round((1.0 - alpha) * prev_vec.tilt_y + alpha * target.tilt_y, 4),
                zoom=round((1.0 - alpha) * prev_vec.zoom + alpha * target.zoom, 4),
                motion_strength=round((1.0 - alpha) * prev_vec.motion_strength + alpha * target.motion_strength, 4),
            )
            phase_start = round(elapsed / total_dur, 6)
            elapsed += win.duration_sec
            phase_end = round(min(1.0, elapsed / total_dur), 6)

            plans.append(
                WindowMotionPlan(
                    window_index=idx,
                    camera_preset=win.camera_preset,
                    motion_vector=blended,
                    phase_start=phase_start,
                    phase_end=phase_end,
                )
            )
            prev_vec = blended

        return plans
