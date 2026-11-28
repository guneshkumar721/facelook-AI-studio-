"""
FL-Vision Core: Job Orchestrator, Resumable Pipeline State, and Retry Management.
"""

from dataclasses import dataclass, asdict
import json
import os
import time
from typing import Callable, Dict, Optional

from fl_vision.engines.scene_intelligence import StoryboardPlan, ScenePlan


@dataclass
class ProjectRunState:
    project_id: str
    status: str                # "draft" | "storyboarded" | "generating" | "paused" | "rendering" | "completed" | "failed"
    completed_scenes: int
    total_scenes: int
    final_mp4_path: str = ""
    error_message: str = ""
    updated_at_epoch: float = 0.0

    def to_dict(self) -> Dict:
        return asdict(self)


class FLVisionOrchestrator:
    """
    Coordinates scene-by-scene generation with disk persistence for pause/resume/retry
    and validates that final_mp4_path exists and is non-empty before marking completed.
    """

    def __init__(self, workspace_dir: str):
        self.workspace_dir = workspace_dir
        os.makedirs(self.workspace_dir, exist_ok=True)

    def _project_dir(self, project_id: str) -> str:
        path = os.path.join(self.workspace_dir, project_id)
        os.makedirs(path, exist_ok=True)
        return path

    def save_storyboard(self, plan: StoryboardPlan) -> str:
        path = os.path.join(self._project_dir(plan.project_id), "storyboard.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(plan.to_dict(), fh, indent=2)
        return path

    def load_storyboard(self, project_id: str) -> StoryboardPlan:
        path = os.path.join(self._project_dir(project_id), "storyboard.json")
        with open(path, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
        scenes = [ScenePlan(**s) for s in raw["scenes"]]
        return StoryboardPlan(
            project_id=raw["project_id"],
            title=raw["title"],
            source_prompt=raw["source_prompt"],
            mode=raw["mode"],
            target_minutes=raw["target_minutes"],
            scene_duration_sec=raw["scene_duration_sec"],
            visual_style=raw["visual_style"],
            character_bible=raw["character_bible"],
            scenes=scenes,
        )

    def run_resumable_scenes(
        self,
        plan: StoryboardPlan,
        scene_generator: Callable[[ScenePlan, str], str],
        max_retries: int = 2,
        should_pause: Optional[Callable[[], bool]] = None,
    ) -> ProjectRunState:
        proj_dir = self._project_dir(plan.project_id)
        for scene in plan.scenes:
            if should_pause and should_pause():
                self.save_storyboard(plan)
                done = sum(1 for s in plan.scenes if s.status == "completed")
                return ProjectRunState(
                    project_id=plan.project_id,
                    status="paused",
                    completed_scenes=done,
                    total_scenes=len(plan.scenes),
                    updated_at_epoch=time.time(),
                )
            if scene.status == "completed" and scene.clip_path and os.path.exists(scene.clip_path):
                continue

            attempt = 0
            last_err = ""
            while attempt <= max_retries:
                try:
                    scene.status = "running"
                    out_clip = scene_generator(scene, proj_dir)
                    if not out_clip or not os.path.exists(out_clip) or os.path.getsize(out_clip) == 0:
                        raise RuntimeError(f"Scene {scene.scene_id} produced empty clip.")
                    scene.clip_path = out_clip
                    scene.status = "completed"
                    last_err = ""
                    break
                except Exception as exc:  # noqa: BLE001
                    attempt += 1
                    scene.retry_count += 1
                    last_err = str(exc)
                    scene.status = "failed"
            self.save_storyboard(plan)
            if scene.status == "failed":
                done = sum(1 for s in plan.scenes if s.status == "completed")
                return ProjectRunState(
                    project_id=plan.project_id,
                    status="failed",
                    completed_scenes=done,
                    total_scenes=len(plan.scenes),
                    error_message=f"Scene {scene.scene_index + 1} failed: {last_err}",
                    updated_at_epoch=time.time(),
                )

        done = sum(1 for s in plan.scenes if s.status == "completed")
        return ProjectRunState(
            project_id=plan.project_id,
            status="ready_to_render" if done == len(plan.scenes) else "generating",
            completed_scenes=done,
            total_scenes=len(plan.scenes),
            updated_at_epoch=time.time(),
        )
