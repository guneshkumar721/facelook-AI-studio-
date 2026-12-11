"""
FL-Scene Intelligence: Story Understanding, Automatic Storyboard, Scene Decomposition,
Character Continuity, Transitions, and Duration Planning (1 to 180 minutes / 3 hours = up to 900 scenes).
"""

from dataclasses import dataclass, asdict
import hashlib
import math
import re
from typing import Dict, List


SUPPORTED_DURATIONS_MIN = (1, 5, 10, 15, 20, 30, 45, 60, 90, 120, 150, 180)


@dataclass
class ScenePlan:
    scene_index: int
    scene_id: str
    title: str
    visual_prompt: str
    continuity_anchor: str
    camera_motion: str         # "slow_pan_right" | "dolly_in" | "orbit_subtle" | "static_locked" | "tilt_up"
    transition_in: str         # "cut" | "crossfade" | "dip_to_black"
    duration_sec: int
    subtitle_text: str
    status: str = "pending"    # "pending" | "queued" | "running" | "completed" | "failed"
    retry_count: int = 0
    clip_path: str = ""

    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class StoryboardPlan:
    project_id: str
    title: str
    source_prompt: str
    mode: str                  # "text2video" | "image2video" | "story2video" | "multiscene"
    target_minutes: int
    scene_duration_sec: int
    visual_style: str
    character_bible: str
    scenes: List[ScenePlan]

    def to_dict(self) -> Dict:
        d = asdict(self)
        d["scene_count"] = len(self.scenes)
        return d


class FLSceneIntelligence:
    """
    Deterministic, zero-cost, offline-capable FaceLook story decomposition engine.
    Splits any user narrative into temporally ordered 12s-30s scenes with persistent
    character/palette continuity tokens across up to 180 minutes (3-hour feature films).
    """

    CAMERA_CYCLE = [
        "dolly_in",
        "slow_pan_right",
        "orbit_subtle",
        "tilt_up",
        "static_locked",
    ]
    TRANSITION_CYCLE = ["dip_to_black", "crossfade", "cut", "crossfade"]
    ARC_BEATS = [
        "Establishing atmospheric opening",
        "Subject introduction and environment grounding",
        "Rising kinetic detail and closer framing",
        "Mid-sequence visual turning point",
        "Climax wide cinematic reveal",
        "Reflective resolution and lingering motion",
    ]

    def plan_storyboard(
        self,
        project_id: str,
        title: str,
        prompt: str,
        mode: str = "story2video",
        target_minutes: int = 1,
        scene_duration_sec: int = 12,
        visual_style: str = "Cinematic Realism",
    ) -> StoryboardPlan:
        clean_prompt = " ".join(prompt.strip().split())
        if not clean_prompt:
            raise ValueError("Prompt must not be empty.")
        if scene_duration_sec < 4 or scene_duration_sec > 30:
            raise ValueError("scene_duration_sec must be between 4 and 30 seconds.")

        safe_minutes = max(1, min(180, int(target_minutes)))
        total_seconds = safe_minutes * 60
        scene_count = max(1, math.ceil(total_seconds / scene_duration_sec))

        # Build deterministic continuity anchor from prompt keywords so characters & palette stay consistent
        seed_hex = hashlib.sha256(f"{clean_prompt}|{visual_style}".encode("utf-8")).hexdigest()[:8]
        sentences = [s.strip() for s in re.split(r"[.!?\n]+", clean_prompt) if s.strip()]
        if not sentences:
            sentences = [clean_prompt]

        south_asian = any(
            k in f"{title} {clean_prompt}".lower()
            for k in ("tum", "meri", "duniya", "ishq", "pyar", "mohabbat", "dil", "zindagi", "kahani", "lahore", "karachi", "mumbai")
        )
        cast_roster = (
            "Hero: Aarav (25, navy sherwani coat, dark swept hair, warm baritone); "
            "Heroine: Zoya (23, crimson-gold anarkali & flowing dupatta, expressive amber eyes); "
            "Supporting: Kabir (30, slate trench scarf, trusted confidant)"
            if south_asian
            else "Hero: Liam (25, dark jacket); Heroine: Maya (23, crimson coat); Supporting: Devon (30, trench)"
        )
        character_bible = (
            f"[ANCHOR:{seed_hex}] Style={visual_style}; "
            f"Cast=[{cast_roster}]; "
            f"Story={sentences[0][:120]}; Lighting=CohesiveGlobalExposure"
        )

        shot_cycle = ("wide_establishing", "two_shot_medium", "close_up_hero", "close_up_heroine", "over_the_shoulder", "tracking_walk")
        scenes: List[ScenePlan] = []
        for idx in range(scene_count):
            beat = self.ARC_BEATS[min(len(self.ARC_BEATS) - 1, (idx * len(self.ARC_BEATS)) // max(1, scene_count))]
            base_sentence = sentences[idx % len(sentences)]
            camera = self.CAMERA_CYCLE[idx % len(self.CAMERA_CYCLE)]
            shot = shot_cycle[idx % len(shot_cycle)]
            transition = "dip_to_black" if idx == 0 else self.TRANSITION_CYCLE[idx % len(self.TRANSITION_CYCLE)]

            # Last scene trims remainder if total_seconds not evenly divisible
            remaining = total_seconds - (idx * scene_duration_sec)
            dur = min(scene_duration_sec, max(4, remaining))

            visual_prompt = (
                f"Scene {idx + 1}/{scene_count} ({beat}, {shot}). {base_sentence}. "
                f"Cast: {cast_roster}. "
                f"Visual Style: {visual_style}. Camera: {camera}. "
                f"Continuity Anchor: {seed_hex}."
            )
            scenes.append(
                ScenePlan(
                    scene_index=idx,
                    scene_id=f"{project_id}_sc_{idx + 1:03d}",
                    title=f"Scene {idx + 1}: {beat.split(' ')[0]}",
                    visual_prompt=visual_prompt,
                    continuity_anchor=seed_hex,
                    camera_motion=camera,
                    transition_in=transition,
                    duration_sec=dur,
                    subtitle_text=base_sentence[:140],
                )
            )

        return StoryboardPlan(
            project_id=project_id,
            title=title or "Untitled FaceLook Film",
            source_prompt=clean_prompt,
            mode=mode,
            target_minutes=target_minutes,
            scene_duration_sec=scene_duration_sec,
            visual_style=visual_style,
            character_bible=character_bible,
            scenes=scenes,
        )
