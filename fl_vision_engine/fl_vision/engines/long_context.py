"""
FL-LongContext: Unified Long-Prompt Narrative Parser & Sliding-Window Context Engine.
Breaks ONE long prompt into temporally linked generation windows up to 180 minutes / 3 hours (10,800s),
extracting characters, outfits, environment, actions, camera direction, lighting, style, and audio cues.
"""

from dataclasses import dataclass, asdict
import hashlib
import math
import re
from typing import Dict, List, Optional


@dataclass
class PromptSemantics:
    anchor_id: str
    raw_prompt: str
    visual_style: str
    characters: List[str]
    clothing_and_appearance: List[str]
    environment: str
    actions: List[str]
    camera_cues: List[str]
    lighting: str
    audio_cues: List[str]
    keywords: List[str]

    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class WindowContext:
    window_index: int
    total_windows: int
    start_sec: float
    end_sec: float
    duration_sec: int
    narrative_phase: str
    window_prompt: str
    continuity_anchor: str
    camera_preset: str
    transition_in: str
    subtitle_text: str
    context_signature: str

    def to_dict(self) -> Dict:
        return asdict(self)


class FLLongContext:
    """
    Deterministic FaceLook Long-Context Engine.
    Maintains a sliding narrative context across 1 to 180 minutes (3 hours) of continuous video
    so a single user prompt expands cohesively without repeating identically across windows.
    """

    LIGHTING_TERMS = (
        "sunrise", "sunset", "golden hour", "twilight", "dawn", "dusk", "neon",
        "moonlight", "overcast", "sunlight", "candlelight", "dramatic shadows",
        "bioluminescent", "studio lighting", "warm glow", "misty morning",
    )
    ENVIRONMENT_TERMS = (
        "mountain valley", "mountain", "river", "ocean", "forest", "city", "street",
        "desert", "rooftop", "space", "laboratory", "temple", "harbor", "lake",
        "snow", "canyon", "meadow", "village", "castle", "corridor", "cyber",
    )
    CAMERA_MAP = {
        "aerial": "aerial_shot",
        "drone": "aerial_shot",
        "wide": "wide_angle",
        "close-up": "close_up",
        "closeup": "close_up",
        "portrait": "close_up",
        "tracking": "tracking_shot",
        "follow": "tracking_shot",
        "dolly": "dolly_movement",
        "pan": "pan_and_tilt",
        "tilt": "pan_and_tilt",
        "slow motion": "slow_motion",
        "slow-motion": "slow_motion",
        "zoom": "cinematic_zoom",
        "depth of field": "depth_of_field",
        "bokeh": "depth_of_field",
    }
    AUDIO_TERMS = (
        "river", "wind", "rain", "thunder", "footsteps", "voice", "narrator",
        "birds", "waves", "traffic", "music", "orchestra", "whisper", "echo",
    )
    PHASES = (
        "Atmospheric Establishing Opening",
        "Subject Grounding & World Entry",
        "Kinetic Progression & Motion Build",
        "Mid-Film Visual Evolution",
        "Dynamic Climax & Perspective Shift",
        "Measured Resolution & Lingering Finale",
    )

    def parse_prompt(self, prompt: str, visual_style: str = "Cinematic Realism") -> PromptSemantics:
        clean = " ".join(prompt.strip().split())
        if len(clean) < 3:
            raise ValueError("Prompt must contain at least 3 characters.")

        lower = clean.lower()
        anchor_id = hashlib.sha256(f"{clean}|{visual_style}".encode("utf-8")).hexdigest()[:10]

        # Extract candidate proper-noun / role characters
        char_matches = re.findall(
            r"\b(?:traveler|explorer|woman|man|girl|boy|pilot|scientist|hero|artist|knight|singer|[A-Z][a-z]{2,15})\b",
            clean,
        )
        characters = list(dict.fromkeys(char_matches))[:6] or ["Primary Subject"]

        # Clothing / appearance cues
        clothing_matches = re.findall(
            r"\b(?:wearing|in a|coat|jacket|cloak|dress|armor|helmet|scarf|hat|suit|robes)\b[^,.;]{0,36}",
            clean,
            flags=re.IGNORECASE,
        )
        clothing = [c.strip() for c in clothing_matches[:4]] or ["Consistent attire matching anchor"]

        # Environment extraction
        found_envs = [term for term in self.ENVIRONMENT_TERMS if term in lower]
        environment = ", ".join(found_envs[:4]) if found_envs else clean[:90]

        # Action verbs / phrases
        action_matches = re.findall(
            r"\b(?:walking|running|flying|flowing|drifting|gliding|rising|shining|turning|looking|climbing|sailing|dancing|moving)\b[^,.;]{0,36}",
            clean,
            flags=re.IGNORECASE,
        )
        actions = [a.strip() for a in action_matches[:6]] or ["Continuous natural scene evolution"]

        # Camera cues
        camera_cues: List[str] = []
        for token, preset in self.CAMERA_MAP.items():
            if token in lower and preset not in camera_cues:
                camera_cues.append(preset)
        if not camera_cues:
            camera_cues = ["dolly_movement", "pan_and_tilt", "tracking_shot"]

        # Lighting
        found_lighting = [t for t in self.LIGHTING_TERMS if t in lower]
        lighting = ", ".join(found_lighting[:3]) if found_lighting else "Natural cinematic exposure"

        # Audio cues
        found_audio = [a for a in self.AUDIO_TERMS if a in lower]
        audio_cues = found_audio or ["natural ambience", "cinematic score"]

        # Meaningful keywords
        words = [w.strip(".,!?;:\"'()").lower() for w in clean.split()]
        stop = {"the", "a", "an", "and", "or", "with", "over", "under", "into", "from", "that", "this", "show"}
        keywords = list(dict.fromkeys([w for w in words if len(w) > 3 and w not in stop]))[:12]

        return PromptSemantics(
            anchor_id=anchor_id,
            raw_prompt=clean,
            visual_style=visual_style,
            characters=characters,
            clothing_and_appearance=clothing,
            environment=environment,
            actions=actions,
            camera_cues=camera_cues,
            lighting=lighting,
            audio_cues=audio_cues,
            keywords=keywords,
        )

    def build_window_plan(
        self,
        prompt: str,
        total_duration_sec: int,
        window_sec: int = 8,
        visual_style: str = "Cinematic Realism",
        preferred_camera: Optional[str] = None,
        max_windows_override: Optional[int] = None,
    ) -> List[WindowContext]:
        semantics = self.parse_prompt(prompt, visual_style=visual_style)
        safe_total = max(2, min(10800, int(total_duration_sec)))
        safe_win = max(2, min(30, int(window_sec)))
        count = max(1, math.ceil(safe_total / float(safe_win)))
        if max_windows_override is not None and max_windows_override > 0:
            count = min(count, max_windows_override)

        sentences = [s.strip() for s in re.split(r"[.!?\n]+", semantics.raw_prompt) if s.strip()]
        if not sentences:
            sentences = [semantics.raw_prompt]

        windows: List[WindowContext] = []
        cursor = 0.0
        for idx in range(count):
            remaining = safe_total - cursor
            dur = safe_win if idx < count - 1 else max(2, int(round(remaining))) if count > 1 else safe_total
            dur = min(safe_win, max(2, dur))
            phase = self.PHASES[min(len(self.PHASES) - 1, (idx * len(self.PHASES)) // max(1, count))]
            cam = (
                preferred_camera
                if preferred_camera and idx == 0
                else semantics.camera_cues[idx % len(semantics.camera_cues)]
            )
            sentence = sentences[idx % len(sentences)]
            action = semantics.actions[idx % len(semantics.actions)]
            transition = "dip_to_black" if idx == 0 else ("crossfade" if idx % 2 == 1 else "cut")
            sig = hashlib.sha256(f"{semantics.anchor_id}|{idx}|{phase}".encode("utf-8")).hexdigest()[:12]

            w_prompt = (
                f"{sentence}. Focus: {action}. Environment: {semantics.environment}. "
                f"Lighting: {semantics.lighting}. Style: {visual_style}. "
                f"Phase: {phase}. Anchor: {semantics.anchor_id}."
            )
            windows.append(
                WindowContext(
                    window_index=idx,
                    total_windows=count,
                    start_sec=round(cursor, 2),
                    end_sec=round(cursor + dur, 2),
                    duration_sec=dur,
                    narrative_phase=phase,
                    window_prompt=w_prompt,
                    continuity_anchor=semantics.anchor_id,
                    camera_preset=cam,
                    transition_in=transition,
                    subtitle_text=sentence[:140],
                    context_signature=sig,
                )
            )
            cursor += dur
        return windows

    def context_embedding_vector(self, window_ctx: WindowContext, dim: int = 16) -> List[float]:
        """Deterministic normalized conditioning vector representing sliding narrative position."""
        digest = hashlib.sha256(window_ctx.context_signature.encode("utf-8")).digest()
        vec = []
        progress = window_ctx.window_index / float(max(1, window_ctx.total_windows - 1))
        for i in range(dim):
            byte_val = (digest[i % len(digest)] / 127.5) - 1.0
            if i == 0:
                vec.append(progress * 2.0 - 1.0)
            else:
                vec.append(round(byte_val, 4))
        return vec
