"""
FL-Audio Engine: Phase-Continuous Dialogue Cadence, Ambience, SFX & Score Mixer.
Generates seamlessly stitchable audio tracks across multi-window continuous videos
by tracking continuous global time offsets (`time_offset_sec`) so waveforms never click at seams.
"""

from dataclasses import dataclass, asdict
import math
import os
import struct
from typing import Dict, List, Optional
import wave


@dataclass
class AudioMixSummary:
    wav_path: str
    duration_sec: float
    sample_rate: int
    ambient_kind: str
    music_mood: str
    dialogue_cues_count: int
    file_size_bytes: int

    def to_dict(self) -> Dict:
        return asdict(self)


class FLAudioEngine:
    """Unified multi-layer audio engine supporting cross-window phase-continuous synthesis."""

    AMBIENT_FREQ_MAP = {
        "mountain_wind": 146.83,
        "city_rain": 196.00,
        "forest_dawn": 174.61,
        "desert_breeze": 130.81,
        "none": 0.0,
    }

    @staticmethod
    def synthesize_continuous_wav(
        output_wav: str,
        duration_sec: float,
        ambient_kind: str = "mountain_wind",
        music_mood: str = "ambient_cinema",
        subtitle_cue: str = "",
        time_offset_sec: float = 0.0,
        sample_rate: int = 16000,
        voice_wav_path: Optional[str] = None,
        transition_sfx: bool = False,
    ) -> AudioMixSummary:
        os.makedirs(os.path.dirname(os.path.abspath(output_wav)), exist_ok=True)
        num_samples = max(1, int(round(duration_sec * sample_rate)))

        voice_samples: List[float] = []
        if voice_wav_path and os.path.exists(voice_wav_path):
            with wave.open(voice_wav_path, "rb") as wf:
                raw = wf.readframes(wf.getnframes())
                cnt = len(raw) // 2
                voice_samples = [v / 32768.0 for v in struct.unpack(f"<{cnt}h", raw[: cnt * 2])]

        # Derive subtle formant cadence envelope from subtitle cue if external voice WAV isn't supplied
        words = [w for w in subtitle_cue.strip().split() if w]
        cue_active_sec = min(duration_sec * 0.75, max(0.4, len(words) * 0.22)) if words else 0.0

        base_f = 110.0 if "noir" in music_mood.lower() else (
            164.81 if "orchestral" in music_mood.lower() else 146.83
        )
        pcm = bytearray()
        fade_samples = min(int(0.03 * sample_rate), num_samples // 4)

        for i in range(num_samples):
            local_t = i / float(sample_rate)
            global_t = time_offset_sec + local_t

            # 1. Dialogue / Narration cadence layer
            v_sig = voice_samples[i] if i < len(voice_samples) else 0.0
            if not voice_samples and words and 0.15 <= local_t <= (0.15 + cue_active_sec):
                # Subtle harmonic speech cadence shimmer aligned with subtitle window
                syllable_env = max(0.0, math.sin(2.0 * math.pi * 3.2 * local_t)) ** 2
                v_sig = 0.04 * syllable_env * math.sin(2.0 * math.pi * 220.0 * global_t)

            # 2. Environmental Ambience (phase-continuous across windows via global_t)
            amb = 0.0
            if ambient_kind != "none":
                swell = 0.5 + 0.5 * math.sin(2.0 * math.pi * 0.18 * global_t)
                if ambient_kind == "city_rain":
                    texture = math.sin(311.0 * global_t) * math.cos(587.0 * global_t)
                else:
                    texture = math.sin(137.0 * global_t) * math.cos(293.0 * global_t)
                amb = 0.055 * swell * texture

            # 3. Musical Pad (phase-continuous across windows via global_t)
            pad = 0.0
            if music_mood.lower() not in ("none", "no music"):
                chord_mod = 1.0 + 0.12 * math.sin(2.0 * math.pi * 0.05 * global_t)
                pad = 0.06 * chord_mod * (
                    math.sin(2.0 * math.pi * base_f * global_t)
                    + 0.5 * math.sin(2.0 * math.pi * (base_f * 1.5) * global_t)
                    + 0.25 * math.sin(2.0 * math.pi * (base_f * 2.0) * global_t)
                )

            # 4. Subtle opening transition shimmer
            sfx = 0.0
            if transition_sfx and local_t < 0.35:
                env = math.sin(math.pi * (local_t / 0.35))
                sfx = 0.05 * env * math.sin(2.0 * math.pi * (280.0 + 180.0 * local_t) * global_t)

            duck = 0.55 if abs(v_sig) > 0.03 else 1.0
            mixed = v_sig * 0.85 + (amb + pad) * duck + sfx

            # Gentle micro-fade on clip edges only when time_offset_sec == 0 or near clip tail to avoid clicks
            edge_gain = 1.0
            if fade_samples > 0:
                if i < fade_samples:
                    edge_gain = i / float(fade_samples)
                elif i >= num_samples - fade_samples:
                    edge_gain = (num_samples - 1 - i) / float(fade_samples)

            sample_int = max(-32767, min(32767, int(round(math.tanh(mixed * edge_gain) * 32767.0))))
            pcm.extend(struct.pack("<h", sample_int))

        with wave.open(output_wav, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(bytes(pcm))

        return AudioMixSummary(
            wav_path=os.path.abspath(output_wav),
            duration_sec=round(num_samples / float(sample_rate), 3),
            sample_rate=sample_rate,
            ambient_kind=ambient_kind,
            music_mood=music_mood,
            dialogue_cues_count=1 if words else 0,
            file_size_bytes=os.path.getsize(output_wav),
        )
