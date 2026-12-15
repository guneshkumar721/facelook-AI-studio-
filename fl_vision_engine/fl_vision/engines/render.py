"""
FL-Render & FL-Voice: Video Assembly, Subtitle Generation (SRT), Audio Sync, and MP4 Validation.
"""

from dataclasses import dataclass
import os
import struct
import subprocess
from typing import List
import wave

from fl_vision.engines.scene_intelligence import ScenePlan


def format_srt_timestamp(seconds: float) -> str:
    ms_total = int(round(max(0.0, seconds) * 1000))
    hours = ms_total // 3_600_000
    minutes = (ms_total % 3_600_000) // 60_000
    secs = (ms_total % 60_000) // 1000
    millis = ms_total % 1000
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def build_srt_subtitles(scenes: List[ScenePlan]) -> str:
    """Generates an accurate SRT subtitle track synchronized to scene durations."""
    lines: List[str] = []
    cursor = 0.0
    for idx, scene in enumerate(scenes, start=1):
        start_ts = format_srt_timestamp(cursor)
        end_ts = format_srt_timestamp(cursor + scene.duration_sec)
        text = scene.subtitle_text.strip() or scene.title
        lines.append(f"{idx}\n{start_ts} --> {end_ts}\n{text}\n")
        cursor += scene.duration_sec
    return "\n".join(lines)


def validate_mp4_container(mp4_path: str) -> bool:
    """
    Verifies that a file exists, is non-empty, and contains an ISO BMFF 'ftyp' atom
    plus 'moov' or 'mdat' atoms (real MP4 structure check).
    """
    if not os.path.exists(mp4_path) or os.path.getsize(mp4_path) < 24:
        return False
    with open(mp4_path, "rb") as fh:
        header = fh.read(64)
        if b"ftyp" not in header:
            return False
        fh.seek(0)
        data = fh.read(min(os.path.getsize(mp4_path), 1024 * 1024))
        return (b"moov" in data) or (b"mdat" in data)


@dataclass
class VoiceTrackSpec:
    language: str = "en"       # "en" | "ur" | "hi"
    sample_rate: int = 16000
    duration_sec: float = 4.0


def write_pcm_wav_bed(output_wav: str, duration_sec: float, sample_rate: int = 16000) -> str:
    """Writes a clean silent/ambient PCM WAV container ready for voice-over mixing."""
    num_frames = int(max(1, duration_sec * sample_rate))
    with wave.open(output_wav, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack("<h", 0) * num_frames)
    return output_wav


class FLRenderEngine:
    """Concatenates scene clips and optionally muxes audio/SRT via system ffmpeg."""

    def concat_scenes_ffmpeg(self, clip_paths: List[str], output_mp4: str, srt_path: str = "") -> str:
        if not clip_paths:
            raise ValueError("No scene clips supplied for rendering.")
        concat_list = output_mp4 + ".concat.txt"
        with open(concat_list, "w", encoding="utf-8") as fh:
            for p in clip_paths:
                escaped = os.path.abspath(p).replace("'", "'\\''")
                fh.write(f"file '{escaped}'\n")
        cmd = ["ffmpeg", "-y", "-fflags", "+genpts", "-f", "concat", "-safe", "0", "-i", concat_list]
        if srt_path and os.path.exists(srt_path):
            cmd.extend(["-i", srt_path, "-c:s", "mov_text"])
        cmd.extend(["-c:v", "copy", "-c:a", "copy", "-max_muxing_queue_size", "4096", "-movflags", "+faststart", output_mp4])
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"FFmpeg concat failed: {proc.stderr[-300:]}")
        if not validate_mp4_container(output_mp4):
            raise RuntimeError("Rendered file failed MP4 container validation.")
        return output_mp4
