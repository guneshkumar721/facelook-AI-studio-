"""
FL-Vision Dataset Preparation, Validation, Frame Extraction (PNG/PPM), and Caption Preparation Tools.
"""

from dataclasses import dataclass, asdict
import json
import os
import subprocess
from typing import Dict, List


SUPPORTED_VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm"}


@dataclass
class DatasetValidationReport:
    dataset_dir: str
    total_videos: int
    valid_samples: int
    missing_captions: int
    invalid_files: List[str]
    manifest_path: str

    def to_dict(self) -> Dict:
        return asdict(self)


def prepare_and_validate_dataset(dataset_dir: str, output_manifest: str) -> DatasetValidationReport:
    if not os.path.isdir(dataset_dir):
        raise FileNotFoundError(f"Dataset directory does not exist: {dataset_dir}")

    entries: List[Dict] = []
    invalid_files: List[str] = []
    missing_captions = 0
    total_videos = 0

    for root, _, files in os.walk(dataset_dir):
        for fname in sorted(files):
            ext = os.path.splitext(fname)[1].lower()
            if ext not in SUPPORTED_VIDEO_EXTS:
                continue
            total_videos += 1
            vpath = os.path.join(root, fname)
            if os.path.getsize(vpath) < 1024:
                invalid_files.append(vpath)
                continue
            txt_path = os.path.splitext(vpath)[0] + ".txt"
            caption = ""
            if os.path.exists(txt_path):
                with open(txt_path, "r", encoding="utf-8") as fh:
                    caption = " ".join(fh.read().strip().split())
            if not caption:
                missing_captions += 1
                caption = os.path.splitext(fname)[0].replace("_", " ").replace("-", " ")

            entries.append({
                "video_path": os.path.abspath(vpath),
                "caption": caption,
                "size_bytes": os.path.getsize(vpath),
                "has_explicit_caption": os.path.exists(txt_path),
            })

    os.makedirs(os.path.dirname(os.path.abspath(output_manifest)), exist_ok=True)
    with open(output_manifest, "w", encoding="utf-8") as fh:
        for item in entries:
            fh.write(json.dumps(item) + "\n")

    return DatasetValidationReport(
        dataset_dir=os.path.abspath(dataset_dir),
        total_videos=total_videos,
        valid_samples=len(entries),
        missing_captions=missing_captions,
        invalid_files=invalid_files,
        manifest_path=os.path.abspath(output_manifest),
    )


def extract_frames_ffmpeg(
    video_path: str,
    out_dir: str,
    fps: int = 8,
    width: int = 128,
    height: int = 128,
    fmt: str = "ppm",
) -> List[str]:
    if not os.path.exists(video_path):
        raise FileNotFoundError(video_path)
    os.makedirs(out_dir, exist_ok=True)
    ext = "ppm" if fmt == "ppm" else "png"
    pattern = os.path.join(out_dir, f"frame_%05d.{ext}")
    cmd = [
        "ffmpeg", "-y", "-i", video_path,
        "-vf", f"fps={fps},scale={width}:{height}:force_original_aspect_ratio=decrease,pad={width}:{height}:(ow-iw)/2:(oh-ih)/2",
        pattern,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Frame extraction failed: {proc.stderr[-300:]}")
    return sorted(os.path.join(out_dir, f) for f in os.listdir(out_dir) if f.endswith(f".{ext}"))
