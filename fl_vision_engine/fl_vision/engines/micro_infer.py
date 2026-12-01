"""
FL-MicroNet 1.0 End-to-End Cinematic Neural Video Inference Pipeline.
Integrates:
  - FL-MicroNet neural synthesis conditioned on prompt + optional reference image + motion vector
  - FL-SpatialNet (spatial contrast & depth perspective refinement)
  - FL-TemporalNet (temporal coherence & flicker reduction without duplicate frames)
  - FL-Continuity Engine (cross-window tail-frame bridging & world palette stabilization)
  - FL-Audio Engine (phase-continuous multi-track WAV synchronized across windows)
  - Mandatory Pre-Export Quality Control Inspector with honest provenance tracking
"""

from dataclasses import dataclass, asdict
import hashlib
import os
import subprocess
import tempfile
from typing import Dict, List, Optional

from fl_vision.engines.audio_engine import FLAudioEngine
from fl_vision.engines.cinema_engine import (
    CINEMATIC_CAMERAS,
    QualityControlReport,
    inspect_video_quality,
    warp_temporal_phase,
)
from fl_vision.engines.continuity_engine import FLContinuityEngine
from fl_vision.engines.render import validate_mp4_container
from fl_vision.model.fl_conditioning import MotionControlVector
from fl_vision.model.fl_micro_net import FLMicroNet, write_ppm_rgb
from fl_vision.model.fl_spatial_net import SpatialRefinementFilter
from fl_vision.model.fl_temporal_net import TemporalConsistencyFilter


@dataclass
class LearnedInferenceResult:
    mode: str
    checkpoint_path: str
    output_mp4_path: str
    frame_count: int
    output_width: int
    output_height: int
    fps: int
    temporal_consistency_psnr: float
    mp4_valid: bool
    ffprobe_codec: str
    file_size_bytes: int
    native_model_resolution: str = "32x32"
    upscaled_resolution: str = ""
    final_encoded_resolution: str = ""
    is_upscaled_output: bool = True
    qc_report: Optional[QualityControlReport] = None
    tail_frame_rgb: Optional[List[float]] = None

    def to_dict(self) -> Dict:
        d = asdict(self)
        d.pop("tail_frame_rgb", None)
        return d


def apply_color_grade_ppm(rgb: List[float], color_grade: str) -> List[float]:
    if not color_grade or color_grade == "natural":
        return rgb
    out = list(rgb)
    for i in range(0, len(out), 3):
        r, g, b = out[i], out[i + 1], out[i + 2]
        if color_grade == "teal_orange":
            lum = 0.3 * r + 0.59 * g + 0.11 * b
            if lum < 0.45:
                r *= 0.88
                g *= 1.02
                b = min(1.0, b * 1.15)
            else:
                r = min(1.0, r * 1.12)
                g = min(1.0, g * 1.02)
                b *= 0.90
        elif color_grade == "anamorphic_noir":
            lum = 0.3 * r + 0.59 * g + 0.11 * b
            r = r * 0.65 + lum * 0.35 * 0.95
            g = g * 0.65 + lum * 0.35 * 0.98
            b = min(1.0, b * 0.70 + lum * 0.35 * 1.08)
        elif color_grade == "golden_hour":
            r = min(1.0, r * 1.14)
            g = min(1.0, g * 1.05)
            b *= 0.86
        out[i], out[i + 1], out[i + 2] = r, g, b
    return out


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_learned_micro_inference(
    checkpoint_path: str,
    prompt: str,
    output_mp4_path: str,
    duration_sec: int = 2,
    fps: int = 24,
    export_width: int = 480,
    export_height: int = 270,
    ref_image_path: Optional[str] = None,
    camera_preset: str = "dolly_movement",
    color_grade: str = "teal_orange",
    include_cinematic_audio: bool = True,
    ambient_kind: str = "mountain_wind",
    music_mood: str = "ambient_cinema",
    motion: Optional[MotionControlVector] = None,
    transition_in: str = "cut",
    prev_tail_rgb: Optional[List[float]] = None,
    world_palette_rgb: Optional[List[float]] = None,
    subtitle_cue: str = "",
    audio_time_offset_sec: float = 0.0,
) -> LearnedInferenceResult:
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Trained checkpoint not found: {checkpoint_path}")

    model = FLMicroNet.load_checkpoint(checkpoint_path)
    if not model.is_trained or model.training_steps <= 0:
        raise RuntimeError("Refusing inference: checkpoint is untrained.")

    active_motion = motion or CINEMATIC_CAMERAS.get(camera_preset, MotionControlVector())
    safe_fps = fps if fps in (8, 12, 24, 25, 30, 60) else 24
    frame_count = max(4, duration_sec * safe_fps)
    w, h = model.cfg.frame_width, model.cfg.frame_height
    os.makedirs(os.path.dirname(os.path.abspath(output_mp4_path)), exist_ok=True)
    ckpt_sha = _sha256_file(checkpoint_path)

    with tempfile.TemporaryDirectory() as tmp:
        ref_ppm: Optional[str] = None
        if ref_image_path:
            if not os.path.exists(ref_image_path):
                raise FileNotFoundError(f"Reference image not found: {ref_image_path}")
            if ref_image_path.lower().endswith(".ppm"):
                ref_ppm = ref_image_path
            else:
                ref_ppm = os.path.join(tmp, "ref_cond.ppm")
                conv = subprocess.run(
                    ["ffmpeg", "-y", "-i", ref_image_path, "-vf", f"scale={w}:{h}", ref_ppm],
                    capture_output=True, text=True, check=False,
                )
                if conv.returncode != 0:
                    raise RuntimeError(f"Failed to preprocess reference image: {conv.stderr[-200:]}")

        raw_frames: List[List[float]] = []
        fade_frames = min(10, max(2, frame_count // 5))
        for f_idx in range(frame_count):
            nt = warp_temporal_phase(f_idx, frame_count, camera_preset)
            rgb = model.render_frame_rgb(
                width=w,
                height=h,
                nt=nt,
                prompt=prompt,
                ref_ppm_path=ref_ppm,
                motion=active_motion,
            )
            # 1) FL-SpatialNet structural & horizon perspective refinement
            spatial = SpatialRefinementFilter.refine_frame(rgb, width=w, height=h)
            # 2) FL-Cinema color grading
            graded = apply_color_grade_ppm(spatial, color_grade)
            if transition_in == "dip_to_black" and f_idx < fade_frames:
                gain = 0.15 + 0.85 * (f_idx / float(fade_frames))
                graded = [v * gain for v in graded]
            elif transition_in == "crossfade" and f_idx < fade_frames:
                gain = 0.50 + 0.50 * (f_idx / float(fade_frames))
                graded = [v * gain for v in graded]
            raw_frames.append(graded)

        # 3) FL-Continuity Engine cross-window boundary bridge & world palette anchoring
        bridged_frames, _ = FLContinuityEngine.bridge_window_frames(
            next_frames_rgb=raw_frames,
            prev_tail_rgb=prev_tail_rgb,
            world_palette_rgb=world_palette_rgb,
            overlap_frames=4,
        )

        # 4) FL-TemporalNet temporal flicker stabilization (strictly non-duplicate frames)
        stabilized_frames = TemporalConsistencyFilter.refine_sequence(bridged_frames, strength=0.18)

        frames_dir = os.path.join(tmp, "frames")
        os.makedirs(frames_dir, exist_ok=True)
        for f_idx, frame_rgb in enumerate(stabilized_frames):
            write_ppm_rgb(os.path.join(frames_dir, f"frame_{f_idx + 1:05d}.ppm"), w, h, frame_rgb)

        audio_wav = None
        if include_cinematic_audio:
            audio_wav = os.path.join(tmp, "cinematic_mix.wav")
            FLAudioEngine.synthesize_continuous_wav(
                output_wav=audio_wav,
                duration_sec=float(duration_sec),
                ambient_kind=ambient_kind,
                music_mood=music_mood,
                subtitle_cue=subtitle_cue,
                time_offset_sec=audio_time_offset_sec,
                transition_sfx=(transition_in != "cut"),
            )

        out_w = (export_width // 2) * 2
        out_h = (export_height // 2) * 2
        cmd = [
            "ffmpeg", "-y", "-framerate", str(safe_fps),
            "-i", os.path.join(frames_dir, "frame_%05d.ppm"),
        ]
        if audio_wav:
            cmd.extend(["-i", audio_wav])
        cmd.extend(["-vf", f"scale={out_w}:{out_h}:flags=bicubic", "-c:v", "libx264", "-pix_fmt", "yuv420p"])
        if audio_wav:
            cmd.extend(["-c:a", "aac", "-b:a", "128k", "-shortest"])
        cmd.extend(["-movflags", "+faststart", output_mp4_path])

        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"MP4 encoding failed: {proc.stderr[-300:]}")

        qc = inspect_video_quality(
            output_mp4_path,
            native_width=w,
            native_height=h,
            ref_image_ppm=ref_ppm,
            hardware_used="cpu",
            checkpoint_sha256=ckpt_sha,
            mode="image2video" if ref_image_path else "text2video",
            engine_kind="neural_micronet_cpu",
        )

    valid = validate_mp4_container(output_mp4_path)
    native_res = f"{w}x{h}"
    final_res = f"{out_w}x{out_h}"
    is_upscaled = (out_w > w) or (out_h > h)
    return LearnedInferenceResult(
        mode="image2video" if ref_image_path else "text2video",
        checkpoint_path=os.path.abspath(checkpoint_path),
        output_mp4_path=os.path.abspath(output_mp4_path),
        frame_count=frame_count,
        output_width=out_w,
        output_height=out_h,
        fps=safe_fps,
        temporal_consistency_psnr=qc.temporal_smoothness_psnr,
        mp4_valid=valid and qc.codec == "h264",
        ffprobe_codec=qc.codec,
        file_size_bytes=os.path.getsize(output_mp4_path),
        native_model_resolution=native_res,
        upscaled_resolution=final_res if is_upscaled else "none",
        final_encoded_resolution=final_res,
        is_upscaled_output=is_upscaled,
        qc_report=qc,
        tail_frame_rgb=stabilized_frames[-1] if stabilized_frames else None,
    )
