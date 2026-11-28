"""
FL-Cinema Engine: Cinematic Resolutions, Camera Controls, Audio Mixing,
Temporal Quality Evaluation, and Pre-Export Quality Control Inspector.
Ownership: Original FaceLook Architecture (Apache-2.0).
"""

from dataclasses import dataclass, asdict
import json
import math
import os
import struct
import subprocess
import tempfile
from typing import Dict, List, Optional, Tuple
import wave

from fl_vision.engines.render import validate_mp4_container
from fl_vision.model.fl_conditioning import MotionControlVector
from fl_vision.model.fl_micro_net import read_ppm_rgb


@dataclass(frozen=True)
class ResolutionSpec:
    id: str
    label: str
    width: int
    height: int
    min_gpu_vram_mb: int
    requires_full_dit: bool


CINEMATIC_RESOLUTIONS: Dict[str, ResolutionSpec] = {
    "480p": ResolutionSpec("480p", "480p SD", 854, 480, 0, False),
    "720p": ResolutionSpec("720p", "720p HD", 1280, 720, 6144, True),
    "1080p": ResolutionSpec("1080p", "1080p Full HD", 1920, 1080, 12288, True),
    "1440p": ResolutionSpec("1440p", "1440p QHD", 2560, 1440, 16384, True),
    "2160p": ResolutionSpec("2160p", "2160p 4K UHD", 3840, 2160, 24576, True),
}

SUPPORTED_FPS = (24, 25, 30, 60)

CINEMATIC_CAMERAS: Dict[str, MotionControlVector] = {
    "wide_angle": MotionControlVector(pan_x=0.15, tilt_y=0.0, zoom=-0.25, motion_strength=0.45),
    "close_up": MotionControlVector(pan_x=0.0, tilt_y=0.05, zoom=0.65, motion_strength=0.35),
    "medium_shot": MotionControlVector(pan_x=0.1, tilt_y=0.0, zoom=0.2, motion_strength=0.4),
    "aerial_shot": MotionControlVector(pan_x=0.35, tilt_y=-0.35, zoom=-0.3, motion_strength=0.65),
    "tracking_shot": MotionControlVector(pan_x=0.75, tilt_y=0.0, zoom=0.1, motion_strength=0.8),
    "dolly_movement": MotionControlVector(pan_x=0.0, tilt_y=0.0, zoom=0.55, motion_strength=0.6),
    "pan_and_tilt": MotionControlVector(pan_x=0.6, tilt_y=0.4, zoom=0.0, motion_strength=0.65),
    "slow_motion": MotionControlVector(pan_x=0.2, tilt_y=0.05, zoom=0.15, motion_strength=0.25),
    "cinematic_zoom": MotionControlVector(pan_x=0.0, tilt_y=0.0, zoom=0.85, motion_strength=0.7),
    "depth_of_field": MotionControlVector(pan_x=0.05, tilt_y=0.0, zoom=0.4, motion_strength=0.35),
}


def get_supported_resolutions(has_trained_dit: bool, gpu_available: bool, vram_mb: int) -> List[Dict]:
    """Honest resolution gating: never falsely enables native 1080p/4K without trained DiT + VRAM."""
    results: List[Dict] = []
    for key, spec in CINEMATIC_RESOLUTIONS.items():
        if not spec.requires_full_dit:
            allowed = True
            reason = "Supported on CPU/Mobile (preview/upscaled from MicroNet 32p when using CPU prototype)."
        elif not has_trained_dit or not gpu_available:
            allowed = False
            reason = f"Locked: requires trained FL-DiT 1.0 + GPU ({spec.min_gpu_vram_mb} MB VRAM)."
        elif vram_mb < spec.min_gpu_vram_mb:
            allowed = False
            reason = f"Locked: insufficient VRAM ({vram_mb} MB < {spec.min_gpu_vram_mb} MB required)."
        else:
            allowed = True
            reason = "Native GPU synthesis supported."
        results.append({
            "id": spec.id,
            "label": spec.label,
            "width": spec.width,
            "height": spec.height,
            "supported": allowed,
            "reason": reason,
        })
    return results


def warp_temporal_phase(frame_idx: int, total_frames: int, camera_id: str) -> float:
    """Computes unique non-duplicate temporal phase per frame, applying ease curve for slow-motion."""
    if total_frames <= 1:
        return 0.0
    linear_t = frame_idx / float(total_frames - 1)
    if camera_id == "slow_motion":
        # Smooth cubic ease-in-out slow-motion time curve (every frame stays distinct)
        return 3.0 * (linear_t ** 2) - 2.0 * (linear_t ** 3)
    return linear_t


def mix_cinematic_audio_wav(
    output_wav: str,
    duration_sec: float,
    ambient_kind: str = "mountain_wind",
    music_mood: str = "ambient_cinema",
    voice_wav_path: Optional[str] = None,
    sample_rate: int = 16000,
) -> str:
    """
    Zero-budget pure-Python cinematic audio mixer:
    Combines optional Voice WAV + procedural ambient environment + musical pad with soft limiting.
    """
    os.makedirs(os.path.dirname(os.path.abspath(output_wav)), exist_ok=True)
    num_samples = max(1, int(round(duration_sec * sample_rate)))

    voice_samples: List[float] = []
    if voice_wav_path and os.path.exists(voice_wav_path):
        with wave.open(voice_wav_path, "rb") as wf:
            raw = wf.readframes(wf.getnframes())
            count = len(raw) // 2
            voice_samples = [v / 32768.0 for v in struct.unpack(f"<{count}h", raw[: count * 2])]

    pcm = bytearray()
    for i in range(num_samples):
        t = i / float(sample_rate)
        # 1. Voice layer
        v_sig = voice_samples[i] if i < len(voice_samples) else 0.0

        # 2. Ambient environment layer (deterministic broadband + low-freq wind swell)
        amb = 0.0
        if ambient_kind != "none":
            swell = 0.5 + 0.5 * math.sin(2.0 * math.pi * 0.18 * t)
            pseudo_noise = math.sin(137.0 * t) * math.cos(293.0 * t)
            amb = 0.05 * swell * pseudo_noise

        # 3. Musical pad layer
        pad = 0.0
        if music_mood != "none":
            base_f = 110.0 if "noir" in music_mood.lower() else 146.83
            pad = 0.06 * (math.sin(2.0 * math.pi * base_f * t) + 0.5 * math.sin(2.0 * math.pi * (base_f * 1.5) * t))

        # Duck music/ambient when voice is active
        duck = 0.45 if abs(v_sig) > 0.05 else 1.0
        mixed = v_sig * 0.85 + (amb + pad) * duck
        # Soft tanh limiter
        limited = math.tanh(mixed)
        sample_int = max(-32767, min(32767, int(round(limited * 32767.0))))
        pcm.extend(struct.pack("<h", sample_int))

    with wave.open(output_wav, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(pcm))
    return output_wav


@dataclass
class QualityControlReport:
    video_path: str
    passed: bool
    codec: str
    width: int
    height: int
    fps: float
    duration_sec: float
    frame_count: int
    native_model_resolution: str
    is_upscaled_output: bool
    duplicate_frame_count: int
    duplicate_frame_ratio: float
    flicker_score: float
    temporal_smoothness_psnr: float
    scene_discontinuity_count: int
    audio_present: bool
    audio_sync_delta_ms: float
    subject_identity_score: float
    findings: List[str]
    upscaled_resolution: str = ""
    final_encoded_resolution: str = ""
    hardware_used: str = "cpu"
    checkpoint_sha256: str = ""

    def to_dict(self) -> Dict:
        return asdict(self)


def inspect_video_quality(
    mp4_path: str,
    native_width: int = 32,
    native_height: int = 32,
    ref_image_ppm: Optional[str] = None,
    hardware_used: str = "cpu",
    checkpoint_sha256: str = "",
) -> QualityControlReport:
    """
    Real pre-export Quality Control inspector using ffprobe + ffmpeg frame decoding.
    Evaluates resolution, FPS, duration, duplicate frames, flicker, discontinuities,
    audio sync delta, and reference subject color/luminance continuity.
    """
    findings: List[str] = []
    if not validate_mp4_container(mp4_path):
        return QualityControlReport(
            video_path=mp4_path,
            passed=False,
            codec="invalid",
            width=0,
            height=0,
            fps=0.0,
            duration_sec=0.0,
            frame_count=0,
            native_model_resolution=f"{native_width}x{native_height}",
            is_upscaled_output=False,
            duplicate_frame_count=0,
            duplicate_frame_ratio=0.0,
            flicker_score=0.0,
            temporal_smoothness_psnr=0.0,
            scene_discontinuity_count=0,
            audio_present=False,
            audio_sync_delta_ms=0.0,
            subject_identity_score=0.0,
            findings=["Invalid or missing MP4 container."],
        )

    probe = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "stream=codec_type,codec_name,width,height,r_frame_rate,duration",
            "-show_entries", "format=duration",
            "-of", "json", mp4_path,
        ],
        capture_output=True, text=True, check=False,
    )
    info = json.loads(probe.stdout) if probe.returncode == 0 and probe.stdout.strip() else {}
    streams = info.get("streams", [])
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), {})
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    width = int(v_stream.get("width", 0))
    height = int(v_stream.get("height", 0))
    codec = str(v_stream.get("codec_name", "unknown"))
    r_fps = str(v_stream.get("r_frame_rate", "0/1"))
    num, _, den = r_fps.partition("/")
    fps = round(float(num) / max(1.0, float(den or 1.0)), 2) if num else 0.0
    v_dur = float(v_stream.get("duration") or info.get("format", {}).get("duration") or 0.0)

    is_upscaled = (width > native_width) or (height > native_height)
    if is_upscaled:
        findings.append(
            f"Honest Resolution Notice: Model generated natively at {native_width}x{native_height} and exported at {width}x{height} (upscaled preview, not native HD/4K)."
        )

    audio_present = a_stream is not None
    audio_sync_delta_ms = 0.0
    if a_stream is not None:
        a_dur = float(a_stream.get("duration") or v_dur)
        audio_sync_delta_ms = round(abs(v_dur - a_dur) * 1000.0, 2)
        if audio_sync_delta_ms > 250.0:
            findings.append(f"Audio/Video duration drift detected ({audio_sync_delta_ms} ms).")

    # Extract lightweight 32x32 analysis frames via ffmpeg to measure flicker, duplicates, and temporal continuity
    dup_count = 0
    psnrs: List[float] = []
    lumas: List[float] = []
    discontinuities = 0
    frame_count = 0
    identity_score = 1.0

    with tempfile.TemporaryDirectory() as tmp:
        pattern = os.path.join(tmp, "qc_%05d.ppm")
        subprocess.run(
            ["ffmpeg", "-y", "-i", mp4_path, "-vf", "scale=32:32", pattern],
            capture_output=True, check=False,
        )
        frame_files = sorted(os.path.join(tmp, f) for f in os.listdir(tmp) if f.endswith(".ppm"))
        frame_count = len(frame_files)
        prev_px: Optional[List[float]] = None

        ref_mean = None
        if ref_image_ppm and os.path.exists(ref_image_ppm):
            ref_ppm_to_read = ref_image_ppm
            if not ref_image_ppm.lower().endswith(".ppm"):
                converted_ref = os.path.join(tmp, "qc_ref_32.ppm")
                conv = subprocess.run(
                    ["ffmpeg", "-y", "-i", ref_image_ppm, "-vf", f"scale={native_width}:{native_height}", converted_ref],
                    capture_output=True, check=False,
                )
                if conv.returncode == 0 and os.path.exists(converted_ref):
                    ref_ppm_to_read = converted_ref
                else:
                    ref_ppm_to_read = ""
            if ref_ppm_to_read:
                _, _, rpx = read_ppm_rgb(ref_ppm_to_read)
                ref_mean = (
                    sum(rpx[0::3]) / max(1, len(rpx) // 3),
                    sum(rpx[1::3]) / max(1, len(rpx) // 3),
                    sum(rpx[2::3]) / max(1, len(rpx) // 3),
                )

        id_scores: List[float] = []
        for fpath in frame_files:
            _, _, px = read_ppm_rgb(fpath)
            luma = sum(px) / max(1, len(px))
            lumas.append(luma)
            if ref_mean is not None:
                n_px = max(1, len(px) // 3)
                mr = sum(px[0::3]) / n_px
                mg = sum(px[1::3]) / n_px
                mb = sum(px[2::3]) / n_px
                dist = math.sqrt((mr - ref_mean[0]) ** 2 + (mg - ref_mean[1]) ** 2 + (mb - ref_mean[2]) ** 2)
                id_scores.append(max(0.0, 1.0 - dist))

            if prev_px is not None:
                mse = sum((a - b) ** 2 for a, b in zip(prev_px, px)) / max(1, len(px))
                if mse < 1e-7:
                    dup_count += 1
                psnr = 100.0 if mse < 1e-10 else 10.0 * math.log10(1.0 / mse)
                psnrs.append(psnr)
                if psnr < 16.0:
                    discontinuities += 1
            prev_px = px

        if id_scores:
            identity_score = round(sum(id_scores) / len(id_scores), 3)

    dup_ratio = round(dup_count / max(1, frame_count - 1), 3)
    if dup_ratio > 0.25:
        findings.append(f"High duplicate-frame ratio ({dup_ratio * 100:.1f}%) detected.")

    luma_deltas = [abs(lumas[i] - lumas[i - 1]) for i in range(1, len(lumas))]
    flicker_score = round(sum(luma_deltas) / max(1, len(luma_deltas)), 4)
    if flicker_score > 0.08:
        findings.append(f"Elevated frame flicker detected (luma delta {flicker_score}).")

    avg_psnr = round(sum(psnrs) / max(1, len(psnrs)), 2) if psnrs else 0.0
    if discontinuities > 0:
        findings.append(f"Detected {discontinuities} abrupt frame discontinuities.")

    passed = (
        width > 0
        and height > 0
        and frame_count >= 2
        and dup_ratio <= 0.25
        and flicker_score <= 0.12
        and audio_sync_delta_ms <= 500.0
    )
    if passed and not findings:
        findings.append("All cinematic QC checks passed.")

    final_res_str = f"{width}x{height}" if (width > 0 and height > 0) else "0x0"
    upscaled_res_str = final_res_str if is_upscaled else "none"
    return QualityControlReport(
        video_path=os.path.abspath(mp4_path),
        passed=passed,
        codec=codec,
        width=width,
        height=height,
        fps=fps,
        duration_sec=round(v_dur, 2),
        frame_count=frame_count,
        native_model_resolution=f"{native_width}x{native_height}",
        is_upscaled_output=is_upscaled,
        duplicate_frame_count=dup_count,
        duplicate_frame_ratio=dup_ratio,
        flicker_score=flicker_score,
        temporal_smoothness_psnr=avg_psnr,
        scene_discontinuity_count=discontinuities,
        audio_present=audio_present,
        audio_sync_delta_ms=audio_sync_delta_ms,
        subject_identity_score=identity_score,
        findings=findings,
        upscaled_resolution=upscaled_res_str,
        final_encoded_resolution=final_res_str,
        hardware_used=hardware_used,
        checkpoint_sha256=checkpoint_sha256,
    )
