package com.example.data.model

enum class ProjectMode(val id: String, val label: String) {
    TEXT_TO_VIDEO("text2video", "Text-to-Video"),
    IMAGE_TO_VIDEO("image2video", "Image-to-Video"),
    STORY_TO_VIDEO("story2video", "Long Video (Story)"),
    MULTI_SCENE("multiscene", "Multi-Scene Studio");

    companion object {
        fun fromId(id: String): ProjectMode = entries.firstOrNull { it.id == id } ?: TEXT_TO_VIDEO
    }
}

enum class ProjectStatus(val id: String, val label: String) {
    DRAFT("draft", "Draft"),
    STORYBOARDED("storyboarded", "Storyboard Ready"),
    GENERATING("generating", "Generating Scenes"),
    PAUSED("paused", "Paused"),
    READY_TO_RENDER("ready_to_render", "Ready to Render"),
    RENDERING("rendering", "Rendering MP4"),
    COMPLETED("completed", "Completed & Validated"),
    CANCELLED("cancelled", "Cancelled"),
    FAILED("failed", "Attention Needed");

    companion object {
        fun fromId(id: String): ProjectStatus = entries.firstOrNull { it.id == id } ?: DRAFT
    }
}

enum class SceneStatus(val id: String, val label: String) {
    PENDING("pending", "Pending"),
    RUNNING("running", "Synthesizing"),
    COMPLETED("completed", "Ready"),
    FAILED("failed", "Failed");

    companion object {
        fun fromId(id: String): SceneStatus = entries.firstOrNull { it.id == id } ?: PENDING
    }
}

enum class AspectRatioPreset(val label: String, val widthRatio: Int, val heightRatio: Int) {
    LANDSCAPE_16_9("16:9", 16, 9),
    PORTRAIT_9_16("9:16", 9, 16),
    SQUARE_1_1("1:1", 1, 1);

    fun dimensionsFor(baseShortSide: Int): Pair<Int, Int> {
        val alignedBase = (baseShortSide / 16).coerceAtLeast(16) * 16
        return when (this) {
            LANDSCAPE_16_9 -> {
                val w = ((alignedBase * 16f / 9f).toInt() / 16) * 16
                w to alignedBase
            }
            PORTRAIT_9_16 -> {
                val h = ((alignedBase * 16f / 9f).toInt() / 16) * 16
                alignedBase to h
            }
            SQUARE_1_1 -> alignedBase to alignedBase
        }
    }
}

enum class ResolutionPreset(
    val id: String,
    val label: String,
    val shortSidePx: Int,
    val minGpuVramMb: Int,
    val requiresTrainedDit: Boolean
) {
    SD_360("360p", "360p (Fast)", 360, 0, false),
    SD_480("480p", "480p SD", 480, 0, false),
    HD_720("720p", "720p HD", 720, 6144, true),
    FHD_1080("1080p", "1080p Full HD", 1080, 12288, true),
    QHD_1440("1440p", "1440p QHD", 1440, 16384, true),
    UHD_2160("2160p", "2160p 4K UHD", 2160, 24576, true);

    companion object {
        val cinematicEntries: List<ResolutionPreset>
            get() = listOf(SD_480, HD_720, FHD_1080, QHD_1440, UHD_2160)

        fun fromLabel(label: String): ResolutionPreset {
            entries.firstOrNull { it.label == label || it.id == label }?.let { return it }
            return when {
                label.contains("2160") || label.contains("4K") -> UHD_2160
                label.contains("1440") -> QHD_1440
                label.contains("1080") -> FHD_1080
                label.contains("720") -> HD_720
                label.contains("480") -> SD_480
                else -> SD_360
            }
        }
    }
}

data class ResolutionAvailability(
    val preset: ResolutionPreset,
    val isSupported: Boolean,
    val isNativeSynthesis: Boolean,
    val reason: String
)

enum class FpsPreset(val fps: Int, val label: String) {
    FPS_24(24, "24 FPS Cinema"),
    FPS_25(25, "25 FPS PAL"),
    FPS_30(30, "30 FPS Standard"),
    FPS_60(60, "60 FPS Smooth");

    companion object {
        fun fromFps(fps: Int): FpsPreset = entries.firstOrNull { it.fps == fps } ?: FPS_24
    }
}

enum class VisualStylePreset(
    val label: String,
    val requiresPhotorealisticBackend: Boolean = false
) {
    BOLLYWOOD_LIVE_ACTION("Photorealistic Bollywood Live-Action", requiresPhotorealisticBackend = true),
    CINEMATIC_REALISM("Cinematic Realism (2.5D Structural Test)", requiresPhotorealisticBackend = false),
    CYBER_NOIR("Cyber Noir (2.5D Structural Test)", requiresPhotorealisticBackend = false),
    ANIME_CELL("Stylized Anime (2.5D)", requiresPhotorealisticBackend = false),
    DOCUMENTARY("Natural Documentary (2.5D Structural Test)", requiresPhotorealisticBackend = false),
    RETRO_FILM("35mm Retro Film (2.5D Structural Test)", requiresPhotorealisticBackend = false);

    companion object {
        private val PHOTOREAL_PROMPT_MARKERS = listOf(
            "photorealistic",
            "live-action",
            "live action",
            "bollywood",
            "real human",
            "real actor",
            "real actors",
            "not cartoon",
            "no cartoon",
            "lifelike human"
        )

        fun fromLabel(label: String): VisualStylePreset =
            entries.firstOrNull { it.label.equals(label, ignoreCase = true) || it.name.equals(label, ignoreCase = true) }
                ?: BOLLYWOOD_LIVE_ACTION

        fun requiresPhotorealisticBackend(visualStyleLabel: String, prompt: String = ""): Boolean {
            val styleLow = visualStyleLabel.lowercase()
            if (styleLow.contains("photoreal") ||
                styleLow.contains("live-action") ||
                styleLow.contains("live action") ||
                styleLow.contains("bollywood")
            ) {
                return true
            }
            val promptLow = prompt.lowercase()
            return PHOTOREAL_PROMPT_MARKERS.any { promptLow.contains(it) }
        }
    }
}

data class PhotorealisticReadiness(
    val ready: Boolean,
    val activeBackend: String,
    val modelArchitecture: String,
    val weightsAvailable: Boolean,
    val gpuAvailable: Boolean,
    val vramMb: Int,
    val supports1080pNative: Boolean,
    val blockers: List<String>,
    val summary: String
)

enum class ColorGradePreset(val id: String, val label: String) {
    TEAL_ORANGE("teal_orange", "Teal & Orange"),
    ANAMORPHIC_NOIR("anamorphic_noir", "Anamorphic Noir"),
    GOLDEN_HOUR("golden_hour", "Golden Hour"),
    NATURAL("natural", "Natural Film");

    companion object {
        fun fromId(id: String): ColorGradePreset = entries.firstOrNull { it.id == id } ?: TEAL_ORANGE
    }
}

enum class AmbientSoundPreset(val id: String, val label: String) {
    MOUNTAIN_WIND("mountain_wind", "Mountain Wind"),
    CITY_RAIN("city_rain", "Cyber Rain"),
    FOREST_DAWN("forest_dawn", "Forest Breeze"),
    DESERT_BREEZE("desert_breeze", "Desert Breeze"),
    NONE("none", "No Ambient FX");

    companion object {
        fun fromId(id: String): AmbientSoundPreset = entries.firstOrNull { it.id == id } ?: MOUNTAIN_WIND
    }
}

enum class CameraMotionPreset(val id: String, val label: String) {
    WIDE_ANGLE("wide_angle", "Wide-Angle Shot"),
    CLOSE_UP("close_up", "Close-Up Shot"),
    MEDIUM_SHOT("medium_shot", "Medium Shot"),
    AERIAL_SHOT("aerial_shot", "Aerial Shot"),
    TRACKING_SHOT("tracking_shot", "Tracking Shot"),
    DOLLY_MOVEMENT("dolly_movement", "Dolly Movement"),
    PAN_AND_TILT("pan_and_tilt", "Pan & Tilt"),
    SLOW_MOTION("slow_motion", "Slow Motion"),
    CINEMATIC_ZOOM("cinematic_zoom", "Cinematic Zoom"),
    DEPTH_OF_FIELD("depth_of_field", "Depth of Field");

    companion object {
        val DOLLY_IN: CameraMotionPreset get() = DOLLY_MOVEMENT
        val SLOW_PAN_RIGHT: CameraMotionPreset get() = PAN_AND_TILT
        val ORBIT_SUBTLE: CameraMotionPreset get() = TRACKING_SHOT
        val TILT_UP: CameraMotionPreset get() = PAN_AND_TILT
        val STATIC_LOCKED: CameraMotionPreset get() = MEDIUM_SHOT

        fun fromId(id: String): CameraMotionPreset {
            entries.firstOrNull { it.id == id }?.let { return it }
            return when (id) {
                "dolly_in" -> DOLLY_MOVEMENT
                "slow_pan_right", "tilt_up" -> PAN_AND_TILT
                "orbit_subtle" -> TRACKING_SHOT
                "static_locked" -> MEDIUM_SHOT
                else -> DOLLY_MOVEMENT
            }
        }
    }
}

enum class VoiceLanguage(val code: String, val label: String) {
    ENGLISH("en", "English"),
    URDU("ur", "Urdu (اردو)"),
    HINDI("hi", "Hindi (हिन्दी)");

    companion object {
        fun fromCode(code: String): VoiceLanguage = entries.firstOrNull { it.code == code } ?: ENGLISH
    }
}

enum class ComputeAdapterType(val id: String, val label: String) {
    ON_DEVICE_TINY("on_device_tiny", "On-Device FL-Tiny Synth"),
    SELF_HOSTED_WORKER("self_hosted_worker", "Self-Hosted GPU Worker");

    companion object {
        fun fromId(id: String): ComputeAdapterType = entries.firstOrNull { it.id == id } ?: ON_DEVICE_TINY
    }
}

data class HardwareCapabilities(
    val cpuCores: Int,
    val totalRamMb: Long,
    val availableRamMb: Long,
    val freeDiskMb: Long,
    val vulkanSupported: Boolean,
    val hardwareAvcEncoderName: String?,
    val localHeavyModelCapable: Boolean,
    val summary: String
)

data class QualityControlReport(
    val passed: Boolean,
    val codec: String,
    val width: Int,
    val height: Int,
    val fps: Float,
    val durationSec: Float,
    val frameCount: Int,
    val nativeModelResolution: String,
    val isUpscaledOutput: Boolean,
    val duplicateFrameCount: Int,
    val duplicateFrameRatio: Float,
    val flickerScore: Float,
    val temporalSmoothnessPsnr: Float,
    val sceneDiscontinuityCount: Int,
    val audioPresent: Boolean,
    val audioSyncDeltaMs: Float,
    val subjectIdentityScore: Float,
    val findings: List<String>,
    val upscaledResolution: String = "",
    val finalEncodedResolution: String = "",
    val engineKind: String = "procedural_non_neural",
    val nonAffineMotionScore: Float = 0f,
    val meanFrameDelta: Float = 0f
)

data class ExportValidationResult(
    val filePath: String,
    val exists: Boolean,
    val sizeBytes: Long,
    val hasValidMp4Container: Boolean,
    val hasVideoTrack: Boolean,
    val durationMs: Long,
    val message: String,
    val qcReport: QualityControlReport? = null
)
