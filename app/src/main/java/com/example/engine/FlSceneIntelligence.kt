package com.example.engine

import com.example.data.local.SceneEntity
import com.example.data.model.CameraMotionPreset
import com.example.data.model.SceneStatus
import java.security.MessageDigest
import kotlin.math.ceil
import kotlin.math.max
import kotlin.math.min

/**
 * FL-Scene Intelligence: Story Understanding, Automatic Storyboard,
 * Character/Style Continuity Anchors, Camera Planning, and 1..30 min Decomposition.
 */
class FlSceneIntelligence {

    private val arcBeats = listOf(
        "Opening Atmosphere & Establishing Shot",
        "Subject Introduction & World Grounding",
        "Kinetic Motion & Tactile Close-Up",
        "Mid-Narrative Visual Pivot",
        "Wide Cinematic Reveal & Climax",
        "Reflective Outro & Lingering Frame"
    )

    private val cameraCycle = listOf(
        CameraMotionPreset.WIDE_ANGLE,
        CameraMotionPreset.DOLLY_MOVEMENT,
        CameraMotionPreset.TRACKING_SHOT,
        CameraMotionPreset.CLOSE_UP,
        CameraMotionPreset.AERIAL_SHOT,
        CameraMotionPreset.PAN_AND_TILT,
        CameraMotionPreset.MEDIUM_SHOT,
        CameraMotionPreset.CINEMATIC_ZOOM,
        CameraMotionPreset.SLOW_MOTION,
        CameraMotionPreset.DEPTH_OF_FIELD
    )

    private val transitions = listOf("dip_to_black", "crossfade", "cut", "crossfade")

    fun buildCharacterBible(prompt: String, visualStyle: String): Pair<String, String> {
        val clean = prompt.trim().replace(Regex("\\s+"), " ")
        val seedHex = sha256Hex("$clean|$visualStyle").take(8)
        val firstClause = clean.split(Regex("[.!?\\n]+")).firstOrNull { it.isNotBlank() }?.take(120) ?: clean.take(120)
        val bible = "[ANCHOR:$seedHex] Style=$visualStyle; CoreSubject=$firstClause; Continuity=GlobalLightingAndColorLock"
        return seedHex to bible
    }

    fun decomposeStoryboard(
        projectId: String,
        prompt: String,
        targetMinutes: Int,
        sceneDurationSec: Int,
        visualStyle: String,
        preferredCamera: CameraMotionPreset? = null
    ): List<SceneEntity> {
        val cleanPrompt = prompt.trim().replace(Regex("\\s+"), " ")
        require(cleanPrompt.isNotEmpty()) { "Prompt cannot be empty." }
        val safeSceneDur = sceneDurationSec.coerceIn(4, 20)
        val safeMinutes = targetMinutes.coerceIn(1, 30)
        val totalSeconds = safeMinutes * 60
        val sceneCount = max(1, ceil(totalSeconds.toDouble() / safeSceneDur.toDouble()).toInt())

        val (seedHex, _) = buildCharacterBible(cleanPrompt, visualStyle)
        val sentences = cleanPrompt
            .split(Regex("[.!?\\n]+"))
            .map { it.trim() }
            .filter { it.isNotEmpty() }
            .ifEmpty { listOf(cleanPrompt) }

        return (0 until sceneCount).map { idx ->
            val beatIdx = min(arcBeats.lastIndex, (idx * arcBeats.size) / max(1, sceneCount))
            val beat = arcBeats[beatIdx]
            val baseSentence = sentences[idx % sentences.size]
            val camera = preferredCamera ?: cameraCycle[idx % cameraCycle.size]
            val transition = if (idx == 0) "dip_to_black" else transitions[idx % transitions.size]
            val remaining = totalSeconds - (idx * safeSceneDur)
            val dur = min(safeSceneDur, max(4, remaining))

            val scenePrompt = "Scene ${idx + 1}/$sceneCount ($beat). $baseSentence. " +
                "Style: $visualStyle. Camera: ${camera.label}. Anchor: $seedHex."

            SceneEntity(
                id = "${projectId}_sc_${(idx + 1).toString().padStart(3, '0')}",
                projectId = projectId,
                sceneIndex = idx,
                title = "Scene ${idx + 1} • ${beat.substringBefore(" &")}",
                visualPrompt = scenePrompt,
                continuityAnchor = seedHex,
                cameraMotion = camera.id,
                transitionIn = transition,
                durationSec = dur,
                subtitleText = baseSentence.take(140),
                status = SceneStatus.PENDING.id,
                retryCount = 0,
                clipPath = null,
                lastError = null
            )
        }
    }

    private fun sha256Hex(input: String): String {
        val bytes = MessageDigest.getInstance("SHA-256").digest(input.toByteArray(Charsets.UTF_8))
        return bytes.joinToString("") { "%02x".format(it) }
    }
}
