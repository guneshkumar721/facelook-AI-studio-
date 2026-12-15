package com.example.engine

import com.example.data.local.SceneEntity
import com.example.data.model.CameraMotionPreset
import com.example.data.model.SceneStatus
import com.example.data.model.VoiceLanguage
import com.example.engine.compute.MobileComputeCoordinator
import kotlin.math.ceil
import kotlin.math.max
import kotlin.math.min

/**
 * FL-Scene Intelligence:
 * Bridges user prompts to FlDirectorEngine (AI Director, Casting, Dialogue, Acting, Cinematography)
 * and decomposes up to 180-minute (3-hour) films into temporally anchored SceneEntity records.
 */
class FlSceneIntelligence {

    data class MobileComputeSceneProfile(
        val energyScore: Float,
        val pacingScore: Float,
        val visualDensityScore: Float,
        val usedMobileAiRuntime: Boolean
    )

    fun analyzeSceneProfileWithMobileCompute(prompt: String): MobileComputeSceneProfile {
        val vec = MobileComputeCoordinator.inferSceneFeatureScore(prompt)
        return if (vec != null && vec.size >= 3) {
            MobileComputeSceneProfile(
                energyScore = vec[0].coerceIn(0f, 1f),
                pacingScore = vec[1].coerceIn(0f, 1f),
                visualDensityScore = vec[2].coerceIn(0f, 1f),
                usedMobileAiRuntime = true
            )
        } else {
            val words = prompt.split(Regex("\\s+")).count { it.isNotBlank() }.coerceAtLeast(1)
            MobileComputeSceneProfile(
                energyScore = (words / 30f).coerceIn(0.2f, 0.9f),
                pacingScore = 0.55f,
                visualDensityScore = 0.5f,
                usedMobileAiRuntime = false
            )
        }
    }

    fun buildCharacterBible(
        prompt: String,
        visualStyle: String,
        title: String = "",
        voiceLanguage: VoiceLanguage = VoiceLanguage.ENGLISH
    ): Pair<String, String> {
        val clean = prompt.trim().replace(Regex("\\s+"), " ")
        val screenplay = FlDirectorEngine.directFilm(
            title = title.ifBlank { clean.take(40) },
            prompt = clean.ifBlank { "Untitled Cinematic Story" },
            sceneCount = 5,
            sceneDurations = List(5) { 12 },
            visualStyle = visualStyle,
            voiceLanguage = voiceLanguage
        )
        return screenplay.anchor to screenplay.characterBibleSummary()
    }

    fun resolveRequestedTargetMinutes(
        prompt: String,
        selectedMinutes: Int,
        title: String = ""
    ): Int {
        val safeSelected = selectedMinutes.coerceIn(1, 180)
        // If user already chose >1m explicitly in UI, respect their choice
        if (safeSelected > 1) return safeSelected
        val combined = "$title $prompt".lowercase()
        val hrMatch = Regex("\\b(\\d{1,2})\\s*-?\\s*(?:hr|hrs|hour|hours|ghanta|ghante)\\b").find(combined)
        val minMatch = Regex("\\b(\\d{1,3})\\s*-?\\s*(?:min|minute|minutes|minut|m)\\b").find(combined)
        if (hrMatch != null) {
            val hrs = hrMatch.groupValues[1].toIntOrNull()
            if (hrs != null && hrs in 1..3) {
                val extraMins = minMatch?.groupValues?.get(1)?.toIntOrNull()?.takeIf { it in 1..59 } ?: 0
                return (hrs * 60 + extraMins).coerceIn(1, 180)
            }
        }
        if (minMatch != null) {
            val mins = minMatch.groupValues[1].toIntOrNull()
            if (mins != null && mins in 2..180) {
                return mins
            }
        }
        val secMatch = Regex("\\b(\\d{2,5})\\s*-?\\s*(?:sec|second|seconds|s)\\b").find(combined)
        if (secMatch != null) {
            val secs = secMatch.groupValues[1].toIntOrNull()
            if (secs != null && secs >= 60) {
                return ceil(secs / 60.0).toInt().coerceIn(1, 180)
            }
        }
        return safeSelected
    }

    fun directAndDecomposeStoryboard(
        projectId: String,
        title: String,
        prompt: String,
        targetMinutes: Int,
        sceneDurationSec: Int,
        visualStyle: String,
        voiceLanguage: VoiceLanguage = VoiceLanguage.ENGLISH,
        preferredCamera: CameraMotionPreset? = null
    ): Pair<FlDirectorEngine.DirectorScreenplay, List<SceneEntity>> {
        val cleanPrompt = prompt.trim().replace(Regex("\\s+"), " ")
        require(cleanPrompt.isNotEmpty()) { "Prompt cannot be empty." }
        val safeSceneDur = sceneDurationSec.coerceIn(4, 30)
        val safeMinutes = resolveRequestedTargetMinutes(cleanPrompt, targetMinutes, title)
        val totalSeconds = safeMinutes * 60
        val sceneCount = max(1, ceil(totalSeconds.toDouble() / safeSceneDur.toDouble()).toInt())

        val durations = (0 until sceneCount).map { idx ->
            val remaining = totalSeconds - (idx * safeSceneDur)
            min(safeSceneDur, max(4, remaining))
        }

        val screenplay = FlDirectorEngine.directFilm(
            title = title,
            prompt = cleanPrompt,
            sceneCount = sceneCount,
            sceneDurations = durations,
            visualStyle = visualStyle,
            voiceLanguage = voiceLanguage,
            preferredCamera = preferredCamera
        )

        val scenes = screenplay.scenes.mapIndexed { idx, dir ->
            val castSummary = dir.performances.joinToString(", ") { perf ->
                val actorName = screenplay.cast.firstOrNull { it.id == perf.characterId }?.name ?: perf.characterId
                "$actorName(${perf.emotion.label}/${perf.pose.label})"
            }
            val dialogueLine = dir.fullSubtitleLine()
            val scenePrompt = "Scene ${idx + 1}/$sceneCount (${dir.beatTitle}). " +
                "Location: ${dir.location.label}. Shot: ${dir.shotFraming.label}. " +
                "Cast Acting: $castSummary. ${dir.actionSummary} " +
                "Style: $visualStyle. Anchor: ${screenplay.anchor}."

            SceneEntity(
                id = "${projectId}_sc_${(idx + 1).toString().padStart(3, '0')}",
                projectId = projectId,
                sceneIndex = idx,
                title = "Scene ${idx + 1} • ${dir.beatTitle}",
                visualPrompt = scenePrompt,
                continuityAnchor = screenplay.anchor,
                cameraMotion = dir.cameraMotionId,
                transitionIn = dir.transitionIn,
                durationSec = dir.durationSec,
                subtitleText = dialogueLine.take(220),
                status = SceneStatus.PENDING.id,
                retryCount = 0,
                clipPath = null,
                lastError = null
            )
        }
        return screenplay to scenes
    }

    fun decomposeStoryboard(
        projectId: String,
        prompt: String,
        targetMinutes: Int,
        sceneDurationSec: Int,
        visualStyle: String,
        preferredCamera: CameraMotionPreset? = null
    ): List<SceneEntity> {
        return directAndDecomposeStoryboard(
            projectId = projectId,
            title = "",
            prompt = prompt,
            targetMinutes = targetMinutes,
            sceneDurationSec = sceneDurationSec,
            visualStyle = visualStyle,
            voiceLanguage = VoiceLanguage.ENGLISH,
            preferredCamera = preferredCamera
        ).second
    }
}
