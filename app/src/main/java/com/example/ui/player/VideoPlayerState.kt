package com.example.ui.player

import android.content.Context
import android.content.Intent
import android.net.Uri
import androidx.core.content.FileProvider
import com.example.engine.VideoMediaInspector
import java.io.File

data class PlaybackSpeedOption(
    val speed: Float,
    val label: String,
    val tagSuffix: String
)

val SUPPORTED_PLAYBACK_SPEEDS = listOf(
    PlaybackSpeedOption(0.5f, "0.5x", "0.5x"),
    PlaybackSpeedOption(1.0f, "1x", "1x"),
    PlaybackSpeedOption(1.5f, "1.5x", "1.5x"),
    PlaybackSpeedOption(2.0f, "2x", "2x")
)

data class VideoPlayerUiState(
    val isReady: Boolean = false,
    val isPlaying: Boolean = false,
    val isBuffering: Boolean = false,
    val isEnded: Boolean = false,
    val currentPositionMs: Long = 0L,
    val durationMs: Long = 0L,
    val volume: Float = 1.0f,
    val isMuted: Boolean = false,
    val playbackSpeed: Float = 1.0f,
    val isFullscreen: Boolean = false,
    val controlsVisible: Boolean = true,
    val videoWidth: Int = 0,
    val videoHeight: Int = 0,
    val errorMessage: String? = null
) {
    val effectiveVolume: Float
        get() = if (isMuted) 0f else volume.coerceIn(0f, 1f)

    val progressFraction: Float
        get() = if (durationMs > 0L) {
            (currentPositionMs.toFloat() / durationMs.toFloat()).coerceIn(0f, 1f)
        } else 0f
}

/**
 * Pure state-machine controller for VideoPlayerScreen actions.
 * Keeps seek bounds, mute/volume memory, speed validation, and error handling deterministic
 * and testable alongside the live Media3 ExoPlayer instance.
 */
class VideoPlayerController(
    initialState: VideoPlayerUiState = VideoPlayerUiState()
) {
    var state: VideoPlayerUiState = initialState
        private set

    fun onMediaValidated(metadata: VideoMediaInspector.VideoFileMetadata) {
        if (!metadata.isPlayable) {
            state = state.copy(
                isReady = false,
                isPlaying = false,
                isBuffering = false,
                durationMs = metadata.durationMs.coerceAtLeast(0L),
                videoWidth = metadata.width,
                videoHeight = metadata.height,
                errorMessage = metadata.errorMessage ?: "Video file cannot be played."
            )
        } else {
            state = state.copy(
                isReady = true,
                durationMs = metadata.durationMs.coerceAtLeast(state.durationMs),
                videoWidth = metadata.width,
                videoHeight = metadata.height,
                errorMessage = null
            )
        }
    }

    fun onPlaybackStateUpdated(
        isPlaying: Boolean,
        isBuffering: Boolean,
        isEnded: Boolean,
        positionMs: Long,
        durationMs: Long
    ) {
        val resolvedDur = if (durationMs > 0L) durationMs else state.durationMs
        state = state.copy(
            isPlaying = isPlaying,
            isBuffering = isBuffering,
            isEnded = isEnded,
            currentPositionMs = positionMs.coerceIn(0L, maxOf(resolvedDur, positionMs.coerceAtLeast(0L))),
            durationMs = resolvedDur
        )
    }

    fun onVideoSizeChanged(width: Int, height: Int) {
        if (width > 0 && height > 0) {
            state = state.copy(videoWidth = width, videoHeight = height)
        }
    }

    fun onPlayerError(message: String) {
        state = state.copy(
            isReady = false,
            isPlaying = false,
            isBuffering = false,
            controlsVisible = true,
            errorMessage = message.ifBlank { "Playback failed due to an unknown decoder or container error." }
        )
    }

    fun togglePlayPause(): Boolean {
        if (state.errorMessage != null) return false
        val next = !state.isPlaying
        state = state.copy(isPlaying = next, isEnded = false)
        return next
    }

    fun setPlaying(playing: Boolean) {
        if (state.errorMessage != null && playing) return
        state = state.copy(isPlaying = playing)
    }

    fun seekTo(targetMs: Long): Long {
        val clamped = if (state.durationMs > 0L) {
            targetMs.coerceIn(0L, state.durationMs)
        } else {
            targetMs.coerceAtLeast(0L)
        }
        state = state.copy(currentPositionMs = clamped, isEnded = false)
        return clamped
    }

    fun forward10s(): Long = seekTo(state.currentPositionMs + 10_000L)

    fun rewind10s(): Long = seekTo(state.currentPositionMs - 10_000L)

    fun setVolume(newVolume: Float): Float {
        val clamped = newVolume.coerceIn(0f, 1f)
        state = state.copy(volume = clamped, isMuted = clamped <= 0.001f)
        return state.effectiveVolume
    }

    fun toggleMute(): Float {
        val nextMuted = !state.isMuted
        val restoredVol = if (!nextMuted && state.volume <= 0.001f) 0.8f else state.volume
        state = state.copy(isMuted = nextMuted, volume = restoredVol)
        return state.effectiveVolume
    }

    fun setPlaybackSpeed(speed: Float): Float {
        val valid = SUPPORTED_PLAYBACK_SPEEDS.firstOrNull { kotlin.math.abs(it.speed - speed) < 0.05f }?.speed ?: 1.0f
        state = state.copy(playbackSpeed = valid)
        return valid
    }

    fun setFullscreen(fullscreen: Boolean) {
        state = state.copy(isFullscreen = fullscreen, controlsVisible = true)
    }

    fun toggleFullscreen(): Boolean {
        val next = !state.isFullscreen
        state = state.copy(isFullscreen = next, controlsVisible = true)
        return next
    }

    fun toggleControlsVisibility() {
        state = state.copy(controlsVisible = !state.controlsVisible)
    }
}

object VideoFileActions {

    fun sanitizeExportFileName(title: String): String {
        val slug = title.trim()
            .replace(Regex("[^a-zA-Z0-9._-]+"), "_")
            .trim('_')
            .take(48)
            .ifBlank { "facelook_video" }
        return if (slug.endsWith(".mp4", ignoreCase = true)) slug else "${slug}.mp4"
    }

    fun createShareVideoIntent(context: Context, pathOrUri: String, title: String): Result<Intent> {
        val meta = VideoMediaInspector.inspectVideoSource(context, pathOrUri)
        if (!meta.isPlayable) {
            return Result.failure(IllegalStateException(meta.errorMessage ?: "Video file unavailable for sharing."))
        }
        return runCatching {
            val shareUri: Uri = if (meta.isContentUri) {
                Uri.parse(meta.source)
            } else {
                FileProvider.getUriForFile(
                    context,
                    "${context.packageName}.fileprovider",
                    File(meta.source)
                )
            }
            val sendIntent = Intent(Intent.ACTION_SEND).apply {
                type = "video/mp4"
                putExtra(Intent.EXTRA_SUBJECT, title)
                putExtra(Intent.EXTRA_STREAM, shareUri)
                addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            }
            Intent.createChooser(sendIntent, "Share $title")
        }
    }
}
