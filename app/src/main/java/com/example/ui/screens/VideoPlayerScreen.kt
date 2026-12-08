package com.example.ui.screens

import android.app.Activity
import android.content.Context
import android.content.ContextWrapper
import android.content.pm.ActivityInfo
import android.net.Uri
import android.util.Log
import android.view.ViewGroup
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.annotation.OptIn
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material.icons.automirrored.filled.VolumeOff
import androidx.compose.material.icons.automirrored.filled.VolumeUp
import androidx.compose.material.icons.filled.AutoAwesomeMosaic
import androidx.compose.material.icons.filled.DeleteOutline
import androidx.compose.material.icons.filled.Download
import androidx.compose.material.icons.filled.Edit
import androidx.compose.material.icons.filled.ErrorOutline
import androidx.compose.material.icons.filled.Forward10
import androidx.compose.material.icons.filled.Fullscreen
import androidx.compose.material.icons.filled.FullscreenExit
import androidx.compose.material.icons.filled.Pause
import androidx.compose.material.icons.filled.PlayArrow
import androidx.compose.material.icons.filled.Refresh
import androidx.compose.material.icons.filled.Replay10
import androidx.compose.material.icons.filled.Share
import androidx.compose.material.icons.filled.Speed
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.FilterChip
import androidx.compose.material3.FilterChipDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.WindowInsetsControllerCompat
import androidx.media3.common.MediaItem
import androidx.media3.common.PlaybackException
import androidx.media3.common.Player
import androidx.media3.common.VideoSize
import androidx.media3.common.util.UnstableApi
import androidx.media3.exoplayer.ExoPlayer
import androidx.media3.ui.AspectRatioFrameLayout
import androidx.media3.ui.PlayerView
import com.example.data.local.ProjectEntity
import com.example.engine.VideoMediaInspector
import com.example.ui.components.DeleteProjectConfirmDialog
import com.example.ui.components.RenameProjectDialog
import com.example.ui.components.StatusPill
import com.example.ui.components.StudioBadge
import com.example.ui.player.SUPPORTED_PLAYBACK_SPEEDS
import com.example.ui.player.VideoFileActions
import com.example.ui.player.VideoPlayerController
import com.example.ui.player.VideoPlayerUiState
import com.example.ui.theme.CoralError
import com.example.ui.theme.CyanContainer
import com.example.ui.theme.CyanPulse
import com.example.ui.theme.ObsidianBase
import com.example.ui.theme.ObsidianBorder
import com.example.ui.theme.ObsidianSurface
import com.example.ui.theme.ObsidianVoid
import com.example.ui.theme.TextPrimary
import com.example.ui.theme.TextSecondary
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.withContext
import kotlin.math.abs

private const val TAG = "VideoPlayerScreen"

@OptIn(UnstableApi::class)
@Composable
fun VideoPlayerScreen(
    project: ProjectEntity?,
    onBack: () -> Unit,
    onOpenTimeline: (String) -> Unit,
    onRenameProject: (String, String) -> Unit,
    onExportProjectMp4: (String, Uri) -> Unit,
    onDeleteProject: (String) -> Unit,
    onShowMessage: (String) -> Unit,
    onFullscreenChanged: (Boolean) -> Unit,
    modifier: Modifier = Modifier
) {
    val context = LocalContext.current
    val view = LocalView.current

    if (project == null) {
        BackHandler(onBack = onBack)
        Box(
            modifier = modifier
                .fillMaxSize()
                .background(ObsidianVoid)
                .padding(24.dp),
            contentAlignment = Alignment.Center
        ) {
            Card(
                colors = CardDefaults.cardColors(containerColor = ObsidianSurface),
                border = BorderStroke(1.dp, CoralError.copy(alpha = 0.6f)),
                modifier = Modifier.testTag("player_error_card")
            ) {
                Column(
                    modifier = Modifier.padding(20.dp),
                    horizontalAlignment = Alignment.CenterHorizontally,
                    verticalArrangement = Arrangement.spacedBy(12.dp)
                ) {
                    Icon(Icons.Default.ErrorOutline, contentDescription = null, tint = CoralError, modifier = Modifier.size(36.dp))
                    Text("Project Not Found", style = MaterialTheme.typography.titleMedium, color = TextPrimary)
                    Text(
                        "This video project may have been removed from the Library.",
                        style = MaterialTheme.typography.bodyMedium,
                        color = TextSecondary
                    )
                    Button(onClick = onBack, modifier = Modifier.testTag("player_back_btn")) {
                        Text("Back to Library")
                    }
                }
            }
        }
        return
    }

    val controller = remember(project.id) { VideoPlayerController() }
    var uiState by remember(project.id) { mutableStateOf(controller.state) }
    var metadata by remember(project.id, project.finalMp4Path, project.updatedAt) {
        mutableStateOf<VideoMediaInspector.VideoFileMetadata?>(null)
    }
    var reloadNonce by remember(project.id) { mutableIntStateOf(0) }
    var isScrubbing by remember(project.id) { mutableStateOf(false) }
    var scrubPositionMs by remember(project.id) { mutableFloatStateOf(0f) }

    var showRenameDialog by remember { mutableStateOf(false) }
    var showDeleteDialog by remember { mutableStateOf(false) }

    val exportLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.CreateDocument("video/mp4")
    ) { destUri ->
        if (destUri != null) {
            onExportProjectMp4(project.id, destUri)
        }
    }

    // Validate real MP4 file/URI on IO without modifying or deleting it
    LaunchedEffect(project.id, project.finalMp4Path, project.updatedAt, reloadNonce) {
        val sceneFallbackMs = if (project.totalScenes > 0) {
            project.totalScenes.toLong() * project.sceneDurationSec.coerceAtLeast(4) * 1000L
        } else {
            project.targetMinutes * 60_000L
        }
        val inspected = withContext(Dispatchers.IO) {
            VideoMediaInspector.inspectVideoSource(
                context = context,
                pathOrUri = project.finalMp4Path,
                fallbackDurationMs = sceneFallbackMs,
                fallbackResolution = project.finalEncodedResolution.ifBlank { project.resolutionLabel }
            )
        }
        metadata = inspected
        controller.onMediaValidated(inspected)
        uiState = controller.state
    }

    // Create & manage ExoPlayer cleanly across lifecycle
    val exoPlayer = remember(project.id) {
        runCatching {
            ExoPlayer.Builder(context).build()
        }.onFailure { err ->
            Log.e(TAG, "Failed to construct ExoPlayer", err)
            controller.onPlayerError("Media3 ExoPlayer could not initialize: ${err.message ?: err::class.java.simpleName}")
            uiState = controller.state
        }.getOrNull()
    }

    // Notify root shell & system UI for immersive fullscreen + landscape rotation
    LaunchedEffect(uiState.isFullscreen) {
        onFullscreenChanged(uiState.isFullscreen)
        val activity = context.findActivity()
        if (activity != null) {
            runCatching {
                val window = activity.window
                val insetsController = WindowCompat.getInsetsController(window, view)
                if (uiState.isFullscreen) {
                    insetsController.systemBarsBehavior =
                        WindowInsetsControllerCompat.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE
                    insetsController.hide(WindowInsetsCompat.Type.systemBars())
                    activity.requestedOrientation = ActivityInfo.SCREEN_ORIENTATION_SENSOR_LANDSCAPE
                } else {
                    insetsController.show(WindowInsetsCompat.Type.systemBars())
                    activity.requestedOrientation = ActivityInfo.SCREEN_ORIENTATION_UNSPECIFIED
                }
            }
        }
    }

    DisposableEffect(exoPlayer) {
        val listener = object : Player.Listener {
            override fun onIsPlayingChanged(isPlaying: Boolean) {
                val p = exoPlayer ?: return
                controller.onPlaybackStateUpdated(
                    isPlaying = isPlaying,
                    isBuffering = p.playbackState == Player.STATE_BUFFERING,
                    isEnded = p.playbackState == Player.STATE_ENDED,
                    positionMs = p.currentPosition,
                    durationMs = p.duration
                )
                uiState = controller.state
            }

            override fun onPlaybackStateChanged(playbackState: Int) {
                val p = exoPlayer ?: return
                controller.onPlaybackStateUpdated(
                    isPlaying = p.isPlaying,
                    isBuffering = playbackState == Player.STATE_BUFFERING,
                    isEnded = playbackState == Player.STATE_ENDED,
                    positionMs = p.currentPosition,
                    durationMs = p.duration
                )
                uiState = controller.state
            }

            override fun onVideoSizeChanged(videoSize: VideoSize) {
                controller.onVideoSizeChanged(videoSize.width, videoSize.height)
                uiState = controller.state
            }

            override fun onPlayerError(error: PlaybackException) {
                val detail = "Playback error [${error.errorCodeName}]: ${error.localizedMessage ?: "Unsupported or unreadable H.264 stream."}"
                Log.e(TAG, detail, error)
                controller.onPlayerError(detail)
                uiState = controller.state
            }
        }
        exoPlayer?.addListener(listener)

        onDispose {
            onFullscreenChanged(false)
            val activity = context.findActivity()
            if (activity != null) {
                runCatching {
                    WindowCompat.getInsetsController(activity.window, view)
                        .show(WindowInsetsCompat.Type.systemBars())
                    activity.requestedOrientation = ActivityInfo.SCREEN_ORIENTATION_UNSPECIFIED
                }
            }
            runCatching {
                exoPlayer?.removeListener(listener)
                exoPlayer?.release()
            }
        }
    }

    // Load actual validated MediaItem into ExoPlayer when ready
    val currentMeta = metadata
    LaunchedEffect(exoPlayer, currentMeta?.source, currentMeta?.isPlayable, reloadNonce) {
        val player = exoPlayer ?: return@LaunchedEffect
        val meta = currentMeta ?: return@LaunchedEffect
        if (meta.isPlayable) {
            runCatching {
                val uri = VideoMediaInspector.toPlaybackUri(meta.source)
                player.setMediaItem(MediaItem.fromUri(uri))
                player.volume = uiState.effectiveVolume
                player.setPlaybackSpeed(uiState.playbackSpeed)
                player.prepare()
                player.playWhenReady = true
            }.onFailure { err ->
                Log.e(TAG, "Error preparing ExoPlayer MediaItem", err)
                controller.onPlayerError("Cannot prepare video: ${err.message ?: err::class.java.simpleName}")
                uiState = controller.state
            }
        } else {
            runCatching {
                player.stop()
                player.clearMediaItems()
            }
        }
    }

    // Live position polling while player is active
    LaunchedEffect(exoPlayer, uiState.isPlaying, currentMeta?.isPlayable) {
        val player = exoPlayer ?: return@LaunchedEffect
        while (true) {
            if (currentMeta?.isPlayable == true && !isScrubbing) {
                val dur = player.duration.takeIf { it > 0L } ?: currentMeta.durationMs
                controller.onPlaybackStateUpdated(
                    isPlaying = player.isPlaying,
                    isBuffering = player.playbackState == Player.STATE_BUFFERING,
                    isEnded = player.playbackState == Player.STATE_ENDED,
                    positionMs = player.currentPosition,
                    durationMs = dur
                )
                uiState = controller.state
            }
            delay(250L)
        }
    }

    // Intercept Back button cleanly: exit fullscreen first, otherwise navigate back to Library
    BackHandler {
        if (uiState.isFullscreen) {
            controller.setFullscreen(false)
            uiState = controller.state
        } else {
            onBack()
        }
    }

    fun handlePlayPause() {
        val player = exoPlayer
        if (uiState.isEnded && player != null) {
            player.seekTo(0L)
            player.play()
            controller.seekTo(0L)
            controller.setPlaying(true)
            uiState = controller.state
            return
        }
        val shouldPlay = controller.togglePlayPause()
        uiState = controller.state
        if (player != null) {
            if (shouldPlay) player.play() else player.pause()
        }
    }

    fun handleSeek(targetMs: Long) {
        val clamped = controller.seekTo(targetMs)
        uiState = controller.state
        exoPlayer?.seekTo(clamped)
    }

    fun handleForward10() {
        val target = controller.forward10s()
        uiState = controller.state
        exoPlayer?.seekTo(target)
    }

    fun handleRewind10() {
        val target = controller.rewind10s()
        uiState = controller.state
        exoPlayer?.seekTo(target)
    }

    fun handleVolumeChange(vol: Float) {
        val eff = controller.setVolume(vol)
        uiState = controller.state
        exoPlayer?.volume = eff
    }

    fun handleToggleMute() {
        val eff = controller.toggleMute()
        uiState = controller.state
        exoPlayer?.volume = eff
    }

    fun handleSpeedChange(speed: Float) {
        val applied = controller.setPlaybackSpeed(speed)
        uiState = controller.state
        exoPlayer?.setPlaybackSpeed(applied)
    }

    fun handleToggleFullscreen() {
        controller.toggleFullscreen()
        uiState = controller.state
    }

    fun handleShare() {
        val src = project.finalMp4Path
        if (src.isNullOrBlank()) {
            onShowMessage("No MP4 file saved to share.")
            return
        }
        VideoFileActions.createShareVideoIntent(context, src, project.title)
            .onSuccess { intent -> context.startActivity(intent) }
            .onFailure { err -> onShowMessage(err.message ?: "Unable to share video.") }
    }

    BoxWithConstraints(
        modifier = modifier
            .fillMaxSize()
            .background(ObsidianVoid)
            .testTag("video_player_screen")
    ) {
        val isLandscapeViewport = maxWidth > maxHeight
        val isImmersive = uiState.isFullscreen || isLandscapeViewport

        if (uiState.isFullscreen) {
            // Fullscreen Overlay Interface
            Box(
                modifier = Modifier
                    .fillMaxSize()
                    .background(Color.Black)
                    .clickable(
                        interactionSource = remember { MutableInteractionSource() },
                        indication = null
                    ) {
                        controller.toggleControlsVisibility()
                        uiState = controller.state
                    }
            ) {
                VideoSurfaceOrError(
                    exoPlayer = exoPlayer,
                    uiState = uiState,
                    onRetry = { reloadNonce++ },
                    onOpenTimeline = { onOpenTimeline(project.id) },
                    modifier = Modifier.fillMaxSize()
                )

                AnimatedVisibility(
                    visible = uiState.controlsVisible || uiState.errorMessage != null,
                    enter = fadeIn(),
                    exit = fadeOut(),
                    modifier = Modifier.fillMaxSize()
                ) {
                    Box(
                        modifier = Modifier
                            .fillMaxSize()
                            .background(Color.Black.copy(alpha = 0.42f))
                            .padding(16.dp)
                            .testTag("player_fullscreen_overlay")
                    ) {
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .align(Alignment.TopCenter),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Row(
                                verticalAlignment = Alignment.CenterVertically,
                                modifier = Modifier.weight(1f)
                            ) {
                                IconButton(
                                    onClick = { handleToggleFullscreen() },
                                    modifier = Modifier
                                        .size(48.dp)
                                        .testTag("player_back_btn")
                                ) {
                                    Icon(
                                        Icons.AutoMirrored.Filled.ArrowBack,
                                        contentDescription = "Exit fullscreen",
                                        tint = Color.White
                                    )
                                }
                                Text(
                                    text = project.title,
                                    style = MaterialTheme.typography.titleMedium,
                                    color = Color.White,
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis
                                )
                            }
                            IconButton(
                                onClick = { handleToggleFullscreen() },
                                modifier = Modifier
                                    .size(48.dp)
                                    .testTag("player_fullscreen_btn")
                            ) {
                                Icon(
                                    Icons.Default.FullscreenExit,
                                    contentDescription = "Exit fullscreen mode",
                                    tint = CyanPulse
                                )
                            }
                        }

                        if (uiState.errorMessage == null) {
                            PlayerControlsDeck(
                                uiState = uiState,
                                isScrubbing = isScrubbing,
                                scrubPositionMs = scrubPositionMs,
                                onScrubChange = { newVal ->
                                    isScrubbing = true
                                    scrubPositionMs = newVal
                                },
                                onScrubFinish = {
                                    isScrubbing = false
                                    handleSeek(scrubPositionMs.toLong())
                                },
                                onPlayPause = ::handlePlayPause,
                                onRewind10 = ::handleRewind10,
                                onForward10 = ::handleForward10,
                                onToggleMute = ::handleToggleMute,
                                onVolumeChange = ::handleVolumeChange,
                                onSpeedSelected = ::handleSpeedChange,
                                onToggleFullscreen = ::handleToggleFullscreen,
                                compactOverlay = true,
                                modifier = Modifier
                                    .align(Alignment.BottomCenter)
                                    .widthIn(max = 760.dp)
                                    .fillMaxWidth()
                            )
                        }
                    }
                }
            }
        } else {
            // Standard Portrait / Adaptive Landscape Cinema Player Screen
            Column(
                modifier = Modifier.fillMaxSize(),
                horizontalAlignment = Alignment.CenterHorizontally
            ) {
                // Pinned Top Player App Bar
                Row(
                    modifier = Modifier
                        .widthIn(max = 860.dp)
                        .fillMaxWidth()
                        .padding(horizontal = 8.dp, vertical = 6.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.SpaceBetween
                ) {
                    IconButton(
                        onClick = onBack,
                        modifier = Modifier
                            .size(48.dp)
                            .testTag("player_back_btn")
                    ) {
                        Icon(
                            imageVector = Icons.AutoMirrored.Filled.ArrowBack,
                            contentDescription = "Back to Library",
                            tint = CyanPulse
                        )
                    }
                    Column(
                        modifier = Modifier
                            .weight(1f)
                            .padding(horizontal = 6.dp)
                    ) {
                        Text(
                            text = project.title,
                            style = MaterialTheme.typography.titleMedium,
                            color = TextPrimary,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                            modifier = Modifier.testTag("player_project_title")
                        )
                        Text(
                            text = "${currentMeta?.resolutionLabel ?: project.resolutionLabel} • ${project.fps} FPS • ${VideoMediaInspector.formatFileSize(currentMeta?.sizeBytes ?: 0L)}",
                            style = MaterialTheme.typography.labelSmall,
                            color = CyanPulse,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis
                        )
                    }
                    StatusPill(statusId = project.status)
                }

                Column(
                    modifier = Modifier
                        .weight(1f)
                        .fillMaxWidth()
                        .verticalScroll(rememberScrollState()),
                    horizontalAlignment = Alignment.CenterHorizontally
                ) {
                // Large Cinematic Video Viewport
                Box(
                    modifier = Modifier
                        .widthIn(max = 860.dp)
                        .fillMaxWidth()
                        .padding(horizontal = if (isImmersive) 12.dp else 16.dp)
                        .clip(RoundedCornerShape(16.dp))
                        .background(Color.Black)
                        .then(
                            when {
                                uiState.errorMessage != null -> Modifier.heightIn(min = 210.dp)
                                isLandscapeViewport -> Modifier.height(260.dp)
                                else -> Modifier.aspectRatio(16f / 9f)
                            }
                        )
                ) {
                    VideoSurfaceOrError(
                        exoPlayer = exoPlayer,
                        uiState = uiState,
                        onRetry = { reloadNonce++ },
                        onOpenTimeline = { onOpenTimeline(project.id) },
                        modifier = Modifier.fillMaxSize()
                    )

                    if (uiState.isBuffering && uiState.errorMessage == null) {
                        CircularProgressIndicator(
                            color = CyanPulse,
                            modifier = Modifier.align(Alignment.Center)
                        )
                    }
                }

                Spacer(Modifier.height(12.dp))

                // Player Controls Card
                Card(
                    modifier = Modifier
                        .widthIn(max = 860.dp)
                        .fillMaxWidth()
                        .padding(horizontal = 16.dp),
                    colors = CardDefaults.cardColors(containerColor = ObsidianSurface),
                    border = BorderStroke(1.dp, CyanPulse.copy(alpha = 0.25f)),
                    shape = RoundedCornerShape(18.dp)
                ) {
                    PlayerControlsDeck(
                        uiState = uiState,
                        isScrubbing = isScrubbing,
                        scrubPositionMs = scrubPositionMs,
                        onScrubChange = { newVal ->
                            isScrubbing = true
                            scrubPositionMs = newVal
                        },
                        onScrubFinish = {
                            isScrubbing = false
                            handleSeek(scrubPositionMs.toLong())
                        },
                        onPlayPause = ::handlePlayPause,
                        onRewind10 = ::handleRewind10,
                        onForward10 = ::handleForward10,
                        onToggleMute = ::handleToggleMute,
                        onVolumeChange = ::handleVolumeChange,
                        onSpeedSelected = ::handleSpeedChange,
                        onToggleFullscreen = ::handleToggleFullscreen,
                        compactOverlay = false,
                        modifier = Modifier.padding(14.dp)
                    )
                }

                Spacer(Modifier.height(12.dp))

                // File Details + Actions Card (Rename, Share, Export, Delete, Open Timeline)
                Card(
                    modifier = Modifier
                        .widthIn(max = 860.dp)
                        .fillMaxWidth()
                        .padding(horizontal = 16.dp),
                    colors = CardDefaults.cardColors(containerColor = ObsidianBase),
                    border = BorderStroke(1.dp, ObsidianBorder),
                    shape = RoundedCornerShape(16.dp)
                ) {
                    Column(
                        modifier = Modifier.padding(16.dp),
                        verticalArrangement = Arrangement.spacedBy(10.dp)
                    ) {
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Text(
                                text = "Video File & Project Actions",
                                style = MaterialTheme.typography.titleSmall,
                                color = TextPrimary
                            )
                            StudioBadge(
                                text = if (currentMeta?.hasVideoTrack == true) {
                                    "${currentMeta.codec} MP4"
                                } else "Inspecting",
                                accentColor = CyanPulse
                            )
                        }
                        Text(
                            text = buildString {
                                append("Duration: ${VideoMediaInspector.formatPlaybackTime(uiState.durationMs.coerceAtLeast(currentMeta?.durationMs ?: 0L))}")
                                append(" • Resolution: ${currentMeta?.resolutionLabel ?: project.resolutionLabel}")
                                append(" • Size: ${VideoMediaInspector.formatFileSize(currentMeta?.sizeBytes ?: 0L)}")
                                if (currentMeta != null && !currentMeta.hasAudioTrack) {
                                    append(" • Video Track Only")
                                }
                            },
                            style = MaterialTheme.typography.labelMedium,
                            color = TextSecondary,
                            modifier = Modifier.testTag("player_file_metadata")
                        )
                        Text(
                            text = project.prompt,
                            style = MaterialTheme.typography.bodySmall,
                            color = TextSecondary,
                            maxLines = 3,
                            overflow = TextOverflow.Ellipsis
                        )

                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.spacedBy(8.dp)
                        ) {
                            Button(
                                onClick = ::handleShare,
                                enabled = currentMeta?.isPlayable == true,
                                colors = ButtonDefaults.buttonColors(containerColor = CyanPulse, contentColor = ObsidianVoid),
                                contentPadding = PaddingValues(horizontal = 12.dp, vertical = 10.dp),
                                modifier = Modifier
                                    .weight(1f)
                                    .testTag("player_share_btn")
                            ) {
                                Icon(Icons.Default.Share, contentDescription = null, modifier = Modifier.size(18.dp))
                                Spacer(Modifier.width(6.dp))
                                Text("Share")
                            }
                            OutlinedButton(
                                onClick = {
                                    if (currentMeta?.isPlayable == true) {
                                        exportLauncher.launch(VideoFileActions.sanitizeExportFileName(project.title))
                                    } else {
                                        onShowMessage(currentMeta?.errorMessage ?: "Video file unavailable to export.")
                                    }
                                },
                                enabled = currentMeta?.isPlayable == true,
                                border = BorderStroke(1.dp, CyanPulse.copy(alpha = 0.6f)),
                                contentPadding = PaddingValues(horizontal = 12.dp, vertical = 10.dp),
                                modifier = Modifier
                                    .weight(1f)
                                    .testTag("player_export_btn")
                            ) {
                                Icon(Icons.Default.Download, contentDescription = null, modifier = Modifier.size(18.dp), tint = CyanPulse)
                                Spacer(Modifier.width(6.dp))
                                Text("Export", color = CyanPulse)
                            }
                        }

                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.spacedBy(8.dp)
                        ) {
                            OutlinedButton(
                                onClick = { showRenameDialog = true },
                                modifier = Modifier
                                    .weight(1f)
                                    .testTag("player_rename_btn")
                            ) {
                                Icon(Icons.Default.Edit, contentDescription = null, modifier = Modifier.size(18.dp))
                                Spacer(Modifier.width(6.dp))
                                Text("Rename")
                            }
                            OutlinedButton(
                                onClick = { onOpenTimeline(project.id) },
                                modifier = Modifier
                                    .weight(1f)
                                    .testTag("player_open_timeline_btn")
                            ) {
                                Icon(Icons.Default.AutoAwesomeMosaic, contentDescription = null, modifier = Modifier.size(18.dp))
                                Spacer(Modifier.width(6.dp))
                                Text("Timeline")
                            }
                            OutlinedButton(
                                onClick = { showDeleteDialog = true },
                                border = BorderStroke(1.dp, CoralError.copy(alpha = 0.6f)),
                                modifier = Modifier
                                    .weight(1f)
                                    .testTag("player_delete_btn")
                            ) {
                                Icon(Icons.Default.DeleteOutline, contentDescription = null, modifier = Modifier.size(18.dp), tint = CoralError)
                                Spacer(Modifier.width(4.dp))
                                Text("Delete", color = CoralError)
                            }
                        }
                    }
                }

                Spacer(Modifier.height(24.dp))
                }
            }
        }
    }

    if (showRenameDialog) {
        RenameProjectDialog(
            initialTitle = project.title,
            onDismiss = { showRenameDialog = false },
            onConfirm = { newTitle ->
                showRenameDialog = false
                onRenameProject(project.id, newTitle)
            }
        )
    }

    if (showDeleteDialog) {
        DeleteProjectConfirmDialog(
            projectTitle = project.title,
            onDismiss = { showDeleteDialog = false },
            onConfirm = {
                showDeleteDialog = false
                onDeleteProject(project.id)
                onBack()
            }
        )
    }
}

@OptIn(UnstableApi::class)
@Composable
private fun VideoSurfaceOrError(
    exoPlayer: ExoPlayer?,
    uiState: VideoPlayerUiState,
    onRetry: () -> Unit,
    onOpenTimeline: () -> Unit,
    modifier: Modifier = Modifier
) {
    if (uiState.errorMessage != null) {
        Box(
            modifier = modifier
                .background(
                    Brush.verticalGradient(listOf(ObsidianVoid, Color(0xFF1A0D16)))
                )
                .padding(20.dp)
                .testTag("player_error_card"),
            contentAlignment = Alignment.Center
        ) {
            Column(
                horizontalAlignment = Alignment.CenterHorizontally,
                verticalArrangement = Arrangement.spacedBy(10.dp),
                modifier = Modifier.widthIn(max = 440.dp)
            ) {
                Icon(
                    imageVector = Icons.Default.ErrorOutline,
                    contentDescription = "Playback error",
                    tint = CoralError,
                    modifier = Modifier.size(38.dp)
                )
                Text(
                    text = "Video Playback Unavailable",
                    style = MaterialTheme.typography.titleMedium,
                    color = TextPrimary,
                    fontWeight = FontWeight.SemiBold
                )
                Text(
                    text = uiState.errorMessage,
                    style = MaterialTheme.typography.bodySmall,
                    color = CoralError,
                    modifier = Modifier.testTag("player_error_message")
                )
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    OutlinedButton(
                        onClick = onRetry,
                        border = BorderStroke(1.dp, CyanPulse.copy(alpha = 0.6f)),
                        modifier = Modifier.testTag("player_retry_btn")
                    ) {
                        Icon(Icons.Default.Refresh, contentDescription = null, modifier = Modifier.size(16.dp), tint = CyanPulse)
                        Spacer(Modifier.width(6.dp))
                        Text("Retry", color = CyanPulse)
                    }
                    OutlinedButton(onClick = onOpenTimeline) {
                        Text("Open Timeline")
                    }
                }
            }
        }
    } else if (exoPlayer != null) {
        AndroidView(
            factory = { ctx ->
                PlayerView(ctx).apply {
                    layoutParams = ViewGroup.LayoutParams(
                        ViewGroup.LayoutParams.MATCH_PARENT,
                        ViewGroup.LayoutParams.MATCH_PARENT
                    )
                    useController = false
                    resizeMode = AspectRatioFrameLayout.RESIZE_MODE_FIT
                    setShowBuffering(PlayerView.SHOW_BUFFERING_NEVER)
                    player = exoPlayer
                }
            },
            update = { view ->
                if (view.player !== exoPlayer) {
                    view.player = exoPlayer
                }
            },
            modifier = modifier.testTag("media3_player_view")
        )
    }
}

@kotlin.OptIn(ExperimentalLayoutApi::class)
@Composable
private fun PlayerControlsDeck(
    uiState: VideoPlayerUiState,
    isScrubbing: Boolean,
    scrubPositionMs: Float,
    onScrubChange: (Float) -> Unit,
    onScrubFinish: () -> Unit,
    onPlayPause: () -> Unit,
    onRewind10: () -> Unit,
    onForward10: () -> Unit,
    onToggleMute: () -> Unit,
    onVolumeChange: (Float) -> Unit,
    onSpeedSelected: (Float) -> Unit,
    onToggleFullscreen: () -> Unit,
    compactOverlay: Boolean,
    modifier: Modifier = Modifier
) {
    val totalMs = uiState.durationMs.coerceAtLeast(1L)
    val displayedPositionMs = if (isScrubbing) scrubPositionMs.toLong() else uiState.currentPositionMs
    val controlsEnabled = uiState.errorMessage == null

    Column(
        modifier = modifier,
        verticalArrangement = Arrangement.spacedBy(if (compactOverlay) 6.dp else 10.dp)
    ) {
        // Seek Slider + Time Readout
        Column(modifier = Modifier.fillMaxWidth()) {
            Slider(
                value = displayedPositionMs.toFloat().coerceIn(0f, totalMs.toFloat()),
                onValueChange = onScrubChange,
                onValueChangeFinished = onScrubFinish,
                valueRange = 0f..totalMs.toFloat(),
                enabled = controlsEnabled,
                colors = SliderDefaults.colors(
                    thumbColor = CyanPulse,
                    activeTrackColor = CyanPulse,
                    inactiveTrackColor = ObsidianBorder
                ),
                modifier = Modifier
                    .fillMaxWidth()
                    .testTag("player_seek_slider")
            )
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text(
                    text = "${VideoMediaInspector.formatPlaybackTime(displayedPositionMs)} / ${VideoMediaInspector.formatPlaybackTime(uiState.durationMs)}",
                    style = MaterialTheme.typography.labelMedium,
                    color = CyanPulse,
                    modifier = Modifier.testTag("player_time_text")
                )
                Text(
                    text = "${uiState.playbackSpeed}x${if (uiState.isMuted) " • Muted" else ""}",
                    style = MaterialTheme.typography.labelSmall,
                    color = TextSecondary
                )
            }
        }

        // Primary Transport Row (-10s, Play/Pause, +10s, Fullscreen)
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceEvenly,
            verticalAlignment = Alignment.CenterVertically
        ) {
            IconButton(
                onClick = onRewind10,
                enabled = controlsEnabled,
                modifier = Modifier
                    .size(48.dp)
                    .testTag("player_rewind_10s_btn")
            ) {
                Icon(
                    imageVector = Icons.Default.Replay10,
                    contentDescription = "Backward 10 seconds",
                    tint = if (controlsEnabled) TextPrimary else TextSecondary,
                    modifier = Modifier.size(30.dp)
                )
            }

            Surface(
                shape = CircleShape,
                color = if (controlsEnabled) CyanPulse else ObsidianBorder,
                modifier = Modifier
                    .size(56.dp)
                    .testTag("player_play_pause_btn")
                    .clickable(enabled = controlsEnabled, onClick = onPlayPause)
            ) {
                Box(contentAlignment = Alignment.Center) {
                    Icon(
                        imageVector = if (uiState.isPlaying) Icons.Default.Pause else Icons.Default.PlayArrow,
                        contentDescription = if (uiState.isPlaying) "Pause" else "Play",
                        tint = ObsidianVoid,
                        modifier = Modifier.size(32.dp)
                    )
                }
            }

            IconButton(
                onClick = onForward10,
                enabled = controlsEnabled,
                modifier = Modifier
                    .size(48.dp)
                    .testTag("player_forward_10s_btn")
            ) {
                Icon(
                    imageVector = Icons.Default.Forward10,
                    contentDescription = "Forward 10 seconds",
                    tint = if (controlsEnabled) TextPrimary else TextSecondary,
                    modifier = Modifier.size(30.dp)
                )
            }

            if (!compactOverlay) {
                IconButton(
                    onClick = onToggleFullscreen,
                    modifier = Modifier
                        .size(48.dp)
                        .testTag("player_fullscreen_btn")
                ) {
                    Icon(
                        imageVector = Icons.Default.Fullscreen,
                        contentDescription = "Fullscreen mode",
                        tint = CyanPulse,
                        modifier = Modifier.size(28.dp)
                    )
                }
            }
        }

        // Volume Row
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            IconButton(
                onClick = onToggleMute,
                modifier = Modifier
                    .size(48.dp)
                    .testTag("player_mute_btn")
            ) {
                Icon(
                    imageVector = if (uiState.isMuted || uiState.volume <= 0.01f) {
                        Icons.AutoMirrored.Filled.VolumeOff
                    } else {
                        Icons.AutoMirrored.Filled.VolumeUp
                    },
                    contentDescription = if (uiState.isMuted) "Unmute volume" else "Mute volume",
                    tint = CyanPulse
                )
            }
            Slider(
                value = uiState.effectiveVolume,
                onValueChange = onVolumeChange,
                valueRange = 0f..1f,
                colors = SliderDefaults.colors(
                    thumbColor = CyanPulse,
                    activeTrackColor = CyanPulse,
                    inactiveTrackColor = ObsidianBorder
                ),
                modifier = Modifier
                    .weight(1f)
                    .testTag("player_volume_slider")
            )
            Text(
                text = "${(uiState.effectiveVolume * 100).toInt()}%",
                style = MaterialTheme.typography.labelSmall,
                color = TextSecondary,
                modifier = Modifier.widthIn(min = 36.dp)
            )
        }

        // Playback Speed Row (0.5x, 1x, 1.5x, 2x)
        FlowRow(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(8.dp),
            verticalArrangement = Arrangement.spacedBy(6.dp)
        ) {
            Row(
                verticalAlignment = Alignment.CenterVertically,
                modifier = Modifier
                    .fillMaxHeight()
                    .padding(end = 4.dp, top = 8.dp)
            ) {
                Icon(
                    imageVector = Icons.Default.Speed,
                    contentDescription = null,
                    tint = CyanPulse,
                    modifier = Modifier.size(16.dp)
                )
                Spacer(Modifier.width(4.dp))
                Text("Speed:", style = MaterialTheme.typography.labelMedium, color = TextSecondary)
            }
            SUPPORTED_PLAYBACK_SPEEDS.forEach { option ->
                val selected = abs(uiState.playbackSpeed - option.speed) < 0.05f
                FilterChip(
                    selected = selected,
                    onClick = { onSpeedSelected(option.speed) },
                    enabled = controlsEnabled,
                    label = { Text(option.label) },
                    colors = FilterChipDefaults.filterChipColors(
                        selectedContainerColor = CyanContainer,
                        selectedLabelColor = CyanPulse
                    ),
                    modifier = Modifier.testTag("player_speed_chip_${option.tagSuffix}")
                )
            }
        }
    }
}

private tailrec fun Context.findActivity(): Activity? = when (this) {
    is Activity -> this
    is ContextWrapper -> baseContext.findActivity()
    else -> null
}
