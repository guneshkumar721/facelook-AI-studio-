package com.example.ui.components

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.CheckCircle
import androidx.compose.material.icons.filled.CloudUpload
import androidx.compose.material.icons.filled.Error
import androidx.compose.material.icons.filled.Movie
import androidx.compose.material.icons.filled.PlayArrow
import androidx.compose.material.icons.filled.Schedule
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.example.R
import com.example.data.local.ProjectEntity
import com.example.data.model.ProjectMode
import com.example.data.model.ProjectStatus
import com.example.engine.VideoMediaInspector
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import com.example.ui.theme.AmberWarn
import com.example.ui.theme.CoralError
import com.example.ui.theme.CyanPulse
import com.example.ui.theme.EmeraldReady
import com.example.ui.theme.IndigoLuminous

@Composable
fun StudioBadge(
    text: String,
    accentColor: Color = CyanPulse,
    modifier: Modifier = Modifier
) {
    Surface(
        modifier = modifier,
        color = accentColor.copy(alpha = 0.14f),
        shape = RoundedCornerShape(999.dp),
        border = BorderStroke(1.dp, accentColor.copy(alpha = 0.35f))
    ) {
        Text(
            text = text,
            color = accentColor,
            style = MaterialTheme.typography.labelSmall,
            maxLines = 1,
            softWrap = false,
            overflow = TextOverflow.Ellipsis,
            modifier = Modifier.padding(horizontal = 10.dp, vertical = 4.dp)
        )
    }
}

@Composable
fun StatusPill(statusId: String) {
    val status = ProjectStatus.fromId(statusId)
    val color = when (status) {
        ProjectStatus.COMPLETED -> EmeraldReady
        ProjectStatus.READY_TO_RENDER, ProjectStatus.GENERATING, ProjectStatus.RENDERING -> CyanPulse
        ProjectStatus.PAUSED -> AmberWarn
        ProjectStatus.FAILED -> CoralError
        else -> IndigoLuminous
    }
    Row(
        verticalAlignment = Alignment.CenterVertically,
        modifier = Modifier
            .clip(RoundedCornerShape(999.dp))
            .background(color.copy(alpha = 0.14f))
            .padding(horizontal = 10.dp, vertical = 4.dp)
    ) {
        Box(
            modifier = Modifier
                .size(7.dp)
                .clip(CircleShape)
                .background(color)
        )
        Spacer(Modifier.width(6.dp))
        Text(
            text = status.label,
            style = MaterialTheme.typography.labelSmall,
            color = color,
            maxLines = 1,
            softWrap = false,
            overflow = TextOverflow.Ellipsis
        )
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun ProjectSummaryCard(
    project: ProjectEntity,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
    workerConfigured: Boolean = false,
    onConnectGpuClick: (() -> Unit)? = null
) {
    val context = androidx.compose.ui.platform.LocalContext.current
    val modeLabel = ProjectMode.fromId(project.mode).label
    val progress = if (project.totalScenes > 0) {
        project.completedScenes.toFloat() / project.totalScenes.toFloat()
    } else 0f

    var videoMeta by androidx.compose.runtime.remember(project.id, project.finalMp4Path, project.updatedAt) {
        androidx.compose.runtime.mutableStateOf<com.example.engine.VideoMediaInspector.VideoFileMetadata?>(null)
    }
    androidx.compose.runtime.LaunchedEffect(project.id, project.finalMp4Path, project.updatedAt) {
        val sceneFallbackMs = if (project.totalScenes > 0) {
            project.totalScenes.toLong() * project.sceneDurationSec.coerceAtLeast(4) * 1000L
        } else {
            project.targetMinutes * 60_000L
        }
        videoMeta = if (!project.finalMp4Path.isNullOrBlank()) {
            kotlinx.coroutines.withContext(kotlinx.coroutines.Dispatchers.IO) {
                com.example.engine.VideoMediaInspector.inspectVideoSource(
                    context = context,
                    pathOrUri = project.finalMp4Path,
                    fallbackDurationMs = sceneFallbackMs,
                    fallbackResolution = project.finalEncodedResolution.ifBlank { project.resolutionLabel }
                )
            }
        } else null
    }

    val savedFile = project.finalMp4Path?.let { java.io.File(it) }?.takeIf { it.exists() && it.length() > 32L }
    val isPlayableFile = videoMeta?.isPlayable ?: (savedFile != null)
    val resolvedDurMs = (videoMeta?.durationMs ?: 0L).takeIf { it > 0L }
        ?: (project.totalScenes.coerceAtLeast(1) * project.sceneDurationSec * 1000L)
    val resolvedRes = videoMeta?.resolutionLabel?.takeIf { it != "Unknown" }
        ?: project.finalEncodedResolution.ifBlank { project.resolutionLabel }
    val resolvedSizeBytes = videoMeta?.sizeBytes ?: (savedFile?.length() ?: 0L)

    Card(
        modifier = modifier
            .fillMaxWidth()
            .testTag("project_card_${project.id}")
            .clickable(onClick = onClick),
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
        border = BorderStroke(1.dp, MaterialTheme.colorScheme.outline.copy(alpha = 0.7f)),
        shape = MaterialTheme.shapes.medium
    ) {
        Column(modifier = Modifier.padding(14.dp)) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(12.dp),
                verticalAlignment = Alignment.Top
            ) {
                ProjectVideoThumbnail(
                    project = project,
                    durationMs = resolvedDurMs,
                    resolutionLabel = resolvedRes,
                    isFilePresent = isPlayableFile,
                    modifier = Modifier
                        .width(108.dp)
                        .height(74.dp)
                )
                Column(modifier = Modifier.weight(1f)) {
                    FlowRow(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(6.dp),
                        verticalArrangement = Arrangement.spacedBy(6.dp)
                    ) {
                        StudioBadge(text = modeLabel, accentColor = IndigoLuminous)
                        StatusPill(statusId = project.status)
                    }
                    Spacer(Modifier.height(6.dp))
                    Text(
                        text = project.title,
                        style = MaterialTheme.typography.titleMedium,
                        color = MaterialTheme.colorScheme.onSurface,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis
                    )
                    Spacer(Modifier.height(2.dp))
                    Text(
                        text = project.prompt,
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                        maxLines = 2,
                        overflow = TextOverflow.Ellipsis
                    )
                }
            }

            Spacer(Modifier.height(10.dp))
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.weight(1f)) {
                    Icon(
                        imageVector = Icons.Default.Schedule,
                        contentDescription = null,
                        tint = CyanPulse,
                        modifier = Modifier.size(15.dp)
                    )
                    Spacer(Modifier.width(4.dp))
                    val sizeLabel = if (resolvedSizeBytes > 0L) {
                        " • ${com.example.engine.VideoMediaInspector.formatFileSize(resolvedSizeBytes)}"
                    } else ""
                    Text(
                        text = "${com.example.engine.VideoMediaInspector.formatPlaybackTime(resolvedDurMs)} • $resolvedRes • ${project.totalScenes} scenes$sizeLabel",
                        style = MaterialTheme.typography.labelMedium,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis
                    )
                }
                Icon(
                    imageVector = when (ProjectStatus.fromId(project.status)) {
                        ProjectStatus.COMPLETED -> Icons.Default.CheckCircle
                        ProjectStatus.FAILED -> Icons.Default.Error
                        else -> Icons.Default.PlayArrow
                    },
                    contentDescription = "Open project",
                    tint = CyanPulse,
                    modifier = Modifier.size(20.dp)
                )
            }
            if (project.totalScenes > 0) {
                Spacer(Modifier.height(8.dp))
                LinearProgressIndicator(
                    progress = { progress },
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(5.dp)
                        .clip(RoundedCornerShape(99.dp)),
                    color = CyanPulse,
                    trackColor = MaterialTheme.colorScheme.surfaceVariant
                )
            }
            if (savedFile != null || (videoMeta?.isPlayable == true)) {
                Spacer(Modifier.height(8.dp))
                val engineLabel = if (project.nativeResolution.isNotBlank()) {
                    project.nativeResolution
                } else {
                    "FL-Tiny Structural Synth (${project.resolutionLabel})"
                }
                val fileName = savedFile?.name ?: "export.mp4"
                val kb = (resolvedSizeBytes / 1024L).coerceAtLeast(1L)
                Text(
                    text = "MP4 Saved: $fileName ($kb KB) • $engineLabel",
                    style = MaterialTheme.typography.labelSmall,
                    color = EmeraldReady,
                    maxLines = 2,
                    overflow = TextOverflow.Ellipsis,
                    modifier = Modifier.testTag("project_mp4_status_${project.id}")
                )
            } else if (!project.finalMp4Path.isNullOrBlank() && videoMeta?.errorMessage != null) {
                Spacer(Modifier.height(8.dp))
                Text(
                    text = "Media Issue: ${videoMeta?.errorMessage}",
                    style = MaterialTheme.typography.labelSmall,
                    color = CoralError,
                    maxLines = 2,
                    overflow = TextOverflow.Ellipsis,
                    modifier = Modifier.testTag("project_error_summary_${project.id}")
                )
            } else if (!project.errorMessage.isNullOrBlank()) {
                Spacer(Modifier.height(8.dp))
                Text(
                    text = "Error: ${project.errorMessage}",
                    style = MaterialTheme.typography.labelSmall,
                    color = CoralError,
                    maxLines = 3,
                    overflow = TextOverflow.Ellipsis,
                    modifier = Modifier.testTag("project_error_summary_${project.id}")
                )
                val needsGpuSetup = !workerConfigured && onConnectGpuClick != null && (
                    project.errorMessage.contains("Anti-Cartoon Guard", ignoreCase = true) ||
                        project.errorMessage.contains("GPU", ignoreCase = true) ||
                        project.errorMessage.contains("FL-DiT", ignoreCase = true)
                    )
                if (needsGpuSetup) {
                    Spacer(Modifier.height(8.dp))
                    OutlinedButton(
                        onClick = { onConnectGpuClick?.invoke() },
                        border = BorderStroke(1.dp, CyanPulse.copy(alpha = 0.7f)),
                        modifier = Modifier
                            .fillMaxWidth()
                            .heightIn(min = 48.dp)
                            .testTag("connect_gpu_card_btn_${project.id}")
                    ) {
                        Icon(
                            imageVector = Icons.Default.CloudUpload,
                            contentDescription = "Connect Colab GPU Worker",
                            tint = CyanPulse,
                            modifier = Modifier.size(18.dp)
                        )
                        Spacer(Modifier.width(8.dp))
                        Text("Connect Colab GPU Worker", color = CyanPulse)
                    }
                }
            }
        }
    }
}

@Composable
fun EmptyStudioCard(
    title: String,
    hint: String,
    modifier: Modifier = Modifier
) {
    Card(
        modifier = modifier.fillMaxWidth(),
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
        border = BorderStroke(1.dp, MaterialTheme.colorScheme.outline.copy(alpha = 0.5f))
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(20.dp),
            horizontalAlignment = Alignment.CenterHorizontally
        ) {
            Image(
                painter = painterResource(id = R.drawable.img_empty_storyboard),
                contentDescription = "Empty FaceLook storyboard illustration",
                contentScale = ContentScale.Crop,
                modifier = Modifier
                    .fillMaxWidth()
                    .height(140.dp)
                    .clip(MaterialTheme.shapes.small)
            )
            Spacer(Modifier.height(14.dp))
            Row(verticalAlignment = Alignment.CenterVertically) {
                Icon(Icons.Default.Movie, contentDescription = null, tint = CyanPulse, modifier = Modifier.size(20.dp))
                Spacer(Modifier.width(8.dp))
                Text(title, style = MaterialTheme.typography.titleMedium)
            }
            Spacer(Modifier.height(6.dp))
            Text(
                text = hint,
                style = MaterialTheme.typography.bodyMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant
            )
        }
    }
}

@Composable
fun GradientSectionBanner(
    badge: String,
    title: String,
    subtitle: String,
    modifier: Modifier = Modifier
) {
    Box(
        modifier = modifier
            .fillMaxWidth()
            .clip(MaterialTheme.shapes.large)
            .background(
                Brush.linearGradient(
                    colors = listOf(
                        Color(0xFF131A2D),
                        Color(0xFF1E2952),
                        Color(0xFF0E3A4A)
                    )
                )
            )
            .padding(18.dp)
    ) {
        Column {
            StudioBadge(text = badge)
            Spacer(Modifier.height(8.dp))
            Text(
                text = title,
                style = MaterialTheme.typography.headlineSmall,
                color = Color.White
            )
            Spacer(Modifier.height(4.dp))
            Text(
                text = subtitle,
                style = MaterialTheme.typography.bodyMedium,
                color = Color(0xFFCBD5E1)
            )
        }
    }
}
