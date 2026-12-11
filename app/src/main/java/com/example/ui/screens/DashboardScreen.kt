package com.example.ui.screens

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.AutoAwesome
import androidx.compose.material.icons.filled.Image
import androidx.compose.material.icons.filled.Memory
import androidx.compose.material.icons.filled.MovieCreation
import androidx.compose.material.icons.filled.Videocam
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.dp
import com.example.R
import com.example.data.local.ProjectEntity
import com.example.data.model.HardwareCapabilities
import com.example.data.model.ProjectMode
import com.example.data.model.ProjectStatus
import com.example.ui.components.EmptyStudioCard
import com.example.ui.components.ProjectSummaryCard
import com.example.ui.components.StudioBadge
import com.example.ui.theme.AmberWarn
import com.example.ui.theme.CyanPulse
import com.example.ui.theme.EmeraldReady
import com.example.ui.theme.IndigoLuminous
import com.example.ui.theme.VioletAccent

@Composable
fun DashboardScreen(
    projects: List<ProjectEntity>,
    hardwareCaps: HardwareCapabilities,
    workerConfigured: Boolean,
    onLaunchCreate: (ProjectMode, Int) -> Unit,
    onOpenProject: (String) -> Unit,
    onOpenVideoPlayer: (String) -> Unit = onOpenProject,
    onOpenEngineLab: () -> Unit,
    onOpenEngineCompute: () -> Unit = onOpenEngineLab,
    modifier: Modifier = Modifier
) {
    LazyColumn(
        modifier = modifier.fillMaxSize().testTag("dashboard_list"),
        contentPadding = PaddingValues(16.dp),
        verticalArrangement = Arrangement.spacedBy(16.dp),
        horizontalAlignment = Alignment.CenterHorizontally
    ) {
        item {
            Box(
                modifier = Modifier
                    .widthIn(max = 720.dp)
                    .fillMaxWidth()
                    .clip(MaterialTheme.shapes.large)
            ) {
                Image(
                    painter = painterResource(id = R.drawable.img_studio_hero),
                    contentDescription = "FaceLook Vision Studio Banner",
                    contentScale = ContentScale.Crop,
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(205.dp)
                )
                Box(
                    modifier = Modifier
                        .matchParentSize()
                        .background(
                            Brush.verticalGradient(
                                listOf(
                                    Color(0x66070A14),
                                    Color(0xEE0B1020)
                                )
                            )
                        )
                )
                Column(
                    modifier = Modifier
                        .align(Alignment.BottomStart)
                        .padding(18.dp)
                ) {
                    StudioBadge(text = stringResource(R.string.hero_badge), accentColor = CyanPulse)
                    Spacer(Modifier.height(8.dp))
                    Text(
                        text = stringResource(R.string.hero_title),
                        style = MaterialTheme.typography.headlineMedium,
                        color = Color.White
                    )
                    Spacer(Modifier.height(4.dp))
                    Text(
                        text = stringResource(R.string.hero_description),
                        style = MaterialTheme.typography.bodyMedium,
                        color = Color(0xFFCBD5E1)
                    )
                }
            }
        }

        item {
            Column(modifier = Modifier.widthIn(max = 720.dp).fillMaxWidth()) {
                Text(
                    text = "Production Modes",
                    style = MaterialTheme.typography.titleLarge,
                    color = MaterialTheme.colorScheme.onBackground
                )
                Spacer(Modifier.height(10.dp))
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(10.dp)
                ) {
                    QuickModeCard(
                        title = "Text-to-Video",
                        subtitle = "FL-Text2Video",
                        icon = Icons.Default.AutoAwesome,
                        accent = CyanPulse,
                        tag = "dash_text2video_btn",
                        modifier = Modifier.weight(1f),
                        onClick = { onLaunchCreate(ProjectMode.TEXT_TO_VIDEO, 1) }
                    )
                    QuickModeCard(
                        title = "Image-to-Video",
                        subtitle = "FL-Image2Video",
                        icon = Icons.Default.Image,
                        accent = IndigoLuminous,
                        tag = "dash_image2video_btn",
                        modifier = Modifier.weight(1f),
                        onClick = { onLaunchCreate(ProjectMode.IMAGE_TO_VIDEO, 1) }
                    )
                }
                Spacer(Modifier.height(10.dp))
                QuickModeCard(
                    title = "Feature-Length Cinema Studio (Up to 180 Min / 3 Hr)",
                    subtitle = "FL-Scene Intelligence • Up to 900 scenes • Resumable >30m–180m MP4 assembly",
                    icon = Icons.Default.MovieCreation,
                    accent = VioletAccent,
                    tag = "dash_long_video_btn",
                    modifier = Modifier.fillMaxWidth(),
                    onClick = { onLaunchCreate(ProjectMode.STORY_TO_VIDEO, 60) }
                )
            }
        }

        item {
            Card(
                modifier = Modifier
                    .widthIn(max = 720.dp)
                    .fillMaxWidth()
                    .testTag("dash_hardware_card")
                    .clickable(onClick = onOpenEngineCompute),
                colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
                border = BorderStroke(1.dp, MaterialTheme.colorScheme.outline.copy(alpha = 0.7f))
            ) {
                Row(
                    modifier = Modifier.padding(16.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Box(
                        modifier = Modifier
                            .size(44.dp)
                            .clip(RoundedCornerShape(12.dp))
                            .background((if (workerConfigured) EmeraldReady else AmberWarn).copy(alpha = 0.14f)),
                        contentAlignment = Alignment.Center
                    ) {
                        Icon(
                            imageVector = Icons.Default.Memory,
                            contentDescription = null,
                            tint = if (workerConfigured) EmeraldReady else AmberWarn
                        )
                    }
                    Spacer(Modifier.width(12.dp))
                    Column(modifier = Modifier.weight(1f)) {
                        Text(
                            text = if (workerConfigured) "Compute: On-Device + Self-Hosted GPU Worker" else "Compute: On-Device CPU (Colab GPU Not Connected)",
                            style = MaterialTheme.typography.titleMedium
                        )
                        Spacer(Modifier.height(2.dp))
                        Text(
                            text = "${hardwareCaps.cpuCores} cores • ${hardwareCaps.availableRamMb} MB free RAM • ${hardwareCaps.freeDiskMb} MB free disk",
                            style = MaterialTheme.typography.labelMedium,
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                        if (!workerConfigured) {
                            Spacer(Modifier.height(4.dp))
                            Text(
                                text = "Tap here to connect free Google Colab T4 GPU for real Bollywood actors",
                                style = MaterialTheme.typography.labelSmall,
                                color = CyanPulse
                            )
                        }
                    }
                }
            }
        }

        item {
            Row(
                modifier = Modifier.widthIn(max = 720.dp).fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text(
                    text = "Recent Productions (${projects.size})",
                    style = MaterialTheme.typography.titleLarge
                )
                Icon(Icons.Default.Videocam, contentDescription = null, tint = CyanPulse)
            }
        }

        if (projects.isEmpty()) {
            item {
                EmptyStudioCard(
                    title = stringResource(R.string.empty_projects_title),
                    hint = stringResource(R.string.empty_projects_hint),
                    modifier = Modifier.widthIn(max = 720.dp)
                )
            }
        } else {
            items(projects.take(6), key = { it.id }) { project ->
                val hasMp4 = project.status == ProjectStatus.COMPLETED.id || !project.finalMp4Path.isNullOrBlank()
                ProjectSummaryCard(
                    project = project,
                    onClick = {
                        if (hasMp4) onOpenVideoPlayer(project.id) else onOpenProject(project.id)
                    },
                    workerConfigured = workerConfigured,
                    onConnectGpuClick = onOpenEngineCompute,
                    modifier = Modifier.widthIn(max = 720.dp)
                )
            }
        }
    }
}

@Composable
private fun QuickModeCard(
    title: String,
    subtitle: String,
    icon: ImageVector,
    accent: Color,
    tag: String,
    modifier: Modifier = Modifier,
    onClick: () -> Unit
) {
    Card(
        modifier = modifier
            .testTag(tag)
            .clickable(onClick = onClick),
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
        border = BorderStroke(1.dp, accent.copy(alpha = 0.35f)),
        shape = MaterialTheme.shapes.medium
    ) {
        Column(modifier = Modifier.padding(14.dp)) {
            Box(
                modifier = Modifier
                    .size(38.dp)
                    .clip(RoundedCornerShape(10.dp))
                    .background(accent.copy(alpha = 0.16f)),
                contentAlignment = Alignment.Center
            ) {
                Icon(icon, contentDescription = title, tint = accent, modifier = Modifier.size(20.dp))
            }
            Spacer(Modifier.height(10.dp))
            Text(title, style = MaterialTheme.typography.titleMedium)
            Spacer(Modifier.height(2.dp))
            Text(
                text = subtitle,
                style = MaterialTheme.typography.bodyMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant
            )
        }
    }
}
