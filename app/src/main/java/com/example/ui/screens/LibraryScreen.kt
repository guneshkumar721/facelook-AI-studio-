package com.example.ui.screens

import android.net.Uri
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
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
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.AutoAwesomeMosaic
import androidx.compose.material.icons.filled.CleaningServices
import androidx.compose.material.icons.filled.DeleteOutline
import androidx.compose.material.icons.filled.Download
import androidx.compose.material.icons.filled.Edit
import androidx.compose.material.icons.filled.FolderZip
import androidx.compose.material.icons.filled.PlayArrow
import androidx.compose.material.icons.filled.Share
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.unit.dp
import com.example.data.local.ProjectEntity
import com.example.data.model.HardwareCapabilities
import com.example.data.model.ProjectStatus
import com.example.ui.components.DeleteProjectConfirmDialog
import com.example.ui.components.EmptyStudioCard
import com.example.ui.components.ProjectSummaryCard
import com.example.ui.components.RenameProjectDialog
import com.example.ui.player.VideoFileActions
import com.example.ui.theme.CoralError
import com.example.ui.theme.CyanPulse
import com.example.ui.theme.ObsidianVoid

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun LibraryScreen(
    projects: List<ProjectEntity>,
    usedStorageBytes: Long,
    hardwareCaps: HardwareCapabilities,
    onOpenVideoPlayer: (String) -> Unit,
    onOpenTimeline: (String) -> Unit,
    onRenameProject: (String, String) -> Unit,
    onExportProjectMp4: (String, Uri) -> Unit,
    onDeleteProject: (String) -> Unit,
    onShowMessage: (String) -> Unit,
    onCleanupTemp: () -> Unit,
    modifier: Modifier = Modifier,
    workerConfigured: Boolean = false,
    onOpenEngineCompute: (() -> Unit)? = null
) {
    val context = LocalContext.current
    val usedMb = usedStorageBytes / (1024f * 1024f)

    var projectPendingRename by remember { mutableStateOf<ProjectEntity?>(null) }
    var projectPendingDelete by remember { mutableStateOf<ProjectEntity?>(null) }
    var projectPendingExportId by remember { mutableStateOf<String?>(null) }

    val exportLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.CreateDocument("video/mp4")
    ) { destUri ->
        val pid = projectPendingExportId
        projectPendingExportId = null
        if (destUri != null && pid != null) {
            onExportProjectMp4(pid, destUri)
        }
    }

    LazyColumn(
        modifier = modifier
            .fillMaxSize()
            .testTag("library_list"),
        contentPadding = PaddingValues(start = 16.dp, top = 16.dp, end = 16.dp, bottom = 72.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp),
        horizontalAlignment = Alignment.CenterHorizontally
    ) {
        item {
            Card(
                modifier = Modifier
                    .widthIn(max = 720.dp)
                    .fillMaxWidth(),
                colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
                border = BorderStroke(1.dp, MaterialTheme.colorScheme.outline.copy(alpha = 0.6f))
            ) {
                Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Icon(Icons.Default.FolderZip, contentDescription = null, tint = CyanPulse)
                        Spacer(Modifier.width(8.dp))
                        Text("Media Storage & Disk Monitor", style = MaterialTheme.typography.titleMedium)
                    }
                    Text(
                        text = "FaceLook Storage Used: %.2f MB • Device Free Disk: %d MB".format(usedMb, hardwareCaps.freeDiskMb),
                        style = MaterialTheme.typography.labelMedium,
                        color = CyanPulse
                    )
                    OutlinedButton(
                        onClick = onCleanupTemp,
                        modifier = Modifier.testTag("cleanup_temp_btn")
                    ) {
                        Icon(Icons.Default.CleaningServices, contentDescription = null)
                        Spacer(Modifier.width(8.dp))
                        Text("Clean Temporary Render Files")
                    }
                }
            }
        }

        item {
            Text(
                text = "Project History (${projects.size})",
                style = MaterialTheme.typography.titleLarge,
                modifier = Modifier
                    .widthIn(max = 720.dp)
                    .fillMaxWidth()
            )
        }

        if (projects.isEmpty()) {
            item {
                EmptyStudioCard(
                    title = "Project History Empty",
                    hint = "Completed and in-progress FaceLook films and exported MP4s appear here.",
                    modifier = Modifier.widthIn(max = 720.dp)
                )
            }
        } else {
            items(projects, key = { it.id }) { project ->
                val isCompletedOrHasMp4 = project.status == ProjectStatus.COMPLETED.id ||
                    !project.finalMp4Path.isNullOrBlank()

                Column(
                    modifier = Modifier
                        .widthIn(max = 720.dp)
                        .fillMaxWidth(),
                    verticalArrangement = Arrangement.spacedBy(6.dp)
                ) {
                    ProjectSummaryCard(
                        project = project,
                        onClick = {
                            if (isCompletedOrHasMp4) {
                                onOpenVideoPlayer(project.id)
                            } else {
                                onOpenTimeline(project.id)
                            }
                        },
                        workerConfigured = workerConfigured,
                        onConnectGpuClick = onOpenEngineCompute
                    )

                    FlowRow(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        verticalArrangement = Arrangement.spacedBy(6.dp)
                    ) {
                        if (isCompletedOrHasMp4) {
                            Button(
                                onClick = { onOpenVideoPlayer(project.id) },
                                colors = ButtonDefaults.buttonColors(
                                    containerColor = CyanPulse,
                                    contentColor = ObsidianVoid
                                ),
                                contentPadding = PaddingValues(horizontal = 12.dp, vertical = 6.dp),
                                modifier = Modifier
                                    .height(40.dp)
                                    .testTag("play_project_${project.id}")
                            ) {
                                Icon(Icons.Default.PlayArrow, contentDescription = null, modifier = Modifier.size(16.dp))
                                Spacer(Modifier.width(4.dp))
                                Text("Play", style = MaterialTheme.typography.labelMedium)
                            }
                        }

                        OutlinedButton(
                            onClick = { onOpenTimeline(project.id) },
                            contentPadding = PaddingValues(horizontal = 10.dp, vertical = 6.dp),
                            modifier = Modifier
                                .height(40.dp)
                                .testTag("timeline_project_${project.id}")
                        ) {
                            Icon(Icons.Default.AutoAwesomeMosaic, contentDescription = null, modifier = Modifier.size(15.dp))
                            Spacer(Modifier.width(4.dp))
                            Text("Timeline", style = MaterialTheme.typography.labelMedium)
                        }

                        OutlinedButton(
                            onClick = { projectPendingRename = project },
                            contentPadding = PaddingValues(horizontal = 10.dp, vertical = 6.dp),
                            modifier = Modifier
                                .height(40.dp)
                                .testTag("rename_project_${project.id}")
                        ) {
                            Icon(Icons.Default.Edit, contentDescription = null, modifier = Modifier.size(15.dp))
                            Spacer(Modifier.width(4.dp))
                            Text("Rename", style = MaterialTheme.typography.labelMedium)
                        }

                        if (!project.finalMp4Path.isNullOrBlank()) {
                            OutlinedButton(
                                onClick = {
                                    VideoFileActions.createShareVideoIntent(
                                        context = context,
                                        pathOrUri = project.finalMp4Path,
                                        title = project.title
                                    ).onSuccess { intent ->
                                        context.startActivity(intent)
                                    }.onFailure { err ->
                                        onShowMessage(err.message ?: "Unable to share video file.")
                                    }
                                },
                                contentPadding = PaddingValues(horizontal = 10.dp, vertical = 6.dp),
                                modifier = Modifier
                                    .height(40.dp)
                                    .testTag("share_project_${project.id}")
                            ) {
                                Icon(Icons.Default.Share, contentDescription = null, modifier = Modifier.size(15.dp))
                                Spacer(Modifier.width(4.dp))
                                Text("Share", style = MaterialTheme.typography.labelMedium)
                            }

                            OutlinedButton(
                                onClick = {
                                    projectPendingExportId = project.id
                                    exportLauncher.launch(VideoFileActions.sanitizeExportFileName(project.title))
                                },
                                contentPadding = PaddingValues(horizontal = 10.dp, vertical = 6.dp),
                                modifier = Modifier
                                    .height(40.dp)
                                    .testTag("export_project_${project.id}")
                            ) {
                                Icon(Icons.Default.Download, contentDescription = null, modifier = Modifier.size(15.dp))
                                Spacer(Modifier.width(4.dp))
                                Text("Export", style = MaterialTheme.typography.labelMedium)
                            }
                        }

                        OutlinedButton(
                            onClick = { projectPendingDelete = project },
                            border = BorderStroke(1.dp, CoralError.copy(alpha = 0.55f)),
                            contentPadding = PaddingValues(horizontal = 10.dp, vertical = 6.dp),
                            modifier = Modifier
                                .height(40.dp)
                                .testTag("delete_project_${project.id}")
                        ) {
                            Icon(Icons.Default.DeleteOutline, contentDescription = null, modifier = Modifier.size(15.dp), tint = CoralError)
                            Spacer(Modifier.width(4.dp))
                            Text("Delete", style = MaterialTheme.typography.labelMedium, color = CoralError)
                        }
                    }
                }
            }
        }
    }

    projectPendingRename?.let { target ->
        RenameProjectDialog(
            initialTitle = target.title,
            onDismiss = { projectPendingRename = null },
            onConfirm = { newTitle ->
                projectPendingRename = null
                onRenameProject(target.id, newTitle)
            }
        )
    }

    projectPendingDelete?.let { target ->
        DeleteProjectConfirmDialog(
            projectTitle = target.title,
            onDismiss = { projectPendingDelete = null },
            onConfirm = {
                projectPendingDelete = null
                onDeleteProject(target.id)
            }
        )
    }
}
