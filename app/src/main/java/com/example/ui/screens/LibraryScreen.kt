package com.example.ui.screens

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.CleaningServices
import androidx.compose.material.icons.filled.DeleteOutline
import androidx.compose.material.icons.filled.FolderZip
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.unit.dp
import com.example.data.local.ProjectEntity
import com.example.data.model.HardwareCapabilities
import com.example.ui.components.EmptyStudioCard
import com.example.ui.components.ProjectSummaryCard
import com.example.ui.theme.CyanPulse

@Composable
fun LibraryScreen(
    projects: List<ProjectEntity>,
    usedStorageBytes: Long,
    hardwareCaps: HardwareCapabilities,
    onOpenProject: (String) -> Unit,
    onDeleteProject: (String) -> Unit,
    onCleanupTemp: () -> Unit,
    modifier: Modifier = Modifier
) {
    val usedMb = usedStorageBytes / (1024f * 1024f)

    LazyColumn(
        modifier = modifier.fillMaxSize(),
        contentPadding = PaddingValues(16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp),
        horizontalAlignment = Alignment.CenterHorizontally
    ) {
        item {
            Card(
                modifier = Modifier.widthIn(max = 720.dp).fillMaxWidth(),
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
                modifier = Modifier.widthIn(max = 720.dp).fillMaxWidth()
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
                Row(
                    modifier = Modifier.widthIn(max = 720.dp).fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    ProjectSummaryCard(
                        project = project,
                        onClick = { onOpenProject(project.id) },
                        modifier = Modifier.weight(1f)
                    )
                    IconButton(
                        onClick = { onDeleteProject(project.id) },
                        modifier = Modifier.testTag("delete_project_${project.id}")
                    ) {
                        Icon(Icons.Default.DeleteOutline, contentDescription = "Delete project")
                    }
                }
            }
        }
    }
}
