package com.example.ui.screens

import android.content.Intent
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.CloudUpload
import androidx.compose.material.icons.filled.Edit
import androidx.compose.material.icons.filled.GraphicEq
import androidx.compose.material.icons.filled.Movie
import androidx.compose.material.icons.filled.Pause
import androidx.compose.material.icons.filled.PlayArrow
import androidx.compose.material.icons.filled.Refresh
import androidx.compose.material.icons.filled.Share
import androidx.compose.material.icons.filled.Stop
import androidx.compose.material.icons.filled.Subtitles
import androidx.compose.material.icons.filled.Verified
import androidx.compose.material.icons.filled.Warning
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Tab
import androidx.compose.material3.TabRow
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.core.content.FileProvider
import com.example.data.local.GenerationJobEntity
import com.example.data.local.ProjectEntity
import com.example.data.local.SceneEntity
import com.example.data.model.AmbientSoundPreset
import com.example.data.model.CameraMotionPreset
import com.example.data.model.ColorGradePreset
import com.example.data.model.ExportValidationResult
import com.example.data.model.ProjectStatus
import com.example.data.model.SceneStatus
import com.example.data.model.VisualStylePreset
import com.example.data.remote.WorkerProofResponse
import com.example.engine.FlCinemaEngine
import com.example.ui.components.EmptyStudioCard
import com.example.ui.components.StatusPill
import com.example.ui.components.StudioBadge
import com.example.ui.theme.AmberWarn
import com.example.ui.theme.CoralError
import com.example.ui.theme.CyanPulse
import com.example.ui.theme.EmeraldReady
import java.io.File

@Composable
fun TimelineWorkspaceScreen(
    project: ProjectEntity?,
    scenes: List<SceneEntity>,
    jobs: List<GenerationJobEntity>,
    isBusy: Boolean,
    workerConfigured: Boolean,
    workerJobState: com.example.data.remote.WorkerJobStatusResponse?,
    lastValidation: ExportValidationResult?,
    photorealisticProof: WorkerProofResponse? = null,
    onRunActorProof: (String) -> Unit = {},
    onStartUnified: (String) -> Unit,
    onStartOrResume: (String) -> Unit,
    onPause: () -> Unit,
    onCancel: () -> Unit,
    onRegenerateScene: (String, String) -> Unit,
    onEditScene: (SceneEntity, String, String, CameraMotionPreset) -> Unit,
    onGenerateVoiceAndSubtitles: (String) -> Unit,
    onRenderFinalMp4: (String) -> Unit,
    onRunLearnedWorker: (String, Boolean) -> Unit,
    onGoCreate: () -> Unit,
    onOpenVideoPlayer: (String) -> Unit = {},
    onOpenProofPlayer: () -> Unit = {},
    onOpenEngineCompute: () -> Unit = {},
    modifier: Modifier = Modifier
) {
    if (project == null) {
        Column(
            modifier = modifier
                .fillMaxSize()
                .padding(16.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.Center
        ) {
            EmptyStudioCard(
                title = "No Active Timeline Selected",
                hint = "Create a new production or pick an existing project from Studio / Library.",
                modifier = Modifier.widthIn(max = 560.dp)
            )
            Spacer(Modifier.height(14.dp))
            Button(onClick = onGoCreate, modifier = Modifier.testTag("timeline_go_create_btn")) {
                Text("Create New Production")
            }
        }
        return
    }

    var selectedTab by remember { mutableIntStateOf(0) }
    var editingScene by remember { mutableStateOf<SceneEntity?>(null) }
    val context = LocalContext.current

    val projectJobs = remember(jobs, project.id) { jobs.filter { it.projectId == project.id } }
    val progress = if (project.totalScenes > 0) project.completedScenes.toFloat() / project.totalScenes.toFloat() else 0f

    Column(
        modifier = modifier.fillMaxSize(),
        horizontalAlignment = Alignment.CenterHorizontally
    ) {
        // Project Header & Pipeline Controls
        Card(
            modifier = Modifier
                .widthIn(max = 760.dp)
                .fillMaxWidth()
                .padding(horizontal = 16.dp, vertical = 10.dp),
            colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
            border = BorderStroke(1.dp, MaterialTheme.colorScheme.outline.copy(alpha = 0.7f))
        ) {
            Column(modifier = Modifier.padding(14.dp)) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Text(
                        text = project.title,
                        style = MaterialTheme.typography.titleLarge,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                        modifier = Modifier.weight(1f)
                    )
                    Spacer(Modifier.width(8.dp))
                    StatusPill(statusId = project.status)
                }
                Spacer(Modifier.height(6.dp))
                Text(
                    text = "${project.completedScenes}/${project.totalScenes} scenes ready • ${project.resolutionLabel} • ${project.aspectRatioLabel} • ${project.fps} FPS • ${ColorGradePreset.fromId(project.colorGrade).label}",
                    style = MaterialTheme.typography.labelMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
                Spacer(Modifier.height(8.dp))
                LinearProgressIndicator(
                    progress = { progress },
                    modifier = Modifier.fillMaxWidth().height(6.dp),
                    color = CyanPulse
                )
                Spacer(Modifier.height(10.dp))

                // Unified One-Click Pipeline Bar + Pause / Resume / Cancel
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    if (isBusy) {
                        OutlinedButton(
                            onClick = onPause,
                            modifier = Modifier.weight(1f).testTag("pause_synth_btn")
                        ) {
                            Icon(Icons.Default.Pause, contentDescription = null, modifier = Modifier.size(18.dp))
                            Spacer(Modifier.width(6.dp))
                            Text("Pause")
                        }
                        OutlinedButton(
                            onClick = onCancel,
                            modifier = Modifier.weight(1f).testTag("cancel_synth_btn")
                        ) {
                            Icon(Icons.Default.Stop, contentDescription = null, modifier = Modifier.size(18.dp))
                            Spacer(Modifier.width(6.dp))
                            Text("Cancel")
                        }
                    } else {
                        Button(
                            onClick = { onStartUnified(project.id) },
                            enabled = !isBusy,
                            modifier = Modifier.weight(1f).testTag("generate_unified_btn")
                        ) {
                            Icon(Icons.Default.PlayArrow, contentDescription = null, modifier = Modifier.size(18.dp))
                            Spacer(Modifier.width(6.dp))
                            Text(
                                when {
                                    project.status == ProjectStatus.PAUSED.id -> "Resume Continuous Film"
                                    project.status == ProjectStatus.FAILED.id -> "Retry Continuous Film"
                                    project.status == ProjectStatus.COMPLETED.id -> "Re-Run Continuous Film"
                                    else -> "Auto-Generate Film"
                                }
                            )
                        }
                    }
                }

                // Provenance Summary if generated
                if (project.finalEncodedResolution.isNotBlank()) {
                    Spacer(Modifier.height(6.dp))
                    Text(
                        text = "Provenance: Native ${project.nativeResolution.ifBlank { "unknown" }} • Upscaled: ${project.upscaledResolution.ifBlank { "none" }} • Final MP4: ${project.finalEncodedResolution}",
                        style = MaterialTheme.typography.labelSmall,
                        color = EmeraldReady,
                        modifier = Modifier.testTag("resolution_provenance_text")
                    )
                }

                Spacer(Modifier.height(8.dp))
                val requiresPhotoreal = remember(project.visualStyle, project.prompt) {
                    VisualStylePreset.requiresPhotorealisticBackend(project.visualStyle, project.prompt)
                }
                if (requiresPhotoreal) {
                    OutlinedButton(
                        onClick = { onRunActorProof(project.id) },
                        enabled = !isBusy,
                        modifier = Modifier.fillMaxWidth().testTag("timeline_actor_proof_btn")
                    ) {
                        Text("Verify 2-Second Photorealistic Actor Proof")
                    }
                    if (photorealisticProof != null) {
                        Spacer(Modifier.height(4.dp))
                        val finalDur = if (photorealisticProof.finalDurationSec > 0f) photorealisticProof.finalDurationSec else photorealisticProof.durationSec
                        Text(
                            text = "Actor Proof (${photorealisticProof.modelName.ifBlank { photorealisticProof.backendUsed }} • ${String.format("%.2f", finalDur)}s): ${photorealisticProof.message}",
                            style = MaterialTheme.typography.labelSmall,
                            color = if (photorealisticProof.verified) EmeraldReady else CoralError
                        )
                        val proofFile = remember(photorealisticProof.proofMp4Path) {
                            photorealisticProof.proofMp4Path.takeIf { it.isNotBlank() }?.let { File(it) }?.takeIf { it.exists() && it.length() > 32L }
                        }
                        if (proofFile != null) {
                            Spacer(Modifier.height(4.dp))
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.spacedBy(8.dp)
                            ) {
                                Button(
                                    onClick = onOpenProofPlayer,
                                    modifier = Modifier
                                        .weight(1f)
                                        .heightIn(min = 48.dp)
                                        .testTag("timeline_watch_proof_btn")
                                ) {
                                    Icon(Icons.Default.PlayArrow, contentDescription = null, modifier = Modifier.size(18.dp))
                                    Spacer(Modifier.width(6.dp))
                                    Text("Watch 2s Proof MP4")
                                }
                                OutlinedButton(
                                    onClick = {
                                        runCatching {
                                            val uri = FileProvider.getUriForFile(
                                                context,
                                                "${context.packageName}.fileprovider",
                                                proofFile
                                            )
                                            val shareIntent = Intent(Intent.ACTION_SEND).apply {
                                                type = "video/mp4"
                                                putExtra(Intent.EXTRA_STREAM, uri)
                                                addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                                            }
                                            context.startActivity(Intent.createChooser(shareIntent, "Share 2-Second Bollywood Proof"))
                                        }
                                    },
                                    modifier = Modifier
                                        .weight(1f)
                                        .heightIn(min = 48.dp)
                                        .testTag("timeline_share_proof_btn")
                                ) {
                                    Icon(Icons.Default.Share, contentDescription = null, modifier = Modifier.size(18.dp))
                                    Spacer(Modifier.width(6.dp))
                                    Text("Share Proof")
                                }
                            }
                        } else if (photorealisticProof.proofMp4Path.isNotBlank()) {
                            Text(
                                text = "Proof MP4: ${photorealisticProof.proofMp4Path}",
                                style = MaterialTheme.typography.labelSmall,
                                color = CyanPulse
                            )
                        }
                    }
                    Spacer(Modifier.height(6.dp))
                }
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    OutlinedButton(
                        onClick = { onStartOrResume(project.id) },
                        enabled = !isBusy,
                        modifier = Modifier.weight(1f).testTag("synthesize_scenes_btn")
                    ) {
                        Icon(Icons.Default.PlayArrow, contentDescription = null, modifier = Modifier.size(18.dp))
                        Spacer(Modifier.width(6.dp))
                        Text(
                            when {
                                requiresPhotoreal -> "Step: FL-Tiny (Blocked)"
                                project.completedScenes > 0 && project.completedScenes < project.totalScenes -> "Resume Windows"
                                else -> "Step: FL-Tiny"
                            }
                        )
                    }
                    OutlinedButton(
                        onClick = { onRenderFinalMp4(project.id) },
                        enabled = !isBusy && project.completedScenes == project.totalScenes && project.totalScenes > 0,
                        modifier = Modifier.weight(1f).testTag("render_mp4_btn")
                    ) {
                        Icon(Icons.Default.Movie, contentDescription = null, modifier = Modifier.size(18.dp))
                        Spacer(Modifier.width(6.dp))
                        Text("Step: Render MP4")
                    }
                }

                // Clear Error Diagnostics Panel
                val activeError = project.errorMessage?.takeIf { it.isNotBlank() }
                    ?: workerJobState?.errorMessage?.takeIf { it.isNotBlank() }
                if (activeError != null) {
                    Spacer(Modifier.height(8.dp))
                    Card(
                        colors = CardDefaults.cardColors(containerColor = CoralError.copy(alpha = 0.12f)),
                        border = BorderStroke(1.dp, CoralError.copy(alpha = 0.5f)),
                        modifier = Modifier
                            .fillMaxWidth()
                            .semantics(mergeDescendants = true) {}
                            .testTag("error_diagnostics_card")
                    ) {
                        Column(
                            modifier = Modifier.padding(10.dp),
                            verticalArrangement = Arrangement.spacedBy(8.dp)
                        ) {
                            Row(
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(8.dp)
                            ) {
                                Icon(Icons.Default.Warning, contentDescription = null, tint = CoralError, modifier = Modifier.size(18.dp))
                                Text(
                                    text = activeError,
                                    style = MaterialTheme.typography.labelMedium,
                                    color = CoralError,
                                    maxLines = 5,
                                    overflow = TextOverflow.Ellipsis
                                )
                            }
                            if (!workerConfigured && (
                                    activeError.contains("Anti-Cartoon Guard", ignoreCase = true) ||
                                        activeError.contains("GPU", ignoreCase = true) ||
                                        activeError.contains("FL-DiT", ignoreCase = true)
                                    )
                            ) {
                                OutlinedButton(
                                    onClick = onOpenEngineCompute,
                                    border = BorderStroke(1.dp, CyanPulse.copy(alpha = 0.7f)),
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .heightIn(min = 48.dp)
                                        .testTag("timeline_connect_gpu_btn")
                                ) {
                                    Text("Open Colab GPU Worker Setup", color = CyanPulse)
                                }
                            }
                        }
                    }
                }
                if (workerConfigured) {
                    Spacer(Modifier.height(6.dp))
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxWidth()) {
                        Button(
                            onClick = { onRunLearnedWorker(project.id, false) },
                            enabled = !isBusy,
                            modifier = Modifier.weight(1f).testTag("run_learned_worker_btn")
                        ) {
                            Icon(Icons.Default.CloudUpload, contentDescription = null, modifier = Modifier.size(18.dp))
                            Spacer(Modifier.width(6.dp))
                            Text("Run Neural Worker")
                        }
                        if (workerJobState?.status == "failed") {
                            OutlinedButton(
                                onClick = { onRunLearnedWorker(project.id, true) },
                                enabled = !isBusy,
                                modifier = Modifier.testTag("retry_worker_job_btn")
                            ) {
                                Icon(Icons.Default.Refresh, contentDescription = null, modifier = Modifier.size(18.dp))
                                Spacer(Modifier.width(4.dp))
                                Text("Retry")
                            }
                        }
                    }
                    workerJobState?.let { st ->
                        Spacer(Modifier.height(4.dp))
                        Text(
                            text = "Worker Job ${st.jobId}: ${st.status} (${st.stageLabel.ifBlank { "${st.completedScenes}/${st.totalScenes}" }}) • Model: ${st.modelCheckpoint}",
                            style = MaterialTheme.typography.labelSmall,
                            color = if (st.status == "failed") CoralError else CyanPulse
                        )
                    }
                }
            }
        }

        TabRow(selectedTabIndex = selectedTab, modifier = Modifier.widthIn(max = 760.dp)) {
            Tab(selected = selectedTab == 0, onClick = { selectedTab = 0 }, text = { Text("Storyboard (${scenes.size})") })
            Tab(selected = selectedTab == 1, onClick = { selectedTab = 1 }, text = { Text("Voice & SRT") })
            Tab(selected = selectedTab == 2, onClick = { selectedTab = 2 }, text = { Text("Render & Export") })
        }

        when (selectedTab) {
            0 -> {
                LazyColumn(
                    modifier = Modifier.fillMaxSize(),
                    contentPadding = PaddingValues(16.dp),
                    verticalArrangement = Arrangement.spacedBy(10.dp),
                    horizontalAlignment = Alignment.CenterHorizontally
                ) {
                    item {
                        Card(
                            modifier = Modifier.widthIn(max = 720.dp).fillMaxWidth(),
                            colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.5f))
                        ) {
                            Column(modifier = Modifier.padding(12.dp)) {
                                Text("Character & Visual Continuity Bible", style = MaterialTheme.typography.labelLarge, color = CyanPulse)
                                Spacer(Modifier.height(4.dp))
                                Text(project.characterBible, style = MaterialTheme.typography.labelMedium)
                            }
                        }
                    }
                    items(scenes, key = { it.id }) { scene ->
                        SceneCard(
                            scene = scene,
                            isBusy = isBusy,
                            onEdit = { editingScene = scene },
                            onRegenerate = { onRegenerateScene(project.id, scene.id) },
                            modifier = Modifier.widthIn(max = 720.dp)
                        )
                    }
                }
            }
            1 -> {
                val srtPreview = remember(project.srtPath, project.updatedAt) {
                    project.srtPath?.let { path ->
                        File(path).takeIf { it.exists() }?.readText()?.take(2400)
                    }
                }
                LazyColumn(
                    modifier = Modifier.fillMaxSize(),
                    contentPadding = PaddingValues(16.dp),
                    verticalArrangement = Arrangement.spacedBy(12.dp),
                    horizontalAlignment = Alignment.CenterHorizontally
                ) {
                    item {
                        Card(
                            modifier = Modifier.widthIn(max = 720.dp).fillMaxWidth(),
                            colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface)
                        ) {
                            Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                                Row(verticalAlignment = Alignment.CenterVertically) {
                                    Icon(Icons.Default.GraphicEq, contentDescription = null, tint = CyanPulse)
                                    Spacer(Modifier.width(8.dp))
                                    Text("FL-Voice & Subtitle Studio", style = MaterialTheme.typography.titleMedium)
                                }
                                Text(
                                    text = "Voice: ${project.voiceLanguage.uppercase()} • Ambient: ${AmbientSoundPreset.fromId(project.ambientSound).label} • Music: ${project.musicMood}",
                                    style = MaterialTheme.typography.bodyMedium,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant
                                )
                                Button(
                                    onClick = { onGenerateVoiceAndSubtitles(project.id) },
                                    enabled = !isBusy,
                                    modifier = Modifier.fillMaxWidth().testTag("generate_voice_srt_btn")
                                ) {
                                    Icon(Icons.Default.Subtitles, contentDescription = null)
                                    Spacer(Modifier.width(8.dp))
                                    Text("Generate Voice WAV & Synced SRT")
                                }
                                if (!project.voiceAudioPath.isNullOrBlank()) {
                                    val wavExists = File(project.voiceAudioPath).exists()
                                    StudioBadge(
                                        text = if (wavExists) "WAV Ready (${File(project.voiceAudioPath).length() / 1024} KB)" else "WAV Missing",
                                        accentColor = if (wavExists) EmeraldReady else AmberWarn
                                    )
                                }
                            }
                        }
                    }
                    item {
                        Card(
                            modifier = Modifier.widthIn(max = 720.dp).fillMaxWidth(),
                            colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface)
                        ) {
                            Column(modifier = Modifier.padding(16.dp)) {
                                Text("SRT Subtitle Preview", style = MaterialTheme.typography.titleMedium)
                                Spacer(Modifier.height(8.dp))
                                Text(
                                    text = srtPreview ?: "Generate SRT above to inspect synchronized timecodes.",
                                    style = MaterialTheme.typography.labelMedium,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant
                                )
                            }
                        }
                    }
                }
            }
            2 -> {
                val mp4File = project.finalMp4Path?.let { File(it) }?.takeIf { it.exists() }
                LazyColumn(
                    modifier = Modifier.fillMaxSize(),
                    contentPadding = PaddingValues(16.dp),
                    verticalArrangement = Arrangement.spacedBy(12.dp),
                    horizontalAlignment = Alignment.CenterHorizontally
                ) {
                    item {
                        Card(
                            modifier = Modifier.widthIn(max = 720.dp).fillMaxWidth(),
                            colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
                            border = BorderStroke(1.dp, (if (mp4File != null) EmeraldReady else MaterialTheme.colorScheme.outline).copy(alpha = 0.6f))
                        ) {
                            Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                                Row(verticalAlignment = Alignment.CenterVertically) {
                                    Icon(
                                        imageVector = Icons.Default.Verified,
                                        contentDescription = null,
                                        tint = if (mp4File != null) EmeraldReady else AmberWarn
                                    )
                                    Spacer(Modifier.width(8.dp))
                                    Text("FL-Render MP4 Validation & Export", style = MaterialTheme.typography.titleMedium)
                                }
                                if (mp4File != null) {
                                    Text(
                                        text = "Exported: ${mp4File.name} (${mp4File.length() / 1024} KB)",
                                        style = MaterialTheme.typography.labelMedium,
                                        color = EmeraldReady
                                    )
                                    Button(
                                        onClick = { onOpenVideoPlayer(project.id) },
                                        modifier = Modifier.fillMaxWidth().testTag("in_app_preview_btn")
                                    ) {
                                        Icon(Icons.Default.PlayArrow, contentDescription = null)
                                        Spacer(Modifier.width(6.dp))
                                        Text("Open in Cinema Video Player")
                                    }

                                    if (lastValidation != null) {
                                        Text(
                                            text = "Container: ${if (lastValidation.hasValidMp4Container) "Valid ISO-BMFF" else "Invalid"} • Video Track: ${lastValidation.hasVideoTrack} • ${lastValidation.durationMs} ms",
                                            style = MaterialTheme.typography.labelMedium
                                        )
                                    }
                                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxWidth()) {
                                        Button(
                                            onClick = {
                                                val uri = FileProvider.getUriForFile(
                                                    context,
                                                    "${context.packageName}.fileprovider",
                                                    mp4File
                                                )
                                                val shareIntent = Intent(Intent.ACTION_SEND).apply {
                                                    type = "video/mp4"
                                                    putExtra(Intent.EXTRA_STREAM, uri)
                                                    addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                                                }
                                                context.startActivity(Intent.createChooser(shareIntent, "Share FaceLook MP4"))
                                            },
                                            modifier = Modifier.weight(1f).testTag("share_mp4_btn")
                                        ) {
                                            Icon(Icons.Default.Share, contentDescription = null)
                                            Spacer(Modifier.width(6.dp))
                                            Text("Share / Save MP4")
                                        }
                                        OutlinedButton(
                                            onClick = {
                                                val uri = FileProvider.getUriForFile(
                                                    context,
                                                    "${context.packageName}.fileprovider",
                                                    mp4File
                                                )
                                                val playIntent = Intent(Intent.ACTION_VIEW).apply {
                                                    setDataAndType(uri, "video/mp4")
                                                    addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                                                }
                                                runCatching { context.startActivity(playIntent) }
                                            },
                                            modifier = Modifier.weight(1f).testTag("open_mp4_btn")
                                        ) {
                                            Icon(Icons.Default.PlayArrow, contentDescription = null)
                                            Spacer(Modifier.width(6.dp))
                                            Text("External Player")
                                        }
                                    }
                                } else {
                                    Text(
                                        text = "Tap Auto-Generate Film above to run the continuous pipeline automatically, or step through scenes and Render MP4 manually.",
                                        style = MaterialTheme.typography.bodyMedium,
                                        color = MaterialTheme.colorScheme.onSurfaceVariant
                                    )
                                }
                            }
                        }
                    }

                    val activeQc = lastValidation?.qcReport ?: FlCinemaEngine.fromJson(project.qcReportJson)
                    if (activeQc != null) {
                        item {
                            Card(
                                modifier = Modifier.widthIn(max = 720.dp).fillMaxWidth().testTag("qc_report_card"),
                                colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
                                border = BorderStroke(
                                    1.dp,
                                    (if (activeQc.passed) EmeraldReady else AmberWarn).copy(alpha = 0.65f)
                                )
                            ) {
                                Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                                    Row(
                                        modifier = Modifier.fillMaxWidth(),
                                        horizontalArrangement = Arrangement.SpaceBetween,
                                        verticalAlignment = Alignment.CenterVertically
                                    ) {
                                        Text("FL-Cinema Quality Control Report", style = MaterialTheme.typography.titleMedium)
                                        StudioBadge(
                                            text = if (activeQc.passed) "QC PASSED" else "QC WARNING",
                                            accentColor = if (activeQc.passed) EmeraldReady else AmberWarn
                                        )
                                    }
                                    val engineLabel = when (activeQc.engineKind) {
                                        "neural_photorealistic_gpu" -> "Photorealistic Live-Action GPU Diffusion (Wan2.1 / CogVideoX)"
                                        "neural_diffusers_gpu" -> "Neural Diffusion GPU Worker (Diffusers I2V)"
                                        "neural_dit_gpu" -> "Neural FL-DiT 1.0 GPU Worker"
                                        "neural_micronet_cpu" -> "Neural FL-MicroNet 1.0 CPU Prototype (32x32)"
                                        else -> "Procedural 2.5D Spatio-Temporal Test (Non-Neural)"
                                    }
                                    Text(
                                        text = "Engine: $engineLabel",
                                        style = MaterialTheme.typography.labelMedium,
                                        color = CyanPulse
                                    )
                                    Text(
                                        text = "Codec: ${activeQc.codec} • Output: ${activeQc.width}x${activeQc.height} @ ${activeQc.fps.toInt()} FPS • Frames: ${activeQc.frameCount} (${activeQc.durationSec}s)",
                                        style = MaterialTheme.typography.labelMedium,
                                        color = CyanPulse
                                    )
                                    Text(
                                        text = "Synthesis: ${if (activeQc.isUpscaledOutput) "Upscaled Preview" else "Native Synthesis"} (Model native: ${activeQc.nativeModelResolution})",
                                        style = MaterialTheme.typography.labelMedium,
                                        color = if (activeQc.isUpscaledOutput) AmberWarn else EmeraldReady
                                    )
                                    Text(
                                        text = "Duplicate Frames: ${activeQc.duplicateFrameCount} (${String.format("%.1f", activeQc.duplicateFrameRatio * 100f)}%) • Flicker: ${activeQc.flickerScore} • Smoothness PSNR: ${activeQc.temporalSmoothnessPsnr} dB",
                                        style = MaterialTheme.typography.bodySmall
                                    )
                                    Text(
                                        text = "Non-Affine Motion: ${String.format("%.3f", activeQc.nonAffineMotionScore)} • Mean Frame Delta: ${String.format("%.4f", activeQc.meanFrameDelta)} • Identity Continuity: ${String.format("%.2f", activeQc.subjectIdentityScore)}",
                                        style = MaterialTheme.typography.bodySmall
                                    )
                                    Text(
                                        text = "Audio Present: ${activeQc.audioPresent} (Sync Δ ${activeQc.audioSyncDeltaMs} ms) • Discontinuities: ${activeQc.sceneDiscontinuityCount}",
                                        style = MaterialTheme.typography.bodySmall
                                    )
                                    activeQc.findings.forEach { note ->
                                        Text(
                                            text = "• $note",
                                            style = MaterialTheme.typography.labelSmall,
                                            color = MaterialTheme.colorScheme.onSurfaceVariant
                                        )
                                    }
                                }
                            }
                        }
                    }

                    item {
                        Text(
                            text = "Render Queue & Job Logs (${projectJobs.size})",
                            style = MaterialTheme.typography.titleMedium,
                            modifier = Modifier.widthIn(max = 720.dp).fillMaxWidth()
                        )
                    }
                    items(projectJobs, key = { it.id }) { job ->
                        val isFailedJob = job.status == "failed" || job.status == "running_with_errors"
                        Card(
                            modifier = Modifier.widthIn(max = 720.dp).fillMaxWidth(),
                            colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
                            border = if (isFailedJob) BorderStroke(1.dp, CoralError.copy(alpha = 0.55f)) else null
                        ) {
                            Column(modifier = Modifier.padding(12.dp)) {
                                Row(
                                    modifier = Modifier.fillMaxWidth(),
                                    horizontalArrangement = Arrangement.SpaceBetween
                                ) {
                                    Text("${job.jobType.uppercase()} • ${job.computeTarget}", style = MaterialTheme.typography.labelLarge)
                                    StudioBadge(
                                        text = job.status,
                                        accentColor = if (isFailedJob) CoralError else CyanPulse
                                    )
                                }
                                Spacer(Modifier.height(4.dp))
                                Text(
                                    text = job.logMessage,
                                    style = MaterialTheme.typography.bodyMedium,
                                    color = if (isFailedJob) CoralError else MaterialTheme.colorScheme.onSurfaceVariant
                                )
                            }
                        }
                    }
                }
            }
        }
    }

    editingScene?.let { scene ->
        EditSceneDialog(
            scene = scene,
            onDismiss = { editingScene = null },
            onSave = { p, s, cam ->
                onEditScene(scene, p, s, cam)
                editingScene = null
            }
        )
    }
}

@Composable
private fun SceneCard(
    scene: SceneEntity,
    isBusy: Boolean,
    onEdit: () -> Unit,
    onRegenerate: () -> Unit,
    modifier: Modifier = Modifier
) {
    val scStatus = SceneStatus.fromId(scene.status)
    val badgeColor = when (scStatus) {
        SceneStatus.COMPLETED -> EmeraldReady
        SceneStatus.RUNNING -> CyanPulse
        SceneStatus.FAILED -> CoralError
        SceneStatus.PENDING -> AmberWarn
    }
    Card(
        modifier = modifier.fillMaxWidth().testTag("scene_card_${scene.sceneIndex}"),
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
        border = BorderStroke(1.dp, MaterialTheme.colorScheme.outline.copy(alpha = 0.6f))
    ) {
        Column(modifier = Modifier.padding(14.dp)) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text(scene.title, style = MaterialTheme.typography.titleMedium, modifier = Modifier.weight(1f))
                StudioBadge(text = "${scene.durationSec}s • ${scStatus.label}", accentColor = badgeColor)
            }
            Spacer(Modifier.height(6.dp))
            Text(scene.visualPrompt, style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
            if (!scene.lastError.isNullOrBlank()) {
                Spacer(Modifier.height(4.dp))
                Text("Error: ${scene.lastError}", style = MaterialTheme.typography.labelMedium, color = CoralError)
            }
            Spacer(Modifier.height(8.dp))
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text(
                    text = "Camera: ${CameraMotionPreset.fromId(scene.cameraMotion).label} • ${scene.transitionIn}",
                    style = MaterialTheme.typography.labelMedium,
                    color = CyanPulse
                )
                Row {
                    IconButton(onClick = onEdit, modifier = Modifier.testTag("edit_scene_${scene.sceneIndex}")) {
                        Icon(Icons.Default.Edit, contentDescription = "Edit scene")
                    }
                    IconButton(
                        onClick = onRegenerate,
                        enabled = !isBusy,
                        modifier = Modifier.testTag("regen_scene_${scene.sceneIndex}")
                    ) {
                        Icon(Icons.Default.Refresh, contentDescription = "Regenerate scene")
                    }
                }
            }
        }
    }
}

@Composable
private fun EditSceneDialog(
    scene: SceneEntity,
    onDismiss: () -> Unit,
    onSave: (String, String, CameraMotionPreset) -> Unit
) {
    var promptText by remember(scene) { mutableStateOf(scene.visualPrompt) }
    var subtitleText by remember(scene) { mutableStateOf(scene.subtitleText) }
    var camera by remember(scene) { mutableStateOf(CameraMotionPreset.fromId(scene.cameraMotion)) }

    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text("Edit ${scene.title}") },
        text = {
            Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
                OutlinedTextField(
                    value = promptText,
                    onValueChange = { promptText = it },
                    label = { Text("Visual Prompt") },
                    minLines = 3
                )
                OutlinedTextField(
                    value = subtitleText,
                    onValueChange = { subtitleText = it },
                    label = { Text("Voice / Subtitle Line") },
                    minLines = 2
                )
                Row(
                    modifier = Modifier.horizontalScroll(rememberScrollState()),
                    horizontalArrangement = Arrangement.spacedBy(6.dp)
                ) {
                    CameraMotionPreset.entries.forEach { c ->
                        OutlinedButton(onClick = { camera = c }) {
                            Text(c.label)
                        }
                    }
                }
            }
        },
        confirmButton = {
            Button(onClick = { onSave(promptText, subtitleText, camera) }) {
                Text("Save")
            }
        },
        dismissButton = {
            TextButton(onClick = onDismiss) {
                Text("Cancel")
            }
        }
    )
}
