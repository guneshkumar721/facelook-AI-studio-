package com.example.ui.screens

import android.content.Intent
import android.net.Uri
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.horizontalScroll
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
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.AddPhotoAlternate
import androidx.compose.material.icons.filled.AutoAwesome
import androidx.compose.material.icons.filled.Lock
import androidx.compose.material.icons.filled.MovieCreation
import androidx.compose.material.icons.filled.PlayArrow
import androidx.compose.material.icons.filled.Share
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Slider
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.core.content.FileProvider
import coil.compose.AsyncImage
import java.io.File
import com.example.data.model.AmbientSoundPreset
import com.example.data.model.AspectRatioPreset
import com.example.data.model.CameraMotionPreset
import com.example.data.model.ColorGradePreset
import com.example.data.model.FpsPreset
import com.example.data.model.HardwareCapabilities
import com.example.data.model.ProjectMode
import com.example.data.model.ResolutionPreset
import com.example.data.model.VisualStylePreset
import com.example.data.model.VoiceLanguage
import com.example.data.remote.WorkerHealthResponse
import com.example.data.remote.WorkerProofResponse
import com.example.engine.FlCinemaEngine
import com.example.engine.FlSceneIntelligence
import com.example.ui.components.ColabNotebookDownloadCard
import com.example.ui.components.GradientSectionBanner
import com.example.ui.components.StudioBadge
import com.example.ui.theme.AmberWarn
import com.example.ui.theme.CoralError
import com.example.ui.theme.CyanPulse
import com.example.ui.theme.EmeraldReady
import kotlin.math.ceil

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun CreateStudioScreen(
    initialMode: ProjectMode,
    initialMinutes: Int,
    hardwareCaps: HardwareCapabilities,
    workerHealth: WorkerHealthResponse?,
    photorealisticProof: WorkerProofResponse? = null,
    isBusy: Boolean,
    onRunActorProof: (String) -> Unit = {},
    onOpenProofPlayer: () -> Unit = {},
    onOpenEngineCompute: () -> Unit = {},
    onGenerateContinuousFilm: (
        title: String,
        prompt: String,
        mode: ProjectMode,
        targetMinutes: Int,
        sceneDurationSec: Int,
        resolution: ResolutionPreset,
        aspectRatio: AspectRatioPreset,
        visualStyle: VisualStylePreset,
        voiceLanguage: VoiceLanguage,
        musicMood: String,
        referenceImageUri: String?,
        cameraMotion: CameraMotionPreset?,
        fps: FpsPreset,
        colorGrade: ColorGradePreset,
        ambientSound: AmbientSoundPreset
    ) -> Unit,
    onCreateStoryboard: (
        title: String,
        prompt: String,
        mode: ProjectMode,
        targetMinutes: Int,
        sceneDurationSec: Int,
        resolution: ResolutionPreset,
        aspectRatio: AspectRatioPreset,
        visualStyle: VisualStylePreset,
        voiceLanguage: VoiceLanguage,
        musicMood: String,
        referenceImageUri: String?,
        cameraMotion: CameraMotionPreset?,
        fps: FpsPreset,
        colorGrade: ColorGradePreset,
        ambientSound: AmbientSoundPreset
    ) -> Unit,
    modifier: Modifier = Modifier
) {
    var mode by rememberSaveable { mutableStateOf(initialMode) }
    var targetMinutes by rememberSaveable { mutableIntStateOf(initialMinutes) }
    var sceneDurationSec by rememberSaveable { mutableIntStateOf(12) }
    var title by rememberSaveable { mutableStateOf("") }
    var prompt by rememberSaveable { mutableStateOf("") }
    var resolution by rememberSaveable { mutableStateOf(ResolutionPreset.SD_480) }
    var aspectRatio by rememberSaveable { mutableStateOf(AspectRatioPreset.LANDSCAPE_16_9) }
    var fps by rememberSaveable { mutableStateOf(FpsPreset.FPS_24) }
    var visualStyle by rememberSaveable { mutableStateOf(VisualStylePreset.BOLLYWOOD_LIVE_ACTION) }
    var colorGrade by rememberSaveable { mutableStateOf(ColorGradePreset.TEAL_ORANGE) }
    var voiceLanguage by rememberSaveable { mutableStateOf(VoiceLanguage.HINDI) }
    var ambientSound by rememberSaveable { mutableStateOf(AmbientSoundPreset.MOUNTAIN_WIND) }
    var musicMood by rememberSaveable { mutableStateOf("Ambient Cinema") }
    var cameraMotion by rememberSaveable { mutableStateOf(CameraMotionPreset.DOLLY_MOVEMENT) }
    var referenceImageUri by rememberSaveable { mutableStateOf<String?>(null) }
    var userPickedDuration by rememberSaveable { mutableStateOf(false) }
    var lockedNotice by remember { mutableStateOf<String?>(null) }
    val sceneIntel = remember { FlSceneIntelligence() }

    val resolutionStates = remember(hardwareCaps, workerHealth) {
        FlCinemaEngine.evaluateResolutionAvailability(hardwareCaps, workerHealth)
    }

    val photorealisticReadiness = remember(hardwareCaps, workerHealth, resolution) {
        FlCinemaEngine.evaluatePhotorealisticReadiness(hardwareCaps, workerHealth, resolution)
    }
    val requiresPhotoreal = remember(visualStyle, prompt) {
        VisualStylePreset.requiresPhotorealisticBackend(visualStyle.label, prompt)
    }

    val context = LocalContext.current
    LaunchedEffect(initialMode, initialMinutes) {
        mode = initialMode
        targetMinutes = initialMinutes
        userPickedDuration = initialMinutes > 1
        if (initialMinutes >= 180) {
            sceneDurationSec = 8
            visualStyle = VisualStylePreset.BOLLYWOOD_LIVE_ACTION
            voiceLanguage = VoiceLanguage.HINDI
            fps = FpsPreset.FPS_24
            if (title.isBlank()) {
                title = "Dil Ki Dastaan (3-Hr Bollywood)"
            }
            if (prompt.isBlank()) {
                prompt = "Photorealistic 35mm live-action Bollywood romantic action drama across rain-lit Mumbai Marine Drive and snowy Shimla hills: Indian hero and heroine with expressive natural faces, Hindi dialogue, warm cinema lighting, and smooth dolly tracking shots."
            }
        }
    }

    val photoPicker = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.PickVisualMedia()
    ) { uri: Uri? ->
        referenceImageUri = uri?.toString()
    }

    val estimatedScenes = ceil((targetMinutes * 60.0) / sceneDurationSec.toDouble()).toInt()

    LazyColumn(
        modifier = modifier.fillMaxSize().testTag("create_studio_list"),
        contentPadding = PaddingValues(16.dp),
        verticalArrangement = Arrangement.spacedBy(14.dp),
        horizontalAlignment = Alignment.CenterHorizontally
    ) {
        item {
            GradientSectionBanner(
                badge = "FL-VISION ENGINE 1.0 • PHOTOREALISTIC CINEMA & HONEST HARDWARE GATES",
                title = "Unified AI Film Studio",
                subtitle = "Photorealistic Bollywood live-action requires an online CUDA GPU Diffusion Worker (Wan2.1 / CogVideoX / trained FL-DiT 1.0). Cartoon fallback is disabled.",
                modifier = Modifier.widthIn(max = 720.dp)
            )
        }

        item {
            Column(modifier = Modifier.widthIn(max = 720.dp).fillMaxWidth()) {
                Text("Generation Mode", style = MaterialTheme.typography.titleMedium)
                Spacer(Modifier.height(6.dp))
                Row(
                    modifier = Modifier.horizontalScroll(rememberScrollState()),
                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    ProjectMode.entries.forEach { entry ->
                        FilterChip(
                            selected = mode == entry,
                            onClick = { mode = entry },
                            label = { Text(entry.label) },
                            modifier = Modifier.testTag("mode_chip_${entry.id}")
                        )
                    }
                }
            }
        }

        item {
            Card(
                modifier = Modifier.widthIn(max = 720.dp).fillMaxWidth(),
                colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
                border = BorderStroke(1.dp, MaterialTheme.colorScheme.outline.copy(alpha = 0.6f))
            ) {
                Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
                    OutlinedTextField(
                        value = title,
                        onValueChange = { title = it },
                        label = { Text("Project Title") },
                        placeholder = { Text("e.g., Dawn Over the Karakoram") },
                        singleLine = true,
                        modifier = Modifier
                            .fillMaxWidth()
                            .testTag("project_title_input")
                    )

                    OutlinedTextField(
                        value = prompt,
                        onValueChange = { updatedPrompt ->
                            prompt = updatedPrompt
                            if (!userPickedDuration) {
                                val parsed = sceneIntel.resolveRequestedTargetMinutes(updatedPrompt, 1, title)
                                if (parsed != targetMinutes) {
                                    targetMinutes = parsed
                                }
                            }
                        },
                        label = { Text("Story / Visual Prompt") },
                        placeholder = {
                            Text("Describe characters, environment, lighting, camera movement, and narrative beats...")
                        },
                        minLines = 4,
                        maxLines = 7,
                        modifier = Modifier
                            .fillMaxWidth()
                            .testTag("project_prompt_input")
                    )

                    if (mode == ProjectMode.IMAGE_TO_VIDEO || referenceImageUri != null) {
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(12.dp)
                        ) {
                            OutlinedButton(
                                onClick = {
                                    photoPicker.launch(
                                        PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)
                                    )
                                },
                                modifier = Modifier.testTag("pick_reference_image_btn")
                            ) {
                                Icon(Icons.Default.AddPhotoAlternate, contentDescription = null)
                                Spacer(Modifier.width(8.dp))
                                Text(if (referenceImageUri == null) "Upload Source Image" else "Change Image")
                            }
                            if (referenceImageUri != null) {
                                AsyncImage(
                                    model = referenceImageUri,
                                    contentDescription = "Selected Image-to-Video source frame",
                                    contentScale = ContentScale.Crop,
                                    modifier = Modifier
                                        .size(56.dp)
                                        .clip(MaterialTheme.shapes.small)
                                )
                            }
                        }
                        val isI2vNeuralReady = (workerHealth?.i2vReady ?: workerHealth?.neuralI2vReady) == true
                        Text(
                            text = when {
                                isI2vNeuralReady -> "GPU Neural I2V (${workerHealth?.i2vModel?.ifBlank { workerHealth.activeI2vEngine } ?: workerHealth?.activeI2vEngine}): Preserves your reference image while generating real temporal diffusion motion frames."
                                workerHealth?.t2vReady == true -> "Connected worker runs T2V only (${workerHealth.t2vModel.ifBlank { workerHealth.photorealisticBackend }}). Neural I2V model is not loaded — I2V stays on-device procedural (${workerHealth.activeI2vEngine} fallback)."
                                else -> "On-Device Procedural I2V (Non-Neural): Animates sky clouds, trees/foliage, water ripples, sunlight & cloth motion around the locked landmark — not simple zoom/pan. Connect a GPU Worker with an I2V model for Neural Diffusion I2V."
                            },
                            style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                            modifier = Modifier.testTag("i2v_engine_honesty_note")
                        )
                    } else {
                        OutlinedButton(
                            onClick = {
                                mode = ProjectMode.IMAGE_TO_VIDEO
                                photoPicker.launch(
                                    PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)
                                )
                            },
                            modifier = Modifier.testTag("attach_image_optional_btn")
                        ) {
                            Icon(Icons.Default.AddPhotoAlternate, contentDescription = null)
                            Spacer(Modifier.width(8.dp))
                            Text("Attach Reference Image (Optional I2V)")
                        }
                    }
                }
            }
        }

        item(key = "photorealistic_readiness_item") {
            val accent = if (photorealisticReadiness.ready) EmeraldReady else CoralError
            Card(
                modifier = Modifier
                    .widthIn(max = 720.dp)
                    .fillMaxWidth()
                    .testTag("photorealistic_readiness_card"),
                colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
                border = BorderStroke(1.dp, accent.copy(alpha = 0.6f))
            ) {
                Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    FlowRow(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        verticalArrangement = Arrangement.spacedBy(6.dp)
                    ) {
                        Text("Bollywood Live-Action Gate", style = MaterialTheme.typography.titleMedium)
                        StudioBadge(
                            text = if (photorealisticReadiness.ready) "GPU READY" else "GPU NEEDED",
                            accentColor = accent
                        )
                    }
                    Text(
                        text = if (photorealisticReadiness.ready) {
                            "Backend: ${photorealisticReadiness.activeBackend}. Ready to run a 2-second human-actor proof check before full rendering."
                        } else if (requiresPhotoreal) {
                            "2.5D/cartoon fallback is BLOCKED for live-action Bollywood mode. Missing hardware/model requirements:"
                        } else {
                            "2.5D Structural Test mode selected (non-photorealistic geometry/keyframes only). Switch to Bollywood Live-Action when GPU worker is online."
                        },
                        style = MaterialTheme.typography.bodySmall,
                        color = if (photorealisticReadiness.ready) EmeraldReady else MaterialTheme.colorScheme.onSurfaceVariant
                    )
                    if (!photorealisticReadiness.ready) {
                        photorealisticReadiness.blockers.forEach { blocker ->
                            Text(
                                text = "• $blocker",
                                style = MaterialTheme.typography.labelSmall,
                                color = AmberWarn
                            )
                        }
                        Button(
                            onClick = onOpenEngineCompute,
                            modifier = Modifier
                                .fillMaxWidth()
                                .heightIn(min = 48.dp)
                                .testTag("open_gpu_setup_from_create_btn")
                        ) {
                            Text(
                                text = "Open Colab GPU Worker Setup",
                                maxLines = 1,
                                softWrap = false,
                                overflow = TextOverflow.Ellipsis
                            )
                        }
                    }
                }
            }
        }

        if (!photorealisticReadiness.ready) {
            item(key = "colab_download_card_item") {
                ColabNotebookDownloadCard(
                    compact = true,
                    modifier = Modifier.widthIn(max = 720.dp)
                )
            }
        }

        item(key = "actor_proof_check_item") {
            Card(
                modifier = Modifier.widthIn(max = 720.dp).fillMaxWidth(),
                colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
                border = BorderStroke(1.dp, MaterialTheme.colorScheme.outline.copy(alpha = 0.6f))
            ) {
                Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    OutlinedButton(
                        onClick = { onRunActorProof(prompt) },
                        enabled = !isBusy,
                        modifier = Modifier.fillMaxWidth().testTag("run_actor_proof_btn")
                    ) {
                        Text("Run 2-Second Human-Actor Proof Check")
                    }
                    if (photorealisticProof != null) {
                        val proofColor = if (photorealisticProof.verified && photorealisticProof.isPhotorealistic) EmeraldReady else CoralError
                        val finalDur = if (photorealisticProof.finalDurationSec > 0f) photorealisticProof.finalDurationSec else photorealisticProof.durationSec
                        val gpuLabel = photorealisticProof.gpuDevice.ifBlank { "CPU / No CUDA" }
                        val modelLabel = photorealisticProof.modelName.ifBlank { photorealisticProof.backendUsed }
                        Column(
                            verticalArrangement = Arrangement.spacedBy(4.dp),
                            modifier = Modifier.fillMaxWidth().testTag("actor_proof_result_card")
                        ) {
                            Text(
                                text = "Proof Result (${photorealisticProof.verificationResult.ifBlank { if (photorealisticProof.verified) "PASSED" else "FAILED" }}): $modelLabel • ${photorealisticProof.nativeResolution}",
                                style = MaterialTheme.typography.labelSmall,
                                color = proofColor
                            )
                            Text(
                                text = "GPU: $gpuLabel • Gen Time: ${String.format("%.1f", photorealisticProof.generationDurationSec)}s • Final Clip: ${String.format("%.2f", finalDur)}s (${photorealisticProof.frameCount} frames @ ${photorealisticProof.fps.toInt()} fps)",
                                style = MaterialTheme.typography.labelSmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant
                            )
                            val localProofFile = remember(photorealisticProof.proofMp4Path) {
                                photorealisticProof.proofMp4Path.takeIf { it.isNotBlank() }?.let { File(it) }?.takeIf { it.exists() && it.length() > 32L }
                            }
                            if (localProofFile != null) {
                                Text(
                                    text = "Saved 2s Proof MP4: ${localProofFile.name} (${localProofFile.length() / 1024} KB)",
                                    style = MaterialTheme.typography.labelSmall,
                                    color = CyanPulse
                                )
                                Row(
                                    modifier = Modifier.fillMaxWidth(),
                                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                                ) {
                                    Button(
                                        onClick = onOpenProofPlayer,
                                        modifier = Modifier
                                            .weight(1f)
                                            .heightIn(min = 48.dp)
                                            .testTag("watch_actor_proof_btn")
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
                                                    localProofFile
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
                                            .testTag("share_actor_proof_btn")
                                    ) {
                                        Icon(Icons.Default.Share, contentDescription = null, modifier = Modifier.size(18.dp))
                                        Spacer(Modifier.width(6.dp))
                                        Text("Share Proof")
                                    }
                                }
                            } else if (photorealisticProof.proofMp4Path.isNotBlank()) {
                                Text(
                                    text = "MP4 Output: ${photorealisticProof.proofMp4Path}",
                                    style = MaterialTheme.typography.labelSmall,
                                    color = CyanPulse
                                )
                            }
                            Text(
                                text = photorealisticProof.message,
                                style = MaterialTheme.typography.labelSmall,
                                color = proofColor
                            )
                        }
                    }
                }
            }
        }

        item {
            Card(
                modifier = Modifier.widthIn(max = 720.dp).fillMaxWidth(),
                colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
                border = BorderStroke(1.dp, MaterialTheme.colorScheme.outline.copy(alpha = 0.6f))
            ) {
                Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
                    OutlinedButton(
                        onClick = {
                            mode = ProjectMode.STORY_TO_VIDEO
                            targetMinutes = 180
                            userPickedDuration = true
                            sceneDurationSec = 8
                            visualStyle = VisualStylePreset.BOLLYWOOD_LIVE_ACTION
                            voiceLanguage = VoiceLanguage.HINDI
                            fps = FpsPreset.FPS_24
                            colorGrade = ColorGradePreset.TEAL_ORANGE
                            if (title.isBlank()) {
                                title = "Dil Ki Dastaan (3-Hr Bollywood)"
                            }
                            if (prompt.isBlank()) {
                                prompt = "Photorealistic 35mm live-action Bollywood romantic action drama across rain-lit Mumbai Marine Drive and snowy Shimla hills: Indian hero and heroine with expressive natural faces, Hindi dialogue, warm cinema lighting, and smooth dolly tracking shots."
                            }
                        },
                        modifier = Modifier
                            .fillMaxWidth()
                            .heightIn(min = 48.dp)
                            .testTag("bollywood_3hr_preset_btn")
                    ) {
                        Icon(Icons.Default.MovieCreation, contentDescription = null, modifier = Modifier.size(18.dp))
                        Spacer(Modifier.width(8.dp))
                        Text("Load 1-Click 3-Hour Bollywood Feature Preset (180m)")
                    }
                    Text(
                        text = "Project Length: $targetMinutes min (${targetMinutes * 60}s • $estimatedScenes scenes @ ${sceneDurationSec}s • up to 180m / 3 hr)",
                        style = MaterialTheme.typography.titleMedium
                    )
                    Row(
                        modifier = Modifier.horizontalScroll(rememberScrollState()),
                        horizontalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        listOf(1, 3, 5, 10, 15, 30, 45, 60, 90, 120, 150, 180).forEach { mins ->
                            FilterChip(
                                selected = targetMinutes == mins,
                                onClick = {
                                    targetMinutes = mins
                                    userPickedDuration = true
                                },
                                label = { Text("${mins}m") },
                                modifier = Modifier.testTag("duration_chip_${mins}m")
                            )
                        }
                    }
                    Slider(
                        value = targetMinutes.toFloat(),
                        onValueChange = {
                            targetMinutes = it.toInt().coerceIn(1, 180)
                            userPickedDuration = true
                        },
                        valueRange = 1f..180f,
                        steps = 0,
                        modifier = Modifier.testTag("project_duration_slider")
                    )

                    Text(
                        text = "Scene / Window Duration: ${sceneDurationSec}s per clip (4s–30s)",
                        style = MaterialTheme.typography.bodyMedium
                    )
                    Slider(
                        value = sceneDurationSec.toFloat(),
                        onValueChange = { sceneDurationSec = it.toInt().coerceIn(4, 30) },
                        valueRange = 4f..30f,
                        steps = 25,
                        modifier = Modifier.testTag("scene_duration_slider")
                    )
                }
            }
        }

        item {
            Card(
                modifier = Modifier.widthIn(max = 720.dp).fillMaxWidth(),
                colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
                border = BorderStroke(1.dp, MaterialTheme.colorScheme.outline.copy(alpha = 0.6f))
            ) {
                Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
                    Text("Resolution (Hardware-Gated 480p–4K)", style = MaterialTheme.typography.titleMedium)
                    Row(
                        modifier = Modifier.horizontalScroll(rememberScrollState()),
                        horizontalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        resolutionStates.forEach { state ->
                            val res = state.preset
                            FilterChip(
                                selected = resolution == res,
                                onClick = {
                                    if (state.isSupported) {
                                        resolution = res
                                        lockedNotice = state.reason
                                    } else {
                                        lockedNotice = "${res.label}: ${state.reason}"
                                    }
                                },
                                leadingIcon = if (!state.isSupported) {
                                    {
                                        Icon(
                                            imageVector = Icons.Default.Lock,
                                            contentDescription = "Locked resolution",
                                            modifier = Modifier.size(16.dp)
                                        )
                                    }
                                } else null,
                                label = { Text(if (state.isSupported) res.label else "${res.id} (Locked)") },
                                modifier = Modifier.testTag("res_chip_${res.id}")
                            )
                        }
                    }
                    Text(
                        text = "On-device CPU/FL-Tiny supports 480p SD preview only. Native 720p–1080p Full HD requires an online Self-Hosted GPU Worker with trained FL-DiT 1.0 (>=12 GB VRAM). Tap any locked tier to inspect exact requirements.",
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant
                    )
                }
            }
        }

        if (!lockedNotice.isNullOrBlank()) {
            item(key = "resolution_gate_notice_item") {
                Card(
                    modifier = Modifier.widthIn(max = 720.dp).fillMaxWidth(),
                    colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceVariant),
                    border = BorderStroke(1.dp, AmberWarn.copy(alpha = 0.6f))
                ) {
                    Text(
                        text = lockedNotice!!,
                        style = MaterialTheme.typography.labelMedium,
                        color = AmberWarn,
                        modifier = Modifier.padding(12.dp).testTag("resolution_gate_notice")
                    )
                }
            }
        }

        item {
            Card(
                modifier = Modifier.widthIn(max = 720.dp).fillMaxWidth(),
                colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
                border = BorderStroke(1.dp, MaterialTheme.colorScheme.outline.copy(alpha = 0.6f))
            ) {
                Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
                    Text("Aspect Ratio & Frame Rate (FPS)", style = MaterialTheme.typography.titleMedium)
                    Row(
                        modifier = Modifier.horizontalScroll(rememberScrollState()),
                        horizontalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        AspectRatioPreset.entries.forEach { ar ->
                            FilterChip(
                                selected = aspectRatio == ar,
                                onClick = { aspectRatio = ar },
                                label = { Text(ar.label) }
                            )
                        }
                    }
                    Row(
                        modifier = Modifier.horizontalScroll(rememberScrollState()),
                        horizontalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        FpsPreset.entries.forEach { fpsOpt ->
                            FilterChip(
                                selected = fps == fpsOpt,
                                onClick = { fps = fpsOpt },
                                label = { Text(fpsOpt.label) },
                                modifier = Modifier.testTag("fps_chip_${fpsOpt.fps}")
                            )
                        }
                    }
                }
            }
        }

        item {
            Card(
                modifier = Modifier.widthIn(max = 720.dp).fillMaxWidth(),
                colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
                border = BorderStroke(1.dp, MaterialTheme.colorScheme.outline.copy(alpha = 0.6f))
            ) {
                Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
                    Text("Visual Style & Color Grading", style = MaterialTheme.typography.titleMedium)
                    Row(
                        modifier = Modifier.horizontalScroll(rememberScrollState()),
                        horizontalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        VisualStylePreset.entries.forEach { st ->
                            FilterChip(
                                selected = visualStyle == st,
                                onClick = { visualStyle = st },
                                label = { Text(st.label) },
                                modifier = Modifier.testTag("style_chip_${st.name.lowercase()}")
                            )
                        }
                    }
                    Row(
                        modifier = Modifier.horizontalScroll(rememberScrollState()),
                        horizontalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        ColorGradePreset.entries.forEach { grade ->
                            FilterChip(
                                selected = colorGrade == grade,
                                onClick = { colorGrade = grade },
                                label = { Text(grade.label) },
                                modifier = Modifier.testTag("grade_chip_${grade.id}")
                            )
                        }
                    }

                    Text("FL-Cinema Camera Controls (10 Shots)", style = MaterialTheme.typography.titleMedium)
                    Row(
                        modifier = Modifier.horizontalScroll(rememberScrollState()),
                        horizontalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        CameraMotionPreset.entries.forEach { cam ->
                            FilterChip(
                                selected = cameraMotion == cam,
                                onClick = { cameraMotion = cam },
                                label = { Text(cam.label) },
                                modifier = Modifier.testTag("camera_chip_${cam.id}")
                            )
                        }
                    }

                    Text("FL-Voice, Ambient FX & Music Bed", style = MaterialTheme.typography.titleMedium)
                    Row(
                        modifier = Modifier.horizontalScroll(rememberScrollState()),
                        horizontalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        VoiceLanguage.entries.forEach { lang ->
                            FilterChip(
                                selected = voiceLanguage == lang,
                                onClick = { voiceLanguage = lang },
                                label = { Text(lang.label) }
                            )
                        }
                    }
                    Row(
                        modifier = Modifier.horizontalScroll(rememberScrollState()),
                        horizontalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        AmbientSoundPreset.entries.forEach { amb ->
                            FilterChip(
                                selected = ambientSound == amb,
                                onClick = { ambientSound = amb },
                                label = { Text(amb.label) },
                                modifier = Modifier.testTag("ambient_chip_${amb.id}")
                            )
                        }
                    }
                    Row(
                        modifier = Modifier.horizontalScroll(rememberScrollState()),
                        horizontalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        listOf("Ambient Cinema", "Orchestral Pulse", "Calm Acoustic", "No Music").forEach { mood ->
                            FilterChip(
                                selected = musicMood == mood,
                                onClick = { musicMood = mood },
                                label = { Text(mood) }
                            )
                        }
                    }
                }
            }
        }

        item {
            Column(
                modifier = Modifier.widthIn(max = 720.dp).fillMaxWidth(),
                verticalArrangement = Arrangement.spacedBy(10.dp)
            ) {
                Button(
                    onClick = {
                        onGenerateContinuousFilm(
                            title,
                            prompt,
                            mode,
                            targetMinutes,
                            sceneDurationSec,
                            resolution,
                            aspectRatio,
                            visualStyle,
                            voiceLanguage,
                            musicMood,
                            referenceImageUri,
                            cameraMotion,
                            fps,
                            colorGrade,
                            ambientSound
                        )
                    },
                    enabled = !isBusy,
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(54.dp)
                        .testTag("generate_continuous_btn"),
                    colors = ButtonDefaults.buttonColors(containerColor = MaterialTheme.colorScheme.primary)
                ) {
                    Icon(Icons.Default.AutoAwesome, contentDescription = null)
                    Spacer(Modifier.width(8.dp))
                    Text(if (isBusy) "Starting Continuous Film..." else "Generate Continuous Film (${targetMinutes}m • ${resolution.id})")
                }

                OutlinedButton(
                    onClick = {
                        onCreateStoryboard(
                            title,
                            prompt,
                            mode,
                            targetMinutes,
                            sceneDurationSec,
                            resolution,
                            aspectRatio,
                            visualStyle,
                            voiceLanguage,
                            musicMood,
                            referenceImageUri,
                            cameraMotion,
                            fps,
                            colorGrade,
                            ambientSound
                        )
                    },
                    enabled = !isBusy,
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(48.dp)
                        .testTag("generate_storyboard_btn")
                ) {
                    Text(if (isBusy) "Preparing Plan..." else "Plan & Inspect Internal Windows ($estimatedScenes)")
                }
            }
        }
    }
}
