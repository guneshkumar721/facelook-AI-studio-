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
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.CloudDone
import androidx.compose.material.icons.filled.Memory
import androidx.compose.material.icons.filled.ModelTraining
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Switch
import androidx.compose.material3.Tab
import androidx.compose.material3.TabRow
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.input.PasswordVisualTransformation
import androidx.compose.ui.unit.dp
import com.example.data.local.ModelVersionEntity
import com.example.data.local.TrainingJobEntity
import com.example.data.model.HardwareCapabilities
import com.example.data.preferences.StudioSettings
import com.example.data.remote.WorkerHealthResponse
import com.example.engine.compute.ComputeExecutionProfile
import com.example.engine.compute.ComputeTaskTelemetry
import com.example.engine.compute.CooperativeWorkloadResult
import com.example.engine.compute.LocalQuantizedModelInfo
import com.example.engine.compute.ModelInferenceComparisonResult
import com.example.engine.diagnostic.HardwareBenchmarkReport
import com.example.ui.components.ColabNotebookDownloadCard
import com.example.ui.components.GradientSectionBanner
import com.example.ui.components.HardwareBenchmarkCard
import com.example.ui.components.MobileComputeDashboardCard
import com.example.ui.components.StudioBadge
import com.example.ui.theme.AmberWarn
import com.example.ui.theme.CoralError
import com.example.ui.theme.CyanPulse
import com.example.ui.theme.EmeraldReady

@Composable
fun EngineLabScreen(
    models: List<ModelVersionEntity>,
    trainingJobs: List<TrainingJobEntity>,
    hardwareCaps: HardwareCapabilities,
    settings: StudioSettings,
    workerHealth: WorkerHealthResponse?,
    isBusy: Boolean,
    onQueueTrainingJob: (String, Int, Int) -> Unit,
    onSaveWorkerSettings: (String, String) -> Unit,
    onTestWorkerConnection: () -> Unit,
    onRefreshHardware: () -> Unit,
    onToggleDarkTheme: (Boolean) -> Unit,
    modifier: Modifier = Modifier,
    selectedTab: Int = 0,
    onSelectTab: ((Int) -> Unit)? = null,
    hardwareBenchmarkReport: HardwareBenchmarkReport? = null,
    isBenchmarkRunning: Boolean = false,
    benchmarkProgress: String? = null,
    onRunMobileGpuBenchmark: () -> Unit = {},
    onShowMessage: (String) -> Unit = {},
    mobileComputeTelemetry: ComputeTaskTelemetry = ComputeTaskTelemetry(),
    mobileComputeProfile: ComputeExecutionProfile = ComputeExecutionProfile(),
    localQuantizedModels: List<LocalQuantizedModelInfo> = emptyList(),
    lastCooperativeResult: CooperativeWorkloadResult? = null,
    lastInferenceComparison: ModelInferenceComparisonResult? = null,
    onToggleAutoCompute: (Boolean) -> Unit = {},
    onToggleSafeMode: (Boolean) -> Unit = {},
    onRunLocalAiInference: (String) -> Unit = {},
    onStopMobileComputeTask: () -> Unit = {},
    onImportLocalModelUri: (android.net.Uri) -> Unit = {},
    onPairWithCode: (String, String) -> Unit = { _, _ -> },
    onRotateWorkerToken: () -> Unit = {},
    workerConnectionError: String? = null,
    onSaveAndTestWorkerConnection: (String, String) -> Unit = { url, tok ->
        onSaveWorkerSettings(url, tok)
        onTestWorkerConnection()
    },
    onRefreshWorkerHealth: () -> Unit = {}
) {
    var activeTab by remember { mutableIntStateOf(selectedTab) }
    LaunchedEffect(selectedTab) {
        activeTab = selectedTab
    }
    LaunchedEffect(activeTab, workerHealth, settings.workerBaseUrl, settings.workerToken) {
        if (activeTab == 2 && workerHealth == null && settings.workerBaseUrl.isNotBlank() && settings.workerToken.isNotBlank()) {
            onRefreshWorkerHealth()
        }
    }
    fun selectTab(index: Int) {
        activeTab = index
        onSelectTab?.invoke(index)
    }

    Column(modifier = modifier.fillMaxSize(), horizontalAlignment = Alignment.CenterHorizontally) {
        TabRow(selectedTabIndex = activeTab, modifier = Modifier.widthIn(max = 760.dp)) {
            Tab(selected = activeTab == 0, onClick = { selectTab(0) }, text = { Text("Models") })
            Tab(selected = activeTab == 1, onClick = { selectTab(1) }, text = { Text("Training") })
            Tab(selected = activeTab == 2, onClick = { selectTab(2) }, text = { Text("Compute & Settings") })
        }

        when (activeTab) {
            0 -> {
                LazyColumn(
                    modifier = Modifier.fillMaxSize(),
                    contentPadding = PaddingValues(16.dp),
                    verticalArrangement = Arrangement.spacedBy(12.dp),
                    horizontalAlignment = Alignment.CenterHorizontally
                ) {
                    item {
                        GradientSectionBanner(
                            badge = "FL-VISION ENGINE 1.0 • MODEL REGISTRY",
                            title = "Model Ownership & Status",
                            subtitle = "Transparently tracks FaceLook-owned architectures vs baseline runtime synthesizers. Untrained weights are never marked production-ready.",
                            modifier = Modifier.widthIn(max = 720.dp)
                        )
                    }
                    items(models, key = { it.id }) { m ->
                        Card(
                            modifier = Modifier.widthIn(max = 720.dp).fillMaxWidth(),
                            colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
                            border = BorderStroke(1.dp, MaterialTheme.colorScheme.outline.copy(alpha = 0.6f))
                        ) {
                            Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                                Row(
                                    modifier = Modifier.fillMaxWidth(),
                                    horizontalArrangement = Arrangement.SpaceBetween,
                                    verticalAlignment = Alignment.CenterVertically
                                ) {
                                    Text("${m.name} v${m.version}", style = MaterialTheme.typography.titleMedium)
                                    StudioBadge(
                                        text = if (m.isTrained) "Ready" else "Untrained",
                                        accentColor = if (m.isTrained) EmeraldReady else AmberWarn
                                    )
                                }
                                Text(m.architecture, style = MaterialTheme.typography.labelMedium, color = CyanPulse)
                                Text(
                                    text = "Ownership: ${m.ownership} (${m.licenseSpdx}) • Quantization: ${m.quantization}",
                                    style = MaterialTheme.typography.labelMedium,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant
                                )
                                Text(m.notes, style = MaterialTheme.typography.bodyMedium)
                            }
                        }
                    }
                }
            }
            1 -> {
                var datasetName by remember { mutableStateOf("OpenVid-Custom-Subset") }
                var sampleCount by remember { mutableStateOf("250") }
                var epochs by remember { mutableStateOf("10") }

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
                                    Icon(Icons.Default.ModelTraining, contentDescription = null, tint = CyanPulse)
                                    Spacer(Modifier.width(8.dp))
                                    Text("FL-DiT 1.0 Training Plan Builder", style = MaterialTheme.typography.titleMedium)
                                }
                                Text(
                                    text = "Prepare dataset manifests with `fl_vision.data.dataset_tools` and execute rectified-flow training on your own GPU host.",
                                    style = MaterialTheme.typography.bodyMedium,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant
                                )
                                OutlinedTextField(
                                    value = datasetName,
                                    onValueChange = { datasetName = it },
                                    label = { Text("Dataset Name") },
                                    singleLine = true,
                                    modifier = Modifier.fillMaxWidth()
                                )
                                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                                    OutlinedTextField(
                                        value = sampleCount,
                                        onValueChange = { sampleCount = it.filter { ch -> ch.isDigit() } },
                                        label = { Text("Clips") },
                                        singleLine = true,
                                        modifier = Modifier.weight(1f)
                                    )
                                    OutlinedTextField(
                                        value = epochs,
                                        onValueChange = { epochs = it.filter { ch -> ch.isDigit() } },
                                        label = { Text("Epochs") },
                                        singleLine = true,
                                        modifier = Modifier.weight(1f)
                                    )
                                }
                                Button(
                                    onClick = {
                                        onQueueTrainingJob(
                                            datasetName,
                                            sampleCount.toIntOrNull() ?: 100,
                                            epochs.toIntOrNull() ?: 10
                                        )
                                    },
                                    modifier = Modifier.fillMaxWidth().testTag("queue_training_job_btn")
                                ) {
                                    Text("Register Dataset Training Plan")
                                }
                            }
                        }
                    }
                    items(trainingJobs, key = { it.id }) { job ->
                        Card(
                            modifier = Modifier.widthIn(max = 720.dp).fillMaxWidth(),
                            colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface)
                        ) {
                            Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                                Row(
                                    modifier = Modifier.fillMaxWidth(),
                                    horizontalArrangement = Arrangement.SpaceBetween
                                ) {
                                    Text(job.datasetName, style = MaterialTheme.typography.titleMedium)
                                    StudioBadge(text = job.status, accentColor = AmberWarn)
                                }
                                Text(
                                    text = "${job.sampleCount} clips • ${job.completedEpochs}/${job.targetEpochs} epochs • Target: ${job.targetModelVersion}",
                                    style = MaterialTheme.typography.labelMedium,
                                    color = CyanPulse
                                )
                                Text(job.notes, style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
                            }
                        }
                    }
                }
            }
            2 -> {
                var workerUrl by remember { mutableStateOf(settings.workerBaseUrl) }
                var workerToken by remember { mutableStateOf(settings.workerToken) }
                var pairingCode by remember { mutableStateOf("") }
                LaunchedEffect(settings.workerBaseUrl, settings.workerToken) {
                    workerUrl = settings.workerBaseUrl
                    workerToken = settings.workerToken
                }

                LazyColumn(
                    modifier = Modifier.fillMaxSize().testTag("engine_compute_list"),
                    contentPadding = PaddingValues(16.dp),
                    verticalArrangement = Arrangement.spacedBy(12.dp),
                    horizontalAlignment = Alignment.CenterHorizontally
                ) {
                    item {
                        Card(
                            modifier = Modifier.widthIn(max = 720.dp).fillMaxWidth(),
                            colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface)
                        ) {
                            Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                                Row(verticalAlignment = Alignment.CenterVertically) {
                                    Icon(Icons.Default.Memory, contentDescription = null, tint = CyanPulse)
                                    Spacer(Modifier.width(8.dp))
                                    Text("Android Hardware Capability Probe", style = MaterialTheme.typography.titleMedium)
                                }
                                Text(hardwareCaps.summary, style = MaterialTheme.typography.bodyMedium)
                                Text(
                                    text = "Vulkan: ${hardwareCaps.vulkanSupported} • H.264 Encoder: ${hardwareCaps.hardwareAvcEncoderName ?: "Software"}",
                                    style = MaterialTheme.typography.labelMedium,
                                    color = CyanPulse
                                )
                                OutlinedButton(onClick = onRefreshHardware) {
                                    Text("Re-Probe Device Capabilities")
                                }
                            }
                        }
                    }

                    item {
                        MobileComputeDashboardCard(
                            telemetry = mobileComputeTelemetry,
                            profile = mobileComputeProfile,
                            loadedModels = localQuantizedModels,
                            lastCooperativeResult = lastCooperativeResult,
                            lastInferenceComparison = lastInferenceComparison,
                            isTaskRunning = isBenchmarkRunning,
                            onToggleAutoCompute = onToggleAutoCompute,
                            onToggleSafeMode = onToggleSafeMode,
                            onRunBenchmark = onRunMobileGpuBenchmark,
                            onRunAiInferenceTest = onRunLocalAiInference,
                            onStopCurrentTask = onStopMobileComputeTask,
                            onImportModelUri = onImportLocalModelUri,
                            modifier = Modifier.widthIn(max = 720.dp)
                        )
                    }

                    item {
                        HardwareBenchmarkCard(
                            report = hardwareBenchmarkReport,
                            isBenchmarkRunning = isBenchmarkRunning,
                            diagnosticProgress = benchmarkProgress,
                            isBusy = isBusy,
                            onRunBenchmark = onRunMobileGpuBenchmark,
                            onShowMessage = onShowMessage,
                            modifier = Modifier.widthIn(max = 720.dp)
                        )
                    }

                    item {
                        Card(
                            modifier = Modifier.widthIn(max = 720.dp).fillMaxWidth(),
                            colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface)
                        ) {
                            Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                                Row(verticalAlignment = Alignment.CenterVertically) {
                                    Icon(Icons.Default.CloudDone, contentDescription = null, tint = CyanPulse)
                                    Spacer(Modifier.width(8.dp))
                                    Text("Self-Hosted Zero-Budget GPU Worker", style = MaterialTheme.typography.titleMedium)
                                }
                                Text(
                                    text = "Required for native 720p HD (>=6 GB VRAM) and 1080p Full HD (>=12 GB VRAM) FL-DiT synthesis. Without a connected GPU worker, FaceLook runs honestly in 480p CPU/on-device mode.",
                                    style = MaterialTheme.typography.bodySmall,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant
                                )
                                OutlinedTextField(
                                    value = workerUrl,
                                    onValueChange = { workerUrl = it },
                                    label = { Text("Ngrok Worker URL (https://...ngrok-free.app)") },
                                    singleLine = true,
                                    modifier = Modifier.fillMaxWidth().testTag("worker_url_input")
                                )
                                Row(
                                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                                    verticalAlignment = Alignment.CenterVertically,
                                    modifier = Modifier.fillMaxWidth()
                                ) {
                                    OutlinedTextField(
                                        value = pairingCode,
                                        onValueChange = { pairingCode = it },
                                        label = { Text("5-Min Pairing Code (from Colab Step 6)") },
                                        singleLine = true,
                                        modifier = Modifier.weight(1f).testTag("worker_pairing_code_input")
                                    )
                                    Button(
                                        onClick = {
                                            val cleanCode = pairingCode.trim()
                                            onPairWithCode(workerUrl, cleanCode)
                                            pairingCode = ""
                                        },
                                        enabled = !isBusy && workerUrl.isNotBlank() && pairingCode.isNotBlank(),
                                        modifier = Modifier.heightIn(min = 48.dp).testTag("pair_worker_btn")
                                    ) {
                                        Text("Pair")
                                    }
                                }
                                OutlinedTextField(
                                    value = workerToken,
                                    onValueChange = { workerToken = it },
                                    label = { Text("Saved Bearer Token (Auto-filled via Pair)") },
                                    singleLine = true,
                                    visualTransformation = PasswordVisualTransformation(),
                                    modifier = Modifier.fillMaxWidth().testTag("worker_token_input")
                                )
                                Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxWidth()) {
                                    OutlinedButton(
                                        onClick = { onSaveWorkerSettings(workerUrl, workerToken) },
                                        modifier = Modifier.weight(1f).heightIn(min = 48.dp).testTag("save_worker_btn")
                                    ) {
                                        Text("Save")
                                    }
                                    Button(
                                        onClick = {
                                            onSaveAndTestWorkerConnection(workerUrl, workerToken)
                                        },
                                        enabled = !isBusy,
                                        modifier = Modifier.weight(1f).heightIn(min = 48.dp).testTag("test_worker_btn")
                                    ) {
                                        Text("Test Health")
                                    }
                                }
                                if (workerHealth != null) {
                                    val gpuLabel = workerHealth.gpuDevice.ifBlank { workerHealth.capabilities.deviceName }
                                    val vramMb = workerHealth.vramMb ?: workerHealth.capabilities.vramMb
                                    val cudaReady = (workerHealth.cudaAvailable ?: workerHealth.capabilities.gpuAvailable)
                                    val weightsReady = (workerHealth.weightsDownloaded ?: workerHealth.photorealisticReady)
                                    val modelLoaded = (workerHealth.modelLoaded ?: workerHealth.photorealisticReady)
                                    val inferenceReady = (workerHealth.inferenceReady ?: workerHealth.photorealisticReady)
                                    val t2vReady = (workerHealth.t2vReady ?: workerHealth.photorealisticReady)
                                    val i2vReady = (workerHealth.i2vReady ?: workerHealth.neuralI2vReady)

                                    StudioBadge(
                                        text = "Worker Connected: $gpuLabel (${workerHealth.capabilities.backend})",
                                        accentColor = EmeraldReady
                                    )
                                    if (workerHealth.tokenFingerprint.isNotBlank()) {
                                        Text(
                                            text = "Auth Fingerprint: ${workerHealth.tokenFingerprint}",
                                            style = MaterialTheme.typography.labelSmall,
                                            color = CyanPulse,
                                            modifier = Modifier.testTag("worker_token_fingerprint")
                                        )
                                    }
                                    OutlinedButton(
                                        onClick = onRotateWorkerToken,
                                        enabled = !isBusy,
                                        modifier = Modifier.fillMaxWidth().heightIn(min = 48.dp).testTag("rotate_worker_token_btn")
                                    ) {
                                        Text("Rotate Worker Bearer Token")
                                    }
                                    Text(
                                        text = "CUDA Available: ${if (cudaReady) "YES ($gpuLabel • ${vramMb} MB VRAM)" else "NO (CPU only)"}",
                                        style = MaterialTheme.typography.labelSmall,
                                        color = if (cudaReady) EmeraldReady else CoralError,
                                        modifier = Modifier.testTag("worker_cuda_status")
                                    )
                                    Text(
                                        text = "Weights Downloaded: ${if (weightsReady) "YES" else "NO (Run Colab Step 4)"} • Model Loaded: ${if (modelLoaded) "YES" else "NO"} • Inference Ready: ${if (inferenceReady) "YES" else "NO"}",
                                        style = MaterialTheme.typography.labelSmall,
                                        color = if (weightsReady && modelLoaded && inferenceReady) EmeraldReady else AmberWarn,
                                        modifier = Modifier.testTag("worker_weights_inference_status")
                                    )
                                    Text(
                                        text = "Text-to-Video (T2V): ${if (t2vReady) "READY (${workerHealth.t2vModel.ifBlank { workerHealth.photorealisticBackend }})" else "Unavailable"}",
                                        style = MaterialTheme.typography.labelSmall,
                                        color = if (t2vReady) EmeraldReady else CoralError,
                                        modifier = Modifier.testTag("worker_t2v_status")
                                    )
                                    Text(
                                        text = "Active I2V Backend: ${workerHealth.activeI2vEngine} • Neural GPU I2V: ${if (i2vReady) "READY (${workerHealth.i2vModel.ifBlank { workerHealth.activeI2vEngine }})" else "Unavailable — T2V Only (${workerHealth.activeI2vEngine} fallback)"}",
                                        style = MaterialTheme.typography.labelSmall,
                                        color = if (i2vReady) EmeraldReady else AmberWarn,
                                        modifier = Modifier.testTag("worker_i2v_status")
                                    )
                                    Text(
                                        text = "Photorealistic Bollywood Live-Action: ${if (workerHealth.photorealisticReady && inferenceReady) "READY (${workerHealth.photorealisticBackend})" else "BLOCKED (${workerHealth.photorealisticBackend})"}",
                                        style = MaterialTheme.typography.labelSmall,
                                        color = if (workerHealth.photorealisticReady && inferenceReady) EmeraldReady else CoralError,
                                        modifier = Modifier.testTag("worker_photoreal_status")
                                    )
                                    if (workerHealth.diagnosticNote.isNotBlank()) {
                                        Text(
                                            text = "Note: ${workerHealth.diagnosticNote}",
                                            style = MaterialTheme.typography.labelSmall,
                                            color = MaterialTheme.colorScheme.onSurfaceVariant
                                        )
                                    }
                                    workerHealth.photorealisticMissing.forEach { miss ->
                                        Text(
                                            text = "• $miss",
                                            style = MaterialTheme.typography.labelSmall,
                                            color = AmberWarn
                                        )
                                    }
                                } else {
                                    if (!workerConnectionError.isNullOrBlank()) {
                                        Card(
                                            colors = CardDefaults.cardColors(containerColor = CoralError.copy(alpha = 0.12f)),
                                            border = BorderStroke(1.dp, CoralError.copy(alpha = 0.6f)),
                                            modifier = Modifier.fillMaxWidth().testTag("worker_connection_error_card")
                                        ) {
                                            Text(
                                                text = "Live Health Check Failed: $workerConnectionError",
                                                style = MaterialTheme.typography.labelSmall,
                                                color = CoralError,
                                                modifier = Modifier.padding(10.dp)
                                            )
                                        }
                                    }
                                    Text(
                                        text = "Photorealistic Live-Action Worker: Not Connected. Download the 1-file notebook below, add NGROK_AUTHTOKEN in Colab (or Kaggle Free T4 x2 if Colab hits GPU quota limits), run on T4 GPU, and tap 1-Tap Auto-Pair (or enter the Ngrok HTTPS URL + Pairing Code above).",
                                        style = MaterialTheme.typography.labelSmall,
                                        color = AmberWarn,
                                        modifier = Modifier.testTag("worker_photoreal_status")
                                    )
                                }
                            }
                        }
                    }

                    item {
                        ColabNotebookDownloadCard(
                            modifier = Modifier.widthIn(max = 720.dp)
                        )
                    }

                    item {
                        Card(
                            modifier = Modifier.widthIn(max = 720.dp).fillMaxWidth(),
                            colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface)
                        ) {
                            Row(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .padding(16.dp),
                                horizontalArrangement = Arrangement.SpaceBetween,
                                verticalAlignment = Alignment.CenterVertically
                            ) {
                                Column {
                                    Text("Cinema Dark Studio Theme", style = MaterialTheme.typography.titleMedium)
                                    Text("Obsidian & Cyan high-contrast grading UI", style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
                                }
                                Switch(
                                    checked = settings.darkTheme,
                                    onCheckedChange = onToggleDarkTheme,
                                    modifier = Modifier.testTag("theme_toggle_switch")
                                )
                            }
                        }
                    }
                }
            }
        }
    }
}
