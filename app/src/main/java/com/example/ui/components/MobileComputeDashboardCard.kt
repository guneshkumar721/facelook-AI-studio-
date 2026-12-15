package com.example.ui.components

import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.defaultMinSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.DeveloperBoard
import androidx.compose.material.icons.filled.FileOpen
import androidx.compose.material.icons.filled.Psychology
import androidx.compose.material.icons.filled.Speed
import androidx.compose.material.icons.filled.StopCircle
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import com.example.R
import com.example.engine.compute.ComputeExecutionProfile
import com.example.engine.compute.ComputeTaskTelemetry
import com.example.engine.compute.CooperativeWorkloadResult
import com.example.engine.compute.LocalQuantizedModelInfo
import com.example.engine.compute.ModelInferenceComparisonResult
import com.example.ui.theme.AmberWarn
import com.example.ui.theme.CoralError
import com.example.ui.theme.CyanPulse
import com.example.ui.theme.EmeraldReady

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun MobileComputeDashboardCard(
    telemetry: ComputeTaskTelemetry,
    profile: ComputeExecutionProfile,
    loadedModels: List<LocalQuantizedModelInfo>,
    lastCooperativeResult: CooperativeWorkloadResult?,
    lastInferenceComparison: ModelInferenceComparisonResult?,
    isTaskRunning: Boolean,
    onToggleAutoCompute: (Boolean) -> Unit,
    onToggleSafeMode: (Boolean) -> Unit,
    onRunBenchmark: () -> Unit,
    onRunAiInferenceTest: (String) -> Unit,
    onStopCurrentTask: () -> Unit,
    onImportModelUri: (android.net.Uri) -> Unit,
    modifier: Modifier = Modifier
) {
    var selectedModelId by remember(loadedModels) {
        mutableStateOf(loadedModels.firstOrNull()?.id ?: "fl-micronet-int8")
    }
    if (loadedModels.none { it.id == selectedModelId } && loadedModels.isNotEmpty()) {
        selectedModelId = loadedModels.first().id
    }

    val modelPickerLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.OpenDocument()
    ) { uri ->
        if (uri != null) {
            onImportModelUri(uri)
        }
    }

    Card(
        modifier = modifier
            .fillMaxWidth()
            .testTag("mobile_compute_dashboard_card"),
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
        border = BorderStroke(1.dp, EmeraldReady.copy(alpha = 0.45f))
    ) {
        Column(
            modifier = Modifier.padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            FlowRow(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalArrangement = Arrangement.spacedBy(6.dp)
            ) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Icon(
                        imageVector = Icons.Default.DeveloperBoard,
                        contentDescription = stringResource(R.string.cd_compute_dashboard_icon),
                        tint = EmeraldReady
                    )
                    Spacer(Modifier.width(8.dp))
                    Text(
                        text = stringResource(R.string.title_mobile_compute_dashboard),
                        style = MaterialTheme.typography.titleMedium
                    )
                }
                StudioBadge(
                    text = stringResource(R.string.badge_device_native),
                    accentColor = EmeraldReady
                )
            }

            Text(
                text = stringResource(R.string.desc_mobile_compute_dashboard),
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant
            )

            // Live Telemetry Matrix
            Surface(
                color = MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.35f),
                shape = MaterialTheme.shapes.small,
                border = BorderStroke(1.dp, MaterialTheme.colorScheme.outline.copy(alpha = 0.35f))
            ) {
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(12.dp)
                        .testTag("compute_telemetry_panel"),
                    verticalArrangement = Arrangement.spacedBy(4.dp)
                ) {
                    Text(
                        text = "Live Compute Telemetry",
                        style = MaterialTheme.typography.labelLarge,
                        color = CyanPulse
                    )
                    TelemetryLine("GPU Status", telemetry.gpuStatusText)
                    TelemetryLine("CPU Status", telemetry.cpuStatusText)
                    TelemetryLine("Active Backend", telemetry.activeBackend.displayName)
                    TelemetryLine("Selection Policy", profile.selectionReason)
                    TelemetryLine(
                        "GPU Utilization",
                        telemetry.gpuUtilizationEstimatePct?.let {
                            "${String.format("%.1f", it)}% shader duty (measured during task)"
                        } ?: "Idle / Not exposed hardware-wide by OpenGL ES driver"
                    )
                    TelemetryLine(
                        "CPU Utilization",
                        telemetry.cpuUtilizationPercent?.let {
                            "${String.format("%.1f", it)}% process CPU time"
                        } ?: "Idle (Measured on task completion)"
                    )
                    TelemetryLine(
                        "Available RAM",
                        "${telemetry.availableRamMb} MB free / ${telemetry.totalRamMb} MB total (Heap cap ${telemetry.appHeapLimitMb} MB, Task budget ${profile.maxTaskMemoryMb} MB)"
                    )
                    TelemetryLine(
                        "Temperature",
                        "${telemetry.temperatureCelsius?.let { String.format("%.1f°C", it) } ?: "N/A"} • Thermal: ${telemetry.thermalStatusLabel} • Battery: ${if (telemetry.batteryLevelPercent >= 0) "${telemetry.batteryLevelPercent}%" else "N/A"}"
                    )
                    TelemetryLine("Current Task", "${telemetry.currentTaskName} • Worker: ${telemetry.workManagerJobState}")
                    TelemetryLine("Processing Speed", telemetry.processingSpeedLabel)
                    TelemetryLine(
                        "Inference Time",
                        telemetry.lastInferenceTimeMs?.let { "$it ms" } ?: "Not run yet"
                    )
                    TelemetryLine(
                        "Fallback / Error Status",
                        telemetry.fallbackOrErrorStatus,
                        highlightColor = if (telemetry.fallbackOrErrorStatus.startsWith("None")) EmeraldReady else AmberWarn
                    )
                }
            }

            AnimatedVisibility(visible = isTaskRunning || telemetry.isRunning) {
                LinearProgressIndicator(modifier = Modifier.fillMaxWidth())
            }

            // Toggle Controls: Automatic Compute & Safe Mode
            Surface(
                color = MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.25f),
                shape = MaterialTheme.shapes.small,
                border = BorderStroke(1.dp, MaterialTheme.colorScheme.outline.copy(alpha = 0.3f))
            ) {
                Column(modifier = Modifier.padding(horizontal = 12.dp, vertical = 8.dp)) {
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .defaultMinSize(minHeight = 48.dp),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Column(modifier = Modifier.weight(1f).padding(end = 8.dp)) {
                            Text(
                                text = stringResource(R.string.label_auto_compute),
                                style = MaterialTheme.typography.titleSmall
                            )
                            Text(
                                text = stringResource(R.string.desc_auto_compute),
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant
                            )
                        }
                        Switch(
                            checked = profile.autoComputeEnabled,
                            onCheckedChange = onToggleAutoCompute,
                            modifier = Modifier
                                .defaultMinSize(minWidth = 48.dp, minHeight = 48.dp)
                                .testTag("auto_compute_switch")
                        )
                    }
                    HorizontalDivider(modifier = Modifier.padding(vertical = 4.dp), color = MaterialTheme.colorScheme.outline.copy(alpha = 0.25f))
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .defaultMinSize(minHeight = 48.dp),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Column(modifier = Modifier.weight(1f).padding(end = 8.dp)) {
                            Text(
                                text = stringResource(R.string.label_safe_mode),
                                style = MaterialTheme.typography.titleSmall
                            )
                            Text(
                                text = stringResource(R.string.desc_safe_mode),
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant
                            )
                        }
                        Switch(
                            checked = profile.safeModeEnabled,
                            onCheckedChange = onToggleSafeMode,
                            modifier = Modifier
                                .defaultMinSize(minWidth = 48.dp, minHeight = 48.dp)
                                .testTag("safe_mode_switch")
                        )
                    }
                }
            }

            // Quantized Model Selection + Import
            Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                Text(
                    text = "Local Quantized AI Runtime (${loadedModels.size} validated models • .flq / .flckpt.json)",
                    style = MaterialTheme.typography.labelLarge,
                    color = CyanPulse
                )
                FlowRow(
                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                    verticalArrangement = Arrangement.spacedBy(6.dp)
                ) {
                    loadedModels.forEach { m ->
                        FilterChip(
                            selected = selectedModelId == m.id,
                            onClick = { selectedModelId = m.id },
                            label = {
                                Text("${m.name} (${m.quantization.label})")
                            },
                            modifier = Modifier.defaultMinSize(minHeight = 48.dp)
                        )
                    }
                }
                val chosenModel = loadedModels.firstOrNull { it.id == selectedModelId }
                if (chosenModel != null) {
                    Text(
                        text = "${chosenModel.validationMessage} • Ops: ${chosenModel.operatorsSupported.joinToString()} • Mem est: ${chosenModel.estimatedRuntimeMemoryMb} MB (${chosenModel.sourceLabel})",
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant
                    )
                }
            }

            // Action Buttons (min 48.dp height)
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                Button(
                    onClick = onRunBenchmark,
                    enabled = !isTaskRunning && !telemetry.isRunning,
                    modifier = Modifier
                        .weight(1f)
                        .defaultMinSize(minHeight = 48.dp)
                        .testTag("run_compute_benchmark_btn"),
                    contentPadding = PaddingValues(horizontal = 10.dp, vertical = 10.dp)
                ) {
                    Icon(Icons.Default.Speed, contentDescription = null)
                    Spacer(Modifier.width(6.dp))
                    Text(stringResource(R.string.action_run_compute_benchmark), maxLines = 1)
                }
                Button(
                    onClick = { onRunAiInferenceTest(selectedModelId) },
                    enabled = !isTaskRunning && !telemetry.isRunning,
                    modifier = Modifier
                        .weight(1f)
                        .defaultMinSize(minHeight = 48.dp)
                        .testTag("run_ai_inference_btn"),
                    contentPadding = PaddingValues(horizontal = 10.dp, vertical = 10.dp)
                ) {
                    Icon(Icons.Default.Psychology, contentDescription = null)
                    Spacer(Modifier.width(6.dp))
                    Text(stringResource(R.string.action_run_ai_inference), maxLines = 1)
                }
            }

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                OutlinedButton(
                    onClick = {
                        modelPickerLauncher.launch(arrayOf("*/*"))
                    },
                    enabled = !isTaskRunning && !telemetry.isRunning,
                    modifier = Modifier
                        .weight(1f)
                        .defaultMinSize(minHeight = 48.dp)
                        .testTag("import_local_model_btn"),
                    contentPadding = PaddingValues(horizontal = 10.dp, vertical = 10.dp)
                ) {
                    Icon(
                        imageVector = Icons.Default.FileOpen,
                        contentDescription = stringResource(R.string.cd_import_model_icon)
                    )
                    Spacer(Modifier.width(6.dp))
                    Text(stringResource(R.string.action_import_local_model), maxLines = 1)
                }
                OutlinedButton(
                    onClick = onStopCurrentTask,
                    modifier = Modifier
                        .weight(1f)
                        .defaultMinSize(minHeight = 48.dp)
                        .testTag("stop_compute_task_btn"),
                    contentPadding = PaddingValues(horizontal = 10.dp, vertical = 10.dp)
                ) {
                    Icon(
                        imageVector = Icons.Default.StopCircle,
                        contentDescription = stringResource(R.string.cd_stop_compute_icon),
                        tint = CoralError
                    )
                    Spacer(Modifier.width(6.dp))
                    Text(stringResource(R.string.action_stop_compute_task), maxLines = 1)
                }
            }

            if (lastCooperativeResult != null) {
                Surface(
                    color = CyanPulse.copy(alpha = 0.08f),
                    shape = MaterialTheme.shapes.small,
                    border = BorderStroke(1.dp, CyanPulse.copy(alpha = 0.35f))
                ) {
                    Column(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(10.dp)
                            .testTag("last_cooperative_result_panel"),
                        verticalArrangement = Arrangement.spacedBy(4.dp)
                    ) {
                        Text(
                            text = "Last Cooperative Task: ${lastCooperativeResult.taskName}",
                            style = MaterialTheme.typography.labelLarge,
                            color = CyanPulse
                        )
                        TelemetryLine(
                            "Backend",
                            "${lastCooperativeResult.usedBackend.displayName} (GPU used=${lastCooperativeResult.gpuPartitionUsed}, Fallback=${lastCooperativeResult.cpuFallbackTriggered})"
                        )
                        TelemetryLine(
                            "Timing",
                            "Total=${lastCooperativeResult.totalDurationMs} ms (GPU=${lastCooperativeResult.gpuDurationMs} ms, CPU=${lastCooperativeResult.cpuDurationMs} ms) • ${String.format("%.2f", lastCooperativeResult.megaPixelsPerSec)} MPix/s"
                        )
                        lastCooperativeResult.fallbackReason?.let { reason ->
                            TelemetryLine("Note", reason, highlightColor = AmberWarn)
                        }
                    }
                }
            }

            if (lastInferenceComparison != null) {
                Surface(
                    color = EmeraldReady.copy(alpha = 0.08f),
                    shape = MaterialTheme.shapes.small,
                    border = BorderStroke(1.dp, EmeraldReady.copy(alpha = 0.35f))
                ) {
                    Column(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(10.dp)
                            .testTag("last_ai_inference_panel"),
                        verticalArrangement = Arrangement.spacedBy(4.dp)
                    ) {
                        Text(
                            text = "Local AI Comparison: ${lastInferenceComparison.modelName} (${lastInferenceComparison.quantization.label})",
                            style = MaterialTheme.typography.labelLarge,
                            color = EmeraldReady
                        )
                        TelemetryLine("Input / Ops", lastInferenceComparison.inputShapeLabel)
                        TelemetryLine(
                            "CPU vs GPU",
                            "CPU=${lastInferenceComparison.cpuInferenceMs} ms vs GPU=${if (lastInferenceComparison.gpuExecuted) "${lastInferenceComparison.gpuInferenceMs} ms [${lastInferenceComparison.gpuBackendLabel}]" else lastInferenceComparison.gpuBackendLabel}"
                        )
                        TelemetryLine("Verdict", lastInferenceComparison.verdict)
                    }
                }
            }
        }
    }
}

@Composable
private fun TelemetryLine(
    label: String,
    value: String,
    highlightColor: androidx.compose.ui.graphics.Color? = null
) {
    Text(
        text = "$label: $value",
        style = MaterialTheme.typography.bodySmall,
        fontWeight = if (highlightColor != null) FontWeight.Medium else FontWeight.Normal,
        color = highlightColor ?: MaterialTheme.colorScheme.onSurface
    )
}
