package com.example.ui.components

import android.content.Intent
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
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.BatteryChargingFull
import androidx.compose.material.icons.filled.CheckCircle
import androidx.compose.material.icons.filled.ContentCopy
import androidx.compose.material.icons.filled.Memory
import androidx.compose.material.icons.filled.Share
import androidx.compose.material.icons.filled.Speed
import androidx.compose.material.icons.filled.Thermostat
import androidx.compose.material.icons.filled.WarningAmber
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalClipboardManager
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import com.example.R
import com.example.engine.diagnostic.HardwareBenchmarkReport
import com.example.ui.theme.AmberWarn
import com.example.ui.theme.CoralError
import com.example.ui.theme.CyanPulse
import com.example.ui.theme.EmeraldReady

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun HardwareBenchmarkCard(
    report: HardwareBenchmarkReport?,
    isBenchmarkRunning: Boolean,
    diagnosticProgress: String?,
    isBusy: Boolean,
    onRunBenchmark: () -> Unit,
    onShowMessage: (String) -> Unit,
    modifier: Modifier = Modifier
) {
    val context = LocalContext.current
    val clipboard = LocalClipboardManager.current

    Card(
        modifier = modifier
            .fillMaxWidth()
            .testTag("hardware_benchmark_card"),
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
        border = BorderStroke(1.dp, CyanPulse.copy(alpha = 0.4f))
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
                        imageVector = Icons.Default.Speed,
                        contentDescription = stringResource(R.string.cd_gpu_benchmark_icon),
                        tint = CyanPulse
                    )
                    Spacer(Modifier.width(8.dp))
                    Text(
                        text = stringResource(R.string.title_gpu_benchmark_diagnostics),
                        style = MaterialTheme.typography.titleMedium
                    )
                }
                StudioBadge(
                    text = stringResource(R.string.badge_safe_diagnostic),
                    accentColor = EmeraldReady
                )
            }

            Text(
                text = stringResource(R.string.desc_gpu_benchmark_diagnostics),
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant
            )

            Button(
                onClick = onRunBenchmark,
                enabled = !isBenchmarkRunning && !isBusy,
                modifier = Modifier
                    .fillMaxWidth()
                    .defaultMinSize(minHeight = 48.dp)
                    .testTag("run_gpu_benchmark_btn"),
                contentPadding = PaddingValues(horizontal = 16.dp, vertical = 12.dp)
            ) {
                Text(
                    text = if (isBenchmarkRunning) {
                        stringResource(R.string.action_benchmark_running)
                    } else {
                        stringResource(R.string.action_run_gpu_benchmark)
                    }
                )
            }

            AnimatedVisibility(visible = isBenchmarkRunning) {
                Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                    LinearProgressIndicator(modifier = Modifier.fillMaxWidth())
                    Text(
                        text = diagnosticProgress ?: stringResource(R.string.msg_benchmark_initializing),
                        style = MaterialTheme.typography.labelMedium,
                        color = CyanPulse
                    )
                }
            }

            if (report != null) {
                HorizontalDivider(color = MaterialTheme.colorScheme.outline.copy(alpha = 0.4f))
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .testTag("benchmark_report_panel"),
                    verticalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    if (report.abortedForThermalSafety) {
                        Surface(
                            color = CoralError.copy(alpha = 0.14f),
                            shape = MaterialTheme.shapes.small,
                            border = BorderStroke(1.dp, CoralError.copy(alpha = 0.6f))
                        ) {
                            Row(
                                modifier = Modifier.padding(10.dp),
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(8.dp)
                            ) {
                                Icon(
                                    imageVector = Icons.Default.WarningAmber,
                                    contentDescription = stringResource(R.string.cd_thermal_warning),
                                    tint = CoralError
                                )
                                Text(
                                    text = report.abortReason ?: "Benchmark stopped for thermal safety.",
                                    style = MaterialTheme.typography.bodySmall,
                                    color = CoralError
                                )
                            }
                        }
                    }

                    val cpu = report.initialSnapshot.cpu
                    val gpu = report.initialSnapshot.gpu
                    val mem = report.initialSnapshot.memoryAndStorage
                    val nnapi = report.initialSnapshot.nnapi
                    val th0 = report.initialSnapshot.thermal
                    val th1 = report.finalThermal
                    val bat0 = report.initialSnapshot.battery
                    val bat1 = report.finalBattery

                    Text(
                        text = "${cpu.deviceManufacturer} ${cpu.deviceModel} • Android ${cpu.androidVersion} (API ${cpu.apiLevel}) • ${report.totalDurationMs} ms",
                        style = MaterialTheme.typography.labelMedium,
                        color = CyanPulse,
                        fontWeight = FontWeight.SemiBold
                    )

                    DiagnosticSectionBlock(title = "1–10. Hardware, Sensors & Limits") {
                        DiagnosticMetricLine("1. GPU", "${gpu.vendor} — ${gpu.renderer}")
                        DiagnosticMetricLine(
                            "2. GPU APIs",
                            "OpenGL ES ${if (gpu.eglAvailable) "${gpu.glesContextMajor}.x (${gpu.glVersionString})" else "Unavailable (${gpu.probeError})"} | Vulkan=${if (gpu.vulkanSupported) "Yes (L${gpu.vulkanHardwareLevel ?: "?"}, v${gpu.vulkanApiVersion ?: "?"})" else "No"}"
                        )
                        DiagnosticMetricLine(
                            "3. GPU Compute",
                            if (gpu.computeShaderSupported) {
                                "ES 3.1 Compute (workGroup=${gpu.maxComputeWorkGroupInvocations}, sharedMem=${gpu.maxComputeSharedMemoryBytes} B)"
                            } else {
                                "ES 3.1 Compute unsupported; Vulkan compute=${gpu.vulkanComputeLevel ?: "Not exposed"}"
                            }
                        )
                        DiagnosticMetricLine("4. CPU", "${cpu.cpuModelName} • ${cpu.availableCores} cores • ${cpu.maxClockSummaryMhz}")
                        DiagnosticMetricLine("5. RAM", "${mem.availableRamMb} MB free / ${mem.totalRamMb} MB total (heap cap ${mem.appHeapLimitMb} MB)")
                        DiagnosticMetricLine("6. Storage", "${mem.internalStorageAvailableMb} MB free / ${mem.internalStorageTotalMb} MB total")
                        DiagnosticMetricLine("7. NNAPI / NPU", "${nnapi.vendorHalNotes} • ${nnapi.directAppAccelerationStatus}")
                        DiagnosticMetricLine("8. GPU Memory", gpu.memoryArchitectureNote)
                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(6.dp)
                        ) {
                            Icon(
                                imageVector = Icons.Default.Thermostat,
                                contentDescription = stringResource(R.string.cd_thermal_icon),
                                tint = if (th1.isSafeToBenchmark) EmeraldReady else CoralError
                            )
                            Text(
                                text = "9. Thermal: ${th0.statusLabel} (${th0.batteryTempCelsius?.let { String.format("%.1f°C", it) } ?: "N/A"}) -> ${th1.statusLabel} (${th1.batteryTempCelsius?.let { String.format("%.1f°C", it) } ?: "N/A"})",
                                style = MaterialTheme.typography.bodySmall
                            )
                        }
                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(6.dp)
                        ) {
                            Icon(
                                imageVector = Icons.Default.BatteryChargingFull,
                                contentDescription = stringResource(R.string.cd_battery_icon),
                                tint = CyanPulse
                            )
                            Text(
                                text = "10. Battery: ${bat0.levelPercent}%->${bat1.levelPercent}% (${bat0.statusLabel}/${bat0.pluggedLabel}, ${bat0.voltageMv}mV, current=${bat1.currentNowMa?.let { String.format("%.0f mA", it) } ?: "N/A"})",
                                style = MaterialTheme.typography.bodySmall
                            )
                        }
                    }

                    DiagnosticSectionBlock(title = "Measured Controlled Benchmarks") {
                        val gr = report.gpuRenderBenchmark
                        DiagnosticMetricLine(
                            "GPU Render",
                            if (gr.executed) "${String.format("%.1f", gr.fps)} FPS • ${String.format("%.1f", gr.megaPixelsPerSec)} MPix/s @ ${gr.renderWidth}x${gr.renderHeight} (${gr.durationMs} ms)" else gr.note
                        )
                        val gc = report.gpuComputeBenchmark
                        DiagnosticMetricLine(
                            "GPU Compute",
                            if (gc.executed) "${String.format("%.2f", gc.estimatedGflops)} GFLOPS [${gc.backendUsed}] (${gc.durationMs} ms)" else gc.note
                        )
                        val cb = report.cpuBenchmark
                        DiagnosticMetricLine(
                            "CPU FP32",
                            if (cb.executed) "1T=${String.format("%.1f", cb.singleCoreMflops)} MFLOPS • ${cb.threadsUsed}T=${String.format("%.1f", cb.multiCoreMflops)} MFLOPS (${cb.durationMs} ms)" else cb.note
                        )
                        val rb = report.ramBenchmark
                        DiagnosticMetricLine(
                            "RAM (${rb.testedBufferMb} MB)",
                            if (rb.executed) "Write=${String.format("%.0f", rb.writeBandwidthMbPerSec)} MB/s • Read=${String.format("%.0f", rb.readBandwidthMbPerSec)} MB/s • Copy=${String.format("%.0f", rb.copyBandwidthMbPerSec)} MB/s (${rb.durationMs} ms)" else rb.note
                        )
                        val ai = report.aiInferenceBenchmark
                        DiagnosticMetricLine(
                            "Small AI (CPU vs GPU)",
                            "CPU=${ai.cpuInferenceMs} ms (${String.format("%.2f", ai.cpuStepsPerSec)} steps/s) vs GPU=${if (ai.gpuExecuted) "${ai.gpuInferenceMs} ms (${String.format("%.2f", ai.gpuStepsPerSec)} steps/s)" else ai.gpuBackendUsed} • ${ai.comparisonSummary}"
                        )
                    }

                    val compat = report.compatibility
                    DiagnosticSectionBlock(title = "FaceLook Engine & Local AI Verdict") {
                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(6.dp)
                        ) {
                            Icon(
                                imageVector = Icons.Default.Memory,
                                contentDescription = null,
                                tint = CyanPulse
                            )
                            Text(
                                text = "GPU Acceleration: ${compat.gpuAccelerationStatus}",
                                style = MaterialTheme.typography.bodySmall,
                                fontWeight = FontWeight.Medium
                            )
                        }
                        DiagnosticMetricLine("Max Local AI Model", compat.maxPracticalLocalModelSize)
                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(6.dp)
                        ) {
                            Icon(
                                imageVector = Icons.Default.CheckCircle,
                                contentDescription = null,
                                tint = if (compat.canRunSmallAiModels) EmeraldReady else AmberWarn
                            )
                            Text(
                                text = compat.smallAiAssessment,
                                style = MaterialTheme.typography.bodySmall
                            )
                        }
                        Surface(
                            color = (if (compat.canRun1080pPhotorealisticLocally) EmeraldReady else AmberWarn).copy(alpha = 0.14f),
                            shape = MaterialTheme.shapes.small,
                            border = BorderStroke(1.dp, (if (compat.canRun1080pPhotorealisticLocally) EmeraldReady else AmberWarn).copy(alpha = 0.55f))
                        ) {
                            Text(
                                text = compat.photorealistic1080pAssessment,
                                style = MaterialTheme.typography.bodySmall,
                                color = if (compat.canRun1080pPhotorealisticLocally) EmeraldReady else AmberWarn,
                                modifier = Modifier.padding(8.dp)
                            )
                        }
                        compat.moduleSupportBreakdown.forEach { item ->
                            Text(
                                text = "• $item",
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant
                            )
                        }
                    }

                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        OutlinedButton(
                            onClick = {
                                val text = report.formatPlainTextReport()
                                clipboard.setText(AnnotatedString(text))
                                onShowMessage("Hardware benchmark report copied to clipboard.")
                            },
                            modifier = Modifier
                                .weight(1f)
                                .defaultMinSize(minHeight = 48.dp)
                                .testTag("copy_benchmark_report_btn"),
                            contentPadding = PaddingValues(horizontal = 10.dp, vertical = 10.dp)
                        ) {
                            Icon(
                                imageVector = Icons.Default.ContentCopy,
                                contentDescription = stringResource(R.string.cd_copy_report)
                            )
                            Spacer(Modifier.width(6.dp))
                            Text(stringResource(R.string.action_copy_report), maxLines = 1, softWrap = false)
                        }
                        OutlinedButton(
                            onClick = {
                                val shareIntent = Intent(Intent.ACTION_SEND).apply {
                                    type = "text/plain"
                                    putExtra(Intent.EXTRA_SUBJECT, "FaceLook VISION AI Hardware Benchmark Report")
                                    putExtra(Intent.EXTRA_TEXT, report.formatPlainTextReport())
                                }
                                context.startActivity(Intent.createChooser(shareIntent, "Share Hardware Report"))
                            },
                            modifier = Modifier
                                .weight(1f)
                                .defaultMinSize(minHeight = 48.dp)
                                .testTag("share_benchmark_report_btn"),
                            contentPadding = PaddingValues(horizontal = 10.dp, vertical = 10.dp)
                        ) {
                            Icon(
                                imageVector = Icons.Default.Share,
                                contentDescription = stringResource(R.string.cd_share_report)
                            )
                            Spacer(Modifier.width(6.dp))
                            Text(stringResource(R.string.action_share_report), maxLines = 1, softWrap = false)
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun DiagnosticSectionBlock(
    title: String,
    content: @Composable () -> Unit
) {
    Surface(
        color = MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.35f),
        shape = MaterialTheme.shapes.small,
        border = BorderStroke(1.dp, MaterialTheme.colorScheme.outline.copy(alpha = 0.35f))
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(10.dp),
            verticalArrangement = Arrangement.spacedBy(5.dp)
        ) {
            Text(
                text = title,
                style = MaterialTheme.typography.labelLarge,
                color = CyanPulse
            )
            content()
        }
    }
}

@Composable
private fun DiagnosticMetricLine(label: String, value: String) {
    Text(
        text = "$label: $value",
        style = MaterialTheme.typography.bodySmall.copy(fontFamily = FontFamily.SansSerif)
    )
}
