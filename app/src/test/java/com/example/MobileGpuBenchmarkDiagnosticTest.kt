package com.example

import android.app.Application
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.foundation.layout.Column
import androidx.compose.ui.Modifier
import androidx.compose.ui.test.assertHeightIsAtLeast
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.hasTestTag
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.performScrollTo
import androidx.compose.ui.test.performScrollToNode
import androidx.compose.ui.unit.dp
import com.example.ui.components.HardwareBenchmarkCard
import androidx.test.core.app.ApplicationProvider
import com.example.data.model.HardwareCapabilities
import com.example.data.preferences.StudioSettings
import com.example.engine.diagnostic.MobileGpuBenchmarkRunner
import com.example.engine.diagnostic.MobileHardwareDiagnostics
import com.example.engine.diagnostic.ThermalSnapshot
import com.example.ui.screens.EngineLabScreen
import com.example.ui.theme.FaceLookVisionTheme
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import org.robolectric.annotation.GraphicsMode

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [36])
@GraphicsMode(GraphicsMode.Mode.NATIVE)
class MobileGpuBenchmarkDiagnosticTest {

    @get:Rule
    val composeRule = createComposeRule()

    @Test
    fun safeRamAllocationCapNeverExceedsLimitAndSkipsLowMemory() {
        assertEquals(0, MobileGpuBenchmarkRunner.calculateSafeRamTestMb(32L))
        assertEquals(8, MobileGpuBenchmarkRunner.calculateSafeRamTestMb(100L))
        assertEquals(16, MobileGpuBenchmarkRunner.calculateSafeRamTestMb(4096L))
        assertEquals(16, MobileGpuBenchmarkRunner.calculateSafeRamTestMb(16384L))
    }

    @Test
    fun thermalSafetyGuardImmediatelyAbortsWhenDeviceIsHot() {
        val context = ApplicationProvider.getApplicationContext<Application>()
        val hotThermal = ThermalSnapshot(
            statusCode = 3,
            statusLabel = "SEVERE (Throttling)",
            thermalHeadroom = 1.02f,
            batteryTempCelsius = 44.5f,
            sysfsZonesSummary = "battery=44.5°C",
            isSafeToBenchmark = false,
            safetyReason = "Stopped: Android thermal status is SEVERE (Throttling) (3)."
        )

        val report = MobileGpuBenchmarkRunner.runControlledSuite(
            context = context,
            thermalProbeOverride = { hotThermal }
        )

        assertTrue(report.abortedForThermalSafety)
        assertNotNull(report.abortReason)
        assertFalse(report.cpuBenchmark.executed)
        assertFalse(report.ramBenchmark.executed)
        assertFalse(report.gpuRenderBenchmark.executed)
        assertFalse(report.gpuComputeBenchmark.executed)
        assertFalse(report.aiInferenceBenchmark.cpuExecuted)
        assertFalse(report.compatibility.canRun1080pPhotorealisticLocally)
    }

    @Test
    fun controlledSuiteCollectsRealDiagnosticsAndNeverFakes1080pLocalVideoDiffusion() {
        val context = ApplicationProvider.getApplicationContext<Application>()
        val safeThermal = ThermalSnapshot(
            statusCode = 0,
            statusLabel = "NONE (Cool)",
            thermalHeadroom = 0.25f,
            batteryTempCelsius = 31.2f,
            sysfsZonesSummary = "test=31.2°C",
            isSafeToBenchmark = true,
            safetyReason = null
        )

        val stages = mutableListOf<String>()
        val report = MobileGpuBenchmarkRunner.runControlledSuite(
            context = context,
            onStageProgress = { stages.add(it) },
            thermalProbeOverride = { safeThermal }
        )

        assertFalse(report.abortedForThermalSafety)
        assertTrue(stages.size >= 5)
        assertTrue(report.totalDurationMs > 0L)
        assertTrue(report.initialSnapshot.cpu.availableCores >= 1)
        assertTrue(report.cpuBenchmark.executed)
        assertTrue(report.cpuBenchmark.singleCoreMflops > 0f)
        assertTrue(report.cpuBenchmark.multiCoreMflops > 0f)
        assertTrue(report.aiInferenceBenchmark.cpuExecuted)
        assertTrue(report.aiInferenceBenchmark.cpuInferenceMs >= 1L)
        // Must NEVER fabricate GPU acceleration when EGL driver is absent on JVM/Robolectric
        if (!report.initialSnapshot.gpu.eglAvailable) {
            assertEquals("Unavailable", report.initialSnapshot.gpu.renderer)
            assertFalse(report.gpuRenderBenchmark.executed)
            assertFalse(report.gpuComputeBenchmark.executed)
            assertFalse(report.aiInferenceBenchmark.gpuExecuted)
        }
        // Must NEVER falsely claim 1080p photorealistic video diffusion is supported locally
        assertFalse(report.compatibility.canRun1080pPhotorealisticLocally)

        val plainText = report.formatPlainTextReport()
        assertTrue(plainText.contains("1. GPU Vendor & Model:"))
        assertTrue(plainText.contains("7. NNAPI / NPU:"))
        assertTrue(plainText.contains("10. Battery & Power:"))
        assertTrue(plainText.contains("Local 1080p Photorealistic Video Diffusion: NOT SUPPORTED"))
    }

    @Test
    fun engineLabComputeTabDisplaysDiagnosticCardAndMeasuredReport() {
        val context = ApplicationProvider.getApplicationContext<Application>()
        val report = MobileGpuBenchmarkRunner.runControlledSuite(
            context = context,
            thermalProbeOverride = {
                ThermalSnapshot(0, "NONE (Cool)", 0.2f, 30.0f, "cool", true, null)
            }
        )
        val caps = HardwareCapabilities(
            cpuCores = report.initialSnapshot.cpu.availableCores,
            totalRamMb = report.initialSnapshot.memoryAndStorage.totalRamMb,
            availableRamMb = report.initialSnapshot.memoryAndStorage.availableRamMb,
            freeDiskMb = report.initialSnapshot.memoryAndStorage.internalStorageAvailableMb,
            vulkanSupported = false,
            hardwareAvcEncoderName = "OMX.MTK.VIDEO.ENCODER.AVC",
            localHeavyModelCapable = false,
            summary = "Diagnostic test summary"
        )

        composeRule.setContent {
            FaceLookVisionTheme(darkTheme = true) {
                EngineLabScreen(
                    models = emptyList(),
                    trainingJobs = emptyList(),
                    hardwareCaps = caps,
                    settings = StudioSettings(),
                    workerHealth = null,
                    isBusy = false,
                    onQueueTrainingJob = { _, _, _ -> },
                    onSaveWorkerSettings = { _, _ -> },
                    onTestWorkerConnection = {},
                    onRefreshHardware = {},
                    onToggleDarkTheme = {},
                    selectedTab = 2,
                    hardwareBenchmarkReport = report
                )
            }
        }

        composeRule.onNodeWithTag("engine_compute_list")
            .performScrollToNode(hasTestTag("hardware_benchmark_card"))
        composeRule.onNodeWithTag("hardware_benchmark_card").assertIsDisplayed()
        composeRule.onNodeWithTag("run_gpu_benchmark_btn")
            .assertIsDisplayed()
            .assertHeightIsAtLeast(48.dp)

        composeRule.onNodeWithTag("benchmark_report_panel").assertExists()
    }

    @Test
    fun hardwareBenchmarkCardCopyAndShareButtonsHaveAccessibleTouchTargets() {
        val context = ApplicationProvider.getApplicationContext<Application>()
        val report = MobileGpuBenchmarkRunner.runControlledSuite(
            context = context,
            thermalProbeOverride = {
                ThermalSnapshot(0, "NONE (Cool)", 0.2f, 30.0f, "cool", true, null)
            }
        )

        composeRule.setContent {
            FaceLookVisionTheme(darkTheme = true) {
                Column(modifier = Modifier.verticalScroll(rememberScrollState())) {
                    HardwareBenchmarkCard(
                        report = report,
                        isBenchmarkRunning = false,
                        diagnosticProgress = null,
                        isBusy = false,
                        onRunBenchmark = {},
                        onShowMessage = {}
                    )
                }
            }
        }

        composeRule.onNodeWithTag("copy_benchmark_report_btn")
            .performScrollTo()
            .assertIsDisplayed()
            .assertHeightIsAtLeast(48.dp)
        composeRule.onNodeWithTag("share_benchmark_report_btn")
            .performScrollTo()
            .assertIsDisplayed()
            .assertHeightIsAtLeast(48.dp)
    }
}
