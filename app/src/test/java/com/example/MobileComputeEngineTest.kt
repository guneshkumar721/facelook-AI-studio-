package com.example

import android.app.Application
import android.graphics.Bitmap
import android.graphics.Color
import android.net.Uri
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.ui.Modifier
import androidx.compose.ui.test.assertHeightIsAtLeast
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollTo
import androidx.compose.ui.unit.dp
import androidx.test.core.app.ApplicationProvider
import androidx.work.Data
import androidx.work.ListenableWorker
import androidx.work.testing.TestListenableWorkerBuilder
import com.example.data.preferences.StudioSettingsRepository
import com.example.engine.FlCharacterStageRenderer
import com.example.engine.FlDirectorEngine
import com.example.engine.FlSceneIntelligence
import com.example.engine.FlVoiceAndSubtitleEngine
import com.example.engine.compute.ComputeBackend
import com.example.engine.compute.ComputeExecutionProfile
import com.example.engine.compute.ComputeTaskTelemetry
import com.example.engine.compute.LocalModelQuantization
import com.example.engine.compute.MobileComputeEngine
import com.example.engine.compute.MobileComputeScheduler
import com.example.engine.compute.MobileComputeWorker
import com.example.engine.diagnostic.BatterySnapshot
import com.example.engine.diagnostic.CpuHardwareInfo
import com.example.engine.diagnostic.GpuHardwareInfo
import com.example.engine.diagnostic.HardwareDiagnosticSnapshot
import com.example.engine.diagnostic.MemoryAndStorageInfo
import com.example.engine.diagnostic.NnapiHardwareInfo
import com.example.engine.diagnostic.ThermalSnapshot
import com.example.ui.components.MobileComputeDashboardCard
import com.example.ui.theme.FaceLookVisionTheme
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import org.robolectric.annotation.GraphicsMode
import java.io.File

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [36])
@GraphicsMode(GraphicsMode.Mode.NATIVE)
class MobileComputeEngineTest {

    @get:Rule
    val composeRule = createComposeRule()

    private fun infinixX688bSnapshot(
        eglAvailable: Boolean = true,
        computeSupported: Boolean = true,
        thermalStatusCode: Int = 0,
        thermalSafe: Boolean = true,
        batteryPct: Int = 78,
        availRamMb: Long = 1350L
    ): HardwareDiagnosticSnapshot {
        return HardwareDiagnosticSnapshot(
            capturedAtEpochMs = System.currentTimeMillis(),
            cpu = CpuHardwareInfo(
                deviceManufacturer = "INFINIX",
                deviceModel = "Infinix X688B",
                androidVersion = "11",
                apiLevel = 30,
                socOrHardware = "MT6765",
                board = "k65v1_64_bsp",
                supportedAbis = listOf("arm64-v8a", "armeabi-v7a"),
                cpuModelName = "MediaTek Helio G35",
                availableCores = 8,
                maxClockSummaryMhz = "2300 MHz"
            ),
            gpu = GpuHardwareInfo(
                eglAvailable = eglAvailable,
                vendor = "Imagination Technologies",
                renderer = "PowerVR Rogue GE8320",
                glVersionString = "OpenGL ES 3.2 build 1.13@5776728",
                glslVersionString = "OpenGL ES GLSL ES 3.20",
                glesContextMajor = 3,
                glEsDeclaredVersion = "3.2",
                vulkanSupported = false,
                vulkanHardwareLevel = null,
                vulkanApiVersion = null,
                vulkanComputeLevel = null,
                computeShaderSupported = computeSupported,
                maxComputeWorkGroupInvocations = 512,
                maxComputeSharedMemoryBytes = 16384,
                maxComputeWorkGroupCount = "65535 x 65535 x 65535",
                maxTextureSize = 8192,
                maxRenderbufferSize = 8192,
                supportsHalfFloatColorBuffer = true,
                supportsFloatTexture = true,
                memoryArchitectureNote = "Unified Memory Architecture (~1.35 GB free RAM, 256 MB app heap)",
                probeError = null
            ),
            memoryAndStorage = MemoryAndStorageInfo(
                totalRamMb = 3815L,
                availableRamMb = availRamMb,
                lowMemoryThresholdMb = 216L,
                isLowMemory = false,
                appHeapLimitMb = 256L,
                internalStorageTotalMb = 52_000L,
                internalStorageAvailableMb = 18_400L
            ),
            nnapi = NnapiHardwareInfo(
                apiSupported = true,
                runtimeLibraryPresent = true,
                vendorHalNotes = "Android NNAPI API >= 27",
                directAppAccelerationStatus = "CPU fallback unless compiled TFLite/NNAPI delegate loaded"
            ),
            thermal = ThermalSnapshot(
                statusCode = thermalStatusCode,
                statusLabel = if (thermalSafe) "NONE (Cool)" else "SEVERE",
                thermalHeadroom = 0.25f,
                batteryTempCelsius = if (thermalSafe) 33.4f else 44.2f,
                sysfsZonesSummary = "battery=33.4C",
                isSafeToBenchmark = thermalSafe,
                safetyReason = if (thermalSafe) null else "Thermal threshold reached"
            ),
            battery = BatterySnapshot(
                levelPercent = batteryPct,
                statusLabel = "Discharging",
                pluggedLabel = "Battery",
                voltageMv = 3950,
                temperatureCelsius = 33.4f,
                currentNowMa = 320f,
                currentAvgMa = 300f,
                chargeCounterMah = 3400f,
                energyCounterNwh = null
            )
        )
    }

    @Test
    fun backendSelectionHandlesInfinixProfileSafeModeThermalAndAutoComputeFlags() {
        val context = ApplicationProvider.getApplicationContext<Application>()
        val scheduler = MobileComputeScheduler(context)
        val snap = infinixX688bSnapshot()

        // 1. Default auto-compute chooses GLES 3.1 Compute on PowerVR Rogue GE8320
        val autoProf = scheduler.selectExecutionProfile(snap, autoComputeEnabled = true, safeModeEnabled = false)
        assertEquals(ComputeBackend.GLES31_COMPUTE, autoProf.selectedBackend)
        assertTrue(autoProf.gpuPartitionRatio > 0f)
        assertTrue(autoProf.maxTaskMemoryMb <= 32L)

        // 2. Fragment GPGPU fallback when ES 3.1 compute unsupported
        val fragSnap = infinixX688bSnapshot(computeSupported = false)
        val fragProf = scheduler.selectExecutionProfile(fragSnap, autoComputeEnabled = true, safeModeEnabled = false)
        assertEquals(ComputeBackend.GLES30_FRAGMENT_GPGPU, fragProf.selectedBackend)

        // 3. Disabling auto compute uses parallel CPU
        val cpuOnlyProf = scheduler.selectExecutionProfile(snap, autoComputeEnabled = false, safeModeEnabled = false)
        assertEquals(ComputeBackend.CPU_PARALLEL_NEON, cpuOnlyProf.selectedBackend)
        assertEquals(0f, cpuOnlyProf.gpuPartitionRatio)

        // 4. Safe Mode enforces single-thread CPU & tight memory cap
        val safeProf = scheduler.selectExecutionProfile(snap, autoComputeEnabled = true, safeModeEnabled = true)
        assertEquals(ComputeBackend.CPU_SAFE_SINGLE, safeProf.selectedBackend)
        assertEquals(1, safeProf.maxWorkerThreads)
        assertTrue(safeProf.maxTaskMemoryMb <= 12L)

        // 5. Thermal pressure throttles automatically
        val hotSnap = infinixX688bSnapshot(thermalStatusCode = 3, thermalSafe = false)
        val hotProf = scheduler.selectExecutionProfile(hotSnap, autoComputeEnabled = true, safeModeEnabled = false)
        assertEquals(ComputeBackend.CPU_SAFE_SINGLE, hotProf.selectedBackend)
    }

    @Test
    fun cooperativeBitmapPassFallsBackToCpuAndRespectsMemoryAndThermalGuards() = runBlocking {
        val context = ApplicationProvider.getApplicationContext<Application>()
        val scheduler = MobileComputeScheduler(context)
        scheduler.initializeAtStartup(autoComputeEnabled = true, safeModeEnabled = false)

        // Enforce thermal guard abort
        scheduler.thermalProbeOverride = {
            ThermalSnapshot(3, "SEVERE", 1.0f, 44.5f, "hot", false, "Stopped: Overheating")
        }
        val bmpHot = Bitmap.createBitmap(64, 64, Bitmap.Config.ARGB_8888)
        val aborted = scheduler.executeCooperativeBitmapPass(bmpHot)
        bmpHot.recycle()
        assertTrue(aborted.cancelled)
        assertEquals(ComputeBackend.CPU_SAFE_SINGLE, aborted.usedBackend)

        // Restore safe thermal probe -> executes real bitmap pass (falls back cleanly to CPU on JVM without EGL)
        scheduler.thermalProbeOverride = {
            ThermalSnapshot(0, "NONE (Cool)", 0.2f, 31.0f, "cool", true, null)
        }
        val bmp = Bitmap.createBitmap(128, 64, Bitmap.Config.ARGB_8888).apply {
            eraseColor(Color.rgb(90, 120, 150))
        }
        val origPixel = bmp.getPixel(32, 32)
        val res = scheduler.executeCooperativeBitmapPass(bmp, contrastGain = 1.20f, warmShift = 0.08f)
        val newPixel = bmp.getPixel(32, 32)
        bmp.recycle()

        assertFalse(res.cancelled)
        assertTrue(res.totalDurationMs >= 1L)
        assertTrue(res.megaPixelsPerSec > 0f)
        assertNotEquals("Bitmap pixels should be processed by cooperative compute", origPixel, newPixel)

        // Oversized buffer rejected cleanly by memory guard
        assertFalse(scheduler.checkMemoryBudgetAllows(512L))
        assertTrue(scheduler.checkMemoryBudgetAllows(2L))
    }

    @Test
    fun localQuantizedAiRuntimeValidatesFlqAndFlCkptJsonAndRejectsUnsupportedFormats() = runBlocking {
        val context = ApplicationProvider.getApplicationContext<Application>()
        val engine = MobileComputeEngine(context, StudioSettingsRepository(context))
        engine.initializeAtStartupSync(autoComputeEnabled = true, safeModeEnabled = false)
        engine.scheduler.thermalProbeOverride = {
            ThermalSnapshot(0, "NONE (Cool)", 0.2f, 30.5f, "cool", true, null)
        }

        // Built-in quantized models seeded and validated
        val models = engine.loadedModels.value
        assertTrue(models.size >= 3)
        assertTrue(models.all { it.validationPassed })

        // Verify CPU vs GPU inference comparison completes cleanly
        val comparison = engine.runLocalAiInferenceTest("fl-micronet-int8")
        assertTrue(comparison.cpuExecuted)
        assertTrue(comparison.cpuInferenceMs >= 1L)
        assertTrue(comparison.verdict.isNotBlank())

        // Verify valid .flckpt.json registration works
        val validJson = """
            {
              "quantization": "INT8",
              "w1": [[0.1, -0.2, 0.3, 0.0], [0.2, 0.1, -0.1, 0.2], [-0.3, 0.2, 0.1, -0.1]],
              "b1": [0.01, -0.02, 0.03],
              "w2": [[0.2, -0.1], [0.1, 0.3], [-0.2, 0.2]],
              "b2": [0.0, 0.05]
            }
        """.trimIndent()
        val regRes = engine.aiRuntime.registerFlMicroNetCheckpointJson(
            modelId = "custom_micronet_test",
            modelName = "Custom FL-MicroNet Checkpoint",
            jsonText = validJson
        )
        assertTrue(regRes.isSuccess)
        assertEquals(LocalModelQuantization.INT8, regRes.getOrThrow().quantization)

        // Verify unsupported formats (.gguf) are honestly rejected
        val unsupportedFile = File(context.cacheDir, "fake_llm.gguf").apply { writeText("not_supported") }
        val importFail = engine.importLocalModel(Uri.fromFile(unsupportedFile))
        unsupportedFile.delete()
        assertTrue(importFail.isFailure)
        assertTrue(importFail.exceptionOrNull()?.message?.contains("Unsupported", ignoreCase = true) == true)
    }

    @Test
    fun workManagerWorkerExecutesCooperativeAndAiInferenceTasks() = runBlocking {
        val context = ApplicationProvider.getApplicationContext<Application>()

        val benchWorker = TestListenableWorkerBuilder<MobileComputeWorker>(context)
            .setInputData(
                Data.Builder()
                    .putString(MobileComputeWorker.KEY_TASK_TYPE, MobileComputeWorker.TASK_COOPERATIVE_BENCHMARK)
                    .build()
            )
            .build()
        val benchResult = benchWorker.doWork()
        assertTrue(benchResult is ListenableWorker.Result.Success)
        val benchSummary = (benchResult as ListenableWorker.Result.Success)
            .outputData.getString(MobileComputeWorker.KEY_SUMMARY).orEmpty()
        assertTrue(benchSummary.contains("MPix/s"))

        val aiWorker = TestListenableWorkerBuilder<MobileComputeWorker>(context)
            .setInputData(
                Data.Builder()
                    .putString(MobileComputeWorker.KEY_TASK_TYPE, MobileComputeWorker.TASK_AI_INFERENCE)
                    .putString(MobileComputeWorker.KEY_MODEL_ID, "fl-enhancer-fp16")
                    .build()
            )
            .build()
        val aiResult = aiWorker.doWork()
        assertTrue(aiResult is ListenableWorker.Result.Success)
    }

    @Test
    fun existingFiveFaceLookModulesIntegrateCleanlyWithMobileComputeEngine() = runBlocking {
        val context = ApplicationProvider.getApplicationContext<Application>()
        val engine = MobileComputeEngine(context, StudioSettingsRepository(context))
        engine.initializeAtStartupSync(autoComputeEnabled = true, safeModeEnabled = false)
        engine.scheduler.thermalProbeOverride = {
            ThermalSnapshot(0, "NONE (Cool)", 0.2f, 31.0f, "cool", true, null)
        }

        // 1. FL-SceneIntelligence
        val sceneInt = FlSceneIntelligence()
        val scProfile = sceneInt.analyzeSceneProfileWithMobileCompute("High speed motorcycle chase in neon rain")
        assertTrue(scProfile.usedMobileAiRuntime)
        assertTrue(scProfile.energyScore in 0f..1f)

        // 2. FL-DirectorEngine
        val beatVec = FlDirectorEngine.computeBeatIntensityVector("Hero confronts villain", "This ends tonight!")
        assertTrue(beatVec.size >= 4)

        // 3. FL-VoiceAndSubtitleEngine
        val voice = FlVoiceAndSubtitleEngine(context)
        val (avg, peak) = voice.computeAcceleratedEnvelopeStats(FloatArray(48) { idx -> (idx % 10) / 10f })
        assertTrue(avg > 0f && peak <= 1f)

        // 4. FlCharacterStageRenderer
        val frameBmp = Bitmap.createBitmap(64, 64, Bitmap.Config.ARGB_8888).apply {
            eraseColor(Color.rgb(40, 80, 120))
        }
        val stageRes = FlCharacterStageRenderer.enhanceStageFrameWithMobileCompute(frameBmp)
        frameBmp.recycle()
        assertTrue(stageRes != null && !stageRes.cancelled)
    }

    @Test
    fun mobileComputeDashboardCardRendersMetricsAndAllInteractiveControlsWork() {
        var autoToggled: Boolean? = null
        var safeToggled: Boolean? = null
        var benchmarkClicked = false
        var aiClicked = false
        var stopClicked = false

        val engine = MobileComputeEngine(
            ApplicationProvider.getApplicationContext(),
            StudioSettingsRepository(ApplicationProvider.getApplicationContext())
        )

        composeRule.setContent {
            FaceLookVisionTheme(darkTheme = true) {
                Column(modifier = Modifier.verticalScroll(rememberScrollState())) {
                    MobileComputeDashboardCard(
                        telemetry = ComputeTaskTelemetry(
                            currentTaskName = "Idle (Probe Complete)",
                            isRunning = false,
                            activeBackend = ComputeBackend.GLES31_COMPUTE,
                            gpuStatusText = "Imagination Technologies PowerVR Rogue GE8320",
                            cpuStatusText = "8 cores • MediaTek Helio G35",
                            availableRamMb = 1350L,
                            totalRamMb = 3815L,
                            appHeapLimitMb = 256L,
                            temperatureCelsius = 33.5f,
                            thermalStatusLabel = "NONE (Cool)",
                            batteryLevelPercent = 76
                        ),
                        profile = ComputeExecutionProfile(
                            autoComputeEnabled = true,
                            safeModeEnabled = false,
                            selectedBackend = ComputeBackend.GLES31_COMPUTE,
                            maxTaskMemoryMb = 32L,
                            maxWorkerThreads = 4,
                            gpuPartitionRatio = 0.65f,
                            selectionReason = "Auto-selected OpenGL ES 3.2 Compute"
                        ),
                        loadedModels = engine.loadedModels.value,
                        lastCooperativeResult = null,
                        lastInferenceComparison = null,
                        isTaskRunning = false,
                        onToggleAutoCompute = { autoToggled = it },
                        onToggleSafeMode = { safeToggled = it },
                        onRunBenchmark = { benchmarkClicked = true },
                        onRunAiInferenceTest = { aiClicked = true },
                        onStopCurrentTask = { stopClicked = true },
                        onImportModelUri = {}
                    )
                }
            }
        }

        composeRule.onNodeWithTag("mobile_compute_dashboard_card").assertIsDisplayed()
        composeRule.onNodeWithTag("compute_telemetry_panel").assertIsDisplayed()

        composeRule.onNodeWithTag("auto_compute_switch")
            .performScrollTo()
            .assertIsDisplayed()
            .assertHeightIsAtLeast(48.dp)
            .performClick()
        assertEquals(false, autoToggled)

        composeRule.onNodeWithTag("safe_mode_switch")
            .performScrollTo()
            .assertIsDisplayed()
            .assertHeightIsAtLeast(48.dp)
            .performClick()
        assertEquals(true, safeToggled)

        composeRule.onNodeWithTag("run_compute_benchmark_btn")
            .performScrollTo()
            .assertIsDisplayed()
            .assertHeightIsAtLeast(48.dp)
            .performClick()
        assertTrue(benchmarkClicked)

        composeRule.onNodeWithTag("run_ai_inference_btn")
            .performScrollTo()
            .assertIsDisplayed()
            .assertHeightIsAtLeast(48.dp)
            .performClick()
        assertTrue(aiClicked)

        composeRule.onNodeWithTag("import_local_model_btn")
            .performScrollTo()
            .assertIsDisplayed()
            .assertHeightIsAtLeast(48.dp)

        composeRule.onNodeWithTag("stop_compute_task_btn")
            .performScrollTo()
            .assertIsDisplayed()
            .assertHeightIsAtLeast(48.dp)
            .performClick()
        assertTrue(stopClicked)
    }
}
