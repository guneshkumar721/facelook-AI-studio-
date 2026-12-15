package com.example.engine.compute

import android.content.Context
import android.graphics.Bitmap
import android.net.Uri
import com.example.data.preferences.StudioSettingsRepository
import com.example.engine.diagnostic.HardwareBenchmarkReport
import com.example.engine.diagnostic.MobileGpuBenchmarkRunner
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/**
 * Facade & Coordinator for FaceLook's Device-Native Mobile AI Compute Engine.
 *
 * Responsibilities:
 * 1. Runs hardware capability detection at app startup and locks onto the safest backend.
 * 2. Coordinates cooperative GPU (OpenGL ES 3.1 Compute / ES 3.0 Fragment GPGPU) + CPU tasks.
 * 3. Executes and validates local INT8/FP16 quantized AI inference and local model imports.
 * 4. Exposes real-time telemetry StateFlows and integrates additively with existing FaceLook
 *    modules (FL-SceneIntelligence, FL-DirectorEngine, FL-VoiceAndSubtitleEngine,
 *    FlCharacterStageRenderer/FlRenderEngine, and FL-MicroNet) via MobileComputeCoordinator.
 */
class MobileComputeEngine(
    private val context: Context,
    private val settingsRepository: StudioSettingsRepository
) {
    val scheduler = MobileComputeScheduler(context)
    val aiRuntime = LocalQuantizedAiRuntime(context)

    private val engineScope = CoroutineScope(SupervisorJob() + Dispatchers.Default)

    private val _startupState = MutableStateFlow<MobileComputeStartupState?>(null)
    val startupState: StateFlow<MobileComputeStartupState?> = _startupState.asStateFlow()

    private val _lastCooperativeResult = MutableStateFlow<CooperativeWorkloadResult?>(null)
    val lastCooperativeResult: StateFlow<CooperativeWorkloadResult?> = _lastCooperativeResult.asStateFlow()

    private val _lastInferenceComparison = MutableStateFlow<ModelInferenceComparisonResult?>(null)
    val lastInferenceComparison: StateFlow<ModelInferenceComparisonResult?> = _lastInferenceComparison.asStateFlow()

    val telemetry: StateFlow<ComputeTaskTelemetry> = scheduler.telemetry
    val profile: StateFlow<ComputeExecutionProfile> = scheduler.profile
    val loadedModels: StateFlow<List<LocalQuantizedModelInfo>> = aiRuntime.models

    @Volatile
    private var activeTaskJob: Job? = null

    fun initializeAtStartupAsync() {
        MobileComputeCoordinator.register(this)
        engineScope.launch {
            val prefs = runCatching { settingsRepository.settingsFlow.first() }.getOrNull()
            val autoEnabled = prefs?.autoComputeEnabled ?: true
            val safeMode = prefs?.safeModeEnabled ?: false
            val state = scheduler.initializeAtStartup(autoEnabled, safeMode)
            _startupState.value = state
        }
    }

    fun initializeAtStartupSync(
        autoComputeEnabled: Boolean = true,
        safeModeEnabled: Boolean = false
    ): MobileComputeStartupState {
        MobileComputeCoordinator.register(this)
        val state = scheduler.initializeAtStartup(autoComputeEnabled, safeModeEnabled)
        _startupState.value = state
        return state
    }

    fun recordCooperativeResult(result: CooperativeWorkloadResult) {
        _lastCooperativeResult.value = result
    }

    fun recordInferenceComparison(result: ModelInferenceComparisonResult) {
        _lastInferenceComparison.value = result
    }

    suspend fun applySettingsChange(autoComputeEnabled: Boolean, safeModeEnabled: Boolean): ComputeExecutionProfile {
        return scheduler.refreshProfile(autoComputeEnabled, safeModeEnabled)
    }

    suspend fun runCooperativeBenchmarkSuite(
        scheduleBackgroundWorkManager: Boolean = false,
        onStageProgress: (String) -> Unit = {}
    ): Pair<HardwareBenchmarkReport, CooperativeWorkloadResult> = withContext(Dispatchers.Default) {
        if (scheduleBackgroundWorkManager) {
            scheduleBackgroundWorkManagerTask(MobileComputeWorker.TASK_COOPERATIVE_BENCHMARK)
        }
        scheduler.resetCancellation()
        val prof = scheduler.profile.value
        scheduler.beginTaskTelemetry("Hardware + Cooperative GPU/CPU Benchmark", prof.selectedBackend)
        val report = MobileGpuBenchmarkRunner.runControlledSuite(
            context = context,
            onStageProgress = onStageProgress
        )
        if (report.aiInferenceBenchmark.gpuExecuted &&
            report.aiInferenceBenchmark.cpuInferenceMs > 0L &&
            report.aiInferenceBenchmark.gpuInferenceMs > 0L
        ) {
            scheduler.updateCalibratedGpuShare(
                report.aiInferenceBenchmark.cpuInferenceMs,
                report.aiInferenceBenchmark.gpuInferenceMs
            )
        }

        val frameBitmap = Bitmap.createBitmap(320, 180, Bitmap.Config.ARGB_8888)
        val coopResult = try {
            scheduler.executeCooperativeBitmapPass(
                bitmap = frameBitmap,
                contrastGain = 1.05f,
                warmShift = 0.02f,
                taskLabel = "Cooperative 320x180 Frame Shader + CPU"
            )
        } finally {
            frameBitmap.recycle()
        }
        _lastCooperativeResult.value = coopResult
        report to coopResult
    }

    suspend fun runLocalAiInferenceTest(
        modelId: String = "fl-micronet-int8",
        scheduleBackgroundWorkManager: Boolean = false
    ): ModelInferenceComparisonResult {
        if (scheduleBackgroundWorkManager) {
            scheduleBackgroundWorkManagerTask(MobileComputeWorker.TASK_AI_INFERENCE, modelId)
        }
        scheduler.resetCancellation()
        val res = aiRuntime.runInferenceComparison(scheduler = scheduler, modelId = modelId)
        _lastInferenceComparison.value = res
        return res
    }

    fun scheduleBackgroundWorkManagerTask(
        taskType: String,
        modelId: String = "fl-micronet-int8"
    ) {
        val prof = scheduler.profile.value
        runCatching {
            MobileComputeWorker.enqueueTask(
                context = context,
                taskType = taskType,
                modelId = modelId,
                autoComputeEnabled = prof.autoComputeEnabled,
                safeModeEnabled = prof.safeModeEnabled
            )
            scheduler.updateWorkManagerState("Enqueued ($taskType)")
        }
    }

    suspend fun importLocalModel(uri: Uri): Result<LocalQuantizedModelInfo> {
        return aiRuntime.importModelFromUri(uri)
    }

    fun trackJob(job: Job) {
        activeTaskJob = job
    }

    fun stopCurrentTask() {
        scheduler.requestCancel()
        activeTaskJob?.cancel(CancellationException("Stopped by user"))
        activeTaskJob = null
        runCatching { MobileComputeWorker.cancelAll(context) }
        val snap = _startupState.value?.snapshot
        val prof = scheduler.profile.value
        scheduler.completeTaskTelemetry(
            taskName = "Stopped by user",
            usedBackend = prof.selectedBackend,
            speedLabel = "Stopped cleanly",
            fallbackStatus = "Stopped safely by user${snap?.let { " (Temp=${it.thermal.statusLabel})" } ?: ""}"
        )
        scheduler.updateWorkManagerState("Cancelled by user")
    }

    /**
     * Additive integration helper used safely by FlRenderEngine / FlSceneIntelligence /
     * FlDirectorEngine / FlVoiceAndSubtitleEngine without ever crashing when running in tests.
     */
    suspend fun enhanceFrameCooperativelyIfEnabled(bitmap: Bitmap): CooperativeWorkloadResult? {
        val prof = scheduler.profile.value
        if (!prof.autoComputeEnabled || prof.safeModeEnabled) return null
        if (bitmap.width < 32 || bitmap.height < 32) return null
        return runCatching {
            val res = scheduler.executeCooperativeBitmapPass(
                bitmap = bitmap,
                contrastGain = 1.03f,
                warmShift = 0.015f,
                taskLabel = "FL-Render Frame Enhancement"
            )
            _lastCooperativeResult.value = res
            res
        }.getOrNull()
    }
}

/**
 * Lightweight optional coordinator singleton so existing engine objects/classes
 * (e.g. FlDirectorEngine, FlSceneIntelligence, FlVoiceAndSubtitleEngine, FlRenderEngine)
 * can access MobileComputeEngine without breaking any existing constructor signatures.
 */
object MobileComputeCoordinator {
    @Volatile
    var instance: MobileComputeEngine? = null
        private set

    fun register(engine: MobileComputeEngine) {
        instance = engine
    }

    fun inferSceneFeatureScore(prompt: String): FloatArray? {
        val eng = instance ?: return null
        return runCatching { eng.aiRuntime.inferTextFeatureVector(prompt, "fl-scene-analyzer-int8") }.getOrNull()
    }
}
