package com.example.ui

import android.app.Application
import android.util.Log
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.example.FaceLookVisionApp
import com.example.data.local.GenerationJobEntity
import com.example.data.local.ModelVersionEntity
import com.example.data.local.ProjectEntity
import com.example.data.local.SceneEntity
import com.example.data.local.TrainingJobEntity
import com.example.data.model.AmbientSoundPreset
import com.example.data.model.AspectRatioPreset
import com.example.data.model.CameraMotionPreset
import com.example.data.model.ColorGradePreset
import com.example.data.model.ExportValidationResult
import com.example.data.model.FpsPreset
import com.example.data.model.HardwareCapabilities
import com.example.data.model.ProjectMode
import com.example.data.model.ResolutionPreset
import com.example.data.model.VisualStylePreset
import com.example.data.model.VoiceLanguage
import com.example.data.preferences.StudioSettings
import com.example.data.remote.WorkerHealthResponse
import com.example.data.remote.WorkerProofResponse
import com.example.engine.diagnostic.HardwareBenchmarkReport
import com.example.engine.diagnostic.MobileGpuBenchmarkRunner
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharingStarted
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.firstOrNull
import kotlinx.coroutines.flow.flatMapLatest
import kotlinx.coroutines.flow.flowOf
import kotlinx.coroutines.flow.stateIn
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.util.concurrent.atomic.AtomicBoolean

class StudioViewModel(application: Application) : AndroidViewModel(application) {
    companion object {
        private const val TAG = "StudioViewModel"
        const val PROOF_PREVIEW_PROJECT_ID = "__proof_preview__"
    }

    private val app = application as FaceLookVisionApp
    private val repo = app.repository

    val projects: StateFlow<List<ProjectEntity>> = repo.allProjects
        .stateIn(viewModelScope, SharingStarted.WhileSubscribed(5000), emptyList())

    val recentJobs: StateFlow<List<GenerationJobEntity>> = repo.recentJobs
        .stateIn(viewModelScope, SharingStarted.WhileSubscribed(5000), emptyList())

    val models: StateFlow<List<ModelVersionEntity>> = repo.models
        .stateIn(viewModelScope, SharingStarted.WhileSubscribed(5000), emptyList())

    val trainingJobs: StateFlow<List<TrainingJobEntity>> = repo.trainingJobs
        .stateIn(viewModelScope, SharingStarted.WhileSubscribed(5000), emptyList())

    val settings: StateFlow<StudioSettings> = repo.studioSettings
        .stateIn(viewModelScope, SharingStarted.WhileSubscribed(5000), StudioSettings())

    private val _activeProjectId = MutableStateFlow<String?>(null)
    val activeProjectId: StateFlow<String?> = _activeProjectId.asStateFlow()

    @OptIn(kotlinx.coroutines.ExperimentalCoroutinesApi::class)
    val activeProject: StateFlow<ProjectEntity?> = _activeProjectId
        .flatMapLatest { pid -> if (pid == null) flowOf(null) else repo.observeProject(pid) }
        .stateIn(viewModelScope, SharingStarted.WhileSubscribed(5000), null)

    @OptIn(kotlinx.coroutines.ExperimentalCoroutinesApi::class)
    val activeScenes: StateFlow<List<SceneEntity>> = _activeProjectId
        .flatMapLatest { pid -> if (pid == null) flowOf(emptyList()) else repo.observeScenes(pid) }
        .stateIn(viewModelScope, SharingStarted.WhileSubscribed(5000), emptyList())

    private val _hardwareCaps = MutableStateFlow(repo.probeHardware())
    val hardwareCaps: StateFlow<HardwareCapabilities> = _hardwareCaps.asStateFlow()

    private val _usedStorageBytes = MutableStateFlow(repo.getUsedStorageBytes())
    val usedStorageBytes: StateFlow<Long> = _usedStorageBytes.asStateFlow()

    private val _statusBanner = MutableStateFlow<String?>(null)
    val statusBanner: StateFlow<String?> = _statusBanner.asStateFlow()

    private val _workerHealth = MutableStateFlow<WorkerHealthResponse?>(null)
    val workerHealth: StateFlow<WorkerHealthResponse?> = _workerHealth.asStateFlow()

    private val _workerConnectionError = MutableStateFlow<String?>(null)
    val workerConnectionError: StateFlow<String?> = _workerConnectionError.asStateFlow()

    private val _workerJobState = MutableStateFlow<com.example.data.remote.WorkerJobStatusResponse?>(null)
    val workerJobState: StateFlow<com.example.data.remote.WorkerJobStatusResponse?> = _workerJobState.asStateFlow()

    private val _lastExportValidation = MutableStateFlow<ExportValidationResult?>(null)
    val lastExportValidation: StateFlow<ExportValidationResult?> = _lastExportValidation.asStateFlow()

    private val _photorealisticProofResult = MutableStateFlow<WorkerProofResponse?>(null)
    val photorealisticProofResult: StateFlow<WorkerProofResponse?> = _photorealisticProofResult.asStateFlow()

    private val _isBusy = MutableStateFlow(false)
    val isBusy: StateFlow<Boolean> = _isBusy.asStateFlow()

    private val _hardwareBenchmarkReport = MutableStateFlow<HardwareBenchmarkReport?>(null)
    val hardwareBenchmarkReport: StateFlow<HardwareBenchmarkReport?> = _hardwareBenchmarkReport.asStateFlow()

    private val _benchmarkProgress = MutableStateFlow<String?>(null)
    val benchmarkProgress: StateFlow<String?> = _benchmarkProgress.asStateFlow()

    private val _isBenchmarkRunning = MutableStateFlow(false)
    val isBenchmarkRunning: StateFlow<Boolean> = _isBenchmarkRunning.asStateFlow()

    val mobileComputeTelemetry = app.mobileComputeEngine.telemetry
    val mobileComputeProfile = app.mobileComputeEngine.profile
    val localQuantizedModels = app.mobileComputeEngine.loadedModels
    val lastCooperativeResult = app.mobileComputeEngine.lastCooperativeResult
    val lastInferenceComparison = app.mobileComputeEngine.lastInferenceComparison

    private val pauseRequested = AtomicBoolean(false)
    private val cancelRequested = AtomicBoolean(false)
    private val healthRefreshInFlight = AtomicBoolean(false)
    private var activeSynthJob: Job? = null

    init {
        viewModelScope.launch {
            repo.ensureSeededModels()
            repo.recoverInterruptedProjects()
            val saved = repo.studioSettings.firstOrNull()
            if (saved != null && saved.workerBaseUrl.isNotBlank() && saved.workerToken.isNotBlank()) {
                repo.testWorkerHealth()
                    .onSuccess { health ->
                        _workerHealth.value = health
                        _workerConnectionError.value = null
                    }
                    .onFailure { err ->
                        _workerHealth.value = null
                        _workerConnectionError.value = err.message ?: "Saved worker unreachable"
                    }
            }
        }
    }

    fun selectProject(projectId: String) {
        _activeProjectId.value = projectId
        _lastExportValidation.value = null
    }

    fun clearBanner() {
        _statusBanner.value = null
    }

    private fun isTransportOrAuthError(message: String?): Boolean {
        if (message.isNullOrBlank()) return false
        val lower = message.lowercase()
        return lower.contains("connection failed") ||
            lower.contains("http 404") ||
            lower.contains("http 401") ||
            lower.contains("http 429") ||
            lower.contains("ngrok") ||
            lower.contains("unreachable") ||
            lower.contains("timed out") ||
            lower.contains("handshake")
    }

    fun refreshWorkerHealthIfConfigured(force: Boolean = false) {
        if (!force && _workerHealth.value != null) return
        if (!healthRefreshInFlight.compareAndSet(false, true)) return
        viewModelScope.launch {
            try {
                val saved = repo.studioSettings.firstOrNull()
                if (saved != null && saved.workerBaseUrl.isNotBlank() && saved.workerToken.isNotBlank()) {
                    repo.testWorkerHealth()
                        .onSuccess { health ->
                            _workerHealth.value = health
                            _workerConnectionError.value = null
                        }
                        .onFailure { err ->
                            _workerHealth.value = null
                            _workerConnectionError.value = err.message ?: "Saved worker unreachable"
                        }
                }
            } finally {
                healthRefreshInFlight.set(false)
            }
        }
    }

    fun runShortActorVisualProof(
        projectId: String? = null,
        promptOverride: String? = null,
        resolutionOverride: ResolutionPreset? = null
    ) {
        viewModelScope.launch {
            _isBusy.value = true
            try {
                val proof = repo.runPhotorealisticActorProof(projectId, promptOverride, resolutionOverride)
                _photorealisticProofResult.value = proof
                repo.lastVerifiedWorkerHealth?.let { live ->
                    _workerHealth.value = live
                    _workerConnectionError.value = null
                }
                if (proof.verified && proof.isPhotorealistic) {
                    val dur = if (proof.finalDurationSec > 0f) proof.finalDurationSec else proof.durationSec
                    _statusBanner.value = "Photorealistic Actor Proof PASSED (${String.format("%.2f", dur)}s • ${proof.nativeResolution})"
                } else {
                    if (isTransportOrAuthError(proof.message) || proof.blockers.any { isTransportOrAuthError(it) }) {
                        _workerHealth.value = null
                        _workerConnectionError.value = proof.blockers.firstOrNull { isTransportOrAuthError(it) } ?: proof.message
                    }
                    _statusBanner.value = proof.message
                }
            } catch (t: Throwable) {
                Log.e(TAG, "runShortActorVisualProof failed", t)
                val cleanErr = repo.classifyWorkerError(t)
                _workerHealth.value = null
                _workerConnectionError.value = cleanErr
                _statusBanner.value = "Actor proof failed: $cleanErr"
            } finally {
                _isBusy.value = false
            }
        }
    }

    fun refreshTelemetry() {
        _hardwareCaps.value = repo.probeHardware()
        _usedStorageBytes.value = repo.getUsedStorageBytes()
    }

    fun runMobileGpuBenchmark() {
        if (_isBenchmarkRunning.value) return
        val job = viewModelScope.launch {
            _isBenchmarkRunning.value = true
            _benchmarkProgress.value = "Starting safe hardware diagnostic & cooperative compute..."
            try {
                val (report, coopResult) = app.mobileComputeEngine.runCooperativeBenchmarkSuite(
                    onStageProgress = { msg -> _benchmarkProgress.value = msg }
                )
                _hardwareBenchmarkReport.value = report
                _hardwareCaps.value = repo.probeHardware()
                _statusBanner.value = if (report.abortedForThermalSafety) {
                    report.abortReason ?: "Benchmark stopped for thermal safety."
                } else {
                    "Benchmark finished in ${report.totalDurationMs} ms • Compute: ${coopResult.usedBackend.displayName} (${String.format("%.2f", coopResult.megaPixelsPerSec)} MPix/s)."
                }
            } catch (t: Throwable) {
                if (t is kotlinx.coroutines.CancellationException) {
                    _statusBanner.value = "Benchmark stopped cleanly."
                } else {
                    Log.e(TAG, "runMobileGpuBenchmark failed", t)
                    _statusBanner.value = "Benchmark failed: ${t.message ?: t::class.java.simpleName}"
                }
            } finally {
                _benchmarkProgress.value = null
                _isBenchmarkRunning.value = false
            }
        }
        app.mobileComputeEngine.trackJob(job)
    }

    fun runLocalAiInferenceTest(modelId: String = "fl-micronet-int8") {
        if (_isBenchmarkRunning.value) return
        val job = viewModelScope.launch {
            _isBenchmarkRunning.value = true
            _benchmarkProgress.value = "Running quantized local AI inference test..."
            try {
                val res = app.mobileComputeEngine.runLocalAiInferenceTest(modelId = modelId)
                _statusBanner.value = res.verdict
            } catch (t: Throwable) {
                if (t is kotlinx.coroutines.CancellationException) {
                    _statusBanner.value = "AI inference stopped cleanly."
                } else {
                    Log.e(TAG, "runLocalAiInferenceTest failed", t)
                    _statusBanner.value = "AI inference failed: ${t.message ?: t::class.java.simpleName}"
                }
            } finally {
                _benchmarkProgress.value = null
                _isBenchmarkRunning.value = false
            }
        }
        app.mobileComputeEngine.trackJob(job)
    }

    fun setAutoComputeEnabled(enabled: Boolean) {
        viewModelScope.launch {
            repo.setAutoComputeEnabled(enabled)
            val safeMode = settings.value.safeModeEnabled
            val updated = app.mobileComputeEngine.applySettingsChange(enabled, safeMode)
            _statusBanner.value = updated.selectionReason
        }
    }

    fun setSafeModeEnabled(enabled: Boolean) {
        viewModelScope.launch {
            repo.setSafeModeEnabled(enabled)
            val autoCompute = settings.value.autoComputeEnabled
            val updated = app.mobileComputeEngine.applySettingsChange(autoCompute, enabled)
            _statusBanner.value = updated.selectionReason
        }
    }

    fun stopMobileComputeTask() {
        app.mobileComputeEngine.stopCurrentTask()
        _isBenchmarkRunning.value = false
        _benchmarkProgress.value = null
        _statusBanner.value = "Mobile compute task stopped safely."
    }

    fun importLocalQuantizedModel(uri: android.net.Uri) {
        viewModelScope.launch {
            app.mobileComputeEngine.importLocalModel(uri)
                .onSuccess { info ->
                    _statusBanner.value = "Imported ${info.name} (${info.quantization.label}, ${info.parameterCount} params)."
                }
                .onFailure { err ->
                    _statusBanner.value = err.message ?: "Unable to import local model."
                }
        }
    }

    fun createProjectAndStoryboard(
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
        fps: FpsPreset = FpsPreset.FPS_24,
        colorGrade: ColorGradePreset = ColorGradePreset.TEAL_ORANGE,
        ambientSound: AmbientSoundPreset = AmbientSoundPreset.MOUNTAIN_WIND,
        onCreated: (String) -> Unit
    ) {
        if (prompt.isBlank()) {
            _statusBanner.value = "Please enter a prompt before generating a storyboard."
            return
        }
        viewModelScope.launch {
            _isBusy.value = true
            try {
                val id = repo.createProjectWithStoryboard(
                    title = title,
                    prompt = prompt,
                    mode = mode,
                    targetMinutes = targetMinutes,
                    sceneDurationSec = sceneDurationSec,
                    resolution = resolution,
                    aspectRatio = aspectRatio,
                    visualStyle = visualStyle.label,
                    voiceLanguage = voiceLanguage,
                    musicMood = musicMood,
                    referenceImageUri = referenceImageUri,
                    preferredCamera = cameraMotion,
                    fps = fps,
                    colorGrade = colorGrade,
                    ambientSound = ambientSound
                )
                _activeProjectId.value = id
                _statusBanner.value = "Storyboard created via FL-Scene Intelligence (${fps.fps} FPS, ${resolution.label})."
                refreshTelemetry()
                onCreated(id)
            } catch (t: Throwable) {
                _statusBanner.value = "Storyboard error: ${t.message}"
            } finally {
                _isBusy.value = false
            }
        }
    }

    fun updateScene(scene: SceneEntity, prompt: String, subtitle: String, camera: CameraMotionPreset) {
        viewModelScope.launch {
            repo.updateScenePromptAndSubtitle(scene, prompt, subtitle, camera)
            _statusBanner.value = "Updated ${scene.title}."
        }
    }

    fun createAndAutoGenerateFilm(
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
        fps: FpsPreset = FpsPreset.FPS_24,
        colorGrade: ColorGradePreset = ColorGradePreset.TEAL_ORANGE,
        ambientSound: AmbientSoundPreset = AmbientSoundPreset.MOUNTAIN_WIND,
        onCreated: (String) -> Unit
    ) {
        if (prompt.isBlank()) {
            _statusBanner.value = "Please enter a prompt to generate a film."
            return
        }
        viewModelScope.launch {
            _isBusy.value = true
            try {
                val id = repo.createProjectWithStoryboard(
                    title = title,
                    prompt = prompt,
                    mode = mode,
                    targetMinutes = targetMinutes,
                    sceneDurationSec = sceneDurationSec,
                    resolution = resolution,
                    aspectRatio = aspectRatio,
                    visualStyle = visualStyle.label,
                    voiceLanguage = voiceLanguage,
                    musicMood = musicMood,
                    referenceImageUri = referenceImageUri,
                    preferredCamera = cameraMotion,
                    fps = fps,
                    colorGrade = colorGrade,
                    ambientSound = ambientSound
                )
                _activeProjectId.value = id
                refreshTelemetry()
                onCreated(id)
                _isBusy.value = false
                startUnifiedFilm(id)
            } catch (t: Throwable) {
                Log.e(TAG, "createAndAutoGenerateFilm setup error", t)
                _statusBanner.value = "Generation setup error: ${t.message ?: t::class.java.simpleName}"
                _isBusy.value = false
            }
        }
    }

    fun startUnifiedFilm(projectId: String) {
        if (activeSynthJob?.isActive == true) {
            Log.w(TAG, "startUnifiedFilm skipped: another generation job is already active")
            _statusBanner.value = "Another generation task is currently running. Pause or cancel it first."
            return
        }
        pauseRequested.set(false)
        cancelRequested.set(false)
        activeSynthJob = viewModelScope.launch {
            _isBusy.value = true
            try {
                repo.runUnifiedPipeline(
                    projectId = projectId,
                    shouldPause = { pauseRequested.get() },
                    shouldCancel = { cancelRequested.get() },
                    onWorkerUpdate = { _workerJobState.value = it }
                ).onSuccess { validation ->
                    repo.lastVerifiedWorkerHealth?.let { live ->
                        _workerHealth.value = live
                        _workerConnectionError.value = null
                    }
                    _lastExportValidation.value = validation
                    _statusBanner.value = "Film Ready: ${validation.message}"
                    refreshTelemetry()
                }.onFailure { err ->
                    Log.e(TAG, "startUnifiedFilm failed for $projectId", err)
                    val msg = err.message?.takeIf { it.isNotBlank() }
                        ?: "Generation stopped [${err::class.java.simpleName}]"
                    if (isTransportOrAuthError(msg)) {
                        _workerHealth.value = null
                        _workerConnectionError.value = msg
                    } else {
                        repo.lastVerifiedWorkerHealth?.let { live ->
                            _workerHealth.value = live
                            _workerConnectionError.value = null
                        }
                    }
                    _statusBanner.value = msg
                    refreshTelemetry()
                }
            } finally {
                _isBusy.value = false
            }
        }
    }

    fun startOrResumeSynthesis(projectId: String, singleSceneId: String? = null) {
        if (activeSynthJob?.isActive == true) {
            Log.w(TAG, "startOrResumeSynthesis skipped: activeSynthJob is already running")
            _statusBanner.value = "Another generation task is currently running."
            return
        }
        pauseRequested.set(false)
        cancelRequested.set(false)
        activeSynthJob = viewModelScope.launch {
            _isBusy.value = true
            try {
                val resultStatus = repo.synthesizeScenes(
                    projectId = projectId,
                    onlySceneId = singleSceneId,
                    shouldCancel = { cancelRequested.get() },
                    shouldPause = { pauseRequested.get() }
                )
                if (resultStatus == com.example.data.model.ProjectStatus.FAILED) {
                    val errDetail = repo.observeProject(projectId).firstOrNull()?.errorMessage
                    _statusBanner.value = errDetail ?: "FL-Tiny synthesis failed; inspect scene diagnostics."
                } else {
                    _statusBanner.value = "On-device FL-Tiny Structural Synth: ${resultStatus.label}"
                }
                refreshTelemetry()
            } catch (t: Throwable) {
                Log.e(TAG, "startOrResumeSynthesis exception for $projectId", t)
                _statusBanner.value = "Synthesis failed: ${t.message ?: t::class.java.simpleName}"
                refreshTelemetry()
            } finally {
                _isBusy.value = false
            }
        }
    }

    fun pauseSynthesis() {
        pauseRequested.set(true)
        _statusBanner.value = "Pausing cleanly after current window..."
    }

    fun cancelSynthesis() {
        cancelRequested.set(true)
        _statusBanner.value = "Cancelling active generation..."
    }

    fun generateVoiceAndSubtitles(projectId: String) {
        viewModelScope.launch {
            _isBusy.value = true
            try {
                val (_, note) = repo.generateVoiceAndSubtitles(projectId)
                _statusBanner.value = note
                refreshTelemetry()
            } catch (t: Throwable) {
                _statusBanner.value = "Voice/SRT error: ${t.message}"
            } finally {
                _isBusy.value = false
            }
        }
    }

    fun renderFinalMp4(projectId: String) {
        viewModelScope.launch {
            _isBusy.value = true
            try {
                val validation = repo.renderAndValidateFinalMp4(projectId)
                _lastExportValidation.value = validation
                _statusBanner.value = validation.message
                refreshTelemetry()
            } catch (t: Throwable) {
                _statusBanner.value = "Render failed: ${t.message}"
            } finally {
                _isBusy.value = false
            }
        }
    }

    fun observeProjectById(projectId: String) = repo.observeProject(projectId)

    fun showMessage(message: String) {
        _statusBanner.value = message
    }

    fun renameProject(projectId: String, newTitle: String) {
        viewModelScope.launch {
            repo.renameProject(projectId, newTitle)
                .onSuccess { updatedTitle ->
                    _statusBanner.value = "Renamed project to \"$updatedTitle\"."
                }
                .onFailure { err ->
                    _statusBanner.value = err.message ?: "Unable to rename project."
                }
        }
    }

    fun exportProjectMp4(projectId: String, destinationUri: android.net.Uri) {
        viewModelScope.launch {
            _isBusy.value = true
            val exportRes = if (projectId == PROOF_PREVIEW_PROJECT_ID) {
                val proof = _photorealisticProofResult.value
                val durMs = ((proof?.finalDurationSec ?: proof?.durationSec ?: 2f) * 1000f).toLong().coerceAtLeast(1000L)
                repo.exportFileToUri(
                    sourcePath = proof?.proofMp4Path.orEmpty(),
                    destinationUri = destinationUri,
                    fallbackDurationMs = durMs,
                    fallbackResolution = proof?.nativeResolution?.ifBlank { "854x480" } ?: "854x480"
                )
            } else {
                repo.exportMp4ToUri(projectId, destinationUri)
            }
            exportRes
                .onSuccess { bytes ->
                    _statusBanner.value = "Exported MP4 (${com.example.engine.VideoMediaInspector.formatFileSize(bytes)}) cleanly."
                }
                .onFailure { err ->
                    Log.e(TAG, "exportProjectMp4 failed for $projectId", err)
                    _statusBanner.value = "Export failed: ${err.message ?: err::class.java.simpleName}"
                }
            _isBusy.value = false
        }
    }

    fun deleteProject(projectId: String) {
        viewModelScope.launch {
            if (projectId == PROOF_PREVIEW_PROJECT_ID) {
                val path = _photorealisticProofResult.value?.proofMp4Path
                if (!path.isNullOrBlank()) {
                    runCatching { java.io.File(path).delete() }
                }
                _photorealisticProofResult.value = null
                _statusBanner.value = "Proof preview deleted."
                return@launch
            }
            repo.deleteProject(projectId)
            if (_activeProjectId.value == projectId) {
                _activeProjectId.value = null
            }
            refreshTelemetry()
            _statusBanner.value = "Project and local media deleted."
        }
    }

    fun cleanupTempFiles() {
        val freed = repo.cleanupTempFiles()
        refreshTelemetry()
        _statusBanner.value = "Cleaned ${freed / 1024} KB of temporary files."
    }

    fun saveWorkerSettings(url: String, token: String) {
        viewModelScope.launch {
            repo.updateWorkerSettings(url, token)
            _workerHealth.value = null
            _workerConnectionError.value = null
            _statusBanner.value = "Worker settings saved (URL normalized). Tap Test Health to verify live status."
        }
    }

    fun saveAndTestWorkerConnection(url: String, token: String) {
        viewModelScope.launch {
            _isBusy.value = true
            val res = repo.saveAndTestWorkerConnection(url, token)
            res.onSuccess { health ->
                _workerHealth.value = health
                _workerConnectionError.value = null
                val readyTag = if (health.photorealisticReady || health.inferenceReady == true) "GPU AI Ready" else "Needs CUDA/Weights"
                _statusBanner.value = "Connected: ${health.gpuDevice.ifBlank { health.capabilities.deviceName }} ($readyTag)"
            }.onFailure { err ->
                _workerHealth.value = null
                val msg = err.message ?: "Worker unreachable"
                _workerConnectionError.value = msg
                _statusBanner.value = "Worker unreachable: $msg"
            }
            _isBusy.value = false
        }
    }

    fun testWorkerConnection() {
        viewModelScope.launch {
            _isBusy.value = true
            val res = repo.testWorkerHealth()
            res.onSuccess { health ->
                _workerHealth.value = health
                _workerConnectionError.value = null
                val modelTag = if (health.learnedModelReady || health.photorealisticReady) "GPU AI Ready" else "Untrained Worker"
                _statusBanner.value = "Connected: ${health.engine} ($modelTag)"
            }.onFailure { err ->
                _workerHealth.value = null
                val msg = err.message ?: "Worker unreachable"
                _workerConnectionError.value = msg
                _statusBanner.value = "Worker unreachable: $msg"
            }
            _isBusy.value = false
        }
    }

    fun pairWorkerWithCode(rawUrl: String, pairingCode: String) {
        viewModelScope.launch {
            _isBusy.value = true
            repo.pairWorkerWithCode(rawUrl, pairingCode)
                .onSuccess { health ->
                    _workerHealth.value = health
                    _workerConnectionError.value = null
                    _statusBanner.value = "Paired & Connected: ${health.gpuDevice.ifBlank { health.capabilities.deviceName }} (${health.tokenFingerprint})"
                }
                .onFailure { err ->
                    _workerHealth.value = null
                    val msg = err.message ?: "Pairing failed"
                    _workerConnectionError.value = msg
                    _statusBanner.value = "Pairing failed: $msg"
                }
            _isBusy.value = false
        }
    }

    fun rotateWorkerToken() {
        viewModelScope.launch {
            _isBusy.value = true
            repo.rotateWorkerToken()
                .onSuccess { fingerprint ->
                    repo.testWorkerHealth()
                        .onSuccess { health ->
                            _workerHealth.value = health
                            _workerConnectionError.value = null
                        }
                        .onFailure { err ->
                            _workerHealth.value = null
                            _workerConnectionError.value = err.message
                        }
                    _statusBanner.value = "Worker token rotated ($fingerprint). Old tokens invalidated."
                }
                .onFailure { err ->
                    _statusBanner.value = "Token rotation failed: ${err.message}"
                }
            _isBusy.value = false
        }
    }

    fun runLearnedWorkerPipeline(projectId: String, retryFailed: Boolean = false) {
        viewModelScope.launch {
            _isBusy.value = true
            val retryId = if (retryFailed) _workerJobState.value?.jobId else null
            repo.runLearnedWorkerGeneration(
                projectId = projectId,
                retryExistingJobId = retryId,
                onJobUpdate = { _workerJobState.value = it }
            ).onSuccess { validation ->
                _lastExportValidation.value = validation
                _statusBanner.value = "Learned AI MP4 Ready: ${validation.message}"
                refreshTelemetry()
            }.onFailure { err ->
                if (isTransportOrAuthError(err.message)) {
                    _workerHealth.value = null
                    _workerConnectionError.value = err.message
                }
                _statusBanner.value = "Worker AI error: ${err.message}"
            }
            _isBusy.value = false
        }
    }

    fun dispatchToWorker(projectId: String) {
        viewModelScope.launch {
            _isBusy.value = true
            repo.dispatchStoryboardToWorker(projectId)
                .onSuccess { msg -> _statusBanner.value = msg }
                .onFailure { err ->
                    if (isTransportOrAuthError(err.message)) {
                        _workerHealth.value = null
                        _workerConnectionError.value = err.message
                    }
                    _statusBanner.value = "Worker dispatch failed: ${err.message}"
                }
            _isBusy.value = false
        }
    }

    fun queueTrainingJob(datasetName: String, sampleCount: Int, epochs: Int) {
        viewModelScope.launch {
            repo.registerDatasetTrainingPlan(datasetName, sampleCount, epochs)
            _statusBanner.value = "Training plan queued. Execute on GPU worker via fl_vision.training.train."
        }
    }

    fun toggleDarkTheme(enabled: Boolean) {
        viewModelScope.launch {
            repo.setDarkTheme(enabled)
        }
    }
}
