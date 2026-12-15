package com.example.data.repository

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.util.Log
import com.example.data.local.FaceLookDatabase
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
import com.example.data.model.ProjectStatus
import com.example.data.model.ResolutionPreset
import com.example.data.model.SceneStatus
import com.example.data.model.VisualStylePreset
import com.example.data.model.VoiceLanguage
import com.example.data.preferences.StudioSettingsRepository
import com.example.data.remote.FlWorkerApi
import com.example.data.remote.WorkerHealthResponse
import com.example.data.remote.WorkerProofRequest
import com.example.data.remote.WorkerProofResponse
import com.example.data.remote.WorkerStoryboardRequest
import com.example.engine.FlCinemaEngine
import com.example.engine.FlDirectorEngine
import com.example.engine.FlRenderEngine
import com.example.engine.FlSceneIntelligence
import com.example.engine.FlVisionCore
import com.example.engine.FlVoiceAndSubtitleEngine
import com.example.engine.VideoMediaInspector
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.withContext
import retrofit2.HttpException
import java.io.File
import java.io.RandomAccessFile
import java.net.ConnectException
import java.net.SocketTimeoutException
import java.net.UnknownHostException
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.UUID
import javax.net.ssl.SSLException

class VisionRepository(
    private val context: Context,
    private val db: FaceLookDatabase,
    private val settings: StudioSettingsRepository,
    private val visionCore: FlVisionCore,
    private val sceneIntelligence: FlSceneIntelligence,
    private val voiceEngine: FlVoiceAndSubtitleEngine,
    private val renderEngine: FlRenderEngine
) {
    companion object {
        private const val TAG = "VisionRepository"
    }

    @Volatile
    var lastVerifiedWorkerHealth: WorkerHealthResponse? = null
        private set

    val allProjects: Flow<List<ProjectEntity>> = db.projectDao().observeAllProjects()
    val recentJobs: Flow<List<GenerationJobEntity>> = db.generationJobDao().observeRecentJobs()
    val models: Flow<List<ModelVersionEntity>> = db.modelRegistryDao().observeModels()
    val trainingJobs: Flow<List<TrainingJobEntity>> = db.trainingJobDao().observeTrainingJobs()
    val studioSettings = settings.settingsFlow

    fun observeProject(projectId: String): Flow<ProjectEntity?> = db.projectDao().observeProject(projectId)
    fun observeScenes(projectId: String): Flow<List<SceneEntity>> = db.sceneDao().observeScenes(projectId)

    fun probeHardware(): HardwareCapabilities = visionCore.probeHardware()
    fun getUsedStorageBytes(): Long = visionCore.calculateUsedStorageBytes()
    fun cleanupTempFiles(): Long = visionCore.cleanupTempFiles()

    suspend fun ensureSeededModels() {
        FaceLookDatabase.seedInitialModels(db.modelRegistryDao())
    }

    suspend fun createProjectWithStoryboard(
        title: String,
        prompt: String,
        mode: ProjectMode,
        targetMinutes: Int,
        sceneDurationSec: Int,
        resolution: ResolutionPreset,
        aspectRatio: AspectRatioPreset,
        visualStyle: String,
        voiceLanguage: VoiceLanguage,
        musicMood: String,
        referenceImageUri: String?,
        preferredCamera: CameraMotionPreset?,
        fps: FpsPreset = FpsPreset.FPS_24,
        colorGrade: ColorGradePreset = ColorGradePreset.TEAL_ORANGE,
        ambientSound: AmbientSoundPreset = AmbientSoundPreset.MOUNTAIN_WIND
    ): String = withContext(Dispatchers.IO) {
        val projectId = "fl_${UUID.randomUUID().toString().take(8)}"
        val projectTitle = title.ifBlank { "FaceLook Film ${projectId.takeLast(4)}" }
        val resolvedMinutes = sceneIntelligence.resolveRequestedTargetMinutes(prompt, targetMinutes, projectTitle)
        val aiSceneProfile = sceneIntelligence.analyzeSceneProfileWithMobileCompute(prompt)
        val now = System.currentTimeMillis()
        val (screenplay, scenes) = sceneIntelligence.directAndDecomposeStoryboard(
            projectId = projectId,
            title = projectTitle,
            prompt = prompt,
            targetMinutes = resolvedMinutes,
            sceneDurationSec = sceneDurationSec,
            visualStyle = visualStyle,
            voiceLanguage = voiceLanguage,
            preferredCamera = preferredCamera
        )
        val projectDir = visionCore.getProjectDir(projectId)
        FlDirectorEngine.saveScreenplay(projectDir, screenplay)
        val bible = screenplay.characterBibleSummary()

        val project = ProjectEntity(
            id = projectId,
            title = projectTitle,
            prompt = prompt.trim(),
            mode = mode.id,
            targetMinutes = resolvedMinutes,
            sceneDurationSec = sceneDurationSec,
            resolutionLabel = resolution.label,
            aspectRatioLabel = aspectRatio.label,
            visualStyle = visualStyle,
            voiceLanguage = voiceLanguage.code,
            musicMood = musicMood,
            referenceImageUri = referenceImageUri,
            characterBible = bible,
            status = ProjectStatus.STORYBOARDED.id,
            completedScenes = 0,
            totalScenes = scenes.size,
            finalMp4Path = null,
            srtPath = null,
            voiceAudioPath = null,
            errorMessage = null,
            fps = fps.fps,
            colorGrade = colorGrade.id,
            ambientSound = ambientSound.id,
            qcReportJson = null,
            createdAt = now,
            updatedAt = now
        )
        db.projectDao().upsertProject(project)
        scenes.chunked(50).forEach { batch -> db.sceneDao().upsertScenes(batch) }
        logJob(
            projectId = projectId,
            jobType = "storyboard",
            computeTarget = if (aiSceneProfile.usedMobileAiRuntime) "FL-Director + Mobile AI Quantized Runtime" else "FL-Director + FL-Scene Intelligence",
            status = "completed",
            progress = 1f,
            message = "Directed ${screenplay.cast.size} cast & ${scenes.size} scenes (${resolvedMinutes}m @ ${sceneDurationSec}s/scene, ${screenplay.genre}, energy=${String.format("%.2f", aiSceneProfile.energyScore)})"
        )
        projectId
    }

    suspend fun updateScenePromptAndSubtitle(scene: SceneEntity, newPrompt: String, newSubtitle: String, newCamera: CameraMotionPreset) {
        val updated = scene.copy(
            visualPrompt = newPrompt.trim(),
            subtitleText = newSubtitle.trim(),
            cameraMotion = newCamera.id
        )
        db.sceneDao().updateScene(updated)
    }

    suspend fun synthesizeScenes(
        projectId: String,
        onlySceneId: String? = null,
        shouldCancel: () -> Boolean = { false },
        shouldPause: () -> Boolean
    ): ProjectStatus = withContext(Dispatchers.IO) {
        val project = db.projectDao().getProject(projectId) ?: run {
            Log.e(TAG, "synthesizeScenes failed: projectId=$projectId not found")
            return@withContext ProjectStatus.FAILED
        }
        val scenes = db.sceneDao().getScenes(projectId).sortedBy { it.sceneIndex }.toMutableList()
        if (scenes.isEmpty()) {
            val emptyErr = "Storyboard has 0 scenes for '${project.title}'. Recreate storyboard before synthesizing."
            Log.e(TAG, emptyErr)
            db.projectDao().upsertProject(
                project.copy(
                    status = ProjectStatus.FAILED.id,
                    errorMessage = emptyErr,
                    updatedAt = System.currentTimeMillis()
                )
            )
            logJob(projectId, "scene_synth", "FL-Tiny Structural Synth", "failed", 0f, emptyErr)
            return@withContext ProjectStatus.FAILED
        }

        val resPreset = ResolutionPreset.fromLabel(project.resolutionLabel)
        if (VisualStylePreset.requiresPhotorealisticBackend(project.visualStyle, project.prompt)) {
            val readiness = FlCinemaEngine.evaluatePhotorealisticReadiness(
                hardwareCaps = visionCore.probeHardware(),
                workerHealth = null,
                targetResolution = resPreset
            )
            val gateMsg = FlCinemaEngine.buildPhotorealisticBlockedError(readiness, project.visualStyle, resPreset)
            Log.w(TAG, "Blocked FL-Tiny 2.5D cartoon synth for photorealistic request $projectId: $gateMsg")
            db.projectDao().upsertProject(
                project.copy(
                    status = ProjectStatus.FAILED.id,
                    errorMessage = gateMsg,
                    updatedAt = System.currentTimeMillis()
                )
            )
            logJob(projectId, "scene_synth", "Anti-Cartoon Live-Action Gate", "failed", 0f, gateMsg)
            throw IllegalStateException(gateMsg)
        }
        if (resPreset.requiresTrainedDit) {
            val gateMsg = "${resPreset.label} requires trained FL-DiT 1.0 + GPU worker (${resPreset.minGpuVramMb} MB VRAM). " +
                "On-device FL-Tiny Synth supports up to 480p SD only."
            Log.w(TAG, "Blocked local synth for $projectId: $gateMsg")
            db.projectDao().upsertProject(
                project.copy(
                    status = ProjectStatus.FAILED.id,
                    errorMessage = gateMsg,
                    updatedAt = System.currentTimeMillis()
                )
            )
            logJob(projectId, "scene_synth", "FL-DiT Hardware Gate", "failed", 0f, gateMsg)
            throw IllegalStateException(gateMsg)
        }
        val arPreset = AspectRatioPreset.entries.firstOrNull { it.label == project.aspectRatioLabel } ?: AspectRatioPreset.LANDSCAPE_16_9
        val (width, height) = arPreset.dimensionsFor(resPreset.shortSidePx)
        val projectDir = visionCore.getProjectDir(projectId)
        val screenplay = ensureProjectScreenplay(project, scenes, projectDir)
        if (project.voiceAudioPath.isNullOrBlank() || !File(project.voiceAudioPath).exists()) {
            runCatching { generateVoiceAndSubtitles(projectId) }
        }
        val speechEnvelope = loadLipSyncEnvelope(projectDir)

        val jobId = "job_${UUID.randomUUID().toString().take(8)}"
        val startMs = System.currentTimeMillis()
        db.projectDao().upsertProject(project.copy(status = ProjectStatus.GENERATING.id, errorMessage = null, updatedAt = startMs))
        db.generationJobDao().upsertJob(
            GenerationJobEntity(
                id = jobId,
                projectId = projectId,
                jobType = if (onlySceneId != null) "scene_regen" else "scene_synth",
                computeTarget = "FL-Tiny 2.5D Character Cinema (On-Device)",
                status = "running",
                progress = 0f,
                logMessage = "Synthesizing ${if (onlySceneId != null) "selected scene" else "${scenes.size} scenes"} at ${width}x$height",
                createdAt = startMs,
                updatedAt = startMs
            )
        )

        val qcSampleDir = File(projectDir, ".qc_samples").apply { mkdirs() }
        var prevTailBitmap: Bitmap? = null
        var failureMsg: String? = null
        try {
            var runningOffsetSec = 0f
            for (i in scenes.indices) {
                val sc = scenes[i]
                val sceneStartOffset = runningOffsetSec
                runningOffsetSec += sc.durationSec.toFloat()

                if (onlySceneId != null && sc.id != onlySceneId) continue
                if (onlySceneId == null && sc.status == SceneStatus.COMPLETED.id && !sc.clipPath.isNullOrBlank() && File(sc.clipPath).exists()) {
                    val savedTail = File(qcSampleDir, "${sc.id}_tail.png")
                    if (savedTail.exists()) {
                        prevTailBitmap?.recycle()
                        prevTailBitmap = BitmapFactory.decodeFile(savedTail.absolutePath)
                    }
                    continue
                }
                if (shouldCancel()) {
                    val doneCount = scenes.count { it.status == SceneStatus.COMPLETED.id }
                    db.projectDao().upsertProject(
                        project.copy(
                            status = ProjectStatus.CANCELLED.id,
                            completedScenes = doneCount,
                            updatedAt = System.currentTimeMillis()
                        )
                    )
                    db.generationJobDao().upsertJob(
                        GenerationJobEntity(
                            id = jobId,
                            projectId = projectId,
                            jobType = "scene_synth",
                            computeTarget = "FL-Tiny Structural Synth",
                            status = "cancelled",
                            progress = doneCount.toFloat() / scenes.size.toFloat(),
                            logMessage = "Cancelled at $doneCount/${scenes.size} scenes",
                            createdAt = startMs,
                            updatedAt = System.currentTimeMillis()
                        )
                    )
                    return@withContext ProjectStatus.CANCELLED
                }
                if (shouldPause()) {
                    val doneCount = scenes.count { it.status == SceneStatus.COMPLETED.id }
                    db.projectDao().upsertProject(
                        project.copy(
                            status = ProjectStatus.PAUSED.id,
                            completedScenes = doneCount,
                            updatedAt = System.currentTimeMillis()
                        )
                    )
                    db.generationJobDao().upsertJob(
                        GenerationJobEntity(
                            id = jobId,
                            projectId = projectId,
                            jobType = "scene_synth",
                            computeTarget = "FL-Tiny Structural Synth",
                            status = "paused",
                            progress = doneCount.toFloat() / scenes.size.toFloat(),
                            logMessage = "Paused at $doneCount/${scenes.size} scenes",
                            createdAt = startMs,
                            updatedAt = System.currentTimeMillis()
                        )
                    )
                    return@withContext ProjectStatus.PAUSED
                }

                // Load previous scene's tail frame for continuity if regenerating a single scene
                if (prevTailBitmap == null && i > 0) {
                    val prevTailFile = File(qcSampleDir, "${scenes[i - 1].id}_tail.png")
                    if (prevTailFile.exists()) {
                        prevTailBitmap = BitmapFactory.decodeFile(prevTailFile.absolutePath)
                    }
                }

                val runningScene = sc.copy(status = SceneStatus.RUNNING.id, lastError = null)
                scenes[i] = runningScene
                db.sceneDao().updateScene(runningScene)

                val clipFile = File(projectDir, "${sc.id}.mp4")
                val sceneDir = screenplay.scenes.getOrNull(sc.sceneIndex)
                var nextTailBitmap: Bitmap? = null
                try {
                    renderEngine.synthesizeSceneClip(
                        scene = runningScene,
                        width = width,
                        height = height,
                        visualStyle = project.visualStyle,
                        referenceImageUri = project.referenceImageUri,
                        outputClipFile = clipFile,
                        fps = project.fps,
                        colorGradeId = project.colorGrade,
                        prevSceneTailBitmap = prevTailBitmap,
                        onTailFrameReady = { tail ->
                            nextTailBitmap = tail
                            runCatching {
                                File(qcSampleDir, "${sc.id}_tail.png").outputStream().use { os ->
                                    tail.compress(Bitmap.CompressFormat.PNG, 90, os)
                                }
                            }
                        },
                        onVerificationSamplesReady = { samples ->
                            try {
                                qcSampleDir.listFiles { f -> f.name.startsWith("${sc.id}_s") }?.forEach { it.delete() }
                                samples.forEachIndexed { sIdx, bmp ->
                                    File(qcSampleDir, "${sc.id}_s${sIdx}.png").outputStream().use { os ->
                                        bmp.compress(Bitmap.CompressFormat.PNG, 90, os)
                                    }
                                    bmp.recycle()
                                }
                            } catch (e: Throwable) {
                                samples.forEach { it.recycle() }
                                Log.w(TAG, "Failed saving QC verification samples: ${e.message}")
                            }
                        },
                        cast = screenplay.cast,
                        sceneDirection = sceneDir,
                        speechEnvelope = speechEnvelope,
                        sceneStartOffsetSec = sceneStartOffset
                    )
                    if (nextTailBitmap != null) {
                        prevTailBitmap?.recycle()
                        prevTailBitmap = nextTailBitmap
                    }
                    if (!clipFile.exists() || clipFile.length() < 32L) {
                        throw IllegalStateException("Encoded clip missing or empty")
                    }
                    val doneScene = runningScene.copy(
                        status = SceneStatus.COMPLETED.id,
                        clipPath = clipFile.absolutePath,
                        lastError = null
                    )
                    scenes[i] = doneScene
                    db.sceneDao().updateScene(doneScene)
                } catch (t: Throwable) {
                val excType = t::class.java.simpleName
                val detail = t.message?.takeIf { it.isNotBlank() }
                    ?: t.cause?.message?.takeIf { it.isNotBlank() }
                    ?: "Unknown codec or I/O error"
                val sceneErr = "Scene ${sc.sceneIndex + 1} (${sc.title}) failed [$excType]: $detail"
                Log.e(TAG, sceneErr, t)
                failureMsg = sceneErr
                val failedScene = runningScene.copy(
                    status = SceneStatus.FAILED.id,
                    retryCount = runningScene.retryCount + 1,
                    lastError = sceneErr
                )
                scenes[i] = failedScene
                db.sceneDao().updateScene(failedScene)
            }

            val completedCount = scenes.count { it.status == SceneStatus.COMPLETED.id }
            val prog = completedCount.toFloat() / scenes.size.toFloat()
            db.projectDao().upsertProject(
                project.copy(
                    completedScenes = completedCount,
                    errorMessage = failureMsg,
                    updatedAt = System.currentTimeMillis()
                )
            )
                db.generationJobDao().upsertJob(
                    GenerationJobEntity(
                        id = jobId,
                        projectId = projectId,
                        jobType = "scene_synth",
                        computeTarget = "FL-Tiny Structural Synth",
                        status = if (failureMsg != null) "running_with_errors" else "running",
                        progress = prog,
                        logMessage = failureMsg ?: "Completed $completedCount/${scenes.size} scenes",
                        createdAt = startMs,
                        updatedAt = System.currentTimeMillis()
                    )
                )
            }
        } finally {
            prevTailBitmap?.recycle()
            prevTailBitmap = null
        }

        val finalDone = scenes.count { it.status == SceneStatus.COMPLETED.id }
        val allDone = finalDone == scenes.size
        val nextStatus = when {
            allDone -> ProjectStatus.READY_TO_RENDER
            failureMsg != null -> ProjectStatus.FAILED
            onlySceneId != null -> ProjectStatus.STORYBOARDED
            else -> ProjectStatus.PAUSED
        }
        val finalErr = if (nextStatus == ProjectStatus.FAILED) {
            failureMsg ?: scenes.firstOrNull { !it.lastError.isNullOrBlank() }?.lastError
                ?: "One or more scenes failed during on-device synthesis."
        } else null

        if (finalErr != null) {
            Log.e(TAG, "synthesizeScenes finished with FAILED status for $projectId: $finalErr")
        } else {
            Log.i(TAG, "synthesizeScenes finished for $projectId: $finalDone/${scenes.size} scenes (${nextStatus.id})")
        }

        db.projectDao().upsertProject(
            project.copy(
                status = nextStatus.id,
                completedScenes = finalDone,
                errorMessage = finalErr,
                updatedAt = System.currentTimeMillis()
            )
        )
        db.generationJobDao().upsertJob(
            GenerationJobEntity(
                id = jobId,
                projectId = projectId,
                jobType = "scene_synth",
                computeTarget = "FL-Tiny Structural Synth",
                status = if (allDone) "completed" else "failed",
                progress = finalDone.toFloat() / scenes.size.toFloat(),
                logMessage = finalErr ?: "All $finalDone scenes synthesized & ready for MP4 assembly",
                createdAt = startMs,
                updatedAt = System.currentTimeMillis()
            )
        )
        nextStatus
    }

    suspend fun generateVoiceAndSubtitles(projectId: String): Pair<File, String> = withContext(Dispatchers.IO) {
        val project = db.projectDao().getProject(projectId) ?: throw IllegalStateException("Project not found")
        val scenes = db.sceneDao().getScenes(projectId).sortedBy { it.sceneIndex }
        val projectDir = visionCore.getProjectDir(projectId)
        val lang = VoiceLanguage.fromCode(project.voiceLanguage)
        val screenplay = ensureProjectScreenplay(project, scenes, projectDir)

        try {
            val srtFile = voiceEngine.writeScreenplaySrtFile(screenplay, scenes, File(projectDir, "subtitles.srt"))
            val mixResult = voiceEngine.synthesizeScreenplayFilmAudio(
                screenplay = screenplay,
                scenes = scenes,
                language = lang,
                outWavFile = File(projectDir, "voice_track.wav"),
                ambientKind = project.ambientSound,
                musicMood = project.musicMood
            )
            saveLipSyncEnvelope(projectDir, mixResult.lipSyncEnvelope24Hz)

            db.projectDao().upsertProject(
                project.copy(
                    srtPath = srtFile.absolutePath,
                    voiceAudioPath = mixResult.wavFile.absolutePath,
                    updatedAt = System.currentTimeMillis()
                )
            )
            logJob(
                projectId = projectId,
                jobType = "voice_synth",
                computeTarget = "FL-Voice (${lang.label})",
                status = "completed",
                progress = 1f,
                message = "${mixResult.label} • SRT (${mixResult.spokenDialogueCount} cues)"
            )
            Log.i(TAG, "Multi-character voice & SRT generated for $projectId: ${mixResult.label}")
            srtFile to mixResult.label
        } catch (t: Throwable) {
            val errMsg = "Voice/SRT synthesis failed [${t::class.java.simpleName}]: ${t.message ?: "unknown error"}"
            Log.e(TAG, errMsg, t)
            db.projectDao().upsertProject(
                project.copy(
                    status = ProjectStatus.FAILED.id,
                    errorMessage = errMsg,
                    updatedAt = System.currentTimeMillis()
                )
            )
            logJob(projectId, "voice_synth", "FL-Voice (${lang.label})", "failed", 0f, errMsg)
            throw IllegalStateException(errMsg, t)
        }
    }

    suspend fun renderAndValidateFinalMp4(projectId: String): ExportValidationResult = withContext(Dispatchers.IO) {
        var project = db.projectDao().getProject(projectId) ?: throw IllegalStateException("Project not found")
        val scenes = db.sceneDao().getScenes(projectId).sortedBy { it.sceneIndex }
        val clipFiles = scenes.mapNotNull { sc ->
            sc.clipPath?.let { File(it) }?.takeIf { it.exists() && it.length() > 32L }
        }
        if (clipFiles.size != scenes.size || clipFiles.isEmpty()) {
            val err = "All scenes must be synthesized before final MP4 assembly (${clipFiles.size}/${scenes.size} ready)."
            Log.e(TAG, err)
            db.projectDao().upsertProject(
                project.copy(status = ProjectStatus.FAILED.id, errorMessage = err, updatedAt = System.currentTimeMillis())
            )
            logJob(projectId, "mp4_render", "FL-Render + FL-Cinema QC", "failed", 0f, err)
            throw IllegalStateException(err)
        }

        val projectDir = visionCore.getProjectDir(projectId)
        val existingWav = project.voiceAudioPath?.let { File(it) }?.takeIf { it.exists() && it.length() > 44L }
        if (existingWav == null) {
            generateVoiceAndSubtitles(projectId)
            project = db.projectDao().getProject(projectId) ?: project
        }
        val wavFile = project.voiceAudioPath?.let { File(it) }?.takeIf { it.exists() && it.length() > 44L }
        val screenplay = ensureProjectScreenplay(project, scenes, projectDir)
        val srtPath = if (project.srtPath.isNullOrBlank()) {
            voiceEngine.writeScreenplaySrtFile(screenplay, scenes, File(projectDir, "subtitles.srt")).absolutePath
        } else {
            project.srtPath
        }

        val startMs = System.currentTimeMillis()
        db.projectDao().upsertProject(project.copy(status = ProjectStatus.RENDERING.id, updatedAt = startMs))
        val outMp4 = File(projectDir, "${project.id}_final.mp4")

        val resPreset = ResolutionPreset.fromLabel(project.resolutionLabel)
        val arPreset = AspectRatioPreset.entries.firstOrNull { it.label == project.aspectRatioLabel } ?: AspectRatioPreset.LANDSCAPE_16_9
        val (expW, expH) = arPreset.dimensionsFor(resPreset.shortSidePx)
        val expectedDurationMs = scenes.sumOf { it.durationSec.toLong() } * 1000L

        val isImageToVideo = project.mode == ProjectMode.IMAGE_TO_VIDEO.id || !project.referenceImageUri.isNullOrBlank()
        val refBitmapForQc = project.referenceImageUri?.takeIf { it.isNotBlank() }?.let { uri ->
            renderEngine.loadScaledBitmap(uri, expW, expH)
        }
        val qcSampleDir = File(projectDir, ".qc_samples")
        val qcSampleFiles = scenes.flatMap { sc ->
            qcSampleDir.listFiles { f -> f.name.startsWith("${sc.id}_s") && f.name.endsWith(".png") }
                ?.sortedBy { it.name }
                ?: emptyList()
        }.let { all ->
            if (all.size <= 15) all else {
                val step = maxOf(1, all.size / 15)
                all.filterIndexed { idx, _ -> idx % step == 0 }.take(15)
            }
        }
        val qcSampleBitmaps = qcSampleFiles.mapNotNull { runCatching { BitmapFactory.decodeFile(it.absolutePath) }.getOrNull() }

        try {
            val rawValidation = renderEngine.assembleFinalMp4(
                sceneClipFiles = clipFiles,
                outputMp4File = outMp4,
                fps = project.fps,
                audioWavFile = wavFile
            )
            val nativeLabel = if (isImageToVideo) {
                "FL-Tiny Procedural I2V Motion (Non-Neural, 480p)"
            } else {
                "FL-Tiny 2.5D Character Cinema (On-Device Non-Neural • 480p)"
            }
            val qcReport = FlCinemaEngine.inspectOnDeviceExport(
                mp4File = outMp4,
                expectedWidth = expW,
                expectedHeight = expH,
                expectedFps = project.fps,
                audioWavFile = wavFile,
                isNativeSynthesis = false,
                nativeModelRes = nativeLabel,
                referenceBitmap = refBitmapForQc,
                isImageToVideo = isImageToVideo,
                preCapturedSamples = qcSampleBitmaps,
                engineKind = "procedural_non_neural",
                expectedDurationMs = expectedDurationMs,
                requireEmbeddedAudio = wavFile != null,
                castCount = screenplay.cast.size,
                dialogueCount = screenplay.scenes.sumOf { it.dialogues.size }
            )
            val validation = rawValidation.copy(qcReport = qcReport)
            val containerValid = validation.exists && validation.hasValidMp4Container && validation.sizeBytes > 32L
            val qcPassed = qcReport.passed
            val finalValid = containerValid && qcPassed
            val nextStatus = if (finalValid) ProjectStatus.COMPLETED else ProjectStatus.FAILED
            val errMsg = when {
                finalValid -> null
                !qcPassed -> qcReport.findings.firstOrNull {
                    it.contains("Duration mismatch", ignoreCase = true) ||
                        it.contains("Missing embedded audio", ignoreCase = true) ||
                        it.contains("placeholder", ignoreCase = true) ||
                        it.contains("Zoom", ignoreCase = true) ||
                        it.contains("Static", ignoreCase = true) ||
                        it.contains("drifted", ignoreCase = true) ||
                        it.contains("Verify", ignoreCase = true)
                } ?: qcReport.findings.lastOrNull() ?: "Film quality control verification failed."
                else -> validation.message
            }

            db.projectDao().upsertProject(
                project.copy(
                    status = nextStatus.id,
                    completedScenes = scenes.size,
                    finalMp4Path = if (finalValid) outMp4.absolutePath else null,
                    srtPath = srtPath,
                    voiceAudioPath = wavFile?.absolutePath ?: project.voiceAudioPath,
                    errorMessage = errMsg,
                    qcReportJson = FlCinemaEngine.toJson(qcReport),
                    nativeResolution = qcReport.nativeModelResolution,
                    upscaledResolution = qcReport.upscaledResolution,
                    finalEncodedResolution = qcReport.finalEncodedResolution,
                    updatedAt = System.currentTimeMillis()
                )
            )
            logJob(
                projectId = projectId,
                jobType = "mp4_render",
                computeTarget = if (isImageToVideo) "FL-ImageMotion (Non-Neural) + QC" else "FL-Render + FL-Cinema QC",
                status = if (finalValid) "completed" else "failed",
                progress = 1f,
                message = "${errMsg ?: validation.message} • Audio=${qcReport.audioPresent} • QC ${if (qcReport.passed) "PASSED" else "FAILED"}"
            )
            Log.i(TAG, "Final MP4 render finished for $projectId: status=${nextStatus.id} file=${outMp4.name} (${validation.sizeBytes} bytes, dur=${validation.durationMs}ms, audio=${qcReport.audioPresent})")
            if (!finalValid) {
                throw IllegalStateException(errMsg ?: validation.message)
            }
            validation
        } catch (t: Throwable) {
            val errMsg = "Final MP4 assembly failed [${t::class.java.simpleName}]: ${t.message ?: "unknown muxer error"}"
            Log.e(TAG, errMsg, t)
            db.projectDao().upsertProject(
                project.copy(
                    status = ProjectStatus.FAILED.id,
                    errorMessage = errMsg,
                    updatedAt = System.currentTimeMillis()
                )
            )
            logJob(projectId, "mp4_render", "FL-Render + FL-Cinema QC", "failed", 0f, errMsg)
            throw IllegalStateException(errMsg, t)
        } finally {
            refBitmapForQc?.recycle()
            qcSampleBitmaps.forEach { it.recycle() }
        }
    }

    /**
     * Unified Single-Prompt Continuous Video Pipeline:
     * Executes planning -> continuous generation -> audio/subtitle mix -> MP4 validation automatically.
     * Routes to Self-Hosted Neural Worker (/api/v1/generate) when configured & healthy,
     * otherwise runs the local FL-Tiny baseline end-to-end (capped honestly at 480p SD).
     */
    suspend fun runUnifiedPipeline(
        projectId: String,
        shouldPause: () -> Boolean,
        shouldCancel: () -> Boolean,
        onWorkerUpdate: (com.example.data.remote.WorkerJobStatusResponse) -> Unit = {}
    ): Result<ExportValidationResult> = withContext(Dispatchers.IO) {
        val current = settings.settingsFlow.first()
        val project = db.projectDao().getProject(projectId)
            ?: return@withContext Result.failure(IllegalStateException("Project not found."))

        if (current.workerBaseUrl.isNotBlank()) {
            return@withContext runUnifiedWorkerGeneration(
                project = project,
                shouldPause = shouldPause,
                shouldCancel = shouldCancel,
                onJobUpdate = onWorkerUpdate
            )
        }

        Log.i(TAG, "Starting local pipeline check for projectId=$projectId (${project.totalScenes} scenes @ ${project.resolutionLabel})")
        runCatching {
            val resPreset = ResolutionPreset.fromLabel(project.resolutionLabel)
            if (VisualStylePreset.requiresPhotorealisticBackend(project.visualStyle, project.prompt)) {
                val readiness = FlCinemaEngine.evaluatePhotorealisticReadiness(
                    hardwareCaps = visionCore.probeHardware(),
                    workerHealth = null,
                    targetResolution = resPreset
                )
                val msg = FlCinemaEngine.buildPhotorealisticBlockedError(readiness, project.visualStyle, resPreset)
                db.projectDao().upsertProject(project.copy(status = ProjectStatus.FAILED.id, errorMessage = msg, updatedAt = System.currentTimeMillis()))
                logJob(projectId, "unified_pipeline", "Photorealistic Live-Action Gate", "failed", 0f, msg)
                throw IllegalStateException(msg)
            }
            if (resPreset.requiresTrainedDit) {
                val msg = "${resPreset.label} requires trained FL-DiT 1.0 + GPU worker (${resPreset.minGpuVramMb} MB VRAM). " +
                    "Configure your Self-Hosted GPU Worker in Engine Lab or switch to 480p SD preview."
                db.projectDao().upsertProject(project.copy(status = ProjectStatus.FAILED.id, errorMessage = msg, updatedAt = System.currentTimeMillis()))
                logJob(projectId, "unified_pipeline", "FL-DiT Hardware Gate", "failed", 0f, msg)
                throw IllegalStateException(msg)
            }
            // Step 1: Generate AI Director voice track + 24Hz lip-sync envelope + dialogue SRT first
            generateVoiceAndSubtitles(projectId)
            // Step 2: Render all storyboard scenes with consistent cast acting, lip-sync, camera angles & dialogue
            val synthStatus = synthesizeScenes(
                projectId = projectId,
                shouldCancel = shouldCancel,
                shouldPause = shouldPause
            )
            if (synthStatus == ProjectStatus.PAUSED) {
                throw IllegalStateException("Generation paused. Press Resume to continue from saved progress.")
            }
            if (synthStatus == ProjectStatus.CANCELLED) {
                throw IllegalStateException("Generation cancelled by user.")
            }
            if (synthStatus == ProjectStatus.FAILED) {
                val latestErr = db.projectDao().getProject(projectId)?.errorMessage?.takeIf { it.isNotBlank() }
                    ?: db.sceneDao().getScenes(projectId).firstOrNull { !it.lastError.isNullOrBlank() }?.lastError
                    ?: "Scene synthesis failed during FL-Tiny encoding; inspect scene cards and job logs."
                throw IllegalStateException(latestErr)
            }
            // Step 3: Assemble video + audio into final MP4 & run strict visual/audio/duration QC
            val finalValidation = renderAndValidateFinalMp4(projectId)
            if (!finalValidation.exists || !finalValidation.hasValidMp4Container) {
                throw IllegalStateException("Final MP4 validation failed: ${finalValidation.message}")
            }
            finalValidation
        }.onFailure { err ->
            Log.e(TAG, "runUnifiedPipeline failed for $projectId: ${err.message}", err)
            val latest = db.projectDao().getProject(projectId)
            if (latest != null && latest.status != ProjectStatus.PAUSED.id && latest.status != ProjectStatus.CANCELLED.id) {
                val detail = err.message?.takeIf { it.isNotBlank() }
                    ?: latest.errorMessage?.takeIf { it.isNotBlank() }
                    ?: "Pipeline failure [${err::class.java.simpleName}]"
                if (latest.status != ProjectStatus.FAILED.id || latest.errorMessage.isNullOrBlank()) {
                    db.projectDao().upsertProject(
                        latest.copy(
                            status = ProjectStatus.FAILED.id,
                            errorMessage = detail,
                            updatedAt = System.currentTimeMillis()
                        )
                    )
                }
            }
        }
    }

    private suspend fun runUnifiedWorkerGeneration(
        project: ProjectEntity,
        shouldPause: () -> Boolean,
        shouldCancel: () -> Boolean,
        onJobUpdate: (com.example.data.remote.WorkerJobStatusResponse) -> Unit
    ): Result<ExportValidationResult> = withContext(Dispatchers.IO) {
        val current = settings.settingsFlow.first()
        val baseUrl = normalizeWorkerBaseUrl(current.workerBaseUrl)
        if (baseUrl.isBlank()) {
            return@withContext Result.failure(IllegalStateException("Enter your Self-Hosted FL-Vision Worker URL first."))
        }
        val bearer = "Bearer ${current.workerToken}"
        val api = FlWorkerApi.create(baseUrl)
        val scenes = db.sceneDao().getScenes(project.id).sortedBy { it.sceneIndex }

        val rawResult = runCatching {
            val health = runCatching { api.getHealth(bearer) }
                .onSuccess { lastVerifiedWorkerHealth = it }
                .onFailure { lastVerifiedWorkerHealth = null }
                .getOrThrow()
            if (!health.learnedModelReady && !health.photorealisticReady && !health.neuralI2vReady) {
                throw IllegalStateException("Worker has no trained neural checkpoint or photorealistic GPU diffusion model loaded.")
            }
            val resPreset = ResolutionPreset.fromLabel(project.resolutionLabel)
            val requiresPhotoreal = VisualStylePreset.requiresPhotorealisticBackend(project.visualStyle, project.prompt)
            if (requiresPhotoreal) {
                val readiness = FlCinemaEngine.evaluatePhotorealisticReadiness(visionCore.probeHardware(), health, resPreset)
                if (!readiness.ready) {
                    val msg = FlCinemaEngine.buildPhotorealisticBlockedError(readiness, project.visualStyle, resPreset)
                    db.projectDao().upsertProject(project.copy(status = ProjectStatus.FAILED.id, errorMessage = msg, updatedAt = System.currentTimeMillis()))
                    logJob(project.id, "unified_pipeline", "Worker Photorealistic Gate", "failed", 0f, msg)
                    throw IllegalStateException(msg)
                }
            }
            if (!FlCinemaEngine.isResolutionAllowed(resPreset, visionCore.probeHardware(), health)) {
                val msg = "${resPreset.label} locked on worker (${health.capabilities.deviceName}). " +
                    "Requires trained FL-DiT 1.0 + GPU (${resPreset.minGpuVramMb} MB VRAM)."
                db.projectDao().upsertProject(project.copy(status = ProjectStatus.FAILED.id, errorMessage = msg, updatedAt = System.currentTimeMillis()))
                throw IllegalStateException(msg)
            }
            val arPreset = AspectRatioPreset.entries.firstOrNull { it.label == project.aspectRatioLabel } ?: AspectRatioPreset.LANDSCAPE_16_9
            val (reqWidth, reqHeight) = arPreset.dimensionsFor(resPreset.shortSidePx)

            val existingJobId = project.workerJobId
            var jobState = if (!existingJobId.isNullOrBlank() && (project.status == ProjectStatus.PAUSED.id || project.status == ProjectStatus.FAILED.id)) {
                api.resumeJob(bearer, existingJobId)
            } else {
                val refB64 = readReferenceImageBase64(project.referenceImageUri)
                if (requiresPhotoreal) {
                    val proof = verifyAndDownloadActorProof(
                        api = api,
                        bearer = bearer,
                        projectId = project.id,
                        prompt = project.prompt,
                        visualStyle = project.visualStyle,
                        reqWidth = reqWidth,
                        reqHeight = reqHeight,
                        fps = project.fps,
                        refB64 = refB64
                    )
                    if (!proof.verified || !proof.isPhotorealistic) {
                        val proofErr = "Short Human-Actor Visual Proof FAILED (${proof.backendUsed}): ${proof.message} " +
                            proof.blockers.joinToString(" | ")
                        db.projectDao().upsertProject(project.copy(status = ProjectStatus.FAILED.id, errorMessage = proofErr, updatedAt = System.currentTimeMillis()))
                        logJob(project.id, "visual_proof", "Photorealistic Actor Proof (2-10s)", "failed", 0f, proofErr)
                        throw IllegalStateException(proofErr)
                    }
                    logJob(
                        projectId = project.id,
                        jobType = "visual_proof",
                        computeTarget = proof.backendUsed,
                        status = "completed",
                        progress = 1f,
                        message = "Passed ${proof.durationSec}s proof (${proof.nativeResolution}, detail=${proof.textureDetailScore})"
                    )
                }
                api.generateUnified(
                    bearerToken = bearer,
                    request = com.example.data.remote.WorkerUnifiedGenerateRequest(
                        projectId = project.id,
                        title = project.title,
                        prompt = project.prompt,
                        mode = project.mode,
                        targetMinutes = project.targetMinutes,
                        windowSec = project.sceneDurationSec,
                        visualStyle = project.visualStyle,
                        resolution = resPreset.id,
                        width = reqWidth,
                        height = reqHeight,
                        fps = project.fps,
                        cameraPreset = scenes.firstOrNull()?.cameraMotion ?: "dolly_movement",
                        colorGrade = project.colorGrade,
                        ambientKind = project.ambientSound,
                        musicMood = project.musicMood,
                        referenceImageBase64 = refB64,
                        requirePhotorealistic = requiresPhotoreal,
                        verifyProofFirst = requiresPhotoreal
                    )
                )
            }

            db.projectDao().upsertProject(
                project.copy(
                    status = ProjectStatus.GENERATING.id,
                    workerJobId = jobState.jobId,
                    errorMessage = null,
                    updatedAt = System.currentTimeMillis()
                )
            )
            onJobUpdate(jobState)

            var pauseSent = false
            var cancelSent = false
            var polls = 0
            var transientPollErrors = 0
            while (jobState.status !in listOf("completed", "failed", "paused", "cancelled") && polls < 28800) {
                if (shouldCancel() && !cancelSent) {
                    jobState = api.cancelJob(bearer, jobState.jobId)
                    cancelSent = true
                } else if (shouldPause() && !pauseSent) {
                    jobState = api.pauseJob(bearer, jobState.jobId)
                    pauseSent = true
                }
                kotlinx.coroutines.delay(1500L)
                val pollRes = runCatching { api.getJobStatus(bearer, jobState.jobId) }
                if (pollRes.isSuccess) {
                    transientPollErrors = 0
                    jobState = pollRes.getOrThrow()
                    onJobUpdate(jobState)
                    syncWorkerScenesToRoom(project, scenes, jobState)
                } else {
                    transientPollErrors++
                    if (transientPollErrors >= 5) {
                        throw pollRes.exceptionOrNull() ?: IllegalStateException("Lost connection to worker during polling.")
                    }
                }
                polls++
            }

            if (jobState.status == "paused") {
                db.projectDao().upsertProject(
                    project.copy(
                        status = ProjectStatus.PAUSED.id,
                        completedScenes = jobState.completedScenes,
                        workerJobId = jobState.jobId,
                        updatedAt = System.currentTimeMillis()
                    )
                )
                throw IllegalStateException("Paused cleanly after ${jobState.completedScenes}/${jobState.totalScenes} windows.")
            }
            if (jobState.status == "cancelled") {
                db.projectDao().upsertProject(
                    project.copy(
                        status = ProjectStatus.CANCELLED.id,
                        completedScenes = jobState.completedScenes,
                        workerJobId = jobState.jobId,
                        updatedAt = System.currentTimeMillis()
                    )
                )
                throw IllegalStateException("Generation cancelled.")
            }
            if (jobState.status == "failed" || !jobState.exportReady) {
                val errMsg = jobState.errorMessage.ifBlank { "Worker inference did not complete." }
                db.projectDao().upsertProject(
                    project.copy(
                        status = ProjectStatus.FAILED.id,
                        completedScenes = jobState.completedScenes,
                        workerJobId = jobState.jobId,
                        errorMessage = errMsg,
                        updatedAt = System.currentTimeMillis()
                    )
                )
                throw IllegalStateException(errMsg)
            }

            val projDir = visionCore.getProjectDir(project.id)
            val outMp4 = File(projDir, "${project.id}_worker_final.mp4")
            api.downloadExport(bearer, project.id).byteStream().use { input ->
                outMp4.outputStream().use { output -> input.copyTo(output) }
            }
            val rawValidation = renderEngine.validateMp4(outMp4)
            val remoteQc = jobState.qcReport?.let { FlCinemaEngine.fromWorkerDto(it) }
                ?: runCatching { FlCinemaEngine.fromWorkerDto(api.getExportQualityReport(bearer, project.id)) }.getOrNull()
                ?: FlCinemaEngine.inspectOnDeviceExport(
                    mp4File = outMp4,
                    expectedWidth = reqWidth,
                    expectedHeight = reqHeight,
                    expectedFps = project.fps,
                    audioWavFile = null,
                    isNativeSynthesis = false,
                    nativeModelRes = jobState.nativeModelResolution.ifBlank { "32x32 (FL-MicroNet Worker)" }
                )
            val validation = rawValidation.copy(qcReport = remoteQc)
            val valid = validation.exists && validation.hasValidMp4Container && validation.sizeBytes > 32L
            db.projectDao().upsertProject(
                project.copy(
                    status = if (valid) ProjectStatus.COMPLETED.id else ProjectStatus.FAILED.id,
                    completedScenes = jobState.completedScenes,
                    finalMp4Path = if (valid) outMp4.absolutePath else null,
                    workerJobId = jobState.jobId,
                    errorMessage = if (valid) null else validation.message,
                    qcReportJson = FlCinemaEngine.toJson(remoteQc),
                    nativeResolution = remoteQc.nativeModelResolution,
                    upscaledResolution = remoteQc.upscaledResolution,
                    finalEncodedResolution = remoteQc.finalEncodedResolution,
                    updatedAt = System.currentTimeMillis()
                )
            )
            logJob(
                projectId = project.id,
                jobType = "unified_pipeline",
                computeTarget = "$baseUrl (${jobState.modelCheckpoint})",
                status = if (valid) "completed" else "failed",
                progress = 1f,
                message = "Unified Film Ready: ${validation.message}"
            )
            validation
        }
        rawResult.fold(
            onSuccess = { Result.success(it) },
            onFailure = { err ->
                val cleanMsg = classifyWorkerError(err)
                Result.failure(IllegalStateException(cleanMsg, err))
            }
        )
    }

    suspend fun recoverInterruptedProjects() = withContext(Dispatchers.IO) {
        val existing = db.projectDao().observeAllProjects().first()
        existing.filter {
            it.status == ProjectStatus.GENERATING.id || it.status == ProjectStatus.RENDERING.id
        }.forEach { stale ->
            db.projectDao().upsertProject(
                stale.copy(
                    status = ProjectStatus.PAUSED.id,
                    errorMessage = "Recovered interrupted session cleanly. Tap Resume to continue.",
                    updatedAt = System.currentTimeMillis()
                )
            )
        }
    }

    suspend fun renameProject(projectId: String, newTitle: String): Result<String> = withContext(Dispatchers.IO) {
        val cleaned = newTitle.trim()
        if (cleaned.isEmpty()) {
            return@withContext Result.failure(IllegalArgumentException("Project title cannot be empty."))
        }
        val existing = db.projectDao().getProject(projectId)
            ?: return@withContext Result.failure(IllegalStateException("Project not found."))
        val safeTitle = cleaned.take(80)
        db.projectDao().renameProject(existing.id, safeTitle, System.currentTimeMillis())
        Result.success(safeTitle)
    }

    suspend fun exportMp4ToUri(projectId: String, destinationUri: android.net.Uri): Result<Long> = withContext(Dispatchers.IO) {
        runCatching {
            val project = db.projectDao().getProject(projectId)
                ?: throw IllegalStateException("Project not found.")
            val sourcePath = project.finalMp4Path
                ?.takeIf { it.isNotBlank() }
                ?: throw IllegalStateException("No generated MP4 is saved for this project.")
            val fallbackMs = if (project.totalScenes > 0) {
                project.totalScenes * project.sceneDurationSec.coerceAtLeast(1) * 1000L
            } else {
                project.targetMinutes * 60_000L
            }
            val meta = VideoMediaInspector.inspectVideoSource(
                context = context,
                pathOrUri = sourcePath,
                fallbackDurationMs = fallbackMs,
                fallbackResolution = project.finalEncodedResolution.ifBlank { project.resolutionLabel }
            )
            if (!meta.isPlayable) {
                throw IllegalStateException(meta.errorMessage ?: "Source MP4 cannot be exported.")
            }

            var copiedBytes = 0L
            val outStream = context.contentResolver.openOutputStream(destinationUri)
                ?: throw IllegalStateException("Could not open export destination.")
            outStream.use { dest ->
                if (meta.isContentUri) {
                    val inStream = context.contentResolver.openInputStream(android.net.Uri.parse(sourcePath))
                        ?: throw IllegalStateException("Could not read source content URI.")
                    inStream.use { src ->
                        copiedBytes = src.copyTo(dest)
                    }
                } else {
                    File(sourcePath).inputStream().use { src ->
                        copiedBytes = src.copyTo(dest)
                    }
                }
                dest.flush()
            }
            if (copiedBytes <= 0L) {
                throw IllegalStateException("Exported file is empty (0 bytes).")
            }
            copiedBytes
        }
    }

    suspend fun exportFileToUri(
        sourcePath: String,
        destinationUri: android.net.Uri,
        fallbackDurationMs: Long = 2000L,
        fallbackResolution: String = "854x480"
    ): Result<Long> = withContext(Dispatchers.IO) {
        runCatching {
            if (sourcePath.isBlank()) {
                throw IllegalStateException("No generated MP4 file path found.")
            }
            val meta = VideoMediaInspector.inspectVideoSource(
                context = context,
                pathOrUri = sourcePath,
                fallbackDurationMs = fallbackDurationMs,
                fallbackResolution = fallbackResolution
            )
            if (!meta.isPlayable) {
                throw IllegalStateException(meta.errorMessage ?: "Source MP4 cannot be exported.")
            }
            var copiedBytes = 0L
            val outStream = context.contentResolver.openOutputStream(destinationUri)
                ?: throw IllegalStateException("Could not open export destination.")
            outStream.use { dest ->
                File(sourcePath).inputStream().use { src ->
                    copiedBytes = src.copyTo(dest)
                }
                dest.flush()
            }
            if (copiedBytes <= 0L) {
                throw IllegalStateException("Exported file is empty (0 bytes).")
            }
            copiedBytes
        }
    }

    fun inspectProjectVideo(project: ProjectEntity): com.example.engine.VideoMediaInspector.VideoFileMetadata {
        val fallbackMs = if (project.totalScenes > 0) {
            project.totalScenes * project.sceneDurationSec.coerceAtLeast(1) * 1000L
        } else {
            project.targetMinutes * 60_000L
        }
        return com.example.engine.VideoMediaInspector.inspectVideoSource(
            context = context,
            pathOrUri = project.finalMp4Path,
            fallbackDurationMs = fallbackMs,
            fallbackResolution = project.finalEncodedResolution.ifBlank { project.resolutionLabel }
        )
    }

    suspend fun deleteProject(projectId: String) = withContext(Dispatchers.IO) {
        visionCore.getProjectDir(projectId).deleteRecursively()
        db.projectDao().deleteProject(projectId)
    }

    fun normalizeWorkerBaseUrl(rawUrl: String): String = FlWorkerApi.normalizeBaseUrl(rawUrl)

    private fun scrubSensitiveTokens(text: String): String {
        return text
            .replace(Regex("Bearer\\s+[A-Za-z0-9._\\-+=]+", RegexOption.IGNORE_CASE), "Bearer [REDACTED]")
            .replace(Regex("flk_[A-Za-z0-9_\\-]+"), "flk_[REDACTED]")
    }

    fun classifyWorkerError(err: Throwable): String {
        if (err is HttpException) {
            val code = err.code()
            val rawBody = runCatching { err.response()?.errorBody()?.string().orEmpty() }.getOrDefault("")
            val safeBody = scrubSensitiveTokens(rawBody.take(2000))
            val lowerBody = safeBody.lowercase()
            if (
                lowerBody.contains("err_ngrok_3200") ||
                (lowerBody.contains("ngrok") && (lowerBody.contains("is offline") || lowerBody.contains("failed to complete tunnel connection") || (lowerBody.contains("tunnel") && lowerBody.contains("not found"))))
            ) {
                return "Expired or offline Ngrok tunnel (ERR_NGROK_3200). Re-run Colab Step 6 and pair again or save the new HTTPS URL."
            }
            return when (code) {
                404 -> {
                    val isHtml = lowerBody.contains("<html") || lowerBody.contains("<!doctype")
                    val detailHint = if (!isHtml && safeBody.isNotBlank()) " Detail: ${safeBody.take(180)}" else ""
                    "Worker route not found (HTTP 404). Make sure Worker Base URL has no /api/v1/health suffix and Colab Step 6 server is running.$detailHint"
                }
                401 -> "Worker authentication failed (HTTP 401). Token mismatch — tap Pair with Step 6 Pairing Code or paste current FL_WORKER_TOKEN."
                429 -> "Worker rate limit exceeded (HTTP 429). Wait a moment and retry."
                else -> {
                    val isHtml = lowerBody.contains("<html") || lowerBody.contains("<!doctype")
                    val snippet = if (!isHtml && safeBody.isNotBlank()) safeBody.take(180) else err.message().orEmpty()
                    "Worker HTTP $code: ${scrubSensitiveTokens(snippet)}".trim()
                }
            }
        }
        return when (err) {
            is SocketTimeoutException -> "Connection timed out waiting for worker response. Check if Colab Step 6 is busy or sleeping."
            is UnknownHostException -> "Worker host unreachable (DNS failure). Verify Ngrok HTTPS URL or re-run Colab Step 6."
            is ConnectException -> "Worker server unavailable (connection refused). Ensure Colab Step 6 server is running."
            is SSLException -> "Worker HTTPS/TLS handshake failed. Verify your https:// Ngrok URL."
            else -> scrubSensitiveTokens(err.message?.takeIf { it.isNotBlank() } ?: err::class.java.simpleName)
        }
    }

    suspend fun saveAndTestWorkerConnection(url: String, token: String): Result<WorkerHealthResponse> = withContext(Dispatchers.IO) {
        val normalizedUrl = normalizeWorkerBaseUrl(url)
        val cleanToken = token.trim()
        settings.updateWorkerConfig(normalizedUrl, cleanToken)
        testWorkerHealth()
    }

    suspend fun testWorkerHealth(): Result<WorkerHealthResponse> = withContext(Dispatchers.IO) {
        val current = settings.settingsFlow.first()
        val baseUrl = normalizeWorkerBaseUrl(current.workerBaseUrl)
        if (baseUrl.isBlank()) {
            return@withContext Result.failure(IllegalStateException("Enter your Self-Hosted FL-Vision Worker URL first."))
        }
        if (current.workerToken.isBlank()) {
            return@withContext Result.failure(IllegalStateException("Pair with Colab Pairing Code or enter your Bearer Token first."))
        }
        val res = runCatching {
            val api = FlWorkerApi.create(baseUrl)
            api.getHealth("Bearer ${current.workerToken}")
        }
        res.fold(
            onSuccess = {
                lastVerifiedWorkerHealth = it
                Result.success(it)
            },
            onFailure = { err ->
                lastVerifiedWorkerHealth = null
                Result.failure(IllegalStateException(classifyWorkerError(err), err))
            }
        )
    }

    suspend fun pairWorkerWithCode(rawUrl: String, pairingCode: String): Result<WorkerHealthResponse> = withContext(Dispatchers.IO) {
        val baseUrl = normalizeWorkerBaseUrl(rawUrl)
        val cleanCode = pairingCode.trim()
        if (baseUrl.isBlank()) {
            return@withContext Result.failure(IllegalArgumentException("Enter the Ngrok Worker Base URL first."))
        }
        if (cleanCode.isBlank()) {
            return@withContext Result.failure(IllegalArgumentException("Enter the 5-minute Pairing Code shown in Colab Step 6."))
        }
        val res = runCatching {
            val api = FlWorkerApi.create(baseUrl)
            val exchanged = api.exchangePairingCode(
                com.example.data.remote.WorkerPairingExchangeRequest(pairingCode = cleanCode)
            )
            check(exchanged.paired && exchanged.token.isNotBlank()) {
                "Worker rejected pairing code."
            }
            val resolvedUrl = normalizeWorkerBaseUrl(exchanged.workerUrl).ifBlank { baseUrl }
            settings.updateWorkerConfig(resolvedUrl, exchanged.token)
            FlWorkerApi.create(resolvedUrl).getHealth("Bearer ${exchanged.token}")
        }
        res.fold(
            onSuccess = {
                lastVerifiedWorkerHealth = it
                Result.success(it)
            },
            onFailure = { err ->
                lastVerifiedWorkerHealth = null
                Result.failure(IllegalStateException(classifyWorkerError(err), err))
            }
        )
    }

    suspend fun rotateWorkerToken(): Result<String> = withContext(Dispatchers.IO) {
        val current = settings.settingsFlow.first()
        val baseUrl = normalizeWorkerBaseUrl(current.workerBaseUrl)
        if (baseUrl.isBlank() || current.workerToken.isBlank()) {
            return@withContext Result.failure(IllegalStateException("Connect and pair with a worker before rotating its token."))
        }
        val res = runCatching {
            val api = FlWorkerApi.create(baseUrl)
            val rotated = api.rotateWorkerToken("Bearer ${current.workerToken}")
            check(rotated.rotated && rotated.token.isNotBlank()) {
                "Worker did not return a rotated token."
            }
            settings.updateWorkerConfig(baseUrl, rotated.token)
            rotated.tokenFingerprint
        }
        res.fold(
            onSuccess = { Result.success(it) },
            onFailure = { err -> Result.failure(IllegalStateException(classifyWorkerError(err), err)) }
        )
    }

    /**
     * Step-5 Requirement: Short 2-second realistic human-actor visual proof BEFORE generating any full movie.
     * Fails closed with exact hardware/model blockers when no GPU photorealistic diffusion model is available.
     */
    suspend fun runPhotorealisticActorProof(
        projectId: String? = null,
        promptOverride: String? = null,
        resolutionOverride: ResolutionPreset? = null
    ): WorkerProofResponse =
        withContext(Dispatchers.IO) {
            val current = settings.settingsFlow.first()
            val project = projectId?.let { db.projectDao().getProject(it) }
            val resPreset = resolutionOverride
                ?: project?.resolutionLabel?.let { ResolutionPreset.fromLabel(it) }
                ?: ResolutionPreset.SD_480
            val hardwareCaps = visionCore.probeHardware()
            val baseUrl = normalizeWorkerBaseUrl(current.workerBaseUrl)

            if (baseUrl.isBlank()) {
                lastVerifiedWorkerHealth = null
                val readiness = FlCinemaEngine.evaluatePhotorealisticReadiness(hardwareCaps, null, resPreset)
                return@withContext WorkerProofResponse(
                    verified = false,
                    isPhotorealistic = false,
                    backendUsed = readiness.activeBackend,
                    nativeResolution = "0x0",
                    frameCount = 0,
                    textureDetailScore = 0f,
                    verificationResult = "BLOCKED",
                    blockers = readiness.blockers,
                    message = FlCinemaEngine.buildPhotorealisticBlockedError(
                        readiness,
                        project?.visualStyle ?: VisualStylePreset.BOLLYWOOD_LIVE_ACTION.label,
                        resPreset
                    )
                )
            }

            val bearer = "Bearer ${current.workerToken}"
            val api = FlWorkerApi.create(baseUrl)
            val healthResult = runCatching { api.getHealth(bearer) }
            val health = healthResult.getOrNull()
            lastVerifiedWorkerHealth = health
            val readiness = FlCinemaEngine.evaluatePhotorealisticReadiness(hardwareCaps, health, resPreset)
            if (health == null || !readiness.ready) {
                val extraErr = healthResult.exceptionOrNull()?.let { "Worker connection failed ($baseUrl): ${classifyWorkerError(it)}" }
                val mergedBlockers = listOfNotNull(extraErr) + readiness.blockers
                val msg = FlCinemaEngine.buildPhotorealisticBlockedError(
                    readiness.copy(blockers = mergedBlockers),
                    project?.visualStyle ?: VisualStylePreset.BOLLYWOOD_LIVE_ACTION.label,
                    resPreset
                )
                return@withContext WorkerProofResponse(
                    verified = false,
                    isPhotorealistic = false,
                    backendUsed = readiness.activeBackend,
                    nativeResolution = "0x0",
                    frameCount = 0,
                    textureDetailScore = 0f,
                    verificationResult = "BLOCKED",
                    blockers = mergedBlockers,
                    message = msg
                )
            }

            val arPreset = AspectRatioPreset.entries.firstOrNull { it.label == project?.aspectRatioLabel }
                ?: AspectRatioPreset.LANDSCAPE_16_9
            val (reqW, reqH) = arPreset.dimensionsFor(resPreset.shortSidePx)
            val proofRes = runCatching {
                verifyAndDownloadActorProof(
                    api = api,
                    bearer = bearer,
                    projectId = project?.id ?: "proof_${UUID.randomUUID().toString().take(6)}",
                    prompt = (promptOverride ?: project?.prompt ?: "Photorealistic Bollywood actor speaking expressively in rain-lit Mumbai street.").take(1000),
                    visualStyle = project?.visualStyle ?: VisualStylePreset.BOLLYWOOD_LIVE_ACTION.label,
                    reqWidth = reqW,
                    reqHeight = reqH,
                    fps = project?.fps ?: 24,
                    refB64 = readReferenceImageBase64(project?.referenceImageUri)
                )
            }
            proofRes.getOrElse { err ->
                val detail = classifyWorkerError(err)
                WorkerProofResponse(
                    verified = false,
                    isPhotorealistic = false,
                    backendUsed = readiness.activeBackend,
                    gpuDevice = health.gpuDevice.ifBlank { health.capabilities.deviceName },
                    nativeResolution = "0x0",
                    frameCount = 0,
                    textureDetailScore = 0f,
                    verificationResult = "FAILED",
                    blockers = listOf(detail),
                    message = detail
                )
            }
        }

    private fun hasValidMp4ContainerAtoms(file: File): Boolean {
        if (!file.exists() || file.length() < 24L) return false
        return runCatching {
            val scanLen = minOf(file.length(), 256 * 1024L).toInt()
            val bytes = ByteArray(scanLen)
            RandomAccessFile(file, "r").use { it.readFully(bytes) }
            val head = String(bytes, 0, minOf(64, scanLen), Charsets.ISO_8859_1)
            val full = String(bytes, Charsets.ISO_8859_1)
            head.contains("ftyp") && (full.contains("moov") || full.contains("mdat"))
        }.getOrDefault(false)
    }

    private suspend fun verifyAndDownloadActorProof(
        api: FlWorkerApi,
        bearer: String,
        projectId: String,
        prompt: String,
        visualStyle: String,
        reqWidth: Int,
        reqHeight: Int,
        fps: Int,
        refB64: String?
    ): WorkerProofResponse {
        val request = WorkerProofRequest(
            projectId = projectId,
            prompt = prompt,
            visualStyle = visualStyle,
            width = reqWidth,
            height = reqHeight,
            fps = fps,
            durationSec = 2,
            referenceImageBase64 = refB64
        )
        val startJobRes = runCatching { api.startPhotorealisticProof(bearer, request) }
        val proof: WorkerProofResponse = if (startJobRes.isSuccess) {
            var job = startJobRes.getOrThrow()
            var polls = 0
            var transientErrors = 0
            while (job.status !in listOf("completed", "failed", "cancelled") && polls < 600) {
                kotlinx.coroutines.delay(1500L)
                val poll = runCatching { api.getJobStatus(bearer, job.jobId) }
                if (poll.isSuccess) {
                    transientErrors = 0
                    job = poll.getOrThrow()
                } else {
                    transientErrors++
                    if (transientErrors >= 5) {
                        throw poll.exceptionOrNull()
                            ?: IllegalStateException("Lost connection to worker while generating 2s actor proof.")
                    }
                }
                polls++
            }
            job.proofResult ?: if (job.status == "failed") {
                WorkerProofResponse(
                    projectId = projectId,
                    verified = false,
                    isPhotorealistic = false,
                    verificationResult = "FAILED",
                    blockers = listOf(job.errorMessage.ifBlank { "2s actor proof failed on worker." }),
                    message = job.errorMessage.ifBlank { "2s actor proof failed on worker." }
                )
            } else {
                throw IllegalStateException("Worker proof job completed without a proof result payload.")
            }
        } else {
            val err = startJobRes.exceptionOrNull()!!
            if (err is HttpException && err.code() == 404) {
                api.runPhotorealisticProof(bearerToken = bearer, request = request)
            } else {
                throw err
            }
        }
        if (!proof.verified || !proof.isPhotorealistic) {
            return proof
        }
        val proofPid = proof.projectId.ifBlank { projectId }
        if (proof.proofVideoUrl.isBlank()) {
            return proof
        }
        val projDir = visionCore.getProjectDir(proofPid)
        val localProofFile = File(projDir, "${proofPid}_actor_proof.mp4")
        val dlRes = runCatching {
            api.downloadProofVideo(bearer, proofPid).byteStream().use { input ->
                localProofFile.outputStream().use { output -> input.copyTo(output) }
            }
        }
        if (dlRes.isFailure || !localProofFile.exists() || localProofFile.length() < 32L) {
            val dlErr = dlRes.exceptionOrNull()?.let { classifyWorkerError(it) } ?: "Proof MP4 download failed or empty."
            return proof.copy(
                verified = false,
                isPhotorealistic = false,
                verificationResult = "DOWNLOAD_FAILED",
                blockers = proof.blockers + dlErr,
                message = dlErr
            )
        }
        if (!hasValidMp4ContainerAtoms(localProofFile)) {
            val badMsg = "Downloaded proof file is not a valid playable MP4 container."
            return proof.copy(
                verified = false,
                isPhotorealistic = false,
                proofMp4Path = localProofFile.absolutePath,
                verificationResult = "INVALID_CONTAINER",
                blockers = proof.blockers + badMsg,
                message = badMsg
            )
        }
        val localSamples = com.example.engine.I2vMotionValidator.extractFramesFromMp4(localProofFile, maxSamples = 6)
        return try {
            if (localSamples.isNotEmpty()) {
                val texAudit = com.example.engine.I2vMotionValidator.inspectPhotorealisticFrameProof(localSamples)
                if (!texAudit.passed) {
                    return proof.copy(
                        verified = false,
                        isPhotorealistic = false,
                        proofMp4Path = localProofFile.absolutePath,
                        verificationResult = "REJECTED",
                        blockers = proof.blockers + texAudit.finding,
                        message = texAudit.finding
                    )
                }
            }
            proof.copy(
                proofMp4Path = localProofFile.absolutePath,
                finalDurationSec = if (proof.finalDurationSec > 0f) proof.finalDurationSec else proof.durationSec,
                verificationResult = proof.verificationResult.ifBlank { "PASSED" }
            )
        } finally {
            localSamples.forEach { it.recycle() }
        }
    }

    suspend fun runLearnedWorkerGeneration(
        projectId: String,
        retryExistingJobId: String? = null,
        onJobUpdate: (com.example.data.remote.WorkerJobStatusResponse) -> Unit = {}
    ): Result<ExportValidationResult> = withContext(Dispatchers.IO) {
        val current = settings.settingsFlow.first()
        val baseUrl = normalizeWorkerBaseUrl(current.workerBaseUrl)
        if (baseUrl.isBlank()) {
            return@withContext Result.failure(IllegalStateException("No Self-Hosted Worker URL configured."))
        }
        val project = db.projectDao().getProject(projectId)
            ?: return@withContext Result.failure(IllegalStateException("Project not found."))
        val scenes = db.sceneDao().getScenes(projectId).sortedBy { it.sceneIndex }
        val bearer = "Bearer ${current.workerToken}"
        val api = FlWorkerApi.create(baseUrl)

        runCatching {
            val health = api.getHealth(bearer)
            if (!health.learnedModelReady) {
                throw IllegalStateException("Worker has no trained neural checkpoint loaded. Never substituting FL-Tiny Structural Synth.")
            }

            val resPreset = ResolutionPreset.fromLabel(project.resolutionLabel)
            if (!FlCinemaEngine.isResolutionAllowed(resPreset, visionCore.probeHardware(), health)) {
                throw IllegalStateException(
                    "${resPreset.label} is locked on worker (${health.capabilities.deviceName}). " +
                        "Requires trained FL-DiT 1.0 + GPU (${resPreset.minGpuVramMb} MB VRAM)."
                )
            }
            val arPreset = AspectRatioPreset.entries.firstOrNull { it.label == project.aspectRatioLabel } ?: AspectRatioPreset.LANDSCAPE_16_9
            val (reqWidth, reqHeight) = arPreset.dimensionsFor(resPreset.shortSidePx)

            db.projectDao().upsertProject(
                project.copy(status = ProjectStatus.GENERATING.id, errorMessage = null, updatedAt = System.currentTimeMillis())
            )

            var jobState = if (retryExistingJobId != null) {
                api.retryJob(bearer, retryExistingJobId)
            } else {
                val refB64 = readReferenceImageBase64(project.referenceImageUri)
                val workerScenes = scenes.map { sc ->
                    com.example.data.remote.WorkerSceneDto(
                        sceneIndex = sc.sceneIndex,
                        sceneId = sc.id,
                        title = sc.title,
                        visualPrompt = sc.visualPrompt,
                        continuityAnchor = sc.continuityAnchor,
                        cameraMotion = sc.cameraMotion,
                        transitionIn = sc.transitionIn,
                        durationSec = sc.durationSec,
                        subtitleText = sc.subtitleText,
                        status = sc.status
                    )
                }
                api.submitProject(
                    bearerToken = bearer,
                    request = WorkerStoryboardRequest(
                        projectId = project.id,
                        title = project.title,
                        prompt = project.prompt,
                        mode = project.mode,
                        targetMinutes = project.targetMinutes,
                        sceneDurationSec = project.sceneDurationSec,
                        visualStyle = project.visualStyle,
                        scenes = workerScenes,
                        referenceImageBase64 = refB64
                    )
                )
                api.startJob(
                    bearerToken = bearer,
                    request = com.example.data.remote.WorkerStartJobRequest(
                        projectId = project.id,
                        width = reqWidth,
                        height = reqHeight,
                        fps = project.fps,
                        cameraPreset = scenes.firstOrNull()?.cameraMotion ?: "dolly_movement",
                        colorGrade = project.colorGrade,
                        ambientKind = project.ambientSound,
                        musicMood = project.musicMood
                    )
                )
            }

            onJobUpdate(jobState)
            var polls = 0
            while (jobState.status != "completed" && jobState.status != "failed" && polls < 180) {
                kotlinx.coroutines.delay(500L)
                jobState = api.getJobStatus(bearer, jobState.jobId)
                onJobUpdate(jobState)
                syncWorkerScenesToRoom(project, scenes, jobState)
                polls++
            }
            syncWorkerScenesToRoom(project, scenes, jobState)

            if (jobState.status == "failed") {
                db.projectDao().upsertProject(
                    project.copy(
                        status = ProjectStatus.FAILED.id,
                        completedScenes = jobState.completedScenes,
                        errorMessage = jobState.errorMessage.ifBlank { "Worker inference failed" },
                        updatedAt = System.currentTimeMillis()
                    )
                )
                throw IllegalStateException(jobState.errorMessage.ifBlank { "Worker inference failed" })
            }
            if (!jobState.exportReady) {
                throw IllegalStateException("Worker job timed out before export became ready.")
            }

            val projDir = visionCore.getProjectDir(projectId)
            val outMp4 = File(projDir, "${project.id}_worker_final.mp4")
            api.downloadExport(bearer, project.id).byteStream().use { input ->
                outMp4.outputStream().use { output -> input.copyTo(output) }
            }
            val rawValidation = renderEngine.validateMp4(outMp4)
            val remoteQc = jobState.qcReport?.let { FlCinemaEngine.fromWorkerDto(it) }
                ?: runCatching { FlCinemaEngine.fromWorkerDto(api.getExportQualityReport(bearer, project.id)) }.getOrNull()
                ?: FlCinemaEngine.inspectOnDeviceExport(
                    mp4File = outMp4,
                    expectedWidth = reqWidth,
                    expectedHeight = reqHeight,
                    expectedFps = project.fps,
                    audioWavFile = null,
                    isNativeSynthesis = false,
                    nativeModelRes = "32x32 (FL-MicroNet Worker)"
                )
            val validation = rawValidation.copy(qcReport = remoteQc)
            val valid = validation.exists && validation.hasValidMp4Container && validation.sizeBytes > 32L
            db.projectDao().upsertProject(
                project.copy(
                    status = if (valid) ProjectStatus.COMPLETED.id else ProjectStatus.FAILED.id,
                    completedScenes = jobState.completedScenes,
                    finalMp4Path = if (valid) outMp4.absolutePath else null,
                    workerJobId = jobState.jobId,
                    errorMessage = if (valid) null else validation.message,
                    qcReportJson = FlCinemaEngine.toJson(remoteQc),
                    nativeResolution = remoteQc.nativeModelResolution,
                    upscaledResolution = remoteQc.upscaledResolution,
                    finalEncodedResolution = remoteQc.finalEncodedResolution,
                    updatedAt = System.currentTimeMillis()
                )
            )
            logJob(
                projectId = projectId,
                jobType = "worker_learned_ai",
                computeTarget = "$baseUrl (${jobState.modelCheckpoint})",
                status = if (valid) "completed" else "failed",
                progress = 1f,
                message = "Learned AI Export: ${validation.message}"
            )
            validation
        }.fold(
            onSuccess = { Result.success(it) },
            onFailure = { err -> Result.failure(IllegalStateException(classifyWorkerError(err), err)) }
        )
    }

    private suspend fun syncWorkerScenesToRoom(
        project: ProjectEntity,
        localScenes: List<SceneEntity>,
        jobState: com.example.data.remote.WorkerJobStatusResponse
    ) {
        val remoteById = jobState.scenes.associateBy { it.sceneId }
        val updated = localScenes.map { sc ->
            val remote = remoteById[sc.id]
            if (remote != null) sc.copy(status = remote.status) else sc
        }
        updated.chunked(50).forEach { batch -> db.sceneDao().upsertScenes(batch) }
        db.projectDao().upsertProject(
            project.copy(
                completedScenes = jobState.completedScenes,
                updatedAt = System.currentTimeMillis()
            )
        )
    }

    suspend fun dispatchStoryboardToWorker(projectId: String): Result<String> = withContext(Dispatchers.IO) {
        val current = settings.settingsFlow.first()
        val baseUrl = normalizeWorkerBaseUrl(current.workerBaseUrl)
        if (baseUrl.isBlank()) {
            return@withContext Result.failure(IllegalStateException("No Self-Hosted Worker URL configured."))
        }
        val project = db.projectDao().getProject(projectId)
            ?: return@withContext Result.failure(IllegalStateException("Project not found."))
        val res = runCatching {
            val api = FlWorkerApi.create(baseUrl)
            val resp = api.createStoryboard(
                bearerToken = "Bearer ${current.workerToken}",
                request = WorkerStoryboardRequest(
                    projectId = project.id,
                    title = project.title,
                    prompt = project.prompt,
                    mode = project.mode,
                    targetMinutes = project.targetMinutes,
                    sceneDurationSec = project.sceneDurationSec,
                    visualStyle = project.visualStyle
                )
            )
            logJob(
                projectId = projectId,
                jobType = "worker_dispatch",
                computeTarget = baseUrl,
                status = "completed",
                progress = 1f,
                message = "Synced ${resp.sceneCount} scenes to self-hosted FL-Vision worker"
            )
            "Synced ${resp.sceneCount} scenes to worker"
        }
        res.fold(
            onSuccess = { Result.success(it) },
            onFailure = { err -> Result.failure(IllegalStateException(classifyWorkerError(err), err)) }
        )
    }

    suspend fun registerDatasetTrainingPlan(datasetName: String, sampleCount: Int, epochs: Int) {
        val job = TrainingJobEntity(
            id = "trn_${UUID.randomUUID().toString().take(8)}",
            datasetName = datasetName.ifBlank { "Custom Open-License Video Set" },
            sampleCount = sampleCount.coerceAtLeast(1),
            targetEpochs = epochs.coerceIn(1, 200),
            completedEpochs = 0,
            currentLoss = 0.0,
            status = "Queued (Requires PyTorch GPU Host)",
            targetModelVersion = "fl-dit-1.0.0-alpha",
            notes = "Run `python -m fl_vision.training.train` on your self-hosted GPU node using this dataset manifest.",
            createdAt = System.currentTimeMillis()
        )
        db.trainingJobDao().upsertTrainingJob(job)
    }

    suspend fun updateWorkerSettings(url: String, token: String) =
        settings.updateWorkerConfig(normalizeWorkerBaseUrl(url), token.trim())
    suspend fun setDarkTheme(enabled: Boolean) = settings.setDarkTheme(enabled)
    suspend fun setAutoComputeEnabled(enabled: Boolean) = settings.setAutoComputeEnabled(enabled)
    suspend fun setSafeModeEnabled(enabled: Boolean) = settings.setSafeModeEnabled(enabled)

    private fun readReferenceImageBase64(uriStr: String?): String? {
        if (uriStr.isNullOrBlank()) return null
        return runCatching {
            val bytes: ByteArray? = when {
                uriStr.startsWith("content://", ignoreCase = true) -> {
                    context.contentResolver.openInputStream(android.net.Uri.parse(uriStr))?.use { it.readBytes() }
                }
                uriStr.startsWith("file://", ignoreCase = true) -> {
                    val path = android.net.Uri.parse(uriStr).path
                    if (!path.isNullOrBlank() && File(path).exists()) File(path).readBytes()
                    else context.contentResolver.openInputStream(android.net.Uri.parse(uriStr))?.use { it.readBytes() }
                }
                else -> {
                    val f = File(uriStr)
                    if (f.exists() && f.isFile) f.readBytes()
                    else context.contentResolver.openInputStream(android.net.Uri.parse(uriStr))?.use { it.readBytes() }
                }
            }
            if (bytes != null && bytes.isNotEmpty() && bytes.size <= 5 * 1024 * 1024) {
                android.util.Base64.encodeToString(bytes, android.util.Base64.NO_WRAP)
            } else null
        }.getOrNull()
    }

    private fun ensureProjectScreenplay(
        project: ProjectEntity,
        scenes: List<SceneEntity>,
        projectDir: File
    ): FlDirectorEngine.DirectorScreenplay {
        FlDirectorEngine.loadScreenplay(projectDir)?.let { existing ->
            if (existing.scenes.size == scenes.size && existing.cast.isNotEmpty()) {
                return existing
            }
        }
        val lang = VoiceLanguage.fromCode(project.voiceLanguage)
        val directed = FlDirectorEngine.directFilm(
            title = project.title,
            prompt = project.prompt,
            sceneCount = maxOf(1, scenes.size),
            sceneDurations = scenes.map { it.durationSec },
            visualStyle = project.visualStyle,
            voiceLanguage = lang,
            preferredCamera = scenes.firstOrNull()?.let { CameraMotionPreset.fromId(it.cameraMotion) }
        )
        FlDirectorEngine.saveScreenplay(projectDir, directed)
        return directed
    }

    private fun saveLipSyncEnvelope(projectDir: File, envelope: FloatArray) {
        runCatching {
            val dir = File(projectDir, ".qc_samples").apply { mkdirs() }
            val file = File(dir, "lipsync_24hz.bin")
            val bb = ByteBuffer.allocate(envelope.size * 4).order(ByteOrder.LITTLE_ENDIAN)
            for (v in envelope) bb.putFloat(v)
            file.writeBytes(bb.array())
        }
    }

    private fun loadLipSyncEnvelope(projectDir: File): FloatArray? {
        return runCatching {
            val file = File(File(projectDir, ".qc_samples"), "lipsync_24hz.bin")
            if (!file.exists() || file.length() < 4L) return@runCatching null
            val bytes = file.readBytes()
            val cnt = bytes.size / 4
            val bb = ByteBuffer.wrap(bytes, 0, cnt * 4).order(ByteOrder.LITTLE_ENDIAN)
            FloatArray(cnt) { bb.float }
        }.getOrNull()
    }

    private suspend fun logJob(
        projectId: String,
        jobType: String,
        computeTarget: String,
        status: String,
        progress: Float,
        message: String
    ) {
        val now = System.currentTimeMillis()
        db.generationJobDao().upsertJob(
            GenerationJobEntity(
                id = "job_${UUID.randomUUID().toString().take(8)}",
                projectId = projectId,
                jobType = jobType,
                computeTarget = computeTarget,
                status = status,
                progress = progress,
                logMessage = message,
                createdAt = now,
                updatedAt = now
            )
        )
    }
}
