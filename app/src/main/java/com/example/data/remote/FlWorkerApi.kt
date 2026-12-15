package com.example.data.remote

import com.squareup.moshi.Json
import com.squareup.moshi.JsonClass
import com.squareup.moshi.Moshi
import com.squareup.moshi.kotlin.reflect.KotlinJsonAdapterFactory
import okhttp3.OkHttpClient
import okhttp3.ResponseBody
import retrofit2.Retrofit
import retrofit2.converter.moshi.MoshiConverterFactory
import retrofit2.http.Body
import retrofit2.http.GET
import retrofit2.http.Header
import retrofit2.http.POST
import retrofit2.http.Path
import retrofit2.http.Streaming
import java.net.URI
import java.util.Locale
import java.util.concurrent.TimeUnit

@JsonClass(generateAdapter = true)
data class WorkerCapabilitiesDto(
    val backend: String = "cpu",
    @Json(name = "device_name") val deviceName: String = "Unknown",
    @Json(name = "gpu_available") val gpuAvailable: Boolean = false,
    @Json(name = "vram_mb") val vramMb: Int = 0,
    @Json(name = "cpu_cores") val cpuCores: Int = 1,
    @Json(name = "free_disk_mb") val freeDiskMb: Int = 0,
    @Json(name = "heavy_generation_ready") val heavyGenerationReady: Boolean = false,
    val recommendation: String = ""
)

@JsonClass(generateAdapter = true)
data class WorkerTrainedModelDto(
    @Json(name = "model_id") val modelId: String = "",
    val version: String = "",
    val architecture: String = "",
    @Json(name = "is_trained") val isTrained: Boolean = false,
    @Json(name = "training_steps") val trainingSteps: Int = 0,
    val sha256: String = ""
)

@JsonClass(generateAdapter = true)
data class WorkerResolutionDto(
    val id: String = "",
    val label: String = "",
    val width: Int = 0,
    val height: Int = 0,
    val supported: Boolean = false,
    val reason: String = ""
)

@JsonClass(generateAdapter = true)
data class WorkerQualityControlDto(
    @Json(name = "video_path") val videoPath: String = "",
    val passed: Boolean = false,
    val codec: String = "unknown",
    val width: Int = 0,
    val height: Int = 0,
    val fps: Float = 0f,
    @Json(name = "duration_sec") val durationSec: Float = 0f,
    @Json(name = "frame_count") val frameCount: Int = 0,
    @Json(name = "native_model_resolution") val nativeModelResolution: String = "32x32",
    @Json(name = "is_upscaled_output") val isUpscaledOutput: Boolean = true,
    @Json(name = "duplicate_frame_count") val duplicateFrameCount: Int = 0,
    @Json(name = "duplicate_frame_ratio") val duplicateFrameRatio: Float = 0f,
    @Json(name = "flicker_score") val flickerScore: Float = 0f,
    @Json(name = "temporal_smoothness_psnr") val temporalSmoothnessPsnr: Float = 0f,
    @Json(name = "scene_discontinuity_count") val sceneDiscontinuityCount: Int = 0,
    @Json(name = "audio_present") val audioPresent: Boolean = false,
    @Json(name = "audio_sync_delta_ms") val audioSyncDeltaMs: Float = 0f,
    @Json(name = "subject_identity_score") val subjectIdentityScore: Float = 1f,
    val findings: List<String> = emptyList(),
    @Json(name = "upscaled_resolution") val upscaledResolution: String = "",
    @Json(name = "final_encoded_resolution") val finalEncodedResolution: String = "",
    @Json(name = "engine_kind") val engineKind: String = "neural_micronet_cpu",
    @Json(name = "non_affine_motion_score") val nonAffineMotionScore: Float = 0f,
    @Json(name = "mean_frame_delta") val meanFrameDelta: Float = 0f
)

@JsonClass(generateAdapter = true)
data class WorkerI2vBackendDto(
    val id: String = "",
    val ready: Boolean = false,
    val reason: String = ""
)

@JsonClass(generateAdapter = true)
data class WorkerHealthResponse(
    val status: String = "",
    val engine: String = "",
    val capabilities: WorkerCapabilitiesDto = WorkerCapabilitiesDto(),
    @Json(name = "trained_models") val trainedModels: List<WorkerTrainedModelDto> = emptyList(),
    @Json(name = "learned_model_ready") val learnedModelReady: Boolean = false,
    @Json(name = "supported_resolutions") val supportedResolutions: List<WorkerResolutionDto> = emptyList(),
    @Json(name = "supported_fps") val supportedFps: List<Int> = listOf(24, 25, 30, 60),
    @Json(name = "active_i2v_engine") val activeI2vEngine: String = "fl-micronet-1.0-cpu",
    @Json(name = "neural_i2v_ready") val neuralI2vReady: Boolean = false,
    @Json(name = "i2v_backends") val i2vBackends: List<WorkerI2vBackendDto> = emptyList(),
    @Json(name = "photorealistic_ready") val photorealisticReady: Boolean = false,
    @Json(name = "photorealistic_backend") val photorealisticBackend: String = "unavailable",
    @Json(name = "photorealistic_missing") val photorealisticMissing: List<String> = emptyList(),
    @Json(name = "max_duration_minutes") val maxDurationMinutes: Int = 180,
    @Json(name = "token_fingerprint") val tokenFingerprint: String = "",
    @Json(name = "cuda_available") val cudaAvailable: Boolean? = null,
    @Json(name = "gpu_device") val gpuDevice: String = "",
    @Json(name = "vram_mb") val vramMb: Int? = null,
    @Json(name = "weights_downloaded") val weightsDownloaded: Boolean? = null,
    @Json(name = "model_loaded") val modelLoaded: Boolean? = null,
    @Json(name = "inference_ready") val inferenceReady: Boolean? = null,
    @Json(name = "t2v_ready") val t2vReady: Boolean? = null,
    @Json(name = "i2v_ready") val i2vReady: Boolean? = null,
    @Json(name = "t2v_model") val t2vModel: String = "",
    @Json(name = "i2v_model") val i2vModel: String = "",
    @Json(name = "diagnostic_note") val diagnosticNote: String = ""
)

@JsonClass(generateAdapter = true)
data class WorkerPairingExchangeRequest(
    @Json(name = "pairing_code") val pairingCode: String
)

@JsonClass(generateAdapter = true)
data class WorkerPairingExchangeResponse(
    @Json(name = "worker_url") val workerUrl: String = "",
    val token: String = "",
    @Json(name = "token_fingerprint") val tokenFingerprint: String = "",
    val paired: Boolean = false
)

@JsonClass(generateAdapter = true)
data class WorkerTokenRotateResponse(
    val token: String = "",
    @Json(name = "token_fingerprint") val tokenFingerprint: String = "",
    val rotated: Boolean = false
)

@JsonClass(generateAdapter = true)
data class WorkerSceneDto(
    @Json(name = "scene_index") val sceneIndex: Int = 0,
    @Json(name = "scene_id") val sceneId: String = "",
    val title: String = "",
    @Json(name = "visual_prompt") val visualPrompt: String = "",
    @Json(name = "continuity_anchor") val continuityAnchor: String = "",
    @Json(name = "camera_motion") val cameraMotion: String = "dolly_movement",
    @Json(name = "transition_in") val transitionIn: String = "crossfade",
    @Json(name = "duration_sec") val durationSec: Int = 4,
    @Json(name = "subtitle_text") val subtitleText: String = "",
    val status: String = "pending"
)

@JsonClass(generateAdapter = true)
data class WorkerStoryboardRequest(
    @Json(name = "project_id") val projectId: String,
    val title: String,
    val prompt: String,
    val mode: String,
    @Json(name = "target_minutes") val targetMinutes: Int,
    @Json(name = "scene_duration_sec") val sceneDurationSec: Int,
    @Json(name = "visual_style") val visualStyle: String,
    val scenes: List<WorkerSceneDto>? = null,
    @Json(name = "reference_image_base64") val referenceImageBase64: String? = null
)

@JsonClass(generateAdapter = true)
data class WorkerStoryboardResponse(
    @Json(name = "project_id") val projectId: String = "",
    @Json(name = "scene_count") val sceneCount: Int = 0,
    @Json(name = "character_bible") val characterBible: String = ""
)

@JsonClass(generateAdapter = true)
data class WorkerStartJobRequest(
    @Json(name = "project_id") val projectId: String,
    val width: Int = 480,
    val height: Int = 270,
    val fps: Int = 24,
    @Json(name = "camera_preset") val cameraPreset: String = "dolly_movement",
    @Json(name = "color_grade") val colorGrade: String = "teal_orange",
    @Json(name = "ambient_kind") val ambientKind: String = "mountain_wind",
    @Json(name = "music_mood") val musicMood: String = "ambient_cinema",
    @Json(name = "only_scene_id") val onlySceneId: String? = null
)

@JsonClass(generateAdapter = true)
data class WorkerUnifiedGenerateRequest(
    @Json(name = "project_id") val projectId: String,
    val title: String,
    val prompt: String,
    val mode: String = "text2video",
    @Json(name = "target_minutes") val targetMinutes: Int = 1,
    @Json(name = "window_sec") val windowSec: Int = 8,
    @Json(name = "visual_style") val visualStyle: String = "Cinematic Realism",
    val resolution: String? = null,
    val width: Int = 480,
    val height: Int = 270,
    val fps: Int = 24,
    @Json(name = "camera_preset") val cameraPreset: String = "dolly_movement",
    @Json(name = "color_grade") val colorGrade: String = "teal_orange",
    @Json(name = "ambient_kind") val ambientKind: String = "mountain_wind",
    @Json(name = "music_mood") val musicMood: String = "ambient_cinema",
    @Json(name = "reference_image_base64") val referenceImageBase64: String? = null,
    @Json(name = "require_photorealistic") val requirePhotorealistic: Boolean = false,
    @Json(name = "verify_proof_first") val verifyProofFirst: Boolean = true
)

@JsonClass(generateAdapter = true)
data class WorkerProofRequest(
    @Json(name = "project_id") val projectId: String,
    val prompt: String,
    @Json(name = "visual_style") val visualStyle: String = "Photorealistic Bollywood Live-Action",
    val width: Int = 854,
    val height: Int = 480,
    val fps: Int = 24,
    @Json(name = "duration_sec") val durationSec: Int = 2,
    @Json(name = "reference_image_base64") val referenceImageBase64: String? = null
)

@JsonClass(generateAdapter = true)
data class WorkerProofResponse(
    @Json(name = "project_id") val projectId: String = "",
    val verified: Boolean = false,
    @Json(name = "is_photorealistic") val isPhotorealistic: Boolean = false,
    @Json(name = "backend_used") val backendUsed: String = "unavailable",
    @Json(name = "model_name") val modelName: String = "",
    @Json(name = "gpu_device") val gpuDevice: String = "",
    @Json(name = "native_resolution") val nativeResolution: String = "0x0",
    @Json(name = "frame_count") val frameCount: Int = 0,
    @Json(name = "duration_sec") val durationSec: Float = 0f,
    @Json(name = "generation_duration_sec") val generationDurationSec: Float = 0f,
    @Json(name = "final_duration_sec") val finalDurationSec: Float = 0f,
    val fps: Float = 0f,
    @Json(name = "texture_detail_score") val textureDetailScore: Float = 0f,
    @Json(name = "flat_fill_ratio") val flatFillRatio: Float = 1f,
    @Json(name = "mean_frame_delta") val meanFrameDelta: Float = 0f,
    @Json(name = "proof_mp4_path") val proofMp4Path: String = "",
    @Json(name = "proof_video_url") val proofVideoUrl: String = "",
    @Json(name = "verification_result") val verificationResult: String = "",
    val blockers: List<String> = emptyList(),
    val message: String = ""
)

@JsonClass(generateAdapter = true)
data class WorkerJobStatusResponse(
    @Json(name = "job_id") val jobId: String = "",
    @Json(name = "project_id") val projectId: String = "",
    val status: String = "",
    @Json(name = "stage_label") val stageLabel: String = "",
    val progress: Float = 0f,
    @Json(name = "completed_scenes") val completedScenes: Int = 0,
    @Json(name = "total_scenes") val totalScenes: Int = 0,
    @Json(name = "current_window") val currentWindow: Int = 0,
    @Json(name = "total_windows") val totalWindows: Int = 0,
    @Json(name = "model_checkpoint") val modelCheckpoint: String = "",
    @Json(name = "native_model_resolution") val nativeModelResolution: String = "",
    @Json(name = "upscaled_resolution") val upscaledResolution: String = "",
    @Json(name = "final_encoded_resolution") val finalEncodedResolution: String = "",
    @Json(name = "world_memory_summary") val worldMemorySummary: String = "",
    @Json(name = "error_message") val errorMessage: String = "",
    @Json(name = "export_ready") val exportReady: Boolean = false,
    val scenes: List<WorkerSceneDto> = emptyList(),
    @Json(name = "qc_report") val qcReport: WorkerQualityControlDto? = null,
    @Json(name = "proof_result") val proofResult: WorkerProofResponse? = null
)

interface FlWorkerApi {
    @GET("api/v1/health")
    suspend fun getHealth(@Header("Authorization") bearerToken: String): WorkerHealthResponse

    @POST("api/v1/proof")
    suspend fun runPhotorealisticProof(
        @Header("Authorization") bearerToken: String,
        @Body request: WorkerProofRequest
    ): WorkerProofResponse

    @POST("api/v1/proof/start")
    suspend fun startPhotorealisticProof(
        @Header("Authorization") bearerToken: String,
        @Body request: WorkerProofRequest
    ): WorkerJobStatusResponse

    @Streaming
    @GET("api/v1/proof/{projectId}/video")
    suspend fun downloadProofVideo(
        @Header("Authorization") bearerToken: String,
        @Path("projectId") projectId: String
    ): ResponseBody

    @POST("api/v1/generate")
    suspend fun generateUnified(
        @Header("Authorization") bearerToken: String,
        @Body request: WorkerUnifiedGenerateRequest
    ): WorkerJobStatusResponse

    @POST("api/v1/storyboard")
    suspend fun createStoryboard(
        @Header("Authorization") bearerToken: String,
        @Body request: WorkerStoryboardRequest
    ): WorkerStoryboardResponse

    @POST("api/v1/projects/submit")
    suspend fun submitProject(
        @Header("Authorization") bearerToken: String,
        @Body request: WorkerStoryboardRequest
    ): WorkerStoryboardResponse

    @POST("api/v1/jobs/start")
    suspend fun startJob(
        @Header("Authorization") bearerToken: String,
        @Body request: WorkerStartJobRequest
    ): WorkerJobStatusResponse

    @GET("api/v1/jobs/{jobId}")
    suspend fun getJobStatus(
        @Header("Authorization") bearerToken: String,
        @Path("jobId") jobId: String
    ): WorkerJobStatusResponse

    @POST("api/v1/jobs/{jobId}/pause")
    suspend fun pauseJob(
        @Header("Authorization") bearerToken: String,
        @Path("jobId") jobId: String
    ): WorkerJobStatusResponse

    @POST("api/v1/jobs/{jobId}/resume")
    suspend fun resumeJob(
        @Header("Authorization") bearerToken: String,
        @Path("jobId") jobId: String
    ): WorkerJobStatusResponse

    @POST("api/v1/jobs/{jobId}/cancel")
    suspend fun cancelJob(
        @Header("Authorization") bearerToken: String,
        @Path("jobId") jobId: String
    ): WorkerJobStatusResponse

    @POST("api/v1/jobs/{jobId}/retry")
    suspend fun retryJob(
        @Header("Authorization") bearerToken: String,
        @Path("jobId") jobId: String
    ): WorkerJobStatusResponse

    @Streaming
    @GET("api/v1/exports/{projectId}")
    suspend fun downloadExport(
        @Header("Authorization") bearerToken: String,
        @Path("projectId") projectId: String
    ): ResponseBody

    @GET("api/v1/exports/{projectId}/qc")
    suspend fun getExportQualityReport(
        @Header("Authorization") bearerToken: String,
        @Path("projectId") projectId: String
    ): WorkerQualityControlDto

    @POST("api/v1/pairing/exchange")
    suspend fun exchangePairingCode(
        @Body request: WorkerPairingExchangeRequest
    ): WorkerPairingExchangeResponse

    @POST("api/v1/auth/rotate")
    suspend fun rotateWorkerToken(
        @Header("Authorization") bearerToken: String
    ): WorkerTokenRotateResponse

    companion object {
        /**
         * Normalizes any worker base URL to its clean scheme://host[:port] origin:
         * - Strips accidental API paths (/api/v1/health, /api/v1, /health, etc.), queries, fragments, trailing slashes
         * - Preserves explicit ports (e.g. :8787)
         * - Upgrades .ngrok URLs from http:// to https:// automatically
         */
        fun normalizeBaseUrl(rawUrl: String): String {
            val cleaned = rawUrl.trim().trim('"', '\'', '`', ' ')
            if (cleaned.isEmpty()) return ""

            val withScheme = when {
                cleaned.startsWith("https://", ignoreCase = true) -> "https://" + cleaned.substring(8)
                cleaned.startsWith("http://", ignoreCase = true) -> "http://" + cleaned.substring(7)
                cleaned.startsWith("localhost", ignoreCase = true) ||
                    cleaned.startsWith("127.0.0.1") ||
                    cleaned.startsWith("10.0.2.2") -> "http://$cleaned"
                else -> "https://$cleaned"
            }

            val parsedUri = runCatching { URI(withScheme) }.getOrNull()
            val rawHost = parsedUri?.host?.takeIf { it.isNotBlank() }
                ?: withScheme
                    .substringAfter("://")
                    .substringBefore('/')
                    .substringBefore('?')
                    .substringBefore('#')
                    .substringBeforeLast(':')
                    .takeIf { it.isNotBlank() }
                ?: return ""

            val rawAuthority = parsedUri?.rawAuthority?.takeIf { it.isNotBlank() }
                ?: withScheme
                    .substringAfter("://")
                    .substringBefore('/')
                    .substringBefore('?')
                    .substringBefore('#')

            val port = parsedUri?.port ?: -1
            val finalScheme = when {
                rawHost.contains(".ngrok", ignoreCase = true) -> "https"
                parsedUri?.scheme?.lowercase(Locale.US) in setOf("http", "https") -> parsedUri!!.scheme.lowercase(Locale.US)
                else -> "https"
            }
            val authority = when {
                port > 0 -> "$rawHost:$port"
                rawAuthority.contains(":") -> rawAuthority
                else -> rawHost
            }.trimEnd('/')
            return "$finalScheme://$authority"
        }

        fun create(baseUrl: String): FlWorkerApi {
            val cleanOrigin = normalizeBaseUrl(baseUrl)
            require(cleanOrigin.isNotBlank()) { "Worker Base URL is blank or invalid." }
            val normalized = "$cleanOrigin/"
            val moshi = Moshi.Builder()
                .add(KotlinJsonAdapterFactory())
                .build()
            val client = OkHttpClient.Builder()
                .addInterceptor { chain ->
                    val req = chain.request().newBuilder()
                        .header("ngrok-skip-browser-warning", "1")
                        .build()
                    chain.proceed(req)
                }
                .connectTimeout(20, TimeUnit.SECONDS)
                .readTimeout(1800, TimeUnit.SECONDS)
                .writeTimeout(180, TimeUnit.SECONDS)
                .build()
            return Retrofit.Builder()
                .baseUrl(normalized)
                .client(client)
                .addConverterFactory(MoshiConverterFactory.create(moshi))
                .build()
                .create(FlWorkerApi::class.java)
        }
    }
}
