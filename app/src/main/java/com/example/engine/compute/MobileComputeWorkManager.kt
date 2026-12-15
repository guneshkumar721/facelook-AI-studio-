package com.example.engine.compute

import android.content.Context
import android.graphics.Bitmap
import androidx.work.CoroutineWorker
import androidx.work.Data
import androidx.work.ExistingWorkPolicy
import androidx.work.OneTimeWorkRequestBuilder
import androidx.work.WorkManager
import androidx.work.WorkerParameters
import com.example.FaceLookVisionApp
import kotlinx.coroutines.CancellationException
import java.util.UUID

/**
 * WorkManager background worker for heavy or long-running Mobile Compute tasks
 * (cooperative GPU+CPU image pass or local quantized AI inference test).
 * Honors thermal limits, battery guards, memory caps, and user cancellation.
 */
class MobileComputeWorker(
    appContext: Context,
    params: WorkerParameters
) : CoroutineWorker(appContext, params) {

    companion object {
        const val UNIQUE_COMPUTE_WORK = "facelook_mobile_compute_work"
        const val KEY_TASK_TYPE = "task_type"
        const val KEY_MODEL_ID = "model_id"
        const val KEY_AUTO_COMPUTE = "auto_compute"
        const val KEY_SAFE_MODE = "safe_mode"
        const val KEY_SUMMARY = "summary"
        const val KEY_BACKEND = "backend"
        const val KEY_DURATION_MS = "duration_ms"

        const val TASK_COOPERATIVE_BENCHMARK = "cooperative_benchmark"
        const val TASK_AI_INFERENCE = "ai_inference"

        fun enqueueTask(
            context: Context,
            taskType: String,
            modelId: String = "fl-micronet-int8",
            autoComputeEnabled: Boolean = true,
            safeModeEnabled: Boolean = false
        ): UUID {
            val data = Data.Builder()
                .putString(KEY_TASK_TYPE, taskType)
                .putString(KEY_MODEL_ID, modelId)
                .putBoolean(KEY_AUTO_COMPUTE, autoComputeEnabled)
                .putBoolean(KEY_SAFE_MODE, safeModeEnabled)
                .build()

            val request = OneTimeWorkRequestBuilder<MobileComputeWorker>()
                .setInputData(data)
                .addTag(UNIQUE_COMPUTE_WORK)
                .build()

            WorkManager.getInstance(context).enqueueUniqueWork(
                UNIQUE_COMPUTE_WORK,
                ExistingWorkPolicy.REPLACE,
                request
            )
            return request.id
        }

        fun cancelAll(context: Context) {
            WorkManager.getInstance(context).cancelUniqueWork(UNIQUE_COMPUTE_WORK)
        }
    }

    override suspend fun doWork(): Result {
        val taskType = inputData.getString(KEY_TASK_TYPE) ?: TASK_COOPERATIVE_BENCHMARK
        val modelId = inputData.getString(KEY_MODEL_ID) ?: "fl-micronet-int8"
        val autoCompute = inputData.getBoolean(KEY_AUTO_COMPUTE, true)
        val safeMode = inputData.getBoolean(KEY_SAFE_MODE, false)

        val appEngine = (applicationContext as? FaceLookVisionApp)?.mobileComputeEngine
        val scheduler = appEngine?.scheduler ?: MobileComputeScheduler(applicationContext).apply {
            initializeAtStartup(autoCompute, safeMode)
        }
        val aiRuntime = appEngine?.aiRuntime ?: LocalQuantizedAiRuntime(applicationContext)

        scheduler.resetCancellation()
        scheduler.refreshProfile(autoCompute, safeMode)
        scheduler.updateWorkManagerState("Running ($taskType)")

        return try {
            if (isStopped) {
                scheduler.requestCancel()
                return Result.failure(Data.Builder().putString(KEY_SUMMARY, "Cancelled before start").build())
            }

            when (taskType) {
                TASK_AI_INFERENCE -> {
                    val res = aiRuntime.runInferenceComparison(
                        scheduler = scheduler,
                        modelId = modelId
                    )
                    appEngine?.recordInferenceComparison(res)
                    scheduler.updateWorkManagerState("Completed (AI Inference)")
                    Result.success(
                        Data.Builder()
                            .putString(KEY_SUMMARY, res.verdict)
                            .putString(KEY_BACKEND, res.recommendedRunner.displayName)
                            .putLong(KEY_DURATION_MS, res.cpuInferenceMs)
                            .build()
                    )
                }
                else -> {
                    val testBmp = Bitmap.createBitmap(320, 180, Bitmap.Config.ARGB_8888)
                    val coopRes = try {
                        scheduler.executeCooperativeBitmapPass(
                            bitmap = testBmp,
                            taskLabel = "WorkManager Cooperative Frame Benchmark (320x180)"
                        )
                    } finally {
                        testBmp.recycle()
                    }
                    appEngine?.recordCooperativeResult(coopRes)
                    if (coopRes.cancelled) {
                        scheduler.updateWorkManagerState("Aborted/Cancelled")
                        Result.failure(
                            Data.Builder()
                                .putString(KEY_SUMMARY, coopRes.fallbackReason ?: "Cancelled")
                                .build()
                        )
                    } else {
                        scheduler.updateWorkManagerState("Completed (${coopRes.usedBackend.displayName})")
                        Result.success(
                            Data.Builder()
                                .putString(
                                    KEY_SUMMARY,
                                    "${coopRes.usedBackend.displayName}: ${String.format("%.2f", coopRes.megaPixelsPerSec)} MPix/s (${coopRes.totalDurationMs} ms)"
                                )
                                .putString(KEY_BACKEND, coopRes.usedBackend.displayName)
                                .putLong(KEY_DURATION_MS, coopRes.totalDurationMs)
                                .build()
                        )
                    }
                }
            }
        } catch (ce: CancellationException) {
            scheduler.requestCancel()
            scheduler.updateWorkManagerState("Cancelled")
            Result.failure(Data.Builder().putString(KEY_SUMMARY, "Task cancelled").build())
        } catch (t: Throwable) {
            scheduler.updateWorkManagerState("Failed: ${t.message ?: t::class.java.simpleName}")
            Result.failure(Data.Builder().putString(KEY_SUMMARY, t.message ?: "Compute worker error").build())
        }
    }
}
