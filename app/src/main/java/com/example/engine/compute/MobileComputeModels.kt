package com.example.engine.compute

import com.example.engine.diagnostic.HardwareDiagnosticSnapshot

enum class ComputeBackend(val id: String, val displayName: String) {
    GLES31_COMPUTE("gles31_compute", "OpenGL ES 3.1+ Compute Shader"),
    GLES30_FRAGMENT_GPGPU("gles30_fragment", "OpenGL ES 3.x Fragment GPGPU"),
    CPU_PARALLEL_NEON("cpu_parallel", "Multi-Core CPU Parallel"),
    CPU_SAFE_SINGLE("cpu_safe_single", "Safe Mode Single-Thread CPU");

    companion object {
        fun fromId(id: String): ComputeBackend =
            entries.firstOrNull { it.id == id } ?: CPU_PARALLEL_NEON
    }
}

enum class LocalModelQuantization(val label: String) {
    INT8("INT8"),
    FP16("FP16"),
    FP32("FP32")
}

enum class LocalModelFormat(val extension: String, val displayName: String) {
    FACELOOK_FLQUANT_BIN(".flq", "FaceLook Quantized Tensor Binary (.flq)"),
    FACELOOK_FLCKPT_JSON(".flckpt.json", "FaceLook MicroNet JSON Checkpoint (.flckpt.json)");

    companion object {
        fun detectFromFileName(fileName: String): LocalModelFormat? {
            val lower = fileName.lowercase()
            return when {
                lower.endsWith(".flq") -> FACELOOK_FLQUANT_BIN
                lower.endsWith(".flckpt.json") || lower.endsWith(".json") -> FACELOOK_FLCKPT_JSON
                else -> null
            }
        }
    }
}

data class ComputeExecutionProfile(
    val autoComputeEnabled: Boolean = true,
    val safeModeEnabled: Boolean = false,
    val selectedBackend: ComputeBackend = ComputeBackend.CPU_PARALLEL_NEON,
    val maxTaskMemoryMb: Long = 32L,
    val maxWorkerThreads: Int = 2,
    val gpuPartitionRatio: Float = 0.0f,
    val selectionReason: String = "Initialized"
)

data class ComputeTaskTelemetry(
    val currentTaskName: String = "Idle",
    val isRunning: Boolean = false,
    val activeBackend: ComputeBackend = ComputeBackend.CPU_PARALLEL_NEON,
    val gpuStatusText: String = "Probing...",
    val cpuStatusText: String = "Probing...",
    val gpuUtilizationEstimatePct: Float? = null,
    val cpuUtilizationPercent: Float? = null,
    val availableRamMb: Long = 0L,
    val totalRamMb: Long = 0L,
    val appHeapLimitMb: Long = 0L,
    val temperatureCelsius: Float? = null,
    val thermalStatusLabel: String = "Unknown",
    val batteryLevelPercent: Int = -1,
    val processingSpeedLabel: String = "No active workload yet",
    val lastInferenceTimeMs: Long? = null,
    val fallbackOrErrorStatus: String = "None (Healthy)",
    val workManagerJobState: String = "Idle"
)

data class CooperativeWorkloadResult(
    val taskName: String,
    val usedBackend: ComputeBackend,
    val gpuPartitionUsed: Boolean,
    val cpuFallbackTriggered: Boolean,
    val cancelled: Boolean,
    val gpuDurationMs: Long,
    val cpuDurationMs: Long,
    val totalDurationMs: Long,
    val megaPixelsProcessed: Float,
    val megaPixelsPerSec: Float,
    val fallbackReason: String? = null,
    val checksum: Int = 0
)

data class LocalQuantizedModelInfo(
    val id: String,
    val name: String,
    val format: LocalModelFormat,
    val quantization: LocalModelQuantization,
    val parameterCount: Int,
    val sizeBytes: Long,
    val estimatedRuntimeMemoryMb: Long,
    val operatorsSupported: List<String>,
    val validationPassed: Boolean,
    val validationMessage: String,
    val sourceLabel: String,
    val filePath: String? = null
)

data class ModelInferenceComparisonResult(
    val modelId: String,
    val modelName: String,
    val quantization: LocalModelQuantization,
    val inputShapeLabel: String,
    val cpuExecuted: Boolean,
    val cpuInferenceMs: Long,
    val cpuThroughputOpsPerSec: Float,
    val cpuOutputChecksum: Float,
    val gpuExecuted: Boolean,
    val gpuBackendLabel: String,
    val gpuInferenceMs: Long,
    val gpuThroughputOpsPerSec: Float,
    val gpuOutputChecksum: Float,
    val speedupRatio: Float?,
    val recommendedRunner: ComputeBackend,
    val verdict: String
)

data class MobileComputeStartupState(
    val snapshot: HardwareDiagnosticSnapshot,
    val profile: ComputeExecutionProfile
)
