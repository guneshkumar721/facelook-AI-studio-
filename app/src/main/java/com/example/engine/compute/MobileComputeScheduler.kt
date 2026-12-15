package com.example.engine.compute

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Color
import android.opengl.GLES20
import android.opengl.GLES30
import android.opengl.GLES31
import android.os.Process
import com.example.engine.diagnostic.HardwareDiagnosticSnapshot
import com.example.engine.diagnostic.MobileHardwareDiagnostics
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.max
import kotlin.math.min

/**
 * Device-Native Cooperative GPU + CPU Compute Scheduler:
 * - Detects hardware capabilities (PowerVR Rogue GE8320, Mali, Adreno, OpenGL ES 3.1+ Compute / 3.2, Vulkan, RAM, Thermal, Battery).
 * - Automatically chooses safest compute backend & partitions workloads between GPU shaders and CPU threads.
 * - Enforces strict memory caps (<= safe fraction of 256 MB heap & available RAM) and thermal abort limits.
 * - Falls back seamlessly to CPU whenever EGL/GLES shaders fail or hardware driver is unavailable.
 */
class MobileComputeScheduler(private val context: Context) {

    private val _telemetry = MutableStateFlow(ComputeTaskTelemetry())
    val telemetry: StateFlow<ComputeTaskTelemetry> = _telemetry.asStateFlow()

    private val _profile = MutableStateFlow(ComputeExecutionProfile())
    val profile: StateFlow<ComputeExecutionProfile> = _profile.asStateFlow()

    private val cancelRequested = AtomicBoolean(false)

    @Volatile
    private var lastSnapshot: HardwareDiagnosticSnapshot? = null

    @Volatile
    private var calibratedGpuShareRatio: Float? = null

    fun initializeAtStartup(
        autoComputeEnabled: Boolean = true,
        safeModeEnabled: Boolean = false
    ): MobileComputeStartupState {
        val snap = MobileHardwareDiagnostics.captureFullSnapshot(context)
        lastSnapshot = snap
        val resolved = selectExecutionProfile(snap, autoComputeEnabled, safeModeEnabled)
        _profile.value = resolved
        updateTelemetrySnapshot(snap, resolved, taskName = "Idle (Startup Probe Complete)", running = false)
        return MobileComputeStartupState(snap, resolved)
    }

    fun selectExecutionProfile(
        snapshot: HardwareDiagnosticSnapshot,
        autoComputeEnabled: Boolean,
        safeModeEnabled: Boolean
    ): ComputeExecutionProfile {
        val availRam = snapshot.memoryAndStorage.availableRamMb.coerceAtLeast(64L)
        val appHeap = snapshot.memoryAndStorage.appHeapLimitMb.coerceAtLeast(64L)
        val heapBound = max(6L, appHeap / 8L)
        val ramBound = max(6L, (availRam * 0.03).toLong())
        val baseMaxMem = min(48L, min(heapBound, ramBound))
        val safeMemCap = if (safeModeEnabled || availRam < 512L) {
            min(12L, max(4L, baseMaxMem / 2L))
        } else {
            baseMaxMem
        }

        val thermalCautious = !snapshot.thermal.isSafeToBenchmark ||
            snapshot.thermal.statusCode >= 2 ||
            (snapshot.thermal.batteryTempCelsius != null && snapshot.thermal.batteryTempCelsius >= 40.5f)
        val batteryCritical = snapshot.battery.levelPercent in 0..12 &&
            snapshot.battery.pluggedLabel == "Battery"

        val maxThreads = when {
            safeModeEnabled || thermalCautious || batteryCritical -> 1
            else -> snapshot.cpu.availableCores.coerceIn(1, 4)
        }

        val (backend, gpuShare, reason) = when {
            safeModeEnabled -> Triple(
                ComputeBackend.CPU_SAFE_SINGLE,
                0f,
                "Safe Mode active: restricted to single-thread CPU (${safeMemCap} MB cap)."
            )
            thermalCautious -> Triple(
                ComputeBackend.CPU_SAFE_SINGLE,
                0f,
                "Thermal protection (${snapshot.thermal.statusLabel}): throttled to single-thread CPU."
            )
            batteryCritical -> Triple(
                ComputeBackend.CPU_SAFE_SINGLE,
                0f,
                "Low battery (${snapshot.battery.levelPercent}%): conservative CPU mode."
            )
            !autoComputeEnabled -> Triple(
                ComputeBackend.CPU_PARALLEL_NEON,
                0f,
                "Automatic GPU compute disabled by user: running parallel CPU ($maxThreads threads)."
            )
            snapshot.gpu.eglAvailable && snapshot.gpu.computeShaderSupported -> {
                val ratio = calibratedGpuShareRatio ?: 0.65f
                Triple(
                    ComputeBackend.GLES31_COMPUTE,
                    ratio,
                    "Auto-selected OpenGL ES ${snapshot.gpu.glesContextMajor}.x Compute on ${snapshot.gpu.renderer} (GPU share=${(ratio * 100).toInt()}%)."
                )
            }
            snapshot.gpu.eglAvailable -> {
                val ratio = calibratedGpuShareRatio ?: 0.50f
                Triple(
                    ComputeBackend.GLES30_FRAGMENT_GPGPU,
                    ratio,
                    "Auto-selected OpenGL ES Fragment GPGPU on ${snapshot.gpu.renderer} (GPU share=${(ratio * 100).toInt()}%)."
                )
            }
            else -> Triple(
                ComputeBackend.CPU_PARALLEL_NEON,
                0f,
                "EGL unavailable (${snapshot.gpu.probeError ?: "CPU host"}): running parallel CPU ($maxThreads threads)."
            )
        }

        return ComputeExecutionProfile(
            autoComputeEnabled = autoComputeEnabled,
            safeModeEnabled = safeModeEnabled,
            selectedBackend = backend,
            maxTaskMemoryMb = safeMemCap,
            maxWorkerThreads = maxThreads,
            gpuPartitionRatio = gpuShare,
            selectionReason = reason
        )
    }

    fun updateCalibratedGpuShare(cpuMs: Long, gpuMs: Long) {
        if (cpuMs <= 0L || gpuMs <= 0L) return
        val ratio = (cpuMs.toFloat() / (cpuMs + gpuMs).toFloat()).coerceIn(0.15f, 0.85f)
        calibratedGpuShareRatio = ratio
        val current = _profile.value
        val snap = lastSnapshot ?: return
        val refreshed = selectExecutionProfile(snap, current.autoComputeEnabled, current.safeModeEnabled)
        _profile.value = refreshed
    }

    fun refreshProfile(autoComputeEnabled: Boolean, safeModeEnabled: Boolean): ComputeExecutionProfile {
        val snap = MobileHardwareDiagnostics.captureFullSnapshot(context)
        lastSnapshot = snap
        val resolved = selectExecutionProfile(snap, autoComputeEnabled, safeModeEnabled)
        _profile.value = resolved
        updateTelemetrySnapshot(snap, resolved, taskName = _telemetry.value.currentTaskName, running = _telemetry.value.isRunning)
        return resolved
    }

    fun updateWorkManagerState(stateLabel: String) {
        _telemetry.value = _telemetry.value.copy(workManagerJobState = stateLabel)
    }

    fun requestCancel() {
        cancelRequested.set(true)
        _telemetry.value = _telemetry.value.copy(
            currentTaskName = "Cancelling...",
            fallbackOrErrorStatus = "Cancelled by user",
            workManagerJobState = "Cancelled"
        )
    }

    fun resetCancellation() {
        cancelRequested.set(false)
    }

    fun isCancellationRequested(): Boolean = cancelRequested.get()

    @Volatile
    internal var thermalProbeOverride: (() -> com.example.engine.diagnostic.ThermalSnapshot)? = null

    fun checkMemoryBudgetAllows(estimatedMb: Long): Boolean {
        val snap = MobileHardwareDiagnostics.probeMemoryAndStorage(context)
        val prof = _profile.value
        if (estimatedMb > prof.maxTaskMemoryMb) return false
        if (snap.isLowMemory) return false
        return if (snap.totalRamMb > 0L) {
            snap.availableRamMb > estimatedMb * 4L + 128L
        } else {
            val rt = Runtime.getRuntime()
            val jvmFreeMb = (rt.maxMemory() - rt.totalMemory() + rt.freeMemory()) / (1024L * 1024L)
            jvmFreeMb > estimatedMb * 2L
        }
    }

    fun checkThermalSafeOrReason(): Pair<Boolean, String?> {
        val th = thermalProbeOverride?.invoke() ?: MobileHardwareDiagnostics.probeThermal(context)
        return th.isSafeToBenchmark to th.safetyReason
    }

    fun beginTaskTelemetry(taskName: String, backend: ComputeBackend) {
        val snap = MobileHardwareDiagnostics.captureFullSnapshot(context)
        lastSnapshot = snap
        _telemetry.value = ComputeTaskTelemetry(
            currentTaskName = taskName,
            isRunning = true,
            activeBackend = backend,
            gpuStatusText = formatGpuStatus(snap),
            cpuStatusText = "${snap.cpu.availableCores} cores • ${snap.cpu.cpuModelName}",
            gpuUtilizationEstimatePct = null,
            cpuUtilizationPercent = null,
            availableRamMb = snap.memoryAndStorage.availableRamMb,
            totalRamMb = snap.memoryAndStorage.totalRamMb,
            appHeapLimitMb = snap.memoryAndStorage.appHeapLimitMb,
            temperatureCelsius = snap.thermal.batteryTempCelsius,
            thermalStatusLabel = snap.thermal.statusLabel,
            batteryLevelPercent = snap.battery.levelPercent,
            processingSpeedLabel = "Running...",
            lastInferenceTimeMs = _telemetry.value.lastInferenceTimeMs,
            fallbackOrErrorStatus = "None (Healthy)",
            workManagerJobState = _telemetry.value.workManagerJobState
        )
    }

    fun completeTaskTelemetry(
        taskName: String,
        usedBackend: ComputeBackend,
        speedLabel: String,
        inferenceTimeMs: Long? = null,
        cpuUtilPct: Float? = null,
        gpuUtilPct: Float? = null,
        fallbackStatus: String = "None (Healthy)"
    ) {
        val snap = MobileHardwareDiagnostics.captureFullSnapshot(context)
        lastSnapshot = snap
        _telemetry.value = _telemetry.value.copy(
            currentTaskName = "Idle (Last: $taskName)",
            isRunning = false,
            activeBackend = usedBackend,
            gpuStatusText = formatGpuStatus(snap),
            cpuStatusText = "${snap.cpu.availableCores} cores • ${snap.cpu.cpuModelName}",
            gpuUtilizationEstimatePct = gpuUtilPct,
            cpuUtilizationPercent = cpuUtilPct,
            availableRamMb = snap.memoryAndStorage.availableRamMb,
            totalRamMb = snap.memoryAndStorage.totalRamMb,
            appHeapLimitMb = snap.memoryAndStorage.appHeapLimitMb,
            temperatureCelsius = snap.thermal.batteryTempCelsius,
            thermalStatusLabel = snap.thermal.statusLabel,
            batteryLevelPercent = snap.battery.levelPercent,
            processingSpeedLabel = speedLabel,
            lastInferenceTimeMs = inferenceTimeMs ?: _telemetry.value.lastInferenceTimeMs,
            fallbackOrErrorStatus = fallbackStatus
        )
    }

    /**
     * Executes a genuine cooperative GPU + CPU frame enhancement / tone-contrast pass
     * on a preview Bitmap, partitioning rows between OpenGL ES shader GPU and parallel CPU threads.
     * Falls back cleanly to CPU if GPU EGL is unavailable, thermal threshold triggers, or memory cap is tight.
     */
    suspend fun executeCooperativeBitmapPass(
        bitmap: Bitmap,
        contrastGain: Float = 1.06f,
        warmShift: Float = 0.02f,
        taskLabel: String = "Cooperative Frame Tone/Edge Pass"
    ): CooperativeWorkloadResult {
        cancelRequested.set(false)
        val w = bitmap.width.coerceAtLeast(1)
        val h = bitmap.height.coerceAtLeast(1)
        val pixelBytesMb = max(1L, (w.toLong() * h.toLong() * 8L) / (1024L * 1024L))

        val snap = lastSnapshot ?: MobileHardwareDiagnostics.captureFullSnapshot(context).also { lastSnapshot = it }
        val activeProf = selectExecutionProfile(snap, _profile.value.autoComputeEnabled, _profile.value.safeModeEnabled)
        _profile.value = activeProf

        val (thermalOk, thermalReason) = checkThermalSafeOrReason()
        if (!thermalOk) {
            completeTaskTelemetry(
                taskName = taskLabel,
                usedBackend = ComputeBackend.CPU_SAFE_SINGLE,
                speedLabel = "Aborted (Thermal Safety)",
                fallbackStatus = thermalReason ?: "Thermal threshold reached"
            )
            return CooperativeWorkloadResult(
                taskName = taskLabel,
                usedBackend = ComputeBackend.CPU_SAFE_SINGLE,
                gpuPartitionUsed = false,
                cpuFallbackTriggered = true,
                cancelled = true,
                gpuDurationMs = 0L,
                cpuDurationMs = 0L,
                totalDurationMs = 0L,
                megaPixelsProcessed = 0f,
                megaPixelsPerSec = 0f,
                fallbackReason = thermalReason
            )
        }

        if (!checkMemoryBudgetAllows(pixelBytesMb)) {
            val reason = "Memory guard: buffer ${pixelBytesMb} MB exceeds safe budget (${activeProf.maxTaskMemoryMb} MB)."
            completeTaskTelemetry(
                taskName = taskLabel,
                usedBackend = ComputeBackend.CPU_SAFE_SINGLE,
                speedLabel = "Skipped (Memory Safety)",
                fallbackStatus = reason
            )
            return CooperativeWorkloadResult(
                taskName = taskLabel,
                usedBackend = ComputeBackend.CPU_SAFE_SINGLE,
                gpuPartitionUsed = false,
                cpuFallbackTriggered = true,
                cancelled = true,
                gpuDurationMs = 0L,
                cpuDurationMs = 0L,
                totalDurationMs = 0L,
                megaPixelsProcessed = 0f,
                megaPixelsPerSec = 0f,
                fallbackReason = reason
            )
        }

        beginTaskTelemetry(taskLabel, activeProf.selectedBackend)
        val startNs = System.nanoTime()
        val cpuClockBefore = Process.getElapsedCpuTime()

        val desiredGpuRows = if (activeProf.gpuPartitionRatio > 0f && h >= 16) {
            (h * activeProf.gpuPartitionRatio).toInt().coerceIn(4, h)
        } else {
            0
        }

        var gpuDurationMs = 0L
        var cpuDurationMs = 0L
        var gpuWorked = false
        var fallbackTriggered = false
        var fallbackNote: String? = null
        var checksum = 0

        val pixels = IntArray(w * h)
        bitmap.getPixels(pixels, 0, w, 0, 0, w, h)

        var cpuStartRow = 0
        if (desiredGpuRows > 0) {
            val gpuAttempt = runCatching {
                val gT0 = System.nanoTime()
                processRowsOnGpuGles(
                    pixels = pixels,
                    width = w,
                    rowCount = desiredGpuRows,
                    contrastGain = contrastGain,
                    warmShift = warmShift,
                    preferEs31Compute = activeProf.selectedBackend == ComputeBackend.GLES31_COMPUTE
                )
                gpuDurationMs = ((System.nanoTime() - gT0) / 1_000_000L).coerceAtLeast(1L)
                true
            }
            if (gpuAttempt.isSuccess) {
                gpuWorked = true
                cpuStartRow = desiredGpuRows
            } else {
                fallbackTriggered = true
                fallbackNote = gpuAttempt.exceptionOrNull()?.message ?: "GPU GLES pass failed; fell back to CPU."
                cpuStartRow = 0
            }
        }

        if (cancelRequested.get()) {
            return CooperativeWorkloadResult(
                taskName = taskLabel,
                usedBackend = activeProf.selectedBackend,
                gpuPartitionUsed = gpuWorked,
                cpuFallbackTriggered = fallbackTriggered,
                cancelled = true,
                gpuDurationMs = gpuDurationMs,
                cpuDurationMs = 0L,
                totalDurationMs = ((System.nanoTime() - startNs) / 1_000_000L).coerceAtLeast(1L),
                megaPixelsProcessed = 0f,
                megaPixelsPerSec = 0f,
                fallbackReason = "Cancelled"
            )
        }

        if (cpuStartRow < h) {
            val cT0 = System.nanoTime()
            checksum = processRowsOnCpuParallel(
                pixels = pixels,
                width = w,
                startRow = cpuStartRow,
                endRow = h,
                threads = activeProf.maxWorkerThreads,
                contrastGain = contrastGain,
                warmShift = warmShift
            )
            cpuDurationMs = ((System.nanoTime() - cT0) / 1_000_000L).coerceAtLeast(1L)
        } else if (pixels.isNotEmpty()) {
            checksum = pixels[pixels.size / 2]
        }

        if (!cancelRequested.get() && bitmap.isMutable) {
            bitmap.setPixels(pixels, 0, w, 0, 0, w, h)
        }

        val wallMs = ((System.nanoTime() - startNs) / 1_000_000L).coerceAtLeast(1L)
        val cpuClockAfter = Process.getElapsedCpuTime()
        val cores = snap.cpu.availableCores.coerceAtLeast(1)
        val cpuUtilPct = (((cpuClockAfter - cpuClockBefore).toFloat() / (wallMs.toFloat() * cores)) * 100f)
            .coerceIn(0f, 100f)
        val gpuUtilPct = if (gpuWorked) {
            ((gpuDurationMs.toFloat() / wallMs.toFloat()) * 100f).coerceIn(1f, 100f)
        } else null

        val megaPixels = (w * h) / 1_000_000f
        val mpixPerSec = (megaPixels / (wallMs / 1000f)).coerceAtLeast(0.01f)
        val usedBackend = when {
            gpuWorked && activeProf.selectedBackend == ComputeBackend.GLES31_COMPUTE -> ComputeBackend.GLES31_COMPUTE
            gpuWorked -> ComputeBackend.GLES30_FRAGMENT_GPGPU
            activeProf.maxWorkerThreads == 1 -> ComputeBackend.CPU_SAFE_SINGLE
            else -> ComputeBackend.CPU_PARALLEL_NEON
        }

        completeTaskTelemetry(
            taskName = taskLabel,
            usedBackend = usedBackend,
            speedLabel = "${String.format("%.2f", mpixPerSec)} MPix/s (${wallMs} ms)",
            cpuUtilPct = cpuUtilPct,
            gpuUtilPct = gpuUtilPct,
            fallbackStatus = fallbackNote ?: "None (Healthy)"
        )

        return CooperativeWorkloadResult(
            taskName = taskLabel,
            usedBackend = usedBackend,
            gpuPartitionUsed = gpuWorked,
            cpuFallbackTriggered = fallbackTriggered,
            cancelled = cancelRequested.get(),
            gpuDurationMs = gpuDurationMs,
            cpuDurationMs = cpuDurationMs,
            totalDurationMs = wallMs,
            megaPixelsProcessed = megaPixels,
            megaPixelsPerSec = mpixPerSec,
            fallbackReason = fallbackNote,
            checksum = checksum
        )
    }

    /**
     * Executes parallel CPU matrix/DSP workloads bounded by Safe Mode and thread budget.
     */
    suspend fun <T> runCpuParallelMap(
        items: List<T>,
        taskLabel: String,
        transform: (T) -> Float
    ): FloatArray = coroutineScope {
        if (items.isEmpty()) return@coroutineScope FloatArray(0)
        val prof = _profile.value
        val workers = prof.maxWorkerThreads.coerceIn(1, 4)
        val chunkSize = max(1, (items.size + workers - 1) / workers)
        val out = FloatArray(items.size)
        val chunks = items.indices.chunked(chunkSize)
        val jobs = chunks.map { indices ->
            async(Dispatchers.Default) {
                for (idx in indices) {
                    if (cancelRequested.get()) throw CancellationException("Cancelled task $taskLabel")
                    out[idx] = transform(items[idx])
                }
            }
        }
        jobs.awaitAll()
        out
    }

    private suspend fun processRowsOnCpuParallel(
        pixels: IntArray,
        width: Int,
        startRow: Int,
        endRow: Int,
        threads: Int,
        contrastGain: Float,
        warmShift: Float
    ): Int = coroutineScope {
        val totalRows = (endRow - startRow).coerceAtLeast(1)
        val safeThreads = threads.coerceIn(1, min(4, totalRows))
        val rowsPerWorker = max(1, (totalRows + safeThreads - 1) / safeThreads)
        val rShift = (warmShift * 255f).toInt()
        val bShift = (-warmShift * 180f).toInt()

        val sums = (0 until safeThreads).map { workerIdx ->
            val r0 = startRow + workerIdx * rowsPerWorker
            val r1 = min(endRow, r0 + rowsPerWorker)
            async(Dispatchers.Default) {
                if (r0 >= r1) return@async 0
                var localCheck = 0
                for (y in r0 until r1) {
                    if (cancelRequested.get()) break
                    val base = y * width
                    for (x in 0 until width) {
                        val c = pixels[base + x]
                        val a = c and 0xFF000000.toInt()
                        val r = ((((c ushr 16) and 0xFF) - 128) * contrastGain + 128 + rShift).toInt().coerceIn(0, 255)
                        val g = ((((c ushr 8) and 0xFF) - 128) * contrastGain + 128).toInt().coerceIn(0, 255)
                        val b = (((c and 0xFF) - 128) * contrastGain + 128 + bShift).toInt().coerceIn(0, 255)
                        val outPx = a or (r shl 16) or (g shl 8) or b
                        pixels[base + x] = outPx
                        if ((x and 15) == 0) localCheck = localCheck xor outPx
                    }
                }
                localCheck
            }
        }.awaitAll()

        var combined = 0
        sums.forEach { combined = combined xor it }
        combined
    }

    private fun processRowsOnGpuGles(
        pixels: IntArray,
        width: Int,
        rowCount: Int,
        contrastGain: Float,
        warmShift: Float,
        preferEs31Compute: Boolean
    ) {
        val session = MobileHardwareDiagnostics.createHeadlessEglSession(width.coerceAtLeast(16), rowCount.coerceAtLeast(16))
        try {
            if (preferEs31Compute) {
                val computeAttempt = runCatching {
                    runBitmapRowsEs31Compute(pixels, width, rowCount, contrastGain, warmShift)
                }
                if (computeAttempt.isSuccess) return
            }
            runBitmapRowsFragment(pixels, width, rowCount, contrastGain, warmShift)
        } finally {
            session.release()
        }
    }

    private fun runBitmapRowsEs31Compute(
        pixels: IntArray,
        width: Int,
        rowCount: Int,
        contrastGain: Float,
        warmShift: Float
    ) {
        val count = width * rowCount
        val cs = """
            #version 310 es
            layout(local_size_x = 16, local_size_y = 16) in;
            layout(std430, binding = 0) buffer PxBuf { uint px[]; };
            uniform int uWidth;
            uniform int uHeight;
            uniform float uGain;
            uniform float uWarm;
            void main() {
                uint x = gl_GlobalInvocationID.x;
                uint y = gl_GlobalInvocationID.y;
                if (int(x) >= uWidth || int(y) >= uHeight) return;
                uint idx = y * uint(uWidth) + x;
                uint c = px[idx];
                float b = float((c >> 16u) & 255u) / 255.0;
                float g = float((c >> 8u) & 255u) / 255.0;
                float r = float(c & 255u) / 255.0;
                uint a = (c >> 24u) & 255u;
                r = clamp((r - 0.5) * uGain + 0.5 + uWarm, 0.0, 1.0);
                g = clamp((g - 0.5) * uGain + 0.5, 0.0, 1.0);
                b = clamp((b - 0.5) * uGain + 0.5 - uWarm * 0.7, 0.0, 1.0);
                uint nr = uint(r * 255.0 + 0.5);
                uint ng = uint(g * 255.0 + 0.5);
                uint nb = uint(b * 255.0 + 0.5);
                px[idx] = (a << 24u) | (nb << 16u) | (ng << 8u) | nr;
            }
        """.trimIndent()

        val sh = GLES31.glCreateShader(GLES31.GL_COMPUTE_SHADER)
        GLES31.glShaderSource(sh, cs)
        GLES31.glCompileShader(sh)
        val ok = IntArray(1)
        GLES31.glGetShaderiv(sh, GLES31.GL_COMPILE_STATUS, ok, 0)
        if (ok[0] == 0) {
            val log = GLES31.glGetShaderInfoLog(sh)
            GLES31.glDeleteShader(sh)
            throw IllegalStateException("ES 3.1 compute compile error: $log")
        }
        val prog = GLES31.glCreateProgram()
        GLES31.glAttachShader(prog, sh)
        GLES31.glLinkProgram(prog)
        GLES31.glDeleteShader(sh)
        GLES31.glGetProgramiv(prog, GLES31.GL_LINK_STATUS, ok, 0)
        if (ok[0] == 0) {
            val log = GLES31.glGetProgramInfoLog(prog)
            GLES31.glDeleteProgram(prog)
            throw IllegalStateException("ES 3.1 link error: $log")
        }

        val byteBuf = ByteBuffer.allocateDirect(count * 4).order(ByteOrder.nativeOrder())
        val intView = byteBuf.asIntBuffer()
        for (i in 0 until count) {
            val c = pixels[i]
            // Convert ARGB -> ABGR byte layout for shader extraction
            val r = (c ushr 16) and 0xFF
            val g = (c ushr 8) and 0xFF
            val b = c and 0xFF
            val a = (c ushr 24) and 0xFF
            intView.put((a shl 24) or (b shl 16) or (g shl 8) or r)
        }
        byteBuf.position(0)

        val ssbo = IntArray(1)
        GLES30.glGenBuffers(1, ssbo, 0)
        try {
            GLES30.glBindBuffer(GLES31.GL_SHADER_STORAGE_BUFFER, ssbo[0])
            GLES30.glBufferData(GLES31.GL_SHADER_STORAGE_BUFFER, count * 4, byteBuf, GLES30.GL_DYNAMIC_COPY)
            GLES30.glBindBufferBase(GLES31.GL_SHADER_STORAGE_BUFFER, 0, ssbo[0])
            GLES20.glUseProgram(prog)
            GLES20.glUniform1i(GLES20.glGetUniformLocation(prog, "uWidth"), width)
            GLES20.glUniform1i(GLES20.glGetUniformLocation(prog, "uHeight"), rowCount)
            GLES20.glUniform1f(GLES20.glGetUniformLocation(prog, "uGain"), contrastGain)
            GLES20.glUniform1f(GLES20.glGetUniformLocation(prog, "uWarm"), warmShift)

            val gx = (width + 15) / 16
            val gy = (rowCount + 15) / 16
            GLES31.glDispatchCompute(gx, gy, 1)
            GLES31.glMemoryBarrier(GLES31.GL_SHADER_STORAGE_BARRIER_BIT)
            GLES20.glFinish()

            val mapped = GLES30.glMapBufferRange(GLES31.GL_SHADER_STORAGE_BUFFER, 0, count * 4, GLES30.GL_MAP_READ_BIT) as? ByteBuffer
                ?: throw IllegalStateException("glMapBufferRange returned null")
            val outInts = mapped.order(ByteOrder.nativeOrder()).asIntBuffer()
            for (i in 0 until count) {
                val abgr = outInts.get(i)
                val a = (abgr ushr 24) and 0xFF
                val b = (abgr ushr 16) and 0xFF
                val g = (abgr ushr 8) and 0xFF
                val r = abgr and 0xFF
                pixels[i] = Color.argb(a, r, g, b)
            }
            GLES30.glUnmapBuffer(GLES31.GL_SHADER_STORAGE_BUFFER)
        } finally {
            GLES30.glDeleteBuffers(1, ssbo, 0)
            GLES20.glDeleteProgram(prog)
        }
    }

    private fun runBitmapRowsFragment(
        pixels: IntArray,
        width: Int,
        rowCount: Int,
        contrastGain: Float,
        warmShift: Float
    ) {
        val count = width * rowCount
        val inBuf = ByteBuffer.allocateDirect(count * 4)
        for (i in 0 until count) {
            val c = pixels[i]
            inBuf.put(((c ushr 16) and 0xFF).toByte())
            inBuf.put(((c ushr 8) and 0xFF).toByte())
            inBuf.put((c and 0xFF).toByte())
            inBuf.put(((c ushr 24) and 0xFF).toByte())
        }
        inBuf.position(0)

        val texIds = IntArray(1)
        GLES20.glGenTextures(1, texIds, 0)
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, texIds[0])
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_NEAREST)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_NEAREST)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE)
        GLES20.glTexImage2D(GLES20.GL_TEXTURE_2D, 0, GLES20.GL_RGBA, width, rowCount, 0, GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, inBuf)

        val vs = """
            attribute vec2 aPos;
            varying vec2 vUv;
            void main() {
                vUv = aPos * 0.5 + 0.5;
                gl_Position = vec4(aPos, 0.0, 1.0);
            }
        """.trimIndent()
        val fs = """
            precision mediump float;
            varying vec2 vUv;
            uniform sampler2D uTex;
            uniform float uGain;
            uniform float uWarm;
            void main() {
                vec4 c = texture2D(uTex, vUv);
                vec3 rgb = c.rgb;
                rgb.r = clamp((rgb.r - 0.5) * uGain + 0.5 + uWarm, 0.0, 1.0);
                rgb.g = clamp((rgb.g - 0.5) * uGain + 0.5, 0.0, 1.0);
                rgb.b = clamp((rgb.b - 0.5) * uGain + 0.5 - uWarm * 0.7, 0.0, 1.0);
                gl_FragColor = vec4(rgb, c.a);
            }
        """.trimIndent()

        val prog = linkGlProgram(vs, fs)
        val quad = floatArrayOf(-1f, -1f, 1f, -1f, -1f, 1f, 1f, 1f)
        val quadBuf = ByteBuffer.allocateDirect(quad.size * 4).order(ByteOrder.nativeOrder()).asFloatBuffer().apply {
            put(quad)
            position(0)
        }
        val outBuf = ByteBuffer.allocateDirect(count * 4)

        try {
            GLES20.glViewport(0, 0, width, rowCount)
            GLES20.glUseProgram(prog)
            val aPos = GLES20.glGetAttribLocation(prog, "aPos")
            GLES20.glEnableVertexAttribArray(aPos)
            GLES20.glVertexAttribPointer(aPos, 2, GLES20.GL_FLOAT, false, 0, quadBuf)
            GLES20.glActiveTexture(GLES20.GL_TEXTURE0)
            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, texIds[0])
            GLES20.glUniform1i(GLES20.glGetUniformLocation(prog, "uTex"), 0)
            GLES20.glUniform1f(GLES20.glGetUniformLocation(prog, "uGain"), contrastGain)
            GLES20.glUniform1f(GLES20.glGetUniformLocation(prog, "uWarm"), warmShift)
            GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4)
            GLES20.glFinish()
            GLES20.glReadPixels(0, 0, width, rowCount, GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, outBuf)

            outBuf.position(0)
            for (i in 0 until count) {
                val r = outBuf.get().toInt() and 0xFF
                val g = outBuf.get().toInt() and 0xFF
                val b = outBuf.get().toInt() and 0xFF
                val a = outBuf.get().toInt() and 0xFF
                pixels[i] = Color.argb(a, r, g, b)
            }
        } finally {
            GLES20.glDeleteTextures(1, texIds, 0)
            GLES20.glDeleteProgram(prog)
        }
    }

    private fun linkGlProgram(vsSrc: String, fsSrc: String): Int {
        fun compile(type: Int, src: String): Int {
            val s = GLES20.glCreateShader(type)
            GLES20.glShaderSource(s, src)
            GLES20.glCompileShader(s)
            val ok = IntArray(1)
            GLES20.glGetShaderiv(s, GLES20.GL_COMPILE_STATUS, ok, 0)
            if (ok[0] == 0) {
                val log = GLES20.glGetShaderInfoLog(s)
                GLES20.glDeleteShader(s)
                throw IllegalStateException("Shader compile failed: $log")
            }
            return s
        }
        val vs = compile(GLES20.GL_VERTEX_SHADER, vsSrc)
        val fs = compile(GLES20.GL_FRAGMENT_SHADER, fsSrc)
        val p = GLES20.glCreateProgram()
        GLES20.glAttachShader(p, vs)
        GLES20.glAttachShader(p, fs)
        GLES20.glLinkProgram(p)
        GLES20.glDeleteShader(vs)
        GLES20.glDeleteShader(fs)
        val ok = IntArray(1)
        GLES20.glGetProgramiv(p, GLES20.GL_LINK_STATUS, ok, 0)
        if (ok[0] == 0) {
            val log = GLES20.glGetProgramInfoLog(p)
            GLES20.glDeleteProgram(p)
            throw IllegalStateException("Program link failed: $log")
        }
        return p
    }

    private fun updateTelemetrySnapshot(
        snap: HardwareDiagnosticSnapshot,
        prof: ComputeExecutionProfile,
        taskName: String,
        running: Boolean
    ) {
        _telemetry.value = _telemetry.value.copy(
            currentTaskName = taskName,
            isRunning = running,
            activeBackend = prof.selectedBackend,
            gpuStatusText = formatGpuStatus(snap),
            cpuStatusText = "${snap.cpu.availableCores} cores • ${snap.cpu.cpuModelName}",
            availableRamMb = snap.memoryAndStorage.availableRamMb,
            totalRamMb = snap.memoryAndStorage.totalRamMb,
            appHeapLimitMb = snap.memoryAndStorage.appHeapLimitMb,
            temperatureCelsius = snap.thermal.batteryTempCelsius,
            thermalStatusLabel = snap.thermal.statusLabel,
            batteryLevelPercent = snap.battery.levelPercent,
            fallbackOrErrorStatus = prof.selectionReason
        )
    }

    private fun formatGpuStatus(snap: HardwareDiagnosticSnapshot): String {
        return if (snap.gpu.eglAvailable) {
            "${snap.gpu.vendor} ${snap.gpu.renderer} (ES ${snap.gpu.glesContextMajor}.x, Compute=${snap.gpu.computeShaderSupported})"
        } else {
            "EGL Unavailable (${snap.gpu.probeError ?: "CPU fallback"})"
        }
    }
}
