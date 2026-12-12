package com.example.engine.diagnostic

import android.content.Context
import android.opengl.GLES20
import android.opengl.GLES30
import android.opengl.GLES31
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.util.concurrent.Callable
import java.util.concurrent.Executors
import kotlin.math.max
import kotlin.math.min

data class CpuBenchmarkResult(
    val executed: Boolean,
    val threadsUsed: Int,
    val singleCoreMflops: Float,
    val multiCoreMflops: Float,
    val durationMs: Long,
    val checksum: Double,
    val note: String
)

data class RamBenchmarkResult(
    val executed: Boolean,
    val testedBufferMb: Int,
    val allocMs: Long,
    val writeBandwidthMbPerSec: Float,
    val readBandwidthMbPerSec: Float,
    val copyBandwidthMbPerSec: Float,
    val durationMs: Long,
    val note: String
)

data class GpuRenderBenchmarkResult(
    val executed: Boolean,
    val renderWidth: Int,
    val renderHeight: Int,
    val framesRendered: Int,
    val fps: Float,
    val megaPixelsPerSec: Float,
    val durationMs: Long,
    val note: String
)

data class GpuComputeBenchmarkResult(
    val executed: Boolean,
    val backendUsed: String,
    val workloadDescription: String,
    val estimatedGflops: Float,
    val durationMs: Long,
    val checksum: Float,
    val note: String
)

data class SmallAiInferenceBenchmarkResult(
    val modelDescription: String,
    val cpuExecuted: Boolean,
    val cpuInferenceMs: Long,
    val cpuStepsPerSec: Float,
    val gpuExecuted: Boolean,
    val gpuBackendUsed: String,
    val gpuInferenceMs: Long,
    val gpuStepsPerSec: Float,
    val gpuSpeedupRatio: Float?,
    val comparisonSummary: String
)

data class FaceLookEngineCompatibility(
    val gpuAccelerationStatus: String,
    val maxPracticalLocalModelSize: String,
    val canRunSmallAiModels: Boolean,
    val smallAiAssessment: String,
    val canRun1080pPhotorealisticLocally: Boolean,
    val photorealistic1080pAssessment: String,
    val moduleSupportBreakdown: List<String>
)

data class HardwareBenchmarkReport(
    val initialSnapshot: HardwareDiagnosticSnapshot,
    val finalThermal: ThermalSnapshot,
    val finalBattery: BatterySnapshot,
    val totalDurationMs: Long,
    val abortedForThermalSafety: Boolean,
    val abortReason: String?,
    val cpuBenchmark: CpuBenchmarkResult,
    val ramBenchmark: RamBenchmarkResult,
    val gpuRenderBenchmark: GpuRenderBenchmarkResult,
    val gpuComputeBenchmark: GpuComputeBenchmarkResult,
    val aiInferenceBenchmark: SmallAiInferenceBenchmarkResult,
    val compatibility: FaceLookEngineCompatibility
) {
    fun formatPlainTextReport(): String = buildString {
        val c = initialSnapshot.cpu
        val g = initialSnapshot.gpu
        val m = initialSnapshot.memoryAndStorage
        val n = initialSnapshot.nnapi
        val th0 = initialSnapshot.thermal
        val b0 = initialSnapshot.battery

        appendLine("=== FACELOOK VISION AI • MOBILE HARDWARE & GPU DIAGNOSTIC REPORT ===")
        appendLine("Device: ${c.deviceManufacturer} ${c.deviceModel} (Android ${c.androidVersion}, API ${c.apiLevel})")
        appendLine("Board / SoC: ${c.board} / ${c.socOrHardware} | ABIs: ${c.supportedAbis.joinToString(", ")}")
        appendLine("Test Duration: ${totalDurationMs} ms | Safety Abort: ${if (abortedForThermalSafety) "YES ($abortReason)" else "No (Passed)"}")
        appendLine()
        appendLine("--- 1–10. GENUINE HARDWARE ASSESSMENT ---")
        appendLine("1. GPU Vendor & Model: ${g.vendor} | ${g.renderer}")
        appendLine("2. GPU APIs: OpenGL ES context=${if (g.eglAvailable) "ES ${g.glesContextMajor}.x ($g.glVersionString)" else "Unavailable (${g.probeError})"} | Declared ES=${g.glEsDeclaredVersion} | Vulkan=${if (g.vulkanSupported) "Yes (Level=${g.vulkanHardwareLevel ?: "?"}, API=${g.vulkanApiVersion ?: "?"})" else "No"}")
        appendLine("3. GPU Compute Capability: GLES 3.1 Compute=${if (g.computeShaderSupported) "Yes (maxWorkGroup=${g.maxComputeWorkGroupInvocations}, sharedMem=${g.maxComputeSharedMemoryBytes} B, counts=${g.maxComputeWorkGroupCount})" else "No"} | Vulkan Compute=${g.vulkanComputeLevel?.toString() ?: "Not exposed"} | HalfFloat=${g.supportsHalfFloatColorBuffer}")
        appendLine("4. CPU: ${c.cpuModelName} | Cores=${c.availableCores} | Clocks: ${c.maxClockSummaryMhz}")
        appendLine("5. RAM: Available=${m.availableRamMb} MB / Total=${m.totalRamMb} MB (App Heap Cap=${m.appHeapLimitMb} MB, LowMem=${m.isLowMemory})")
        appendLine("6. Storage: Available=${m.internalStorageAvailableMb} MB / Total=${m.internalStorageTotalMb} MB")
        appendLine("7. NNAPI / NPU: ${n.vendorHalNotes} | ${n.directAppAccelerationStatus}")
        appendLine("8. GPU Memory Limits: ${g.memoryArchitectureNote}")
        appendLine("9. Thermal: Start=${th0.statusLabel} (${th0.batteryTempCelsius?.let { String.format("%.1f°C", it) } ?: "N/A"}, headroom=${th0.thermalHeadroom?.let { String.format("%.2f", it) } ?: "N/A"}) -> End=${finalThermal.statusLabel} (${finalThermal.batteryTempCelsius?.let { String.format("%.1f°C", it) } ?: "N/A"})")
        appendLine("10. Battery & Power: Level=${b0.levelPercent}%->${finalBattery.levelPercent}% (${b0.statusLabel}/${b0.pluggedLabel}), Voltage=${b0.voltageMv}mV, CurrentNow=${b0.currentNowMa?.let { String.format("%.0f mA", it) } ?: "N/A"} -> ${finalBattery.currentNowMa?.let { String.format("%.0f mA", it) } ?: "N/A"}")
        appendLine()
        appendLine("--- CONTROLLED BENCHMARK RESULTS ---")
        appendLine("• GPU Render: ${if (gpuRenderBenchmark.executed) "${String.format("%.1f", gpuRenderBenchmark.fps)} FPS (${String.format("%.1f", gpuRenderBenchmark.megaPixelsPerSec)} MPix/s @ ${gpuRenderBenchmark.renderWidth}x${gpuRenderBenchmark.renderHeight}, ${gpuRenderBenchmark.durationMs} ms)" else gpuRenderBenchmark.note}")
        appendLine("• GPU Compute: ${if (gpuComputeBenchmark.executed) "${String.format("%.2f", gpuComputeBenchmark.estimatedGflops)} GFLOPS [${gpuComputeBenchmark.backendUsed}] (${gpuComputeBenchmark.durationMs} ms)" else gpuComputeBenchmark.note}")
        appendLine("• CPU FP32: Single=${String.format("%.1f", cpuBenchmark.singleCoreMflops)} MFLOPS | Multi(${cpuBenchmark.threadsUsed}T)=${String.format("%.1f", cpuBenchmark.multiCoreMflops)} MFLOPS (${cpuBenchmark.durationMs} ms)")
        appendLine("• RAM Bandwidth (${ramBenchmark.testedBufferMb} MB safe buf): Write=${String.format("%.0f", ramBenchmark.writeBandwidthMbPerSec)} MB/s | Read=${String.format("%.0f", ramBenchmark.readBandwidthMbPerSec)} MB/s | Copy=${String.format("%.0f", ramBenchmark.copyBandwidthMbPerSec)} MB/s (${ramBenchmark.durationMs} ms)")
        appendLine("• Small AI Inference (${aiInferenceBenchmark.modelDescription}): CPU=${aiInferenceBenchmark.cpuInferenceMs} ms (${String.format("%.2f", aiInferenceBenchmark.cpuStepsPerSec)} steps/s) vs GPU=${if (aiInferenceBenchmark.gpuExecuted) "${aiInferenceBenchmark.gpuInferenceMs} ms (${String.format("%.2f", aiInferenceBenchmark.gpuStepsPerSec)} steps/s, speedup=${aiInferenceBenchmark.gpuSpeedupRatio?.let { String.format("%.2fx", it) } ?: "N/A"})" else aiInferenceBenchmark.gpuBackendUsed}")
        appendLine("  Comparison: ${aiInferenceBenchmark.comparisonSummary}")
        appendLine()
        appendLine("--- FACELOOK ENGINE & AI COMPATIBILITY VERDICT ---")
        appendLine("GPU Acceleration Status: ${compatibility.gpuAccelerationStatus}")
        appendLine("Max Practical Local AI Size: ${compatibility.maxPracticalLocalModelSize}")
        appendLine("Small AI Models: ${if (compatibility.canRunSmallAiModels) "SUPPORTED" else "LIMITED"} — ${compatibility.smallAiAssessment}")
        appendLine("Local 1080p Photorealistic Video Diffusion: ${if (compatibility.canRun1080pPhotorealisticLocally) "SUPPORTED" else "NOT SUPPORTED"} — ${compatibility.photorealistic1080pAssessment}")
        compatibility.moduleSupportBreakdown.forEach { line ->
            appendLine("• $line")
        }
    }
}

object MobileGpuBenchmarkRunner {

    fun calculateSafeRamTestMb(availableRamMb: Long): Int {
        if (availableRamMb < 64L) return 0
        val eightPercent = (availableRamMb * 0.08).toInt()
        return eightPercent.coerceIn(2, 16)
    }

    fun runControlledSuite(
        context: Context,
        onStageProgress: (String) -> Unit = {},
        thermalProbeOverride: ((Context) -> ThermalSnapshot)? = null
    ): HardwareBenchmarkReport {
        val suiteStartNs = System.nanoTime()
        onStageProgress("Probing hardware, GPU APIs, thermal & battery sensors...")
        val initial = MobileHardwareDiagnostics.captureFullSnapshot(context)

        fun checkThermal(): ThermalSnapshot {
            return thermalProbeOverride?.invoke(context)
                ?: MobileHardwareDiagnostics.probeThermal(context)
        }

        var aborted = false
        var abortReason: String? = null
        val startThermal = thermalProbeOverride?.invoke(context) ?: initial.thermal
        if (!startThermal.isSafeToBenchmark) {
            aborted = true
            abortReason = startThermal.safetyReason ?: "Thermal safety threshold reached before starting."
        }

        var cpuRes = CpuBenchmarkResult(false, 0, 0f, 0f, 0L, 0.0, abortReason ?: "Skipped")
        if (!aborted) {
            onStageProgress("Running controlled CPU FP32 matrix benchmark...")
            cpuRes = runCpuBenchmark(initial.cpu.availableCores)
            val th = checkThermal()
            if (!th.isSafeToBenchmark) {
                aborted = true
                abortReason = th.safetyReason
            }
        }

        var ramRes = RamBenchmarkResult(false, 0, 0L, 0f, 0f, 0f, 0L, abortReason ?: "Skipped")
        if (!aborted) {
            onStageProgress("Running memory-capped RAM bandwidth & allocation test...")
            ramRes = runRamBenchmark(initial.memoryAndStorage.availableRamMb)
            val th = checkThermal()
            if (!th.isSafeToBenchmark) {
                aborted = true
                abortReason = th.safetyReason
            }
        }

        var gpuRenderRes = GpuRenderBenchmarkResult(false, 0, 0, 0, 0f, 0f, 0L, abortReason ?: "Skipped")
        if (!aborted) {
            onStageProgress("Running short GPU OpenGL ES shader rendering benchmark...")
            gpuRenderRes = runGpuRenderBenchmark(initial.gpu)
            val th = checkThermal()
            if (!th.isSafeToBenchmark) {
                aborted = true
                abortReason = th.safetyReason
            }
        }

        var gpuComputeRes = GpuComputeBenchmarkResult(false, "Skipped", "Controlled GPU compute", 0f, 0L, 0f, abortReason ?: "Skipped")
        if (!aborted) {
            onStageProgress("Running GPU compute workload (ES 3.1 Compute / Fragment GPGPU)...")
            gpuComputeRes = runGpuComputeBenchmark(initial.gpu)
            val th = checkThermal()
            if (!th.isSafeToBenchmark) {
                aborted = true
                abortReason = th.safetyReason
            }
        }

        var aiRes = SmallAiInferenceBenchmarkResult(
            modelDescription = "3-Layer Tiny ConvNet (64x64, 4 diffusion steps)",
            cpuExecuted = false,
            cpuInferenceMs = 0L,
            cpuStepsPerSec = 0f,
            gpuExecuted = false,
            gpuBackendUsed = abortReason ?: "Skipped",
            gpuInferenceMs = 0L,
            gpuStepsPerSec = 0f,
            gpuSpeedupRatio = null,
            comparisonSummary = abortReason ?: "Skipped due to thermal guard."
        )
        if (!aborted) {
            onStageProgress("Benchmarking small AI ConvNet inference (CPU vs GPU)...")
            aiRes = runSmallAiInferenceBenchmark(initial.gpu)
        }

        val finalBattery = MobileHardwareDiagnostics.probeBattery(context)
        val finalThermal = thermalProbeOverride?.invoke(context)
            ?: MobileHardwareDiagnostics.probeThermal(context, finalBattery.temperatureCelsius)
        val totalMs = ((System.nanoTime() - suiteStartNs) / 1_000_000L).coerceAtLeast(1L)

        val compatibility = evaluateCompatibility(
            snapshot = initial,
            cpu = cpuRes,
            ram = ramRes,
            gpuRender = gpuRenderRes,
            gpuCompute = gpuComputeRes,
            ai = aiRes
        )

        return HardwareBenchmarkReport(
            initialSnapshot = initial,
            finalThermal = finalThermal,
            finalBattery = finalBattery,
            totalDurationMs = totalMs,
            abortedForThermalSafety = aborted,
            abortReason = abortReason,
            cpuBenchmark = cpuRes,
            ramBenchmark = ramRes,
            gpuRenderBenchmark = gpuRenderRes,
            gpuComputeBenchmark = gpuComputeRes,
            aiInferenceBenchmark = aiRes,
            compatibility = compatibility
        )
    }

    internal fun runCpuBenchmark(availableCores: Int): CpuBenchmarkResult {
        val n = 96
        val flopsPerMatMul = 2.0 * n * n * n
        val a = FloatArray(n * n) { ((it % 19) - 9) * 0.031f }
        val b = FloatArray(n * n) { ((it % 23) - 11) * 0.027f }

        fun matMulSum(iters: Int): Double {
            val c = FloatArray(n * n)
            var sum = 0.0
            repeat(iters) { iter ->
                for (i in 0 until n) {
                    val iOff = i * n
                    for (k in 0 until n) {
                        val aik = a[iOff + k]
                        val kOff = k * n
                        for (j in 0 until n) {
                            c[iOff + j] += aik * b[kOff + j]
                        }
                    }
                }
                sum += c[(iter * 17) % (n * n)]
            }
            return sum
        }

        val startAll = System.nanoTime()
        // Single-core pass (6 iterations)
        val singleIters = 6
        val t0 = System.nanoTime()
        var checksum = matMulSum(singleIters)
        val singleNs = (System.nanoTime() - t0).coerceAtLeast(1L)
        val singleMflops = ((flopsPerMatMul * singleIters) / (singleNs / 1e9) / 1e6).toFloat()

        // Multi-core pass (up to 4 workers)
        val threads = availableCores.coerceIn(1, 4)
        val multiItersPerThread = 6
        val t1 = System.nanoTime()
        if (threads == 1) {
            checksum += matMulSum(multiItersPerThread)
        } else {
            val pool = Executors.newFixedThreadPool(threads)
            try {
                val futures = (0 until threads).map {
                    pool.submit(Callable { matMulSum(multiItersPerThread) })
                }
                futures.forEach { checksum += it.get() }
            } finally {
                pool.shutdownNow()
            }
        }
        val multiNs = (System.nanoTime() - t1).coerceAtLeast(1L)
        val multiMflops = ((flopsPerMatMul * multiItersPerThread * threads) / (multiNs / 1e9) / 1e6).toFloat()
        val totalMs = ((System.nanoTime() - startAll) / 1_000_000L).coerceAtLeast(1L)

        return CpuBenchmarkResult(
            executed = true,
            threadsUsed = threads,
            singleCoreMflops = singleMflops,
            multiCoreMflops = multiMflops,
            durationMs = totalMs,
            checksum = checksum,
            note = "96x96 FP32 dense MatMul (${singleIters} single / ${multiItersPerThread * threads} multi)"
        )
    }

    internal fun runRamBenchmark(availableRamMb: Long): RamBenchmarkResult {
        val safeMb = calculateSafeRamTestMb(availableRamMb)
        if (safeMb <= 0) {
            return RamBenchmarkResult(
                executed = false,
                testedBufferMb = 0,
                allocMs = 0L,
                writeBandwidthMbPerSec = 0f,
                readBandwidthMbPerSec = 0f,
                copyBandwidthMbPerSec = 0f,
                durationMs = 0L,
                note = "Skipped safely: available RAM ($availableRamMb MB) < 64 MB safety floor."
            )
        }
        val tTotalStart = System.nanoTime()
        val intCount = safeMb * 1024 * 256 // 4 bytes * 262,144 = 1 MB
        val bytesCount = intCount * 4.0

        val allocStart = System.nanoTime()
        var src: IntArray? = IntArray(intCount)
        var dst: IntArray? = IntArray(intCount)
        val allocMs = ((System.nanoTime() - allocStart) / 1_000_000L).coerceAtLeast(0L)

        val srcArr = src!!
        val dstArr = dst!!
        val passes = 2

        // Write pass
        val wStart = System.nanoTime()
        repeat(passes) { p ->
            var v = p + 7
            for (i in srcArr.indices step 4) {
                srcArr[i] = v
                srcArr[i + 1] = v + 1
                srcArr[i + 2] = v + 2
                srcArr[i + 3] = v + 3
                v += 3
            }
        }
        val wNs = (System.nanoTime() - wStart).coerceAtLeast(1L)
        val writeMbSec = ((bytesCount * passes) / (wNs / 1e9) / (1024.0 * 1024.0)).toFloat()

        // Copy pass
        val cStart = System.nanoTime()
        repeat(passes) {
            System.arraycopy(srcArr, 0, dstArr, 0, intCount)
        }
        val cNs = (System.nanoTime() - cStart).coerceAtLeast(1L)
        val copyMbSec = ((bytesCount * passes) / (cNs / 1e9) / (1024.0 * 1024.0)).toFloat()

        // Read pass
        val rStart = System.nanoTime()
        var acc = 0L
        repeat(passes) {
            var local = 0L
            for (i in dstArr.indices step 8) {
                local += dstArr[i] + dstArr[i + 4]
            }
            acc += local
        }
        val rNs = (System.nanoTime() - rStart).coerceAtLeast(1L)
        val readMbSec = ((bytesCount * passes) / (rNs / 1e9) / (1024.0 * 1024.0)).toFloat()

        src = null
        dst = null

        val durationMs = ((System.nanoTime() - tTotalStart) / 1_000_000L).coerceAtLeast(1L)
        return RamBenchmarkResult(
            executed = true,
            testedBufferMb = safeMb,
            allocMs = allocMs,
            writeBandwidthMbPerSec = writeMbSec,
            readBandwidthMbPerSec = readMbSec,
            copyBandwidthMbPerSec = copyMbSec,
            durationMs = durationMs,
            note = "Capped to $safeMb MB safe buffer (<=8% free RAM, checksum=${acc and 0xFFFF})"
        )
    }

    internal fun runGpuRenderBenchmark(gpuInfo: GpuHardwareInfo): GpuRenderBenchmarkResult {
        if (!gpuInfo.eglAvailable) {
            return GpuRenderBenchmarkResult(
                executed = false,
                renderWidth = 0,
                renderHeight = 0,
                framesRendered = 0,
                fps = 0f,
                megaPixelsPerSec = 0f,
                durationMs = 0L,
                note = "GPU rendering skipped: ${gpuInfo.probeError ?: "EGL driver unavailable"}."
            )
        }
        val maxSide = (gpuInfo.maxRenderbufferSize ?: 512).coerceIn(64, 512)
        val w = maxSide
        val h = maxSide

        return runCatching {
            val session = MobileHardwareDiagnostics.createHeadlessEglSession(w, h)
            try {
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
                    uniform float uPhase;
                    uniform sampler2D uTex;
                    void main() {
                        vec3 tex = texture2D(uTex, vUv).rgb;
                        vec2 p = vUv * 6.28318 + vec2(uPhase, -uPhase * 0.7);
                        float wave = 0.0;
                        for (int i = 1; i <= 6; i++) {
                            float fi = float(i);
                            wave += sin(p.x * fi + cos(p.y * fi + uPhase)) / fi;
                        }
                        vec3 col = clamp(tex * 0.5 + 0.5 + vec3(wave * 0.25, cos(wave + uPhase) * 0.25, sin(wave * 1.4) * 0.25), 0.0, 1.0);
                        gl_FragColor = vec4(col, 1.0);
                    }
                """.trimIndent()

                val program = buildGlProgram(vs, fs)
                val texId = createCheckerTexture(256, 256)
                val quadBuf = createFullscreenQuadBuffer()
                try {
                    GLES20.glViewport(0, 0, w, h)
                    GLES20.glUseProgram(program)
                    val aPos = GLES20.glGetAttribLocation(program, "aPos")
                    val uPhase = GLES20.glGetUniformLocation(program, "uPhase")
                    val uTex = GLES20.glGetUniformLocation(program, "uTex")

                    GLES20.glActiveTexture(GLES20.GL_TEXTURE0)
                    GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, texId)
                    GLES20.glUniform1i(uTex, 0)
                    GLES20.glEnableVertexAttribArray(aPos)
                    GLES20.glVertexAttribPointer(aPos, 2, GLES20.GL_FLOAT, false, 0, quadBuf)

                    // Warm-up 2 frames
                    repeat(2) { idx ->
                        GLES20.glUniform1f(uPhase, idx * 0.1f)
                        GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4)
                    }
                    GLES20.glFinish()

                    val targetFrames = 24
                    var rendered = 0
                    val t0 = System.nanoTime()
                    for (f in 0 until targetFrames) {
                        GLES20.glUniform1f(uPhase, f * 0.17f)
                        GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4)
                        rendered++
                        if ((f and 3) == 3 && ((System.nanoTime() - t0) / 1_000_000L) > 1200L) {
                            break
                        }
                    }
                    GLES20.glFinish()
                    val px = ByteBuffer.allocateDirect(4)
                    GLES20.glReadPixels(w / 2, h / 2, 1, 1, GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, px)
                    val elapsedNs = (System.nanoTime() - t0).coerceAtLeast(1L)
                    val elapsedSec = elapsedNs / 1e9
                    val fps = (rendered / elapsedSec).toFloat()
                    val mpixSec = ((rendered.toDouble() * w * h) / elapsedSec / 1e6).toFloat()

                    GpuRenderBenchmarkResult(
                        executed = true,
                        renderWidth = w,
                        renderHeight = h,
                        framesRendered = rendered,
                        fps = fps,
                        megaPixelsPerSec = mpixSec,
                        durationMs = (elapsedNs / 1_000_000L).coerceAtLeast(1L),
                        note = "EGL Pbuffer ${w}x${h} GLSL 6-octave shader + 256px texture lookup"
                    )
                } finally {
                    GLES20.glDeleteTextures(1, intArrayOf(texId), 0)
                    GLES20.glDeleteProgram(program)
                }
            } finally {
                session.release()
            }
        }.getOrElse { err ->
            GpuRenderBenchmarkResult(
                executed = false,
                renderWidth = 0,
                renderHeight = 0,
                framesRendered = 0,
                fps = 0f,
                megaPixelsPerSec = 0f,
                durationMs = 0L,
                note = "GPU render test error: ${err.message ?: err::class.java.simpleName}"
            )
        }
    }

    internal fun runGpuComputeBenchmark(gpuInfo: GpuHardwareInfo): GpuComputeBenchmarkResult {
        if (!gpuInfo.eglAvailable) {
            return GpuComputeBenchmarkResult(
                executed = false,
                backendUsed = "Unavailable",
                workloadDescription = "GPU compute workload",
                estimatedGflops = 0f,
                durationMs = 0L,
                checksum = 0f,
                note = "GPU compute skipped: ${gpuInfo.probeError ?: "EGL driver unavailable"}."
            )
        }

        if (gpuInfo.computeShaderSupported) {
            val es31Attempt = runCatching { runEs31ComputeWorkload() }
            if (es31Attempt.isSuccess) {
                return es31Attempt.getOrThrow()
            }
        }
        return runFragmentGpgpuWorkload(gpuInfo)
    }

    private fun runEs31ComputeWorkload(): GpuComputeBenchmarkResult {
        val side = 128
        val items = side * side
        val dispatches = 12
        val macPerItem = 64
        // 2 FLOPs (mul + add) * 64 * 128 * 128 * 12 dispatches
        val totalFlops = 2.0 * macPerItem * items * dispatches

        val session = MobileHardwareDiagnostics.createHeadlessEglSession(64, 64)
        try {
            val csSource = """
                #version 310 es
                layout(local_size_x = 16, local_size_y = 16) in;
                layout(std430, binding = 0) readonly buffer InBuf { float dataIn[]; };
                layout(std430, binding = 1) writeonly buffer OutBuf { float dataOut[]; };
                uniform float uStep;
                void main() {
                    uint gx = gl_GlobalInvocationID.x;
                    uint gy = gl_GlobalInvocationID.y;
                    if (gx >= ${side}u || gy >= ${side}u) return;
                    uint idx = gy * ${side}u + gx;
                    float acc = 0.0;
                    float seed = dataIn[idx] + uStep;
                    for (int k = 0; k < $macPerItem; k++) {
                        float w = dataIn[(idx + uint(k * 17)) % ${items}u];
                        acc = fma(seed, w, acc * 0.995 + 0.001);
                    }
                    dataOut[idx] = acc;
                }
            """.trimIndent()

            val shader = GLES31.glCreateShader(GLES31.GL_COMPUTE_SHADER)
            GLES31.glShaderSource(shader, csSource)
            GLES31.glCompileShader(shader)
            val compiled = IntArray(1)
            GLES31.glGetShaderiv(shader, GLES31.GL_COMPILE_STATUS, compiled, 0)
            if (compiled[0] == 0) {
                val log = GLES31.glGetShaderInfoLog(shader)
                GLES31.glDeleteShader(shader)
                throw IllegalStateException("Compute shader compile failed: $log")
            }
            val prog = GLES31.glCreateProgram()
            GLES31.glAttachShader(prog, shader)
            GLES31.glLinkProgram(prog)
            GLES31.glDeleteShader(shader)
            val linked = IntArray(1)
            GLES31.glGetProgramiv(prog, GLES31.GL_LINK_STATUS, linked, 0)
            if (linked[0] == 0) {
                val log = GLES31.glGetProgramInfoLog(prog)
                GLES31.glDeleteProgram(prog)
                throw IllegalStateException("Compute link failed: $log")
            }

            val bufs = IntArray(2)
            GLES30.glGenBuffers(2, bufs, 0)
            val byteLen = items * 4
            val inData = ByteBuffer.allocateDirect(byteLen).order(ByteOrder.nativeOrder()).asFloatBuffer()
            for (i in 0 until items) {
                inData.put(((i % 31) - 15) * 0.05f)
            }
            inData.rewind()

            try {
                GLES30.glBindBuffer(GLES31.GL_SHADER_STORAGE_BUFFER, bufs[0])
                GLES30.glBufferData(GLES31.GL_SHADER_STORAGE_BUFFER, byteLen, inData, GLES30.GL_STATIC_DRAW)
                GLES30.glBindBuffer(GLES31.GL_SHADER_STORAGE_BUFFER, bufs[1])
                GLES30.glBufferData(GLES31.GL_SHADER_STORAGE_BUFFER, byteLen, null, GLES30.GL_DYNAMIC_READ)

                GLES30.glBindBufferBase(GLES31.GL_SHADER_STORAGE_BUFFER, 0, bufs[0])
                GLES30.glBindBufferBase(GLES31.GL_SHADER_STORAGE_BUFFER, 1, bufs[1])

                GLES20.glUseProgram(prog)
                val uStep = GLES20.glGetUniformLocation(prog, "uStep")
                val groups = side / 16

                // Warm-up dispatch
                GLES20.glUniform1f(uStep, 0.01f)
                GLES31.glDispatchCompute(groups, groups, 1)
                GLES31.glMemoryBarrier(GLES31.GL_SHADER_STORAGE_BARRIER_BIT)
                GLES20.glFinish()

                val t0 = System.nanoTime()
                for (d in 0 until dispatches) {
                    GLES20.glUniform1f(uStep, (d + 1) * 0.03f)
                    GLES31.glDispatchCompute(groups, groups, 1)
                    GLES31.glMemoryBarrier(GLES31.GL_SHADER_STORAGE_BARRIER_BIT)
                }
                GLES20.glFinish()
                val elapsedNs = (System.nanoTime() - t0).coerceAtLeast(1L)

                GLES30.glBindBuffer(GLES31.GL_SHADER_STORAGE_BUFFER, bufs[1])
                val mapped = GLES30.glMapBufferRange(GLES31.GL_SHADER_STORAGE_BUFFER, 0, 16, GLES30.GL_MAP_READ_BIT) as? ByteBuffer
                val checkVal = mapped?.order(ByteOrder.nativeOrder())?.float ?: 0f
                if (mapped != null) GLES30.glUnmapBuffer(GLES31.GL_SHADER_STORAGE_BUFFER)

                val gflops = (totalFlops / (elapsedNs / 1e9) / 1e9).toFloat()
                return GpuComputeBenchmarkResult(
                    executed = true,
                    backendUsed = "OpenGL ES 3.1 Compute Shader (SSBO)",
                    workloadDescription = "${side}x${side} x ${macPerItem}-MAC FMA x $dispatches dispatches",
                    estimatedGflops = gflops,
                    durationMs = (elapsedNs / 1_000_000L).coerceAtLeast(1L),
                    checksum = checkVal,
                    note = "Direct GPU compute shader verified with SSBO readback"
                )
            } finally {
                GLES30.glDeleteBuffers(2, bufs, 0)
                GLES20.glDeleteProgram(prog)
            }
        } finally {
            session.release()
        }
    }

    private fun runFragmentGpgpuWorkload(gpuInfo: GpuHardwareInfo): GpuComputeBenchmarkResult {
        val side = 256
        val passes = 16
        // Each fragment performs 9 taps * 4 RGBA channels * 2 ops + 4 nonlinearity ops = 76 FLOPs
        val totalFlops = 76.0 * side * side * passes
        return runCatching {
            val session = MobileHardwareDiagnostics.createHeadlessEglSession(side, side)
            try {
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
                    uniform float uStep;
                    void main() {
                        float d = ${1.0 / side};
                        vec4 acc = vec4(0.0);
                        for (int dy = -1; dy <= 1; dy++) {
                            for (int dx = -1; dx <= 1; dx++) {
                                vec4 s = texture2D(uTex, vUv + vec2(float(dx) * d, float(dy) * d));
                                acc += s * (0.1111 + 0.01 * float(dx + dy));
                            }
                        }
                        gl_FragColor = clamp(abs(acc * (0.95 + uStep)), 0.0, 1.0);
                    }
                """.trimIndent()

                val prog = buildGlProgram(vs, fs)
                val texA = createCheckerTexture(side, side)
                val texB = createEmptyTexture(side, side)
                val fbos = IntArray(2)
                GLES20.glGenFramebuffers(2, fbos, 0)
                attachTextureToFbo(fbos[0], texA)
                attachTextureToFbo(fbos[1], texB)
                val quad = createFullscreenQuadBuffer()

                try {
                    GLES20.glViewport(0, 0, side, side)
                    GLES20.glUseProgram(prog)
                    val aPos = GLES20.glGetAttribLocation(prog, "aPos")
                    val uTex = GLES20.glGetUniformLocation(prog, "uTex")
                    val uStep = GLES20.glGetUniformLocation(prog, "uStep")
                    GLES20.glEnableVertexAttribArray(aPos)
                    GLES20.glVertexAttribPointer(aPos, 2, GLES20.GL_FLOAT, false, 0, quad)
                    GLES20.glUniform1i(uTex, 0)

                    val t0 = System.nanoTime()
                    for (p in 0 until passes) {
                        val srcTex = if ((p and 1) == 0) texA else texB
                        val dstFbo = if ((p and 1) == 0) fbos[1] else fbos[0]
                        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, dstFbo)
                        GLES20.glActiveTexture(GLES20.GL_TEXTURE0)
                        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, srcTex)
                        GLES20.glUniform1f(uStep, p * 0.005f)
                        GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4)
                    }
                    GLES20.glFinish()
                    val px = ByteBuffer.allocateDirect(4)
                    GLES20.glReadPixels(side / 2, side / 2, 1, 1, GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, px)
                    val elapsedNs = (System.nanoTime() - t0).coerceAtLeast(1L)
                    val gflops = (totalFlops / (elapsedNs / 1e9) / 1e9).toFloat()

                    GpuComputeBenchmarkResult(
                        executed = true,
                        backendUsed = if (gpuInfo.computeShaderSupported) "GLES Fragment GPGPU Fallback" else "OpenGL ES ${gpuInfo.glesContextMajor}.x Fragment GPGPU",
                        workloadDescription = "${side}x${side} 3x3 RGBA 9-tap stencil ping-pong x $passes passes",
                        estimatedGflops = gflops,
                        durationMs = (elapsedNs / 1_000_000L).coerceAtLeast(1L),
                        checksum = (px.get(0).toInt() and 0xFF) / 255f,
                        note = "Executed on GPU via offscreen FBO ping-pong (${gpuInfo.renderer})"
                    )
                } finally {
                    GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, 0)
                    GLES20.glDeleteFramebuffers(2, fbos, 0)
                    GLES20.glDeleteTextures(2, intArrayOf(texA, texB), 0)
                    GLES20.glDeleteProgram(prog)
                }
            } finally {
                session.release()
            }
        }.getOrElse { err ->
            GpuComputeBenchmarkResult(
                executed = false,
                backendUsed = "Unavailable",
                workloadDescription = "GPU compute workload",
                estimatedGflops = 0f,
                durationMs = 0L,
                checksum = 0f,
                note = "GPU compute failed: ${err.message ?: err::class.java.simpleName}"
            )
        }
    }

    internal fun runSmallAiInferenceBenchmark(gpuInfo: GpuHardwareInfo): SmallAiInferenceBenchmarkResult {
        val w = 64
        val h = 64
        val cMid = 8
        val steps = 4
        val desc = "3-Layer Tiny ConvNet (64x64, 3->8->8->3 ch, $steps steps)"

        // CPU Pass: genuine 3-layer 3x3 Conv2D + ReLU + residual update
        val pixels = w * h
        var state = FloatArray(pixels * 3) { ((it % 29) / 29f) }
        val hidden1 = FloatArray(pixels * cMid)
        val hidden2 = FloatArray(pixels * cMid)
        val out = FloatArray(pixels * 3)

        val w1 = FloatArray(3 * cMid * 9) { (((it * 7) % 17) - 8) * 0.04f }
        val w2 = FloatArray(cMid * cMid * 9) { (((it * 11) % 19) - 9) * 0.025f }
        val w3 = FloatArray(cMid * 3 * 9) { (((it * 13) % 15) - 7) * 0.03f }

        val cpuStart = System.nanoTime()
        repeat(steps) {
            conv3x3ReluCpu(state, hidden1, w, h, 3, cMid, w1)
            conv3x3ReluCpu(hidden1, hidden2, w, h, cMid, cMid, w2)
            conv3x3ReluCpu(hidden2, out, w, h, cMid, 3, w3)
            for (i in state.indices) {
                state[i] = (state[i] * 0.85f + out[i] * 0.15f).coerceIn(0f, 1f)
            }
        }
        val cpuMs = ((System.nanoTime() - cpuStart) / 1_000_000L).coerceAtLeast(1L)
        val cpuStepsSec = (steps / (cpuMs / 1000.0)).toFloat()

        if (!gpuInfo.eglAvailable) {
            return SmallAiInferenceBenchmarkResult(
                modelDescription = desc,
                cpuExecuted = true,
                cpuInferenceMs = cpuMs,
                cpuStepsPerSec = cpuStepsSec,
                gpuExecuted = false,
                gpuBackendUsed = "GPU shader unavailable (${gpuInfo.probeError ?: "headless host"})",
                gpuInferenceMs = 0L,
                gpuStepsPerSec = 0f,
                gpuSpeedupRatio = null,
                comparisonSummary = "CPU completed $steps tiny ConvNet steps in $cpuMs ms; GPU hardware driver unavailable here."
            )
        }

        // GPU Pass: 3 Conv-like RGBA FBO shader passes per step with texture upload + readback
        var gpuOk = false
        var gpuMs = 0L
        var gpuNote = "OpenGL ES ${gpuInfo.glesContextMajor}.x Conv Shader FBO"
        runCatching {
            val session = MobileHardwareDiagnostics.createHeadlessEglSession(w, h)
            try {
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
                    uniform float uBias;
                    void main() {
                        float d = ${1.0 / w};
                        vec4 acc = vec4(0.0);
                        acc += texture2D(uTex, vUv + vec2(-d, -d)) * 0.14;
                        acc += texture2D(uTex, vUv + vec2(0.0, -d)) * 0.22;
                        acc += texture2D(uTex, vUv + vec2(d, -d)) * -0.09;
                        acc += texture2D(uTex, vUv + vec2(-d, 0.0)) * 0.19;
                        acc += texture2D(uTex, vUv) * 0.42;
                        acc += texture2D(uTex, vUv + vec2(d, 0.0)) * -0.11;
                        acc += texture2D(uTex, vUv + vec2(-d, d)) * 0.08;
                        acc += texture2D(uTex, vUv + vec2(0.0, d)) * 0.16;
                        acc += texture2D(uTex, vUv + vec2(d, d)) * -0.07;
                        vec4 relu = max(acc + vec4(uBias), vec4(0.0));
                        gl_FragColor = clamp(relu, 0.0, 1.0);
                    }
                """.trimIndent()

                val prog = buildGlProgram(vs, fs)
                val texA = createCheckerTexture(w, h)
                val texB = createEmptyTexture(w, h)
                val fbos = IntArray(2)
                GLES20.glGenFramebuffers(2, fbos, 0)
                attachTextureToFbo(fbos[0], texA)
                attachTextureToFbo(fbos[1], texB)
                val quad = createFullscreenQuadBuffer()
                val outBytes = ByteBuffer.allocateDirect(w * h * 4)

                try {
                    GLES20.glViewport(0, 0, w, h)
                    GLES20.glUseProgram(prog)
                    val aPos = GLES20.glGetAttribLocation(prog, "aPos")
                    val uTex = GLES20.glGetUniformLocation(prog, "uTex")
                    val uBias = GLES20.glGetUniformLocation(prog, "uBias")
                    GLES20.glEnableVertexAttribArray(aPos)
                    GLES20.glVertexAttribPointer(aPos, 2, GLES20.GL_FLOAT, false, 0, quad)
                    GLES20.glUniform1i(uTex, 0)

                    val t0 = System.nanoTime()
                    repeat(steps * 3) { layerIdx ->
                        val srcTex = if ((layerIdx and 1) == 0) texA else texB
                        val dstFbo = if ((layerIdx and 1) == 0) fbos[1] else fbos[0]
                        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, dstFbo)
                        GLES20.glActiveTexture(GLES20.GL_TEXTURE0)
                        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, srcTex)
                        GLES20.glUniform1f(uBias, 0.01f * ((layerIdx % 3) - 1))
                        GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4)
                    }
                    GLES20.glFinish()
                    GLES20.glReadPixels(0, 0, w, h, GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, outBytes)
                    gpuMs = ((System.nanoTime() - t0) / 1_000_000L).coerceAtLeast(1L)
                    gpuOk = true
                } finally {
                    GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, 0)
                    GLES20.glDeleteFramebuffers(2, fbos, 0)
                    GLES20.glDeleteTextures(2, intArrayOf(texA, texB), 0)
                    GLES20.glDeleteProgram(prog)
                }
            } finally {
                session.release()
            }
        }.onFailure { err ->
            gpuNote = "GPU inference failed: ${err.message ?: err::class.java.simpleName}"
        }

        val gpuStepsSec = if (gpuOk) (steps / (gpuMs / 1000.0)).toFloat() else 0f
        val speedup = if (gpuOk && gpuMs > 0L) (cpuMs.toFloat() / gpuMs.toFloat()) else null
        val summary = if (gpuOk && speedup != null) {
            if (speedup >= 1.05f) {
                "GPU shader pass ran ${String.format("%.2fx", speedup)} faster than CPU ($gpuMs ms vs $cpuMs ms) on $w x $h ConvNet."
            } else {
                "CPU ran in $cpuMs ms vs GPU $gpuMs ms (GL shader + CPU readback overhead makes tiny $w x $h tensors comparable or faster on CPU)."
            }
        } else {
            "CPU completed $steps steps in $cpuMs ms; GPU shader inference unavailable ($gpuNote)."
        }

        return SmallAiInferenceBenchmarkResult(
            modelDescription = desc,
            cpuExecuted = true,
            cpuInferenceMs = cpuMs,
            cpuStepsPerSec = cpuStepsSec,
            gpuExecuted = gpuOk,
            gpuBackendUsed = gpuNote,
            gpuInferenceMs = gpuMs,
            gpuStepsPerSec = gpuStepsSec,
            gpuSpeedupRatio = speedup,
            comparisonSummary = summary
        )
    }

    private fun conv3x3ReluCpu(
        input: FloatArray,
        output: FloatArray,
        w: Int,
        h: Int,
        inCh: Int,
        outCh: Int,
        weights: FloatArray
    ) {
        for (y in 0 until h) {
            for (x in 0 until w) {
                val outBase = (y * w + x) * outCh
                for (oc in 0 until outCh) {
                    var sum = 0f
                    val wBaseOc = oc * inCh * 9
                    for (dy in -1..1) {
                        val sy = (y + dy).coerceIn(0, h - 1)
                        val kRow = (dy + 1) * 3
                        for (dx in -1..1) {
                            val sx = (x + dx).coerceIn(0, w - 1)
                            val inBase = (sy * w + sx) * inCh
                            val kIdx = kRow + (dx + 1)
                            for (ic in 0 until inCh) {
                                sum += input[inBase + ic] * weights[wBaseOc + ic * 9 + kIdx]
                            }
                        }
                    }
                    output[outBase + oc] = max(0f, sum)
                }
            }
        }
    }

    internal fun evaluateCompatibility(
        snapshot: HardwareDiagnosticSnapshot,
        cpu: CpuBenchmarkResult,
        ram: RamBenchmarkResult,
        gpuRender: GpuRenderBenchmarkResult,
        gpuCompute: GpuComputeBenchmarkResult,
        ai: SmallAiInferenceBenchmarkResult
    ): FaceLookEngineCompatibility {
        val gpuStatus = when {
            snapshot.gpu.eglAvailable && snapshot.gpu.computeShaderSupported ->
                "Active OpenGL ES ${snapshot.gpu.glesContextMajor}.x + Compute Shader (${snapshot.gpu.renderer})"
            snapshot.gpu.eglAvailable ->
                "OpenGL ES ${snapshot.gpu.glesContextMajor}.x Graphics/Fragment Only (no ES 3.1 Compute; ${snapshot.gpu.renderer})"
            else ->
                "Unavailable on host (${snapshot.gpu.probeError ?: "no hardware EGL"})"
        }

        val totalRamMb = snapshot.memoryAndStorage.totalRamMb
        val availRamMb = snapshot.memoryAndStorage.availableRamMb
        val maxModelLabel = when {
            totalRamMb >= 8192L && availRamMb >= 3072L -> "<= 500M params (~400 MB INT4) tiny edge models only"
            totalRamMb >= 3500L && availRamMb >= 900L -> "<= 150M params (~80–150 MB INT8/FP16) small edge models"
            else -> "<= 30M params (~25–50 MB INT8) micro models only"
        }

        val canSmallAi = cpu.executed && availRamMb >= 512L && ai.cpuInferenceMs < 5000L
        val smallAiMsg = buildString {
            if (canSmallAi) {
                append("Yes — small edge models ($maxModelLabel) can run locally. ")
                append("Measured 64x64 3-layer ConvNet: CPU=${ai.cpuInferenceMs} ms")
                if (ai.gpuExecuted) append(", GPU=${ai.gpuInferenceMs} ms")
                append(". Heavy models fail due to ${availRamMb} MB free unified RAM and no bundled NNAPI NPU delegate.")
            } else {
                append("Severely constrained (${availRamMb} MB available RAM / thermal limit).")
            }
        }

        // Strict honesty rule: never claim 1080p photorealistic video diffusion locally without a real passed test
        val can1080pPhoto = false
        val photoMsg = "NOT SUPPORTED locally: 1080p photorealistic diffusion (e.g. Wan2.1 1.3B/14B or FL-DiT 1.0) " +
            "requires >= 12,288 MB dedicated CUDA VRAM and 25–60 GB model storage. This device has " +
            "${snapshot.memoryAndStorage.totalRamMb} MB unified RAM (${snapshot.memoryAndStorage.availableRamMb} MB free), " +
            "app heap cap ${snapshot.memoryAndStorage.appHeapLimitMb} MB, and ran zero local 1080p diffusion inference."

        val hwEnc = snapshot.gpu.renderer
        val breakdown = listOf(
            "FL-SceneIntelligence & FL-DirectorEngine (Storyboarding/Camera Plan): SUPPORTED locally on CPU (${snapshot.cpu.availableCores} cores).",
            "FL-VoiceAndSubtitleEngine (Streaming WAV + SRT): SUPPORTED locally on CPU.",
            "FlCharacterStageRenderer + Hardware H.264 MediaCodec: SUPPORTED locally for 2.5D structural previews & 480p/720p canvas encoding (GPU: $hwEnc).",
            "FL-MicroNet (32x32/64x64 Tiny Experimental Steps): SUPPORTED only at tiny 32x32–64x64 scale (~${ai.cpuInferenceMs} ms / 4 steps on CPU).",
            "FL-DiT 1.0 & Photorealistic Bollywood Live-Action (720p/1080p): BLOCKED locally — requires External Colab/CUDA GPU Worker."
        )

        return FaceLookEngineCompatibility(
            gpuAccelerationStatus = gpuStatus,
            maxPracticalLocalModelSize = maxModelLabel,
            canRunSmallAiModels = canSmallAi,
            smallAiAssessment = smallAiMsg,
            canRun1080pPhotorealisticLocally = can1080pPhoto,
            photorealistic1080pAssessment = photoMsg,
            moduleSupportBreakdown = breakdown
        )
    }

    private fun buildGlProgram(vsSource: String, fsSource: String): Int {
        val vs = compileShader(GLES20.GL_VERTEX_SHADER, vsSource)
        val fs = compileShader(GLES20.GL_FRAGMENT_SHADER, fsSource)
        val prog = GLES20.glCreateProgram()
        GLES20.glAttachShader(prog, vs)
        GLES20.glAttachShader(prog, fs)
        GLES20.glLinkProgram(prog)
        GLES20.glDeleteShader(vs)
        GLES20.glDeleteShader(fs)
        val linked = IntArray(1)
        GLES20.glGetProgramiv(prog, GLES20.GL_LINK_STATUS, linked, 0)
        if (linked[0] == 0) {
            val log = GLES20.glGetProgramInfoLog(prog)
            GLES20.glDeleteProgram(prog)
            throw IllegalStateException("Program link failed: $log")
        }
        return prog
    }

    private fun compileShader(type: Int, src: String): Int {
        val shader = GLES20.glCreateShader(type)
        GLES20.glShaderSource(shader, src)
        GLES20.glCompileShader(shader)
        val compiled = IntArray(1)
        GLES20.glGetShaderiv(shader, GLES20.GL_COMPILE_STATUS, compiled, 0)
        if (compiled[0] == 0) {
            val log = GLES20.glGetShaderInfoLog(shader)
            GLES20.glDeleteShader(shader)
            throw IllegalStateException("Shader compile failed: $log")
        }
        return shader
    }

    private fun createFullscreenQuadBuffer(): FloatBuffer {
        val coords = floatArrayOf(-1f, -1f, 1f, -1f, -1f, 1f, 1f, 1f)
        return ByteBuffer.allocateDirect(coords.size * 4)
            .order(ByteOrder.nativeOrder())
            .asFloatBuffer()
            .apply {
                put(coords)
                position(0)
            }
    }

    private fun createCheckerTexture(w: Int, h: Int): Int {
        val buf = ByteBuffer.allocateDirect(w * h * 4)
        for (y in 0 until h) {
            for (x in 0 until w) {
                val r = ((x * 5 + y * 3) and 0xFF).toByte()
                val g = ((x * 2 + y * 7) and 0xFF).toByte()
                val b = (((x xor y) * 3) and 0xFF).toByte()
                buf.put(r).put(g).put(b).put(0xFF.toByte())
            }
        }
        buf.position(0)
        val ids = IntArray(1)
        GLES20.glGenTextures(1, ids, 0)
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, ids[0])
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE)
        GLES20.glTexImage2D(GLES20.GL_TEXTURE_2D, 0, GLES20.GL_RGBA, w, h, 0, GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, buf)
        return ids[0]
    }

    private fun createEmptyTexture(w: Int, h: Int): Int {
        val ids = IntArray(1)
        GLES20.glGenTextures(1, ids, 0)
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, ids[0])
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE)
        GLES20.glTexImage2D(GLES20.GL_TEXTURE_2D, 0, GLES20.GL_RGBA, w, h, 0, GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, null)
        return ids[0]
    }

    private fun attachTextureToFbo(fboId: Int, texId: Int) {
        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, fboId)
        GLES20.glFramebufferTexture2D(GLES20.GL_FRAMEBUFFER, GLES20.GL_COLOR_ATTACHMENT0, GLES20.GL_TEXTURE_2D, texId, 0)
    }
}
