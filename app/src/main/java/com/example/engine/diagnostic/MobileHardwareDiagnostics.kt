package com.example.engine.diagnostic

import android.app.ActivityManager
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.content.pm.PackageManager
import android.opengl.EGL14
import android.opengl.EGLConfig
import android.opengl.EGLContext
import android.opengl.EGLDisplay
import android.opengl.EGLSurface
import android.opengl.GLES20
import android.opengl.GLES30
import android.opengl.GLES31
import android.os.BatteryManager
import android.os.Build
import android.os.PowerManager
import android.os.StatFs
import java.io.File
import java.nio.IntBuffer

/**
 * Gathers genuine Android hardware, GPU (EGL/OpenGL ES/Vulkan), CPU, RAM, storage,
 * NNAPI/NPU, thermal, and battery telemetry without inventing any specifications.
 */
data class ThermalSnapshot(
    val statusCode: Int,
    val statusLabel: String,
    val thermalHeadroom: Float?,
    val batteryTempCelsius: Float?,
    val sysfsZonesSummary: String,
    val isSafeToBenchmark: Boolean,
    val safetyReason: String?
)

data class BatterySnapshot(
    val levelPercent: Int,
    val statusLabel: String,
    val pluggedLabel: String,
    val voltageMv: Int,
    val temperatureCelsius: Float?,
    val currentNowMa: Float?,
    val currentAvgMa: Float?,
    val chargeCounterMah: Float?,
    val energyCounterNwh: Long?
)

data class GpuHardwareInfo(
    val eglAvailable: Boolean,
    val vendor: String,
    val renderer: String,
    val glVersionString: String,
    val glslVersionString: String,
    val glesContextMajor: Int,
    val glEsDeclaredVersion: String,
    val vulkanSupported: Boolean,
    val vulkanHardwareLevel: Int?,
    val vulkanApiVersion: String?,
    val vulkanComputeLevel: Int?,
    val computeShaderSupported: Boolean,
    val maxComputeWorkGroupInvocations: Int?,
    val maxComputeSharedMemoryBytes: Int?,
    val maxComputeWorkGroupCount: String?,
    val maxTextureSize: Int?,
    val maxRenderbufferSize: Int?,
    val supportsHalfFloatColorBuffer: Boolean,
    val supportsFloatTexture: Boolean,
    val memoryArchitectureNote: String,
    val probeError: String? = null
)

data class CpuHardwareInfo(
    val deviceManufacturer: String,
    val deviceModel: String,
    val androidVersion: String,
    val apiLevel: Int,
    val socOrHardware: String,
    val board: String,
    val supportedAbis: List<String>,
    val cpuModelName: String,
    val availableCores: Int,
    val maxClockSummaryMhz: String
)

data class MemoryAndStorageInfo(
    val totalRamMb: Long,
    val availableRamMb: Long,
    val lowMemoryThresholdMb: Long,
    val isLowMemory: Boolean,
    val appHeapLimitMb: Long,
    val internalStorageTotalMb: Long,
    val internalStorageAvailableMb: Long
)

data class NnapiHardwareInfo(
    val apiSupported: Boolean,
    val runtimeLibraryPresent: Boolean,
    val vendorHalNotes: String,
    val directAppAccelerationStatus: String
)

data class HardwareDiagnosticSnapshot(
    val capturedAtEpochMs: Long,
    val cpu: CpuHardwareInfo,
    val gpu: GpuHardwareInfo,
    val memoryAndStorage: MemoryAndStorageInfo,
    val nnapi: NnapiHardwareInfo,
    val thermal: ThermalSnapshot,
    val battery: BatterySnapshot
)

object MobileHardwareDiagnostics {
    const val THERMAL_ABORT_TEMP_C = 43.0f

    fun captureFullSnapshot(context: Context): HardwareDiagnosticSnapshot {
        val battery = probeBattery(context)
        val thermal = probeThermal(context, battery.temperatureCelsius)
        val cpu = probeCpu()
        val memAndStorage = probeMemoryAndStorage(context)
        val gpu = probeGpu(context, memAndStorage)
        val nnapi = probeNnapi()

        return HardwareDiagnosticSnapshot(
            capturedAtEpochMs = System.currentTimeMillis(),
            cpu = cpu,
            gpu = gpu,
            memoryAndStorage = memAndStorage,
            nnapi = nnapi,
            thermal = thermal,
            battery = battery
        )
    }

    fun probeThermal(context: Context, batteryTempCelsius: Float? = null): ThermalSnapshot {
        val tempC = batteryTempCelsius ?: probeBattery(context).temperatureCelsius
        var statusCode = -1
        var statusLabel = "Unavailable (API < 29)"
        var headroom: Float? = null

        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            val pm = context.getSystemService(Context.POWER_SERVICE) as? PowerManager
            if (pm != null) {
                runCatching {
                    statusCode = pm.currentThermalStatus
                    statusLabel = mapThermalStatus(statusCode)
                }.onFailure {
                    statusLabel = "Unavailable (${it::class.java.simpleName})"
                }
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                    runCatching {
                        val raw = pm.getThermalHeadroom(5)
                        if (!raw.isNaN() && raw >= 0f) {
                            headroom = raw
                        }
                    }
                }
            }
        }

        val sysfsSummary = readSysfsThermalZones()
        val severeStatus = statusCode >= 3 // THERMAL_STATUS_SEVERE (3), CRITICAL (4), EMERGENCY (5), SHUTDOWN (6)
        val highTemp = tempC != null && tempC >= THERMAL_ABORT_TEMP_C
        val exhaustedHeadroom = headroom != null && headroom >= 0.98f

        val safe = !severeStatus && !highTemp && !exhaustedHeadroom
        val reason = when {
            severeStatus -> "Stopped: Android thermal status is $statusLabel ($statusCode)."
            highTemp -> "Stopped: Battery/device temperature ${String.format("%.1f", tempC)}°C >= safety limit ${THERMAL_ABORT_TEMP_C}°C."
            exhaustedHeadroom -> "Stopped: Thermal headroom ${String.format("%.2f", headroom)} indicates imminent throttling."
            else -> null
        }

        return ThermalSnapshot(
            statusCode = statusCode,
            statusLabel = statusLabel,
            thermalHeadroom = headroom,
            batteryTempCelsius = tempC,
            sysfsZonesSummary = sysfsSummary,
            isSafeToBenchmark = safe,
            safetyReason = reason
        )
    }

    fun probeBattery(context: Context): BatterySnapshot {
        val intent = runCatching {
            context.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        }.getOrNull()

        val level = intent?.getIntExtra(BatteryManager.EXTRA_LEVEL, -1) ?: -1
        val scale = intent?.getIntExtra(BatteryManager.EXTRA_SCALE, 100)?.coerceAtLeast(1) ?: 100
        val pct = if (level >= 0) ((level * 100f) / scale).toInt().coerceIn(0, 100) else -1

        val statusInt = intent?.getIntExtra(BatteryManager.EXTRA_STATUS, -1) ?: -1
        val statusLabel = when (statusInt) {
            BatteryManager.BATTERY_STATUS_CHARGING -> "Charging"
            BatteryManager.BATTERY_STATUS_DISCHARGING -> "Discharging"
            BatteryManager.BATTERY_STATUS_FULL -> "Full"
            BatteryManager.BATTERY_STATUS_NOT_CHARGING -> "Not Charging"
            else -> "Unknown"
        }

        val pluggedInt = intent?.getIntExtra(BatteryManager.EXTRA_PLUGGED, -1) ?: -1
        val pluggedLabel = when (pluggedInt) {
            BatteryManager.BATTERY_PLUGGED_AC -> "AC"
            BatteryManager.BATTERY_PLUGGED_USB -> "USB"
            BatteryManager.BATTERY_PLUGGED_WIRELESS -> "Wireless"
            0 -> "Battery"
            else -> "Unknown"
        }

        val voltageMv = intent?.getIntExtra(BatteryManager.EXTRA_VOLTAGE, -1) ?: -1
        val tempTenths = intent?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, Int.MIN_VALUE) ?: Int.MIN_VALUE
        val tempC = if (tempTenths != Int.MIN_VALUE && tempTenths > -500 && tempTenths < 1500) {
            tempTenths / 10f
        } else {
            null
        }

        val bm = context.getSystemService(Context.BATTERY_SERVICE) as? BatteryManager
        val currentNowUa = bm?.let { runCatching { it.getIntProperty(BatteryManager.BATTERY_PROPERTY_CURRENT_NOW) }.getOrNull() }
        val currentAvgUa = bm?.let { runCatching { it.getIntProperty(BatteryManager.BATTERY_PROPERTY_CURRENT_AVERAGE) }.getOrNull() }
        val chargeCounterUah = bm?.let { runCatching { it.getIntProperty(BatteryManager.BATTERY_PROPERTY_CHARGE_COUNTER) }.getOrNull() }
        val energyCounterNwh = bm?.let { runCatching { it.getLongProperty(BatteryManager.BATTERY_PROPERTY_ENERGY_COUNTER) }.getOrNull() }

        return BatterySnapshot(
            levelPercent = pct,
            statusLabel = statusLabel,
            pluggedLabel = pluggedLabel,
            voltageMv = voltageMv,
            temperatureCelsius = tempC,
            currentNowMa = currentNowUa?.takeIf { it != Int.MIN_VALUE && it != 0 }?.let { it / 1000f },
            currentAvgMa = currentAvgUa?.takeIf { it != Int.MIN_VALUE && it != 0 }?.let { it / 1000f },
            chargeCounterMah = chargeCounterUah?.takeIf { it != Int.MIN_VALUE && it > 0 }?.let { it / 1000f },
            energyCounterNwh = energyCounterNwh?.takeIf { it != Long.MIN_VALUE && it > 0L }
        )
    }

    fun probeCpu(): CpuHardwareInfo {
        val cores = Runtime.getRuntime().availableProcessors().coerceAtLeast(1)
        val cpuInfoMap = parseProcCpuInfo()
        val cpuName = cpuInfoMap["Hardware"]
            ?: cpuInfoMap["model name"]
            ?: cpuInfoMap["Processor"]
            ?: "${Build.HARDWARE} (${cpuInfoMap["CPU architecture"] ?: Build.SUPPORTED_ABIS.firstOrNull().orEmpty()})"

        val socModel = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            runCatching { Build.SOC_MODEL }.getOrNull()?.takeIf { it.isNotBlank() && it != Build.UNKNOWN }
        } else {
            null
        } ?: Build.HARDWARE

        val clockMhz = readCpuMaxClocksMhz(cores)

        return CpuHardwareInfo(
            deviceManufacturer = Build.MANUFACTURER,
            deviceModel = Build.MODEL,
            androidVersion = Build.VERSION.RELEASE,
            apiLevel = Build.VERSION.SDK_INT,
            socOrHardware = socModel,
            board = Build.BOARD,
            supportedAbis = Build.SUPPORTED_ABIS.toList(),
            cpuModelName = cpuName,
            availableCores = cores,
            maxClockSummaryMhz = clockMhz
        )
    }

    fun probeMemoryAndStorage(context: Context): MemoryAndStorageInfo {
        val am = context.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager
        val mi = ActivityManager.MemoryInfo()
        am?.getMemoryInfo(mi)

        val stat = StatFs(context.filesDir.absolutePath)
        val totalDiskMb = stat.totalBytes / (1024L * 1024L)
        val availDiskMb = stat.availableBytes / (1024L * 1024L)

        return MemoryAndStorageInfo(
            totalRamMb = mi.totalMem / (1024L * 1024L),
            availableRamMb = mi.availMem / (1024L * 1024L),
            lowMemoryThresholdMb = mi.threshold / (1024L * 1024L),
            isLowMemory = mi.lowMemory,
            appHeapLimitMb = Runtime.getRuntime().maxMemory() / (1024L * 1024L),
            internalStorageTotalMb = totalDiskMb,
            internalStorageAvailableMb = availDiskMb
        )
    }

    fun probeNnapi(): NnapiHardwareInfo {
        val apiSupported = Build.VERSION.SDK_INT >= Build.VERSION_CODES.O_MR1
        val lib64 = File("/system/lib64/libneuralnetworks.so").exists()
        val lib32 = File("/system/lib/libneuralnetworks.so").exists()
        val runtimePresent = lib64 || lib32

        val vendorNotes = buildString {
            if (!apiSupported) {
                append("Android API ${Build.VERSION.SDK_INT} < 27 (NNAPI unsupported).")
            } else {
                append("Android NNAPI API >= 27 supported; ")
                append(if (runtimePresent) "libneuralnetworks.so present" else "libneuralnetworks.so not readable/absent")
                val vendorDir = File("/vendor/bin/hw")
                val nnDrivers = runCatching {
                    vendorDir.listFiles()?.map { it.name }?.filter {
                        it.contains("neuralnetworks", ignoreCase = true) ||
                            it.contains("apu", ignoreCase = true) ||
                            it.contains("npu", ignoreCase = true)
                    }.orEmpty()
                }.getOrDefault(emptyList())
                if (nnDrivers.isNotEmpty()) {
                    append("; vendor HALs: ${nnDrivers.joinToString(", ")}")
                } else {
                    append("; vendor NPU HALs not enumerable from unprivileged app sandbox")
                }
            }
        }

        val appAccelStatus = if (apiSupported && runtimePresent) {
            "OS NNAPI runtime available, but no NDK/TFLite NNAPI delegate is bundled in this APK (local tests measure CPU + OpenGL ES GPU shaders)"
        } else {
            "No direct NNAPI NPU delegate active in app sandbox"
        }

        return NnapiHardwareInfo(
            apiSupported = apiSupported,
            runtimeLibraryPresent = runtimePresent,
            vendorHalNotes = vendorNotes,
            directAppAccelerationStatus = appAccelStatus
        )
    }

    fun probeGpu(context: Context, memInfo: MemoryAndStorageInfo): GpuHardwareInfo {
        val pm = context.packageManager
        val am = context.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager
        val glEsHex = am?.deviceConfigurationInfo?.glEsVersion ?: "Unknown"

        val features = runCatching { pm.systemAvailableFeatures.toList() }.getOrDefault(emptyList())
        val vulkanSupported = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.N) {
            pm.hasSystemFeature(PackageManager.FEATURE_VULKAN_HARDWARE_LEVEL)
        } else {
            false
        }
        val vulkanLevel = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.N) {
            features.firstOrNull { it.name == PackageManager.FEATURE_VULKAN_HARDWARE_LEVEL }?.version
        } else null
        val vulkanRawVersion = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.N) {
            features.firstOrNull { it.name == PackageManager.FEATURE_VULKAN_HARDWARE_VERSION }?.version
        } else null
        val vulkanApiStr = vulkanRawVersion?.let { v ->
            val major = (v ushr 22) and 0x3FF
            val minor = (v ushr 12) and 0x3FF
            val patch = v and 0xFFF
            "$major.$minor.$patch"
        }
        val vulkanCompute = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            features.firstOrNull { it.name == PackageManager.FEATURE_VULKAN_HARDWARE_COMPUTE }?.version
        } else null

        var vendor = "Unavailable"
        var renderer = "Unavailable"
        var glVer = "Unavailable"
        var glslVer = "Unavailable"
        var ctxMajor = 0
        var maxTex: Int? = null
        var maxRb: Int? = null
        var maxCompInv: Int? = null
        var maxCompSmem: Int? = null
        var maxCompCount: String? = null
        var halfFloatBuf = false
        var floatTex = false
        var probeErr: String? = null
        var eglOk = false

        val eglSession = runCatching { createHeadlessEglSession(64, 64) }
        eglSession.onSuccess { session ->
            try {
                eglOk = true
                ctxMajor = session.actualClientVersion
                vendor = GLES20.glGetString(GLES20.GL_VENDOR)?.takeIf { it.isNotBlank() } ?: "Unknown"
                renderer = GLES20.glGetString(GLES20.GL_RENDERER)?.takeIf { it.isNotBlank() } ?: "Unknown"
                glVer = GLES20.glGetString(GLES20.GL_VERSION)?.takeIf { it.isNotBlank() } ?: "Unknown"
                glslVer = GLES20.glGetString(GLES20.GL_SHADING_LANGUAGE_VERSION)?.takeIf { it.isNotBlank() } ?: "Unknown"

                val intBuf = IntBuffer.allocate(1)
                GLES20.glGetIntegerv(GLES20.GL_MAX_TEXTURE_SIZE, intBuf)
                maxTex = intBuf.get(0).takeIf { it > 0 }
                intBuf.rewind()
                GLES20.glGetIntegerv(GLES20.GL_MAX_RENDERBUFFER_SIZE, intBuf)
                maxRb = intBuf.get(0).takeIf { it > 0 }

                val exts = GLES20.glGetString(GLES20.GL_EXTENSIONS).orEmpty()
                halfFloatBuf = exts.contains("EXT_color_buffer_half_float", ignoreCase = true) ||
                    exts.contains("EXT_color_buffer_float", ignoreCase = true)
                floatTex = exts.contains("OES_texture_float", ignoreCase = true) ||
                    exts.contains("OES_texture_half_float", ignoreCase = true) ||
                    parseGlMajorMinor(glVer).first >= 3

                val parsedVer = parseGlMajorMinor(glVer)
                if (parsedVer.first > 3 || (parsedVer.first == 3 && parsedVer.second >= 1)) {
                    intBuf.rewind()
                    GLES31.glGetIntegerv(GLES31.GL_MAX_COMPUTE_WORK_GROUP_INVOCATIONS, intBuf)
                    maxCompInv = intBuf.get(0).takeIf { it > 0 }
                    intBuf.rewind()
                    GLES31.glGetIntegerv(GLES31.GL_MAX_COMPUTE_SHARED_MEMORY_SIZE, intBuf)
                    maxCompSmem = intBuf.get(0).takeIf { it > 0 }

                    val counts = IntArray(3)
                    for (axis in 0..2) {
                        val b = IntBuffer.allocate(1)
                        GLES31.glGetIntegeri_v(GLES31.GL_MAX_COMPUTE_WORK_GROUP_COUNT, axis, b)
                        counts[axis] = b.get(0)
                    }
                    if (counts.all { it > 0 }) {
                        maxCompCount = "${counts[0]} x ${counts[1]} x ${counts[2]}"
                    }
                }
            } finally {
                session.release()
            }
        }.onFailure { err ->
            probeErr = err.message ?: err::class.java.simpleName
        }

        val compSupported = eglOk && ((maxCompInv ?: 0) > 0)
        val memArchNote = buildString {
            append("Unified Memory Architecture (mobile GPU shares OS RAM; no discrete dedicated VRAM). ")
            append("OS RAM free: ${memInfo.availableRamMb}/${memInfo.totalRamMb} MB; ")
            append("JVM app heap limit: ${memInfo.appHeapLimitMb} MB")
            if (maxTex != null) append("; GL_MAX_TEXTURE_SIZE=${maxTex}px")
            if (maxRb != null) append("; GL_MAX_RENDERBUFFER=${maxRb}px")
        }

        return GpuHardwareInfo(
            eglAvailable = eglOk,
            vendor = vendor,
            renderer = renderer,
            glVersionString = glVer,
            glslVersionString = glslVer,
            glesContextMajor = ctxMajor,
            glEsDeclaredVersion = glEsHex,
            vulkanSupported = vulkanSupported,
            vulkanHardwareLevel = vulkanLevel,
            vulkanApiVersion = vulkanApiStr,
            vulkanComputeLevel = vulkanCompute,
            computeShaderSupported = compSupported,
            maxComputeWorkGroupInvocations = maxCompInv,
            maxComputeSharedMemoryBytes = maxCompSmem,
            maxComputeWorkGroupCount = maxCompCount,
            maxTextureSize = maxTex,
            maxRenderbufferSize = maxRb,
            supportsHalfFloatColorBuffer = halfFloatBuf,
            supportsFloatTexture = floatTex,
            memoryArchitectureNote = memArchNote,
            probeError = probeErr
        )
    }

    internal data class HeadlessEglSession(
        val display: EGLDisplay,
        val context: EGLContext,
        val surface: EGLSurface,
        val actualClientVersion: Int
    ) {
        fun release() {
            runCatching {
                EGL14.eglMakeCurrent(display, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_CONTEXT)
                EGL14.eglDestroySurface(display, surface)
                EGL14.eglDestroyContext(display, context)
                EGL14.eglTerminate(display)
            }
        }
    }

    internal fun createHeadlessEglSession(width: Int, height: Int): HeadlessEglSession {
        val display = EGL14.eglGetDisplay(EGL14.EGL_DEFAULT_DISPLAY)
        if (display == EGL14.EGL_NO_DISPLAY) {
            throw IllegalStateException("EGL_NO_DISPLAY (headless/test host has no hardware EGL driver)")
        }
        val versions = IntArray(2)
        if (!EGL14.eglInitialize(display, versions, 0, versions, 1)) {
            throw IllegalStateException("eglInitialize failed (err=0x${Integer.toHexString(EGL14.eglGetError())})")
        }

        var chosenConfig: EGLConfig? = null
        var clientVer = 3
        val numConfigs = IntArray(1)

        // Try OpenGL ES 3.x first, then fallback cleanly to OpenGL ES 2.0
        for (tryVer in intArrayOf(3, 2)) {
            val renderableFlag = if (tryVer == 3) 0x0040 /* EGL_OPENGL_ES3_BIT_KHR */ else EGL14.EGL_OPENGL_ES2_BIT
            val cfgAttribs = intArrayOf(
                EGL14.EGL_RENDERABLE_TYPE, renderableFlag,
                EGL14.EGL_SURFACE_TYPE, EGL14.EGL_PBUFFER_BIT,
                EGL14.EGL_RED_SIZE, 8,
                EGL14.EGL_GREEN_SIZE, 8,
                EGL14.EGL_BLUE_SIZE, 8,
                EGL14.EGL_ALPHA_SIZE, 8,
                EGL14.EGL_NONE
            )
            val configs = arrayOfNulls<EGLConfig>(1)
            if (EGL14.eglChooseConfig(display, cfgAttribs, 0, configs, 0, 1, numConfigs, 0) &&
                numConfigs[0] > 0 && configs[0] != null
            ) {
                chosenConfig = configs[0]
                clientVer = tryVer
                break
            }
        }
        val config = chosenConfig ?: run {
            EGL14.eglTerminate(display)
            throw IllegalStateException("No Pbuffer EGLConfig available")
        }

        val ctxAttribs = intArrayOf(EGL14.EGL_CONTEXT_CLIENT_VERSION, clientVer, EGL14.EGL_NONE)
        var ctx = EGL14.eglCreateContext(display, config, EGL14.EGL_NO_CONTEXT, ctxAttribs, 0)
        if (ctx == EGL14.EGL_NO_CONTEXT && clientVer == 3) {
            clientVer = 2
            ctx = EGL14.eglCreateContext(
                display,
                config,
                EGL14.EGL_NO_CONTEXT,
                intArrayOf(EGL14.EGL_CONTEXT_CLIENT_VERSION, 2, EGL14.EGL_NONE),
                0
            )
        }
        if (ctx == EGL14.EGL_NO_CONTEXT) {
            EGL14.eglTerminate(display)
            throw IllegalStateException("eglCreateContext failed (err=0x${Integer.toHexString(EGL14.eglGetError())})")
        }

        val surfAttribs = intArrayOf(
            EGL14.EGL_WIDTH, width.coerceAtLeast(16),
            EGL14.EGL_HEIGHT, height.coerceAtLeast(16),
            EGL14.EGL_NONE
        )
        val surface = EGL14.eglCreatePbufferSurface(display, config, surfAttribs, 0)
        if (surface == EGL14.EGL_NO_SURFACE) {
            EGL14.eglDestroyContext(display, ctx)
            EGL14.eglTerminate(display)
            throw IllegalStateException("eglCreatePbufferSurface failed")
        }
        if (!EGL14.eglMakeCurrent(display, surface, surface, ctx)) {
            EGL14.eglDestroySurface(display, surface)
            EGL14.eglDestroyContext(display, ctx)
            EGL14.eglTerminate(display)
            throw IllegalStateException("eglMakeCurrent failed")
        }

        return HeadlessEglSession(display, ctx, surface, clientVer)
    }

    internal fun parseGlMajorMinor(glVersion: String): Pair<Int, Int> {
        val m = Regex("""(\d+)\.(\d+)""").find(glVersion) ?: return 2 to 0
        return (m.groupValues[1].toIntOrNull() ?: 2) to (m.groupValues[2].toIntOrNull() ?: 0)
    }

    private fun mapThermalStatus(code: Int): String = when (code) {
        0 -> "NONE (Cool)"
        1 -> "LIGHT"
        2 -> "MODERATE"
        3 -> "SEVERE (Throttling)"
        4 -> "CRITICAL"
        5 -> "EMERGENCY"
        6 -> "SHUTDOWN"
        else -> "UNKNOWN ($code)"
    }

    private fun parseProcCpuInfo(): Map<String, String> {
        val result = LinkedHashMap<String, String>()
        runCatching {
            File("/proc/cpuinfo").takeIf { it.exists() && it.canRead() }?.useLines { lines ->
                lines.take(80).forEach { line ->
                    val idx = line.indexOf(':')
                    if (idx > 0) {
                        val k = line.substring(0, idx).trim()
                        val v = line.substring(idx + 1).trim()
                        if (k.isNotEmpty() && v.isNotEmpty() && !result.containsKey(k)) {
                            result[k] = v
                        }
                    }
                }
            }
        }
        return result
    }

    private fun readCpuMaxClocksMhz(cores: Int): String {
        val clocks = ArrayList<Int>()
        for (i in 0 until cores.coerceAtMost(16)) {
            val f = File("/sys/devices/system/cpu/cpu$i/cpufreq/cpuinfo_max_freq")
            val mhz = runCatching {
                if (f.exists() && f.canRead()) f.readText().trim().toLongOrNull()?.div(1000L)?.toInt() else null
            }.getOrNull()
            if (mhz != null && mhz > 0) clocks.add(mhz)
        }
        if (clocks.isEmpty()) return "Restricted by Android sysfs permissions"
        val distinct = clocks.distinct().sorted()
        return if (distinct.size == 1) {
            "${distinct.first()} MHz (${clocks.size} cores)"
        } else {
            "Clusters: ${distinct.joinToString(" / ")} MHz"
        }
    }

    private fun readSysfsThermalZones(): String {
        val zones = ArrayList<String>()
        for (i in 0..12) {
            val dir = File("/sys/class/thermal/thermal_zone$i")
            if (!dir.exists()) break
            val temp = runCatching {
                val tf = File(dir, "temp")
                if (tf.canRead()) tf.readText().trim().toFloatOrNull() else null
            }.getOrNull() ?: continue
            val normC = if (temp > 1000f) temp / 1000f else temp
            if (normC in -20f..130f) {
                val label = runCatching { File(dir, "type").takeIf { it.canRead() }?.readText()?.trim() }.getOrNull() ?: "zone$i"
                zones.add("$label=${String.format("%.1f", normC)}°C")
            }
            if (zones.size >= 3) break
        }
        return if (zones.isEmpty()) "Sysfs thermal restricted (using Battery/PowerManager sensors)" else zones.joinToString(", ")
    }
}
