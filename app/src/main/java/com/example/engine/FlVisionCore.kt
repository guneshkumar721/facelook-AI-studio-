package com.example.engine

import android.app.ActivityManager
import android.content.Context
import android.content.pm.PackageManager
import android.media.MediaCodecInfo
import android.media.MediaCodecList
import android.os.Build
import android.os.StatFs
import com.example.data.model.HardwareCapabilities
import java.io.File

/**
 * FL-Vision Core: Honest Android Hardware, Codec, RAM, and Disk Capability Probe.
 */
class FlVisionCore(private val context: Context) {

    fun getStorageRoot(): File {
        val dir = File(context.filesDir, "facelook_vision")
        if (!dir.exists()) dir.mkdirs()
        return dir
    }

    fun getProjectDir(projectId: String): File {
        val safeId = projectId.replace(Regex("[^a-zA-Z0-9_-]"), "_")
        val dir = File(getStorageRoot(), "projects/$safeId")
        if (!dir.exists()) dir.mkdirs()
        return dir
    }

    fun probeHardware(): HardwareCapabilities {
        val cores = Runtime.getRuntime().availableProcessors().coerceAtLeast(1)
        val activityManager = context.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager
        val memInfo = ActivityManager.MemoryInfo()
        activityManager?.getMemoryInfo(memInfo)
        val totalRamMb = memInfo.totalMem / (1024L * 1024L)
        val availRamMb = memInfo.availMem / (1024L * 1024L)

        val statFs = StatFs(getStorageRoot().absolutePath)
        val freeDiskMb = (statFs.availableBytes) / (1024L * 1024L)

        val vulkanSupported = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.N) {
            context.packageManager.hasSystemFeature(PackageManager.FEATURE_VULKAN_HARDWARE_LEVEL)
        } else {
            false
        }

        val hwEncoder = findAvcEncoderName()
        // Honest hardware rule: large neural video diffusion (>2B params) cannot run natively on mobile RAM
        val heavyCapable = totalRamMb >= 12288L && vulkanSupported

        val summary = buildString {
            append("${cores} CPU cores • ${availRamMb}/${totalRamMb} MB RAM • ${freeDiskMb} MB free disk. ")
            if (hwEncoder != null) {
                append("H.264 encoder: $hwEncoder. ")
            } else {
                append("No hardware AVC encoder detected. ")
            }
            if (!heavyCapable) {
                append("On-device mode runs FL-Tiny Structural Synth; connect a Self-Hosted GPU Worker for FL-DiT neural diffusion.")
            } else {
                append("High-memory Vulkan device detected.")
            }
        }

        return HardwareCapabilities(
            cpuCores = cores,
            totalRamMb = totalRamMb,
            availableRamMb = availRamMb,
            freeDiskMb = freeDiskMb,
            vulkanSupported = vulkanSupported,
            hardwareAvcEncoderName = hwEncoder,
            localHeavyModelCapable = heavyCapable,
            summary = summary
        )
    }

    fun calculateUsedStorageBytes(): Long {
        return folderSize(getStorageRoot())
    }

    fun cleanupTempFiles(): Long {
        var reclaimed = 0L
        val projectsDir = File(getStorageRoot(), "projects")
        if (!projectsDir.exists()) return 0L
        projectsDir.walkTopDown().forEach { file ->
            if (file.isFile && (file.name.endsWith(".tmp") || file.name.endsWith(".part"))) {
                reclaimed += file.length()
                file.delete()
            }
        }
        return reclaimed
    }

    private fun folderSize(dir: File): Long {
        if (!dir.exists()) return 0L
        if (dir.isFile) return dir.length()
        var total = 0L
        dir.listFiles()?.forEach { child ->
            total += folderSize(child)
        }
        return total
    }

    private fun findAvcEncoderName(): String? {
        return try {
            val list = MediaCodecList(MediaCodecList.REGULAR_CODECS)
            val hardware = list.codecInfos.firstOrNull { info ->
                info.isEncoder &&
                    info.supportedTypes.any { it.equals("video/avc", ignoreCase = true) } &&
                    !isSoftwareCodec(info)
            }
            val anyAvc = hardware ?: list.codecInfos.firstOrNull { info ->
                info.isEncoder && info.supportedTypes.any { it.equals("video/avc", ignoreCase = true) }
            }
            anyAvc?.name
        } catch (_: Throwable) {
            null
        }
    }

    private fun isSoftwareCodec(info: MediaCodecInfo): Boolean {
        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            info.isSoftwareOnly
        } else {
            info.name.startsWith("OMX.google.", ignoreCase = true) ||
                info.name.startsWith("c2.android.", ignoreCase = true)
        }
    }
}
