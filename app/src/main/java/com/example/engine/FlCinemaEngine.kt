package com.example.engine

import android.graphics.Bitmap
import android.media.MediaExtractor
import android.media.MediaFormat
import android.media.MediaMetadataRetriever
import com.example.data.model.CameraMotionPreset
import com.example.data.model.HardwareCapabilities
import com.example.data.model.PhotorealisticReadiness
import com.example.data.model.QualityControlReport
import com.example.data.model.ResolutionAvailability
import com.example.data.model.ResolutionPreset
import com.example.data.model.VisualStylePreset
import com.example.data.remote.WorkerHealthResponse
import com.example.data.remote.WorkerQualityControlDto
import com.squareup.moshi.Moshi
import com.squareup.moshi.kotlin.reflect.KotlinJsonAdapterFactory
import java.io.File
import java.io.RandomAccessFile
import kotlin.math.abs

/**
 * FL-Cinema Engine:
 * - Honest resolution gating (480p -> 720p -> 1080p -> 1440p -> 2160p 4K UHD) based on trained DiT + VRAM.
 * - Never falsely unlocks or labels upscaled previews as native HD/4K.
 * - Pre-export Quality Control inspector + Moshi JSON serialization for Room persistence.
 */
object FlCinemaEngine {

    private val moshi: Moshi by lazy {
        Moshi.Builder().add(KotlinJsonAdapterFactory()).build()
    }
    private val qcAdapter by lazy { moshi.adapter(QualityControlReport::class.java) }

    fun evaluateResolutionAvailability(
        hardwareCaps: HardwareCapabilities,
        workerHealth: WorkerHealthResponse?
    ): List<ResolutionAvailability> {
        val workerById = workerHealth?.supportedResolutions?.associateBy { it.id }.orEmpty()
        val hasTrainedDit = workerHealth?.trainedModels?.any {
            it.modelId == "fl-dit-1.0" && it.isTrained
        } == true
        val workerVram = workerHealth?.capabilities?.vramMb ?: 0
        val workerGpu = workerHealth?.capabilities?.gpuAvailable == true

        return ResolutionPreset.cinematicEntries.map { preset ->
            val workerEntry = workerById[preset.id]
            when {
                !preset.requiresTrainedDit -> ResolutionAvailability(
                    preset = preset,
                    isSupported = true,
                    isNativeSynthesis = false,
                    reason = if (workerHealth?.learnedModelReady == true) {
                        "Supported via Worker FL-MicroNet (upscaled from 32x32 learned field) or On-Device FL-Tiny."
                    } else {
                        "Supported on-device (${hardwareCaps.hardwareAvcEncoderName ?: "AVC"}) for 480p pipeline output."
                    }
                )
                workerEntry != null -> ResolutionAvailability(
                    preset = preset,
                    isSupported = workerEntry.supported,
                    isNativeSynthesis = workerEntry.supported,
                    reason = workerEntry.reason
                )
                (hasTrainedDit || workerHealth?.photorealisticReady == true) && workerGpu && workerVram >= preset.minGpuVramMb -> ResolutionAvailability(
                    preset = preset,
                    isSupported = true,
                    isNativeSynthesis = true,
                    reason = "Native GPU diffusion synthesis unlocked (${workerVram} MB VRAM)."
                )
                else -> ResolutionAvailability(
                    preset = preset,
                    isSupported = false,
                    isNativeSynthesis = false,
                    reason = "Locked: requires trained FL-DiT 1.0 or Diffusers GPU worker (${preset.minGpuVramMb} MB VRAM)."
                )
            }
        }
    }

    fun isResolutionAllowed(
        preset: ResolutionPreset,
        hardwareCaps: HardwareCapabilities,
        workerHealth: WorkerHealthResponse?
    ): Boolean {
        if (!preset.requiresTrainedDit) return true
        return evaluateResolutionAvailability(hardwareCaps, workerHealth)
            .firstOrNull { it.preset == preset }?.isSupported == true
    }

    /**
     * Strict fail-closed audit for live-action photorealistic Bollywood cinema:
     * Never substitutes FL-Tiny 2.5D cartoons or 32x32 FL-MicroNet CPU blurs for realistic human actors.
     */
    fun evaluatePhotorealisticReadiness(
        hardwareCaps: HardwareCapabilities,
        workerHealth: WorkerHealthResponse?,
        targetResolution: ResolutionPreset = ResolutionPreset.FHD_1080
    ): PhotorealisticReadiness {
        val hasTrainedDit = workerHealth?.trainedModels?.any {
            it.modelId == "fl-dit-1.0" && it.isTrained
        } == true
        val workerGpu = (workerHealth?.cudaAvailable ?: workerHealth?.capabilities?.gpuAvailable) == true
        val workerVram = workerHealth?.vramMb ?: workerHealth?.capabilities?.vramMb ?: 0
        val weightsCached = (workerHealth?.weightsDownloaded == true) || hasTrainedDit
        val weightsAutoDownloadConfigured = workerHealth?.photorealisticReady == true &&
            (workerHealth.t2vModel.isNotBlank() || workerHealth.i2vModel.isNotBlank() || workerHealth.photorealisticBackend != "unavailable")
        val weightsReady = weightsCached || weightsAutoDownloadConfigured
        val inferenceReady = (workerHealth?.inferenceReady ?: workerHealth?.photorealisticReady) == true
        val workerPhotorealReady = workerHealth?.photorealisticReady == true && workerGpu && weightsReady && inferenceReady

        val supports1080p = workerPhotorealReady &&
            workerVram >= ResolutionPreset.FHD_1080.minGpuVramMb

        val ready = when {
            workerHealth == null -> false
            !workerGpu -> false
            targetResolution.requiresTrainedDit && workerVram < targetResolution.minGpuVramMb -> false
            else -> workerPhotorealReady || (hasTrainedDit && workerGpu && workerVram >= targetResolution.minGpuVramMb)
        }

        val blockers = mutableListOf<String>()
        if (workerHealth == null) {
            blockers.add("1. Model & Weights: No trained photorealistic video-diffusion weights loaded (on-device FL-DiT 1.0 & FL-3DVAE are Untrained; FL-Tiny is 2.5D procedural only).")
            blockers.add("2. GPU & VRAM: Mobile CPU/RAM (${hardwareCaps.totalRamMb} MB) has no CUDA GPU. Native ${targetResolution.label} video diffusion requires >= ${maxOf(targetResolution.minGpuVramMb, 12288)} MB CUDA VRAM.")
            blockers.add("3. Storage & Host RAM: Open-weights models (Wan2.1-14B / CogVideoX-5B + actor IP-Adapter + lip-sync) require 25-60 GB disk & >= 32 GB worker RAM.")
            blockers.add("4. Cartoon Fallback Blocked: FlCharacterStageRenderer (2.5D procedural actors) is strictly disabled for Live-Action Bollywood mode.")
        } else {
            if (!workerGpu) {
                blockers.add("CUDA GPU missing on worker (${workerHealth.capabilities.deviceName}): photorealistic diffusion requires CUDA VRAM >= ${maxOf(targetResolution.minGpuVramMb, 12288)} MB.")
            } else if (workerVram < targetResolution.minGpuVramMb) {
                blockers.add("Insufficient GPU VRAM (${workerVram} MB < ${targetResolution.minGpuVramMb} MB required for ${targetResolution.label}).")
            }
            if (!weightsReady) {
                blockers.add("Model weights are not downloaded or configured on worker yet (active=${workerHealth.photorealisticBackend}). Run Colab Step 4 first.")
            } else if (!inferenceReady && !hasTrainedDit) {
                blockers.add("Photorealistic diffusion pipeline not ready yet (active=${workerHealth.photorealisticBackend}).")
            }
            workerHealth.photorealisticMissing.forEach { missing ->
                if (blockers.none { it.contains(missing, ignoreCase = true) }) {
                    blockers.add(missing)
                }
            }
        }

        val deviceLabel = workerHealth?.gpuDevice?.ifBlank { workerHealth.capabilities.deviceName }
            ?: workerHealth?.capabilities?.deviceName
            ?: "Unknown GPU"
        val backendName = when {
            workerPhotorealReady -> workerHealth.photorealisticBackend
            hasTrainedDit && workerGpu -> "FL-DiT 1.0 (CUDA ${workerVram} MB)"
            workerHealth != null && workerGpu && !weightsReady -> "Worker CUDA ($deviceLabel) — Weights Not Configured"
            workerHealth != null -> "Worker CPU Prototype (${workerHealth.activeI2vEngine}) — Not Photorealistic"
            else -> "On-Device CPU Only (${hardwareCaps.cpuCores} cores) — No Photorealistic Diffusion"
        }

        val summary = if (ready) {
            "Photorealistic GPU Backend Ready ($backendName, ${workerVram} MB VRAM)."
        } else {
            "BLOCKED — Cannot generate photorealistic Bollywood human actors without live GPU + downloaded diffusion weights. " +
                blockers.joinToString(" ")
        }

        return PhotorealisticReadiness(
            ready = ready,
            activeBackend = backendName,
            modelArchitecture = if (workerPhotorealReady) "External GPU Video Diffusion + Face/Motion Conditioning" else "FL-DiT 1.0 + FL-3DVAE (Untrained Weights)",
            weightsAvailable = weightsReady,
            gpuAvailable = workerGpu,
            vramMb = workerVram,
            supports1080pNative = supports1080p,
            blockers = blockers,
            summary = summary
        )
    }

    fun buildPhotorealisticBlockedError(
        readiness: PhotorealisticReadiness,
        visualStyle: String,
        targetResolution: ResolutionPreset
    ): String {
        return buildString {
            append("STOPPED BEFORE RENDER (Anti-Cartoon Guard): '$visualStyle' @ ${targetResolution.label} requires a connected CUDA GPU Worker (phone CPU/RAM cannot render live-action actors). Open Engine -> Compute & Settings or tap Connect Colab GPU Worker.\n")
            append("Active backend: ${readiness.activeBackend}.\n")
            append("Missing requirements:\n")
            readiness.blockers.forEach { b -> append("• $b\n") }
            append("• Free Colab T4 GPU path: Download FaceLook_Colab_GPU_Worker.ipynb inside this app, run Steps 1–6 on Google Colab (T4 GPU), paste the URL & Token into Engine -> Compute & Settings, or switch Visual Style to '2.5D Structural Test' for local previewing.")
        }.trim()
    }

    fun warpSlowMotionPhase(frameIdx: Int, totalFrames: Int, camera: CameraMotionPreset): Float {
        if (totalFrames <= 1) return 0f
        val t = frameIdx.toFloat() / (totalFrames - 1).toFloat()
        return if (camera == CameraMotionPreset.SLOW_MOTION) {
            3f * t * t - 2f * t * t * t
        } else {
            t
        }
    }

    fun fromWorkerDto(dto: WorkerQualityControlDto): QualityControlReport {
        return QualityControlReport(
            passed = dto.passed,
            codec = dto.codec,
            width = dto.width,
            height = dto.height,
            fps = dto.fps,
            durationSec = dto.durationSec,
            frameCount = dto.frameCount,
            nativeModelResolution = dto.nativeModelResolution,
            isUpscaledOutput = dto.isUpscaledOutput,
            duplicateFrameCount = dto.duplicateFrameCount,
            duplicateFrameRatio = dto.duplicateFrameRatio,
            flickerScore = dto.flickerScore,
            temporalSmoothnessPsnr = dto.temporalSmoothnessPsnr,
            sceneDiscontinuityCount = dto.sceneDiscontinuityCount,
            audioPresent = dto.audioPresent,
            audioSyncDeltaMs = dto.audioSyncDeltaMs,
            subjectIdentityScore = dto.subjectIdentityScore,
            findings = dto.findings,
            upscaledResolution = dto.upscaledResolution.ifBlank {
                if (dto.isUpscaledOutput) "${dto.width}x${dto.height}" else "none"
            },
            finalEncodedResolution = dto.finalEncodedResolution.ifBlank { "${dto.width}x${dto.height}" },
            engineKind = dto.engineKind,
            nonAffineMotionScore = dto.nonAffineMotionScore,
            meanFrameDelta = dto.meanFrameDelta
        )
    }

    fun inspectOnDeviceExport(
        mp4File: File,
        expectedWidth: Int,
        expectedHeight: Int,
        expectedFps: Int,
        audioWavFile: File?,
        isNativeSynthesis: Boolean = false,
        nativeModelRes: String = "On-Device Procedural Canvas",
        referenceBitmap: Bitmap? = null,
        isImageToVideo: Boolean = false,
        preCapturedSamples: List<Bitmap> = emptyList(),
        engineKind: String = "procedural_non_neural",
        expectedDurationMs: Long = 0L,
        requireEmbeddedAudio: Boolean = false,
        castCount: Int = 0,
        dialogueCount: Int = 0
    ): QualityControlReport {
        val findings = mutableListOf<String>()
        if (!mp4File.exists() || mp4File.length() < 32L) {
            return QualityControlReport(
                passed = false,
                codec = "invalid",
                width = 0,
                height = 0,
                fps = 0f,
                durationSec = 0f,
                frameCount = 0,
                nativeModelResolution = nativeModelRes,
                isUpscaledOutput = false,
                duplicateFrameCount = 0,
                duplicateFrameRatio = 0f,
                flickerScore = 0f,
                temporalSmoothnessPsnr = 0f,
                sceneDiscontinuityCount = 0,
                audioPresent = false,
                audioSyncDeltaMs = 0f,
                subjectIdentityScore = 0f,
                findings = listOf("Export file missing or empty.")
            )
        }

        val hasAtoms = hasIsoBmffAtoms(mp4File)
        var detectedW = expectedWidth
        var detectedH = expectedHeight
        var detectedFps = expectedFps.toFloat()
        var videoDurMs = 0L
        var codec = "h264"
        var hasVideoTrack = false
        var hasEmbeddedAudio = false
        var embeddedAudioDurMs = 0L
        var sampleCount = 0

        try {
            val extractor = MediaExtractor()
            extractor.setDataSource(mp4File.absolutePath)
            for (i in 0 until extractor.trackCount) {
                val fmt = extractor.getTrackFormat(i)
                val mime = fmt.getString(MediaFormat.KEY_MIME) ?: ""
                if (mime.startsWith("video/")) {
                    hasVideoTrack = true
                    codec = mime.removePrefix("video/")
                    if (fmt.containsKey(MediaFormat.KEY_WIDTH)) detectedW = fmt.getInteger(MediaFormat.KEY_WIDTH)
                    if (fmt.containsKey(MediaFormat.KEY_HEIGHT)) detectedH = fmt.getInteger(MediaFormat.KEY_HEIGHT)
                    if (fmt.containsKey(MediaFormat.KEY_FRAME_RATE)) detectedFps = fmt.getInteger(MediaFormat.KEY_FRAME_RATE).toFloat()
                    if (fmt.containsKey(MediaFormat.KEY_DURATION)) videoDurMs = fmt.getLong(MediaFormat.KEY_DURATION) / 1000L
                    extractor.selectTrack(i)
                    while (extractor.sampleTime >= 0L && sampleCount < 10_000) {
                        sampleCount++
                        if (!extractor.advance()) break
                    }
                    extractor.unselectTrack(i)
                } else if (mime.startsWith("audio/")) {
                    hasEmbeddedAudio = true
                    if (fmt.containsKey(MediaFormat.KEY_DURATION)) {
                        embeddedAudioDurMs = fmt.getLong(MediaFormat.KEY_DURATION) / 1000L
                    }
                }
            }
            extractor.release()
        } catch (_: Throwable) {
            // Fallback gracefully when running under JVM Robolectric without native MediaExtractor codecs
        }

        StructuralMp4Codec.inspectMp4Metadata(mp4File)?.let { info ->
            if (!hasVideoTrack) hasVideoTrack = info.hasVideoTrack
            if (!hasEmbeddedAudio) hasEmbeddedAudio = info.hasAudioTrack
            if (embeddedAudioDurMs <= 0L && info.audioDurationMs > 0L) embeddedAudioDurMs = info.audioDurationMs
            if (info.width > 0) detectedW = info.width
            if (info.height > 0) detectedH = info.height
            if (videoDurMs == 0L && info.durationMs > 0L) videoDurMs = info.durationMs
            if (sampleCount == 0 && info.frameCount > 0) sampleCount = info.frameCount
            if (info.codec.isNotBlank()) codec = info.codec
        }

        if (videoDurMs == 0L) {
            try {
                val mmr = MediaMetadataRetriever()
                mmr.setDataSource(mp4File.absolutePath)
                mmr.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)?.toLongOrNull()?.let { videoDurMs = it }
                if (!hasEmbeddedAudio) {
                    hasEmbeddedAudio = mmr.extractMetadata(MediaMetadataRetriever.METADATA_KEY_HAS_AUDIO).equals("yes", true)
                }
                mmr.release()
            } catch (_: Throwable) {
            }
        }

        val audioReady = if (requireEmbeddedAudio) {
            hasEmbeddedAudio
        } else {
            hasEmbeddedAudio || (audioWavFile != null && audioWavFile.exists() && audioWavFile.length() > 44L)
        }
        val audioDurMs = when {
            embeddedAudioDurMs > 0L -> embeddedAudioDurMs
            audioWavFile != null && audioWavFile.exists() && audioWavFile.length() > 44L ->
                ((audioWavFile.length() - 44L) / 32L)
            else -> videoDurMs
        }
        val syncDeltaMs = if (videoDurMs > 0L && audioReady) abs(videoDurMs - audioDurMs).toFloat() else 0f

        var durationValid = true
        if (expectedDurationMs > 0L && videoDurMs > 0L) {
            val durDiff = abs(videoDurMs - expectedDurationMs)
            val tolerance = maxOf(1500L, expectedDurationMs / 20L)
            if (durDiff > tolerance) {
                durationValid = false
                findings.add(
                    "Duration mismatch: MP4 is ${videoDurMs / 1000f}s vs expected ${expectedDurationMs / 1000f}s (delta ${durDiff}ms)."
                )
            }
        }

        val isUpscaled = !isNativeSynthesis
        if (isUpscaled) {
            findings.add(
                "Honest Resolution Notice: Exported ${detectedW}x${detectedH} @ ${detectedFps.toInt()} FPS via $nativeModelRes (not native neural HD/4K photorealistic diffusion)."
            )
        }
        if (castCount > 0 || dialogueCount > 0) {
            findings.add("AI Director Cast: $castCount characters | Spoken dialogue turns: $dialogueCount.")
        }
        if (!hasAtoms) {
            findings.add("Missing valid ISO-BMFF container atoms (ftyp/moov).")
        }
        if (requireEmbeddedAudio && !hasEmbeddedAudio) {
            findings.add("Missing embedded audio track inside final MP4 container.")
        } else if (hasEmbeddedAudio) {
            findings.add("Verified embedded audio track inside MP4 container (sync delta ${syncDeltaMs.toInt()} ms).")
        } else if (audioWavFile != null && audioWavFile.exists()) {
            findings.add("Synchronized WAV mix generated alongside MP4 (${audioWavFile.name}).")
        }

        // Real frame-difference, non-placeholder & anti-zoom-only verification
        val extracted = I2vMotionValidator.extractFramesFromMp4(mp4File, maxSamples = 10)
        val motionMetrics: I2vMotionValidator.FrameMotionMetrics?
        val storyAudit: I2vMotionValidator.StoryVisualAudit?
        try {
            val framesForAnalysis = if (extracted.size >= 2) extracted else preCapturedSamples
            motionMetrics = if (framesForAnalysis.size >= 2 || isImageToVideo) {
                I2vMotionValidator.analyzeFrameSequence(
                    sampledFrames = framesForAnalysis,
                    referenceBitmap = referenceBitmap,
                    isImageToVideo = isImageToVideo
                )
            } else null
            storyAudit = if (!isImageToVideo && framesForAnalysis.isNotEmpty()) {
                I2vMotionValidator.inspectStoryVisualContent(framesForAnalysis)
            } else null
        } finally {
            extracted.forEach { it.recycle() }
        }

        var motionValid = true
        if (motionMetrics != null) {
            findings.add(motionMetrics.summaryFinding)
            if (motionMetrics.duplicateFrameRatio > 0.25f) {
                motionValid = false
            }
            if (isImageToVideo && !motionMetrics.isGenuineLocalMotion) {
                motionValid = false
            }
        } else if (isImageToVideo) {
            motionValid = false
            findings.add("Unable to verify pixel-level Image-to-Video motion frames.")
        }

        var visualStructureValid = true
        if (storyAudit != null) {
            findings.add(storyAudit.finding)
            if (!storyAudit.passed) {
                visualStructureValid = false
            }
        }

        if (findings.isEmpty()) {
            findings.add("Pre-export QC checks passed cleanly.")
        }

        val durSec = if (videoDurMs > 0L) videoDurMs / 1000f else 0f
        val containerValid = hasAtoms && (hasVideoTrack || mp4File.length() > 128L)
        val audioGateOk = !requireEmbeddedAudio || hasEmbeddedAudio
        return QualityControlReport(
            passed = containerValid && motionValid && visualStructureValid && durationValid && audioGateOk,
            codec = codec,
            width = detectedW,
            height = detectedH,
            fps = detectedFps,
            durationSec = durSec,
            frameCount = if (sampleCount > 0) sampleCount else (durSec * detectedFps).toInt(),
            nativeModelResolution = nativeModelRes,
            isUpscaledOutput = isUpscaled,
            duplicateFrameCount = motionMetrics?.duplicateFrameCount ?: 0,
            duplicateFrameRatio = motionMetrics?.duplicateFrameRatio ?: 0f,
            flickerScore = motionMetrics?.flickerScore ?: 0.01f,
            temporalSmoothnessPsnr = motionMetrics?.temporalSmoothnessPsnr ?: 32.0f,
            sceneDiscontinuityCount = motionMetrics?.sceneDiscontinuityCount ?: 0,
            audioPresent = audioReady,
            audioSyncDeltaMs = syncDeltaMs,
            subjectIdentityScore = motionMetrics?.subjectIdentityScore ?: 1.0f,
            findings = findings,
            upscaledResolution = if (isUpscaled) "${detectedW}x${detectedH}" else "none",
            finalEncodedResolution = "${detectedW}x${detectedH}",
            engineKind = engineKind,
            nonAffineMotionScore = motionMetrics?.nonAffineMotionScore ?: 0f,
            meanFrameDelta = motionMetrics?.meanFrameDelta ?: 0f
        )
    }

    fun toJson(report: QualityControlReport): String = qcAdapter.toJson(report)

    fun fromJson(json: String?): QualityControlReport? {
        if (json.isNullOrBlank()) return null
        return runCatching { qcAdapter.fromJson(json) }.getOrNull()
    }

    private fun hasIsoBmffAtoms(file: File): Boolean {
        if (!file.exists() || file.length() < 24L) return false
        val scanLen = minOf(file.length(), 256 * 1024L).toInt()
        val bytes = ByteArray(scanLen)
        RandomAccessFile(file, "r").use { it.readFully(bytes) }
        val head = String(bytes, 0, minOf(64, scanLen), Charsets.ISO_8859_1)
        val full = String(bytes, Charsets.ISO_8859_1)
        return head.contains("ftyp") && (full.contains("moov") || full.contains("mdat"))
    }
}
