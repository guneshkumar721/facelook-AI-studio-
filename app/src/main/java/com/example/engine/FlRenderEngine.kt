package com.example.engine

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.ColorMatrix
import android.graphics.ColorMatrixColorFilter
import android.graphics.LinearGradient
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.RadialGradient
import android.graphics.RectF
import android.graphics.Shader
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaCodecList
import android.media.MediaExtractor
import android.media.MediaFormat
import android.media.MediaMuxer
import android.net.Uri
import android.os.Build
import android.util.Log
import com.example.data.local.SceneEntity
import com.example.data.model.CameraMotionPreset
import com.example.data.model.ColorGradePreset
import com.example.data.model.ExportValidationResult
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import kotlin.math.cos
import kotlin.math.sin

/**
 * FL-Render & FL-Tiny Structural Synthesizer:
 * - Honest on-device <=480p structural video synthesis (never claims neural AI generation).
 * - Multi-tier AVC encoding:
 *   1) Hardware/Software MediaCodec Surface + MediaMuxer
 *   2) Software/Compatible MediaCodec YUV420 ByteBuffer + MediaMuxer (no Surface.lockCanvas needed)
 *   3) Pure-Kotlin ISO-BMFF H.264 Baseline (StructuralMp4Codec) fallback when HAL/JVM codecs fail
 * - Concatenates multi-scene clips into a single playable MP4 and validates ISO-BMFF container metadata.
 */
class FlRenderEngine(private val context: Context) {

    companion object {
        private const val TAG = "FlRenderEngine"
        private const val MAX_EOS_POLL_ATTEMPTS = 250
    }

    suspend fun synthesizeSceneClip(
        scene: SceneEntity,
        width: Int,
        height: Int,
        visualStyle: String,
        referenceImageUri: String?,
        outputClipFile: File,
        fps: Int = 24,
        colorGradeId: String = "teal_orange",
        prevSceneTailBitmap: Bitmap? = null,
        onTailFrameReady: ((Bitmap) -> Unit)? = null,
        onVerificationSamplesReady: ((List<Bitmap>) -> Unit)? = null
    ): File = withContext(Dispatchers.Default) {
        outputClipFile.parentFile?.mkdirs()
        if (outputClipFile.exists()) outputClipFile.delete()

        val safeFps = fps.coerceIn(12, 60)
        val colorGrade = ColorGradePreset.fromId(colorGradeId)
        val refBitmap = referenceImageUri?.takeIf { it.isNotBlank() }?.let { uriStr ->
            loadScaledBitmap(uriStr, width, height)
                ?: throw IllegalStateException("Failed to load reference image for Image-to-Video synthesis: $uriStr")
        }
        val analyzedScene = refBitmap?.let { FlImageMotionEngine.analyzeReference(it, scene.visualPrompt) }
        val collectedSamples = mutableListOf<Bitmap>()
        var latestTailBitmap: Bitmap? = null
        val errors = mutableListOf<String>()

        Log.i(
            TAG,
            "FL-Tiny ${if (analyzedScene != null) "I2V Spatio-Temporal" else "structural"} synth starting scene ${scene.sceneIndex + 1} (${scene.id}) " +
                "target=${width}x${height}@${safeFps}fps dur=${scene.durationSec}s"
        )

        try {
            val encodedWithCodec = tryMediaCodecSurfaceAndYuv(
                scene = scene,
                width = width,
                height = height,
                fps = safeFps,
                visualStyle = visualStyle,
                colorGrade = colorGrade,
                referenceBitmap = refBitmap,
                analyzedScene = analyzedScene,
                prevTailBitmap = prevSceneTailBitmap,
                collectedSamples = collectedSamples,
                onTailCaptured = { tail ->
                    latestTailBitmap?.recycle()
                    latestTailBitmap = tail
                },
                outFile = outputClipFile,
                errors = errors
            )

            if (!encodedWithCodec) {
                collectedSamples.forEach { it.recycle() }
                collectedSamples.clear()
                latestTailBitmap?.recycle()
                latestTailBitmap = null
                Log.w(
                    TAG,
                    "MediaCodec AVC unavailable/failed for scene ${scene.id} (${errors.joinToString("; ")}); " +
                        "using pure-Kotlin StructuralMp4Codec fallback."
                )
                tryStructuralFallback(
                    scene = scene,
                    requestedWidth = width,
                    requestedHeight = height,
                    fps = safeFps,
                    visualStyle = visualStyle,
                    colorGrade = colorGrade,
                    referenceBitmap = refBitmap,
                    analyzedScene = analyzedScene,
                    prevTailBitmap = prevSceneTailBitmap,
                    collectedSamples = collectedSamples,
                    onTailCaptured = { tail ->
                        latestTailBitmap?.recycle()
                        latestTailBitmap = tail
                    },
                    outFile = outputClipFile
                )
            }
        } catch (t: Throwable) {
            collectedSamples.forEach { it.recycle() }
            collectedSamples.clear()
            latestTailBitmap?.recycle()
            latestTailBitmap = null
            val detail = "${t::class.java.simpleName}: ${t.message ?: "unknown error"}"
            errors.add("Structural fallback: $detail")
            Log.e(TAG, "Scene ${scene.id} synthesis failed completely: ${errors.joinToString(" | ")}", t)
            throw IllegalStateException(
                "Scene ${scene.sceneIndex + 1} (${scene.title}) synthesis failed: ${errors.joinToString(" | ")}",
                t
            )
        } finally {
            refBitmap?.recycle()
        }

        if (!outputClipFile.exists() || outputClipFile.length() < 32L || !hasIsoBmffAtoms(outputClipFile)) {
            collectedSamples.forEach { it.recycle() }
            latestTailBitmap?.recycle()
            val msg = "Scene ${scene.sceneIndex + 1} produced invalid MP4 (${outputClipFile.length()} bytes). Attempts: ${errors.joinToString(" | ")}"
            Log.e(TAG, msg)
            throw IllegalStateException(msg)
        }

        latestTailBitmap?.let { tail ->
            if (onTailFrameReady != null) {
                onTailFrameReady(tail)
            } else {
                tail.recycle()
            }
        }
        if (onVerificationSamplesReady != null) {
            onVerificationSamplesReady(collectedSamples.toList())
        } else {
            collectedSamples.forEach { it.recycle() }
        }

        Log.i(TAG, "Scene ${scene.sceneIndex + 1} (${scene.id}) synthesized -> ${outputClipFile.name} (${outputClipFile.length()} bytes)")
        outputClipFile
    }

    suspend fun assembleFinalMp4(
        sceneClipFiles: List<File>,
        outputMp4File: File,
        fps: Int = 24,
        onProgress: (Float) -> Unit = {}
    ): ExportValidationResult = withContext(Dispatchers.IO) {
        outputMp4File.parentFile?.mkdirs()
        if (outputMp4File.exists()) outputMp4File.delete()

        require(sceneClipFiles.isNotEmpty()) { "No scene clips available to assemble." }
        sceneClipFiles.forEachIndexed { idx, file ->
            if (!file.exists() || file.length() < 32L) {
                throw IllegalStateException("Scene clip ${idx + 1} missing or empty: ${file.absolutePath}")
            }
        }

        Log.i(TAG, "Assembling ${sceneClipFiles.size} scene clips into ${outputMp4File.name}")

        if (sceneClipFiles.size == 1) {
            sceneClipFiles.first().copyTo(outputMp4File, overwrite = true)
            onProgress(1f)
            return@withContext validateMp4(outputMp4File)
        }

        var mediaMuxerError: Throwable? = null
        val muxedViaAndroid = try {
            assembleViaMediaMuxer(sceneClipFiles, outputMp4File, fps, onProgress)
        } catch (t: Throwable) {
            mediaMuxerError = t
            Log.w(TAG, "Android MediaMuxer assembly failed (${t::class.java.simpleName}: ${t.message}); trying StructuralMp4Codec concat", t)
            false
        }

        if (!muxedViaAndroid) {
            if (outputMp4File.exists()) outputMp4File.delete()
            val fallbackOk = StructuralMp4Codec.concatenateMp4s(sceneClipFiles, outputMp4File)
            if (!fallbackOk) {
                val reason = mediaMuxerError?.let { "${it::class.java.simpleName}: ${it.message}" }
                    ?: "incompatible clip containers"
                val msg = "Final MP4 assembly failed across MediaMuxer and structural fallback ($reason)."
                Log.e(TAG, msg)
                throw IllegalStateException(msg, mediaMuxerError)
            }
            onProgress(1f)
        }

        val result = validateMp4(outputMp4File)
        if (!result.exists || !result.hasValidMp4Container) {
            Log.e(TAG, "Final MP4 validation failed: ${result.message}")
        } else {
            Log.i(TAG, "Final MP4 validated: ${result.message}")
        }
        result
    }

    private fun assembleViaMediaMuxer(
        sceneClipFiles: List<File>,
        outputMp4File: File,
        fps: Int,
        onProgress: (Float) -> Unit
    ): Boolean {
        val muxer = MediaMuxer(outputMp4File.absolutePath, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)
        var muxerStarted = false
        var videoTrackIndex = -1
        var ptsOffsetUs = 0L
        var totalSamplesWritten = 0
        val frameGapUs = (1_000_000L / fps.coerceIn(12, 60)).coerceAtLeast(16_667L)
        val buffer = ByteBuffer.allocateDirect(512 * 1024)
        val bufferInfo = MediaCodec.BufferInfo()

        try {
            sceneClipFiles.forEachIndexed { index, clip ->
                val extractor = MediaExtractor()
                try {
                    extractor.setDataSource(clip.absolutePath)
                    var sourceVideoTrack = -1
                    var sourceFormat: MediaFormat? = null
                    for (t in 0 until extractor.trackCount) {
                        val fmt = extractor.getTrackFormat(t)
                        val mime = fmt.getString(MediaFormat.KEY_MIME) ?: ""
                        if (mime.startsWith("video/")) {
                            sourceVideoTrack = t
                            sourceFormat = fmt
                            break
                        }
                    }
                    if (sourceVideoTrack < 0 || sourceFormat == null) {
                        throw IllegalStateException("Clip ${index + 1} (${clip.name}) has no video track in MediaExtractor.")
                    }
                    if (!muxerStarted) {
                        videoTrackIndex = muxer.addTrack(sourceFormat)
                        muxer.start()
                        muxerStarted = true
                    }
                    extractor.selectTrack(sourceVideoTrack)
                    var lastSamplePtsUs = 0L
                    var clipSamples = 0
                    while (true) {
                        buffer.clear()
                        val sampleSize = extractor.readSampleData(buffer, 0)
                        if (sampleSize < 0) break
                        val sampleTimeUs = extractor.sampleTime.coerceAtLeast(0L)
                        lastSamplePtsUs = maxOf(lastSamplePtsUs, sampleTimeUs)
                        bufferInfo.offset = 0
                        bufferInfo.size = sampleSize
                        bufferInfo.presentationTimeUs = ptsOffsetUs + sampleTimeUs
                        @Suppress("DEPRECATION")
                        bufferInfo.flags = extractor.sampleFlags
                        muxer.writeSampleData(videoTrackIndex, buffer, bufferInfo)
                        clipSamples++
                        totalSamplesWritten++
                        extractor.advance()
                    }
                    if (clipSamples == 0) {
                        throw IllegalStateException("Clip ${index + 1} yielded 0 video samples.")
                    }
                    ptsOffsetUs += lastSamplePtsUs + frameGapUs
                } finally {
                    extractor.release()
                }
                onProgress((index + 1).toFloat() / sceneClipFiles.size.toFloat())
            }
        } finally {
            if (muxerStarted) {
                try {
                    muxer.stop()
                } catch (_: Throwable) {
                }
            }
            muxer.release()
        }

        if (!muxerStarted || totalSamplesWritten == 0) return false
        return outputMp4File.exists() && outputMp4File.length() > 32L && hasIsoBmffAtoms(outputMp4File)
    }

    fun validateMp4(mp4File: File): ExportValidationResult {
        if (!mp4File.exists() || mp4File.length() < 32L) {
            return ExportValidationResult(
                filePath = mp4File.absolutePath,
                exists = mp4File.exists(),
                sizeBytes = if (mp4File.exists()) mp4File.length() else 0L,
                hasValidMp4Container = false,
                hasVideoTrack = false,
                durationMs = 0L,
                message = "File missing or too small to be a valid MP4."
            )
        }

        val hasContainerAtoms = hasIsoBmffAtoms(mp4File)
        var hasVideo = false
        var durationUs = 0L
        try {
            val extractor = MediaExtractor()
            extractor.setDataSource(mp4File.absolutePath)
            for (i in 0 until extractor.trackCount) {
                val fmt = extractor.getTrackFormat(i)
                val mime = fmt.getString(MediaFormat.KEY_MIME) ?: ""
                if (mime.startsWith("video/")) {
                    hasVideo = true
                    if (fmt.containsKey(MediaFormat.KEY_DURATION)) {
                        durationUs = fmt.getLong(MediaFormat.KEY_DURATION)
                    }
                }
            }
            extractor.release()
        } catch (_: Throwable) {
            // Fallback to box parser below when MediaExtractor native libs are unavailable (e.g. JVM Robolectric)
        }

        val parsedInfo = if (!hasVideo || durationUs <= 0L) {
            StructuralMp4Codec.inspectMp4Metadata(mp4File)
        } else null

        if (parsedInfo != null) {
            if (!hasVideo) hasVideo = parsedInfo.hasVideoTrack
            if (durationUs <= 0L && parsedInfo.durationMs > 0L) {
                durationUs = parsedInfo.durationMs * 1000L
            }
        }

        val valid = hasContainerAtoms && (hasVideo || mp4File.length() > 128L)
        return ExportValidationResult(
            filePath = mp4File.absolutePath,
            exists = true,
            sizeBytes = mp4File.length(),
            hasValidMp4Container = hasContainerAtoms,
            hasVideoTrack = hasVideo,
            durationMs = durationUs / 1000L,
            message = if (valid) {
                "Validated ISO-BMFF MP4 (${mp4File.length() / 1024} KB)"
            } else {
                "MP4 container validation failed (missing ftyp/moov atoms or video track)"
            }
        )
    }

    fun hasIsoBmffAtoms(file: File): Boolean {
        if (!file.exists() || file.length() < 24L) return false
        val scanLen = minOf(file.length(), 1024L * 1024L).toInt()
        val bytes = ByteArray(scanLen)
        RandomAccessFile(file, "r").use { raf ->
            raf.readFully(bytes)
        }
        val headStr = String(bytes, 0, minOf(64, scanLen), Charsets.ISO_8859_1)
        val fullStr = String(bytes, Charsets.ISO_8859_1)
        return headStr.contains("ftyp") && (fullStr.contains("moov") || fullStr.contains("mdat"))
    }

    private fun tryMediaCodecSurfaceAndYuv(
        scene: SceneEntity,
        width: Int,
        height: Int,
        fps: Int,
        visualStyle: String,
        colorGrade: ColorGradePreset,
        referenceBitmap: Bitmap?,
        analyzedScene: FlImageMotionEngine.AnalyzedReferenceScene?,
        prevTailBitmap: Bitmap?,
        collectedSamples: MutableList<Bitmap>,
        onTailCaptured: (Bitmap) -> Unit,
        outFile: File,
        errors: MutableList<String>
    ): Boolean {
        val candidates = collectAvcEncoders()
        if (candidates.isEmpty()) {
            errors.add("No MediaCodec AVC encoders reported by MediaCodecList")
            return false
        }

        val resCandidates = buildResolutionCandidates(width, height)

        // Tier 1: Surface input across ordered encoders and safe 16-aligned <=480p dimensions
        for (codecName in candidates) {
            for ((candW, candH) in resCandidates) {
                try {
                    encodeFramesSurface(
                        codecName = codecName,
                        scene = scene,
                        width = candW,
                        height = candH,
                        fps = fps,
                        visualStyle = visualStyle,
                        colorGrade = colorGrade,
                        referenceBitmap = referenceBitmap,
                        analyzedScene = analyzedScene,
                        prevTailBitmap = prevTailBitmap,
                        collectedSamples = collectedSamples,
                        onTailCaptured = onTailCaptured,
                        outFile = outFile
                    )
                    if (outFile.exists() && outFile.length() > 32L && hasIsoBmffAtoms(outFile)) {
                        return true
                    }
                    errors.add("Surface($codecName ${candW}x$candH) produced invalid file")
                } catch (t: Throwable) {
                    val msg = "${t::class.java.simpleName}: ${t.message ?: "no detail"}"
                    errors.add("Surface($codecName ${candW}x$candH): $msg")
                    Log.w(TAG, "Surface encode attempt failed ($codecName ${candW}x$candH): $msg")
                    if (outFile.exists()) outFile.delete()
                }
            }
        }

        // Tier 2: ByteBuffer YUV420 input (avoids Surface.lockCanvas issues on emulators/chipsets)
        for (codecName in candidates) {
            val yuvFormat = findSupportedYuvColorFormat(codecName) ?: continue
            for ((candW, candH) in resCandidates) {
                try {
                    encodeFramesByteBufferYuv(
                        codecName = codecName,
                        yuvColorFormat = yuvFormat,
                        scene = scene,
                        width = candW,
                        height = candH,
                        fps = fps,
                        visualStyle = visualStyle,
                        colorGrade = colorGrade,
                        referenceBitmap = referenceBitmap,
                        analyzedScene = analyzedScene,
                        prevTailBitmap = prevTailBitmap,
                        collectedSamples = collectedSamples,
                        onTailCaptured = onTailCaptured,
                        outFile = outFile
                    )
                    if (outFile.exists() && outFile.length() > 32L && hasIsoBmffAtoms(outFile)) {
                        return true
                    }
                    errors.add("YUV($codecName ${candW}x$candH) produced invalid file")
                } catch (t: Throwable) {
                    val msg = "${t::class.java.simpleName}: ${t.message ?: "no detail"}"
                    errors.add("YUV($codecName ${candW}x$candH): $msg")
                    Log.w(TAG, "YUV encode attempt failed ($codecName ${candW}x$candH): $msg")
                    if (outFile.exists()) outFile.delete()
                }
            }
        }

        return false
    }

    private fun tryStructuralFallback(
        scene: SceneEntity,
        requestedWidth: Int,
        requestedHeight: Int,
        fps: Int,
        visualStyle: String,
        colorGrade: ColorGradePreset,
        referenceBitmap: Bitmap?,
        analyzedScene: FlImageMotionEngine.AnalyzedReferenceScene?,
        prevTailBitmap: Bitmap?,
        collectedSamples: MutableList<Bitmap>,
        onTailCaptured: (Bitmap) -> Unit,
        outFile: File
    ) {
        val (fbW, fbH) = when {
            requestedWidth > requestedHeight -> 160 to 96
            requestedHeight > requestedWidth -> 96 to 160
            else -> 128 to 128
        }
        val frameCount = (scene.durationSec.coerceIn(2, 20) * 4).coerceIn(12, 48)
        val palette = styleColors(visualStyle, scene.continuityAnchor)
        val motion = CameraMotionPreset.fromId(scene.cameraMotion)
        val mirrorBmp = Bitmap.createBitmap(fbW, fbH, Bitmap.Config.ARGB_8888)
        val mirrorCanvas = Canvas(mirrorBmp)
        val workBuffer = analyzedScene?.let { Bitmap.createBitmap(it.workWidth, it.workHeight, Bitmap.Config.ARGB_8888) }
        val scratch = analyzedScene?.let { IntArray(it.workWidth * it.workHeight) }
        val sampleStep = maxOf(1, frameCount / 6)

        try {
            StructuralMp4Codec.writeMp4FromFrameDrawer(
                outFile = outFile,
                width = fbW,
                height = fbH,
                durationSec = scene.durationSec.coerceIn(2, 20),
                frameCount = frameCount
            ) { frameIdx, totalFrames, canvas ->
                val progress = FlCinemaEngine.warpSlowMotionPhase(frameIdx, totalFrames, motion)
                drawSyntheticFrame(
                    canvas = canvas,
                    w = fbW.toFloat(),
                    h = fbH.toFloat(),
                    progress = progress,
                    fps = fps,
                    scene = scene,
                    palette = palette,
                    motion = motion,
                    colorGrade = colorGrade,
                    refBitmap = referenceBitmap,
                    analyzedScene = analyzedScene,
                    prevTailBitmap = prevTailBitmap,
                    workBuffer = workBuffer,
                    pixelScratch = scratch
                )
                val shouldSample = (frameIdx % sampleStep == 0 && collectedSamples.size < 6) || frameIdx == totalFrames - 1
                if (shouldSample) {
                    drawSyntheticFrame(
                        canvas = mirrorCanvas,
                        w = fbW.toFloat(),
                        h = fbH.toFloat(),
                        progress = progress,
                        fps = fps,
                        scene = scene,
                        palette = palette,
                        motion = motion,
                        colorGrade = colorGrade,
                        refBitmap = referenceBitmap,
                        analyzedScene = analyzedScene,
                        prevTailBitmap = prevTailBitmap,
                        workBuffer = workBuffer,
                        pixelScratch = scratch,
                        targetBitmap = mirrorBmp
                    )
                    if (frameIdx % sampleStep == 0 && collectedSamples.size < 6) {
                        collectedSamples.add(I2vMotionValidator.downscaleSample(mirrorBmp))
                    }
                    if (frameIdx == totalFrames - 1) {
                        onTailCaptured(cloneBitmapPixels(mirrorBmp))
                    }
                }
            }
        } finally {
            mirrorBmp.recycle()
            workBuffer?.recycle()
        }
    }

    private fun collectAvcEncoders(): List<String> {
        return try {
            val list = MediaCodecList(MediaCodecList.REGULAR_CODECS).codecInfos
            val hw = mutableListOf<String>()
            val sw = mutableListOf<String>()
            for (info in list) {
                if (!info.isEncoder) continue
                if (!info.supportedTypes.any { it.equals(MediaFormat.MIMETYPE_VIDEO_AVC, ignoreCase = true) }) continue
                if (isSoftwareCodec(info)) sw.add(info.name) else hw.add(info.name)
            }
            // Prefer software AOSP encoders right after hardware AVC, ensuring c2.android/OMX.google are tried cleanly
            hw + sw
        } catch (_: Throwable) {
            emptyList()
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

    private fun findSupportedYuvColorFormat(codecName: String): Int? {
        return try {
            val info = MediaCodecList(MediaCodecList.REGULAR_CODECS).codecInfos.firstOrNull { it.name == codecName }
                ?: return null
            val formats = info.getCapabilitiesForType(MediaFormat.MIMETYPE_VIDEO_AVC).colorFormats
            when {
                MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420SemiPlanar in formats ->
                    MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420SemiPlanar
                MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Planar in formats ->
                    MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Planar
                else -> null
            }
        } catch (_: Throwable) {
            null
        }
    }

    private fun buildResolutionCandidates(width: Int, height: Int): List<Pair<Int, Int>> {
        val alignedW = (width / 16).coerceAtLeast(16) * 16
        val alignedH = (height / 16).coerceAtLeast(16) * 16
        val list = linkedSetOf<Pair<Int, Int>>()
        list.add(alignedW to alignedH)
        when {
            alignedW > alignedH -> {
                list.add(640 to 368)
                list.add(480 to 272)
            }
            alignedH > alignedW -> {
                list.add(368 to 640)
                list.add(272 to 480)
            }
            else -> {
                list.add(480 to 480)
                list.add(320 to 320)
            }
        }
        return list.toList()
    }

    private fun encodeFramesSurface(
        codecName: String,
        scene: SceneEntity,
        width: Int,
        height: Int,
        fps: Int,
        visualStyle: String,
        colorGrade: ColorGradePreset,
        referenceBitmap: Bitmap?,
        analyzedScene: FlImageMotionEngine.AnalyzedReferenceScene?,
        prevTailBitmap: Bitmap?,
        collectedSamples: MutableList<Bitmap>,
        onTailCaptured: (Bitmap) -> Unit,
        outFile: File
    ) {
        val totalFrames = (scene.durationSec.coerceIn(2, 20) * fps).coerceAtLeast(12)
        val bitrate = (width * height * 4).coerceIn(300_000, 2_500_000)

        val format = MediaFormat.createVideoFormat(MediaFormat.MIMETYPE_VIDEO_AVC, width, height).apply {
            setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatSurface)
            setInteger(MediaFormat.KEY_BIT_RATE, bitrate)
            setInteger(MediaFormat.KEY_FRAME_RATE, fps)
            setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 1)
        }

        val codec = MediaCodec.createByCodecName(codecName)
        var inputSurface: android.view.Surface? = null
        var muxer: MediaMuxer? = null
        var trackIndex = -1
        var muxerStarted = false
        val bufferInfo = MediaCodec.BufferInfo()
        val palette = styleColors(visualStyle, scene.continuityAnchor)
        val motion = CameraMotionPreset.fromId(scene.cameraMotion)
        val workBuffer = analyzedScene?.let { Bitmap.createBitmap(it.workWidth, it.workHeight, Bitmap.Config.ARGB_8888) }
        val scratch = analyzedScene?.let { IntArray(it.workWidth * it.workHeight) }
        val sampleBmp = Bitmap.createBitmap(160, 90, Bitmap.Config.ARGB_8888)
        val sampleCanvas = Canvas(sampleBmp)
        val sampleStep = maxOf(1, totalFrames / 6)

        try {
            codec.configure(format, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
            inputSurface = codec.createInputSurface()
            codec.start()
            muxer = MediaMuxer(outFile.absolutePath, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)

            for (frameIdx in 0 until totalFrames) {
                val progress = FlCinemaEngine.warpSlowMotionPhase(frameIdx, totalFrames, motion)
                val canvas = inputSurface.lockCanvas(null)
                try {
                    drawSyntheticFrame(
                        canvas = canvas,
                        w = width.toFloat(),
                        h = height.toFloat(),
                        progress = progress,
                        fps = fps,
                        scene = scene,
                        palette = palette,
                        motion = motion,
                        colorGrade = colorGrade,
                        refBitmap = referenceBitmap,
                        analyzedScene = analyzedScene,
                        prevTailBitmap = prevTailBitmap,
                        workBuffer = workBuffer,
                        pixelScratch = scratch
                    )
                } finally {
                    inputSurface.unlockCanvasAndPost(canvas)
                }

                val shouldSample = (frameIdx % sampleStep == 0 && collectedSamples.size < 6) || frameIdx == totalFrames - 1
                if (shouldSample) {
                    drawSyntheticFrame(
                        canvas = sampleCanvas,
                        w = sampleBmp.width.toFloat(),
                        h = sampleBmp.height.toFloat(),
                        progress = progress,
                        fps = fps,
                        scene = scene,
                        palette = palette,
                        motion = motion,
                        colorGrade = colorGrade,
                        refBitmap = referenceBitmap,
                        analyzedScene = analyzedScene,
                        prevTailBitmap = prevTailBitmap,
                        workBuffer = workBuffer,
                        pixelScratch = scratch,
                        targetBitmap = sampleBmp
                    )
                    if (frameIdx % sampleStep == 0 && collectedSamples.size < 6) {
                        collectedSamples.add(I2vMotionValidator.downscaleSample(sampleBmp))
                    }
                    if (frameIdx == totalFrames - 1) {
                        onTailCaptured(cloneBitmapPixels(sampleBmp))
                    }
                }

                drainEncoder(
                    codec = codec,
                    muxer = muxer,
                    bufferInfo = bufferInfo,
                    endOfStream = false,
                    trackIndexRef = { idx ->
                        if (idx >= 0) {
                            trackIndex = idx
                            muxerStarted = true
                        }
                        trackIndex
                    },
                    muxerStarted = { muxerStarted }
                )
            }

            codec.signalEndOfInputStream()
            drainEncoder(
                codec = codec,
                muxer = muxer,
                bufferInfo = bufferInfo,
                endOfStream = true,
                trackIndexRef = { idx ->
                    if (idx >= 0) {
                        trackIndex = idx
                        muxerStarted = true
                    }
                    trackIndex
                },
                muxerStarted = { muxerStarted }
            )
        } finally {
            sampleBmp.recycle()
            workBuffer?.recycle()
            try {
                codec.stop()
            } catch (_: Throwable) {
            }
            try {
                codec.release()
            } catch (_: Throwable) {
            }
            try {
                inputSurface?.release()
            } catch (_: Throwable) {
            }
            if (muxer != null) {
                if (muxerStarted) {
                    try {
                        muxer.stop()
                    } catch (_: Throwable) {
                    }
                }
                try {
                    muxer.release()
                } catch (_: Throwable) {
                }
            }
        }
    }

    private fun encodeFramesByteBufferYuv(
        codecName: String,
        yuvColorFormat: Int,
        scene: SceneEntity,
        width: Int,
        height: Int,
        fps: Int,
        visualStyle: String,
        colorGrade: ColorGradePreset,
        referenceBitmap: Bitmap?,
        analyzedScene: FlImageMotionEngine.AnalyzedReferenceScene?,
        prevTailBitmap: Bitmap?,
        collectedSamples: MutableList<Bitmap>,
        onTailCaptured: (Bitmap) -> Unit,
        outFile: File
    ) {
        val totalFrames = (scene.durationSec.coerceIn(2, 20) * fps).coerceAtLeast(12)
        val bitrate = (width * height * 4).coerceIn(300_000, 2_500_000)
        val frameDurationUs = 1_000_000L / fps.toLong()

        val format = MediaFormat.createVideoFormat(MediaFormat.MIMETYPE_VIDEO_AVC, width, height).apply {
            setInteger(MediaFormat.KEY_COLOR_FORMAT, yuvColorFormat)
            setInteger(MediaFormat.KEY_BIT_RATE, bitrate)
            setInteger(MediaFormat.KEY_FRAME_RATE, fps)
            setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 1)
        }

        val codec = MediaCodec.createByCodecName(codecName)
        var muxer: MediaMuxer? = null
        var trackIndex = -1
        var muxerStarted = false
        val bufferInfo = MediaCodec.BufferInfo()
        val palette = styleColors(visualStyle, scene.continuityAnchor)
        val motion = CameraMotionPreset.fromId(scene.cameraMotion)

        val bitmap = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(bitmap)
        val workBuffer = analyzedScene?.let { Bitmap.createBitmap(it.workWidth, it.workHeight, Bitmap.Config.ARGB_8888) }
        val scratch = analyzedScene?.let { IntArray(it.workWidth * it.workHeight) }
        val sampleStep = maxOf(1, totalFrames / 6)
        val pixels = IntArray(width * height)
        val yuvBuffer = ByteArray(width * height * 3 / 2)
        val semiPlanar = yuvColorFormat == MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420SemiPlanar

        try {
            codec.configure(format, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
            codec.start()
            muxer = MediaMuxer(outFile.absolutePath, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)

            for (frameIdx in 0 until totalFrames) {
                val progress = FlCinemaEngine.warpSlowMotionPhase(frameIdx, totalFrames, motion)
                drawSyntheticFrame(
                    canvas = canvas,
                    w = width.toFloat(),
                    h = height.toFloat(),
                    progress = progress,
                    fps = fps,
                    scene = scene,
                    palette = palette,
                    motion = motion,
                    colorGrade = colorGrade,
                    refBitmap = referenceBitmap,
                    analyzedScene = analyzedScene,
                    prevTailBitmap = prevTailBitmap,
                    workBuffer = workBuffer,
                    pixelScratch = scratch,
                    targetBitmap = bitmap
                )
                if (frameIdx % sampleStep == 0 && collectedSamples.size < 6) {
                    collectedSamples.add(I2vMotionValidator.downscaleSample(bitmap))
                }
                if (frameIdx == totalFrames - 1) {
                    onTailCaptured(cloneBitmapScaled(bitmap, 160, 90))
                }
                bitmap.getPixels(pixels, 0, width, 0, 0, width, height)
                argbToYuv420(pixels, width, height, yuvBuffer, semiPlanar)

                val inIndex = codec.dequeueInputBuffer(50_000L)
                if (inIndex >= 0) {
                    val inBuf = codec.getInputBuffer(inIndex)
                    if (inBuf != null) {
                        inBuf.clear()
                        inBuf.put(yuvBuffer, 0, minOf(yuvBuffer.size, inBuf.remaining()))
                    }
                    codec.queueInputBuffer(inIndex, 0, yuvBuffer.size, frameIdx * frameDurationUs, 0)
                }

                drainEncoder(
                    codec = codec,
                    muxer = muxer,
                    bufferInfo = bufferInfo,
                    endOfStream = false,
                    trackIndexRef = { idx ->
                        if (idx >= 0) {
                            trackIndex = idx
                            muxerStarted = true
                        }
                        trackIndex
                    },
                    muxerStarted = { muxerStarted }
                )
            }

            val eosIndex = codec.dequeueInputBuffer(50_000L)
            if (eosIndex >= 0) {
                codec.queueInputBuffer(
                    eosIndex,
                    0,
                    0,
                    totalFrames * frameDurationUs,
                    MediaCodec.BUFFER_FLAG_END_OF_STREAM
                )
            }
            drainEncoder(
                codec = codec,
                muxer = muxer,
                bufferInfo = bufferInfo,
                endOfStream = true,
                trackIndexRef = { idx ->
                    if (idx >= 0) {
                        trackIndex = idx
                        muxerStarted = true
                    }
                    trackIndex
                },
                muxerStarted = { muxerStarted }
            )
        } finally {
            bitmap.recycle()
            workBuffer?.recycle()
            try {
                codec.stop()
            } catch (_: Throwable) {
            }
            try {
                codec.release()
            } catch (_: Throwable) {
            }
            if (muxer != null) {
                if (muxerStarted) {
                    try {
                        muxer.stop()
                    } catch (_: Throwable) {
                    }
                }
                try {
                    muxer.release()
                } catch (_: Throwable) {
                }
            }
        }
    }

    private fun argbToYuv420(
        argb: IntArray,
        width: Int,
        height: Int,
        outYuv: ByteArray,
        semiPlanar: Boolean
    ) {
        val frameSize = width * height
        var yIndex = 0
        var uvIndex = frameSize
        var uIndex = frameSize
        var vIndex = frameSize + (frameSize / 4)

        for (j in 0 until height) {
            val rowOffset = j * width
            for (i in 0 until width) {
                val rgb = argb[rowOffset + i]
                val r = (rgb ushr 16) and 0xFF
                val g = (rgb ushr 8) and 0xFF
                val b = rgb and 0xFF

                val y = (((66 * r + 129 * g + 25 * b + 128) shr 8) + 16).coerceIn(0, 255)
                outYuv[yIndex++] = y.toByte()

                if ((j and 1) == 0 && (i and 1) == 0) {
                    val u = (((-38 * r - 74 * g + 112 * b + 128) shr 8) + 128).coerceIn(0, 255)
                    val v = (((112 * r - 94 * g - 18 * b + 128) shr 8) + 128).coerceIn(0, 255)
                    if (semiPlanar) {
                        outYuv[uvIndex++] = u.toByte()
                        outYuv[uvIndex++] = v.toByte()
                    } else {
                        outYuv[uIndex++] = u.toByte()
                        outYuv[vIndex++] = v.toByte()
                    }
                }
            }
        }
    }

    private fun drainEncoder(
        codec: MediaCodec,
        muxer: MediaMuxer,
        bufferInfo: MediaCodec.BufferInfo,
        endOfStream: Boolean,
        trackIndexRef: (Int) -> Int,
        muxerStarted: () -> Boolean
    ) {
        val timeoutUs = if (endOfStream) 10_000L else 0L
        var tryAgainCount = 0
        while (true) {
            val outIndex = codec.dequeueOutputBuffer(bufferInfo, timeoutUs)
            when {
                outIndex == MediaCodec.INFO_TRY_AGAIN_LATER -> {
                    if (!endOfStream) break
                    tryAgainCount++
                    if (tryAgainCount >= MAX_EOS_POLL_ATTEMPTS) {
                        Log.w(TAG, "Timed out waiting for MediaCodec EOS after $tryAgainCount polls; muxerStarted=${muxerStarted()}")
                        break
                    }
                }
                outIndex == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                    if (!muxerStarted()) {
                        val newTrack = muxer.addTrack(codec.outputFormat)
                        muxer.start()
                        trackIndexRef(newTrack)
                    }
                }
                outIndex >= 0 -> {
                    val encodedData = codec.getOutputBuffer(outIndex)
                    if (encodedData != null && bufferInfo.size > 0 && muxerStarted()) {
                        if ((bufferInfo.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG) == 0) {
                            encodedData.position(bufferInfo.offset)
                            encodedData.limit(bufferInfo.offset + bufferInfo.size)
                            muxer.writeSampleData(trackIndexRef(-1), encodedData, bufferInfo)
                        }
                    }
                    codec.releaseOutputBuffer(outIndex, false)
                    if ((bufferInfo.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) break
                }
            }
        }
    }

    private fun drawSyntheticFrame(
        canvas: Canvas,
        w: Float,
        h: Float,
        progress: Float,
        fps: Int,
        scene: SceneEntity,
        palette: IntArray,
        motion: CameraMotionPreset,
        colorGrade: ColorGradePreset,
        refBitmap: Bitmap?,
        analyzedScene: FlImageMotionEngine.AnalyzedReferenceScene? = null,
        prevTailBitmap: Bitmap? = null,
        workBuffer: Bitmap? = null,
        pixelScratch: IntArray? = null,
        targetBitmap: Bitmap? = null
    ) {
        val bgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            shader = LinearGradient(
                0f, 0f, w, h,
                palette[0], palette[1], Shader.TileMode.CLAMP
            )
        }
        canvas.drawRect(0f, 0f, w, h, bgPaint)

        val gradeFilter = colorGradeFilter(colorGrade)
        if (analyzedScene != null) {
            // Genuine multi-layer spatio-temporal procedural animation (never Ken Burns zoom/pan-only)
            FlImageMotionEngine.renderAnimatedFrame(
                canvas = canvas,
                outWidth = w,
                outHeight = h,
                analyzed = analyzedScene,
                sceneProgress = progress,
                globalSceneIndex = scene.sceneIndex,
                motionPreset = motion,
                colorGrade = colorGrade,
                colorFilter = gradeFilter,
                transitionIn = scene.transitionIn,
                prevTailBitmap = prevTailBitmap,
                frameBufferBitmap = workBuffer,
                pixelScratch = pixelScratch,
                targetBitmap = targetBitmap
            )
        } else if (refBitmap != null) {
            val analyzed = FlImageMotionEngine.analyzeReference(refBitmap, scene.visualPrompt)
            FlImageMotionEngine.renderAnimatedFrame(
                canvas = canvas,
                outWidth = w,
                outHeight = h,
                analyzed = analyzed,
                sceneProgress = progress,
                globalSceneIndex = scene.sceneIndex,
                motionPreset = motion,
                colorGrade = colorGrade,
                colorFilter = gradeFilter,
                transitionIn = scene.transitionIn,
                prevTailBitmap = prevTailBitmap,
                frameBufferBitmap = workBuffer,
                pixelScratch = pixelScratch,
                targetBitmap = targetBitmap
            )
        } else {
            val glowPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { colorFilter = gradeFilter }
            for (i in 0 until 5) {
                val phase = progress * Math.PI * 2 + i * 1.1
                val cx = w * (0.2f + 0.15f * i) + cos(phase).toFloat() * (w * 0.06f)
                val cy = h * 0.45f + sin(phase).toFloat() * (h * 0.12f)
                val r = minOf(w, h) * (0.14f + 0.03f * i)
                glowPaint.color = palette[2]
                glowPaint.alpha = 55 + i * 15
                canvas.drawCircle(cx, cy, r, glowPaint)
            }
        }

        val vignetteStrength = if (motion == CameraMotionPreset.DEPTH_OF_FIELD) 125 else 72
        val vigPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            shader = RadialGradient(
                w / 2f, h / 2f, maxOf(w, h) * 0.65f,
                intArrayOf(Color.TRANSPARENT, Color.argb(vignetteStrength, 4, 6, 12)),
                floatArrayOf(0.55f, 1.0f),
                Shader.TileMode.CLAMP
            )
        }
        canvas.drawRect(0f, 0f, w, h, vigPaint)

        val barH = maxOf(22f, h * 0.14f)
        val scrimPaint = Paint().apply {
            color = Color.argb(130, 7, 10, 20)
        }
        canvas.drawRoundRect(RectF(w * 0.02f, h - barH - 4f, w * 0.98f, h - 4f), 8f, 8f, scrimPaint)

        val titlePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.WHITE
            textSize = (h * 0.040f).coerceIn(8f, 24f)
            isFakeBoldText = true
        }
        val subPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.rgb(34, 211, 238)
            textSize = (h * 0.028f).coerceIn(7f, 16f)
        }
        canvas.drawText("${scene.title} • ${motion.label} • ${fps}fps", w * 0.04f, h - barH * 0.56f, titlePaint)
        val engineTag = if (analyzedScene != null || refBitmap != null) {
            "FL-Tiny I2V Procedural (Non-Neural • ${colorGrade.label})"
        } else {
            "FL-Tiny Structural Synth (${colorGrade.label})"
        }
        canvas.drawText("$engineTag | Anchor ${scene.continuityAnchor}", w * 0.04f, h - barH * 0.22f, subPaint)

        if (progress < 0.18f && scene.transitionIn == "dip_to_black") {
            val tFade = 1f - (progress / 0.18f)
            val fadePaint = Paint().apply {
                color = Color.argb((tFade * 220f).toInt().coerceIn(0, 255), 4, 6, 14)
            }
            canvas.drawRect(0f, 0f, w, h, fadePaint)
        }
    }

    private fun colorGradeFilter(grade: ColorGradePreset): ColorMatrixColorFilter? {
        val m = ColorMatrix()
        when (grade) {
            ColorGradePreset.TEAL_ORANGE -> m.setScale(1.06f, 1.01f, 1.04f, 1f)
            ColorGradePreset.ANAMORPHIC_NOIR -> {
                m.setSaturation(0.55f)
                val cool = ColorMatrix().apply { setScale(0.95f, 0.98f, 1.08f, 1f) }
                m.postConcat(cool)
            }
            ColorGradePreset.GOLDEN_HOUR -> m.setScale(1.12f, 1.04f, 0.88f, 1f)
            ColorGradePreset.NATURAL -> return null
        }
        return ColorMatrixColorFilter(m)
    }

    private fun styleColors(style: String, anchor: String): IntArray {
        val hash = anchor.hashCode()
        return when {
            style.contains("Cyber", ignoreCase = true) -> intArrayOf(
                Color.rgb(11, 16, 36), Color.rgb(37, 28, 88), Color.rgb(34, 211, 238)
            )
            style.contains("Retro", ignoreCase = true) -> intArrayOf(
                Color.rgb(34, 22, 18), Color.rgb(78, 44, 28), Color.rgb(245, 158, 11)
            )
            style.contains("Anime", ignoreCase = true) -> intArrayOf(
                Color.rgb(19, 24, 54), Color.rgb(67, 56, 202), Color.rgb(244, 114, 182)
            )
            else -> intArrayOf(
                Color.rgb(11 + (hash and 15), 18, 36),
                Color.rgb(24, 38 + ((hash shr 4) and 31), 72),
                Color.rgb(99, 102, 241)
            )
        }
    }

    fun loadScaledBitmap(uriStr: String, reqW: Int, reqH: Int): Bitmap? {
        return try {
            val raw: Bitmap? = when {
                uriStr.startsWith("content://", ignoreCase = true) -> {
                    context.contentResolver.openInputStream(Uri.parse(uriStr))?.use { stream ->
                        BitmapFactory.decodeStream(stream)
                    }
                }
                uriStr.startsWith("file://", ignoreCase = true) -> {
                    val path = Uri.parse(uriStr).path
                    if (!path.isNullOrBlank() && File(path).exists()) {
                        BitmapFactory.decodeFile(path)
                    } else {
                        context.contentResolver.openInputStream(Uri.parse(uriStr))?.use { BitmapFactory.decodeStream(it) }
                    }
                }
                else -> {
                    val localFile = File(uriStr)
                    if (localFile.exists() && localFile.isFile) {
                        BitmapFactory.decodeFile(localFile.absolutePath)
                    } else {
                        context.contentResolver.openInputStream(Uri.parse(uriStr))?.use { BitmapFactory.decodeStream(it) }
                    }
                }
            }
            raw?.let { src ->
                if (src.width == reqW && src.height == reqH) src
                else cloneBitmapScaled(src, reqW, reqH).also { src.recycle() }
            }
        } catch (t: Throwable) {
            Log.w(TAG, "loadScaledBitmap failed for $uriStr: ${t.message}")
            null
        }
    }

    private fun cloneBitmapPixels(src: Bitmap): Bitmap {
        val out = Bitmap.createBitmap(src.width, src.height, Bitmap.Config.ARGB_8888)
        val px = IntArray(src.width * src.height)
        src.getPixels(px, 0, src.width, 0, 0, src.width, src.height)
        out.setPixels(px, 0, src.width, 0, 0, src.width, src.height)
        return out
    }

    private fun cloneBitmapScaled(src: Bitmap, dstW: Int, dstH: Int): Bitmap {
        val out = Bitmap.createBitmap(dstW, dstH, Bitmap.Config.ARGB_8888)
        val px = IntArray(src.width * src.height)
        src.getPixels(px, 0, src.width, 0, 0, src.width, src.height)
        val scaled = if (src.width == dstW && src.height == dstH) px else {
            FlImageMotionEngine.scalePixelsBilinear(px, src.width, src.height, dstW, dstH)
        }
        out.setPixels(scaled, 0, dstW, 0, 0, dstW, dstH)
        return out
    }
}
