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
import com.example.data.model.VisualStylePreset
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
        onVerificationSamplesReady: ((List<Bitmap>) -> Unit)? = null,
        cast: List<FlDirectorEngine.CastMember>? = null,
        sceneDirection: FlDirectorEngine.SceneDirection? = null,
        speechEnvelope: FloatArray? = null,
        sceneStartOffsetSec: Float = 0f
    ): File = withContext(Dispatchers.Default) {
        if (VisualStylePreset.requiresPhotorealisticBackend(visualStyle, scene.visualPrompt)) {
            throw IllegalStateException(
                "Blocked FL-Tiny 2.5D procedural cartoon fallback: '$visualStyle' requires a trained photorealistic GPU video-diffusion backend. " +
                    "FlCharacterStageRenderer will never substitute cartoon actors for live-action Bollywood cinema."
            )
        }
        outputClipFile.parentFile?.mkdirs()
        if (outputClipFile.exists()) outputClipFile.delete()

        val safeFps = fps.coerceIn(12, 60)
        val colorGrade = ColorGradePreset.fromId(colorGradeId)
        val refBitmap = referenceImageUri?.takeIf { it.isNotBlank() }?.let { uriStr ->
            loadScaledBitmap(uriStr, width, height)
                ?: throw IllegalStateException("Failed to load reference image for Image-to-Video synthesis: $uriStr")
        }
        val analyzedScene = refBitmap?.let { FlImageMotionEngine.analyzeReference(it, scene.visualPrompt) }
        val (resolvedCast, resolvedDirection) = if (cast != null && sceneDirection != null) {
            cast to sceneDirection
        } else {
            FlDirectorEngine.fallbackDirectionForScene(scene, visualStyle)
        }
        val collectedSamples = mutableListOf<Bitmap>()
        var latestTailBitmap: Bitmap? = null
        val errors = mutableListOf<String>()

        Log.i(
            TAG,
            "FL-Tiny ${if (analyzedScene != null) "I2V Spatio-Temporal" else "2.5D Character Cinema"} synth starting scene ${scene.sceneIndex + 1} (${scene.id}) " +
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
                cast = resolvedCast,
                direction = resolvedDirection,
                speechEnvelope = speechEnvelope,
                sceneStartOffsetSec = sceneStartOffsetSec,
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
                    cast = resolvedCast,
                    direction = resolvedDirection,
                    speechEnvelope = speechEnvelope,
                    sceneStartOffsetSec = sceneStartOffsetSec,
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
            runCatching {
                val engine = com.example.engine.compute.MobileComputeCoordinator.instance
                if (engine != null && engine.profile.value.autoComputeEnabled && !engine.profile.value.safeModeEnabled) {
                    kotlinx.coroutines.runBlocking {
                        engine.enhanceFrameCooperativelyIfEnabled(tail)
                    }
                }
            }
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
        audioWavFile: File? = null,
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

        val hasWavAudio = audioWavFile != null && audioWavFile.exists() && audioWavFile.length() > 44L
        val videoTarget = if (hasWavAudio) {
            File(outputMp4File.parentFile, "${outputMp4File.nameWithoutExtension}_video_only.mp4")
        } else {
            outputMp4File
        }
        if (videoTarget.exists()) videoTarget.delete()

        Log.i(TAG, "Assembling ${sceneClipFiles.size} scene clips into ${outputMp4File.name} (hasWavAudio=$hasWavAudio)")

        if (sceneClipFiles.size == 1) {
            sceneClipFiles.first().copyTo(videoTarget, overwrite = true)
            onProgress(if (hasWavAudio) 0.8f else 1f)
        } else {
            var mediaMuxerError: Throwable? = null
            val muxedViaAndroid = try {
                assembleViaMediaMuxer(sceneClipFiles, videoTarget, fps) { p ->
                    onProgress(if (hasWavAudio) p * 0.8f else p)
                }
            } catch (t: Throwable) {
                mediaMuxerError = t
                Log.w(TAG, "Android MediaMuxer assembly failed (${t::class.java.simpleName}: ${t.message}); trying StructuralMp4Codec concat", t)
                false
            }

            if (!muxedViaAndroid) {
                if (videoTarget.exists()) videoTarget.delete()
                val fallbackOk = StructuralMp4Codec.concatenateMp4s(sceneClipFiles, videoTarget)
                if (!fallbackOk) {
                    val reason = mediaMuxerError?.let { "${it::class.java.simpleName}: ${it.message}" }
                        ?: "incompatible clip containers"
                    val msg = "Final MP4 assembly failed across MediaMuxer and structural fallback ($reason)."
                    Log.e(TAG, msg)
                    throw IllegalStateException(msg, mediaMuxerError)
                }
                onProgress(if (hasWavAudio) 0.8f else 1f)
            }
        }

        if (audioWavFile != null && hasWavAudio) {
            try {
                val aacMuxOk = try {
                    muxVideoAndWavAudioAndroid(videoTarget, audioWavFile, outputMp4File)
                } catch (t: Throwable) {
                    Log.w(TAG, "Android MediaCodec AAC mux failed (${t::class.java.simpleName}: ${t.message}); trying StructuralMp4Codec PCM mux", t)
                    false
                }
                if (!aacMuxOk) {
                    if (outputMp4File.exists()) outputMp4File.delete()
                    val structOk = StructuralMp4Codec.addPcmAudioTrackToMp4(videoTarget, audioWavFile, outputMp4File)
                    if (!structOk) {
                        Log.w(TAG, "Structural PCM audio mux returned false; keeping video-only MP4.")
                        videoTarget.copyTo(outputMp4File, overwrite = true)
                    }
                }
            } finally {
                if (videoTarget != outputMp4File && videoTarget.exists()) {
                    videoTarget.delete()
                }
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

    private fun muxVideoAndWavAudioAndroid(
        videoOnlyMp4: File,
        wavFile: File,
        outputMp4: File
    ): Boolean {
        val wavBytes = wavFile.readBytes()
        if (wavBytes.size <= 44) return false
        val header = java.nio.ByteBuffer.wrap(wavBytes, 0, 44).order(java.nio.ByteOrder.LITTLE_ENDIAN)
        if (String(wavBytes, 0, 4, Charsets.US_ASCII) != "RIFF") return false
        val channels = (header.getShort(22).toInt() and 0xFFFF).coerceAtLeast(1)
        val sampleRate = header.getInt(24).coerceAtLeast(8000)
        val pcmStart = 44
        val pcmLen = wavBytes.size - pcmStart

        val extractor = MediaExtractor()
        var muxer: MediaMuxer? = null
        var aacCodec: MediaCodec? = null
        var muxerStarted = false

        try {
            extractor.setDataSource(videoOnlyMp4.absolutePath)
            var srcVideoTrack = -1
            var videoFormat: MediaFormat? = null
            for (t in 0 until extractor.trackCount) {
                val fmt = extractor.getTrackFormat(t)
                if ((fmt.getString(MediaFormat.KEY_MIME) ?: "").startsWith("video/")) {
                    srcVideoTrack = t
                    videoFormat = fmt
                    break
                }
            }
            if (srcVideoTrack < 0 || videoFormat == null) return false

            val audioFormat = MediaFormat.createAudioFormat(MediaFormat.MIMETYPE_AUDIO_AAC, sampleRate, channels).apply {
                setInteger(MediaFormat.KEY_AAC_PROFILE, MediaCodecInfo.CodecProfileLevel.AACObjectLC)
                setInteger(MediaFormat.KEY_BIT_RATE, 96_000)
                setInteger(MediaFormat.KEY_MAX_INPUT_SIZE, 16_384)
            }
            aacCodec = MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_AUDIO_AAC)
            aacCodec.configure(audioFormat, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
            aacCodec.start()

            muxer = MediaMuxer(outputMp4.absolutePath, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)
            val outVideoTrack = muxer.addTrack(videoFormat)
            var outAudioTrack = -1

            // Wait for AAC encoder output format before starting muxer
            val audioSamples = ArrayList<Pair<ByteArray, MediaCodec.BufferInfo>>()
            val encInfo = MediaCodec.BufferInfo()
            var offset = pcmStart
            var totalSamplesProcessed = 0L
            val bytesPerFrame = channels * 2
            var inputDone = false
            var outputDone = false
            var actualAudioFormat: MediaFormat? = null
            var pollRetries = 0

            while (!outputDone && pollRetries < 1500) {
                if (!inputDone) {
                    val inIdx = aacCodec.dequeueInputBuffer(5_000L)
                    if (inIdx >= 0) {
                        val inBuf = aacCodec.getInputBuffer(inIdx)
                        val chunk = minOf(inBuf?.remaining() ?: 4096, wavBytes.size - offset).let { it - (it % bytesPerFrame) }
                        if (chunk > 0 && inBuf != null) {
                            inBuf.clear()
                            inBuf.put(wavBytes, offset, chunk)
                            val ptsUs = (totalSamplesProcessed * 1_000_000L) / sampleRate.toLong()
                            aacCodec.queueInputBuffer(inIdx, 0, chunk, ptsUs, 0)
                            offset += chunk
                            totalSamplesProcessed += (chunk / bytesPerFrame)
                        } else {
                            val ptsUs = (totalSamplesProcessed * 1_000_000L) / sampleRate.toLong()
                            aacCodec.queueInputBuffer(inIdx, 0, 0, ptsUs, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                            inputDone = true
                        }
                    }
                }

                val outIdx = aacCodec.dequeueOutputBuffer(encInfo, 5_000L)
                when {
                    outIdx == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                        actualAudioFormat = aacCodec.outputFormat
                    }
                    outIdx == MediaCodec.INFO_TRY_AGAIN_LATER -> {
                        if (inputDone) pollRetries++
                    }
                    outIdx >= 0 -> {
                        val outBuf = aacCodec.getOutputBuffer(outIdx)
                        if (outBuf != null && encInfo.size > 0 && (encInfo.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG) == 0) {
                            val copy = ByteArray(encInfo.size)
                            outBuf.position(encInfo.offset)
                            outBuf.get(copy, 0, encInfo.size)
                            val infoCopy = MediaCodec.BufferInfo().apply {
                                set(0, copy.size, encInfo.presentationTimeUs, encInfo.flags)
                            }
                            audioSamples.add(copy to infoCopy)
                        }
                        aacCodec.releaseOutputBuffer(outIdx, false)
                        if ((encInfo.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) {
                            outputDone = true
                        }
                    }
                }
            }

            if (actualAudioFormat == null || audioSamples.isEmpty() || pcmLen <= 0) return false
            outAudioTrack = muxer.addTrack(actualAudioFormat)
            muxer.start()
            muxerStarted = true

            // Write video track samples
            extractor.selectTrack(srcVideoTrack)
            val vBuf = ByteBuffer.allocateDirect(512 * 1024)
            val vInfo = MediaCodec.BufferInfo()
            while (true) {
                vBuf.clear()
                val sz = extractor.readSampleData(vBuf, 0)
                if (sz < 0) break
                vInfo.offset = 0
                vInfo.size = sz
                vInfo.presentationTimeUs = extractor.sampleTime.coerceAtLeast(0L)
                @Suppress("DEPRECATION")
                vInfo.flags = extractor.sampleFlags
                muxer.writeSampleData(outVideoTrack, vBuf, vInfo)
                extractor.advance()
            }

            // Write encoded AAC samples
            for ((bytes, info) in audioSamples) {
                muxer.writeSampleData(outAudioTrack, ByteBuffer.wrap(bytes), info)
            }
            return outputMp4.exists() && outputMp4.length() > 64L && hasIsoBmffAtoms(outputMp4)
        } finally {
            runCatching { extractor.release() }
            runCatching { aacCodec?.stop() }
            runCatching { aacCodec?.release() }
            if (muxer != null) {
                if (muxerStarted) runCatching { muxer.stop() }
                runCatching { muxer.release() }
            }
        }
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
        cast: List<FlDirectorEngine.CastMember>,
        direction: FlDirectorEngine.SceneDirection,
        speechEnvelope: FloatArray?,
        sceneStartOffsetSec: Float,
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

        // Tier 1: ByteBuffer YUV420 input FIRST for exact deterministic presentation timestamps (avoids Surface wall-clock compression)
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
                        cast = cast,
                        direction = direction,
                        speechEnvelope = speechEnvelope,
                        sceneStartOffsetSec = sceneStartOffsetSec,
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

        // Tier 2: Surface input with explicit deterministic PTS rewrite in drainEncoder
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
                        prevTailBitmap = prevSceneTailBitmapOrNull(prevTailBitmap),
                        cast = cast,
                        direction = direction,
                        speechEnvelope = speechEnvelope,
                        sceneStartOffsetSec = sceneStartOffsetSec,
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

        return false
    }

    private fun prevSceneTailBitmapOrNull(bmp: Bitmap?): Bitmap? = bmp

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
        cast: List<FlDirectorEngine.CastMember>,
        direction: FlDirectorEngine.SceneDirection,
        speechEnvelope: FloatArray?,
        sceneStartOffsetSec: Float,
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
                    pixelScratch = scratch,
                    cast = cast,
                    direction = direction,
                    speechEnvelope = speechEnvelope,
                    sceneStartOffsetSec = sceneStartOffsetSec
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
                        targetBitmap = mirrorBmp,
                        cast = cast,
                        direction = direction,
                        speechEnvelope = speechEnvelope,
                        sceneStartOffsetSec = sceneStartOffsetSec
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
        cast: List<FlDirectorEngine.CastMember>,
        direction: FlDirectorEngine.SceneDirection,
        speechEnvelope: FloatArray?,
        sceneStartOffsetSec: Float,
        collectedSamples: MutableList<Bitmap>,
        onTailCaptured: (Bitmap) -> Unit,
        outFile: File
    ) {
        val totalFrames = (scene.durationSec.coerceIn(2, 20) * fps).coerceAtLeast(12)
        val bitrate = (width * height * 4).coerceIn(300_000, 2_500_000)
        val frameDurationUs = 1_000_000L / fps.toLong()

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
        var writtenSamples = 0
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
                        pixelScratch = scratch,
                        cast = cast,
                        direction = direction,
                        speechEnvelope = speechEnvelope,
                        sceneStartOffsetSec = sceneStartOffsetSec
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
                        targetBitmap = sampleBmp,
                        cast = cast,
                        direction = direction,
                        speechEnvelope = speechEnvelope,
                        sceneStartOffsetSec = sceneStartOffsetSec
                    )
                    if (frameIdx % sampleStep == 0 && collectedSamples.size < 6) {
                        collectedSamples.add(I2vMotionValidator.downscaleSample(sampleBmp))
                    }
                    if (frameIdx == totalFrames - 1) {
                        onTailCaptured(cloneBitmapPixels(sampleBmp))
                    }
                }

                writtenSamples = drainEncoder(
                    codec = codec,
                    muxer = muxer,
                    bufferInfo = bufferInfo,
                    endOfStream = false,
                    frameDurationUs = frameDurationUs,
                    initialSampleCount = writtenSamples,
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
                frameDurationUs = frameDurationUs,
                initialSampleCount = writtenSamples,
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
        cast: List<FlDirectorEngine.CastMember>,
        direction: FlDirectorEngine.SceneDirection,
        speechEnvelope: FloatArray?,
        sceneStartOffsetSec: Float,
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
        var writtenSamples = 0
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
                    targetBitmap = bitmap,
                    cast = cast,
                    direction = direction,
                    speechEnvelope = speechEnvelope,
                    sceneStartOffsetSec = sceneStartOffsetSec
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

                writtenSamples = drainEncoder(
                    codec = codec,
                    muxer = muxer,
                    bufferInfo = bufferInfo,
                    endOfStream = false,
                    frameDurationUs = frameDurationUs,
                    initialSampleCount = writtenSamples,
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
                frameDurationUs = frameDurationUs,
                initialSampleCount = writtenSamples,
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
        frameDurationUs: Long = 0L,
        initialSampleCount: Int = 0,
        trackIndexRef: (Int) -> Int,
        muxerStarted: () -> Boolean
    ): Int {
        var sampleIdx = initialSampleCount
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
                            if (frameDurationUs > 0L) {
                                bufferInfo.presentationTimeUs = sampleIdx.toLong() * frameDurationUs
                            }
                            encodedData.position(bufferInfo.offset)
                            encodedData.limit(bufferInfo.offset + bufferInfo.size)
                            muxer.writeSampleData(trackIndexRef(-1), encodedData, bufferInfo)
                            sampleIdx++
                        }
                    }
                    codec.releaseOutputBuffer(outIndex, false)
                    if ((bufferInfo.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) break
                }
            }
        }
        return sampleIdx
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
        targetBitmap: Bitmap? = null,
        cast: List<FlDirectorEngine.CastMember>? = null,
        direction: FlDirectorEngine.SceneDirection? = null,
        speechEnvelope: FloatArray? = null,
        sceneStartOffsetSec: Float = 0f
    ) {
        val gradeFilter = colorGradeFilter(colorGrade)
        if (analyzedScene != null || refBitmap != null) {
            val bgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                shader = LinearGradient(
                    0f, 0f, w, h,
                    palette[0], palette[1], Shader.TileMode.CLAMP
                )
            }
            canvas.drawRect(0f, 0f, w, h, bgPaint)

            val resolvedAnalyzed = analyzedScene ?: FlImageMotionEngine.analyzeReference(refBitmap!!, scene.visualPrompt)
            FlImageMotionEngine.renderAnimatedFrame(
                canvas = canvas,
                outWidth = w,
                outHeight = h,
                analyzed = resolvedAnalyzed,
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
        } else {
            val (effCast, effDir) = if (cast != null && direction != null) {
                cast to direction
            } else {
                FlDirectorEngine.fallbackDirectionForScene(scene, "")
            }
            FlCharacterStageRenderer.renderSceneFrame(
                canvas = canvas,
                w = w,
                h = h,
                progress = progress,
                sceneIndex = scene.sceneIndex,
                cast = effCast,
                direction = effDir,
                motionPreset = motion,
                colorGrade = colorGrade,
                colorFilter = gradeFilter,
                speechEnvelope = speechEnvelope,
                sceneStartOffsetSec = sceneStartOffsetSec
            )
        }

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
