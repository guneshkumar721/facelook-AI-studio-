package com.example.engine

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.media.MediaExtractor
import android.media.MediaFormat
import android.media.MediaMetadataRetriever
import android.net.Uri
import android.util.Log
import java.io.File
import java.io.FileOutputStream
import java.io.RandomAccessFile
import java.util.Locale

/**
 * Inspects real locally stored MP4 files or Android content:// URIs, extracts real frame thumbnails,
 * and produces structured validation errors when files are missing, empty, corrupted, or unsupported.
 */
object VideoMediaInspector {

    private const val TAG = "VideoMediaInspector"
    private const val MIN_MP4_BYTES = 32L

    data class VideoFileMetadata(
        val source: String,
        val isContentUri: Boolean,
        val exists: Boolean,
        val isReadable: Boolean,
        val sizeBytes: Long,
        val hasValidContainer: Boolean,
        val hasVideoTrack: Boolean,
        val hasAudioTrack: Boolean,
        val width: Int,
        val height: Int,
        val durationMs: Long,
        val codec: String,
        val errorMessage: String?
    ) {
        val isPlayable: Boolean
            get() = exists && isReadable && sizeBytes >= MIN_MP4_BYTES &&
                hasValidContainer && hasVideoTrack && errorMessage == null

        val resolutionLabel: String
            get() = if (width > 0 && height > 0) "${width}x$height" else "Unknown"
    }

    fun isContentUri(pathOrUri: String): Boolean =
        pathOrUri.startsWith("content://", ignoreCase = true)

    fun toPlaybackUri(pathOrUri: String): Uri =
        if (isContentUri(pathOrUri)) Uri.parse(pathOrUri) else Uri.fromFile(File(pathOrUri))

    fun inspectVideoSource(
        context: Context,
        pathOrUri: String?,
        fallbackDurationMs: Long = 0L,
        fallbackResolution: String = ""
    ): VideoFileMetadata {
        if (pathOrUri.isNullOrBlank()) {
            return VideoFileMetadata(
                source = "",
                isContentUri = false,
                exists = false,
                isReadable = false,
                sizeBytes = 0L,
                hasValidContainer = false,
                hasVideoTrack = false,
                hasAudioTrack = false,
                width = 0,
                height = 0,
                durationMs = 0L,
                codec = "",
                errorMessage = "No generated MP4 file is linked to this project yet."
            )
        }

        if (isContentUri(pathOrUri)) {
            return inspectContentUri(context, pathOrUri, fallbackDurationMs, fallbackResolution)
        }
        return inspectLocalFile(File(pathOrUri), fallbackDurationMs, fallbackResolution)
    }

    private fun inspectLocalFile(
        file: File,
        fallbackDurationMs: Long,
        fallbackResolution: String
    ): VideoFileMetadata {
        if (!file.exists() || !file.isFile) {
            return VideoFileMetadata(
                source = file.absolutePath,
                isContentUri = false,
                exists = false,
                isReadable = false,
                sizeBytes = 0L,
                hasValidContainer = false,
                hasVideoTrack = false,
                hasAudioTrack = false,
                width = 0,
                height = 0,
                durationMs = 0L,
                codec = "",
                errorMessage = "Video file not found on device: ${file.name}"
            )
        }
        if (!file.canRead()) {
            return VideoFileMetadata(
                source = file.absolutePath,
                isContentUri = false,
                exists = true,
                isReadable = false,
                sizeBytes = file.length(),
                hasValidContainer = false,
                hasVideoTrack = false,
                hasAudioTrack = false,
                width = 0,
                height = 0,
                durationMs = 0L,
                codec = "",
                errorMessage = "Video file cannot be read (permission denied): ${file.name}"
            )
        }
        val sizeBytes = file.length()
        if (sizeBytes < MIN_MP4_BYTES) {
            return VideoFileMetadata(
                source = file.absolutePath,
                isContentUri = false,
                exists = true,
                isReadable = true,
                sizeBytes = sizeBytes,
                hasValidContainer = false,
                hasVideoTrack = false,
                hasAudioTrack = false,
                width = 0,
                height = 0,
                durationMs = 0L,
                codec = "",
                errorMessage = "Video file is empty or truncated ($sizeBytes bytes): ${file.name}"
            )
        }

        val hasContainerAtoms = hasValidIsoBmffHeader(file)
        if (!hasContainerAtoms) {
            return VideoFileMetadata(
                source = file.absolutePath,
                isContentUri = false,
                exists = true,
                isReadable = true,
                sizeBytes = sizeBytes,
                hasValidContainer = false,
                hasVideoTrack = false,
                hasAudioTrack = false,
                width = 0,
                height = 0,
                durationMs = 0L,
                codec = "",
                errorMessage = "Corrupted or unsupported file: ${file.name} is missing ISO-BMFF MP4 atoms (ftyp/moov)."
            )
        }

        var width = 0
        var height = 0
        var durationMs = 0L
        var hasVideo = false
        var hasAudio = false
        var codec = ""

        // Primary: native Android MediaExtractor (works for MediaCodec & standard MP4s on device)
        val extractor = MediaExtractor()
        try {
            extractor.setDataSource(file.absolutePath)
            for (i in 0 until extractor.trackCount) {
                val fmt = extractor.getTrackFormat(i)
                val mime = fmt.getString(MediaFormat.KEY_MIME) ?: ""
                if (mime.startsWith("video/")) {
                    hasVideo = true
                    codec = mime
                    if (fmt.containsKey(MediaFormat.KEY_WIDTH)) {
                        width = fmt.getInteger(MediaFormat.KEY_WIDTH)
                    }
                    if (fmt.containsKey(MediaFormat.KEY_HEIGHT)) {
                        height = fmt.getInteger(MediaFormat.KEY_HEIGHT)
                    }
                    if (fmt.containsKey(MediaFormat.KEY_DURATION)) {
                        durationMs = fmt.getLong(MediaFormat.KEY_DURATION) / 1000L
                    }
                } else if (mime.startsWith("audio/")) {
                    hasAudio = true
                }
            }
        } catch (_: Throwable) {
            // Native extractor may fail in Robolectric JVM; inspect ISO-BMFF boxes below.
        } finally {
            runCatching { extractor.release() }
        }

        // Secondary: MediaMetadataRetriever
        if (!hasVideo || width <= 0 || height <= 0 || durationMs <= 0L) {
            val mmr = MediaMetadataRetriever()
            try {
                mmr.setDataSource(file.absolutePath)
                val wStr = mmr.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_WIDTH)
                val hStr = mmr.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_HEIGHT)
                val durStr = mmr.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)
                val hasVidMeta = mmr.extractMetadata(MediaMetadataRetriever.METADATA_KEY_HAS_VIDEO)
                val hasAudMeta = mmr.extractMetadata(MediaMetadataRetriever.METADATA_KEY_HAS_AUDIO)
                if (width <= 0) width = wStr?.toIntOrNull() ?: 0
                if (height <= 0) height = hStr?.toIntOrNull() ?: 0
                if (durationMs <= 0L) durationMs = durStr?.toLongOrNull() ?: 0L
                if (!hasVideo && (hasVidMeta.equals("yes", true) || (width > 0 && height > 0))) {
                    hasVideo = true
                }
                if (!hasAudio && hasAudMeta.equals("yes", true)) {
                    hasAudio = true
                }
            } catch (_: Throwable) {
            } finally {
                runCatching { mmr.release() }
            }
        }

        // Tertiary: Pure-Kotlin ISO-BMFF box parser (authoritative in Robolectric & fast header check)
        val boxInfo = StructuralMp4Codec.inspectMp4Metadata(file)
        if (boxInfo != null) {
            if (!hasVideo) hasVideo = boxInfo.hasVideoTrack
            if (!hasAudio) hasAudio = boxInfo.hasAudioTrack
            if (width <= 0) width = boxInfo.width
            if (height <= 0) height = boxInfo.height
            if (durationMs <= 0L) durationMs = boxInfo.durationMs
            if (codec.isBlank()) codec = boxInfo.codec
        }

        if (!hasVideo) {
            return VideoFileMetadata(
                source = file.absolutePath,
                isContentUri = false,
                exists = true,
                isReadable = true,
                sizeBytes = sizeBytes,
                hasValidContainer = true,
                hasVideoTrack = false,
                hasAudioTrack = hasAudio,
                width = width,
                height = height,
                durationMs = durationMs,
                codec = codec,
                errorMessage = "Unsupported or corrupted MP4: ${file.name} has no playable H.264/video track."
            )
        }

        val (finalW, finalH) = if (width > 0 && height > 0) {
            width to height
        } else {
            parseFallbackResolution(fallbackResolution)
        }
        val finalDur = if (durationMs > 0L) durationMs else fallbackDurationMs
        return VideoFileMetadata(
            source = file.absolutePath,
            isContentUri = false,
            exists = true,
            isReadable = true,
            sizeBytes = sizeBytes,
            hasValidContainer = true,
            hasVideoTrack = true,
            hasAudioTrack = hasAudio,
            width = finalW,
            height = finalH,
            durationMs = finalDur,
            codec = codec.ifBlank { "avc1" },
            errorMessage = null
        )
    }

    private fun inspectContentUri(
        context: Context,
        uriStr: String,
        fallbackDurationMs: Long,
        fallbackResolution: String
    ): VideoFileMetadata {
        val uri = Uri.parse(uriStr)
        var sizeBytes = 0L
        var readable = false
        var hasContainer = false
        try {
            context.contentResolver.openAssetFileDescriptor(uri, "r")?.use { afd ->
                sizeBytes = afd.length.coerceAtLeast(0L)
                readable = true
            }
            context.contentResolver.openInputStream(uri)?.use { stream ->
                val head = ByteArray(1024)
                val read = stream.read(head)
                readable = read >= 24
                if (sizeBytes <= 0L && read > 0) sizeBytes = read.toLong()
                if (read >= 24) {
                    val headStr = String(head, 0, minOf(64, read), Charsets.ISO_8859_1)
                    hasContainer = headStr.contains("ftyp")
                }
            }
        } catch (t: Throwable) {
            return VideoFileMetadata(
                source = uriStr,
                isContentUri = true,
                exists = false,
                isReadable = false,
                sizeBytes = 0L,
                hasValidContainer = false,
                hasVideoTrack = false,
                hasAudioTrack = false,
                width = 0,
                height = 0,
                durationMs = 0L,
                codec = "",
                errorMessage = "Unable to open content URI video: ${t.message ?: t::class.java.simpleName}"
            )
        }

        if (!readable) {
            return VideoFileMetadata(
                source = uriStr,
                isContentUri = true,
                exists = false,
                isReadable = false,
                sizeBytes = sizeBytes,
                hasValidContainer = false,
                hasVideoTrack = false,
                hasAudioTrack = false,
                width = 0,
                height = 0,
                durationMs = 0L,
                codec = "",
                errorMessage = "Video content URI is missing or unreadable."
            )
        }
        if (!hasContainer) {
            return VideoFileMetadata(
                source = uriStr,
                isContentUri = true,
                exists = true,
                isReadable = true,
                sizeBytes = sizeBytes,
                hasValidContainer = false,
                hasVideoTrack = false,
                hasAudioTrack = false,
                width = 0,
                height = 0,
                durationMs = 0L,
                codec = "",
                errorMessage = "Content URI does not point to a valid MP4 video."
            )
        }

        var width = 0
        var height = 0
        var durationMs = 0L
        var hasVideo = false
        var hasAudio = false
        var codec = ""

        val extractor = MediaExtractor()
        try {
            extractor.setDataSource(context, uri, null)
            for (i in 0 until extractor.trackCount) {
                val fmt = extractor.getTrackFormat(i)
                val mime = fmt.getString(MediaFormat.KEY_MIME) ?: ""
                if (mime.startsWith("video/")) {
                    hasVideo = true
                    codec = mime
                    if (fmt.containsKey(MediaFormat.KEY_WIDTH)) width = fmt.getInteger(MediaFormat.KEY_WIDTH)
                    if (fmt.containsKey(MediaFormat.KEY_HEIGHT)) height = fmt.getInteger(MediaFormat.KEY_HEIGHT)
                    if (fmt.containsKey(MediaFormat.KEY_DURATION)) durationMs = fmt.getLong(MediaFormat.KEY_DURATION) / 1000L
                } else if (mime.startsWith("audio/")) {
                    hasAudio = true
                }
            }
        } catch (_: Throwable) {
        } finally {
            runCatching { extractor.release() }
        }

        if (!hasVideo) {
            val mmr = MediaMetadataRetriever()
            try {
                mmr.setDataSource(context, uri)
                width = mmr.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_WIDTH)?.toIntOrNull() ?: 0
                height = mmr.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_HEIGHT)?.toIntOrNull() ?: 0
                durationMs = mmr.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)?.toLongOrNull() ?: 0L
                hasVideo = mmr.extractMetadata(MediaMetadataRetriever.METADATA_KEY_HAS_VIDEO).equals("yes", true) ||
                    (width > 0 && height > 0)
                hasAudio = mmr.extractMetadata(MediaMetadataRetriever.METADATA_KEY_HAS_AUDIO).equals("yes", true)
            } catch (_: Throwable) {
            } finally {
                runCatching { mmr.release() }
            }
        }

        if (!hasVideo) {
            return VideoFileMetadata(
                source = uriStr,
                isContentUri = true,
                exists = true,
                isReadable = true,
                sizeBytes = sizeBytes,
                hasValidContainer = true,
                hasVideoTrack = false,
                hasAudioTrack = hasAudio,
                width = 0,
                height = 0,
                durationMs = 0L,
                codec = "",
                errorMessage = "Selected content URI contains no playable video track."
            )
        }

        val (finalW, finalH) = if (width > 0 && height > 0) width to height else parseFallbackResolution(fallbackResolution)
        return VideoFileMetadata(
            source = uriStr,
            isContentUri = true,
            exists = true,
            isReadable = true,
            sizeBytes = sizeBytes,
            hasValidContainer = true,
            hasVideoTrack = true,
            hasAudioTrack = hasAudio,
            width = finalW,
            height = finalH,
            durationMs = if (durationMs > 0L) durationMs else fallbackDurationMs,
            codec = codec.ifBlank { "video/avc" },
            errorMessage = null
        )
    }

    private fun hasValidIsoBmffHeader(file: File): Boolean {
        return runCatching {
            val scanLen = minOf(file.length(), 1024L * 1024L).toInt()
            val bytes = ByteArray(scanLen)
            RandomAccessFile(file, "r").use { raf ->
                raf.readFully(bytes)
            }
            val headStr = String(bytes, 0, minOf(64, scanLen), Charsets.ISO_8859_1)
            val fullStr = String(bytes, Charsets.ISO_8859_1)
            val hasTailMoov = if (file.length() > scanLen) {
                val tailLen = minOf(file.length(), 512L * 1024L).toInt()
                val tailBytes = ByteArray(tailLen)
                RandomAccessFile(file, "r").use { raf ->
                    raf.seek(file.length() - tailLen)
                    raf.readFully(tailBytes)
                }
                String(tailBytes, Charsets.ISO_8859_1).contains("moov")
            } else {
                false
            }
            headStr.contains("ftyp") && (fullStr.contains("moov") || hasTailMoov)
        }.getOrDefault(false)
    }

    /**
     * Extracts and caches a real frame thumbnail from a valid MP4 file/URI.
     * Never mutates or deletes the source MP4 file.
     */
    fun extractVideoThumbnail(
        context: Context,
        projectId: String,
        pathOrUri: String?,
        sourceModifiedMs: Long = 0L
    ): Bitmap? {
        if (pathOrUri.isNullOrBlank()) return null
        val thumbDir = File(context.cacheDir, "thumbs").apply { mkdirs() }
        val thumbFile = File(thumbDir, "${projectId}_${sourceModifiedMs}.jpg")
        if (thumbFile.exists() && thumbFile.length() > 128L) {
            BitmapFactory.decodeFile(thumbFile.absolutePath)?.let { return it }
        }

        val mmr = MediaMetadataRetriever()
        return try {
            if (isContentUri(pathOrUri)) {
                mmr.setDataSource(context, Uri.parse(pathOrUri))
            } else {
                val f = File(pathOrUri)
                if (!f.exists() || f.length() < MIN_MP4_BYTES) return null
                mmr.setDataSource(f.absolutePath)
            }
            val durMs = mmr.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)?.toLongOrNull() ?: 0L
            val targetUs = if (durMs > 1500L) (durMs * 1000L) / 3L else 0L
            val rawFrame = mmr.getFrameAtTime(targetUs, MediaMetadataRetriever.OPTION_CLOSEST_SYNC)
                ?: mmr.getFrameAtTime(0L, MediaMetadataRetriever.OPTION_CLOSEST_SYNC)
                ?: return null

            val maxSide = 480
            val scaled = if (rawFrame.width > maxSide || rawFrame.height > maxSide) {
                val ratio = minOf(maxSide.toFloat() / rawFrame.width, maxSide.toFloat() / rawFrame.height)
                val sw = (rawFrame.width * ratio).toInt().coerceAtLeast(16)
                val sh = (rawFrame.height * ratio).toInt().coerceAtLeast(16)
                Bitmap.createScaledBitmap(rawFrame, sw, sh, true).also {
                    if (it !== rawFrame) rawFrame.recycle()
                }
            } else {
                rawFrame
            }

            runCatching {
                FileOutputStream(thumbFile).use { fos ->
                    scaled.compress(Bitmap.CompressFormat.JPEG, 85, fos)
                }
            }
            scaled
        } catch (t: Throwable) {
            Log.d(TAG, "Thumbnail extraction unavailable for $projectId: ${t.message}")
            null
        } finally {
            runCatching { mmr.release() }
        }
    }

    private fun parseFallbackResolution(label: String): Pair<Int, Int> {
        val m = Regex("(\\d{2,4})\\s*[xX]\\s*(\\d{2,4})").find(label)
        if (m != null) {
            val w = m.groupValues[1].toIntOrNull() ?: 0
            val h = m.groupValues[2].toIntOrNull() ?: 0
            if (w > 0 && h > 0) return w to h
        }
        return 0 to 0
    }

    fun formatPlaybackTime(ms: Long): String {
        val totalSec = (ms.coerceAtLeast(0L) / 1000L)
        val hours = totalSec / 3600L
        val minutes = (totalSec % 3600L) / 60L
        val seconds = totalSec % 60L
        return if (hours > 0L) {
            String.format(Locale.US, "%d:%02d:%02d", hours, minutes, seconds)
        } else {
            String.format(Locale.US, "%02d:%02d", minutes, seconds)
        }
    }

    fun formatFileSize(bytes: Long): String {
        if (bytes <= 0L) return "0 B"
        return when {
            bytes < 1024L -> "$bytes B"
            bytes < 1024L * 1024L -> String.format(Locale.US, "%.1f KB", bytes / 1024f)
            bytes < 1024L * 1024L * 1024L -> String.format(Locale.US, "%.2f MB", bytes / (1024f * 1024f))
            else -> String.format(Locale.US, "%.2f GB", bytes / (1024f * 1024f * 1024f))
        }
    }
}
