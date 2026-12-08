package com.example.engine

import android.graphics.Bitmap
import android.graphics.Canvas
import android.util.Log
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.FileOutputStream
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Pure-Kotlin ISO-BMFF + H.264 Baseline (I_PCM) structural MP4 writer & container tools.
 *
 * Used strictly as an honest on-device safety net when Android's hardware/software MediaCodec
 * or MediaMuxer HAL fails or is unavailable (e.g., broken vendor codec HAL or JVM test hosts).
 * Produces compliant ISO-BMFF (`ftyp` + `moov` + `mdat`) files with an `avc1` H.264 video track.
 */
object StructuralMp4Codec {

    private const val TAG = "StructuralMp4Codec"
    private const val TIMESCALE = 1000

    data class Mp4ContainerInfo(
        val width: Int,
        val height: Int,
        val durationMs: Long,
        val frameCount: Int,
        val hasVideoTrack: Boolean,
        val codec: String,
        val hasAudioTrack: Boolean = false,
        val audioDurationMs: Long = 0L
    )

    private class BitWriter {
        private val out = ByteArrayOutputStream()
        private var currentByte = 0
        private var bitCount = 0

        fun writeBit(bit: Int) {
            currentByte = (currentByte shl 1) or (bit and 1)
            bitCount++
            if (bitCount == 8) {
                out.write(currentByte)
                currentByte = 0
                bitCount = 0
            }
        }

        fun writeBits(value: Int, bits: Int) {
            for (i in bits - 1 downTo 0) {
                writeBit((value ushr i) and 1)
            }
        }

        fun writeUE(value: Int) {
            val codeNum = value + 1
            val bits = 32 - Integer.numberOfLeadingZeros(codeNum)
            for (i in 0 until bits - 1) {
                writeBit(0)
            }
            writeBits(codeNum, bits)
        }

        fun writeSE(value: Int) {
            val mapped = if (value <= 0) -2 * value else 2 * value - 1
            writeUE(mapped)
        }

        fun alignToByte() {
            while (bitCount != 0) {
                writeBit(0)
            }
        }

        fun writeByteAligned(b: Int) {
            if (bitCount != 0) alignToByte()
            out.write(b and 0xFF)
        }

        fun writeTrailingBits() {
            writeBit(1)
            alignToByte()
        }

        fun toByteArray(): ByteArray {
            if (bitCount != 0) alignToByte()
            return out.toByteArray()
        }
    }

    fun writeMp4FromFrameDrawer(
        outFile: File,
        width: Int,
        height: Int,
        durationSec: Int,
        frameCount: Int,
        drawFrame: (frameIdx: Int, totalFrames: Int, canvas: Canvas) -> Unit
    ) {
        val alignedW = (width / 16).coerceAtLeast(4) * 16
        val alignedH = (height / 16).coerceAtLeast(4) * 16
        val safeFrames = frameCount.coerceAtLeast(2)
        val safeDurMs = (durationSec.coerceAtLeast(1) * 1000L)
        val frameDurMs = (safeDurMs / safeFrames).coerceAtLeast(1L).toInt()

        val sps = buildSpsNal(alignedW, alignedH)
        val pps = buildPpsNal()
        val avcC = buildAvcC(sps, pps)

        val bitmap = Bitmap.createBitmap(alignedW, alignedH, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(bitmap)
        val pixels = IntArray(alignedW * alignedH)
        val samples = ArrayList<ByteArray>(safeFrames)

        try {
            for (i in 0 until safeFrames) {
                drawFrame(i, safeFrames, canvas)
                bitmap.getPixels(pixels, 0, alignedW, 0, 0, alignedW, alignedH)
                val nal = encodeIdrIPcmNal(pixels, alignedW, alignedH, idrPicId = i)
                val avccSample = ByteArray(4 + nal.size)
                ByteBuffer.wrap(avccSample).order(ByteOrder.BIG_ENDIAN).putInt(nal.size)
                System.arraycopy(nal, 0, avccSample, 4, nal.size)
                samples.add(avccSample)
            }
        } finally {
            bitmap.recycle()
        }

        val sampleDurations = IntArray(samples.size) { frameDurMs }
        // Adjust last sample duration so total duration matches durationSec * 1000 exactly
        val assigned = frameDurMs.toLong() * (samples.size - 1)
        sampleDurations[samples.lastIndex] = (safeDurMs - assigned).coerceAtLeast(1L).toInt()

        writeSingleTrackMp4(
            outFile = outFile,
            width = alignedW,
            height = alignedH,
            avcC = avcC,
            samples = samples,
            sampleDurations = sampleDurations
        )
        Log.i(TAG, "Wrote structural H.264 MP4 ${outFile.name}: ${alignedW}x$alignedH, ${samples.size} frames, ${outFile.length()} bytes")
    }

    fun concatenateMp4s(clipFiles: List<File>, outputMp4File: File): Boolean {
        if (clipFiles.isEmpty()) return false
        outputMp4File.parentFile?.mkdirs()
        if (outputMp4File.exists()) outputMp4File.delete()

        var targetW = 0
        var targetH = 0
        var targetAvcC: ByteArray? = null
        val allSamples = ArrayList<ByteArray>()
        val allDurationsMs = ArrayList<Int>()

        for (clip in clipFiles) {
            val parsed = parseSingleTrackMp4(clip) ?: return false
            if (targetAvcC == null) {
                targetW = parsed.width
                targetH = parsed.height
                targetAvcC = parsed.avcC
            } else if (parsed.width != targetW || parsed.height != targetH) {
                Log.w(TAG, "Clip resolution mismatch during fallback concat (${parsed.width}x${parsed.height} vs ${targetW}x$targetH)")
                return false
            }
            allSamples.addAll(parsed.samples)
            allDurationsMs.addAll(parsed.sampleDurationsMs)
        }

        val avcC = targetAvcC ?: return false
        if (allSamples.isEmpty()) return false

        writeSingleTrackMp4(
            outFile = outputMp4File,
            width = targetW,
            height = targetH,
            avcC = avcC,
            samples = allSamples,
            sampleDurations = allDurationsMs.toIntArray()
        )
        Log.i(TAG, "Concatenated ${clipFiles.size} clips -> ${outputMp4File.name} (${allSamples.size} frames, ${outputMp4File.length()} bytes)")
        return true
    }

    fun addPcmAudioTrackToMp4(
        videoMp4File: File,
        wavFile: File,
        outputMp4File: File
    ): Boolean {
        val parsedVideo = parseSingleTrackMp4(videoMp4File) ?: return false
        val parsedWav = parsePcm16MonoWav(wavFile) ?: return false
        if (parsedVideo.samples.isEmpty() || parsedWav.pcmLeBytes.isEmpty()) return false

        writeDualTrackMp4(
            outFile = outputMp4File,
            width = parsedVideo.width,
            height = parsedVideo.height,
            avcC = parsedVideo.avcC,
            videoSamples = parsedVideo.samples,
            videoSampleDurationsMs = parsedVideo.sampleDurationsMs.toIntArray(),
            audioSampleRate = parsedWav.sampleRate,
            audioPcmLeBytes = parsedWav.pcmLeBytes
        )
        Log.i(
            TAG,
            "Muxed structural AVC + PCM(sowt) audio -> ${outputMp4File.name} " +
                "(${parsedVideo.samples.size} video frames, ${parsedWav.sampleCount} audio samples @ ${parsedWav.sampleRate}Hz)"
        )
        return outputMp4File.exists() && outputMp4File.length() > 64L
    }

    fun inspectMp4Metadata(file: File): Mp4ContainerInfo? {
        if (!file.exists() || file.length() < 32L) return null
        return runCatching {
            val data = file.readBytes()
            val boxes = parseBoxes(data, 0, data.size)
            val moov = boxes.firstOrNull { it.type == "moov" } ?: return@runCatching null
            val moovBoxes = parseBoxes(data, moov.contentStart, moov.end)
            val traks = moovBoxes.filter { it.type == "trak" }
            if (traks.isEmpty()) return@runCatching null

            var width = 0
            var height = 0
            var hasVideo = false
            var codecName = "avc1"
            var videoDurationMs = 0L
            var frameCount = 0

            var hasAudio = false
            var audioDurationMs = 0L

            for (trak in traks) {
                val trakBoxes = parseBoxes(data, trak.contentStart, trak.end)
                val mdia = trakBoxes.firstOrNull { it.type == "mdia" } ?: continue
                val mdiaBoxes = parseBoxes(data, mdia.contentStart, mdia.end)

                var timescale = TIMESCALE
                var durationUnits = 0L
                mdiaBoxes.firstOrNull { it.type == "mdhd" }?.let { mdhd ->
                    val bb = ByteBuffer.wrap(data, mdhd.contentStart, mdhd.end - mdhd.contentStart).order(ByteOrder.BIG_ENDIAN)
                    val version = bb.get().toInt() and 0xFF
                    bb.position(bb.position() + 3)
                    if (version == 1) {
                        bb.long; bb.long
                        timescale = bb.int.coerceAtLeast(1)
                        durationUnits = bb.long
                    } else {
                        bb.int; bb.int
                        timescale = bb.int.coerceAtLeast(1)
                        durationUnits = bb.int.toLong() and 0xFFFFFFFFL
                    }
                }
                val trackDurMs = if (timescale > 0) (durationUnits * 1000L) / timescale else 0L

                val handlerType = mdiaBoxes.firstOrNull { it.type == "hdlr" }?.let { hdlr ->
                    if (hdlr.contentStart + 12 <= hdlr.end) {
                        String(data, hdlr.contentStart + 8, 4, Charsets.US_ASCII)
                    } else ""
                } ?: ""

                val minf = mdiaBoxes.firstOrNull { it.type == "minf" } ?: continue
                val minfBoxes = parseBoxes(data, minf.contentStart, minf.end)
                val stbl = minfBoxes.firstOrNull { it.type == "stbl" } ?: continue
                val stblBoxes = parseBoxes(data, stbl.contentStart, stbl.end)

                var entryCodec = ""
                var entryW = 0
                var entryH = 0
                stblBoxes.firstOrNull { it.type == "stsd" }?.let { stsd ->
                    val entriesStart = stsd.contentStart + 8
                    if (entriesStart < stsd.end) {
                        val sampleEntries = parseBoxes(data, entriesStart, stsd.end)
                        val entry = sampleEntries.firstOrNull()
                        if (entry != null) {
                            entryCodec = entry.type
                            if (entryCodec in setOf("avc1", "avc3", "hvc1", "hev1", "mp4v") &&
                                entry.contentStart + 30 <= entry.end
                            ) {
                                val bb = ByteBuffer.wrap(data, entry.contentStart + 24, 4).order(ByteOrder.BIG_ENDIAN)
                                entryW = bb.short.toInt() and 0xFFFF
                                entryH = bb.short.toInt() and 0xFFFF
                            }
                        }
                    }
                }

                var sampleCnt = 0
                stblBoxes.firstOrNull { it.type == "stsz" }?.let { stsz ->
                    if (stsz.contentStart + 12 <= stsz.end) {
                        val bb = ByteBuffer.wrap(data, stsz.contentStart + 8, 4).order(ByteOrder.BIG_ENDIAN)
                        sampleCnt = bb.int.coerceAtLeast(0)
                    }
                }

                val isVide = handlerType == "vide" || entryCodec in setOf("avc1", "avc3", "hvc1", "hev1", "mp4v")
                val isSoun = handlerType == "soun" || entryCodec in setOf("mp4a", "sowt", "twos", "lpcm")
                if (isVide && !hasVideo) {
                    hasVideo = true
                    codecName = entryCodec.ifBlank { "avc1" }
                    width = entryW
                    height = entryH
                    videoDurationMs = trackDurMs
                    frameCount = sampleCnt
                } else if (isSoun && !hasAudio) {
                    hasAudio = true
                    audioDurationMs = trackDurMs
                }
            }

            Mp4ContainerInfo(
                width = width,
                height = height,
                durationMs = videoDurationMs,
                frameCount = frameCount,
                hasVideoTrack = hasVideo,
                codec = codecName,
                hasAudioTrack = hasAudio,
                audioDurationMs = audioDurationMs
            )
        }.getOrNull()
    }

    private fun buildSpsNal(width: Int, height: Int): ByteArray {
        val mbW = (width / 16).coerceAtLeast(1)
        val mbH = (height / 16).coerceAtLeast(1)
        val bw = BitWriter()
        bw.writeBits(66, 8) // profile_idc = Baseline
        bw.writeBits(0xC0, 8) // constraint_set0=1, set1=1
        bw.writeBits(30, 8) // level_idc = 3.0
        bw.writeUE(0) // seq_parameter_set_id
        bw.writeUE(0) // log2_max_frame_num_minus4
        bw.writeUE(0) // pic_order_cnt_type
        bw.writeUE(0) // log2_max_pic_order_cnt_lsb_minus4
        bw.writeUE(1) // max_num_ref_frames
        bw.writeBit(0) // gaps_in_frame_num_value_allowed_flag
        bw.writeUE(mbW - 1)
        bw.writeUE(mbH - 1)
        bw.writeBit(1) // frame_mbs_only_flag
        bw.writeBit(1) // direct_8x8_inference_flag
        bw.writeBit(0) // frame_cropping_flag
        bw.writeBit(0) // vui_parameters_present_flag
        bw.writeTrailingBits()
        return wrapNal(nalHeader = 0x67, rbsp = bw.toByteArray())
    }

    private fun buildPpsNal(): ByteArray {
        val bw = BitWriter()
        bw.writeUE(0) // pic_parameter_set_id
        bw.writeUE(0) // seq_parameter_set_id
        bw.writeBit(0) // entropy_coding_mode_flag (CAVLC)
        bw.writeBit(0) // bottom_field_pic_order_in_frame_present_flag
        bw.writeUE(0) // num_slice_groups_minus1
        bw.writeUE(0) // num_ref_idx_l0_default_active_minus1
        bw.writeUE(0) // num_ref_idx_l1_default_active_minus1
        bw.writeBit(0) // weighted_pred_flag
        bw.writeBits(0, 2) // weighted_bipred_idc
        bw.writeSE(0) // pic_init_qp_minus26
        bw.writeSE(0) // pic_init_qs_minus26
        bw.writeSE(0) // chroma_qp_index_offset
        bw.writeBit(0) // deblocking_filter_control_present_flag
        bw.writeBit(0) // constrained_intra_pred_flag
        bw.writeBit(0) // redundant_pic_cnt_present_flag
        bw.writeTrailingBits()
        return wrapNal(nalHeader = 0x68, rbsp = bw.toByteArray())
    }

    private fun encodeIdrIPcmNal(pixels: IntArray, width: Int, height: Int, idrPicId: Int): ByteArray {
        val bw = BitWriter()
        // Slice header (IDR I-slice)
        bw.writeUE(0) // first_mb_in_slice
        bw.writeUE(7) // slice_type = I (all I slices in frame)
        bw.writeUE(0) // pic_parameter_set_id
        bw.writeBits(0, 4) // frame_num (4 bits)
        bw.writeUE(idrPicId and 0xFFFF) // idr_pic_id
        bw.writeBits(0, 4) // pic_order_cnt_lsb (4 bits)
        bw.writeBit(0) // no_output_of_prior_pics_flag
        bw.writeBit(0) // long_term_reference_flag
        bw.writeSE(0) // slice_qp_delta

        val mbW = width / 16
        val mbH = height / 16
        val cbBlock = IntArray(64)
        val crBlock = IntArray(64)

        for (mbY in 0 until mbH) {
            val baseY = mbY * 16
            for (mbX in 0 until mbW) {
                val baseX = mbX * 16
                bw.writeUE(25) // mb_type = I_PCM
                bw.alignToByte()

                // 16x16 Luma + accumulate 2x2 subsampled chroma
                cbBlock.fill(0)
                crBlock.fill(0)
                for (dy in 0 until 16) {
                    val rowOffset = (baseY + dy) * width + baseX
                    val cRow = (dy ushr 1) * 8
                    for (dx in 0 until 16) {
                        val rgb = pixels[rowOffset + dx]
                        val r = (rgb ushr 16) and 0xFF
                        val g = (rgb ushr 8) and 0xFF
                        val b = rgb and 0xFF
                        val y = (((66 * r + 129 * g + 25 * b + 128) shr 8) + 16).coerceIn(16, 235)
                        bw.writeByteAligned(y)

                        val cIdx = cRow + (dx ushr 1)
                        val u = (((-38 * r - 74 * g + 112 * b + 128) shr 8) + 128).coerceIn(16, 240)
                        val v = (((112 * r - 94 * g - 18 * b + 128) shr 8) + 128).coerceIn(16, 240)
                        cbBlock[cIdx] += u
                        crBlock[cIdx] += v
                    }
                }
                for (i in 0 until 64) {
                    bw.writeByteAligned((cbBlock[i] shr 2).coerceIn(16, 240))
                }
                for (i in 0 until 64) {
                    bw.writeByteAligned((crBlock[i] shr 2).coerceIn(16, 240))
                }
            }
        }
        bw.writeTrailingBits()
        return wrapNal(nalHeader = 0x65, rbsp = bw.toByteArray())
    }

    private fun wrapNal(nalHeader: Int, rbsp: ByteArray): ByteArray {
        val out = ByteArrayOutputStream(rbsp.size + 16)
        out.write(nalHeader)
        var zeroCount = 0
        for (b in rbsp) {
            val ub = b.toInt() and 0xFF
            if (zeroCount == 2 && ub <= 3) {
                out.write(3) // emulation_prevention_three_byte
                zeroCount = 0
            }
            out.write(ub)
            zeroCount = if (ub == 0) zeroCount + 1 else 0
        }
        return out.toByteArray()
    }

    private fun buildAvcC(sps: ByteArray, pps: ByteArray): ByteArray {
        val bb = ByteArrayOutputStream()
        bb.write(1) // configurationVersion
        bb.write(sps[1].toInt()) // AVCProfileIndication
        bb.write(sps[2].toInt()) // profile_compatibility
        bb.write(sps[3].toInt()) // AVCLevelIndication
        bb.write(0xFF) // lengthSizeMinusOne = 3 (4-byte NAL length)
        bb.write(0xE1) // 1 SPS
        bb.write((sps.size ushr 8) and 0xFF)
        bb.write(sps.size and 0xFF)
        bb.write(sps)
        bb.write(1) // 1 PPS
        bb.write((pps.size ushr 8) and 0xFF)
        bb.write(pps.size and 0xFF)
        bb.write(pps)
        return bb.toByteArray()
    }

    private fun writeSingleTrackMp4(
        outFile: File,
        width: Int,
        height: Int,
        avcC: ByteArray,
        samples: List<ByteArray>,
        sampleDurations: IntArray
    ) {
        outFile.parentFile?.mkdirs()
        if (outFile.exists()) outFile.delete()

        val totalDurMs = sampleDurations.sumOf { it.toLong() }.coerceAtLeast(1L)
        val mdatPayloadSize = samples.sumOf { it.size.toLong() }
        val ftyp = buildFtypBox()

        // Pass 1 with dummy chunkOffset=0 to measure exact moov size for faststart placement
        val dummyMoov = buildMoovBox(width, height, totalDurMs, avcC, samples, sampleDurations, chunkOffset = 0)
        val mdatOffset = ftyp.size + dummyMoov.size
        val realChunkOffset = mdatOffset + 8
        val realMoov = buildMoovBox(width, height, totalDurMs, avcC, samples, sampleDurations, chunkOffset = realChunkOffset)

        FileOutputStream(outFile).use { fos ->
            fos.write(ftyp)
            fos.write(realMoov)
            val mdatHeader = ByteBuffer.allocate(8).order(ByteOrder.BIG_ENDIAN)
            mdatHeader.putInt((8L + mdatPayloadSize).toInt())
            mdatHeader.put("mdat".toByteArray(Charsets.US_ASCII))
            fos.write(mdatHeader.array())
            for (s in samples) {
                fos.write(s)
            }
        }
    }

    private fun buildFtypBox(): ByteArray {
        val baos = ByteArrayOutputStream()
        baos.write("isom".toByteArray(Charsets.US_ASCII))
        baos.write(ByteArray(4))
        baos.write("isom".toByteArray(Charsets.US_ASCII))
        baos.write("iso2".toByteArray(Charsets.US_ASCII))
        baos.write("avc1".toByteArray(Charsets.US_ASCII))
        baos.write("mp41".toByteArray(Charsets.US_ASCII))
        return box("ftyp", baos.toByteArray())
    }

    private fun buildMoovBox(
        width: Int,
        height: Int,
        totalDurMs: Long,
        avcC: ByteArray,
        samples: List<ByteArray>,
        sampleDurations: IntArray,
        chunkOffset: Int
    ): ByteArray {
        val mvhd = buildMvhdBox(totalDurMs)
        val trak = buildTrakBox(width, height, totalDurMs, avcC, samples, sampleDurations, chunkOffset)
        return box("moov", mvhd + trak)
    }

    private fun buildMvhdBox(totalDurMs: Long): ByteArray {
        val bb = ByteBuffer.allocate(100).order(ByteOrder.BIG_ENDIAN)
        bb.putInt(0) // version + flags
        bb.putInt(0) // creation
        bb.putInt(0) // modification
        bb.putInt(TIMESCALE)
        bb.putInt(totalDurMs.toInt())
        bb.putInt(0x00010000) // rate 1.0
        bb.putShort(0x0100) // volume 1.0
        bb.putShort(0) // reserved
        bb.putInt(0); bb.putInt(0) // reserved
        // unity matrix (9 ints)
        bb.putInt(0x00010000); bb.putInt(0); bb.putInt(0)
        bb.putInt(0); bb.putInt(0x00010000); bb.putInt(0)
        bb.putInt(0); bb.putInt(0); bb.putInt(0x40000000)
        repeat(6) { bb.putInt(0) } // pre_defined
        bb.putInt(2) // next_track_ID
        return box("mvhd", bb.array())
    }

    private fun buildTrakBox(
        width: Int,
        height: Int,
        totalDurMs: Long,
        avcC: ByteArray,
        samples: List<ByteArray>,
        sampleDurations: IntArray,
        chunkOffset: Int
    ): ByteArray {
        val tkhd = buildTkhdBox(width, height, totalDurMs)
        val mdia = buildMdiaBox(width, height, totalDurMs, avcC, samples, sampleDurations, chunkOffset)
        return box("trak", tkhd + mdia)
    }

    private fun buildTkhdBox(width: Int, height: Int, totalDurMs: Long): ByteArray {
        val bb = ByteBuffer.allocate(84).order(ByteOrder.BIG_ENDIAN)
        bb.putInt(0x00000003) // version=0, flags=enabled|in_movie
        bb.putInt(0); bb.putInt(0) // creation, modification
        bb.putInt(1) // track_ID
        bb.putInt(0) // reserved
        bb.putInt(totalDurMs.toInt())
        bb.putInt(0); bb.putInt(0) // reserved
        bb.putShort(0); bb.putShort(0) // layer, alternate_group
        bb.putShort(0); bb.putShort(0) // volume, reserved
        bb.putInt(0x00010000); bb.putInt(0); bb.putInt(0)
        bb.putInt(0); bb.putInt(0x00010000); bb.putInt(0)
        bb.putInt(0); bb.putInt(0); bb.putInt(0x40000000)
        bb.putInt(width shl 16)
        bb.putInt(height shl 16)
        return box("tkhd", bb.array())
    }

    private fun buildMdiaBox(
        width: Int,
        height: Int,
        totalDurMs: Long,
        avcC: ByteArray,
        samples: List<ByteArray>,
        sampleDurations: IntArray,
        chunkOffset: Int
    ): ByteArray {
        val mdhd = ByteBuffer.allocate(24).order(ByteOrder.BIG_ENDIAN).apply {
            putInt(0) // version + flags
            putInt(0); putInt(0)
            putInt(TIMESCALE)
            putInt(totalDurMs.toInt())
            putShort(0x55C4) // lang 'und'
            putShort(0)
        }.array().let { box("mdhd", it) }

        val hdlr = ByteArrayOutputStream().apply {
            write(ByteArray(4)) // version + flags
            write(ByteArray(4)) // pre_defined
            write("vide".toByteArray(Charsets.US_ASCII))
            write(ByteArray(12)) // reserved
            write("FaceLook VideoHandler\u0000".toByteArray(Charsets.US_ASCII))
        }.toByteArray().let { box("hdlr", it) }

        val vmhd = ByteBuffer.allocate(12).order(ByteOrder.BIG_ENDIAN).apply {
            putInt(0x00000001)
            putShort(0); putShort(0); putShort(0); putShort(0)
        }.array().let { box("vmhd", it) }

        val urlBox = box("url ", ByteBuffer.allocate(4).order(ByteOrder.BIG_ENDIAN).putInt(1).array())
        val dref = ByteBuffer.allocate(8).order(ByteOrder.BIG_ENDIAN).apply {
            putInt(0)
            putInt(1)
        }.array() + urlBox
        val dinf = box("dinf", box("dref", dref))

        val stbl = buildStblBox(width, height, avcC, samples, sampleDurations, chunkOffset)
        val minf = box("minf", vmhd + dinf + stbl)
        return box("mdia", mdhd + hdlr + minf)
    }

    private fun buildStblBox(
        width: Int,
        height: Int,
        avcC: ByteArray,
        samples: List<ByteArray>,
        sampleDurations: IntArray,
        chunkOffset: Int
    ): ByteArray {
        val avcCBox = box("avcC", avcC)
        val avc1Body = ByteBuffer.allocate(78 + avcCBox.size).order(ByteOrder.BIG_ENDIAN).apply {
            put(ByteArray(6)) // reserved
            putShort(1) // data_reference_index
            put(ByteArray(16)) // pre_defined + reserved
            putShort(width.toShort())
            putShort(height.toShort())
            putInt(0x00480000) // 72 dpi
            putInt(0x00480000)
            putInt(0) // reserved
            putShort(1) // frame_count
            put(ByteArray(32)) // compressorname
            putShort(0x0018) // depth = 24
            putShort(-1) // pre_defined = -1
            put(avcCBox)
        }.array()
        val avc1Box = box("avc1", avc1Body)
        val stsd = box(
            "stsd",
            ByteBuffer.allocate(8 + avc1Box.size).order(ByteOrder.BIG_ENDIAN).apply {
                putInt(0)
                putInt(1)
                put(avc1Box)
            }.array()
        )

        // Run-length encode stts
        val runs = ArrayList<Pair<Int, Int>>()
        for (d in sampleDurations) {
            if (runs.isNotEmpty() && runs.last().second == d) {
                val prev = runs.removeAt(runs.lastIndex)
                runs.add((prev.first + 1) to d)
            } else {
                runs.add(1 to d)
            }
        }
        val stts = box(
            "stts",
            ByteBuffer.allocate(8 + runs.size * 8).order(ByteOrder.BIG_ENDIAN).apply {
                putInt(0)
                putInt(runs.size)
                for ((cnt, delta) in runs) {
                    putInt(cnt)
                    putInt(delta)
                }
            }.array()
        )

        // All frames are sync IDR keyframes -> stss lists 1..N
        val stss = box(
            "stss",
            ByteBuffer.allocate(8 + samples.size * 4).order(ByteOrder.BIG_ENDIAN).apply {
                putInt(0)
                putInt(samples.size)
                for (i in 1..samples.size) putInt(i)
            }.array()
        )

        // Single chunk containing all samples
        val stsc = box(
            "stsc",
            ByteBuffer.allocate(20).order(ByteOrder.BIG_ENDIAN).apply {
                putInt(0)
                putInt(1)
                putInt(1) // first_chunk
                putInt(samples.size) // samples_per_chunk
                putInt(1) // sample_description_index
            }.array()
        )

        val stsz = box(
            "stsz",
            ByteBuffer.allocate(12 + samples.size * 4).order(ByteOrder.BIG_ENDIAN).apply {
                putInt(0)
                putInt(0) // variable sample sizes
                putInt(samples.size)
                for (s in samples) putInt(s.size)
            }.array()
        )

        val stco = box(
            "stco",
            ByteBuffer.allocate(12).order(ByteOrder.BIG_ENDIAN).apply {
                putInt(0)
                putInt(1)
                putInt(chunkOffset)
            }.array()
        )

        return box("stbl", stsd + stts + stss + stsc + stsz + stco)
    }

    private fun box(type: String, payload: ByteArray): ByteArray {
        val total = 8 + payload.size
        val bb = ByteBuffer.allocate(total).order(ByteOrder.BIG_ENDIAN)
        bb.putInt(total)
        bb.put(type.toByteArray(Charsets.US_ASCII), 0, 4)
        bb.put(payload)
        return bb.array()
    }

    private data class BoxSlice(val type: String, val start: Int, val contentStart: Int, val end: Int)

    private data class ParsedTrackMp4(
        val width: Int,
        val height: Int,
        val avcC: ByteArray,
        val samples: List<ByteArray>,
        val sampleDurationsMs: List<Int>
    )

    private fun parseBoxes(data: ByteArray, from: Int, to: Int): List<BoxSlice> {
        val list = ArrayList<BoxSlice>()
        var pos = from
        while (pos + 8 <= to) {
            val size32 = ByteBuffer.wrap(data, pos, 4).order(ByteOrder.BIG_ENDIAN).int
            val type = String(data, pos + 4, 4, Charsets.US_ASCII)
            var headerLen = 8
            var boxEnd: Long = if (size32 == 1 && pos + 16 <= to) {
                headerLen = 16
                pos.toLong() + ByteBuffer.wrap(data, pos + 8, 8).order(ByteOrder.BIG_ENDIAN).long
            } else if (size32 == 0) {
                to.toLong()
            } else {
                pos.toLong() + (size32.toLong() and 0xFFFFFFFFL)
            }
            if (boxEnd <= pos + headerLen || boxEnd > to) break
            list.add(BoxSlice(type, pos, pos + headerLen, boxEnd.toInt()))
            pos = boxEnd.toInt()
        }
        return list
    }

    private fun parseSingleTrackMp4(file: File): ParsedTrackMp4? {
        if (!file.exists() || file.length() < 64L) return null
        return runCatching {
            val data = RandomAccessFile(file, "r").use { raf ->
                ByteArray(raf.length().toInt()).also { raf.readFully(it) }
            }
            val topBoxes = parseBoxes(data, 0, data.size)
            val moov = topBoxes.firstOrNull { it.type == "moov" } ?: return@runCatching null
            val moovChildren = parseBoxes(data, moov.contentStart, moov.end)
            val trak = moovChildren.filter { it.type == "trak" }.firstOrNull { candidate ->
                val mdiaBox = parseBoxes(data, candidate.contentStart, candidate.end)
                    .firstOrNull { it.type == "mdia" } ?: return@firstOrNull false
                val hdlrBox = parseBoxes(data, mdiaBox.contentStart, mdiaBox.end)
                    .firstOrNull { it.type == "hdlr" } ?: return@firstOrNull false
                hdlrBox.contentStart + 12 <= hdlrBox.end &&
                    String(data, hdlrBox.contentStart + 8, 4, Charsets.US_ASCII) == "vide"
            } ?: moovChildren.firstOrNull { it.type == "trak" } ?: return@runCatching null
            val mdia = parseBoxes(data, trak.contentStart, trak.end).firstOrNull { it.type == "mdia" } ?: return@runCatching null
            val mdiaChildren = parseBoxes(data, mdia.contentStart, mdia.end)

            var timescale = TIMESCALE
            mdiaChildren.firstOrNull { it.type == "mdhd" }?.let { mdhd ->
                val bb = ByteBuffer.wrap(data, mdhd.contentStart, mdhd.end - mdhd.contentStart).order(ByteOrder.BIG_ENDIAN)
                val version = bb.get().toInt() and 0xFF
                bb.position(bb.position() + 3)
                if (version == 1) {
                    bb.long; bb.long
                    timescale = bb.int.coerceAtLeast(1)
                } else {
                    bb.int; bb.int
                    timescale = bb.int.coerceAtLeast(1)
                }
            }

            val minf = mdiaChildren.firstOrNull { it.type == "minf" } ?: return@runCatching null
            val stbl = parseBoxes(data, minf.contentStart, minf.end).firstOrNull { it.type == "stbl" } ?: return@runCatching null
            val stblChildren = parseBoxes(data, stbl.contentStart, stbl.end)

            val stsd = stblChildren.firstOrNull { it.type == "stsd" } ?: return@runCatching null
            val sampleEntry = parseBoxes(data, stsd.contentStart + 8, stsd.end).firstOrNull() ?: return@runCatching null
            val widthHeightBb = ByteBuffer.wrap(data, sampleEntry.contentStart + 24, 4).order(ByteOrder.BIG_ENDIAN)
            val width = widthHeightBb.short.toInt() and 0xFFFF
            val height = widthHeightBb.short.toInt() and 0xFFFF
            val avcCBox = parseBoxes(data, sampleEntry.contentStart + 78, sampleEntry.end)
                .firstOrNull { it.type == "avcC" } ?: return@runCatching null
            val avcC = data.copyOfRange(avcCBox.contentStart, avcCBox.end)

            val stsz = stblChildren.firstOrNull { it.type == "stsz" } ?: return@runCatching null
            val stszBb = ByteBuffer.wrap(data, stsz.contentStart + 4, stsz.end - stsz.contentStart - 4).order(ByteOrder.BIG_ENDIAN)
            val uniformSize = stszBb.int
            val sampleCount = stszBb.int
            val sizes = IntArray(sampleCount) { idx ->
                if (uniformSize != 0) uniformSize else stszBb.int
            }

            val stts = stblChildren.firstOrNull { it.type == "stts" } ?: return@runCatching null
            val sttsBb = ByteBuffer.wrap(data, stts.contentStart + 4, stts.end - stts.contentStart - 4).order(ByteOrder.BIG_ENDIAN)
            val entryCount = sttsBb.int
            val durationsMs = ArrayList<Int>(sampleCount)
            for (e in 0 until entryCount) {
                val count = sttsBb.int
                val delta = sttsBb.int
                val ms = ((delta.toLong() * 1000L) / timescale).toInt().coerceAtLeast(1)
                repeat(count) { durationsMs.add(ms) }
            }
            while (durationsMs.size < sampleCount) durationsMs.add(42)

            val stsc = stblChildren.firstOrNull { it.type == "stsc" } ?: return@runCatching null
            val stscBb = ByteBuffer.wrap(data, stsc.contentStart + 4, stsc.end - stsc.contentStart - 4).order(ByteOrder.BIG_ENDIAN)
            val stscCount = stscBb.int
            val stscEntries = List(stscCount) {
                Triple(stscBb.int, stscBb.int, stscBb.int)
            }

            val chunkOffsets = ArrayList<Long>()
            stblChildren.firstOrNull { it.type == "stco" }?.let { stco ->
                val bb = ByteBuffer.wrap(data, stco.contentStart + 4, stco.end - stco.contentStart - 4).order(ByteOrder.BIG_ENDIAN)
                val cnt = bb.int
                repeat(cnt) { chunkOffsets.add(bb.int.toLong() and 0xFFFFFFFFL) }
            } ?: stblChildren.firstOrNull { it.type == "co64" }?.let { co64 ->
                val bb = ByteBuffer.wrap(data, co64.contentStart + 4, co64.end - co64.contentStart - 4).order(ByteOrder.BIG_ENDIAN)
                val cnt = bb.int
                repeat(cnt) { chunkOffsets.add(bb.long) }
            } ?: return@runCatching null

            val samples = ArrayList<ByteArray>(sampleCount)
            var sampleIdx = 0
            for (chunkIdx in chunkOffsets.indices) {
                val chunkNum1Based = chunkIdx + 1
                var perChunk = 1
                for (entry in stscEntries) {
                    if (entry.first <= chunkNum1Based) perChunk = entry.second else break
                }
                var offset = chunkOffsets[chunkIdx].toInt()
                repeat(perChunk) {
                    if (sampleIdx >= sampleCount) return@repeat
                    val sz = sizes[sampleIdx]
                    if (offset + sz > data.size) return@runCatching null
                    samples.add(data.copyOfRange(offset, offset + sz))
                    offset += sz
                    sampleIdx++
                }
            }
            if (samples.size != sampleCount) return@runCatching null
            ParsedTrackMp4(width, height, avcC, samples, durationsMs.take(sampleCount))
        }.getOrNull()
    }

    private data class ParsedWavPcm(
        val sampleRate: Int,
        val sampleCount: Int,
        val pcmLeBytes: ByteArray
    )

    private fun parsePcm16MonoWav(file: File): ParsedWavPcm? {
        if (!file.exists() || file.length() <= 44L) return null
        return runCatching {
            val bytes = file.readBytes()
            if (bytes.size <= 44) return@runCatching null
            val riff = String(bytes, 0, 4, Charsets.US_ASCII)
            val wave = String(bytes, 8, 4, Charsets.US_ASCII)
            if (riff != "RIFF" || wave != "WAVE") return@runCatching null

            var pos = 12
            var sampleRate = 16_000
            var channels = 1
            var bitsPerSample = 16
            var pcmData: ByteArray? = null

            while (pos + 8 <= bytes.size) {
                val chunkId = String(bytes, pos, 4, Charsets.US_ASCII)
                val chunkSize = ByteBuffer.wrap(bytes, pos + 4, 4).order(ByteOrder.LITTLE_ENDIAN).int
                val dataStart = pos + 8
                val safeEnd = minOf(bytes.size, dataStart + chunkSize.coerceAtLeast(0))
                when (chunkId) {
                    "fmt " -> if (dataStart + 16 <= safeEnd) {
                        val bb = ByteBuffer.wrap(bytes, dataStart, 16).order(ByteOrder.LITTLE_ENDIAN)
                        bb.short // audioFormat
                        channels = (bb.short.toInt() and 0xFFFF).coerceAtLeast(1)
                        sampleRate = bb.int.coerceAtLeast(8000)
                        bb.int // byteRate
                        bb.short // blockAlign
                        bitsPerSample = (bb.short.toInt() and 0xFFFF).coerceAtLeast(8)
                    }
                    "data" -> if (safeEnd > dataStart) {
                        pcmData = bytes.copyOfRange(dataStart, safeEnd)
                    }
                }
                val padded = chunkSize + (chunkSize and 1)
                pos = dataStart + padded.coerceAtLeast(0)
            }

            val raw = pcmData ?: return@runCatching null
            if (bitsPerSample != 16) return@runCatching null
            val monoBytes = if (channels == 1) {
                raw
            } else {
                val frames = raw.size / (2 * channels)
                val out = ByteArray(frames * 2)
                val inBb = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN)
                val outBb = ByteBuffer.wrap(out).order(ByteOrder.LITTLE_ENDIAN)
                for (f in 0 until frames) {
                    var sum = 0
                    for (c in 0 until channels) {
                        sum += inBb.short.toInt()
                    }
                    outBb.putShort((sum / channels).coerceIn(Short.MIN_VALUE.toInt(), Short.MAX_VALUE.toInt()).toShort())
                }
                out
            }
            val evenLen = monoBytes.size and -2
            val trimmed = if (evenLen == monoBytes.size) monoBytes else monoBytes.copyOf(evenLen)
            ParsedWavPcm(sampleRate = sampleRate, sampleCount = evenLen / 2, pcmLeBytes = trimmed)
        }.getOrNull()
    }

    private fun writeDualTrackMp4(
        outFile: File,
        width: Int,
        height: Int,
        avcC: ByteArray,
        videoSamples: List<ByteArray>,
        videoSampleDurationsMs: IntArray,
        audioSampleRate: Int,
        audioPcmLeBytes: ByteArray
    ) {
        outFile.parentFile?.mkdirs()
        if (outFile.exists()) outFile.delete()

        val videoDurMs = videoSampleDurationsMs.sumOf { it.toLong() }.coerceAtLeast(1L)
        val audioSampleCount = (audioPcmLeBytes.size / 2).coerceAtLeast(1)
        val audioDurMs = (audioSampleCount.toLong() * 1000L) / audioSampleRate.toLong()
        val movieDurMs = maxOf(videoDurMs, audioDurMs)

        val videoPayloadBytes = videoSamples.sumOf { it.size }
        val totalMdatPayload = videoPayloadBytes.toLong() + audioPcmLeBytes.size.toLong()
        val ftyp = buildFtypBox()

        val dummyMoov = buildMoovDual(
            movieDurMs = movieDurMs,
            videoDurMs = videoDurMs,
            width = width,
            height = height,
            avcC = avcC,
            videoSamples = videoSamples,
            videoSampleDurationsMs = videoSampleDurationsMs,
            audioDurMs = audioDurMs,
            audioSampleRate = audioSampleRate,
            audioSampleCount = audioSampleCount,
            vChunkOffset = 0,
            aChunkOffset = 0
        )
        val mdatOffset = ftyp.size + dummyMoov.size
        val realVideoChunkOffset = mdatOffset + 8
        val realAudioChunkOffset = realVideoChunkOffset + videoPayloadBytes
        val realMoov = buildMoovDual(
            movieDurMs = movieDurMs,
            videoDurMs = videoDurMs,
            width = width,
            height = height,
            avcC = avcC,
            videoSamples = videoSamples,
            videoSampleDurationsMs = videoSampleDurationsMs,
            audioDurMs = audioDurMs,
            audioSampleRate = audioSampleRate,
            audioSampleCount = audioSampleCount,
            vChunkOffset = realVideoChunkOffset,
            aChunkOffset = realAudioChunkOffset
        )

        FileOutputStream(outFile).use { fos ->
            fos.write(ftyp)
            fos.write(realMoov)
            val mdatHeader = ByteBuffer.allocate(8).order(ByteOrder.BIG_ENDIAN)
            mdatHeader.putInt((8L + totalMdatPayload).toInt())
            mdatHeader.put("mdat".toByteArray(Charsets.US_ASCII))
            fos.write(mdatHeader.array())
            for (s in videoSamples) {
                fos.write(s)
            }
            fos.write(audioPcmLeBytes)
        }
    }

    private fun buildMoovDual(
        movieDurMs: Long,
        videoDurMs: Long,
        width: Int,
        height: Int,
        avcC: ByteArray,
        videoSamples: List<ByteArray>,
        videoSampleDurationsMs: IntArray,
        audioDurMs: Long,
        audioSampleRate: Int,
        audioSampleCount: Int,
        vChunkOffset: Int,
        aChunkOffset: Int
    ): ByteArray {
        val mvhd = buildMvhdBoxDual(movieDurMs)
        val videoTrak = buildTrakBox(width, height, videoDurMs, avcC, videoSamples, videoSampleDurationsMs, vChunkOffset)
        val audioTrak = buildAudioTrakBox(audioDurMs, audioSampleRate, audioSampleCount, aChunkOffset)
        return box("moov", mvhd + videoTrak + audioTrak)
    }

    private fun buildMvhdBoxDual(totalDurMs: Long): ByteArray {
        val bb = ByteBuffer.allocate(100).order(ByteOrder.BIG_ENDIAN)
        bb.putInt(0)
        bb.putInt(0); bb.putInt(0)
        bb.putInt(TIMESCALE)
        bb.putInt(totalDurMs.toInt())
        bb.putInt(0x00010000)
        bb.putShort(0x0100)
        bb.putShort(0)
        bb.putInt(0); bb.putInt(0)
        bb.putInt(0x00010000); bb.putInt(0); bb.putInt(0)
        bb.putInt(0); bb.putInt(0x00010000); bb.putInt(0)
        bb.putInt(0); bb.putInt(0); bb.putInt(0x40000000)
        repeat(6) { bb.putInt(0) }
        bb.putInt(3) // next_track_ID
        return box("mvhd", bb.array())
    }

    private fun buildAudioTrakBox(
        audioDurMs: Long,
        sampleRate: Int,
        sampleCount: Int,
        chunkOffset: Int
    ): ByteArray {
        val tkhd = ByteBuffer.allocate(84).order(ByteOrder.BIG_ENDIAN).apply {
            putInt(0x00000003)
            putInt(0); putInt(0)
            putInt(2) // track_ID = 2
            putInt(0)
            putInt(audioDurMs.toInt())
            putInt(0); putInt(0)
            putShort(0); putShort(0)
            putShort(0x0100); putShort(0) // audio volume = 1.0
            putInt(0x00010000); putInt(0); putInt(0)
            putInt(0); putInt(0x00010000); putInt(0)
            putInt(0); putInt(0); putInt(0x40000000)
            putInt(0); putInt(0) // width/height = 0 for audio
        }.array().let { box("tkhd", it) }

        val mdhd = ByteBuffer.allocate(24).order(ByteOrder.BIG_ENDIAN).apply {
            putInt(0)
            putInt(0); putInt(0)
            putInt(sampleRate)
            putInt(sampleCount)
            putShort(0x55C4)
            putShort(0)
        }.array().let { box("mdhd", it) }

        val hdlr = ByteArrayOutputStream().apply {
            write(ByteArray(4))
            write(ByteArray(4))
            write("soun".toByteArray(Charsets.US_ASCII))
            write(ByteArray(12))
            write("FaceLook SoundHandler\u0000".toByteArray(Charsets.US_ASCII))
        }.toByteArray().let { box("hdlr", it) }

        val smhd = ByteBuffer.allocate(8).order(ByteOrder.BIG_ENDIAN).apply {
            putInt(0) // version + flags
            putShort(0) // balance
            putShort(0) // reserved
        }.array().let { box("smhd", it) }

        val urlBox = box("url ", ByteBuffer.allocate(4).order(ByteOrder.BIG_ENDIAN).putInt(1).array())
        val dref = ByteBuffer.allocate(8).order(ByteOrder.BIG_ENDIAN).apply {
            putInt(0); putInt(1)
        }.array() + urlBox
        val dinf = box("dinf", box("dref", dref))

        val sowtEntry = box(
            "sowt",
            ByteBuffer.allocate(28).order(ByteOrder.BIG_ENDIAN).apply {
                put(ByteArray(6)) // reserved
                putShort(1) // data_reference_index
                putShort(0) // version 0
                putShort(0) // revision
                putInt(0) // vendor
                putShort(1) // channelcount = mono
                putShort(16) // samplesize = 16-bit
                putShort(0) // compressionId
                putShort(0) // packetSize
                putInt(sampleRate shl 16) // fixed-point 16.16 sampleRate
            }.array()
        )
        val stsd = box(
            "stsd",
            ByteBuffer.allocate(8 + sowtEntry.size).order(ByteOrder.BIG_ENDIAN).apply {
                putInt(0); putInt(1)
                put(sowtEntry)
            }.array()
        )

        val stts = box(
            "stts",
            ByteBuffer.allocate(16).order(ByteOrder.BIG_ENDIAN).apply {
                putInt(0); putInt(1)
                putInt(sampleCount) // sample_count
                putInt(1) // sample_delta (1 audio sample at timescale=sampleRate)
            }.array()
        )

        val stsc = box(
            "stsc",
            ByteBuffer.allocate(20).order(ByteOrder.BIG_ENDIAN).apply {
                putInt(0); putInt(1)
                putInt(1) // first_chunk
                putInt(sampleCount) // all PCM samples in 1 contiguous chunk
                putInt(1)
            }.array()
        )

        val stsz = box(
            "stsz",
            ByteBuffer.allocate(12).order(ByteOrder.BIG_ENDIAN).apply {
                putInt(0)
                putInt(2) // uniform sample size = 2 bytes per 16-bit mono sample
                putInt(sampleCount)
            }.array()
        )

        val stco = box(
            "stco",
            ByteBuffer.allocate(12).order(ByteOrder.BIG_ENDIAN).apply {
                putInt(0); putInt(1)
                putInt(chunkOffset)
            }.array()
        )

        val stbl = box("stbl", stsd + stts + stsc + stsz + stco)
        val minf = box("minf", smhd + dinf + stbl)
        val mdia = box("mdia", mdhd + hdlr + minf)
        return box("trak", tkhd + mdia)
    }
}
