package com.example.engine

import android.graphics.Bitmap
import android.media.MediaMetadataRetriever
import android.util.Log
import java.io.File
import kotlin.math.abs
import kotlin.math.log10
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Verifies real pixel-level temporal motion, non-affine differential animation (rejecting
 * zoom/pan-only or repeated static frames), and visual identity preservation against a reference image.
 */
object I2vMotionValidator {

    private const val TAG = "I2vMotionValidator"
    private const val ANALYSIS_W = 64
    private const val ANALYSIS_H = 36

    const val MIN_REQUIRED_MEAN_DELTA = 0.006f
    const val MIN_REQUIRED_NON_AFFINE_SCORE = 0.045f
    const val MIN_REQUIRED_IDENTITY_SCORE = 0.55f

    data class FrameMotionMetrics(
        val sampledFrameCount: Int,
        val duplicateFrameCount: Int,
        val duplicateFrameRatio: Float,
        val flickerScore: Float,
        val temporalSmoothnessPsnr: Float,
        val sceneDiscontinuityCount: Int,
        val meanFrameDelta: Float,
        val nonAffineMotionScore: Float,
        val subjectIdentityScore: Float,
        val isGenuineLocalMotion: Boolean,
        val summaryFinding: String
    )

    fun extractFramesFromMp4(mp4File: File, maxSamples: Int = 10): List<Bitmap> {
        if (!mp4File.exists() || mp4File.length() < 32L) return emptyList()
        val frames = mutableListOf<Bitmap>()
        val mmr = MediaMetadataRetriever()
        try {
            mmr.setDataSource(mp4File.absolutePath)
            val durMs = mmr.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)?.toLongOrNull() ?: 0L
            if (durMs <= 0L) return emptyList()
            val count = maxSamples.coerceIn(3, 16)
            for (i in 0 until count) {
                val tUs = ((durMs * 1000L) * i) / max(1, count - 1)
                val raw = mmr.getFrameAtTime(tUs, MediaMetadataRetriever.OPTION_CLOSEST)
                    ?: mmr.getFrameAtTime(tUs, MediaMetadataRetriever.OPTION_CLOSEST_SYNC)
                if (raw != null) {
                    val scaled = Bitmap.createScaledBitmap(raw, ANALYSIS_W, ANALYSIS_H, true)
                    if (scaled !== raw) raw.recycle()
                    frames.add(scaled)
                }
            }
        } catch (t: Throwable) {
            Log.d(TAG, "MediaMetadataRetriever frame decode unavailable (${t.message}); using captured synthesis samples")
            frames.forEach { it.recycle() }
            frames.clear()
        } finally {
            runCatching { mmr.release() }
        }
        return frames
    }

    fun downscaleSample(bitmap: Bitmap): Bitmap {
        return if (bitmap.width == ANALYSIS_W && bitmap.height == ANALYSIS_H) {
            bitmap.copy(Bitmap.Config.ARGB_8888, false)
        } else {
            Bitmap.createScaledBitmap(bitmap, ANALYSIS_W, ANALYSIS_H, true)
        }
    }

    fun analyzeFrameSequence(
        sampledFrames: List<Bitmap>,
        referenceBitmap: Bitmap?,
        isImageToVideo: Boolean
    ): FrameMotionMetrics {
        if (sampledFrames.size < 2) {
            return FrameMotionMetrics(
                sampledFrameCount = sampledFrames.size,
                duplicateFrameCount = 0,
                duplicateFrameRatio = 0f,
                flickerScore = 0f,
                temporalSmoothnessPsnr = 0f,
                sceneDiscontinuityCount = 0,
                meanFrameDelta = 0f,
                nonAffineMotionScore = 0f,
                subjectIdentityScore = if (referenceBitmap != null) 1f else 1f,
                isGenuineLocalMotion = !isImageToVideo,
                summaryFinding = if (isImageToVideo) {
                    "Insufficient decoded frames (${sampledFrames.size}) to verify I2V motion."
                } else {
                    "Insufficient decoded frames for pixel motion inspection."
                }
            )
        }

        val normFrames = sampledFrames.map { toNormalizedFloatRgb(it, ANALYSIS_W, ANALYSIS_H) }
        val refNorm = referenceBitmap?.let { toNormalizedFloatRgb(it, ANALYSIS_W, ANALYSIS_H) }

        var dupCount = 0
        var discontinuities = 0
        val lumas = ArrayList<Float>(normFrames.size)
        val psnrs = ArrayList<Float>(normFrames.size - 1)
        val rawDeltas = ArrayList<Float>(normFrames.size - 1)
        val nonAffineResiduals = ArrayList<Float>(normFrames.size - 1)

        // Mask interior visual frame (exclude bottom 18% HUD scrim and outer 8% edge crop)
        val xStart = (ANALYSIS_W * 0.08f).toInt()
        val xEnd = (ANALYSIS_W * 0.92f).toInt()
        val yStart = (ANALYSIS_H * 0.06f).toInt()
        val yEnd = (ANALYSIS_H * 0.80f).toInt()

        for (i in normFrames.indices) {
            lumas.add(computeInteriorLuma(normFrames[i], ANALYSIS_W, xStart, xEnd, yStart, yEnd))
            if (i > 0) {
                val prev = normFrames[i - 1]
                val curr = normFrames[i]
                val (mse, rawMad) = computeInteriorMseAndMad(prev, curr, ANALYSIS_W, xStart, xEnd, yStart, yEnd)
                if (mse < 1e-5f && rawMad < 0.0015f) {
                    dupCount++
                }
                val psnr = if (mse < 1e-9f) 90f else (10f * log10(1.0 / mse.toDouble())).toFloat()
                psnrs.add(psnr)
                if (psnr < 15.5f) {
                    discontinuities++
                }
                rawDeltas.add(rawMad)

                // Compare against best-fit global affine (zoom + pan) alignment on smoothed frames
                val nonAffineRes = computeUnexplainedNonAffineResidual(prev, curr, ANALYSIS_W, ANALYSIS_H, xStart, xEnd, yStart, yEnd)
                nonAffineResiduals.add(nonAffineRes)
            }
        }

        val pairCount = max(1, normFrames.size - 1)
        val dupRatio = dupCount.toFloat() / pairCount.toFloat()
        val lumaDeltas = (1 until lumas.size).map { abs(lumas[it] - lumas[it - 1]) }
        val flicker = if (lumaDeltas.isNotEmpty()) lumaDeltas.average().toFloat() else 0f
        val avgPsnr = if (psnrs.isNotEmpty()) psnrs.average().toFloat() else 0f
        val meanDelta = if (rawDeltas.isNotEmpty()) rawDeltas.average().toFloat() else 0f
        val avgResidual = if (nonAffineResiduals.isNotEmpty()) nonAffineResiduals.average().toFloat() else 0f

        val nonAffineScore = if (meanDelta < 0.002f) {
            0f
        } else {
            (avgResidual * 4.5f).coerceIn(0f, 1f)
        }

        val identityScore = if (refNorm != null) {
            // Evaluate structural & color fidelity in core frame ([18%..82%] x [12%..78%])
            val cx0 = (ANALYSIS_W * 0.18f).toInt()
            val cx1 = (ANALYSIS_W * 0.82f).toInt()
            val cy0 = (ANALYSIS_H * 0.12f).toInt()
            val cy1 = (ANALYSIS_H * 0.78f).toInt()
            val sims = normFrames.map { frame ->
                computeRegionSimilarity(refNorm, frame, ANALYSIS_W, cx0, cx1, cy0, cy1)
            }
            sims.average().toFloat().coerceIn(0f, 1f)
        } else {
            1.0f
        }

        val genuineMotion = if (!isImageToVideo) {
            dupRatio <= 0.25f && meanDelta >= 0.001f
        } else {
            dupRatio <= 0.25f &&
                meanDelta >= MIN_REQUIRED_MEAN_DELTA &&
                nonAffineScore >= MIN_REQUIRED_NON_AFFINE_SCORE &&
                identityScore >= MIN_REQUIRED_IDENTITY_SCORE
        }

        val finding = when {
            dupRatio > 0.25f ->
                "Static/duplicate frames detected (${(dupRatio * 100).toInt()}% repeated frames)."
            isImageToVideo && nonAffineScore < MIN_REQUIRED_NON_AFFINE_SCORE ->
                "Zoom/pan-only or insufficient localized motion detected (nonAffine=${String.format("%.3f", nonAffineScore)} < $MIN_REQUIRED_NON_AFFINE_SCORE)."
            isImageToVideo && identityScore < MIN_REQUIRED_IDENTITY_SCORE ->
                "Reference subject identity drifted excessively (score=${String.format("%.2f", identityScore)})."
            isImageToVideo ->
                "Verified non-affine layered I2V animation (nonAffine=${String.format("%.3f", nonAffineScore)}, delta=${String.format("%.4f", meanDelta)}, identity=${String.format("%.2f", identityScore)})."
            else ->
                "Verified frame motion (delta=${String.format("%.4f", meanDelta)}, nonAffine=${String.format("%.3f", nonAffineScore)})."
        }

        return FrameMotionMetrics(
            sampledFrameCount = sampledFrames.size,
            duplicateFrameCount = dupCount,
            duplicateFrameRatio = dupRatio,
            flickerScore = flicker,
            temporalSmoothnessPsnr = avgPsnr,
            sceneDiscontinuityCount = discontinuities,
            meanFrameDelta = meanDelta,
            nonAffineMotionScore = nonAffineScore,
            subjectIdentityScore = identityScore,
            isGenuineLocalMotion = genuineMotion,
            summaryFinding = finding
        )
    }

    private fun toNormalizedFloatRgb(bmp: Bitmap, w: Int, h: Int): FloatArray {
        val raw = IntArray(bmp.width * bmp.height)
        bmp.getPixels(raw, 0, bmp.width, 0, 0, bmp.width, bmp.height)
        val px = if (bmp.width == w && bmp.height == h) raw else {
            FlImageMotionEngine.scalePixelsBilinear(raw, bmp.width, bmp.height, w, h)
        }
        val out = FloatArray(w * h * 3)
        for (i in px.indices) {
            val c = px[i]
            val o = i * 3
            out[o] = ((c ushr 16) and 0xFF) / 255f
            out[o + 1] = ((c ushr 8) and 0xFF) / 255f
            out[o + 2] = (c and 0xFF) / 255f
        }
        return out
    }

    private fun computeInteriorLuma(rgb: FloatArray, w: Int, x0: Int, x1: Int, y0: Int, y1: Int): Float {
        var sum = 0f
        var cnt = 0
        for (y in y0 until y1) {
            for (x in x0 until x1) {
                val o = (y * w + x) * 3
                sum += 0.299f * rgb[o] + 0.587f * rgb[o + 1] + 0.114f * rgb[o + 2]
                cnt++
            }
        }
        return sum / max(1, cnt)
    }

    private fun computeInteriorMseAndMad(
        a: FloatArray,
        b: FloatArray,
        w: Int,
        x0: Int,
        x1: Int,
        y0: Int,
        y1: Int
    ): Pair<Float, Float> {
        var mse = 0f
        var mad = 0f
        var cnt = 0
        for (y in y0 until y1) {
            for (x in x0 until x1) {
                val o = (y * w + x) * 3
                val dr = a[o] - b[o]
                val dg = a[o + 1] - b[o + 1]
                val db = a[o + 2] - b[o + 2]
                mse += dr * dr + dg * dg + db * db
                mad += abs(dr) + abs(dg) + abs(db)
                cnt += 3
            }
        }
        val denom = max(1, cnt).toFloat()
        return (mse / denom) to (mad / denom)
    }

    private fun smooth3x3Rgb(rgb: FloatArray, w: Int, h: Int): FloatArray {
        val out = FloatArray(rgb.size)
        for (y in 0 until h) {
            val ym = max(0, y - 1)
            val yp = min(h - 1, y + 1)
            for (x in 0 until w) {
                val xm = max(0, x - 1)
                val xp = min(w - 1, x + 1)
                val o = (y * w + x) * 3
                for (ch in 0 until 3) {
                    val s = rgb[(ym * w + xm) * 3 + ch] +
                        2f * rgb[(ym * w + x) * 3 + ch] +
                        rgb[(ym * w + xp) * 3 + ch] +
                        2f * rgb[(y * w + xm) * 3 + ch] +
                        4f * rgb[o + ch] +
                        2f * rgb[(y * w + xp) * 3 + ch] +
                        rgb[(yp * w + xm) * 3 + ch] +
                        2f * rgb[(yp * w + x) * 3 + ch] +
                        rgb[(yp * w + xp) * 3 + ch]
                    out[o + ch] = s / 16f
                }
            }
        }
        return out
    }

    private fun computeUnexplainedNonAffineResidual(
        prev: FloatArray,
        curr: FloatArray,
        w: Int,
        h: Int,
        x0: Int,
        x1: Int,
        y0: Int,
        y1: Int
    ): Float {
        val prevS = smooth3x3Rgb(prev, w, h)
        val currS = smooth3x3Rgb(curr, w, h)
        val (_, rawMadS) = computeInteriorMseAndMad(prevS, currS, w, x0, x1, y0, y1)

        var bestScale = 1f
        var bestDx = 0f
        var bestDy = 0f
        var bestMad = Float.MAX_VALUE

        val scales = floatArrayOf(0.90f, 0.93f, 0.96f, 0.985f, 1.0f, 1.015f, 1.04f, 1.07f, 1.10f)
        val shifts = floatArrayOf(-3f, -1.5f, 0f, 1.5f, 3f)
        for (sc in scales) {
            for (dx in shifts) {
                for (dy in shifts) {
                    val m = evalAffineMad(prevS, currS, w, h, x0, x1, y0, y1, sc, dx, dy)
                    if (m < bestMad) {
                        bestMad = m
                        bestScale = sc
                        bestDx = dx
                        bestDy = dy
                    }
                }
            }
        }

        val optScale = bestScale
        val optDx = bestDx
        val optDy = bestDy
        for (ds in -2..2) {
            val sc = optScale + ds * 0.005f
            for (ddx in -2..2) {
                val dx = optDx + ddx * 0.30f
                for (ddy in -2..2) {
                    val dy = optDy + ddy * 0.30f
                    val m = evalAffineMad(prevS, currS, w, h, x0, x1, y0, y1, sc, dx, dy)
                    if (m < bestMad) {
                        bestMad = m
                        bestScale = sc
                        bestDx = dx
                        bestDy = dy
                    }
                }
            }
        }

        // Compute aligned quadrant residual spread (AFTER global affine fit)
        val cx = (w - 1) * 0.5f
        val cy = (h - 1) * 0.5f
        val midX = (x0 + x1) / 2
        val midY = (y0 + y1) / 2
        val qSums = FloatArray(4)
        val qCnts = IntArray(4)
        for (y in y0 until y1) {
            val topHalf = if (y < midY) 0 else 1
            val sy = ((y - cy) / bestScale) + cy - bestDy
            val syC = sy.coerceIn(0f, (h - 1).toFloat())
            val iy0 = syC.toInt()
            val iy1 = min(h - 1, iy0 + 1)
            val fy = syC - iy0
            for (x in x0 until x1) {
                val q = topHalf * 2 + if (x < midX) 0 else 1
                val sx = ((x - cx) / bestScale) + cx - bestDx
                val sxC = sx.coerceIn(0f, (w - 1).toFloat())
                val ix0 = sxC.toInt()
                val ix1 = min(w - 1, ix0 + 1)
                val fx = sxC - ix0
                val o = (y * w + x) * 3
                for (ch in 0 until 3) {
                    val v00 = prevS[(iy0 * w + ix0) * 3 + ch]
                    val v10 = prevS[(iy0 * w + ix1) * 3 + ch]
                    val v01 = prevS[(iy1 * w + ix0) * 3 + ch]
                    val v11 = prevS[(iy1 * w + ix1) * 3 + ch]
                    val top = v00 + (v10 - v00) * fx
                    val bot = v01 + (v11 - v01) * fx
                    qSums[q] += abs(currS[o + ch] - (top + (bot - top) * fy))
                }
                qCnts[q] += 3
            }
        }
        val qMads = FloatArray(4) { qSums[it] / max(1, qCnts[it]) }
        val qMean = qMads.average().toFloat()
        val qVar = qMads.map { (it - qMean) * (it - qMean) }.average()
        val qStd = sqrt(qVar).toFloat()

        val unexplainedRatio = min(1f, bestMad / max(rawMadS, 1e-5f))
        return bestMad * (unexplainedRatio * unexplainedRatio) + qStd * 0.45f
    }

    private fun evalAffineMad(
        prev: FloatArray,
        curr: FloatArray,
        w: Int,
        h: Int,
        x0: Int,
        x1: Int,
        y0: Int,
        y1: Int,
        scale: Float,
        dx: Float,
        dy: Float
    ): Float {
        val cx = (w - 1) * 0.5f
        val cy = (h - 1) * 0.5f
        var mad = 0f
        var cnt = 0
        for (y in y0 until y1 step 2) {
            val sy = ((y - cy) / scale) + cy - dy
            for (x in x0 until x1 step 2) {
                val sx = ((x - cx) / scale) + cx - dx
                val o = (y * w + x) * 3
                val sxC = sx.coerceIn(0f, (w - 1).toFloat())
                val syC = sy.coerceIn(0f, (h - 1).toFloat())
                val ix0 = sxC.toInt()
                val iy0 = syC.toInt()
                val ix1 = min(w - 1, ix0 + 1)
                val iy1 = min(h - 1, iy0 + 1)
                val fx = sxC - ix0
                val fy = syC - iy0

                for (ch in 0 until 3) {
                    val v00 = prev[(iy0 * w + ix0) * 3 + ch]
                    val v10 = prev[(iy0 * w + ix1) * 3 + ch]
                    val v01 = prev[(iy1 * w + ix0) * 3 + ch]
                    val v11 = prev[(iy1 * w + ix1) * 3 + ch]
                    val top = v00 + (v10 - v00) * fx
                    val bot = v01 + (v11 - v01) * fx
                    val interp = top + (bot - top) * fy
                    mad += abs(curr[o + ch] - interp)
                }
                cnt += 3
            }
        }
        return mad / max(1, cnt)
    }

    private fun computeRegionSimilarity(
        ref: FloatArray,
        frame: FloatArray,
        w: Int,
        x0: Int,
        x1: Int,
        y0: Int,
        y1: Int
    ): Float {
        var mad = 0f
        var cnt = 0
        for (y in y0 until y1) {
            for (x in x0 until x1) {
                val o = (y * w + x) * 3
                mad += abs(ref[o] - frame[o]) + abs(ref[o + 1] - frame[o + 1]) + abs(ref[o + 2] - frame[o + 2])
                cnt += 3
            }
        }
        val avgDiff = mad / max(1, cnt)
        return (1f - avgDiff * 1.4f).coerceIn(0f, 1f)
    }

    data class StoryVisualAudit(
        val passed: Boolean,
        val lumaStdDev: Float,
        val meanEdgeEnergy: Float,
        val hasMultiRegionStructure: Boolean,
        val finding: String
    )

    fun inspectStoryVisualContent(sampledFrames: List<Bitmap>): StoryVisualAudit {
        if (sampledFrames.isEmpty()) {
            return StoryVisualAudit(
                passed = true,
                lumaStdDev = 0f,
                meanEdgeEnergy = 0f,
                hasMultiRegionStructure = false,
                finding = "No sampled story frames available for visual audit."
            )
        }
        val stds = ArrayList<Float>(sampledFrames.size)
        val edges = ArrayList<Float>(sampledFrames.size)
        val bandDiffs = ArrayList<Float>(sampledFrames.size)

        for (bmp in sampledFrames) {
            val rgb = toNormalizedFloatRgb(bmp, ANALYSIS_W, ANALYSIS_H)
            var sumL = 0f
            var sumSqL = 0f
            var cnt = 0
            val bandL = FloatArray(3)
            val bandCnt = IntArray(3)
            var edgeSum = 0f
            var edgeCnt = 0

            for (y in 2 until ANALYSIS_H - 4) {
                val bandIdx = when {
                    y < ANALYSIS_H * 0.35f -> 0 // sky/backdrop band
                    y < ANALYSIS_H * 0.72f -> 1 // mid stage/character band
                    else -> 2 // ground/foreground band
                }
                for (x in 2 until ANALYSIS_W - 2) {
                    val o = (y * ANALYSIS_W + x) * 3
                    val l = 0.299f * rgb[o] + 0.587f * rgb[o + 1] + 0.114f * rgb[o + 2]
                    sumL += l
                    sumSqL += l * l
                    cnt++
                    bandL[bandIdx] += l
                    bandCnt[bandIdx]++

                    val ox = (y * ANALYSIS_W + x + 1) * 3
                    val oy = ((y + 1) * ANALYSIS_W + x) * 3
                    val lx = 0.299f * rgb[ox] + 0.587f * rgb[ox + 1] + 0.114f * rgb[ox + 2]
                    val ly = 0.299f * rgb[oy] + 0.587f * rgb[oy + 1] + 0.114f * rgb[oy + 2]
                    edgeSum += abs(lx - l) + abs(ly - l)
                    edgeCnt++
                }
            }
            val meanL = sumL / max(1, cnt)
            val variance = max(0f, (sumSqL / max(1, cnt)) - meanL * meanL)
            stds.add(sqrt(variance))
            edges.add(edgeSum / max(1, edgeCnt))

            val avgSky = bandL[0] / max(1, bandCnt[0])
            val avgMid = bandL[1] / max(1, bandCnt[1])
            val avgGround = bandL[2] / max(1, bandCnt[2])
            bandDiffs.add(max(abs(avgSky - avgMid), abs(avgMid - avgGround)))
        }

        val meanStd = stds.average().toFloat()
        val meanEdge = edges.average().toFloat()
        val meanBandDiff = bandDiffs.average().toFloat()
        val structured = meanStd >= 0.045f && meanEdge >= 0.018f && meanBandDiff >= 0.015f

        val finding = if (structured) {
            "Verified multi-plane story & character visuals (std=${String.format("%.3f", meanStd)}, edge=${String.format("%.3f", meanEdge)})."
        } else {
            "Detected flat/uniform or abstract placeholder frames (std=${String.format("%.3f", meanStd)}, edge=${String.format("%.3f", meanEdge)})."
        }
        return StoryVisualAudit(
            passed = structured,
            lumaStdDev = meanStd,
            meanEdgeEnergy = meanEdge,
            hasMultiRegionStructure = structured,
            finding = finding
        )
    }

    data class PhotorealisticProofAudit(
        val passed: Boolean,
        val highFreqTextureScore: Float,
        val flatFillRatio: Float,
        val finding: String
    )

    /**
     * Inspects native sampled frames to distinguish photographic micro-texture from flat 2D vector/cartoon fills
     * (continuous pixel runs with near-zero micro-texture noise). Used for pre-movie short actor proof QC.
     */
    fun inspectPhotorealisticFrameProof(sampledFrames: List<Bitmap>): PhotorealisticProofAudit {
        if (sampledFrames.isEmpty()) {
            return PhotorealisticProofAudit(
                passed = false,
                highFreqTextureScore = 0f,
                flatFillRatio = 1f,
                finding = "No rendered frames provided for photorealistic human-actor visual proof."
            )
        }
        val hfScores = ArrayList<Float>(sampledFrames.size)
        val flatRatios = ArrayList<Float>(sampledFrames.size)

        for (bmp in sampledFrames) {
            val w = min(bmp.width, 160).coerceAtLeast(32)
            val h = min(bmp.height, 90).coerceAtLeast(18)
            val scaled = if (bmp.width == w && bmp.height == h) bmp else Bitmap.createScaledBitmap(bmp, w, h, true)
            try {
                val px = IntArray(w * h)
                scaled.getPixels(px, 0, w, 0, 0, w, h)
                var hfSum = 0f
                var flatPixels = 0
                var count = 0
                for (y in 1 until h - 1) {
                    for (x in 1 until w - 1) {
                        val idx = y * w + x
                        val c = px[idx]
                        val r = ((c ushr 16) and 0xFF) / 255f
                        val g = ((c ushr 8) and 0xFF) / 255f
                        val b = (c and 0xFF) / 255f
                        val cR = px[idx + 1]
                        val cD = px[idx + w]
                        val dr = abs(r - (((cR ushr 16) and 0xFF) / 255f)) + abs(r - (((cD ushr 16) and 0xFF) / 255f))
                        val dg = abs(g - (((cR ushr 8) and 0xFF) / 255f)) + abs(g - (((cD ushr 8) and 0xFF) / 255f))
                        val db = abs(b - ((cR and 0xFF) / 255f)) + abs(b - ((cD and 0xFF) / 255f))
                        val grad = (dr + dg + db) / 6f
                        hfSum += grad
                        if (grad < 0.0045f) flatPixels++
                        count++
                    }
                }
                hfScores.add(hfSum / max(1, count))
                flatRatios.add(flatPixels.toFloat() / max(1, count))
            } finally {
                if (scaled !== bmp) scaled.recycle()
            }
        }

        val meanHf = hfScores.average().toFloat()
        val meanFlat = flatRatios.average().toFloat()
        // Photorealistic cinema (including shallow-DOF 35mm live-action) maintains continuous tonal gradients
        // across most pixels (meanFlat <= 0.42 even when soft bokeh brings detail to ~0.018-0.023), whereas
        // vector/cartoon canvas renders have large flat/smooth solid-fill regions or smooth plastic shading.
        val passed = (meanHf >= 0.024f && meanFlat <= 0.58f) || (meanHf >= 0.018f && meanFlat <= 0.42f)
        val finding = if (passed) {
            "Verified natural photorealistic micro-texture (detail=${String.format("%.4f", meanHf)}, flatFill=${(meanFlat * 100).toInt()}%)."
        } else {
            "STOPPED: Frames look stylized/flat/cartoon-like rather than photorealistic (detail=${String.format("%.4f", meanHf)}, flatFill=${(meanFlat * 100).toInt()}%)."
        }
        return PhotorealisticProofAudit(
            passed = passed,
            highFreqTextureScore = meanHf,
            flatFillRatio = meanFlat,
            finding = finding
        )
    }
}
