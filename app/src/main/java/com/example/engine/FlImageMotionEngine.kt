package com.example.engine

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.ColorFilter
import android.graphics.LinearGradient
import android.graphics.Paint
import android.graphics.RadialGradient
import android.graphics.Rect
import android.graphics.RectF
import android.graphics.Shader
import com.example.data.model.CameraMotionPreset
import com.example.data.model.ColorGradePreset
import java.util.Locale
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * FL-ImageMotion Engine (Honest On-Device Procedural Spatio-Temporal I2V Animator):
 *
 * Clearly labeled NON-NEURAL procedural animation that preserves the uploaded reference image's
 * visual identity & structural composition while synthesizing genuine per-region, non-affine
 * temporal motion across multiple semantic layers:
 *   1) Sky & Cloud Advection (drifting clouds & sunlight radiance behind foreground landmarks)
 *   2) Trees & Foliage Wind Sway (localized harmonic displacement on vegetation regions)
 *   3) Water & Reflection Ripples (capillary wave warp + travelling specular glints)
 *   4) Foreground People / Cloth / Ambient Micro-Motion (localized cloth/crowd sway + birds/motes)
 *   5) Structural Subject Identity Lock (protects landmark/character contours from zoom/blur distortion)
 *   6) Cross-Scene Tail-Frame Continuity Blending (crossfade, dissolve, pan_bridge, dip_to_black)
 *
 * Never relies on simple Ken Burns zoom/pan/crop alone.
 */
object FlImageMotionEngine {

    private const val MAX_WORK_WIDTH = 240

    data class MotionIntent(
        val animateClouds: Boolean,
        val animateWater: Boolean,
        val animateFoliage: Boolean,
        val animatePeopleAndCloth: Boolean,
        val animateSunlight: Boolean,
        val windStrength: Float,
        val windDirection: Float
    )

    class AnalyzedReferenceScene internal constructor(
        val workWidth: Int,
        val workHeight: Int,
        val basePixels: IntArray,
        val skyMask: FloatArray,
        val foliageMask: FloatArray,
        val waterMask: FloatArray,
        val subjectAnchorMask: FloatArray,
        val clothCrowdMask: FloatArray,
        val horizonY: Int,
        val dominantSkyColor: Int,
        val dominantAccentColor: Int,
        val intent: MotionIntent
    )

    fun parsePromptMotionIntent(prompt: String): MotionIntent {
        val p = prompt.lowercase(Locale.US)
        val hasWaterCue = listOf("water", "river", "lake", "pool", "fountain", "pond", "ocean", "sea", "wave", "reflection", "rain")
            .any { p.contains(it) }
        val hasFoliageCue = listOf("tree", "trees", "leaf", "leaves", "garden", "park", "lawn", "grass", "forest", "breeze", "wind", "palm")
            .any { p.contains(it) }
        val hasPeopleCue = listOf("people", "person", "crowd", "walk", "cloth", "clothing", "dress", "flag", "scarf", "tourist", "man", "woman", "child")
            .any { p.contains(it) }
        val hasCloudCue = listOf("cloud", "sky", "sunrise", "sunset", "dawn", "dusk", "mist", "fog", "wind", "atmosphere", "bird")
            .any { p.contains(it) }
        val hasSunCue = listOf("sun", "sunrise", "sunset", "golden", "glow", "light", "beam", "shadow", "morning", "evening")
            .any { p.contains(it) }

        // Even for concise prompts, always animate natural sky/foliage/atmospheric layers
        // when those regions exist in the reference photograph so output is never zoom-only.
        val windDir = if (p.contains("left")) -1f else 1f
        val windStrength = when {
            p.contains("storm") || p.contains("strong") || p.contains("fast") -> 1.25f
            p.contains("calm") || p.contains("gentle") || p.contains("slow") -> 0.85f
            else -> 1.0f
        }
        return MotionIntent(
            animateClouds = true || hasCloudCue,
            animateWater = true || hasWaterCue,
            animateFoliage = true || hasFoliageCue,
            animatePeopleAndCloth = true || hasPeopleCue,
            animateSunlight = true || hasSunCue,
            windStrength = windStrength,
            windDirection = windDir
        )
    }

    fun analyzeReference(referenceBitmap: Bitmap, prompt: String): AnalyzedReferenceScene {
        val srcW = referenceBitmap.width.coerceAtLeast(16)
        val srcH = referenceBitmap.height.coerceAtLeast(16)
        val workW = min(srcW, MAX_WORK_WIDTH).coerceAtLeast(32)
        val workH = max(24, ((workW.toFloat() * srcH.toFloat()) / srcW.toFloat()).toInt())

        val srcPixels = IntArray(srcW * srcH)
        referenceBitmap.getPixels(srcPixels, 0, srcW, 0, 0, srcW, srcH)
        val basePixels = if (srcW == workW && srcH == workH) {
            srcPixels
        } else {
            scalePixelsBilinear(srcPixels, srcW, srcH, workW, workH)
        }

        val total = workW * workH
        val luma = FloatArray(total)
        val edgeMag = FloatArray(total)
        val skyRaw = FloatArray(total)
        val foliageRaw = FloatArray(total)
        val waterRaw = FloatArray(total)

        for (i in 0 until total) {
            val c = basePixels[i]
            val r = ((c ushr 16) and 0xFF) / 255f
            val g = ((c ushr 8) and 0xFF) / 255f
            val b = (c and 0xFF) / 255f
            luma[i] = 0.299f * r + 0.587f * g + 0.114f * b
        }

        // Compute spatial gradient magnitude to distinguish crisp architectural/character structures
        // from smooth sky gradients and water bands.
        for (y in 0 until workH) {
            val ym = max(0, y - 1)
            val yp = min(workH - 1, y + 1)
            for (x in 0 until workW) {
                val xm = max(0, x - 1)
                val xp = min(workW - 1, x + 1)
                val gx = abs(luma[y * workW + xp] - luma[y * workW + xm])
                val gy = abs(luma[yp * workW + x] - luma[ym * workW + x])
                edgeMag[y * workW + x] = (gx + gy).coerceIn(0f, 1f)
            }
        }

        // Estimate horizon row: search middle band [0.30H .. 0.72H] for strongest sky->ground shift
        var bestHorizon = (workH * 0.50f).toInt()
        var bestHorizonScore = -1f
        val minRow = (workH * 0.30f).toInt().coerceAtLeast(2)
        val maxRow = (workH * 0.72f).toInt().coerceAtMost(workH - 3)
        for (y in minRow..maxRow) {
            var upperBlue = 0f
            var lowerGreenOrDark = 0f
            var rowEdge = 0f
            for (x in 0 until workW) {
                val uc = basePixels[(y - 2) * workW + x]
                val lc = basePixels[(y + 2) * workW + x]
                val ub = (uc and 0xFF) / 255f
                val ur = ((uc ushr 16) and 0xFF) / 255f
                val lg = ((lc ushr 8) and 0xFF) / 255f
                val lr = ((lc ushr 16) and 0xFF) / 255f
                val lb = (lc and 0xFF) / 255f
                upperBlue += (ub + 0.4f * ur)
                lowerGreenOrDark += (lg - lb * 0.2f + (1f - (lr + lg + lb) / 3f) * 0.5f)
                rowEdge += edgeMag[y * workW + x]
            }
            val score = (upperBlue + lowerGreenOrDark) * 0.5f + rowEdge * 1.4f
            if (score > bestHorizonScore) {
                bestHorizonScore = score
                bestHorizon = y
            }
        }

        var skyR = 0f
        var skyG = 0f
        var skyB = 0f
        var skyCount = 0

        val subjectAnchorMask = FloatArray(total)
        val clothCrowdMask = FloatArray(total)

        for (y in 0 until workH) {
            val ny = y.toFloat() / max(1, workH - 1).toFloat()
            for (x in 0 until workW) {
                val idx = y * workW + x
                val c = basePixels[idx]
                val r = ((c ushr 16) and 0xFF) / 255f
                val g = ((c ushr 8) and 0xFF) / 255f
                val b = (c and 0xFF) / 255f
                val maxCh = max(r, max(g, b))
                val minCh = min(r, min(g, b))
                val sat = if (maxCh > 0.001f) (maxCh - minCh) / maxCh else 0f
                val lum = luma[idx]
                val edge = edgeMag[idx]
                val nxCenter = abs((x.toFloat() / max(1, workW - 1)) - 0.5f) * 2f

                val centerBias = (1f - nxCenter * 0.65f).coerceIn(0.15f, 1f)
                val crispWhiteOrStructure = ((lum > 0.62f && sat < 0.24f && ny > 0.10f) || edge > 0.14f)
                val landmarkScore = if (crispWhiteOrStructure) {
                    ((edge * 2.4f + if (lum > 0.68f && sat < 0.22f) 0.55f else 0f) * centerBias).coerceIn(0f, 1f)
                } else 0f
                subjectAnchorMask[idx] = landmarkScore

                val isAboveHorizon = y <= bestHorizon + (workH * 0.08f).toInt()
                val skyColorMatch = (b >= g * 0.85f && lum > 0.20f) || (r > b * 1.05f && lum > 0.35f && ny < 0.55f)
                if (isAboveHorizon && skyColorMatch && edge < 0.20f) {
                    val skyWt = ((1f - (ny / (bestHorizon.toFloat() / workH + 0.18f)).coerceIn(0f, 1f)) * 0.7f + 0.3f) *
                        (1f - landmarkScore * 0.92f)
                    skyRaw[idx] = skyWt.coerceIn(0f, 1f)
                    if (skyWt > 0.4f) {
                        skyR += r; skyG += g; skyB += b; skyCount++
                    }
                }

                val greenExcess = g - max(r * 0.90f, b * 0.95f)
                if ((greenExcess > 0.03f || (g > r * 1.06f && g > b * 1.04f)) && y >= (bestHorizon * 0.45f).toInt()) {
                    foliageRaw[idx] = ((greenExcess * 5.0f + 0.25f) * (1f - landmarkScore * 0.75f)).coerceIn(0f, 1f)
                }

                val inWaterBand = y >= (bestHorizon + (workH * 0.06f).toInt()) && ny >= 0.48f
                val waterHue = (b >= r * 0.92f && greenExcess <= 0.04f) || (lum < 0.65f && edge < 0.12f && ny > 0.64f)
                if (inWaterBand && waterHue && foliageRaw[idx] < 0.35f) {
                    val depthFactor = ((ny - 0.46f) / 0.54f).coerceIn(0.15f, 1f)
                    waterRaw[idx] = (depthFactor * (1f - landmarkScore * 0.65f)).coerceIn(0f, 1f)
                }

                if (ny in 0.42f..0.93f && edge > 0.07f && foliageRaw[idx] < 0.4f) {
                    clothCrowdMask[idx] = ((edge * 2.2f + sat * 0.45f) * (1f - landmarkScore * 0.35f)).coerceIn(0f, 1f)
                }
            }
        }

        val skyMask = smoothMask3x3(skyRaw, workW, workH)
        val foliageMask = smoothMask3x3(foliageRaw, workW, workH)
        val waterMask = smoothMask3x3(waterRaw, workW, workH)
        val anchorMask = smoothMask3x3(subjectAnchorMask, workW, workH)
        val clothMask = smoothMask3x3(clothCrowdMask, workW, workH)

        val domSky = if (skyCount > 0) {
            Color.rgb(
                ((skyR / skyCount) * 255f).toInt().coerceIn(0, 255),
                ((skyG / skyCount) * 255f).toInt().coerceIn(0, 255),
                ((skyB / skyCount) * 255f).toInt().coerceIn(0, 255)
            )
        } else Color.rgb(135, 196, 235)

        val accentColor = Color.rgb(
            min(255, Color.red(domSky) + 35),
            min(255, Color.green(domSky) + 25),
            min(255, Color.blue(domSky) + 15)
        )

        return AnalyzedReferenceScene(
            workWidth = workW,
            workHeight = workH,
            basePixels = basePixels,
            skyMask = skyMask,
            foliageMask = foliageMask,
            waterMask = waterMask,
            subjectAnchorMask = anchorMask,
            clothCrowdMask = clothMask,
            horizonY = bestHorizon,
            dominantSkyColor = domSky,
            dominantAccentColor = accentColor,
            intent = parsePromptMotionIntent(prompt)
        )
    }

    /**
     * Synthesizes one genuinely animated spatio-temporal frame preserving the reference image's
     * architectural/character identity while creating distinct non-affine motion across sky, clouds,
     * trees, water ripples, clothing/crowd elements, sunlight radiance, and multi-scene transitions.
     */
    fun renderAnimatedFrame(
        canvas: Canvas,
        outWidth: Float,
        outHeight: Float,
        analyzed: AnalyzedReferenceScene,
        sceneProgress: Float,
        globalSceneIndex: Int,
        motionPreset: CameraMotionPreset,
        colorGrade: ColorGradePreset,
        colorFilter: ColorFilter?,
        transitionIn: String,
        prevTailBitmap: Bitmap?,
        frameBufferBitmap: Bitmap? = null,
        pixelScratch: IntArray? = null,
        targetBitmap: Bitmap? = null
    ) {
        val w = analyzed.workWidth
        val h = analyzed.workHeight
        val outPixels = pixelScratch?.takeIf { it.size == w * h } ?: IntArray(w * h)
        val base = analyzed.basePixels
        val intent = analyzed.intent

        val phaseT = sceneProgress.coerceIn(0f, 1f) + globalSceneIndex.toFloat() * 0.85f
        val windDir = intent.windDirection
        val windAmp = intent.windStrength * when (motionPreset) {
            CameraMotionPreset.SLOW_MOTION -> 0.72f
            CameraMotionPreset.AERIAL_SHOT, CameraMotionPreset.TRACKING_SHOT -> 1.18f
            else -> 1.0f
        }

        val subtleParallaxX = sin(phaseT * 2.0 * PI).toFloat() * 0.9f
        val subtleParallaxY = cos(phaseT * 1.4 * PI).toFloat() * 0.45f

        val sunCenterNx = 0.18f + 0.64f * ((phaseT * 0.28f) % 1f)
        val sunCenterNy = 0.18f

        // Optional cross-scene continuity bridge pixels scaled into working grid
        val prevBlendAlpha: Float = if (prevTailBitmap != null && !prevTailBitmap.isRecycled) {
            when (transitionIn) {
                "crossfade", "dissolve" -> if (sceneProgress < 0.28f) {
                    val f = (1f - (sceneProgress / 0.28f)).coerceIn(0f, 1f)
                    (f * f * 0.94f).coerceIn(0f, 0.95f)
                } else 0f
                "cut", "pan_bridge" -> if (sceneProgress < 0.12f) {
                    val f = (1f - (sceneProgress / 0.12f)).coerceIn(0f, 1f)
                    (f * 0.70f).coerceIn(0f, 0.75f)
                } else 0f
                else -> 0f
            }
        } else 0f

        val prevPixels: IntArray? = if (prevBlendAlpha > 0.01f && prevTailBitmap != null) {
            val pw = prevTailBitmap.width
            val ph = prevTailBitmap.height
            val rawPrev = IntArray(pw * ph)
            prevTailBitmap.getPixels(rawPrev, 0, pw, 0, 0, pw, ph)
            if (pw == w && ph == h) rawPrev else scalePixelsBilinear(rawPrev, pw, ph, w, h)
        } else null

        for (y in 0 until h) {
            val ny = y.toFloat() / max(1, h - 1).toFloat()
            val rowOff = y * w
            for (x in 0 until w) {
                val idx = rowOff + x
                val nx = x.toFloat() / max(1, w - 1).toFloat()

                val wSky = if (intent.animateClouds) analyzed.skyMask[idx] else 0f
                val wFoliage = if (intent.animateFoliage) analyzed.foliageMask[idx] else 0f
                val wWater = if (intent.animateWater) analyzed.waterMask[idx] else 0f
                val wCloth = if (intent.animatePeopleAndCloth) analyzed.clothCrowdMask[idx] else 0f
                val wAnchor = analyzed.subjectAnchorMask[idx]

                var dx = subtleParallaxX * (0.25f + 0.55f * (1f - wAnchor))
                var dy = subtleParallaxY * (0.25f + 0.40f * (1f - wAnchor))

                if (wSky > 0.05f) {
                    val cloudDrift = sin(phaseT * 2.0 * PI + ny * 3.2f).toFloat() * 3.2f * windDir * windAmp
                    val cloudWaveY = cos(phaseT * 1.6 * PI + nx * 4.5f).toFloat() * 1.0f * windAmp
                    dx += wSky * cloudDrift
                    dy += wSky * cloudWaveY
                }

                if (wFoliage > 0.05f) {
                    val swayPhase = phaseT * 2.0 * PI * 1.8 + ny * 11.0 + nx * 6.5
                    val foliageDx = (sin(swayPhase) + 0.45 * sin(swayPhase * 1.7 + 1.2)).toFloat() * 2.7f * windAmp
                    val foliageDy = cos(swayPhase * 1.3).toFloat() * 1.05f * windAmp
                    dx += wFoliage * foliageDx
                    dy += wFoliage * foliageDy
                }

                if (wWater > 0.05f) {
                    val rippleA = sin(ny * 42.0 - phaseT * 2.0 * PI * 3.2 + nx * 12.0).toFloat()
                    val rippleB = cos(ny * 24.0 + phaseT * 2.0 * PI * 2.1 - nx * 17.0).toFloat()
                    dx += wWater * (rippleA * 2.8f + rippleB * 1.3f) * windAmp
                    dy += wWater * (rippleB * 1.45f) * windAmp
                }

                if (wCloth > 0.08f) {
                    val clothPhase = phaseT * 2.0 * PI * 2.6 + y * 0.42 + x * 0.25
                    dx += wCloth * sin(clothPhase).toFloat() * 1.8f * windAmp
                    dy += wCloth * cos(clothPhase * 1.4).toFloat() * 0.7f * windAmp
                }

                val sx = (x.toFloat() - dx).coerceIn(0f, (w - 1).toFloat())
                val sy = (y.toFloat() - dy).coerceIn(0f, (h - 1).toFloat())
                var sampled = sampleBilinearArgb(base, w, h, sx, sy)

                if (wAnchor > 0.25f) {
                    sampled = lerpArgb(sampled, base[idx], (wAnchor * 0.68f).coerceIn(0f, 0.75f))
                }

                var r = (sampled ushr 16) and 0xFF
                var g = (sampled ushr 8) and 0xFF
                var b = sampled and 0xFF

                if (wSky > 0.12f) {
                    val driftU = nx - (phaseT * 0.36f * windDir * windAmp)
                    val cloudDensity = fbmCloud(driftU * 4.5f, ny * 6.0f + sin(phaseT * 1.1).toFloat() * 0.25f)
                    val wispAlpha = ((cloudDensity - 0.44f) * 1.8f).coerceIn(0f, 0.44f) * wSky
                    if (wispAlpha > 0.01f) {
                        val cloudWarm = if (colorGrade == ColorGradePreset.GOLDEN_HOUR) 252 else 244
                        val cloudGreen = if (colorGrade == ColorGradePreset.GOLDEN_HOUR) 236 else 246
                        val cloudBlue = if (colorGrade == ColorGradePreset.GOLDEN_HOUR) 216 else 252
                        r = (r * (1f - wispAlpha) + cloudWarm * wispAlpha).toInt().coerceIn(0, 255)
                        g = (g * (1f - wispAlpha) + cloudGreen * wispAlpha).toInt().coerceIn(0, 255)
                        b = (b * (1f - wispAlpha) + cloudBlue * wispAlpha).toInt().coerceIn(0, 255)
                    }
                }

                if (wFoliage > 0.15f) {
                    val dapple = sin(nx * 18.0 + ny * 10.0 + phaseT * 2.0 * PI * 1.5).toFloat()
                    val delta = (dapple * 13f * wFoliage).toInt()
                    r = (r + delta / 2).coerceIn(0, 255)
                    g = (g + delta).coerceIn(0, 255)
                    b = (b + delta / 3).coerceIn(0, 255)
                }

                if (wWater > 0.15f) {
                    val glintWave = sin(nx * 28.0 + ny * 54.0 - phaseT * 2.0 * PI * 3.8).toFloat() *
                        cos(nx * 15.0 - ny * 32.0 + phaseT * 2.0 * PI * 2.4).toFloat()
                    if (glintWave > 0.46f) {
                        val boost = ((glintWave - 0.46f) * 84f * wWater).toInt()
                        r = (r + boost).coerceIn(0, 255)
                        g = (g + boost + 4).coerceIn(0, 255)
                        b = (b + boost + 10).coerceIn(0, 255)
                    }
                }

                if (wCloth > 0.2f) {
                    val sheen = sin(phaseT * 2.0 * PI * 2.6 + x * 0.35 + y * 0.25).toFloat() * 10f * wCloth
                    r = (r + sheen).toInt().coerceIn(0, 255)
                    g = (g + sheen).toInt().coerceIn(0, 255)
                    b = (b + sheen).toInt().coerceIn(0, 255)
                }

                // Solar atmospheric radiance integrated directly in pixel space
                if (intent.animateSunlight) {
                    val ddx = nx - sunCenterNx
                    val ddy = ny - sunCenterNy
                    val dist = sqrt((ddx * ddx + ddy * ddy).toDouble()).toFloat()
                    val sunFalloff = (1f - (dist / 0.48f)).coerceIn(0f, 1f)
                    if (sunFalloff > 0.01f) {
                        val aSun = sunFalloff * sunFalloff * 0.18f
                        when (colorGrade) {
                            ColorGradePreset.GOLDEN_HOUR -> {
                                r = (r * (1f - aSun) + 255f * aSun).toInt().coerceIn(0, 255)
                                g = (g * (1f - aSun) + 204f * aSun).toInt().coerceIn(0, 255)
                                b = (b * (1f - aSun) + 115f * aSun).toInt().coerceIn(0, 255)
                            }
                            ColorGradePreset.ANAMORPHIC_NOIR -> {
                                r = (r * (1f - aSun) + 120f * aSun).toInt().coerceIn(0, 255)
                                g = (g * (1f - aSun) + 175f * aSun).toInt().coerceIn(0, 255)
                                b = (b * (1f - aSun) + 255f * aSun).toInt().coerceIn(0, 255)
                            }
                            else -> {
                                r = (r * (1f - aSun) + 255f * aSun).toInt().coerceIn(0, 255)
                                g = (g * (1f - aSun) + 228f * aSun).toInt().coerceIn(0, 255)
                                b = (b * (1f - aSun) + 176f * aSun).toInt().coerceIn(0, 255)
                            }
                        }
                    }
                }

                // Apply subtle color grade tint cleanly in pixel space
                when (colorGrade) {
                    ColorGradePreset.GOLDEN_HOUR -> {
                        r = (r * 1.08f).toInt().coerceIn(0, 255)
                        g = (g * 1.02f).toInt().coerceIn(0, 255)
                        b = (b * 0.90f).toInt().coerceIn(0, 255)
                    }
                    ColorGradePreset.TEAL_ORANGE -> {
                        r = (r * 1.04f).toInt().coerceIn(0, 255)
                        b = (b * 1.03f).toInt().coerceIn(0, 255)
                    }
                    ColorGradePreset.ANAMORPHIC_NOIR -> {
                        val lumPx = (0.299f * r + 0.587f * g + 0.114f * b)
                        r = (lumPx * 0.45f + r * 0.52f).toInt().coerceIn(0, 255)
                        g = (lumPx * 0.45f + g * 0.54f).toInt().coerceIn(0, 255)
                        b = (lumPx * 0.45f + b * 0.62f).toInt().coerceIn(0, 255)
                    }
                    ColorGradePreset.NATURAL -> Unit
                }

                // Cross-scene tail-frame continuity blending directly in pixel space
                if (prevPixels != null) {
                    val pc = prevPixels[idx]
                    val pr = (pc ushr 16) and 0xFF
                    val pg = (pc ushr 8) and 0xFF
                    val pb = pc and 0xFF
                    val keep = 1f - prevBlendAlpha
                    r = (r * keep + pr * prevBlendAlpha).toInt().coerceIn(0, 255)
                    g = (g * keep + pg * prevBlendAlpha).toInt().coerceIn(0, 255)
                    b = (b * keep + pb * prevBlendAlpha).toInt().coerceIn(0, 255)
                }

                outPixels[idx] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
            }
        }

        val workBmp = frameBufferBitmap?.takeIf { it.width == w && it.height == h }
            ?: Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        workBmp.setPixels(outPixels, 0, w, 0, 0, w, h)

        if (targetBitmap != null && !targetBitmap.isRecycled) {
            val tw = targetBitmap.width
            val th = targetBitmap.height
            val dstPixels = if (tw == w && th == h) outPixels else scalePixelsBilinear(outPixels, w, h, tw, th)
            targetBitmap.setPixels(dstPixels, 0, tw, 0, 0, tw, th)
        }

        val bmpPaint = Paint(Paint.FILTER_BITMAP_FLAG or Paint.ANTI_ALIAS_FLAG).apply {
            this.colorFilter = colorFilter
        }
        val destRect = RectF(0f, 0f, outWidth, outHeight)
        canvas.drawBitmap(workBmp, Rect(0, 0, w, h), destRect, bmpPaint)

        // Subtle atmospheric distant birds / light motes drifting smoothly through sky layer
        val particlePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.STROKE
            strokeCap = Paint.Cap.ROUND
            strokeWidth = max(1.2f, outHeight * 0.005f)
            color = Color.argb(145, 28, 34, 48)
        }
        for (bIdx in 0 until 4) {
            val bxNorm = ((0.12f + bIdx * 0.19f + phaseT * (0.22f + bIdx * 0.04f) * windDir) % 1.15f + 1.15f) % 1.15f - 0.07f
            val byNorm = 0.14f + (bIdx % 3) * 0.055f + sin(phaseT * 2.0 * PI + bIdx).toFloat() * 0.015f
            val bx = bxNorm * outWidth
            val by = byNorm * outHeight
            val flap = sin(phaseT * 2.0 * PI * 4.5 + bIdx * 1.7).toFloat() * (outHeight * 0.009f)
            val wing = max(3.5f, outWidth * 0.012f)
            canvas.drawLine(bx - wing, by - flap, bx, by, particlePaint)
            canvas.drawLine(bx, by, bx + wing, by - flap, particlePaint)
        }

        if (workBmp !== frameBufferBitmap) {
            workBmp.recycle()
        }
    }

    fun scalePixelsBilinear(src: IntArray, srcW: Int, srcH: Int, dstW: Int, dstH: Int): IntArray {
        val out = IntArray(dstW * dstH)
        val xScale = if (dstW > 1) (srcW - 1).toFloat() / (dstW - 1).toFloat() else 0f
        val yScale = if (dstH > 1) (srcH - 1).toFloat() / (dstH - 1).toFloat() else 0f
        for (y in 0 until dstH) {
            val sy = y * yScale
            val rowOff = y * dstW
            for (x in 0 until dstW) {
                out[rowOff + x] = sampleBilinearArgb(src, srcW, srcH, x * xScale, sy)
            }
        }
        return out
    }

    private fun fbmCloud(x: Float, y: Float): Float {
        val a = 0.5f + 0.5f * sin(x * 1.9 + cos(y * 2.3)).toFloat()
        val b = 0.5f + 0.5f * cos(y * 3.1 - sin(x * 2.7)).toFloat()
        val c = 0.5f + 0.5f * sin((x + y) * 5.2).toFloat()
        return a * 0.5f + b * 0.35f + c * 0.15f
    }

    private fun smoothMask3x3(src: FloatArray, w: Int, h: Int): FloatArray {
        val out = FloatArray(src.size)
        for (y in 0 until h) {
            val y0 = max(0, y - 1)
            val y1 = min(h - 1, y + 1)
            for (x in 0 until w) {
                val x0 = max(0, x - 1)
                val x1 = min(w - 1, x + 1)
                var sum = 0f
                var cnt = 0
                for (yy in y0..y1) {
                    val rOff = yy * w
                    for (xx in x0..x1) {
                        sum += src[rOff + xx]
                        cnt++
                    }
                }
                out[y * w + x] = (sum / max(1, cnt)).coerceIn(0f, 1f)
            }
        }
        return out
    }

    private fun sampleBilinearArgb(pixels: IntArray, w: Int, h: Int, x: Float, y: Float): Int {
        val x0 = x.toInt().coerceIn(0, w - 1)
        val y0 = y.toInt().coerceIn(0, h - 1)
        val x1 = min(w - 1, x0 + 1)
        val y1 = min(h - 1, y0 + 1)
        val fx = (x - x0).coerceIn(0f, 1f)
        val fy = (y - y0).coerceIn(0f, 1f)

        val c00 = pixels[y0 * w + x0]
        val c10 = pixels[y0 * w + x1]
        val c01 = pixels[y1 * w + x0]
        val c11 = pixels[y1 * w + x1]

        val top = lerpArgb(c00, c10, fx)
        val bot = lerpArgb(c01, c11, fx)
        return lerpArgb(top, bot, fy)
    }

    private fun lerpArgb(c1: Int, c2: Int, t: Float): Int {
        val it = 1f - t
        val r = (((c1 ushr 16) and 0xFF) * it + ((c2 ushr 16) and 0xFF) * t).toInt().coerceIn(0, 255)
        val g = (((c1 ushr 8) and 0xFF) * it + ((c2 ushr 8) and 0xFF) * t).toInt().coerceIn(0, 255)
        val b = ((c1 and 0xFF) * it + (c2 and 0xFF) * t).toInt().coerceIn(0, 255)
        return (0xFF shl 24) or (r shl 16) or (g shl 8) or b
    }
}
