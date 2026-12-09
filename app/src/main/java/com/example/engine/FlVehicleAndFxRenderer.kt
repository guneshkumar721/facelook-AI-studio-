package com.example.engine

import android.graphics.Canvas
import android.graphics.Color
import android.graphics.ColorFilter
import android.graphics.LinearGradient
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RadialGradient
import android.graphics.RectF
import android.graphics.Shader
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.sin

/**
 * Renders action thriller environments (Neon Expressway, Dockyard Arena, Suspension Bridge),
 * articulated 2.5D sport motorcycle & armored pursuit cars with spinning wheels/headlight beams,
 * highway motion-streak parallax, and melee combat shockwave/motion-trail VFX.
 */
object FlVehicleAndFxRenderer {

    fun drawActionLocationSet(
        canvas: Canvas,
        w: Float,
        h: Float,
        direction: FlDirectorEngine.SceneDirection,
        tSec: Float,
        colorFilter: ColorFilter?
    ): Boolean {
        val groundY = h * 0.72f
        when (direction.location) {
            FlDirectorEngine.LocationType.HIGHWAY_NIGHT,
            FlDirectorEngine.LocationType.CITY_BRIDGE_CHASE -> {
                val isBridge = direction.location == FlDirectorEngine.LocationType.CITY_BRIDGE_CHASE
                val isChase = direction.sequenceType == FlDirectorEngine.ActionSequenceType.MOTORCYCLE_ENTRY ||
                    direction.sequenceType == FlDirectorEngine.ActionSequenceType.CAR_CHASE
                val scrollSpeed = if (isChase) 420f else 48f

                // Distant city towers silhouette scrolling across horizon
                val bldPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                    color = Color.rgb(12, 18, 34)
                    this.colorFilter = colorFilter
                }
                val winPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                    color = Color.argb(145, 56, 189, 248)
                }
                for (i in 0 until 12) {
                    val wrapW = w * 1.4f
                    val bx = ((i * w * 0.14f - (tSec * scrollSpeed * 0.18f)) % wrapW + wrapW) % wrapW - w * 0.2f
                    val bh = h * (0.14f + ((i * 29) % 18) / 100f)
                    val bw = w * (0.075f + (i % 3) * 0.02f)
                    canvas.drawRect(bx, groundY - bh, bx + bw, groundY, bldPaint)
                    canvas.drawRect(bx + 4f, groundY - bh + 8f, bx + bw - 4f, groundY - bh + 12f, winPaint)
                }

                if (isBridge) {
                    // Suspension bridge towers & steel cables
                    val steelPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                        color = Color.rgb(28, 38, 58)
                        strokeWidth = 4f
                        this.colorFilter = colorFilter
                    }
                    val cablePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                        color = Color.argb(175, 100, 116, 139)
                        strokeWidth = 1.6f
                        style = Paint.Style.STROKE
                    }
                    for (tIdx in 0..2) {
                        val wrapW = w * 1.35f
                        val tx = ((tIdx * w * 0.52f - (tSec * scrollSpeed * 0.45f)) % wrapW + wrapW) % wrapW - w * 0.12f
                        canvas.drawRect(tx - 8f, h * 0.16f, tx + 8f, groundY, steelPaint)
                        canvas.drawRect(tx - 24f, h * 0.28f, tx + 24f, h * 0.31f, steelPaint)
                        val cablePath = Path().apply {
                            moveTo(tx - w * 0.28f, h * 0.42f)
                            quadTo(tx - w * 0.14f, h * 0.26f, tx, h * 0.18f)
                            quadTo(tx + w * 0.14f, h * 0.26f, tx + w * 0.28f, h * 0.42f)
                        }
                        canvas.drawPath(cablePath, cablePaint)
                    }
                }

                // Highway barrier rail & sodium streetlights
                val railPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                    color = Color.rgb(42, 54, 76)
                    this.colorFilter = colorFilter
                }
                canvas.drawRect(0f, groundY - h * 0.055f, w, groundY - h * 0.028f, railPaint)
                val polePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                    color = Color.rgb(30, 40, 58)
                    strokeWidth = 3f
                }
                val glowPaint = Paint(Paint.ANTI_ALIAS_FLAG)
                for (l in 0 until 6) {
                    val wrapW = w * 1.25f
                    val lx = ((l * (wrapW / 6f) - (tSec * scrollSpeed * 0.72f)) % wrapW + wrapW) % wrapW - w * 0.1f
                    canvas.drawLine(lx, groundY - h * 0.03f, lx, h * 0.26f, polePaint)
                    canvas.drawLine(lx, h * 0.26f, lx + 16f, h * 0.29f, polePaint)
                    glowPaint.shader = RadialGradient(
                        lx + 16f, h * 0.30f, h * 0.11f,
                        intArrayOf(Color.argb(150, 251, 191, 36), Color.TRANSPARENT),
                        null, Shader.TileMode.CLAMP
                    )
                    canvas.drawCircle(lx + 16f, h * 0.30f, h * 0.11f, glowPaint)
                }

                // Wet Asphalt Road + Speed Dash Lane Markers
                val roadPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                    shader = LinearGradient(
                        0f, groundY, 0f, h,
                        Color.rgb(16, 22, 34), Color.rgb(6, 9, 16), Shader.TileMode.CLAMP
                    )
                    this.colorFilter = colorFilter
                }
                canvas.drawRect(0f, groundY, w, h, roadPaint)

                val dashPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                    color = Color.argb(200, 250, 204, 21)
                }
                val dashStep = w * 0.16f
                val dashShift = (tSec * scrollSpeed) % dashStep
                var dx = -dashStep + (dashStep - dashShift)
                while (dx < w + dashStep) {
                    canvas.drawRoundRect(
                        RectF(dx, h * 0.84f, dx + w * 0.085f, h * 0.855f),
                        3f, 3f, dashPaint
                    )
                    dx += dashStep
                }
                // Cyan/crimson wet asphalt reflection streaks
                val streakPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                    color = Color.argb(54, 34, 211, 238)
                }
                canvas.drawRect(0f, groundY + 4f, w, groundY + 12f, streakPaint)
                return true
            }

            FlDirectorEngine.LocationType.DOCKYARD_WAREHOUSE -> {
                // Industrial Steel Columns, Overhead Spotlights & Concrete Arena Floor
                val backWallPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                    shader = LinearGradient(
                        0f, h * 0.15f, 0f, groundY,
                        Color.rgb(16, 22, 36), Color.rgb(28, 34, 48), Shader.TileMode.CLAMP
                    )
                    this.colorFilter = colorFilter
                }
                canvas.drawRect(0f, h * 0.18f, w, groundY, backWallPaint)

                // Corrugated steel beams & cargo container silhouettes
                val girderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                    color = Color.rgb(36, 44, 62)
                    this.colorFilter = colorFilter
                }
                for (c in 0 until 5) {
                    val cx = w * (0.08f + c * 0.22f)
                    canvas.drawRect(cx, h * 0.14f, cx + w * 0.025f, groundY, girderPaint)
                }
                // Cargo containers on left/right wings
                val containerBlue = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                    color = Color.rgb(24, 52, 78)
                    this.colorFilter = colorFilter
                }
                val containerRed = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                    color = Color.rgb(88, 28, 36)
                    this.colorFilter = colorFilter
                }
                canvas.drawRect(0f, groundY - h * 0.24f, w * 0.15f, groundY, containerBlue)
                canvas.drawRect(w * 0.85f, groundY - h * 0.24f, w, groundY, containerRed)

                // Overhead sweeping arena spotlights
                for (s in 0..1) {
                    val sx = w * (0.28f + s * 0.44f)
                    val sway = sin(tSec * 1.4f + s * 2f) * w * 0.08f
                    val cone = Path().apply {
                        moveTo(sx - 6f, h * 0.14f)
                        lineTo(sx + 6f, h * 0.14f)
                        lineTo(sx + sway + w * 0.14f, groundY + h * 0.08f)
                        lineTo(sx + sway - w * 0.14f, groundY + h * 0.08f)
                        close()
                    }
                    val conePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                        shader = LinearGradient(
                            sx, h * 0.14f, sx + sway, groundY,
                            Color.argb(95, 186, 230, 253), Color.argb(12, 56, 189, 248), Shader.TileMode.CLAMP
                        )
                    }
                    canvas.drawPath(cone, conePaint)
                }

                // Wet concrete floor
                val floorPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                    shader = LinearGradient(
                        0f, groundY, 0f, h,
                        Color.rgb(24, 30, 42), Color.rgb(10, 12, 20), Shader.TileMode.CLAMP
                    )
                    this.colorFilter = colorFilter
                }
                canvas.drawRect(0f, groundY, w, h, floorPaint)
                return true
            }

            else -> return false
        }
    }

    /**
     * Draws a high-speed 2.5D sport motorcycle with articulated leaning rider, spinning wheels,
     * roaring exhaust trail, and volumetric sweeping headlight cone.
     */
    fun drawMotorcycleSequence(
        canvas: Canvas,
        w: Float,
        h: Float,
        progress: Float,
        localTimeSec: Float,
        globalTimeSec: Float,
        hero: FlDirectorEngine.CastMember,
        isSpeaking: Boolean,
        mouthOpenness: Float,
        colorFilter: ColorFilter?
    ) {
        val roadY = h * 0.81f
        val easeX = -0.18f + progress * 1.24f
        val bikeX = w * easeX.coerceIn(0.16f, 0.78f)
        val wheelBounce = sin(globalTimeSec * 22f) * 2.2f
        val bikeY = roadY + wheelBounce
        val bikeScale = h * 0.34f
        val wheelR = bikeScale * 0.25f

        // Ground shadow under bike
        val shadowPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.argb(150, 2, 4, 8) }
        canvas.drawOval(
            RectF(bikeX - bikeScale * 0.72f, roadY + wheelR * 0.55f, bikeX + bikeScale * 0.76f, roadY + wheelR * 1.15f),
            shadowPaint
        )

        // Exhaust blue-orange afterburner flame at rear muffler
        val flameLen = bikeScale * (0.34f + 0.16f * sin(globalTimeSec * 36f))
        val exhaustPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            shader = LinearGradient(
                bikeX - bikeScale * 0.56f, bikeY + wheelR * 0.1f,
                bikeX - bikeScale * 0.56f - flameLen, bikeY + wheelR * 0.1f,
                Color.argb(225, 251, 146, 60), Color.TRANSPARENT, Shader.TileMode.CLAMP
            )
        }
        val flamePath = Path().apply {
            moveTo(bikeX - bikeScale * 0.52f, bikeY - wheelR * 0.06f)
            lineTo(bikeX - bikeScale * 0.52f - flameLen, bikeY + wheelR * 0.08f)
            lineTo(bikeX - bikeScale * 0.52f, bikeY + wheelR * 0.20f)
            close()
        }
        canvas.drawPath(flamePath, exhaustPaint)

        // Volumetric Headlight Beam cutting ahead
        val beamCone = Path().apply {
            moveTo(bikeX + bikeScale * 0.44f, bikeY - bikeScale * 0.26f)
            lineTo(bikeX + bikeScale * 2.3f, bikeY - bikeScale * 0.62f)
            lineTo(bikeX + bikeScale * 2.3f, roadY + wheelR * 0.9f)
            lineTo(bikeX + bikeScale * 0.44f, bikeY - bikeScale * 0.12f)
            close()
        }
        val beamPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            shader = LinearGradient(
                bikeX + bikeScale * 0.44f, bikeY,
                bikeX + bikeScale * 2.2f, bikeY,
                Color.argb(145, 224, 247, 250), Color.TRANSPARENT, Shader.TileMode.CLAMP
            )
        }
        canvas.drawPath(beamCone, beamPaint)

        // Rear & Front Spinning Wheels with metallic spokes
        drawSpinningWheel(canvas, bikeX - bikeScale * 0.42f, bikeY + wheelR * 0.28f, wheelR, globalTimeSec * 22f, Color.rgb(56, 189, 248))
        drawSpinningWheel(canvas, bikeX + bikeScale * 0.44f, bikeY + wheelR * 0.28f, wheelR, globalTimeSec * 22f, Color.rgb(56, 189, 248))

        // Sportbike Chassis, Fairing & Windshield
        val fairingPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            shader = LinearGradient(
                bikeX - bikeScale * 0.4f, bikeY - bikeScale * 0.42f,
                bikeX + bikeScale * 0.45f, bikeY + wheelR * 0.2f,
                Color.rgb(22, 34, 54), Color.rgb(12, 18, 30), Shader.TileMode.CLAMP
            )
            this.colorFilter = colorFilter
        }
        val bikeBody = Path().apply {
            moveTo(bikeX - bikeScale * 0.56f, bikeY - bikeScale * 0.14f)
            lineTo(bikeX - bikeScale * 0.14f, bikeY - bikeScale * 0.22f)
            lineTo(bikeX + bikeScale * 0.14f, bikeY - bikeScale * 0.36f)
            lineTo(bikeX + bikeScale * 0.50f, bikeY - bikeScale * 0.28f)
            lineTo(bikeX + bikeScale * 0.36f, bikeY + wheelR * 0.16f)
            lineTo(bikeX - bikeScale * 0.34f, bikeY + wheelR * 0.18f)
            close()
        }
        canvas.drawPath(bikeBody, fairingPaint)

        // Neon cyan sport stripe on fairing & front fork
        val stripePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = hero.accentClothColor
            strokeWidth = max(2.2f, bikeScale * 0.03f)
            strokeCap = Paint.Cap.ROUND
        }
        canvas.drawLine(
            bikeX - bikeScale * 0.12f, bikeY - bikeScale * 0.18f,
            bikeX + bikeScale * 0.38f, bikeY - bikeScale * 0.22f,
            stripePaint
        )
        canvas.drawLine(
            bikeX + bikeScale * 0.26f, bikeY - bikeScale * 0.42f,
            bikeX + bikeScale * 0.44f, bikeY + wheelR * 0.28f,
            Paint(stripePaint).apply { color = Color.rgb(148, 163, 184); strokeWidth = max(3f, bikeScale * 0.045f) }
        )

        // Articulated Leaning Hero Rider crouched over the fuel tank
        val torsoBaseX = bikeX - bikeScale * 0.16f
        val torsoBaseY = bikeY - bikeScale * 0.22f
        val chestX = bikeX + bikeScale * 0.04f
        val chestY = bikeY - bikeScale * 0.49f

        val jacketPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            shader = LinearGradient(
                torsoBaseX, torsoBaseY, chestX, chestY,
                hero.primaryOutfitColor, Color.rgb(46, 62, 86), Shader.TileMode.CLAMP
            )
            strokeWidth = bikeScale * 0.17f
            strokeCap = Paint.Cap.ROUND
            this.colorFilter = colorFilter
        }
        // Leg crouched down to footpeg
        val legPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.rgb(24, 30, 42)
            strokeWidth = bikeScale * 0.11f
            strokeCap = Paint.Cap.ROUND
        }
        canvas.drawLine(torsoBaseX, torsoBaseY, torsoBaseX + bikeScale * 0.12f, bikeY - bikeScale * 0.02f, legPaint)
        canvas.drawLine(torsoBaseX + bikeScale * 0.12f, bikeY - bikeScale * 0.02f, torsoBaseX + bikeScale * 0.04f, bikeY + wheelR * 0.16f, legPaint)

        // Leaning torso + reaching arm gripping handlebars
        canvas.drawLine(torsoBaseX, torsoBaseY, chestX, chestY, jacketPaint)
        val armPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = hero.primaryOutfitColor
            strokeWidth = bikeScale * 0.085f
            strokeCap = Paint.Cap.ROUND
        }
        canvas.drawLine(chestX, chestY, bikeX + bikeScale * 0.26f, bikeY - bikeScale * 0.42f, armPaint)

        // Rider head & flowing hair/eyes looking fiercely forward + lip sync
        val headX = chestX + bikeScale * 0.10f
        val headY = chestY - bikeScale * 0.14f
        val headR = bikeScale * 0.12f
        canvas.drawCircle(headX, headY, headR, Paint(Paint.ANTI_ALIAS_FLAG).apply { color = hero.skinColor; this.colorFilter = colorFilter })
        // Hair swept back by wind
        val hairPath = Path().apply {
            moveTo(headX - headR * 1.35f, headY - headR * 0.1f)
            quadTo(headX - headR * 0.4f, headY - headR * 1.25f, headX + headR * 0.85f, headY - headR * 0.35f)
            quadTo(headX, headY - headR * 0.65f, headX - headR * 1.35f, headY - headR * 0.1f)
            close()
        }
        canvas.drawPath(hairPath, Paint(Paint.ANTI_ALIAS_FLAG).apply { color = hero.hairColor })
        // Bright determined eye + mouth movement if speaking
        canvas.drawCircle(headX + headR * 0.48f, headY - headR * 0.12f, max(1.6f, headR * 0.14f), Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.WHITE })
        canvas.drawCircle(headX + headR * 0.52f, headY - headR * 0.12f, max(1.0f, headR * 0.08f), Paint(Paint.ANTI_ALIAS_FLAG).apply { color = hero.eyeColor })
        if (isSpeaking && mouthOpenness > 0.08f) {
            canvas.drawOval(
                RectF(headX + headR * 0.28f, headY + headR * 0.28f, headX + headR * 0.68f, headY + headR * (0.38f + mouthOpenness * 0.22f)),
                Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.rgb(112, 26, 36) }
            )
        }
    }

    /**
     * Draws an intense dual-vehicle highway car chase: Hero's interceptor coupe weaving to close in on
     * Villain's dark armored muscle car, with spinning wheels, headlights, brake trails & collision sparks.
     */
    fun drawCarChaseSequence(
        canvas: Canvas,
        w: Float,
        h: Float,
        progress: Float,
        globalTimeSec: Float,
        hero: FlDirectorEngine.CastMember,
        villain: FlDirectorEngine.CastMember?,
        colorFilter: ColorFilter?
    ) {
        val roadY = h * 0.82f
        val weaveHero = sin(globalTimeSec * 4.2f) * h * 0.025f
        val weaveVillain = cos(globalTimeSec * 3.7f) * h * 0.030f

        val villainX = w * (0.66f + 0.08f * sin(progress * PI.toFloat() * 2f))
        val heroX = w * (0.28f + 0.14f * sin(progress * PI.toFloat() * 1.6f))
        val carW = w * 0.27f
        val carH = h * 0.15f

        // 1. Lead Car: Villain's dark matte armored coupe (crimson taillights + smoked glass)
        drawPursuitCar(
            canvas = canvas,
            cx = villainX,
            baseY = roadY - h * 0.02f + weaveVillain,
            carW = carW * 1.04f,
            carH = carH,
            bodyColorTop = Color.rgb(34, 18, 24),
            bodyColorBot = Color.rgb(16, 10, 14),
            accentColor = villain?.accentClothColor ?: Color.rgb(225, 29, 72),
            tailGlowColor = Color.rgb(239, 68, 68),
            headlightColor = Color.rgb(254, 240, 138),
            globalTimeSec = globalTimeSec,
            colorFilter = colorFilter
        )

        // 2. Pursuing Car: Hero's sleek cyan-striped interceptor coupe with bright beams
        drawPursuitCar(
            canvas = canvas,
            cx = heroX,
            baseY = roadY + h * 0.015f + weaveHero,
            carW = carW,
            carH = carH,
            bodyColorTop = Color.rgb(28, 52, 82),
            bodyColorBot = Color.rgb(12, 22, 38),
            accentColor = hero.accentClothColor,
            tailGlowColor = Color.rgb(56, 189, 248),
            headlightColor = Color.rgb(224, 247, 250),
            globalTimeSec = globalTimeSec,
            colorFilter = colorFilter
        )

        // Side-swipe collision sparks when cars surge close together
        val gap = villainX - heroX
        if (gap < carW * 1.28f || abs(sin(progress * PI.toFloat() * 5f)) > 0.72f) {
            val sparkX = (heroX + villainX) * 0.5f
            val sparkY = roadY - carH * 0.25f
            drawImpactSparks(canvas, sparkX, sparkY, max(16f, carH * 0.65f), globalTimeSec, Color.rgb(251, 191, 36))
        }
    }

    private fun drawPursuitCar(
        canvas: Canvas,
        cx: Float,
        baseY: Float,
        carW: Float,
        carH: Float,
        bodyColorTop: Int,
        bodyColorBot: Int,
        accentColor: Int,
        tailGlowColor: Int,
        headlightColor: Int,
        globalTimeSec: Float,
        colorFilter: ColorFilter?
    ) {
        val wheelR = carH * 0.34f
        // Ground shadow
        canvas.drawOval(
            RectF(cx - carW * 0.54f, baseY - wheelR * 0.3f, cx + carW * 0.54f, baseY + wheelR * 0.75f),
            Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.argb(165, 2, 4, 8) }
        )

        // Forward Headlight Beam Cone
        val beam = Path().apply {
            moveTo(cx + carW * 0.48f, baseY - carH * 0.36f)
            lineTo(cx + carW * 1.65f, baseY - carH * 0.70f)
            lineTo(cx + carW * 1.65f, baseY + wheelR * 0.55f)
            lineTo(cx + carW * 0.48f, baseY - carH * 0.14f)
            close()
        }
        canvas.drawPath(
            beam,
            Paint(Paint.ANTI_ALIAS_FLAG).apply {
                shader = LinearGradient(
                    cx + carW * 0.48f, baseY, cx + carW * 1.6f, baseY,
                    Color.argb(115, Color.red(headlightColor), Color.green(headlightColor), Color.blue(headlightColor)),
                    Color.TRANSPARENT,
                    Shader.TileMode.CLAMP
                )
            }
        )

        // Main aerodynamic sports body chassis
        val chassis = Path().apply {
            moveTo(cx - carW * 0.48f, baseY - carH * 0.08f)
            lineTo(cx - carW * 0.50f, baseY - carH * 0.54f)
            lineTo(cx - carW * 0.22f, baseY - carH * 0.62f)
            lineTo(cx - carW * 0.06f, baseY - carH * 1.02f) // fastback cabin
            lineTo(cx + carW * 0.18f, baseY - carH * 1.00f)
            lineTo(cx + carW * 0.34f, baseY - carH * 0.56f)
            lineTo(cx + carW * 0.50f, baseY - carH * 0.42f)
            lineTo(cx + carW * 0.48f, baseY - carH * 0.08f)
            close()
        }
        val bodyPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            shader = LinearGradient(cx, baseY - carH, cx, baseY, bodyColorTop, bodyColorBot, Shader.TileMode.CLAMP)
            this.colorFilter = colorFilter
        }
        canvas.drawPath(chassis, bodyPaint)

        // Cabin Windshield & Driver Silhouette
        val glass = Path().apply {
            moveTo(cx - carW * 0.18f, baseY - carH * 0.60f)
            lineTo(cx - carW * 0.04f, baseY - carH * 0.94f)
            lineTo(cx + carW * 0.16f, baseY - carH * 0.92f)
            lineTo(cx + carW * 0.28f, baseY - carH * 0.58f)
            close()
        }
        canvas.drawPath(glass, Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.rgb(66, 98, 134) })
        // Visible driver head behind windshield
        canvas.drawCircle(cx + carW * 0.04f, baseY - carH * 0.72f, carH * 0.12f, Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.rgb(18, 22, 32) })

        // Racing accent stripe + rear taillight + headlight
        canvas.drawLine(
            cx - carW * 0.44f, baseY - carH * 0.36f,
            cx + carW * 0.42f, baseY - carH * 0.32f,
            Paint(Paint.ANTI_ALIAS_FLAG).apply { color = accentColor; strokeWidth = max(2f, carH * 0.07f) }
        )
        canvas.drawCircle(cx - carW * 0.48f, baseY - carH * 0.42f, max(2.5f, carH * 0.09f), Paint(Paint.ANTI_ALIAS_FLAG).apply { color = tailGlowColor })
        canvas.drawCircle(cx + carW * 0.48f, baseY - carH * 0.30f, max(2.5f, carH * 0.09f), Paint(Paint.ANTI_ALIAS_FLAG).apply { color = headlightColor })

        // Spinning Front & Rear Wheels
        drawSpinningWheel(canvas, cx - carW * 0.30f, baseY, wheelR, globalTimeSec * 24f, accentColor)
        drawSpinningWheel(canvas, cx + carW * 0.31f, baseY, wheelR, globalTimeSec * 24f, accentColor)
    }

    private fun drawSpinningWheel(
        canvas: Canvas,
        wx: Float,
        wy: Float,
        radius: Float,
        angleRad: Float,
        rimAccent: Int
    ) {
        val tirePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.rgb(14, 16, 22) }
        val rimPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.rgb(168, 178, 194) }
        val spokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = rimAccent
            strokeWidth = max(1.4f, radius * 0.12f)
        }
        canvas.drawCircle(wx, wy, radius, tirePaint)
        canvas.drawCircle(wx, wy, radius * 0.60f, rimPaint)
        for (s in 0 until 3) {
            val a = angleRad + s * (PI.toFloat() / 3f)
            val dx = cos(a) * radius * 0.54f
            val dy = sin(a) * radius * 0.54f
            canvas.drawLine(wx - dx, wy - dy, wx + dx, wy + dy, spokePaint)
        }
    }

    /**
     * Draws kinetic combat strike arc trails & shockwave sparks during melee fight impact peaks.
     */
    fun drawCombatImpactVfx(
        canvas: Canvas,
        impactX: Float,
        impactY: Float,
        scale: Float,
        impactStrength: Float,
        globalTimeSec: Float
    ) {
        if (impactStrength <= 0.05f) return
        // Sweeping cyan/white kinetic motion arc
        val arcPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.argb((185 * impactStrength).toInt().coerceIn(0, 255), 103, 232, 249)
            style = Paint.Style.STROKE
            strokeWidth = max(2.2f, scale * 0.04f)
            strokeCap = Paint.Cap.ROUND
        }
        val r = scale * 0.28f
        canvas.drawArc(
            RectF(impactX - r, impactY - r * 0.7f, impactX + r, impactY + r * 0.7f),
            -48f, 115f, false, arcPaint
        )
        drawImpactSparks(canvas, impactX, impactY, r * 0.9f, globalTimeSec, Color.rgb(253, 224, 71), impactStrength)
    }

    private fun drawImpactSparks(
        canvas: Canvas,
        cx: Float,
        cy: Float,
        radius: Float,
        tSec: Float,
        sparkColor: Int,
        alphaScale: Float = 1f
    ) {
        val corePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            shader = RadialGradient(
                cx, cy, radius,
                intArrayOf(
                    Color.argb((210 * alphaScale).toInt().coerceIn(0, 255), 255, 255, 255),
                    Color.argb((160 * alphaScale).toInt().coerceIn(0, 255), Color.red(sparkColor), Color.green(sparkColor), Color.blue(sparkColor)),
                    Color.TRANSPARENT
                ),
                floatArrayOf(0f, 0.45f, 1f),
                Shader.TileMode.CLAMP
            )
        }
        canvas.drawCircle(cx, cy, radius, corePaint)

        val rayPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.argb((220 * alphaScale).toInt().coerceIn(0, 255), Color.red(sparkColor), Color.green(sparkColor), Color.blue(sparkColor))
            strokeWidth = max(1.8f, radius * 0.08f)
            strokeCap = Paint.Cap.ROUND
        }
        for (i in 0 until 8) {
            val a = i * (PI.toFloat() * 0.25f) + sin(tSec * 14f) * 0.2f
            val r0 = radius * 0.24f
            val r1 = radius * (0.75f + 0.25f * ((i % 2)))
            canvas.drawLine(
                cx + cos(a) * r0, cy + sin(a) * r0,
                cx + cos(a) * r1, cy + sin(a) * r1,
                rayPaint
            )
        }
    }
}
