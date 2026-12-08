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
import com.example.data.model.CameraMotionPreset
import com.example.data.model.ColorGradePreset
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin

/**
 * FL-CharacterStage Renderer (On-Device 2.5D Animated Cinema Pipeline — Non-Neural):
 * Renders complete multi-plane architectural/environmental sets, camera framing transforms,
 * persistent cast identities (Hero, Heroine, Supporting), facial acting (eyebrows, eye gaze,
 * blinking, emotional expressions), audio-locked lip-sync mouths, articulated limb/cloth motion,
 * atmospheric weather/lighting, and timed dialogue subtitles.
 *
 * Completely eliminates abstract circle/geometric placeholders.
 */
object FlCharacterStageRenderer {

    data class MouthState(
        val activeSpeakerId: String?,
        val activeLine: FlDirectorEngine.DialogueTurn?,
        val openness: Float,
        val widthMod: Float
    )

    fun evaluateLipSyncAtTime(
        direction: FlDirectorEngine.SceneDirection,
        localTimeSec: Float,
        speechEnvelope: FloatArray? = null,
        envelopeFps: Int = 24,
        sceneStartOffsetSec: Float = 0f
    ): MouthState {
        val activeTurn = direction.dialogues.firstOrNull { turn ->
            localTimeSec >= turn.startSec && localTimeSec <= turn.endSec
        } ?: return MouthState(null, null, 0f, 1f)

        val envAmp = if (speechEnvelope != null && speechEnvelope.isNotEmpty()) {
            val globalSec = sceneStartOffsetSec + localTimeSec
            val idx = (globalSec * envelopeFps).toInt().coerceIn(0, speechEnvelope.lastIndex)
            speechEnvelope[idx].coerceIn(0f, 1f)
        } else {
            val turnDur = (activeTurn.endSec - activeTurn.startSec).coerceAtLeast(0.4f)
            val turnT = ((localTimeSec - activeTurn.startSec) / turnDur).coerceIn(0f, 1f)
            val wordCount = activeTurn.text.split(Regex("\\s+")).count { it.isNotBlank() }.coerceAtLeast(3)
            val syllableFreq = (wordCount / turnDur) * 2.1f
            val rawWave = abs(sin(turnT * turnDur * syllableFreq * PI.toFloat())) *
                (0.65f + 0.35f * sin(turnT * turnDur * 9.5f))
            val ramp = min(1f, min(turnT * 8f, (1f - turnT) * 8f)).coerceAtLeast(0f)
            (rawWave * ramp).coerceIn(0.08f, 1f)
        }

        val wMod = 0.85f + 0.35f * sin(localTimeSec * 14.3f)
        return MouthState(
            activeSpeakerId = activeTurn.speakerId,
            activeLine = activeTurn,
            openness = envAmp.coerceIn(0.05f, 1f),
            widthMod = wMod.coerceIn(0.7f, 1.25f)
        )
    }

    fun renderSceneFrame(
        canvas: Canvas,
        w: Float,
        h: Float,
        progress: Float,
        sceneIndex: Int,
        cast: List<FlDirectorEngine.CastMember>,
        direction: FlDirectorEngine.SceneDirection,
        motionPreset: CameraMotionPreset,
        colorGrade: ColorGradePreset,
        colorFilter: ColorFilter?,
        speechEnvelope: FloatArray? = null,
        sceneStartOffsetSec: Float = 0f
    ) {
        val localTimeSec = progress.coerceIn(0f, 1f) * direction.durationSec.toFloat()
        val globalTimeSec = sceneStartOffsetSec + localTimeSec
        val mouthState = evaluateLipSyncAtTime(
            direction = direction,
            localTimeSec = localTimeSec,
            speechEnvelope = speechEnvelope,
            sceneStartOffsetSec = sceneStartOffsetSec
        )

        // 1. Compute real camera framing & pan/zoom trajectory based on ShotFraming + CameraMotionPreset
        val cam = computeCameraTransform(
            w = w,
            h = h,
            progress = progress,
            direction = direction,
            cast = cast,
            motionPreset = motionPreset,
            activeSpeakerId = mouthState.activeSpeakerId
        )

        // 2. Draw sky, moon/sun, mountains/skyline & lighting atmosphere (slow far parallax)
        drawSkyAndAtmosphere(canvas, w, h, direction, globalTimeSec, cam.panFracX, colorFilter)

        // 3. Camera world space transform for architectural set & articulated actors
        canvas.save()
        canvas.translate(cam.pivotX, cam.pivotY)
        canvas.scale(cam.zoom, cam.zoom)
        canvas.translate(-cam.focusX, -cam.focusY)

        // Architectural set (arches, balustrade, lamps, street wet reflections)
        drawLocationArchitecture(canvas, w, h, direction, globalTimeSec, colorFilter)

        // Cast members in depth order (focused speaker slightly forward)
        val castMap = cast.associateBy { it.id }
        val sortedPerformances = direction.performances.sortedBy { perf ->
            if (perf.characterId == mouthState.activeSpeakerId) 1 else 0
        }
        for (perf in sortedPerformances) {
            val actor = castMap[perf.characterId] ?: continue
            val isSpeaking = mouthState.activeSpeakerId == actor.id
            val actorMouthOpen = if (isSpeaking) mouthState.openness else 0f
            val actorMouthWidth = if (isSpeaking) mouthState.widthMod else 1f
            drawArticulatedCharacter(
                canvas = canvas,
                stageW = w,
                stageH = h,
                actor = actor,
                perf = perf,
                direction = direction,
                localTimeSec = localTimeSec,
                globalTimeSec = globalTimeSec,
                mouthOpenness = actorMouthOpen,
                mouthWidthMod = actorMouthWidth,
                isSpeaking = isSpeaking,
                colorFilter = colorFilter
            )
        }

        // Foreground atmospheric particles (rain, flower petals, fireflies, valley mist)
        drawWeatherAndParticles(canvas, w, h, direction, globalTimeSec, colorFilter)

        canvas.restore()

        // 4. Depth-of-field radial bokeh & cinematic vignette
        drawCinematicVignetteAndGrading(canvas, w, h, direction, motionPreset, colorGrade)

        // 5. Cinema letterbox + Dialogue Subtitles (actual character dialogue, never debug HUD)
        drawLetterboxAndSubtitles(
            canvas = canvas,
            w = w,
            h = h,
            progress = progress,
            direction = direction,
            mouthState = mouthState
        )

        // 6. Scene opening transition
        if (progress < 0.14f && direction.transitionIn == "dip_to_black") {
            val alpha = ((1f - progress / 0.14f) * 230f).toInt().coerceIn(0, 255)
            canvas.drawColor(Color.argb(alpha, 5, 7, 14))
        }
    }

    private data class CameraTransform(
        val zoom: Float,
        val focusX: Float,
        val focusY: Float,
        val pivotX: Float,
        val pivotY: Float,
        val panFracX: Float
    )

    private fun computeCameraTransform(
        w: Float,
        h: Float,
        progress: Float,
        direction: FlDirectorEngine.SceneDirection,
        cast: List<FlDirectorEngine.CastMember>,
        motionPreset: CameraMotionPreset,
        activeSpeakerId: String?
    ): CameraTransform {
        val targetSpeakerId = when (direction.shotFraming) {
            FlDirectorEngine.ShotFraming.CLOSE_UP_HERO -> "cast_hero"
            FlDirectorEngine.ShotFraming.CLOSE_UP_HEROINE -> "cast_heroine"
            else -> activeSpeakerId ?: direction.performances.firstOrNull()?.characterId ?: "cast_hero"
        }
        val focusPerf = direction.performances.firstOrNull { it.characterId == targetSpeakerId }
            ?: direction.performances.firstOrNull()
        val targetX = w * (focusPerf?.stageX ?: 0.5f)
        val faceTargetY = h * 0.44f

        val ease = 3f * progress * progress - 2f * progress * progress * progress
        val camZoomDelta = when (motionPreset) {
            CameraMotionPreset.DOLLY_MOVEMENT, CameraMotionPreset.CINEMATIC_ZOOM -> 0.12f * ease
            CameraMotionPreset.WIDE_ANGLE, CameraMotionPreset.AERIAL_SHOT -> -0.05f * ease
            else -> 0.06f * ease
        }
        val camPanX = when (motionPreset) {
            CameraMotionPreset.TRACKING_SHOT, CameraMotionPreset.PAN_AND_TILT -> (ease - 0.5f) * w * 0.09f
            else -> (ease - 0.5f) * w * 0.03f
        }

        return when (direction.shotFraming) {
            FlDirectorEngine.ShotFraming.WIDE_ESTABLISHING -> CameraTransform(
                zoom = (1.0f + camZoomDelta * 0.6f).coerceIn(0.92f, 1.25f),
                focusX = w * 0.50f + camPanX,
                focusY = h * 0.52f,
                pivotX = w * 0.50f,
                pivotY = h * 0.52f,
                panFracX = (camPanX / max(1f, w))
            )
            FlDirectorEngine.ShotFraming.TWO_SHOT_MEDIUM -> CameraTransform(
                zoom = (1.28f + camZoomDelta).coerceIn(1.15f, 1.55f),
                focusX = w * 0.50f + camPanX * 0.7f,
                focusY = h * 0.48f,
                pivotX = w * 0.50f,
                pivotY = h * 0.50f,
                panFracX = (camPanX / max(1f, w))
            )
            FlDirectorEngine.ShotFraming.CLOSE_UP_HERO,
            FlDirectorEngine.ShotFraming.CLOSE_UP_HEROINE -> CameraTransform(
                zoom = (1.88f + camZoomDelta * 1.1f).coerceIn(1.75f, 2.30f),
                focusX = targetX + (ease - 0.5f) * w * 0.015f,
                focusY = faceTargetY,
                pivotX = w * 0.50f,
                pivotY = h * 0.45f,
                panFracX = (targetX / max(1f, w) - 0.5f)
            )
            FlDirectorEngine.ShotFraming.OVER_THE_SHOULDER -> CameraTransform(
                zoom = (1.52f + camZoomDelta * 0.8f).coerceIn(1.38f, 1.78f),
                focusX = targetX,
                focusY = h * 0.45f,
                pivotX = w * 0.54f,
                pivotY = h * 0.47f,
                panFracX = (targetX / max(1f, w) - 0.5f) * 0.6f
            )
            FlDirectorEngine.ShotFraming.TRACKING_WALK -> CameraTransform(
                zoom = 1.18f,
                focusX = w * (0.42f + 0.16f * ease),
                focusY = h * 0.52f,
                pivotX = w * 0.50f,
                pivotY = h * 0.52f,
                panFracX = (ease - 0.5f) * 0.25f
            )
            FlDirectorEngine.ShotFraming.LOW_ANGLE_HEROIC -> CameraTransform(
                zoom = (1.35f + camZoomDelta).coerceIn(1.22f, 1.65f),
                focusX = w * 0.50f + camPanX * 0.5f,
                focusY = h * 0.42f,
                pivotX = w * 0.50f,
                pivotY = h * 0.48f,
                panFracX = (camPanX / max(1f, w))
            )
        }
    }

    private fun drawSkyAndAtmosphere(
        canvas: Canvas,
        w: Float,
        h: Float,
        direction: FlDirectorEngine.SceneDirection,
        tSec: Float,
        panFracX: Float,
        colorFilter: ColorFilter?
    ) {
        val (skyTop, skyMid, skyHorizon) = when (direction.timeOfDay) {
            FlDirectorEngine.TimeOfDay.DAWN -> Triple(
                Color.rgb(26, 36, 78), Color.rgb(120, 74, 114), Color.rgb(245, 168, 108)
            )
            FlDirectorEngine.TimeOfDay.GOLDEN_HOUR -> Triple(
                Color.rgb(34, 62, 116), Color.rgb(196, 114, 72), Color.rgb(252, 206, 128)
            )
            FlDirectorEngine.TimeOfDay.TWILIGHT -> Triple(
                Color.rgb(14, 24, 58), Color.rgb(58, 48, 102), Color.rgb(198, 106, 98)
            )
            FlDirectorEngine.TimeOfDay.MOONLIGHT -> Triple(
                Color.rgb(8, 16, 42), Color.rgb(20, 38, 78), Color.rgb(44, 78, 122)
            )
            FlDirectorEngine.TimeOfDay.RAIN_NIGHT -> Triple(
                Color.rgb(10, 14, 28), Color.rgb(22, 32, 56), Color.rgb(38, 56, 82)
            )
        }

        val skyPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            this.colorFilter = colorFilter
            shader = LinearGradient(
                0f, 0f, 0f, h * 0.72f,
                intArrayOf(skyTop, skyMid, skyHorizon),
                floatArrayOf(0f, 0.55f, 1f),
                Shader.TileMode.CLAMP
            )
        }
        canvas.drawRect(0f, 0f, w, h, skyPaint)

        // Stars in night scenes
        if (direction.timeOfDay == FlDirectorEngine.TimeOfDay.MOONLIGHT ||
            direction.timeOfDay == FlDirectorEngine.TimeOfDay.TWILIGHT
        ) {
            val starPaint = Paint(Paint.ANTI_ALIAS_FLAG)
            for (s in 0 until 26) {
                val sx = ((s * 73 + 19) % 100) / 100f * w - panFracX * w * 0.1f
                val sy = ((s * 41 + 7) % 45) / 100f * h
                val twinkle = 120 + (110f * abs(sin(tSec * (1.2f + s * 0.13f) + s))).toInt()
                starPaint.color = Color.argb(twinkle.coerceIn(60, 240), 235, 244, 255)
                canvas.drawCircle(sx, sy, if (s % 4 == 0) 1.8f else 1.1f, starPaint)
            }
        }

        // Celestial Moon / Sun disc with soft atmospheric glow
        val orbX = w * 0.78f - panFracX * w * 0.15f
        val orbY = h * if (direction.timeOfDay == FlDirectorEngine.TimeOfDay.GOLDEN_HOUR) 0.30f else 0.20f
        val orbR = min(w, h) * 0.068f
        val isSun = direction.timeOfDay == FlDirectorEngine.TimeOfDay.GOLDEN_HOUR || direction.timeOfDay == FlDirectorEngine.TimeOfDay.DAWN
        val orbCore = if (isSun) Color.rgb(255, 232, 168) else Color.rgb(240, 246, 255)
        val orbGlow = if (isSun) Color.argb(120, 255, 165, 84) else Color.argb(110, 148, 198, 255)

        val glowPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            shader = RadialGradient(
                orbX, orbY, orbR * 3.8f,
                intArrayOf(orbGlow, Color.TRANSPARENT),
                floatArrayOf(0f, 1f),
                Shader.TileMode.CLAMP
            )
        }
        canvas.drawCircle(orbX, orbY, orbR * 3.8f, glowPaint)
        val corePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = orbCore }
        canvas.drawCircle(orbX, orbY, orbR, corePaint)

        // Drifting layered clouds
        val cloudAlpha = if (direction.weather == FlDirectorEngine.WeatherEffect.RAIN) 115 else 72
        val cloudColor = if (isSun) Color.argb(cloudAlpha, 252, 214, 186) else Color.argb(cloudAlpha, 146, 174, 214)
        val cloudPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = cloudColor
            this.colorFilter = colorFilter
        }
        for (c in 0 until 4) {
            val baseCx = ((c * 0.29f + tSec * 0.012f * (1 + c % 2)) % 1.3f - 0.15f) * w
            val cy = h * (0.13f + (c % 3) * 0.075f)
            val cw = w * (0.14f + (c % 2) * 0.06f)
            val ch = h * 0.045f
            canvas.drawOval(RectF(baseCx - cw, cy - ch, baseCx + cw, cy + ch), cloudPaint)
            canvas.drawOval(RectF(baseCx - cw * 0.55f, cy - ch * 1.45f, baseCx + cw * 0.55f, cy + ch * 0.5f), cloudPaint)
        }
    }

    private fun drawLocationArchitecture(
        canvas: Canvas,
        w: Float,
        h: Float,
        direction: FlDirectorEngine.SceneDirection,
        tSec: Float,
        colorFilter: ColorFilter?
    ) {
        val horizonY = if (direction.shotFraming == FlDirectorEngine.ShotFraming.LOW_ANGLE_HEROIC) h * 0.72f else h * 0.66f

        // Distant silhouette mountains / skyline
        val skylinePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            this.colorFilter = colorFilter
            color = when (direction.location) {
                FlDirectorEngine.LocationType.CYBER_AVENUE -> Color.rgb(18, 22, 46)
                FlDirectorEngine.LocationType.MOUNTAIN_VALLEY -> Color.rgb(24, 42, 66)
                else -> Color.rgb(20, 28, 52)
            }
        }
        val ridgePath = Path()
        ridgePath.moveTo(-w * 0.2f, horizonY)
        when (direction.location) {
            FlDirectorEngine.LocationType.MOUNTAIN_VALLEY -> {
                ridgePath.lineTo(w * 0.12f, horizonY - h * 0.24f)
                ridgePath.lineTo(w * 0.34f, horizonY - h * 0.09f)
                ridgePath.lineTo(w * 0.56f, horizonY - h * 0.27f)
                ridgePath.lineTo(w * 0.80f, horizonY - h * 0.11f)
                ridgePath.lineTo(w * 1.05f, horizonY - h * 0.22f)
                ridgePath.lineTo(w * 1.2f, horizonY)
            }
            FlDirectorEngine.LocationType.PALACE_COURTYARD, FlDirectorEngine.LocationType.ROOFTOP_TERRACE -> {
                // Distant domes & minaret silhouettes + city blocks
                val buildings = floatArrayOf(0.05f, 0.16f, 0.28f, 0.44f, 0.62f, 0.78f, 0.90f)
                for ((bIdx, bx) in buildings.withIndex()) {
                    val bw = w * 0.08f
                    val bh = h * (0.10f + (bIdx % 3) * 0.05f)
                    canvas.drawRect(bx * w, horizonY - bh, bx * w + bw, horizonY, skylinePaint)
                    if (bIdx == 1 || bIdx == 5) {
                        canvas.drawCircle(bx * w + bw * 0.5f, horizonY - bh, bw * 0.42f, skylinePaint)
                    }
                }
            }
            else -> {
                val towers = floatArrayOf(0.02f, 0.14f, 0.25f, 0.39f, 0.55f, 0.70f, 0.84f, 0.95f)
                for ((tIdx, tx) in towers.withIndex()) {
                    val tw = w * 0.09f
                    val th = h * (0.15f + (tIdx % 4) * 0.07f)
                    canvas.drawRect(tx * w, horizonY - th, tx * w + tw, horizonY, skylinePaint)
                    val winPaint = Paint().apply {
                        color = if (direction.location == FlDirectorEngine.LocationType.CYBER_AVENUE) {
                            if (tIdx % 2 == 0) Color.argb(140, 34, 211, 238) else Color.argb(140, 244, 114, 182)
                        } else {
                            Color.argb(115, 252, 204, 118)
                        }
                    }
                    for (wy in 1..4) {
                        val yPos = horizonY - th + wy * (th * 0.2f)
                        canvas.drawRect(tx * w + tw * 0.25f, yPos, tx * w + tw * 0.42f, yPos + 4f, winPaint)
                        canvas.drawRect(tx * w + tw * 0.58f, yPos, tx * w + tw * 0.75f, yPos + 4f, winPaint)
                    }
                }
            }
        }
        ridgePath.close()
        canvas.drawPath(ridgePath, skylinePaint)

        // Foreground stage floor / terrace tiles / courtyard or reflective rain street
        val floorPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            this.colorFilter = colorFilter
            shader = LinearGradient(
                0f, horizonY, 0f, h * 1.15f,
                when (direction.location) {
                    FlDirectorEngine.LocationType.MOUNTAIN_VALLEY -> intArrayOf(Color.rgb(28, 72, 48), Color.rgb(16, 40, 28))
                    FlDirectorEngine.LocationType.RAIN_STREET -> intArrayOf(Color.rgb(24, 30, 44), Color.rgb(12, 16, 26))
                    else -> intArrayOf(Color.rgb(40, 36, 54), Color.rgb(18, 16, 28))
                },
                null,
                Shader.TileMode.CLAMP
            )
        }
        canvas.drawRect(-w * 0.3f, horizonY, w * 1.3f, h * 1.3f, floorPaint)

        // Terrace railing or Courtyard Arches + Warm Hanging Lanterns
        if (direction.location == FlDirectorEngine.LocationType.ROOFTOP_TERRACE ||
            direction.location == FlDirectorEngine.LocationType.PALACE_COURTYARD
        ) {
            val railPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                color = Color.rgb(66, 56, 76)
                strokeWidth = max(3f, h * 0.012f)
            }
            val railTop = horizonY - h * 0.075f
            canvas.drawLine(-w * 0.2f, railTop, w * 1.2f, railTop, railPaint)
            val step = w * 0.07f
            var px = -w * 0.1f
            while (px <= w * 1.1f) {
                canvas.drawLine(px, railTop, px, horizonY, railPaint)
                px += step
            }
            if (direction.location == FlDirectorEngine.LocationType.PALACE_COURTYARD) {
                // Side framing heritage arches
                val archPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.rgb(52, 40, 58) }
                canvas.drawRect(-w * 0.1f, h * 0.10f, w * 0.11f, horizonY, archPaint)
                canvas.drawRect(w * 0.89f, h * 0.10f, w * 1.1f, horizonY, archPaint)
            }
        }

        // Practical Warm Lanterns / Streetlamps casting glowing pools onto the stage
        val lanternXs = floatArrayOf(w * 0.15f, w * 0.85f)
        for ((lIdx, lx) in lanternXs.withIndex()) {
            val sway = sin(tSec * 1.6f + lIdx) * 4f
            val ly = if (direction.location == FlDirectorEngine.LocationType.ROOFTOP_TERRACE) h * 0.24f else h * 0.30f
            val polePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                color = Color.rgb(34, 32, 42)
                strokeWidth = 3.5f
            }
            if (direction.location == FlDirectorEngine.LocationType.ROOFTOP_TERRACE ||
                direction.location == FlDirectorEngine.LocationType.LANTERN_CAFE
            ) {
                canvas.drawLine(lx, 0f, lx + sway, ly, polePaint)
            } else {
                canvas.drawLine(lx, horizonY, lx, ly, polePaint)
            }
            val haloPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                shader = RadialGradient(
                    lx + sway, ly, min(w, h) * 0.16f,
                    intArrayOf(Color.argb(175, 255, 198, 96), Color.argb(45, 255, 150, 62), Color.TRANSPARENT),
                    floatArrayOf(0f, 0.45f, 1f),
                    Shader.TileMode.CLAMP
                )
            }
            canvas.drawCircle(lx + sway, ly, min(w, h) * 0.16f, haloPaint)
            val bulbPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.rgb(255, 236, 178) }
            canvas.drawRoundRect(
                RectF(lx + sway - 7f, ly - 10f, lx + sway + 7f, ly + 10f),
                4f, 4f, bulbPaint
            )

            // Wet street / terrace floor reflection sheen
            val reflPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                color = Color.argb(42, 255, 196, 98)
            }
            canvas.drawOval(RectF(lx - 26f, horizonY + h * 0.03f, lx + 26f, horizonY + h * 0.10f), reflPaint)
        }
    }

    private fun drawArticulatedCharacter(
        canvas: Canvas,
        stageW: Float,
        stageH: Float,
        actor: FlDirectorEngine.CastMember,
        perf: FlDirectorEngine.ActorPerformance,
        direction: FlDirectorEngine.SceneDirection,
        localTimeSec: Float,
        globalTimeSec: Float,
        mouthOpenness: Float,
        mouthWidthMod: Float,
        isSpeaking: Boolean,
        colorFilter: ColorFilter?
    ) {
        val groundY = if (direction.shotFraming == FlDirectorEngine.ShotFraming.LOW_ANGLE_HEROIC) {
            stageH * 0.78f
        } else {
            stageH * 0.74f
        }
        val charHeight = when (actor.role) {
            FlDirectorEngine.CastRole.HERO -> stageH * 0.50f
            FlDirectorEngine.CastRole.SUPPORTING -> stageH * 0.51f
            FlDirectorEngine.CastRole.HEROINE -> stageH * 0.47f
        }

        // Compute subtle blocking translation if walking
        val walkOffsetX = if (perf.pose == FlDirectorEngine.ActorPose.WALKING) {
            val dirSign = if (perf.facingDirection == 0) 1f else perf.facingDirection.toFloat()
            sin(localTimeSec * 0.45f) * stageW * 0.045f * dirSign
        } else 0f

        val cx = stageW * perf.stageX + walkOffsetX
        val breathOffset = sin(globalTimeSec * 2.2f + actor.name.hashCode()) * (charHeight * 0.006f)
        val stridePhase = if (perf.pose == FlDirectorEngine.ActorPose.WALKING) sin(globalTimeSec * 5.2f) else 0f

        val footY = groundY
        val hipY = footY - charHeight * 0.42f + breathOffset
        val shoulderY = footY - charHeight * 0.74f + breathOffset
        val headCenterY = footY - charHeight * 0.875f + breathOffset
        val headRadius = charHeight * 0.095f
        val shoulderHalfW = charHeight * (if (actor.gender == FlDirectorEngine.Gender.MALE) 0.125f else 0.105f)
        val hipHalfW = charHeight * (if (actor.gender == FlDirectorEngine.Gender.MALE) 0.088f else 0.096f)

        val facing = when {
            perf.facingDirection != 0 -> perf.facingDirection.toFloat()
            cx < stageW * 0.5f -> 1f
            else -> -1f
        }

        // Ground contact shadow
        val shadowPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.argb(110, 4, 6, 12) }
        canvas.drawOval(RectF(cx - shoulderHalfW * 1.2f, footY - 5f, cx + shoulderHalfW * 1.2f, footY + 7f), shadowPaint)

        // Back flowing hair & flowing dupatta/scarf for Heroine or scarf character
        val windWave = sin(globalTimeSec * 2.7f + perf.stageX * 3f) * (charHeight * 0.035f)
        if (actor.hairStyle == FlDirectorEngine.HairStyle.LONG_FLOWING) {
            val hairBackPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                color = actor.hairColor
                this.colorFilter = colorFilter
            }
            val backHair = Path().apply {
                moveTo(cx - headRadius * 0.95f, headCenterY - headRadius * 0.3f)
                quadTo(
                    cx - headRadius * 1.45f - facing * windWave * 0.4f,
                    shoulderY + charHeight * 0.10f,
                    cx - headRadius * 1.10f - facing * windWave * 0.7f,
                    shoulderY + charHeight * 0.22f
                )
                lineTo(cx + headRadius * 1.05f - facing * windWave * 0.4f, shoulderY + charHeight * 0.20f)
                quadTo(
                    cx + headRadius * 1.35f,
                    shoulderY + charHeight * 0.06f,
                    cx + headRadius * 0.95f,
                    headCenterY - headRadius * 0.3f
                )
                close()
            }
            canvas.drawPath(backHair, hairBackPaint)
        }

        // Flowing Dupatta / Scarf behind torso
        if (actor.outfitStyle == FlDirectorEngine.OutfitStyle.FLOWING_ANARKALI ||
            actor.outfitStyle == FlDirectorEngine.OutfitStyle.TRENCH_SCARF
        ) {
            val scarfPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                color = actor.accentClothColor
                alpha = 230
                this.colorFilter = colorFilter
            }
            val scarfPath = Path().apply {
                moveTo(cx - shoulderHalfW * facing * 0.8f, shoulderY)
                quadTo(
                    cx - facing * (shoulderHalfW * 1.8f + abs(windWave) * 1.1f),
                    hipY + windWave * 0.4f,
                    cx - facing * (shoulderHalfW * 2.4f + abs(windWave) * 1.5f),
                    footY - charHeight * 0.14f + windWave
                )
                lineTo(cx - facing * (shoulderHalfW * 1.4f + abs(windWave) * 0.8f), footY - charHeight * 0.16f + windWave)
                quadTo(cx - facing * shoulderHalfW * 0.9f, hipY, cx + shoulderHalfW * facing * 0.2f, shoulderY + 6f)
                close()
            }
            canvas.drawPath(scarfPath, scarfPaint)
        }

        // Legs / Shoes
        val trouserPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = darkenColor(actor.secondaryOutfitColor, 0.25f)
            strokeWidth = charHeight * 0.072f
            strokeCap = Paint.Cap.ROUND
            this.colorFilter = colorFilter
        }
        val shoePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.rgb(22, 18, 22) }
        val leftFootX = cx - hipHalfW * 0.55f + stridePhase * (charHeight * 0.08f)
        val rightFootX = cx + hipHalfW * 0.55f - stridePhase * (charHeight * 0.08f)
        canvas.drawLine(cx - hipHalfW * 0.45f, hipY, leftFootX, footY - 4f, trouserPaint)
        canvas.drawLine(cx + hipHalfW * 0.45f, hipY, rightFootX, footY - 4f, trouserPaint)
        canvas.drawOval(RectF(leftFootX - 8f, footY - 7f, leftFootX + 10f, footY + 3f), shoePaint)
        canvas.drawOval(RectF(rightFootX - 8f, footY - 7f, rightFootX + 10f, footY + 3f), shoePaint)

        // Torso & Costume (Anarkali flared skirt for heroine, tailored Sherwani/Jacket for hero/supporting)
        val outfitPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = actor.primaryOutfitColor
            this.colorFilter = colorFilter
        }
        val torsoPath = Path().apply {
            moveTo(cx - shoulderHalfW, shoulderY)
            lineTo(cx + shoulderHalfW, shoulderY)
            if (actor.outfitStyle == FlDirectorEngine.OutfitStyle.FLOWING_ANARKALI) {
                lineTo(cx + hipHalfW * 1.65f, footY - charHeight * 0.11f)
                lineTo(cx - hipHalfW * 1.65f, footY - charHeight * 0.11f)
            } else {
                lineTo(cx + hipHalfW, hipY + charHeight * 0.09f)
                lineTo(cx - hipHalfW, hipY + charHeight * 0.09f)
            }
            close()
        }
        canvas.drawPath(torsoPath, outfitPaint)

        // Inner shirt / collar / embroidery detail
        val trimPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = actor.secondaryOutfitColor
            this.colorFilter = colorFilter
        }
        val collarPath = Path().apply {
            moveTo(cx - headRadius * 0.48f, shoulderY)
            lineTo(cx + headRadius * 0.48f, shoulderY)
            lineTo(cx + facing * headRadius * 0.12f, shoulderY + charHeight * 0.13f)
            close()
        }
        canvas.drawPath(collarPath, trimPaint)

        // Gold/cyan border trim on heroine tunic or hero pocket accent
        val accentPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = actor.accentClothColor
            strokeWidth = 2.5f
            style = Paint.Style.STROKE
        }
        if (actor.outfitStyle == FlDirectorEngine.OutfitStyle.FLOWING_ANARKALI) {
            val hemY = footY - charHeight * 0.12f
            canvas.drawLine(cx - hipHalfW * 1.6f, hemY, cx + hipHalfW * 1.6f, hemY, accentPaint)
        } else {
            canvas.drawLine(
                cx + facing * shoulderHalfW * 0.25f, shoulderY + charHeight * 0.07f,
                cx + facing * shoulderHalfW * 0.58f, shoulderY + charHeight * 0.07f,
                accentPaint
            )
        }

        // Neck
        val skinPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = actor.skinColor
            this.colorFilter = colorFilter
        }
        val neckShadowPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = darkenColor(actor.skinColor, 0.14f)
            this.colorFilter = colorFilter
        }
        canvas.drawRect(cx - headRadius * 0.30f, headCenterY + headRadius * 0.55f, cx + headRadius * 0.30f, shoulderY + 5f, neckShadowPaint)

        // Articulated Arms & Expressive Gestures
        drawArticulatedArms(
            canvas = canvas,
            cx = cx,
            shoulderY = shoulderY,
            shoulderHalfW = shoulderHalfW,
            charHeight = charHeight,
            facing = facing,
            actor = actor,
            perf = perf,
            globalTimeSec = globalTimeSec,
            stridePhase = stridePhase,
            isSpeaking = isSpeaking,
            mouthOpenness = mouthOpenness,
            skinPaint = skinPaint,
            sleeveColor = actor.primaryOutfitColor,
            colorFilter = colorFilter
        )

        // Head & Expressive Face
        drawExpressiveHead(
            canvas = canvas,
            cx = cx,
            headCenterY = headCenterY,
            headRadius = headRadius,
            facing = facing,
            actor = actor,
            emotion = perf.emotion,
            globalTimeSec = globalTimeSec,
            mouthOpenness = mouthOpenness,
            mouthWidthMod = mouthWidthMod,
            isSpeaking = isSpeaking,
            colorFilter = colorFilter
        )
    }

    private fun drawArticulatedArms(
        canvas: Canvas,
        cx: Float,
        shoulderY: Float,
        shoulderHalfW: Float,
        charHeight: Float,
        facing: Float,
        actor: FlDirectorEngine.CastMember,
        perf: FlDirectorEngine.ActorPerformance,
        globalTimeSec: Float,
        stridePhase: Float,
        isSpeaking: Boolean,
        mouthOpenness: Float,
        skinPaint: Paint,
        sleeveColor: Int,
        colorFilter: ColorFilter?
    ) {
        val armPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = darkenColor(sleeveColor, 0.08f)
            strokeWidth = charHeight * 0.056f
            strokeCap = Paint.Cap.ROUND
            this.colorFilter = colorFilter
        }
        val handR = charHeight * 0.028f
        val armLen = charHeight * 0.25f

        val lShX = cx - shoulderHalfW * 0.92f
        val rShX = cx + shoulderHalfW * 0.92f
        val shY = shoulderY + charHeight * 0.025f

        val talkLift = if (isSpeaking) (0.3f + mouthOpenness * 0.7f) * sin(globalTimeSec * 4.8f) else 0f

        // Compute front/rear wrist coordinates driven by Pose + Speaking cadence
        val (lElbowX, lElbowY, lHandX, lHandY, rElbowX, rElbowY, rHandX, rHandY) = when (perf.pose) {
            FlDirectorEngine.ActorPose.HAND_ON_HEART -> {
                val heartX = cx + facing * shoulderHalfW * 0.15f
                val heartY = shoulderY + charHeight * 0.11f
                if (facing >= 0) {
                    ArmCoords(
                        lShX - charHeight * 0.03f, shY + armLen * 0.45f, lShX - charHeight * 0.02f, shY + armLen * 0.88f,
                        rShX + charHeight * 0.05f, shY + armLen * 0.42f, heartX, heartY
                    )
                } else {
                    ArmCoords(
                        lShX - charHeight * 0.05f, shY + armLen * 0.42f, heartX, heartY,
                        rShX + charHeight * 0.03f, shY + armLen * 0.45f, rShX + charHeight * 0.02f, shY + armLen * 0.88f
                    )
                }
            }
            FlDirectorEngine.ActorPose.REACHING_HAND -> {
                val reachX = cx + facing * charHeight * 0.28f
                val reachY = shoulderY + charHeight * 0.12f + sin(globalTimeSec * 2.1f) * 4f
                if (facing >= 0) {
                    ArmCoords(
                        lShX - charHeight * 0.02f, shY + armLen * 0.48f, lShX, shY + armLen * 0.92f,
                        rShX + charHeight * 0.11f, shY + armLen * 0.35f, reachX, reachY
                    )
                } else {
                    ArmCoords(
                        lShX - charHeight * 0.11f, shY + armLen * 0.35f, reachX, reachY,
                        rShX + charHeight * 0.02f, shY + armLen * 0.48f, rShX, shY + armLen * 0.92f
                    )
                }
            }
            FlDirectorEngine.ActorPose.GESTURING_TALK -> {
                val gestX = cx + facing * (charHeight * 0.20f + talkLift * charHeight * 0.03f)
                val gestY = shoulderY + charHeight * 0.13f - abs(talkLift) * charHeight * 0.05f
                if (facing >= 0) {
                    ArmCoords(
                        lShX - charHeight * 0.02f, shY + armLen * 0.48f, lShX + charHeight * 0.02f, shY + armLen * 0.88f,
                        rShX + charHeight * 0.08f, shY + armLen * 0.40f, gestX, gestY
                    )
                } else {
                    ArmCoords(
                        lShX - charHeight * 0.08f, shY + armLen * 0.40f, gestX, gestY,
                        rShX + charHeight * 0.02f, shY + armLen * 0.48f, rShX - charHeight * 0.02f, shY + armLen * 0.88f
                    )
                }
            }
            FlDirectorEngine.ActorPose.EMBRACING_CLOSE -> {
                val reachX = cx + facing * charHeight * 0.22f
                val reachY = shoulderY + charHeight * 0.08f
                if (facing >= 0) {
                    ArmCoords(
                        lShX, shY + armLen * 0.45f, lShX + charHeight * 0.04f, shY + armLen * 0.85f,
                        rShX + charHeight * 0.09f, shY + armLen * 0.34f, reachX, reachY
                    )
                } else {
                    ArmCoords(
                        lShX - charHeight * 0.09f, shY + armLen * 0.34f, reachX, reachY,
                        rShX, shY + armLen * 0.45f, rShX - charHeight * 0.04f, shY + armLen * 0.85f
                    )
                }
            }
            FlDirectorEngine.ActorPose.WALKING -> ArmCoords(
                lShX - charHeight * 0.03f - stridePhase * charHeight * 0.05f, shY + armLen * 0.48f,
                lShX - stridePhase * charHeight * 0.09f, shY + armLen * 0.90f,
                rShX + charHeight * 0.03f + stridePhase * charHeight * 0.05f, shY + armLen * 0.48f,
                rShX + stridePhase * charHeight * 0.09f, shY + armLen * 0.90f
            )
            else -> ArmCoords(
                lShX - charHeight * 0.03f, shY + armLen * 0.48f, lShX - charHeight * 0.01f, shY + armLen * 0.92f,
                rShX + charHeight * 0.03f, shY + armLen * 0.48f,
                rShX + facing * (if (isSpeaking) charHeight * 0.14f else charHeight * 0.02f),
                shY + armLen * (if (isSpeaking) 0.56f - abs(talkLift) * 0.12f else 0.90f)
            )
        }

        // Draw left & right upper + forearm segments + hands
        canvas.drawLine(lShX, shY, lElbowX, lElbowY, armPaint)
        canvas.drawLine(lElbowX, lElbowY, lHandX, lHandY, armPaint)
        canvas.drawCircle(lHandX, lHandY, handR, skinPaint)

        canvas.drawLine(rShX, shY, rElbowX, rElbowY, armPaint)
        canvas.drawLine(rElbowX, rElbowY, rHandX, rHandY, armPaint)
        canvas.drawCircle(rHandX, rHandY, handR, skinPaint)
    }

    private data class ArmCoords(
        val lx1: Float, val ly1: Float, val lx2: Float, val ly2: Float,
        val rx1: Float, val ry1: Float, val rx2: Float, val ry2: Float
    )

    private fun drawExpressiveHead(
        canvas: Canvas,
        cx: Float,
        headCenterY: Float,
        headRadius: Float,
        facing: Float,
        actor: FlDirectorEngine.CastMember,
        emotion: FlDirectorEngine.ActorEmotion,
        globalTimeSec: Float,
        mouthOpenness: Float,
        mouthWidthMod: Float,
        isSpeaking: Boolean,
        colorFilter: ColorFilter?
    ) {
        val faceOffsetX = facing * headRadius * 0.14f

        // Ears
        val earPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = darkenColor(actor.skinColor, 0.10f)
            this.colorFilter = colorFilter
        }
        canvas.drawCircle(cx - headRadius * 0.92f, headCenterY + headRadius * 0.06f, headRadius * 0.22f, earPaint)
        canvas.drawCircle(cx + headRadius * 0.92f, headCenterY + headRadius * 0.06f, headRadius * 0.22f, earPaint)

        // Head skin oval
        val headRect = RectF(
            cx - headRadius * 0.88f,
            headCenterY - headRadius * 1.04f,
            cx + headRadius * 0.88f,
            headCenterY + headRadius * 0.98f
        )
        val skinPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = actor.skinColor
            this.colorFilter = colorFilter
        }
        canvas.drawOval(headRect, skinPaint)

        // Subtle warm cheek shading when loving/smiling
        if (emotion == FlDirectorEngine.ActorEmotion.LOVING || emotion == FlDirectorEngine.ActorEmotion.SMILING) {
            val blushPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.argb(52, 232, 92, 108) }
            canvas.drawOval(
                RectF(
                    cx + faceOffsetX - headRadius * 0.56f, headCenterY + headRadius * 0.08f,
                    cx + faceOffsetX - headRadius * 0.26f, headCenterY + headRadius * 0.26f
                ),
                blushPaint
            )
            canvas.drawOval(
                RectF(
                    cx + faceOffsetX + headRadius * 0.26f, headCenterY + headRadius * 0.08f,
                    cx + faceOffsetX + headRadius * 0.56f, headCenterY + headRadius * 0.26f
                ),
                blushPaint
            )
        }

        // Front Hair Silhouette
        val hairPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = actor.hairColor
            this.colorFilter = colorFilter
        }
        val hairPath = Path().apply {
            moveTo(cx - headRadius * 0.94f, headCenterY - headRadius * 0.15f)
            quadTo(cx - headRadius * 0.98f, headCenterY - headRadius * 1.24f, cx, headCenterY - headRadius * 1.20f)
            quadTo(cx + headRadius * 0.98f, headCenterY - headRadius * 1.24f, cx + headRadius * 0.94f, headCenterY - headRadius * 0.15f)
            if (actor.hairStyle == FlDirectorEngine.HairStyle.LONG_FLOWING) {
                // Soft center/side parted fringe
                quadTo(cx + headRadius * 0.45f, headCenterY - headRadius * 0.62f, cx, headCenterY - headRadius * 0.72f)
                quadTo(cx - headRadius * 0.45f, headCenterY - headRadius * 0.62f, cx - headRadius * 0.94f, headCenterY - headRadius * 0.15f)
            } else {
                // Swept wave crown for male hero / crop
                quadTo(cx + headRadius * 0.35f, headCenterY - headRadius * 0.74f, cx - headRadius * 0.32f, headCenterY - headRadius * 0.56f)
                quadTo(cx - headRadius * 0.68f, headCenterY - headRadius * 0.52f, cx - headRadius * 0.94f, headCenterY - headRadius * 0.15f)
            }
            close()
        }
        canvas.drawPath(hairPath, hairPaint)

        // Natural Eyelid Blink every ~3.2 seconds
        val blinkCycle = (globalTimeSec + abs(actor.name.hashCode() % 7) * 0.4f) % 3.2f
        val isBlinking = blinkCycle in 3.04f..3.18f

        // Left & Right Eyes + Eyebrows
        val eyeY = headCenterY - headRadius * 0.12f
        val eyeSpan = headRadius * 0.35f
        val leftEyeX = cx + faceOffsetX - eyeSpan
        val rightEyeX = cx + faceOffsetX + eyeSpan
        val eyeW = headRadius * 0.19f
        val eyeH = headRadius * 0.135f
        val irisShift = facing * eyeW * 0.25f

        val scleraPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.rgb(248, 250, 254) }
        val irisPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = actor.eyeColor }
        val pupilPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.rgb(12, 12, 16) }
        val glintPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.WHITE }
        val lashPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.rgb(22, 18, 24)
            strokeWidth = max(1.6f, headRadius * 0.08f)
            strokeCap = Paint.Cap.ROUND
        }

        for (ex in floatArrayOf(leftEyeX, rightEyeX)) {
            if (isBlinking) {
                canvas.drawLine(ex - eyeW, eyeY, ex + eyeW, eyeY, lashPaint)
            } else {
                canvas.drawOval(RectF(ex - eyeW, eyeY - eyeH, ex + eyeW, eyeY + eyeH), scleraPaint)
                canvas.drawCircle(ex + irisShift, eyeY, eyeH * 0.85f, irisPaint)
                canvas.drawCircle(ex + irisShift, eyeY, eyeH * 0.46f, pupilPaint)
                canvas.drawCircle(ex + irisShift - eyeH * 0.22f, eyeY - eyeH * 0.25f, max(1f, eyeH * 0.22f), glintPaint)
                // Upper eyelid curve
                canvas.drawArc(
                    RectF(ex - eyeW, eyeY - eyeH, ex + eyeW, eyeY + eyeH),
                    195f, 150f, false,
                    Paint(lashPaint).apply { style = Paint.Style.STROKE }
                )
            }
        }

        // Expressive Eyebrows driven by ActorEmotion
        val browPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = actor.hairColor
            strokeWidth = max(1.8f, headRadius * 0.095f)
            strokeCap = Paint.Cap.ROUND
            style = Paint.Style.STROKE
        }
        val browY = eyeY - headRadius * 0.24f
        val innerTilt = when (emotion) {
            FlDirectorEngine.ActorEmotion.SORROW -> -headRadius * 0.09f
            FlDirectorEngine.ActorEmotion.DETERMINED -> headRadius * 0.08f
            FlDirectorEngine.ActorEmotion.SURPRISED -> -headRadius * 0.12f
            else -> -headRadius * 0.02f
        }
        val outerTilt = when (emotion) {
            FlDirectorEngine.ActorEmotion.SURPRISED -> -headRadius * 0.08f
            FlDirectorEngine.ActorEmotion.LOVING, FlDirectorEngine.ActorEmotion.SMILING -> -headRadius * 0.03f
            else -> headRadius * 0.02f
        }
        canvas.drawLine(leftEyeX - eyeW * 1.05f, browY + outerTilt, leftEyeX + eyeW * 0.9f, browY + innerTilt, browPaint)
        canvas.drawLine(rightEyeX - eyeW * 0.9f, browY + innerTilt, rightEyeX + eyeW * 1.05f, browY + outerTilt, browPaint)

        // Subtle Nose bridge
        val nosePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = darkenColor(actor.skinColor, 0.20f)
            strokeWidth = max(1.4f, headRadius * 0.065f)
            strokeCap = Paint.Cap.ROUND
            style = Paint.Style.STROKE
        }
        val noseX = cx + faceOffsetX * 1.2f
        canvas.drawLine(noseX, eyeY + headRadius * 0.08f, noseX + facing * headRadius * 0.06f, headCenterY + headRadius * 0.24f, nosePaint)

        // Expressive & Lip-Synced Mouth
        val mouthX = cx + faceOffsetX
        val mouthY = headCenterY + headRadius * 0.48f
        val mouthHalfW = headRadius * 0.26f * mouthWidthMod

        if (isSpeaking && mouthOpenness >= 0.07f) {
            val openH = (headRadius * 0.24f * mouthOpenness).coerceAtLeast(headRadius * 0.06f)
            val mouthOval = RectF(mouthX - mouthHalfW, mouthY - openH * 0.65f, mouthX + mouthHalfW, mouthY + openH * 1.05f)
            val cavityPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.rgb(92, 24, 34) }
            canvas.drawOval(mouthOval, cavityPaint)

            if (openH > headRadius * 0.09f) {
                val teethPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.rgb(245, 242, 238) }
                canvas.drawRect(
                    mouthX - mouthHalfW * 0.65f, mouthY - openH * 0.50f,
                    mouthX + mouthHalfW * 0.65f, mouthY - openH * 0.16f,
                    teethPaint
                )
            }
            val lipOutline = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                color = if (actor.gender == FlDirectorEngine.Gender.FEMALE) Color.rgb(172, 56, 78) else Color.rgb(142, 74, 72)
                style = Paint.Style.STROKE
                strokeWidth = max(1.4f, headRadius * 0.065f)
            }
            canvas.drawOval(mouthOval, lipOutline)
        } else {
            val lipPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                color = if (actor.gender == FlDirectorEngine.Gender.FEMALE) Color.rgb(176, 58, 80) else Color.rgb(138, 72, 70)
                style = Paint.Style.STROKE
                strokeWidth = max(1.8f, headRadius * 0.08f)
                strokeCap = Paint.Cap.ROUND
            }
            val mouthPath = Path().apply {
                moveTo(mouthX - mouthHalfW, mouthY)
                val curveDelta = when (emotion) {
                    FlDirectorEngine.ActorEmotion.SMILING, FlDirectorEngine.ActorEmotion.LOVING, FlDirectorEngine.ActorEmotion.HOPEFUL -> headRadius * 0.13f
                    FlDirectorEngine.ActorEmotion.SORROW -> -headRadius * 0.10f
                    else -> headRadius * 0.03f
                }
                quadTo(mouthX, mouthY + curveDelta, mouthX + mouthHalfW, mouthY)
            }
            canvas.drawPath(mouthPath, lipPaint)
        }
    }

    private fun drawWeatherAndParticles(
        canvas: Canvas,
        w: Float,
        h: Float,
        direction: FlDirectorEngine.SceneDirection,
        tSec: Float,
        colorFilter: ColorFilter?
    ) {
        when (direction.weather) {
            FlDirectorEngine.WeatherEffect.RAIN -> {
                val rainPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                    color = Color.argb(128, 186, 224, 255)
                    strokeWidth = 1.6f
                    this.colorFilter = colorFilter
                }
                for (r in 0 until 45) {
                    val rx = ((r * 89 + (tSec * 210f).toInt()) % w.toInt().coerceAtLeast(100)).toFloat()
                    val ry = ((r * 67 + (tSec * 480f).toInt()) % h.toInt().coerceAtLeast(100)).toFloat()
                    canvas.drawLine(rx, ry, rx - 7f, ry + 20f, rainPaint)
                }
            }
            FlDirectorEngine.WeatherEffect.PETALS -> {
                val petalPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                    color = Color.argb(175, 252, 156, 178)
                    this.colorFilter = colorFilter
                }
                for (p in 0 until 18) {
                    val px = (((p * 113 + tSec * 38f) % (w + 40f)) - 20f) + sin(tSec * 2.1f + p) * 14f
                    val py = (((p * 79 + tSec * 52f) % (h * 0.85f)))
                    canvas.save()
                    canvas.rotate(tSec * 45f + p * 25f, px, py)
                    canvas.drawOval(RectF(px - 4.5f, py - 2.2f, px + 4.5f, py + 2.2f), petalPaint)
                    canvas.restore()
                }
            }
            FlDirectorEngine.WeatherEffect.FIREFLIES -> {
                val fireflyPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { this.colorFilter = colorFilter }
                for (f in 0 until 16) {
                    val fx = w * (0.08f + ((f * 59) % 85) / 100f) + sin(tSec * 1.3f + f) * 18f
                    val fy = h * (0.28f + ((f * 37) % 45) / 100f) + cos(tSec * 1.1f + f * 2) * 12f
                    val pulse = (110 + (125f * abs(sin(tSec * 2.2f + f * 0.8f)))).toInt()
                    fireflyPaint.color = Color.argb(pulse.coerceIn(60, 240), 252, 224, 128)
                    canvas.drawCircle(fx, fy, 2.8f, fireflyPaint)
                }
            }
            FlDirectorEngine.WeatherEffect.MIST -> {
                val mistPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                    color = Color.argb(46, 212, 228, 248)
                    this.colorFilter = colorFilter
                }
                for (m in 0 until 5) {
                    val mx = ((m * 0.25f + tSec * 0.02f) % 1.25f - 0.12f) * w
                    canvas.drawOval(RectF(mx - w * 0.22f, h * 0.58f, mx + w * 0.22f, h * 0.72f), mistPaint)
                }
            }
            FlDirectorEngine.WeatherEffect.CLEAR -> Unit
        }
    }

    private fun drawCinematicVignetteAndGrading(
        canvas: Canvas,
        w: Float,
        h: Float,
        direction: FlDirectorEngine.SceneDirection,
        motionPreset: CameraMotionPreset,
        colorGrade: ColorGradePreset
    ) {
        val vignetteAlpha = if (motionPreset == CameraMotionPreset.DEPTH_OF_FIELD ||
            direction.shotFraming == FlDirectorEngine.ShotFraming.CLOSE_UP_HERO ||
            direction.shotFraming == FlDirectorEngine.ShotFraming.CLOSE_UP_HEROINE
        ) 138 else 86

        val vigPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            shader = RadialGradient(
                w / 2f, h / 2f, max(w, h) * 0.68f,
                intArrayOf(Color.TRANSPARENT, Color.argb(vignetteAlpha, 4, 6, 12)),
                floatArrayOf(0.54f, 1.0f),
                Shader.TileMode.CLAMP
            )
        }
        canvas.drawRect(0f, 0f, w, h, vigPaint)

        // Subtle warm/cyan cinema tint bloom matching color grade
        if (colorGrade == ColorGradePreset.GOLDEN_HOUR) {
            val warmGlow = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                color = Color.argb(24, 255, 168, 72)
            }
            canvas.drawRect(0f, 0f, w, h, warmGlow)
        }
    }

    private fun drawLetterboxAndSubtitles(
        canvas: Canvas,
        w: Float,
        h: Float,
        progress: Float,
        direction: FlDirectorEngine.SceneDirection,
        mouthState: MouthState
    ) {
        // Subtle 4% top/bottom cinema letterbox bands
        val barH = max(6f, h * 0.045f)
        val letterboxPaint = Paint().apply { color = Color.argb(215, 4, 6, 10) }
        canvas.drawRect(0f, 0f, w, barH, letterboxPaint)
        canvas.drawRect(0f, h - barH, w, h, letterboxPaint)

        // Subtle title slate pill in opening 15% of scene 0 only
        if (direction.sceneIndex == 0 && progress < 0.25f) {
            val slatePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                color = Color.argb(170, 12, 18, 34)
            }
            val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                color = Color.rgb(34, 211, 238)
                textSize = (h * 0.032f).coerceIn(8f, 16f)
                isFakeBoldText = true
            }
            val label = "${direction.beatTitle} • ${direction.shotFraming.label}"
            val tw = textPaint.measureText(label)
            canvas.drawRoundRect(RectF(w * 0.03f, barH + 6f, w * 0.03f + tw + 20f, barH + 6f + textPaint.textSize + 12f), 8f, 8f, slatePaint)
            canvas.drawText(label, w * 0.03f + 10f, barH + 12f + textPaint.textSize * 0.85f, textPaint)
        }

        // Timed Spoken Character Dialogue Subtitle Pill
        val activeLine = mouthState.activeLine ?: return
        val speakerColor = if (activeLine.speakerId == "cast_heroine") {
            Color.rgb(252, 165, 200)
        } else if (activeLine.speakerId == "cast_supporting") {
            Color.rgb(252, 211, 77)
        } else {
            Color.rgb(103, 232, 249)
        }

        val subTextSize = (h * 0.036f).coerceIn(8.5f, 19f)
        val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.WHITE
            textSize = subTextSize
        }
        val speakerPrefix = "${activeLine.speakerName}: "
        val fullSub = "$speakerPrefix\"${activeLine.text}\""
        val maxSubWidth = w * 0.88f
        val lines = wrapText(fullSub, textPaint, maxSubWidth).take(2)
        if (lines.isEmpty()) return

        val lineH = subTextSize * 1.25f
        val boxH = lines.size * lineH + 14f
        val maxLineW = lines.maxOf { textPaint.measureText(it) }
        val boxLeft = (w - maxLineW) * 0.5f - 14f
        val boxRight = (w + maxLineW) * 0.5f + 14f
        val boxBottom = h - barH - 8f
        val boxTop = boxBottom - boxH

        val pillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.argb(185, 8, 12, 22) }
        canvas.drawRoundRect(RectF(boxLeft, boxTop, boxRight, boxBottom), 10f, 10f, pillPaint)

        lines.forEachIndexed { idx, lineStr ->
            val yPos = boxTop + 8f + (idx + 1) * subTextSize + idx * (subTextSize * 0.22f)
            val xStart = (w - textPaint.measureText(lineStr)) * 0.5f
            if (idx == 0 && lineStr.startsWith(speakerPrefix)) {
                val pWidth = textPaint.measureText(speakerPrefix)
                textPaint.color = speakerColor
                textPaint.isFakeBoldText = true
                canvas.drawText(speakerPrefix, xStart, yPos, textPaint)
                textPaint.color = Color.WHITE
                textPaint.isFakeBoldText = false
                canvas.drawText(lineStr.removePrefix(speakerPrefix), xStart + pWidth, yPos, textPaint)
            } else {
                textPaint.color = Color.WHITE
                textPaint.isFakeBoldText = false
                canvas.drawText(lineStr, xStart, yPos, textPaint)
            }
        }
    }

    private fun wrapText(text: String, paint: Paint, maxWidth: Float): List<String> {
        val words = text.split(Regex("\\s+")).filter { it.isNotBlank() }
        if (words.isEmpty()) return emptyList()
        val lines = mutableListOf<String>()
        var current = StringBuilder()
        for (word in words) {
            val candidate = if (current.isEmpty()) word else "$current $word"
            if (paint.measureText(candidate) <= maxWidth) {
                current = StringBuilder(candidate)
            } else {
                if (current.isNotEmpty()) lines.add(current.toString())
                current = StringBuilder(word)
            }
        }
        if (current.isNotEmpty()) lines.add(current.toString())
        return lines
    }

    private fun darkenColor(argb: Int, factor: Float): Int {
        val f = (1f - factor).coerceIn(0f, 1f)
        val r = ((Color.red(argb)) * f).toInt().coerceIn(0, 255)
        val g = ((Color.green(argb)) * f).toInt().coerceIn(0, 255)
        val b = ((Color.blue(argb)) * f).toInt().coerceIn(0, 255)
        return Color.rgb(r, g, b)
    }
}
