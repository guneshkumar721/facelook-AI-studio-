package com.example

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.LinearGradient
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.Path
import android.graphics.Shader
import androidx.test.core.app.ApplicationProvider
import com.example.data.model.AmbientSoundPreset
import com.example.data.model.AspectRatioPreset
import com.example.data.model.CameraMotionPreset
import com.example.data.model.ColorGradePreset
import com.example.data.model.FpsPreset
import com.example.data.model.ProjectMode
import com.example.data.model.ProjectStatus
import com.example.data.model.ResolutionPreset
import com.example.data.model.VoiceLanguage
import com.example.data.remote.WorkerQualityControlDto
import com.example.engine.FlCinemaEngine
import com.example.engine.FlImageMotionEngine
import com.example.engine.I2vMotionValidator
import com.sun.net.httpserver.HttpServer
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import java.io.File
import java.net.InetSocketAddress
import kotlin.io.path.createTempDirectory
import kotlin.math.abs

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [36])
class ImageToVideoMotionTest {

    private fun createMinarEPakistanReferenceBitmap(w: Int = 320, h: Int = 180): Bitmap {
        val bmp = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        val px = IntArray(w * h)
        for (y in 0 until h) {
            val ny = y.toFloat() / (h - 1).coerceAtLeast(1)
            for (x in 0 until w) {
                val nx = x.toFloat() / (w - 1).coerceAtLeast(1)
                var r: Int
                var g: Int
                var b: Int

                // 1. Sky vs Iqbal Park lower ground
                if (ny < 0.55f) {
                    val tSky = (ny / 0.55f).coerceIn(0f, 1f)
                    r = (52 + (174 - 52) * tSky).toInt()
                    g = (128 + (216 - 128) * tSky).toInt()
                    b = (212 + (245 - 212) * tSky).toInt()
                    // Cloud ovals
                    val dx1 = (nx - 0.18f) / 0.10f
                    val dy1 = (ny - 0.17f) / 0.055f
                    val dx2 = (nx - 0.77f) / 0.12f
                    val dy2 = (ny - 0.155f) / 0.055f
                    if (dx1 * dx1 + dy1 * dy1 <= 1f || dx2 * dx2 + dy2 * dy2 <= 1f) {
                        r = 245; g = 248; b = 255
                    }
                } else {
                    val tLawn = ((ny - 0.55f) / 0.45f).coerceIn(0f, 1f)
                    r = (42 + (24 - 42) * tLawn).toInt()
                    g = (138 + (92 - 138) * tLawn).toInt()
                    b = (62 + (42 - 62) * tLawn).toInt()
                }

                // 2. Green park trees along horizon
                val treeCenters = arrayOf(0.14f to 0.54f, 0.23f to 0.55f, 0.78f to 0.54f, 0.88f to 0.56f)
                for ((tx, ty) in treeCenters) {
                    val dx = nx - tx
                    val dy = (ny - ty) * (h.toFloat() / w.toFloat())
                    if (dx * dx + dy * dy <= 0.095f * 0.095f) {
                        r = 28; g = 118; b = 46
                    }
                }

                // 3. Foreground reflecting pool (bottom center)
                if (ny in 0.75f..0.94f && nx in 0.20f..0.80f) {
                    val tw = ((ny - 0.75f) / 0.19f).coerceIn(0f, 1f)
                    r = (46 + (28 - 46) * tw).toInt()
                    g = (132 + (98 - 132) * tw).toInt()
                    b = (194 + (162 - 194) * tw).toInt()
                }

                // 4. Centered White Marble Minar-e-Pakistan Spire & Star Base
                val inBase = ny in 0.61f..0.74f && nx in 0.38f..0.62f
                val halfTower = if (ny <= 0.16f) {
                    0.014f * ((ny - 0.10f) / 0.06f).coerceIn(0f, 1f)
                } else {
                    0.014f + ((ny - 0.16f) / 0.46f) * 0.031f
                }
                val inTower = ny in 0.10f..0.62f && abs(nx - 0.50f) <= halfTower
                if (inBase) {
                    r = 220; g = 214; b = 206
                }
                if (inTower) {
                    r = 242; g = 240; b = 236
                    if (abs(nx - 0.50f) < 0.004f || ny in 0.24f..0.26f) {
                        r = 172; g = 174; b = 180
                    }
                }

                // 5. Visitors / colorful clothing along promenade
                if (ny in 0.65f..0.73f && nx in 0.33f..0.35f) {
                    r = 218; g = 72; b = 82
                } else if (ny in 0.66f..0.73f && nx in 0.65f..0.67f) {
                    r = 240; g = 190; b = 56
                }

                px[y * w + x] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
            }
        }
        bmp.setPixels(px, 0, w, 0, 0, w, h)
        return bmp
    }

    @Test
    fun `minar e pakistan reference image generates genuine non-affine multi-scene i2v animation preserving monument identity`() = runBlocking {
        val app = ApplicationProvider.getApplicationContext<FaceLookVisionApp>()
        app.repository.updateWorkerSettings("", "")

        val tmpDir = createTempDirectory("fl_minar_i2v").toFile()
        val refPng = File(tmpDir, "minar_e_pakistan.png")
        val refBmp = createMinarEPakistanReferenceBitmap()
        refPng.outputStream().use { os -> refBmp.compress(Bitmap.CompressFormat.PNG, 95, os) }

        try {
            val pid = app.repository.createProjectWithStoryboard(
                title = "Minar-e-Pakistan Alive",
                prompt = "Gentle clouds drift behind Minar-e-Pakistan, park trees sway in the breeze, water ripples shimmer in the pool, and golden sunlight evolves smoothly across visitors.",
                mode = ProjectMode.IMAGE_TO_VIDEO,
                targetMinutes = 1,
                sceneDurationSec = 12,
                resolution = ResolutionPreset.SD_480,
                aspectRatio = AspectRatioPreset.LANDSCAPE_16_9,
                visualStyle = "Cinematic Realism",
                voiceLanguage = VoiceLanguage.ENGLISH,
                musicMood = "Ambient Cinema",
                referenceImageUri = refPng.absolutePath,
                preferredCamera = CameraMotionPreset.DOLLY_MOVEMENT,
                fps = FpsPreset.FPS_24,
                colorGrade = ColorGradePreset.GOLDEN_HOUR,
                ambientSound = AmbientSoundPreset.MOUNTAIN_WIND
            )

            val result = app.repository.runUnifiedPipeline(
                projectId = pid,
                shouldPause = { false },
                shouldCancel = { false }
            )
            assertTrue(
                "Minar-e-Pakistan I2V pipeline must succeed cleanly: ${result.exceptionOrNull()?.message}",
                result.isSuccess
            )

            val saved = app.repository.observeProject(pid).first()!!
            assertEquals(ProjectStatus.COMPLETED.id, saved.status)
            assertEquals(5, saved.completedScenes)
            assertTrue(File(saved.finalMp4Path!!).exists())
            assertTrue(
                "Procedural I2V provenance must explicitly stay labeled Non-Neural",
                saved.nativeResolution.contains("Non-Neural", ignoreCase = true)
            )

            val qc = FlCinemaEngine.fromJson(saved.qcReportJson)
            assertNotNull(qc)
            assertTrue("I2V QC must pass: ${qc!!.findings}", qc.passed)
            assertEquals("procedural_non_neural", qc.engineKind)
            assertEquals(0, qc.duplicateFrameCount)
            assertTrue(
                "Mean frame delta (${qc.meanFrameDelta}) must exceed minimum threshold",
                qc.meanFrameDelta >= I2vMotionValidator.MIN_REQUIRED_MEAN_DELTA
            )
            assertTrue(
                "Non-affine local motion score (${qc.nonAffineMotionScore}) must exceed zoom-only floor",
                qc.nonAffineMotionScore >= I2vMotionValidator.MIN_REQUIRED_NON_AFFINE_SCORE
            )
            assertTrue(
                "Monument identity continuity (${qc.subjectIdentityScore}) must remain high",
                qc.subjectIdentityScore >= 0.65f
            )

            // Direct spatial check: verify central Minar-e-Pakistan spire stays anchored while sky/water/trees change
            val analyzed = FlImageMotionEngine.analyzeReference(refBmp, "clouds trees water sunlight")
            val fStart = Bitmap.createBitmap(160, 90, Bitmap.Config.ARGB_8888)
            val fMid = Bitmap.createBitmap(160, 90, Bitmap.Config.ARGB_8888)
            FlImageMotionEngine.renderAnimatedFrame(
                canvas = Canvas(fStart),
                outWidth = 160f,
                outHeight = 90f,
                analyzed = analyzed,
                sceneProgress = 0.05f,
                globalSceneIndex = 0,
                motionPreset = CameraMotionPreset.DOLLY_MOVEMENT,
                colorGrade = ColorGradePreset.GOLDEN_HOUR,
                colorFilter = null,
                transitionIn = "cut",
                prevTailBitmap = null,
                targetBitmap = fStart
            )
            FlImageMotionEngine.renderAnimatedFrame(
                canvas = Canvas(fMid),
                outWidth = 160f,
                outHeight = 90f,
                analyzed = analyzed,
                sceneProgress = 0.72f,
                globalSceneIndex = 0,
                motionPreset = CameraMotionPreset.DOLLY_MOVEMENT,
                colorGrade = ColorGradePreset.GOLDEN_HOUR,
                colorFilter = null,
                transitionIn = "cut",
                prevTailBitmap = null,
                targetBitmap = fMid
            )

            // Central spire pixel near (x=80, y=32) stays bright marble white
            val spireCenter = fMid.getPixel(80, 32)
            val spireLum = (Color.red(spireCenter) + Color.green(spireCenter) + Color.blue(spireCenter)) / 3f
            assertTrue("Central Minar spire luminance ($spireLum) must stay preserved", spireLum > 170f)

            // Non-spire animated regions (foliage/water/sky) differ measurably between frames
            var regionDiffSum = 0L
            for (y in 50 until 82) {
                for (x in 18 until 52) {
                    val p0 = fStart.getPixel(x, y)
                    val p1 = fMid.getPixel(x, y)
                    regionDiffSum += abs(Color.red(p0) - Color.red(p1)) +
                        abs(Color.green(p0) - Color.green(p1)) +
                        abs(Color.blue(p0) - Color.blue(p1))
                }
            }
            assertTrue("Animated foliage/water regions must evolve noticeably across time ($regionDiffSum)", regionDiffSum > 2500L)

            fStart.recycle()
            fMid.recycle()
        } finally {
            refBmp.recycle()
            tmpDir.deleteRecursively()
        }
    }

    @Test
    fun `anti zoom-only and static gate rejects pure ken burns pan-zoom and static frame sequences`() {
        val refBmp = createMinarEPakistanReferenceBitmap(160, 90)
        val refPx = IntArray(160 * 90)
        refBmp.getPixels(refPx, 0, 160, 0, 0, 160, 90)
        val zoomFrames = mutableListOf<Bitmap>()
        val staticFrames = mutableListOf<Bitmap>()
        try {
            // 1. Real pure affine Ken Burns zoom + pan rasterized in pixel space (what the broken app used to do)
            for (i in 0 until 8) {
                val frame = Bitmap.createBitmap(64, 36, Bitmap.Config.ARGB_8888)
                val outPx = IntArray(64 * 36)
                val progress = i / 7f
                val zoom = 1.0f + 0.14f * progress
                val panX = (progress - 0.5f) * 8f
                val panY = (progress - 0.5f) * 3f
                for (y in 0 until 36) {
                    val sy = ((((y - 17.5f) / zoom) + 17.5f - panY) * (89f / 35f)).toInt().coerceIn(0, 89)
                    for (x in 0 until 64) {
                        val sx = ((((x - 31.5f) / zoom) + 31.5f - panX) * (159f / 63f)).toInt().coerceIn(0, 159)
                        outPx[y * 64 + x] = refPx[sy * 160 + sx]
                    }
                }
                frame.setPixels(outPx, 0, 64, 0, 0, 64, 36)
                zoomFrames.add(frame)
            }
            val zoomMetrics = I2vMotionValidator.analyzeFrameSequence(zoomFrames, refBmp, isImageToVideo = true)
            assertTrue("Zoom test sequence itself must have non-zero pixel change", zoomMetrics.meanFrameDelta > 0.004f)
            assertFalse(
                "Pure Ken Burns zoom/pan must be rejected as non-genuine I2V motion (nonAffine=${zoomMetrics.nonAffineMotionScore})",
                zoomMetrics.isGenuineLocalMotion
            )

            // 2. Identical static repeated frames
            for (i in 0 until 8) {
                staticFrames.add(I2vMotionValidator.downscaleSample(refBmp))
            }
            val staticMetrics = I2vMotionValidator.analyzeFrameSequence(staticFrames, refBmp, isImageToVideo = true)
            assertFalse("Static repeated frames must fail I2V motion validation", staticMetrics.isGenuineLocalMotion)
            assertTrue("Static frames must report high duplicate ratio", staticMetrics.duplicateFrameRatio > 0.25f)
        } finally {
            zoomFrames.forEach { it.recycle() }
            staticFrames.forEach { it.recycle() }
            refBmp.recycle()
        }
    }

    @Test
    fun `multi-scene crossfade continuity blends previous scene tail frame smoothly`() {
        val refBmp = createMinarEPakistanReferenceBitmap(160, 90)
        val prevTail = Bitmap.createBitmap(160, 90, Bitmap.Config.ARGB_8888).apply {
            eraseColor(Color.rgb(240, 140, 40)) // Warm sunset tail frame from Scene 0
        }
        val withBridge = Bitmap.createBitmap(160, 90, Bitmap.Config.ARGB_8888)
        val withoutBridge = Bitmap.createBitmap(160, 90, Bitmap.Config.ARGB_8888)
        try {
            val analyzed = FlImageMotionEngine.analyzeReference(refBmp, "golden sunset transition")
            FlImageMotionEngine.renderAnimatedFrame(
                canvas = Canvas(withBridge),
                outWidth = 160f,
                outHeight = 90f,
                analyzed = analyzed,
                sceneProgress = 0.04f,
                globalSceneIndex = 1,
                motionPreset = CameraMotionPreset.DOLLY_MOVEMENT,
                colorGrade = ColorGradePreset.GOLDEN_HOUR,
                colorFilter = null,
                transitionIn = "crossfade",
                prevTailBitmap = prevTail,
                targetBitmap = withBridge
            )
            FlImageMotionEngine.renderAnimatedFrame(
                canvas = Canvas(withoutBridge),
                outWidth = 160f,
                outHeight = 90f,
                analyzed = analyzed,
                sceneProgress = 0.04f,
                globalSceneIndex = 1,
                motionPreset = CameraMotionPreset.DOLLY_MOVEMENT,
                colorGrade = ColorGradePreset.GOLDEN_HOUR,
                colorFilter = null,
                transitionIn = "cut",
                prevTailBitmap = null,
                targetBitmap = withoutBridge
            )

            // With crossfade bridge active near t=0, warm orange tail tints the frame vs cut without bridge
            val pBridge = withBridge.getPixel(20, 10)
            val pPlain = withoutBridge.getPixel(20, 10)
            assertTrue(
                "Crossfade must blend previous scene tail at scene boundary (bridgeR=${Color.red(pBridge)}, plainR=${Color.red(pPlain)})",
                Color.red(pBridge) > Color.red(pPlain) + 25
            )
        } finally {
            refBmp.recycle()
            prevTail.recycle()
            withBridge.recycle()
            withoutBridge.recycle()
        }
    }

    @Test
    fun `compatible gpu worker i2v health and non-affine qc dto parse cleanly`() = runBlocking {
        val app = ApplicationProvider.getApplicationContext<FaceLookVisionApp>()
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/api/v1/health") { ex ->
            val json = """
                {
                  "status": "ok",
                  "engine": "FL-Vision GPU Node",
                  "learned_model_ready": true,
                  "active_i2v_engine": "diffusers_gpu (THUDM/CogVideoX-5b-I2V)",
                  "neural_i2v_ready": true,
                  "i2v_backends": [
                    {"id": "diffusers-i2v", "ready": true, "reason": "GPU Ready"}
                  ],
                  "capabilities": {
                    "backend": "cuda",
                    "device_name": "NVIDIA RTX 4090",
                    "gpu_available": true,
                    "vram_mb": 24576,
                    "cpu_cores": 16,
                    "free_disk_mb": 500000,
                    "heavy_generation_ready": true,
                    "recommendation": "4K & Neural I2V Ready"
                  }
                }
            """.trimIndent().toByteArray()
            ex.responseHeaders.add("Content-Type", "application/json")
            ex.sendResponseHeaders(200, json.size.toLong())
            ex.responseBody.use { it.write(json) }
        }
        server.start()
        try {
            app.repository.updateWorkerSettings("http://127.0.0.1:${server.address.port}", "tok")
            val health = app.repository.testWorkerHealth().getOrThrow()
            assertTrue(health.neuralI2vReady)
            assertTrue(health.activeI2vEngine.contains("diffusers_gpu"))
            assertEquals("diffusers-i2v", health.i2vBackends.first().id)

            val qcReport = FlCinemaEngine.fromWorkerDto(
                WorkerQualityControlDto(
                    passed = true,
                    width = 1920,
                    height = 1080,
                    engineKind = "neural_diffusers_gpu",
                    nonAffineMotionScore = 0.42f,
                    meanFrameDelta = 0.031f
                )
            )
            assertEquals("neural_diffusers_gpu", qcReport.engineKind)
            assertEquals(0.42f, qcReport.nonAffineMotionScore, 0.001f)
            assertEquals(0.031f, qcReport.meanFrameDelta, 0.001f)
        } finally {
            app.repository.updateWorkerSettings("", "")
            server.stop(0)
        }
    }
}
