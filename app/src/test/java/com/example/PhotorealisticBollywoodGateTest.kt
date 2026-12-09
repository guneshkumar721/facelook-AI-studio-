package com.example

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.hasTestTag
import androidx.compose.ui.test.junit4.createAndroidComposeRule
import androidx.compose.ui.test.onAllNodesWithTag
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollToNode
import androidx.test.core.app.ApplicationProvider
import com.example.data.local.SceneEntity
import com.example.data.model.AspectRatioPreset
import com.example.data.model.CameraMotionPreset
import com.example.data.model.ColorGradePreset
import com.example.data.model.ProjectMode
import com.example.data.model.ProjectStatus
import com.example.data.model.ResolutionPreset
import com.example.data.model.VisualStylePreset
import com.example.data.model.VoiceLanguage
import com.example.engine.FlCharacterStageRenderer
import com.example.engine.FlCinemaEngine
import com.example.engine.FlDirectorEngine
import com.example.engine.FlRenderEngine
import com.example.engine.I2vMotionValidator
import com.sun.net.httpserver.HttpServer
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import org.robolectric.annotation.GraphicsMode
import java.io.File
import java.net.InetSocketAddress
import java.util.concurrent.atomic.AtomicInteger

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [36])
@GraphicsMode(GraphicsMode.Mode.NATIVE)
class PhotorealisticBollywoodGateTest {

    @get:Rule
    val composeRule = createAndroidComposeRule<MainActivity>()

    @Test
    fun `repository fails closed and refuses to generate 2_5d cartoon movie for bollywood live action`() = runBlocking {
        val app = ApplicationProvider.getApplicationContext<FaceLookVisionApp>()
        app.repository.updateWorkerSettings("", "")

        val pid = app.repository.createProjectWithStoryboard(
            title = "Tum Meri Duniya Ho",
            prompt = "Photorealistic Bollywood live-action romantic thriller in Mumbai rain with real actors and Hindi dialogue.",
            mode = ProjectMode.TEXT_TO_VIDEO,
            targetMinutes = 3,
            sceneDurationSec = 12,
            resolution = ResolutionPreset.FHD_1080,
            aspectRatio = AspectRatioPreset.LANDSCAPE_16_9,
            visualStyle = VisualStylePreset.BOLLYWOOD_LIVE_ACTION.label,
            voiceLanguage = VoiceLanguage.HINDI,
            musicMood = "Ambient Cinema",
            referenceImageUri = null,
            preferredCamera = CameraMotionPreset.DOLLY_MOVEMENT
        )

        val result = app.repository.runUnifiedPipeline(
            projectId = pid,
            shouldPause = { false },
            shouldCancel = { false }
        )
        assertTrue("Unified pipeline must fail closed without GPU photorealistic model", result.isFailure)

        val failedProject = app.repository.observeProject(pid).first()!!
        assertEquals(ProjectStatus.FAILED.id, failedProject.status)
        assertEquals(0, failedProject.completedScenes)
        assertEquals(null, failedProject.finalMp4Path)
        val err = failedProject.errorMessage.orEmpty()
        assertTrue(err.contains("Anti-Cartoon Guard", ignoreCase = true))
        assertTrue(err.contains("FlCharacterStageRenderer", ignoreCase = true))
        assertTrue(err.contains("FL-DiT 1.0", ignoreCase = true))

        val projectDir = app.visionCore.getProjectDir(pid)
        val exportedMp4s = projectDir.listFiles { f -> f.extension.equals("mp4", ignoreCase = true) }?.toList().orEmpty()
        assertTrue("Zero MP4 cartoon clips should be created when photorealistic backend is missing", exportedMp4s.isEmpty())
    }

    @Test
    fun `flRenderEngine synthesizeSceneClip directly blocks live action bollywood prompts`() = runBlocking {
        val app = ApplicationProvider.getApplicationContext<FaceLookVisionApp>()
        val engine = FlRenderEngine(app)
        val outClip = File(app.cacheDir, "blocked_bollywood_scene.mp4").apply { delete() }
        val scene = SceneEntity(
            id = "sc_block_1",
            projectId = "p_block",
            sceneIndex = 0,
            title = "Mumbai Street Confrontation",
            visualPrompt = "Hero confronts villain in rain-lit Mumbai alley, real human acting and Hindi dialogue.",
            continuityAnchor = "[ANCHOR:test]",
            cameraMotion = CameraMotionPreset.DOLLY_MOVEMENT.id,
            transitionIn = "crossfade",
            durationSec = 4,
            subtitleText = "Ruk jao!",
            status = "pending",
            clipPath = null,
            retryCount = 0,
            lastError = null
        )

        try {
            engine.synthesizeSceneClip(
                scene = scene,
                width = 848,
                height = 480,
                visualStyle = VisualStylePreset.BOLLYWOOD_LIVE_ACTION.label,
                referenceImageUri = null,
                outputClipFile = outClip
            )
            fail("Expected FlRenderEngine to refuse FlCharacterStageRenderer for Bollywood live-action")
        } catch (expected: IllegalStateException) {
            assertTrue(expected.message?.contains("FlCharacterStageRenderer") == true)
            assertFalse("Clip file must never be produced", outClip.exists())
        }
    }

    @Test
    fun `photorealistic texture qc rejects 2_5d character stage cartoons and accepts photographic textures`() {
        val app = ApplicationProvider.getApplicationContext<FaceLookVisionApp>()
        val directed = FlDirectorEngine.directFilm(
            title = "Cartoon Reject Test",
            prompt = "Hero and heroine talking in misty square.",
            sceneCount = 1,
            sceneDurations = listOf(4),
            visualStyle = "2.5D Structural Test",
            voiceLanguage = VoiceLanguage.HINDI,
            preferredCamera = CameraMotionPreset.DOLLY_MOVEMENT
        )

        val cartoonFrames = mutableListOf<Bitmap>()
        try {
            listOf(0.15f, 0.55f, 0.85f).forEach { progress ->
                val bmp = Bitmap.createBitmap(480, 270, Bitmap.Config.ARGB_8888)
                val canvas = Canvas(bmp)
                FlCharacterStageRenderer.renderSceneFrame(
                    canvas = canvas,
                    w = 480f,
                    h = 270f,
                    progress = progress,
                    sceneIndex = 0,
                    cast = directed.cast,
                    direction = directed.scenes.first(),
                    motionPreset = CameraMotionPreset.DOLLY_MOVEMENT,
                    colorGrade = ColorGradePreset.TEAL_ORANGE,
                    colorFilter = null
                )
                cartoonFrames.add(bmp)
            }
            val cartoonAudit = I2vMotionValidator.inspectPhotorealisticFrameProof(cartoonFrames)
            assertFalse(
                "2.5D vector cartoon renders must fail photorealistic proof QC: $cartoonAudit",
                cartoonAudit.passed
            )
        } finally {
            cartoonFrames.forEach { it.recycle() }
        }

        val heroBitmap = BitmapFactory.decodeResource(app.resources, R.drawable.img_studio_hero)
        try {
            val photoAudit = I2vMotionValidator.inspectPhotorealisticFrameProof(listOf(heroBitmap))
            assertTrue(
                "Bundled photorealistic hero bitmap should pass natural micro-texture inspection: $photoAudit",
                photoAudit.passed
            )
        } finally {
            heroBitmap.recycle()
        }
    }

    @Test
    fun `worker actor proof failure stops generation before invoking generate endpoint`() = runBlocking {
        val app = ApplicationProvider.getApplicationContext<FaceLookVisionApp>()
        val generateCalls = AtomicInteger(0)
        val proofCalls = AtomicInteger(0)

        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/") { ex ->
            val path = ex.requestURI.path
            ex.requestBody.readBytes()
            when (path) {
                "/api/v1/health" -> {
                    val body = """{"status":"ok","engine":"FL-Vision GPU Mock","learned_model_ready":true,"active_i2v_engine":"GPU Video Diffusion (Wan2.1)","neural_i2v_ready":true,"photorealistic_ready":true,"photorealistic_backend":"GPU Video Diffusion (Wan-AI/Wan2.1-T2V-14B-Diffusers)","photorealistic_missing":[],"capabilities":{"backend":"cuda","device_name":"NVIDIA RTX 4090","gpu_available":true,"vram_mb":24576,"cpu_cores":16,"free_disk_mb":120000,"heavy_generation_ready":true,"recommendation":"Ready"}}""".toByteArray()
                    ex.responseHeaders.add("Content-Type", "application/json")
                    ex.sendResponseHeaders(200, body.size.toLong())
                    ex.responseBody.use { it.write(body) }
                }
                "/api/v1/proof" -> {
                    proofCalls.incrementAndGet()
                    val body = """{"verified":false,"is_photorealistic":false,"backend_used":"Wan-AI/Wan2.1-T2V-14B","native_resolution":"1920x1080","frame_count":24,"texture_detail_score":0.008,"proof_mp4_path":"","blockers":["Rejected flat/cartoon frame profile"],"message":"Stopped after 2s visual proof: stylized output rejected."}""".toByteArray()
                    ex.responseHeaders.add("Content-Type", "application/json")
                    ex.sendResponseHeaders(200, body.size.toLong())
                    ex.responseBody.use { it.write(body) }
                }
                "/api/v1/generate" -> {
                    generateCalls.incrementAndGet()
                    ex.sendResponseHeaders(500, -1)
                }
                else -> ex.sendResponseHeaders(404, -1)
            }
        }
        server.start()

        try {
            app.repository.updateWorkerSettings("http://127.0.0.1:${server.address.port}", "tok")
            val pid = app.repository.createProjectWithStoryboard(
                title = "Bollywood Proof Gate Test",
                prompt = "Realistic Bollywood cinema scene with two human actors.",
                mode = ProjectMode.TEXT_TO_VIDEO,
                targetMinutes = 3,
                sceneDurationSec = 12,
                resolution = ResolutionPreset.FHD_1080,
                aspectRatio = AspectRatioPreset.LANDSCAPE_16_9,
                visualStyle = VisualStylePreset.BOLLYWOOD_LIVE_ACTION.label,
                voiceLanguage = VoiceLanguage.HINDI,
                musicMood = "Ambient Cinema",
                referenceImageUri = null,
                preferredCamera = null
            )

            val res = app.repository.runUnifiedPipeline(pid, shouldPause = { false }, shouldCancel = { false })
            assertTrue("Must stop when short actor visual proof fails", res.isFailure)
            assertEquals("Expected /api/v1/proof to be called once", 1, proofCalls.get())
            assertEquals("Must NEVER invoke full 180s /api/v1/generate when visual proof fails", 0, generateCalls.get())
            val proj = app.repository.observeProject(pid).first()!!
            assertEquals(ProjectStatus.FAILED.id, proj.status)
            assertTrue(proj.errorMessage?.contains("Visual Proof FAILED") == true)
        } finally {
            app.repository.updateWorkerSettings("", "")
            server.stop(0)
        }
    }

    @Test
    fun `create studio defaults to bollywood live action gate and runs honest actor proof check`() {
        val app = ApplicationProvider.getApplicationContext<FaceLookVisionApp>()
        runBlocking { app.repository.updateWorkerSettings("", "") }
        composeRule.waitForIdle()
        composeRule.onNodeWithTag("dashboard_list").performScrollToNode(hasTestTag("dash_long_video_btn"))
        composeRule.onNodeWithTag("dash_long_video_btn").performClick()
        composeRule.waitForIdle()

        composeRule.onNodeWithTag("create_studio_list").performScrollToNode(hasTestTag("photorealistic_readiness_card"))
        composeRule.onNodeWithTag("photorealistic_readiness_card").assertIsDisplayed()
        composeRule.onNodeWithTag("create_studio_list").performScrollToNode(hasTestTag("run_actor_proof_btn"))
        composeRule.onNodeWithTag("run_actor_proof_btn").performClick()

        composeRule.waitUntil(timeoutMillis = 5000L) {
            composeRule.onAllNodesWithTag("actor_proof_result_card").fetchSemanticsNodes().isNotEmpty()
        }
        composeRule.onNodeWithTag("create_studio_list").performScrollToNode(hasTestTag("actor_proof_result_card"))
        composeRule.onNodeWithTag("actor_proof_result_card").assertIsDisplayed()
    }
}
