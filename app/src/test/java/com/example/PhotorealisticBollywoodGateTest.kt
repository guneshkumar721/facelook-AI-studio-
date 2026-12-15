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
import androidx.compose.ui.test.performScrollTo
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
import com.example.engine.FlVoiceAndSubtitleEngine
import com.example.engine.I2vMotionValidator
import com.sun.net.httpserver.HttpServer
import java.io.RandomAccessFile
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

        val bokehFrame = Bitmap.createBitmap(160, 90, Bitmap.Config.ARGB_8888)
        try {
            for (y in 0 until 90) {
                for (x in 0 until 160) {
                    val r = (95 + (55f * x / 160f) + ((x * 7 + y * 5) % 14)).toInt().coerceIn(0, 255)
                    val g = (75 + (45f * y / 90f) + ((x * 5 + y * 9) % 12)).toInt().coerceIn(0, 255)
                    val b = (65 + (40f * (x + y) / 250f) + ((x * 3 + y * 7) % 10)).toInt().coerceIn(0, 255)
                    bokehFrame.setPixel(x, y, android.graphics.Color.rgb(r, g, b))
                }
            }
            val bokehAudit = I2vMotionValidator.inspectPhotorealisticFrameProof(listOf(bokehFrame))
            assertTrue(
                "Shallow-DOF 35mm live-action gradients with natural grain should pass: $bokehAudit",
                bokehAudit.passed
            )
        } finally {
            bokehFrame.recycle()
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
        composeRule.onNodeWithTag("create_studio_list").performScrollToNode(hasTestTag("download_colab_ipynb_btn"))
        composeRule.onNodeWithTag("download_colab_ipynb_btn").assertIsDisplayed()
        composeRule.onNodeWithTag("create_studio_list").performScrollToNode(hasTestTag("open_google_colab_btn"))
        composeRule.onNodeWithTag("open_google_colab_btn").assertIsDisplayed()
        app.assets.open("FaceLook_Colab_GPU_Worker.ipynb").use { stream ->
            val raw = stream.readBytes().decodeToString()
            assertTrue("Expected standalone Colab notebook > 50KB in assets", raw.length > 50_000)
            assertTrue("Expected standalone Colab notebook in Android assets", raw.contains("ENGINE_TAR_GZ_B64"))
            assertTrue("Notebook must not contain giant single lines that break mobile viewers", raw.lineSequence().maxOf { it.length } < 500)
        }

        composeRule.onNodeWithTag("create_studio_list").performScrollToNode(hasTestTag("run_actor_proof_btn"))
        composeRule.onNodeWithTag("run_actor_proof_btn").performClick()

        composeRule.waitUntil(timeoutMillis = 5000L) {
            composeRule.onAllNodesWithTag("actor_proof_result_card").fetchSemanticsNodes().isNotEmpty()
        }
        composeRule.onNodeWithTag("create_studio_list").performScrollToNode(hasTestTag("actor_proof_result_card"))
        composeRule.onNodeWithTag("actor_proof_result_card").assertIsDisplayed()
    }

    @Test
    fun `colab diffusers gpu worker without fl_micronet checkpoint passes 2s proof and downloads proof mp4`() = runBlocking {
        val app = ApplicationProvider.getApplicationContext<FaceLookVisionApp>()
        val proofCalls = AtomicInteger(0)
        val proofDownloadCalls = AtomicInteger(0)

        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/") { ex ->
            val path = ex.requestURI.path
            val reqBody = ex.requestBody.readBytes().decodeToString()
            when (path) {
                "/api/v1/health" -> {
                    val body = """{"status":"ok","engine":"FL-Vision Colab T4","learned_model_ready":false,"active_i2v_engine":"fl-micronet-1.0-cpu","neural_i2v_ready":false,"photorealistic_ready":true,"photorealistic_backend":"GPU Video Diffusion (Wan-AI/Wan2.1-T2V-1.3B-Diffusers)","photorealistic_missing":[],"cuda_available":true,"gpu_device":"Tesla T4","vram_mb":15360,"weights_downloaded":true,"model_loaded":true,"inference_ready":true,"t2v_ready":true,"i2v_ready":false,"t2v_model":"Wan-AI/Wan2.1-T2V-1.3B-Diffusers","capabilities":{"backend":"cuda","device_name":"Tesla T4","gpu_available":true,"vram_mb":15360,"cpu_cores":2,"free_disk_mb":48000,"heavy_generation_ready":true,"recommendation":"Ready"}}""".toByteArray()
                    ex.responseHeaders.add("Content-Type", "application/json")
                    ex.sendResponseHeaders(200, body.size.toLong())
                    ex.responseBody.use { it.write(body) }
                }
                "/api/v1/proof" -> {
                    proofCalls.incrementAndGet()
                    assertTrue("Expected 2s duration_sec in proof request: $reqBody", reqBody.contains("\"duration_sec\":2"))
                    val body = """{"project_id":"colab_t4_proof","verified":true,"is_photorealistic":true,"backend_used":"Wan-AI/Wan2.1-T2V-1.3B-Diffusers","model_name":"Wan-AI/Wan2.1-T2V-1.3B-Diffusers","gpu_device":"Tesla T4","native_resolution":"832x480","frame_count":48,"duration_sec":2.0,"generation_duration_sec":42.5,"final_duration_sec":2.0,"fps":24.0,"texture_detail_score":0.048,"flat_fill_ratio":0.22,"mean_frame_delta":0.021,"proof_mp4_path":"/content/fl_worker_storage/colab_t4_proof/actor_proof.mp4","proof_video_url":"/api/v1/proof/colab_t4_proof/video","verification_result":"PASSED","blockers":[],"message":"Verified 2.00s photorealistic actor proof."}""".toByteArray()
                    ex.responseHeaders.add("Content-Type", "application/json")
                    ex.sendResponseHeaders(200, body.size.toLong())
                    ex.responseBody.use { it.write(body) }
                }
                "/api/v1/proof/colab_t4_proof/video" -> {
                    proofDownloadCalls.incrementAndGet()
                    val header = byteArrayOf(0x00, 0x00, 0x00, 0x18) + "ftypmp42".toByteArray() +
                        byteArrayOf(0x00, 0x00, 0x00, 0x00) + "mp42isommoov".toByteArray()
                    val mp4Bytes = header + ByteArray(64)
                    ex.responseHeaders.add("Content-Type", "video/mp4")
                    ex.sendResponseHeaders(200, mp4Bytes.size.toLong())
                    ex.responseBody.use { it.write(mp4Bytes) }
                }
                else -> ex.sendResponseHeaders(404, -1)
            }
        }
        server.start()

        try {
            app.repository.updateWorkerSettings("http://127.0.0.1:${server.address.port}/api/v1/health", "colab-tok")
            val health = app.repository.testWorkerHealth().getOrThrow()
            assertEquals(true, health.t2vReady)
            assertEquals(false, health.i2vReady)
            assertEquals(false, health.neuralI2vReady)

            // Verify FlCinemaEngine blocks when weights are not downloaded yet even on CUDA
            val unreadyReadiness = FlCinemaEngine.evaluatePhotorealisticReadiness(
                hardwareCaps = app.visionCore.probeHardware(),
                workerHealth = health.copy(weightsDownloaded = false, photorealisticReady = false),
                targetResolution = ResolutionPreset.HD_720
            )
            assertFalse(unreadyReadiness.ready)
            assertTrue(unreadyReadiness.gpuAvailable)
            assertFalse(unreadyReadiness.weightsAvailable)

            val proof = app.repository.runPhotorealisticActorProof(
                promptOverride = "Photorealistic Bollywood hero and heroine talking at dusk in Mumbai."
            )
            assertTrue("Expected Colab T4 proof to verify cleanly: $proof", proof.verified)
            assertTrue("Expected natural micro-texture flag", proof.isPhotorealistic)
            assertEquals("Tesla T4", proof.gpuDevice)
            assertEquals("Wan-AI/Wan2.1-T2V-1.3B-Diffusers", proof.modelName)
            assertEquals(1, proofCalls.get())
            assertEquals(1, proofDownloadCalls.get())
            assertTrue("Expected proof MP4 downloaded locally", File(proof.proofMp4Path).exists())
            assertTrue("Expected >= 1.8s proof duration", proof.finalDurationSec >= 1.8f && proof.finalDurationSec <= 2.3f)
        } finally {
            app.repository.updateWorkerSettings("", "")
            server.stop(0)
        }
    }

    @Test
    fun `streaming wav synthesis supports over 30 minutes without allocating full-film float array`() = runBlocking {
        val app = ApplicationProvider.getApplicationContext<FaceLookVisionApp>()
        val voiceEngine = FlVoiceAndSubtitleEngine(app)
        val outWav = File(app.cacheDir, "feature_31m_stream_test.wav").apply { delete() }
        val durationSec = 1900 // 31 min 40 sec (> 30 min)
        try {
            voiceEngine.mixCinematicAudioWav(
                outFile = outWav,
                durationSec = durationSec,
                ambientKind = "mountain_wind",
                musicMood = "Ambient Cinema",
                voiceWavFile = null,
                sampleRate = 16_000
            )
            assertTrue("Expected >30m WAV file to exist", outWav.exists())
            val expectedBytes = 44L + durationSec.toLong() * 16_000L * 2L
            assertEquals("WAV file byte length must match exact 31m40s PCM header + payload", expectedBytes, outWav.length())
            RandomAccessFile(outWav, "r").use { raf ->
                val header = ByteArray(12)
                raf.readFully(header)
                assertEquals("RIFF", String(header, 0, 4, Charsets.US_ASCII))
                assertEquals("WAVE", String(header, 8, 4, Charsets.US_ASCII))
            }
        } finally {
            outWav.delete()
        }
    }

    @Test
    fun `failed anti-cartoon project card shows connect colab gpu button that opens compute settings and create exposes 180m`() {
        val app = ApplicationProvider.getApplicationContext<FaceLookVisionApp>()
        val pid = runBlocking {
            app.repository.updateWorkerSettings("", "")
            val id = app.repository.createProjectWithStoryboard(
                title = "Bollywood GPU CTA Test",
                prompt = "Photorealistic Bollywood live-action scene with actors.",
                mode = ProjectMode.TEXT_TO_VIDEO,
                targetMinutes = 1,
                sceneDurationSec = 12,
                resolution = ResolutionPreset.SD_480,
                aspectRatio = AspectRatioPreset.LANDSCAPE_16_9,
                visualStyle = VisualStylePreset.BOLLYWOOD_LIVE_ACTION.label,
                voiceLanguage = VoiceLanguage.HINDI,
                musicMood = "Ambient Cinema",
                referenceImageUri = null,
                preferredCamera = null
            )
            app.repository.runUnifiedPipeline(id, shouldPause = { false }, shouldCancel = { false })
            id
        }

        composeRule.waitForIdle()
        val ctaTag = "connect_gpu_card_btn_$pid"
        composeRule.waitUntil(timeoutMillis = 5000L) {
            composeRule.onAllNodesWithTag(ctaTag).fetchSemanticsNodes().isNotEmpty() ||
                composeRule.onAllNodesWithTag("dashboard_list").fetchSemanticsNodes().isNotEmpty()
        }
        composeRule.onNodeWithTag("dashboard_list").performScrollToNode(hasTestTag(ctaTag))
        composeRule.onNodeWithTag(ctaTag).assertIsDisplayed()
        composeRule.onNodeWithTag(ctaTag).performClick()
        composeRule.waitForIdle()

        composeRule.waitUntil(timeoutMillis = 5000L) {
            composeRule.onAllNodesWithTag("engine_compute_list").fetchSemanticsNodes().isNotEmpty()
        }
        composeRule.onNodeWithTag("engine_compute_list").performScrollToNode(hasTestTag("worker_url_input"))
        composeRule.onNodeWithTag("worker_url_input").assertIsDisplayed()

        // Also check Create Studio exposes >30m duration chips up to 180m
        composeRule.onNodeWithTag("nav_create").performClick()
        composeRule.waitForIdle()
        composeRule.onNodeWithTag("create_studio_list").performScrollToNode(hasTestTag("duration_chip_60m"))
        composeRule.onNodeWithTag("duration_chip_60m").performScrollTo().assertIsDisplayed()
        composeRule.onNodeWithTag("duration_chip_180m").performScrollTo().assertIsDisplayed()
    }

    @Test
    fun `fresh cuda worker auto_download ready allowed and 180m preset plus proof watch button shown`() {
        val app = ApplicationProvider.getApplicationContext<FaceLookVisionApp>()
        val validMp4Bytes = byteArrayOf(0, 0, 0, 0x18) + "ftypmp42".toByteArray() +
            byteArrayOf(0, 0, 0, 0) + "mp42isommoov".toByteArray() + ByteArray(64)

        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/") { ex ->
            val path = ex.requestURI.path
            ex.requestBody.readBytes()
            when (path) {
                "/api/v1/health" -> {
                    val body = """{"status":"ok","engine":"FL-Vision Colab T4","learned_model_ready":false,"active_i2v_engine":"fl-micronet-1.0-cpu","neural_i2v_ready":false,"photorealistic_ready":true,"photorealistic_backend":"GPU Video Diffusion (Wan-AI/Wan2.1-T2V-1.3B-Diffusers)","cuda_available":true,"gpu_device":"Tesla T4","vram_mb":15360,"weights_downloaded":false,"model_loaded":false,"inference_ready":true,"t2v_ready":true,"i2v_ready":false,"t2v_model":"Wan-AI/Wan2.1-T2V-1.3B-Diffusers","capabilities":{"backend":"cuda","device_name":"Tesla T4","gpu_available":true,"vram_mb":15360,"cpu_cores":2,"free_disk_mb":48000,"heavy_generation_ready":true,"recommendation":"Ready"}}""".toByteArray()
                    ex.responseHeaders.add("Content-Type", "application/json")
                    ex.sendResponseHeaders(200, body.size.toLong())
                    ex.responseBody.use { it.write(body) }
                }
                "/api/v1/proof/start" -> {
                    val body = """{"job_id":"wproof_ui_1","project_id":"proof_ui_t4","status":"completed","progress":1.0,"completed_scenes":1,"total_scenes":1,"model_checkpoint":"Wan-AI/Wan2.1-T2V-1.3B-Diffusers","error_message":"","export_ready":true,"scenes":[],"proof_result":{"project_id":"proof_ui_t4","verified":true,"is_photorealistic":true,"backend_used":"Wan-AI/Wan2.1-T2V-1.3B-Diffusers","model_name":"Wan-AI/Wan2.1-T2V-1.3B-Diffusers","gpu_device":"Tesla T4","native_resolution":"832x480","frame_count":48,"duration_sec":2.0,"generation_duration_sec":9.5,"final_duration_sec":2.0,"fps":24.0,"texture_detail_score":0.045,"flat_fill_ratio":0.21,"mean_frame_delta":0.02,"proof_mp4_path":"/content/fl_worker_storage/proof_ui_t4/actor_proof.mp4","proof_video_url":"/api/v1/proof/proof_ui_t4/video","verification_result":"PASSED","blockers":[],"message":"Verified 2.00s photorealistic actor proof."}}""".toByteArray()
                    ex.responseHeaders.add("Content-Type", "application/json")
                    ex.sendResponseHeaders(202, body.size.toLong())
                    ex.responseBody.use { it.write(body) }
                }
                "/api/v1/proof/proof_ui_t4/video" -> {
                    ex.responseHeaders.add("Content-Type", "video/mp4")
                    ex.sendResponseHeaders(200, validMp4Bytes.size.toLong())
                    ex.responseBody.use { it.write(validMp4Bytes) }
                }
                else -> ex.sendResponseHeaders(404, -1)
            }
        }
        server.start()

        try {
            val freshHealth = runBlocking {
                val h = app.repository.saveAndTestWorkerConnection(
                    "http://127.0.0.1:${server.address.port}",
                    "ui-proof-tok"
                ).getOrThrow()
                h
            }
            val firstRunReadiness = FlCinemaEngine.evaluatePhotorealisticReadiness(
                hardwareCaps = app.visionCore.probeHardware(),
                workerHealth = freshHealth,
                targetResolution = ResolutionPreset.SD_480
            )
            assertTrue(
                "Fresh CUDA worker with photorealisticReady=true & weightsDownloaded=false should be ready for first-run HF download: $firstRunReadiness",
                firstRunReadiness.ready
            )

            composeRule.waitForIdle()
            composeRule.onNodeWithTag("dashboard_list").performScrollToNode(hasTestTag("dash_long_video_btn"))
            composeRule.onNodeWithTag("dash_long_video_btn").performClick()
            composeRule.waitForIdle()

            composeRule.onNodeWithTag("create_studio_list").performScrollToNode(hasTestTag("bollywood_3hr_preset_btn"))
            composeRule.onNodeWithTag("bollywood_3hr_preset_btn").assertIsDisplayed()
            composeRule.onNodeWithTag("create_studio_list").performScrollToNode(hasTestTag("generate_continuous_btn"))
            composeRule.onNodeWithTag("generate_continuous_btn").assertIsDisplayed()

            composeRule.onNodeWithTag("create_studio_list").performScrollToNode(hasTestTag("run_actor_proof_btn"))
            composeRule.onNodeWithTag("run_actor_proof_btn").performClick()

            composeRule.waitUntil(timeoutMillis = 6000L) {
                composeRule.onAllNodesWithTag("watch_actor_proof_btn").fetchSemanticsNodes().isNotEmpty()
            }
            composeRule.onNodeWithTag("create_studio_list").performScrollToNode(hasTestTag("watch_actor_proof_btn"))
            composeRule.onNodeWithTag("watch_actor_proof_btn").assertIsDisplayed()
            composeRule.onNodeWithTag("share_actor_proof_btn").assertIsDisplayed()
        } finally {
            runBlocking { app.repository.updateWorkerSettings("", "") }
            server.stop(0)
        }
    }
}
