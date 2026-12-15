package com.example

import androidx.test.core.app.ApplicationProvider
import com.example.data.model.AspectRatioPreset
import com.example.data.model.ProjectMode
import com.example.data.model.ProjectStatus
import com.example.data.model.ResolutionPreset
import com.example.data.model.SceneStatus
import com.example.data.model.VoiceLanguage
import com.sun.net.httpserver.HttpServer
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import java.io.File
import java.net.InetSocketAddress
import java.util.concurrent.atomic.AtomicInteger

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [36])
class WorkerIntegrationTest {

    @Test
    fun `android repository integrates with worker health auth submit poll fail retry mp4 download and validation`() = runBlocking {
        val app = ApplicationProvider.getApplicationContext<FaceLookVisionApp>()
        val pollCount = AtomicInteger(0)
        val failFirstRun = AtomicInteger(1)
        val expectedToken = "Bearer fl-android-secret"
        val validMp4Bytes = byteArrayOf(0, 0, 0, 0x18) + "ftypmp42".toByteArray() +
            byteArrayOf(0, 0, 0, 0) + "mp42isommoov".toByteArray() + ByteArray(512)

        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/") { ex ->
            val auth = ex.requestHeaders.getFirst("Authorization") ?: ""
            if (auth != expectedToken) {
                val msg = """{"detail":"Unauthorized"}""".toByteArray()
                ex.sendResponseHeaders(401, msg.size.toLong())
                ex.responseBody.use { it.write(msg) }
                return@createContext
            }
            val path = ex.requestURI.path
            ex.requestBody.readBytes()
            when {
                path == "/api/v1/health" -> {
                    val body = """{"status":"ok","engine":"FL-Vision Engine 1.0","learned_model_ready":true,"capabilities":{"backend":"cpu","device_name":"TestWorker","gpu_available":false,"vram_mb":0,"cpu_cores":4,"free_disk_mb":10240,"heavy_generation_ready":false,"recommendation":"Ready"}}""".toByteArray()
                    ex.responseHeaders.add("Content-Type", "application/json")
                    ex.sendResponseHeaders(200, body.size.toLong())
                    ex.responseBody.use { it.write(body) }
                }
                path == "/api/v1/projects/submit" -> {
                    val body = """{"project_id":"p1","scene_count":2,"character_bible":"[ANCHOR:1234]"}""".toByteArray()
                    ex.responseHeaders.add("Content-Type", "application/json")
                    ex.sendResponseHeaders(200, body.size.toLong())
                    ex.responseBody.use { it.write(body) }
                }
                path == "/api/v1/jobs/start" -> {
                    val body = """{"job_id":"wjob_test1","project_id":"p1","status":"running","progress":0.0,"completed_scenes":0,"total_scenes":2,"model_checkpoint":"fl_micronet_v1.0.0.flckpt.json","error_message":"","export_ready":false,"scenes":[]}""".toByteArray()
                    ex.responseHeaders.add("Content-Type", "application/json")
                    ex.sendResponseHeaders(202, body.size.toLong())
                    ex.responseBody.use { it.write(body) }
                }
                path.startsWith("/api/v1/jobs/") && path.endsWith("/retry") -> {
                    failFirstRun.set(0)
                    pollCount.set(0)
                    val body = """{"job_id":"wjob_test1","project_id":"p1","status":"running","progress":0.5,"completed_scenes":1,"total_scenes":2,"model_checkpoint":"fl_micronet_v1.0.0.flckpt.json","error_message":"","export_ready":false,"scenes":[]}""".toByteArray()
                    ex.responseHeaders.add("Content-Type", "application/json")
                    ex.sendResponseHeaders(202, body.size.toLong())
                    ex.responseBody.use { it.write(body) }
                }
                path.startsWith("/api/v1/jobs/") -> {
                    val body = if (failFirstRun.get() == 1) {
                        """{"job_id":"wjob_test1","project_id":"p1","status":"failed","progress":0.5,"completed_scenes":1,"total_scenes":2,"model_checkpoint":"fl_micronet_v1.0.0.flckpt.json","error_message":"Scene 2 failed on worker","export_ready":false,"scenes":[]}""".toByteArray()
                    } else {
                        val p = pollCount.incrementAndGet()
                        if (p == 1) {
                            """{"job_id":"wjob_test1","project_id":"p1","status":"completed","progress":1.0,"completed_scenes":2,"total_scenes":2,"model_checkpoint":"fl_micronet_v1.0.0.flckpt.json","error_message":"","export_ready":true,"scenes":[]}""".toByteArray()
                        } else {
                            """{"job_id":"wjob_test1","project_id":"p1","status":"completed","progress":1.0,"completed_scenes":2,"total_scenes":2,"model_checkpoint":"fl_micronet_v1.0.0.flckpt.json","error_message":"","export_ready":true,"scenes":[]}""".toByteArray()
                        }
                    }
                    ex.responseHeaders.add("Content-Type", "application/json")
                    ex.sendResponseHeaders(200, body.size.toLong())
                    ex.responseBody.use { it.write(body) }
                }
                path.startsWith("/api/v1/exports/") -> {
                    ex.responseHeaders.add("Content-Type", "video/mp4")
                    ex.sendResponseHeaders(200, validMp4Bytes.size.toLong())
                    ex.responseBody.use { it.write(validMp4Bytes) }
                }
                else -> ex.sendResponseHeaders(404, -1)
            }
        }
        server.start()
        val baseUrl = "http://127.0.0.1:${server.address.port}"

        try {
            val pid = app.repository.createProjectWithStoryboard(
                title = "Worker E2E",
                prompt = "Cyan orb gliding right. Amber light rising.",
                mode = ProjectMode.TEXT_TO_VIDEO,
                targetMinutes = 1,
                sceneDurationSec = 20,
                resolution = ResolutionPreset.SD_360,
                aspectRatio = AspectRatioPreset.LANDSCAPE_16_9,
                visualStyle = "Cinematic Realism",
                voiceLanguage = VoiceLanguage.ENGLISH,
                musicMood = "Ambient Cinema",
                referenceImageUri = null,
                preferredCamera = null
            )

            // 1. Bad token fails 401
            app.repository.updateWorkerSettings(baseUrl, "wrong-token")
            assertTrue(app.repository.testWorkerHealth().isFailure)

            // 2. Valid token passes health
            app.repository.updateWorkerSettings(baseUrl, "fl-android-secret")
            val health = app.repository.testWorkerHealth().getOrThrow()
            assertTrue(health.learnedModelReady)

            // 3. Initial run hits worker failure on scene 2
            val firstAttempt = app.repository.runLearnedWorkerGeneration(pid)
            assertTrue(firstAttempt.isFailure)
            assertEquals(ProjectStatus.FAILED.id, app.repository.observeProject(pid).first()?.status)

            // 4. Retry succeeds, downloads MP4, validates container, marks project COMPLETED
            val retryResult = app.repository.runLearnedWorkerGeneration(pid, retryExistingJobId = "wjob_test1")
            assertTrue(retryResult.isSuccess)
            val validation = retryResult.getOrThrow()
            assertTrue(validation.exists && validation.hasValidMp4Container)
            val updatedProj = app.repository.observeProject(pid).first()
            assertEquals(ProjectStatus.COMPLETED.id, updatedProj?.status)
            assertTrue(File(updatedProj?.finalMp4Path ?: "").exists())
        } finally {
            server.stop(0)
        }
    }

    @Test
    fun `android repository exchanges one-time pairing code verifies health and rotates bearer token cleanly`() = runBlocking {
        val app = ApplicationProvider.getApplicationContext<FaceLookVisionApp>()
        var currentSecret = "flk_InitialColabNgrokSecret_123456"
        var pairingCodeAvailable = true
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        val baseUrl = "http://127.0.0.1:${server.address.port}"

        server.createContext("/") { ex ->
            val path = ex.requestURI.path
            val bodyText = ex.requestBody.readBytes().decodeToString()
            if (path == "/api/v1/pairing/exchange") {
                if (pairingCodeAvailable && bodyText.contains("PAIR-ABCD-1234")) {
                    pairingCodeAvailable = false
                    val resp = """{"worker_url":"$baseUrl","token":"$currentSecret","token_fingerprint":"sha256:init1234","paired":true}""".toByteArray()
                    ex.responseHeaders.add("Content-Type", "application/json")
                    ex.sendResponseHeaders(200, resp.size.toLong())
                    ex.responseBody.use { it.write(resp) }
                } else {
                    val err = """{"detail":"Invalid or already used pairing code"}""".toByteArray()
                    ex.sendResponseHeaders(401, err.size.toLong())
                    ex.responseBody.use { it.write(err) }
                }
                return@createContext
            }

            val auth = ex.requestHeaders.getFirst("Authorization") ?: ""
            if (auth != "Bearer $currentSecret") {
                val err = """{"detail":"Unauthorized"}""".toByteArray()
                ex.sendResponseHeaders(401, err.size.toLong())
                ex.responseBody.use { it.write(err) }
                return@createContext
            }

            when (path) {
                "/api/v1/health" -> {
                    val resp = """{"status":"ok","engine":"FL-Vision Colab T4","token_fingerprint":"sha256:verified99","learned_model_ready":true,"photorealistic_ready":true,"capabilities":{"backend":"cuda","device_name":"Tesla T4","gpu_available":true,"vram_mb":15360,"cpu_cores":2,"free_disk_mb":48000,"heavy_generation_ready":true,"recommendation":"Ready"}}""".toByteArray()
                    ex.responseHeaders.add("Content-Type", "application/json")
                    ex.sendResponseHeaders(200, resp.size.toLong())
                    ex.responseBody.use { it.write(resp) }
                }
                "/api/v1/auth/rotate" -> {
                    currentSecret = "flk_RotatedColabNgrokSecret_999999"
                    val resp = """{"token":"$currentSecret","token_fingerprint":"sha256:rot999999","rotated":true}""".toByteArray()
                    ex.responseHeaders.add("Content-Type", "application/json")
                    ex.sendResponseHeaders(200, resp.size.toLong())
                    ex.responseBody.use { it.write(resp) }
                }
                else -> ex.sendResponseHeaders(404, -1)
            }
        }
        server.start()

        try {
            app.repository.updateWorkerSettings("", "")

            // Normalize ngrok scheme automatically without losing localhost support
            assertEquals(
                "https://my-t4.ngrok-free.app",
                app.repository.normalizeWorkerBaseUrl("http://my-t4.ngrok-free.app/")
            )
            assertEquals(
                "https://my-t4.ngrok-free.app",
                app.repository.normalizeWorkerBaseUrl("my-t4.ngrok-free.app")
            )
            assertEquals(
                "http://127.0.0.1:8787",
                app.repository.normalizeWorkerBaseUrl("127.0.0.1:8787/")
            )

            // Pair once via 5-min one-time code -> saves token & verifies /api/v1/health
            val pairedHealth = app.repository.pairWorkerWithCode(baseUrl, "PAIR-ABCD-1234").getOrThrow()
            assertEquals("Tesla T4", pairedHealth.capabilities.deviceName)
            assertEquals("sha256:verified99", pairedHealth.tokenFingerprint)

            // Second exchange attempt with same single-use code fails 401
            assertTrue(app.repository.pairWorkerWithCode(baseUrl, "PAIR-ABCD-1234").isFailure)

            // Rotate Bearer token cleanly -> old secret invalidated, new secret passes health
            val rotatedFp = app.repository.rotateWorkerToken().getOrThrow()
            assertEquals("sha256:rot999999", rotatedFp)
            val savedAfterRotate = app.repository.studioSettings.first()
            assertEquals("flk_RotatedColabNgrokSecret_999999", savedAfterRotate.workerToken)
            assertTrue(app.repository.testWorkerHealth().isSuccess)
        } finally {
            app.repository.updateWorkerSettings("", "")
            server.stop(0)
        }
    }

    @Test
    fun `normalizeWorkerBaseUrl strips paths queries fragments and saveAndTestWorkerConnection fixes race`() = runBlocking {
        val app = ApplicationProvider.getApplicationContext<FaceLookVisionApp>()
        assertEquals(
            "https://my-t4.ngrok-free.app",
            app.repository.normalizeWorkerBaseUrl("https://my-t4.ngrok-free.app/api/v1/health?foo=1#bar")
        )
        assertEquals(
            "https://my-t4.ngrok-free.app",
            app.repository.normalizeWorkerBaseUrl("http://my-t4.ngrok-free.app/api/v1/")
        )
        assertEquals(
            "http://127.0.0.1:8787",
            app.repository.normalizeWorkerBaseUrl("127.0.0.1:8787/health?ok=true")
        )

        val secretToken = "flk_SaveAndTestSecret_DoNotLeak999"
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        val requestedPaths = mutableListOf<String>()
        var mode = "healthy"
        server.createContext("/") { ex ->
            requestedPaths.add(ex.requestURI.path)
            ex.requestBody.readBytes()
            val auth = ex.requestHeaders.getFirst("Authorization") ?: ""
            when (mode) {
                "ngrok_offline" -> {
                    val body = "<html><body>ERR_NGROK_3200: The endpoint is offline.</body></html>".toByteArray()
                    ex.sendResponseHeaders(404, body.size.toLong())
                    ex.responseBody.use { it.write(body) }
                }
                "http_404" -> {
                    val body = """{"detail":"Unknown GET route"}""".toByteArray()
                    ex.sendResponseHeaders(404, body.size.toLong())
                    ex.responseBody.use { it.write(body) }
                }
                "http_429" -> {
                    val body = """{"detail":"Too many requests"}""".toByteArray()
                    ex.sendResponseHeaders(429, body.size.toLong())
                    ex.responseBody.use { it.write(body) }
                }
                else -> {
                    if (auth != "Bearer $secretToken") {
                        val body = """{"detail":"Invalid token Bearer $secretToken"}""".toByteArray()
                        ex.sendResponseHeaders(401, body.size.toLong())
                        ex.responseBody.use { it.write(body) }
                    } else {
                        val body = """{"status":"ok","engine":"FL-Vision Colab T4","learned_model_ready":false,"active_i2v_engine":"fl-micronet-1.0-cpu","neural_i2v_ready":false,"photorealistic_ready":true,"photorealistic_backend":"GPU Video Diffusion (Wan-AI/Wan2.1-T2V-1.3B-Diffusers)","cuda_available":true,"gpu_device":"Tesla T4","vram_mb":15360,"weights_downloaded":true,"model_loaded":true,"inference_ready":true,"t2v_ready":true,"i2v_ready":false,"t2v_model":"Wan-AI/Wan2.1-T2V-1.3B-Diffusers","capabilities":{"backend":"cuda","device_name":"Tesla T4","gpu_available":true,"vram_mb":15360,"cpu_cores":2,"free_disk_mb":48000,"heavy_generation_ready":true,"recommendation":"Ready"}}""".toByteArray()
                        ex.responseHeaders.add("Content-Type", "application/json")
                        ex.sendResponseHeaders(200, body.size.toLong())
                        ex.responseBody.use { it.write(body) }
                    }
                }
            }
        }
        server.start()
        val rawUrlWithPath = "http://127.0.0.1:${server.address.port}/api/v1/health?from=copy#frag"

        try {
            app.repository.updateWorkerSettings("", "")

            // Atomic save-and-test strips /api/v1/health and connects cleanly on first call
            val okHealth = app.repository.saveAndTestWorkerConnection(rawUrlWithPath, secretToken).getOrThrow()
            assertEquals("Tesla T4", okHealth.gpuDevice)
            assertEquals(true, okHealth.t2vReady)
            assertEquals(false, okHealth.i2vReady)
            assertEquals(listOf("/api/v1/health"), requestedPaths)

            // Distinguishes ERR_NGROK_3200 without leaking tokens
            mode = "ngrok_offline"
            val errNgrok = app.repository.testWorkerHealth().exceptionOrNull()?.message.orEmpty()
            assertTrue("Expected ERR_NGROK_3200 message, got: $errNgrok", errNgrok.contains("ERR_NGROK_3200"))
            assertTrue(!errNgrok.contains(secretToken))

            // Distinguishes generic 404 route error
            mode = "http_404"
            val err404 = app.repository.testWorkerHealth().exceptionOrNull()?.message.orEmpty()
            assertTrue("Expected HTTP 404 message, got: $err404", err404.contains("HTTP 404"))

            // Distinguishes 429 rate limit
            mode = "http_429"
            val err429 = app.repository.testWorkerHealth().exceptionOrNull()?.message.orEmpty()
            assertTrue("Expected HTTP 429 message, got: $err429", err429.contains("HTTP 429"))

            // Distinguishes 401 auth failure and NEVER leaks raw bearer token
            mode = "healthy"
            val wrongRes = app.repository.saveAndTestWorkerConnection(rawUrlWithPath, "wrong-secret")
            val err401 = wrongRes.exceptionOrNull()?.message.orEmpty()
            assertTrue("Expected HTTP 401 message, got: $err401", err401.contains("HTTP 401"))
            assertTrue("Must never leak secret token in error text", !err401.contains(secretToken))
        } finally {
            app.repository.updateWorkerSettings("", "")
            server.stop(0)
        }
    }

    @Test
    fun `runPhotorealisticActorProof uses async proof_start job polling even before weights cached`() = runBlocking {
        val app = ApplicationProvider.getApplicationContext<FaceLookVisionApp>()
        val startCalls = AtomicInteger(0)
        val jobPollCalls = AtomicInteger(0)
        val syncProofCalls = AtomicInteger(0)
        val downloadCalls = AtomicInteger(0)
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
                    startCalls.incrementAndGet()
                    val body = """{"job_id":"wproof_async_1","project_id":"proof_async_t4","status":"queued","progress":0.05,"completed_scenes":0,"total_scenes":1,"model_checkpoint":"photorealistic_proof","error_message":"","export_ready":false,"scenes":[],"proof_result":null}""".toByteArray()
                    ex.responseHeaders.add("Content-Type", "application/json")
                    ex.sendResponseHeaders(202, body.size.toLong())
                    ex.responseBody.use { it.write(body) }
                }
                "/api/v1/jobs/wproof_async_1" -> {
                    val p = jobPollCalls.incrementAndGet()
                    val body = if (p == 1) {
                        """{"job_id":"wproof_async_1","project_id":"proof_async_t4","status":"running","progress":0.4,"completed_scenes":0,"total_scenes":1,"model_checkpoint":"photorealistic_proof","error_message":"","export_ready":false,"scenes":[],"proof_result":null}""".toByteArray()
                    } else {
                        """{"job_id":"wproof_async_1","project_id":"proof_async_t4","status":"completed","progress":1.0,"completed_scenes":1,"total_scenes":1,"model_checkpoint":"Wan-AI/Wan2.1-T2V-1.3B-Diffusers","error_message":"","export_ready":true,"scenes":[],"proof_result":{"project_id":"proof_async_t4","verified":true,"is_photorealistic":true,"backend_used":"Wan-AI/Wan2.1-T2V-1.3B-Diffusers","model_name":"Wan-AI/Wan2.1-T2V-1.3B-Diffusers","gpu_device":"Tesla T4","native_resolution":"832x480","frame_count":48,"duration_sec":2.0,"generation_duration_sec":18.4,"final_duration_sec":2.0,"fps":24.0,"texture_detail_score":0.045,"flat_fill_ratio":0.21,"mean_frame_delta":0.02,"proof_mp4_path":"/content/fl_worker_storage/proof_async_t4/actor_proof.mp4","proof_video_url":"/api/v1/proof/proof_async_t4/video","verification_result":"PASSED","blockers":[],"message":"Verified 2.00s photorealistic actor proof."}}""".toByteArray()
                    }
                    ex.responseHeaders.add("Content-Type", "application/json")
                    ex.sendResponseHeaders(200, body.size.toLong())
                    ex.responseBody.use { it.write(body) }
                }
                "/api/v1/proof/proof_async_t4/video" -> {
                    downloadCalls.incrementAndGet()
                    ex.responseHeaders.add("Content-Type", "video/mp4")
                    ex.sendResponseHeaders(200, validMp4Bytes.size.toLong())
                    ex.responseBody.use { it.write(validMp4Bytes) }
                }
                "/api/v1/proof" -> {
                    syncProofCalls.incrementAndGet()
                    ex.sendResponseHeaders(500, -1)
                }
                else -> ex.sendResponseHeaders(404, -1)
            }
        }
        server.start()

        try {
            app.repository.updateWorkerSettings("http://127.0.0.1:${server.address.port}", "tok-async")
            val proof = app.repository.runPhotorealisticActorProof(
                promptOverride = "Photorealistic Bollywood hero in rain."
            )
            assertTrue("Expected async proof to verify cleanly: $proof", proof.verified)
            assertTrue(proof.isPhotorealistic)
            assertEquals(1, startCalls.get())
            assertTrue("Expected polling on /api/v1/jobs/wproof_async_1", jobPollCalls.get() >= 2)
            assertEquals("Should not fall back to synchronous /api/v1/proof when 202 works", 0, syncProofCalls.get())
            assertEquals(1, downloadCalls.get())
            assertTrue(File(proof.proofMp4Path).exists())
        } finally {
            app.repository.updateWorkerSettings("", "")
            server.stop(0)
        }
    }
}
