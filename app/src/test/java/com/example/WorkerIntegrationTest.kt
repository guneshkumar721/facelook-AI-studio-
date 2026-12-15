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
}
