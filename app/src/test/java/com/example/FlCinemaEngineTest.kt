package com.example

import android.content.Context
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.assertTextContains
import androidx.compose.ui.test.hasTestTag
import androidx.compose.ui.test.junit4.createAndroidComposeRule
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollTo
import androidx.compose.ui.test.performScrollToNode
import androidx.sqlite.db.SupportSQLiteDatabase
import androidx.sqlite.db.SupportSQLiteOpenHelper
import androidx.sqlite.db.framework.FrameworkSQLiteOpenHelperFactory
import androidx.test.core.app.ApplicationProvider
import com.example.data.local.FaceLookDatabase
import com.example.data.model.AmbientSoundPreset
import com.example.data.model.AspectRatioPreset
import com.example.data.model.CameraMotionPreset
import com.example.data.model.ColorGradePreset
import com.example.data.model.FpsPreset
import com.example.data.model.HardwareCapabilities
import com.example.data.model.ProjectMode
import com.example.data.model.QualityControlReport
import com.example.data.model.ResolutionPreset
import com.example.data.model.VoiceLanguage
import com.example.data.remote.WorkerCapabilitiesDto
import com.example.data.remote.WorkerHealthResponse
import com.example.data.remote.WorkerTrainedModelDto
import com.example.engine.FlCinemaEngine
import com.example.engine.FlVoiceAndSubtitleEngine
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import java.io.File
import kotlin.io.path.createTempDirectory

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [36])
class FlCinemaEngineTest {

    @get:Rule
    val composeRule = createAndroidComposeRule<MainActivity>()

    private fun testHardwareCaps(): HardwareCapabilities = HardwareCapabilities(
        cpuCores = 8,
        totalRamMb = 8192,
        availableRamMb = 4096,
        freeDiskMb = 16384,
        vulkanSupported = true,
        hardwareAvcEncoderName = "OMX.google.h264.encoder",
        localHeavyModelCapable = false,
        summary = "Test Device"
    )

    @Test
    fun `resolution gating never falsely unlocks 1080p or 4K without trained DiT and VRAM`() {
        val caps = testHardwareCaps()
        val cpuAvailability = FlCinemaEngine.evaluateResolutionAvailability(caps, workerHealth = null)
            .associateBy { it.preset }

        assertTrue(cpuAvailability[ResolutionPreset.SD_480]?.isSupported == true)
        assertFalse(cpuAvailability[ResolutionPreset.HD_720]?.isSupported == true)
        assertFalse(cpuAvailability[ResolutionPreset.FHD_1080]?.isSupported == true)
        assertFalse(cpuAvailability[ResolutionPreset.QHD_1440]?.isSupported == true)
        assertFalse(cpuAvailability[ResolutionPreset.UHD_2160]?.isSupported == true)

        val midGpuHealth = WorkerHealthResponse(
            status = "ok",
            learnedModelReady = true,
            capabilities = WorkerCapabilitiesDto(gpuAvailable = true, vramMb = 8192),
            trainedModels = listOf(WorkerTrainedModelDto(modelId = "fl-dit-1.0", isTrained = true))
        )
        val midGpu = FlCinemaEngine.evaluateResolutionAvailability(caps, midGpuHealth).associateBy { it.preset }
        assertTrue(midGpu[ResolutionPreset.HD_720]?.isSupported == true)
        assertFalse(midGpu[ResolutionPreset.FHD_1080]?.isSupported == true)
        assertFalse(midGpu[ResolutionPreset.UHD_2160]?.isSupported == true)

        val highGpuHealth = WorkerHealthResponse(
            status = "ok",
            learnedModelReady = true,
            capabilities = WorkerCapabilitiesDto(gpuAvailable = true, vramMb = 24576),
            trainedModels = listOf(WorkerTrainedModelDto(modelId = "fl-dit-1.0", isTrained = true))
        )
        val highGpu = FlCinemaEngine.evaluateResolutionAvailability(caps, highGpuHealth)
        assertTrue(highGpu.all { it.isSupported })
    }

    @Test
    fun `all 10 cinematic camera presets and 24-60 fps non-duplicate temporal phases work`() {
        assertEquals(10, CameraMotionPreset.entries.size)
        assertEquals(listOf(24, 25, 30, 60), FpsPreset.entries.map { it.fps })

        FpsPreset.entries.forEach { preset ->
            val total = preset.fps * 2
            val phases = (0 until total).map { idx ->
                FlCinemaEngine.warpSlowMotionPhase(idx, total, CameraMotionPreset.SLOW_MOTION)
            }
            for (i in 0 until phases.lastIndex) {
                assertTrue("Frames must have strictly distinct phases", phases[i] < phases[i + 1])
            }
        }
    }

    @Test
    fun `cinematic audio mixer produces valid RIFF WAVE file and QC JSON round-trips`() {
        val context = ApplicationProvider.getApplicationContext<Context>()
        val voiceEngine = FlVoiceAndSubtitleEngine(context)
        val tmpDir = createTempDirectory("fl_cinema_wav").toFile()
        try {
            val outWav = File(tmpDir, "cinema_mix.wav")
            voiceEngine.mixCinematicAudioWav(
                outFile = outWav,
                durationSec = 2,
                ambientKind = AmbientSoundPreset.CITY_RAIN.id,
                musicMood = "Orchestral Pulse"
            )
            assertTrue(outWav.exists())
            assertEquals(44L + 16000L * 2L * 2L, outWav.length())

            val qc = QualityControlReport(
                passed = true,
                codec = "h264",
                width = 854,
                height = 480,
                fps = 24f,
                durationSec = 2f,
                frameCount = 48,
                nativeModelResolution = "32x32",
                isUpscaledOutput = true,
                duplicateFrameCount = 0,
                duplicateFrameRatio = 0f,
                flickerScore = 0.01f,
                temporalSmoothnessPsnr = 31.5f,
                sceneDiscontinuityCount = 0,
                audioPresent = true,
                audioSyncDeltaMs = 4.2f,
                subjectIdentityScore = 0.94f,
                findings = listOf("Upscaled preview notice")
            )
            val json = FlCinemaEngine.toJson(qc)
            val parsed = FlCinemaEngine.fromJson(json)
            assertNotNull(parsed)
            assertEquals(854, parsed?.width)
            assertEquals(24f, parsed?.fps ?: 0f, 0.01f)
            assertTrue(parsed?.isUpscaledOutput == true)
        } finally {
            tmpDir.deleteRecursively()
        }
    }

    @Test
    fun `room migration 1 to 2 preserves existing user project records`() {
        val context = ApplicationProvider.getApplicationContext<Context>()
        val dbName = "migration_test_${System.currentTimeMillis()}.db"
        val factory = FrameworkSQLiteOpenHelperFactory()
        val helper = factory.create(
            SupportSQLiteOpenHelper.Configuration.builder(context)
                .name(dbName)
                .callback(object : SupportSQLiteOpenHelper.Callback(1) {
                    override fun onCreate(db: SupportSQLiteDatabase) {
                        db.execSQL(
                            """
                            CREATE TABLE IF NOT EXISTS projects (
                                id TEXT NOT NULL PRIMARY KEY,
                                title TEXT NOT NULL,
                                prompt TEXT NOT NULL,
                                mode TEXT NOT NULL,
                                targetMinutes INTEGER NOT NULL,
                                sceneDurationSec INTEGER NOT NULL,
                                resolutionLabel TEXT NOT NULL,
                                aspectRatioLabel TEXT NOT NULL,
                                visualStyle TEXT NOT NULL,
                                voiceLanguage TEXT NOT NULL,
                                musicMood TEXT NOT NULL,
                                referenceImageUri TEXT,
                                characterBible TEXT NOT NULL,
                                status TEXT NOT NULL,
                                completedScenes INTEGER NOT NULL,
                                totalScenes INTEGER NOT NULL,
                                finalMp4Path TEXT,
                                srtPath TEXT,
                                voiceAudioPath TEXT,
                                errorMessage TEXT,
                                createdAt INTEGER NOT NULL,
                                updatedAt INTEGER NOT NULL
                            )
                            """.trimIndent()
                        )
                        db.execSQL(
                            """
                            INSERT INTO projects VALUES (
                                'legacy_p1', 'Legacy Project', 'Mountains at dawn', 'text2video',
                                1, 12, '480p SD', '16:9', 'Cinematic Realism', 'en', 'Ambient Cinema',
                                NULL, '[ANCHOR:1]', 'storyboarded', 0, 5, NULL, NULL, NULL, NULL, 1000, 1000
                            )
                            """.trimIndent()
                        )
                    }

                    override fun onUpgrade(db: SupportSQLiteDatabase, oldVersion: Int, newVersion: Int) {}
                })
                .build()
        )
        val rawDb = helper.writableDatabase
        FaceLookDatabase.MIGRATION_1_2.migrate(rawDb)
        rawDb.query("SELECT title, fps, colorGrade, ambientSound, qcReportJson FROM projects WHERE id = 'legacy_p1'").use { cursor ->
            assertTrue(cursor.moveToFirst())
            assertEquals("Legacy Project", cursor.getString(0))
            assertEquals(24, cursor.getInt(1))
            assertEquals("teal_orange", cursor.getString(2))
            assertEquals("mountain_wind", cursor.getString(3))
            assertTrue(cursor.isNull(4))
        }
        helper.close()
        context.deleteDatabase(dbName)
    }

    @Test
    fun `repository rejects unbacked 4K local synthesis and persists cinematic FPS and color grade`() = runBlocking {
        val app = ApplicationProvider.getApplicationContext<FaceLookVisionApp>()
        val pid4k = app.repository.createProjectWithStoryboard(
            title = "Locked 4K Test",
            prompt = "Ocean waves breaking beneath aurora borealis.",
            mode = ProjectMode.TEXT_TO_VIDEO,
            targetMinutes = 1,
            sceneDurationSec = 12,
            resolution = ResolutionPreset.UHD_2160,
            aspectRatio = AspectRatioPreset.LANDSCAPE_16_9,
            visualStyle = "Cinematic Realism",
            voiceLanguage = VoiceLanguage.ENGLISH,
            musicMood = "Ambient Cinema",
            referenceImageUri = null,
            preferredCamera = CameraMotionPreset.AERIAL_SHOT,
            fps = FpsPreset.FPS_60,
            colorGrade = ColorGradePreset.ANAMORPHIC_NOIR,
            ambientSound = AmbientSoundPreset.MOUNTAIN_WIND
        )
        val saved = app.repository.observeProject(pid4k).first()
        assertEquals(60, saved?.fps)
        assertEquals("anamorphic_noir", saved?.colorGrade)

        var threw = false
        try {
            app.repository.synthesizeScenes(pid4k) { false }
        } catch (expected: IllegalStateException) {
            threw = expected.message?.contains("FL-DiT 1.0") == true
        }
        assertTrue("On-device synth must reject 4K without trained GPU DiT", threw)
    }

    @Test
    fun `create studio UI shows locked 4K badge and honest hardware notice on click`() {
        composeRule.waitForIdle()
        composeRule.onNodeWithTag("dash_text2video_btn").performClick()
        composeRule.waitForIdle()

        composeRule.onNodeWithTag("create_studio_list").performScrollToNode(hasTestTag("res_chip_2160p"))
        composeRule.onNodeWithTag("res_chip_2160p").performScrollTo().performClick()
        composeRule.waitForIdle()
        composeRule.onNodeWithTag("create_studio_list").performScrollToNode(hasTestTag("resolution_gate_notice"))
        val notice = composeRule.onNodeWithTag("resolution_gate_notice")
        notice.assertIsDisplayed()
        notice.assertTextContains("FL-DiT 1.0", substring = true)
    }
}
