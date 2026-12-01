package com.example

import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.assertTextContains
import androidx.compose.ui.test.junit4.createAndroidComposeRule
import androidx.compose.ui.test.onAllNodesWithTag
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollTo
import androidx.test.core.app.ApplicationProvider
import com.example.data.model.AmbientSoundPreset
import com.example.data.model.AspectRatioPreset
import com.example.data.model.CameraMotionPreset
import com.example.data.model.ColorGradePreset
import com.example.data.model.FpsPreset
import com.example.data.model.ProjectMode
import com.example.data.model.ProjectStatus
import com.example.data.model.ResolutionPreset
import com.example.data.model.SceneStatus
import com.example.data.model.VoiceLanguage
import com.example.engine.FlCinemaEngine
import com.example.engine.FlRenderEngine
import com.example.engine.StructuralMp4Codec
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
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
class FlTinyPipelineEndToEndTest {

    @get:Rule
    val composeRule = createAndroidComposeRule<MainActivity>()

    @Test
    fun `structural mp4 codec writes 5 valid H264 baseline clips and concatenates full 60s MP4`() {
        val tmpDir = createTempDirectory("fl_struct_mp4").toFile()
        try {
            val clipFiles = (0 until 5).map { idx ->
                val clip = File(tmpDir, "scene_${idx + 1}.mp4")
                StructuralMp4Codec.writeMp4FromFrameDrawer(
                    outFile = clip,
                    width = 160,
                    height = 96,
                    durationSec = 12,
                    frameCount = 12
                ) { frameIdx, total, canvas ->
                    canvas.drawRGB(20 + idx * 30, 40 + (frameIdx * 255) / total, 120)
                }
                assertTrue("Scene clip ${idx + 1} must exist", clip.exists() && clip.length() > 1000L)
                clip
            }

            val finalMp4 = File(tmpDir, "assembled_final.mp4")
            val ok = StructuralMp4Codec.concatenateMp4s(clipFiles, finalMp4)
            assertTrue("Concatenation must succeed", ok)
            assertTrue(finalMp4.exists() && finalMp4.length() > 5000L)

            val info = StructuralMp4Codec.inspectMp4Metadata(finalMp4)
            assertNotNull(info)
            assertTrue(info!!.hasVideoTrack)
            assertEquals("avc1", info.codec)
            assertEquals(160, info.width)
            assertEquals(96, info.height)
            assertEquals(60, info.frameCount)
            assertEquals(60_000L, info.durationMs)
        } finally {
            tmpDir.deleteRecursively()
        }
    }

    @Test
    fun `on-device FL-Tiny Auto-Generate Film completes all 5 scenes and saves validated MP4 in Library`(): Unit = runBlocking {
        val app = ApplicationProvider.getApplicationContext<FaceLookVisionApp>()
        app.repository.updateWorkerSettings("", "")

        val pid = app.repository.createProjectWithStoryboard(
            title = "Karakoram Sunrise 480p",
            prompt = "A golden sunrise illuminates alpine mountain peaks. A turquoise river flows through the valley. Warm mist drifts over cedar trees.",
            mode = ProjectMode.TEXT_TO_VIDEO,
            targetMinutes = 1,
            sceneDurationSec = 12,
            resolution = ResolutionPreset.SD_480,
            aspectRatio = AspectRatioPreset.LANDSCAPE_16_9,
            visualStyle = "Cinematic Realism",
            voiceLanguage = VoiceLanguage.ENGLISH,
            musicMood = "Ambient Cinema",
            referenceImageUri = null,
            preferredCamera = CameraMotionPreset.DOLLY_MOVEMENT,
            fps = FpsPreset.FPS_24,
            colorGrade = ColorGradePreset.GOLDEN_HOUR,
            ambientSound = AmbientSoundPreset.MOUNTAIN_WIND
        )

        val initialScenes = app.repository.observeScenes(pid).first()
        assertEquals("1m @ 12s/scene storyboard must contain 5 scenes", 5, initialScenes.size)

        val pipelineResult = app.repository.runUnifiedPipeline(
            projectId = pid,
            shouldPause = { false },
            shouldCancel = { false }
        )
        assertTrue(
            "FL-Tiny unified pipeline must succeed without error: ${pipelineResult.exceptionOrNull()?.message}",
            pipelineResult.isSuccess
        )

        val validation = pipelineResult.getOrThrow()
        assertTrue("Final MP4 must exist", validation.exists)
        assertTrue("Final MP4 must have valid ISO-BMFF container", validation.hasValidMp4Container)
        assertTrue("Final MP4 must report video track", validation.hasVideoTrack)
        assertTrue("Final MP4 duration must reflect all 5 scenes (~60s)", validation.durationMs >= 50_000L)

        // Verify every single one of the 5 scenes completed and wrote a real MP4 clip
        val scenesAfter = app.repository.observeScenes(pid).first().sortedBy { it.sceneIndex }
        assertEquals(5, scenesAfter.size)
        val renderEngine = FlRenderEngine(app)
        scenesAfter.forEachIndexed { idx, scene ->
            assertEquals("Scene ${idx + 1} must be COMPLETED", SceneStatus.COMPLETED.id, scene.status)
            assertNull("Scene ${idx + 1} must have no error", scene.lastError)
            assertNotNull("Scene ${idx + 1} clipPath must be saved", scene.clipPath)
            val clipFile = File(scene.clipPath!!)
            assertTrue("Scene ${idx + 1} MP4 file must exist", clipFile.exists() && clipFile.length() > 100L)
            val clipValidation = renderEngine.validateMp4(clipFile)
            assertTrue("Scene ${idx + 1} MP4 must be valid ISO-BMFF", clipValidation.hasValidMp4Container)
        }

        // Verify Room project record, honest FL-Tiny provenance (no neural AI false claims), and Library presence
        val savedProject = app.repository.observeProject(pid).first()!!
        assertEquals(ProjectStatus.COMPLETED.id, savedProject.status)
        assertEquals(5, savedProject.completedScenes)
        assertNull(savedProject.errorMessage)
        assertNotNull(savedProject.finalMp4Path)
        assertTrue(File(savedProject.finalMp4Path!!).exists())
        assertTrue(File(savedProject.srtPath ?: "").exists())
        assertTrue(File(savedProject.voiceAudioPath ?: "").exists())
        assertTrue(
            "FL-Tiny provenance must honestly report FL-Tiny Structural Synth (never neural AI)",
            savedProject.nativeResolution.contains("FL-Tiny", ignoreCase = true)
        )
        val qc = FlCinemaEngine.fromJson(savedProject.qcReportJson)
        assertNotNull(qc)
        assertTrue("FL-Tiny preview must be marked isUpscaledOutput=true", qc!!.isUpscaledOutput)

        val libraryProjects = app.repository.allProjects.first()
        assertTrue("Finished film must appear in Library allProjects", libraryProjects.any { it.id == pid && it.finalMp4Path != null })

        // Verify Library UI surfaces the saved final MP4 card
        composeRule.waitForIdle()
        composeRule.onNodeWithTag("nav_library").performClick()
        composeRule.waitForIdle()
        composeRule.waitUntil(timeoutMillis = 5000L) {
            composeRule.onAllNodesWithTag("project_card_$pid").fetchSemanticsNodes().isNotEmpty()
        }
        composeRule.onNodeWithTag("project_card_$pid").performScrollTo().assertIsDisplayed()
        composeRule.onNodeWithTag("project_card_$pid").assertTextContains("MP4 Saved:", substring = true)
        composeRule.onNodeWithTag("project_mp4_status_$pid", useUnmergedTree = true).performScrollTo().assertIsDisplayed()
    }

    @Test
    fun `hardware-gated FL-DiT failure persists explicit error logs and visible diagnostics in Timeline`(): Unit = runBlocking {
        val app = ApplicationProvider.getApplicationContext<FaceLookVisionApp>()
        app.repository.updateWorkerSettings("", "")

        val pid1080 = app.repository.createProjectWithStoryboard(
            title = "Gated 1080p Film",
            prompt = "A cinematic drone glide over misty fjords.",
            mode = ProjectMode.TEXT_TO_VIDEO,
            targetMinutes = 1,
            sceneDurationSec = 12,
            resolution = ResolutionPreset.FHD_1080,
            aspectRatio = AspectRatioPreset.LANDSCAPE_16_9,
            visualStyle = "Cinematic Realism",
            voiceLanguage = VoiceLanguage.ENGLISH,
            musicMood = "Ambient Cinema",
            referenceImageUri = null,
            preferredCamera = CameraMotionPreset.AERIAL_SHOT
        )

        val result = app.repository.runUnifiedPipeline(
            projectId = pid1080,
            shouldPause = { false },
            shouldCancel = { false }
        )
        assertTrue(result.isFailure)

        val failedProj = app.repository.observeProject(pid1080).first()!!
        assertEquals(ProjectStatus.FAILED.id, failedProj.status)
        assertNotNull(failedProj.errorMessage)
        assertFalse("Must never show opaque fallback error", failedProj.errorMessage == "Scene synthesis failed.")
        assertTrue(failedProj.errorMessage!!.contains("FL-DiT 1.0"))

        val jobs = app.repository.recentJobs.first().filter { it.projectId == pid1080 }
        assertTrue("Failed job log must be recorded in Room", jobs.any { it.status == "failed" && it.logMessage.contains("FL-DiT 1.0") })

        // Open failed project in Library -> Timeline and assert visible error diagnostics card
        composeRule.waitForIdle()
        composeRule.onNodeWithTag("nav_library").performClick()
        composeRule.waitForIdle()
        composeRule.waitUntil(timeoutMillis = 5000L) {
            composeRule.onAllNodesWithTag("project_card_$pid1080").fetchSemanticsNodes().isNotEmpty()
        }
        composeRule.onNodeWithTag("project_card_$pid1080").performClick()
        composeRule.waitForIdle()
        composeRule.onNodeWithTag("error_diagnostics_card").assertIsDisplayed()
        composeRule.onNodeWithTag("error_diagnostics_card").assertTextContains("FL-DiT 1.0", substring = true)
    }
}
