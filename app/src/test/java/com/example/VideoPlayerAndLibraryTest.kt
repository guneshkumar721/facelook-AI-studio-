package com.example

import android.net.Uri
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.assertTextContains
import androidx.compose.ui.test.junit4.createAndroidComposeRule
import androidx.compose.ui.test.onAllNodesWithTag
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollTo
import androidx.compose.ui.test.performTextReplacement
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
import com.example.engine.StructuralMp4Codec
import com.example.engine.VideoMediaInspector
import com.example.ui.player.VideoFileActions
import com.example.ui.player.VideoPlayerController
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertArrayEquals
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
class VideoPlayerAndLibraryTest {

    @get:Rule
    val composeRule = createAndroidComposeRule<MainActivity>()

    @Test
    fun `video inspector validates 480p 720p 1080p MP4s and rejects missing or corrupted files`() {
        val context = ApplicationProvider.getApplicationContext<FaceLookVisionApp>()
        val tmpDir = createTempDirectory("fl_player_inspect").toFile()
        try {
            val presets = listOf(
                Triple("clip_480p.mp4", 848, 480),
                Triple("clip_720p.mp4", 1280, 720),
                Triple("clip_1080p.mp4", 1920, 1080)
            )
            presets.forEach { (name, w, h) ->
                val out = File(tmpDir, name)
                StructuralMp4Codec.writeMp4FromFrameDrawer(
                    outFile = out,
                    width = w,
                    height = h,
                    durationSec = 4,
                    frameCount = 4
                ) { frameIdx, _, canvas ->
                    canvas.drawRGB(30 + frameIdx * 40, 120, 200)
                }
                val meta = VideoMediaInspector.inspectVideoSource(context, out.absolutePath)
                assertTrue("$name should be valid playable MP4", meta.isPlayable)
                val expectedW = (w / 16) * 16
                val expectedH = (h / 16) * 16
                assertEquals(expectedW, meta.width)
                assertEquals(expectedH, meta.height)
                assertEquals(4_000L, meta.durationMs)
                assertEquals("${expectedW}x$expectedH", meta.resolutionLabel)
                assertNull(meta.errorMessage)
            }

            // Missing file
            val missingMeta = VideoMediaInspector.inspectVideoSource(
                context,
                File(tmpDir, "nonexistent.mp4").absolutePath
            )
            assertFalse(missingMeta.isPlayable)
            assertFalse(missingMeta.exists)
            assertTrue(missingMeta.errorMessage!!.contains("not found", ignoreCase = true))

            // 0-byte empty file
            val emptyFile = File(tmpDir, "empty.mp4").apply { writeBytes(ByteArray(0)) }
            val emptyMeta = VideoMediaInspector.inspectVideoSource(context, emptyFile.absolutePath)
            assertFalse(emptyMeta.isPlayable)
            assertTrue(emptyMeta.errorMessage!!.contains("empty", ignoreCase = true))

            // Corrupted non-MP4 file
            val corruptFile = File(tmpDir, "corrupt.mp4").apply {
                writeText("NOT_A_REAL_MP4_CONTAINER_HEADER_1234567890_ABCDEF")
            }
            val corruptMeta = VideoMediaInspector.inspectVideoSource(context, corruptFile.absolutePath)
            assertFalse(corruptMeta.isPlayable)
            assertTrue(corruptMeta.errorMessage!!.contains("corrupted", ignoreCase = true))
        } finally {
            tmpDir.deleteRecursively()
        }
    }

    @Test
    fun `video player controller supports play pause seek 10s volume mute speed and fullscreen states`() {
        val controller = VideoPlayerController()
        controller.onMediaValidated(
            VideoMediaInspector.VideoFileMetadata(
                source = "/tmp/sample.mp4",
                isContentUri = false,
                exists = true,
                isReadable = true,
                sizeBytes = 128_000L,
                hasValidContainer = true,
                hasVideoTrack = true,
                hasAudioTrack = false,
                width = 848,
                height = 480,
                durationMs = 60_000L,
                codec = "avc1",
                errorMessage = null
            )
        )
        assertTrue(controller.state.isReady)
        assertNull(controller.state.errorMessage)

        assertTrue(controller.togglePlayPause())
        assertTrue(controller.state.isPlaying)
        assertFalse(controller.togglePlayPause())
        assertFalse(controller.state.isPlaying)

        // Forward 10s and Backward 10s + clamp boundaries
        assertEquals(10_000L, controller.forward10s())
        assertEquals(20_000L, controller.forward10s())
        assertEquals(10_000L, controller.rewind10s())
        assertEquals(0L, controller.rewind10s())
        assertEquals(0L, controller.rewind10s())
        assertEquals(55_000L, controller.seekTo(55_000L))
        assertEquals(60_000L, controller.forward10s())

        // Volume & Mute toggle
        assertEquals(0.45f, controller.setVolume(0.45f), 0.01f)
        assertFalse(controller.state.isMuted)
        assertEquals(0f, controller.toggleMute(), 0.001f)
        assertTrue(controller.state.isMuted)
        assertEquals(0.45f, controller.toggleMute(), 0.01f)
        assertFalse(controller.state.isMuted)

        // Speed 0.5x, 1x, 1.5x, 2x
        listOf(0.5f, 1.0f, 1.5f, 2.0f).forEach { sp ->
            assertEquals(sp, controller.setPlaybackSpeed(sp), 0.01f)
            assertEquals(sp, controller.state.playbackSpeed, 0.01f)
        }

        // Fullscreen toggle
        assertTrue(controller.toggleFullscreen())
        assertTrue(controller.state.isFullscreen)
        assertFalse(controller.toggleFullscreen())
        assertFalse(controller.state.isFullscreen)

        // Decoder failure halts playback & prevents play toggle
        controller.onPlayerError("Codec unsupported")
        assertFalse(controller.state.isReady)
        assertFalse(controller.state.isPlaying)
        assertFalse(controller.togglePlayPause())
        assertEquals("Codec unsupported", controller.state.errorMessage)
    }

    @Test
    fun `tapping completed Library project opens Video Player without deleting files and supports Rename Export Delete and Back`(): Unit = runBlocking {
        val app = ApplicationProvider.getApplicationContext<FaceLookVisionApp>()
        app.repository.updateWorkerSettings("", "")

        val pid = app.repository.createProjectWithStoryboard(
            title = "Hunza Valley Dawn",
            prompt = "Crisp mountain air over emerald valley terraces at dawn.",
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
            colorGrade = ColorGradePreset.TEAL_ORANGE,
            ambientSound = AmbientSoundPreset.MOUNTAIN_WIND
        )

        val genResult = app.repository.runUnifiedPipeline(
            projectId = pid,
            shouldPause = { false },
            shouldCancel = { false }
        )
        assertTrue(genResult.isSuccess)

        val projBefore = app.repository.observeProject(pid).first()!!
        val originalMp4 = File(projBefore.finalMp4Path!!)
        assertTrue(originalMp4.exists())
        val originalBytes = originalMp4.readBytes()
        val sceneFilesBefore = app.repository.observeScenes(pid).first().map { File(it.clipPath!!) }
        assertTrue(sceneFilesBefore.size == 5 && sceneFilesBefore.all { it.exists() && it.length() > 32L })

        // Export MP4 to a separate destination URI and verify byte-exact copy + original intact
        val exportTmpDir = createTempDirectory("fl_export_test").toFile()
        try {
            val exportedFile = File(exportTmpDir, VideoFileActions.sanitizeExportFileName(projBefore.title))
            val exportRes = app.repository.exportMp4ToUri(pid, Uri.fromFile(exportedFile))
            assertTrue("Export must succeed: ${exportRes.exceptionOrNull()?.message}", exportRes.isSuccess)
            assertArrayEquals("Exported bytes must exactly match source MP4", originalBytes, exportedFile.readBytes())
        } finally {
            exportTmpDir.deleteRecursively()
        }

        // Navigate to Library & verify thumbnail + metadata
        composeRule.waitForIdle()
        composeRule.onNodeWithTag("nav_library").performClick()
        composeRule.waitForIdle()
        composeRule.waitUntil(timeoutMillis = 5000L) {
            composeRule.onAllNodesWithTag("project_card_$pid").fetchSemanticsNodes().isNotEmpty()
        }
        composeRule.onNodeWithTag("project_thumb_$pid", useUnmergedTree = true).performScrollTo().assertIsDisplayed()
        composeRule.onNodeWithTag("project_card_$pid").performScrollTo().performClick()
        composeRule.waitForIdle()

        // Must open VideoPlayerScreen (NOT navigate backward!)
        composeRule.waitUntil(timeoutMillis = 5000L) {
            composeRule.onAllNodesWithTag("video_player_screen").fetchSemanticsNodes().isNotEmpty()
        }
        composeRule.onNodeWithTag("video_player_screen").assertIsDisplayed()
        composeRule.onNodeWithTag("player_project_title").assertTextContains("Hunza Valley Dawn")
        composeRule.onNodeWithTag("player_play_pause_btn").assertIsDisplayed()
        composeRule.onNodeWithTag("player_rewind_10s_btn").assertIsDisplayed()
        composeRule.onNodeWithTag("player_forward_10s_btn").assertIsDisplayed()
        composeRule.onNodeWithTag("player_seek_slider").assertIsDisplayed()
        composeRule.onNodeWithTag("player_time_text").assertIsDisplayed()
        composeRule.onNodeWithTag("player_volume_slider").assertIsDisplayed()
        composeRule.onNodeWithTag("player_fullscreen_btn").assertIsDisplayed()
        composeRule.onNodeWithTag("player_speed_chip_0.5x").performScrollTo().assertIsDisplayed()
        composeRule.onNodeWithTag("player_speed_chip_1x").performScrollTo().assertIsDisplayed()
        composeRule.onNodeWithTag("player_speed_chip_1.5x").performScrollTo().assertIsDisplayed()
        composeRule.onNodeWithTag("player_speed_chip_2x").performScrollTo().assertIsDisplayed()

        // Verify zero files deleted when opening & loading player!
        assertTrue("Source MP4 must still exist after opening player", originalMp4.exists())
        assertEquals(originalBytes.size.toLong(), originalMp4.length())
        assertTrue(sceneFilesBefore.all { it.exists() && it.length() > 32L })

        // Rename inside Video Player and assert Room title updates while MP4 remains intact
        composeRule.onNodeWithTag("player_rename_btn").performScrollTo().performClick()
        composeRule.waitForIdle()
        composeRule.onNodeWithTag("rename_project_input").performTextReplacement("Hunza Golden Dawn Cut")
        composeRule.onNodeWithTag("rename_project_confirm_btn").performClick()
        composeRule.waitForIdle()
        composeRule.waitUntil(timeoutMillis = 5000L) {
            runBlocking { app.repository.observeProject(pid).first()?.title == "Hunza Golden Dawn Cut" }
        }
        assertTrue(originalMp4.exists())

        // Navigate back from Video Player -> must return cleanly to Library!
        composeRule.onNodeWithTag("player_back_btn").performClick()
        composeRule.waitForIdle()
        composeRule.waitUntil(timeoutMillis = 5000L) {
            composeRule.onAllNodesWithTag("library_list").fetchSemanticsNodes().isNotEmpty()
        }
        composeRule.onNodeWithTag("library_list").assertIsDisplayed()
        composeRule.onNodeWithTag("project_card_$pid").assertTextContains("Hunza Golden Dawn Cut", substring = true)

        // Let the rename confirmation Snackbar auto-dismiss before tapping the bottom-aligned Play button
        composeRule.mainClock.advanceTimeBy(5_000L)
        org.robolectric.shadows.ShadowLooper.idleMainLooper(100, java.util.concurrent.TimeUnit.MILLISECONDS)
        composeRule.waitForIdle()

        // Simulate missing MP4 file -> reopening must show clear error card instead of fake playback
        assertTrue(originalMp4.delete())
        composeRule.onNodeWithTag("play_project_$pid").performScrollTo().performClick()
        composeRule.waitForIdle()
        composeRule.waitUntil(timeoutMillis = 5000L) {
            composeRule.onAllNodesWithTag("video_player_screen").fetchSemanticsNodes().isNotEmpty()
        }
        composeRule.waitUntil(timeoutMillis = 5000L) {
            composeRule.onAllNodesWithTag("player_error_card").fetchSemanticsNodes().isNotEmpty()
        }
        composeRule.onNodeWithTag("player_error_card").assertIsDisplayed()
        composeRule.onNodeWithTag("player_error_message").assertTextContains("not found", substring = true)

        // Return to Library and Delete project via confirmation dialog
        composeRule.onNodeWithTag("player_back_btn").performClick()
        composeRule.waitForIdle()
        composeRule.onNodeWithTag("delete_project_$pid").performScrollTo().performClick()
        composeRule.waitForIdle()
        composeRule.onNodeWithTag("delete_project_confirm_btn").performClick()
        composeRule.waitForIdle()
        composeRule.waitUntil(timeoutMillis = 5000L) {
            runBlocking { app.repository.observeProject(pid).first() == null }
        }
        assertNull(app.repository.observeProject(pid).first())
    }
}
