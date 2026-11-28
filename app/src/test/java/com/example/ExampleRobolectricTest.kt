package com.example

import android.content.Context
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.hasTestTag
import androidx.compose.ui.test.junit4.createAndroidComposeRule
import androidx.compose.ui.test.onAllNodesWithTag
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollToNode
import androidx.compose.ui.test.performTextInput
import androidx.test.core.app.ApplicationProvider
import com.example.data.model.AspectRatioPreset
import com.example.data.model.ProjectMode
import com.example.data.model.ProjectStatus
import com.example.data.model.ResolutionPreset
import com.example.data.model.VoiceLanguage
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [36])
class ExampleRobolectricTest {

    @get:Rule
    val composeRule = createAndroidComposeRule<MainActivity>()

    @Test
    fun `app name matches FaceLook Vision`() {
        val context = ApplicationProvider.getApplicationContext<Context>()
        assertEquals("FaceLook Vision", context.getString(R.string.app_name))
    }

    @Test
    fun `repository creates and persists 5 minute project storyboard in Room`() = runBlocking {
        val app = ApplicationProvider.getApplicationContext<FaceLookVisionApp>()
        val pid = app.repository.createProjectWithStoryboard(
            title = "Lahore Twilight",
            prompt = "Lanterns illuminate old city rooftops. Distant clouds drift across twilight.",
            mode = ProjectMode.STORY_TO_VIDEO,
            targetMinutes = 5,
            sceneDurationSec = 12,
            resolution = ResolutionPreset.SD_360,
            aspectRatio = AspectRatioPreset.LANDSCAPE_16_9,
            visualStyle = "Cinematic Realism",
            voiceLanguage = VoiceLanguage.URDU,
            musicMood = "Ambient Cinema",
            referenceImageUri = null,
            preferredCamera = null
        )
        val project = app.repository.observeProject(pid).first()
        val scenes = app.repository.observeScenes(pid).first()
        assertEquals(ProjectStatus.STORYBOARDED.id, project?.status)
        assertEquals(25, scenes.size)
    }

    @Test
    fun `cuj navigate to create studio and generate storyboard`() {
        composeRule.waitForIdle()
        composeRule.onNodeWithText("Independent AI Video Studio").assertIsDisplayed()
        composeRule.onNodeWithTag("dash_text2video_btn").performClick()
        composeRule.waitForIdle()

        composeRule.onNodeWithTag("project_title_input").performTextInput("Cyber Rain")
        composeRule.onNodeWithTag("project_prompt_input").performTextInput("Neon reflections shimmer across wet cobblestone streets.")
        composeRule.onNodeWithTag("create_studio_list").performScrollToNode(hasTestTag("generate_storyboard_btn"))
        composeRule.onNodeWithTag("generate_storyboard_btn").performClick()

        composeRule.waitUntil(timeoutMillis = 5000L) {
            composeRule.onAllNodesWithTag("synthesize_scenes_btn").fetchSemanticsNodes().isNotEmpty()
        }
        composeRule.onNodeWithTag("synthesize_scenes_btn").assertIsDisplayed()
    }
}
