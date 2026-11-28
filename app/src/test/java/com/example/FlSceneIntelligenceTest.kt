package com.example

import com.example.data.model.CameraMotionPreset
import com.example.data.model.ResolutionPreset
import com.example.data.model.AspectRatioPreset
import com.example.engine.FlSceneIntelligence
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class FlSceneIntelligenceTest {

    private val intel = FlSceneIntelligence()

    @Test
    fun `decompose 30 minute film produces 150 ordered scenes with shared continuity anchor`() {
        val scenes = intel.decomposeStoryboard(
            projectId = "fl_test30",
            prompt = "A courier rides across desert dunes at golden hour. Stars rise over ancient stone arches.",
            targetMinutes = 30,
            sceneDurationSec = 12,
            visualStyle = "Cinematic Realism",
            preferredCamera = null
        )
        assertEquals(150, scenes.size)
        assertEquals(1800, scenes.sumOf { it.durationSec })
        assertEquals(0, scenes.first().sceneIndex)
        assertEquals(149, scenes.last().sceneIndex)
        val uniqueAnchors = scenes.map { it.continuityAnchor }.toSet()
        assertEquals(1, uniqueAnchors.size)
    }

    @Test(expected = IllegalArgumentException::class)
    fun `empty prompt throws validation error`() {
        intel.decomposeStoryboard(
            projectId = "fl_empty",
            prompt = "   ",
            targetMinutes = 1,
            sceneDurationSec = 12,
            visualStyle = "Cyber Noir"
        )
    }

    @Test
    fun `aspect ratio dimensions stay macroblock 16 aligned`() {
        val (w16, h16) = AspectRatioPreset.LANDSCAPE_16_9.dimensionsFor(ResolutionPreset.SD_360.shortSidePx)
        assertEquals(0, w16 % 16)
        assertEquals(0, h16 % 16)
        assertTrue(w16 > h16)

        val (w9, h9) = AspectRatioPreset.PORTRAIT_9_16.dimensionsFor(ResolutionPreset.SD_480.shortSidePx)
        assertEquals(0, w9 % 16)
        assertEquals(0, h9 % 16)
        assertTrue(h9 > w9)
    }

    @Test
    fun `camera motion preset lookup falls back safely`() {
        assertEquals(CameraMotionPreset.ORBIT_SUBTLE, CameraMotionPreset.fromId("orbit_subtle"))
        assertEquals(CameraMotionPreset.DOLLY_IN, CameraMotionPreset.fromId("unknown_id"))
    }
}
