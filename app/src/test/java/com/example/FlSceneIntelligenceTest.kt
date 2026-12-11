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

    @Test
    fun `decompose feature length films over 30 minutes up to 180 minutes`() {
        val scenes120 = intel.decomposeStoryboard(
            projectId = "fl_test120",
            prompt = "A grand Bollywood family saga spanning generations across Mumbai and Ladakh.",
            targetMinutes = 120,
            sceneDurationSec = 12,
            visualStyle = "Photorealistic Bollywood Live-Action",
            preferredCamera = CameraMotionPreset.DOLLY_MOVEMENT
        )
        assertEquals(600, scenes120.size)
        assertEquals(7200, scenes120.sumOf { it.durationSec })
        assertEquals(0, scenes120.first().sceneIndex)
        assertEquals(599, scenes120.last().sceneIndex)

        val scenes180 = intel.decomposeStoryboard(
            projectId = "fl_test180",
            prompt = "An epic 3 hour Bollywood musical drama from sunrise to midnight.",
            targetMinutes = 180,
            sceneDurationSec = 30,
            visualStyle = "Photorealistic Bollywood Live-Action",
            preferredCamera = null
        )
        assertEquals(360, scenes180.size)
        assertEquals(10800, scenes180.sumOf { it.durationSec })
        assertEquals(1, scenes180.map { it.continuityAnchor }.toSet().size)
    }

    @Test
    fun `resolveRequestedTargetMinutes parses hours and over 30 minute Hinglish prompts`() {
        assertEquals(
            120,
            intel.resolveRequestedTargetMinutes(
                prompt = "Create a 2 hours Bollywood action drama film",
                selectedMinutes = 1
            )
        )
        assertEquals(
            90,
            intel.resolveRequestedTargetMinutes(
                prompt = "Ek 90 minut ki real Bollywood film banao",
                selectedMinutes = 1
            )
        )
        assertEquals(
            90,
            intel.resolveRequestedTargetMinutes(
                prompt = "Ek 1 hr 30 min ki Bollywood cinema movie",
                selectedMinutes = 1
            )
        )
        assertEquals(
            45,
            intel.resolveRequestedTargetMinutes(
                prompt = "Short romantic scene",
                selectedMinutes = 45
            )
        )
    }
}
