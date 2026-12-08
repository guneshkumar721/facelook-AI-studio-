package com.example

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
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
import com.example.engine.FlCharacterStageRenderer
import com.example.engine.FlCinemaEngine
import com.example.engine.FlDirectorEngine
import com.example.engine.FlVoiceAndSubtitleEngine
import com.example.engine.I2vMotionValidator
import com.example.engine.StructuralMp4Codec
import com.example.engine.VideoMediaInspector
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import org.robolectric.annotation.GraphicsMode
import java.io.File
import kotlin.math.abs

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [36])
@GraphicsMode(GraphicsMode.Mode.NATIVE)
class DirectorCinemaFilmTest {

    @Test
    fun `TUM MERI DUNIYA HO full pipeline directs cast, dialogue, character acting, embedded audio, and exact 60s duration`(): Unit = runBlocking {
        val app = ApplicationProvider.getApplicationContext<FaceLookVisionApp>()
        app.repository.updateWorkerSettings("", "")

        val title = "TUM MERI DUNIYA HO"
        val prompt = "Aarav meets Zoya on a rainy lantern-lit rooftop terrace at twilight. " +
            "Tum meri duniya ho, Aarav whispers with warmth as rain falls over the city lights. " +
            "Their loyal friend Kabir brings an urgent warning, testing their love and courage before the golden dawn."

        val projectId = app.repository.createProjectWithStoryboard(
            title = title,
            prompt = prompt,
            mode = ProjectMode.STORY_TO_VIDEO,
            targetMinutes = 1,
            sceneDurationSec = 12,
            resolution = ResolutionPreset.SD_480,
            aspectRatio = AspectRatioPreset.LANDSCAPE_16_9,
            visualStyle = "Cinematic Realism",
            voiceLanguage = VoiceLanguage.HINDI,
            musicMood = "Orchestral Romance",
            referenceImageUri = null,
            preferredCamera = CameraMotionPreset.DOLLY_MOVEMENT,
            fps = FpsPreset.FPS_24,
            colorGrade = ColorGradePreset.GOLDEN_HOUR,
            ambientSound = AmbientSoundPreset.CITY_RAIN
        )

        val projectDir = app.visionCore.getProjectDir(projectId)
        val screenplay = FlDirectorEngine.loadScreenplay(projectDir)
        assertNotNull("director_script.json must be saved", screenplay)
        assertEquals(3, screenplay!!.cast.size)
        val hero = screenplay.cast.first { it.role == FlDirectorEngine.CastRole.HERO }
        val heroine = screenplay.cast.first { it.role == FlDirectorEngine.CastRole.HEROINE }
        val supporting = screenplay.cast.first { it.role == FlDirectorEngine.CastRole.SUPPORTING }
        assertTrue(hero.name.contains("Aarav", ignoreCase = true))
        assertTrue(heroine.name.contains("Zoya", ignoreCase = true))
        assertTrue(supporting.name.contains("Kabir", ignoreCase = true))
        assertTrue("Hero and Heroine voices must be distinct", abs(hero.formantBaseHz - heroine.formantBaseHz) >= 50f)

        val framings = screenplay.scenes.map { it.shotFraming }.toSet()
        assertTrue("Director must use varied cinematic camera framings (>= 3)", framings.size >= 3)
        assertTrue("Director must author dialogue turns across the film", screenplay.scenes.sumOf { it.dialogues.size } >= 8)

        val result = app.repository.runUnifiedPipeline(
            projectId = projectId,
            shouldPause = { false },
            shouldCancel = { false }
        )
        assertTrue("Pipeline must succeed: ${result.exceptionOrNull()?.message}", result.isSuccess)
        val validation = result.getOrThrow()

        // Exact duration check: 5 scenes * 12s = 60,000 ms (no compressed 10s bug)
        assertEquals(60_000L, validation.durationMs)
        assertTrue("Final MP4 must exist", validation.exists)
        assertTrue("Final MP4 must report video track", validation.hasVideoTrack)

        val finalMp4 = File(validation.filePath)
        val containerInfo = StructuralMp4Codec.inspectMp4Metadata(finalMp4)
        assertNotNull(containerInfo)
        assertTrue("MP4 container must include an embedded audio track", containerInfo!!.hasAudioTrack)
        assertEquals(60_000L, containerInfo.durationMs)
        assertTrue("Audio track duration must match 60s video", containerInfo.audioDurationMs >= 58_000L)
        assertTrue(
            "Expected 848x480 (MediaCodec) or 160x96 (structural headless fallback), got ${containerInfo.width}x${containerInfo.height}",
            (containerInfo.width == 848 && containerInfo.height == 480) ||
                (containerInfo.width == 160 && containerInfo.height == 96)
        )

        val savedProject = app.repository.observeProject(projectId).first()!!
        assertEquals(ProjectStatus.COMPLETED.id, savedProject.status)
        assertEquals(5, savedProject.completedScenes)
        assertTrue("Honest non-neural label must keep FL-Tiny", savedProject.nativeResolution.contains("FL-Tiny"))

        // Verify Player inspector reports 60s and audioPresent=true without using wrong fallback
        val mediaMeta = app.repository.inspectProjectVideo(savedProject)
        assertTrue(mediaMeta.isPlayable)
        assertTrue("Player inspector must detect embedded audio", mediaMeta.hasAudioTrack)
        assertEquals(60_000L, mediaMeta.durationMs)

        // Verify audio WAV wasn't capped at 30s
        val wavFile = File(savedProject.voiceAudioPath!!)
        assertTrue("Full 60s 16kHz PCM16 WAV must be > 1.8 MB", wavFile.exists() && wavFile.length() > 1_850_000L)

        // Verify QC report passed with embedded audio & visual structure validation
        val qc = FlCinemaEngine.fromJson(savedProject.qcReportJson)
        assertNotNull(qc)
        assertTrue("QC report must pass: ${qc!!.findings.joinToString(" | ")}", qc.passed)
        assertTrue(qc.audioPresent)
        assertTrue(qc.durationSec >= 58f)
        assertTrue(qc.findings.any { it.contains("AI Director Cast", ignoreCase = true) })

        // Optionally export a concise rendered 4s dual-track MP4 sample for external ffprobe/ffmpeg inspection
        if (System.getenv("FACELOOK_EXPORT_AUDIT_SAMPLE") == "true") {
            val outDir = File("/tmp/facelook_audit_inspect").apply { mkdirs() }
            val sampleVideoOnly = File(outDir, "sample_video_only.mp4")
            val sampleWav = File(outDir, "sample_dialogue.wav")
            val sampleMp4 = File(outDir, "tum_meri_duniya_sample.mp4")

            val voiceEngine = FlVoiceAndSubtitleEngine(app)
            val shortDirScenes = listOf(screenplay.scenes[1].copy(durationSec = 4))
            val shortSceneEntities = app.repository.observeScenes(projectId).first().take(1).map {
                it.copy(durationSec = 4)
            }
            val shortPlay = screenplay.copy(scenes = shortDirScenes)
            val mixRes = voiceEngine.synthesizeScreenplayFilmAudio(
                screenplay = shortPlay,
                scenes = shortSceneEntities,
                language = VoiceLanguage.HINDI,
                outWavFile = sampleWav,
                ambientKind = AmbientSoundPreset.CITY_RAIN.id,
                musicMood = "Orchestral Romance"
            )

            StructuralMp4Codec.writeMp4FromFrameDrawer(
                outFile = sampleVideoOnly,
                width = 480,
                height = 272,
                durationSec = 4,
                frameCount = 48
            ) { frameIdx, totalFrames, canvas ->
                val p = frameIdx.toFloat() / (totalFrames - 1).coerceAtLeast(1).toFloat()
                FlCharacterStageRenderer.renderSceneFrame(
                    canvas = canvas,
                    w = 480f,
                    h = 272f,
                    progress = p,
                    sceneIndex = 1,
                    cast = screenplay.cast,
                    direction = shortDirScenes.first(),
                    motionPreset = CameraMotionPreset.DOLLY_MOVEMENT,
                    colorGrade = ColorGradePreset.GOLDEN_HOUR,
                    colorFilter = null,
                    speechEnvelope = mixRes.lipSyncEnvelope24Hz,
                    sceneStartOffsetSec = 0f
                )
            }
            assertTrue(StructuralMp4Codec.addPcmAudioTrackToMp4(sampleVideoOnly, sampleWav, sampleMp4))
            sampleVideoOnly.delete()
        }
    }

    @Test
    fun `character stage renderer produces distinct close-ups, lip-sync mouth movement, and rejects abstract blue circles`() {
        val screenplay = FlDirectorEngine.directFilm(
            title = "TUM MERI DUNIYA HO",
            prompt = "Aarav and Zoya confess their love on a rainy terrace while Kabir watches.",
            sceneCount = 5,
            sceneDurations = List(5) { 12 },
            visualStyle = "Cinematic Realism",
            voiceLanguage = VoiceLanguage.HINDI,
            preferredCamera = CameraMotionPreset.DOLLY_MOVEMENT
        )

        val closeHeroDir = screenplay.scenes[1].copy(
            shotFraming = FlDirectorEngine.ShotFraming.CLOSE_UP_HERO,
            dialogues = listOf(
                FlDirectorEngine.DialogueTurn(
                    speakerId = "cast_hero",
                    speakerName = "Aarav",
                    text = "Tum meri duniya ho Zoya",
                    startSec = 1.0f,
                    endSec = 6.0f,
                    emotion = FlDirectorEngine.ActorEmotion.LOVING
                )
            )
        )

        val silentBmp = Bitmap.createBitmap(480, 272, Bitmap.Config.ARGB_8888)
        val speakBmp = Bitmap.createBitmap(480, 272, Bitmap.Config.ARGB_8888)
        val heroineCloseupBmp = Bitmap.createBitmap(480, 272, Bitmap.Config.ARGB_8888)
        try {
            val highEnvelope = FloatArray(24 * 12) { 0.92f }
            val zeroEnvelope = FloatArray(24 * 12) { 0f }

            FlCharacterStageRenderer.renderSceneFrame(
                canvas = Canvas(silentBmp),
                w = 480f,
                h = 272f,
                progress = 3.0f / 12.0f,
                sceneIndex = 1,
                cast = screenplay.cast,
                direction = closeHeroDir,
                motionPreset = CameraMotionPreset.DOLLY_MOVEMENT,
                colorGrade = ColorGradePreset.GOLDEN_HOUR,
                colorFilter = null,
                speechEnvelope = zeroEnvelope,
                sceneStartOffsetSec = 0f
            )

            FlCharacterStageRenderer.renderSceneFrame(
                canvas = Canvas(speakBmp),
                w = 480f,
                h = 272f,
                progress = 3.0f / 12.0f,
                sceneIndex = 1,
                cast = screenplay.cast,
                direction = closeHeroDir,
                motionPreset = CameraMotionPreset.DOLLY_MOVEMENT,
                colorGrade = ColorGradePreset.GOLDEN_HOUR,
                colorFilter = null,
                speechEnvelope = highEnvelope,
                sceneStartOffsetSec = 0f
            )

            FlCharacterStageRenderer.renderSceneFrame(
                canvas = Canvas(heroineCloseupBmp),
                w = 480f,
                h = 272f,
                progress = 3.0f / 12.0f,
                sceneIndex = 2,
                cast = screenplay.cast,
                direction = closeHeroDir.copy(shotFraming = FlDirectorEngine.ShotFraming.CLOSE_UP_HEROINE),
                motionPreset = CameraMotionPreset.DOLLY_MOVEMENT,
                colorGrade = ColorGradePreset.GOLDEN_HOUR,
                colorFilter = null,
                speechEnvelope = highEnvelope,
                sceneStartOffsetSec = 0f
            )

            val pSilent = IntArray(480 * 272).also { silentBmp.getPixels(it, 0, 480, 0, 0, 480, 272) }
            val pSpeak = IntArray(480 * 272).also { speakBmp.getPixels(it, 0, 480, 0, 0, 480, 272) }
            val pHeroine = IntArray(480 * 272).also { heroineCloseupBmp.getPixels(it, 0, 480, 0, 0, 480, 272) }

            var mouthDeltaPixels = 0
            for (i in pSilent.indices) {
                if (pSilent[i] != pSpeak[i]) mouthDeltaPixels++
            }
            assertTrue("Lip-sync mouth articulation must alter pixels between closed & speaking frames", mouthDeltaPixels > 20)

            var shotDiffPixels = 0
            for (i in pSpeak.indices) {
                if (pSpeak[i] != pHeroine[i]) shotDiffPixels++
            }
            assertTrue("Hero vs Heroine close-ups must frame clearly different visual regions", shotDiffPixels > 20_000)

            // Character stage passes strict visual structure audit
            val stageAudit = I2vMotionValidator.inspectStoryVisualContent(listOf(speakBmp, heroineCloseupBmp))
            assertTrue("Character cinema stage must pass story visual QC: ${stageAudit.finding}", stageAudit.passed)

            // Old abstract blue-circle placeholder must FAIL strict visual structure audit
            val badCircleBmp = Bitmap.createBitmap(480, 272, Bitmap.Config.ARGB_8888)
            try {
                val c = Canvas(badCircleBmp)
                c.drawColor(Color.rgb(12, 16, 28))
                val p = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.argb(120, 40, 140, 230) }
                repeat(4) { k -> c.drawCircle(90f + k * 90f, 136f, 28f, p) }
                val badAudit = I2vMotionValidator.inspectStoryVisualContent(listOf(badCircleBmp))
                assertFalse("Abstract blue circle placeholder must be rejected by QC: ${badAudit.finding}", badAudit.passed)
            } finally {
                badCircleBmp.recycle()
            }
        } finally {
            silentBmp.recycle()
            speakBmp.recycle()
            heroineCloseupBmp.recycle()
        }
    }
}
