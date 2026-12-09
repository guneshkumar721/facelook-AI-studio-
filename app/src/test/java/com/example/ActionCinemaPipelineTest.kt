package com.example

import android.graphics.Bitmap
import android.graphics.Canvas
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
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import org.robolectric.annotation.GraphicsMode
import java.io.File
import java.io.FileOutputStream
import kotlin.math.abs

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [36])
@GraphicsMode(GraphicsMode.Mode.NATIVE)
class ActionCinemaPipelineTest {

    @Test
    fun `3-minute action film pipeline builds 180s video with villain, motorcycle entry, car chase, fight choreography, and audible audio`(): Unit = runBlocking {
        val app = ApplicationProvider.getApplicationContext<FaceLookVisionApp>()
        app.repository.updateWorkerSettings("", "")

        val title = "action_movie"
        val prompt = "Shadow Highway: 3-minute action film. Hero Liam rides his motorcycle onto the neon expressway to rescue Maya from ruthless villain Vikram. " +
            "After a high-speed car chase across the city bridge, Liam fights Vikram in fierce martial arts combat with punches, high kicks, and a final knockout showdown."

        // Intentionally pass default targetMinutes = 1 to verify prompt "3-minute" auto-detection overrides default 1m
        val projectId = app.repository.createProjectWithStoryboard(
            title = title,
            prompt = prompt,
            mode = ProjectMode.STORY_TO_VIDEO,
            targetMinutes = 1,
            sceneDurationSec = 12,
            resolution = ResolutionPreset.SD_480,
            aspectRatio = AspectRatioPreset.LANDSCAPE_16_9,
            visualStyle = "Action Thriller",
            voiceLanguage = VoiceLanguage.ENGLISH,
            musicMood = "Dark Action Pulse",
            referenceImageUri = null,
            preferredCamera = CameraMotionPreset.TRACKING_SHOT,
            fps = FpsPreset.FPS_24,
            colorGrade = ColorGradePreset.ANAMORPHIC_NOIR,
            ambientSound = AmbientSoundPreset.CITY_RAIN
        )

        val savedInitial = app.repository.observeProject(projectId).first()!!
        assertEquals("Prompt '3-minute' must resolve targetMinutes to 3", 3, savedInitial.targetMinutes)

        val scenes = app.repository.observeScenes(projectId).first()
        assertEquals("3-minute action film must generate 15 scenes @ 12s each", 15, scenes.size)
        assertEquals("Total storyboard duration must be exactly 180 seconds", 180, scenes.sumOf { it.durationSec })

        val projectDir = app.visionCore.getProjectDir(projectId)
        val screenplay = FlDirectorEngine.loadScreenplay(projectDir)
        assertNotNull("director_script.json must be saved", screenplay)
        assertEquals("Action Thriller", screenplay!!.genre)
        assertEquals("Action film must cast Hero, Heroine, Supporting, and Villain", 4, screenplay.cast.size)

        val hero = screenplay.cast.first { it.role == FlDirectorEngine.CastRole.HERO }
        val heroine = screenplay.cast.first { it.role == FlDirectorEngine.CastRole.HEROINE }
        val villain = screenplay.cast.first { it.role == FlDirectorEngine.CastRole.VILLAIN }
        assertTrue(hero.name.contains("Liam", ignoreCase = true))
        assertTrue(heroine.name.contains("Maya", ignoreCase = true))
        assertTrue(villain.name.contains("Vikram", ignoreCase = true))
        assertEquals("Villain deep voice formant", 92f, villain.formantBaseHz, 0.5f)
        assertTrue("Villain accent color must be crimson/red distinct from cyan hero", villain.accentClothColor != hero.accentClothColor)

        val sequences = screenplay.scenes.map { it.sequenceType }.toSet()
        assertTrue("Must stage Motorcycle Entry", sequences.contains(FlDirectorEngine.ActionSequenceType.MOTORCYCLE_ENTRY))
        assertTrue("Must stage Car Chase", sequences.contains(FlDirectorEngine.ActionSequenceType.CAR_CHASE))
        assertTrue("Must stage Melee Combat", sequences.contains(FlDirectorEngine.ActionSequenceType.MELEE_COMBAT))
        assertTrue("Must stage Villain Standoff", sequences.contains(FlDirectorEngine.ActionSequenceType.VILLAIN_STANDOFF))

        val result = app.repository.runUnifiedPipeline(
            projectId = projectId,
            shouldPause = { false },
            shouldCancel = { false }
        )
        assertTrue("180s Action pipeline must succeed: ${result.exceptionOrNull()?.message}", result.isSuccess)
        val validation = result.getOrThrow()

        assertEquals("Exported action_movie MP4 must be exact 180,000 ms", 180_000L, validation.durationMs)
        assertTrue(validation.exists && validation.hasVideoTrack)

        val finalMp4 = File(validation.filePath)
        val containerInfo = StructuralMp4Codec.inspectMp4Metadata(finalMp4)
        assertNotNull(containerInfo)
        assertTrue("MP4 must contain embedded PCM audio track", containerInfo!!.hasAudioTrack)
        assertEquals(180_000L, containerInfo.durationMs)
        assertTrue("Audio track must span full ~180s duration, got ${containerInfo.audioDurationMs} ms", containerInfo.audioDurationMs >= 178_000L)

        val savedProject = app.repository.observeProject(projectId).first()!!
        assertEquals(ProjectStatus.COMPLETED.id, savedProject.status)
        assertEquals(15, savedProject.completedScenes)

        val mediaMeta = app.repository.inspectProjectVideo(savedProject)
        assertTrue(mediaMeta.isPlayable)
        assertTrue(mediaMeta.hasAudioTrack)
        assertEquals(180_000L, mediaMeta.durationMs)

        val wavFile = File(savedProject.voiceAudioPath!!)
        assertTrue(
            "180s 16kHz mono PCM16 WAV must be > 5.7 MB (got ${wavFile.length()} bytes)",
            wavFile.exists() && wavFile.length() > 5_700_000L
        )

        val qc = FlCinemaEngine.fromJson(savedProject.qcReportJson)
        assertNotNull(qc)
        assertTrue("QC must pass: ${qc!!.findings.joinToString(" | ")}", qc.passed)
        assertTrue(qc.audioPresent)
        assertTrue(qc.durationSec >= 178f)

        if (System.getenv("FACELOOK_EXPORT_ACTION_AUDIT") == "true") {
            val auditDir = File("/tmp/facelook_action_audit").apply { mkdirs() }
            finalMp4.copyTo(File(auditDir, "action_movie_180s.mp4"), overwrite = true)

            // Also render a crisp 480x272 16-second 4-act action reel with synthesized audio for visual & audio inspection
            val motoIdx = screenplay.scenes.indexOfFirst { it.sequenceType == FlDirectorEngine.ActionSequenceType.MOTORCYCLE_ENTRY }
            val carIdx = screenplay.scenes.indexOfFirst { it.sequenceType == FlDirectorEngine.ActionSequenceType.CAR_CHASE }
            val meleeIdx = screenplay.scenes.indexOfFirst { it.sequenceType == FlDirectorEngine.ActionSequenceType.MELEE_COMBAT }
            val standoffIdx = screenplay.scenes.indexOfFirst { it.sequenceType == FlDirectorEngine.ActionSequenceType.VILLAIN_STANDOFF }
            val pickIndices = listOf(motoIdx, carIdx, meleeIdx, standoffIdx).filter { it >= 0 }.distinct()

            val reelDirScenes = pickIndices.map { screenplay.scenes[it].copy(durationSec = 4) }
            val reelEntities = pickIndices.map { scenes[it].copy(durationSec = 4) }
            val reelPlay = screenplay.copy(scenes = reelDirScenes)
            val reelWav = File(auditDir, "action_reel.wav")
            val reelVideoOnly = File(auditDir, "action_reel_video_only.mp4")
            val reelMp4 = File(auditDir, "action_reel_480x272.mp4")

            val voiceEngine = FlVoiceAndSubtitleEngine(app)
            val mixRes = voiceEngine.synthesizeScreenplayFilmAudio(
                screenplay = reelPlay,
                scenes = reelEntities,
                language = VoiceLanguage.ENGLISH,
                outWavFile = reelWav,
                ambientKind = AmbientSoundPreset.CITY_RAIN.id,
                musicMood = "Dark Action Pulse"
            )

            val framesPerBeat = 24
            val totalReelFrames = reelDirScenes.size * framesPerBeat
            val totalDurSec = reelDirScenes.size * 4
            StructuralMp4Codec.writeMp4FromFrameDrawer(
                outFile = reelVideoOnly,
                width = 480,
                height = 272,
                durationSec = totalDurSec,
                frameCount = totalReelFrames
            ) { frameIdx, _, canvas ->
                val beatPos = (frameIdx / framesPerBeat).coerceIn(0, reelDirScenes.lastIndex)
                val localIdx = frameIdx % framesPerBeat
                val p = localIdx.toFloat() / (framesPerBeat - 1).coerceAtLeast(1).toFloat()
                FlCharacterStageRenderer.renderSceneFrame(
                    canvas = canvas,
                    w = 480f,
                    h = 272f,
                    progress = p,
                    sceneIndex = pickIndices[beatPos],
                    cast = screenplay.cast,
                    direction = reelDirScenes[beatPos],
                    motionPreset = CameraMotionPreset.TRACKING_SHOT,
                    colorGrade = ColorGradePreset.ANAMORPHIC_NOIR,
                    colorFilter = null,
                    speechEnvelope = mixRes.lipSyncEnvelope24Hz,
                    sceneStartOffsetSec = (beatPos * 4).toFloat()
                )
            }
            assertTrue(StructuralMp4Codec.addPcmAudioTrackToMp4(reelVideoOnly, reelWav, reelMp4))
            reelVideoOnly.delete()
        }
    }

    @Test
    fun `action renderer generates continuous motion across motorcycle, car chase, melee fight choreography, and villain lip sync`() {
        val screenplay = FlDirectorEngine.directFilm(
            title = "action_movie",
            prompt = "3-minute action thriller: Hero Liam rides a motorcycle, chases villain Vikram in a high-speed car chase, and fights in martial arts combat to rescue Maya.",
            sceneCount = 15,
            sceneDurations = List(15) { 12 },
            visualStyle = "Action Thriller",
            voiceLanguage = VoiceLanguage.ENGLISH,
            preferredCamera = CameraMotionPreset.TRACKING_SHOT
        )

        val motoDir = screenplay.scenes.first { it.sequenceType == FlDirectorEngine.ActionSequenceType.MOTORCYCLE_ENTRY }
        val carDir = screenplay.scenes.first { it.sequenceType == FlDirectorEngine.ActionSequenceType.CAR_CHASE }
        val meleeDir = screenplay.scenes.first { it.sequenceType == FlDirectorEngine.ActionSequenceType.MELEE_COMBAT }
        val standoffDir = screenplay.scenes.first { it.sequenceType == FlDirectorEngine.ActionSequenceType.VILLAIN_STANDOFF }
            .copy(
                shotFraming = FlDirectorEngine.ShotFraming.CLOSE_UP_VILLAIN,
                dialogues = listOf(
                    FlDirectorEngine.DialogueTurn(
                        speakerId = "cast_villain",
                        speakerName = "Vikram",
                        text = "You cannot stop my syndicate tonight!",
                        startSec = 1.0f,
                        endSec = 6.0f,
                        emotion = FlDirectorEngine.ActorEmotion.RAGE
                    )
                )
            )

        val activeEnv = FloatArray(24 * 12) { 0.90f }
        val silentEnv = FloatArray(24 * 12) { 0f }

        val sequences = listOf(
            "motorcycle" to motoDir,
            "car_chase" to carDir,
            "melee_combat" to meleeDir
        )

        val keyBitmaps = mutableListOf<Bitmap>()
        try {
            val exportAudit = System.getenv("FACELOOK_EXPORT_ACTION_AUDIT") == "true"
            val pngDir = if (exportAudit) File("/tmp/facelook_action_audit/frames").apply { mkdirs() } else null

            for ((label, dir) in sequences) {
                val bmpA = Bitmap.createBitmap(480, 272, Bitmap.Config.ARGB_8888)
                val bmpB = Bitmap.createBitmap(480, 272, Bitmap.Config.ARGB_8888)
                FlCharacterStageRenderer.renderSceneFrame(
                    canvas = Canvas(bmpA),
                    w = 480f,
                    h = 272f,
                    progress = 0.25f,
                    sceneIndex = dir.sceneIndex,
                    cast = screenplay.cast,
                    direction = dir,
                    motionPreset = CameraMotionPreset.TRACKING_SHOT,
                    colorGrade = ColorGradePreset.ANAMORPHIC_NOIR,
                    colorFilter = null,
                    speechEnvelope = activeEnv,
                    sceneStartOffsetSec = 0f
                )
                FlCharacterStageRenderer.renderSceneFrame(
                    canvas = Canvas(bmpB),
                    w = 480f,
                    h = 272f,
                    progress = 0.55f,
                    sceneIndex = dir.sceneIndex,
                    cast = screenplay.cast,
                    direction = dir,
                    motionPreset = CameraMotionPreset.TRACKING_SHOT,
                    colorGrade = ColorGradePreset.ANAMORPHIC_NOIR,
                    colorFilter = null,
                    speechEnvelope = activeEnv,
                    sceneStartOffsetSec = 0f
                )

                val meanDiff = computeMeanAbsLumaDiff(bmpA, bmpB)
                assertTrue("$label must exhibit real frame-to-frame visual motion (meanDiff=$meanDiff)", meanDiff > 3.0f)

                if (pngDir != null) {
                    savePng(bmpB, File(pngDir, "${label}.png"))
                }
                keyBitmaps.add(bmpB)
                bmpA.recycle()
            }

            // Villain close-up lip-sync delta check
            val villainSilent = Bitmap.createBitmap(480, 272, Bitmap.Config.ARGB_8888)
            val villainSpeak = Bitmap.createBitmap(480, 272, Bitmap.Config.ARGB_8888)
            FlCharacterStageRenderer.renderSceneFrame(
                canvas = Canvas(villainSilent),
                w = 480f,
                h = 272f,
                progress = 3.0f / 12.0f,
                sceneIndex = standoffDir.sceneIndex,
                cast = screenplay.cast,
                direction = standoffDir,
                motionPreset = CameraMotionPreset.CLOSE_UP,
                colorGrade = ColorGradePreset.ANAMORPHIC_NOIR,
                colorFilter = null,
                speechEnvelope = silentEnv,
                sceneStartOffsetSec = 0f
            )
            FlCharacterStageRenderer.renderSceneFrame(
                canvas = Canvas(villainSpeak),
                w = 480f,
                h = 272f,
                progress = 3.0f / 12.0f,
                sceneIndex = standoffDir.sceneIndex,
                cast = screenplay.cast,
                direction = standoffDir,
                motionPreset = CameraMotionPreset.CLOSE_UP,
                colorGrade = ColorGradePreset.ANAMORPHIC_NOIR,
                colorFilter = null,
                speechEnvelope = activeEnv,
                sceneStartOffsetSec = 0f
            )
            val pSilent = IntArray(480 * 272).also { villainSilent.getPixels(it, 0, 480, 0, 0, 480, 272) }
            val pSpeak = IntArray(480 * 272).also { villainSpeak.getPixels(it, 0, 480, 0, 0, 480, 272) }
            var mouthDiffPixels = 0
            for (i in pSilent.indices) {
                if (pSilent[i] != pSpeak[i]) mouthDiffPixels++
            }
            assertTrue("Villain close-up must show lip-sync mouth movement ($mouthDiffPixels px)", mouthDiffPixels > 20)

            if (pngDir != null) {
                savePng(villainSpeak, File(pngDir, "villain_closeup.png"))
            }
            keyBitmaps.add(villainSpeak)
            villainSilent.recycle()

            val audit = I2vMotionValidator.inspectStoryVisualContent(keyBitmaps)
            assertTrue("All 4 action sequence frames must pass visual content audit: ${audit.finding}", audit.passed)
        } finally {
            keyBitmaps.forEach { if (!it.isRecycled) it.recycle() }
        }
    }

    private fun computeMeanAbsLumaDiff(a: Bitmap, b: Bitmap): Float {
        val pa = IntArray(a.width * a.height).also { a.getPixels(it, 0, a.width, 0, 0, a.width, a.height) }
        val pb = IntArray(b.width * b.height).also { b.getPixels(it, 0, b.width, 0, 0, b.width, b.height) }
        var total = 0.0
        for (i in pa.indices) {
            val la = (((pa[i] ushr 16) and 0xFF) * 77 + ((pa[i] ushr 8) and 0xFF) * 150 + (pa[i] and 0xFF) * 29) ushr 8
            val lb = (((pb[i] ushr 16) and 0xFF) * 77 + ((pb[i] ushr 8) and 0xFF) * 150 + (pb[i] and 0xFF) * 29) ushr 8
            total += abs(la - lb)
        }
        return (total / pa.size.coerceAtLeast(1)).toFloat()
    }

    private fun savePng(bmp: Bitmap, outFile: File) {
        FileOutputStream(outFile).use { fos ->
            bmp.compress(Bitmap.CompressFormat.PNG, 95, fos)
        }
    }
}
