package com.example.engine

import android.content.Context
import android.content.Intent
import android.os.Bundle
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import android.util.Log
import com.example.data.local.SceneEntity
import com.example.data.model.VoiceLanguage
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Locale
import kotlin.coroutines.resume
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.math.tanh

/**
 * FL-Voice & Subtitle Engine:
 * - Generates timed dialogue SRT subtitles from screenplay turns & scenes.
 * - Synthesizes distinct per-character voices (Hero / Heroine / Supporting) using Android TTS
 *   when installed, or expressive formant-syllable vocal synthesis matched to each actor's
 *   formantBaseHz & emotion when offline TTS packs are unavailable.
 * - Produces a 24Hz speech amplitude envelope synced cleanly to the mouth lip-sync renderer.
 * - Layers ambience, SFX cues, and multi-chord emotional score for full film duration (no 30s cap).
 */
class FlVoiceAndSubtitleEngine(private val context: Context) {

    data class FilmAudioMixResult(
        val wavFile: File,
        val label: String,
        val lipSyncEnvelope24Hz: FloatArray,
        val spokenDialogueCount: Int,
        val hasSystemTts: Boolean
    )

    fun buildSrtContent(scenes: List<SceneEntity>): String {
        val sb = StringBuilder()
        var cursorSec = 0.0
        scenes.sortedBy { it.sceneIndex }.forEachIndexed { idx, scene ->
            val start = formatSrtTime(cursorSec)
            val end = formatSrtTime(cursorSec + scene.durationSec)
            val text = scene.subtitleText.ifBlank { scene.title }
            sb.append("${idx + 1}\n")
            sb.append("$start --> $end\n")
            sb.append("$text\n\n")
            cursorSec += scene.durationSec
        }
        return sb.toString()
    }

    fun writeSrtFile(scenes: List<SceneEntity>, outFile: File): File {
        outFile.parentFile?.mkdirs()
        outFile.writeText(buildSrtContent(scenes), Charsets.UTF_8)
        return outFile
    }

    fun buildScreenplaySrtContent(
        screenplay: FlDirectorEngine.DirectorScreenplay,
        scenes: List<SceneEntity>
    ): String {
        val sortedScenes = scenes.sortedBy { it.sceneIndex }
        val sb = StringBuilder()
        var cueNum = 1
        var cursorSec = 0.0
        for (sc in sortedScenes) {
            val dir = screenplay.scenes.getOrNull(sc.sceneIndex)
            if (dir != null && dir.dialogues.isNotEmpty()) {
                for (turn in dir.dialogues) {
                    val tStart = cursorSec + turn.startSec.toDouble()
                    val tEnd = cursorSec + turn.endSec.toDouble().coerceAtLeast(turn.startSec.toDouble() + 0.5)
                    sb.append("${cueNum++}\n")
                    sb.append("${formatSrtTime(tStart)} --> ${formatSrtTime(tEnd)}\n")
                    sb.append("${turn.speakerName}: \"${turn.text}\"\n\n")
                }
            } else {
                sb.append("${cueNum++}\n")
                sb.append("${formatSrtTime(cursorSec)} --> ${formatSrtTime(cursorSec + sc.durationSec)}\n")
                sb.append("${sc.subtitleText.ifBlank { sc.title }}\n\n")
            }
            cursorSec += sc.durationSec
        }
        return sb.toString()
    }

    fun writeScreenplaySrtFile(
        screenplay: FlDirectorEngine.DirectorScreenplay,
        scenes: List<SceneEntity>,
        outFile: File
    ): File {
        outFile.parentFile?.mkdirs()
        outFile.writeText(buildScreenplaySrtContent(screenplay, scenes), Charsets.UTF_8)
        return outFile
    }

    suspend fun synthesizeScreenplayFilmAudio(
        screenplay: FlDirectorEngine.DirectorScreenplay,
        scenes: List<SceneEntity>,
        language: VoiceLanguage,
        outWavFile: File,
        ambientKind: String = "mountain_wind",
        musicMood: String = "Ambient Cinema",
        sampleRate: Int = 16_000
    ): FilmAudioMixResult = withContext(Dispatchers.IO) {
        outWavFile.parentFile?.mkdirs()
        val sortedScenes = scenes.sortedBy { it.sceneIndex }
        val totalSec = sortedScenes.sumOf { it.durationSec }.coerceAtLeast(1)
        val numSamples = totalSec * sampleRate
        val speechTrack = FloatArray(numSamples)
        val castById = screenplay.cast.associateBy { it.id }

        val tempTurnDir = File(outWavFile.parentFile, ".tts_turns").apply { mkdirs() }
        var ttsTurnSuccessCount = 0
        var totalTurns = 0

        try {
            var cursorSec = 0f
            for (sc in sortedScenes) {
                val dir = screenplay.scenes.getOrNull(sc.sceneIndex)
                    ?: FlDirectorEngine.fallbackDirectionForScene(sc, screenplay.visualStyle).second
                val sceneDur = sc.durationSec.toFloat().coerceAtLeast(1f)

                for (turn in dir.dialogues) {
                    totalTurns++
                    val actor = castById[turn.speakerId] ?: screenplay.cast.firstOrNull()
                    val pitch = actor?.voicePitch ?: 1.0f
                    val rate = actor?.voiceRate ?: 1.0f
                    val baseHz = actor?.formantBaseHz ?: 135f

                    val startSample = ((cursorSec + turn.startSec) * sampleRate).toInt().coerceIn(0, numSamples - 1)
                    val endSample = ((cursorSec + turn.endSec) * sampleRate).toInt().coerceIn(startSample + 1, numSamples)
                    val windowLen = endSample - startSample

                    val rawTurnWav = File(tempTurnDir, "turn_${sc.sceneIndex}_$totalTurns.wav")
                    val ttsOk = tryTtsToFile(
                        text = turn.text,
                        language = language,
                        outFile = rawTurnWav,
                        pitch = pitch,
                        rate = rate
                    )
                    val ttsSamples = if (ttsOk && rawTurnWav.exists() && rawTurnWav.length() > 44L) {
                        readWavNormalizedPcm(rawTurnWav)
                    } else null
                    if (rawTurnWav.exists()) rawTurnWav.delete()

                    if (ttsSamples != null && ttsSamples.isNotEmpty()) {
                        ttsTurnSuccessCount++
                        val copyLen = minOf(ttsSamples.size, windowLen)
                        for (k in 0 until copyLen) {
                            speechTrack[startSample + k] += ttsSamples[k]
                        }
                    } else {
                        synthesizeExpressiveCharacterTurn(
                            outBuffer = speechTrack,
                            startIdx = startSample,
                            sampleCount = windowLen,
                            text = turn.text,
                            baseHz = baseHz,
                            emotion = turn.emotion,
                            sampleRate = sampleRate
                        )
                    }
                }
                cursorSec += sceneDur
            }
        } finally {
            tempTurnDir.deleteRecursively()
        }

        // Compute true 24 Hz vocal envelope directly from spoken track for accurate mouth lip-sync
        val envLen = totalSec * 24
        val envelope = FloatArray(envLen)
        val samplesPerFrame = (sampleRate / 24).coerceAtLeast(1)
        for (f in 0 until envLen) {
            val s0 = f * samplesPerFrame
            val s1 = minOf(numSamples, s0 + samplesPerFrame)
            if (s1 > s0) {
                var sumSq = 0.0
                for (s in s0 until s1) {
                    val v = speechTrack[s].toDouble()
                    sumSq += v * v
                }
                val rms = sqrt(sumSq / (s1 - s0)).toFloat()
                envelope[f] = (rms * 4.2f).coerceIn(0f, 1f)
            }
        }

        writeLayeredFilmWav(
            outFile = outWavFile,
            speechTrack = speechTrack,
            screenplay = screenplay,
            scenes = sortedScenes,
            ambientKind = ambientKind,
            musicMood = musicMood,
            sampleRate = sampleRate
        )

        val voiceSourceLabel = if (ttsTurnSuccessCount > 0) {
            "Multi-Character ${language.label} TTS (${screenplay.cast.size} cast, $totalTurns dialogue turns) + SFX + Score"
        } else {
            "Multi-Character Formant Voices (${screenplay.cast.size} cast, $totalTurns dialogue turns) + Ambience + SFX + Score"
        }
        Log.i("FlVoiceEngine", "Synthesized film audio ${outWavFile.name} (${totalSec}s, $totalTurns turns): $voiceSourceLabel")
        FilmAudioMixResult(
            wavFile = outWavFile,
            label = voiceSourceLabel,
            lipSyncEnvelope24Hz = envelope,
            spokenDialogueCount = totalTurns,
            hasSystemTts = ttsTurnSuccessCount > 0
        )
    }

    suspend fun synthesizeVoiceOrAmbientWav(
        scriptText: String,
        language: VoiceLanguage,
        durationSec: Int,
        outWavFile: File,
        ambientKind: String = "mountain_wind",
        musicMood: String = "Ambient Cinema"
    ): Pair<File, String> = withContext(Dispatchers.IO) {
        outWavFile.parentFile?.mkdirs()
        val fullDuration = durationSec.coerceAtLeast(1)
        val rawVoiceFile = File(outWavFile.parentFile, "${outWavFile.nameWithoutExtension}_tts_raw.wav")
        val ttsAttempt = tryTtsToFile(scriptText.take(2000), language, rawVoiceFile, pitch = 1.0f, rate = 1.0f)
        val hasVoice = ttsAttempt && rawVoiceFile.exists() && rawVoiceFile.length() > 44L
        mixCinematicAudioWav(
            outFile = outWavFile,
            durationSec = fullDuration,
            ambientKind = ambientKind,
            musicMood = musicMood,
            voiceWavFile = if (hasVoice) rawVoiceFile else null
        )
        if (rawVoiceFile.exists()) rawVoiceFile.delete()
        val label = if (hasVoice) {
            "Cinematic mix (${language.label} TTS + $ambientKind + $musicMood)"
        } else {
            "Cinematic audio mix ($ambientKind + $musicMood; TTS pack unavailable for ${language.label})"
        }
        outWavFile to label
    }

    fun mixCinematicAudioWav(
        outFile: File,
        durationSec: Int,
        ambientKind: String = "mountain_wind",
        musicMood: String = "Ambient Cinema",
        voiceWavFile: File? = null,
        sampleRate: Int = 16_000
    ): File {
        outFile.parentFile?.mkdirs()
        val numSamples = durationSec.coerceAtLeast(1) * sampleRate
        val speechTrack = FloatArray(numSamples)
        val voicePcm = voiceWavFile?.takeIf { it.exists() && it.length() > 44L }?.let { readWavNormalizedPcm(it) }
        if (voicePcm != null) {
            val copyLen = minOf(voicePcm.size, numSamples)
            System.arraycopy(voicePcm, 0, speechTrack, 0, copyLen)
        }
        val emptyScreenplay = FlDirectorEngine.directFilm(
            title = "Ambient Mix",
            prompt = ambientKind,
            sceneCount = 1,
            sceneDurations = listOf(durationSec.coerceAtLeast(1)),
            visualStyle = "Cinematic Realism",
            voiceLanguage = VoiceLanguage.ENGLISH
        )
        val dummyScene = listOf(
            SceneEntity(
                id = "mix_s1",
                projectId = "mix",
                sceneIndex = 0,
                title = "Scene 1",
                visualPrompt = ambientKind,
                continuityAnchor = "0000",
                cameraMotion = "dolly_movement",
                transitionIn = "cut",
                durationSec = durationSec.coerceAtLeast(1),
                subtitleText = "",
                status = "completed",
                retryCount = 0,
                clipPath = null,
                lastError = null
            )
        )
        writeLayeredFilmWav(
            outFile = outFile,
            speechTrack = speechTrack,
            screenplay = emptyScreenplay,
            scenes = dummyScene,
            ambientKind = ambientKind,
            musicMood = musicMood,
            sampleRate = sampleRate
        )
        return outFile
    }

    fun writeAmbientWav(outFile: File, durationSec: Int, sampleRate: Int = 16_000): File {
        return mixCinematicAudioWav(
            outFile = outFile,
            durationSec = durationSec,
            ambientKind = "mountain_wind",
            musicMood = "Ambient Cinema",
            voiceWavFile = null,
            sampleRate = sampleRate
        )
    }

    private fun synthesizeExpressiveCharacterTurn(
        outBuffer: FloatArray,
        startIdx: Int,
        sampleCount: Int,
        text: String,
        baseHz: Float,
        emotion: FlDirectorEngine.ActorEmotion,
        sampleRate: Int
    ) {
        if (sampleCount <= 64) return
        val tokens = text.split(Regex("\\s+")).filter { it.isNotBlank() }.ifEmpty { listOf("hmm") }
        val totalSlots = tokens.size
        val samplesPerWord = (sampleCount / totalSlots).coerceAtLeast(sampleRate / 6)

        val vibDepth = when (emotion) {
            FlDirectorEngine.ActorEmotion.LOVING -> 0.022
            FlDirectorEngine.ActorEmotion.SORROW, FlDirectorEngine.ActorEmotion.PAIN -> 0.020
            FlDirectorEngine.ActorEmotion.DETERMINED, FlDirectorEngine.ActorEmotion.RAGE, FlDirectorEngine.ActorEmotion.INTENSE -> 0.006
            else -> 0.012
        }
        val pitchCurveSlope = when (emotion) {
            FlDirectorEngine.ActorEmotion.SURPRISED -> 0.16
            FlDirectorEngine.ActorEmotion.RAGE -> 0.11
            FlDirectorEngine.ActorEmotion.SORROW, FlDirectorEngine.ActorEmotion.PAIN -> -0.15
            FlDirectorEngine.ActorEmotion.HOPEFUL -> 0.08
            else -> -0.05
        }

        for (wIdx in tokens.indices) {
            val word = tokens[wIdx].lowercase(Locale.US)
            val wStart = startIdx + wIdx * samplesPerWord
            val wEnd = minOf(startIdx + sampleCount, wStart + (samplesPerWord * 0.84).toInt())
            val wLen = (wEnd - wStart).coerceAtLeast(1)
            val vowels = word.filter { it in "aeiou" }.ifEmpty { "a" }

            // Add subtle plosive/fricative consonant onset if word starts with consonant
            val startsWithFricative = word.firstOrNull()?.let { it in "sfshz" } == true
            var rngState = word.hashCode() * 1103515245 + 12345

            for (k in 0 until wLen) {
                val outPos = wStart + k
                if (outPos >= outBuffer.size) break
                val t = k.toDouble() / sampleRate.toDouble()
                val frac = k.toDouble() / wLen.toDouble()

                val vowelChar = vowels[((frac * vowels.length).toInt()).coerceIn(0, vowels.lastIndex)]
                val (f1, f2) = when (vowelChar) {
                    'a' -> 720.0 to 1180.0
                    'e' -> 520.0 to 1840.0
                    'i' -> 310.0 to 2280.0
                    'o' -> 460.0 to 840.0
                    else -> 340.0 to 760.0
                }

                val wordEnv = sin(PI * frac).let { it * it }
                val vib = 1.0 + vibDepth * sin(2.0 * PI * 5.2 * t)
                val f0 = baseHz * (1.0 + pitchCurveSlope * frac) * vib

                // Glottal pulse + dual vocal tract formants (clearly differentiates Hero ~118Hz vs Heroine ~216Hz)
                val glottal = 0.55 * sin(2.0 * PI * f0 * t) +
                    0.30 * sin(2.0 * PI * 2.0 * f0 * t) +
                    0.15 * sin(2.0 * PI * 3.0 * f0 * t)
                val formant1 = 0.42 * sin(2.0 * PI * f1 * t) * wordEnv
                val formant2 = 0.20 * sin(2.0 * PI * f2 * t) * wordEnv

                val consBurst = if (frac < 0.14) {
                    rngState = rngState * 1664525 + 1013904223
                    val n = ((rngState ushr 16) and 0x7FFF) / 16384.0 - 1.0
                    n * (if (startsWithFricative) 0.18 else 0.10) * (1.0 - frac / 0.14)
                } else 0.0

                val voiceVal = (glottal * (0.45 + 0.55 * abs(sin(PI * frac * 2.0))) + formant1 + formant2 + consBurst) * wordEnv * 0.62
                outBuffer[outPos] += voiceVal.toFloat()
            }
        }
    }

    private fun writeLayeredFilmWav(
        outFile: File,
        speechTrack: FloatArray,
        screenplay: FlDirectorEngine.DirectorScreenplay,
        scenes: List<SceneEntity>,
        ambientKind: String,
        musicMood: String,
        sampleRate: Int
    ) {
        val numSamples = speechTrack.size
        val dataBytes = numSamples * 2
        val sortedScenes = scenes.sortedBy { it.sceneIndex }
        val sceneBoundaries = ArrayList<Triple<Int, Int, FlDirectorEngine.SceneDirection>>()
        var sampleCursor = 0
        for (sc in sortedScenes) {
            val sLen = sc.durationSec.coerceAtLeast(1) * sampleRate
            val dir = screenplay.scenes.getOrNull(sc.sceneIndex)
                ?: FlDirectorEngine.fallbackDirectionForScene(sc, screenplay.visualStyle).second
            sceneBoundaries.add(Triple(sampleCursor, minOf(numSamples, sampleCursor + sLen), dir))
            sampleCursor += sLen
        }

        // Emotional 4-chord progression (C minor / Ab major / Eb major / Bb major in Hz)
        val chords = arrayOf(
            doubleArrayOf(130.81, 196.00, 261.63, 311.13),
            doubleArrayOf(103.83, 155.56, 207.65, 261.63),
            doubleArrayOf(155.56, 233.08, 311.13, 392.00),
            doubleArrayOf(116.54, 174.61, 233.08, 293.66)
        )
        val noMusic = musicMood.contains("No Music", ignoreCase = true) || musicMood == "none"

        FileOutputStream(outFile).use { fos ->
            val header = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN)
            header.put("RIFF".toByteArray(Charsets.US_ASCII))
            header.putInt(36 + dataBytes)
            header.put("WAVE".toByteArray(Charsets.US_ASCII))
            header.put("fmt ".toByteArray(Charsets.US_ASCII))
            header.putInt(16)
            header.putShort(1)
            header.putShort(1)
            header.putInt(sampleRate)
            header.putInt(sampleRate * 2)
            header.putShort(2)
            header.putShort(16)
            header.put("data".toByteArray(Charsets.US_ASCII))
            header.putInt(dataBytes)
            fos.write(header.array())

            val buf = ByteBuffer.allocate(sampleRate * 2).order(ByteOrder.LITTLE_ENDIAN)
            var idx = 0
            var curBoundIdx = 0
            var noiseState = 0x517cc1b7

            while (idx < numSamples) {
                buf.clear()
                val chunk = minOf(sampleRate, numSamples - idx)
                for (i in 0 until chunk) {
                    val sIdx = idx + i
                    val t = sIdx.toDouble() / sampleRate.toDouble()
                    while (curBoundIdx + 1 < sceneBoundaries.size && sIdx >= sceneBoundaries[curBoundIdx].second) {
                        curBoundIdx++
                    }
                    val dir = sceneBoundaries.getOrNull(curBoundIdx)?.third

                    val voice = speechTrack[sIdx].toDouble()

                    noiseState = noiseState * 1664525 + 1013904223
                    val white = ((noiseState ushr 16) and 0x7FFF) / 16384.0 - 1.0

                    val effectiveAmbient = when {
                        ambientKind == "none" -> "none"
                        dir?.weather == FlDirectorEngine.WeatherEffect.RAIN -> "city_rain"
                        else -> ambientKind
                    }
                    val ambientSig = when (effectiveAmbient) {
                        "none" -> 0.0
                        "city_rain" -> white * 0.038 + 0.018 * sin(317.0 * t) * cos(683.0 * t)
                        "forest_dawn" -> 0.024 * (0.5 + 0.5 * sin(2.0 * PI * 0.45 * t)) * sin(2.0 * PI * 920.0 * t)
                        else -> white * 0.018 * (0.5 + 0.5 * sin(2.0 * PI * 0.22 * t)) + 0.022 * sin(142.0 * t) * cos(284.0 * t)
                    }

                    val sfxSig = when (dir?.sfxCue) {
                        "motorcycle_rev" -> {
                            val revPhase = (t % 2.8) / 2.8
                            val revHz = 66.0 + 58.0 * sin(PI * revPhase)
                            (0.085 * sin(2.0 * PI * revHz * t) +
                                0.055 * sin(2.0 * PI * revHz * 2.0 * t) +
                                0.032 * sin(2.0 * PI * revHz * 3.0 * t)) + white * 0.022
                        }
                        "car_chase_roar" -> {
                            val engHz = 56.0 + 34.0 * sin(2.0 * PI * 0.35 * t)
                            val engine = 0.09 * sin(2.0 * PI * engHz * t) + 0.045 * sin(2.0 * PI * engHz * 2.0 * t)
                            val screechMod = (t % 3.4)
                            val screech = if (screechMod in 1.1..1.55) {
                                0.045 * sin(2.0 * PI * (1280.0 + 220.0 * sin(30.0 * t)) * t)
                            } else 0.0
                            engine + screech + white * 0.024
                        }
                        "combat_strike" -> {
                            val strikePos = t % 1.12
                            when {
                                strikePos < 0.09 -> white * 0.085 * (strikePos / 0.09)
                                strikePos < 0.25 -> {
                                    val kT = strikePos - 0.09
                                    val env = 1.0 - (kT / 0.16)
                                    val fImpact = 115.0 - 70.0 * (kT / 0.16)
                                    0.18 * env * env * sin(2.0 * PI * fImpact * kT) + white * 0.06 * env
                                }
                                else -> 0.0
                            }
                        }
                        "villain_confront" -> {
                            val pulse = t % 2.2
                            if (pulse < 0.65) {
                                val env = 1.0 - (pulse / 0.65)
                                (0.11 * sin(2.0 * PI * 54.0 * t) + 0.055 * sin(2.0 * PI * 108.0 * t)) * env
                            } else 0.0
                        }
                        "heartbeat_swell" -> {
                            val beatPos = (t % 0.85)
                            if (beatPos < 0.12) 0.11 * sin(2.0 * PI * 62.0 * beatPos) * (1.0 - beatPos / 0.12) else 0.0
                        }
                        "wind_chimes" -> 0.03 * (0.5 + 0.5 * sin(2.0 * PI * 0.3 * t)) * sin(2.0 * PI * 1318.5 * t)
                        "morning_birds" -> if (sin(2.0 * PI * 1.4 * t) > 0.7) 0.04 * sin(2.0 * PI * (1800.0 + 400.0 * sin(24.0 * t)) * t) else 0.0
                        else -> 0.0
                    }

                    val isActionMusic = screenplay.genre == "Action Thriller"
                    val musicSig = if (noMusic) 0.0 else if (isActionMusic) {
                        val barIdx = ((t / 2.0).toInt()) % chords.size
                        val chord = chords[barIdx]
                        val intensity = (dir?.musicIntensity ?: 0.85f).toDouble()
                        val eighth = (t % 0.25) / 0.25
                        val pulseEnv = if (eighth < 0.55) 1.0 - (eighth / 0.55) * 0.7 else 0.3
                        val bassDrive = 0.55 * sin(2.0 * PI * (chord[0] * 0.5) * t) * pulseEnv
                        val ostinato = 0.25 * sin(2.0 * PI * chord[1] * t) + 0.16 * sin(2.0 * PI * chord[2] * t)
                        val kickSlot = t % 0.5
                        val actionKick = if (kickSlot < 0.09) 0.24 * sin(2.0 * PI * 72.0 * kickSlot) * (1.0 - kickSlot / 0.09) else 0.0
                        (bassDrive + ostinato + actionKick) * 0.11 * intensity
                    } else {
                        val barIdx = ((t / 4.0).toInt()) % chords.size
                        val chord = chords[barIdx]
                        val intensity = (dir?.musicIntensity ?: 0.6f).toDouble()
                        val swell = 0.65 + 0.35 * sin(2.0 * PI * 0.25 * t)
                        val pad = (
                            0.42 * sin(2.0 * PI * chord[0] * t) +
                                0.28 * sin(2.0 * PI * chord[1] * t) +
                                0.20 * sin(2.0 * PI * chord[2] * t) +
                                0.12 * sin(2.0 * PI * chord[3] * t)
                            )
                        pad * 0.095 * intensity * swell
                    }

                    val duck = if (abs(voice) > 0.035) 0.28 else 1.0
                    val mixed = tanh(voice * 0.96 + (ambientSig + sfxSig + musicSig) * duck)
                    val pcm = (mixed * Short.MAX_VALUE)
                        .toInt()
                        .coerceIn(Short.MIN_VALUE.toInt(), Short.MAX_VALUE.toInt())
                        .toShort()
                    buf.putShort(pcm)
                }
                fos.write(buf.array(), 0, chunk * 2)
                idx += chunk
            }
        }
    }

    private fun readWavNormalizedPcm(file: File): FloatArray? {
        return runCatching {
            val bytes = file.readBytes()
            if (bytes.size <= 44) return@runCatching null
            val pcmLen = (bytes.size - 44) / 2
            val bb = ByteBuffer.wrap(bytes, 44, pcmLen * 2).order(ByteOrder.LITTLE_ENDIAN)
            FloatArray(pcmLen) { bb.short / 32768.0f }
        }.getOrNull()
    }

    private suspend fun tryTtsToFile(
        text: String,
        language: VoiceLanguage,
        outFile: File,
        pitch: Float = 1.0f,
        rate: Float = 1.0f
    ): Boolean {
        if (text.isBlank()) return false
        val hasTtsService = runCatching {
            context.packageManager
                .queryIntentServices(Intent(TextToSpeech.Engine.INTENT_ACTION_TTS_SERVICE), 0)
                .isNotEmpty()
        }.getOrDefault(false)
        if (!hasTtsService) {
            return false
        }
        return withTimeoutOrNull(3500L) {
            suspendCancellableCoroutine { cont ->
                var tts: TextToSpeech? = null
                try {
                    tts = TextToSpeech(context) { status ->
                        try {
                            if (status != TextToSpeech.SUCCESS) {
                                tts?.shutdown()
                                if (cont.isActive) cont.resume(false)
                                return@TextToSpeech
                            }
                            val locale = when (language) {
                                VoiceLanguage.ENGLISH -> Locale.US
                                VoiceLanguage.URDU -> Locale("ur", "PK")
                                VoiceLanguage.HINDI -> Locale("hi", "IN")
                            }
                            val langSupport = tts?.setLanguage(locale) ?: TextToSpeech.LANG_NOT_SUPPORTED
                            if (langSupport == TextToSpeech.LANG_MISSING_DATA || langSupport == TextToSpeech.LANG_NOT_SUPPORTED) {
                                tts?.shutdown()
                                if (cont.isActive) cont.resume(false)
                                return@TextToSpeech
                            }
                            tts?.setPitch(pitch.coerceIn(0.65f, 1.5f))
                            tts?.setSpeechRate(rate.coerceIn(0.75f, 1.35f))
                            val utteranceId = "fl_voice_${System.currentTimeMillis()}"
                            tts?.setOnUtteranceProgressListener(object : UtteranceProgressListener() {
                                override fun onStart(id: String?) {}
                                override fun onDone(id: String?) {
                                    runCatching { tts?.shutdown() }
                                    if (cont.isActive) cont.resume(true)
                                }
                                @Deprecated("Deprecated in Java")
                                override fun onError(id: String?) {
                                    runCatching { tts?.shutdown() }
                                    if (cont.isActive) cont.resume(false)
                                }
                            })
                            val params = Bundle()
                            val res = tts?.synthesizeToFile(text, params, outFile, utteranceId)
                            if (res != TextToSpeech.SUCCESS) {
                                runCatching { tts?.shutdown() }
                                if (cont.isActive) cont.resume(false)
                            }
                        } catch (t: Throwable) {
                            Log.w("FlVoiceEngine", "TTS synthesis callback failed", t)
                            runCatching { tts?.shutdown() }
                            if (cont.isActive) cont.resume(false)
                        }
                    }
                    cont.invokeOnCancellation { runCatching { tts?.shutdown() } }
                } catch (t: Throwable) {
                    Log.w("FlVoiceEngine", "TTS init failed", t)
                    runCatching { tts?.shutdown() }
                    if (cont.isActive) cont.resume(false)
                }
            }
        } ?: false
    }

    private fun formatSrtTime(seconds: Double): String {
        val totalMs = (seconds.coerceAtLeast(0.0) * 1000.0).toLong()
        val hours = totalMs / 3_600_000L
        val minutes = (totalMs % 3_600_000L) / 60_000L
        val secs = (totalMs % 60_000L) / 1000L
        val ms = totalMs % 1000L
        return "%02d:%02d:%02d,%03d".format(Locale.US, hours, minutes, secs, ms)
    }
}
