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
import kotlin.math.sin

/**
 * FL-Voice & Subtitle Engine:
 * - Generates synchronized SRT subtitles from scenes.
 * - Synthesizes speech using Android's offline/system TextToSpeech for EN/UR/HI when installed.
 * - Generates a clean ambient PCM WAV audio bed when TTS voice data is unavailable.
 */
class FlVoiceAndSubtitleEngine(private val context: Context) {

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

    suspend fun synthesizeVoiceOrAmbientWav(
        scriptText: String,
        language: VoiceLanguage,
        durationSec: Int,
        outWavFile: File,
        ambientKind: String = "mountain_wind",
        musicMood: String = "Ambient Cinema"
    ): Pair<File, String> = withContext(Dispatchers.IO) {
        outWavFile.parentFile?.mkdirs()
        val rawVoiceFile = File(outWavFile.parentFile, "${outWavFile.nameWithoutExtension}_tts_raw.wav")
        val ttsAttempt = tryTtsToFile(scriptText.take(1500), language, rawVoiceFile)
        val hasVoice = ttsAttempt && rawVoiceFile.exists() && rawVoiceFile.length() > 44L
        mixCinematicAudioWav(
            outFile = outWavFile,
            durationSec = durationSec.coerceIn(1, 30),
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
        sampleRate: Int = 16000
    ): File {
        outFile.parentFile?.mkdirs()
        val numSamples = durationSec.coerceAtLeast(1) * sampleRate
        val dataBytes = numSamples * 2
        val voicePcm: ShortArray? = voiceWavFile?.takeIf { it.exists() && it.length() > 44L }?.let { file ->
            runCatching {
                val bytes = file.readBytes()
                val pcmLen = (bytes.size - 44) / 2
                val bb = ByteBuffer.wrap(bytes, 44, pcmLen * 2).order(ByteOrder.LITTLE_ENDIAN)
                ShortArray(pcmLen) { bb.short }
            }.getOrNull()
        }

        FileOutputStream(outFile).use { fos ->
            val header = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN)
            header.put("RIFF".toByteArray(Charsets.US_ASCII))
            header.putInt(36 + dataBytes)
            header.put("WAVE".toByteArray(Charsets.US_ASCII))
            header.put("fmt ".toByteArray(Charsets.US_ASCII))
            header.putInt(16) // PCM chunk size
            header.putShort(1) // PCM format
            header.putShort(1) // Mono
            header.putInt(sampleRate)
            header.putInt(sampleRate * 2)
            header.putShort(2) // Block align
            header.putShort(16) // Bits per sample
            header.put("data".toByteArray(Charsets.US_ASCII))
            header.putInt(dataBytes)
            fos.write(header.array())

            val buf = ByteBuffer.allocate(sampleRate * 2).order(ByteOrder.LITTLE_ENDIAN)
            var sampleIdx = 0
            while (sampleIdx < numSamples) {
                buf.clear()
                val chunkCount = minOf(sampleRate, numSamples - sampleIdx)
                for (i in 0 until chunkCount) {
                    val idx = sampleIdx + i
                    val t = idx.toDouble() / sampleRate
                    val voiceSig = if (voicePcm != null && idx < voicePcm.size) voicePcm[idx] / 32768.0 else 0.0

                    val ambientSig = when (ambientKind) {
                        "none" -> 0.0
                        "city_rain" -> 0.05 * sin(317.0 * t) * sin(709.0 * t)
                        "forest_dawn" -> 0.04 * (0.5 + 0.5 * sin(2.0 * Math.PI * 0.35 * t)) * sin(2.0 * Math.PI * 880.0 * t)
                        else -> 0.05 * (0.5 + 0.5 * sin(2.0 * Math.PI * 0.18 * t)) * sin(137.0 * t) * kotlin.math.cos(293.0 * t)
                    }

                    val padSig = if (musicMood.contains("No Music", ignoreCase = true) || musicMood == "none") {
                        0.0
                    } else {
                        val baseF = if (musicMood.contains("Orchestral", ignoreCase = true)) 196.0 else 146.83
                        0.06 * (sin(2.0 * Math.PI * baseF * t) + 0.5 * sin(2.0 * Math.PI * (baseF * 1.5) * t))
                    }

                    val duck = if (kotlin.math.abs(voiceSig) > 0.04) 0.45 else 1.0
                    val mixed = kotlin.math.tanh(voiceSig * 0.85 + (ambientSig + padSig) * duck)
                    val pcm = (mixed * Short.MAX_VALUE).toInt()
                        .coerceIn(Short.MIN_VALUE.toInt(), Short.MAX_VALUE.toInt()).toShort()
                    buf.putShort(pcm)
                }
                fos.write(buf.array(), 0, chunkCount * 2)
                sampleIdx += chunkCount
            }
        }
        return outFile
    }

    fun writeAmbientWav(outFile: File, durationSec: Int, sampleRate: Int = 16000): File {
        return mixCinematicAudioWav(outFile, durationSec, ambientKind = "mountain_wind", musicMood = "Ambient Cinema", voiceWavFile = null, sampleRate = sampleRate)
    }

    private suspend fun tryTtsToFile(text: String, language: VoiceLanguage, outFile: File): Boolean {
        if (text.isBlank()) return false
        val hasTtsService = runCatching {
            context.packageManager
                .queryIntentServices(Intent(TextToSpeech.Engine.INTENT_ACTION_TTS_SERVICE), 0)
                .isNotEmpty()
        }.getOrDefault(false)
        if (!hasTtsService) {
            Log.i("FlVoiceEngine", "No system TTS service registered; using procedural ambient/musical audio bed.")
            return false
        }
        return withTimeoutOrNull(4500L) {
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
                            Log.w("FlVoiceEngine", "TTS synthesis callback failed; falling back to ambient mix", t)
                            runCatching { tts?.shutdown() }
                            if (cont.isActive) cont.resume(false)
                        }
                    }
                    cont.invokeOnCancellation { runCatching { tts?.shutdown() } }
                } catch (t: Throwable) {
                    Log.w("FlVoiceEngine", "TTS init failed; falling back to ambient mix", t)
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
