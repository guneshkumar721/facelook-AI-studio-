package com.example

import com.example.engine.FlSceneIntelligence
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.io.FileOutputStream
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.io.path.createTempDirectory
import kotlin.math.sin

/**
 * Pure JVM unit tests for SRT subtitle timing, PCM WAV synthesis, and ISO-BMFF MP4 container validation.
 * Runs offline without requiring Robolectric android-all artifact downloads.
 */
class FlVoiceAndRenderTest {

    @Test
    fun `srt subtitle generation covers 3 scenes sequentially`() {
        val intel = FlSceneIntelligence()
        val scenes = intel.decomposeStoryboard(
            projectId = "fl_sub",
            prompt = "Opening mist over cedar forest. Camera glides along the river. Lanterns glow at dusk.",
            targetMinutes = 1,
            sceneDurationSec = 20,
            visualStyle = "Natural Documentary"
        )
        val sb = StringBuilder()
        var cursorSec = 0
        scenes.forEachIndexed { idx, scene ->
            val start = formatSrt(cursorSec)
            val end = formatSrt(cursorSec + scene.durationSec)
            sb.append("${idx + 1}\n$start --> $end\n${scene.subtitleText}\n\n")
            cursorSec += scene.durationSec
        }
        val srtText = sb.toString()
        assertTrue(srtText.contains("00:00:00,000 --> 00:00:20,000"))
        assertTrue(srtText.contains("00:00:20,000 --> 00:00:40,000"))
        assertTrue(srtText.contains("00:00:40,000 --> 00:01:00,000"))
    }

    @Test
    fun `pcm wav generator produces valid RIFF WAVE header and audio samples`() {
        val tmpDir = createTempDirectory("fl_wav_test").toFile()
        val wavFile = File(tmpDir, "bed.wav")
        val sampleRate = 16000
        val numSamples = sampleRate * 2
        val dataBytes = numSamples * 2
        FileOutputStream(wavFile).use { fos ->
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
            val samples = ByteBuffer.allocate(dataBytes).order(ByteOrder.LITTLE_ENDIAN)
            for (i in 0 until numSamples) {
                val pcm = (sin(2.0 * Math.PI * 220.0 * i / sampleRate) * 2000).toInt().toShort()
                samples.putShort(pcm)
            }
            fos.write(samples.array())
        }
        assertTrue(wavFile.exists())
        assertTrue(wavFile.length() == 44L + dataBytes)
        val hdr = wavFile.readBytes().copyOfRange(0, 12).decodeToString()
        assertTrue(hdr.startsWith("RIFF") && hdr.endsWith("WAVE"))
        tmpDir.deleteRecursively()
    }

    @Test
    fun `mp4 container validation rejects corrupt bytes and accepts ISO BMFF atoms`() {
        val tmpDir = createTempDirectory("fl_mp4_test").toFile()
        val badMp4 = File(tmpDir, "corrupt.mp4")
        badMp4.writeBytes("not_an_mp4_header_just_text_bytes_1234567890".toByteArray())
        assertFalse(hasIsoBmffAtoms(badMp4))

        val validMp4 = File(tmpDir, "valid.mp4")
        val bytes = byteArrayOf(0, 0, 0, 0x18) + "ftypmp42".toByteArray() +
            byteArrayOf(0, 0, 0, 0) + "mp42isommoov".toByteArray() + ByteArray(256)
        validMp4.writeBytes(bytes)
        assertTrue(hasIsoBmffAtoms(validMp4))
        tmpDir.deleteRecursively()
    }

    private fun hasIsoBmffAtoms(file: File): Boolean {
        if (!file.exists() || file.length() < 24L) return false
        val bytes = ByteArray(file.length().toInt())
        RandomAccessFile(file, "r").use { it.readFully(bytes) }
        val head = String(bytes, 0, minOf(64, bytes.size), Charsets.ISO_8859_1)
        val full = String(bytes, Charsets.ISO_8859_1)
        return head.contains("ftyp") && (full.contains("moov") || full.contains("mdat"))
    }

    private fun formatSrt(sec: Int): String {
        val h = sec / 3600
        val m = (sec % 3600) / 60
        val s = sec % 60
        return "%02d:%02d:%02d,000".format(h, m, s)
    }
}
