package org.futo.voiceinput.shared.personalization

import android.Manifest
import android.annotation.SuppressLint
import android.content.Context
import android.content.pm.PackageManager
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.isActive
import kotlinx.coroutines.withContext
import kotlin.coroutines.coroutineContext
import kotlin.math.sqrt

/**
 * Minimal push-to-talk recorder used by the voice training screen. It uses the same audio
 * source and format as live dictation (VOICE_RECOGNITION, 16 kHz mono) so the training audio
 * matches what Whisper hears in normal use.
 */
class TrainingRecorder(private val context: Context) {
    companion object {
        const val SAMPLE_RATE = 16000
        const val MAX_SECONDS = 30
    }

    @Volatile
    private var stopRequested = false

    fun hasPermission(): Boolean =
        context.checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED

    fun stop() {
        stopRequested = true
    }

    /**
     * Records until [stop] is called, the coroutine is cancelled, or [MAX_SECONDS] is reached.
     * [onLevel] receives a 0..1 loudness value roughly every 100 ms.
     */
    @SuppressLint("MissingPermission")
    suspend fun record(onLevel: (Float) -> Unit): FloatArray = withContext(Dispatchers.IO) {
        if (!hasPermission()) throw SecurityException("RECORD_AUDIO not granted")
        stopRequested = false

        val minBuf = AudioRecord.getMinBufferSize(
            SAMPLE_RATE, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT
        )
        val recorder = AudioRecord(
            MediaRecorder.AudioSource.VOICE_RECOGNITION, SAMPLE_RATE,
            AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT,
            maxOf(minBuf, SAMPLE_RATE * 2)
        )

        val maxSamples = SAMPLE_RATE * MAX_SECONDS
        val out = FloatArray(maxSamples)
        var n = 0
        val chunk = ShortArray(SAMPLE_RATE / 10)

        try {
            recorder.startRecording()
            while (coroutineContext.isActive && !stopRequested && n < maxSamples) {
                val read = recorder.read(chunk, 0, chunk.size)
                if (read <= 0) break
                var sumSq = 0.0
                for (i in 0 until read) {
                    if (n >= maxSamples) break
                    val f = chunk[i] / 32768f
                    out[n++] = f
                    sumSq += f * f
                }
                val rms = sqrt(sumSq / read).toFloat()
                onLevel((rms * 12f).coerceIn(0f, 1f))
            }
        } finally {
            try { recorder.stop() } catch (_: IllegalStateException) {}
            recorder.release()
        }

        out.copyOf(n)
    }
}
