package org.futo.voiceinput.shared.personalization

import kotlin.math.sqrt

/**
 * Finds the short piece of a dictation's audio that contains only the misrecognized words,
 * so that a correction can be kept as training data without keeping the rest of the message.
 *
 * Whisper's own token timestamps are unreliable in the keyboard's no-timestamp decoding mode, so:
 *  1. we estimate where each word is (speech region split proportionally to word length),
 *  2. generate candidate windows around the estimate, and
 *  3. the caller re-transcribes each candidate; a clip is only accepted if the model hears
 *     exactly the misrecognized words and nothing else ([accepts]). If no candidate passes, the
 *     audio is discarded.
 *
 * Pure Kotlin so it can be unit tested.
 */
object ClipLocator {
    const val SAMPLE_RATE = 16000
    private const val FRAME = SAMPLE_RATE / 50 // 20 ms
    const val MAX_CLIP_SECONDS = 4.0

    data class Window(val start: Int, val end: Int) {
        val length: Int get() = end - start
    }

    /** First and last sample of detected speech (energy based), or null if silent. */
    fun speechRegion(audio: FloatArray): Window? {
        if (audio.size < FRAME) return null
        val n = audio.size / FRAME
        val energy = DoubleArray(n) { f ->
            var s = 0.0
            for (i in f * FRAME until (f + 1) * FRAME) s += audio[i] * audio[i]
            sqrt(s / FRAME)
        }
        val sorted = energy.sorted()
        val noise = sorted[(n * 0.1).toInt().coerceAtMost(n - 1)]
        val peak = sorted.last()
        if (peak < 1e-4) return null
        val threshold = maxOf(noise * 3.0, peak * 0.05)
        val first = energy.indexOfFirst { it > threshold }
        val last = energy.indexOfLast { it > threshold }
        if (first < 0 || last < first) return null
        return Window(first * FRAME, minOf(audio.size, (last + 1) * FRAME))
    }

    /** Estimated sample range of each word, proportional to its length within the speech region. */
    fun estimateWordWindows(words: List<String>, region: Window): List<Window> {
        if (words.isEmpty()) return emptyList()
        val weights = words.map { it.length + 1.0 }
        val total = weights.sum()
        var pos = region.start.toDouble()
        return weights.map { w ->
            val len = region.length * (w / total)
            val win = Window(pos.toInt(), (pos + len).toInt())
            pos += len
            win
        }
    }

    /**
     * Candidate windows for words [from, to) of [words], best guess first. Each is clamped to the
     * audio and to [MAX_CLIP_SECONDS].
     */
    fun candidates(audio: FloatArray, words: List<String>, from: Int, to: Int): List<Window> {
        val region = speechRegion(audio) ?: return emptyList()
        val est = estimateWordWindows(words, region)
        if (from < 0 || to > est.size || from >= to) return emptyList()
        val start = est[from].start
        val end = est[to - 1].end

        val shifts = listOf(0.0, -0.25, 0.25, -0.5, 0.5, -0.8, 0.8)
        val pads = listOf(0.15, 0.35)
        val max = (MAX_CLIP_SECONDS * SAMPLE_RATE).toInt()

        val out = LinkedHashSet<Window>()
        for (shift in shifts) for (pad in pads) {
            val s = (start + (shift - pad) * SAMPLE_RATE).toInt().coerceIn(0, audio.size)
            var e = (end + (shift + pad) * SAMPLE_RATE).toInt().coerceIn(0, audio.size)
            if (e - s > max) e = s + max
            if (e - s >= SAMPLE_RATE / 5) out.add(Window(s, e))
        }
        return out.toList()
    }

    fun slice(audio: FloatArray, w: Window): FloatArray = audio.copyOfRange(w.start, w.end)

    /**
     * A candidate clip is accepted only when its transcript is exactly the misrecognized words:
     * this proves the clip contains that speech and no other words from the message.
     */
    fun accepts(clipTranscript: String, heard: String): Boolean {
        val got = PersonalizationEngine.normalizeWords(clipTranscript)
        val want = PersonalizationEngine.normalizeWords(heard)
        return got.isNotEmpty() && got == want
    }
}
