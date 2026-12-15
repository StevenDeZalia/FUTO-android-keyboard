package org.futo.voiceinput.shared.personalization

import kotlin.math.sqrt

/**
 * Finds the short piece of a dictation's audio that contains only the misrecognized words,
 * so that a correction can be kept as training data without keeping the rest of the message.
 *
 * Whisper's own token timestamps are unreliable in the keyboard's no-timestamp decoding mode, so:
 *  1. we estimate where each word is (speech region split proportionally to word length),
 *  2. generate candidate windows around the estimate, and
 *  3. move each cut to the nearest pause and drop windows whose edges are still inside speech
 *     ([snapToPauses], [hasQuietEdges]), and
 *  4. the caller re-transcribes each candidate; a clip is only accepted if the model hears
 *     exactly the misrecognized words and nothing else ([accepts]). If no candidate passes, the
 *     audio is discarded.
 *  5. Finally the user can listen to the clip and must confirm the correction before the clip
 *     is used for training.
 *
 * Limitation: this is not forced alignment. Whisper word timestamps (DTW) are not available in
 * the keyboard's whisper.cpp revision; porting them is the recommended next step.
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

    private fun frameEnergy(audio: FloatArray): DoubleArray {
        val n = audio.size / FRAME
        return DoubleArray(n) { f ->
            var s = 0.0
            for (i in f * FRAME until (f + 1) * FRAME) s += audio[i] * audio[i]
            sqrt(s / FRAME)
        }
    }

    /** How far a cut may be moved to land in a pause. */
    private const val SNAP_RADIUS_SECONDS = 0.15

    /** A clip edge counts as quiet if its energy is below this fraction of the clip's peak. */
    private const val QUIET_EDGE_RATIO = 0.2

    /**
     * Moves each edge of [w] to the quietest 20 ms frame within [SNAP_RADIUS_SECONDS], so cuts
     * land in the pauses between words rather than in the middle of a sound.
     */
    fun snapToPauses(audio: FloatArray, w: Window): Window {
        val energy = frameEnergy(audio)
        if (energy.isEmpty()) return w
        val r = (SNAP_RADIUS_SECONDS * SAMPLE_RATE / FRAME).toInt()
        // Smooth over 5 frames (100 ms) so we pick the middle of a pause, not its edge
        val smooth = DoubleArray(energy.size) { f ->
            var sum = 0.0; var n = 0
            for (k in maxOf(0, f - 2)..minOf(energy.size - 1, f + 2)) { sum += energy[k]; n++ }
            sum / n
        }
        fun quietest(sample: Int): Int {
            val c = (sample / FRAME).coerceIn(0, energy.size - 1)
            var best = c
            for (f in maxOf(0, c - r)..minOf(energy.size - 1, c + r)) {
                // Clearly quieter wins; on near-ties prefer the frame closest to the original cut
                val quieter = smooth[f] < smooth[best] * 0.9
                val tie = !quieter && smooth[f] <= smooth[best] * 1.1
                if (quieter || (tie && kotlin.math.abs(f - c) < kotlin.math.abs(best - c))) best = f
            }
            return best
        }
        val s = quietest(w.start) * FRAME
        val e = minOf(audio.size, (quietest(w.end) + 1) * FRAME)
        return if (e - s >= SAMPLE_RATE / 5) Window(s, e) else w
    }

    /**
     * Acoustic boundary check: both edges of the clip must be quiet relative to the speech
     * inside it. Rejects clips that would start or end in the middle of a word.
     */
    fun hasQuietEdges(audio: FloatArray, w: Window): Boolean {
        val clip = audio.copyOfRange(w.start, w.end)
        val energy = frameEnergy(clip)
        if (energy.size < 4) return false
        val peak = energy.max()
        if (peak < 1e-4) return false
        val edge = 2 // 40 ms at each end
        val head = energy.take(edge).average()
        val tail = energy.takeLast(edge).average()
        return head < peak * QUIET_EDGE_RATIO && tail < peak * QUIET_EDGE_RATIO
    }

    /** First and last sample of detected speech (energy based), or null if silent. */
    fun speechRegion(audio: FloatArray): Window? {
        if (audio.size < FRAME) return null
        val energy = frameEnergy(audio)
        val n = energy.size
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
            if (e - s < SAMPLE_RATE / 5) continue
            // Cut in pauses, and skip windows that would still cut through speech
            val snapped = snapToPauses(audio, Window(s, e))
            if (snapped.length <= max && hasQuietEdges(audio, snapped)) out.add(snapped)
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
