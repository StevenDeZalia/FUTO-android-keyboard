package org.futo.voiceinput.shared.personalization

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.sin

class ClipLocatorTest {
    private val sr = ClipLocator.SAMPLE_RATE
    private val words = listOf("meet", "me", "at", "few", "toe")

    /** Synthetic "speech": one tone burst per word, with gaps and a little noise. */
    private fun synth(): Pair<FloatArray, List<IntRange>> {
        val durs = listOf(0.35, 0.25, 0.25, 0.35, 0.35)
        val audio = FloatArray(sr * 4)
        val ranges = ArrayList<IntRange>()
        var t = 0.6
        for (d in durs) {
            val s = (t * sr).toInt(); val e = ((t + d) * sr).toInt()
            for (i in s until e) audio[i] = (0.3 * sin(i * 0.07)).toFloat()
            ranges.add(s until e); t += d + 0.12
        }
        for (i in audio.indices) audio[i] += ((i * 7919) % 100 - 50) / 50000f
        return audio to ranges
    }

    /** Fake recognizer: hears words mostly inside the window, garbage for partial overlap. */
    private fun fakeTranscribe(ranges: List<IntRange>, w: ClipLocator.Window): String =
        ranges.mapIndexedNotNull { k, r ->
            val ov = maxOf(0, minOf(r.last + 1, w.end) - maxOf(r.first, w.start)).toDouble() / (r.last + 1 - r.first)
            when { ov > 0.8 -> words[k]; ov > 0.2 -> "uh"; else -> null }
        }.joinToString(" ")

    @Test
    fun findsAClipContainingOnlyTheMisheardWords() {
        val (audio, ranges) = synth()
        val found = PersonalizationEngine.findCorrections("Meet me at FUTO.", "meet me at few toe").single()
        assertEquals(3, found.hypothesisStart)
        assertEquals(5, found.hypothesisEnd)

        val cands = ClipLocator.candidates(audio, words, found.hypothesisStart, found.hypothesisEnd)
        val ok = cands.firstOrNull { ClipLocator.accepts(fakeTranscribe(ranges, it), found.heard) }
        assertNotNull(ok)
        // Does not include a meaningful part of the previous word "at"
        val at = ranges[2]
        assertTrue(ok!!.start > at.last - (at.last - at.first) / 5)
    }

    @Test
    fun verificationIsStrict() {
        assertFalse(ClipLocator.accepts("at few toe", "few toe"))
        assertFalse(ClipLocator.accepts("few", "few toe"))
        assertFalse(ClipLocator.accepts("", "few toe"))
        assertTrue(ClipLocator.accepts("Few toe.", "few toe"))
    }

    @Test
    fun silenceHasNoSpeech() {
        assertNull(ClipLocator.speechRegion(FloatArray(sr)))
    }

    @Test
    fun cutsAreMovedIntoPauses() {
        val (audio, ranges) = synth()
        // A cut 60 ms inside the word "few" should move back into the pause before it
        val few = ranges[3]
        val w = ClipLocator.Window(few.first + (0.06 * sr).toInt(), ranges[4].last + 1 + (0.05 * sr).toInt())
        assertFalse(ClipLocator.hasQuietEdges(audio, w))
        val snapped = ClipLocator.snapToPauses(audio, w)
        assertTrue(snapped.start <= few.first)
        assertTrue(snapped.start > ranges[2].last)
        assertTrue(ClipLocator.hasQuietEdges(audio, snapped))
    }

    @Test
    fun everyCandidateHasQuietEdges() {
        val (audio, _) = synth()
        val cands = ClipLocator.candidates(audio, words, 3, 5)
        assertTrue(cands.isNotEmpty())
        assertTrue(cands.all { ClipLocator.hasQuietEdges(audio, it) })
    }
}
