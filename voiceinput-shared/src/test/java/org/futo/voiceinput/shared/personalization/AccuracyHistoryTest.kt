package org.futo.voiceinput.shared.personalization

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class AccuracyHistoryTest {
    private fun s(i: Int, ref: String, raw: String, personalized: String = raw, source: String = TrainingSample.SOURCE_TRAINING) =
        TrainingSample("s$i", ref, raw, personalized, null, timestamp = i.toLong(), source = source)

    @Test
    fun groupsInRecordingOrderAndShowsImprovement() {
        val samples = (1..24).map { i ->
            // Early on the profile didn't help; later it fixes the word
            if (i <= 10) s(i, "call Siobhan now", "call shiv on now")
            else s(i, "call Siobhan now", "call shiv on now", personalized = "call Siobhan now")
        }.shuffled()
        val pts = AccuracyHistory.points(VoiceProfile(samples = samples))
        assertEquals(listOf(1 to 10, 11 to 24), pts.map { it.first to it.last })   // 4 left over: merged
        assertEquals(1.0 / 3.0, pts[0].baseAccuracy, 1e-9)   // 2 errors in 3 words
        assertEquals(1.0 / 3.0, pts[0].profileAccuracy, 1e-9)
        assertEquals(1.0, pts[1].profileAccuracy, 1e-9)
        assertTrue(pts[1].profileAccuracy > pts[1].baseAccuracy)
    }

    @Test
    fun aFullEnoughLastGroupStandsOnItsOwn() {
        val samples = (1..25).map { s(it, "hello there", "hello there") }
        assertEquals(listOf(1 to 10, 11 to 20, 21 to 25), AccuracyHistory.points(VoiceProfile(samples = samples)).map { it.first to it.last })
    }

    @Test
    fun formattingDifferencesAndClipsDontCount() {
        val samples = listOf(
            s(1, "before three thirty", "before 330"),
            s(2, "they're late", "they are late"),
            s(3, "Siobhan", "shiv on", source = TrainingSample.SOURCE_CLIP)
        )
        val pts = AccuracyHistory.points(VoiceProfile(samples = samples))
        assertEquals(1, pts.size)
        assertEquals(1.0, pts.single().baseAccuracy, 1e-9)
        assertEquals(2, pts.single().last)
    }

    @Test
    fun emptyProfileHasNoHistory() {
        assertTrue(AccuracyHistory.points(VoiceProfile()).isEmpty())
    }
}
