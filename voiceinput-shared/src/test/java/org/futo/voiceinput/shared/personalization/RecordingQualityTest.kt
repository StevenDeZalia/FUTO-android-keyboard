package org.futo.voiceinput.shared.personalization

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class RecordingQualityTest {
    private val climb = "sometimes I need to mount my climbing boots before climbing a mountain."

    private fun sample(ref: String, raw: String, personal: String = raw, ts: Long = 0, session: String = "p1") =
        TrainingSample("s$ts", ref, raw, personal, null, ts, session = session)

    @Test
    fun emptyOrMadeUpTranscriptsCountAsFailed() {
        assertTrue(PersonalizationEngine.looksFailed(climb, ". . ."))
        assertTrue(PersonalizationEngine.looksFailed(climb, "( seagulls )"))
        assertFalse(PersonalizationEngine.looksFailed(climb, "Sometimes I need to mount my boots before climbing a mountain."))
        // short phrases are never "failed": a misheard name is the point of training it
        assertFalse(PersonalizationEngine.looksFailed("DeZalia", "desire."))
        assertTrue(PersonalizationEngine.looksFailed("DeZalia", "..."))
        // numbers written as digits are not failures
        assertFalse(PersonalizationEngine.looksFailed("My phone number ends in four, eight, six, zero.", "My phone number ends in 4860."))
    }

    @Test
    fun failedRecordingsDontDragDownAccuracyOrTeachAnything() {
        var p = VoiceProfile()
        p = PersonalizationEngine.learn(p, sample("The quick brown fox jumps over the lazy dog.", "The quick brown fox jumps over the lazy dog.", ts = 1))
        p = PersonalizationEngine.learn(p, sample(climb, "( seagulls )", ts = 2))
        assertEquals(1.0, AccuracyHistory.points(p, groupSize = 10).single().baseAccuracy, 1e-9)
        assertEquals(0.0, PersonalizationEngine.stats(p).baselineWer, 1e-9)
        assertTrue(p.corrections.isEmpty())
        assertEquals(2, p.samples.size)   // still listed, so it can be deleted
    }

    @Test
    fun aWordHeardRightInRecentPracticeLeavesWeakWords() {
        var p = VoiceProfile()
        p = PersonalizationEngine.learnFromUse(p, intended = "I need to mount it", raw = "I need to mountain it")
        assertTrue(PracticePlanner.weakWords(p).any { it.intended == "mount" })
        p = PersonalizationEngine.learn(p, sample("Please write mount for me.", "Please write \"mount\" for me.", ts = 10))
        assertTrue(PracticePlanner.weakWords(p).any { it.intended == "mount" })     // once isn't enough
        p = PersonalizationEngine.learn(p, sample("I said mount clearly.", "I said Mount Clearly.", ts = 11))
        assertTrue(PracticePlanner.weakWords(p).none { it.intended == "mount" })
    }

    @Test
    fun aWordStillMisheardStaysWeak() {
        var p = VoiceProfile()
        p = PersonalizationEngine.learn(p, sample("I said DeZalia clearly.", "I said Desalia clearly.", ts = 1))
        p = PersonalizationEngine.learn(p, sample("The word I mean is DeZalia.", "The word I mean is dezalia.", ts = 2))
        p = PersonalizationEngine.learn(p, sample("Please write DeZalia for me.", "Please write Desalia for me.", ts = 3))
        assertTrue(PracticePlanner.weakWords(p).any { it.intended == "DeZalia" })
    }

    @Test
    fun hintsThatMakeAWordWorseAreDropped() {
        var p = VoiceProfile()
        p = PersonalizationEngine.learn(p, sample("I said violets clearly.", "I said violence clearly.", ts = 1))
        assertTrue("violets" in PersonalizationEngine.glossaryTerms(p))
        // with the hint, Whisper wrote "vilots" where the base model was right
        p = PersonalizationEngine.learn(p, sample("Please write violets for me.", "Please write violets for me.", "Please write vilots for me.", ts = 2))
        p = PersonalizationEngine.learn(p, sample("Can you type violets again?", "Can you type violets again?", "Can you type vilots again?", ts = 3))
        assertTrue(PersonalizationEngine.hintHurts(p, "violets"))
        assertFalse("violets" in PersonalizationEngine.glossaryTerms(p))
    }

    @Test
    fun hintsThatHelpAreKept() {
        var p = VoiceProfile()
        p = PersonalizationEngine.learn(p, sample("I said DeZalia clearly.", "I said Desalia clearly.", "I said DeZalia clearly.", ts = 1))
        p = PersonalizationEngine.learn(p, sample("The word I mean is DeZalia.", "The word I mean is desire.", "The word I mean is DeZalia.", ts = 2))
        p = PersonalizationEngine.learn(p, sample("Please write DeZalia for me.", "Please write DeZalia for me.", "Please write DeZalia for me.", ts = 3))
        assertFalse(PersonalizationEngine.hintHurts(p, "DeZalia"))
        assertTrue("DeZalia" in PersonalizationEngine.glossaryTerms(p))
    }
}
