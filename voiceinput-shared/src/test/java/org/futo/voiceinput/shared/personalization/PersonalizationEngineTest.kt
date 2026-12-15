package org.futo.voiceinput.shared.personalization

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class PersonalizationEngineTest {
    private val e = PersonalizationEngine

    private fun sample(id: Int, ref: String, raw: String) =
        TrainingSample("s$id", ref, raw, raw, null, 0L)

    private fun train(p: VoiceProfile, vararg pairs: Pair<String, String>): VoiceProfile {
        var q = p
        pairs.forEachIndexed { i, (ref, raw) -> q = e.learn(q, sample(i + q.samples.size, ref, raw)) }
        return q
    }

    @Test
    fun alignmentFindsErrorSpans() {
        val a = e.align("I took the dog to Siobhan's house", "I took the dog to shiv on's house")
        assertEquals(1, a.errors.size)
        assertEquals(listOf("siobhan's"), a.errors[0].referenceWords)
        assertEquals(listOf("shiv", "on's"), a.errors[0].hypothesisWords)
        assertEquals(2.0 / 7.0, a.wordErrorRate, 1e-9)
    }

    // ---- change of mind vs. mishearing ----

    @Test
    fun soundsAlikeAcceptsMishearings() {
        assertTrue(e.soundsAlike("few toe", "FUTO"))
        assertTrue(e.soundsAlike("shiv on", "Siobhan"))
        assertTrue(e.soundsAlike("bad", "bed"))
        assertTrue(e.soundsAlike("whether", "weather"))
        assertTrue(e.soundsAlike("cash mere", "Kashmir"))
        assertTrue(e.soundsAlike("vine", "wine"))
        assertTrue(e.soundsAlike("tree", "three"))
        assertTrue(e.soundsAlike("4", "four"))
    }

    @Test
    fun soundsAlikeRejectsChangesOfMind() {
        assertFalse(e.soundsAlike("Tuesday", "Wednesday"))
        assertFalse(e.soundsAlike("dog", "cat"))
        assertFalse(e.soundsAlike("Friday", "Saturday"))
        assertFalse(e.soundsAlike("yes", "no"))
        assertFalse(e.soundsAlike("pizza", "sushi"))
        assertFalse(e.soundsAlike("love", "like"))
    }

    @Test
    fun changeOfMindIsNotLearned() {
        val p = e.learnFromUse(VoiceProfile(), "Let's meet on Wednesday", "Let's meet on Tuesday")
        assertTrue(p.corrections.isEmpty())
        val t = train(VoiceProfile(), "I like sushi" to "I like pizza")
        assertTrue(t.corrections.isEmpty())
    }

    // ---- thresholds ----

    @Test
    fun multiWordCorrectionNeedsTwoTrainingObservations() {
        var p = train(VoiceProfile(), "Please call FUTO tomorrow." to "Please call few toe tomorrow.")
        assertTrue(e.activeCorrections(p).isEmpty())
        assertTrue(e.glossaryTerms(p).contains("FUTO"))

        p = train(p, "FUTO makes a keyboard." to "Few toe makes a keyboard.")
        val active = e.activeCorrections(p)
        assertEquals(1, active.size)
        assertEquals("I love FUTO, really.", e.applyCorrections("I love few toe, really.", active))
        assertEquals("FUTO is great", e.applyCorrections("Few toe is great", active))
        assertEquals("a fewtoe thing", e.applyCorrections("a fewtoe thing", active))
    }

    @Test
    fun singleWordCorrectionNeedsThreeObservations() {
        var p = train(VoiceProfile(), "the weather is nice" to "the whether is nice", "weather report" to "whether report")
        assertTrue(e.activeCorrections(p).isEmpty())
        p = train(p, "bad weather" to "bad whether")
        assertEquals("Weather today", e.applyCorrections("Whether today", e.activeCorrections(p)))

        val stats = e.stats(p)
        assertTrue(stats.baselineWer > stats.adaptedWer)
        assertEquals(0.0, stats.adaptedWer, 1e-9)
    }

    @Test
    fun correctionSuppressedWhenUserGenuinelySaysTheWord() {
        var q = train(VoiceProfile(),
            "I went to bed early" to "I went to bad early",
            "the bed is soft" to "the bad is soft",
            "make the bed" to "make the bad")
        assertTrue(e.activeCorrections(q).any { it.heard == "bad" })

        // Misheard 3 times, genuinely said 2 times: 3 is not more than 2x2, so not applied
        q = train(q, "that was a bad idea" to "that was a bad idea", "not bad at all" to "not bad at all")
        assertTrue(e.activeCorrections(q).none { it.heard == "bad" })
    }

    // ---- everyday use: privacy and review ----

    @Test
    fun everydayUseStoresOnlyWordPairsNotMessages() {
        var p = VoiceProfile()
        p = e.learnFromUse(p, "Hey, tell Siobhan I'll be late tonight", "Hey, tell shiv on I'll be late tonight")
        p = e.learnFromUse(p, "Siobhan said the meeting moved", "Shiv on said the meeting moved")

        assertTrue(p.samples.isEmpty())
        assertEquals(2, p.editsLearned)
        val c = p.corrections.single()
        assertEquals("shiv on", c.heard)
        assertEquals("Siobhan", c.intended)
        assertEquals(2, c.useCount)
        val stored = (p.vocabulary + p.corrections.flatMap { listOf(it.heard, it.intended) } + p.saidCounts.keys)
            .joinToString(" ").lowercase()
        listOf("late", "tonight", "meeting", "moved", "tell").forEach { assertFalse(stored.contains(it)) }
    }

    @Test
    fun everydayCorrectionsOnlyApplyAfterConfirmation() {
        var p = VoiceProfile()
        repeat(5) { p = e.learnFromUse(p, "Call Siobhan", "Call shiv on") }
        // Not applied automatically: the edits might have been a change of mind
        assertTrue(e.activeCorrections(p).isEmpty())
        // ...but still used as soft, context-aware decoder bias
        assertTrue(e.glossaryTerms(p).contains("Siobhan"))

        val pending = e.pendingReview(p).single()
        p = e.confirm(p, pending)
        assertTrue(e.pendingReview(p).isEmpty())
        assertEquals("Call Siobhan", e.applyCorrections("Call shiv on", e.activeCorrections(p)))
    }

    @Test
    fun rejectedCorrectionsAreForgottenAndNeverRelearned() {
        var p = VoiceProfile()
        p = e.learnFromUse(p, "Call Siobhan", "Call shiv on")
        p = p.copy(samples = listOf(TrainingSample("k1", "Siobhan", "shiv on", "shiv on", "k1.wav", 0, TrainingSample.SOURCE_CLIP, approved = false)))
        val (rejected, clipsToDelete) = e.reject(p, e.pendingReview(p).single())
        assertEquals(1, clipsToDelete.size)
        assertTrue(rejected.corrections.isEmpty())
        assertTrue(rejected.samples.isEmpty())

        val again = e.learnFromUse(rejected, "Call Siobhan", "Call shiv on")
        assertTrue(again.corrections.isEmpty())
        assertTrue(e.glossaryTerms(again).isEmpty())
    }

    @Test
    fun confirmingApprovesMatchingClips() {
        var p = e.learnFromUse(VoiceProfile(), "Call Siobhan", "Call shiv on")
        p = p.copy(samples = listOf(TrainingSample("k1", "Siobhan", "shiv on", "shiv on", "k1.wav", 0, TrainingSample.SOURCE_CLIP, approved = false)))
        p = e.confirm(p, e.pendingReview(p).single())
        assertTrue(p.samples.single().approved)
    }

    @Test
    fun everydayUseSuppressesCorrectionsForRealWords() {
        var p = VoiceProfile()
        repeat(3) { p = e.learnFromUse(p, "I went to bed", "I went to bad") }
        p = e.confirm(p, e.pendingReview(p).single())
        assertTrue(e.activeCorrections(p).any { it.heard == "bad" })
        p = e.learnFromUse(p, "that was bad", "that was bad")
        p = e.learnFromUse(p, "not bad", "not bad")
        assertTrue(e.activeCorrections(p).none { it.heard == "bad" })
        assertEquals(setOf("bad"), p.saidCounts.keys)
    }

    // ---- rebuild / misc ----

    @Test
    fun rebuildKeepsUserDecisions() {
        var p = e.learnFromUse(VoiceProfile(), "Call Siobhan", "Call shiv on")
        p = e.confirm(p, e.pendingReview(p).single())
        p = train(p, "the weather is nice" to "the whether is nice")
        p = p.copy(corrections = p.corrections.map { if (it.heard == "whether") it.copy(enabled = false) else it }
                + Correction("cash mere", "Kashmir", 0, manual = true))

        val rebuilt = e.rebuild(p)
        val siobhan = rebuilt.corrections.single { it.heard == "shiv on" }
        assertTrue(siobhan.confirmed)
        assertEquals(1, siobhan.useCount)
        assertFalse(rebuilt.corrections.single { it.heard == "whether" }.enabled)
        assertEquals("I visited Kashmir.", e.applyCorrections("I visited cash mere.", e.activeCorrections(rebuilt)))
    }

    @Test
    fun compoundingDifferencesAreIgnored() {
        assertTrue(e.learn(VoiceProfile(), sample(9, "every day", "everyday")).corrections.isEmpty())
        assertEquals(listOf("don't", "stop"), e.normalizeWords("Don’t stop"))
    }
}
