package org.futo.voiceinput.shared.personalization

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class PersonalizationEngineTest {
    private val e = PersonalizationEngine

    private fun sample(id: Int, ref: String, raw: String) =
        TrainingSample("s$id", ref, raw, raw, null, 0L)

    @Test
    fun alignmentFindsErrorSpans() {
        val a = e.align("I took the dog to Siobhan's house", "I took the dog to shiv on's house")
        assertEquals(1, a.errors.size)
        assertEquals(listOf("siobhan's"), a.errors[0].referenceWords)
        assertEquals(listOf("shiv", "on's"), a.errors[0].hypothesisWords)
        assertEquals(2.0 / 7.0, a.wordErrorRate, 1e-9)
    }

    @Test
    fun correctionNeedsRepeatedEvidence() {
        var p = e.learn(VoiceProfile(), sample(1, "Please call FUTO tomorrow.", "Please call few toe tomorrow."))
        assertTrue(e.activeCorrections(p).isEmpty())
        assertTrue(e.glossaryTerms(p).contains("FUTO"))

        p = e.learn(p, sample(2, "FUTO makes a keyboard.", "Few toe makes a keyboard."))
        val active = e.activeCorrections(p)
        assertEquals(1, active.size)
        assertEquals("I love FUTO, really.", e.applyCorrections("I love few toe, really.", active))
        assertEquals("FUTO is great", e.applyCorrections("Few toe is great", active))
        assertEquals("a fewtoe thing", e.applyCorrections("a fewtoe thing", active))
    }

    @Test
    fun correctionSuppressedWhenUserGenuinelySaysTheWord() {
        var q = VoiceProfile()
        q = e.learn(q, sample(3, "I went to bed early", "I went to bad early"))
        q = e.learn(q, sample(4, "the bed is soft", "the bad is soft"))
        assertTrue(e.activeCorrections(q).any { it.heard == "bad" })

        q = e.learn(q, sample(5, "that was a bad idea", "that was a bad idea"))
        q = e.learn(q, sample(6, "not bad at all", "not bad at all"))
        assertTrue(e.activeCorrections(q).none { it.heard == "bad" })
    }

    @Test
    fun replacementFollowsSentenceCase() {
        var r = VoiceProfile()
        r = e.learn(r, sample(7, "the weather is nice", "the whether is nice"))
        r = e.learn(r, sample(8, "weather report", "whether report"))
        assertEquals("Weather today", e.applyCorrections("Whether today", e.activeCorrections(r)))

        val stats = e.stats(r)
        assertTrue(stats.baselineWer > stats.adaptedWer)
        assertEquals(0.0, stats.adaptedWer, 1e-9)
    }

    @Test
    fun rebuildKeepsDisabledAndManualCorrections() {
        var r = VoiceProfile()
        r = e.learn(r, sample(7, "the weather is nice", "the whether is nice"))
        val disabled = r.copy(corrections = r.corrections.map { it.copy(enabled = false) }
                + Correction("cash mere", "Kashmir", 0, manual = true))
        val rebuilt = e.rebuild(disabled)
        assertTrue(rebuilt.corrections.filter { !it.manual }.all { !it.enabled })
        assertEquals("I visited Kashmir.", e.applyCorrections("I visited cash mere.", e.activeCorrections(rebuilt)))
    }

    @Test
    fun compoundingDifferencesAreIgnored() {
        assertTrue(e.learn(VoiceProfile(), sample(9, "every day", "everyday")).corrections.isEmpty())
        assertEquals(listOf("don't", "stop"), e.normalizeWords("Don’t stop"))
    }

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
        // No word from the messages other than the corrected pair is kept anywhere
        val stored = (p.vocabulary + p.corrections.flatMap { listOf(it.heard, it.intended) } + p.saidCounts.keys)
            .joinToString(" ").lowercase()
        listOf("late", "tonight", "meeting", "moved", "tell").forEach { assertTrue(!stored.contains(it)) }

        assertEquals("Call Siobhan", e.applyCorrections("Call shiv on", e.activeCorrections(p)))
    }

    @Test
    fun everydayUseSuppressesCorrectionsForRealWords() {
        var p = VoiceProfile()
        p = e.learnFromUse(p, "I went to bed", "I went to bad")
        p = e.learnFromUse(p, "back to bed", "back to bad")
        assertTrue(e.activeCorrections(p).any { it.heard == "bad" })
        p = e.learnFromUse(p, "that was bad", "that was bad")
        p = e.learnFromUse(p, "not bad", "not bad")
        assertTrue(e.activeCorrections(p).none { it.heard == "bad" })
        assertEquals(setOf("bad"), p.saidCounts.keys)
    }

    @Test
    fun rebuildKeepsEverydayCorrections() {
        var p = e.learnFromUse(VoiceProfile(), "Call Siobhan", "Call shiv on")
        p = e.learn(p, sample(1, "Siobhan is here", "Shiv on is here"))
        val rebuilt = e.rebuild(p.copy(samples = emptyList()))
        val c = rebuilt.corrections.single()
        assertEquals(1, c.useCount)
        assertEquals(0, c.count)
    }
}
