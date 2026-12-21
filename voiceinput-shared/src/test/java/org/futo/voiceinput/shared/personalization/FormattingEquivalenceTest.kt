package org.futo.voiceinput.shared.personalization

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class FormattingEquivalenceTest {
    private fun w(s: String) = PersonalizationEngine.normalizeWords(s)
    private fun same(a: String, b: String) = FormattingEquivalence.equivalent(w(a), w(b))

    @Test
    fun writingStyleDifferencesAreEquivalent() {
        assertTrue(same("they're", "they are"))
        assertTrue(same("They’re", "they are"))          // curly apostrophe
        assertTrue(same("can't", "cannot"))
        assertTrue(same("can't", "can not"))
        assertTrue(same("I'm", "I am"))
        assertTrue(same("won't", "will not"))
        assertTrue(same("we've", "we have"))
        assertTrue(same("it's", "it is"))
        assertTrue(same("ship yard", "shipyard"))
        assertTrue(same("every day", "everyday"))
        assertTrue(same("all right", "alright"))
        assertTrue(same("okay", "OK"))
        assertTrue(same("three thirty", "330"))          // numbers still handled
    }

    @Test
    fun realDifferencesAreNotEquivalent() {
        assertFalse(same("they're", "there"))
        assertFalse(same("can", "can't"))
        assertFalse(same("John's", "John is"))            // possessive is not expanded
        assertFalse(same("bed", "bad"))
        assertFalse(same("ship yard", "shipyards"))
    }

    @Test
    fun screenshotSentencesScorePerfect() {
        // From the user's training list: these were recognised correctly
        val cases = listOf(
            "Their car is parked over there, and they're running late." to
                "Their car is parked over there and they are running late.",
            "She sells fresh fish at the market near the ship yard." to
                "She sells fresh fish at the market near the shipyard.",
            "Can you send me the address before three thirty this afternoon?" to
                "Can you send me the address before 330 this afternoon?"
        )
        for ((ref, raw) in cases) {
            assertEquals(ref, 0.0, PersonalizationEngine.align(ref, raw).wordErrorRate, 1e-9)
        }
    }

    @Test
    fun styleDifferencesAreNeverLearned() {
        var p = VoiceProfile()
        repeat(3) { i ->
            p = PersonalizationEngine.learn(p, TrainingSample("s$i",
                "they're near the ship yard", "they are near the shipyard", "", null, 0))
            p = PersonalizationEngine.learnFromUse(p, "I can't go", "I cannot go")
        }
        assertTrue(p.corrections.isEmpty())
    }

    @Test
    fun realErrorNextToAContractionIsStillCounted() {
        val a = PersonalizationEngine.align("they're running late", "they are running light")
        assertEquals(1, a.errors.size)
        assertEquals(listOf("late"), a.errors.single().referenceWords)
    }
}
