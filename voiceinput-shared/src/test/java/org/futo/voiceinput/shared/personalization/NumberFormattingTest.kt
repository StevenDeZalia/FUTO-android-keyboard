package org.futo.voiceinput.shared.personalization

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class NumberFormattingTest {
    private fun w(s: String) = PersonalizationEngine.normalizeWords(s)
    private fun same(a: String, b: String) = NumberFormatting.sameNumber(w(a), w(b))

    @Test
    fun spokenNumbersMatchTheirDigits() {
        assertTrue(same("three thirty", "330"))
        assertTrue(same("three thirty", "3:30"))
        assertTrue(same("twenty", "20"))
        assertTrue(same("fourteen", "14"))
        assertTrue(same("four, eight, six, zero", "4860"))
        assertTrue(same("four eight six zero", "4-8-6-0"))
        assertTrue(same("forty five dollars and ninety nine cents", "$45.99"))
        assertTrue(same("Fifth", "5th"))
        assertTrue(same("one hundred and five", "105"))
        assertTrue(same("two thousand twenty six", "2026"))
        assertTrue(same("four oh one", "401"))
    }

    @Test
    fun differentNumbersOrWordsAreNotTheSame() {
        assertFalse(same("three forty", "330"))
        assertFalse(same("fifteen", "fifty"))       // a real mishearing between two spoken numbers
        assertFalse(same("three thirty pm sharp", "330"))
        assertFalse(same("tree", "3"))
        assertNull(NumberFormatting.digitsOf(w("call me")))
    }

    @Test
    fun accuracyIgnoresNumberFormatting() {
        val a = PersonalizationEngine.align(
            "Can you send me the address before three thirty this afternoon?",
            "Can you send me the address before 330 this afternoon?")
        assertEquals(0.0, a.wordErrorRate, 1e-9)
        assertTrue(a.errors.isEmpty())

        val b = PersonalizationEngine.align(
            "The price went up to forty five dollars and ninety nine cents.",
            "The price went up to $45.99.")
        assertEquals(0.0, b.wordErrorRate, 1e-9)
    }

    @Test
    fun numberFormattingIsNeverLearned() {
        var p = VoiceProfile()
        repeat(3) { i ->
            p = PersonalizationEngine.learn(p, TrainingSample("s$i",
                "Let's meet at three thirty today", "Let's meet at 330 today", "", null, 0))
            p = PersonalizationEngine.learnFromUse(p, "Gate fourteen", "Gate 14")
        }
        assertTrue(p.corrections.isEmpty())
        assertTrue(PersonalizationEngine.glossaryTerms(p).isEmpty())
    }

    @Test
    fun oldNumberCorrectionsAreRemovedOnRebuild() {
        // What an older version learned for the user
        val old = VoiceProfile(
            corrections = listOf(
                Correction("330", "three Thirty", count = 2),
                Correction("20", "twenty", count = 0, useCount = 3),
                Correction("shiv on", "Siobhan", count = 0, useCount = 2, confirmed = true)
            ),
            vocabulary = listOf("three Thirty", "twenty", "Siobhan"),
            samples = listOf(TrainingSample("s1", "before three thirty", "before 330", "", null, 0))
        )
        val rebuilt = PersonalizationEngine.rebuild(old)
        assertEquals(listOf("shiv on"), rebuilt.corrections.map { it.heard })
        assertEquals(listOf("Siobhan"), PersonalizationEngine.glossaryTerms(rebuilt))
        assertEquals(0.0, PersonalizationEngine.stats(rebuilt).baselineWer, 1e-9)
    }

    @Test
    fun timesWithAmPmAttachedOrDottedMatchSpokenTimes() {
        val ref = "Can you send me the address before three thirty this afternoon?"
        for (h in listOf("3:30pm", "3.30pm", "3:30 p.m.", "3:30 PM", "3:30PM", "330", "3:30")) {
            val a = PersonalizationEngine.align(ref, "Can you send me the address before $h this afternoon?")
            assertTrue("$h: ${a.errors}", a.errors.isEmpty())
        }
        // a different time is still an error
        assertTrue(PersonalizationEngine.align(ref, "Can you send me the address before 3:40pm this afternoon?").errors.isNotEmpty())
        // a lone "a" is still an ordinary word, not part of a number
        assertTrue(PersonalizationEngine.align("three a day", "3 a day").errors.isEmpty())
        assertTrue(PersonalizationEngine.align("a cat", "a bat").errors.isNotEmpty())
    }
}
