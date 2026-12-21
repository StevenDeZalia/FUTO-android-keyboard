package org.futo.voiceinput.shared.personalization

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class PracticePlannerTest {
    private fun learn(p: VoiceProfile, id: String, ref: String, raw: String) =
        PersonalizationEngine.learn(p, TrainingSample(id, ref, raw, raw, null, 0L))

    @Test
    fun picksWordsSeenButNotYetFixed() {
        var p = learn(VoiceProfile(), "1", "Call Siobhan today", "Call shiv on today") // phrase, seen once
        p = learn(p, "2", "the weather is nice", "the whether is nice")             // single word, seen once
        p = learn(p, "3", "Call FUTO", "Call few toe")
        p = learn(p, "4", "FUTO rocks", "few toe rocks")                             // already active

        val weak = PracticePlanner.weakWords(p)
        assertEquals(setOf("Siobhan", "weather"), weak.map { it.intended }.toSet())
        assertEquals(1, weak.single { it.intended == "Siobhan" }.recordingsNeeded)   // phrase needs 2, has 1
        assertEquals(2, weak.single { it.intended == "weather" }.recordingsNeeded)   // single word needs 3, has 1
    }

    @Test
    fun promptsAreInterleavedAndContainTheWord() {
        val words = listOf(WeakWord("Siobhan", "shiv on", 1, 2), WeakWord("weather", "whether", 1, 3))
        val prompts = PracticePlanner.prompts(words)
        assertEquals(5, prompts.size)
        assertEquals(2, prompts.count { it.contains("Siobhan") })
        assertEquals(3, prompts.count { it.contains("weather") })
        for (i in 1 until prompts.size) {
            assertTrue(prompts[i] != prompts[i - 1])
            val sameWord = listOf("Siobhan", "weather").any { prompts[i].contains(it) && prompts[i - 1].contains(it) }
            if (i < 4) assertTrue("same word twice in a row at $i", !sameWord)
        }
    }

    @Test
    fun practiceRecordingsActivateTheCorrection() {
        var p = learn(VoiceProfile(), "1", "Call Siobhan today", "Call shiv on today")
        val prompts = PracticePlanner.prompts(PracticePlanner.weakWords(p))
        // The model mishears it again in every practice recording
        prompts.forEachIndexed { i, ref -> p = learn(p, "p$i", ref, ref.replace("Siobhan", "shiv on")) }
        assertEquals("Call Siobhan", PersonalizationEngine.applyCorrections("Call shiv on", PersonalizationEngine.activeCorrections(p)))
        assertTrue(PracticePlanner.weakWords(p).isEmpty())
    }

    @Test
    fun nothingToPractiseWhenEverythingIsFixedOrRejected() {
        var p = learn(VoiceProfile(), "1", "Call FUTO", "Call few toe")
        p = learn(p, "2", "FUTO rocks", "few toe rocks")
        assertTrue(PracticePlanner.weakWords(p).isEmpty())
        assertTrue(PracticePlanner.prompts(emptyList()).isEmpty())
    }
}
