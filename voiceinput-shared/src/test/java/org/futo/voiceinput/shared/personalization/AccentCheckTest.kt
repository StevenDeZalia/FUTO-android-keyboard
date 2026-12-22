package org.futo.voiceinput.shared.personalization

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class AccentCheckTest {
    @Test
    fun catalogueWordsAreUniqueSoEverySentenceScoresUnambiguously() {
        val words = AccentCheck.contrasts.flatMap { c -> c.pairs.flatMap { listOf(it.a, it.b) } }
        assertEquals(words.size, words.toSet().size)
    }

    @Test
    fun aSessionIsFortyRecordingsWithPairsKeptApart() {
        val items = AccentCheck.items(0)
        assertEquals(40, items.size)
        assertEquals(items.size, items.map { it.target }.toSet().size)            // each word once
        assertEquals(10, items.map { it.contrast.id }.toSet().size)               // every contrast
        for (i in 1 until items.size) {
            assertFalse("partners adjacent at $i", items[i].target == items[i - 1].partner)
            assertFalse("same contrast twice in a row at $i", items[i].contrast == items[i - 1].contrast)
        }
        val byWord = items.associateBy { it.target }
        items.forEach { assertTrue("partner of ${it.target} missing", it.partner in byWord) } // both sides recorded
    }

    @Test
    fun retakesUseDifferentWords() {
        val first = AccentCheck.items(0).map { it.target }.toSet()
        val second = AccentCheck.items(1).map { it.target }.toSet()
        assertTrue(first.intersect(second).isEmpty())
        assertEquals(first, AccentCheck.items(2).map { it.target }.toSet())    // wraps around
    }

    @Test
    fun scoringRecognisesConfusionsWithThePartner() {
        val vest = AccentCheck.items(0).first { it.target == "vest" }
        val (item, miss) = AccentCheck.score(vest.sentence, vest.sentence.replace("vest", "west"))!!
        assertEquals("v-w", item.contrast.id)
        assertNotNull(miss)
        assertTrue(miss!!.confusedWithPartner)

        val (_, other) = AccentCheck.score(vest.sentence, vest.sentence.replace("vest", "best"))!!
        assertFalse(other!!.confusedWithPartner)

        val (_, none) = AccentCheck.score(vest.sentence, vest.sentence.uppercase())!!   // case/punctuation only
        assertNull(none)
        assertNull(AccentCheck.score("Call Siobhan today", "Call Siobhan today"))      // not an accent sentence
    }

    private fun record(session: String, ts: Long, heardAs: Map<String, String>): List<TrainingSample> =
        AccentCheck.items(0).mapIndexed { i, it ->
            val raw = heardAs[it.target]?.let { h -> it.sentence.replace(it.target, h) } ?: it.sentence
            TrainingSample("$session-$i", it.sentence, raw, raw, null, ts + i, session = session)
        }

    @Test
    fun reportUsesLatestSessionWorstFirst() {
        val old = record("accent-1", 0, mapOf("long" to "wrong", "lock" to "rock"))
        val new = record("accent-2", 1000, mapOf("vest" to "west", "vent" to "went", "thin" to "ten", "west" to "vest", "ship" to "sheep"))
        val report = AccentCheck.latestReport(VoiceProfile(samples = old + new))!!
        assertEquals("accent-2", report.session)
        assertEquals(40, report.recordings)
        assertEquals("v-w", report.results.first().contrast.id)
        assertEquals(3, report.results.first().misheard)
        assertEquals(4, report.results.first().tested)          // 2 pairs x 2 words per session
        assertEquals(listOf("v-w", "i-ee"), report.problems.map { it.contrast.id })
        assertTrue(report.results.single { it.contrast.id == "l-r" }.misheard == 0)  // old session ignored
        // "thin" heard as "ten" isn't the th / t partner ("tin"), so it doesn't count against th / t
        assertEquals(0, report.results.single { it.contrast.id == "th-t" }.misheard)
        assertEquals(listOf("thin"), report.otherMisses.map { it.target })
        assertEquals(2, AccentCheck.sessionsDone(VoiceProfile(samples = old + new)))
    }

    @Test
    fun noReportWithoutAnAccentSession() {
        assertNull(AccentCheck.latestReport(VoiceProfile()))
    }

    @Test
    fun accentRecordingsNeverBecomeCorrections() {
        var p = VoiceProfile()
        repeat(3) { n ->
            record("accent-$n", n * 1000L, mapOf("vest" to "west", "pig" to "big")).forEach { p = PersonalizationEngine.learn(p, it) }
        }
        assertTrue(p.corrections.isEmpty())
        assertTrue(PersonalizationEngine.activeCorrections(p).isEmpty())
        assertTrue(PracticePlanner.weakWords(p).isEmpty())
        assertEquals(120, p.samples.size)                                   // still kept for the report
        assertEquals(p.corrections, PersonalizationEngine.rebuild(p).corrections)
    }

    @Test
    fun noWordHasACommonSoundAlikeSpelling() {
        val homophones = setOf("pear", "pair", "bear", "bare", "right", "write", "sell", "cell", "hear", "here",
            "ate", "eight", "wine", "whine", "hour", "our", "knight", "night", "know", "no", "two", "too", "to",
            "for", "four", "fill", "phil", "sea", "see", "be", "bee", "buy", "by", "won", "one", "rain", "reign", "made", "maid")
        val words = AccentCheck.contrasts.flatMap { c -> c.pairs.flatMap { listOf(it.a, it.b) } }
        assertTrue(words.filter { it in homophones }.toString(), words.none { it in homophones })
    }
}
