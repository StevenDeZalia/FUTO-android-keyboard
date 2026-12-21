package org.futo.voiceinput.shared.personalization

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.Collections
import java.util.concurrent.CountDownLatch
import java.util.concurrent.atomic.AtomicReference
import kotlin.concurrent.thread

class ProfileRepositoryTest {
    private fun repo(persisted: AtomicReference<VoiceProfile> = AtomicReference(VoiceProfile()),
                     deleted: MutableList<String> = Collections.synchronizedList(mutableListOf())) =
        ProfileRepository(VoiceProfile(), persist = { persisted.set(it) }, deleteAudio = { deleted.add(it) })

    @Test
    fun concurrentWritersNeverLoseUpdates() {
        val persisted = AtomicReference(VoiceProfile())
        val r = repo(persisted)
        r.update { PersonalizationEngine.learnFromUse(it, "Call Siobhan", "Call shiv on") }

        val threads = 8
        val perThread = 50
        val start = CountDownLatch(1)
        val workers = (0 until threads).map {
            thread {
                start.await()
                repeat(perThread) { r.update { p -> PersonalizationEngine.learnFromUse(p, "Call Siobhan", "Call shiv on") } }
            }
        }
        // Meanwhile the "settings UI" confirms and toggles the correction
        val ui = thread {
            start.await()
            r.update { p -> PersonalizationEngine.confirm(p, PersonalizationEngine.pendingReview(p).single()) }
            repeat(20) { i -> r.update { p -> p.copy(corrections = p.corrections.map { it.copy(enabled = i % 2 == 1) }) } }
        }
        start.countDown()
        (workers + ui).forEach { it.join() }

        val c = r.current.corrections.single()
        assertEquals(1 + threads * perThread, c.useCount)
        assertEquals(1 + threads * perThread, r.current.editsLearned)
        assertTrue(c.confirmed)
        assertTrue(c.enabled)
        // What was persisted is exactly the published state
        assertEquals(r.current, persisted.get())
    }

    @Test
    fun resetInvalidatesInFlightBackgroundWork() {
        val deleted = Collections.synchronizedList(mutableListOf<String>())
        val r = repo(deleted = deleted)
        r.update { it.copy(samples = listOf(TrainingSample("a", "x", "x", "x", "a.wav", 0))) }

        val gen = r.generation          // background job starts
        r.reset()                       // user taps "Delete all training data"
        val result = r.updateIfGeneration(gen) { it.copy(editsLearned = 99) } // job finishes

        assertNull(result)
        assertEquals(VoiceProfile(), r.current)
        assertTrue(deleted.contains("a.wav"))
        assertNull(r.withGeneration(gen) { "should not run" })
    }

    @Test
    fun failedPersistLeavesStateUnchanged() {
        var fail = false
        val r = ProfileRepository(VoiceProfile(), persist = { if (fail) throw java.io.IOException("disk full") }, deleteAudio = {})
        r.update { it.copy(editsLearned = 1) }
        fail = true
        try {
            r.update { it.copy(editsLearned = 2) }
        } catch (_: java.io.IOException) {}
        assertEquals(1, r.current.editsLearned)
    }

    @Test
    fun deletingASampleRebuildsAndRemovesAudio() {
        val deleted = Collections.synchronizedList(mutableListOf<String>())
        val r = repo(deleted = deleted)
        r.update {
            var p = it
            p = PersonalizationEngine.learn(p, TrainingSample("1", "Call FUTO", "Call few toe", "", "1.wav", 0))
            p = PersonalizationEngine.learn(p, TrainingSample("2", "FUTO rocks", "few toe rocks", "", "2.wav", 0))
            p
        }
        assertEquals(2, r.current.corrections.single().count)
        r.deleteSamples { it.id == "1" }
        assertEquals(1, r.current.corrections.single().count)
        assertEquals(listOf("1.wav"), deleted.toList())
    }
}
