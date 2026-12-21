package org.futo.voiceinput.shared.personalization

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ProfileBackupTest {
    private fun sample(id: String, ref: String, raw: String, audio: String? = "$id.wav") =
        TrainingSample(id, ref, raw, raw, audio, 0L)

    private fun trained(vararg s: TrainingSample): VoiceProfile {
        var p = VoiceProfile()
        s.forEach { p = PersonalizationEngine.learn(p, it) }
        return p
    }

    @Test
    fun onlyExpectedEntriesAreAccepted() {
        assertTrue(ProfileBackup.classify("profile.json") is ProfileBackup.Entry.Profile)
        assertTrue(ProfileBackup.classify("backup-info.json") is ProfileBackup.Entry.Info)
        assertEquals(ProfileBackup.Entry.Audio("s1734.wav"), ProfileBackup.classify("audio/s1734.wav"))
        assertEquals(ProfileBackup.Entry.Audio("k1734_0.wav"), ProfileBackup.classify("audio\\k1734_0.wav"))
        // Path tricks and anything unexpected are ignored
        listOf("../profile.json", "audio/../../evil.wav", "/abs/audio/x.wav", "audio/sub/x.wav",
            "audio/x.wav.exe", "audio/.wav", "metadata.csv", "shared_prefs/x.xml", "audio/a b.wav"
        ).forEach { assertNull(it, ProfileBackup.classify(it)) }
    }

    @Test
    fun wavHeaderCheck() {
        assertTrue(ProfileBackup.looksLikeWav("RIFF\u0000\u0000\u0000\u0000WAVEfmt ".toByteArray(Charsets.ISO_8859_1)))
        assertFalse(ProfileBackup.looksLikeWav("PK\u0003\u0004 not a wav".toByteArray(Charsets.ISO_8859_1)))
    }

    @Test
    fun restoringToAResetPhoneGivesTheSameLearnedProfile() {
        var original = trained(
            sample("s1", "Call FUTO tomorrow", "Call few toe tomorrow"),
            sample("s2", "FUTO makes a keyboard", "few toe makes a keyboard"))
        repeat(3) { original = PersonalizationEngine.learnFromUse(original, "Call Siobhan", "Call shiv on") }
        original = PersonalizationEngine.confirm(original, PersonalizationEngine.pendingReview(original).single())

        val restored = ProfileBackup.prepareRestored(original, setOf("s1.wav", "s2.wav"))
        assertEquals(PersonalizationEngine.activeCorrections(original).toSet(), PersonalizationEngine.activeCorrections(restored).toSet())
        assertEquals(PersonalizationEngine.stats(original), PersonalizationEngine.stats(restored))
        assertEquals("I like FUTO and Siobhan",
            PersonalizationEngine.applyCorrections("I like few toe and shiv on", PersonalizationEngine.activeCorrections(restored)))
    }

    @Test
    fun missingAudioKeepsTheSampleForLearning() {
        val p = trained(sample("s1", "Call FUTO", "Call few toe"), sample("s2", "FUTO rocks", "few toe rocks"))
        val restored = ProfileBackup.prepareRestored(p, setOf("s1.wav"))
        assertEquals(2, restored.samples.size)
        assertNull(restored.samples.single { it.id == "s2" }.audioFile)
        assertEquals(1, PersonalizationEngine.activeCorrections(restored).size)
    }

    @Test
    fun mergingTwoPhonesCombinesWithoutDoubleCounting() {
        val shared = sample("s1", "Call FUTO", "Call few toe")
        var phoneA = trained(shared)
        var phoneB = trained(shared, sample("s2", "FUTO rocks", "few toe rocks"))
        phoneA = PersonalizationEngine.learnFromUse(phoneA, "Call Siobhan", "Call shiv on")
        phoneB = PersonalizationEngine.learnFromUse(phoneB, "Call Siobhan", "Call shiv on")
        phoneB = PersonalizationEngine.confirm(phoneB, PersonalizationEngine.pendingReview(phoneB).single())

        val merged = ProfileBackup.merge(phoneA, phoneB)
        assertEquals(listOf("s1", "s2"), merged.samples.map { it.id })               // s1 not duplicated
        assertEquals(2, merged.corrections.single { it.heard == "few toe" }.count)  // recomputed, not 1+2
        val siobhan = merged.corrections.single { it.heard == "shiv on" }
        assertEquals(2, siobhan.useCount)                                            // everyday evidence adds up
        assertTrue(siobhan.confirmed)                                                // confirmed on one phone
        assertEquals(2, merged.editsLearned)
    }

    @Test
    fun mergeKeepsRejectionsAndDisabledCorrections() {
        var a = PersonalizationEngine.learnFromUse(VoiceProfile(), "Call Siobhan", "Call shiv on")
        a = PersonalizationEngine.reject(a, PersonalizationEngine.pendingReview(a).single()).first
        val b = PersonalizationEngine.learnFromUse(VoiceProfile(), "Call Siobhan", "Call shiv on")
        assertTrue(ProfileBackup.merge(a, b).corrections.isEmpty())   // rejected on phone A wins

        var c = trained(sample("s1", "Call FUTO", "Call few toe"), sample("s2", "FUTO rocks", "few toe rocks"))
        c = c.copy(corrections = c.corrections.map { it.copy(enabled = false) })
        val d = trained(sample("s3", "Hi FUTO", "Hi few toe"))
        assertFalse(ProfileBackup.merge(d, c).corrections.single().enabled)
    }
}
