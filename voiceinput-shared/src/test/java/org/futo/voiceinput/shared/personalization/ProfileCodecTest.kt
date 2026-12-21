package org.futo.voiceinput.shared.personalization

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ProfileCodecTest {
    private val full = VoiceProfile(
        vocabulary = listOf("FUTO", "Siobhan", "Zoë"),
        corrections = listOf(
            Correction("few toe", "FUTO", count = 2),
            Correction("shiv on", "Siobhan", count = 0, useCount = 3, confirmed = true),
            Correction("cash mere", "Kashmir", count = 0, manual = true, enabled = false)
        ),
        samples = listOf(
            TrainingSample("s1", "Call \"FUTO\" now", "Call few toe now", "Call FUTO now", "s1.wav", 1734000000000L, session = "t1"),
            TrainingSample("k1_0", "Siobhan", "shiv on", "shiv on", null, 5L, TrainingSample.SOURCE_CLIP, "clip-1", approved = false)
        ),
        saidCounts = mapOf("bad" to 2),
        editsLearned = 7,
        rejected = setOf("tuesday\u0000wednesday")
    )

    @Test
    fun roundTripKeepsEverything() {
        for (pretty in listOf(false, true)) {
            val decoded = ProfileCodec.decode(ProfileCodec.encode(full, pretty))
            assertEquals(full, decoded.profile)
            assertEquals(ProfileCodec.PROFILE_VERSION, decoded.version)
        }
    }

    @Test
    fun readsFilesWrittenByTheOrgJsonVersion() {
        // Exactly the shape the earlier org.json-based store wrote (version 2, no confirmed/session fields)
        val legacy = """{"version":2,"vocabulary":["FUTO"],"corrections":[{"heard":"few toe","intended":"FUTO","count":2,"manual":false,"enabled":true,"useCount":0}],"saidCounts":{},"editsLearned":0,"rejected":[],"samples":[{"id":"s1","reference":"Call FUTO","raw":"Call few toe","personalized":"Call few toe","audio":null,"timestamp":12,"source":"training"}]}"""
        val d = ProfileCodec.decode(legacy)
        assertEquals(2, d.version)
        assertEquals(1, d.profile.corrections.size)
        assertEquals(false, d.profile.corrections.single().confirmed)
        val s = d.profile.samples.single()
        assertNull(s.audioFile)
        assertEquals("", s.session)
        assertTrue(s.approved)
    }

    @Test
    fun toleratesMissingAndUnknownFields() {
        val d = ProfileCodec.decode("""{"samples":[{"id":"a","reference":"hi","futureField":1},{"broken":true}],"newThing":{"x":1}}""")
        assertEquals(1, d.version)
        assertEquals(1, d.profile.samples.size)
        assertEquals("", d.profile.samples.single().rawTranscript)
    }

    @Test(expected = IllegalArgumentException::class)
    fun rejectsNonProfileText() {
        ProfileCodec.decode("PK\u0003\u0004 this is a zip, not json")
    }

    @Test
    fun backupInfoIsValidJsonWithFormat() {
        val info = ProfileCodec.backupInfo(full, 99L)
        assertTrue(info.contains("\"format\": \"${ProfileBackup.FORMAT}\""))
        assertTrue(info.contains("\"recordings\": 2"))
    }
}
