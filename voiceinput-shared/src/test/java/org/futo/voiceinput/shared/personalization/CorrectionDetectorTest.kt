package org.futo.voiceinput.shared.personalization

import org.futo.voiceinput.shared.personalization.CorrectionDetector.Outcome
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class CorrectionDetectorTest {
    @Test
    fun unchangedDictationIsConfirmed() {
        assertTrue(CorrectionDetector.detect("Hi Sam. ", "Meet me at few toe.", "Hi Sam. Meet me at few toe.") is Outcome.Confirmed)
    }

    @Test
    fun smallFixIsDetectedEvenWithTextTypedAfterwards() {
        val r = CorrectionDetector.detect("Hi Sam. ", "Meet me at few toe.", "Hi Sam. Meet me at FUTO. See you soon!")
        assertTrue(r is Outcome.Corrected)
        assertEquals("Meet me at FUTO.", (r as Outcome.Corrected).corrected)
    }

    @Test
    fun correctionAtStartOfField() {
        val r = CorrectionDetector.detect("", "I went to bad early", "I went to bed early")
        assertEquals("I went to bed early", (r as Outcome.Corrected).corrected)
    }

    @Test
    fun rewritesAndDeletionsAreIgnored() {
        assertTrue(CorrectionDetector.detect("", "the cat sat on the mat", "Completely different sentence here now ok") is Outcome.Unusable)
        assertTrue(CorrectionDetector.detect("Hello ", "the cat sat", "Something else") is Outcome.Unusable)
    }
}
