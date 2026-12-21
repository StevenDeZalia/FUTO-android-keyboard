package org.futo.voiceinput.shared.personalization

/**
 * Detects how the user edited a dictated transcript after it was inserted, so that everyday use
 * keeps improving the voice profile ("what you said" -> "what it heard" -> "what you fixed").
 *
 * Pure Kotlin so it can be unit tested.
 */
object CorrectionDetector {
    /** Above this word error rate the user probably rewrote the text rather than fixing it. */
    const val MAX_EDIT_RATIO = 0.5

    sealed class Outcome {
        /** The dictated text is still there unchanged: the transcript was right. */
        data class Confirmed(val text: String) : Outcome()
        /** The user made small fixes: [corrected] is what they actually meant. */
        data class Corrected(val corrected: String) : Outcome()
        /** Text was deleted, rewritten or can't be located; nothing to learn. */
        object Unusable : Outcome()
    }

    private fun charDistance(a: String, b: String): Int {
        var prev = IntArray(b.length + 1) { it }
        for (i in 1..a.length) {
            val cur = IntArray(b.length + 1)
            cur[0] = i
            for (j in 1..b.length) {
                cur[j] = minOf(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + if (a[i - 1] == b[j - 1]) 0 else 1)
            }
            prev = cur
        }
        return prev[b.length]
    }

    /**
     * @param anchor text that was immediately before the cursor when the dictation was inserted
     * @param transcript the inserted dictation
     * @param currentText the full text of the field now
     */
    fun detect(anchor: String, transcript: String, currentText: String): Outcome {
        val t = transcript.trim()
        if (t.isEmpty()) return Outcome.Unusable

        // 1. Locate where the dictation started using the text that preceded it.
        val anchorTail = anchor.takeLast(40)
        val start = if (anchorTail.isBlank()) {
            0
        } else {
            val idx = currentText.lastIndexOf(anchorTail)
            if (idx < 0) return Outcome.Unusable
            idx + anchorTail.length
        }
        val after = currentText.substring(start)

        // Fast path: unchanged
        if (after.trimStart().startsWith(t)) return Outcome.Confirmed(t)

        // 2. Choose the end of the region that best matches the transcript (the user may have
        //    typed more text after the dictation).
        val transcriptWords = PersonalizationEngine.normalizeWords(t)
        val wordMatches = Regex("\\S+").findAll(after).toList()
        if (wordMatches.isEmpty()) return Outcome.Unusable

        val maxWords = minOf(wordMatches.size, transcriptWords.size * 2 + 3)
        val transcriptChars = transcriptWords.joinToString("")
        var bestEnd = -1
        var bestScore = Pair(Int.MAX_VALUE, Int.MAX_VALUE)
        for (n in 1..maxWords) {
            val candidate = after.substring(0, wordMatches[n - 1].range.last + 1)
            val a = PersonalizationEngine.align(t, candidate)
            // Primary: fewest word edits. Tie-break: closest spelling, which tells apart
            // "at FUTO" (a fix of "at few toe") from "at" or "at FUTO see" (extra typing).
            val score = Pair(
                a.substitutions + a.deletions + a.insertions,
                charDistance(transcriptChars, PersonalizationEngine.normalizeWords(candidate).joinToString(""))
            )
            if (score.first < bestScore.first ||
                (score.first == bestScore.first && score.second < bestScore.second)) {
                bestScore = score
                bestEnd = wordMatches[n - 1].range.last + 1
            }
        }
        if (bestEnd < 0) return Outcome.Unusable

        val region = after.substring(0, bestEnd).trim()
        // The alignment is transcript-vs-region; the user's version is the reference.
        val wer = PersonalizationEngine.align(region, t).wordErrorRate
        return when {
            wer == 0.0 -> Outcome.Confirmed(region)
            wer <= MAX_EDIT_RATIO -> Outcome.Corrected(region)
            else -> Outcome.Unusable
        }
    }
}
