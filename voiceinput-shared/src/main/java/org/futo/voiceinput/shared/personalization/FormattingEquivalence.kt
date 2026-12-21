package org.futo.voiceinput.shared.personalization

/**
 * Decides whether two word sequences say the same thing and differ only in how it's written:
 *  - numbers:       "three thirty" / "330", "forty five dollars" / "$45" (see [NumberFormatting])
 *  - contractions:  "they're" / "they are", "can't" / "cannot", "I'm" / "I am"
 *  - compounds:     "ship yard" / "shipyard", "every day" / "everyday", "all right" / "alright"
 *
 * Such differences are Whisper's (or the reader's) writing style, not recognition errors: they
 * must not lower the accuracy figure, and must never be learned as corrections.
 *
 * English only. Pure Kotlin so it can be unit tested.
 */
object FormattingEquivalence {
    // Contractions with an unambiguous expansion. "'s" and "'d" are only expanded for pronouns
    // and similar words, so possessives like "John's" are left alone.
    private val whole = mapOf(
        "can't" to "can not", "won't" to "will not", "shan't" to "shall not", "ain't" to "is not",
        "let's" to "let us", "i'm" to "i am", "y'all" to "you all",
        "it's" to "it is", "he's" to "he is", "she's" to "she is", "that's" to "that is",
        "what's" to "what is", "there's" to "there is", "here's" to "here is", "who's" to "who is",
        "where's" to "where is", "how's" to "how is", "when's" to "when is",
        "i'd" to "i would", "you'd" to "you would", "he'd" to "he would", "she'd" to "she would",
        "we'd" to "we would", "they'd" to "they would", "it'd" to "it would", "that'd" to "that would",
        "okay" to "ok", "o.k" to "ok", "alright" to "all right"
    )
    private val suffixes = listOf("n't" to " not", "'re" to " are", "'ve" to " have", "'ll" to " will")

    private fun expand(word: String): String {
        val w = word.lowercase().replace('’', '\'')
        whole[w]?.let { return it }
        for ((suffix, replacement) in suffixes) {
            if (w.endsWith(suffix) && w.length > suffix.length) return w.dropLast(suffix.length) + replacement
        }
        return w
    }

    /** Letters and digits only, with contractions expanded: "They're a ship yard" -> "theyareashipyard" */
    private fun canonical(words: List<String>): String =
        words.joinToString(" ") { expand(it) }.filter { it.isLetterOrDigit() }

    fun equivalent(reference: List<String>, hypothesis: List<String>): Boolean {
        if (reference.isEmpty() || hypothesis.isEmpty()) return false
        if (NumberFormatting.sameNumber(reference, hypothesis)) return true
        val a = canonical(reference)
        return a.isNotEmpty() && a == canonical(hypothesis)
    }
}
