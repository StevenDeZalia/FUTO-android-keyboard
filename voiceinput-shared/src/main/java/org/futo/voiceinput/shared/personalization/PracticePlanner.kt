package org.futo.voiceinput.shared.personalization

/** A word or phrase voice input still gets wrong, and how many more recordings would confirm it. */
data class WeakWord(
    val intended: String,
    val heard: String,
    val seen: Int,
    val recordingsNeeded: Int
)

/**
 * Builds a short "practise weak words" session: the words voice input has misheard but not often
 * enough to fix automatically yet (e.g. "Seen once"). Each is recorded just enough times, in
 * short carrier sentences, for its correction to switch on if the mishearing repeats. If the
 * model hears the word correctly instead, that is evidence too, so nothing wrong is learned.
 *
 * Pure Kotlin so it can be unit tested.
 */
object PracticePlanner {
    const val MAX_WORDS = 8
    const val MAX_RECORDINGS_PER_WORD = 3

    private val carriers = listOf(
        "I said %s clearly.",
        "Please write %s for me.",
        "The word I mean is %s.",
        "Can you type %s again?",
        "Let me say %s once more."
    )

    fun weakWords(profile: VoiceProfile): List<WeakWord> {
        val active = PersonalizationEngine.activeCorrections(profile)
            .map { it.heard to it.intended.lowercase() }.toSet()
        return profile.corrections
            .asSequence()
            .filter { !it.manual && it.enabled }
            .filter { (it.heard to it.intended.lowercase()) !in active }
            .filter { it.intended.none(Char::isDigit) }
            .sortedByDescending { it.totalCount }
            .distinctBy { it.intended.lowercase() }
            .take(MAX_WORDS)
            .map {
                WeakWord(
                    intended = it.intended,
                    heard = it.heard,
                    seen = it.totalCount,
                    recordingsNeeded = (PersonalizationEngine.minObservations(it) - it.count)
                        .coerceIn(1, MAX_RECORDINGS_PER_WORD)
                )
            }
            .toList()
    }

    /**
     * Prompts for a practice session. Words are interleaved (A, B, C, A, B, ...) so the same word
     * is never read twice in a row, and each recording uses a different carrier sentence.
     */
    fun prompts(words: List<WeakWord>): List<String> {
        val out = ArrayList<String>()
        val rounds = words.maxOfOrNull { it.recordingsNeeded } ?: 0
        var carrier = 0
        for (round in 0 until rounds) {
            for (w in words) {
                if (round >= w.recordingsNeeded) continue
                out.add(carriers[carrier % carriers.size].format(w.intended))
                carrier++
            }
        }
        return out
    }
}
