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
    const val RETIRE_AFTER = 2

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
            .filter { !heardRightLately(profile, it.intended) }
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
     * True once the base model has heard [intended] correctly in the last [RETIRE_AFTER]
     * recordings that contained it: practice has shown it isn't a problem for this voice
     * (e.g. "mount" from an edit where the user just changed their mind).
     */
    fun heardRightLately(profile: VoiceProfile, intended: String): Boolean {
        val words = PersonalizationEngine.normalizeWords(intended)
        val recent = profile.samples
            .filter { it.source != TrainingSample.SOURCE_CLIP && !AccentCheck.isAccentSession(it.session) }
            .filter { phraseIn(PersonalizationEngine.normalizeWords(it.reference), words) }
            .filter { !PersonalizationEngine.looksFailed(it.reference, it.rawTranscript) }
            .sortedByDescending { it.timestamp }
            .take(RETIRE_AFTER)
        return recent.size == RETIRE_AFTER &&
            recent.all { phraseIn(PersonalizationEngine.normalizeWords(it.rawTranscript), words) }
    }

    private fun phraseIn(text: List<String>, phrase: List<String>): Boolean =
        phrase.isNotEmpty() && text.windowed(phrase.size).any { it == phrase }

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
