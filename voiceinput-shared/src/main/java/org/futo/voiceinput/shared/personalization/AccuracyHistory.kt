package org.futo.voiceinput.shared.personalization

/** Word accuracy (0..1) for one group of consecutive training recordings. */
data class AccuracyPoint(
    /** 1-based range of recordings in this group, e.g. 11..20 */
    val first: Int,
    val last: Int,
    /** What the base model got right */
    val baseAccuracy: Double,
    /** What you actually got at the time, with your profile as it was then */
    val profileAccuracy: Double
)

/**
 * Accuracy over time for the Voice Training chart: read-aloud recordings in the order they were
 * made, in groups of [GROUP_SIZE]. Uses the same matching rules as everywhere else, so numbers,
 * contractions and compounds aren't counted as errors. Correction clips are excluded (they only
 * contain misheard words, so they'd always score 0).
 *
 * Pure Kotlin so it can be unit tested.
 */
object AccuracyHistory {
    const val GROUP_SIZE = 10
    /** A trailing group smaller than this is merged into the previous one */
    private const val MIN_LAST_GROUP = 5

    fun points(profile: VoiceProfile, groupSize: Int = GROUP_SIZE): List<AccuracyPoint> {
        // Failed recordings (nothing heard, mic cut out) would look like huge accuracy drops
        val samples = PersonalizationEngine.scoredSamples(profile)
            .sortedBy { it.timestamp }
        if (samples.isEmpty()) return emptyList()

        val groups = samples.chunked(groupSize).toMutableList()
        if (groups.size > 1 && groups.last().size < MIN_LAST_GROUP) {
            val tail = groups.removeAt(groups.size - 1)
            groups[groups.size - 1] = groups.last() + tail
        }

        var index = 0
        return groups.map { group ->
            var words = 0; var baseErrors = 0; var profileErrors = 0
            for (s in group) {
                val base = PersonalizationEngine.align(s.reference, s.rawTranscript)
                val withProfile = PersonalizationEngine.align(
                    s.reference, s.personalizedTranscript.ifBlank { s.rawTranscript })
                words += base.referenceLength
                baseErrors += base.substitutions + base.deletions + base.insertions
                profileErrors += withProfile.substitutions + withProfile.deletions + withProfile.insertions
            }
            val first = index + 1
            index += group.size
            AccuracyPoint(
                first = first,
                last = index,
                baseAccuracy = accuracy(baseErrors, words),
                profileAccuracy = accuracy(profileErrors, words)
            )
        }
    }

    private fun accuracy(errors: Int, words: Int): Double =
        if (words == 0) 1.0 else (1.0 - errors.toDouble() / words).coerceIn(0.0, 1.0)
}
