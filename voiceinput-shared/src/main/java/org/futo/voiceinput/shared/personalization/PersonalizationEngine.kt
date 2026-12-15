package org.futo.voiceinput.shared.personalization

/*
 * Voice personalization (fork addition).
 *
 * Whisper runs inference-only on the device, so "training" for the user's voice/accent is done
 * in two complementary ways:
 *
 *  1. On-device adaptation (this file): the user reads prompted or custom phrases, we compare
 *     what Whisper heard against what the user actually said, and learn
 *       - a personal vocabulary, fed to Whisper as a prompt glossary (decoder biasing), and
 *       - a set of "heard -> intended" corrections that are applied to the final transcript
 *         once they are confirmed by repeated evidence.
 *  2. Off-device fine-tuning: the recorded samples can be exported as a dataset, used to
 *     fine-tune a Whisper model on a PC (see tools/voice-finetune), converted to GGML and
 *     imported back into the keyboard via the existing custom voice model import.
 *
 * Everything in this file is pure Kotlin with no Android dependencies so it can be unit tested.
 */

data class Correction(
    /** Normalized words Whisper produced, e.g. "fewtoe" */
    val heard: String,
    /** What the user actually said, with the user's capitalization, e.g. "FUTO" */
    val intended: String,
    /** Number of training samples that produced this exact substitution */
    val count: Int,
    /** User-created corrections always apply */
    val manual: Boolean = false,
    /** User can switch individual corrections off without deleting them */
    val enabled: Boolean = true
)

data class TrainingSample(
    val id: String,
    /** The text the user was asked to read (ground truth) */
    val reference: String,
    /** What the base model (without personalization) transcribed */
    val rawTranscript: String,
    /** What the model transcribed with personalization active at the time of recording */
    val personalizedTranscript: String,
    /** File name (relative to the profile's audio directory) of the 16 kHz mono WAV */
    val audioFile: String?,
    val timestamp: Long,
    /** [SOURCE_TRAINING] for read-aloud sessions, [SOURCE_CORRECTION] for learned from everyday use */
    val source: String = SOURCE_TRAINING
) {
    companion object {
        const val SOURCE_TRAINING = "training"
        const val SOURCE_CORRECTION = "correction"
    }
}

data class VoiceProfile(
    val vocabulary: List<String> = emptyList(),
    val corrections: List<Correction> = emptyList(),
    val samples: List<TrainingSample> = emptyList()
)

/** A single region where the transcript disagreed with the reference. */
data class ErrorSpan(val referenceWords: List<String>, val hypothesisWords: List<String>)

data class AlignmentResult(
    val errors: List<ErrorSpan>,
    val substitutions: Int,
    val deletions: Int,
    val insertions: Int,
    val referenceLength: Int
) {
    val wordErrorRate: Double
        get() = if (referenceLength == 0) 0.0
        else (substitutions + deletions + insertions).toDouble() / referenceLength.toDouble()
}

data class ProfileStats(
    val sampleCount: Int,
    /** Word error rate of the base model over all samples */
    val baselineWer: Double,
    /** Word error rate after applying the current profile's corrections to the raw transcripts */
    val adaptedWer: Double,
    val activeCorrections: Int
)

object PersonalizationEngine {
    /** Corrections need this many independent observations before they are applied automatically */
    const val MIN_OBSERVATIONS = 2

    /** Keep the glossary prompt short; Whisper's prompt context is limited (~224 tokens) */
    const val MAX_GLOSSARY_TERMS = 40

    /** Only learn substitutions of short phrases; long garbled regions are not reliable evidence */
    private const val MAX_SPAN_WORDS = 3

    private val wordRegex = Regex("[\\p{L}\\p{N}]+(?:['’][\\p{L}\\p{N}]+)*")

    /** Lowercased words without punctuation. Apostrophes inside words are kept ("don't"). */
    fun normalizeWords(text: String): List<String> =
        wordRegex.findAll(text).map { it.value.replace('’', '\'').lowercase() }.toList()

    /** Original-cased words without punctuation, used to keep the user's capitalization. */
    private fun casedWords(text: String): List<String> =
        wordRegex.findAll(text).map { it.value.replace('’', '\'') }.toList()

    private enum class Op { MATCH, SUB, DEL, INS }

    /** Word-level Levenshtein alignment between the reference (what was said) and hypothesis. */
    fun align(reference: String, hypothesis: String): AlignmentResult =
        alignWords(normalizeWords(reference), normalizeWords(hypothesis))

    private fun backtrace(ref: List<String>, hyp: List<String>): List<Op> {
        val n = ref.size
        val m = hyp.size
        val d = Array(n + 1) { IntArray(m + 1) }
        for (i in 0..n) d[i][0] = i
        for (j in 0..m) d[0][j] = j
        for (i in 1..n) for (j in 1..m) {
            val cost = if (ref[i - 1] == hyp[j - 1]) 0 else 1
            d[i][j] = minOf(d[i - 1][j - 1] + cost, d[i - 1][j] + 1, d[i][j - 1] + 1)
        }

        val ops = ArrayList<Op>()
        var i = n
        var j = m
        while (i > 0 || j > 0) {
            if (i > 0 && j > 0 && ref[i - 1] == hyp[j - 1] && d[i][j] == d[i - 1][j - 1]) {
                ops.add(Op.MATCH); i--; j--
            } else if (i > 0 && j > 0 && d[i][j] == d[i - 1][j - 1] + 1) {
                ops.add(Op.SUB); i--; j--
            } else if (i > 0 && d[i][j] == d[i - 1][j] + 1) {
                ops.add(Op.DEL); i--
            } else {
                ops.add(Op.INS); j--
            }
        }
        ops.reverse()
        return ops
    }

    private fun alignWords(ref: List<String>, hyp: List<String>): AlignmentResult {
        val ops = backtrace(ref, hyp)

        val errors = ArrayList<ErrorSpan>()
        var subs = 0; var dels = 0; var ins = 0
        var ri = 0; var hi = 0
        var curRef = ArrayList<String>()
        var curHyp = ArrayList<String>()

        fun flush() {
            if (curRef.isNotEmpty() || curHyp.isNotEmpty()) {
                errors.add(ErrorSpan(curRef, curHyp))
                curRef = ArrayList(); curHyp = ArrayList()
            }
        }

        for (op in ops) {
            when (op) {
                Op.MATCH -> { flush(); ri++; hi++ }
                Op.SUB -> { subs++; curRef.add(ref[ri++]); curHyp.add(hyp[hi++]) }
                Op.DEL -> { dels++; curRef.add(ref[ri++]) }
                Op.INS -> { ins++; curHyp.add(hyp[hi++]) }
            }
        }
        flush()

        return AlignmentResult(errors, subs, dels, ins, ref.size)
    }

    /**
     * Finds the original-cased version of a normalized phrase inside the reference text, so that
     * learned corrections keep capitalization such as names ("Siobhan") or acronyms ("FUTO").
     */
    private fun casedPhrase(reference: String, normalized: List<String>): String {
        val cased = casedWords(reference)
        val lower = cased.map { it.lowercase() }
        for (start in 0..(lower.size - normalized.size)) {
            if (lower.subList(start, start + normalized.size) == normalized) {
                return cased.subList(start, start + normalized.size).joinToString(" ")
            }
        }
        return normalized.joinToString(" ")
    }

    private fun isUsefulSpan(span: ErrorSpan): Boolean {
        if (span.referenceWords.isEmpty() || span.hypothesisWords.isEmpty()) return false
        if (span.referenceWords.size > MAX_SPAN_WORDS || span.hypothesisWords.size > MAX_SPAN_WORDS) return false
        // Ignore pure spacing/compounding differences like "every day" vs "everyday"
        if (span.referenceWords.joinToString("") == span.hypothesisWords.joinToString("")) return false
        return true
    }

    /**
     * Incorporates one training sample into the profile. [rawTranscript] must be the output of
     * the model *without* personalization, otherwise we would learn from our own corrections.
     */
    fun learn(profile: VoiceProfile, sample: TrainingSample): VoiceProfile {
        val alignment = align(sample.reference, sample.rawTranscript)

        val corrections = profile.corrections.toMutableList()
        val vocabulary = LinkedHashSet(profile.vocabulary)

        for (span in alignment.errors) {
            if (!isUsefulSpan(span)) continue
            val heard = span.hypothesisWords.joinToString(" ")
            val intended = casedPhrase(sample.reference, span.referenceWords)

            val idx = corrections.indexOfFirst {
                it.heard == heard && it.intended.equals(intended, ignoreCase = true)
            }
            if (idx >= 0) {
                val c = corrections[idx]
                corrections[idx] = c.copy(count = c.count + 1, intended = intended)
            } else {
                corrections.add(Correction(heard = heard, intended = intended, count = 1))
            }

            // Words the model struggles with are the best candidates for prompt biasing
            vocabulary.add(intended)
        }

        return profile.copy(
            vocabulary = vocabulary.toList(),
            corrections = corrections,
            samples = profile.samples + sample
        )
    }

    /** Rebuilds the learned parts of the profile from the stored samples (e.g. after deleting one). */
    fun rebuild(profile: VoiceProfile): VoiceProfile {
        var rebuilt = VoiceProfile(
            vocabulary = emptyList(),
            corrections = profile.corrections.filter { it.manual },
            samples = emptyList()
        )
        for (s in profile.samples) rebuilt = learn(rebuilt, s)

        // Keep user decisions (disabled corrections) across rebuilds
        val disabled = profile.corrections.filter { !it.enabled }.map { it.heard to it.intended.lowercase() }.toSet()
        return rebuilt.copy(corrections = rebuilt.corrections.map {
            if ((it.heard to it.intended.lowercase()) in disabled) it.copy(enabled = false) else it
        })
    }

    private fun containsPhrase(words: List<String>, phrase: List<String>): Int {
        if (phrase.isEmpty() || words.size < phrase.size) return 0
        var count = 0
        for (i in 0..(words.size - phrase.size)) {
            if (words.subList(i, i + phrase.size) == phrase) count++
        }
        return count
    }

    /**
     * Returns the corrections that are safe to apply automatically:
     *  - seen at least [MIN_OBSERVATIONS] times (or created manually),
     *  - not contradicted: if the user genuinely says the "heard" phrase in their samples as often
     *    as it is misrecognized, replacing it would do more harm than good (e.g. "their"/"there"),
     *  - unambiguous: if one heard phrase maps to several intended phrases, only the dominant one.
     */
    fun activeCorrections(profile: VoiceProfile): List<Correction> {
        val refs = profile.samples.map { normalizeWords(it.reference) }

        val candidates = profile.corrections.filter { c ->
            if (!c.enabled) return@filter false
            if (c.manual) return@filter true
            if (c.count < MIN_OBSERVATIONS) return@filter false
            val heardWords = c.heard.split(' ')
            val genuinelySaid = refs.sumOf { containsPhrase(it, heardWords) }
            c.count > genuinelySaid
        }

        return candidates
            .groupBy { it.heard }
            .mapNotNull { (_, group) ->
                val manual = group.firstOrNull { it.manual }
                if (manual != null) return@mapNotNull manual
                val sorted = group.sortedByDescending { it.count }
                if (sorted.size > 1 && sorted[0].count == sorted[1].count) null else sorted[0]
            }
            // Longer phrases first so "new york" wins over "york"
            .sortedByDescending { it.heard.split(' ').size }
    }

    /** Terms to bias Whisper with, most frequently misrecognized first. */
    fun glossaryTerms(profile: VoiceProfile): List<String> {
        val weight = HashMap<String, Int>()
        for (c in profile.corrections) {
            if (!c.enabled) continue
            val key = c.intended
            weight[key] = (weight[key] ?: 0) + if (c.manual) 1000 else c.count
        }
        for (v in profile.vocabulary) weight.putIfAbsent(v, 0)

        return weight.entries
            .sortedByDescending { it.value }
            .map { it.key }
            .distinctBy { it.lowercase() }
            .take(MAX_GLOSSARY_TERMS)
    }

    private fun buildPattern(heard: String): Regex {
        val parts = heard.split(' ').filter { it.isNotEmpty() }.map {
            // Allow either apostrophe style in the transcript
            Regex.escape(it).replace("'", "\\E['’]\\Q")
        }
        val body = parts.joinToString("[\\s,]+")
        return Regex("(?<![\\p{L}\\p{N}'’])$body(?![\\p{L}\\p{N}'’])", RegexOption.IGNORE_CASE)
    }

    private fun matchCase(original: String, replacement: String): String {
        // If the intended phrase has its own capitalization (names, acronyms), keep it.
        if (replacement.any { it.isUpperCase() }) return replacement
        // Otherwise follow sentence capitalization of the transcript.
        return if (original.firstOrNull()?.isUpperCase() == true)
            replacement.replaceFirstChar { it.uppercaseChar() }
        else replacement
    }

    /** Applies the given (already filtered) corrections to a transcript. */
    fun applyCorrections(text: String, corrections: List<Correction>): String {
        if (text.isBlank() || corrections.isEmpty()) return text
        var result = text
        for (c in corrections) {
            result = buildPattern(c.heard).replace(result) { m -> matchCase(m.value, c.intended) }
        }
        return result
    }

    fun stats(profile: VoiceProfile): ProfileStats {
        val active = activeCorrections(profile)
        var errorsBase = 0.0; var errorsAdapted = 0.0; var words = 0
        for (s in profile.samples) {
            val base = align(s.reference, s.rawTranscript)
            val adapted = align(s.reference, applyCorrections(s.rawTranscript, active))
            errorsBase += base.substitutions + base.deletions + base.insertions
            errorsAdapted += adapted.substitutions + adapted.deletions + adapted.insertions
            words += base.referenceLength
        }
        return ProfileStats(
            sampleCount = profile.samples.size,
            baselineWer = if (words == 0) 0.0 else errorsBase / words,
            adaptedWer = if (words == 0) 0.0 else errorsAdapted / words,
            activeCorrections = active.size
        )
    }
}
