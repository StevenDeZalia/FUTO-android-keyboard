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
    val enabled: Boolean = true,
    /** Number of times the user made this fix to dictated text in everyday use */
    val useCount: Int = 0,
    /**
     * The user explicitly approved this correction in the review list. Corrections inferred only
     * from everyday edits are never used for automatic replacement or model training until then,
     * because an edit can also mean the user changed their mind rather than a recognition error.
     */
    val confirmed: Boolean = false
) {
    val totalCount: Int get() = count + useCount
}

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
    /**
     * [SOURCE_TRAINING]: a sentence/phrase the user chose to read aloud.
     * [SOURCE_CLIP]: an opt-in, verified clip of only the words the user corrected in everyday
     * dictation; [reference] is just the corrected words and [rawTranscript] the misheard words.
     */
    val source: String = SOURCE_TRAINING,
    /** Recording session, used to keep evaluation data separate from training data */
    val session: String = "",
    /** Clips need the user's approval before they are exported for training */
    val approved: Boolean = true
) {
    companion object {
        const val SOURCE_TRAINING = "training"
        const val SOURCE_CLIP = "clip"
    }
}

/**
 * Privacy model:
 *  - Training [samples] come from deliberate training (guided sentences or phrases the user typed
 *    and chose to read aloud).
 *  - Everyday dictation never stores message text. Only the corrected word pair (in
 *    [corrections], e.g. "few toe" -> "FUTO") and per-phrase counters in [saidCounts] are kept.
 *  - Only if the user opts in, a short verified audio clip of just the corrected words is kept
 *    as a [TrainingSample.SOURCE_CLIP] sample. The rest of the dictation audio is discarded.
 */
data class VoiceProfile(
    val vocabulary: List<String> = emptyList(),
    val corrections: List<Correction> = emptyList(),
    val samples: List<TrainingSample> = emptyList(),
    /**
     * How often the user genuinely said a tracked phrase (the "heard" side of a correction) in
     * everyday dictation, so that corrections which would damage real words are not applied.
     * Keys are limited to phrases already present in [corrections].
     */
    val saidCounts: Map<String, Int> = emptyMap(),
    /** Number of everyday dictations that have been learned from (a counter only) */
    val editsLearned: Int = 0,
    /** "heard\u0000intended" pairs the user rejected; they are never learned again */
    val rejected: Set<String> = emptySet()
)

internal fun pairKey(heard: String, intended: String) = heard + "\u0000" + intended.lowercase()

/** A single region where the transcript disagreed with the reference. */
data class ErrorSpan(
    val referenceWords: List<String>,
    val hypothesisWords: List<String>,
    /** Index range [hypothesisStart, hypothesisEnd) of this span in the normalized hypothesis words */
    val hypothesisStart: Int = 0,
    val hypothesisEnd: Int = 0
)

/** A correction found in one dictation, with where the misheard words are in the transcript. */
data class FoundCorrection(val heard: String, val intended: String, val hypothesisStart: Int, val hypothesisEnd: Int)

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

    /** Single common words are riskier to replace globally, so they need more evidence */
    const val MIN_OBSERVATIONS_SINGLE_WORD = 3

    /** A correction is only applied if it was misheard more than this many times as often as the phrase was genuinely said */
    const val DOMINANCE_RATIO = 2

    fun minObservations(c: Correction): Int =
        if (c.heard.contains(' ')) MIN_OBSERVATIONS else MIN_OBSERVATIONS_SINGLE_WORD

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
        var spanStart = 0
        var spanS = 0; var spanD = 0; var spanI = 0

        fun flush() {
            if (curRef.isNotEmpty() || curHyp.isNotEmpty()) {
                // "three thirty" vs "330", "they're" vs "they are", "ship yard" vs "shipyard":
                // formatting, not recognition errors
                if (!FormattingEquivalence.equivalent(curRef, curHyp)) {
                    errors.add(ErrorSpan(curRef, curHyp, spanStart, hi))
                    subs += spanS; dels += spanD; ins += spanI
                }
                curRef = ArrayList(); curHyp = ArrayList()
                spanS = 0; spanD = 0; spanI = 0
            }
        }

        for (op in ops) {
            if (op != Op.MATCH && curRef.isEmpty() && curHyp.isEmpty()) spanStart = hi
            when (op) {
                Op.MATCH -> { flush(); ri++; hi++ }
                Op.SUB -> { spanS++; curRef.add(ref[ri++]); curHyp.add(hyp[hi++]) }
                Op.DEL -> { spanD++; curRef.add(ref[ri++]) }
                Op.INS -> { spanI++; curHyp.add(hyp[hi++]) }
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

    // ---- Plausibility: does the edit look like a mishearing or like a change of mind? ----

    /** Consonant classes that are commonly confused across accents and by speech recognition. */
    private fun phoneticSkeleton(text: String): String {
        var t = text.lowercase().filter { it.isLetter() }
        val rules = listOf(
            "tch" to "x", "sch" to "sk", "ph" to "f", "gh" to "", "kn" to "n", "wr" to "r",
            "wh" to "w", "ck" to "k", "sh" to "x", "ch" to "x", "th" to "t", "dg" to "j", "qu" to "kw"
        )
        for ((a, b) in rules) t = t.replace(a, b)
        val sb = StringBuilder()
        for ((i, ch) in t.withIndex()) {
            val next = t.getOrNull(i + 1)
            val cls = when (ch) {
                'b', 'p' -> 'B'
                'd', 't' -> 'T'
                'g', 'k', 'q' -> 'K'
                'c' -> if (next == 'e' || next == 'i' || next == 'y') 'S' else 'K'
                'f', 'v', 'w' -> 'F'
                's', 'z', 'x', 'j' -> 'S'
                'm', 'n' -> 'N'
                'l', 'r' -> 'L'
                else -> null // vowels, h, y
            }
            if (cls != null && (sb.isEmpty() || sb.last() != cls)) sb.append(cls)
        }
        return sb.toString()
    }

    private fun similarity(a: String, b: String): Double {
        if (a.isEmpty() && b.isEmpty()) return 1.0
        var prev = IntArray(b.length + 1) { it }
        for (i in 1..a.length) {
            val cur = IntArray(b.length + 1); cur[0] = i
            for (j in 1..b.length) cur[j] = minOf(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + if (a[i - 1] == b[j - 1]) 0 else 1)
            prev = cur
        }
        return 1.0 - prev[b.length].toDouble() / maxOf(a.length, b.length)
    }

    /**
     * True if [heard] plausibly is a mishearing of [intended] (e.g. "few toe"/"FUTO",
     * "shiv on"/"Siobhan", "bad"/"bed"), false for edits that look like a change of mind
     * ("Tuesday"/"Wednesday", "dog"/"cat"). Digits are compared as text, so "4" vs "four" is not
     * "alike"; number formatting is handled separately by [NumberFormatting].
     */
    fun soundsAlike(heard: String, intended: String): Boolean {
        val letters = similarity(
            heard.lowercase().filter { it.isLetter() },
            intended.lowercase().filter { it.isLetter() }
        )
        val skeleton = similarity(phoneticSkeleton(heard), phoneticSkeleton(intended))
        return skeleton >= 2.0 / 3.0 - 1e-9 || letters >= 0.75
    }

    private fun isUsefulSpan(span: ErrorSpan): Boolean {
        if (span.referenceWords.isEmpty() || span.hypothesisWords.isEmpty()) return false
        if (span.referenceWords.size > MAX_SPAN_WORDS || span.hypothesisWords.size > MAX_SPAN_WORDS) return false
        // Ignore writing-style differences ("every day"/"everyday", "they're"/"they are")
        if (FormattingEquivalence.equivalent(span.referenceWords, span.hypothesisWords)) return false
        // Never learn anything involving digits: Whisper's number formatting is a style choice,
        // and a correction that rewrites digits would damage every number the user dictates.
        if (NumberFormatting.containsDigit(span.referenceWords) || NumberFormatting.containsDigit(span.hypothesisWords)) return false
        // Edits that don't sound like what was heard are probably a change of mind, not an error
        if (!soundsAlike(span.hypothesisWords.joinToString(" "), span.referenceWords.joinToString(" "))) return false
        return true
    }

    /**
     * Incorporates one training sample into the profile. [rawTranscript] must be the output of
     * the model *without* personalization, otherwise we would learn from our own corrections.
     */
    /**
     * True if a recording of a sentence clearly failed rather than being misheard: nothing was
     * transcribed ("...", "( seagulls )"), or a sentence of 4+ words shares under 30% of its
     * words with the transcript (mic cut out, background noise, Whisper made something up).
     * Short phrases are never treated as failed: a misheard name is exactly what we want.
     */
    fun looksFailed(reference: String, rawTranscript: String): Boolean {
        val ref = normalizeWords(reference)
        val hyp = normalizeWords(rawTranscript)
        if (ref.isNotEmpty() && hyp.isEmpty()) return true
        if (ref.size < 4) return false
        val wrong = align(reference, rawTranscript).errors.sumOf { it.referenceWords.size }
        return (ref.size - wrong).toDouble() / ref.size < 0.3
    }

    /** Recordings that count towards accuracy: no correction clips, no failed recordings. */
    fun scoredSamples(profile: VoiceProfile): List<TrainingSample> =
        profile.samples.filter { it.source != TrainingSample.SOURCE_CLIP && !looksFailed(it.reference, it.rawTranscript) }

    fun learn(profile: VoiceProfile, sample: TrainingSample): VoiceProfile {
        // Accent-check recordings are diagnostic: both words of each minimal pair are real words
        // the user also says, so they must never become automatic replacements.
        if (AccentCheck.isAccentSession(sample.session)) return profile.copy(samples = profile.samples + sample)
        // A failed recording says nothing about how the user's words are heard
        if (looksFailed(sample.reference, sample.rawTranscript)) return profile.copy(samples = profile.samples + sample)

        val alignment = align(sample.reference, sample.rawTranscript)

        val corrections = profile.corrections.toMutableList()
        val vocabulary = LinkedHashSet(profile.vocabulary)

        for (span in alignment.errors) {
            if (!isUsefulSpan(span)) continue
            val heard = span.hypothesisWords.joinToString(" ")
            val intended = casedPhrase(sample.reference, span.referenceWords)
            if (pairKey(heard, intended) in profile.rejected) continue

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

    /** The learnable corrections in one dictation (short "heard -> meant" spans). */
    fun findCorrections(intended: String, raw: String): List<FoundCorrection> =
        align(intended, raw).errors.filter { isUsefulSpan(it) }.map {
            FoundCorrection(
                heard = it.hypothesisWords.joinToString(" "),
                intended = casedPhrase(intended, it.referenceWords),
                hypothesisStart = it.hypothesisStart,
                hypothesisEnd = it.hypothesisEnd
            )
        }

    /**
     * Learns from one everyday dictation the user kept or edited. Only the differing short word
     * spans are recorded; the message itself is not stored anywhere.
     *
     * @param intended the text as the user left it (after their edits)
     * @param raw what the base model produced, before personal corrections
     */
    fun learnFromUse(profile: VoiceProfile, intended: String, raw: String): VoiceProfile {
        val alignment = align(intended, raw)
        val corrections = profile.corrections.toMutableList()
        val vocabulary = LinkedHashSet(profile.vocabulary)

        for (span in alignment.errors) {
            if (!isUsefulSpan(span)) continue
            val heard = span.hypothesisWords.joinToString(" ")
            val meant = casedPhrase(intended, span.referenceWords)
            if (pairKey(heard, meant) in profile.rejected) continue
            val idx = corrections.indexOfFirst {
                it.heard == heard && it.intended.equals(meant, ignoreCase = true)
            }
            if (idx >= 0) {
                corrections[idx] = corrections[idx].let { it.copy(useCount = it.useCount + 1) }
            } else {
                corrections.add(Correction(heard = heard, intended = meant, count = 0, useCount = 1))
            }
            vocabulary.add(meant)
        }

        // Count genuine uses of phrases we already track, without recording anything else.
        val words = normalizeWords(intended)
        val said = profile.saidCounts.toMutableMap()
        for (heard in corrections.map { it.heard }.distinct()) {
            val n = containsPhrase(words, heard.split(' '))
            if (n > 0) said[heard] = (said[heard] ?: 0) + n
        }

        return profile.copy(
            vocabulary = vocabulary.toList(),
            corrections = corrections,
            saidCounts = said,
            editsLearned = profile.editsLearned + 1
        )
    }

    /** Rebuilds the learned parts of the profile from the stored samples (e.g. after deleting one). */
    fun rebuild(profile: VoiceProfile): VoiceProfile {
        // Manual corrections and everyday-use evidence have no stored samples to rebuild from,
        // so they are carried over; training-derived counts are recomputed.
        var rebuilt = VoiceProfile(
            vocabulary = profile.corrections
                .filter { it.useCount > 0 && it.enabled && !it.heard.any(Char::isDigit) && !it.intended.any(Char::isDigit) }
                .map { it.intended },
            corrections = profile.corrections
                .filter { it.manual || it.useCount > 0 }
                // Drop number-formatting pairs learned by older versions (e.g. "330" -> "three thirty")
                .filter { it.manual || !(it.heard.any(Char::isDigit) || it.intended.any(Char::isDigit)) }
                .map { if (it.manual) it else it.copy(count = 0) },
            samples = emptyList(),
            saidCounts = profile.saidCounts,
            editsLearned = profile.editsLearned,
            rejected = profile.rejected
        )
        // Clips are already counted via Correction.useCount when they were learned
        for (s in profile.samples) rebuilt = if (s.source == TrainingSample.SOURCE_CLIP) {
            rebuilt.copy(samples = rebuilt.samples + s)
        } else learn(rebuilt, s)

        // Keep user decisions (disabled / confirmed corrections) across rebuilds
        val disabled = profile.corrections.filter { !it.enabled }.map { pairKey(it.heard, it.intended) }.toSet()
        val confirmed = profile.corrections.filter { it.confirmed }.map { pairKey(it.heard, it.intended) }.toSet()
        return rebuilt.copy(corrections = rebuilt.corrections.map {
            val k = pairKey(it.heard, it.intended)
            it.copy(enabled = it.enabled && k !in disabled, confirmed = it.confirmed || k in confirmed)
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
     *  - created manually, or backed by read-aloud training, or confirmed by the user in review,
     *  - seen at least [minObservations] times (more for single words),
     *  - not contradicted: misheard more than [DOMINANCE_RATIO] times as often as the user
     *    genuinely says the "heard" phrase (e.g. protects "their"/"there"),
     *  - unambiguous: if one heard phrase maps to several intended phrases, only the dominant one.
     */
    fun activeCorrections(profile: VoiceProfile): List<Correction> {
        val refs = profile.samples.filter { it.source != TrainingSample.SOURCE_CLIP }.map { normalizeWords(it.reference) }

        val candidates = profile.corrections.filter { c ->
            if (!c.enabled) return@filter false
            if (c.manual) return@filter true
            val min = minObservations(c)
            // Everyday edits alone never trigger replacement until the user confirms them;
            // read-aloud training is ground truth and can activate a correction by itself.
            if (!c.confirmed && c.count < min) return@filter false
            if (c.totalCount < min) return@filter false
            val heardWords = c.heard.split(' ')
            val genuinelySaid = refs.sumOf { containsPhrase(it, heardWords) } + (profile.saidCounts[c.heard] ?: 0)
            c.totalCount > DOMINANCE_RATIO * genuinelySaid
        }

        return candidates
            .groupBy { it.heard }
            .mapNotNull { (_, group) ->
                val manual = group.firstOrNull { it.manual }
                if (manual != null) return@mapNotNull manual
                val sorted = group.sortedByDescending { it.totalCount }
                if (sorted.size > 1 && sorted[0].totalCount == sorted[1].totalCount) null else sorted[0]
            }
            // Longer phrases first so "new york" wins over "york"
            .sortedByDescending { it.heard.split(' ').size }
    }

    // ---- Review ----

    /** Corrections inferred from everyday use that are waiting for the user's decision. */
    fun pendingReview(profile: VoiceProfile): List<Correction> =
        profile.corrections.filter { !it.manual && !it.confirmed && it.useCount > 0 && it.enabled }
            .sortedByDescending { it.useCount }

    fun confirm(profile: VoiceProfile, c: Correction): VoiceProfile {
        val k = pairKey(c.heard, c.intended)
        return profile.copy(
            corrections = profile.corrections.map { if (pairKey(it.heard, it.intended) == k) it.copy(confirmed = true) else it },
            samples = profile.samples.map {
                if (it.source == TrainingSample.SOURCE_CLIP && pairKey(it.rawTranscript, it.reference) == k) it.copy(approved = true) else it
            }
        )
    }

    /** Returns the updated profile and the clip samples whose audio should be deleted. */
    fun reject(profile: VoiceProfile, c: Correction): Pair<VoiceProfile, List<TrainingSample>> {
        val k = pairKey(c.heard, c.intended)
        val clips = profile.samples.filter { it.source == TrainingSample.SOURCE_CLIP && pairKey(it.rawTranscript, it.reference) == k }
        val remaining = profile.corrections.filterNot { pairKey(it.heard, it.intended) == k }
        // Stop biasing towards the rejected word unless another correction still needs it
        val stillUsed = remaining.any { it.intended.equals(c.intended, ignoreCase = true) }
        return profile.copy(
            corrections = remaining,
            vocabulary = if (stillUsed) profile.vocabulary else profile.vocabulary.filterNot { it.equals(c.intended, ignoreCase = true) },
            samples = profile.samples - clips.toSet(),
            rejected = profile.rejected + k
        ) to clips
    }

    fun clipsFor(profile: VoiceProfile, c: Correction): List<TrainingSample> {
        val k = pairKey(c.heard, c.intended)
        return profile.samples.filter { it.source == TrainingSample.SOURCE_CLIP && pairKey(it.rawTranscript, it.reference) == k }
    }

    /** Terms to bias Whisper with, most frequently misrecognized first. */
    fun glossaryTerms(profile: VoiceProfile): List<String> {
        val weight = HashMap<String, Int>()
        for (c in profile.corrections) {
            if (!c.enabled) continue
            val key = c.intended
            // Glossary biasing is contextual (Whisper weighs it against the audio and the
            // surrounding words), so unconfirmed corrections may still contribute here.
            weight[key] = (weight[key] ?: 0) + if (c.manual) 1000 else c.totalCount
        }
        for (v in profile.vocabulary) weight.putIfAbsent(v, 0)

        // Leave out hints that have made things worse: Whisper knows common words already, and
        // hinting them can backfire ("violets" written as "vilots"). Manual entries always stay.
        val manual = profile.corrections.filter { it.manual }.map { it.intended.lowercase() }.toSet()
        weight.keys.removeAll { it.lowercase() !in manual && hintHurts(profile, it) }

        return weight.entries
            .sortedByDescending { it.value }
            .map { it.key }
            .distinctBy { it.lowercase() }
            .take(MAX_GLOSSARY_TERMS)
    }

    /**
     * True if, in at least 3 recordings of [term] made with hints, the version with the user's
     * profile got the term right less often than the plain base model.
     */
    fun hintHurts(profile: VoiceProfile, term: String): Boolean {
        val words = normalizeWords(term)
        if (words.isEmpty()) return false
        var n = 0; var baseRight = 0; var hintedRight = 0
        for (s in profile.samples) {
            if (s.source == TrainingSample.SOURCE_CLIP || AccentCheck.isAccentSession(s.session)) continue
            if (s.personalizedTranscript.isBlank() || containsPhrase(normalizeWords(s.reference), words) == 0) continue
            if (looksFailed(s.reference, s.rawTranscript)) continue
            n++
            if (containsPhrase(normalizeWords(s.rawTranscript), words) > 0) baseRight++
            if (containsPhrase(normalizeWords(s.personalizedTranscript), words) > 0) hintedRight++
        }
        return n >= 3 && hintedRight < baseRight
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
        val scored = scoredSamples(profile)
        for (s in scored) {
            val base = align(s.reference, s.rawTranscript)
            val adapted = align(s.reference, applyCorrections(s.rawTranscript, active))
            errorsBase += base.substitutions + base.deletions + base.insertions
            errorsAdapted += adapted.substitutions + adapted.deletions + adapted.insertions
            words += base.referenceLength
        }
        return ProfileStats(
            sampleCount = profile.samples.count { it.source != TrainingSample.SOURCE_CLIP },
            baselineWer = if (words == 0) 0.0 else errorsBase / words,
            adaptedWer = if (words == 0) 0.0 else errorsAdapted / words,
            activeCorrections = active.size
        )
    }
}
