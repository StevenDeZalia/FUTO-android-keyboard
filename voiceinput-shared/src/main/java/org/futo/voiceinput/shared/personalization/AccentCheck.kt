package org.futo.voiceinput.shared.personalization

/**
 * Accent check: a diagnostic session built from minimal pairs (vest / west, ship / sheep, ...)
 * grouped by the sound contrast that tells them apart. Afterwards it reports which contrasts
 * voice input confuses for this particular speaker, e.g. "v / w: 3 of 8 misheard".
 *
 * Words are said in short, neutral carrier sentences ("The next word is vest.") so Whisper can't
 * guess the word from context: a normal sentence like "I need a warm vest" would hide the sound
 * problem. Both words of every pair are recorded, so "vest heard as west" can be told apart from
 * the speaker genuinely saying "west".
 *
 * Words with a common sound-alike spelling (pear / pair, right / write, hear / here, fill / Phil) are avoided:
 * Whisper can't tell those apart from sound, whatever the accent.
 *
 * The recordings are stored as training samples (tagged with an "accent-" session) but are never
 * learned as corrections: both words of every pair are real words the speaker also says, so a
 * "pear -> bear" replacement would damage normal dictation. The check is diagnostic only.
 *
 * English only. Pure Kotlin so it can be unit tested.
 */
object AccentCheck {
    const val SESSION_PREFIX = "accent-"

    data class MinimalPair(val a: String, val b: String)

    data class Contrast(
        val id: String,
        /** Short label shown in results, e.g. "v / w" */
        val label: String,
        /** One-line plain description, e.g. "vest and west" */
        val example: String,
        val pairs: List<MinimalPair>
    )

    val contrasts: List<Contrast> = listOf(
        Contrast("th-t", "th / t, d", "thin and tin", listOf(
            MinimalPair("thin", "tin"), MinimalPair("three", "tree"), MinimalPair("those", "doze"), MinimalPair("thank", "tank"))),
        Contrast("th-f", "th / f, v", "three and free", listOf(
            MinimalPair("thought", "fought"), MinimalPair("thirst", "first"), MinimalPair("thread", "fred"), MinimalPair("than", "van"))),
        Contrast("v-w", "v / w", "vest and west", listOf(
            MinimalPair("vest", "west"), MinimalPair("vent", "went"), MinimalPair("vet", "wet"), MinimalPair("verse", "worse"))),
        Contrast("l-r", "l / r", "long and wrong", listOf(
            MinimalPair("long", "wrong"), MinimalPair("lock", "rock"), MinimalPair("glass", "grass"), MinimalPair("fly", "fry"))),
        Contrast("i-ee", "short i / long ee", "ship and sheep", listOf(
            MinimalPair("ship", "sheep"), MinimalPair("sit", "seat"), MinimalPair("hit", "heat"), MinimalPair("chip", "cheap"))),
        Contrast("e-a", "e / a", "bed and bad", listOf(
            MinimalPair("bed", "bad"), MinimalPair("pen", "pan"), MinimalPair("men", "man"), MinimalPair("bet", "bat"))),
        Contrast("p-b", "p / b", "pig and big", listOf(
            MinimalPair("pig", "big"), MinimalPair("pin", "bin"), MinimalPair("cap", "cab"), MinimalPair("rope", "robe"))),
        Contrast("s-sh", "s / sh", "sock and shock", listOf(
            MinimalPair("sock", "shock"), MinimalPair("save", "shave"), MinimalPair("sort", "short"), MinimalPair("mass", "mash"))),
        Contrast("h", "dropped h", "heart and art", listOf(
            MinimalPair("heart", "art"), MinimalPair("hold", "old"), MinimalPair("hand", "and"), MinimalPair("hill", "ill"))),
        Contrast("final", "word endings", "walked and walk", listOf(
            MinimalPair("walked", "walk"), MinimalPair("asked", "ask"), MinimalPair("card", "car"), MinimalPair("helped", "help")))
    )

    /** Pairs per contrast in one session: 10 contrasts x 2 pairs x 2 words = 40 recordings. */
    const val PAIRS_PER_SESSION = 2

    private val carriers = listOf(
        "The next word is %s.",
        "Please write %s.",
        "Now I say %s.",
        "Type the word %s.",
        "My word is %s."
    )

    /** One word to say, with the contrast it tests and its minimal-pair partner. */
    data class Item(val contrast: Contrast, val target: String, val partner: String, val sentence: String)

    /**
     * The words for one session, in a fixed order (same for everyone, so results are comparable)
     * that keeps the two words of a pair apart and rotates through the contrasts. [round] picks
     * which pairs to use, so retaking the check uses different words.
     */
    fun items(round: Int = 0): List<Item> {
        val out = ArrayList<Item>()
        var carrier = 0
        val first = (round * PAIRS_PER_SESSION)
        var block = 0
        for (side in 0..1) {
            for (k in 0 until PAIRS_PER_SESSION) {
                // Each block starts 3 contrasts further on, so one block's last contrast is
                // never the next block's first.
                val start = (block++ * 3) % contrasts.size
                val order = contrasts.drop(start) + contrasts.take(start)
                for (c in order) {
                    val p = c.pairs[(first + k) % c.pairs.size]
                    val (target, partner) = if (side == 0) p.a to p.b else p.b to p.a
                    out.add(Item(c, target, partner, carriers[carrier++ % carriers.size].format(target)))
                }
            }
        }
        return out
    }

    /** Every sentence any round can produce, for scoring. */
    private val allItems: List<Item> by lazy {
        val rounds = contrasts.maxOf { it.pairs.size } / PAIRS_PER_SESSION
        (0 until rounds).flatMap { items(it) }
    }

    private val itemBySentence: Map<String, Item> by lazy {
        allItems.associateBy { PersonalizationEngine.normalizeWords(it.sentence).joinToString(" ") }
    }

    fun prompts(round: Int = 0): List<String> = items(round).map { it.sentence }

    /** Number of accent-check sessions recorded so far (used to pick the next round). */
    fun sessionsDone(profile: VoiceProfile): Int =
        profile.samples.map { it.session }.filter { isAccentSession(it) }.distinct().size

    fun isAccentSession(session: String) = session.startsWith(SESSION_PREFIX)

    // ---------------------------------------------------------------- results

    data class Miss(val target: String, val heard: String, val confusedWithPartner: Boolean)

    data class ContrastResult(
        val contrast: Contrast,
        val tested: Int,
        val misheard: Int,
        val misses: List<Miss>
    ) {
        val errorRate: Double get() = if (tested == 0) 0.0 else misheard.toDouble() / tested
    }

    data class Report(
        val session: String,
        val recordings: Int,
        val results: List<ContrastResult>,
        /** Words heard as something other than their partner (e.g. "tin" as "ten"): not evidence
         *  about the contrast being tested, so listed separately. */
        val otherMisses: List<Miss> = emptyList()
    ) {
        /** Contrasts with at least one mishearing, worst first */
        val problems: List<ContrastResult> get() = results.filter { it.misheard > 0 }
    }

    /** Scores one recording of an accent-check sentence, or null if it isn't one. */
    fun score(reference: String, rawTranscript: String): kotlin.Pair<Item, Miss?>? {
        val item = itemBySentence[PersonalizationEngine.normalizeWords(reference).joinToString(" ")] ?: return null
        val alignment = PersonalizationEngine.align(reference, rawTranscript)
        val span = alignment.errors.firstOrNull { item.target in it.referenceWords } ?: return item to null
        val heard = span.hypothesisWords.joinToString(" ").ifEmpty { "(nothing)" }
        return item to Miss(item.target, heard, heard == item.partner)
    }

    /** Report for the most recent accent-check session, or null if none was recorded. */
    fun latestReport(profile: VoiceProfile): Report? {
        val sessions = profile.samples.filter { isAccentSession(it.session) }
        if (sessions.isEmpty()) return null
        val latest = sessions.maxByOrNull { it.timestamp }!!.session
        val samples = sessions.filter { it.session == latest }

        val tested = HashMap<String, Int>()
        val misses = HashMap<String, MutableList<Miss>>()
        val other = ArrayList<Miss>()
        for (s in samples) {
            val (item, miss) = score(s.reference, s.rawTranscript) ?: continue
            tested[item.contrast.id] = (tested[item.contrast.id] ?: 0) + 1
            when {
                miss == null -> {}
                miss.confusedWithPartner -> misses.getOrPut(item.contrast.id) { ArrayList() }.add(miss)
                else -> other.add(miss)
            }
        }
        val results = contrasts.filter { (tested[it.id] ?: 0) > 0 }.map {
            ContrastResult(it, tested.getValue(it.id), misses[it.id]?.size ?: 0, misses[it.id] ?: emptyList())
        }.sortedWith(compareByDescending<ContrastResult> { it.errorRate }.thenBy { contrasts.indexOf(it.contrast) })

        return Report(latest, samples.size, results, other)
    }
}
