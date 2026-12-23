package org.futo.voiceinput.shared.personalization

/**
 * Recognises when two word sequences are the same number written differently, e.g.
 * "three thirty" vs "330" (or "3:30"), "forty five dollars and ninety nine cents" vs "$45.99",
 * "four, eight, six, zero" vs "4860", "gate fourteen" vs "14", "Fifth" vs "5th".
 *
 * Whisper writes numbers as digits, while people (and the training sentences) say them as words.
 * That difference is formatting, not a recognition error: it must neither lower the accuracy
 * figure nor be learned as a "correction" that would replace digits with words.
 *
 * English only. Pure Kotlin so it can be unit tested.
 */
object NumberFormatting {
    private enum class Kind { UNIT, TEEN, TENS, HUNDRED, THOUSAND, AND }

    private val units = listOf("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
        .withIndex().associate { (i, w) -> w to i } + mapOf("oh" to 0)
    private val teens = listOf("ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
        "seventeen", "eighteen", "nineteen").withIndex().associate { (i, w) -> w to 10 + i }
    private val tens = listOf("twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")
        .withIndex().associate { (i, w) -> w to 20 + 10 * i }
    private val ordinals = mapOf(
        "first" to 1, "second" to 2, "third" to 3, "fourth" to 4, "fifth" to 5, "sixth" to 6,
        "seventh" to 7, "eighth" to 8, "ninth" to 9, "tenth" to 10, "eleventh" to 11, "twelfth" to 12,
        "thirteenth" to 13, "fourteenth" to 14, "fifteenth" to 15, "sixteenth" to 16,
        "seventeenth" to 17, "eighteenth" to 18, "nineteenth" to 19, "twentieth" to 20,
        "thirtieth" to 30, "fortieth" to 40, "fiftieth" to 50, "sixtieth" to 60, "seventieth" to 70,
        "eightieth" to 80, "ninetieth" to 90
    )

    /** Words that commonly surround numbers and separate number groups. */
    private val separators = setOf(
        "dollar", "dollars", "cent", "cents", "point", "percent", "o'clock", "am", "pm",
        "pound", "pounds", "euro", "euros", "number", "minus", "and"
    )

    /** "30", "4th", "1990s", and times written with am/pm attached: "30pm", "11am" */
    private val digitToken = Regex("^\\d+(?:st|nd|rd|th|s|am|pm)?$")

    /**
     * The digits a sequence of words spells, with number groups concatenated, or null if the
     * sequence contains anything other than numbers and number separators.
     * "three thirty" -> "330", "4 8 6 0" -> "4860", "one hundred and five" -> "105".
     */
    fun digitsOf(words: List<String>): String? {
        val chunks = ArrayList<String>()
        var cur: Int? = null
        var last: Kind? = null

        fun flush() {
            cur?.let { chunks.add(it.toString()) }
            cur = null; last = null
        }

        for ((i, raw) in words.withIndex()) {
            val w = raw.lowercase()
            when {
                // "p.m." / "a.m." are split into "p" "m" / "a" "m": treat the pair as a separator
                (w == "a" || w == "p") && words.getOrNull(i + 1)?.lowercase() == "m" -> flush()
                w == "m" && words.getOrNull(i - 1)?.lowercase().let { it == "a" || it == "p" } -> flush()

                digitToken.matches(w) -> { flush(); chunks.add(w.takeWhile { it.isDigit() }) }

                w in units || (w in ordinals && ordinals.getValue(w) < 10) -> {
                    val u = units[w] ?: ordinals.getValue(w)
                    val c = cur
                    if (c != null && (last == Kind.TENS || last == Kind.HUNDRED || last == Kind.THOUSAND || last == Kind.AND)) {
                        cur = c + u
                    } else { flush(); cur = u }
                    last = Kind.UNIT
                }

                w in teens || (w in ordinals && ordinals.getValue(w) in 10..19) -> {
                    val t = teens[w] ?: ordinals.getValue(w)
                    val c = cur
                    if (c != null && (last == Kind.HUNDRED || last == Kind.THOUSAND || last == Kind.AND)) cur = c + t
                    else { flush(); cur = t }
                    last = Kind.TEEN
                }

                w in tens || (w in ordinals && ordinals.getValue(w) >= 20) -> {
                    val t = tens[w] ?: ordinals.getValue(w)
                    val c = cur
                    if (c != null && (last == Kind.HUNDRED || last == Kind.THOUSAND || last == Kind.AND)) cur = c + t
                    else { flush(); cur = t }
                    last = Kind.TENS
                }

                w == "hundred" || w == "hundredth" -> {
                    val c = cur ?: 1
                    val low = c % 1000
                    cur = c - low + low * 100
                    last = Kind.HUNDRED
                }

                w == "thousand" || w == "thousandth" -> {
                    cur = (cur ?: 1) * 1000
                    last = Kind.THOUSAND
                }

                w == "and" && (last == Kind.HUNDRED || last == Kind.THOUSAND) -> last = Kind.AND

                w in separators -> flush()

                else -> return null
            }
        }
        flush()
        return if (chunks.isEmpty()) null else chunks.joinToString("")
    }

    /**
     * True if [a] and [b] are the same number(s) written differently, and at least one side uses
     * digits. Two different spoken numbers ("fifteen" vs "fifty") are NOT equivalent.
     */
    fun sameNumber(a: List<String>, b: List<String>): Boolean {
        if (a.none { it.any(Char::isDigit) } && b.none { it.any(Char::isDigit) }) return false
        val da = digitsOf(a) ?: return false
        val db = digitsOf(b) ?: return false
        return da == db
    }

    fun containsDigit(words: List<String>): Boolean = words.any { w -> w.any(Char::isDigit) }
}
