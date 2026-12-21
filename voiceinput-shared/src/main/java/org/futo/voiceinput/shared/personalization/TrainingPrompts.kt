package org.futo.voiceinput.shared.personalization

/**
 * Sentences for the guided training session. They are written to cover English sounds that
 * commonly vary between accents (vowel pairs like ship/sheep and bed/bad, th/t/d/f, r/l, v/w,
 * dropped or rolled r, final consonants), plus numbers, names and everyday messaging phrases.
 *
 * For other languages, or for names and jargon the user actually uses, the training screen also
 * lets the user type their own phrases, which are usually the most valuable samples.
 */
object TrainingPrompts {
    val english: List<String> = listOf(
        "The quick brown fox jumps over the lazy dog.",
        "Can you send me the address before three thirty this afternoon?",
        "I think the weather will be better on Thursday than on Tuesday.",
        "She sells fresh fish at the market near the ship yard.",
        "Please leave the sheep in the field and lock the gate.",
        "We had a bad night, so I went back to bed early.",
        "The very first van arrived with a full load of wine.",
        "Their car is parked over there, and they're running late.",
        "Running late, be there in about twenty minutes.",
        "Could you pick up milk, bread, eggs and a bag of rice?",
        "My phone number ends in four, eight, six, zero.",
        "Let's meet at the coffee shop on the corner of Fifth and Main.",
        "Thanks so much, I really appreciate your help with this.",
        "The thirty three thieves thought that they thrilled the throne.",
        "Light the lamp and read the letter out loud.",
        "Rural roads are rarely repaired in the early spring.",
        "Water, butter and a little bit of salt is all you need.",
        "The schedule for the meeting was changed again yesterday.",
        "I'll call you tomorrow morning around half past nine.",
        "Did you get the message I sent you last night?",
        "The price went up to forty five dollars and ninety nine cents.",
        "Happy birthday! I hope you have a wonderful day.",
        "Can we reschedule our appointment to next Wednesday?",
        "The pilot said the flight would land at gate fourteen.",
        "Vivid violets and white roses grew by the window.",
        "He asked whether the hotel had a pool and free parking.",
        "Put the pot of hot soup on the stove and stir it slowly.",
        "Turn left at the second traffic light, then go straight.",
        "Our neighbor's dog barks every time the doorbell rings.",
        "I'm not sure, let me check and get back to you."
    )

    fun forLanguage(languageCode: String): List<String> = when (languageCode) {
        "en" -> english
        else -> emptyList()
    }
}
