package org.futo.voiceinput.shared.personalization

/**
 * Backup / restore of the voice profile, so a phone reset or a new phone doesn't mean
 * re-training from scratch.
 *
 * A backup is a .zip containing:
 *   backup-info.json   {"format": "futo-voice-profile-backup", "version": 1, ...}
 *   profile.json       the complete profile (all samples, corrections, review decisions)
 *   audio/<name>.wav   the training recordings and correction clips
 *
 * Restoring also accepts the "Export recordings for fine-tuning" zip (it has profile.json too).
 *
 * Pure Kotlin (no Android) so the merge and validation rules can be unit tested.
 */
object ProfileBackup {
    const val FORMAT = "futo-voice-profile-backup"
    const val FORMAT_VERSION = 1

    const val MAX_AUDIO_FILE_BYTES = 20L * 1024 * 1024       // a 30 s clip is ~1 MB
    const val MAX_TOTAL_BYTES = 2L * 1024 * 1024 * 1024       // 2 GB
    const val MAX_ENTRIES = 20_000

    private val audioName = Regex("^[A-Za-z0-9_-]{1,80}\\.wav$")

    /** What a zip entry is, or null if it must be ignored (unknown, or an unsafe path). */
    sealed class Entry {
        object Info : Entry()
        object Profile : Entry()
        data class Audio(val fileName: String) : Entry()
    }

    /**
     * Only three kinds of entries are accepted, by exact name. Anything else, including paths
     * with "..", absolute paths or nested folders, is ignored, so a crafted zip can't write
     * outside the profile's own folder.
     */
    fun classify(entryName: String): Entry? {
        val n = entryName.replace('\\', '/')
        return when {
            n == "backup-info.json" -> Entry.Info
            n == "profile.json" -> Entry.Profile
            n.startsWith("audio/") && audioName.matches(n.removePrefix("audio/")) ->
                Entry.Audio(n.removePrefix("audio/"))
            else -> null
        }
    }

    /** Valid 16-bit PCM WAV header (what the keyboard writes). */
    fun looksLikeWav(header: ByteArray): Boolean =
        header.size >= 12 &&
            header[0] == 'R'.code.toByte() && header[1] == 'I'.code.toByte() &&
            header[2] == 'F'.code.toByte() && header[3] == 'F'.code.toByte() &&
            header[8] == 'W'.code.toByte() && header[9] == 'A'.code.toByte() &&
            header[10] == 'V'.code.toByte() && header[11] == 'E'.code.toByte()

    /**
     * Prepares a restored profile: drops references to audio that wasn't in the backup (the
     * sample is kept for learning, just without audio) and re-learns everything with the
     * current rules, so backups from older app versions are upgraded.
     */
    fun prepareRestored(profile: VoiceProfile, availableAudio: Set<String>): VoiceProfile =
        PersonalizationEngine.rebuild(profile.copy(samples = profile.samples.map {
            if (it.audioFile != null && it.audioFile !in availableAudio) it.copy(audioFile = null) else it
        }))

    /**
     * Combines the profile already on this phone with a restored one (e.g. two phones trained
     * separately). Recordings are combined (the same recording is never counted twice), everyday
     * evidence is added up, and the user's decisions are kept: a correction confirmed on either
     * phone stays confirmed, one rejected or switched off on either phone stays so.
     */
    fun merge(current: VoiceProfile, restored: VoiceProfile): VoiceProfile {
        val ids = current.samples.map { it.id }.toSet()
        val samples = current.samples + restored.samples.filter { it.id !in ids }

        val rejected = current.rejected + restored.rejected
        val byKey = LinkedHashMap<String, Correction>()
        for (c in current.corrections + restored.corrections) {
            val k = pairKey(c.heard, c.intended)
            if (k in rejected) continue
            val prev = byKey[k]
            byKey[k] = if (prev == null) c else prev.copy(
                useCount = prev.useCount + c.useCount,
                manual = prev.manual || c.manual,
                confirmed = prev.confirmed || c.confirmed,
                enabled = prev.enabled && c.enabled
            )
        }

        val said = current.saidCounts.toMutableMap()
        restored.saidCounts.forEach { (k, v) -> said[k] = (said[k] ?: 0) + v }

        val merged = VoiceProfile(
            vocabulary = (current.vocabulary + restored.vocabulary).distinctBy { it.lowercase() },
            corrections = byKey.values.toList(),
            samples = samples,
            saidCounts = said,
            editsLearned = current.editsLearned + restored.editsLearned,
            rejected = rejected
        )
        // Training counts are recomputed from the combined recordings
        return PersonalizationEngine.rebuild(merged)
    }
}
