package org.futo.voiceinput.shared.personalization

import android.content.Context
import org.json.JSONArray
import org.json.JSONObject
import java.io.DataOutputStream
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.io.InputStream
import java.io.OutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.zip.ZipEntry
import java.util.zip.ZipInputStream
import java.util.zip.ZipOutputStream

/**
 * File-backed storage for the voice profile and training audio in the app's private storage.
 * Nothing leaves the device unless the user explicitly exports the dataset.
 *
 * All instances share one process-wide [ProfileRepository], so every update is applied to the
 * latest state atomically (no stale read-modify-write between the settings UI, a training session
 * and background learning).
 */
class VoiceProfileStore(context: Context) {
    private val root = File(context.filesDir, "voice_profile").apply { mkdirs() }
    private val profileFile = File(root, "profile.json")
    val audioDir = File(root, "audio").apply { mkdirs() }

    companion object {
        /** Bump when learning rules change; older profiles are rebuilt from their samples on load. */
        const val PROFILE_VERSION = 4

        private val initLock = Any()

        @Volatile
        private var repo: ProfileRepository? = null

        /** Cheap accessor for the voice input path; reads from disk at most once per process. */
        fun current(context: Context): VoiceProfile = VoiceProfileStore(context).repository.current
    }

    val repository: ProfileRepository = repo ?: synchronized(initLock) {
        repo ?: ProfileRepository(
            initial = readFromDisk(),
            persist = ::writeToDisk,
            deleteAudio = { name -> File(audioDir, name).delete() }
        ).also { repo = it }
    }

    val state get() = repository.state
    val current: VoiceProfile get() = repository.current
    val generation: Long get() = repository.generation

    fun update(transform: (VoiceProfile) -> VoiceProfile): VoiceProfile = repository.update(transform)

    private fun readFromDisk(): VoiceProfile = try {
        if (!profileFile.exists()) VoiceProfile() else {
            val json = JSONObject(profileFile.readText())
            val profile = decode(json)
            if (json.optInt("version", 1) < PROFILE_VERSION) {
                // Re-learn from the stored samples with the current rules (v2: number formatting
                // such as "330" vs "three thirty" is no longer treated as a mishearing; v3: neither
                // are contractions or compounds such as "they're" vs "they are"; v4: accent-check
                // recordings no longer create corrections such as "pair" -> "pear").
                PersonalizationEngine.rebuild(profile).also { writeToDisk(it) }
            } else profile
        }
    } catch (e: Exception) {
        e.printStackTrace()
        VoiceProfile()
    }

    private fun writeToDisk(profile: VoiceProfile) {
        val tmp = File(root, "profile.json.tmp")
        tmp.writeText(encode(profile).toString())
        if (!tmp.renameTo(profileFile)) throw java.io.IOException("Could not save voice profile")
    }

    /** Deletes all recordings and everything learned; cancels the effect of in-flight work. */
    fun clear() {
        repository.reset()
        audioDir.listFiles()?.forEach { it.delete() } // also removes any orphaned files
    }

    fun deleteSample(id: String): VoiceProfile = repository.deleteSamples { it.id == id }

    /** Writes the audio and adds a read-aloud training sample, learning from it atomically. */
    fun addTrainingSample(sample: TrainingSample, audio: FloatArray?): VoiceProfile {
        val file = audio?.let { writeWav(sample.id, it) }
        return update { PersonalizationEngine.learn(it, sample.copy(audioFile = file)) }
    }

    /**
     * Learns from an everyday dictation. Only the corrected word pairs and counters are persisted;
     * [intended] and [raw] are used in memory and then discarded.
     */
    fun learnFromUse(intended: String, raw: String): VoiceProfile =
        update { PersonalizationEngine.learnFromUse(it, intended, raw) }

    /**
     * Stores a verified clip of corrected words (opt-in). It is only approved for export once the
     * user has confirmed the correction. Dropped if the user reset the profile since
     * [expectedGeneration]. Keeps at most [maxClips], deleting the oldest first.
     */
    fun addClip(
        expectedGeneration: Long, id: String, heard: String, intended: String,
        clip: FloatArray, session: String, maxClips: Int = 1000
    ): Boolean = repository.withGeneration(expectedGeneration) {
        val key = pairKey(heard, intended)
        val profile = repository.current
        if (key in profile.rejected) return@withGeneration false
        if (profile.corrections.none { pairKey(it.heard, it.intended) == key }) return@withGeneration false
        val confirmed = profile.corrections.any { pairKey(it.heard, it.intended) == key && it.confirmed }

        val file = writeWav(id, clip)
        var dropped: List<TrainingSample> = emptyList()
        update { p ->
            var next = p.copy(samples = p.samples + TrainingSample(
                id = id, reference = intended, rawTranscript = heard, personalizedTranscript = heard,
                audioFile = file, timestamp = System.currentTimeMillis(),
                source = TrainingSample.SOURCE_CLIP, session = session, approved = confirmed
            ))
            val clips = next.samples.filter { it.source == TrainingSample.SOURCE_CLIP }
            if (clips.size > maxClips) {
                dropped = clips.sortedBy { it.timestamp }.take(clips.size - maxClips)
                next = next.copy(samples = next.samples - dropped.toSet())
            }
            next
        }
        dropped.forEach { s -> s.audioFile?.let { File(audioDir, it).delete() } }
        true
    } ?: false

    /** Deletes all clips learned from everyday corrections (keeps the learned word pairs). */
    fun deleteClips(): VoiceProfile = repository.deleteSamples { it.source == TrainingSample.SOURCE_CLIP }

    fun confirm(c: Correction): VoiceProfile = update { PersonalizationEngine.confirm(it, c) }

    fun reject(c: Correction): VoiceProfile {
        var clips: List<TrainingSample> = emptyList()
        val next = update { p -> PersonalizationEngine.reject(p, c).also { clips = it.second }.first }
        clips.forEach { s -> s.audioFile?.let { File(audioDir, it).delete() } }
        return next
    }

    fun audioFile(sample: TrainingSample): File? = sample.audioFile?.let { File(audioDir, it) }?.takeIf { it.exists() }

    /** Writes 16 kHz mono float samples (-1..1) as a 16-bit PCM WAV file. Returns the file name. */
    fun writeWav(id: String, samples: FloatArray): String {
        val name = "$id.wav"
        writeWav(File(audioDir, name), samples)
        return name
    }

    /**
     * Exports recordings in the Hugging Face "audiofolder" layout:
     *   metadata.csv  (file_name,transcription,source,session)
     *   audio/<id>.wav
     *   profile.json  (learned vocabulary and corrections)
     * Correction clips are only included once the user has approved them.
     * The zip can be loaded directly with `datasets.load_dataset("audiofolder", data_dir=...)`.
     */
    fun exportDataset(out: OutputStream) {
        val profile = current
        ZipOutputStream(out).use { zip ->
            val csv = StringBuilder("file_name,transcription,source,session\n")
            for (s in profile.samples) {
                if (!s.approved) continue
                val audio = s.audioFile?.let { File(audioDir, it) } ?: continue
                if (!audio.exists()) continue
                zip.putNextEntry(ZipEntry("audio/${audio.name}"))
                audio.inputStream().use { it.copyTo(zip) }
                zip.closeEntry()
                csv.append("audio/${audio.name},").append(csvEscape(s.reference))
                    .append(',').append(s.source).append(',').append(csvEscape(s.session)).append('\n')
            }
            zip.putNextEntry(ZipEntry("metadata.csv"))
            zip.write(csv.toString().toByteArray(Charsets.UTF_8))
            zip.closeEntry()

            zip.putNextEntry(ZipEntry("profile.json"))
            zip.write(encode(profile.copy(samples = profile.samples.filter { it.approved })).toString(2).toByteArray(Charsets.UTF_8))
            zip.closeEntry()
        }
    }

    // ---------------------------------------------------------------- backup / restore

    data class RestoreResult(val recordings: Int, val corrections: Int, val recordingsWithoutAudio: Int)

    /**
     * Writes a complete backup: every recording, every learned correction and the user's review
     * decisions. Restore it with [restoreBackup] after a phone reset or on a new phone.
     */
    fun exportBackup(out: OutputStream) {
        val profile = current
        ZipOutputStream(out).use { zip ->
            zip.putNextEntry(ZipEntry("backup-info.json"))
            zip.write(JSONObject().apply {
                put("format", ProfileBackup.FORMAT)
                put("version", ProfileBackup.FORMAT_VERSION)
                put("profileVersion", PROFILE_VERSION)
                put("created", System.currentTimeMillis())
                put("recordings", profile.samples.size)
                put("corrections", profile.corrections.size)
            }.toString(2).toByteArray(Charsets.UTF_8))
            zip.closeEntry()

            for (s in profile.samples) {
                val audio = s.audioFile?.let { File(audioDir, it) } ?: continue
                if (!audio.exists() || ProfileBackup.classify("audio/${audio.name}") == null) continue
                zip.putNextEntry(ZipEntry("audio/${audio.name}"))
                audio.inputStream().use { it.copyTo(zip) }
                zip.closeEntry()
            }

            zip.putNextEntry(ZipEntry("profile.json"))
            zip.write(encode(profile).toString().toByteArray(Charsets.UTF_8))
            zip.closeEntry()
        }
    }

    /**
     * Restores a backup made by [exportBackup] (or the fine-tuning export, which also contains
     * profile.json). With [merge] the backup is combined with what is already on this phone;
     * otherwise it replaces it. The zip is fully validated and staged before anything changes,
     * so a broken file leaves the current profile untouched.
     */
    fun restoreBackup(input: InputStream, merge: Boolean): RestoreResult {
        val staging = File(root, "restore-staging")
        staging.deleteRecursively()
        staging.mkdirs()
        try {
            var profileJson: String? = null
            var totalBytes = 0L
            var entries = 0
            ZipInputStream(input).use { zip ->
                while (true) {
                    val e = zip.nextEntry ?: break
                    if (++entries > ProfileBackup.MAX_ENTRIES) throw IOException("The backup contains too many files.")
                    if (e.isDirectory) continue
                    when (val kind = ProfileBackup.classify(e.name)) {
                        ProfileBackup.Entry.Profile ->
                            profileJson = readLimited(zip, 64L * 1024 * 1024).toString(Charsets.UTF_8)
                        is ProfileBackup.Entry.Audio -> {
                            val f = File(staging, kind.fileName)
                            val n = copyLimited(zip, f, ProfileBackup.MAX_AUDIO_FILE_BYTES)
                            totalBytes += n
                            if (totalBytes > ProfileBackup.MAX_TOTAL_BYTES) throw IOException("The backup is too large.")
                            val header = ByteArray(12)
                            val read = f.inputStream().use { it.read(header) }
                            if (read < 12 || !ProfileBackup.looksLikeWav(header)) f.delete()
                        }
                        else -> {} // backup-info.json and anything unexpected are not needed
                    }
                }
            }

            val json = profileJson ?: throw IOException("This file isn't a voice profile backup (it has no profile.json).")
            val decoded = try { decode(JSONObject(json)) } catch (e: Exception) {
                throw IOException("The backup's profile.json could not be read.", e)
            }
            val available = staging.list()?.toSet() ?: emptySet()
            val restored = ProfileBackup.prepareRestored(decoded, available)
            val referenced = restored.samples.mapNotNull { it.audioFile }.toSet()

            fun moveAudioIn() {
                for (name in referenced) {
                    val src = File(staging, name)
                    val dst = File(audioDir, name)
                    if (!src.exists() || dst.exists()) continue
                    if (!src.renameTo(dst)) src.copyTo(dst, overwrite = false)
                }
            }

            val result = if (merge) {
                moveAudioIn()
                update { ProfileBackup.merge(it, restored) }
            } else {
                // Replace: clear the current profile (also cancels in-flight background work)
                clear()
                moveAudioIn()
                update { restored }
            }
            return RestoreResult(
                recordings = result.samples.size,
                corrections = result.corrections.size,
                recordingsWithoutAudio = restored.samples.count { it.audioFile == null }
            )
        } finally {
            staging.deleteRecursively()
        }
    }

    private fun readLimited(input: InputStream, limit: Long): ByteArray {
        val out = java.io.ByteArrayOutputStream()
        val buf = ByteArray(64 * 1024)
        var total = 0L
        while (true) {
            val n = input.read(buf)
            if (n < 0) break
            total += n
            if (total > limit) throw IOException("A file in the backup is too large.")
            out.write(buf, 0, n)
        }
        return out.toByteArray()
    }

    private fun copyLimited(input: InputStream, dest: File, limit: Long): Long {
        var total = 0L
        dest.outputStream().use { out ->
            val buf = ByteArray(64 * 1024)
            while (true) {
                val n = input.read(buf)
                if (n < 0) break
                total += n
                if (total > limit) throw IOException("A recording in the backup is too large.")
                out.write(buf, 0, n)
            }
        }
        return total
    }

    private fun csvEscape(s: String): String = "\"" + s.replace("\"", "\"\"").replace('\n', ' ') + "\""

    private fun encode(p: VoiceProfile): JSONObject = JSONObject().apply {
        put("version", PROFILE_VERSION)
        put("vocabulary", JSONArray(p.vocabulary))
        put("corrections", JSONArray().apply {
            p.corrections.forEach {
                put(JSONObject().apply {
                    put("heard", it.heard); put("intended", it.intended); put("count", it.count)
                    put("manual", it.manual); put("enabled", it.enabled); put("useCount", it.useCount)
                    put("confirmed", it.confirmed)
                })
            }
        })
        put("saidCounts", JSONObject().apply { p.saidCounts.forEach { (k, v) -> put(k, v) } })
        put("editsLearned", p.editsLearned)
        put("rejected", JSONArray(p.rejected.toList()))
        put("samples", JSONArray().apply {
            p.samples.forEach {
                put(JSONObject().apply {
                    put("id", it.id); put("reference", it.reference)
                    put("raw", it.rawTranscript); put("personalized", it.personalizedTranscript)
                    put("audio", it.audioFile ?: JSONObject.NULL); put("timestamp", it.timestamp)
                    put("source", it.source); put("session", it.session); put("approved", it.approved)
                })
            }
        })
    }

    private fun decode(o: JSONObject): VoiceProfile {
        val vocab = o.optJSONArray("vocabulary")?.let { a -> List(a.length()) { a.getString(it) } } ?: emptyList()
        val corrections = o.optJSONArray("corrections")?.let { a ->
            List(a.length()) {
                val c = a.getJSONObject(it)
                Correction(
                    heard = c.getString("heard"), intended = c.getString("intended"),
                    count = c.optInt("count", 1), manual = c.optBoolean("manual", false),
                    enabled = c.optBoolean("enabled", true),
                    useCount = c.optInt("useCount", 0),
                    confirmed = c.optBoolean("confirmed", false)
                )
            }
        } ?: emptyList()
        val samples = o.optJSONArray("samples")?.let { a ->
            List(a.length()) {
                val s = a.getJSONObject(it)
                TrainingSample(
                    id = s.getString("id"), reference = s.getString("reference"),
                    rawTranscript = s.optString("raw", ""),
                    personalizedTranscript = s.optString("personalized", ""),
                    audioFile = if (s.isNull("audio")) null else s.optString("audio"),
                    timestamp = s.optLong("timestamp", 0L),
                    source = s.optString("source", TrainingSample.SOURCE_TRAINING),
                    session = s.optString("session", ""),
                    approved = s.optBoolean("approved", true)
                )
            }
        } ?: emptyList()
        val said = o.optJSONObject("saidCounts")?.let { obj ->
            obj.keys().asSequence().associateWith { obj.optInt(it, 0) }
        } ?: emptyMap()
        val rejected = o.optJSONArray("rejected")?.let { a -> List(a.length()) { a.getString(it) }.toSet() } ?: emptySet()
        return VoiceProfile(vocab, corrections, samples, said, o.optInt("editsLearned", 0), rejected)
    }
}

fun writeWav(file: File, samples: FloatArray, sampleRate: Int = 16000) {
    val pcm = ByteBuffer.allocate(samples.size * 2).order(ByteOrder.LITTLE_ENDIAN)
    for (f in samples) pcm.putShort((f.coerceIn(-1f, 1f) * Short.MAX_VALUE).toInt().toShort())
    val dataSize = samples.size * 2

    DataOutputStream(FileOutputStream(file)).use { out ->
        val header = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN)
        header.put("RIFF".toByteArray()); header.putInt(36 + dataSize)
        header.put("WAVE".toByteArray())
        header.put("fmt ".toByteArray()); header.putInt(16)
        header.putShort(1) // PCM
        header.putShort(1) // mono
        header.putInt(sampleRate)
        header.putInt(sampleRate * 2) // byte rate
        header.putShort(2) // block align
        header.putShort(16) // bits per sample
        header.put("data".toByteArray()); header.putInt(dataSize)
        out.write(header.array())
        out.write(pcm.array())
    }
}
