package org.futo.voiceinput.shared.personalization

import android.content.Context
import org.json.JSONArray
import org.json.JSONObject
import java.io.DataOutputStream
import java.io.File
import java.io.FileOutputStream
import java.io.OutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream

/**
 * Stores the user's voice profile and training recordings in the app's private storage.
 * Nothing leaves the device unless the user explicitly exports the dataset.
 */
class VoiceProfileStore(context: Context) {
    private val root = File(context.filesDir, "voice_profile").apply { mkdirs() }
    private val profileFile = File(root, "profile.json")
    val audioDir = File(root, "audio").apply { mkdirs() }

    companion object {
        private val lock = Any()

        @Volatile
        private var cached: VoiceProfile? = null

        /** Cheap accessor for the voice input path; reads from disk at most once per process. */
        fun current(context: Context): VoiceProfile =
            cached ?: synchronized(lock) { cached ?: VoiceProfileStore(context).load() }
    }

    fun load(): VoiceProfile = synchronized(lock) {
        val profile = try {
            if (profileFile.exists()) decode(JSONObject(profileFile.readText())) else VoiceProfile()
        } catch (e: Exception) {
            e.printStackTrace()
            VoiceProfile()
        }
        cached = profile
        profile
    }

    fun save(profile: VoiceProfile) = synchronized(lock) {
        val tmp = File(root, "profile.json.tmp")
        tmp.writeText(encode(profile).toString())
        tmp.renameTo(profileFile)
        cached = profile
    }

    fun clear() = synchronized(lock) {
        audioDir.listFiles()?.forEach { it.delete() }
        profileFile.delete()
        cached = VoiceProfile()
    }

    fun deleteSample(profile: VoiceProfile, id: String): VoiceProfile {
        val sample = profile.samples.firstOrNull { it.id == id } ?: return profile
        sample.audioFile?.let { File(audioDir, it).delete() }
        val updated = PersonalizationEngine.rebuild(profile.copy(samples = profile.samples - sample))
        save(updated)
        return updated
    }

    /**
     * Learns from an everyday dictation. Only the corrected word pairs and counters are persisted;
     * [intended] and [raw] are used in memory and then discarded.
     */
    fun learnFromUse(intended: String, raw: String): VoiceProfile = synchronized(lock) {
        val updated = PersonalizationEngine.learnFromUse(cached ?: load(), intended, raw)
        save(updated)
        updated
    }

    /**
     * Stores a verified clip of corrected words (opt-in). Keeps at most [maxClips], deleting the
     * oldest clips and their audio first. Correction counts are not changed here; the word pair
     * was already learned by [learnFromUse].
     */
    fun addClip(id: String, heard: String, intended: String, clip: FloatArray, maxClips: Int = 1000) = synchronized(lock) {
        val file = writeWav(id, clip)
        var profile = cached ?: load()
        profile = profile.copy(samples = profile.samples + TrainingSample(
            id = id, reference = intended, rawTranscript = heard, personalizedTranscript = heard,
            audioFile = file, timestamp = System.currentTimeMillis(), source = TrainingSample.SOURCE_CLIP
        ))
        val clips = profile.samples.filter { it.source == TrainingSample.SOURCE_CLIP }
        if (clips.size > maxClips) {
            val drop = clips.sortedBy { it.timestamp }.take(clips.size - maxClips).toSet()
            drop.forEach { s -> s.audioFile?.let { File(audioDir, it).delete() } }
            profile = profile.copy(samples = profile.samples - drop)
        }
        save(profile)
    }

    /** Deletes all clips learned from everyday corrections (keeps the learned word pairs). */
    fun deleteClips(): VoiceProfile = synchronized(lock) {
        val profile = cached ?: load()
        val clips = profile.samples.filter { it.source == TrainingSample.SOURCE_CLIP }
        clips.forEach { s -> s.audioFile?.let { File(audioDir, it).delete() } }
        val updated = profile.copy(samples = profile.samples - clips.toSet())
        save(updated)
        updated
    }

    /** Writes 16 kHz mono float samples (-1..1) as a 16-bit PCM WAV file. Returns the file name. */
    fun writeWav(id: String, samples: FloatArray): String {
        val name = "$id.wav"
        writeWav(File(audioDir, name), samples)
        return name
    }

    /**
     * Exports all recordings in the Hugging Face "audiofolder" layout:
     *   metadata.csv  (file_name,transcription)
     *   audio/<id>.wav
     *   profile.json  (learned vocabulary and corrections)
     * The zip can be loaded directly with `datasets.load_dataset("audiofolder", data_dir=...)`.
     */
    fun exportDataset(profile: VoiceProfile, out: OutputStream) {
        ZipOutputStream(out).use { zip ->
            val csv = StringBuilder("file_name,transcription\n")
            for (s in profile.samples) {
                val audio = s.audioFile?.let { File(audioDir, it) } ?: continue
                if (!audio.exists()) continue
                zip.putNextEntry(ZipEntry("audio/${audio.name}"))
                audio.inputStream().use { it.copyTo(zip) }
                zip.closeEntry()
                csv.append("audio/${audio.name},").append(csvEscape(s.reference)).append('\n')
            }
            zip.putNextEntry(ZipEntry("metadata.csv"))
            zip.write(csv.toString().toByteArray(Charsets.UTF_8))
            zip.closeEntry()

            zip.putNextEntry(ZipEntry("profile.json"))
            zip.write(encode(profile).toString(2).toByteArray(Charsets.UTF_8))
            zip.closeEntry()
        }
    }

    private fun csvEscape(s: String): String = "\"" + s.replace("\"", "\"\"").replace('\n', ' ') + "\""

    private fun encode(p: VoiceProfile): JSONObject = JSONObject().apply {
        put("version", 1)
        put("vocabulary", JSONArray(p.vocabulary))
        put("corrections", JSONArray().apply {
            p.corrections.forEach {
                put(JSONObject().apply {
                    put("heard", it.heard); put("intended", it.intended); put("count", it.count)
                    put("manual", it.manual); put("enabled", it.enabled); put("useCount", it.useCount)
                })
            }
        })
        put("saidCounts", JSONObject().apply { p.saidCounts.forEach { (k, v) -> put(k, v) } })
        put("editsLearned", p.editsLearned)
        put("samples", JSONArray().apply {
            p.samples.forEach {
                put(JSONObject().apply {
                    put("id", it.id); put("reference", it.reference)
                    put("raw", it.rawTranscript); put("personalized", it.personalizedTranscript)
                    put("audio", it.audioFile ?: JSONObject.NULL); put("timestamp", it.timestamp)
                    put("source", it.source)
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
                    useCount = c.optInt("useCount", 0)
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
                    source = s.optString("source", TrainingSample.SOURCE_TRAINING)
                )
            }
        } ?: emptyList()
        val said = o.optJSONObject("saidCounts")?.let { obj ->
            obj.keys().asSequence().associateWith { obj.optInt(it, 0) }
        } ?: emptyMap()
        return VoiceProfile(vocab, corrections, samples, said, o.optInt("editsLearned", 0))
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
