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
     * Adds a sample learned from everyday dictation and keeps at most [maxLearned] of them,
     * dropping the oldest (and their audio) first. Guided/custom training samples are never pruned.
     */
    fun addLearnedSample(sample: TrainingSample, maxLearned: Int = 500): VoiceProfile = synchronized(lock) {
        var profile = cached ?: load()
        profile = PersonalizationEngine.learn(profile, sample)

        val learned = profile.samples.filter { it.source == TrainingSample.SOURCE_CORRECTION }
        if (learned.size > maxLearned) {
            val drop = learned.sortedBy { it.timestamp }.take(learned.size - maxLearned).toSet()
            drop.forEach { s -> s.audioFile?.let { File(audioDir, it).delete() } }
            profile = PersonalizationEngine.rebuild(profile.copy(samples = profile.samples - drop))
        }
        save(profile)
        profile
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
                    put("manual", it.manual); put("enabled", it.enabled)
                })
            }
        })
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
                    enabled = c.optBoolean("enabled", true)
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
        return VoiceProfile(vocab, corrections, samples)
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
