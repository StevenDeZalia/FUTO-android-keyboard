package org.futo.voiceinput.shared.personalization

import android.content.Context
import java.io.DataOutputStream
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.nio.ByteBuffer
import java.nio.ByteOrder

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
        const val PROFILE_VERSION = ProfileCodec.PROFILE_VERSION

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
            val (profile, version) = ProfileCodec.decode(profileFile.readText())
            if (version < PROFILE_VERSION) {
                // Re-learn from the stored samples with the current rules (v2: number formatting
                // such as "330" vs "three thirty" is no longer treated as a mishearing; v3: neither
                // are contractions or compounds such as "they're" vs "they are").
                PersonalizationEngine.rebuild(profile).also { writeToDisk(it) }
            } else profile
        }
    } catch (e: Exception) {
        e.printStackTrace()
        VoiceProfile()
    }

    private fun writeToDisk(profile: VoiceProfile) {
        val tmp = File(root, "profile.json.tmp")
        tmp.writeText(ProfileCodec.encode(profile))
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

    fun confirm(c: Correction): VoiceProfile = update { PersonalizationEngine.confirm(it, c) }

    fun reject(c: Correction): VoiceProfile {
        var clips: List<TrainingSample> = emptyList()
        val next = update { p -> PersonalizationEngine.reject(p, c).also { clips = it.second }.first }
        clips.forEach { s -> s.audioFile?.let { File(audioDir, it).delete() } }
        return next
    }

    /** Writes 16 kHz mono float samples (-1..1) as a 16-bit PCM WAV file. Returns the file name. */
    fun writeWav(id: String, samples: FloatArray): String {
        val name = "$id.wav"
        writeWav(File(audioDir, name), samples)
        return name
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
