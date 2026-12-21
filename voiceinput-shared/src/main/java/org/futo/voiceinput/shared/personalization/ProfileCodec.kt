package org.futo.voiceinput.shared.personalization

import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.booleanOrNull
import kotlinx.serialization.json.buildJsonArray
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.intOrNull
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.longOrNull
import kotlinx.serialization.json.put

/**
 * Reads and writes the voice profile (profile.json) and backup metadata with kotlinx.serialization.
 *
 * Missing fields fall back to defaults and unknown fields are ignored, so files written by older
 * or newer versions still load. [decode] reports the file's version so callers can re-learn
 * older profiles with the current rules.
 */
object ProfileCodec {
    /** Bump when learning rules change; older profiles are rebuilt from their samples on load. */
    const val PROFILE_VERSION = 3

    private val compact = Json
    private val pretty = Json { prettyPrint = true }

    data class Decoded(val profile: VoiceProfile, val version: Int)

    fun encode(p: VoiceProfile, prettyPrint: Boolean = false): String {
        val obj = buildJsonObject {
            put("version", PROFILE_VERSION)
            put("vocabulary", JsonArray(p.vocabulary.map { JsonPrimitive(it) }))
            put("corrections", buildJsonArray {
                p.corrections.forEach { c ->
                    add(buildJsonObject {
                        put("heard", c.heard); put("intended", c.intended); put("count", c.count)
                        put("manual", c.manual); put("enabled", c.enabled); put("useCount", c.useCount)
                        put("confirmed", c.confirmed)
                    })
                }
            })
            put("saidCounts", JsonObject(p.saidCounts.mapValues { JsonPrimitive(it.value) }))
            put("editsLearned", p.editsLearned)
            put("rejected", JsonArray(p.rejected.map { JsonPrimitive(it) }))
            put("samples", buildJsonArray {
                p.samples.forEach { s ->
                    add(buildJsonObject {
                        put("id", s.id); put("reference", s.reference)
                        put("raw", s.rawTranscript); put("personalized", s.personalizedTranscript)
                        put("audio", s.audioFile); put("timestamp", s.timestamp)
                        put("source", s.source); put("session", s.session); put("approved", s.approved)
                    })
                }
            })
        }
        return (if (prettyPrint) pretty else compact).encodeToString(JsonElement.serializer(), obj)
    }

    /** @throws IllegalArgumentException if the text isn't a profile JSON object */
    fun decode(text: String): Decoded {
        val o = try {
            compact.parseToJsonElement(text).jsonObject
        } catch (e: Exception) {
            throw IllegalArgumentException("Not a voice profile file", e)
        }

        val corrections = o.array("corrections").mapNotNull { el ->
            val c = el as? JsonObject ?: return@mapNotNull null
            Correction(
                heard = c.str("heard") ?: return@mapNotNull null,
                intended = c.str("intended") ?: return@mapNotNull null,
                count = c.int("count") ?: 1,
                manual = c.bool("manual") ?: false,
                enabled = c.bool("enabled") ?: true,
                useCount = c.int("useCount") ?: 0,
                confirmed = c.bool("confirmed") ?: false
            )
        }
        val samples = o.array("samples").mapNotNull { el ->
            val s = el as? JsonObject ?: return@mapNotNull null
            TrainingSample(
                id = s.str("id") ?: return@mapNotNull null,
                reference = s.str("reference") ?: return@mapNotNull null,
                rawTranscript = s.str("raw") ?: "",
                personalizedTranscript = s.str("personalized") ?: "",
                audioFile = s.str("audio"),
                timestamp = s.long("timestamp") ?: 0L,
                source = s.str("source") ?: TrainingSample.SOURCE_TRAINING,
                session = s.str("session") ?: "",
                approved = s.bool("approved") ?: true
            )
        }
        val said = (o["saidCounts"] as? JsonObject)
            ?.mapNotNull { (k, v) -> (v as? JsonPrimitive)?.intOrNull?.let { k to it } }?.toMap()
            ?: emptyMap()

        return Decoded(
            profile = VoiceProfile(
                vocabulary = o.array("vocabulary").mapNotNull { (it as? JsonPrimitive)?.contentOrNull },
                corrections = corrections,
                samples = samples,
                saidCounts = said,
                editsLearned = o.int("editsLearned") ?: 0,
                rejected = o.array("rejected").mapNotNull { (it as? JsonPrimitive)?.contentOrNull }.toSet()
            ),
            version = o.int("version") ?: 1
        )
    }

    /** backup-info.json written into backup zips. */
    fun backupInfo(p: VoiceProfile, createdMillis: Long): String = pretty.encodeToString(
        JsonElement.serializer(),
        buildJsonObject {
            put("format", ProfileBackup.FORMAT)
            put("version", ProfileBackup.FORMAT_VERSION)
            put("profileVersion", PROFILE_VERSION)
            put("created", createdMillis)
            put("recordings", p.samples.size)
            put("corrections", p.corrections.size)
        }
    )

    private fun JsonObject.prim(key: String): JsonPrimitive? =
        (this[key] as? JsonPrimitive)?.takeIf { it !is JsonNull }
    private fun JsonObject.str(key: String): String? = prim(key)?.contentOrNull
    private fun JsonObject.int(key: String): Int? = prim(key)?.intOrNull
    private fun JsonObject.long(key: String): Long? = prim(key)?.longOrNull
    private fun JsonObject.bool(key: String): Boolean? = prim(key)?.booleanOrNull
    private fun JsonObject.array(key: String): List<JsonElement> =
        (this[key] as? JsonArray)?.jsonArray ?: emptyList()
}
