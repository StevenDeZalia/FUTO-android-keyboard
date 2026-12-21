package org.futo.voiceinput.shared.personalization

import android.content.Context
import org.futo.voiceinput.shared.types.InferenceState
import org.futo.voiceinput.shared.types.Language
import org.futo.voiceinput.shared.types.ModelInferenceCallback
import org.futo.voiceinput.shared.types.ModelLoader
import org.futo.voiceinput.shared.whisper.DecodingConfiguration
import org.futo.voiceinput.shared.whisper.ModelManager
import org.futo.voiceinput.shared.whisper.MultiModelRunConfiguration
import org.futo.voiceinput.shared.whisper.MultiModelRunner
import org.futo.voiceinput.shared.whisper.isBlankResult

/** Small helper to transcribe audio outside the voice input window (training and clip checks). */
class PersonalTranscriber(context: Context) {
    private val modelManager = ModelManager(context)
    private val runner = MultiModelRunner(modelManager)

    private val callback = object : ModelInferenceCallback {
        override fun updateStatus(state: InferenceState) {}
        override fun languageDetected(language: Language) {}
        override fun partialResult(string: String) {}
    }

    suspend fun transcribe(
        samples: FloatArray,
        model: ModelLoader,
        languages: Set<Language>,
        glossary: List<String> = emptyList(),
        corrections: List<Correction> = emptyList()
    ): String {
        val result = runner.run(
            samples,
            MultiModelRunConfiguration(primaryModel = model, languageSpecificModels = emptyMap()),
            DecodingConfiguration(
                glossary = glossary,
                languages = languages,
                suppressSymbols = false,
                personalCorrections = corrections
            ),
            callback
        ).trim()
        return if (isBlankResult(result)) "" else result
    }

    fun cancel() = modelManager.cancelAll()

    suspend fun close() = modelManager.cleanUp()
}
