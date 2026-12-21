package org.futo.inputmethod.latin.uix.voice

import android.content.Context
import android.view.inputmethod.EditorInfo
import android.view.inputmethod.ExtractedTextRequest
import android.view.inputmethod.InputConnection
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.futo.inputmethod.latin.InputAttributes
import org.futo.inputmethod.latin.settings.Settings
import org.futo.inputmethod.latin.settings.SettingsValues
import org.futo.inputmethod.latin.uix.KEEP_CORRECTION_CLIPS
import org.futo.inputmethod.latin.uix.LEARN_FROM_CORRECTIONS
import org.futo.inputmethod.latin.uix.getSettingBlocking
import org.futo.voiceinput.shared.personalization.ClipLocator
import org.futo.voiceinput.shared.personalization.CorrectionDetector
import org.futo.voiceinput.shared.personalization.PersonalTranscriber
import org.futo.voiceinput.shared.personalization.PersonalizationEngine
import org.futo.voiceinput.shared.personalization.VoiceProfileStore
import org.futo.voiceinput.shared.types.Language
import org.futo.voiceinput.shared.types.ModelLoader

/**
 * Fork addition: learns from what the user does with dictated text.
 *
 *   you say something  ->  voice input suggests a transcript  ->  you fix it
 *
 * When a dictation is inserted we hold, in memory only, the raw model output, a short piece of
 * the text before it and (if the user opted in to clips) the audio. When the user leaves the
 * field, or starts another dictation, we look at what the field now contains:
 *
 *  - no change / rewritten / deleted: everything is discarded.
 *  - words were fixed: only the word pair (e.g. "few toe" -> "FUTO") and counters are saved.
 *    If clips are enabled, we also cut out the audio of only those words, verify by
 *    re-transcribing that the clip contains exactly the misheard words and nothing else, and
 *    save it labelled with the corrected words. All other audio is discarded.
 *
 * Message text is never written to storage. Learning follows the keyboard's own privacy rules
 * (see [isLearningAllowed]).
 */
object DictationLearner {
    private class Pending(
        val anchor: String,
        val committedText: String,
        val rawTranscript: String,
        var audio: FloatArray?,
        val model: ModelLoader?,
        val languages: Set<Language>,
        val timestamp: Long
    )

    @Volatile
    private var pending: Pending? = null

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)

    @Volatile
    private var clipJob: Job? = null
    @Volatile
    private var clipTranscriber: PersonalTranscriber? = null

    /** Longest a dictation is kept waiting for the user to finish editing it. */
    private const val MAX_PENDING_MS = 10 * 60 * 1000L

    /** Don't hold or process very long recordings for clips. */
    private const val MAX_AUDIO_SECONDS = 60

    /** Bounds the background work per dictation. */
    private const val MAX_CLIPS_PER_DICTATION = 2
    private const val MAX_CANDIDATES_PER_CLIP = 8

    /**
     * Uses the keyboard's own rules for when it may learn, so voice learning follows exactly the
     * same privacy decisions as typing:
     *  - the "Personalized suggestions" setting (Settings > Text Prediction) must be on, and
     *  - FUTO's per-field rule ([InputAttributes.mNoLearning]): no learning in password fields,
     *    code-editor fields, or when the app requests no personalized learning (e.g. incognito tabs).
     */
    fun isLearningAllowed(context: Context, editorInfo: EditorInfo?): Boolean {
        if (editorInfo == null) return false
        val settings: SettingsValues? = try { Settings.getInstance().current } catch (e: Exception) { null }
        if (settings == null || !settings.isPersonalizationEnabled) return false
        return !InputAttributes(editorInfo, false, context.packageName).mNoLearning
    }

    /** Called by voice input right after it commits text into the editor. */
    fun onDictationCommitted(
        context: Context,
        editorInfo: EditorInfo?,
        anchor: CharSequence?,
        committedText: String,
        rawTranscript: String?,
        audio: FloatArray?,
        model: ModelLoader?,
        languages: Set<Language>
    ) {
        discardPending()
        if (!context.getSettingBlocking(LEARN_FROM_CORRECTIONS)) return
        if (!isLearningAllowed(context, editorInfo)) return
        if (rawTranscript.isNullOrBlank() || committedText.isBlank()) return

        val keepClips = context.getSettingBlocking(KEEP_CORRECTION_CLIPS)
        val clipAudio = audio?.takeIf {
            keepClips && model != null && it.size <= MAX_AUDIO_SECONDS * ClipLocator.SAMPLE_RATE
        }

        pending = Pending(
            // Only the tail is needed to find where the dictation was inserted
            anchor = anchor?.toString()?.takeLast(40) ?: "",
            committedText = committedText,
            rawTranscript = rawTranscript,
            audio = clipAudio,
            model = model,
            languages = languages,
            timestamp = System.currentTimeMillis()
        )
    }

    private fun discardPending() {
        pending?.audio?.fill(0f)
        pending = null
    }

    /** Stops any running clip verification (e.g. because the user starts dictating again). */
    fun cancelBackgroundWork() {
        clipJob?.cancel()
        clipTranscriber?.cancel()
    }

    /**
     * Called when the user leaves the text field or starts a new dictation. Reads the field and
     * decides whether the user corrected the last dictation.
     *
     * @param allowClipExtraction false when a new dictation is starting, so that background
     *   transcription never delays it. The pending audio is then simply discarded.
     */
    fun finalize(
        context: Context,
        inputConnection: InputConnection?,
        editorInfo: EditorInfo?,
        allowClipExtraction: Boolean = true
    ) {
        val p = pending ?: return
        pending = null

        try {
            if (System.currentTimeMillis() - p.timestamp > MAX_PENDING_MS) return
            if (!isLearningAllowed(context, editorInfo)) return
            val ic = inputConnection ?: return

            val currentText = try {
                ic.getExtractedText(ExtractedTextRequest().apply { hintMaxChars = 20000 }, 0)?.text?.toString()
            } catch (e: Exception) {
                null
            } ?: return

            val reference = when (val outcome = CorrectionDetector.detect(p.anchor, p.committedText, currentText)) {
                is CorrectionDetector.Outcome.Corrected -> outcome.corrected
                is CorrectionDetector.Outcome.Confirmed -> outcome.text
                CorrectionDetector.Outcome.Unusable -> return
            }

            val raw = p.rawTranscript
            val appContext = context.applicationContext
            val store = VoiceProfileStore(appContext)
            // If the user deletes their training data while we work, results are dropped
            val generation = store.generation
            scope.launch(Dispatchers.IO) {
                try { store.learnFromUse(reference, raw) } catch (e: Exception) { e.printStackTrace() }
            }

            // Clips: only for actual corrections, only if opted in and we are not about to dictate
            val audio = p.audio
            val model = p.model
            val corrections = PersonalizationEngine.findCorrections(reference, raw).take(MAX_CLIPS_PER_DICTATION)
            if (!allowClipExtraction || audio == null || model == null || corrections.isEmpty()) return
            p.audio = null // ownership moves to the clip job, which wipes it when done

            clipJob = scope.launch {
                val transcriber = PersonalTranscriber(appContext)
                clipTranscriber = transcriber
                try {
                    val rawWords = PersonalizationEngine.normalizeWords(raw)
                    for ((i, c) in corrections.withIndex()) {
                        val candidates = ClipLocator.candidates(audio, rawWords, c.hypothesisStart, c.hypothesisEnd)
                            .take(MAX_CANDIDATES_PER_CLIP)
                        for (w in candidates) {
                            val clip = ClipLocator.slice(audio, w)
                            val heardInClip = transcriber.transcribe(clip, model, p.languages)
                            if (ClipLocator.accepts(heardInClip, c.heard)) {
                                store.addClip(
                                    expectedGeneration = generation,
                                    id = "k${p.timestamp}_$i", heard = c.heard, intended = c.intended,
                                    clip = clip, session = "clip-" + (p.timestamp / 86_400_000L)
                                )
                                break
                            }
                            clip.fill(0f)
                        }
                    }
                } catch (e: Exception) {
                    // Cancelled or failed: nothing is kept
                } finally {
                    audio.fill(0f)
                    clipTranscriber = null
                    withContext(NonCancellable) { transcriber.close() }
                }
            }
        } finally {
            p.audio?.fill(0f)
            p.audio = null
        }
    }
}
