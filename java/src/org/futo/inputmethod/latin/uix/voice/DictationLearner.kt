package org.futo.inputmethod.latin.uix.voice

import android.content.Context
import android.text.InputType
import android.view.inputmethod.EditorInfo
import android.view.inputmethod.ExtractedTextRequest
import android.view.inputmethod.InputConnection
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.launch
import org.futo.inputmethod.latin.uix.LEARN_FROM_CORRECTIONS
import org.futo.inputmethod.latin.uix.getSettingBlocking
import org.futo.voiceinput.shared.personalization.CorrectionDetector
import org.futo.voiceinput.shared.personalization.VoiceProfileStore

/**
 * Fork addition: learns from what the user does with dictated text.
 *
 *   you say something  ->  voice input suggests a transcript  ->  you fix it
 *
 * When a dictation is inserted we remember, in memory only, the raw model output and a short
 * piece of the text before it. When the user leaves the field (or starts another dictation) we
 * look at what the field now contains. If the user fixed words, only the word pair
 * (e.g. "few toe" -> "FUTO") and counters are saved to the voice profile.
 *
 * Privacy: no audio and no message text from everyday use is ever written to disk or exported.
 * The in-memory pending state is discarded as soon as it has been checked. Nothing is learned in
 * password fields or when the app requests no personalized learning.
 */
object DictationLearner {
    private data class Pending(
        val anchor: String,
        val committedText: String,
        val rawTranscript: String,
        val timestamp: Long
    )

    @Volatile
    private var pending: Pending? = null

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)

    /** Longest a dictation is kept waiting for the user to finish editing it. */
    private const val MAX_PENDING_MS = 10 * 60 * 1000L

    fun isLearningAllowed(editorInfo: EditorInfo?): Boolean {
        if (editorInfo == null) return false
        if ((editorInfo.imeOptions and EditorInfo.IME_FLAG_NO_PERSONALIZED_LEARNING) != 0) return false
        val variation = editorInfo.inputType and InputType.TYPE_MASK_VARIATION
        val cls = editorInfo.inputType and InputType.TYPE_MASK_CLASS
        if (cls == InputType.TYPE_CLASS_TEXT && (
                    variation == InputType.TYPE_TEXT_VARIATION_PASSWORD ||
                    variation == InputType.TYPE_TEXT_VARIATION_VISIBLE_PASSWORD ||
                    variation == InputType.TYPE_TEXT_VARIATION_WEB_PASSWORD)) return false
        if (cls == InputType.TYPE_CLASS_NUMBER &&
            variation == InputType.TYPE_NUMBER_VARIATION_PASSWORD) return false
        return true
    }

    /** Called by voice input right after it commits text into the editor. */
    fun onDictationCommitted(
        context: Context,
        editorInfo: EditorInfo?,
        anchor: CharSequence?,
        committedText: String,
        rawTranscript: String?
    ) {
        pending = null
        if (!context.getSettingBlocking(LEARN_FROM_CORRECTIONS)) return
        if (!isLearningAllowed(editorInfo)) return
        if (rawTranscript.isNullOrBlank() || committedText.isBlank()) return

        pending = Pending(
            // Only the tail is needed to find where the dictation was inserted
            anchor = anchor?.toString()?.takeLast(40) ?: "",
            committedText = committedText,
            rawTranscript = rawTranscript,
            timestamp = System.currentTimeMillis()
        )
    }

    /**
     * Called when the user leaves the text field or starts a new dictation. Reads the field and
     * decides whether the user corrected the last dictation.
     */
    fun finalize(context: Context, inputConnection: InputConnection?, editorInfo: EditorInfo?) {
        val p = pending ?: return
        pending = null

        if (System.currentTimeMillis() - p.timestamp > MAX_PENDING_MS) return
        if (!isLearningAllowed(editorInfo)) return
        val ic = inputConnection ?: return

        val currentText = try {
            ic.getExtractedText(ExtractedTextRequest().apply { hintMaxChars = 20000 }, 0)?.text?.toString()
        } catch (e: Exception) {
            null
        } ?: return

        val outcome = CorrectionDetector.detect(p.anchor, p.committedText, currentText)
        val reference = when (outcome) {
            is CorrectionDetector.Outcome.Corrected -> outcome.corrected
            is CorrectionDetector.Outcome.Confirmed -> outcome.text
            CorrectionDetector.Outcome.Unusable -> return
        }

        val raw = p.rawTranscript
        val appContext = context.applicationContext
        scope.launch {
            try {
                VoiceProfileStore(appContext).learnFromUse(reference, raw)
            } catch (e: Exception) {
                e.printStackTrace()
            }
        }
    }
}
