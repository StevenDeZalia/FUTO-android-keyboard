package org.futo.inputmethod.latin.uix.voice

import android.content.Context
import android.view.inputmethod.EditorInfo
import android.view.inputmethod.ExtractedTextRequest
import android.view.inputmethod.InputConnection
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.launch
import org.futo.inputmethod.latin.InputAttributes
import org.futo.inputmethod.latin.settings.Settings
import org.futo.inputmethod.latin.settings.SettingsValues
import org.futo.inputmethod.latin.uix.LEARN_FROM_CORRECTIONS
import org.futo.inputmethod.latin.uix.getSettingBlocking
import org.futo.voiceinput.shared.personalization.CorrectionDetector
import org.futo.voiceinput.shared.personalization.VoiceProfileStore

/**
 * Learns from what the user does with dictated text.
 *
 *   you say something  ->  voice input suggests a transcript  ->  you fix it
 *
 * When a dictation is inserted we hold, in memory only, the raw model output and a short piece
 * of the text before it. When the user leaves the field, or starts another dictation, we look
 * at what the field now contains:
 *
 *  - no change / rewritten / deleted: everything is discarded.
 *  - words were fixed: only the word pair (e.g. "few toe" -> "FUTO") and counters are saved.
 *
 * Message text is never written to storage. Learning follows the keyboard's own privacy rules
 * (see [isLearningAllowed]).
 */
object DictationLearner {
    private class Pending(
        val anchor: String,
        val committedText: String,
        val rawTranscript: String,
        val timestamp: Long
    )

    @Volatile
    private var pending: Pending? = null

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)

    /** Longest a dictation is kept waiting for the user to finish editing it. */
    private const val MAX_PENDING_MS = 10 * 60 * 1000L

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
        rawTranscript: String?
    ) {
        pending = null
        if (!context.getSettingBlocking(LEARN_FROM_CORRECTIONS)) return
        if (!isLearningAllowed(context, editorInfo)) return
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
        scope.launch(Dispatchers.IO) {
            try { store.learnFromUse(reference, raw) } catch (e: Exception) { e.printStackTrace() }
        }
    }
}
