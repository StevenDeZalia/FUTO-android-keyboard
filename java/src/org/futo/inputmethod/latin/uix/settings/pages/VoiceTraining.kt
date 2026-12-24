package org.futo.inputmethod.latin.uix.settings.pages

/*
 * Fork addition: voice training screen.
 *
 * Lets the user record prompted or custom phrases so voice input can adapt to their voice,
 * accent and vocabulary. See voiceinput-shared/.../personalization for how learning works.
 */

import android.Manifest
import android.content.Context
import android.media.MediaPlayer
import android.net.Uri
import android.widget.Toast
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.width
import androidx.compose.material3.HorizontalDivider
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.drawscope.Stroke
import org.futo.voiceinput.shared.personalization.AccentCheck
import org.futo.voiceinput.shared.personalization.AccuracyHistory
import org.futo.voiceinput.shared.personalization.AccuracyPoint
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Clear
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TextField
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.res.pluralStringResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.dp
import androidx.navigation.NavHostController
import androidx.navigation.compose.rememberNavController
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.futo.inputmethod.latin.R
import org.futo.inputmethod.latin.Subtypes
import org.futo.inputmethod.latin.uix.ResourceHelper
import org.futo.inputmethod.latin.uix.KEEP_CORRECTION_CLIPS
import org.futo.inputmethod.latin.uix.LEARN_FROM_CORRECTIONS
import org.futo.inputmethod.latin.uix.LocalNavController
import org.futo.inputmethod.latin.uix.USE_VOICE_PROFILE
import org.futo.inputmethod.latin.uix.VOICE_TRAINING_PROMPT_DONE
import org.futo.inputmethod.latin.uix.settings.NavigationItem
import org.futo.inputmethod.latin.uix.settings.NavigationItemStyle
import org.futo.inputmethod.latin.uix.settings.ScreenTitle
import org.futo.inputmethod.latin.uix.settings.ScrollableList
import org.futo.inputmethod.latin.uix.settings.SettingItem
import org.futo.inputmethod.latin.uix.settings.SettingToggleDataStore
import org.futo.inputmethod.latin.uix.settings.Tip
import org.futo.inputmethod.latin.uix.settings.useDataStore
import org.futo.voiceinput.shared.personalization.Correction
import org.futo.voiceinput.shared.personalization.PersonalTranscriber
import org.futo.voiceinput.shared.personalization.PracticePlanner
import org.futo.voiceinput.shared.personalization.PersonalizationEngine
import org.futo.voiceinput.shared.personalization.TrainingPrompts
import org.futo.voiceinput.shared.personalization.TrainingRecorder
import org.futo.voiceinput.shared.personalization.TrainingSample
import org.futo.voiceinput.shared.personalization.VoiceProfile
import org.futo.voiceinput.shared.personalization.VoiceProfileStore
import org.futo.voiceinput.shared.types.Language
import org.futo.voiceinput.shared.types.getLanguageFromWhisperString
import java.io.File
import java.util.Locale
import kotlin.math.roundToInt

private fun activeLocale(context: Context): Locale =
    Subtypes.getLocale(Subtypes.getActiveSubtype(context))

private fun percent(wer: Double): String =
    "${((1.0 - wer).coerceIn(0.0, 1.0) * 100).roundToInt()}%"

private enum class Phase { Ready, Recording, Transcribing, Review, Done }

@Composable
private fun TrainingSession(
    prompts: List<String>,
    /** Stored with each recording; "accent-" marks accent-check sessions */
    sessionPrefix: String = "t",
    store: VoiceProfileStore,
    onExit: () -> Unit
) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    // One session id per sitting, so evaluation can hold out whole sessions
    val sessionId = remember { sessionPrefix + System.currentTimeMillis() }

    val locale = remember { activeLocale(context) }
    val model = remember { ResourceHelper.tryFindingVoiceInputModelForLocale(context, locale) }
    val languages = remember { listOfNotNull(getLanguageFromWhisperString(locale.language)).toSet() }

    val recorder = remember { TrainingRecorder(context) }
    val transcriber = remember { PersonalTranscriber(context) }
    DisposableEffect(Unit) {
        onDispose {
            recorder.stop()
            CoroutineScope(Dispatchers.Default).launch { transcriber.close() }
        }
    }

    var index by remember { mutableIntStateOf(0) }
    var phase by remember { mutableStateOf(Phase.Ready) }
    var level by remember { mutableFloatStateOf(0f) }
    var error by remember { mutableStateOf<String?>(null) }

    var audio by remember { mutableStateOf<FloatArray?>(null) }
    var rawText by remember { mutableStateOf("") }
    var personalizedText by remember { mutableStateOf("") }
    var reference by remember { mutableStateOf(prompts.firstOrNull() ?: "") }

    BackHandler { recorder.stop(); onExit() }

    val tooShortMsg = stringResource(R.string.voice_training_too_short)
    val notHeardMsg = stringResource(R.string.voice_training_not_heard)
    val needPermissionMsg = stringResource(R.string.voice_training_need_permission)

    fun goTo(i: Int) {
        if (i >= prompts.size) {
            phase = Phase.Done
        } else {
            index = i
            reference = prompts[i]
            audio = null; rawText = ""; personalizedText = ""
            phase = Phase.Ready
        }
    }

    fun startRecording() {
        if (model == null) return
        error = null
        phase = Phase.Recording
        scope.launch {
            val recorded = try {
                recorder.record { level = it }
            } catch (e: SecurityException) {
                error = needPermissionMsg
                phase = Phase.Ready
                return@launch
            }

            if (recorded.size < TrainingRecorder.SAMPLE_RATE / 2) {
                error = tooShortMsg
                phase = Phase.Ready
                return@launch
            }

            phase = Phase.Transcribing
            try {
                // Raw = base model with no personalization; this is what we learn from.
                val raw = withContext(Dispatchers.Default) {
                    transcriber.transcribe(recorded, model, languages, emptyList(), emptyList())
                }
                // Personalized = what the user would get today with their profile. The accent
                // check measures the plain model, so it gets no word hints: on one-word sentences
                // a hint list can pull Whisper toward an unrelated word.
                val profile = store.current
                val hints = if (AccentCheck.isAccentSession(sessionPrefix)) emptyList()
                    else PersonalizationEngine.glossaryTerms(profile)
                val personalized = withContext(Dispatchers.Default) {
                    transcriber.transcribe(
                        recorded, model, languages,
                        hints,
                        PersonalizationEngine.activeCorrections(profile)
                    )
                }
                if (PersonalizationEngine.looksFailed(reference, raw)) {
                    // Nothing usable was heard: don't save it, just ask again
                    error = notHeardMsg
                    phase = Phase.Ready
                    return@launch
                }
                audio = recorded
                rawText = raw
                personalizedText = personalized
                phase = Phase.Review
            } catch (e: Exception) {
                e.printStackTrace()
                error = e.message ?: e.javaClass.simpleName
                phase = Phase.Ready
            }
        }
    }

    val permissionLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        if (granted) startRecording() else error = needPermissionMsg
    }

    fun saveAndNext() {
        val recorded = audio ?: return
        val ref = reference.trim()
        if (ref.isEmpty()) return
        scope.launch {
            withContext(Dispatchers.IO) {
                val id = "s" + System.currentTimeMillis()
                store.addTrainingSample(
                    TrainingSample(
                        id = id, reference = ref, rawTranscript = rawText,
                        personalizedTranscript = personalizedText, audioFile = null,
                        timestamp = System.currentTimeMillis(), session = sessionId
                    ),
                    recorded
                )
            }
            goTo(index + 1)
        }
    }

    ScrollableList {
        ScreenTitle(stringResource(R.string.voice_training_title), showBack = false)

        if (model == null) {
            Tip(stringResource(R.string.voice_training_no_model, locale.getDisplayName(locale)))
            OutlinedButton(onClick = onExit, modifier = Modifier.padding(16.dp)) {
                Text(stringResource(R.string.voice_training_cancel))
            }
            return@ScrollableList
        }

        if (phase == Phase.Done) {
            Tip(stringResource(R.string.voice_training_session_done))
            Button(onClick = onExit, modifier = Modifier.padding(16.dp)) {
                Text(stringResource(R.string.voice_training_finish))
            }
            return@ScrollableList
        }

        Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
            if (prompts.size > 1) {
                Text(
                    stringResource(R.string.voice_training_progress, index + 1, prompts.size),
                    style = MaterialTheme.typography.labelLarge
                )
                LinearProgressIndicator(
                    progress = { index.toFloat() / prompts.size.toFloat() },
                    modifier = Modifier.fillMaxWidth()
                )
            }

            Text(stringResource(R.string.voice_training_read_aloud), style = MaterialTheme.typography.labelLarge)
            Surface(
                color = MaterialTheme.colorScheme.secondaryContainer,
                shape = RoundedCornerShape(8.dp),
                modifier = Modifier.fillMaxWidth()
            ) {
                Text(
                    prompts[index],
                    style = MaterialTheme.typography.headlineSmall,
                    modifier = Modifier.padding(16.dp)
                )
            }

            error?.let { Text(it, color = MaterialTheme.colorScheme.error) }

            when (phase) {
                Phase.Ready -> Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    Button(onClick = {
                        if (recorder.hasPermission()) startRecording()
                        else permissionLauncher.launch(Manifest.permission.RECORD_AUDIO)
                    }) {
                        Icon(painterResource(R.drawable.mic_fill), contentDescription = null, modifier = Modifier.size(18.dp))
                        Spacer(Modifier.size(8.dp))
                        Text(stringResource(R.string.voice_training_record))
                    }
                    TextButton(onClick = { goTo(index + 1) }) {
                        Text(stringResource(R.string.voice_training_skip))
                    }
                }

                Phase.Recording -> Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    LinearProgressIndicator(progress = { level }, modifier = Modifier.fillMaxWidth().height(8.dp))
                    Button(onClick = { recorder.stop() }) {
                        Text(stringResource(R.string.voice_training_stop))
                    }
                }

                Phase.Transcribing -> Row(verticalAlignment = Alignment.CenterVertically) {
                    CircularProgressIndicator(modifier = Modifier.size(24.dp))
                    Spacer(Modifier.size(12.dp))
                    Text(stringResource(R.string.voice_training_transcribing))
                }

                Phase.Review -> Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    TextField(
                        value = reference,
                        onValueChange = { reference = it },
                        label = { Text(stringResource(R.string.voice_training_you_said)) },
                        modifier = Modifier.fillMaxWidth()
                    )

                    Text(stringResource(R.string.voice_training_heard_base), style = MaterialTheme.typography.labelLarge)
                    Text(rawText.ifEmpty { "—" })

                    val alignment = PersonalizationEngine.align(reference, rawText)
                    alignment.errors.forEach { span ->
                        Text(
                            "  “${span.hypothesisWords.joinToString(" ")}” → “${span.referenceWords.joinToString(" ")}”",
                            color = MaterialTheme.colorScheme.error,
                            style = MaterialTheme.typography.bodySmall
                        )
                    }

                    Text(stringResource(R.string.voice_training_heard_profile), style = MaterialTheme.typography.labelLarge)
                    Text(personalizedText.ifEmpty { "—" })

                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        Button(onClick = { saveAndNext() }, enabled = reference.isNotBlank()) {
                            Text(stringResource(R.string.voice_training_save_next))
                        }
                        OutlinedButton(onClick = { phase = Phase.Ready; audio = null }) {
                            Text(stringResource(R.string.voice_training_retry))
                        }
                    }
                }

                Phase.Done -> {}
            }

            TextButton(onClick = { recorder.stop(); onExit() }) {
                Text(stringResource(R.string.voice_training_finish))
            }
        }
    }
}

@Composable
private fun CorrectionRow(c: Correction, onToggle: (Boolean) -> Unit, onDelete: () -> Unit) {
    val subtitle = when {
        c.manual -> stringResource(R.string.voice_training_correction_manual)
        !c.confirmed && c.count < PersonalizationEngine.minObservations(c) ->
            pluralStringResource(R.plurals.voice_training_correction_bias_only, c.totalCount, c.totalCount)
        c.totalCount < PersonalizationEngine.minObservations(c) ->
            stringResource(R.string.voice_training_correction_pending)
        else -> pluralStringResource(R.plurals.voice_training_correction_seen, c.totalCount, c.totalCount)
    }
    SettingItem(
        title = stringResource(R.string.voice_training_correction_item, c.heard, c.intended),
        subtitle = subtitle,
        compact = true
    ) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Switch(checked = c.enabled, onCheckedChange = onToggle)
            IconButton(onClick = onDelete) {
                Icon(Icons.Default.Clear, contentDescription = stringResource(R.string.voice_training_delete))
            }
        }
    }
}

/** Plays a stored 16 kHz WAV clip so the user can check it before approving it for training. */
private fun playClip(file: File) {
    try {
        MediaPlayer().apply {
            setDataSource(file.path)
            setOnCompletionListener { it.release() }
            prepare()
            start()
        }
    } catch (e: Exception) {
        e.printStackTrace()
    }
}

@Composable
private fun ReviewRow(
    c: Correction,
    clips: List<File>,
    onConfirm: () -> Unit,
    onReject: () -> Unit
) {
    Surface(
        color = MaterialTheme.colorScheme.surfaceVariant,
        shape = RoundedCornerShape(8.dp),
        modifier = Modifier.fillMaxWidth().padding(16.dp, 4.dp)
    ) {
        Column(modifier = Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
            Text(
                stringResource(R.string.voice_training_review_item, c.heard, c.intended),
                style = MaterialTheme.typography.titleSmall
            )
            Text(
                stringResource(R.string.voice_training_review_seen, c.useCount),
                style = MaterialTheme.typography.bodySmall
            )
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalAlignment = Alignment.CenterVertically) {
                if (clips.isNotEmpty()) {
                    OutlinedButton(onClick = { playClip(clips.last()) }) {
                        Text(stringResource(R.string.voice_training_review_play, clips.size))
                    }
                }
                Button(onClick = onConfirm) { Text(stringResource(R.string.voice_training_review_confirm)) }
                TextButton(onClick = onReject) { Text(stringResource(R.string.voice_training_review_reject)) }
            }
        }
    }
}

/**
 * Accuracy over time: one point per group of recordings, in the order they were made.
 * "With your profile" is a solid line in the theme's accent colour; the base model is a dashed
 * grey line, so the two differ by more than colour. Exact values are also given as text below.
 */
@Composable
private fun AccuracyChart(points: List<AccuracyPoint>) {
    val profileColor = MaterialTheme.colorScheme.primary
    val baseColor = MaterialTheme.colorScheme.onSurfaceVariant
    val gridColor = MaterialTheme.colorScheme.outlineVariant
    val ringColor = MaterialTheme.colorScheme.background

    val lowest = points.minOf { minOf(it.baseAccuracy, it.profileAccuracy) } * 100.0
    val lo = ((kotlin.math.floor(lowest / 5.0) * 5.0) - 5.0).coerceIn(0.0, 90.0)
    val hi = 100.0
    val mid = (lo + hi) / 2.0
    fun pct(v: Double) = "${v.roundToInt()}%"

    Column(modifier = Modifier.padding(16.dp, 8.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
        Text(stringResource(R.string.voice_training_chart_title), style = MaterialTheme.typography.titleMedium)

        // Legend
        Row(horizontalArrangement = Arrangement.spacedBy(16.dp), verticalAlignment = Alignment.CenterVertically) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Canvas(Modifier.size(20.dp, 10.dp)) {
                    drawLine(profileColor, Offset(0f, size.height / 2), Offset(size.width, size.height / 2), strokeWidth = 2.dp.toPx())
                }
                Spacer(Modifier.width(6.dp))
                Text(stringResource(R.string.voice_training_chart_profile), style = MaterialTheme.typography.labelMedium)
            }
            Row(verticalAlignment = Alignment.CenterVertically) {
                Canvas(Modifier.size(20.dp, 10.dp)) {
                    drawLine(baseColor, Offset(0f, size.height / 2), Offset(size.width, size.height / 2),
                        strokeWidth = 2.dp.toPx(), pathEffect = PathEffect.dashPathEffect(floatArrayOf(6f, 4f)))
                }
                Spacer(Modifier.width(6.dp))
                Text(stringResource(R.string.voice_training_chart_base), style = MaterialTheme.typography.labelMedium)
            }
        }

        Row(Modifier.fillMaxWidth().height(150.dp)) {
            // Y axis labels
            Column(
                Modifier.width(40.dp).fillMaxHeight(),
                verticalArrangement = Arrangement.SpaceBetween
            ) {
                listOf(hi, mid, lo).forEach {
                    Text(pct(it), style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                }
            }
            Canvas(Modifier.weight(1f).fillMaxHeight().padding(8.dp, 6.dp)) {
                val w = size.width
                val h = size.height
                fun y(acc: Double): Float = (h * (1.0 - ((acc * 100.0 - lo) / (hi - lo)))).toFloat().coerceIn(0f, h)
                fun x(i: Int): Float = if (points.size == 1) w / 2f else w * i / (points.size - 1)

                // Recessive gridlines
                listOf(hi, mid, lo).forEach { v ->
                    val gy = y(v / 100.0)
                    drawLine(gridColor, Offset(0f, gy), Offset(w, gy), strokeWidth = 1.dp.toPx())
                }

                fun series(value: (AccuracyPoint) -> Double, color: Color, dashed: Boolean) {
                    val path = Path()
                    points.forEachIndexed { i, p ->
                        if (i == 0) path.moveTo(x(i), y(value(p))) else path.lineTo(x(i), y(value(p)))
                    }
                    drawPath(path, color, style = Stroke(
                        width = 2.dp.toPx(),
                        pathEffect = if (dashed) PathEffect.dashPathEffect(floatArrayOf(6.dp.toPx(), 4.dp.toPx())) else null
                    ))
                    points.forEachIndexed { i, p ->
                        val c = Offset(x(i), y(value(p)))
                        drawCircle(ringColor, radius = 6.dp.toPx(), center = c)   // surface ring where lines overlap
                        drawCircle(color, radius = 4.dp.toPx(), center = c)
                    }
                }
                // Profile first, then the dashed base line on top, so both stay visible when equal
                series({ it.profileAccuracy }, profileColor, dashed = false)
                series({ it.baseAccuracy }, baseColor, dashed = true)
            }
        }

        // X axis: recording ranges at both ends
        Row(Modifier.fillMaxWidth().padding(start = 48.dp, end = 8.dp)) {
            Text(stringResource(R.string.voice_training_chart_range, points.first().first, points.first().last),
                style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
            Spacer(Modifier.weight(1f))
            Text(stringResource(R.string.voice_training_chart_range, points.last().first, points.last().last),
                style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
        }

        // The numbers as text, so the chart isn't the only way to read them
        val latest = points.last()
        Text(
            stringResource(R.string.voice_training_chart_summary,
                latest.first, latest.last, pct(latest.baseAccuracy * 100), pct(latest.profileAccuracy * 100),
                pct(points.first().profileAccuracy * 100)),
            style = MaterialTheme.typography.bodySmall
        )
    }
}

/** Results of the latest accent check: the sound contrasts voice input confused, worst first. */
@Composable
private fun AccentResults(report: AccentCheck.Report) {
    Column(modifier = Modifier.padding(16.dp, 8.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
        Text(stringResource(R.string.voice_training_accent_results), style = MaterialTheme.typography.titleMedium)
        val problems = report.problems
        val missFormat = stringResource(R.string.voice_training_accent_miss)
        if (problems.isEmpty() && report.otherMisses.isEmpty()) {
            Text(stringResource(R.string.voice_training_accent_none), style = MaterialTheme.typography.bodyMedium)
        } else {
            problems.forEach { r ->
                Column {
                    Text(
                        stringResource(R.string.voice_training_accent_result_row,
                            r.contrast.label, r.contrast.example, r.misheard, r.tested),
                        style = MaterialTheme.typography.bodyMedium
                    )
                    LinearProgressIndicator(
                        progress = { r.errorRate.toFloat() },
                        modifier = Modifier.fillMaxWidth().padding(top = 4.dp)
                    )
                    Text(
                        r.misses.take(3).joinToString(", ") { missFormat.format(it.target, it.heard) },
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant
                    )
                }
            }
        }
        if (report.otherMisses.isNotEmpty()) {
            Text(
                stringResource(R.string.voice_training_accent_other,
                    report.otherMisses.joinToString(", ") { missFormat.format(it.target, it.heard) }),
                style = MaterialTheme.typography.bodySmall
            )
        }
        if (problems.isNotEmpty() || report.otherMisses.isNotEmpty()) {
            Text(
                stringResource(R.string.voice_training_accent_note),
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant
            )
        }
        val fine = report.results.filter { it.misheard == 0 }
        if (fine.isNotEmpty() && (problems.isNotEmpty() || report.otherMisses.isNotEmpty())) {
            Text(
                stringResource(R.string.voice_training_accent_fine, fine.joinToString(", ") { it.contrast.label }),
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant
            )
        }
    }
}

/** A left-aligned action row with an icon, used for the backup / data section. */
@Composable
private fun ActionRow(
    title: String,
    subtitle: String?,
    icon: Int,
    destructive: Boolean = false,
    onClick: () -> Unit
) {
    val color = if (destructive) MaterialTheme.colorScheme.error else MaterialTheme.colorScheme.onSurface
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .clickable(onClick = onClick)
            .padding(16.dp, 12.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        Icon(painterResource(icon), contentDescription = null, tint = color, modifier = Modifier.size(24.dp))
        Spacer(Modifier.width(16.dp))
        Column(modifier = Modifier.weight(1f)) {
            Text(title, style = MaterialTheme.typography.titleMedium, color = color)
            if (subtitle != null) {
                Text(subtitle, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
        }
    }
}

/** Number of sentences in the optional first-run session; more can be recorded any time later. */
private const val FIRST_RUN_SENTENCES = 10

/** Fork addition: one-time card on the settings home screen offering initial voice training. */
@Composable
fun VoiceTrainingFirstRunCard() {
    val navController = LocalNavController.current
    val done = useDataStore(VOICE_TRAINING_PROMPT_DONE)
    Surface(
        color = MaterialTheme.colorScheme.primaryContainer,
        shape = RoundedCornerShape(12.dp),
        modifier = Modifier.fillMaxWidth().padding(16.dp, 8.dp)
    ) {
        Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Text(stringResource(R.string.voice_training_first_run_title), style = MaterialTheme.typography.titleMedium)
            Text(stringResource(R.string.voice_training_first_run_body, FIRST_RUN_SENTENCES), style = MaterialTheme.typography.bodyMedium)
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                Button(onClick = {
                    done.setValue(true)
                    navController?.navigate("voiceTrainingFirstRun")
                }) { Text(stringResource(R.string.voice_training_first_run_start)) }
                TextButton(onClick = { done.setValue(true) }) {
                    Text(stringResource(R.string.voice_training_first_run_later))
                }
            }
        }
    }
}

@Composable
fun VoiceTrainingScreen(navController: NavHostController = rememberNavController(), startFirstRun: Boolean = false) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    val store = remember { VoiceProfileStore(context) }
    // Always render the latest stored profile; all changes go through store.update()
    val profile by store.state.collectAsState()
    var session by remember {
        mutableStateOf<List<String>?>(
            if (startFirstRun) {
                val recorded = store.current.samples.map { it.reference.trim() }.toSet()
                TrainingPrompts.forLanguage(activeLocale(context).language)
                    .filter { it !in recorded }
                    .take(FIRST_RUN_SENTENCES)
                    .ifEmpty { null }
            } else null
        )
    }

    var sessionPrefix by remember { mutableStateOf("t") }

    session?.let { prompts ->
        TrainingSession(prompts = prompts, sessionPrefix = sessionPrefix, store = store, onExit = {
            session = null
            sessionPrefix = "t"
        })
        return
    }

    /** Runs a store operation off the main thread. */
    fun io(block: () -> Unit) {
        scope.launch(Dispatchers.IO) {
            try { block() } catch (e: Exception) { e.printStackTrace() }
        }
    }

    fun sameCorrection(a: Correction, b: Correction) =
        a.heard == b.heard && a.intended.equals(b.intended, ignoreCase = true)

    val locale = remember { activeLocale(context) }
    val recordedRefs = profile.samples.map { it.reference.trim() }.toSet()
    val remainingPrompts = TrainingPrompts.forLanguage(locale.language).filter { it !in recordedRefs }
    val stats = remember(profile) { PersonalizationEngine.stats(profile) }
    val pending = remember(profile) { PersonalizationEngine.pendingReview(profile) }
    val weakWords = remember(profile) { PracticePlanner.weakWords(profile) }
    val history = remember(profile) { AccuracyHistory.points(profile) }
    val accentReport = remember(profile) { AccentCheck.latestReport(profile) }

    var customPhrase by remember { mutableStateOf("") }
    var manualHeard by remember { mutableStateOf("") }
    var manualIntended by remember { mutableStateOf("") }
    var confirmReset by remember { mutableStateOf(false) }
    var samplesExpanded by remember { mutableStateOf(false) }

    val exportDone = stringResource(R.string.voice_training_export_done)
    val exportLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.CreateDocument("application/zip")
    ) { uri: Uri? ->
        uri ?: return@rememberLauncherForActivityResult
        scope.launch {
            val err = withContext(Dispatchers.IO) {
                try {
                    context.contentResolver.openOutputStream(uri)?.use { store.exportDataset(it) }
                    null
                } catch (e: Exception) {
                    e.message ?: e.javaClass.simpleName
                }
            }
            val msg = err?.let { context.getString(R.string.voice_training_export_failed, it) } ?: exportDone
            Toast.makeText(context, msg, Toast.LENGTH_SHORT).show()
        }
    }

    // ---- Backup / restore ----
    val backupDone = stringResource(R.string.voice_training_backup_done)
    val backupLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.CreateDocument("application/zip")
    ) { uri: Uri? ->
        uri ?: return@rememberLauncherForActivityResult
        scope.launch {
            val err = withContext(Dispatchers.IO) {
                try {
                    context.contentResolver.openOutputStream(uri)?.use { store.exportBackup(it) }
                    null
                } catch (e: Exception) {
                    e.message ?: e.javaClass.simpleName
                }
            }
            val msg = err?.let { context.getString(R.string.voice_training_backup_failed, it) } ?: backupDone
            Toast.makeText(context, msg, Toast.LENGTH_SHORT).show()
        }
    }

    fun restore(uri: Uri, merge: Boolean) {
        scope.launch {
            val msg = withContext(Dispatchers.IO) {
                try {
                    val r = context.contentResolver.openInputStream(uri)?.use { store.restoreBackup(it, merge) }
                        ?: throw java.io.IOException("Could not open the file.")
                    context.getString(R.string.voice_training_restore_done, r.recordings, r.corrections)
                } catch (e: Exception) {
                    context.getString(R.string.voice_training_restore_failed, e.message ?: e.javaClass.simpleName)
                }
            }
            Toast.makeText(context, msg, Toast.LENGTH_LONG).show()
        }
    }

    var pendingRestore by remember { mutableStateOf<Uri?>(null) }
    val restoreLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.OpenDocument()
    ) { uri: Uri? ->
        uri ?: return@rememberLauncherForActivityResult
        // Nothing to lose on a fresh phone: restore straight away. Otherwise ask.
        if (store.current.samples.isEmpty() && store.current.corrections.isEmpty()) restore(uri, merge = false)
        else pendingRestore = uri
    }

    pendingRestore?.let { uri ->
        AlertDialog(
            title = { Text(stringResource(R.string.voice_training_restore_title)) },
            text = { Text(stringResource(R.string.voice_training_restore_question)) },
            onDismissRequest = { pendingRestore = null },
            confirmButton = {
                TextButton(onClick = { pendingRestore = null; restore(uri, merge = true) }) {
                    Text(stringResource(R.string.voice_training_restore_merge))
                }
            },
            dismissButton = {
                Row {
                    TextButton(onClick = { pendingRestore = null; restore(uri, merge = false) }) {
                        Text(stringResource(R.string.voice_training_restore_replace))
                    }
                    TextButton(onClick = { pendingRestore = null }) {
                        Text(stringResource(R.string.voice_training_cancel))
                    }
                }
            }
        )
    }

    if (confirmReset) {
        AlertDialog(
            title = { Text(stringResource(R.string.voice_training_reset)) },
            text = { Text(stringResource(R.string.voice_training_reset_confirm)) },
            onDismissRequest = { confirmReset = false },
            confirmButton = {
                TextButton(onClick = {
                    confirmReset = false
                    io { store.clear() }
                }) { Text(stringResource(R.string.voice_training_delete)) }
            },
            dismissButton = {
                TextButton(onClick = { confirmReset = false }) { Text(stringResource(R.string.voice_training_cancel)) }
            }
        )
    }

    ScrollableList {
        ScreenTitle(stringResource(R.string.voice_training_title), showBack = true, navController)
        Tip(stringResource(R.string.voice_training_intro))

        SettingToggleDataStore(
            title = stringResource(R.string.voice_training_use_profile),
            subtitle = stringResource(R.string.voice_training_use_profile_subtitle),
            setting = USE_VOICE_PROFILE
        )
        SettingToggleDataStore(
            title = stringResource(R.string.voice_training_learn_corrections),
            subtitle = stringResource(R.string.voice_training_learn_corrections_subtitle),
            setting = LEARN_FROM_CORRECTIONS
        )
        SettingToggleDataStore(
            title = stringResource(R.string.voice_training_keep_clips),
            subtitle = stringResource(R.string.voice_training_keep_clips_subtitle),
            setting = KEEP_CORRECTION_CLIPS,
            disabled = !useDataStore(LEARN_FROM_CORRECTIONS).value
        )

        Column(modifier = Modifier.padding(16.dp, 8.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
            if (stats.sampleCount == 0) {
                Text(stringResource(R.string.voice_training_stats_empty))
            } else {
                Text(stringResource(R.string.voice_training_stats_samples, stats.sampleCount))
                Text(stringResource(R.string.voice_training_stats_accuracy, percent(stats.baselineWer), percent(stats.adaptedWer)))
                Text(stringResource(R.string.voice_training_stats_corrections, stats.activeCorrections))
            }
            if (profile.editsLearned > 0) {
                Text(stringResource(R.string.voice_training_stats_sources, profile.editsLearned))
            }
        }

        if (history.size >= 2) {
            AccuracyChart(history)
        }

        // Review queue: everyday corrections are only used for replacement and training once confirmed
        if (pending.isNotEmpty()) {
            Text(
                stringResource(R.string.voice_training_review_header, pending.size),
                style = MaterialTheme.typography.titleMedium,
                modifier = Modifier.padding(16.dp, 16.dp, 16.dp, 0.dp)
            )
            Text(
                stringResource(R.string.voice_training_review_explainer),
                style = MaterialTheme.typography.bodySmall,
                modifier = Modifier.padding(16.dp, 4.dp)
            )
            pending.forEach { c ->
                ReviewRow(
                    c = c,
                    clips = PersonalizationEngine.clipsFor(profile, c).mapNotNull { store.audioFile(it) },
                    onConfirm = { io { store.confirm(c) } },
                    onReject = { io { store.reject(c) } }
                )
            }
        }

        if (remainingPrompts.isNotEmpty()) {
            NavigationItem(
                title = stringResource(R.string.voice_training_start_guided),
                subtitle = stringResource(R.string.voice_training_start_guided_subtitle, remainingPrompts.size),
                style = NavigationItemStyle.HomePrimary,
                icon = painterResource(R.drawable.mic_fill),
                navigate = { session = remainingPrompts }
            )
        }

        // Words voice input has misheard but not often enough to fix yet: record each a few times
        if (weakWords.isNotEmpty()) {
            val practicePrompts = PracticePlanner.prompts(weakWords)
            NavigationItem(
                title = stringResource(R.string.voice_training_practise_weak),
                subtitle = stringResource(
                    R.string.voice_training_practise_weak_subtitle,
                    weakWords.joinToString(", ") { it.intended },
                    practicePrompts.size
                ),
                style = NavigationItemStyle.HomeSecondary,
                icon = painterResource(R.drawable.mic_fill),
                navigate = { session = practicePrompts }
            )
        }

        // Accent check: minimal pairs grouped by sound contrast
        val accentPrompts = AccentCheck.prompts(round = AccentCheck.sessionsDone(profile))
        fun startAccentCheck() {
            sessionPrefix = AccentCheck.SESSION_PREFIX
            session = accentPrompts
        }
        if (accentReport == null) {
            NavigationItem(
                title = stringResource(R.string.voice_training_accent_check),
                subtitle = stringResource(R.string.voice_training_accent_check_subtitle, accentPrompts.size, accentPrompts.size / 5),
                style = NavigationItemStyle.HomeTertiary,
                icon = painterResource(R.drawable.mic_fill),
                navigate = { startAccentCheck() }
            )
        } else {
            AccentResults(accentReport)
            NavigationItem(
                title = stringResource(R.string.voice_training_accent_retake),
                subtitle = stringResource(R.string.voice_training_accent_retake_subtitle, accentPrompts.size),
                style = NavigationItemStyle.Misc,
                icon = painterResource(R.drawable.mic_fill),
                navigate = { startAccentCheck() }
            )
        }

        // Custom phrase
        Column(modifier = Modifier.padding(16.dp, 8.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Text(stringResource(R.string.voice_training_custom_phrase), style = MaterialTheme.typography.titleMedium)
            Text(stringResource(R.string.voice_training_custom_tip), style = MaterialTheme.typography.bodySmall)
            TextField(
                value = customPhrase,
                onValueChange = { customPhrase = it },
                label = { Text(stringResource(R.string.voice_training_custom_phrase_hint)) },
                modifier = Modifier.fillMaxWidth()
            )
            Button(
                enabled = customPhrase.isNotBlank(),
                onClick = { session = listOf(customPhrase.trim()) }
            ) { Text(stringResource(R.string.voice_training_custom_phrase_record)) }
        }

        // Learned corrections (excluding ones still waiting for review)
        val reviewed = profile.corrections.filter { c -> pending.none { sameCorrection(it, c) } }
        Text(
            stringResource(R.string.voice_training_corrections_header),
            style = MaterialTheme.typography.titleMedium,
            modifier = Modifier.padding(16.dp, 16.dp, 16.dp, 0.dp)
        )
        reviewed.sortedWith(compareByDescending<Correction> { it.manual }.thenByDescending { it.totalCount }).forEach { c ->
            CorrectionRow(
                c,
                onToggle = { enabled ->
                    io { store.update { p -> p.copy(corrections = p.corrections.map { if (sameCorrection(it, c)) it.copy(enabled = enabled) else it }) } }
                },
                onDelete = { io { store.reject(c) } }
            )
        }

        Column(modifier = Modifier.padding(16.dp, 8.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Text(stringResource(R.string.voice_training_add_correction), style = MaterialTheme.typography.labelLarge)
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                TextField(
                    value = manualHeard, onValueChange = { manualHeard = it },
                    label = { Text(stringResource(R.string.voice_training_add_correction_heard)) },
                    modifier = Modifier.weight(1f)
                )
                TextField(
                    value = manualIntended, onValueChange = { manualIntended = it },
                    label = { Text(stringResource(R.string.voice_training_add_correction_intended)) },
                    modifier = Modifier.weight(1f)
                )
            }
            Button(
                enabled = manualHeard.isNotBlank() && manualIntended.isNotBlank(),
                onClick = {
                    val heard = PersonalizationEngine.normalizeWords(manualHeard).joinToString(" ")
                    val intended = manualIntended.trim()
                    if (heard.isNotEmpty()) io {
                        store.update { p ->
                            p.copy(
                                corrections = p.corrections.filterNot { it.manual && it.heard == heard } +
                                    Correction(heard = heard, intended = intended, count = 0, manual = true, confirmed = true),
                                vocabulary = (p.vocabulary + intended).distinct()
                            )
                        }
                    }
                    manualHeard = ""; manualIntended = ""
                }
            ) { Text(stringResource(R.string.voice_training_add)) }
        }

        // Samples (read-aloud training only; clips are reviewed above). Collapsed by default so the
        // actions below stay within reach as the list grows.
        val trainingSamples = profile.samples.filter { it.source != TrainingSample.SOURCE_CLIP }
        if (trainingSamples.isNotEmpty()) {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .clickable { samplesExpanded = !samplesExpanded }
                    .padding(16.dp, 16.dp, 16.dp, 8.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text(
                    stringResource(R.string.voice_training_samples_header_count, trainingSamples.size),
                    style = MaterialTheme.typography.titleMedium,
                    modifier = Modifier.weight(1f)
                )
                Icon(
                    painterResource(if (samplesExpanded) R.drawable.chevron_up else R.drawable.chevron_down),
                    contentDescription = stringResource(
                        if (samplesExpanded) R.string.voice_training_samples_hide else R.string.voice_training_samples_show
                    )
                )
            }
            if (samplesExpanded) {
                trainingSamples.asReversed().take(50).forEach { s ->
                    SettingItem(
                        title = s.reference,
                        subtitle = if (s.personalizedTranscript.isBlank() || s.personalizedTranscript == s.rawTranscript) s.rawTranscript
                            else stringResource(R.string.voice_training_sample_both, s.rawTranscript, s.personalizedTranscript),
                        compact = true
                    ) {
                        IconButton(onClick = { io { store.deleteSample(s.id) } }) {
                            Icon(Icons.Default.Clear, contentDescription = stringResource(R.string.voice_training_delete))
                        }
                    }
                }
            }
        }

        // Backup and data: its own left-aligned section, separate from the samples list
        HorizontalDivider(modifier = Modifier.padding(0.dp, 16.dp, 0.dp, 8.dp))
        Text(
            stringResource(R.string.voice_training_data_header),
            style = MaterialTheme.typography.titleMedium,
            modifier = Modifier.padding(16.dp, 8.dp)
        )

        ActionRow(
            title = stringResource(R.string.voice_training_backup),
            subtitle = stringResource(R.string.voice_training_backup_subtitle),
            icon = R.drawable.arrow_up
        ) {
            val date = java.text.SimpleDateFormat("yyyy-MM-dd", java.util.Locale.US).format(java.util.Date())
            backupLauncher.launch("FUTO-voice-profile-backup-$date.zip")
        }

        ActionRow(
            title = stringResource(R.string.voice_training_restore),
            subtitle = stringResource(R.string.voice_training_restore_subtitle),
            icon = R.drawable.arrow_down
        ) {
            restoreLauncher.launch(arrayOf("application/zip", "application/x-zip-compressed", "application/octet-stream"))
        }

        ActionRow(
            title = stringResource(R.string.voice_training_export),
            subtitle = stringResource(R.string.voice_training_export_subtitle),
            icon = R.drawable.file_text
        ) {
            if (profile.samples.any { it.approved && it.audioFile != null }) {
                exportLauncher.launch("FUTO-voice-training-dataset.zip")
            }
        }

        val clipCount = profile.samples.count { it.source == TrainingSample.SOURCE_CLIP }
        if (clipCount > 0) {
            ActionRow(
                title = stringResource(R.string.voice_training_clips_count, clipCount),
                subtitle = stringResource(R.string.voice_training_clips_delete),
                icon = R.drawable.trash,
                destructive = true
            ) { io { store.deleteClips() } }
        }

        ActionRow(
            title = stringResource(R.string.voice_training_reset),
            subtitle = null,
            icon = R.drawable.trash,
            destructive = true
        ) { confirmReset = true }

        Spacer(Modifier.height(24.dp))
    }
}
