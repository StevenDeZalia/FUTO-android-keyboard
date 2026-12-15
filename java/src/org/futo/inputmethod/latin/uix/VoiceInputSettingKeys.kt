package org.futo.inputmethod.latin.uix

import androidx.datastore.preferences.core.booleanPreferencesKey
import androidx.datastore.preferences.core.intPreferencesKey
import androidx.datastore.preferences.core.stringSetPreferencesKey

val ENABLE_SOUND = SettingsKey(
    key = booleanPreferencesKey("enable_sounds"),
    default = true
)

val VERBOSE_PROGRESS = SettingsKey(
    key = booleanPreferencesKey("verbose_progress"),
    default = false
)

val ENABLE_ENGLISH = SettingsKey(
    key = booleanPreferencesKey("enable_english"),
    default = true
)

val ENABLE_MULTILINGUAL = SettingsKey(
    key = booleanPreferencesKey("enable_multilingual"),
    default = false
)

val DISALLOW_SYMBOLS = SettingsKey(
    key = booleanPreferencesKey("disallow_symbols"),
    default = true
)

val PREFER_BLUETOOTH = SettingsKey(
    key = booleanPreferencesKey("prefer_bluetooth_recording"),
    default = false
)

val CAN_EXPAND_SPACE = SettingsKey(
    key = booleanPreferencesKey("can_expand_space"),
    default = true
)

val AUDIO_FOCUS = SettingsKey(
    key = booleanPreferencesKey("request_audio_focus"),
    default = true
)

val USE_VAD_AUTOSTOP = SettingsKey(
    key = booleanPreferencesKey("use_vad_autostop"),
    default = true
)

val ENGLISH_MODEL_INDEX = SettingsKey(
    key = intPreferencesKey("english_model_index"),
    default = 0
)

val MULTILINGUAL_MODEL_INDEX = SettingsKey(
    key = intPreferencesKey("multilingual_model_index"),
    default = 1
)

val LANGUAGE_TOGGLES = SettingsKey(
    key = stringSetPreferencesKey("enabled_languages"),
    default = setOf()
)

val USE_PERSONAL_DICT = SettingsKey(
    key = booleanPreferencesKey("use_personal_dict_voice_input"),
    default = true
)

val ANIMATE_BUBBLE = SettingsKey(
    key = booleanPreferencesKey("animate_bubble"),
    default = true
)
/** Fork addition: apply the user's trained voice profile (glossary + learned corrections) */
val USE_VOICE_PROFILE = SettingsKey(
    key = booleanPreferencesKey("use_voice_profile"),
    default = true
)

/** Fork addition: learn from edits the user makes to dictated text */
val LEARN_FROM_CORRECTIONS = SettingsKey(
    key = booleanPreferencesKey("voice_learn_from_corrections"),
    default = true
)

/**
 * Fork addition (opt-in): when the user corrects dictated words, keep a short, verified audio clip
 * of only those words for training a personal model. Everything else is discarded from memory.
 */
val KEEP_CORRECTION_CLIPS = SettingsKey(
    key = booleanPreferencesKey("voice_keep_correction_clips"),
    default = false
)

/** Fork addition: the optional first-run voice training prompt was answered */
val VOICE_TRAINING_PROMPT_DONE = SettingsKey(
    key = booleanPreferencesKey("voice_training_prompt_done"),
    default = false
)
