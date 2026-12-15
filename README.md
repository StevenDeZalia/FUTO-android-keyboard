# FUTO Keyboard

> **Modified version.** This is an unofficial fork of FUTO Keyboard 0.1.30 that adds personal voice training. It is not made or endorsed by FUTO. Changes:
> - **Voice Training** (Settings → Voice Input → Voice Training): read prompted or custom phrases so voice input learns the words your voice and accent trip it up on. That vocabulary steers Whisper's transcription, and confirmed "heard → meant" corrections are applied to the final text.
> - **Optional first-run training**: a one-time prompt on the settings home screen offers a short session of 10 sentences. More guided or custom training can be done at any time.
> - **Learning from your corrections**: when you fix a word in dictated text, only that word pair (e.g. "few toe" → "FUTO") and a counter are saved, and it goes to a review list. Corrections replace text automatically, or are used for training, only after you confirm them. Your messages are never stored. Optionally (off by default), a short clip of just the corrected word is kept for training. It is verified to contain only that word; the rest of the audio is discarded from memory. Password fields and apps that disable learning are skipped.
> - **Personal model**: export your training recordings and any correction clips as a dataset, fine-tune Whisper on a computer and import the result. See [tools/voice-finetune](tools/voice-finetune/README.md).
> - See [VOICE_TRAINING_RELEASE_CHECKLIST.md](VOICE_TRAINING_RELEASE_CHECKLIST.md) for review status and what still needs validation.
>
> Distributed under the same [FUTO Source First License 1.1](LICENSE.md): non-commercial use only, and any distribution must be free of charge.

The goal is to make a good modern keyboard that stays offline and doesn't spy on you. This keyboard is a fork of [LatinIME, The Android Open-Source Keyboard](https://android.googlesource.com/platform/packages/inputmethods/LatinIME), with significant changes made to it.

Check out the [FUTO Keyboard website](https://keyboard.futo.tech/) for downloads and more information.

The code is licensed under the [FUTO Source First License 1.1](LICENSE.md).

## Issue tracking and contributing

Please check the GitHub repository to report issues: [https://github.com/futo-org/android-keyboard/](https://github.com/futo-org/android-keyboard/)

The source code is hosted on our [internal GitLab](https://gitlab.futo.org/keyboard/latinime) and mirrored to [GitHub](https://github.com/futo-org/android-keyboard/). As registration is closed on our internal GitLab, we use GitHub instead for issues and pull requests.

Due to custom license, pull requests to this repository require signing a [CLA](https://cla.futo.org/) which you can do after opening a PR. Contributions to the [layouts repo](https://github.com/futo-org/futo-keyboard-layouts) don't require CLA as they're Apache-2.0

If you want to help translate the app, please do so via our Pontoon instance: https://i18n-keyboard.futo.org/

## Layouts

If you want to contribute layouts, check out the [layouts repo](https://github.com/futo-org/futo-keyboard-layouts).

## Building

When cloning the repository, you must perform a recursive clone to fetch all dependencies:
```
git clone --recursive https://gitlab.futo.org/keyboard/latinime.git
```

If you forgot to specify recursive clone, use this to fetch submodules:
```
git submodule update --init --recursive
```

You can then open the project in Android Studio and build it that way, or use gradle commands:
```
./gradlew assembleUnstableDebug
./gradlew assembleStableRelease
```

## APK signing

For official FUTO Keyboard versions, you can verify the APK's signing key fingerprint for integrity.

```
Signing key fingerprint for all versions except Google Play:

MD5: 3A:BB:71:C6:BB:E4:92:27:B1:E3:5D:81:01:48:6A:B0
SHA1: 5D:15:B3:6E:C9:6A:96:28:41:09:DD:62:93:0D:9C:39:9F:5F:06:43
SHA-256: 74:3F:AD:58:64:AB:C4:26:50:0B:2D:C2:C4:7C:8A:D3:24:CB:CD:16:03:3F:80:16:99:48:41:35:63:74:F9:95

```
