# Building a personal voice model

The keyboard adapts to your voice on the phone by learning your vocabulary and the corrections you make. To go further and change the speech model itself, you fine-tune Whisper on a computer using your own recordings. The keyboard can't do this on the phone because its Whisper engine (whisper.cpp/GGML) only transcribes and cannot train.

## 1. Collect recordings on the phone

In **Settings → Voice Input → Voice Training**:

- Record the guided sentences and some custom phrases with names and words you actually use.
- Tap **Export recordings for fine-tuning** to save `voice-training-dataset.zip`.

- Optional: turn on **Keep audio clips of corrected words**. When you fix a word in everyday dictation, the keyboard cuts out a 1–4 second clip of only that word. It re-transcribes the clip to check that it contains exactly the misheard word and nothing else, then labels it with your correction. The rest of the dictation audio, and the message text, are never stored.

The zip contains your training recordings, the correction clips and the learned word pairs (`profile.json`). It contains your voice, so keep it somewhere private.

Correction clips are especially useful because they target exactly the words the model gets wrong for you. They are short, though, so mix them with sentence recordings; a model trained only on single words can get worse at full sentences.

Aim for at least 50 samples (around 5–10 minutes of speech). With fewer than about 20, a fine-tune usually overfits.

## 2. Fine-tune on a computer

```bash
python -m venv venv && source venv/bin/activate
pip install "transformers>=4.40" datasets evaluate jiwer accelerate torch soundfile
python finetune_whisper.py --dataset voice-training-dataset.zip \
    --base futo-org/acft-whisper-base.en --out my-whisper
```

- Use the **same model size** as the one you use in the keyboard (tiny / base / small). Larger models are slower on the phone.
- Prefer FUTO's **ACFT** checkpoints as the base model, and check the exact names on FUTO's Hugging Face page. The keyboard runs Whisper with a shortened audio context, and ACFT models are tuned for that. A standard OpenAI checkpoint may work worse in the keyboard than its desktop accuracy suggests.
- The script reports word error rate (WER) on held-out samples before and after training. If it gets worse, add more samples, lower `--lr`, reduce `--epochs`, or use `--freeze-encoder`.
- A GPU is recommended. `tiny` and `base` can be trained on a CPU, but it is slow.

## 3. Convert to GGML

```bash
git clone https://github.com/ggerganov/whisper.cpp
git clone https://github.com/openai/whisper   # needed by the converter for mel filters/tokenizer
python whisper.cpp/models/convert-h5-to-ggml.py ./my-whisper ./whisper ./out
# produces ./out/ggml-model.bin (f16)
```

The keyboard ships an older GGML format. Try the f16 `.bin` first. If it fails to load, convert using a whisper.cpp revision from around early 2024. Quantizing (`q8_0`) shrinks the file but must also match that format.

## 4. Import into the keyboard

Copy the `.bin` to the phone and open it with the keyboard, or go to **Settings → Languages & Models**, pick your language and import it as the **voice input model**. Your on-device voice profile keeps working on top of the new model. Afterwards, record a few new training samples and check that the accuracy figure on the Voice Training screen improves.

## Privacy

Training recordings and correction clips stay in the keyboard's private storage until you export them. Message text from everyday dictation is never written to storage, and dictation audio is only ever kept as verified clips of corrected words, and only if you turn that on. **Correction clips stored → tap to delete** removes all clips but keeps the learned word pairs. **Delete all training data** on the Voice Training screen removes every recording and everything learned from them.
