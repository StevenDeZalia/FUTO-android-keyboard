# Building a personal voice model

The keyboard adapts to your voice on the phone by learning your vocabulary and the corrections you make. To go further and change the speech model itself, you fine-tune Whisper on a computer using your own recordings. The keyboard can't do this on the phone because its Whisper engine (whisper.cpp/GGML) only transcribes and cannot train.

## 1. Collect recordings on the phone

In **Settings → Voice Input → Voice Training**:

- Record the guided sentences and some custom phrases with names and words you actually use.
- Tap **Export recordings for fine-tuning** to save `FUTO-voice-training-dataset.zip`.

- Optional: turn on **Keep audio clips of corrected words**. When you fix a word in everyday dictation, the keyboard cuts out a 1–4 second clip of only that word. It re-transcribes the clip to check that it contains exactly the misheard word and nothing else, then labels it with your correction. The rest of the dictation audio, and the message text, are never stored.

The zip contains your training recordings, the correction clips and the learned word pairs (`profile.json`). It contains your voice, so keep it somewhere private.

Correction clips are especially useful because they target exactly the words the model gets wrong for you. They are short, though, so mix them with sentence recordings; a model trained only on single words can get worse at full sentences.

Aim for at least 50 samples (around 5–10 minutes of speech). With fewer than about 20, a fine-tune usually overfits.

## 2. Fine-tune on a computer

```bash
python -m venv venv && source venv/bin/activate
pip install "transformers>=4.40,<5" datasets torch soundfile
python finetune_whisper.py --dataset FUTO-voice-training-dataset.zip \
    --base futo-org/acft-whisper-base.en --out my-whisper
```

- Use the **same model size** as the one you use in the keyboard (tiny / base / small), and FUTO's **ACFT** checkpoint of that size as the base model (check exact names on FUTO's Hugging Face page).
- **Keyboard-matched context (on by default):** the keyboard runs Whisper with a shortened audio window that matches the recording length, not the standard 30 seconds. The script trains and evaluates the same way. It also adds a small penalty (`--kl-weight`, default 0.1) that keeps the model close to the base model, to preserve ACFT's resistance to hallucinations and repetition. This is ACFT-*compatible*, not FUTO's own ACFT training recipe, so step 3 is required.
- **Fair evaluation:** held-out samples are chosen so that no phrase and no recording session appears in both training and evaluation. Repeating the same sentence therefore can't inflate the score. The split is saved to `my-whisper/heldout.json`.
- **Reported before and after:** word error rate overall, on short dictations (under 3 s), and separately for read sentences vs correction clips. Also insertion rate, repetition loops, runaway outputs, and hallucinations on silence and noise. The script warns if anything got worse.
- A GPU is recommended. `tiny` and `base` can be trained on a CPU, but slowly.

## 3. Convert and check with the keyboard's own engine

```bash
git clone https://github.com/ggerganov/whisper.cpp
git clone https://github.com/openai/whisper   # needed by the converter for mel filters/tokenizer
python whisper.cpp/models/convert-h5-to-ggml.py ./my-whisper ./whisper ./out   # -> ./out/ggml-model.bin

./ggml_check/build.sh          # builds the keyboard's whisper.cpp revision for your computer
python evaluate_ggml.py --dataset FUTO-voice-training-dataset.zip --heldout my-whisper/heldout.json \
    --model stock=<the .bin the keyboard uses now> --model mine=out/ggml-model.bin
```

`evaluate_ggml.py` runs both models through the **same whisper.cpp code and decoding settings as the keyboard**: beam search 5, the shortened audio window, and the keyboard's output filtering. It compares them on your held-out recordings and on silence/noise probes. It exits with an error if your model fails to load in the keyboard's engine, or does worse than the stock model on any metric. Only install a model that passes.

## 4. Import into the keyboard

Copy the `.bin` to the phone and open it with the keyboard, or go to **Settings → Languages & Models**, pick your language and import it as the **voice input model**. Your on-device voice profile keeps working on top of the new model. Afterwards, record a few new training samples and check that the accuracy figure on the Voice Training screen improves.

## Privacy

Training recordings and correction clips stay in the keyboard's private storage until you export them. Message text from everyday dictation is never written to storage, and dictation audio is only ever kept as verified clips of corrected words, and only if you turn that on. **Correction clips stored → tap to delete** removes all clips but keeps the learned word pairs. **Delete all training data** on the Voice Training screen removes every recording and everything learned from them.
