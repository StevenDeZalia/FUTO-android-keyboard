#!/usr/bin/env python3
"""
Fine-tune a Whisper model on the dataset exported from Settings > Voice Input > Voice Training.

    python finetune_whisper.py --dataset FUTO-voice-training-dataset.zip --out my-whisper

What this does differently from a plain Whisper fine-tune:

* Leakage-free evaluation. The held-out set is split by phrase AND recording session
  (voice_metrics.grouped_split), so repeated recordings of the same sentence can't appear on both
  sides and inflate the improvement. The split is saved to <out>/heldout.json for evaluate_ggml.py.

* Keyboard-matched audio context ("ACFT mode", on by default). The keyboard runs Whisper with a
  shortened encoder context proportional to the recording length (audio_ctx =
  ceil(samples/320)+32, see WhisperGGML.cpp) instead of the standard 30 s window. FUTO's ACFT
  checkpoints are tuned to work that way. Here we train and evaluate with the same truncated
  context, and add a KL penalty towards the frozen base model (--kl-weight) so the fine-tune
  doesn't drift away from the behaviour ACFT established (hallucination/repeat resistance).
  NOTE: this is compatible in spirit with ACFT but is NOT FUTO's own ACFT training recipe.
  Always validate the converted GGML model with evaluate_ggml.py, which runs the keyboard's
  actual whisper.cpp revision with the keyboard's decoding settings.

* Reports WER on short dictations (< 3 s), per source (read sentences vs correction clips),
  insertion rate, repetition loops, and hallucinations on silence/noise, before and after.

Requirements: pip install "transformers>=4.40,<5" datasets torch soundfile
"""
import argparse
import copy
import os

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from transformers import (
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)
from transformers.modeling_outputs import BaseModelOutput

import voice_metrics as vm


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, help="Exported .zip or an extracted folder")
    p.add_argument("--base", default="futo-org/acft-whisper-base.en",
                   help="Base checkpoint. Use FUTO's ACFT checkpoint of the same size as your keyboard "
                        "model (check exact names on FUTO's Hugging Face page).")
    p.add_argument("--language", default="english")
    p.add_argument("--out", default="whisper-personal")
    p.add_argument("--epochs", type=float, default=5)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--holdout", type=float, default=0.15)
    p.add_argument("--no-acft", action="store_true", help="Train with the standard 30 s context instead")
    p.add_argument("--kl-weight", type=float, default=0.1,
                   help="Penalty for drifting from the base model's predictions (0 disables; halves memory)")
    p.add_argument("--freeze-encoder", action="store_true",
                   help="Only adapt the decoder (vocabulary/phrasing). Leave off to adapt to accent too.")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


# ------------------------------------------------------------ truncated-context encoder

def enable_truncated_context(model):
    """
    Lets the HF Whisper encoder accept fewer than 3000 mel frames, slicing the positional
    embedding like whisper.cpp does with audio_ctx. Tested against transformers 4.40-4.4x.
    """
    enc = model.get_encoder()

    def forward(input_features, attention_mask=None, head_mask=None, output_attentions=None,
                output_hidden_states=None, return_dict=None, **kwargs):
        x = F.gelu(enc.conv1(input_features))
        x = F.gelu(enc.conv2(x))
        x = x.permute(0, 2, 1)
        x = x + enc.embed_positions.weight[: x.shape[1]]
        x = F.dropout(x, p=enc.dropout, training=enc.training)
        for layer in enc.layers:
            out = layer(x, None, layer_head_mask=None)
            x = out[0] if isinstance(out, tuple) else out
        x = enc.layer_norm(x)
        return BaseModelOutput(last_hidden_state=x)

    enc.forward = forward


def mel_frames_for(n_samples, acft):
    return 2 * vm.keyboard_audio_ctx(n_samples) if acft else 3000


# ------------------------------------------------------------ data

def load_audio(data_dir, row):
    audio, sr = sf.read(os.path.join(data_dir, row["file_name"]), dtype="float32")
    if sr != 16000:
        raise ValueError(f"{row['file_name']}: expected 16 kHz audio")
    return audio


class Collator:
    def __init__(self, processor, decoder_start_token_id, acft):
        self.processor = processor
        self.start = decoder_start_token_id
        self.acft = acft

    def __call__(self, features):
        frames = max(f["frames"] for f in features)
        feats = torch.stack([torch.tensor(f["input_features"])[:, :frames] for f in features])
        labels = self.processor.tokenizer.pad([{"input_ids": f["labels"]} for f in features], return_tensors="pt")
        ids = labels["input_ids"].masked_fill(labels.attention_mask.ne(1), -100)
        if (ids[:, 0] == self.start).all().cpu().item():
            ids = ids[:, 1:]
        return {"input_features": feats, "labels": ids}


class KLTrainer(Seq2SeqTrainer):
    """Cross-entropy on the user's data + KL towards the frozen base model."""

    def __init__(self, *a, teacher=None, kl_weight=0.0, **kw):
        super().__init__(*a, **kw)
        self.teacher = teacher
        self.kl_weight = kl_weight

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        out = model(**inputs)
        loss = out.loss
        if self.teacher is not None and self.kl_weight > 0:
            with torch.no_grad():
                t = self.teacher(**inputs).logits
            mask = inputs["labels"].ne(-100)
            kl = F.kl_div(F.log_softmax(out.logits, -1), F.log_softmax(t, -1), log_target=True, reduction="none").sum(-1)
            loss = loss + self.kl_weight * (kl * mask).sum() / mask.sum().clamp(min=1)
        return (loss, out) if return_outputs else loss


# ------------------------------------------------------------ evaluation

def transcribe(model, processor, audio, acft, device):
    feats = processor.feature_extractor(audio, sampling_rate=16000, return_tensors="pt").input_features
    feats = feats[:, :, : mel_frames_for(len(audio), acft)].to(device)
    with torch.no_grad():
        ids = model.generate(feats, num_beams=5, max_new_tokens=200)
    return processor.batch_decode(ids, skip_special_tokens=True)[0]


def evaluate(model, processor, data_dir, rows, acft, device):
    model.eval()
    pairs, durs, srcs = [], [], []
    for r in rows:
        audio = load_audio(data_dir, r)
        pairs.append((r["transcription"], transcribe(model, processor, audio, acft, device)))
        durs.append(len(audio) / 16000.0)
        srcs.append(r["source"])
    metrics = vm.score(pairs, durs, srcs)
    probes = {k: transcribe(model, processor, np.array(v, dtype=np.float32), acft, device)
              for k, v in vm.synthetic_probes().items()}
    metrics["hallucinations"] = vm.hallucinations(probes)
    return metrics


def print_metrics(title, m):
    print(f"\n== {title} ==")
    for k in sorted(m):
        if k.startswith("wer_") or k in ("insertion_rate",):
            print(f"  {k:<24} {m[k]:.3f}")
    print(f"  {'repetition_loops':<24} {m['repetition_loops']}")
    print(f"  {'runaway_outputs':<24} {m['runaway_outputs']}")
    print(f"  {'hallucinations':<24} {m['hallucinations'] or 'none'}")


# ------------------------------------------------------------ main

def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    acft = not args.no_acft

    data_dir = vm.resolve_dataset_dir(args.dataset)
    rows = vm.read_metadata(data_dir)
    if len(rows) < 20:
        print(f"Warning: only {len(rows)} samples. Record more (50+) for a meaningful fine-tune.")
    train_rows, test_rows = vm.grouped_split(rows, args.holdout, args.seed)
    vm.check_no_leakage(train_rows, test_rows)
    print(f"Train: {len(train_rows)} samples, held-out: {len(test_rows)} samples "
          f"(no shared phrases or sessions between them)")

    processor = WhisperProcessor.from_pretrained(args.base)
    english_only = args.base.endswith(".en")
    if not english_only:
        processor.tokenizer.set_prefix_tokens(language=args.language, task="transcribe")

    model = WhisperForConditionalGeneration.from_pretrained(args.base)
    model.generation_config.forced_decoder_ids = None
    if not english_only:
        model.generation_config.language = args.language
        model.generation_config.task = "transcribe"
    if acft:
        enable_truncated_context(model)

    teacher = None
    if args.kl_weight > 0:
        teacher = copy.deepcopy(model)
        if acft:
            enable_truncated_context(teacher)
        teacher.eval().requires_grad_(False)

    if args.freeze_encoder:
        model.freeze_encoder()

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    model.to(device)
    if teacher is not None:
        teacher.to(device)

    before = evaluate(model, processor, data_dir, test_rows, acft, device)
    print_metrics("Held-out, base model" + (" (keyboard audio context)" if acft else ""), before)

    def prepare(r):
        audio = load_audio(data_dir, r)
        return {
            "input_features": processor.feature_extractor(audio, sampling_rate=16000).input_features[0],
            "frames": mel_frames_for(len(audio), acft),
            "labels": processor.tokenizer(r["transcription"]).input_ids,
        }

    train = [prepare(r) for r in train_rows]

    training_args = Seq2SeqTrainingArguments(
        output_dir=args.out + "-checkpoints",
        per_device_train_batch_size=args.batch,
        learning_rate=args.lr,
        warmup_ratio=0.1,
        num_train_epochs=args.epochs,
        fp16=(device == "cuda"),
        logging_steps=10,
        save_strategy="no",
        report_to=[],
        remove_unused_columns=False,
        group_by_length=False,
        seed=args.seed,
    )
    trainer = KLTrainer(
        model=model,
        args=training_args,
        train_dataset=train,
        data_collator=Collator(processor, model.config.decoder_start_token_id, acft),
        teacher=teacher,
        kl_weight=args.kl_weight,
    )
    trainer.train()

    after = evaluate(model, processor, data_dir, test_rows, acft, device)
    print_metrics("Held-out, fine-tuned", after)

    regressions = []
    if after["wer_all"] > before["wer_all"]:
        regressions.append("overall WER got worse")
    if "wer_short" in after and after["wer_short"] > before.get("wer_short", 1e9):
        regressions.append("short-dictation WER got worse")
    if len(after["hallucinations"]) > len(before["hallucinations"]):
        regressions.append("more hallucinations on silence/noise")
    if after["repetition_loops"] > before["repetition_loops"]:
        regressions.append("more repetition loops")
    if regressions:
        print("\nWARNING: " + "; ".join(regressions) +
              ". Try more data, fewer epochs, a lower --lr, a higher --kl-weight or --freeze-encoder.")

    model.save_pretrained(args.out)
    processor.save_pretrained(args.out)
    vm.save_json(os.path.join(args.out, "heldout.json"), {
        "files": [r["file_name"] for r in test_rows],
        "before": before, "after": after, "acft_mode": acft,
    })
    print(f"\nSaved to {args.out}. Convert to GGML (README.md), then run evaluate_ggml.py "
          f"to check it with the keyboard's own engine before installing it.")


if __name__ == "__main__":
    main()
