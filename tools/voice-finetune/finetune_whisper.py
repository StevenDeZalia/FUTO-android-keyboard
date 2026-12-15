#!/usr/bin/env python3
"""
Fine-tune a Whisper model on the dataset exported from Settings > Voice Input > Voice Training.

    python finetune_whisper.py --dataset voice-training-dataset.zip --out my-whisper

The exported zip uses the Hugging Face "audiofolder" layout (metadata.csv + audio/*.wav,
16 kHz mono). The script holds out a few samples, reports word error rate (WER) before and
after training on those held-out samples, and saves a Hugging Face checkpoint. Convert it to
GGML with whisper.cpp (see README.md) and import the .bin in the keyboard under
Languages & Models.

Requirements: pip install "transformers>=4.40" datasets evaluate jiwer accelerate torch soundfile
"""
import argparse
import os
import random
import tempfile
import zipfile
from dataclasses import dataclass

import evaluate
import torch
from datasets import Audio, load_dataset
from transformers import (
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, help="Exported .zip or an extracted folder")
    p.add_argument("--base", default="futo-org/acft-whisper-base.en",
                   help="Base checkpoint. Prefer FUTO's ACFT checkpoints: the keyboard runs Whisper "
                        "with a shortened audio context, which ACFT models are tuned for. Use the "
                        "same size as the model you use on the phone (tiny/base/small).")
    p.add_argument("--language", default="english")
    p.add_argument("--out", default="whisper-personal")
    p.add_argument("--epochs", type=float, default=5)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--holdout", type=float, default=0.15, help="Fraction of samples for evaluation")
    p.add_argument("--freeze-encoder", action="store_true",
                   help="Only adapt the decoder (vocabulary/phrasing). Leave off to adapt to accent too.")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def resolve_dataset_dir(path):
    if os.path.isdir(path):
        return path
    tmp = tempfile.mkdtemp(prefix="voice-dataset-")
    with zipfile.ZipFile(path) as z:
        z.extractall(tmp)
    return tmp


@dataclass
class Collator:
    processor: WhisperProcessor
    decoder_start_token_id: int

    def __call__(self, features):
        inputs = self.processor.feature_extractor.pad(
            [{"input_features": f["input_features"]} for f in features], return_tensors="pt")
        labels = self.processor.tokenizer.pad(
            [{"input_ids": f["labels"]} for f in features], return_tensors="pt")
        ids = labels["input_ids"].masked_fill(labels.attention_mask.ne(1), -100)
        if (ids[:, 0] == self.decoder_start_token_id).all().cpu().item():
            ids = ids[:, 1:]
        inputs["labels"] = ids
        return inputs


def main():
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    data_dir = resolve_dataset_dir(args.dataset)
    ds = load_dataset("audiofolder", data_dir=data_dir, split="train")
    ds = ds.cast_column("audio", Audio(sampling_rate=16000))
    if len(ds) < 10:
        print(f"Warning: only {len(ds)} samples. Record more (50+) for a meaningful fine-tune.")

    split = ds.train_test_split(test_size=max(1, int(len(ds) * args.holdout)), seed=args.seed)

    processor = WhisperProcessor.from_pretrained(args.base)
    is_english_only = args.base.endswith(".en")
    if not is_english_only:
        processor.tokenizer.set_prefix_tokens(language=args.language, task="transcribe")

    model = WhisperForConditionalGeneration.from_pretrained(args.base)
    model.generation_config.forced_decoder_ids = None
    if not is_english_only:
        model.generation_config.language = args.language
        model.generation_config.task = "transcribe"
    if args.freeze_encoder:
        model.freeze_encoder()

    def prepare(batch):
        audio = batch["audio"]
        batch["input_features"] = processor.feature_extractor(
            audio["array"], sampling_rate=16000).input_features[0]
        batch["labels"] = processor.tokenizer(batch["transcription"]).input_ids
        return batch

    train = split["train"].map(prepare, remove_columns=split["train"].column_names)
    test_raw = split["test"]
    test = test_raw.map(prepare, remove_columns=test_raw.column_names)

    wer_metric = evaluate.load("wer")
    normalize = processor.tokenizer.normalize if hasattr(processor.tokenizer, "normalize") else (lambda s: s.lower())

    def evaluate_wer(m):
        m.eval()
        preds, refs = [], []
        device = next(m.parameters()).device
        for ex in test_raw:
            feats = processor.feature_extractor(
                ex["audio"]["array"], sampling_rate=16000, return_tensors="pt").input_features.to(device)
            with torch.no_grad():
                out = m.generate(feats, max_new_tokens=200)
            preds.append(normalize(processor.batch_decode(out, skip_special_tokens=True)[0]))
            refs.append(normalize(ex["transcription"]))
        return wer_metric.compute(predictions=preds, references=refs)

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    model.to(device)
    before = evaluate_wer(model)
    print(f"Held-out WER before fine-tuning: {before:.3f}")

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
        seed=args.seed,
    )
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train,
        data_collator=Collator(processor, model.config.decoder_start_token_id),
    )
    trainer.train()

    after = evaluate_wer(model)
    print(f"Held-out WER after fine-tuning:  {after:.3f}")
    if after > before:
        print("WER got worse; try more samples, fewer epochs, a lower --lr, or --freeze-encoder.")

    model.save_pretrained(args.out)
    processor.save_pretrained(args.out)
    print(f"Saved fine-tuned model to {args.out}. See README.md to convert it to GGML.")


if __name__ == "__main__":
    main()
