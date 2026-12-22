#!/usr/bin/env python3
"""
Compare GGML models (e.g. the stock keyboard model vs your fine-tuned one) on your held-out
recordings, using the keyboard's own whisper.cpp revision and decoding settings
(ggml_check/futo_whisper_check). This is the compatibility gate before installing a model:

    ./ggml_check/build.sh
    python evaluate_ggml.py --dataset FUTO-voice-training-dataset.zip \
        --heldout my-whisper/heldout.json \
        --model stock=base_en_acft_q8_0.bin --model mine=out/ggml-model.bin

Reports load success, WER (overall, short dictations, per source), insertion rate, repetition
loops, runaway outputs and hallucinations on silence/noise. Exits non-zero if the fine-tuned
model fails to load or regresses against the first model on any of these.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile

import voice_metrics as vm


def run_checker(binary, model, lang, wavs):
    proc = subprocess.run([binary, model, lang] + wavs, capture_output=True, text=True)
    if proc.returncode != 0:
        return None, proc.stderr.strip()
    out = {}
    for line in proc.stdout.splitlines():
        path, _, text = line.partition("\t")
        out[path] = text.strip()
    return out, ""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--heldout", required=True, help="heldout.json written by finetune_whisper.py")
    p.add_argument("--model", action="append", required=True, help="name=path.bin (first one is the baseline)")
    p.add_argument("--lang", default="en")
    p.add_argument("--checker", default=os.path.join(os.path.dirname(__file__), "ggml_check", "futo_whisper_check"))
    args = p.parse_args()

    data_dir = vm.resolve_dataset_dir(args.dataset)
    rows = {r["file_name"]: r for r in vm.read_metadata(data_dir)}
    held = [rows[f] for f in json.load(open(args.heldout))["files"] if f in rows]
    wavs = [os.path.join(data_dir, r["file_name"]) for r in held]

    probe_dir = tempfile.mkdtemp(prefix="probes-")
    probe_paths = {}
    for name, samples in vm.synthetic_probes().items():
        path = os.path.join(probe_dir, name + ".wav")
        vm.write_wav(path, samples)
        probe_paths[name] = path

    results = {}
    for spec in args.model:
        name, _, path = spec.partition("=")
        out, err = run_checker(args.checker, path, args.lang, wavs + list(probe_paths.values()))
        if out is None:
            results[name] = {"loads": False, "error": err}
            continue
        pairs = [(r["transcription"], out.get(w, "")) for r, w in zip(held, wavs)]
        m = vm.score(pairs, [vm.wav_seconds(w) for w in wavs], [r["source"] for r in held])
        m["hallucinations"] = vm.hallucinations({k: out.get(v, "") for k, v in probe_paths.items()})
        m["loads"] = True
        results[name] = m

    names = [s.partition("=")[0] for s in args.model]
    keys = sorted({k for m in results.values() for k in m if k.startswith("wer_")}) + \
        ["insertion_rate", "repetition_loops", "runaway_outputs"]
    print(f"{'metric':<24}" + "".join(f"{n:>14}" for n in names))
    print(f"{'loads in keyboard engine':<24}" + "".join(f"{str(results[n]['loads']):>14}" for n in names))
    for k in keys:
        cells = []
        for n in names:
            v = results[n].get(k)
            cells.append(f"{'-' if v is None else (f'{v:.3f}' if isinstance(v, float) else v):>14}")
        print(f"{k:<24}" + "".join(cells))
    print(f"{'hallucinations':<24}" + "".join(
        f"{len(results[n].get('hallucinations', {})) if results[n]['loads'] else '-':>14}" for n in names))

    base = results[names[0]]
    failed = False
    for n in names[1:]:
        m = results[n]
        if not m["loads"]:
            print(f"\n{n}: FAILED TO LOAD with the keyboard's whisper.cpp: {m['error']}")
            failed = True
            continue
        if not base["loads"]:
            continue
        problems = [k for k in ("wer_all", "wer_short", "insertion_rate") if k in m and k in base and m[k] > base[k]]
        problems += [k for k in ("repetition_loops", "runaway_outputs") if m[k] > base[k]]
        if len(m["hallucinations"]) > len(base["hallucinations"]):
            problems.append("hallucinations")
        if problems:
            print(f"\n{n}: worse than {names[0]} on: {', '.join(problems)}")
            failed = True
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
