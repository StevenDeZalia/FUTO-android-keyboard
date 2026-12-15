"""
Shared helpers for fine-tuning and evaluating personal voice models.

- Leakage-free train/held-out split: samples that share a phrase OR a recording session are kept
  on the same side, so repeated recordings of one sentence (or one sitting's acoustics) can't
  inflate the measured improvement.
- Metrics that matter for a keyboard: WER overall / on short dictations / per source,
  insertion rate, repetition loops and hallucinations on silence and noise.

No third-party dependencies, so it can be unit tested anywhere.
"""
import csv
import json
import math
import os
import random
import re
import struct
import tempfile
import wave
import zipfile
from collections import defaultdict

WORD_RE = re.compile(r"[^\W_]+(?:['’][^\W_]+)*", re.UNICODE)


def normalize(text):
    return [w.replace("’", "'").lower() for w in WORD_RE.findall(text or "")]


# ---------------------------------------------------------------- dataset / split

def resolve_dataset_dir(path):
    """Accepts the exported .zip or an already extracted folder."""
    if os.path.isdir(path):
        return path
    tmp = tempfile.mkdtemp(prefix="voice-dataset-")
    with zipfile.ZipFile(path) as z:
        z.extractall(tmp)
    return tmp


def read_metadata(data_dir):
    rows = []
    with open(os.path.join(data_dir, "metadata.csv"), newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({
                "file_name": r["file_name"],
                "transcription": r["transcription"],
                "source": r.get("source") or "training",
                "session": r.get("session") or "",
            })
    return rows


def group_ids(rows):
    """Union-find over shared normalized phrase and shared session."""
    parent = list(range(len(rows)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    first_by_key = {}
    for i, r in enumerate(rows):
        keys = ["phrase:" + " ".join(normalize(r["transcription"]))]
        if r["session"]:
            keys.append("session:" + r["session"])
        for k in keys:
            if k in first_by_key:
                union(first_by_key[k], i)
            else:
                first_by_key[k] = i
    return [find(i) for i in range(len(rows))]


def grouped_split(rows, holdout_fraction=0.15, seed=42, use_sessions=True):
    """Returns (train_rows, heldout_rows) with no phrase or session on both sides."""
    if not use_sessions:
        rows_for_groups = [dict(r, session="") for r in rows]
    else:
        rows_for_groups = rows
    gids = group_ids(rows_for_groups)
    groups = defaultdict(list)
    for i, g in enumerate(gids):
        groups[g].append(i)
    if len(groups) < 2:
        if use_sessions:
            # Everything is one session: fall back to phrase-only grouping
            return grouped_split(rows, holdout_fraction, seed, use_sessions=False)
        raise ValueError("All samples share one phrase; record different phrases to evaluate.")

    order = list(groups.keys())
    random.Random(seed).shuffle(order)
    target = max(1, int(round(len(rows) * holdout_fraction)))
    held = set()
    for g in order:
        if len(held) >= target:
            break
        if len(held) + len(groups[g]) > len(rows) - 1:
            continue  # always keep something to train on
        held.update(groups[g])
    train = [r for i, r in enumerate(rows) if i not in held]
    test = [r for i, r in enumerate(rows) if i in held]
    return train, test


def check_no_leakage(train, test):
    tp = {" ".join(normalize(r["transcription"])) for r in train}
    ts = {r["session"] for r in train if r["session"]}
    for r in test:
        assert " ".join(normalize(r["transcription"])) not in tp, "phrase leaked into held-out set"
        assert not r["session"] or r["session"] not in ts, "session leaked into held-out set"


# ---------------------------------------------------------------- metrics

def _edit_ops(ref, hyp):
    n, m = len(ref), len(hyp)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]), d[i - 1][j] + 1, d[i][j - 1] + 1)
    i, j, s, dl, ins = n, m, 0, 0, 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i][j] == d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            s += ref[i - 1] != hyp[j - 1]; i -= 1; j -= 1
        elif i > 0 and d[i][j] == d[i - 1][j] + 1:
            dl += 1; i -= 1
        else:
            ins += 1; j -= 1
    return s, dl, ins


def has_repetition_loop(text, min_repeats=3, max_n=3):
    """True for outputs like 'the the the' or 'thank you thank you thank you'."""
    w = normalize(text)
    for n in range(1, max_n + 1):
        for i in range(0, len(w) - n * min_repeats + 1):
            gram = w[i:i + n]
            if all(w[i + k * n:i + (k + 1) * n] == gram for k in range(min_repeats)):
                return True
    return False


def score(pairs, durations=None, sources=None, short_seconds=3.0):
    """pairs: list of (reference, hypothesis). Returns a dict of metrics."""
    tot = defaultdict(lambda: [0, 0, 0, 0])  # S, D, I, N per bucket
    loops = 0
    runaway = 0
    for k, (ref, hyp) in enumerate(pairs):
        r, h = normalize(ref), normalize(hyp)
        s, d, i = _edit_ops(r, h)
        buckets = ["all"]
        if durations is not None and durations[k] < short_seconds:
            buckets.append("short")
        if sources is not None:
            buckets.append("source:" + sources[k])
        for b in buckets:
            t = tot[b]
            t[0] += s; t[1] += d; t[2] += i; t[3] += len(r)
        loops += has_repetition_loop(hyp)
        runaway += len(h) > 2 * len(r) + 5
    out = {}
    for b, (s, d, i, n) in tot.items():
        out["wer_" + b] = (s + d + i) / max(1, n)
        if b == "all":
            out["insertion_rate"] = i / max(1, n)
    out["repetition_loops"] = loops
    out["runaway_outputs"] = runaway
    out["n"] = len(pairs)
    return out


# ---------------------------------------------------------------- hallucination probes

def synthetic_probes(seed=0):
    """Inputs that should transcribe to nothing: silence, low noise, short noise burst."""
    rnd = random.Random(seed)
    sr = 16000
    return {
        "silence_2s": [0.0] * (2 * sr),
        "low_noise_3s": [rnd.gauss(0, 0.003) for _ in range(3 * sr)],
        "noise_burst_1s": [rnd.gauss(0, 0.02) for _ in range(sr)],
    }


def hallucinations(outputs):
    """outputs: {probe_name: transcript}. Any non-empty transcript is a hallucination."""
    return {k: v for k, v in outputs.items() if normalize(v)}


def write_wav(path, samples, sr=16000):
    with wave.open(path, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes(b"".join(struct.pack("<h", max(-32768, min(32767, int(x * 32767)))) for x in samples))


def wav_seconds(path):
    with wave.open(path, "rb") as w:
        return w.getnframes() / float(w.getframerate())


def keyboard_audio_ctx(n_samples):
    """Encoder context the keyboard uses (native/jni/org_futo_voiceinput_WhisperGGML.cpp)."""
    return max(160, min(1500, int(math.ceil(n_samples / 320.0)) + 32))


def save_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
