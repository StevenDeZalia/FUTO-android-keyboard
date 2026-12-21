"""Tests for voice_metrics and evaluate_ggml (no ML dependencies needed). Run: python -m unittest"""
import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest

import voice_metrics as vm

HERE = os.path.dirname(os.path.abspath(__file__))


def make_dataset(rows):
    d = tempfile.mkdtemp()
    os.makedirs(os.path.join(d, "audio"))
    with open(os.path.join(d, "metadata.csv"), "w", encoding="utf-8") as f:
        f.write("file_name,transcription,source,session\n")
        for i, (text, src, sess) in enumerate(rows):
            name = f"audio/{i}.wav"
            vm.write_wav(os.path.join(d, name), [0.1] * (16000 if i % 2 else 64000))
            f.write(f'{name},"{text}",{src},{sess}\n')
    return d


class SplitTest(unittest.TestCase):
    def test_repeated_phrases_and_sessions_never_straddle_the_split(self):
        rows = []
        for s in range(6):                      # 6 sessions
            for k in range(5):                  # 5 phrases each, some repeated across sessions
                rows.append({"file_name": f"{s}_{k}", "transcription": f"Phrase {k % 3 if s < 3 else k + s}",
                             "source": "training", "session": f"t{s}"})
        for seed in range(20):
            train, test = vm.grouped_split(rows, 0.2, seed)
            self.assertTrue(train and test)
            vm.check_no_leakage(train, test)
            self.assertEqual(len(train) + len(test), len(rows))

    def test_single_session_falls_back_to_phrase_grouping(self):
        rows = [{"file_name": str(i), "transcription": f"p{i % 4}", "source": "training", "session": "t1"} for i in range(12)]
        train, test = vm.grouped_split(rows, 0.25, 1)
        tp = {r["transcription"] for r in train}
        self.assertTrue(test)
        self.assertTrue(all(r["transcription"] not in tp for r in test))

    def test_case_and_punctuation_count_as_the_same_phrase(self):
        rows = [{"file_name": "a", "transcription": "Call FUTO.", "source": "training", "session": ""},
                {"file_name": "b", "transcription": "call futo", "source": "training", "session": ""},
                {"file_name": "c", "transcription": "something else", "source": "training", "session": ""}]
        g = vm.group_ids(rows)
        self.assertEqual(g[0], g[1])
        self.assertNotEqual(g[0], g[2])


class MetricsTest(unittest.TestCase):
    def test_wer_and_buckets(self):
        m = vm.score([("meet me at FUTO", "meet me at few toe"), ("hello there", "hello there")],
                     durations=[2.0, 5.0], sources=["clip", "training"])
        self.assertAlmostEqual(m["wer_all"], 2 / 6)
        self.assertAlmostEqual(m["wer_short"], 2 / 4)
        self.assertAlmostEqual(m["wer_source:training"], 0.0)
        self.assertAlmostEqual(m["insertion_rate"], 1 / 6)

    def test_repetition_and_runaway(self):
        self.assertTrue(vm.has_repetition_loop("thank you thank you thank you"))
        self.assertTrue(vm.has_repetition_loop("the the the cat"))
        self.assertFalse(vm.has_repetition_loop("the cat sat on the mat"))
        m = vm.score([("hi", "hi " * 10)])
        self.assertEqual(m["runaway_outputs"], 1)
        self.assertEqual(m["repetition_loops"], 1)

    def test_hallucination_probes(self):
        self.assertEqual(vm.hallucinations({"silence": "", "noise": " . "}), {})
        self.assertEqual(vm.hallucinations({"silence": " Thank you."}), {"silence": " Thank you."})

    def test_keyboard_audio_ctx_matches_native_formula(self):
        self.assertEqual(vm.keyboard_audio_ctx(16000), 160)        # 1 s -> floor of 160
        self.assertEqual(vm.keyboard_audio_ctx(16000 * 10), 532)   # 10 s
        self.assertEqual(vm.keyboard_audio_ctx(16000 * 60), 1500)  # capped


class EvaluateGgmlTest(unittest.TestCase):
    def fake_checker(self, mapping, fail_models=()):
        """A stand-in for futo_whisper_check: answers from a dict keyed by (model, wav name)."""
        d = tempfile.mkdtemp()
        path = os.path.join(d, "checker")
        with open(path, "w") as f:
            f.write("#!%s\nimport json,os,sys\nm=json.loads(%r)\nfail=%r\n" % (sys.executable, json.dumps(mapping), list(fail_models)))
            f.write("model=os.path.basename(sys.argv[1])\n"
                    "if model in fail: sys.stderr.write('bad magic'); sys.exit(1)\n"
                    "for w in sys.argv[3:]: print(w+'\\t'+m.get(model+':'+os.path.basename(w), ''))\n")
        os.chmod(path, os.stat(path).st_mode | stat.S_IEXEC)
        return path

    def run_eval(self, mapping, fail=()):
        data = make_dataset([("meet me at FUTO", "clip", "c1"), ("hello there", "training", "t1")])
        held = os.path.join(data, "heldout.json")
        with open(held, "w") as f:
            json.dump({"files": ["audio/0.wav", "audio/1.wav"]}, f)
        checker = self.fake_checker(mapping, fail)
        return subprocess.run([sys.executable, os.path.join(HERE, "evaluate_ggml.py"), "--dataset", data,
                               "--heldout", held, "--checker", checker,
                               "--model", "stock=stock.bin", "--model", "mine=mine.bin"],
                              capture_output=True, text=True)

    def test_passes_when_fine_tune_improves(self):
        r = self.run_eval({"stock.bin:0.wav": "meet me at few toe", "stock.bin:1.wav": "hello there",
                           "mine.bin:0.wav": "Meet me at FUTO.", "mine.bin:1.wav": "Hello there."})
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_fails_on_hallucination(self):
        r = self.run_eval({"stock.bin:0.wav": "meet me at few toe", "mine.bin:0.wav": "meet me at FUTO",
                           "mine.bin:1.wav": "hello there", "stock.bin:1.wav": "hello there",
                           "mine.bin:silence_2s.wav": "Thank you."})
        self.assertEqual(r.returncode, 1)
        self.assertIn("hallucinations", r.stdout)

    def test_fails_when_model_does_not_load(self):
        r = self.run_eval({}, fail=("mine.bin",))
        self.assertEqual(r.returncode, 1)
        self.assertIn("FAILED TO LOAD", r.stdout)


if __name__ == "__main__":
    unittest.main()
