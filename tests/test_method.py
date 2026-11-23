"""Method checks. No gloves, no MIDI device.

  python -B tests/test_method.py                     run
  python -B tests/test_method.py --write-reference   store the real-data reference (once, after a freeze)
Synthetic: segmenter rules (onset at the exit from rest, jitter, timeout), deterministic training, protocol scripts,
rest gate and annotation, latency stages, evaluation metrics, music metrics.
Real data (skipped when the recordings are absent): the live engine and the offline path give the same strokes
and descriptors on P01; a take in every mode writes the complete log; letters and chords of P01 are unchanged
against the stored reference; the method is the one in FREEZE.json.
"""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from motion_tokens import freeze  # noqa: E402
from motion_tokens.eval import protocol  # noqa: E402
from motion_tokens.eval.metrics import cross_nn, online_nn, reliability, token_scores  # noqa: E402
from motion_tokens.live.latency import stage_samples, stage_summary  # noqa: E402
from motion_tokens.paths import OUT_ROOT, RECORDINGS  # noqa: E402
from motion_tokens.signal.strokes import StrokeParams, StrokeSegmenter  # noqa: E402

REFERENCE = OUT_ROOT / "reference"
HAVE_REAL = (RECORDINGS / "Live_P01").exists()
FS = 100.0


def run_segmenter(s, p=None):
    p = p or StrokeParams()
    seg = StrokeSegmenter(FS, p)
    out, modes = [], []
    for i, v in enumerate(s):
        st = seg.step(i, i / FS, float(v))
        if st is not None:
            out.append(st)
        modes.append(seg.mode)
    return out, modes


def bell(t, c, amp=6.0, w=0.08):
    return amp * np.exp(-0.5 * ((t - c) / w) ** 2)


class SegmenterRules(unittest.TestCase):
    def test_onset_is_the_exit_from_rest_not_the_deepest_point_of_a_hold(self):
        t = np.arange(0, 12, 1 / FS)
        s = 0.12 + 0.06 * np.cos(2 * np.pi * t / 9.0)          # a slow drift: the minimum of the hold is at 4.5 s
        s += bell(t, 1.0) + bell(t, 10.0)
        st, _ = run_segmenter(s)
        self.assertEqual(len(st), 2)
        self.assertLess(st[1].duration, 1.0)
        self.assertGreater(st[1].start, 9.3)                    # not at the minimum of the hold (4.5 s)

    def test_jitter_below_min_peak_is_not_a_stroke_and_does_not_block_rest(self):
        t = np.arange(0, 12, 1 / FS)
        s = 0.05 + bell(t, 1.0) + bell(t, 3.0, amp=0.72, w=0.12) + bell(t, 10.0)
        st, modes = run_segmenter(s)
        self.assertEqual(len(st), 2)
        self.assertGreater(st[1].start, 9.3)
        self.assertTrue(all(m == "rest" for m in modes[450:900]))   # the hold after the bump counts as stillness

    def test_noisy_hold_times_out_and_returns_to_rest(self):
        p = StrokeParams()
        t = np.arange(0, 12, 1 / FS)
        s = bell(t, 1.0, amp=1.6, w=0.1) + np.where(t > 1.15, 0.5, 0.0)   # after the peak the speed hovers at 0.5 rad/s
        st, modes = run_segmenter(s, p)
        self.assertEqual(len(st), 1)
        self.assertEqual(st[0].reason, "timeout")
        self.assertLessEqual(st[0].duration, p.max_dur + 1e-6)
        self.assertEqual(modes[-1], "rest")

    def test_continuous_motion_is_cut_every_max_dur(self):
        p = StrokeParams()
        t = np.arange(0, 12, 1 / FS)
        s = np.where((t > 1) & (t < 9), 3.0 + 0.2 * np.sin(2 * np.pi * 1.3 * t), 0.02)
        st, _ = run_segmenter(s, p)
        self.assertGreaterEqual(len(st), 3)
        self.assertTrue(all(x.duration <= p.max_dur + 1e-6 for x in st))

    def test_no_stroke_exceeds_max_dur_on_random_signals(self):
        rng = np.random.default_rng(20261116)
        p = StrokeParams()
        from scipy.signal import butter, sosfiltfilt
        sos = butter(2, 1.5, fs=FS, output="sos")
        for _ in range(20):
            s = np.abs(sosfiltfilt(sos, rng.normal(0, 12, 6000))) * rng.uniform(0.3, 3.0)
            st, _ = run_segmenter(s, p)
            self.assertTrue(all(p.min_dur - 1e-9 <= x.duration <= p.max_dur + 1e-6 for x in st))
            self.assertTrue(all(a.end <= b.start + 1e-9 for a, b in zip(st[:-1], st[1:])))


class ModelFiles(unittest.TestCase):
    def _model(self):
        from motion_tokens.model.letters import LetterModel
        rng = np.random.default_rng(1)
        centres = rng.normal(0, 3, (4, 256))
        T = np.concatenate([centres[k] + rng.normal(0, 0.4, (30, 256)) for k in range(4)])
        return LetterModel().fit([dict(T=T)]), T

    def test_training_is_deterministic_for_a_seed(self):
        from motion_tokens.model.letters import LetterModel
        _, T = self._model()
        a = LetterModel().fit([dict(T=T)], seed=3)
        b = LetterModel().fit([dict(T=T)], seed=3)
        np.testing.assert_array_equal(a.sigma_w, b.sigma_w)
        self.assertEqual(len(a.vocab.letters), len(b.vocab.letters))


class Protocol(unittest.TestCase):
    WORDS = {"A": 8, "B": 7, "C": 10}

    def test_scripts_are_seeded_and_balanced(self):
        a = protocol.make_script("P1", self.WORDS, 5)
        b = protocol.make_script("P1", self.WORDS, 5)
        c = protocol.make_script("P1", self.WORDS, 6)
        self.assertEqual(a, b)
        self.assertNotEqual(a["sections"], c["sections"])
        mixed = [s for s in a["sections"] if s["phase"] == "mixed"]
        for s in mixed:
            self.assertEqual(sorted(s["order"]).count("A"), len(s["order"]) // 3)
            self.assertTrue(all(x != y for x, y in zip(s["order"][:-1], s["order"][1:])))
        self.assertIn("freeze 2 s", protocol.cue_sheet(a))

    def _take(self, d, script, holds=2.0, drop=None, extra_pause=None):
        """Synthetic take log: speed 3 rad/s while moving, 0.03 at rest; 50 Hz ticks."""
        t, s, now = [], [], 0.0

        def seg(dur, level):
            nonlocal now
            n = int(round(dur * 50))
            t.extend(now + np.arange(n) / 50)
            s.extend([level] * n)
            now += n / 50

        seg(3.0, 0.03)
        k = 0
        for si, sec in enumerate(script["sections"]):
            units = [[w] for w in sec["order"]] if sec["spaced"] else [sec["order"]]
            for ui, u in enumerate(units):
                if drop is not None and k == drop:
                    k += 1
                    continue
                seg(0.6 * sum(self.WORDS[w] for w in u), 3.0)
                if extra_pause is not None and k == extra_pause:
                    seg(1.4, 0.03)
                    seg(2.0, 3.0)
                k += 1
                if ui < len(units) - 1:
                    seg(holds, 0.03)
            seg(7.0 if si < len(script["sections"]) - 1 else 3.0, 0.03)
        rows = np.zeros((len(t), 13))
        rows[:, 0], rows[:, 1] = t, s
        np.savez_compressed(Path(d) / "ticks.npz", rows=rows)
        (Path(d) / "script.json").write_text(json.dumps(script), encoding="utf-8")

    def test_annotation_measures_spaced_occurrences_and_estimates_continuous_ones(self):
        from motion_tokens.data.structure import load_structure
        script = protocol.make_script("T", self.WORDS, 1, block_reps=2, mixed_spaced=6, mixed_continuous=6)
        with tempfile.TemporaryDirectory() as d:
            self._take(d, script)
            st = protocol.annotate(d)
            self.assertEqual([len(s["occurrences"]) for s in st["sections"]], [6, 6, 6])
            L = load_structure(Path(d))
            self.assertEqual(sum(o.measured for o in L["occurrences"]), 12)
            raw = [o for sec in st["sections"][:2] for o in sec["occurrences"]]
            for o in raw:                                            # the active part of each measured occurrence
                self.assertAlmostEqual(o["active_end_s"] - o["active_start_s"], 0.6 * o["submovements"], delta=0.4)
                self.assertLess(o["start_s"], o["active_start_s"])
                self.assertGreater(o["end_s"], o["active_end_s"])
            for a_, b_ in zip(L["occurrences"][:11], L["occurrences"][1:12]):
                self.assertAlmostEqual(a_.end, b_.start, places=6)   # occurrences meet in the middle of the rest
            self.assertTrue(all(not o.measured for o in L["occurrences"][12:]))
            self.assertEqual([o.type for o in L["occurrences"]], [w for s in script["sections"] for w in s["order"]])

    def test_annotation_refuses_a_take_that_does_not_match_its_script(self):
        script = protocol.make_script("T", self.WORDS, 2, block_reps=2, mixed_spaced=6, mixed_continuous=0)
        with tempfile.TemporaryDirectory() as d:
            self._take(d, script, drop=4)
            with self.assertRaises(protocol.AnnotationMismatch):
                protocol.annotate(d)
            self.assertTrue((Path(d) / "structure_failed.json").exists())
            self.assertFalse((Path(d) / "structure.json").exists())
        with tempfile.TemporaryDirectory() as d:                    # a 1.4 s pause inside a word: fixed by --min-hold
            self._take(d, script, extra_pause=3)
            with self.assertRaises(protocol.AnnotationMismatch):
                protocol.annotate(d)
            st = protocol.annotate(d, min_hold=1.6)
            self.assertEqual(sum(len(s["occurrences"]) for s in st["sections"]), 12)


class Evaluation(unittest.TestCase):
    def test_latency_stages(self):
        times = np.array([[0.0, 0.5], [1.0, 1.6], [3.0, 3.4]])
        meta = np.zeros((3, 7))
        meta[:, 2] = [0.53, 1.68, 3.40]
        midi = np.array([[0.53, 12.0, 0, 1, 60, 90], [0.53, 13.0, 0, 2, 48, 90], [1.68, 20.0, 0, 1, 62, 90],
                         [1.2, 5.0, 0, 3, 76, 100], [1.0, 7.0, 2, 1, 11, 64], [0.53, 12.5, 1, 1, 59, 0]])
        raw = dict(left=np.c_[np.arange(10) * 0.01, np.arange(10) * 0.01 + 0.02, np.zeros((10, 16)), np.r_[np.zeros(9), 1]])
        S = stage_samples(times, meta, ["valley", "stop", "stop"], [10.0, 11.0, np.nan], midi, raw)
        np.testing.assert_allclose(S["valley_to_commit"], [30, 80, 0], atol=1e-6)
        np.testing.assert_allclose(sorted(S["midi_stroke"]), [12, 13, 20])
        np.testing.assert_allclose(S["midi_accent"], [5])
        np.testing.assert_allclose(S["midi_cc"], [7])
        np.testing.assert_allclose(S["stroke_lateness"][:2], [12, 20])
        self.assertTrue(np.isnan(S["stroke_lateness"][2]))
        self.assertEqual(len(S["transport_left"]), 9)                # the resent sample is excluded
        self.assertEqual(stage_summary(S)["decision"]["n"], 2)

    def test_token_and_sequence_metrics(self):
        from motion_tokens.data.structure import Occurrence
        occ, times, lab = [], [], []
        for k in range(12):
            w = "ABC"[k % 3]
            n = {"A": 4, "B": 3, "C": 5}[w]
            occ.append(Occurrence(k, w, "mixed", 0, 10.0 * k, 10.0 * k + 9.0, float(n), True))
            for j in range(n):
                times.append([10.0 * k + j, 10.0 * k + j + 0.5])
                lab.append({"A": 0, "B": 10, "C": 20}[w] + j)            # one letter per choreography position
        tk = token_scores(np.array(times), np.array(lab), occ)
        self.assertAlmostEqual(tk["position_ami"], 1.0, places=6)
        self.assertAlmostEqual(tk["position_coverage"], 1.0)
        from motion_tokens.eval.metrics import evaluate
        ev = evaluate(np.array(times), np.array(lab), occ, shuffles=100)
        self.assertEqual(ev["nn_mixed"], 1.0)
        self.assertEqual(ev["ler"], 0.0)
        self.assertEqual(ev["online_nn"], 1.0)
        D = np.array([[0, .1, .9, .9], [.1, 0, .9, .9], [.9, .9, 0, .1], [.9, .9, .1, 0]])
        hits = online_nn(D, ["A", "A", "B", "B"], exclude_adjacent=False)
        self.assertEqual([h and h["correct"] for h in hits], [None, 1, 0, 1])
        acc, p, chance = cross_nn([[1, 2, 3], [7, 8]], ["A", "B"], [[1, 2, 3], [7, 8, 9], [1, 2]], ["A", "B", "A"], shuffles=200)
        self.assertEqual(acc, 1.0)
        r = reliability([0.9, 0.9, 0.1, 0.1], [1, 1, 0, 0])
        self.assertAlmostEqual(r["ece"], 0.1, places=6)

    def test_music_metrics_on_a_constructed_run(self):
        from motion_tokens.data.structure import Occurrence
        from motion_tokens.eval.music_metrics import music_metrics
        chords, t = [], 0.0
        occ = []
        for k in range(8):
            w = "AB"[k % 2]
            occ.append(Occurrence(k, w, "mixed", 0, t, t + 4.0, 4.0, True))
            for j, d in enumerate([0, 3, 4, 0] if w == "A" else [0, 5, 1, 4]):
                chords.append(dict(t=t + j + 0.5, kind="letter", letter=(0 if w == "A" else 10) + j, degree=d, roman="", chord="",
                                   inversion=0, key="C major", notes=[48 + d, 60 + d, 64 + d, 67 + d], conf=0.9))
            chords.append(dict(t=t + 5.3, kind="cadence", letter=-1, degree=0, roman="I", chord="C", inversion=0, key="C major",
                               notes=[48, 60, 64, 67], conf=1.0))
            t += 6.0
        run = dict(chords=chords, actions=[(c["t"], "on", 1, 60, 90) for c in chords], times=np.array([[c["t"] - 0.5, c["t"]] for c in chords]),
                   raw=np.zeros(len(chords), int), duration=t)
        m = music_metrics(run, occ, None, shuffles=100, null_draws=100)
        self.assertEqual(m["chord_nn"], 1.0)
        self.assertEqual(m["chord_ler"], 0.0)
        self.assertEqual(m["cadences"], 8)
        self.assertGreater(m["root_motion"], 0.2)


@unittest.skipUnless(HAVE_REAL, "development recordings absent")
class RealData(unittest.TestCase):
    def test_live_engine_and_offline_path_give_the_same_strokes(self):
        from motion_tokens.eval.replay import run_item
        from motion_tokens.pipeline import session_strokes
        off = session_strokes("P01", cache=False)
        live = run_item("P01", None, "record")
        n = len(live["times"])
        self.assertIn(len(off["times"]) - n, (0, 1))                 # the offline path may add the stroke cut by the end of data
        np.testing.assert_allclose(off["times"][:n], live["times"], atol=1e-6)
        self.assertLess(np.max(np.abs(off["T"][:n] - live["T"])), 1e-4)
        self.assertLessEqual(np.max(live["times"][:, 1] - live["times"][:, 0]), StrokeParams().max_dur + 1e-6)

    def test_every_mode_writes_the_complete_take_log(self):
        from motion_tokens.library import Library
        from motion_tokens.session import Session, train_model
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            lib = Library(d)
            mp = train_model(lib, [], ["T01", "T02"], "t", log=lambda m: None)
            for mode, kw in (("record", {}), ("perform", dict(model_path=mp)), ("adapt", dict(model_path=mp)),
                             ("teach", dict(model_path=mp)), ("teach", dict(teach_from_scratch=True))):
                s = Session(mode, source="replay", replay="P02", speed=0, library=lib, log=lambda m: None, **kw)
                s.start()
                folder, summ = s.wait()
                self.assertIsNone(summ["error"])
                for f in ("raw.npz", "ticks.npz", "strokes.npz", "chords.json", "midi.npz", "summary.json", "take.json", "events.jsonl"):
                    self.assertTrue((folder / f).exists(), f"{mode}: {f}")
                with np.load(folder / "strokes.npz") as z:
                    for k in ("T", "times", "meta", "reason", "tentative", "p_new", "decision_ms", "bootstrap", "corrected"):
                        self.assertIn(k, z.files)
                    self.assertNotIn("P", z.files)                   # trajectory descriptors only
                    self.assertEqual(len(z["corrected"]), len(z["times"]))
                    if kw.get("teach_from_scratch"):
                        self.assertEqual(int(z["bootstrap"].sum()), freeze.BOOTSTRAP_STROKES)
                        self.assertTrue(np.all(z["meta"][z["bootstrap"], 5] == -1))
                self.assertIn("valley_to_commit", summ["latency_ms"])
                self.assertEqual(summ["freeze"]["id"], freeze.fingerprint()["id"])
                if mode != "record":
                    self.assertGreater(summ["chords"], 20)

    def test_letters_and_chords_unchanged_against_the_reference(self):
        ref = REFERENCE / "P01_perform.npz"
        if not ref.exists():
            self.skipTest("no stored reference (run with --write-reference)")
        from motion_tokens.eval.replay import run_item
        from motion_tokens.model.letters import LetterModel
        run = run_item("P01", LetterModel.load(REFERENCE / "P01_model.npz"), "perform")
        with np.load(ref) as z:
            np.testing.assert_array_equal(run["raw"], z["raw"])
            np.testing.assert_allclose(run["conf"], z["conf"], atol=1e-9, equal_nan=True)
            self.assertEqual(json.dumps([[c["kind"], c["degree"], c["inversion"]] for c in run["chords"]]), str(z["chords"]))
            if "notes" in z.files:
                self.assertEqual(json.dumps([c["notes"] for c in run["chords"]]), str(z["notes"]))

    def test_method_is_the_frozen_method(self):
        if freeze.manifest() is None:
            self.skipTest("FREEZE.json not written yet")
        cur, ref, diff = freeze.check()
        self.assertEqual(diff, [], f"method {cur} differs from the frozen method {ref}")


def write_reference():
    from motion_tokens.eval.replay import item_strokes, run_item
    from motion_tokens.model.letters import LetterModel
    REFERENCE.mkdir(parents=True, exist_ok=True)
    if (REFERENCE / "P01_perform.npz").exists():
        raise SystemExit(f"{REFERENCE} already holds a reference; it is written once")
    train = ["F02", "F03", "P02", "F01b", "T01", "T02", "T03"]
    data = [item_strokes(s) for s in train]
    m = LetterModel().fit([dict(T=d["T"], closure=d.get("closure")) for d in data], seed=0)   # closure: inversion cuts
    m.save(REFERENCE / "P01_model.npz")
    run = run_item("P01", m, "perform")
    np.savez_compressed(REFERENCE / "P01_perform.npz", raw=run["raw"], conf=run["conf"], times=run["times"],
                        chords=np.array(json.dumps([[c["kind"], c["degree"], c["inversion"]] for c in run["chords"]])),
                        notes=np.array(json.dumps([c["notes"] for c in run["chords"]])))
    (REFERENCE / "README.txt").write_text(f"P01 in perform mode, model trained on {train} (seed 0, closure cuts "
                                          f"{m.meta.get('closure_cuts')}), method "
                                          f"{freeze.fingerprint()['id']}. Regression reference for tests/test_method.py.\n")
    print(f"reference written: {REFERENCE} ({len(run['raw'])} strokes, K {len(m.vocab.letters)})")


if __name__ == "__main__":
    if "--write-reference" in sys.argv:
        write_reference()
    else:
        unittest.main(verbosity=2)
