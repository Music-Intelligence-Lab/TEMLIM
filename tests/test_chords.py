"""Chord set and letter placement (music/chords.py, music/placement.py, music/engine.py). No gloves, no MIDI device.

  python -B tests/test_chords.py
Synthetic: score table, chord set, voicing registers, offline placement (rare letters, confidence, determinism,
tonic), online placement (permanence, repeated choreography), trained slots through cadence and modulation.
Real data (skipped when the development recordings are absent): a replay sounds seventh and borrowed chords, keeps
channels, controllers and registers, records the placement with the take and is deterministic.
"""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from motion_tokens.music.chords import BORROWED, SEVENTH, TRIAD, ChordSlot, slot_quality, slot_set, voice_slot  # noqa: E402
from motion_tokens.music.engine import MusicEngine, MusicParams  # noqa: E402
from motion_tokens.music.placement import place  # noqa: E402
from motion_tokens.music.theory import Key, progression_quality, voice  # noqa: E402
from motion_tokens.paths import RECORDINGS  # noqa: E402

P = MusicParams()


def stream(K, seed, words=4, occ=40, noise=0.10):
    """Synthetic letter stream: a few repeated words over K letters (Zipf-like frequencies, 10 % substitutions).
    Returns (bigram counts, letter counts)."""
    rng = np.random.default_rng(seed)
    w = 1.0 / np.arange(1, K + 1) ** 1.1
    w /= w.sum()
    vocab = [list(rng.choice(K, size=int(rng.integers(6, 11)), p=w)) for _ in range(words)]
    seq = []
    for _ in range(occ):
        for x in vocab[int(rng.integers(words))]:
            seq.append(int(rng.integers(K)) if rng.random() < noise else int(x))
    counts, big = {}, {}
    for x in seq:
        counts[x] = counts.get(x, 0) + 1
    for a, b in zip(seq[:-1], seq[1:]):
        big[(a, b)] = big.get((a, b), 0) + 1
    return big, counts


class Slots(unittest.TestCase):
    def test_triads_follow_the_key_and_its_root_motion(self):
        for key in (Key(0, "major"), Key(9, "minor"), Key(4, "minor"), Key(7, "major")):
            for a in range(7):
                self.assertEqual(ChordSlot(a).triad(key), key.degree_triad(a))
                for b in range(7):
                    self.assertEqual(slot_quality(key, ChordSlot(a), ChordSlot(b)), progression_quality(key, a, b))
        self.assertEqual(ChordSlot.from_code(3), ChordSlot(3))
        self.assertEqual(ChordSlot.from_code("s4"), ChordSlot(4, SEVENTH))
        self.assertEqual(ChordSlot.from_code(ChordSlot(5, BORROWED).code), ChordSlot(5, BORROWED))

    def test_chord_set_in_c_major(self):
        k = Key(0, "major")
        S = slot_set(k)
        names = {s.roman(k): s.name(k) for s in S}
        self.assertEqual([s.code for s in S if s.kind == TRIAD], [0, 1, 2, 3, 4, 5])
        self.assertEqual({r: names[r] for r in ("I7", "ii7", "iii7", "IV7", "V7", "vi7")},
                         {"I7": "Cmaj7", "ii7": "Dm7", "iii7": "Em7", "IV7": "Fmaj7", "V7": "G7", "vi7": "Am7"})
        self.assertEqual({r: names[r] for r in ("bIII", "iv", "v", "bVI", "bVII")},
                         {"bIII": "Eb", "iv": "Fm", "v": "Gm", "bVI": "Ab", "bVII": "Bb"})
        self.assertEqual(len(S), 17)
        self.assertEqual(len(slot_set(k, allow_dim=True)), 20)

    def test_score_table(self):
        k = Key(0, "major")
        V, V7, I, IV, iv, bVI, bVII = (ChordSlot(4), ChordSlot(4, SEVENTH), ChordSlot(0), ChordSlot(3), ChordSlot(3, BORROWED),
                                        ChordSlot(5, BORROWED), ChordSlot(6, BORROWED))
        self.assertGreater(slot_quality(k, V7, I), slot_quality(k, V, I))            # the tritone resolves
        self.assertGreater(slot_quality(k, V, I), slot_quality(k, I, V))             # directed
        self.assertGreaterEqual(slot_quality(k, iv, I), 0.70)                        # minor plagal cadence
        self.assertGreater(slot_quality(k, IV, I), 0.0)
        self.assertLess(slot_quality(k, bVI, bVII), slot_quality(k, IV, V))          # two mixture chords in a row
        S = slot_set(k, allow_dim=True)
        self.assertTrue(all(0.0 <= slot_quality(k, a, b) <= 1.1 for a in S for b in S))

    def test_voicings_stay_in_the_registers(self):
        rng = np.random.default_rng(20261118)
        for key in (Key(0, "major"), Key(9, "minor"), Key(6, "major"), Key(1, "minor")):
            prev = None
            for _ in range(200):
                S = slot_set(key, allow_dim=True)
                s = S[int(rng.integers(len(S)))]
                inv = int(rng.integers(3))
                pcs = s.pcs(key)
                n = voice_slot(pcs, inv, prev)
                self.assertEqual(len(n), 4)
                self.assertTrue(48 <= n[0] < 60 and 36 <= n[0] - 12 <= 47)          # bass channel: C2..B2
                self.assertTrue(all(n[0] < x <= 72 for x in n[1:]))                 # pad: above the bass, up to C5
                self.assertEqual(n[0] % 12, pcs[inv])
                self.assertEqual({x % 12 for x in n}, set(pcs))
                if s.kind != SEVENTH:
                    self.assertEqual(n, voice(pcs, inv, prev))
                prev = n[1:]


class Offline(unittest.TestCase):
    def test_rare_letters_get_triads_and_the_most_frequent_is_the_tonic(self):
        used_rich = 0
        for K in (6, 12, 20):
            for seed in range(8):
                big, counts = stream(K, 500 + 10 * K + seed)
                m = place(big, counts, P)
                self.assertEqual(m[max(counts, key=lambda k: (counts[k], -k))], ChordSlot(0))
                for l, s in m.items():
                    if counts[l] < P.e_min:
                        self.assertEqual(s.kind, TRIAD, f"rare letter {l} ({counts[l]} strokes) on {s.code}")
                used_rich += sum(s.kind != TRIAD for s in m.values())
                self.assertEqual(m, place(dict(reversed(list(big.items()))), dict(reversed(list(counts.items()))), P))   # order-free
        self.assertGreater(used_rich, 0)

    def test_low_confidence_keeps_a_frequent_letter_on_a_triad(self):
        big, counts = stream(12, 3)
        l = sorted(counts, key=lambda k: -counts[k])[1]
        m = place(big, counts, P, conf={l: 0.01})
        self.assertEqual(m[l].kind, TRIAD)

    def test_placement_is_deterministic(self):
        big, counts = stream(16, 11)
        self.assertEqual(place(big, counts, P), place(big, counts, P))


class Online(unittest.TestCase):
    def test_first_letter_is_the_tonic_and_new_letters_sound_triads(self):
        rng = np.random.default_rng(1)
        eng = MusicEngine(P)
        for i, l in enumerate(rng.integers(0, 9, 120)):
            eng.letter(0.5 * i, dict(id=int(l), conf=0.9, tentative=False), closure=0.2, peak_omega=4.0)
            if i == 0:
                self.assertEqual(eng.log[-1].slot, 0)
        self.assertTrue(all(s.kind == TRIAD for s in eng.slot.values()))

    def test_placement_is_permanent_and_a_repeated_choreography_replays_its_progression(self):
        word = [0, 1, 2, 3, 1, 4, 5, 2]
        big, prev = {}, None
        eng = MusicEngine(P)
        first = None
        for rep in range(6):
            rows = []
            for l in word:
                if prev is not None and prev != l:
                    big[(prev, l)] = big.get((prev, l), 0) + 1
                prev = l
                eng.letter(0.0, dict(id=l, conf=0.9, tentative=False), closure=0.2, peak_omega=4.0, context=dict(big))
                rows.append((eng.log[-1].slot, eng.log[-1].inversion))
            first = first or rows
            self.assertEqual(rows, first)
        self.assertEqual(eng.slot[0], ChordSlot(0))
        self.assertTrue(all(s.kind == TRIAD for s in eng.slot.values()))      # letters born in a take: triads
        self.assertGreaterEqual(len(set(eng.slot.values())), 4)

    def test_trained_slots_sound_and_survive_cadence_and_modulation(self):
        slots = {0: ChordSlot(0), 1: ChordSlot(4, SEVENTH), 2: ChordSlot(5, BORROWED), 3: ChordSlot(3, SEVENTH)}
        eng = MusicEngine(P, slots)
        acts = []
        for i, l in enumerate([0, 1, 2, 3, 1, 0]):
            acts += eng.letter(float(i), dict(id=l, conf=0.9, tentative=False), closure=0.5, peak_omega=4.0)
        self.assertEqual([e.chord for e in eng.log], ["C", "G7", "Ab", "Fmaj7", "G7", "C"])
        acts += eng.letter(6.0, dict(id=2, conf=0.9, tentative=False), closure=0.5, peak_omega=4.0)
        acts += eng.stillness(7.5, 1.5) + eng.stillness(11.0, 5.0)           # cadence, then key change
        self.assertIn("cadence", [e.kind for e in eng.log])
        self.assertIn("modulation", [e.kind for e in eng.log])
        acts += eng.letter(12.0, dict(id=1, conf=0.9, tentative=False), closure=0.5, peak_omega=4.0)
        self.assertEqual(eng.log[-1].slot, "s4")                              # the slot follows the key
        self.assertNotEqual(eng.log[-1].chord, "G7")
        acts += eng.hit(12.1, 20.0)
        for a in acts:
            self.assertIn(a[2], (1, 2, 3))
            if a[1] == "on" and a[2] == 1:
                self.assertTrue(48 < a[3] < P.top_lo + 12)                      # soprano window G4-F#5 (rank 0)
            if a[1] == "on" and a[2] == 2:
                self.assertTrue(36 <= a[3] <= 47)
        on = {(a[2], a[3]) for a in acts if a[1] == "on" and a[2] != 3}
        off = {(a[2], a[3]) for a in acts if a[1] == "off"}
        self.assertTrue(on - {(1, n) for n in eng.sounding} - {(2, eng.bass_note)} <= off)     # nothing left hanging


@unittest.skipUnless(all((RECORDINGS / f"Live_{s}").exists() for s in ("P01", "T01", "T02")), "development recordings absent")
class RealData(unittest.TestCase):
    def test_replay_sounds_the_chord_set_and_records_it(self):
        from motion_tokens.eval.replay import run_item
        from motion_tokens.library import Library
        from motion_tokens.model.letters import LetterModel
        from motion_tokens.session import Session, train_model
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            lib = Library(d)
            mp = train_model(lib, [], ["T01", "T02"], "m", log=lambda m: None)
            meta = json.loads(mp.with_suffix(".json").read_text())
            self.assertTrue(meta["placement"]["slots"])
            model = LetterModel.load(mp)
            run = run_item("P01", model, "perform")
            self.assertTrue(any(isinstance(c.get("slot"), str) for c in run["chords"]))
            for a in run["actions"]:
                self.assertIn(a[2], (1, 2, 3))
                if a[1] == "cc":
                    self.assertIn(a[3], (11, 74, 16))
                elif a[1] == "on" and a[2] == 1:
                    self.assertTrue(46 <= a[3] < P.top_lo + 24 + 3, a)        # soprano window, one octave up for rank >= 3;
                    #                                                             passing tones within a third of the top
                elif a[1] == "on" and a[2] == 2:
                    self.assertTrue(36 <= a[3] <= 47, a)
            self.assertEqual(run["actions"], run_item("P01", model, "perform")["actions"])
            s = Session("perform", mp, source="replay", replay="P01", speed=0, library=lib, log=lambda m: None)
            s.start()
            folder, summ = s.wait()
            self.assertIsNone(summ["error"])
            take = json.loads((folder / "take.json").read_text())
            self.assertEqual(take["music"]["slots"], {str(k): v for k, v in meta["placement"]["slots"].items()})


if __name__ == "__main__":
    unittest.main(verbosity=2)
