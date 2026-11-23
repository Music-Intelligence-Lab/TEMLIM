"""Music response policy: letters -> chords (with inversions) in a key that modulates on the Tonnetz.

Chord lane (one decision per committed stroke)
  chord      each letter sounds a chord slot (chords.py): a diatonic triad, a diatonic seventh chord, or a triad
             borrowed from the parallel mode. Trained letters are placed offline by placement.place; a letter born
             during a take is placed once at its first full sounding (assign_degree). Placements never change, so
             a repeated choreography replays the same progression.
  inversion  finger closure at the end of the stroke (mean flex of both hands, 0..1): open -> root position,
             half -> first inversion, closed -> second inversion. The cuts are the tertiles of the training strokes'
             closure, stored with the model (closure_cuts; label-free, every inversion equally used on the training
             material); a model without them uses MusicParams.closure_cuts.
  voicing    bass = inversion note in the low register. soprano=True: the top voice is letter specific. The letters
             that share a chord are ranked in the order they received it; rank r puts chord tone r mod 3 on top, one
             octave higher for r >= 3, the other tones directly below (theory.voice). soprano=False: upper voices
             placed for minimal motion (voice leading).
  tentative  a letter on probation (first, unconfirmed occurrence) plays only a soft passing tone; a stroke whose
             letter confidence is below conf_min keeps the current chord (no harmonic jump on uncertain evidence).
Stillness lane
  holds      a hold >= cadence_s resolves to the tonic; a hold >= section_s applies the next neo-Riemannian
             transform to the key's tonic triad (smooth modulation, two common tones); a hold >= release_s releases
             the pad; a hold >= home_s returns to the home key along the shortest P/L/R path.
Accent and control lanes (continuous physical quantities)
  CC 11 (expression)      <- dynamic acceleration magnitude, max of both hands (m/s^2)
  CC 74 (brightness)      <- forearm tilt from the calibrated rest pose, mean of both hands (deg)
  CC 16 (instrument)      <- fingertip pressure (FSR max of both hands, 0..1) -> Ableton Instrument Rack chain
  note velocity           <- peak angular speed of the stroke (rad/s)
  accent note (channel 3) <- each detected hit (sharp stop), on the chord root, velocity from the deceleration
Actions are tuples ("on", ch, note, vel) / ("off", ch, note) / ("cc", ch, num, val) with a time stamp.
"""
from dataclasses import dataclass
import math

import numpy as np

from .chords import ChordSlot, voice_slot
from .placement import Scorer, model_slots
from .theory import Key, nrt, nrt_path, progression_quality, triad_name, tonnetz_coords


@dataclass
class MusicParams:
    home_tonic: int = 0
    home_mode: str = "major"
    pad_ch: int = 1
    bass_ch: int = 2
    accent_ch: int = 3
    accent_note: int = 76                   # accent register (chord root is added in octaves above C5)
    conf_min: float = 0.5
    # hold thresholds: inter-stroke gaps inside occurrences have p99 0.45-1.0 s, section breaks last 3-16 s
    cadence_s: float = 1.2
    section_s: float = 4.0
    home_s: float = 12.0
    release_s: float = 6.0                  # pad released after this much stillness
    nrt_cycle: str = "RL"                   # transforms applied in turn at section breaks (LR chain walks the Tonnetz)
    usage_penalty: float = 0.35             # online placement: cost of a chord already used
    allow_dim: bool = False
    vel_lo: int = 48
    vel_hi: int = 112
    omega_lo: float = 1.0                   # rad/s -> vel_lo
    omega_hi: float = 8.0                   # rad/s -> vel_hi
    closure_cuts: tuple = (0.33, 0.66)      # finger closure thresholds for inversions 1 and 2 (model without cuts)
    inv_hysteresis: float = 0.05            # per-letter hysteresis around the cuts, at most this ...
    inv_hysteresis_rel: float = 0.25        # ... and at most this share of the distance between the two cuts
    soprano: bool = True                    # letter-specific top voice (see the module text)
    top_lo: int = 67                        # soprano window [top_lo, top_lo + 12), next octave for rank >= 3
    cc_expression: int = 11
    cc_brightness: int = 74
    cc_instrument: int = 16
    acc_lo: float = 0.3                     # m/s^2
    acc_hi: float = 8.0
    tilt_lo: float = 0.0                    # deg
    tilt_hi: float = 90.0
    cc_tau_s: float = 0.12                  # smoothing of the continuous controls
    cc_min_step: int = 2
    accent: bool = True
    passing_tone: bool = True
    # placement (placement.py)
    beta: float = 4.0                       # weight of the progression and crowding terms
    spread: float = 0.15                    # lam: weight of the crowding term (offline placement)
    rho_max: float = 0.5                    # largest prior mass on seventh and borrowed slots
    e_min: float = 8.0                      # effective strokes below which a letter stays on triads


def _lin(x, lo, hi, a, b):
    if not math.isfinite(x):
        return a
    u = min(1.0, max(0.0, (x - lo) / (hi - lo)))
    return int(round(a + u * (b - a)))


@dataclass
class ChordEvent:
    t: float
    letter: int
    degree: int
    roman: str
    chord: str
    inversion: int
    key: str
    notes: list
    conf: float
    kind: str = "letter"                    # letter | cadence | modulation | home | hold | passing


class MusicEngine:
    def __init__(self, params=None, slots=None, closure_cuts=None):
        self.p = params or MusicParams()
        self.home = Key(self.p.home_tonic, self.p.home_mode)
        self.key = Key(self.home.tonic, self.home.mode)
        self.slot = {int(k): s for k, s in (slots or {}).items()}        # letter id -> chord slot (permanent)
        self.degree = {k: int(s.degree) for k, s in self.slot.items()}    # letter id -> degree of its slot
        self.usage = [0] * 7
        for d in self.degree.values():
            self.usage[d] += 1
        cuts = tuple(float(c) for c in closure_cuts) if closure_cuts else tuple(self.p.closure_cuts)
        self.cuts = cuts if len(cuts) == 2 and cuts[1] > cuts[0] else tuple(self.p.closure_cuts)
        self.rank = {}                      # letter id -> rank among the letters of its chord (soprano)
        self.rank_n = {}
        for l in sorted(self.degree):
            self._set_rank(l)
        self.closure = {}                   # letter id -> (running mean finger closure, n)
        self.letter_inv = {}                # letter id -> current inversion (hysteresis)
        self.prev_degree = None
        self.sounding = []                  # pad notes
        self.bass_note = None
        self.current = None                 # (degree, inversion)
        self.cadenced = False
        self.modulated_rest = False
        self.at_home = True
        self.nrt_i = 0
        self.log = []
        self.cc_state = {}
        self.cc_smooth = {}
        self.cc_t = None
        self.scorer = Scorer(self.p, self.home)
        self.slot_usage = {}
        for s in self.slot.values():
            self.slot_usage[s] = self.slot_usage.get(s, 0) + 1
        self.cur_slot = None
        self.prev_slot = None

    # ---------------------------------------------------------------- harmony helpers
    def chord_id(self, letter):
        """What letters share when they sound the same chord: the slot code."""
        return self.slot[letter].code if letter in self.slot else self.degree[letter]

    def _set_rank(self, letter):
        if letter in self.rank:
            return
        c = self.chord_id(letter)
        self.rank[letter] = self.rank_n.get(c, 0)
        self.rank_n[c] = self.rank[letter] + 1

    def top(self, letter, kind):
        """(chord tone, octave) of the soprano, or None for the voice-leading voicing."""
        if not self.p.soprano:
            return None
        r = self.rank.get(letter, 0) if kind == "letter" else 0      # cadence / modulation: root on top
        return (r % 3, 1 if r >= 3 else 0)

    def assign_degree(self, letter, context=None):
        """Slot of a letter, fixed at its first full sounding (after probation); returns its degree. context: the
        session's bigram counts {(a, b): n}. The first letter of an empty vocabulary is the tonic."""
        if letter in self.slot:
            return self.slot[letter].degree
        s = self._place_online(letter, context) if self.slot else ChordSlot(0)
        self.slot[letter] = s
        self.slot_usage[s] = self.slot_usage.get(s, 0) + 1
        self.degree[letter] = s.degree
        self.usage[s.degree] += 1
        self._set_rank(letter)
        return s.degree

    def _place_online(self, letter, context):
        """Placement of a new letter with the terms of the offline placement: the transition that is happening now,
        the observed transitions to and from already-placed letters, the colour prior and the crowding of each
        slot. Without any observed transition to a placed letter, the triad with the best root motion from the
        current chord, less usage_penalty per letter already on its degree."""
        sc, p = self.scorer, self.p
        n_in = {a: c for (a, b), c in (context or {}).items() if b == letter and a in self.slot and a != letter}
        n_out = {b: c for (a, b), c in (context or {}).items() if a == letter and b in self.slot and b != letter}
        if not (n_in or n_out):
            prev = self.prev_degree if self.prev_degree is not None else 0
            best, best_s = 0, -1e9
            for d in range(7):
                _, q = self.key.degree_triad(d)
                if q == "dim" and not p.allow_dim:
                    continue
                s = progression_quality(self.key, prev, d) - p.usage_penalty * self.usage[d]
                if s > best_s + 1e-9:
                    best, best_s = d, s
            return ChordSlot(best)
        n_l = max(sum(n_in.values()), sum(n_out.values()), 1.0)
        tot = n_l + sum(sum(c for (a, b), c in context.items() if b == k) for k in self.slot)
        rich = sc.log_rich(n_l / max(tot, 1.0), 1.0, n_l, len(self.slot) + 1)
        prev = self.prev_slot if self.prev_slot is not None else ChordSlot(0)
        best, best_v = ChordSlot(0), -math.inf
        for i, s in enumerate(sc.slots):
            if not np.isfinite(rich[i]):
                continue
            v = p.beta * sc.Q[sc.index.get(prev, 0), i]                    # the transition that is happening now
            for a, c in n_in.items():
                v += c * p.beta * sc.Q[sc.index[self.slot[a]], i] if self.slot[a] in sc.index else 0.0
            for b, c in n_out.items():
                if self.slot[b] in sc.index:
                    v += c * (p.beta * sc.Q[i, sc.index[self.slot[b]]])
            # crowding, scaled by the evidence like the offline term (which scales with N), so that more counts do
            # not let the progression term override it; 1 = the transition that is happening now
            v += rich[i] - p.beta * p.usage_penalty * (1.0 + sum(n_in.values()) + sum(n_out.values())) * self.slot_usage.get(s, 0)
            if v > best_v + 1e-9:
                best, best_v = s, v
        return best

    def inversion(self, closure, letter=None):
        """Inversion from finger closure. Per letter, the running mean closure of its strokes is used with a
        hysteresis around the cuts, so a letter keeps its inversion unless the performer consistently changes the
        hand shape for that movement."""
        if closure is None or not math.isfinite(closure):
            return self.letter_inv.get(letter, 0)
        a, b = self.cuts
        h = min(self.p.inv_hysteresis, self.p.inv_hysteresis_rel * (b - a))
        if letter is None:
            return 0 if closure < a else (1 if closure < b else 2)
        m, n = self.closure.get(letter, (closure, 0))
        n = min(n + 1, 20)
        m = m + (closure - m) / n
        self.closure[letter] = (m, n)
        cur = self.letter_inv.get(letter)
        new = 0 if m < a else (1 if m < b else 2)
        if cur is not None and new != cur:
            edges = (a, b)
            if any(abs(m - e) < h for e in edges):
                new = cur
        self.letter_inv[letter] = new
        return new

    def _change(self, t, degree, inv, vel, letter, conf, kind):
        slot = self.slot[letter] if (kind == "letter" and letter in self.slot) else ChordSlot(degree)
        root, _ = slot.triad(self.key)
        notes = voice_slot(slot.pcs(self.key), inv, self.sounding or None, top=self.top(letter, kind),
                           top_lo=self.p.top_lo)
        acts = [(t, "off", self.p.pad_ch, n) for n in self.sounding]
        if self.bass_note is not None:
            acts.append((t, "off", self.p.bass_ch, self.bass_note))
        acts += [(t, "on", self.p.pad_ch, n, vel) for n in notes[1:]]
        self.bass_note = notes[0] - 12
        acts.append((t, "on", self.p.bass_ch, self.bass_note, vel))
        self.sounding = notes[1:]
        self.current = (slot.degree, inv)
        self.prev_degree = slot.degree
        self.prev_slot = self.cur_slot = slot
        ev = ChordEvent(t, letter, slot.degree, slot.roman(self.key), slot.name(self.key), inv, self.key.name(), notes, conf, kind)
        ev.slot, ev.root = slot.code, int(root)
        self.log.append(ev)
        return acts

    def release(self, t):
        self.cur_slot = None
        acts = [(t, "off", self.p.pad_ch, n) for n in self.sounding]
        if self.bass_note is not None:
            acts.append((t, "off", self.p.bass_ch, self.bass_note))
        self.sounding, self.bass_note, self.current = [], None, None
        return acts

    # ---------------------------------------------------------------- events
    def letter(self, t, rec, closure=None, peak_omega=None, context=None):
        """A committed stroke. rec: dict(id, conf, tentative); context: bigram counts of the letter session."""
        self.cadenced = False
        self.modulated_rest = False
        lid, conf = int(rec.get("id", -1)), float(rec.get("conf", 0.0))
        if lid < 0:
            return []
        vel = _lin(peak_omega if peak_omega is not None else float("nan"), self.p.omega_lo, self.p.omega_hi,
                   self.p.vel_lo, self.p.vel_hi)
        if rec.get("tentative") and lid not in self.degree:
            if not self.p.passing_tone:
                return []
            scale = self.key.scale
            top = self.sounding[-1] if self.sounding else 72
            cand = [n for n in range(top - 3, top + 4) if n % 12 in scale and n != top]
            note = min(cand, key=lambda n: (abs(n - top), n)) if cand else top
            self.log.append(ChordEvent(t, lid, -1, "~", "passing", 0, self.key.name(), [note], conf, "passing"))
            return [(t, "on", self.p.pad_ch, note, max(30, vel // 2)), (t + 0.25, "off", self.p.pad_ch, note)]
        if conf < self.p.conf_min and self.current is not None:
            self.log.append(ChordEvent(t, lid, self.current[0], self.key.roman(self.current[0]), "hold",
                                       self.current[1], self.key.name(), list(self.sounding), conf, "hold"))
            return []
        d = self.assign_degree(lid, context)
        return self._change(t, d, self.inversion(closure, lid), vel, lid, conf, "letter")

    def hit(self, t, strength):
        if not self.p.accent:
            return []
        root = self.cur_slot.triad(self.key)[0] if (self.current and self.cur_slot is not None) else self.key.tonic
        vel = _lin(strength, 5.0, 40.0, 40, 120)
        return [(t, "on", self.p.accent_ch, 72 + root, vel), (t + 0.08, "off", self.p.accent_ch, 72 + root)]

    def stillness(self, t, held_s):
        """Called every control tick while both hands are still; held_s = time since the last stroke ended."""
        acts = []
        if held_s >= self.p.cadence_s and not self.cadenced and self.current is not None:
            self.cadenced = True
            if self.current[0] != 0:
                acts += self._change(t, 0, 0, 56, -1, 1.0, "cadence")
        if held_s >= self.p.section_s and not self.modulated_rest:
            self.modulated_rest = True
            op = self.p.nrt_cycle[self.nrt_i % len(self.p.nrt_cycle)]
            self.nrt_i += 1
            root, q = nrt(op, *self.key.tonic_triad())
            self.key = Key.from_triad(root, q)
            self.at_home = False
            self.prev_degree = 0
            self.log.append(ChordEvent(t, -1, 0, op, triad_name(root, q), 0, self.key.name(), [], 1.0, "modulation"))
            if self.sounding:
                acts += self._change(t, 0, 0, 56, -1, 1.0, "modulation")
        if held_s >= self.p.home_s and not self.at_home:
            path = nrt_path(self.key.tonic_triad(), self.home.tonic_triad()) or ""
            self.key = Key(self.home.tonic, self.home.mode)
            self.at_home = True
            self.nrt_i = 0
            self.log.append(ChordEvent(t, -1, 0, path, self.home.name(), 0, self.key.name(), [], 1.0, "home"))
        if held_s >= self.p.release_s and self.sounding:
            acts += self.release(t)
        return acts

    def controls(self, t, acc_dyn, tilt_deg, fsr):
        """Continuous physical controls (call at the control rate, e.g. 50 Hz)."""
        dt = 0.02 if self.cc_t is None else max(1e-3, t - self.cc_t)
        self.cc_t = t
        a = 1 - math.exp(-dt / self.p.cc_tau_s)
        vals = {self.p.cc_expression: _lin(acc_dyn, self.p.acc_lo, self.p.acc_hi, 20, 127),
                self.p.cc_brightness: _lin(tilt_deg, self.p.tilt_lo, self.p.tilt_hi, 10, 127),
                self.p.cc_instrument: _lin(fsr, 0.0, 1.0, 0, 127)}
        acts = []
        for cc, v in vals.items():
            s = self.cc_smooth.get(cc, v)
            s = s + a * (v - s) if cc != self.p.cc_instrument else v      # instrument switch is not smoothed
            self.cc_smooth[cc] = s
            out = int(round(s))
            if cc == self.p.cc_instrument:
                out = 0 if fsr < 0.25 else (127 if fsr > 0.45 else self.cc_state.get(cc, 0))   # hysteresis
            if abs(out - self.cc_state.get(cc, -99)) >= self.p.cc_min_step or (out in (0, 127) and self.cc_state.get(cc) != out):
                self.cc_state[cc] = out
                acts.append((t, "cc", self.p.pad_ch, cc, out))
        return acts

    def panic(self, t):
        return self.release(t)

    # ---------------------------------------------------------------- state for the UI
    def status(self):
        cur = self.log[-1] if self.log else None
        tri = self.key.tonic_triad()
        return dict(key=self.key.name(), chord=cur.chord if cur else "-", roman=cur.roman if cur else "-",
                    inversion=cur.inversion if cur else 0, tonnetz=tonnetz_coords(*tri),
                    degrees=dict(self.degree), slots={k: s.code for k, s in self.slot.items()})


def make_music(params=None, model=None, trained=False):
    """The music engine for a take. model + trained: the letters of the model are already placed (perform / adapt,
    and the model fitted at the start of a fresh-space teach take)."""
    params = params or MusicParams()
    slots = model_slots(model, params) if (model is not None and trained) else {}
    return MusicEngine(params, slots, closure_cuts=model.meta.get("closure_cuts") if model is not None else None)


def closure_cuts(closure, min_strokes=30, min_gap=1e-3):
    """Inversion cuts from the training strokes' finger closure: its tertiles (label-free). None when there are
    too few finite values or the two tertiles coincide (the model then uses MusicParams.closure_cuts)."""
    c = np.asarray(closure if closure is not None else [], float).ravel()
    c = c[np.isfinite(c)]
    if len(c) < min_strokes:
        return None
    a, b = (float(x) for x in np.quantile(c, [1 / 3, 2 / 3]))
    return [a, b] if b - a >= min_gap else None
