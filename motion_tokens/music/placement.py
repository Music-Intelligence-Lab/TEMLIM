"""Placement of letters on chord slots: which chord a movement letter sounds.

Offline (trained models). A placement m maps each letter to a slot of chords.slot_set. With the letter bigram counts
n(a, b) of the training recordings (vocab.bigram), the placement maximises

    J(m) = H(m) - U(m) + C(m)
    H    progressions   beta * sum_{a != b} n(a, b) Q(m(a), m(b))           Q = chords.slot_quality
    U    crowding       beta * lam * N * |S| * sum_s pi_s^2                 pi_s = share of the training strokes whose
                                                                            letter is placed on slot s, N = number of
                                                                            bigrams, |S| = number of candidate slots
    C    colour         sum_l log p(m(l) | l)
  colour prior, per letter l with count share w_l, confidence c_l in [0, 1] (1 when not given) and K letters:
                x_l = K w_l c_l                    (1 = a letter of average frequency, fully confident)
                rho_l = rho_max x_l / (x_l + 1)    probability mass on the seventh and borrowed slots
                log p(slot | l) = log((1 - rho_l) / #triads)  for a triad,  log(rho_l / #colour)  otherwise
            and rho_l = 0 (triads only) when the effective evidence n_l c_l is below e_min strokes.
            A rare letter has almost no bigram counts, so the progression term cannot decide its chord; the prior
            does, and keeps it on a triad. Only counts and confidence enter: no label.
Search: greedy initialisation in order of frequency, then coordinate ascent; the most frequent letter is the tonic.
Everything is deterministic (fixed slot order, strict improvement).

Online (MusicEngine.assign_degree). A letter born during a take is placed once, at its first full sounding, from the
chord that precedes it and its already-placed neighbours, with the same terms. It is never revised: a revision would
change the chord of a movement the performer has already heard, and a repeated choreography would stop replaying its
progression. At its first sounding a letter has only a handful of strokes, below e_min, so letters grown during a
take are placed on triads; sevenths and borrowed chords go to trained letters, whose counts are known when they are
placed.
"""
import math

import numpy as np

from .chords import TRIAD, ChordSlot, slot_quality, slot_set
from .theory import Key


class Scorer:
    """Slot set and Q matrix in the home key, and the colour prior."""

    def __init__(self, par, key=None):
        self.par = par
        self.key = key or Key(par.home_tonic, par.home_mode)
        self.slots = slot_set(self.key, par.allow_dim)
        self.index = {s: i for i, s in enumerate(self.slots)}
        self.Q = np.array([[slot_quality(self.key, a, b) for b in self.slots] for a in self.slots])
        self.plain = np.array([s.kind == TRIAD for s in self.slots])

    def log_rich(self, share, conf, n, k):
        """log p(slot | letter) for every slot."""
        n_plain, n_rich = int(self.plain.sum()), int((~self.plain).sum())
        x = k * share * conf
        rho = 0.0 if (n * conf < self.par.e_min or n_rich == 0) else self.par.rho_max * x / (x + 1.0)
        out = np.full(len(self.slots), -math.inf)
        out[self.plain] = math.log((1.0 - rho) / n_plain)
        if rho > 0:
            out[~self.plain] = math.log(rho / n_rich)
        return out


def place(bigram, counts, par=None, conf=None, key=None):
    """Offline placement. bigram {(a, b): n}, counts {letter: n}, conf {letter: mean confidence} (optional).
    Returns {letter: ChordSlot}."""
    if par is None:
        from .engine import MusicParams
        par = MusicParams()
    sc = Scorer(par, key)
    letters = sorted(counts, key=lambda k: (-counts[k], k))
    li = {l: i for i, l in enumerate(letters)}
    K, S = len(letters), len(sc.slots)
    cnt = np.array([float(counts[l]) for l in letters])
    tot = max(cnt.sum(), 1.0)
    C = np.zeros((K, K))
    for (a, b), n in bigram.items():
        if a != b and a in li and b in li:
            C[li[a], li[b]] += n
    N = max(C.sum(), 1.0)
    rich = np.array([sc.log_rich(cnt[i] / tot, 1.0 if conf is None else float(conf.get(letters[i], 1.0)), cnt[i], K)
                     for i in range(K)])
    beta, lam = par.beta, par.spread

    def objective(m):
        """m: slot index per placed letter (array, -1 = not placed yet)."""
        on = np.flatnonzero(m >= 0)
        Qm = sc.Q[np.ix_(m[on], m[on])]
        Cm = C[np.ix_(on, on)]
        like = beta * float((Cm * Qm).sum())
        use = np.bincount(m[on], weights=cnt[on], minlength=S) / tot
        prior = -beta * N * lam * S * float(np.sum(use ** 2)) + float(rich[on, m[on]].sum())
        return like + prior

    m = np.full(K, -1)
    tonic = sc.index[ChordSlot(0)]
    for i in range(K):
        if i == 0:
            m[i] = tonic
            continue
        best, best_v = None, -math.inf
        for s in range(S):
            if not np.isfinite(rich[i, s]):
                continue
            m[i] = s
            v = objective(m)
            if v > best_v + 1e-12:
                best, best_v = s, v
        m[i] = best
    for _ in range(30):
        changed = False
        for i in range(1, K):                      # the most frequent letter stays the tonic
            cur, cur_v = m[i], objective(m)
            best, best_v = cur, cur_v
            for s in range(S):
                if s == cur or not np.isfinite(rich[i, s]):
                    continue
                m[i] = s
                v = objective(m)
                if v > best_v + 1e-12:
                    best, best_v = s, v
            m[i] = best
            changed |= best != cur
        if not changed:
            break
    return {letters[i]: sc.slots[m[i]] for i in range(K)}


def model_slots(model, par):
    """Slots of a trained model's letters. Uses the placement stored with the model when there is one; otherwise
    places the letters from the model's own counts and bigrams (deterministic)."""
    meta = model.meta.get("placement") or {}
    if meta.get("slots"):
        return {int(k): ChordSlot.from_code(v) for k, v in meta["slots"].items()}
    if model.vocab is None:
        return {}
    counts = {L.id: L.n for L in model.vocab.letters}
    big = {k: v for k, v in model.vocab.bigram.items() if k[0] in counts and k[1] in counts}
    return place(big, counts, par)


def placement_meta(slots, par):
    """What a saved model stores about the placement of its letters."""
    return dict(beta=par.beta, spread=par.spread, rho_max=par.rho_max, e_min=par.e_min,
                slots={str(k): s.code for k, s in slots.items()})
