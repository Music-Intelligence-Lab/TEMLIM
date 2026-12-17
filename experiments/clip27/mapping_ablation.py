"""What does each term of the chord placement do?  J(sigma) = H - U + V  (temlim/music/placement.py)

Manuscript: Sect. "Chord Mapping" and Table 5 (columns: chords, info, Q, rare colour).

  H  progressions: frequent token transitions should be strong root motions
  U  crowding:     strokes should be spread over the chords
  V  colour:       seventh and borrowed chords only for frequent tokens

The placement is computed from the token counts and transitions of the TRAINING recordings (the trained model of
each seed) with the full objective, with one term removed, and at random. It is then scored on the twelve EVALUATION
performances (stored Perform replays), so the scores show what transfers to new performances:

  chords      number of distinct chords sounded (of 17)
  info        entropy of the chords divided by the entropy of the tokens: the share of the token information that
              the harmony keeps (1 when no two tokens share a chord)
  Q           mean progression score of consecutive strokes with different chords and no rest (> 1.2 s) between them
  colour      share of the strokes that sound a seventh or borrowed chord
  rare colour share of the tokens with fewer than e_min training strokes that are placed on such a chord

Run from the repository root, after `python -m temlim results`:
  python -B experiments/clip27/mapping_ablation.py     -> results/clip27/mapping_ablation.json and a printed table
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import continuous_decode as CD  # noqa: E402
import temlim.music.placement as PL  # noqa: E402
from temlim.eval import replay as RP  # noqa: E402
from temlim.music.engine import MusicParams  # noqa: E402
from temlim.paths import LIBRARY  # noqa: E402

RES = CD.PAPER
TRAIN = sorted(p for p in (LIBRARY / "takes").iterdir() if p.is_dir() and "_record_" in p.name)
TEST = CD.TAKES
Base = PL.Scorer
PAR = MusicParams()
REF = Base(PAR)                                   # the real Q matrix and slot list, for scoring
S = len(REF.slots)
PLAIN = REF.plain


class Variant(Base):
    use_H = use_V = True

    def __init__(self, par, key=None):
        super().__init__(par, key)
        if not self.use_H:
            self.Q = np.zeros_like(self.Q)

    def log_rich(self, share, conf, n, k):
        return super().log_rich(share, conf, n, k) if self.use_V else np.zeros(len(self.slots))


def placement(model, H=True, U=True, V=True):
    counts = {L.id: L.n for L in model.vocab.letters}
    big = {k: v for k, v in model.vocab.bigram.items() if k[0] in counts and k[1] in counts}
    par = MusicParams()
    if not U:
        par.spread = 0.0
    Variant.use_H, Variant.use_V = H, V
    PL.Scorer = Variant
    try:
        slots = PL.place(big, counts, par)
    finally:
        PL.Scorer = Base
    return {k: REF.index[s] for k, s in slots.items()}, counts


def entropy(x):
    _, c = np.unique(x, return_counts=True)
    p = c / c.sum()
    return float(-(p * np.log2(p)).sum())


def score(sigma, counts, seed):
    out = []
    rare = [k for k, n in counts.items() if n < PAR.e_min]
    for t in TEST:
        times, lab = CD.load(t, seed)
        ok = np.array([int(k) in sigma for k in lab])
        times, lab = times[ok], lab[ok]
        ch = np.array([sigma[int(k)] for k in lab])
        gap = times[1:, 0] - times[:-1, 1]
        m = (gap < 1.2) & (ch[1:] != ch[:-1])
        out.append(dict(chords=len(set(ch.tolist())), info=entropy(ch) / entropy(lab),
                        Q=float(REF.Q[ch[:-1][m], ch[1:][m]].mean()), colour=float((~PLAIN[ch]).mean())))
    r = {k: [o[k] for o in out] for k in out[0]}
    r["rare_colour"] = [float(np.mean([not PLAIN[sigma[k]] for k in rare])) if rare else float("nan")] * len(out)
    r["n_rare"] = len(rare)
    return r


def main():
    variants = [("full", dict()), ("no_H", dict(H=False)), ("no_U", dict(U=False)), ("no_V", dict(V=False))]
    res = {name: [] for name, _ in variants}
    res["random"] = []
    for seed in range(5):
        model = RP.train(TRAIN, seed, cache_dir=RES / "cache", model_cache=RES / "models")
        for name, kw in variants:
            sigma, counts = placement(model, **kw)
            res[name].append(score(sigma, counts, seed))
        rng = np.random.default_rng(seed)
        acc = []
        for _ in range(200):
            sigma = {k: int(rng.integers(S)) for k in counts}
            acc.append(score(sigma, counts, seed))
        res["random"].append({k: (np.mean([a[k] for a in acc], axis=0).tolist() if k != "n_rare" else acc[0][k]) for k in acc[0]})
        print(f"seed {seed}: tokens {len(counts)}, rare tokens {res['full'][-1]['n_rare']}", flush=True)
    summary = {}
    print("\nplacement   chords used    info kept      Q              colour share   rare tokens on colour")
    for name in res:
        row = {}
        for k in ("chords", "info", "Q", "colour", "rare_colour"):
            per_take = np.nanmean([r[k] for r in res[name]], axis=0)          # mean over seeds, per performance
            row[k] = (float(np.nanmean(per_take)), float(np.nanstd(per_take, ddof=1)))
        summary[name] = row
        print(f"{name:10s}  " + "   ".join(f"{row[k][0]:5.2f} ± {row[k][1]:.2f}" for k in row))
    (CD.OUT / "mapping_ablation.json").write_text(json.dumps(dict(summary=summary, runs=res), indent=1))


if __name__ == "__main__":
    main()
