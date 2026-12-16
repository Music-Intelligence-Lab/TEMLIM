"""Can the vocabulary be trained on movement without rests?

Manuscript: last sentence of the paragraph "Continuous Dancing" (a model trained only on the continuous sections
reaches 0.98 with rests and 0.92 in continuous dancing).

The model of the paper is trained on the three Record performances, which contain sections with rests between
occurrences and continuous sections. Training only ever sees strokes (no occurrence boundaries, no labels), but the rests still
shape the data. Here the model is fitted on three pools of training strokes and frozen:

  all          every stroke of the three Record performances (the model of the paper)
  continuous   only the strokes of sections WITHOUT rests (all of Record 3, the continuous sections of Record 1 and 2)
  rests        only the strokes of sections WITH rests (block and mixed sections of Record 1 and 2)

and scored on the twelve evaluation performances exactly as in the paper: nearest-neighbour accuracy on the six
performances with rests, and the order of the sequences decoded from the continuous sections.

Run from the repository root:  python -B experiments/clip27/train_without_rests.py [--seeds 3]     (prints a table)
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tokenizer_baselines as TB  # noqa: E402
from temlim.data.structure import load_structure  # noqa: E402
from temlim.eval import replay as RP  # noqa: E402
from temlim.model.letters import LetterModel  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, default=3)
a = ap.parse_args()


def pool(kind):
    data, n = [], 0
    for t in TB.TRAIN:
        d = RP.item_strokes(t, TB.CACHE)
        st = load_structure(t)
        mids = d["times"].mean(axis=1)
        m = np.zeros(len(mids), bool)
        for (s0, s1, _), spaced in zip(st["sections"], st["spaced"]):
            if kind == "all" or (kind == "rests") == bool(spaced):
                m |= (mids >= s0) & (mids < s1)
        if kind == "all":
            m[:] = True
        if m.sum() >= 18:
            data.append(dict(T=d["T"][m], closure=d["closure"][m]))
            n += int(m.sum())
    return data, n


print("pool         strokes  tokens        rests: accuracy   continuous: accuracy")
for kind in ("all", "continuous", "rests"):
    data, n = pool(kind)
    acc_r, acc_c, ks = {}, {}, []
    for seed in range(a.seeds):
        model = LetterModel().fit(data, seed=seed)
        ks.append(len(model.vocab.letters))
        times, labels = {}, {}
        for t in TB.TEST:
            r = RP.run_item(t, model, "perform")
            times[t.name], labels[t.name] = r["times"], r["corrected"]
        for t in TB.SYSTEMATIC:
            acc_r.setdefault(t.name, []).append(TB.rests_scores(times[t.name], labels[t.name], t)["nn"])
        for k, v in TB.continuous_scores(times, labels).items():
            acc_c.setdefault(k, []).append(v)
    r = [np.mean(v) for v in acc_r.values()]
    c = [np.mean(v) for v in acc_c.values()]
    print(f"{kind:11s}  {n:6d}   {np.mean(ks):4.1f}          {np.mean(r):.2f} ± {np.std(r, ddof=1):.2f}       "
          f"{np.mean(c):.2f} ± {np.std(c, ddof=1):.2f}", flush=True)
