"""Does the vocabulary grow correctly when new material appears?

Manuscript: paragraph "New Material" and Table 4 (vocabulary growth when one sequence is withheld from training).

The evaluation takes repeat the three sequences (A, B, C) of the training takes, so vocabulary growth is
never tested on new material. This script builds that test from the existing recordings:

  model F  trained on all three sequences
  model H  trained with every occurrence of one sequence X removed (X is then new material at test time)

Both are trained only on the spaced sections of Record_1 and Record_2, where occurrence boundaries are measured from
the rests, so X can be removed cleanly. Each of the six evaluation takes that have spaced sections is replayed with
H in Perform (frozen vocabulary) and Perform + learn (growing vocabulary), and with F in Perform as the reference.

Run from the repository root (about 10 minutes; it replays 6 performances x 3 withheld sequences x 3 seeds):
  python -B experiments/clip27/heldout_sequence.py [--seeds 3] [--holdout C A B]
Output: results/clip27/heldout_sequence.json and a printed summary. Rows of Table 4, per withheld sequence:
  Tokens      k_trained -> k_final (reference model: k_reference)
  New tokens  new_share_X (withheld), new_share_other (known)
  AMI         ami_X_frozen, ami_X_grown          Stability  ami_other_stability
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import adjusted_mutual_info_score as ami

sys.path.insert(0, str(Path(__file__).resolve().parent))
from continuous_decode import OUT, PAPER  # noqa: E402  (paths; also puts the repository root on sys.path)
from temlim.data.structure import load_structure  # noqa: E402
from temlim.eval import replay as RP  # noqa: E402
from temlim.model.letters import LetterModel  # noqa: E402
from temlim.paths import LIBRARY  # noqa: E402

TAKES = LIBRARY / "takes"
CACHE = PAPER / "cache"
TRAIN = ("Record_1", "Record_2")
TEST = ("Perform_1", "Perform_2", "PerformLearn_1", "PerformLearn_2", "PerformLearn_3", "TeachFresh_1")


def take(name):
    return next(p for p in sorted(TAKES.iterdir()) if p.name.endswith(name))


def lev(a, b):
    d = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, cb in enumerate(b, 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (ca != cb))
    return d[-1]


def ned(a, b):
    return lev(a, b) / max(len(a), len(b), 1)


def train_pool(struct, times, holdout):
    """Strokes of the spaced sections; with a holdout, minus every span that contains an occurrence of it."""
    mids = times.mean(axis=1)
    keep, drop = np.zeros(len(mids), bool), np.zeros(len(mids), bool)
    for o in struct["occurrences"]:
        if not struct["spaced"][o.section]:
            continue
        a, b = (o.start, o.end) if o.measured else (o.group or (o.start, o.end))
        inside = (mids >= a) & (mids < b)
        keep |= inside
        if holdout and o.type == holdout:
            drop |= inside
    return keep & ~drop


def fit(holdout, seed):
    data = []
    for n in TRAIN:
        t = take(n)
        d = RP.item_strokes(t, CACHE)
        m = train_pool(load_structure(t), d["times"], holdout)
        data.append(dict(T=d["T"][m], closure=d["closure"][m]))
    model = LetterModel().fit(data, seed=seed)
    return model, sum(len(d["T"]) for d in data)


def strings(labels, times, occ):
    mids = times.mean(axis=1)
    return [tuple(int(x) for x in labels[(mids >= o.start) & (mids < o.end)]) for o in occ]


def nn_accuracy(strs, occ, queries):
    """Share of query occurrences whose nearest other occurrence (two temporal neighbours excluded) has their type."""
    hits = []
    for i in queries:
        cand = [j for j in range(len(occ)) if abs(j - i) > 1]
        if not cand:
            continue
        j = min(cand, key=lambda k: ned(strs[i], strs[k]))
        hits.append(occ[j].type == occ[i].type)
    return float(np.mean(hits)) if hits else float("nan")


def score(take_path, mF, mH, X):
    struct = load_structure(take_path)
    occ = [o for o in struct["occurrences"] if o.measured]
    rF = RP.run_item(take_path, mF, "perform")
    rHp = RP.run_item(take_path, mH, "perform")
    rHa = RP.run_item(take_path, mH, "adapt")
    times = rHa["times"]
    mids = times.mean(axis=1)
    in_X, in_other = np.zeros(len(mids), bool), np.zeros(len(mids), bool)
    for o in occ:
        m = (mids >= o.start) & (mids < o.end)
        if o.type == X:
            in_X |= m
        else:
            in_other |= m
    trained = {L.id for L in mH.vocab.letters}
    new = ~np.isin(rHa["corrected"], list(trained))
    out = dict(
        births=int(len(rHa["births"])), expired=int(len(rHa["expiries"])),
        births_in_X=int(np.sum(in_X[rHa["births"]])), births_in_other=int(np.sum(in_other[rHa["births"]])),
        strokes_X=int(in_X.sum()), strokes_other=int(in_other.sum()),
        k_trained=len(trained), k_final=int(rHa["k_final"]), k_reference=len(mF.vocab.letters),
        # do the grown tokens recover the partition a model trained on X gives? (X strokes only)
        ami_X_frozen=float(ami(rF["corrected"][in_X], rHp["corrected"][in_X])),
        ami_X_grown=float(ami(rF["corrected"][in_X], rHa["corrected"][in_X])),
        ami_X_grown_live=float(ami(rF["corrected"][in_X], rHa["raw"][in_X])),
        # are the old tokens left alone? (strokes of the two known sequences)
        ami_other_stability=float(ami(rHp["corrected"][in_other], rHa["corrected"][in_other])),
        new_share_X=float(new[in_X].mean()), new_share_other=float(new[in_other].mean()),
    )
    mixed = [i for i, o in enumerate(occ) if o.phase == "mixed"]
    qX = [i for i in mixed if occ[i].type == X]
    for tag, r, key in (("ref", rF, "corrected"), ("frozen", rHp, "corrected"), ("grown", rHa, "corrected"),
                        ("grown_live", rHa, "raw")):
        s = strings(r[key], r["times"], occ)
        out[f"nn_{tag}"] = nn_accuracy(s, occ, mixed)
        out[f"nn_X_{tag}"] = nn_accuracy(s, occ, qX)
        sx = [s[i] for i, o in enumerate(occ) if o.type == X]
        pair = [ned(a, b) for i, a in enumerate(sx) for b in sx[i + 1:]]
        out[f"ned_X_{tag}"] = float(np.mean(pair)) if pair else float("nan")
        if tag in ("grown_live", "ref") and len(sx) >= 4:
            med = min(sx[2:], key=lambda a: sum(ned(a, b) for b in sx[2:]))       # medoid of the later occurrences
            out[f"curve_{tag}"] = [ned(a, med) for a in sx]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--holdout", nargs="*", default=["C", "A", "B"])
    a = ap.parse_args()
    res = {}
    for seed in range(a.seeds):
        mF, nF = fit(None, seed)
        for X in a.holdout:
            mH, nH = fit(X, seed)
            for n in TEST:
                t0 = time.time()
                r = score(take(n), mF, mH, X)
                r.update(train_strokes_ref=nF, train_strokes=nH)
                res.setdefault(X, {}).setdefault(n, {})[seed] = r
                print(f"[seed {seed}] holdout {X} {n:15s} {time.time() - t0:4.0f}s  births {r['births']:2d} "
                      f"(in X {r['births_in_X']}, in known {r['births_in_other']})  AMI on X: frozen {r['ami_X_frozen']:.2f} "
                      f"grown {r['ami_X_grown']:.2f}  1-NN X: frozen {r['nn_X_frozen']:.2f} grown {r['nn_X_grown']:.2f} "
                      f"ref {r['nn_X_ref']:.2f}", flush=True)
            (OUT / "heldout_sequence.json").write_text(json.dumps(res, indent=1))
    print("\n=== summary: mean over takes of the seed means (sd over takes) ===")
    keys = ["train_strokes", "k_trained", "k_final", "k_reference", "births", "expired", "births_in_X", "births_in_other",
            "new_share_X", "new_share_other", "ami_X_frozen", "ami_X_grown", "ami_X_grown_live", "ami_other_stability",
            "nn_ref", "nn_frozen", "nn_grown", "nn_grown_live", "nn_X_ref", "nn_X_frozen", "nn_X_grown", "nn_X_grown_live",
            "ned_X_ref", "ned_X_frozen", "ned_X_grown", "ned_X_grown_live"]
    for X in res:
        print(f"-- holdout {X}")
        for k in keys:
            per_take = [np.nanmean([s[k] for s in res[X][n].values()]) for n in res[X]]
            print(f"   {k:22s} {np.nanmean(per_take):6.2f} ± {np.nanstd(per_take):.2f}")
        for tag in ("grown_live", "ref"):
            curves = [s[f"curve_{tag}"] for n in res[X] for s in res[X][n].values() if f"curve_{tag}" in s]
            L = min(len(c) for c in curves) if curves else 0
            if L:
                print(f"   distance of the k-th X occurrence to the later medoid ({tag}): "
                      + " ".join(f"{np.mean([c[i] for c in curves]):.2f}" for i in range(L)))


if __name__ == "__main__":
    main()
