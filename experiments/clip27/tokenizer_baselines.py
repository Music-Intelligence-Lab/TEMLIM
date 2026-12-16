"""Would another tokenizer do as well as the online DP-GMM?

Manuscript: paragraph "Comparison with Other Tokenizers". Its dpgmm row is also the Perform row of Table 3
(tokens, accuracy, within, between) and the 0.93 of the continuous sections.

All tokenizers see the same strokes (the causal segmenter of the paper) in the same trained movement space (descriptor
scaling + PCA), are fitted on the three Record performances without labels, and are then frozen, as in Perform mode.

  dpgmm     the paper's tokens, read from the stored Perform replays (sequential MAP assignment)
  batchdp   the same model and prior fitted in batch by variational inference (scikit-learn BayesianGaussianMixture,
            truncated at 36 components): tests what the one-pass sequential fit costs
  kmeans K  k-means with a fixed number of tokens K, nearest centroid at test time
  dtw       no tokens: occurrences are compared by dynamic time warping over their stroke embeddings

Scores (the ones of the manuscript):
  rests       nearest-neighbour accuracy of the sequence label on the six performances with measured boundaries, with
              the within- and between-sequence distances (temlim.eval.metrics.evaluate, as in paper_results.py)
  continuous  order of the sequences decoded from continuous sections without boundaries (continuous_decode.py), on all
              twelve performances

Run from the repository root, after `python -m temlim results`:
  python -B experiments/clip27/tokenizer_baselines.py     -> results/clip27/tokenizer_baselines.json and a printed table
  (--reuse-continuous keeps the continuous scores of the previous run and recomputes the rest)
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.mixture import BayesianGaussianMixture

sys.path.insert(0, str(Path(__file__).resolve().parent))
import continuous_decode as CD  # noqa: E402
from temlim.data.structure import load_structure  # noqa: E402
from temlim.eval import metrics as M  # noqa: E402
from temlim.eval import replay as RP  # noqa: E402
from temlim.paths import LIBRARY  # noqa: E402

RES = CD.PAPER
CACHE, MODELS = RES / "cache", RES / "models"
ALL = sorted(p for p in (LIBRARY / "takes").iterdir() if p.is_dir())
TRAIN = [t for t in ALL if "_record_" in t.name]
TEST = [t for t in ALL if "_record_" not in t.name]
SEEDS = range(5)
KS = (8, 16, 23, 32)
STRUCT = {t.name: load_structure(t) for t in TEST}
SYSTEMATIC = [t for t in TEST if any(STRUCT[t.name]["spaced"])]


def measured(take):
    return [o for o in STRUCT[take.name]["occurrences"] if o.measured]


def scored(take, times):
    """The occurrences paper_results.py scores: measured boundaries, starting no earlier than 0.5 s before the first stroke."""
    return [o for o in measured(take) if o.start >= times[0, 0] - 0.5]


def rests_scores(times, labels, take):
    ev = M.evaluate(times, labels, scored(take, times), shuffles=50)
    return dict(nn=ev["nn_mixed"], within=ev["ned_within"], between=ev["ned_between"], k=ev["k"])


def strings(times, labels, occ):
    mids = times.mean(axis=1)
    return [tuple(int(x) for x in labels[(mids >= o.start) & (mids < o.end)]) for o in occ]


def continuous_scores(times, labels):
    """labels: take name -> token per stroke (one tokenizer, one seed). Returns take name -> accuracy."""
    tm = {t.name: [(o.type, s) for o, s in zip(measured(t), strings(times[t.name], labels[t.name], measured(t)))
                   if len(s) >= 3] for t in SYSTEMATIC}
    out = {}
    for take in TEST:
        st = STRUCT[take.name]
        tmpl = sorted(set(x for other in SYSTEMATIC if other != take for x in tm[other.name]))
        mids = times[take.name].mean(axis=1)
        err = n = 0
        for si, (s0, s1, _) in enumerate(st["sections"]):
            declared = [o.type for o in st["occurrences"] if o.section == si]
            x = [int(v) for v in labels[take.name][(mids >= s0) & (mids < s1)]]
            if st["spaced"][si] or len(declared) < 2 or len(x) < 4:
                continue
            segs, _ = CD.decode(x, tmpl)
            err += CD.lev([tmpl[ti][0] for _, _, ti in segs], declared)
            n += len(declared)
        out[take.name] = 1 - err / n
    return out


# ------------------------------------------------------------------ no tokens: DTW over stroke embeddings
def dtw(a, b):
    c = cdist(a, b)
    d = np.full((len(a) + 1, len(b) + 1), np.inf)
    d[0, 0] = 0.0
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            d[i, j] = c[i - 1, j - 1] + min(d[i - 1, j], d[i, j - 1], d[i - 1, j - 1])
    return d[-1, -1] / (len(a) + len(b))


def dtw_rests(times, Y, take):
    occ = scored(take, times)
    mids = times.mean(axis=1)
    seqs = [Y[(mids >= o.start) & (mids < o.end)] for o in occ]
    n = len(occ)
    D = np.full((n, n), np.inf)
    for i in range(n):
        for j in range(i + 1, n):
            if len(seqs[i]) and len(seqs[j]):
                D[i, j] = D[j, i] = dtw(seqs[i], seqs[j])
    mixed = np.array([o.phase == "mixed" for o in occ])
    if not mixed.any():
        mixed = np.ones(n, bool)
    return M.nn_accuracy(D, [o.type for o in occ], mixed, shuffles=50)[0]


def dtw_decode(X, templates):
    """One-pass connected template matching: X (n, D) is explained as the concatenation of templates (type, array)
    with the smallest total DTW cost. Returns the decoded types."""
    n = len(X)
    lmax = max(len(t) for _, t in templates) + 4
    C = [cdist(t, X) for _, t in templates]
    best = np.full(n + 1, np.inf)
    back = [None] * (n + 1)
    best[0] = 0.0
    for i in range(n):
        if not np.isfinite(best[i]):
            continue
        L = min(lmax, n - i)
        for ti, c in enumerate(C):
            c = c[:, i:i + L]
            prev = np.cumsum(c[0])                                   # first template stroke against X[i..i+q]
            for p in range(1, len(c)):
                cur = np.empty(L)
                cur[0] = prev[0] + c[p, 0]
                for q in range(1, L):
                    cur[q] = c[p, q] + min(prev[q], cur[q - 1], prev[q - 1])
                prev = cur
            tot = best[i] + prev
            for q in range(L):
                if tot[q] < best[i + q + 1] - 1e-12:
                    best[i + q + 1], back[i + q + 1] = tot[q], (i, ti)
    out, j = [], n
    while j > 0:
        i, ti = back[j]
        out.append(templates[ti][0])
        j = i
    return out[::-1]


def dtw_continuous(times, Y):
    tm = {}
    for t in SYSTEMATIC:
        mids = times[t.name].mean(axis=1)
        tm[t.name] = [(o.type, Y[t.name][(mids >= o.start) & (mids < o.end)]) for o in measured(t)]
        tm[t.name] = [x for x in tm[t.name] if len(x[1]) >= 3]
    out = {}
    for take in TEST:
        st = STRUCT[take.name]
        tmpl = [x for other in SYSTEMATIC if other != take for x in tm[other.name]]
        mids = times[take.name].mean(axis=1)
        err = n = 0
        for si, (s0, s1, _) in enumerate(st["sections"]):
            declared = [o.type for o in st["occurrences"] if o.section == si]
            m = (mids >= s0) & (mids < s1)
            if st["spaced"][si] or len(declared) < 2 or m.sum() < 4:
                continue
            err += CD.lev(dtw_decode(Y[take.name][m], tmpl), declared)
            n += len(declared)
        out[take.name] = 1 - err / n
        print(f"   dtw continuous {take.name[-16:]:17s} {out[take.name]:.2f}", flush=True)
    return out


def main():
    model = RP.train(TRAIN, 0, cache_dir=CACHE, model_cache=MODELS)
    D = len(model.mu0)
    Ytrain = np.concatenate([model.embed(RP.item_strokes(t, CACHE)["T"]) for t in TRAIN])
    times, Y = {}, {}
    for t in TEST:
        d = RP.item_strokes(t, CACHE)
        times[t.name], Y[t.name] = d["times"], model.embed(d["T"])
        stored = CD.load(t, 0)[0]
        if len(stored) != len(d["times"]) or np.abs(stored - d["times"]).max() > 1e-6:
            print(f"   note: {t.name[-16:]} has {len(d['times'])} offline strokes and {len(stored)} in the stored replay")
    print(f"training strokes {len(Ytrain)}, dimension {D}", flush=True)

    rows = {}                                                         # tokenizer -> seed -> dict(rests, continuous)
    out_file = CD.OUT / "tokenizer_baselines.json"
    old = json.loads(out_file.read_text()) if "--reuse-continuous" in sys.argv and out_file.exists() else None

    def add(name, seed, lab_times, labels):
        r = {t.name: rests_scores(lab_times[t.name], labels[t.name], t) for t in SYSTEMATIC}
        c = old["rows"][name][str(seed)]["continuous"] if old else continuous_scores(lab_times, labels)
        rows.setdefault(name, {})[seed] = dict(rests=r, continuous=c)
        print(f"   {name:10s} seed {seed}: rests {np.mean([v['nn'] for v in r.values()]):.2f}  "
              f"continuous {np.mean(list(c.values())):.2f}  tokens {np.mean([v['k'] for v in r.values()]):.1f}", flush=True)

    for seed in SEEDS:                                                # the online DP-GMM, from the stored replays
        st_times = {t.name: CD.load(t, seed)[0] for t in TEST}
        st_lab = {t.name: CD.load(t, seed)[1] for t in TEST}
        add("dpgmm", seed, st_times, st_lab)
    for seed in SEEDS:
        m = RP.train(TRAIN, seed, cache_dir=CACHE, model_cache=MODELS)   # the prior of this seed (Sigma_w)
        nu0 = D + 6
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            bg = BayesianGaussianMixture(
                n_components=36, covariance_type="full", weight_concentration_prior_type="dirichlet_process",
                weight_concentration_prior=1.0, mean_prior=m.mu0, mean_precision_prior=0.05,
                degrees_of_freedom_prior=nu0, covariance_prior=(nu0 - D - 1) * m.sigma_w, max_iter=1000, n_init=3,
                random_state=seed).fit(Ytrain)
        add("batchdp", seed, times, {n: bg.predict(Y[n]) for n in Y})
    for K in KS:
        for seed in SEEDS:
            km = KMeans(n_clusters=K, n_init=10, random_state=seed).fit(Ytrain)
            add(f"kmeans{K}", seed, times, {n: km.predict(Y[n]) for n in Y})
    dtw_r = {t.name: dtw_rests(times[t.name], Y[t.name], t) for t in SYSTEMATIC}
    print(f"   dtw rests {np.mean(list(dtw_r.values())):.2f}", flush=True)
    dtw_c = old["dtw"]["continuous"] if old else dtw_continuous(times, Y)

    def agg(name, part, key=None):
        per_take = {}
        for seed, r in rows[name].items():
            for take, v in r[part].items():
                per_take.setdefault(take, []).append(v if key is None else v[key])
        v = [np.mean(x) for x in per_take.values()]
        return float(np.mean(v)), float(np.std(v, ddof=1))

    summary = {}
    print("\ntokenizer    tokens        rests: accuracy   within        between       continuous: accuracy")
    for name in rows:
        s = dict(k=agg(name, "rests", "k"), nn=agg(name, "rests", "nn"), within=agg(name, "rests", "within"),
                 between=agg(name, "rests", "between"), continuous=agg(name, "continuous"))
        summary[name] = s
        print(f"{name:10s}  " + "   ".join(f"{s[k][0]:.2f} ± {s[k][1]:.2f}" for k in ("k", "nn", "within", "between", "continuous")))
    summary["dtw"] = dict(nn=(float(np.mean(list(dtw_r.values()))), float(np.std(list(dtw_r.values()), ddof=1))),
                          continuous=(float(np.mean(list(dtw_c.values()))), float(np.std(list(dtw_c.values()), ddof=1))))
    print(f"dtw         --            {summary['dtw']['nn'][0]:.2f} ± {summary['dtw']['nn'][1]:.2f}   --   --   "
          f"{summary['dtw']['continuous'][0]:.2f} ± {summary['dtw']['continuous'][1]:.2f}")
    out_file.write_text(json.dumps(
        dict(summary=summary, rows=rows, dtw=dict(rests=dtw_r, continuous=dtw_c)), indent=1))


if __name__ == "__main__":
    main()
