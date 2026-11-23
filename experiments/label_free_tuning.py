"""Label-free parameter study behind the parameter choices of the method (development recordings, no ground truth).

No choreography label, occurrence boundary or declared sub-movement count is read here: every criterion below is
computed from the sensor data and the model alone, on the eight development recordings (F02, F03, P01, P02, F01b,
T01, T02, T03), each held out in turn where a fit is involved (leave-one-recording-out).

Decision rule, fixed before the numbers were looked at:
  vocabulary  (alpha, kappa0, prior_strength) a value replaces the default only if it raises the mean held-out
              predictive log-likelihood per stroke by more than 2 standard errors of the paired fold differences in
              both uses of the vocabulary (grown online on the held-out recording; trained on the other recordings),
              and does not lower the agreement of mined repetition pairs by more than 2 standard errors.
  segmenter   (hold_s, fc: the two parameters that trade commit delay against agreement with the non-causal
              zero-phase reference segmentation) a value replaces the default only if it shortens the median
              commit delay by more than 10 ms while the share of reference boundaries matched within 50 ms drops by
              less than 0.01 and the stroke count stays within 2 % of the default's.
  n_points    the smallest number of trajectory points that reconstructs the stroke trajectories with R^2 >= 0.95.
  bootstrap   (Teach on a fresh space) reported as a curve; the default stays unless the movement space fitted on
              the bootstrap strokes captures less than 90 % of the variance that the full-recording space captures.
Everything else (prominence, min_peak, PCA energy, music and accent-lane constants) is set by design.

Run:  python -B experiments/label_free_tuning.py [--only vocab vocab_stability segmenter points bootstrap]
Out:  results/development/tuning/results.json, summary.md
"""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
import time
import warnings

import numpy as np
from scipy.special import logsumexp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

from motion_tokens.data.recordings import load_recording  # noqa: E402
from motion_tokens.model.metric import mine_pairs  # noqa: E402
from motion_tokens.model.vocab import VocabParams, Vocabulary  # noqa: E402
from motion_tokens.paths import GT_SESSIONS, OUT_ROOT, UNLABELLED  # noqa: E402
from motion_tokens.pipeline import Embedder, L1Config, estimate_sigma_w, session_strokes  # noqa: E402
from motion_tokens.signal.descriptors import PCA95, StrokeFeatures  # noqa: E402
from motion_tokens.signal.frontend import Grid  # noqa: E402
from motion_tokens.signal.strokes import StrokeParams, reference_segment, segment  # noqa: E402

ALL = list(GT_SESSIONS) + list(UNLABELLED)


def se(x):
    x = np.asarray(x, float)
    return float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else float("nan")


# ------------------------------------------------------------------------------------------------ vocabulary
def log_predictive(v, y):
    """log p(y | strokes seen so far) of the DP mixture under its current hard assignments."""
    sc = v.scores(y)                                  # log n_k + log t_k(y) ..., log alpha + log t_0(y)
    n = sum(L.n for L in v.letters)
    return float(logsumexp(sc) - np.log(n + v.p.alpha))


def vocabulary_study(folds_trained):
    cfg = L1Config()
    D = {s: session_strokes(s, cfg) for s in ALL}
    folds = {}
    for s in ALL:
        T = np.concatenate([D[x]["T"] for x in ALL if x != s])
        emb = Embedder().fit(T, cfg)
        Ytr = emb.transform(T)
        groups = np.concatenate([[i] * len(D[x]["T"]) for i, x in enumerate(x for x in ALL if x != s)])
        Yte = emb.transform(D[s]["T"])
        folds[s] = dict(Ytr=Ytr, groups=groups, Yte=Yte, mu0=Ytr.mean(axis=0), sw=estimate_sigma_w(Ytr, cfg.sigma_w, 0),
                        pairs=mine_pairs(Yte))
        print(f"[vocab] fold {s}: train {len(Ytr)} test {len(Yte)} dims {Ytr.shape[1]} pairs {len(folds[s]['pairs'])}", flush=True)
    base = VocabParams()
    grid = {"default": base}
    for a in (0.1, 0.3, 3.0, 10.0):
        grid[f"alpha={a}"] = replace(base, alpha=a)
    for k in (0.01, 0.2, 1.0):
        grid[f"kappa0={k}"] = replace(base, kappa0=k)
    for ps in (1.0, 16.0, 64.0):
        grid[f"prior_strength={ps}"] = replace(base, prior_strength=ps)
    out = {}
    for name, vp in grid.items():
        rows = {}
        for s, f in folds.items():
            # grown online on the held-out recording (teach / fresh letters): prequential log-likelihood
            v = Vocabulary(f["Yte"].shape[1], replace(vp), mu0=f["mu0"], sigma_w=f["sw"])
            ll, lab = [], []
            for y in f["Yte"]:
                ll.append(log_predictive(v, y))
                lab.append(v.observe(y)["id"])
            lab = np.array(lab)
            pr = f["pairs"]
            rows[s] = dict(fresh_ll=float(np.mean(ll)), fresh_k=len(v.letters),
                           fresh_pair_agreement=float(np.mean(lab[pr[:, 0]] == lab[pr[:, 1]])) if len(pr) else None,
                           fresh_expired=sum(e["kind"] == "expire" for e in v.events))
            if s in folds_trained:
                # trained on the other recordings, then fixed (perform / frozen letters): held-out log-likelihood
                vt = Vocabulary(f["Ytr"].shape[1], replace(vp), mu0=f["mu0"], sigma_w=f["sw"])
                vt.fit_batch(f["Ytr"])
                vt.frozen = True
                llt = [log_predictive(vt, y) for y in f["Yte"]]
                labt = np.array([vt.letters[int(np.argmax(vt.scores(y)[:-1]))].id for y in f["Yte"]])
                rows[s].update(trained_ll=float(np.mean(llt)), trained_k=len(vt.letters),
                               trained_pair_agreement=float(np.mean(labt[pr[:, 0]] == labt[pr[:, 1]])) if len(pr) else None)
        out[name] = rows
        m = lambda k: np.mean([r[k] for r in rows.values() if r.get(k) is not None])
        print(f"[vocab] {name:22s} fresh LL {m('fresh_ll'):8.3f} K {m('fresh_k'):5.1f} pairs {m('fresh_pair_agreement'):.3f}"
              + (f" | trained LL {m('trained_ll'):8.3f} K {m('trained_k'):5.1f} pairs {m('trained_pair_agreement'):.3f}"
                 if any('trained_ll' in r for r in rows.values()) else ""), flush=True)
    # paired comparison with the default
    verdict = {}
    for name, rows in out.items():
        if name == "default":
            continue
        v = {}
        for key in ("fresh_ll", "trained_ll", "fresh_pair_agreement", "trained_pair_agreement"):
            ss = [s for s in rows if rows[s].get(key) is not None and out["default"][s].get(key) is not None]
            d = np.array([rows[s][key] - out["default"][s][key] for s in ss])
            v[key] = dict(mean_diff=float(d.mean()), se=se(d), n=len(d))
        better = all(v[k]["mean_diff"] > 2 * v[k]["se"] for k in ("fresh_ll", "trained_ll"))
        worse_pairs = any(v[k]["mean_diff"] < -2 * v[k]["se"] for k in ("fresh_pair_agreement", "trained_pair_agreement"))
        v["replaces_default"] = bool(better and not worse_pairs)
        verdict[name] = v
    return dict(per_fold=out, verdict=verdict)


def vocab_stability(candidates=("default", "kappa0=1.0"), n_boot=4):
    """Second part of the vocabulary rule: a candidate that passes the likelihood rule must also (a) keep the
    trained alphabet within max_letters and (b) not lower the reproducibility of the letters by more than 2 standard
    errors. Reproducibility = adjusted Rand index between the letters that vocabularies trained on bootstrap
    resamples of the training strokes (within takes) give to the held-out recording. Label-free."""
    from sklearn.metrics import adjusted_rand_score
    cfg = L1Config()
    D = {s: session_strokes(s, cfg) for s in ALL}
    base = VocabParams()
    params = {"default": base}
    for name in candidates:
        if name != "default":
            k, v = name.split("=")
            params[name] = replace(base, **{k: float(v)})
    rng = np.random.default_rng(20261117)
    out = {name: {} for name in params}
    for s in ALL:
        T = np.concatenate([D[x]["T"] for x in ALL if x != s])
        emb = Embedder().fit(T, cfg)
        Ytr, Yte = emb.transform(T), emb.transform(D[s]["T"])
        groups = np.concatenate([[i] * len(D[x]["T"]) for i, x in enumerate(x for x in ALL if x != s)])
        sw, mu0 = estimate_sigma_w(Ytr, cfg.sigma_w, 0), Ytr.mean(axis=0)
        boots = [np.concatenate([np.sort(rng.choice(np.flatnonzero(groups == g), int(np.sum(groups == g)), replace=True))
                                 for g in np.unique(groups)]) for _ in range(n_boot)]
        for name, vp in params.items():
            labs, ks = [], []
            for idx in boots:
                v = Vocabulary(Ytr.shape[1], replace(vp), mu0=mu0, sigma_w=sw)
                v.fit_batch(Ytr[idx])
                v.frozen = True
                labs.append(np.array([int(np.argmax(v.scores(y)[:-1])) for y in Yte]))
                ks.append(len(v.letters))
            ari = [adjusted_rand_score(labs[i], labs[j]) for i in range(n_boot) for j in range(i + 1, n_boot)]
            out[name][s] = dict(ari=float(np.mean(ari)), k=float(np.mean(ks)), k_max=int(max(ks)),
                                over_cap=int(sum(k > base.max_letters for k in ks)))
        print(f"[stability] fold {s}: " + "  ".join(f"{n}: ARI {out[n][s]['ari']:.3f} K {out[n][s]['k']:.1f}" for n in params), flush=True)
    verdict = {}
    for name in params:
        if name == "default":
            continue
        d = np.array([out[name][s]["ari"] - out["default"][s]["ari"] for s in ALL])
        over = sum(out[name][s]["over_cap"] for s in ALL)
        verdict[name] = dict(ari_diff=float(d.mean()), se=se(d), fits_over_cap=int(over), fits=len(ALL) * n_boot,
                             keeps_likelihood_verdict=bool(d.mean() >= -2 * se(d) and over == 0))
    print("[stability] verdict", verdict, flush=True)
    return dict(per_fold=out, verdict=verdict, max_letters=base.max_letters)


# ------------------------------------------------------------------------------------------------ segmenter
def segmenter_study():
    grids = {s: Grid(fs=100.0).run(load_recording(s)) for s in ALL}
    base = StrokeParams()
    variants = {"default": base}
    for h in (0.06, 0.10, 0.15):                       # with the default 0.03: the grid {0.03, 0.06, 0.10, 0.15}
        variants[f"hold_s={h}"] = replace(base, hold_s=h)
    for fc in (3.0, 5.0, 6.0):
        variants[f"fc={fc}"] = replace(base, fc=fc)
    out = {}
    for name, p in variants.items():
        rows = {}
        for s, g in grids.items():
            st = segment(g, p)
            pk, vl, _ = reference_segment(g, p)
            tv = g["t"][vl]
            ends = np.array([x.end for x in st])
            com = np.array([x.commit_t for x in st])
            starts = np.array([x.start for x in st])
            bounds = np.unique(np.r_[starts, ends])
            lag, hit = [], 0
            for v in tv:
                j = int(np.argmin(np.abs(ends - v)))
                if abs(ends[j] - v) < 0.15:
                    lag.append(com[j] - v)
                hit += bool(np.min(np.abs(bounds - v)) <= 0.05)
            rows[s] = dict(strokes=len(st), ref_peaks=int(len(pk)), count_ratio=len(st) / max(len(pk), 1),
                           ref_matched_50ms=hit / max(len(tv), 1), lag_p50=float(np.median(lag)),
                           lag_p95=float(np.percentile(lag, 95)),
                           reasons={r: sum(x.reason == r for x in st) for r in ("valley", "stop", "timeout", "flush")})
        out[name] = rows
        m = lambda k: np.mean([r[k] for r in rows.values()])
        print(f"[segmenter] {name:14s} strokes {sum(r['strokes'] for r in rows.values()):5d} count/ref {m('count_ratio'):.3f} "
              f"ref matched {m('ref_matched_50ms'):.3f} commit lag p50 {1000 * m('lag_p50'):.0f} ms p95 {1000 * m('lag_p95'):.0f} ms",
              flush=True)
    verdict = {}
    d = out["default"]
    for name, rows in out.items():
        if name == "default":
            continue
        dl = np.mean([rows[s]["lag_p50"] - d[s]["lag_p50"] for s in ALL]) * 1000
        dm = np.mean([rows[s]["ref_matched_50ms"] - d[s]["ref_matched_50ms"] for s in ALL])
        dc = np.mean([rows[s]["strokes"] / d[s]["strokes"] for s in ALL]) - 1
        ok = dl < -10 and dm > -0.01 and abs(dc) < 0.02
        # fc also moves the reference itself, so its 'matched' is against its own zero-phase reference
        verdict[name] = dict(lag_p50_diff_ms=float(dl), matched_diff=float(dm), stroke_count_change=float(dc),
                             replaces_default=bool(ok))
    return dict(per_session=out, verdict=verdict)


# ------------------------------------------------------------------------------------------------ trajectory points
def points_study():
    """R^2 of the stroke trajectory rebuilt (linear interpolation) from n equally spaced points, per channel family,
    on the robustly scaled channels (the units the descriptor uses)."""
    from motion_tokens.signal.descriptors import FAM_TRAJ, FLOOR
    grids = {s: Grid(fs=100.0).run(load_recording(s)) for s in ALL}
    p = StrokeParams()
    segs = {s: segment(g, p) for s, g in grids.items()}
    allX = np.concatenate([g["X"][np.isfinite(g["X"]).all(axis=1)] for g in grids.values()])
    med = np.median(allX, axis=0)
    scale = np.maximum(1.4826 * np.median(np.abs(allX - med), axis=0), [FLOOR[f] for f in FAM_TRAJ])
    out = {}
    for n in (4, 6, 8, 12, 16):
        num = np.zeros(32)
        den = np.zeros(32)
        for s, g in grids.items():
            for st in segs[s]:
                seg = (g["X"][st.i0:st.i1 + 1] - med) / scale
                if len(seg) < 3 or not np.isfinite(seg).all():
                    continue
                tt = g["t"][st.i0:st.i1 + 1]
                q = np.linspace(tt[0], tt[-1], n)
                rec = np.stack([np.interp(tt, q, np.interp(q, tt, seg[:, j])) for j in range(32)], axis=1)
                num += ((seg - rec) ** 2).sum(axis=0)
                den += ((seg - seg.mean(axis=0)) ** 2).sum(axis=0)
        r2 = 1 - num / np.maximum(den, 1e-12)
        fam = {f: float(np.mean([r2[j] for j in range(32) if FAM_TRAJ[j] == f])) for f in ("acc", "gyro", "flex", "fsr")}
        out[str(n)] = dict(r2_all=float(1 - num.sum() / den.sum()), **{f"r2_{k}": v for k, v in fam.items()})
        print(f"[points] n={n:2d}: R2 all {out[str(n)]['r2_all']:.3f} " + " ".join(f"{k} {v:.3f}" for k, v in fam.items()), flush=True)
    ok = [int(n) for n, v in out.items() if v["r2_all"] >= 0.95]
    return dict(r2=out, smallest_n_with_r2_095=min(ok) if ok else None)


# ------------------------------------------------------------------------------------------------ bootstrap size
def bootstrap_study():
    """Teach on a fresh space fits the movement space on the first N strokes of the take. Captured variance =
    share of the variance of the take's later strokes that lies in that space, relative to the share captured by a
    space fitted on the whole take (same energy rule). Also the PCA dimension and the silent time N strokes cost.
    'spread': the same with N strokes drawn evenly over the take instead of its first N (seeded jitter), scored on
    the remaining strokes: it separates how many strokes the fit needs from how much of the movement repertoire
    the bootstrap has to contain (the development takes open with one movement type repeated)."""
    cfg = L1Config()
    rng = np.random.default_rng(20261116)
    out = {}
    for N in (18, 32, 48, 64, 96, 128):
        rows = {}
        for s in ALL:
            d = session_strokes(s, cfg)
            T = d["T"]
            if len(T) < N + 40:
                continue
            feat = StrokeFeatures(cfg.n_points).fit(T[:N])
            Zb = feat.transform(T[:N])
            pca = PCA95().fit(Zb, cfg.energy)
            Zl = feat.transform(T[N:])
            c = Zl - pca.mean
            cap = float(np.sum((c @ pca.comps.T) ** 2) / np.sum(c ** 2))
            featf = StrokeFeatures(cfg.n_points).fit(T)
            Zf = featf.transform(T)
            pf = PCA95().fit(Zf, cfg.energy)
            cf = featf.transform(T[N:]) - pf.mean
            capf = float(np.sum((cf @ pf.comps.T) ** 2) / np.sum(cf ** 2))
            idx = np.unique(np.clip(np.round(np.linspace(0, len(T) - 1, N) + rng.integers(-2, 3, N)), 0, len(T) - 1).astype(int))
            rest = np.setdiff1d(np.arange(len(T)), idx)
            fs_ = StrokeFeatures(cfg.n_points).fit(T[idx])
            ps_ = PCA95().fit(fs_.transform(T[idx]), cfg.energy)
            cs = fs_.transform(T[rest]) - ps_.mean
            caps = float(np.sum((cs @ ps_.comps.T) ** 2) / np.sum(cs ** 2))
            rows[s] = dict(captured=cap, captured_full=capf, relative=cap / capf, dims=pca.dims, dims_full=pf.dims,
                           silent_s=float(d["times"][N - 1, 1] - d["times"][0, 0]), spread_captured=caps,
                           spread_relative=caps / capf, spread_dims=ps_.dims)
        out[str(N)] = rows
        m = lambda k: np.mean([r[k] for r in rows.values()])
        print(f"[bootstrap] N={N:3d}: first-N captured {m('captured'):.3f} (relative to full-take space {m('relative'):.3f}, "
              f"dims {m('dims'):.0f}, silent {m('silent_s'):.0f} s) | spread-N captured {m('spread_captured'):.3f} "
              f"(relative {m('spread_relative'):.3f}, dims {m('spread_dims'):.0f}) ({len(rows)} recordings)", flush=True)
    return out


def summary_md(res):
    L = ["# Label-free parameter study (development recordings)", "",
         "No ground-truth label enters any number below. Decision rules are in `experiments/label_free_tuning.py`.", ""]
    if "vocab" in res:
        L += ["## Vocabulary hyperparameters (held-out predictive log-likelihood per stroke, nats)", "",
              "| setting | fresh LL | fresh K | fresh pair agr. | trained LL | trained K | trained pair agr. | replaces default |",
              "|---|---|---|---|---|---|---|---|"]
        pf = res["vocab"]["per_fold"]
        for name, rows in pf.items():
            m = lambda k: (np.mean([r[k] for r in rows.values() if r.get(k) is not None])
                           if any(r.get(k) is not None for r in rows.values()) else float("nan"))
            v = res["vocab"]["verdict"].get(name, {})
            L.append(f"| {name} | {m('fresh_ll'):.3f} | {m('fresh_k'):.1f} | {m('fresh_pair_agreement'):.3f} | "
                     f"{m('trained_ll'):.3f} | {m('trained_k'):.1f} | {m('trained_pair_agreement'):.3f} | "
                     f"{'-' if name == 'default' else ('yes' if v.get('replaces_default') else 'no')} |")
        L.append("")
    if "vocab_stability" in res:
        vs = res["vocab_stability"]
        L += ["## Vocabulary: reproducibility of candidates that passed the likelihood rule (bootstrap ARI on held-out strokes)", "",
              "| setting | bootstrap ARI | trained K | fits above the letter cap | keeps the likelihood verdict |", "|---|---|---|---|---|"]
        for name, rows in vs["per_fold"].items():
            v = vs["verdict"].get(name, {})
            L.append(f"| {name} | {np.mean([r['ari'] for r in rows.values()]):.3f} | {np.mean([r['k'] for r in rows.values()]):.1f} | "
                     f"{sum(r['over_cap'] for r in rows.values())} | {'-' if name == 'default' else ('yes' if v.get('keeps_likelihood_verdict') else 'no')} |")
        L.append("")
    if "segmenter" in res:
        L += ["## Segmenter (against the zero-phase reference segmentation)", "",
              "| setting | strokes | strokes / reference peaks | reference boundaries matched (50 ms) | commit lag p50 (ms) | p95 (ms) | replaces default |",
              "|---|---|---|---|---|---|---|"]
        for name, rows in res["segmenter"]["per_session"].items():
            m = lambda k: np.mean([r[k] for r in rows.values()])
            v = res["segmenter"]["verdict"].get(name, {})
            L.append(f"| {name} | {sum(r['strokes'] for r in rows.values())} | {m('count_ratio'):.3f} | {m('ref_matched_50ms'):.3f} | "
                     f"{1000 * m('lag_p50'):.0f} | {1000 * m('lag_p95'):.0f} | "
                     f"{'-' if name == 'default' else ('yes' if v.get('replaces_default') else 'no')} |")
        L.append("")
    if "points" in res:
        L += ["## Trajectory points per stroke (reconstruction R^2)", "", "| n | all | acc | gyro | flex | fsr |", "|---|---|---|---|---|---|"]
        for n, v in res["points"]["r2"].items():
            L.append(f"| {n} | {v['r2_all']:.3f} | {v['r2_acc']:.3f} | {v['r2_gyro']:.3f} | {v['r2_flex']:.3f} | {v['r2_fsr']:.3f} |")
        L += ["", f"Smallest n with R^2 >= 0.95: {res['points']['smallest_n_with_r2_095']}", ""]
    if "bootstrap" in res:
        L += ["## Bootstrap strokes for Teach on a fresh space", "",
              "| N | first N: variance of later strokes captured | relative to full-take space | PCA axes | silent time (s) | N spread over the take: captured | relative |",
              "|---|---|---|---|---|---|---|"]
        for N, rows in res["bootstrap"].items():
            m = lambda k: np.mean([r[k] for r in rows.values()])
            L.append(f"| {N} | {m('captured'):.3f} | {m('relative'):.3f} | {m('dims'):.0f} | {m('silent_s'):.0f} | "
                     f"{m('spread_captured'):.3f} | {m('spread_relative'):.3f} |")
        L.append("")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--trained-folds", nargs="*", default=ALL, help="folds for the trained-vocabulary likelihood")
    a = ap.parse_args()
    out = OUT_ROOT / "tuning"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "results.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    steps = dict(segmenter=segmenter_study, points=points_study, bootstrap=bootstrap_study,
                 vocab=lambda: vocabulary_study(set(a.trained_folds)), vocab_stability=vocab_stability)
    for name, fn in steps.items():
        if a.only and name not in a.only:
            continue
        t0 = time.time()
        res[name] = fn()
        res.setdefault("_timing_s", {})[name] = time.time() - t0
        path.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
        (out / "summary.md").write_text(summary_md(res), encoding="utf-8")
        print(f"== {name} saved ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
