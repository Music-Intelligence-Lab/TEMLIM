"""Paper results: every number and figure of the results section, from the recordings to tables and plots.

Data   paper (default): the kept takes of the library that carry a ground truth (structure.json, written by
       `python -m motion_tokens annotate`). Scripted record-mode takes are the training material (--train: names or
       labels); every annotated take is a test item.
       --dev: the eight development recordings (four with ground truth), leave-one-recording-out.
Rule   nothing is fitted on a test item: the letter model that scores item X is trained (label-free) on the training
       items other than X. Ground truth is read only by the scoring functions.
Runs   each test item is replayed through the real-time engine (motion_tokens.eval.replay) in the four letter modes, for
       --seeds random states of the only stochastic step (the GMM behind the prior covariance). Replays are
       deterministic. Takes recorded live additionally report what happened live (their own logs).
Out    <out>/results.json        all numbers           <out>/tables/*.csv|tex   paper tables
       <out>/figures/*.pdf|png   paper figures         <out>/figures/data/*.csv the numbers behind each figure
       <out>/REPORT.md           digest with evidence labels    <out>/runs/*.npz  per-run arrays (for the figures)

Run from the repository root:
  python -B experiments/paper_results.py            (paper dataset)
  python -B experiments/paper_results.py --dev      (development recordings)
"""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import time
import warnings

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

from motion_tokens import freeze  # noqa: E402
from motion_tokens.data.structure import load_structure, stroke_aligned_occurrences  # noqa: E402
from motion_tokens.eval import replay as RP  # noqa: E402
from motion_tokens.eval.metrics import (boot_ci, cross_nn, evaluate, occurrence_strings, position_correct, reliability)  # noqa: E402
from motion_tokens.eval.music_metrics import music_metrics  # noqa: E402
from motion_tokens.eval.timing import commit_lag  # noqa: E402
from motion_tokens.library import Library  # noqa: E402
from motion_tokens.live.latency import pct, take_latency  # noqa: E402
from motion_tokens.model.letters import LetterModel  # noqa: E402
from motion_tokens.paths import GT_SESSIONS, OUT_ROOT, PAPER_ROOT, UNLABELLED  # noqa: E402

MODES = RP.LETTER_MODES
L1_KEYS = ("nn_mixed", "nn_mixed_p", "nn_chance", "nn_all", "online_nn", "ler", "ned_within", "ned_between", "ned_ratio",
           "count_ratio", "count_abs_err", "k", "max_share", "position_nmi", "position_ami", "position_ari",
           "position_homogeneity", "position_completeness", "position_v", "position_purity", "position_coverage",
           "position_strokes", "mean_conf", "n_occ", "n_mixed", "mean_len")


def clean(x):
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, np.ndarray):
        return clean(x.tolist())
    if isinstance(x, Path):
        return str(x)
    return x


# ---------------------------------------------------------------------------------------------------- dataset
def dataset(a):
    """-> dict(items {name: ref}, test [names], train_for(name) -> [refs], meta {name: dict}, kind)."""
    if a.dev:
        items = {s: s for s in list(GT_SESSIONS) + list(UNLABELLED)}
        meta = {s: dict(kind="development recording", mode="replay", live=False) for s in items}
        return dict(items=items, test=list(GT_SESSIONS), meta=meta, kind="development recordings (leave-one-recording-out)",
                    train_for=lambda n: [r for k, r in items.items() if k != n])
    lib = Library(a.library) if a.library else Library()
    items, meta, train = {}, {}, []
    for t in lib.takes():
        f = t["folder"]
        if a.takes and not any(p in t["name"] for p in a.takes):
            continue
        if not (f / "raw.npz").exists() or not (f / "strokes.npz").exists():
            continue
        m, summ = t["meta"], t["summary"]
        mode = m.get("mode")
        name = t["name"]
        items[name] = f
        meta[name] = dict(kind="take", mode=mode, fresh_encoder=bool(m.get("fresh_encoder")), label=m.get("label", ""),
                          live=str(m.get("source", "")) == "gloves", source=m.get("source"), model=m.get("model"),
                          annotated=(f / "structure.json").exists(), rating=m.get("rating"),
                          freeze=(summ.get("freeze") or {}), duration_s=summ.get("duration_s"), strokes=summ.get("strokes"))
        is_train = ((name in a.train or m.get("label") in a.train) if a.train else
                    (mode == "record" and m.get("use_for_training", True) and (f / "script.json").exists()))
        if is_train:
            train.append(name)
    test = [n for n in items if meta[n]["annotated"] and n not in train]    # training takes are not scored
    if not train:
        raise SystemExit("No training takes: record-mode takes kept in the library are the training material "
                         "(or name them with --train).")
    if not test:
        raise SystemExit("No annotated takes: run  python -m motion_tokens annotate <take>  on the scripted takes first.")
    for n in items:
        meta[n]["train"] = n in train
    return dict(items=items, test=sorted(test), meta=meta, kind="library takes (model trained on record-mode takes)",
                train_for=lambda n: [items[k] for k in train if k != n], library=str(lib.root))


def paper_mode(meta):
    """The mode a live take was recorded in, in this script's names."""
    if meta.get("mode") == "teach":
        return "teach_fresh" if meta.get("fresh_encoder") else "teach"
    return meta.get("mode")


# ---------------------------------------------------------------------------------------------------- scoring
def occurrence_sets(struct, times, t_first, all_times=None, lab=None):
    """Ground-truth occurrence sets for one run. 'primary' is what the headline numbers use: measured (rest-gate)
    boundaries when the take has spaced sections, otherwise the stroke-aligned estimate.

    times: strokes that carry a letter. all_times / lab (optional): every detected stroke and its labelled flag. The
    silent fit of the fresh movement space leaves the first strokes of a take without letters; an occurrence is scored
    only if it lies entirely after that fit, i.e. none of the strokes detected inside it is unlabelled (a count
    criterion, no letter involved), and the stroke-aligned estimate splits each section over ALL detected strokes so a
    section cut by the fit keeps correct inner boundaries."""
    unl = None
    if all_times is not None and lab is not None and not np.all(lab):
        unl = np.asarray(all_times)[~np.asarray(lab, bool)].mean(axis=1)
    split_times = times if all_times is None else all_times

    def after(occ):
        keep = [o for o in occ if o.start >= t_first - 0.5]
        if unl is not None:
            keep = [o for o in keep if not np.any((unl >= o.start) & (unl < o.end))]
        return keep

    occ_all = struct["occurrences"]
    measured = [o for o in occ_all if o.measured]
    aligned = stroke_aligned_occurrences(struct, split_times)
    sets = {}
    if measured:
        sets["measured"] = after(measured)
        sets["all_sections"] = after(aligned)          # measured + stroke-aligned estimates in continuous sections
        cont = [o for o in aligned if not o.measured]
        if cont:
            sets["continuous_estimated"] = after(cont)
        primary = "measured"
    else:
        sets["stroke_aligned"] = after(aligned)        # development recordings: both boundary estimates
        sets["time_proportional"] = after(occ_all)
        primary = "stroke_aligned"
    return sets, primary


def score_run(run, struct, shuffles, music=True):
    lab = run["raw"] >= 0
    if lab.sum() < 10:
        return None
    times, corr, conf = run["times"][lab], run["corrected"][lab], run["conf"][lab]
    sets, primary = occurrence_sets(struct, times, times[0, 0], run["times"], lab)
    out = dict(primary=primary, l1={}, n_labelled=int(lab.sum()))
    for name, occ in sets.items():
        if len(occ) < 4:
            continue
        try:
            ev = evaluate(times, corr, occ, conf=conf, shuffles=shuffles)
        except ValueError:
            continue
        out["l1"][name] = {k: ev.get(k) for k in L1_KEYS}
        if name == primary:
            out["strings"], out["types"] = ev["strings"], ev["types"]
            out["phases"] = [o.phase for o in occ]
            idx, correct = position_correct(times, corr, occ)
            rel = reliability(conf[idx], correct) if len(idx) else dict(ece=float("nan"), bins=[])
            out["confidence"] = dict(ece_position_proxy=rel["ece"], bins=rel["bins"],
                                     conf_correct=float(np.mean(conf[idx][correct])) if len(idx) and correct.any() else None,
                                     conf_incorrect=float(np.mean(conf[idx][~correct])) if len(idx) and (~correct).any() else None)
            raw_ev = evaluate(times, run["raw"][lab], occ, shuffles=50)
            out["l1_uncorrected"] = {k: raw_ev.get(k) for k in ("nn_mixed", "ler", "position_ami", "k")}
            out["counts_per_occurrence"] = [[float(o.submovements), int(np.sum((times.mean(axis=1) >= o.start)
                                                                               & (times.mean(axis=1) < o.end)))] for o in occ]
    if primary not in out["l1"]:
        return None
    out["vocab"] = dict(k_final=run["k_final"], k_trained=run["k_trained"], births=int(len(run["births"])),
                        expired=int(len(run["expiries"])), corrected_strokes=int(np.sum(run["raw"] != run["corrected"])),
                        tentative_share=float(np.mean(run["tentative"][lab] == 1)), dims=run["model_dims"],
                        bootstrap_strokes=int(run["bootstrap"].sum()), fit_ms=run["fit_ms"])
    if music:
        out["music"] = music_metrics(run, sets[primary], struct, shuffles=min(shuffles, 500))
    return out


def save_run(folder, run, tag):
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / f"{tag}.npz", times=run["times"], commit=run["commit"], raw=run["raw"],
                        corrected=run["corrected"], conf=run["conf"], reason=run["reason"], bootstrap=run["bootstrap"],
                        k_curve=RP.k_curve(run), births=run["births"], expiries=run["expiries"], hits=run["hits"],
                        tentative=run["tentative"], compute_ms=run["compute_ms"],
                        training_end=np.array(np.nan if run["training_end"] is None else run["training_end"]))
    (folder / f"{tag}.chords.json").write_text(json.dumps(run["chords"], default=float), encoding="utf-8")
    cc = np.array([[a[0], a[3], a[4]] for a in run["actions"] if a[1] == "cc"], float).reshape(-1, 3)
    on = np.array([[a[0], a[2], a[3], a[4]] for a in run["actions"] if a[1] == "on"], float).reshape(-1, 4)
    np.savez_compressed(folder / f"{tag}.midi.npz", cc=cc, on=on)


def _nn_weights(feature, scope, exclude_adjacent=True):
    """1-NN weights on a one-dimensional feature: W[i, j] = 1/(number of tied nearest candidates) for each nearest
    candidate j of occurrence i (adjacent occurrences excluded, as in metrics.nn_accuracy). Ties share their weight, so
    the score is the expected accuracy of a tie broken at random and does not depend on the occurrence order."""
    n = len(feature)
    D = np.abs(feature[:, None] - feature[None, :]).astype(float)
    np.fill_diagonal(D, np.inf)
    if exclude_adjacent:
        for i in range(n):
            for j in (i - 1, i + 1):
                if 0 <= j < n:
                    D[i, j] = np.inf
    W = np.zeros((n, n))
    for i in scope:
        m = D[i].min()
        if np.isfinite(m):
            near = np.flatnonzero(np.isclose(D[i], m, atol=1e-9))
            W[i, near] = 1.0 / len(near)
    return W


def count_duration_baselines(times, occurrences, shuffles=1000, seed=0):
    """Sequence retrieval from two label-free features of an occurrence: the number of strokes in it and its movement
    duration (first stroke start to last stroke end). Same scope (mixed-phase occurrences), same neighbour exclusion and
    same permutation chance as the letter 1-NN, so the rows are directly comparable."""
    mids = np.asarray(times).mean(axis=1)
    cnt, dur = [], []
    for o in occurrences:
        sel = np.flatnonzero((mids >= o.start) & (mids < o.end))
        cnt.append(len(sel))
        dur.append(float(times[sel[-1], 1] - times[sel[0], 0]) if len(sel) else 0.0)
    types = np.array([o.type for o in occurrences])
    scope = np.array([o.phase == "mixed" for o in occurrences])
    if not scope.any():
        scope = np.ones(len(types), bool)
    idx = np.flatnonzero(scope)
    rng = np.random.default_rng(seed)
    perms = [rng.permutation(types) for _ in range(shuffles)]
    out = {}
    for name, f in (("count", np.array(cnt, float)), ("duration", np.array(dur))):
        W = _nn_weights(f, idx)

        def acc(tt):
            same = (tt[:, None] == tt[None, :]).astype(float)
            return float((W[idx] * same[idx]).sum() / max(len(idx), 1))
        out[f"nn_{name}"] = acc(types)
        out[f"nn_{name}_null"] = float(np.mean([acc(p) for p in perms]))
    out["n_scored"] = int(len(idx))
    return out


def baseline_pass(ds, a, out):
    """Count-only and duration-only 1-NN of every item and mode, from the saved runs (strokes, labelled flags) and the
    ground-truth occurrence set the headline uses. No replay."""
    res = {}
    for n in ds["test"]:
        struct = load_structure(ds["items"][n]) if RP.is_take(ds["items"][n]) else load_structure(n)
        res[n] = {}
        for mode in MODES:
            f = out / "runs" / f"{n}__{mode}__s0.npz"
            if not f.exists():
                continue
            with np.load(f) as z:
                tm, raw = z["times"], z["raw"]
            lab = raw >= 0
            if lab.sum() < 10:
                continue
            sets, primary = occurrence_sets(struct, tm[lab], tm[lab][0, 0], tm, lab)
            occ = sets[primary]
            if len(occ) < 4:
                continue
            res[n][mode] = dict(primary=primary, **count_duration_baselines(tm[lab], occ, shuffles=min(a.shuffles, 500)))
        print(f"[baselines] {n[9:40]}  " + "  ".join(f"{m} count {v['nn_count']:.2f} dur {v['nn_duration']:.2f}"
                                                   for m, v in res[n].items()), flush=True)
    return res


# ---------------------------------------------------------------------------------------------------- main passes
def main_pass(ds, a, out, prior=None):
    """Engine replays: every test item x mode x seed. With --rescore-unlabelled only the runs that contain unlabelled
    strokes are replayed; the others keep their stored scores."""
    runs, per = out / "runs", {}
    cache, mcache = out / "cache", out / "models"
    for n in ds["test"]:
        t0 = time.time()
        struct = load_structure(ds["items"][n]) if RP.is_take(ds["items"][n]) else load_structure(n)
        per[n] = {m: {} for m in MODES}
        for seed in range(a.seeds):
            todo = []
            for mode in MODES:
                if mode == "teach_fresh" and seed > 0:
                    continue                                  # the in-take fit uses a fixed random state
                f = runs / f"{n}__{mode}__s{seed}.npz"
                if a.rescore_unlabelled and prior and seed in prior.get(n, {}).get(mode, {}) and f.exists():
                    with np.load(f) as z:
                        if np.all(z["raw"] >= 0):
                            per[n][mode][seed] = prior[n][mode][seed]
                            continue
                todo.append(mode)
            if not todo:
                continue
            model = RP.train(ds["train_for"](n), seed, cache_dir=cache, model_cache=mcache)
            for mode in todo:
                run = RP.run_item(ds["items"][n], model, mode)
                sc = score_run(run, struct, a.shuffles)
                if sc is None:
                    continue
                sc["model"] = dict(k=model.meta.get("k"), dims=model.meta.get("dims"), train_strokes=model.meta.get("train_strokes"),
                                   temperature=model.meta.get("temperature"), pair_agreement=model.meta.get("pair_agreement"),
                                   train_items=model.meta.get("train_items"))
                sc["engine"] = dict(strokes=int(len(run["times"])), duration_s=run["duration"], invalid_rows=run["invalid_rows"],
                                    stroke_ms=pct(run["compute_ms"]), row_ms=pct(run["row_ms"]), hits=int(len(run["hits"])),
                                    reasons={r: int(np.sum(run["reason"] == r)) for r in np.unique(run["reason"])},
                                    calib_speed_max=run["calib_speed_max"])
                per[n][mode][seed] = sc
                save_run(runs, run, f"{n}__{mode}__s{seed}")
        print(f"[main] {n}: {time.time() - t0:.0f}s  " + "  ".join(
            f"{m} 1-NN {np.mean([s['l1'][s['primary']]['nn_mixed'] for s in per[n][m].values()]):.2f}"
            for m in MODES if per[n][m]), flush=True)
    return per


def stability(ds, a, out):
    """Agreement of the letters of the same strokes across seeds (adjusted Rand index), per item and mode."""
    from sklearn.metrics import adjusted_rand_score
    res = {}
    for n in ds["test"]:
        res[n] = {}
        for mode in ("perform", "adapt", "teach"):
            labs = []
            for seed in range(a.seeds):
                f = out / "runs" / f"{n}__{mode}__s{seed}.npz"
                if f.exists():
                    with np.load(f) as z:
                        labs.append(z["corrected"][z["raw"] >= 0])
            ari = [adjusted_rand_score(labs[i], labs[j]) for i in range(len(labs)) for j in range(i + 1, len(labs))
                   if len(labs[i]) == len(labs[j])]
            res[n][mode] = dict(ari_mean=float(np.mean(ari)) if ari else None, ari_sd=float(np.std(ari)) if ari else None,
                                pairs=len(ari))
    return res


def cross_take(ds, per, a, out):
    """Perform mode: each occurrence against the occurrences of the other test items scored with the same model."""
    res = {}
    for seed in range(a.seeds):
        groups = {}
        for n in ds["test"]:
            sc = per[n]["perform"].get(seed)
            if sc and "strings" in sc:
                groups.setdefault(json.dumps(sc["model"]["train_items"]), []).append(n)
        for names in groups.values():
            if len(names) < 2:
                continue
            for n in names:
                q = per[n]["perform"][seed]
                ref_s = [s for m in names if m != n for s in per[m]["perform"][seed]["strings"]]
                ref_t = [t for m in names if m != n for t in per[m]["perform"][seed]["types"]]
                acc, p, chance = cross_nn(q["strings"], q["types"], ref_s, ref_t, shuffles=a.shuffles)
                res.setdefault(n, {})[seed] = dict(acc=acc, p=p, chance=chance, references=len(ref_s))
    return res


def latency(ds, a, out):
    """Algorithmic timing of every test item (no hardware), live stages of the takes recorded in real time, and
    the physical tap tests found in <out>/latency or PAPER_ROOT/latency."""
    res = dict(offline={}, live={}, tap=[], link={})
    pool = dict(lag=[], dur=[], lag_valley=[], lag_stop=[], transport=[])
    for n in ds["test"]:
        c = commit_lag(ds["items"][n])
        res["offline"][n] = dict(commit_lag_ms=pct(c["lag_s"] * 1000), strokes=c["strokes"], reference_valleys=c["reference_valleys"],
                                 by_reason={r: pct(c["lag_s"][c["reason"] == r] * 1000) for r in np.unique(c["reason"])},
                                 stroke_duration_s=dict(p10=float(np.percentile(c["durations"], 10)), p50=float(np.percentile(c["durations"], 50)),
                                                        p90=float(np.percentile(c["durations"], 90))),
                                 transport_ms={h: pct(v * 1000) for h, v in c["transport_s"].items()})
        pool["lag"].append(c["lag_s"] * 1000)
        pool["dur"].append(c["durations"])
        pool["lag_valley"].append(c["lag_s"][c["reason"] == "valley"] * 1000)
        pool["lag_stop"].append(c["lag_s"][c["reason"] == "stop"] * 1000)
        pool["transport"].append(np.concatenate(list(c["transport_s"].values())) * 1000)
    samples = {k: np.concatenate(v) if v else np.zeros(0) for k, v in pool.items()}
    # live stages: takes recorded in real time (gloves, or a real-time replay used as a rehearsal)
    live_refs = [(n, ds["items"][n]) for n in ds["items"] if RP.is_take(ds["items"][n])] + [(Path(p).name, Path(p)) for p in a.live_takes]
    lsam = {}
    for n, f in live_refs:
        sf = Path(f) / "summary.json"
        if not sf.exists():
            continue
        summ = json.loads(sf.read_text(encoding="utf-8"))
        if not summ.get("realtime"):
            continue
        st = take_latency(f)
        res["live"][n] = dict(mode=summ.get("mode"), source=summ.get("source"), speed=summ.get("speed"),
                              stages={k: pct(v) for k, v in st.items() if k != "stroke_lateness"},
                              compute_ms=summ.get("compute_ms"), midi=summ.get("midi", {}).get("counts"),
                              encoder_fit_ms=summ.get("encoder_fit_ms"))
        if summ.get("link"):
            res["link"][n] = [{k: l.get(k) for k in ("name", "samples", "gaps", "gap_samples", "resent", "reconnects", "watchdog",
                                                      "invalid", "duplicates", "imu_stale", "latency_ms_p50", "latency_ms_p95")}
                              | dict(firmware=l.get("status")) for l in summ["link"]]
        if float(summ.get("speed") or 1.0) == 1.0 or summ.get("source") == "gloves":
            for k, v in st.items():
                lsam.setdefault(k, []).append(np.asarray(v, float))
    live = {k: np.concatenate(v) for k, v in lsam.items() if len(v)}
    for folder in (out / "latency", PAPER_ROOT / "latency"):
        for f in sorted(folder.glob("*.json")) if folder.exists() else []:
            d = json.loads(f.read_text(encoding="utf-8"))
            d["file"] = f.name
            if d not in res["tap"]:
                res["tap"].append(d)
    for folder in (out / "ble_tests", PAPER_ROOT / "ble_tests"):
        for f in sorted(folder.glob("*.json")) if folder.exists() else []:
            res.setdefault("ble_tests", []).append(dict(file=f.name, hands=json.loads(f.read_text(encoding="utf-8"))))
    res["pooled"] = dict(commit_lag_ms=pct(samples["lag"]), commit_lag_valley_ms=pct(samples["lag_valley"]),
                         commit_lag_stop_ms=pct(samples["lag_stop"]), transport_recorded_ms=pct(samples["transport"]),
                         stroke_duration_s=dict(p10=float(np.percentile(samples["dur"], 10)), p50=float(np.percentile(samples["dur"], 50)),
                                                p90=float(np.percentile(samples["dur"], 90))) if len(samples["dur"]) else None,
                         live={k: pct(v) for k, v in live.items() if k != "stroke_lateness"})
    np.savez_compressed(out / "latency_samples.npz", **{f"offline_{k}": v for k, v in samples.items()},
                        **{f"live_{k}": v for k, v in live.items()})
    return res


def live_results(ds, a, out):
    """What happened live: the letters and chords logged by each annotated take in its own mode, scored like the
    replays, and the check that an offline replay of the take with the same model reproduces the live letters."""
    res = {}
    for n in ds["test"]:
        f, meta = ds["items"][n], ds["meta"][n]
        if not RP.is_take(f) or paper_mode(meta) not in MODES:
            continue
        with np.load(f / "strokes.npz") as z:
            times, m = z["times"], z["meta"]
            corr = z["corrected"] if "corrected" in z.files else m[:, 5].astype(int)
            boot = z["bootstrap"] if "bootstrap" in z.files else np.zeros(len(times), bool)
        chords = json.loads((f / "chords.json").read_text(encoding="utf-8")) if (f / "chords.json").exists() else []
        summ = json.loads((f / "summary.json").read_text(encoding="utf-8"))
        acts = []
        if (f / "midi.npz").exists():
            with np.load(f / "midi.npz") as z:
                kinds = {0: "on", 1: "off", 2: "cc"}
                acts = [(r[0], kinds[int(r[2])], int(r[3]), int(r[4]), int(r[5])) for r in z["sent"]]
        raw = m[:, 5].astype(int)
        voc = summ.get("letters") or {}
        run = dict(times=times, raw=raw, corrected=corr, conf=m[:, 6], chords=chords, actions=acts, bootstrap=boot,
                   duration=summ.get("duration_s") or float(times[-1, 1] - times[0, 0]), k_final=voc.get("k", 0), k_trained=0,
                   births=np.zeros(voc.get("births", 0)), expiries=np.zeros(voc.get("expiries", 0)),
                   tentative=np.zeros(len(times), int), model_dims=None, fit_ms=summ.get("encoder_fit_ms"))
        sc = score_run(run, load_structure(f), a.shuffles)
        if sc is None:
            continue
        sc["mode"] = paper_mode(meta)
        sc["source"] = meta.get("source")
        # reproducibility of the live decisions by an offline replay with the model the take used
        mp = meta.get("model")
        if mp and Path(mp).exists() or sc["mode"] == "teach_fresh":
            try:
                model = LetterModel.load(mp) if sc["mode"] != "teach_fresh" else None
                rr = RP.run_item(f, model, sc["mode"], bootstrap_strokes=summ.get("bootstrap_strokes") or None)
                same = len(rr["raw"]) == len(raw)
                live_ch = [[c["kind"], c.get("slot", c["degree"]), c["inversion"]] for c in chords]
                rep_ch = [[c["kind"], c.get("slot", c["degree"]), c["inversion"]] for c in rr["chords"]]
                sc["replay_check"] = dict(same_stroke_count=bool(same), identical_chords=bool(live_ch == rep_ch),
                                          identical_letters=float(np.mean(rr["raw"] == raw)) if same else None,
                                          live_strokes=int(len(raw)), replay_strokes=int(len(rr["raw"])))
            except Exception as exc:
                sc["replay_check"] = dict(error=f"{type(exc).__name__}: {exc}")
        res[n] = sc
    return res


# ---------------------------------------------------------------------------------------------------- aggregation
def agg(values):
    v = np.array([x for x in values if x is not None and np.isfinite(x)], float)
    if not len(v):
        return None
    lo, hi = boot_ci(v) if len(v) > 1 else (float("nan"), float("nan"))
    return dict(mean=float(v.mean()), sd=float(v.std(ddof=1)) if len(v) > 1 else None, n=int(len(v)), ci_lo=lo, ci_hi=hi,
                min=float(v.min()), max=float(v.max()))


def summarize(per, cross, stab, test, base=None):
    """Per mode: mean over items of the per-item mean over seeds (+ sd and bootstrap CI over items), and the mean
    over items of the sd over seeds."""
    out = {}
    for mode in MODES:
        rows = {}

        # headline = every scored take (training takes are not scored), each with its own boundary type: measured
        # (rest gate) where the take has spaced sections, stroke-aligned estimates where the performer moved freely.
        # The per-boundary-type rows below split the same takes by type.
        prims = {sc["primary"] for n in test for sc in per[n][mode].values()}
        if not prims:
            continue
        prim = sorted(prims)[0] if len(prims) == 1 else "mixed"
        head = [n for n in test if per[n][mode]]

        def collect(path, name=None, items=None):
            item_means, seed_sds = [], []
            for n in (head if items is None else items):
                vals = []
                for sc in per[n][mode].values():
                    x = sc
                    for k in path:
                        k = sc["primary"] if k == "@primary" else k
                        x = x.get(k) if isinstance(x, dict) else None
                        if x is None:
                            break
                    if x is not None and np.isfinite(x):
                        vals.append(float(x))
                if vals:
                    item_means.append(float(np.mean(vals)))
                    if len(vals) > 1:
                        seed_sds.append(float(np.std(vals, ddof=1)))
            a_ = agg(item_means)
            if a_ is not None:
                a_["seed_sd"] = float(np.mean(seed_sds)) if seed_sds else None
                a_["per_item"] = item_means
                rows[name or ".".join(path)] = a_

        for k in L1_KEYS:
            collect(("l1", "@primary", k), f"l1.{k}")
        gts = sorted({g for n in test for sc in per[n][mode].values() for g in sc["l1"] if g != prim})
        for g in gts:
            for k in ("nn_mixed", "ler", "position_ami", "n_occ"):
                collect(("l1", g, k), f"l1[{g}].{k}", items=test)
        for k in ("nn_mixed", "ler", "position_ami"):
            collect(("l1_uncorrected", k), f"l1_uncorrected.{k}")
        for k in ("k_final", "births", "expired", "corrected_strokes", "tentative_share", "dims"):
            collect(("vocab", k))
        collect(("confidence", "ece_position_proxy"))
        collect(("confidence", "conf_correct"))
        collect(("confidence", "conf_incorrect"))
        for k in ("chord_nn", "chord_nn_chance", "chord_ler", "chord_symbols", "root_motion", "root_motion_null", "root_motion_p",
                  "voice_leading_semitones", "common_tones", "chord_changes_per_min", "degree_entropy_bits", "modulations",
                  "cadences", "rest_resolved_share", "cadences_inside_words_per_word", "break_modulated_share",
                  "accents_per_stroke", "keys_visited"):
            collect(("music", k))
        for k in ("change", "hold", "passing"):
            collect(("music", "stroke_outcome", k))
        for c in ("cc11_expression", "cc74_brightness", "cc16_instrument"):
            for k in ("per_s", "p5", "p95", "extreme_share"):
                collect(("music", "controls", c, k))
        collect(("engine", "stroke_ms", "p50"))
        collect(("engine", "stroke_ms", "p99"))
        collect(("engine", "row_ms", "p99"))
        if mode in ("perform", "adapt", "teach"):
            a_ = agg([stab[n][mode]["ari_mean"] for n in test if stab.get(n, {}).get(mode, {}).get("ari_mean") is not None])
            if a_:
                rows["stability.seed_ari"] = a_
        if mode == "perform" and cross:
            a_ = agg([np.mean([v["acc"] for v in cross[n].values()]) for n in test if n in cross])
            if a_:
                rows["l1.cross_take_nn"] = a_
                rows["l1.cross_take_chance"] = agg([np.mean([v["chance"] for v in cross[n].values()]) for n in test if n in cross])
        for key in ("nn_count", "nn_duration"):
            # only takes with measured boundaries: a stroke-aligned estimate splits a section in proportion to the
            # declared counts, so the stroke count of an occurrence would carry the answer by construction
            vals = [base[n][mode][key] for n in head
                    if (base or {}).get(n, {}).get(mode) and base[n][mode]["primary"] == "measured"]
            a_ = agg(vals)
            if a_ is not None:
                a_["per_item"] = vals
                rows[f"baseline.{key}"] = a_
        rows["_primary_ground_truth"] = prim
        rows["_primary_by_item"] = {n: next(iter(per[n][mode].values()))["primary"] for n in head}
        rows["_items"] = head
        rows["_items_all"] = [n for n in test if per[n][mode]]
        out[mode] = rows
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dev", action="store_true", help="development recordings, leave-one-recording-out")
    ap.add_argument("--out", default=None)
    ap.add_argument("--library", default=None, help="library root (default: data/library)")
    ap.add_argument("--takes", nargs="*", default=None, help="only takes whose name contains one of these strings")
    ap.add_argument("--train", nargs="*", default=None, help="training takes by name (default: record-mode takes)")
    ap.add_argument("--live-takes", nargs="*", default=[], help="extra take folders for the live latency stages")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--shuffles", type=int, default=1000)
    ap.add_argument("--only", nargs="*", default=None, help="main baselines stability cross latency live")
    ap.add_argument("--rescore-unlabelled", action="store_true",
                    help="main: replay only the runs with unlabelled strokes, keep the stored scores of the others")
    ap.add_argument("--no-figures", action="store_true")
    a = ap.parse_args()
    out = Path(a.out) if a.out else (OUT_ROOT / "paper_dev" if a.dev else PAPER_ROOT / "results")
    out.mkdir(parents=True, exist_ok=True)
    ds = dataset(a)
    path = out / "results.json"
    res = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    cur, frozen, diff = freeze.check()
    res["provenance"] = dict(created=datetime.now().isoformat(timespec="seconds"), dataset=ds["kind"], dev=bool(a.dev),
                             library=ds.get("library"),
                             seeds=a.seeds, shuffles=a.shuffles, freeze=dict(id=cur, frozen_id=frozen, as_frozen=not diff,
                                                                             differences=diff),
                             test_items=ds["test"], items={n: ds["meta"][n] for n in ds["items"]},
                             train_items={n: [RP.item_name(r) for r in ds["train_for"](n)] for n in ds["test"]},
                             config=freeze.method_config())
    if diff:
        print("[warning] the method differs from FREEZE.json:\n  " + "\n  ".join(diff[:10]), flush=True)
    print(f"[data] {ds['kind']}: {len(ds['test'])} test items, seeds {a.seeds}; out {out}", flush=True)

    def want(k):
        return not a.only or k in a.only

    def save():
        path.write_text(json.dumps(clean(res), indent=1), encoding="utf-8")

    if want("main"):
        t0 = time.time()
        prior = {n: {m: {int(s): v for s, v in d.items()} for m, d in md.items()}
                 for n, md in res.get("per_item", {}).items()}
        res["per_item"] = main_pass(ds, a, out, prior)
        res.setdefault("_timing_s", {})["main"] = time.time() - t0
        save()
    per = {n: {m: {int(s): v for s, v in d.items()} for m, d in md.items()} for n, md in res["per_item"].items()}
    if want("baselines"):
        res["baselines"] = baseline_pass(ds, a, out)
        save()
    if want("stability"):
        res["stability"] = stability(ds, a, out)
        save()
    if want("cross"):
        res["cross_take"] = cross_take(ds, per, a, out)
        save()
    if want("latency"):
        res["latency"] = latency(ds, a, out)
        save()
    if want("live") and not a.dev:
        res["live"] = live_results(ds, a, out)
        save()
    cross = {n: {int(s): v for s, v in d.items()} for n, d in res.get("cross_take", {}).items()}
    res["summary"] = summarize(per, cross, res.get("stability", {}), ds["test"], res.get("baselines", {}))
    save()
    from paper_tables import write_tables
    write_tables(res, out)
    if not a.no_figures:
        from paper_figures import make_all
        make_all(out, ds["items"])
    print(f"[done] {out}", flush=True)


if __name__ == "__main__":
    main()
