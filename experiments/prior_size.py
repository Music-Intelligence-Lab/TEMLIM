"""Size G of the GMM behind the letters' prior covariance: held-out likelihood (one-SE rule,
motion_tokens.pipeline.heldout_size) vs BIC.

A full-covariance component costs d + d(d+1)/2 parameters (630 at d = 34), so on recordings of a few hundred strokes
the BIC penalty dominates and selects the smallest sizes of its grid. With a single take (the fresh-space bootstrap)
the method uses the BIC size, so the two arms coincide in the teach_fresh rows.

Parts (all through the method code, seed 0 unless stated):
  dev     development recordings F02 F03 P01 P02, leave-one-recording-out, training on the other seven recordings;
          Perform (trained letters), Teach on the saved space, Teach on a fresh space (first 96 strokes). Development
          labels only (stroke-aligned estimated boundaries).
  paper   record takes Record_1-Record_3 of the library and Perform_2: label-free numbers only (letters, consecutive
          repeats, seed agreement). No ground truth of a paper take is read by this script.
Run from the repository root:  python -B experiments/prior_size.py [paper] [dev]
Writes results/development/prior_size/results.json and summary.md.
"""
from dataclasses import replace
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore")

from motion_tokens.data.structure import load_structure  # noqa: E402
from motion_tokens.eval.metrics import evaluate  # noqa: E402
from motion_tokens.eval.replay import item_strokes  # noqa: E402
from motion_tokens.library import Library  # noqa: E402
from motion_tokens.model.letters import LetterModel  # noqa: E402
from motion_tokens.paths import GT_SESSIONS, OUT_ROOT, UNLABELLED  # noqa: E402
from motion_tokens.pipeline import L1Config  # noqa: E402
from paper_results import occurrence_sets  # noqa: E402

ALL = list(GT_SESSIONS) + list(UNLABELLED)
ARMS = {"held-out size (one-SE)": L1Config(), "BIC size": replace(L1Config(), sigma_w="gmm")}
KEYS = ("position_ami", "position_v", "position_homogeneity", "position_completeness", "nn_mixed", "ler", "k")
BOOT = 96
MODES = ("perform", "teach", "teach_fresh")


def run(model, T, mode):
    s = model.session(mode)
    for x in T:
        s.step(x)
    return s.corrected_labels()


def score(name, lab, times):
    st = load_structure(name)
    sets, primary = occurrence_sets(st, times, times[0, 0])
    ev = evaluate(times, lab, sets[primary], shuffles=200)
    out = {k: ev.get(k) for k in KEYS}
    v = lab[lab >= 0]
    out["same_consecutive"] = float(np.mean(v[1:] == v[:-1]))
    return out


def dev(cache):
    D = {s: item_strokes(s, cache) for s in ALL}
    res = {}
    for arm, cfg in ARMS.items():
        res[arm] = {}
        for s in GT_SESSIONS:
            t0 = time.time()
            m = LetterModel(cfg).fit([D[x] for x in ALL if x != s], seed=0)
            row = dict(k_trained=m.meta["k"], dims=m.meta["dims"], sigma_w_size=m.meta.get("sigma_w_size"),
                       fit_s=time.time() - t0)
            d = D[s]
            row["perform"] = score(s, run(m, d["T"], "frozen"), d["times"])
            row["teach"] = score(s, run(m, d["T"], "fresh"), d["times"])
            f0 = time.time()
            mf = LetterModel(cfg).fit([dict(T=d["T"][:BOOT])], seed=0)          # fresh space: the take's first strokes
            row["fresh_fit_s"] = time.time() - f0
            row["fresh_space_size"] = mf.meta.get("sigma_w_size")
            row["teach_fresh"] = score(s, run(mf, d["T"][BOOT:], "adaptive"), d["times"][BOOT:])   # after the fit only
            res[arm][s] = row
            print(f"[dev] {arm:32s} {s}: K {row['k_trained']:2d} size {row['sigma_w_size']} fit {row['fit_s']:.0f}s "
                  f"fresh fit {row['fresh_fit_s']:.2f}s | "
                  + " | ".join(f"{m_} AMI {row[m_]['position_ami']:.3f} hom {row[m_]['position_homogeneity']:.3f} "
                               f"rep {row[m_]['same_consecutive']:.2f} 1NN {row[m_]['nn_mixed']:.2f} LER {row[m_]['ler']:.2f}"
                               for m_ in MODES), flush=True)
    return res


def paper():
    lib = Library()
    found = {t["meta"].get("label"): t["folder"] for t in reversed(lib.takes())}
    names = [n for n in ("Record_1", "Record_2", "Record_3") if n in found]
    if len(names) < 3 or "Perform_2" not in found:
        return None
    data = [lib.take_strokes(found[n]) for n in names]
    perf = lib.take_strokes(found["Perform_2"])["T"]
    from sklearn.metrics import adjusted_rand_score
    res = {}
    for arm, cfg in ARMS.items():
        labs, rows = [], []
        for seed in range(3):
            t0 = time.time()
            m = LetterModel(cfg).fit(data, seed=seed)
            fit_s = time.time() - t0
            lab = run(m, perf, "frozen")
            labs.append(lab)
            rows.append(dict(k=m.meta["k"], size=m.meta.get("sigma_w_size"), dims=m.meta["dims"], fit_s=fit_s,
                             perform2_same_consecutive=float(np.mean(lab[1:] == lab[:-1])),
                             perform2_letters_used=int(len(np.unique(lab)))))
        ari = [adjusted_rand_score(labs[i], labs[j]) for i in range(3) for j in range(i + 1, 3)]
        res[arm] = dict(seeds=rows, perform2_seed_ari=float(np.mean(ari)))
        r0 = rows[0]
        print(f"[paper, label-free] {arm:32s} K {r0['k']} size {r0['size']} dims {r0['dims']} fit {r0['fit_s']:.0f}s "
              f"Perform_2 consecutive repeats {r0['perform2_same_consecutive']:.3f} letters used "
              f"{r0['perform2_letters_used']} seed ARI {res[arm]['perform2_seed_ari']:.3f}", flush=True)
    return res


def summary(res):
    L = ["# Prior covariance size: held-out likelihood vs BIC", "",
         "Evidence: real data. Development part: development labels only (leave-one-recording-out). Paper part: "
         "label-free.", ""]
    if res.get("dev"):
        L += ["| Arm | Mode | Letters | Position AMI | Homogeneity | Completeness | Consecutive repeats | 1-NN | LER |",
              "|---|---|---|---|---|---|---|---|---|"]
        for arm, per in res["dev"].items():
            for m in MODES:
                def v(k):
                    return float(np.mean([per[s][m][k] for s in GT_SESSIONS]))
                L.append(f"| {arm} | {m} | {v('k'):.1f} | {v('position_ami'):.3f} | {v('position_homogeneity'):.3f} | "
                         f"{v('position_completeness'):.3f} | {v('same_consecutive'):.3f} | {v('nn_mixed'):.3f} | "
                         f"{v('ler'):.3f} |")
        L.append("")
    if res.get("paper"):
        L += ["| Arm (paper takes, label-free) | Trained letters | GMM size | Perform_2 consecutive repeats | "
              "Perform_2 seed ARI |", "|---|---|---|---|---|"]
        for arm, r in res["paper"].items():
            s0 = r["seeds"][0]
            L.append(f"| {arm} | {s0['k']} | {s0['size']} | {s0['perform2_same_consecutive']:.3f} | "
                     f"{r['perform2_seed_ari']:.3f} |")
    return "\n".join(L) + "\n"


def main():
    out = OUT_ROOT / "prior_size"
    out.mkdir(parents=True, exist_ok=True)
    only = sys.argv[1:] or ["paper", "dev"]
    res = {}
    if "paper" in only:
        res["paper"] = paper()
    if "dev" in only:
        res["dev"] = dev(OUT_ROOT / "paper_dev" / "cache")
    (out / "results.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    (out / "summary.md").write_text(summary(res), encoding="utf-8")
    print(f"[prior_size] written {out}")


if __name__ == "__main__":
    main()
