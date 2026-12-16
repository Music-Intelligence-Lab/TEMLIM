"""Table 3 of the manuscript (token metrics per mode) and the numbers quoted in its text. Reads stored replays and
results only (results/paper/results and results/clip27/tokenizer_baselines.json), so run tokenizer_baselines.py first.

  rests        measured duration of the rests between occurrences in the sections with rests (Sect. "Recordings")
  errors       token differences between repetitions of a sequence, split into substitutions (the same stroke gets
               another token) and insertions/deletions (a stroke is added, split, merged or missing), from the
               edit-distance alignment of each occurrence with the medoid of its sequence (Table 3, Subst., Ins./del.)
  paired       continuous-section accuracy of the online DP-GMM against each other tokenizer, per performance
  misc         vocabulary sizes, tokens created and removed, strokes that keep the chord, silent start of the fresh
               mode (Sect. "Performance Modes", "Learning the Vocabulary during the Performance", "Chord Mapping")
  table 3      the rows of Table 3: tokens, accuracy, within, between and the two baselines are the scores that
               experiments/paper_results.py stored in results.json for the occurrences with measured boundaries,
               averaged here over the six systematic performances; Subst. and Ins./del. are the error split above

Run from the repository root:
  python -B experiments/clip27/token_metrics.py     -> a printed summary and results/clip27/token_metrics.json
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
import continuous_decode as CD  # noqa: E402
from temlim.data.structure import load_structure  # noqa: E402

RES = json.loads((CD.PAPER / "results.json").read_text())
MODES = ("perform", "adapt", "teach", "teach_fresh")
TAKES = CD.TAKES
STRUCT = {t.name: load_structure(t) for t in TAKES}
SYS = [t for t in TAKES if any(STRUCT[t.name]["spaced"])]


def ms(v, scale=1.0):
    v = np.asarray(v, float) * scale
    return f"{np.nanmean(v):.2f} ± {np.nanstd(v, ddof=1):.2f}"


# ---------------------------------------------------------------- rests
gaps, breaks = [], []
for t in SYS:
    times, _ = CD.load(t, 0)
    mids = times.mean(axis=1)
    st = STRUCT[t.name]
    occ = [o for o in st["occurrences"] if o.measured]
    for a, b in zip(occ[:-1], occ[1:]):
        sa, sb = times[(mids >= a.start) & (mids < a.end)], times[(mids >= b.start) & (mids < b.end)]
        if len(sa) and len(sb):
            (gaps if a.section == b.section else breaks).append(sb[0, 0] - sa[-1, 1])
print(f"rests between occurrences inside a section: median {np.median(gaps):.1f} s, quartiles "
      f"{np.percentile(gaps, 25):.1f}-{np.percentile(gaps, 75):.1f} s, n {len(gaps)}")
print(f"breaks between sections: median {np.median(breaks):.1f} s, n {len(breaks)}")
dur = []
for t in SYS:
    times, _ = CD.load(t, 0)
    mids = times.mean(axis=1)
    for o in STRUCT[t.name]["occurrences"]:
        s = times[(mids >= o.start) & (mids < o.end)]
        if o.measured and len(s):
            dur.append(s[-1, 1] - s[0, 0])
print(f"duration of an occurrence (first to last stroke): median {np.median(dur):.1f} s")


# ---------------------------------------------------------------- errors: substitutions vs insertions/deletions
def align(a, b):
    """Counts (substitutions, insertions, deletions) that turn the reference b into a, with the fewest edits."""
    n, m = len(a), len(b)
    d = np.zeros((n + 1, m + 1), int)
    d[:, 0], d[0, :] = np.arange(n + 1), np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (a[i - 1] != b[j - 1]))
    s = ins = dele = 0
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i, j] == d[i - 1, j - 1] + (a[i - 1] != b[j - 1]):
            s += a[i - 1] != b[j - 1]
            i, j = i - 1, j - 1
        elif i > 0 and d[i, j] == d[i - 1, j] + 1:
            ins += 1
            i -= 1
        else:
            dele += 1
            j -= 1
    return s, ins, dele


def error_split(t, mode, seed):
    times, lab = CD.load(t, seed, mode)
    ok = lab >= 0
    times, lab = times[ok], lab[ok]
    mids = times.mean(axis=1)
    unl = CD.load(t, seed, mode)[0][~ok].mean(axis=1) if (~ok).any() else np.zeros(0)
    occ = [o for o in STRUCT[t.name]["occurrences"] if o.measured and o.start >= times[0, 0] - 0.5
           and not np.any((unl >= o.start) & (unl < o.end))]
    tot = dict(s=0, i=0, d=0, n=0)
    for ty in "ABC":
        strs = [tuple(lab[(mids >= o.start) & (mids < o.end)]) for o in occ if o.type == ty]
        strs = [x for x in strs if len(x)]
        if len(strs) < 3:
            continue
        med = min(strs, key=lambda a: sum(CD.lev(a, b) / max(len(a), len(b)) for b in strs))
        for x in strs:
            if x is med:
                continue
            s, i, d = align(x, med)
            tot["s"] += s
            tot["i"] += i
            tot["d"] += d
            tot["n"] += len(med)
    return {k: tot[k] / tot["n"] for k in "sid"}


print("\ntoken differences from the medoid of the sequence, per token of the medoid (six systematic performances)")
split = {}
for mode in MODES:
    per = {k: [] for k in "sid"}
    for t in SYS:
        seeds = [0] if mode == "teach_fresh" else range(5)
        r = [error_split(t, mode, s) for s in seeds]
        for k in "sid":
            per[k].append(np.mean([x[k] for x in r]))
    tot = np.array(per["s"]) + np.array(per["i"]) + np.array(per["d"])
    split[mode] = dict(sub=ms(per["s"]), ins=ms(per["i"]), dele=ms(per["d"]), indel=ms(np.array(per["i"]) + np.array(per["d"])),
                       total=ms(tot))
    print(f"  {mode:12s} substitutions {split[mode]['sub']}   insertions {split[mode]['ins']}   deletions "
          f"{split[mode]['dele']}   ins+del {split[mode]['indel']}   total {split[mode]['total']}")

# ---------------------------------------------------------------- paired comparison of tokenizers (continuous)
tb = json.loads((CD.OUT / "tokenizer_baselines.json").read_text())


def per_take(name):
    if name == "dtw":
        return tb["dtw"]["continuous"]
    acc = {}
    for r in tb["rows"][name].values():
        for k, v in r["continuous"].items():
            acc.setdefault(k, []).append(v)
    return {k: float(np.mean(v)) for k, v in acc.items()}


print("\ncontinuous sections, online DP-GMM minus other tokenizer, per performance (12)")
ref = per_take("dpgmm")
paired = {}
for name in ("batchdp", "kmeans8", "kmeans16", "kmeans23", "kmeans32", "dtw"):
    o = per_take(name)
    d = np.array([ref[k] - o[k] for k in ref])
    p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
    paired[name] = dict(mean=float(d.mean()), lower=int((d < -1e-9).sum()), higher=int((d > 1e-9).sum()), p=float(p))
    print(f"  vs {name:9s} mean difference {d.mean():+.3f}   DP-GMM lower in {(d < -1e-9).sum():2d}, higher in "
          f"{(d > 1e-9).sum():2d} of {len(d)}   Wilcoxon p = {p:.3f}")

# ---------------------------------------------------------------- misc
print("\nvocabulary and chords on the six systematic performances")
it = RES["per_item"]
meas = [t.name for t in SYS]
for mode in MODES:
    v = lambda f: [np.mean([f(s) for s in it[n][mode].values() if s]) for n in meas]   # noqa: E731
    so = it[meas[0]][mode]["0"]["music"]["stroke_outcome"]
    print(f"  {mode:12s} trained {ms(v(lambda s: s['vocab']['k_trained']))}  final {ms(v(lambda s: s['vocab']['k_final']))}  "
          f"created {ms(v(lambda s: s['vocab']['births']))}  removed {ms(v(lambda s: s['vocab']['expired']))}  "
          f"dims {ms(v(lambda s: s['vocab']['dims']))}  fit ms {ms(v(lambda s: s['vocab']['fit_ms'] or np.nan))}")
print("  stroke_outcome keys:", so)
for mode in MODES:
    keys = list(it[meas[0]][mode]["0"]["music"]["stroke_outcome"].keys())
    print(f"  {mode:12s} " + "  ".join(f"{k} {ms([np.mean([s['music']['stroke_outcome'][k] for s in it[n][mode].values() if s]) for n in meas])}"
                                       for k in keys))
sil = []
for t in TAKES:
    times, _ = CD.load(t, 0)
    sil.append(times[95, 1] - times[0, 0])
print(f"\ntime from the first stroke to the end of stroke 96: median {np.median(sil):.0f} s, range {min(sil):.0f}-{max(sil):.0f} s")
m0 = RES["per_item"][meas[0]]["perform"]["0"]["model"]
print("model meta:", {k: m0[k] for k in m0 if k not in ("train_items",)})


# ---------------------------------------------------------------- Table 3
def stored(mode, key, part="l1"):
    """Mean over seeds, per systematic performance, of a score of results.json (occurrences with measured boundaries)."""
    get = (lambda s: s["l1"]["measured"][key]) if part == "l1" else (lambda s: s[part][key])
    return [np.mean([get(s) for s in it[n][mode].values() if s]) for n in meas]


NAME = dict(perform="Perform", adapt="Perform + learn", teach="Teach", teach_fresh="Teach (fresh space)")
print("\nTable 3: token metrics per mode on the six systematic performances (mean ± standard deviation)")
print("  mode                 tokens         accuracy      within        between       subst.        ins./del.")
table = {}
for mode in MODES:
    table[mode] = dict(tokens=ms(stored(mode, "k")), accuracy=ms(stored(mode, "nn_mixed")),
                       within=ms(stored(mode, "ned_within")), between=ms(stored(mode, "ned_between")),
                       sub=split[mode]["sub"], indel=split[mode]["indel"])
    print(f"  {NAME[mode]:20s} " + "   ".join(table[mode].values()))
for key, name in (("nn_count", "Stroke count only"), ("nn_duration", "Duration only")):
    table[name] = ms([RES["baselines"][n]["perform"][key] for n in meas])
    print(f"  {name:20s} --             {table[name]}")
print(f"  Perform mode: chance {np.mean(stored('perform', 'nn_chance')):.2f}, compared only to earlier occurrences "
      f"{np.mean(stored('perform', 'online_nn')):.2f}")
print("  chord sequences (with the inversion), nearest-neighbour accuracy: "
      + "  ".join(f"{NAME[m]} {np.mean(stored(m, 'chord_nn', 'music')):.2f}" for m in MODES))
(CD.OUT / "token_metrics.json").write_text(json.dumps(dict(split=split, paired=paired, table3=table), indent=1))
