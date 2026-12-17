"""Do the scores hold when the block section is left out of the scoring?  A robustness check, not in the manuscript.

In the manuscript, each occurrence of the mixed section is matched against ALL occurrences with measured boundaries of
the same performance, block section included. Here the pool is the mixed section alone, for every score that used the
block occurrences: nearest-neighbour accuracy (and its online version), distances, substitutions and
insertions/deletions, the stroke-count and duration baselines, and the templates of the continuous-section decoding.

Run from the repository root:  python -B experiments/clip27/not_in_manuscript/mixed_only.py     (prints the tables)
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # experiments/clip27
import continuous_decode as CD  # noqa: E402
sys.path.insert(0, str(CD.ROOT / "experiments"))
from paper_results import count_duration_baselines  # noqa: E402
from temlim.data.structure import load_structure  # noqa: E402
from temlim.eval import metrics as M  # noqa: E402

MODES = ("perform", "adapt", "teach", "teach_fresh")
STRUCT = {t.name: load_structure(t) for t in CD.TAKES}
SYS = [t for t in CD.TAKES if any(STRUCT[t.name]["spaced"])]


def ms(v):
    v = np.asarray(v, float)
    return f"{np.nanmean(v):.2f} ± {np.nanstd(v, ddof=1):.2f}"


def occs(t, times, unl, mixed_only):
    return [o for o in STRUCT[t.name]["occurrences"] if o.measured and o.start >= times[0, 0] - 0.5
            and not np.any((unl >= o.start) & (unl < o.end)) and (o.phase == "mixed" or not mixed_only)]


def align(a, b):
    n, m = len(a), len(b)
    d = np.zeros((n + 1, m + 1), int)
    d[:, 0], d[0, :] = np.arange(n + 1), np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (a[i - 1] != b[j - 1]))
    s = indel = 0
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i, j] == d[i - 1, j - 1] + (a[i - 1] != b[j - 1]):
            s += a[i - 1] != b[j - 1]
            i, j = i - 1, j - 1
        elif i > 0 and d[i, j] == d[i - 1, j] + 1:
            indel += 1
            i -= 1
        else:
            indel += 1
            j -= 1
    return s, indel


def one(t, mode, seed, mixed_only):
    r = np.load(CD.RUNS / f"{t.name}__{mode}__s{seed}.npz", allow_pickle=True)
    ok = r["raw"] >= 0
    times, lab = r["times"][ok], r["corrected"][ok]
    unl = r["times"][~ok].mean(axis=1) if (~ok).any() else np.zeros(0)
    oc = occs(t, times, unl, mixed_only)
    ev = M.evaluate(times, lab, oc, shuffles=200)
    mids = times.mean(axis=1)
    S = I = N = 0
    for ty in "ABC":
        strs = [tuple(lab[(mids >= o.start) & (mids < o.end)]) for o in oc if o.type == ty]
        strs = [x for x in strs if len(x)]
        if len(strs) < 3:
            continue
        med = min(strs, key=lambda a: sum(CD.lev(a, b) / max(len(a), len(b)) for b in strs))
        for x in strs:
            if x is not med:
                s, i = align(x, med)
                S, I, N = S + s, I + i, N + len(med)
    base = count_duration_baselines(times, oc, shuffles=200)
    return dict(nn=ev["nn_mixed"], chance=ev["nn_chance"], online=ev["online_nn"], within=ev["ned_within"],
                between=ev["ned_between"], sub=S / N if N else np.nan, indel=I / N if N else np.nan,
                count=base["nn_count"], dur=base["nn_duration"], n=len(oc))


res = {}
for pool, mixed_only in (("block + mixed (paper)", False), ("mixed only", True)):
    print(f"\n== pool: {pool}")
    for mode in MODES:
        per = {}
        for t in SYS:
            seeds = [0] if mode == "teach_fresh" else range(5)
            rr = [one(t, mode, s, mixed_only) for s in seeds]
            for k in rr[0]:
                per.setdefault(k, []).append(np.nanmean([x[k] for x in rr]))
        res[(pool, mode)] = per
        print(f"  {mode:12s} n {np.mean(per['n']):4.1f}  nn {ms(per['nn'])} (chance {np.mean(per['chance']):.2f})  online {ms(per['online'])}  "
              f"within {ms(per['within'])}  between {ms(per['between'])}  sub {ms(per['sub'])}  indel {ms(per['indel'])}  "
              f"count {ms(per['count'])}  dur {ms(per['dur'])}")

# continuous decoding with templates from the mixed sections only
print("\n== continuous sections, templates from the mixed sections of the other performances only")
acc = {}
for seed in range(5):
    tm = {}
    for t in SYS:
        times, lab = CD.load(t, seed)
        mids = times.mean(axis=1)
        tm[t.name] = [(o.type, tuple(int(x) for x in lab[(mids >= o.start) & (mids < o.end)]))
                      for o in STRUCT[t.name]["occurrences"] if o.measured and o.phase == "mixed"]
        tm[t.name] = [x for x in tm[t.name] if len(x[1]) >= 3]
    for t in CD.TAKES:
        st = STRUCT[t.name]
        tmpl = sorted(set(x for o in SYS if o != t for x in tm[o.name]))
        times, lab = CD.load(t, seed)
        mids = times.mean(axis=1)
        err = n = 0
        for si, (s0, s1, _) in enumerate(st["sections"]):
            declared = [o.type for o in st["occurrences"] if o.section == si]
            x = [int(v) for v in lab[(mids >= s0) & (mids < s1)]]
            if st["spaced"][si] or len(declared) < 2 or len(x) < 4:
                continue
            segs, _ = CD.decode(x, tmpl)
            err += CD.lev([tmpl[ti][0] for _, _, ti in segs], declared)
            n += len(declared)
        acc.setdefault(t.name, []).append(1 - err / n)
v = [np.mean(a) for a in acc.values()]
print(f"  accuracy {np.mean(v):.2f} ± {np.std(v, ddof=1):.2f} over {len(v)} performances (paper, block + mixed templates: 0.93 ± 0.04)")
