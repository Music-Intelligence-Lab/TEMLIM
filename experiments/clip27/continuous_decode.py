"""Which sequences were danced in a continuous section, read from the token stream without occurrence boundaries.

Manuscript: paragraph "Continuous Dancing" (Eqs. 7 and 8: accuracy 0.93 ± 0.04 over the twelve performances, 228
occurrences, 0.46 with permuted labels, 0.98 on the sections with rests).

experiments/paper_results.py scores continuous sections with estimated boundaries (the section is split in proportion
to the declared numbers of sub-movements), so token errors and boundary errors are mixed. This script avoids the
boundaries:

  templates  token strings of the occurrences with measured boundaries (spaced sections) of the OTHER systematic
             performances, replayed in Perform mode with the same trained vocabulary
  decoding   the token stream of a section is explained as a concatenation of templates with the smallest total
             edit distance (dynamic programming over segment ends); the result is an ordered list of sequences
  score      edit distance between the decoded order and the declared order, per declared occurrence
             (sequence error rate; accuracy = 1 - error rate)
  chance     the same segmentation with the sequence labels of the templates shuffled

It reads the replays saved by experiments/paper_results.py (results/paper/results/runs); nothing is re-run.
The other scripts of this folder import the paths and the helpers (load, lev, decode) from here.

Run from the repository root, after `python -m temlim results`:
  python -B experiments/clip27/continuous_decode.py     -> results/clip27/continuous_decode.json and a printed summary
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from temlim.data.structure import load_structure  # noqa: E402
from temlim.paths import LIBRARY, PAPER_ROOT, ROOT  # noqa: E402

PAPER = PAPER_ROOT / "results"                    # written by experiments/paper_results.py (python -m temlim results)
RUNS = PAPER / "runs"                             # one replay per performance, mode and seed
OUT = ROOT / "results" / "clip27"                 # everything the scripts of this folder write
OUT.mkdir(parents=True, exist_ok=True)
TAKES = sorted(p for p in (LIBRARY / "takes").iterdir() if p.is_dir() and "_record_" not in p.name)
SEEDS = range(5)
SHUFFLES = 1000


def lev(a, b):
    d = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, cb in enumerate(b, 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (ca != cb))
    return d[-1]


def load(take, seed, mode="perform"):
    r = np.load(RUNS / f"{take.name}__{mode}__s{seed}.npz", allow_pickle=True)
    return r["times"], r["corrected"]


def measured_strings(take, seed):
    """(type, token string) of every occurrence with measured boundaries."""
    times, lab = load(take, seed)
    mids = times.mean(axis=1)
    out = []
    for o in load_structure(take)["occurrences"]:
        if o.measured:
            s = tuple(int(x) for x in lab[(mids >= o.start) & (mids < o.end)])
            if len(s) >= 3:
                out.append((o.type, s))
    return out


def decode(x, templates):
    """x: token list. templates: list of (type, string). Returns [(start, end, template index)] of the concatenation of
    templates with the smallest total edit distance to x."""
    n = len(x)
    lmax = max(len(t) for _, t in templates) + 4
    best = [float("inf")] * (n + 1)
    back = [None] * (n + 1)
    best[0] = 0.0
    for i in range(n):
        if best[i] == float("inf"):
            continue
        seg = x[i:i + lmax]
        for ti, (_, t) in enumerate(templates):
            # d[q] = edit distance between t and seg[:q], for every q at once
            prev = list(range(len(seg) + 1))                      # empty template prefix against seg[:q]
            for p, ct in enumerate(t, 1):
                cur = [p] + [0] * len(seg)
                for q, cx in enumerate(seg, 1):
                    cur[q] = min(prev[q] + 1, cur[q - 1] + 1, prev[q - 1] + (ct != cx))
                prev = cur
            for q in range(1, len(seg) + 1):
                c = best[i] + prev[q]
                if c < best[i + q] - 1e-9:
                    best[i + q], back[i + q] = c, (i, ti)
    out, j = [], n
    while j > 0:
        i, ti = back[j]
        out.append((i, j, ti))
        j = i
    return out[::-1], best[n]


def main():
    systematic = [t for t in TAKES if any(load_structure(t)["spaced"])]
    res = {}
    for take in TAKES:
        st = load_structure(take)
        for seed in SEEDS:
            tmpl = sorted(set(s for other in systematic if other != take for s in measured_strings(other, seed)))
            times, lab = load(take, seed)
            mids = times.mean(axis=1)
            rng = np.random.default_rng(seed)
            types = np.array([t for t, _ in tmpl])
            perms = [rng.permutation(types) for _ in range(SHUFFLES)]
            for si, (s0, s1, phase) in enumerate(st["sections"]):
                declared = [o.type for o in st["occurrences"] if o.section == si]
                x = [int(v) for v in lab[(mids >= s0) & (mids < s1)]]
                if len(declared) < 2 or len(x) < 4:
                    continue
                segs, cost = decode(x, tmpl)
                idx = [ti for _, _, ti in segs]
                got = [tmpl[ti][0] for ti in idx]
                err = lev(got, declared)
                chance = float(np.mean([lev([p[ti] for ti in idx], declared) for p in perms]))
                res.setdefault(take.name, {}).setdefault(str(seed), []).append(dict(
                    section=si, spaced=bool(st["spaced"][si]), phase=phase, declared="".join(declared),
                    decoded="".join(got), errors=int(err), chance_errors=chance, n=len(declared), strokes=len(x),
                    edit_cost=float(cost), templates=len(tmpl)))
        r0 = res[take.name]["0"]
        print(f"{take.name[-16:]:17s}", " | ".join(f"{'s' if r['spaced'] else 'c'} {r['declared']} -> {r['decoded']} "
                                                  f"({r['errors']})" for r in r0), flush=True)
    (OUT / "continuous_decode.json").write_text(json.dumps(res, indent=1))

    def acc(take, spaced, key="errors"):
        v = []
        for seed in res[take].values():
            rows = [r for r in seed if r["spaced"] == spaced]
            if rows:
                v.append(1 - sum(r[key] for r in rows) / sum(r["n"] for r in rows))
        return float(np.mean(v)) if v else None

    print("\ntake                 type        continuous: acc (chance)   n     spaced: acc")
    summary = {}
    for take in TAKES:
        n = take.name
        kind = "systematic" if take in systematic else "freestyle"
        c, cc, s = acc(n, False), acc(n, False, "chance_errors"), acc(n, True)
        nocc = sum(r["n"] for r in res[n]["0"] if not r["spaced"])
        summary[n] = dict(kind=kind, continuous=c, chance=cc, spaced=s, n=nocc)
        print(f"{n[-16:]:20s} {kind:11s} {c:.2f} ({cc:.2f})   {nocc:3d}     " + (f"{s:.2f}" if s is not None else "--"))
    for kind in ("systematic", "freestyle", None):
        rows = [v for v in summary.values() if kind is None or v["kind"] == kind]
        c = [v["continuous"] for v in rows]
        ch = [v["chance"] for v in rows]
        print(f"{kind or 'all':11s} continuous accuracy {np.mean(c):.2f} ± {np.std(c):.2f} (chance {np.mean(ch):.2f}), "
              f"{len(rows)} performances, {sum(v['n'] for v in rows)} occurrences")
    sp = [v["spaced"] for v in summary.values() if v["spaced"] is not None]
    print(f"spaced sections decoded the same way: {np.mean(sp):.2f} ± {np.std(sp):.2f}")
    (OUT / "continuous_decode.json").write_text(json.dumps(dict(sections=res, summary=summary), indent=1))


if __name__ == "__main__":
    main()
