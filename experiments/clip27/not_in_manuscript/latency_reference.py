"""What does the 'segmentation' latency measure for a stroke that ends in a stop?  Not in the manuscript, which reports
the commit lag of experiments/paper_results.py (median 80 ms, 97 ms with the host).

The commit lag of paper_results.py (temlim.eval.timing.commit_lag) is the commit time of the causal segmenter minus
the nearest valley of a zero-phase reference (the minimum of the smoothed speed between two reference peaks), kept
when the valley is within 0.15 s of the causal stroke end. For a stroke that flows into the next one this valley is
its end. For a stroke that ends in a stop, the minimum of the following rest is not the end of the movement. This
script adds a reference that is defined for stops: the first time the zero-phase speed falls below the stop threshold
max(rest_level, stop_fraction * peak) after the last reference peak of the stroke, i.e. the moment the stop begins in
a signal without filter delay.

Run from the repository root:
  python -B experiments/clip27/not_in_manuscript/latency_reference.py   -> results/clip27/latency_reference.json
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # experiments/clip27
from continuous_decode import OUT  # noqa: E402  (paths; also puts the repository root on sys.path)
from temlim.eval.timing import item_grid  # noqa: E402
from temlim.paths import LIBRARY  # noqa: E402
from temlim.signal.strokes import StrokeParams, reference_segment, segment  # noqa: E402

TAKES = sorted(p for p in (LIBRARY / "takes").iterdir() if p.is_dir() and "_record_" not in p.name)
P = StrokeParams()
out = dict(paper_valley=[], paper_stop=[], stop_crossing=[], strokes=0, stops=0, valleys=0)
for take in TAKES:
    g, _ = item_grid(take)
    st = segment(g, P)
    pk, vl, y = reference_segment(g, P)
    t = g["t"]
    ends = np.array([x.end for x in st])
    com = np.array([x.commit_t for x in st])
    for v in t[vl]:                                                    # the paper's measure
        j = int(np.argmin(np.abs(ends - v)))
        if abs(ends[j] - v) < 0.15:
            out["paper_stop" if st[j].reason == "stop" else "paper_valley"].append(com[j] - v)
    tp = t[pk]
    for x in st:
        out["strokes"] += 1
        out["stops"] += x.reason == "stop"
        out["valleys"] += x.reason == "valley"
        if x.reason != "stop":
            continue
        m = np.flatnonzero((tp >= x.start - 0.2) & (tp <= x.end + 0.05))
        if not len(m):
            continue
        p = pk[m[-1]]
        thr = max(P.rest_level, P.stop_fraction * y[p])
        below = np.flatnonzero(y[p:p + int(1.5 * g["fs"])] < thr)
        if len(below):
            lag = x.commit_t - t[p + below[0]]
            if -0.3 < lag < 0.8:
                out["stop_crossing"].append(lag)


def q(v):
    v = np.asarray(v) * 1000
    return dict(n=len(v), p50=float(np.percentile(v, 50)), p95=float(np.percentile(v, 95)), mean=float(v.mean()))


res = {k: (q(v) if isinstance(v, list) else int(v)) for k, v in out.items()}
both = out["paper_valley"] + out["stop_crossing"]
res["all_valley_plus_stop_crossing"] = q(both)
res["all_paper"] = q(out["paper_valley"] + out["paper_stop"])
(OUT / "latency_reference.json").write_text(json.dumps(res, indent=1))
for k, v in res.items():
    print(f"{k:32s} {v}")
