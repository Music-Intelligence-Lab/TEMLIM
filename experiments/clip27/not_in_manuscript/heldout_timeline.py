"""Per-stroke data for the figure of the held-out-sequence test (see ../heldout_sequence.py). Not in the manuscript:
the figure was set aside to stay within the page limit; Table 4 reports the same test.

For one seed and one withheld sequence, replays the six systematic performances with the model trained without that
sequence, frozen (Perform) and growing (Perform + learn), and saves the tokens of every stroke.

Run from the repository root:
  python -B experiments/clip27/not_in_manuscript/heldout_timeline.py [--holdout C] [--seed 0]
  -> results/clip27/heldout_timeline_<X>.npz, drawn by heldout_figure.py
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # experiments/clip27
import heldout_sequence as H  # noqa: E402
from temlim.data.structure import load_structure  # noqa: E402
from temlim.eval import replay as RP  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--holdout", default="C")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

mF, _ = H.fit(None, a.seed)
mH, _ = H.fit(a.holdout, a.seed)
trained = np.array(sorted(L.id for L in mH.vocab.letters))
out = dict(trained=trained)
for n in H.TEST:
    t = H.take(n)
    st = load_structure(t)
    rp = RP.run_item(t, mH, "perform")
    ra = RP.run_item(t, mH, "adapt")
    rf = RP.run_item(t, mF, "perform")
    occ = st["occurrences"]
    out[f"{n}/times"] = ra["times"]
    out[f"{n}/frozen"] = rp["corrected"]
    out[f"{n}/grown"] = ra["corrected"]
    out[f"{n}/grown_live"] = ra["raw"]
    out[f"{n}/ref"] = rf["corrected"]
    out[f"{n}/births"] = np.asarray(ra["births"], int)
    out[f"{n}/expiries"] = np.asarray(ra["expiries"], int)
    out[f"{n}/tentative"] = ra["tentative"]
    out[f"{n}/occ"] = np.array([(o.start, o.end, "ABC".index(o.type), int(o.measured), o.section) for o in occ], float)
    out[f"{n}/sections"] = np.array([(s0, s1) for s0, s1, _ in st["sections"]], float)
    new = ~np.isin(ra["corrected"], trained)
    print(n, "strokes", len(new), "births", len(ra["births"]), "strokes with a new token", int(new.sum()), flush=True)
np.savez(H.OUT / f"heldout_timeline_{a.holdout}.npz", **out)
