"""Timing of the stroke lane against a non-causal reference, for development recordings and takes.

commit lag = time at which the online segmenter commits a stroke minus the true end of that stroke, where the true
end is the valley of the zero-phase reference segmentation (signal.strokes.reference_segment: same smoothing
cut-off without phase delay, scipy peak prominence). This is the algorithmic part of the chord-lane latency: the
causal smoothing delay plus the confirmation of the stop or of the next rise. It needs no hardware.
"""
from pathlib import Path

import numpy as np

from ..data.recordings import HandStream, Recording, load_recording
from ..signal.frontend import Grid
from ..signal.strokes import StrokeParams, reference_segment, segment


def take_recording(folder):
    """Recording object from a take's raw log (real-time samples only, strictly increasing time per hand)."""
    folder = Path(folder)
    rec = Recording(session=folder.name)
    with np.load(folder / "raw.npz") as z:
        arrs = dict(left=z["left"], right=z["right"])
    for hand, a in arrs.items():
        a = a[a[:, 18] == 0]
        a = a[np.argsort(a[:, 1], kind="stable")]          # arrival order, as the engine saw them
        keep = np.r_[True, np.maximum.accumulate(a[:-1, 0]) < a[1:, 0]] if len(a) else np.zeros(0, bool)
        a = a[keep]
        rec.hands[hand] = HandStream(t=a[:, 0], x=a[:, 2:18], latency=np.maximum(a[:, 1] - a[:, 0], 0.0),
                                     seq=np.arange(len(a)))
    return rec


def item_grid(item, fs=100.0):
    p = Path(str(item))
    rec = take_recording(p) if p.is_dir() else load_recording(str(item))
    return Grid(fs=fs).run(rec), rec


def commit_lag(item, params=None, window=0.15):
    """dict(lag_s per matched reference valley, reason per match, strokes, reference valleys, transport per hand)."""
    params = params or StrokeParams()
    g, rec = item_grid(item)
    st = segment(g, params)
    pk, vl, _ = reference_segment(g, params)
    tv = g["t"][vl]
    ends = np.array([x.end for x in st])
    com = np.array([x.commit_t for x in st])
    lags, reasons = [], []
    for v in tv:
        j = int(np.argmin(np.abs(ends - v)))
        if abs(ends[j] - v) < window:
            lags.append(com[j] - v)
            reasons.append(st[j].reason)
    return dict(lag_s=np.array(lags), reason=np.array(reasons), strokes=len(st), reference_valleys=int(len(tv)),
                durations=np.array([x.duration for x in st]),
                transport_s={h: rec.hands[h].latency for h in rec.hands})
