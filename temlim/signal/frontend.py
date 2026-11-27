"""Causal front end: native glove samples -> uniform grid (default 100 Hz) -> causal Butterworth smoothing.

Per hand, 16 channels [ax ay az gx gy gz flex0..4 fsr0..4]. Both hands are placed on one grid tau_n = t0 + n / fs.
Grid value = linear interpolation between the two native samples bracketing tau_n (needs the next native sample:
<= one native period of delay); no bridging across native gaps > max_gap_s (NaN, filters restart).
Smoothing = 2nd-order Butterworth (DF2T biquads, steady-state initialisation) per channel family. The batch
function and the streaming class give the same grid (tests/test_core.py).

Physical quantities (all causal, all interpretable, used by the stroke segmenter and the MIDI mapping):
  omega      |gyro| per hand (rad/s)
  flex_rate  d/dt mean flex per hand (1/s)
  acc_dyn    |acc - gravity|, gravity = 0.8 Hz low-pass of acc (m/s^2)
  flex, fsr  mean flex / max FSR per hand (0..1)
  pitch      forearm elevation from the gravity direction, degrees (driver axes; sign convention per glove)
"""
import math

import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi

ACC, GYR, FLEX, FSR = slice(0, 3), slice(3, 6), slice(6, 11), slice(11, 16)


def design(fs, cutoffs):
    """cutoffs: dict family -> Hz. Returns per-channel (16,) list of SOS (shared per family)."""
    fam = ["acc"] * 3 + ["gyro"] * 3 + ["flex"] * 5 + ["fsr"] * 5
    cache = {f: butter(2, min(c, 0.45 * fs), fs=fs, output="sos") for f, c in cutoffs.items()}
    return [cache[f] for f in fam]


DEFAULT_CUTOFFS = {"acc": 12.0, "gyro": 12.0, "flex": 8.0, "fsr": 8.0}


def resample_hand(t, x, grid, max_gap_s=0.1):
    """Linear interpolation of native samples onto grid; NaN where the bracketing samples are > max_gap_s apart,
    outside the data, or invalid."""
    n = len(t)
    out = np.full((len(grid), x.shape[1]), np.nan)
    r = np.searchsorted(t, grid, side="left")            # first native sample at or after grid time
    inside = (r > 0) & (r < n)
    r = np.clip(r, 1, n - 1)
    l = r - 1
    span = t[r] - t[l]
    ok = inside & (span <= max_gap_s) & (span > 0)
    alpha = np.where(ok, (grid - t[l]) / np.where(span > 0, span, 1.0), 0.0)
    val = x[l] + alpha[:, None] * (x[r] - x[l])
    out[ok] = val[ok]
    return out


def _filter_segments(y, sos_list):
    """Causal filtering of each finite run separately (state restarts after NaN gaps)."""
    out = np.full_like(y, np.nan)
    finite = np.isfinite(y).all(axis=1)
    idx = np.flatnonzero(finite)
    if not len(idx):
        return out
    breaks = np.flatnonzero(np.diff(idx) > 1)
    starts = np.r_[idx[0], idx[breaks + 1]]
    ends = np.r_[idx[breaks] + 1, idx[-1] + 1]
    for a, b in zip(starts, ends):
        seg = y[a:b]
        for j, sos in enumerate(sos_list):
            zi = sosfilt_zi(sos) * seg[0, j]
            out[a:b, j], _ = sosfilt(sos, seg[:, j], zi=zi)
    return out


class Grid:
    """Batch front end for a Recording; returns a dict of grid arrays."""

    def __init__(self, fs=100.0, cutoffs=None, max_gap_s=0.1, gravity_hz=0.8):
        self.fs, self.max_gap = float(fs), float(max_gap_s)
        self.cutoffs = dict(DEFAULT_CUTOFFS, **(cutoffs or {}))
        self.sos = design(self.fs, self.cutoffs)
        self.grav_sos = butter(2, gravity_hz, fs=self.fs, output="sos")

    def run(self, rec, t0=None, t1=None):
        lo, hi = rec.span
        t0 = lo if t0 is None else max(lo, t0)
        t1 = hi if t1 is None else min(hi, t1)
        grid = np.arange(math.ceil(t0 * self.fs), math.floor(t1 * self.fs) + 1) / self.fs
        X = []
        for hand in ("left", "right"):
            h = rec.hands[hand]
            X.append(_filter_segments(resample_hand(h.t, h.x, grid, self.max_gap), self.sos))
        X = np.concatenate(X, axis=1)          # (n, 32)
        return dict(t=grid, X=X, fs=self.fs, **physical(X, self.fs, self.grav_sos))


def physical(X, fs, grav_sos):
    """Physical quantities from the smoothed 32-D grid signal (see module doc)."""
    out = {}
    for k, hand in enumerate(("l", "r")):
        x = X[:, 16 * k:16 * (k + 1)]
        acc, gyr = x[:, ACC], x[:, GYR]
        out[f"omega_{hand}"] = np.linalg.norm(gyr, axis=1)
        flex = np.nanmean(x[:, FLEX], axis=1) if x.shape[0] else np.zeros(0)
        out[f"flex_{hand}"] = flex
        out[f"fsr_{hand}"] = np.nanmax(x[:, FSR], axis=1) if x.shape[0] else np.zeros(0)
        fr = np.full(len(flex), np.nan)
        fr[1:] = np.diff(flex) * fs
        out[f"flex_rate_{hand}"] = fr
        grav = _filter_segments(acc, [grav_sos] * 3)
        out[f"acc_dyn_{hand}"] = np.linalg.norm(acc - grav, axis=1)
        gnorm = np.linalg.norm(grav, axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[f"pitch_{hand}"] = np.degrees(np.arcsin(np.clip(grav[:, 0] / gnorm, -1, 1)))
            out[f"roll_{hand}"] = np.degrees(np.arctan2(grav[:, 1], grav[:, 2]))
    return out


class StreamingGrid:
    """Streaming equivalent of Grid for live use: push native samples per hand, pull grid rows when both hands
    have data beyond the grid time. Biquads in DF2T with steady-state initialisation after each restart."""

    def __init__(self, fs=100.0, cutoffs=None, max_gap_s=0.1, stale_s=0.25):
        self.fs, self.max_gap, self.stale = float(fs), float(max_gap_s), float(stale_s)
        self.sos = np.array(design(self.fs, dict(DEFAULT_CUTOFFS, **(cutoffs or {}))))   # (16, 1, 6)
        self.prev = {0: None, 1: None}      # last native (t, x) per hand
        self.pending = {0: [], 1: []}       # grid rows (tau, value or None) per hand awaiting the other hand
        self.next_tau = None
        self.z = {0: None, 1: None}         # filter state per hand (16, 2)
        self.last_t = {0: -math.inf, 1: -math.inf}

    def _filter(self, hand, v):
        sos = self.sos[:, 0, :]
        b0, b1, b2, a1, a2 = sos[:, 0], sos[:, 1], sos[:, 2], sos[:, 4], sos[:, 5]
        if v is None or not np.isfinite(v).all():
            self.z[hand] = None
            return None
        if self.z[hand] is None:
            zi = np.array([sosfilt_zi(s.reshape(1, 6))[0] for s in sos])   # (16, 2)
            self.z[hand] = zi * v[:, None]
        z = self.z[hand]
        y = b0 * v + z[:, 0]
        z0 = b1 * v - a1 * y + z[:, 1]
        z1 = b2 * v - a2 * y
        self.z[hand] = np.stack([z0, z1], axis=1)
        return y

    def push(self, hand, t, x):
        """hand 0 = left, 1 = right; native sample (t aligned host clock, x (16,)). Returns new grid rows
        [(tau, X32 or None)] that are complete for both hands."""
        prev = self.prev[hand]
        self.prev[hand] = (t, np.asarray(x, float))
        self.last_t[hand] = t
        if self.next_tau is None:
            self.next_tau = math.ceil(t * self.fs) / self.fs
        if prev is None:
            return self._emit()
        tp, xp = prev
        # every grid time in (tp, t] for this hand
        start = self.pending[hand][-1][0] + 1 / self.fs if self.pending[hand] else self.next_tau
        tau = start
        while tau <= t + 1e-9:
            if tau <= tp + 1e-12 and prev is not None and tau < tp - 1e-9:
                self.pending[hand].append((tau, None))
            elif t - tp > self.max_gap or t <= tp:
                self.pending[hand].append((tau, None))
            else:
                a = 0.0 if t == tp else (tau - tp) / (t - tp)
                self.pending[hand].append((tau, xp + a * (x - xp)))
            tau = round((tau + 1 / self.fs) * self.fs) / self.fs
        return self._emit()

    def _emit(self, now=None):
        rows = []
        while self.pending[0] and self.pending[1]:
            (ta, va), (tb, vb) = self.pending[0][0], self.pending[1][0]
            if abs(ta - tb) > 1e-6:          # align heads (a hand started later)
                (self.pending[0] if ta < tb else self.pending[1]).pop(0)
                continue
            self.pending[0].pop(0)
            self.pending[1].pop(0)
            ya, yb = self._filter(0, va), self._filter(1, vb)
            rows.append((ta, None if ya is None or yb is None else np.r_[ya, yb]))
            self.next_tau = ta + 1 / self.fs
        return rows

    def flush_stale(self, now):
        """If one hand is silent for > stale_s, emit its missing grid rows as gaps (live only)."""
        for h in (0, 1):
            other = 1 - h
            if self.pending[other] and now - self.last_t[h] > self.stale:
                while self.pending[other] and (not self.pending[h] or self.pending[h][-1][0] < self.pending[other][-1][0]):
                    tau = self.pending[other][len(self.pending[h])][0] if len(self.pending[h]) < len(self.pending[other]) else None
                    if tau is None:
                        break
                    self.pending[h].append((tau, None))
        return self._emit()
