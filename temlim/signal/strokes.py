"""Kinematic stroke segmentation (token boundaries), causal and online.

Tutting is a sequence of strokes: an accelerating-decelerating limb or finger movement ending in a stop ('hit'),
optionally followed by a hold. A stroke is delimited by minima of the combined movement speed

    s(t) = sqrt(|w_L|^2 + |w_R|^2 + k^2 (fdot_L^2 + fdot_R^2))              [rad/s]

where w is the angular velocity of each forearm (rad/s) and fdot the rate of the mean finger flex (1/s); k (rad)
converts a finger closure rate into an equivalent rotation rate so that fist closures (little wrist rotation) also
form strokes. s is smoothed by a causal 2nd-order Butterworth low-pass (cutoff fc) and segmented by a hysteresis
peak/valley detector with prominence p (a peak counts only if s rises p above the preceding valley and falls p
below the peak). This is the online analogue of zero-velocity-crossing segmentation of motion primitives
(Fod, Mataric & Jenkins 2002). Commit rule: a stroke ends at its valley, confirmed either when s rises p again
(next stroke starts) or when s stays below max(rest_level, stop_fraction * peak) for hold_s (stop + hold).
Stroke = [start valley, end valley]; holds between strokes belong to neither stroke.

All rules are causal, so the offline path (segment) and the live engine run the same state machine tick by tick
and emit the same strokes:
  onset    a stroke that follows a rest starts at the last tick at which s was at or below rest_level (the exit
           from rest, the mirror of the stop rule), when the rest went that low; otherwise at the minimum of the
           rest, as between two strokes.
  jitter   a rise whose peak stays below min_peak and then falls back by the prominence is rest jitter: no stroke,
           back to rest.
  timeout  a stroke still open max_dur after its start is closed: at its deepest minimum since the peak when the
           speed is falling (then the detector is at rest, so a noisy hold counts as stillness), at the current
           tick when the speed never fell by the prominence (continuous motion is cut every max_dur), and it is
           dropped as jitter when its peak never reached min_peak.
"""
from dataclasses import dataclass, field
import math

import numpy as np
from scipy.signal import butter, sosfilt_zi


@dataclass
class StrokeParams:
    k_flex: float = 4.0          # rad per unit flex: weight of the finger-closure rate
    fc: float = 4.0              # Hz, causal smoothing of s (selected vs the zero-phase reference, not vs labels)
    prominence: float = 0.6      # rad/s, hysteresis
    min_peak: float = 0.8        # rad/s, peaks below this are rest jitter
    stop_fraction: float = 0.25  # stop when s < stop_fraction * peak ...
    rest_level: float = 0.35     # ... or below this absolute level (rad/s)
    hold_s: float = 0.03         # ... for this long (label-free choice: experiments/label_free_tuning.py)
    min_dur: float = 0.12        # s, shorter strokes are dropped
    max_dur: float = 2.5         # s, a stroke still open after this is closed causally (see 'timeout' above)


@dataclass
class Stroke:
    start: float
    end: float
    peak_t: float
    peak: float
    commit_t: float              # grid time at which the stroke became known (online)
    reason: str                  # valley | stop | timeout | flush
    i0: int = 0                  # grid indices [i0, i1]
    i1: int = 0
    extra: dict = field(default_factory=dict)

    @property
    def duration(self):
        return self.end - self.start


class StrokeSegmenter:
    def __init__(self, fs, params=None):
        self.p = params or StrokeParams()
        self.fs = float(fs)
        self.sos = butter(2, self.p.fc, fs=self.fs, output="sos")[0]
        self.reset()

    def reset(self):
        self.z = None
        self.mode = "rest"           # rest -> rising -> falling -> (valley | stop) -> rising/rest
        self.vmin, self.tmin, self.imin = math.inf, None, None
        self.vmax, self.tmax = -math.inf, None
        self.start_t = self.start_i = None
        self.below_since = None
        self.t_rest = self.i_rest = None     # last tick at or below rest_level during the current rest
        self.last = None

    def _smooth(self, s):
        b0, b1, b2, _, a1, a2 = self.sos
        if self.z is None:
            self.z = sosfilt_zi(self.sos.reshape(1, 6))[0] * s
        y = b0 * s + self.z[0]
        self.z = np.array([b1 * s - a1 * y + self.z[1], b2 * s - a2 * y])
        return float(y)

    def step(self, i, t, s):
        """One grid tick (index i, time t, raw combined speed s or NaN). Returns a finished Stroke or None."""
        p = self.p
        if not math.isfinite(s):
            out = self._close(t, i, "flush") if self.mode == "falling" else None
            self.reset()
            return out
        y = self._smooth(s)
        self.last = (i, t, y)
        if self.mode == "rest":
            if y < self.vmin:
                self.vmin, self.tmin, self.imin = y, t, i
            if y <= p.rest_level:
                self.t_rest, self.i_rest = t, i
            if y > self.vmin + p.prominence and y >= p.min_peak * 0.5:
                if self.t_rest is not None and self.tmin is not None and self.t_rest >= self.tmin:
                    self._begin(self.t_rest, self.i_rest, t, y)      # onset = exit from rest
                else:
                    self._begin(self.tmin, self.imin, t, y)
            return None
        if self.mode == "rising":
            if y > self.vmax:
                self.vmax, self.tmax = y, t
            if self.vmax - y >= p.prominence:
                if self.vmax >= p.min_peak:
                    self.mode = "falling"
                    self.vmin, self.tmin, self.imin = y, t, i
                    self.below_since = None
                else:
                    self._to_rest(y, t, i)                 # jitter: a completed bump below min_peak
                return None
            if t - self.start_t >= p.max_dur - 1e-9:       # timeout while the speed has not fallen
                if self.vmax < p.min_peak:
                    self._to_rest(y, t, i)
                    return None
                out = self._close(t, i, "timeout", end=(t, i))
                self._begin(t, i, t, y)
                return out
            return None
        # falling: look for the valley that closes the stroke
        if y < self.vmin:
            self.vmin, self.tmin, self.imin = y, t, i
        thr = max(p.rest_level, p.stop_fraction * self.vmax)
        if y < thr:
            self.below_since = t if self.below_since is None else self.below_since
            if t - self.below_since >= p.hold_s - 1e-9:
                out = self._close(t, i, "stop")
                self._to_rest(y, t, i)
                return out
        else:
            self.below_since = None
        if y > self.vmin + p.prominence:
            out = self._close(t, i, "valley")
            self._begin(out.end if out else self.tmin, out.i1 if out else self.imin, t, y)
            return out
        if t - self.start_t >= p.max_dur - 1e-9:           # timeout while falling: end at the valley so far
            out = self._close(t, i, "timeout")
            self.mode = "rest"                             # vmin / tmin / imin stay the running minimum
            if y <= p.rest_level:
                self.t_rest, self.i_rest = t, i
            elif self.vmin <= p.rest_level:
                self.t_rest, self.i_rest = self.tmin, self.imin
            else:
                self.t_rest = self.i_rest = None
            return out
        return None

    def _begin(self, t_start, i_start, t, y):
        self.mode = "rising"
        self.start_t, self.start_i = t_start, i_start
        self.vmax, self.tmax = y, t

    def _to_rest(self, y, t, i):
        self.mode = "rest"
        self.start_t = self.start_i = None
        self.vmin, self.tmin, self.imin = y, t, i
        self.t_rest, self.i_rest = (t, i) if y <= self.p.rest_level else (None, None)

    def _close(self, t, i, reason, end=None):
        if self.start_t is None:
            return None
        if end is not None:
            end_t, end_i = end
        else:
            end_t, end_i = (self.tmin, self.imin) if self.tmin is not None else (t, i)
        st = Stroke(self.start_t, end_t, self.tmax, self.vmax, t, reason, self.start_i, end_i)
        self.start_t = self.start_i = None
        if st.duration < self.p.min_dur:
            return None
        return st


def combined_speed(g, k_flex):
    """s(t) from a front-end grid dict (rad/s)."""
    fr = np.nan_to_num(g["flex_rate_l"]) ** 2 + np.nan_to_num(g["flex_rate_r"]) ** 2
    s = np.sqrt(g["omega_l"] ** 2 + g["omega_r"] ** 2 + k_flex ** 2 * fr)
    return s


def segment(g, params=None):
    """Run the online segmenter over a whole grid. Offline path = live path: the same state machine, tick by tick;
    the only extra is the flush of a stroke cut by the end of the data."""
    params = params or StrokeParams()
    seg = StrokeSegmenter(g["fs"], params)
    s = combined_speed(g, params.k_flex)
    t = g["t"]
    strokes = []
    for i in range(len(t)):
        st = seg.step(i, t[i], s[i])
        if st is not None:
            strokes.append(st)
    if seg.mode == "falling":
        st = seg._close(t[-1], len(t) - 1, "flush")
        if st is not None:
            strokes.append(st)
    return strokes


def reference_segment(g, params=None):
    """Offline (non-causal) reference: zero-phase smoothing + scipy find_peaks prominence; used only to measure the
    online segmenter's boundary latency and count agreement."""
    from scipy.signal import find_peaks, sosfiltfilt
    params = params or StrokeParams()
    s = combined_speed(g, params.k_flex)
    s = np.where(np.isfinite(s), s, 0.0)
    y = sosfiltfilt(butter(2, params.fc, fs=g["fs"], output="sos"), s)
    pk, _ = find_peaks(y, prominence=params.prominence, height=params.min_peak, distance=max(1, int(0.15 * g["fs"])))
    vals = [int(np.argmin(y[a:b]) + a) for a, b in zip(pk[:-1], pk[1:])]
    return pk, np.array(vals, int), y
