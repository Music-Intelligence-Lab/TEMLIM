"""Read-only loader for exported glove recordings (CSV written by the glove capture software, one file per hand,
native 125 Hz).

Clock model. Each hand has its own device microsecond clock. A sample's host arrival time is
    t_host = a * t_dev + b + L,  L >= 0 the transport latency.
The lower envelope of (t_host - t_dev) is the latency floor; we fit its drift (a, b) with a line through the 2nd
percentile of 20 equal blocks. The aligned time t = a * t_dev + b places both hands on the host clock (the clock of
the ground-truth structure files) with the latency floor removed; L is kept as a per-sample transport latency.
"""
from dataclasses import dataclass, field
import json

import numpy as np
import pandas as pd

from ..paths import recording_dir

CHANNELS = ["ax", "ay", "az", "gx", "gy", "gz"] + [f"flex{i}" for i in range(5)] + [f"fsr{i}" for i in range(5)]
HANDS = ("left", "right")


@dataclass
class HandStream:
    t: np.ndarray            # (n,) aligned host-clock time, s
    x: np.ndarray            # (n, 16) acc m/s^2, gyro rad/s, flex [0,1], fsr [0,1]; NaN = invalid
    latency: np.ndarray      # (n,) host arrival - aligned time, s (transport latency above its floor)
    seq: np.ndarray          # (n,) device frame sequence
    drift_ppm: float = 0.0


@dataclass
class Recording:
    session: str
    hands: dict = field(default_factory=dict)      # "left"/"right" -> HandStream
    meta: dict = field(default_factory=dict)

    @property
    def span(self):
        lo = max(h.t[0] for h in self.hands.values())
        hi = min(h.t[-1] for h in self.hands.values())
        return float(lo), float(hi)


def _align(dev_s, host_s, blocks=20, q=2.0):
    r = host_s - dev_s
    edges = np.linspace(0, len(r), blocks + 1).astype(int)
    xs, ys = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        if b - a < 50:
            continue
        seg = r[a:b]
        thr = np.percentile(seg, q)
        sel = np.flatnonzero(seg <= thr)
        xs.append(np.median(dev_s[a:b][sel]))
        ys.append(np.median(seg[sel]))
    if len(xs) >= 2:
        slope, icpt = np.polyfit(xs, ys, 1)
    else:
        slope, icpt = 0.0, float(np.percentile(r, q))
    floor = icpt + slope * dev_s
    t = dev_s + floor
    lat = host_s - t
    lat -= min(0.0, float(np.percentile(lat, 0.5)))
    return t, np.maximum(lat, 0.0), slope * 1e6


def load_hand(path):
    cols = ["device_unwrapped_us", "host_time_s", "seq", "imu_valid", "clock_valid"] + CHANNELS + \
           [f"valid_{c}" for c in CHANNELS[6:]]
    d = pd.read_csv(path, usecols=lambda c: c in cols)
    d = d[d["clock_valid"] == 1] if "clock_valid" in d else d
    dev = d["device_unwrapped_us"].to_numpy(float) / 1e6
    host = d["host_time_s"].to_numpy(float)
    order = np.argsort(dev, kind="stable")
    dev, host, d = dev[order], host[order], d.iloc[order]
    keep = np.r_[True, np.diff(dev) > 0]
    dev, host, d = dev[keep], host[keep], d[keep]
    x = d[CHANNELS].to_numpy(float)
    if "imu_valid" in d:
        x[d["imu_valid"].to_numpy() != 1, :6] = np.nan
    for j, c in enumerate(CHANNELS[6:], start=6):
        v = f"valid_{c}"
        if v in d:
            x[d[v].to_numpy() != 1, j] = np.nan
    t, lat, ppm = _align(dev, host)
    return HandStream(t=t, x=x, latency=lat, seq=d["seq"].to_numpy(), drift_ppm=float(ppm))


def load_recording(session):
    folder = recording_dir(session)
    name = folder.name.replace("Live_", "") if folder.name.startswith("Live_") else folder.name
    rec = Recording(session=name)
    for hand in HANDS:
        files = sorted(folder.glob(f"session_*_{hand}.csv"))
        if not files:
            raise FileNotFoundError(f"{folder}: no {hand} CSV")
        rec.hands[hand] = load_hand(files[0])
    meta = folder / "session_metadata.json"
    if meta.exists():
        m = json.loads(meta.read_text(encoding="utf-8"))
        rec.meta = {k: m.get(k) for k in ("session_id", "status", "created_at")}
    return rec


def transport_latency_summary(rec):
    """Per-hand transport latency above the floor (s): percentiles; used by the latency study."""
    out = {}
    for hand, h in rec.hands.items():
        lat = h.latency
        out[hand] = {f"p{q}": float(np.percentile(lat, q)) for q in (50, 90, 95, 99)}
        out[hand]["max"] = float(lat.max())
        out[hand]["drift_ppm"] = h.drift_ppm
        out[hand]["rate_hz"] = float(1 / np.median(np.diff(h.t)))
        out[hand]["frames_lost"] = int(np.sum(np.clip(np.diff(h.seq) - 1, 0, None)))
    return out
