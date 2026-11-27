"""Sample sources for the engine: recordings / library takes replayed as if live (in arrival order, optionally in
real time), and the live BLE gloves (motion_tokens.live.ble)."""
import time

import numpy as np

from ..data.recordings import load_recording


class ReplaySource:
    """Yields (hand, aligned t, x16, host arrival) in host-arrival order. speed: 1.0 real time, 0 = max speed."""

    def __init__(self, session=None, take=None, t0=None, t1=None):
        if take is not None:
            with np.load(take / "raw.npz") as a:
                arrs = {0: a["left"], 1: a["right"]}
            items = []
            for h, arr in arrs.items():
                for row in arr:
                    items.append((row[1], h, row[0], row[2:18]))
        else:
            rec = load_recording(session)
            items = []
            for h, name in enumerate(("left", "right")):
                hs = rec.hands[name]
                host = hs.t + hs.latency
                for k in range(len(hs.t)):
                    items.append((host[k], h, hs.t[k], hs.x[k]))
        items.sort(key=lambda r: r[0])
        monotonic, last = [], [-np.inf, -np.inf]
        self.late_excluded = 0
        for row in items:
            if row[2] <= last[row[1]]:
                self.late_excluded += 1
            else:
                last[row[1]] = row[2]
                monotonic.append(row)
        items = monotonic
        if self.late_excluded:
            print(f'[replay] excluded {self.late_excluded} late/duplicate samples from real-time replay; raw log retained')
        if t0 is not None or t1 is not None:
            lo = -np.inf if t0 is None else t0
            hi = np.inf if t1 is None else t1
            items = [r for r in items if lo <= r[2] <= hi]
        self.items = items
        self.duration = items[-1][0] - items[0][0] if items else 0.0

    def run(self, sink, speed=0.0, stop=None, progress=None):
        """sink(hand, t, x, host). Real time: host arrival times are honoured relative to the first sample."""
        if not self.items:
            return
        h0 = self.items[0][0]
        w0 = time.perf_counter()
        last_p = 0
        for n, (host, hand, t, x) in enumerate(self.items):
            if stop is not None and stop():
                break
            if speed > 0:
                due = w0 + (host - h0) / speed
                d = due - time.perf_counter()
                while d > 0.002:
                    if stop is not None and stop():
                        return
                    time.sleep(min(d - 0.001, 0.05))
                    d = due - time.perf_counter()
            sink(hand, t, x, host)
            if progress and n - last_p > 2000:
                last_p = n
                progress(host - h0, self.duration)

    def clock_offset(self):
        """Constant mapping: wall = perf_counter at start + (t - first host) for real-time replay."""
        return self.items[0][0] if self.items else 0.0
