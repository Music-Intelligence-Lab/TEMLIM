"""MIDI output without third-party packages: WinMM (ctypes) to a virtual port (loopMIDI) on Windows, a dry-run
logger, a timed scheduler thread, and a Standard MIDI File writer for offline listening of replays.

Every sent message is time-stamped (perf_counter) so the host MIDI jitter (sent - due) is measured.
"""
from collections import Counter, deque
import ctypes
import heapq
import struct
import threading
import time


class WinMMOut:
    def __init__(self, port_substring="loopMIDI"):
        self.winmm = ctypes.WinDLL("winmm.dll")
        self.handle = ctypes.c_void_p()
        names = []
        caps = ctypes.create_string_buffer(84)
        index = None
        for i in range(self.winmm.midiOutGetNumDevs()):
            if self.winmm.midiOutGetDevCapsA(i, caps, len(caps)) == 0:
                name = caps.raw[8:40].split(b"\0")[0].decode(errors="replace")
                names.append(name)
                if index is None and port_substring.lower() in name.lower():
                    index = i
        if index is None:
            raise ConnectionError(f"MIDI port containing '{port_substring}' not found; available: {names}")
        if self.winmm.midiOutOpen(ctypes.byref(self.handle), index, 0, 0, 0) != 0:
            raise ConnectionError("midiOutOpen failed")
        self.name = names[index]

    def short(self, status, d1, d2):
        r = self.winmm.midiOutShortMsg(self.handle, status | (d1 << 8) | (d2 << 16))
        if r:
            raise RuntimeError(f"midiOutShortMsg failed: {r}")

    def close(self):
        try:
            self.winmm.midiOutReset(self.handle)
            self.winmm.midiOutClose(self.handle)
        except Exception:
            pass


def encode(action):
    """(t, 'on'|'off'|'cc', ch, a[, b]) -> (status, d1, d2); channels 1..16."""
    kind, ch = action[1], int(action[2]) - 1
    if kind == "on":
        return 0x90 | ch, int(action[3]) & 0x7F, max(1, min(127, int(action[4])))
    if kind == "off":
        return 0x80 | ch, int(action[3]) & 0x7F, 0
    if kind == "cc":
        return 0xB0 | ch, int(action[3]) & 0x7F, max(0, min(127, int(action[4])))
    raise ValueError(kind)


class MidiScheduler:
    """Sends actions at their due time. clock(t) maps action time to perf_counter seconds.
    mode: 'winmm' | 'dry-run'. In 'dry-run' and 'offline' modes nothing is opened; all actions are logged."""

    def __init__(self, mode="dry-run", to_wall=None, port="loopMIDI", realtime=True, stale_s=0.25):
        self.mode, self.to_wall, self.realtime, self.stale = mode, to_wall or (lambda t: t), realtime, stale_s
        self.out = WinMMOut(port) if mode == "winmm" else None
        self.heap, self.seq = [], 0
        self.cv = threading.Condition()
        self.stop_flag = False
        self.closed = False
        self.log = []                          # (action time, sent wall or None, action, lateness ms or None)
        self.dropped = []                      # (action time, lateness ms, action): stale note-ons that were not sent
        self.lateness_ms = deque(maxlen=200000)
        self.counts = Counter()
        self.on_notes = set()
        self.thread = None
        if realtime and mode != "offline":
            self.thread = threading.Thread(target=self._run, daemon=True, name="mt-midi")
            self.thread.start()

    def schedule(self, actions):
        if self.closed:
            raise RuntimeError("MIDI scheduler is closed")
        if not actions:
            return
        if not self.realtime or self.mode == "offline":
            for a in actions:
                self.log.append((a[0], None, a, None))
                self.counts[a[1]] += 1
            return
        with self.cv:
            for a in actions:
                heapq.heappush(self.heap, (a[0], self.seq, a))
                self.seq += 1
            self.cv.notify()

    def _run(self):
        while True:
            with self.cv:
                while not self.heap and not self.stop_flag:
                    self.cv.wait(0.05)
                if self.stop_flag and not self.heap:
                    return
                due, _, a = self.heap[0]
                wall = self.to_wall(due)
                now = time.perf_counter()
                if wall > now + 0.0005:
                    self.cv.wait(min(wall - now, 0.005))
                    continue
                heapq.heappop(self.heap)
            late = (time.perf_counter() - wall) * 1000
            if a[1] == "on" and late > self.stale * 1000:
                self.counts["stale_dropped"] += 1
                self.dropped.append((due, late, a))
                continue
            self._send(a)
            self.lateness_ms.append(late)
            self.log.append((due, time.perf_counter(), a, late))

    def log_array(self):
        """Sent messages as an (n, 6) float array [action time s, lateness ms (NaN offline), kind (0 on, 1 off,
        2 cc), channel, data1, data2] for the take log; lateness = send time - wall time of the action time."""
        import numpy as np
        code = {"on": 0, "off": 1, "cc": 2}
        rows = [[due, float("nan") if late is None else late, code[a[1]], a[2], a[3], a[4] if len(a) > 4 else 0]
                for due, _, a, late in list(self.log)]
        return np.array(rows, float).reshape(-1, 6)

    def _send(self, a):
        self.counts[a[1]] += 1
        if a[1] == "on":
            self.on_notes.add((a[2], a[3]))
        elif a[1] == "off":
            self.on_notes.discard((a[2], a[3]))
        if self.out is not None:
            self.out.short(*encode(a))

    def panic(self):
        for ch, n in list(self.on_notes):
            self._send((0, "off", ch, n))
        if self.out is not None:
            for ch in range(16):
                self.out.short(0xB0 | ch, 123, 0)

    def close(self):
        with self.cv:
            if self.closed:
                return
            self.closed = True
            self.stop_flag = True
            self.counts['cancelled_on_close'] += len(self.heap)
            self.heap.clear()  # Future events must not outlive the output device.
            self.cv.notify()
        if self.thread:
            self.thread.join(timeout=2)
        self.panic()
        if self.out:
            self.out.close()


def write_smf(path, actions, tempo_bpm=120, ppq=480):
    """Standard MIDI File (format 0) from timed actions (seconds)."""
    us_per_q = int(60e6 / tempo_bpm)
    ev = sorted((a for a in actions), key=lambda a: (a[0], 0 if a[1] == "off" else 1))
    t0 = ev[0][0] if ev else 0.0
    data = bytearray(b"\x00\xff\x51\x03" + us_per_q.to_bytes(3, "big"))
    last = 0
    for a in ev:
        tick = int(round((a[0] - t0) * ppq * tempo_bpm / 60))
        delta = max(0, tick - last)
        last = max(last, tick)
        data += _vlq(delta) + bytes(encode(a))
    data += b"\x00\xff\x2f\x00"
    with open(path, "wb") as f:
        f.write(b"MThd" + struct.pack(">IHHH", 6, 0, 1, ppq))
        f.write(b"MTrk" + struct.pack(">I", len(data)) + data)


def _vlq(n):
    out = [n & 0x7F]
    n >>= 7
    while n:
        out.append(0x80 | (n & 0x7F))
        n >>= 7
    return bytes(reversed(out))
