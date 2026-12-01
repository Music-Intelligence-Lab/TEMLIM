"""Engine side of the demo dashboard (no Qt). A take runs in its own process, so drawing never delays the engine or
the MIDI scheduler (one interpreter lock per process).

  worker(cfg, conn)   child process: Session + Tap, streams increments to the UI every 40 ms, stops on "stop"
  Tap                 read-only taps on the running engine (wrapped instance methods, after the engine code)
  Mirror              UI process: the same data as the Tap, rebuilt from the increments

Messages child -> UI: ("start", info) ("data", increment) ("end", result) ("error", text). UI -> child: "stop".
"""
from dataclasses import asdict
import threading
import time
import traceback

import numpy as np

NAUX = 5          # s smoothed (segmenter), held s (time since the last stroke ended, at rest), CC 11, CC 74, CC 16


class Tap:
    """Read-only taps on a Session's engine. Installed before session.start(); runs in the engine thread.

    rows     ring buffer of grid rows: time, the 32 smoothed channels, the NAUX auxiliary values
    strokes  committed strokes with their letter record (append only)
    chords   the music engine log (append only); marks: stillness events (cadence, modulation, home, release)
    letters  snapshot of the vocabulary: letter centre in a fixed 2-D projection, count, tentative, chord slot
    """

    def __init__(self, session, keep_s=30.0):
        e = session.engine
        self.session, self.e = session, e
        self.lock = threading.Lock()
        self.n = int(keep_s * e.fs)
        self.T = np.full(self.n, np.nan)
        self.X = np.full((self.n, 32), np.nan)
        self.A = np.full((self.n, NAUX), np.nan)
        self.w = 0
        self.t0 = None
        self.strokes, self.chords, self.marks, self.accents, self.events = [], [], [], [], []
        self.letters = []
        self.proj = None
        self.p = e.music.p
        self.home_key = e.music.key.name()
        self._music, self._mi, self._sounding = None, 0, False
        self._vocab_dirty = True
        self._row0, self._stroke0, self._event0 = e._row, e._stroke, e.on_event
        e._row, e._stroke, e.on_event = self._row, self._stroke, self._event
        if e.sched is not None:
            self._sched0 = e.sched.schedule
            e.sched.schedule = self._schedule
            self._panic0 = e.sched.panic
            e.sched.panic = self._panic

    # ---------------------------------------------------------------- engine thread
    def _row(self, tau, X):
        self._row0(tau, X)                      # the engine row, MIDI included, runs first and unchanged
        e = self.e
        ok = X is not None
        last = e.seg.last
        ys = last[2] if ok and last is not None and abs(last[1] - tau) < 1e-6 else np.nan
        held = tau - e.last_stroke_end if ok and e.seg.mode == "rest" and e.last_stroke_end is not None else 0.0
        m = e.music
        cc = m.cc_state
        with self.lock:
            j = self.w % self.n
            self.T[j] = tau
            self.X[j] = X if ok else np.nan
            self.A[j] = (ys, held, cc.get(self.p.cc_expression, np.nan), cc.get(self.p.cc_brightness, np.nan),
                         cc.get(self.p.cc_instrument, np.nan))
            self.w += 1
        if self.t0 is None:
            self.t0 = tau
        if m is not self._music:                # a fresh-space Teach take replaces the music engine after its fit
            self._music, self._mi, self._sounding = m, 0, bool(m.sounding)
        log = m.log
        while self._mi < len(log):
            self._chord(log[self._mi])
            self._mi += 1
        snd = bool(m.sounding)
        if self._sounding and not snd and e.mode != "record":
            self.marks.append(dict(t=tau, kind="release", text="release"))
        self._sounding = snd
        if self._vocab_dirty:
            self._vocab_dirty = False
            self._snapshot()

    def _chord(self, c):
        slot = getattr(c, "slot", None)
        change = bool(c.notes) and c.kind in ("letter", "cadence", "modulation")
        self.chords.append(dict(t=c.t, kind=c.kind, letter=c.letter, degree=c.degree, roman=c.roman, chord=c.chord,
                                inv=c.inversion, key=c.key, conf=c.conf, slot=slot, change=change))
        if c.kind == "cadence":
            self.marks.append(dict(t=c.t, kind="cadence", text="cadence → tonic"))
        elif c.kind == "modulation" and not c.notes:
            self.marks.append(dict(t=c.t, kind="modulation", text=f"{c.roman}: → {c.key}", key=c.key))
        elif c.kind == "home":
            self.marks.append(dict(t=c.t, kind="home", text=f"home {c.key}", key=c.key))

    def _stroke(self, st, actions):
        e = self.e
        sess = e.session
        n0 = len(sess.records) if sess is not None else 0
        nb = len(e.bootstrap)
        self._stroke0(st, actions)
        rec = sess.records[-1] if sess is not None and e.session is sess and len(sess.records) > n0 else None
        y = None if rec is None or rec.get("y") is None else np.asarray(rec["y"], float)
        if y is not None and self.proj is None:
            self._ensure_proj(sess.vocab, len(y))
        self.strokes.append(dict(start=st.start, end=st.end, peak_t=st.peak_t, peak=st.peak, commit_t=st.commit_t,
                                 reason=st.reason, letter=None if rec is None else int(rec["id"]),
                                 conf=None if rec is None else float(rec["conf"]),
                                 tentative=bool(rec.get("tentative")) if rec else False,
                                 new=bool(rec.get("new")) if rec else False, bootstrap=len(e.bootstrap) > nb,
                                 xy=None if y is None or self.proj is None else (y - self.proj[0]) @ self.proj[1]))
        self._vocab_dirty = True

    def _event(self, kind, payload):
        self._event0(kind, payload)
        if kind != "stroke":
            self.events.append(dict(t=self.e.t_last_row, kind=kind,
                                    id=payload.get("id") if isinstance(payload, dict) else None))

    def _schedule(self, actions):
        self._sched0(actions)
        for a in actions:
            if a[1] == "on" and a[2] == self.p.accent_ch:
                self.accents.append((a[0], a[4]))

    def rest_cc(self):
        """The control values of the rest pose: no dynamic acceleration, no tilt, fingertips open (as mapped by
        MusicEngine.controls)."""
        from ..music.engine import _lin
        p = self.p
        return {p.cc_expression: _lin(0.0, p.acc_lo, p.acc_hi, 20, 127),
                p.cc_brightness: _lin(0.0, p.tilt_lo, p.tilt_hi, 10, 127), p.cc_instrument: 0}

    def _panic(self):
        """End of the take (scheduler close, after its thread stopped): notes off, then the controls go back to their
        rest values, so mapped DAW parameters do not stay where the take left them."""
        self._panic0()
        out = self.e.sched.out
        if out is not None:
            for cc, v in self.rest_cc().items():
                try:
                    out.short(0xB0 | (self.p.pad_ch - 1), cc, v)
                except Exception:
                    pass

    def _ensure_proj(self, vocab, d):
        """Fixed 2-D projection for the take: the two principal directions of the letter centres (count weighted)
        when the vocabulary starts with >= 3 letters, else the first two embedding (PCA) axes."""
        means = vocab.means() if vocab.letters else {}
        if len(means) >= 3:
            M = np.array([means[L.id] for L in vocab.letters])
            w = np.array([max(float(L.n), 1.0) for L in vocab.letters])
            c = (w[:, None] * M).sum(0) / w.sum()
            _, _, vt = np.linalg.svd((M - c) * np.sqrt(w)[:, None], full_matrices=False)
            P = vt[:2].T
            P = P * np.sign(P[np.argmax(np.abs(P), axis=0), [0, 1]])     # deterministic signs
        else:
            c, P = np.zeros(d), np.eye(d)[:, :2]
        self.proj = (c, P)

    def _snapshot(self):
        e = self.e
        sess = e.session
        if sess is None or not sess.vocab.letters:
            return
        v, m = sess.vocab, e.music
        if self.proj is None:
            self._ensure_proj(v, v.d)
        c, P = self.proj
        means = v.means()
        out = []
        for L in v.letters:
            s = m.slot.get(L.id)
            out.append(dict(id=L.id, xy=(means[L.id] - c) @ P, n=float(L.n), tentative=bool(L.tentative),
                            roman=s.roman(m.key) if s is not None else None, chord=s.name(m.key) if s is not None else None,
                            degree=s.degree if s is not None else None, slot=s.code if s is not None else None))
        self.letters = out


class Mirror:
    """UI-process copy of a Tap: ring buffer of rows and the append-only lists, from the worker's increments."""

    def __init__(self, info, keep_s=90.0):
        from ..music.engine import MusicParams
        self.fs = info["fs"]
        self.n = int(keep_s * self.fs)
        self.T = np.full(self.n, np.nan)
        self.X = np.full((self.n, 32), np.nan)
        self.A = np.full((self.n, NAUX), np.nan)
        self.w = 0
        self.t0 = None
        self.strokes, self.chords, self.marks, self.accents, self.events = [], [], [], [], []
        self.letters = []
        self.home_key = info["home_key"]
        self.p = MusicParams(**info["music"])
        self.info = info
        self.state = dict(phase="calibrating", strokes=0, k=0, letter=None, conf=None, key=info["home_key"])
        self.link, self.calib = None, ("off", "")

    def apply(self, d):
        T, X, A = d["rows"]
        m = len(T)
        if m:
            idx = (self.w + np.arange(m)) % self.n
            self.T[idx], self.X[idx], self.A[idx] = T, X, A
            self.w += m
        for name in ("strokes", "chords", "marks", "accents", "events"):
            getattr(self, name).extend(d[name])
        if d["letters"] is not None:
            self.letters = d["letters"]
        if self.t0 is None:
            self.t0 = d["t0"]
        self.state, self.link, self.calib = d["state"], d["link"], d["calib"]

    def window(self, seconds):
        """The last `seconds` of rows: (global index of the first row, T, X, A), copies."""
        m = min(int(seconds * self.fs) + 2, self.w, self.n)
        idx = np.arange(self.w - m, self.w) % self.n
        return self.w - m, self.T[idx], self.X[idx], self.A[idx]


def worker(cfg, conn):
    """Child process: one take. cfg: dict(mode, model_path, replay, speed, midi, label, fresh_encoder,
    calibrate_gyro, discard)."""
    from .. import freeze
    from ..library import Library
    from ..session import Session
    from ..signal.strokes import StrokeParams
    try:
        s = Session(cfg["mode"], cfg["model_path"], source="replay" if cfg["replay"] else "gloves", replay=cfg["replay"],
                    midi=cfg["midi"], speed=cfg["speed"], label=cfg["label"], log=lambda m: None,
                    teach_from_scratch=cfg["fresh_encoder"], bootstrap_strokes=freeze.BOOTSTRAP_STROKES,
                    calibrate_gyro=cfg["calibrate_gyro"])
        tap = Tap(s)
        s.start()
    except Exception as exc:
        traceback.print_exc()
        conn.send(("error", f"{type(exc).__name__}: {exc}"))
        return
    e = s.engine
    sp = e.seg.p if e.seg is not None else StrokeParams()
    conn.send(("start", dict(folder=str(s.folder), midi_mode=s.midi_mode, fs=e.fs, home_key=tap.home_key,
                             music=asdict(tap.p), rest_level=sp.rest_level, min_peak=sp.min_peak,
                             as_frozen=bool(s.freeze.get("as_frozen")), method_id=s.freeze.get("id"))))
    sent = dict(w=0, strokes=0, chords=0, marks=0, accents=0, events=0)
    letters_sent = None

    def increment():
        nonlocal letters_sent
        with tap.lock:
            w = tap.w
            a = max(sent["w"], w - tap.n)
            idx = np.arange(a, w) % tap.n
            rows = (tap.T[idx], tap.X[idx], tap.A[idx])
        sent["w"] = w
        d = dict(rows=rows, t0=tap.t0)
        for name in ("strokes", "chords", "marks", "accents", "events"):
            lst = getattr(tap, name)
            n = len(lst)
            d[name] = lst[sent[name]:n]
            sent[name] = n
        L = tap.letters
        d["letters"] = L if L is not letters_sent else None
        letters_sent = L
        st = e.state
        d["state"] = dict(phase=st["phase"], strokes=st["strokes"], k=st["k"], letter=st["letter"], conf=st["conf"],
                          key=e.music.key.name())
        d["link"] = s.link.status() if s.link is not None else None
        d["calib"] = s.link.calibration_state() if s.link is not None else ("off", "")
        return d

    finished = False
    while True:
        stop = conn.poll(0.04) and conn.recv() == "stop"
        try:
            conn.send(("data", increment()))
        except (BrokenPipeError, EOFError, OSError):
            stop = True                         # the UI is gone: finish the take anyway
        if stop or s.error:
            break
        if s.source_kind != "gloves" and not any(t.is_alive() for t in s.threads):
            finished = True
            break
    try:
        conn.send(("data", increment()))
    except (BrokenPipeError, EOFError, OSError):
        pass
    try:
        folder, summ = s.stop()
        if cfg["discard"]:
            folder = Library().discard(folder)
        res = dict(folder=str(folder), summary=summ, finished=finished, error=s.error)
    except Exception as exc:
        traceback.print_exc()
        res = dict(folder=str(s.folder), summary={}, finished=finished, error=f"stop failed: {exc}")
    try:
        conn.send(("end", res))
    except (BrokenPipeError, EOFError, OSError):
        pass
