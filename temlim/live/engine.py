"""Real-time engine (one code path for gloves and replays).

  native samples (per hand, aligned clock) -> StreamingGrid (100 Hz, causal) -> per row:
      physical quantities (|omega|, flex, flex rate, FSR, dynamic acceleration, tilt from rest)
      accent lane         sharp stop of the angular speed  -> accent note           (latency ~ one grid row)
      chord lane          committed stroke -> descriptor -> letter -> chord
      stillness lane      cadence / modulation / home / release
      control lane        CC 11 / 74 / 16 from physical quantities (50 Hz)
  -> MidiScheduler (winmm | dry-run | offline) and a take log.

Timing stamps for latency (all in the take log): every stroke records its end (valley) time, its commit time (grid
time at which the segmenter closed it) and, in real time, decision_ms = host time at which the letter and chord
were decided minus the commit time on the host clock (transport above its floor + grid pairing + queue + compute).
The MIDI scheduler adds, per message, lateness = send time - action time on the host clock (midi.npz).
"""
from collections import deque
import json
import math
import time

import numpy as np
from scipy.signal import butter, sosfilt_zi

from ..music.engine import make_music
from ..signal.descriptors import describe
from ..signal.frontend import StreamingGrid
from ..signal.strokes import StrokeSegmenter


class Biquad:
    def __init__(self, sos, n):
        self.sos, self.n, self.z = sos, n, None

    def step(self, x):
        b0, b1, b2, _, a1, a2 = self.sos
        if self.z is None:
            self.z = np.outer(sosfilt_zi(self.sos.reshape(1, 6))[0], x)
        y = b0 * x + self.z[0]
        self.z = np.array([b1 * x - a1 * y + self.z[1], b2 * x - a2 * y])
        return y

    def reset(self):
        self.z = None


class HitDetector:
    """Sharp stop: raw max-hand angular speed falls below drop * recent peak within window_s, peak >= min_peak."""

    def __init__(self, min_peak=3.0, drop=0.45, window_s=0.15, refractory_s=0.2):
        self.min_peak, self.drop, self.win, self.refr = min_peak, drop, window_s, refractory_s
        self.hist = deque()
        self.last = -math.inf

    def step(self, t, w):
        self.hist.append((t, w))
        while self.hist and t - self.hist[0][0] > self.win:
            self.hist.popleft()
        tp, pk = max(self.hist, key=lambda x: x[1])
        if pk >= self.min_peak and w <= self.drop * pk and t - self.last >= self.refr and tp < t:
            self.last = t
            self.hist.clear()
            return (pk - w) / max(t - tp, 1e-3) / 10.0          # deceleration / 10, rad/s^2 scaled
        return None


class Engine:
    def __init__(self, letter_model=None, mode="frozen", music=None, scheduler=None, fs=None, log=None,
                 stroke_params=None, n_points=8, calib_s=2.0, on_event=None, bootstrap_strokes=0, to_wall=None):
        fs = letter_model.cfg.fs if fs is None and letter_model is not None else (100.0 if fs is None else fs)
        if letter_model is not None and fs != letter_model.cfg.fs:
            raise ValueError('Engine grid rate must match the trained model')
        self.bootstrap_strokes = int(bootstrap_strokes)
        self.bootstrap = []
        self.bootstrap_closure = []
        self.training_end = None
        self.fit_ms = None                 # duration of the in-take encoder fit (fresh encoder teaching)
        self.to_wall = to_wall             # grid time -> host perf_counter (real-time runs only), for decision_ms
        if bootstrap_strokes and bootstrap_strokes < 18:
            raise ValueError('Fresh encoder teaching requires at least 18 bootstrap strokes')
        if bootstrap_strokes:
            import sklearn.mixture  # noqa: F401  (loaded now: the first import costs seconds and would stall the fit)
        self.model = letter_model
        self.mode = mode
        self.session = letter_model.session(mode) if letter_model is not None and mode != "record" else None
        self.music = music if music is not None else make_music()
        self.sched = scheduler
        self.fs = fs
        sp = stroke_params or (letter_model.cfg.stroke if letter_model is not None else None)
        self.n_points = letter_model.cfg.n_points if letter_model is not None else n_points
        self.grid = StreamingGrid(fs=fs)
        self.seg = StrokeSegmenter(fs, sp)
        self.k_flex = self.seg.p.k_flex
        self.grav = [Biquad(butter(2, 0.8, fs=fs, output="sos")[0], 3) for _ in range(2)]
        self.rest_grav = None
        self.calib = []                    # gravity samples during the initial still period
        self.calib_s = calib_s
        self.hits = HitDetector()
        self.buf_t = deque(maxlen=int(4 * fs))
        self.buf_x = deque(maxlen=int(4 * fs))
        self.i = 0
        self.t_first_row = self.t_last_row = None
        self.prev_flex = [None, None]
        self.last_stroke_end = None
        self.ctrl_every = max(1, int(round(fs / 50)))
        self.log = log                     # TakeLog or None
        self.on_event = on_event or (lambda kind, payload: None)
        self.state = dict(letter=None, conf=None, chord="-", key=self.music.key.name(), strokes=0, k=0, invalid_rows=0,
                          calib_speed_max=None, phase="calibrating" if mode != "record" else "recording")
        self.calib_smax = 0.0              # largest combined speed during the rest-pose estimate (should be ~0)
        self.rows = deque(maxlen=int(10 * fs))       # recent rows for the UI: (t, omega_l, omega_r, acc, flex, fsr)
        self.timing = dict(stroke_compute_ms=[], row_compute_ms=[])

    # ---------------------------------------------------------------- input
    def push(self, hand, t, x, wall=None):
        """hand 0/1, aligned time t (s), x (16,) native sample."""
        for tau, X in self.grid.push(hand, t, x):
            self._row(tau, X)

    def flush(self, now):
        for tau, X in self.grid.flush_stale(now):
            self._row(tau, X)

    # ---------------------------------------------------------------- per grid row
    def _row(self, tau, X):
        c0 = time.perf_counter()
        i = self.i
        self.i += 1
        if X is None:
            self.state['invalid_rows'] += 1
            st = self.seg.step(i, tau, float("nan"))    # a data gap closes an open stroke at its valley (flush)
            if st is not None:                          # same as the offline path: the cut stroke is kept
                actions = []
                self._stroke(st, actions)
                if actions and self.sched is not None:
                    self.sched.schedule(actions)
                    if self.log:
                        self.log.actions(actions)
            for g in self.grav:
                g.reset()
            self.prev_flex = [None, None]
            self.hits.hist.clear()
            self.buf_t.clear()
            self.buf_x.clear()
            return
        self.buf_t.append(tau)
        self.buf_x.append(X)
        if self.t_first_row is None:
            self.t_first_row = tau
        self.t_last_row = tau
        omegas, flexes, rates, fsrs, accd, tilts = [], [], [], [], [], []
        for k in range(2):
            x = X[16 * k:16 * (k + 1)]
            omegas.append(float(np.linalg.norm(x[3:6])))
            f = float(np.mean(x[6:11]))
            flexes.append(f)
            rates.append(0.0 if self.prev_flex[k] is None else (f - self.prev_flex[k]) * self.fs)
            self.prev_flex[k] = f
            fsrs.append(float(np.max(x[11:16])))
            g = self.grav[k].step(x[0:3])
            accd.append(float(np.linalg.norm(x[0:3] - g)))
            tilts.append(g)
        s = math.sqrt(omegas[0] ** 2 + omegas[1] ** 2 + self.k_flex ** 2 * (rates[0] ** 2 + rates[1] ** 2))
        # calibration of the rest pose (first calib_s of data; the performer holds still)
        if self.rest_grav is None:
            self.calib.append(np.concatenate(tilts))
            self.calib_smax = max(self.calib_smax, s)
            if len(self.calib) >= self.calib_s * self.fs:
                c = np.mean(self.calib, axis=0)
                self.rest_grav = (c[:3] / np.linalg.norm(c[:3]), c[3:] / np.linalg.norm(c[3:]))
                if self.state["phase"] == "calibrating":
                    self.state["phase"] = "ready"
                self.state["calib_speed_max"] = float(self.calib_smax)
                self.on_event("calibrated", dict(t=tau, speed_max=float(self.calib_smax)))
                if self.log:
                    self.log.event("calibrated", t=tau, speed_max=float(self.calib_smax))
        tilt = float("nan")
        if self.rest_grav is not None:
            ang = []
            for k in range(2):
                g = tilts[k] / max(np.linalg.norm(tilts[k]), 1e-6)
                ang.append(math.degrees(math.acos(max(-1.0, min(1.0, float(g @ self.rest_grav[k]))))))
            tilt = float(np.mean(ang))
        actions = []
        # fast hit lane
        h = self.hits.step(tau, max(omegas))
        if h is not None and self.mode != "record" and self.state["phase"] == "playing":
            actions += self.music.hit(tau, h)
            if self.log:
                self.log.event("hit", t=tau, strength=h)
        # stroke lane
        st = self.seg.step(i, tau, s)
        if st is not None:
            self._stroke(st, actions)
        # stillness lane
        if self.seg.mode == "rest" and self.last_stroke_end is not None and self.mode != "record":
            actions += self.music.stillness(tau, tau - self.last_stroke_end)
        # controls at 50 Hz
        if i % self.ctrl_every == 0:
            self.rows.append((tau, omegas[0], omegas[1], max(accd), float(np.mean(flexes)), max(fsrs), s, tilt))
            if self.mode != "record" and self.state["phase"] in ("ready", "playing", "teaching"):
                actions += self.music.controls(tau, max(accd), tilt if math.isfinite(tilt) else 0.0, max(fsrs))
            if self.log:
                self.log.row(tau, X, s, omegas, accd, flexes, fsrs, tilt, self.state.get("letter"), self.state.get("conf"))
        if actions and self.sched is not None:
            self.sched.schedule(actions)
            if self.log:
                self.log.actions(actions)
        self.timing["row_compute_ms"].append((time.perf_counter() - c0) * 1000)

    def _stroke(self, st, actions):
        c0 = time.perf_counter()
        decision_ms = (c0 - self.to_wall(st.commit_t)) * 1000 if self.to_wall is not None else float("nan")
        bt = np.array(self.buf_t)
        bx = np.array(self.buf_x)
        j0 = int(np.searchsorted(bt, st.start - 1e-9))
        j1 = int(np.searchsorted(bt, st.end + 1e-9)) - 1
        self.last_stroke_end = st.end
        self.state["strokes"] += 1
        if j1 - j0 < 2:
            return
        traj = describe(bx, bt, j0, j1, self.n_points)
        closure = float(np.mean(np.r_[bx[j1, 6:11], bx[j1, 22:27]]))
        rec = None
        if self.model is None and self.bootstrap_strokes:
            self.bootstrap.append(traj)
            self.bootstrap_closure.append(closure)
            self.state['phase'] = f'learning movement space {len(self.bootstrap)}/{self.bootstrap_strokes}'
            if len(self.bootstrap) == self.bootstrap_strokes:
                from ..model.letters import LetterModel
                from ..pipeline import L1Config
                data = dict(T=np.array(self.bootstrap), closure=np.array(self.bootstrap_closure, float))
                f0 = time.perf_counter()
                self.model = LetterModel(L1Config(fs=self.fs, stroke=self.seg.p, n_points=self.n_points)).fit([data])
                self.fit_ms = (time.perf_counter() - f0) * 1000
                self.session = self.model.session('adaptive')
                self.music = make_music(self.music.p, self.model, True)     # chords for the letters just fitted
                self.training_end = st.commit_t
                self.state.update(phase='teaching', k=len(self.session.vocab.letters))
                self.on_event('encoder_fitted', dict(t=st.commit_t, strokes=len(self.bootstrap), fit_ms=self.fit_ms))
                if self.log:
                    self.log.event('encoder_fitted', t=st.commit_t, strokes=len(self.bootstrap), fit_ms=self.fit_ms,
                                   dims=self.model.meta.get('dims'), k=len(self.session.vocab.letters))
            # Bootstrap strokes are training material, never reported as prospective predictions.
            if self.log:
                self.log.stroke(st, traj, None, closure, (time.perf_counter() - c0) * 1000, decision_ms,
                                bootstrap=True)
            return
        if self.session is not None and self.state["phase"] != "calibrating":
            rec = self.session.step(traj)
            self.state.update(letter=rec["id"], conf=rec["conf"], k=len(self.session.vocab.letters))
            if self.state["phase"] in ("ready", "teaching"):
                self.state["phase"] = "playing"
            peak_omega = max(float(np.linalg.norm(bx[j0:j1+1, 3:6], axis=1).max()),
                             float(np.linalg.norm(bx[j0:j1+1, 19:22], axis=1).max()))
            actions += self.music.letter(st.commit_t, rec, closure=closure, peak_omega=peak_omega,
                                          context=self.session.vocab.bigram)
            cur = self.music.log[-1] if self.music.log else None
            self.state.update(chord=cur.chord if cur else "-", key=self.music.key.name())
            for e in rec.get("events", []):
                self.on_event(e["kind"], e)
                if self.log:
                    self.log.event(e['kind'], **{k: v for k, v in e.items() if k != 'kind'})
        ms = (time.perf_counter() - c0) * 1000
        self.timing["stroke_compute_ms"].append(ms)
        if self.log:
            self.log.stroke(st, traj, rec, closure, ms, decision_ms)
        self.on_event("stroke", dict(start=st.start, end=st.end, letter=None if rec is None else rec["id"],
                                     conf=None if rec is None else rec["conf"],
                                     tentative=None if rec is None else rec.get("tentative")))


class TakeLog:
    """Everything needed to review, replay, keep (library), retrain from or evaluate a take.

    raw.npz      native samples per hand [t aligned, host arrival, x16, late flag]
    ticks.npz    50 Hz rows of physical quantities with the current letter and confidence
    strokes.npz  per committed stroke: T (trajectory descriptor), times [start, end], meta [peak_t, peak, commit_t, closure,
                 compute_ms, letter (-1 none), conf], reason, tentative (-1 none), p_new, decision_ms, bootstrap,
                 corrected (letter after expiry corrections, -1 none)
    chords.json  the music engine log (one entry per harmonic decision)
    midi.npz     sent MIDI messages [action time, lateness ms, kind, channel, data1, data2] + dropped stale note-ons
    events.jsonl hits, vocabulary births / confirmations / expiries, calibration, encoder fit
    music.mid    the take as a Standard MIDI File; summary.json: counts, timing, link statistics
    """

    def __init__(self, folder):
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)
        self.raw = {0: [], 1: []}
        self.rows_t, self.rows = [], []
        self.strokes = []
        self.events = open(folder / "events.jsonl", "w", encoding="utf-8")
        self.n_actions = 0
        self.action_log = []

    def native(self, hand, t, x, host, late=False):
        self.raw[hand].append(np.r_[t, host, x, int(late)])

    def row(self, t, X, s, omegas, accd, flexes, fsrs, tilt, letter, conf):
        self.rows.append([t, s, omegas[0], omegas[1], accd[0], accd[1], flexes[0], flexes[1], fsrs[0], fsrs[1],
                          tilt, -1 if letter is None else letter, np.nan if conf is None else conf])

    def stroke(self, st, traj, rec, closure, ms, decision_ms=float("nan"), bootstrap=False):
        self.strokes.append(dict(start=st.start, end=st.end, peak_t=st.peak_t, peak=st.peak, commit_t=st.commit_t,
                                 reason=st.reason, closure=closure, compute_ms=ms, decision_ms=decision_ms,
                                 bootstrap=bootstrap,
                                 letter=None if rec is None else rec["id"], conf=None if rec is None else rec["conf"],
                                 tentative=None if rec is None else rec.get("tentative"),
                                 p_new=None if rec is None else rec.get("p_new"), traj=traj))

    def event(self, kind, **kw):
        self.events.write(json.dumps(dict(kind=kind, **{k: (float(v) if isinstance(v, (np.floating,)) else v)
                                                          for k, v in kw.items()})) + "\n")

    def actions(self, acts):
        self.n_actions += len(acts)
        self.action_log.extend(acts)

    def close(self, summary, chords=None, midi=None, dropped=None, corrected=None):
        """corrected: letters after expiry corrections, one per labelled stroke in order (LetterSession)."""
        self.events.close()
        np.savez_compressed(self.folder / "raw.npz", left=np.array(self.raw[0]).reshape(-1, 19),
                            right=np.array(self.raw[1]).reshape(-1, 19), format_version=np.array(2))
        np.savez_compressed(self.folder / "ticks.npz", rows=np.array(self.rows, float),
                            columns=np.array(["t", "s", "omega_l", "omega_r", "acc_l", "acc_r", "flex_l", "flex_r",
                                              "fsr_l", "fsr_r", "tilt", "letter", "conf"]))
        if self.strokes:
            S = self.strokes
            corr = np.full(len(S), -1, int)
            lab = np.flatnonzero([x["letter"] is not None for x in S])
            if corrected is not None and len(corrected) == len(lab):
                corr[lab] = np.asarray(corrected, int)
            else:
                corr[lab] = [S[i]["letter"] for i in lab]
            np.savez_compressed(self.folder / "strokes.npz",
                                T=np.array([x["traj"] for x in S]),
                                times=np.array([[x["start"], x["end"]] for x in S]),
                                meta=np.array([[x["peak_t"], x["peak"], x["commit_t"], x["closure"], x["compute_ms"],
                                                -1 if x["letter"] is None else x["letter"],
                                                np.nan if x["conf"] is None else x["conf"]] for x in S]),
                                reason=np.array([x["reason"] for x in S]),
                                tentative=np.array([-1 if x["tentative"] is None else int(x["tentative"]) for x in S]),
                                p_new=np.array([np.nan if x["p_new"] is None else x["p_new"] for x in S], float),
                                decision_ms=np.array([x["decision_ms"] for x in S], float),
                                bootstrap=np.array([x["bootstrap"] for x in S], bool),
                                corrected=corr)
        if chords is not None:
            (self.folder / "chords.json").write_text(json.dumps(chords, default=float), encoding="utf-8")
        if midi is not None:
            d = np.array([[t, late, a[2], a[3], a[4] if len(a) > 4 else 0] for t, late, a in (dropped or [])], float)
            np.savez_compressed(self.folder / "midi.npz", sent=np.asarray(midi, float).reshape(-1, 6),
                                dropped_stale=d.reshape(-1, 5),
                                columns=np.array(["t", "late_ms", "kind(0 on,1 off,2 cc)", "channel", "data1", "data2"]))
        if self.action_log:
            from ..music.midi import write_smf
            write_smf(self.folder / "music.mid", self.action_log)
        (self.folder / "summary.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")
