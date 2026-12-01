"""Session controller: one take in one mode, from gloves or a replay, with music and a take log.

The four workflows of the tool:
  record   Record             no letters, no music (dance to your own music); kept takes are training material
  teach    Teach              letters start empty and grow during the take, on the saved movement space of a model or
                              on a fresh space fitted on the first strokes of the take; the result can be saved as a
                              model
  perform  Perform            a trained model, letters fixed (assignment only)
  adapt    Perform + learn    a trained model that keeps learning (new letters can be born, letters refine)
Offline action (not a take): train a model from kept takes (train_model).
After any take the performer decides: Keep (library/takes, optionally used for training) or Discard (library/trash).
"""
from collections import deque
import math
import queue
import threading
import time

import numpy as np

from . import freeze
from .library import Library
from .live.engine import Engine, TakeLog
from .live.latency import stage_samples, stage_summary
from .model.letters import LetterModel
from .music.engine import MusicParams, make_music
from .music.placement import model_slots, placement_meta
from .music.midi import MidiScheduler

MODES = {
    "record": dict(title="Record", letters=None, music=False,
                   help="Capture a performance without sound from the system (e.g. dancing to your own music). "
                        "Keep it afterwards if it was good; kept takes can train a model."),
    "teach": dict(title="Teach", letters="fresh", music=True,
                  help="Teach repeated movements on an existing movement space, or fit a fresh space from the first 96 strokes. "
                       "Save the vocabulary as a model at the end if you like it."),
    "perform": dict(title="Perform", letters="frozen", music=True,
                    help="Play with a trained model. The learned letters stay fixed; finger position and key still shape the chords."),
    "adapt": dict(title="Perform + learn", letters="adaptive", music=True,
                  help="Play with a trained model that keeps learning: new movements can add letters during the "
                       "take."),
}


class Session:
    def __init__(self, mode, model_path=None, source="gloves", replay=None, midi="dry-run", speed=1.0, label="",
                 library=None, music_params=None, log=print, rate_hz=100, port="loopMIDI", teach_from_scratch=False,
                 bootstrap_strokes=freeze.BOOTSTRAP_STROKES, calibrate_gyro=False):
        self.calibrate_gyro = calibrate_gyro
        if mode not in MODES:
            raise ValueError(f"mode must be one of {list(MODES)}")
        self.mode, self.source_kind, self.replay, self.speed = mode, source, replay, float(speed)
        self.lib = library or Library()
        self.log_fn = log
        self.model = None
        if teach_from_scratch and mode != 'teach':
            raise ValueError('A fresh movement space can only be fitted in Teach mode')
        if MODES[mode]["letters"] is not None and not teach_from_scratch:
            if model_path is None:
                raise ValueError(f"mode '{mode}' needs a trained model")
            self.model = LetterModel.load(model_path)
            if MODES[mode]["letters"] in ("frozen", "adaptive") and self.model.vocab is None:
                raise ValueError("this model has an embedding but no trained letters; use 'teach'")
        self.model_path = model_path
        self.folder = self.lib.new_take(mode, label)
        self.take = TakeLog(self.folder)
        self.q = queue.Queue(maxsize=200000)
        self.stop_flag = threading.Event()
        self.error = None
        self.finished = None
        self.queue_drops = 0
        self.t_first = None
        self.wall0 = None
        self.events = deque(maxlen=200)
        self.strokes = deque(maxlen=400)
        self.midi_mode = midi if (source == "gloves" or self.speed > 0) else "offline"
        if not MODES[mode]['music']:
            self.midi_mode = 'offline'  # Recording to external music must not require a MIDI port.
        try:
            sched_cls = MidiScheduler
            if self.midi_mode == "coremidi":           # macOS: same scheduler, CoreMIDI virtual source "TEMLIM"
                from .music.midi_mac import MidiScheduler as sched_cls
            self.sched = sched_cls(self.midi_mode, to_wall=self._to_wall, port=port,
                                   realtime=self.midi_mode != "offline")
        except Exception as exc:
            self.take.close(dict(error=f'MIDI initialization failed: {exc}', strokes=0))
            raise
        self.music_params = music_params or MusicParams()
        trained = self.model is not None and MODES[mode]["letters"] in ("frozen", "adaptive")
        self.engine = Engine(self.model, MODES[mode]["letters"] or "record",
                             music=make_music(self.music_params, self.model, trained),
                             scheduler=self.sched if MODES[mode]["music"] else None, log=self.take,
                             on_event=self._on_event, bootstrap_strokes=bootstrap_strokes if teach_from_scratch else 0,
                             to_wall=self._to_wall if (source == "gloves" or self.speed > 0) else None)
        self.replay_late_excluded = 0
        self.freeze = freeze.stamp()
        self.link = None
        self.rate_hz = rate_hz
        self.threads = []
        self.started = None
        self.ended = None
        self.lib.write_meta(self.folder, mode=mode, title=MODES[mode]["title"], model=str(model_path) if model_path else None,
                            source=source if source == "gloves" else f"replay:{replay}", label=label,
                            fresh_encoder=bool(teach_from_scratch), midi=self.midi_mode, freeze=self.freeze,
                            music=self._music_setting())

    def _music_setting(self):
        return dict(slots={str(k): s.code for k, s in self.engine.music.slot.items()} or None)

    # ---------------------------------------------------------------- clocks
    def _to_wall(self, t):
        if self.source_kind == "gloves":
            return t                                 # aligned glove time is on the perf_counter clock
        if self.t_first is None:
            return time.perf_counter()
        return self.wall0 + (t - self.t_first) / max(self.speed, 1e-9)

    # ---------------------------------------------------------------- lifecycle
    def start(self):
        src = None
        if self.source_kind != 'gloves':
            from pathlib import Path
            from .live.sources import ReplaySource
            try:
                src = ReplaySource(take=Path(self.replay)) if Path(str(self.replay)).is_dir() else ReplaySource(session=self.replay)
            except Exception:
                self.sched.close()
                self.take.close(dict(error='Could not open replay', strokes=0))
                raise
        if src is not None:
            self.replay_late_excluded = src.late_excluded
        self.started = time.time()
        worker = threading.Thread(target=self._guarded_work, daemon=True, name="mt-engine")
        worker.start()
        self.threads.append(worker)
        if self.source_kind == "gloves":
            from .live.ble import GloveLink
            self.link = GloveLink(self._on_sample, rate_hz=self.rate_hz, cache_path=self.lib.ble_cache,
                                  log=lambda m: self._note("ble", m), calibrate=self.calibrate_gyro)
            self.link.start()
        else:
            self.duration_hint = src.duration

            def run():
                self.wall0 = time.perf_counter()
                self.t_first = src.items[0][0] if src.items else 0.0
                try:
                    src.run(lambda h, t, x, host: self._on_sample(h, t, x, host, False), speed=self.speed,
                            stop=self.stop_flag.is_set)
                except Exception as exc:
                    self.error = f'Replay failed: {type(exc).__name__}: {exc}'
                    self.stop_flag.set()
                finally:
                    while not self.error:
                        try:
                            self.q.put(None, timeout=0.1)
                            break
                        except queue.Full:
                            continue
            th = threading.Thread(target=run, daemon=True, name="mt-replay")
            th.start()
            self.threads.append(th)
        return self

    def _on_sample(self, hand, t, x, host, late=False):
        self.take.native(hand, t, x, host, late)
        if late:
            return                                   # resent samples: log only (the real-time grid has moved on)
        try:
            self.q.put_nowait((hand, t, x))
        except queue.Full:
            self.queue_drops += 1
            self.events.append(("overflow", time.time()))

    def _guarded_work(self):
        try:
            self._work()
        except Exception as exc:
            self.error = f'Processing failed: {type(exc).__name__}: {exc}'
            self._note('error', self.error)
            self.stop_flag.set()
        finally:
            self.ended = time.time()

    def _work(self):
        last_flush = time.perf_counter()
        while True:
            try:
                item = self.q.get(timeout=0.01)
            except queue.Empty:
                item = False
            if item is None:
                break
            if item:
                self.engine.push(*item)
            if self.source_kind == "gloves" and time.perf_counter() - last_flush > 0.05:
                last_flush = time.perf_counter()
                self.engine.flush(time.perf_counter())
            if self.stop_flag.is_set() and self.q.empty():
                break
        self.ended = time.time()

    def stop(self):
        self.stop_flag.set()
        if self.link is not None:
            self.link.stop()
        try:
            self.q.put_nowait(None)
        except queue.Full:
            pass
        for th in self.threads:
            th.join(timeout=10)
        if any(th.is_alive() for th in self.threads):
            raise RuntimeError('Session worker did not stop; take remains in inbox, not finalized')
        self.sched.close()
        return self.finish()

    def wait(self):
        for th in self.threads:
            th.join()
        self.sched.close()
        return self.finish()

    def finish(self):
        if self.finished is not None:
            return self.finished
        summ = self.summary()
        e = self.engine
        chords = [dict(t=c.t, kind=c.kind, letter=c.letter, degree=c.degree, roman=c.roman, chord=c.chord,
                       inversion=c.inversion, key=c.key, notes=list(c.notes), conf=c.conf,
                       **({"slot": c.slot, "root": c.root} if hasattr(c, "slot") else {})) for c in e.music.log]
        self.lib.write_meta(self.folder, music=self._music_setting())      # slots as finally placed in this take
        corrected = e.session.corrected_labels() if e.session is not None else None
        self.take.close(summ, chords=chords, midi=self.sched.log_array(), dropped=self.sched.dropped,
                        corrected=corrected)
        self.finished = self.folder, summ
        return self.finished

    # ---------------------------------------------------------------- results
    def summary(self):
        e = self.engine
        lat = np.array(self.sched.lateness_ms) if self.sched.lateness_ms else np.zeros(0)
        rows = np.array(e.timing["row_compute_ms"]) if e.timing["row_compute_ms"] else np.zeros(0)
        strokes = np.array(e.timing["stroke_compute_ms"]) if e.timing["stroke_compute_ms"] else np.zeros(0)
        voc = e.session.vocab.snapshot() if e.session is not None else None
        S = self.take.strokes
        stages = stage_summary(stage_samples(
            [[x["start"], x["end"]] for x in S],
            [[x["peak_t"], x["peak"], x["commit_t"], x["closure"], x["compute_ms"], -1, np.nan] for x in S],
            [x["reason"] for x in S], [x["decision_ms"] for x in S], self.sched.log_array(),
            {name: np.array(self.take.raw[h]).reshape(-1, 19) for h, name in enumerate(("left", "right"))}))
        kinds = {}
        for c in e.music.log:
            kinds[c.kind] = kinds.get(c.kind, 0) + 1
        out = dict(mode=self.mode, model=str(self.model_path) if self.model_path else None,
                   source=self.source_kind if self.source_kind == "gloves" else f"replay:{self.replay}",
                   speed=self.speed, realtime=self.midi_mode != "offline" or self.source_kind == "gloves",
                   freeze=self.freeze, latency_ms=stages, music_events=kinds, music_setting=self._music_setting(),
                   calib_speed_max=e.state.get("calib_speed_max"), encoder_fit_ms=e.fit_ms,
                   replay_late_excluded=self.replay_late_excluded,
                   stroke_reasons={r: sum(x["reason"] == r for x in S) for r in sorted({x["reason"] for x in S})},
                   error=self.error, queue_drops=self.queue_drops, invalid_grid_rows=e.state['invalid_rows'],
                   training_end=e.training_end, bootstrap_strokes=len(e.bootstrap),
                   strokes=e.state["strokes"], letters=voc, chords=sum(1 for c in e.music.log if c.kind == "letter"),
                   modulations=sum(1 for c in e.music.log if c.kind == "modulation"),
                   duration_s=(e.t_last_row - e.t_first_row) if e.t_first_row is not None else 0.0,
                   wall_s=(self.ended or time.time()) - (self.started or time.time()),
                   midi=dict(mode=self.midi_mode, counts=dict(self.sched.counts),
                             lateness_ms=_pct(lat)),
                   compute_ms=dict(row=_pct(rows), stroke=_pct(strokes)),
                   link=self.link.status() if self.link else None)
        return out

    def save_vocabulary_as_model(self, name):
        """After teach/adapt: the take's vocabulary on the model's embedding becomes a new model."""
        if self.engine.session is None:
            raise ValueError("no vocabulary in this mode")
        import copy
        m = copy.deepcopy(self.engine.model)
        v = copy.deepcopy(self.engine.session.vocab)
        v.frozen = False
        v.letters = [L for L in v.letters if not L.tentative]
        if not v.letters:
            raise ValueError('No confirmed letters yet; teach repeated movements before saving')
        alive = {L.id for L in v.letters}
        v.bigram = {k: c for k, c in v.bigram.items() if all(i in alive for i in k)}
        m.vocab = v
        m.meta['placement'] = placement_meta({k: s for k, s in self.engine.music.slot.items() if k in alive},
                                             self.music_params)
        m.meta.update(k=len(v.letters), source_take=self.folder.name, freeze=self.freeze)
        return self.lib.save_model(m, name, dict(kind="vocabulary from take", take=self.folder.name,
                                                 base_model=str(self.model_path) if self.model_path else None))

    # ---------------------------------------------------------------- UI status
    def _on_event(self, kind, payload):
        if kind == "stroke":
            self.strokes.append(payload)
        else:
            self.events.append((kind, payload))

    def _note(self, kind, msg):
        self.events.append((kind, msg))
        self.log_fn(msg)

    def status(self):
        e = self.engine
        return dict(mode=self.mode, phase=e.state["phase"], strokes=e.state["strokes"], k=e.state["k"],
                    error=self.error,
                    letter=e.state["letter"], conf=e.state["conf"], chord=e.state["chord"], key=e.state["key"],
                    rows=list(e.rows)[-500:], recent=list(self.strokes)[-40:],
                    link=self.link.status() if self.link else None,
                    progress=None if self.source_kind == "gloves" else (
                        (e.buf_t[-1] - self.t_first) / max(getattr(self, "duration_hint", 1.0), 1e-9)
                        if e.buf_t and self.t_first is not None else 0.0),
                    music=e.music.status())


def _pct(a):
    if not len(a):
        return None
    return dict(p50=float(np.percentile(a, 50)), p95=float(np.percentile(a, 95)), p99=float(np.percentile(a, 99)),
                max=float(np.max(a)), n=int(len(a)))


def train_model(library, take_folders=None, sessions=None, name="model", log=print, base_model=None, seed=0,
                music_params=None):
    """Offline training from kept takes and/or exported recordings (sessions). Returns the model path."""
    from .pipeline import session_strokes
    data = []
    for f in take_folders or []:
        data.append(library.take_strokes(f))
    for s in sessions or []:
        data.append(session_strokes(s))
    if not data:
        raise ValueError("no training material selected")
    n = sum(len(d["T"]) for d in data)
    log(f"[train] {len(data)} takes, {n} strokes")
    m = LetterModel.load(base_model) if base_model is not None else LetterModel()
    m.fit(data, seed=seed, frozen_embedding=base_model is not None)
    m.meta["freeze"] = freeze.stamp()
    music_params = music_params or MusicParams()
    m.meta["placement"] = placement_meta(model_slots(m, music_params), music_params)
    log(f"[train] {m.meta}")
    return library.save_model(m, name, dict(kind="trained", takes=[str(f) for f in take_folders or []],
                                            sessions=list(sessions or []), frozen_encoder=str(base_model) if base_model else None))
