"""Evaluation backbone: any recording (development recording or library take) through the real-time engine.

An 'item' is a development recording name ("P01") or a take folder. run_item replays its native samples, in arrival
order and at maximum speed, through the same Engine that runs live, in one of the instrument's modes, and returns
everything the evaluation needs. Replays are deterministic: the same item, model and mode give the same output.

Modes (recording workflow names -> engine):
  record        no letters, no music (descriptors only; training material)
  perform       trained letters, fixed                         (frozen)
  adapt         trained letters that keep learning             (adaptive)
  teach         empty vocabulary on the trained movement space (fresh)
  teach_fresh   movement space fitted on the first strokes of the take, then letters (fresh encoder)
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from .. import freeze
from ..live.engine import Engine
from ..live.sources import ReplaySource
from ..model.letters import LetterModel
from ..music.engine import MusicParams, make_music
from ..music.midi import MidiScheduler
from ..pipeline import L1Config

ENGINE_MODE = dict(record="record", perform="frozen", adapt="adaptive", teach="fresh", teach_fresh="fresh")
MODE_LABEL = dict(record="Record", perform="Perform", adapt="Perform + learn", teach="Teach (saved space)",
                  teach_fresh="Teach (fresh space)")
LETTER_MODES = ("perform", "adapt", "teach", "teach_fresh")


class MemLog:
    """In-memory stand-in for the take log."""

    def __init__(self):
        self.strokes, self.events, self.acts, self.n_rows = [], [], [], 0

    def stroke(self, st, traj, rec, closure, ms, decision_ms=float("nan"), bootstrap=False):
        self.strokes.append(dict(st=st, T=traj, rec=rec, closure=closure, ms=ms, bootstrap=bootstrap))

    def row(self, *a):
        self.n_rows += 1

    def event(self, kind, **kw):
        self.events.append(dict(kind=kind, **kw))

    def actions(self, acts):
        self.acts.extend(acts)


def is_take(item):
    return Path(str(item)).is_dir()


def item_name(item):
    return Path(str(item)).name if is_take(item) else str(item)


def source(item):
    return ReplaySource(take=Path(str(item))) if is_take(item) else ReplaySource(session=str(item))


def run_item(item, model=None, mode="record", music_params=None, bootstrap_strokes=None):
    """Replay one item in one mode. Returns a dict of arrays / lists (see the keys below)."""
    if mode not in ENGINE_MODE:
        raise ValueError(mode)
    boot = (bootstrap_strokes or freeze.BOOTSTRAP_STROKES) if mode == "teach_fresh" else 0
    if mode in ("perform", "adapt", "teach") and model is None:
        raise ValueError(f"mode {mode} needs a model")
    m = None if mode in ("record", "teach_fresh") else model
    log = MemLog()
    sched = MidiScheduler("offline", realtime=False)
    mp = music_params or MusicParams()
    eng = Engine(m, ENGINE_MODE[mode], music=make_music(mp, m, m is not None and mode in ("perform", "adapt")),
                 scheduler=sched if mode != "record" else None, log=log, bootstrap_strokes=boot)
    src = source(item)
    src.run(lambda h, t, x, host: eng.push(h, t, x))
    S = log.strokes
    lab = np.array([-1 if s["rec"] is None else s["rec"]["id"] for s in S], int)
    labelled = lab >= 0
    corr = lab.copy()
    if eng.session is not None and labelled.any():
        c = eng.session.corrected_labels()
        if len(c) == int(labelled.sum()):
            corr[labelled] = c
    ev = eng.session.vocab.events if eng.session is not None else []
    out = dict(
        item=item_name(item), mode=mode,
        times=np.array([[s["st"].start, s["st"].end] for s in S], float).reshape(-1, 2),
        commit=np.array([s["st"].commit_t for s in S], float),
        peak=np.array([s["st"].peak for s in S], float),
        reason=np.array([s["st"].reason for s in S]),
        T=np.array([s["T"] for s in S]),
        closure=np.array([s["closure"] for s in S], float),
        compute_ms=np.array([s["ms"] for s in S], float),
        bootstrap=np.array([s["bootstrap"] for s in S], bool),
        raw=lab, corrected=corr,
        conf=np.array([np.nan if s["rec"] is None else s["rec"]["conf"] for s in S], float),
        tentative=np.array([-1 if s["rec"] is None else int(bool(s["rec"].get("tentative"))) for s in S], int),
        p_new=np.array([np.nan if s["rec"] is None else s["rec"].get("p_new", np.nan) for s in S], float),
        chords=[dict(t=c.t, kind=c.kind, letter=c.letter, degree=c.degree, roman=c.roman, chord=c.chord,
                     inversion=c.inversion, key=c.key, notes=list(c.notes), conf=c.conf,
                     **({"slot": c.slot, "root": c.root} if hasattr(c, "slot") else {})) for c in eng.music.log],
        slots={k: s.code for k, s in eng.music.slot.items()},
        actions=[a for (_, _, a, _) in sched.log],
        hits=np.array([e["t"] for e in log.events if e["kind"] == "hit"], float),
        births=np.array([e["stroke"] for e in ev if e["kind"] == "birth"], int),
        expiries=np.array([e["stroke"] for e in ev if e["kind"] == "expire"], int),
        k_final=len(eng.session.vocab.letters) if eng.session is not None else 0,
        k_trained=len(m.vocab.letters) if m is not None and m.vocab is not None and mode in ("perform", "adapt") else 0,
        training_end=eng.training_end, fit_ms=eng.fit_ms, invalid_rows=eng.state["invalid_rows"],
        calib_speed_max=eng.state.get("calib_speed_max"),
        row_ms=np.array(eng.timing["row_compute_ms"], float),
        duration=float(eng.t_last_row - eng.t_first_row) if eng.t_first_row is not None else 0.0,
        t0=eng.t_first_row, late_excluded=src.late_excluded,
        model_dims=(eng.model.meta.get("dims") if eng.model is not None else None),
    )
    return out


def k_curve(run):
    """Vocabulary size after each labelled stroke (trained letters included)."""
    n = int((run["raw"] >= 0).sum())
    k = np.full(n, run["k_trained"], int)
    for b in run["births"]:
        k[int(b):] += 1
    for e in run["expiries"]:
        k[int(e):] -= 1
    return k


# ---------------------------------------------------------------------------------------------------- descriptors
def _fingerprint(item):
    p = Path(str(item))
    if p.is_dir():
        f = p / "raw.npz"
        st = f.stat()
        return f"take:{p.name}:{st.st_size}:{int(st.st_mtime)}"
    return f"session:{item}"


def item_strokes(item, cache_dir=None):
    """Stroke descriptors of an item through the live path (record-mode replay), cached. dict(T, times, commit, ...).
    A 'P' array in a cache file is not read."""
    key = hashlib.sha1((_fingerprint(item) + L1Config().key()).encode()).hexdigest()[:12]
    path = None if cache_dir is None else Path(cache_dir) / f"live_strokes_{item_name(item)}_{key}.npz"
    if path is not None and path.exists():
        with np.load(path, allow_pickle=False) as a:
            if "closure" in a.files:                     # a cache without the closure array is rebuilt
                return {k: a[k] for k in a.files if k != "P"}
    r = run_item(item, None, "record")
    out = dict(T=r["T"], times=r["times"], commit=r["commit"], reason=r["reason"], peak=r["peak"], closure=r["closure"])
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **out)
    return out


def train(items, seed=0, cfg=None, cache_dir=None, model_cache=None):
    """Letter model from the items' strokes (label-free). model_cache: folder for <hash>.npz reuse."""
    cfg = cfg or L1Config()
    names = sorted(item_name(i) for i in items)
    path = None
    if model_cache is not None:
        h = hashlib.sha1(json.dumps([names, seed, freeze.fingerprint()["id"],
                                     [_fingerprint(i) for i in sorted(items, key=item_name)]]).encode()).hexdigest()[:12]
        path = Path(model_cache) / f"model_{h}.npz"
        if path.exists() and cfg == L1Config():
            return LetterModel.load(path)
    data = [item_strokes(i, cache_dir) for i in sorted(items, key=item_name)]
    m = LetterModel(cfg).fit([dict(T=d["T"], closure=d.get("closure")) for d in data], seed=seed)
    m.meta.update(train_items=names, freeze=freeze.stamp())
    if path is not None and cfg == L1Config():
        path.parent.mkdir(parents=True, exist_ok=True)
        m.save(path)
    return m
