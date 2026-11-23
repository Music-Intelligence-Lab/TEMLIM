"""Method fingerprint: one identifier for the method, checked on every take, model and result.

The fingerprint covers (a) the source files that define what the instrument computes, from the native samples to
the MIDI messages, and (b) every default parameter of that chain. It is written once to FREEZE.json
(python -m motion_tokens freeze --write) and compared afterwards (python -m motion_tokens freeze): a take, a model or
a results folder carries the identifier it was made with, so a result can always be traced to the exact method, and
a later edit of a method file is detected.
Evaluation code (motion_tokens/eval, experiments) and the user interface are outside the fingerprint: they do not
change what the instrument computes.
"""
from dataclasses import asdict
import hashlib
import json

from .paths import ROOT

MANIFEST = ROOT / "FREEZE.json"
METHOD_FILES = (
    "motion_tokens/signal/frontend.py",      # resampling to the 100 Hz grid, causal smoothing, physical quantities
    "motion_tokens/signal/strokes.py",       # stroke segmentation
    "motion_tokens/signal/descriptors.py",   # stroke descriptor, scaling, PCA
    "motion_tokens/pipeline.py",             # letter configuration, prior covariance estimate
    "motion_tokens/model/vocab.py",          # online DP-GMM letter vocabulary
    "motion_tokens/model/letters.py",        # letter model, modes, confidence temperature
    "motion_tokens/model/metric.py",         # repetition pairs (confidence temperature)
    "motion_tokens/music/theory.py",         # keys, root motion, neo-Riemannian transforms, voicing
    "motion_tokens/music/chords.py",         # chord set, progression score, chord voicing
    "motion_tokens/music/placement.py",      # letter -> chord placement
    "motion_tokens/music/engine.py",         # letters -> chords, cadences, modulation, controls
    "motion_tokens/music/midi.py",           # MIDI scheduling
    "motion_tokens/live/engine.py",          # real-time loop, accent lane, take log
    "motion_tokens/live/protocol.py",        # LIVE3 codec, unit conversion, clock alignment
)
BOOTSTRAP_STROKES = 96             # Teach on a fresh space: strokes used to fit the movement space
#                                    (label-free choice: experiments/label_free_tuning.py, 'bootstrap')


def method_config():
    """Every default parameter of the chain, as plain JSON."""
    import inspect

    from .live.engine import Engine, HitDetector
    from .music.engine import MusicParams
    from .music.theory import ROOT_MOTION
    from .pipeline import L1Config, SEGMENTER_REV
    from .signal.descriptors import FLOOR
    from .signal.frontend import DEFAULT_CUTOFFS, Grid, StreamingGrid

    def defaults(fn):
        return {k: v.default for k, v in inspect.signature(fn).parameters.items()
                if v.default is not inspect.Parameter.empty and isinstance(v.default, (int, float, str, bool, tuple))}

    cfg = L1Config()
    return dict(
        l1=dict(fs=cfg.fs, stroke=asdict(cfg.stroke), n_points=cfg.n_points, energy=cfg.energy,
                vocab=asdict(cfg.vocab), sigma_w=cfg.sigma_w, segmenter=SEGMENTER_REV),
        frontend=dict(cutoffs_hz=DEFAULT_CUTOFFS, grid=defaults(Grid.__init__), streaming=defaults(StreamingGrid.__init__),
                      scale_floors=FLOOR),
        hit=defaults(HitDetector.__init__),
        engine={k: v for k, v in defaults(Engine.__init__).items() if k in ("calib_s", "n_points")},
        music=asdict(MusicParams()),
        root_motion={str(k): v for k, v in ROOT_MOTION.items()},
        bootstrap_strokes=BOOTSTRAP_STROKES,
    )


def fingerprint():
    files = {}
    for rel in METHOD_FILES:
        data = (ROOT / rel).read_bytes().replace(b"\r\n", b"\n")     # independent of the checkout's line endings
        files[rel] = hashlib.sha256(data).hexdigest()
    config = json.loads(json.dumps(method_config(), sort_keys=True, default=list))
    ident = hashlib.sha256(json.dumps(dict(files=files, config=config), sort_keys=True).encode()).hexdigest()[:12]
    return dict(id=ident, files=files, config=config)


def manifest():
    return json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.exists() else None


def check():
    """-> (current id, frozen id or None, list of differences). An empty list means 'the method is as frozen'."""
    cur, ref = fingerprint(), manifest()
    if ref is None:
        return cur["id"], None, ["no FREEZE.json: the method has not been frozen"]
    diff = [f"file changed: {k}" for k in sorted(set(cur["files"]) | set(ref["files"]))
            if cur["files"].get(k) != ref["files"].get(k)]

    def walk(a, b, path):
        if isinstance(a, dict) and isinstance(b, dict):
            for k in sorted(set(a) | set(b)):
                walk(a.get(k), b.get(k), f"{path}.{k}" if path else k)
        elif a != b:
            diff.append(f"parameter changed: {path}: frozen {b!r}, now {a!r}")

    walk(cur["config"], ref["config"], "")
    return cur["id"], ref["id"], diff


def stamp():
    """Small dict stored with takes, models and results."""
    try:
        cur, ref, diff = check()
        return dict(id=cur, frozen_id=ref, as_frozen=not diff)
    except Exception as exc:                      # a broken manifest must never stop a take
        return dict(id=None, frozen_id=None, as_frozen=False, error=str(exc))


def write(note=""):
    from datetime import datetime
    if MANIFEST.exists():
        raise FileExistsError(f"{MANIFEST} exists. A freeze is written once; move the old manifest away on purpose "
                              f"if the method really has to change.")
    fp = fingerprint()
    fp.update(frozen_at=datetime.now().isoformat(timespec="seconds"), note=note)
    MANIFEST.write_text(json.dumps(fp, indent=1, sort_keys=True), encoding="utf-8")
    return fp
