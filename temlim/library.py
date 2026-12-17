"""Performer library: takes (recorded performances) and models (trained vocabularies).

library/
  inbox/<take>/      a take that has just ended and awaits the performer's decision (Keep / Discard)
  takes/<take>/      kept takes (raw.npz, strokes.npz, ticks.npz, events.jsonl, music.mid, summary.json, take.json)
  trash/<take>/      discarded takes (recoverable; never deleted automatically)
  models/<name>.npz  trained letter models (+ <name>.json with provenance)

Local/ble_cache.json stores the private glove addresses used for fast reconnect.
Takes are identified by '<YYYYmmdd-HHMMSS>_<mode>' plus an optional label.
"""
from datetime import datetime
import json
from pathlib import Path
import shutil

import numpy as np

from .paths import LIBRARY, LOCAL


class Library:
    def __init__(self, root=None):
        self.root = Path(root or LIBRARY)
        for sub in ("inbox", "takes", "trash", "models"):
            (self.root / sub).mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------- takes
    def new_take(self, mode, label=""):
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        name = f"{stamp}_{mode}" + (f"_{_slug(label)}" if label else "")
        folder = self.root / "inbox" / name
        folder.mkdir(parents=True)
        return folder

    def take_meta(self, folder):
        f = Path(folder) / "take.json"
        return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}

    def write_meta(self, folder, **kw):
        meta = self.take_meta(folder)
        meta.update(kw)
        (Path(folder) / "take.json").write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")
        return meta

    def keep(self, folder, rating=None, notes="", use_for_training=True):
        folder = Path(folder)
        self._move_target(folder, 'takes')
        self.write_meta(folder, kept=True, rating=rating, notes=notes, use_for_training=use_for_training,
                        kept_at=datetime.now().isoformat(timespec="seconds"))
        dest = self.root / "takes" / folder.name
        shutil.move(str(folder), str(dest))
        return dest

    def discard(self, folder):
        folder = Path(folder)
        self._move_target(folder, 'trash')
        self.write_meta(folder, kept=False, discarded_at=datetime.now().isoformat(timespec="seconds"))
        dest = self.root / "trash" / folder.name
        shutil.move(str(folder), str(dest))
        return dest

    def restore(self, name):
        src = self.root / "trash" / name
        dest = self.root / "takes" / name
        self._move_target(src, 'takes')
        shutil.move(str(src), str(dest))
        self.write_meta(dest, kept=True, restored_at=datetime.now().isoformat(timespec='seconds'))
        return dest

    def _move_target(self, folder, where):
        if folder.resolve().parent not in {(self.root / s).resolve() for s in ('inbox', 'takes', 'trash')}:
            raise ValueError(f'Take must be inside this library: {folder}')
        dest = self.root / where / folder.name
        if dest.exists():
            raise FileExistsError(f'Take already exists: {dest}; no files moved')

    def takes(self, where="takes"):
        out = []
        for f in sorted((self.root / where).iterdir(), reverse=True):
            if f.is_dir():
                m = self.take_meta(f)
                s = f / "summary.json"
                summ = json.loads(s.read_text(encoding="utf-8")) if s.exists() else {}
                out.append(dict(name=f.name, folder=f, meta=m, summary=summ,
                                strokes=summ.get("strokes"), duration=summ.get("duration_s")))
        return out

    def take_strokes(self, folder):
        """Read the recorded trajectory descriptors and finger closures of a take; raw recordings are never changed."""
        f = Path(folder) / "strokes.npz"
        if f.exists():
            with np.load(f) as a:
                out = dict(T=a["T"], times=a["times"])
                if "meta" in a.files and a["meta"].ndim == 2 and a["meta"].shape[0] == len(a["T"]):
                    out["closure"] = a["meta"][:, 3]          # finger closure at the stroke end (inversion cuts)
                return out
        raise FileNotFoundError(f"{folder}: no strokes.npz")

    # ---------------------------------------------------------------- models
    def models(self):
        out = []
        for f in sorted((self.root / "models").glob("*.npz")):
            j = f.with_suffix(".json")
            out.append(dict(name=f.stem, path=f, meta=json.loads(j.read_text()) if j.exists() else {}))
        return out

    def save_model(self, model, name, provenance):
        if not _slug(name):
            raise ValueError('Model name must contain letters or digits')
        path = self.root / "models" / f"{_slug(name)}.npz"
        if path.exists() or path.with_suffix('.json').exists():
            raise FileExistsError(f'Model {path.stem!r} already exists; choose a new name')
        model.save(path)
        meta = dict(provenance, created=datetime.now().isoformat(timespec="seconds"), **model.meta)
        path.with_suffix(".json").write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")
        return path

    @property
    def ble_cache(self):
        if self.root.resolve() != LIBRARY.resolve():
            return self.root / "ble_cache.json"
        cache = LOCAL / "ble_cache.json"
        legacy = self.root / "ble_cache.json"
        if legacy.is_file() and not cache.exists():
            cache.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(legacy), str(cache))
        return cache


def _slug(s):
    return "".join(c if c.isalnum() or c in "-_" else "-" for c in str(s)).strip("-")[:40]
