"""Ground-truth occurrences (performer-declared order + rest-gate sections). Ground truth is used only for
evaluation, never for fitting, segmentation or model selection.

Measured boundaries (eval.protocol): in a spaced section the performer holds still between occurrences and each
occurrence carries its own start_s / end_s from the rest gate; those are used as they are by both load_structure and
stroke_aligned_occurrences. Occurrence.measured tells measured and estimated boundaries apart.

Estimated boundaries, inside a continuous section:
  time-proportional  occurrences split the section in proportion to their declared sub-movement counts (constant
                     pace; load_structure).
  stroke-aligned     the same split in stroke-index space instead of time: occurrence k of a section spans strokes
                     [sum_{j<k} n_j, sum_{j<=k} n_j) scaled to the detected stroke count of the section
                     (stroke_aligned_occurrences). It uses no letter; it does use the kinematic segmenter.

Merged occurrences (annotate --merged): two occurrences of a spaced section that the rest gate could not separate
(no rest between them). They carry group_start_s / group_end_s (the measured edges of their common segment) instead
of start_s / end_s; the boundary between them is estimated inside that span only (measured=False).
"""
from pathlib import Path
from dataclasses import dataclass
import json

import numpy as np

from ..paths import structure_file


@dataclass
class Occurrence:
    index: int
    type: str
    phase: str           # block | mixed
    section: int
    start: float
    end: float
    submovements: float
    measured: bool = False     # True: boundaries from the rest gate (spaced section); False: estimated
    group: tuple = None        # (start, end) of the merged segment an estimated occurrence lies in; None: its section


def load_structure(session):
    """session: a development recording name (its structure file, paths.structure_file), a take folder (its
    structure.json) or the path of a structure file."""
    path = Path(str(session))
    if path.is_dir():
        path = path / "structure.json"
    elif not path.is_file():
        path = structure_file(session)
    d = json.loads(path.read_text(encoding="utf-8"))
    occ = []
    for si, sec in enumerate(d["sections"]):
        sub = np.array([o["submovements"] for o in sec["occurrences"]], float)
        edges = sec["start_s"] + np.r_[0, np.cumsum(sub)] / sub.sum() * (sec["end_s"] - sec["start_s"])
        for k, o in enumerate(sec["occurrences"]):
            if "start_s" in o and "end_s" in o:
                occ.append(Occurrence(len(occ), o["type"], sec["phase"], si, float(o["start_s"]), float(o["end_s"]),
                                      float(o["submovements"]), True))
            elif "group_start_s" in o and "group_end_s" in o:
                g0, g1 = float(o["group_start_s"]), float(o["group_end_s"])
                grp = [j for j, x in enumerate(sec["occurrences"]) if x.get("group_start_s") == o["group_start_s"]]
                sg = sub[grp]
                e = g0 + np.r_[0, np.cumsum(sg)] / sg.sum() * (g1 - g0)
                p = grp.index(k)
                occ.append(Occurrence(len(occ), o["type"], sec["phase"], si, float(e[p]), float(e[p + 1]),
                                      float(o["submovements"]), False, (g0, g1)))
            else:
                occ.append(Occurrence(len(occ), o["type"], sec["phase"], si, float(edges[k]), float(edges[k + 1]),
                                      float(o["submovements"])))
    sections = [(float(s["start_s"]), float(s["end_s"]), s["phase"]) for s in d["sections"]]
    return dict(occurrences=occ, sections=sections, sync_t0=float(d["sync"]["t0"]), order=d["order"], raw=d,
                spaced=[bool(s.get("spaced", False)) for s in d["sections"]])


def stroke_aligned_occurrences(structure, stroke_times):
    """Stroke-aligned boundaries: split each section by stroke index proportional to declared sub-movements.
    stroke_times: (n, 2) array of stroke [start, end] times. Returns a list of Occurrence with stroke-based edges."""
    out = []
    mids = stroke_times.mean(axis=1)
    occs = structure["occurrences"]
    for si, (s0, s1, phase) in enumerate(structure["sections"]):
        sec_occ = [o for o in occs if o.section == si]
        if not sec_occ or all(o.measured for o in sec_occ):
            out.extend(sec_occ)                       # measured boundaries are never re-estimated
            continue
        # runs: a measured occurrence alone, or consecutive estimated occurrences sharing one span (their merged
        # segment, or the whole section for a continuous section)
        runs = []
        for o in sec_occ:
            span = None if o.measured else (o.group or (s0, s1))
            if span is not None and runs and runs[-1][0] == span:
                runs[-1][1].append(o)
            else:
                runs.append((span, [o]))
        for span, grp in runs:
            if span is None:
                out.extend(grp)
                continue
            a0, a1 = span
            idx = np.flatnonzero((mids >= a0) & (mids < a1))
            if not len(idx):
                out.extend(grp)
                continue
            sub = np.array([o.submovements for o in grp])
            cuts = np.round(np.r_[0, np.cumsum(sub)] / sub.sum() * len(idx)).astype(int)
            for k, o in enumerate(grp):
                a, b = cuts[k], cuts[k + 1]
                if b <= a:
                    out.append(o)
                    continue
                start = a0 if a == 0 else float(stroke_times[idx[a], 0])
                end = a1 if b == len(idx) else float(stroke_times[idx[b], 0])
                out.append(Occurrence(o.index, o.type, o.phase, si, start, end, o.submovements, False, o.group))
    return out
