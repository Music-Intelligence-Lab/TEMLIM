"""Recording protocol: scripted takes and their ground truth.

A take follows a script: 'words' (the performer's choreographed sequences, each with a declared number of
sub-movements) arranged in sections. In a spaced section the performer holds still for about two seconds between
occurrences; in a continuous section the occurrences follow each other without a pause.

Ground truth (evaluation only; never read by the segmenter, the letter model or the music engine):
  order       the script (written before the take), or the order the performer declares afterwards
  boundaries  spaced sections: measured from the rests of the take. A rest is a stretch in which the combined
              movement speed s (50 Hz take log, zero-phase 0.25 s moving average) stays below gate_level for at
              least min_hold seconds. The detector is a plain threshold on the logged speed: it does not use the
              stroke segmenter, the letters or the music. An occurrence runs from the middle of the rest before it
              to the middle of the rest after it.
              continuous sections: one active segment; the boundaries inside it are estimated (stroke-aligned split
              proportional to the declared sub-movements) and are scored separately (boundary-type comparison).
The structure file lists the sections with their ordered occurrences, plus explicit start_s / end_s per occurrence
where measured (data.structure.load_structure reads both).
"""
import json
from pathlib import Path

import numpy as np

GATE_LEVEL = 0.35        # rad/s, the segmenter's rest level (same physical meaning: both hands and fingers at rest)
MIN_HOLD_S = 1.0         # s, shortest rest that separates two occurrences (the performer aims for 2 s)
MIN_ACTIVE_S = 1.0       # s, shorter active stretches are twitches inside a rest and are merged into it
SMOOTH_S = 0.25


# ---------------------------------------------------------------------------------------------------- scripts
def make_script(take, words, seed, block_reps=3, mixed_spaced=12, mixed_continuous=12, bootstrap_cycles=0,
                mode=None):
    """A seeded script. words: {name: declared sub-movements}. Sections, in order:
    bootstrap (optional, spaced; bootstrap_cycles passes over all words: training material of fresh-encoder
    teaching), block (spaced; each word block_reps times in a row), mixed (spaced; mixed_spaced occurrences, every
    word equally often, random order without immediate repetition where possible), mixed (continuous)."""
    rng = np.random.default_rng(seed)
    names = list(words)

    def mixed(n):
        base = [names[i % len(names)] for i in range(n)]
        for _ in range(200):
            order = [base[i] for i in rng.permutation(n)]
            if all(a != b for a, b in zip(order[:-1], order[1:])) or len(names) < 3:
                return order
        return order

    sections = []
    if bootstrap_cycles:
        sections.append(dict(phase="bootstrap", spaced=True, order=names * int(bootstrap_cycles)))
    if block_reps:
        first = [names[i] for i in rng.permutation(len(names))]
        sections.append(dict(phase="block", spaced=True, order=[w for w in first for _ in range(block_reps)]))
    if mixed_spaced:
        sections.append(dict(phase="mixed", spaced=True, order=mixed(mixed_spaced)))
    if mixed_continuous:
        sections.append(dict(phase="mixed", spaced=False, order=mixed(mixed_continuous)))
    return dict(take=take, mode=mode, seed=int(seed), words={k: float(v) for k, v in words.items()}, sections=sections,
                written="before the take")


def cue_sheet(script):
    """Plain-text sheet to read from during the take."""
    w = script["words"]
    L = [f"TAKE {script['take']}" + (f"   mode: {script['mode']}" if script.get("mode") else "") + f"   seed {script['seed']}",
         "Words: " + ", ".join(f"{k} ({int(v)} sub-movements)" for k, v in w.items()),
         "",
         "START   stand still 3 s (rest pose), then begin",
         "  ·     freeze 2 s (count 'one-thousand, two-thousand')",
         "BREAK   freeze 7 s"]
    L.append("")
    for i, sec in enumerate(script["sections"], 1):
        kind = f"{sec['phase']}, {'spaced' if sec['spaced'] else 'CONTINUOUS (no pauses)'}"
        order = sec["order"]
        if sec["spaced"]:
            rows = ["  ·  ".join(order[k:k + 6]) for k in range(0, len(order), 6)]
        else:
            rows = [" ".join(order[k:k + 6]) for k in range(0, len(order), 6)]
        L.append(f"{i}  {kind}  ({len(order)} occurrences)")
        L += [f"      {r}" for r in rows]
        L.append("   BREAK" if i < len(script["sections"]) else "   END: freeze 3 s, then Stop")
        L.append("")
    return "\n".join(L)


# ---------------------------------------------------------------------------------------------------- rests
def rests(t, s, gate_level=GATE_LEVEL, min_hold=MIN_HOLD_S, min_active=MIN_ACTIVE_S, smooth_s=SMOOTH_S):
    """Rests of a take from its logged combined speed. Returns (rests [(start, end)], active [(start, end)])."""
    t, s = np.asarray(t, float), np.nan_to_num(np.asarray(s, float), nan=0.0)
    if len(t) < 10:
        return [], []
    dt = float(np.median(np.diff(t)))
    n = max(1, int(round(smooth_s / dt)) | 1)
    y = np.convolve(np.pad(s, n // 2, mode="edge"), np.ones(n) / n, mode="valid")
    low = y < gate_level

    def runs(mask):
        d = np.diff(np.r_[0, mask.astype(int), 0])
        return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1))

    # 1. short active stretches inside a rest are twitches: close them
    for a, b in runs(~low):
        if t[b] - t[a] < min_active and a > 0 and b < len(t) - 1:
            low[a:b + 1] = True
    # 2. rests shorter than min_hold are pauses inside an occurrence: open them
    for a, b in runs(low):
        if t[b] - t[a] < min_hold and a > 0 and b < len(t) - 1:
            low[a:b + 1] = False
    rest = [(float(t[a]), float(t[b])) for a, b in runs(low)]
    active = [(float(t[a]), float(t[b])) for a, b in runs(~low)]
    return rest, active


# ---------------------------------------------------------------------------------------------------- annotation
class AnnotationMismatch(ValueError):
    pass


def annotate(folder, script=None, gate_level=GATE_LEVEL, min_hold=MIN_HOLD_S, skip_first=0, skip_last=0, merged=(),
             write=True, drop=(), join=()):
    """Build <take>/structure.json from the take log and its script. Raises AnnotationMismatch (after writing
    structure_failed.json with what was found) when the number of active segments differs from the script.
    merged: indices (after skip_first) of active segments of a spaced section that hold TWO consecutive scripted
    occurrences (the performer did not rest between them). Their common edges stay measured; the boundary between
    them is estimated (data.structure: group_start_s / group_end_s). Every other occurrence is unchanged.
    drop: indices (after skip_first, before merged) of active segments inside the take that belong to no occurrence
    (a twitch between two occurrences, declared by the performer). They are removed before matching; the rests on
    both sides of a dropped segment then form one rest.
    join: (first, last) index pairs (same indexing as drop) of consecutive active segments that hold the occurrences
    of ONE continuous section performed with rests inside (declared by the performer). They become one segment from
    the start of the first to the end of the last; the boundaries inside stay estimated, as in any continuous section."""
    folder = Path(folder)
    if script is None:
        script = json.loads((folder / "script.json").read_text(encoding="utf-8"))
    with np.load(folder / "ticks.npz") as z:
        rows = z["rows"]
    t, s = rows[:, 0], rows[:, 1]
    rest, active = rests(t, s, gate_level, min_hold)
    found = active[skip_first:len(active) - skip_last if skip_last else None]
    drop = sorted({int(k) for k in (drop or ())})
    if any(k < 0 or k >= len(found) for k in drop):
        raise AnnotationMismatch(f"{folder.name}: --drop {drop}: indices must lie in 0..{len(found) - 1}")
    dropped = [dict(index=k, start_s=found[k][0], end_s=found[k][1], duration_s=found[k][1] - found[k][0]) for k in drop]
    join = sorted((int(a), int(b)) for a, b in (join or ()))
    used = [k for a, b in join for k in range(a, b + 1)]
    if (any(a >= b or a < 0 or b >= len(found) for a, b in join) or len(used) != len(set(used))
            or set(used) & set(drop)):
        raise AnnotationMismatch(f"{folder.name}: --join {join}: ranges must be first<last, inside 0..{len(found) - 1}, "
                                 f"disjoint and not dropped")
    joined = [dict(first=a, last=b, start_s=found[a][0], end_s=found[b][1],
                   rests_inside_s=[round(found[k + 1][0] - found[k][1], 2) for k in range(a, b)]) for a, b in join]
    starts = {a: b for a, b in join}
    merged_found, k = [], 0
    while k < len(found):
        if k in starts:
            merged_found.append((k, (found[k][0], found[starts[k]][1]))); k = starts[k] + 1
        else:
            merged_found.append((k, found[k])); k += 1
    found = [f for k, f in merged_found if k not in drop]
    expected = []
    for si, sec in enumerate(script["sections"]):
        if sec["spaced"]:
            expected += [(si, [w]) for w in sec["order"]]
        else:
            expected.append((si, list(sec["order"])))
    merged = sorted({int(k) for k in (merged or ())})
    report = dict(take=folder.name, gate_level=gate_level, min_hold_s=min_hold,
                  expected_segments=len(expected) - len(merged),
                  found_segments=len(found), skipped_first=skip_first, skipped_last=skip_last,
                  segments=[dict(start_s=a, end_s=b, duration_s=b - a) for a, b in found],
                  rests_s=[round(b - a, 2) for a, b in rest])
    if merged:
        report["merged_segments"] = merged
    if dropped:
        report["dropped_segments"] = dropped
    if joined:
        report["joined_segments"] = joined
    # one entry per found segment: (section, words, merged)
    groups, e = [], 0
    if len(found) == len(expected) - len(merged):
        for k in range(len(found)):
            if k in merged:
                if (e + 1 >= len(expected) or expected[e][0] != expected[e + 1][0]
                        or not script["sections"][expected[e][0]]["spaced"]):
                    raise AnnotationMismatch(f"{folder.name}: --merged {k}: segment {k} must hold two consecutive "
                                             f"occurrences of one spaced section")
                groups.append((expected[e][0], expected[e][1] + expected[e + 1][1], True))
                e += 2
            else:
                groups.append((expected[e][0], expected[e][1], False))
                e += 1
    if len(found) != len(expected) - len(merged):
        (folder / "structure_failed.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
        lines = [f"{folder.name}: the script has {len(expected) - len(merged)} segments (one per spaced occurrence, one "
                 f"per continuous section{', minus the merged ones' if merged else ''}) but {len(found)} active segments "
                 f"were found.",
                 "  #   start (s)   duration (s)   rest after (s)"]
        for i, (a, b) in enumerate(found):
            nxt = found[i + 1][0] - b if i + 1 < len(found) else float("nan")
            lines.append(f"  {i:<3d} {a - t[0]:9.1f}   {b - a:10.1f}   {nxt:12.1f}")
        lines.append("Fix: correct the order in <take>/script.json to what was performed (set \"written\": "
                     "\"declared after the take\"), or use --skip-first / --skip-last for extra movement before or after "
                     "the script, or --min-hold if the holds were shorter than 1 s, or --merged K for a segment K that "
                     "holds two occurrences performed without a rest; then run annotate again.")
        raise AnnotationMismatch("\n".join(lines))
    # occurrence edges: middle of the surrounding rests (take start / end at the extremes)
    mids = [0.5 * (found[i][1] + found[i + 1][0]) for i in range(len(found) - 1)]
    lo = [max(found[0][0] - 0.5, float(t[0]))] + mids
    hi = mids + [min(found[-1][1] + 0.5, float(t[-1]))]
    sections = []
    for si, sec in enumerate(script["sections"]):
        idx = [k for k, (s_i, _, _) in enumerate(groups) if s_i == si]
        occs = []
        for k in idx:
            for w in groups[k][1]:
                o = dict(type=w, submovements=float(script["words"][w]))
                if sec["spaced"] and groups[k][2]:
                    o.update(group_start_s=lo[k], group_end_s=hi[k], group_active_start_s=found[k][0],
                             group_active_end_s=found[k][1],
                             boundary="ESTIMATED: performed without a rest next to the other occurrence of this segment")
                elif sec["spaced"]:
                    o.update(start_s=lo[k], end_s=hi[k], active_start_s=found[k][0], active_end_s=found[k][1])
                occs.append(o)
        sections.append(dict(start_s=found[idx[0]][0] if not sec["spaced"] else lo[idx[0]],
                             end_s=found[idx[-1]][1] if not sec["spaced"] else hi[idx[-1]],
                             phase=sec["phase"], spaced=bool(sec["spaced"]), occurrences=occs))
    between = [found[i + 1][0] - found[i][1] for i in range(len(found) - 1)]
    out = dict(recording=str(folder), order=" | ".join("".join(sec["order"]) for sec in script["sections"]),
               counts=script["words"], source=f"script ({script.get('written', 'before the take')}) + rest gate",
               clock="take log time t (s)",
               boundaries=f"MEASURED in spaced sections: middle of the rests (combined speed below {gate_level} rad/s for "
                          f">= {min_hold} s, 0.25 s moving average; independent of the stroke segmenter). ESTIMATED inside "
                          f"continuous sections" + (f" and between the two occurrences of each merged segment "
                                                    f"({len(merged)})" if merged else "") + ".",
               sync=dict(t0=float(t[0]), onset=found[0][0]), rests_between_segments_s=[round(x, 2) for x in between],
               sections=sections, annotation=report)
    if write:
        (folder / "structure.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
        f = folder / "structure_failed.json"
        if f.exists():
            f.unlink()
    return out
