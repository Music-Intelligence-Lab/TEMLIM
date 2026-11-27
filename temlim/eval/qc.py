"""Acceptance check of one take, right after it was recorded (python -m motion_tokens check <take>).

It reads only the take folder. Each line is OK / WARN / FAIL with the number behind it, so the decision to keep,
repeat or discard a take is made on the same criteria every time (the thresholds are part of the recording
protocol, docs/recording_protocol.md).
"""
import json
from pathlib import Path

import numpy as np

TRANSPORT_P95_MS = 100.0      # above-floor BLE transport, 95th percentile
INVALID_ROW_SHARE = 0.01      # grid rows without data from both hands
CALIB_SPEED = 0.35            # rad/s: the rest-pose estimate needs still hands (the segmenter's rest level)
TIMEOUT_SHARE = 0.05          # strokes closed by the max_dur rule
COUNT_TOL = 0.25              # |strokes / declared sub-movements - 1| per occurrence


def take_check(folder):
    folder = Path(folder)
    out = []

    def add(level, text):
        out.append((level, text))

    sf = folder / "summary.json"
    if not sf.exists():
        return [("FAIL", "no summary.json: the take did not finish")]
    summ = json.loads(sf.read_text(encoding="utf-8"))
    meta = json.loads((folder / "take.json").read_text(encoding="utf-8")) if (folder / "take.json").exists() else {}
    mode = summ.get("mode")
    add("FAIL" if summ.get("error") else "OK", f"processing error: {summ.get('error')}" if summ.get("error") else
        f"mode {mode}" + (" (fresh encoder)" if meta.get("fresh_encoder") else "") + f", source {summ.get('source')}, "
        f"{summ.get('duration_s', 0):.0f} s, {summ.get('strokes', 0)} strokes")
    fz = summ.get("freeze") or {}
    add("OK" if fz.get("as_frozen") else "WARN", f"method {fz.get('id')} " + ("= frozen method" if fz.get("as_frozen")
        else f"differs from the frozen method {fz.get('frozen_id')} (run: python -m motion_tokens freeze)"))
    if summ.get("queue_drops", 0):
        add("FAIL", f"{summ['queue_drops']} samples dropped by the host queue")
    with np.load(folder / "ticks.npz") as z:
        n_rows = len(z["rows"]) * 2            # ticks are logged every second grid row
    inv = summ.get("invalid_grid_rows", 0)
    share = inv / max(n_rows + inv, 1)
    add("OK" if share <= INVALID_ROW_SHARE else "WARN", f"grid rows without both hands: {inv} ({share:.2%})")
    cs = summ.get("calib_speed_max")
    if cs is not None:
        add("OK" if cs <= CALIB_SPEED else "WARN", f"movement during the rest-pose estimate: {cs:.2f} rad/s"
            + ("" if cs <= CALIB_SPEED else " (hands were not still: CC74 tilt reference is off; repeat the take)"))
    else:
        add("WARN", "rest pose never estimated (take shorter than 2 s of data?)")
    if summ.get("strokes", 0) < 60:
        add("WARN", f"only {summ.get('strokes', 0)} strokes")
    rs = summ.get("stroke_reasons") or {}
    tot = max(sum(rs.values()), 1)
    add("OK" if rs.get("timeout", 0) / tot <= TIMEOUT_SHARE else "WARN",
        "strokes closed by " + ", ".join(f"{k} {v}" for k, v in rs.items()))
    link = summ.get("link")
    if link:
        for l in link:
            bad = l.get("reconnects", 0) or l.get("watchdog", 0) or l.get("gap_samples", 0) > 50
            st = l.get("status") or {}
            cal = l.get("calibration")
            if cal:
                add("OK" if cal.get("ok") else "FAIL", f"{l['name']} gyro calibration: {cal.get('result')} in "
                    f"{(cal.get('seconds') or 0):.1f} s, bias {cal.get('gyro_bias_dps_before')} -> {cal.get('gyro_bias_dps_after')} dps")
            else:
                add("WARN", f"{l['name']}: gyro calibration not run in this take (firmware bias as booted)")
            add("WARN" if bad else "OK", f"{l['name']}: samples {l.get('samples')}, gaps {l.get('gaps')} "
                f"({l.get('gap_samples')} samples), resent {l.get('resent')}, reconnects {l.get('reconnects')}, watchdog "
                f"{l.get('watchdog')}, invalid {l.get('invalid')}, firmware dropped {st.get('dropped')}, battery "
                f"{st.get('battery')} %, interval {st.get('conn_interval_us')} us, mtu {st.get('mtu')}")
    lat = summ.get("latency_ms") or {}
    for hand in ("left", "right"):
        v = lat.get(f"transport_{hand}")
        if v:
            add("OK" if v["p95"] <= TRANSPORT_P95_MS else "WARN",
                f"transport above floor, {hand}: p50 {v['p50']:.0f} ms, p95 {v['p95']:.0f} ms, p99 {v['p99']:.0f} ms")
    for key, name in (("decision", "sensor time -> decision"), ("midi_stroke", "stroke-lane note-on lateness"),
                      ("midi_accent", "accent note-on lateness"), ("midi_cc", "control-change lateness")):
        v = lat.get(key)
        if v:
            add("OK", f"{name}: p50 {v['p50']:.0f} ms, p95 {v['p95']:.0f} ms, p99 {v['p99']:.0f} ms (n {v['n']})")
    midi = (summ.get("midi") or {}).get("counts") or {}
    if midi.get("stale_dropped"):
        add("WARN", f"{midi['stale_dropped']} note-ons dropped because they were more than 250 ms late")
    voc = summ.get("letters")
    if voc:
        add("OK", f"letters {voc.get('k')} ({voc.get('permanent')} confirmed), births {voc.get('births')}, "
            f"expired {voc.get('expiries')}; chords {summ.get('chords')}, music events {summ.get('music_events')}")
        if mode == "teach" and meta.get("fresh_encoder"):
            fit = summ.get("encoder_fit_ms")
            add("OK" if fit is not None else "WARN", f"movement space fitted in {fit:.0f} ms after "
                f"{summ.get('bootstrap_strokes')} strokes" if fit is not None else
                f"movement space NOT fitted: only {summ.get('bootstrap_strokes')} bootstrap strokes")
    # ground truth
    if (folder / "structure.json").exists():
        from ..data.structure import load_structure
        st = load_structure(folder)
        with np.load(folder / "strokes.npz") as z:
            mids = z["times"].mean(axis=1)
        ratios, bad = [], []
        for o in st["occurrences"]:
            if not o.measured:
                continue
            n = int(np.sum((mids >= o.start) & (mids < o.end)))
            ratios.append(n / o.submovements)
            if abs(n / o.submovements - 1) > COUNT_TOL:
                bad.append(f"#{o.index} {o.type}: {n} strokes for {int(o.submovements)}")
        rests = st["raw"].get("rests_between_segments_s", [])
        add("OK", f"ground truth: {len(st['occurrences'])} occurrences in {len(st['sections'])} sections, order {st['order']}")
        if ratios:
            add("OK" if not bad else "WARN", f"strokes / declared sub-movements in spaced occurrences: mean "
                f"{np.mean(ratios):.2f}" + (f"; off by more than {COUNT_TOL:.0%}: " + "; ".join(bad[:8]) if bad else ""))
        if rests:
            add("OK", f"rests between segments: min {min(rests):.1f} s, median {np.median(rests):.1f} s, max {max(rests):.1f} s")
    elif (folder / "script.json").exists():
        add("WARN", "script present but no structure.json: run  python -m motion_tokens annotate <take>"
            + ("  (the last attempt failed: see structure_failed.json)" if (folder / "structure_failed.json").exists() else ""))
    else:
        add("WARN", "no script: this take has no ground truth and enters only latency / link statistics")
    return out


def print_check(folder):
    rows = take_check(folder)
    print(f"[check] {Path(folder).name}")
    for level, text in rows:
        print(f"  {level:4s} {text}")
    worst = "FAIL" if any(l == "FAIL" for l, _ in rows) else ("WARN" if any(l == "WARN" for l, _ in rows) else "OK")
    print(f"  => {worst}")
    return worst
