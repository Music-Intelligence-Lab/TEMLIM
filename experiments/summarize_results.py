"""Tables (CSV + LaTeX booktabs) and the REPORT.md digest from results.json (written by run_results.py).

Every table states its units, its n and what the spread means: values are mean +/- sd over test items of the
per-item mean over seeds. Regenerate without recomputing:
  python -B experiments/summarize_results.py <results folder>
"""
import csv
import json
from pathlib import Path
import sys

import numpy as np

MODES = ("perform", "adapt", "teach", "teach_fresh")
MODE_LABEL = dict(perform="Perform", adapt="Perform + learn", teach="Teach (saved space)", teach_fresh="Teach (fresh space)")
GT_LABEL = dict(mixed="every take: measured (rests) where it has spaced sections, stroke-aligned estimate elsewhere",
                measured="measured (rests)", stroke_aligned="stroke-aligned estimate", time_proportional="time-proportional estimate",
                all_sections="all sections (continuous ones estimated)", continuous_estimated="continuous sections (estimated)")


def ms(a, d=2, scale=1.0, plain=False):
    """mean +/- sd of an aggregate dict."""
    if not a:
        return "--"
    m = a["mean"] * scale
    if a.get("sd") is None or plain:
        return f"{m:.{d}f}"
    return f"{m:.{d}f} ± {a['sd'] * scale:.{d}f}"


def tex(s):
    return (str(s).replace("±", r"$\pm$").replace("%", r"\%").replace("_", r"\_").replace("↑", r"$\uparrow$")
            .replace("↓", r"$\downarrow$").replace("->", r"$\rightarrow$").replace("≥", r"$\geq$").replace("&", r"\&")
            .replace("–", "--").replace("−", "$-$"))


def write(out, name, header, rows, caption, label):
    tdir = out / "tables"
    tdir.mkdir(parents=True, exist_ok=True)
    with open(tdir / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    cols = "l" + "c" * (len(header) - 1)
    L = [r"\begin{table}[t]\centering\small", rf"\caption{{{tex(caption)}}}\label{{{label}}}", rf"\begin{{tabular}}{{@{{}}{cols}@{{}}}}",
         r"\toprule", " & ".join(tex(h) for h in header) + r" \\", r"\midrule"]
    for r in rows:
        if r and str(r[0]).startswith("--"):
            L.append(r"\midrule")
            continue
        L.append(" & ".join(tex(c) for c in r) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    (tdir / f"{name}.tex").write_text("\n".join(L), encoding="utf-8")


def table_modes(res, out, evidence):
    S = res["summary"]
    modes = [m for m in MODES if m in S]
    if not modes:
        return
    prim = S[modes[0]]["_primary_ground_truth"]
    n = len(S[modes[0]]["_items"])
    seeds = res["provenance"]["seeds"]

    def row(label, key, d=2, scale=1.0, only=None, extra=None):
        r = [label]
        for m in modes:
            if only and m not in only:
                r.append("--")
                continue
            v = ms(S[m].get(key), d, scale)
            if extra and S[m].get(extra):
                v += f" ({S[m][extra]['mean'] * scale:.{d}f})"
            r.append(v)
        return r

    header = ["Metric"] + [MODE_LABEL[m] for m in modes]
    rows = [row("Letters used K", "l1.k", 1),
            row("Strokes per declared sub-movement", "l1.count_ratio"),
            row("Sequence 1-NN accuracy ↑ (chance)", "l1.nn_mixed", extra="l1.nn_chance"),
            row("  same takes, letters (measured rests only)", "l1[measured].nn_mixed"),
            row("  baseline: stroke count only (measured rests only)", "baseline.nn_count"),
            row("  baseline: movement duration only (measured rests only)", "baseline.nn_duration"),
            row("Online 1-NN accuracy ↑", "l1.online_nn"),
            row("Cross-take 1-NN accuracy ↑ (chance)", "l1.cross_take_nn", only=("perform",), extra="l1.cross_take_chance"),
            row("Letter error rate ↓", "l1.ler"),
            row("Between / within edit distance ↑", "l1.ned_ratio"),
            row("Position AMI ↑", "l1.position_ami"),
            row("Position V-measure ↑", "l1.position_v"),
            row("Position purity ↑", "l1.position_purity"),
            row("Count-matched occurrences", "l1.position_coverage"),
            row("Largest letter share", "l1.max_share"),
            row("Seed stability (ARI) ↑", "stability.seed_ari", only=("perform", "adapt", "teach")),
            row("Mean confidence", "l1.mean_conf"),
            row("Confidence ECE (position proxy) ↓", "confidence.ece_position_proxy"),
            row("Letters born in the take", "vocab.births", 1),
            row("Letters expired (probation)", "vocab.expired", 1)]
    write(out, "table_l1_modes", header, rows,
          f"Movement letters by letter mode. Every scored take (any recorded mode; the Record takes only fit the model and are "
          f"not scored) is replayed through the engine in all four modes, so a column is a mode of the engine, not a set of "
          f"takes. Mean ± sd over {n} test items (each the mean of {seeds} seeds; Teach (fresh space) has "
          f"one deterministic run per item). Baselines: the same 1-NN rule on the number of strokes, or the movement duration, of "
          f"an occurrence (no letters; tied neighbours share their weight), scored only on takes with measured rest boundaries "
          f"because a stroke-aligned estimate splits a section in proportion to the declared counts and so carries the sequence "
          f"in the stroke count; the row above them gives the letters on the same takes. Teach (fresh space) scores only occurrences lying "
          f"entirely after the silent fit. Ground-truth boundaries: {GT_LABEL.get(prim, prim)}. Evidence: {evidence}.",
          "tab:l1")
    sec = sorted({k.split("[")[1].split("]")[0] for m in modes for k in S[m] if k.startswith("l1[")})
    if sec:
        rows2 = []
        for g in [prim] + sec:
            for lab, key in (("1-NN accuracy", "nn_mixed"), ("Letter error rate", "ler"), ("Position AMI", "position_ami")):
                k = f"l1.{key}" if g == prim else f"l1[{g}].{key}"
                rows2.append([f"{GT_LABEL.get(g, g)}: {lab}"] + [ms(S[m].get(k)) for m in modes])
            rows2.append(["--"])
        write(out, "table_l1_boundaries", header, rows2[:-1],
              f"Sensitivity of the letter metrics to the ground-truth boundary definition ({n} items in the first rows; each "
              f"boundary-type row uses only the takes that have that type). Evidence: {evidence}.",
              "tab:l1bound")
    rows = [row("Chord-string 1-NN accuracy ↑ (chance)", "music.chord_nn", extra="music.chord_nn_chance"),
            row("Chord-string error rate ↓", "music.chord_ler"),
            row("Root-motion quality ↑ (random placement)", "music.root_motion", extra="music.root_motion_null"),
            row("Voice leading (semitones per change) ↓", "music.voice_leading_semitones", 1),
            row("Common tones per change ↑", "music.common_tones"),
            row("Chord changes per minute", "music.chord_changes_per_min", 0),
            row("Strokes that change the chord (%)", "music.stroke_outcome.change", 0, 100),
            row("Strokes that hold the chord (%)", "music.stroke_outcome.hold", 0, 100),
            row("Strokes that sound a passing tone (%)", "music.stroke_outcome.passing", 0, 100),
            row("Rests between sequences resolved to the tonic (%) ↑", "music.rest_resolved_share", 0, 100),
            row("Cadences inside a sequence (per sequence) ↓", "music.cadences_inside_words_per_word"),
            row("Section breaks that modulate (%) ↑", "music.break_modulated_share", 0, 100),
            row("Degree entropy (bits)", "music.degree_entropy_bits"),
            row("CC11 5th–95th percentile", "music.controls.cc11_expression.p5", 0),
            row("CC74 5th–95th percentile", "music.controls.cc74_brightness.p5", 0),
            row("CC messages per second", "music.controls.cc11_expression.per_s", 1),
            row("Accent notes per stroke", "music.accents_per_stroke")]
    for r, key in ((rows[13], "music.controls.cc11_expression.p95"), (rows[14], "music.controls.cc74_brightness.p95")):
        for j, m in enumerate(modes, 1):
            if S[m].get(key) and r[j] != "--":
                r[j] = f"{S[m][key.replace('p95', 'p5')]['mean']:.0f}–{S[m][key]['mean']:.0f}"
    rows = [r for r in rows if any(c != "--" for c in r[1:])]
    write(out, "table_music_modes", header, rows,
          f"Generated harmony by mode: mapping consistency, harmonic syntax, voice leading and structure-to-music alignment. "
          f"Mean ± sd over {n} test items. Evidence: {evidence}.", "tab:music")


def table_latency(res, out):
    lat = res.get("latency")
    if not lat:
        return
    P, live = lat["pooled"], lat["pooled"].get("live", {})
    S = res["summary"]

    def r(label, d, ev, unit="ms"):
        if not d:
            return [label, "--", "--", "--", "--", ev]
        return [label, d["n"], f"{d['p50']:.1f}", f"{d['p95']:.1f}", f"{d['p99']:.1f}", ev]

    tl = [live[k] for k in ("transport_left", "transport_right") if live.get(k)]
    rows = []
    if tl:
        both = dict(n=sum(x["n"] for x in tl), p50=np.mean([x["p50"] for x in tl]), p95=np.mean([x["p95"] for x in tl]),
                    p99=np.mean([x["p99"] for x in tl]))
        rows.append(r("BLE transport above its floor, per sample", both, "live takes (mean of both gloves)"))
    else:
        rows.append(r("BLE transport above its floor, per sample", P.get("transport_recorded_ms"), "recorded takes"))
    rows += [r("Stroke commit after the true stroke end", P.get("commit_lag_ms"), "replay vs zero-phase reference"),
             r("  closed by the next rise (valley)", P.get("commit_lag_valley_ms"), "replay vs zero-phase reference"),
             r("  closed by a stop", P.get("commit_lag_stop_ms"), "replay vs zero-phase reference")]
    cm = S.get("perform", {}).get("engine.stroke_ms.p50")
    c99 = S.get("perform", {}).get("engine.stroke_ms.p99")
    rows.append(["Letter + chord computation per stroke", "--", f"{cm['mean']:.1f}" if cm else "--", "--",
                 f"{c99['mean']:.1f}" if c99 else "--", "replay, this host"])
    rows += [r("Sensor time to decision on the host", live.get("decision"), "live takes"),
             r("MIDI lateness, stroke lane (chord note-on)", live.get("midi_stroke"), "live takes"),
             r("MIDI lateness, accent lane (hit note-on)", live.get("midi_accent"), "live takes"),
             r("MIDI lateness, control changes", live.get("midi_cc"), "live takes")]
    if P.get("commit_lag_ms") and live.get("midi_stroke"):
        rows.append(["Stroke end to MIDI out above the floor (sum of medians)", "--",
                     f"{P['commit_lag_ms']['p50'] + live['midi_stroke']['p50']:.1f}", "--", "--", "derived"])
    for t in lat.get("tap", []):
        if t.get("pairs"):
            rows.append([f"Tap to sound, physical ({t.get('label') or t['file']})", t["pairs"], f"{t['median_ms']:.1f}",
                         f"{t['p95_ms']:.1f}", "--", f"stereo recording; jitter sd {t['jitter_sd_ms']:.1f} ms; unmatched taps "
                                                     f"{t.get('unmatched_taps', '--')}"])
    write(out, "table_latency", ["Stage", "n", "p50 (ms)", "p95 (ms)", "p99 (ms)", "Evidence"], rows,
          "Latency budget from sensor sample to sound. Transport is measured above the per-glove latency floor, which the "
          "host cannot observe; the physical tap test includes it.", "tab:latency")


def table_dataset(res, out):
    prov = res["provenance"]
    per = res.get("per_item", {})
    rows = []
    for n in prov["test_items"]:
        m = prov["items"][n]
        sc = next(iter(per.get(n, {}).get("perform", {}).values()), None) or next(
            (v for md in per.get(n, {}).values() for v in md.values()), None)
        eng = (sc or {}).get("engine", {})
        l1 = (sc or {}).get("l1", {}).get((sc or {}).get("primary"), {})
        mode = m.get("mode")
        if mode == "teach" and m.get("fresh_encoder"):
            mode = "teach (fresh space)"
        rows.append([n, mode, "gloves" if m.get("live") else (m.get("source") or m.get("kind")),
                     f"{eng.get('duration_s', 0):.0f}", eng.get("strokes", "--"), l1.get("n_occ", "--"), (sc or {}).get("primary", "--"),
                     len(prov["train_items"].get(n, []))])
    write(out, "table_dataset", ["Item", "Recorded in mode", "Source", "Duration (s)", "Strokes", "Occurrences", "Boundaries",
                                 "Training items"], rows,
          f"Test items. {prov['dataset']}.", "tab:data")


def report(res, out, evidence):
    prov, S = res["provenance"], res["summary"]
    L = ["# Results digest", "",
         f"- Created {prov['created']}; dataset: {prov['dataset']}; {len(prov['test_items'])} test items; {prov['seeds']} seeds.",
         f"- Method: `{prov['freeze']['id']}`" + (" = frozen method." if prov["freeze"]["as_frozen"] else
                                                  f" **differs from the frozen method `{prov['freeze']['frozen_id']}`**: " + "; ".join(prov["freeze"]["differences"][:6])),
         f"- Evidence: **{evidence}**.", ""]
    modes = [m for m in MODES if m in S]
    if modes:
        prim = S[modes[0]]["_primary_ground_truth"]
        L += [f"## Letters (ground-truth boundaries: {GT_LABEL.get(prim, prim)})", "",
              "| mode | K | 1-NN (chance) | letters, measured-rest takes | count-only 1-NN | duration-only 1-NN | online 1-NN | LER | position AMI | purity | seed ARI |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for m in modes:
            s = S[m]
            ch = s.get("l1.nn_chance")
            L.append(f"| {MODE_LABEL[m]} | {ms(s.get('l1.k'), 1)} | {ms(s.get('l1.nn_mixed'))} ({ch['mean']:.2f}) | "
                     f"{ms(s.get('l1[measured].nn_mixed'))} | {ms(s.get('baseline.nn_count'))} | {ms(s.get('baseline.nn_duration'))} | "
                     f"{ms(s.get('l1.online_nn'))} | {ms(s.get('l1.ler'))} | {ms(s.get('l1.position_ami'))} | "
                     f"{ms(s.get('l1.position_purity'))} | {ms(s.get('stability.seed_ari'))} |")
        L += ["", "## Music", "", "| mode | chord 1-NN | chord LER | root motion (null) | voice leading (st) | rests -> tonic | breaks -> modulation |",
              "|---|---|---|---|---|---|---|"]
        for m in modes:
            s = S[m]
            nul = s.get("music.root_motion_null")
            L.append(f"| {MODE_LABEL[m]} | {ms(s.get('music.chord_nn'))} | {ms(s.get('music.chord_ler'))} | {ms(s.get('music.root_motion'))}"
                     f" ({nul['mean']:.2f}) | {ms(s.get('music.voice_leading_semitones'), 1)} | "
                     f"{ms(s.get('music.rest_resolved_share'))} | {ms(s.get('music.break_modulated_share'))} |" if nul else
                     f"| {MODE_LABEL[m]} | {ms(s.get('music.chord_nn'))} | {ms(s.get('music.chord_ler'))} | -- | "
                     f"{ms(s.get('music.voice_leading_semitones'), 1)} | -- | -- |")
        L.append("")
    lat = res.get("latency")
    if lat:
        P = lat["pooled"]
        L += ["## Latency", ""]
        for k, name in (("commit_lag_ms", "stroke commit after the true end (algorithmic, replay)"),
                        ("transport_recorded_ms", "transport above floor in the recorded samples")):
            d = P.get(k)
            if d:
                L.append(f"- {name}: p50 {d['p50']:.0f} ms, p95 {d['p95']:.0f} ms, p99 {d['p99']:.0f} ms (n {d['n']})")
        for k, d in (P.get("live") or {}).items():
            if d:
                L.append(f"- live `{k}`: p50 {d['p50']:.1f} ms, p95 {d['p95']:.1f} ms, p99 {d['p99']:.1f} ms (n {d['n']})")
        if not (P.get("live") or {}):
            L.append("- live stages (decision, MIDI lateness): no real-time take in this dataset")
        if lat.get("tap"):
            for t in lat["tap"]:
                L.append(f"- tap test `{t['file']}`: " + (f"median {t['median_ms']:.1f} ms, p95 {t['p95_ms']:.1f} ms, jitter sd "
                                                         f"{t['jitter_sd_ms']:.1f} ms, {t['pairs']} pairs" if t.get("pairs") else "no pairs"))
        else:
            L.append("- physical tap-to-sound: no tap-test file in the results folder")
        L.append("")
    lv = res.get("live")
    if lv:
        L += ["## As performed live (each take in its own mode, from its own log)", "",
              "| take | mode | 1-NN | LER | position AMI | chord 1-NN | replay reproduces live letters |", "|---|---|---|---|---|---|---|"]
        for n, sc in lv.items():
            l1, mu, rc = sc["l1"][sc["primary"]], sc.get("music", {}), sc.get("replay_check", {})
            rep = "--" if not rc else (rc.get("error") or (f"{rc['identical_letters']:.1%}" if rc.get("identical_letters") is not None
                                                           else f"stroke count {rc['live_strokes']} vs {rc['replay_strokes']}"))
            f2 = lambda x: "--" if x is None else f"{x:.2f}"
            L.append(f"| {n} | {MODE_LABEL.get(sc['mode'], sc['mode'])} | {f2(l1.get('nn_mixed'))} | {f2(l1.get('ler'))} | "
                     f"{f2(l1.get('position_ami'))} | {f2(mu.get('chord_nn'))} | {rep} |")
        L.append("")
    L += ["## Files", "", "- `tables/*.tex` (booktabs) and `tables/*.csv`", "- `figures/*.pdf` (vector) and `*.png` (300 dpi); "
          "numbers behind each figure in `figures/data/`", "- `results.json`: everything, per item, mode and seed", ""]
    (out / "REPORT.md").write_text("\n".join(L), encoding="utf-8")


def write_tables(res, out):
    out = Path(out)
    prov = res["provenance"]
    live = any(m.get("live") for n, m in prov["items"].items() if n in prov["test_items"])
    evidence = ("real data, development recordings, offline replay through the real-time engine" if prov.get("dev") else
                ("real data, glove takes, offline replay through the real-time engine" if live else
                 "real data, offline replay through the real-time engine (no live glove take in this dataset)"))
    table_dataset(res, out)
    if res.get("summary"):
        table_modes(res, out, evidence)
    table_latency(res, out)
    report(res, out, evidence)
    print(f"[tables] {out / 'tables'}; {out / 'REPORT.md'}")


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    write_tables(json.loads((folder / "results.json").read_text(encoding="utf-8")), folder)
