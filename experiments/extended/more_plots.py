"""Figures from a results folder (run_results.py):

  fig1_pipeline      one excerpt end to end: speed -> strokes -> letters -> chords -> MIDI controls
  fig2_segmentation  strokes vs declared sub-movements, stroke durations, commit delay
  fig3_modes         letter metrics per mode (items as points, mean and 95 % bootstrap interval)
  fig4_dynamics      vocabulary size, confidence and online recognition over a take, per mode
  fig5_music         chord strings of repeated sequences, harmonic syntax vs its null, structure -> music
  fig6_latency       distribution of every latency stage and the median budget of the two lanes

Conventions: LNCS text width (122 mm); vector PDF (Type 42 fonts) + 300 dpi PNG; 7-8 pt sans; one colour and one
marker per mode everywhere (colour-blind-checked order, shape as the second encoding, a legend on every figure
with more than one series); solid hairline grid; no message inside the plot (figures/captions.md carries it, with
n and the meaning of every interval); every axis has its unit; the numbers behind each figure are written to
<results folder>/figures/data/<figure>.csv. PDF and PNG figures are written directly to the repository's results/.
Regenerate without recomputing:  python -B experiments/extended/more_plots.py <results folder> [item]
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path
import sys
import warnings

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
warnings.filterwarnings("ignore")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

from temlim.data.structure import load_structure, stroke_aligned_occurrences  # noqa: E402
from temlim.eval.metrics import ALPHABET, boot_ci, distance_matrix, letter_name, online_nn  # noqa: E402
from temlim.eval.timing import item_grid  # noqa: E402
from temlim.signal.strokes import combined_speed  # noqa: E402

W = 4.8
MODES = ("perform", "adapt", "teach", "teach_fresh")
LABEL = dict(perform="Perform", adapt="Perform + learn", teach="Teach (saved space)", teach_fresh="Teach (fresh space)")
CODE = dict(perform="P", adapt="P+L", teach="T", teach_fresh="TF")
# Okabe-Ito based, colour-blind safe, no green/teal: blue, vermillion, reddish purple, amber
COLOR = dict(perform="#0072B2", adapt="#D55E00", teach="#CC79A7", teach_fresh="#E69F00")
MARKER = dict(perform="o", adapt="s", teach="^", teach_fresh="D")
CAT = ["#0072B2", "#D55E00", "#E69F00", "#CC79A7", "#56B4E9", "#882255", "#332288"]
INK, INK2, MUTED, GRID, AXIS, OTHER, SHADE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#c9c8c2", "#efeeea"
ROMAN = ["I", "ii", "iii", "IV", "V", "vi", "vii°"]
INV = ("", "⁶", "⁶₄")
INV7 = ("⁷", "⁶₅", "⁴₃")
# chord slots relative to the key (music/chords.py): sevenths 's<degree>', borrowed triads 'b<degree>'
SEVENTH_NAME = ["IM", "ii", "iii", "IVM", "V", "vi", "viiø"]
BORROWED_NAME = ["i", "ii°", "♭III", "iv", "v", "♭VI", "♭VII"]


def chord_label(c):
    """Roman numeral of a chord event with its inversion figure (superscript)."""
    slot = c.get("slot", c["degree"])
    if isinstance(slot, str) and slot[:1] == "s":
        return SEVENTH_NAME[int(slot[1:])] + INV7[c["inversion"]]
    if isinstance(slot, str) and slot[:1] == "b":
        return BORROWED_NAME[int(slot[1:])] + INV[c["inversion"]]
    return ROMAN[c["degree"]] + INV[c["inversion"]]
GT_TEXT = dict(mixed="measured from the rests between occurrences where the take has spaced sections and stroke-aligned estimates "
                     "where the performer moved freely",
               measured="measured from the rests between occurrences", stroke_aligned="stroke-aligned estimates",
               time_proportional="time-proportional estimates")

plt.rcParams.update({
    "font.family": ["Arial", "DejaVu Sans"],         # Arial; DejaVu Sans per glyph for the subscripts and markers Arial lacks
    "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 8, "legend.fontsize": 6.5,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.5,
    "ytick.major.size": 2.5, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "grid.linestyle": "-",
    "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "lines.linewidth": 1.1, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300, "figure.dpi": 150,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "figure.constrained_layout.use": True,
    "legend.handlelength": 1.4, "legend.columnspacing": 1.1, "legend.handletextpad": 0.5})


def tag(ax, letter):
    ax.set_title(f"({letter})", loc="left", fontweight="bold", fontsize=8, color=INK, pad=3)


def mode_legend(fig, modes, line=True, **kw):
    h = [Line2D([], [], color=COLOR[m], marker=MARKER[m], ms=3.6, lw=1.0 if line else 0, label=f"{CODE[m]}: {LABEL[m]}")
         for m in modes]
    fig.legend(handles=h, loc="outside lower center", ncol=len(modes), **kw)


def save(fig, out, name, header=None, rows=None):
    fdir = out / "figures"
    (fdir / "data").mkdir(parents=True, exist_ok=True)
    figure_dir = ROOT / "results"
    figure_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_dir / f"{name}.pdf")
    fig.savefig(figure_dir / f"{name}.png")
    plt.close(fig)
    if header:
        with open(fdir / "data" / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(rows)
    print("[figure]", name, flush=True)


def load_run(out, item, mode, seed=0):
    f = out / "runs" / f"{item}__{mode}__s{seed}.npz"
    if not f.exists():
        return None
    with np.load(f) as z:
        r = {k: z[k] for k in z.files}
    r["chords"] = json.loads((out / "runs" / f"{item}__{mode}__s{seed}.chords.json").read_text(encoding="utf-8"))
    with np.load(out / "runs" / f"{item}__{mode}__s{seed}.midi.npz") as z:
        r["cc"], r["on"] = z["cc"], z["on"]
    return r


def structure_of(ref, name):
    return load_structure(ref) if Path(str(ref)).is_dir() else load_structure(name)


def seed_mean(per, item, mode, path):
    vals = []
    for sc in per.get(item, {}).get(mode, {}).values():
        x = sc
        for k in path:
            x = x.get(k) if isinstance(x, dict) else None
            if x is None:
                break
        if x is not None:
            vals.append(float(x))
    return float(np.mean(vals)) if vals else None


def primary(res):
    for n in res["provenance"]["test_items"]:
        for md in res["per_item"][n].values():
            for sc in md.values():
                return sc["primary"]
    return "stroke_aligned"


def text_on(color):
    return INK if color in ("#E69F00", "#56B4E9", "#CC79A7", OTHER) else "white"


def strip_axis(a):
    a.set_ylim(0, 1)
    a.set_yticks([])
    a.grid(False)
    for s in ("left", "bottom"):
        a.spines[s].set_visible(False)
    a.tick_params(bottom=False)


# ------------------------------------------------------------------------------------------------ fig 1
def fig_pipeline(res, out, items, item=None, mode="perform", span=20.0):
    item = item or res["provenance"]["test_items"][0]
    run = load_run(out, item, mode)
    if run is None:
        return
    chord_kinds = Counter((c["kind"], bool(c.get("notes"))) for c in run["chords"])
    print(f"[figure] chord kinds ({item}, {mode}): {chord_kinds}")
    st = structure_of(items[item], item)
    occ = stroke_aligned_occurrences(st, run["times"])
    mixed = [o for o in occ if o.phase == "mixed"] or occ
    inside = run["times"][run["times"][:, 0] >= mixed[0].start]
    t0 = (inside[0, 0] if len(inside) else mixed[0].start) - 1.0
    t1 = t0 + span
    g, _ = item_grid(items[item])
    m = (g["t"] >= t0) & (g["t"] <= t1)
    t = g["t"][m] - t0
    fig, ax = plt.subplots(7, 1, figsize=(1.5 * 122/25.4, 4.0), sharex=True,
                           gridspec_kw=dict(height_ratios=[0.3, 1.1, 0.8, 0.8, 0.4, 0.4, 1.0]))
    ax = list(ax)
    rows = []
    fits = []
    a = ax[0]                                                       # (a) ground truth
    for o in occ:
        if o.end < t0 or o.start > t1:
            continue
        x0, x1 = max(o.start, t0) - t0, min(o.end, t1) - t0
        p_ = a.add_patch(Rectangle((x0, 0.1), x1 - x0, 0.8, fc="white", ec=INK2, lw=0.6))
        t_ = a.text((x0 + x1) / 2, 0.5, o.type, ha="center", va="center", fontsize=6.5, fontweight="bold", color=INK)
        fits.append([t_, p_])
        rows.append(["sequence", f"{x0:.2f}", f"{x1:.2f}", o.type])
    a.set_ylabel("sequence", rotation=0, ha="right", va="center")
    a = ax[1]                                                       # (b) speed and strokes
    lab = run["raw"] >= 0
    for (s0, s1) in run["times"]:
        if s1 >= t0 and s0 <= t1:
            a.axvspan(max(s0, t0) - t0, min(s1, t1) - t0, color=SHADE, lw=0, zorder=0)
    a.plot(t, g["omega_l"][m], color=COLOR["perform"], lw=0.7, label=r"$\|\omega\|$ left hand")
    a.plot(t, g["omega_r"][m], color=COLOR["adapt"], lw=0.7, ls="--", label=r"$\|\omega\|$ right hand")
    a.plot(t, combined_speed(g, 4.0)[m], color=INK, lw=0.9, label="combined speed $s$")
    a.set_ylabel("gyro\n(rad/s)")
    a.set_ylim(0, None)
    h, l = a.get_legend_handles_labels()
    a.legend(h + [Patch(fc=SHADE, ec="none")], l + ["stroke"], loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=4, borderaxespad=0.1)
    for a_ in (ax[2], ax[3]):                                       # strokes behind the other sensor rows too
        for (s0, s1) in run["times"]:
            if s1 >= t0 and s0 <= t1:
                a_.axvspan(max(s0, t0) - t0, min(s1, t1) - t0, color=SHADE, lw=0, zorder=0)
    a = ax[2]                                                       # (b) dynamic acceleration of both forearms
    a.plot(t, g["acc_dyn_l"][m], color=COLOR["perform"], lw=0.7)
    a.plot(t, g["acc_dyn_r"][m], color=COLOR["adapt"], lw=0.7, ls="--")
    a.set_ylabel("accel.\n(m/s²)")
    a.set_ylim(0, None)
    a = ax[3]                                                       # (b) finger flexion and fingertip pressure (left glove)
    a.plot(t, g["flex_l"][m], color=COLOR["perform"], lw=0.8, label="flexion")
    a.plot(t, g["fsr_l"][m], color=COLOR["perform"], lw=0.8, ls="--", label="pressure")
    a.set_ylabel("fingers\n(0–1)")
    a.set_ylim(0, 1.0)
    a.set_yticks([0, 0.5, 1])
    a.legend(loc="upper right", ncol=2, borderaxespad=0.1, handlelength=1.8)
    for a_ in ax[1:4]:
        a_.tick_params(labelbottom=False)
    a = ax[4]                                                       # (c) letters
    sel = [i for i in range(len(run["times"])) if lab[i] and run["times"][i, 1] >= t0 and run["times"][i, 0] <= t1]
    # letter colour = scale degree the letter sounds (fixed per letter), so the colour of a letter equals the colour of
    # its chord in (d); letters that did not sound a chord (tentative, held) are grey
    votes = {}
    for c in run["chords"]:
        if c["kind"] == "letter" and c["degree"] >= 0:
            votes.setdefault(int(c["letter"]), {}).setdefault(int(c["degree"]), 0)
            votes[int(c["letter"])][int(c["degree"])] += 1
    degree_of = {k: max(v.items(), key=lambda kv: (kv[1], -kv[0]))[0] for k, v in votes.items()}
    for i in sel:
        s0, s1 = run["times"][i]
        k = int(run["corrected"][i])
        col = CAT[degree_of[k] % len(CAT)] if k in degree_of else OTHER
        x0, x1 = max(s0, t0) - t0, min(s1, t1) - t0
        p_ = a.add_patch(Rectangle((x0, 0.08), max(x1 - x0 - 0.02, 0.01), 0.84, fc=col, ec="none"))
        t_ = a.text((x0 + x1) / 2, 0.5, letter_name(k), ha="center", va="center", fontsize=6.5, color=text_on(col))
        fits.append([t_, p_])
        rows.append(["letter", f"{x0:.2f}", f"{x1:.2f}", letter_name(k)])
    a.set_ylabel("token", rotation=0, ha="right", va="center")
    a = ax[5]                                                       # (d) chords, drawn under the stroke that triggers them
    ch = [c for c in run["chords"] if c["kind"] in ("letter", "cadence", "modulation") and c["degree"] >= 0 and c["notes"]]
    starts, ends = run["times"][:, 0], run["times"][:, 1]
    anchor = []                                                     # onset of the stroke of each letter chord; a rest chord keeps its time
    for c in ch:
        j = [i for i in range(len(ends)) if c["kind"] == "letter" and int(run["corrected"][i]) == int(c["letter"])
             and 0 <= c["t"] - ends[i] < 0.5]
        anchor.append(float(starts[min(j, key=lambda i: c["t"] - ends[i])]) if j else float(c["t"]))
    order = sorted(range(len(ch)), key=lambda i: anchor[i])
    ch = [ch[i] for i in order]
    anchor = [anchor[i] for i in order]
    for k, c0 in enumerate(ch):
        s0, s1 = anchor[k], (anchor[k + 1] if k + 1 < len(ch) else t1)
        if s1 <= s0 or s1 < t0 or s0 > t1:
            continue
        x0, x1 = max(s0, t0) - t0, min(s1, t1) - t0
        col = CAT[c0["degree"] % len(CAT)]
        rest = c0["kind"] != "letter"                                # cadence / modulation: caused by a rest, not a letter
        p_ = a.add_patch(Rectangle((x0, 0.08), max(x1 - x0 - 0.02, 0.01), 0.84, fc=col, ec="white" if rest else "none",
                              hatch="////" if rest else None, lw=0))
        name = chord_label(c0)
        t_ = a.text((x0 + x1) / 2, 0.5, name, ha="center", va="center", fontsize=6.5, color=text_on(col))
        rows.append([c0["kind"], f"{x0:.2f}", f"{x1:.2f}", f"{name} in {c0['key']}"])
        fits.append([t_, p_])
    marks = [(c["t"] - t0, "▾ cadence" if c["kind"] == "cadence" else "▾ key change") for c in run["chords"]
             if c["kind"] in ("cadence", "modulation") and t0 <= c["t"] <= t1]
    for x, txt in marks:
        a.text(x, 1.0, txt, ha="left", va="bottom", fontsize=6.5, color=INK2, clip_on=False, zorder=6,
               bbox=dict(fc="white", ec="none", pad=0.6))
    a.set_ylabel("chord", rotation=0, ha="right", va="center")
    for a in (ax[0], ax[4], ax[5]):
        strip_axis(a)
    a = ax[6]                                                       # (e) controls and accents
    for num, name, col in ((11, "CC11 (acceleration)", COLOR["perform"]), (74, "CC74 (forearm tilt)", COLOR["adapt"])):
        v = run["cc"][run["cc"][:, 1] == num]
        v = v[(v[:, 0] >= t0 - 2) & (v[:, 0] <= t1)]
        if len(v):
            a.step(np.clip(np.r_[v[:, 0], t1] - t0, 0, span), np.r_[v[:, 2], v[-1, 2]], where="post", color=col, lw=0.9,
                   ls="-", label=name)
    hits = run["hits"][(run["hits"] >= t0) & (run["hits"] <= t1)] - t0
    a.plot(hits, np.full(len(hits), 138), marker="|", ls="none", ms=5, mew=0.9, color=INK, label="accent note", clip_on=False)
    a.set_ylim(0, 144)
    a.set_yticks([0, 64, 127])
    a.set_ylabel("MIDI value")
    a.set_xlabel("time (s)")
    a.set_xlim(0, span)
    a.legend(loc="upper right", bbox_to_anchor=(1.0, -0.42), ncol=3, borderaxespad=0.1)
    for i_, l in ((0, "a"), (1, "b"), (4, "c"), (5, "d"), (6, "e")):
        ax[i_].text(-0.135, 1.0 if l in "be" else 0.5, f"({l})", transform=ax[i_].transAxes, fontsize=8, fontweight="bold",
                    color=INK, ha="right", va="top" if l in "be" else "center")
    fig.canvas.draw(); rend = fig.canvas.get_renderer()
    hidden = 0
    width_factors = []
    hidden_labels = []
    for t_, p_ in fits:
        text_width = t_.get_window_extent(rend).width
        cell_width = p_.get_window_extent(rend).width
        if text_width > cell_width - 2:
            t_.set_visible(False)          # label only when it fits its cell
            hidden += 1
            factor = (text_width + 2) / cell_width
            width_factors.append(factor)
            hidden_labels.append((t_.get_text(), round(factor, 2)))
    needed_width = max(width_factors, default=1.0)
    print(f"[figure] excerpt labels hidden by fit: {hidden}; minimum additional width factor: {needed_width:.2f}")
    if hidden_labels:
        safe_labels = [(text.encode("ascii", "backslashreplace").decode("ascii"), factor)
                       for text, factor in hidden_labels]
        print("[figure] hidden label width factors:", safe_labels)
    save(fig, out, "fig1_pipeline", ["layer", "start_s", "end_s", "value"], rows)
    return dict(item=item, mode=mode, t0=float(t0), span=span, strokes=len(sel))


# ------------------------------------------------------------------------------------------------ fig 2
def fig_segmentation(res, out):
    f = out / "latency_samples.npz"
    if not f.exists():
        return
    with np.load(f) as z:
        S = {k: z[k] for k in z.files}
    per = res["per_item"]
    fig, ax = plt.subplots(1, 3, figsize=(W, 1.95))
    rng = np.random.default_rng(0)
    pts, meas = [], []
    for n in res["provenance"]["test_items"]:
        sc = next(iter(per[n]["perform"].values()), None)
        if sc:
            c_ = sc.get("counts_per_occurrence", [])
            pts += c_
            meas += [sc["primary"] == "measured"] * len(c_)         # boundary type of every point
    pts = np.array(pts, float).reshape(-1, 2)
    meas = np.array(meas, bool)
    a = ax[0]
    note = {}
    if len(pts):
        lim = [0, max(pts.max() + 2, 12)]
        a.plot(lim, lim, color=MUTED, lw=0.7, label="identity")
        jit = np.c_[rng.uniform(-0.2, 0.2, len(pts)), rng.uniform(-0.2, 0.2, len(pts))]
        for sel, lab_, kw in ((meas, "measured rests", dict(color=COLOR["perform"], ec="white", lw=0.3, alpha=0.85)),
                              (~meas, "stroke-aligned", dict(facecolor="none", ec=MUTED, lw=0.6, alpha=0.9))):
            if sel.any():
                a.scatter(pts[sel, 0] + jit[sel, 0], pts[sel, 1] + jit[sel, 1], s=8, label=lab_, **kw)
        a.set_xlim(lim)
        a.set_ylim(lim)
        ratio = pts[:, 1] / pts[:, 0]
        note.update(count_ratio_mean=float(ratio.mean()), count_ratio_sd=float(ratio.std()), occurrences=int(len(pts)),
                    occurrences_measured=int(meas.sum()), occurrences_estimated=int((~meas).sum()))
        if meas.any():
            note.update(count_ratio_mean_measured=float(ratio[meas].mean()), count_ratio_sd_measured=float(ratio[meas].std()))
        a.legend(loc="upper left", borderaxespad=0.2)
    a.set_xlabel("declared sub-movements")
    a.set_ylabel("detected strokes")
    a = ax[1]
    d = S["offline_dur"]
    a.hist(d, bins=np.arange(0, 1.55, 0.05), color=COLOR["perform"], ec="white", lw=0.3)
    q = np.percentile(d, [10, 50, 90])
    for v, ls, lab_ in zip(q, (":", "-", ":"), ("10th / 90th pct.", "median", None)):
        a.axvline(v, color=INK, lw=0.8, ls=ls, label=lab_)
    a.set_xlabel("stroke duration (s)")
    a.set_ylabel("strokes")
    a.set_xlim(0, 1.5)
    a.legend(loc="center right", borderaxespad=0.2, handlelength=1.1)
    note.update(duration_p10=float(q[0]), duration_p50=float(q[1]), duration_p90=float(q[2]), strokes=int(len(d)),
                longer_than_1p5_s=float(np.mean(d > 1.5)))
    a = ax[2]
    rows = []
    for key, name, col in (("offline_lag", "all", INK), ("offline_lag_valley", "next rise", COLOR["perform"]),
                           ("offline_lag_stop", "stop", COLOR["adapt"])):
        v = np.sort(S[key])
        if not len(v):
            continue
        a.plot(v, np.arange(1, len(v) + 1) / len(v), color=col, lw=1.0, label=name)
        rows.append([name, len(v), f"{np.median(v):.1f}", f"{np.percentile(v, 95):.1f}"])
        note[f"commit_median_{name.replace(' ', '_')}"] = float(np.median(v))
    a.set_xlim(-80, 260)
    a.set_ylim(0, 1)
    a.set_xlabel("commit delay (ms)")
    a.set_ylabel("cumulative share of strokes")
    a.legend(loc="lower right", borderaxespad=0.2, title="closed by", title_fontsize=6.2)
    for a_, l in zip(ax, "abc"):
        tag(a_, l)
    save(fig, out, "fig2_segmentation", ["commit delay", "n", "median_ms", "p95_ms"],
         rows + [["stroke duration p10/p50/p90 (s)", len(d), *[f"{x:.3f}" for x in q]]] +
         [["declared vs detected", int(a_), int(b_), ""] for a_, b_ in pts])
    return note


# ------------------------------------------------------------------------------------------------ fig 3
def head_items(res, m, test):
    """Items of the headline rows of table_l1_modes for mode m (same rule: summarize() in run_results.py)."""
    return res["summary"][m].get("_items") or test


def _points(ax, per, test, modes, path, rng, chance=None, rows=None, name="", items_of=None, stats=None):
    for j, m in enumerate(modes):
        its = items_of[m] if items_of else test
        vals = [v for v in (seed_mean(per, n, m, path(per, n, m)) for n in its) if v is not None and np.isfinite(v)]
        if not vals:
            continue
        x = j + rng.uniform(-0.17, 0.17, len(vals))
        ax.scatter(x, vals, s=12, marker=MARKER[m], color=COLOR[m], ec="white", lw=0.4, zorder=3)
        mean = float(np.mean(vals))
        if stats is not None:                                     # sample sd (ddof = 1) over takes
            stats[(name, m)] = (mean, float(np.std(vals, ddof=1)) if len(vals) > 1 else float("nan"), len(vals))
        lo, hi = boot_ci(vals) if len(vals) > 1 else (mean, mean)
        ax.plot([j - 0.3, j + 0.3], [mean, mean], color=INK, lw=1.2, zorder=4)
        ax.plot([j, j], [lo, hi], color=INK, lw=0.8, zorder=4)
        if rows is not None:
            rows.append([name, LABEL[m], len(vals), f"{mean:.4f}", f"{lo:.4f}", f"{hi:.4f}", *[f"{v:.4f}" for v in vals]])
    if chance is not None:
        ax.axhline(chance, color=MUTED, lw=0.8)
        ax.text(-0.46, chance, "chance", va="bottom", ha="left", fontsize=6, color=MUTED)
    if stats is not None:                                         # mean, sd and n under each mode code
        labs = [f"{CODE[m]}\n{stats[(name, m)][0]:.2f}\n±{stats[(name, m)][1]:.2f}"
                if (name, m) in stats else CODE[m] for m in modes]
    else:
        labs = [CODE[m] for m in modes]
    ax.set_xticks(range(len(modes)), labs)
    ax.tick_params(axis="x", labelsize=6.2)
    ax.set_xlim(-0.5, len(modes) - 0.5)
    ax.grid(axis="x", visible=False)


def _l1(key):
    return lambda p, n, m: ("l1", next(iter(p[n][m].values()))["primary"], key) if p[n][m] else ("l1", "", key)


def fig_modes(res, out):
    per, test = res["per_item"], res["provenance"]["test_items"]
    modes = [m for m in MODES if m in res["summary"]]
    rng = np.random.default_rng(1)
    fig, ax = plt.subplots(1, 3, figsize=(W, 2.0))
    rows = []
    # same items as the headline rows of table_l1_modes
    items_of = {m: head_items(res, m, test) for m in modes}
    ch = res["summary"][modes[0]].get("l1.nn_chance", {}).get("mean")
    stats = {}
    names = ("sequence 1-NN accuracy", "online 1-NN accuracy", "position purity")
    _points(ax[0], per, test, modes, _l1("nn_mixed"), rng, chance=ch, rows=rows, name=names[0], items_of=items_of, stats=stats)
    ax[0].set_ylim(0, 1.04)
    ax[0].set_ylabel(names[0])
    _points(ax[1], per, test, modes, _l1("online_nn"), rng, rows=rows, name=names[1], items_of=items_of, stats=stats)
    ax[1].set_ylim(0, 1.04)
    ax[1].set_ylabel(names[1])
    _points(ax[2], per, test, modes, _l1("position_purity"), rng, rows=rows, name=names[2], items_of=items_of, stats=stats)
    ax[2].set_ylim(0, 1.04)
    ax[2].set_ylabel(names[2])
    for a_, l in zip(ax, "abc"):
        tag(a_, l)
    mode_legend(fig, modes, line=False)
    save(fig, out, "fig3_modes", ["metric", "mode", "n_items", "mean", "ci95_lo", "ci95_hi", "per_item..."], rows)
    msd = {nm: "; ".join(f"{CODE[m]} {stats[(nm, m)][0]:.2f} ± {stats[(nm, m)][1]:.2f}" for m in modes if (nm, m) in stats)
           for nm in names}
    return dict(items=len(items_of[modes[0]]), test_items=len(test), chance=ch, mean_sd=msd,
                ground_truth=res["summary"][modes[0]].get("_primary_ground_truth"))


# ------------------------------------------------------------------------------------------------ fig 4
def fig_dynamics(res, out, items, item=None):
    per, test = res["per_item"], res["provenance"]["test_items"]
    item = item or test[0]
    modes = [m for m in MODES if m in res["summary"]]
    fig, ax = plt.subplots(1, 3, figsize=(W, 1.95))
    rows = []
    for m in modes:
        r = load_run(out, item, m)
        if r is None:
            continue
        lab = r["raw"] >= 0
        t = r["times"][lab, 1]
        t_ref = r["times"][0, 0]
        ax[0].step(t - t_ref, r["k_curve"], where="post", color=COLOR[m], lw=1.0)
        c = r["conf"][lab]
        sm = np.array([np.mean(c[max(0, i - 9):i + 1]) for i in range(len(c))])
        ax[1].plot(t - t_ref, sm, color=COLOR[m], lw=0.9)
        if m == "teach_fresh" and np.isfinite(r["training_end"]):
            for a_ in ax[:2]:
                a_.axvspan(0, float(r["training_end"]) - t_ref, color=SHADE, lw=0, zorder=0)
        rows.append([f"{item}: final letters, mean confidence", LABEL[m], int(r["k_curve"][-1]) if len(r["k_curve"]) else 0,
                     f"{np.mean(c):.3f}"])
    ax[0].set_xlabel("time in the take (s)")
    ax[0].set_ylabel("letters in the vocabulary")
    ax[0].set_ylim(0, None)
    ax[0].yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True, nbins=6))
    ax[1].set_xlabel("time in the take (s)")
    ax[1].set_ylabel("confidence")
    ax[1].set_ylim(0, 1.02)
    for m in modes:                                    # (c) every occurrence against the earlier ones, mean over items
        curves = []
        for n in test:
            sc = next(iter(per[n][m].values()), None) if per[n][m] else None
            if not sc or "strings" not in sc:
                continue
            idx = {ch: i for i, ch in enumerate(ALPHABET)}
            strings = [[idx.get(ch, -1) for ch in s] for s in sc["strings"]]
            hits = online_nn(distance_matrix(strings), sc["types"])
            c = np.array([h["correct"] if h is not None and h["seen"] else np.nan for h in hits], float)
            ok = np.isfinite(c)
            cum = np.full(len(c), np.nan)
            cum[ok] = np.cumsum(c[ok]) / np.arange(1, ok.sum() + 1)
            curves.append(cum)
        if not curves:
            continue
        L = max(len(c) for c in curves)
        M = np.full((len(curves), L), np.nan)
        for i, c in enumerate(curves):
            M[i, :len(c)] = c
        keep = np.sum(np.isfinite(M), axis=0) >= max(1, len(curves) // 2)
        mean = np.nanmean(M, axis=0)
        ax[2].plot(np.arange(1, L + 1)[keep], mean[keep], color=COLOR[m], lw=1.0, marker=MARKER[m], ms=2.4, markevery=4)
        rows.append(["online accuracy at the last occurrence", LABEL[m], int(keep.sum()), f"{mean[keep][-1]:.3f}"])
    ch = res["summary"][modes[0]].get("l1.nn_chance", {}).get("mean")
    if ch:
        ax[2].axhline(ch, color=MUTED, lw=0.8)
        ax[2].text(0.97, ch, "chance", transform=ax[2].get_yaxis_transform(), ha="right", va="bottom", fontsize=6, color=MUTED)
    ax[2].set_xlabel("occurrence number")
    ax[2].set_ylabel("online 1-NN accuracy")
    ax[2].set_ylim(0, 1.04)
    for a_, l in zip(ax, "abc"):
        tag(a_, l)
    mode_legend(fig, modes)
    save(fig, out, "fig4_dynamics", ["quantity", "mode", "n", "value"], rows)
    return dict(item=item, items=len(test))


# ------------------------------------------------------------------------------------------------ fig 5
def fig_music(res, out, items, item=None, mode="perform"):
    per, test = res["per_item"], res["provenance"]["test_items"]
    item = item or test[0]
    modes = [m for m in MODES if m in res["summary"]]
    fig, ax = plt.subplots(1, 3, figsize=(W, 2.1), gridspec_kw=dict(width_ratios=[1.45, 1.0, 1.0]))
    rows = []
    r = load_run(out, item, mode)
    a = ax[0]
    used = set()
    if r is not None:
        st = structure_of(items[item], item)
        occ = stroke_aligned_occurrences(st, r["times"])
        ev = [c for c in r["chords"] if c["kind"] == "letter"]
        tev = np.array([c["t"] for c in ev])
        y = 0
        for w in sorted({o.type for o in occ}):
            shown = [o for o in occ if o.type == w and o.phase == "mixed"][:4] or [o for o in occ if o.type == w][:4]
            for k, o in enumerate(shown):
                sel = np.flatnonzero((tev >= o.start) & (tev < o.end + 0.15))
                for j, i in enumerate(sel[:12]):
                    col = CAT[ev[i]["degree"] % len(CAT)]
                    used.add(ev[i]["degree"])
                    a.add_patch(Rectangle((j, -y - 0.9), 0.94, 0.82, fc=col, ec="none"))
                    lab_ = chord_label(ev[i])
                    a.text(j + 0.47, -y - 0.5, lab_, ha="center", va="center",
                           fontsize=4.8 * min(1.0, 3.5 / len(lab_)), color=text_on(col))
                rows.append([f"chords of sequence {w}, occurrence {k + 1}", " ".join(chord_label(ev[i]) for i in sel), "", ""])
                if k == 0:
                    a.text(-0.5, -y - 0.5 - (len(shown) - 1) / 2, w, ha="right", va="center", fontsize=8, fontweight="bold", color=INK)
                y += 1
            y += 0.45
        a.set_xlim(-1.3, 12.2)
        a.set_ylim(-y + 0.3, 0.1)
    a.set_xticks([])
    a.set_yticks([])
    a.grid(False)
    for s in a.spines.values():
        s.set_visible(False)
    a.set_xlabel("chords, one row per occurrence", color=INK2, fontsize=6.6)
    rng = np.random.default_rng(2)
    a = ax[1]                                                       # (b) harmonic syntax vs its null
    for j, m in enumerate(modes):
        obs = [v for v in (seed_mean(per, n, m, ("music", "root_motion")) for n in test) if v is not None]
        nul = [v for v in (seed_mean(per, n, m, ("music", "root_motion_null")) for n in test) if v is not None]
        if not obs:
            continue
        a.scatter(j + rng.uniform(-0.16, 0.16, len(obs)), obs, s=12, marker=MARKER[m], color=COLOR[m], ec="white", lw=0.4, zorder=3)
        a.plot([j - 0.3, j + 0.3], [np.mean(obs)] * 2, color=INK, lw=1.2, zorder=4)
        a.plot([j - 0.3, j + 0.3], [np.mean(nul)] * 2, color=MUTED, lw=1.2, zorder=2)
        rows.append(["root-motion quality (observed, random placement)", LABEL[m], f"{np.mean(obs):.4f}", f"{np.mean(nul):.4f}"])
    a.legend(handles=[Line2D([], [], color=INK, lw=1.2, label="mean"), Line2D([], [], color=MUTED, lw=1.2, label="random placement")],
             loc="lower right", borderaxespad=0.2, handlelength=1.1)
    a.set_xticks(range(len(modes)), [CODE[m] for m in modes])
    a.set_xlim(-0.5, len(modes) - 0.5)
    a.set_ylim(0.4, 0.9)
    a.set_ylabel("root-motion quality $Q$")
    a.grid(axis="x", visible=False)
    a = ax[2]                                                       # (c) structure -> music, or voice leading
    has_rests = any(seed_mean(per, n, m, ("music", "rest_resolved_share")) is not None for n in test for m in modes)
    key, ylab = (("rest_resolved_share", "rests resolved to the tonic (share)") if has_rests else
                 ("voice_leading_semitones", "voice leading (semitones / change)"))
    for j, m in enumerate(modes):
        vals = [v for v in (seed_mean(per, n, m, ("music", key)) for n in test) if v is not None]
        if not vals:
            continue
        a.scatter(j + rng.uniform(-0.16, 0.16, len(vals)), vals, s=12, marker=MARKER[m], color=COLOR[m], ec="white", lw=0.4, zorder=3)
        a.plot([j - 0.3, j + 0.3], [np.mean(vals)] * 2, color=INK, lw=1.2, zorder=4)
        rows.append([ylab, LABEL[m], f"{np.mean(vals):.4f}", len(vals)])
    a.set_xticks(range(len(modes)), [CODE[m] for m in modes])
    a.set_xlim(-0.5, len(modes) - 0.5)
    a.set_ylim(0, 1.04 if has_rests else None)
    a.set_ylabel(ylab)
    a.grid(axis="x", visible=False)
    for a_, l in zip(ax, "abc"):
        tag(a_, l)
    mode_legend(fig, modes, line=False)
    save(fig, out, "fig5_music", ["quantity", "mode / chords", "value", "reference"], rows)
    return dict(item=item, mode=mode, panel_c=key)


# ------------------------------------------------------------------------------------------------ fig 6
def fig_latency(res, out):
    f = out / "latency_samples.npz"
    lat = res.get("latency")
    if not f.exists() or not lat:
        return
    with np.load(f) as z:
        S = {k: z[k] for k in z.files}
    live = {k[5:]: v for k, v in S.items() if k.startswith("live_")}
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.25), gridspec_kw=dict(width_ratios=[1.2, 1.0]))
    a = ax[0]
    rows = []
    has_live_tr = any(k in live for k in ("transport_left", "transport_right"))
    tr = (np.concatenate([live[k] for k in ("transport_left", "transport_right") if k in live]) if has_live_tr
          else S.get("offline_transport", np.zeros(0)))
    series = [("BLE transport above floor", tr, CAT[0]), ("stroke commit delay", S.get("offline_lag", np.zeros(0)), CAT[1]),
              ("sensor to decision", live.get("decision", np.zeros(0)), CAT[2]),
              ("MIDI lateness, stroke lane", live.get("midi_stroke", np.zeros(0)), CAT[3]),
              ("MIDI lateness, accent lane", live.get("midi_accent", np.zeros(0)), CAT[4])]
    for t in lat.get("tap", []):
        if t.get("all_ms"):
            series.append(("tap to sound (physical)", np.array(t["all_ms"]), INK))
            break
    shown = []
    for name, v, col in series:
        v = np.asarray(v, float)
        v = np.sort(v[np.isfinite(v) & (v > 0.05)])
        if len(v) < 5:
            continue
        a.plot(v, np.arange(1, len(v) + 1) / len(v), color=col, lw=1.0, label=name)
        shown.append(name)
        rows.append([name, len(v), f"{np.median(v):.2f}", f"{np.percentile(v, 95):.2f}", f"{np.percentile(v, 99):.2f}"])
    a.set_xscale("log")
    a.set_xlim(1, 1000)
    a.set_ylim(0, 1)
    a.set_xlabel("latency (ms)")
    a.set_ylabel("cumulative share")
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2, borderaxespad=0.0, columnspacing=0.8)
    a = ax[1]                                                       # (b) median budget of the two lanes
    med = lambda v: float(np.median(v)) if v is not None and len(v) else None
    comp = res["summary"].get("perform", {}).get("engine.stroke_ms.p50", {}).get("mean")
    stage_col = {"transport": CAT[0], "commit": CAT[1], "compute": CAT[2], "sensor to MIDI": CAT[3], "grid row": CAT[5]}
    if live.get("midi_stroke") is not None and len(live["midi_stroke"]):
        # MIDI lateness is measured from the sensor time of the event, so it already contains transport (above
        # its floor), grid pairing and computation: it is not added to them
        lanes = [("chord lane", [("commit", med(S.get("offline_lag"))), ("sensor to MIDI", med(live.get("midi_stroke")))]),
                 ("accent lane", [("sensor to MIDI", med(live.get("midi_accent")))])]
    else:
        lanes = [("chord lane", [("transport", med(tr)), ("commit", med(S.get("offline_lag"))), ("compute", comp)]),
                 ("accent lane", [("transport", med(tr)), ("grid row", 10.0)])]
    seen, tot = [], 0.0
    for y, (name, segs) in enumerate(lanes):
        left = 0.0
        for lab_, v in segs:
            if v is None:
                continue
            a.barh(-y, v, left=left, height=0.55, color=stage_col[lab_], ec="white", lw=1.2)
            if lab_ not in seen:
                seen.append(lab_)
            rows.append([f"{name}: {lab_} (median)", "", f"{v:.2f}", "", ""])
            left += v
        a.text(left + 2, -y, f"{left:.0f} ms", va="center", fontsize=6.6, color=INK)
        tot = max(tot, left)
    a.set_yticks([0, -1], [n for n, _ in lanes])
    a.set_ylim(-1.6, 0.6)
    a.set_xlim(0, tot * 1.28 if tot else 1)
    a.set_xlabel("sum of stage medians (ms)")
    a.grid(axis="y", visible=False)
    a.legend(handles=[Patch(fc=stage_col[s], ec="none", label=s) for s in seen], loc="upper center", bbox_to_anchor=(0.5, -0.3),
             ncol=2, borderaxespad=0.0)
    tag(ax[0], "a")
    tag(ax[1], "b")
    save(fig, out, "fig6_latency", ["stage", "n", "p50_ms", "p95_ms", "p99_ms"], rows)
    return dict(curves=shown, live_transport=bool(has_live_tr), live_stages=bool(live.get("midi_stroke") is not None),
                tap=bool(any(t.get("all_ms") for t in lat.get("tap", []))))


# ------------------------------------------------------------------------------------------------ captions
def captions(res, out, notes):
    prov = res["provenance"]
    n, seeds = len(prov["test_items"]), prov["seeds"]
    gt = GT_TEXT.get(primary(res), primary(res))
    ev = ("development recordings, offline replay through the real-time engine" if prov.get("dev") else
          "glove takes, offline replay through the real-time engine")
    codes = "P: Perform; P+L: Perform + learn; T: Teach (saved space); TF: Teach (fresh space)"
    p, s, mo, dy, mu, la = (notes.get(k, {}) for k in ("fig_pipeline", "fig_segmentation", "fig_modes", "fig_dynamics",
                                                       "fig_music", "fig_latency"))
    C = ["# Figure captions (generated; edit the wording, keep the numbers)", "",
         f"Data: {prov['dataset']}; {n} test items; {seeds} seeds; method `{prov['freeze']['id']}`. Evidence: {ev}.", ""]
    C += ["**fig1_pipeline.** From movement to music on a " + f"{p.get('span', 20):.0f} s excerpt (item {p.get('item')}, mode "
          f"{LABEL.get(p.get('mode'), p.get('mode'))}). (a) Sequences performed (ground truth, used only for evaluation). (b) Angular speed "
          "of each forearm and the combined movement speed $s$, dynamic acceleration of each forearm, and finger flexion and "
          "fingertip pressure of the left glove; shaded intervals are the detected strokes. (c) Letter assigned to "
          "each stroke, coloured by the scale degree it sounds (grey: no chord). (d) Chord triggered by each stroke, drawn under "
          "that stroke (Roman numeral, superscript = inversion; same colour as its letter). The chord sounds about 0.1 s after "
          "the stroke ends and lasts until the next stroke. Hatched chords are caused by rests, not by "
          "a letter; markers show cadences and key changes. (e) Continuous controllers derived from physical "
          "quantities and accent notes from sharp stops.", ""]
    if s:
        C += ["**fig2_segmentation.** Stroke segmentation. (a) Detected strokes against the declared number of sub-movements per "
              f"occurrence ({s.get('occurrences')} occurrences from all {n} test items; filled: {s.get('occurrences_measured', 0)} with "
              f"boundaries measured from the rests between occurrences; open: {s.get('occurrences_estimated', 0)} with stroke-aligned "
              f"estimated boundaries; ratio {s.get('count_ratio_mean', float('nan')):.2f} ± {s.get('count_ratio_sd', float('nan')):.2f} "
              f"over all, {s.get('count_ratio_mean_measured', float('nan')):.2f} ± {s.get('count_ratio_sd_measured', float('nan')):.2f} "
              "over the measured ones, mean ± sd; points jittered). (b) Stroke durations "
              f"({s.get('strokes')} strokes; 10th, 50th and 90th percentiles {s.get('duration_p10', 0):.2f}, {s.get('duration_p50', 0):.2f} "
              f"and {s.get('duration_p90', 0):.2f} s; {100 * s.get('longer_than_1p5_s', 0):.1f} % exceed the plotted range). (c) Commit "
              "delay: time at which the causal segmenter commits a stroke minus its true end in a zero-phase reference "
              f"segmentation (median {s.get('commit_median_all', float('nan')):.0f} ms; "
              f"{s.get('commit_median_next_rise', float('nan')):.0f} ms when closed by the next rise, "
              f"{s.get('commit_median_stop', float('nan')):.0f} ms when closed by a stop).", ""]
    k3 = mo.get("items", n)
    C += [f"**fig3_modes.** Movement letters by mode ({codes}). Each point is one take (mean of {seeds} seeds); all {k3} scored "
          f"takes are shown (the training takes are not scored), the same as in table_l1_modes. Occurrence boundaries are "
          f"{GT_TEXT.get(mo.get('ground_truth') or 'measured')}. The bar is "
          f"the mean over the {k3} takes and the whisker its 95 % bootstrap interval. Under each mode: mean and sample sd. (a) Type of each occurrence retrieved from "
          "its nearest other occurrence by edit distance between letter strings (higher is better; grey line: permutation "
          "chance). (b) Online 1-NN accuracy: each occurrence is compared only with the earlier ones (higher is better). "
          "(c) Position purity: share of the strokes at a choreography position that carry its most frequent letter, "
          "averaged over positions (higher is better).", ""]
    C += [f"**fig4_dynamics.** Learning during a take ({codes}). (a) Size of the vocabulary and (b) confidence (mean of the last "
          f"ten strokes) for item {dy.get('item')}; the shaded span is the "
          "silent fit of the fresh movement space. (c) Online recognition: each occurrence is compared only with earlier "
          f"occurrences; cumulative accuracy, mean over {dy.get('items', n)} items (grey line: chance).", ""]
    C += [f"**fig5_music.** Generated harmony ({codes}). (a) Chords sounded by repeated occurrences of each sequence (item "
          f"{mu.get('item')}, {LABEL.get(mu.get('mode'), mu.get('mode'))}; one row per occurrence). (b) Root-motion quality $Q$ "
          "of consecutive chords inside occurrences against the same letters under a random placement (grey; 1000 "
          "draws). " + ("(c) Share of the rests between sequences after which the tonic sounds."
                        if mu.get("panel_c") == "rest_resolved_share" else "(c) Voice-leading distance per chord change.")
          + " Points are test items, bars their mean.", ""]
    if la:
        C += ["**fig6_latency.** Latency from sensor sample to MIDI. (a) Cumulative distributions of the stages: "
              + "; ".join(la.get("curves", [])) + ". Transport is measured above the per-glove latency floor"
              + ("" if la.get("live_transport") else " (here: the development recordings)") + ". (b) Sum of the stage medians "
              "for the chord lane (stroke -> letter -> chord) and the accent lane (sharp stop -> note); 'sensor to MIDI' is the MIDI "
              "lateness from the sensor time of the event and contains transport above the floor, grid pairing and computation."
              + ("" if la.get("live_stages") else " Decision and MIDI stages are measured on real-time takes only."), ""]
    (out / "figures" / "captions.md").write_text("\n".join(C), encoding="utf-8")


def make_all(out, items=None, item=None):
    out = Path(out)
    res = json.loads((out / "results.json").read_text(encoding="utf-8"))
    if items is None:
        from temlim.library import Library
        lib = Library(res["provenance"].get("library")) if res["provenance"].get("library") else Library()
        items = {n: (lib.root / "takes" / n if (lib.root / "takes" / n).is_dir() else n) for n in res["provenance"]["items"]}
    notes = {}
    for fn, args in ((fig_pipeline, (res, out, items, item)), (fig_segmentation, (res, out)), (fig_modes, (res, out)),
                     (fig_dynamics, (res, out, items, item)), (fig_music, (res, out, items, item)), (fig_latency, (res, out))):
        try:
            r = fn(*args)
            if r:
                notes[fn.__name__] = r
        except Exception as exc:                                   # one failing figure must not hide the others
            import traceback
            print(f"[figure] {fn.__name__} FAILED: {type(exc).__name__}: {exc}", flush=True)
            traceback.print_exc()
    (out / "figures" / "figure_notes.json").write_text(json.dumps(notes, indent=1, default=str), encoding="utf-8")
    captions(res, out, notes)


def only_fig3(out):
    """Redraw fig3_modes from results.json alone (no recomputation) and print its caption numbers."""
    out = Path(out)
    res = json.loads((out / "results.json").read_text(encoding="utf-8"))
    (out / "figures").mkdir(exist_ok=True)
    note = fig_modes(res, out)
    for k, v in note["mean_sd"].items():
        print(f"{k}: {v}")


def only_fig1(out, item=None):
    """Redraw fig1_pipeline from results.json and the stored runs (no recomputation)."""
    out = Path(out)
    res = json.loads((out / "results.json").read_text(encoding="utf-8"))
    from temlim.library import Library
    lib = Library(res["provenance"].get("library")) if res["provenance"].get("library") else Library()
    items = {n: (lib.root / "takes" / n if (lib.root / "takes" / n).is_dir() else n) for n in res["provenance"]["items"]}
    (out / "figures").mkdir(exist_ok=True)
    print(fig_pipeline(res, out, items, item))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate figures from a results folder.")
    default_results = ROOT / "results" / "evaluation" / "results"
    parser.add_argument(
        "results", nargs="?", type=Path, default=default_results,
        help="folder containing results.json (default: %(default)s)")
    parser.add_argument("item", nargs="?", help="optional item name, or fig1/fig3 to render one figure")
    parser.add_argument("fig1_item", nargs="?", help="item name when rendering only fig1")
    args = parser.parse_args()

    if not (args.results / "results.json").is_file():
        parser.error(f"results file not found: {args.results / 'results.json'}")

    if args.item == "fig3":
        only_fig3(args.results)
        sys.exit(0)
    if args.item == "fig1":
        only_fig1(args.results, args.fig1_item)
        sys.exit(0)
    make_all(args.results, item=args.item)
