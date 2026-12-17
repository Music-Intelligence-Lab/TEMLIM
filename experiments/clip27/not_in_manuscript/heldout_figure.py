"""Timeline figure of the held-out-sequence test (heldout.pdf). Not in the manuscript: it was set aside to stay within
the page limit, and Table 4 (../heldout_sequence.py) reports the same test.

Run from the repository root, after heldout_timeline.py:
  python -B experiments/clip27/not_in_manuscript/heldout_figure.py     -> results/clip27/figures/heldout.pdf, .png
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # experiments/clip27
import continuous_decode as CD  # noqa: E402  (paths; also puts the repository root on sys.path)
sys.path.insert(0, str(CD.ROOT / "experiments"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

import paper_figures as PF  # noqa: E402  (sets the rcParams shared by all figures of the paper)

OUT = CD.OUT / "figures"
OUT.mkdir(parents=True, exist_ok=True)
INK, INK2, MUTED = PF.INK, PF.INK2, PF.MUTED
OLD, NEW = "#0072B2", "#D55E00"          # token of the trained vocabulary / token created during the performance


def heldout(take="Perform_1", X="C"):
    d = np.load(CD.OUT / f"heldout_timeline_{X}.npz")
    times, grown, trained = d[f"{take}/times"], d[f"{take}/grown"], d["trained"]
    occ, sections, births = d[f"{take}/occ"], d[f"{take}/sections"], d[f"{take}/births"]
    spaced = sorted({int(o[4]) for o in occ if o[3] == 1})            # sections whose boundaries are measured
    t0, t1 = sections[spaced[0]][0], sections[spaced[-1]][1]
    mids = times.mean(axis=1)
    show = (mids >= t0) & (mids < t1)
    new = ~np.isin(grown, trained)

    fig, ax = plt.subplots(2, 1, figsize=(PF.W, 1.25), sharex=True, gridspec_kw=dict(height_ratios=[0.42, 1.0], hspace=0.05))
    a = ax[0]                                                           # sequences
    for s, e, ty, measured, sec in occ:
        if not measured or int(sec) not in spaced:
            continue
        withheld = "ABC"[int(ty)] == X
        a.add_patch(Rectangle((s - t0, 0.08), e - s, 0.84, fc="#f6d9c6" if withheld else "white", ec=INK2, lw=0.5))
        a.text((s + e) / 2 - t0, 0.5, "ABC"[int(ty)], ha="center", va="center", fontsize=6.5, color=INK,
               fontweight="bold" if withheld else "normal")
    a.set_ylim(0, 1)
    a.set_yticks([])
    a.set_ylabel("sequence", rotation=0, ha="right", va="center")
    a.grid(False)
    for s in ("left", "bottom"):
        a.spines[s].set_visible(False)
    a.tick_params(bottom=False)

    a = ax[1]                                                           # strokes
    for s, e, ty, measured, sec in occ:
        if measured and int(sec) in spaced and "ABC"[int(ty)] == X:
            a.axvspan(s - t0, e - t0, color="#f6d9c6", lw=0, alpha=0.55, zorder=0)
    a.vlines(mids[show & ~new] - t0, 0.08, 0.52, color=OLD, lw=0.7)
    a.vlines(mids[show & new] - t0, 0.08, 0.92, color=NEW, lw=0.9)
    b = [i for i in births if show[i]]
    a.plot(mids[b] - t0, np.full(len(b), 1.04), marker="v", ms=3.2, ls="", color=INK, clip_on=False)
    a.set_ylim(0, 1.12)
    a.set_yticks([])
    a.set_ylabel("stroke", rotation=0, ha="right", va="center")
    a.set_xlim(0, t1 - t0)
    a.set_xlabel("time (s)")
    a.grid(False)
    a.spines["left"].set_visible(False)
    brk = sections[spaced[0]][1] - t0                                   # end of the block section
    for a_ in ax:
        a_.axvline(brk, color=MUTED, lw=0.5, ls=(0, (2, 2)))
    h = [Line2D([], [], color=OLD, lw=1.0, label="stroke assigned to a trained token"),
         Line2D([], [], color=NEW, lw=1.2, label="stroke assigned to a new token"),
         Line2D([], [], color=INK, marker="v", ms=3.2, ls="", label="a new token is created"),
         Patch(fc="#f6d9c6", ec=INK2, lw=0.5, label=f"sequence {X} (withheld from training)")]
    fig.legend(handles=h, loc="outside lower center", ncol=2)
    fig.savefig(OUT / "heldout.pdf")
    fig.savefig(OUT / "heldout.png")
    plt.close(fig)
    n_new_X = int(sum(new[(mids >= s) & (mids < e)].sum() for s, e, ty, m, sec in occ if m and "ABC"[int(ty)] == X))
    n_new_other = int(sum(new[(mids >= s) & (mids < e)].sum() for s, e, ty, m, sec in occ if m and "ABC"[int(ty)] != X))
    print(f"[figure] heldout: {take}, {int(show.sum())} strokes shown, {len(b)} tokens created in view; new-token strokes "
          f"inside {X}: {n_new_X}, inside the other sequences: {n_new_other}")


if __name__ == "__main__":
    heldout()
