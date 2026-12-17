"""The two figures of the manuscript that are drawn by this folder (the other two, Diagram.pdf and strokes.pdf, are
the authors' originals, see README.md).

  excerpt.pdf       Fig. 3, "From movement to music on a 20 s excerpt": experiments/paper_figures.py (fig_pipeline),
                    called unchanged on the stored replays, with the row label "token" instead of "letter"
  separability.pdf  Fig. 4, "Separation of the three sequences by their tokens": token sequences of the mixed section
                    of one performance, their distance matrix, and the distances within and between sequences over
                    the six performances with measured boundaries (stored Perform replays, five seeds)

Both read the replays saved by experiments/paper_results.py; nothing is re-run.

Run from the repository root, after `python -m temlim results`:
  python -B experiments/clip27/make_figures.py [excerpt] [separability]     -> results/clip27/figures/*.pdf, *.png
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import continuous_decode as CD  # noqa: E402  (paths and helpers; also puts the repository root on sys.path)
sys.path.insert(0, str(CD.ROOT / "experiments"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

import paper_figures as PF  # noqa: E402  (sets the rcParams shared by all figures of the paper)

RESULTS = CD.PAPER
OUT = CD.OUT / "figures"
OUT.mkdir(parents=True, exist_ok=True)
INK, MUTED = PF.INK, PF.MUTED


def excerpt():
    res = json.loads((RESULTS / "results.json").read_text(encoding="utf-8"))
    from temlim.library import Library
    lib = Library(res["provenance"].get("library")) if res["provenance"].get("library") else Library()
    items = {n: (lib.root / "takes" / n if (lib.root / "takes" / n).is_dir() else n) for n in res["provenance"]["items"]}
    set_ylabel = Axes.set_ylabel

    def relabel(self, label, *a, **k):
        return set_ylabel(self, "token" if label == "letter" else label, *a, **k)

    def save(fig, out, name, header=None, rows=None):
        fig.savefig(OUT / "excerpt.pdf")
        fig.savefig(OUT / "excerpt.png")
        plt.close(fig)

    Axes.set_ylabel, PF.save = relabel, save
    try:
        PF.fig_pipeline(res, RESULTS, items, None)
    finally:
        Axes.set_ylabel = set_ylabel
    print("[figure] excerpt")


SEQ = {"A": "#0072B2", "B": "#E69F00", "C": "#009E73"}       # colour of a choreographed sequence
SHARED = "#d9d8d2"                                            # token used by more than one sequence


def separability(take="Perform_1", seed=0):
    """(a) token sequences of the mixed section of one performance, (b) their distance matrix, (c) distances within
    and between sequences over the six performances with measured boundaries (Perform mode, five seeds)."""
    from matplotlib.colors import to_rgba
    from temlim.data.structure import load_structure
    from temlim.eval.metrics import letter_name

    def occ_strings(t, sd, mixed_only=False):
        times, lab = CD.load(t, sd)
        mids = times.mean(axis=1)
        occ = [o for o in load_structure(t)["occurrences"] if o.measured and o.start >= times[0, 0] - 0.5
               and (o.phase == "mixed" or not mixed_only)]
        return [(o.type, tuple(int(x) for x in lab[(mids >= o.start) & (mids < o.end)])) for o in occ]

    def d(a, b):
        return CD.lev(a, b) / max(len(a), len(b), 1)

    takes = [t for t in CD.TAKES if any(load_structure(t)["spaced"])]
    one = next(t for t in takes if t.name.endswith(take))
    rows = sorted(occ_strings(one, seed, mixed_only=True), key=lambda x: x[0])   # stable: time order inside a sequence
    n = len(rows)
    use = {}                                                         # token -> how often each sequence uses it
    for ty, s in occ_strings(one, seed):
        for k in s:
            use.setdefault(k, {}).setdefault(ty, 0)
            use[k][ty] += 1

    def colour(k):
        ty, c = max(use[k].items(), key=lambda x: x[1])
        return SEQ[ty] if c >= 0.8 * sum(use[k].values()) else SHARED

    H = 2.0
    fig = plt.figure(figsize=(PF.W, H), layout="none")
    a = fig.add_axes([0.055, 0.40, 0.40, 0.50])                      # (a) token sequences
    width = max(len(s) for _, s in rows)
    y, ylab, prev = 0.0, {}, None
    for ty, s in rows:
        if prev is not None and ty != prev:
            y += 0.55
        for j, k in enumerate(s):
            c = colour(k)
            a.add_patch(Rectangle((j, y), 0.94, 0.9, fc=to_rgba(c, 0.55 if c != SHARED else 1.0), ec="none"))
            a.text(j + 0.47, y + 0.48, letter_name(k), ha="center", va="center", fontsize=5.6, color=INK,
                   family="DejaVu Sans Mono")
        ylab.setdefault(ty, []).append(y + 0.45)
        prev = ty
        y += 1.0
    a.set_xlim(-0.1, width + 0.1)
    a.set_ylim(y, -0.15)
    a.set_yticks([np.mean(v) for v in ylab.values()])
    a.set_yticklabels(list(ylab.keys()))
    a.set_xticks([0.47, 4.47, 9.47])
    a.set_xticklabels(["1", "5", "10"])
    a.set_xlabel("stroke of the occurrence", labelpad=1)
    a.grid(False)
    a.tick_params(length=0)
    for sp in a.spines.values():
        sp.set_visible(False)
    PF.tag(a, "a")
    h = [Patch(fc=to_rgba(SEQ[q], 0.55), ec="none", label=f"token of {q}") for q in "ABC"]
    h.append(Patch(fc=SHARED, ec="none", label="shared token"))
    fig.legend(handles=h, loc="lower left", bbox_to_anchor=(0.03, 0.02), ncol=4, columnspacing=1.0, handlelength=1.1)

    side = 0.50
    a = fig.add_axes([0.525, 0.40, side * H / PF.W, side])           # (b) distance matrix of the same occurrences
    D = np.array([[d(x[1], z[1]) for z in rows] for x in rows])
    im = a.imshow(D, cmap="Blues_r", vmin=0, vmax=1, interpolation="nearest")
    types = [ty for ty, _ in rows]
    for e in [i for i in range(1, n) if types[i] != types[i - 1]]:
        a.axhline(e - 0.5, color="white", lw=1.4)
        a.axvline(e - 0.5, color="white", lw=1.4)
    mid = [np.mean([i for i, ty in enumerate(types) if ty == q]) for q in "ABC"]
    a.set_xticks(mid)
    a.set_xticklabels(list("ABC"))
    a.set_yticks(mid)
    a.set_yticklabels(list("ABC"))
    a.tick_params(length=0, pad=2)
    a.grid(False)
    for sp in a.spines.values():
        sp.set_visible(False)
    PF.tag(a, "b")
    cax = fig.add_axes([0.525, 0.235, side * H / PF.W, 0.028])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[0, 0.5, 1])
    cb.set_label("distance $d$", labelpad=1)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=2, pad=2, labelsize=6.4)

    a = fig.add_axes([0.79, 0.40, 0.195, 0.50])                      # (c) all six performances, five seeds
    within, between = [], []
    for t in takes:
        for sd in range(5):
            r = occ_strings(t, sd)
            for i in range(len(r)):
                for j in range(i + 1, len(r)):
                    (within if r[i][0] == r[j][0] else between).append(d(r[i][1], r[j][1]))
    bins = np.linspace(0, 1, 21)
    a.hist(within, bins=bins, weights=np.full(len(within), 1 / len(within)), color="#0072B2", lw=0)
    a.hist(between, bins=bins, weights=np.full(len(between), 1 / len(between)), color=MUTED, alpha=0.8, lw=0)
    top = a.get_ylim()[1]
    a.set_ylim(0, top * 1.55)
    a.plot([0.03], [top * 1.44], marker="s", ms=3.4, color="#0072B2", ls="")
    a.text(0.09, top * 1.5, "same\nsequence", color=INK, fontsize=6.4, va="top", ha="left")
    a.plot([0.535], [top * 1.44], marker="s", ms=3.4, color=MUTED, ls="")
    a.text(0.595, top * 1.5, "different\nsequences", color=INK, fontsize=6.4, va="top", ha="left")
    a.set_xlim(0, 1)
    a.set_xticks([0, 0.5, 1])
    a.set_xlabel("distance $d$", labelpad=1)
    a.set_yticks([])
    a.spines["left"].set_visible(False)
    a.grid(False)
    PF.tag(a, "c")
    fig.savefig(OUT / "separability.pdf")
    fig.savefig(OUT / "separability.png")
    plt.close(fig)
    w, b = np.array(within), np.array(between)
    print(f"[figure] separability: {take}, {n} occurrences shown; pairs within {len(w)} (mean {w.mean():.2f}), between "
          f"{len(b)} (mean {b.mean():.2f}); within-pairs above 0.5: {np.mean(w > 0.5):.3f}; between-pairs below 0.5: "
          f"{np.mean(b < 0.5):.3f}")
    print("   tokens by sequence:", {letter_name(k): dict(v) for k, v in sorted(use.items())})


if __name__ == "__main__":
    which = sys.argv[1:] or ["excerpt", "separability"]
    if "excerpt" in which:
        excerpt()
    if "separability" in which:
        separability()
