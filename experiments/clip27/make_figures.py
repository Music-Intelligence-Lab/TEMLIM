"""Generate the manuscript figures whose source is scripted in this repository.

  excerpt.pdf       Fig. 3, "From movement to music on a 20 s excerpt": experiments/paper_figures.py (fig_pipeline),
                    called unchanged on the stored replays, with the row label "token" instead of "letter"
  separability.pdf  Fig. 4, "Separation of the three sequences by their tokens": three occurrences of each sequence
                    from one mixed section, their distance matrix, and within/between distances across all six
                    performances with measured boundaries (stored Perform replays, five seeds)

By default, the figures use the checked-in replays in paper/replays. Nothing is re-run.

Run from the repository root:
  python -B experiments/clip27/make_figures.py [excerpt] [separability]
  python -B experiments/clip27/make_figures.py --results-dir results/paper/results
"""
import argparse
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

RESULTS = CD.ROOT / "paper" / "replays"
OUT = CD.OUT / "figures"
OUT.mkdir(parents=True, exist_ok=True)
INK, MUTED = PF.INK, PF.MUTED


def excerpt():
    res = json.loads((RESULTS / "results.json").read_text(encoding="utf-8"))
    items = {n: CD.LIBRARY / "takes" / n for n in res["provenance"]["items"]}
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


SEQ = {"A": "#000000", "B": "#0072B2", "C": "#E69F00"}       # colour of a choreographed sequence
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
    rows = [r for q in "ABC" for r in [x for x in rows if x[0] == q][:3]]
    n = len(rows)
    use = {}                                                         # token -> how often each sequence uses it
    for ty, s in occ_strings(one, seed):
        for k in s:
            use.setdefault(k, {}).setdefault(ty, 0)
            use[k][ty] += 1

    def colour(k):
        ty, c = max(use[k].items(), key=lambda x: x[1])
        return SEQ[ty] if c >= 0.8 * sum(use[k].values()) else SHARED

    gray_levels = {}
    for q, color in SEQ.items():
        rgb = np.asarray(matplotlib.colors.to_rgb(color)) * 255
        blended = 0.55 * rgb + 0.45 * 255
        gray_levels[q] = round(float(np.dot(blended, [0.299, 0.587, 0.114])))
    assert min(abs(gray_levels[a_] - gray_levels[b_]) for i, a_ in enumerate("ABC")
               for b_ in "ABC"[i + 1:]) >= 35, gray_levels

    H = 2.0
    fig = plt.figure(figsize=(PF.W, H), layout="none")
    a = fig.add_axes([0.055, 0.40, 0.40, 0.50])                      # (a) token sequences
    token_ax = a
    width = max(len(s) for _, s in rows)
    y, ylab, prev = 0.0, {}, None
    token_texts = []
    for ty, s in rows:
        if prev is not None and ty != prev:
            y += 0.55
        for j, k in enumerate(s):
            c = colour(k)
            p_ = a.add_patch(Rectangle((j, y), 0.94, 0.9, fc=to_rgba(c, 0.55 if c != SHARED else 1.0), ec="none"))
            t_ = a.text(j + 0.47, y + 0.48, letter_name(k), ha="center", va="center", fontsize=6.5, color=INK,
                        family="DejaVu Sans Mono")
            token_texts.append((t_, p_))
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
    cb.ax.tick_params(length=2, pad=2, labelsize=6.5)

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
    a.text(0.09, top * 1.5, "same\nsequence", color=INK, fontsize=6.5, va="top", ha="left")
    a.plot([0.535], [top * 1.44], marker="s", ms=3.4, color=MUTED, ls="")
    a.text(0.595, top * 1.5, "different\nsequences", color=INK, fontsize=6.5, va="top", ha="left")
    a.set_xlim(0, 1)
    a.set_xticks([0, 0.5, 1])
    a.set_xlabel("distance $d$", labelpad=1)
    a.set_yticks([])
    a.spines["left"].set_visible(False)
    a.grid(False)
    PF.tag(a, "c")
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    pitch_pt = token_ax.get_window_extent(renderer).height * 72 / fig.dpi / abs(np.diff(token_ax.get_ylim())[0])
    assert pitch_pt >= 7.0, f"token row pitch is {pitch_pt:.2f} pt"
    for text, cell in token_texts:
        text_box = text.get_window_extent(renderer)
        cell_box = cell.get_window_extent(renderer)
        overflow_pt = max(cell_box.x0 - text_box.x0, text_box.x1 - cell_box.x1,
                          cell_box.y0 - text_box.y0, text_box.y1 - cell_box.y1, 0) * 72 / fig.dpi
        assert overflow_pt <= 0.5, f"token {text.get_text()!r} exceeds its cell by {overflow_pt:.2f} pt"
    assert fig.get_size_inches()[1] * 72 <= 146, "separability figure exceeds the 146 pt height budget"
    fig.savefig(OUT / "separability.pdf")
    fig.savefig(OUT / "separability.png")
    plt.close(fig)
    w, b = np.array(within), np.array(between)
    print(f"[figure] separability: {take}, {n} occurrences shown; pairs within {len(w)} (mean {w.mean():.2f}), between "
          f"{len(b)} (mean {b.mean():.2f}); within-pairs above 0.5: {np.mean(w > 0.5):.3f}; between-pairs below 0.5: "
          f"{np.mean(b < 0.5):.3f}")
    print("   tokens by sequence:", {letter_name(k): dict(v) for k, v in sorted(use.items())})
    print("   grayscale levels (0.55 alpha on white):")
    for q in "ABC":
        print(f"      {q}: {SEQ[q]} -> {gray_levels[q]}/255")


def check_sizes(pdf, include_frac, floor=6.0, text_w=345.8):
    import pymupdf

    with pymupdf.open(pdf) as doc:
        page = doc[0]
        scale = include_frac * text_w / page.rect.width
        bad = [(round(span["size"] * scale, 1), span["text"].strip())
               for block in page.get_text("dict")["blocks"] for line in block.get("lines", [])
               for span in line.get("spans", []) if span["text"].strip() and span["size"] * scale < floor]
        print(f"{pdf.name}: {page.rect.width:.1f} x {page.rect.height:.1f} pt, scale {scale:.3f}, below {floor} pt: {bad}")
    assert 0.97 <= scale <= 1.06 and not bad


def main():
    global RESULTS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figures", nargs="*", choices=("excerpt", "separability"))
    parser.add_argument("--results-dir", type=Path, default=RESULTS,
                        help="directory with results.json and runs/ (default: checked-in paper/replays)")
    args = parser.parse_args()

    RESULTS = args.results_dir.resolve()
    if not (RESULTS / "results.json").is_file() or not (RESULTS / "runs").is_dir():
        parser.error(f"{RESULTS} must contain results.json and runs/")
    CD.PAPER = RESULTS
    CD.RUNS = RESULTS / "runs"

    which = args.figures or ["excerpt", "separability"]
    if "excerpt" in which:
        excerpt()
    if "separability" in which:
        separability()
    for name, frac in (("excerpt", 1.5), ("separability", 1.0)):
        if name in which:
            check_sizes(OUT / f"{name}.pdf", frac)


if __name__ == "__main__":
    main()
