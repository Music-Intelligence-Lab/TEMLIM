"""Data plots of the method figure of the paper.

The figure is assembled from the four SVGs made here; the photograph, the PCA trapezoid, the letter and chord chips,
the captions, equation numbers and arrows are added in a drawing tool.

  speed.svg      combined speed s_n of one word of a scored take: strokes shaded, commit markers
                 (filled: commit at a stop, open: at the next rise), dashed box: the stroke followed through the figure
  descriptor.svg descriptor z_j of that stroke: 32 channels (rows: L then R hand, each acc, gyro, flex, FSR) x 8 instants,
                 robust z-scores of the training scaler
  clusters.svg   DP-GMM letter space: the letters of the word, 2-sigma ellipses of their posterior predictive, their
                 training strokes, shading by count n_k, transitions n_ab as arrows (width) and the stroke as a dot
  posterior.svg  p(k | y_j) of the stroke over the letters of the word, the other letters (summed) and a new letter

Data: the first scored Perform take of the paper results, its replay (seed 0), and the letter model trained on the
Record takes (seed 0). The word is the first one after a hold of at least 4 s in the
excerpt; the stroke is its fifth (letter d). The 2-D view of clusters.svg is a real linear projection of the
34-D embedding, chosen by a seeded search to separate the shown letters (readability only).

Run from the repository root (about 10 s):
  python -B experiments/method_figure.py [results/paper/results]
Options: --item NAME, --stroke K (index of the stroke within the word), --out DIR (default results/paper/figures/method).
"""
import argparse
import json
from pathlib import Path
import sys
import warnings

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent))
warnings.filterwarnings("ignore")

import paper_figures as PF  # noqa: E402  (palette, replay loader, recording structure)
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

from motion_tokens.data.structure import stroke_aligned_occurrences  # noqa: E402
from motion_tokens.eval.metrics import letter_name  # noqa: E402
from motion_tokens.eval.timing import item_grid  # noqa: E402
from motion_tokens.library import Library  # noqa: E402
from motion_tokens.model.letters import LetterModel  # noqa: E402
from motion_tokens.music.engine import MusicParams  # noqa: E402
from motion_tokens.paths import PAPER_ROOT  # noqa: E402
from motion_tokens.signal.strokes import StrokeSegmenter, combined_speed  # noqa: E402

# Times-compatible text (newtx in the paper), saved as outlines so it looks the same in any editor
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "svg.fonttype": "path",
                     "axes.grid": False, "savefig.bbox": "standard", "savefig.pad_inches": 0})
MM = 1 / 25.4
INK, INK2, MUTED = PF.INK, PF.INK2, PF.MUTED
SHADE, SHADE2 = PF.SHADE, "#d9d7cf"
LEFT, RIGHT = PF.COLOR["perform"], PF.COLOR["adapt"]              # descriptor colour map ends
CAT = PF.CAT                                                       # fallback colours for other letters
POST = "#332288"
FS, FS_S = 7.0, 5.6
DEFAULT_OUT = PAPER_ROOT / "figures" / "method"


# ------------------------------------------------------------------------------------------------ data
def find_model(res_dir, train_names, seed=0):
    for f in sorted((res_dir / "models").glob("model_*.npz")):
        m = LetterModel.load(f)
        if m.vocab is not None and sorted(m.meta.get("train_items", [])) == train_names \
                and int(m.meta.get("sigma_w_seed", -1)) == seed:
            return m
    raise FileNotFoundError(f"no model trained on {train_names} with seed {seed} in {res_dir / 'models'}")


def gather(a):
    res_dir = Path(a.results)
    prov = json.loads((res_dir / "results.json").read_text(encoding="utf-8"))["provenance"]
    lib = Library(prov.get("library")) if prov.get("library") else Library()
    item = a.item or prov["test_items"][0]
    take = lib.root / "takes" / item
    run = PF.load_run(res_dir, item, "perform", 0)
    if run is None:
        raise FileNotFoundError(f"no Perform replay of {item} (seed 0) in {res_dir / 'runs'}")
    model = find_model(res_dir, sorted(Path(str(x)).name for x in prov["train_items"][item]))
    g, _ = item_grid(take)

    # the segmenter's own causal smoothed speed, tick by tick, as in the live engine
    seg = StrokeSegmenter(g["fs"], model.cfg.stroke)
    s_raw = combined_speed(g, model.cfg.stroke.k_flex)
    s = np.full(len(s_raw), np.nan)
    found = []
    for i, (t, v) in enumerate(zip(g["t"], s_raw)):
        out = seg.step(i, t, v)
        if out is not None:
            found.append((out.start, out.end))
        if seg.last is not None and seg.last[0] == i:
            s[i] = seg.last[2]

    # the word: the strokes after the first hold >= 4 s (key-change threshold) in the mixed section
    T = run["times"]
    occ = stroke_aligned_occurrences(PF.structure_of(take, item), T)
    mixed = [o for o in occ if o.phase == "mixed"] or occ
    idx = np.flatnonzero(T[:, 0] >= mixed[0].start - 1.0)
    mp = MusicParams()
    gaps = T[idx[1:], 0] - T[idx[:-1], 1]
    k = int(np.flatnonzero(gaps >= mp.section_s)[0])
    hold_end = float(T[idx[k + 1], 0])
    word = [int(idx[k + 1])]
    for i in idx[k + 2:]:
        if T[i, 0] - T[word[-1], 1] >= mp.cadence_s:
            break
        word.append(int(i))
    found = np.array(found)
    for i in word:                                     # check: the offline segmenter gives the replay's strokes
        if not np.isclose(found, T[i], atol=1e-6).all(axis=1).any():
            raise RuntimeError(f"stroke {T[i]} of the replay not reproduced by the segmenter")

    by_t = {round(c["t"], 4): c for c in run["chords"] if c["kind"] == "letter"}
    toks = []
    for i in word:
        c = by_t.get(round(float(run["commit"][i]), 4))
        toks.append(dict(i=i, start=float(T[i, 0]), end=float(T[i, 1]), commit=float(run["commit"][i]),
                         stop=str(run["reason"][i]) == "stop", id=int(run["corrected"][i]),
                         letter=letter_name(int(run["corrected"][i])), degree=None if c is None else int(c["degree"]),
                         roman=None if c is None else c["roman"]))
    j = word[a.stroke]
    with np.load(take / "strokes.npz") as z:
        row = int(np.flatnonzero(np.isclose(z["times"], T[j], atol=1e-6).all(axis=1))[0])
        Tj = z["T"][row]
        TT, Ttimes = z["T"], z["times"]
    Ytr = np.concatenate([model.embed(lib.take_strokes(lib.root / "takes" / n)["T"])
                          for n in sorted(Path(str(x)).name for x in prov["train_items"][item])])
    return dict(item=item, g=g, s=s, run=run, word=word, toks=toks, stroke=j, Tj=Tj, TT=TT, Ttimes=Ttimes,
                model=model, Ytr=Ytr, ta=hold_end - 0.3, tb=toks[-1]["end"] + 0.3)


LETTER_COLOUR = {"b": "#56B4E9", "a": "#CC79A7", "c": "#0072B2", "d": "#882255", "e": "#D55E00"}   # as in the figure


def colour(tok):
    """Fixed colour per letter (not per chord, since two letters may share a chord degree)."""
    if tok["letter"] in LETTER_COLOUR:
        return LETTER_COLOUR[tok["letter"]]
    return CAT[(ord(tok["letter"][0]) - ord("a")) % len(CAT)]


def word_posterior(ctx):
    """p(k | y_j) of Eq. 4 (softmax of the scores at temperature tau) for every stroke of the word; rows: the letters of
    the word, the sum over the other trained letters, new. Checked against the replay's letters and confidences."""
    m, v, run = ctx["model"], ctx["model"].vocab, ctx["run"]
    cols = []
    for i in ctx["word"]:
        row = int(np.flatnonzero(np.isclose(ctx["Ttimes"], run["times"][i], atol=1e-6).all(axis=1))[0])
        p = v.posterior(m.embed(ctx["TT"][row])[0])
        k = int(np.argmax(p[:-1]))
        if v.letters[k].id != int(run["corrected"][i]) or not np.isclose(p[k] / p[:-1].sum(), run["conf"][i],
                                                                          atol=1e-6):
            raise RuntimeError("posterior differs from the replay")
        cols.append(p)
    Pm = np.array(cols).T
    ids = [L.id for L in v.letters]
    first = {}
    for c in range(Pm.shape[1]):
        first.setdefault(int(np.argmax(Pm[:-1, c])), c)
    rows = sorted(first, key=first.get)
    other = np.delete(Pm[:-1], rows, axis=0).sum(0)
    return np.vstack([Pm[rows], other, Pm[-1:]]), [letter_name(ids[r]) for r in rows] + ["other", "new"]


# ------------------------------------------------------------------------------------------------ plots
def canvas(w, h):
    fig = plt.figure(figsize=(w * MM, h * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.set_axis_off()
    return fig, ax


def plot_speed(ctx, w=36.0, h=14.0):
    g, ta, tb = ctx["g"], ctx["ta"], ctx["tb"]
    m = (g["t"] >= ta) & (g["t"] <= tb)
    t, s = g["t"][m] - ta, ctx["s"][m]
    X = lambda v: 0.3 + v / (tb - ta) * (w - 0.6)                  # noqa: E731
    top, base, peak = 2.2, h - 0.5, float(np.nanmax(s))
    Y = lambda v: base - v / peak * (base - top - 0.6)              # noqa: E731
    fig, ax = canvas(w, h)
    for n, tk in enumerate(ctx["toks"]):
        a, b = X(tk["start"] - ta), X(tk["end"] - ta)
        ax.add_patch(Rectangle((a, top), b - a, base - top, fc=SHADE if n % 2 == 0 else SHADE2, ec="none", zorder=1))
        ax.plot([X(tk["commit"] - ta)], [1.0], marker="v", ms=2.4, mew=0.4, mec=INK,
                mfc=INK if tk["stop"] else "white", zorder=4, clip_on=False)
        if tk["i"] == ctx["stroke"]:
            ax.plot([a, a, b, b], [base, top, top, base], color=INK, lw=0.6, ls=(0, (2.0, 1.2)), zorder=5)
    ax.plot([X(v) for v in t], [Y(v) for v in s], color=INK, lw=0.7, zorder=3)
    ax.plot([X(0), X(tb - ta)], [base, base], color=INK, lw=0.5, zorder=2)
    return fig


def plot_descriptor(ctx, w=10.5, h=36.0):
    st = ctx["model"].emb.feat.st
    P = ctx["model"].cfg.n_points
    Z = np.clip((ctx["Tj"] - st.med) / st.scale, -8, 8).reshape(P, 32).T
    cmap = LinearSegmentedColormap.from_list("div", [LEFT, "#ffffff", RIGHT])
    x0, hw = 0.05, w - 0.1
    ch = h / 32
    fig, ax = canvas(w, h)
    for r in range(32):
        for c in range(P):
            col = cmap((np.clip(Z[r, c], -2.5, 2.5) + 2.5) / 5.0)
            ax.add_patch(Rectangle((x0 + c * hw / P, r * ch), hw / P, ch, fc=col, ec=col, lw=0.05, zorder=2))
    ax.add_patch(Rectangle((x0, 0.05), hw, h - 0.1, fc="none", ec=INK, lw=0.7, zorder=4))
    return fig


def plot_clusters(ctx, w=40.0, h=38.0):
    m, v = ctx["model"], ctx["model"].vocab
    word = ctx["toks"]
    ids = list(dict.fromkeys(t["id"] for t in word))
    tok = {t["id"]: t for t in word}
    mu, C = v.means(), v.covariances()
    n = {L.id: float(L.n) for L in v.letters}
    nn = np.array([n[i] for i in ids])
    # readable real 2-D projection: whiten by the pooled within-letter covariance, then take the orthonormal 2-D
    # basis (best of 20000 seeded draws) that maximises the smallest distance between two letter centres
    Mm = np.array([mu[i] for i in ids])
    Wc = np.einsum("k,kij->ij", nn, np.array([C[i] for i in ids])) / nn.sum()
    ew, Ew = np.linalg.eigh(Wc)
    Wh = Ew / np.sqrt(ew)
    Mw = (Mm - (nn[:, None] * Mm).sum(0) / nn.sum()) @ Wh
    rng = np.random.default_rng(0)
    best, Pr = -1.0, None
    for _ in range(20000):
        Q, _ = np.linalg.qr(rng.standard_normal((Mw.shape[1], 2)))
        cpt = Mw @ Q
        dmin = min(np.linalg.norm(cpt[a] - cpt[b]) for a in range(len(ids)) for b in range(a + 1, len(ids)))
        if dmin > best:
            best, Pr = dmin, Wh @ Q
    Pr = Pr / np.linalg.norm(Pr, axis=0)
    cen = {i: (mu[i] - v.mu0) @ Pr for i in ids}
    cov = {i: Pr.T @ C[i] @ Pr for i in ids}
    rad = {i: 2.0 * np.sqrt(np.linalg.eigvalsh(cov[i]).max()) for i in ids}
    ext = np.array([cen[i] + sg * rad[i] for i in ids for sg in (-1, 1)])
    c = (ext.min(0) + ext.max(0)) / 2
    r = (ext.max(0) - ext.min(0)) / 2
    sc = min(w / (2 * r[0]), h / (2 * r[1]))
    mid = np.mean([cen[k] for k in ids], axis=0)
    out = lambda i: (cen[i] - mid) / max(np.linalg.norm(cen[i] - mid), 1e-9)   # noqa: E731
    for _ in range(80):                                              # shrink until ellipses and labels fit
        pts = [p for i in ids for p in (cen[i] + out(i) * (rad[i] + 1.4 / sc), cen[i] + rad[i], cen[i] - rad[i])]
        if all(2.0 <= w / 2 + (p[0] - c[0]) * sc <= w - 2.0 and 2.2 <= h / 2 - (p[1] - c[1]) * sc <= h - 2.2
               for p in pts):
            break
        sc *= 0.95
    XY = lambda p: (w / 2 + (p[0] - c[0]) * sc, h / 2 - (p[1] - c[1]) * sc)   # noqa: E731

    def ell(c2, cov2, **kw):
        e, E = np.linalg.eigh(cov2)
        return Ellipse(XY(c2), 4 * np.sqrt(e[1]) * sc, 4 * np.sqrt(e[0]) * sc,
                       angle=-np.degrees(np.arctan2(E[1, 1], E[0, 1])), **kw)

    fig, ax = canvas(w, h)
    ax.add_patch(Rectangle((0, 0), w, h, fc="#fbfbfd", ec="none", zorder=0))
    ids_all = [L.id for L in v.letters]
    lab = np.array([ids_all[int(np.argmax(v.scores(y)[:-1]))] for y in ctx["Ytr"]])
    Z = (ctx["Ytr"][np.isin(lab, ids)] - v.mu0) @ Pr
    ax.scatter([XY(p)[0] for p in Z], [XY(p)[1] for p in Z], s=0.5, c="#c4c2bb", lw=0, zorder=2)
    for i in ids:                                                    # shading: count n_k (Dirichlet process)
        f = (n[i] - nn.min()) / max(nn.max() - nn.min(), 1e-9)
        col = colour(tok[i])
        ax.add_patch(ell(cen[i], cov[i], fc=col, alpha=0.08 + 0.32 * f, ec="none", zorder=2))
        ax.add_patch(ell(cen[i], cov[i], fc="none", ec=col, lw=0.6 + 1.2 * f, zorder=3))
    big = {k: c_ for k, c_ in v.bigram.items() if k[0] in ids and k[1] in ids and k[0] != k[1]}
    path = {(a["id"], b["id"]) for a, b in zip(word[:-1], word[1:]) if a["id"] != b["id"]}
    top = max(big.values()) if big else 1.0
    for a_, b_ in sorted(set(big) | path, key=lambda k: big.get(k, 0.0)):   # transitions n_ab of the training
        cnt = big.get((a_, b_), 0.0)
        if (a_, b_) not in path and cnt < 0.15 * top:
            continue
        pa, pb = np.array(XY(cen[a_])), np.array(XY(cen[b_]))
        u = (pb - pa) / np.linalg.norm(pb - pa)
        ax.add_patch(FancyArrowPatch(tuple(pa + u * rad[a_] * sc * 0.55), tuple(pb - u * rad[b_] * sc * 0.55),
                                     arrowstyle="-|>", mutation_scale=4.0 + 3.0 * cnt / top, lw=0.4 + 1.8 * cnt / top,
                                     color="#3a3936", connectionstyle="arc3,rad=0.18", shrinkA=0, shrinkB=0,
                                     zorder=4))
    for i in ids:
        px, py = XY(cen[i] + out(i) * (rad[i] + 1.4 / sc))
        ax.text(px, py, letter_name(i), ha="center", va="center", fontsize=FS, color=colour(tok[i]),
                fontweight="bold", zorder=6)
    yj = (m.embed(ctx["Tj"])[0] - v.mu0) @ Pr
    ax.plot(*XY(yj), marker="o", ms=2.6, mfc=INK, mec="white", mew=0.5, zorder=7)
    return fig


def plot_posterior(ctx, w=21.5, h=27.0):
    Pm, names = word_posterior(ctx)
    p = Pm[:, ctx["word"].index(ctx["stroke"])]
    tok = {t["letter"]: t for t in ctx["toks"]}
    x0, bh, cw = 2.2, 24.0, 5.6
    rh = bh / len(names)
    fig, ax = canvas(w, h)
    for r, (nm, val) in enumerate(zip(names, p)):
        y = 0.3 + r * rh
        if nm in tok:
            col = colour(tok[nm])
            ax.add_patch(FancyBboxPatch((x0, y + 0.15 * rh), 4.0, 0.7 * rh, boxstyle="round,pad=0,rounding_size=0.5",
                                        fc=col, ec="none", zorder=4))
            ax.text(x0 + 2.0, y + rh / 2 + 0.1, nm, ha="center", va="center", fontsize=FS_S + 0.6,
                    color=PF.text_on(col), fontweight="bold", zorder=5)
        else:
            xo = x0 - (2.0 if nm == "other" else 0.0)
            ax.add_patch(FancyBboxPatch((xo, y + 0.15 * rh), 6.0 if nm == "other" else 4.0, 0.7 * rh,
                                        boxstyle="round,pad=0,rounding_size=0.5", fc="white", ec=INK2, lw=0.5,
                                        ls=(0, (1.5, 1.0)), zorder=4))
            ax.text(xo + (3.0 if nm == "other" else 2.0), y + rh / 2 + 0.1, nm, ha="center", va="center",
                    fontsize=FS_S, color=INK2, style="italic", zorder=5)
        ax.add_patch(Rectangle((x0 + cw, y + 0.22 * rh), (w - x0 - 1.2 - cw) * float(val), 0.56 * rh, fc=POST,
                               ec="none", zorder=3))
        ax.plot([x0 + cw, w - 1.2], [y + rh / 2] * 2, color="#e6e4ee", lw=0.3, zorder=1)
    ax.plot([x0 + cw] * 2, [0.3, 0.3 + bh], color=INK2, lw=0.4)
    ax.text(x0 + cw, 0.6 + bh, "0", ha="center", va="top", fontsize=FS_S, color=INK2)
    ax.text(w - 1.2, 0.6 + bh, "1", ha="center", va="top", fontsize=FS_S, color=INK2)
    return fig, dict(zip(names, np.round(p, 4).tolist()))


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", nargs="?", default=str(PAPER_ROOT / "results"))
    ap.add_argument("--item", default=None)
    ap.add_argument("--stroke", type=int, default=4)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ctx = gather(a)
    post_fig, post = plot_posterior(ctx)
    for name, fig in (("speed", plot_speed(ctx)), ("descriptor", plot_descriptor(ctx)),
                      ("clusters", plot_clusters(ctx)), ("posterior", post_fig)):
        fig.savefig(out / f"{name}.svg", transparent=True)
        plt.close(fig)
        print("[svg]", out / f"{name}.svg")
    j = next(t for t in ctx["toks"] if t["i"] == ctx["stroke"])
    print("item:", ctx["item"], "| word:", " ".join(t["letter"] for t in ctx["toks"]),
          f"| stroke {a.stroke}: letter {j['letter']}, chord {j['roman']} | p(k | y_j):", post)


if __name__ == "__main__":
    main()
