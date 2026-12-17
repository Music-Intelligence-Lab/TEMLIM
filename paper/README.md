# Paper figures and replay inputs

This folder contains the four final figure PDFs and the small stored-replay snapshot needed to regenerate the two
scripted figures. The paper source is not needed to reproduce these assets.

| Figure | Source |
|---|---|
| `figures/Diagram.pdf` | Hand-assembled system overview |
| `figures/strokes.pdf` | Supplied final stroke-segmentation figure |
| `figures/excerpt.pdf` | `experiments/clip27/make_figures.py excerpt` |
| `figures/separability.pdf` | `experiments/clip27/make_figures.py separability` |

## Regenerate the scripted figures

From the repository root, install the plotting extra and run:

```powershell
pip install -e ".[figures]"
python -B experiments/clip27/make_figures.py
```

The PDFs and PNG previews are written to the ignored `results/clip27/figures/` directory. The command uses `replays/results.json` and the `replays/runs/` files in this folder; it does not rerun scoring or
model training. The 90 replay files cover the six performances with spaced sections, in Perform mode, for seeds 0–4.
To use a newly computed result set instead, pass `--results-dir results/paper/results`.

The snapshot was created on 23 November 2026 and has method fingerprint `28778950f74d`. The same results were used
for the 27 November paper figures. The repository's current fingerprint `3710e9f8c455` is the rename-only successor recorded in
[`../FREEZE.json`](../FREEZE.json). Machine-specific absolute paths have been removed from the manifest; the retained
model filenames are provenance labels only. For a full recomputation from the included recordings, see
[`../experiments/README.md`](../experiments/README.md).

Bibliographic metadata is intentionally omitted pending the camera-ready release.
