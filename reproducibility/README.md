# Stored figures and replay inputs

This directory contains four figure PDFs and the small stored-replay snapshot used to regenerate two of them.

| File | Source |
|---|---|
| `figures/Diagram.pdf` | Assembled system overview |
| `figures/strokes.pdf` | Supplied stroke-segmentation figure |
| `figures/excerpt.pdf` | `experiments/extended/make_figures.py excerpt` |
| `figures/separability.pdf` | `experiments/extended/make_figures.py separability` |

## Regenerate selected figures

From the repository root, install the plotting extra and run:

```powershell
pip install -e ".[figures]"
python -B experiments/extended/make_figures.py
```

The PDFs and PNG previews are written under the ignored `results/` directory. The command uses the stored replay
manifest and run files in this folder; it does not rerun scoring or model training. The snapshot contains replays for
six performances, five seeds, and the Perform workflow. To use newly computed data instead, pass
`--results-dir results/evaluation/results`.

The snapshot's method fingerprint is recorded in [`../FREEZE.json`](../FREEZE.json). Its manifest uses relative paths,
so no external project directory is required. For a full recomputation from the included recordings, see
[`../experiments/README.md`](../experiments/README.md).
