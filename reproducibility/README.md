# Stored figures and replay inputs

This directory contains reference figure PDFs and the compact stored-replay snapshot used to regenerate the excerpt
and separability figures.

| Reference file | Source |
|---|---|
| `figures/Diagram.pdf` | Assembled system overview |
| `figures/strokes.pdf` | Supplied stroke-segmentation figure |
| `figures/excerpt.pdf` | Reference excerpt figure |
| `figures/separability.pdf` | Reference separability figure |

## Regenerate selected figures

From the repository root, install the plotting extra and run:

```powershell
pip install -e ".[figures]"
python -B experiments/output_plots.py
```

The four generated files are written directly to the repository's `results/` directory:
`excerpt.pdf`, `excerpt.png`, `separability.pdf` and `separability.png`. The command uses the stored replay manifest
and run files in this folder; it does not rerun scoring or model training. The snapshot contains replays for six
performances, five seeds, and the Perform workflow. To use newly computed data instead, pass
`--results-dir results/evaluation/results`.

The snapshot's method fingerprint is recorded in [`../FREEZE.json`](../FREEZE.json). Its manifest uses relative paths,
so no external project directory is required. For a full recomputation from the included recordings, see
[`../experiments/README.md`](../experiments/README.md).
