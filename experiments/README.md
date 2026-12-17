# Experiments

Scripts behind the results and the label-free parameter choices of the paper. Run them from the repository root.

| Script | What it computes | Output |
|---|---|---|
| `paper_results.py` | every scored take replayed through the real-time engine in the four workflows (5 seeds): letter metrics, count and duration baselines, seed stability, cross-take retrieval, harmony metrics, latency stages, replay of each live take in its own workflow | `results/paper/results/` |
| `paper_tables.py` | tables (CSV + LaTeX) and `REPORT.md` from `results.json` | `tables/`, `REPORT.md` |
| `paper_figures.py` | figures (PDF + PNG), the numbers behind each figure, generated captions | `figures/` |
| `method_figure.py` | the four data plots of the method figure (SVG): combined speed of one word, descriptor of one stroke, DP-GMM letter space, letter posterior | `results/paper/figures/method/` |
| `label_free_tuning.py` | stop confirmation and smoothing of the segmenter, vocabulary hyperparameters, trajectory points, bootstrap size of the fresh space, on the development recordings without labels | `results/development/tuning/` |
| `prior_size.py` | size G of the GMM behind the prior covariance: held-out likelihood vs BIC | `results/development/prior_size/` |

```powershell
python -m temlim results                       # same as: python -B experiments/paper_results.py
python -B experiments/paper_results.py --only latency live
python -B experiments/paper_tables.py results/paper/results
python -B experiments/paper_figures.py results/paper/results
python -B experiments/method_figure.py results/paper/results
python -B experiments/label_free_tuning.py --only segmenter bootstrap
python -B experiments/prior_size.py paper
```

`paper_results.py` needs the kept takes in `data/library/takes/`: the Record takes (training material) and the
annotated takes of the other workflows (scored). `--dev` runs the same passes on the development recordings,
leaving one recording out. Every run stores the method fingerprint (`FREEZE.json`) with its results.

## Paper-specific analyses

The additional paper figures, tables and analyses are documented in [`clip27/`](clip27/README.md). The final figure
PDFs and the pinned inputs to the two scripted camera-ready figures are in [`../paper/`](../paper/).
