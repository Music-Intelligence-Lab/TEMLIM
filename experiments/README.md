# Experiments

Scripts for evaluating recorded takes, generating figures and examining label-free parameter choices. Run commands from
the repository root.

| Script | What it computes | Output |
|---|---|---|
| `run_results.py` | Replays scored takes through the real-time engine in each workflow and computes movement, harmony and latency metrics | `results/evaluation/results/` |
| `summarize_results.py` | Tables and a report from a results directory | `tables/`, `REPORT.md` |
| `plot_results.py` | Figures and the data behind each figure | `figures/` |
| `method_figure.py` | Data plots for the system overview | `results/evaluation/figures/method/` |
| `label_free_tuning.py` | Segmenter, vocabulary and bootstrap parameter studies on development recordings | `results/development/tuning/` |
| `prior_size.py` | Held-out likelihood and BIC comparison for the prior covariance size | `results/development/prior_size/` |

```powershell
python -m temlim results
python -B experiments/run_results.py --only latency live
python -B experiments/summarize_results.py results/evaluation/results
python -B experiments/plot_results.py results/evaluation/results
python -B experiments/method_figure.py results/evaluation/results
python -B experiments/label_free_tuning.py --only segmenter bootstrap
python -B experiments/prior_size.py evaluation
```

`run_results.py` needs the kept takes in `data/library/takes/`: Record takes for training and annotated takes from the
other workflows for scoring. `--dev` runs the same passes on development recordings, leaving one recording out. Each
run stores the method fingerprint (`FREEZE.json`) with its outputs.

Additional analyses are documented in [`extended/`](extended/README.md); the selected figure PDFs and their stored
replay inputs are in [`../reproducibility/`](../reproducibility/).
