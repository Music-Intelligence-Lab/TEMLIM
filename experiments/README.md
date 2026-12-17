# Experiments

Scripts for evaluating recordings, generating plots and examining label-free parameter choices. Run commands from the
repository root.

| Script | Purpose | Output |
|---|---|---|
| `run_results.py` | Replays scored takes through the engine and computes movement, harmony and latency metrics | `results/evaluation/results/` |
| `summarize_results.py` | Builds tables and a report from evaluation output | Under the selected evaluation directory |
| `output_plots.py` | Generates the excerpt and separability figures from stored replays | Directly under `results/` |
| `extended/more_plots.py` | Generates six additional analysis plots | Directly under `results/` |
| `label_free_tuning.py` | Studies segmenter, vocabulary and bootstrap parameters | `results/development/tuning/` |
| `prior_size.py` | Compares held-out likelihood and BIC for prior covariance size | `results/development/prior_size/` |

```powershell
python -m temlim results
python -B experiments/summarize_results.py results/evaluation/results
python -B experiments/extended/more_plots.py results/evaluation/results
python -B experiments/output_plots.py
python -B experiments/label_free_tuning.py --only segmenter bootstrap
python -B experiments/prior_size.py evaluation
```

`run_results.py` requires kept takes in `data/library/takes/`: Record takes for training and annotated takes from the
other workflows for scoring. `--dev` runs the same passes on development recordings, leaving one recording out. The
additional analyses and their commands are documented in [`extended/`](extended/README.md).
