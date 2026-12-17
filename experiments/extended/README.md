# Additional analyses

These scripts analyze replay data beyond the core metrics. Generated analysis data is stored under
`results/extended/`; figure files from `more_plots.py` are written directly to `results/`.

| Script | Purpose |
|---|---|
| `continuous_decode.py` | Decodes sequence order from a token stream without occurrence boundaries |
| `token_metrics.py` | Computes token-level metrics and supporting summaries |
| `tokenizer_baselines.py` | Compares the token stream with alternative tokenizers |
| `heldout_sequence.py` | Measures vocabulary behavior when a sequence is withheld from training |
| `train_without_rests.py` | Evaluates training from continuous sections |
| `mapping_ablation.py` | Measures the effect of removing terms from chord assignment |
| `more_plots.py` | Generates six additional figures directly under `results/` |
| `additional/` | Other exploratory analyses |

## Selected figures

The compact replay snapshot used by `output_plots.py` is stored in
[`../../reproducibility/`](../../reproducibility/). From the repository root, regenerate the four PDF/PNG outputs:

```powershell
python -B experiments/output_plots.py
python -B experiments/output_plots.py separability
```

By default, the script reads the included snapshot. The four outputs are written directly to `results/`:
`excerpt.pdf`, `excerpt.png`, `separability.pdf` and `separability.png`. To use a newly computed result set, pass
`--results-dir results/evaluation/results`. The separability panel shows four occurrences per sequence; its histogram
uses all eligible pairs across performances and seeds. Text-size and layout checks run automatically.

## Recompute analyses

Most scripts use the full replay set produced by `python -m temlim results`. Generate the six additional plots with:

```powershell
python -B experiments/extended/more_plots.py results/evaluation/results
```

They are saved directly under `results/`; their data tables and captions remain alongside the selected evaluation
directory. Other analysis commands are:

```powershell
python -B experiments/extended/continuous_decode.py
python -B experiments/extended/tokenizer_baselines.py
python -B experiments/extended/token_metrics.py
python -B experiments/extended/heldout_sequence.py
python -B experiments/extended/train_without_rests.py
python -B experiments/extended/mapping_ablation.py
```

`continuous_decode.py` defines shared paths and helpers used by the other analyses. Generated outputs can vary
slightly with Python and library versions.
