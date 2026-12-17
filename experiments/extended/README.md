# Additional analyses

These scripts analyze replay data beyond the core metrics and figures. Outputs are written under the ignored
`results/extended/` directory.

| Script | Purpose |
|---|---|
| `continuous_decode.py` | Decodes sequence order from a token stream without occurrence boundaries |
| `token_metrics.py` | Computes token-level metrics and supporting summaries |
| `tokenizer_baselines.py` | Compares the token stream with alternative tokenizers |
| `heldout_sequence.py` | Measures vocabulary behavior when a sequence is withheld from training |
| `train_without_rests.py` | Evaluates training from continuous sections |
| `mapping_ablation.py` | Measures the effect of removing terms from chord assignment |
| `additional/` | Other exploratory analyses |

## Selected figures

The figure PDFs and a compact replay snapshot are stored in [`../../reproducibility/`](../../reproducibility/).
Regenerate the two scripted figures from the repository root:

```powershell
python -B experiments/extended/make_figures.py
python -B experiments/extended/make_figures.py separability
```

By default, the script reads the included replay snapshot and writes PDFs and PNG previews to
`results/extended/figures/`. To use a newly computed result set, pass `--results-dir results/evaluation/results`.
The separability panel shows four occurrences per sequence; its histogram uses all eligible pairs across performances
and seeds. The generated figures include automated text-size and layout checks.

## Recompute analyses

Most scripts use the full replay set produced by `python -m temlim results`:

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
