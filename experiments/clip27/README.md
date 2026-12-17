# Paper-specific analyses

These scripts produce additional paper figures, tables and analyses beyond `experiments/paper_results.py`,
`paper_tables.py` and `paper_figures.py`. Figure and table numbers refer to the current manuscript.

The final PDFs are in [`paper/figures/`](../../paper/figures/). The two scripted figures can be regenerated directly
from the pinned replay inputs in [`paper/replays/`](../../paper/replays/) without rerunning the model. Other analyses
use the full replay set produced by `python -m temlim results`. Generated files go under `results/clip27/`, which is
git-ignored. Run commands from the repository root.

## Figures of the manuscript

| Fig. | File | Content | Where it comes from |
|---|---|---|---|
| 1 | `Diagram.pdf` | system overview | Hand-assembled figure; its speed, descriptor, clusters and posterior panels are based on `experiments/method_figure.py`. |
| 2 | `strokes.pdf` | stroke segmentation on one performance | Final supplied figure; no generator is included in this repository. |
| 3 | `excerpt.pdf` | from movement to music on a 20 s excerpt | **`make_figures.py excerpt`**, using `fig_pipeline` from `experiments/paper_figures.py` and relabeling "letter" as "token". |
| 4 | `separability.pdf` | three occurrences of each sequence from one mixed section and distances across performances | **`make_figures.py separability`** |

```
python -B experiments/clip27/make_figures.py
python -B experiments/clip27/make_figures.py separability
```

Both commands use the pinned snapshot by default and write PDFs and PNG previews to `results/clip27/figures/`.
To use replays from a fresh full analysis instead, pass `--results-dir results/paper/results`.

Both generated figures run an automatic PDF lettering-size check. The excerpt is included at `1.5\linewidth`; the
separability figure is included at `\linewidth`. The source uses 6.5 pt text and verifies the final printed size.
The separability panel shows three occurrences per sequence; its histogram uses all eligible pairs from the six spaced
performances and five seeds. Its grayscale levels and token-cell fit are also checked in the script.

Other figures produced by `paper_figures.py` are not part of this manuscript.

## Tables of the manuscript

| Table | Content | Where it comes from |
|---|---|---|
| 1 | performance modes | description of the method, no script |
| 2 | progression score Q | constants of the method (`ROOT_MOTION` in `temlim/music/theory.py`) |
| 3 | token metrics per mode | **`token_metrics.py`**, block "Table 3". Tokens, accuracy, within, between and the two baselines are scores of `results.json` (written by `paper_results.py`) averaged over the six systematic performances. Subst. and Ins./del. are computed by `token_metrics.py` from the stored replays. |
| 4 | vocabulary growth when one sequence is withheld | **`heldout_sequence.py`** |
| 5 | chord assignment with one term removed | **`mapping_ablation.py`** |

## Numbers quoted in the text

| Statement | Script |
|---|---|
| Accuracy 0.97 against 0.64 from the number of strokes, 0.3 at random, 0.94 against earlier occurrences only | `token_metrics.py` (same values as `table_l1_modes` of `paper_tables.py`, rows "measured rests only") |
| Rests between occurrences, median 2.7 s | `token_metrics.py` |
| A little more than half of the variation between repetitions comes from the number of strokes | `token_metrics.py` (substitutions against insertions and deletions) |
| Continuous dancing: 0.93 ± 0.04 over twelve performances and 228 occurrences, 0.46 with permuted labels, 0.98 on the sections with rests | `continuous_decode.py` |
| A model trained only on the continuous sections reaches 0.98 and 0.92 | `train_without_rests.py` |
| Comparison with k-means, the batch fit of the mixture and DTW without tokens | `tokenizer_baselines.py` |
| Teach (fresh space): 27 dimensions fitted in about one second, 57 to 102 s before the first sound | `token_metrics.py` |
| Perform + learn: about three tokens created per performance, half of them removed | `token_metrics.py` |
| Withheld sequence: a third of the strokes of C on new tokens, 2 % for A and B, accuracy between 0.96 and 0.97 | `heldout_sequence.py` |
| Chord sequences identify the sequence with an accuracy of at least 0.97, 19 % of the strokes keep the chord | `token_metrics.py` |
| Information 0.90, 9 chords without the crowding term | `mapping_ablation.py` |
| Latency: 80 ms (30 ms after a stop, 110 ms otherwise), 17 ms on the host, 97 ms in total, 14 ms for the controllers | `paper_results.py` and `table_latency` of `paper_tables.py`, not this folder |
| 1.16 ± 0.08 strokes per sub-movement, replay identical to the live tokens in 10 of 12 performances | `paper_results.py` (`table_l1_modes`, `REPORT.md`), not this folder |

## Reproducing everything

The camera-ready excerpt and separability figures are the fast path above; their minimal pinned replays are checked
in. To regenerate the analyses that require every item and run, first recompute the full result set:

```
python -m temlim results                                 # results/paper/results/, about 15 min
python -B experiments/clip27/continuous_decode.py        # 1 min
python -B experiments/clip27/tokenizer_baselines.py      # 3 min
python -B experiments/clip27/token_metrics.py            # seconds, after tokenizer_baselines.py
python -B experiments/clip27/heldout_sequence.py         # 10 min
python -B experiments/clip27/train_without_rests.py      # 6 min
python -B experiments/clip27/mapping_ablation.py         # seconds
```

`continuous_decode.py` holds the paths and shared helpers imported by the other analyses. The full analysis commands
read/write under `results/`, not the pinned figure-input directory.

`paper/replays/results.json` is the published-run snapshot created on 23 November 2026 (method fingerprint
`28778950f74d`); it is the same result set used for the 27 November paper figures. The current repository fingerprint
`3710e9f8c455` records the rename-only successor, as noted in [`FREEZE.json`](../../FREEZE.json). The checked-in
snapshot contains the original `perform` replays for the six spaced performances and five seeds, plus the result
manifest. Inputs use relative paths; no external project directory is required. Other generated analyses may vary
slightly with Python and library versions.

## Not in the manuscript

`not_in_manuscript/` keeps four analyses that were run for the manuscript and left out of it.

| Script | What it answers |
|---|---|
| `heldout_timeline.py`, `heldout_figure.py` | timeline figure of the withheld-sequence test (`heldout.pdf`), set aside for the page limit; Table 4 reports the same test |
| `latency_reference.py` | segmentation latency with a reference that is defined for strokes ending in a stop: median 90 ms instead of 80 ms. The manuscript keeps the measure of `paper_results.py`. |
| `mixed_only.py` | the scores of Table 3 when the block section is left out of the scoring. It also prints how many occurrences are scored in each mode. |
| `complexity_ratios.py` | entropy rate and Lempel-Ziv complexity of the chords relative to the tokens, next to the entropy ratio of Table 5 |
