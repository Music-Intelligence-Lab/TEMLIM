# CLIP 2027 manuscript: figures, tables and numbers

Scripts behind the manuscript "Movement Tokenization and Structure-Preserving Harmonic Mapping for Embodied Digital
Musical Interfaces" (CLIP workshop at AAAI-27, submitted on 28 November 2026), in addition to
`experiments/paper_results.py`, `paper_tables.py` and `paper_figures.py`. Figure and table numbers are those of the
submitted version.

Every script reads the recordings in `data/library/` and the replays that `python -m temlim results` stores in
`results/paper/results/`. Everything they write goes to `results/clip27/`, which git ignores like the other results.
Run them from the repository root.

## Figures of the manuscript

| Fig. | File | Content | Where it comes from |
|---|---|---|---|
| 1 | `Diagram.pdf` | system overview | Assembled by hand in PowerPoint. Its four data panels (speed, descriptor, clusters, posterior) are the plots that `experiments/method_figure.py` describes. The equation numbers printed on it are replaced in the LaTeX source by a TikZ overlay. |
| 2 | `strokes.pdf` | stroke segmentation on one performance | A Matplotlib figure of 27 November. No script of this repository writes it at the commit this folder was added on. |
| 3 | `excerpt.pdf` | from movement to music on a 20 s excerpt | **`make_figures.py excerpt`**. It calls `fig_pipeline` of `experiments/paper_figures.py` unchanged (the former `fig1_pipeline`) and only renames the row "letter" to "token". |
| 4 | `separability.pdf` | separation of the three sequences by their tokens | **`make_figures.py separability`** |

```
python -B experiments/clip27/make_figures.py                  # both, into results/clip27/figures/ (PDF and PNG)
python -B experiments/clip27/make_figures.py separability     # one of them
```

Both figures are drawn from the stored replays in a few seconds, nothing is recomputed.

Font sizes, for the camera-ready version:

- Fig. 3 takes all its sizes from `experiments/paper_figures.py`: the `plt.rcParams.update` block near the top
  (`font.size`, `axes.labelsize`, `legend.fontsize`, `xtick.labelsize`, `ytick.labelsize`) and the explicit
  `fontsize=` arguments inside `fig_pipeline`. The manuscript includes it at `0.8\linewidth`, so it is printed at 0.8
  times these sizes.
- Fig. 4 uses the same `rcParams` and the explicit `fontsize=` arguments inside `separability()` in `make_figures.py`
  (5.6 pt for the token letters, 6.4 pt for the labels of panels b and c). Its panels are placed by hand with
  `fig.add_axes` and the figure is 2.0 in high (`H`), so check for overlaps after changing the sizes. It is included
  at `\linewidth`, so it is printed at the sizes of the script.
- Both figures are 4.8 in wide (`W` in `paper_figures.py`), the LNCS text width.

The figures `fig2` to `fig6` of `paper_figures.py` are not in the manuscript.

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

```
python -m temlim results                                 # results/paper/results/, about 15 min
python -B experiments/clip27/continuous_decode.py        # 1 min
python -B experiments/clip27/tokenizer_baselines.py      # 3 min
python -B experiments/clip27/token_metrics.py            # seconds, after tokenizer_baselines.py
python -B experiments/clip27/heldout_sequence.py         # 10 min
python -B experiments/clip27/train_without_rests.py      # 6 min
python -B experiments/clip27/mapping_ablation.py         # seconds
python -B experiments/clip27/make_figures.py             # seconds
```

`continuous_decode.py` also holds the paths and the helpers that the other scripts import.

The numbers of the manuscript come from a run of `python -m temlim results` on 27 November 2026 (method fingerprint
`3710e9f8c455`, macOS, Python 3.10, numpy 1.26, scikit-learn 1.7). On 16 December 2026 every script of this folder
was run again from here on those stored results: the JSON outputs were identical to the ones behind the submission
and `excerpt.png` and `separability.png` were identical pixel for pixel. On another machine or with other library
versions the last digit of a number may differ.

## Not in the manuscript

`not_in_manuscript/` keeps four analyses that were run for the manuscript and left out of it.

| Script | What it answers |
|---|---|
| `heldout_timeline.py`, `heldout_figure.py` | timeline figure of the withheld-sequence test (`heldout.pdf`), set aside for the page limit; Table 4 reports the same test |
| `latency_reference.py` | segmentation latency with a reference that is defined for strokes ending in a stop: median 90 ms instead of 80 ms. The manuscript keeps the measure of `paper_results.py`. |
| `mixed_only.py` | the scores of Table 3 when the block section is left out of the scoring. It also prints how many occurrences are scored in each mode. |
| `complexity_ratios.py` | entropy rate and Lempel-Ziv complexity of the chords relative to the tokens, next to the entropy ratio of Table 5 |
