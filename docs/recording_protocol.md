# Recording and evaluation protocol

The evaluation takes follow scripts written before the recording (`motion_tokens/eval/protocol.py`). Ground truth
is used only to score the output; it never enters segmentation, training or model selection.

## Choreography

The performer composes short sequences of sub-movements (here A = 8, B = 7, C = 10 sub-movements). A sequence
performed once is an *occurrence*. A systematic take has three sections separated by breaks of about 7 s of
stillness:

| Section | Order | Between occurrences |
|---|---|---|
| block | each sequence several times in a row | about 2 s of stillness |
| mixed, spaced | sequences in seeded random order, each equally often | about 2 s of stillness |
| mixed, continuous | sequences in seeded random order | no pause |

For Teach on a fresh space the block section is replaced by a spaced bootstrap section (every sequence in turn, about
15 % more sub-movements than the 96 strokes the movement space is fitted on).
Freestyle takes are recorded without a script; their order is declared after the take.

## Session

```powershell
python -m motion_tokens plan --words A=8 B=7 C=10 --takes 3
```

writes one script and one cue sheet per take, and the ordered list of commands, to `results/paper/scripts/`
(`PLAN.md`). For every take:

1. The gloves run their gyroscope calibration (automatic; keep both gloves still on the table).
2. The performer holds the rest pose for 3 s, then follows the cue sheet.
3. `python -m motion_tokens check <take>` reports link statistics, transport latency, movement during the rest-pose
   estimate, commit reasons and, after annotation, strokes per declared sub-movement (thresholds in
   `motion_tokens/eval/qc.py`).
4. `python -m motion_tokens annotate <take>` writes the ground truth from the script and the rests of the take.

Order of the session:

| Workflow | Command | Role |
|---|---|---|
| Record | `take --mode record --script Record_k` | training material, not scored |
| (training) | `train --labels Record_1 Record_2 Record_3 --name trained` | label-free |
| Perform | `take --mode perform --model trained --script Perform_k --midi winmm` | scored |
| Perform + learn | `take --mode adapt --model trained --script PerformLearn_k --midi winmm` | scored |
| Teach, saved space | `take --mode teach --model trained --script TeachSaved_k --midi winmm` | scored |
| Teach, fresh space | `take --mode teach --fresh-encoder --script TeachFresh_k --midi winmm` | scored |

In every workflow except Record the MIDI output drives the DAW, so the performer hears the result while performing.

## Ground truth

- **Measured boundaries** (spaced sections): a rest is a stretch in which the logged combined speed (0.25 s moving
  average) stays below 0.35 rad/s for at least 1 s; an occurrence runs from the middle of the rest before it to the
  middle of the rest after it. The rest gate does not use the stroke segmenter, the letters or the music.
- **Estimated boundaries** (continuous sections): the section is split in proportion to the declared sub-movement
  counts, in stroke-index space (stroke-aligned).
- `annotate --merged`, `--drop` and `--join` record deviations from the script that the performer declares (two
  occurrences without a rest between them, a movement that belongs to no occurrence, a continuous section with rests
  inside).

## Scoring

`python -m motion_tokens results` (`experiments/paper_results.py`) replays every scored take from its sensor log
through the real-time engine in each of the four workflows, with five seeds for the only stochastic step (the GMM
behind the prior covariance; Teach on a fresh space uses a fixed random state and runs once). The letter model that
scores a take is trained, without labels, on the Record takes. Metrics are defined in `motion_tokens/eval/metrics.py`
and `motion_tokens/eval/music_metrics.py`; each test take is averaged over seeds, then the mean and standard
deviation over takes are reported.
