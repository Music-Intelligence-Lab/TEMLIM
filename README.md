# TEMLIM

**Movement Tokenization and Structure-Preserving Harmonic Mapping for Embodied Digital Musical Interfaces**

TEMLIM (Tokens of Embodied Motion for LIve Music) is a real-time system that learns a movement vocabulary from
unlabeled wearable sensor data and maps it to music in a structure-preserving manner. A causal segmenter divides the
continuous movement into strokes, each stroke is projected by PCA and assigned a discrete motion token by an online
Dirichlet-process Gaussian mixture (DP-GMM), and each token is mapped to a chord by matching the graph of token
transitions to the graph of chord progressions: frequent transitions between tokens become strong chord progressions
and distinct tokens keep distinct chords. The vocabulary can be trained on earlier recordings and frozen, adapted
during the performance, or built from nothing during the performance. The same engine runs live with two sensor
gloves and offline on recorded takes. Tokens are called *letters* in the code.

The case study is tutting, a dance style that organizes forearm and finger movement into angular poses and sharp
stops. The method only assumes movement that alternates between sub-movements and stops; other sensors and body parts
can be used by redefining the movement speed used for segmentation.

This repository contains the method, the performer application, the evaluation protocol and the scripts behind the
results of the paper, with the recordings they are computed from.

![System overview](docs/figures/overview.png)

*The glove data is segmented into strokes, each stroke is embedded and assigned a motion token by an online DP-GMM,
and the token is mapped to a chord. The images are taken from a 5 s excerpt of an evaluation performance. Equation
numbers refer to the paper.*

## Results

One performer composed three tutting sequences (A, B, C: 8, 7 and 10 sub-movements) and recorded 15 performances
(55 min, about 4,300 strokes): three in Record mode for training and twelve, in the four performance modes, for
evaluation. The sequence labels are never given to the model and only score its output. Each evaluation performance
is replayed from its sensor log through the real-time engine (five seeds).

| Question | Result |
|---|---|
| Same movements, same tokens? Sequences separated by rests, nearest neighbour under the normalized edit distance (Perform) | 0.97 (stroke count only 0.64, duration only 0.52, chance ≈ 0.3); 0.94 when each occurrence is compared only to earlier ones |
| Continuous dancing (no rests): order of the sequences decoded from the tokens with templates from other performances | 0.93 ± 0.04 over 12 performances (permuted template labels 0.46) |
| Vocabulary built during the performance | Teach and Teach (fresh space) as accurate as the trained vocabulary (0.96–1.00), with fewer tokens (17.5 and 8.5 vs 22.9) |
| New material: one sequence withheld from training, Perform + learn | about a third of the withheld sequence's strokes get new tokens (2 % for known sequences); tokens of known sequences stay mostly unchanged (AMI 0.84–0.93) |
| Chord assignment | chords keep 0.90 of the token entropy; mean progression score 0.77 vs 0.56 for a random assignment; each term of the objective is needed (ablation) |
| Latency | chord 97 ms (median) after the end of a stroke: 80 ms segmentation decision, 17 ms transport and computation; accents and continuous controllers 14 ms |

Limitations: one performer (one of the authors), one dance style, one day, and the same three sequences in training
and evaluation; segmentation parameters and chord weights were set by hand. The accuracies should be read as an
upper bound. We did not study how performers or listeners experience the instrument.

## Repository layout

- `temlim/` — Python package: real-time engine, movement model, music mapping and evaluation.
- `data/library/` — the paper's 15 recorded takes and trained model; see [data/README.md](data/README.md).
- `experiments/` — result analyses and figure-generation scripts; see [experiments/README.md](experiments/README.md).
- `paper/` — final figure PDFs and the small pinned replay snapshot used to regenerate Figs. 3–4.
- `docs/` — method, recording protocol, hardware and system overview.
- `tests/` — tests that run without gloves or a MIDI device.
- `tools/run_demo.py` — optional VS Code launch shortcut; the CLI examples below are the normal entry point.

## Installation

```powershell
git clone https://github.com/helenejabbour/TEMLIM.git
cd TEMLIM
pip install -e ".[figures]"
```

Requires Python 3.10 or later. Run commands from the repository root. The `figures` extra installs the plotting and
PDF-check dependencies. To use the live performer UI and glove connection, install the full requirements with
`pip install -r requirements.txt`.
MIDI output uses Windows multimedia API and a virtual port (loopMIDI) on Windows, CoreMIDI on macOS, and `dry-run`
elsewhere.

## Quick start

Replay a recorded take through the trained model, as fast as possible (no gloves needed). The replayed take, with its
chords and `music.mid`, goes to `data/library/trash/`, so the recorded takes stay unchanged:

```powershell
python -m temlim take --mode perform --model trained --replay data/library/takes/20261117-200153-493902_perform_Perform_2 --speed 0 --decide n
```

Performer application:

```powershell
python -m temlim app
```

Live dashboard for demonstrations: both hands' filtered channels side by side on fixed axes, the segmentation, the
tokens as they are decided, the chord lane with the key, the rest lane (cadence, modulation, release, home) and the
control lanes, plus the token space, the progression and the vocabulary. The take runs in its own process, so the
drawing never delays the MIDI. Space stops a take or starts a new one, F11 toggles full screen:

```powershell
python -m temlim demo --mode perform --model trained --midi winmm
python -m temlim demo --mode adapt --model trained --replay 20261117-200153-493902_perform_Perform_2 --loop
```

From the terminal with the gloves and sound through loopMIDI:

```powershell
python -m temlim take --mode record --label "rehearsal"
python -m temlim train --kept --name my_model
python -m temlim take --mode perform --model my_model --midi winmm
python -m temlim take --mode adapt --model my_model --midi winmm
python -m temlim take --mode teach --model my_model --midi winmm --save-model my_teach
python -m temlim take --mode teach --fresh-encoder --midi winmm
```

After each take the performer keeps or discards it; kept takes can train new models
(`python -m temlim library list | models | keep | discard | restore`).

## Method and live use

The method, performance modes and suggested DAW routing are documented in [docs/method.md](docs/method.md). The
recording protocol and glove setup are in [docs/recording_protocol.md](docs/recording_protocol.md) and
[docs/hardware.md](docs/hardware.md).

## Reproducing the paper results

The final figures are included in [paper/figures/](paper/figures/). Regenerate the two scripted figures from the
checked-in replay snapshot with:

```powershell
python -B experiments/clip27/make_figures.py
```

This writes `excerpt.pdf` and `separability.pdf` under `results/clip27/figures/`; it does not retrain the model.
Inputs and provenance are described in [paper/README.md](paper/README.md). To use a different results directory,
pass `--results-dir PATH`.

To recompute the analysis from the recordings, run:

```powershell
python -m temlim results
python -B experiments/paper_tables.py results/paper/results
python -B experiments/paper_figures.py results/paper/results
```

This replays the 15 included takes through the engine and writes generated results under the ignored `results/`
directory. Additional manuscript analyses and the script-to-result map are in
[experiments/clip27/README.md](experiments/clip27/README.md); the experiment overview is in
[experiments/README.md](experiments/README.md).

## Tests

```powershell
python -B tests/test_core.py
python -B tests/test_chords.py
python -B tests/test_method.py
python -B tests/test_transport.py
```

The tests need neither gloves nor a MIDI device; the real-data tests run when the development recordings are in
`data/recordings/`.

## Citation

Bibliographic metadata is intentionally omitted pending the camera-ready release.

## License

MIT, see [LICENSE](LICENSE).
