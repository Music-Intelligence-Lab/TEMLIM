# TEMLIM

**Movement Tokenization and Structure-Preserving Harmonic Mapping for Embodied Digital Musical Interfaces**

Most embodied digital musical interfaces require performers to define gestures through feature engineering or labeled
examples. In dance, a movement vocabulary can be hard to predefine and may depend on the performer. A system that
learns movement categories in real time can let performers shape the music while the vocabulary is still being learned.

TEMLIM (Tokens of Embodied Motion for LIve Music) learns a vocabulary from unlabeled wearable-sensor data. It segments
sensor channels into strokes and assigns tokens with an online Bayesian nonparametric mixture. The vocabulary can be
trained on earlier recordings and frozen, adapted during a performance, or built from nothing during the performance.
Each token is mapped to a chord by matching token transitions to chord progressions, preserving structure in the
movement. The approach can also be used with other sensors and body parts by redefining the movement speed used for
segmentation.

The case study is tutting, a dance style that organizes forearm and finger movement into angular poses and sharp
stops. The method assumes movement that alternates between sub-movements and stops.

![System overview](docs/figures/overview.png)

*Sensor data is segmented into strokes, embedded and assigned motion tokens, then mapped to chords. The examples are
from a short evaluation performance.*

## Recording setup

One performer composed three tutting sequences (A, B and C, with 8, 7 and 10 sub-movements) and recorded 15
performances (55 minutes, about 4,300 strokes). Three Record performances form the training set; twelve performances
form the evaluation set. Six evaluation performances follow a script, and six are freestyle. The scripted performances
include sections with rests between occurrences and sections where the sequences alternate continuously.

## Contributions

The system combines kinematic segmentation, PCA and a Dirichlet-process mixture in a causal pipeline where movement
tokens are learned without labels and the vocabulary can grow. It maps tokens to chords with a structure-preserving
assignment that matches token-transition and chord-progression graphs.

## Limitations

All recordings come from one performer, one dance style and one day, and the training and evaluation sets share the
same three sequences. Segmentation parameters and chord-assignment weights were set by hand on development recordings
of the same style. The 97% accuracy is an upper bound; performance may be lower for other performers, styles or
choreographies, and the performer's prior knowledge may affect results. New material was tested only by withholding
one sequence. Batch clustering was slightly more accurate than the online mixture, whose advantage is that its
vocabulary can grow. Segmentation assumes stops or clear speed changes, which may not hold in more continuous dance.
Latency measurements end at MIDI output and exclude audio output. Performer experience, including learning which
movement triggers which chord, was not studied.

## Repository layout

- `temlim/` — real-time engine, movement model, music mapping and evaluation.
- `data/library/` — recorded takes and trained model; see [data/README.md](data/README.md).
- `experiments/` — analysis and figure-generation scripts; see [experiments/README.md](experiments/README.md).
- `reproducibility/` — figure PDFs and stored replay inputs for regenerating selected figures.
- `Local/` — ignored local configuration, including private glove addresses.
- `docs/` — method, recording protocol, hardware and system overview.
- `tests/` — checks that run without gloves or a MIDI device.
- `tools/run_demo.py` — optional VS Code launch shortcut.

## Installation

```powershell
git clone https://github.com/helenejabbour/TEMLIM.git
cd TEMLIM
pip install -e ".[figures]"
```

Requires Python 3.10 or later. Run commands from the repository root. The `figures` extra installs plotting and PDF
validation dependencies. To use the live performer UI and glove connection, install the full requirements with
`pip install -r requirements.txt`.

MIDI output uses Windows multimedia API and a virtual port (loopMIDI) on Windows, CoreMIDI on macOS, and `dry-run`
elsewhere.

## Quick start

Replay a recorded take through the trained model, as fast as possible (no gloves needed). The replayed take, with its
chords and `music.mid`, goes to `data/library/trash/`, so the recorded takes stay unchanged:

```powershell
python -m temlim take --mode perform --model trained --replay data/library/takes/20261117-200153-493902_perform_Perform_2 --speed 0 --decide n
```

Start the performer application:

```powershell
python -m temlim app
```

For a live dashboard or a terminal session with the gloves and sound routed through loopMIDI:

```powershell
python -m temlim demo --mode perform --model trained --midi winmm
python -m temlim take --mode record --label "rehearsal"
python -m temlim train --kept --name my_model
python -m temlim take --mode perform --model my_model --midi winmm
python -m temlim take --mode adapt --model my_model --midi winmm
python -m temlim take --mode teach --model my_model --midi winmm --save-model my_teach
python -m temlim take --mode teach --fresh-encoder --midi winmm
```

After each take the performer keeps or discards it. Kept takes can train models:
`python -m temlim library list | models | keep | discard | restore`.

## Method and live use

The method, performance modes and suggested DAW routing are documented in [docs/method.md](docs/method.md). The
recording protocol and glove setup are in [docs/recording_protocol.md](docs/recording_protocol.md) and
[docs/hardware.md](docs/hardware.md).

## Reproducing results

Recompute the analysis from the kept, annotated recordings:

```powershell
python -m temlim results
python -B experiments/summarize_results.py results/evaluation/results
python -B experiments/plot_results.py results/evaluation/results
```

The command replays the recordings through the engine and writes generated outputs under the ignored `results/`
directory. To regenerate the selected figures from the included stored replays without retraining:

```powershell
python -B experiments/extended/make_figures.py
```

See [reproducibility/README.md](reproducibility/README.md) for the stored inputs and
[experiments/README.md](experiments/README.md) for the analysis workflow.

## License

MIT, see [LICENSE](LICENSE).
