# TEMLIM

**Unsupervised Discovery of Movement Vocabulary for Live Movement-to-Music Interaction**

TEMLIM turns unlabeled wearable sensor data into discrete motion tokens (letters) during a performance and
uses them to steer harmony in real time. A causal segmenter cuts the sensor stream into strokes, an online
Dirichlet-process Gaussian mixture (DP-GMM) assigns each stroke a token without labels or a preset vocabulary size,
and a music response policy maps tokens, finger closure and stillness to MIDI. The same engine runs live with
two sensor gloves and offline on recorded takes.

This repository contains the complete method, the performer application, the evaluation protocol and the scripts
that produce the results of the paper, with the recordings they are computed from.

![System overview](docs/figures/overview.png)

*Sensor glove stream → combined speed and strokes → stroke descriptor → PCA embedding → DP-GMM tokens → token
posterior → token → chord → MIDI. Numbers in parentheses are the equations of the paper.*

## Results

On 12 held-out tutting performances (4 workflows, 5 seeds; `python -m temlim results`):

| | Result |
|---|---|
| Sequence retrieval from token strings (1-NN) | 0.90–0.92 across workflows (chance 0.28–0.31) |
| Sequence retrieval from chord strings (1-NN) | 0.88–0.92 (chance 0.28–0.31) |
| Root-motion quality $Q$ | 0.72–0.75 (random placement of the same tokens: 0.55–0.59) |
| Chord latency after the stroke ends (median) | 97 ms: 80 ms segmentation decision, 17 ms host processing |

## Contents

```
TEMLIM/
├── temlim/                   Python package
│   ├── signal/               causal front end, stroke segmentation, stroke descriptor
│   ├── model/                robust scaling + PCA embedding, online DP-GMM vocabulary, confidence temperature
│   ├── music/                chord set, letter -> chord placement, chord engine, neo-Riemannian modulation, MIDI
│   ├── live/                 real-time engine, LIVE3 glove protocol and BLE client, replay source, latency
│   ├── data/                 recording loader, ground-truth occurrences
│   ├── eval/                 recording protocol, take checks, replays, letter and music metrics
│   ├── ui/                   performer application (PyQt6)
│   ├── session.py            one take in one workflow, offline training
│   ├── library.py            takes and models
│   ├── freeze.py             method fingerprint
│   └── cli.py                command line (python -m temlim)
├── experiments/              paper results, tables, figures, label-free parameter studies
├── tests/                    synthetic and real-data tests
├── docs/                     recording protocol, sensor gloves, overview figure
└── data/library/            the 15 recorded takes of the paper and the trained model (data/README.md)
```

## Installation

```powershell
git clone https://github.com/helenejabbour/Motion-Tokens.git TEMLIM
cd TEMLIM
pip install -r requirements.txt
```

Run every command from the repository root (or install it in place with `pip install -e .[all]`, which adds the
`temlim` command). Tested with Python 3.14 on Windows 11. MIDI output to a DAW uses the Windows multimedia
API and a virtual port (loopMIDI); on macOS `--midi coremidi` creates a virtual MIDI source named `TEMLIM` that
the DAW lists as an input (`temlim/music/midi_mac.py`); elsewhere use `--midi dry-run`, which logs the MIDI messages and writes
`music.mid` for every take.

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

## Workflows

| Workflow | `--mode` | Vocabulary |
|---|---|---|
| Record | `record` | none; the system stays silent and logs the sensors (training material) |
| Perform | `perform` | trained letters, assignment only |
| Perform + learn | `adapt` | trained letters that keep learning: new letters can be born, letters refine |
| Teach, saved space | `teach --model <m>` | the trained movement space with an empty vocabulary |
| Teach, fresh space | `teach --fresh-encoder` | no model: silent for the first 96 strokes, then a movement space and an initial vocabulary are fitted on them, then as Perform + learn |

All workflows share the segmenter, the assignment rule and the response policy.

## Method

**Front end.** Both gloves are resampled onto a common 100 Hz grid and smoothed by causal second-order Butterworth
low-passes (12 Hz IMU, 8 Hz fingers); gaps longer than 0.1 s are not bridged and a glove silent for 0.25 s is marked
missing. Each grid row holds 32 channels (16 per hand).

**Strokes.** The combined speed

$$s_n=\sqrt{\textstyle\sum_{h\in\{L,R\}}\big(\lVert\boldsymbol{\omega}_{h,n}\rVert^2+\gamma^2\,\dot{\bar f}_{h,n}^{\,2}\big)},\qquad \gamma=4\ \mathrm{rad},$$

is smoothed (4 Hz) and segmented by a causal hysteresis peak–valley detector (prominence 0.6 rad/s, minimum peak
0.8 rad/s). A stroke runs from the preceding valley, or the exit from rest, to the next valley; it is committed when
the speed rises again or stays below max(0.35, 0.25 · peak) rad/s for 30 ms. Strokes last 0.12–2.5 s.
(`temlim/signal/strokes.py`)

**Descriptor and embedding.** A stroke is described by its 32 channels at 8 equally spaced instants (time-normalized),
robustly scaled (median, MAD) and weighted per sensor family, and projected by PCA keeping 95 % of the training
variance. (`temlim/signal/descriptors.py`, `temlim/pipeline.py`)

**Vocabulary.** Each stroke is assigned, one at a time, to an existing letter or a new one by maximum a posteriori
under a DP-GMM with full covariances and a Normal-Inverse-Wishart prior (α = 1, κ₀ = 0.05, ν₀ = D + 6). The prior
scale is set by the within-component covariance of a GMM fitted to the training embeddings; its size is chosen by
held-out likelihood across training recordings (one-SE rule, grid 4–64), or by BIC for the single-take fit of a fresh
space. A new letter stays tentative until a second stroke joins it within 40 strokes and is retired otherwise; the
vocabulary holds at most 36 letters. The confidence of a stroke is its letter's posterior probability at a temperature
fitted without labels on mined repetition pairs. (`temlim/model/`)

**Chord lane.** A confirmed token sounds a chord on a pad (channel 1) and a bass (channel 2). In a major key the
chord set holds the six diatonic triads, their diatonic sevenths (Imaj7, ii7, iii7, IVmaj7, V7, vi7) and five triads
borrowed from the parallel minor (♭III, iv, v, ♭VI, ♭VII); slots are defined relative to the key and follow it through
modulations (`temlim/music/chords.py`). Trained letters are placed by maximizing

$$J(\sigma)=H(\sigma)-U(\sigma)+C(\sigma),$$

where H rewards strong progressions between letters that follow each other in the training recordings, U penalizes
crowding of letters on the same chord, and C is a prior that gives seventh and borrowed chords only to letters with
enough strokes (β = 4, λ = 0.15, ρ_max = 0.5, e_min = 8 strokes; `temlim/music/placement.py`). A letter born
during a take is placed once, at its first full sounding, from the chord before it and its observed transitions to
placed letters. Placements never change, so a repeated sequence returns as the same progression. Finger closure at the
end of the stroke selects root position, first or second inversion (6/5 and 4/3 for sevenths) at the tertiles of the
training strokes' closure. Letters that share a chord get letter-specific top voices (chord tone r mod 3 on top for
the r-th letter on that chord, one octave higher for r ≥ 3). A stroke whose confidence is below 0.5
keeps the current chord; a tentative letter plays a passing tone. (`temlim/music/engine.py`)

**Stillness, accent and control lanes.** While the performer holds still, the harmony resolves to the tonic after
1.2 s, the key moves by a neo-Riemannian transformation of its tonic triad after 4 s (R and L alternately), the pad is
released after 6 s, and the home key returns after 12 s. A sharp stop (peak angular speed ≥ 3 rad/s falling to 45 %
within 0.15 s) plays an accent on the chord root (channel 3). Dynamic acceleration drives CC11, forearm tilt from the
rest pose drives CC74, and fingertip pressure switches the instrument through CC16 (50 Hz, 0.12 s smoothing).

## DAW mapping

| MIDI | Source | Suggested mapping |
|---|---|---|
| port `loopMIDI Port` | – | MIDI From of the tracks below |
| channel 1 | chord (upper voices) | pad, Instrument Rack with two chains |
| channel 2 | bass (inversion note, one octave lower) | bass |
| channel 3 | accent on each sharp stop | short percussive sound |
| CC 11 | dynamic acceleration | track volume |
| CC 74 | forearm tilt from the rest pose | filter cutoff |
| CC 16 | fingertip pressure (0 open / 127 pressed) | Instrument Rack chain selector |

## Reproducing the paper results

The recording and evaluation protocol is in [docs/recording_protocol.md](docs/recording_protocol.md), the scripts in
[experiments/](experiments/README.md):

```powershell
python -m temlim results
```

trains the letter model on the three Record takes in `data/library/takes/`, replays the twelve scored takes through
the real-time engine in the four workflows (five seeds; one run for Teach on a fresh space) and writes `results/paper/results/` with `results.json`, the tables, the figures and `REPORT.md`. Every take,
model and result carries the method fingerprint of `FREEZE.json` (`python -m temlim freeze`).

## Sensor gloves

The live instrument reads two gloves through the LIVE3 streaming mode of their firmware; the host side is in
`temlim/live/`. See [docs/hardware.md](docs/hardware.md).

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

```bibtex
@inproceedings{temlim,
  title  = {TEMLIM: Unsupervised Discovery of Motion Vocabularies for Live Harmonic Interaction},
  author = {Anonymous authors},
  year   = {2026},
  note   = {Under review}
}
```

## License

MIT, see [LICENSE](LICENSE).
