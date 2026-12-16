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
│   ├── session.py            one take in one mode, offline training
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

## Performance modes

The performer chooses how much of the model is fixed before the performance. The *movement space* is the descriptor
scaling, the PCA projection and the prior covariance; the *vocabulary* is the set of tokens defined in that space.

| Mode | `--mode` | Movement space | Initial vocabulary | During the performance |
|---|---|---|---|---|
| Record | `record` | – | – | silent, logs the sensors (training material) |
| Perform | `perform` | trained | trained | frozen |
| Perform + learn | `adapt` | trained | trained | updated and extended |
| Teach | `teach --model <m>` | trained | empty | created and updated |
| Teach (fresh space) | `teach --fresh-encoder` | fitted on the first 96 strokes (silent until then) | fitted with it | updated and extended |

All modes share the segmenter, the assignment rule and the musical mapping.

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

**Mapping tokens to chords.** The assignment is treated as inexact graph matching: the tokens and the transitions
between them, counted on the training recordings, form one weighted graph, the chords and their progressions form a
second one, and the assignment should preserve the structure of the first in the second. A confirmed token sounds a
chord on a pad (channel 1) and a bass (channel 2). In a major key the chord set $\mathcal{C}$ holds 17 chords: the six
diatonic triads, their diatonic sevenths (Imaj7, ii7, iii7, IVmaj7, V7, vi7) and five triads borrowed from the
parallel minor (♭III, iv, v, ♭VI, ♭VII); they are defined relative to the key and follow it through modulations
(`temlim/music/chords.py`). Trained tokens are assigned chords by maximizing

$$J(\sigma)=H(\sigma)-U(\sigma)+V(\sigma),\qquad H(\sigma)=\beta\sum_{a\neq b}n_{ab}\,Q\big(\sigma(a),\sigma(b)\big),$$

where $n_{ab}$ counts how often a stroke of token $b$ directly follows one of token $a$ and $Q$ scores the root motion
(highest for the descending fifth, the descending third and the ascending second). $U$ penalizes many strokes sharing a
few chords, and $V$ is a prior that gives seventh and borrowed chords only to tokens with enough strokes (β = 4,
λ = 0.15, ρ_max = 0.5, e_min = 8 strokes; `temlim/music/placement.py`). A letter born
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
the real-time engine in the four modes (five seeds; one run for Teach on a fresh space) and writes `results/paper/results/` with `results.json`, the tables, the figures and `REPORT.md`. Every take,
model and result carries the method fingerprint of `FREEZE.json` (`python -m temlim freeze`).

This pass computes the token metrics per mode, the stroke-count and duration baselines, seed stability and the
latency. The continuous-dancing decoding, the comparison with other tokenizers (k-means, batch variational mixture,
DTW), the withheld-sequence experiment, the ablation of the chord assignment and the two data figures of the
manuscript are in [experiments/clip27/](experiments/clip27/README.md). They read the replays stored by the pass
above, and the README of that folder lists the script behind each figure, table and number of the manuscript:

```powershell
python -B experiments/clip27/make_figures.py     # Figs. 3 and 4 of the manuscript, in a few seconds
```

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
  title  = {Movement Tokenization and Structure-Preserving Harmonic Mapping for Embodied Digital Musical Interfaces},
  author = {Anonymous authors},
  year   = {2026},
  note   = {Under review}
}
```

## License

MIT, see [LICENSE](LICENSE).
