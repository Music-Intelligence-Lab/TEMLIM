# Method and live use

TEMLIM learns a movement vocabulary from wearable sensor data and maps the vocabulary to chords while preserving
transition structure. Tokens are called *letters* in the code.

## Performance modes

The *movement space* is the descriptor scaling, PCA projection and prior covariance; the *vocabulary* is the set of
letters defined in that space.

| Mode | `--mode` | Movement space | Initial vocabulary | During the performance |
|---|---|---|---|---|
| Record | `record` | – | – | silent, logs the sensors (training material) |
| Perform | `perform` | trained | trained | frozen |
| Perform + learn | `adapt` | trained | trained | updated and extended |
| Teach | `teach --model <m>` | trained | empty | created and updated |
| Teach (fresh space) | `teach --fresh-encoder` | fitted on the first 96 strokes (silent until then) | fitted with it | updated and extended |

All modes share the segmenter, assignment rule and musical mapping.

## Method

**Front end.** Both gloves are resampled onto a common 100 Hz grid and smoothed by causal second-order Butterworth
low-passes (12 Hz IMU, 8 Hz fingers); gaps longer than 0.1 s are not bridged and a glove silent for 0.25 s is marked
missing. Each grid row holds 32 channels (16 per hand).

**Strokes.** The combined speed

$$s_n=\sqrt{\textstyle\sum_{h\in\{L,R\}}\big(\lVert\boldsymbol{\omega}_{h,n}\rVert^2+\gamma^2\,\dot{\bar f}_{h,n}^{\,2}\big)},\qquad \gamma=4\ \mathrm{rad},$$

is smoothed (4 Hz) and segmented by a causal hysteresis peak–valley detector (prominence 0.6 rad/s, minimum peak
0.8 rad/s). A stroke runs from the preceding valley, or the exit from rest, to the next valley; it is committed when
the speed rises again or stays below max(0.35, 0.25 · peak) rad/s for 30 ms. Strokes last 0.12–2.5 s
(`temlim/signal/strokes.py`).

**Descriptor and embedding.** A stroke is described by its 32 channels at 8 equally spaced instants (time-normalized),
robustly scaled (median, MAD) and weighted per sensor family, then projected by PCA keeping 95 % of the training
variance (`temlim/signal/descriptors.py`, `temlim/pipeline.py`).

**Vocabulary.** Each stroke is assigned, one at a time, to an existing letter or a new one by maximum a posteriori
under a DP-GMM with full covariances and a Normal-Inverse-Wishart prior (α = 1, κ₀ = 0.05, ν₀ = D + 6). The prior
scale is set by the within-component covariance of a GMM fitted to the training embeddings; its size is chosen by
held-out likelihood across training recordings (one-SE rule, grid 4–64), or by BIC for the single-take fit of a fresh
space. A new letter stays tentative until a second stroke joins it within 40 strokes and is retired otherwise; the
vocabulary holds at most 36 letters. The confidence of a stroke is its letter's posterior probability at a temperature
fitted without labels on mined repetition pairs (`temlim/model/`).

**Mapping tokens to chords.** The assignment is treated as inexact graph matching: the tokens and transitions between
them, counted on the training recordings, form one weighted graph; the chords and their progressions form a second.
The assignment should preserve the structure of the first graph in the second. A confirmed token sounds a chord on a
pad (channel 1) and a bass (channel 2). In a major key the chord set contains 17 chords: six diatonic triads, their
diatonic sevenths (Imaj7, ii7, iii7, IVmaj7, V7, vi7) and five triads borrowed from the parallel minor (♭III, iv, v,
♭VI, ♭VII). Chords are defined relative to the key and follow it through modulations (`temlim/music/chords.py`).

Trained tokens are assigned chords by maximizing

$$J(\sigma)=H(\sigma)-U(\sigma)+V(\sigma),\qquad H(\sigma)=\beta\sum_{a\neq b}n_{ab}\,Q\big(\sigma(a),\sigma(b)\big),$$

where $n_{ab}$ counts how often a stroke of token $b$ directly follows one of token $a$ and $Q$ scores the root motion
(highest for the descending fifth, descending third and ascending second). $U$ penalizes many strokes sharing a few
chords, and $V$ is a prior that gives seventh and borrowed chords only to tokens with enough strokes (β = 4,
λ = 0.15, ρ_max = 0.5, e_min = 8 strokes; `temlim/music/placement.py`). A letter born during a take is placed once,
at its first full sounding, from the chord before it and its observed transitions to placed letters. Placements never
change. Finger closure selects root position, first or second inversion at the tertiles of the training strokes'
closure. Letters that share a chord get letter-specific top voices. A stroke whose confidence is below 0.5 keeps the
current chord; a tentative letter plays a passing tone (`temlim/music/engine.py`).

**Stillness, accent and control lanes.** While the performer holds still, the harmony resolves to the tonic after
1.2 s, the key moves by a neo-Riemannian transformation of its tonic triad after 4 s (R and L alternately), the pad is
released after 6 s, and the home key returns after 12 s. A sharp stop plays an accent on the chord root (channel 3).
Dynamic acceleration drives CC11, forearm tilt from the rest pose drives CC74, and fingertip pressure switches the
instrument through CC16.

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
