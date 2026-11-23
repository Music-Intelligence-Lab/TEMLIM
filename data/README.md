# Data layout

Recordings, takes and models are read from this folder (paths in `motion_tokens/paths.py`). Raw recordings are
read-only for the code; every derived output is written under `results/`.

```
data/
├── library/                          performer library (motion_tokens/library.py)
│   ├── inbox/<take>/                 a take that has just ended and awaits Keep / Discard
│   ├── takes/<take>/                 kept takes
│   ├── trash/<take>/                 discarded takes (recoverable)
│   ├── models/<name>.npz, <name>.json   trained letter models and their provenance
│   └── ble_cache.json                glove addresses (fast reconnect)
└── recordings/                       development recordings (optional)
    ├── Live_<name>/session_*_left.csv, session_*_right.csv, session_metadata.json
    └── <name>_structure.json         ground truth of a development recording
```

## Take folder

Written by `motion_tokens/live/engine.py` (`TakeLog`) and `motion_tokens/session.py`:

| File | Content |
|---|---|
| `raw.npz` | native samples per hand: aligned time, host arrival time, 16 channels, resent flag |
| `ticks.npz` | 50 Hz rows: combined speed, angular speed, dynamic acceleration, flexion, pressure, tilt, letter, confidence |
| `strokes.npz` | per committed stroke: trajectory descriptor `T`, `times` [start, end], `meta` [peak time, peak, commit time, finger closure, compute ms, letter, confidence], commit reason, tentative flag, new-letter probability, decision delay, bootstrap flag, letter after probation corrections |
| `chords.json` | one entry per harmonic decision (chord slot, Roman numeral, inversion, key, MIDI notes) |
| `midi.npz` | sent MIDI messages with their lateness, and the stale note-ons that were dropped |
| `events.jsonl` | accents, letter births, confirmations and expiries, calibration, movement-space fit |
| `music.mid` | the take as a Standard MIDI File |
| `summary.json`, `take.json` | counts, timing, link statistics; mode, model, chord slots, method fingerprint |
| `script.json`, `structure.json` | the recording script and the ground truth written by `annotate` (scripted takes only) |

The 16 channels of a hand are `ax ay az` (m/s²), `gx gy gz` (rad/s), `flex0..4` and `fsr0..4` (normalized to [0, 1]).

## Development recordings

One CSV per hand with the columns `device_unwrapped_us, host_time_s, seq, imu_valid, clock_valid, ax, ay, az, gx,
gy, gz, flex0..flex4, fsr0..fsr4` and optional `valid_flex*` / `valid_fsr*` flags (`motion_tokens/data/recordings.py`).
The names used by the development studies are listed in `motion_tokens/paths.py` (`GT_SESSIONS`, `UNLABELLED`).

## Ground truth

`structure.json` lists the sections of a take in order; each section has `start_s`, `end_s`, `phase` (block or
mixed), `spaced`, and its occurrences (`type`, `submovements`, and `start_s` / `end_s` where the boundaries are
measured from the rests). See `motion_tokens/eval/protocol.py` and `motion_tokens/data/structure.py`. Ground truth
is read only by the evaluation code.
