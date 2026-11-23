# Data

`data/library/` holds the recordings of the paper: 15 takes of one performer with two sensor gloves
(55 min in total), recorded on 17 November 2026, and the letter model trained on the three Record takes.

| Take | Workflow | Minutes | Strokes | Ground truth |
|---|---|---|---|---|
| `20261117-095956-034978_record_Record_1` | Record | 3.9 | 324 | yes |
| `20261117-100709-251620_record_Record_2` | Record | 4.1 | 317 | yes |
| `20261117-102310-969336_record_Record_3` | Record | 2.6 | 271 | yes |
| `20261117-180213-737458_perform_Perform_1` | Perform | 4.6 | 314 | yes |
| `20261117-181216-570403_perform_Perform_3` | Perform | 2.5 | 173 | yes |
| `20261117-200153-493902_perform_Perform_2` | Perform | 4.2 | 315 | yes |
| `20261117-203255-667388_adapt_PerformLearn_1` | Perform + learn | 4.1 | 324 | yes |
| `20261117-203856-097048_adapt_PerformLearn_2` | Perform + learn | 3.8 | 322 | yes |
| `20261117-211336-127139_adapt_PerformLearn_3` | Perform + learn | 3.9 | 324 | yes |
| `20261117-212201-698691_teach_TeachSaved_1` | Teach, saved space | 2.6 | 234 | yes |
| `20261117-212500-261021_teach_TeachSaved_2` | Teach, saved space | 3.0 | 238 | yes |
| `20261117-212819-174732_teach_TeachSaved_3` | Teach, saved space | 2.4 | 172 | yes |
| `20261117-215740-530503_teach_TeachFresh_1` | Teach, fresh space | 5.4 | 365 | yes |
| `20261117-220412-547501_teach_TeachFresh_2` | Teach, fresh space | 4.5 | 352 | yes |
| `20261117-220902-928524_teach_TeachFresh_3` | Teach, fresh space | 3.2 | 267 | yes |

- The three Record takes are the training material; the twelve other takes are scored
  (`python -m motion_tokens results`, see `experiments/README.md`).
- `models/trained.npz` is the model the Perform, Perform + learn and Teach (saved space) takes were performed with.
  `python -m motion_tokens results` retrains it from the Record takes for every seed; the stored copy is used for the
  replay of each take in its own workflow and for the quick start.
- `raw.npz` holds every native sensor sample as received. `script.json` is the script written before the take,
  `structure.json` the ground truth written by `annotate`; the other files were written by the engine during the take.

## Layout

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
