"""Action-to-sound latency (physical measurement; McPherson, Jack & Moro 2016, NIME 'Action-sound latency: are our
tools fast enough?').

Protocol (tap test): run a take in 'perform' mode (or any mode) with the accent lane on; tap the gloved hand
sharply on a table (the stop produces a hit and an accent note). Record ONE stereo file:
  left  = a microphone / contact microphone near the tap (acoustic onset of the physical event),
  right = the audio output of Ableton (loopback cable or the interface's loopback channel).
analyze_wav pairs each tap onset with the first unused synth onset 0 to <400 ms later by default, counts
unmatched events, and reports median, IQR, p95 and jitter (SD). With a mono file (one microphone hearing both
the tap and the loudspeaker), onsets are paired in time
order (tap, then synth), which needs taps at least min_gap s apart and a quiet room.
The internal chain (glove timestamp -> host arrival -> stroke commit / hit -> MIDI send) is logged per take and
reported by experiments/paper_results.py (transport, commit and MIDI lateness); the physical test adds the audio side
(driver buffer, synth, DAC) that the host cannot see.
"""
import numpy as np


def onsets(x, fs, thr_db=-30.0, min_gap=0.25, smooth_ms=2.0):
    x = np.asarray(x, float)
    x = x / max(np.max(np.abs(x)), 1e-12)
    n = max(1, int(fs * smooth_ms / 1000))
    env = np.convolve(np.abs(x), np.ones(n) / n, mode="same")
    floor = np.percentile(env, 50)
    thr = max(10 ** (thr_db / 20), 8 * floor)
    above = env > thr
    idx = np.flatnonzero(above[1:] & ~above[:-1]) + 1
    out, last = [], -np.inf
    for i in idx:
        if (i - last) / fs >= min_gap:
            out.append(i / fs)
            last = i
    return np.array(out)


def analyze_wav(path, min_gap=0.25, max_latency=0.4):
    from scipy.io import wavfile
    fs, data = wavfile.read(path)
    data = data.astype(float)
    if data.ndim == 2 and data.shape[1] >= 2:
        tap, syn = onsets(data[:, 0], fs, min_gap=min_gap), onsets(data[:, 1], fs, min_gap=min_gap)
        lat, used = [], set()
        for t in tap:
            later = [i for i in np.flatnonzero((syn >= t) & (syn < t + max_latency)) if i not in used]
            if len(later):
                used.add(later[0])
                lat.append(syn[later[0]] - t)
        unmatched = dict(unmatched_taps=len(tap) - len(lat), unmatched_synth=len(syn) - len(used))
        mode = "stereo (tap left, synth right)"
    else:
        x = data if data.ndim == 1 else data[:, 0]
        on = onsets(x, fs, min_gap=0.005)
        lat, i = [], 0
        while i + 1 < len(on):
            d = on[i + 1] - on[i]
            if 0.005 < d < max_latency:
                lat.append(d)
                i += 2
            else:
                i += 1
        mode = "mono (paired in time order)"
        unmatched = dict(unmatched_onsets=len(on) - 2 * len(lat), exploratory=True)
    lat = np.array(lat) * 1000
    if not len(lat):
        return dict(mode=mode, pairs=0, **unmatched)
    return dict(mode=mode, pairs=int(len(lat)), **unmatched, median_ms=float(np.median(lat)),
                iqr_ms=[float(np.percentile(lat, 25)), float(np.percentile(lat, 75))],
                p95_ms=float(np.percentile(lat, 95)), jitter_sd_ms=float(np.std(lat)), all_ms=lat.round(2).tolist())


# ---------------------------------------------------------------------------------------------- stages inside a take
def pct(a):
    """Percentile summary of a latency sample (ms); None when empty."""
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    if not len(a):
        return None
    return dict(n=int(len(a)), p50=float(np.percentile(a, 50)), p95=float(np.percentile(a, 95)),
                p99=float(np.percentile(a, 99)), max=float(a.max()), mean=float(a.mean()), sd=float(a.std()))


def stage_samples(times, meta, reason, decision_ms, midi=None, raw=None, pad_channels=(1, 2), accent_channel=3):
    """Latency samples (ms) of one take, per stage, from its log arrays (see live.engine.TakeLog).

    transport_left/right  host arrival - aligned sample time, i.e. BLE transport above the per-glove latency floor
                          (the floor itself is invisible to the host; only the tap test measures it)
    valley_to_commit      stroke commit - logged stroke end. For a stroke closed by the stop rule the logged end is
                          the running minimum, which is the commit tick itself while the speed still falls, so this
                          is not the detection delay; that delay is measured against the zero-phase reference
                          segmentation (eval.timing.commit_lag) and reported as 'commit'
    decision              host time of the letter/chord decision - commit time on the host clock (real-time runs)
    midi_stroke/accent/cc send time - action time on the host clock, for stroke-lane note-ons (chord or passing tone),
                          accent note-ons and control changes
    stroke_lateness       per stroke (NaN if it sent no note): lateness of its first note-on, aligned with times
    """
    out = {}
    for name, a in (raw or {}).items():
        if a is not None and len(a):
            ok = a[:, 18] == 0
            out[f"transport_{name}"] = (a[ok, 1] - a[ok, 0]) * 1000
    times, meta = np.asarray(times, float).reshape(-1, 2), np.asarray(meta, float).reshape(-1, 7)
    commit = (meta[:, 2] - times[:, 1]) * 1000
    out["valley_to_commit"] = commit
    out["decision"] = np.asarray(decision_ms, float) if decision_ms is not None else np.zeros(0)
    if midi is not None and len(midi):
        midi = np.asarray(midi, float)
        on = midi[:, 2] == 0
        key = np.round(midi[:, 0], 6)
        ckey = np.round(meta[:, 2], 6)
        stroke_on = on & np.isin(midi[:, 3], pad_channels) & np.isin(key, ckey)
        out["midi_stroke"] = midi[stroke_on, 1]
        out["midi_accent"] = midi[on & (midi[:, 3] == accent_channel), 1]
        out["midi_cc"] = midi[midi[:, 2] == 2, 1]
        first = {}
        for k, late in zip(key[stroke_on], midi[stroke_on, 1]):
            first[k] = min(first.get(k, np.inf), late)
        out["stroke_lateness"] = np.array([first.get(k, np.nan) for k in ckey], float)
    return out


def stage_summary(samples):
    return {k: pct(v) for k, v in samples.items() if k != "stroke_lateness"}


def take_latency(folder):
    """Stage samples of a saved take folder (strokes.npz, midi.npz, raw.npz)."""
    from pathlib import Path
    folder = Path(folder)
    if not (folder / "strokes.npz").exists():
        return {}
    with np.load(folder / "strokes.npz") as z:
        times, meta = z["times"], z["meta"]
        reason = z["reason"] if "reason" in z.files else None
        dec = z["decision_ms"] if "decision_ms" in z.files else None
    midi = None
    if (folder / "midi.npz").exists():
        with np.load(folder / "midi.npz") as z:
            midi = z["sent"]
    with np.load(folder / "raw.npz") as z:
        raw = dict(left=z["left"], right=z["right"])
    return stage_samples(times, meta, reason, dec, midi, raw)
