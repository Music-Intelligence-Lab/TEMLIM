"""Synthetic and real-data checks of the core modules (run: python -B tests/test_core.py).

Synthetic: LIVE3 codec (firmware byte layout, CRC, unit conversion), clock alignment, stroke segmenter on a
synthetic stroke train, vocabulary births/probation, music theory (P/L/R, voicing) and the chord engine, SMF writer.
Real data (read-only, skipped if absent): batch vs streaming front end on 20 s of Live_P01.
"""
import math
from pathlib import Path
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))

from motion_tokens.live.protocol import (ClockAligner, Converter, F_RESENT, crc16, decode, encode_samples,  # noqa: E402
                                  normalize_adc)
from motion_tokens.model.vocab import VocabParams, Vocabulary  # noqa: E402
from motion_tokens.music.engine import MusicEngine  # noqa: E402
from motion_tokens.music.midi import write_smf  # noqa: E402
from motion_tokens.music.theory import Key, nrt, nrt_path, triad_pcs, voice  # noqa: E402
from motion_tokens.signal.strokes import StrokeParams, segment  # noqa: E402

FAILS = []


def check(name, cond):
    print(("ok   " if cond else "FAIL ") + name)
    if not cond:
        FAILS.append(name)


def test_codec():
    rows = [(1000 + 10000 * i, 0.1 * i, -1.0, 0.98, 12.5, -3.0, 100.0, [100, 2000, 4095, 0, 1500], [0, 10, 20, 30, 4000])
            for i in range(6)]
    pkt = encode_samples("l", 123456, 1000, rows, flags=F_RESENT)
    check("codec length 12 + 6*34 + 2", len(pkt) == 218)
    p = decode(pkt)
    check("codec decode kind/hand/flags", p["kind"] == "samples" and p["hand"] == "l" and p["flags"] == F_RESENT)
    check("codec seq numbering", [r[0] for r in p["rows"]] == list(range(123456, 123462)))
    check("codec time 8 us resolution", all(abs(r[1] - (1000 + 10000 * i)) < 8 for i, r in enumerate(p["rows"])))
    bad = bytearray(pkt)
    bad[20] ^= 0xFF
    check("codec CRC rejects corruption", decode(bytes(bad))["kind"] == "error")
    info = dict(min_flex=[100] * 5, max_flex=[3000] * 5, min_press=[0] * 5, max_press=[4000] * 5)
    conv = Converter(info)
    x = conv(*p["rows"][2][2:6])
    check("units: accel g -> m/s^2", abs(x[0] - 0.2 * 9.80665) < 9.80665 / 4096 + 1e-9)
    check("units: gyro dps -> rad/s", abs(x[3] - 12.5 * math.pi / 180) < 1e-3)
    ref = lambda v, lo, hi: min(255, max(0, math.trunc((v - lo) * 255 / (hi - lo)))) / 255.0      # Arduino map/constrain
    same = all(abs(normalize_adc(v, 100, 3000) - ref(v, 100, 3000)) < 1e-12 for v in (0, 100, 1550, 2999, 3000, 4095))
    check("ADC normalisation = Arduino map/constrain of the calibration endpoints", same)
    check("crc16 CCITT test vector", crc16(b"123456789") == 0x29B1)


def test_clock():
    rng = np.random.default_rng(0)
    c = ClockAligner(window_s=5)
    dev = np.arange(0, 60, 0.01)
    host = 1000.0 + dev * (1 + 20e-6) + 0.004 + rng.exponential(0.01, len(dev))
    us = (dev * 1e6).astype(np.int64) % (2 ** 32)
    t = np.array([c.align(c.unwrap(int(u)), h) for u, h in zip(us, host)])
    err = (t - (1000.0 + dev * (1 + 20e-6) + 0.004))[3000:]
    check("clock: aligned time within 3 ms of truth (20 ppm drift, exp latency)", np.max(np.abs(err)) < 0.003)
    check("clock: monotonic", np.all(np.diff(t) > 0))


def test_strokes():
    fs = 100.0
    t = np.arange(0, 20, 1 / fs)
    w = np.zeros_like(t)
    for k in range(20):                         # 20 bell-shaped strokes of 0.4 s with 0.3 s holds in between
        c = 0.5 + k * 0.7
        w += 6 * np.exp(-0.5 * ((t - c) / 0.08) ** 2)
    g = dict(t=t, fs=fs, omega_l=w, omega_r=np.zeros_like(t), flex_rate_l=np.zeros_like(t), flex_rate_r=np.zeros_like(t))
    st = segment(g, StrokeParams())
    check(f"strokes: 20 synthetic strokes detected (got {len(st)})", len(st) == 20)
    lag = np.median([s.commit_t - (0.5 + k * 0.7 + 0.35) for k, s in enumerate(st)])
    check(f"strokes: commit within 0.15 s of the inter-stroke valley (median {lag:.3f} s)", abs(lag) < 0.15)


def test_vocab():
    rng = np.random.default_rng(1)
    centres = rng.normal(0, 4, (5, 6))
    seq = np.repeat(np.arange(5), 1)[None].repeat(30, 0).ravel()          # 0 1 2 3 4 0 1 2 3 4 ...
    X = centres[seq] + rng.normal(0, 0.3, (len(seq), 6))
    v = Vocabulary(6, VocabParams(), mu0=X.mean(0), sigma_w=0.09 * np.eye(6))
    lab = np.array([v.observe(x)["id"] for x in X])
    from sklearn.metrics import adjusted_rand_score
    check(f"vocab: recovers 5 letters (K={len(v.letters)}, ARI={adjusted_rand_score(seq, lab):.2f})",
          len(v.letters) == 5 and adjusted_rand_score(seq, lab) > 0.95)
    v2 = Vocabulary(6, VocabParams(probation_strokes=10), mu0=X.mean(0), sigma_w=0.09 * np.eye(6))
    for x in X[:20]:
        v2.observe(x)
    v2.observe(np.full(6, 30.0))                  # one-off outlier -> tentative letter
    for x in X[20:40]:
        v2.observe(x)
    check("vocab: a non-recurring letter expires (probation)", any(e["kind"] == "expire" for e in v2.events))
    vf = Vocabulary(6, VocabParams(), mu0=X.mean(0), sigma_w=0.09 * np.eye(6))
    vf.fit_batch(X)
    vf.frozen = True
    k0 = len(vf.letters)
    vf.observe(np.full(6, 30.0))
    check("vocab: frozen mode never births", len(vf.letters) == k0)


def test_theory():
    check("NRT: P(C) = c", nrt("P", 0, "maj") == (0, "min"))
    check("NRT: R(C) = a", nrt("R", 0, "maj") == (9, "min"))
    check("NRT: L(C) = e", nrt("L", 0, "maj") == (4, "min"))
    check("NRT: involutions", all(nrt(o, *nrt(o, 7, "maj")) == (7, "maj") for o in "PLR"))
    check("NRT: two common tones", all(len(set(triad_pcs(0, "maj")) & set(triad_pcs(*nrt(o, 0, "maj")))) == 2 for o in "PLR"))
    check("NRT path C -> F# ", nrt_path((0, "maj"), (6, "maj")) is not None)
    k = Key(0, "major")
    check("key: C major degrees", [k.roman(d) for d in range(7)] == ["I", "ii", "iii", "IV", "V", "vi", "viio"])
    km = Key(9, "minor")
    check("key: A minor dominant is major (E)", km.degree_triad(4) == (4, "maj"))
    for inv in (0, 1, 2):
        n = voice(triad_pcs(0, "maj"), inv)
        check(f"voicing: inversion {inv} bass pc", n[0] % 12 == triad_pcs(0, "maj")[inv])
    m = MusicEngine()
    acts = m.letter(0.0, dict(id=0, conf=0.9, tentative=False), closure=0.1, peak_omega=4)
    check("music: first letter = tonic", m.log[-1].roman == "I" and any(a[1] == "on" for a in acts))
    m.letter(0.5, dict(id=1, conf=0.9, tentative=False), closure=0.1, peak_omega=4)
    check("music: second letter by strongest root motion (IV)", m.log[-1].roman == "IV")
    n_before = len(m.log)
    m.letter(1.0, dict(id=5, conf=0.9, tentative=True), closure=0.1, peak_omega=4)
    check("music: tentative letter -> passing tone, no chord", m.log[-1].kind == "passing" and 5 not in m.degree)
    m.letter(1.5, dict(id=1, conf=0.2, tentative=False), closure=0.1, peak_omega=4)
    check("music: low confidence holds the chord", m.log[-1].kind == "hold")
    acts = m.stillness(10.0, 5.0)
    check("music: long hold -> cadence + modulation", any(e.kind == "modulation" for e in m.log))
    with tempfile.TemporaryDirectory() as d:
        write_smf(Path(d) / "x.mid", [(0.0, "on", 1, 60, 90), (0.5, "off", 1, 60), (0.6, "cc", 1, 74, 64)])
        b = (Path(d) / "x.mid").read_bytes()
        check("SMF: header and track", b[:4] == b"MThd" and b"MTrk" in b)


def test_frontend_real():
    from motion_tokens.paths import RECORDINGS
    if not (RECORDINGS / "Live_P01").exists():
        print("skip real-data front-end check (Live_P01 absent)")
        return
    from motion_tokens.data.recordings import load_recording
    from motion_tokens.signal.frontend import Grid, StreamingGrid
    rec = load_recording("P01")
    t0 = rec.span[0] + 30
    for h in rec.hands.values():
        m = (h.t >= t0) & (h.t <= t0 + 20)
        h.t, h.x, h.latency, h.seq = h.t[m], h.x[m], h.latency[m], h.seq[m]
    g = Grid(fs=100).run(rec)
    sg = StreamingGrid(fs=100)
    items = sorted([(h.t[k], i, h.t[k], h.x[k]) for i, h in enumerate(rec.hands.values()) for k in range(len(h.t))])
    rows = []
    for _, i, t, x in items:
        rows += sg.push(i, t, x)
    T = np.array([r[0] for r in rows if r[1] is not None])
    X = np.array([r[1] for r in rows if r[1] is not None])
    common, ia, ib = np.intersect1d(np.round(g["t"], 6), np.round(T, 6), return_indices=True)
    d = np.nanmax(np.abs(g["X"][ia][5:] - X[ib][5:]))
    check(f"front end: streaming == batch on 20 s of Live_P01 (max |diff| {d:.2e})", d < 1e-6)


if __name__ == "__main__":
    for f in (test_codec, test_clock, test_strokes, test_vocab, test_theory, test_frontend_real):
        f()
    print("OK" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
    sys.exit(1 if FAILS else 0)
