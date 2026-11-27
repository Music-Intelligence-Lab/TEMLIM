"""LIVE3 packet codec (host side) for the glove firmware's streaming mode (Wireless-Gluvn firmware).

0xB3 samples  [type][hand][flags][n][seq0 u32][t0_us u32] n x {dt u16 (8 us), ax ay az i16 (g*4096),
              gx gy gz i16 (dps*16), flex0..4 u16 ADC, fsr0..4 u16 ADC} [crc16]
0xB4 status   [type][hand][battery][queue_high][dropped u16][retries u16][reconnects u16][skipped u16][seq u32]
              [conn_interval_us/10 u16][mtu u16][crc16]
0xB5 info     [type][hand][part][parts][len][utf-8 ...][crc16]
Little-endian; CRC16-CCITT (0x1021, init 0xFFFF) over all preceding bytes.
Conversion to the recording units is the one of the glove capture software (Converter, normalize_adc):
accel g * 9.80665 (m/s^2), gyro dps * pi/180 (rad/s), ADC -> trunc((v - lo) * 255 / (hi - lo)) clamped / 255.
"""
import json
import math
import struct

import numpy as np

PKT_SAMPLES, PKT_STATUS, PKT_INFO = 0xB3, 0xB4, 0xB5
F_RESENT, F_SKIPPED, F_LOWBAT, F_IMU_STALE, F_RESUMED = 1, 2, 4, 8, 16
SAMPLE_BYTES, HEADER_BYTES = 34, 12
G = 9.80665


def crc16(data):
    c = 0xFFFF
    for b in data:
        c ^= b << 8
        for _ in range(8):
            c = ((c << 1) ^ 0x1021) if c & 0x8000 else (c << 1)
            c &= 0xFFFF
    return c


def encode_samples(hand, seq0, t0_us, samples, flags=0):
    """samples: list of (t_us, ax, ay, az [g], gx, gy, gz [dps], flex[5] ADC, fsr[5] ADC). Firmware mirror (tests)."""
    out = bytearray([PKT_SAMPLES, ord(hand), flags, len(samples)]) + struct.pack("<II", seq0 & 0xFFFFFFFF, t0_us & 0xFFFFFFFF)
    for s in samples:
        t, imu, flex, fsr = s[0], s[1:7], s[7], s[8]
        dt = min(65535, ((t - t0_us) & 0xFFFFFFFF) // 8)
        vals = [int(max(-32768, min(32767, round(v * (4096 if i < 3 else 16))))) for i, v in enumerate(imu)]
        out += struct.pack("<H6h5H5H", dt, *vals, *flex, *fsr)
    out += struct.pack("<H", crc16(out))
    return bytes(out)


def decode(data):
    """-> dict(kind, ...) or dict(kind='error', reason)."""
    data = bytes(data)
    if len(data) < 4:
        return dict(kind="error", reason="short")
    if crc16(data[:-2]) != struct.unpack("<H", data[-2:])[0]:
        return dict(kind="error", reason="crc")
    t = data[0]
    if data[1] not in (ord('l'), ord('r')):
        return dict(kind="error", reason="hand")
    if t == PKT_SAMPLES:
        n = data[3]
        if not 1 <= n <= 6 or len(data) != HEADER_BYTES + n * SAMPLE_BYTES + 2:
            return dict(kind="error", reason="length")
        seq0, t0 = struct.unpack("<II", data[4:12])
        rows = []
        for i in range(n):
            o = HEADER_BYTES + i * SAMPLE_BYTES
            v = struct.unpack("<H6h5H5H", data[o:o + SAMPLE_BYTES])
            rows.append(((seq0 + i) & 0xFFFFFFFF, (t0 + v[0] * 8) & 0xFFFFFFFF, v[1:4], v[4:7], v[7:12], v[12:17]))
        return dict(kind="samples", hand=chr(data[1]), flags=data[2], seq0=seq0, n=n, rows=rows)
    if t == PKT_STATUS and len(data) == 22:
        b = data
        dropped, retries, reconnects, skipped = struct.unpack("<HHHH", b[4:12])
        seq, ci, mtu = struct.unpack("<IHH", b[12:20])
        return dict(kind="status", hand=chr(b[1]), battery=b[2], queue_high=b[3], dropped=dropped, retries=retries,
                    reconnects=reconnects, skipped=skipped, seq=seq, conn_interval_us=ci * 10, mtu=mtu)
    if t == PKT_INFO:
        if len(data) < 7:
            return dict(kind="error", reason="length")
        part, parts, n = data[2], data[3], data[4]
        if not 1 <= parts <= 64 or part >= parts or len(data) != n + 7:
            return dict(kind="error", reason="info framing")
        return dict(kind="info", hand=chr(data[1]), part=part, parts=parts, text=data[5:5 + n].decode("utf-8", "replace"))
    return dict(kind="error", reason=f"type {t:#x}")


def normalize_adc(value, low, high, pressure=False):
    """ADC normalisation by the per-finger calibration endpoints, as in the glove capture software (Arduino
    map/constrain)."""
    if not 0 <= value <= 4095 or low == high or (pressure and low > high):
        return math.nan
    mapped = math.trunc((value - low) * 255 / (high - low))
    return min(255, max(0, mapped)) / 255.0


class Converter:
    """Raw LIVE3 sample -> 16-channel physical vector in recording units."""

    def __init__(self, info):
        self.info = info
        self.cal = {k: info[k] for k in ("min_flex", "max_flex", "min_press", "max_press")}
        for key, values in self.cal.items():
            if len(values) != 5 or not all(np.isfinite(v) and 0 <= v <= 4095 for v in values):
                raise ValueError(f"LIVE3_INFO: invalid {key}; expected five 12-bit ADC values")
        for i in range(5):
            if self.cal['min_flex'][i] == self.cal['max_flex'][i] or self.cal['min_press'][i] >= self.cal['max_press'][i]:
                raise ValueError(f"LIVE3_INFO: degenerate calibration at finger {i}")
        for key in ('acc_lsb_per_g', 'gyro_lsb_per_dps'):
            value = info.get(key, 4096 if key == 'acc_lsb_per_g' else 16)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"LIVE3_INFO: invalid {key}")

    def __call__(self, acc_raw, gyr_raw, flex, fsr):
        x = np.empty(16)
        x[0:3] = np.asarray(acc_raw, float) / self.info.get("acc_lsb_per_g", 4096) * G
        x[3:6] = np.asarray(gyr_raw, float) / self.info.get("gyro_lsb_per_dps", 16) * math.pi / 180
        for i in range(5):
            x[6 + i] = normalize_adc(int(flex[i]), self.cal["min_flex"][i], self.cal["max_flex"][i])
            x[11 + i] = normalize_adc(int(fsr[i]), self.cal["min_press"][i], self.cal["max_press"][i], True)
        return x


class InfoAssembler:
    def __init__(self):
        self.parts = {}
        self.count = None

    def add(self, pkt):
        if pkt['part'] == 0 or self.count != pkt['parts']:
            self.parts = {}
            self.count = pkt['parts']
        self.parts[pkt["part"]] = pkt["text"]
        if len(self.parts) == pkt["parts"]:
            text = "".join(self.parts[i] for i in range(pkt["parts"]))
            self.parts = {}
            return json.loads(text)
        return None


class ClockAligner:
    """Device microseconds -> host seconds: unwrap uint32, then offset = running minimum of (host - device) over a
    sliding window (latency floor), with drift tracked by re-estimating the floor every window_s. Aligned times are
    kept monotonic."""

    def __init__(self, window_s=10.0):
        self.window = window_s
        self.prev_us, self.total = None, 0
        self.best, self.best_t, self.offset = math.inf, None, None
        self.cand, self.cand_t = math.inf, None
        self.last_out = -math.inf

    def unwrap(self, us):
        if self.prev_us is None:
            self.prev_us, self.total = us, us
            return self.total / 1e6
        d = (us - self.prev_us) & 0xFFFFFFFF
        if d >= 2 ** 31:                       # older sample (resend): negative step
            d -= 2 ** 32
        self.total += d
        self.prev_us = us
        return self.total / 1e6

    def align(self, dev_s, host_s, update=True):
        r = host_s - dev_s
        if update:
            if r < self.cand:
                self.cand, self.cand_t = r, host_s
            if self.offset is None or r < self.offset:
                self.offset = r
            if self.cand_t is not None and host_s - self.cand_t > self.window:
                self.offset, self.cand = self.cand, math.inf     # adopt the last window's floor (drift)
        t = dev_s + self.offset
        if update:
            t = max(t, self.last_out + 1e-6)
            self.last_out = t
        return t
