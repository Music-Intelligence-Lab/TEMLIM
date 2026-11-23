"""LIVE3 BLE client for both gloves (bleak, one shared asyncio loop in a daemon thread).

Robustness rules (host side):
  * connect by cached address (no scan); scan by name only if the address is unknown or fails, then cache it;
  * a disconnect is never fatal: the client reconnects with back-off (0.2 s .. 2 s) until stop();
  * on (re)connect: subscribe, LIVE3_INFO (calibration), LIVE3_START:<hz>:<batch>:<max_lag_ms>;
  * per-hand sequence tracking; a gap triggers LIVE3_RESEND:<seq>:<n> (recovered samples go to the take log; the
    real-time path has already moved on and treats short gaps by interpolation, long ones as missing);
  * a watchdog marks a hand stale after stale_s without packets (UI: 'reconnecting');
  * statistics for the UI and the session summary: packets, samples, gaps, resent, CRC errors, reconnects,
    transport latency (host arrival - aligned device time), firmware status packets.
Callback: on_sample(hand_index, t_aligned_s, x16, host_s, late) for every sample in sequence order per hand
(late=True for resent samples, which arrive out of order and must not enter the real-time grid).
"""
import asyncio
from collections import deque
import json
import threading
import time

from .protocol import (F_RESENT, F_RESUMED, F_IMU_STALE, ClockAligner, Converter, InfoAssembler, decode)

NUS_SERVICE = "6e400001-b5a3-f393-e0a9-e50e24dcca9e"
NUS_RX = "6e400002-b5a3-f393-e0a9-e50e24dcca9e"
NUS_TX = "6e400003-b5a3-f393-e0a9-e50e24dcca9e"


class HandLink:
    def __init__(self, index, name, cache):
        self.index, self.name, self.cache = index, name, cache
        self.client = None
        self.connected = False
        self.info = None
        self.conv = None
        self.clock = ClockAligner()
        self.next_seq = None
        self.stats = dict(packets=0, samples=0, gaps=0, gap_samples=0, resent=0, crc=0, reconnects=0,
                          resumed=0, status=None, connected_at=None, last_rx=None)
        self.latency = deque(maxlen=5000)
        self.assembler = InfoAssembler()
        self.info_event = None
        self.write_lock = asyncio.Lock()
        self.pending_resends = 0
        self.stats.update(invalid=0, wrong_hand=0, duplicates=0, imu_stale=0, reboots=0,
                          watchdog=0, last_sample=None, pre_info_samples=0, resend_requests_dropped=0, calibration=None)


class GloveLink:
    def __init__(self, on_sample, names=("Gluvn_L", "Gluvn_R"), rate_hz=100, batch=1, max_lag_ms=300,
                 cache_path=None, stale_s=0.5, log=print, calibrate=False, calibrate_timeout_s=20.0):
        self.on_sample, self.rate, self.batch, self.lag = on_sample, rate_hz, batch, max_lag_ms
        self.calibrate, self.calibrate_timeout_s = calibrate, calibrate_timeout_s
        self.cache_path = cache_path
        self.cache = {}
        if cache_path and cache_path.exists():
            try:
                self.cache = json.loads(cache_path.read_text())
            except Exception:
                self.cache = {}
        self.hands = [HandLink(i, n, self.cache) for i, n in enumerate(names)]
        self.stale_s = stale_s
        self.log = log
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self._run, daemon=True, name="mt-ble")
        self.stopping = False
        self.tasks = []

    # ------------------------------------------------------------------ public
    def start(self):
        self.thread.start()
        for h in self.hands:
            self.tasks.append(asyncio.run_coroutine_threadsafe(self._keep(h), self.loop))

    def stop(self):
        self.stopping = True
        fut = asyncio.run_coroutine_threadsafe(self._shutdown(), self.loop)
        try:
            fut.result(timeout=8)
        except Exception:
            pass
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join(timeout=3)

    def send(self, hand_index, text):
        asyncio.run_coroutine_threadsafe(self._write(self.hands[hand_index], text), self.loop)

    def status(self):
        now = time.perf_counter()
        out = []
        for h in self.hands:
            lat = sorted(h.latency)
            q = (lambda p: lat[min(len(lat) - 1, int(p * len(lat)))] * 1000 if lat else None)
            out.append(dict(name=h.name, connected=h.connected,
                            stale=h.stats["last_sample"] is None or now - h.stats["last_sample"] > self.stale_s,
                            latency_ms_p50=q(0.5), latency_ms_p95=q(0.95), **{k: v for k, v in h.stats.items()}))
        return out

    def calibration_state(self):
        """('off'|'pending'|'ok'|'failed', text). 'ok' only when every hand confirmed the firmware's gyro calibration."""
        if not self.calibrate:
            return "off", ""
        cals = [h.stats["calibration"] for h in self.hands]
        failed = [f"{h.name}: {c.get('reason')}" for h, c in zip(self.hands, cals) if c and c.get("ok") is False]
        if failed:
            return "failed", "; ".join(failed)
        if all(c and c.get("ok") for c in cals):
            return "ok", ", ".join(f"{h.name} {c['result']} in {c['seconds']:.1f} s" for h, c in zip(self.hands, cals))
        return "pending", ""

    def ready(self):
        return all(h.connected and h.conv is not None for h in self.hands)

    # ------------------------------------------------------------------ internals
    def _run(self):
        asyncio.set_event_loop(self.loop)
        self.loop.run_forever()

    async def _shutdown(self):
        for h in self.hands:
            try:
                if h.client is not None and h.client.is_connected:
                    await self._write(h, "LIVE3_STOP")
                    await asyncio.sleep(0.05)
                    await h.client.disconnect()
            except Exception:
                pass
        pending = [t for t in asyncio.all_tasks(self.loop) if t is not asyncio.current_task()]
        for t in pending:
            t.cancel()
        await asyncio.gather(*pending, return_exceptions=True)

    async def _write(self, h, text):
        if h.client is None or not h.client.is_connected:
            return False
        try:
            async with h.write_lock:
                await asyncio.wait_for(h.client.write_gatt_char(NUS_RX, text.encode(), response=False), 2.0)
            return True
        except Exception as exc:
            self.log(f"[ble] {h.name}: write '{text}' failed: {exc}")
            return False

    async def _calibrate(self, h):
        """Firmware gyro calibration (RECALIBRATE_GYRO, stationary, session-only) before streaming starts. Once per
        take and hand: a reconnect must not recalibrate in the middle of a take. The result is read back from
        LIVE3_INFO (calibration_result); anything but 'success' is a failure and the hand is not streamed."""
        t0 = time.perf_counter()
        before = h.info or {}
        cal = dict(ok=None, result=None, reason=None, seconds=None, result_before=before.get("calibration_result"),
                   gyro_bias_dps_before=before.get("gyro_bias_dps"), gyro_bias_dps_after=None)
        h.stats["calibration"] = cal
        self.log(f"[ble] {h.name}: gyro calibration, keep the glove still")
        if not await self._write(h, "RECALIBRATE_GYRO"):
            cal.update(ok=False, reason="RECALIBRATE_GYRO could not be written")
            return
        await asyncio.sleep(1.0)               # the firmware is busy while it calibrates; INFO is answered afterwards
        while time.perf_counter() - t0 < self.calibrate_timeout_s:
            h.info_event.clear()
            await self._write(h, "LIVE3_INFO")
            try:
                await asyncio.wait_for(h.info_event.wait(), 2.0)
            except asyncio.TimeoutError:
                continue
            res = (h.info or {}).get("calibration_result")
            if res == "running":
                await asyncio.sleep(0.5)
                continue
            cal.update(result=res, seconds=time.perf_counter() - t0, gyro_bias_dps_after=(h.info or {}).get("gyro_bias_dps"))
            cal.update(ok=res == "success", reason=None if res == "success" else f"calibration_result '{res}' (glove moved?)")
            return
        cal.update(ok=False, reason=f"no confirmation within {self.calibrate_timeout_s:.0f} s", seconds=time.perf_counter() - t0)

    async def _find(self, h):
        from bleak import BleakScanner
        addr = self.cache.get(h.name)
        if addr:
            return addr
        dev = await BleakScanner.find_device_by_name(h.name, timeout=6.0)
        if dev is None:
            return None
        self.cache[h.name] = dev.address
        if self.cache_path:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(json.dumps(self.cache, indent=1))
        return dev.address

    async def _keep(self, h):
        from bleak import BleakClient
        backoff = 0.2
        while not self.stopping:
            client = None
            try:
                addr = await self._find(h)
                if addr is None:
                    self.log(f"[ble] {h.name}: not found, retrying")
                    await asyncio.sleep(1.0)
                    continue
                disconnected = asyncio.Event()
                client = BleakClient(addr, disconnected_callback=lambda c: self.loop.call_soon_threadsafe(disconnected.set),
                                     timeout=8.0)
                await client.connect()
                h.client = client
                h.connected = True
                h.stats["connected_at"] = time.perf_counter()
                if h.stats["packets"]:
                    h.stats["reconnects"] += 1
                backoff = 0.2
                h.info_event = asyncio.Event()
                h.assembler = InfoAssembler()
                h.conv = None
                await client.start_notify(NUS_TX, lambda _c, data, h=h: self._on_packet(h, data))
                for attempt in range(3):
                    await self._write(h, "LIVE3_INFO")
                    try:
                        await asyncio.wait_for(h.info_event.wait(), 2.0)
                        break
                    except asyncio.TimeoutError:
                        if attempt == 2:
                            raise ConnectionError("No valid LIVE3_INFO; firmware/calibration handshake failed")
                if client.mtu_size < 51:
                    raise ConnectionError(f"LIVE3 needs ATT MTU >= 51; got {client.mtu_size}")
                if self.calibrate and h.stats["calibration"] is None:
                    await self._calibrate(h)
                    if h.stats["calibration"]["ok"] is False:
                        self.log(f"[ble] {h.name}: gyro calibration FAILED: {h.stats['calibration']['reason']}")
                        return                  # finally: disconnects; no samples are streamed
                    self.log(f"[ble] {h.name}: gyro calibration {h.stats['calibration']['result']}")
                await self._write(h, f"LIVE3_START:{self.rate}:{self.batch}:{self.lag}")
                stream_start = time.perf_counter()
                self.log(f"[ble] {h.name}: streaming (mtu {client.mtu_size})")
                while not self.stopping and client.is_connected and not disconnected.is_set():
                    await asyncio.sleep(0.1)
                    if time.perf_counter() - max(h.stats['last_sample'] or 0, stream_start) > max(2.0, 4 * self.stale_s):
                        h.stats['watchdog'] += 1
                        raise ConnectionError("sample watchdog expired; reconnecting")
                h.connected = False
                self.log(f"[ble] {h.name}: link lost, reconnecting")
            except Exception as exc:
                h.connected = False
                self.log(f"[ble] {h.name}: {type(exc).__name__}: {exc}")
                self.cache.pop(h.name, None)  # Also recover stale addresses after generic timeout errors.
                await asyncio.sleep(backoff)
                backoff = min(2.0, backoff * 2)
            finally:
                h.connected = False
                if client is not None and client.is_connected:
                    await client.disconnect()
                h.client = None

    async def _resend(self, h, seq, n):
        try:
            await self._write(h, f"LIVE3_RESEND:{seq}:{n}")
        finally:
            h.pending_resends -= 1

    def _on_packet(self, h, data):
        host = time.perf_counter()
        p = decode(data)
        if p["kind"] == "error":
            h.stats["crc"] += p["reason"] == "crc"
            h.stats['invalid'] += 1
            return
        if p['hand'] != ('l' if h.index == 0 else 'r'):
            h.stats['wrong_hand'] += 1
            return
        h.stats["last_rx"] = host
        if p["kind"] == "info":
            try:
                info = h.assembler.add(p)
                if info is not None:
                    if info.get('protocol') != 'live3' or info.get('hand') != p['hand']:
                        raise ValueError('LIVE3_INFO protocol/hand mismatch')
                    conv = Converter(info)
            except (ValueError, KeyError, TypeError) as exc:
                h.stats['invalid'] += 1
                self.log(f"[ble] {h.name}: invalid calibration: {exc}")
                h.assembler = InfoAssembler()
                return
            if info is not None:
                if h.info and (info.get('boot_id') != h.info.get('boot_id') or info.get('active') is False):
                    h.clock, h.next_seq = ClockAligner(), None
                    h.stats['reboots'] += 1
                h.info, h.conv = info, conv
                if h.info_event is not None:
                    self.loop.call_soon_threadsafe(h.info_event.set)
            return
        if p["kind"] == "status":
            h.stats["status"] = {k: v for k, v in p.items() if k not in ("kind",)}
            return
        if h.conv is None:
            h.stats['pre_info_samples'] += p.get('n', 0)
            return
        h.stats["packets"] += 1
        late = bool(p["flags"] & F_RESENT)
        h.stats["resumed"] += bool(p["flags"] & F_RESUMED)
        delta = (p['seq0'] - h.next_seq) & 0xFFFFFFFF if h.next_seq is not None else 0
        if not late and 0 < delta < 2**31:
            n = delta
            h.stats["gaps"] += 1
            h.stats["gap_samples"] += n
            if h.pending_resends < 8:
                h.pending_resends += 1
                # Recover the newest missing samples, which are still in the firmware ring.
                asyncio.run_coroutine_threadsafe(self._resend(h, (p['seq0'] - min(n, 299)) & 0xFFFFFFFF, min(n, 299)), self.loop)
            else:
                h.stats['resend_requests_dropped'] += 1
        for seq, t_us, acc, gyr, flex, fsr in p["rows"]:
            if not late and h.next_seq is not None and ((seq - h.next_seq) & 0xFFFFFFFF) >= 2**31:
                h.stats['duplicates'] += 1
                continue
            dev_s = h.clock.unwrap(t_us) if not late else None
            if late:
                if h.clock.prev_us is None:
                    h.stats['invalid'] += 1
                    continue
                h.stats["resent"] += 1
                # resent samples: device time relative to the current unwrap state (no clock update)
                d = (t_us - h.clock.prev_us) & 0xFFFFFFFF
                d = d - 2 ** 32 if d >= 2 ** 31 else d
                t = (h.clock.total + d) / 1e6 + (h.clock.offset or 0.0)
            else:
                # Anchor a batch's newest sample to arrival, preserving its internal sample intervals.
                age = ((p['rows'][-1][1] - t_us) & 0xFFFFFFFF) / 1e6
                t = h.clock.align(dev_s, host - age)
                h.latency.append(host - t)
                h.next_seq = (seq + 1) & 0xFFFFFFFF
                h.stats['last_sample'] = host
            h.stats["samples"] += 1
            x = h.conv(acc, gyr, flex, fsr)
            if p['flags'] & F_IMU_STALE:
                h.stats['imu_stale'] += 1
                x[:6] = float('nan')  # the flag covers the whole batch: its IMU values are invalidated
            self.on_sample(h.index, t, x, host, late)
