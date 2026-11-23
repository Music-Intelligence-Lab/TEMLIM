"""Fault injection: BLE transport, packet codec, MIDI scheduler, library and session robustness. No gloves or MIDI
device required (run: python -B tests/test_transport.py)."""
import json
import asyncio
from pathlib import Path
import struct
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from motion_tokens.live.protocol import crc16, decode, encode_samples, Converter, InfoAssembler
from motion_tokens.live.ble import GloveLink
from motion_tokens.live.latency import analyze_wav
from motion_tokens.music.midi import MidiScheduler
from motion_tokens.signal.descriptors import PCA95
from motion_tokens.library import Library
from motion_tokens.session import Session


class TransportTests(unittest.TestCase):
    def test_record_only_needs_no_midi_device(self):
        with tempfile.TemporaryDirectory() as d:
            with patch('motion_tokens.music.midi.WinMMOut', side_effect=AssertionError('must not open MIDI')):
                s = Session('record', library=Library(d), midi='winmm')
                self.assertIsNone(s.sched.out)
                s.stop()

    def test_handshake_and_watchdog(self):
        import types
        link = GloveLink(lambda *a: None, log=lambda s: None)
        h = link.hands[0]
        link.cache[h.name] = 'fake-device'
        commands = []
        class Client:
            mtu_size = 247
            is_connected = False
            def __init__(self, *a, **kw): pass
            async def connect(self): self.is_connected = True
            async def disconnect(self):
                self.is_connected = False
                link.stopping = True
            async def start_notify(self, *a): pass
            async def write_gatt_char(self, uuid, data, response=False):
                commands.append(data.decode())
                if data == b'LIVE3_INFO':
                    h.conv = object()
                    h.info_event.set()
        module = types.SimpleNamespace(BleakClient=Client, BleakScanner=object)
        now = [0.0]
        async def fast_sleep(dt): now[0] += dt
        with patch.dict(sys.modules, bleak=module), patch('motion_tokens.live.ble.time.perf_counter', lambda: now[0]), \
             patch('motion_tokens.live.ble.asyncio.sleep', fast_sleep):
            link.loop.run_until_complete(link._keep(h))
        self.assertEqual(commands[:2], ['LIVE3_INFO', 'LIVE3_START:100:1:300'])
        self.assertEqual(h.stats['watchdog'], 1)
        self.assertFalse(h.connected)
        link.loop.close()

    def test_boundary_matching_and_empty_neighbors(self):
        from motion_tokens.eval.metrics import boundary_scores, nn_accuracy
        r = boundary_scores([9, 10, 11], [10])
        self.assertEqual((r['boundary_tp'], r['boundary_fp']), (1, 2))
        with self.assertRaises(ValueError):
            nn_accuracy(np.zeros((2,2)), ['A','A'], [True,True])

    def test_batched_clock_is_not_in_future(self):
        out = []
        link = GloveLink(lambda *a: out.append(a))
        h = link.hands[0]
        h.conv = Converter(dict(min_flex=[0]*5, max_flex=[4000]*5, min_press=[0]*5, max_press=[4000]*5))
        rows = [(100000+i*10000, 0,0,1,0,0,0,[1]*5,[0]*5) for i in range(6)]
        link._on_packet(h, encode_samples('l',0,100000,rows))
        self.assertTrue(all(r[1] <= r[3]+1e-9 for r in out))
        np.testing.assert_allclose(np.diff([r[1] for r in out]), .01, atol=1e-8)
        link.loop.close()

    def test_packet_faults(self):
        rng = np.random.default_rng(20261115)
        for n in range(260):
            for kind in (0xB3, 0xB4, 0xB5):
                b = bytes([kind, ord('l')]) + rng.integers(0, 256, n, dtype=np.uint8).tobytes()
                result = decode(b + struct.pack('<H', crc16(b)))
                self.assertIn(result['kind'], ('error', 'samples', 'status', 'info'))
        b = encode_samples('l', 0xffffffff, 100, [(100, 0, 0, 1, 0, 0, 0, [1]*5, [0]*5)]*2)
        self.assertEqual([r[0] for r in decode(b)['rows']], [0xffffffff, 0])

    def test_identity_duplicates_stale(self):
        out = []
        link = GloveLink(lambda *a: out.append(a))
        h = link.hands[0]
        h.conv = Converter(dict(min_flex=[0]*5, max_flex=[4000]*5, min_press=[0]*5, max_press=[4000]*5))
        row = (100, 0, 0, 1, 0, 0, 0, [1]*5, [0]*5)
        packet = encode_samples('l', 0, 100, [row])
        link._on_packet(h, encode_samples('r', 0, 100, [row]))
        link._on_packet(h, packet)
        link._on_packet(h, packet)
        link._on_packet(h, encode_samples('l', 1, 100, [row], flags=8))
        self.assertEqual((h.stats['wrong_hand'], h.stats['duplicates'], h.stats['imu_stale']), (1,1,1))
        self.assertEqual(len(out), 2)
        self.assertTrue(np.isnan(out[-1][2][:6]).all())
        link.loop.close()

    def test_incomplete_info_restart(self):
        a = InfoAssembler()
        self.assertIsNone(a.add(dict(part=0, parts=2, text='broken')))
        self.assertEqual(a.add(dict(part=0, parts=1, text='{"ok":true}')), {'ok': True})

    def test_pca_contract(self):
        rng = np.random.default_rng(20261115)
        z = rng.normal(size=(200, 25))
        p = PCA95().fit(z)
        self.assertGreaterEqual(p.explained, .95)
        self.assertLess(p.ev[:p.dims-1].sum(), .95)
        with self.assertRaises(ValueError):
            PCA95().fit(np.ones((20, 6)))
        with self.assertRaises(ValueError):
            PCA95().fit(z, max_dims=2)

    def test_midi_shutdown_cancels_future_notes(self):
        s = MidiScheduler()
        s.schedule([(time.perf_counter()+100, 'on', 1, 60, 100)])
        s.close()
        s.close()
        self.assertFalse(s.thread.is_alive())
        self.assertFalse(s.heap)
        self.assertEqual(s.counts['on'], 0)

    def test_library_protection(self):
        with tempfile.TemporaryDirectory() as d:
            lib = Library(d)
            a, b = lib.new_take('record'), lib.new_take('record')
            self.assertNotEqual(a, b)
            dest = lib.keep(a)
            with self.assertRaises(FileExistsError):
                lib.keep(dest)
            trash = lib.discard(dest)
            restored = lib.restore(trash.name)
            self.assertTrue(lib.take_meta(restored)['kept'])
            with self.assertRaises(ValueError):
                lib.discard(Path(d).parent)

    def test_session_worker_failure_is_visible(self):
        with tempfile.TemporaryDirectory() as d:
            s = Session('record', library=Library(d), source='replay', replay='unused', speed=0)
            def fail(*args):
                raise ValueError('injected processing failure')
            s.engine.push = fail
            s.q.put((0, 0, np.zeros(16)))
            s._guarded_work()
            self.assertIn('injected processing failure', s.error)
            self.assertTrue(s.stop_flag.is_set())
            a = s.stop()
            self.assertEqual(a, s.finish())

    def test_latency_unique_pairing_and_fast_response(self):
        from scipy.io import wavfile
        with tempfile.TemporaryDirectory() as d:
            x = np.zeros((48000*2, 2))
            for t in (.4, .6, 1.0):
                x[int(t*48000):int(t*48000)+100, 0] = 1
            for t in (.7, 1.003):
                x[int(t*48000):int(t*48000)+100, 1] = 1
            path = Path(d) / 'test.wav'
            wavfile.write(path, 48000, x)
            r = analyze_wav(path, min_gap=.1)
            self.assertEqual(r['pairs'], 2)
            self.assertEqual(r['unmatched_taps'], 1)
            self.assertLess(min(r['all_ms']), 5)


if __name__ == '__main__':
    unittest.main(verbosity=2)
