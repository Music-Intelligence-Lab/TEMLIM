"""MIDI output on macOS: the same scheduler as midi.py, sending through CoreMIDI (ctypes, no third-party packages).

The output is a virtual MIDI source named "TEMLIM" (created when the take starts, removed when it ends): Ableton
lists it as a MIDI input (Settings > Link, Tempo & MIDI: switch Track on for "TEMLIM"), no IAC bus or loopMIDI needed.
Scheduling, timing, logging, stale note-on dropping and the take log are those of midi.MidiScheduler, unchanged;
only the output device differs. Mode name: 'coremidi'.
"""
import ctypes
import ctypes.util

from .midi import MidiScheduler as _Scheduler
from .midi import encode, write_smf  # noqa: F401  (same module surface as midi.py)

_CF_UTF8 = 0x08000100


class CoreMIDIOut:
    def __init__(self, name="TEMLIM"):
        cm_path = ctypes.util.find_library("CoreMIDI")
        cf_path = ctypes.util.find_library("CoreFoundation")
        if not cm_path or not cf_path:
            raise ConnectionError("CoreMIDI not available: --midi coremidi works on macOS only (use winmm on Windows)")
        self.cm, self.cf = ctypes.cdll.LoadLibrary(cm_path), ctypes.cdll.LoadLibrary(cf_path)
        cm, cf = self.cm, self.cf
        cf.CFStringCreateWithCString.restype = ctypes.c_void_p
        cf.CFStringCreateWithCString.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32]
        cf.CFRelease.argtypes = [ctypes.c_void_p]
        cm.MIDIClientCreate.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
        cm.MIDISourceCreate.argtypes = [ctypes.c_uint32, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
        cm.MIDIPacketListInit.restype = ctypes.c_void_p
        cm.MIDIPacketListInit.argtypes = [ctypes.c_void_p]
        cm.MIDIPacketListAdd.restype = ctypes.c_void_p
        cm.MIDIPacketListAdd.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_uint64,
                                         ctypes.c_size_t, ctypes.c_char_p]
        cm.MIDIReceived.argtypes = [ctypes.c_uint32, ctypes.c_void_p]
        cm.MIDIEndpointDispose.argtypes = [ctypes.c_uint32]
        cm.MIDIClientDispose.argtypes = [ctypes.c_uint32]
        cfname = cf.CFStringCreateWithCString(None, name.encode(), _CF_UTF8)
        self.client, self.source = ctypes.c_uint32(), ctypes.c_uint32()
        try:
            if cm.MIDIClientCreate(cfname, None, None, ctypes.byref(self.client)) != 0:
                raise ConnectionError("MIDIClientCreate failed")
            if cm.MIDISourceCreate(self.client, cfname, ctypes.byref(self.source)) != 0:
                raise ConnectionError("MIDISourceCreate failed (virtual source)")
        finally:
            cf.CFRelease(cfname)
        self.buf = ctypes.create_string_buffer(256)          # one MIDIPacketList with one 3-byte packet
        self.name = name

    def short(self, status, d1, d2):
        buf = self.buf
        pkt = self.cm.MIDIPacketListInit(buf)
        if not self.cm.MIDIPacketListAdd(buf, len(buf), pkt, 0, 3, bytes((status, d1, d2))):   # time stamp 0 = now
            raise RuntimeError("MIDIPacketListAdd failed")
        r = self.cm.MIDIReceived(self.source, buf)
        if r:
            raise RuntimeError(f"MIDIReceived failed: {r}")

    def close(self):
        try:
            for ch in range(16):                              # all notes off before the port disappears
                self.short(0xB0 | ch, 123, 0)
            self.cm.MIDIEndpointDispose(self.source)
            self.cm.MIDIClientDispose(self.client)
        except Exception:
            pass


class MidiScheduler(_Scheduler):
    """midi.MidiScheduler with mode 'coremidi': a CoreMIDI virtual source named after `port` ("TEMLIM" by default)."""

    def __init__(self, mode="dry-run", to_wall=None, port="loopMIDI", realtime=True, stale_s=0.25):
        out = CoreMIDIOut("TEMLIM" if port in (None, "loopMIDI") else port) if mode == "coremidi" else None
        super().__init__(mode, to_wall=to_wall, port=port, realtime=realtime, stale_s=stale_s)
        if out is not None:
            self.out = out                                    # before any action is scheduled
