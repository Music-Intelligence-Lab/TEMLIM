"""TEMLIM live demo dashboard: what the instrument computes, lane by lane, in real time (PyQt6 + pyqtgraph).

  python -m temlim demo --mode perform --model trained --midi winmm                    gloves -> Ableton (loopMIDI)
  python -m temlim demo --mode perform --model trained --replay <take> --loop          a recorded take, real time

Screen
  Left | right hand  the 16 channels of each glove after the causal front end (100 Hz grid, 2nd-order Butterworth,
                     12 Hz IMU / 8 Hz fingers) on fixed axes; committed strokes shaded in their letter colour
  Segmentation       combined speed s as the segmenter sees it (4 Hz), rest level and minimum peak, stroke spans,
                     commit instants (the moment a token is decided)
  Tokens             one box per stroke: colour = letter, opacity = confidence, white outline = tentative letter,
                     gold outline = a letter born on this stroke
  Chords             the chord lane (roman numeral with inversion figure, chord name), coloured by harmonic function
                     (tonic blue, subdominant green, dominant orange, borrowed violet), and the key band; the
                     stillness events show here: cadence blocks, key changes (marker line + key band), releases
  Side panel         current chord and key, token space (strokes and letter centres in a fixed 2-D projection of the
                     letter space), vocabulary events, chord progression, vocabulary (letter -> chord)
Each take runs in its own process (demo_engine.worker): the engine, the MIDI scheduler and the glove link never wait
for the drawing. The data come from read-only taps on the running engine (wrapped instance methods, after the engine
code): the method files and their freeze fingerprint are unchanged.
Keys: Space stop / new take, F11 full screen, Esc leave full screen, Up / Down window length.
"""
import math
import multiprocessing as mp
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

os.environ.setdefault("PYQTGRAPH_QT_LIB", "PyQt6")
from PyQt6 import QtCore, QtGui, QtWidgets  # noqa: E402
import pyqtgraph as pg  # noqa: E402

from ..eval.metrics import ALPHABET  # noqa: E402
from ..music.theory import NAMES  # noqa: E402
from ..session import MODES  # noqa: E402
from .demo_engine import Mirror, worker  # noqa: E402

THEMES = {
    "dark": dict(bg="#0D1117", panel="#161B22", card="#1C2230", fg="#E6EDF3", dim="#8B949E", line="#30363D",
                 grid=0.16, xyz=("#FF6B6B", "#3FD07F", "#4DA3FF"),
                 fingers=("#F2C94C", "#F2994A", "#EB5757", "#BB6BD9", "#56CCF2"),
                 speed="#E6EDF3", hold="#79C0FF", ctrl=("#FFB86B", "#7EE2A8", "#D2A8FF"), accent="#FF6B6B",
                 neutral="#6E7681", ls=0.62, lv=0.98, tent="#FFFFFF", born="#F2C94C", chord_text="#0D1117",
                 marks=dict(cadence="#58A6FF", modulation="#D2A8FF", release="#8B949E", home="#F2C94C")),
    "light": dict(bg="#FFFFFF", panel="#F6F8FA", card="#FFFFFF", fg="#1F2328", dim="#57606A", line="#D0D7DE",
                  grid=0.22, xyz=("#D73A49", "#22863A", "#0366D6"),
                  fingers=("#B08800", "#E36209", "#CB2431", "#6F42C1", "#0598BC"),
                  speed="#1F2328", hold="#0366D6", ctrl=("#E36209", "#22863A", "#6F42C1"), accent="#D73A49",
                  neutral="#8C959F", ls=0.78, lv=0.82, tent="#1F2328", born="#B08800", chord_text="#0D1117",
                  marks=dict(cadence="#0366D6", modulation="#6F42C1", release="#57606A", home="#B08800")),
}
# per hand: title, unit, fixed y range, channel offsets within the hand's 16, legend names, colour set
SIGNALS = (
    ("Angular velocity ω", "rad/s", (-10.0, 10.0), (3, 4, 5), ("x", "y", "z"), "xyz", (-5, 0, 5)),
    ("Acceleration a", "m/s²", (-20.0, 20.0), (0, 1, 2), ("x", "y", "z"), "xyz", (-10, 0, 10)),
    ("Finger flex", "0–1", (-0.03, 1.08), (6, 7, 8, 9, 10), ("1", "2", "3", "4", "5"), "fingers", (0, 0.5, 1)),
    ("Fingertip pressure", "0–1", (-0.03, 1.08), (11, 12, 13, 14, 15), ("1", "2", "3", "4", "5"), "fingers", (0, 0.5, 1)),
)
SPEED_MAX = 14.0
# lane y ranges: the top band of each lane is left free for its title
SEG_Y, TOK_Y, CHORD_Y = (0, 17.5), (0, 1.35), (0, 2.6)
RARE_MIN = 8                # vocabulary panel: trained letters with fewer strokes are hidden
# chord colours by harmonic function: tonic (I, vi, iii), subdominant (IV, ii), dominant (V, vii), borrowed
DEGREE_COLOURS = {0: "#58A6FF", 5: "#8CC8FF", 2: "#B6DCFF", 3: "#3FB950", 1: "#8DDFA8", 4: "#FF9F43", 6: "#FFC98A"}
BORROWED_COLOUR = "#D2A8FF"
PHASES = {"calibrating": "Hold both hands still: calibrating the rest pose", "ready": "Ready: start moving",
          "playing": "Playing", "recording": "Recording (the system stays silent)", "teaching": "Teaching"}


def tok(i):
    """Token (letter) name: a-z, 0-9 as everywhere in TEMLIM, then A-Z, A1-Z1, ... for later ids."""
    if i is None or i < 0:
        return "·"
    if i < len(ALPHABET):
        return ALPHABET[i]
    j = i - len(ALPHABET)
    return chr(ord("A") + j % 26) + (str(j // 26) if j >= 26 else "")


def letter_colour(i, th, alpha=1.0):
    if i is None or i < 0:
        c = QtGui.QColor(th["neutral"])
    else:
        c = QtGui.QColor.fromHsvF((0.05 + i * 0.61803398875) % 1.0, th["ls"], th["lv"])
    c.setAlphaF(max(0.0, min(1.0, alpha)))
    return c


def chord_colour(degree, slot):
    if isinstance(slot, str) and slot.startswith("b"):
        return QtGui.QColor(BORROWED_COLOUR)
    return QtGui.QColor(DEGREE_COLOURS.get(int(degree) if degree is not None else 0, "#8B949E"))


def key_colour(key, th, alpha=0.5):
    """Hue by position on the circle of fifths (closely related keys look alike); minor keys darker."""
    try:
        name, mode = key.split()[0], key.split()[1]
        pos = (NAMES.index(name) * 7) % 12
    except (ValueError, IndexError):
        pos, mode = 0, "major"
    c = QtGui.QColor.fromHsvF(pos / 12.0, 0.45, 0.85 if mode == "major" else 0.6)
    c.setAlphaF(alpha)
    return c


def figure_html(roman, inv, slot):
    """Roman numeral with the figured-bass inversion: triads -, 6, 6/4; sevenths 7, 6/5, 4/3."""
    seventh = isinstance(slot, str) and slot.startswith("s")
    if seventh:
        base = roman[:-1] if roman.endswith("7") else roman
        fig = ("7", "6/5", "4/3")[int(inv) % 3]
    else:
        base, fig = roman, ("", "6", "6/4")[int(inv) % 3]
    return base + (f"<sup>{fig}</sup>" if fig else "")


def figure_text(roman, inv, slot):
    return figure_html(roman, inv, slot).replace("<sup>", "").replace("</sup>", "")


# ======================================================================================== small widgets
class Bars:
    """A BarGraphItem that tolerates an empty set of bars."""

    def __init__(self, plot, z=-10):
        self.plot, self.z, self.item = plot, z, None

    def set(self, x0, x1, y0, h, brushes, pens=None):
        if not len(x0):
            if self.item is not None:
                self.item.setVisible(False)
            return
        kw = dict(x0=np.asarray(x0, float), x1=np.asarray(x1, float), y0=np.asarray(y0, float),
                  height=np.asarray(h, float), brushes=list(brushes), pens=list(pens) if pens else [None] * len(x0))
        if self.item is None:
            self.item = pg.BarGraphItem(**kw)
            self.item.setZValue(self.z)
            self.plot.addItem(self.item)
        else:
            self.item.setOpts(**kw)
            self.item.setVisible(True)


class Pool:
    """Graphics items keyed by an event index, removed when they scroll out."""

    def __init__(self, plot):
        self.plot, self.items = plot, {}

    def has(self, k):
        return k in self.items

    def add(self, k, *items):
        for it in items:
            self.plot.addItem(it)
        self.items[k] = items

    def prune(self, keep):
        for k in [k for k in self.items if not keep(k)]:
            for it in self.items.pop(k):
                self.plot.removeItem(it)

    def clear(self):
        self.prune(lambda k: False)


class ChipFlow(QtWidgets.QWidget):
    """The chord progression as chips (roman numeral with figure, chord name), newest last and outlined."""

    def __init__(self, th):
        super().__init__()
        self.th, self.items = th, []
        self.setMinimumHeight(118)

    def set_items(self, items):
        if items != self.items:
            self.items = items
            self.update()

    def paintEvent(self, _):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        cw, ch, gap = 62, 50, 6
        per_row = max(1, (self.width() + gap) // (cw + gap))
        rows = max(1, (self.height() + gap) // (ch + gap))
        items = self.items[-per_row * rows:]
        f1 = QtGui.QFont("Segoe UI", 12, QtGui.QFont.Weight.Bold)
        f2 = QtGui.QFont("Segoe UI", 8)
        for i, it in enumerate(items):
            x, y = (i % per_row) * (cw + gap), (i // per_row) * (ch + gap)
            r = QtCore.QRectF(x, y, cw, ch)
            c = QtGui.QColor(it["colour"])
            last = i == len(items) - 1
            p.setBrush(c)
            p.setPen(QtGui.QPen(QtGui.QColor(self.th["fg"]), 2.5) if last else QtCore.Qt.PenStyle.NoPen)
            p.drawRoundedRect(r, 7, 7)
            p.setPen(QtGui.QColor(self.th["chord_text"]))
            p.setFont(f1)
            p.drawText(QtCore.QRectF(x, y + 3, cw, 26), QtCore.Qt.AlignmentFlag.AlignCenter, it["top"])
            p.setFont(f2)
            p.drawText(QtCore.QRectF(x, y + 27, cw, 20), QtCore.Qt.AlignmentFlag.AlignCenter, it["bottom"])


class VocabGrid(QtWidgets.QWidget):
    """The vocabulary: letter chip -> chord slot in the current key, stroke count; tentative letters dashed."""

    def __init__(self, th):
        super().__init__()
        self.th, self.items, self.sig = th, [], None
        self.setMinimumHeight(80)

    def set_items(self, items):
        sig = tuple((d["id"], d["n"], d["tentative"], d["roman"], d["chord"]) for d in items)
        if sig != self.sig:
            self.items, self.sig = items, sig
            self.update()

    def paintEvent(self, _):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        cols = 3
        cw = (self.width() - 8) / cols
        rh = 22
        fb = QtGui.QFont("Segoe UI", 10, QtGui.QFont.Weight.Bold)
        fn = QtGui.QFont("Segoe UI", 9)
        max_rows = max(1, self.height() // rh)
        for i, it in enumerate(self.items[:cols * max_rows]):
            x, y = (i % cols) * cw, (i // cols) * rh
            chip = QtCore.QRectF(x, y + 2, 22, rh - 4)
            p.setBrush(letter_colour(it["id"], self.th, 0.45 if it["tentative"] else 1.0))
            pen = QtGui.QPen(QtGui.QColor(self.th["tent"]), 1.5)
            pen.setStyle(QtCore.Qt.PenStyle.DashLine if it["tentative"] else QtCore.Qt.PenStyle.NoPen)
            p.setPen(pen)
            p.drawRoundedRect(chip, 4, 4)
            p.setPen(QtGui.QColor(self.th["chord_text"]))
            p.setFont(fb)
            p.drawText(chip, QtCore.Qt.AlignmentFlag.AlignCenter, tok(it["id"]))
            p.setPen(QtGui.QColor(self.th["fg"] if not it["tentative"] else self.th["dim"]))
            p.setFont(fn)
            txt = f"{figure_text(it['roman'], 0, it['slot'])} {it['chord']}" if it["roman"] else "· unplaced"
            p.drawText(QtCore.QRectF(x + 27, y, cw - 56, rh), QtCore.Qt.AlignmentFlag.AlignVCenter, txt)
            p.setPen(QtGui.QColor(self.th["dim"]))
            p.drawText(QtCore.QRectF(x + cw - 32, y, 28, rh),
                       QtCore.Qt.AlignmentFlag.AlignVCenter | QtCore.Qt.AlignmentFlag.AlignRight, f"{it['n']:.0f}")


class ConfBar(QtWidgets.QWidget):
    def __init__(self, th):
        super().__init__()
        self.th, self.v, self.c = th, None, None
        self.setFixedHeight(8)

    def set(self, v, colour):
        self.v, self.c = v, colour
        self.update()

    def paintEvent(self, _):
        p = QtGui.QPainter(self)
        p.setPen(QtCore.Qt.PenStyle.NoPen)
        p.setBrush(QtGui.QColor(self.th["line"]))
        p.drawRoundedRect(QtCore.QRectF(0, 0, self.width(), self.height()), 4, 4)
        if self.v is not None:
            p.setBrush(self.c)
            p.drawRoundedRect(QtCore.QRectF(0, 0, self.width() * max(0.0, min(1.0, self.v)), self.height()), 4, 4)
        # conf_min: below it the current chord is kept
        p.setBrush(QtGui.QColor(self.th["fg"]))
        p.drawRect(QtCore.QRectF(self.width() * 0.5 - 1, 0, 2, self.height()))


# ======================================================================================== dashboard
class Dashboard(QtWidgets.QMainWindow):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.th = THEMES["light" if cfg.light else "dark"]
        self.window_s = float(cfg.window)
        self.proc = self.conn = self.tap = None
        self.stopping = self.closing = False
        self.note = ""
        self.mode_text = ""
        self.last_summary = None
        self.frame = 0
        self.paints, self.fps, self._fps_t = 0, 0.0, time.perf_counter()
        pg.setConfigOptions(antialias=bool(getattr(cfg, "antialias", False)), background=self.th["bg"], foreground=self.th["dim"])
        self.setWindowTitle("TEMLIM live")
        self.resize(1680, 1000)
        self._build()
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(int(1000 / max(5.0, cfg.fps)))
        QtCore.QTimer.singleShot(150, self.start_take)

    # ---------------------------------------------------------------- layout
    def _build(self):
        th = self.th
        root = QtWidgets.QWidget()
        root.setStyleSheet(f"QWidget {{ background: {th['bg']}; color: {th['fg']}; font-family: 'Segoe UI'; }}"
                           f"QLabel#dim {{ color: {th['dim']}; }}"
                           f"QFrame#card {{ background: {th['panel']}; border: 1px solid {th['line']}; border-radius: 10px; }}"
                           f"QFrame#card QLabel, QFrame#card QWidget {{ background: transparent; }}")
        self.setCentralWidget(root)
        v = QtWidgets.QVBoxLayout(root)
        v.setContentsMargins(10, 8, 10, 8)
        v.setSpacing(6)
        v.addWidget(self._header())
        body = QtWidgets.QHBoxLayout()
        body.setSpacing(8)
        self.glw = pg.GraphicsLayoutWidget()
        paint = self.glw.paintEvent

        def counted(ev, paint=paint):
            self.paints += 1
            paint(ev)
        self.glw.paintEvent = counted
        self.glw.ci.setSpacing(0)
        self.glw.ci.setContentsMargins(0, 0, 0, 0)
        body.addWidget(self.glw, 1)
        body.addWidget(self._side())
        v.addLayout(body, 1)
        self.f_tick = QtGui.QFont("Segoe UI", 8)
        self._plots()

    def _header(self):
        th = self.th
        w = QtWidgets.QFrame()
        w.setObjectName("card")
        h = QtWidgets.QHBoxLayout(w)
        h.setContentsMargins(14, 6, 14, 6)
        title = QtWidgets.QLabel(f"<span style='font-size:20pt; font-weight:700'>TEMLIM</span>"
                                 f"<span style='font-size:11pt; color:{th['dim']}'>&nbsp;&nbsp;movement → tokens → harmony</span>")
        h.addWidget(title)
        h.addSpacing(18)
        col = QtWidgets.QVBoxLayout()
        col.setSpacing(0)
        self.h_mode = QtWidgets.QLabel("")
        self.h_mode.setObjectName("dim")
        self.h_phase = QtWidgets.QLabel("Starting…")
        self.h_phase.setStyleSheet("font-size: 14pt; font-weight: 600;")
        col.addWidget(self.h_mode)
        col.addWidget(self.h_phase)
        h.addLayout(col, 1)
        self.h_links = QtWidgets.QLabel("")
        h.addWidget(self.h_links)
        h.addSpacing(18)
        self.h_counts = QtWidgets.QLabel("")
        self.h_counts.setStyleSheet("font-size: 11pt;")
        h.addWidget(self.h_counts)
        return w

    def _card(self, title):
        f = QtWidgets.QFrame()
        f.setObjectName("card")
        lay = QtWidgets.QVBoxLayout(f)
        lay.setContentsMargins(12, 8, 12, 10)
        lay.setSpacing(4)
        t = QtWidgets.QLabel(title.upper())
        t.setObjectName("dim")
        t.setStyleSheet("font-size: 8pt; font-weight: 600; letter-spacing: 1px;")
        lay.addWidget(t)
        return f, lay

    def _side(self):
        th = self.th
        side = QtWidgets.QWidget()
        side.setFixedWidth(420)
        v = QtWidgets.QVBoxLayout(side)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(8)
        # now
        c, lay = self._card("Now")
        row = QtWidgets.QHBoxLayout()
        self.n_roman = QtWidgets.QLabel("–")
        self.n_roman.setStyleSheet("font-size: 34pt; font-weight: 700;")
        self.n_roman.setTextFormat(QtCore.Qt.TextFormat.RichText)
        row.addWidget(self.n_roman)
        col = QtWidgets.QVBoxLayout()
        col.setSpacing(0)
        self.n_chord = QtWidgets.QLabel("")
        self.n_chord.setStyleSheet("font-size: 20pt; font-weight: 600;")
        self.n_key = QtWidgets.QLabel("")
        self.n_key.setStyleSheet(f"font-size: 11pt; color: {th['dim']};")
        col.addWidget(self.n_chord)
        col.addWidget(self.n_key)
        row.addLayout(col, 1)
        self.n_letter = QtWidgets.QLabel("")
        self.n_letter.setFixedSize(58, 58)
        self.n_letter.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        row.addWidget(self.n_letter)
        lay.addLayout(row)
        self.n_conf_lab = QtWidgets.QLabel("")
        self.n_conf_lab.setObjectName("dim")
        self.n_conf_lab.setStyleSheet("font-size: 9pt;")
        lay.addWidget(self.n_conf_lab)
        self.n_conf = ConfBar(th)
        lay.addWidget(self.n_conf)
        v.addWidget(c)
        # token space
        c, lay = self._card("Token space: strokes and letter centres")
        self.space = pg.PlotWidget()
        self.space.setMenuEnabled(False)
        self.space.setMouseEnabled(x=False, y=False)
        self.space.hideButtons()
        self.space.hideAxis("left")
        self.space.hideAxis("bottom")
        self.space.setBackground(th["panel"])
        self.space.setMinimumHeight(220)
        self.sp_dots = pg.ScatterPlotItem(pen=None)
        self.sp_centres = pg.ScatterPlotItem()
        self.sp_last = pg.ScatterPlotItem(size=26, pen=pg.mkPen(th["fg"], width=2.5), brush=None)
        self.sp_link = pg.PlotDataItem(pen=pg.mkPen(th["fg"], width=1.5, style=QtCore.Qt.PenStyle.DotLine))
        for it in (self.sp_dots, self.sp_centres, self.sp_link, self.sp_last):
            self.space.addItem(it)
        self.sp_labels = {}
        self.sp_range = None
        lay.addWidget(self.space, 1)
        self.sp_events = QtWidgets.QLabel("")
        self.sp_events.setStyleSheet("font-size: 9pt;")
        self.sp_events.setTextFormat(QtCore.Qt.TextFormat.RichText)
        lay.addWidget(self.sp_events)
        v.addWidget(c, 3)
        # progression
        c, lay = self._card("Chord progression")
        self.prog = ChipFlow(th)
        lay.addWidget(self.prog, 1)
        v.addWidget(c, 1)
        # vocabulary
        c, lay = self._card("Vocabulary: letter → chord (strokes)")
        self.vocab = VocabGrid(th)
        lay.addWidget(self.vocab, 1)
        self.vocab_note = QtWidgets.QLabel("")
        self.vocab_note.setObjectName("dim")
        self.vocab_note.setStyleSheet("font-size: 8pt;")
        lay.addWidget(self.vocab_note)
        v.addWidget(c, 2)
        self.hint = QtWidgets.QLabel("")
        self.hint.setObjectName("dim")
        self.hint.setStyleSheet("font-size: 8pt;")
        v.addWidget(self.hint)
        return side

    def _plot(self, row, col, yr, colspan=1, values=False, ticks=None):
        th = self.th
        p = self.glw.ci.addPlot(row=row, col=col, colspan=colspan)
        p.setMenuEnabled(False)
        p.setMouseEnabled(x=False, y=False)
        p.hideButtons()
        p.vb.setDefaultPadding(0)
        p.setYRange(*yr, padding=0)
        p.vb.disableAutoRange()
        # no axis grids: replaying an axis picture with grid lines on every frame costs more than all the curves
        if yr[0] < 0 < yr[1]:
            p.addItem(pg.InfiniteLine(pos=0, angle=0, pen=pg.mkPen(th["line"], width=1)))
        for name in ("left", "bottom"):
            ax = p.getAxis(name)
            ax.setPen(pg.mkPen(th["line"]))
            ax.setTextPen(pg.mkPen(th["dim"]))
            ax.setStyle(tickFont=self.f_tick, tickLength=-4)
        p.getAxis("left").setWidth(42)
        if values:
            p.getAxis("bottom").setHeight(18)
        else:
            p.hideAxis("bottom")                   # no ticks to recompute on every frame
        if ticks is not None:
            p.getAxis("left").setTicks(ticks)
        p.setContentsMargins(0, 2, 4, 2)
        self.all_plots.append(p)
        return p

    def _title(self, p, html):
        lab = pg.LabelItem(html, justify="left")
        lab.setParentItem(p.vb)
        lab.anchor(itemPos=(0, 0), parentPos=(0, 0), offset=(4, -2))
        lab.setZValue(50)
        return lab

    def _legend(self, names, colours):
        return "&nbsp;&nbsp;".join(f"<span style='color:{c}'>━ {n}</span>" for n, c in zip(names, colours))

    def _plots(self):
        th = self.th
        ci = self.glw.ci
        self.all_plots = []
        for h, name in enumerate(("LEFT HAND", "RIGHT HAND")):
            ci.addLabel(f"<span style='color:{th['fg']}; font-size:10pt; font-weight:700; letter-spacing:2px'>{name}</span>",
                        row=0, col=h)
        ci.layout.setRowFixedHeight(0, 20)
        self.hand = {}
        self.hand_shade = []
        for k, (title, unit, yr, ch, names, cset, yt) in enumerate(SIGNALS):
            cols = th[cset]
            for h in (0, 1):
                p = self._plot(1 + k, h, yr, values=(k == len(SIGNALS) - 1), ticks=[[(v, f"{v:g}") for v in yt]])
                curves = [p.plot(pen=pg.mkPen(cols[j], width=1.5), connect="finite") for j in range(len(ch))]
                self.hand[(h, k)] = curves
                self.hand_shade.append((Bars(p), yr))
                self._title(p, f"<span style='color:{th['fg']}; font-size:8pt'><b>{title}</b> {unit}</span>"
                               f"<span style='font-size:8pt'>&nbsp;&nbsp;{self._legend(names, cols)}</span>")
            ci.layout.setRowStretchFactor(1 + k, 5)
        r = 1 + len(SIGNALS)
        # segmentation lane
        sp = self.p_seg = self._plot(r, 0, SEG_Y, colspan=2)
        self.c_seg = sp.plot(pen=pg.mkPen(th["speed"], width=1.8), connect="finite", fillLevel=0,
                             brush=pg.mkBrush(QtGui.QColor(th["speed"]).red(), QtGui.QColor(th["speed"]).green(),
                                              QtGui.QColor(th["speed"]).blue(), 28))
        from ..signal.strokes import StrokeParams
        sprm = StrokeParams()                       # the take's own values arrive with its start message
        self.seg_lines = []
        for val, lab, pos in ((sprm.rest_level, "rest level", 0.90), (sprm.min_peak, "min peak", 0.995)):
            ln = pg.InfiniteLine(pos=val, angle=0, pen=pg.mkPen(th["dim"], width=1, style=QtCore.Qt.PenStyle.DashLine),
                                 label=lab, labelOpts=dict(position=pos, color=th["dim"], anchors=[(1, 1), (1, 1)]))
            sp.addItem(ln)
            self.seg_lines.append(ln)
        self.seg_shade = Bars(sp)
        self.seg_commit = pg.ScatterPlotItem(symbol="t", size=9, pen=None)
        sp.addItem(self.seg_commit)
        self._title(sp, f"<span style='color:{th['fg']}; font-size:8pt'><b>Segmentation</b> combined speed "
                        f"s = √(|ω<sub>L</sub>|² + |ω<sub>R</sub>|² + γ²(ḟ<sub>L</sub>² + ḟ<sub>R</sub>²)), 4 Hz, rad/s"
                        f"&nbsp;&nbsp;▼ token decided</span>")
        ci.layout.setRowStretchFactor(r, 5)
        # tokens lane
        tp = self.p_tok = self._plot(r + 1, 0, TOK_Y, colspan=2, ticks=[[]])
        self.tok_bars = Bars(tp, z=0)
        self.tok_text = Pool(tp)
        self._title(tp, f"<span style='color:{th['fg']}; font-size:8pt'><b>Tokens</b></span>")
        ci.layout.setRowStretchFactor(r + 1, 3)
        # chord lane
        cp = self.p_chord = self._plot(r + 2, 0, CHORD_Y, colspan=2, values=True, ticks=[[]])
        self.chord_bars = Bars(cp, z=0)
        self.key_bars = Bars(cp, z=0)
        self.chord_text = Pool(cp)
        self.key_text = Pool(cp)
        self.passing = pg.ScatterPlotItem(symbol="d", size=8, pen=None, brush=pg.mkBrush(th["dim"]))
        cp.addItem(self.passing)
        self._title(cp, f"<span style='color:{th['fg']}; font-size:8pt'><b>Chords</b> and key</span>")
        ci.layout.setRowStretchFactor(r + 2, 5)
        self.chord_marks = Pool(cp)
        self.now_lines = []
        for p in self.all_plots:
            ln = pg.InfiniteLine(angle=90, pen=pg.mkPen(th["fg"], width=1))
            ln.setZValue(40)
            p.addItem(ln)
            self.now_lines.append(ln)

    # ---------------------------------------------------------------- takes (each in its own process)
    def start_take(self):
        if self.proc is not None:
            return
        cfg = self.cfg
        wcfg = dict(mode=cfg.mode, model_path=str(cfg.model_path) if cfg.model_path else None, replay=cfg.replay,
                    speed=cfg.speed, midi=cfg.midi, label=cfg.label, fresh_encoder=cfg.fresh_encoder,
                    calibrate_gyro=not cfg.replay and not cfg.no_gyro_calibration, discard=cfg.discard)
        ctx = mp.get_context("spawn")
        self.conn, child = ctx.Pipe()
        self.proc = ctx.Process(target=worker, args=(wcfg, child), daemon=True, name="temlim-take")
        self.proc.start()
        child.close()
        self.stopping = False
        self.note = "Starting the engine…"
        src = f"replay {Path(str(cfg.replay)).name} at {cfg.speed:g}×" if cfg.replay else "gloves (Bluetooth)"
        model = Path(str(cfg.model_path)).stem if cfg.model_path else ("fresh movement space" if cfg.fresh_encoder else "–")
        self.mode_text = f"{MODES[cfg.mode]['title']}  ·  model {model}  ·  {src}"
        self.h_mode.setText(self.mode_text)
        self.h_phase.setText(self.note)

    def stop_take(self):
        if self.proc is not None and not self.stopping:
            self.stopping = True
            self.note = "Stopping: saving the take…"
            try:
                self.conn.send("stop")
            except (BrokenPipeError, OSError):
                pass

    def _poll(self):
        """Messages from the take process (non-blocking)."""
        if self.conn is None:
            return
        try:
            while self.conn.poll():
                kind, d = self.conn.recv()
                if kind == "data" and self.tap is not None:
                    self.tap.apply(d)
                elif kind == "start":
                    self._reset_view()
                    self.tap = Mirror(d)
                    self.note = ""
                    for ln, v in zip(self.seg_lines, (d["rest_level"], d["min_peak"])):
                        ln.setPos(v)
                    frozen = "" if d["as_frozen"] else f"  ·  method {d['method_id']} (not the frozen one)"
                    self.h_mode.setText(f"{self.mode_text}  ·  MIDI {d['midi_mode']}{frozen}")
                    print(f"[demo] take started: {d['folder']}", flush=True)
                elif kind == "error":
                    self._ended(dict(error=d, summary={}, folder=None, finished=False))
                    return
                elif kind == "end":
                    self._ended(d)
                    return
        except (EOFError, OSError):
            self._ended(dict(error="the take process ended unexpectedly", summary={}, folder=None, finished=False))

    def _ended(self, d):
        if self.proc is not None:
            self.proc.join(timeout=5)
        self.proc = self.conn = None
        self.stopping = False
        summ = d.get("summary") or {}
        voc = summ.get("letters") or {}
        if d.get("error"):
            self.note = f"Take ended with an error: {d['error']}  ·  Space: new take"
        else:
            self.note = (f"{'Replay finished' if d.get('finished') else 'Take stopped'}: {summ.get('duration_s', 0):.0f} s, "
                         f"{summ.get('strokes', 0)} strokes, {voc.get('k', 0)} letters, {summ.get('chords', 0)} chords, "
                         f"{summ.get('modulations', 0)} key changes  ·  Space: new take")
        lat = (summ.get("midi") or {}).get("lateness_ms") or {}
        stroke = (summ.get("compute_ms") or {}).get("stroke") or {}
        print(f"[demo] display {self.fps:.0f} fps  ·  {self.note}  ({d.get('folder')})"
              + (f"  MIDI lateness p50 {lat['p50']:.1f} ms p95 {lat['p95']:.1f} ms p99 {lat['p99']:.1f} ms" if lat else "")
              + (f"  stroke compute p50 {stroke['p50']:.1f} ms p95 {stroke['p95']:.1f} ms" if stroke else ""), flush=True)
        self.last_summary = summ
        if self.tap is not None:
            self._header_update(self.tap, None)
        else:
            self.h_phase.setText(self.note)
        if d.get("finished") and self.cfg.loop and not self.closing:
            QtCore.QTimer.singleShot(1500, self.start_take)

    def _reset_view(self):
        for bars, _ in self.hand_shade:
            bars.set([], [], [], [], [])
        for b in (self.seg_shade, self.tok_bars, self.chord_bars, self.key_bars):
            b.set([], [], [], [], [])
        for pool in (self.tok_text, self.chord_text, self.key_text, self.chord_marks):
            pool.clear()
        for lab in self.sp_labels.values():
            self.space.removeItem(lab)
        self.sp_labels = {}
        self.sp_range = None
        self._ns = self._nc = -1
        self._letters_obj = None
        self._space_n = -1
        self.trained_ids = None             # letters of the model at take start (the rare ones are hidden)

    # ---------------------------------------------------------------- frame
    def tick(self):
        self.frame += 1
        self._poll()
        now = time.perf_counter()
        if now - self._fps_t >= 1.0:
            self.fps, self.paints, self._fps_t = self.paints / (now - self._fps_t), 0, now
            self.hint.setText(f"Space stop / new take  ·  F11 full screen  ·  ↑↓ window {self.window_s:.0f} s  ·  "
                              f"display {self.fps:.0f} fps")
        tap = self.tap
        if tap is None:
            if self.note:
                self.h_phase.setText(self.note)
            return
        if self.proc is None:                       # take over: keep the last picture, show the result
            if self.frame % 10 == 0:
                self._header_update(tap, None)
            return
        try:
            self._frame(tap)
        except Exception:
            traceback.print_exc()

    def _frame(self, tap):
        i0, T, X, A = tap.window(self.window_s + 1.0)
        if not len(T) or tap.t0 is None:
            self._header_update(tap, None)
            return
        t0 = tap.t0
        now = float(T[-1] - t0)
        W = self.window_s
        for p in self.all_plots:                   # explicit ranges: an X link would keep the pixel scale instead
            p.setXRange(now - W, now, padding=0)
        for ln in self.now_lines:
            ln.setPos(now)
        off = (-i0) % 2                            # decimate to 50 Hz on even global rows (no shimmer)
        t = T[off::2] - t0
        Xd, Ad = X[off::2], A[off::2]
        for (h, k), curves in self.hand.items():
            ch = SIGNALS[k][3]
            for j, c in enumerate(curves):
                c.setData(t, Xd[:, 16 * h + ch[j]])
        self.c_seg.setData(t, np.clip(Ad[:, 0], 0, SPEED_MAX))
        self._strokes(tap, t0, now)
        self._chords(tap, t0, now)
        self._marks(tap, t0, now)
        if self.frame % 3 == 0:
            self._header_update(tap, now)
            self._side_update(tap)

    def _strokes(self, tap, t0, now):
        n = len(tap.strokes)
        if n == self._ns:
            return
        self._ns = n
        th = self.th
        S = tap.strokes[-80:]
        base = n - len(S)
        x0 = [s["start"] - t0 for s in S]
        x1 = [s["end"] - t0 for s in S]
        strip = [letter_colour(s["letter"], th, 0.9) for s in S]
        for bars, (lo, hi) in self.hand_shade:            # stroke spans as a letter-coloured strip along the bottom
            bars.set(x0, x1, [lo] * len(S), [0.07 * (hi - lo)] * len(S), strip)
        self.seg_shade.set(x0, x1, [0] * len(S), [SPEED_MAX + 1.2] * len(S), [letter_colour(s["letter"], th, 0.22) for s in S])
        self.seg_commit.setData([s["commit_t"] - t0 for s in S], [SPEED_MAX + 0.6] * len(S),
                                brush=[letter_colour(s["letter"], th) for s in S])
        brushes, pens = [], []
        for s in S:
            conf = s["conf"] if s["conf"] is not None else 0.0
            brushes.append(letter_colour(s["letter"], th, 0.25 + 0.75 * conf if s["letter"] is not None else 0.35))
            if s["new"]:
                pens.append(pg.mkPen(th["born"], width=2.5))
            elif s["tentative"]:
                pens.append(pg.mkPen(th["tent"], width=1.8, style=QtCore.Qt.PenStyle.DashLine))
            else:
                pens.append(None)
        self.tok_bars.set(x0, x1, [0.1] * len(S), [0.8] * len(S), brushes, pens)
        for j, s in enumerate(S):
            k = base + j
            if self.tok_text.has(k):
                continue
            if s["bootstrap"]:
                txt = "·"
            elif s["letter"] is None or s["letter"] < 0:
                txt = "·"
            else:
                txt = tok(s["letter"])
            ti = pg.TextItem(html=f"<span style='color:{th['fg']}; font-size:11pt; font-weight:700'>{txt}</span>",
                             anchor=(0.5, 0.5))
            ti.setPos((s["start"] + s["end"]) / 2 - t0, 0.5)
            ti.setZValue(5)
            self.tok_text.add(k, ti)
        self.tok_text.prune(lambda k: k >= base)

    def _chords(self, tap, t0, now):
        th = self.th
        C = tap.chords[-120:]
        base = len(tap.chords) - len(C)
        rel = [m["t"] for m in tap.marks[-60:] if m["kind"] == "release"]
        changes = [(base + j, c) for j, c in enumerate(C) if c["change"]]
        x0, x1, br, pens = [], [], [], []
        left = now - self.window_s
        upp = max(self.p_chord.vb.viewPixelSize()[0], 1e-9)          # seconds per pixel
        for n, (k, c) in enumerate(changes):
            end = changes[n + 1][1]["t"] if n + 1 < len(changes) else now + t0
            r = [x for x in rel if c["t"] < x < end]
            if r:
                end = r[0]
            a, b = c["t"] - t0, end - t0
            x0.append(a)
            x1.append(b)
            col = chord_colour(c["degree"], c["slot"])
            col.setAlphaF(0.92 if c["kind"] == "letter" else 0.6)
            br.append(col)
            pens.append(pg.mkPen(th["bg"], width=1))
            if not self.chord_text.has(k):
                sub = {"cadence": "cadence", "modulation": "new key"}.get(c["kind"], c["chord"])
                rom = figure_html(c["roman"], c["inv"], c["slot"])
                items = []
                for html in (f"<span style='color:{th['chord_text']}; font-size:12pt; font-weight:700'>{rom}</span>"
                             f"<span style='color:{th['chord_text']}; font-size:9pt'>&nbsp;{sub}</span>",
                             f"<span style='color:{th['chord_text']}; font-size:12pt; font-weight:700'>{rom}</span>",
                             f"<span style='color:{th['chord_text']}; font-size:9pt; font-weight:700'>{c['roman']}</span>"):
                    ti = pg.TextItem(html=html, anchor=(0, 0.5))
                    ti.setZValue(6)
                    items.append(ti)
                self.chord_text.add(k, *items)
            # the label sits at the visible start of its block, in the longest form that fits inside the block
            xa = max(a, left)
            room = (b - xa) / upp - 4
            shown = False
            for ti in self.chord_text.items[k]:
                ti.setPos(xa, 0.66)
                fits = not shown and ti.textItem.boundingRect().width() <= room
                ti.setVisible(fits)
                shown = shown or fits
        self.chord_bars.set(x0, x1, [0.06] * len(x0), [1.2] * len(x0), br, pens)
        self.chord_text.prune(lambda k: k >= base)
        if len(tap.chords) != self._nc:
            self._nc = len(tap.chords)
            pas = [c for c in C if c["kind"] == "passing"]
            self.passing.setData([c["t"] - t0 for c in pas], [1.34] * len(pas))
        # key band
        keys = [(-1e9, tap.home_key, -1)] + [(m["t"], m["key"], j) for j, m in enumerate(tap.marks) if m["kind"] in ("modulation", "home")]
        x0 = [max(k[0] - t0, now - self.window_s - 2) for k in keys]
        x1 = [keys[i + 1][0] - t0 if i + 1 < len(keys) else now for i in range(len(keys))]
        vis = [i for i in range(len(keys)) if x1[i] > now - self.window_s - 2]
        self.key_bars.set([x0[i] for i in vis], [x1[i] for i in vis], [1.44] * len(vis), [0.5] * len(vis),
                          [key_colour(keys[i][1], th, 0.55) for i in vis], [pg.mkPen(th["bg"], width=1)] * len(vis))
        for i in vis:
            k = keys[i][2]
            x = max(x0[i], now - self.window_s)
            if self.key_text.has(k):
                self.key_text.items[k][0].setPos(x, 1.69)
                continue
            ti = pg.TextItem(html=f"<span style='color:{th['fg']}; font-size:9pt; font-weight:600'>&nbsp;{keys[i][1]}</span>",
                             anchor=(0, 0.5))
            ti.setPos(x, 1.69)
            ti.setZValue(6)
            self.key_text.add(k, ti)
        alive = {keys[i][2] for i in vis}
        self.key_text.prune(lambda k: k in alive)

    def _marks(self, tap, t0, now):
        th = self.th
        M = tap.marks[-60:]
        base = len(tap.marks) - len(M)
        for j, m in enumerate(M):
            k = base + j
            if m["kind"] not in ("modulation", "home") or self.chord_marks.has(k):
                continue
            self.chord_marks.add(k, pg.InfiniteLine(pos=m["t"] - t0, angle=90, pen=pg.mkPen(th["marks"][m["kind"]], width=2)))
        lo = now + t0 - self.window_s - 5
        self.chord_marks.prune(lambda k: k >= base and tap.marks[k]["t"] > lo)

    # ---------------------------------------------------------------- header and side panel
    def _header_update(self, tap, now):
        th = self.th
        state = tap.state
        phase = state["phase"]
        txt = PHASES.get(phase, phase)
        colour = th["fg"]
        cs, ctext = tap.calib
        if cs == "pending":
            txt, colour = "Gyro calibration: gloves on the table, keep them still…", th["born"]
        elif cs == "failed":
            txt, colour = f"Gyro calibration failed: {ctext}", "#FF6B6B"
        if phase == "calibrating" and cs != "failed":
            colour = th["born"]
        if self.note:
            txt, colour = self.note, th["dim"] if self.proc is None else th["fg"]
        self.h_phase.setText(txt)
        self.h_phase.setStyleSheet(f"font-size: 14pt; font-weight: 600; color: {colour};")
        if tap.link is not None:
            parts = []
            for l in tap.link:
                st = "#3FD07F" if l["connected"] and not l["stale"] else ("#F2C94C" if l["connected"] else "#FF6B6B")
                lat = f" {l['latency_ms_p50']:.0f} ms" if l.get("latency_ms_p50") else ""
                parts.append(f"<span style='color:{st}; font-size:14pt'>●</span> {l['name']}{lat}")
            self.h_links.setText("&nbsp;&nbsp;".join(parts))
        else:
            self.h_links.setText(f"<span style='color:#3FD07F; font-size:14pt'>●</span> replay")
        if now is not None:
            kc = sum(1 for m in tap.marks if m["kind"] in ("modulation", "home"))
            ch = sum(1 for c in tap.chords if c["kind"] == "letter")
            self.h_counts.setText(f"t {int(now) // 60:02d}:{int(now) % 60:02d}  ·  strokes {state['strokes']}  ·  "
                                  f"letters {state['k']}  ·  chords {ch}  ·  key changes {kc}")

    def _side_update(self, tap):
        th = self.th
        cur = next((c for c in reversed(tap.chords[-40:]) if c["change"]), None)
        rel = [m["t"] for m in tap.marks[-20:] if m["kind"] == "release"]
        if cur is not None and not (rel and rel[-1] > cur["t"]):
            col = chord_colour(cur["degree"], cur["slot"]).name()
            self.n_roman.setText(f"<span style='color:{col}'>{figure_html(cur['roman'], cur['inv'], cur['slot'])}</span>")
            self.n_chord.setText(cur["chord"] + ("" if cur["kind"] == "letter" else f"  ({cur['kind']})"))
        else:
            self.n_roman.setText(f"<span style='color:{th['dim']}'>–</span>")
            self.n_chord.setText("silent" if cur is None else "released")
        self.n_key.setText(f"key {tap.state['key']}  ·  home {tap.home_key}")
        lid, conf = tap.state.get("letter"), tap.state.get("conf")
        if lid is not None and lid >= 0:
            c = letter_colour(lid, th)
            self.n_letter.setText(tok(lid))
            self.n_letter.setStyleSheet(f"background: {c.name()}; color: {th['chord_text']}; border-radius: 10px;"
                                        f" font-size: 24pt; font-weight: 700;")
            self.n_conf.set(conf, c)
            self.n_conf_lab.setText(f"token {tok(lid)}  ·  confidence {conf:.2f}"
                                    + ("  ·  below 0.5: chord kept" if conf is not None and conf < tap.p.conf_min else ""))
        else:
            self.n_letter.setText("")
            self.n_letter.setStyleSheet(f"background: {th['line']}; border-radius: 10px;")
            self.n_conf.set(None, None)
            self.n_conf_lab.setText("token –")
        # progression chips: chord changes and key changes, in order
        items = []
        mk = sorted([(m["t"], m) for m in tap.marks[-30:] if m["kind"] in ("modulation", "home")], key=lambda x: x[0])
        ch = [(c["t"], c) for c in tap.chords[-60:] if c["change"]]
        for t, x in sorted(ch + mk, key=lambda z: z[0])[-40:]:
            if "change" in x:
                items.append(dict(top=figure_text(x["roman"], x["inv"], x["slot"]),
                                  bottom=(tok(x["letter"]) + " · " if x["letter"] is not None and x["letter"] >= 0 else "")
                                  + x["chord"], colour=chord_colour(x["degree"], x["slot"]).name()))
            else:
                items.append(dict(top=x["text"].split(":")[0] if x["kind"] == "modulation" else "home",
                                  bottom=x["key"].replace(" major", "").replace(" minor", "m"),
                                  colour=key_colour(x["key"], th, 1.0).name()))
        self.prog.set_items(items)
        L = tap.letters
        # vocabulary: trained letters with fewer than RARE_MIN strokes are hidden; letters born in this take always show
        if self.trained_ids is None and L:
            self.trained_ids = {d["id"] for d in L}
        trained = self.trained_ids or set()
        shown = [d for d in L if d["id"] not in trained or d["n"] >= RARE_MIN]
        self.vocab.set_items(sorted(shown, key=lambda d: d["id"]))
        hidden = len(L) - len(shown)
        self.vocab_note.setText(f"{hidden} rare trained letters hidden (< {RARE_MIN} strokes)" if hidden else "")
        self._space_update(tap, L)

    def _space_update(self, tap, L):
        th = self.th
        n = len(tap.strokes)
        if n == self._space_n and L is self._letters_obj:
            return
        self._space_n, self._letters_obj = n, L
        S = [s for s in tap.strokes[-200:] if s["xy"] is not None]
        pts = []
        if S:
            k = len(S)
            xy = np.array([s["xy"] for s in S])
            age = np.arange(k)[::-1]
            self.sp_dots.setData(xy[:, 0], xy[:, 1], size=6,
                                 brush=[letter_colour(s["letter"], th, max(0.15, 0.85 - 0.004 * a)) for s, a in zip(S, age)])
            self.sp_last.setData([xy[-1, 0]], [xy[-1, 1]], pen=pg.mkPen(letter_colour(S[-1]["letter"], th), width=3))
            pts.append(xy)
        if L:
            C = np.array([d["xy"] for d in L])
            self.sp_centres.setData(C[:, 0], C[:, 1], size=[10 + 2.2 * math.sqrt(d["n"]) for d in L],
                                    brush=[letter_colour(d["id"], th, 0.18 if d["tentative"] else 0.32) for d in L],
                                    pen=[pg.mkPen(letter_colour(d["id"], th), width=2,
                                                  style=QtCore.Qt.PenStyle.DashLine if d["tentative"] else QtCore.Qt.PenStyle.SolidLine)
                                         for d in L])
            alive = set()
            for d in L:
                alive.add(d["id"])
                lab = self.sp_labels.get(d["id"])
                if lab is None:
                    lab = pg.TextItem(html=f"<span style='color:{th['fg']}; font-size:10pt; font-weight:700'>{tok(d['id'])}</span>",
                                      anchor=(0.5, 0.5))
                    lab.setZValue(10)
                    self.space.addItem(lab)
                    self.sp_labels[d["id"]] = lab
                lab.setPos(float(d["xy"][0]), float(d["xy"][1]))
            for lid in [i for i in self.sp_labels if i not in alive]:
                self.space.removeItem(self.sp_labels.pop(lid))
            pts.append(C)
            if S and S[-1]["letter"] is not None:
                c = next((d["xy"] for d in L if d["id"] == S[-1]["letter"]), None)
                if c is not None:
                    self.sp_link.setData([S[-1]["xy"][0], c[0]], [S[-1]["xy"][1], c[1]])
        if pts:
            P = np.vstack(pts)
            lo, hi = np.percentile(P, 2, axis=0), np.percentile(P, 98, axis=0)
            pad = 0.15 * np.maximum(hi - lo, 1e-3)
            lo, hi = lo - pad, hi + pad
            if self.sp_range is not None:                     # expand only: the view never jitters
                lo, hi = np.minimum(lo, self.sp_range[0]), np.maximum(hi, self.sp_range[1])
            if self.sp_range is None or not (np.allclose(lo, self.sp_range[0]) and np.allclose(hi, self.sp_range[1])):
                self.sp_range = (lo, hi)
                self.space.setRange(xRange=(lo[0], hi[0]), yRange=(lo[1], hi[1]), padding=0)
        ev = tap.events[-4:]
        sym = dict(birth=("✦", th["born"], "new letter"), confirm=("✓", "#3FD07F", "confirmed"),
                   expire=("✕", "#FF6B6B", "expired"), calibrated=("●", th["dim"], "rest pose calibrated"),
                   encoder_fitted=("◆", th["hold"], "movement space fitted"))
        parts = []
        for x in reversed(ev):
            s, c, word = sym.get(x["kind"], ("·", th["dim"], x["kind"]))
            who = f" {tok(x['id'])}" if x.get("id") is not None and x["kind"] in ("birth", "confirm", "expire") else ""
            parts.append(f"<span style='color:{c}'>{s} {word}{who}</span>")
        self.sp_events.setText("&nbsp;&nbsp;".join(parts) if parts else f"<span style='color:{th['dim']}'>no vocabulary events yet</span>")

    # ---------------------------------------------------------------- keys and close
    def keyPressEvent(self, ev):
        k = ev.key()
        if k == QtCore.Qt.Key.Key_Space:
            if self.proc is not None:
                self.stop_take()
            else:
                self.start_take()
        elif k == QtCore.Qt.Key.Key_F11:
            self.showNormal() if self.isFullScreen() else self.showFullScreen()
        elif k == QtCore.Qt.Key.Key_Escape and self.isFullScreen():
            self.showNormal()
        elif k == QtCore.Qt.Key.Key_Up:
            self.window_s = min(60.0, self.window_s * 1.25)
        elif k == QtCore.Qt.Key.Key_Down:
            self.window_s = max(4.0, self.window_s / 1.25)
        else:
            super().keyPressEvent(ev)

    def closeEvent(self, ev):
        """The take is finalized (saved to the library inbox, or the trash with --discard) before the window closes."""
        self.closing = True
        self.timer.stop()
        if self.proc is not None:
            self.stop_take()
            self.h_phase.setText("Stopping: saving the take…")
            QtWidgets.QApplication.processEvents()
            t_end = time.perf_counter() + 20
            while self.proc is not None and time.perf_counter() < t_end:
                self._poll()
                time.sleep(0.05)
            if self.proc is not None:
                print("[demo] the take process did not stop in time; terminating it (the take stays in the inbox)")
                self.proc.terminate()
        ev.accept()


def main(cfg):
    """cfg: argparse namespace of 'python -m temlim demo' (model_path resolved)."""
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    app.setStyle("Fusion")
    w = Dashboard(cfg)
    if cfg.fullscreen:
        w.showFullScreen()
    else:
        w.show()
    if getattr(cfg, "screenshot", None):
        def shot():
            w.grab().save(cfg.screenshot)
            print(f"[demo] screenshot {cfg.screenshot}")
            if cfg.seconds:
                w.close()
        QtCore.QTimer.singleShot(int(1000 * (cfg.seconds or 20) - 500), shot)
    elif getattr(cfg, "seconds", None):
        QtCore.QTimer.singleShot(int(1000 * cfg.seconds), w.close)
    return app.exec()
