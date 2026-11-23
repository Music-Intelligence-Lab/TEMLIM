"""Motion Tokens performer app (PyQt6 + pyqtgraph). No code needed: choose what to do, press Start, perform, decide.

Screens
  Start    the four workflows (Record / Teach / Perform / Perform + learn), the model,
           the input (gloves or a recording), the sound (Ableton via loopMIDI or silent), glove status, Start
  Live     what the system hears: phase, current chord and key, the letter strip (one box per movement, faded when
           uncertain, outlined when new), and live signals on fixed axes (they never rescale with the amplitude)
  Review   duration, movements, letters, chords; rating and notes; Keep / Discard; Save the vocabulary as a model
  Library  kept takes (tick the ones to learn from), Train a model, list of models
"""
import os
import sys
import threading
import time
import traceback

import numpy as np

os.environ.setdefault("PYQTGRAPH_QT_LIB", "PyQt6")
from PyQt6 import QtCore, QtGui, QtWidgets  # noqa: E402
import pyqtgraph as pg  # noqa: E402

from ..library import Library  # noqa: E402
from ..session import MODES, Session, train_model  # noqa: E402

# Fixed plot ranges: the y axes do not follow the signal amplitude
RANGES = {"speed": (0, 12), "acc": (0, 15), "fingers": (0, 1), "confidence": (0, 1)}
WINDOW_S = 10.0
PALETTE = ["#2E7D9A", "#D2691E", "#5B8C3A", "#8E5BA8", "#C23B4E", "#C9A227", "#3F6FB5", "#8A6D3B", "#2F9E8F",
           "#B5577B", "#6B7F2A", "#7A5CC2", "#D0743C", "#4A90A0", "#9C4F3C", "#5F7F9F"]
STYLE = """
QWidget { font-family: 'Segoe UI'; font-size: 11pt; color: #1F2933; background: #F7F8FA; }
QLabel#title { font-size: 20pt; font-weight: 600; }
QLabel#big { font-size: 34pt; font-weight: 600; color: #12355B; }
QLabel#phase { font-size: 16pt; font-weight: 600; }
QLabel#hint { color: #52606D; }
QPushButton { background: #FFFFFF; border: 1px solid #CBD2D9; border-radius: 8px; padding: 8px 14px; }
QPushButton:hover { border-color: #2E7D9A; }
QPushButton#primary { background: #12355B; color: white; font-size: 14pt; font-weight: 600; padding: 12px 28px; border: none; }
QPushButton#danger { background: #B3261E; color: white; font-size: 14pt; font-weight: 600; padding: 12px 28px; border: none; }
QPushButton#mode { text-align: left; padding: 14px; font-size: 12pt; }
QPushButton#mode:checked { border: 3px solid #12355B; background: #E8EEF6; }
QGroupBox { border: 1px solid #D9E2EC; border-radius: 10px; margin-top: 14px; padding: 10px; background: #FFFFFF; }
QGroupBox::title { subcontrol-origin: margin; left: 12px; padding: 0 4px; color: #52606D; }
QListWidget, QTextEdit, QLineEdit, QComboBox { background: #FFFFFF; border: 1px solid #CBD2D9; border-radius: 6px; padding: 4px; }
"""


def hexc(i):
    return PALETTE[i % len(PALETTE)] if i is not None and i >= 0 else "#9AA5B1"


class Dot(QtWidgets.QLabel):
    def set(self, state, text):
        col = {"ok": "#2E7D32", "warn": "#C9A227", "bad": "#B3261E", "off": "#9AA5B1"}[state]
        self.setText(f"<span style='color:{col}; font-size:16pt'>&#9679;</span> {text}")


class LetterStrip(QtWidgets.QWidget):
    """The last movements as letter boxes: colour = letter, opacity = confidence, outline = new letter."""

    def __init__(self):
        super().__init__()
        self.items = []
        self.setMinimumHeight(64)

    def set_items(self, items):
        self.items = items[-32:]
        self.update()

    def paintEvent(self, _):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        w = max(24, min(48, (self.width() - 10) // 32))
        for i, it in enumerate(self.items):
            x = 5 + i * (w + 2)
            c = QtGui.QColor(hexc(it.get("letter")))
            conf = it.get("conf") or 0.0
            c.setAlphaF(0.35 + 0.65 * max(0.0, min(1.0, conf)))
            p.setBrush(c)
            pen = QtGui.QPen(QtGui.QColor("#12355B" if it.get("tentative") else "#FFFFFF"), 3 if it.get("tentative") else 1)
            p.setPen(pen)
            p.drawRoundedRect(x, 8, w, self.height() - 16, 6, 6)
            p.setPen(QtGui.QColor("white"))
            letter = it.get("letter")
            from ..eval.metrics import letter_name
            p.drawText(QtCore.QRectF(x, 8, w, self.height() - 16), QtCore.Qt.AlignmentFlag.AlignCenter,
                       letter_name(letter) if letter is not None and letter >= 0 else "·")


class ModeCard(QtWidgets.QPushButton):
    """A checkable card: bold title + word-wrapped explanation (QPushButton text does not wrap)."""

    def __init__(self, title, text):
        super().__init__()
        self.setObjectName("mode")
        self.setCheckable(True)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(14, 10, 14, 10)
        t = QtWidgets.QLabel(f"<b style='font-size:13pt'>{title}</b>")
        h = QtWidgets.QLabel(text)
        h.setWordWrap(True)
        h.setObjectName("hint")
        for lab in (t, h):
            lab.setAttribute(QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            lab.setStyleSheet("background: transparent;")
            lay.addWidget(lab)
        self.setMinimumHeight(92)
        self.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Preferred)

    def sizeHint(self):
        return QtCore.QSize(360, 96)


class StartPage(QtWidgets.QWidget):
    start = QtCore.pyqtSignal(dict)
    library = QtCore.pyqtSignal()

    def __init__(self, lib):
        super().__init__()
        self.lib = lib
        v = QtWidgets.QVBoxLayout(self)
        t = QtWidgets.QLabel("Motion Tokens")
        t.setObjectName("title")
        v.addWidget(t)
        sub = QtWidgets.QLabel("Choose what you want to do, press Start, and perform. You decide afterwards whether to keep the take.")
        sub.setObjectName("hint")
        v.addWidget(sub)
        modes = QtWidgets.QGroupBox("1  What do you want to do?")
        g = QtWidgets.QGridLayout(modes)
        self.mode_buttons = QtWidgets.QButtonGroup(self)
        for i, (key, m) in enumerate(MODES.items()):
            b = ModeCard(m["title"], m["help"])
            b.setProperty("mode", key)
            self.mode_buttons.addButton(b, i)
            g.addWidget(b, i // 2, i % 2)
        self.mode_buttons.button(2).setChecked(True)
        self.mode_buttons.buttonClicked.connect(self._mode_changed)
        v.addWidget(modes)
        row = QtWidgets.QHBoxLayout()
        box_m = QtWidgets.QGroupBox("2  Vocabulary (model)")
        lm = QtWidgets.QVBoxLayout(box_m)
        self.model = QtWidgets.QComboBox()
        lm.addWidget(self.model)
        self.model_hint = QtWidgets.QLabel("")
        self.model_hint.setObjectName("hint")
        self.model_hint.setWordWrap(True)
        lm.addWidget(self.model_hint)
        row.addWidget(box_m, 2)
        box_i = QtWidgets.QGroupBox("3  Input")
        li = QtWidgets.QVBoxLayout(box_i)
        self.src_gloves = QtWidgets.QRadioButton("Gloves (Bluetooth)")
        self.src_replay = QtWidgets.QRadioButton("A recording (no gloves needed)")
        self.src_gloves.setChecked(True)
        self.replay = QtWidgets.QComboBox()
        self.replay.addItems(["P01", "P02", "F02", "F03", "F01b", "T03"])
        li.addWidget(self.src_gloves)
        li.addWidget(self.src_replay)
        li.addWidget(self.replay)
        row.addWidget(box_i, 1)
        box_s = QtWidgets.QGroupBox("4  Sound")
        ls = QtWidgets.QVBoxLayout(box_s)
        self.snd_ableton = QtWidgets.QRadioButton("Ableton (loopMIDI)")
        self.snd_silent = QtWidgets.QRadioButton("Silent (test)")
        self.snd_ableton.setChecked(True)
        ls.addWidget(self.snd_ableton)
        ls.addWidget(self.snd_silent)
        self.label = QtWidgets.QLineEdit()
        self.label.setPlaceholderText("Name of this take (optional)")
        ls.addWidget(self.label)
        row.addWidget(box_s, 1)
        v.addLayout(row)
        v.addStretch(1)
        bottom = QtWidgets.QHBoxLayout()
        lib_b = QtWidgets.QPushButton("Library and training…")
        lib_b.clicked.connect(self.library.emit)
        bottom.addWidget(lib_b)
        bottom.addStretch(1)
        self.go = QtWidgets.QPushButton("Start")
        self.go.setObjectName("primary")
        self.go.clicked.connect(self._start)
        bottom.addWidget(self.go)
        v.addLayout(bottom)
        self.refresh()

    def refresh(self):
        self.model.clear()
        self.model.addItem('Fit a fresh movement space live (Teach only)', None)
        for m in self.lib.models():
            meta = m["meta"]
            self.model.addItem(f"{m['name']}  ({meta.get('k', '?')} letters, {meta.get('train_strokes', '?')} movements)", str(m["path"]))
        if self.model.count() > 1:
            self.model.setCurrentIndex(1)
        self._mode_changed()

    def _mode(self):
        return self.mode_buttons.checkedButton().property("mode")

    def _mode_changed(self, *_):
        mode = self._mode()
        needs = MODES[mode]["letters"]
        self.model.setEnabled(needs is not None)
        self.model_hint.setText({None: "Not needed: nothing is learned or played.",
                                 "fresh": "Choose a saved movement space, or fit a fresh one from your first 96 movements.",
                                 "frozen": "Its letters are used as they are.",
                                 "adaptive": "Its letters are the starting point and keep learning."}[needs])

    def _start(self):
        if self._mode() in ('perform', 'adapt') and self.model.currentData() is None:
            QtWidgets.QMessageBox.warning(self, "No model", "Train a model first (Library and training).")
            return
        self.start.emit(dict(mode=self._mode(), model=self.model.currentData() if self.model.isEnabled() else None,
                             source="gloves" if self.src_gloves.isChecked() else "replay",
                             replay=self.replay.currentText(), midi="winmm" if self.snd_ableton.isChecked() else "dry-run",
                             label=self.label.text().strip()))


class LivePage(QtWidgets.QWidget):
    stop = QtCore.pyqtSignal()

    def __init__(self):
        super().__init__()
        v = QtWidgets.QVBoxLayout(self)
        top = QtWidgets.QHBoxLayout()
        left = QtWidgets.QVBoxLayout()
        self.mode = QtWidgets.QLabel("")
        self.mode.setObjectName("hint")
        self.phase = QtWidgets.QLabel("Starting…")
        self.phase.setObjectName("phase")
        self.chord = QtWidgets.QLabel("–")
        self.chord.setObjectName("big")
        self.key = QtWidgets.QLabel("")
        left.addWidget(self.mode)
        left.addWidget(self.phase)
        left.addWidget(self.chord)
        left.addWidget(self.key)
        top.addLayout(left, 2)
        right = QtWidgets.QVBoxLayout()
        self.dots = [Dot(), Dot()]
        for d in self.dots:
            right.addWidget(d)
        self.counts = QtWidgets.QLabel("")
        right.addWidget(self.counts)
        top.addLayout(right, 1)
        v.addLayout(top)
        v.addWidget(QtWidgets.QLabel("Movements (one box per movement; colour = letter, faded = uncertain, outlined = new)"))
        self.strip = LetterStrip()
        v.addWidget(self.strip)
        pg.setConfigOptions(antialias=True, background="w", foreground="#52606D")
        self.plots = {}
        grid = QtWidgets.QGridLayout()
        specs = [("speed", "Rotation speed (rad/s)", [("left", "#2E7D9A"), ("right", "#D2691E")]),
                 ("acc", "Acceleration (m/s²)", [("max", "#5B8C3A")]),
                 ("fingers", "Fingers: bend and pressure (0–1)", [("bend", "#8E5BA8"), ("pressure", "#C23B4E")]),
                 ("confidence", "Letter confidence (0–1)", [("conf", "#12355B")])]
        for i, (key, title, curves) in enumerate(specs):
            w = pg.PlotWidget(title=title)
            w.setYRange(*RANGES[key], padding=0)
            w.enableAutoRange(axis='y', enable=False)
            w.disableAutoRange(axis=pg.ViewBox.YAxis)
            w.setMouseEnabled(x=False, y=False)
            w.setXRange(-WINDOW_S, 0, padding=0)
            w.showGrid(y=True, alpha=0.25)
            w.setMinimumHeight(150)
            w.addLegend(offset=(8, 4))
            self.plots[key] = [w.plot(pen=pg.mkPen(c, width=2), name=n,
                                      symbol="o" if key == "confidence" else None, symbolSize=6,
                                      symbolBrush=c) for n, c in curves]
            grid.addWidget(w, i // 2, i % 2)
        v.addLayout(grid, 1)
        b = QtWidgets.QHBoxLayout()
        self.progress = QtWidgets.QProgressBar()
        self.progress.setVisible(False)
        b.addWidget(self.progress, 1)
        self.stop_b = QtWidgets.QPushButton("Stop")
        self.stop_b.setObjectName("danger")
        self.stop_b.clicked.connect(self.stop.emit)
        b.addWidget(self.stop_b)
        v.addLayout(b)

    def show_status(self, st, title):
        self.mode.setText(title)
        phase = {"calibrating": "Hold both hands still (rest pose)…", "ready": "Ready – start moving",
                 "playing": "Playing", "recording": "Recording (no sound from the system)"}.get(st["phase"], st["phase"])
        self.phase.setText(phase)
        self.chord.setText(st["chord"] if st["mode"] != "record" else "●  REC")
        self.key.setText(f"Key: {st['key']}" if st["mode"] != "record" else "")
        self.counts.setText(f"Movements: {st['strokes']}    Letters: {st['k']}")
        links = st.get("link")
        for i, d in enumerate(self.dots):
            if links:
                l = links[i]
                state = "ok" if l["connected"] and not l["stale"] else ("warn" if l["connected"] else "bad")
                lat = f", delay {l['latency_ms_p50']:.0f} ms" if l.get("latency_ms_p50") else ""
                d.set(state, f"{'Left' if i == 0 else 'Right'} glove: "
                             f"{'connected' if state == 'ok' else ('waiting for data' if state == 'warn' else 'reconnecting…')}{lat}")
            else:
                d.set("ok", f"{'Left' if i == 0 else 'Right'}: recording replay")
        rows = st["rows"]
        if rows:
            r = np.array([[x if x is not None else np.nan for x in row] for row in rows], float)
            t = r[:, 0] - r[-1, 0]
            self.plots["speed"][0].setData(t, r[:, 1])
            self.plots["speed"][1].setData(t, r[:, 2])
            self.plots["acc"][0].setData(t, np.clip(r[:, 3], *RANGES["acc"]))
            self.plots["fingers"][0].setData(t, r[:, 4])
            self.plots["fingers"][1].setData(t, r[:, 5])
            rec = [s for s in st["recent"] if s.get("conf") is not None]
            if rec:
                tc = np.array([s["end"] for s in rec]) - r[-1, 0]
                self.plots["confidence"][0].setData(tc, np.array([s["conf"] for s in rec]))
        self.strip.set_items(st["recent"])
        if st.get("progress") is not None:
            self.progress.setVisible(True)
            self.progress.setValue(int(100 * min(1.0, st["progress"])))


class ReviewPage(QtWidgets.QWidget):
    done = QtCore.pyqtSignal(str)

    def __init__(self):
        super().__init__()
        v = QtWidgets.QVBoxLayout(self)
        t = QtWidgets.QLabel("How was it?")
        t.setObjectName("title")
        v.addWidget(t)
        self.info = QtWidgets.QLabel("")
        self.info.setWordWrap(True)
        v.addWidget(self.info)
        r = QtWidgets.QHBoxLayout()
        r.addWidget(QtWidgets.QLabel("Rating"))
        self.rating = QtWidgets.QComboBox()
        self.rating.addItems(["–", "1", "2", "3", "4", "5"])
        r.addWidget(self.rating)
        self.train = QtWidgets.QCheckBox("Use this take to train models")
        self.train.setChecked(True)
        r.addWidget(self.train)
        r.addStretch(1)
        v.addLayout(r)
        self.notes = QtWidgets.QTextEdit()
        self.notes.setPlaceholderText("Notes (music used, how it felt, what to change)…")
        self.notes.setMaximumHeight(110)
        v.addWidget(self.notes)
        self.save_box = QtWidgets.QGroupBox("Save the letters learned in this take as a model")
        s = QtWidgets.QHBoxLayout(self.save_box)
        self.model_name = QtWidgets.QLineEdit()
        self.model_name.setPlaceholderText("model name")
        self.save_b = QtWidgets.QPushButton("Save as model")
        s.addWidget(self.model_name)
        s.addWidget(self.save_b)
        v.addWidget(self.save_box)
        v.addStretch(1)
        b = QtWidgets.QHBoxLayout()
        self.discard = QtWidgets.QPushButton("Discard (moves to trash)")
        self.keep = QtWidgets.QPushButton("Keep take")
        self.keep.setObjectName("primary")
        b.addWidget(self.discard)
        b.addStretch(1)
        b.addWidget(self.keep)
        v.addLayout(b)

    def show_summary(self, mode, summ):
        voc = summ.get("letters") or {}
        lat = (summ.get("midi") or {}).get("lateness_ms") or {}
        self.info.setText(
            f"<b>{MODES[mode]['title']}</b> – {summ.get('duration_s', 0):.0f} s, {summ.get('strokes', 0)} movements, "
            f"{voc.get('k', 0)} letters ({voc.get('births', 0)} new), {summ.get('chords', 0)} chords, "
            f"{summ.get('modulations', 0)} key changes."
            + (f"<br>MIDI timing: median {lat.get('p50', 0):.1f} ms after the decision (p95 {lat.get('p95', 0):.1f} ms)." if lat else ""))
        self.save_box.setVisible(mode in ("teach", "adapt"))
        self.notes.clear()
        self.rating.setCurrentIndex(0)


class LibraryPage(QtWidgets.QWidget):
    back = QtCore.pyqtSignal()

    def __init__(self, lib):
        super().__init__()
        self.lib = lib
        v = QtWidgets.QVBoxLayout(self)
        t = QtWidgets.QLabel("Library and training")
        t.setObjectName("title")
        v.addWidget(t)
        h = QtWidgets.QHBoxLayout()
        box_t = QtWidgets.QGroupBox("Kept takes (tick the ones the model should learn from)")
        lt = QtWidgets.QVBoxLayout(box_t)
        self.takes = QtWidgets.QListWidget()
        lt.addWidget(self.takes)
        self.include_rec = QtWidgets.QCheckBox("Also learn from the development recordings (F01–F03, P01, P02, T01–T03)")
        lt.addWidget(self.include_rec)
        self.encoder_base = QtWidgets.QComboBox()
        lt.addWidget(QtWidgets.QLabel('Movement space for training'))
        lt.addWidget(self.encoder_base)
        rowt = QtWidgets.QHBoxLayout()
        self.name = QtWidgets.QLineEdit()
        self.name.setPlaceholderText("new model name")
        self.train_b = QtWidgets.QPushButton("Train model")
        self.train_b.setObjectName("primary")
        rowt.addWidget(self.name)
        rowt.addWidget(self.train_b)
        lt.addLayout(rowt)
        self.msg = QtWidgets.QLabel("")
        self.msg.setObjectName("hint")
        lt.addWidget(self.msg)
        h.addWidget(box_t, 3)
        box_m = QtWidgets.QGroupBox("Models")
        lm = QtWidgets.QVBoxLayout(box_m)
        self.models = QtWidgets.QListWidget()
        lm.addWidget(self.models)
        h.addWidget(box_m, 2)
        v.addLayout(h, 1)
        b = QtWidgets.QPushButton("Back")
        b.clicked.connect(self.back.emit)
        v.addWidget(b, alignment=QtCore.Qt.AlignmentFlag.AlignLeft)
        self.train_b.clicked.connect(self._train)
        self.refresh()

    def refresh(self):
        self.takes.clear()
        self.encoder_base.clear()
        self.encoder_base.addItem('Fit a new movement space', None)
        for t in self.lib.takes():
            m = t["meta"]
            it = QtWidgets.QListWidgetItem(f"{t['name']}   {t['strokes'] or 0} movements   rating {m.get('rating') or '–'}   {m.get('notes', '')}")
            it.setFlags(it.flags() | QtCore.Qt.ItemFlag.ItemIsUserCheckable)
            it.setCheckState(QtCore.Qt.CheckState.Checked if m.get("use_for_training", True) else QtCore.Qt.CheckState.Unchecked)
            it.setData(QtCore.Qt.ItemDataRole.UserRole, str(t["folder"]))
            self.takes.addItem(it)
        self.models.clear()
        for m in self.lib.models():
            self.models.addItem(f"{m['name']}   {m['meta'].get('k', '?')} letters   {m['meta'].get('created', '')}")
            self.encoder_base.addItem(f"Keep {m['name']} movement space fixed", str(m['path']))

    def _train(self):
        sel = [self.takes.item(i).data(QtCore.Qt.ItemDataRole.UserRole) for i in range(self.takes.count())
               if self.takes.item(i).checkState() == QtCore.Qt.CheckState.Checked]
        sessions = ["F02", "F03", "P01", "P02", "F01b", "T01", "T02", "T03"] if self.include_rec.isChecked() else []
        name = self.name.text().strip() or time.strftime("model_%Y%m%d_%H%M")
        base_model = self.encoder_base.currentData()
        if not sel and not sessions:
            self.msg.setText("Tick at least one take.")
            return
        self.train_b.setEnabled(False)
        self.msg.setText("Training… (about 20 s)")

        def work():
            try:
                p = train_model(self.lib, sel, sessions, name, log=lambda m: None, base_model=base_model)
                QtCore.QMetaObject.invokeMethod(self, "_trained", QtCore.Qt.ConnectionType.QueuedConnection,
                                                QtCore.Q_ARG(str, f"Saved model '{p.stem}'."))
            except Exception as exc:
                QtCore.QMetaObject.invokeMethod(self, "_trained", QtCore.Qt.ConnectionType.QueuedConnection,
                                                QtCore.Q_ARG(str, f"Training failed: {exc}"))
        threading.Thread(target=work, daemon=True).start()

    @QtCore.pyqtSlot(str)
    def _trained(self, text):
        self.msg.setText(text)
        self.train_b.setEnabled(True)
        self.refresh()


class App(QtWidgets.QMainWindow):
    def __init__(self, lib=None):
        super().__init__()
        self.lib = lib or Library()
        self.setWindowTitle("Motion Tokens")
        self.resize(1280, 860)
        self.stack = QtWidgets.QStackedWidget()
        self.setCentralWidget(self.stack)
        self.start_p, self.live_p, self.review_p = StartPage(self.lib), LivePage(), ReviewPage()
        self.lib_p = LibraryPage(self.lib)
        for p in (self.start_p, self.live_p, self.review_p, self.lib_p):
            self.stack.addWidget(p)
        self.start_p.start.connect(self.begin)
        self.start_p.library.connect(lambda: (self.lib_p.refresh(), self.stack.setCurrentWidget(self.lib_p)))
        self.lib_p.back.connect(lambda: (self.start_p.refresh(), self.stack.setCurrentWidget(self.start_p)))
        self.live_p.stop.connect(self.end)
        self.review_p.keep.clicked.connect(self.keep)
        self.review_p.discard.clicked.connect(self.discard)
        self.review_p.save_b.clicked.connect(self.save_vocab)
        self.session = None
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.folder = None

    def begin(self, cfg):
        try:
            self.session = Session(cfg["mode"], cfg["model"], source=cfg["source"], replay=cfg["replay"],
                                   midi=cfg["midi"], speed=1.0, label=cfg["label"], library=self.lib, log=lambda m: None,
                                   teach_from_scratch=cfg['mode'] == 'teach' and cfg['model'] is None)
            self.session.start()
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Could not start", f"{exc}\n\n{traceback.format_exc(limit=2)}")
            self.session = None
            return
        self.cfg = cfg
        self.stack.setCurrentWidget(self.live_p)
        self.timer.start(50)

    def tick(self):
        if self.session is None:
            return
        try:
            st = self.session.status()
            self.live_p.show_status(st, MODES[self.cfg["mode"]]["title"])
            if st.get('error'):
                self.end()
                QtWidgets.QMessageBox.critical(self, 'Take interrupted', st['error'])
                return
            if self.cfg["source"] == "replay" and not any(t.is_alive() for t in self.session.threads):
                self.end()
        except Exception:
            traceback.print_exc()

    def end(self):
        self.timer.stop()
        if self.session is None:
            return
        self.folder, summ = self.session.stop()
        self.review_p.show_summary(self.cfg["mode"], summ)
        self.stack.setCurrentWidget(self.review_p)

    def keep(self):
        r = self.review_p.rating.currentText()
        self.lib.keep(self.folder, rating=None if r == "–" else int(r), notes=self.review_p.notes.toPlainText(),
                      use_for_training=self.review_p.train.isChecked())
        self._home()

    def discard(self):
        if QtWidgets.QMessageBox.question(self, "Discard take", "Move this take to the trash? (It can be restored.)") \
                == QtWidgets.QMessageBox.StandardButton.Yes:
            self.lib.discard(self.folder)
            self._home()

    def save_vocab(self):
        name = self.review_p.model_name.text().strip() or time.strftime("taught_%Y%m%d_%H%M")
        try:
            p = self.session.save_vocabulary_as_model(name)
            self.review_p.save_b.setText(f"Saved: {p.stem}")
            self.review_p.save_b.setEnabled(False)
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "Not saved", str(exc))

    def _home(self):
        self.session = None
        self.review_p.save_b.setEnabled(True)
        self.review_p.save_b.setText("Save as model")
        self.start_p.refresh()
        self.stack.setCurrentWidget(self.start_p)

    def closeEvent(self, event):
        if self.session is not None and self.session.finished is None:
            self.timer.stop()
            try:
                self.session.stop()  # Preserve undecided takes in the inbox.
            except Exception as exc:
                QtWidgets.QMessageBox.critical(self, 'Could not close take', str(exc))
                event.ignore()
                return
        event.accept()


def main(argv=None):
    app = QtWidgets.QApplication(argv or sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    w = App()
    w.show()
    return app.exec()
