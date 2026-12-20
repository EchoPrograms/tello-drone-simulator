"""Tello Lab desktop. The Qt thread owns the renderer and receives immutable frames."""

import json, sys, time, traceback, copy
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2 as cv
import numpy as np
import glfw
from PySide6 import QtCore as Q, QtWidgets as W, QtGui as G
from lab_chart import TelemetryChart
from lab_dialogs import (
    button,
    combo,
    dialog,
    row,
    pick,
    error,
    editor,
    settings,
    script,
)
import lab_config as config
import lab_render_jobs as rendering
import lab_study as study
import lab_interfaces as interfaces
import lab_view as view
from tello_debug import render_frame
from lab_engine import Engine
from lab_pacing import FramePacer
from lab_playback import Playback
from lab_recordings import Library, clock as clip_clock
from tello_paths import RUNS, ROOT, repository
import tello_settings as layout
from tello_launch import preset, MODES

from lab_style import theme, mono, Readings, SPACE, toolbar, transport_icon


class ViewModeDelegate(W.QStyledItemDelegate):
    """Decorate the popup without changing the mode names used by the renderer."""

    def displayText(self, value, locale):
        action = {"Follow": "Follow aircraft", "Placement": "Placement"}.get(value)
        return self.parent().shortcut_label(action, value) if action else value


def title(text):
    w = W.QLabel(text)
    w.setObjectName("heading")
    return w


def column(*widgets):
    box = W.QWidget()
    line = W.QVBoxLayout(box)
    line.setContentsMargins(SPACE, SPACE, SPACE, SPACE)
    line.setSpacing(SPACE)
    for w in widgets:
        line.addWidget(w)
    return box


def logbox():
    w = W.QPlainTextEdit()
    w.setFont(mono())
    w.setLineWrapMode(W.QPlainTextEdit.NoWrap)
    w.setReadOnly(True)
    w.setMaximumBlockCount(400)
    return w


class Image(W.QLabel):
    def __init__(self, text=""):
        super().__init__(text)
        self.setAlignment(Q.Qt.AlignCenter)
        self.setMinimumSize(90, 60)
        self.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Ignored)
        self.setStyleSheet("background:#09121b;color:#bfd7e4")

    _source = None

    def show_rgb(self, img):
        # Only detached, read-only preview buffers can be reused. Camera
        # producers are allowed to overwrite their buffers on every frame.
        if not img.flags.writeable:
            if (self._source is img and self._size == self.size()
                    and self.pixmap().cacheKey() == self._pixmap_key):
                return False
            self._source = img
            self._size = self.size()
        else:
            self._source = None
        img = np.ascontiguousarray(img)
        h, w = img.shape[:2]
        self.shape = (w, h)
        pm = G.QPixmap.fromImage(
            G.QImage(img.data, w, h, 3 * w, G.QImage.Format_RGB888)
        )
        self.setPixmap(
            pm.scaled(
                self.size(),
                Q.Qt.KeepAspectRatio,
                Q.Qt.SmoothTransformation,
            )
        )

        if self._source is not None:
            self._pixmap_key = self.pixmap().cacheKey()
        return True

    def xy(self, e):
        w, h = self.shape
        k = min(self.width() / w, self.height() / h)
        return np.array(
            [
                (e.position().x() - self.width() / 2) / k + w / 2,
                (e.position().y() - self.height() / 2) / k + h / 2,
            ]
        )


class Console:
    def __init__(self, out, lines):
        self.out = out
        self.lines = lines

    def write(self, s):
        if s.strip():
            self.lines.append(s.strip())
        return self.out.write(s)

    def flush(self):
        self.out.flush()

    def __getattr__(self, k):
        return getattr(self.out, k)


class Lab(W.QMainWindow):
    def __init__(self, flight, args, names, run):
        super().__init__()
        self.setWindowTitle("Tello Lab    /    Offline simulator")
        self.resize(1430, 940)
        self.c = args.config
        if self.c.get("go2"):
            self.setWindowTitle("Tello Lab + Go2 EDU    /    Offline simulator")
        self.names = names
        self.args = args
        self.engine = e = Engine(flight, args, names, run)
        self.hist = deque(maxlen=150)
        self.renderer = None
        self.views_worker = rendering.RenderLane(self, self.show_preview)
        self.displayed = None
        self.camera_views = {}
        self.f = None
        self.project = None
        self.tracking = view.FollowCamera()
        self.map_pan = np.zeros(2)
        self.map_zoom = 1.
        self.panning = False
        self.top = False
        self.drag = None
        self.keys = set()
        self.in_placement = False
        self.views = []
        self.review = None
        self.other = None
        self.rate = 0
        self.step = 0
        self.last = time.monotonic()
        self.web = None
        self.sdk = False
        self.child = None
        self.auto = False
        self.regression = []
        self.tip = 0
        self.actions = {}
        self.shortcut_widgets = []
        self.flags = {}
        self.fronts = [None] * 5
        self.ui_path = RUNS / "workspace.json"
        self.prefs = (
            json.loads(self.ui_path.read_text()) if self.ui_path.exists() else {}
        )
        self.scripts = layout.lab_routines(layout.load(names))
        self.src = study.revision()
        theme(self.prefs.get("light", False))
        self.status = title("Initializing")
        self.status.setMinimumWidth(84)
        self.stats = W.QLabel("Preparing simulation")
        self.stats.setFont(mono())
        self.stats.setAlignment(Q.Qt.AlignRight | Q.Qt.AlignVCenter)
        self.stats.setSizePolicy(W.QSizePolicy.Expanding, W.QSizePolicy.Fixed)
        self.stats.setMinimumWidth(155)
        self.stats.setContentsMargins(10,0,4,0)
        self.speed = combo(["0.25", "0.5", "1", "2", "4"], 1)
        self.speed.currentTextChanged.connect(lambda v: setattr(e, "speed", float(v)))
        self.record = button("Record", lambda: e.post("record"))
        self.record.setToolTip("Start or finish a clip without interrupting the simulation")
        self.saved_until = 0
        self.runbtn = button("Run", self.launch)
        transport_icon(self.runbtn,"play")
        self.stopbtn = button("Land", lambda: e.post("land"))
        transport_icon(self.stopbtn,"land")
        self.pause = transport_icon(button("Pause", self.toggle),"pause")
        self.routines = W.QListWidget()
        self.routines.setAlternatingRowColors(True)
        self.routines.addItems([item["label"] for item in self.scripts["scripts"]])
        self.routines.itemDoubleClicked.connect(self.launch)
        self.mode = combo(MODES, args.control)
        self.size = combo(range(2, 6), 5)
        self.cycles = W.QSpinBox()
        self.cycles.setRange(0, 999)
        self.cycles.setValue(args.cycles)
        self.cycles.setSpecialValueText("Loop")
        self.mat = combo(["Original", "Slate", "Grid"])
        self.mat.currentTextChanged.connect(lambda x: e.post("mat", x))
        self.wind = combo(["indoor", "draft", "fan", "ac", "window"], self.c["airflow"])
        self.wind.currentTextChanged.connect(lambda x: e.post("airflow", x))
        self.net = combo(["clean", "normal", "busy"], args.network)
        self.net.currentTextChanged.connect(lambda x: e.post("network", x))
        self.left = column(
            title("Routines"),
            self.routines,
            row(
                self.hint(button("+ Script", self.add_script), "Add script"),
                button("Remove", self.remove),
            ),
            self.mode,
            row("Fleet", self.size, "Cycles", self.cycles),
            title("Environment"),
            row(self.hint(W.QLabel("Mat"), "Change mat"), self.mat),
            row("Airflow", self.wind),
            row(self.hint(W.QLabel("Radio"), "Radio profile"), self.net),
            self.hint(button("Room editor", lambda: self.apply(editor(self.c))), "Room editor"),
            self.hint(button("Lab settings", lambda: self.apply(settings(self.c))), "Settings"),
        )
        self.left.setMinimumWidth(188)
        self.left.setMaximumWidth(255)
        self.viewport = Image("Loading laboratory")
        self.viewport.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Expanding)
        self.mode3 = combo(
            ["Orbit", "Top down", "Follow", "First person", "Placement", "Compare"]
        )
        if self.c.get("go2"):
            self.mode3.addItem("Follow Go2")
        self.mode3.currentTextChanged.connect(self.view_changed)
        self.viewport.setFocusPolicy(Q.Qt.ClickFocus)
        self.viewport.setToolTip("Left-drag to orbit · Right or middle drag to pan · Scroll to zoom")
        self.viewport.mousePressEvent = self.press
        self.viewport.mouseMoveEvent = self.move
        self.viewport.mouseDoubleClickEvent = self.follow
        self.viewport.wheelEvent = self.zoom
        self.lift = button("Takeoff / land", lambda: e.post("toggle", e.index))
        self.lift.setToolTip(
            "Take off or land the selected drone in manual mode"
        )
        self.manual_button = button("Fly drone" if self.c.get("go2") else "Manual", self.manual)
        self.manual_button.setCheckable(True)
        self.recall_button = button("Recall", self.recall)
        self.recall_button.setEnabled("view" in self.prefs)
        self.drive_button = button("Drive Go2", lambda: self.robot.toggle())
        self.drive_button.setCheckable(True)
        self.center = column(
            toolbar(
                self.mode3,
                self.hint(button("Home", self.home), "Home"),
                button("Bookmark", self.bookmark),
                self.recall_button,
                None,
                *((self.hint(self.drive_button,"Drive Go2"),) if self.c.get("go2") else ()),
                self.hint(self.manual_button, "Manual"),
                self.lift,
            ),
            self.viewport,
        )

        self.which = combo([])
        self.which.currentIndexChanged.connect(self.select_aircraft)
        self.flight_speed = combo(["0.5", "1", "1.5", "2", "3", "4", "5", "6", "7", "8"], "1.5")
        self.flight_speed.setAccessibleName("Manual flight speed in metres per second")
        self.flight_speed.setToolTip("Horizontal speed request at full stick. Higher settings allow steeper banks.")
        self.flight_speed.setCurrentText(str(self.prefs.get("manual_speed", "1.5")))
        e.manual_speed = float(self.flight_speed.currentText())
        self.flight_speed.currentTextChanged.connect(self.set_flight_speed)
        self.inspect = Readings(["Signal", "Reading"], 10)
        self.inspect.horizontalHeader().hide()
        self.inspect.setFixedHeight(224)
        self.inspect.setFocusPolicy(Q.Qt.NoFocus)
        self.camera = Image("Waiting for flight")
        self.camera.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Expanding)
        self.camtype = combo(
            ["Processed", "Raw", "Threshold", "Flow", "Front", "Detection"]
        )
        self.linkbtn = button("Disconnect", lambda: e.post("link", e.index))
        self.cutbtn = button("Cut motors", lambda: e.post("cut", e.index))
        self.cutbtn.setObjectName("land")
        self.right = column(
            self.hint(title("Aircraft"), "Next drone"),
            self.which,
            row("Manual speed", self.flight_speed, "m/s"),
            self.inspect,
            row(self.linkbtn, self.cutbtn),
            self.hint(title("Camera"), "Camera mode"),
            self.camtype,
            self.camera,
        )
        self.right.setMinimumWidth(232)
        self.right.setMaximumWidth(510)
        up = W.QSplitter()
        up.addWidget(self.left)
        up.addWidget(self.center)
        up.addWidget(self.right)
        up.setSizes([205, 920, 270])
        self.tabs = W.QTabWidget()
        self.tabs.setMinimumHeight(100)
        self.fleet = Readings(
            [
                "Aircraft",
                "State",
                "Charge",
                "Altitude (m)",
                "Speed (m/s)",
                "Tracking",
                "Error (cm)",
                "Gap (cm)",
                "Link (dBm)",
            ],
            5,
        )
        self.fleet.currentCellChanged.connect(
            lambda i, *_: self.which.setCurrentIndex(i) if i >= 0 else None
        )
        self.which.currentIndexChanged.connect(self.fleet.selectRow)
        self.tabs.addTab(self.fleet, "Fleet")
        self.graph = TelemetryChart()
        self.field = combo(
            [
                "X (m)",
                "Y (m)",
                "Altitude (m)",
                "Roll (°)",
                "Pitch (°)",
                "Yaw (°)",
                "Position error (m)",
                "Voltage (V)",
                "Current (A)",
                "Motor 1 (RPM)",
                "Motor 2 (RPM)",
                "Motor 3 (RPM)",
                "Motor 4 (RPM)",
                "Temperature (°C)",
                "Latency (ms)",
                "Camera (ms)",
                "Flow support",
                "Nearest (m)",
                "Command delay (ms)",
            ],
            "Position error (m)",
        )
        self.plots = [W.QCheckBox(str(i + 1)) for i in range(5)]
        for w in self.plots:
            w.setChecked(True)
        self.tabs.addTab(column(row(self.field, *self.plots), self.graph), "Telemetry")
        dashboard = W.QWidget()
        grid = W.QGridLayout(dashboard)
        for i in range(6):
            w = Image()
            w.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Expanding)
            sel = (
                combo(["Raw", "Processed", "Threshold", "Flow", "Front", "Detection"])
                if i < 5
                else title("Plan view")
            )
            self.views.append((w, sel))
            if i < 5:
                sel.setAccessibleName(f"Drone {i + 1} camera")
                w.mousePressEvent = lambda ev, j=i: self.which.setCurrentIndex(j)
            grid.addWidget(
                column(row(str(i + 1) if i < 5 else "", sel), w), i // 3, i % 3
            )
        self.tabs.addTab(dashboard, "Vision")
        self.logs = [logbox() for _ in range(4)]
        for w, name in zip(self.logs, ["Network", "Events", "Console", "Performance"]):
            self.tabs.addTab(w, name)
        self.timeline = W.QSlider(Q.Qt.Horizontal)
        self.timeline.valueChanged.connect(self.seek)
        self.markers = combo([])
        self.markers.setFixedWidth(188)
        self.markers.activated.connect(self.go_to_event)
        self.play_button = button("Play", self.toggle)
        self.reverse = W.QPushButton("Reverse")
        self.reverse.setCheckable(True)
        self.reverse.toggled.connect(self.change_direction)
        self.play_speed = combo(["0.25", "0.5", "1", "2", "4"], 1)
        self.play_speed.setAccessibleName("Playback speed")
        self.elapsed = W.QLabel()
        self.elapsed.setFont(mono())
        self.elapsed.setSizePolicy(W.QSizePolicy.Expanding, W.QSizePolicy.Fixed)
        self.timeline.setMinimumWidth(100)
        self.timeline.sliderPressed.connect(lambda: self.play(0))
        self.playbar = toolbar(
            button("Back to live", self.live), None,
            button("Previous frame", lambda: self.jump(-1)),
            self.play_button, button("Next frame", lambda: self.jump(1)),
            self.reverse, "Speed", self.play_speed, None,
            self.timeline, self.elapsed, self.markers,
        )
        self.playbar.layout().setStretchFactor(self.timeline, 1)
        self.playbar.hide()
        self.library = Library(self)
        self.tabs.addTab(self.library, "Recordings")
        self.robot = None
        if self.c.get("go2"):
            from go2_panel import Panel
            self.robot = Panel(self,Image,column)
        self.split = W.QSplitter(Q.Qt.Vertical)
        self.split.addWidget(up)
        self.split.addWidget(self.tabs)
        self.split.setSizes([700, 170])
        self.split.setStretchFactor(0, 1)
        self.split.setStretchFactor(1, 0)
        self.split.splitterMoved.connect(self.remember_height)
        self.tabs.currentChanged.connect(self.tab_changed)
        self.note = W.QLabel("Select a routine or start manual flight")
        self.note.setObjectName("muted")
        self.note.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Fixed)
        self.note.setTextFormat(Q.Qt.PlainText)
        self.up = up
        self.up.setStretchFactor(1, 1)
        self.up.setSizes(self.prefs.get("sizes", [205, 1000, 256]))
        self.up.setCollapsible(1, False)
        self.split.setCollapsible(0, False)
        for widget, name in [
            (self.which, "Selected aircraft"),
            (self.mode, "Control mode"),
            (self.mode3, "Viewport"),
            (self.mat, "Mission mat"),
            (self.wind, "Airflow"),
            (self.net, "Radio profile"),
            (self.speed, "Simulation speed"),
            (self.size, "Aircraft count for centralized Echelon"),
            (self.field, "Chart variable"),
            (self.cycles, "Cruise cycles"),
            (self.camtype, "Camera view"),
            (self.timeline, "Recording position"),
            (self.markers, "Event markers"),
            (self.routines, "Routines"),
        ]:
            widget.setAccessibleName(name)
            widget.setToolTip(name)
        self.mode.currentTextChanged.connect(self.enable_fleet)
        self.routines.currentRowChanged.connect(self.enable_fleet)
        self.enable_fleet()
        divider = W.QFrame()
        divider.setObjectName("toolDivider")
        divider.setFixedHeight(1)
        self.live_bar = toolbar(
            self.status, None, self.hint(self.runbtn, "Run"), self.pause,
            self.hint(self.stopbtn, "Land"),
            self.hint(transport_icon(button("Reset", self.reset),"reset"), "Reset"),
            None, "Speed", self.speed, None, self.record,
            button("Recordings", lambda: self.tabs.setCurrentIndex(7)), self.stats,
        )
        self.setCentralWidget(
            column(
                self.live_bar,
                self.playbar,
                divider,
                self.split,
                self.note,
            )
        )
        if "--control" not in sys.argv:
            self.mode.setCurrentText(self.prefs.get("control", args.control))
        self.camtype.setCurrentText(self.prefs.get("camera", "Processed"))
        self.field.setCurrentText(self.prefs.get("metric", "Position error (m)"))
        for (_, sel), mode in zip(self.views[:5], self.prefs.get("feeds", [])):
            sel.setCurrentText(mode)
        self.menus()
        self.mode3.setItemDelegate(ViewModeDelegate(self))
        self.hint(self.flags["Estimate"], "Estimated position")
        self.refresh_shortcuts()
        W.QApplication.instance().installEventFilter(self)
        self.history_time = -1
        self.fps = self.rtf = 0.0
        self.frames = 0
        self.wall = time.monotonic()
        self.simtime = 0
        self.last_ui = 0
        self.pacer = FramePacer()
        self.timer = Q.QTimer(self)
        self.timer.setTimerType(Q.Qt.PreciseTimer)
        self.timer.timeout.connect(self.draw)
        self.timer.start(round(1000 / self.c["render_fps"]))
        self.source_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="source")
        self.source_job = None
        self.watcher = Q.QTimer(self)
        self.watcher.timeout.connect(self.watch)
        self.watcher.start(4500)
        self.out = sys.stdout
        sys.stdout = Console(sys.stdout, e.messages)
        e.start()

    def remember_height(self, *_):
        tab = self.tabs.currentIndex()
        if tab == 7:
            self.prefs["library_height"] = self.split.sizes()[1]
        elif tab not in (2, 8, 9, 10):
            self.prefs["graph_height" if tab == 1 else "bottom"] = self.split.sizes()[1]

    def tab_changed(self, i):
        h = self.split.height()
        bottom = (
            round(0.52 * h)
            if i in (2,8,9,10)
            else (self.prefs.get("bottom", 174) if i != 7 else self.prefs.get("library_height", 230))
        )
        if i == 7:
            self.library.refresh()
        if i == 1:
            bottom = self.prefs.get("graph_height", max(210, round(0.26 * h)))
        self.split.setSizes([max(250, h - bottom), bottom])

    def enable_fleet(self, *_):
        i = self.routines.currentRow()
        enabled = (
            i >= 0
            and self.mode.currentText() == "centralized"
            and "echelon" in self.scripts["scripts"][i]["args"].lower()
        )
        if not enabled:
            self.size.setCurrentText("5")
        self.size.setEnabled(enabled)

    def colors(self):
        self.prefs["light"] = not self.prefs.get("light", False)
        theme(self.prefs["light"])

    def hint(self, widget, action):
        self.shortcut_widgets.append((widget, action, widget.text()))
        return widget

    def shortcut_label(self, action, label):
        key = self.actions[action].shortcut().toString(G.QKeySequence.NativeText)
        return f"{label} ({key})" if key else label

    def crash_label(self):
        for i, item in enumerate(self.scripts["scripts"]):
            if item["file"] == layout.DEMO:
                row = self.routines.item(i)
                row.setText(self.shortcut_label("Collision demo", item["label"]))
                row.setToolTip("Five drones fly to random mat points at full speed until stopped.")

    def crash_test(self):
        for i, item in enumerate(self.scripts["scripts"]):
            if item["file"] == layout.DEMO:
                self.routines.setCurrentRow(i)
                self.launch()
                return
        self.start(preset("collision-demo"))

    def refresh_shortcuts(self):
        self.crash_label()
        for widget, action, label in self.shortcut_widgets:
            widget.setText(self.shortcut_label(action, label))
        for widget, key, names in (
            (self.play_button,"Pause",("Play","Pause")),
            (self.pause,"Pause",("Pause","Resume")),
            (self.lift,"Lift or land",("Take off","Land drone")),
            (self.linkbtn,"Toggle link",("Disconnect","Reconnect")),
        ):
            widget.setMinimumWidth(0)
            width = max(widget.fontMetrics().horizontalAdvance(self.shortcut_label(key,n)) for n in names)
            widget.setMinimumWidth(width + (40 if widget is self.pause else 20))
        self.tabs.setTabText(0, self.shortcut_label("Fleet status", "Fleet"))
        self.tabs.setTabText(2, self.shortcut_label("Camera grid", "Vision"))

    def menus(self):
        e = self.engine
        for name, actions in {
            "File": [
                ("Open recording", "Ctrl+O", self.open),
                ("Load profile", "", self.import_profile),
                ("Save profile", "", self.save_profile),
                (
                    "Save snapshot",
                    "Ctrl+S",
                    lambda: e.post("save", RUNS / "snapshot.json"),
                ),
                (
                    "Restore flight state",
                    "",
                    lambda: e.post("restore", RUNS / "snapshot.json"),
                ),
                ("Quit", "Ctrl+Q", self.close),
            ],
            "Routines": [
                ("Add script", "Ctrl+N", self.add_script),
                ("Edit arguments", "Ctrl+E", self.edit_script),
                ("Move up", "Alt+Up", lambda: self.reorder(-1)),
                ("Move down", "Alt+Down", lambda: self.reorder(1)),
                ("Import layout", "", self.import_layout),
                ("Export layout", "", self.export_layout),
                (
                    "Default routines",
                    "",
                    lambda: self.layout_update(layout.defaults(self.names)),
                ),
            ],
            "Simulation": [
                ("Position mode", "F3", lambda: e.post("position")),
                ("Fleet status", "F4", lambda: self.tabs.setCurrentIndex(0)),
                ("Toggle link", "F5", lambda: e.post("link", e.index)),
                (
                    "Radio profile",
                    "F8",
                    lambda: self.net.setCurrentIndex(
                        (self.net.currentIndex() + 1) % self.net.count()
                    ),
                ),
                ("Record flights", "F9", lambda: e.post("record")),
                ("Review latest", "F10", lambda: self.open(self.library.newest)),
                ("Run", "Return", self.launch),
                ("Pause", "Space", self.toggle),
                ("Land", "L", lambda: e.post("land")),
                ("Reset", "R", self.reset),
                ("Manual", "M", self.manual),
                ("Lift or land", "T", lambda: e.post("toggle", e.index)),
                ("Collision demo", "K", self.crash_test),
                ("Toggle leader monitor", "F6", lambda: e.post("monitor")),
            ],
            "Environment": [
                ("Light background", "Shift+B", self.background),
                (
                    "Change mat",
                    "B",
                    lambda: self.mat.setCurrentIndex(
                        (self.mat.currentIndex() + 1) % self.mat.count()
                    ),
                ),
                ("Room editor", "", lambda: self.apply(editor(self.c))),
                ("Settings", "F2", lambda: self.apply(settings(self.c))),
                ("Shortcuts", "", self.shortcuts),
            ],
            "View": [
                ("Follow aircraft", "F", lambda: self.mode3.setCurrentText("Follow")),
                ("Estimated position", "G", lambda: self.flags["Estimate"].toggle()),
                (
                    "Camera mode",
                    "X",
                    lambda: self.camtype.setCurrentIndex(
                        (self.camtype.currentIndex() + 1) % self.camtype.count()
                    ),
                ),
                ("Switch light / dark", "", self.colors),
                ("Home", "Home", self.home),
                ("Full screen", "F11", self.full),
                (
                    "Next drone",
                    "C",
                    lambda: self.which.setCurrentIndex((e.index + 1) % 5),
                ),
                ("Placement", "P", lambda: self.mode3.setCurrentText("Orbit" if self.in_placement else "Placement")),
                ("Camera grid", "V", lambda: self.tabs.setCurrentIndex(2)),
            ],
            "Research": [
                ("Export ROS 2 bag", "", self.bag),
                ("Experiments", "", self.batch),
                ("Compare reports", "", self.reports),
                ("Compare flight", "", self.compare),
                ("Fit selected aircraft", "", self.fit),
                ("Validate with held-out CSV", "", self.validate_csv),
                ("Load network trace", "", self.trace),
                ("Watch and run regression", "", self.regress),
                ("Loopback SDK", "", self.endpoints),
                ("Read-only web dashboard", "", self.dashboard),
            ],
            "Help": [("Guide", "F1", self.help), ("Walkthrough", "", self.tutorial)],
        }.items():
            if name == "Environment" and self.c.get("go2"):
                from go2 import MODES
                self.dog_menu = self.menuBar().addMenu("Go2")
                self.gaits = {}
                drive = self.dog_menu.addAction("Drive Go2")
                drive.setShortcut(self.prefs.get("keys",{}).get("Drive Go2","Ctrl+M"))
                drive.setAutoRepeat(False)
                drive.triggered.connect(self.robot.drive.click)
                self.actions["Drive Go2"] = drive
                for mode, key in zip(MODES, ["End", "Ctrl+Up", "Ctrl+Down", "Ctrl+Left", "Ctrl+Right"]):
                    act = self.dog_menu.addAction(mode)
                    act.setCheckable(True)
                    text = "Go2 " + mode
                    act.setShortcut(self.prefs.get("keys", {}).get(text, key))
                    act.triggered.connect(lambda checked, m=mode: self.robot.command(m))
                    self.gaits[mode] = self.actions[text] = act
                self.dog_menu.addSeparator()
                self.dog_menu.addAction("Controls and sensors", lambda: self.tabs.setCurrentWidget(self.robot.tab))
                self.dog_menu.addAction("LiDAR mapping and exploration", lambda: self.tabs.setCurrentWidget(self.robot.mapping.tab))
                self.dog_menu.addAction("Ubuntu shell", self.robot.open_terminal)
                self.dog_menu.addAction("Follow Go2", lambda: self.mode3.setCurrentText("Follow Go2"))
            menu = self.menuBar().addMenu(name)
            for text, key, fn in actions:
                act = menu.addAction(text)
                act.setShortcut(self.prefs.get("keys", {}).get(text, key))
                act.triggered.connect(lambda checked=False, fn=fn: fn())
                if text in ("Manual", "Lift or land", "Next drone", "Pause", "Placement", "Record flights", "Review latest"):
                    act.setAutoRepeat(False)
                self.actions[text] = act
            if name == "View":
                apartment = menu.addMenu("Apartment")
                shell = G.QActionGroup(apartment)
                if self.prefs.get("apartment_view") not in view.APARTMENT_VIEWS:
                    self.prefs["apartment_view"] = "Solid walls"
                for label in view.APARTMENT_VIEWS:
                    action = apartment.addAction(label)
                    shell.addAction(action)
                    action.setCheckable(True)
                    action.setChecked(label == self.prefs["apartment_view"])
                    action.triggered.connect(
                        lambda _, value=label: self.prefs.update(apartment_view=value)
                    )
                pacing = menu.addMenu("Viewport pacing")
                group = G.QActionGroup(pacing)
                for mode in ("Automatic", "Power saver", "Fixed"):
                    action = pacing.addAction(mode)
                    group.addAction(action)
                    action.setCheckable(True)
                    action.setChecked(mode == self.prefs.get("pacing", "Automatic"))
                    action.triggered.connect(
                        lambda _, m=mode: self.prefs.update(pacing=m)
                    )
        background = self.actions["Light background"]
        background.setCheckable(True)
        background.setChecked(self.prefs.get("light_background", False))
        self.background()
        menu = self.menuBar().addMenu("Overlays")
        for name in view.OVERLAYS:
            a = menu.addAction(name)
            a.setCheckable(True)
            a.setChecked(name in self.prefs.get("flags", ["Identity", "Warning"]))
            self.flags[name] = a

    def background(self):
        light = self.actions["Light background"].isChecked()
        self.prefs["light_background"] = light
        self.viewport.setStyleSheet(
            "background:#d8dcdf;color:#273038"
            if light
            else "background:#09121b;color:#bfd7e4"
        )

    def full(self):
        hide = not self.isFullScreen()
        for w in (self.left, self.right, self.tabs):
            w.setVisible(not hide)
        self.showFullScreen() if hide else self.showNormal()

    def shortcuts(self):
        d = dialog("Keyboard shortcuts")
        scroll = W.QScrollArea()
        scroll.setWidgetResizable(True)
        box = W.QWidget()
        form = W.QFormLayout(box)
        scroll.setWidget(box)
        d.box.addWidget(scroll)
        edits = {}
        for k, a in self.actions.items():
            edits[k] = W.QKeySequenceEdit(a.shortcut())
            form.addRow(k, edits[k])
        d.box.addWidget(button("Save", d.accept))
        if d.exec():
            self.prefs["keys"] = {
                k: w.keySequence().toString() for k, w in edits.items()
            }
            for k, a in self.actions.items():
                a.setShortcut(self.prefs["keys"][k])
            self.refresh_shortcuts()

    def toggle(self):
        if self.review:
            self.play(0 if self.rate else -1 if self.reverse.isChecked() else 1)
        else:
            self.clear_controls()
            self.engine.post("pause")

    def manual(self):
        if self.robot and not self.engine.manual:
            self.robot.mode.setCurrentIndex(0)
        if self.review:
            return
        if self.in_placement:
            self.mode3.setCurrentText("Orbit")
            if self.engine.manual:
                self.viewport.setFocus()
                return
        self.clear_controls()
        self.viewport.setFocus()
        self.engine.post("launch", "idle" if self.engine.manual else "manual", None)

    def launch(self, *a):
        i = self.routines.currentRow()
        if i < 0:
            self.note.setText("Select a routine first")
            return
        self.start(self.scripts["scripts"][i].copy())

    def start(self, item):
        if self.review:
            return
        from tello_launch import resolve

        if (
            item["file"] == "main.py"
            and self.size.currentText() != "5"
            and "--fleet-size" not in item["args"]
        ):
            item["args"] += " --fleet-size " + self.size.currentText()
        try:
            resolve(item, self.mode.currentText())
        except ValueError as ex:
            return error(ex)
        if self.mode3.currentText() == "Placement":
            self.mode3.setCurrentText("Orbit")
        self.args.control = self.mode.currentText()
        self.args.cycles = self.cycles.value()
        self.clear_controls()
        self.engine.post("launch", "script-0", item)

    def layout_update(self, data, index=-1):
        try:
            layout.lab_routines(data)
            layout.save(layout.CONFIG, data)
        except (ValueError, OSError) as ex:
            return error(ex)
        self.routines.clear()
        self.scripts = data
        self.routines.addItems([item["label"] for item in data["scripts"]])
        self.crash_label()
        self.mode.setCurrentText(data["control"])
        self.routines.setCurrentRow(index)

    def edit_script(self):
        index = self.routines.currentRow()
        if index < 0:
            return
        data = copy.deepcopy(self.scripts)
        item = data["scripts"][index]
        d = dialog("Routine arguments")
        d.resize(620, 180)
        label = W.QLineEdit(item["label"])
        args = W.QLineEdit(item["args"])
        d.box.addWidget(W.QLabel(item["file"]))
        d.box.addWidget(row("Label", label))
        d.box.addWidget(row("Arguments", args))
        d.box.addWidget(row(button("Cancel", d.reject), button("Save", d.accept)))
        if d.exec():
            item.update(label=label.text(), args=args.text())
            self.layout_update(data, index)

    def reorder(self, step):
        i = self.routines.currentRow()
        j = i + step
        data = copy.deepcopy(self.scripts)
        items = data["scripts"]
        if i >= 0 and 0 <= j < len(items):
            items.insert(j, items.pop(i))
            self.layout_update(data, j)

    def import_layout(self):
        path = pick("Import layout")
        if path:
            self.layout_update(json.loads(Path(path).read_text()))

    def export_layout(self):
        path = W.QFileDialog.getSaveFileName(
            self, "Export layout", str(RUNS / "routines.json"), "*.json"
        )[0]
        if path:
            layout.save(Path(path), dict(self.scripts, control=self.mode.currentText()))

    def add_script(self):
        item = script()
        if item:
            data = copy.deepcopy(self.scripts)
            data["scripts"].append(item)
            try:
                layout.save(layout.CONFIG, data)
            except ValueError as ex:
                return error(ex)
            self.scripts = data
            self.routines.addItem(item["label"])
            self.crash_label()

    def remove(self):
        i = self.routines.currentRow()
        if i >= 0 and self.routines.count() > 1:
            self.routines.takeItem(i)
            self.scripts["scripts"].pop(i)
            layout.save(layout.CONFIG, self.scripts)
            self.enable_fleet()

    def apply(self, c):
        if not c:
            return
        if self.c.get("go2"):
            c["go2"] = self.c["go2"]
        config.validate(c)
        self.c = c
        with Q.QSignalBlocker(self.library.video):
            self.library.video.setChecked(c["record_video"])
        config.save(config.CONFIG, c)
        self.wind.setCurrentText(c["airflow"])
        self.net.setCurrentText(c["network"])
        self.reset()

    def reset(self):
        if self.robot:
            self.robot.mapping.stop()
        self.clear_controls()
        self.live()
        self.mat.setCurrentIndex(0)
        self.routines.clearSelection()
        self.routines.setCurrentRow(-1)
        self.timer.setInterval(round(1000 / self.c["render_fps"]))
        optics = dict(self.args.optics)
        optics.update({k: self.c[k] for k in ("window", "overhead", "camera_fps")})
        self.engine.post(
            "reset",
            self.c,
            optics,
            "perfect" if self.c["profile"] == "Perfect" else "realistic",
            self.net.currentText(),
        )

    def import_profile(self):
        p = pick("Import hardware and environment")
        if p:
            self.apply(config.load(p, self.c["hardware"]))

    def save_profile(self):
        p = W.QFileDialog.getSaveFileName(
            self, "Export", str(RUNS / "profile.json"), "*.json"
        )[0]
        if p:
            config.save(p, self.c)

    def view_changed(self, name):
        if name == "Compare" and not self.other:
            self.mode3.setCurrentIndex(0)
            self.compare()
            return
        self.top = name in ("Top down", "Placement")
        if self.in_placement != (name == "Placement"):
            self.in_placement = name == "Placement"
            self.clear_controls()
            self.engine.post("placement", self.in_placement)
        self.drag = None
        self.tracking = view.FollowCamera()
        # Frame the subject once. Tracking leaves zoom and elevation under manual control.
        if self.renderer and name == "Follow":
            self.renderer.cam.distance = 1.25
        elif self.renderer and name == "Follow Go2":
            self.renderer.cam.distance = 1.65
        if self.in_placement:
            hint = "Left-drag to place · Right-drag to rotate"
        elif self.top:
            hint = "Drag to pan · Scroll to zoom · Home to reset"
        elif name in ("First person", "Compare"):
            hint = ""
        else:
            hint = "Left-drag to orbit · Right or middle drag to pan · Scroll to zoom"
        self.viewport.setToolTip(hint)

    def home(self):
        self.map_pan.fill(0)
        self.map_zoom = 1.
        self.mode3.setCurrentIndex(0)
        if self.renderer:
            cam = self.renderer.cam
            if self.c.get("room") == "Furnished apartment":
                cam.azimuth, cam.elevation, cam.distance = 90, -69, 15.5
                cam.lookat[:] = [0, 0, .35]
                return
            cam.lookat[:] = [0, 0, 0.23]
            cam.distance = 5.4
            cam.azimuth = 122
            cam.elevation = -39

    def bookmark(self):
        if not self.renderer:
            return
        self.recall_button.setEnabled(True)
        cam = self.renderer.cam
        self.prefs["view"] = [
            cam.distance,
            cam.azimuth,
            cam.elevation,
            cam.lookat.tolist(),
        ]

    def recall(self):
        if "view" in self.prefs:
            self.home()
            cam = self.renderer.cam
            cam.distance, cam.azimuth, cam.elevation, cam.lookat[:] = self.prefs["view"]

    def press(self, e):
        self.drag = None
        if (self.project is None or not hasattr(self.viewport, "shape")
                or self.mode3.currentText() in ("First person", "Compare")):
            return
        p = self.viewport.xy(e)
        self.panning = not self.in_placement and (
            e.button() in (Q.Qt.RightButton, Q.Qt.MiddleButton)
            or bool(e.modifiers() & Q.Qt.ShiftModifier)
        )
        if self.panning:
            self.drag = p
            return
        if e.button() != Q.Qt.LeftButton and not (self.in_placement and e.button() == Q.Qt.RightButton):
            return
        dist, i = min(
            (
                (np.linalg.norm(p - self.project(x)), j)
                for j, x in enumerate((self.displayed or self.f).pos)
                if self.project(x) is not None
            ),
            default=(999, 0),
        )
        if dist < 40:
            self.which.setCurrentIndex(i)
        self.drag = p

    def follow(self, e):
        if e.button() != Q.Qt.LeftButton or self.in_placement:
            return
        self.press(e)
        self.mode3.setCurrentText("Follow")

    def move(self, e):
        if self.drag is None or not e.buttons():
            return
        p = self.viewport.xy(e)
        delta = p - self.drag
        self.drag = p
        if self.mode3.currentText() == "Placement" and not self.review:
            i = self.engine.index
            v = self.f.pos[i, :2]
            xy = (p - self.project([0, 0, 0])) * [1, -1] / 150
            yaw = np.deg2rad(self.f.metrics[i, 5])
            if e.buttons() & Q.Qt.RightButton:
                yaw = np.arctan2(*(xy - v)[::-1])
                xy = v
            elif self.c["snap"]:
                xy = np.round(xy / self.c["snap"]) * self.c["snap"]
            self.engine.post("place", i, xy, yaw)
        elif self.top and not self.in_placement:
            self.map_pan += delta
        elif self.panning:
            cam = self.renderer.cam
            # Convert image pixels to world metres at the orbit center.
            az, el = np.deg2rad([cam.azimuth, cam.elevation])
            right = np.array([np.sin(az), -np.cos(az), 0.])
            up = np.array([-np.cos(az)*np.sin(el), -np.sin(az)*np.sin(el), np.cos(el)])
            fov = np.deg2rad(self.renderer.model.vis.global_.fovy)
            scale = 2 * cam.distance * np.tan(fov / 2) / self.viewport.shape[1]
            shift = (delta[1]*up - delta[0]*right) * scale
            cam.lookat[:] += shift
            self.tracking.pan += shift
        elif not self.top:
            cam = self.renderer.cam
            self.tracking.orbit(cam, -delta[0] * 0.35)
            cam.elevation = np.clip(cam.elevation - delta[1] * 0.35, -89, 20)

    def zoom(self, e):
        if not self.renderer or self.in_placement or self.mode3.currentText() in ("First person", "Compare"):
            return
        steps = e.angleDelta().y() / 120 or e.pixelDelta().y() / 100
        factor = 0.9 ** steps
        if self.top:
            zoom = np.clip(self.map_zoom / factor, .2, 12.)
            self.map_pan *= zoom / self.map_zoom
            self.map_zoom = zoom
        else:
            cam = self.renderer.cam
            cam.distance = np.clip(cam.distance * factor, 0.26, 25)

    def select_aircraft(self, index):
        self.keys.clear()
        self.engine.pilot_input = (max(0, index), (0., 0., 0., 0.))

    @staticmethod
    def aircraft_state(f, index):
        lost = [p for p in f.fragments if p%20//4 == index]
        if any(p >= 20 for p in lost):
            return "Arm broken"
        if f.damage[index]:
            return "Motor jam"
        if lost:
            return "Guard broken"
        return f.reason[index] or ("Flying" if f.flying[index] else "Ground")

    def set_flight_speed(self, text):
        self.engine.manual_speed = float(text)
        self.prefs["manual_speed"] = text
        self.viewport.setFocus()

    def clear_controls(self):
        self.keys.clear()
        self.engine.pilot_input = (self.engine.index, (0., 0., 0., 0.))

    def piloting(self):
        app = W.QApplication
        return (
            self.engine.manual and not self.engine.paused and not self.review
            and not self.in_placement and self.isActiveWindow()
            and not (getattr(self, "robot", None) and self.robot.terminal.hasFocus())
            and not app.activePopupWidget() and not app.activeModalWidget()
            and not isinstance(app.focusWidget(), (
                W.QLineEdit, W.QAbstractSpinBox, W.QKeySequenceEdit
            ))
        )

    def eventFilter(self, obj, event):
        kind = event.type()
        if kind == Q.QEvent.WindowDeactivate and obj is self:
            self.clear_controls()
            if getattr(self,"robot",None) and self.robot.moving:
                self.robot.stand()
        elif kind in (Q.QEvent.KeyPress, Q.QEvent.KeyRelease, Q.QEvent.ShortcutOverride):
            if not isinstance(obj, W.QWidget) or obj.window() is not self:
                return False
            key = event.key()
            if getattr(self,"robot",None):
                if obj is self.robot.terminal:
                    return False
                if self.robot.event(event):
                    return True
            if (kind == Q.QEvent.KeyRelease and key in self.keys
                    and not event.isAutoRepeat()):
                # Key-up may arrive on a different widget or with a modifier.
                self.keys.discard(key)
                self.controls()
                return True
            if (key in (Q.Qt.Key_W, Q.Qt.Key_A, Q.Qt.Key_S, Q.Qt.Key_D,
                        Q.Qt.Key_Q, Q.Qt.Key_E, Q.Qt.Key_Up, Q.Qt.Key_Down,
                        Q.Qt.Key_Left, Q.Qt.Key_Right)
                    and not (event.modifiers() & ~Q.Qt.KeypadModifier)
                    and self.piloting()):
                # Route before combo boxes, lists and tables consume the key.
                event.accept()
                if kind == Q.QEvent.KeyPress and not event.isAutoRepeat():
                    self.keys.add(key)
                    self.controls()
                return True
        return False

    def controls(self):
        if not self.piloting():
            self.clear_controls()
            return

        def held(k):
            return int(k in self.keys)

        axes = np.array(
            [
                held(Q.Qt.Key_W) - held(Q.Qt.Key_S),
                held(Q.Qt.Key_A) - held(Q.Qt.Key_D),
                held(Q.Qt.Key_Up) - held(Q.Qt.Key_Down),
                (held(Q.Qt.Key_Q) or held(Q.Qt.Key_Left))
                - (held(Q.Qt.Key_E) or held(Q.Qt.Key_Right)),
            ],
            float,
        )
        if glfw.joystick_is_gamepad(glfw.JOYSTICK_1):
            state = glfw.get_gamepad_state(glfw.JOYSTICK_1)
            if state:
                x, y, u, v = state.axes[:4]
                stick = np.array([-v, -u, -y, -x])
                d = self.c["deadzone"]
                axes += np.sign(stick) * np.maximum(0, abs(stick) - d) / (1 - d)
        self.engine.pilot_input = (
            self.engine.index, tuple(np.clip(axes * self.c["controller_gain"], -1, 1))
        )

    def map(self, f, flags, *, interactive=False):
        light = self.prefs["light_background"]
        bg = (216, 220, 223) if light else (11, 21, 32)
        img = np.empty((540, 960, 3), np.uint8)
        cv.rectangle(img, (0, 0), (959, 539), bg, -1)

        # Keep placement at the launch mat scale used by the drag handler.
        scale = 150
        if self.renderer.c.get("room") == "Furnished apartment" and not self.in_placement:
            width, depth, _ = self.renderer.c["dimensions"]
            scale = min(900 / width, 470 / depth)

        cx, cy = 480, 270
        if interactive and not self.in_placement:
            scale *= self.map_zoom
            cx, cy = cx + self.map_pan[0], cy + self.map_pan[1]

        def project(p):
            return tuple(
                np.clip([cx + scale * p[0], cy - scale * p[1]], -3000, 3000).astype(int)
            )

        def batch(points):
            xy = points[..., :2] * [scale, -scale] + [cx, cy]
            return np.clip(xy, -3000, 3000).astype(np.int32), np.ones(xy.shape[:-1], bool)

        project.batch = batch
        for a,b,u,v in self.renderer.c.get("footprint", []):
            cv.rectangle(img, project((a,b)), project((u,v)),
                         (239,241,242) if light else (34,45,55), -1)
        cv.rectangle(img, project((-1.5, 1.5)), project((1.5, -1.5)), (26, 49, 62), -1)
        for j in range(7):
            z = (j - 3) * .5
            cv.line(img, project((-1.5, z)), project((1.5, z)), (50, 77, 92))
            cv.line(img, project((z, -1.5)), project((z, 1.5)), (50, 77, 92))
        for k, p, b in config.obstacles(self.renderer.c):
            if k != "Ceiling" and not (k == "Wall" and p[2] - b[2] > 2):
                cv.rectangle(img, project(p - b), project(p + b), (119, 102, 84), 2)
        if f.gait:
            p = f.q[35:38]
            w, x, y, z = f.q[38:42]
            yaw = np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))
            tip = p + .34*np.array([np.cos(yaw),np.sin(yaw),0])
            cv.arrowedLine(img, project(p), project(tip), view.WHITE, 3)
            a,b = project(p)
            view.label(img, (a-10, b-12), "Go2")
        for i, p in enumerate(f.pos):
            angle = np.deg2rad(f.metrics[i, 5])
            tip = project(p + [0.19 * np.cos(angle), 0.19 * np.sin(angle), 0])
            cv.arrowedLine(img, project(p), tip, view.color(f, i), 2, tipLength=0.4)
            if i == self.engine.index:
                cv.circle(img, tip, 4, view.WHITE, 1)
                view.label(
                    img,
                    (15, 26),
                    f"#{i + 1}    {np.rad2deg(angle):.1f} deg    {p[2]:.2f} m",
                )
        return view.overlay(
            img, f, project, self.hist, flags, self.engine.index
        ), project

    def camera_frame(self, f, i, kind):
        if kind in ("Front", "Detection"):
            if self.review:
                # Front views in playback are re-rendered from recorded poses.
                if self.renderer.video is None:
                    self.renderer.video = self.renderer.camera(180, 320)
                self.renderer.video.update_scene(
                    self.renderer.data,
                    f"front{i + 1}",
                    scene_option=self.renderer.options,
                )
                img = self.renderer.video.render()
            else:
                img = self.renderer.feed(f, i, self.engine)
            if img is not None:
                if kind == "Front":
                    return img
                return self.cached_image((i, kind), img, lambda: view.detect(img))
        elif f.track[i].frame is not None:
            # The inspector and vision grid often show the same exposure.
            # A new tracker image replaces the entire set of annotations.
            tr = f.track[i]
            return self.cached_image((i, kind), tr.frame, lambda: render_frame(tr, kind))

        def placeholder():
            img = np.empty((240, 320, 3), np.uint8)
            cv.rectangle(img, (0, 0), (319, 239), (12, 22, 33), -1)
            view.label(img, (20, 125), "Video was not recorded" if self.review
                       else "Waiting for image")
            return img

        return self.cached_image(("empty", bool(self.review)), None, placeholder)

    def cached_image(self, key, source, create):
        entry = self.camera_views.get(key)
        if entry is None or entry[0] is not source:
            result = create()
            result.flags.writeable = False
            self.camera_views[key] = source, result
            return result
        return entry[1]

    def show_preview(self, frame, mode, result):
        if self.mode3.currentText() != mode or self.review:
            return False
        image, shape, project, elapsed = result
        self.viewport._source = None
        self.viewport.shape = shape
        self.viewport.setPixmap(G.QPixmap.fromImage(image))
        self.displayed, self.project = frame, project
        self.frames += 1
        self.pacer.sample(elapsed)
        return True

    def present(self, f, r, flags, i):
        mode = self.mode3.currentText()
        if (not self.review and not self.top and mode not in ("First person", "Compare")
                and rendering.transferable(r.renderer)):
            self.views_worker.submit(r, f, self.hist, flags, i, self.viewport.size(), mode)
            return False
        self.views_worker.drain()
        self.displayed = f
        if self.top:
            img, self.project = self.map(f, flags, interactive=True)
        elif self.mode3.currentText() == "First person":
            img = self.camera_frame(f, i, "Front")
            self.project = None
        elif self.mode3.currentText() == "Compare" and self.other:
            other = self.other.get(
                min(
                    self.other.n - 1,
                    np.searchsorted(
                        self.other.times,
                        f.t
                        - (self.review.times[0] if self.review else 0)
                        + self.other.times[0],
                    ),
                ),
                False,
            )
            img = np.hstack(
                [
                    self.map(
                        x, flags - {"Actual trail", "Estimated trail", "Command path"}
                    )[0]
                    for x in (f, other)
                ]
            )
            self.project = None
        else:
            img, self.project = r.preview_frame(f,self.hist,flags,i)
        if (
            self.project
            and img.shape[1] == 960
            and (self.in_placement or r.c.get("room") != "Furnished apartment")
            and self.viewport.width() / max(1, self.viewport.height()) < 1.38
        ):
            offset = 142 if self.top else 98
            origin = self.project

            def crop(p):
                v = origin(p)
                return (v[0] - offset, v[1]) if v else None

            self.project = crop
            # Keep a stable view of a paused preview on narrow windows.
            if img.flags.writeable:
                img = img[:, offset:-offset]
            else:
                if getattr(self, "_crop_source", None) is not img:
                    self._crop_source = img
                    self._crop = img[:, offset:-offset]
                img = self._crop
        return self.viewport.show_rgb(img)

    def draw(self):
        e = self.engine
        now = time.monotonic()
        if self.review:
            if self.rate:
                position = self.playhead + (now - self.last) * self.rate * float(self.play_speed.currentText())
                self.last = now
                self.playhead = min(self.review.duration, max(0., position))
                self.show_frame(self.review.frame_at(self.playhead))
                if position <= 0 or position >= self.review.duration:
                    self.play(0)
            f = self.review_frame
        else:
            f = e.frame
        if f is None:
            self.note.setText(e.status)
            return
        if (self.renderer is not None and self.renderer.model is not f.model
                and self.renderer.assets is f.asset_set
                and hasattr(self.renderer.renderer, "_model")):
            # Keep displaying the previous image while either GL lane is busy.
            if self.views_worker.pending or (self.robot and self.robot.sensor_lane.pending):
                return
            self.renderer.rebind(f.model)
        if (
            self.renderer is None
            or self.renderer.model is not f.model
            or (not self.review and self.f and f.t < self.f.t)
        ):
            self.views_worker.drain()
            if self.robot:
                self.robot.sensor_lane.drain()
            if self.renderer:
                self.renderer.close()
            prior = self.renderer.cam if self.renderer else None
            self.camera_views.clear()
            self.renderer = view.Render(
                f.model, self.review.config if self.review else self.c, f.asset_set
            )
            if prior is not None:
                self.renderer.cam = prior
            if not self.review and self.c.get("room") == "Furnished apartment" and (
                prior is None or getattr(self, "previous_room", None) != self.c["room"]
            ):
                self.home()
            self.previous_room = self.renderer.c.get("room")
            if not self.review:
                self.hist.clear()
            self.history_time = -1
            self.simtime = f.t
            if not self.which.count():
                self.which.addItems(
                    [
                        f"{j + 1}    {name.split('-')[0].title()}"
                        for j, name in enumerate(f.colors)
                    ]
                )
                for j, w in enumerate(self.plots):
                    w.setText(f"{j + 1}  {f.colors[j].split('-')[0].title()}")
        self.f = f
        i = e.index
        r = self.renderer
        r.light_background = self.prefs["light_background"]
        r.apartment_view = self.prefs["apartment_view"]
        if not self.review and f.t - self.history_time >= 0.095:
            # A trail needs poses and telemetry, never an old 90 MB model.
            sample = copy.copy(f)
            sample.model = None
            self.hist.append(sample)
            self.history_time = f.t
        if e.manual or self.keys:
            self.controls()
        if now - self.wall > 0.6:
            self.fps = self.frames / (now - self.wall)
            self.rtf = (f.t - self.simtime) / (now - self.wall)
            self.frames = 0
            self.wall = now
            self.simtime = f.t
        flags = {k for k, v in self.flags.items() if v.isChecked()}
        mode = self.mode3.currentText()
        target = f.q[7*i:7*i+7] if mode == "Follow" else None
        if mode == "Follow Go2" and f.gait:
            target = f.q[35:42]
        if target is not None:
            self.tracking.update(r.cam, target, now)
        r.load(f)
        if self.robot:
            self.robot.draw(r,f,now)
        # Sensor capture and input above run on every tick. First-person
        # video is also a radio consumer, so never gate its sampling.
        pacing = self.prefs.get("pacing", "Automatic")
        if pacing == "Automatic":
            self.pacer.poll_profile(now, self.source_worker)
        due = self.pacer.due(now, self.c["render_fps"], pacing, e.load)
        if due or self.mode3.currentText() == "First person":
            start = time.monotonic()
            if self.present(f, r, flags, i):
                self.frames += 1
                self.pacer.sample(time.monotonic() - start)
        if now - self.last_ui < 0.085:
            return
        self.last_ui = now
        if self.right.isVisible():
            self.camera.show_rgb(self.camera_frame(f, i, self.camtype.currentText()))
        if hasattr(self, "gaits"):
            self.dog_menu.setEnabled(bool(f.gait))
            for key, action in self.gaits.items():
                action.setEnabled(not self.review and bool(f.gait))
                action.setChecked(key == f.gait and not self.review)
        rec = e.recording
        if e.latest != self.library.latest:
            self.library.refresh()
            self.saved_until = now + 4
        allow = self.library.sync()
        self.actions["Open recording"].setEnabled(allow)
        self.actions["Review latest"].setEnabled(allow and bool(self.library.newest))
        label = "Stop and save" if rec else "Record"
        self.record.setText(self.shortcut_label("Record flights", label))
        self.actions["Record flights"].setText(label)
        self.actions["Pause"].setText(("Pause" if self.rate else "Play") if self.review else ("Resume" if e.paused else "Pause"))
        if self.review:
            self.play_button.setText(self.shortcut_label("Pause", "Pause" if self.rate else "Play"))
        paused = not self.rate if self.review else e.paused
        icon = "play" if paused else "pause"
        if self.pause.property("transport") != icon:
            transport_icon(self.pause,icon)
        self.pause.setText(self.shortcut_label("Pause", "Resume" if paused else "Pause"))
        self.status.setText(
            "Replay"
            if self.review
            else "Paused"
            if e.paused
            else "Recording"
            if rec
            else "Flying"
            if f.flying.any()
            else "Running"
            if e.active
            else "Driving" if f.gait=="Velocity"
            else f.gait
            if f.gait and f.gait != "Stand"
            else "Ready"
        )
        self.manual_button.setChecked(e.manual)
        for w in (self.manual_button, self.mat, self.wind, self.net, self.record):
            w.setEnabled(not self.review)
        for k in (
            "Toggle link",
            "Radio profile",
            "Change mat",
            "Record flights",
            "Reset",
            "Position mode",
            "Collision demo",
            "Manual",
            "Toggle leader monitor",
            "Save snapshot",
            "Placement",
        ):
            self.actions[k].setEnabled(not self.review)
        self.actions["Restore flight state"].setEnabled(
            not self.review and not e.active and (RUNS / "snapshot.json").exists()
        )
        selected = self.routines.currentRow()
        self.actions["Edit arguments"].setEnabled(selected >= 0)
        self.actions["Move up"].setEnabled(selected > 0)
        self.actions["Move down"].setEnabled(0 <= selected < self.routines.count() - 1)
        self.actions["Run"].setEnabled(
            not self.review and not self.library.table.hasFocus() and self.routines.currentRow() >= 0
        )
        moving = bool(f.gait and f.gait != "Stand")
        self.actions["Pause"].setEnabled(bool(e.active or self.review or moving or e.paused))
        self.actions["Land"].setEnabled(e.active and not self.review)
        self.actions["Lift or land"].setEnabled(e.manual and not self.in_placement)
        self.actions["Export ROS 2 bag"].setEnabled(bool(self.review))
        self.actions["Validate with held-out CSV"].setEnabled(bool(self.review))
        self.runbtn.setEnabled(not self.review and self.routines.currentRow() >= 0)
        self.stopbtn.setEnabled(not self.review and e.active)
        self.pause.setEnabled(bool(self.review or e.active or moving or e.paused))
        self.lift.setEnabled(bool(e.manual and not self.review and not self.in_placement))
        self.lift.setText(
            self.shortcut_label("Lift or land", "Land drone" if f.flying[i] else "Take off")
        )
        self.linkbtn.setText(
            self.shortcut_label("Toggle link", "Disconnect" if f.links[i] else "Reconnect")
        )
        self.linkbtn.setEnabled(not self.review)
        self.cutbtn.setEnabled(not self.review and bool(f.flying[i]))
        clock = f"{int(f.t // 60):02d}:{f.t % 60:04.1f}"
        timing = f"{self.fps:.0f} FPS   {self.rtf:.2f}×"
        detail = f"{clock}   {timing} real time   {f.stage.capitalize()}"
        text = f"{clock}   {timing}   {f.stage.capitalize()}"
        if self.stats.width() < 320:
            text = f"{clock}   {timing}"
        if self.stats.width() < 228:
            text = f"{clock}   {self.fps:.0f} FPS"
        self.stats.setText(text)
        self.stats.setToolTip(detail)
        dog = ""
        if f.gait:
            dog = f"Go2 {'replay' if self.review else f.gait}    x {f.q[35]:.2f} m    y {f.q[36]:.2f} m    /    "
        self.note.setText(
            dog + (
                "Left drag to move    Right drag to rotate"
                if self.mode3.currentText() == "Placement"
                else "WASD move    Left/Right or Q/E turn    Up/Down altitude"
                + "    " + self.shortcut_label("Next drone", "Switch aircraft")
                if e.manual
                else self.robot.pad.text() + "    End stop"
                if self.robot and self.robot.mode.currentIndex() and not self.review
                else f.phase
                if e.active or self.review
                else e.status
            )
            + "    /    "
            + str(self.src["branch"])
            + "  "
            + self.src["commit"][:9]
            + ("    /    Source changed" if getattr(self, "changed", False) else "")
            + ("    /    " + e.record_error if e.record_error
               else "    /    Recording " + clip_clock(f.t - rec.start) if rec
               else "    /    Saved to Recordings" if now < self.saved_until and not self.review else "")
        )
        m = f.metrics[i]
        err = f"{100 * m[6]:.1f} cm" if f.mapped[i] else "Unknown"
        data = [
            ("Charge", f"{f.battery[i]:.0%}   {m[7]:.2f} V"),
            ("Temperature", f"{m[13]:.1f} C"),
            ("Altitude", f"{m[2] * 100:.1f} cm"),
            ("Speed", f"{np.linalg.norm(f.v[i]) * 100:.1f} cm/s"),
            ("Vision", f.track[i].state),
            ("Error", err),
            ("Radio", f"{f.rssi[i]:.0f} dBm   {m[14]:.0f} ms"),
            ("Closest", f"{m[17] * 100:.1f} cm"),
            ("State", self.aircraft_state(f,i)),
        ]
        data[0] = ("Charge", f"{f.battery[i]:.1%}")
        data[6] = ("Signal", f"{f.rssi[i]:.0f} dBm" if f.links[i] else "Offline")
        data.insert(1, ("Voltage", f"{m[7]:.2f} V"))
        for n, pair in enumerate(data):
            self.inspect.update_row(n, pair)
        tab = self.tabs.currentIndex()
        if tab == 0:
            for j in range(5):
                metrics = f.metrics[j]
                state = self.aircraft_state(f,j)
                self.fleet.update_row(
                    j,
                    [
                        f"{j + 1}  {f.colors[j].split('-')[0].title()}",
                        state,
                        f"{f.battery[j]:.1%}",
                        f"{metrics[2]:.2f}",
                        f"{np.linalg.norm(f.v[j]):.2f}",
                        f.track[j].state if f.flying[j] else "—",
                        f"{100 * metrics[6]:.1f}" if f.mapped[j] else "—",
                        f"{100 * metrics[17]:.1f}",
                        f"{f.rssi[j]:.0f}" if f.links[j] else "Offline",
                    ],
                )
        elif tab == 1:
            k = self.field.currentIndex()
            self.graph.set_samples(
                self.hist,
                k,
                [j for j, w in enumerate(self.plots) if w.isChecked()],
                self.other,
                self.review.times[0] if self.review else 0,
            )
        elif tab == 2:
            for j, (panel, sel) in enumerate(self.views):
                tile = (
                    self.camera_frame(f, j, sel.currentText())
                    if j < 5
                    else self.map(f, flags)[0]
                )
                if j < 5:
                    sel.setToolTip(
                        f"{f.colors[j]}   {f.track[j].state}   {f.track[j].matches} dots"
                    )
                panel.show_rgb(tile)
        elif 3 <= tab <= 6:
            # Avoid formatting other tabs' histories on each refresh.
            if tab == 3:
                text = "\n".join(
                    f"#{j + 1}   {f.rssi[j]:.1f} dBm    {f.metrics[j, 14]:.0f} ms   drops {f.lost[j]}   {'online' if f.links[j] else 'offline'}"
                    for j in range(5)
                ) + "\n" + "\n".join(
                    "   ".join(map(str, x))
                    for x in reversed(f.events)
                    if int(x[1]) == i + 1
                )
            elif tab == 4:
                text = "\n".join("    ".join(map(str, x)) for x in reversed(f.events))
            elif tab == 5:
                text = "\n".join(list(e.messages)[-70:])
            else:
                text = (
                    f"Rendering   {self.fps:.1f} FPS     Viewport interval   {self.pacer.divisor} tick(s)     Real-time factor  {self.rtf:.2f}     Physics  {1 / f.model.opt.timestep:.0f} Hz\n"
                    f"Control  100 Hz    Frame budget used by simulation  {e.load:.0%}\n"
                    f"Downward image synthesis (ms)   {f.metrics[:, 15].round(2)}\n"
                    f"Camera drops    {f.drops}\nBatch   {self.child.state() if self.child else 'idle'}"
                )
            w = self.logs[tab - 3]
            if w.toPlainText() != text and not w.textCursor().hasSelection():
                bar = w.verticalScrollBar()
                at_end = bar.value() >= bar.maximum() - 1
                value = bar.value()
                w.setPlainText(text)
                bar.setValue(bar.maximum() if tab == 5 and at_end else value)

    def live(self):
        self.review = self.review_frame = None
        self.rate = 0
        self.other = None
        self.markers.clear()
        self.playbar.hide()
        self.live_bar.show()
        self.viewport.setFocus()
        if self.mode3.currentText() == "Compare":
            self.home()

    def open(self, path=None):
        if self.engine.active or self.engine.recording or self.engine.saving:
            return error("Finish recording and end the flight before opening replay.")
        self.play(0)
        path = path or W.QFileDialog.getExistingDirectory(self, "Open recording folder", str(RUNS))
        if not path:
            return
        try:
            replay = Playback(path)
            replay.get(0)
        except Exception as exc:
            return error(f"Cannot open recording in {path}\n{exc}")
        self.clear_controls()
        if self.robot:
            self.robot.mode.setCurrentIndex(0)
        if self.engine.frame and self.engine.frame.gait not in (None, "Stand"):
            self.engine.post("go2", "Stand")
        self.review = replay
        self.reverse.setChecked(False)
        self.live_bar.hide()
        self.playbar.show()
        if self.tabs.currentIndex() == 7:
            self.library.refresh()
        else:
            self.tabs.setCurrentIndex(7)
        with Q.QSignalBlocker(self.timeline):
            self.timeline.setRange(0, replay.n - 1)
        self.step = -1
        self.seek(0)
        self.markers.clear()
        self.markers.addItem("Jump to event…")
        for t, i, k, evt, cmd, detail in replay.events:
            if evt in ("received", "ack", "auto-land", "timeout", "M12 acquired", "aircraft contact", "fracture"):
                self.markers.addItem(
                    f"{clip_clock(float(t) - replay.times[0])}   #{i} {evt} {cmd}",
                    min(replay.n - 1, int(np.searchsorted(replay.times, float(t)))),
                )
        self.markers.setEnabled(self.markers.count() > 1)
        self.last_ui = 0
        self.viewport.setFocus()

    def go_to_event(self, index):
        if index:
            self.seek(self.markers.itemData(index))
            self.markers.setCurrentIndex(0)

    def show_frame(self, j):
        if j != self.step:
            self.step = j
            self.review_frame = self.review.get(j)
            self.hist = deque(self.review.history(j), maxlen=150)
            with Q.QSignalBlocker(self.timeline):
                self.timeline.setValue(j)
        self.elapsed.setText(f"  {clip_clock(self.playhead)} / {clip_clock(self.review.duration)}  ")

    def seek(self, j):
        if self.review:
            self.play(0)
            self.playhead = float(self.review.times[j] - self.review.times[0])
            self.show_frame(j)

    def change_direction(self, reverse):
        if self.rate:
            self.play(-1 if reverse else 1)

    def play(self, rate):
        if self.review:
            if rate > 0 and self.step == self.review.n - 1:
                self.seek(0)
            elif rate < 0 and self.step == 0:
                self.seek(self.review.n - 1)
            self.last = time.monotonic()
            self.rate = rate

    def jump(self, n):
        if self.review:
            self.seek(max(0, min(self.review.n - 1, self.step + n)))

    def export(self):
        if self.review:
            self.play(0)
            path, _ = W.QFileDialog.getSaveFileName(
                self, "Export replay", str(self.review.path / "review.mp4"), "MP4 video (*.mp4)"
            )
            if not path:
                return
            if not path.lower().endswith(".mp4"):
                path += ".mp4"
            self.views_worker.drain()
            try:
                self.review.export(
                    self.renderer, {k for k, v in self.flags.items() if v.isChecked()}, path
                )
            except Exception as exc:
                return error(exc)
            W.QMessageBox.information(self, "MP4 saved", path)

    def compare(self):
        path = W.QFileDialog.getExistingDirectory(self, "Reference flight", str(RUNS))
        if path:
            self.other = Playback(path)
            self.mode3.setCurrentText("Compare")
            self.tabs.setCurrentIndex(1)

    def fit(self):
        path = pick("Training flight", repository(), "*.csv")
        if path:
            c = copy.deepcopy(self.c)
            fit = study.calibrate(path, c["hardware"][self.f.colors[self.engine.index]])
            c["profile"] = "Measured"
            self.apply(c)
            W.QMessageBox.information(
                self, "Measured diagnostics", json.dumps(fit, indent=2)
            )

    def validate_csv(self):
        if not self.review:
            return error("Open a recorded flight first")
        path = pick("Held-out flight", repository(), "*.csv")
        if path:
            import tello_research, hashlib

            if any(
                h.get("fit", {}).get("sha256")
                == hashlib.sha256(Path(path).read_bytes()).hexdigest()
                for h in self.review.config["hardware"].values()
            ):
                return error("Use a separate flight")
            result = tello_research.compare(
                self.review.path, path, self.engine.index + 1
            )
            W.QMessageBox.information(
                self, "Held-out errors", json.dumps(result, indent=1)
            )

    def trace(self):
        p = pick("Recorded channel", RUNS, "channel.csv")
        if p:
            self.apply(dict(self.c, trace=p))

    def bag(self):
        if self.review:
            W.QMessageBox.information(
                self, "ROS 2 bag", str(interfaces.bag(self.review))
            )
        else:
            error("Open a recording first")

    def endpoints(self):
        if not self.sdk:
            if sys.platform == "linux":
                interfaces.unix_service(self.engine, "sdk")
            else:
                interfaces.endpoint(self.engine)
            self.sdk = True
            W.QMessageBox.information(
                self,
                "Offline SDK",
                "UDP 127.0.0.1 ports 18889 through 18893"
                + (
                    "\nRun runtime/bin/python3.10 src/lab_bridge.py --sdk outside the sandbox."
                    if sys.platform == "linux"
                    else ""
                ),
            )

    def dashboard(self):
        if sys.platform == "linux":
            if not self.web:
                interfaces.unix_service(self.engine, "dashboard")
                self.web = True
            W.QMessageBox.information(
                self,
                "Host relay",
                "Run runtime/bin/python3.10 src/lab_bridge.py on the host.\nAdd --sdk to also expose the enabled simulator SDK.\nhttp://127.0.0.1:18760",
            )
            return
        if not self.web:
            self.web = interfaces.dashboard(self.engine)
        W.QMessageBox.information(self, "Read only", "http://127.0.0.1:18760")

    def batch(self):
        d = dialog("Monte Carlo")
        form = W.QFormLayout()
        d.box.addLayout(form)
        routine = combo(["column", "arrow", "echelon", "diamond", "square", "wave"])
        form.addRow("Routine", routine)
        fields = {}
        for k, v in dict(
            trials=10,
            seed=42,
            offset_cm=5,
            angle_deg=10,
            min_health=0.75,
            variation=0.03,
        ).items():
            fields[k] = W.QLineEdit(str(v))
            form.addRow(k.replace("_", " "), fields[k])
        d.box.addWidget(
            W.QLabel(
                "Randomizes placement, yaw, light, battery, motors and camera quality."
            )
        )
        d.box.addWidget(button("Run batch", d.accept))
        if d.exec():
            words = [routine.currentText(), "--randomize"]
            for k, w in fields.items():
                words.extend(["--" + k.replace("_", "-"), w.text()])
            self.regression = words
            self.run_batch()

    def run_batch(self):
        if self.child and self.child.state() != Q.QProcess.NotRunning:
            return error("Batch already running")
        self.child = Q.QProcess(self)
        path = RUNS / "trial-input.json"
        config.save(path, dict(self.c, time_limit=180))
        self.child.setProcessChannelMode(Q.QProcess.MergedChannels)
        self.child.readyReadStandardOutput.connect(
            lambda: self.engine.messages.append(
                bytes(self.child.readAllStandardOutput()).decode(errors="replace")[
                    -1500:
                ]
            )
        )
        self.batch_before = set(RUNS.glob("batch-*"))
        self.child.finished.connect(self.batch_done)
        self.child.start(
            sys.executable,
            [
                "-EsBu",
                str(ROOT / "src" / "start.py"),
                "--headless",
                "--profile",
                str(path),
                "--network",
                self.net.currentText(),
                "--control",
                self.mode.currentText(),
                *self.regression,
            ],
        )
        self.tabs.setCurrentIndex(5)

    def batch_done(self, code, *_):
        self.engine.messages.append(f"Batch exited {code}")
        new = sorted(set(RUNS.glob("batch-*")) - self.batch_before)
        if code or not new:
            return
        path = new[-1] / "report.json"
        if not path.is_file():
            return
        result = json.loads(path.read_text())
        previous = getattr(self, "previous_report", None)
        self.previous_report = result
        self.engine.messages.append(str(path))
        self.engine.messages.append(
            "\n".join(
                f"{k}    {v['mean']:.4f}   {v['ci95']}"
                for k, v in result.items()
                if isinstance(v, dict)
            )
        )
        if previous:
            diff = {
                k: dict(previous=previous[k]["mean"], current=result[k]["mean"])
                for k in previous
                if k != "n" and k in result
            }
            config.save(new[-1] / "regression.json", diff)
            self.engine.messages.append(
                "Comparison saved to " + str(new[-1] / "regression.json")
            )

    def reports(self):
        a = pick("Previous report", RUNS, "report.json")
        b = pick("Current report", RUNS, "report.json") if a else None
        if b:
            x, y = [json.loads(Path(p).read_text()) for p in (a, b)]
            diff = {k: [x[k]["mean"], y[k]["mean"]] for k in x if k != "n" and k in y}
            config.save(RUNS / "regression.json", diff)
            W.QMessageBox.information(
                self,
                "Before and after",
                "\n".join(
                    f"{k}    {v:.4f}   to   {w:.4f}" for k, (v, w) in diff.items()
                ),
            )

    def regress(self):
        if not self.regression:
            self.batch()
        self.auto = bool(self.regression) and not self.auto
        W.QMessageBox.information(
            self, "Regression watch", "Enabled" if self.auto else "Disabled"
        )

    def watch(self):
        if self.source_job is None:
            self.source_job = self.source_worker.submit(study.changes_since, self.src)
        if not self.source_job.done():
            self.watcher.setInterval(100)
            return
        job, self.source_job = self.source_job, None
        self.watcher.setInterval(4500)
        try:
            self.src, messages = job.result()
        except (OSError, ValueError, RuntimeError) as exc:
            self.engine.messages.append(f"Repository scan failed: {exc}")
            return
        if messages:
            self.changed = True
            self.engine.messages.extend(messages)
            if self.auto:
                self.run_batch()

    def help(self):
        d = dialog("Tello Lab guide")
        w = W.QTextBrowser()
        w.setMarkdown((ROOT / "README.md").read_text())
        d.box.addWidget(w)
        d.exec()

    def tutorial(self):
        steps = [
            (
                "Select a routine and press Run. Use Land before reviewing a recording.",
                0,
            ),
            (
                "Choose an aircraft on the right and compare its camera with the fleet.",
                2,
            ),
            ("Choose error_m or voltage. Check the aircraft to overlay.", 1),
            ("Select an aircraft to inspect received commands and replies.", 3),
            ("Press Record to start a clip and Stop and save to finish. Double-click a saved recording after landing.", 7),
        ]
        msg, tab = steps[self.tip]
        self.tip = (self.tip + 1) % len(steps)
        self.tabs.setCurrentIndex(tab)
        W.QMessageBox.information(self, "Walkthrough   /   Help to advance", msg)

    def closeEvent(self, event):
        W.QApplication.instance().removeEventFilter(self)
        self.clear_controls()
        self.timer.stop()
        self.views_worker.close()
        if self.robot:
            self.robot.close()
        self.watcher.stop()
        self.source_worker.shutdown(wait=False, cancel_futures=True)
        self.engine.post("quit")
        self.engine.join(3)
        if self.child and self.child.state() != Q.QProcess.NotRunning:
            self.child.terminate()
            self.child.waitForFinished(2000)
        if self.web and self.web is not True:
            self.web.shutdown()
            self.web.server_close()
        if self.renderer:
            self.renderer.close()
        self.prefs["sizes"] = self.up.sizes()
        self.prefs["camera"] = self.camtype.currentText()
        self.prefs["feeds"] = [sel.currentText() for _, sel in self.views[:5]]
        self.prefs["metric"] = self.field.currentText()
        self.prefs["control"] = self.mode.currentText()
        self.remember_height()
        self.prefs["flags"] = [k for k, a in self.flags.items() if a.isChecked()]
        config.save(self.ui_path, self.prefs)
        sys.stdout = self.out
        event.accept()


def desktop(flight, args, names, run):
    app = W.QApplication.instance() or W.QApplication([])
    app.setStyle("Fusion")
    theme(False)
    glfw.init()
    win = Lab(flight, args, names, run)

    def exception(kind, value, tb):
        traceback.print_exception(kind, value, tb)
        win.engine.messages.append("".join(traceback.format_exception(kind, value, tb)))
        win.note.setText(str(value))

    sys.excepthook = exception
    win.show()
    if args.formation or args.hover_check:
        win.start(preset(args.formation or "hover-check"))
    elif args.manual:
        win.manual()
    app.exec()
    glfw.terminate()
