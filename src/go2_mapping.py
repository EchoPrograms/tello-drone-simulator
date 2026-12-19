"""Launch fixed SDK2 guest examples over SSH and display their map artifact."""

from PySide6 import QtCore as Q

from lab_dialogs import button
from lab_style import W, G, toolbar
from tello_paths import RUNS


class Mapping:
    def __init__(self, panel, column):
        self.panel = panel
        self.lab = panel.lab
        self.process = Q.QProcess(self.lab)
        self.process.setProcessChannelMode(Q.QProcess.MergedChannels)
        self.process.readyReadStandardOutput.connect(self.output)
        self.process.finished.connect(self.finished)
        self.process.errorOccurred.connect(self.error)
        self.exploring = False
        self.stopping = False
        self.last_read = 0.
        self.modified = None
        self.path = RUNS / "robot/home/world-map/map.png"
        self.preview = W.QLabel("Start the Ubuntu host in Go2, then choose Map or Explore.")
        self.preview.setAlignment(Q.Qt.AlignCenter)
        self.preview.setMinimumSize(90, 60)
        self.preview.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Ignored)
        self.preview.setAccessibleName("LiDAR occupancy map, north is positive Y")
        self.status = W.QLabel("Offline")
        self.status.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Preferred)
        self.apartment = button("Load apartment", self.load_room)
        self.apartment.setToolTip("Apply the furnished three-room preset and reset the scene")
        self.mapper = button("Map", lambda: self.start(False))
        self.mapper.setToolTip("Record LiDAR while you drive or run a demo")
        self.explore = button("Explore", lambda: self.start(True))
        self.explore.setToolTip("Let the guest choose viewpoints and drive the Go2 for up to 150 s")
        self.cancel = button("Stop", self.stop)
        self.cancel.setEnabled(False)
        self.tab = column(
            toolbar(self.apartment, None, self.mapper, self.explore, self.cancel,
                    None, "LiDAR + Sport pose (sim truth)"),
            self.preview,
            self.status,
            W.QLabel("Light floor   ·   Dark obstacles   ·   Gray unknown   ·   Blue track   ·   Orange route   ·   Red Go2"),
        )
        self.tab.layout().setStretch(1, 1)
        self.lab.tabs.addTab(self.tab, "Mapping")
        self.source = None
        self.size = None

    def load_room(self):
        import lab_config
        answer = W.QMessageBox.question(
            self.lab, "Load furnished apartment?",
            "Replace the room layout, select wood flooring and reset the simulation?",
        )
        if answer == W.QMessageBox.Yes:
            self.stop()
            self.lab.apply(dict(self.lab.c, floor="Wood", **lab_config.room("Furnished apartment")))
            self.lab.home()

    def start(self, explore):
        if self.process.state() != Q.QProcess.NotRunning or not self.panel.guest.connected:
            return
        if explore:
            self.panel.halt()
        self.panel.laser.setChecked(True)
        self.exploring = explore
        self.stopping = False
        self.modified = self.mtime()
        self.source = None
        self.preview.setText("Waiting for the first scan…")
        self.status.setText("Connecting to the Ubuntu guest…")
        script = "explore" if explore else "map_rooms"
        self.process.start("ssh", [
            "-T", "-o", "ConnectTimeout=4", "-F", str(RUNS / "robot/config"),
            "go2", f"exec python -u /lab/examples/{script}.py --managed",
        ])

    def output(self):
        lines = bytes(self.process.readAllStandardOutput()).decode(errors="replace").splitlines()
        for line in lines:
            if line.strip():
                self.status.setText(line)
                self.status.setToolTip(line)
                if " scans  |" not in line:
                    self.lab.engine.messages.append("Mapping / " + line)

    def error(self, code):
        if code == Q.QProcess.FailedToStart:
            self.exploring = False
            self.status.setText(self.process.errorString())

    def finished(self, code, _):
        self.output()
        self.last_read = 0.
        if self.exploring and not self.stopping:
            self.panel.stand()
        self.exploring = self.stopping = False
        if code:
            self.status.setText(f"Mapping exited ({code})   {self.status.text()}")

    def stop(self):
        if self.process.state() != Q.QProcess.NotRunning and not self.stopping:
            self.stopping = True
            self.process.closeWriteChannel()
            if self.exploring:
                self.panel.stand()

    def mtime(self):
        try:
            return self.path.stat().st_mtime_ns
        except OSError:
            return None

    def update(self, now, live):
        running = self.process.state() != Q.QProcess.NotRunning
        connected = self.panel.guest.connected
        ready = live and connected and not self.lab.engine.paused
        if running and not ready:
            self.stop()
        self.cancel.setEnabled(running and not self.stopping)
        self.apartment.setEnabled(not running and live)
        self.mapper.setEnabled(ready and not running)
        self.explore.setEnabled(ready and not running and not self.lab.engine.active)
        if self.lab.tabs.currentWidget() is not self.tab or now - self.last_read < .2:
            return
        self.last_read = now
        if not running:
            if not connected:
                self.status.setText("Start host in Go2 to enable mapping")
            elif self.status.text() in ("Offline", "Start host in Go2 to enable mapping"):
                self.status.setText("Map while driving manually, or select Explore for autonomous motion.")
        modified = self.mtime()
        if modified and modified != self.modified:
            image = G.QPixmap()
            try:
                image.loadFromData(self.path.read_bytes())
            except OSError:
                return
            if not image.isNull():
                self.source = image
                self.modified = modified
                self.size = None
                if not running and not self.exploring:
                    self.preview.setToolTip("Latest saved guest map")
        if self.source is not None and self.size != self.preview.size():
            self.size = self.preview.size()
            self.preview.setPixmap(self.source.scaled(self.size, Q.Qt.KeepAspectRatio,
                                                      Q.Qt.SmoothTransformation))

    def close(self):
        self.stop()
        if self.process.state() != Q.QProcess.NotRunning and not self.process.waitForFinished(1500):
            self.process.kill()
            self.process.waitForFinished(500)
