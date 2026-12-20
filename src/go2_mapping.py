"""Launch fixed SDK2 guest examples over SSH and display their map artifact."""

from collections import deque
import fcntl
import math
import tempfile
from pathlib import Path
import numpy as np
import cv2
from PySide6 import QtCore as Q

from go2_cloud import Cloud
from go2_bridge import disconnected_status
from lab_dialogs import button
from lab_style import W, G, toolbar
from tello_paths import RUNS


OUTPUTS = ("world.npz", "diagnostics.npz", "map.png")


def archive_map(folder):
    """Use the guest mapper's advisory lock, including for shell-launched runs."""
    with (folder.parent / ".go2-mapping.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        files = [folder / name for name in OUTPUTS if (folder / name).is_file()]
        if not files:
            return None
        archive = Path(tempfile.mkdtemp(prefix="cleared-", dir=folder))
        moved = []
        try:
            for path in files:
                path.rename(archive / path.name)
                moved.append(path)
        except OSError:
            for path in reversed(moved):
                (archive / path.name).rename(path)
            archive.rmdir()
            raise
        return archive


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
        self.preview = W.QLabel("No map yet")
        self.preview.setAlignment(Q.Qt.AlignCenter)
        self.preview.setMinimumSize(90, 60)
        self.preview.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Ignored)
        self.preview.setAccessibleName("LiDAR occupancy map, north is positive Y")
        self.status = W.QLabel("Offline")
        self.connection_notice = True
        self.status.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Preferred)
        self.apartment = button("Load apartment", self.load_room)
        self.apartment.setToolTip("Apply the furnished six-room preset and reset the scene")
        self.mapper = button("Map", lambda: self.start(False))
        self.mapper.setToolTip("Record LiDAR while you drive or run a demo")
        self.explore = button("Explore", lambda: self.start(True))
        self.explore.setToolTip("Let the guest choose viewpoints and drive the Go2 for up to 150 s")
        self.record = W.QCheckBox("Record scans")
        self.record.setToolTip("Save paired clouds and odometry in a new folder under ~/world-map for offline replay")
        self.history = deque(maxlen=18000)
        self.view = W.QComboBox()
        self.view.addItems(["Occupancy", "Raw scan", "Registered scan", "ICP features", "Pose comparison"])
        self.view.addItem("3D point cloud")
        self.view.setCurrentIndex(5)
        self.cloud = Cloud()
        self.display = W.QStackedWidget()
        self.display.addWidget(self.preview)
        self.display.addWidget(self.cloud)
        self.height = W.QDoubleSpinBox()
        self.height.setRange(.1, 3.)
        self.height.setDecimals(1)
        self.height.setSingleStep(.1)
        self.height.setValue(self.cloud.limit)
        self.height.setPrefix("Max Z  ")
        self.height.setSuffix(" m")
        self.height.setAccessibleName("Maximum displayed point height in metres")
        self.height.valueChanged.connect(self.set_height)
        self.fit = button("Fit", self.cloud.reset)
        self.view.setAccessibleName("Mapping display")
        self.view.currentIndexChanged.connect(self.redraw)
        self.legend = W.QLabel()
        self.legend.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Preferred)
        self.cancel = button("Stop", self.stop)
        self.cancel.setEnabled(False)
        self.clear = button("Clear map", self.clear_map)
        self.clear.setToolTip("Archive the current map in ~/world-map/cleared-… and keep recorded scans")
        self.clear.setEnabled(False)
        self.tab = column(
            toolbar(self.apartment, None, self.mapper, self.explore, self.cancel, self.clear,
                    None, self.record, None, self.view, self.height, self.fit),
            self.display,
            self.status,
            self.legend,
        )
        self.tab.layout().setStretch(1, 1)
        self.lab.tabs.addTab(self.tab, "Mapping")
        self.source = None
        self.size = None

    def reset_preview(self):
        self.source = self.size = self.modified = None
        self.history.clear()
        self.cloud.clear()
        self.display.setCurrentWidget(self.preview)
        self.preview.setText("No map yet")
        self.preview.setToolTip("")
        self.legend.clear()
        self.status.clear()
        self.status.setToolTip("")

    def clear_map(self):
        if self.process.state() != Q.QProcess.NotRunning:
            return
        try:
            archive = archive_map(self.path.parent)
        except BlockingIOError:
            W.QMessageBox.information(self.lab, "Mapping active",
                                      "Stop the mapping program in the Go2 terminal first.")
            return
        except OSError as exc:
            W.QMessageBox.warning(self.lab, "Could not clear map", str(exc))
            return
        self.reset_preview()
        self.clear.setEnabled(False)
        self.view.setEnabled(False)
        self.last_read = 0.
        if archive:
            self.lab.engine.messages.append(f"Mapping / Previous map archived in {archive}")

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
        self.connection_notice = False
        self.exploring = explore
        self.stopping = False
        self.reset_preview()
        self.clear.setEnabled(False)
        self.modified = self.mtime()
        world = self.path.with_name("world.npz")
        if world.is_file():
            # The first cloud of a new survey can precede its full archive.
            self.cloud.skip_stamp = self.cloud.stamp = world.stat().st_mtime_ns
        self.preview.setText("Waiting for the first scan…")
        self.status.setText("Connecting to the Ubuntu guest…")
        script = "explore" if explore else "map_rooms"
        record = " --record" if self.record.isChecked() else ""
        self.process.start("ssh", [
            "-T", "-o", "ConnectTimeout=4", "-F", str(RUNS / "robot/config"),
            "go2", f"exec python -u /lab/examples/{script}.py --managed{record}",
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
        self.redraw()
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

    def set_height(self, value):
        self.cloud.limit = value
        self.cloud.update()

    def redraw(self):
        self.fit.setVisible(self.view.currentIndex() == 5)
        self.height.setVisible(self.view.currentIndex() == 5)
        self.modified = None
        self.last_read = 0.

    def diagnostics(self, image, running):
        mode = self.view.currentIndex()
        self.legend.setText("Light floor   ·   Dark obstacles   ·   Gray unknown   ·   Blue SLAM   ·   Violet leg odometry   ·   Green closure   ·   Orange route")
        if mode == 5:
            self.legend.setText("No 3D returns available   ·   Showing occupancy")
            return image
        if not mode:
            return image
        with np.load(self.path.with_name("diagnostics.npz"), allow_pickle=False) as d:
            pos = d["pos"]
            if mode == 4:
                self.legend.setText("Pose comparison requires a live mapping session")
                if not running or not self.history:
                    return image
                # The guest never sees this host-only time series.
                first, stamp = float(d["first"]), float(d["stamp"])
                samples = [row for row in self.history if first-.025 <= row[0] <= stamp+.025]
                if not samples or abs(samples[0][0]-first) > .08 or abs(samples[-1][0]-stamp) > .08:
                    self.legend.setText("Waiting for synchronized poses")
                    return image
                _, start, heading = samples[0]
                c, s = math.cos(heading), math.sin(heading)
                xy = (np.array([row[1] for row in samples])-start) @ [[c,-s],[s,c]]
                delta = np.linalg.norm(xy[-1]-pos[:2])
                angle = math.remainder(float(d["yaw"])-samples[-1][2]+heading, 2*math.pi)
                pixels = (xy-d["origin"])*[1,-1]*float(d["scale"])+3
                painter = G.QPainter(image)
                try:
                    painter.setPen(G.QPen(G.QColor("#a62612"), 3, Q.Qt.DashLine))
                    painter.drawPolyline(G.QPolygonF([Q.QPointF(*p) for p in pixels[::3]]))
                    painter.drawEllipse(Q.QPointF(*pixels[-1]), 8, 8)
                finally:
                    painter.end()
                self.legend.setText(f"Dashed reference   ·   Blue SLAM   ·   Start-aligned error   {100*delta:.1f} cm    {math.degrees(angle):+.1f}°")
                return image
            key = ("raw", "registered", "features")[mode-1]
            points = d[key]
            if mode > 1:
                points = points.copy()
                points[:,:2] -= pos[:2]
            canvas = np.full((640, 880, 3), (28,32,36), np.uint8)
            for r in (100,200,300):
                cv2.circle(canvas, (440,320), r, (64,71,76))
            x,y = np.rint(points[:,:2]*[50,-50]+[440,320]).astype(int).T
            ok = (x>=0)&(x<880)&(y>=0)&(y<640)
            canvas[y[ok],x[ok]] = (224,231,234)
            cv2.drawMarker(canvas, (440,320), (244,156,66), cv2.MARKER_CROSS, 12, 2)
            axes = "Sensor origin, forward right" if mode == 1 else "Estimated base, map +X right"
            self.legend.setText(f"{axes}   ·   2 m rings   ·   {len(points):,} points")
            return G.QPixmap.fromImage(G.QImage(canvas.data,880,640,2640,G.QImage.Format_RGB888))

    def update(self, now, live):
        running = self.process.state() != Q.QProcess.NotRunning
        if running and live:
            f = self.lab.f
            if not self.history or f.t > self.history[-1][0]+.016:
                w,x,y,z = f.q[38:42]
                yaw = math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))
                self.history.append((f.t, f.q[35:37].copy(), yaw))
        connected = self.panel.guest.connected
        ready = live and connected and not self.lab.engine.paused
        if running and not ready:
            self.stop()
        self.cancel.setEnabled(running and not self.stopping)
        self.record.setEnabled(not running)
        self.apartment.setEnabled(not running and live)
        self.mapper.setEnabled(ready and not running)
        self.explore.setEnabled(ready and not running and not self.lab.engine.active and not self.panel.guest.inhibit)
        if self.lab.tabs.currentWidget() is not self.tab or now - self.last_read < .2:
            return
        self.last_read = now
        modified = self.mtime()
        self.clear.setEnabled(not running and (modified is not None or any(
            self.path.with_name(name).is_file() for name in OUTPUTS[:-1])))
        self.view.setEnabled(modified is not None)
        if not running and modified is None and (self.source is not None or self.cloud.stamp is not None):
            self.reset_preview()
        if not running:
            if not connected:
                self.connection_notice = True
                self.status.setText(disconnected_status(self.panel))
                self.status.setToolTip(self.status.text())
            elif self.connection_notice or not self.status.text():
                self.connection_notice = False
                self.status.setText("Map while driving manually, or select Explore for autonomous motion.")
                self.status.setToolTip("")
        if modified and self.view.currentIndex() == 5:
            world = self.path.with_name("world.npz")
            try:
                stamp = world.stat().st_mtime_ns if world.exists() else None
                if self.modified != modified or stamp != self.cloud.stamp:
                    n = self.cloud.read(self.path.parent, running)
                    if n:
                        self.display.setCurrentWidget(self.cloud)
                        self.modified = modified
                        self.legend.setText(f"{n:,} LiDAR points   ·   Height in metres   ·   Drag to orbit   ·   Right drag to pan   ·   Scroll to zoom" +
                                            ("   ·   White live scan" if len(self.cloud.scan) else ""))
            except (ValueError, OSError, KeyError):
                pass  # Older surveys can still display the occupancy image.
            if self.display.currentWidget() is self.cloud:
                return
        self.display.setCurrentWidget(self.preview)
        if modified and modified != self.modified:
            image = G.QPixmap()
            try:
                image.loadFromData(self.path.read_bytes())
            except OSError:
                return
            if not image.isNull():
                try:
                    self.source = self.diagnostics(image, running)
                except (OSError, ValueError, KeyError):
                    self.legend.setText("Diagnostics unavailable for this map")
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
