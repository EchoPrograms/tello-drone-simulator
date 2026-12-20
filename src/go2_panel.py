"""Lab Go2 workstation. Qt owns OpenGL, input and the SSH process."""

import os
from copy import copy
import struct
from concurrent.futures import ThreadPoolExecutor

import cv2
import glfw
import mujoco as mj
import numpy as np
from PySide6 import QtCore as Q
from PySide6 import QtWidgets as W

from go2_bridge import Guest, disconnected_status
from go2_motion import PROGRAMS
from go2_sensors import plan, sweep, pose_at
from go2_terminal import Terminal
from lab_dialogs import button, combo, row
from lab_style import toolbar
import lab_render_jobs as rendering

KEYS = "WASDQE"
ARROWS = {Q.Qt.Key_Up: ord("W"), Q.Qt.Key_Down: ord("S"),
          Q.Qt.Key_Left: ord("Q"), Q.Qt.Key_Right: ord("E")}

# LiDAR runs alongside camera readback. The owning job always waits for
# this helper before releasing the detached sensor pose.
_SENSOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="go2-sensor")


def _sample_time(previous, now, period):
    # Carry timer quantisation into the next deadline, e.g. alternate
    # four and five ticks at 45 Hz for a 10 Hz sensor. Rebase after idle.
    if now - previous >= 2 * period:
        return now
    return previous + period


def _encode(rgb):
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    return cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])[1]


def _sample_lidar(model, data, count, size, previous):
    pts, packet, stamp = sweep(model, data, count, previous=previous)
    preview = plan(pts, *size) if size else None
    if preview is not None:
        preview.flags.writeable = False
    return pts, preview, struct.pack("<d", stamp) + packet.tobytes()


def _capture(model, pose, camera, detail, rgb_sample, scan_sample, count, size,
             scan_needed, streaming, threaded, previous=None):
    scan_job = None
    if scan_needed:
        scan_job = _SENSOR.submit(_sample_lidar, model, pose, count, size, previous)
    try:
        if camera is not None:
            rgb = rendering.raster(camera) if threaded else camera.render()
            gain = min(4.0, 110.0 / max(1.0, float(rgb[::12, ::12].mean())))
            rgb = cv2.convertScaleAbs(rgb, alpha=gain)
            rgb.flags.writeable = False
            rgb_sample = detail, rgb, None
        if streaming and rgb_sample[2] is None:
            rgb_sample = detail, rgb_sample[1], _encode(rgb_sample[1])
    finally:
        if scan_job is not None:
            scan_sample = (count, size), scan_job.result()
    return rgb_sample, scan_sample


class SensorLane(Q.QObject):
    ready = Q.Signal(object)

    def __init__(self, lab):
        super().__init__(lab)
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="head-camera")
        self.ready.connect(self.finish, Q.Qt.QueuedConnection)
        self.pending = None

    def submit(self, args, publish):
        job = self.worker.submit(_capture, *args)
        self.pending = job, publish
        job.add_done_callback(self.ready.emit)

    @Q.Slot(object)
    def finish(self, job):
        if self.pending and job is self.pending[0]:
            _, publish = self.pending
            self.pending = None
            publish(job.result())

    def drain(self):
        if self.pending:
            self.finish(self.pending[0])

    def close(self):
        self.drain()
        self.worker.shutdown()


class Panel:
    def __init__(self, lab, Image, column):
        self.lab = lab
        self.sensor_lane = SensorLane(lab)
        self.engine = e = lab.engine
        self.guest = e.guest = Guest(e)
        self.guest.start()
        self.last_video = self.last_scan = self.last_control = 0.0
        self.keys = set()
        self.moving = False
        self.drive = lab.drive_button
        self.drive.setToolTip(
            "W/S or ↑↓ drive, A/D strafe, Q/E or ←→ turn. Hold Shift for fine control. End stops."
        )
        self.drive.setCheckable(True)
        self.mode = combo(["Scripts / SDK2", "Keyboard", "Gamepad"])
        self.mode.setAccessibleName("Go2 input")
        self.mode.currentIndexChanged.connect(self.changed)
        self.program = combo([*PROGRAMS, "Sit", "Crouch", "Dock 1 (camera)"])
        self.program.setAccessibleName("Go2 demonstration")
        self.run = button("Run demo", self.demo)
        self.status = W.QLabel()
        self.notice = W.QLabel()
        self.pad = W.QLabel()
        self.panel = toolbar(
            "Input",
            self.mode,
            None,
            "Demo",
            self.program,
            self.run,
            lab.hint(button("Stand", self.halt), "Go2 Stand"),
            button("Follow", lambda: lab.mode3.setCurrentText("Follow Go2")),
        )
        self.rgb, self.lidar = Image("Camera"), Image("LiDAR")
        self.rate = combo(["5", "10", "15", "30"], "10")
        self.rate.setAccessibleName("Camera FPS limit")
        self.span = combo(["2", "4", "8", "15", "30"], "4")
        self.span.setAccessibleName("LiDAR view radius in metres")
        self.density = combo(["1600", "3200", "6400"], "6400")
        self.density.setAccessibleName("Rays per scan")
        self.camera = W.QCheckBox("RGB  1280 × 720")
        self.laser = W.QCheckBox("LiDAR  L2")
        for w in (self.camera, self.laser):
            w.setChecked(True)
        self.hits = W.QLabel()
        self.hits.setToolTip("Valid returns per scan. One metre rings, forward up.")
        views = W.QSplitter()
        views.addWidget(
            column(toolbar(self.camera, None, self.rate, "FPS limit"), self.rgb)
        )
        views.addWidget(
            column(
                toolbar(
                    self.laser,
                    None,
                    self.density,
                    "rays",
                    self.span,
                    "m",
                    None,
                    self.hits,
                ),
                self.lidar,
            )
        )
        self.host_fd = int(os.environ.pop("GO2_HOST_FD", "-1"))
        self.busy = None
        self.running = False
        self.power = button("Start host", self.power_clicked)
        self.open_shell = button("Terminal", self.open_terminal)
        self.host_status = W.QLabel("Checking host")
        self.brake = W.QPushButton("Stop motion")
        self.brake.setCheckable(True)
        self.brake.setToolTip("Stop Go2 motion and block all manual and SDK2 commands until released")
        self.brake.toggled.connect(self.emergency)
        self.hostbar = toolbar(
            "Ubuntu 22.04",
            self.power,
            self.open_shell,
            self.brake,
            None,
            self.host_status,
            None,
            self.status,
        )
        self.tab = column(self.panel, views, row(self.notice, self.pad), self.hostbar)
        self.tab.layout().setStretch(1, 1)
        lab.tabs.addTab(self.tab, "Go2")
        self.terminal = Terminal()
        self.session = W.QLabel("Disconnected")
        self.terminal.status.connect(self.session.setText)
        self.new_shell = button("New session", self.new_session)
        self.shell = column(
            toolbar(
                button("Go2", lambda: lab.tabs.setCurrentWidget(self.tab)),
                self.session,
                None,
                self.new_shell,
                "Copy Ctrl+Shift+C    Paste Ctrl+Shift+V",
            ),
            self.terminal,
        )
        self.shell.layout().setStretch(1, 1)
        lab.tabs.addTab(self.shell, "Terminal")
        from go2_mapping import Mapping
        self.mapping = Mapping(self, column)
        lab.tabs.currentChanged.connect(self.tab_changed)
        if self.host_fd >= 0:
            os.set_inheritable(self.host_fd, False)
            self.listener = Q.QSocketNotifier(self.host_fd, Q.QSocketNotifier.Read, lab)
            self.listener.activated.connect(self.host_result)
            self.action(b"?")
            self.poll_host = Q.QTimer(lab)
            self.poll_host.timeout.connect(self.check_host)
            self.poll_host.start(5000)
        else:
            self.host_status.setText("External host management")
            self.power.setEnabled(False)
        self.new_shell.setEnabled(False)

    def check_host(self):
        # Catch containers started or stopped from the CLI. Avoid touching
        # Docker while an active DDS connection already confirms liveness.
        if not self.busy and self.running != self.guest.connected:
            self.action(b"?", quiet=True)

    def tab_changed(self, *_):
        if self.lab.tabs.currentWidget() is self.shell:
            self.lab.clear_controls()
            self.keys.clear()
            if self.moving:
                self.stand()
            if self.running or self.guest.connected:
                self.terminal.login()
            self.terminal.setFocus()

    def new_session(self):
        self.terminal.login()
        self.terminal.setFocus()

    def open_terminal(self):
        self.lab.tabs.setCurrentWidget(self.shell)
        self.tab_changed()

    def power_clicked(self):
        if self.running:
            if (
                W.QMessageBox.question(
                    self.lab,
                    "Stop Ubuntu host?",
                    "This ends guest processes and SSH sessions. Files in /home/unitree are kept.",
                )
                != W.QMessageBox.Yes
            ):
                return
            self.terminal.disconnect()
            self.action(b"-")
        else:
            self.action(b"+")

    def action(self, action, quiet=False):
        self.busy = action
        if not quiet:
            self.power.setEnabled(False)
            self.new_shell.setEnabled(False)
            self.open_shell.setEnabled(False)
            self.host_status.setText(
                {
                    b"?": "Checking host",
                    b"+": "Starting Ubuntu…",
                    b"-": "Stopping Ubuntu…",
                }[action]
            )
        try:
            os.write(self.host_fd, action)
        except OSError:
            self.host_lost()

    def host_lost(self):
        self.listener.setEnabled(False)
        if hasattr(self, "poll_host"):
            self.poll_host.stop()
        self.busy = None
        self.power.setEnabled(False)
        self.host_status.setText("Host manager unavailable")

    def host_result(self, *_):
        data = os.read(self.host_fd, 1)
        if not data:
            self.host_lost()
            return
        was_running = self.running
        action, self.busy = self.busy, None
        ok = data == b"1"
        if ok or action == b"?":
            self.running = ok and action != b"-"
            self.host_status.setText("Running" if self.running else "Stopped")
        else:
            self.host_status.setText("Failed · see sim-runs/guest.log")
        self.power.setText("Stop host" if self.running else "Start host")
        self.power.setEnabled(True)
        self.open_shell.setEnabled(self.running)
        if self.running and ok and not was_running:
            self.terminal.login()
        if not self.running:
            self.terminal.disconnect("Ubuntu host stopped")

    def toggle(self):
        if self.drive.isChecked():
            if self.engine.paused:
                self.engine.post("pause")
            self.lab.tabs.setCurrentWidget(self.tab)
            self.mode.setCurrentIndex(1)
            self.lab.mode3.setCurrentText("Follow Go2")
        else:
            self.mode.setCurrentIndex(0)

    def emergency(self, engaged):
        self.guest.inhibit = engaged
        self.brake.setText("Release stop" if engaged else "Stop motion")
        self.halt()
        self.engine.post("motion_lock", engaged)

    def changed(self, index):
        self.guest.manual = bool(index)
        if self.mapping.exploring:
            self.mapping.stop()
        self.stand()
        if index:
            if self.engine.manual:
                self.lab.manual()
            self.lab.viewport.setFocus()
        self.drive.setChecked(bool(index))

    def stand(self):
        self.keys.clear()
        self.moving = False
        self.guest.sticks = (0.0,) * 4
        self.engine.post("go2", "Stand")

    def halt(self):
        if self.mapping.exploring:
            self.mapping.stop()
        if self.mode.currentIndex():
            self.mode.setCurrentIndex(0)
        else:
            self.stand()

    def command(self, mode):
        self.halt()
        if mode != "Stand":
            self.engine.post("go2", mode)

    def demo(self):
        if self.mapping.exploring:
            self.mapping.stop()
        mode = self.program.currentText()
        self.mode.setCurrentIndex(0)
        if mode == "Dock 1 (camera)":
            self.engine.post("go2", "Stand")
            self.engine.post("launch", "go2-dock", None)
        else:
            self.engine.post("go2", mode)

    def event(self, event):
        key = event.key()
        if key not in ARROWS and key not in map(ord, KEYS):
            return False
        if event.type() == Q.QEvent.KeyRelease and key in self.keys:
            if not event.isAutoRepeat():
                self.keys.discard(key)
            return True
        if self.mode.currentIndex() != 1 or event.modifiers() & ~(Q.Qt.KeypadModifier | Q.Qt.ShiftModifier) or not self.can_drive():
            return False
        if event.type() == Q.QEvent.KeyPress:
            self.keys.add(key)
        event.accept()
        return True

    def can_drive(self):
        app = W.QApplication
        return self.lab.isActiveWindow() and not (
            self.engine.manual
            or self.terminal.hasFocus()
            or self.lab.review
            or self.engine.paused
            or app.activeModalWidget()
            or app.activePopupWidget()
            or isinstance(
                app.focusWidget(), (W.QLineEdit, W.QAbstractSpinBox, W.QKeySequenceEdit)
            )
        )

    def control(self, now):
        if now - self.last_control < 0.045:
            return
        self.last_control = now
        mode = self.mode.currentIndex()
        self.pad.setText(
            (
                "SDK2 / scripts",
                "W/S or ↑↓ drive    A/D strafe    Q/E or ←→ turn    Shift slow",
                "Left stick drive    Right stick turn",
            )[mode]
        )
        axes = np.zeros(3)
        if mode and self.can_drive():
            if mode == 1:
                held = {ARROWS.get(key, key) for key in self.keys}
                w, a, s, d, q, e = [int(ord(k) in held) for k in KEYS]
                axes[:] = [w - s, a - d, q - e]
            else:
                pad = (
                    glfw.get_gamepad_state(glfw.JOYSTICK_1)
                    if glfw.joystick_is_gamepad(glfw.JOYSTICK_1)
                    else None
                )
                if pad:
                    x, y, z = pad.axes[:3]
                    dead = self.lab.c["deadzone"]
                    raw = np.array([-y, -x, -z])
                    axes = np.clip(
                        np.sign(raw)
                        * np.maximum(0, abs(raw) - dead)
                        / (1 - dead)
                        * self.lab.c["controller_gain"],
                        -1,
                        1,
                    )
                else:
                    self.pad.setText("No mapped gamepad")
        else:
            self.keys.clear()
            if mode and self.engine.manual:
                self.pad.setText("Drone manual mode owns input")
        axes[:2] /= max(1., np.linalg.norm(axes[:2]))
        if mode == 1 and W.QApplication.keyboardModifiers() & Q.Qt.ShiftModifier:
            axes *= .45
        if axes.any():
            self.moving = True
            self.guest.sticks = (-axes[1], axes[0], -axes[2], 0.0)
            self.engine.post("go2", "Velocity", axes * [0.55, 0.35, 1.25])
        elif self.moving:
            self.stand()

    def draw(self, r, f, now):
        active = self.lab.tabs.currentWidget() is self.tab
        if not self.busy:
            online = self.running or self.guest.connected
            self.open_shell.setEnabled(online)
            self.new_shell.setEnabled(online and self.terminal.proc is None)
        live = not self.lab.review and bool(f.gait)
        if hasattr(self, "mapping"):
            self.mapping.update(now, live)
        locked = getattr(self.guest, "inhibit", False)
        self.panel.setEnabled(live and not locked)
        self.drive.setEnabled(live and not locked)
        if self.guest.lidar is not None:
            self.laser.setChecked(self.guest.lidar)
            self.guest.lidar = None
        self.run.setEnabled(
            live and not locked
            and (
                self.program.currentText() != "Dock 1 (camera)"
                or (not self.engine.active and not f.flying.any())
            )
        )
        self.control(now)
        self.status.setText(
            "Motion locked" if locked else
            "SDK2 guest connected" if self.guest.connected else
            disconnected_status(self) if self.running else "SDK2 guest offline"
        )
        if not live:
            self.notice.setText("Live sensors unavailable in review")
            self.rgb.clear()
            self.lidar.clear()
            return
        if not (active or self.guest.connected):
            return
        self.notice.setText(
            f"{f.gait}    Pitch {np.degrees(f.pitch):.1f}°    Feet FR FL RR RL  {'  '.join(map(str, f.loads))} N"
        )
        # A video client requests one second of frames per GetImageSample.
        streaming = self.guest.connected and now < self.guest.video_until
        video = (
            self.camera.isChecked()
            and (active or streaming)
            and now - self.last_video >= 1 / int(self.rate.currentText())
        )
        if f.t < self.last_scan or getattr(self, "scan_model", None) is not r.model:
            self.last_scan, self.previous_pose, self.scan_model = 0., None, r.model
        laser = self.laser.isChecked() and f.t - self.last_scan >= .1 - 1e-8
        if not self.camera.isChecked():
            self.rgb.setText("Camera disabled")
            self.guest.frames[b"V"] = b""
        if not self.laser.isChecked():
            self.hits.clear()
            self.lidar.setText("LiDAR disabled")
        if not video and not laser:
            return

        # There is at most one unfinished sensor sample. If processing
        # falls behind, wait at the next sample deadline rather than drop
        # a measurement or reuse a scene still owned by another thread.
        lane = getattr(self, "sensor_lane", None)
        if lane is not None:
            lane.drain()
        detail = tuple(r.options.geomgroup)
        fresh = video and (r.rgb_sample is None or r.rgb_sample[0] != detail)
        if fresh:
            if r.go2_rgb is None:
                r.go2_rgb = r.camera(720, 1280)
            r.go2_rgb.update_scene(r.data, "go2_rgb", scene_option=r.options)
            r.go2_rgb.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = False
        if video:
            self.last_video = _sample_time(self.last_video, now, 1 / int(self.rate.currentText()))
        count, size = None, None
        if laser:
            self.last_scan = _sample_time(self.last_scan, f.t, 0.1)
            count = int(self.density.currentText())
            if active:
                size = int(self.span.currentText()), self.lidar.width(), self.lidar.height()
        scan_needed = laser and (r.scan_sample is None or r.scan_sample[0] != (count, size))
        threaded = lane is not None and (not fresh or rendering.transferable(r.go2_rgb))
        if threaded and fresh:
            glfw.make_context_current(None)
        pose = copy(r.data) if threaded and scan_needed else r.data
        args = (r.model, pose, r.go2_rgb if fresh else None, detail, r.rgb_sample,
                r.scan_sample, count, size, scan_needed, video and streaming, threaded, self.previous_pose)
        if scan_needed:
            self.previous_pose = pose_at(pose)

        def publish(samples):
            rgb_sample, scan_sample = samples
            if r.loaded is f:
                r.rgb_sample, r.scan_sample = samples
            if laser and self.laser.isChecked():
                pts, preview, packet = scan_sample[1]
                if active:
                    self.hits.setText(f"{len(pts)} hits")
                    self.lidar.show_rgb(preview)
                if self.guest.connected:
                    self.guest.frames[b"L"] = packet
            if video and self.camera.isChecked():
                _, rgb, jpeg = rgb_sample
                if active:
                    self.rgb.show_rgb(rgb)
                if streaming and self.guest.connected:
                    self.guest.frames[b"V"] = jpeg.tobytes()

        if threaded and (fresh or scan_needed or (video and streaming and r.rgb_sample[2] is None)):
            lane.submit(args, publish)
        else:
            publish(_capture(*args))

    def close(self):
        self.mapping.close()
        self.sensor_lane.close()
        self.guest.stop.set()
        self.guest.join(1)
        self.terminal.disconnect()
        if self.host_fd >= 0:
            self.poll_host.stop()
            self.listener.setEnabled(False)
            os.close(self.host_fd)
