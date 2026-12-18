"""Lab Go2 workstation. Qt owns OpenGL, input and the SSH process."""

import struct

import cv2
import glfw
import mujoco as mj
import numpy as np
from PySide6 import QtCore as Q, QtWidgets as W
from go2_bridge import Guest
from go2_motion import PROGRAMS
from go2_sensors import scan, plan
from lab_dialogs import button, combo, row
from lab_style import toolbar
from tello_paths import RUNS

KEYS = "WASDQE"


class Panel:
    def __init__(self, lab, Image, column, logbox):
        self.lab = lab
        self.engine = e = lab.engine
        self.guest = e.guest = Guest(e)
        self.guest.start()
        self.last_video = self.last_scan = self.last_control = 0.0
        self.keys = set()
        self.moving = False
        self.drive = lab.drive_button
        self.drive.setToolTip(
            "Drive with W/S, strafe with A/D, turn with Q/E. End stops."
        )
        self.drive.setCheckable(True)
        self.mode = combo(["Scripts / SDK2", "Keyboard", "Gamepad"])
        self.mode.setAccessibleName("Go2 input")
        self.mode.currentIndexChanged.connect(self.changed)
        self.program = combo([*PROGRAMS, "Sit", "Crouch", "Dock 1 (mocap)"])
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
            None,
            self.status,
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
        self.tab = column(self.panel, views, row(self.notice, self.pad))
        self.tab.layout().setStretch(1, 1)
        lab.tabs.addTab(self.tab, "Go2")
        self.log = logbox()
        self.log.setMaximumBlockCount(1500)
        self.cmd = W.QLineEdit()
        self.cmd.setPlaceholderText("Shell command on simulated Go2")
        self.cmd.setAccessibleName("Ubuntu command")
        self.cmd.returnPressed.connect(self.send)
        self.login = button("Log in", self.connect)
        self.sendbtn = button("Send", self.send)
        self.ssh = Q.QProcess(lab)
        self.ssh.setProcessChannelMode(Q.QProcess.MergedChannels)
        self.ssh.readyReadStandardOutput.connect(self.output)
        self.ssh.finished.connect(lambda *_: self.logout())
        self.ssh.errorOccurred.connect(
            lambda *_: self.log.appendPlainText(self.ssh.errorString())
        )
        self.shell = column(
            row("Ubuntu 22.04   /   unitree@go2", self.login, self.cmd, self.sendbtn),
            self.log,
        )
        lab.tabs.addTab(self.shell, "Go2 SSH")
        self.logout()

    def logout(self):
        self.login.setText("Log in")
        self.cmd.setEnabled(False)
        self.sendbtn.setEnabled(False)
        self.log.appendPlainText(
            "Disconnected. Start the guest with ./robot/start before logging in."
        )

    def connect(self):
        if self.ssh.state() != Q.QProcess.NotRunning:
            self.ssh.closeWriteChannel()
            self.ssh.terminate()
            return
        self.login.setText("Log out")
        self.ssh.start(
            "ssh", ["-T", "-F", str(RUNS / "robot/config"), "go2", "bash -s"]
        )
        self.ssh.write(b'echo "SSH session ready"; whoami; pwd\n')
        self.cmd.setEnabled(True)
        self.sendbtn.setEnabled(True)
        self.cmd.setFocus()

    def output(self):
        data = bytes(self.ssh.readAllStandardOutput()).decode(errors="replace")
        self.log.appendPlainText(data.rstrip("\n"))

    def send(self):
        text = self.cmd.text()
        self.log.appendPlainText("$ " + text)
        self.ssh.write((text + "\n").encode())
        self.cmd.clear()

    def toggle(self):
        if self.drive.isChecked():
            if self.engine.paused:
                self.engine.post("pause")
            self.lab.tabs.setCurrentWidget(self.tab)
            self.mode.setCurrentIndex(1)
            self.lab.mode3.setCurrentText("Follow Go2")
        else:
            self.mode.setCurrentIndex(0)

    def changed(self, index):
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
        if self.mode.currentIndex():
            self.mode.setCurrentIndex(0)
        else:
            self.stand()

    def demo(self):
        mode = self.program.currentText()
        self.mode.setCurrentIndex(0)
        if mode == "Dock 1 (mocap)":
            self.engine.post("launch", "go2-dock", None)
        else:
            self.engine.post("go2", mode)

    def event(self, event):
        key = event.key()
        if key not in map(ord, KEYS):
            return False
        if event.type() == Q.QEvent.KeyRelease and key in self.keys:
            if not event.isAutoRepeat():
                self.keys.discard(key)
            return True
        if self.mode.currentIndex() != 1 or event.modifiers() or not self.can_drive():
            return False
        if event.type() == Q.QEvent.KeyPress:
            self.keys.add(key)
        event.accept()
        return True

    def can_drive(self):
        app = W.QApplication
        return self.lab.isActiveWindow() and not (
            self.engine.manual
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
                "W/S drive    A/D strafe    Q/E turn",
                "Left stick drive    Right stick turn",
            )[mode]
        )
        axes = np.zeros(3)
        if mode and self.can_drive():
            if mode == 1:
                w, a, s, d, q, e = [int(ord(k) in self.keys) for k in KEYS]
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
        if axes.any():
            self.moving = True
            self.guest.sticks = (-axes[1], axes[0], -axes[2], 0.0)
            self.engine.post("go2", "Velocity", axes * [0.55, 0.35, 1.25])
        elif self.moving:
            self.stand()

    def draw(self, r, f, now):
        active = self.lab.tabs.currentWidget() is self.tab
        live = not self.lab.review and bool(f.gait)
        self.panel.setEnabled(live)
        self.drive.setEnabled(live)
        if self.guest.lidar is not None:
            self.laser.setChecked(self.guest.lidar)
            self.guest.lidar = None
        self.run.setEnabled(
            live
            and (
                self.program.currentText() != "Dock 1 (mocap)"
                or (not self.engine.active and not f.flying.any())
            )
        )
        self.control(now)
        self.status.setText(
            "SDK2 guest connected" if self.guest.connected else "SDK2 guest offline"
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
        if not self.camera.isChecked():
            self.rgb.setText("Camera disabled")
            self.guest.frames[b"V"] = b""
        elif (active or streaming) and now - self.last_video >= 1 / int(
            self.rate.currentText()
        ):
            self.last_video = now
            if r.go2_rgb is None:
                r.go2_rgb = mj.Renderer(r.model, 720, 1280)
            r.go2_rgb.update_scene(r.data, "go2_rgb", scene_option=r.options)
            r.go2_rgb.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = False
            rgb = r.go2_rgb.render()
            gain = min(4.0, 110.0 / max(1.0, float(rgb[::12, ::12].mean())))
            rgb = cv2.convertScaleAbs(rgb, alpha=gain)
            if active:
                self.rgb.show_rgb(rgb)
            if streaming:
                self.guest.frames[b"V"] = cv2.imencode(
                    ".jpg", rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85]
                )[1].tobytes()
        if not self.laser.isChecked():
            self.hits.clear()
            self.lidar.setText("LiDAR disabled")
        elif now - self.last_scan >= 0.1:
            self.last_scan = now
            pts = scan(r.model, r.data, int(self.density.currentText()))
            if active:
                self.hits.setText(f"{len(pts)} hits")
                self.lidar.show_rgb(
                    plan(
                        pts,
                        int(self.span.currentText()),
                        self.lidar.width(),
                        self.lidar.height(),
                    )
                )
            if self.guest.connected:
                self.guest.frames[b"L"] = struct.pack("<d", f.t) + pts.tobytes()

    def close(self):
        self.guest.stop.set()
        self.guest.join(1)
        if self.ssh.state() != Q.QProcess.NotRunning:
            self.ssh.kill()
            self.ssh.waitForFinished(1000)
