"""Lab side of the isolated SDK2 guest. Only the physics thread writes to MuJoCo."""

import base64
import fcntl
import json
import math
import select
import socket
import struct
import threading
import time
from tello_paths import RUNS

LINK = RUNS / "robot/link/dds-v2"


def disconnected_status(panel):
    """Docker lifecycle and the SDK2 data connection are independent."""
    if panel.busy == b"+":
        return "Starting Ubuntu host…"
    if panel.busy == b"-":
        return "Stopping Ubuntu host…"
    if not panel.running:
        if panel.busy == b"?":
            return "Checking Ubuntu host…"
        return "Start host in Go2 to enable mapping"
    if LINK.with_name("dds").is_socket() and not LINK.is_socket():
        return "Old SDK2 bridge. In Go2, choose Stop host, then Start host."
    if panel.guest.lock_busy:
        return "Another Lab window is using the SDK2 bridge."
    return "Host running. Waiting for the SDK2 bridge…"


class Guest(threading.Thread):
    def __init__(self, engine):
        super().__init__(daemon=True)
        self.engine = engine
        self.connected = False
        self.lock_busy = False
        self.stop = threading.Event()
        self.frames = dict.fromkeys((b"S", b"L", b"V"))
        self.lidar = None
        self.inhibit = False
        self.manual = False
        self.video_until = 0.0
        self.sticks = (0.0, 0.0, 0.0, 0.0)

    def telemetry(self, s):
        if not self.connected:
            return
        info = [
            s.dog.mode != "Stand",
            self.sticks,
            self.inhibit or self.manual,
        ]
        self.frames[b"S"] = json.dumps(info).encode() + b"\n" + s.dog.state.serialize()

    def request(self, line):
        from go2 import MODES, motion

        data = json.loads(line)
        if not isinstance(data, list) or not data:
            return
        mode = data[0]
        if mode == "Camera":
            self.video_until = time.monotonic() + 1.0
        elif mode == "LiDAR" and isinstance(data[1], bool):
            self.lidar = data[1]
        elif self.inhibit or self.manual:
            return
        elif mode == "low":
            from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowCmd_

            cmd = LowCmd_.deserialize(base64.b64decode(data[1], validate=True))
            if all(
                math.isfinite(x) and abs(x) < 1e10
                for m in cmd.motor_cmd[:12]
                for x in (m.q, m.dq, m.kp, m.kd, m.tau)
            ):
                self.engine.post("lowcmd", cmd)
        elif mode == "Velocity":
            if len(data[1]) == 3 and all(math.isfinite(x) for x in data[1]):
                self.engine.post("go2", mode, data[1])
        elif mode in (*MODES, *motion.PROGRAMS, "Crouch", "Sit", "Damp"):
            self.engine.post("go2", mode)

    def stream(self, conn):
        buf = b""
        sent = dict.fromkeys(self.frames)
        while not self.stop.is_set():
            if select.select([conn], [], [], 0.005)[0]:
                chunk = conn.recv(65536)
                if not chunk:
                    return
                buf += chunk
                if len(buf) > 131072:
                    return
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    self.request(line)
            for tag in sent:
                frame = self.frames[tag]
                if frame is not None and frame is not sent[tag]:
                    conn.sendall(struct.pack("<cI", tag, len(frame)) + frame)
                    sent[tag] = frame

    def run(self):
        while not self.stop.is_set():
            try:
                with (
                    (RUNS / "guest.lock").open("a") as handle,
                    socket.socket(socket.AF_UNIX) as conn,
                ):
                    try:
                        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        self.lock_busy = True
                        raise
                    self.lock_busy = False
                    conn.settimeout(0.5)
                    conn.connect(str(LINK))
                    self.frames = dict.fromkeys(self.frames)
                    self.connected = True
                    self.stream(conn)
            except Exception as exc:
                if self.connected:
                    self.engine.messages.append("Guest disconnected / " + str(exc))
            finally:
                self.connected = False
            self.stop.wait(1)
