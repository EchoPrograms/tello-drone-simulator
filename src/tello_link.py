"""In-process, simulation-time transport. No sockets or aircraft discovery."""

from collections import deque
from dataclasses import dataclass
from heapq import heappop, heappush
import math
import numpy as np

from tello_dynamics import RESERVE

# Min/max one-way seconds, independent packet loss, burst probability per 100ms.
PROFILES = {
    "clean": (0.035, 0.055, 0.0, 0.0),
    "normal": (0.035, 0.095, 0.001, 0.004),
    "busy": (0.06, 0.24, 0.035, 0.06),
}


@dataclass
class Request:
    seq: int
    drone: int
    name: str
    payload: tuple
    sent: float = -1
    stage: str = "queued"
    stable: int = 0
    remaining: float = 0.0
    result: str = ""


def state(s, i):
    air = s.air
    r = air.rotation[i]
    velocity = r.T @ air.velocity[i]
    x, y, z = np.rint(air.position[i] * 100).astype(int).tolist()
    locked = s.locked(i)
    missing = -100 if s.pad_enabled[i] else -200
    return dict(
        t_s=round(s.data.time, 4),
        bat=round(air.charge[i] * 100),
        h=round(100 * (air.position[i, 2] - air.launch_z[i])),
        tof=int(air.range_cm[i]),
        baro=round(float(air.barometer[i]), 3),
        pitch=round(math.degrees(math.asin(np.clip(-r[2, 0], -1, 1)))),
        roll=round(math.degrees(math.atan2(r[2, 1], r[2, 2]))),
        yaw=round(-math.degrees(air.yaw[i])),
        vgx=round(velocity[0] * 100),
        vgy=round(velocity[1] * 100),
        vgz=round(velocity[2] * 100),
        templ="",
        temph="",
        agx=round(air.specific[i, 0] * 1000 / 9.81),
        agy=round(air.specific[i, 1] * 1000 / 9.81),
        agz=round(-air.specific[i, 2] * 1000 / 9.81),
        mid=12 if locked else -1,
        x=x if locked else missing,
        y=y if locked else missing,
        z=z if locked else missing,
        volts=round(float(air.volts[i]), 3),
    )


class Link:
    TIMEOUT = 12.0

    def __init__(self, sim, seed, profile):
        self.sim = sim
        self.rng = np.random.default_rng(seed + 418)
        self.profile = profile
        self.queues = [deque() for _ in range(5)]
        self.active = [None] * 5
        self.packets = []
        self.serial = self.order = 0
        self.burst_until = 0.0
        self.last_send = np.full(5, -100.0)
        self.telemetry = [None] * 5
        self.errors = [""] * 5
        self.yaw_rate = np.zeros(5)
        self.history = deque(maxlen=512)
        self.dropped = self.timeouts = 0
        self.lab = None
        self.pending_ping = np.zeros(5, bool)

    def configure(self, c, seed):
        self.lab = c
        self.clock = np.random.default_rng(seed + 88).normal(1, 0.00012, 5)
        self.next_state = np.zeros(5)
        self.rssi = np.full(5, -42.0)
        self.latency = np.zeros(5)
        self.command_ms = np.full(5, np.nan)
        self.available = 0.0
        self.trace = {}
        self.video = 0
        self.lost = np.zeros(5, int)
        self.indices = {}
        if c.get("trace"):
            import csv

            with open(c["trace"]) as fp:
                for row in csv.DictReader(fp):
                    self.trace.setdefault(
                        (int(row["drone"]) - 1, row["kind"]), deque()
                    ).append(float(row["delay"]))

    def channel(self, i, kind, delay):
        key = (i, kind)
        if self.trace.get(key):
            delay = self.trace[key].popleft()
        if not self.sim.radio.link[i]:
            delay = -1
        if self.sim.recorder:
            self.sim.recorder.channel.writerow([self.now, i + 1, kind, delay])
        if delay < 0:
            self.lost[i] += 1
        else:
            self.latency[i] = delay * 1000
        return delay

    @property
    def now(self):
        return self.sim.data.time

    @property
    def busy(self):
        return any(self.active) or any(self.queues)

    def log(self, i, event, req=None, detail=""):
        item = (
            round(self.now, 4),
            i + 1,
            req.seq if req else "",
            event,
            req.name if req else "",
            str(detail),
        )
        self.history.append(item)
        if self.sim.recorder:
            self.sim.recorder.event(item)

    def submit(self, i, name, *payload):
        self.serial += 1
        req = Request(self.serial, i, name, payload)
        if self.lab and len(self.queues[i]) >= self.lab["buffer"]:
            req.result = "error buffer full"
            self.log(i, "ack", req, req.result)
            return req
        self.queues[i].append(req)
        self.log(i, "queued", req, payload)
        return req

    def cancel(self, i):
        for req in [self.active[i], *self.queues[i]]:
            if req:
                req.result = "cancelled"
                self.log(i, "cancelled", req)
        self.active[i] = None
        self.yaw_rate[i] = 0
        self.queues[i].clear()

    def reset(self):
        for i in range(5):
            self.cancel(i)
        self.packets.clear()
        self.pending_ping.fill(False)
        self.errors = [""] * 5

    def send(self, i, kind, data):
        low, high, loss, _ = PROFILES[self.profile]
        burst = self.now < self.burst_until
        if not self.lab and (
            not self.sim.radio.link[i] or self.rng.random() < loss * (5 if burst else 1)
        ):
            self.drop(i, kind, data)
            return
        delay = self.rng.uniform(low, high)
        if burst:
            delay += self.rng.uniform(0.08, 0.32)
        # A shared transmission backlog couples simultaneous fleet commands.
        delay += min(0.08, 0.002 * len(self.packets))
        if self.lab:
            self.available = (
                max(self.available, self.now)
                + (0.0016 if kind == "state" else 0.0008) / self.lab["bandwidth"]
            )
            delay += self.available - self.now
            if kind == "command":
                delay += self.sim.hw.h[i]["response_ms"] * 0.001
            weak = max(0, -self.rssi[i] - 68)
            delay += weak * 0.002
            if self.rng.random() < loss * (5 if burst else 1) + weak * 0.018:
                delay = -1
            delay = self.channel(i, kind, delay)
            if delay < 0:
                self.drop(i, kind, data)
                return
        self.order += 1
        heappush(self.packets, (self.now + delay, self.order, i, kind, data))

    def drop(self, i, kind, data):
        self.dropped += 1
        if kind == "keepalive":
            self.pending_ping[i] = False
        if kind in ("command", "reply"):
            req = data if kind == "command" else data[0]
            self.sim.radio.ack[i] = "no ACK"
            self.log(i, kind + " lost", req)
        else:
            self.log(i, kind + " lost")

    def ping(self, i):
        if (
            self.now - self.last_send[i] >= self.sim.radio.QUIET
            and not self.pending_ping[i]
        ):
            self.pending_ping[i] = True
            self.send(i, "keepalive", None)

    def reply(self, req, result):
        self.yaw_rate[req.drone] = 0
        req.stage = "responding"
        self.log(req.drone, "response", req, result)
        self.send(req.drone, "reply", (req, result))

    def accept(self, req):
        i = req.drone
        s = self.sim
        if req is not self.active[i]:
            self.log(i, "late command", req)
            return
        name = req.name
        if self.lab:
            self.command_ms[i] = (self.now - req.sent) * 1000
        self.log(i, "received", req, req.payload if self.lab else "")
        if not s.radio.receive(i, self.now, name):
            return self.reply(req, "error landing")
        if name in ("command", "mdirection 0", "mon", "moff", "battery?", "height?"):
            if name in ("mon", "moff"):
                enabled = name == "mon"
                if enabled != s.pad_enabled[i]:
                    s.pad_enabled[i] = enabled
                    s.pad_since[i] = self.now
                    s.fix_time[i] = -np.inf
            if name in ("battery?", "height?"):
                row = state(s, i)
                value = str(row["bat"]) if name == "battery?" else str(row["h"]) + "cm"
                return self.reply(req, value)
            return self.reply(req, "ok")
        if name == "takeoff":
            if s.flying[i]:
                return self.reply(req, "error airborne")
            if s.air.charge[i] <= RESERVE:
                return self.reply(req, "error unavailable")
            s.radio.reason[i] = ""
            s.air.launch_z[i] = s.air.position[i, 2]
            s.target[i] = s.air.position[i]
            s.target[i, 2] = s.launch_height
            s.flying[i] = True
        elif not s.flying[i]:
            return self.reply(req, "error grounded")
        elif name == "land":
            s.radio.descending[i] = True
            s.begin_descent(i)
        elif name == "go":
            x, y, z, speed = req.payload
            if not s.locked(i):
                # Companion FlyTello.straight_from_pad describes vertical
                # movement only if detection is enabled but the pad is absent.
                if s.hw and s.pad_enabled[i] and z > 0:
                    s.target[i, :2] = s.air.position[i, :2]
                    s.target[i, 2] = z / 100
                    s.speed[i] = speed / 100
                    self.log(i, "height only", req, z)
                return self.reply(req, "error no M12")
            s.target[i] = np.array((x, y, z)) / 100
            s.speed[i] = speed / 100
        elif name == "move":
            x, y, z = req.payload
            c, sn = math.cos(s.air.yaw[i]), math.sin(s.air.yaw[i])
            s.target[i] = s.air.position[i] + [c * x - sn * y, sn * x + c * y, z]
        elif name == "rotate":
            s.yaw_goal[i] = s.air.yaw[i]
            req.remaining = req.payload[0]
        else:
            return self.reply(req, "error unsupported")
        req.stage = "executing"

    def deliver(self, i, kind, data):
        s = self.sim
        if not s.radio.link[i]:
            if self.lab:
                self.lost[i] += 1
            return self.drop(i, kind, data)
        if kind == "command":
            self.accept(data)
        elif kind == "reply":
            req, result = data
            if self.active[i] is not req:
                self.log(i, "late reply", req, result)
                return
            req.result = result
            self.active[i] = None
            self.errors[i] = result if result.startswith("error") else ""
            s.radio.ack[i] = req.name + " " + result
            self.log(i, "ack", req, result)
        elif kind == "state":
            if self.telemetry[i] and self.telemetry[i]["t_s"] >= data["t_s"]:
                self.log(i, "stale telemetry")
                return
            self.telemetry[i] = data
            if s.recorder:
                s.recorder.telemetry(s, i, data)
        elif kind == "keepalive":
            self.pending_ping[i] = False
            if s.flying[i] and s.radio.receive(i, self.now, kind):
                self.log(i, "keepalive")
        elif kind == "circle-sighting":
            if s.circle is not None:
                s.circle.receive(i, self.now, data)
        elif kind == "circle-stage":
            if s.circle is not None and s.flying[i] and s.radio.receive(i, self.now, kind):
                s.circle.stage(s, i, data)
        elif kind == "race" and s.flying[i]:
            from tello_collision import RACE, steer
            if s.phase == RACE and s.radio.receive(i, self.now, kind):
                steer(s, i, data)
        elif kind == "sticks" and s.flying[i] and s.radio.receive(i, self.now, kind):
            if getattr(s.viewer, "manual", False):
                s.viewer.pilot.apply(i, *data)

    def turn(self, req):
        # The companion movement CSV has two 90 degree turns, sampled at 2 Hz.
        # Follow a signed ramp, so a requested 270 or 360 never takes a shortcut.
        i = req.drone
        left = req.remaining
        accel = math.radians(180)
        maximum = math.radians(
            self.sim.hw.h[i]["yaw_right" if left < 0 else "yaw_left"]
            if self.lab
            else (60 if left < 0 else 47)
        )
        speed = min(
            maximum,
            abs(self.yaw_rate[i]) + accel * 0.01,
            math.sqrt(2 * accel * abs(left)),
        )
        step = math.copysign(min(abs(left), speed * 0.01), left)
        self.yaw_rate[i] = step / 0.01
        self.sim.yaw_goal[i] += step
        req.remaining -= step
        err = (self.sim.yaw_goal[i] - self.sim.air.yaw[i] + math.pi) % (
            2 * math.pi
        ) - math.pi
        return abs(req.remaining) < 1e-6 and abs(err) < 0.035

    def step(self):
        s = self.sim
        if self.lab:
            for i in np.flatnonzero(self.now >= self.next_state):
                self.next_state[i] = (
                    self.now + self.rng.uniform(0.085, 0.115) / self.clock[i]
                )
                p = s.xyz[i]
                d = np.array([0.0, -2.0, 1.3]) - p
                blocked = 0
                for k, center, b in s.hw.world:
                    t = (center - b - p) / np.where(abs(d) < 1e-8, 1e-8, d)
                    u = (center + b - p) / np.where(abs(d) < 1e-8, 1e-8, d)
                    if max(0, np.minimum(t, u).max()) < min(1, np.maximum(t, u).min()):
                        blocked += 1
                self.rssi[i] = (
                    -40
                    - 24 * math.log10(max(1, np.linalg.norm(d)))
                    - 10 * blocked
                    + self.rng.normal()
                )
                msg = state(s, i)
                msg["clock"] = self.now * self.clock[i]
                self.send(i, "state", msg)
            if self.video:
                self.available = (
                    max(self.now, self.available)
                    + self.video * 8e-6 / self.lab["bandwidth"]
                )
                self.video = 0
        if s.ticks % (10 * s.stride) == 0:
            if self.rng.random() < PROFILES[self.profile][3]:
                self.burst_until = self.now + self.rng.uniform(0.2, 0.9)
            if not self.lab:
                for i in range(5):
                    self.send(i, "state", state(s, i))
        while self.packets and self.packets[0][0] <= self.now:
            _, _, i, kind, data = heappop(self.packets)
            self.deliver(i, kind, data)
        for i, q in enumerate(self.queues):
            req = self.active[i]
            if req and self.now - req.sent >= self.TIMEOUT:
                self.yaw_rate[i] = 0
                req.result = "timeout"
                self.log(i, "timeout", req)
                self.errors[i] = s.radio.ack[i] = "timeout"
                self.timeouts += 1
                self.active[i] = req = None
            if req is None and q:
                req = self.active[i] = q.popleft()
                req.sent = self.last_send[i] = self.now
                req.stage = "sent"
                self.log(i, "sent", req)
                self.send(i, "command", req)
            if req and req.stage == "executing":
                if req.name == "land":
                    if not s.flying[i]:
                        self.reply(req, "ok")
                elif not s.flying[i] or s.radio.descending[i]:
                    self.reply(req, "error interrupted")
                else:
                    if req.name == "rotate":
                        ready = self.turn(req)
                    else:
                        ready = (
                            np.linalg.norm(s.target[i] - s.air.position[i]) < 0.055
                            and np.linalg.norm(s.air.velocity[i]) < 0.105
                        )
                    req.stable = req.stable + 1 if ready else 0
                    if req.stable >= 15:
                        self.reply(req, "ok")
