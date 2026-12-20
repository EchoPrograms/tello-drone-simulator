"""Flight thread. UI receives detached snapshots and submits requests at sync points."""

import queue, threading, time, traceback
from collections import deque
from types import SimpleNamespace
import numpy as np
from tello_manual import Pilot
from lab_study import sample


class Manual(Pilot):
    def fly(self):
        while True:
            self.sim.sleep(0.02)
            # Sample the recipient and axes together across the UI thread boundary.
            self.index, sticks = self.window.pilot_input
            if self.sim.flying[self.index] and not self.sim.radio.descending[self.index]:
                self.sim.net.send(self.index, "sticks", (*sticks, self.window.manual_speed))


def snapshot(s):
    def tracker(t):
        return SimpleNamespace(
            **{
                k: getattr(t, k, [])
                for k in ("frame", "state", "matches", "tracks", "pixels", "accepted")
            }
        )

    return SimpleNamespace(
        model=s.model,
        asset_set=s.asset_set,
        gait=s.dog.mode if s.dog else None,
        loads=tuple(s.dog.state.foot_force) if s.dog else (),
        pitch=s.dog.state.imu_state.rpy[1] if s.dog else 0.,
        mat=s.mat,
        t=s.data.time,
        phase=s.phase,
        colors=s.colors,
        pos=s.xyz.copy(),
        q=s.data.qpos.copy(),
        ctrl=s.data.ctrl.copy(),
        est=s.air.position.copy(),
        rot=s.air.rotation.copy(),
        mapped=s.mapped.copy(),
        flying=s.flying.copy(),
        battery=s.air.charge.copy(),
        damage=s.damage.damaged.copy(),
        fragments=s.fragments,
        target=s.target.copy(),
        cov=s.hw.filters.P[:, :2, :2].copy(),
        tof=s.air.range_cm.copy(),
        wake=s.air.wake.copy(),
        rssi=s.net.rssi.copy(),
        v=s.rates[:, :3].copy(),
        acc=s.data.qacc[:30].reshape(5, 6)[:, :3].copy(),
        metrics=sample(s),
        track=[tracker(t) for t in s.trackers],
        events=list(s.net.history)[-80:],
        lost=s.net.lost.copy(),
        links=s.radio.link.copy(),
        reason=s.radio.reason.copy(),
        cam=s.hfov,
        stage=s.position_mode,
        guard=s.hw.guard.copy(),
        bent=s.hw.bent.copy(),
        drops=s.hw.drops.copy(),
    )


class Engine(threading.Thread):
    def __init__(self, flight, args, names, run):
        super().__init__(daemon=True)
        self.flight = flight
        self.args = args
        self.builtins = names
        self.execute = run
        self.actions = queue.Queue()
        self.manual_speed = 1.5
        self.pilot_input = (0, (0., 0., 0., 0.))
        self.placement_pause = False
        self.pending = "idle"
        self.paused = self.stop = self.active = self.manual = False
        self.reset_requested = True
        self.start_edit = False
        self.running_item = None
        self.pilot = Manual(self)
        self.speed = 1.0
        self.record = args.record
        self.latest = None
        self.routine = None
        self.record_error = ""
        self.saving = False
        self.vision_debug = True
        self.frame = None
        self.quit = False
        self.messages = deque(maxlen=120)
        self.status = "Ready"
        self.load = 0.0
        self.motion_locked = False
        self.guest = None
        self.hook = None
        self.settle_until = 0.0

    @property
    def index(self):
        return self.pilot_input[0]

    def attach(self, s):
        self.placement_pause = False
        self.sim = s
        self.settle_until = .6 if s.dog else 0.0
        self.stop = False
        self.reset_requested = False
        self.pilot.sim = s
        self.deadline = time.monotonic()
        self.publish()

    def publish(self):
        self.frame = snapshot(self.sim)
        if self.guest and self.sim.dog:
            self.guest.telemetry(self.sim)
        if self.hook:
            self.hook(self.frame)

    def post(self, action, *args):
        self.actions.put((action, args))

    @property
    def recording(self):
        return getattr(getattr(self, "sim", None), "recorder", None)

    def start_recording(self, automatic=False):
        import tello_research as research

        s = self.sim
        if self.recording:
            return
        name, mode, argv = self.routine or ("idle", self.args.control, [])
        self.record_error = ""
        rec = None
        try:
            rec = research.Recorder(research.folder("flight"), s, self.args, name, mode, argv)
            rec.meta["capture"] = "routine" if automatic else "clip"
            rec.meta["routines"] = [] if name == "idle" else [name]
            rec.frame(s)
            s.recorder = rec
            return rec
        except Exception as exc:
            if rec is not None:
                rec.files.close()
            self.record_error = f"Recording failed: {exc}"
            self.messages.append(traceback.format_exc())

    def finish_recording(self):
        rec = self.recording
        if rec is None:
            return
        self.saving = True
        self.sim.recorder = None
        try:
            rec.close(self.sim)
            self.latest = rec.path
            self.messages.append(f"Saved recording to {rec.path}")
        except Exception as exc:
            self.record_error = f"Save failed: {exc}"
            self.messages.append(traceback.format_exc())
        finally:
            self.saving = False

    def poll(self):
        while not self.actions.empty():
            name, a = self.actions.get()
            if name in ("reset", "quit") or (name == "restore" and not self.active):
                self.finish_recording()
            if name == "record_video" and hasattr(self, "sim"):
                self.sim.config["record_video"] = a[0]
            elif name == "record":
                if self.recording:
                    self.finish_recording()
                elif hasattr(self, "sim") and not self.quit:
                    self.start_recording()
            elif name == "quit":
                self.quit = True
                self.stop = True
                self.paused = False
                self.pending = None
            elif name == "launch":
                self.pending, self.next_item = a
                self.stop = True
                self.paused = False
            elif name == "reset":
                (
                    self.args.config,
                    self.args.optics,
                    self.args.position,
                    self.args.network,
                ) = a
                self.pending = "idle"
                self.next_item = None
                self.stop = True
                self.paused = False
                self.reset_requested = True
            elif name == "placement":
                if a[0] and self.active and not self.paused:
                    self.placement_pause = self.paused = True
                elif not a[0] and self.placement_pause:
                    self.placement_pause = self.paused = False
            elif name == "pause":
                self.placement_pause = False
                self.paused = not self.paused
            elif name == "motion_lock" and self.sim.dog:
                self.motion_locked = a[0]
                self.sim.dog.select(self.sim.data, "Stand")
                self.settle_until = self.sim.data.time + .8
            elif name in ("lowcmd", "go2") and self.motion_locked:
                continue
            elif name == "lowcmd" and self.sim.dog:
                dog = self.sim.dog
                if not self.paused and dog.crc.Crc(a[0]) == a[0].crc:
                    dog.mode = "LowCmd"
                    dog.external = self.sim.data.time,a[0]
            elif name == "go2" and self.sim.dog:
                self.sim.dog.select(self.sim.data,*a)
                self.settle_until = self.sim.data.time + 0.8
                self.publish()
            elif name == "land":
                if self.sim.dog:
                    self.sim.dog.select(self.sim.data,"Stand")
                    self.settle_until = self.sim.data.time + 0.8
                self.pending = None
                self.paused = False
                self.stop = True
            elif name == "toggle" and self.manual:
                self.pilot.index = a[0]
                self.pilot.toggle_flight()
            elif name == "place" and (not self.active or self.paused):
                i, xy, yaw = a
                self.pilot.index = i
                self.pilot.place(xy, yaw)
                self.status = self.pilot.notice
                self.publish()
            elif name == "video":
                self.sim.net.video += a[0]
            elif name == "link":
                i = a[0]
                self.sim.radio.link[i] = not self.sim.radio.link[i]
                self.publish()
            elif name == "cut" and self.sim.flying[a[0]]:
                self.sim.cut_motors(a[0])
            elif name == "monitor":
                self.sim.radio.monitor = not self.sim.radio.monitor
            elif name == "network":
                self.sim.net.profile = a[0]
            elif name == "airflow":
                self.sim.air.airflow = a[0]
                self.sim.config["airflow"] = a[0]
            elif name == "position":
                s = self.sim
                s.configure_position(
                    "realistic" if s.position_mode == "perfect" else "perfect", s.hfov
                )
                self.publish()
            elif name == "mat":
                s = self.sim
                s.mat = a[0]
                self.publish()
            elif name == "sdk":
                from lab_interfaces import command

                if not self.active and not self.sim.flying.any():
                    self.sim.stop_keepalive()
                    self.sim.external_control = True
                command(self.sim, *a)
                if not self.active and self.sim.net.busy:
                    self.pending = "idle"
                    self.next_item = None
            elif name == "save":
                from lab_snapshot import save_state

                save_state(self.sim, a[0])
                self.messages.append("Flight snapshot saved")
            elif name == "restore" and not self.active:
                from lab_snapshot import restore

                restore(self.sim, a[0])
                self.publish()
                if self.sim.flying.any() or self.sim.net.busy:
                    self.pending = "idle"
                    self.next_item = None

    def sync(self):
        now = time.monotonic()
        self.load = 0.95 * self.load + 0.05 * max(0, now - self.deadline) / 0.02
        self.poll()
        self.publish()
        if self.quit:
            raise SystemExit
        while self.paused and not self.stop:
            time.sleep(0.02)
            self.poll()
            self.deadline = time.monotonic()
        self.deadline = max(time.monotonic() - 0.05, self.deadline + 0.02 / self.speed)
        time.sleep(max(0, self.deadline - time.monotonic()))

    def run(self):
        self.next_item = None
        while not self.quit:
            try:
                self.poll()
                if not self.pending:
                    # Keep a single physics clock. Walking can start before a
                    # routine and carry on through the handoff to its script.
                    sim = getattr(self, "sim", None)
                    if sim and sim.dog and not self.paused and not self.quit and (
                        sim.dog.mode != "Stand" or sim.data.time < self.settle_until
                        or (self.guest and self.guest.connected)
                    ):
                        from tello_sim import Finished
                        self.stop = False
                        try:
                            sim.sleep(0.02)
                        except Finished:
                            if not self.pending:
                                sim.dog.mode = "Stand"
                                self.settle_until = 0.0
                        continue
                    time.sleep(0.015)
                    continue
                name = self.pending
                self.pending = None
                self.running_item = self.next_item
                self.active = True
                self.manual = name == "manual"
                try:
                    self.execute(self.flight, self.args, name, self)
                finally:
                    self.routine = None
                    self.active = False
                    self.manual = False
                    if hasattr(self, "sim"):
                        self.publish()
            except SystemExit:
                if self.quit:
                    return
                self.status = "Routine exited"
            except Exception:
                self.status = traceback.format_exc().splitlines()[-1]
                self.messages.append(traceback.format_exc())
                if hasattr(self, "sim") and self.sim.flying.any() and not self.pending:
                    self.stop = False
                    self.paused = False
                    try:
                        self.sim.land()
                        self.publish()
                    except Exception:
                        self.messages.append(traceback.format_exc())
