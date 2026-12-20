"""Local simulated telemetry, pose playback and paired flight measurements."""

import csv
import json
import math
import time
from contextlib import ExitStack
from pathlib import Path

import mujoco as mj
import numpy as np

from tello_paths import RUNS

FIELDS = "t_s bat h tof baro pitch roll yaw vgx vgy vgz templ temph agx agy agz".split()
METRICS = "bat h tof pitch roll yaw vgx vgy vgz".split()


def folder(prefix):
    path = RUNS / f"{prefix}-{time.time_ns()}"
    path.mkdir(parents=True)
    return path


class Recorder:
    def __init__(self, path, sim, args, name, control, argv):
        self.path = path
        self.files = ExitStack()
        self.start = sim.data.time
        self.last = np.full(5, self.start)
        self.frame_count = 0
        self.last_frame = None
        self.errors = 0
        self.timeouts = 0
        self.lost_replies = set()
        self.ack_timeouts = 0
        self.contacts = 0
        self.takeoffs = {}
        self.meta = dict(
            format=1,
            simulated=True,
            formation=name,
            control_mode=control,
            seed=args.seed,
            network=sim.net.profile,
            position=sim.position_mode,
            camera=sim.optics,
            hfov=sim.hfov,
            cycles=args.cycles,
            argv=argv,
            colors=sim.colors,
            mat=sim.mat,
            start=self.start,
        )
        self.channel = self.writer("channel.csv", ["t_s", "drone", "kind", "delay"])
        self.commands = self.writer(
            "commands.csv", ["t_s", "drone", "id", "event", "command", "detail"]
        )
        self.truth = self.writer(
            "positions.csv",
            "t_s drone flying x y z est_x est_y est_z error_m voltage pad matches mapped yaw_deg est_yaw_deg".split(),
        )
        self.physical = self.writer(
            "physical.csv",
            ["Time", "UDP.time_delta", "UDP.time_relative", "IP.src", "DATA.data"],
        )
        self.bench = [self.writer(f"drone-{i + 1}.csv", FIELDS) for i in range(5)]
        self.frames = self.files.enter_context(
            (path / "frames.jsonl").open("w", encoding="utf-8")
        )
        self.study = None
        if sim.hw:
            from lab_study import Study

            self.study = Study(self, sim)
        self.write_meta()
        print("Recording", path)

    def writer(self, name, header):
        out = csv.writer(
            self.files.enter_context(
                (self.path / name).open("w", encoding="utf-8", newline="")
            )
        )
        out.writerow(header)
        return out

    def write_meta(self):
        (self.path / "meta.json").write_text(
            json.dumps(self.meta, indent=2), encoding="utf-8"
        )

    def event(self, item):
        self.commands.writerow(item)
        t, i, seq, event, name, detail = item
        if event == "aircraft contact":
            self.contacts += 1
        if event == "reply lost":
            self.lost_replies.add(seq)
        if self.study and event == "auto-land":
            self.study.events.append(item)
        if event == "timeout":
            self.timeouts += 1
            self.ack_timeouts += int(seq in self.lost_replies)
        if event == "ack":
            if detail.startswith("error"):
                self.errors += 1
            elif name == "takeoff":
                self.takeoffs.setdefault(int(i), t)

    def telemetry(self, s, i, data):
        self.bench[i].writerow([data[k] for k in FIELDS])
        now = s.data.time
        body = "".join(
            f"{k}:{v};"
            for k, v in data.items()
            if k not in ("t_s", "volts") and v != ""
        )
        self.physical.writerow(
            [
                round(now, 4),
                round(now - self.last[i], 4),
                round(now - self.start, 4),
                f"192.0.2.{101 + i}",
                body,
            ]
        )
        self.last[i] = now

    def frame(self, s):
        t = round(s.data.time, 4)
        if self.last_frame == t:
            return
        self.last_frame = t
        for i in range(5):
            xyz = s.xyz[i]
            est = s.air.position[i]
            # Local XY and yaw before acquisition are not comparable to map coordinates.
            mapped = bool(s.mapped[i])
            obs = est if mapped else ("", "", est[2])
            yaw = math.degrees(math.atan2(s.data.xmat[i + 1, 3], s.data.xmat[i + 1, 0]))
            self.truth.writerow(
                [
                    t,
                    i + 1,
                    int(s.flying[i]),
                    *xyz,
                    *obs,
                    np.linalg.norm(est - xyz) if mapped else "",
                    s.air.volts[i],
                    int(s.locked(i)),
                    s.trackers[i].matches,
                    int(mapped),
                    yaw,
                    math.degrees(s.air.yaw[i]) if mapped else "",
                ]
            )
        self.frames.write(
            json.dumps(
                [
                    t,
                    s.mat,
                    s.phase,
                    s.data.qpos.tolist(),
                    s.air.position.tolist(),
                    s.air.rotation.tolist(),
                    s.air.charge.tolist(),
                    s.flying.tolist(),
                    s.data.ctrl.tolist(),
                    s.damage.damaged.tolist(),
                    s.mapped.tolist(),
                    *([s.fragments, "com"] if s.fragments else []),
                ],
                separators=(",", ":"),
            )
            + "\n"
        )
        if self.study:
            self.study.capture(s, self.frame_count)
        self.frame_count += 1
        if self.frame_count % 20 == 0:
            self.frames.flush()

    def close(self, s):
        try:
            self.frame(s)
            self.meta.update(
                duration=round(s.data.time - self.start, 3),
                frames=self.frame_count,
                min_gap_m=float(s.closest) if math.isfinite(s.closest) else None,
                rejected=self.errors,
                timeouts=self.timeouts,
                lost_reply_timeouts=self.ack_timeouts,
                aircraft_contacts=self.contacts,
                first_hover=self.takeoffs,
                damaged=(np.flatnonzero(s.damage.damaged) + 1).tolist(),
            )
            if self.study:
                self.meta.update(self.study.finish(s, self))
            self.write_meta()
        finally:
            self.files.close()


def samples(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or "t_s" not in reader.fieldnames:
            raise ValueError("Expected a hover_test or movement_test CSV with t_s")
        return list(reader)


def compare(run, reference, drone):
    """Align first hover with the first reference row. No extrapolation."""
    measured = samples(reference)
    simulated = samples(run / f"drone-{drone}.csv")
    info = json.loads((run / "meta.json").read_text())
    if not measured or not simulated:
        raise ValueError("No telemetry to compare")
    start = info["first_hover"].get(str(drone), info["start"])
    measured_start = float(measured[0]["t_s"])
    times = np.array([float(row["t_s"]) - start for row in simulated])
    differences = {k: [] for k in METRICS}
    differences["relative_yaw"] = []
    differences["relative_h"] = []
    differences["used_battery_pct"] = []
    baselines = {}
    origin = None
    with (run / "comparison.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["t_s", "field", "physical", "simulated", "delta"])
        for actual in measured:
            t = float(actual["t_s"]) - measured_start
            j = int(np.argmin(abs(times - t)))
            if t < times[0] or t > times[-1] or abs(times[j] - t) > 0.25:
                continue
            for k in METRICS:
                if not actual.get(k):
                    continue
                real = float(actual[k])
                model = float(simulated[j][k])
                diff = model - real
                if k in ("bat", "h"):
                    base_real, base_model = baselines.setdefault(k, (real, model))
                    metric = "relative_h" if k == "h" else "used_battery_pct"
                    sign = 1 if k == "h" else -1
                    first = sign * (real - base_real)
                    second = sign * (model - base_model)
                    differences[metric].append(second - first)
                    writer.writerow([round(t, 4), metric, first, second, second-first])
                if k == "yaw":
                    diff = (diff + 180) % 360 - 180
                    if origin is None:
                        origin = (real, model)
                    first = (real - origin[0] + 180) % 360 - 180
                    second = (model - origin[1] + 180) % 360 - 180
                    relative = (second - first + 180) % 360 - 180
                    differences["relative_yaw"].append(relative)
                    writer.writerow(
                        [round(t, 4), "relative_yaw", first, second, relative]
                    )
                differences[k].append(diff)
                writer.writerow([round(t, 4), k, real, model, diff])
    summary = {
        k: dict(
            samples=len(v),
            mae=float(np.mean(np.abs(v))),
            rmse=float(np.sqrt(np.mean(np.square(v)))),
        )
        for k, v in differences.items()
        if v
    }
    if not summary:
        raise ValueError("No overlapping comparable measurements")
    (run / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Comparison MAE", {k: round(v["mae"], 3) for k, v in summary.items()})
    return summary


def replay(path, sim, window=None):
    """Render stored poses directly. No repository routine or flight commands run."""
    path = Path(path)
    if not path.is_absolute():
        path = RUNS / path
    meta = json.loads((path / "meta.json").read_text())
    if meta.get("format") != 1 or meta["colors"] != sim.colors:
        raise ValueError(
            "Replay needs a matching aircraft catalog and recording format"
        )
    if window:
        window.pending = None
        window.attach(sim)
        window.replaying = True
        window.vision_debug = False
        window.safety_panel = False
    previous = None
    count = 0
    with (path / "frames.jsonl").open(encoding="utf-8") as f:
        for line in f:
            (
                t,
                mat,
                phase,
                qpos,
                est,
                rotation,
                battery,
                flying,
                ctrl,
                damage,
                *flags,
            ) = json.loads(line)
            sim.mapped[:] = flags[0] if flags else True
            if window and previous is not None:
                time.sleep(max(0, min(0.25, t - previous) / window.speed))
            previous = t
            fragments = tuple(flags[1]) if len(flags)>1 else ()
            if fragments != sim.fragments:
                if not sim.dog:
                    raise ValueError("Replay this recording in the Go2 simulator")
                from tello_fracture import rebuild
                rebuild(sim,fragments)
            sim.data.time = t
            sim.phase = "Replay / " + phase
            sim.data.qpos[:] = qpos
            if fragments and len(flags) < 3:
                from tello_fracture import migrate
                migrate(sim.model, fragments, sim.data.qpos)
            sim.air.position[:] = est
            sim.air.rotation[:] = rotation
            sim.air.charge[:] = battery
            sim.flying[:] = flying
            sim.data.ctrl[:] = ctrl
            sim.damage.damaged[:] = damage
            mj.mj_forward(sim.model, sim.data)
            count += 1
            if window:
                if sim.mat != mat:
                    window.mat_index = window.mats.index(mat)
                    window.apply_mat()
                window.draw()
                while window.paused and not window.stop:
                    time.sleep(0.02)
                    window.draw()
                if window.stop:
                    break
    if not window and (count != meta["frames"] or not count):
        raise ValueError("Incomplete replay")
    print(f"Replayed {count} frames")
