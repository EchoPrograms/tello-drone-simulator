"""Compare airframe and replay workloads on the same machine."""

import argparse
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import mujoco as mj
import numpy as np
from test_tello_lab import setup

from lab_playback import Playback
from lab_ui import Lab
from tello_research import Recorder


def swarm(verify):
    sim, _ = setup()
    sim.configure_position("realistic", sim.hfov)
    digest = sha256()
    step = mj.mj_step
    image = sim.hw.image

    def track_step(model, data):
        step(model, data)
        for array in (
            data.qpos,
            data.qvel,
            data.sensordata,
            data.ctrl,
            sim.hw.rpm,
            sim.air.position,
            sim.air.charge,
            sim.hw.filters.P,
        ):
            digest.update(array)

    def track_image(*args, **kwargs):
        frame = image(*args, **kwargs)
        digest.update(frame)
        return frame

    with (
        patch.object(mj, "mj_step", track_step if verify else step),
        patch.object(sim.hw, "image", track_image if verify else image),
    ):
        sim.sleep(0.6)
        start = perf_counter()
        sim.takeoff()
        sim.sleep(2)
        sim.sleep(2)
        wall = perf_counter() - start
    if not sim.flying.all():
        raise RuntimeError("Incomplete five-aircraft flight")
    print(
        "Swarm", sim.ticks, "steps", digest.hexdigest() if verify else f"{wall:.4f} s"
    )


def report(name, times, digest):
    median, p95 = np.percentile(times, [50, 95]) * 1000
    print(name, f"median {median:.4f} ms, p95 {p95:.4f} ms", digest.hexdigest())


def replay():
    sim, args = setup()
    with TemporaryDirectory() as tmp:
        path = Path(tmp)
        rec = sim.recorder = Recorder(path, sim, args, "test", "centralized", [])
        for _ in range(170):
            for i in range(5):
                sim.net.log(i, "received", detail="probe")
            sim.sleep(0.1)
        sim.recorder = None
        rec.close(sim)
        ui = SimpleNamespace(review=Playback(path))
        trace = sha256()
        for order in (range(112, 150), range(149, 111, -1)):
            times = []
            for j in order:
                start = perf_counter()
                Lab.seek(ui, j)
                times.append(perf_counter() - start)
                for frame in ui.hist:
                    trace.update(frame.q)
                    trace.update(str(frame.events[-1:]).encode())
            report("Forward seek" if order.step > 0 else "Reverse seek", times, trace)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Hash every swarm step and camera exposure instead of timing the flight",
    )
    options = parser.parse_args()
    swarm(options.verify)
    replay()
