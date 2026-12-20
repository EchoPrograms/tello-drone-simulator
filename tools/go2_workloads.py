"""Compare airframe, sensor display and replay workloads on the same machine."""

import argparse
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import mujoco as mj
import numpy as np
from test_go2 import setup

from go2_panel import Panel
from lab_engine import snapshot
from lab_playback import Playback
from lab_ui import Image, W
from lab_view import Render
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
        sim.dog.select(sim.data, "Forward")
        sim.sleep(2)
        sim.dog.select(sim.data, "Stand")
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


def sensors():
    # Exercise real Qt image widgets without starting Docker, SSH or DDS.
    app = W.QApplication.instance() or W.QApplication([])
    sim, args = setup()
    sim.sleep(0.5)
    r = Render(sim.model, args.config)
    panel = SimpleNamespace(
        lab=SimpleNamespace(tabs=W.QTabWidget(), review=None),
        tab=W.QWidget(),
        engine=SimpleNamespace(active=False),
        guest=SimpleNamespace(connected=True, video_until=1e6, frames={}, lidar=None),
        terminal=SimpleNamespace(proc=None),
        control=lambda _: None,
        running=True,
        busy=None,
        last_video=0,
        last_scan=0,
        rgb=Image(),
        lidar=Image(),
    )
    panel.lab.tabs.addTab(panel.tab, "Go2")
    for key in (
        "open_shell",
        "new_shell",
        "panel",
        "drive",
        "status",
        "run",
        "notice",
        "hits",
    ):
        setattr(panel, key, W.QLabel())
    for key in ("camera", "laser"):
        widget = W.QCheckBox()
        widget.setChecked(True)
        setattr(panel, key, widget)
    for key, value in (
        ("rate", "10"),
        ("span", "4"),
        ("density", "6400"),
        ("program", "Walk"),
    ):
        combo = W.QComboBox()
        combo.addItem(value)
        setattr(panel, key, combo)
    for widget in (panel.lidar, panel.rgb):
        widget.resize(700, 245)
    digest = sha256()
    try:
        for moving in (True, False):
            times = []
            for i in range(40):
                if moving:
                    sim.sleep(0.02)
                    frame = snapshot(sim)
                    r.load(frame)
                t = perf_counter()
                Panel.draw(panel, r, frame, i * 0.11 + 1 + (0 if moving else 5))
                times.append(perf_counter() - t)
                for tag in (b"V", b"L"):
                    digest.update(panel.guest.frames[tag])
            report("Fresh sensors" if moving else "Repeated sensors", times[1:], digest)
    finally:
        r.close()
        app.processEvents()


def replay():
    sim, args = setup()
    with TemporaryDirectory() as tmp:
        path = Path(tmp)
        rec = sim.recorder = Recorder(path, sim, args, "test", "centralized", [])
        sim.dog.mode = "Turn left"
        for _ in range(170):
            for i in range(5):
                sim.net.log(i, "received", detail="probe")
            sim.sleep(0.1)
        sim.recorder = None
        rec.close(sim)
        review = Playback(path)
        trace = sha256()
        for order in (range(112, 150), range(149, 111, -1)):
            times = []
            for j in order:
                start = perf_counter()
                review.get(j)
                history = review.history(j)
                times.append(perf_counter() - start)
                for frame in history:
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
    sensors()
