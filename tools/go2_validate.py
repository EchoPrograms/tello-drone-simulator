"""Run under tools/go2-python on both revisions with the same SDK, data and GPU."""

from copy import copy
from hashlib import sha256
from time import perf_counter_ns
from types import SimpleNamespace

import mujoco as mj
import numpy as np
from test_go2 import setup

from go2_motion import dock
from go2_sensors import scan
from lab_engine import snapshot
from lab_ui import Image, Lab, W
from lab_view import Render, overlay


def bench(name, fn, n=35):
    fn()
    times = []
    for _ in range(n):
        start = perf_counter_ns()
        fn()
        times.append(perf_counter_ns() - start)
    print(name, "median ms", round(np.median(times) / 1e6, 5))


def compare_dock():
    sim, _ = setup()
    sim.configure_position("realistic", sim.hfov)
    digest = sha256()
    step = mj.mj_step

    def checked(model, data):
        step(model, data)
        for value in (
            data.qpos,
            data.qvel,
            data.sensordata,
            data.ctrl,
            sim.hw.rpm,
            sim.air.position,
            sim.air.charge,
            sim.hw.filters.P,
        ):
            digest.update(value)

    try:
        mj.mj_step = checked
        sim.sleep(0.5)
        dock(sim)
        sim.sleep(1)
    finally:
        mj.mj_step = step
    print("dock", sim.ticks, digest.hexdigest())


def compare_motion():
    sim, args = setup()
    trace = sha256()
    sim.sleep(0.6)
    for mode, duration in [
        ("Handstand", 2.6),
        ("Forward", 1.5),
        ("Stand", 0.5),
        ("Jump", 1.7),
    ]:
        sim.dog.select(sim.data, mode)
        for _ in range(round(duration / 0.002)):
            sim.sleep(0.002)
            for field in ["qpos", "qvel", "ctrl", "sensordata"]:
                trace.update(getattr(sim.data, field))
    print("physics", trace.hexdigest())
    frame = snapshot(sim)
    renderer = Render(sim.model, args.config)
    try:
        compare_view(frame, renderer)
    finally:
        renderer.close()


def compare_view(frame, renderer):
    renderer.load(frame)
    print("lidar", sha256(scan(frame.model, renderer.data)).hexdigest())
    img, project = renderer.view(frame)
    history = []
    # Full trail buffer with synthetic gaps and step changes in the targets.
    for j in range(150):
        h = copy(frame)
        h.mapped = np.full(5, True)
        h.mapped[j % 5] = j % 12 != 0
        h.pos = frame.pos + [j * 0.002, j * 0.001, np.sin(j * 0.03) * 0.5]
        h.est = h.pos + [0.02, 0.02, 0.1]
        h.target = frame.pos + [0.3 * (j // 25), 0, 1]
        history.append(h)
    flags = {"Actual trail", "Estimated trail", "Command path", "Identity"}

    def draw():
        return overlay(img.copy(), frame, project, history, flags, 0)

    print("rgb", sha256(img).hexdigest())
    print("overlay", sha256(draw()).hexdigest())
    bench("overlay", draw)
    bench("render load", lambda: renderer.load(copy(frame)), 150)
    bench("fresh", lambda: renderer.view(frame))
    ui = SimpleNamespace(
        prefs={"light_background": False},
        renderer=renderer,
        hist=history,
        engine=SimpleNamespace(index=0),
    )
    bench("map", lambda: Lab.map(ui, frame, flags))
    app = W.QApplication.instance() or W.QApplication([])
    widget = Image()
    widget.resize(1400, 800)
    img.flags.writeable = False
    bench("paused Qt", lambda: widget.show_rgb(img))
    bench("new Qt", lambda: widget.show_rgb(img.copy()))

    def present():
        next_frame = copy(frame)
        renderer.load(next_frame)
        pixels, _ = renderer.preview_frame(next_frame, history, flags, 0)
        widget.show_rgb(pixels)

    bench("full trail frame to Qt pixmap", present)
    widget.close()
    app.processEvents()


if __name__ == "__main__":
    compare_motion()
    compare_dock()
