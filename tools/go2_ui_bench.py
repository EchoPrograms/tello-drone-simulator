"""Time a live Go2 patrol with a temporary Lab profile and no guest."""

import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PySide6.QtCore import QTimer, Qt

import tello_paths

# Configure before importing Lab, which binds paths at module import.
scratch = TemporaryDirectory()
tello_paths.RUNS = Path(scratch.name)
os.environ.pop("GO2_HOST_FD", None)

import lab_ui as ui
import tello_sim
from go2_panel import Panel

stats = defaultdict(list)
start = None


def record(key, cost):
    if start is not None and time.perf_counter() - start > 2:
        stats[key].append(cost * 1000)


def wrap(cls, name):
    original = getattr(cls, name)

    def test(*args, **kwargs):
        before = time.perf_counter()
        try:
            return original(*args, **kwargs)
        finally:
            record(cls.__name__ + "." + name, time.perf_counter() - before)

    setattr(cls, name, test)


original_show = ui.Lab.show


def show(w):
    global start
    original_show(w)
    w.resize(1440, 900)
    w.mode3.setCurrentText("Follow Go2")
    w.tabs.setCurrentWidget(w.robot.tab)
    w.prefs["pacing"] = pacing
    for k, action in w.flags.items():
        action.setChecked(k in ("Actual trail", "Estimated trail", "Command path",
                                 "Identity", "Warning"))
    start = last = time.perf_counter()

    def instrument(widget, name):
        previous = None
        update = widget.setPixmap

        def display(pixmap):
            nonlocal previous
            update(pixmap)
            now = time.perf_counter()
            if previous is not None:
                record(name, now - previous)
            previous = now

        widget.setPixmap = display

    instrument(w.viewport, "Viewport interval")
    instrument(w.robot.rgb, "RGB interval")
    instrument(w.robot.lidar, "LiDAR interval")

    def pulse():
        nonlocal last
        now = time.perf_counter()
        record("heartbeat", now - last)
        last = now

    timer = QTimer(w)
    timer.setTimerType(Qt.PreciseTimer)
    timer.timeout.connect(pulse)
    timer.start(4)

    def finish():
        timer.stop()
        print("FPS", w.fps, "RTF", w.rtf)
        print("Series, samples, ms [median p90 p95 p99 max], count over 22.22 ms")
        for key, values in stats.items():
            print(key, len(values), np.round(np.percentile(values, [50, 90, 95, 99, 100]), 2),
                  sum(v > 1000 / 45 for v in values))
        w.close()

    QTimer.singleShot(900, lambda: w.engine.post("go2", "Patrol"))
    QTimer.singleShot(14200, finish)


if __name__ == "__main__":
    for cls, method in [(ui.Lab, "watch"), (ui.Lab, "draw"), (ui.Lab, "present"),
                        (Panel, "draw"), (ui.Image, "show_rgb"), (ui.view.Render, "view")]:
        wrap(cls, method)
    ui.Lab.show = show
    pacing = "Automatic" if "--automatic" in sys.argv else "Fixed"
    sys.argv = ["tello_sim", "--lab", "--go2", "Stand"]
    tello_sim.main()
