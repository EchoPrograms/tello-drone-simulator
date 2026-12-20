"""Run with the bundled Python and build/linux/src:tests on PYTHONPATH (requires OpenGL).

Compare the same solver manifold with Python and accelerated contact handling.
For model changes, time matching sequences with a full XML/GL rebuild versus
incremental edits and resident assets. Does not measure overall flight FPS.
"""
from contextlib import redirect_stdout
from io import StringIO
from time import perf_counter
from unittest.mock import patch

import mujoco as mj
import numpy as np

import lab_kernels
from lab_engine import snapshot
from lab_view import Render
from tello_fracture import fracture
from tello_sim import scene
from test_fracture import setup


def report(label, slow, fast):
    a, b = np.median(slow), np.median(fast)
    print(f"{label:25s}  {a:8.3f} → {b:8.3f} ms   {a/b:5.1f}x   optimized max {max(fast):.3f} ms")


def manifold():
    sim, _ = setup()
    sim.sleep(.2)
    sim.xyz[:,2] = 1
    sim.xyz[:,:2] = [[0,0],[.12,0],[0,.12],[-.12,0],[0,-.12]]
    mj.mj_forward(sim.model, sim.data)
    print(f"Five-aircraft stress fixture, {sim.data.ncon} solver contacts")
    samples = []
    for backend in (None, lab_kernels.native):
        times = []
        with patch.object(lab_kernels, "native", backend):
            for _ in range(7):
                start = perf_counter()
                for _ in range(60):
                    sim.damage.contacts(sim.model, sim.data)
                times.append((perf_counter()-start)*1000/60)
        samples.append(times)
    report("Contact processing", *samples)


def splits(full):
    sim, _ = setup()
    sim.sleep(.2)
    view = Render(sim.model, sim.config)
    view.load(snapshot(sim))
    times = []
    if full:
        sim.templates[0].compile = lambda order: scene(sim.starts, sim.config, order)
    try:
        for i in range(10):
            with redirect_stdout(StringIO()):
                start = perf_counter()
                fracture(sim, {i: (np.array([1.,0.,0.]), .003, 24.)})
                split = perf_counter()
                if full:
                    view.close()
                    view = Render(sim.model, sim.config)
                else:
                    view.rebind(sim.model)
                view.load(snapshot(sim))
                end = perf_counter()
            times.append([split-start, end-split, end-start])
    finally:
        view.close()
    return np.asarray(times).T*1000


if __name__ == "__main__":
    manifold()
    old, new = splits(True), splits(False)
    for label, before, after in zip(("Model split", "Graphics rebind", "Combined break"), old, new):
        report(label, before, after)
