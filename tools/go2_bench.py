"""Run under the Go2 workspace environment with src and tests on PYTHONPATH."""

import time
import statistics
import cProfile
import pstats
import sys
import numpy as np
from test_go2 import setup
from go2_sensors import scan
from lab_engine import snapshot
from lab_view import Render

s, args = setup()
s.sleep(0.6)
s.dog.select(s.data, "Forward")
profile = cProfile.Profile()


def bench(name, fn, n):
    times = []
    for _ in range(n):
        t = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t) * 1000)
    print(
        name,
        "median ms",
        round(statistics.median(times), 4),
        "p95",
        round(np.percentile(times, 95), 4),
    )


bench("physics 100 ms", lambda: s.sleep(0.1), 15)
if "--profile" in sys.argv:
    profile.enable()
    s.sleep(0.6)
    profile.disable()
    pstats.Stats(profile).sort_stats("tottime").print_stats(16)
bench("contact bookkeeping", lambda: s.damage.contacts(s.model, s.data), 1000)
bench("snapshot", lambda: snapshot(s), 80)
bench("6400 rays", lambda: scan(s.model, s.data), 50)
if "--render" in sys.argv:
    frame = snapshot(s)
    r = Render(s.model, args.config)
    r.load(frame)
    from copy import copy

    bench("load fresh snapshot", lambda: r.load(copy(frame)), 50)
    r.load(frame)
    bench("repeat snapshot", lambda: r.load(frame), 50)
    flags = {"Identity", "Warning"}
    r.preview_frame(frame, [], flags, 0)
    bench("unchanged preview", lambda: r.preview_frame(frame, [], flags, 0), 1000)
    bench("view", lambda: r.view(frame), 30)
    r.close()

if "--dock" in sys.argv:
    from go2_motion import dock

    flight, _ = setup()
    flight.configure_position("realistic", flight.hfov)
    flight.sleep(0.5)
    start_sim = flight.data.time
    start_wall = time.perf_counter()
    dock(flight)
    print("dock wall s", time.perf_counter() - start_wall,
          "simulated s", flight.data.time - start_sim)
    flight.sleep(1)
    print("position after 1 s", flight.xyz[0])

if "--kernels" in sys.argv:
    from concurrent.futures import Future

    try:
        from lab_kernels import native
    except ModuleNotFoundError:  # Reuse this probe on pre-accelerator checkouts.
        native = None
    print("Native kernels", native is not None)
    # Use an independent fixture after the normal benchmarks. Neither set
    # of timings should change the starting conditions of the other.
    fixture, _ = setup()
    fixture.sleep(.25)
    fixture.flying[:] = True
    fixture.power.fill(.21)
    fixture.hw.armed.fill(0.)
    raw = np.random.default_rng(12).integers(0, 256, (240, 320), np.uint8)
    noise = Future()
    noise.set_result(np.random.default_rng(31).standard_normal(raw.shape, dtype=np.float32))
    rotation = fixture.data.xmat[1:6].reshape(5, 3, 3)
    bench("20 motor updates", fixture.hw.motor_step, 6000)
    bench("25 ToF rays", lambda: fixture.hw.ranges(rotation), 350)
    bench("sensor postprocessing with prepared noise",
          lambda: fixture.hw.image(1, raw, .1, noise), 400)
