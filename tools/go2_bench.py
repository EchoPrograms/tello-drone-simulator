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
