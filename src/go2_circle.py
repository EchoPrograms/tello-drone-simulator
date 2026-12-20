"""A MuJoCo-only aerial display around a fixed M12 waypoint."""

import math
from itertools import permutations

import numpy as np


# A choreography waypoint in metres, independent of the Go2's pose.
CENTER = np.array([-1.0, 1.25])


class Show:
    def __init__(self):
        self.issued = np.full(5, -1.0)

    def stage(self, sim, i, data):
        stamp, x, y, z = data
        if stamp > self.issued[i] and not sim.radio.descending[i]:
            self.issued[i] = stamp
            sim.target[i] = x, y, z

    def cue(self, sim, i, point, height):
        sim.net.send(i, "circle-stage", (sim.data.time, *point.tolist(), height))


def ring(angle):
    theta = angle + np.arange(5) * math.tau / 5
    return 0.55 * np.column_stack((np.cos(theta), np.sin(theta)))


def demo(sim):
    if not sim.dog or not sim.hw:
        raise ValueError("Circle flyby requires the offline Go2 scene")
    if sim.mat != "Original":
        raise ValueError("Select Original for the shared M12 camera frame")
    if not sim.radio.link.all() or sim.radio.descending.any():
        raise ValueError("Circle flyby requires five available drones")
    sim.start_keepalive()
    sim.pad = True
    sim.fleet(5)
    sim.circle = show = Show()
    try:
        sim.takeoff()
        sim.speed.fill(0.85)
        sim.phase = "Circle flyby / locating mat"
        sim.target[:, 2] = 1.68
        start = sim.data.time
        while not sim.mapped.all() or sim.data.time - start < 2:
            if sim.data.time - start > 10 or not sim.flying.all():
                raise ValueError(
                    "Could not localize all five drones on the Original mat."
                )
            sim.sleep(0.05)
        # Select slots that minimize the total squared staging distance.
        home = sim.air.position[:, :2].copy()
        offsets = ring(0.0)
        slots = min(
            permutations(range(5)),
            key=lambda p: np.linalg.norm(home - CENTER - offsets[list(p)]),
        )
        start = sim.data.time
        while sim.data.time - start < 5.0:
            sim.phase = "Circle flyby / forming ring"
            for i in range(5):
                show.cue(sim, i, CENTER + offsets[slots[i]], 1.65 + 0.12 * i)
            sim.sleep(0.05)
        start = sim.data.time
        turn = 10.0
        # Vertical wave around the perimeter, one aircraft at a time.
        # Keep the centre clear and blend into the return to launch positions.
        period = 3.0
        previous = -1
        while sim.data.time - start < turn + 5 * period:
            t = sim.data.time - start
            active = int((t - turn) // period) if t >= turn else -1
            if active != previous:
                sim.net.log(active, "swoop")
                previous = active
            sim.phase = (
                "Circle flyby / orbit"
                if active < 0
                else f"Circle flyby / swoop {active + 1} of 5"
            )
            angle = math.tau * (t / turn if active < 0 else (t - turn) / (5 * period))
            offsets = ring(angle)
            for i in range(5):
                height = 1.8
                if i == active:
                    height -= 0.65 * math.sin(math.pi * (t - turn) / period) ** 2
                show.cue(sim, i, CENTER + offsets[slots[i]], height)
            sim.sleep(0.05)
        sim.phase = "Circle flyby / return"
        start = sim.data.time
        while sim.data.time - start < 6.0:
            for i in range(5):
                show.cue(sim, i, home[i], 1.65 + 0.12 * i)
            sim.sleep(0.05)
        sim.notice = "Circle flyby complete"
    finally:
        sim.circle = None
