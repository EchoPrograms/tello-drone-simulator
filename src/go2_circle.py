"""A MuJoCo-only stunt with a virtual concentric square in the down-camera feed."""

import math
from itertools import permutations

import cv2 as cv
import numpy as np

import tello_vision as vision


def marker(image):
    """Read the virtual symbol, rejecting flat blobs and ordinary mat dots."""
    _, mask = cv.threshold(image, 154, 255, cv.THRESH_BINARY)
    contours, tree = cv.findContours(mask, cv.RETR_TREE, cv.CHAIN_APPROX_SIMPLE)
    if tree is None:
        return None
    for i, (_, _, hole, _) in enumerate(tree[0]):
        if hole < 0 or tree[0, hole, 2] < 0:
            continue
        poly = contours[i]
        area = cv.contourArea(poly)
        if (
            area < 100
            or len(cv.approxPolyDP(poly, 0.055 * cv.arcLength(poly, True), True)) != 4
        ):
            continue
        center = contours[tree[0, hole, 2]]
        if not 0.03 < cv.contourArea(center) / area < 0.25:
            continue
        return cv.minAreaRect(poly)[0]


class Show:
    def __init__(self):
        self.samples = []
        self.center = None
        self.last = -math.inf
        self.issued = np.full(5, -1.0)

    def observe(self, sim, i, image, pos, attitude, stamp):
        if pos[2] < 0.65:
            return
        pixel = marker(image)
        if pixel is None:
            return
        # Exposure-time estimate in the simulator's mat coordinate system.
        origin = pos + attitude @ vision.MOUNT
        ray = attitude @ vision.AXES @ np.linalg.solve(sim.camera.K, [*pixel, 1.0])
        if ray[2] >= -0.5:
            return
        xy = origin[:2] + ray[:2] * ((0.36 - origin[2]) / ray[2])
        sim.net.send(i, "circle-sighting", (stamp, *xy.tolist()))

    def receive(self, i, now, packet):
        stamp, x, y = packet
        if now - stamp > 0.6:
            return
        self.samples = [s for s in self.samples if now - s[0] < 0.65]
        self.samples.append((stamp, x, y))
        if len(self.samples) >= 3:
            pts = np.asarray(self.samples)[:, 1:]
            middle = np.median(pts, axis=0)
            if (np.linalg.norm(pts - middle, axis=1) < 0.18).sum() >= 3:
                self.center = middle
                self.last = now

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
        sim.phase = "Circle flyby / finding visual marker"
        sim.target[:, 2] = 1.68
        start = sim.data.time
        while (
            sim.data.time - show.last > 0.6
            or not sim.mapped.all()
            or sim.data.time - start < 2
        ):
            if sim.data.time - start > 10 or not sim.flying.all():
                raise ValueError(
                    "No shared visual lock. Check the mat and downward cameras."
                )
            sim.sleep(0.05)
        sim.net.log(0, "visual lock", detail=show.center.round(2).tolist())
        # Select slots that minimize the total squared staging distance.
        home = sim.air.position[:, :2].copy()
        offsets = ring(0.0)
        slots = min(
            permutations(range(5)),
            key=lambda p: np.linalg.norm(home - show.center - offsets[list(p)]),
        )
        start = sim.data.time
        while sim.data.time - start < 5.0:
            if sim.data.time - show.last > 1.5:
                raise ValueError("Visual lock lost while forming ring")
            sim.phase = "Circle flyby / forming ring"
            for i in range(5):
                show.cue(sim, i, show.center + offsets[slots[i]], 1.65 + 0.12 * i)
            sim.sleep(0.05)
        start = sim.data.time
        turn = 10.0
        # Vertical wave around the perimeter, one aircraft at a time.
        # Keep the centre clear and blend into the return to launch positions.
        period = 3.0
        previous = -1
        while sim.data.time - start < turn + 5 * period:
            if sim.data.time - show.last > 1.5:
                raise ValueError("Visual lock lost during orbit")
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
                show.cue(sim, i, show.center + offsets[slots[i]], height)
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
