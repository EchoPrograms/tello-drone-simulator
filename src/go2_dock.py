"""Single-aircraft landing exercise for the stationary MuJoCo Go2 parking bay."""

from functools import lru_cache

import cv2 as cv
import numpy as np

from tello_paths import ROOT
from tello_vision import AXES, FLOOR, MOUNT

# M12 survey waypoint. The landing point must be measured in the image.
DECK_HEIGHT = 0.345  # Nominal height of the standing model in metres.
SURVEY = np.array([-0.90, 1.31, 1.42])


@lru_cache(maxsize=1)
def reference():
    tile = cv.imread(str(ROOT / "assets/parked-go2.png"), cv.IMREAD_GRAYSCALE)
    if tile is None:
        raise ValueError("Missing parked Go2 calibration image")
    return tile


def inspect_bay(frame, attitude, height, intrinsics):
    """Compare a level view of the bay with the standing simulator mesh."""
    if frame is None or height < 0.78 or attitude[2, 2] < 0.97:
        return None
    # Rectify at the standing deck plane. The calibration tile is 200 px/m,
    # forward along mat X. This intentionally only accepts a parked stance.
    mount = attitude @ MOUNT
    rays = attitude @ AXES @ np.linalg.inv(intrinsics)
    plane = (DECK_HEIGHT - height - mount[2]) * rays
    plane[:2] += mount[:2, None] * rays[2]
    plane[2] = rays[2]
    to_tile = np.array([[0, -200, 120], [-200, 0, 120], [0, 0, 1]]) @ plane
    view = cv.warpPerspective(frame, to_tile, (240, 240))
    tile = reference()
    h, w = tile.shape
    score = cv.matchTemplate(view, tile, cv.TM_CCOEFF_NORMED)
    _, quality, _, (u, v) = cv.minMaxLoc(score)
    if quality < 0.65:
        return None
    return np.array([120 - v - h / 2, 120 - u - w / 2]) / 200


def dock(sim):
    try:
        _run(sim)
    finally:
        sim.trackers[0].flow_surface = FLOOR


def _run(sim):
    if sim.flying.any() or not sim.radio.link[0]:
        raise ValueError("Docking requires grounded aircraft and drone 1 connected")
    if sim.position_mode != "realistic" or sim.mat != "Original":
        raise ValueError("Camera docking needs Realistic position and the Original mat")
    if sim.dog is None or sim.dog.mode != "Stand":
        raise ValueError("Select Stand before starting the camera dock")
    sim.start_keepalive()
    enable = sim.net.submit(0, "mon")
    sim.wait_network()
    if enable.result != "ok":
        raise ValueError("Dock could not enable M12 recognition")
    sim.phase = "Dock / takeoff"
    sim.takeoff(1)
    air = sim.air
    sim.speed[0] = 0.7
    previous = None
    fixes = []
    point = None
    last_seen = -100
    last_frame = 0
    for step in range(450):
        sim.sleep(0.05)
        if (
            sim.position_mode != "realistic"
            or sim.mat != "Original"
            or sim.dog.mode != "Stand"
            or not sim.radio.link[0]
            or sim.radio.descending[0]
            or not sim.flying[0]
        ):
            raise ValueError("Dock interrupted")
        if not sim.mapped[0]:
            if step >= 60:
                raise ValueError("Dock needs an M12 fix")
            continue
        position = air.position[0]
        if point is None:
            sim.phase = "Dock / survey bay"
            sim.target[0] = SURVEY
            if np.linalg.norm(position - SURVEY) > 0.075 or not sim.locked(0):
                continue
        frame = sim.trackers[0].frame
        if frame is not previous:
            previous = frame
            last_frame = step
            offset = inspect_bay(frame, air.rotation[0], position[2], sim.camera.K)
            if offset is None and point is None:
                fixes.clear()
            if offset is not None:
                reading = position[:2] + offset
                if point is None:
                    fixes.append(reading)
                    if len(fixes) >= 4:
                        candidate = np.median(fixes[-4:], axis=0)
                        if (
                            np.max(np.linalg.norm(fixes[-4:] - candidate, axis=1))
                            < 0.035
                            and np.linalg.norm(candidate - SURVEY[:2]) < 0.40
                        ):
                            point = candidate
                            last_seen = step
                            sim.net.log(0, "Dock bay confirmed")
                elif np.linalg.norm(reading - point) < 0.06:
                    point = 0.5 * point + 0.5 * reading
                    last_seen = step
        if point is None:
            continue
        if position[2] < 0.88 and 0 <= air.range_cm[0] < 60:
            sim.trackers[0].flow_surface = DECK_HEIGHT
        delta = point - position[:2]
        if step - last_frame > 15 or (position[2] > 0.86 and step - last_seen > 15):
            raise ValueError("Dock lost visual confirmation")
        # Limit the vertical demand separately so the onboard speed limiter
        # leaves room to counter drift while settling onto the narrow trunk.
        centered = np.linalg.norm(delta) < 0.04
        sim.phase = "Dock / settle" if centered else "Dock / center"
        sim.target[0, :2] = position[:2] + 1.6 * delta
        sim.target[0, 2] = max(0.435, position[2] - 0.115) if centered else position[2]
        if centered and position[2] < 0.60 and 0 <= air.range_cm[0] < 22:
            sim.land()
            # A bounce or slide can finish on the floor after motor shutdown.
            heights = []
            for _ in range(10):
                sim.sleep(0.1)
                heights.append(air.barometer[0])
            if not 0.25 < np.median(heights[-5:]) < 0.53 or sim.radio.reason[0]:
                raise ValueError("Dock landing unconfirmed")
            sim.notice = sim.phase = "Drone 1 landed / estimated dock"
            return
    raise ValueError("Dock timed out / check parked Go2 and camera")
