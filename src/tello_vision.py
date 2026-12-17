"""Planar downward camera renderer and image-only M12 observations."""

import math
from collections import deque
from tello_lighting import Room
from functools import lru_cache

import cv2 as cv
import numpy as np

cv.setNumThreads(1)
SIZE = (320, 240)
DEFAULT_HFOV = 70.0  # Estimate. The published 82.6 degrees is for the FRONT camera.
FRONT_VFOV = math.degrees(
    2 * math.atan(math.tan(math.radians(82.6 / 2)) * 9 / math.hypot(16, 9))
)
MOUNT = np.array([-0.022, 0.0065, -0.014])
# Camera frame is right, down, forward. Body frame is nose, left, up.
AXES = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
FLOOR = 0.002


def vfov(hfov):
    return math.degrees(2 * math.atan(0.75 * math.tan(math.radians(hfov / 2))))


def intrinsics(hfov):
    f = 160 / math.tan(math.radians(hfov / 2))
    return np.array([[f, 0, 159.5], [0, f, 119.5], [0, 0, 1.0]])


def threshold(image):
    return cv.threshold(image, 85, 255, cv.THRESH_BINARY)[1]


def dots(image):
    # Reject the decorative lines, clipped circles and merged blobs.
    mask = threshold(image)
    contours, _ = cv.findContours(mask, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)
    points = []
    h, w = image.shape
    for contour in contours:
        x, y, dx, dy = cv.boundingRect(contour)
        if (
            x * y == 0
            or x + dx >= w
            or y + dy >= h
            or min(dx, dy) < 4
            or max(dx, dy) > 1.65 * min(dx, dy)
        ):
            continue
        area = cv.contourArea(contour)
        if area < 9 or 4 * math.pi * area < 0.67 * cv.arcLength(contour, True) ** 2:
            continue
        m = cv.moments(contour)
        points.append((m["m10"] / area, m["m01"] / area))
    return np.asarray(points, np.float32).reshape(-1, 2)


@lru_cache(maxsize=1)
def artwork(png):
    texture = cv.imdecode(np.frombuffer(png, np.uint8), cv.IMREAD_GRAYSCALE)
    size = 1200
    texture = cv.resize(texture, (size, size), interpolation=cv.INTER_AREA)
    # Extract the landmark catalogue once from the actual printed artwork.
    ref = (dots(texture) - ((size - 1) / 2)) * np.array(
        [3 / size, -3 / size], np.float32
    )
    return texture, ref


class Camera:
    """Only the image generator receives camera extrinsics from the world."""

    def __init__(self, texture, hfov, rng, options):
        self.K = intrinsics(hfov)
        self.rng = rng
        side = len(texture)
        self.to_plane = np.array(
            [
                [3 / side, 0, -1.5 + 1.5 / side],
                [0, -3 / side, 1.5 - 1.5 / side],
                [0, 0, 1],
            ]
        )
        grid = np.indices(texture.shape, dtype=np.int16) // 100
        self.maps = {
            "Original": texture,
            "Slate": np.full_like(texture, 50),
            "Grid": ((grid.sum(0) % 2) * 10 + 53).astype(np.uint8),
        }

        self.options = options
        self.room = Room(options)
        self.lit = {
            key: self.room.illuminate(value) for key, value in self.maps.items()
        }
        self.gain = np.ones(5)
        self.exposure = np.ones(5)
        self.history = deque(maxlen=6)
        self.times = np.full(5, -1.0)

    def record(self, now, positions, rotations):
        self.history.appendleft((now, positions, rotations.reshape(-1, 3, 3)))

    def capture(self, i, mat, others):
        now, positions, rotations = self.history[0]
        position = positions[i]
        view = self.K @ (rotations[i] * [1, -1, -1]).T
        dt = (
            now - self.times[i]
            if self.times[i] >= 0
            else 1 / self.options["camera_fps"]
        )
        self.times[i] = now

        # Integrate recent projected images over the exposure, including yaw,
        # roll, translation and altitude changes. Avoid blending entire frames.
        shutter = min(self.options["shutter_ms"] * 0.001, dt)
        steps = 1 if shutter == 0 else min(5, 1 + math.ceil(shutter / 0.01))
        image = np.zeros((SIZE[1], SIZE[0]), np.float32)
        for age in np.linspace(0, shutter, steps):
            offset = min(age / 0.01, len(self.history) - 1)
            j = int(offset)

            def projection(sample):
                _, p, r = sample
                axes = self.K @ (r[i] * [1, -1, -1]).T
                return axes @ np.column_stack(
                    (np.eye(3)[:, :2], np.array([0, 0, FLOOR]) - p[i])
                )

            H = projection(self.history[j])
            if j + 1 < len(self.history):
                H += (offset - j) * (projection(self.history[j + 1]) - H)
            image += cv.warpPerspective(
                self.lit[mat], H @ self.to_plane, SIZE, borderValue=30
            )
        image /= steps
        # A broad reflection from the virtual ceiling light moves across the
        # sensor as the viewing direction changes. The source is mirrored in
        # the mat plane, with the maximum contribution limited by its finish.
        if self.room.overhead and self.options["glare"]:
            lamp = np.array([-0.45, 0.4, -3.2])
            u, v, depth = view @ (lamp - position)
            if depth > 0.2:
                cx, cy = u / depth, v / depth
                if -100 < cx < 420 and -100 < cy < 340:
                    sx = np.exp(-(((np.arange(320, dtype=np.float32) - cx) / 42) ** 2))
                    sy = np.exp(-(((np.arange(240, dtype=np.float32) - cy) / 19) ** 2))
                    image += np.outer(sy, sx) * (
                        self.room.overhead * self.options["glare"] * 1.35
                    )
        for delta in others - position:
            u, v, z = view @ delta
            if z > 0.03:
                cv.circle(
                    image,
                    (round(u / z), round(v / z)),
                    round(0.067 * self.K[0, 0] / z),
                    28,
                    -1,
                )
        image = cv.GaussianBlur(image, (5, 5), 0.85)
        # Meter each aircraft independently, with approximately 350 ms adaptation.
        if self.options["auto_exposure"]:
            desired = np.clip(76 / max(1, float(image.mean())), 0.4, 3.0)
            self.gain[i] += (desired - self.gain[i]) * (1 - math.exp(-dt / 0.35))
        self.exposure[i] = self.gain[i] * self.options["exposure"] / 100
        noise = self.rng.standard_normal(image.shape, dtype=np.float32)
        return cv.add(
            image * self.exposure[i],
            noise * 3 * math.sqrt(self.exposure[i]),
            dtype=cv.CV_8U,
        ), dt


class Tracker:
    """Input is a gray image, estimated attitude and measured height. No pose input."""

    def __init__(self, ref, hfov):
        self.ref = ref
        self.inv = np.linalg.inv(intrinsics(hfov))
        self.prev = None
        self.frame = None
        self.pixels = np.empty((0, 2))
        self.matches = 0
        self.accepted = set()
        self.tracks = []
        self.state = "Ready"
        self.seen = 0
        self.fixes = 0
        self.last_fix = None

    def localize(self, offsets):
        # Every detected dot votes for possible aircraft translations. No seed pose.
        obs = offsets[:100]
        deltas = self.ref[None, :, :] - obs[:, None, :]
        cells = np.rint(deltas * 32).astype(np.int32) + 128
        valid = (cells.min(2) >= 0) & (cells.max(2) < 256)
        votes = np.bincount(
            (cells[:, :, 0] * 256 + cells[:, :, 1])[valid], minlength=65536
        )
        best = votes.argmax()
        if votes[best] < 5:
            return None
        center = (np.array(divmod(int(best), 256)) - 128) / 32
        predicted = np.float32(offsets + center)
        pairs = cv.BFMatcher(cv.NORM_L2, crossCheck=True).match(predicted, self.ref)
        pairs = [p for p in pairs if p.distance < 0.039]
        if len(pairs) < 7:
            return None
        src = offsets[[p.queryIdx for p in pairs]]
        dst = self.ref[[p.trainIdx for p in pairs]]
        fit, inliers = cv.estimateAffinePartial2D(
            src, dst, method=cv.RANSAC, ransacReprojThreshold=0.011
        )
        if (
            fit is None
            or not 0.93 < math.hypot(*fit[0, :2]) < 1.07
            or abs(fit[1, 0]) > 0.08
        ):
            return None
        count = int(inliers.sum())
        if count < max(7, 0.42 * len(offsets)) or abs(fit[:, 2]).max() > 1.4:
            return None
        self.accepted = {p.queryIdx for p, ok in zip(pairs, inliers.ravel()) if ok}
        self.matches = count
        return fit[:, 2]

    def observe(self, image, height, attitude, enabled, dt, velocity=None):
        self.frame = image
        self.matches = 0
        self.accepted = set()
        self.tracks = []
        self.seen += 1
        self.pixels = dots(image)
        # Intersect image rays with the map plane relative to the body origin.
        mount = attitude @ MOUNT
        rays = attitude @ AXES @ self.inv
        transform = -(height + mount[2] - FLOOR) * rays
        transform[:2] += mount[:2, None] * rays[2]
        transform[2] = rays[2]

        def project(points, matrix):
            return cv.perspectiveTransform(points.reshape(-1, 1, 2), matrix).reshape(
                -1, 2
            )

        flow = None
        if self.prev is not None:
            old, features, plane = self.prev
            # At 30 cm, a single frame of motion can exceed the LK search window.
            # Predict feature displacement from the IMU and the two ground planes.
            seed = None
            if velocity is not None and height > .19:
                expected = project(features, plane) - velocity[:2] * dt
                seed = np.float32(project(expected, np.linalg.inv(transform))).reshape(-1,1,2)
            tracked, ok, error = cv.calcOpticalFlowPyrLK(
                old, image, features, seed, winSize=(15, 15), maxLevel=2,
                flags=cv.OPTFLOW_USE_INITIAL_FLOW if seed is not None else 0
            )
            mask = (ok.ravel() > 0) & (error.ravel() < 18)
            if mask.sum() >= 5:
                self.tracks = list(zip(features[mask, 0], tracked[mask, 0]))
                delta = project(features[mask], plane) - project(
                    tracked[mask], transform
                )
                flow = np.median(delta, axis=0) / dt
                if np.linalg.norm(flow) > 2 or (
                    velocity is not None and np.linalg.norm(flow-velocity[:2]) > .35
                ):
                    flow = None
        features = cv.goodFeaturesToTrack(image, 42, 0.06, 9)
        self.prev = (
            (image, features, transform)
            if features is not None and height > 0.19
            else None
        )
        fix = None
        # The published height band describes typical performance. Let the
        # visible pattern and the geometric fit decide whether to accept a fix.
        if enabled and height + mount[2] > FLOOR and len(self.pixels) >= 7:
            depths = self.pixels @ rays[2, :2] + rays[2, 2]
            if np.all(depths < -1e-4):
                fix = self.localize(project(self.pixels, transform))
        if fix is not None:
            self.fixes += 1
            self.last_fix = fix
        self.state = "M12" if fix is not None else "Flow" if flow is not None else "IMU"
        return fix, flow
