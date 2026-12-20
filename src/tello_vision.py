"""Grayscale downward camera optics and image-only M12 observations."""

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
        grid = np.indices(texture.shape, dtype=np.int16) // 100
        self.maps = {
            "Original": texture,
            "Slate": np.full_like(texture, 50),
            "Grid": ((grid.sum(0) % 2) * 10 + 53).astype(np.uint8),
        }

        self.options = options
        self.room = Room(options)
        self.gain = np.ones(5)
        self.exposure = np.ones(5)
        self.history = deque(maxlen=6)
        self.times = np.full(5, -1.0)

    def record(self, now, positions, rotations):
        self.history.appendleft((now, positions, rotations.reshape(-1, 3, 3)))

    def capture(self, i, frame, noise_job=None):
        now, positions, rotations = self.history[0]
        position = positions[i]
        view = self.K @ (rotations[i] * [1, -1, -1]).T
        dt = (
            now - self.times[i]
            if self.times[i] >= 0
            else 1 / self.options["camera_fps"]
        )
        self.times[i] = now

        # Integrate camera motion over the shutter using the current 3D render.
        # The blur warp approximates depth at floor level, not the scene itself.
        shutter = min(self.options["shutter_ms"] * 0.001, dt)
        steps = 1 if shutter == 0 else min(5, 1 + math.ceil(shutter / 0.01))
        image = frame.astype(np.float32)
        # Adjacent shutter samples often use the same two poses. Reuse
        # their projections, but interpolate and render every sample.
        projections = {}

        def projection(j):
            if j not in projections:
                _, p, r = self.history[j]
                axes = view if j == 0 else self.K @ (r[i] * [1, -1, -1]).T
                plane = np.eye(3)
                plane[:, 2] = (-p[i, 0], -p[i, 1], FLOOR - p[i, 2])
                projections[j] = axes @ plane
            return projections[j]

        if abs(position[2] - FLOOR) > .015 and steps > 1:
            inverse = np.linalg.inv(projection(0))
        else:
            steps = 1
        for age in np.linspace(0, shutter, steps)[1:]:
            offset = min(age / 0.01, len(self.history) - 1)
            j = int(offset)
            H = projection(j)
            if offset > j:
                H = H + (offset - j) * (projection(j + 1) - H)
            image += cv.warpPerspective(frame, H @ inverse, SIZE, borderMode=cv.BORDER_REPLICATE)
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
        image = cv.GaussianBlur(image, (5, 5), 0.85)
        # Meter each aircraft independently, with approximately 350 ms adaptation.
        if self.options["auto_exposure"]:
            desired = np.clip(76 / max(1, float(image.mean())), 0.4, 3.0)
            self.gain[i] += (desired - self.gain[i]) * (1 - math.exp(-dt / 0.35))
        self.exposure[i] = self.gain[i] * self.options["exposure"] / 100
        noise = (noise_job.result() if noise_job is not None else
                 self.rng.standard_normal(image.shape, dtype=np.float32))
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
        self.flow_surface = FLOOR
        self.frame = None
        self.pixels = np.empty((0, 2))
        self.matches = 0
        self.accepted = set()
        self.tracks = []
        self.state = "Ready"
        self.seen = 0
        self.fixes = 0
        self.last_fix = None
        self.candidate = None
        self.heading_delta = None

    def acquire(self, offsets):
        """Unknown yaw and position. Vote over SE(2), then fit actual dot pairs."""
        if len(offsets) < 10:
            return None
        obs = offsets[:70]
        candidates = []
        # Dot identities are unknown. For each heading, histogram all
        # possible map translations. Refine the best bins at sub-bin precision.
        for angle in np.deg2rad(np.arange(-180, 180, 5)):
            c, s = math.cos(angle), math.sin(angle)
            rotated = obs @ np.float32([[c, s], [-s, c]])
            delta = self.ref[None, :, :] - rotated[:, None, :]
            ij = np.rint(delta * 20).astype(np.int32) + 64
            codes = (ij[:, :, 0] * 128 + ij[:, :, 1]).ravel()
            votes = np.bincount(codes[(codes >= 0) & (codes < 16384)])
            if votes.size:
                best = int(votes.argmax())
                candidates.append((int(votes[best]), angle, best))
        matcher = cv.BFMatcher(cv.NORM_L2, crossCheck=True)
        for votes, angle, code in sorted(candidates, reverse=True)[:8]:
            if votes < 6:
                break
            c, s = math.cos(angle), math.sin(angle)
            guess = (
                obs @ np.float32([[c, s], [-s, c]])
                + (np.array(divmod(code, 128)) - 64) / 20
            )
            pairs = [
                p
                for p in matcher.match(np.float32(guess), self.ref)
                if p.distance < 0.054
            ]
            if len(pairs) < 9:
                continue
            src = obs[[p.queryIdx for p in pairs]]
            dst = self.ref[[p.trainIdx for p in pairs]]
            fit, mask = cv.estimateAffinePartial2D(
                src, dst, method=cv.RANSAC, ransacReprojThreshold=0.012
            )
            if (
                fit is None
                or not 0.92 < math.hypot(*fit[0, :2]) < 1.08
                or int(mask.sum()) < max(9, 0.57 * len(obs))
                or abs(fit[:, 2]).max() > 1.55
            ):
                continue
            yaw = math.atan2(fit[1, 0], fit[0, 0])
            xy = fit[:, 2]
            prev = self.candidate
            self.candidate = (xy, yaw, self.seen)
            if (
                prev is None
                or self.seen - prev[2] > 3
                or np.linalg.norm(prev[0] - xy) > 0.16
                or math.cos(yaw - prev[1]) < 0.997
            ):
                return None
            self.heading_delta = yaw
            self.accepted = {p.queryIdx for p, ok in zip(pairs, mask.ravel()) if ok}
            self.matches = int(mask.sum())
            return xy
        return None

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
        self.heading_delta=math.atan2(fit[1,0],fit[0,0])
        return fit[:, 2]

    def refine_patch(self, image, transform, estimate, texture):
        # At low altitude fewer than seven complete dots may fit. Rectify a
        # small square of actual pixels and search near the last tracked pose.
        ppm = len(texture) / 3
        radius, search = 31, 36
        center = np.array([radius, radius])
        scale = np.array([ppm, -ppm])
        H = np.diag([*scale, 1.0]) @ transform
        H[:2] += center[:, None] * H[2]
        patch = cv.warpPerspective(image, H, (2 * radius + 1,) * 2)
        if np.std(patch) < 23:
            return None
        origin = np.rint(estimate[:2] * scale + (len(texture) - 1) / 2).astype(int)
        x, y = origin
        a = radius + search
        if min(x, y) < a or max(x, y) + a >= len(texture):
            return None
        region = texture[y - a : y + a + 1, x - a : x + a + 1]
        scores = cv.matchTemplate(region, patch, cv.TM_CCOEFF_NORMED)
        _, peak, _, point = cv.minMaxLoc(scores)
        if peak < 0.62:
            return None
        px, py = point
        scores[max(0, py - 8) : py + 9, max(0, px - 8) : px + 9] = 0
        if scores.max() > peak - 0.08:
            return None
        return (origin + point - search - (len(texture) - 1) / 2) / scale

    def observe(
        self,
        image,
        height,
        attitude,
        enabled,
        dt,
        velocity=None,
        prior=None,
        texture=None,
        acquiring=False,
    ):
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
        # Optical flow can be dominated by a raised landing surface.
        # Keep the M12 transform on the floor even when the flow plane changes.
        flow_plane = transform
        if self.flow_surface != FLOOR:
            flow_plane = transform.copy()
            flow_plane[:2] += (self.flow_surface - FLOOR) * rays[:2]
        if self.prev is not None:
            old, features, plane = self.prev
            # At 30 cm, a single frame of motion can exceed the LK search window.
            # Predict feature displacement from the IMU and the two ground planes.
            seed = None
            if velocity is not None and height > 0.19:
                expected = project(features, plane) - velocity[:2] * dt
                seed = np.float32(project(expected, np.linalg.inv(flow_plane))).reshape(
                    -1, 1, 2
                )
            tracked, ok, error = cv.calcOpticalFlowPyrLK(
                old,
                image,
                features,
                seed,
                winSize=(15, 15),
                maxLevel=2,
                flags=cv.OPTFLOW_USE_INITIAL_FLOW if seed is not None else 0,
            )
            mask = (ok.ravel() > 0) & (error.ravel() < 18)
            if mask.sum() >= 5:
                self.tracks = list(zip(features[mask, 0], tracked[mask, 0]))
                delta = project(features[mask], plane) - project(
                    tracked[mask], flow_plane
                )
                flow = np.median(delta, axis=0) / dt
                if np.linalg.norm(flow) > 2 or (
                    velocity is not None and np.linalg.norm(flow - velocity[:2]) > 0.35
                ):
                    flow = None
        features = cv.goodFeaturesToTrack(image, 42, 0.06, 9)
        self.prev = (
            (image, features, flow_plane)
            if features is not None and height > 0.19
            else None
        )
        fix = None
        # The published height band describes typical performance. Let the
        # visible pattern and the geometric fit decide whether to accept a fix.
        if enabled and height + mount[2] > FLOOR and len(self.pixels) >= 7:
            depths = self.pixels @ rays[2, :2] + rays[2, 2]
            if np.all(depths < -1e-4):
                offsets = project(self.pixels, transform)
                if acquiring:
                    if 0.4 < height and attitude[2, 2] > 0.85:
                        fix = self.acquire(offsets)
                else:
                    fix = self.localize(offsets)
        if (
            fix is None
            and enabled
            and prior is not None
            and texture is not None
            and 0.23 < height < 0.55
            and attitude[2, 2] > 0.9
        ):
            fix = self.refine_patch(image, transform, prior, texture)
        if fix is not None:
            self.fixes += 1
            self.last_fix = fix
        self.state = (
            "M12"
            if fix is not None
            else "Searching"
            if acquiring
            else "Flow"
            if flow is not None
            else "IMU"
        )
        return fix, flow
