"""Optional indoor plant and transducers. Parameters are illustrative."""

from concurrent.futures import ThreadPoolExecutor
from copy import copy
from functools import lru_cache
import time
import cv2 as cv
import numpy as np
import mujoco as mj
import lab_kernels
from lab_config import obstacles
from lab_filter import Filter
from tello_dynamics import MASS, TOF_GROUPS

POOL = ThreadPoolExecutor(max_workers=3, thread_name_prefix="pad")


def observe(tr, frame, dt, R, pos, vel, enabled, recent, texture, unknown):
    start = time.perf_counter()
    if dt > 0.3:
        tr.prev = None
    fix, flow = tr.observe(
        frame, pos[2], R, enabled, dt, vel, pos if recent else None, texture, unknown
    )
    return tr, fix, flow, (time.perf_counter() - start) * 1000


@lru_cache(maxsize=16)
def _motor_response(dt, lag_bytes):
    # Include measured lag values in the key for trial changes and restores.
    lag = np.frombuffer(lag_bytes, dtype=np.float64).reshape(5, 4)
    return 1 - np.exp(-dt / lag), 1 - np.exp(-dt / (0.63 * lag))


@lru_cache(maxsize=8)
def _optics(focal, rolling_ms):
    # Only the camera calibration is fixed. Recompute motion and noise for
    # every exposure, including frames of a stationary aircraft.
    y, x = np.mgrid[:240, :320].astype(np.float32)
    x -= 160
    y -= 120
    r = (x * x + y * y) / 40000
    scale = 1 + 0.012 * r + (1 - focal)
    time = y[:, :1] * rolling_ms / 240000
    return x[:1].copy(), y[:, :1].copy(), 160 + x * scale, 120 + y * scale, time, 1 - 0.19 * r


_BEAMS = np.array([[0, 0, -1], [.1, 0, -1], [-.1, 0, -1],
                   [0, .1, -1], [0, -.1, -1]], float)
_BEAM_WEIGHT = np.array([1., .42, .42, .42, .42])


_DOG_FACES = [
    (np.array([[x + dx * width, dy * depth, z]
               for dx, dy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]), gray)
    for x, z, width, depth, gray in ((0, .06, .22, .10, 65), (.27, .05, .07, .055, 38))
]


# These nested markings only exist on the synthetic grayscale dog silhouette.
_CORNERS = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
_MARKED_DOG = _DOG_FACES + [
    (np.column_stack((_CORNERS * r, np.full(4, 0.062))), gray)
    for r, gray in ((0.089, 244.), (0.061, 12.), (0.029, 244.))
]


class Hardware:
    def __init__(self, s, config, seed):
        self.s = s
        self.c = config
        self.rng = np.random.default_rng(seed + 522)
        # Rendering debug images must not change range noise or wake forces.
        self.vision_rng = np.random.default_rng(seed + 523)
        self.wake_rng = np.random.default_rng(seed + 524)
        self.h = [config["hardware"][name] for name in s.colors]

        def value(k):
            return np.array([d[k] for d in self.h], float)

        a = s.air
        m = s.model
        self.world = obstacles(config)
        self.surfaces = {
            m.geom(f"room_{i}_{k}").id
            for i, (k, _, _) in enumerate(self.world)
            if k in ("Platform", "Table", "Chair", "Mat", "Obstacle", "Sofa", "Cushion",
                     "Bed", "Duvet", "Pillow", "Cabinet")
        }
        self.filters = Filter(a)
        self.floor_scale = 1
        if config["floor"] == "Wood":
            self.floor_scale = 0.73
        elif config["floor"] == "Checker":
            self.floor_scale = 0.9
        self.imu_rate = 1 + self.rng.normal(0, 0.00015, 5)
        self.imu_time = np.arange(5) * 0.001
        self.imu = np.zeros((5, 6))
        self.mount = value("mount_deg")
        self.quality = value("quality")
        self.focal = value("focal_scale")
        self.bias = value("bias")[:, None] * self.rng.normal(size=(5, 3))
        self.start_bias = self.rng.normal(0, 0.012, (5, 3))
        self.temperature = np.full(5, float(config["ambient"]))
        self.health = np.clip(value("health") - 0.00035 * value("age_cycles"), 0.45, 1)
        a.capacity *= self.health
        self.resistance = a.resistance * (1 + 2 * (1 - self.health))
        self.eff = value("efficiency")[:, None]
        self.mass = m.body_mass[1:6].copy()
        a.surface = config["surface"]
        self.current = np.zeros(5)
        self.rpm = np.zeros((5, 4))
        self.phase = self.rpm.copy()
        self.lag = self.rng.uniform(0.016, 0.026, (5, 4)) * config["motor_lag"]
        self.armed = np.full(5, -1.0)
        self.spin_delay = self.rng.uniform(0, 0.012, (5, 4))
        self.bent = np.zeros_like(self.rpm)
        self.guard = np.zeros_like(self.rpm)
        # Stable per-aircraft response spread, independent of trial noise.
        self.position_gain = value("position_gain")[:, None]
        self.velocity_gain = value("velocity_gain")[:, None]
        self.trim = np.zeros(5)
        self.touch = np.zeros(5)
        self.next_frame = np.zeros(5)
        self.pending = [None] * 5
        self.jobs = [None] * 5
        self.ms = np.zeros(5)
        self.drops = np.zeros(5, int)
        self.centers = np.array([0.0, 0.0, 1.0])
        self.base_rpm = 17800.0
        self.dt = m.opt.timestep
        s.radio.TIMEOUT = config["watchdog"]
        m.geom_solref[m.geom_bodyid == 0, 1] = 1 - 0.48 * config["bounce"]

        mj.mj_forward(m, s.data)

    def motor_step(self):
        s = self.s
        # At rest the entire rotor update is the identity. Do not skip
        # residual spin-down, a failed rotor or the disarm transition.
        if not s.flying.any() and not self.rpm.any():
            self.armed.fill(-1)
            s.data.ctrl[:20].fill(0)
            return
        t = s.data.time
        up, down = _motor_response(self.dt, self.lag.tobytes())
        if lab_kernels.native and lab_kernels.native.motors(
            (s.flying, s.damage.failed, s.power, self.armed, self.rpm, self.phase,
             self.spin_delay, up, down, self.eff, self.bent, self.guard, s.data.ctrl[:20]),
            t, self.base_rpm, self.dt * np.pi / 30, 2 * np.pi, MASS * 9.81 / 4,
        ):
            return
        self.armed[~s.flying] = -1
        self.armed[(self.armed < 0) & s.flying] = t
        target = self.base_rpm * np.sqrt(s.power / (MASS * 9.81 / 4))
        target *= np.clip((t - self.armed[:, None] - self.spin_delay) / 0.075, 0, 1)
        self.rpm += np.where(target > self.rpm, up, down) * (target - self.rpm)
        self.rpm[s.damage.failed] = 0
        self.phase = (self.phase + self.rpm * (self.dt * np.pi / 30)) % (2 * np.pi)
        losses = self.bent * (1 + 0.35 * np.sin(self.phase)) + 0.12 * self.guard
        s.data.ctrl[:20] = (
            (
                (self.rpm / self.base_rpm) ** 2
                * (MASS * 9.81 / 4)
                * self.eff
                * (1 - losses)
            )
            .clip(0, 0.42)
            .ravel()
        )

    def transducers(self, gyro):
        s = self.s
        a = s.air
        rpm = self.rpm / self.base_rpm
        vibration = (rpm * (0.008 + self.bent) * np.sin(self.phase)).sum(axis=1)[
            :, None
        ]
        gyro += self.bias + (0.00008 * (self.temperature[:, None] - 22)) + vibration
        a.specific += self.start_bias + vibration * 3
        ok = s.data.time + 1e-8 >= self.imu_time
        self.imu_time[ok] += 0.01 / self.imu_rate[ok]
        self.imu[ok, :3] = np.clip(gyro[ok], -17.45, 17.45)
        self.imu[ok, 3:] = np.clip(a.specific[ok], -39.24, 39.24)
        a.specific[:] = self.imu[:, 3:]
        gyro[:] = self.imu[:, :3]

    def ranges(self, R):
        s = self.s
        dist = np.full(5, -1.0)
        g = np.zeros(1, np.int32)
        # Keep the same 25 independent MuJoCo intersections and incidence
        # normals. Batched vector products retain per-ray dot-product order.
        directions = (R[:, None] @ _BEAMS[:, :, None])[..., 0]
        lengths = np.sqrt(directions[..., None, :] @ directions[..., :, None])[..., 0]
        rays = directions / lengths
        origins = s.xyz - .014 * R[:, :, 2]
        normals = np.zeros_like(rays)
        hits = np.empty((5, 5))
        for i, origin in enumerate(origins):
            for j, ray in enumerate(rays[i]):
                hits[i, j] = mj.mj_ray(s.model, s.data, origin, ray, TOF_GROUPS,
                                       True, i + 1, g, normals[i, j])
        valid = (hits > 0) & (hits < 4)
        incidence = np.abs((directions[..., None, :] @ normals[..., :, None])[..., 0, 0])
        weights = incidence * _BEAM_WEIGHT / (.04 + hits * hits)
        weights[~valid] = 0
        totals = weights.sum(axis=1)
        weighted = (weights * hits).sum(axis=1)
        proximity = np.linalg.norm(s.xyz[:, None] - s.xyz, axis=2)
        nearby = np.count_nonzero(proximity < .35, axis=1) - 1
        outside = np.max(abs(s.xyz[:, :2]), axis=1) > 1.5
        sunlight = self.c["sunlight"] * self.c["window"] / 100
        # Preserve conditional draws and their order for weak or lost beams.
        for i in np.flatnonzero(valid.any(axis=1)):
            ir = sunlight + .06 * nearby[i]
            signal = totals[i] * self.c["reflectivity"] * (self.floor_scale if outside[i] else 1)
            if signal < 0.03 or self.rng.random() < min(0.65, ir / (signal + 1) * 0.3):
                continue
            z = weighted[i] / totals[i]
            dist[i] = z + self.rng.normal(
                0, 0.002 * (1 + ir + z * z) / max(0.12, signal) ** 0.5
            )
        return dist

    def effects(self, R):
        s = self.s
        a = s.air
        c = self.c
        v = s.data.xfrc_applied[1:6]
        self.current[:] = a.current
        self.temperature += (
            0.01
            * (
                self.current**2 * a.resistance
                - 0.09 * (self.temperature - c["ambient"])
            )
            / 36
        )
        a.resistance = self.resistance * np.clip(
            1 + 0.017 * (22 - self.temperature), 0.68, 1.8
        )
        self.bent[:] = np.maximum(
            self.bent, np.minimum(0.38, s.damage.dip**2 * 0.48 * c["wear"])
        )
        self.guard[:] = np.maximum(
            self.guard, np.minimum(1, s.damage.dip * 0.6 * c["wear"])
        )
        if hasattr(s.damage, "guard_load"):
            self.guard[:] = np.maximum(self.guard, s.damage.guard_load)
        # A departed guard cannot rub the rotor or obstruct its flow.
        for part in s.fragments:
            if part < 20:
                self.guard.flat[part] = 0.
        # Relative airspeed in fuselage coordinates.
        local = np.einsum("nji,nj->ni", R, a.local_wind - s.rates[:, :3])
        body = -0.00006 * s.rates[:, 3:] * abs(s.rates[:, 3:])
        v[:, 3:] += np.einsum("nij,nj->ni", R, body) * c["drag"]
        v[:, :3] += (
            np.einsum("nij,nj->ni", R, local * abs(local) * [0.001, 0.003, 0.006])
            * c["drag"]
        )
        v[:, 3:] += (c["wake"] - 1) * a.wake_torque
        v[:, 2] -= (c["wake"] - 1) * a.wake
        v[:, :3] += (
            self.wake_rng.normal(size=(5, 3)) * a.wake[:, None] * 0.09 * c["wake"]
        )
        thrust = s.data.ctrl[:20].reshape(5, 4).sum(1)
        powered = thrust.any()
        for k, p, size in self.world:
            delta = s.xyz - p
            if k in ("Fan", "Window") and c["airflow"] in ("fan", "window"):
                jet = np.exp(-np.sum(delta[:, 1:] ** 2, axis=1) / 0.4) / (
                    1 + abs(delta[:, 0])
                )
                v[:, 0] += 0.045 * jet * np.sign(-p[0] or 1)
            if not powered:
                continue
            gap = delta - np.clip(delta, -size, size)
            d = np.linalg.norm(gap, axis=1)
            normal = gap / np.maximum(d[:, None], 0.001)
            # Wall attraction and ceiling suction, plus cushion above furniture.
            scale = np.where(normal[:, 2] > 0.7, 0.12, -0.06)
            v[:, :3] += (c["surface"] * scale * thrust * np.exp(-d / 0.09))[
                :, None
            ] * normal

    def image(self, i, image, dt, noise_job=None):

        s = self.s
        c = self.c
        x, y, u0, v0, time, vignette = _optics(self.focal[i], c["rolling_ms"])
        # Row time causes a motion-dependent skew, separate from shutter integration.
        cam = s.data.cam_xmat[s.down_ids[i]].reshape(3, 3)
        vel = cam.T @ s.rates[i, :3]
        f = s.camera.K[0, 0] / max(0.1, s.xyz[i, 2])
        if lab_kernels.native and u0.dtype == np.float64 and time.dtype == np.float32:
            u, v = lab_kernels.native.rolling_maps(
                u0, v0, time, self.mount[i], s.rates[i, 5], vel[0] * f, vel[1] * f
            )
        else:
            yaw = self.mount[i] * 0.017453 + s.rates[i, 5] * time
            u = u0 - y * yaw + vel[0] * f * time
            v = v0 + x * yaw - vel[1] * f * time
        img = cv.remap(
            image,
            u.astype("f", copy=False),
            v.astype("f", copy=False),
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        ).astype("f")
        img *= vignette

        # Sun-cast moving shadows and top faces projected onto the image plane.
        def project(points):
            q = (np.array(points) - s.data.cam_xpos[s.down_ids[i]]) @ cam
            if np.any(q[:, 2] >= -0.012):
                return None
            return np.clip(
                q[:, :2] * [1, -1] * s.camera.K[0, 0] / -q[:, 2:] + [160, 120],
                -4000,
                4000,
            ).astype(np.int32)

        for p in s.xyz:
            pt = project([[p[0] - 0.32 * p[2], p[1] - 0.14 * p[2], 0.0]])
            if pt is not None:
                cv.ellipse(
                    img,
                    tuple(pt[0]),
                    (max(1, int(0.08 * f)), max(1, int(0.05 * f))),
                    0,
                    0,
                    360,
                    40.0,
                    -1,
                )
        for k, p, b in self.world:
            if k in ("Light", "Window"):
                pt = project([[p[0], p[1], 0]])
                if pt is not None:
                    cv.circle(img, tuple(pt[0]), max(2, int(0.14 * f)), 185.0, -1)
                continue
            if k in ("Wall", "Ceiling"):
                continue
            poly = project(
                [p + b * [dx, dy, 1] for dx, dy in ((-1, 1), (1, 1), (1, -1), (-1, -1))]
            )
            if poly is not None:
                if k == "Mat":
                    src = s.camera.lit["Original"]
                    H = cv.getPerspectiveTransform(
                        np.float32(
                            [[0, 0], [len(src), 0], [len(src), len(src)], [0, len(src)]]
                        ),
                        poly.astype("f"),
                    )
                    cv.warpPerspective(
                        src.astype("f"),
                        H,
                        (320, 240),
                        dst=img,
                        borderMode=cv.BORDER_TRANSPARENT,
                    )
                else:
                    cv.fillConvexPoly(img, poly, 75.0)
        if s.dog:
            # Occlude the pad in the synthetic grayscale camera using the
            # moving trunk and head. No dog pose goes to the estimator.
            base = s.data.body("base_link")
            faces = _MARKED_DOG if s.circle is not None else _DOG_FACES
            for corners, gray in faces:
                poly = project(corners @ base.xmat.reshape(3,3).T + base.xpos)
                if poly is not None:
                    cv.fillConvexPoly(img, poly, gray)
        if c["dirt"]:
            img *= 1 - c["dirt"] * np.exp(-((x - 68) ** 2 + (y + 44) ** 2) / 1300)
            cv.rectangle(
                img, (0, 0), (int(100 * c["dirt"]), int(70 * c["dirt"])), 12, -1
            )
        noise = (noise_job.result() if noise_job is not None else
                 self.vision_rng.standard_normal(img.shape, dtype=np.float32))
        if lab_kernels.native and type(c["noise"]) in (float, int):
            return lab_kernels.native.expose_pixels(img, noise, c["noise"], self.quality[i])
        sigma = np.sqrt(1.5 + 0.045 * np.maximum(0, img)) * c["noise"] / self.quality[i]
        return np.clip(
            img + noise * sigma,
            0,
            255,
        ).astype("uint8")

    def analyze(self, i):
        _, _, frame, dt, R, pos, vel, enabled, recent, unknown = self.pending[i]
        return POOL.submit(
            observe,
            copy(self.s.trackers[i]),
            frame,
            dt,
            R,
            pos,
            vel,
            enabled,
            recent,
            self.s.camera.maps["Original"],
            unknown,
        )

    def vision(self, i, perfect):
        s = self.s
        a = s.air
        t = s.data.time
        if self.pending[i] is not None and t + 1e-8 >= self.pending[i][0]:
            stamp = self.pending[i][1]
            attitude_at_capture, captured = self.pending[i][4:6]
            tr, fix, flow, ms = (self.jobs[i] or self.analyze(i)).result()
            self.ms[i] += ms
            self.pending[i] = self.jobs[i] = None
            s.trackers[i] = tr
            if s.circle is not None and s.mapped[i]:
                s.circle.observe(s, i, tr.frame, captured, attitude_at_capture, stamp)
            if not s.pad_enabled[i] or stamp < s.pad_since[i]:
                fix = None
                tr.state = "Flow" if flow is not None else "IMU"
            if not perfect:
                if fix is not None and not s.mapped[i]:
                    # Propagate the first map fix by the estimated local
                    # displacement accumulated since exposure.
                    theta = tr.heading_delta
                    cs, sn = np.cos(theta), np.sin(theta)
                    delta = np.array([[cs, -sn], [sn, cs]]) @ (
                        a.position[i, :2] - captured[:2]
                    )
                    s.anchor(i, fix + delta, theta)
                    self.filters.reset(i)
                    accepted = True
                else:
                    heading = (
                        tr.heading_delta
                        if tr.matches >= 9 and fix is not None
                        else None
                    )
                    accepted = self.filters.image_update(i, fix, flow, heading)
                if accepted:
                    s.fix_time[i] = stamp
                else:
                    if fix is not None:
                        tr.state = "Rejected"
                    if s.pad_enabled[i]:
                        a.missed += 1
        if t + 1e-8 < self.next_frame[i] or self.pending[i] is not None:
            return
        # Keep fractional frame phase at rates that do not divide 100 Hz.
        # Skip missed deadlines while a previous exposure is in flight.
        period = 1 / (s.optics["camera_fps"] * self.imu_rate[i])
        late = max(0, int((t + 1e-8 - self.next_frame[i]) / period))
        self.next_frame[i] += (late + 1) * period
        if self.vision_rng.random() < self.c["drop"]:
            self.drops[i] += 1
            return
        start = time.perf_counter()
        # Each generator has one owner until result() returns. Both jobs
        # finish before the next delay/drop draw, snapshot or physics tick.
        sensor = POOL.submit(s.camera.rng.standard_normal, (240, 320), dtype=np.float32)
        noise = POOL.submit(self.vision_rng.standard_normal, (240, 320), dtype=np.float32)
        frame, dt = s.camera.capture(i, s.mat, s.shades, sensor)
        frame = self.image(i, frame, dt, noise)
        self.ms[i] = (time.perf_counter() - start) * 1000
        delay = self.c["delay_ms"] * 0.001 * self.vision_rng.uniform(0.8, 1.2)
        # Center the pose on the exposure instead of the readout time.
        age = min(dt, self.s.optics["shutter_ms"] * 0.001) * 0.5
        pos = a.position[i] - age * a.velocity[i]
        attitude = a.rotation[i] @ cv.Rodrigues(-age * a.prev_rate[i])[0]
        if not perfect:
            self.filters.expose(i, pos)
        self.pending[i] = (
            t + delay,
            t,
            frame,
            dt,
            attitude,
            pos,
            a.velocity[i].copy(),
            bool(s.pad_enabled[i]),
            # A prior seeds only the low-altitude texture search. A fresh
            # visual match and the covariance gate are both still required.
            bool(s.mapped[i] and np.isfinite(s.fix_time[i])),
            not s.mapped[i],
        )
        self.jobs[i] = self.analyze(i)
