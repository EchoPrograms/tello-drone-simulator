"""Approximate indoor Tello dynamics and synthetic onboard measurements."""

import numpy as np
import cv2
import mujoco as mj

AIRFLOW = ("indoor", "draft", "fan", "ac", "window")
PACKS = ("fresh", "worn", "mixed")
MASS = 0.087
RADIUS = 0.0381
CONTROL_DT = 0.01
RESERVE = 0.12
TOF_OFFSET = 0.014
# Include visible shells, obstacles and floor. Exclude the host body in mj_ray.
TOF_GROUPS = np.array([1, 1, 1, 1, 0, 0], np.uint8)


def ranges(model, data, positions, rotations):
    readings = np.empty(len(positions))
    for i, point in enumerate(positions):
        down = -rotations[i, :, 2]
        readings[i] = mj.mj_ray(
            model, data, point + down * TOF_OFFSET, down, TOF_GROUPS, True, i + 1, None
        )
    return readings


# Nominal hover time to the per-aircraft landing reserve, measured by the operator.
HOVER_SECONDS = 450
FULL_DISCHARGE_SECONDS = HOVER_SECONDS / (1 - RESERVE)


class Airframe:
    def __init__(self, rng, initial, timestep):
        self.rng = rng
        self.bias = np.zeros((5, 4))
        self.rotation = np.tile(np.eye(3), (5, 1, 1))
        self.prev_rate = np.zeros((5, 3))
        self.specific = np.zeros((5, 3))
        self.current = np.zeros(5)
        self.volts = np.full(5, 4.35)
        self.sag = np.zeros(5)
        self.gyro_bias = rng.normal(0, 0.002, (5, 3))
        self.airspeed = np.zeros((5, 3))
        self.gain = rng.uniform(0.984, 1.016, (5, 4))
        self.response = 1 - np.exp(-timestep / rng.uniform(0.012, 0.022, 20))
        self.charge = np.ones(5)
        self.capacity = rng.uniform(0.96, 1.04, 5)
        self.resistance = 0.035 / self.capacity
        self.position = initial.copy()
        self.velocity = np.zeros_like(initial)
        self.range_cm = np.zeros(5)
        self.launch_z = initial[:, 2].copy()
        self.tof_used = np.zeros(5, bool)
        self.barometer = initial[:, 2].copy()
        self.accel_bias = np.zeros((5, 3))
        self.missed = 0
        self.wind = np.zeros(3)
        self.eddies = np.zeros((12, 3))
        directions = np.arange(12) * 2.399963  # golden angle
        self.wave_vectors = np.column_stack(
            (np.cos(directions), np.sin(directions), .5 * np.sin(3 * directions))
        ) * np.linspace(1.6, 5., 12)[:, None]
        self.airflow = "indoor"
        self.pack = "fresh"
        self.new_capacity = self.capacity.copy()
        self.pressure_offset = 0.0
        self.pressure_rng = np.random.default_rng(rng.bit_generator.jumped())
        self.elapsed = 0.0
        self.local_wind = np.zeros((5, 3))
        self.wake = np.zeros(5)
        self.wake_torque = np.zeros((5, 3))

    def set_pack(self, profile):
        # State of health, separate from remaining charge.
        health = {"fresh": 1.0, "worn": 0.78, "mixed": np.linspace(1.0, 0.78, 5)}[
            profile
        ]
        self.pack = profile
        self.capacity = self.new_capacity * health
        self.resistance = 0.035 / self.new_capacity * (1 + 3 * (1 - health))

    def navigate(self, rates):
        noise = self.rng.standard_normal
        self.gyro_bias += 0.00008 * noise((5, 3)) - 0.018 * self.gyro_bias
        gyro = rates[:, 3:] + self.gyro_bias + 0.006 * noise((5, 3))
        return gyro

    @property
    def yaw(self):
        return np.arctan2(self.rotation[:, 1, 0], self.rotation[:, 0, 0])

    def sense(self, rotation, acceleration):
        # Only the IMU transducer has access to the plant frame.
        self.accel_bias += self.rng.normal(0, 0.0006, (5, 3)) - 0.003 * self.accel_bias
        specific = np.einsum("nji,nj->ni", rotation, acceleration + [0, 0, 9.81])
        self.specific = (
            np.clip(specific, -40, 40)
            + self.accel_bias
            + self.rng.normal(0, 0.06, (5, 3))
        )

    def predict(self, gyro, flying):
        # Integrate body rates. A near-stationary gravity reference limits
        # tilt drift. Yaw remains dead-reckoned from the launch heading.
        delta = 0.5 * CONTROL_DT * (gyro + self.prev_rate)
        self.prev_rate[:] = gyro
        steady = (
            (np.linalg.norm(self.velocity, axis=1) < 0.09)
            & (np.linalg.norm(gyro, axis=1) < 0.12)
            & (np.abs(np.linalg.norm(self.specific, axis=1) - 9.81) < 0.35)
        )
        if steady.any():
            delta[steady] += 0.009 * np.cross(
                self.specific[steady] / 9.81, self.rotation[steady, 2]
            )
        for i in range(5):
            self.rotation[i] = self.rotation[i] @ cv2.Rodrigues(delta[i])[0]
        measured = np.clip(
            np.einsum("nij,nj->ni", self.rotation, self.specific) - [0, 0, 9.81], -6, 6
        )
        self.velocity[~flying] = 0
        self.velocity[flying] += measured[flying] * CONTROL_DT
        self.position += self.velocity * CONTROL_DT

    def sample_height(self, height, distance):
        noise = self.rng.standard_normal
        self.bias *= [0.984, 0.984, 0.968, 0.922]
        self.bias += noise((5, 4)) * [0.0035, 0.0035, 0.0048, 0.016]
        valid = (distance >= 0) & (distance < 4)
        self.range_cm = np.where(
            valid,
            np.maximum(
                0, np.rint(100 * (distance + self.bias[:, 2] + 0.012 * noise(5)))
            ),
            -1,
        )
        # Shared room pressure variation, 30 s correlation time at 20 Hz.
        if getattr(self, "advanced", False):
            self.pressure_offset += (
                -0.00167 * self.pressure_offset
                + 0.002 * self.pressure_rng.standard_normal()
            )
        self.barometer = (
            height + self.pressure_offset + self.bias[:, 3] + 0.016 * noise(5)
        )
        # A close object below can shorten the beam without an altitude change.
        vertical = (self.range_cm / 100 + TOF_OFFSET) * self.rotation[:, 2, 2] + 0.002
        self.tof_used = (
            valid
            & (self.rotation[:, 2, 2] > 0.65)
            & (np.abs(vertical - self.barometer) < 0.17)
        )
        return np.where(
            self.tof_used, 0.8 * vertical + 0.2 * self.barometer, self.barometer
        )

    def correct_height(self, height):
        residual = height - self.position[:, 2]
        self.position[:, 2] += 0.36 * residual
        self.velocity[:, 2] += 0.85 * residual

    def correct_image(self, i, fix, flow):
        if flow is not None:
            self.velocity[i, :2] += 0.28 * (flow - self.velocity[i, :2])
        if fix is not None:
            residual = fix - self.position[i, :2]
            self.position[i, :2] += 0.45 * residual
            self.velocity[i, :2] += 0.65 * np.clip(residual, -0.07, 0.07)
        else:
            self.missed += 1

    def forces(self, xyz, rates, rotation, ctrl):
        self.wind += -0.009 * self.wind + self.rng.normal(0, [0.026, 0.026, 0.008])
        self.airspeed += -0.045 * self.airspeed + self.rng.normal(0, 0.045, (5, 3))
        self.elapsed += CONTROL_DT
        self.local_wind[:] = self.wind + self.airspeed
        if getattr(self, "advanced", False):
            # Smooth spatial modes with independent, slowly varying amplitudes.
            # Neighboring aircraft share gusts. Distant aircraft sample different phases.
            self.eddies *= .984
            self.eddies += self.rng.normal(0, [.012, .012, .004], self.eddies.shape)
            modes = np.cos(xyz @ self.wave_vectors.T + np.arange(12) * 1.71)
            self.local_wind[:] = .3 * self.wind + self.airspeed + modes @ self.eddies
        if self.airflow == "draft":
            self.local_wind[:, 0] += 0.75 + 0.35 * np.sin(
                self.elapsed * 1.4 + xyz[:, 1]
            )
        elif self.airflow == "fan":
            # Oscillating jet from x=-2 at 1 m height.
            distance = np.maximum(0, xyz[:, 0] + 2)
            center = 0.42 * distance * np.sin(1.1 * self.elapsed)
            radius = 0.24 + 0.16 * distance
            radius2 = (xyz[:, 1] - center) ** 2 + (xyz[:, 2] - 1) ** 2
            self.local_wind[:, 0] += (
                (xyz[:, 0] >= -2)
                * 3.2
                * np.exp(-0.5 * radius2 / radius**2)
                / (1 + 0.24 * distance)
            )
        if self.airflow == "ac":
            self.local_wind[:, 2] -= 1.3 * np.exp(
                -np.sum((xyz[:, :2] - 0.6) ** 2, axis=1)
            )
        if self.airflow == "window":
            self.local_wind[:, 0] -= 1.1 + 0.45 * np.cos(self.elapsed * 2)
        relative = self.local_wind - rates[:, :3]
        thrust = ctrl.reshape(5, 4).sum(axis=1)
        drag = (
            0.014 * thrust[:, None]
            + 0.004 * np.linalg.norm(relative, axis=1, keepdims=True)
        ) * relative
        if not thrust.any():
            # Wind and drag still apply. With no rotor thrust, all wake
            # terms and ground-effect increments are exactly zero.
            self.wake.fill(0)
            self.wake_torque.fill(0)
            return drag
        gap = xyz[None, :, :] - xyz[:, None, :]
        width = 0.085 + 0.12 * np.maximum(0, gap[:, :, 2])
        overlap = np.exp(-np.sum(gap[:, :, :2] ** 2, axis=2) / (2 * width**2))
        wake = overlap * (gap[:, :, 2] > 0.05) * (0.085 / width) ** 2
        down = 0.19 * wake * thrust[None, :]
        self.wake[:] = down.sum(axis=1)
        drag[:, 2] -= self.wake
        # Off-centre wash loads the nearer side of the rotor disk more.
        lever = 0.04 * np.tanh(gap[:, :, :2] / width[:, :, None])
        moment = np.einsum("ij,ijk->ik", down, lever)
        self.wake_torque[:, 0] = -moment[:, 1]
        self.wake_torque[:, 1] = moment[:, 0]
        boost = 0.12 * np.exp(-np.maximum(0, xyz[:, 2]) / RADIUS)
        return (
            drag
            + rotation[:, :, 2]
            * (boost * thrust * getattr(self, "surface", 1.0))[:, None]
        )

    def motors(self, demand, ctrl, shaft_load=None):
        # Lab estimates shaft power from measured RPM. Using delivered
        # thrust here would grant inefficient motors free battery life.
        if shaft_load is None:
            load = np.maximum(ctrl.reshape(5, 4), 0) / (MASS * 9.81 / 4)
        else:
            load = shaft_load
        draw = 0.12 + 0.88 * np.mean(load**1.5, axis=1)
        self.charge = np.maximum(
            0,
            self.charge - CONTROL_DT * draw / (FULL_DISCHARGE_SECONDS * self.capacity),
        )
        # Equivalent single-cell model. Current scales with motor load.
        current = (1.1 * 3600 / FULL_DISCHARGE_SECONDS) * draw
        self.current = current
        ocv = 3.5 + 0.62 * self.charge + 0.23 * self.charge**5
        drop = current * self.resistance * (1 + 0.35 * (1 - self.charge))
        self.sag += (1 - np.exp(-CONTROL_DT / 0.8)) * (0.24 * drop - self.sag)
        self.volts = np.maximum(2.8, ocv - 0.76 * drop - self.sag)
        if demand is None:
            # Advance the same noise stream as an armed controller.
            self.rng.normal(1, 0.003, (5, 4))
            return np.zeros((5, 4))
        available = 0.42 * (self.volts[:, None] / 4.35) ** 2
        throttle = np.round(512 * np.sqrt(np.clip(demand / available, 0, 1))) / 512
        thrust = available * throttle**2 * self.gain * self.rng.normal(1, 0.003, (5, 4))
        thrust[self.charge <= 0] = 0
        return np.minimum(0.42, thrust)
