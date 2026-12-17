"""Approximate indoor Tello dynamics and synthetic onboard measurements."""

import numpy as np

MASS = .087
RADIUS = .0381
CONTROL_DT = .01
RESERVE = .12
# Nominal hover time to the per-aircraft landing reserve, measured by the operator.
HOVER_SECONDS = 450
FULL_DISCHARGE_SECONDS = HOVER_SECONDS / (1 - RESERVE)


class Airframe:
    def __init__(self, rng, initial, timestep):
        self.rng = rng
        self.bias = np.zeros((5, 4))
        self.attitude_bias = np.zeros((5, 3))
        self.gyro_bias = rng.normal(0, .002, (5, 3))
        self.airspeed = np.zeros((5, 3))
        self.gain = rng.uniform(.984, 1.016, (5, 4))
        self.response = 1 - np.exp(-timestep / rng.uniform(.012, .022, 20))
        self.charge = np.ones(5)
        self.capacity = rng.uniform(.96, 1.04, 5)
        self.position = initial.copy()
        self.velocity = np.zeros_like(initial)
        self.range_cm = initial[:, 2] * 100
        self.barometer = initial[:, 2].copy()
        self.accel_bias = np.zeros((5,3))
        self.missed = 0
        self.wind = np.zeros(3)

    def navigate(self, rates):
        noise = self.rng.standard_normal
        self.gyro_bias += .00015 * noise((5, 3)) - .001 * self.gyro_bias
        gyro = rates[:, 3:] + self.gyro_bias + .006 * noise((5, 3))
        self.attitude_bias += CONTROL_DT * (gyro - rates[:, 3:])
        self.attitude_bias *= [.98, .98, .995]
        self.attitude_bias += noise((5, 3)) * [.00044, .00044, .0007]
        return gyro

    def predict(self, acceleration, flying):
        # Gravity-compensated simulated accelerometer in navigation axes.
        self.accel_bias += self.rng.normal(0,.0009,(5,3))-.003*self.accel_bias
        measured=np.clip(acceleration,-6,6)+self.accel_bias+self.rng.normal(0,.085,(5,3))
        self.velocity[~flying]=0
        self.velocity[flying]+=measured[flying]*CONTROL_DT
        self.position+=self.velocity*CONTROL_DT

    def sample_height(self, height):
        noise = self.rng.standard_normal
        self.bias *= [.984, .984, .968, .922]
        self.bias += noise((5, 4)) * [.0035, .0035, .0048, .016]
        self.range_cm = np.rint(100 * (height + self.bias[:, 2] + .012 * noise(5)))
        self.barometer = height + self.bias[:, 3] + .016 * noise(5)
        return .8 * self.range_cm / 100 + .2 * self.barometer

    def correct_height(self,height):
        residual=height-self.position[:,2]
        self.position[:,2]+=.36*residual
        self.velocity[:,2]+=.85*residual

    def correct_image(self,i,fix,flow):
        if flow is not None:
            self.velocity[i,:2]+=.28*(flow-self.velocity[i,:2])
        if fix is not None:
            residual=fix-self.position[i,:2]
            self.position[i,:2]+=.45*residual
            self.velocity[i,:2]+=.65*np.clip(residual,-.07,.07)
        else:
            self.missed+=1

    def forces(self, xyz, rates, rotation, ctrl):
        self.wind += -.009 * self.wind + self.rng.normal(0, [.026, .026, .008])
        self.airspeed += -.045 * self.airspeed + self.rng.normal(0, .045, (5, 3))
        relative = self.wind + self.airspeed - rates[:, :3]
        thrust = ctrl.reshape(5, 4).sum(axis=1)
        drag = (.014 * thrust[:, None] + .004 * np.linalg.norm(relative, axis=1, keepdims=True)) * relative
        gap = xyz[None, :, :] - xyz[:, None, :]
        width = .085 + .12 * np.maximum(0, gap[:, :, 2])
        overlap = np.exp(-np.sum(gap[:, :, :2]**2, axis=2) / (2 * width**2))
        wake = overlap * (gap[:, :, 2] > .05) * (.085 / width)**2
        drag[:, 2] -= .19 * (wake @ thrust)
        boost = .12 * np.exp(-np.maximum(0, xyz[:, 2]) / RADIUS)
        return drag + rotation[:, :, 2] * (boost * thrust)[:, None]

    def motors(self, demand, ctrl):
        load = np.maximum(ctrl.reshape(5, 4), 0) / (MASS * 9.81 / 4)
        draw = .12 + .88 * np.mean(load**1.5, axis=1)
        self.charge = np.maximum(0, self.charge - CONTROL_DT * draw / (FULL_DISCHARGE_SECONDS * self.capacity))
        voltage = 1 - .15 * (1 - self.charge) - .02 * np.maximum(0, draw - 1)
        available = .42 * voltage[:, None]**2
        throttle = np.round(512 * np.sqrt(np.clip(demand / available, 0, 1))) / 512
        thrust = available * throttle**2 * self.gain * self.rng.normal(1, .003, (5, 4))
        thrust[self.charge <= 0] = 0
        return np.minimum(.42, thrust)
