"""Simulation motion programs. Speeds are approximate, not firmware constants."""

import math
import numpy as np

from go2_dock import dock as dock

PROGRAMS = {
    "Walk": [(3, 0.55, 0, 0), (1, 0, 0, 0), (3, -0.35, 0, 0)],
    "Patrol": [(2, 0.32, 0, 0), (2, 0, 0, -0.85)] * 4,
    "Slalom": [(1.5, 0.3, 0, yaw) for yaw in (-0.6, 0.6, 0.6, -0.6)],
    "Jump": [(1.6, 0, 0, 0)],
    "Handstand": [(2.15, 0, 0, 0)],
}


def velocity(dog, tick):
    t = ((tick - dog.started) % (1 << 32)) / 1000
    if dog.mode in PROGRAMS:
        for duration, x, y, z in PROGRAMS[dog.mode]:
            if t < duration:
                return (x / 0.55, z / 1.25, y / 0.35)
            t -= duration
        dog.mode = "Stand"
    elif dog.mode == "Velocity":
        if t < 0.35:
            return dog.request
        dog.mode = "Stand"
    return None


def pose(mode, t, front, targets):
    if mode == "Crouch":
        return 0, 1.3, -2.6
    if mode == "Sit" and front < 0:
        return 0, 1.32, -2.64
    if mode == "Jump":
        knee = np.interp(
            t,
            [0, 0.32, 0.44, 0.60, 0.78, 1.1],
            [-1.78, -2.42, -0.85, -0.85, -2.1, -1.78],
        )
        return 0, -0.5 * knee, knee
    return targets


# Handstand policy optimized on the free-base Go2 with torque-limited PD.
# Front thigh/knee, rear thigh/knee references (radians), 105 ms apart.
REFERENCE = np.array(
    [
        [0.89, -1.78, 0.89, -1.78],
        [1.59936106, -2.68079372, 1.11092616, -2.40165583],
        [1.32517127, -2.28695073, 1.17529986, -2.0393074],
        [0.80962257, -2.02200804, 0.12913215, -0.66221517],
        [0.57311493, -1.91226095, 0.14091603, -1.46645323],
        [0.27081127, -1.75347505, 0.23064088, -1.56616016],
        [-0.46358427, -1.66132255, -0.34833173, -1.36615392],
        [-0.54566968, -1.36586951, -0.68860217, -1.47041569],
    ]
)
GAINS = [
    2.84408712,
    0.13697116,
    -0.90260098,
    -0.04759941,
    -0.22071724,
    0.12508155,
    2.37827377,
    0.40401133,
]


RECOVERY = np.array(
    [
        [-0.54, -1.41, -0.54, -1.42],
        [-0.58026895, -1.93937785, -0.41994448, -1.3294161],
        [-0.386693, -1.49399544, -0.34308724, -1.29348623],
        [-0.33644641, -1.83752584, 0.07860508, -1.3897876],
        [-0.11080966, -1.54614272, 0.26151788, -1.53073604],
        [-0.07887877, -2.05792244, 0.37348198, -1.09043623],
        [0.8219684, -1.89592537, 0.78600466, -1.57108815],
        [0.87190893, -1.76759352, 0.9185388, -1.82756848],
        [0.89, -1.78, 0.89, -1.78],
    ]
)


def handstand(state, t):
    if t > 0.91:
        u = min(8, (t - 0.91) / 0.1)
        j = min(7, int(u))
        return RECOVERY[j] * (1 - u + j) + RECOVERY[j + 1] * (u - j)
    w, x, y, z = state.imu_state.quaternion
    pitch = math.atan2(2 * (w * y + x * z), 1 - 2 * (x * x + y * y))
    rate = state.imu_state.gyroscope[1]
    u = min(7, max(0, t / 0.105))
    j = min(6, int(u))
    target = REFERENCE[j] * (1 - u + j) + REFERENCE[j + 1] * (u - j)
    blend = min(1, max(0, (t - 0.34) / 0.33))
    err = pitch - 1.36
    a, b, c, d, e, f, g, h = GAINS
    fl = state.motor_state[4]
    target[0] += blend * max(
        -1, min(1, a * err + b * rate + c * (fl.q + 0.57) + d * fl.dq)
    )
    target[1] += blend * max(-0.5, min(0.5, e * err + f * rate))
    target[2] += blend * max(-1, min(1, g * err + h * rate))
    return target
