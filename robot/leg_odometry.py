"""Sport telemetry derived only from SDK2 LowState observations, in a local frame."""

import math
import numpy as np


def feet(state):
    # Official Go2 model, FR FL RR RL, relative to the body origin.
    points = []
    for i in range(4):
        a, b, c = [m.q for m in state.motor_state[3*i:3*i+3]]
        side = 1 if i % 2 else -1
        h = -.213 * (math.cos(b) + math.cos(b+c))
        points.append([(.1934 if i < 2 else -.1934) - .213*(math.sin(b)+math.sin(b+c)),
                       side*(.0465+.0955*math.cos(a)) - h*math.sin(a),
                       side*.0955*math.sin(a) + h*math.cos(a)])
    return np.array(points)


class Odometry:
    def __init__(self):
        self.tick = None
        self.position = np.array([0., 0., .28])
        self.velocity = np.zeros(3)
        self.speed = np.zeros((4, 3))
        self.slip = 0.

    def update(self, state):
        if self.tick is not None and state.tick < self.tick:
            self.__init__()
        if self.tick == state.tick:
            return
        dt = (state.tick-self.tick)*.001 if self.tick is not None else 0.
        self.tick = state.tick
        w, x, y, z = state.imu_state.quaternion
        R = np.array([[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
                      [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
                      [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])
        local = feet(state)
        points = local @ R.T
        stance = np.asarray(state.foot_force) > 9
        if 0 < dt <= .12:
            self.speed = (local-self.local)/dt
            # Inertial prediction between contacts. Reject inconsistent feet
            # rather than interpreting tangential slip as base motion.
            acc = R @ state.imu_state.accelerometer - [0., 0., 9.81]
            pred = self.velocity + np.clip(acc, -6., 6.) * dt
            support = self.stance & stance
            if support.any():
                candidates = (self.points-points)[support]/dt
                residual = np.linalg.norm(candidates-pred, axis=1)
                weights = 1/(1+(residual/.35)**2)
                self.slip = float(np.median(residual))
                v = np.average(candidates, axis=0, weights=weights)
                self.velocity = .85*v + .15*pred
            else:
                self.velocity = pred
            self.position += self.velocity * dt
        else:
            self.velocity.fill(0)
        if stance.any():
            self.position[2] = .023 - np.median(points[stance, 2])
        self.local, self.points, self.stance = local, points, stance
