"""Right multiplicative error-state filter. Nominal pose lives on Airframe."""

import cv2
import numpy as np


_IDENTITY = {n: np.eye(n) for n in (1, 2, 15, 20)}
_TRANSITION = np.eye(15)
_TRANSITION[:3, 3:6] = np.eye(3) * 0.01
_TRANSITION[6:9, 12:] = -0.01 * np.eye(3)


def skew_batch(v):
    """One independent 3x3 cross-product matrix per row."""
    x, y, z = v.T
    result = np.zeros((len(v), 3, 3))
    result[:, 0, 1], result[:, 0, 2] = -z, y
    result[:, 1, 0], result[:, 1, 2] = z, -x
    result[:, 2, 0], result[:, 2, 1] = -y, x
    return result


def skew(v):
    x, y, z = v
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])


class Filter:
    def __init__(self, air):
        self.air = air
        self.ab = np.zeros((5, 3))
        self.gb = self.ab.copy()
        # One camera packet can be outstanding per drone. Clone horizontal
        # position, velocity and heading at exposure, with cross-covariance.
        self.pending = np.zeros(5, bool)
        self.clone = np.zeros((5, 5))
        self.cross = np.zeros((5, 15, 5))
        self.frame_cov = np.zeros((5, 5, 5))
        self.flow_delta = np.zeros((5, 2))
        self.flow_ticks = np.zeros(5, int)
        self.P = np.empty((5, 15, 15))
        self.Q = (
            np.diag(
                np.square(
                    [0.001] * 3 + [0.13] * 3 + [0.008] * 3 + [0.003] * 3 + [0.0003] * 3
                )
            )
            * 0.01
        )
        for i in range(5):
            self.reset(i)

    def reset(self, i):
        self.P[i] = np.diag(
            np.square(
                [0.035, 0.035, 0.05, 0.09, 0.09, 0.09, 0.015, 0.015, 0.04]
                + [0.025] * 3
                + [0.002] * 3
            )
        )
        self.pending[i] = False
        self.flow_ticks[i] = 0
        self.flow_delta[i] = 0
        self.ab[i] = 0
        self.gb[i] = 0

    def predict(self, gyro, flying):
        a = self.air
        a.specific -= self.ab
        omega = gyro - self.gb
        active = np.flatnonzero(flying)
        if not len(active):
            # Grounded aircraft still integrate their IMU history.
            a.predict(omega, flying)
            return
        before = a.velocity[:, :2].copy()
        a.predict(omega, flying)
        # Flow is the average velocity between exposures. Integrate the
        # measured velocity increments to obtain end minus mean velocity.
        all_active = len(active) == len(flying)
        rows = slice(None) if all_active else active
        self.flow_delta[rows] += (a.velocity[rows, :2] - before[rows]) * (
            self.flow_ticks[rows, None] + 0.5
        )
        self.flow_ticks[rows] += 1
        if len(active) == 1:
            # Avoid array gathers and batch construction for single-drone flights.
            i = active[0]
            F = _TRANSITION.copy()
            F[3:6, 6:9] = -0.01 * a.rotation[i] @ skew(a.specific[i])
            F[3:6, 9:12] = -0.01 * a.rotation[i]
            F[6:9, 6:9] -= 0.01 * skew(omega[i])
            self.P[i] = F @ self.P[i] @ F.T + self.Q
            if self.pending[i]:
                self.cross[i] = F @ self.cross[i]
            return

        # Batch the independent 15-state predictions without mixing aircraft
        # or advancing inactive filters. Keep the same multiplication order.
        F = np.broadcast_to(_TRANSITION, (len(active), 15, 15)).copy()
        R = -0.01 * a.rotation[rows]
        F[:, 3:6, 6:9] = R @ skew_batch(a.specific[rows])
        F[:, 3:6, 9:12] = R
        F[:, 6:9, 6:9] -= 0.01 * skew_batch(omega[rows])
        self.P[rows] = F @ self.P[rows] @ F.swapaxes(1, 2) + self.Q
        pending = self.pending[rows]
        if pending.any():
            ids = active[pending]
            self.cross[ids] = F[pending] @ self.cross[ids]

    def expose(self, i, pos):
        columns = [0, 1, 3, 4, 8]
        self.cross[i] = self.P[i][:, columns]
        self.frame_cov[i] = self.cross[i][columns]
        self.clone[i, :2] = pos[:2]
        self.clone[i, 2:4] = self.air.velocity[i, :2] - self.flow_delta[i] / max(
            1, self.flow_ticks[i]
        )
        self.clone[i, 4] = 0.0
        self.flow_ticks[i] = 0
        self.flow_delta[i] = 0
        self.pending[i] = True

    def image_update(self, i, fix, flow, heading):
        if not self.pending[i]:
            return False
        state = self.clone[i]
        if heading is not None:
            self.correct(i, 19, heading - state[4], 0.019)
        accepted = fix is not None and self.correct(i, 15, fix - state[:2], 0.022, 100)
        if flow is not None:
            self.correct(i, 17, flow - state[2:4], 0.075)
        self.pending[i] = False
        return accepted

    def correct(self, i, k, residual, std, gate=25):
        # Direct position/velocity measurements select contiguous error states.
        r = np.atleast_1d(residual)
        j = slice(k, k + len(r))
        P = self.P[i]
        if self.pending[i]:
            C = self.cross[i]
            joint = np.empty((20, 20))
            joint[:15, :15], joint[:15, 15:] = P, C
            joint[15:, :15], joint[15:, 15:] = C.T, self.frame_cov[i]
            P = joint
        n = len(P)
        identity = _IDENTITY.get(len(r))
        if identity is None:
            identity = np.eye(len(r))
        S = P[j, j] + identity * std**2
        if not np.isfinite(r).all() or r @ np.linalg.solve(S, r) > gate:
            return False
        K = np.linalg.solve(S, P[j]).T
        dx = K @ r
        a = self.air
        a.position[i] += dx[:3]
        a.velocity[i] += dx[3:6]
        a.rotation[i] = a.rotation[i] @ cv2.Rodrigues(dx[6:9])[0]
        self.ab[i] += dx[9:12]
        self.gb[i] += dx[12:15]
        G = _IDENTITY[n].copy()
        G[6:9, 6:9] -= 0.5 * skew(dx[6:9])
        A = _IDENTITY[n].copy()
        A[:, j] -= K
        cov = G @ (A @ P @ A.T + std**2 * K @ K.T) @ G.T
        cov = (cov + cov.T) * 0.5
        self.P[i] = cov[:15, :15]
        if self.pending[i]:
            self.clone[i] += dx[15:]
            self.cross[i] = cov[:15, 15:]
            self.frame_cov[i] = cov[15:, 15:]
        return True

    def height(self):
        a = self.air
        for i in range(5):
            self.correct(i, 2, a.barometer[i] - a.position[i, 2], 0.066)
            if a.tof_used[i]:
                z = (0.01 * a.range_cm[i] + 0.014) * a.rotation[i, 2, 2] + 0.002
                self.correct(i, 2, z - a.position[i, 2], 0.016 + 0.006 * z * z)
