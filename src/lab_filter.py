"""Right multiplicative error-state filter. Nominal pose lives on Airframe."""

import cv2
import numpy as np


def skew(v):
    x, y, z = v
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])


class Filter:
    def __init__(self, air):
        self.air = air
        self.ab = np.zeros((5, 3))
        self.gb = self.ab.copy()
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
        self.ab[i] = 0
        self.gb[i] = 0

    def predict(self, gyro, flying):
        a = self.air
        a.specific -= self.ab
        omega = gyro - self.gb
        a.predict(omega, flying)
        for i in np.flatnonzero(flying):
            F = np.eye(15)
            F[:3, 3:6] = np.eye(3) * 0.01
            F[3:6, 6:9] = -0.01 * a.rotation[i] @ skew(a.specific[i])
            F[3:6, 9:12] = -0.01 * a.rotation[i]
            F[6:9, 6:9] -= 0.01 * skew(omega[i])
            F[6:9, 12:] = -0.01 * np.eye(3)
            self.P[i] = F @ self.P[i] @ F.T + self.Q

    def correct(self, i, k, residual, std, gate=25):
        # Direct position/velocity measurements select contiguous error states.
        r = np.atleast_1d(residual)
        j = slice(k, k + len(r))
        P = self.P[i]
        S = P[j, j] + np.eye(len(r)) * std**2
        if not np.isfinite(r).all() or r @ np.linalg.solve(S, r) > gate:
            return False
        K = np.linalg.solve(S, P[j]).T
        dx = K @ r
        a = self.air
        a.position[i] += dx[:3]
        a.velocity[i] += dx[3:6]
        a.rotation[i] = a.rotation[i] @ cv2.Rodrigues(dx[6:9])[0]
        self.ab[i] += dx[9:12]
        self.gb[i] += dx[12:]
        G = np.eye(15)
        G[6:9, 6:9] -= 0.5 * skew(dx[6:9])
        A = np.eye(15)
        A[:, j] -= K
        cov = G @ (A @ P @ A.T + std**2 * K @ K.T) @ G.T
        self.P[i] = (cov + cov.T) * 0.5
        return True

    def height(self):
        a = self.air
        for i in range(5):
            self.correct(i, 2, a.barometer[i] - a.position[i, 2], 0.066)
            if a.tof_used[i]:
                z = (0.01 * a.range_cm[i] + 0.014) * a.rotation[i, 2, 2] + 0.002
                self.correct(i, 2, z - a.position[i, 2], 0.016 + 0.006 * z * z)
