"""Local MuJoCo propeller strike approximation and two-aircraft demonstration."""

import mujoco as mj
import numpy as np


class RotorDamage:
    # Tunable simulation assumptions, not measured Tello failure limits.
    JAM_IMPULSE = 0.002  # N s at nominal hover power
    CUTOFF_DELAY = 0.24  # seconds before the ESCs disarm after a jam

    def __init__(self, model):
        self.rotor = np.full(model.ngeom, -1, dtype=int)
        for i in range(5):
            for r in range(4):
                self.rotor[model.geom(f"disk{i + 1}_{r}").id] = 4 * i + r
        self.failed = np.zeros((5, 4), bool)
        self.damaged = np.zeros(5, bool)
        self.cutoff = np.full(5, np.inf)
        self.dip = np.zeros((5, 4))
        self.impulse = np.zeros(20)
        self.rubbing = np.zeros(20)
        self.force = np.zeros(6)
        self.dt = model.opt.timestep

    def contacts(self, model, data):
        # Read solver impulses every 2 ms. Sum the manifold, not just its first point.
        self.impulse *= 0.88
        self.rubbing *= 0.95
        touched = set()
        for k, c in enumerate(data.contact):
            a, b = c.geom
            if (
                not model.geom_bodyid[a]
                or not model.geom_bodyid[b]
                or c.efc_address < 0
            ):
                continue
            if self.rotor[a] < 0 and self.rotor[b] < 0:
                continue
            mj.mj_contactForce(model, data, k, self.force)
            for g in (a, b):
                motor = self.rotor[g]
                if motor < 0 or data.ctrl[motor] < 0.025:
                    continue
                i, r = divmod(motor, 4)
                if self.failed[i, r]:
                    continue
                # Tip speed scales approximately with the square root of thrust.
                self.impulse[motor] += (
                    max(0, self.force[0]) * self.dt * np.sqrt(data.ctrl[motor] / 0.213)
                )
                # Several consecutive blade passes against another airframe can
                # jam the rotor even if the normal impact impulse is small.
                if motor not in touched and self.force[0] > 0.015:
                    self.rubbing[motor] += self.dt
                    touched.add(motor)
                severity = max(
                    self.impulse[motor] / self.JAM_IMPULSE, self.rubbing[motor] / 0.009
                )
                if severity < 1:
                    self.dip[i, r] = max(self.dip[i, r], 0.65 * severity)
                    continue
                self.failed[i, r] = True
                self.damaged[i] = True
                self.cutoff[i] = min(self.cutoff[i], data.time + self.CUTOFF_DELAY)
                data.ctrl[motor] = 0
                print(
                    f"Rotor strike at {data.time:.3f}s: drone {i + 1}, motor {r + 1} jammed"
                )

    def apply(self, power, now):
        power *= 1 - self.dip
        self.dip *= 0.87
        power[self.failed] = 0
        power[now >= self.cutoff] = 0


def demo(sim):
    """Cross two offset paths at hover height. No imposed rotation or forced damage."""
    pair = [0, 2]
    if not sim.radio.link[pair].all() or sim.radio.descending[pair].any():
        raise ValueError("Collision demo requires connected drones 1 and 3")
    sim.phase = "Collision demo / takeoff"
    sim.pad = True
    for i in pair:
        sim.radio.receive(i, sim.data.time, "takeoff")
    sim.flying[pair] = True
    sim.target[pair, 2] = 1.05
    sim.speed[pair] = 0.65
    sim.yaw_goal[pair] = [0, np.pi]
    sim.settle()
    sim.phase = "Collision demo / staging"
    for i, position in zip(pair, ([-0.55, 0.041], [0.55, -0.041])):
        if sim.radio.receive(i, sim.data.time, "go"):
            sim.target[i, :2] = position
    sim.settle()
    sim.sleep(0.65)
    sim.phase = "Collision demo / crossing"
    sim.speed[pair] = 0.95
    for direction in (1, -1, 1):
        for i, x in zip(pair, (0.55 * direction, -0.55 * direction)):
            if sim.radio.receive(i, sim.data.time, "go"):
                sim.target[i, 0] = x
        for _ in range(120):
            sim.sleep(0.02)
            if sim.damage.damaged.any():
                sim.sleep(2)
                return
