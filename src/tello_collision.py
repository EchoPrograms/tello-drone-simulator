"""Local MuJoCo propeller strike approximation and two-aircraft demonstration."""

import mujoco as mj
import numpy as np
import lab_kernels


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
        self.contacts_now = set()
        self._prepare_pairs(model)

    def _prepare_pairs(self,model):
        # Precompute the exact narrow-phase bookkeeping filter. All MuJoCo
        # contacts still reach the solver. Only damage/event handling is sparse.
        bodies = model.geom_bodyid
        air = (bodies > 0) & (bodies <= 5)
        cross = (bodies[:,None] != bodies) & ((air[:,None] & (bodies>0)) |
                                             ((bodies[:,None]>0) & air))
        sensitive = self.rotor >= 0
        if hasattr(self,"rails"):
            sensitive |= self.rails >= 0
        self.relevant = cross | sensitive[:,None] | sensitive

    def enable_guards(self,model):
        self.rails=np.full(model.ngeom,-1)
        self.guard_load=np.zeros((5,4))
        for i in range(5):
            for r in range(4):
                for k in range(5):self.rails[model.geom(f"rail{i+1}_{r}_{k}").id]=4*i+r

        self._prepare_pairs(model)

    def contacts(self, model, data):
        # Read solver impulses every physics step. Sum the manifold, not just its first point.
        decay = 0.88 ** (self.dt / .002)
        slip = 0.95 ** (self.dt / .002)
        self.contacts_now = set()
        contacts = data.contact
        ids = getattr(contacts, "geom", None)
        if lab_kernels.native and ids is not None and ids.dtype == np.int32:
            indices = lab_kernels.native.contacts(
                ids, self.relevant, self.impulse, self.rubbing, decay, slip
            )
        else:
            self.impulse *= decay
            self.rubbing *= slip
            if not len(contacts):
                return
            indices = (range(len(contacts)) if ids is None else
                       np.flatnonzero(self.relevant[ids[:, 0], ids[:, 1]]))
        touched = set()
        for k in indices:
            c = contacts[k]
            a, b = c.geom
            if c.efc_address >= 0:
                u, v = int(model.geom_bodyid[a]), int(model.geom_bodyid[b])
                # Robot self-contact and footfalls have no aircraft endpoint.
                if 0 < min(u,v) <= 5 and u != v:
                    self.contacts_now.add((min(u,v), max(u,v)))
            if hasattr(self,"rails") and c.efc_address>=0:
                for g in (a,b):
                    j=int(self.rails[g])
                    if j<0:continue
                    mj.mj_contactForce(model,data,k,self.force)
                    # Permanent crush fraction from normal impulse over the yield threshold.
                    self.guard_load.flat[j]=min(1,self.guard_load.flat[j]+max(0,self.force[0]-.2)*self.dt*32)
                if self.rotor[a]<0 and self.rotor[b]<0:continue
            elif (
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
    sim.speed[pair] = .65
    for i in pair:
        if not sim.flying[i]:
            sim.net.submit(i,"takeoff")
    sim.wait_network()
    sim.yaw_goal[pair] = [0, np.pi]
    sim.phase = "Collision demo / staging"
    for i, sign in zip(pair, (1,-1)):
        sim.net.submit(i,"go",-55*sign,4*sign,105 if i==0 else 107,65)
    sim.wait_network()
    sim.sleep(.65)
    sim.phase = "Collision demo / crossing"
    for direction in (1, -1, 1):
        for i, sign in zip(pair, (1,-1)):
            sim.net.submit(i,"go",55*direction*sign,4*sign,105 if i==0 else 107,95)
        for _ in range(120):
            sim.sleep(0.02)
            if sim.damage.damaged.any():
                sim.sleep(2)
                return
