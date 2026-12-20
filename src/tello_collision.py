"""Local MuJoCo propeller strike approximation and five-aircraft crash test."""

import mujoco as mj
import numpy as np
import lab_kernels
from tello_dynamics import RESERVE


class RotorDamage:
    # Tunable simulation assumptions, not measured Tello failure limits.
    JAM_IMPULSE = 0.002  # N s at nominal hover power

    def __init__(self, model):
        self.structural = False
        self.failed = np.zeros((5, 4), bool)
        self.damaged = np.zeros(5, bool)
        self.settled = np.zeros(5)
        self.dip = np.zeros((5, 4))
        self.impulse = np.zeros(20)
        self.rubbing = np.zeros(20)
        self.force = np.zeros(6)
        self.dt = model.opt.timestep
        self.contacts_now = set()
        self.bind(model)

    def bind(self, model):
        self.rotor = np.full(model.ngeom, -1, dtype=int)
        self.members = np.full(model.ngeom, -1, dtype=int)
        if hasattr(self, "rails"):
            self.rails.fill(-1)
        for i in range(5):
            for r in range(4):
                motor = 4*i + r
                suffix = f"{i+1}_{r}"
                disk = model.geom("disk"+suffix).id
                if model.geom_bodyid[disk] != i+1:
                    continue
                self.rotor[disk] = motor
                if not hasattr(self, "rails"):
                    continue
                for k in range(5):
                    rail = model.geom(f"rail{suffix}_{k}").id
                    if model.geom_bodyid[rail] == i+1:
                        self.rails[rail] = motor
                if self.structural:
                    for prefix in ("arm", "hub", "disk"):
                        self.members[model.geom(prefix+suffix).id] = motor
        self.hubs = model.site_pos[model.actuator_trnid[:20,0]]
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
        self.always = cross | sensitive[:,None] | sensitive
        structural = self.members >= 0
        self.relevant = self.always | structural[:,None] | structural
        self.pyramidal = model.opt.cone == mj.mjtCone.mjCONE_PYRAMIDAL

    def enable_guards(self,model,structural=False):
        self.structural = structural
        self.rails=np.full(model.ngeom,-1)
        self.guard_load=np.zeros((5,4))
        self.bind(model)

    def contacts(self, model, data):
        # Read solver impulses every physics step. Sum the manifold, not just its first point.
        decay = 0.88 ** (self.dt / .002)
        slip = 0.95 ** (self.dt / .002)
        self.contacts_now = set()
        contacts = data.contact
        ids = getattr(contacts, "geom", None)
        if lab_kernels.native and ids is not None and ids.dtype == np.int32:
            # In a 3D pyramidal contact, the four edge forces sum to the
            # normal load. Filter quiet hub-floor contacts after solving.
            extra = (self.always,contacts.efc_address,contacts.dim,data.efc_force) if (
                self.structural and self.pyramidal) else ()
            indices = lab_kernels.native.contacts(
                ids, self.relevant, self.impulse, self.rubbing, decay, slip, *extra
            )
        else:
            self.impulse *= decay
            self.rubbing *= slip
            if not len(contacts):
                return
            indices = (range(len(contacts)) if ids is None else
                       np.flatnonzero(self.relevant[ids[:, 0], ids[:, 1]]))
        if not len(indices):
            return
        if self.structural and ids is not None:
            # The landing feet share a flat touchdown. The rigid contact
            # solver's peak reaction is not a localized arm bending load.
            # Filter only upward static support in the damage path. A wall,
            # moving body or a top load still acts on the same aircraft.
            ix = np.asarray(indices)
            bodies = model.geom_bodyid[ids[ix]]
            world = (bodies[:, 0] == 0) | (bodies[:, 1] == 0)
            if world.any():
                normal_z = contacts.frame[ix, 2] * np.where(bodies[:, 0] == 0, 1., -1.)
                body = bodies.max(axis=1)
                flat = (body <= 5) & (data.xmat[body, 8] >= .9781476)  # within 12 degrees
                indices = ix[~(world & flat & (normal_z > .995))]
                if not len(indices):
                    return
        touched = set()
        loads = {}
        if self.structural and len(indices) >= 3 and hasattr(lab_kernels.native, "wrenches"):
            # One call per manifold point. Leave friction cone decoding to
            # MuJoCo, then batch world transforms and root bending moments.
            ix = np.asarray(indices)
            ix = ix[contacts.efc_address[ix] >= 0]
            if not len(ix):
                return
            pairs = ids[ix]
            bodies = model.geom_bodyid[pairs]
            self.contacts_now = {(min(u,v),max(u,v)) for u,v in bodies.tolist()
                                 if u and v and u != v}
            forces = np.empty((len(ix),6))
            for k, dest in zip(ix,forces):
                mj.mj_contactForce(model,data,k,dest)
            loads = lab_kernels.native.wrenches(
                pairs, contacts.pos[ix], contacts.frame[ix], forces,
                self.rails, self.members, self.guard_load, self.hubs,
                data.xpos[1:6], data.xmat[1:6], self.dt)
            # Only powered rotor strikes need ESC bookkeeping below.
            motors = self.rotor[pairs]
            powered = (data.ctrl[:20] >= .025) & ~self.failed.ravel()
            rows = np.flatnonzero(((motors >= 0) & powered[motors]).any(axis=1))
            for row in rows:
                self.strike(data, pairs[row], forces[row,0], touched)
        else:
            for k in indices:
                c = contacts[k]
                if c.efc_address < 0:
                    continue
                a, b = c.geom
                u, v = int(model.geom_bodyid[a]), int(model.geom_bodyid[b])
                if 0 < min(u,v) <= 5 and u != v:
                    self.contacts_now.add((min(u,v), max(u,v)))
                if hasattr(self,"rails"):
                    if max(self.rails[a],self.rails[b],self.members[a],self.members[b]) < 0:
                        continue
                    mj.mj_contactForce(model,data,k,self.force)
                    for g, sign in ((a,-1),(b,1)):
                        rail = self.rails[g]
                        if rail >= 0:
                            self.guard_load.flat[rail] = min(1,self.guard_load.flat[rail]+max(0,self.force[0]-.2)*self.dt*32)
                        motor = max(rail,self.members[g])
                        if self.structural and motor >= 0 and self.force[0] > .45:
                            from tello_fracture import accumulate
                            accumulate(loads, model, data, c, sign*self.force[:3], int(motor), rail >= 0)
                elif not u or not v:
                    continue
                else:
                    mj.mj_contactForce(model,data,k,self.force)
                if self.rotor[a] >= 0 or self.rotor[b] >= 0:
                    self.strike(data, c.geom, self.force[0], touched)
        if loads:
            from tello_fracture import failures
            return failures(loads)

    def strike(self, data, pair, normal, touched):
        for g in pair:
            motor = self.rotor[g]
            if motor < 0 or data.ctrl[motor] < 0.025:
                continue
            i, r = divmod(motor, 4)
            if self.failed[i, r]:
                continue
            # Tip speed scales approximately with the square root of thrust.
            self.impulse[motor] += (
                max(0, normal) * self.dt * np.sqrt(data.ctrl[motor] / 0.213)
            )
            # Several consecutive blade passes against another airframe can
            # jam the rotor even if the normal impact impulse is small.
            if motor not in touched and normal > 0.015:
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
            data.ctrl[motor] = 0
            print(
                f"Rotor strike at {data.time:.3f}s: drone {i + 1}, motor {r + 1} jammed"
            )

    def recoverable(self, sim, i):
        return self.structural and not any(p >= 20 and (p-20)//4 == i for p in sim.fragments)

    def notice(self, sim, i=None):
        if i is None:
            if not self.damaged.any():
                return "Rotors clear / ready for takeoff"
            i = np.flatnonzero(self.damaged)[0]
        if self.recoverable(sim, i):
            return "Motor jam / settle upright with rotors clear (P to reposition)"
        return "Rotor damage / reduced thrust (R to repair)"

    def recover_jams(self, sim):
        """Clear temporary mechanical jams only after an unobstructed touchdown."""
        d, m = sim.data, sim.model
        for i in np.flatnonzero(self.damaged & ~sim.flying):
            if not self.recoverable(sim, i):
                continue
            supported = False
            if (d.xmat[i+1, 8] > .94 and np.linalg.norm(sim.rates[i,:3]) < .08
                    and np.linalg.norm(sim.rates[i,3:]) < .5):
                for c in d.contact:
                    if c.efc_address < 0:
                        continue
                    a, b = c.geom
                    if m.geom_bodyid[a] == i+1:
                        own, normal = a, -c.frame[2]
                    elif m.geom_bodyid[b] == i+1:
                        own, normal = b, c.frame[2]
                    else:
                        continue
                    if self.rotor[own] >= 0:
                        supported = False
                        break
                    supported |= normal > .7
            self.settled[i] = self.settled[i] + sim.stride*self.dt if supported else 0.
            if self.settled[i] < .35:
                continue
            # Preserve blade wear, guard deformation and all detached bodies.
            self.failed[i] = self.damaged[i] = False
            self.settled[i] = 0.
            self.impulse[4*i:4*i+4] = self.rubbing[4*i:4*i+4] = 0.
            sim.notice = f"Drone {i+1} / rotors clear, ready for takeoff"
            sim.net.log(i, "rotors clear", detail=sim.notice)

    def apply(self, power, now):
        power *= 1 - self.dip
        self.dip *= 0.87
        power[self.failed] = 0


RACE = "Crash test / random flight"
MAX_SPEED = 8.0


def steer(sim, i, point):
    """Full stick toward a mat waypoint, using onboard estimates for turn lead."""
    delta = point - sim.air.position[i,:2]
    velocity = sim.air.velocity[i,:2]
    # Account for braking distance at the manual controller's acceleration
    # limit and motor lag. No geofence or correction from physical position.
    aim = delta - velocity * (.09 + np.linalg.norm(velocity) / (2 * 5.7))
    sim.stick_xy[i] = MAX_SPEED * aim / max(np.linalg.norm(aim), 1e-6)
    sim.stick_limit[i] = 5.7
    sim.stick_until[i] = sim.data.time + .15


def demo(sim):
    """Continue past crashes until the operator intervenes."""
    sim.pad = True
    sim.fleet(5)
    sim.start_keepalive()
    previous = sim.external_control
    sim.external_control = True  # Stay live even when the last aircraft lands.
    try:
        sim.phase = "Crash test / takeoff"
        for i in range(5):
            if not sim.flying[i] and sim.radio.link[i] and not sim.radio.descending[i]:
                sim.net.submit(i, "takeoff")
        sim.wait_network()
        sim.target[sim.flying & ~sim.radio.descending,2] = sim.launch_height
        sim.phase = RACE
        fly_random_legs(sim)
    finally:
        sim.external_control = previous
        sim.phase = "Crash test / stopping"
        sim.stick_until.fill(0.)
        for i in range(5):
            sim.net.cancel(i)


def fly_random_legs(sim):
    # Keep random route selection separate from the plant's noise stream.
    rng = np.random.default_rng([sim.scenario_seed, sim.ticks])
    goals = np.zeros((5,2))
    expires = np.zeros(5)
    retry = np.full(5, sim.data.time + 2.)
    while True:
        now = sim.data.time
        for i in range(5):
            if sim.radio.descending[i]:
                continue
            if not sim.flying[i]:
                if (now >= retry[i] and sim.radio.link[i] and sim.air.charge[i] > RESERVE
                        and sim.radio.reason[i] in ("", "excessive tilt or rotation")
                        and not sim.net.active[i] and not sim.net.queues[i]):
                    sim.net.submit(i, "takeoff")
                    retry[i] = now + 2.
                continue
            retry[i] = now + 2.
            if sim.net.active[i] or not sim.radio.link[i]:
                continue
            pos = sim.air.position[i,:2]
            if now >= expires[i] or np.linalg.norm(goals[i]-pos) < .22:
                # Avoid tiny legs. Redraw independently on arrival or a miss.
                for _ in range(12):
                    goals[i] = rng.uniform(-1.3, 1.3, 2)
                    if np.linalg.norm(goals[i]-pos) >= 1.:
                        break
                expires[i] = now + 2.
                sim.net.log(i, "crash test goal", detail=(*goals[i].round(3).tolist(), MAX_SPEED))
            sim.net.send(i, "race", goals[i].tolist())
        sim.sleep(.04)
