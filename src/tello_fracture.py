"""Split the existing rigid airframe into free MuJoCo bodies at failed joints.

Part numbers 0..19 denote guards, 20..39 denote motor arms. Each free
fragment rotates about its own mass center and inherits the full twist.
Mass, stiffness and yield values are model assumptions, not coupon tests.
"""
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np


def parallel(mass, offset):
    return mass * (offset @ offset * np.eye(3) - np.outer(offset, offset))


def properties(part, hub):
    outward = hub / np.linalg.norm(hub)
    if part < 20:
        # A thin hoop segment with two lighter stays.
        mass, center = .0011, hub + .028*outward + [0, 0, .011]
        radii = [.022, .014, .024]
    else:
        mass, center = .0042, .91*hub + [0, 0, .002]
        radii = [.012, .015, .016]
    x, y, _ = outward
    basis = np.array([[x,-y,0], [y,x,0], [0,0,1]])
    inertia = basis @ np.diag(mass*np.square(radii)) @ basis.T
    return mass, mass*center, inertia + parallel(mass, center)


def inertia(body, moments):
    mass, first, tensor = moments
    center = first/mass
    local = tensor - parallel(mass, center)
    entries = local[[0,1,2,0,0,1], [0,1,2,1,2,2]]
    ET.SubElement(body, "inertial", mass=str(mass), pos=" ".join(map(str,center)),
                  fullinertia=" ".join(map(str,entries)))


def separate(world, fragments):
    """Move visual and collision geometry together. Preserve total spatial inertia."""
    for piece in fragments:
        body = ET.SubElement(world, "body", name=f"fragment{piece}")
        ET.SubElement(body, "freejoint")
    for index in range(1,6):
        parts = [p for p in fragments if p%20//4 == index-1]
        if not parts:
            continue
        core = world.find(f"body[@name='Tello{index}']")
        entry = core.find("inertial")
        mass = float(entry.get("mass"))
        center = np.fromstring(entry.get("pos"), sep=" ")
        tensor = np.diag(np.fromstring(entry.get("diaginertia"), sep=" "))
        remaining = (mass, mass*center, tensor+parallel(mass,center))
        core.remove(entry)
        for piece in parts:
            rotor = piece%4
            suffix = f"{index}_{rotor}"
            hub = np.fromstring(core.find(f"site[@name='motor{suffix}']").get("pos"), sep=" ")
            body = world.find(f"body[@name='fragment{piece}']")
            guard = ("rail", "visual_guard", "visual_brace", "cage")
            prefixes = guard if piece < 20 else ("arm", "hub", "disk", "spar", "prop")
            moments = properties(piece, hub)
            if piece >= 20 and piece-20 not in parts:
                # An intact guard stays on a severed arm.
                prefixes += guard
                moments = tuple(a+b for a,b in zip(moments, properties(piece-20,hub)))
            # A free joint at the old fuselage origin is many radii from
            # this gram-scale part. Integrating that orbit at high spin
            # injects translation and can destabilize the contact solve.
            center = moments[1] / moments[0]
            body.set("pos", " ".join(map(str, center)))
            frame = ET.SubElement(body, "frame", pos=" ".join(map(str, -center)))
            inertia(body, moments)
            body.find("inertial").set("pos", "0 0 0")
            remaining = tuple(a-b for a,b in zip(remaining, moments))
            for geom in core.findall("geom"):
                name = geom.get("name","")
                if not name.startswith(tuple(prefix+suffix for prefix in prefixes)):
                    continue
                if name == "arm"+suffix:
                    # Only the outboard section survives. The old proxy
                    # extended inside the fuselage and would inject energy.
                    geom.set("fromto", " ".join(map(str, np.r_[.68*hub,hub])))
                core.remove(geom)
                frame.append(geom)
        inertia(core, remaining)


class SplitScene:
    """Retain the parsed room and SDK robot. Only edit the aircraft that failed."""

    def __init__(self, xml, files):
        from copy import deepcopy
        self.source = deepcopy(xml)
        # GPU resources are held by the intact model. Keep texture indices,
        # without duplicating the 48 MiB illuminated print per fragment.
        tex = self.source.find(".//texture[@name='print']")
        tex.attrib.pop("file")
        tex.attrib.update(builtin="flat", width="2", height="2")
        self.source.find("option").set("integrator", "implicitfast")
        self.files = {k:v for k,v in files.items() if k != "pad.png"}
        self.order = ()
        self.spec = self.fresh()
        # Resolve mesh resources and prime the compiler before flight.
        self.spec.compile()

    def fresh(self):
        spec = mj.MjSpec.from_string(ET.tostring(self.source, encoding="unicode"), assets=self.files)
        spec.compiler.usethread = False
        return spec

    def compile(self, order):
        from copy import deepcopy
        if order[:len(self.order)] != self.order:
            # Reverse seeks and snapshot restore can undo or branch a break.
            self.spec, self.order = self.fresh(), ()
        spec = self.spec
        new = order[len(self.order):]
        touched = {p%20//4 + 1 for p in new}
        world = ET.Element("worldbody")
        for i in sorted(touched):
            world.append(deepcopy(self.source.find(f"worldbody/body[@name='Tello{i}']")))
        separate(world, tuple(p for p in order if p%20//4+1 in touched))
        for i in touched:
            core = spec.body(f"Tello{i}")
            entry = world.find(f"body[@name='Tello{i}']/inertial")
            core.mass = float(entry.get("mass"))
            core.ipos = np.fromstring(entry.get("pos"), sep=" ")
            core.inertia = [0.,0.,0.]
            core.fullinertia = np.fromstring(entry.get("fullinertia"), sep=" ")
        for p in new:
            node = world.find(f"body[@name='fragment{p}']")
            entry = node.find("inertial")
            part = spec.worldbody.add_body(name=node.get("name"),
                pos=np.fromstring(node.get("pos"),sep=" "), mass=float(entry.get("mass")),
                fullinertia=np.fromstring(entry.get("fullinertia"),sep=" "), ipos=[0.,0.,0.])
            part.explicitinertial = True
            part.add_freejoint()
            frame = part.add_frame(pos=-part.pos)
            for geom in node.iter("geom"):
                name = geom.get("name")
                spec.delete(spec.geom(name))
                attrs = {}
                for key, value in geom.attrib.items():
                    if key == "type":
                        attrs[key] = getattr(mj.mjtGeom, "mjGEOM_"+value.upper())
                    elif key == "mesh":
                        attrs["meshname"] = value
                    elif key in ("name","material"):
                        attrs[key] = value
                    elif key in ("group","contype","conaffinity"):
                        attrs[key] = int(value)
                    else:
                        values = np.fromstring(value, sep=" ")
                        if key == "size":
                            values = np.pad(values,(0,3-len(values)))
                        attrs[key] = values
                part.add_geom(**attrs).set_frame(frame)
        self.order = order
        return spec.compile()


def center_joint(model, body, qpos, qvel=None):
    """Shift an aircraft-origin pose and twist to the fragment COM in place."""
    joint = model.body_jntadr[body]
    a = model.jnt_qposadr[joint]
    rotation = np.empty(9)
    mj.mju_quat2Mat(rotation, qpos[a+3:a+7])
    R = rotation.reshape(3, 3)
    offset = model.body_pos[body]
    qpos[a:a+3] += R @ offset
    if qvel is not None:
        b = model.jnt_dofadr[joint]
        # Free joint linear velocity is world-frame, angular is body-frame.
        qvel[b:b+3] += R @ np.cross(qvel[b+3:b+6], offset)


def migrate(model, fragments, qpos, qvel=None):
    """Convert recordings written before fragment joints were centered."""
    for piece in fragments:
        center_joint(model, model.body(f"fragment{piece}").id, qpos, qvel)


def rebuild(s, order):
    """Append debris after the Go2. No new constraints or solver cost before impact."""
    order = tuple(order)
    if len(set(order)) != len(order) or any(type(i) is not int or not 0 <= i < 40 for i in order):
        raise ValueError("Invalid piece list")
    m = s.templates[0].compile(order) if order and s.templates else s.asset_set
    m.light_diffuse[:] = s.model.light_diffuse
    m.light_specular[:] = s.model.light_specular
    m.geom_group[(m.geom_group == 2) & (m.geom_rbound < .009)] = 5
    m.geom_solref[m.geom_bodyid == 0,1] = 1 - .48*s.config["bounce"]
    m.cam_fovy[:] = s.model.cam_fovy
    m.geom("pad_surface").matid[0] = s.model.geom("pad_surface").matid[0]
    d = mj.MjData(m)
    old = s.data
    d.time = old.time
    for key in ("qpos", "qvel", "ctrl", "qacc_warmstart", "xfrc_applied", "qfrc_applied"):
        src, dst = getattr(old,key), getattr(d,key)
        n = min(len(src),len(dst))
        dst[:n] = src[:n]
    for piece in order:
        i = piece%20//4
        dst = m.body(f"fragment{piece}").id
        src = s.model.body(f"fragment{piece}").id if piece in s.fragments else i+1
        q, v = s.model.jnt_qposadr[s.model.body_jntadr[src]], s.model.jnt_dofadr[s.model.body_jntadr[src]]
        j = m.body_jntadr[dst]
        a,b = m.jnt_qposadr[j],m.jnt_dofadr[j]
        d.qpos[a:a+7] = old.qpos[q:q+7]
        d.qvel[b:b+6] = old.qvel[v:v+6]
        if piece not in s.fragments:
            center_joint(m, dst, d.qpos, d.qvel)
    s.model, s.data, s.fragments = m, d, order
    s.xyz = d.qpos[:35].reshape(5,7)[:,:3]
    s.rates = d.qvel[:30].reshape(5,6)
    s.dog.bind(m,d)
    s.floor_ids = {0,m.geom("m12").id,*s.hw.surfaces,*s.dog.back}
    s.floor_ids.update(m.geom(f"slab_{i}").id for i in range(len(s.config.get("footprint",[]))))
    s.damage.bind(m)
    mj.mj_forward(m,d)


def release(m, d, piece, direction, energy):
    """Equal/opposite impulses at one world point, including both angular responses."""
    i, r = divmod(piece%20,4)
    part = m.body(f"fragment{piece}").id
    hub = m.site(f"motor{i+1}_{r}").pos
    root = d.xpos[i+1] + d.xmat[i+1].reshape(3,3) @ (hub if piece < 20 else .52*hub)
    impulse = np.zeros(m.nv)
    for body, sign in ((part,1), (i+1,-1)):
        mj.mj_applyFT(m,d,sign*direction,np.zeros(3),root,body,impulse)
    response = np.zeros_like(impulse)
    mj.mj_solveM(m,d,response[None,:],impulse[None,:])
    # Solve delta K = v.J + J^T inv(M) J / 2. Simultaneous failures
    # share the airframe, so its velocity may already include recoil.
    inverse_mass = impulse @ response
    relative = impulse @ d.qvel
    magnitude = (np.sqrt(relative**2+2*inverse_mass*energy)-relative)/inverse_mass
    d.qvel[:] += magnitude*response


def fracture(s, loads):
    rebuild(s, (*s.fragments, *loads))
    for piece,(direction, energy, peak) in loads.items():
        i,r = divmod(piece%20,4)
        arm = piece >= 20
        if arm:
            s.damage.failed[i,r] = s.damage.damaged[i] = True
            s.data.ctrl[piece-20] = s.hw.rpm[i,r] = s.power[i,r] = 0.
        release(s.model, s.data, piece, direction, energy)
        kind = "Arm" if arm else "Guard"
        s.notice = f"Drone {i+1} / {kind} {r+1} fractured ({peak:.1f} N equivalent)"
        s.net.log(i, "fracture", detail=s.notice)
        print(s.notice)


def accumulate(loads, m, d, contact, force, motor, rail):
    # MuJoCo reports the force on geom 2 in contact coordinates. Include
    # shear and moment about the actual mount, not just closing velocity.
    world = force @ contact.frame.reshape(3,3)
    i = motor//4 + 1
    hub = m.site_pos[m.actuator_trnid[motor,0]]
    offset = d.xmat[i].reshape(3,3) @ hub
    for part in ((motor, motor+20) if rail else (motor+20,)):
        root = d.xpos[i] + offset*(1 if part < 20 else .52)
        if part not in loads:
            loads[part] = np.zeros(6)
        wrench = loads[part]
        wrench[:3] += world
        wrench[3:] += np.cross(contact.pos-root, world)


def failures(loads):
    broken = {}
    for part, wrench in loads.items():
        # Equivalent load includes bending at the root. A direct axial
        # strike takes more force than a blow across the end of a lever.
        guard = part < 20
        limit, lever, stiffness = (18., .036, 5400.) if guard else (48., .039, 16500.)
        force = np.linalg.norm(wrench[:3])
        equivalent = np.hypot(force, np.linalg.norm(wrench[3:])/lever)
        if equivalent < limit or force < 1e-6:
            continue
        # Only part of the spring energy survives plastic deformation.
        # Cap deflection at yield even for a very large solver impulse.
        energy = .30 * limit**2 / (2*stiffness)
        broken[part] = (wrench[:3]/force, energy, equivalent)
    return broken
