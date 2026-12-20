"""Local SDK2 motor bridge for the Unitree MuJoCo Go2 model."""

import math
import ctypes
import sys
import go2_motion as motion
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from unitree_sdk2py.idl.default import (
    unitree_go_msg_dds__LowCmd_ as LowCmd,
    unitree_go_msg_dds__LowState_ as LowState,
)
from unitree_sdk2py.utils.crc import CRC

MODEL = Path(__file__).resolve().parents[2] / "unitree_mujoco/unitree_robots/go2"
MODES = {
    "Stand": (0, 0),
    "Forward": (1, 0),
    "Reverse": (-1, 0),
    "Turn left": (0, 1),
    "Turn right": (0, -1),
}


def assemble(xml, files, fragments=(), templates=None):
    """Keep the aircraft first in the joint, body and actuator arrays."""
    world = ET.fromstring(xml)
    dog = ET.parse(MODEL / "go2.xml").getroot()
    # Tello uses degrees in MJCF, while Unitree's joint limits are radians.
    defaults = dog.find("default")
    for joint in defaults.iter("joint"):
        if "range" in joint.attrib:
            joint.set(
                "range",
                " ".join(
                    str(math.degrees(float(x))) for x in joint.get("range").split()
                ),
            )
    defaults.find(".//default[@class='collision']/geom").set("rgba", "0 0 0 0")
    world.append(defaults)
    for mesh in dog.findall("asset/mesh"):
        mesh.set("name", "go2_" + Path(mesh.get("file")).stem)
        mesh.set("file", str(MODEL / "assets" / mesh.get("file")))
    for geom in dog.findall(".//geom[@mesh]"):
        geom.set("mesh", "go2_" + geom.get("mesh"))
    dog.find("worldbody/body").set("pos", "-1.0 1.50 .293")
    base = dog.find("worldbody/body")
    ET.SubElement(
        base,
        "camera",
        name="go2_rgb",
        pos=".346 0 .018",
        xyaxes="0 -1 0 0 0 1",
        fovy="74",
        resolution="1280 720",
    )
    # Keep Unitree's primitives for gait/terrain contacts. Aircraft collide
    # with each moving mesh's convex hull, including the feet and head.
    # Bits: 1 room, 2 robot shell, 4 aircraft, 8 robot primitives.
    for geom in base.iter("geom"):
        if geom.get("class") == "visual":
            geom.attrib.update(contype="2", conaffinity="0")
        else:
            geom.attrib.update(contype="8", conaffinity="9")
    for aircraft in world.findall("worldbody/body"):
        for geom in aircraft.iter("geom"):
            if geom.get("contype", "1") != "0":
                geom.attrib.update(contype="4", conaffinity="7")
    for tag in ("asset", "worldbody", "actuator"):
        world.find(tag).extend(dog.find(tag))
    sensors = dog.find("sensor")
    for leg in ("FR", "FL", "RR", "RL"):
        ET.SubElement(sensors, "touch", name=leg + "_load", site=leg + "_sole")
        calf = world.find(f".//body[@name='{leg}_calf']")
        ET.SubElement(
            calf,
            "site",
            name=leg + "_sole",
            pos="-.002 0 -.213",
            size=".03",
            rgba="0 0 0 0",
        )
    world.append(sensors)
    if templates is not None:
        from tello_fracture import SplitScene
        templates.append(SplitScene(world, files))
    if fragments:
        from tello_fracture import separate
        separate(world.find("worldbody"), fragments)
        # Include gyroscopic velocity derivatives for spinning debris.
        world.find("option").set("integrator", "implicitfast")
    return mj.MjModel.from_xml_string(
        ET.tostring(world, encoding="unicode"), assets=files
    )


class PackedCRC(CRC):
    """Keep vendor packing and native CRC. Avoid building lists of words.

    Unitree 814556d passes each packed message through __Trans, then
    _crc_ctypes. This local adapter never modifies the SDK singleton.
    """

    def __new__(cls):
        return object.__new__(cls)

    def _CRC__Trans(self, packed):
        if sys.byteorder != "little" or self.platform != "Linux":
            return super()._CRC__Trans(packed)
        # The last word is the CRC field itself.
        return (ctypes.c_uint32 * (len(packed)//4-1)).from_buffer_copy(packed)

    def _crc_ctypes(self, words):
        if not isinstance(words,ctypes.Array):
            return super()._crc_ctypes(words)
        return self.crc_lib.crc32_core(words,len(words))


class Go2:
    """Synchronous SDK2 LowState -> gait -> LowCmd -> joint torque loop."""

    def __init__(self, model, data, mode):
        self.mode = mode
        self.drive = np.zeros(3)
        self.request = np.zeros(3)
        self.started = 0
        # Strapdown IMU. No framequat, robot position or base velocity.
        self.attitude = np.array([1., 0., 0., 0.])
        self.imu_tick = -1
        self.acc_lp = np.array([0., 0., 9.81])
        self.noise = np.random.default_rng(534).normal(size=(8192, 36))
        self.gyro_bias = np.array([.0005, -.0004, .0016])
        self.bind(model, data)
        for motor, q in zip(self.motors, [0, .89, -1.78]*4):
            data.qpos[model.jnt_qposadr[model.actuator_trnid[motor, 0]]] = q
        self.external = None
        self.dt = model.opt.timestep
        self._command, self._state = LowCmd(), LowState()
        self._state_dirty = self._command_dirty = True
        self.crc = PackedCRC()
        self.controller = None
        for msg in (self._command, self._state):
            msg.head = [0xFE, 0xEF]
            msg.level_flag = 0xFF

    def bind(self, model, data):
        """Refresh handles after structural changes without resetting the dog."""
        self.back = set(
            np.flatnonzero(
                (model.geom_bodyid == model.body("base_link").id)
                & (model.geom_contype == 2)
            )
        )
        # The SDK orders legs FR, FL, RR, RL. MJCF body order differs.
        names = [
            leg + "_" + joint
            for leg in ("FR", "FL", "RR", "RL")
            for joint in ("hip", "thigh", "calf")
        ]
        self.motors = [model.actuator(k).id for k in names]
        self.sensors = {
            s.name: data.sensor(s.name).data
            for s in (model.sensor(i) for i in range(model.nsensor))
        }
        self.encoders = [
            tuple(self.sensors[k + suffix] for suffix in ("_pos", "_vel", "_torque"))
            for k in names
        ]

    # The built-in gait and sensors share memory. Seal packets on public
    # access, before DDS serialization and before every custom controller.
    # Never re-seal an exposed packet just because a caller reads it again.
    @property
    def state(self):
        if self._state_dirty:
            self._state.crc = self.crc.Crc(self._state)
            self._state_dirty = False
        return self._state

    @property
    def command(self):
        if self._command_dirty:
            self._command.crc = self.crc.Crc(self._command)
            self._command_dirty = False
        return self._command

    def observe(self, data):
        self._sample(data)
        return self.state

    def _sample(self, data):
        self._state_dirty = True
        s = self._state
        s.tick = round(data.time * 1000) % (1 << 32)
        noise = self.noise[(s.tick * 173) % len(self.noise)]
        for i, (motor, (q, dq, tau)) in enumerate(zip(s.motor_state, self.encoders)):
            motor.q = round((float(q[0]) + .00023*noise[i])*4096)/4096
            motor.dq = round(float(dq[0]) + .009*noise[12+i], 3)
            motor.tau_est = round(float(tau[0]), 2)
            motor.mode = 1
        imu = s.imu_state
        gyro = np.clip(self.sensors["imu_gyro"] + self.gyro_bias + .003*noise[24:27], -34., 34.)
        acc = np.clip(self.sensors["imu_acc"] + .065*noise[27:30], -156., 156.)
        if self.imu_tick != s.tick:
            self.imu_tick = s.tick
            self.acc_lp += min(1., self.dt/.075)*(acc-self.acc_lp)
            w, x, y, z = self.attitude
            gravity = np.array([2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)])
            # Slow gravity correction. Reject impacts and free fall.
            norm = np.linalg.norm(self.acc_lp)
            correction = np.cross(self.acc_lp/norm, gravity)*.32 if 8.6 < norm < 11. else 0.
            mj.mju_quatIntegrate(self.attitude, gyro+correction, self.dt)
        imu.quaternion = self.attitude.tolist()
        imu.gyroscope = gyro.tolist()
        imu.accelerometer = acc.tolist()
        w, x, y, z = imu.quaternion
        imu.rpy = [
            math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)),
            math.asin(max(-1, min(1, 2 * (w * y - z * x)))),
            math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)),
        ]
        s.foot_force = [
            max(0, min(32767, round(float(self.sensors[k + "_load"][0])*(1+.025*noise[30+i]))))
            for i, k in enumerate(("FR", "FL", "RR", "RL"))
        ]

    def select(self, data, mode, xyz=None):
        if mode not in (*MODES, *motion.PROGRAMS, "Velocity", "Crouch", "Sit", "Damp"):
            raise ValueError(mode)
        self.mode = mode
        self.started = self._state.tick
        self.external = None
        if mode == "Velocity":
            self.request[:] = np.clip(
                np.asarray(xyz)[[0, 2, 1]] / [0.55, 1.25, 0.35], -1, 1
            )

    def gait(self, state):
        self._targets(state)
        return self.command

    def _targets(self, state):
        self._command_dirty = True
        # Diagonal trot, 60% stance. Only the motor drives move the free base.
        goal = motion.velocity(self, state.tick)
        if goal is None:
            goal = (*MODES.get(self.mode, (0, 0)), 0)
        # Three scalar rate limits at 500 Hz. Keep the same subtraction,
        # clipping and addition order without temporary numpy arrays.
        limit = 3 * self.dt
        for i, current in enumerate(self.drive.tolist()):
            delta = float(goal[i]) - current
            self.drive[i] = current + (limit if delta > limit else
                                       -limit if delta < -limit else delta)
        speed, yaw, lateral = self.drive.tolist()
        yaw = max(-1., min(1., yaw + .135*lateral + .04*speed))
        lift = min(1, 3 * (abs(speed) + abs(yaw) + abs(lateral)))
        stride = (0.136 if speed >= 0 else 0.193) * speed + 0.037 * lift + 0.012 * min(1, max(0, 5 * speed))
        elapsed = (state.tick - self.started) / 1000
        hand = (
            motion.handstand(state, elapsed)
            if self.mode == "Handstand"
            else None
        )
        for leg in range(4):
            side = 1 if leg % 2 else -1
            front = 1 if leg < 2 else -1
            phase = (state.tick * 0.0029 + (0.5 if side == front else 0)) % 1
            swing = max(0, (phase - 0.6) / 0.4)
            step = (
                0.5 - phase / 0.6
                if not swing
                else -0.5 + swing * swing * (3 - 2 * swing)
            )
            dx = (stride - side * 0.072 * yaw) * step
            dz = 0.27 - 0.038 * lift * math.sin(math.pi * swing)
            knee = -2 * math.acos(math.hypot(dx, dz) / 0.426)
            targets = (
                (front * 0.072 * yaw + 0.14 * lateral) * step / dz,
                -0.5 * knee - math.atan2(dx, dz),
                knee,
            )
            targets = motion.pose(self.mode, elapsed, front, targets)
            if hand is not None:
                targets = (0, *hand[:2]) if front > 0 else (0, *hand[2:])
            for axis, q in enumerate(targets):
                m = self._command.motor_cmd[leg * 3 + axis]
                m.mode, m.q, m.kp, m.kd = 1, float(q), 95.0, 3.0
                if self.mode == "Damp":
                    m.kp = 0.0

    def apply(self, data, cmd):
        if cmd.crc != self.crc.Crc(cmd):
            raise ValueError("Invalid SDK2 LowCmd CRC")
        self._drive(data, cmd)

    def _drive(self, data, cmd):
        for i, actuator in enumerate(self.motors):
            m, s = cmd.motor_cmd[i], self._state.motor_state[i]
            data.ctrl[actuator] = (
                m.tau + m.kp * (m.q - s.q) + m.kd * (m.dq - s.dq)
                if m.mode == 1
                else 0.0
            )

    def step(self, data):
        self._sample(data)
        if self.external is not None:
            if data.time - self.external[0] < 0.1:
                self.apply(data, self.external[1])
                return
            self.external = None
            self.mode = "Stand"
        if self.controller is None:
            self._targets(self._state)
            self._drive(data, self._command)
        else:
            self.apply(data, self.controller(self.state))
