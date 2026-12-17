"""Local SDK2 motor bridge for the Unitree MuJoCo Go2 model."""

import math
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


def assemble(xml, files):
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
    return mj.MjModel.from_xml_string(
        ET.tostring(world, encoding="unicode"), assets=files
    )


class Go2:
    """Synchronous SDK2 LowState -> gait -> LowCmd -> joint torque loop."""

    def __init__(self, model, data, mode):
        self.mode = mode
        self.drive = np.zeros(2)
        self.dt = model.opt.timestep
        self.command, self.state = LowCmd(), LowState()
        self.crc = CRC()
        # Experiments may supply a synchronous LowState_ -> LowCmd_ callable.
        self.controller = None
        for msg in (self.command, self.state):
            msg.head = [0xFE, 0xEF]
            msg.level_flag = 0xFF
        # The SDK orders legs FR, FL, RR, RL. MJCF body order differs.
        names = [
            leg + "_" + joint
            for leg in ("FR", "FL", "RR", "RL")
            for joint in ("hip", "thigh", "calf")
        ]
        self.motors = [model.actuator(k).id for k in names]
        for k, q in zip(names, [0, 0.89, -1.78] * 4):
            data.joint(k + "_joint").qpos[0] = q
        self.sensors = {
            s.name: data.sensor(s.name).data
            for s in (model.sensor(i) for i in range(model.nsensor))
        }
        self.encoders = [
            tuple(self.sensors[k + suffix] for suffix in ("_pos", "_vel", "_torque"))
            for k in names
        ]

    def observe(self, data):
        s = self.state
        s.tick = round(data.time * 1000) % (1 << 32)
        for motor, (q, dq, tau) in zip(s.motor_state, self.encoders):
            motor.q, motor.dq, motor.tau_est = float(q[0]), float(dq[0]), float(tau[0])
            motor.mode = 1
        imu = s.imu_state
        imu.quaternion = self.sensors["imu_quat"].tolist()
        imu.gyroscope = self.sensors["imu_gyro"].tolist()
        imu.accelerometer = self.sensors["imu_acc"].tolist()
        w, x, y, z = imu.quaternion
        imu.rpy = [
            math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)),
            math.asin(max(-1, min(1, 2 * (w * y - z * x)))),
            math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)),
        ]
        s.foot_force = [
            min(32767, round(float(self.sensors[k + "_load"][0])))
            for k in ("FR", "FL", "RR", "RL")
        ]
        s.crc = self.crc.Crc(s)
        return s

    def gait(self, state):
        # Diagonal trot, 60% stance. Only the motor drives move the free base.
        self.drive += np.clip(MODES[self.mode] - self.drive, -3 * self.dt, 3 * self.dt)
        speed, yaw = self.drive
        lift = min(1, abs(speed) + abs(yaw))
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
            dx = (0.115 * speed - side * 0.055 * yaw) * step
            dz = 0.27 - 0.038 * lift * math.sin(math.pi * swing)
            knee = -2 * math.acos(math.hypot(dx, dz) / 0.426)
            targets = (
                front * 0.055 * yaw * step / dz,
                -0.5 * knee - math.atan2(dx, dz),
                knee,
            )
            for axis, q in enumerate(targets):
                m = self.command.motor_cmd[leg * 3 + axis]
                m.mode, m.q, m.kp, m.kd = 1, float(q), 95.0, 3.0
        self.command.crc = self.crc.Crc(self.command)
        return self.command

    def apply(self, data, cmd):
        if cmd.crc != self.crc.Crc(cmd):
            raise ValueError("Invalid SDK2 LowCmd CRC")
        for i, actuator in enumerate(self.motors):
            m, s = cmd.motor_cmd[i], self.state.motor_state[i]
            data.ctrl[actuator] = (
                m.tau + m.kp * (m.q - s.q) + m.kd * (m.dq - s.dq)
                if m.mode == 1
                else 0.0
            )

    def step(self, data):
        state = self.observe(data)
        cmd = self.gait(state) if self.controller is None else self.controller(state)
        self.apply(data, cmd)
