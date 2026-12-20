"""Shared-scene regression tests. Run with the local Go2 workspace dependencies."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import mujoco as mj
import numpy as np

import lab_config
from lab_engine import snapshot
from lab_playback import Playback
from lab_snapshot import save_state, restore
from tello_body import Blades
from tello_research import Recorder
from tello_sim import SimFlight, COLORS


def setup():
    config = lab_config.defaults(COLORS)
    config["go2"] = "Stand"
    args = SimpleNamespace(
        seed=42, position="perfect", config=config, network="clean", cycles=1
    )
    return SimFlight(None, args), args


class Go2Test(unittest.TestCase):
    def test_guest_motor_packet(self):
        import base64
        import json
        from go2_bridge import Guest

        s, _ = setup()
        s.sleep(0.1)
        events = []
        bridge = Guest(SimpleNamespace(post=lambda *args: events.append(args)))
        cmd = s.dog.command
        packet = base64.b64encode(cmd.serialize()).decode()
        bridge.request(json.dumps(["low", packet]))
        [(name, received)] = events
        self.assertEqual(name, "lowcmd")
        self.assertEqual(received.crc, s.dog.crc.Crc(received))
        self.assertEqual(received.serialize(), cmd.serialize())

    def test_sdk_loop(self):
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowState_, LowCmd_

        s, _ = setup()
        d = s.dog
        s.sleep(0.5)
        self.assertIsInstance(d.state, LowState_)
        self.assertIsInstance(d.command, LowCmd_)
        from unitree_sdk2py.utils.crc import CRC
        for msg in (d.state,d.command):
            self.assertEqual(msg.crc,CRC().Crc(msg))
        self.assertTrue(all(x > 0 for x in d.state.foot_force))
        self.assertEqual(d.state.crc, d.crc.Crc(d.state))
        self.assertGreater(s.data.qpos[37], 0.25)
        self.assertFalse(s.damage.contacts_now)
        np.testing.assert_equal(s.data.ctrl[:20], 0)
        d.command.motor_cmd[0].q += 0.5
        with self.assertRaises(ValueError):
            d.apply(s.data, d.command)
        d.controller = lambda state: LowCmd_.deserialize(d.gait(state).serialize())
        d.mode = "Forward"
        x = s.data.qpos[35]
        s.sleep(1.4)
        self.assertGreater(s.data.qpos[35] - x, 0.15)
        self.assertLess(abs(s.dog.state.imu_state.rpy[0]), 0.15)
        self.assertFalse(s.damage.contacts_now)
        self.assertTrue(np.isfinite(s.data.qpos).all())
        Blades(s.model).update(s.data)

    def test_aircraft_hits_dog(self):
        s, _ = setup()
        s.xyz[0] = s.data.qpos[35:38] + [0, 0, 0.06]
        mj.mj_forward(s.model, s.data)
        s.sleep(0.002)
        self.assertTrue(
            any(
                e[1] == 1 and e[3] == "aircraft contact" and "Go2" in e[5]
                for e in s.net.history
            )
        )

    def test_recording_and_snapshot(self):
        s, args = setup()
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            rec = s.recorder = Recorder(path, s, args, "test", "centralized", [])
            s.dog.mode = "Turn left"
            s.sleep(0.4)
            s.recorder = None
            rec.close(s)
            playback = Playback(path)
            f = playback.get(playback.n - 1)
            self.assertEqual(f.q.shape, (54,))
            self.assertEqual(f.ctrl.shape, (32,))
            self.assertEqual(f.pos.shape, (5, 3))
            self.assertEqual(snapshot(s).gait, "Turn left")
            save_state(s, path / "state.json")
            s.sleep(0.2)
            expected = s.data.qpos.copy()
            s.dog.mode = "Reverse"
            restore(s, path / "state.json")
            self.assertEqual(s.dog.mode, "Turn left")
            s.sleep(0.2)
            np.testing.assert_allclose(expected, s.data.qpos, atol=1e-7)


class Go2DemoTest(unittest.TestCase):
    def test_unassisted_handstand_and_jump(self):
        s, _ = setup()
        s.sleep(0.6)
        s.dog.select(s.data, "Handstand")
        s.sleep(0.8)
        self.assertGreater(s.dog.state.imu_state.rpy[1], 1.28)
        self.assertGreater(min(s.dog.state.foot_force[:2]), 30)
        self.assertEqual(s.dog.state.foot_force[2:], [0, 0])
        np.testing.assert_equal(s.data.xfrc_applied[6:], 0)
        np.testing.assert_equal(s.data.qfrc_applied[30:], 0)
        s.sleep(1.5)
        self.assertEqual(s.dog.mode, "Stand")
        self.assertLess(abs(s.dog.state.imu_state.rpy[1]), 0.1)
        s.dog.select(s.data, "Jump")
        s.sleep(0.6)
        self.assertGreater(s.data.qpos[37], 0.45)
        self.assertEqual(sum(s.dog.state.foot_force), 0)
        s.sleep(1.2)
        self.assertGreater(min(s.dog.state.foot_force), 5)

    def test_head_lidar_and_collision_filters(self):
        from go2_sensors import scan

        s, _ = setup()
        m = s.model
        s.sleep(0.4)
        points = scan(m, s.data)
        self.assertGreater(len(points), 500)
        self.assertEqual(points.shape[1], 3)
        self.assertTrue(np.all(np.linalg.norm(points, axis=1) < 30.1))
        self.assertEqual(m.camera("go2_rgb").bodyid[0], m.body("base_link").id)
        shell = (m.geom_bodyid > 5) & (m.geom_type == mj.mjtGeom.mjGEOM_MESH)
        self.assertGreater(shell.sum(), 30)
        for i in range(1, 6):
            parts = (m.geom_bodyid == i) & (m.geom_contype != 0)
            self.assertGreater(parts.sum(), 12)
            self.assertTrue(
                np.all(m.geom_conaffinity[parts, None] & m.geom_contype[shell])
            )
        for body in ("base_link", "FL_hip", "FR_thigh", "RR_calf", "RL_calf"):
            geom = np.flatnonzero(shell & (m.geom_bodyid == m.body(body).id))[-1]
            s.xyz[0] = s.data.geom_xpos[geom]
            mj.mj_forward(m, s.data)
            self.assertTrue(
                any(
                    geom in c.geom and 1 in m.geom_bodyid[c.geom]
                    for c in s.data.contact
                ),
                body,
            )

    def test_camera_dock_rejects_blank_and_perfect_mode(self):
        from go2_dock import dock, inspect_bay

        s, _ = setup()
        blank = np.zeros((240, 320), np.uint8)
        self.assertIsNone(inspect_bay(blank, np.eye(3), 1.42, s.camera.K))
        with self.assertRaisesRegex(ValueError, "Realistic"):
            dock(s)
        self.assertFalse(s.flying.any())

    def test_dock_on_bare_back(self):
        from go2_motion import dock

        s, _ = setup()
        s.configure_position("realistic", s.hfov)
        s.sleep(0.5)
        dock(s)
        self.assertTrue(any(row[3] == "Dock bay confirmed" for row in s.net.history))
        self.assertIn("estimated dock", s.notice)
        s.sleep(1)
        self.assertFalse(s.flying.any())
        self.assertFalse(s.damage.damaged.any())
        self.assertTrue(
            any(
                s.dog.back.intersection(c.geom) and 1 in s.model.geom_bodyid[c.geom]
                for c in s.data.contact
            )
        )
        for geom in s.dog.back:
            self.assertEqual(s.model.geom_type[geom], mj.mjtGeom.mjGEOM_MESH)

    def test_velocity_timeout(self):
        s, _ = setup()
        s.sleep(0.6)
        x = s.data.qpos[35]
        for _ in range(8):
            s.dog.select(s.data, "Velocity", (0.35, 0, 0))
            s.sleep(0.15)
        self.assertGreater(s.data.qpos[35] - x, 0.16)
        s.sleep(0.8)
        self.assertEqual(s.dog.mode, "Stand")
