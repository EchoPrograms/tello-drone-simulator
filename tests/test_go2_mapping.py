"""Exercise guest mapping on simulated scans without a network or Docker."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest

import numpy as np

import lab_config
from go2_sensors import pose_at, sweep
from tello_sim import SimFlight, COLORS, LAUNCH_X_CM

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "robot/examples"))
try:
    from map_rooms import Measurements
    from world_model import Explorer, World
finally:
    sys.path.pop(0)


class MappingTests(unittest.TestCase):
    def test_pose_pairing_and_reset(self):
        stream = Measurements()
        def stamp(ms):
            return NS(sec=0, nanosec=ms * 1000000)

        def state(ms):
            stream.state(NS(stamp=stamp(ms), position=[ms, 0, 0],
                            imu_state=NS(rpy=[0, 0, 0])))

        cloud = NS(header=NS(frame_id="utlidar_lidar", stamp=stamp(99)),
                   fields=[NS(name=k, offset=i * 4, datatype=7) for i, k in enumerate("xyz")],
                   point_step=12, is_bigendian=False, data=np.zeros(3, "<f4").tobytes())
        state(100)
        state(120)
        stream.scan(cloud)
        self.assertEqual(stream.read()[1][0], 100)
        state(500)
        stream.scan(cloud)
        self.assertIsNone(stream.read())
        state(0)
        with self.assertRaises(RuntimeError):
            stream.read()

    def test_turned_wall_export_and_unreachable_goal(self):
        pos = np.array([0., 0., .285])
        w = World(pos)
        cloud = np.tile([1.677, 0, 0], (24, 1))
        w.update(pos, [0, 0, np.pi / 2], cloud)
        with TemporaryDirectory() as tmp:
            w.save(tmp, [])
            self.assertTrue((Path(tmp) / "map.png").is_file())
            with np.load(Path(tmp) / "world.npz") as model:
                np.testing.assert_allclose(model["points_xyz"], [[0, 2, .2]], atol=1e-6)
                self.assertEqual(model["occupancy"][140, 120], 100)
                self.assertEqual(model["occupancy"][130, 120], 0)
                self.assertEqual(model["occupancy"][120, 140], -1)
        ex = Explorer()
        ex.swept = 2 * np.pi
        self.assertEqual(ex.command(w, 10), (0, 0, 0))
        self.assertTrue(ex.done)

    def test_apartment_scan(self):
        config = lab_config.defaults(COLORS)
        config.update(lab_config.room("Furnished apartment"), go2="Stand")
        lab_config.validate(config)
        s = SimFlight(None, NS(config=config, seed=42, cycles=1,
                               position="perfect", starts=LAUNCH_X_CM))
        s.sleep(.6)
        pos = s.data.body("base_link").xpos.copy()
        w = World(pos)
        for _ in range(5):
            previous = pose_at(s.data)
            s.sleep(.1)
            cloud, packet, start = sweep(s.model, s.data, previous=previous)
            self.assertEqual(packet.dtype.itemsize, 32)
            self.assertGreaterEqual(packet["time"].min(), 0)
            self.assertLessEqual(start + packet["time"].max(), s.data.time + 1e-7)
            self.assertTrue(np.all(np.diff(packet["time"]) >= 0))
            w.update(pos, s.dog.state.imu_state.rpy, cloud)
        free, occupied = w.layers()
        # The east opening at x=2.35 spans y=.58..2.38. Rays pass through
        # it and hit the far wall, while the partition below blocks them.
        x, y = w.cell([2.35, 1.5])
        self.assertTrue(free[y, x])
        self.assertFalse(occupied[y, x])
        self.assertTrue(occupied[y-21:y-11, x-2:x+2].any())
        self.assertTrue(occupied[:, x+35:].any())
        self.assertGreater(Explorer().command(w, 0)[2], 0)

    def test_bridge_packet_contains_only_controls_and_low_state(self):
        import json
        from go2_bridge import Guest
        guest = Guest(NS())
        guest.connected = True
        measured = b"low-state"
        guest.telemetry(NS(dog=NS(mode="Stand", state=NS(serialize=lambda: measured))))
        header, payload = guest.frames[b"S"].split(b"\n", 1)
        self.assertEqual(json.loads(header), [False, [0.]*4, False])
        self.assertEqual(payload, measured)
        guest.inhibit = True
        # Any forwarded command would require an engine.post method.
        guest.request('["Velocity",[0.2,0,0]]')
        guest.request('["low",""]')

    def test_stance_rejects_one_slipping_foot_and_resets(self):
        from unittest.mock import patch
        with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1]/"robot"), *sys.path]):
            from leg_odometry import Odometry
        estimator = Odometry()
        motors = [NS(q=a) for a in [0., .8, -1.6]*4]
        state = NS(tick=400, imu_state=NS(quaternion=[1,0,0,0], accelerometer=[0,0,9.81]),
                   motor_state=motors, foot_force=[30]*4)
        estimator.update(state)
        self.assertAlmostEqual(estimator.position[2], .023+.426*np.cos(.8))
        state.tick += 10
        motors[1].q += .15
        estimator.update(state)
        self.assertLess(np.linalg.norm(estimator.velocity), .02)
        state.tick = 0
        estimator.update(state)
        np.testing.assert_array_equal(estimator.position[:2], [0., 0.])

    def test_padded_big_endian_cloud_and_deskew(self):
        from lidar_io import decode, deskew
        import struct
        row = struct.pack(">3f12xf8x", 1., 2., 3., 0.)
        msg = NS(width=1, height=2, point_step=32, row_step=36, is_bigendian=True,
                 fields=[NS(name=k, offset=i, datatype=7) for k,i in zip(("x","y","z","time"),(0,4,8,24))],
                 data=row+struct.pack(">3f12xf8x", 1., 2., 3., .1))
        xyz, times = decode(msg)
        history = [(t, [t,0,0], [0,0,0]) for t in (0.,.1)]
        _, _, cloud = deskew(xyz, times, history, 0., np.zeros(3))
        np.testing.assert_allclose(cloud[:,0], [.9,1.], atol=.005)
        msg.data = row
        with self.assertRaises(ValueError):
            decode(msg)

    def test_braking_corridor(self):
        from map_rooms import hazard
        pos, rpy = np.array([0.,0.,.3]), np.zeros(3)
        points = np.tile([.26,0.,0.], (5,1))
        self.assertTrue(hazard(points, pos, rpy, [.34,0.,0.]))
        self.assertFalse(hazard(points, pos, rpy, [0.,0.,.5]))
        points[:,2] = -.22
        self.assertFalse(hazard(points, pos, rpy, [.34,0.,0.]))

    def test_manual_arrow_mix_and_release(self):
        from unittest.mock import Mock, patch
        from go2_panel import Panel, Q
        panel = NS(mode=NS(currentIndex=lambda: 1), pad=Mock(), last_control=0.,
                   keys={Q.Qt.Key_Up, Q.Qt.Key_Left, ord("A")}, guest=NS(),
                   can_drive=lambda: True, engine=Mock(), stand=Mock())
        with patch("go2_panel.W.QApplication.keyboardModifiers", return_value=Q.Qt.NoModifier):
            Panel.control(panel, 1.)
            vector = panel.engine.post.call_args.args[2]
            np.testing.assert_allclose(vector, [.55/np.sqrt(2),.35/np.sqrt(2),1.25])
            panel.keys.clear()
            Panel.control(panel, 2.)
            panel.stand.assert_called_once()
