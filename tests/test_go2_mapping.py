"""Exercise guest mapping on simulated scans without a network or Docker."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest

import numpy as np

import lab_config
from go2_sensors import scan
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
        w.update(pos, s.dog.state.imu_state.rpy, scan(s.model, s.data))
        free, occupied = w.layers()
        # The east opening at x=2 spans y=.5..2.5. Rays pass through
        # it and hit the far wall, while the partition below blocks them.
        x, y = w.cell([2, 1.5])
        self.assertTrue(free[y, x])
        self.assertFalse(occupied[y, x])
        self.assertTrue(occupied[y-21:y-11, x-1:x+2].any())
        self.assertTrue(occupied[:, x+35:].any())
        self.assertGreater(Explorer().command(w, 0)[2], 0)
