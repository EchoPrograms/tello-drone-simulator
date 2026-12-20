"""Offline Go2 flyby checks."""

import unittest

import numpy as np
from test_go2 import setup

from go2_circle import Show, demo
from tello_launch import CIRCLE, resolve
from tello_settings import defaults, lab_routines


class CircleTest(unittest.TestCase):
    def test_layout_upgrade_and_removal(self):
        data = lab_routines(defaults(["arrow"]))
        self.assertNotIn(CIRCLE, [item["file"] for item in data["scripts"]])
        for _ in range(2):
            lab_routines(data, True)
        (item,) = [item for item in data["scripts"] if item["file"] == CIRCLE]
        self.assertEqual(resolve(item, "centralized")[0], "circle-flyby")
        data["scripts"].remove(item)
        lab_routines(data, True)
        self.assertNotIn(item, data["scripts"])

    def test_flyby_leaves_camera_scene_unchanged(self):
        sim, _ = setup()
        sim.data.qpos[21:24] = [-1.0, 1.5, 1.25]
        before = sim.down_frame(3)
        sim.circle = Show()
        np.testing.assert_array_equal(sim.down_frame(3), before)

    def test_realistic_flyby(self):
        sim, _ = setup()
        sim.configure_position("realistic", 70)
        demo(sim)
        self.assertIsNone(sim.circle)
        events = [row for row in sim.net.history if row[3] == "swoop"]
        self.assertEqual([row[1] for row in events], [1, 2, 3, 4, 5])
        self.assertTrue((np.diff([row[0] for row in events]) > 2.9).all())
        self.assertTrue(sim.flying.all())
        sim.land()
        self.assertFalse(sim.flying.any())
        self.assertFalse(sim.damage.damaged.any())
