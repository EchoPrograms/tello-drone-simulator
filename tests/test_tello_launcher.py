"""Offline launcher and long waypoint regression tests."""

import unittest
from types import SimpleNamespace

import numpy as np

import tello_launch as launcher
import tello_settings as settings
from tello_sim import Finished, SimFlight


class FlightPresets(unittest.TestCase):
    def test_crash_test_layout_upgrade(self):
        original = settings.defaults(["arrow", "column"])
        for _ in range(2):
            settings.lab_routines(original)
        items = original["scripts"]
        self.assertEqual(len(items), 3)
        self.assertEqual(launcher.resolve(items[-1], "centralized")[0], "collision-demo")
        items.pop()
        self.assertEqual(len(settings.lab_routines(original)["scripts"]), 2)
        existing = settings.defaults(["collision-demo"])
        self.assertEqual(len(settings.lab_routines(existing)["scripts"]), 1)

    def test_retired_flyby_layout(self):
        data = settings.defaults(["arrow", "collision-demo"])
        data.update(circle_added=True, crash_test_added=True)
        data["scripts"][0]["label"] = "Circle flyby"
        expected = data["scripts"].copy()
        data["scripts"].insert(1, dict(file="Simulator Go2 circle flyby", label="Custom", args=""))
        settings.lab_routines(data)
        self.assertNotIn("circle_added", data)
        self.assertEqual(data["scripts"], expected)
        with self.assertRaises(ValueError):
            launcher.preset("circle-flyby")

    def test_override_controller(self):
        a = launcher.preset("column")
        b = dict(a, args="--formation column --control decentralized")
        self.assertEqual(launcher.resolve(a, "centralized")[1], "centralized")
        self.assertEqual(launcher.resolve(b, "centralized")[1], "decentralized")
        old = dict(
            version=1,
            control="centralized",
            scripts=[dict(label="Col", source='run("column")')],
        )
        self.assertEqual(settings.validate(old)["scripts"][0], dict(a, label="Col"))

    def test_wait_past_old_cutoff(self):
        sim = SimFlight(None, SimpleNamespace(cycles=1, seed=42, position="perfect"))
        sim.single = True
        sim.takeoff()
        start = sim.data.time
        # Exercise the uninterrupted physical settle path, independently of
        # the SDK's 12 s response deadline.
        sim.speed[0] = .1
        sim.target[0,0] += 2.2
        sim.settle()
        self.assertGreater(sim.data.time - start, 18)
        self.assertLess(np.linalg.norm(sim.xyz[0] - sim.target[0]), 0.055)
        self.assertIsNone(sim.waiting_since)
        sim.viewer = SimpleNamespace(stop=True, vision_debug=False, sync=lambda: None)
        with self.assertRaises(Finished):
            sim.settle()
        self.assertIsNone(sim.waiting_since)


if __name__ == "__main__":
    unittest.main()
