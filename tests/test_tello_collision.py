"""Use only the offline MuJoCo scene for impact checks."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from tello_collision import demo
from tello_sim import SimFlight, Finished


class CollisionTest(unittest.TestCase):
    def test_demo_tumbles_and_disarms(self):
        sim = SimFlight(None, SimpleNamespace(seed=42, cycles=1, position="realistic"))
        upright = np.ones(5)
        peak = np.zeros(5)
        speeds = np.zeros(5)
        destinations = [[] for _ in range(5)]
        send = sim.net.send

        def capture(i, kind, data):
            if kind == "race":
                destinations[i].append(data)
            send(i, kind, data)

        sim.net.send = capture
        step = sim.control

        def record():
            step()
            peak[:] = np.maximum(peak, sim.xyz[:,2])
            speeds[:] = np.maximum(speeds, np.linalg.norm(sim.stick_xy, axis=1))
            airborne = sim.xyz[:, 2] > 0.15
            upright[airborne] = np.minimum(
                upright[airborne], sim.data.xmat[1:, 8][airborne]
            )

            if sim.data.time >= 10:
                raise Finished

        sim.control = record
        with self.assertRaises(Finished):
            demo(sim)
        hit = sim.damage.damaged
        self.assertTrue(hit.any())
        self.assertTrue((upright[hit] < 0).any())
        events = list(sim.net.history)
        first = min(t for t, _, _, event, _, _ in events if event == "disarm")
        self.assertTrue(any(t > first + 1 and event == "crash test goal"
                            for t, _, _, event, _, _ in events))
        self.assertTrue(any(t > first + 1.9 and event == "queued" and name == "takeoff"
                            for t, _, _, event, name, _ in events))
        self.assertFalse(sim.external_control)
        self.assertFalse(sim.net.busy)
        self.assertTrue((peak > .7).all())
        np.testing.assert_allclose(speeds, 8.)
        for points in destinations:
            self.assertTrue(points)
            self.assertLessEqual(np.max(np.abs(points)), 1.3)
        self.assertGreater(len({tuple(p) for group in destinations for p in group}), 5)
        self.assertFalse(sim.stick_until.any())

    def test_all_motors_cut_waits_for_operator_without_rearming(self):
        sim = SimFlight(None, SimpleNamespace(seed=42, cycles=1, position="perfect"))
        step = sim.control
        cut = None

        def record():
            nonlocal cut
            step()
            if cut is None and sim.phase == "Crash test / random flight":
                cut = sim.data.time
                for i in range(5):
                    sim.cut_motors(i)
            if cut is not None and sim.data.time > cut + 3:
                raise Finished

        sim.control = record
        with self.assertRaises(Finished):
            demo(sim)
        self.assertGreater(sim.data.time, cut + 3)
        self.assertFalse(sim.flying.any())
        self.assertEqual(sim.radio.reason, ["motor cut"] * 5)

    def test_glance_recovers(self):
        sim = SimFlight(None, SimpleNamespace(seed=42, cycles=1, position="perfect"))
        pair = [sim.model.geom(f"disk{i}_0").id for i in (1, 2)]
        contact = SimpleNamespace(geom=pair, efc_address=0)
        data = SimpleNamespace(contact=[contact], ctrl=np.full(20, 0.21), time=1)

        def glance(model, data, k, force):
            force[0] = 0.25

        with patch("tello_collision.mj.mj_contactForce", glance):
            sim.damage.contacts(sim.model, data)
        self.assertFalse(sim.damage.damaged.any())
        self.assertGreater(sim.damage.dip[0, 0], 0)
        for _ in range(50):
            sim.damage.apply(np.ones((5, 4)), 2.0)
        self.assertLess(sim.damage.dip.max(), 0.001)
