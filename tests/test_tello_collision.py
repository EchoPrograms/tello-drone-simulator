"""Use only the offline MuJoCo scene for impact checks."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from tello_collision import demo
from tello_sim import SimFlight


class CollisionTest(unittest.TestCase):
    def test_demo_tumbles_and_disarms(self):
        sim = SimFlight(None, SimpleNamespace(seed=42, cycles=1, position="realistic"))
        upright = np.ones(5)
        step = sim.control

        def record():
            step()
            airborne = sim.xyz[:, 2] > 0.15
            upright[airborne] = np.minimum(
                upright[airborne], sim.data.xmat[1:, 8][airborne]
            )

        sim.control = record
        demo(sim)
        hit = sim.damage.damaged
        self.assertTrue(hit.any())
        self.assertTrue((upright[hit] < 0).any())
        # A tilted wreck may rest on an edge above the level landing height.
        for i in np.flatnonzero(hit):
            self.assertTrue(any(c.efc_address >= 0 and sim.floor_ids.intersection(c.geom)
                                and i+1 in sim.model.geom_bodyid[c.geom]
                                for c in sim.data.contact))
            self.assertLess(np.linalg.norm(sim.rates[i,:3]), .05)
        self.assertFalse(sim.flying[hit].any())
        self.assertLess(sim.data.ctrl.reshape(5, 4)[hit].max(), 0.001)
        self.assertFalse(hit[[1, 3, 4]].any())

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
