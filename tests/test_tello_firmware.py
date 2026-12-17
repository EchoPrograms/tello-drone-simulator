"""Command-loss, landing and endurance regressions, with no network access."""

from types import SimpleNamespace
import unittest

import numpy as np

import tello_launch as launcher
from tello_dynamics import Airframe, CONTROL_DT, MASS, RESERVE
from tello_firmware import Firmware
from tello_sim import SimFlight


def fleet():
    return SimFlight(None, SimpleNamespace(cycles=1, seed=42, position="perfect"))


class FirmwareTests(unittest.TestCase):
    def test_keepalive_quiet_period_and_hold(self):
        fw = Firmware()
        fw.held[1] = True
        flying = np.ones(5, bool)
        for now in range(10):
            self.assertEqual(list(fw.update(now, flying, np.ones(5), None)), [])
        self.assertEqual(fw.last.tolist(), [6, 0, 6, 6, 6])
        self.assertEqual(
            list(fw.update(10, flying, np.ones(5), None)), [(1, "watchdog")]
        )

    def test_automatic_landings_do_not_take_down_the_fleet(self):
        sim = fleet()
        sim.takeoff()
        sim.radio.link[0] = False
        sim.air.charge[1] = RESERVE
        sim.sleep(4)
        self.assertTrue(sim.flying[0])
        self.assertFalse(sim.flying[1])
        self.assertTrue(sim.flying[2:].all())
        sim.sleep(10)
        self.assertFalse(sim.flying[:2].any())
        self.assertTrue((sim.xyz[:2, 2] < 0.04).all())
        self.assertEqual(sim.radio.reason[:2], ["watchdog", "battery"])
        self.assertTrue(sim.flying[2:].all())
        self.assertEqual(sim.radio.ack[2], "keepalive")
        sim.land()
        self.assertFalse(sim.flying.any())

    def test_monitor_is_opt_in(self):
        fw = Firmware()
        fw.link[3] = False
        flying = np.ones(5, bool)
        self.assertEqual(list(fw.update(1, flying, np.ones(5), 4)), [])
        fw.monitor = True
        self.assertEqual(
            list(fw.update(2, flying, np.ones(5), 4)),
            [(i, "leader offline") for i in (0, 1, 2, 4)],
        )
        self.assertEqual(list(fw.update(10, flying, np.ones(5), 4)), [(3, "watchdog")])

    def test_motor_cut_and_dropped_command(self):
        sim = fleet()
        sim.pad = True
        sim.takeoff()
        target = sim.target[0].copy()
        sim.straight_from_pad(x=50, y=50, z=80, speed=55, pad="m12", tello=1)
        sim.radio.link[0] = False
        sim.sleep(0.15)
        np.testing.assert_array_equal(sim.target[0], target)
        self.assertEqual(sim.radio.ack[0], "no ACK")
        sim.cut_motors(0)
        self.assertFalse(sim.data.ctrl[:4].any())
        sim.sleep(1)
        self.assertLess(sim.xyz[0, 2], 0.04)
        self.assertTrue(sim.flying[1:].all())

    def test_nominal_hover_endurance(self):
        air = Airframe(np.random.default_rng(42), np.zeros((5, 3)), 0.002)
        thrust = np.full((5, 4), MASS * 9.81 / 4)
        air.motors(thrust, thrust)
        duration = CONTROL_DT * (1 - RESERVE) / (1 - air.charge)
        self.assertTrue(((duration >= 420) & (duration <= 480)).all())

    def test_launch_options(self):
        item = launcher.preset("echelon")
        item["args"] += " --fleet-size 2 --staggered-takeoff"
        self.assertIn("--staggered-takeoff", launcher.resolve(item, "centralized")[2])
        with self.assertRaises(ValueError):
            launcher.resolve(item, "decentralized")
        item = launcher.preset("column")
        item["args"] += " --preflight --simultaneous-takeoff --scatter-first"
        self.assertIn("--preflight", launcher.resolve(item, "centralized")[2])
