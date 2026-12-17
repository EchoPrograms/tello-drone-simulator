"""Offline command queues, sensors and experiment files."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import numpy as np

from tello_dynamics import ranges, Airframe
from tello_sim import SimFlight
from tello_link import state
from tello_research import Recorder, compare, replay


def craft():
    args = SimpleNamespace(seed=42, cycles=1, network="clean", position="perfect")
    return SimFlight(None, args), args


class Integration(unittest.TestCase):
    def test_lost_takeoff_reply_does_not_block_keepalives(self):
        sim, _ = craft()
        sim.stop_keepalive()
        sim.queue_fleet_takeoff = True
        sim.takeoff()
        self.assertEqual(sim.data.time, 0)
        sim.start_keepalive()
        send = sim.net.send
        def lose_one_reply(i, kind, data):
            if i == 1 and kind == "reply":
                sim.net.drop(i, kind, data)
            else:
                send(i, kind, data)
        sim.net.send = lose_one_reply
        sim.wait_sync()
        self.assertEqual(sim.net.timeouts, 1)
        self.assertTrue(sim.flying.all())
        self.assertFalse(sim.radio.descending.any())
        self.assertGreater(sim.radio.last[1], 5)

    def test_fifo_and_body_forward(self):
        sim, _ = craft()
        sim.single = True
        sim.takeoff()
        start = sim.xyz[0].copy()
        first = sim.net.submit(0, "rotate", np.pi / 4)
        second = sim.net.submit(0, "move", 0.35, 0.0, 0.0)
        sim.wait_network()
        self.assertEqual((first.result, second.result), ("ok", "ok"))
        self.assertLess(first.sent, second.sent)
        np.testing.assert_allclose(sim.xyz[0, :2] - start[:2], [0, 0.35], atol=0.06)

    def test_timeout_late_reply_stale_telemetry(self):
        sim, _ = craft()
        n = sim.net
        s = state(sim, 0)
        n.deliver(0, "state", dict(s, t_s=3))
        n.deliver(0, "state", s)
        self.assertEqual(n.telemetry[0]["t_s"], 3)
        sim.radio.link[0] = False
        first = n.submit(0, "takeoff")
        second = n.submit(0, "takeoff")
        n.step()
        sim.data.time = 12.01
        n.step()
        self.assertEqual(first.result, "timeout")
        sim.radio.link[0] = True
        n.deliver(0, "reply", (first, "ok"))
        self.assertIs(n.active[0], second)
        self.assertFalse(second.result)
        self.assertFalse(sim.flying.any())

    def test_busy_keepalive_and_pad_rejection(self):
        sim, _ = craft()
        sim.flying[0] = True
        sim.pad = True
        sim.position_mode = "realistic"
        req = sim.net.submit(0, "go", 25, 10, 80, 45)
        sim.net.step()
        sim.data.time = 0.1
        sim.net.step()
        sim.data.time = 0.3
        sim.net.step()
        self.assertEqual(req.result, "error no M12")
        self.assertFalse(sim.radio.descending.any())
        sim.net.last_send[0] = 0.3
        sim.net.ping(0)
        self.assertFalse(sim.net.pending_ping[0])

    def test_tof_intercept(self):
        sim, _ = craft()
        sim.xyz[0] = [0, 0, 1.2]
        sim.xyz[4] = [0, 0, 0.5]
        mj.mj_forward(sim.model, sim.data)
        beam = ranges(sim.model, sim.data, sim.xyz, sim.data.xmat[1:].reshape(5, 3, 3))
        self.assertTrue(0.63 < beam[0] < 0.71)
        self.assertTrue(0.46 < beam[4] < 0.51)
        height = sim.air.sample_height(sim.xyz[:, 2], beam)
        self.assertFalse(sim.air.tof_used[0])
        self.assertGreater(height[0], 1.1)
        self.assertTrue(sim.air.tof_used[4])

    def test_sag_recovers(self):
        air = Airframe(np.random.default_rng(1), np.zeros((5, 3)), 0.002)
        demand = np.full((5, 4), 0.25)
        for _ in range(40):
            air.motors(demand, demand)
        loaded = air.volts.copy()
        air.motors(demand, demand * 0)
        self.assertTrue(np.all(air.volts > loaded))
        self.assertTrue(np.all(air.volts < 4.35))

    def test_record_and_replay(self):
        sim, args = craft()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            sim.recorder = Recorder(path, sim, args, "manual", "centralized", [])
            sim.net.submit(0, "takeoff")
            sim.sleep(1)
            sim.recorder.close(sim)
            sim.recorder = None
            meta = json.loads((path / "meta.json").read_text())
            self.assertGreater(meta["frames"], 5)
            self.assertIn("received", (path / "commands.csv").read_text())
            metrics = compare(path, path / "drone-1.csv", 1)
            self.assertEqual(metrics["tof"]["mae"], 0)
            xyz = sim.xyz.copy()
            sim.xyz[:] = 0
            replay(path, sim)
            np.testing.assert_allclose(sim.xyz, xyz)
