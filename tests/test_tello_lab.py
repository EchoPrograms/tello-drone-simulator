import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
import numpy as np
import lab_config as config
from lab_snapshot import save_state, restore
from lab_interfaces import Experiment, bag
from lab_study import report, options
from lab_playback import Playback
from tello_sim import SimFlight, COLORS
from tello_research import Recorder


def setup(mode="realistic", **kw):
    c = config.defaults(COLORS)
    c.update(kw)
    args = SimpleNamespace(seed=42, position=mode, config=c, network="clean", cycles=1)
    return SimFlight(None, args), args


class LabTests(unittest.TestCase):
    def test_onboard(self):
        sim, _ = setup()
        self.assertFalse(sim.mapped.any())
        sim.pad = True
        sim.takeoff()
        self.assertTrue(sim.mapped.all())
        self.assertLess(np.linalg.norm(sim.xyz - sim.air.position, axis=1).max(), 0.19)
        self.assertGreater(np.std(sim.hw.rpm), 10)
        self.assertGreater(np.min(sim.hw.temperature), 22)
        self.assertLess(
            np.max(
                np.abs(sim.hw.filters.P - np.transpose(sim.hw.filters.P, (0, 2, 1)))
            ),
            1e-9,
        )
        self.assertTrue((np.linalg.eigvalsh(sim.hw.filters.P) > 0).all())
        sim.land()
        self.assertFalse(sim.flying.any())

    def test_covariance(self):
        s, _ = setup()
        k = s.hw.filters
        start = k.P[0, 0, 0]
        for _ in range(40):
            s.air.specific[:] = [0, 0, 9.81]
            k.predict(np.zeros((5, 3)), np.ones(5, bool))
        self.assertGreater(k.P[0, 0, 0], start)
        self.assertTrue(k.correct(0, 0, [0.01, 0.01], 0.01))
        self.assertLess(k.P[0, 0, 0], start)
        self.assertFalse(k.correct(0, 0, [100, 10], 0.01))

    def test_delayed_frame(self):
        s, _ = setup()
        k = s.hw.filters
        captured = s.air.position[0].copy()
        k.expose(0, captured)
        s.air.position[0, 0] += 0.05
        s.air.velocity[0, 1] += 0.1
        # An exact observation from exposure time must not pull the drone back.
        position = s.air.position.copy()
        velocity = s.air.velocity.copy()
        self.assertTrue(k.image_update(0, captured[:2], np.zeros(2), 0.0))
        np.testing.assert_allclose(s.air.position, position)
        np.testing.assert_allclose(s.air.velocity, velocity)
        self.assertFalse(k.image_update(0, captured[:2], None, None))
        k.expose(0, position[0])
        self.assertTrue(k.image_update(0, position[0, :2] + 0.01, None, None))
        self.assertGreater(s.air.position[0, 0], position[0, 0])

    def test_spatial_wind_and_profiles(self):
        s, _ = setup()
        self.assertEqual(len(np.unique(s.hw.position_gain)), 5)
        self.assertEqual(len(np.unique(s.hw.velocity_gain)), 5)
        xyz = s.xyz.copy()
        xyz[1] = xyz[0]
        a = s.air
        a.forces(xyz, s.rates, a.rotation, s.data.ctrl)
        spatial = a.local_wind - a.airspeed
        np.testing.assert_allclose(spatial[0], spatial[1])
        self.assertFalse(np.allclose(spatial[0], spatial[2]))

    def test_hover_spectrum(self):
        from hover_spectrum import spectrum, describe

        t = np.arange(60) * 0.5
        x = np.column_stack((np.sin(2 * np.pi * 0.6 * t), np.zeros_like(t)))
        freq, power = spectrum(x, 0.5)
        self.assertAlmostEqual(freq[power.argmax()], 0.6)
        self.assertAlmostEqual(power.sum(), 0.5, places=4)
        self.assertEqual(describe(*spectrum(x * 0, 0.5)), "no resolved variation")

    def test_snapshot(self):
        with TemporaryDirectory() as tmp:
            s, _ = setup()
            s.pad = True
            s.takeoff(2)
            s.net.submit(1, "rotate", 0.4)
            s.sleep(0.02)
            file = Path(tmp) / "save.json"
            save_state(s, file)
            s.sleep(0.32)
            pos = s.data.qpos.copy()
            est = s.air.position.copy()
            restore(s, file)
            s.sleep(0.32)
            np.testing.assert_allclose(pos, s.data.qpos, atol=1e-7)
            np.testing.assert_allclose(est, s.air.position, atol=1e-7)

    def test_recording(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            s, args = setup("perfect", record_video=True)
            rec = s.recorder = Recorder(p, s, args, "test", "centralized", [])
            s.takeoff(1)
            s.land()
            s.recorder = None
            rec.close(s)
            play = Playback(p)
            self.assertTrue(play.get(20).flying[0])
            self.assertFalse(play.get(play.n - 1).flying.any())
            from rosbags.rosbag2 import Reader

            with Reader(bag(play)) as reader:
                self.assertEqual(reader.message_count, play.n)
            s2, _ = setup("perfect", trace=str(p / "channel.csv"))
            self.assertTrue(s2.net.trace)
            (p / "summary.jsonl").write_text(json.dumps(rec.meta) + "\n")
            self.assertEqual(report(p)["n"], 1)

    def test_commands(self):
        x = Experiment()
        self.assertEqual(x.send(1, "battery?"), "100")
        self.assertEqual(x.send(1, "command"), "ok")
        self.assertEqual(x.send(1, "takeoff"), "ok")
        self.assertEqual(x.send(1, "land"), "ok")
        self.assertEqual(x.send(1, "bad"), "error")

    def test_environments(self):
        for name in config.ROOMS:
            s, _ = setup(
                "perfect", **config.room(name), physics_hz=200, floor="Checker"
            )
            s.sleep(0.1)
            self.assertEqual(s.ticks, 20)
            self.assertTrue(np.isfinite(s.xyz).all())

    def test_discovery(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "example.py"
            p.write_text("raise AssertionError()\np.add_argument('--repeat',default=2)")
            self.assertEqual(options(p)["--repeat"]["default"], 2)
