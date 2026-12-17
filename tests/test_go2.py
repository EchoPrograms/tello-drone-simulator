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
    def test_sdk_loop(self):
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowState_, LowCmd_

        s, _ = setup()
        d = s.dog
        s.sleep(0.5)
        self.assertIsInstance(d.state, LowState_)
        self.assertIsInstance(d.command, LowCmd_)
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
