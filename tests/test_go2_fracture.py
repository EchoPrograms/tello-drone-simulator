"""Go2 airframe failure, persistence and manual flight regression checks."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from types import SimpleNamespace

import mujoco as mj
import numpy as np

from lab_playback import Playback
from lab_snapshot import restore, save_state
from tello_fracture import fracture
from tello_manual import Pilot
from tello_research import Recorder
from test_go2 import setup


def launch_at_wall(sim, speed):
    sim.xyz[4] = [3.3, 0., 1.]
    sim.rates[4, 0] = speed
    mj.mj_forward(sim.model, sim.data)
    sim.sleep(.18)


def momentum(s):
    # Express each body's spatial momentum about a common world origin.
    total = np.zeros(6)
    for name in ["Tello5", *(f"fragment{p}" for p in s.fragments)]:
        b = s.model.body(name)
        v = np.empty(6)
        mj.mj_objectVelocity(s.model, s.data, mj.mjtObj.mjOBJ_BODY, b.id, v, 0)
        frame = s.data.ximat[b.id].reshape(3, 3)
        linear = b.mass[0]*v[3:]
        total[3:] += linear
        total[:3] += frame @ (b.inertia*(frame.T @ v[:3])) + np.cross(s.data.xipos[b.id], linear)
    return total


class FractureTests(unittest.TestCase):
    def test_contact_severity(self):
        for speed, guards, arms in [(.55, 0, 0), (2.6, 0, 0), (3.5, 2, 0), (5.3, 2, 0), (6.5, 2, 2)]:
            with self.subTest(speed=speed):
                s, _ = setup()
                mass = s.model.body_mass.sum()
                launch_at_wall(s, speed)
                self.assertEqual(sum(p < 20 for p in s.fragments), guards)
                self.assertEqual(sum(p >= 20 for p in s.fragments), arms)
                self.assertAlmostEqual(s.model.body_mass.sum(), mass)
                self.assertEqual(s.damage.failed.sum(), arms)
                for part in s.fragments:
                    b = s.data.body(f"fragment{part}")
                    mount = s.xyz[4] + s.data.xmat[5].reshape(3,3) @ s.model.body(f"fragment{part}").pos
                    self.assertGreater(np.linalg.norm(b.xipos - mount), .01)
                    prefix = "disk" if part >= 20 else "visual_guard"
                    self.assertEqual(s.model.geom(f"{prefix}5_{part%4}").bodyid[0], b.id)

    def test_guard_crash_and_relaunch(self):
        s, _ = setup()
        s.sleep(.4)
        s.takeoff(5)
        pilot = Pilot(None)
        pilot.sim = s
        for _ in range(170):
            pilot.apply(4,1,0,0,0,6.5)
            s.sleep(.02)
            if s.damage.damaged[4]:
                break
        self.assertTrue(s.damage.damaged[4])
        s.sleep(2.)
        self.assertFalse(s.flying[4])
        missing = s.fragments
        self.assertTrue(missing and all(p < 20 for p in missing))
        self.assertFalse(s.damage.damaged[4])
        self.assertFalse(s.damage.failed[4].any())
        self.assertEqual(s.tumble_time[4], 0.)
        s.takeoff(5)
        self.assertGreater(s.xyz[4,2], .6)
        self.assertEqual(s.fragments, missing)

    def test_manual_attempt_with_jammed_rotors(self):
        s, _ = setup()
        s.sleep(.4)
        s.takeoff(5)
        pilot = Pilot(None)
        pilot.sim, pilot.index = s, 4
        for _ in range(170):
            pilot.apply(4,1,0,0,0,3.5)
            s.sleep(.02)
            if s.damage.damaged[4]:
                break
        s.sleep(2.)
        self.assertLess(s.data.xmat[5,8], 0)
        self.assertTrue(s.damage.damaged[4])
        pilot.window = SimpleNamespace(paused=True)
        pilot.toggle_flight()
        self.assertEqual(s.net.queues[4][0].name, "takeoff")
        s.sleep(.08)
        self.assertTrue(s.flying[4])
        self.assertGreater(s.hw.rpm[4].max(), 0)
        self.assertFalse(s.hw.rpm[4, s.damage.failed[4]].any())
        s.sleep(.5)
        self.assertFalse(s.flying[4])
        self.assertEqual(s.radio.reason[4], "excessive tilt or rotation")
        pilot.place([.7,0],0)
        s.sleep(.6)
        self.assertFalse(s.damage.damaged[4])
        self.assertTrue(s.fragments)

    def test_script_can_retry_with_a_missing_arm(self):
        s, _ = setup()
        s.sleep(.4)
        fracture(s, {38: (np.array([1.,0.,0.]), .001, 45.)})
        s.sleep(.7)
        for attempt in range(2):
            if attempt:
                pilot = Pilot(None)
                pilot.sim, pilot.index = s, 4
                pilot.place([.7,0], 0)
                s.sleep(.5)
            s.takeoff(5, sync=False)
            req = s.net.queues[4][0]
            s.sleep(.09)
            self.assertTrue(s.flying[4])
            self.assertEqual(req.stage, "executing")
            self.assertEqual(s.data.ctrl[18], 0)
            self.assertGreater(s.data.ctrl[16:20].sum(), 0)
            s.sleep(1.5)
            self.assertFalse(s.flying[4])
            self.assertEqual(req.result, "error interrupted")
            self.assertTrue(s.damage.failed[4,2])

    def test_recoil_and_conservation(self):
        s, _ = setup()
        s.xyz[4] = [.2, -.4, 1.]
        s.rates[4] = [1., -.2, .4, 2., .3, .7]
        mj.mj_forward(s.model, s.data)
        before = momentum(s)
        energy = .006
        mj.mj_energyVel(s.model,s.data)
        initial = s.data.energy[1]
        fracture(s, {18: (np.array([-1.,0.,0.]), energy, 15.)})
        mj.mj_forward(s.model,s.data)
        mj.mj_energyVel(s.model,s.data)
        np.testing.assert_allclose(momentum(s), before, atol=1e-7)
        self.assertAlmostEqual(s.data.energy[1]-initial, energy, places=6)
        self.assertGreater(s.rates[4,0], 1.)
        self.assertGreater(abs(s.rates[4,5]-.7), .01)

    def test_fast_guard_spin_preserves_clock_and_ballistic_path(self):
        s, _ = setup()
        s.xyz[2] = [0., 0., 1.3]
        mj.mj_forward(s.model, s.data)
        before = s.data.geom("rail3_2_0").xpos.copy()
        fracture(s, {10: (np.array([0., 0., 1.]), .006, 78.4)})
        d, m = s.data, s.model
        np.testing.assert_allclose(d.geom("rail3_2_0").xpos, before, atol=1e-9)
        self.assertEqual(m.dof_bodyid[51], m.body("fragment10").id)
        # Isolate torque-free rotation. Previously this reset the entire
        # scene mid-flight, leaving finite positions at the spawn points.
        d.qpos[-7:-4] = [.3, .3, 1.9]
        d.qvel[-6:-3] = 0.
        d.qvel[-3:] = np.array([.6, .4, .69])*240
        initial = d.qpos[-7:-4].copy()
        for _ in range(200):
            mj.mj_step(m, d)
        self.assertAlmostEqual(d.time, 200*m.opt.timestep)
        expected = initial + m.opt.gravity*m.opt.timestep**2*200*201/2
        np.testing.assert_allclose(d.qpos[-7:-4], expected, atol=1e-7)
        self.assertLess(np.linalg.norm(d.qvel[-3:]), 250.)
        self.assertFalse(any(w.number for w in d.warning))

    def test_parked_drone_under_go2(self):
        s, _ = setup()
        s.sleep(.6)
        s.xyz[4] = [-.34,1.33,.022]
        s.rates[4] = 0
        mj.mj_forward(s.model,s.data)
        s.dog.select(s.data,"Forward")
        s.sleep(1.4)
        self.assertTrue(any("Go2 FR_calf" in str(event) for event in s.net.history))
        self.assertTrue(s.damage.failed[4].any())
        self.assertTrue(np.isfinite(s.data.qpos).all())
        self.assertAlmostEqual(s.data.time, 2.)
        self.assertFalse(any(w.number for w in s.data.warning))

    def test_snapshot_replay_and_repair(self):
        s, args = setup()
        with TemporaryDirectory() as temp:
            path = Path(temp)
            save_state(s,path/"initial.json")
            rec = s.recorder = Recorder(path,s,args,"test","centralized",[])
            launch_at_wall(s,6.5)
            s.recorder = None
            rec.close(s)
            saved = s.data.qpos.copy()
            save_state(s,path/"broken.json")
            restore(s,path/"initial.json")
            self.assertFalse(s.fragments)
            self.assertFalse(s.damage.failed.any())
            restore(s,path/"broken.json")
            np.testing.assert_allclose(s.data.qpos,saved)
            playback = Playback(path)
            for j in (playback.n-1, 0, playback.n-1):
                frame = playback.get(j)
                self.assertEqual(frame.model.nq, len(frame.q))
                self.assertEqual(frame.fragments, s.fragments if j else ())

    def test_manual_bank_and_brake_off_pad(self):
        s, _ = setup()
        p = Pilot(None)
        p.sim = s
        s.sleep(.4)
        s.takeoff(5)
        tilt = 0.
        for j in range(60):
            p.apply(4,1,0,0,0,3.)
            s.sleep(.02)
            tilt = max(tilt, np.arccos(s.data.xmat[5,-1]))
        self.assertGreater(s.xyz[4,0], 1.5)
        self.assertGreater(tilt, np.radians(19))
        p.apply(4,0,0,0,0,3.)
        s.sleep(1.3)
        self.assertLess(abs(s.rates[4,0]), .2)
        self.assertGreater(s.xyz[4,0], 1.5)
        self.assertFalse(s.fragments)
