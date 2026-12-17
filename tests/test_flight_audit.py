"""Offline regressions for flight physics, SDK delivery and trial scoring."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

import lab_config
from lab_interfaces import Experiment, command
from tello_dynamics import CONTROL_DT
from tello_link import state
from tello_research import Recorder
from tello_sim import COLORS, SimFlight


def lab(mode="realistic", **options):
    config = lab_config.defaults(COLORS)
    config.update(network="clean")
    config.update(options)
    args = SimpleNamespace(config=config, seed=42, cycles=1, position=mode)
    return SimFlight(None, args), args


class FlightAudit(unittest.TestCase):
    def test_query_is_a_round_trip_and_offline_commands_have_no_effect(self):
        s, _ = lab()
        replies = []
        command(s, 0, "battery?", replies.append)
        self.assertFalse(replies)
        s.sleep(0.3)
        self.assertEqual(replies, ["100"])
        self.assertFalse(s.net.errors[0])
        s.radio.link[2] = False
        command(s, 2, "mon", replies.append)
        s.sleep(0.02)
        self.assertFalse(s.pad)
        self.assertGreater(s.net.lost[2], 0)
        s.data.time += s.net.TIMEOUT + 0.01
        s.control()
        self.assertEqual(replies[-1], "timeout")
        self.assertFalse(s.pad)

    def test_pad_detection_is_per_aircraft(self):
        s, _ = lab()
        s.pad_detection_on(tello=2)
        s.wait_network()
        self.assertEqual(s.pad_enabled.tolist(), [False, True, False, False, False])
        self.assertEqual(state(s, 0)["x"], -200)
        self.assertEqual(state(s, 1)["x"], -100)
        s.pad_detection_off(tello=2)
        s.wait_network()
        self.assertFalse(s.pad)

    def test_duplicate_launch_and_out_of_range_commands(self):
        x = Experiment()
        x.sim.net.profile = "clean"
        self.assertEqual(x.send(1, "takeoff"), "ok")
        ref = x.sim.air.launch_z.copy()
        self.assertEqual(x.send(1, "takeoff"), "error airborne")
        np.testing.assert_array_equal(x.sim.air.launch_z, ref)
        for cmd in ("cw 361", "left 19", "go 0 0 50 -1 m12", "takeoff extra"):
            self.assertEqual(x.send(1, cmd), "error")
        x.sim.radio.TIMEOUT = 0.5
        x.step(5)
        self.assertFalse(x.sim.flying.any())
        self.assertEqual(x.sim.radio.reason[0], "watchdog")

    def test_profile_parity_and_state_copy(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "profile.json"
            path.write_text(
                json.dumps(
                    dict(profile="Perfect", network="clean", camera_fps=23, overhead=60)
                )
            )
            x = Experiment(path)
            self.assertEqual(x.sim.position_mode, "perfect")
            self.assertEqual(x.sim.net.profile, "clean")
            self.assertEqual(x.sim.optics["camera_fps"], 23)
            self.assertEqual(x.sim.optics["overhead"], 60)
            rows = x.step(0.25)
            rows[0]["bat"] = -1
            self.assertGreater(x.sim.net.telemetry[0]["bat"], 0)

    def test_clock_and_exposure_cadence(self):
        s, _ = lab(camera_fps=30, drop=1.0)
        for _ in range(100):
            s.sleep(0.001)
        self.assertEqual(s.ticks, 50)
        for j in range(100):
            s.data.time = j / 100
            s.hw.vision(0, False)
        self.assertEqual(s.hw.drops[0], 30)

    def test_rendering_does_not_perturb_plant(self):
        s, _ = lab("perfect")
        t, _ = lab("perfect")
        t.viewer = SimpleNamespace(vision_debug=True, stop=False, sync=lambda: None)
        for craft in (s, t):
            craft.flying[:2] = True
            craft.target[:2, 2] = 0.86
            craft.sleep(0.55)
        self.assertIsNotNone(t.trackers[0].frame)
        np.testing.assert_array_equal(s.data.qpos, t.data.qpos)
        np.testing.assert_array_equal(s.air.range_cm, t.air.range_cm)

    def test_motor_current_charge_and_emergency_cut(self):
        s, _ = lab()
        s.hw.rpm[:] = s.hw.base_rpm
        s.hw.rpm[0] *= 1.08
        s.flying[:] = True
        before = s.air.charge.copy()
        s.control()
        amps = (before - s.air.charge) * s.air.capacity * 1.1 * 3600 / CONTROL_DT
        np.testing.assert_allclose(s.hw.current, amps)
        self.assertGreater(amps[0], amps[1])
        s.cut_motors(0)
        s.hw.motor_step()
        self.assertFalse(s.data.ctrl[:4].any())
        self.assertTrue(s.data.ctrl[4:].any())

    def test_report_distinguishes_lost_ack_and_contact(self):
        s, args = lab()
        with TemporaryDirectory() as folder:
            rec = Recorder(Path(folder), s, args, "manual", "centralized", [])
            rec.event((0, 1, 3, "reply lost", "go", ""))
            rec.event((1, 1, 3, "timeout", "go", ""))
            rec.event((1, 2, 4, "timeout", "go", ""))
            rec.event((1, 1, "", "aircraft contact", "", "2"))
            s.flying[0] = True
            rec.frame(s)
            s.flying[0] = False
            rec.close(s)
            self.assertEqual(rec.meta["timeouts"], 2)
            self.assertEqual(rec.meta["lost_reply_timeouts"], 1)
            self.assertTrue(rec.meta["collision"])
            self.assertFalse(rec.meta["damaged"])
            self.assertIsNone(rec.meta["airborne_min_gap_m"])

    def test_touchdown_clears_delayed_vision_and_rearms(self):
        s, _ = lab(delay_ms=120)
        s.pad = True
        s.single = True
        s.takeoff()
        self.assertTrue(s.mapped[0])
        self.assertTrue(s.hw.filters.pending[0])
        s.land()
        self.assertFalse(s.hw.filters.pending[0])
        self.assertIsNone(s.hw.pending[0])
        self.assertIsNone(s.trackers[0].prev)
        self.assertFalse(np.isfinite(s.fix_time[0]))
        self.assertLess(s.xyz[0, 2], 0.04)
        s.change_routine(None, 1)
        s.takeoff(1)
        self.assertTrue(s.locked(0))
        self.assertGreater(s.xyz[0, 2], 0.7)

    def test_failed_m12_command_only_changes_altitude(self):
        s, _ = lab()
        s.pad = True
        s.flying[1] = True
        s.air.position[1] = [0.3, 0.4, 0.3]
        req = s.net.submit(1, "go", 110, 100, 85, 50)
        s.net.step()
        s.data.time = 0.2
        s.net.step()
        s.data.time = 0.4
        s.net.step()
        self.assertEqual(req.result, "error no M12")
        np.testing.assert_allclose(s.target[1], [0.3, 0.4, 0.85])

    def test_per_aircraft_mass_and_touchdown_thrust(self):
        hardware = lab_config.defaults(COLORS)["hardware"]
        hardware[COLORS[0]]["mass_g"] = 105
        s, _ = lab("perfect", hardware=hardware)
        s.flying[:] = True
        s.control()
        thrust = s.power.sum(axis=1)
        self.assertGreater(thrust[0], thrust[1] * 1.15)
        s.radio.descending[:] = True
        s.ticks = 1
        s.air.range_cm[:] = [2, 2, 30, -1, 30]
        s.control()
        output = s.power.sum(axis=1)
        self.assertLess(output[1], output[2] * 0.85)
        self.assertAlmostEqual(output[3], output[4], delta=0.04)

    def test_manager_state_is_scoped_to_one_routine(self):
        from tello_launch import flight_manager

        class Manager:
            LEADER_FLIGHT_LOG = []

            @classmethod
            def set_leader_flight_log(cls, terminate=False):
                if terminate:
                    if cls.LEADER_FLIGHT_LOG[-1]["end_time"] is not None:
                        raise AssertionError("duplicate close")
                    cls.LEADER_FLIGHT_LOG[-1]["end_time"] = 2
                else:
                    cls.LEADER_FLIGHT_LOG.append({"end_time": None})

        first = flight_manager(Manager)
        first.set_leader_flight_log()
        first.set_leader_flight_log(True)
        first.set_leader_flight_log(True)
        self.assertEqual(first.LEADER_FLIGHT_LOG, [{"end_time": 2}])
        self.assertFalse(flight_manager(Manager).LEADER_FLIGHT_LOG)
