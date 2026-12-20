"""Numerical and presentation invariants for the optimized Lab paths."""

from unittest import TestCase

import cv2
import mujoco as mj
import numpy as np
from test_go2 import setup

from go2_sensors import scan
from lab_engine import snapshot
from lab_view import Render, _stroke
from tello_body import Blades


class PerformanceChecks(TestCase):
    def test_custom_sdk_loop_matches_internal_actuator_path(self):
        from unitree_sdk2py.utils.crc import CRC

        reference, _ = setup()
        local, _ = setup()
        crc = CRC()

        def controller(state):
            self.assertEqual(state.crc, crc.Crc(state))
            cmd = reference.dog.gait(state)
            self.assertEqual(cmd.crc, crc.Crc(cmd))
            return cmd

        reference.dog.controller = controller
        for gait in ("Stand", "Forward", "Turn left", "Jump"):
            for sim in (reference, local):
                sim.dog.select(sim.data, gait)
            for _ in range(20):
                reference.sleep(0.01)
                local.sleep(0.01)
                for key in ("qpos", "qvel", "ctrl", "sensordata"):
                    np.testing.assert_array_equal(
                        getattr(reference.data, key), getattr(local.data, key)
                    )
                self.assertEqual(reference.dog.command.crc, local.dog.command.crc)
                self.assertEqual(reference.dog.state.crc, local.dog.state.crc)

    def test_render_kinematics_match_full_forward_pass(self):
        sim, _ = setup()
        model = sim.model
        reference = mj.MjData(model)
        # Exercise the detached renderer without requiring an OpenGL context.
        view = Render.__new__(Render)
        view.model = model
        view.data = mj.MjData(model)
        view.mat = sim.mat
        view.blades = Blades(model)
        view.loaded = None
        blades = Blades(model)
        sim.dog.select(sim.data, "Forward")
        for _ in range(3):
            sim.sleep(0.3)
            frame = snapshot(sim)
            view.load(frame)
            reference.qpos[:] = frame.q
            reference.ctrl[:] = frame.ctrl
            reference.time = frame.t
            mj.mj_forward(model, reference)
            blades.update(reference)
            for key in (
                "geom_xpos",
                "geom_xmat",
                "cam_xpos",
                "cam_xmat",
                "light_xpos",
                "light_xdir",
            ):
                np.testing.assert_array_equal(
                    getattr(reference, key), getattr(view.data, key)
                )
            np.testing.assert_array_equal(
                scan(model, reference), scan(model, view.data)
            )

    def test_trail_gaps_and_dashes(self):
        points = np.int32(
            [
                [3, 4],
                [4, 5],
                [10, 7],
                [30, 50],
                [14, 8],
                [16, 8],
                [32, 20],
                [32, 20],
                [44, 31],
            ]
        )
        valid = np.array([True, True, True, False, True, True, True, True, True])
        color = (238, 246, 252)
        for dashed in (False, True):
            actual = np.zeros((64, 64, 3), np.uint8)
            expected = actual.copy()
            _stroke(actual, points, valid, color, dashed)
            for j in np.flatnonzero(valid[:-1] & valid[1:]):
                start = points[j]
                delta = points[j + 1] - start
                n = min(60, int(np.linalg.norm(delta) / 6) + 1) if dashed else 1
                for k in range(0, n, 2):
                    a = np.int32(start + delta * k / n)
                    b = np.int32(start + delta * (k + 1) / n)
                    cv2.line(expected, a, b, color, 1, cv2.LINE_AA)
            if dashed:
                cv2.drawMarker(
                    expected, points[-1], color, cv2.MARKER_TILTED_CROSS, 12, 1
                )
            np.testing.assert_array_equal(actual, expected)

    def test_down_camera_sees_off_mat_geometry(self):
        sim, _ = setup()
        # A detached test pose places camera 4 directly above the Go2.
        original = sim.data.qpos.copy()
        sim.data.qpos[21:24] = [-1., 1.5, 1.4]
        sim.mat = "Slate"
        dog = sim.down_frame(3)
        self.assertEqual(dog.shape, (240, 320))
        self.assertEqual(dog.dtype, np.uint8)
        self.assertGreater(dog[75:165, 110:210].std(), 20)
        sim.data.qpos[21:24] = [2.5, 2.5, 1.4]
        floor = sim.down_frame(3)
        self.assertGreater(np.abs(dog.astype(float) - floor).mean(), 5)
        np.testing.assert_array_equal(original[35:], sim.data.qpos[35:])

    def test_camera_workers_match_serial_noise_and_timing(self):
        from copy import deepcopy

        from lab_physics import POOL

        sim, _ = setup()
        sim.sleep(0.2)
        cam = sim.camera
        cam.record(
            sim.data.time,
            sim.data.cam_xpos[sim.down_ids],
            sim.data.cam_xmat[sim.down_ids],
        )
        other = deepcopy(cam)
        sensor = POOL.submit(cam.rng.standard_normal, (240, 320), dtype=np.float32)
        noise = POOL.submit(
            sim.hw.vision_rng.standard_normal, (240, 320), dtype=np.float32
        )
        scene = sim.down_frame(0)
        image, dt = cam.capture(0, scene, sensor)
        reference, expected_dt = other.capture(0, scene)
        np.testing.assert_array_equal(image, reference)
        self.assertEqual(dt, expected_dt)
        self.assertEqual(cam.rng.bit_generator.state, other.rng.bit_generator.state)
        actual = sim.hw.image(0, image, dt, noise)
        # Replay the exact seed and sensor state for the serial image stage.
        clone, _ = setup()
        clone.sleep(0.2)
        expected = clone.hw.image(0, reference, expected_dt)
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(
            sim.hw.vision_rng.bit_generator.state,
            clone.hw.vision_rng.bit_generator.state,
        )

    def test_swarm_filter_matches_individual_predictions(self):
        from copy import deepcopy

        sim, _ = setup()
        filt = sim.hw.filters
        rng = np.random.default_rng(33)
        gyro = rng.normal(size=(5, 3))
        filt.air.specific[:] = rng.normal(size=(5, 3))
        active = np.array([True, False, True, False, True])
        for i in (0, 1, 4):
            filt.expose(i, filt.air.position[i])
        original = deepcopy(filt)
        filt.predict(gyro, active)
        for i in range(5):
            ref = deepcopy(original)
            if active[i]:
                ref.predict(gyro, np.arange(5) == i)
            np.testing.assert_array_equal(filt.P[i], ref.P[i])
            np.testing.assert_array_equal(filt.cross[i], ref.cross[i])

    def test_replay_history_is_bounded_and_reversible(self):
        from unittest.mock import Mock

        from lab_playback import Playback

        replay = Playback.__new__(Playback)
        replay._window = {}
        replay.get = Mock(side_effect=lambda i, video: i)
        replay.events = [[str(i // 2), i] for i in range(400)]
        replay._event_times = [float(row[0]) for row in replay.events]
        replay._ordered = True
        for j in (0, 180, 181, 180, 179, 2, 150):
            self.assertEqual(
                list(replay.history(j)), list(range(max(0, j - 110), j + 1))
            )
            self.assertEqual(
                replay.events_at(j),
                [e for e in replay.events if float(e[0]) <= j][-80:],
            )
        self.assertLessEqual(replay.get.call_count, 230)
        replay._ordered = False
        replay.events.reverse()
        replay._event_times.reverse()
        self.assertEqual(
            replay.events_at(60), [e for e in replay.events if float(e[0]) <= 60][-80:]
        )
