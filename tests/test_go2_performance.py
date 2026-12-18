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
