"""Observer controls must not edit the simulated pose or undo manual framing."""

import unittest
import mujoco as mj
import numpy as np
from lab_view import FollowCamera


def pose(yaw):
    half = np.deg2rad(yaw) / 2
    return np.array([1., 2., .3, np.cos(half), 0., 0., np.sin(half)])


class FollowCameraTests(unittest.TestCase):
    def setUp(self):
        self.cam = mj.MjvCamera()
        self.cam.distance = 3.4
        self.cam.elevation = -26
        self.track = FollowCamera()

    def test_short_turn_and_manual_angle(self):
        self.cam.azimuth = 179
        self.track.update(self.cam, pose(179), 0)
        self.track.orbit(self.cam, 45)
        target = pose(-179)
        self.track.update(self.cam, target, .02)
        self.assertTrue(224 < self.cam.azimuth < 226)
        for tick in range(2, 151):
            self.track.update(self.cam, target, tick * .02)
        self.assertAlmostEqual(self.cam.azimuth, 226, places=5)
        self.assertEqual(self.cam.distance, 3.4)
        self.assertEqual(self.cam.elevation, -26)
        np.testing.assert_array_equal(target, pose(-179))

    def test_pan_rotates_with_subject(self):
        self.cam.azimuth = 0
        self.track.pan[:] = [1., 0., .1]
        self.track.update(self.cam, pose(0), 0)
        for tick in range(1, 121):
            self.track.update(self.cam, pose(90), tick / 30)
        np.testing.assert_allclose(self.cam.lookat, [1, 3, .4], atol=1e-6)

    def test_vertical_pose_holds_heading(self):
        self.cam.azimuth = 60
        self.track.update(self.cam, pose(60), 0)
        vertical = pose(0)
        vertical[3:] = [2**-.5, 0, 2**-.5, 0]
        self.track.update(self.cam, vertical, .1)
        self.assertAlmostEqual(self.cam.azimuth, 60)

    def test_same_turn_at_different_frame_rates(self):
        angles = []
        for fps in (20, 120):
            self.cam.azimuth = 0
            tracker = FollowCamera()
            tracker.update(self.cam, pose(0), 0)
            for tick in range(1, fps // 4 + 1):
                tracker.update(self.cam, pose(90), tick / fps)
            angles.append(self.cam.azimuth)
        self.assertAlmostEqual(*angles)
