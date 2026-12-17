"""Offline, on-map single-drone localization check."""

import unittest
from types import SimpleNamespace

import numpy as np

from tello_sim import SimFlight


class MatTracking(unittest.TestCase):
    def test_blue_corrects_large_drift_below_90_cm(self):
        sim = SimFlight(
            None, SimpleNamespace(seed=42, cycles=1, position="realistic", hfov=70)
        )
        blue = sim.colors.index("BLUE")
        sim.single = sim.pad = True
        sim.single_index = blue
        sim.flying[blue] = True
        sim.target[blue, 2] = .84
        sim.sleep(5)
        tracker = sim.trackers[blue]
        before = tracker.fixes
        # Corrupt only the estimate. The camera and aircraft stay in place.
        sim.air.position[blue, 0] += 1.587
        for _ in range(10):
            sim.sleep(.1)
            self.assertLess(sim.air.position[blue, 2], .9)
        self.assertGreater(tracker.fixes, before)
        error = np.linalg.norm(sim.xyz[blue, :2] - sim.air.position[blue, :2])
        self.assertLess(error, .05)

    def test_moving_on_mat(self):
        sim = SimFlight(
            None, SimpleNamespace(seed=42, cycles=1, position="realistic", hfov=70)
        )
        sim.single = sim.pad = True
        sim.takeoff()
        tracker = sim.trackers[0]
        errors, inliers, locations = [], [], []
        seen = tracker.seen
        for point in ((0.5, 0.2), (0.4, -0.3), (-0.3, -0.35), (-0.2, 0.1)):
            sim.target[0, :2] = point
            for _ in range(25):
                sim.sleep(0.10)
                locations.append(sim.xyz[0, :2].copy())
                errors.append(
                    100 * np.linalg.norm(sim.xyz[0, :2] - sim.air.position[0, :2])
                )
                inliers.append(tracker.matches)
        locks = np.count_nonzero(inliers)
        print(
            f"M12 {locks}/{len(errors)} frames, median {np.median(inliers):.0f} matches, "
            f"mean XY error {np.mean(errors):.2f} cm, P95 {np.percentile(errors, 95):.2f} cm"
        )
        self.assertGreater(np.ptp(locations, axis=0).min(), 0.35)
        self.assertEqual(tracker.frame.shape, (240, 320))
        self.assertEqual(tracker.seen-seen,100)
        self.assertGreater(locks, 75)
        self.assertLess(np.mean(errors), 5)
        sim.configure_position("perfect", 70)
        np.testing.assert_array_equal(sim.air.position, sim.xyz)


if __name__ == "__main__":
    unittest.main()
