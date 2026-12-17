"""Offscreen chart checks at compact and expanded workstation sizes."""

import os
from types import SimpleNamespace
import unittest

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtWidgets import QApplication
from lab_chart import TelemetryChart


class ChartTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_time_window_and_resize(self):
        chart = TelemetryChart()
        frames = [
            SimpleNamespace(
                t=t, metrics=np.array([[v], [1000]]), colors=["BLUE", "GREEN"]
            )
            for t, v in [(11, 1), (11.3, np.nan), (12, 1)]
        ]
        other = SimpleNamespace(times=np.arange(30, 34), metrics=np.ones((4, 2, 1)))
        chart.set_samples(frames, 0, [0], other, 10)
        self.assertEqual(len(chart.series), 2)
        np.testing.assert_allclose(chart.series[0][0], [11, 12])
        np.testing.assert_allclose(chart.series[1][0], [11, 11.3, 12])
        for width, height in [(1904, 108), (800, 255)]:
            chart.resize(width, height)
            image = chart.grab()
            self.assertEqual(image.deviceIndependentSize(), chart.size())
            self.assertFalse(image.isNull())
        chart.set_samples(frames, 0, [], None, 0)
        self.assertFalse(chart.series)
        self.assertFalse(chart.grab().isNull())
