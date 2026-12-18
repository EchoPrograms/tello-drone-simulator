import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from go2_terminal import Screen, Terminal
from lab_pacing import FramePacer
from lab_ui import Image


class WorkstationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_terminal_keys(self):
        terminal = Terminal()
        with patch.object(terminal, "send") as send:
            for key, mods, raw in [
                (Qt.Key_C, Qt.ControlModifier, b"\x03"),
                (Qt.Key_D, Qt.ControlModifier, b"\x04"),
                (Qt.Key_Up, Qt.NoModifier, b"\x1b[A"),
                (Qt.Key_Tab, Qt.NoModifier, b"\t"),
                (Qt.Key_Return, Qt.NoModifier, b"\r"),
            ]:
                QTest.keyClick(terminal, key, mods)
                send.assert_called_with(raw)
        terminal.close()

    def test_terminal_glyphs_follow_cursor_grid(self):
        import pyte
        terminal = Terminal()
        terminal.resize(830, 130)
        terminal.show()
        self.app.processEvents()
        terminal.message = ""
        stream = pyte.Stream(terminal.screen)
        stream.feed("x" * 70 + "\r\n" + " " * 69 + "x")
        image = terminal.viewport().grab().toImage()
        # Identical glyphs at column 0 and 69 must have identical ink,
        # regardless of the preceding text or a style change.
        def cell(col, row):
            return image.copy(6 + terminal.dx * col, 3 + row * terminal.dy,
                              terminal.dx, terminal.dy)
        self.assertNotEqual(cell(0, 0), cell(0, 1))
        self.assertEqual(cell(0, 0), cell(69, 0))
        self.assertEqual(cell(0, 0), cell(69, 1))
        terminal.close()

    def test_no_stale_rows_after_resize(self):
        screen = Screen(24, 10, lambda _: None)
        for i in range(6):
            screen.draw(str(i))
            screen.carriage_return()
            screen.linefeed()
        screen.draw("user@go2 $")
        screen.resize(4, 24)
        self.assertEqual(len(screen.history), 3)
        self.assertEqual(screen.display[3].strip(), "user@go2 $")
        screen.resize(10, 24)
        self.assertTrue(all(not line.strip() for line in screen.display[4:]))

    def test_resize_and_reused_video(self):
        w = Image()
        image = np.zeros((64, 96, 3), dtype=np.uint8)
        self.assertTrue(w.show_rgb(image))
        image[:] = 255
        self.assertTrue(w.show_rgb(image))
        image.flags.writeable = False
        self.assertTrue(w.show_rgb(image))
        self.assertFalse(w.show_rgb(image))
        w.resize(500, 300)
        self.assertTrue(w.show_rgb(image))
        w.close()

    def test_pacing_recovers(self):
        pacer = FramePacer()
        pacer.next_check = float("inf")
        for i in range(120):
            if pacer.due(i / 60, 60, "Automatic", 0):
                pacer.sample(0.032)
        self.assertGreater(pacer.divisor, 1)
        for i in range(120, 720):
            if pacer.due(i / 60, 60, "Automatic", 0):
                pacer.sample(0.003)
        self.assertEqual(pacer.divisor, 1)
        n = sum(pacer.due(12 + i / 60, 60, "Power saver", 0) for i in range(60))
        self.assertEqual(n, 30)
        self.assertTrue(pacer.due(13, 60, "Fixed", 1.0))
        self.assertEqual(pacer.divisor, 1)

    def test_camera_cache_follows_the_exposure_and_view(self):
        from types import SimpleNamespace
        from lab_ui import Lab

        class Ui:
            camera_views = {}
            cached_image = Lab.cached_image
            camera_frame = Lab.camera_frame

        ui = Ui()
        tr = SimpleNamespace(frame=np.zeros((24, 32), np.uint8))
        f = SimpleNamespace(track=[tr])
        raw = ui.camera_frame(f, 0, "Raw")
        self.assertIs(raw, ui.camera_frame(f, 0, "Raw"))
        self.assertIsNot(raw, ui.camera_frame(f, 0, "Threshold"))
        tr.frame = np.full_like(tr.frame, 90)
        self.assertTrue((ui.camera_frame(f, 0, "Raw") == 90).all())
        self.assertTrue((ui.camera_frame(f, 0, "Threshold") == 255).all())
