"""Offscreen Qt key routing and flight-thread handoff checks."""

import os
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6 import QtWidgets as W
from PySide6.QtCore import Qt, QEvent
from PySide6.QtTest import QTest
from lab_ui import Lab
from lab_engine import Engine
from tello_sim import SimFlight


class InputWindow(W.QMainWindow):
    # Exercise the workstation handlers without starting OpenGL or a flight.
    eventFilter = Lab.eventFilter
    piloting = Lab.piloting
    controls = Lab.controls
    clear_controls = Lab.clear_controls
    select_aircraft = Lab.select_aircraft


class InputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = W.QApplication.instance() or W.QApplication([])

    def setUp(self):
        w = self.w = InputWindow()
        e = self.e = w.engine = Engine(None, SimpleNamespace(record=False), [], None)
        e.manual = e.active = True
        w.c = {"controller_gain": 1}
        w.keys = set()
        w.review = None
        w.in_placement = False
        self.selector = W.QComboBox(w)
        self.selector.addItems(["Black", "Red", "Green"])
        self.selector.currentIndexChanged.connect(w.select_aircraft)
        self.selector.setCurrentIndex(1)
        self.editor = W.QSpinBox(w)
        self.editor.move(0, 50)
        w.show()
        w.activateWindow()
        self.selector.setFocus()
        self.app.processEvents()
        self.app.installEventFilter(w)
        gamepad = patch("lab_ui.glfw.joystick_is_gamepad", return_value=False)
        gamepad.start()
        self.addCleanup(gamepad.stop)

    def tearDown(self):
        self.app.removeEventFilter(self.w)
        self.w.close()

    def test_selector_arrows_and_switch(self):
        QTest.keyPress(self.selector, Qt.Key_Down)
        self.assertEqual(self.e.pilot_input, (1, (0, 0, -1, 0)))
        self.assertEqual(self.selector.currentIndex(), 1)
        self.selector.setCurrentIndex(2)
        self.assertEqual(self.e.pilot_input, (2, (0, 0, 0, 0)))
        QTest.keyRelease(self.w, Qt.Key_Down)
        QTest.keyPress(self.selector, Qt.Key_W)
        self.assertEqual(self.e.pilot_input, (2, (1, 0, 0, 0)))
        self.app.sendEvent(self.w, QEvent(QEvent.WindowDeactivate))
        self.assertFalse(self.w.keys)
        self.assertFalse(any(self.e.pilot_input[1]))

    def test_yaw_arrows_and_aliases(self):
        self.w.c["controller_gain"] = 0.5
        for arrow, alias, yaw in ((Qt.Key_Left, Qt.Key_Q, 0.5),
                                  (Qt.Key_Right, Qt.Key_E, -0.5)):
            QTest.keyPress(self.selector, arrow)
            self.assertEqual(self.e.pilot_input, (1, (0, 0, 0, yaw)))
            QTest.keyPress(self.selector, alias)
            self.assertEqual(self.e.pilot_input[1][3], yaw)
            QTest.keyRelease(self.selector, arrow)
            self.assertEqual(self.e.pilot_input[1][3], yaw)
            QTest.keyRelease(self.selector, alias)
            self.assertFalse(any(self.e.pilot_input[1]))
            self.assertEqual(self.selector.currentIndex(), 1)

    def test_editor_and_normal_navigation(self):
        self.editor.setFocus()
        QTest.keyClick(self.editor, Qt.Key_Up)
        self.assertEqual(self.editor.value(), 1)
        self.assertFalse(self.w.keys)
        self.selector.setFocus()
        self.e.manual = False
        QTest.keyClick(self.selector, Qt.Key_Up)
        self.assertEqual(self.e.index, 0)

    def test_placement_preserves_explicit_pause(self):
        for paused in (False, True):
            self.e.paused = paused
            self.e.post("placement", True)
            self.e.poll()
            self.assertTrue(self.e.paused)
            self.e.post("placement", False)
            self.e.poll()
            self.assertEqual(self.e.paused, paused)

    def test_actions_keep_original_recipient(self):
        self.e.sim = Mock()
        self.e.sim.flying = [True] * 5
        self.e.pilot.toggle_flight = Mock()
        self.e.post("toggle", self.e.index)
        self.e.post("cut", self.e.index)
        self.selector.setCurrentIndex(2)
        self.e.poll()
        self.assertEqual(self.e.pilot.index, 1)
        self.e.sim.cut_motors.assert_called_once_with(1)

    def test_land_while_takeoff_is_settling(self):
        s = SimFlight(None, SimpleNamespace(seed=42, cycles=1, network="clean"))
        pilot = self.e.pilot
        pilot.sim = s
        pilot.toggle_flight()
        s.sleep(.2)
        self.assertTrue(s.flying[0])
        self.assertEqual(s.net.active[0].name, "takeoff")
        pilot.toggle_flight()
        s.sleep(.1)
        self.assertTrue(s.radio.descending[0])
