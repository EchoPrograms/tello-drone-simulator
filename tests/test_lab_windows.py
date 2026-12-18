"""Workstation shortcut and transient window behavior."""

import os
from types import SimpleNamespace
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6 import QtGui as G, QtWidgets as W
from lab_dialogs import dialog
from lab_ui import Lab


class LabWindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = W.QApplication.instance() or W.QApplication([])

    def test_nested_dialog_ownership(self):
        main = W.QMainWindow()
        self.addCleanup(main.close)
        main.show()
        main.activateWindow()
        self.app.processEvents()
        options = dialog("Options")
        self.addCleanup(options.reject)
        options.show()
        self.app.processEvents()
        self.assertIs(options.parentWidget(), main)
        self.assertIs(options.windowHandle().transientParent(), main.windowHandle())
        nested = dialog("Nested")
        self.assertIs(nested.parentWidget(), options)
        nested.reject()

    def test_rebind_and_clear(self):
        action = G.QAction()
        window = SimpleNamespace(actions={"Pause": action})
        for key, expected in [
            ("Space", "Resume (Space)"),
            ("F6", "Resume (F6)"),
            ("", "Resume"),
        ]:
            action.setShortcut(key)
            self.assertEqual(Lab.shortcut_label(window, "Pause", "Resume"), expected)
