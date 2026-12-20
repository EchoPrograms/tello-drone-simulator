"""Clearing a preview works offline and never destroys a saved survey."""
import fcntl
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import go2_mapping as mapping
from lab_style import W, G
from lab_ui import column


class ClearMapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = W.QApplication.instance() or W.QApplication([])

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        patcher = patch.object(mapping, "RUNS", root)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.folder = root / "robot/home/world-map"
        self.folder.mkdir(parents=True)
        pix = G.QPixmap(24, 24)
        pix.fill(G.QColor("white"))
        self.assertTrue(pix.save(str(self.folder / "map.png")))
        for name in ("world.npz", "diagnostics.npz", "notes.txt"):
            (self.folder / name).write_bytes(b"saved")
        (self.folder / "scans-123").mkdir()

    def panel(self):
        lab = W.QWidget()
        self.addCleanup(lab.deleteLater)
        lab.tabs = W.QTabWidget(lab)
        lab.engine = NS(messages=[], paused=False, active=False)
        panel = NS(lab=lab, running=False, busy=None, guest=NS(connected=False, lock_busy=False, inhibit=False))
        display = mapping.Mapping(panel, column)
        display.update(1., True)
        return display

    def test_saved_cloud_orbit_height_and_clear(self):
        import numpy as np
        from PySide6.QtTest import QTest
        from PySide6.QtCore import Qt
        np.savez(self.folder/"world.npz", points_xyz=[[1.,2.,0.],[2.,1.,1.2]])
        display = self.panel()
        self.assertIs(display.display.currentWidget(), display.cloud)
        self.assertEqual(len(display.cloud.points), 2)
        initial = display.cloud.azimuth
        QTest.keyClick(display.cloud, Qt.Key_Left)
        self.assertNotEqual(display.cloud.azimuth, initial)
        display.fit.click()
        self.assertEqual(display.cloud.azimuth, initial)
        display.height.setValue(.8)
        self.assertEqual(display.cloud.limit, .8)
        display.view.setCurrentText("Occupancy")
        display.update(2.,True)
        self.assertIs(display.display.currentWidget(), display.preview)
        display.clear.click()
        self.assertEqual(len(display.cloud.points), 0)

    def test_clear_offline_and_reopen(self):
        display = self.panel()
        self.assertIsNotNone(display.source)
        self.assertTrue(display.clear.isEnabled())
        display.clear.click()
        self.assertIsNone(display.source)
        self.assertFalse(display.legend.text())
        self.assertTrue(display.preview.pixmap().isNull())
        saved, = self.folder.glob("cleared-*")
        self.assertEqual({p.name for p in saved.iterdir()}, set(mapping.OUTPUTS))
        self.assertTrue((self.folder / "scans-123").is_dir())
        self.assertTrue((self.folder / "notes.txt").is_file())
        reopened = self.panel()
        self.assertFalse(reopened.clear.isEnabled())
        self.assertIsNone(reopened.source)
        (saved / "map.png").rename(self.folder / "map.png")
        reopened.update(2., True)
        self.assertIsNotNone(reopened.source)
        reopened.path.unlink()
        reopened.update(3., True)
        self.assertIsNone(reopened.source)

    def test_terminal_survey_holds_lock(self):
        with (self.folder.parent / ".go2-mapping.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            with self.assertRaises(BlockingIOError):
                mapping.archive_map(self.folder)
        self.assertTrue((self.folder / "map.png").exists())

    def test_running_host_with_old_bridge_then_reconnect(self):
        import socket
        display = self.panel()
        display.panel.running = True
        link = self.folder.parent / "dds-v2"
        with patch("go2_bridge.LINK", link), socket.socket(socket.AF_UNIX) as old:
            old.bind(str(link.with_name("dds")))
            display.update(2., True)
            self.assertIn("Old SDK2 bridge", display.status.text())
            self.assertFalse(display.mapper.isEnabled())
            link.with_name("dds").unlink()
            display.update(3., True)
            self.assertIn("Host running", display.status.text())
            display.panel.guest.lock_busy = True
            display.update(4., True)
            self.assertIn("Another Lab", display.status.text())
            display.panel.guest.connected = True
            display.update(5., True)
            self.assertTrue(display.mapper.isEnabled())
            self.assertTrue(display.explore.isEnabled())
            self.assertNotIn("bridge", display.status.text())
