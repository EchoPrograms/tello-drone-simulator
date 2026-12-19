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
        panel = NS(lab=lab, guest=NS(connected=False))
        display = mapping.Mapping(panel, column)
        display.update(1., True)
        return display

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
