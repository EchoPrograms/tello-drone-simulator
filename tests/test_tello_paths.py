"""First-run setup, without changing the user's selected repository."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import tello_paths as paths


class RepoPicker(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.base = Path(directory.name)
        config = self.base / "preferences"
        pref = patch.multiple(
            paths, CONFIG_DIR=config, CONFIG=config / "repository.json"
        )
        pref.start()
        self.addCleanup(pref.stop)
        self.repo = self.base / "Example checkout"
        for name in paths.REQUIRED:
            file = self.repo / name
            file.parent.mkdir(parents=True, exist_ok=True)
            file.touch()
        (self.repo / "data/drone_catalog.json").write_text(
            json.dumps(
                {
                    str(i): dict(color=color, serial_number=f"sim{i}")
                    for i, color in enumerate(
                        ("RED", "GREEN-NEW", "BLUE", "YELLOW-NEW", "BLACK")
                    )
                }
            )
        )

    def test_choose_then_move(self):
        self.assertIsNone(paths.saved_repo())
        with (
            patch("tkinter.Tk"),
            patch("tkinter.messagebox.showerror") as error,
            patch(
                "tkinter.filedialog.askdirectory",
                side_effect=[str(self.base), str(self.repo)],
            ),
        ):
            paths.save_repo(paths.pick_repo())
            error.assert_called_once()
        self.assertEqual(paths.saved_repo(), self.repo.resolve())
        self.repo.rename(self.base / "moved")
        self.assertIsNone(paths.saved_repo())

    def test_cancel_preserves_selection(self):
        paths.save_repo(self.repo)
        with (
            patch("tkinter.Tk"),
            patch("tkinter.filedialog.askdirectory", return_value=""),
        ):
            with self.assertRaises(SystemExit) as cancel:
                paths.pick_repo()
        self.assertEqual(cancel.exception.code, 0)
        self.assertEqual(paths.saved_repo(), self.repo.resolve())
