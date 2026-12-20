"""Exercise the same queued clip controls as the Lab toolbar."""

import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch
from lab_engine import Engine
from lab_playback import Playback
from lab_recordings import recordings
from test_tello_lab import setup


class RecordingTests(unittest.TestCase):
    def test_clip_from_running_clock_and_exit(self):
        sim, args = setup("perfect")
        args.record = False
        args.control = "centralized"
        engine = Engine(None, args, [], None)
        engine.attach(sim)
        sim.sleep(0.27)
        with TemporaryDirectory() as tmp, patch("tello_research.RUNS", Path(tmp)):
            engine.post("record")
            engine.poll()
            self.assertFalse(list(recordings(Path(tmp))))
            sim.sleep(0.15)
            engine.post("record")
            engine.poll()
            [(path, fields)] = recordings(Path(tmp))
            self.assertEqual(engine.latest, path)
            replay = Playback(path)
            self.assertAlmostEqual(replay.duration, 0.15)
            self.assertEqual(replay.frame_at(0.02), 0)
            self.assertEqual(replay.frame_at(0.03), 1)
            self.assertEqual(replay.frame_at(100), replay.n - 1)
            self.assertEqual(fields[4], "No")
            engine.post("record")
            engine.post("quit")
            engine.poll()
            self.assertIsNone(engine.recording)
            self.assertEqual(Playback(engine.latest).n, 1)
            self.assertEqual(len(list(recordings(Path(tmp)))), 2)
