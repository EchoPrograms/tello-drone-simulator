"""Check GUI delivery and safe handoff between live, paused and replay views."""

import threading
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from PySide6 import QtCore as Q, QtWidgets as W

from lab_pacing import FramePacer
from lab_ui import Image
from lab_render_jobs import RenderLane, prepare_image


class WorkerChecks(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = W.QApplication.instance() or W.QApplication([])

    def test_image_owns_data_and_preserves_aspect(self):
        a = np.full((4, 10, 3), (22, 77, 133), np.uint8)
        image = prepare_image(a[:, 1:-1], Q.QSize(12, 12))
        a.fill(0)
        self.assertEqual(image.size(), Q.QSize(12, 6))
        self.assertEqual(image.pixelColor(0, 0).getRgb(), (22, 77, 133, 255))

    def test_preview_single_flight_and_discard_on_reset(self):
        seen = []
        lane = RenderLane(None, lambda *args: seen.append(args) or True)
        self.addCleanup(lane.close)
        renderer = SimpleNamespace(c={}, renderer=None, prepare_view=lambda: None,
                                   view_key=lambda *_: 1)
        frame = object()
        args = (renderer, frame, [], set(), 0, Q.QSize(640, 360), "Orbit")
        with patch("lab_render_jobs.glfw.make_context_current"), \
             patch("lab_render_jobs.preview", return_value="image") as preview:
            lane.submit(*args)
            lane.submit(*args)
            stale = lane.pending[0]
            lane.drain()
            lane.submit(*args)
            lane.finish(stale)
            self.assertFalse(seen)
            lane.finish(lane.pending[0])
            lane.submit(*args)
            self.app.processEvents()
            self.assertEqual(preview.call_count, 2)
            self.assertEqual(seen, [(frame, "Orbit", "image")])

    def test_quiet_profile_uses_available_headroom(self):
        from lab_pacing import FramePacer
        pacer = FramePacer()
        pacer.next_check = float("inf")
        pacer.saver = True
        for tick in range(90):
            pacer.sample(.008)
            self.assertTrue(pacer.due(tick / 45, 45, "Automatic", .1))
        for tick in range(90, 180):
            if pacer.due(tick / 45, 45, "Automatic", .1):
                pacer.sample(.016)
        self.assertEqual(pacer.divisor, 2)

    def test_telemetry_columns_and_preview_survive_model_swap(self):
        from test_tello_lab import setup
        from lab_engine import snapshot
        from lab_view import Render
        from lab_render_jobs import transferable
        from lab_ui import Image
        import glfw

        sim, args = setup()
        sim.sleep(.2)
        f = snapshot(sim)
        np.testing.assert_array_equal(f.metrics[:, :3], f.pos)
        np.testing.assert_array_equal(f.metrics[:, 9:13], sim.hw.rpm)
        np.testing.assert_array_equal(f.metrics[:, 18], sim.net.command_ms)
        if not glfw.init():
            self.skipTest("No GLFW display")
        renderer = Render(sim.model, args.config)
        self.addCleanup(renderer.close)
        if not transferable(renderer.renderer):
            self.skipTest("No transferable context")
        renderer.load(f)
        flags = {"Identity", "Warning"}
        reference = Image()
        reference.resize(800, 450)
        reference.show_rgb(renderer.preview_frame(f, [], flags, 0)[0])
        seen = []
        lane = RenderLane(None, lambda f, mode, result: seen.append(result[0]) or True)
        self.addCleanup(lane.close)
        lane.submit(renderer, f, [], flags, 0, reference.size(), "Orbit")
        future = lane.pending[0]
        future.result(timeout=10)
        lane.finish(future)
        self.assertEqual(seen[0], reference.pixmap().toImage())
        # A second job is still outstanding at reset. Drain it before
        # releasing resources, then ensure no callback overwrites the UI.
        renderer.cam.azimuth += 20
        lane.submit(renderer, f, [], flags, 0, reference.size(), "Orbit")
        lane.drain()
        self.app.processEvents()
        self.assertEqual(len(seen), 1)

    def test_single_stall_and_pending_firmware_read_do_not_throttle(self):
        from concurrent.futures import Future
        from unittest.mock import Mock
        from lab_pacing import FramePacer

        pacer = FramePacer()
        worker = Mock()
        job = worker.submit.return_value = Future()
        pacer.poll_profile(1, worker)
        pacer.poll_profile(2, worker)
        worker.submit.assert_called_once()
        self.assertFalse(pacer.saver)
        job.set_result(True)
        pacer.poll_profile(3, worker)
        self.assertTrue(pacer.saver)
        self.assertTrue(pacer.due(3, 45, "Automatic", 1))
        self.assertTrue(pacer.due(3.02, 45, "Automatic", .1))
        self.assertEqual(pacer.divisor, 1)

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

    def test_apartment_overview_and_placement_scale(self):
        import lab_config
        from lab_ui import Lab
        from test_tello_lab import setup
        from lab_engine import snapshot

        cfg = lab_config.room("Furnished apartment")
        sim, _ = setup(**cfg)
        f = snapshot(sim)
        ui = SimpleNamespace(renderer=SimpleNamespace(c=cfg), in_placement=False,
                             prefs={"light_background": False}, hist=[], engine=SimpleNamespace(index=0))
        _, project = Lab.map(ui, f, set())
        self.assertEqual(project((-7, 5)), (151, 35))
        self.assertEqual(project((7, -5)), (809, 505))
        ui.in_placement = True
        _, project = Lab.map(ui, f, set())
        self.assertEqual(project((1, 1)), (630, 120))
