"""Single-flight rendering. Only the GUI thread prepares scenes and owns widgets."""

from concurrent.futures import ThreadPoolExecutor
import time

import glfw
import numpy as np
from PySide6 import QtCore as Q, QtGui as G

from lab_view import overlay


def transferable(renderer):
    # This handoff is specific to GLFW. Keep other context implementations
    # on their creating thread, including headless EGL and OSMesa.
    context = getattr(renderer, "_gl_context", None)
    return type(context).__module__ == "mujoco.glfw"


def raster(renderer):
    try:
        # MuJoCo makes this renderer's context current before drawing.
        return renderer.render()
    finally:
        glfw.make_context_current(None)


def prepare_image(pixels, size):
    img = np.ascontiguousarray(pixels)
    h, w = img.shape[:2]
    image = G.QImage(img.data, w, h, 3*w, G.QImage.Format_RGB888)
    # Conversion owns the storage independently of the numpy buffer. All
    # QPixmap creation, painting and widget calls remain on the UI thread.
    return image.convertToFormat(G.QImage.Format_RGB32).scaled(
        size, Q.Qt.KeepAspectRatio, Q.Qt.SmoothTransformation
    )


def preview(renderer, project, frame, history, flags, index, size, crop=True):
    start = time.perf_counter()
    img = raster(renderer)
    overlay(img, frame, project, history, flags, index)
    if crop and img.shape[1] == 960 and size.width()/max(1, size.height()) < 1.38:
        img = img[:, 98:-98]
        original = project
        def project(point):
            p = original(point)
            return (p[0]-98, p[1]) if p else None
    image = prepare_image(img, size)
    return image, img.shape[1::-1], project, time.perf_counter()-start


class RenderLane(Q.QObject):
    """Never queue old views. A new pose can only replace a completed job."""
    ready = Q.Signal(object)

    def __init__(self, parent, present):
        super().__init__(parent)
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="viewport")
        self.ready.connect(self.finish, Q.Qt.QueuedConnection)
        self.present = present
        self.pending = self.last = None

    def submit(self, renderer, frame, history, flags, index, size, mode):
        if self.pending is not None:
            return
        key = id(frame), renderer.view_key(flags, index), size, mode
        if key == self.last:
            return
        # A GLFW context cannot be bound to two threads. Release any context
        # still bound after initialisation or synchronous replay export.
        glfw.make_context_current(None)
        project = renderer.prepare_view()
        future = self.worker.submit(preview, renderer.renderer, project, frame,
                                    tuple(history), flags, index, size,
                                    getattr(renderer, "c", {}).get("room") != "Furnished apartment")
        self.pending = future, key, frame, mode
        future.add_done_callback(self.ready.emit)

    @Q.Slot(object)
    def finish(self, future):
        if self.pending is None or self.pending[0] is not future:
            return
        _, key, frame, mode = self.pending
        self.pending = None
        if self.present(frame, mode, future.result()):
            self.last = key

    def drain(self):
        # Before a model swap, export or shutdown the old scene must be idle.
        if self.pending is not None:
            future, *_ = self.pending
            self.pending = None
            future.result()
        self.last = None

    def close(self):
        self.drain()
        self.worker.shutdown()
