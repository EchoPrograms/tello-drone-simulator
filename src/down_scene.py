"""Grayscale MuJoCo exposures, isolated from the observer's GL context and overlays."""

import atexit
import sys
from concurrent.futures import Future
from copy import copy
from queue import SimpleQueue
from threading import Lock, Thread

import cv2 as cv
import mujoco as mj
import numpy as np

from tello_body import Blades

_jobs = SimpleQueue()
_lock = Lock()
_thread = None


class Sensor:
    def __init__(self):
        if (
            sys.platform.startswith("linux")
            and mj.GLContext.__module__ == "mujoco.glfw"
        ):
            from mujoco.egl import GLContext
        else:
            GLContext = mj.GLContext
        self.gl = GLContext(320, 240)
        self.gl.make_current()
        self.assets = self.context = self.model = self.room = None
        self.viewport = mj.MjrRect(0, 0, 320, 240)
        self.rgb = np.empty((240, 320, 3), np.uint8)
        self.option = mj.MjvOption()
        self.option.geomgroup[:] = 1
        self.camera = mj.MjvCamera()
        self.camera.type = mj.mjtCamera.mjCAMERA_FIXED

    def close(self):
        if self.context is not None:
            self.context.free()
            self.context = None
        self.gl.free()

    def capture(self, sim, index):
        model = sim.model
        if self.assets is not sim.asset_set:
            if self.context is not None:
                self.context.free()
            # Size shadow and offscreen buffers for the 320x240 sensor only.
            optics = copy(sim.asset_set)
            optics.vis.quality.shadowsize = 1024
            optics.vis.quality.offsamples = 0
            optics.vis.global_.offwidth = 320
            optics.vis.global_.offheight = 240
            self.context = mj.MjrContext(optics, mj.mjtFontScale.mjFONTSCALE_100)
            mj.mjr_setBuffer(mj.mjtFramebuffer.mjFB_OFFSCREEN, self.context)
            self.assets = sim.asset_set
            self.room = sim.camera.room
        elif self.room is not sim.camera.room:
            mj.mjr_uploadTexture(
                self.assets, self.context, self.assets.texture("print").id
            )
            self.room = sim.camera.room
        if self.model is not model:
            self.model = model
            self.data = mj.MjData(model)
            self.scene = mj.MjvScene(model, maxgeom=model.ngeom + 100)
            self.blades = Blades(model)
            self.last = None
        # Only transform the detached render pose once per simulation instant.
        if self.last != sim.data.time or not np.array_equal(
            self.data.qpos, sim.data.qpos
        ):
            self.last = self.data.time = sim.data.time
            self.data.qpos[:] = sim.data.qpos
            self.data.ctrl[:] = sim.data.ctrl
            mj.mj_fwdKinematics(model, self.data)
            self.blades.update(self.data)
        self.camera.fixedcamid = sim.down_ids[index]
        scene = self.scene
        mj.mjv_updateScene(
            model,
            self.data,
            self.option,
            None,
            self.camera,
            mj.mjtCatBit.mjCAT_ALL,
            scene,
        )
        # Keep the optical near plane independent of apartment dimensions.
        for eye in scene.camera:
            scale = 0.004 / eye.frustum_near
            eye.frustum_top *= scale
            eye.frustum_bottom *= scale
            eye.frustum_center *= scale
            eye.frustum_near = 0.004
        if sim.mat != "Original":
            pad = model.geom("pad_surface").id
            for g in scene.geoms[: scene.ngeom]:
                if g.objtype == mj.mjtObj.mjOBJ_GEOM and g.objid == pad:
                    material = model.material(sim.mat)
                    g.texid = model.texture(
                        "bare" if sim.mat == "Slate" else "checks"
                    ).id
                    g.texrepeat[:] = material.texrepeat
                    g.rgba[:] = material.rgba
                    break
        if sim.circle is not None:
            # A physical-size visual tag in the 3D scene, subject to occlusion.
            base = self.data.body("base_link")
            for j, (r, tone) in enumerate(
                ((0.107, 0.005), (0.087, 1.0), (0.058, 0.005), (0.028, 1.0))
            ):
                geom = scene.geoms[scene.ngeom]
                mj.mjv_initGeom(
                    geom,
                    mj.mjtGeom.mjGEOM_BOX,
                    np.array([r, r, 0.0005]),
                    base.xpos + base.xmat.reshape(3, 3)[:, 2] * (0.078 + j * 0.0015),
                    base.xmat,
                    np.array([tone, tone, tone, 1.0], np.float32),
                )
                geom.specular = 0
                scene.ngeom += 1
        mj.mjr_render(self.viewport, scene, self.context)
        mj.mjr_readPixels(self.rgb, None, self.viewport, self.context)
        return cv.flip(cv.cvtColor(self.rgb, cv.COLOR_RGB2GRAY), 0)


def _worker():
    sensor = None
    try:
        while (job := _jobs.get()) is not None:
            sim, index, result = job
            try:
                if sensor is None:
                    sensor = Sensor()
                    atexit.register(_shutdown)
                result.set_result(sensor.capture(sim, index))
            except Exception as exc:  # noqa: BLE001 - propagate to the physics caller
                result.set_exception(exc)
            finally:
                del job, sim, result
    finally:
        if sensor is not None:
            sensor.close()


def _shutdown():
    _jobs.put(None)
    _thread.join()


def render(sim, index):
    # One GL owner across model resets. The caller holds the physics state
    # steady until the exposure has completed.
    global _thread
    with _lock:
        if _thread is None:
            _thread = Thread(target=_worker, name="down-camera", daemon=True)
            _thread.start()
    result = Future()
    _jobs.put((sim, index, result))
    return result.result()
