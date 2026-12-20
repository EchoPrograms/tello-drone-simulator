"""Render only detached data. Diagnostic geometry is drawn after RGB capture."""

from collections import deque
from itertools import pairwise

import cv2 as cv
import mujoco as mj
import numpy as np

from tello_body import Blades

COLORS = {
    "RED": (255, 101, 110),
    "BLUE": (80, 163, 255),
    "YELLOW": (255, 212, 85),
    "GREEN": (100, 230, 139),
    "BLACK": (168, 168, 194),
}
CYAN = (71, 230, 228)
WHITE = (238, 246, 252)
APARTMENT_VIEWS = {
    "Solid walls": {"Ceiling": 0., "Light": 0.},
    "Enclosed": {},
    "Cutaway": {"Wall": .26, "Ceiling": .015, "Light": .14},
}


class FollowCamera:
    """Smooth horizontal heading without inheriting pitch, roll or motor vibration."""

    def __init__(self):
        self.pan = np.zeros(3)
        self.offset = 0.
        self.heading = None
        self.last = None

    def orbit(self, cam, degrees):
        cam.azimuth += degrees
        # Take over from the entry transition at the currently displayed angle.
        if self.heading is not None:
            self.offset = cam.azimuth - self.heading

    def update(self, cam, pose, now):
        dt = 1/60 if self.last is None else min(.1, max(0., now - self.last))
        self.last = now
        w, x, y, z = pose[3:7]
        # Horizontal projection of body +X. Heading is undefined near vertical.
        fx, fy = 1 - 2*(y*y + z*z), 2*(w*z + x*y)
        if fx*fx + fy*fy > .04:
            self.heading = np.degrees(np.arctan2(fy, fx))
        if self.heading is not None:
            error = (self.heading + self.offset - cam.azimuth + 180) % 360 - 180
            turn = error * -np.expm1(-dt / .15)
            cam.azimuth += turn
            # A panned subject stays on the same side of the frame in a turn.
            angle = np.deg2rad(turn)
            c, s = np.cos(angle), np.sin(angle)
            a, b = self.pan[:2]
            self.pan[:2] = c*a - s*b, s*a + c*b
        cam.lookat[:] += -np.expm1(-dt / .065) * (pose[:3] + self.pan - cam.lookat)


OVERLAYS = [
    "Identity",
    "Estimate",
    "Uncertainty",
    "Actual trail",
    "Estimated trail",
    "Command path",
    "Velocity",
    "Acceleration",
    "Camera",
    "ToF",
    "Flow",
    "Thrust",
    "Wake",
    "Radio",
    "Separation",
    "Warning",
]


def color(f, i):
    return COLORS[f.colors[i].split("-")[0]]


def label(img, p, text, c=WHITE, size=0.49):
    for ink, t in [((6, 13, 23), 3), (c, 1)]:
        cv.putText(
            img, text, tuple(p), cv.FONT_HERSHEY_SIMPLEX, size, ink, t, cv.LINE_AA
        )


def _trails(history, flags, project):
    """Project all aircraft together. A missing fix breaks both adjacent segments."""
    paths = {}
    if len(history) == 0:
        return paths
    mapped = None
    for name, key in (
        ("Actual trail", "pos"),
        ("Estimated trail", "est"),
        ("Command path", "target"),
    ):
        if name not in flags:
            continue
        xyz = np.asarray([getattr(h, key) for h in history])
        xy, valid = project.batch(xyz)
        if key != "pos":
            if mapped is None:
                mapped = np.asarray([h.mapped for h in history], dtype=bool)
            valid &= mapped
        paths[key] = (np.ascontiguousarray(xy.transpose(1, 0, 2)), valid.T)
    return paths


def _stroke(img, points, valid, ink, dashed):
    # OpenCV draws each segment with the same AA rasterizer as cv.line.
    edges = valid[1:] & valid[:-1]
    if edges.any():
        breaks = np.flatnonzero(~edges) + 1
        runs = np.split(points, breaks) if breaks.size else (points,)
        for run in runs:
            if len(run) < 2:
                continue
            if not dashed:
                cv.polylines(img, [run], False, ink, 1, cv.LINE_AA)
                continue
            # Short command segments are solid. Split only the long jumps.
            delta = np.diff(run, axis=0)
            jumps = np.flatnonzero((delta * delta).sum(axis=1) >= 36)
            start = 0
            for j in jumps:
                if j > start:
                    cv.polylines(img, [run[start : j + 1]], False, ink, 1, cv.LINE_AA)
                n = min(60, int(np.linalg.norm(delta[j]) / 6) + 1)
                ends = (run[j] + delta[j] * np.arange(n + 1)[:, None] / n).astype(
                    np.int32
                )
                cv.polylines(
                    img,
                    list(ends[: n // 2 * 2].reshape(-1, 2, 2)),
                    False,
                    ink,
                    1,
                    cv.LINE_AA,
                )
                if n % 2:
                    cv.line(img, ends[-2], ends[-1], ink, 1, cv.LINE_AA)
                start = j + 1
            if start < len(run) - 1:
                cv.polylines(img, [run[start:]], False, ink, 1, cv.LINE_AA)
    if dashed and valid[-1]:
        cv.drawMarker(img, points[-1], WHITE, cv.MARKER_TILTED_CROSS, 12, 1)


def overlay(img, f, project, history, flags, index):
    def line(a, b, c=WHITE, w=1):
        a, b = project(a), project(b)
        if a is not None and b is not None:
            cv.line(img, a, b, c, w, cv.LINE_AA)

    paths = _trails(history, flags, project)
    for i, p in enumerate(f.pos):
        xy = project(p)
        if xy is None:
            continue
        col = color(f, i)
        e = f.est[i]
        if "Identity" in flags:
            # Keep the aircraft silhouette clear, including in close-up views.
            edges = [project(p + axis) for axis in np.eye(3) * 0.105]
            gap = max([14] + [abs(q[0] - xy[0]) + 5 for q in edges if q])
            x = xy[0] + gap
            if x + 13 >= img.shape[1]:
                x = xy[0] - gap - 11
            y = max(15, xy[1] - 9)
            label(img, (x, y), str(i + 1), col, 0.46)
            if i == index:
                cv.line(img, (x, y + 4), (x + 9, y + 4), col, 2, cv.LINE_AA)
        if "Estimate" in flags and f.mapped[i] and project(e):
            cv.drawMarker(img, project(e), CYAN, cv.MARKER_CROSS, 15, 2)
            line(e, p, CYAN)
        if "Uncertainty" in flags and f.mapped[i] and f.stage != "perfect":
            eig, V = np.linalg.eigh(f.cov[i])
            angle = np.linspace(0, 2 * np.pi, 32)
            points = np.tile(e, (32, 1))
            points[:, :2] += (
                np.column_stack((np.sin(angle), np.cos(angle)))
                * np.sqrt(np.maximum(0, eig) * 5.991)
                @ V.T
            )
            for a, b in pairwise(points):
                line(a, b, CYAN)
        for key, (points, valid) in paths.items():
            ink = col if key == "pos" else CYAN if key == "est" else WHITE
            _stroke(img, points[i], valid[i], ink, key == "target")
        if not flags.intersection(("ToF", "Camera", "Thrust", "Wake", "Flow", "Radio")):
            continue
        R = np.empty(9)
        mj.mju_quat2Mat(R, f.q[:35].reshape(5, 7)[i, 3:].copy())
        R = R.reshape(3, 3)
        if "Velocity" in flags:
            line(p, p + f.v[i] * 0.5, col, 2)
        if "Acceleration" in flags:
            line(p, p + f.acc[i] * 0.1, (255, 162, 67), 2)
        if "ToF" in flags and f.tof[i] >= 0:
            line(p, p - R[:, 2] * (f.tof[i] * 0.01 + 0.014), CYAN)
        if "Camera" in flags:
            for x in [-0.75, 0.75]:
                for y in [-1, 1]:
                    d = R @ [
                        x * np.tan(np.deg2rad(f.cam / 2)),
                        y * np.tan(np.deg2rad(f.cam / 2)),
                        -1,
                    ]
                    line(p, p + d * p[2] / max(0.2, -d[2]), (103, 149, 185))
        if "Thrust" in flags:
            for (x, y), thrust in zip(
                ((-0.044, -0.041), (-0.044, 0.041), (0.044, -0.041), (0.044, 0.041)),
                f.ctrl[:20].reshape(5, 4)[i],
            ):
                root = p + R @ [x, y, 0]
                line(root, root + R[:, 2] * thrust, WHITE, 2)
        if "Wake" in flags and f.flying[i]:
            for sign in [-1, 1]:
                line(p, p + R @ [0.16 * sign, 0, -0.62], (71, 150, 205))
            label(img, (xy[0] + 14, xy[1] + 18), f"{f.wake[i] * 1000:.0f} mN")
        if "Radio" in flags:
            line(p, [0, -2, 1.3], col if f.links[i] else (255, 66, 38))
        if "Flow" in flags:
            for u, v in f.track[i].tracks[::3]:
                a = p + R @ [(120 - u[1]) * 0.002, (160 - u[0]) * 0.002, 0]
                line(a, a + R @ [(u[1] - v[1]) * 0.003, (u[0] - v[0]) * 0.003, 0], CYAN)
    if "Separation" not in flags and "Warning" not in flags:
        return img
    d, i, j = min(
        (np.linalg.norm(f.pos[i] - f.pos[j]), i, j) for i in range(5) for j in range(i)
    )
    if "Separation" in flags or ("Warning" in flags and d < 0.4):
        c = (255, 99, 71) if d < 0.4 else WHITE
        line(f.pos[i], f.pos[j], c, 2)
        label(
            img,
            (img.shape[1] // 2 - 105, len(img) - 15),
            f"{i + 1} / {j + 1}    {d * 100:.1f} cm",
            c,
        )
    return img


class Render:
    def __init__(self, model, c, assets=None):
        self.c = c
        self.assets = model if assets is None else assets
        self.bind_pose(model)
        self.width = {"Fast": 640, "Balanced": 960, "Fine": 1280}[c["quality"]]
        self.renderer = self.camera(self.width * 9 // 16, self.width)
        self.options = mj.MjvOption()
        self.options.geomgroup[3] = 1
        self.mat = "Original"
        self.light_background = False
        self.go2_rgb = None
        self.rgb_sample = self.scan_sample = None
        self.loaded = self.preview = None
        self.video = None
        self.cam = mj.MjvCamera()
        self.cam.lookat[:] = [0, 0, 0.23]
        self.cam.distance = 5.4
        self.cam.azimuth = 122
        self.cam.elevation = -39
        self.apartment_view = "Solid walls"
        self.shell = {}
        if c.get("room") == "Furnished apartment":
            for i in range(model.ngeom):
                name = model.geom(i).name
                kind = name.rsplit("_", 1)[-1]
                if name.startswith("room_") and kind in ("Wall", "Ceiling", "Light"):
                    self.shell[i] = kind
        self.ready = [deque(maxlen=80) for _ in range(5)]
        self.prev = [None] * 5
        self.front = [None] * 5
        self.last = np.full(5, -9.0)

    def camera(self, height, width):
        # Upload the original lit texture, even if this camera is first opened
        # after a break. All fracture models keep the same mesh/material IDs.
        renderer = mj.Renderer(self.assets, height, width)
        if self.model is not self.assets:
            renderer._model = self.model
        return renderer

    def bind_pose(self, model):
        self.model = model
        self.data = mj.MjData(model)
        self.guards = [
            model.geom(f"visual_guard{i + 1}_{j}").id
            for i in range(5)
            for j in range(4)
        ]
        self.attached = (model.geom_bodyid[self.guards] <= 5).reshape(5,4)
        self.blades = Blades(model)

    def rebind(self, model):
        """Same asset set, new joint and geom indices. Called with workers idle."""
        old = self.blades
        self.bind_pose(model)
        self.blades.angle[:] = old.angle
        self.blades.last = old.last
        self.loaded = self.preview = self.rgb_sample = self.scan_sample = None
        self.mat = None
        # Renderer.update_scene reads this reference. Reuse the existing GL
        # contexts, display lists and textures across topology-only changes.
        for renderer in (self.renderer, self.video, self.go2_rgb):
            if renderer is not None:
                renderer._model = model

    def close(self):
        for renderer in (self.go2_rgb, self.video, self.renderer):
            if renderer is not None:
                # Workers release the context before shutdown. Free the GL
                # resources in their own context, even after a view switch.
                context = getattr(renderer, "_gl_context", None)
                if context is not None:
                    context.make_current()
                renderer.close()

    def load(self, f):
        # Lab snapshots are detached and immutable. The same object remains
        # current while paused and when rendering faster than the engine.
        if f is self.loaded:
            return
        self.loaded = f
        self.preview = self.rgb_sample = self.scan_sample = None
        if f.mat != self.mat:
            self.mat = f.mat
            self.model.geom("pad_surface").matid[0] = self.model.material(f.mat).id
        d = self.data
        d.qpos[:] = f.q
        d.time = f.t
        d.ctrl[:] = f.ctrl
        # The observer needs world transforms, lights and cameras only.
        # Never run the contact solver a second time on a detached pose.
        mj.mj_fwdKinematics(self.model, d)
        self.blades.update(d)
        if f.guard.any():
            inward = np.array(
                [[-x, -y, 0] for x, y in ((-1, -1), (-1, 1), (1, -1), (1, 1))]
            )
            d.geom_xpos[self.guards] += (
                0.006
                * (f.guard * self.attached)[:, :, None]
                * np.einsum("ijk,lk->ilj", d.xmat[1:6].reshape(5, 3, 3), inward)
            ).reshape(20, 3)

    def lighten(self, scene, camera):
        # Only modify the detached observer scene. The sensor renderer,
        # physical model, texture data and simulated lights remain untouched.
        # The ground plane is separate from the opaque mat and its print.
        for geom in scene.geoms[: scene.ngeom]:
            if geom.type == mj.mjtGeom.mjGEOM_PLANE:
                geom.rgba[:3] = [0.67, 0.69, 0.71]
                geom.emission = 0.43
                break
        if scene.ngeom < scene.maxgeom:
            # A camera-facing backdrop fills the otherwise black horizon.
            depth = self.model.stat.extent * self.model.vis.map.zfar * 0.8
            right = np.cross(camera.forward, camera.up)
            axes = np.column_stack((right, camera.up, -camera.forward))
            backdrop = scene.geoms[scene.ngeom]
            mj.mjv_initGeom(
                backdrop,
                mj.mjtGeom.mjGEOM_BOX,
                np.array([depth * 4, depth * 4, 0.01]),
                camera.pos + depth * camera.forward,
                axes.ravel(),
                np.array([0.48, 0.49, 0.50, 1], np.float32),
            )
            backdrop.emission = 1
            scene.ngeom += 1

    def view_key(self, flags, index):
        camera = self.cam
        return (
            tuple(camera.lookat),
            camera.distance,
            camera.azimuth,
            camera.elevation,
            camera.type,
            camera.orthographic,
            self.apartment_view,
            self.light_background,
            frozenset(flags),
            index,
        )

    def preview_frame(self, f, history, flags, index):
        key = self.view_key(flags, index)
        if self.preview is None or self.preview[0] != key:
            img, project = self.view(f)
            overlay(img, f, project, history, flags, index)
            img.flags.writeable = False
            self.preview = key, img, project
        return self.preview[1:]

    def view(self, f):
        project = self.prepare_view()
        return self.renderer.render(), project

    def prepare_view(self):
        self.options.geomgroup[5] = int(
            self.cam.distance < 2.5 or self.c["quality"] == "Fine"
        )
        r = self.renderer
        r.update_scene(self.data, self.cam, scene_option=self.options)
        r.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = self.c["quality"] == "Fine"
        # Cut away the shell only in the observer scene. Optical sensors
        # still see opaque partitions and LiDAR always hits the solid walls.
        alpha = APARTMENT_VIEWS[self.apartment_view]
        if self.shell and alpha:
            for geom in r.scene.geoms[:r.scene.ngeom]:
                kind = self.shell.get(geom.objid)
                if kind in alpha and geom.objtype == mj.mjtObj.mjOBJ_GEOM:
                    geom.rgba[3] = alpha[kind]
                    geom.transparent = 1
        camera = mj.mjv_averageCamera(*r.scene.camera)
        if self.light_background:
            self.lighten(r.scene, camera)
        right = np.cross(camera.forward, camera.up)

        def project(p):
            v = p - camera.pos
            depth = v @ camera.forward
            if depth <= 0.001:
                return None
            k = (
                r.height
                * camera.frustum_near
                / ((camera.frustum_top - camera.frustum_bottom) * depth)
            )
            return (
                int(np.clip(r.width / 2 + k * (v @ right), -5000, 5000)),
                int(np.clip(r.height / 2 - k * (v @ camera.up), -5000, 5000)),
            )

        def batch(points):
            v = points - camera.pos
            depth = v @ camera.forward
            valid = depth > 0.001
            k = (
                r.height
                * camera.frustum_near
                / (
                    (camera.frustum_top - camera.frustum_bottom)
                    * np.where(valid, depth, 1)
                )
            )
            uv = np.stack(
                (r.width / 2 + k * (v @ right), r.height / 2 - k * (v @ camera.up)),
                axis=-1,
            )
            return np.clip(uv, -5000, 5000).astype(np.int32), valid

        project.batch = batch
        return project

    def feed(self, f, i, engine):
        c = self.c
        if f.t - self.last[i] + 0.0001 >= 1 / c["video_fps"]:
            self.last[i] = f.t
            if self.video is None:
                self.video = self.camera(
                    c["video_width"] * 9 // 16, c["video_width"]
                )
            self.options.geomgroup[5] = 1
            self.video.update_scene(
                self.data, f"front{i + 1}", scene_option=self.options
            )
            raw = self.video.render()
            prev = self.prev[i]
            self.prev[i] = raw
            mixed = raw if prev is None else cv.addWeighted(raw, 0.83, prev, 0.17, 0)
            ok, encoded = cv.imencode(
                ".jpg", mixed, [cv.IMWRITE_JPEG_QUALITY, c["video_quality"]]
            )
            if ok and f.links[i]:
                engine.post("video", len(encoded))
                self.ready[i].append(
                    (
                        f.t
                        + c["video_ms"] * 0.001
                        + len(encoded) * 8e-6 / c["bandwidth"],
                        encoded,
                    )
                )
        while self.ready[i] and self.ready[i][0][0] <= f.t:
            self.front[i] = cv.imdecode(self.ready[i].popleft()[1], cv.IMREAD_COLOR)
        return self.front[i]


def detect(rgb):
    # Color-blob demonstration, not a trained object detector.
    hsv = cv.cvtColor(rgb, cv.COLOR_RGB2HSV)
    mask = cv.inRange(hsv, (0, 155, 120), (179, 255, 255))
    out = rgb.copy()
    for obj in cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]:
        if cv.contourArea(obj) > 14:
            cv.rectangle(out, cv.boundingRect(obj), CYAN, 1)
    return out
