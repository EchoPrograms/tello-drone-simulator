"""Render only detached data. Diagnostic geometry is drawn after RGB capture."""

from collections import deque
import cv2 as cv
import numpy as np
import mujoco as mj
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


def overlay(img, f, project, history, flags, index):
    def line(a, b, c=WHITE, w=1):
        a, b = project(a), project(b)
        if a is not None and b is not None:
            cv.line(img, a, b, c, w, cv.LINE_AA)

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
            for a, b in zip(points, points[1:]):
                line(a, b, CYAN)
        for opt, key, ink in [
            ("Actual trail", "pos", col),
            ("Estimated trail", "est", CYAN),
            ("Command path", "target", WHITE),
        ]:
            if opt not in flags:
                continue
            prev = None
            for j, h in enumerate(history):
                point = (
                    project(getattr(h, key)[i]) if key == "pos" or h.mapped[i] else None
                )
                if prev and point:
                    if key == "target":
                        d = np.array(point) - prev
                        n = min(60, int(np.linalg.norm(d) / 6) + 1)
                        for l in range(0, n, 2):
                            cv.line(
                                img,
                                tuple(np.int32(prev + d * l / n)),
                                tuple(np.int32(prev + d * (l + 1) / n)),
                                ink,
                                1,
                                cv.LINE_AA,
                            )
                    else:
                        cv.line(img, prev, point, ink, 1, cv.LINE_AA)
                prev = point
            if key == "target" and prev:
                cv.drawMarker(img, prev, WHITE, cv.MARKER_TILTED_CROSS, 12, 1)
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
    def __init__(self, model, c):
        self.c = c
        self.model = model
        self.data = mj.MjData(model)
        self.guards = [
            model.geom(f"visual_guard{i + 1}_{j}").id
            for i in range(5)
            for j in range(4)
        ]
        self.blades = Blades(model)
        self.width = {"Fast": 640, "Balanced": 960, "Fine": 1280}[c["quality"]]
        self.renderer = mj.Renderer(model, self.width * 9 // 16, self.width)
        self.options = mj.MjvOption()
        self.options.geomgroup[3] = 1
        self.mat = "Original"
        self.light_background = False
        self.go2_rgb = None
        self.loaded = self.preview = None
        self.video = None
        self.cam = mj.MjvCamera()
        self.cam.lookat[:] = [0, 0, 0.23]
        self.cam.distance = 5.4
        self.cam.azimuth = 122
        self.cam.elevation = -39
        self.ready = [deque(maxlen=80) for _ in range(5)]
        self.prev = [None] * 5
        self.front = [None] * 5
        self.last = np.full(5, -9.0)

    def close(self):
        if self.go2_rgb:
            self.go2_rgb.close()
        if self.video:
            self.video.close()
        self.renderer.close()

    def load(self, f):
        # Lab snapshots are detached and immutable. The same object remains
        # current while paused and when rendering faster than the engine.
        if f is self.loaded:
            return
        self.loaded = f
        self.preview = None
        if f.mat != self.mat:
            self.mat = f.mat
            self.model.geom("pad_surface").matid[0] = self.model.material(f.mat).id
        d = self.data
        d.qpos[:] = f.q
        d.time = f.t
        d.ctrl[:] = f.ctrl
        mj.mj_forward(self.model, d)
        self.blades.update(d)
        if f.guard.any():
            inward = np.array(
                [[-x, -y, 0] for x, y in ((-1, -1), (-1, 1), (1, -1), (1, 1))]
            )
            d.geom_xpos[self.guards] += (
                0.006
                * f.guard[:, :, None]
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

    def preview_frame(self, f, history, flags, index):
        camera = self.cam
        key = (
            tuple(camera.lookat),
            camera.distance,
            camera.azimuth,
            camera.elevation,
            camera.type,
            camera.orthographic,
            self.light_background,
            frozenset(flags),
            index,
        )
        if self.preview is None or self.preview[0] != key:
            img, project = self.view(f)
            overlay(img, f, project, history, flags, index)
            self.preview = key, img, project
        return self.preview[1:]

    def view(self, f):
        self.options.geomgroup[5] = int(
            self.cam.distance < 2.5 or self.c["quality"] == "Fine"
        )
        r = self.renderer
        r.update_scene(self.data, self.cam, scene_option=self.options)
        r.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = self.c["quality"] == "Fine"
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

        return r.render(), project

    def feed(self, f, i, engine):
        c = self.c
        if f.t - self.last[i] + 0.0001 >= 1 / c["video_fps"]:
            self.last[i] = f.t
            if self.video is None:
                self.video = mj.Renderer(
                    self.model, c["video_width"] * 9 // 16, c["video_width"]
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
