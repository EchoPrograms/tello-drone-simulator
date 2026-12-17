"""Viewer overlays only. Ground truth diagnostics never feed the estimator."""

import cv2 as cv
import mujoco as mj
import numpy as np


def ghosts(scene, sim):
    cyan = np.array([0.08, 1.0, 0.96, 0.42], np.float32)
    for i, center in enumerate(sim.air.position):
        if not sim.mapped[i]:
            continue
        if scene.maxgeom - scene.ngeom < 10:
            break
        rot = sim.air.rotation[i]
        def add(kind, size, pos):
            geom = scene.geoms[scene.ngeom]
            mj.mjv_initGeom(geom, kind, np.array(size), pos, rot.ravel(), cyan)
            scene.ngeom += 1
            return geom

        add(mj.mjtGeom.mjGEOM_BOX, [0.036, 0.019, 0.018], center)
        for x, y in (
            (0.044, 0.041),
            (-0.044, 0.041),
            (0.044, -0.041),
            (-0.044, -0.041),
        ):
            motor = center + rot @ [x, y, 0.016]
            add(mj.mjtGeom.mjGEOM_CYLINDER, [0.038, 0.002, 0], motor)
            arm = add(mj.mjtGeom.mjGEOM_CAPSULE, [0.002, 0.02, 0], center)
            mj.mjv_connector(arm, mj.mjtGeom.mjGEOM_CAPSULE, 0.003, center, motor)
        if np.linalg.norm(center - sim.xyz[i]) > 0.005:
            line = add(mj.mjtGeom.mjGEOM_LINE, [0.001, 0.001, 0.001], center)
            mj.mjv_connector(line, mj.mjtGeom.mjGEOM_LINE, 2, sim.xyz[i], center)


VIEWS = ("Both", "Raw", "Processed", "Threshold", "Flow")


def render_frame(t, view):
    from tello_vision import threshold

    image = cv.cvtColor(
        threshold(t.frame) if view == "Threshold" else t.frame, cv.COLOR_GRAY2RGB
    )
    if view == "Processed":
        for j, (x, y) in enumerate(t.pixels):
            point = (round(x), round(y))
            if j in t.accepted:
                cv.drawMarker(image, point, (0, 255, 171), cv.MARKER_CROSS, 9, 2)
            else:
                cv.circle(image, point, 5, (255, 154, 35), 2)
    elif view == "Flow":
        for a, b in t.tracks:
            cv.arrowedLine(
                image,
                tuple(np.rint(a).astype(int)),
                tuple(np.rint(b).astype(int)),
                (0, 244, 255),
                1,
                cv.LINE_AA,
                tipLength=0.35,
            )
    return image


def camera(sim, i, width, height, context, view):
    t = sim.trackers[i]
    views = ("Raw", "Processed") if view == "Both" else (view,)
    panels = []
    for kind in views:
        panel = np.full((330, 320, 3), [13, 25, 38], np.uint8)

        def text(y, msg, color=(222, 238, 246)):
            cv.putText(
                panel, msg, (8, y), cv.FONT_HERSHEY_SIMPLEX, 0.44, color, 1, cv.LINE_AA
            )

        text(
            19,
            f"{kind.upper()}    /    {i + 1} {sim.colors[i]}    [C] Drone   [X] View",
        )
        if t.frame is not None and sim.flying[i]:
            panel[26:266] = render_frame(t, kind)
            text(
                285,
                f"{t.state}   {t.matches}/{len(t.pixels)} dots   ToF {sim.air.range_cm[i]:.0f} cm",
                (117, 247, 222),
            )
            err = 100 * np.linalg.norm(sim.air.position[i] - sim.xyz[i])
            pos = sim.air.position[i] * 100
            text(
                304,
                f"Est {pos[0]:.0f} {pos[1]:.0f} {pos[2]:.0f} cm   /   error {err:.1f} cm" if sim.mapped[i] else "Map position and yaw unknown",
            )
            text(
                322,
                {
                    "Raw": f"320 x 240    {sim.optics['camera_fps']} FPS    {sim.camera.exposure[i]:.2f}x gain",
                    "Processed": "Green + matched    Orange o unused",
                    "Flow": "Tracked pixel motion per frame",
                    "Threshold": "Binary mask before contour filtering",
                }[kind],
            )
        else:
            text(140, "Waiting for flight")
        panels.append(panel)
    out = np.hstack(panels)
    if out.shape[1] > width - 312:
        out = cv.resize(
            out,
            (width - 312, round(330 * (width - 312) / out.shape[1])),
            interpolation=cv.INTER_AREA,
        )
    h, w = out.shape[:2]
    mj.mjr_drawPixels(
        np.ascontiguousarray(out[::-1]).ravel(),
        None,
        mj.MjrRect(width - w - 12, height - h - 55, w, h),
        context,
    )
