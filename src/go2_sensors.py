"""Go2 head sensors in the detached render scene. Distances in metres."""

from functools import lru_cache

import cv2
import numpy as np
import mujoco as mj


@lru_cache(maxsize=4)
def _scan_pattern(count):
    k = np.arange(count)
    h = (k + 0.5) / count * 1.10452846 - 0.10452846
    return k * 2.39996323, h, np.sqrt(1 - h * h)


def scan(model, data, count=6400, limit=30.0):
    # Fibonacci disk sampling around a forward/downward inclined scan axis.
    # Elevation measured from the instrument equator, -6 to +90 degrees.
    body = data.body("base_link")
    R = body.xmat.reshape(3, 3)
    p = body.xpos + R @ [0.323, 0, -0.085]
    phase, h, r = _scan_pattern(count)
    a = phase + data.time * 3.1
    x, y = np.cos(a) * r, np.sin(a) * r
    rays = np.stack([(h + x) * 0.70710678, y, (x - h) * 0.70710678], axis=1)
    geom = np.empty(count, np.int32)
    dist = np.empty(count)
    mj.mj_multiRay(
        model,
        data,
        p,
        (rays @ R.T).ravel(),
        np.array([1, 1, 0, 1, 1, 1], np.uint8),
        True,
        body.id,
        geom,
        dist,
        None,
        count,
        limit,
    )
    valid = (dist >= 0.05) & (dist <= limit)
    rng = np.random.default_rng(round(data.time * 1e6))
    measured = dist[valid] + rng.normal(0, 0.01, valid.sum())
    return (rays[valid] * measured[:, None]).astype("<f4")


def plan(points, span, width=560, height=420):
    width, height = max(90, width), max(60, height)
    cx, cy = width // 2, height // 2
    out = np.full((height, width, 3), (13, 22, 30), np.uint8)
    scale = 0.48 * min(width, height) / span
    for radius in range(1, span + 1):
        cv2.circle(out, (cx, cy), round(radius * scale), (52, 65, 74), 1)
    u, v = np.rint([cx - points[:, 1] * scale, cy - points[:, 0] * scale]).astype(int)
    ok = (u > 0) & (u < width - 1) & (v > 0) & (v < height - 1)
    if ok.any():
        # Height encoding with a visible floor in the dark sensor pane.
        colors = cv2.applyColorMap(
            np.clip((points[ok, 2] + 0.35) * 152 + 65, 52, 255).astype(np.uint8),
            cv2.COLORMAP_VIRIDIS,
        )
        for i, j in ((0, 0), (1, 0), (0, 1)):
            out[v[ok] + j, u[ok] + i] = colors[:, 0, ::-1]
    cv2.arrowedLine(
        out, (cx, cy + 4), (cx, cy - 10), (255, 255, 255), 1, tipLength=0.35
    )
    cv2.putText(
        out,
        "1 m rings",
        (8, height - 9),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (224, 230, 240),
        1,
        cv2.LINE_AA,
    )
    return out
