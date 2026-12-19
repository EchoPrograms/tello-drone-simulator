"""Go2 head sensors in the detached render scene. Distances in metres."""

from functools import lru_cache

import cv2
import numpy as np
import mujoco as mj


# Unitree L2 PCL PointType. Inspect fields on input, never assume padding.
L2 = np.dtype(dict(names=["x","y","z","intensity","ring","time"],
                   formats=["<f4"]*4+["<u2","<f4"], offsets=[0,4,8,16,20,24], itemsize=32))
GROUPS = np.array([1, 1, 0, 1, 1, 1], np.uint8)
MOUNT = np.array([.323, 0., -.085])


@lru_cache(maxsize=4)
def _materials(model):
    reflect = np.clip(model.geom_rgba[:, :3].mean(axis=1).astype(float), .1, .9)
    glass = np.zeros(model.ngeom, bool)
    for i in range(model.ngeom):
        if model.geom(i).name.endswith("_Window"):
            reflect[i], glass[i] = .08, True
    return reflect, glass


def pose_at(data):
    base = data.body("base_link")
    return data.time, base.xpos.copy(), base.xmat.reshape(3, 3).copy()


def sweep(model, data, count=6400, limit=30., previous=None):
    """Generate an ordered rolling scan. Only sensor returns leave this module."""
    end, pos, R = pose_at(data)
    if previous is None or not .01 <= end-previous[0] <= .18:
        previous = end - .1, pos, R
    start, old_pos, old_R = previous
    duration = end-start
    # Effective 64k points/s from bursts at 128k samples/s. The two
    # opposing arcs and near-zenith skew follow the public L2 indoor bag.
    # Integrate only the active half of each mirror cycle. Clipping both
    # partial cycles prevents a late return from entering the next packet.
    def active(clock):
        cycle = clock * 216
        whole = np.floor(cycle)
        return whole + min(1., 2*(cycle-whole))

    phase = np.linspace(active(start), active(end), count, endpoint=False)
    line = np.floor(phase)
    frac = phase - line
    t = np.clip((line + .5*frac)/216-start, 0., duration)
    angle = np.radians(-6+192*frac)
    theta = 2*np.pi*5.55*(start+t)
    a = np.cos(angle)
    b = .026*np.sin(angle)
    x = a*np.cos(theta)-b*np.sin(theta)
    y = a*np.sin(theta)+b*np.cos(theta)
    z = np.sin(angle)*np.sqrt(1-.026**2)
    local = np.column_stack((x,y,z))
    rays = np.column_stack(((z+x)*.70710678, -y, (x-z)*.70710678))
    geom = np.empty(count, np.int32)
    dist = np.empty(count)
    rotation = cv2.Rodrigues(old_R.T @ R)[0]
    for j in range(8):
        frac = t[(2*j+1)*count//16]/duration
        basis = old_R @ cv2.Rodrigues(rotation*frac)[0]
        origin = old_pos + frac*(pos-old_pos) + basis @ MOUNT
        section = slice(count*j//8, count*(j+1)//8)
        dirs = rays[section] @ basis.T
        mj.mj_multiRay(model, data, origin, dirs.ravel(), GROUPS, True,
                       model.body("base_link").id, geom[section], dist[section],
                       None, len(dirs), limit)
    rng = np.random.default_rng(round(end * 1e6))
    reflect, glass = _materials(model)
    material = reflect[geom]
    window = glass[geom]
    reach = np.minimum(limit, 7.5+23.72*np.sqrt(material))
    signal = material/(1+.018*dist**2)
    # A missed glass ray is unknown space. Never invent a wall behind it.
    valid = ((dist >= .05) & (dist <= reach) &
             (rng.random(count) > .005 + .75*window + .06*(1-material)))
    sigma = .005 + .00045*dist[valid] + .005*(1-material[valid])
    measured = np.round((dist[valid]+rng.normal(size=len(sigma))*sigma)/.0045)*.0045
    pts = (rays[valid]*measured[:, None]).astype("<f4")
    packet = np.zeros(len(pts), dtype=L2)
    packet["x"],packet["y"],packet["z"] = (local[valid]*measured[:,None]).T
    packet["intensity"] = np.clip(signal[valid]*255+rng.normal(0, 2, len(pts)), 0, 255)
    packet["ring"] = 1
    packet["time"] = t[valid]
    return pts, packet, max(0.,start)


def scan(model, data, count=6400, limit=30.0):
    return sweep(model, data, count, limit)[0]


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
