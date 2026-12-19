"""JSON configuration shared by the lab and unattended experiments. SI units."""

import json, math
from pathlib import Path
from tello_paths import RUNS
import numpy as np

ROOMS = {
    "Laboratory": [7, 7, 3.4],
    "Furnished apartment": [14, 10, 2.8],
    "Classroom": [8, 9, 3.4],
    "Gymnasium": [24, 16, 8],
    "Office": [6, 7, 3],
    "Warehouse": [14, 12, 7],
    "Low light": [6, 6, 3],
    "Motion capture": [8, 8, 4],
    "Custom": [7, 7, 3],
}
OBJECTS = {
    "Wall": [2, 0.1, 2],
    "Table": [1.2, 0.7, 0.76],
    "Chair": [0.42, 0.45, 0.46],
    "Sofa": [2, .85, .42],
    "Bed": [1.6, 2.1, .48],
    "Cabinet": [1.4, .46, 1.45],
    "Window": [0.06, 1.5, 1.2],
    "Light": [0.5, 0.3, 0.04],
    "Obstacle": [0.5, 0.5, 1],
    "Mat": [3, 3, 0.002],
    "Fan": [0.15, 0.4, 0.4],
    "Platform": [0.75, 0.75, 0.2],
}


# Disjoint floor rectangles, west/south/east/north in metres. Shared edges
# are open unless a partition is explicitly placed across them.
APARTMENT = [
    [-2.35, -4.2, 2.35, 3.0],   # living room
    [-1.65, -5, 1.3, -4.2],     # projecting seating bay
    [-1.15, 3, 2.35, 5],        # kitchen
    [-6.25, .25, -2.35, 2.15],  # west hall
    [-7, -4.2, -3.55, .25],     # bedroom
    [-6.25, 2.15, -3.65, 4.7],  # bath
    [2.35, .4, 6.15, 2.6],      # east gallery
    [3.4, 2.6, 7, 4.95],        # dining room
    [3.8, -3.35, 6.95, .4],     # study
]


def exterior(rectangles):
    """Cancel shared edges, including partial overlaps at hall junctions."""
    for axis in (0, 1):
        cuts = {}
        for rect in rectangles:
            for at in (rect[axis], rect[axis+2]):
                ends = cuts.setdefault(at, set())
                ends.symmetric_difference_update((rect[1-axis], rect[3-axis]))
        for at, ends in cuts.items():
            edges = sorted(ends)
            for lo, hi in zip(edges[::2], edges[1::2]):
                yield axis, at, lo, hi


def apartment():
    """Private rooms open onto halls on either side of the living room."""
    items = []

    def put(kind, x, y, z=0, size=None):
        items.append(dict(kind=kind, x=x, y=y, z=z, size=list(size or OBJECTS[kind])))

    def doorway(axis, at, low, high, center, width):
        start, end = center-width/2, center+width/2
        for a,b,z in ((low,start,0), (start,end,2.15), (end,high,0)):
            pos = [at, (a+b)/2]
            size = [.12, b-a]
            if axis == 1:
                pos.reverse()
                size.reverse()
            put("Wall", *pos, z, (*size, 2.8-z))

    doorway(0, -2.35, .25, 2.15, 1.23, 1.55)
    doorway(0, 2.35, .4, 2.6, 1.48, 1.8)
    doorway(1, .25, -6.25, -3.55, -4.7, 1.38)
    doorway(1, 2.15, -6.25, -3.65, -5.2, 1.32)
    doorway(1, .4, 3.8, 6.15, 5.2, 1.48)
    doorway(1, 2.6, 3.4, 6.15, 4.49, 1.65)
    doorway(1, 3, -1.15, 2.35, .27, 2.16)

    # Leave the mat, hallway turns and door approaches clear.
    put("Sofa", -.18, -4.42, size=(2.64,.91,.46))
    put("Table", -.3, -3.06, size=(1.37,.64,.39))
    put("Chair", 1.62, -3.54)
    put("Cabinet", 1.86, -1.95, size=(.72,.48,1.46))
    put("Cabinet", .63, 4.6, size=(3.24,.64,.89))
    put("Cabinet", 1.91, 3.73, size=(.72,.9,2.06))
    put("Bed", -5.76, -2.93)
    put("Table", -4.57, -3.65, size=(.52,.56,.5))
    put("Cabinet", -6.55, -.73, size=(.61,1.54,1.85))
    put("Cabinet", -4.02, -2.1, size=(.64,1.85,2.15))
    put("Cabinet", -4.76, 4.29, size=(1.9,.64,.86))
    put("Platform", -4.14, 2.96, size=(.76,1.18,.48))
    put("Window", -4.56, 2.92, .48, (.045,1.26,1.49))
    put("Table", 5.7, -2.8, size=(2.08,.87,.76))
    put("Chair", 5.56, -1.95)
    put("Cabinet", 4.23, -1.89, size=(.6,1.95,1.89))
    put("Cabinet", 6.5, -.78, size=(.66,1.7,1.61))
    put("Table", 6.15, 3.83, size=(1.14,1.45,.77))
    for y in (3.4,4.21):
        put("Chair", 5.23, y)
    for x,y in ((-5.1,-1.5),(.1,-.5),(5.1,1.5)):
        put("Light", x, y, 2.7, (.85,.4,.055))
    for x,y in ((-6.92,-2.62),(-6.17,3.52),(6.92,3.82),(6.87,-2.37),(-2.27,-2.43)):
        put("Window", x, y, .85, (.035,1.4,1.5))
    put("Window", -.18, -4.92, .95, (2.35,.035,1.36))
    return items


def room(name):
    if name == "Furnished apartment":
        return dict(room=name, dimensions=ROOMS[name].copy(), objects=apartment(),
                    footprint=[rect.copy() for rect in APARTMENT])

    objects = []
    kinds = {
        "Classroom": ["Table", "Chair"],
        "Office": ["Table", "Window"],
        "Warehouse": ["Obstacle", "Obstacle"],
        "Motion capture": ["Light"],
        "Gymnasium": ["Platform"],
    }
    for j, kind in enumerate(kinds.get(name, [])):
        for sign in [-1, 1]:
            objects.append(
                dict(
                    kind=kind,
                    x=2.25 * sign,
                    y=-1.2 + 2 * j,
                    z=2.6 if kind == "Light" else 1 if kind == "Window" else 0,
                    size=OBJECTS[kind],
                )
            )
    return dict(room=name, dimensions=ROOMS[name].copy(), objects=objects, footprint=[])


def defaults(colors):
    out = dict(
        **room("Laboratory"),
        airflow="indoor",
        ambient=22.0,
        drag=1.0,
        wake=1.0,
        surface=1.0,
        wear=1.0,
        motor_lag=1.0,
        bounce=0.6,
        reflectivity=0.85,
        sunlight=0.05,
        noise=1.0,
        dirt=0.0,
        drop=0.003,
        delay_ms=20,
        rolling_ms=8,
        bandwidth=18.0,
        buffer=16,
        video_fps=8,
        video_width=320,
        video_quality=65,
        video_ms=110,
        physics_hz=500,
        render_fps=45,
        controller_gain=1.0,
        deadzone=0.12,
        quality="Balanced",
        floor="Slate",
        snap=0.05,
        profile="Realistic",
        overhead=90,
        window=75,
        network="normal",
        camera_fps=10,
        watchdog=10.0,
        record_video=False,
        skin=True,
        hardware={},
    )
    for name in colors:
        health, eff, bias, q, kp, kv = {
            "RED": (0.98, 0.99, 0.001, 1, 1.34, 3.68),
            "GREEN": (0.87, 0.96, 0.003, 0.94, 1.27, 3.34),
            "YELLOW": (0.93, 0.98, 0.001, 0.9, 1.31, 3.51),
            "BLUE": (0.82, 0.94, 0.005, 0.94, 1.18, 3.59),
            "BLACK": (0.95, 0.97, 0.003, 1, 1.23, 3.45),
        }[name.split("-")[0]]
        out["hardware"][name] = dict(
            health=health,
            efficiency=eff,
            position_gain=kp,
            velocity_gain=kv,
            bias=bias,
            quality=q,
            age_cycles=0,
            mass_g=87.0,
            model="EDU",
            trim_x_mm=0.0,
            trim_y_mm=0.0,
            mount_deg=0.1,
            focal_scale=1.0,
            paint=name.split("-")[0],
            yaw_left=47.0,
            yaw_right=60.0,
            response_ms=12.0,
        )
    return out


def load(path, colors):
    data = defaults(colors)
    if path:
        patch = json.loads(Path(path).read_text())
        for k, v in patch.pop("hardware", {}).items():
            if k in data["hardware"]:
                data["hardware"][k].update(v)
        data.update(patch)
    validate(data)
    return data


def validate(c):
    if c.get("go2") not in (None,"Stand","Forward","Reverse","Turn left","Turn right"):
        raise ValueError("Unknown Go2 gait")
    def check(v, a, b):
        if not math.isfinite(float(v)) or not a <= v <= b:
            raise ValueError(f"{v} must be in [{a}, {b}]")

    for name, minv, maxv in [
        ("ambient", -10, 50),
        ("watchdog", 1, 120),
        ("bandwidth", 0.1, 1000),
        ("buffer", 1, 500),
        ("delay_ms", 0, 500),
        ("rolling_ms", 0, 50),
        ("motor_lag", 0.2, 5),
        ("camera_fps", 5, 30),
        ("render_fps", 1, 120),
        ("video_fps", 1, 60),
        ("video_quality", 1, 100),
        ("video_ms", 0, 2000),
        ("controller_gain", 0.1, 3),
        ("deadzone", 0, 0.95),
        ("snap", 0, 0.5),
        ("overhead", 0, 150),
        ("window", 0, 150),
    ]:
        check(c[name], minv, maxv)
    for key in ("dirt", "drop", "reflectivity", "sunlight", "bounce"):
        check(c[key], 0, 1)
    for key in ("drag", "wake", "surface", "noise", "wear"):
        check(c[key], 0, 5)
    if (
        c["airflow"] not in ("indoor", "fan", "draft", "window", "ac")
        or c["network"] not in ("normal", "busy", "clean")
        or c["quality"] not in ("Fast", "Balanced", "Fine")
    ):
        raise ValueError("Unsupported Lab preset")
    if c["physics_hz"] not in (200, 300, 400, 500, 600, 800, 1000) or c[
        "video_width"
    ] not in (320, 640, 960, 1280):
        raise ValueError("Unsupported physics or video rate")
    for h in c["hardware"].values():
        for key in ("efficiency", "health", "quality", "focal_scale"):
            check(h[key], 0.4, 1.3)
        check(h["position_gain"], 0.5, 2.5)
        check(h["velocity_gain"], 1, 6)
        check(h["mass_g"], 60, 140)
        for key in ("trim_x_mm", "trim_y_mm", "mount_deg"):
            check(h[key], -5, 5)
        for key in ("yaw_left", "yaw_right"):
            check(h[key], 1, 360)
        check(h["age_cycles"], 0, 5000)
        check(h["response_ms"], 0, 5000)
        check(h["bias"], 0, 0.1)
    w, d, h = c["dimensions"]
    check(w, 3.2, 100)
    check(d, 3.2, 100)
    check(h, 1.5, 20)
    rects = c.get("footprint", [])
    for i, (x0,y0,x1,y1) in enumerate(rects):
        check(x0, -w/2, w/2)
        check(x1, x0+.01, w/2)
        check(y0, -d/2, d/2)
        check(y1, y0+.01, d/2)
        for a,b,u,v in rects[:i]:
            if max(x0,a) < min(x1,u) and max(y0,b) < min(y1,v):
                raise ValueError("Overlapping floor sections")
    for o in c["objects"]:
        if o["kind"] not in OBJECTS or len(o["size"]) != 3:
            raise ValueError("Invalid object")
        for k in "xyz":
            check(o[k], -100, 100)
        for v in o["size"]:
            check(v, 0.001, 100)


def save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(path)


CONFIG = RUNS / "lab.json"


def obstacles(c):
    w, d, h = c["dimensions"]
    result = []

    def add(kind, pos, size):
        result.append((kind, np.array(pos, float), np.array(size, float) / 2))

    rects = c.get("footprint") or [[-w/2,-d/2,w/2,d/2]]
    for axis, at, lo, hi in exterior(rects):
        pos, size = [at,(lo+hi)/2], [.06, hi-lo]
        if axis:
            pos.reverse()
            size.reverse()
        add("Wall", [*pos,h/2], [*size,h])
    for a,b,u,v in rects:
        add("Ceiling", [(a+u)/2,(b+v)/2,h], [u-a,v-b,.05])
    for o in c["objects"]:
        x, y, z = (o[k] for k in "xyz")
        a, b, t = o["size"]
        k = o["kind"]
        if k == "Sofa":
            add("Cushion", [x, y - .42*b, z + .88*t], [a, .16*b, 1.76*t])
            for sign in (-1, 1):
                add("Cushion", [x + sign*.46*a, y + .08*b, z + .72*t],
                    [.08*a, .84*b, 1.44*t])
            a, b, y = .84*a, .84*b, y + .08*b
        elif k == "Bed":
            add("Duvet", [x, y + .12*b, z + 1.08*t], [a, .76*b, .16*t])
            for sign in (-1, 1):
                add("Pillow", [x + sign*.23*a, y - .36*b, z + 1.09*t],
                    [.40*a, .17*b, .18*t])
        elif k == "Cabinet":
            for sign in (-1, 1):
                front = -1 if y > 0 else 1
                add("Door", [x + sign*.25*a, y + front*.52*b, z + .52*t],
                    [.48*a, .04*b, .93*t])
                add("Handle", [x + sign*.06*a, y + front*.56*b, z + .60*t],
                    [.024, .04*b, .16*t])
        if k in ("Table", "Chair"):
            for i in [-1, 1]:
                for j in [-1, 1]:
                    add(
                        "Leg",
                        [x + i * a * 0.42, y + j * b * 0.42, z + t / 2],
                        [0.04, 0.04, t],
                    )
            if k == "Chair":
                add(k, [x, y + b / 2, z + t + 0.2], [a, 0.03, 0.4])
            z += t - 0.05
            t = 0.05
        add(k, [x, y, z + t / 2], [a, b, t])
    return result


def geometry(c):
    if not c:
        return ""

    def vec(p):
        return " ".join(str(float(x)) for x in p)

    parts = []
    for j, (k, p, s) in enumerate(obstacles(c)):
        if k == "Light":
            parts.append(
                f'<light pos="{vec(p - [0, 0, 0.05])}" dir="0 0 -1" diffuse=".4 .4 .35" castshadow="false"/>'
            )
        material = (
            'material="Original"'
            if k == "Mat"
            else 'rgba="'
            + {
                "Light": "1 1 .8 1",
                "Sofa": ".23 .46 .45 1",
                "Cushion": ".16 .33 .34 1",
                "Bed": ".43 .31 .22 1",
                "Pillow": ".9 .87 .79 1",
                "Duvet": ".42 .55 .68 1",
                "Cabinet": ".38 .26 .18 1",
                "Door": ".68 .52 .35 1",
                "Handle": ".2 .21 .22 1",
                "Window": ".4 .8 .96 .4",
                "Wall": ".76 .73 .69 1" if c.get("room") == "Furnished apartment" else ".3 .39 .49 .22",
                "Ceiling": ".84 .84 .82 1" if c.get("room") == "Furnished apartment" else ".3 .4 .5 .06",
                "Fan": ".16 .24 .3 1",
                "Platform": ".28 .55 .6 1",
            }.get(k, ".56 .42 .28 1")
            + '"'
        )
        parts.append(
            f'<geom name="room_{j}_{k}" type="box" pos="{vec(p)}" size="{vec(s)}" {material}/>'
        )
    return "".join(parts)


def guards(index, rotor, x, y):
    angle = math.atan2(y, x)
    pts = [
        (x + 0.0425 * math.cos(angle + q), y + 0.0425 * math.sin(angle + q), 0.016)
        for q in np.linspace(-1.085, 1.085, 6)
    ]
    return "".join(
        f'<geom name="rail{index}_{rotor}_{k}" type="capsule" size=".0014" fromto="{" ".join(map(str, a + b))}" rgba="0 0 0 0" solref=".012 .45"/>'
        for k, (a, b) in enumerate(zip(pts, pts[1:]))
    )


def floor(c):
    if not c or c["floor"] == "Slate":
        return "", 'rgba=".07 .10 .14 1"'
    wood = c["floor"] == "Wood"
    rgb1, rgb2, repeat = (
        (".32 .19 .12", ".36 .23 .15", "1 10")
        if wood
        else (".17 .2 .25", ".26 .29 .32", "1 1")
    )
    return (
        f'<texture name="tiles" type="2d" builtin="checker" width="256" height="256" rgb1="{rgb1}" rgb2="{rgb2}"/><material name="tiles" texture="tiles" texuniform="true" texrepeat="{repeat}"/>',
        'material="tiles"',
    )
