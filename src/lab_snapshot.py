"""Portable flight-state snapshots, including pending radio and camera work."""

import json, base64, math
from collections import deque
from pathlib import Path
import numpy as np
import mujoco as mj
from tello_link import Request
from lab_config import save


def groups(s):
    # mj_step leaves the last force/kinematics sample at the start of the step.
    # Preserve that exact sample for the next IMU and range measurement.
    if s.dog:
        yield "go2", s.dog, ["mode", "drive", "started", "request", "attitude", "imu_tick", "acc_lp"]
        yield "go2_sensors", s.data, ["sensordata"]
    yield (
        "derived",
        s.data,
        "qacc xmat xpos geom_xpos geom_xmat cam_xpos cam_xmat".split(),
    )
    yield (
        "sim",
        s,
        (
            "ticks fractional_ticks tumble_time stick_xy stick_limit stick_until external_control mat pad_enabled pad_since mapped target speed flying yaw_goal power phase limit cycle_length entry_rounds rounds commanded closest fall_until waiting_since leader single single_index central count landing fix_time notice"
        ).split(),
    )
    for name, obj, omit in [
        ("air", s.air, {"rng", "pressure_rng"}),
        ("filter", s.hw.filters, {"air"}),
        (
            "hardware",
            s.hw,
            {
                "s",
                "c",
                "h",
                "rng",
                "vision_rng",
                "wake_rng",
                "filters",
                "world",
                "grid",
                "surfaces",
                "ms",
                "pool",
                "jobs",
            },
        ),
        ("damage", s.damage, {"rotor", "hubs", "rails", "members", "relevant", "structural", "always", "pyramidal"}),
        ("radio", s.radio, {"transport"}),
        ("network", s.net, {"sim", "rng", "lab"}),
        (
            "camera",
            s.camera,
            {"rng", "room", "options", "maps", "lit", "K", "to_plane"},
        ),
    ]:
        yield name, obj, sorted(set(vars(obj)) - omit)
    for i, tr in enumerate(s.trackers):
        yield f"tracker{i}", tr, sorted(set(vars(tr)) - {"ref", "inv"})


def rngs(s):
    return (
        s.rng,
        s.hw.rng,
        s.sensor_rng,
        s.net.rng,
        s.air.pressure_rng,
        s.hw.vision_rng,
        s.hw.wake_rng,
    )


def encode(v):
    if isinstance(v, np.ndarray):
        return ["array", v.dtype.str, v.shape, base64.b64encode(v.tobytes()).decode()]
    if isinstance(v, np.generic):
        return encode(v.item())
    if isinstance(v, Request):
        return ["request", encode(vars(v))]
    if isinstance(v, dict):
        return ["dict", [[encode(k), encode(x)] for k, x in v.items()]]
    if isinstance(v, (list, tuple, set, deque)):
        return [type(v).__name__, [encode(x) for x in v], getattr(v, "maxlen", None)]
    if isinstance(v, float) and not math.isfinite(v):
        return ["float", str(v)]
    return v


def decode(v, requests):
    if not isinstance(v, list):
        return v
    kind = v[0]
    if kind == "array":
        dt = np.dtype(v[1])
        if dt.kind not in "fiub":
            raise ValueError("Unsupported snapshot type")
        return np.frombuffer(base64.b64decode(v[3]), dt).reshape(v[2]).copy()
    if kind == "float":
        return float(v[1])
    if kind == "dict":
        return {decode(k, requests): decode(x, requests) for k, x in v[1]}
    if kind == "request":
        data = decode(v[1], requests)
        return requests.setdefault(data["seq"], Request(**data))
    items = [decode(x, requests) for x in v[1]]
    if kind == "deque":
        return deque(items, maxlen=v[2])
    return {"set": set, "list": list, "tuple": tuple}[kind](items)


def save_state(s, path):
    spec = mj.mjtState.mjSTATE_INTEGRATION
    x = np.empty(mj.mj_stateSize(s.model, spec))
    mj.mj_getState(s.model, s.data, x, spec)
    rec = dict(
        version=2,
        fragments=list(s.fragments),
        fragment_frame="com",
        state=encode(x),
        profile=s.config,
        mode=s.position_mode,
        optics=s.optics,
        colors=s.colors,
    )
    for name, obj, keys in groups(s):
        rec[name] = {key: encode(getattr(obj, key)) for key in keys}
    rec["rng"] = [g.bit_generator.state for g in rngs(s)]
    save(path, rec)


def restore(s, path):
    r = json.loads(Path(path).read_text())
    if (
        r.get("version"),
        r.get("profile"),
        r.get("colors"),
        r.get("mode"),
        r.get("optics"),
    ) != (2, s.config, s.colors, s.position_mode, s.optics):
        raise ValueError(
            "Load the original profile, catalog and positioning mode first"
        )
    if tuple(r.get("fragments", ())) != s.fragments:
        from tello_fracture import rebuild
        rebuild(s, r.get("fragments", ()))
    requests = {}
    updates = []
    for name, obj, keys in groups(s):
        for key in keys:
            if (
                name == "sim"
                and key in ("pad_enabled", "pad_since")
                and key not in r[name]
            ):
                value = (
                    np.full(5, bool(r[name]["pad"]))
                    if key == "pad_enabled"
                    else np.zeros(5)
                )
            elif name == "sim" and key in ("stick_xy", "stick_limit", "stick_until", "tumble_time") and key not in r[name]:
                value = np.zeros_like(getattr(s, key))
            elif (name, key) == ("sim", "external_control") and key not in r[name]:
                value = False
            elif (name, key) == ("sim", "fractional_ticks") and key not in r[name]:
                value = 0.0
            elif (name, key) == ("air", "current") and key not in r[name]:
                value = np.zeros(5)
            elif (name, key) == ("damage", "settled") and key not in r[name]:
                value = np.zeros(5)
            elif (name, key) == ("damage", "contacts_now") and key not in r[name]:
                value = set()
            elif name == "go2" and key in ("attitude", "imu_tick", "acc_lp") and key not in r[name]:
                continue
            elif name=="go2" and key in ("started","request") and key not in r[name]:
                value = 0 if key=="started" else np.zeros(3)
            elif key not in r[name]:
                raise ValueError(f"Snapshot missing {name}.{key}")
            else:
                value = decode(r[name][key], requests)
            if name=="go2" and key=="drive" and value.shape==(2,):
                value = np.append(value,0.)
            old = getattr(obj, key)
            if (
                isinstance(old, np.ndarray)
                and name not in ("camera",)
                and not name.startswith("tracker")
                and old.shape != value.shape
            ):
                raise ValueError("Snapshot size mismatch")
            updates.append((obj, key, value))
    spec = mj.mjtState.mjSTATE_INTEGRATION
    x = decode(r["state"], requests)
    if x.shape != (mj.mj_stateSize(s.model, spec),) or not np.isfinite(x).all():
        raise ValueError("Invalid state vector")
    if s.dog:
        s.dog.external = None
    for obj, key, value in updates:
        if obj is not s.data:
            setattr(obj, key, value)
    for g, v in zip(rngs(s), r["rng"]):
        g.bit_generator.state = v
    s.sdk_replies = []
    s.hw.jobs = [None] * 5
    mj.mj_setState(s.model, s.data, x, spec)
    if s.fragments and "fragment_frame" not in r:
        from tello_fracture import migrate
        migrate(s.model, s.fragments, s.data.qpos, s.data.qvel)
        # The cached acceleration and body origins use the previous frame.
        s.data.qacc_warmstart[-6*len(s.fragments):] = 0
        mj.mj_forward(s.model, s.data)
        return
    mj.mj_forward(s.model, s.data)
    for obj, key, value in updates:
        if obj is s.data:
            getattr(obj, key)[:] = value
    mj.mj_setState(s.model, s.data, x, spec)
