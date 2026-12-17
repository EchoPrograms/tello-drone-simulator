"""Experiment manifests, plot samples, calibration and trial reports."""

import ast, hashlib, json, subprocess
from pathlib import Path
import numpy as np
from lab_config import save
from tello_paths import repository


def revision():
    root = repository()

    def git(*a):
        try:
            return subprocess.check_output(
                ["git", "-C", str(root), *a],
                stderr=subprocess.DEVNULL,
                timeout=3,
                text=True,
            ).strip()
        except (OSError, subprocess.SubprocessError):
            return "unknown"

    files = {
        p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in scripts(root)
    }
    return dict(
        branch=git("branch", "--show-current"),
        commit=git("rev-parse", "HEAD"),
        sha256=files,
    )


def scripts(root):
    return sorted(
        p
        for p in root.rglob("*.py")
        if not any(
            part.startswith(".") or part in ("venv", "site-packages")
            for part in p.relative_to(root).parts
        )
        and p.resolve().is_relative_to(root)
    )


def options(path):
    # Inspect argparse calls without importing or running user code.
    entries = {}
    for node in ast.walk(ast.parse(path.read_bytes())):
        if (
            isinstance(node, ast.Call)
            and getattr(node.func, "attr", "") == "add_argument"
        ):
            flags = [
                a.value
                for a in node.args
                if isinstance(a, ast.Constant) and isinstance(a.value, str)
            ]
            if not flags:
                continue
            spec = {}
            for kw in node.keywords:
                try:
                    spec[kw.arg] = ast.literal_eval(kw.value)
                except (TypeError, ValueError):
                    pass
            entries[flags[-1]] = spec
    return entries


FIELDS = "x y z roll pitch yaw error_m voltage current rpm1 rpm2 rpm3 rpm4 temperature latency_ms camera_ms flow_support nearest_m command_ms".split()


def sample(s):
    a = s.air
    h = s.hw
    delta = s.xyz[:, None] - s.xyz
    distance = np.linalg.norm(delta, axis=2) + np.eye(5) * 1e6
    R = s.data.xmat[1:6].reshape(5, 3, 3)
    angles = np.rad2deg(
        np.column_stack(
            (
                np.arctan2(R[:, 2, 1], R[:, 2, 2]),
                np.arcsin(-R[:, 2, 0].clip(-1, 1)),
                np.arctan2(R[:, 1, 0], R[:, 0, 0]),
            )
        )
    )
    err = np.where(s.mapped, np.linalg.norm(s.xyz - a.position, axis=1), np.nan)
    metrics = np.column_stack(
        (
            s.xyz,
            angles,
            err,
            a.volts,
            h.current,
            h.rpm,
            h.temperature,
            s.net.latency,
            h.ms,
            [len(t.tracks) / 42 for t in s.trackers],
            distance.min(axis=1),
            s.net.command_ms,
        )
    )
    return metrics


class Study:
    def __init__(self, r, s):
        self.csv = r.writer("metrics.csv", ["t", "id", *FIELDS])
        self.err = []
        self.aloft = set()
        self.locked = set()
        self.first = s.air.charge.copy()
        self.min_gap = None
        self.incidents = 0
        self.warning = False
        self.path = r.path
        self.stream = r.files.enter_context((r.path / "instruments.jsonl").open("w"))
        self.events = []
        self.video = s.config["record_video"]
        if self.video:
            (r.path / "video").mkdir(exist_ok=True)
        save(r.path / "profile.json", s.config)
        rev = revision()
        save(r.path / "revision.json", rev)
        r.meta["commit"] = rev["commit"]
        r.meta["source_digest"] = hashlib.sha256(
            json.dumps(rev["sha256"], sort_keys=True).encode()
        ).hexdigest()

    def capture(self, s, index):
        m = sample(s)
        self.aloft.update(np.flatnonzero(s.flying))
        self.locked.update(i for i in range(5) if s.locked(i))
        for i, row in enumerate(m):
            self.csv.writerow([s.data.time, i + 1, *row])
            if s.flying[i] and np.isfinite(row[6]):
                self.err.append(row[6])
            if self.video and s.flying[i] and s.trackers[i].frame is not None:
                import cv2

                cv2.imwrite(
                    str(self.path / "video" / f"{index}-{i}.jpg"), s.trackers[i].frame
                )
        if s.flying.sum() >= 2:
            pos = s.xyz[s.flying]
            i, j = np.triu_indices(len(pos), 1)
            gap = float(np.linalg.norm(pos[i] - pos[j], axis=1).min())
            self.min_gap = min(gap, self.min_gap if self.min_gap is not None else gap)
            if gap < 0.4 and not self.warning:
                self.incidents += 1
            self.warning = gap < 0.4
        else:
            self.warning = False
        frame = [
            s.target,
            s.hw.filters.P[:, :2, :2],
            s.air.range_cm,
            s.air.wake,
            s.net.rssi,
            s.rates[:, :3],
            s.data.qacc[:30].reshape(5, 6)[:, :3],
        ]
        info = dict(
            links=s.radio.link.tolist(),
            lost=s.net.lost.tolist(),
            reason=s.radio.reason,
            drops=s.hw.drops.tolist(),
            guard=s.hw.guard.tolist(),
            bent=s.hw.bent.tolist(),
            tracking=[[tr.state, int(tr.matches)] for tr in s.trackers],
        )
        self.stream.write(json.dumps([v.tolist() for v in frame] + [info]) + "\n")
        if index % 20 == 0:
            self.stream.flush()
            save(self.path / "progress.json", dict(frame=index, time=s.data.time))

    def finish(self, s, r):
        failed = bool(
            s.damage.damaged.any()
            or s.config.get("time_limit", float("inf")) <= s.data.time
            or r.contacts
            or r.errors
            or r.timeouts
            or self.events
            or s.flying.any()
            or getattr(s, "incomplete", False)
        )
        return dict(
            success=bool(
                self.aloft
                and not failed
                and (
                    r.meta["formation"]
                    not in {"column", "arrow", "echelon", "square", "diamond", "wave"}
                    or (s.rounds > 0 and len(self.aloft) >= s.count)
                )
            ),
            moves=s.rounds,
            collision=bool(r.contacts or s.damage.damaged.any()),
            unexpected_landings=len(self.events),
            calibration_rate=len(self.locked & self.aloft) / max(1, len(self.aloft)),
            mean_error_m=float(np.mean(self.err)) if self.err else None,
            max_error_m=max(self.err, default=None),
            pack_used_pct=float(
                np.mean((self.first - s.air.charge)[sorted(self.aloft)]) * 100
            )
            if self.aloft
            else None,
            near_misses=self.incidents,
            airborne_min_gap_m=self.min_gap,
        )


def report(folder):
    rows = [
        json.loads(line)
        for line in (folder / "summary.jsonl").read_text().splitlines()
        if line.strip()
    ]
    out = {"n": len(rows)}
    for key in (
        "success",
        "collision",
        "mean_error_m",
        "max_error_m",
        "airborne_min_gap_m",
        "calibration_rate",
        "unexpected_landings",
        "pack_used_pct",
        "duration",
        "near_misses",
        "aircraft_contacts",
        "lost_reply_timeouts",
        "timeouts",
    ):
        x = np.array([r[key] for r in rows if r.get(key) is not None], float)
        if not len(x):
            continue
        m = x.mean()
        n = len(x)
        if key in ("success", "collision"):
            d = 1 + 1.96**2 / n
            mid = (m + 1.96**2 / (2 * n)) / d
            half = 1.96 * np.sqrt(m * (1 - m) / n + 1.96**2 / (4 * n * n)) / d
        else:
            mid = m
            half = 1.96 * x.std(ddof=1) / np.sqrt(n) if n > 1 else None
        out[key] = dict(
            n=n,
            mean=m,
            min=x.min(),
            max=x.max(),
            ci95=[mid - half, mid + half] if half is not None else None,
        )
    save(folder / "report.json", out)
    return out


def randomized(args, base, starts):
    import copy

    r = np.random.default_rng(args.seed + 421)
    c = args.config = copy.deepcopy(base)
    args.starts = (
        np.array(starts) + r.uniform(-args.offset_cm, args.offset_cm, (5, 2))
    ).tolist()
    c["yaw_error"] = r.uniform(-args.angle_deg, args.angle_deg, 5).tolist()
    for h in c["hardware"].values():
        h.update(
            health=r.uniform(args.min_health, 1),
            quality=r.uniform(0.84, 1),
            efficiency=h["efficiency"]
            * r.uniform(1 - args.variation, 1 + args.variation),
        )
    for k in ("overhead", "window"):
        args.optics[k] = c[k] = int(r.integers(45, 135))


def calibrate(path, h):
    import tello_research as research

    rows = research.samples(path)

    def col(k):
        return np.array([float(r[k]) for r in rows])

    t = col("t_s")
    if len(t) < 5 or (np.diff(t) <= 0).any():
        raise ValueError("Need five or more increasing timestamps")
    dt = np.diff(t)
    yaw = np.diff(np.unwrap(np.radians(col("yaw")))) * 180 / np.pi / dt
    for key, sign in (("yaw_left", -1), ("yaw_right", 1)):
        moving = yaw * sign
        if (moving > 8).sum() >= 2:
            h[key] = float(np.clip(np.percentile(moving[moving > 8], 85), 8, 180))
    bat = col("bat")
    if bat[0] - bat[-1] >= 4:
        h["health"] = float(
            np.clip(0.88 * (t[-1] - t[0]) / (4.5 * (bat[0] - bat[-1])), 0.45, 1)
        )
    if rows[0].get("response_ms"):
        h["response_ms"] = float(np.median(col("response_ms")))
    v = np.hypot(col("vgx"), col("vgy"))
    acc = np.diff(v) / dt
    vz = np.diff(col("h")) / dt
    h["fit"] = dict(
        sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        speed_cm_s=float(v.max()),
        accel_cm_s2=float(acc.max()),
        brake_cm_s2=float(-acc.min()),
        climb_cm_s=float(vz.max()),
        descent_cm_s=float(-vz.min()),
        hover_rms_cm_s=float(np.sqrt(np.mean(v[v < 10] ** 2)))
        if (v < 10).any()
        else None,
    )
    return h["fit"]
