"""Time-indexed playback and exports. No live flight commands."""

import csv, json
from bisect import bisect_right
from pathlib import Path
from types import SimpleNamespace
import cv2 as cv
import numpy as np
import lab_config
from lab_engine import snapshot
from lab_view import overlay


class Playback:
    def __init__(self, path):
        from tello_sim import SimFlight, COLORS

        self.path = Path(path)
        self.meta = json.loads((self.path / "meta.json").read_text())
        self.config = lab_config.load(self.path / "profile.json", COLORS)
        self.config.pop("trace", None)
        self.sim = SimFlight(
            None,
            SimpleNamespace(
                config=self.config,
                seed=self.meta["seed"],
                cycles=1,
                position=self.meta["position"],
                optics=self.meta["camera"],
                hfov=self.meta["hfov"],
            ),
        )
        self.base = snapshot(self.sim)
        self.models = {(): self.sim.model}

        def lines(name):
            with (self.path / name).open() as stream:
                for line in stream:
                    try:
                        yield json.loads(line)
                    except ValueError:
                        break

        self.frames = list(lines("frames.jsonl"))
        self.tools = list(lines("instruments.jsonl"))
        with (self.path / "commands.csv").open() as stream:
            rows = csv.reader(stream)
            next(rows, None)
            self.events = [row for row in rows if len(row) == 6]
        self._event_times = [float(row[0]) for row in self.events]
        # Preserve file order for stitched or edited logs with backward jumps.
        self._ordered = all(a <= b for a, b in zip(self._event_times, self._event_times[1:]))
        self._window = {}
        self._telemetry = {}
        self.has_video = (self.path / "video").is_dir()
        self.metrics = np.genfromtxt(
            self.path / "metrics.csv", delimiter=",", skip_header=1, ndmin=2
        )
        n = min(len(self.frames), len(self.tools), len(self.metrics) // 5)
        if not n:
            raise ValueError("No complete frames")
        self.metrics = self.metrics[: n * 5, 2:].reshape(n, 5, -1)
        if self.metrics.shape[2] == 18:
            self.metrics = np.pad(
                self.metrics, ((0, 0), (0, 0), (0, 1)), constant_values=np.nan
            )
        self.times = np.array([x[0] for x in self.frames[:n]])
        if any(len(frame[3]) != self.sim.model.nq + 7 * (len(frame[11]) if len(frame) > 11 else 0)
               for frame in self.frames[:n]):
            raise ValueError("Recording does not match this simulator's aircraft or robot model")
        if not np.isfinite(self.times).all() or np.any(np.diff(self.times) < 0):
            raise ValueError("Invalid recording timestamps")
        self.n = n
        self.duration = float(self.times[-1] - self.times[0])

    def frame_at(self, elapsed):
        return max(0, bisect_right(self.times, self.times[0] + elapsed + 1e-8) - 1)

    def history(self, j):
        """Reuse only the overlapping telemetry frames, never decoded video."""
        previous = self._window
        self._window = {
            i: previous[i] if i in previous else self.get(i, video=False)
            for i in range(max(0, j - 110), j + 1)
        }
        return self._window.values()

    def events_at(self, t):
        if self._ordered:
            end = bisect_right(self._event_times, t)
            return self.events[max(0, end - 80):end]
        return [e for stamp, e in zip(self._event_times, self.events) if stamp <= t][-80:]

    def get(self, j, video=True):
        import copy

        # Share detached telemetry with history and adjacent reverse seeks.
        # Video always gets separate trackers so annotations cannot leak.
        f = self._telemetry.get(j)
        if f is None:
            f = self._read_frame(j)
            if len(self._telemetry) >= 224:
                del self._telemetry[next(iter(self._telemetry))]
            self._telemetry[j] = f
        if video and self.has_video:
            f = copy.copy(f)
            f.track = [copy.copy(a) for a in f.track]
            for i, tr in enumerate(f.track):
                p = self.path / "video" / f"{j}-{i}.jpg"
                if p.exists():
                    tr.frame = cv.imread(str(p), 0)
                    tr.state = "Recorded"
        return f

    def _read_frame(self, j):
        import copy

        f = copy.copy(self.base)
        t, mat, phase, q, est, rot, bat, flying, ctrl, damage, mapped, *extra = self.frames[j]
        f.t = t
        f.mat = mat
        f.phase = phase
        f.metrics = self.metrics[j]
        f.q, f.est, f.rot, f.battery, f.flying, f.ctrl, f.damage, f.mapped = map(
            np.array, (q, est, rot, bat, flying, ctrl, damage, mapped)
        )
        f.pos = f.q[:35].reshape(5, 7)[:, :3]
        f.target, f.cov, f.tof, f.wake, f.rssi, f.v, f.acc = map(
            np.array, self.tools[j][:7]
        )
        f.events = self.events_at(t)
        f.track = [copy.copy(a) for a in f.track]
        if len(self.tools[j]) > 7:
            info = self.tools[j][7]
            f.gait = info.get("gait", f.gait)
            parts = tuple(extra[0]) if extra else ()
            if parts not in self.models:
                model = self.sim.templates[0].compile(parts)
                model.light_diffuse[:] = self.base.model.light_diffuse
                model.light_specular[:] = self.base.model.light_specular
                self.models[parts] = model
            f.fragments = parts
            f.model = self.models[parts]
            if parts and len(extra) < 2:
                from tello_fracture import migrate
                migrate(f.model, parts, f.q)
            for key in ("links", "lost", "reason", "drops", "guard", "bent"):
                setattr(f, key, np.array(info[key]))
            for tr, details in zip(f.track, info["tracking"]):
                tr.state, tr.matches = details
        return f

    def export(self, renderer, flags, destination=None):
        out = cv.VideoWriter(
            str(destination or self.path / "review.mp4"),
            cv.VideoWriter_fourcc(*"mp4v"),
            10,
            (renderer.width, renderer.width * 9 // 16),
        )
        if not out.isOpened():
            raise ValueError("MP4 encoder unavailable")
        original = renderer
        history = []
        try:
            for tick in range(round(self.duration * 10) + 1):
                j = self.frame_at(min(tick / 10, self.duration))
                f = self.get(j, False)
                history.append(f)
                if renderer.model is not f.model:
                    from lab_view import Render
                    if renderer is not original:
                        renderer.close()
                        renderer = original
                    if renderer.model is not f.model:
                        renderer = Render(f.model, self.config, f.asset_set)
                        renderer.cam = original.cam
                        renderer.light_background = original.light_background
                        renderer.apartment_view = original.apartment_view
                renderer.load(f)
                img, project = renderer.view(f)
                out.write(overlay(img, f, project, history[-80:], flags, 0)[:, :, ::-1])
        finally:
            out.release()
            if renderer is not original:
                renderer.close()
