"""Go2 guest mapping from timestamped SDK2 scans and Sport pose only."""

import math
import os
from collections import deque
from pathlib import Path

import cv2
import numpy as np

CELL = .10
SIDE = 241
MOUNT = np.array([.323, 0., -.085])
cv2.setNumThreads(1)


def rotation(rpy):
    cr, cp, cy = np.cos(rpy)
    sr, sp, sy = np.sin(rpy)
    return np.array([[cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr],
                     [sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr],
                     [-sp, cp*sr, cp*cr]])


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


class World:
    def __init__(self, origin):
        self.corner = np.round(np.asarray(origin[:2]) / CELL) * CELL - CELL * (SIDE // 2)
        self.free = np.zeros((SIDE, SIDE), np.uint8)
        self.hits = np.zeros_like(self.free)
        self.returns = []
        self.track = []
        self.scans = 0

    def cell(self, xy):
        return np.rint((xy - self.corner) / CELL).astype(np.int32)

    def update(self, position, rpy, cloud):
        R = rotation(rpy)
        sensor = position + R @ MOUNT
        # Input returns have already been rotated into body axes.
        xyz = sensor + cloud @ R.T
        local = cloud + MOUNT
        keep = (np.isfinite(xyz).all(axis=1) &
                ~((abs(local[:, 0]) < .40) & (abs(local[:, 1]) < .18)))
        xyz = xyz[keep]
        xy = self.cell(xyz[:, :2])
        valid = ((xy > 0) & (xy < SIDE - 1)).all(axis=1)
        xy, xyz = xy[valid], xyz[valid]
        if len(xy) < 20:
            raise ValueError("Too few in-bounds returns")
        x, y = xy.T
        # Use only ground and body-height rays for floor visibility. A ray
        # over a chair is not evidence the floor behind it is traversable.
        low = (xyz[:, 2] > -.08) & (xyz[:, 2] < .61)
        obstacles = low & (xyz[:, 2] > .055)
        occupied = np.zeros_like(self.free)
        occupied[y[obstacles], x[obstacles]] = 1
        # Collapse redundant floor rays into the farthest return per bearing.
        delta = xyz[low, :2] - sensor[:2]
        bins = (np.arctan2(delta[:, 1], delta[:, 0]) * (180 / np.pi)).round().astype(int)
        ranges = np.zeros(360)
        np.maximum.at(ranges, bins, np.linalg.norm(delta, axis=1))
        bearing = np.flatnonzero(ranges)
        angles = np.deg2rad(bearing)
        ends = sensor[:2] + ranges[bearing, None] * np.column_stack((np.cos(angles), np.sin(angles)))
        start = tuple(self.cell(sensor[:2]))
        visible = np.zeros_like(self.free)
        for end in self.cell(ends):
            cv2.line(visible, start, tuple(end), 1)
        pos = tuple(self.cell(position[:2]))
        if not all(5 < k < SIDE - 5 for k in pos):
            raise ValueError("Reached map boundary")
        cv2.circle(visible, pos, 3, 1, -1)
        self.free |= visible
        # Repeated endpoints strengthen occupancy. Slowly clear stale
        # evidence only when a later low beam actually crosses that cell.
        self.hits = cv2.add(cv2.subtract(self.hits, visible), occupied * 12)
        np.minimum(self.hits, 80, out=self.hits)
        self.pos = np.array(position[:2])
        self.yaw = float(rpy[2])
        if not self.track or self.track[-1] != pos:
            self.track.append(pos)
        self.returns.append(xyz.astype(np.float32))
        self.scans += 1

    def layers(self):
        occupied = (self.hits >= 4).astype(np.uint8)
        floor = cv2.morphologyEx(self.free, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        floor[occupied != 0] = 0
        return floor, occupied

    def draw(self, path):
        free, occupied = self.layers()
        img = np.full((SIDE, SIDE, 3), (106, 98, 89), np.uint8)
        img[free > 0] = (210, 207, 202)
        img[occupied > 0] = (42, 46, 50)
        y, x = np.nonzero(occupied | free)
        x0, y0 = max(0, x.min()-5), max(0, y.min()-5)
        x1, y1 = min(SIDE, x.max()+6), min(SIDE, y.max()+6)
        img = cv2.resize(img[y0:y1, x0:x1][::-1], None, fx=6, fy=6, interpolation=cv2.INTER_NEAREST)

        self.pixel_origin = np.array([x0,y1-1])*CELL + self.corner

        def screen(cells):
            return ((np.asarray(cells) - [x0, y1-1]) * [6, -6] + 3).astype(np.int32)

        if hasattr(self, "odom"):
            cv2.polylines(img, [screen(self.cell(np.array(self.odom)))], False, (165,65,145), 2, cv2.LINE_AA)
            for a,b in self.closures:
                cv2.circle(img, tuple(screen(self.cell(b))), 8, (38,115,32), 2)
            cv2.circle(img, tuple(screen(self.track[-1])), round(6*self.sigma/CELL), (165,65,145), 1)
        cv2.polylines(img, [screen(self.track)], False, (150, 105, 12), 2, cv2.LINE_AA)
        if path:
            cv2.polylines(img, [screen(path)], False, (58, 125, 210), 2, cv2.LINE_AA)
        center = screen(self.track[-1])
        tip = center + np.rint([18*math.cos(self.yaw), -18*math.sin(self.yaw)]).astype(int)
        cv2.circle(img, tuple(center), 6, (32, 50, 208), -1)
        cv2.arrowedLine(img, tuple(center), tuple(tip), (32, 50, 208), 3, tipLength=.45)
        cv2.line(img, (9, 14), (69, 14), (255, 255, 255), 2)
        cv2.putText(img, "1 m", (74, 18), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 1, cv2.LINE_AA)
        return img

    def save(self, folder, path, full=True):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        tmp = folder / f".{os.getpid()}.png"
        if not cv2.imwrite(str(tmp), self.draw(path)):
            raise IOError("Cannot write map")
        if hasattr(self, "raw"):
            # Outbound diagnostic data only. All coordinates are estimates.
            packet = tmp.with_suffix(".npz")
            np.savez(packet, stamp=self.stamp, first=self.first, pos=self.pos,
                     yaw=self.yaw, origin=self.pixel_origin, scale=6/CELL,
                     raw=self.raw.astype("f"), registered=self.corrected.astype("f"),
                     features=self.features.astype("f"))
            packet.replace(folder / "diagnostics.npz")
        tmp.replace(folder / "map.png")
        if full:
            free, occupied = self.layers()
            grid = np.full_like(free, -1, dtype=np.int8)
            grid[free > 0] = 0
            grid[occupied > 0] = 100
            points = np.concatenate(self.returns) if self.returns else np.empty((0, 3), "f")
            tmp = folder / f".{os.getpid()}.npz"
            # The UI reads a bounded sample straight from the archive. Save
            # every measured coordinate separately for offline analysis.
            preview = {}
            if len(points) > 250_000:
                indices = np.random.default_rng(42).choice(len(points), 250_000, replace=False)
                preview["preview_xyz"] = points[indices]
            np.savez(tmp, **preview, occupancy=grid, cell_m=CELL, origin_xy=self.corner,
                                points_xyz=points, path_xy=self.corner + np.array(self.track)*CELL,
                                scans=self.scans, leg_xy=np.asarray(getattr(self, "odom", [])),
                                loops=np.asarray(getattr(self, "closures", [])),
                                drift_allowance_m=getattr(self, "sigma", np.nan),
                                registered_xyz=getattr(self, "corrected", []),
                                features_xyz=getattr(self, "features", []))
            tmp.replace(folder / "world.npz")


class Explorer:
    """Plan on measured free cells. No room coordinates or reference targets."""

    def __init__(self):
        self.path = []
        self.status = "Survey"
        self.next_plan = 0
        self.swept = 0.
        self.previous = None
        self.done = False


    @staticmethod
    def corridor(free):
        # Require observed floor across the width of the body. A single
        # beam between objects cannot establish a traversable corridor.
        return cv2.erode(free, np.ones((5, 5), np.uint8)) > 0

    def plan(self, world):
        free, occupied = world.layers()
        start = world.track[-1]
        clearance = cv2.distanceTransform(1 - occupied, cv2.DIST_L2, 5)
        corridor = self.corridor(free)
        allowed = corridor & (clearance >= 5.5)
        # If tracking error put the base inside the margin, allow only
        # recovery into adjacent cells with increasing clearance.
        here = clearance[start[1], start[0]]
        if here < 5.5:
            y, x = np.ogrid[:SIDE, :SIDE]
            allowed |= ((x-start[0])**2 + (y-start[1])**2 <= 16) & corridor & (clearance >= here)
        allowed[start[1], start[0]] = True
        # Frontier cells border unknown space. Also visit distant clear
        # viewpoints to see behind furniture and through narrow doorways.
        unknown = (1 - (free | occupied)).astype(np.float32)
        gain = cv2.boxFilter(unknown, -1, (23, 23))
        visits = np.ones_like(free)
        for x, y in world.track:
            visits[y, x] = 0
        distance = cv2.distanceTransform(visits, cv2.DIST_L2, 5)
        score = np.minimum(distance, 33) + 13*gain + .6*np.minimum(clearance, 9)
        queue = deque([start])
        parents = {start: None}
        best, goal = -1, None
        while queue:
            x, y = queue.popleft()
            if (distance[y, x] > 12 and clearance[y, x] > 6 and
                    score[y, x] > best):
                best, goal = score[y, x], (x, y)
            for u, v in ((x+1,y), (x-1,y), (x,y+1), (x,y-1),
                         (x+1,y+1), (x-1,y+1), (x+1,y-1), (x-1,y-1)):
                if (u,v) in parents or not (0 < u < SIDE-1 and 0 < v < SIDE-1):
                    continue
                if allowed[v,u] and allowed[y,u] and allowed[v,x]:
                    parents[u,v] = (x, y)
                    queue.append((u, v))
        route = []
        while goal is not None:
            route.append(goal)
            goal = parents[goal]
        self.path = route[::-1]

    def command(self, world, stamp):
        x, y = world.track[-1]
        if self.previous is not None and self.status == "Survey":
            self.swept += wrap(world.yaw - self.previous)
        self.previous = world.yaw
        if self.status == "Survey":
            if self.swept < 2*math.pi - .12:
                return 0., 0., .86
            self.status = "Planning"
            self.swept = 0.
        if self.path:
            dist = np.linalg.norm(np.asarray(self.path) - [x, y], axis=1)
            self.path = self.path[int(dist.argmin()):]
            if dist[-1] <= 3:
                self.path = []
                self.status = "Survey"
                return 0., 0., 0.
        if not self.path or stamp >= self.next_plan:
            self.next_plan = stamp + .6
            old = self.path
            self.plan(world)
            if not self.path:
                self.status = "No reachable viewpoints"
                self.done = True
                return 0., 0., 0.
            if old and self.path[-1] != old[-1]:
                # Keep a viable destination until reached to avoid dithering.
                free, occupied = world.layers()
                xys = np.asarray(old)
                safe = cv2.distanceTransform(1-occupied, cv2.DIST_L2, 5) >= 4.2
                if np.all((safe & self.corridor(free))[xys[:, 1], xys[:, 0]]):
                    self.path = old
        waypoint = np.array(self.path[min(6, len(self.path)-1)]) * CELL + world.corner
        delta = waypoint - world.pos
        error = wrap(math.atan2(delta[1], delta[0]) - world.yaw)
        yaw = float(np.clip(1.5*error, -.85, .85))
        self.status = "Navigating"
        forward = .34 * max(0., 1 - abs(error)/.65)
        return forward, 0., yaw
