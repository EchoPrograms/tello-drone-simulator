"""Build a live occupancy grid and registered point cloud inside the simulated Go2 guest."""

import argparse
from collections import deque
import fcntl
import math
from pathlib import Path
import select
import signal
import sys
import threading
import time

import numpy as np

from world_model import Explorer, MOUNT, rotation
from slam import Slam
from lidar_io import decode, deskew, HEAD


def seconds(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


class Measurements:
    def __init__(self, axes=HEAD, frame="utlidar_lidar"):
        self.axes, self.frame = axes, frame
        self.lock = threading.Condition()
        self.poses = deque(maxlen=80)
        self.cloud = None
        self.reset = False

    def state(self, msg):
        stamp = seconds(msg.stamp)
        with self.lock:
            if self.poses and stamp < self.poses[-1][0] - .01:
                self.reset = True
            pos = np.array(msg.position, dtype=float)
            # Sport Z can have a different datum than height above the floor.
            height = getattr(msg, "body_height", pos[2])
            if .1 < height < .65:
                pos[2] = height
            self.poses.append((stamp, pos, np.array(msg.imu_state.rpy)))
            self.lock.notify_all()

    def scan(self, msg):
        if msg.header.frame_id != self.frame:
            return
        try:
            points, times = decode(msg)
        except (ValueError, TypeError, OverflowError):
            return
        start = seconds(msg.header.stamp)
        with self.lock:
            self.cloud = (start + times.max(), points @ self.axes.T, times, start)
            self.lock.notify_all()

    def read(self):
        with self.lock:
            self.lock.wait_for(lambda: self.reset or (
                self.cloud and self.poses and self.poses[-1][0] >= self.cloud[0] - .003
            ), timeout=.05)
            if self.reset:
                raise RuntimeError("Simulation reset. Start a fresh map.")
            if self.cloud and self.poses:
                stamp, points, offsets, start = self.cloud
                if self.poses[-1][0] < stamp - .003:
                    return None
                self.cloud = None
                t, pos, rpy = min(self.poses, key=lambda item: abs(item[0] - stamp))
                if abs(t - stamp) <= .035 and self.poses[-1][0] - stamp < .30:
                    history = [x for x in self.poses if start-.06 <= x[0] <= stamp+.06]
                    if offsets.max() and history[0][0] > start + .04:
                        return None
                    self.raw = points
                    return stamp, *deskew(points, offsets, history, start, MOUNT)


def hazard(cloud, pos, rpy, command):
    """Independent braking corridor, checked in body coordinates before Move."""
    if command[0] <= 0:
        return False
    p = cloud + MOUNT
    z = p @ rotation(rpy)[2] + pos[2]
    stop_x = .47 + command[0]*.55 + command[0]**2/1.2
    return np.count_nonzero((p[:,0] > .38) & (p[:,0] < stop_x) &
                            (abs(p[:,1]) < .27) & (z > .055) & (z < .56)) >= 3


def run(explore=False):
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
    from unitree_sdk2py.go2.sport.sport_client import SportClient
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_
    from unitree_sdk2py.idl.sensor_msgs.msg.dds_ import PointCloud2_

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path.home() / "world-map")
    parser.add_argument("--seconds", type=float, default=150 if explore else 0,
                        help="Simulated time limit in seconds. Zero allows continuous mapping.")
    parser.add_argument("--interface", default="lo", help="DDS network interface")
    parser.add_argument("--domain", type=int, default=0)
    parser.add_argument("--cloud-topic", default="rt/utlidar/cloud")
    parser.add_argument("--state-topic", default="rt/sportmodestate")
    parser.add_argument("--frame", default="utlidar_lidar")
    parser.add_argument("--axes", choices=["head", "body"], default="head")
    parser.add_argument("--mount", nargs=3, type=float, default=MOUNT)
    parser.add_argument("--record", action="store_true", help="Save paired sensor frames for offline replay")
    parser.add_argument("--managed", action="store_true", help="Stop on SSH stdin close")
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or args.seconds < 0 or (explore and not args.seconds):
        parser.error("Exploration needs a positive time limit")
    lock = (Path.home() / ".go2-mapping.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit("Another mapping program is running")
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda *_: stop.set())
    MOUNT[:] = args.mount
    ChannelFactoryInitialize(args.domain, args.interface)
    stream = Measurements(HEAD if args.axes == "head" else np.eye(3), args.frame)
    slam = Slam()
    if args.record:
        import tempfile
        args.output.mkdir(parents=True, exist_ok=True)
        archive = Path(tempfile.mkdtemp(prefix="scans-", dir=args.output))
        print("Recording", archive, flush=True)
    subs = []
    for topic, kind, callback in [
        (args.state_topic, SportModeState_, stream.state),
        (args.cloud_topic, PointCloud2_, stream.scan),
    ]:
        sub = ChannelSubscriber(topic, kind)
        sub.Init(callback, 4)
        subs.append(sub)
    planner = Explorer() if explore else None
    client = SportClient() if explore else None
    if client:
        client.SetTimeout(1)
        client.Init()
    print("Waiting for LiDAR and Sport pose", flush=True)
    world = None
    first = last = None
    last_save = last_display = 0
    deadline = time.monotonic() + 6
    blocked = None
    try:
        while not stop.is_set():
            if args.managed and select.select([sys.stdin], [], [], 0)[0]:
                break
            sample = stream.read()
            now = time.monotonic()
            if now > deadline:
                raise RuntimeError("Stale sensors. Check LiDAR, Sport mode and simulation clock.")
            if sample is None:
                continue
            stamp, pos, rpy, points = sample
            if last is not None and stamp <= last:
                continue
            if not np.isfinite([pos, rpy]).all() or np.max(abs(rpy[:2])) > .65:
                raise RuntimeError("Invalid or unstable robot pose")
            if world is None:
                first = stamp
            if last is not None and stamp-last > .5:
                raise RuntimeError("Gap in sensor stream")
            if args.record:
                np.savez(archive / f"{slam.world.scans:07d}.npz", stamp=stamp, pos=pos,
                         rpy=rpy, cloud=points.astype("f"), mount=MOUNT)
            last = stamp
            deadline = now + .65
            loops = len(slam.loops)
            world = slam.update(stamp, pos, rpy, points)
            world.raw = stream.raw
            world.first = first
            if planner and len(slam.loops) != loops:
                planner.path.clear()
            if args.seconds and stamp - first >= args.seconds:
                print("Time limit reached", flush=True)
                break
            if planner:
                cmd = planner.command(world, stamp)
                if planner.done:
                    print(planner.status, flush=True)
                    break
                if time.monotonic()-now > .25 or stream.reset or stop.is_set():
                    raise RuntimeError("Stale move request")
                if hazard(points, pos, rpy, cmd) or slam.rejected:
                    if blocked is None:
                        blocked = stamp
                        client.StopMove()
                    if stamp-blocked > 1.5:
                        raise RuntimeError("Obstacle or unreliable localization. Stopped.")
                    planner.path.clear()
                    planner.status = "Holding"
                    cmd = (0., 0., 0.)
                else:
                    blocked = None
                if client.Move(*cmd) != 0:
                    raise RuntimeError("Sport Move rejected")
            if now - last_display >= .33:
                world.save(args.output, planner.path if planner else [], now - last_save > 4)
                last_display = now
                if now - last_save > 4:
                    last_save = now
                print(f"{planner.status if planner else 'Mapping'}  |  {world.scans} scans  |  "
                      f"x {world.pos[0]:.2f}  y {world.pos[1]:.2f} m  |  yaw {math.degrees(world.yaw):.0f}°"
                      f"  |  {len(slam.loops)} closures  |  drift allowance {slam.sigma*100:.1f} cm",
                      flush=True)
    finally:
        try:
            if client and client.StopMove() != 0:
                print("Sport StopMove rejected", file=sys.stderr)
        finally:
            for sub in subs:
                sub.Close()
            if world is not None and world.scans:
                world.save(args.output, [])
                print(f"Saved {world.scans} scans in {args.output}", flush=True)


if __name__ == "__main__":
    run()
