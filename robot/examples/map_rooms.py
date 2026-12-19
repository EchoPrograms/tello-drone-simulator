"""Build a live occupancy grid and voxel map inside the simulated Go2 guest."""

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

from world_model import Explorer, World


def seconds(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


class Measurements:
    def __init__(self):
        self.lock = threading.Condition()
        self.poses = deque(maxlen=80)
        self.cloud = None
        self.reset = False

    def state(self, msg):
        stamp = seconds(msg.stamp)
        with self.lock:
            if self.poses and stamp < self.poses[-1][0] - .01:
                self.reset = True
            self.poses.append((stamp, np.array(msg.position), np.array(msg.imu_state.rpy)))
            self.lock.notify_all()

    def scan(self, msg):
        if msg.header.frame_id != "utlidar_lidar" or msg.point_step != 12 or msg.is_bigendian:
            return
        if [(f.name, f.offset, f.datatype) for f in msg.fields] != [
            ("x", 0, 7), ("y", 4, 7), ("z", 8, 7)
        ]:
            return
        if not len(msg.data) or len(msg.data) % 12:
            return
        points = np.frombuffer(bytes(msg.data), "<f4").reshape(-1, 3)
        with self.lock:
            self.cloud = (seconds(msg.header.stamp), points)
            self.lock.notify_all()

    def read(self):
        with self.lock:
            self.lock.wait_for(lambda: self.reset or (
                self.cloud and self.poses and self.poses[-1][0] >= self.cloud[0] - .003
            ), timeout=.05)
            if self.reset:
                raise RuntimeError("Simulation reset. Start a fresh map.")
            if self.cloud and self.poses:
                stamp, points = self.cloud
                if self.poses[-1][0] < stamp - .003:
                    return None
                self.cloud = None
                t, pos, rpy = min(self.poses, key=lambda item: abs(item[0] - stamp))
                if abs(t - stamp) <= .035 and self.poses[-1][0] - stamp < .30:
                    return stamp, pos, rpy, points


def run(explore=False):
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
    from unitree_sdk2py.go2.sport.sport_client import SportClient
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_
    from unitree_sdk2py.idl.sensor_msgs.msg.dds_ import PointCloud2_

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path.home() / "world-map")
    parser.add_argument("--seconds", type=float, default=150 if explore else 0,
                        help="Simulated time limit in seconds. Zero allows continuous mapping.")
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
    ChannelFactoryInitialize(0, "lo")
    stream = Measurements()
    subs = []
    for topic, kind, callback in [
        ("rt/sportmodestate", SportModeState_, stream.state),
        ("rt/utlidar/cloud", PointCloud2_, stream.scan),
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
                world = World(pos)
            last = stamp
            deadline = now + .65
            world.update(pos, rpy, points)
            if args.seconds and stamp - first >= args.seconds:
                print("Time limit reached", flush=True)
                break
            if planner:
                cmd = planner.command(world, stamp)
                if planner.done:
                    print(planner.status, flush=True)
                    break
                if client.Move(*cmd) != 0:
                    raise RuntimeError("Sport Move rejected")
            if now - last_display >= .33:
                world.save(args.output, planner.path if planner else [], now - last_save > 4)
                last_display = now
                if now - last_save > 4:
                    last_save = now
                print(f"{planner.status if planner else 'Mapping'}  |  {world.scans} scans  |  "
                      f"x {pos[0]:.2f}  y {pos[1]:.2f} m  |  yaw {math.degrees(rpy[2]):.0f}°",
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
