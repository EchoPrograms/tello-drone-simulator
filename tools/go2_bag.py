"""Inspect recorded L2 clouds or convert synchronized Go2 ROS bags for offline SLAM."""
import argparse
from collections import deque
from pathlib import Path
import sys

import numpy as np
from rosbags.highlevel import AnyReader
from rosbags.typesys import Stores, get_typestore
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'robot/examples'))
from lidar_io import decode, HEAD
from map_rooms import Measurements
from world_model import MOUNT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bag", type=Path)
    parser.add_argument("--cloud", default="/unilidar/cloud")
    parser.add_argument("--state", default="/sportmodestate")
    parser.add_argument("--frame", default="utlidar_lidar")
    parser.add_argument("--axes", choices=["head","body"],default="head")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--scans", type=Path, help="Export raw XYZ for standalone registration checks")
    parser.add_argument("--output", type=Path, help="Export matched scans. Requires SportModeState.")
    args = parser.parse_args()
    if args.scans:
        args.scans.mkdir(parents=True, exist_ok=False)
    if args.output:
        args.output.mkdir(parents=True,exist_ok=False)
    stream = Measurements(HEAD if args.axes=="head" else np.eye(3), args.frame)
    count = matched = total = 0
    widths, duration, intervals = [], [], []
    prev = None
    pending = deque()
    store = Stores.ROS1_NOETIC if args.bag.suffix == ".bag" else Stores.ROS2_HUMBLE
    with AnyReader([args.bag], default_typestore=get_typestore(store)) as bag:
        selected = [c for c in bag.connections if c.topic in (args.cloud,args.state)]
        for conn, stamp, raw in bag.messages(connections=selected):
            if conn.topic == args.cloud:
                if args.limit and count >= args.limit:
                    continue
                msg = bag.deserialize(raw, conn.msgtype)
                xyz, dt = decode(msg)
                if not count:
                    print(msg.header.frame_id, msg.point_step, [(f.name,f.offset,f.datatype) for f in msg.fields])
                count += 1
                if args.scans:
                    np.save(args.scans / f"{count:07d}.npy", xyz.astype("f"))
                widths.append(len(xyz))
                total += len(xyz)
                duration.append(float(dt.max()))
                if prev is not None:
                    intervals.append((stamp-prev)*1e-9)
                prev = stamp
                if args.output:
                    stream.scan(msg)
                    if stream.cloud:
                        pending.append(stream.cloud)
                        stream.cloud = None
                        if len(pending) > 40:
                            parser.error("Waiting for matching Sport telemetry. Check topic and clock.")
            elif args.output and conn.topic == args.state:
                from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_
                stream.state(SportModeState_.deserialize(bytes(raw)))
            while pending and stream.poses and stream.poses[-1][0] >= pending[0][0] - .003:
                stream.cloud = pending.popleft()
                sample = stream.read()
                if sample:
                    t, pos, rpy, pts = sample
                    np.savez(args.output / f"{matched:07d}.npz", stamp=t, pos=pos,rpy=rpy,cloud=pts,mount=MOUNT)
                    matched += 1
            if args.limit and count >= args.limit and not pending:
                break
    if not count:
        parser.error("No matching clouds")
    print(count, "clouds,", total, "points. Median width", np.median(widths),
          "duration ms", round(1000*np.median(duration),2), "arrival interval ms",
          round(1000*np.median(intervals),2) if intervals else "unknown")
    if args.output and not matched:
        parser.error("No matched poses. Check DDS topic, frame and time base.")
    if args.output:
        print(matched, "paired scans")


if __name__ == "__main__":
    main()
