"""Offline SLAM on recorded SDK2 inputs. No motion client or DDS connection."""
import argparse
from pathlib import Path
import numpy as np

from world_model import MOUNT
from slam import Slam


def replay(directory, output, limit=0):
    slam = Slam()
    last = None
    for file in sorted(directory.glob("*.npz")):
        with np.load(file, allow_pickle=False) as sample:
            stamp = float(sample["stamp"])
            if last is not None and stamp <= last:
                raise ValueError("Out-of-order recording")
            MOUNT[:] = sample["mount"]
            world = slam.update(stamp, sample["pos"], sample["rpy"], sample["cloud"])
            last = stamp
        if limit and world.scans >= limit:
            break
    if last is None:
        raise ValueError("No paired scans in recording directory")
    world.save(output, [])
    print(world.scans, "scans,", len(slam.loops), "loop closures, last XY (m)", world.pos.round(3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path, default=Path.home()/"replay-map")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    replay(args.directory, args.output, args.limit)
