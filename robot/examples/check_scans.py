"""Standalone LiDAR pair registration. No odometry, robot or motion commands."""
import argparse
from pathlib import Path
import cv2
import numpy as np
from slam import Slam


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    slam = Slam()
    residuals = []
    previous = None
    for path in sorted(args.directory.glob("*.npy")):
        cloud = np.load(path, allow_pickle=False)
        points = np.asarray(slam.k._voxel_down_sample(slam.vector(cloud), .085))
        if previous is not None:
            grid = slam.new_grid()
            grid._update(slam.vector(previous), np.eye(4))
            T = slam.align(points, grid, np.eye(4))
            if not np.isfinite(T).all():
                raise ValueError(f"Invalid transform for {path}")
            moved = points @ T[:3,:3].T + T[:3,3]
            index = cv2.flann_Index(previous.astype("f"), dict(algorithm=1, trees=2))
            _, d = index.knnSearch(moved.astype("f"), 1, params=dict(checks=20))
            residuals.append(np.median(np.sqrt(d)))
        previous = points.copy()
    if not residuals:
        parser.error("Provide at least two scans from tools/go2_bag.py --scans")
    print(len(residuals), "adjacent pairs, median nearest-return distance (m)",
          round(float(np.median(residuals)), 4))


if __name__ == "__main__":
    main()
