"""Exercise native registration and loop closure with a known synthetic return."""
import numpy as np
from slam import Slam
from world_model import MOUNT


def main():
    generator = np.random.default_rng(71)
    scene = generator.uniform([-4., -4., 0.], [4., 4., 2.], (4800, 3))
    scene[:1200, 2] = 0.
    for i in range(4):
        scene[1200+i*900:2100+i*900, i//2] = 4 if i%2 else -4
    slam = Slam()
    for i, theta in enumerate(np.linspace(0., 2*np.pi, 81)):
        position = np.array([1.6*(1-np.cos(theta)), 1.6*np.sin(theta), .28])
        odom = position + [i*.002, 0., 0.]
        cloud = scene-position-MOUNT + generator.normal(0., .004, scene.shape)
        world = slam.update(i*.3, odom, np.zeros(3), cloud)
    error = np.linalg.norm(world.pos-position[:2])
    print(f"{len(slam.loops)} closures, final error {error:.3f} m, odometry drift {odom[0]:.3f} m")
    assert slam.loops and error < .08
    assert len(world.returns) == 81
    assert all(len(scan) > 4000 for scan in world.returns)


if __name__ == "__main__":
    main()
