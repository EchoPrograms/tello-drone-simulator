"""Indoor LiDAR/inertial/leg fusion. No simulator imports or room parameters."""

import math
import numpy as np
import cv2
from world_model import World, rotation, wrap, MOUNT


def transform(pos, rpy):
    T = np.eye(4)
    T[:3, :3] = rotation(rpy)
    T[:3, 3] = pos
    return T


def yaw(T):
    return math.atan2(T[1, 0], T[0, 0])


def angles(T):
    return np.array([math.atan2(T[2,1], T[2,2]), math.asin(np.clip(-T[2,0], -1, 1)), yaw(T)])


def floor_constraint(points, guess):
    # Robustly estimate the support plane from surrounding low returns.
    # Only accept a wide patch close to the IMU/stance prediction.
    z = points @ guess[2,:3] + guess[2,3]
    mask = (abs(z) < .11) & (np.sum(points[:,:2]**2, axis=1) < 12)
    for tol in (.045, .025, .02):
        if mask.sum() < 70:
            return False
        p = points[mask]
        mean = p.mean(axis=0)
        vals, vecs = np.linalg.eigh((p-mean).T @ (p-mean)/len(p))
        normal = vecs[:,0]
        if normal[2] < 0:
            normal = -normal
        height = -mean @ normal
        mask &= abs(points @ normal + height) < tol
    if vals[1] < .025 or normal @ guess[2,:3] < .985 or abs(height-guess[2,3]) > .08:
        return False
    guess[2,3] = height
    guess[:3,:3] = rotation((math.atan2(normal[1],normal[2]),
                              -math.asin(normal[0]),yaw(guess)))
    return True


class Slam:
    """KISS-ICP scan registration with inertial prior and GTSAM keyframe graph."""
    def __init__(self):
        from kiss_icp.pybind import kiss_icp_pybind as k
        import gtsam
        self.k, self.g = k, gtsam
        self.registration = k._Registration(18, .0003, 2)
        self.grid = self.new_grid()
        self.graph = gtsam.NonlinearFactorGraph()
        self.nodes = []
        self.loops = []
        self.previous = None
        self.world = World([0., 0.])
        self.rejected = 0
        self.last_loop = -100.
        self.sigma = .015
        self.raw_track = []
        self.scan_starts = []

    def new_grid(self):
        return self.k._VoxelHashMap(.23, 25., 18)

    def vector(self, points):
        return self.k._Vector3dVector(np.ascontiguousarray(points, dtype=float))

    def align(self, points, grid, guess):
        return self.registration._align_points_to_map(self.vector(points), grid, guess, .35, .09)

    def pose2(self, T):
        return self.g.Pose2(T[0,3], T[1,3], yaw(T))

    def graph_node(self, stamp, T, points, prior):
        g = self.g
        n = len(self.nodes)
        noise = g.noiseModel.Diagonal.Sigmas
        pose = self.pose2(T)
        if n:
            last = self.nodes[-1]
            for a,b,sig in ((last[1], T, [.045,.045,.025]), (last[3], prior, [.12,.12,.04])):
                motion = self.pose2(a).between(self.pose2(b))
                self.graph.add(g.BetweenFactorPose2(n-1, n, motion, noise(np.array(sig))))
        else:
            self.graph.add(g.PriorFactorPose2(0, pose, noise(np.full(3,.001))))
        self.scan_starts.append(len(self.world.returns))
        self.nodes.append((stamp, T.copy(), points.copy(), prior))
        if stamp-self.last_loop < 7:
            return T
        # Require an actual departure and return, plus independent overlap
        # with old non-floor geometry before introducing a loop factor.
        nearby = [(np.linalg.norm(T[:2,3]-old[:2,3]), i) for i,(t,old,_,_) in
                  enumerate(self.nodes) if stamp-t > 14 and abs(wrap(yaw(old)-yaw(T))) < 1.3]
        if not nearby:
            return T
        distance, j = min(nearby)
        if distance > .95 or not any(np.linalg.norm(m[:2,3]-T[:2,3]) > 2
                                    for _,m,_,_ in self.nodes[j:n]):
            return T
        anchor = self.nodes[j][1]
        local = self.new_grid()
        for _,matrix,cloud,_ in self.nodes[max(0,j-2):j+3]:
            local._update(self.vector(cloud), matrix)
        match = self.align(points, local, T)
        if (not np.isfinite(match).all() or np.linalg.norm(match[:3,3]-T[:3,3]) > .28
                or abs(wrap(yaw(match)-yaw(T))) > .13):
            return T
        moved = points @ match[:3,:3].T + match[:3,3]
        source = moved[moved[:,2] > .16][::3].astype('f')
        if len(source) < 30:
            return T
        reference = np.asarray(local._point_cloud()).astype('f')
        index = cv2.flann_Index(reference, dict(algorithm=1, trees=2))
        _, d = index.knnSearch(source, 1, params=dict(checks=20))
        if np.mean(d < .14**2) < .55:
            return T
        self.last_loop = stamp
        self.loops.append((j,n))
        self.graph.add(g.BetweenFactorPose2(j,n,self.pose2(anchor).between(self.pose2(match)),
                                            noise(np.array([.027,.027,.016]))))
        values = g.Values()
        for i,(_,matrix,_,_) in enumerate(self.nodes):
            values.insert(i,self.pose2(matrix))
        solved = g.LevenbergMarquardtOptimizer(self.graph,values).optimize()
        # Reproject the keyframes, removing stale doubled walls after closure.
        self.grid = self.new_grid()
        fresh = World([0.,0.])
        for i,(_,matrix,cloud,_) in enumerate(self.nodes):
            old = matrix.copy()
            corrected = solved.atPose2(i)
            a = angles(matrix)
            a[2] = corrected.theta()
            matrix[:3,:3] = rotation(a)
            matrix[:2,3] = corrected.translation()
            self.grid._update(self.vector(cloud),matrix)
            if i != n:
                fresh.update(matrix[:3,3], a, cloud-MOUNT)
                # Apply the anchor correction to every original scan in its
                # segment. The sparse ICP features are only for registration.
                delta = matrix @ np.linalg.inv(old)
                for j in range(self.scan_starts[i], self.scan_starts[i+1]):
                    pts = self.world.returns[j]
                    self.world.returns[j] = (pts @ delta[:3,:3].T + delta[:3,3]).astype("f")
        fresh.returns = self.world.returns
        fresh.scans = self.world.scans
        self.world = fresh
        self.sigma = .025
        return self.nodes[-1][1].copy()

    def update(self, stamp, pos, rpy, cloud):
        raw = transform(pos, rpy)
        if self.previous is None:
            self.origin = transform([*pos[:2], 0.], [0.,0.,rpy[2]])
        prior = np.linalg.inv(self.origin) @ raw
        guess = prior.copy() if self.previous is None else self.T @ np.linalg.inv(self.previous) @ prior
        guess[2,3] = pos[2]
        points = cloud+MOUNT
        points = points[(np.linalg.norm(points,axis=1) < 14) &
                        ((abs(points[:,0]) > .43) | (abs(points[:,1]) > .21))]
        level = floor_constraint(points, guess)
        small = np.asarray(self.k._voxel_down_sample(self.vector(points), .085))
        # Avoid letting a densely sampled featureless floor pull ICP
        # sideways. Retain sparse floor samples for vertical constraints.
        floor = abs(small @ guess[2,:3] + guess[2,3]) < .05
        small = np.vstack([small[~floor], small[floor][::6]])
        if len(small) < 45:
            raise RuntimeError("Too few features for scan matching")
        T = guess.copy()
        if self.previous is not None:
            fit = self.align(small, self.grid, guess)
            if level and np.isfinite(fit).all():
                fit[2,3] = guess[2,3]
                fit[:3,:3] = rotation([*angles(guess)[:2], yaw(fit)])
            error = np.linalg.norm(fit[:3,3]-guess[:3,3])
            if (np.isfinite(fit).all() and error < .18 and
                    np.linalg.norm([wrap(v) for v in angles(fit)-angles(guess)]) < .15):
                # Retain inertial pitch/roll on poorly constrained surfaces.
                T[:3,3] += .54*(fit[:3,3]-guess[:3,3])
                a = angles(guess)
                a += np.array([.55,.55,.18])*[wrap(v) for v in angles(fit)-a]
                T[:3,:3] = rotation(a)
                self.sigma = min(.5, math.hypot(self.sigma, .003 + .08*error))
                self.rejected = 0
            else:
                print(f"Rejected scan correction {error:.3f} m", flush=True)
                self.rejected += 1
                self.sigma += .04
                if self.rejected >= 3:
                    raise RuntimeError("Scan registration lost")
        if not self.rejected:
            if (not self.nodes or np.linalg.norm(self.nodes[-1][1][:2,3]-T[:2,3]) > .36
                    or abs(wrap(yaw(T)-yaw(self.nodes[-1][1]))) > .48):
                T = self.graph_node(stamp,T,small,prior)
            self.grid._update(self.vector(small),T)
        self.previous, self.T = prior, T
        self.raw_track.append(prior[:2,3].copy())
        w = self.world
        w.update(T[:3,3],angles(T),cloud)
        w.stamp = stamp
        w.odom = self.raw_track
        w.sigma = self.sigma
        w.closures = [(self.nodes[i][1][:2,3], self.nodes[j][1][:2,3]) for i,j in self.loops]
        w.corrected = cloud @ T[:3,:3].T + T[:3,3] + T[:3,:3] @ MOUNT
        w.features = small @ T[:3,:3].T + T[:3,3]
        return w
