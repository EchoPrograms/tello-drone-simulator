# Go2 mapping without a robot

Run `./go2-lab` in the Go2 checkout. Docker runs the Ubuntu 22.04 x86-64 guest locally with networking disabled except for loopback. Lab connects using SSH over a private Unix socket. The first image build needs internet access for packages. The experiment itself works offline.

## First run

1. In **Go2**, start the host. If an old host is running, save any work in its home directory, stop the host and start it again. This loads the new SDK bridge and native libraries. Changing the image leaves the existing running process untouched.
2. Open **Mapping → Load apartment**. This replaces the room layout and resets the simulation. Two side halls connect the six furnished rooms. Exterior recesses separate the wings. The 14 × 10 m dimensions describe the enclosing bounds. In saved layouts, each `footprint` section lists west, south, east and north coordinates in metres. Adjacent sections share an open edge unless a partition spans it. Older layouts without sections retain their original rectangular boundary. Wait for the feet to settle.
3. Enable **Record scans**. Select **Map** for a passive survey or **Explore** for a timed autonomous run. The first valid sample defines local XY and heading. The map has no initial alignment to the apartment.
4. For manual surveying, select **Drive Go2** (Ctrl+M) after **Map**. Use ↑/↓ to walk, ←/→ to turn and A/D to strafe. Shift scales commands to 45%. Release to stand. End returns control to scripts. **Go2 → Stop motion** latches a Stand request, cancels UI exploration and blocks new motion commands. Release it deliberately. This software control cannot guarantee a safe physical stop.
5. **Stop** ends the current UI mapping process. It writes `~/world-map/map.png` and `world.npz`. Choose **Clear map** before starting another run to archive the current model, preview and diagnostics in a unique `~/world-map/cleared-*` folder. This also works with the host offline. Recorded scans stay in place. Stop any active mapping program first.

## What the robot knows

| Stage | Measurement or computation |
|---|---|
| Lab physics | MuJoCo integrates the free base under contacts and twelve motor actuators. Joint sensors, foot loads, gyro and accelerometer feed LowState. The bridge excludes true position, orientation and velocity. An onboard-style attitude estimate integrates the gyro with a slow gravity correction. |
| Guest SDK2 service | `robot/leg_odometry.py` estimates displacement from joint geometry, IMU rotation and the relative motion of loaded feet. It discounts feet inconsistent with inertial prediction. Contact transitions, simultaneous slip, uneven floors and gyro bias cause drift. Height assumes a locally level support surface. |
| Application | `map_rooms.py` subscribes to `rt/utlidar/cloud` and `rt/sportmodestate`. It pairs scan ends and Sport observations within 35 ms and compensates for sensor motion in 8 ms intervals. The program never opens the simulation scene or reads a reference pose. |
| Registration | KISS-ICP 1.2.3 aligns voxel samples using leg and IMU motion as a prior. A floor-plane fit constrains tilt and height. GTSAM 4.2 optimizes planar keyframes after departure, return and a geometric overlap check. The map is rebuilt from corrected keyframes. A revisit can fail to match or match the wrong room. |
| Navigation | Explore surveys, searches the measured free grid for reachable viewpoints and sends SDK2 SportClient Move and StopMove requests. A separate check looks for returns in the forward braking corridor. Stale sensors, implausible tilt and failed registration interrupt exploration. Low objects, glass and sudden intrusions remain hazards. |

The simulated sensor approximates the [L2 operating envelope](https://www.unitree.com/mobile/L2/). Two rotating arcs model 216 Hz vertical and 5.55 Hz horizontal scanning. At full density Lab attempts 6,400 rays per 100 ms of nominal operation. Eight interpolated sensor poses approximate distortion. The rest of the scene is sampled at the end of the sweep. Rate, return count and material response vary. The intensity model uses surface color as a proxy for reflectivity. The ring field is fixed. The assumed head mount is 323 mm forward and 85 mm below the base origin, inclined 45° downward.

The [Unitree point layout](https://github.com/unitreerobotics/unilidar_sdk2/blob/main/unitree_lidar_sdk/include/unitree_lidar_sdk_pcl.h) and a public standalone recording informed the 32-byte packets. XYZ float32 starts at bytes 0, 4 and 8, intensity float32 at 16, ring uint16 at 20 and relative time float32 at 24. The mapper decodes field descriptions, row padding and byte order. Its current time convention is scan-start stamp plus seconds per return. Missing time fields disable deskew.

## Inspect a run

The display selector changes visualization only. Raw scan shows returns before deskew, rotated to body axes at the sensor origin. Registered scan shows the corrected cloud in map axes. ICP features shows the downsampled points used for registration. Pose comparison aligns the first simulator and estimated poses in Lab, then displays horizontal and heading error at approximately the scan timestamp. The dashed reference never enters guest storage. It requires a live run and uses the nearest available display samples.

**3D point cloud** shows individual registered returns in the guest's estimated map frame. The 10 cm cells belong to navigation only. ICP uses a separate sparse working set. Loop corrections transform the original measured points with their keyframe. During mapping the newest registered scan appears in white. Height controls the color of the accumulated returns. Max Z starts at 2 m and clips only the display. The guest saves the complete cloud roughly every four seconds and when the survey finishes. Above 250,000 returns the interactive view uses a repeatable random sample. Its points keep their measured coordinates. Older voxel maps require a fresh survey or a replay from recorded scans. Drag to orbit, right-drag to pan, scroll to zoom and double-click or choose Fit to reset the view. Arrow keys, +/− and Home work with the cloud focused.

![Registered apartment survey from 107 replayed scans](registered-cloud.png)

Choose **Occupancy** for the planner view. The occupancy grid has 10 cm cells. A red arrow shows estimated pose. Blue tracks the corrected trajectory, violet leg odometry, green accepted revisits and orange the route. The violet radius is a heuristic drift allowance, without a calibrated confidence level. It can underestimate accumulated error.

In `world.npz`, `occupancy[y,x]` is −1 for unknown, 0 for free or 100 for occupied. Convert indices to metres with `origin_xy + cell_m * np.array([x,y])`. The archive includes `points_xyz` (all accepted registered returns, float32 XYZ in metres), optional `preview_xyz`, `path_xy`, `leg_xy`, `loops`, `drift_allowance_m`, `registered_xyz` and `features_xyz`. Loop rebuilding can reduce trajectory sample density. The latest preview and diagnostics are replaced throughout a run.

## Reproduce without hardware

In the **Terminal** tab, run a synthetic loop test and replay a recorded survey. The second command selects the most recent recorded directory. Replay uses the original paired, deskewed clouds and odometry. It sends no motor commands.

```sh
python /lab/examples/check_loop.py
recording=$(ls -td ~/world-map/scans-*/ | head -1)
python /lab/examples/replay_map.py "$recording" --output ~/replay-map
```

To check physical sensor data without a Go2, download the [Unitree L2 indoor ROS bag](https://github.com/unitreerobotics/point_lio_unilidar#54-run-with-rosbag-of-l2) to `logs/l2sample.bag`. From a workstation shell in this checkout with the host running, use a fresh output directory.

```sh
./tools/go2-python tools/go2_bag.py logs/l2sample.bag
./tools/go2-python tools/go2_bag.py logs/l2sample.bag --limit 240 --scans sim-runs/robot/home/l2-check
ssh -F sim-runs/robot/config go2 'python /lab/examples/check_scans.py ~/l2-check'
```

The standalone recording contains 2,807 clouds and 14,892,674 decoded points. Its median packet interval was about 84 ms. The pair check measures nearest-return distance after registration. Scene coverage changes between sweeps, so this distance cannot establish pose accuracy. The bag lacks Go2 Sport and foot readings. The tool leaves those inputs missing.

For a ROS 2 recording with compatible SDK2 SportModeState CDR and PointCloud2 messages on the same clock, use the actual topics and frame. This example assumes the simulated mounting convention.

```sh
./tools/go2-python tools/go2_bag.py /path/to/ros2_bag --cloud /utlidar/cloud --state /sportmodestate --frame utlidar_lidar --output sim-runs/robot/home/paired
ssh -F sim-runs/robot/config go2 'python /lab/examples/replay_map.py ~/paired --output ~/paired-map'
```

## Transfer boundary

Application imports and SDK calls stay the same. Only the service implementation supplies simulated observations and translates commands to motor targets. The same Python files accept DDS interface, domain, topic, frame, axis and mount arguments. See `python /lab/examples/map_rooms.py --help`. Mapping dependencies are listed in `robot/examples/requirements-mapping.txt`. ARM systems may require native builds. The managed SSH stop option and map preview are optional.

This validates software against a local SDK2 service subset. The simulated Sport estimator and gait controller are independent implementations. Exact Go2 firmware, DDS layout, time bases, sensor mounting, onboard compute, collision behavior and physical navigation remain unverified. Confirm these with matching platform recordings and passive observations before considering physical motion. Keep autonomous experiments in the isolated guest.
