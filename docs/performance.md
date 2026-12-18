# Go2 performance measurements

## Active swarm, Go2 instruments and replay

The baseline for this pass is `6f40363`. The 20× target was exceeded for adjacent replay steps. Live simulation remains below that target.

| Work measured | Before | After | Speedup |
| --- | ---: | ---: | ---: |
| Five aircraft taking off and hovering with a walking Go2 | 2.004 s | 1.682 s | 1.19× |
| Go2 RGB, JPEG, LiDAR and Qt update, fresh frame | 10.44 ms | 5.88 ms | 1.78× |
| Same update, unchanged paused scene | 10.58 ms | 0.012 ms | ~880× |
| Forward replay step, telemetry and event history | 7.71 ms | 0.072 ms | ~108× |
| Reverse replay step, telemetry and event history | 8.10 ms | 0.078 ms | ~104× |

Run these commands from the fork. To compare with an earlier source tree, use the same workload script, runtime, SDK, GPU, power profile and drone research checkout on both builds.

```sh
./tools/go2-python tools/go2_workloads.py
./tools/go2-python tools/go2_workloads.py --verify
```

The flight and instrument rows use medians from three interleaved runs of each revision. The flight uses seed 42, realistic aircraft positioning and a clean radio profile. Timing starts after a 0.6 s settle. All five aircraft take off, the Go2 walks for two seconds and the scene runs another two seconds with Stand selected. The flight timer excludes GUI work and verification hashing.

The instrument test times 39 updates after warmup with a 1280 × 720 RGB camera, JPEG encoding, 6,400 rays and two 700 × 245 Qt panels. OpenGL stays on the UI thread. A worker casts rays from the detached pose while the GPU renders. Identical paused scenes reuse rendered output and still publish new packets. The timings exclude SSH, Docker and the compositor.

The replay test steps 38 frames in each direction through a 17-second recording with 850 injected events. Each step retains the last 111 frames of history, with a timestamp index for ordered event logs. These measurements exclude video decoding and screen painting. Large timeline jumps have less history to reuse.

The verification run matched all 3,840 physics steps and 354 downward images, including the initial settle. It checks generalized positions and velocities, sensor data, controls, RPM, position estimates, charge and filter covariances. The guest JPEG and point-cloud byte streams matched. The replay check compared poses and the latest event in each history frame. These comparisons establish equivalence for the tested workloads only.

## Earlier viewport and controller pass

The 20× target was reached for trail projection and drawing. A full frame including simulation pose loading, 3D drawing, three trails and scaling to a Qt pixmap improved 5.42×. The tests used the same Linux workstation, application settings, model and SDK as the baseline at commit 72acb96.

| Work measured | Baseline | Optimized | Speedup |
| --- | ---: | ---: | ---: |
| Walking, 100 ms simulated | 19.13 ms | 11.69 ms | 1.64× |
| Dock 1, 11.42 s simulated | 4.56 s | 2.33 s | 1.96× |
| Trail overlay, five aircraft | 22.87 ms | 0.90 ms | 25.5× |
| Top-down map with trails | 15.15 ms | 0.93 ms | 16.2× |
| Prepare fresh 3D pose | 0.135 ms | 0.030 ms | 4.45× |
| Fresh 3D draw alone | 1.51 ms | 1.89 ms | 0.80× |
| Full trail frame through Qt pixmap | 27.00 ms | 4.98 ms | 5.42× |

The raw 3D draw was slower in this pair of runs. GPU timing varies. Qt measurements end before the desktop compositor presents the frame. Timings omit Docker, the live SSH guest and the rest of the window. They are workload measurements, not predicted FPS. Docking is a single run. The other rows report medians.

Run the following on both builds with the same dependencies, hardware, research checkout and power profile. Use the current validation script with each source tree.

```sh
./tools/go2-python tools/go2_bench.py --profile --render --dock
./tools/go2-python tools/go2_validate.py
```

The validation tool constructs 150 samples of synthetic path history with missing fixes and command jumps. It takes 35 samples per display test and 150 pose loads. The paired RGB, LiDAR and overlay digests matched. The handstand, walk, stand and jump sequence matched at every step for generalized position, velocity, motor control and sensor data. The 6,460-step realistic docking digest also includes motor RPM, battery charge, onboard position and filter covariance. Matching samples check for regressions. They cannot establish fidelity to a physical robot.

The built-in controller now computes SDK checksums when packets are exposed. External commands still pass through CRC validation. The 500 Hz solver retains all contacts. Zero-thrust shortcuts retain wind, drag, noise and motor spin-down. The detached observer computes kinematics without a second dynamics solve. The real physics loop continues to use the full solver.

### Frame pacing

Choose **View → Viewport pacing**. Automatic backs off under sustained viewport or simulation load and checks the Linux platform profile every five seconds. Power saver also caps the observer at 30 FPS. Fixed honors the configured rate. The first-person feed bypasses this limiter to preserve camera and radio behavior. UI inputs and sensor work still run on each regular timer tick. Frame pacing cannot compensate for a CPU that cannot keep up with physics. Check real-time factor in Performance.

A 30 ms artificial delay per draw changed the observer interval from one tick to two and it recovered to one tick when the delay ended. The test used AC power. Actual battery use and smoothness on other GPUs remain unmeasured.

## Earlier optimization pass

The target was a 20× reduction in elapsed time for the same work. Walking improved 2.27×. The biggest gain was in contact processing. Real-time playback still follows the selected clock speed.

| Work measured | Before | After |
| --- | ---: | ---: |
| Walking, 100 ms of simulation, median | 39.98 ms | 17.58 ms |
| Walking, 95th percentile | 47.96 ms | 18.73 ms |
| Dock 1, 11.42 s of simulation | 6.17 s | 4.33 s |
| Damage bookkeeping, 83 contacts | 212.31 µs | 5.13 µs |
| SDK2 LowState checksum | 89.83 µs | 24.22 µs |
| Fresh 3D view, median | 4.85 ms | 6.54 ms |
| Fresh 3D view, 95th percentile | 12.60 ms | 9.25 ms |

A repeat after the changes measured 21.92 ms for walking, 3.32 s for docking and 5.32 ms for a fresh view. Treat the paired ratios as workload-specific estimates.

The fresh-frame median was slower in this pair of runs. Rendering varies with GPU load. The viewport now reuses an unchanged preview when paused, and the guest requests camera rendering on demand. The timings exclude Qt presentation, SSH and guest scheduling. They do not predict interactive FPS.

## Repeat the measurements

From the Linux fork run the following on an otherwise idle system.

```sh
./tools/go2-python tools/go2_bench.py --render --dock
./tools/go2-python tools/go2_bench.py --profile
```

The reference machine used an AMD Ryzen AI 7 350. The walking test uses seed 42, five grounded aircraft, perfect aircraft position, clean communications, a 0.6 s settle and 15 consecutive 100 ms samples. Rendering uses 30 fresh draws. Docking uses realistic aircraft positioning and simulated external tracking. Each docking time is one run after a 0.5 s settle. The isolated contact and checksum measurements use a fixed state 0.75 s into walking, with medians over seven batches. The script's contact timing uses the later state after the walking samples, so the contact count may differ.

## What stayed fixed

The solver still receives all contacts at 500 Hz. A precomputed geometry filter limits Python damage processing to relevant contacts. The checksum path uses the vendor packing and native CRC routines. A paired check of the generalized positions after 0.75 s of walking produced byte-identical arrays. Docking reached the same final coordinates in the paired runs. These checks cover particular trajectories.

A 20× walking result would require 2 ms per 100 ms of simulation. MuJoCo stepping alone took about 6.3 ms per 100 ms in the profile. The remaining costs include SDK serialization, the joint controller, sensor work and flight physics. Changing the time step, omitting contacts or slowing sensors would change the experiment.
