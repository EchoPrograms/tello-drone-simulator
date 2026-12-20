# Go2 performance measurements

## Aircraft physics and downward cameras

The Linux launchers use the local C extension when available. The portable Python implementation remains available with `GO2_PYTHON_ONLY=1`. Use `./tools/go2-python tools/go2_bench.py --kernels` to check which implementation loaded and time the individual operations. To compare the full flight, run `./tools/go2-python tools/go2_workloads.py` separately from the digest check.

On the quiet profile, the median time for the five-drone takeoff and Go2 walk fell from **1.938 s to 1.636 s** (1.18×). The runs alternated between commit `d6c38b6` and the updated source in the order A, B, B, A, A, B. The respective ranges were 1.938–1.978 s and 1.628–1.746 s. Each completed 3,840 physics steps including warmup, with all five aircraft airborne. The earlier performance-profile reference was 1.616 s. The 2× goal for this flight is 0.808 s.

The walking benchmark took 9.39 ms per 100 simulated ms, compared with the previous performance-profile measurement of 11.22 ms. The docking benchmark took 1.81 s for 11.42 simulated seconds, compared with 1.99 s on the earlier performance profile. These are individual test runs on the same computer with AC connected. Other processes, clock speeds and thermal state can change the results.

| Quiet-profile median | Before | After | Speedup |
| --- | ---: | ---: | ---: |
| One tick for all 20 powered motors | 15.3 µs | 1.7 µs | 9.0× |
| Contact bookkeeping | 4.1 µs | 1.1 µs | 3.7× |
| ToF sampling across all five aircraft | 224.8 µs | 120.0 µs | 1.87× |
| Downward camera postprocessing | 489.5 µs | 268.8 µs | 1.82× |

A separate Automatic viewport probe ended at 45.35 FPS and 1.004 real-time factor. None of its 2,612 timer gaps exceeded 22.22 ms. The viewport submission interval reached 37.36 ms and its p95 was 31.05 ms, so uneven delivery remains measurable.

### What runs on the accelerated path

- Each of the 20 motors still updates on every 2 ms physics tick. A bent propeller selects the NumPy vibration calculation to preserve the sine result. Armed state, spin-up, braking, jammed rotors, guard losses and remaining RPM after disarm are checked against the reference.
- Contact filtering runs on the manifold returned by MuJoCo after solving. It keeps the original order and repeated points for the damage model. It never filters contacts entering the solver.
- The downward sensor computes rolling-shutter maps and per-pixel readout in two passes. The camera uses the original OpenCV shutter integration and samples the same noise. The benchmark for postprocessing uses prepared noise and excludes shutter integration and tracking.
- Both implementations batch ToF beam transforms and weighting. All 25 ray intersections, surface normals and conditional random draws are retained.

All ten seeded digests matched the earlier implementation across `go2_validate.py` and `go2_workloads.py --verify`. The latter also matched with the C extension disabled. These are numerical regression checks for the simulated scenarios. They do not measure agreement with physical hardware.

## Earlier power-saving profile and frame delivery measurements

The reference was commit `415007c` on the earlier performance profile. The laptop reported `quiet` and CPU preference `power` during the new tests. AC was online and the battery reported `Not charging`. These numbers describe the power-saving profile. An unplugged battery run could differ.

| Measurement | Earlier performance profile | Updated quiet profile | Ratio of old to new time |
| --- | ---: | ---: | ---: |
| Lab draw callback, median | 10.10 ms | 1.37 ms | 7.37× |
| Lab draw callback, p95 | 22.53 ms | 3.01 ms | 7.49× |
| GUI timer gap, p95 | 24.64 ms | 9.70 ms | 2.54× |
| Longest GUI timer gap | 183.17 ms | 20.72 ms | 8.84× |
| Forward replay seek, median | 0.0735 ms | 0.0317 ms | 2.32× |
| Reverse replay seek, median | 0.0839 ms | 0.0071 ms | 11.82× |
| Telemetry snapshot, median | 0.0267 ms | 0.0229 ms | 1.17× |
| Walking physics, 100 ms simulated, median | 11.22 ms | 10.69 ms | 1.05× |
| Five aircraft and walking Go2 | 1.616 s | 1.939 s | 0.83× |
| Docking flight | 1.988 s | 2.181 s | 0.91× |
| Synchronous 6,400-ray scan, median | 1.88 ms | 1.93 ms | 0.97× |
| Fresh RGB, JPEG, LiDAR and display, median | 10.56 ms | 8.72 ms | 1.21× |
| Synchronous viewport render, median | 1.72 ms | 4.21 ms | 0.41× |

**The 2× target across workloads remains unmet.** The profile attributed 34 ms per 300 steps to MuJoCo's step function alone, about 5.67 ms per 100 ms simulated at 500 Hz. The target for the whole walking loop was 5.61 ms. The timestep, solver, contacts, camera resolution and shutter samples are unchanged.

### Reading the UI timings

The fixed-rate probe requests 45 FPS at 1440 × 900, follows Go2 on Patrol, displays the RGB and LiDAR panes and enables three trails, identities and warnings. After two seconds of warmup it times about twelve seconds of Qt event processing. A 4 ms timer measures event loop availability. The viewport interval measures time between completed pixmap submissions. Actual compositor scanout and physical input latency are outside the probe. The 22.22 ms threshold applies to UI work. A 10 Hz sensor normally has a 100 ms interval.

In a same-profile control run with the original code, 41 timer gaps exceeded 22.22 ms and the longest viewport interval was 138.25 ms. The updated fixed-rate run had zero such timer gaps. Its median viewport interval was 21.68 ms, p95 was 31.21 ms and the maximum was 38.66 ms. The earlier performance-mode run had 90 over-budget timer gaps. The callback speedup includes moving work to background threads. It does not multiply the GPU frame rate.

The desktop transfers one detached live GLFW scene at a time to the viewport worker. The GUI owns widgets and camera selection. Go2 uses a separate camera worker and a detached LiDAR pose. The next sensor deadline drains any unfinished sample before reusing its renderer. Only redundant observer requests can be skipped. Replay, export, comparison, first-person feeds and non-GLFW contexts retain synchronous rendering. Script scans and power-profile reads use a separate worker. Automatic pacing requires sustained pressure before backing off. Explicit Power saver retains its cap.

### Automatic mode on the quiet profile

Three additional runs after moving firmware reads off the GUI thread and requiring 200 ms of sustained overload produced the following results. Each run ended at approximately 45.5 FPS on the Lab counter. This counter samples a short interval. The interval percentiles include the full measurement window.

| Run | Draw p95 | Viewport interval p95 | Worst viewport interval | Worst timer gap | Timer gaps above 22.22 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 2.87 ms | 31.29 ms | 38.71 ms | 20.98 ms | 0 / 2,591 |
| 2 | 2.87 ms | 31.33 ms | 38.90 ms | 23.02 ms | 1 / 2,555 |
| 3 | 2.91 ms | 30.41 ms | 39.75 ms | 20.53 ms | 0 / 2,582 |

The viewport can still exhibit jitter. Before the final pacing adjustment, one Automatic run reached 103 ms between frames. These short probes cannot rule out longer stalls under sustained load.

### Reproduce locally

Run one workload at a time with the same GPU driver, power profile, repository revision and runtime. The UI probe uses a temporary run directory and does not connect to the normal SDK guest. Compare multiple runs because scheduling, thermal limits and other GPU clients affect the tails.

```sh
./tools/go2-python tools/go2_ui_bench.py
./tools/go2-python tools/go2_ui_bench.py --automatic
./tools/go2-python tools/go2_bench.py --render --profile --dock
./tools/go2-python tools/go2_workloads.py
./tools/go2-python tools/go2_workloads.py --verify
./tools/go2-python tools/go2_validate.py
./tools/go2-python -m unittest discover -s tests
```

The verification digests matched the reference for physics, docking, swarm state and downward images, RGB, LiDAR, overlays, recorded telemetry seeks and sensor packets. These checks cover the seeded scenarios. They do not establish hardware equivalence.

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

The reference machine used an AMD Ryzen AI 7 350. The walking test uses seed 42, five grounded aircraft, perfect aircraft position, clean communications, a 0.6 s settle and 15 consecutive 100 ms samples. Rendering uses 30 fresh draws. These historical docking measurements used simulated external tracking. Current camera docking runs a different workload. Each docking time is one run after a 0.5 s settle. The isolated contact and checksum measurements use a fixed state 0.75 s into walking, with medians over seven batches. The script's contact timing uses the later state after the walking samples, so the contact count may differ.

## What stayed fixed

The solver still receives all contacts at 500 Hz. A precomputed geometry filter limits Python damage processing to relevant contacts. The checksum path uses the vendor packing and native CRC routines. A paired check of the generalized positions after 0.75 s of walking produced byte-identical arrays. Docking reached the same final coordinates in the paired runs. These checks cover particular trajectories.

A 20× walking result would require 2 ms per 100 ms of simulation. MuJoCo stepping alone took about 6.3 ms per 100 ms in the profile. The remaining costs include SDK serialization, the joint controller, sensor work and flight physics. Changing the time step, omitting contacts or slowing sensors would change the experiment.
