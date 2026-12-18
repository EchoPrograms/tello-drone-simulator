# Go2 performance measurements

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
