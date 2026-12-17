# Tello Lab flight audit

This audit covers the offline Lab model, the SDK adapter and the flight scripts from drone-swarm-research at `2eb080b`. No physical drone or network capture was used. The results describe specific simulations. They cannot establish flight safety or real-world reliability.

## Five-aircraft formation trials

Each run used seed 42, one cycle, Realistic positioning and normal radio conditions. The table gives the minimum recorded center-to-center distance in cm among airborne pairs. The recorder samples at 10 Hz. A closer approach can occur between samples. The independent contact detector checks every physics step.

| Formation | Centralized (cm) | Decentralized (cm) |
|---|---:|---:|
| Arrow | 42.52 | 35.87 |
| Column | 50.76 | 37.81 |
| Diamond | 33.29 | 24.85 |
| Echelon | 32.68 | 26.58 |
| Square | 30.97 | 27.16 |
| Wave | 39.99 | 48.97 |

All 12 runs acquired initial pad fixes on all five drones. No aircraft contacts, jams, timeouts or unexpected landings occurred in this set. Nine runs crossed the 40 cm warning threshold. Warning crossings alone do not fail a trial.

**Centralized Column failed one command.** Drone 1 reached its 30 cm altitude lane. The next horizontal move lacked a fresh M12 observation. At 14.71 s it accepted only the 100 cm altitude target. Tracking resumed and the routine finished, with one rejected XY request. The other 11 trials passed the command and contact checks. The same failure mode appeared in a separate staggered two-aircraft Echelon trial. A five-aircraft Square trial passed preflight. No formation waypoints or timing in the companion checkout were edited.

Reproduce from a Linux build with the companion checkout already selected. An empty profile uses Lab defaults without overwriting personal settings.

```sh
profile=$(mktemp)
printf '{}\n' > "$profile"
for mode in centralized decentralized; do
  for formation in arrow column diamond echelon square wave; do
    ./tello-sim "$formation" --headless --enhanced --profile "$profile" \
      --control "$mode" --seed 42 --cycles 1 --record
  done
done
rm "$profile"
```

Read each printed recording directory's `meta.json` and `commands.csv`. Successful script exit alone cannot establish that every command completed.

## Sensor checks

The simulator uses the body reference rather than the optical sensor as its altitude target. The 86 cm Lab target was chosen using the September hover log. Both modes now use it.

| Observation | Simulation | Physical reference |
|---|---:|---:|
| Hover mean ToF | 84.16 cm | 83.89 cm |
| Hover ToF standard deviation | 3.86 cm | 2.23 cm |
| Hover barometer standard deviation | 5.08 cm | 4.81 cm |
| Windowed pitch/roll RMS | 0.92° | 0.26° |

The 30-second simulated range statistics average five aircraft. The physical hover window contains only 18 observations of one aircraft. The spectrum comparison uses matched short windows. Both physical logs report zero horizontal SDK velocity during the initial hover. They cannot resolve actual sway. In the separate hover diagnostic, the radio dropped drone 5's successful takeoff reply, which produced a client timeout.

Against `movement_test_20260930_153308.csv`, the simulated movement script gave mean absolute errors of 2.09° in relative yaw, 3.77 cm in relative height, 5.63 cm in ToF and 1.92 percentage points in battery consumption. The raw height and yaw errors were 86.43 cm and 98.62°. The real log starts with h = 0 and ToF = 82 cm. The simulator references height to launch. The initial headings and state of charge also differ. Keep the raw fields for diagnosis. This movement recording informed turn-rate tuning.

## Confirmed issues and remaining work

- The SDK bypassed the radio for queries and changed pad detection fleet-wide. Queries and setup now share command queues. The watchdog can expire when a standalone client stops transmitting. The optional leader monitor still uses a simulated connectivity flag instead of a timed echo exchange.
- Camera debug work used the same random stream as the plant. Camera, range and wake draws are separated. The frame scheduler preserves fractional deadlines. The filter clears delayed frames on disarm. Low-altitude patch matching can use an older mapped prior, with visual and covariance checks still required.
- In a pre-fix Diamond flight, one aircraft skimmed along the floor into a parked aircraft. The old damage-only score missed the contact. Descent now reduces lift near the measured surface. A deliberate separate collision trial produced a recoverable contact without a jam. Material properties, ESC shutdown and rotor-strike thresholds still require bench measurements.
- The thrust controller now uses each configured mass. RPM determines load, current, voltage sag, heating and discharge consistently. The current model remains approximate. Validate it with time-aligned voltage, current, mass and discharge traces from each pack.
- The SDK adapter timestamps leader logs in simulated time and isolates each run's mutable leader state. The simulator invokes the checkout's planning code with an in-process transport. It does not reproduce independent computers, their OS scheduling or actual radio propagation.
- The highest-value validation data would be synchronized overhead tracking and per-drone telemetry during low-altitude entries, crossings and landings. Use separate flights for fitting and evaluation. Until then, the observed separation, pose errors and missed fixes describe this model only.
