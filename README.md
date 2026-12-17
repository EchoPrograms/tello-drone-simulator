# Tello Simulator

Fly five simulated Tello drones in MuJoCo with a downward camera, OpenCV
position tracking and formation scripts from your own drone-swarm-research checkout.

## Quick start

From a local build, start `./build/linux/tello-sim` or `build\windows\TelloSimulator.exe`.
If you have an archive, extract it to a writable folder first. Python is included.
Commands below run inside the platform folder. Build from source for changes
newer than the [published releases](https://github.com/EchoPrograms/tello-drone-simulator/releases).

- **Linux** requires Bubblewrap (Ubuntu package `bubblewrap`), X11 or XWayland and OpenGL. Run `./tello-sim` in the extracted folder.
- **Windows** requires an OpenGL graphics driver. Open `TelloSimulator.exe`. In PowerShell use `.\TelloSimulator.exe` in place of `./tello-sim` in the examples.

On first launch select the root of a trusted **drone-swarm-research** checkout
containing main.py and data/drone_catalog.json. This separate repository is
required. The simulator loads Python code from it. Use `--choose-repo` to
change folders or `--repo PATH` to set it on the command line.
The selection is saved in `$XDG_CONFIG_HOME/tello-simulator/repository.json`
(default under `~/.config`) or `%APPDATA%\tello-simulator\repository.json`.
Layouts and logs stay in sim-runs beside the launcher.

See [BUILD.md](BUILD.md) for Linux and Windows builds and tests.

## Examples

- `./tello-sim --repo /path/to/drone-swarm-research --headless column` configures the first run without a window.
- `./tello-sim diamond` opens MuJoCo for one cruise loop and landing.
- `./tello-sim wave --cycles 0` repeats until the viewer closes or the simulated low-battery landing.
- `./tello-sim --headless --hover-check --seed 42` compares 30 seconds of hover against the local CSVs.
- `./tello-sim square --headless --cycles 3 --seed 42` runs without wall-clock waits.

## Try the downward camera

Run `./tello-sim` without arguments. The simulator runs without ROS or a web server. Press **M**, then **T** to take off with
drone 1. Press **V** to see the downward feed. Use **X** for Raw or Both,
then move with **WASD** and turn with **Q/E** to see motion blur. Press
**L** to land. For an automatic flight use `./tello-sim column --camera-fps 10`
and press **V**. Use **C** to switch cameras. Keep simulation speed at 1×
when comparing with real-time footage.

### Camera and light settings

Press **F2** and choose **Save layout** or **Ctrl+S** to apply and persist
settings in `sim-runs/layout.json`. These controls affect the downward
camera frames before OpenCV, including the images used for localization.
The viewer and cameras share the cast window pattern and overhead pools.
The viewer uses MuJoCo lights and shadows. The sensor uses approximate
illumination, a broad ceiling reflection and a soft window highlight.

| Setting | Default | Adjustment |
| --- | --- | --- |
| Camera FPS | 10 | 5–30 frames per simulated second. The controller stays at 100 Hz. |
| Overhead % | 90 | 0–150. Set to zero to turn off the overhead lights. |
| Window % | 75 | 0–150. Set to zero to turn off the angled window light. |
| Glare % | 12 | 0–60. Set to zero to remove the extra highlights. |
| Blur ms | 18 | 0–40 ms of motion integration, capped at one frame. Zero disables motion blur. |
| Auto exposure | On | Each camera adjusts gain independently as brightness changes. |
| Exposure % | 100 | 25–250. Adjusts automatic gain or sets fixed gain when auto is off. |

Use `./tello-sim --camera-fps 8` for a slower feed or `--camera-fps 20`
to match the earlier detection cadence. These settings are estimates for
simulation. The 10 FPS default does not claim to reproduce a measured
hardware frame rate. The FPS override lasts for this launch unless saved.

## Manual flight

Launch `./tello-sim` with no mode selected. Use `--manual` to explicitly open the paused placement editor.
P enters or leaves placement. Left-click a drone to select it, drag to
move, or right-drag horizontally to rotate. Placement is constrained to
the pad and requires 40 cm horizontal spacing. Tab cycles aircraft.

M or the Manual flight button toggles piloting. Switching it off leaves
airborne drones holding their positions. T toggles takeoff or
landing for the selected aircraft. W/S fly forward/back, A/D strafe,
Q/E turn, and the up/down arrows control altitude. The arrow over the
selected drone shows its heading. Other airborne aircraft hold position.
L lands the fleet. R resets to the inward-facing X. Use the sidebar
speed control in manual mode because S flies backwards.

## Window controls

Click Mat or press B to cycle through Original (default), Slate, and Grid.
The selection survives resets for the current session and
changes the pattern visible to the downward cameras. Use Original for M12 tracking.

Click a sidebar entry or use 1–6 for formations, 7 for hover_test.py,
8 for movement_test.py and 9 for the simulator's hover comparison.
Selecting a routine keeps the aircraft, motion, simulation time and battery charge.
Landed drones launch from their last positions.
R or Reset to X clears the selection and restores the idle X with fresh
batteries while keeping the current camera view.
Space pauses, L lands, outside manual mode S cycles 1×/2×/4× and Home resets the
camera. Press F or click Close-up to follow each aircraft in catalog order.
Use U to toggle the underside view and hide the floor while inspecting the model.
Shell colors come from the selected `data/drone_catalog.json`. The guards and
blades are visual details; collisions use simplified geometry. Drag to orbit, right-drag to pan and scroll to zoom. The Cruise
button switches formation repeats between one cycle and continuous.
After landing, the window stays open for another selection.

Single-aircraft tests run the selected scripts' main functions with an
in-process flight adapter, a simulated clock and no hardware prompts.
Their CSVs go to `sim-runs/sim-*.csv` in this directory. Temperature and
raw acceleration fields are blank. Other aircraft hold position if airborne or remain grounded.
For batch runs use `./tello-sim movement_test --headless` or
`./tello-sim hover_test --headless`.

Choices come from the selected planner. On Linux the launcher uses Bubblewrap with
a private network namespace and a read-only checkout. Windows has no OS sandbox. No SDK hardware
transport, device discovery, packet capture or physical aircraft are involved.
The Go2 dashboard and its ROS graph are independent of this lab.

## Rotor strikes and collision demo

Press **K** or click **Collision demo**. For the standard starting positions
use R first. In a fresh session only drones 1 and 3 take off. They cross on
offset paths at 1.05 m, reversing for up to three passes if they miss.
Use Space to pause or F to follow a drone. K runs only in the simulator.
The local routine lives in `tello_collision.py`. You can also select
Simulator collision demo in F2 or use `./tello-sim collision-demo --headless`.

The same contact logic applies to other flights. Each physics step checks
solver impulses between an active rotor disk and another aircraft. Weak
contact temporarily reduces thrust. A strong strike or sustained rubbing
jams the affected rotor. Uneven motor thrust and impact forces drive the
tumble. The remaining motors on that aircraft disarm after 0.24 s.
The viewer identifies damaged aircraft. Press R to reset and repair.

The collision model approximates spinning blades with swept disks. Guard
flex, individual blade fracture and ESC behavior are not measured. Strike
thresholds and cutoff delay are simulation estimates. A near miss, a
recoverable bump and a crash are all possible. This example never invokes
the selected repository's flight scripts or a physical drone.

## Flight launcher

Press F2 to add, duplicate, rename, reorder or remove sidebar commands.
Choose a repository file and enter its arguments. The preview shows the
effective command. Save layout (Ctrl+S) applies changes and persists them
in `sim-runs/layout.json`. Export writes a JSON copy in `sim-runs/`.
Import and Defaults preview changes until saved. Layouts store paths
relative to the selected checkout and arguments, without copying Python.
Page Down cycles groups of nine entries. Number keys run a visible preset.

| File | Arguments |
| --- | --- |
| main.py | `--formation column --control centralized` |
| main.py | `--formation column --control decentralized` |
| hover_test.py | `--ip 192.168.0.102` selects the second simulated aircraft |
| movement_test.py | Leave empty |
| Simulator hover check | Built-in diagnostic without arguments |

The offline adapter runs the repo's main flight logic with simulated time
and battery handling. It disables hardware, capture and network operations.
Use `--formation`, `--control` and `--label benign` with the following optional flight arguments.

| F2 arguments for main.py | Behavior |
| --- | --- |
| `--formation column --preflight` | Check five simulated links and battery readings with the checkout's preflight evaluator. Its current minimum is 20%. |
| `--formation diamond --staggered-takeoff` | Launch individually in the checkout's order. |
| `--formation arrow --simultaneous-takeoff` | Lift together, the current default. |
| `--formation square --control centralized --scatter-first` | Include the optional initial scatter and leveling. |
| `--formation echelon --control centralized --fleet-size 2` | Select the first two catalog slots, including for leader selection. Centralized Echelon supports 2–5. |
| `--formation line_hold --control centralized` | Hold a static line. Select continuous for an indefinite hold. |

For the command line, supply the formation as a positional name, e.g.
`./tello-sim column --control decentralized --preflight`.
The flight-summary webhook and capture/export hooks are disabled.

Omitting --control uses the launcher selection. The two bench tests use
simulated DJITelloPy. On Linux only, Browse requires /usr/bin/python and can also select a standalone repo Python file
that uses the offline worker's takeoff, sleep, go, land or run helpers.
That worker receives its arguments in sys.argv, with the standard library,
no network and no access to other repo files. It cannot run arbitrary
hardware SDK programs unchanged.

## Formation control

The simulator reads the companion formation code at launch. Restart it after
updating that checkout. With revision `2eb080b` the drones enter their slots
directly in separate altitude lanes. Decentralized entry converges and then
aligns. Both Column modes sweep sideways across the mat. The shorter
30 cm lane uses inertial velocity to predict optical flow between camera frames.
Actual position is available to the controller in Perfect mode only.

Use `./tello-sim column --control decentralized --headless` or
`--control centralized` to override the saved choice for a run. Finite
centralized cycles invoke the repo's noncontinuous method once per cycle.
For the launcher’s continuous behavior, select continuous before starting.
Simulated spacing can drop below 40 cm in either mode. The viewer reports
the minimum observed gap. The simulator does not certify real flight paths.

The initial X comes from `LAUNCH_SPOTS` in the selected formation module.
For the updated catalog, slots 1–4 face inward from the corners at ±120 cm.
Slot 5 (Yellow-new) starts in the center. The 3 m mat uses a 4096-pixel
texture rendered from `assets/tello-pad.svg` at build time.
The simulator interprets pad coordinates in centimetres and speeds in
centimetres per second. The nominal mass is 87 g and propeller diameter is 76.2 mm.
The controller runs at 100 Hz. It uses filtered velocity and position for
arrival checks. MuJoCo contacts stop individual motors on landing.
Command delays, motor variation and lag, gyro drift, drag, gusts, rotor wake
and ground effect are approximate.

## Safety and battery

Click **Safety** or press **F4** to see each aircraft's charge, flight state,
link, last received command or landing reason, and command age in simulated
seconds. The following keys work while the panel is open.

| Key | Effect |
| --- | --- |
| C | Move the selection marker to the next camera and radio. |
| F5 | Disconnect or reconnect the selected simulated radio. |
| F6 | Toggle the centralized leader monitor. It starts off. On leader loss reachable followers land and the leader relies on its local watchdog. |
| F7 | Cut motor power immediately on the selected simulated drone. |
| L | Request a controlled landing for the fleet. |
| R | Restore the X with fresh batteries, intact rotors and live links. |

Try a continuous Column flight. Open F4, choose a drone with C, then
press F5. The selected drone starts descending 10 simulated seconds after
its last received command. The SDK keepalive checks every 2 seconds and
skips drones commanded within 5 seconds or held during launch. A missing
visual fix alone leaves the command timer unchanged. Changing the mat can
still cause drift. Pad moves have a simulated 35–110 ms delivery delay.
The status messages model local command receipt and completion.

Each drone consumes power according to motor load, with ±4% capacity variation.
Nominal hover reaches the 12% automatic landing reserve in about 7½ minutes.
The reserve and watchdog timing are simulator assumptions. Other drones can
continue after an individual low-battery landing. A finite routine also lands
the fleet when it completes. Use continuous flight to observe the full discharge.
This simulator approximates onboard behavior and does not run DJI firmware.

## Position and camera debugging

| Control | Effect |
| --- | --- |
| F2 | Save camera, lighting, positioning and overlay settings |
| F3 | Switch between Realistic (default) and Perfect position and velocity |
| G | Overlay translucent cyan aircraft at the estimated positions |
| V | Show the selected downward image with dot detections, matched count, estimated XYZ in cm, and 3D error |
| C | Cycle through the five downward cameras |
| X | Cycle through Both, Raw, Processed, Threshold and Flow |

Both shows the same frame before and after detection. Green crosses mark
matched dots and orange rings mark unused detections. Threshold shows the
binary mask. Flow shows tracked pixel motion between frames.

Changing the mat changes the camera input. In Realistic mode, Slate and Grid
let you demonstrate drift without M12 markers. The controller keeps trying
to reach the current waypoint without a position timeout. The status line
shows time spent waiting. L lands, R resets, and a different routine can
interrupt the wait. The low-battery landing remains active.

Hotkeys apply immediately. Save in Settings for the next launch. The CLI accepts
`--position realistic`, `--position perfect` and `--down-hfov 70`.
Use M and T for a single manual takeoff, then V and G. Realistic takeoff targets
1 m to acquire the map. Perfect keeps the former 84 cm takeoff. Both retain
the same motor and contact dynamics.

The [Tello EDU specifications](https://www.ryzerobotics.com/tello-edu/specs)
list 720p30 video and 82.6° FOV. The front camera model uses 1280×720 and
assumes a diagonal FOV. There is no video encoder or electronic stabilization
model. The [downward stream](https://djitellopy.readthedocs.io/en/latest/tello/)
is 320×240 monochrome. The downward lens is fixed to the body, facing straight
down when level. Its 70° horizontal FOV and mounting offset are estimates.
The [flight map guide](https://dl.djicdn.com/downloads/RoboMaster+TT/RoboMaster_TT_Mission_Pad_and_Flight_Map_User_Guide_en.pdf)
gives 20 Hz for downward-only detection, 0.9–2 m height and 2.8 m square
effective range. The simulator attempts a map fix outside that height band
when at least seven dots are visible. It checks their geometric agreement
with the map independently of the previous XY estimate. If the fit fails,
optical flow can still estimate movement without correcting absolute drift.

Each aircraft has its own tracker. OpenCV renders a pinhole view of the same
SVG artwork through the MuJoCo camera transform with approximate occlusion,
blur and pixel noise. This fast planar renderer omits detailed shadows and
reflections. The tracker receives grayscale pixels, measured altitude and
estimated attitude. It projects dot centroids onto the ground, votes for
translations against the reference map, then fits correspondences with RANSAC.
M12 indicates a map fix. Flow indicates Lucas–Kanade motion updates and IMU
indicates inertial prediction between usable observations. The filter also uses
noisy range, barometer and gravity-compensated acceleration. The configured
launch or placement pose initializes the estimate. Perfect uses simulator
coordinates directly. The ghost and error display do not feed back into control.

This is a simulator implementation using the reconstructed mat. It is not
calibrated against DJI firmware or real camera images. Run
`PYTHONPATH=src build/linux/runtime/bin/python3.10 -B tests/test_tello_vision.py` to measure moving on-mat tracking
against simulation truth.

The range and barometer noise were tuned against the stationary portions
of two September 30, 2026 logs (hover before 9 s, movement before 5.6 s).
Both are short recordings of one payload-equipped aircraft. The hover
check reports population standard deviations at 2 Hz and averages
individual simulated deviations across five drones. The recorded sensors
cannot establish ground-truth XYZ drift. These comparisons are in-sample,
not independent validation. The mass model does not include a payload.

Reported
minimum separation samples 3D center distances at 100 Hz. A warning flags
violations of the planner's slot-spacing threshold. This is a simulation
diagnostic, not a certification of flight safety.
