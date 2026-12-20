# Tello Lab + Unitree Go2 EDU

[Operator and simulation guide (PDF)](docs/go2-guide.pdf) · [Performance measurements](docs/performance.md)

[![Go2 walking, an orbit around a LiDAR survey and a drone landing on the robot](docs/media/go2-preview.gif)](https://github.com/EchoPrograms/tello-drone-simulator/releases/download/go2-v1.0.0-preview.1/go2-lab.mp4)

[Full demo · 35 seconds](https://github.com/EchoPrograms/tello-drone-simulator/releases/download/go2-v1.0.0-preview.1/go2-lab.mp4) · [Camera docking · 16 seconds](https://github.com/EchoPrograms/tello-drone-simulator/releases/download/go2-v1.0.0-preview.1/docking.mp4) · [Linux x64 preview](https://github.com/EchoPrograms/tello-drone-simulator/releases/tag/go2-v1.0.0-preview.1)

Run a free-base Go2 and five Tellos in one MuJoCo scene. The demo shows **Walk** with RGB and LiDAR, switches to a saved apartment survey at 0:06, then follows the camera docking routine at 0:18.

Extract the full Linux archive to a writable location and keep the sibling folders together. From the extracted `tello-go2` directory, run one Lab window at a time. On first launch choose your trusted **drone-swarm-research** checkout. Linux needs Bubblewrap, system Python 3, X11 or XWayland, OpenGL and EGL. No physical robot is required.

```sh
./go2-lab
```

Use **Drive Go2 (Ctrl+M)** above the viewport. Use **W/S** or **↑/↓** to walk, **A/D** to strafe and **Q/E** or **←/→** to turn. Hold **Shift** for fine control. Release to stand. **End** exits driving. In the **Go2** tab choose the keyboard or gamepad, inspect the front camera and LiDAR, or select a program and press **Run demo**. Use **Fly drone (M)** to switch targets. **Space** pauses the shared clock.

![Go2 controls and sensor views in Lab](docs/go2-lab.png)

## Develop with SDK2

In the **Go2** tab, choose **Start host**. Lab starts the isolated Ubuntu container and logs in automatically. Select **Terminal** to type directly into the remote shell. Tab completes commands, the arrow keys navigate history, Ctrl+C interrupts a job and Ctrl+Shift+C/V copies or pastes. The shell stays active when you switch tabs. Use **New session** after exiting.

To connect from a second terminal in this directory, run the first line locally and the second inside Ubuntu.

```sh
ssh -F sim-runs/robot/config go2
python /lab/examples/check.py
```

Try the simulation examples in /lab/examples after checking the sensors. Use DDS domain 0 on loopback. The guest has no external network and keeps its home under sim-runs/robot/home. Save your work and choose **Go2 → Stop host** to end guest sessions. Closing Lab leaves the host running. Use `./robot/build` to rebuild the image. Use `./go2-lab --guest` to start the host before opening Lab. An already running guest connects automatically.

The official Unitree model and SDK2 message types support joint control, state feedback and a subset of Sport services. Lab supplies its own locomotion controller. Walking, jumping and the brief handstand use the twelve motors and physical contacts. Camera and LiDAR are approximate. Read the guide before adapting research code, especially the notes on odometry drift, service coverage and timing.

## Dock drone 1 by camera

[![Drone 1 settles onto the parked Go2 with its downward image at right](docs/media/docking.png)](https://github.com/EchoPrograms/tello-drone-simulator/releases/download/go2-v1.0.0-preview.1/docking.mp4)

Reset in the Laboratory with **Original** mat, **Realistic** positioning and
all five aircraft grounded. In the **Go2** tab choose **Dock 1 (camera)** and
**Run demo**. Select aircraft 1 and **Raw** to watch the downward image.

Drone 1 uses M12 to reach a survey waypoint near the default parking area.
OpenCV compares the delayed grayscale frames against a cropped reference
image of the standing simulation model. The routine requires four consistent
observations before approaching the center of the bare back. It leaves yaw
alone. At close range the whole dog no longer fits in the image. Optical
flow, estimated motion and infrared range guide the final descent.

The demo assumes a stationary Go2 facing along the mat's positive X axis
and a nominal 34.5 cm back height. It cannot search an arbitrary room or
follow a walking dog. **Estimated dock** means the landing and barometer
readings are consistent with an elevated surface. The controller cannot
verify which surface supports the drone. Inspect the landing in the viewport.
The simulation test checks physical contact independently.

## Map the furnished apartment

1. Run `./go2-lab` and choose **Go2 → Start host**. No robot or physical network is required. If the previous host is running, save your work and choose **Stop host** then **Start host** once to load the new bridge.
2. Choose **Go2 → LiDAR mapping and exploration → Load apartment**. Confirm to replace the saved room layout and reset the simulation. The apartment fits inside 14 × 10 m. A lounge with a projecting seating bay opens onto the kitchen and two offset halls. The west hall serves the bedroom and bathroom. The east hall serves the study and dining room. Reload this preset to replace an older rectangular layout.
3. Choose **Explore** for autonomous motion. For manual mapping, choose **Map**, enable **Drive Go2** with **Ctrl+M**, then return to **Mapping** to watch the map. The first scan starts a new map. **Stop** saves it. **End** interrupts UI exploration.

Mapping opens in **3D point cloud**. Drag to orbit, right-drag to pan and
scroll to zoom. **Max Z** hides high returns so you can see inside rooms.
Choose **Fit** to reset the camera or **Occupancy** for the route and pose
overlays. The cloud uses the guest’s estimated scan registration.
The interactive view samples up to 250,000 measured points. The archive
keeps all accepted returns at their original precision after registration.
Start a new survey or replay recorded scans to replace an old grid-aligned cloud.

![Furnished apartment and its registered LiDAR survey in the Mapping tab](docs/go2-mapping.png)

[![Height-colored registered returns in the 3D point cloud view](docs/media/point-cloud.png)](docs/media/point-cloud.png)

The video orbits 250,000 registered returns from a saved simulated survey. The full-screen cut enlarges the cloud widget. You can inspect an existing map with the host offline. A new survey requires the guest.

The guest uses SDK2 on loopback. To run from **Terminal**, enable LiDAR in Go2 and use one command at a time. Press **Ctrl+C** in the terminal to stop a shell-launched run.

```sh
python /lab/examples/map_rooms.py --output ~/manual-map
python /lab/examples/explore.py --seconds 150 --output ~/world-map
```

The UI reads `~/world-map/map.png` from guest storage, also available at `sim-runs/robot/home/world-map/` on the workstation. Copy results before starting another run in the same directory. The archive `world.npz` stores the individual registered 3D returns in metres (`points_xyz`), robot track (`path_xy`), scan count (`scans`) and 10 cm grid (`occupancy[y,x]`, −1 unknown, 0 free, 100 occupied). Grid indices convert to metres with `origin_xy + cell_m * [x,y]` using a NumPy array for the indices.

The guest receives SDK2 clouds and Sport estimates. Its position comes from the IMU, joint encoders and foot loads. The mapper corrects drift with KISS-ICP and a GTSAM pose graph. The guest has no floor plan, reference pose or predefined route. **Pose comparison** aligns the tracks in Lab for evaluation. **Record scans** saves inputs for offline replay. **Go2 → Stop motion** requests Stand and blocks further drive commands until released.

Explore uses reachable viewpoints, footprint clearance and a separate forward obstacle check. It can miss glass, low objects or moving obstacles and can leave rooms unexplored. Keep autonomous tests in simulation. See [mapping, offline validation and transfer limits](docs/go2-slam.md) for the SDK2 contract and a reproducible test with Unitree’s indoor recording.

## Smooth playback

**View → Viewport pacing** defaults to **Automatic**. **Power saver** limits observer refresh to at most 30 FPS and backs off under sustained load. **Fixed** uses the configured render rate. First-person video keeps its own capture schedule. Check FPS and real-time factor together in Performance.

## Local dependencies and checks

The fork uses the Linux Python 3.10 runtime under build/linux/runtime, Bubblewrap, sibling unitree_mujoco, unitree_sdk2_python and dds directories, and the workspace .venv with Cyclone DDS, pyte and wcwidth. On existing installations run `uv pip install --python ../.venv/bin/python pyte==0.8.2 wcwidth==0.2.13` once. Select the drone-swarm-research checkout when prompted. For the optional guest install Docker, Git and OpenSSH. Initial image construction needs internet access. The upstream packages below cover the aircraft only.

The Linux launchers build a local extension in `build/local` on first use when a C compiler (`cc`) and the bundled Python and NumPy headers are available. The extension accelerates rotor updates, contact bookkeeping and the downward cameras. The launchers use NumPy if compilation is unavailable. Set `GO2_PYTHON_ONLY=1` to force this fallback. No compiler is required in the Ubuntu guest.

```sh
./tools/go2-python -m unittest discover -s tests
./tools/go2-python tools/go2_bench.py --profile --render --kernels
./tools/go2-python tools/go2_validate.py
./tools/guide  # rebuild the PDF with Chromium
```

## Drone-only edition

For the standalone drone simulator and Windows builds, see [main](https://github.com/EchoPrograms/tello-drone-simulator/tree/main). The following reference covers the drone controls shared with that edition.

Fly five simulated Tello drones in MuJoCo with a downward camera, OpenCV
position tracking and formation scripts from your own drone-swarm-research checkout.

## Drone-only quick start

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

## Tello Lab workstation

A normal graphical launch opens the PySide6 workstation. Use `--classic` for
the compact GLFW controls documented further down. The two viewers share
routine layouts. Bare `--headless` retains the baseline flight model. Use
`--enhanced --headless` for the Lab hardware, environment and navigation models.
The Lab requires the new Qt runtime even if you already have version 1.1.

### Inside Tello Lab

https://github.com/user-attachments/assets/d972ef73-9b22-43c3-aef9-b91c89c5ff81

![Follow view centered on the red Tello with its processed downward camera on the right and five live aircraft readings below](docs/media/fleet.png)

| Vision | Telemetry |
| --- | --- |
| [![Five downward camera views showing raw, processed, threshold and optical flow images beside a plan view](docs/media/vision.png)](docs/media/vision.png) | [![Actual and estimated flight trails above the position error graph for all five drones](docs/media/telemetry.png)](docs/media/telemetry.png) |
| Press **V** to compare camera processing across aircraft. | Open **Telemetry** and select **Position error (m)** to compare tracking accuracy. |

To reproduce the demos, choose **Arrow**, **Centralized** and one cycle. Use **Shift+B** for the light background and enable **Actual trail** under **Overlays**.

### First flight

1. Select Column, choose Centralized or Decentralized, check Record flights
   and press Run. The checkbox takes effect on the next routine. A zero cycle
   count repeats the cruise. Only centralized Echelon accepts fleets of 2–4
   in the companion planner. Five bodies remain in the physical world.
2. Click an aircraft or Fleet row to inspect it. Double-click in the viewport
   to follow. Left-drag to orbit, right- or middle-drag to pan, and scroll to zoom.
   Shift+left-drag also pans. Follow turns smoothly with the subject. Left-drag
   to set a relative viewing angle. The camera keeps that angle, pan and zoom. In Top down, drag to pan and scroll to zoom. Home restores the
   default view. Use the view selector to switch
   to a top-down map or the selected drone's front camera. Home restores the
   camera. Reset returns the aircraft to their launch state.
3. Open Overlays to choose actual and estimated trails, the dashed commanded
   path, velocity, acceleration, a 95% horizontal uncertainty ellipse, range
   beam, downward field of view, flow, thrust, wake, radio and spacing.
   A warning means the closest body centers are less than 40 cm apart.
   Diagnostic truth is separate from the estimator. A dashed path joins
   sampled targets and does not imply the planner interpolated those segments.
4. Open Vision for five independent camera selectors and the map. Front video
   consumes shared simulated bandwidth while displayed. Detection marks
   saturated color regions using OpenCV. It does not classify objects.
   Choose Telemetry to compare aircraft. Drag the horizontal splitter to set
   the chart height. Lab remembers it separately. Only checked aircraft set
   the vertical scale. Dashed lines show a comparison flight at matching
   elapsed times. Missing samples leave gaps.
   Overlays → Identity shows aircraft numbers and underlines the selection.
   Network shows the selected aircraft's
   recent messages. Events covers the fleet. Performance shows viewer FPS,
   simulated time per wall second, processing load and camera timing.
5. Click **Record (F9)** to start a clip at any point. **Stop and save (F9)**
   ends the clip while the simulation continues. A clip spans routine changes
   until you stop it, reset, restore a snapshot or close Lab. Only simulation
   time advances the recording. An idle or paused clip can contain one frame.
6. Open **Recordings** to see saved clips under `sim-runs/flight-*`.
   Turn on **Auto-record routines** for one recording per routine. A manual
   clip already running takes precedence. **Include down cameras** saves
   airborne JPEG frames with new recordings. Front views are reconstructed
   from poses. The camera column reports whether JPEGs were saved.
7. End the flight with **Land (L)**. Double-click a recording or use **F10**
   for the latest. **Ctrl+O** opens a folder, including interrupted runs with
   complete frames. **Space** plays or pauses. Drag the timeline, step by
   frame, jump to an event or switch on **Reverse**. Playback speed is
   independent of simulation speed. Keep reviewing while switching tabs.
   Use **Recordings → Export MP4** to save a rendered view or **Back to live**
   to return. Classic recordings use `--replay DIRECTORY`.


### Flying and editing

M enters or leaves manual mode. T toggles takeoff and landing on the selected
aircraft. Use WASD to translate, Left/Right or Q/E for yaw and Up/Down for height.
In Go2 Lab, set **Aircraft → Manual speed** from 0.5 to 8 m/s. This is
a full-stick horizontal request. At higher settings the controller banks
more steeply. Motor authority, wind and drag limit actual speed. Release
the sticks to brake and hold. Flight can leave the mat. Expect drift beyond
the printed pattern and allow room to stop before walls.

Press C or select a Fleet row to switch aircraft. Release and press movement
keys again after switching or returning to the window. In manual flight,
keyboard movement takes priority over list and selector navigation. Open
menus and numeric editors retain their usual keys. Press P again to leave
placement and resume if placement paused the simulation. A GLFW
gamepad on slot one with a standard Xbox or PlayStation mapping uses the
right stick for translation and the left for height and yaw. Set sensitivity
and dead zone in Settings. P opens placement and pauses active physics.
Drag a drone to move, right-drag to rotate. The angle is in degrees.
Placement retains the launch mat limits and 40 cm clearance check.

F2 opens searchable settings. Applying a profile or room resets flight.
F3 changes positioning, F4 opens Fleet, F5 drops or restores the selected
link, F6 toggles leader monitoring and F8 cycles radio presets. B changes
the physical mat image. Shift+B toggles Environment → Light background.
This changes the surrounding floor, backdrop and map margins independently
of the interface theme. It preserves the mat, lighting and aircraft cameras.
Lab remembers this choice when you close the window.
G toggles estimates, V shows all cameras and X
cycles the inspector feed. F9 starts or saves a clip. F10 opens the latest saved recording.
F11 toggles the presentation view. Environment contains shortcut bindings.
View switches between light and dark palettes. Use Routines to discover
repository scripts, edit arguments, reorder, restore defaults or import and
export layouts. Simple literal argparse declarations generate controls.
Check generated arguments before use. Only supported offline interfaces run.
Source changes appear in Console. Restart for changes to imported modules.

### Models and profiles

The Lab saves settings and hardware in sim-runs/lab.json, UI preferences in
workspace.json and script layouts in layout.json. File imports and exports
profiles. The five defaults are illustrative, assigned by catalog color.
The Standard and TT settings apply approximate mass differences to the EDU
body. No DJI firmware is used. Motor RPM, thrust and braking, center of mass,
temperature, battery health, cycle aging, wear, wind and surface forces are
engineering approximations. Collision contacts can bend blades, crush guards
or jam motors. With Go2 enabled, contact forces and bending loads can
also fracture guards and motor arms, even on parked aircraft. Detached pieces
carry their own mass and inertia. The solver handles subsequent impacts.
Inspect Events for the part and equivalent load. Damage never blocks a
manual or scripted takeoff command. The controller still commands four
motors. A jammed rotor or missing arm produces zero thrust at that corner,
so an attempt can tip the drone over. Normal link and battery checks apply.

With all arms attached, a temporary jam clears after 0.35 s upright at rest
with rotors clear. If flipped, use P to reposition the drone, then leave
Placement. Press T in manual mode to try again. R repairs the fleet and
removes debris.

A feet-first landing within 12 degrees of upright on a nearly horizontal
static surface does not fracture parts from the support reaction. Impacts
against walls and moving bodies still count. This is a modeling choice.

The assumed guard and arm thresholds (18 and 48 N equivalent) and masses
(1.1 and 4.2 g per part) are illustrative. A spring approximation returns
30% of the estimated elastic energy at yield as opposing impulses.
The model does not resolve crack propagation or individual plastic shards.
The viewer keeps its lights, mat texture and cameras across fractures.
A short physics delay can remain when MuJoCo recompiles the changed bodies.
Run `./tools/go2-python tools/go2_impact_bench.py` to measure contact and
fracture costs separately.

Lab uses the configured mass for thrust demand and motor
RPM for current, heating and charge consumption. During descent, a valid
range below 6 cm reduces lift. Normal landing still requires sustained contact
with an upward-facing surface. A wall scrape cannot count as touchdown. Worn packs can reach
reserve earlier than the nominal fresh 7–8 minute flight.

Realistic begins in a local frame with unknown horizontal position and yaw.
An error-state filter propagates position, velocity, attitude and sensor
biases. It accepts gated pressure, multi-ray range, optical flow, M12 position
and visual yaw updates. Confidence describes the filter model. It is not a
guarantee of accuracy. Perfect uses physical navigation state. Custom uses
the editable parameters. Measured uses selected log fits. The simulator
uses contact and charge for landing and battery checks. The physics model
and inspector track damage separately from the flight controller.

Use **View → Apartment** to choose **Solid walls** (open roof), **Enclosed**
(with ceiling), or **Cutaway** (transparent walls). The setting is saved and
only affects the 3D observer. Cameras, LiDAR and collisions use the full room.

Room editor supports built-in layouts and custom metric dimensions. Select
an object type and click to add, drag to move or right-click to delete.
Edit the selected object's coordinates and size below the plan, then Update.
Additional mats reuse the same print and lack independent global IDs.
The downward view approximates objects with projected top faces and shadows.
Front cameras use MuJoCo rendering, JPEG compression, frame blending and a
delay queue. Lens, rolling shutter, lighting and infrared effects are
synthetic. Use Fast for lower resolution and reduced geometry, Fine for
full detail and shadows. Physics and OpenCV workers run separately from Qt.
Image delivery waits for the corresponding observation at its simulation
timestamp so a slower computer can reduce the real-time factor.

### Experiments and recovery

Research → Experiments runs a separate headless process. Choose the seed,
number of trials and perturbation ranges. Progress appears in Console.
Report files contain per-trial results, command failures, damaged aircraft,
airborne spacing, acquisition fraction, mapped error, reserve use and
duration. Success requires command completion without timeouts, rejections,
aircraft contact, damage or unexpected landing. Inspect separation separately.
The aircraft_contacts field counts contact onsets at the physics rate, including
guard bumps and contact with parked aircraft. The collision flag includes
these contacts and jammed rotors. The airborne minimum samples only pairs
with both motors armed at the 10 Hz recording rate. The overall minimum also
includes parked aircraft. Pack consumption averages only aircraft that flew.
Lost reply timeouts are a subset of all timeouts. A command can execute even
if the acknowledgment never arrives. Confidence intervals use Wilson intervals for binary
outcomes and approximate normal intervals for other means. Use independent
trials and sufficient samples before interpreting rates.

    ./tello-sim column --headless --enhanced --control centralized --record
    ./tello-sim column --headless --randomize --trials 10 --seed 42 --offset-cm 5 --angle-deg 10 --min-health .75 --variation .03
    ./tello-sim column --headless --profile sim-runs/lab.json --trace sim-runs/FLIGHT/channel.csv

Each Lab recording adds profile.json, metrics.csv, instruments.jsonl,
channel.csv and a Git revision manifest with Python source hashes. A trace
reuses delays and drops by drone and packet type in sequence, then falls
back to the selected channel. Watch and run regression repeats the configured
batch when Python files or HEAD change while Lab is open. Review changes
before enabling this on a trusted checkout. Subsequent reports include
regression.json for consecutive batches in this session. Compare reports
also accepts two existing report.json files.

Fit selected aircraft reads a physical telemetry CSV with t_s, bat, h, yaw,
vgx and vgy. It estimates signed turn rates, capacity if enough battery was
consumed and response delay when response_ms is available. Acceleration,
braking, climb, descent and low-speed drift are diagnostics. They do not
identify every motor, lens or environment parameter. Open a new simulated
recording and choose Validate with held-out CSV to compare another flight.
Use matching maneuvers. A log hash check prevents reuse of the fitting file.

Ctrl+S writes a local flight snapshot including MuJoCo integration state,
sensor history, estimator covariance, random generators and queued messages.
Restore from File while idle with the same profile. This continues physical
state and outstanding commands. The external Python call stack, live client
connections and video encoder are outside the snapshot. Interrupted recorded
runs retain flushed data. Open the directory with Ctrl+O to read complete
frames. Save snapshots separately before long experiments.

### Local integrations

Enable Read-only web dashboard or Loopback SDK from Research. On Linux run
the following from the extracted Linux folder in another terminal to relay
the selected services across Bubblewrap's network namespace. Omit --sdk
for a read-only relay. Windows uses loopback directly.

    runtime/bin/python3.10 src/lab_bridge.py --sdk

Open http://127.0.0.1:18760 for the fleet or /state for JSON. Local programs
can send commands to UDP 127.0.0.1 ports 18889–18893 in aircraft order when
the SDK is enabled. Supported commands include command, battery?, height?,
mon, moff, mdirection 0, takeoff, land, cw, ccw, axis moves and go x y z speed m12.
Commands and replies including queries go through each aircraft's simulated
radio queue. Standalone SDK and Experiment clients must supply their own
keepalive traffic. During a long hover, send a command such as battery? to
each airborne aircraft every few simulated seconds. The default watchdog
starts descent after 10 simulated seconds without a received command.
The formation scripts manage their own keepalives. Pad detection is per
aircraft. Sending takeoff twice while flying returns error airborne.
This is a subset of the SDK. It does not emulate discovery, Wi-Fi association
or hardware video sockets. Use trusted local clients only.

For Python experiments with the packaged dependencies set TELLO_REPO and
add src to PYTHONPATH. Import Experiment from lab_interfaces. Call
experiment.send(1, "takeoff"), experiment.step(0.2) and
experiment.send(1, "land") on an Experiment instance. Use only simulation
inputs. Under a separately sourced ROS 2 installation, run
`python3 src/lab_ros.py` to publish the read-only JSON feed in std_msgs/String
on /tello_lab/fleet and /tello_lab/drone_1 through drone_5. Research can
also export a ROS 2 bag from a Lab recording without a ROS installation.

## Classic viewer reference

The controls and baseline measurements below describe `./tello-sim --classic`.
Use that flag with the graphical examples to follow them exactly.

## Examples

- `./tello-sim --repo /path/to/drone-swarm-research --headless column` configures the first run without a window.
- `./tello-sim diamond` opens MuJoCo for one cruise loop and landing.
- `./tello-sim wave --cycles 0` repeats until the viewer closes or the simulated low-battery landing.
- `./tello-sim --headless --enhanced --hover-check --seed 42` runs a 30-second Lab hover and compares pitch/roll and horizontal speed spectra against the two September 2026 CSVs when present. Each comparison uses the corresponding short hover window, a common sample grid and a Hann window. A strongest bin alone does not demonstrate a periodic oscillation. Constant SDK velocities cannot resolve drift.

Lab applies delayed camera fixes to an exposure-time estimate and propagates
the correction through the filter. Optical flow covers the interval between
frames. Airflow includes shared drafts and spatially varying gusts.
Under Lab settings → Aircraft, Position gain converts horizontal position
error to requested speed and Velocity gain converts speed error to requested
acceleration. Both use inverse seconds. Defaults vary by aircraft and are
illustrative tuning values, not measurements from DJI.
- `./tello-sim square --headless --cycles 3 --seed 42` runs without wall-clock waits.

## Try the downward camera

Run `./tello-sim` without arguments. The simulator runs without ROS or a web server. Press **M**, then **T** to take off with
drone 1. Press **V** to see the downward feed. Use **X** for Raw or Both,
then move with **WASD** and turn with **Left/Right** or **Q/E** to see motion blur. Press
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
Left/Right or Q/E turn, and the up/down arrows control altitude. The arrow over the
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
Their CSVs go to `sim-runs/sim-*.csv` in this directory. Temperature fields are blank. Acceleration comes from the simulated IMU. Other aircraft hold position if airborne or remain grounded.
For batch runs use `./tello-sim movement_test --headless` or
`./tello-sim hover_test --headless`.

Choices come from the selected planner. On Linux the launcher uses Bubblewrap with
a private network namespace and a read-only checkout. Windows has no OS sandbox. No SDK hardware
transport, device discovery, packet capture or physical aircraft are involved.
The Go2 dashboard and its ROS graph are independent of this lab.

## Continuous crash test

Select **Crash test (K)** under Routines and click Run, or press **K**.
All five drones take off and independently chase random points over the mat
at the same altitude. They request full horizontal speed (8 m/s). Acceleration,
turns, radio delay and tracking error affect actual speeds and paths. The
mat sets the target area. Drones can overshoot its edges.

The test ignores the cycle count and continues after collisions. After a
tumble, the routine retries takeoff after two simulated seconds, even if
an arm is missing. Damage and debris persist. A depleted battery, lost
link or emergency motor cut can keep a drone on the ground. The routine
stays active even when all drones are down.

Use **Space** to pause, **Land** to stop, or **R** to reset and repair.
The local routine lives in `tello_collision.py`. In headless mode use
`./tello-sim collision-demo --headless` and press Ctrl+C to stop.

The same contact logic applies to other flights. Each physics step checks
solver impulses between an active rotor disk and another aircraft. Weak
contact temporarily reduces thrust. A strong strike or sustained rubbing
jams the affected rotor. Uneven motor thrust and impact forces drive the
tumble. The controller disarms if estimated tilt exceeds about 65° or
the roll or pitch gyro exceeds 12 rad/s for 0.10 s continuously. This
check applies to every aircraft, including intact ones. A new takeoff
starts a fresh observation period. These are simulator assumptions.

The collision model approximates spinning blades with swept disks. Guard
flex, individual blade fracture and ESC behavior are not measured. Strike
thresholds and tumble detection settings are simulation estimates. A near miss, a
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
| F8 | Cycle clean, normal and busy radio conditions. |
| F9 | Toggle recording for subsequent routines. |
| F10 | Replay the most recent recording after landing. |
| L | Request a controlled landing for the fleet. |
| R | Restore the X with fresh batteries, intact rotors and live links. |

Try a continuous Column flight. Open F4, choose a drone with C, then
press F5. The selected drone starts descending 10 simulated seconds after
its last received command. The SDK keepalive checks every 2 seconds and
skips drones commanded within 5 seconds or held during launch. A missing
visual fix alone leaves the command timer unchanged. Changing the mat can
still cause drift. Each aircraft has its own command queue. A 12-second reply
deadline lets the queue advance when a reply is lost. Late acknowledgments
cannot complete a newer request. Keepalives bypass this queue but share the
radio link. The panel shows separate ages for commands and telemetry.

Each drone consumes power according to motor load, with ±4% capacity variation.
An equivalent-cell battery model estimates immediate voltage sag under load
and slower recovery. Voltage limits available motor thrust.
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
let you demonstrate drift without M12 markers. New pad moves require a fix
within 0.5 seconds. Otherwise the drone replies `error no M12`. In Lab,
with detection enabled and a positive altitude, only the altitude request
takes effect. This follows the companion SDK's straight_from_pad docstring.
The radio log records the partial move as height only. The rejected XY
request is never silently retried. A previous target can remain active
after the client stops waiting. Loss of a visual
fix alone does not trigger a landing. L requests landing and R resets.

Hotkeys apply immediately. Save in Settings for the next launch. The CLI accepts
`--position realistic`, `--position perfect` and `--down-hfov 70`.
Use M and T for a single manual takeoff, then V and G. The classic model
targets 1 m in Realistic and 84 cm in Perfect. Lab uses an 86 cm body
reference in both modes, based on the roughly 84 cm range in the local
hover recording and the sensor mounting offset.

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

Each aircraft has its own tracker. MuJoCo renders the full scene from its
downward camera, including opaque walls, the Go2, other drones and debris.
The renderer converts RGB to grayscale before exposure and sensor effects.
The raw preview and OpenCV share the same frame. Shutter blur approximates
camera motion at floor depth. Independently moving objects are rendered at
one instant per frame. Headless runs also require an OpenGL context for
active cameras. Linux uses EGL by default for the sensor worker.

![Grayscale downward camera looking at the Go2 from 1.25 m](docs/down-camera-go2.png)

The tracker receives grayscale pixels, measured altitude and
estimated attitude. It projects dot centroids onto the ground, votes for
translations against the reference map, then fits correspondences with RANSAC.
M12 indicates a map fix. Flow indicates Lucas–Kanade motion updates and IMU
indicates inertial prediction between usable observations. The filter also uses
noisy range, barometer and gravity-compensated acceleration. In Realistic mode every aircraft begins
with unknown map position and heading, including after manual placement.
The estimate starts in a local frame. During ascent the tracker searches
over rotations and translations and requires two consistent fits to
the printed pattern. It transforms the active hover target with the pose.
Ghosts stay hidden until acquisition. At low altitude a rectified image
patch can refine a recent fix. Perfect mode reads the physical pose directly.

The [Ryze manual](https://dl-cdn.ryzerobotics.com/downloads/Tello/20180212/Tello%20User%20Manual%20v1.0_EN_2.12.pdf#page=7)
describes the underside camera and infrared module. The [SDK guide](https://dl.djicdn.com/downloads/RoboMaster%20TT/Tello_SDK_3.0_User_Guide_en.pdf#page=9)
distinguishes ToF, relative height and barometer readings. The simulator casts
a downward range ray at 20 Hz. It can hit another aircraft. Large deviations
from the barometer are rejected for altitude correction. The camera projects
nearby hulls, arms, guards and spinning rotor disks. The controller integrates
gyro readings and uses gravity to correct tilt when nearly stationary.
Relative moves follow estimated heading. SDK yaw increases clockwise.
Manual yaw is approximate. Touchdown, battery reserve and
link availability still use simulator state directly.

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

## Record, replay and compare

Run these examples in the extracted Linux directory. For Windows use
`.\TelloSimulator.exe` in place of `./tello-sim`.

    ./tello-sim column --position realistic --record
    ./tello-sim --replay flight-REPLACE_WITH_RUN_ID
    ./tello-sim column --headless --network busy --seed 42 --trials 5
    ./tello-sim movement_test --headless --compare movement_test_20260930_153308.csv

Press **F9** before the routine. REC marks an active recording. After landing,
**F10** plays the last recorded segment. Space pauses, S changes speed and
L stops playback. Supply a folder name under sim-runs or an absolute path
to replay older flights. Playback uses 10 Hz pose snapshots with a matching
drone catalog. It does not rerun physics, reissue commands or store video.

| File | Contents |
| --- | --- |
| meta.json | Seed, control mode, optics, duration, minimum gap, rejections, timeouts and damage |
| commands.csv | Simulated time, drone, request ID, dispatch, responses, losses, landing events and M12 acquisition |
| positions.csv | True and estimated XYZ in metres, yaw in degrees, voltage and lock flags. Unknown map coordinates and errors are blank. |
| drone-1.csv through drone-5.csv | Delivered telemetry in the hover and movement log format |
| physical.csv | Companion physical CSV columns with simulated seconds, example addresses and synthetic payloads |
| frames.jsonl | Replay snapshots including poses, ghost state, battery, controls and damage |

**Trials** use consecutive seeds and fresh physics. Each batch contains
individual recordings and summary.jsonl. Seeds affect the planner, wind,
hardware, sensor noise and communication timing. Check rejected commands
and timeouts before interpreting completion as success.

**Comparison** accepts a hover or movement CSV relative to the companion
checkout or an absolute path. Choose a slot with `--compare-drone 1`.
The first physical sample aligns to the first acknowledged takeoff or to
the recording start if unavailable. The nearest sample within 250 ms is
used over the overlapping interval. comparison.csv pairs measurements and
metrics.json reports mean absolute and root mean square errors. Relative
yaw removes initial heading offsets. Relative height and battery use
compare changes from the first paired sample while preserving raw errors. The movement log informed the scripted
yaw rates, so this comparison is not independent validation.

**Network profiles** simulate messages in-process without opening sockets.
Base one-way delay is 35–55 ms for clean, 35–95 ms for normal and 60–240 ms
for busy. Independent packet loss is 0%, 0.1% and 3.5% respectively.
Shared backlog adds delay. Congestion bursts can delay, drop or reorder
messages. The profile values are assumptions. F8 changes the profile live.
