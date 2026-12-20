# Building the simulator

Both x86-64 targets build on a Linux x86-64 host. For Windows development,
use WSL2 with a Linux checkout or cross-compile from Linux. Run commands
at the repository root. Builds download CPython and the pinned binary
packages in requirements.txt using uv. No drone repository is needed to build.

The demo MP4s use Git LFS. Install Git LFS before cloning, or run
`git lfs install --local` and `git lfs pull` in an existing checkout.
The portable archives include the videos and need no Git LFS installation.

## Lab runtime

Build both runtimes from scratch when upgrading from v1.1.0. The new desktop
requires PySide6 Essentials and the export tools require rosbags. Linux
targets glibc 2.34 or newer. Install Qt platform dependencies for X11
or Wayland. Ubuntu X11 users may need libxcb-cursor0 and libxkbcommon-x11-0.
Use --reuse-runtime only when the runtime already contains the pinned packages.

## Linux

Install Bash, uv, librsvg (rsvg-convert), GNU tar, gzip and coreutils.
On Ubuntu with uv installed, run

    sudo apt install librsvg2-bin tar gzip bubblewrap
    tools/build.sh linux
    ./build/linux/tello-sim

The script installs the launcher from tools/tello-sim into build/linux/.
The output archive is build/tello-simulator-linux-x64.tar.gz. The viewer needs an
X11 or XWayland session, OpenGL and permission to create user namespaces.

## Windows

Install Bash, uv, librsvg, Clang, LLVM (llvm-dlltool), LLD and zip.
On Ubuntu or Ubuntu under WSL2 with uv installed, run

    sudo apt install librsvg2-bin clang llvm lld zip
    tools/build.sh windows

If your distribution versions LLVM commands, add its bin directory to PATH
first, for example with `export PATH="$(llvm-config --bindir):$PATH"`.
Copy build/tello-simulator-windows-x64.zip to Windows and extract it.
Run TelloSimulator.exe from the extracted directory. The launcher uses
the bundled Windows Python. Keep runtime, src and assets alongside it.

## Development

Run `tools/build.sh` to produce both archives and build/SHA256SUMS.
For source-only changes after a full build, use
`tools/build.sh linux --reuse-runtime` or `tools/build.sh windows --reuse-runtime`.
Rebuild without that flag after changing dependencies. The script replaces
the generated runtime and application files. Keep your edits in src and assets.

To run tests after building Linux, set TELLO_REPO to a trusted checkout.

    export TELLO_REPO=/path/to/drone-swarm-research
    PYTHONPATH=src build/linux/runtime/bin/python3.10 -B -m unittest discover -s tests
    ./build/linux/tello-sim --repo "$TELLO_REPO" --headless --position perfect column

For release verification run `(cd build && sha256sum -c SHA256SUMS)`.

## Acceleration and benchmarks

The builder includes a CPython extension for the motors, contact processing
and camera pixels when it finds a C compiler. Install `cc` for Linux builds
and put `zig` on PATH for Windows cross-compilation (tested with Zig 0.13.0).
On a Linux build host without Zig you can install a local copy with

    uv pip install --target build/linux/zig-tools ziglang==0.13.0
    export PATH="$PWD/build/linux/zig-tools/ziglang:$PATH"

Run `tools/build.sh --reuse-runtime` after adding the compilers if both
runtimes are already installed. Without the corresponding compiler the
builder packages the NumPy implementation. End users need no compiler.
Set `TELLO_PYTHON_ONLY=1` to force the portable path for comparison.

For Linux tests with the packaged extension, use a trusted TELLO_REPO
and the bundled runtime. The render and UI probes need a graphical session.

    export PYTHONPATH=build/linux/src:tests
    python_lab=build/linux/runtime/bin/python3.10
    "$python_lab" -B -m unittest discover -s tests
    "$python_lab" -B tools/lab_bench.py --render --kernels
    "$python_lab" -B tools/lab_impact_bench.py
    "$python_lab" -B tools/lab_workloads.py --verify
    TELLO_PYTHON_ONLY=1 "$python_lab" -B tools/lab_workloads.py --verify
    "$python_lab" -B tools/lab_ui_bench.py --airborne --automatic

Compare the swarm and replay digests on the same machine and runtime.
The swarm digest includes each physics step, estimated state, battery,
motor speeds and downward camera pixels. The UI probe runs an Arrow
flight in a temporary profile and measures delivered and painted frames.

## Release verification

After building, run both flight modes and replay one of the printed
recording folders. From the source directory on Linux use

    ./build/linux/tello-sim --repo "$TELLO_REPO" column --position realistic --headless --record
    ./build/linux/tello-sim column --position realistic --control decentralized --headless --record
    ./build/linux/tello-sim --headless --replay flight-REPLACE_WITH_RUN_ID

On Windows run these commands in PowerShell.

    .\build\windows\TelloSimulator.exe --repo "C:\path\to\drone-swarm-research" --headless column --record
    .\build\windows\TelloSimulator.exe --headless --replay flight-REPLACE_WITH_RUN_ID

Attach the two archives and build/SHA256SUMS to the corresponding release.
Keep local settings, recordings and companion files out of the archives.
