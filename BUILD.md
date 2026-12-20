# Go2 Linux preview

The Go2 release has its own launcher and packaging path. To use the prebuilt preview, extract the complete archive and run `./tello-go2/go2-lab` from the extracted root. The optional Docker host is built separately on first use.

To reproduce the archive from a working Linux x64 SDK workspace, use the sibling directories and packages described in [README.md](README.md). Check out Unitree MuJoCo at `1eb6642e`, Unitree SDK2 Python at `814556d1` and Cyclone DDS at `abb064e3`. Install the DDS libraries under `../dds`. Use the bundled CPython 3.10 runtime under `build/linux/runtime`, Git LFS media, a C compiler and a sibling `../.venv` with cyclonedds 0.10.2, pyte 0.8.2 and wcwidth 0.2.13. Run from a clean checkout.

```sh
./tools/go2-python -m unittest discover -s tests
./tools/package-go2
```

The archive and checksum are written under `build/`. The package includes the Go2 model, SDK2 Python, DDS runtime, Lab runtime, host build scripts and their license files. It excludes local sessions, maps, SSH keys, the Docker image and the separate drone research checkout.

## Drone-only build reference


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
