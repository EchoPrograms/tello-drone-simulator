# Simulator builds

Run `./linux/tello-sim` or `windows\TelloSimulator.exe` from this build directory.
For another computer, extract the full x64 archive for its platform.

The [build instructions](../BUILD.md) generate both platform directories,
the archives and [SHA256SUMS](SHA256SUMS). Use `sha256sum -c SHA256SUMS`
on Linux or `Get-FileHash` in PowerShell to verify local archives.

Published [GitHub releases](https://github.com/EchoPrograms/tello-drone-simulator/releases)
include their own checksums. Use [v1.1.0](https://github.com/EchoPrograms/tello-drone-simulator/releases/tag/v1.1.0) for the updated catalog, visual pose acquisition and recording tools.
