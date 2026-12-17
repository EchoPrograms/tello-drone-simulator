# Tello Simulator v1.0.0

Download and extract one complete archive into a writable folder.

| Platform | Download | Launch |
| --- | --- | --- |
| Linux x64 | [tar.gz](https://github.com/EchoPrograms/tello-drone-simulator/releases/download/v1.0.0/tello-simulator-linux-x64.tar.gz) | `./tello-sim` with Bubblewrap installed |
| Windows x64 | [zip](https://github.com/EchoPrograms/tello-drone-simulator/releases/download/v1.0.0/tello-simulator-windows-x64.zip) | `TelloSimulator.exe` |

Compare your archive with [SHA256SUMS](SHA256SUMS) using `sha256sum` on Linux
or `Get-FileHash` in PowerShell. The archives include Python and the simulator
dependencies. Choose a trusted drone-swarm-research checkout on first launch.

The [build instructions](../BUILD.md) generate linux/ and windows/ locally.
