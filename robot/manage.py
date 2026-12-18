"""Run outside Bubblewrap. Accept only fixed lifecycle actions from this Lab."""

import os
import select
import socket
import subprocess
import sys
from pathlib import Path


def main():
    parent, child = socket.socketpair()
    fd = child.fileno()
    lab = subprocess.Popen(
        sys.argv[1:], pass_fds=(fd,), env=dict(os.environ, GO2_HOST_FD=str(fd))
    )
    child.close()
    commands = {
        b"+": ["./robot/start"],
        b"-": ["docker", "stop", "-t", "3", "tello-go2-edu"],
        b"?": ["docker", "inspect", "-f", "{{.State.Running}}", "tello-go2-edu"],
    }
    while lab.poll() is None:
        if not select.select([parent], [], [], 0.25)[0]:
            continue
        action = parent.recv(1)
        if not action:
            break
        if action not in commands:
            continue
        try:
            # Keep build output available without filling a pipe if Lab exits.
            log = Path("sim-runs/guest.log")
            if action == b"?":
                result = subprocess.run(
                    commands[action], capture_output=True, check=False
                )
                ok = result.stdout.strip() == b"true"
            else:
                with log.open("wb") as out:
                    result = subprocess.run(
                        commands[action],
                        stdout=out,
                        stderr=subprocess.STDOUT,
                        check=False,
                    )
                ok = result.returncode == 0
        except OSError as exc:
            print(exc, file=sys.stderr)
            ok = False
        try:
            parent.sendall(b"1" if ok else b"0")
        except OSError:
            break
    return lab.wait()


if __name__ == "__main__":
    sys.exit(main())
