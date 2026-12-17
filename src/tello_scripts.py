"""Custom flight code runs outside the viewer, exchanging one command at a time."""

import json
import os
import select
import subprocess
import time

WORKER = """
import json, resource, sys, traceback
resource.setrlimit(resource.RLIMIT_AS,(192<<20,192<<20))
resource.setrlimit(resource.RLIMIT_CPU,(10,10))
resource.setrlimit(resource.RLIMIT_NPROC,(0,0))
out = sys.stdout
sys.stdout = sys.stderr
def send(*args):
    print(json.dumps(args),file=out,flush=True)
    if not sys.stdin.readline():
        sys.exit()
def takeoff(): send("takeoff")
def land(): send("land")
def sleep(seconds): send("sleep",seconds)
def go(drone,x,y,z,speed=45): send("go",drone,x,y,z,speed)
def run(name): send("run",name)
try:
    sys.argv=json.loads(sys.stdin.readline())
    exec(compile(open(sys.argv[0],"rb").read(),sys.argv[0],"exec"),
         dict(__name__="__main__",__file__=sys.argv[0],takeoff=takeoff,land=land,sleep=sleep,go=go,run=run))
except BaseException as exc:
    send("error",f"{type(exc).__name__} at line {traceback.extract_tb(exc.__traceback__)[-1].lineno}: {str(exc)[:100]}")
else:
    send("done")
"""


def dispatch(sim, command, names, builtin):
    def numeric(value, lo, hi):
        return type(value) in (int, float) and lo <= value <= hi

    match command:
        case ["takeoff"]:
            sim.pad = True
            sim.takeoff()
        case ["land"]:
            sim.land()
        case ["sleep", seconds] if numeric(seconds, 0, 600):
            sim.sleep(seconds)
        case ["go", i, x, y, z, speed] if (
            type(i) is int
            and 1 <= i <= 5
            and sim.flying[i - 1]
            and numeric(x, -150, 150)
            and numeric(y, -150, 150)
            and numeric(z, 30, 130)
            and numeric(speed, 10, 100)
        ):
            sim.phase = f"Move drone {i}"
            sim.continuing = False
            sim.straight_from_pad(x=x, y=y, z=z, speed=speed, pad="m12", tello=i)
            sim.wait_sync()
        case ["run", name] if name in names:
            builtin(name)
        case ["error", str(message)]:
            raise ValueError(message[:150])
        case _:
            raise ValueError(
                "Invalid flight command or range. Check takeoff and cm units."
            )


def execute(path, argv, sim, names, builtin, stopped):
    if os.name == "nt":
        raise ValueError("Standalone scripts require Linux Bubblewrap. Use the flight presets on Windows.")
    cmd = [
        "bwrap",
        "--unshare-all",
        "--die-with-parent",
        "--new-session",
        "--clearenv",
        "--ro-bind",
        "/usr",
        "/usr",
        "--symlink",
        "usr/lib",
        "/lib64",
        "--symlink",
        "usr/lib",
        "/lib",
        "--dev",
        "/dev",
        "--ro-bind",
        str(path),
        "/flight/" + path.name,
        "--chdir",
        "/flight",
        "/usr/bin/python",
        "-ISu",
        "-c",
        WORKER,
    ]
    with subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
    ) as child:
        try:
            child.stdin.write(
                json.dumps(["/flight/" + path.name, *argv]).encode() + b"\n"
            )
            child.stdin.flush()
            for step in range(10000):
                deadline = time.monotonic() + 15
                buf = bytearray()
                while not buf.endswith(b"\n"):
                    if time.monotonic() > deadline:
                        raise ValueError("Timed out waiting for Python")
                    if sim.viewer:
                        sim.viewer.sync()
                        if sim.viewer.stop:
                            raise stopped
                    if select.select([child.stdout], [], [], 0.01)[0]:
                        chunk = os.read(child.stdout.fileno(), 4096)
                        if not chunk or len(buf) + len(chunk) > 4096:
                            raise ValueError("Python stopped or exceeded its limits")
                        buf.extend(chunk)
                command = json.loads(buf)
                if command == ["done"]:
                    return
                if sim.landing:
                    raise ValueError("land() must be the final flight command")
                dispatch(sim, command, names, builtin)
                child.stdin.write(b"ok\n")
                child.stdin.flush()
            raise ValueError("Script exceeded 10,000 commands")
        finally:
            child.kill()
