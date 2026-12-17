"""Resolve repository flight presets without invoking a shell or hardware."""

import argparse
import json
import shlex
import sys
from tello_paths import repository
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

RESEARCH = repository()
FORMATIONS = ("arrow", "column", "diamond", "echelon", "square", "wave", "line_hold")
DEMO = "Simulator collision demo"
FILES = (DEMO, "main.py", "hover_test.py", "movement_test.py", "Simulator hover check")
MODES = ("centralized", "decentralized")


def preset(name):
    if name in FORMATIONS:
        return dict(label=name.capitalize(), file="main.py", args=f"--formation {name}")
    if name in ("hover_test", "movement_test"):
        return dict(label=name + ".py", file=name + ".py", args="")
    if name == "collision-demo":
        return dict(label="Collision demo", file=DEMO, args="")
    if name == "hover-check":
        return dict(label="Hover-check", file=FILES[-1], args="")
    raise ValueError(f"Unknown flight {name}")


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def resolve(item, control):
    file = item["file"]
    words = shlex.split(item["args"])
    if file == DEMO:
        if words:
            raise ValueError("The collision demo takes no arguments.")
        return "collision-demo", control, words
    if file == FILES[-1]:
        if words:
            raise ValueError("The simulator hover check takes no arguments.")
        return "hover-check", control, words
    path = (RESEARCH / file).resolve()
    if (
        not path.is_relative_to(RESEARCH)
        or path.suffix != ".py"
        or not path.is_file()
        or path.relative_to(RESEARCH).as_posix() != file
    ):
        raise ValueError("Choose an existing Python file inside drone-swarm-research.")
    parser = Parser(add_help=False, allow_abbrev=False)
    if file == "main.py":
        parser.add_argument("--formation", choices=FORMATIONS, default="diamond")
        parser.add_argument("--control", choices=MODES)
        parser.add_argument("--label", choices=["benign"])
        opts = parser.parse_args(words)
        if not opts.control:
            words.extend(["--control", control])
        control = opts.control or control
        if opts.formation == "line_hold" and control != "centralized":
            raise ValueError("line_hold requires --control centralized")
        return opts.formation, control, words
    if file == "hover_test.py":
        parser.add_argument("--ip")
        opts = parser.parse_args(words)
        if opts.ip:
            aircraft(opts.ip)
    elif file == "movement_test.py":
        parser.parse_args(words)
    else:
        if sys.platform=="win32":
            raise ValueError("Standalone files need Linux Bubblewrap. Choose a supported flight preset.")
        return file, control, words
    return path.stem, control, words


def aircraft(host):
    if host in ("simulation", "192.168.10.1"):
        return 0
    entries = json.loads((RESEARCH / "data/drone_catalog.json").read_text())
    for i, entry in enumerate(entries.values()):
        if host == entry.get("estimated_ip"):
            return i
    raise ValueError("Use a simulated address from data/drone_catalog.json")


def run_main(flight, sim, argv, control, cycles, finished):
    """Run main.py's flight logic with simulated time, transport and cycle limit."""
    path = RESEARCH / "main.py"
    module = ModuleType("tello_repo_main")
    module.__file__ = str(path)
    # Capture/export and physical battery monitoring don't belong to the viewer.
    substitutes = {
        "drone_targets": SimpleNamespace(
            FLEET_DRONE_COUNT=5, load_drone_ips=lambda: []
        ),
        "formations.adjacency": SimpleNamespace(
            write_adjacency_artifact=lambda **kw: None
        ),
        "data.network_traffic_capture": SimpleNamespace(
            NetworkCapture=Mock(), handle_exit=None
        ),
        "data.leader_flight_tracker": SimpleNamespace(LeaderFlightTracker=Mock()),
        "preflight": ModuleType("preflight"),
    }
    with patch.dict(sys.modules, substitutes):
        exec(compile(path.read_bytes(), str(path), "exec"), module.__dict__)
    module.time = SimpleNamespace(sleep=sim.sleep, time=lambda: sim.data.time)
    module.threading = SimpleNamespace(Thread=Mock())
    module.open = lambda name, *a, **kw: (RESEARCH / name).open(*a, **kw)
    sim.central = control == "centralized"
    if sim.central:
        sim.continuing = False
        sim.limit = 0

    class Pattern(flight.FormationPattern):
        def reset(self):
            sim.leader = flight.GlobalManager.get_leader_id()
            sim.phase = "Calibration"
            return super().reset()

        def picture(self, **kwargs):
            super().picture(**kwargs)
            if cycles:
                sim.sleep(5 * cycles)
                raise finished

    def bounded(method):
        def follow(self, *args, **kwargs):
            sim.leader = flight.GlobalManager.get_leader_id()
            sim.phase = f"Leader {sim.leader} / {method.__name__}"
            if cycles:
                kwargs["continuous"] = False
            for _ in range(cycles or 1):
                method(self, *args, **kwargs)
                sim.wait_sync()

        return follow

    for name in FORMATIONS:
        if name != "line_hold":
            setattr(Pattern, name, bounded(getattr(flight.FormationPattern, name)))
    module.FormationPattern = Pattern
    with patch.object(sys, "argv", [str(path), *argv]):
        module.main()
