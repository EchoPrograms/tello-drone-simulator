"""Resolve repository flight presets without invoking a shell or hardware."""

import argparse
from copy import deepcopy
import json
import shlex
import sys
from tello_paths import repository
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

RESEARCH = repository()
FORMATIONS = ("arrow", "column", "diamond", "echelon", "square", "wave", "line_hold")
DEMO = "Simulator collision demo"
CIRCLE = "Simulator Go2 circle flyby"
FILES = (DEMO, CIRCLE, "main.py", "hover_test.py", "movement_test.py", "Simulator hover check")
MODES = ("centralized", "decentralized")


def preset(name):
    if name in FORMATIONS:
        return dict(label=name.capitalize(), file="main.py", args=f"--formation {name}")
    if name in ("hover_test", "movement_test"):
        return dict(label=name + ".py", file=name + ".py", args="")
    if name == "circle-flyby":
        return dict(label="Circle flyby", file=CIRCLE, args="")
    if name == "collision-demo":
        return dict(label="Crash test", file=DEMO, args="")
    if name == "hover-check":
        return dict(label="Hover-check", file=FILES[-1], args="")
    raise ValueError(f"Unknown flight {name}")


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def flight_options(parser):
    launch = parser.add_mutually_exclusive_group()
    launch.add_argument("--simultaneous-takeoff", action="store_true")
    launch.add_argument("--staggered-takeoff", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--scatter-first", action="store_true")
    parser.add_argument("--fleet-size", type=int, choices=range(2, 6), default=5)


def extra_args(opts):
    words = [
        "--" + key.replace("_", "-")
        for key in (
            "staggered_takeoff",
            "simultaneous_takeoff",
            "scatter_first",
            "preflight",
        )
        if getattr(opts, key)
    ]
    if opts.fleet_size != 5:
        words.extend(["--fleet-size", str(opts.fleet_size)])
    return " " + " ".join(words)


def resolve(item, control):
    file = item["file"]
    words = shlex.split(item["args"])
    if file == CIRCLE:
        if words:
            raise ValueError("Circle flyby takes no arguments.")
        return "circle-flyby", control, words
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
        flight_options(parser)
        parser.add_argument("--formation", choices=FORMATIONS, default="diamond")
        parser.add_argument("--control", choices=MODES)
        parser.add_argument("--label", choices=["benign"])
        opts = parser.parse_args(words)
        if not opts.control:
            words.extend(["--control", control])
        control = opts.control or control
        if opts.formation == "line_hold" and control != "centralized":
            raise ValueError("line_hold requires --control centralized")
        if opts.fleet_size < 5 and (
            control != "centralized" or opts.formation != "echelon"
        ):
            raise ValueError("Only centralized echelon supports smaller fleets (2-4)")
        if opts.preflight and opts.fleet_size < 5:
            raise ValueError("The repository preflight gate requires all five drones")
        if opts.scatter_first and control != "centralized":
            raise ValueError("--scatter-first requires centralized control")
        return opts.formation, control, words
    if file == "hover_test.py":
        parser.add_argument("--ip")
        opts = parser.parse_args(words)
        if opts.ip:
            aircraft(opts.ip)
    elif file == "movement_test.py":
        parser.parse_args(words)
    else:
        if sys.platform == "win32":
            raise ValueError(
                "Standalone files need Linux Bubblewrap. Choose a supported flight preset."
            )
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


def flight_manager(base):
    """Keep mutable SDK class state local to one simulated script invocation."""
    class Session(base):
        @classmethod
        def set_leader_flight_log(cls, terminate=False):
            # Both the formation and main.py finalize the same leader.
            if terminate and cls.LEADER_FLIGHT_LOG and cls.LEADER_FLIGHT_LOG[-1].get("end_time") is not None:
                return
            return super().set_leader_flight_log(terminate=terminate)

    for name, value in vars(base).items():
        if name.isupper() and isinstance(value, (dict, list, set)):
            setattr(Session, name, deepcopy(value))
    return Session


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
    }
    with patch.dict(sys.modules, substitutes):
        exec(compile(path.read_bytes(), str(path), "exec"), module.__dict__)
    module.post_flight_summary = lambda *a, **kw: None
    if hasattr(flight, "LAUNCH_SPOTS") and not sim.flying.any():
        sim.stop_keepalive()  # startup starts the SDK loop after lift-off
    # Only the companion's pure evaluator runs. No radio discovery or battery queries.
    if "--preflight" in argv:
        checks = module.preflight

        def gate(drone, serials):
            sim.sleep(.5)
            rows = [
                checks.ProbeResult(
                    i + 1,
                    sn,
                    sim.colors[i],
                    bool(sim.net.telemetry[i] and sim.data.time-sim.net.telemetry[i]["t_s"]<.4),
                    sim.net.telemetry[i]["bat"] if sim.net.telemetry[i] else None,
                    "simulated",
                )
                for i, sn in enumerate(serials)
            ]
            passed, lines = checks.evaluate_preflight(rows)
            print(*lines, sep="\n")
            if not passed:
                raise ValueError("Preflight failed / " + lines[-1].strip())
            return True

        module.preflight = SimpleNamespace(run_preflight_gate=gate)
    opts = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    flight_options(opts)
    count = opts.parse_known_args(argv)[0].fleet_size
    sim.fleet(count)
    if count < 5:
        # Upstream slices serials for startup but leaves the leader pool unfiltered.
        database = module.import_database

        def subset():
            mapping, serials = database()
            return dict(list(mapping.items())[:count]), serials

        module.import_database = subset
    module.time = SimpleNamespace(sleep=sim.sleep, time=lambda: sim.data.time)
    module.threading = SimpleNamespace(Thread=Mock())
    module.open = lambda name, *a, **kw: (RESEARCH / name).open(*a, **kw)
    sim.central = control == "centralized"
    if sim.central:
        sim.limit = 0

    class Pattern(flight.FormationPattern):
        def startup(self,*args,**kwargs):
            sim.queue_fleet_takeoff = hasattr(flight,"LAUNCH_SPOTS")
            try:
                return super().startup(*args,**kwargs)
            finally:
                sim.queue_fleet_takeoff = False

        def reset(self):
            sim.leader = flight.GlobalManager.get_leader_id()
            sim.phase = "Calibration"
            return super().reset()

        def picture(self, **kwargs):
            sim.leader = flight.GlobalManager.get_leader_id()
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
    manager = flight_manager(flight.GlobalManager)
    module.GlobalManager = manager
    sdk = sys.modules[flight.GlobalManager.__module__]
    with (
        patch.object(sys, "argv", [str(path), *argv]),
        patch.object(flight, "GlobalManager", manager),
        patch.object(sdk, "GlobalManager", manager),
        patch.object(sdk, "time", module.time),
    ):
        module.main()
