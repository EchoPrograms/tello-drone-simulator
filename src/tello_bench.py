"""Run only the two single-aircraft flight tests with simulated I/O."""

import importlib.util
import math
import sys
import threading
import time
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

from tello_launch import aircraft


class Bench:
    def __init__(self, sim):
        self.owner=threading.current_thread()
        self.sim = sim
        self.sim.single = True
        self.index = 0
        self.sim.pad = True
        self.sim.phase = "Ready"
        self.finished = threading.Event()

    def time(self):
        return self.sim.data.time

    def sleep(self, seconds):
        if threading.current_thread() is self.owner:
            self.sim.sleep(seconds)
        else:
            until = self.time()+seconds
            while self.time()<until and not self.finished.wait(.002):
                pass

    def connect(self):
        self.sim.phase = "Connected locally"
        self.sim.sleep(.5)

    def end(self):
        self.finished.set()

    def takeoff(self):
        self.sim.takeoff()
        self.sim.phase = "Hover"

    def land(self):
        if not self.sim.switching():
            self.sim.land()

    def get_battery(self):
        return self.get_current_state()["bat"]

    def get_current_state(self):
        packet=self.sim.net.telemetry[self.index]
        if packet is None:
            raise RuntimeError("No simulated telemetry")
        return packet.copy()

    def move(self, name, direction, cm):
        self.sim.phase=name
        self.sim.net.submit(self.index,"move",*(v*cm/100 for v in direction))
        self.sim.wait_network()

    def move_up(self, cm):
        self.move("Up", (0,0,1), cm)

    def move_down(self, cm):
        self.move("Down", (0,0,-1), cm)

    def move_forward(self, cm):
        self.move("Forward", (1,0,0), cm)

    def move_back(self, cm):
        self.move("Back", (-1,0,0), cm)

    def move_left(self, cm):
        self.move("Left", (0,1,0), cm)

    def move_right(self, cm):
        self.move("Right", (0,-1,0), cm)

    def rotate_clockwise(self, degrees):
        self.rotate(-degrees)

    def rotate_counter_clockwise(self, degrees):
        self.rotate(degrees)

    def rotate(self, degrees):
        self.sim.phase = "Turn"
        self.sim.net.submit(self.index,"rotate",math.radians(degrees))
        self.sim.wait_network()


def run_script(root, name, sim, argv=()):
    if name not in ("hover_test","movement_test"):
        raise ValueError(name)
    bench = Bench(sim)
    sdk = ModuleType("djitellopy")
    def connect(host):
        bench.index = sim.single_index = aircraft(host)
        return bench
    sdk.Tello = connect
    spec = importlib.util.spec_from_file_location(name,root/(name+".py"))
    script = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, djitellopy=sdk):
        spec.loader.exec_module(script)
    output = Path("sim-runs") / f"sim-{name}-{time.time_ns()}.csv"
    output.parent.mkdir(exist_ok=True)
    sim.output = output
    script.time = bench
    script.input = lambda prompt: ""
    script.open = lambda path,mode,**kwargs: output.open("x",**kwargs)
    try:
        with patch.object(sys,"argv",[str(root/(name+".py")),*argv]), patch.object(script.signal,"signal"):
            script.main()
    finally:
        bench.end()
        print("Simulated telemetry:",output)
