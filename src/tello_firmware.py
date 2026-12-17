"""Offline command reception, watchdog and landing state, in simulation time."""

import numpy as np

from tello_dynamics import RESERVE


class Firmware:
    # Approximate field timeout. Keepalive timing follows the companion SDK.
    TIMEOUT = 10.0
    QUIET = 5.0
    INTERVAL = 2.0

    def __init__(self):
        self.link = np.ones(5, bool)
        self.held = np.zeros(5, bool)
        self.descending = np.zeros(5, bool)
        self.last = np.zeros(5)
        self.ack = ["idle"] * 5
        self.reason = [""] * 5
        self.keepalive = True
        self.next_ping = 0.0
        self.monitor = False
        self.transport = None

    def receive(self, i, now, command):
        if not self.link[i] or self.descending[i]:
            return False
        self.last[i] = now
        self.ack[i] = command
        return True

    def update(self, now, flying, charge, leader):
        if self.keepalive and now >= self.next_ping:
            self.next_ping = now + self.INTERVAL
            for i in np.flatnonzero(
                flying & ~self.held & (now - self.last >= self.QUIET)
            ):
                if self.transport:
                    self.transport.ping(i)
                else:
                    self.receive(i, now, "keepalive")
        lost = self.monitor and leader is not None and not self.link[leader - 1]
        for i in np.flatnonzero(flying & ~self.descending):
            if charge[i] <= RESERVE:
                cause = "battery"
            elif now - self.last[i] >= self.TIMEOUT:
                cause = "watchdog"
            elif lost and self.link[i]:
                cause = "leader offline"
            else:
                continue
            self.descending[i] = True
            self.reason[i] = cause
            yield i, cause

    def report(self, sim, selected):
        lines = [
            f"C select    F5 link    F6 leader monitor {'on' if self.monitor else 'off'}    F7 motor cut"
        ]
        for i, color in enumerate(sim.colors):
            age = sim.data.time - self.last[i]
            state = (
                "landing"
                if self.descending[i]
                else "flying"
                if sim.flying[i]
                else "ground"
            )
            link = "ok" if self.link[i] else "lost"
            state_packet = sim.net.telemetry[i]
            freshness = f"{sim.data.time-state_packet['t_s']:.1f}s" if state_packet else "--"
            detail = self.reason[i] or sim.net.errors[i] or self.ack[i]
            lines.append(
                f"{'>' if i == selected else ' '} {i + 1} {color:<10} "
                f"{sim.air.charge[i]:.0%} {sim.air.volts[i]:.2f}V  {state}  {link}  {detail} {age:.1f}s  state {freshness}"
            )
        return "\n".join(lines)
