"""Observe a dynamic handstand in Lab's network-isolated Ubuntu guest."""

import time
from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowState_
from unitree_sdk2py.go2.sport.sport_client import SportClient

ChannelFactoryInitialize(0, "lo")
samples = []
state = ChannelSubscriber("rt/lowstate", LowState_)
state.Init(lambda s: samples.append((s.tick, s.imu_state.rpy[1], s.foot_force)), 10)
client = SportClient()
client.SetTimeout(3.0)
client.Init()
if client.StandUp() != 0:
    raise RuntimeError("Check the Lab connection and motion service")
time.sleep(1.0)
if client.HandStand(True) != 0:
    raise RuntimeError("HandStand request failed")
start = time.monotonic()
while time.monotonic() - start < 12:
    if samples and samples[-1][0] - samples[0][0] > 3500:
        break
    time.sleep(0.05)
print("Front support samples (ms, pitch in radians, foot loads)")
for tick, pitch, feet in samples:
    if pitch > 1.25 and min(feet[:2]) > 10 and not any(feet[2:]):
        print(tick, round(pitch, 3), feet)
print("Final sample", samples[-1])
