"""Short simulated SDK2 walk. Requires the isolated guest and clear floor."""

import time
from unitree_sdk2py.core.channel import ChannelFactoryInitialize
from unitree_sdk2py.go2.sport.sport_client import SportClient

ChannelFactoryInitialize(0, "lo")
client = SportClient()
client.SetTimeout(3)
client.Init()
if client.StandUp() != 0:
    raise RuntimeError("Start Go2 Lab and check the SDK2 connection")
try:
    for _ in range(40):
        client.Move(0.45, 0.0, 0.0)
        time.sleep(0.05)
finally:
    print("StopMove", client.StopMove())
