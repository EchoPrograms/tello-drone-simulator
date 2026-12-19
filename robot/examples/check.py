"""Run inside the network-isolated simulation guest. Only reads sensors."""

from threading import Event
import cv2
import numpy as np
from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
from unitree_sdk2py.go2.video.video_client import VideoClient
from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowState_, SportModeState_
from unitree_sdk2py.idl.sensor_msgs.msg.dds_ import PointCloud2_
from unitree_sdk2py.utils.crc import CRC

ChannelFactoryInitialize(0, "lo")
subs = []
for topic, kind in [
    ("lowstate", LowState_),
    ("sportmodestate", SportModeState_),
    ("utlidar/cloud", PointCloud2_),
]:
    event = Event()

    def receive(s, ready=event):
        if ready.is_set():
            return
        if isinstance(s, LowState_):
            print("LowState", s.tick, s.foot_force, "CRC", s.crc == CRC().Crc(s))
        elif isinstance(s, SportModeState_):
            print("Sport odometry estimate", s.position)
        else:
            print("LiDAR", s.header.frame_id, s.width, "points")
        ready.set()

    sub = ChannelSubscriber("rt/" + topic, kind)
    sub.Init(receive, 2)
    subs.append(sub)
    if not event.wait(4):
        raise TimeoutError(topic)
video = VideoClient()
video.SetTimeout(4)
video.Init()
code, buf = video.GetImageSample()
if code:
    raise RuntimeError(code)
image = cv2.imdecode(np.frombuffer(bytes(buf), np.uint8), cv2.IMREAD_COLOR)
print("RGB", image.shape)
cv2.imwrite("go2.jpg", image)
