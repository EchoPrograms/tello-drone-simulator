"""Guest SDK2 DDS services. All transport stays in the isolated guest."""

from leg_odometry import Odometry
import base64
import json
import math
import socket
import struct
import threading
import time

from unitree_sdk2py.core.channel import (
    ChannelFactoryInitialize,
    ChannelPublisher,
    ChannelSubscriber,
)
from unitree_sdk2py.rpc.server import Server
from unitree_sdk2py.idl.unitree_go.msg.dds_ import (
    LowState_,
    LowCmd_,
    SportModeState_,
    WirelessController_,
)
from unitree_sdk2py.idl.sensor_msgs.msg.dds_ import PointField_, PointCloud2_
from unitree_sdk2py.idl.default import (
    unitree_go_msg_dds__SportModeState_,
    std_msgs_msg_dds__Header_,
)
from unitree_sdk2py.utils.crc import CRC
from unitree_sdk2py.idl.std_msgs.msg.dds_ import String_

ChannelFactoryInitialize(0, "lo")
crc = CRC()
peer = None
last = 0
image = b""
lock = threading.Lock()
released = False


def pub(topic, cls):
    p = ChannelPublisher("rt/" + topic, cls)
    p.Init()
    return p


low = pub("lowstate", LowState_)
sport = pub("sportmodestate", SportModeState_)
cloud = pub("utlidar/cloud", PointCloud2_)
joy = pub("wirelesscontroller", WirelessController_)


inhibited = True


def send(*args):
    with lock:
        if inhibited and args[0] not in ("Camera", "LiDAR"):
            return 4202, ""
        if not peer or time.monotonic() - last > 2:
            return 4201, ""
        try:
            peer.sendall(json.dumps(args, allow_nan=False).encode() + b"\n")
            return 0, "{}"
        except (OSError, ValueError):
            return 4201, ""


def motor(cmd):
    if released and cmd.crc == crc.Crc(cmd):
        send("low", base64.b64encode(cmd.serialize()).decode())


sub = ChannelSubscriber("rt/lowcmd", LowCmd_)
sub.Init(motor, 10)
laser = ChannelSubscriber("rt/utlidar/switch", String_)
laser.Init(
    lambda msg: send("LiDAR", msg.data == "ON") if msg.data in ("ON", "OFF") else None,
    2,
)


def switch(value):
    global released
    code, data = send("Stand")
    if not code:
        released = value
    return code, data


def move(param):
    values = json.loads(param)
    return send("Velocity", [float(values[k]) for k in "xyz"])


def command(mode):
    return lambda _: send(mode) if not released else (4202, "")


def service(name, handlers):
    s = Server(name)
    s._SetApiVersion("1.0.0.1")
    for num, handler in handlers.items():
        s._RegistHandler(num, handler, False)
    s.Start()
    return s


motion = service(
    "motion_switcher",
    {
        1001: lambda _: (
            0,
            json.dumps({"name": "" if released else "normal", "form": "0"}),
        ),
        1002: lambda _: switch(False),
        1003: lambda _: switch(True),
    },
)
sport_server = service(
    "sport",
    {
        **{
            num: command(mode)
            for num, mode in {
                1001: "Damp",
                1002: "Stand",
                1003: "Stand",
                1004: "Stand",
                1005: "Crouch",
                1006: "Stand",
                1009: "Sit",
                1010: "Stand",
                1031: "Jump",
            }.items()
        },
        1008: lambda p: move(p) if not released else (4202, ""),
        2044: lambda p: command("Handstand" if json.loads(p)["data"] else "Stand")(p),
    },
)
video = Server("videohub")
# Vendor Python server initializes the binary handler set as a dict.
if isinstance(video._Server__apiBinarySet, dict):
    video._Server__apiBinarySet = set()
video._SetApiVersion("1.0.0.1")
frame_ready = threading.Condition()
captured = 0.0


def get_image(_):
    # Request rendering only while there is a video consumer. A cold client
    # waits for a fresh frame, never the last image of an earlier session.
    if send("Camera")[0]:
        return 4201, []
    with frame_ready:
        if not frame_ready.wait_for(
            lambda: time.monotonic() - captured < 0.24, timeout=0.72
        ):
            return 4201, []
        return (0, list(image)) if image else (4201, [])


video._RegistBinaryHandler(1001, get_image, False)
video.Start()


def publish(tag, data):
    global image, last, captured, inhibited
    if tag == b"S":
        meta, state = data.split(b"\n", 1)
        moving, sticks, inhibited = json.loads(meta)
        s = LowState_.deserialize(state)
        low.Write(s)
        high = unitree_go_msg_dds__SportModeState_()
        high.stamp.sec, ms = divmod(s.tick, 1000)
        high.stamp.nanosec = ms * 1000000
        odom.update(s)
        high.position = odom.position.tolist()
        high.velocity = odom.velocity.tolist()
        high.body_height = float(odom.position[2])
        high.foot_position_body = odom.local.ravel().tolist()
        high.foot_speed_body = odom.speed.ravel().tolist()
        high.imu_state, high.foot_force = s.imu_state, s.foot_force
        high.yaw_speed = s.imu_state.gyroscope[2]
        high.mode = 2 if moving else 1
        if not released:
            sport.Write(high)
        joy.Write(WirelessController_(*sticks, 0))
        last = time.monotonic()
    elif tag == b"V":
        with frame_ready:
            image = data
            captured = time.monotonic()
            frame_ready.notify_all()
    elif tag == b"L":
        stamp = struct.unpack("<d", data[:8])[0]
        header = std_msgs_msg_dds__Header_()
        header.frame_id = "utlidar_lidar"
        header.stamp.sec = int(stamp)
        header.stamp.nanosec = int(stamp % 1 * 1e9)
        fields = [PointField_(k, 4 * i, 7, 1) for i, k in enumerate("xyz")]
        fields.extend([PointField_("intensity", 16, 7, 1), PointField_("ring", 20, 4, 1),
                       PointField_("time", 24, 7, 1)])
        if (len(data)-8) % 32:
            raise ValueError("Incompatible LiDAR bridge version")
        cloud.Write(
            PointCloud2_(
                header,
                1,
                (len(data) - 8) // 32,
                fields,
                False,
                32,
                len(data) - 8,
                list(data[8:]),
                True,
            )
        )


listener = socket.socket(socket.AF_UNIX)
listener.bind("/bridge/dds-v2")
listener.listen(1)
while True:
    conn, _ = listener.accept()
    conn.settimeout(4)
    inhibited = True
    odom = Odometry()
    peer = conn
    try:
        with conn, conn.makefile("rb") as inp:
            while header := inp.read(5):
                tag, size = struct.unpack("<cI", header)
                if size > 4000000:
                    break
                publish(tag, inp.read(size))
    except Exception as exc:
        print("Lab connection closed", repr(exc))
    finally:
        peer, image, last, released = None, b"", 0, False
