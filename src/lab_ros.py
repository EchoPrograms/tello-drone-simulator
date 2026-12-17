"""Optional read-only ROS 2 publisher, run with a ROS-enabled system Python."""

import json, os, urllib.request


def main():
    os.environ.setdefault("ROS_LOCALHOST_ONLY", "1")
    import rclpy
    from std_msgs.msg import String

    rclpy.init()
    node = rclpy.create_node("tello_lab")
    pubs = [
        node.create_publisher(String, f"/tello_lab/{name}", 10)
        for name in ["fleet", *[f"drone_{i}" for i in range(1, 6)]]
    ]

    def publish():
        try:
            with urllib.request.urlopen(
                "http://127.0.0.1:18760/state", timeout=0.25
            ) as r:
                data = json.load(r)
            for pub, item in zip(pubs, [data, *data["aircraft"]]):
                pub.publish(String(data=json.dumps(item)))
        except (OSError, ValueError):
            return

    node.create_timer(0.2, publish)
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
