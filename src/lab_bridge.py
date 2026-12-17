"""Optional Linux host relay. Run separately using the bundled interpreter."""

import socket, threading, time, argparse, json
from pathlib import Path
from types import SimpleNamespace
import lab_interfaces as api

ROOT = Path(__file__).resolve().parents[1] / "sim-runs"


def call(service, msg=b""):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(15)
        sock.connect(str(ROOT / (service + ".sock")))
        if msg:
            sock.sendall(msg)
        result = sock.recv(16384).decode()
        if not result:
            raise ConnectionError("Lab disconnected")
        return result


class Relay:
    quit = False
    frame = None

    def post(self, action, i, line, reply):
        def send():
            try:
                reply(call("sdk", bytes([i]) + line.encode()))
            except OSError:
                reply("error disconnected")

        threading.Thread(target=send, daemon=True).start()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sdk", action="store_true")
    args = p.parse_args()
    relay = Relay()
    if args.sdk:
        api.endpoint(relay)
    server = api.dashboard(relay)
    print("Tello Lab  http://127.0.0.1:18760", flush=True)
    try:
        while True:
            try:
                r = json.loads(call("dashboard"))
                data = r["aircraft"]
                relay.frame = SimpleNamespace(
                    t=r["t"],
                    phase=r["phase"],
                    colors=[v["color"] for v in data],
                    battery=api.np.array([v["battery"] / 100 for v in data]),
                    pos=api.np.array([v["xyz"] for v in data]),
                    mapped=[v["mapped"] for v in data],
                    rssi=[v["rssi"] for v in data],
                )
            except (OSError, ValueError):
                relay.frame = None
            time.sleep(0.15)
    except KeyboardInterrupt:
        relay.quit = True
        server.shutdown()
