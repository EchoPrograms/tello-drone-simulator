"""Loopback-only integrations. No device discovery or forwarding."""

import json, threading, socket, math
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import numpy as np


def command(s, i, line, answer):
    try:
        key, *words = line.lower().split()
        if key == "mdirection" and words == ["0"]:
            key, words = "mdirection 0", []
        if (
            key
            in (
                "command",
                "mdirection 0",
                "battery?",
                "height?",
                "mon",
                "moff",
                "takeoff",
                "land",
            )
            and not words
        ):
            req = s.net.submit(i, key)
        elif key in ("cw", "ccw") and len(words) == 1:
            degrees = int(words[0])
            if not 1 <= degrees <= 360:
                return answer("error")
            req = s.net.submit(
                i, "rotate", math.radians(degrees) * (-1 if key == "cw" else 1)
            )
        elif key == "go" and len(words) == 5 and words[4] == "m12":
            x, y, z, speed = map(int, words[:4])
            if max(abs(x), abs(y), abs(z)) > 500 or not 10 <= speed <= 100:
                return answer("error")
            req = s.net.submit(i, "go", x, y, z, speed)
        else:
            directions = {
                "forward": [1, 0, 0],
                "back": [-1, 0, 0],
                "left": [0, 1, 0],
                "right": [0, -1, 0],
                "up": [0, 0, 1],
                "down": [0, 0, -1],
            }
            if len(words) != 1 or not 20 <= int(words[0]) <= 500:
                return answer("error")
            req = s.net.submit(
                i, "move", *(np.array(directions[key]) * int(words[0]) * 0.01)
            )
        if req.result:
            return answer(req.result)
        s.sdk_replies = getattr(s, "sdk_replies", []) + [(req, answer)]
    except (ValueError, IndexError, OverflowError, KeyError):
        answer("error")


def endpoint(engine):
    ports = []

    def serve(sock, i):
        sock.settimeout(0.25)
        with sock:
            while not engine.quit:
                try:
                    msg, address = sock.recvfrom(256)
                except socket.timeout:
                    continue
                if address[0] != "127.0.0.1":
                    continue

                def answer(result, address=address):
                    try:
                        sock.sendto(result.encode(), address)
                    except OSError:
                        pass

                engine.post("sdk", i, msg.decode("ascii", "ignore").strip(), answer)

    try:
        for i in range(5):
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            ports.append(sock)
            sock.bind(("127.0.0.1", 18889 + i))
    except OSError:
        for sock in ports:
            sock.close()
        raise
    for i, sock in enumerate(ports):
        threading.Thread(target=serve, args=(sock, i), daemon=True).start()


def payload(f):
    return json.dumps(
        dict(
            t=round(f.t, 3),
            phase=f.phase,
            aircraft=[
                dict(
                    id=i + 1,
                    color=c,
                    battery=round(100 * f.battery[i]),
                    xyz=f.pos[i].round(3).tolist(),
                    mapped=bool(f.mapped[i]),
                    rssi=round(f.rssi[i]),
                )
                for i, c in enumerate(f.colors)
            ],
        )
    )


def dashboard(engine):
    class Http(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path == "/state" and engine.frame:
                data = payload(engine.frame)
                mime = "application/json"
            elif self.path == "/":
                mime = "text/html"
                data = """<!doctype html><meta charset=utf-8><title>Tello Lab</title>
<style>body{background:#101b25;color:#eff6ff;font:16px system-ui;margin:5%}h1{color:#6ce3d3}td,th{padding:15px;text-align:left;border-bottom:1px solid #365}</style>
<h1>Tello Lab</h1><h2 id=statusText></h2><table><thead><tr><th>Drone<th>Battery<th>Position (m)<th>Map acquired<th>Signal</thead><tbody id=fleet></tbody></table>
<script>setInterval(async()=>{const f=await(await fetch('/state')).json(); statusText.textContent=f.phase+' / '+f.t+' s';fleet.replaceChildren();for(let a of f.aircraft){let tr=fleet.insertRow();for(let x of [a.id+' '+a.color,a.battery+'%',a.xyz.join('   '),a.mapped?'Yes':'No',a.rssi+' dBm'])tr.insertCell().textContent=x}},300)</script>"""
            else:
                return self.send_error(404)
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.end_headers()
            self.wfile.write(data.encode())

    server = ThreadingHTTPServer(("127.0.0.1", 18760), Http)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


class Experiment:
    """Python interface to an isolated simulated formation."""

    def __init__(self, profile=None, seed=42):
        from types import SimpleNamespace
        from tello_sim import SimFlight, COLORS
        import lab_config

        self.sim = SimFlight(
            None,
            SimpleNamespace(
                seed=seed, cycles=1, config=lab_config.load(profile, COLORS)
            ),
        )

        # Standalone SDK clients supply their own heartbeat.
        self.sim.stop_keepalive()
        self.sim.external_control = True

    def send(self, drone, line):
        if drone not in range(1, 6):
            raise ValueError("Choose drone 1 to 5")
        output = []
        command(self.sim, drone - 1, line, output.append)
        for _ in range(1300):
            if output:
                return output[0]
            self.sim.sleep(0.01)
        return "timeout"

    def step(self, seconds=0.1):
        self.sim.sleep(seconds)
        return [row.copy() if row else None for row in self.sim.net.telemetry]


def bag(playback):
    from rosbags.rosbag2 import Writer
    from rosbags.typesys import Stores, get_typestore

    types = get_typestore(Stores.ROS2_HUMBLE)
    name = "std_msgs/msg/String"
    msg = types.types[name]
    path = playback.path / "rosbag"
    with Writer(path, version=9) as writer:
        connection = writer.add_connection("/tello_lab/fleet", name, typestore=types)
        for j, t in enumerate(playback.times):
            writer.write(
                connection,
                int(t * 1e9),
                types.serialize_cdr(msg(payload(playback.get(j, False))), name),
            )
    return path


def unix_service(engine, name):
    """Linux host relay can access this named service only after explicit enablement."""
    import os
    from tello_paths import RUNS
    from queue import Queue, Empty

    path = RUNS / (name + ".sock")
    if path.is_socket():
        path.unlink()
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(str(path))
    os.chmod(path, 0o600)
    server.listen(8)
    server.settimeout(0.25)

    def handle(conn):
        with conn:
            conn.settimeout(2)
            try:
                if name == "dashboard":
                    if not engine.frame:
                        return
                    conn.sendall(payload(engine.frame).encode())
                else:
                    data = conn.recv(256)
                    if not data or data[0] >= 5:
                        return
                    q = Queue()
                    engine.post(
                        "sdk",
                        data[0],
                        data[1:].decode("ascii", "ignore").strip(),
                        q.put,
                    )
                    conn.sendall(q.get(timeout=14).encode())
            except (OSError, Empty):
                pass

    def serve():
        with server:
            while not engine.quit:
                try:
                    conn, _ = server.accept()
                except socket.timeout:
                    continue
                threading.Thread(target=handle, args=(conn,), daemon=True).start()
        path.unlink(missing_ok=True)

    threading.Thread(target=serve, daemon=True).start()
