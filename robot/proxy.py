"""OpenSSH ProxyCommand over a private Unix socket."""

import os
import select
import socket
import sys

sock = socket.socket(socket.AF_UNIX)
sock.connect(sys.argv[1])
while True:
    ready, _, _ = select.select([0, sock], [], [])
    if sock in ready:
        data = sock.recv(65536)
        if not data:
            break
        sys.stdout.buffer.write(data)
        sys.stdout.buffer.flush()
    if 0 in ready:
        data = os.read(0, 65536)
        if not data:
            break
        sock.sendall(data)
