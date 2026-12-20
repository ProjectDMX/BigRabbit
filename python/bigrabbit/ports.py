"""Serving ports shared by the launcher, the daemon and the API server."""

import argparse
import errno
import socket
from collections.abc import Callable


def add_serve_address(parser: argparse.ArgumentParser, host: str, port: int) -> None:
    parser.add_argument("--host", dest="server_host", default=host, help="API bind address.")
    parser.add_argument("--port", dest="server_port", type=int, default=port,
                        help="API port. The next port is used for distributed communication.")


def check_serve_ports(
    port: int,
    *,
    hosts: tuple[str, ...] = ("127.0.0.1",),
    daemon_port: int | None = None,
    replacing: Callable[[int, str], bool] | None = None,
) -> None:
    if not 1 <= port <= 65534:
        raise RuntimeError("--port must be between 1 and 65534 to leave room for the next port.")

    def check(role: str, address: str, number: int) -> None:
        if number == daemon_port:
            raise RuntimeError(f"{role} port {number} is reserved for the daemon. Choose another --port.")
        try:
            for family, _, _, _, addr in socket.getaddrinfo(address, number, type=socket.SOCK_STREAM):
                with socket.socket(family) as probe:
                    probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                    try:
                        probe.bind(addr)
                    except OSError as exc:
                        if exc.errno != errno.EADDRINUSE or not (replacing and replacing(number, addr[0])):
                            raise
        except OSError as exc:
            if exc.errno == errno.EADDRINUSE:
                raise RuntimeError(f"{role} port {number} is in use. Choose another --port.") from exc
            raise RuntimeError(f"Cannot bind {role} to {address}:{number} ({exc}). Check --host and --port.") from exc

    for host in set(hosts):
        check("API", host, port)
    # The distributed store listens on all interfaces, even for a single GPU.
    check("Distributed", "0.0.0.0", port + 1)
