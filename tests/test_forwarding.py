from __future__ import annotations

import socket
import time
from typing import Callable

import pytest

from colabridge.core.errors import ColabridgeError
from colabridge.tunnel.forwarding import PortForwarder


class SocketChannel:
    """Adapter exposing paramiko.Channel-like methods over a socket."""

    def __init__(self, sock: socket.socket) -> None:
        self.sock = sock
        self.closed = False

    def sendall(self, data: bytes) -> None:
        self.sock.sendall(data)

    def recv(self, size: int) -> bytes:
        return self.sock.recv(size)

    def shutdown_write(self) -> None:
        self.sock.shutdown(socket.SHUT_WR)

    def close(self) -> None:
        self.closed = True
        self.sock.close()


def _recv_exact(sock: socket.socket, size: int) -> bytes:
    chunks = b""
    while len(chunks) < size:
        data = sock.recv(size - len(chunks))
        if not data:
            raise AssertionError(f"connection closed after {chunks!r}")
        chunks += data
    return chunks


def _wait_for(predicate: Callable[[], bool], timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("condition not met in time")


def test_forwarder_pumps_data_and_half_close() -> None:
    remote_end = None
    opened: list[tuple[str, int]] = []
    channels: list[SocketChannel] = []

    def open_channel(host: str, port: int) -> SocketChannel:
        nonlocal remote_end
        opened.append((host, port))
        local_sock, remote_sock = socket.socketpair()
        remote_end = remote_sock
        channel = SocketChannel(local_sock)
        channels.append(channel)
        return channel

    forwarder = PortForwarder(open_channel, "127.0.0.1", 8000, local_port=0)
    port = forwarder.start()
    assert port > 0
    assert forwarder.port == port
    assert forwarder.base_url == f"http://127.0.0.1:{port}/v1"

    client = socket.create_connection(("127.0.0.1", port), timeout=5)
    client.sendall(b"ping")
    _wait_for(lambda: len(channels) == 1)
    assert remote_end is not None
    assert _recv_exact(remote_end, 4) == b"ping"
    remote_end.sendall(b"pong")
    assert _recv_exact(client, 4) == b"pong"

    # Half-close from the client is propagated to the remote end.
    client.shutdown(socket.SHUT_WR)
    remote_end.settimeout(5)
    assert remote_end.recv(1) == b""
    remote_end.sendall(b"tail")
    assert _recv_exact(client, 4) == b"tail"
    remote_end.close()
    client.settimeout(5)
    assert client.recv(10) == b""
    client.close()

    forwarder.stop()
    assert opened == [("127.0.0.1", 8000)]
    assert channels[0].closed is True


def test_forwarder_opens_new_channel_per_connection() -> None:
    opened: list[tuple[str, int]] = []
    peers: list[socket.socket] = []

    def open_channel(host: str, port: int) -> SocketChannel:
        opened.append((host, port))
        local_sock, remote_sock = socket.socketpair()
        peers.append(remote_sock)
        return SocketChannel(local_sock)

    forwarder = PortForwarder(open_channel, "127.0.0.1", 9000)
    with forwarder:
        assert forwarder.port > 0
        for index in range(2):
            client = socket.create_connection(
                ("127.0.0.1", forwarder.port), timeout=5
            )
            client.sendall(b"hi")
            _wait_for(lambda idx=index: len(peers) > idx)
            assert _recv_exact(peers[index], 2) == b"hi"
            peers[index].sendall(b"yo")
            assert _recv_exact(client, 2) == b"yo"
            client.close()
            peers[index].close()
    assert opened == [("127.0.0.1", 9000), ("127.0.0.1", 9000)]


def test_forwarder_handles_channel_open_failure_and_keeps_serving() -> None:
    attempts = 0
    peers: list[socket.socket] = []

    def open_channel(host: str, port: int) -> SocketChannel:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("no channel")
        local_sock, remote_sock = socket.socketpair()
        peers.append(remote_sock)
        return SocketChannel(local_sock)

    forwarder = PortForwarder(open_channel, "127.0.0.1", 8000)
    with forwarder:
        first = socket.create_connection(("127.0.0.1", forwarder.port), timeout=5)
        first.settimeout(5)
        first.sendall(b"x")
        assert first.recv(1) == b""
        first.close()

        second = socket.create_connection(("127.0.0.1", forwarder.port), timeout=5)
        second.sendall(b"ok")
        _wait_for(lambda: len(peers) == 1)
        assert _recv_exact(peers[0], 2) == b"ok"
        peers[0].sendall(b"yes")
        assert _recv_exact(second, 3) == b"yes"
        second.close()
        peers[0].close()
    assert attempts == 2


def test_forwarder_bind_error() -> None:
    blocker = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    blocker.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    blocker.bind(("127.0.0.1", 0))
    blocker.listen(1)
    port = blocker.getsockname()[1]
    try:
        forwarder = PortForwarder(lambda host, p: None, "127.0.0.1", 8000, local_port=port)
        with pytest.raises(ColabridgeError, match="Could not bind local port"):
            forwarder.start()
    finally:
        blocker.close()


def test_forwarder_stop_is_idempotent() -> None:
    forwarder = PortForwarder(lambda host, p: None, "127.0.0.1", 8000)
    forwarder.stop()
    forwarder.start()
    forwarder.stop()
    forwarder.stop()
