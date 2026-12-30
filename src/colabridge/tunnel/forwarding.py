"""Local TCP port forwarding over an SSH direct-tcpip channel."""

from __future__ import annotations

import socket
import socketserver
import threading
from contextlib import suppress
from typing import Any, Callable

from ..core.errors import ColabridgeError

_CHUNK_SIZE = 65536


class _ForwardingServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        channel_factory: Callable[[], Any],
    ) -> None:
        self.channel_factory = channel_factory
        self.active_channels: set[Any] = set()
        self.active_lock = threading.Lock()
        super().__init__(server_address, _ForwardingHandler)


class _ForwardingHandler(socketserver.BaseRequestHandler):
    def handle(self) -> None:
        server: _ForwardingServer = self.server  # type: ignore[assignment]
        client: socket.socket = self.request
        try:
            channel = server.channel_factory()
        except Exception:  # noqa: BLE001 - failed tunnels just close the client
            return
        with server.active_lock:
            server.active_channels.add(channel)
        pump = threading.Thread(
            target=self._pump_request, args=(client, channel), daemon=True
        )
        pump.start()
        try:
            while True:
                data = channel.recv(_CHUNK_SIZE)
                if not data:
                    break
                client.sendall(data)
        except (OSError, EOFError, AttributeError):
            pass
        finally:
            with suppress(Exception):
                channel.close()
            with suppress(Exception):
                client.shutdown(socket.SHUT_RDWR)
            pump.join(timeout=1.0)
            with server.active_lock:
                server.active_channels.discard(channel)

    @staticmethod
    def _pump_request(sock: socket.socket, channel: Any) -> None:
        try:
            while True:
                data = sock.recv(_CHUNK_SIZE)
                if not data:
                    break
                channel.sendall(data)
        except Exception:  # noqa: BLE001 - connection closed
            pass
        finally:
            shutdown_write = getattr(channel, "shutdown_write", None)
            if callable(shutdown_write):
                with suppress(Exception):
                    shutdown_write()


class PortForwarder:
    """Forward ``local_host:local_port`` to ``remote_host:remote_port`` over SSH."""

    def __init__(
        self,
        open_channel: Callable[[str, int], Any],
        remote_host: str,
        remote_port: int,
        *,
        local_host: str = "127.0.0.1",
        local_port: int = 0,
    ) -> None:
        self._open_channel = open_channel
        self.remote_host = remote_host
        self.remote_port = int(remote_port)
        self.local_host = local_host
        self.local_port = int(local_port)
        self._server: _ForwardingServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def port(self) -> int:
        return self.local_port

    @property
    def base_url(self) -> str:
        return f"http://{self.local_host}:{self.local_port}/v1"

    def start(self) -> int:
        """Start listening and return the bound local port."""
        if self._server is not None:
            return self.local_port
        remote_host, remote_port = self.remote_host, self.remote_port

        def channel_factory() -> Any:
            return self._open_channel(remote_host, remote_port)

        try:
            server = _ForwardingServer(
                (self.local_host, self.local_port), channel_factory
            )
        except OSError as exc:
            raise ColabridgeError(
                f"Could not bind local port {self.local_host}:{self.local_port}: {exc}. "
                "Choose another port with --local-port."
            ) from exc
        self._server = server
        self.local_port = int(server.server_address[1])
        self._thread = threading.Thread(
            target=server.serve_forever,
            kwargs={"poll_interval": 0.1},
            daemon=True,
            name=f"colabridge-forward-{self.local_port}",
        )
        self._thread.start()
        return self.local_port

    def stop(self) -> None:
        """Stop listening and close active channels."""
        server, self._server = self._server, None
        if server is None:
            return
        with suppress(Exception):
            server.shutdown()
        with server.active_lock:
            channels = list(server.active_channels)
        for channel in channels:
            with suppress(Exception):
                channel.close()
        with suppress(Exception):
            server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def __enter__(self) -> "PortForwarder":
        self.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.stop()
