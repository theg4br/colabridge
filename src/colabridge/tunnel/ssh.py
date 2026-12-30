"""SSH connection layer over a cloudflared proxy command."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Protocol, runtime_checkable

from ..core.config import DEFAULT_SSH_PORT, DEFAULT_SSH_USER
from ..core.errors import ColabridgeError
from .cloudflared import build_ssh_proxy_command, normalize_tunnel_host


@dataclass(frozen=True)
class CommandResult:
    """Result of a non-streaming remote command."""

    exit_code: int
    stdout: str
    stderr: str

    @property
    def ok(self) -> bool:
        return self.exit_code == 0


@runtime_checkable
class SSHBackend(Protocol):
    """Operations needed by the rest of colabridge from an SSH connection."""

    def connect(self) -> None: ...

    def close(self) -> None: ...

    def run(self, command: str, *, timeout: float | None = None) -> CommandResult: ...

    def run_stream(
        self,
        command: str,
        on_line: Callable[[str], None],
        *,
        timeout: float | None = None,
    ) -> int: ...

    def open_direct_channel(
        self, remote_host: str, remote_port: int, timeout: float = 10.0
    ) -> Any: ...


class ParamikoSSH:
    """SSH backend using paramiko with optional ``cloudflared`` ProxyCommand."""

    def __init__(
        self,
        host: str,
        password: str,
        cloudflared_path: str | Path | None = None,
        *,
        username: str = DEFAULT_SSH_USER,
        port: int = DEFAULT_SSH_PORT,
        connect_timeout: float = 30.0,
    ) -> None:
        self.host = normalize_tunnel_host(host)
        self.password = password
        self.cloudflared_path = Path(cloudflared_path) if cloudflared_path is not None else None
        self.username = username
        self.port = port
        self.connect_timeout = connect_timeout
        self._client: Any = None
        self._sock: Any = None

    def connect(self) -> None:
        try:
            import paramiko
            from paramiko.proxy import ProxyCommand
        except ImportError as exc:  # pragma: no cover - dependency is declared
            raise ColabridgeError("paramiko is required to connect over SSH") from exc

        if not self.password:
            raise ColabridgeError("An SSH password is required.")

        proxy = (
            ProxyCommand(build_ssh_proxy_command(self.cloudflared_path, self.host))
            if self.cloudflared_path is not None
            else None
        )
        client = paramiko.SSHClient()
        client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        connect_kwargs: dict[str, Any] = {
            "hostname": self.host,
            "port": self.port,
            "username": self.username,
            "password": self.password,
            "look_for_keys": False,
            "allow_agent": False,
            "timeout": self.connect_timeout,
            "banner_timeout": self.connect_timeout,
            "auth_timeout": self.connect_timeout,
        }
        if proxy is not None:
            connect_kwargs["sock"] = proxy
        try:
            client.connect(**connect_kwargs)
        except paramiko.AuthenticationException as exc:
            _close_quietly(proxy)
            raise ColabridgeError(
                "SSH authentication failed. The Colab notebook may have been re-run "
                "(new password) or the tunnel expired."
            ) from exc
        except Exception as exc:  # noqa: BLE001 - normalize connection failures
            _close_quietly(proxy)
            raise ColabridgeError(
                f"Could not connect to Colab through {self.host}: {exc}. "
                "Check that the notebook bootstrap cell is still running and that the "
                "host and password are current."
            ) from exc
        transport = client.get_transport()
        if transport is not None and hasattr(transport, "set_keepalive"):
            transport.set_keepalive(15)
        self._client = client
        self._sock = proxy

    def _require_client(self) -> Any:
        if self._client is None:
            raise ColabridgeError("SSH client is not connected")
        return self._client

    @property
    def transport(self) -> Any:
        client = self._require_client()
        transport = client.get_transport()
        if transport is None:
            raise ColabridgeError("SSH transport is not available")
        return transport

    def run(self, command: str, *, timeout: float | None = None) -> CommandResult:
        client = self._require_client()
        try:
            stdin, stdout, stderr = client.exec_command(command, timeout=timeout)
            try:
                stdin.close()
            except Exception:  # noqa: BLE001 - stdin close is best effort
                pass
            out = stdout.read()
            err = stderr.read()
            exit_code = stdout.channel.recv_exit_status()
        except ColabridgeError:
            raise
        except Exception as exc:  # noqa: BLE001 - normalize channel failures
            raise ColabridgeError(f"SSH command failed: {exc}") from exc
        return CommandResult(
            exit_code=exit_code,
            stdout=_decode(out),
            stderr=_decode(err),
        )

    def run_stream(
        self,
        command: str,
        on_line: Callable[[str], None],
        *,
        timeout: float | None = None,
    ) -> int:
        client = self._require_client()
        try:
            stdin, stdout, stderr = client.exec_command(command, timeout=timeout)
            channel = stdout.channel
            channel.set_combine_stderr(True)
            try:
                stdin.close()
            except Exception:  # noqa: BLE001 - stdin close is best effort
                pass
            buffer = b""
            while True:
                data = channel.recv(4096)
                if not data:
                    break
                buffer += data
                while b"\n" in buffer:
                    line, buffer = buffer.split(b"\n", 1)
                    on_line(line.decode("utf-8", errors="replace").rstrip("\r"))
            if buffer:
                on_line(buffer.decode("utf-8", errors="replace").rstrip("\r"))
            return int(channel.recv_exit_status())
        except ColabridgeError:
            raise
        except Exception as exc:  # noqa: BLE001 - normalize channel failures
            raise ColabridgeError(f"SSH command failed: {exc}") from exc

    def open_direct_channel(
        self, remote_host: str, remote_port: int, timeout: float = 10.0
    ) -> Any:
        transport = self.transport
        try:
            return transport.open_channel(
                "direct-tcpip",
                (remote_host, int(remote_port)),
                ("127.0.0.1", 0),
                timeout=timeout,
            )
        except Exception as exc:  # noqa: BLE001 - normalize channel failures
            raise ColabridgeError(
                f"Could not open SSH channel to {remote_host}:{remote_port}: {exc}"
            ) from exc

    def close(self) -> None:
        client, self._client = self._client, None
        sock, self._sock = self._sock, None
        _close_quietly(client)
        _close_quietly(sock)

    def __enter__(self) -> "ParamikoSSH":
        self.connect()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def _decode(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _close_quietly(obj: Any) -> None:
    if obj is None:
        return
    try:
        obj.close()
    except Exception:  # noqa: BLE001 - cleanup must not mask the original error
        pass
