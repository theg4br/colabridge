from __future__ import annotations

from pathlib import Path
from typing import Any

import paramiko
import pytest

from colabridge.core.errors import ColabridgeError
from colabridge.tunnel.ssh import CommandResult, ParamikoSSH


class FakeProxy:
    instances: list["FakeProxy"] = []

    def __init__(self, command_line: str) -> None:
        self.command_line = command_line
        self.closed = False
        FakeProxy.instances.append(self)

    def close(self) -> None:
        self.closed = True


class FakeChannel:
    def __init__(self, chunks: list[bytes], exit_code: int = 0) -> None:
        self._chunks = list(chunks)
        self.exit_code = exit_code
        self.combined = False

    def set_combine_stderr(self, value: bool) -> None:
        self.combined = value

    def recv(self, size: int) -> bytes:
        return self._chunks.pop(0) if self._chunks else b""

    def recv_exit_status(self) -> int:
        return self.exit_code


class FakeStream:
    def __init__(self, data: bytes, channel: FakeChannel) -> None:
        self._data = data
        self.channel = channel

    def read(self) -> bytes:
        return self._data


class FakeStdin:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


class FakeTransport:
    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def open_channel(self, kind: str, dest: tuple, src: tuple, timeout: float | None = None) -> Any:
        self.calls.append((kind, dest, src, timeout))
        return "channel-object"


class FakeSSHClient:
    instances: list["FakeSSHClient"] = []
    connect_error: Exception | None = None
    exec_handler: Any = None
    channel_chunks: list[bytes] = []
    channel_exit_code: int = 0
    exec_error: Exception | None = None

    def __init__(self) -> None:
        self.policy = None
        self.connect_kwargs: dict | None = None
        self.closed = False
        self.transport = FakeTransport()
        self.commands: list[str] = []
        self.stdin = FakeStdin()
        self.channel = FakeChannel(self.channel_chunks, self.channel_exit_code)
        FakeSSHClient.instances.append(self)

    def set_missing_host_key_policy(self, policy: Any) -> None:
        self.policy = policy

    def connect(self, **kwargs: Any) -> None:
        self.connect_kwargs = kwargs
        if FakeSSHClient.connect_error is not None:
            raise FakeSSHClient.connect_error

    def exec_command(self, command: str, timeout: float | None = None) -> tuple:
        self.commands.append(command)
        if FakeSSHClient.exec_error is not None:
            raise FakeSSHClient.exec_error
        return (
            self.stdin,
            FakeStream(b"out-data", self.channel),
            FakeStream(b"err-data", self.channel),
        )

    def get_transport(self) -> FakeTransport:
        return self.transport

    def close(self) -> None:
        self.closed = True


@pytest.fixture
def fake_paramiko(monkeypatch: pytest.MonkeyPatch) -> type[FakeSSHClient]:
    FakeProxy.instances = []
    FakeSSHClient.instances = []
    FakeSSHClient.connect_error = None
    FakeSSHClient.exec_handler = None
    FakeSSHClient.channel_chunks = []
    FakeSSHClient.channel_exit_code = 0
    FakeSSHClient.exec_error = None
    monkeypatch.setattr(paramiko, "SSHClient", FakeSSHClient)
    monkeypatch.setattr(paramiko.proxy, "ProxyCommand", FakeProxy)
    return FakeSSHClient


def make_ssh() -> ParamikoSSH:
    return ParamikoSSH(
        host="https://abc.trycloudflare.com",
        password="secret",
        cloudflared_path=Path("/usr/local/bin/cloudflared"),
    )


def test_connect_uses_proxy_command_and_password(fake_paramiko: type[FakeSSHClient]) -> None:
    ssh = make_ssh()
    ssh.connect()
    assert ssh.host == "abc.trycloudflare.com"
    client = fake_paramiko.instances[-1]
    assert client.connect_kwargs is not None
    assert client.connect_kwargs["username"] == "root"
    assert client.connect_kwargs["password"] == "secret"
    assert client.connect_kwargs["look_for_keys"] is False
    assert client.connect_kwargs["allow_agent"] is False
    assert client.connect_kwargs["sock"] is FakeProxy.instances[-1]
    assert FakeProxy.instances[-1].command_line == (
        "/usr/local/bin/cloudflared access ssh --hostname abc.trycloudflare.com"
    )
    ssh.close()
    assert client.closed is True
    assert FakeProxy.instances[-1].closed is True


def test_connect_auth_failure(fake_paramiko: type[FakeSSHClient]) -> None:
    fake_paramiko.connect_error = paramiko.AuthenticationException("denied")
    ssh = make_ssh()
    with pytest.raises(ColabridgeError, match="authentication failed"):
        ssh.connect()
    assert FakeProxy.instances[-1].closed is True
    with pytest.raises(ColabridgeError, match="not connected"):
        ssh.run("echo hi")


def test_connect_generic_failure(fake_paramiko: type[FakeSSHClient]) -> None:
    fake_paramiko.connect_error = OSError("network down")
    ssh = make_ssh()
    with pytest.raises(ColabridgeError, match="Could not connect to Colab"):
        ssh.connect()
    assert FakeProxy.instances[-1].closed is True


def test_connect_requires_password(fake_paramiko: type[FakeSSHClient]) -> None:
    ssh = ParamikoSSH("abc.trycloudflare.com", "", "/usr/bin/cloudflared")
    with pytest.raises(ColabridgeError, match="password is required"):
        ssh.connect()
    assert FakeProxy.instances == []


def test_invalid_host_rejected_before_connecting() -> None:
    with pytest.raises(ColabridgeError, match="Invalid tunnel host"):
        ParamikoSSH("bad host", "pw", "/usr/bin/cloudflared")


def test_run_returns_result(fake_paramiko: type[FakeSSHClient]) -> None:
    ssh = make_ssh()
    ssh.connect()
    client = fake_paramiko.instances[-1]
    result = ssh.run("echo hi", timeout=5)
    assert result == CommandResult(exit_code=0, stdout="out-data", stderr="err-data")
    assert result.ok is True
    assert client.commands == ["echo hi"]
    assert client.stdin.closed is True


def test_run_nonzero_exit(fake_paramiko: type[FakeSSHClient]) -> None:
    fake_paramiko.channel_exit_code = 2
    ssh = make_ssh()
    ssh.connect()
    result = ssh.run("false")
    assert result.exit_code == 2
    assert result.ok is False


def test_run_wraps_transport_errors(fake_paramiko: type[FakeSSHClient]) -> None:
    fake_paramiko.exec_error = RuntimeError("channel closed")
    ssh = make_ssh()
    ssh.connect()
    with pytest.raises(ColabridgeError, match="SSH command failed"):
        ssh.run("echo hi")


def test_run_stream_emits_lines_and_returns_exit_code(fake_paramiko: type[FakeSSHClient]) -> None:
    fake_paramiko.channel_chunks = [b"line one\npart", b"ial\r\nlast line"]
    fake_paramiko.channel_exit_code = 7
    ssh = make_ssh()
    ssh.connect()
    lines: list[str] = []
    code = ssh.run_stream("pip install vllm", lines.append)
    assert lines == ["line one", "partial", "last line"]
    assert code == 7
    assert fake_paramiko.instances[-1].channel.combined is True


def test_open_direct_channel(fake_paramiko: type[FakeSSHClient]) -> None:
    ssh = make_ssh()
    ssh.connect()
    channel = ssh.open_direct_channel("127.0.0.1", 8000)
    assert channel == "channel-object"
    transport = fake_paramiko.instances[-1].transport
    assert transport.calls == [
        ("direct-tcpip", ("127.0.0.1", 8000), ("127.0.0.1", 0), 10.0)
    ]


def test_context_manager(fake_paramiko: type[FakeSSHClient]) -> None:
    with make_ssh():
        assert fake_paramiko.instances[-1].closed is False
    assert fake_paramiko.instances[-1].closed is True


def test_connect_direct_without_cloudflared(fake_paramiko: type[FakeSSHClient]) -> None:
    ssh = ParamikoSSH("100.64.0.10", "pw", None, port=2223)
    ssh.connect()
    client = fake_paramiko.instances[-1]
    assert client.connect_kwargs["hostname"] == "100.64.0.10"
    assert client.connect_kwargs["port"] == 2223
    assert "sock" not in client.connect_kwargs
    ssh.close()
