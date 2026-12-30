"""Shared test fakes: an in-memory Colab SSH backend and a fake OpenAI server."""

from __future__ import annotations

import base64
import http.server
import json
import re
import socket
import threading
from typing import Any

from colabridge.cloud.remote import (
    alive_pid_command,
    check_vllm_command,
    gpu_info_command,
    install_vllm_command,
    last_log_line_command,
    logs_command,
    read_server_metadata_command,
    stop_server_command,
)
from colabridge.core.config import DEFAULT_REMOTE_DIR
from colabridge.tunnel.ssh import CommandResult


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
        try:
            self.sock.shutdown(socket.SHUT_WR)
        except OSError:
            pass

    def close(self) -> None:
        self.closed = True
        try:
            self.sock.close()
        except OSError:
            pass


class FakeBackend:
    """In-memory implementation of SSHBackend for orchestration and CLI tests."""

    def __init__(
        self,
        *,
        installed: bool = False,
        version: str = "0.9.0",
        gpu: str = "Tesla T4, 15360 MiB",
        http_port: int | None = None,
        remote_dir: str = DEFAULT_REMOTE_DIR,
    ) -> None:
        self.installed = installed
        self.version = version
        self.gpu = gpu
        self.connected = False
        self.closed = False
        self.remote_dir = remote_dir
        self.server_info: str | None = None
        self.pid: str | None = None
        self.log_text = "INFO starting vLLM\nDownloading model weights\n"
        self.last_line = "Downloading model weights"
        self.install_exit = 0
        self.start_exit = 0
        self.kill_after_start = False
        self.commands: list[str] = []
        self.started_commands: list[str] = []
        self.streamed_commands: list[str] = []
        self.stopped = 0
        self.http_port = http_port
        self.channel_targets: list[tuple[str, int]] = []

    def connect(self) -> None:
        self.connected = True

    def close(self) -> None:
        self.closed = True

    def run(self, command: str, *, timeout: float | None = None) -> CommandResult:
        self.commands.append(command)
        if command == gpu_info_command():
            return CommandResult(0, f"{self.gpu}\n" if self.gpu else "", "")
        if command == check_vllm_command():
            if self.installed:
                return CommandResult(0, f"{self.version}\n", "")
            return CommandResult(1, "", "")
        if command == read_server_metadata_command(self.remote_dir):
            return CommandResult(0, self.server_info or "", "")
        if command == alive_pid_command(self.remote_dir):
            if self.pid:
                return CommandResult(0, f"{self.pid}\n", "")
            return CommandResult(1, "", "")
        if command == stop_server_command(self.remote_dir):
            self.stopped += 1
            self.pid = None
            self.server_info = None
            return CommandResult(0, "stopped\n", "")
        if command == last_log_line_command(self.remote_dir):
            return CommandResult(0, f"{self.last_line}\n", "")
        if command == logs_command(100, self.remote_dir):
            return CommandResult(0, self.log_text, "")
        if command.startswith("tail -n "):
            return CommandResult(0, self.log_text, "")
        if command.startswith("set -euo pipefail"):
            if self.start_exit != 0:
                return CommandResult(self.start_exit, "", "start failed")
            match = re.search(r"printf '%s' (\S+) \| base64 -d > server\.json", command)
            assert match is not None
            self.server_info = base64.b64decode(match.group(1)).decode("utf-8")
            self.pid = None if self.kill_after_start else "4321"
            self.started_commands.append(command)
            return CommandResult(0, "VLLM_PID=4321\n", "")
        return CommandResult(0, "", "")

    def run_stream(
        self,
        command: str,
        on_line: Any,
        *,
        timeout: float | None = None,
    ) -> int:
        self.commands.append(command)
        self.streamed_commands.append(command)
        if command == install_vllm_command():
            on_line("Collecting vllm")
            on_line("Successfully installed vllm")
            if self.install_exit != 0:
                return self.install_exit
            self.installed = True
            return 0
        return 0

    def open_direct_channel(
        self, remote_host: str, remote_port: int, timeout: float = 10.0
    ) -> Any:
        self.channel_targets.append((remote_host, remote_port))
        if self.http_port is None:
            raise RuntimeError("no fake remote service")
        sock = socket.create_connection(("127.0.0.1", self.http_port), timeout=5)
        return SocketChannel(sock)


class FakeOpenAIServer:
    """Minimal HTTP server emulating vLLM's /health and /v1/chat/completions."""

    def __init__(
        self,
        *,
        healthy: bool = True,
        status_sequence: list[int] | None = None,
        chat_chunks: list[str] | None = None,
        chat_status: int = 200,
    ) -> None:
        self.requests: list[dict[str, Any]] = []
        self.healthy = healthy
        self.status_sequence = list(status_sequence or [])
        self.chat_chunks = chat_chunks or ["Hello", " world", "!"]
        self.chat_status = chat_status
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                pass

            def _send(
                self, status: int, body: bytes, content_type: str = "application/json"
            ) -> None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                if body:
                    self.wfile.write(body)
                self.close_connection = True

            def do_GET(self) -> None:  # noqa: N802
                outer.requests.append(
                    {
                        "method": "GET",
                        "path": self.path,
                        "headers": dict(self.headers),
                        "body": None,
                    }
                )
                if self.path == "/health":
                    if outer.status_sequence:
                        status = outer.status_sequence.pop(0)
                    else:
                        status = 200 if outer.healthy else 503
                    self._send(status, b"")
                else:
                    self._send(404, b'{"error": "not found"}')

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0") or 0)
                raw = self.rfile.read(length)
                payload = json.loads(raw) if raw else {}
                outer.requests.append(
                    {
                        "method": "POST",
                        "path": self.path,
                        "headers": dict(self.headers),
                        "body": raw,
                        "json": payload,
                    }
                )
                if self.path != "/v1/chat/completions":
                    self._send(404, b'{"error": "not found"}')
                    return
                if outer.chat_status != 200:
                    self._send(
                        outer.chat_status,
                        json.dumps({"error": {"message": "fake failure"}}).encode(),
                    )
                    return
                if payload.get("stream"):
                    parts = []
                    for chunk in outer.chat_chunks:
                        event = {
                            "id": "chatcmpl-fake",
                            "object": "chat.completion.chunk",
                            "model": payload.get("model"),
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {"content": chunk},
                                    "finish_reason": None,
                                }
                            ],
                        }
                        parts.append("data: " + json.dumps(event) + "\n\n")
                    parts.append("data: [DONE]\n\n")
                    self._send(
                        200, "".join(parts).encode(), content_type="text/event-stream"
                    )
                else:
                    content = "".join(outer.chat_chunks)
                    response = {
                        "id": "chatcmpl-fake",
                        "object": "chat.completion",
                        "model": payload.get("model"),
                        "choices": [
                            {
                                "index": 0,
                                "message": {
                                    "role": "assistant",
                                    "content": content,
                                },
                                "finish_reason": "stop",
                            }
                        ],
                    }
                    self._send(200, json.dumps(response).encode())

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.port = int(self.server.server_address[1])
        self.thread = threading.Thread(
            target=self.server.serve_forever,
            kwargs={"poll_interval": 0.05},
            daemon=True,
        )

    def __enter__(self) -> "FakeOpenAIServer":
        self.thread.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2.0)
