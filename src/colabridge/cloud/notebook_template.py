"""Source of the self-contained Colab notebook and nbformat helpers.

The notebook only boots SSH access (sshd + cloudflared quick tunnel). Model installation
and serving are driven from the local CLI over that SSH connection.
"""

from __future__ import annotations

import json
from typing import Any

CONFIG_START = "# >>> colabridge config"
CONFIG_END = "# <<< colabridge config"
CLOUD_CONNECTION_MARKER = "COLABRIDGE_CONNECTION_JSON="
DEFAULT_SSH_PORT = 2223

INTRO_MD = """# Colabridge: Colab GPU access from your local machine

This notebook turns a Colab GPU runtime into an SSH-accessible server and exposes it
through a [cloudflared](https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/)
quick tunnel.

> Tip: `colabridge` can also create or reuse a Colab GPU runtime automatically through
> Google's official Colab API after a one-time `colabridge auth` setup. See the README's
> "Automatic Colab access" section. This notebook remains the manual fallback.

1. Choose your runtime (**Runtime -> Change runtime type -> GPU**).
2. Optionally edit the config cell (`SSH_PASSWORD`, `SSH_PORT`).
3. Run the config cell, the helper definitions cell, and the bootstrap cell.
4. On your local machine, run `colabridge` (no arguments) and paste the Connection JSON
   printed at the end. It guides you through model/runtime selection and opens a chat
   terminal.

The tunnel hostname and password are ephemeral: re-running the bootstrap cell creates new
ones. Keep this browser tab open while using the GPU.
"""

CONFIG_MD = """## 1. Configuration

Leave `SSH_PASSWORD` empty to generate a random password at runtime. Run this cell before
the bootstrap cell.
"""

HELPERS_MD = """## 2. Helper definitions

This cell only defines functions. Run it once; then run the bootstrap cell.
"""

BOOTSTRAP_MD = """## 3. Start SSH + tunnel

Installs `openssh-server` and `cloudflared` if needed, starts sshd on localhost, opens the
quick tunnel, and prints the connection details plus a ready-to-run local command. This
cell can take a minute on a fresh runtime.
"""

AFTER_MD = """## 4. Next steps

On your local machine run:

```bash
colabridge
```

Paste the Connection JSON printed above. The wizard installs vLLM on this Colab VM, lets
you choose a model and runtime, forwards the OpenAI-compatible API to
`http://127.0.0.1:8000/v1`, and opens an interactive chat terminal.

For scripted or non-interactive use, run the `colabridge up ...` command printed above, or
pass any HuggingFace model ID with `--model`.
"""

KEEPALIVE_MD = """## Optional: keep the runtime alive

Colab disconnects idle runtimes. Running the next cell keeps this runtime active until you
interrupt it or close the tab (subject to Colab's own session limits).
"""

CONFIG_CODE = f"""{CONFIG_START}
# Leave SSH_PASSWORD empty to generate a random password at runtime.
SSH_PASSWORD = ""
SSH_PORT = {DEFAULT_SSH_PORT}
{CONFIG_END}
"""

HELPERS_CODE = r'''import json
import os
import re
import secrets
import shlex
import socket
import subprocess
import time
from pathlib import Path

WORK_DIR = Path("/content/colabridge")
TUNNEL_URL_RE = re.compile(r"https://([a-zA-Z0-9-]+\.trycloudflare\.com)")


def run(cmd, check=True):
    """Run a command (string -> shell, list -> direct) and return the completed process."""
    result = subprocess.run(
        cmd, shell=isinstance(cmd, str), text=True, capture_output=True
    )
    if check and result.returncode != 0:
        raise RuntimeError(
            f"Command failed ({result.returncode}): {cmd}\n{result.stdout}\n{result.stderr}"
        )
    return result


def extract_tunnel_hostname(text):
    """Return the last *.trycloudflare.com hostname found in cloudflared output."""
    matches = TUNNEL_URL_RE.findall(text)
    return matches[-1] if matches else None


def build_sshd_config(ssh_port, pid_file):
    """Build a dedicated sshd config bound to localhost for the colabridge session."""
    return "\n".join(
        [
            f"Port {int(ssh_port)}",
            "ListenAddress 127.0.0.1",
            "HostKey /etc/ssh/ssh_host_rsa_key",
            "HostKey /etc/ssh/ssh_host_ecdsa_key",
            "HostKey /etc/ssh/ssh_host_ed25519_key",
            "PermitRootLogin yes",
            "PasswordAuthentication yes",
            "KbdInteractiveAuthentication no",
            "UsePAM no",
            "PrintMotd no",
            f"PidFile {pid_file}",
        ]
    ) + "\n"


def stop_pid_file(pid_file):
    """Terminate the process referenced by pid_file (if any) and remove the file."""
    pid_file = Path(pid_file)
    if pid_file.exists():
        try:
            pid = int(pid_file.read_text().strip())
            os.kill(pid, 15)
            for _ in range(20):
                try:
                    os.kill(pid, 0)
                except ProcessLookupError:
                    break
                time.sleep(0.1)
            else:
                try:
                    os.kill(pid, 9)
                except (ProcessLookupError, PermissionError, OSError):
                    pass
        except (ValueError, ProcessLookupError, PermissionError, OSError):
            pass
        pid_file.unlink(missing_ok=True)


def ensure_openssh():
    if not Path("/usr/sbin/sshd").exists():
        print("Installing openssh-server...")
        run(
            "apt-get update -qq && "
            "DEBIAN_FRONTEND=noninteractive apt-get install -y -qq openssh-server"
        )
    sshd_dir = Path("/run/sshd")
    sshd_dir.mkdir(parents=True, exist_ok=True)
    try:
        sshd_dir.chmod(0o755)
    except OSError:
        pass
    run("ssh-keygen -A")


def _port_in_use(port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.2)
        return sock.connect_ex(("127.0.0.1", int(port))) == 0


def start_sshd(ssh_port, password):
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    pid_file = WORK_DIR / "sshd.pid"
    log_path = WORK_DIR / "sshd.log"
    stop_pid_file(pid_file)
    if _port_in_use(ssh_port):
        raise RuntimeError(
            f"Port {ssh_port} is already in use on this Colab VM; "
            "set SSH_PORT to another port in the config cell and rerun."
        )
    # chpasswd reads "user:password" from stdin, so the password is never shell-interpolated.
    subprocess.run(["chpasswd"], input=f"root:{password}\n", text=True, check=True)
    config_path = WORK_DIR / "sshd_config"
    config_path.write_text(build_sshd_config(ssh_port, pid_file))
    check = run(["/usr/sbin/sshd", "-t", "-f", str(config_path)], check=False)
    if check.returncode != 0:
        raise RuntimeError(f"Invalid sshd config:\n{check.stdout}\n{check.stderr}".strip())
    log_path.write_text("")
    # Run sshd in the foreground (-D) with errors on stderr (-e) so startup failures are
    # captured in sshd.log instead of being hidden by daemonization.
    with open(log_path, "ab") as log_fh:
        proc = subprocess.Popen(
            ["/usr/sbin/sshd", "-D", "-e", "-f", str(config_path)],
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
    pid_file.write_text(str(proc.pid))
    deadline = time.time() + 5
    while time.time() < deadline:
        if proc.poll() is not None:
            pid_file.unlink(missing_ok=True)
            detail = log_path.read_text(errors="ignore")[-2000:].strip()
            if detail:
                raise RuntimeError(f"sshd exited during startup:\n{detail}")
            raise RuntimeError(
                f"sshd did not start; check that port {ssh_port} is free and retry"
            )
        if _port_in_use(ssh_port):
            return pid_file
        time.sleep(0.1)
    detail = log_path.read_text(errors="ignore")[-2000:].strip()
    stop_pid_file(pid_file)
    message = f"sshd did not start listening on 127.0.0.1:{ssh_port}"
    if detail:
        message += f":\n{detail}"
    raise RuntimeError(message)


def ensure_cloudflared():
    binary = WORK_DIR / "bin" / "cloudflared"
    if binary.exists():
        return binary
    binary.parent.mkdir(parents=True, exist_ok=True)
    arch = "arm64" if os.uname().machine in ("aarch64", "arm64") else "amd64"
    url = (
        "https://github.com/cloudflare/cloudflared/releases/latest/download/"
        f"cloudflared-linux-{arch}"
    )
    print("Downloading cloudflared...")
    run(["curl", "-fsSL", "-o", str(binary), url])
    binary.chmod(0o755)
    return binary


def start_tunnel(ssh_port):
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    pid_file = WORK_DIR / "cloudflared.pid"
    stop_pid_file(pid_file)
    log_path = WORK_DIR / "cloudflared.log"
    log_path.write_text("")
    binary = ensure_cloudflared()
    with open(log_path, "ab") as log_fh:
        proc = subprocess.Popen(
            [
                str(binary),
                "tunnel",
                "--no-autoupdate",
                "--url",
                f"ssh://localhost:{int(ssh_port)}",
            ],
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
    pid_file.write_text(str(proc.pid))
    deadline = time.time() + 60
    while time.time() < deadline:
        host = extract_tunnel_hostname(log_path.read_text(errors="ignore"))
        if host:
            return host
        if proc.poll() is not None:
            raise RuntimeError(
                "cloudflared exited early:\n"
                + log_path.read_text(errors="ignore")[-2000:]
            )
        time.sleep(1)
    raise RuntimeError(f"Timed out waiting for the cloudflared tunnel; see {log_path}")
'''

BOOTSTRAP_CODE = r'''SSH_PASSWORD = SSH_PASSWORD or secrets.token_urlsafe(12)

ensure_openssh()
start_sshd(SSH_PORT, SSH_PASSWORD)
host = start_tunnel(SSH_PORT)

connection = {
    "host": host,
    "user": "root",
    "password": SSH_PASSWORD,
    "ssh_port": int(SSH_PORT),
}

print("Colabridge SSH tunnel is ready. Keep this Colab tab open while using the GPU.\n")
print("Connection JSON (copy this line):")
print(json.dumps(connection))
print("\nOn your local machine, run `colabridge` and paste that JSON when asked.")
print("\nOr start directly with:")
print(
    f"colabridge up --host {host} --password {shlex.quote(SSH_PASSWORD)}"
    " --preset qwen2.5-3b --chat"
)
'''

KEEPALIVE_CODE = (
    r'''# Optional: run this cell to keep the Colab runtime active while you use the GPU.
import time

print("Keeping the Colab runtime alive. Interrupt this cell to stop.")
while True:
    time.sleep(60)
'''
)


def cloud_bootstrap_code(ssh_port: int | None = None) -> str:
    """Return Python code that boots SSH + cloudflared on a runtime via the Colab API.

    The code reuses the notebook helper definitions and prints the connection JSON after
    a stable marker so the local CLI can parse it from MCP ``execute_code`` stdout.
    """
    port_value = DEFAULT_SSH_PORT if ssh_port is None else int(ssh_port)
    lines = [
        HELPERS_CODE.rstrip(),
        "",
        "import shutil",
        f"SSH_PORT = {port_value}",
        "SSH_PASSWORD = secrets.token_urlsafe(16)",
        "ensure_openssh()",
        "stop_pid_file(WORK_DIR / 'sshd.pid')",
        "if _port_in_use(SSH_PORT):",
        "    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as _sock:",
        "        _sock.bind(('127.0.0.1', 0))",
        "        SSH_PORT = _sock.getsockname()[1]",
        "start_sshd(SSH_PORT, SSH_PASSWORD)",
        "host = start_tunnel(SSH_PORT)",
        "connection = {",
        '    "host": host,',
        '    "user": "root",',
        '    "password": SSH_PASSWORD,',
        '    "ssh_port": int(SSH_PORT),',
        "}",
        f'print("{CLOUD_CONNECTION_MARKER}" + json.dumps(connection))',
        "",
    ]
    return "\n".join(lines)


def tailscale_bootstrap_code(
    authkey: str,
    ssh_port: int | None = None,
    hostname: str | None = None,
) -> str:
    """Return Python code that boots SSH + userspace Tailscale on a Colab runtime.

    Writes the auth key to a temporary 0600 file passed via ``--authkey=file:...`` and
    removes it immediately after ``tailscale up`` so the key is not left in process args
    or on disk.
    """
    port_value = DEFAULT_SSH_PORT if ssh_port is None else int(ssh_port)
    node_name = hostname or "colabridge"
    lines = [
        HELPERS_CODE.rstrip(),
        "",
        "import shutil",
        f"SSH_PORT = {port_value}",
        f"TS_AUTHKEY = {authkey!r}",
        f"TS_HOSTNAME = {node_name!r}",
        "SSH_PASSWORD = secrets.token_urlsafe(16)",
        "ensure_openssh()",
        "stop_pid_file(WORK_DIR / 'sshd.pid')",
        "if _port_in_use(SSH_PORT):",
        "    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as _sock:",
        "        _sock.bind(('127.0.0.1', 0))",
        "        SSH_PORT = _sock.getsockname()[1]",
        "start_sshd(SSH_PORT, SSH_PASSWORD)",
        "if not shutil.which('tailscale') or not shutil.which('tailscaled'):",
        "    print('Installing Tailscale...')",
        "    subprocess.run(",
        "        ['sh', '-c', 'curl -fsSL https://tailscale.com/install.sh | sh'],",
        "        check=True,",
        "    )",
        "ts_dir = WORK_DIR / 'tailscale'",
        "ts_dir.mkdir(parents=True, exist_ok=True)",
        "ts_sock = WORK_DIR / 'tailscaled.sock'",
        "ts_log = WORK_DIR / 'tailscaled.log'",
        "stop_pid_file(WORK_DIR / 'tailscaled.pid')",
        "with open(ts_log, 'wb') as _log:",
        "    _proc = subprocess.Popen(",
        "        [",
        "            'tailscaled',",
        "            '--tun=userspace-networking',",
        "            f'--statedir={ts_dir}',",
        "            f'--socket={ts_sock}',",
        "        ],",
        "        stdout=_log,",
        "        stderr=subprocess.STDOUT,",
        "        stdin=subprocess.DEVNULL,",
        "        start_new_session=True,",
        "    )",
        "(WORK_DIR / 'tailscaled.pid').write_text(str(_proc.pid))",
        "for _ in range(40):",
        "    if ts_sock.exists():",
        "        break",
        "    time.sleep(0.25)",
        "if not ts_sock.exists():",
        "    raise RuntimeError('tailscaled socket did not appear in time.')",
        "key_file = WORK_DIR / '.ts_authkey'",
        "try:",
        "    _fd = os.open(key_file, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)",
        "    with os.fdopen(_fd, 'w', encoding='utf-8') as _kf:",
        "        _kf.write(TS_AUTHKEY)",
        "    subprocess.run(",
        "        [",
        "            'tailscale',",
        "            f'--socket={ts_sock}',",
        "            'up',",
        "            f'--authkey=file:{key_file}',",
        "            f'--hostname={TS_HOSTNAME}',",
        "            '--accept-routes=false',",
        "        ],",
        "        check=True,",
        "    )",
        "finally:",
        "    key_file.unlink(missing_ok=True)",
        "ts_ip = subprocess.check_output(",
        "    ['tailscale', f'--socket={ts_sock}', 'ip', '-4'], text=True",
        ").strip().splitlines()[0].strip()",
        "connection = {",
        '    "host": ts_ip,',
        '    "user": "root",',
        '    "password": SSH_PASSWORD,',
        '    "ssh_port": int(SSH_PORT),',
        '    "transport": "tailscale",',
        "}",
        f'print("{CLOUD_CONNECTION_MARKER}" + json.dumps(connection))',
        "",
    ]
    return "\n".join(lines)


def render_config_code(
    password: str | None = None, ssh_port: int | None = None
) -> str:
    """Render the config cell source with optional injected values."""
    password_value = "" if password is None else password
    port_value = DEFAULT_SSH_PORT if ssh_port is None else int(ssh_port)
    return "\n".join(
        [
            CONFIG_START,
            "# Leave SSH_PASSWORD empty to generate a random password at runtime.",
            f"SSH_PASSWORD = {password_value!r}",
            f"SSH_PORT = {port_value}",
            CONFIG_END,
            "",
        ]
    )


def _source_lines(text: str) -> list[str]:
    return text.splitlines(keepends=True)


def markdown_cell(text: str) -> dict[str, Any]:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": _source_lines(text),
    }


def code_cell(text: str) -> dict[str, Any]:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": _source_lines(text),
    }


def build_notebook(
    password: str | None = None, ssh_port: int | None = None
) -> dict[str, Any]:
    """Build the nbformat 4.5 notebook structure."""
    cells = [
        markdown_cell(INTRO_MD),
        markdown_cell(CONFIG_MD),
        code_cell(render_config_code(password, ssh_port)),
        markdown_cell(HELPERS_MD),
        code_cell(HELPERS_CODE),
        markdown_cell(BOOTSTRAP_MD),
        code_cell(BOOTSTRAP_CODE),
        markdown_cell(AFTER_MD),
        markdown_cell(KEEPALIVE_MD),
        code_cell(KEEPALIVE_CODE),
    ]
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python"},
            "colab": {"provenance": []},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def notebook_json(password: str | None = None, ssh_port: int | None = None) -> str:
    """Serialize the notebook with stable formatting."""
    return json.dumps(build_notebook(password, ssh_port), indent=1, ensure_ascii=False) + "\n"
