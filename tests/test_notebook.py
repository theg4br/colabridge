from __future__ import annotations

import json
from pathlib import Path

import pytest

from colabridge.cloud.notebook import write_notebook
from colabridge.cloud.notebook_template import (
    CONFIG_END,
    CONFIG_START,
    build_notebook,
    notebook_json,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
REPO_NOTEBOOK = REPO_ROOT / "notebooks" / "colabridge.ipynb"


def _cells(kind: str | None = None) -> list[dict]:
    cells = build_notebook()["cells"]
    if kind is None:
        return cells
    return [cell for cell in cells if cell["cell_type"] == kind]


def _cell_source(cell: dict) -> str:
    return "".join(cell["source"])


def _helpers_namespace() -> dict:
    helpers = next(
        cell for cell in _cells("code") if "def extract_tunnel_hostname" in _cell_source(cell)
    )
    namespace: dict = {}
    exec(_cell_source(helpers), namespace)
    return namespace


def test_build_notebook_is_valid_nbformat() -> None:
    notebook = build_notebook()
    assert notebook["nbformat"] == 4
    assert notebook["nbformat_minor"] == 5
    assert notebook["metadata"]["kernelspec"]["name"] == "python3"
    assert notebook["cells"][0]["cell_type"] == "markdown"
    json.loads(notebook_json())


@pytest.mark.parametrize("cell", _cells("code"), ids=lambda c: _cell_source(c).splitlines()[0])
def test_all_code_cells_compile(cell: dict) -> None:
    source = _cell_source(cell)
    compile(source, "<notebook>", "exec")


def test_config_cell_has_markers_and_defaults() -> None:
    source = _cell_source(_cells("code")[0])
    assert CONFIG_START in source
    assert CONFIG_END in source
    namespace: dict = {}
    exec(source, namespace)
    assert namespace["SSH_PASSWORD"] == ""
    assert namespace["SSH_PORT"] == 2223


def test_config_injection_handles_quotes() -> None:
    notebook = build_notebook(password="p'a\"ss\\word", ssh_port=2200)
    source = _cell_source(notebook["cells"][2])
    namespace: dict = {}
    exec(source, namespace)
    assert namespace["SSH_PASSWORD"] == "p'a\"ss\\word"
    assert namespace["SSH_PORT"] == 2200


def test_repo_notebook_is_in_sync_with_template() -> None:
    assert REPO_NOTEBOOK.exists(), "notebooks/colabridge.ipynb is missing"
    assert REPO_NOTEBOOK.read_text(encoding="utf-8") == notebook_json()


def test_write_notebook_creates_parent_directories(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "colab.ipynb"
    result = write_notebook(target, password="secret", ssh_port=2223)
    assert result == target
    notebook = json.loads(target.read_text(encoding="utf-8"))
    assert CONFIG_START in _cell_source(notebook["cells"][2])
    assert "SSH_PASSWORD = 'secret'" in _cell_source(notebook["cells"][2])
    assert "SSH_PORT = 2223" in _cell_source(notebook["cells"][2])


def test_extract_tunnel_hostname_from_cloudflared_log() -> None:
    ns = _helpers_namespace()
    extract = ns["extract_tunnel_hostname"]
    log = (
        "INF Thank you for trying Cloudflare Tunnel.\n"
        "INF Requesting new quick Tunnel on trycloudflare.com...\n"
        "INF |  https://brave-tiger-abc-123.trycloudflare.com  |\n"
        "INF Registered tunnel connection\n"
    )
    assert extract(log) == "brave-tiger-abc-123.trycloudflare.com"
    assert extract("no url here") is None
    two = "https://first-1.trycloudflare.com\nhttps://second-2.trycloudflare.com\n"
    assert extract(two) == "second-2.trycloudflare.com"


def test_build_sshd_config() -> None:
    ns = _helpers_namespace()
    config = ns["build_sshd_config"](2222, "/content/colabridge/sshd.pid")
    lines = config.splitlines()
    assert "Port 2222" in lines
    assert "ListenAddress 127.0.0.1" in lines
    assert "PermitRootLogin yes" in lines
    assert "PasswordAuthentication yes" in lines
    assert "UsePAM no" in lines
    assert "PidFile /content/colabridge/sshd.pid" in lines
    assert config.endswith("\n")


def _fake_sshd_env(
    ns: dict,
    *,
    config_check_returncode: int = 0,
    config_check_stderr: str = "",
    popen_poll: int | None = None,
    popen_writes: bytes = b"",
) -> dict:
    from types import SimpleNamespace

    state: dict = {"runs": [], "popens": []}

    def fake_run(cmd: list[str], **kwargs: object) -> SimpleNamespace:
        state["runs"].append(cmd)
        if "-t" in cmd:
            return SimpleNamespace(
                returncode=config_check_returncode,
                stdout="",
                stderr=config_check_stderr,
            )
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    class FakeProc:
        pid = 4321

        def poll(self) -> int | None:
            return popen_poll

    def fake_popen(cmd: list[str], **kwargs: object) -> FakeProc:
        state["popens"].append(cmd)
        if popen_writes:
            kwargs["stdout"].write(popen_writes)  # type: ignore[union-attr]
        return FakeProc()

    ns["subprocess"] = SimpleNamespace(
        run=fake_run, Popen=fake_popen, DEVNULL=-3, STDOUT=-2
    )
    return state


def test_start_sshd_runs_foreground_and_writes_pid(tmp_path: Path) -> None:
    ns = _helpers_namespace()
    ns["WORK_DIR"] = tmp_path
    calls = {"count": 0}

    def port_in_use(port: int) -> bool:
        calls["count"] += 1
        return calls["count"] > 1

    ns["_port_in_use"] = port_in_use
    state = _fake_sshd_env(ns)

    pid_file = ns["start_sshd"](2222, "secret")

    assert pid_file == tmp_path / "sshd.pid"
    assert pid_file.read_text() == "4321"
    assert (tmp_path / "sshd_config").exists()
    assert (tmp_path / "sshd.log").exists()
    assert state["runs"][0] == ["chpasswd"]
    assert state["runs"][1] == [
        "/usr/sbin/sshd",
        "-t",
        "-f",
        str(tmp_path / "sshd_config"),
    ]
    assert state["popens"] == [
        [
            "/usr/sbin/sshd",
            "-D",
            "-e",
            "-f",
            str(tmp_path / "sshd_config"),
        ]
    ]


def test_start_sshd_reports_log_when_process_exits(tmp_path: Path) -> None:
    ns = _helpers_namespace()
    ns["WORK_DIR"] = tmp_path
    ns["_port_in_use"] = lambda port: False
    _fake_sshd_env(
        ns,
        popen_poll=1,
        popen_writes=b"Bind to port 2222 on 127.0.0.1 failed: Address already in use\n",
    )

    with pytest.raises(RuntimeError, match="sshd exited during startup") as excinfo:
        ns["start_sshd"](2222, "secret")
    assert "Bind to port 2222" in str(excinfo.value)
    assert not (tmp_path / "sshd.pid").exists()


def test_start_sshd_rejects_busy_port(tmp_path: Path) -> None:
    ns = _helpers_namespace()
    ns["WORK_DIR"] = tmp_path
    ns["_port_in_use"] = lambda port: True

    with pytest.raises(RuntimeError, match="Port 2222 is already in use"):
        ns["start_sshd"](2222, "secret")


def test_start_sshd_reports_invalid_config(tmp_path: Path) -> None:
    ns = _helpers_namespace()
    ns["WORK_DIR"] = tmp_path
    ns["_port_in_use"] = lambda port: False
    _fake_sshd_env(
        ns, config_check_returncode=255, config_check_stderr="bad configuration option"
    )

    with pytest.raises(RuntimeError, match="Invalid sshd config") as excinfo:
        ns["start_sshd"](2222, "secret")
    assert "bad configuration option" in str(excinfo.value)


def test_notebook_prints_local_up_command_and_connection_json() -> None:
    all_code = "\n".join(_cell_source(cell) for cell in _cells("code"))
    assert "colabridge up --host {host} --password" in all_code
    assert '"password": SSH_PASSWORD' in all_code
    assert 'secrets.token_urlsafe(12)' in all_code
    assert "ssh://localhost:{int(ssh_port)}" in all_code
    assert "print(json.dumps(connection))" in all_code
    assert "run `colabridge` and paste that JSON" in all_code


def test_cloud_bootstrap_code_picks_free_port_when_busy() -> None:
    from colabridge.cloud.notebook_template import cloud_bootstrap_code

    code = cloud_bootstrap_code(ssh_port=2222)
    assert "if _port_in_use(SSH_PORT):" in code
    assert "_sock.bind(('127.0.0.1', 0))" in code
    compile(code, "<cloud_bootstrap>", "exec")


def test_tailscale_bootstrap_code_compiles_and_cleans_authkey() -> None:
    from colabridge.cloud.notebook_template import tailscale_bootstrap_code

    code = tailscale_bootstrap_code("tskey-auth-example", ssh_port=2223, hostname="colab-test")
    compile(code, "<tailscale_bootstrap>", "exec")
    assert "import shutil" in code
    assert "--tun=userspace-networking" in code
    assert "key_file.unlink(missing_ok=True)" in code
    assert '"transport": "tailscale"' in code
    assert "colab-test" in code
