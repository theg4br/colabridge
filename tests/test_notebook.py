from __future__ import annotations

import json
from pathlib import Path

import pytest

from colabridge.notebook import write_notebook
from colabridge.notebook_template import (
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
    assert namespace["SSH_PORT"] == 2222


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


def test_notebook_prints_local_up_command_and_connection_json() -> None:
    all_code = "\n".join(_cell_source(cell) for cell in _cells("code"))
    assert "colabridge up --host {host} --password" in all_code
    assert '"password": SSH_PASSWORD' in all_code
    assert 'secrets.token_urlsafe(12)' in all_code
    assert "ssh://localhost:{int(ssh_port)}" in all_code
    assert "print(json.dumps(connection))" in all_code
    assert "run `colabridge` and paste that JSON" in all_code
