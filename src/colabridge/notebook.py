"""Write a configured Colab notebook for colabridge."""

from __future__ import annotations

from pathlib import Path

from .notebook_template import notebook_json


def write_notebook(
    path: str | Path,
    password: str | None = None,
    ssh_port: int | None = None,
) -> Path:
    """Write the Colab notebook to ``path`` and return the resulting path."""
    target = Path(path)
    if target.parent != Path(""):
        target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(notebook_json(password=password, ssh_port=ssh_port), encoding="utf-8")
    return target
