from __future__ import annotations

import json
import stat
from pathlib import Path
from types import SimpleNamespace

from typer.testing import CliRunner

from colabridge import cli
from colabridge.cloud.colab_cloud import RuntimeSpec
from colabridge.core.doctor import (
    CheckResult,
    check_cloudflared,
    check_colab_api_live,
    check_config_permissions,
    check_oauth_status,
    check_python_version,
    check_session_status,
    format_doctor_report,
    has_failures,
)
from colabridge.core.errors import ColabridgeError

runner = CliRunner()


def test_check_python_version_ok_and_fail() -> None:
    assert check_python_version((3, 12, 1)).status == "ok"
    assert check_python_version((3, 10, 0)).status == "ok"
    old = check_python_version((3, 9, 18))
    assert old.status == "fail"
    assert old.hint is not None


def test_check_cloudflared_found_missing_fix_and_error(tmp_path: Path) -> None:
    binary = tmp_path / "cloudflared"
    assert check_cloudflared(find_fn=lambda _: binary).status == "ok"

    missing = check_cloudflared(find_fn=lambda _: None)
    assert missing.status == "warn"
    assert "doctor --fix" in (missing.hint or "")

    fixed = check_cloudflared(
        find_fn=lambda _: None,
        ensure_fn=lambda explicit, download=True: binary,
        fix=True,
    )
    assert fixed.status == "ok"
    assert str(binary) in fixed.detail

    def boom(_: object) -> Path | None:
        raise ColabridgeError("bad path")

    failed = check_cloudflared(explicit=binary, find_fn=boom)
    assert failed.status == "fail"
    assert "bad path" in failed.detail


def test_check_config_permissions_missing_loose_and_fix(tmp_path: Path) -> None:
    missing_dir = tmp_path / "absent"
    assert check_config_permissions(missing_dir).status == "ok"

    cfg = tmp_path / "colabridge"
    cfg.mkdir(mode=0o755)
    secret = cfg / "oauth_token.json"
    secret.write_text("{}", encoding="utf-8")
    secret.chmod(0o644)

    warn = check_config_permissions(cfg)
    assert warn.status == "warn"
    assert "oauth_token.json" in warn.detail

    fixed = check_config_permissions(cfg, fix=True)
    assert fixed.status == "ok"
    assert stat.S_IMODE(cfg.stat().st_mode) == 0o700
    assert stat.S_IMODE(secret.stat().st_mode) == 0o600


def test_check_oauth_status_states() -> None:
    assert check_oauth_status(status_fn=lambda: {"configured": False}).status == "warn"

    not_signed = check_oauth_status(
        status_fn=lambda: {
            "configured": True,
            "project_id": "proj-1",
            "signed_in": False,
        }
    )
    assert not_signed.status == "warn"
    assert "proj-1" in not_signed.detail

    expired_no_refresh = check_oauth_status(
        status_fn=lambda: {
            "configured": True,
            "project_id": "proj-1",
            "signed_in": True,
            "refresh_token": False,
            "expired": True,
        }
    )
    assert expired_no_refresh.status == "warn"

    expired_with_refresh = check_oauth_status(
        status_fn=lambda: {
            "configured": True,
            "project_id": "proj-1",
            "signed_in": True,
            "refresh_token": True,
            "expired": True,
        }
    )
    assert expired_with_refresh.status == "ok"

    valid = check_oauth_status(
        status_fn=lambda: {
            "configured": True,
            "project_id": "proj-1",
            "signed_in": True,
            "refresh_token": True,
            "expired": False,
        }
    )
    assert valid.status == "ok"


def test_check_session_status_hides_secrets() -> None:
    assert check_session_status(load_fn=lambda: None).status == "ok"
    active = check_session_status(
        load_fn=lambda: {
            "base_url": "http://127.0.0.1:8000/v1",
            "model": "Qwen/Qwen2.5-3B-Instruct",
            "api_key": "sk-secret-key",
            "password": "ssh-secret-password",
        }
    )
    assert active.status == "ok"
    assert "Qwen/Qwen2.5-3B-Instruct" in active.detail
    assert "sk-secret-key" not in active.detail
    assert "ssh-secret-password" not in active.detail


def test_check_colab_api_live_skip_ok_and_fail() -> None:
    skipped = check_colab_api_live(
        status_fn=lambda: {"configured": False, "signed_in": False}
    )
    assert skipped.status == "skip"

    closed = {"flag": False}

    class FakeClient:
        def list_runtime_specs(self) -> list[RuntimeSpec]:
            return [
                RuntimeSpec(
                    accelerator="T4",
                    variant="VARIANT_GPU",
                    shape="SHAPE_STANDARD",
                    eligible=True,
                ),
                RuntimeSpec(
                    accelerator="A100",
                    variant="VARIANT_GPU",
                    shape="SHAPE_HIGHMEM",
                    eligible=False,
                ),
            ]

        def close(self) -> None:
            closed["flag"] = True

    ok = check_colab_api_live(
        status_fn=lambda: {"configured": True, "signed_in": True},
        client_factory=FakeClient,  # type: ignore[arg-type]
    )
    assert ok.status == "ok"
    assert "T4" in ok.detail
    assert closed["flag"] is True

    class FailingClient:
        def list_runtime_specs(self) -> list[RuntimeSpec]:
            raise ColabridgeError("HTTP 403")

    failed = check_colab_api_live(
        status_fn=lambda: {"configured": True, "signed_in": True},
        client_factory=FailingClient,  # type: ignore[arg-type]
    )
    assert failed.status == "fail"
    assert "HTTP 403" in failed.detail


def test_format_and_has_failures() -> None:
    results = [
        CheckResult("python", "ok", "Python 3.12"),
        CheckResult("cloudflared", "warn", "Not installed", hint="Install it"),
    ]
    assert has_failures(results) is False
    report = format_doctor_report(results)
    assert "[OK  ] python: Python 3.12" in report
    assert "hint: Install it" in report
    assert has_failures([*results, CheckResult("api", "fail", "boom")]) is True


def test_cli_doctor_json_and_exit_code(monkeypatch: object) -> None:
    monkeypatch.setattr(  # type: ignore[attr-defined]
        cli,
        "run_doctor",
        lambda **kwargs: [
            CheckResult("python", "ok", "Python 3.12"),
            CheckResult("cloudflared", "warn", "missing"),
        ],
    )
    result = runner.invoke(cli.app, ["doctor", "--json"])
    assert result.exit_code == 0
    payload = json.loads(result.output)
    assert payload[0]["name"] == "python"
    assert payload[1]["status"] == "warn"

    monkeypatch.setattr(  # type: ignore[attr-defined]
        cli,
        "run_doctor",
        lambda **kwargs: [CheckResult("colab-api", "fail", "403 Forbidden")],
    )
    failing = runner.invoke(cli.app, ["doctor"])
    assert failing.exit_code == 1
    assert "[FAIL] colab-api: 403 Forbidden" in failing.output


def test_cli_doctor_passes_flags(monkeypatch: object) -> None:
    seen: dict[str, object] = {}

    def fake_run_doctor(**kwargs: object) -> list[CheckResult]:
        seen.update(kwargs)
        return [CheckResult("python", "ok", "Python 3.12")]

    monkeypatch.setattr(cli, "run_doctor", fake_run_doctor)  # type: ignore[attr-defined]
    res = runner.invoke(cli.app, ["doctor", "--fix", "--live"])
    assert res.exit_code == 0
    assert seen["fix"] is True
    assert seen["live"] is True
    assert SimpleNamespace(**seen).cloudflared is None
