# Testing & Automation Phase

## Goal

Automate environment checks, code-quality enforcement, and multi-version test verification so
regressions and local setup problems are caught immediately before hitting a Colab GPU.

## Scope

- **`colabridge doctor`** command for checking Python version, `cloudflared`, owner-only
  config permissions, Google OAuth setup/token state, active local session, and optional
  live Colab API connectivity (`--live`). Supports `--fix` and `--json`.
- **Linting** with `ruff` configured in `pyproject.toml` (rules `E`, `F`, `I`, `B`,
  ignoring `B008` for Typer option defaults; line length `100`).
- **CI matrix** in `.github/workflows/ci.yml`: separate `lint` job plus `test` matrix on
  Python `3.10`, `3.11`, and `3.12` with `pytest --cov=colabridge --cov-report=term-missing`.
- **Notebook template drift check** verified in CI via the existing
  `tests/test_notebook.py::test_repo_notebook_is_in_sync_with_template`.

## Non-goals

- Running live Google Colab GPU jobs inside GitHub Actions (requires user OAuth credentials
  and quota).
- Replacing the manual notebook fallback.

## Related documentation

- Feature details: `docs/features/doctor/overview.md`
- Cloud API automation: `docs/features/cloud-api/overview.md`
- Local CLI: `docs/features/local-cli/overview.md`
