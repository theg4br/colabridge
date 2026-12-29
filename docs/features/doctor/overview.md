# Doctor Diagnostics Feature

## Purpose

Provide a single command (`colabridge doctor`) that verifies the local environment, catches
common setup and permission issues before launching a Colab session, and supports safe
auto-remediation and machine-readable JSON output for automation.

## Usage

```bash
# Run standard local checks
colabridge doctor

# Download missing cloudflared and tighten config permissions (0700 / 0600)
colabridge doctor --fix

# Also probe the official Colab API when OAuth is configured and signed in
colabridge doctor --live

# Machine-readable output for scripts/CI
colabridge doctor --json
```

## Checks

| Check | What it verifies | `--fix` behavior |
| --- | --- | --- |
| `python` | Running Python is `>=3.10` | — |
| `cloudflared` | `cloudflared` binary is available on `PATH`, managed dir, or `--cloudflared` | Downloads managed `cloudflared` |
| `config-permissions` | Config directory (`0700`) and secret files (`0600`) are owner-only | Tightens permissions |
| `google-oauth` | Non-secret OAuth client/token status (configured, signed in, refresh token, expiry) | — |
| `session` | Active local forwarded session URL and model (never prints keys or passwords) | — |
| `colab-api` (`--live`) | Calls `list_runtime_specs()` and reports eligible GPU count | — |

## Exit codes

- `0`: All checks returned `ok`, `warn`, or `skip`.
- `1`: One or more checks returned `fail`.

## Security notes

- Secret values (OAuth tokens, client secrets, SSH passwords, vLLM API keys) are never
  printed in either text or `--json` output.
- `--fix` only downloads the managed `cloudflared` binary and restricts permissions on
  colabridge's own config directory/files.

## Related modules

- `colabridge.doctor`: check functions, runner, and text/JSON formatting.
- `colabridge.cli`: `doctor` Typer command.
