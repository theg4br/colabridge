# Local CLI and Forwarding Feature

## Purpose

The `colabridge` command-line tool on the local machine: configuration, session state,
the `up` workflow, and TCP port forwarding.

## Commands

| Command | Description |
| --- | --- |
| `colabridge` (no args) | One-command interactive wizard: connect (automatic cloud default, saved, or manual), choose model/runtime, open terminal chat (see interactive-onboarding feature) |
| `colabridge start` | Explicit alias for the interactive wizard; optional `--host`, `--password`, `--gpu`, `--preset`, `--model`, `--cloudflared` |
| `colabridge auth` | Configure Google OAuth desktop-client credentials and sign in to the official Colab API (`--status`, `--logout`, `--client-secrets`, `--no-browser`) |
| `colabridge notebook` | Generate a Colab notebook from the embedded template |
| `colabridge up` | Provision a cloud runtime with `--gpu` or connect over SSH, ensure vLLM, start/reuse a model, forward `/v1` locally, wait for health, hold the tunnel (or `--chat`) |
| `colabridge cloud specs` | List Colab runtime specs and account eligibility |
| `colabridge cloud list` | List Colab runtimes assigned to the signed-in Google account |
| `colabridge cloud delete` | Delete a Colab runtime (`runtimes/...`) or all runtimes (`--all`, `-y`) |
| `colabridge install` | Install or upgrade vLLM on Colab over SSH |
| `colabridge status` | Show remote server state (running/stopped, model, port, GPU) |
| `colabridge stop` | Stop the remote vLLM server and clear local state |
| `colabridge logs` | Show the tail of the remote vLLM log |
| `colabridge chat` | Open the terminal chat UI against the forwarded OpenAI endpoint |
| `colabridge env` | Print shell exports for the active session |
| `colabridge presets` | List model presets |
| `colabridge --version` | Print version |

Common options for SSH commands: `--host` (env `COLABRIDGE_HOST`), `--password`
(env `COLABRIDGE_PASSWORD`), `--cloudflared PATH`. `status`, `stop`, `logs`, `install`, and
`up` fall back to `host`/`password` stored in the active session file or the saved
connection profile (`connection.json`).

`up` and `start` also accept `--gpu ACCELERATOR` (env `COLABRIDGE_GPU`, e.g. `T4`, `L4`,
`A100`) to provision or reuse a Colab GPU runtime through the official Colab API before
connecting. This requires one-time `colabridge auth` setup (see the cloud-api feature);
`--gpu` cannot be combined with `--host`/`--password`. `up --gpu` stores the ephemeral
host/password plus `mode: "cloud"`, `gpu`, and `runtime` in `connection.json`.

## `up` workflow

1. Resolve model/preset, API key, ports and timeouts.
2. If `--gpu` is given, authenticate with the saved Google OAuth token, resolve the runtime
   spec, create/reuse a runtime, bootstrap `sshd` + `cloudflared` via the Colab MCP API, and
   use the returned host/password. Otherwise resolve host/password from flags/env/session/
   saved profile.
3. Ensure the local `cloudflared` binary exists.
4. Connect via SSH through the cloudflared proxy command.
5. Print GPU info from `nvidia-smi` (if available).
6. Check vLLM; install/upgrade (streamed) when needed.
7. Reuse or (re)start the vLLM server (see model-serving feature).
8. Start the local port forwarder on `127.0.0.1:<local-port>` (default 8000).
9. Poll `/health` through the local endpoint until ready (model load/download progress
   printed from the remote log).
10. Save session state; print OpenAI endpoint, API key, and exports; then either start the
    terminal chat UI (`--chat`) or block until Ctrl+C.
11. On exit: stop forwarding, optionally stop the remote server (`--stop-on-exit`), clear
    the session file, close SSH.

## Local port forwarding

`colabridge.forwarding.PortForwarder` is a threaded TCP server:

- Binds `127.0.0.1:<local_port>` (an ephemeral port when `local_port=0`).
- For each accepted connection, opens an SSH `direct-tcpip` channel to
  `127.0.0.1:<remote_port>` and pumps bytes in both directions with one helper thread.
- Daemon threads, `SO_REUSEADDR`, and proper half-close handling.
- `stop()` shuts the listener down and closes active channels/sockets.

## Session state

Stored at `$COLABRIDGE_CONFIG_DIR/session.json` (or
`${XDG_CONFIG_HOME:-~/.config}/colabridge/session.json`) with directory mode 0700 and file
mode 0600:

```json
{
  "host": "random-words.trycloudflare.com",
  "password": "...",
  "api_key": "sk-colabridge-...",
  "base_url": "http://127.0.0.1:8000/v1",
  "model": "Qwen/Qwen2.5-3B-Instruct",
  "served_model_name": "Qwen/Qwen2.5-3B-Instruct",
  "local_port": 8000,
  "remote_port": 8000,
  "gpu": "Tesla T4, 15360 MiB"
}
```

Writes are atomic (temp file + replace). `up` clears the file on exit only if it still
points at its own endpoint.

The saved connection profile (`connection.json`, same directory and `0600`/`0700`
permissions) stores `host`, `password`, and the last chosen `preset` or `model` (plus
cloud metadata when provisioned through the API). It lets the wizard offer to reuse the
last connection and lets SSH commands fall back to it. See
`docs/features/interactive-onboarding/overview.md`.

OAuth configuration and tokens for the official Colab API are stored in
`oauth_client.json` and `oauth_token.json` (same directory, mode `0600`). Environment
overrides: `COLABRIDGE_GOOGLE_CLIENT_ID`, `COLABRIDGE_GOOGLE_CLIENT_SECRET`,
`COLABRIDGE_GOOGLE_PROJECT_ID`.

## Errors and exit codes

- Domain errors raise `ColabridgeError`; the CLI prints `Error: <message>` to stderr and
  exits with code 1.
- Ctrl+C during `up` performs cleanup and exits with code 130.
- HTTP/SSH/Colab API errors are wrapped with actionable hints (401 sign-in, 403 API
  enablement/consent screen, runtime capacity/quota, MCP execution errors).
