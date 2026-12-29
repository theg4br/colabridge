# Local CLI and Forwarding Feature

## Purpose

The `colabridge` command-line tool on the local machine: configuration, session state,
the `up` workflow, and TCP port forwarding.

## Commands

| Command | Description |
| --- | --- |
| `colabridge notebook` | Generate a Colab notebook from the embedded template |
| `colabridge up` | Connect over SSH, ensure vLLM, start/reuse a model, forward `/v1` locally, wait for health, hold the tunnel |
| `colabridge install` | Install or upgrade vLLM on Colab over SSH |
| `colabridge status` | Show remote server state (running/stopped, model, port, GPU) |
| `colabridge stop` | Stop the remote vLLM server and clear local state |
| `colabridge logs` | Show the tail of the remote vLLM log |
| `colabridge chat` | Chat REPL against the forwarded OpenAI endpoint |
| `colabridge env` | Print shell exports for the active session |
| `colabridge presets` | List model presets |
| `colabridge --version` | Print version |

Common options for SSH commands: `--host` (env `COLABRIDGE_HOST`), `--password`
(env `COLABRIDGE_PASSWORD`), `--cloudflared PATH`. `status`, `stop`, and `logs` fall back
to `host`/`password` stored in the session file.

## `up` workflow

1. Resolve model/preset, API key, ports and timeouts.
2. Ensure the local `cloudflared` binary exists.
3. Connect via SSH through the cloudflared proxy command.
4. Print GPU info from `nvidia-smi` (if available).
5. Check vLLM; install/upgrade (streamed) when needed.
6. Reuse or (re)start the vLLM server (see model-serving feature).
7. Start the local port forwarder on `127.0.0.1:<local-port>` (default 8000).
8. Poll `/health` through the local endpoint until ready (model load/download progress
   printed from the remote log).
9. Save session state; print OpenAI endpoint, API key, and exports; then either start the
   chat REPL (`--chat`) or block until Ctrl+C.
10. On exit: stop forwarding, optionally stop the remote server (`--stop-on-exit`), clear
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
  "remote_port": 8000
}
```

Writes are atomic (temp file + replace). `up` clears the file on exit only if it still
points at its own endpoint.

## Errors and exit codes

- Domain errors raise `ColabridgeError`; the CLI prints `Error: <message>` to stderr and
  exits with code 1.
- Ctrl+C during `up` performs cleanup and exits with code 130.
- HTTP/SSH errors are wrapped with actionable hints.
