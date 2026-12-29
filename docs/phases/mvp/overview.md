# MVP Phase: Colab GPU Model Serving

## Goal

Let a user install and serve open models on a Google Colab GPU (vLLM, OpenAI-compatible
API) and consume that endpoint from their local machine over an SSH tunnel, using either:

1. A self-contained Colab notebook that boots SSH access, or
2. A local Python CLI (`colabridge`) that connects over SSH, installs vLLM, starts/stops
   models, forwards the API port to `localhost`, and offers an OpenCode-style chat terminal.

## Scope

- Run models with [vLLM](https://docs.vllm.ai/) exposing an OpenAI-compatible `/v1` API.
- Expose Colab to the local machine through a `cloudflared` quick tunnel that carries SSH
  traffic (`cloudflared tunnel --url ssh://localhost:<ssh_port>` on Colab,
  `cloudflared access ssh --hostname <host>` as the SSH `ProxyCommand` locally).
- Local CLI drives the Colab runtime over SSH (install, start, stop, status, logs).
- Local port forwarding of the vLLM port over the SSH connection so other local apps can
  use `http://127.0.0.1:<local_port>/v1` with an API key.
- Chat REPL over the forwarded endpoint (streaming SSE), with an OpenCode-style terminal UI.
- Curated presets for Colab-friendly HuggingFace models plus arbitrary `--model` IDs.
- Notebook generator so the notebook can be pre-configured locally.
- One-command interactive onboarding: connect (paste Connection JSON or reuse saved profile),
  choose model and runtime, then start chatting.

## Non-goals (MVP)

- Managing or creating Colab runtime sessions through unofficial Google APIs.
- Non-vLLM runtimes (Ollama, llama.cpp, diffusers).
- Multi-user authentication beyond the ephemeral Colab root password and vLLM API key.
- Persistent public endpoints (tunnel URL and password are ephemeral per Colab session).
- Background daemon mode for the local tunnel (the `up` command stays in the foreground).

## Architecture

```
+----------------------------- Local machine -----------------------------+
|  colabridge CLI                                                         |
|   - notebook : generates configured Colab notebook                      |
|   - up       : SSH -> install vLLM -> start model -> local port forward |
|   - chat/env : OpenAI client against http://127.0.0.1:<local_port>/v1   |
+------------------|-----------------------------------^------------------+
                   | cloudflared access ssh            | local TCP forward
                   | (SSH ProxyCommand)                | (direct-tcpip)
+------------------v-----------------------------------|------------------+
|                          Google Colab VM                               |
|   sshd (port 2222, localhost)  <--- cloudflared tunnel ---> *.trycloudflare.com
|   vLLM OpenAI API (127.0.0.1:8000)                                      |
|   files under /content/colabridge: vllm.pid, vllm.log, server.json      |
+------------------------------------------------------------------------+
```

### Components

- `colabridge.notebook_template` / `colabridge.notebook`: notebook cells and generator.
- `colabridge.cloudflared`: locates/downloads the local `cloudflared` binary and validates
  tunnel hosts.
- `colabridge.ssh`: SSH backend abstraction (`ParamikoSSH`) using a `cloudflared` proxy
  command, command execution (buffered and streamed), and direct-tcpip channels.
- `colabridge.remote`: shell command builders and parsers for vLLM install/start/stop,
  status, logs, GPU info and remote `server.json`.
- `colabridge.forwarding`: threaded TCP forwarder from a local port to a remote port over
  an SSH transport channel.
- `colabridge.serve`: orchestration of the `up` flow (GPU check, install, reuse/restart,
  forwarding, health wait, cleanup).
- `colabridge.connection`: parser for pasted Connection JSON / `colabridge up` commands.
- `colabridge.wizard`: one-command interactive onboarding (connection, model, runtime).
- `colabridge.chat`: OpenAI-compatible streaming client and plain chat REPL fallback.
- `colabridge.chat_ui`: prompt_toolkit/rich terminal chat UI (`/help`, `/reset`, `/status`).
- `colabridge.state`: session and saved connection profiles
  (`~/.config/colabridge/{session,connection}.json`, mode 0600).
- `colabridge.cli`: Typer-based CLI entry point (`colabridge`; bare invocation runs the
  wizard).

## Decisions

- **Notebook boots access only; CLI drives the runtime.** The notebook stays small and
  self-contained (private repo, so it cannot `pip install` the package on Colab). All
  model management lives in one place: the local CLI over SSH.
- **SSH port 2222 and vLLM bound to 127.0.0.1.** Avoids conflicts with any system sshd and
  keeps vLLM reachable only through SSH port forwarding.
- **Remote state is plain files under `/content/colabridge`.** PID file, log file and a
  small JSON metadata file make status/reuse/stop simple over shell commands.
- **vLLM process is launched detached** (`nohup vllm serve ... &`) so it survives the SSH
  command channel closing; `colabridge stop` terminates it.
- **vLLM binary invoked as `vllm serve`** with an explicit `PATH` covering `/usr/local/bin`,
  system paths and `~/.local/bin`. Installation uses `python3 -m pip install -U vllm`.
- **Default sampling length is capped** (`--max-model-len`, default 4096; presets override)
  to avoid OOM on free-tier T4 GPUs from huge default context windows.
- **Session state stores the ephemeral Colab password** so `status`, `stop`, `logs` work
  without repeating connection flags. File permissions are 0600 and the password is only
  valid for the current ephemeral Colab session.
- **Local cloudflared binary is auto-downloaded** into the user data dir if missing.
- **Bare `colabridge` runs an interactive wizard** that accepts pasted notebook connection
  JSON/commands, saves the last connection for reuse (0600), and opens the terminal chat UI
  by default; `colabridge up` remains available for scripted/non-interactive use.

## Post-MVP extension

Automatic runtime provisioning through the official Google Colab API + OAuth desktop flow
(including `colabridge auth`, `up --gpu`, and the wizard's default cloud connection) is
documented in `docs/phases/cloud-automation/overview.md` and
`docs/features/cloud-api/overview.md`. The manual notebook flow remains supported.

## Security notes

- The tunnel is public: anyone with the `*.trycloudflare.com` hostname can reach the SSH
  port, so a strong random SSH password is generated by default.
- vLLM requires an API key (`--api-key`), generated locally if not provided. Traffic from
  the local machine to Colab stays inside the SSH tunnel; traffic to the local forward is
  loopback-only.
- Never commit tokens, passwords, or `.env` files.
