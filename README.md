# colabridge

Run models on Google Colab GPUs and access them from your local device through an
OpenAI-compatible endpoint tunneled over SSH.

- **Colab side**: a self-contained notebook boots an SSH server and exposes it with a
  [cloudflared](https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/)
  quick tunnel.
- **Local side**: the `colabridge` CLI connects over SSH, installs
  [vLLM](https://docs.vllm.ai/), starts/stops models, forwards the API port to
  `127.0.0.1`, and opens an OpenCode-style terminal chat.

```text
Local machine                                  Google Colab VM
┌──────────────────────────────┐               ┌───────────────────────────────────┐
│ colabridge CLI               │   SSH over    │ sshd (127.0.0.1:2222)             │
│  start / up / chat / status  │──cloudflared─▶│ cloudflared quick tunnel          │
│  local forward :8000 ────────┼──direct─────▶│ vLLM OpenAI API (127.0.0.1:8000)  │
└──────────────────────────────┘  tcpip        └───────────────────────────────────┘
```

## Requirements

- Local: Python 3.10+ and pip/uv. `cloudflared` is downloaded automatically into
  `~/.local/share/colabridge/bin/` if it is not on your `PATH` (override with
  `--cloudflared PATH`).
- Colab: a Google account with a GPU runtime (free T4 16GB works; larger presets need
  Colab Pro).

## Install

The package is not published on PyPI; install it from this repository:

```bash
git clone git@github.com:theg4br/colabridge.git
cd colabridge
python -m pip install -e .
# or with uv:
uv venv && uv pip install -e .
```

## Quickstart

### 1. Generate the Colab notebook

```bash
colabridge notebook --output colabridge.ipynb
```

Upload `colabridge.ipynb` to [Google Colab](https://colab.research.google.com/) (or
open it from GitHub), select **Runtime -> Change runtime type -> GPU**, and run the cells
in order:

1. **Configuration** — optionally set `SSH_PASSWORD` (empty generates a random one) and
   `SSH_PORT` (default `2222`).
2. **Helper definitions** — functions only, no side effects.
3. **Start SSH + tunnel** — installs `openssh-server`/`cloudflared` if needed, starts
   `sshd` on localhost, opens the quick tunnel, and prints a single-line connection JSON
   plus a ready-to-run `colabridge up ... --chat` command.

Keep the Colab tab open while you use the GPU. The optional keep-alive cell at the bottom
helps prevent idle disconnects.

### 2. One command on your local machine

```bash
colabridge
```

Paste the Connection JSON printed by the notebook when asked (or run `colabridge start`).
The wizard then:

1. asks for the Colab connection (paste JSON/command, reuse the saved connection, or enter
   host/password),
2. lets you choose a curated preset or any custom HuggingFace model,
3. lets you choose **Quick start** (chat in the terminal), **Customize runtime** (context,
   GPU memory, dtype, extra flags), or **Serve API only**,
4. connects over SSH, prints GPU info, installs/upgrades vLLM if needed (several minutes
   on first run), starts/reuses the model, forwards the API locally, and waits for
   `/health`,
5. opens the OpenCode-style chat terminal (or holds the tunnel for API-only mode).

Your last host/password/model choice is saved to `connection.json` (mode `0600`) so the
next run only asks for confirmation.

### 3. Use the endpoint

In the chat terminal:

- Type a message and press Enter to stream a reply.
- Use `/help`, `/reset` (or `/clear`), `/status`, and `/exit` (or `/quit`).
- `Esc+Enter` or `Ctrl+J` inserts a newline; `Ctrl+D` exits.

While `colabridge` or `up` is running, from another terminal:

```bash
colabridge chat
# or one-shot:
colabridge chat --prompt "Explain SSH tunneling in two sentences"

# shell exports for other tools:
eval "$(colabridge env)"     # OPENAI_BASE_URL, OPENAI_API_KEY, COLABRIDGE_MODEL

curl "$OPENAI_BASE_URL/chat/completions" \
  -H "Authorization: Bearer $OPENAI_API_KEY" \
  -H "Content-Type: application/json" \
  -d "{\"model\": \"$COLABRIDGE_MODEL\", \"messages\": [{\"role\": \"user\", \"content\": \"hi\"}]}"
```

For scripted or non-interactive use, drive `up` directly (it remains fully flag-driven):

```bash
colabridge up --host <host> --password '<password>' --preset qwen2.5-3b --chat
```

The local endpoint is `http://127.0.0.1:<local-port>/v1` (default port `8000`), with an
API key starting with `sk-colabridge-`. Any OpenAI-compatible client can use it. If your
client honors proxy environment variables, add `127.0.0.1` to `NO_PROXY`.

## Commands

| Command | Description |
| --- | --- |
| `colabridge` (no args) | One-command interactive wizard: connect, choose model/runtime, chat in the terminal |
| `colabridge start [--host H] [--password P] [--preset NAME \| --model ID] [--cloudflared PATH]` | Explicit alias for the wizard; flags skip the corresponding prompt |
| `colabridge notebook [-o PATH] [--password PW] [--ssh-port N]` | Generate a configured Colab notebook |
| `colabridge up --host H --password P [options]` | Connect, install vLLM if needed, start/reuse a model, forward `/v1`, wait for health, hold the tunnel |
| `colabridge install [--upgrade]` | Install or upgrade vLLM on Colab over SSH |
| `colabridge status` | Show remote GPU, server state, model and port |
| `colabridge stop` | Stop the remote vLLM server and clear local session state |
| `colabridge logs [-n N]` | Show the tail of the remote vLLM log (`/content/colabridge/vllm.log`) |
| `colabridge chat [--prompt TEXT] [--system TEXT]` | Terminal chat UI (or one-shot prompt) against the forwarded endpoint |
| `colabridge env` | Print `export` lines for `OPENAI_BASE_URL`, `OPENAI_API_KEY`, `COLABRIDGE_MODEL` |
| `colabridge presets` | List curated model presets |
| `colabridge --version` | Print the version |

SSH commands (`up`, `install`, `status`, `stop`, `logs`) accept:

- `--host` / `COLABRIDGE_HOST` (or active-session/saved-connection fallback)
- `--password` / `COLABRIDGE_PASSWORD` (or active-session/saved-connection fallback)
- `--cloudflared PATH`

### `up` options

| Option | Default | Description |
| --- | --- | --- |
| `--preset NAME` | `qwen2.5-3b` | Curated model configuration |
| `--model ID` | — | Any HuggingFace model ID (mutually exclusive with `--preset`) |
| `--api-key KEY` | generated/reused | vLLM API key (`COLABRIDGE_API_KEY`) |
| `--local-port N` | `8000` | Local forwarded port |
| `--remote-port N` | `8000` | Port vLLM listens on inside Colab |
| `--max-model-len N` | preset / `4096` | Context length cap (avoids T4 OOM) |
| `--gpu-memory-utilization F` | `0.9` | vLLM GPU memory fraction |
| `--dtype D` | vLLM default | e.g. `float16`, `bfloat16`, `auto` |
| `--vllm-arg ARG` | — | Extra `vllm serve` argument (repeatable) |
| `--hf-token TOKEN` | `HF_TOKEN` | HuggingFace token for gated models |
| `--startup-timeout N` | `1200` | Seconds to wait for `/health` |
| `--restart` | off | Force restart even when the running server is reusable |
| `--upgrade-vllm` | off | Upgrade vLLM before starting |
| `--stop-on-exit` | off | Stop the remote vLLM server when `up` exits |
| `--served-model-name NAME` | model ID | Optional served model name |
| `--chat` / `--system TEXT` | off | Open the terminal chat UI after startup |

### Presets

| Preset | Model | Max context | Target GPU |
| --- | --- | --- | --- |
| `smollm2-1.7b` | `HuggingFaceTB/SmolLM2-1.7B-Instruct` | 4096 | T4 16GB |
| `qwen2.5-1.5b` | `Qwen/Qwen2.5-1.5B-Instruct` | 8192 | T4 16GB |
| `qwen2.5-3b` (default) | `Qwen/Qwen2.5-3B-Instruct` | 8192 | T4 16GB |
| `deepseek-r1-1.5b` | `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` | 8192 | T4 16GB |
| `qwen2.5-7b` | `Qwen/Qwen2.5-7B-Instruct` | 8192 | L4 24GB / A100 |

## Common workflows

```bash
# Switch to another model (restarts the remote server automatically):
colabridge up --host <host> --password '<pw>' --preset qwen2.5-1.5b

# Custom HuggingFace model with extra vLLM flags:
colabridge up --host <host> --password '<pw>' \
  --model org/my-model --max-model-len 2048 --vllm-arg --enforce-eager

# Gated model:
HF_TOKEN=hf_... colabridge up --host <host> --password '<pw>' --model meta-llama/Llama-3.2-1B-Instruct

# Inspect, tail logs, stop:
colabridge status
colabridge logs -n 50
colabridge stop

# Pre-install/upgrade vLLM without starting a model:
colabridge install --upgrade
```

- `up` reuses a running remote server when the model, remote port and API key match
  (when `--api-key` is omitted, the running server's key is reused). Otherwise it stops
  the old server and starts the new one.
- On exit, `up` closes the local forward and clears the session file. The remote vLLM
  process keeps running unless you pass `--stop-on-exit` or run `colabridge stop`.
- Re-running the notebook bootstrap cell generates a new tunnel hostname and password;
  the next `colabridge` wizard run prompts to paste the new Connection JSON.

## How it works

- **Notebook**: installs `openssh-server` if missing, writes a dedicated
  `/content/colabridge/sshd_config` listening on `127.0.0.1:2222` (password auth for
  root), downloads `cloudflared`, runs
  `cloudflared tunnel --no-autoupdate --url ssh://localhost:2222`, and parses the
  `https://<random>.trycloudflare.com` hostname from its log.
- **SSH**: paramiko connects using
  `ProxyCommand("<cloudflared> access ssh --hostname <host>")` with password auth only.
- **Remote files** live in `/content/colabridge`: `vllm.pid`, `vllm.log`, `server.json`.
- **Serving**: `nohup vllm serve <model> --host 127.0.0.1 --port 8000 --api-key <key> ...`
  started detached over SSH; health is polled through the local forward.
- **Forwarding**: a threaded local TCP server opens an SSH `direct-tcpip` channel per
  connection to `127.0.0.1:<remote-port>`.
- **Session state**: `~/.config/colabridge/session.json` (mode 0600) holds the endpoint,
  API key, model, and ephemeral host/password for `chat`/`env`/`status`/`stop`/`logs`.
- **Saved connection**: `~/.config/colabridge/connection.json` (mode 0600) remembers the
  last host/password and preset/model so the wizard can offer to reconnect.

More detail: [`docs/phases/mvp/overview.md`](docs/phases/mvp/overview.md) and
[`docs/features/`](docs/features/).

## Security notes

- The cloudflared tunnel is public: anyone with the `*.trycloudflare.com` hostname can
  reach the SSH port. The notebook generates a strong random password by default; treat
  the printed connection JSON as a secret.
- vLLM requires the generated API key, and listens only on Colab's loopback interface.
  The local forward binds `127.0.0.1` only.
- The session file contains the ephemeral Colab password and API key; it is written with
  mode `0600` and removed when `up` exits. The saved `connection.json` (also `0600`) keeps
  the last host/password until overwritten; delete it to forget the saved connection.
- Never commit secrets, tokens, or `.env` files. `AGENTS.md` and `.env*` are gitignored.

## Troubleshooting

- **`sshd did not start` / `sshd exited during startup`** — the notebook prints the
  `/content/colabridge/sshd.log` excerpt. If the port is busy, set another `SSH_PORT` in
  the config cell (e.g. `2223`) and re-run the bootstrap cell. Updating to the latest
  notebook fixes older cryptic failures by running sshd in the foreground with logs.
- **`SSH authentication failed`** — the Colab notebook bootstrap cell was re-run (new
  password) or the tunnel expired. Re-run it and use the new host/password.
- **`Could not connect to Colab through ...`** — the notebook runtime disconnected or
  cloudflared exited. Keep the Colab tab open (optionally run the keep-alive cell) and
  re-run the bootstrap cell; check `/content/colabridge/cloudflared.log` on Colab.
- **`Interactive setup needs a terminal`** — bare `colabridge`/`start` needs an interactive
  TTY. Use `colabridge up` with explicit flags in scripts/CI.
- **`vLLM did not become ready` / `vLLM exited before becoming ready`** — the error
  includes the last vLLM log lines; also run `colabridge logs -n 100`. Common causes:
  model too large for the GPU (use a smaller preset, lower `--max-model-len`, or
  `--gpu-memory-utilization 0.8`), gated model without `HF_TOKEN`, or unsupported dtype.
- **vLLM installation failed** — rerun `colabridge install --upgrade`; check Colab disk
  space and network. Installation output is streamed to your terminal.
- **`Could not bind local port`** — another process uses local port 8000; pass
  `--local-port 8001` (and update clients / `colabridge env` uses the saved endpoint).
- **`No active session`** — `colabridge up` is not running in another terminal, or its
  session file was cleared on exit.
- **`Chat request failed with HTTP 401`** — the API key does not match the running
  server. Restart `up` or pass the matching `--api-key`.
- **Colab disconnects after a while** — free Colab enforces idle and maximum session
  limits; this tool cannot bypass them.

## Limitations

- The endpoint is reachable only while `colabridge` (wizard/chat) or `colabridge up` runs
  locally (the remote vLLM process may keep running, but the tunnel and forward are owned
  by that local command).
- Tunnel hostname, SSH password, and API key are ephemeral per Colab session.
- Only vLLM (OpenAI-compatible API) and SSH port forwarding are supported.

## Development

```bash
uv venv --python 3.12
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/pytest
```

The committed notebook is generated from `src/colabridge/notebook_template.py`; after
changing the template, regenerate it:

```bash
.venv/bin/python -c "from pathlib import Path; from colabridge.notebook_template import notebook_json; Path('notebooks/colabridge.ipynb').write_text(notebook_json(), encoding='utf-8')"
```
