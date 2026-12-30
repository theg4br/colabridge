# colabridge

Run models on Google Colab GPUs and access them from your local device through an
OpenAI-compatible endpoint tunneled over SSH.

- **Colab side**: the CLI can automatically create or reuse a Colab GPU runtime through
  Google's official Colab API (after a one-time `colabridge auth`), bootstrap an SSH server
  and a
  [cloudflared](https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/)
  quick tunnel on it, or you can use the self-contained notebook manually as a fallback.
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
- Automatic access: a Google Cloud project with the official Colab API enabled and a
  Desktop OAuth client (one-time setup described below). The manual notebook path does not
  need this.

## Install

The package is not published on PyPI; install it from this repository:

```bash
git clone git@github.com:theg4br/colabridge.git
cd colabridge
python -m pip install -e .
# or with uv:
uv venv && uv pip install -e .
```

## Automatic Colab access (official Colab API)

The default wizard connection mode lets `colabridge` get Colab access by itself. It signs
in to Google with OAuth 2.0, lists the runtime specs your account is eligible for, reuses a
matching runtime or creates a new one through the official `v1beta` Colab API, and runs the
SSH + cloudflared bootstrap remotely through Colab's hosted MCP `execute_code` tool. The
existing SSH/vLLM/forwarding flow is unchanged.

### One-time Google Cloud setup

1. Enable the **Google Colab API** in a Google Cloud project:
   <https://console.cloud.google.com/apis/library/colaboratory.googleapis.com>
2. Configure a Google Auth Platform **External** OAuth consent screen and add the scope
   `https://www.googleapis.com/auth/colaboratory`. While the app is in testing mode, add
   your Google account as a test user (testing-mode refresh tokens expire after 7 days), or
   publish the app.
3. Create a **Desktop app** OAuth client:
   <https://console.cloud.google.com/auth/clients/create>
4. Download the client JSON (or note its client ID and client secret) and remember the
   project ID where the Colab API is enabled.

### Configure and sign in

```bash
# Use the downloaded Desktop OAuth client JSON:
colabridge auth --client-secrets ~/Downloads/client_secret_*.json

# Or pass fields explicitly:
colabridge auth \
  --client-id <CLIENT_ID> \
  --client-secret <CLIENT_SECRET> \
  --project-id <PROJECT_ID>

# Check / sign out:
colabridge auth --status
colabridge auth --logout
```

Environment overrides are also supported: `COLABRIDGE_GOOGLE_CLIENT_ID`,
`COLABRIDGE_GOOGLE_CLIENT_SECRET`, `COLABRIDGE_GOOGLE_PROJECT_ID`. Missing fields are
prompted on first use in the wizard or in `colabridge auth`. Sign-in uses a loopback
callback with PKCE and stores the token (including refresh token) with mode `0600`; use
`--no-browser` to print the URL instead of opening a browser.

### Use it

```bash
# Wizard: choose "Automatic" (default), pick GPU if multiple specs are eligible, then chat
colabridge

# Explicit GPU shortcut (skips the connection-method and GPU pickers):
colabridge start --gpu T4

# Scripted/non-interactive workflow:
colabridge up --gpu T4 --preset qwen2.5-3b --chat

# Manage runtimes:
colabridge cloud specs
colabridge cloud list
colabridge cloud delete runtimes/colabridge-... --yes
```

`--gpu` accepts case-insensitive accelerator names such as `T4`, `L4`, `A100` (env
`COLABRIDGE_GPU`), and cannot be combined with `--host`/`--password`. Without `--gpu`, the
wizard defaults to T4 standard when available and asks when multiple eligible GPUs exist.
Re-running reuses a runtime with the matching spec if one is already assigned to your
account.

More detail: [`docs/features/cloud-api/overview.md`](docs/features/cloud-api/overview.md).

## Quickstart (manual notebook fallback)

Use this flow if you prefer not to set up the Colab API/OAuth client. You can also choose
**Manual** in the wizard.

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

Choose **Manual** when asked how to connect, then paste the Connection JSON printed by the
notebook (or use `colabridge start --host <host> --password '<password>'`). The wizard
then:

1. selects the Colab connection (Automatic cloud default, saved connection if available, or
   manual paste/command/host+password),
2. lets you choose a curated preset or any custom HuggingFace model,
3. lets you choose **Quick start** (chat in the terminal), **Customize runtime** (context,
   GPU memory, dtype, extra flags), or **Serve API only**,
4. connects over SSH, prints GPU info, installs/upgrades vLLM if needed (several minutes
   on first run), starts/reuses the model, forwards the API locally, and waits for
   `/health`,
5. opens the OpenCode-style chat terminal (or holds the tunnel for API-only mode).

Your last host/password/model choice is saved to `connection.json` (mode `0600`) so the
next run offers to reuse it. Cloud-provisioned profiles also save `mode: "cloud"`, `gpu`,
and `runtime`.

### 3. Use the endpoint

In the OpenCode-style agent/chat terminal:

- Type a message and press Enter to stream a reply or let the model call workspace tools
  (`read_file`, `write_file`, `edit_file`, `list_dir`, `glob_files`, `search_text`,
  `run_command`).
- Use `/mode [ask|auto|chat]`, `/tools`, `/cwd [path]`, `/status`, `/reset` (or `/clear`),
  `/help`, and `/exit` (or `/quit`).
- `ask` (default) confirms writes, edits, and shell commands before running them.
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
| `colabridge` (no args) | One-command interactive wizard: connect (automatic cloud default, saved, or manual), choose model/runtime, chat in the terminal |
| `colabridge start [--gpu ACCEL \| --host H --password P] [--preset NAME \| --model ID] [--cloudflared PATH]` | Explicit alias for the wizard; flags skip the corresponding prompt |
| `colabridge auth [--client-secrets FILE] [--client-id ID] [--client-secret SECRET] [--project-id PROJECT] [--status\|--logout] [--no-browser]` | Configure Google OAuth desktop credentials and sign in for the official Colab API |
| `colabridge notebook [-o PATH] [--password PW] [--ssh-port N]` | Generate a configured Colab notebook (manual fallback) |
| `colabridge up [--gpu ACCEL \| --host H --password P] [options]` | Provision a cloud runtime or connect to one, install vLLM if needed, start/reuse a model, forward `/v1`, wait for health, hold the tunnel |
| `colabridge cloud specs` | List Colab runtime specs and account eligibility |
| `colabridge cloud list` | List Colab runtimes assigned to the signed-in Google account |
| `colabridge cloud delete [RUNTIME \| --all] [-y]` | Delete Colab runtime(s) and free their GPU/disk |
| `colabridge install [--upgrade]` | Install or upgrade vLLM on Colab over SSH |
| `colabridge status` | Show remote GPU, server state, model and port |
| `colabridge stop` | Stop the remote vLLM server and clear local session state |
| `colabridge logs [-n N]` | Show the tail of the remote vLLM log (`/content/colabridge/vllm.log`) |
| `colabridge chat [--prompt TEXT] [--system TEXT]` | Terminal chat UI (or one-shot prompt) against the forwarded endpoint |
| `colabridge env` | Print `export` lines for `OPENAI_BASE_URL`, `OPENAI_API_KEY`, `COLABRIDGE_MODEL` |
| `colabridge doctor [--fix] [--live] [--json] [--cloudflared PATH]` | Check local environment, permissions, cloudflared, and Colab API setup |
| `colabridge presets` | List curated model presets |
| `colabridge --version` | Print the version |

SSH commands (`up`, `install`, `status`, `stop`, `logs`) accept:

- `--host` / `COLABRIDGE_HOST` (or active-session/saved-connection fallback)
- `--password` / `COLABRIDGE_PASSWORD` (or active-session/saved-connection fallback)
- `--cloudflared PATH`

`up` and `start` also accept `--gpu ACCELERATOR` / `COLABRIDGE_GPU` for automatic Colab API
provisioning (mutually exclusive with `--host`/`--password`).

### `up` options

| Option | Default | Description |
| --- | --- | --- |
| `--gpu ACCELERATOR` | — | Provision/reuse a Colab GPU via the official Colab API (`T4`, `L4`, `A100`, ...) instead of `--host`/`--password` |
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
| `--transport MODE` | `cloudflared` | SSH transport: `cloudflared` or `tailscale` (`COLABRIDGE_TRANSPORT`) |
| `--tailscale-authkey KEY` | saved/env | Tailscale auth key for `--transport tailscale` (`COLABRIDGE_TAILSCALE_AUTHKEY`, saved mode `0600`) |
| `--hf-cache-dir PATH` | auto Drive | Remote HuggingFace/vLLM cache dir (`COLABRIDGE_HF_CACHE_DIR`; auto-uses Drive when mounted) |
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
# Automatic provisioning with a GPU shortcut:
colabridge start --gpu T4
colabridge up --gpu L4 --preset qwen2.5-7b --chat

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

# Inspect or clean up cloud runtimes:
colabridge cloud specs
colabridge cloud list
colabridge cloud delete --all
```

- `up` reuses a running remote server when the model, remote port and API key match
  (when `--api-key` is omitted, the running server's key is reused). Otherwise it stops
  the old server and starts the new one.
- On exit, `up` closes the local forward and clears the session file. The remote vLLM
  process keeps running unless you pass `--stop-on-exit` or run `colabridge stop`.
- With `--gpu`, `up` reuses a matching cloud runtime when one exists, otherwise creates one
  and bootstraps SSH + cloudflared. After that the same SSH/vLLM flow runs; the ephemeral
  host/password is saved to `connection.json` with cloud metadata.
- Re-running the notebook bootstrap cell (or re-bootstrapping a cloud runtime) generates a
  new tunnel hostname and password; the next `colabridge` wizard run prompts to paste/use
  the new connection.

## How it works

- **Cloud access (official Colab API)**: OAuth 2.0 desktop flow with PKCE loopback
  sign-in and refresh tokens; `GET v1beta/runtimespecs` lists eligible GPUs;
  `POST v1beta/runtimes` creates a runtime when no matching one exists and polls the
  long-running operation; `DELETE v1beta/...` removes runtimes. Requests send
  `Authorization: Bearer` and `x-goog-user-project`.
- **Remote bootstrap via MCP**: the CLI calls the hosted Colab MCP endpoint
  (`https://colaboratory.googleapis.com/mcp`) with `create_session`, `execute_code`, and
  `delete_session`. The executed code reuses the notebook helper definitions to install
  OpenSSH if needed, start a detached `sshd` and `cloudflared`, and print a marker line
  `COLABRIDGE_CONNECTION_JSON={...}` parsed by the local CLI.
- **Notebook (manual fallback)**: installs `openssh-server` if missing, writes a dedicated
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
  last host/password, preset/model, and cloud runtime metadata (`mode`, `gpu`, `runtime`).
- **OAuth state**: `~/.config/colabridge/oauth_client.json` and `oauth_token.json` (mode
  0600) store the Desktop OAuth client configuration and Google access/refresh tokens.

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
- Google OAuth client configuration and tokens (`oauth_client.json`, `oauth_token.json`)
  are stored with mode `0600`. The refresh token grants Colab API access to your Google
  account, so treat these files like passwords; `colabridge auth --logout` removes the
  local token (revoke the app from your Google Account page if it was exposed).
- The OAuth scope requested is `https://www.googleapis.com/auth/colaboratory`. Never commit
  secrets, tokens, client secret JSON files, or `.env` files. `AGENTS.md` and `.env*` are
  gitignored.

## Troubleshooting

- **`sshd did not start` / `sshd exited during startup`** — the notebook prints the
  `/content/colabridge/sshd.log` excerpt. If the port is busy, set another `SSH_PORT` in
  the config cell (e.g. `2223`) and re-run the bootstrap cell. Updating to the latest
  notebook fixes older cryptic failures by running sshd in the foreground with logs.
- **`Google OAuth is not configured`** — run `colabridge auth` with your Desktop OAuth
  client JSON/fields or set `COLABRIDGE_GOOGLE_CLIENT_ID` /
  `COLABRIDGE_GOOGLE_CLIENT_SECRET` / `COLABRIDGE_GOOGLE_PROJECT_ID`.
- **`Colab API request failed (403)`** — make sure the **Google Colab API** is enabled in
  the Google Cloud project passed as `--project-id`, and that the OAuth consent screen
  allows your Google account (add yourself as a test user while the app is in testing
  mode). `x-goog-user-project` is sent automatically from the saved project ID.
- **Google sign-in fails (`access_denied`, `invalid_grant`, or repeated sign-in)** —
  check the OAuth client type is **Desktop app**, the consent screen includes the
  `.../auth/colaboratory` scope, and your account is a test user or the app is published.
  Testing-mode refresh tokens expire after 7 days; run `colabridge auth` again. If the
  browser cannot be opened, `colabridge auth --no-browser` prints the URL.
- **`Could not provision Colab runtime ... FAILED_PRECONDITION` / capacity or quota** —
  Google has no GPU capacity for the chosen accelerator, your account quota is used up, or
  you already have the maximum active runtimes. Try another `--gpu` (see
  `colabridge cloud specs`), reuse a listed runtime (`colabridge cloud list`), delete old
  runtimes (`colabridge cloud delete --all`), or retry later.
- **`Timed out ... waiting for Colab runtime`** — runtime creation can be slow or queued in
  the background; check `colabridge cloud list` or retry. The request uses a UUID
  `requestId`, so repeating can reuse the same operation.
- **`SSH authentication failed`** — the Colab notebook bootstrap cell was re-run (new
  password), the cloud runtime was re-bootstrapped, or the tunnel expired. Re-run the
  bootstrap or let `colabridge --gpu` bootstrap again, and use the new host/password.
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
- Automatic provisioning uses the official Colab API (`v1beta`) and requires an eligible
  Google account plus a Cloud project/OAuth client; capacity and runtime quotas are
  controlled by Google.
- Only vLLM (OpenAI-compatible API) and SSH port forwarding are supported.

## Development

```bash
uv venv --python 3.12
uv pip install --python .venv/bin/python -e ".[dev]"
ruff check src tests
.venv/bin/pytest --cov=colabridge --cov-report=term-missing
# Optional fast Rust tool engine (used automatically when built):
cargo build --release --manifest-path crates/colabridge-agent-rs/Cargo.toml
cargo test --manifest-path crates/colabridge-agent-rs/Cargo.toml
```

The committed notebook is generated from `src/colabridge/notebook_template.py`; after
changing the template, regenerate it:

```bash
.venv/bin/python -c "from pathlib import Path; from colabridge.notebook_template import notebook_json; Path('notebooks/colabridge.ipynb').write_text(notebook_json(), encoding='utf-8')"
```
