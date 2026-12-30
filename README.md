<div align="center">
  <img src="assets/logo.svg" alt="colabridge logo" width="560" />

  <p><strong>Run open LLMs on Google Colab GPUs and code with a full-screen agent TUI over private WireGuard / SSH tunnels.</strong></p>

  <p>
    <a href="https://github.com/theg4br/colabridge/actions/workflows/ci.yml"><img src="https://github.com/theg4br/colabridge/actions/workflows/ci.yml/badge.svg?branch=dev" alt="CI" /></a>
    <a href="https://github.com/theg4br/colabridge/releases"><img src="https://img.shields.io/badge/version-0.2.0-f59e0b?style=flat-square" alt="Version 0.2.0" /></a>
    <img src="https://img.shields.io/badge/python-3.10%2B-3776ab?style=flat-square" alt="Python 3.10+" />
    <img src="https://img.shields.io/badge/rust-zero--dep_engine-10b981?style=flat-square" alt="Rust Engine" />
    <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-9ca3af?style=flat-square" alt="MIT License" /></a>
  </p>
</div>

---

## Highlights

- **Full-screen pure-black TUI (`colabridge`)** — instant launch, distinct Amber/Emerald/Black identity, in-TUI model picker, live boot logs, hidden composer until connected, and smooth transitions with zero terminal clutter.
- **Action-oriented coding agent** — 7 sandboxed workspace tools (`read_file`, `write_file`, `edit_file`, `list_dir`, `glob_files`, `search_text`, `run_command`) with unified diffs, approval modes (`ask` / `auto` / `chat`), and `<tool_call>` fallback for small models.
- **Zero-dependency Rust tool engine** — fast persistent `colabridge-agent` daemon (`crates/colabridge-agent-rs/`) with symlink-safe path sandboxing, binary detection, UTF-8-safe truncation, command timeouts, and automatic Python fallback.
- **Persistent sessions & project context** — auto-saved conversations (`~/.config/colabridge/chats/`), auto-titling, `/new`, `/sessions`, `/load`, `/delete`, `/context`, `/compact`, and automatic `AGENTS.md` / `COLABRIDGE.md` / `README.md` injection.
- **Automatic Google Colab API + Tailscale WireGuard** — creates/reuses Colab GPUs via the official `v1beta` Colab API and connects directly over private peer-to-peer **Tailscale** (no domain required; `cloudflared` quick tunnel and manual notebook remain supported).
- **One-time setup & Drive cache** — local OAuth, Tailscale auth key, and binaries are saved once (`0600`); remote models auto-cache to Google Drive when mounted (`/content/drive/MyDrive/colabridge/cache`).

```text
Local machine                                      Google Colab VM
┌───────────────────────────────────────┐          ┌────────────────────────────────────────┐
│ colabridge full-screen TUI            │  Tailscale /  │ sshd (127.0.0.1:2223)             │
│  Rust daemon (7 sandboxed tools)      │──SSH─────────▶│ vLLM OpenAI API (127.0.0.1:8000)  │
│  Local forward (127.0.0.1:18742/v1)   │  WireGuard    │ Auto Drive HF/vLLM cache          │
└───────────────────────────────────────┘               └────────────────────────────────────────┘
```

## Quickstart

### 1. Install

```bash
git clone git@github.com:theg4br/colabridge.git
cd colabridge
python3 -m pip install -e .

# Optional: build the fast zero-dependency Rust tool engine
cargo build --release --manifest-path crates/colabridge-agent-rs/Cargo.toml
```

### 2. One-time Google Colab API setup

1. Enable the [Google Colab API](https://console.cloud.google.com/apis/library/colaboratory.googleapis.com) in a Google Cloud project.
2. Create a **Desktop app** OAuth client at [Google Auth Platform](https://console.cloud.google.com/auth/clients/create) with scope `https://www.googleapis.com/auth/colaboratory`.
3. Configure and sign in once:

```bash
colabridge auth --client-secrets ~/Downloads/client_secret_*.json
colabridge doctor --live
```

### 3. (Recommended) Zero-domain private tunnel with Tailscale

```bash
curl -fsSL https://tailscale.com/install.sh | sh
sudo tailscale up
```

Generate a **Reusable + Ephemeral** auth key at <https://console.tailscale.com/admin/settings/keys>, then pass it once:

```bash
colabridge up --gpu T4 --transport tailscale --tailscale-authkey tskey-auth-... --preset qwen2.5-3b --chat
```

It is saved with mode `0600` (`~/.config/colabridge/tailscale.json`) and automatically reused by both `colabridge` and `colabridge up`.

### 4. Launch

```bash
colabridge                  # Full-screen pure-black TUI (press Enter -> pick model)
colabridge --dir ./my-repo  # Open directly in a specific workspace
colabridge --no-dir         # Pure chat mode (no workspace or file tools)
```

## Inside the TUI

| Command | Action |
| --- | --- |
| `/connect` | Open the in-TUI model picker and connect/reconnect a Colab GPU |
| `/new` | Start a new persistent chat session |
| `/sessions` | List saved conversations |
| `/load <n>` | Resume a saved conversation by number or ID |
| `/delete <n>` | Delete a saved conversation |
| `/context` | Show loaded context files and estimated token usage |
| `/compact` | Trim older tool outputs to free GPU context window |
| `/mode [ask\|auto\|chat]` | Switch approval mode (`ask` confirms writes/commands) |
| `/tools` | List available workspace tools |
| `/cwd [path\|none]` | Change workspace directory or detach (`none`) |
| `/status` | Show model, workspace, mode, turns, and GPU |
| `/reset` | Clear current conversation |
| `/help` / `/exit` | Show help or quit (`Ctrl+D`) |

## CLI Reference

| Command | Description |
| --- | --- |
| `colabridge [--dir PATH \| --no-dir]` | Launch the full-screen pure-black agent TUI |
| `colabridge start [options]` | Guided setup wizard (alias) |
| `colabridge up [--gpu ACCEL \| --host H --password P] [options]` | Provision/connect, install/start vLLM, forward `127.0.0.1:18742/v1` |
| `colabridge auth [--client-secrets FILE \| --status \| --logout]` | Configure Google OAuth for the official Colab API |
| `colabridge doctor [--fix] [--live] [--json]` | Diagnose Python, `cloudflared`, permissions, OAuth, and API |
| `colabridge cloud <specs\|list\|delete>` | Manage Colab GPU runtimes |
| `colabridge chat [--prompt TEXT] [--system TEXT]` | Chat against an active forwarded session |
| `colabridge env` | Print shell exports (`OPENAI_BASE_URL`, `OPENAI_API_KEY`, `COLABRIDGE_MODEL`) |
| `colabridge status` / `logs` / `stop` / `install` | Inspect and control the remote vLLM server |
| `colabridge presets` | List curated model presets |
| `colabridge notebook [-o PATH]` | Generate a standalone Colab notebook (manual fallback) |

### Key `up` options

| Option | Default | Description |
| --- | --- | --- |
| `--gpu ACCELERATOR` | — | Provision/reuse a Colab GPU (`T4`, `L4`, `A100`, ...) |
| `--transport MODE` | `cloudflared` | `tailscale` or `cloudflared` (`COLABRIDGE_TRANSPORT`) |
| `--tailscale-authkey KEY` | saved/env | Auth key for Tailscale (`COLABRIDGE_TAILSCALE_AUTHKEY`) |
| `--preset NAME` | `qwen2.5-3b` | Curated preset (`smollm2-1.7b`, `qwen2.5-1.5b`, `qwen2.5-3b`, `deepseek-r1-1.5b`, `qwen2.5-7b`) |
| `--model ID` | — | Any HuggingFace model ID |
| `--local-port N` | `18742` | Local forwarded port (dedicated, avoids `8000` conflicts) |
| `--hf-cache-dir PATH` | auto Drive | Remote HF/vLLM cache dir (`COLABRIDGE_HF_CACHE_DIR`) |
| `--chat` | off | Open the agent UI once `/health` is ready |

## Project Structure

```text
colabridge/
├── assets/
│   └── logo.svg                 # Brand mark & wordmark
├── crates/
│   └── colabridge-agent-rs/     # Zero-dependency Rust tool engine & daemon
├── docs/
│   ├── phases/                  # Phase design docs (mvp, cloud-automation, agent-harness, rust-core, testing-automation)
│   └── features/                # Feature specs (cloud-api, agent-tools, doctor, ssh-tunnel, ...)
├── notebooks/
│   └── colabridge.ipynb         # Generated manual Colab fallback notebook
├── src/colabridge/
│   ├── tui.py                   # Full-screen pure-black interactive TUI
│   ├── chat_ui.py               # Rich/prompt_toolkit streaming UI & tool cards
│   ├── agent.py                 # Multi-step tool-calling loop + XML fallback
│   ├── tools.py                 # Tool registry, schemas & persistent Rust daemon bridge
│   ├── sessions.py              # Persistent chats, token budget & workspace context loader
│   ├── colab_cloud.py           # Official Google Colab API (REST + MCP) client
│   ├── google_auth.py           # OAuth 2.0 PKCE desktop auth
│   ├── doctor.py                # Environment & live API diagnostics
│   ├── remote.py                # Remote vLLM / GPU / Drive cache commands
│   ├── serve.py                 # Forwarder & vLLM lifecycle orchestration
│   ├── ssh.py                   # Paramiko SSH (direct Tailscale or cloudflared proxy)
│   ├── cloudflared.py           # cloudflared locator & curl-first downloader
│   ├── state.py                 # Owner-only (0600) local state persistence
│   └── cli.py                   # Typer CLI entry point
├── tests/                       # 300+ Python unit/integration tests
├── CHANGELOG.md
├── CONTRIBUTING.md
└── LICENSE                      # MIT
```

## Security

- Secrets (`oauth_client.json`, `oauth_token.json`, `tailscale.json`, `session.json`, `connection.json`, and `chats/*.json`) are stored with owner-only permissions (`0700` dirs / `0600` files).
- vLLM binds to Colab loopback (`127.0.0.1:8000`) and requires an API key; local forwarding binds to `127.0.0.1:18742` only.
- Workspace tools enforce canonical path sandboxing (blocking file/directory symlink escapes) and skip binary files.
- Never commit tokens, OAuth client secrets, auth keys, or `.env` files.

## Development

```bash
uv venv --python 3.12
uv pip install --python .venv/bin/python -e ".[dev]"
ruff check src tests
.venv/bin/pytest --cov=colabridge --cov-report=term-missing
cargo test --manifest-path crates/colabridge-agent-rs/Cargo.toml
cargo build --release --manifest-path crates/colabridge-agent-rs/Cargo.toml
```

See [CONTRIBUTING.md](CONTRIBUTING.md) and [CHANGELOG.md](CHANGELOG.md). Licensed under the [MIT License](LICENSE).
