<div align="center">
  <img src="assets/logo.svg" alt="colabridge logo" width="560" />

  <p><strong>Your local terminal coding agent, powered by free Google Colab & Kaggle GPUs.</strong></p>

  <p>
    colabridge bridges your local codebase to a remote <strong>Ollama</strong> (default, fast) or <strong>vLLM</strong> server running on Google Colab or Kaggle over a private, zero-domain tunnel (Tailscale WireGuard or SSH/Cloudflare).
    Launch a single command to open a fast, zero-dependency <strong>Rust full-screen TUI</strong> where open-weight and uncensored models can read, edit, search, and run commands inside your project — with automatic GPU cleanup on exit so you never waste quota.
  </p>

  <p>
    <a href="https://github.com/theg4br/colabridge/actions/workflows/ci.yml"><img src="https://github.com/theg4br/colabridge/actions/workflows/ci.yml/badge.svg?branch=dev" alt="CI" /></a>
    <a href="https://github.com/theg4br/colabridge/releases"><img src="https://img.shields.io/badge/version-0.2.0-f59e0b?style=flat-square" alt="Version 0.2.0" /></a>
    <img src="https://img.shields.io/badge/python-3.10%2B-3776ab?style=flat-square" alt="Python 3.10+" />
    <img src="https://img.shields.io/badge/rust-zero--dep_TUI_%26_engine-10b981?style=flat-square" alt="Rust TUI & Engine" />
    <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-9ca3af?style=flat-square" alt="MIT License" /></a>
  </p>
</div>

---

## Highlights

- **Zero-dependency Rust TUI (`colabridge-tui`)** — pure-black (`#000000`), Amber & Emerald full-screen interface (`crates/colabridge-tui-rs/`) with RAII terminal restoration (never breaks or leaves your terminal corrupted), scrollable categorized model picker, `[c]` custom model input, live boot logs, streaming chat, tool cards, and inline `[y]/[a]/[n]` approvals. Falls back cleanly to the Python TUI when the Rust binary isn't built (or via `COLABRIDGE_PYTHON_TUI=1`).
- **Fast Ollama backend by default (`--backend ollama | vllm`)** — installs in ~15s with no PyTorch/CUDA ABI conflicts, auto-installs `zstd`/`pciutils` on bare Colab images, pins models in VRAM (`OLLAMA_KEEP_ALIVE=-1`), disables the hanging T4 Flash Attention path (`OLLAMA_FLASH_ATTENTION=0`), and pre-warms the GPU during boot so chat starts instantly (~42 tok/s on `qwen2.5-7b-ablit`).
- **Automatic Colab quota protection** — closing `colabridge` (`q`, `Ctrl+D`, `Ctrl+C`, `SIGTERM`, `SIGHUP`, or error exit) automatically deletes the active Colab GPU runtime and clears local session state. Newly created runtimes that fail during bootstrap are cleaned up immediately. Set `COLABRIDGE_KEEP_RUNTIME=1` to opt out.
- **Categorized model catalog & custom models** — curated **Security**, **Uncensored**, **Reasoning**, **General**, and **Pro-Ablit** presets with `[Free]` / `[Pro]` VRAM badges, plus pressing **`c`** to run any Ollama tag or HuggingFace model ID.
- **Stronger coding-agent harness** — 7 sandboxed workspace tools (`read_file`, `write_file`, `edit_file`, `list_dir`, `glob_files`, `search_text`, `run_command`), low-latency `temperature=0.2`, duplicate read-only call caching, per-step tool-output trimming (`6000` chars), `<tool_call>` XML fallback (`arguments`/`args`/`parameters`), and automatic Python fallback when the zero-dependency Rust tool daemon (`crates/colabridge-agent-rs/`) is unavailable.
- **Friendly error handling** — clear, actionable messages for OAuth expiry, Colab quota limits, unavailable GPUs, missing Ollama tags, VRAM OOM, Tailscale/SSH errors, and timeouts.
- **Automatic Google Colab API + Kaggle + Tailscale WireGuard** — creates/reuses Colab GPUs via the official `v1beta` Colab API or Kaggle notebooks over private peer-to-peer **Tailscale** (no domain required; `cloudflared` quick tunnel and manual notebook remain supported).

```text
Local machine                                           Google Colab / Kaggle VM
┌───────────────────────────────────────────┐           ┌──────────────────────────────────────┐
│ colabridge-tui (zero-dep Rust TUI)        │           │ sshd (127.0.0.1:2223)                │
│  JSON-lines bridge (tui_backend.py)       │ Tailscale │ Ollama (127.0.0.1:11434/v1) [default]│
│  Rust daemon (7 sandboxed tools)          │──SSH─────▶│   or vLLM (127.0.0.1:8000/v1)        │
│  Local forward (127.0.0.1:18742/v1)       │ WireGuard │ Auto Drive model cache               │
└───────────────────────────────────────────┘           └──────────────────────────────────────┘
```

## Step-by-Step Setup

### Prerequisites
- Linux or macOS with **Python 3.10+** and `ssh`
- **Rust (`cargo`)** *(optional, recommended for the fast zero-dep Rust TUI & tool engine — [rustup.rs](https://rustup.rs))*
- A free **Google** account (for Colab) **or** a free **Kaggle** account (for 2× T4 / P100 GPUs)

---

### Step 1 — Clone & install (one command)

```bash
git clone https://github.com/theg4br/colabridge.git
cd colabridge
./install.sh
```

`install.sh` installs the Python package and builds both zero-dependency Rust binaries (`colabridge-tui` and `colabridge-agent`).

---

### Step 2 — Choose your GPU provider (one-time setup)

#### Option A: Google Colab (default)
1. Open [Google Cloud Console](https://console.cloud.google.com/apis/library/colaboratory.googleapis.com) and click **Enable** on the **Google Colab API**.
2. Go to [Google Auth Platform](https://console.cloud.google.com/auth/clients/create) → create a **Desktop app** OAuth client (scope: `https://www.googleapis.com/auth/colaboratory`) and download the JSON file.
3. Save credentials and sign in once:

```bash
colabridge auth --client-secrets ~/Downloads/client_secret_*.json
```

#### Option B: Kaggle (no Google Cloud setup needed)
1. Go to [Kaggle Settings](https://www.kaggle.com/settings) → **API** → **Create New Token** to download `kaggle.json`.
2. Save it to `~/.config/colabridge/kaggle.json` (or leave it in `~/Downloads/kaggle.json` — `colabridge` imports it automatically when you press **`k`** on the welcome screen).

---

### Step 3 — Set up private Tailscale tunnel (recommended, one-time)

No domain or ngrok needed — traffic stays strictly peer-to-peer over WireGuard:

```bash
curl -fsSL https://tailscale.com/install.sh | sh
sudo tailscale up
```

Then go to <https://console.tailscale.com/admin/settings/keys>, create a **Reusable + Ephemeral** auth key (`tskey-auth-...`), and pass it once:

```bash
export COLABRIDGE_TAILSCALE_AUTHKEY="tskey-auth-..."
# Or pass --tailscale-authkey once to `colabridge up` — saved securely (mode 0600)
```

*(Don't want Tailscale? `colabridge` falls back automatically to `cloudflared` quick tunnels.)*

---

### Step 4 — Verify everything works

```bash
colabridge doctor --live
```

If anything is missing, run `colabridge doctor --fix` to auto-repair directories, permissions, or helper binaries.

---

### Step 5 — Launch!

```bash
colabridge                  # Opens the Rust TUI (Enter -> Colab, k -> Kaggle)
colabridge --dir ./my-repo  # Open directly inside a specific project folder
colabridge --no-dir         # Pure chat mode (no workspace or file tools)
```

1. Press **`Enter`** for **Colab** (or **`k`** for **Kaggle**).
2. Scroll with **`↑`/`↓`** and pick a model (or press **`c`** to enter any custom Ollama tag / HuggingFace ID).
3. Wait for the one-time **Ollama pull + GPU VRAM warmup** (subsequent replies run at ~42 tok/s on T4).
4. Close anytime with **`q`**, **`Ctrl+C`**, or **`Ctrl+D`** — your Colab GPU runtime is **automatically deleted** so you don't burn quota.

---

## Model Catalog

Press `↑`/`↓` to scroll the picker, `Enter` to start, or **`c`** to enter any custom Ollama tag or HuggingFace model ID.

| Category | Presets | Tier | Target GPU |
| --- | --- | --- | --- |
| **Security** | `qwen2.5-coder-7b-ab`, `qwen2.5-coder-14b-ab`, `qwen2.5-14b-ablit` | `[Free]` | T4 16GB / L4 |
| **Uncensored** | `qwen2.5-7b-ablit`, `dolphin3-8b`, `hermes3-8b`, `gemma2-9b-ablit`, `dolphin-llama3-8b`, `dolphin-mistral-7b` | `[Free]` | T4 16GB |
| **Reasoning** | `r1-8b-ablit`, `deepseek-r1-1.5b` | `[Free]` | T4 16GB |
| **General** | `qwen2.5-3b`, `qwen2.5-1.5b`, `smollm2-1.7b` | `[Free]` | T4 16GB |
| **Pro-Ablit** | `qwen2.5-32b-ablit`, `qwen4-35b-heretic`, `dolphin-mixtral-8x7b`, `dolphin-llama3-70b`, `qwen2.5-72b-ablit` | `[Pro]` | L4 24GB / A100 |
| **Custom** | Press `[c]` (e.g. `qwen2.5-coder:7b`, `llama3.2:3b`) | `[Any]` | User-defined |

## Inside the TUI

| Key / Command | Action |
| --- | --- |
| `↑` / `↓` or `j` / `k` | Scroll the model picker |
| `c` | Enter a custom Ollama tag or HuggingFace model ID |
| `PgUp` / `PgDn` | Scroll chat history |
| `y` / `a` / `n` | Approve tool call (once / always / deny) |
| `/mode [ask\|auto\|chat]` | Switch approval mode live |
| `/cwd [path]` | Change workspace directory |
| `/tools` | List available workspace tools |
| `/status` | Show model, GPU, mode, turns, and workspace |
| `/reset` / `/clear` | Clear current conversation |
| `/help` / `/exit` | Show help or quit (`Ctrl+C` / `Ctrl+D`, auto-cleans GPU) |

## CLI Reference

| Command | Description |
| --- | --- |
| `colabridge [--dir PATH \| --no-dir]` | Launch the full-screen Rust TUI (falls back to Python TUI) |
| `colabridge start [options]` | Guided setup wizard (alias) |
| `colabridge up [--gpu ACCEL \| --host H --password P] [options]` | Provision/connect, install/start Ollama (or vLLM), forward `127.0.0.1:18742/v1` |
| `colabridge auth [--client-secrets FILE \| --status \| --logout]` | Configure Google OAuth for the official Colab API |
| `colabridge doctor [--fix] [--live] [--json]` | Diagnose Python, `cloudflared`, permissions, OAuth, and API |
| `colabridge cloud <specs\|list\|delete>` | Manage Colab GPU runtimes |
| `colabridge chat [--prompt TEXT] [--system TEXT]` | Chat against an active forwarded session |
| `colabridge env` | Print shell exports (`OPENAI_BASE_URL`, `OPENAI_API_KEY`, `COLABRIDGE_MODEL`) |
| `colabridge status` / `logs` / `stop` / `install` | Inspect and control the remote model server |
| `colabridge presets` | List curated model presets |
| `colabridge notebook [-o PATH]` | Generate a standalone Colab notebook (manual fallback) |

### Key `up` options & env vars

| Option / Env | Default | Description |
| --- | --- | --- |
| `--backend ollama\|vllm` (`COLABRIDGE_BACKEND`) | `ollama` | Remote serving backend |
| `--gpu ACCELERATOR` | — | Provision/reuse a Colab GPU (`T4`, `L4`, `A100`, ...) |
| `--transport MODE` (`COLABRIDGE_TRANSPORT`) | `cloudflared` | `tailscale` or `cloudflared` |
| `--tailscale-authkey KEY` | saved/env | Auth key for Tailscale (`COLABRIDGE_TAILSCALE_AUTHKEY`) |
| `--preset NAME` | `qwen2.5-3b` | Curated preset name |
| `--model ID` | — | Any Ollama tag or HuggingFace model ID |
| `--local-port N` | `18742` | Local forwarded port (dedicated, avoids `8000` conflicts) |
| `--hf-cache-dir PATH` | auto Drive | Remote model cache dir (`COLABRIDGE_HF_CACHE_DIR`) |
| `--chat` | off | Open the agent UI once ready |
| `COLABRIDGE_KEEP_RUNTIME=1` | off | Keep Colab GPU running after closing the TUI |
| `COLABRIDGE_PYTHON_TUI=1` | off | Force the Python `prompt_toolkit` TUI instead of Rust |

## Security

- Secrets (`oauth_client.json`, `oauth_token.json`, `tailscale.json`, `kaggle.json`, `session.json`, `connection.json`, and `chats/*.json`) are stored with owner-only permissions (`0700` dirs / `0600` files).
- Remote Ollama (`127.0.0.1:11434`) and vLLM (`127.0.0.1:8000`) bind strictly to loopback; local forwarding binds to `127.0.0.1:18742` only.
- Workspace tools enforce canonical path sandboxing (blocking file/directory symlink escapes) and skip binary files.
- Never commit tokens, OAuth client secrets, auth keys, or `.env` files.

## Development

```bash
uv venv --python 3.12
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/pytest
cargo test --manifest-path crates/colabridge-tui-rs/Cargo.toml
cargo test --manifest-path crates/colabridge-agent-rs/Cargo.toml
cargo build --release --manifest-path crates/colabridge-tui-rs/Cargo.toml
cargo build --release --manifest-path crates/colabridge-agent-rs/Cargo.toml
```

See [CONTRIBUTING.md](CONTRIBUTING.md) and [CHANGELOG.md](CHANGELOG.md). Licensed under the [MIT License](LICENSE).
