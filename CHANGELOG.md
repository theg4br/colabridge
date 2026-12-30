# Changelog

All notable changes to **colabridge** are documented in this file.

## [0.2.0] - 2026-12-30

### Added
- **Full-screen pure-black `COLABRIDGE` TUI** (`src/colabridge/tui.py`) with instant launch on bare `colabridge`, in-TUI model picker, live connection/install progress logs, hidden composer while disconnected, and clean Amber/Emerald/Slate identity.
- **Agent harness & workspace tools** (`src/colabridge/agent.py`, `src/colabridge/tools.py`): `read_file`, `write_file`, `edit_file`, `list_dir`, `glob_files`, `search_text`, and `run_command` with approval modes (`ask`, `auto`, `chat`), unified diffs, and `<tool_call>` fallback for smaller models.
- **Zero-dependency Rust tool engine & persistent daemon** (`crates/colabridge-agent-rs/`): canonical symlink-safe sandboxing, binary file detection, fast ASCII glob matching, UTF-8-safe truncation, command timeouts, and automatic crash recovery.
- **Persistent chat sessions & automatic workspace context** (`src/colabridge/sessions.py`): auto-saved owner-only session files (`~/.config/colabridge/chats/`), auto-titling, `/new`, `/sessions`, `/load`, `/delete`, `/context`, `/compact`, and live `~tok` budget display.
- **Optional Tailscale WireGuard transport** (`--transport tailscale`, `--tailscale-authkey`), auto-selected in the wizard and TUI when configured.
- **Optional workspace directory controls**: `--dir` / `-C`, `--no-dir`, `/cwd none`, and `/nodir`.
- **Automatic Google Drive model caching** (`HF_HOME` / `VLLM_CACHE_ROOT` when Drive is mounted, plus `--hf-cache-dir`).
- **`colabridge doctor`** diagnostics command (`--fix`, `--live`, `--json`).
- **CI matrix & linting**: `ruff`, `rust`, and Python 3.10–3.12 test jobs with coverage reporting.

### Fixed
- Avoid Google Colab's internal `sshd` listener on port `2222` (default changed to `2223` with free-port fallback).
- Use dedicated local forwarding port `18742` with automatic free-port fallback.
- Prefer `curl --retry 3` for fast, reliable `cloudflared` downloads.
- Include `/usr/lib64-nvidia` in `LD_LIBRARY_PATH` for `nvidia-smi` over SSH.
- Verify `vllm._C` in `check_vllm_command()` so interrupted installs are cleanly repaired.
- Silence `paramiko.transport` logger inside the full-screen TUI and cap error line count.
- Add missing `import shutil` in `cloud_bootstrap_code()` and `tailscale_bootstrap_code()`.

## [0.1.0] - 2026-12-29

### Added
- Initial MVP with Colab notebook bootstrap, `cloudflared` quick tunnel, SSH port forwarding, vLLM management, interactive wizard, and official Google Colab API + OAuth 2.0 PKCE integration.
