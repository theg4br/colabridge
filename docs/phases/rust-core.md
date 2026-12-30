# Rust Core & Hardening Phase

## Goal

Move performance-critical and security-sensitive workspace execution into a zero-dependency
Rust binary (`crates/colabridge-agent-rs/`), optimize hot paths, and verify adversarial and
worst-case inputs before incrementally migrating higher-level layers.

## Completed in Rust

- **JSON Engine (`src/json.rs`)**: zero-dependency RFC-8259 parser/serializer with
  pre-allocated buffers, Unicode surrogate handling, and nesting-depth guard
  (`MAX_JSON_DEPTH = 64`).
- **Workspace Tool Engine (`src/tools.rs`)**:
  - Canonical ancestor-walk path sandboxing (blocks file symlinks, directory symlinks, and
    nested non-existent write targets escaping the workspace).
  - Binary file detection (first 512 bytes checked for `\0`) in `read_file` and
    `search_text`.
  - Allocation-free ASCII fast path for `glob_match`.
  - Char-boundary-safe UTF-8 truncation (`truncate`) tested on multi-byte Arabic text.
  - Child-process timeout enforcement (`run_command`) with kill + wait cleanup.
- **Persistent Daemon (`serve` mode)**: warm JSON-lines stdio process reused by Python's
  `RustAgentDaemon` with automatic restart after crash.

## Remaining in Python (Incremental Migration Plan)

1. **Next candidate**: native Rust full-screen alternate-buffer TUI (`colabridge-agent tui`)
   with top session bar, scrollable feed, pinned composer box, and status bar.
2. **Later**: OpenAI-compatible SSE streaming client (via Rust HTTP) and session store.
3. **Keep stable / last**: Google OAuth PKCE loopback flow, official Colab REST+MCP API
   client, and paramiko SSH/port-forwarding orchestration (already live-verified on Tesla T4
   over direct Tailscale WireGuard).

## Verification

- `cargo test --manifest-path crates/colabridge-agent-rs/Cargo.toml` — 8/8 worst-case tests
- `cargo build --release --manifest-path crates/colabridge-agent-rs/Cargo.toml`
- `ruff check src tests` — clean
- `pytest` — 294 passed (including daemon crash recovery, symlink escape, binary files)
