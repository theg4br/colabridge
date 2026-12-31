#!/usr/bin/env bash
set -euo pipefail

echo "=== colabridge installer ==="

# 1. Check Python 3.10+
if ! command -v python3 >/dev/null 2>&1; then
  echo "Error: python3 is required (3.10+). Install Python and re-run." >&2
  exit 1
fi
PY_VER=$(python3 -c "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}')")
PY_OK=$(python3 -c "import sys; print(1 if sys.version_info >= (3, 10) else 0)")
if [ "$PY_OK" != "1" ]; then
  echo "Error: Python $PY_VER found, but colabridge requires Python 3.10+." >&2
  exit 1
fi
echo "[ok] Python $PY_VER"

# 2. Install Python package
python3 -m pip install --disable-pip-version-check -e .
echo "[ok] Installed colabridge Python package"

# 3. Build zero-dependency Rust TUI & tool engine (optional but strongly recommended)
if command -v cargo >/dev/null 2>&1; then
  echo "[..] Building Rust TUI (colabridge-tui)..."
  cargo build --release --manifest-path crates/colabridge-tui-rs/Cargo.toml
  echo "[..] Building Rust tool engine (colabridge-agent)..."
  cargo build --release --manifest-path crates/colabridge-agent-rs/Cargo.toml
  echo "[ok] Rust binaries built cleanly"
else
  echo "[warn] cargo not found — skipping Rust builds (Python TUI & tool fallback will be used)."
  echo "       Install Rust from https://rustup.rs for the fastest flicker-free experience."
fi

# 4. Check Tailscale (recommended private tunnel)
if command -v tailscale >/dev/null 2>&1; then
  echo "[ok] Tailscale installed"
else
  echo "[tip] Install Tailscale for zero-domain private tunneling: https://tailscale.com/download"
fi

echo ""
echo "=== Setup complete! Next steps ==="
echo "  1. First-time Google OAuth:   colabridge login"
echo "  2. Verify environment:        colabridge doctor --live"
echo "  3. Launch colabridge:         colabridge"
echo ""
