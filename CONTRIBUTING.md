# Contributing to colabridge

Thank you for your interest in contributing to **colabridge**!

## Development Setup

```bash
git clone git@github.com:theg4br/colabridge.git
cd colabridge

# Python environment
uv venv --python 3.12
uv pip install --python .venv/bin/python -e ".[dev]"

# Optional fast Rust workspace tool engine
cargo build --release --manifest-path crates/colabridge-agent-rs/Cargo.toml
```

## Workflow

1. Branch from `dev`:
   - `feature/<short-name>` for new features
   - `fix/<short-name>` for bug fixes
   - `docs/<short-name>` or `chore/<short-name>` for documentation/maintenance
2. Keep commits small and use [Conventional Commits](https://www.conventionalcommits.org/) (`feat:`, `fix:`, `docs:`, `test:`, `refactor:`, `chore:`).
3. Add or update tests alongside your changes.
4. Run all checks before opening a pull request targeting `dev`:

```bash
ruff check src tests
.venv/bin/pytest --cov=colabridge --cov-report=term-missing
cargo test --manifest-path crates/colabridge-agent-rs/Cargo.toml
```

5. If you edit `src/colabridge/notebook_template.py`, regenerate the committed notebook:

```bash
.venv/bin/python -c "from pathlib import Path; from colabridge.notebook_template import notebook_json; Path('notebooks/colabridge.ipynb').write_text(notebook_json(), encoding='utf-8')"
```

## Code Quality

- Python 3.10+ with type annotations (`from __future__ import annotations`).
- `ruff` rules `E`, `F`, `I`, `B` (line length `100`).
- Zero-dependency Rust crate under `crates/colabridge-agent-rs/`.
- Never commit secrets, tokens, OAuth client JSONs, or `.env` files.

## Pull Requests

- Target `dev` (not `main`).
- Include a concise summary of changes and verification output.
- All CI jobs (`lint`, `rust`, `test` on Python 3.10/3.11/3.12) must pass before merging.
