# Colab Notebook Feature

## Purpose

A self-contained Jupyter notebook (`notebooks/colabridge.ipynb`) that prepares a Colab VM
for remote management by the local CLI. It does **not** install or start models itself.

## What the notebook does

1. **Config cell** between `# >>> colabridge config` and `# <<< colabridge config` markers:
   - `SSH_PASSWORD` — empty means a random password is generated at runtime.
   - `SSH_PORT` — default `2222`.
2. **Bootstrap cell**:
   - Installs `openssh-server` if `/usr/sbin/sshd` is missing.
   - Generates SSH host keys (`ssh-keygen -A`) and creates `/run/sshd`.
   - Sets the root password with `chpasswd` (no shell interpolation of the password).
   - Writes a dedicated sshd config under `/content/colabridge/sshd_config` listening on
     `127.0.0.1:<SSH_PORT>` with `PermitRootLogin yes`, `PasswordAuthentication yes`,
     `UsePAM no`, and a PID file. Restarts any previous colabridge sshd.
   - Rejects a busy `SSH_PORT` with an actionable error, validates the config with
     `sshd -t`, runs sshd in the foreground (`-D -e`) with output captured to
     `/content/colabridge/sshd.log`, and waits until it listens on `127.0.0.1:<SSH_PORT>`.
     Startup failures include the sshd log excerpt.
   - Downloads `cloudflared` (linux amd64/arm64) into `/content/colabridge/bin/cloudflared`
     if missing.
   - Starts `cloudflared tunnel --no-autoupdate --url ssh://localhost:<SSH_PORT>` detached,
     stores its PID and log, and waits (up to 60 s) for the
     `https://<random>.trycloudflare.com` hostname to appear in the log.
   - Prints a single-line connection JSON object (`host`, `user`, `password`, `ssh_port`) to
     paste into `colabridge`, plus an optional ready `colabridge up ... --chat` command for
     scripted use.
3. **Keep-alive cell** (optional, not run automatically): sleeps forever to keep the
   runtime active while the notebook tab stays open.

## Generator

`colabridge notebook [--output PATH] [--password TEXT] [--ssh-port INT]` builds the
notebook from `colabridge.notebook_template`, optionally injecting config values, and
writes an `.ipynb` (nbformat 4.5).

- The default notebook in `notebooks/colabridge.ipynb` is generated from the same template
  and kept in sync by tests.
- When `--password` is omitted the config is left empty so the notebook generates a random
  password at runtime and prints it.

## Limitations

- The tunnel URL and password change every time the notebook cell is re-run.
- The Colab runtime must stay alive: keep the browser tab open (and optionally run the
  keep-alive cell); Colab enforces its own session time limits.
