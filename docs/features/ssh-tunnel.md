# SSH Tunnel Feature

## Purpose

Provide password-authenticated SSH access to the Colab VM without a public IP, and reuse
that SSH connection for remote command execution and local port forwarding.

## Server side (Colab notebook)

- `cloudflared tunnel --no-autoupdate --url ssh://localhost:2222` creates a quick tunnel
  and prints a `https://<random>.trycloudflare.com` hostname.
- The hostname is parsed from the cloudflared log with the regex
  `https://([a-zA-Z0-9-]+\.trycloudflare\.com)`.

## Client side (local CLI)

- `colabridge.cloudflared.ensure_cloudflared()` finds `cloudflared` on `PATH`, in the
  configured data dir, or at an explicit path (`--cloudflared`). If missing, it downloads
  the platform binary (`linux-amd64` / `linux-arm64`) from the official GitHub release
  into `~/.local/share/colabridge/bin/cloudflared` and marks it executable.
- Tunnel hostnames are validated (`[A-Za-z0-9.-]+`) before being placed in a command.
- `ParamikoSSH` opens `paramiko.SSHClient` with
  `ProxyCommand("<cloudflared> access ssh --hostname <host>")`, username `root`,
  password auth only (`look_for_keys=False`, `allow_agent=False`), and host-key auto-add
  policy.
- Commands run through `exec_command` without a PTY:
  - buffered (`run`) returns exit code, stdout, stderr;
  - streamed (`run_stream`) forwards combined output line by line and returns the exit
    code, used for vLLM installation.
- Direct-tcpip channels via `transport.open_channel("direct-tcpip", ...)` back the local
  port forwarder.

## Error handling

- Missing `cloudflared` download failure surfaces a `ColabridgeError` with manual install
  instructions.
- SSH authentication/connection failures are wrapped in `ColabridgeError` with hints
  (tunnel expired / password changed after notebook rerun).
- Invalid host strings are rejected before any subprocess is spawned.
