# Cloud API Automation Feature

## Purpose

Let `colabridge` obtain Colab GPU access by itself — without manually uploading a notebook,
pasting Connection JSON, or copying host/password values. It uses Google's official
[Colab API](https://colaboratory.googleapis.com/) (`v1beta`) with OAuth 2.0 desktop
authentication to create or reuse a Colab runtime, run the SSH/cloudflared bootstrap on it
through the hosted MCP endpoint, and feed the resulting connection into the existing
SSH/vLLM workflow.

The manual notebook + Connection JSON path remains available as a fallback.

## One-time Google Cloud setup

Automatic access requires a Google Cloud project with:

1. The **Google Colab API** enabled:
   <https://console.cloud.google.com/apis/library/colaboratory.googleapis.com>
2. A Google Auth Platform **External** OAuth consent screen with the scope
   `https://www.googleapis.com/auth/colaboratory`. While the app is in testing mode, add
   your Google account as a test user (or publish the app). Testing-mode refresh tokens can
   expire after 7 days.
3. A **Desktop app** OAuth client:
   <https://console.cloud.google.com/auth/clients/create>
4. Either the project ID where the Colab API is enabled, and the ability to use that
   project as the API quota project (`x-goog-user-project` header, sent automatically by
   the client).

Configure once with any of:

```bash
# Download the Desktop OAuth client JSON from Google Cloud Console and pass it directly:
colabridge auth --client-secrets ~/Downloads/client_secret_*.json

# Or pass the fields explicitly (project ID is the project with the Colab API enabled):
colabridge auth --client-id CID --client-secret SECRET --project-id PROJECT_ID

# Or set environment variables:
export COLABRIDGE_GOOGLE_CLIENT_ID=...
export COLABRIDGE_GOOGLE_CLIENT_SECRET=...
export COLABRIDGE_GOOGLE_PROJECT_ID=...
```

Running `colabridge auth` (or choosing the automatic connection in the wizard when setup is
missing) prompts for any missing fields. It then opens the Google authorization URL and
waits for the local loopback redirect.

## Auth flow and storage

- OAuth 2.0 authorization-code flow with PKCE (`S256`) and a one-time callback listener on
  `http://127.0.0.1:<ephemeral-port>/`.
- Scope: `https://www.googleapis.com/auth/colaboratory`; requests `access_type=offline` and
  `prompt=consent` so a refresh token is returned.
- Access tokens are refreshed automatically using the stored refresh token. A failed or
  revoked refresh triggers interactive sign-in in the wizard, or an actionable error in
  non-interactive commands.
- Files live under the colabridge config directory (`$COLABRIDGE_CONFIG_DIR`, default
  `${XDG_CONFIG_HOME:-~/.config}/colabridge`), directory mode `0700`, files mode `0600`:
  - `oauth_client.json` — client ID, client secret, project ID.
  - `oauth_token.json` — access token, refresh token, expiry, scope.
- `colabridge auth --status` prints a non-secret summary; `colabridge auth --logout`
  removes the token while keeping the client configuration.

## Runtime provisioning

`colabridge.colab_cloud.ColabCloudClient` wraps the official REST API and hosted MCP
endpoint:

- `GET /v1beta/runtimespecs` — list runtime specs and account eligibility. The wizard and
  `--gpu` pick an eligible GPU spec, defaulting to `T4` / `SHAPE_STANDARD` when available.
  Accelerators are matched case-insensitively (`T4`, `L4`, `A100`, ...).
- `GET /v1beta/runtimes` — look for an existing runtime matching the chosen spec and reuse
  it before creating a new one.
- `POST /v1beta/runtimes?requestId=<uuid4>&runtimeId=<rfc1034>` with body
  `{"runtimeSpec": {...}}` — create a runtime when needed and poll the returned long-running
  `Operation` until done (or surface `FAILED_PRECONDITION` capacity/quota errors with a
  hint).
- `GET /v1beta/{runtime}` — fetch the ready runtime.
- `DELETE /v1beta/{runtime}?allowMissing=true` — used by `colabridge cloud delete`.

Every REST and MCP request sends `Authorization: Bearer <access token>` and
`x-goog-user-project: <project ID>`.

## Remote bootstrap over MCP

The hosted MCP endpoint (`https://colaboratory.googleapis.com/mcp`) is called with JSON-RPC
`tools/call` requests over JSON or SSE responses:

1. `create_session` opens a fresh Jupyter kernel session on the runtime.
2. `execute_code` runs `cloud_bootstrap_code()` from `notebook_template.py`: it embeds the
   existing notebook helper definitions (`ensure_openssh`, `start_sshd`, `start_tunnel`),
   generates a random SSH password, starts `sshd` and `cloudflared` detached
   (`start_new_session=True`), and prints a single marker line:
   `COLABRIDGE_CONNECTION_JSON={"host": ..., "user": "root", "password": ..., "ssh_port": ...}`.
3. The local CLI parses that marker line with the existing connection parser.
4. `delete_session` closes the bootstrap kernel session (best effort; it never masks the
   real result). The detached `sshd`/`cloudflared` processes keep running on the runtime.

Code execution uses a UUID `executionId`. On transient MCP failures
(`DEADLINE_EXCEEDED`, `UNAVAILABLE`, `RESOURCE_EXHAUSTED`) it retries with the same session
and execution ID so Google can reattach to the running execution instead of running it
twice.

## CLI integration

- `colabridge up --gpu <ACCELERATOR>` (env `COLABRIDGE_GPU`): provision/reuse the cloud
  runtime and bootstrap the tunnel, then run the normal `up` flow. Saves the resulting
  profile (`mode: "cloud"`, `gpu`, `runtime`, `transport`, `ssh_port`, host/password) in
  `connection.json`.
- `colabridge up --gpu <ACCELERATOR> --transport tailscale --tailscale-authkey <KEY>`
  (env `COLABRIDGE_TRANSPORT=tailscale`, `COLABRIDGE_TAILSCALE_AUTHKEY`): boots userspace
  `tailscaled` on the Colab runtime (auth key written temporarily with mode `0600` and
  deleted after `tailscale up`) and connects directly over the private Tailscale IPv4
  without `cloudflared`. Requires Tailscale installed and joined to the same tailnet locally.
- `colabridge start --gpu <ACCELERATOR>` (and bare `colabridge` with `COLABRIDGE_GPU`):
  same provisioning, then the normal model/runtime wizard and chat.
- Bare `colabridge` / `colabridge start` without flags asks how to connect:
  1. **Automatic** (default) — OAuth sign-in, pick a Colab GPU (if multiple eligible specs
     exist; defaults to the saved GPU or T4 standard), create/reuse runtime, bootstrap.
  2. **Use saved connection** — only when `connection.json` has a valid host/password.
  3. **Manual** — paste notebook Connection JSON/command or enter host/password.
- Explicit `--host`/`--password` (or env) skip the connection-method prompt and keep the
  manual flow; `--gpu` cannot be combined with them.
- `colabridge cloud specs` — list runtime specs, eligibility, and which are eligible GPUs.
- `colabridge cloud list` — list runtimes assigned to the signed-in account.
- `colabridge cloud delete <runtime|--all> [-y]` — delete runtime(s).
- `colabridge auth [--status|--logout|--no-browser]` — configure/sign in.

## Error handling

- HTTP 401 suggests `colabridge auth`; HTTP 403 mentions enabling the Colab API in the
  configured Google Cloud project and checking the OAuth consent screen/test users.
- Long-running-operation failures include the API message and reasons; `FAILED_PRECONDITION`
  adds a hint to try another accelerator, reuse a runtime, or retry later.
- Operation wait timeouts suggest checking `colabridge cloud list` or retrying.
- MCP errors are parsed from JSON or SSE streams; `isError` content and JSON-RPC errors are
  surfaced with hints, and transient failures are retried.
- Bootstrap Python exceptions return `executionError` (name, value, traceback) as a
  user-facing error.

## Security notes

- Treat `oauth_client.json` and `oauth_token.json` as secrets; they are stored owner-only
  and must never be committed. Google's Desktop OAuth client secret is not truly secret,
  but the refresh token grants Colab API access to the signed-in account.
- OAuth callback handler never logs query parameters (authorization codes/state).
- The Colab API scope grants runtime management for the signed-in account; logout removes
  the local refresh token (revoke access from the Google Account page if needed).
- The runtime SSH password and tunnel hostname are still ephemeral; the existing tunnel and
  vLLM API key protections apply unchanged.

## Limitations

- Requires an account eligible for the Colab API and a Google Cloud project with the API
  enabled; some Google accounts/workspaces may need admin approval.
- The Colab API is currently a `v1beta` surface and quotas/capacity are controlled by
  Google; runtime creation can fail when GPU capacity or account runtime quota is exhausted.
- Bootstrap relies on internet access from the runtime to install `openssh-server` (if
  missing) and download `cloudflared`.
- Existing runtimes matched by spec are reused; deleting runtimes is explicit
  (`colabridge cloud delete`). Colab still enforces idle/max session limits.

## Related modules

- `colabridge.google_auth`: OAuth client config, PKCE loopback login, token refresh, status/logout.
- `colabridge.colab_cloud`: REST client, operations polling, MCP JSON/SSE client, bootstrap orchestration.
- `colabridge.notebook_template.cloud_bootstrap_code`: bootstrap payload reusing notebook helpers.
- `colabridge.wizard`: automatic/saved/manual connection selection and cloud GPU picker.
- `colabridge.cli`: `auth`, `cloud`, `--gpu` flags and cloud provisioning for `up`.
- `colabridge.state`: private `oauth_client.json` / `oauth_token.json` persistence.
