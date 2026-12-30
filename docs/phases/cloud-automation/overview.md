# Cloud Automation Phase: Official Colab API Access

## Goal

Remove the manual notebook/paste requirement from the common workflow: let the local
`colabridge` CLI obtain Colab GPU access by itself using Google's official Colab API and
OAuth 2.0 desktop authentication, while keeping the notebook + Connection JSON flow as a
fallback.

## Scope

- Google OAuth desktop-client setup, PKCE loopback sign-in, token refresh, status, and
  logout (`colabridge auth`).
- Runtime spec discovery, runtime listing, create/reuse with long-running-operation
  polling, and deletion through the official `v1beta` Colab REST API.
- Remote SSH + cloudflared bootstrap via the hosted Colab MCP endpoint (`create_session`,
  `execute_code`, `delete_session`) reusing the notebook helper definitions.
- CLI integration: `up --gpu`, `start --gpu`, `COLABRIDGE_GPU`, `cloud specs/list/delete`,
  and automatic cloud as the default connection method in the interactive wizard.
- Saved OAuth client/token files with owner-only permissions, environment overrides, and
  actionable errors for auth, quota/capacity, and MCP failures.

## Non-goals

- Removing the manual notebook or `--host`/`--password` workflows (they remain supported).
- Managing Google Cloud projects or OAuth clients programmatically (one-time manual setup
  is required by Google).
- Bypassing Colab quotas, idle limits, or account eligibility checks.
- Starting vLLM remotely through the MCP API (vLLM is still managed over SSH).

## Architecture

```text
Local CLI
  auth (OAuth 2.0 + PKCE loopback)  ->  oauth_client.json / oauth_token.json (0600)
  ColabCloudClient
    REST v1beta/runtimespecs, runtimes, operations  (Bearer + x-goog-user-project)
    MCP tools/call on /mcp: create_session, execute_code, delete_session
  Bootstrap payload = notebook HELPERS_CODE + sshd/cloudflared startup
    -> prints COLABRIDGE_CONNECTION_JSON={...}
  Existing SSH -> vLLM -> local forward -> chat flow unchanged

Fallbacks: saved connection profile, manual notebook + paste, explicit --host/--password
```

## Decisions

- **Official Colab API + OAuth desktop client** was chosen over unofficial browser
  automation; it is the supported path and works headlessly after one-time setup.
- **Loopback redirect on `127.0.0.1` with PKCE S256** avoids copying authorization codes
  manually and works with Google's Desktop OAuth client type.
- **Quota project header (`x-goog-user-project`)** is always sent; the OAuth client config
  stores the Google Cloud project ID with the Colab API enabled.
- **Reuse before create**: existing runtimes matching the requested spec are reused; a new
  runtime is created with a UUID4 `requestId` and RFC-1034 `runtimeId` when needed.
- **MCP `execute_code` with a resumable `executionId`** runs the bootstrap in a fresh
  kernel session and retries transient failures with the same execution ID; the session is
  closed afterward while detached `sshd`/`cloudflared` keep running.
- **Manual flow remains available** through connection-method selection, explicit
  `--host`/`--password`, and the notebook.

## Related documentation

- Feature details: `docs/features/cloud-api/overview.md`
- Interactive wizard: `docs/features/interactive-onboarding/overview.md`
- Local CLI: `docs/features/local-cli/overview.md`
- Notebook/bootstrap reuse: `docs/features/colab-notebook/overview.md`
