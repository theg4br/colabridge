# Interactive Onboarding Feature

## Purpose

Make the common workflow a single local command: run `colabridge` (or `colabridge start`),
let it obtain Colab access automatically through the official Colab API (or use a saved
connection / pasted notebook connection as fallback), pick a model and runtime, and land
directly in an OpenCode-style terminal chat session.

## One-command flow

1. **Connection**:
   - If `--gpu` (or `COLABRIDGE_GPU`) is supplied, the wizard goes straight to the automatic
     cloud flow for that accelerator: OAuth client config is loaded or prompted once, Google
     sign-in/refresh runs, the matching runtime is reused or created, and SSH/cloudflared is
     bootstrapped remotely. No connection-method or GPU picker is shown.
   - If SSH flags/env (`--host`, `--password`, `COLABRIDGE_HOST`, `COLABRIDGE_PASSWORD`)
     are supplied, they are used directly. Both bare `colabridge` and `colabridge start`
     honor `COLABRIDGE_HOST` / `COLABRIDGE_PASSWORD`. Combining `--gpu` with
     `--host`/`--password` is rejected.
   - Otherwise, the wizard asks **How should colabridge connect to Colab?**:
     1. `Automatic — create/reuse a Colab GPU via the official Colab API (recommended)`
        (default). Prompts for missing OAuth client fields if needed, signs in or refreshes
        the Google token, lists eligible GPU specs, lets the user choose a GPU (defaults to
        the saved GPU or T4 standard when multiple are eligible), reuses a matching runtime
        or creates one, and bootstraps SSH + cloudflared over the MCP `execute_code` API.
     2. `Use saved Colab connection — <host>` (only when `connection.json` has valid
        host/password).
     3. `Manual — paste Connection JSON or enter host/password`. The user pastes the
        single-line Connection JSON or a `colabridge up ...` command printed by the notebook.
        Leaving the paste blank falls back to separate host/password prompts (with validation
        and re-prompts).

   See `docs/features/cloud-api/overview.md` for the OAuth and runtime provisioning details.
2. **Model**:
   - Curated preset list with model ID, context length, target GPU and notes, defaulting to
     the last used preset or `qwen2.5-3b`.
   - `Custom HuggingFace model ID...` prompts for model ID, max context length, and an
     optional HuggingFace token (skipped when `HF_TOKEN` is already set).
   - `--preset`/`--model` flags on `colabridge start` skip the picker.
3. **Runtime**:
   - `Quick start — chat in this terminal`: preset/default engine settings and the terminal
     chat UI opens once the model is ready.
   - `Customize runtime — context, GPU memory, dtype, extra flags`: prompts for
     `--max-model-len`, `--gpu-memory-utilization`, `--dtype`, repeatable-style extra vLLM
     args, and whether to stop the remote server when the session ends.
   - `Serve API only — keep the tunnel open until Ctrl+C`: starts the server and holds the
     local forward for other clients.
4. **Confirmation**: prints a short summary (Colab host, cloud GPU when applicable, model,
   context, mode), saves the connection profile, and starts the existing `up` workflow.
5. **Startup**: SSH connection, GPU info, streamed vLLM install, server start/reuse, local
   port forward, `/health` wait with log progress; then the terminal chat UI (chat mode) or
   a foreground tunnel (API-only mode).

## Connection input parsing

`colabridge.connection.parse_connection_text` accepts:

- A JSON object containing `host` and `password` (extra fields and overrides such as
  `model`, `preset`, ports, engine flags are honored when present).
- The JSON embedded in copied notebook output (leading/trailing text is ignored).
- A `colabridge up ...` command line (supports `--host`, `--password`, `--model`,
  `--preset`, ports, context/memory/dtype, `--vllm-arg`, `--api-key`, `--hf-token`,
  `--served-model-name`, `--restart`, `--upgrade-vllm`, `--stop-on-exit`, and `--flag=value`
  forms).
- Invalid input raises `ColabridgeError` with a hint; the wizard re-prompts.

Model/runtime choices made in the wizard take precedence over model fields in a pasted
command; connection fields such as ports and API key are kept.

## Saved connection profile

- Stored at `$COLABRIDGE_CONFIG_DIR/connection.json` (default
  `${XDG_CONFIG_HOME:-~/.config}/colabridge/connection.json`), directory `0700`, file `0600`.
- Contains `host`, `password`, and the last chosen `preset` or `model`. Cloud-provisioned
  connections also store `mode: "cloud"`, `gpu`, and `runtime`.
- Used by the wizard to offer "Use saved Colab connection ..." and as a default for the
  model picker and cloud GPU picker.
- Also used as a fallback by SSH commands (`install`, `status`, `stop`, `logs`, `up`) when
  `--host`/`--password` and an active session are absent.
- The password is ephemeral per Colab session; re-running the notebook bootstrap cell (or
  re-bootstrapping the cloud runtime) invalidates it. Delete `connection.json` to forget the
  saved connection.

## Terminal requirements

- The interactive wizard requires a TTY on stdin/stdout. In non-interactive contexts it exits
  with an error suggesting `colabridge up`.
- Prompts use `questionary` (arrow-key selection) with a cyan theme; the chat UI uses
  `prompt_toolkit` + `rich`.
- The OAuth sign-in step prints the Google URL and opens the default browser, then waits on
  the local loopback callback (`--no-browser` prints the URL only for `colabridge auth`).

## Related modules

- `colabridge.connection`: pasted JSON/command parser.
- `colabridge.google_auth`: OAuth client config, PKCE loopback login, token refresh.
- `colabridge.colab_cloud`: Colab API runtime specs/creation/reuse and MCP bootstrap.
- `colabridge.wizard`: connection-method/model/runtime selection, cloud provisioning, and
  `UpOptions` assembly; injectable `Prompter` interface for tests.
- `colabridge.chat_ui`: terminal chat UI (see chat-client feature).
- `colabridge.cli`: bare `colabridge` invocation, `colabridge start`, and `--gpu` flags.
- `colabridge.state`: `connection.json` persistence alongside `session.json` and OAuth files.
