# Interactive Onboarding Feature

## Purpose

Make the common workflow a single local command: run `colabridge` (or `colabridge start`),
provide the connection details printed by the Colab notebook, pick a model and runtime, and
land directly in an OpenCode-style terminal chat session.

## One-command flow

1. **Connection**:
   - If SSH flags/env (`--host`, `--password`, `COLABRIDGE_HOST`, `COLABRIDGE_PASSWORD`)
     are supplied, they are used directly. Both bare `colabridge` and `colabridge start`
     honor `COLABRIDGE_HOST` / `COLABRIDGE_PASSWORD`.
   - Otherwise, if a saved connection profile exists (`connection.json`), the wizard asks
     whether to reuse it (default yes).
   - Otherwise, the user pastes the single-line Connection JSON or a
     `colabridge up ...` command printed by the notebook. Leaving the paste blank falls back
     to separate host/password prompts (with validation and re-prompts).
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
4. **Confirmation**: prints a short summary (Colab host, model, context, mode), saves the
   connection profile, and starts the existing `up` workflow.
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
- Contains `host`, `password`, and the last chosen `preset` or `model`.
- Used by the wizard to offer "Use saved Colab connection ...?" and as a default for the
  model picker.
- Also used as a fallback by SSH commands (`install`, `status`, `stop`, `logs`, `up`) when
  `--host`/`--password` and an active session are absent.
- The password is ephemeral per Colab session; re-running the notebook bootstrap cell
  invalidates it. Delete `connection.json` to forget the saved connection.

## Terminal requirements

- The interactive wizard requires a TTY on stdin/stdout. In non-interactive contexts it exits
  with an error suggesting `colabridge up`.
- Prompts use `questionary` (arrow-key selection) with a cyan theme; the chat UI uses
  `prompt_toolkit` + `rich`.

## Related modules

- `colabridge.connection`: pasted JSON/command parser.
- `colabridge.wizard`: connection/model/runtime selection and `UpOptions` assembly; injectable
  `Prompter` interface for tests.
- `colabridge.chat_ui`: terminal chat UI (see chat-client feature).
- `colabridge.cli`: bare `colabridge` invocation and `colabridge start` command.
- `colabridge.state`: `connection.json` persistence alongside `session.json`.
