# Chat Client Feature

## Purpose

A lightweight terminal chat client that exercises the forwarded OpenAI-compatible endpoint
so users can verify the Colab model end to end without installing extra tools.

## Behavior

- Reads connection details from the session state file written by `up`; individual
  `--base-url`, `--api-key`, `--model` flags override state.
- `stream_chat(client, base_url, api_key, model, messages)`:
  - POSTs to `<base_url>/chat/completions` with `Authorization: Bearer <api_key>`,
    `{"model": ..., "messages": ..., "stream": true}`, and a generous read timeout.
  - Parses SSE `data:` lines, yields `choices[0].delta.content` tokens until `[DONE]`.
  - Supports plain JSON responses as a fallback (yields the full message content once).
  - Raises `ColabridgeError` with a readable message on HTTP or payload errors.
- `run_repl(...)` (plain line-based fallback for non-TTY use/tests):
  - Optional system prompt (`--system`).
  - Prompts `you> `, streams the assistant reply, and keeps conversation history.
  - Commands: `/reset` (clear history), `/exit` or `/quit` (leave), `/help`.
  - Failed requests drop the pending user message from history and keep the session.
- `run_terminal_chat(...)` (OpenCode-style interactive terminal UI used when stdin/stdout are
  TTYs):
  - Shows a `colabridge` banner with model, endpoint, forward ports and GPU, then an inline
    `❯ ` prompt with history, auto-suggestions, slash-command completion and a bottom
    toolbar.
  - Enter sends; `Esc+Enter` or `Ctrl+J` inserts a newline; `Ctrl+D` exits; `Ctrl+C` at the
    prompt shows a hint and continues.
  - Streams assistant replies live (with a spinner while waiting for the first token) and
    shows the full conversation history to the model on each turn.
  - Commands: `/help`, `/reset` (alias `/clear`), `/status` (model, endpoint, turn count,
    ports, GPU), `/exit` or `/quit`. Unknown `/...` commands print a hint instead of being
    sent to the model.
  - Failed requests or Ctrl+C during streaming print an error/cancel notice, drop the pending
    user message, and keep the session alive.
- `run_chat(...)` selects the terminal UI on TTYs and the plain REPL otherwise.
- `colabridge chat --prompt "..."` sends a single prompt (with optional `--system`), prints
  the streamed response, and exits.
- `colabridge up --chat [--system "..."]` and the interactive `colabridge` wizard open the
  terminal chat UI once the model is ready.
- `colabridge env` prints the exported variables needed by other tools:
  `OPENAI_BASE_URL`, `OPENAI_API_KEY`, `COLABRIDGE_MODEL`.

## Usage with other tools

While `colabridge up` is running in one terminal:

```bash
export OPENAI_BASE_URL=http://127.0.0.1:8000/v1
export OPENAI_API_KEY=...
# any OpenAI-compatible client can now use OPENAI_BASE_URL / OPENAI_API_KEY
```
