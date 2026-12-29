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
- `run_repl(...)`:
  - Optional system prompt (`--system`).
  - Prompts `you> `, streams the assistant reply, and keeps conversation history.
  - Commands: `/reset` (clear history), `/exit` or `/quit` (leave), `/help`.
  - Failed requests drop the pending user message from history and keep the session.
- `colabridge chat --prompt "..."` sends a single prompt (with optional `--system`), prints
  the streamed response, and exits.
- `colabridge up --chat [--system "..."]` opens the same REPL once the model is ready.
- `colabridge env` prints the exported variables needed by other tools:
  `OPENAI_BASE_URL`, `OPENAI_API_KEY`, `COLABRIDGE_MODEL`.

## Usage with other tools

While `colabridge up` is running in one terminal:

```bash
export OPENAI_BASE_URL=http://127.0.0.1:8000/v1
export OPENAI_API_KEY=...
# any OpenAI-compatible client can now use OPENAI_BASE_URL / OPENAI_API_KEY
```
