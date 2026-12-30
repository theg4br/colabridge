# Agent Tools & OpenCode-Style Harness

## Purpose

Allow models served by `colabridge` to take real actions inside the user's workspace
instead of only replying with text.

## Tools

| Tool | Approval in `ask` mode | Description |
| --- | --- | --- |
| `read_file` | auto | Read a text file with line numbers (`start_line`/`end_line`) |
| `list_dir` | auto | List files and subdirectories (skips `.git`, `.venv`, etc.) |
| `glob_files` | auto | Find files matching a glob pattern |
| `search_text` | auto | Search text/regex across workspace files |
| `write_file` | approval | Create or overwrite a file with unified diff preview |
| `edit_file` | approval | Exact string replacement with unified diff preview |
| `run_command` | approval | Run a shell command in the workspace root with timeout |

All file paths are resolved relative to the workspace root and validated against path
traversal outside the workspace.

## Modes

- `ask` (default): read-only tools execute automatically; mutating tools prompt
  `[y] yes / [a] always this session / [n] no`.
- `auto`: all tools execute automatically without prompting.
- `chat`: plain streaming chat with no tools sent to the endpoint.

## Slash commands

- `/mode [ask|auto|chat]` — switch mode live
- `/tools` — list available tools and approval policy
- `/cwd [path]` — show or change the workspace directory
- `/status` — show model, endpoint, workspace, mode, GPU, and turns
- `/compact` — trim older tool outputs to free GPU context window
- `/reset` / `/clear` — clear conversation history
- `/help` — show commands and keybindings
- `/exit` / `/quit` — exit the UI

## Tool calling compatibility

- Native OpenAI Chat Completions `tool_calls` (streaming SSE and non-streaming JSON).
- Fallback `<tool_call>{"name": "...", "arguments": {...}}</tool_call>` parser for
  smaller models or vLLM servers started without `--enable-auto-tool-choice`.

## Rust engine backend

A zero-dependency Rust crate under `crates/colabridge-agent-rs/` implements all 7 workspace
tools (`read_file`, `write_file`, `edit_file`, `list_dir`, `glob_files`, `search_text`,
`run_command`) with canonical path-traversal checks, line diffs, glob matching, and
command timeouts.

```bash
cargo build --release --manifest-path crates/colabridge-agent-rs/Cargo.toml
cargo test --manifest-path crates/colabridge-agent-rs/Cargo.toml
```

`colabridge.tools.execute_tool()` automatically uses the compiled `colabridge-agent`
binary when found (via `COLABRIDGE_AGENT_BIN`, `PATH`, or
`crates/colabridge-agent-rs/target/release/colabridge-agent`), and falls back transparently
to the pure-Python implementation otherwise.

## Related modules

- `colabridge.tools`: tool specs, workspace boundary, execution, and diff generation.
- `colabridge.agent`: multi-step tool loop and OpenAI/XML parsing.
- `colabridge.chat_ui`: Rich/prompt_toolkit OpenCode-style UI and tool cards.
