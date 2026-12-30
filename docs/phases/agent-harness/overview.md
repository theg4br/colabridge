# Agent Harness Phase

## Goal

Turn the `colabridge` terminal chat from plain text conversation into an OpenCode-style
coding agent harness that can inspect, edit, create files, and run commands inside the
local workspace using the model hosted on Google Colab.

## Scope

- Workspace-sandboxed tool registry (`colabridge.tools`) with 7 tools:
  `read_file`, `write_file`, `edit_file`, `list_dir`, `glob_files`, `search_text`, and
  `run_command`.
- OpenAI-compatible multi-step tool loop (`colabridge.agent`) supporting both native
  streaming `tool_calls` and `<tool_call>{...}</tool_call>` fallback for small models.
- Permission modes: `ask` (default — confirm writes/edits/commands), `auto` (execute all
  tools without prompting), and `chat` (plain chat, no tools).
- Upgraded OpenCode-style UI (`colabridge.chat_ui`) with tool cards, unified diff
  previews, live mode/workspace toolbar, approval prompts, and `/mode`, `/tools`, `/cwd`.

## Related documentation

- Feature details: `docs/features/agent-tools/overview.md`
- Chat client: `docs/features/chat-client/overview.md`
