"""Workspace tools and execution registry for the colabridge agent harness."""

from __future__ import annotations

import difflib
import fnmatch
import json
import os
import re
import shutil
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MAX_READ_LINES = 400
MAX_OUTPUT_CHARS = 12_000
MAX_COMMAND_TIMEOUT = 120.0
DEFAULT_COMMAND_TIMEOUT = 30.0
MAX_SEARCH_RESULTS = 60

_IGNORED_DIRS = frozenset(
    {
        ".git",
        ".venv",
        "__pycache__",
        "node_modules",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "dist",
        "build",
    }
)


@dataclass(frozen=True)
class ToolSpec:
    """Definition of a tool exposed to the model."""

    name: str
    description: str
    parameters: dict[str, Any]
    requires_approval: bool
    handler: Callable[["WorkspaceContext", dict[str, Any]], "ToolResult"]

    def to_openai_schema(self) -> dict[str, Any]:
        """Return the OpenAI Chat Completions function-calling schema."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


@dataclass(frozen=True)
class ToolResult:
    """Structured result returned by executing a tool."""

    ok: bool
    output: str
    summary: str
    diff: str | None = None
    elapsed_ms: float = 0.0
    backend: str = "python"


@dataclass
class WorkspaceContext:
    """Workspace boundary for all tool operations."""

    root: Path

    def __post_init__(self) -> None:
        self.root = self.root.expanduser().resolve()

    def resolve_path(self, raw_path: str) -> Path:
        """Resolve a path inside the workspace, rejecting traversal outside root."""
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise ValueError("path must be a non-empty string")
        candidate = Path(raw_path).expanduser()
        resolved = (
            candidate.resolve()
            if candidate.is_absolute()
            else (self.root / candidate).resolve()
        )
        try:
            resolved.relative_to(self.root)
        except ValueError as exc:
            raise ValueError(
                f"Path {raw_path!r} is outside the workspace ({self.root})."
            ) from exc
        return resolved

    def display_path(self, path: Path) -> str:
        """Return a short workspace-relative path for display."""
        try:
            return str(path.resolve().relative_to(self.root)) or "."
        except ValueError:
            return str(path)


def _truncate(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    omitted = len(text) - limit
    return f"{text[:limit]}\n... [truncated {omitted} chars]"


def _tool_read_file(ctx: WorkspaceContext, args: dict[str, Any]) -> ToolResult:
    path = ctx.resolve_path(str(args.get("path", "")))
    if not path.exists():
        return ToolResult(False, f"File not found: {ctx.display_path(path)}", "not found")
    if not path.is_file():
        return ToolResult(False, f"Not a file: {ctx.display_path(path)}", "not a file")
    start_line = max(int(args.get("start_line") or 1), 1)
    end_raw = args.get("end_line")
    end_line = int(end_raw) if end_raw is not None else start_line + MAX_READ_LINES - 1
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    total = len(lines)
    start_idx = start_line - 1
    end_idx = min(max(end_line, start_line), total)
    if start_idx >= total and total > 0:
        return ToolResult(
            False,
            f"start_line {start_line} exceeds file length ({total} lines).",
            "out of range",
        )
    selected = lines[start_idx:end_idx]
    numbered = "\n".join(f"{start_line + i:>5}: {line}" for i, line in enumerate(selected))
    rel = ctx.display_path(path)
    summary = f"{rel} ({len(selected)}/{total} lines)"
    if end_idx < total:
        numbered += f"\n... [{total - end_idx} more lines; use start_line/end_line to read more]"
    return ToolResult(True, _truncate(numbered) or "(empty file)", summary)


def _tool_write_file(ctx: WorkspaceContext, args: dict[str, Any]) -> ToolResult:
    path = ctx.resolve_path(str(args.get("path", "")))
    content = args.get("content")
    if not isinstance(content, str):
        return ToolResult(False, "content must be a string", "invalid args")
    existed = path.exists()
    old_text = (
        path.read_text(encoding="utf-8", errors="replace")
        if existed and path.is_file()
        else ""
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    rel = ctx.display_path(path)
    diff = "".join(
        difflib.unified_diff(
            old_text.splitlines(keepends=True),
            content.splitlines(keepends=True),
            fromfile=f"a/{rel}",
            tofile=f"b/{rel}",
        )
    )
    verb = "updated" if existed else "created"
    line_count = len(content.splitlines())
    return ToolResult(
        True,
        f"Wrote {line_count} line(s) to {rel}.",
        f"{verb} {rel} ({line_count} lines)",
        diff=_truncate(diff, 4000) if diff else None,
    )


def _tool_edit_file(ctx: WorkspaceContext, args: dict[str, Any]) -> ToolResult:
    path = ctx.resolve_path(str(args.get("path", "")))
    target = args.get("target")
    replacement = args.get("replacement")
    if not isinstance(target, str) or not target:
        return ToolResult(False, "target must be a non-empty string", "invalid args")
    if not isinstance(replacement, str):
        return ToolResult(False, "replacement must be a string", "invalid args")
    if not path.is_file():
        return ToolResult(False, f"File not found: {ctx.display_path(path)}", "not found")
    old_text = path.read_text(encoding="utf-8", errors="replace")
    count = old_text.count(target)
    if count == 0:
        return ToolResult(
            False,
            f"Target text not found in {ctx.display_path(path)}.",
            "target not found",
        )
    if count > 1 and not args.get("replace_all", False):
        return ToolResult(
            False,
            f"Target text matched {count} times in {ctx.display_path(path)}. "
            "Provide more context or set replace_all=true.",
            f"ambiguous ({count} matches)",
        )
    new_text = (
        old_text.replace(target, replacement)
        if args.get("replace_all")
        else old_text.replace(target, replacement, 1)
    )
    path.write_text(new_text, encoding="utf-8")
    rel = ctx.display_path(path)
    diff = "".join(
        difflib.unified_diff(
            old_text.splitlines(keepends=True),
            new_text.splitlines(keepends=True),
            fromfile=f"a/{rel}",
            tofile=f"b/{rel}",
        )
    )
    added = sum(
        1 for line in diff.splitlines() if line.startswith("+") and not line.startswith("+++")
    )
    removed = sum(
        1 for line in diff.splitlines() if line.startswith("-") and not line.startswith("---")
    )
    return ToolResult(
        True,
        f"Edited {rel} (+{added} -{removed}).",
        f"{rel} (+{added} -{removed})",
        diff=_truncate(diff, 4000) if diff else None,
    )


def _tool_list_dir(ctx: WorkspaceContext, args: dict[str, Any]) -> ToolResult:
    raw_path = str(args.get("path") or ".")
    target = ctx.resolve_path(raw_path)
    if not target.exists():
        return ToolResult(False, f"Directory not found: {ctx.display_path(target)}", "not found")
    if not target.is_dir():
        return ToolResult(False, f"Not a directory: {ctx.display_path(target)}", "not a dir")
    max_depth = min(max(int(args.get("max_depth") or 2), 1), 5)
    entries: list[str] = []

    def walk(directory: Path, depth: int) -> None:
        if depth > max_depth or len(entries) >= 200:
            return
        try:
            children = sorted(directory.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
        except OSError:
            return
        for child in children:
            if child.name in _IGNORED_DIRS:
                continue
            rel = ctx.display_path(child)
            entries.append(f"{rel}/" if child.is_dir() else rel)
            if child.is_dir():
                walk(child, depth + 1)

    walk(target, 1)
    rel_root = ctx.display_path(target)
    output = "\n".join(entries) if entries else "(empty directory)"
    return ToolResult(True, _truncate(output), f"{rel_root} ({len(entries)} entries)")


def _tool_glob_files(ctx: WorkspaceContext, args: dict[str, Any]) -> ToolResult:
    pattern = str(args.get("pattern") or "").strip()
    if not pattern:
        return ToolResult(False, "pattern must be a non-empty string", "invalid args")
    base = ctx.resolve_path(str(args.get("path") or "."))
    matches: list[str] = []
    for path in sorted(base.rglob("*")):
        if any(part in _IGNORED_DIRS for part in path.parts):
            continue
        if not path.is_file():
            continue
        rel = ctx.display_path(path)
        if fnmatch.fnmatch(rel, pattern) or fnmatch.fnmatch(path.name, pattern):
            matches.append(rel)
            if len(matches) >= 200:
                break
    output = "\n".join(matches) if matches else "(no matches)"
    return ToolResult(True, _truncate(output), f"{len(matches)} match(es)")


def _tool_search_text(ctx: WorkspaceContext, args: dict[str, Any]) -> ToolResult:
    pattern = str(args.get("pattern") or "")
    if not pattern:
        return ToolResult(False, "pattern must be a non-empty string", "invalid args")
    base = ctx.resolve_path(str(args.get("path") or "."))
    max_results = min(max(int(args.get("max_results") or MAX_SEARCH_RESULTS), 1), 200)
    try:
        regex = re.compile(pattern, re.IGNORECASE)
    except re.error:
        regex = re.compile(re.escape(pattern), re.IGNORECASE)

    hits: list[str] = []
    files = [base] if base.is_file() else sorted(base.rglob("*"))
    for path in files:
        if not path.is_file() or any(part in _IGNORED_DIRS for part in path.parts):
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        rel = ctx.display_path(path)
        for lineno, line in enumerate(text.splitlines(), start=1):
            if regex.search(line):
                hits.append(f"{rel}:{lineno}: {line.strip()[:160]}")
                if len(hits) >= max_results:
                    break
        if len(hits) >= max_results:
            break
    output = "\n".join(hits) if hits else "(no matches)"
    return ToolResult(True, _truncate(output), f"{len(hits)} match(es)")


def _tool_run_command(ctx: WorkspaceContext, args: dict[str, Any]) -> ToolResult:
    command = str(args.get("command") or "").strip()
    if not command:
        return ToolResult(False, "command must be a non-empty string", "invalid args")
    timeout_raw = args.get("timeout")
    timeout = float(timeout_raw) if timeout_raw is not None else DEFAULT_COMMAND_TIMEOUT
    timeout = min(max(timeout, 1.0), MAX_COMMAND_TIMEOUT)
    try:
        proc = subprocess.run(
            command,
            shell=True,
            cwd=str(ctx.root),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return ToolResult(
            False,
            f"Command timed out after {timeout:.0f}s.",
            f"timeout ({timeout:.0f}s)",
        )
    except OSError as exc:
        return ToolResult(False, f"Could not run command: {exc}", "os error")

    parts: list[str] = []
    if proc.stdout:
        parts.append(proc.stdout.rstrip("\n"))
    if proc.stderr:
        parts.append(f"[stderr]\n{proc.stderr.rstrip(chr(10))}")
    body = "\n".join(parts) if parts else "(no output)"
    ok = proc.returncode == 0
    return ToolResult(
        ok,
        _truncate(f"exit_code: {proc.returncode}\n{body}"),
        f"exit {proc.returncode}",
    )


def _tool_git_status(ctx: WorkspaceContext, args: dict[str, Any]) -> ToolResult:
    try:
        completed = subprocess.run(
            ["git", "status", "--short", "--branch"],
            cwd=str(ctx.root),
            capture_output=True,
            text=True,
            timeout=15.0,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return ToolResult(False, f"git status failed: {exc}", "git error")
    body = completed.stdout.rstrip("\n")
    if completed.stderr:
        body = f"{body}\n[stderr]\n{completed.stderr.rstrip()}".strip()
    if completed.returncode == 0:
        return ToolResult(True, _truncate(body or "(clean working tree)"), "git status")
    return ToolResult(False, _truncate(body), f"git exit {completed.returncode}")


def _tool_git_diff(ctx: WorkspaceContext, args: dict[str, Any]) -> ToolResult:
    cmd = ["git", "diff"]
    if bool(args.get("staged")):
        cmd.append("--staged")
    if bool(args.get("stat")):
        cmd.append("--stat")
    raw_path = args.get("path")
    if isinstance(raw_path, str) and raw_path.strip():
        resolved = ctx.resolve_path(raw_path.strip())
        cmd.extend(["--", ctx.display_path(resolved)])
    try:
        completed = subprocess.run(
            cmd,
            cwd=str(ctx.root),
            capture_output=True,
            text=True,
            timeout=20.0,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return ToolResult(False, f"git diff failed: {exc}", "git error")
    body = completed.stdout.rstrip("\n")
    if completed.stderr:
        body = f"{body}\n[stderr]\n{completed.stderr.rstrip()}".strip()
    summary = "git diff --staged" if args.get("staged") else "git diff"
    if completed.returncode == 0:
        return ToolResult(True, _truncate(body or "(no diff)"), summary)
    return ToolResult(False, _truncate(body), f"git exit {completed.returncode}")


DEFAULT_TOOLS: tuple[ToolSpec, ...] = (
    ToolSpec(
        name="read_file",
        description="Read a text file inside the workspace with line numbers.",
        parameters={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Relative or absolute path inside the workspace.",
                },
                "start_line": {"type": "integer", "description": "1-based start line (optional)."},
                "end_line": {
                    "type": "integer",
                    "description": "1-based inclusive end line (optional).",
                },
            },
            "required": ["path"],
        },
        requires_approval=False,
        handler=_tool_read_file,
    ),
    ToolSpec(
        name="write_file",
        description="Create or overwrite a file inside the workspace.",
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File path inside the workspace."},
                "content": {"type": "string", "description": "Full file contents to write."},
            },
            "required": ["path", "content"],
        },
        requires_approval=True,
        handler=_tool_write_file,
    ),
    ToolSpec(
        name="edit_file",
        description="Replace an exact string target inside an existing workspace file.",
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File path inside the workspace."},
                "target": {"type": "string", "description": "Exact existing text to replace."},
                "replacement": {"type": "string", "description": "Replacement text."},
                "replace_all": {
                    "type": "boolean",
                    "description": "Replace all occurrences (default false).",
                },
            },
            "required": ["path", "target", "replacement"],
        },
        requires_approval=True,
        handler=_tool_edit_file,
    ),
    ToolSpec(
        name="list_dir",
        description="List files and subdirectories inside the workspace.",
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Directory path (default '.')."},
                "max_depth": {
                    "type": "integer",
                    "description": "Max recursion depth 1-5 (default 2).",
                },
            },
        },
        requires_approval=False,
        handler=_tool_list_dir,
    ),
    ToolSpec(
        name="glob_files",
        description="Find files in the workspace matching a glob pattern (e.g. '*.py').",
        parameters={
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "Glob pattern to match."},
                "path": {"type": "string", "description": "Base directory (default '.')."},
            },
            "required": ["pattern"],
        },
        requires_approval=False,
        handler=_tool_glob_files,
    ),
    ToolSpec(
        name="search_text",
        description="Search for text or regex across workspace files.",
        parameters={
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "Text or regex pattern to search."},
                "path": {
                    "type": "string",
                    "description": "File or directory to search (default '.').",
                },
                "max_results": {"type": "integer", "description": "Maximum matches to return."},
            },
            "required": ["pattern"],
        },
        requires_approval=False,
        handler=_tool_search_text,
    ),
    ToolSpec(
        name="run_command",
        description="Run a shell command in the workspace root and return exit code and output.",
        parameters={
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Shell command to execute."},
                "timeout": {
                    "type": "number",
                    "description": "Timeout in seconds (default 30, max 120).",
                },
            },
            "required": ["command"],
        },
        requires_approval=True,
        handler=_tool_run_command,
    ),
    ToolSpec(
        name="git_status",
        description="Show concise git status and current branch for the workspace.",
        parameters={"type": "object", "properties": {}},
        requires_approval=False,
        handler=_tool_git_status,
    ),
    ToolSpec(
        name="git_diff",
        description="Show git diff for the workspace (optionally staged, stat-only, or one path).",
        parameters={
            "type": "object",
            "properties": {
                "staged": {"type": "boolean", "description": "Show staged diff (--staged)."},
                "stat": {"type": "boolean", "description": "Show summary diffstat only."},
                "path": {"type": "string", "description": "Optional workspace-relative path."},
            },
        },
        requires_approval=False,
        handler=_tool_git_diff,
    ),
)

TOOL_MAP: dict[str, ToolSpec] = {tool.name: tool for tool in DEFAULT_TOOLS}


def tool_schemas(tools: tuple[ToolSpec, ...] = DEFAULT_TOOLS) -> list[dict[str, Any]]:
    """Return OpenAI function-calling schemas for the registered tools."""
    return [tool.to_openai_schema() for tool in tools]


def find_rust_agent_bin() -> Path | None:
    """Locate the compiled Rust ``colabridge-agent`` binary, if available."""
    env_bin = os.environ.get("COLABRIDGE_AGENT_BIN", "").strip()
    if env_bin:
        candidate = Path(env_bin).expanduser()
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
    which = shutil.which("colabridge-agent")
    if which:
        return Path(which)
    repo_release = (
        Path(__file__).resolve().parents[3]
        / "crates"
        / "colabridge-agent-rs"
        / "target"
        / "release"
        / "colabridge-agent"
    )
    if repo_release.is_file() and os.access(repo_release, os.X_OK):
        return repo_release
    return None


def active_backend() -> str:
    """Return ``'rust'`` when the Rust tool engine binary is available, else ``'python'``."""
    return "rust" if find_rust_agent_bin() is not None else "python"


class RustAgentDaemon:
    """Persistent JSON-lines subprocess wrapping ``colabridge-agent serve``."""

    def __init__(self, binary: Path) -> None:
        self.binary = binary
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None

    def _ensure_started(self) -> subprocess.Popen[str]:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        self._proc = subprocess.Popen(
            [str(self.binary), "serve"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        return self._proc

    def execute(
        self, name: str, arguments: dict[str, Any], context: WorkspaceContext
    ) -> ToolResult | None:
        payload = json.dumps({"tool": name, "root": str(context.root), "args": arguments})
        with self._lock:
            for _attempt in range(2):
                try:
                    proc = self._ensure_started()
                    if proc.stdin is None or proc.stdout is None:
                        self.close()
                        continue
                    t0 = time.perf_counter()
                    proc.stdin.write(payload + "\n")
                    proc.stdin.flush()
                    line = proc.stdout.readline()
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    if not line:
                        self.close()
                        continue
                    data = json.loads(line)
                    if not isinstance(data, dict) or "ok" not in data:
                        return None
                    diff_val = data.get("diff")
                    return ToolResult(
                        ok=bool(data.get("ok")),
                        output=str(data.get("output") or ""),
                        summary=str(data.get("summary") or ""),
                        diff=str(diff_val) if isinstance(diff_val, str) else None,
                        elapsed_ms=elapsed_ms,
                        backend="rust",
                    )
                except (OSError, json.JSONDecodeError, ValueError):
                    self.close()
        return None

    def close(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None:
            return
        try:
            if proc.stdin is not None:
                proc.stdin.close()
            proc.terminate()
            proc.wait(timeout=1.0)
        except Exception:  # noqa: BLE001 - best-effort daemon teardown
            try:
                proc.kill()
            except Exception:  # noqa: BLE001
                pass


_RUST_DAEMON: RustAgentDaemon | None = None
_DAEMON_LOCK = threading.Lock()


def _get_rust_daemon(binary: Path) -> RustAgentDaemon:
    global _RUST_DAEMON
    with _DAEMON_LOCK:
        if _RUST_DAEMON is None or _RUST_DAEMON.binary != binary:
            if _RUST_DAEMON is not None:
                _RUST_DAEMON.close()
            _RUST_DAEMON = RustAgentDaemon(binary)
        return _RUST_DAEMON


def close_rust_daemon() -> None:
    """Stop the shared persistent Rust tool engine daemon if running."""
    global _RUST_DAEMON
    with _DAEMON_LOCK:
        daemon, _RUST_DAEMON = _RUST_DAEMON, None
    if daemon is not None:
        daemon.close()


def _execute_via_rust(
    binary: Path,
    name: str,
    arguments: dict[str, Any],
    context: WorkspaceContext,
) -> ToolResult | None:
    return _get_rust_daemon(binary).execute(name, arguments, context)


def execute_tool(
    name: str,
    arguments: dict[str, Any],
    context: WorkspaceContext,
    *,
    registry: dict[str, ToolSpec] = TOOL_MAP,
    use_rust: bool = True,
) -> ToolResult:
    """Execute a registered tool by name, preferring the Rust daemon when available."""
    spec = registry.get(name)
    if spec is None:
        return ToolResult(False, f"Unknown tool: {name}", "unknown tool")
    if use_rust and registry is TOOL_MAP:
        binary = find_rust_agent_bin()
        if binary is not None:
            rust_result = _execute_via_rust(binary, name, arguments, context)
            if rust_result is not None:
                return rust_result
    t0 = time.perf_counter()
    try:
        res = spec.handler(context, arguments)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return ToolResult(
            ok=res.ok,
            output=res.output,
            summary=res.summary,
            diff=res.diff,
            elapsed_ms=elapsed_ms,
            backend="python",
        )
    except Exception as exc:  # noqa: BLE001 - return tool errors back to the model
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return ToolResult(
            False,
            f"Tool error ({type(exc).__name__}): {exc}",
            "error",
            elapsed_ms=elapsed_ms,
            backend="python",
        )
