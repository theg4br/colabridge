from __future__ import annotations

from pathlib import Path

import pytest

from colabridge.harness.tools import (
    DEFAULT_TOOLS,
    WorkspaceContext,
    execute_tool,
    tool_schemas,
)


def test_tool_schemas_openai_format() -> None:
    schemas = tool_schemas()
    assert len(schemas) == len(DEFAULT_TOOLS)
    names = {item["function"]["name"] for item in schemas}
    assert {
        "read_file",
        "write_file",
        "edit_file",
        "list_dir",
        "glob_files",
        "search_text",
        "run_command",
    }.issubset(names)
    for item in schemas:
        assert item["type"] == "function"
        assert "parameters" in item["function"]


def test_workspace_blocks_path_traversal(tmp_path: Path) -> None:
    ctx = WorkspaceContext(tmp_path)
    with pytest.raises(ValueError, match="outside the workspace"):
        ctx.resolve_path("../escape.txt")
    with pytest.raises(ValueError, match="outside the workspace"):
        ctx.resolve_path("/etc/passwd")


def test_read_write_edit_file_roundtrip(tmp_path: Path) -> None:
    ctx = WorkspaceContext(tmp_path)

    written = execute_tool(
        "write_file",
        {"path": "sub/hello.py", "content": "def greet():\n    return 'hi'\n"},
        ctx,
    )
    assert written.ok is True
    assert "created sub/hello.py" in written.summary
    assert written.diff is not None and "+def greet():" in written.diff

    read = execute_tool("read_file", {"path": "sub/hello.py", "start_line": 1, "end_line": 2}, ctx)
    assert read.ok is True
    assert "1: def greet():" in read.output
    assert "2:     return 'hi'" in read.output

    edited = execute_tool(
        "edit_file",
        {"path": "sub/hello.py", "target": "'hi'", "replacement": "'hello'"},
        ctx,
    )
    assert edited.ok is True
    assert "(+1 -1)" in edited.summary
    assert edited.diff is not None and "-    return 'hi'" in edited.diff
    assert "+    return 'hello'" in edited.diff
    assert (tmp_path / "sub/hello.py").read_text(encoding="utf-8") == (
        "def greet():\n    return 'hello'\n"
    )


def test_edit_file_rejects_missing_and_ambiguous(tmp_path: Path) -> None:
    ctx = WorkspaceContext(tmp_path)
    (tmp_path / "a.txt").write_text("foo\nfoo\n", encoding="utf-8")

    missing = execute_tool(
        "edit_file", {"path": "a.txt", "target": "bar", "replacement": "baz"}, ctx
    )
    assert missing.ok is False
    assert missing.summary == "target not found"

    ambig = execute_tool(
        "edit_file", {"path": "a.txt", "target": "foo", "replacement": "baz"}, ctx
    )
    assert ambig.ok is False
    assert "ambiguous" in ambig.summary

    replace_all = execute_tool(
        "edit_file",
        {"path": "a.txt", "target": "foo", "replacement": "baz", "replace_all": True},
        ctx,
    )
    assert replace_all.ok is True
    assert (tmp_path / "a.txt").read_text(encoding="utf-8") == "baz\nbaz\n"


def test_list_dir_glob_and_search_text(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src/app.py").write_text("def main():\n    print('needle')\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("# Demo\n", encoding="utf-8")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git/config").write_text("secret\n", encoding="utf-8")
    ctx = WorkspaceContext(tmp_path)

    listed = execute_tool("list_dir", {"path": ".", "max_depth": 2}, ctx)
    assert listed.ok is True
    assert "src/" in listed.output
    assert "src/app.py" in listed.output
    assert ".git" not in listed.output

    globbed = execute_tool("glob_files", {"pattern": "*.py"}, ctx)
    assert globbed.ok is True
    assert "src/app.py" in globbed.output

    searched = execute_tool("search_text", {"pattern": "needle"}, ctx)
    assert searched.ok is True
    assert "src/app.py:2:" in searched.output

    no_git = execute_tool("search_text", {"pattern": "secret"}, ctx)
    assert "(no matches)" in no_git.output


def test_run_command_and_unknown_tool(tmp_path: Path) -> None:
    ctx = WorkspaceContext(tmp_path)
    ok = execute_tool("run_command", {"command": "echo hello-agent"}, ctx)
    assert ok.ok is True
    assert "hello-agent" in ok.output
    assert ok.summary == "exit 0"

    fail = execute_tool("run_command", {"command": "exit 3"}, ctx)
    assert fail.ok is False
    assert fail.summary == "exit 3"

    unknown = execute_tool("does_not_exist", {}, ctx)
    assert unknown.ok is False
    assert "Unknown tool" in unknown.output

    outside = execute_tool("read_file", {"path": "../secret.txt"}, ctx)
    assert outside.ok is False
    assert "outside the workspace" in outside.output


def test_python_fallback_and_rust_bridge(tmp_path: Path) -> None:
    from colabridge.harness.tools import active_backend, find_rust_agent_bin

    (tmp_path / "x.py").write_text("val = 42\n", encoding="utf-8")
    ctx = WorkspaceContext(tmp_path)

    py_res = execute_tool("read_file", {"path": "x.py"}, ctx, use_rust=False)
    assert py_res.ok is True
    assert "1: val = 42" in py_res.output

    if find_rust_agent_bin() is not None:
        assert active_backend() == "rust"
        rs_res = execute_tool("read_file", {"path": "x.py"}, ctx, use_rust=True)
        assert rs_res.ok is True
        assert "1: val = 42" in rs_res.output
        edited = execute_tool(
            "edit_file",
            {"path": "x.py", "target": "42", "replacement": "99"},
            ctx,
            use_rust=True,
        )
        assert edited.ok is True
        assert "(+1 -1)" in edited.summary
        assert (tmp_path / "x.py").read_text(encoding="utf-8") == "val = 99\n"


def test_rust_daemon_reuses_process_and_reports_timing(tmp_path: Path) -> None:
    from colabridge.harness.tools import close_rust_daemon, find_rust_agent_bin

    if find_rust_agent_bin() is None:
        pytest.skip("Rust binary not built")
    (tmp_path / "a.txt").write_text("hello\n", encoding="utf-8")
    ctx = WorkspaceContext(tmp_path)
    try:
        r1 = execute_tool("read_file", {"path": "a.txt"}, ctx, use_rust=True)
        r2 = execute_tool("read_file", {"path": "a.txt"}, ctx, use_rust=True)
        assert r1.ok and r2.ok
        assert r1.backend == "rust"
        assert r2.backend == "rust"
        assert r1.elapsed_ms > 0.0
    finally:
        close_rust_daemon()


def test_rust_daemon_recovers_after_crash_and_handles_worst_cases(tmp_path: Path) -> None:
    from colabridge.harness import tools as tools_mod

    binary = tools_mod.find_rust_agent_bin()
    if binary is None:
        pytest.skip("Rust binary not built")
    (tmp_path / "ok.txt").write_text("alive\n", encoding="utf-8")
    (tmp_path / "bin.dat").write_bytes(b"\x00\x01binary")
    outside = tmp_path.parent / f"{tmp_path.name}_outside_secret.txt"
    outside.write_text("nope", encoding="utf-8")
    link = tmp_path / "escape_link"
    try:
        link.symlink_to(outside)
        ctx = WorkspaceContext(tmp_path)

        first = execute_tool("read_file", {"path": "ok.txt"}, ctx, use_rust=True)
        assert first.ok is True and first.backend == "rust"

        # Simulate daemon crash mid-session.
        daemon = tools_mod._RUST_DAEMON
        assert daemon is not None and daemon._proc is not None
        daemon._proc.kill()
        daemon._proc.wait(timeout=2)

        recovered = execute_tool("read_file", {"path": "ok.txt"}, ctx, use_rust=True)
        assert recovered.ok is True and recovered.backend == "rust"
        assert "alive" in recovered.output

        binary_res = execute_tool("read_file", {"path": "bin.dat"}, ctx, use_rust=True)
        assert binary_res.ok is False
        assert binary_res.summary == "binary file"

        escape_res = execute_tool("read_file", {"path": "escape_link"}, ctx, use_rust=True)
        assert escape_res.ok is False
        assert "outside the workspace" in escape_res.output
    finally:
        tools_mod.close_rust_daemon()
        outside.unlink(missing_ok=True)


def test_git_status_and_diff_tools_python_fallback(tmp_path: Path) -> None:
    import subprocess

    subprocess.run(["git", "init", "-q"], cwd=str(tmp_path), check=True)
    (tmp_path / "hello.txt").write_text("hi\n", encoding="utf-8")
    ctx = WorkspaceContext(tmp_path)

    status_res = execute_tool("git_status", {}, ctx, use_rust=False)
    assert status_res.ok is True
    assert "hello.txt" in status_res.output

    diff_res = execute_tool("git_diff", {}, ctx, use_rust=False)
    assert diff_res.ok is True

    bad_diff = execute_tool("git_diff", {"path": "../outside.txt"}, ctx, use_rust=False)
    assert bad_diff.ok is False
