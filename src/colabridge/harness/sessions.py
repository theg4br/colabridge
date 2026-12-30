"""Persistent chat sessions and automatic workspace context loader."""

from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..core.config import get_config_dir

CHATS_DIRNAME = "chats"
CONTEXT_FILENAMES = ("AGENTS.md", "COLABRIDGE.md", "README.md")
MAX_CONTEXT_CHARS = 3500
MAX_CONTEXT_PER_FILE = 1800
_IGNORED_ENTRIES = frozenset({".git", ".venv", "__pycache__", "node_modules", "target"})


@dataclass
class ChatSession:
    """A persisted multi-turn agent conversation."""

    id: str
    title: str
    model: str
    workspace: str
    mode: str
    created_at: float
    updated_at: float
    messages: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "model": self.model,
            "workspace": self.workspace,
            "mode": self.mode,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "messages": self.messages,
        }

    @property
    def turns(self) -> int:
        return sum(1 for msg in self.messages if msg.get("role") == "user")


def chats_dir() -> Path:
    """Directory where persistent chat session JSON files live."""
    return get_config_dir() / CHATS_DIRNAME


def _session_file(session_id: str) -> Path:
    safe_id = "".join(ch for ch in session_id if ch.isalnum() or ch in ("-", "_"))
    if not safe_id:
        raise ValueError(f"Invalid session id: {session_id!r}")
    return chats_dir() / f"{safe_id}.json"


def _write_private(path: Path, data: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        path.parent.chmod(0o700)
    except OSError:
        pass
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2)
            handle.write("\n")
        try:
            tmp.chmod(0o600)
        except OSError:
            pass
        os.replace(tmp, path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return path


def auto_title(text: str, *, max_len: int = 48) -> str:
    """Generate a compact session title from the first user prompt."""
    cleaned = " ".join((text or "").split())
    if not cleaned:
        return "New chat"
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max_len - 1].rstrip() + "…"


def create_chat_session(
    *,
    model: str,
    workspace: Path | str,
    mode: str = "ask",
    title: str = "New chat",
    messages: list[dict[str, Any]] | None = None,
) -> ChatSession:
    """Create a new in-memory chat session with a unique id."""
    now = time.time()
    return ChatSession(
        id=f"chat-{int(now)}-{uuid.uuid4().hex[:6]}",
        title=title,
        model=model,
        workspace=str(workspace),
        mode=mode,
        created_at=now,
        updated_at=now,
        messages=list(messages) if messages is not None else [],
    )


def save_chat_session(session: ChatSession) -> Path:
    """Persist a chat session atomically with owner-only permissions."""
    session.updated_at = time.time()
    if session.title == "New chat":
        for msg in session.messages:
            if msg.get("role") == "user" and isinstance(msg.get("content"), str):
                session.title = auto_title(msg["content"])
                break
    return _write_private(_session_file(session.id), session.to_dict())


def load_chat_session(session_id: str) -> ChatSession | None:
    """Load a persisted chat session by id, or return None if missing/invalid."""
    try:
        path = _session_file(session_id)
    except ValueError:
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get("id"), str):
        return None
    raw_msgs = data.get("messages")
    messages = raw_msgs if isinstance(raw_msgs, list) else []
    return ChatSession(
        id=data["id"],
        title=str(data.get("title") or "Untitled"),
        model=str(data.get("model") or ""),
        workspace=str(data.get("workspace") or ""),
        mode=str(data.get("mode") or "ask"),
        created_at=float(data.get("created_at") or 0.0),
        updated_at=float(data.get("updated_at") or 0.0),
        messages=[m for m in messages if isinstance(m, dict)],
    )


def list_chat_sessions(*, limit: int = 20) -> list[ChatSession]:
    """Return saved chat sessions sorted by most recently updated."""
    directory = chats_dir()
    if not directory.is_dir():
        return []
    sessions: list[ChatSession] = []
    for path in directory.glob("*.json"):
        session = load_chat_session(path.stem)
        if session is not None:
            sessions.append(session)
    sessions.sort(key=lambda s: s.updated_at, reverse=True)
    return sessions[:limit]


def delete_chat_session(session_id: str) -> bool:
    """Delete a saved chat session file. Returns True when a file was removed."""
    try:
        path = _session_file(session_id)
    except ValueError:
        return False
    try:
        path.unlink()
    except FileNotFoundError:
        return False
    return True


def estimate_tokens(messages: list[dict[str, Any]]) -> int:
    """Fast heuristic token estimate (~4 chars/token) for context budget display."""
    chars = 0
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, str):
            chars += len(content)
        tool_calls = msg.get("tool_calls")
        if isinstance(tool_calls, list):
            chars += len(json.dumps(tool_calls))
    return max(chars // 4, 0)


def format_tokens(count: int) -> str:
    """Format token count concisely (e.g. '420' or '1.8k')."""
    if count < 1000:
        return str(count)
    return f"{count / 1000.0:.1f}k"


def load_workspace_context(root: Path) -> tuple[str, list[str]]:
    """Collect compact project context (top-level layout + instruction files).

    Returns ``(context_text, loaded_filenames)``.
    """
    loaded: list[str] = []
    sections: list[str] = []
    try:
        entries = sorted(
            (p.name + ("/" if p.is_dir() else ""))
            for p in root.iterdir()
            if p.name not in _IGNORED_ENTRIES
        )[:40]
        if entries:
            sections.append("Top-level layout: " + ", ".join(entries))
    except OSError:
        pass

    budget = MAX_CONTEXT_CHARS
    for name in CONTEXT_FILENAMES:
        path = root / name
        if not path.is_file() or budget <= 200:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            continue
        if not text:
            continue
        cap = min(MAX_CONTEXT_PER_FILE, budget)
        snippet = text if len(text) <= cap else text[:cap].rstrip() + "\n... [truncated]"
        sections.append(f"[{name}]\n{snippet}")
        loaded.append(name)
        budget -= len(snippet)

    return "\n\n".join(sections), loaded
