"""Thread-safe JSON persistence for the shared Streamlit conversation."""

import json
import os
from pathlib import Path
import tempfile
import threading

from backend.supabase_store import get_supabase_store


CHAT_HISTORY_PATH = Path(__file__).resolve().parent.parent / "database" / "chat_history.json"
_CHAT_HISTORY_LOCK = threading.RLock()


def _read_unlocked(path: Path) -> list[dict]:
    if not path.exists():
        _write_unlocked(path, [])
        return []

    try:
        messages = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []

    if not isinstance(messages, list):
        return []
    return [
        message
        for message in messages
        if isinstance(message, dict)
        and isinstance(message.get("role"), str)
        and isinstance(message.get("content"), str)
    ]


def _write_unlocked(path: Path, messages: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            json.dump(messages, temporary_file, ensure_ascii=False, indent=2)
            temporary_file.write("\n")
        os.replace(temporary_path, path)
    except Exception:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise


def load_chat_history(path: str | Path = CHAT_HISTORY_PATH) -> list[dict]:
    """Load messages, creating an empty JSON list on first use."""
    if Path(path) == CHAT_HISTORY_PATH:
        store = get_supabase_store()
        if store is not None:
            return store.load_chat_history()
    with _CHAT_HISTORY_LOCK:
        return _read_unlocked(Path(path))


def save_chat_history(messages: list[dict], path: str | Path = CHAT_HISTORY_PATH) -> None:
    """Replace the shared history with the provided message list."""
    if Path(path) == CHAT_HISTORY_PATH:
        store = get_supabase_store()
        if store is not None:
            store.save_chat_history(messages)
            return
    with _CHAT_HISTORY_LOCK:
        _write_unlocked(Path(path), messages)


def append_chat_message(message: dict, path: str | Path = CHAT_HISTORY_PATH) -> list[dict]:
    """Append to the latest on-disk history and return the merged list."""
    if Path(path) == CHAT_HISTORY_PATH:
        store = get_supabase_store()
        if store is not None:
            return store.append_chat_message(message)
    with _CHAT_HISTORY_LOCK:
        history_path = Path(path)
        messages = _read_unlocked(history_path)
        messages.append(message)
        _write_unlocked(history_path, messages)
        return messages


def update_chat_message(
    message_id: str,
    updates: dict,
    path: str | Path = CHAT_HISTORY_PATH,
) -> list[dict]:
    """Update one message by ID without overwriting newer messages from other sessions."""
    if Path(path) == CHAT_HISTORY_PATH:
        store = get_supabase_store()
        if store is not None:
            return store.update_chat_message(message_id, updates)
    with _CHAT_HISTORY_LOCK:
        history_path = Path(path)
        messages = _read_unlocked(history_path)
        for message in messages:
            if message.get("message_id") == message_id:
                message.update(updates)
                _write_unlocked(history_path, messages)
                break
        return messages
