"""Optional Supabase persistence for chat, logs, and workspace files.

When Supabase credentials are absent, callers keep using the existing local
file-based implementation. The Supabase SDK is imported lazily so local unit
tests and offline development do not require a live Supabase project.
"""

from __future__ import annotations

import os
from threading import Lock
from typing import Any


CHAT_TABLE = "chat_messages"
LOG_TABLE = "benchmark_logs"
DEFAULT_BUCKET = "openagent-workspace"


class SupabaseConfigurationError(RuntimeError):
    """Raised when Supabase is only partially configured."""


class SupabaseStore:
    """Small server-side adapter around the Supabase Python client."""

    def __init__(self, client: Any, bucket: str = DEFAULT_BUCKET):
        self.client = client
        self.bucket = bucket

    def load_chat_history(self) -> list[dict]:
        response = (
            self.client.table(CHAT_TABLE)
            .select("id,message")
            .order("id")
            .execute()
        )
        return [
            row["message"]
            for row in response.data
            if isinstance(row.get("message"), dict)
        ]

    def save_chat_history(self, messages: list[dict]) -> None:
        self.client.table(CHAT_TABLE).delete().gte("id", 0).execute()
        if messages:
            self.client.table(CHAT_TABLE).insert(
                [{"message": message} for message in messages]
            ).execute()

    def append_chat_message(self, message: dict) -> list[dict]:
        self.client.table(CHAT_TABLE).insert({"message": message}).execute()
        return self.load_chat_history()

    def update_chat_message(self, message_id: str, updates: dict) -> list[dict]:
        response = (
            self.client.table(CHAT_TABLE)
            .select("id,message")
            .order("id")
            .execute()
        )
        for row in response.data:
            message = row.get("message")
            if isinstance(message, dict) and message.get("message_id") == message_id:
                message.update(updates)
                self.client.table(CHAT_TABLE).update({"message": message}).eq(
                    "id", row["id"]
                ).execute()
                break
        return self.load_chat_history()

    def append_benchmark_log(self, log: dict) -> None:
        self.client.table(LOG_TABLE).insert(log).execute()

    def load_recent_benchmark_logs(self, limit: int = 5) -> list[dict]:
        response = (
            self.client.table(LOG_TABLE)
            .select("timestamp,prompt,model,called_tools,success,latency_ms")
            .order("id", desc=True)
            .limit(limit)
            .execute()
        )
        return list(reversed(response.data))

    def list_entries(self, prefix: str = "") -> list[dict]:
        """List the immediate children of a bucket folder, handling pagination."""
        bucket = self.client.storage.from_(self.bucket)
        entries: list[dict] = []
        offset = 0
        page_size = 1000
        while True:
            page = bucket.list(
                prefix,
                {
                    "limit": page_size,
                    "offset": offset,
                    "sortBy": {"column": "name", "order": "asc"},
                },
            )
            entries.extend(page or [])
            if len(page or []) < page_size:
                return entries
            offset += page_size

    def walk_files(self, prefix: str = "") -> list[str]:
        """Return all file object paths below a folder."""
        found: list[str] = []
        for entry in self.list_entries(prefix):
            name = entry.get("name")
            if not name:
                continue
            path = f"{prefix}/{name}" if prefix else name
            if _is_folder_entry(entry):
                found.extend(self.walk_files(path))
            else:
                found.append(path)
        return found

    def read_file_bytes(self, path: str) -> bytes:
        return self.client.storage.from_(self.bucket).download(path)

    def write_file_bytes(self, path: str, content: bytes) -> None:
        self.client.storage.from_(self.bucket).upload(
            path,
            content,
            file_options={"upsert": "true", "content-type": "text/plain; charset=utf-8"},
        )

    def delete_file(self, path: str) -> None:
        self.client.storage.from_(self.bucket).remove([path])


def _is_folder_entry(entry: dict) -> bool:
    # Supabase Storage represents virtual folders without an object ID.
    return entry.get("id") is None and not entry.get("metadata")


_store: SupabaseStore | None = None
_store_lock = Lock()


def get_supabase_store() -> SupabaseStore | None:
    """Create a cached store if configured, otherwise select local persistence."""
    global _store
    url = os.getenv("SUPABASE_URL", "").strip()
    secret_key = os.getenv("SUPABASE_SECRET_KEY", "").strip()
    if not url and not secret_key:
        return None
    if not url or not secret_key:
        raise SupabaseConfigurationError(
            "Supabase를 사용하려면 SUPABASE_URL과 SUPABASE_SECRET_KEY를 모두 설정해야 합니다."
        )

    with _store_lock:
        if _store is None:
            try:
                from supabase import create_client
            except ImportError as exc:
                raise SupabaseConfigurationError(
                    "Supabase 저장소가 설정되어 있지만 supabase 패키지가 설치되지 않았습니다."
                ) from exc

            _store = SupabaseStore(
                create_client(url, secret_key),
                bucket=os.getenv("SUPABASE_STORAGE_BUCKET", DEFAULT_BUCKET).strip()
                or DEFAULT_BUCKET,
            )
        return _store


def reset_supabase_store_for_tests() -> None:
    """Clear the cached client; intended for tests and configuration reloads."""
    global _store
    with _store_lock:
        _store = None
