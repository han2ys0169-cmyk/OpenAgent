"""Unit tests for the Supabase adapter using a local in-memory fake client."""

import unittest
from unittest.mock import patch

from backend.supabase_store import (
    SupabaseConfigurationError,
    SupabaseStore,
    get_supabase_store,
    reset_supabase_store_for_tests,
)


class FakeResponse:
    def __init__(self, data):
        self.data = data


class FakeQuery:
    def __init__(self, client, table):
        self.client = client
        self.table = table
        self.action = "select"
        self.payload = None
        self.filters = []
        self.ordering = None
        self.row_limit = None

    def select(self, *_args):
        self.action = "select"
        return self

    def insert(self, payload):
        self.action = "insert"
        self.payload = payload
        return self

    def update(self, payload):
        self.action = "update"
        self.payload = payload
        return self

    def delete(self):
        self.action = "delete"
        return self

    def gte(self, column, value):
        self.filters.append((column, lambda item: item.get(column, 0) >= value))
        return self

    def eq(self, column, value):
        self.filters.append((column, lambda item: item.get(column) == value))
        return self

    def order(self, column, desc=False):
        self.ordering = (column, desc)
        return self

    def limit(self, value):
        self.row_limit = value
        return self

    def execute(self):
        rows = self.client.tables[self.table]
        selected = [
            row for row in rows
            if all(predicate(row) for _, predicate in self.filters)
        ]
        if self.action == "insert":
            payloads = self.payload if isinstance(self.payload, list) else [self.payload]
            for payload in payloads:
                rows.append({"id": self.client.next_id, **payload})
                self.client.next_id += 1
            return FakeResponse([])
        if self.action == "update":
            for row in selected:
                row.update(self.payload)
            return FakeResponse(selected)
        if self.action == "delete":
            self.client.tables[self.table] = [row for row in rows if row not in selected]
            return FakeResponse(selected)
        if self.ordering:
            column, desc = self.ordering
            selected.sort(key=lambda item: item.get(column), reverse=desc)
        if self.row_limit is not None:
            selected = selected[:self.row_limit]
        return FakeResponse([dict(row) for row in selected])


class FakeBucket:
    def __init__(self):
        self.files = {}
        self.upload_calls = []

    def list(self, prefix="", options=None):
        prefix = prefix.strip("/")
        start = f"{prefix}/" if prefix else ""
        entries = {}
        for path in self.files:
            if not path.startswith(start):
                continue
            remainder = path[len(start):]
            if not remainder:
                continue
            name = remainder.split("/", 1)[0]
            is_folder = "/" in remainder
            entries[name] = {
                "name": name,
                "id": None if is_folder else "object-id",
                "metadata": None,
            }
        result = sorted(entries.values(), key=lambda entry: entry["name"])
        options = options or {}
        offset = options.get("offset", 0)
        return result[offset:offset + options.get("limit", 1000)]

    def download(self, path):
        return self.files[path]

    def upload(self, path, content, file_options=None):
        options = dict(file_options or {})
        self.upload_calls.append((path, options))
        if path in self.files and options.get("upsert") == "false":
            raise FileExistsError(path)
        self.files[path] = content

    def remove(self, paths):
        for path in paths:
            self.files.pop(path, None)


class FakeStorage:
    def __init__(self):
        self.bucket = FakeBucket()

    def from_(self, _bucket_name):
        return self.bucket


class FakeSupabaseClient:
    def __init__(self):
        self.tables = {"chat_messages": [], "benchmark_logs": []}
        self.next_id = 1
        self.storage = FakeStorage()

    def table(self, name):
        return FakeQuery(self, name)


class SupabaseStoreTests(unittest.TestCase):
    def setUp(self):
        self.client = FakeSupabaseClient()
        self.store = SupabaseStore(self.client)

    def test_chat_messages_can_be_appended_loaded_updated_and_cleared(self):
        message = {"message_id": "one", "role": "assistant", "content": "pending"}
        self.assertEqual(self.store.append_chat_message(message), [message])
        self.assertEqual(self.store.load_chat_history(), [message])

        updated = self.store.update_chat_message("one", {"content": "done"})
        self.assertEqual(updated[0]["content"], "done")

        self.store.save_chat_history([])
        self.assertEqual(self.store.load_chat_history(), [])

    def test_recent_benchmark_logs_are_limited_and_chronological(self):
        for index in range(7):
            self.store.append_benchmark_log({"prompt": str(index)})

        recent = self.store.load_recent_benchmark_logs(5)

        self.assertEqual([row["prompt"] for row in recent], ["2", "3", "4", "5", "6"])

    def test_workspace_objects_support_nested_list_and_mutations(self):
        self.store.write_file_bytes("docs/plan.txt", b"plan")
        self.store.write_file_bytes("notes.txt", b"notes")

        self.assertEqual(self.store.list_entries(""), [
            {"name": "docs", "id": None, "metadata": None},
            {"name": "notes.txt", "id": "object-id", "metadata": None},
        ])
        self.assertEqual(self.store.walk_files(), ["docs/plan.txt", "notes.txt"])
        self.assertEqual(self.store.read_file_bytes("docs/plan.txt"), b"plan")
        self.store.delete_file("notes.txt")
        self.assertEqual(self.store.walk_files(), ["docs/plan.txt"])

    def test_korean_workspace_names_round_trip_through_ascii_object_keys(self):
        original_path = "자료/할일.txt"
        self.store.write_file_bytes(original_path, "오늘 할 일".encode("utf-8"))

        stored_path = next(iter(self.client.storage.bucket.files))
        self.assertTrue(stored_path.isascii())
        self.assertEqual(self.store.walk_files(), [original_path])
        self.assertEqual(
            self.store.read_file_bytes(original_path).decode("utf-8"),
            "오늘 할 일",
        )

        self.store.delete_file(original_path)
        self.assertEqual(self.store.walk_files(), [])

    def test_binary_upload_refuses_overwrite_unless_explicitly_enabled(self):
        content = b"\x00\xffbinary payload"

        self.store.upload_file_bytes(
            "report.bin", content, content_type="application/octet-stream"
        )
        self.assertEqual(self.store.read_file_bytes("report.bin"), content)
        self.assertEqual(
            self.client.storage.bucket.upload_calls[-1][1],
            {"upsert": "false", "content-type": "application/octet-stream"},
        )

        with self.assertRaises(FileExistsError):
            self.store.upload_file_bytes("report.bin", b"replacement")

        self.store.upload_file_bytes("report.bin", b"replacement", overwrite=True)
        self.assertEqual(self.store.read_file_bytes("report.bin"), b"replacement")
        self.assertEqual(
            self.client.storage.bucket.upload_calls[-1][1]["upsert"], "true"
        )

    def test_partial_supabase_configuration_is_reported(self):
        reset_supabase_store_for_tests()
        with patch.dict("os.environ", {"SUPABASE_URL": "https://example.supabase.co"}, clear=True):
            with self.assertRaises(SupabaseConfigurationError):
                get_supabase_store()
        reset_supabase_store_for_tests()

    def test_missing_supabase_configuration_keeps_local_storage_mode(self):
        reset_supabase_store_for_tests()
        with patch.dict("os.environ", {}, clear=True):
            self.assertIsNone(get_supabase_store())


if __name__ == "__main__":
    unittest.main()
