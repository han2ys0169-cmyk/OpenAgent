"""Tests for the shared JSON conversation history helpers."""

import json
import tempfile
import unittest
from pathlib import Path

from backend.chat_history import (
    append_chat_message,
    load_chat_history,
    save_chat_history,
    update_chat_message,
)


class ChatHistoryTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.history_path = Path(self.temp_dir.name) / "database" / "chat_history.json"

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_missing_file_is_created_with_empty_list(self):
        self.assertEqual(load_chat_history(self.history_path), [])
        self.assertTrue(self.history_path.is_file())
        self.assertEqual(json.loads(self.history_path.read_text(encoding="utf-8")), [])

    def test_messages_and_metadata_are_persisted_and_loaded(self):
        user_message = {"role": "user", "content": "파일 목록을 보여줘"}
        assistant_message = {
            "role": "assistant",
            "content": "memo.txt가 있습니다.",
            "metadata": {
                "model": "test-model",
                "called_tools": ["list_files"],
                "success": True,
                "latency_ms": 123,
            },
        }

        append_chat_message(user_message, self.history_path)
        appended_history = append_chat_message(assistant_message, self.history_path)

        self.assertEqual(appended_history, [user_message, assistant_message])
        self.assertEqual(load_chat_history(self.history_path), appended_history)

    def test_save_can_clear_the_shared_history(self):
        append_chat_message({"role": "user", "content": "지울 대화"}, self.history_path)

        save_chat_history([], self.history_path)

        self.assertEqual(load_chat_history(self.history_path), [])

    def test_update_changes_one_message_and_keeps_other_messages(self):
        first = {"message_id": "first", "role": "assistant", "content": "승인 대기"}
        second = {"role": "user", "content": "다음 요청"}
        save_chat_history([first, second], self.history_path)

        updated = update_chat_message(
            "first",
            {"content": "완료", "pending_action": {"status": "approved"}},
            self.history_path,
        )

        self.assertEqual(updated[0]["content"], "완료")
        self.assertEqual(updated[0]["pending_action"]["status"], "approved")
        self.assertEqual(updated[1], second)


if __name__ == "__main__":
    unittest.main()
