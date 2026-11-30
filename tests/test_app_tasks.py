"""Tests for reconciling persisted Streamlit task state with agent checkpoints."""

import unittest
from unittest.mock import patch

import app


class AppTaskReconciliationTests(unittest.TestCase):
    def test_running_header_is_reconciled_to_saved_approval_checkpoint(self):
        message = {
            "message_id": "task-1",
            "role": "assistant",
            "content": "running",
            "pending_action": None,
            "metadata": {
                "task_id": "task-1",
                "status": "running",
                "checkpoint_at": "2099-01-01T00:00:00+00:00",
                "agent_state": {
                    "status": "waiting_approval",
                    "current_function_calls": [
                        {"name": "write_file", "args": {"file_path": "draft.txt"}}
                    ],
                    "current_call_index": 0,
                },
            },
        }
        messages = [message]

        def update_message(message_id, updates):
            self.assertEqual(message_id, "task-1")
            message.update(updates)
            return messages

        with (
            patch.dict(app._ACTIVE_AGENT_TASKS, {}, clear=True),
            patch.object(app, "update_chat_message", side_effect=update_message),
        ):
            reconciled = app._reconcile_task_messages(messages)

        self.assertEqual(reconciled[0]["metadata"]["status"], "waiting_approval")
        self.assertEqual(
            reconciled[0]["pending_action"],
            {
                "tool_name": "write_file",
                "arguments": {"file_path": "draft.txt"},
                "status": "pending",
            },
        )

    def test_inconsistent_approval_header_is_reconciled_to_paused_checkpoint(self):
        message = {
            "message_id": "task-2",
            "role": "assistant",
            "content": "approval pending",
            "pending_action": {"tool_name": "write_file", "status": "pending"},
            "metadata": {
                "task_id": "task-2",
                "status": "waiting_approval",
                "agent_state": {"status": "max_iterations", "current_function_calls": []},
            },
        }
        messages = [message]

        def update_message(message_id, updates):
            self.assertEqual(message_id, "task-2")
            message.update(updates)
            return messages

        with (
            patch.dict(app._ACTIVE_AGENT_TASKS, {}, clear=True),
            patch.object(app, "update_chat_message", side_effect=update_message),
        ):
            reconciled = app._reconcile_task_messages(messages)

        self.assertEqual(reconciled[0]["metadata"]["status"], "max_iterations")
        self.assertIsNone(reconciled[0]["pending_action"])


if __name__ == "__main__":
    unittest.main()
