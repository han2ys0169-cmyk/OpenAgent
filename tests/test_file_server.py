"""Unit tests for the workspace file server tools."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mcp_servers import file_server


class FileServerTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.workspace = self.root / "workspace"
        self.workspace.mkdir()
        (self.workspace / "notes.txt").write_text(
            "첫 번째 메모\nOpenAgent 회의 일정\n", encoding="utf-8"
        )
        docs = self.workspace / "docs"
        docs.mkdir()
        (docs / "plan.txt").write_text("OpenAgent 구현 계획\n", encoding="utf-8")
        (self.root / "secret.txt").write_text("workspace 밖의 비밀\n", encoding="utf-8")

        self.workspace_patch = patch.object(
            file_server, "WORKSPACE_DIR", self.workspace.resolve()
        )
        self.workspace_patch.start()

    def tearDown(self):
        self.workspace_patch.stop()
        self.temp_dir.cleanup()

    def test_list_files_returns_workspace_entries(self):
        self.assertEqual(file_server.list_files(), ["docs/", "notes.txt"])

    def test_read_file_reads_workspace_text(self):
        self.assertEqual(
            file_server.read_file("notes.txt"),
            "첫 번째 메모\nOpenAgent 회의 일정\n",
        )

    def test_search_files_finds_text_recursively_case_insensitive(self):
        self.assertCountEqual(
            file_server.search_files("openagent"),
            [
                "docs/plan.txt:1 -> OpenAgent 구현 계획",
                "notes.txt:2 -> OpenAgent 회의 일정",
            ],
        )

    def test_list_files_rejects_parent_directory_access(self):
        with self.assertRaises(ValueError):
            file_server.list_files("../")

    def test_read_file_rejects_parent_directory_access(self):
        with self.assertRaises(ValueError):
            file_server.read_file("../secret.txt")

    def test_search_files_rejects_parent_directory_access(self):
        with self.assertRaises(ValueError):
            file_server.search_files("비밀", "../")


if __name__ == "__main__":
    unittest.main()
