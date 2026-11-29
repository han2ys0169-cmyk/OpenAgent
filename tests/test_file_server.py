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

    def test_write_file_creates_parent_directories_and_overwrites_content(self):
        result = file_server.write_file("new/nested.txt", "처음 내용")
        self.assertIn("저장했습니다", result)
        self.assertEqual((self.workspace / "new" / "nested.txt").read_text(encoding="utf-8"), "처음 내용")

        file_server.write_file("new/nested.txt", "바뀐 내용")
        self.assertEqual((self.workspace / "new" / "nested.txt").read_text(encoding="utf-8"), "바뀐 내용")

    def test_write_file_rejects_parent_directory_access(self):
        with self.assertRaises(ValueError):
            file_server.write_file("../escaped.txt", "외부 쓰기")
        self.assertFalse((self.root / "escaped.txt").exists())

    def test_edit_file_replaces_matching_text(self):
        result = file_server.edit_file("notes.txt", "첫 번째 메모", "수정된 메모")

        self.assertIn("수정했습니다", result)
        self.assertEqual(
            file_server.read_file("notes.txt"),
            "수정된 메모\nOpenAgent 회의 일정\n",
        )

    def test_edit_file_reports_missing_file_or_target_text(self):
        self.assertIn("찾을 수 없습니다", file_server.edit_file("missing.txt", "x", "y"))
        self.assertIn("찾지 못했습니다", file_server.edit_file("notes.txt", "없음", "y"))

    def test_edit_file_rejects_parent_directory_access(self):
        with self.assertRaises(ValueError):
            file_server.edit_file("../secret.txt", "비밀", "수정")

    def test_delete_file_deletes_file_and_refuses_directory(self):
        self.assertIn("삭제했습니다", file_server.delete_file("notes.txt"))
        self.assertFalse((self.workspace / "notes.txt").exists())
        self.assertIn("디렉터리 삭제는 허용되지 않습니다", file_server.delete_file("docs"))
        self.assertTrue((self.workspace / "docs").is_dir())

    def test_delete_file_rejects_parent_directory_access(self):
        with self.assertRaises(ValueError):
            file_server.delete_file("../secret.txt")
        self.assertTrue((self.root / "secret.txt").exists())


if __name__ == "__main__":
    unittest.main()
