"""Unit tests for local workspace upload and download path handling."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import app


class AppWorkspaceTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.workspace = Path(self.temp_dir.name) / "workspace"
        self.workspace.mkdir()
        self.workspace_patch = patch.object(app, "WORKSPACE_DIR", self.workspace)
        self.workspace_patch.start()

    def tearDown(self):
        self.workspace_patch.stop()
        self.temp_dir.cleanup()

    def test_upload_and_download_path_preserve_binary_content(self):
        payload = b"\x00\xfforiginal bytes"
        target = app._local_upload_path("자료.bin")
        app._save_local_upload(target, payload, overwrite=False)

        download_path = app._local_workspace_file_path("자료.bin")
        self.assertEqual(download_path.name, "자료.bin")
        self.assertEqual(download_path.read_bytes(), payload)

    def test_upload_requires_explicit_overwrite(self):
        target = app._local_upload_path("notes.txt")
        app._save_local_upload(target, b"first", overwrite=False)

        with self.assertRaises(FileExistsError):
            app._save_local_upload(target, b"second", overwrite=False)
        self.assertEqual(target.read_bytes(), b"first")

        app._save_local_upload(target, b"second", overwrite=True)
        self.assertEqual(target.read_bytes(), b"second")

    def test_paths_cannot_escape_workspace(self):
        with self.assertRaises(ValueError):
            app._local_upload_path("../outside.txt")
        with self.assertRaises(ValueError):
            app._local_workspace_file_path("../outside.txt")

    def test_upload_does_not_follow_symlink_outside_workspace(self):
        outside = Path(self.temp_dir.name) / "outside.txt"
        outside.write_text("unchanged", encoding="utf-8")
        link = self.workspace / "link.txt"
        try:
            link.symlink_to(outside)
        except (OSError, NotImplementedError) as exc:
            self.skipTest(f"symlink creation is unavailable: {exc}")

        with self.assertRaises(ValueError):
            app._local_upload_path("link.txt")
        with self.assertRaises(ValueError):
            app._local_workspace_file_path("link.txt")
        self.assertEqual(outside.read_text(encoding="utf-8"), "unchanged")


if __name__ == "__main__":
    unittest.main()
