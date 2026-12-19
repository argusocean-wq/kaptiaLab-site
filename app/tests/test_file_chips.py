"""File chips: clickable file references, SVG icons, in-app preview."""
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "app" / "scripts"))

import file_preview  # noqa: E402


class PreviewTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_text_preview(self):
        f = self.dir / "scanner.py"
        f.write_text("print('hi')\n", encoding="utf-8")
        r = file_preview.preview_file(str(f))
        self.assertTrue(r["ok"])
        self.assertEqual(r["kind"], "text")
        self.assertIn("print", r["text"])
        self.assertFalse(r["needs_confirm_open"])

    def test_image_preview_data_uri(self):
        f = self.dir / "photo.png"
        f.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)
        r = file_preview.preview_file(str(f))
        self.assertTrue(r["ok"])
        self.assertEqual(r["kind"], "image")
        self.assertTrue(r["data_uri"].startswith("data:image/png;base64,"))

    def test_missing_file_reason(self):
        r = file_preview.preview_file(str(self.dir / "nope.py"))
        self.assertFalse(r["ok"])
        self.assertIn("找不到", r["error"])

    def test_executable_needs_confirm(self):
        f = self.dir / "Antivirus.bat"
        f.write_text("@echo off\n", encoding="utf-8")
        r = file_preview.preview_file(str(f))
        self.assertTrue(r["needs_confirm_open"])
        blocked = file_preview.open_with_system(str(f), confirmed=False)
        self.assertFalse(blocked["ok"])
        self.assertTrue(blocked["needs_confirm"])

    def test_binary_not_shown_as_text(self):
        f = self.dir / "blob.txt"
        f.write_bytes(b"a\x00b" * 100)
        r = file_preview.preview_file(str(f))
        self.assertEqual(r["kind"], "file")
        self.assertNotIn("text", r)

    def test_archive_metadata_only(self):
        f = self.dir / "backup.zip"
        f.write_bytes(b"PK\x03\x04" + b"\x00" * 10)
        r = file_preview.preview_file(str(f))
        self.assertEqual(r["kind"], "archive")
        self.assertNotIn("text", r)


class UiWiringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.desktop = (ROOT / "app/ui/web/index.html").read_text(encoding="utf-8")
        cls.site = (ROOT / "index.html").read_text(encoding="utf-8")
        cls.bridge = (ROOT / "app/scripts/kaptia_webview.py").read_text(encoding="utf-8")

    def test_desktop_chips_and_viewer(self):
        for token in ("file-chip", "linkifyFileRefs", "openFileViewer",
                      "preview_file", "open_file_system", "open_file_folder",
                      "FILE_ICON_DEFS"):
            self.assertIn(token, self.desktop)

    def test_bridge_methods(self):
        for token in ("def preview_file", "def open_file_system", "def open_file_folder"):
            self.assertIn(token, self.bridge)

    def test_website_preview_demo_and_sw(self):
        self.assertIn("pvFileChips", self.site)
        self.assertIn("file-chip", self.site)
        self.assertIn("kaptia-pages-v43", (ROOT / "sw.js").read_text(encoding="utf-8"))

    def test_release_notes_three_places(self):
        self.assertIn("v2.61", (ROOT / "app/RELEASE_NOTES.md").read_text(encoding="utf-8"))
        self.assertTrue((ROOT / "docs/release-notes/v2.61.md").exists())
        self.assertIn('"v2.61"', (ROOT / "release-notes.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
