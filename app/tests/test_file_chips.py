"""File chips: click opens directly with the system program, no preview tab."""
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "app" / "scripts"))

import file_open  # noqa: E402


class OpenTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_resolve_absolute_and_bare_name_in_output_dir(self):
        f = self.dir / "scanner.py"
        f.write_text("print('hi')\n", encoding="utf-8")
        self.assertEqual(file_open.resolve_reference(str(f)), f)

    def test_missing_file_reason(self):
        r = file_open.open_with_system(str(self.dir / "nope.py"))
        self.assertFalse(r["ok"])
        self.assertIn("找不到", r["error"])

    def test_executable_needs_confirm(self):
        f = self.dir / "Antivirus.bat"
        f.write_text("@echo off\n", encoding="utf-8")
        blocked = file_open.open_with_system(str(f), confirmed=False)
        self.assertFalse(blocked["ok"])
        self.assertTrue(blocked["needs_confirm"])

    def test_no_preview_module_or_bridge(self):
        self.assertFalse((ROOT / "app/scripts/file_preview.py").exists())
        bridge = (ROOT / "app/scripts/kaptia_webview.py").read_text(encoding="utf-8")
        self.assertNotIn("def preview_file", bridge)
        self.assertNotIn("file_preview", bridge)


class UiWiringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.desktop = (ROOT / "app/ui/web/index.html").read_text(encoding="utf-8")
        cls.site = (ROOT / "index.html").read_text(encoding="utf-8")
        cls.bridge = (ROOT / "app/scripts/kaptia_webview.py").read_text(encoding="utf-8")

    def test_desktop_chips_open_directly_no_viewer(self):
        for token in ("file-chip", "linkifyFileRefs", "openFileChip",
                      "open_file_system", "open_file_folder", "FILE_ICON_DEFS"):
            self.assertIn(token, self.desktop)
        for token in ("file-viewer", "openFileViewer", "preview_file"):
            self.assertNotIn(token, self.desktop)

    def test_bridge_methods(self):
        for token in ("def open_file_system", "def open_file_folder"):
            self.assertIn(token, self.bridge)

    def test_website_preview_demo_and_sw(self):
        self.assertIn("pvFileChips", self.site)
        self.assertIn("file-chip", self.site)
        self.assertNotIn("file-viewer", self.site)
        self.assertIn("kaptia-pages-v46", (ROOT / "sw.js").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
