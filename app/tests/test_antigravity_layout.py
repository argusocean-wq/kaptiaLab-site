"""Antigravity-style layout/texture with LAA original white palette kept."""
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
DESKTOP = (ROOT / "ui" / "web" / "index.html").read_text(encoding="utf-8")
SITE = (REPO / "index.html").read_text(encoding="utf-8")
SW = (REPO / "sw.js").read_text(encoding="utf-8")


class AntigravityLayoutTests(unittest.TestCase):
    def test_desktop_layout_texture(self):
        self.assertIn("Antigravity-style layout", DESKTOP)
        for marker in (".app{gap:10px;padding:10px}",
                       "border-radius:22px",
                       ".side-action,.history-item{border-radius:999px",
                       ".composer{border-radius:28px",
                       ".settings-card,.model-card,.context-tool-hint{border-radius:16px}",
                       ".primary,.secondary,.outline-btn{border-radius:999px"):
            self.assertIn(marker, DESKTOP)

    def test_original_white_palette_kept(self):
        # Original LAA light palette unchanged; no Antigravity blue/cool tint.
        for marker in ("--bg:#fcfcfb", "--side:#f6f6f5", "--panel:#ffffff",
                       "--text:#1b1b1a", "--accent:#20201f"):
            self.assertIn(marker, DESKTOP)
        self.assertNotIn("#1a73e8", DESKTOP)
        self.assertNotIn("#f8f9fc", DESKTOP)
        # Dark mode still switchable.
        self.assertIn('body:has(#theme-select option[value="dark"]:checked)', DESKTOP)

    def test_ids_preserved(self):
        for marker in ('id="chat-input"', 'id="new-conversation"',
                       'id="local-model"', 'id="window-close"'):
            self.assertIn(marker, DESKTOP)

    def test_website_preview_sync_and_sw(self):
        self.assertIn("Antigravity-style layout", SITE)
        self.assertIn(".pv-composer{border-radius:28px", SITE)
        self.assertIn("--pv-bg:#fcfcfb", SITE)
        self.assertIn("kaptia-pages-v43", SW)

    def test_release_notes_three_places(self):
        notes = (ROOT / "RELEASE_NOTES.md").read_text(encoding="utf-8")
        per_version = (REPO / "docs" / "release-notes" / "v2.59.md").read_text(encoding="utf-8")
        data = json.loads((REPO / "release-notes.json").read_text(encoding="utf-8"))
        self.assertIn("v2.59", notes)
        self.assertIn("Antigravity", per_version)
        self.assertIn("v2.59", data)


if __name__ == "__main__":
    unittest.main()
