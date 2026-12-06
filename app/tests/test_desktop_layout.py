"""Regression tests for desktop WebView full-width layout."""
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
HTML = (ROOT / "ui" / "web" / "index.html").read_text(encoding="utf-8")


class DesktopLayoutTests(unittest.TestCase):
    def test_app_root_explicitly_tracks_webview_viewport_width(self) -> None:
        self.assertIn("html,body{width:100%;min-width:0;}", HTML)
        self.assertIn(".app{width:100vw;min-width:0;grid-template-columns:0 252px minmax(0,1fr);}", HTML)

    def test_main_content_cannot_shrink_to_sidebar_width(self) -> None:
        self.assertIn(".main{width:100%;min-width:0;}", HTML)
        self.assertIn(".workspace-body,.chat-area,.messages,.composer-wrap{width:100%;min-width:0;}", HTML)

    def test_responsive_breakpoints_are_preserved(self) -> None:
        self.assertIn("@media(max-width:850px)", HTML)
        self.assertIn("@media(max-width:640px)", HTML)


if __name__ == "__main__":
    unittest.main()
