"""Regression tests for the desktop WebView viewport layout."""
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
HTML = (ROOT / "ui" / "web" / "index.html").read_text(encoding="utf-8")


class DesktopLayoutTests(unittest.TestCase):
    def test_desktop_shell_is_anchored_to_webview_client_rect(self) -> None:
        self.assertIn("html,body{position:relative;width:100%;height:100%;min-width:0;min-height:0;margin:0;overflow:hidden;}", HTML)
        self.assertIn(".app{position:fixed;inset:0;display:grid;width:auto;height:auto;", HTML)
        self.assertIn("grid-template-columns:252px minmax(0,1fr)", HTML)
        self.assertNotIn("grid-template-columns:0 252px minmax(0,1fr)", HTML)

    def test_main_content_cannot_shrink_to_sidebar_width(self) -> None:
        self.assertIn(".main{width:auto;min-width:0;min-height:0;}", HTML)
        self.assertIn(".workspace-body,.chat-area,.messages,.composer-wrap{width:100%;min-width:0;}", HTML)

    def test_responsive_breakpoints_are_preserved(self) -> None:
        self.assertIn("@media(max-width:850px)", HTML)
        self.assertIn(".app{grid-template-columns:220px minmax(0,1fr)}", HTML)
        self.assertIn("@media(max-width:640px)", HTML)


if __name__ == "__main__":
    unittest.main()
