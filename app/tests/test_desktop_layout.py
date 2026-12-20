"""Regression tests for the desktop WebView viewport layout."""
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
HTML = (ROOT / "ui" / "web" / "index.html").read_text(encoding="utf-8")


class DesktopLayoutTests(unittest.TestCase):
    def test_desktop_shell_is_anchored_to_webview_client_rect(self) -> None:
        self.assertIn("html,body{position:relative;width:100%;height:100%;min-width:0;min-height:0;margin:0;overflow:hidden;}", HTML)
        self.assertIn(".app{position:fixed;inset:0;display:grid;width:auto;height:auto;", HTML)
        self.assertIn("grid-template-columns:80px 240px minmax(0,1fr)", HTML)
        self.assertNotIn("grid-template-columns:0 252px minmax(0,1fr)", HTML)

    def test_main_content_cannot_shrink_to_sidebar_width(self) -> None:
        self.assertIn(".main{width:auto;min-width:0;min-height:0;}", HTML)
        self.assertIn(".workspace-body,.chat-area,.messages,.composer-wrap{width:100%;min-width:0;}", HTML)

    def test_composer_and_topbar_controls(self) -> None:
        # Round send button, capsule mode pill, type icon, large radius.
        self.assertIn(".send{display:inline-flex;align-items:center;justify-content:center;width:32px;height:32px;flex:0 0 32px;border:1px solid var(--accent);border-radius:50%", HTML)
        self.assertIn(".mode{background:var(--panel2);border:1px solid var(--line);color:var(--muted);border-radius:999px", HTML)
        self.assertIn("composer-type-icon", HTML)
        self.assertIn("border-radius:24px", HTML)
        self.assertIn('placeholder="輸入訊息"', HTML)
        # Theme dropdown in settings plus sun/moon toggle in title bar; gear only in sidebar.
        self.assertIn('id="theme-select"', HTML)
        self.assertIn('<option value="light">淺色</option>', HTML)
        self.assertIn('<option value="dark">深色</option>', HTML)
        self.assertIn('<option value="system">系統</option>', HTML)
        self.assertNotIn("theme-switch", HTML)
        self.assertNotIn("gear-btn", HTML)
        self.assertIn('id="theme-toggle"', HTML)

    def test_responsive_breakpoints_are_preserved(self) -> None:
        self.assertIn("@media(max-width:850px)", HTML)
        self.assertIn(".app{grid-template-columns:80px 200px minmax(0,1fr)}", HTML)
        self.assertIn("@media(max-width:640px)", HTML)


if __name__ == "__main__":
    unittest.main()
