import json
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SITE = (ROOT / "index.html").read_text(encoding="utf-8")
APP = (ROOT / "app/ui/web/index.html").read_text(encoding="utf-8")
SUN = 'r="3.2"/><path d="M12 2.8v3'  # 舊太陽造型，兩邊都不該再出現


def titlebar(html, start, end):
    return html[html.index(start):html.index(end)]


class GearIconsUiTests(unittest.TestCase):
    def test_settings_is_standard_gear_1_5px(self):
        for html in (SITE, APP):
            self.assertNotIn(SUN, html)
            # 標準齒輪外框路徑特徵
            self.assertIn("M19.4 15a1.65", html)
            self.assertIn('stroke-width="1.5"', html)

    def test_sidebar_icons_all_1_5px_with_tooltip(self):
        rail = titlebar(APP, '<aside class="rail">', '<aside class="sidebar">')
        side = titlebar(APP, '<aside class="sidebar">', '<main class="main">')
        for block in (rail, side):
            self.assertNotIn('stroke-width="1.8"', block)
            for btn in re.findall(r"<button[^>]*>", block):
                self.assertIn("title=", btn, btn)
        pv = titlebar(SITE, '<aside class="pv-rail"', '<div class="pv-side-label"')
        self.assertNotIn('stroke-width="1.8"', pv)
        for btn in re.findall(r"<button[^>]*>", pv):
            self.assertIn("title=", btn, btn)

    def test_titlebar_only_title_and_theme_toggle(self):
        bar = titlebar(APP, '<header class="topbar', "</header>")
        self.assertIn('<div class="crumb"><strong id="top-title">新對話</strong></div>', bar)
        self.assertNotIn("gear-btn", bar)
        self.assertNotIn("state-dot", APP)
        self.assertNotIn("model-label", APP)
        self.assertIn('id="theme-toggle"', bar)
        self.assertIn("icon-sun", bar)
        self.assertIn("icon-moon", bar)

        bar = titlebar(SITE, '<div class="pv-topbar">', '<div class="pv-view active"')
        self.assertIn('<div class="pv-crumb"><strong id="pvViewTitle">新對話</strong></div>', bar)
        self.assertNotIn("pv-gear-btn", SITE)
        self.assertNotIn("pv-dot", SITE)
        self.assertNotIn("pvModelLabel", SITE)
        self.assertIn('id="pvThemeToggle"', bar)

    def test_window_controls_svg_with_hover(self):
        for glyph in ("─", "▢", "✕", "⚙", "⌄", "＋", "▦", "◇"):
            self.assertNotIn(glyph, APP)
            self.assertNotIn(glyph, SITE)
        bar = titlebar(APP, '<span class="window-controls">', "</header>")
        self.assertEqual(bar.count("<svg"), 3)
        self.assertEqual(bar.count('stroke-width="1.5"'), 3)
        self.assertIn(".window-btn svg{width:14px;height:14px}", APP)
        self.assertIn(".window-btn:hover{", APP)
        self.assertIn(".window-btn.window-close:hover{background:#c42b1c", APP)
        self.assertIn(".pv-window-controls span svg{width:14px;height:14px}", SITE)
        self.assertIn(".pv-window-controls span:hover{", SITE)
        self.assertIn(".pv-window-controls .pv-window-close:hover{background:#c42b1c", SITE)

    def test_active_highlight_and_theme_sync(self):
        self.assertIn(".rail-btn.active{background:var(--accent)", APP)
        self.assertIn(".side-action.active{background:var(--accent)", APP)
        self.assertIn(".pv-rail button.active{background:var(--pv-accent)", SITE)
        self.assertIn(".pv-nav button.active{background:var(--pv-accent)", SITE)
        # 主題切換與設定下拉同步，不另存一份狀態
        self.assertIn("t.value=dark()?'light':'dark';t.onchange()", APP)
        self.assertIn('applyPvTheme(shell.classList.contains("pv-dark") ? "light" : "dark")', SITE)

    def test_release_notes_and_sw(self):
        self.assertIn("kaptia-pages-v46", (ROOT / "sw.js").read_text(encoding="utf-8"))
        notes = (ROOT / "app/RELEASE_NOTES.md").read_text(encoding="utf-8")
        self.assertLess(notes.index("## v2.67"), notes.index("## v2.65"))
        self.assertIn("v2.67", (ROOT / "docs/release-notes/v2.67.md").read_text(encoding="utf-8"))
        data = json.loads((ROOT / "release-notes.json").read_text(encoding="utf-8"))
        self.assertEqual(next(iter(data)), "v2.67")


if __name__ == "__main__":
    unittest.main()
