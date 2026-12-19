"""Hermes-style shell, frameless window chrome, and EULA gating."""
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
DESKTOP = (ROOT / "ui" / "web" / "index.html").read_text(encoding="utf-8")
INSTALLER_UI = (ROOT / "ui" / "web" / "installer.html").read_text(encoding="utf-8")
WEBVIEW = (ROOT / "scripts" / "kaptia_webview.py").read_text(encoding="utf-8")
SITE = (REPO / "index.html").read_text(encoding="utf-8")
EULA = (REPO / "EULA.md").read_text(encoding="utf-8")
SW = (REPO / "sw.js").read_text(encoding="utf-8")


class HermesShellTests(unittest.TestCase):
    def test_desktop_hermes_shell(self):
        self.assertIn("grid-template-columns:80px 240px minmax(0,1fr)", DESKTOP)
        self.assertIn("border-radius:15px", DESKTOP)
        self.assertIn("gap:6px;padding:6px", DESKTOP)
        self.assertIn(".composer{min-height:48px}", DESKTOP)
        # Existing IDs/handlers preserved.
        for marker in ('id="chat-input"', 'id="new-conversation"',
                       'id="local-model"', 'id="update-pill"'):
            self.assertIn(marker, DESKTOP)

    def test_website_preview_sync(self):
        self.assertIn("grid-template-columns:80px 224px minmax(0,1fr)", SITE)
        self.assertIn('class="pv-rail"', SITE)
        self.assertIn("pv-window-controls", SITE)
        self.assertIn("kaptia-pages-v38", SW)


class FramelessTests(unittest.TestCase):
    def test_titlebar_drag_and_controls(self):
        self.assertIn('class="topbar pywebview-drag-region" id="titlebar"', DESKTOP)
        self.assertIn(".topbar{height:40px;flex-basis:40px", DESKTOP)
        for marker in ('id="window-minimize"', 'id="window-maximize"',
                       'id="window-close"', "window_toggle_maximize",
                       "window_set_bounds"):
            self.assertIn(marker, DESKTOP)
        for edge in ("n", "s", "w", "e", "nw", "ne", "sw", "se"):
            self.assertIn(f'data-edge="{edge}"', DESKTOP)
        self.assertIn("dblclick", DESKTOP)

    def test_create_window_frameless(self):
        self.assertIn("frameless=frameless", WEBVIEW)
        self.assertIn('"1" if os.name=="nt" else "0"', WEBVIEW)
        self.assertIn("easy_drag=False", WEBVIEW)
        self.assertIn("api._window=window", WEBVIEW)

    def test_bridge_window_methods(self):
        sys.modules.setdefault("webview", types.ModuleType("webview"))
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        if str(ROOT / "scripts") not in sys.path:
            sys.path.insert(0, str(ROOT / "scripts"))
        import kaptia_webview

        bridge = kaptia_webview.Bridge.__new__(kaptia_webview.Bridge)
        bridge._window = None
        bridge._window_maximized = False
        self.assertFalse(bridge.window_minimize()["ok"])

        window = mock.Mock()
        bridge._window = window
        self.assertTrue(bridge.window_minimize()["ok"])
        window.minimize.assert_called_once()
        self.assertTrue(bridge.window_toggle_maximize()["maximized"])
        window.maximize.assert_called_once()
        # Resize is refused while maximized.
        self.assertFalse(bridge.window_set_bounds(0, 0, 1200, 800)["ok"])
        self.assertFalse(bridge.window_toggle_maximize()["maximized"])
        window.restore.assert_called_once()
        # Bounds clamp to the window minimum size.
        result = bridge.window_set_bounds(10, 20, 100, 100)
        self.assertEqual((result["width"], result["height"]), (1050, 680))
        window.move.assert_called_with(10, 20)
        self.assertTrue(bridge.window_close()["ok"])
        window.destroy.assert_called_once()


class EulaTests(unittest.TestCase):
    def test_eula_draft_sections(self):
        for marker in ("草稿", "授權範圍", "禁止事項", "第三方模型",
                       "本地運行與隱私", "免責", "2026-12-17-draft"):
            self.assertIn(marker, EULA)

    def test_website_download_gate(self):
        self.assertIn('id="eulaAgree"', SITE)
        self.assertIn('id="eulaText"', SITE)
        self.assertIn("supportedPlatform && eulaAgree && eulaAgree.checked", SITE)
        self.assertIn("eulaAgree.checked = false", SITE)
        # Release-list link routes through the dialog, not a direct download.
        self.assertIn("kaptiaOpenSetupDialog", SITE)

    def test_installer_ui_gate(self):
        self.assertIn('id="eula-dialog"', INSTALLER_UI)
        self.assertIn('id="eula-agree"', INSTALLER_UI)
        self.assertIn('id="eula-continue" type="button" disabled', INSTALLER_UI)
        self.assertIn("start_install(createDesktopShortcut,eulaAccepted)",
                      INSTALLER_UI)

    def test_installer_backend_gate(self):
        sys.modules.setdefault("webview", types.ModuleType("webview"))
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from installer import webview_installer as installer

        api = installer.InstallerAPI()
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(installer, "ROOT", Path(tmp)):
                # No acceptance anywhere: refused before any install work.
                result = api.start_install(True, False)
                self.assertFalse(result["ok"])
                self.assertIn("EULA", result["error"])
                self.assertFalse(api.busy)
                self.assertFalse(api.eula_status()["accepted"])
                # Recorded acceptance of the same version passes the gate
                # (update path); stop before the worker thread does work.
                (Path(tmp) / "settings.json").write_text(json.dumps(
                    {"eula_accepted_version": installer.EULA_VERSION}),
                    encoding="utf-8")
                self.assertTrue(api.eula_status()["accepted"])
                with mock.patch.object(installer.threading, "Thread") as thread:
                    result = api.start_install(True, False)
                self.assertTrue(result["ok"])
                thread.assert_called_once()


if __name__ == "__main__":
    unittest.main()
