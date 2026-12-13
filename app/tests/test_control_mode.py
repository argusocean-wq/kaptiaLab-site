"""Control mode: gates, Esc stop, coordinate validation, log privacy."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

APP_DIR = Path(__file__).resolve().parents[1]
ROOT = APP_DIR.parent
sys.path.insert(0, str(APP_DIR))

from plugins import control  # noqa: E402
from plugins.registry import discover_plugins  # noqa: E402

DESKTOP_HTML = (APP_DIR / "ui" / "web" / "index.html").read_text(encoding="utf-8")
SITE_HTML = (ROOT / "index.html").read_text(encoding="utf-8")


class FakeBackend:
    def __init__(self):
        self.actions = []

    def screen_size(self):
        return 1920, 1080

    def cursor_pos(self):
        return 100, 200

    def move(self, x, y):
        self.actions.append(("move", x, y))

    def click(self, x, y, button, clicks):
        self.actions.append(("click", x, y, button, clicks))

    def scroll(self, x, y, delta):
        self.actions.append(("scroll", x, y, delta))

    def type_text(self, text, should_continue):
        typed = 0
        for _ in text:
            if not should_continue():
                break
            typed += 1
        self.actions.append(("type", typed))
        return typed

    def press_keys(self, codes):
        self.actions.append(("press", tuple(codes)))

    def screenshot(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"BM-fake")
        return 1920, 1080


class ControlModeTests(unittest.TestCase):
    def setUp(self):
        self.backend = FakeBackend()
        control._set_backend(self.backend)
        control.deactivate("test-reset")
        self.tmp = tempfile.TemporaryDirectory()
        self.log = Path(self.tmp.name) / "control-log.jsonl"
        self.env = mock.patch.dict(
            os.environ, {"KAPTIA_CONTROL_LOG": str(self.log)})
        self.env.start()
        # Foreground window is never elevated in these tests unless a
        # test says otherwise.
        self.fg = mock.patch.object(
            control, "foreground_is_elevated", return_value=False)
        self.fg.start()
        self.elevated = mock.patch.object(
            control, "process_is_elevated", return_value=False)
        self.elevated.start()

    def tearDown(self):
        control.deactivate("test-teardown")
        control._set_backend(None)
        self.fg.stop()
        self.elevated.stop()
        self.env.stop()
        self.tmp.cleanup()

    def activate(self):
        result = control.activate(user_confirmed=True)
        self.assertTrue(result["ok"], result)
        return result

    def test_plugin_ships_disabled(self):
        manifests = {m["id"]: m for m in discover_plugins()}
        self.assertIn("control", manifests)
        self.assertFalse(manifests["control"]["default_enabled"])
        self.assertEqual(set(manifests["control"]["tools"]),
                         set(control.get_tools()))

    def test_tools_refuse_while_inactive(self):
        for result in (
                control.control_screen_info(),
                control.control_screenshot(),
                control.control_mouse_move(10, 10),
                control.control_mouse_click(10, 10, "left", 1),
                control.control_mouse_scroll(10, 10, 120),
                control.control_key_type("hello"),
                control.control_key_press("enter")):
            self.assertFalse(result["ok"], result)
            self.assertIn("未啟用", result["error"])
        self.assertEqual(self.backend.actions, [])

    def test_activation_requires_confirmation(self):
        result = control.activate(user_confirmed=False)
        self.assertFalse(result["ok"])
        self.assertFalse(control.status()["active"])

    def test_activation_refused_when_elevated(self):
        with mock.patch.object(control, "process_is_elevated",
                               return_value=True):
            result = control.activate(user_confirmed=True)
        self.assertFalse(result["ok"])
        self.assertIn("管理員", result["error"])
        self.assertFalse(control.status()["active"])

    def test_actions_run_while_active(self):
        self.activate()
        self.assertTrue(control.control_mouse_move(10, 20)["ok"])
        self.assertTrue(control.control_mouse_click(30, 40, "right", 2)["ok"])
        self.assertTrue(control.control_mouse_scroll(50, 60, -120)["ok"])
        self.assertTrue(control.control_key_type("hello")["ok"])
        self.assertTrue(control.control_key_press("ctrl+c")["ok"])
        info = control.control_screen_info()
        self.assertEqual(info["screen"], {"width": 1920, "height": 1080})
        self.assertIn(("click", 30, 40, "right", 2), self.backend.actions)

    def test_esc_stop_cancels_and_refuses(self):
        self.activate()
        self.assertTrue(control.control_mouse_move(10, 10)["ok"])
        # The Esc hook calls deactivate("esc"); simulate that callback.
        stopped = control.deactivate("esc")
        self.assertTrue(stopped["was_active"])
        self.assertEqual(control.status()["stop_reason"], "esc")
        result = control.control_mouse_click(10, 10, "left", 1)
        self.assertFalse(result["ok"])
        self.assertNotIn(("click", 10, 10, "left", 1), self.backend.actions)

    def test_admin_foreground_window_stops_session(self):
        self.activate()
        with mock.patch.object(control, "foreground_is_elevated",
                               return_value=True):
            result = control.control_mouse_click(10, 10, "left", 1)
        self.assertFalse(result["ok"])
        self.assertIn("管理員", result["error"])
        self.assertFalse(control.status()["active"])
        self.assertEqual(control.status()["stop_reason"], "admin_window")

    def test_coordinate_validation(self):
        self.activate()
        for x, y in ((-1, 0), (1920, 0), (0, 1080), (0, -5), ("a", 0)):
            result = control.control_mouse_move(x, y)
            self.assertFalse(result["ok"], (x, y, result))
        self.assertEqual(control.validate_point(1919, 1079, 1920, 1080),
                         (1919, 1079))
        with self.assertRaises(ValueError):
            control.validate_point(1920, 0, 1920, 1080)

    def test_agent_cannot_send_escape(self):
        self.activate()
        self.assertFalse(control.control_key_press("esc")["ok"])
        self.assertFalse(control.control_key_press("ctrl+escape")["ok"])
        self.assertTrue(control.status()["active"])

    def test_parse_keys(self):
        self.assertEqual(control.parse_keys("ctrl+shift+s"),
                         [0x11, 0x10, ord("S")])
        with self.assertRaises(ValueError):
            control.parse_keys("ctrl+banana")
        with self.assertRaises(ValueError):
            control.parse_keys("")

    def test_log_records_length_not_content(self):
        self.activate()
        secret = "my-password-123"
        self.assertTrue(control.control_key_type(secret)["ok"])
        control.control_mouse_click(1, 2, "left", 1)
        text = self.log.read_text(encoding="utf-8")
        self.assertNotIn(secret, text)
        entries = [json.loads(line) for line in text.splitlines()]
        typed = [e for e in entries if e["action"] == "key_type"]
        self.assertEqual(typed[0]["length"], len(secret))
        self.assertNotIn("text", typed[0])

    def test_no_elevation_path_in_source(self):
        source = (APP_DIR / "plugins" / "control" / "__init__.py").read_text(
            encoding="utf-8").casefold()
        for forbidden in ("runas", "shellexecute", "requireadministrator",
                          "adjusttokenprivileges", "uac bypass"):
            self.assertNotIn(forbidden, source)


class UserBubbleTests(unittest.TestCase):
    def test_desktop_user_message_right_bubble(self):
        self.assertIn(".message.user{justify-items:end}", DESKTOP_HTML)
        self.assertIn("border-radius:18px 18px 4px 18px", DESKTOP_HTML)
        self.assertIn(".message.user .message-role{display:none}",
                      DESKTOP_HTML)
        self.assertIn("role==='user'?'user':'assistant'", DESKTOP_HTML)
        self.assertNotIn(".message:has(.avatar.user)", DESKTOP_HTML)

    def test_desktop_control_card(self):
        self.assertIn('id="control-toggle"', DESKTOP_HTML)
        self.assertIn('id="control-state"', DESKTOP_HTML)
        self.assertIn("control_mode_set", DESKTOP_HTML)
        self.assertIn("Esc", DESKTOP_HTML)

    def test_preview_user_message_right_bubble(self):
        self.assertIn(".pv-msg.user{display:flex;flex-direction:column;"
                      "align-items:flex-end}", SITE_HTML)
        self.assertIn("border-radius:18px 18px 4px 18px", SITE_HTML)
        self.assertNotIn(".pv-msg.user p{padding-left:14px", SITE_HTML)

    def test_preview_control_row_and_esc(self):
        self.assertIn('id="pvControlToggle"', SITE_HTML)
        self.assertIn('event.key === "Escape"', SITE_HTML)


if __name__ == "__main__":
    unittest.main()
