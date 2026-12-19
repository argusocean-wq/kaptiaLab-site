"""Chat quality routing/streaming and update-notice regression tests."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

from scripts.kaptia_modes import fast_prompt, tool_intent
from scripts import kaptia_update
from scripts.ollama_runtime import build_ollama_generator

ROOT = Path(__file__).resolve().parents[2]
DESKTOP = (ROOT / "app/ui/web/index.html").read_text(encoding="utf-8")
SITE = (ROOT / "index.html").read_text(encoding="utf-8")


class ToolIntentTests(unittest.TestCase):
    def test_everyday_chat_stays_direct(self):
        for text in ("你好，今天過得如何？", "幫我整理今天要完成的工作",
                     "什麼是 Blender？", "Blender 怎麼打光？",
                     "解釋一下建模是什麼", "GitHub 是什麼？",
                     "我想聊聊渲染這個話題", "son"):
            self.assertIsNone(tool_intent(text), text)

    def test_explicit_tool_requests_route(self):
        self.assertEqual(tool_intent("用 Blender 幫我渲染這個場景"), "plugin")
        self.assertEqual(tool_intent("幫我用 Forma 建模一個椅子"), "plugin")
        self.assertEqual(tool_intent("在 Roblox 建立一個遊戲"), "plugin")
        self.assertEqual(tool_intent("幫我建模一個桌子"), "plugin")
        self.assertEqual(tool_intent("查看 GitHub repo 的檔案"), "github")
        self.assertEqual(tool_intent("幫我修復 GitHub 專案的問題"), "github")

    def test_control_requires_active_session(self):
        self.assertIsNone(tool_intent("幫我點那個按鈕"))
        self.assertEqual(
            tool_intent("幫我點那個按鈕", control_active=True), "control")


class StreamingTests(unittest.TestCase):
    def test_ollama_streams_tokens_and_keeps_model_resident(self):
        payloads = []

        class Response:
            def __enter__(self):
                return iter([
                    json.dumps({"message": {"content": "你"}}).encode(),
                    json.dumps({"message": {"content": "好"}}).encode(),
                    json.dumps({"done": True}).encode(),
                ])

            def __exit__(self, *args):
                return False

        def opener(request, timeout=None):
            payloads.append(json.loads(request.data.decode("utf-8")))
            return Response()

        chunks = []
        generate = build_ollama_generator("dolphin:latest", opener=opener)
        answer = generate([{"role": "user", "content": "你好"}],
                          max_new_tokens=256, on_token=chunks.append)
        self.assertEqual(answer, "你好")
        self.assertEqual(chunks, ["你", "好"])
        self.assertEqual(payloads[0]["keep_alive"], "30m")
        self.assertTrue(payloads[0]["stream"])
        self.assertLessEqual(payloads[0]["options"]["num_predict"], 256)


class UpdateNoticeTests(unittest.TestCase):
    def manifest(self, tag="v2.26", build=226):
        return {"tag": tag, "build_number": build}

    def test_newer_version_prompts(self):
        notice, _ = kaptia_update.check_for_update(
            224, {}, now=100000, manifest_fn=lambda: self.manifest())
        self.assertTrue(notice["should_prompt"])
        self.assertEqual(notice["tag"], "v2.26")

    def test_same_or_older_does_not_prompt(self):
        for build in (226, 228, 300):
            notice = kaptia_update.evaluate_update(build, 226, "v2.26", {})
            self.assertFalse(notice["should_prompt"], build)

    def test_ignored_version_silent_until_newer(self):
        state = kaptia_update.dismiss_update("v2.26", {})
        notice = kaptia_update.evaluate_update(224, 226, "v2.26", state)
        self.assertFalse(notice["should_prompt"])
        newer = kaptia_update.evaluate_update(224, 228, "v2.28", state)
        self.assertTrue(newer["should_prompt"])

    def test_every_launch_checks_latest_without_throttle(self):
        calls = []
        state = {"last_check_at": 100000, "latest_tag": "v2.24",
                 "latest_build": 224}
        notice, _ = kaptia_update.check_for_update(
            224, state, now=100000 + 60,
            manifest_fn=lambda: calls.append(1) or self.manifest())
        self.assertEqual(calls, [1])
        self.assertTrue(notice["should_prompt"])
        self.assertTrue(notice["checked"])

    def test_latest_version_never_prompts_or_updates(self):
        notice, _ = kaptia_update.check_for_update(
            226, {}, now=100000, manifest_fn=lambda: self.manifest())
        self.assertFalse(notice["available"])
        self.assertFalse(notice["should_prompt"])
        self.assertEqual(notice["reason"], "up-to-date")

    def test_offline_is_silent(self):
        def boom():
            raise OSError("offline")
        notice, _ = kaptia_update.check_for_update(
            224, {}, now=100000, force=True, manifest_fn=boom)
        self.assertFalse(notice["should_prompt"])
        self.assertEqual(notice["reason"], "offline")


class UiTests(unittest.TestCase):
    def test_desktop_markdown_streaming_and_update_pill(self):
        for needle in ("renderMarkdown", "escapeHtml", "streamAnswer",
                       "update-pill", "get_update_notice",
                       "dismiss_update_notice", "install_update",
                       "check-updates"):
            self.assertIn(needle, DESKTOP)
        # Assistant markdown is escaped before rendering (no raw HTML).
        self.assertIn("text=escapeHtml(text)", DESKTOP)
        self.assertNotIn("正在使用插件工具處理", DESKTOP)

    def test_preview_update_pill_and_disabled_composer(self):
        self.assertIn("pvUpdatePill", SITE)
        self.assertIn("pvUpdateClose", SITE)
        self.assertIn("disabled", SITE)


if __name__ == "__main__":
    unittest.main(verbosity=2)
