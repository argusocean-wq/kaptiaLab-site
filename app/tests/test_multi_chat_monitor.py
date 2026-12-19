"""LM Studio stage D: multi-conversation store + system monitor."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT / "app" / "scripts"))

from scripts import conversations  # noqa: E402
from scripts import kaptia_personal_memory as memory  # noqa: E402
from system_monitor import (  # noqa: E402
    cpu_percent, estimate_model_memory, monitor_snapshot, ram_status)


class ConversationStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.env = patch.dict(os.environ, {"KAPTIA_DATA_DIR": self.temp.name})
        self.env.start()

    def tearDown(self):
        self.env.stop()
        self.temp.cleanup()

    def test_legacy_history_migrates_without_deleting_legacy_file(self):
        memory.append_exchange("舊問題", "舊回答")
        listed = conversations.list_conversations()
        self.assertEqual(len(listed["conversations"]), 1)
        self.assertEqual(listed["conversations"][0]["title"], "舊問題")
        self.assertEqual(listed["conversations"][0]["messages"], 2)
        self.assertTrue(memory.memory_path().is_file())
        self.assertEqual(
            [m["content"] for m in conversations.active_messages()],
            ["舊問題", "舊回答"])

    def test_create_switch_append_and_title(self):
        first = conversations.list_conversations()["active_id"]
        created = conversations.create_conversation()
        second = created["conversation"]["id"]
        self.assertNotEqual(first, second)
        conversations.append_exchange_to_active("新主題問題", "回答")
        listed = conversations.list_conversations()
        active = [c for c in listed["conversations"] if c["active"]][0]
        self.assertEqual(active["id"], second)
        self.assertEqual(active["title"], "新主題問題")
        switched = conversations.switch_conversation(first)
        self.assertEqual(switched["messages"], [])
        back = conversations.switch_conversation(second)
        self.assertEqual(len(back["messages"]), 2)

    def test_search_list_and_content(self):
        conversations.append_exchange_to_active("談談量子電腦", "好的")
        conversations.create_conversation()
        conversations.append_exchange_to_active("今天天氣", "晴天")
        found = conversations.list_conversations("量子")
        self.assertEqual(len(found["conversations"]), 1)
        matches = conversations.search_conversations("量子")
        self.assertEqual(len(matches["matches"]), 1)
        self.assertEqual(matches["matches"][0]["role"], "user")

    def test_export_markdown_and_json(self):
        conversations.append_exchange_to_active("問題一", "回答一")
        active = conversations.list_conversations()["active_id"]
        md = conversations.export_conversation(active, "markdown")
        self.assertTrue(md["filename"].endswith(".md"))
        self.assertIn("## 你", md["content"])
        self.assertIn("回答一", md["content"])
        js = conversations.export_conversation(active, "json")
        payload = json.loads(js["content"])
        self.assertEqual(payload["messages"][0]["content"], "問題一")
        with self.assertRaises(ValueError):
            conversations.export_conversation(active, "pdf")

    def test_delete_requires_confirmation_and_keeps_one(self):
        active = conversations.list_conversations()["active_id"]
        with self.assertRaises(ValueError):
            conversations.delete_conversation(active)
        result = conversations.delete_conversation(active, confirmed=True)
        self.assertEqual(len(result["conversations"]), 1)
        self.assertNotEqual(result["active_id"], active)
        with self.assertRaises((ValueError, FileNotFoundError)):
            conversations.switch_conversation("0" * 32)


class MonitorTests(unittest.TestCase):
    def test_ram_status_shape_and_no_fake_numbers(self):
        ram = ram_status()
        self.assertEqual(set(ram), {"total_bytes", "available_bytes",
                                    "used_bytes", "used_percent"})
        if ram["total_bytes"] is not None:
            self.assertGreater(ram["total_bytes"], 0)
            self.assertGreaterEqual(ram["used_percent"], 0)
            self.assertLessEqual(ram["used_percent"], 100)

    def test_cpu_percent_delta_or_none(self):
        first = cpu_percent()
        second = cpu_percent()
        for value in (first, second):
            self.assertTrue(value is None or 0 <= value <= 100)

    def test_estimate_from_file_and_quantization(self):
        exact = estimate_model_memory(file_bytes=5_000_000_000,
                                      kv_bytes=500_000_000,
                                      context_length=8192)
        self.assertEqual(exact["total_bytes"], 5_500_000_000)
        self.assertFalse(exact["partial"])
        estimated = estimate_model_memory(params_billion=8,
                                          quantization="4bit")
        self.assertGreater(estimated["weights_bytes"], 3_000_000_000)
        self.assertLess(estimated["weights_bytes"], 6_000_000_000)
        self.assertTrue(estimated["partial"])
        disk = estimate_model_memory(file_bytes=20_000_000_000,
                                     weight_cache_mb=512, disk_mode="force")
        self.assertEqual(disk["resident_weights_bytes"], 512 * 1024 * 1024)
        unknown = estimate_model_memory()
        self.assertIsNone(unknown["total_bytes"])

    def test_snapshot_labels_gpu_unsupported(self):
        snap = monitor_snapshot(gpu_probe=lambda: None)
        self.assertFalse(snap["gpu"]["inference_supported"])
        self.assertEqual(snap["gpu"]["target_percent"], 30)
        self.assertIsNone(snap["gpu"]["actual_percent"])
        self.assertIn("尚未實際控制 GPU", snap["gpu"]["label"])
        self.assertIn("ttft_ms", snap["last_generation"])


class UiAssertionTests(unittest.TestCase):
    def test_desktop_and_preview_stage_d(self):
        desktop = (ROOT / "app" / "ui" / "web" / "index.html").read_text(
            encoding="utf-8")
        for marker in ("new-conversation", "conversation-search",
                       "export-md", "export-json", "delete-conversation",
                       "system-monitor-card", "conversations_list",
                       "conversation_switch", "system_monitor"):
            self.assertIn(marker, desktop)
        bridge = (ROOT / "app" / "scripts" / "kaptia_webview.py").read_text(
            encoding="utf-8")
        for marker in ("def conversations_list", "def conversation_create",
                       "def conversation_switch", "def conversation_delete",
                       "def conversation_export", "def system_monitor",
                       "ttft_ms", "append_exchange_to_active"):
            self.assertIn(marker, bridge)
        preview = (ROOT / "index.html").read_text(encoding="utf-8")
        self.assertIn("pvMultiChatMonitor", preview)
        self.assertIn("多對話與系統監控", preview)
        sw = (ROOT / "sw.js").read_text(encoding="utf-8")
        self.assertIn("kaptia-pages-v37", sw)


if __name__ == "__main__":
    unittest.main()
