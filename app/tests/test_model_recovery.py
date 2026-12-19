"""Automatic model recovery: plain causes, corrupt re-download, UI repair."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from scripts import gguf_models
from scripts.model_recovery import (
    DEFAULT_MODEL_ID, classify_model_error, friendly_model_status)

ROOT = Path(__file__).resolve().parents[1]
DESKTOP = (ROOT / "scripts" / "kaptia_webview.py").read_text(encoding="utf-8")
UI = (ROOT / "ui" / "web" / "index.html").read_text(encoding="utf-8")
SW = (ROOT.parent / "sw.js").read_text(encoding="utf-8")


class ClassifyTests(unittest.TestCase):
    def test_each_cause_is_plain_and_offers_repair(self):
        cases = {
            "尚未選擇本機模型": "no-model",
            "模型檔案損壞": "corrupt",
            "LAA 引擎不支援此架構": "unsupported",
            "HTTP Error 403: gated": "gated",
            "URLError: timed out": "network",
            "OSError: [Errno 28] No space left": "disk",
            "Ollama 服務啟動後仍無法連線": "ollama",
            "MemoryError: out of memory": "memory",
            "something odd": "unknown",
        }
        for text, code in cases.items():
            info = classify_model_error(RuntimeError(text))
            self.assertEqual(info["code"], code, text)
            self.assertTrue(info["repair"])
            self.assertNotIn("稍後再試一次", info["message"])
            self.assertIn("一鍵修復", info["message"])

    def test_default_model_is_small_official(self):
        self.assertEqual(DEFAULT_MODEL_ID, "Qwen/Qwen3-4B-Instruct-2507")
        self.assertIn("Qwen3 4B", friendly_model_status("尚未選擇模型"))


class CorruptModelTests(unittest.TestCase):
    def test_corrupt_existing_file_is_quarantined_and_redownloaded(self):
        with tempfile.TemporaryDirectory() as tmp:
            models = Path(tmp)
            spec_name = "Qwen3-8B-Q4_K_M.gguf"
            (models / spec_name).write_bytes(b"BAD!" + b"x" * (11 * 1024 * 1024))
            calls = []

            def fake_download(url, target):
                calls.append(url)
                Path(target).write_bytes(b"GGUF" + b"x" * (11 * 1024 * 1024))

            path = gguf_models.ensure_model_file(
                "Qwen/Qwen3-8B", "4bit", models_dir=models,
                downloader=fake_download)
            self.assertEqual(len(calls), 1)
            self.assertTrue(gguf_models.is_valid_gguf(path))
            self.assertTrue(list(models.glob("*.corrupt-*")))

    def test_corrupt_download_is_rejected_not_kept(self):
        with tempfile.TemporaryDirectory() as tmp:
            models = Path(tmp)

            def bad_download(url, target):
                Path(target).write_bytes(b"NOPE" + b"x" * (11 * 1024 * 1024))

            with self.assertRaises(gguf_models.ModelUnavailable):
                gguf_models.ensure_model_file(
                    "Qwen/Qwen3-8B", "4bit", models_dir=models,
                    downloader=bad_download)
            self.assertFalse(gguf_models.is_valid_gguf(
                models / "Qwen3-8B-Q4_K_M.gguf"))

    def test_missing_builtin_reports_plainly(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(gguf_models.ModelUnavailable):
                gguf_models.ensure_model_file(
                    "builtin:nope.gguf", models_dir=Path(tmp))


class AutoRecoveryWiringTests(unittest.TestCase):
    def test_desktop_auto_default_switch_and_repair(self):
        self.assertIn("DEFAULT_MODEL_ID", DESKTOP)
        self.assertIn("_local_supported_builtins", DESKTOP)
        self.assertIn("def repair_model", DESKTOP)
        self.assertIn('"repair":True', DESKTOP)
        self.assertIn("probe-recovery", DESKTOP)
        self.assertNotIn("模型暫時無法回應，已自動嘗試備援方式；請稍後再試一次",
                         DESKTOP)

    def test_ui_one_click_repair_resends(self):
        self.assertIn("一鍵修復", UI)
        self.assertIn("repair_model", UI)
        self.assertIn("repair_done", UI)
        self.assertIn("kaptia-pages-v44", SW)


if __name__ == "__main__":
    unittest.main()
