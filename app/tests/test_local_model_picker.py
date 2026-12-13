"""Local model picker beside the fast-mode pill (chat composer)."""
import io
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "app" / "scripts"))

from model_catalog import catalog_entry_for_ollama_name, local_model_options
from ollama_runtime import list_local_models


def fake_opener(payload):
    def opener(request, timeout=None):
        return io.BytesIO(json.dumps(payload).encode())
    return opener


class LocalModelOptionsTest(unittest.TestCase):
    def test_catalog_tag_maps_to_friendly_name_and_current(self):
        options = local_model_options(
            ["qwen3:8b-q4_K_M", "llama3.2:3b"], "Qwen/Qwen3-8B", "4bit")
        self.assertEqual(options[0]["value"], "Qwen/Qwen3-8B")
        self.assertEqual(options[0]["label"], "Qwen3 8B")
        self.assertTrue(options[0]["current"])
        self.assertTrue(options[0]["downloaded"])

    def test_non_catalog_local_model_listed_raw(self):
        options = local_model_options(["llama3.2:3b"], "Qwen/Qwen3-8B")
        raw = [o for o in options if o["value"] == "llama3.2:3b"]
        self.assertEqual(len(raw), 1)
        self.assertEqual(raw[0]["label"], "llama3.2:3b")

    def test_current_not_downloaded_prepended_with_label(self):
        options = local_model_options([], "Qwen/Qwen3-8B", "4bit")
        self.assertEqual(len(options), 1)
        self.assertTrue(options[0]["current"])
        self.assertFalse(options[0]["downloaded"])
        self.assertIn("尚未下載", options[0]["label"])

    def test_empty_and_no_current(self):
        self.assertEqual(local_model_options([], ""), [])

    def test_default_and_latest_tags_map(self):
        self.assertEqual(
            catalog_entry_for_ollama_name("qwen3:8b")["id"], "Qwen/Qwen3-8B")
        self.assertEqual(
            catalog_entry_for_ollama_name("qwen3:8b:latest")["id"],
            "Qwen/Qwen3-8B")
        self.assertIsNone(catalog_entry_for_ollama_name("unknown:1b"))


class ListLocalModelsTest(unittest.TestCase):
    def test_online_parses_tags(self):
        result = list_local_models(fake_opener(
            {"models": [{"name": "qwen3:8b"}, {"name": ""}]}))
        self.assertTrue(result["online"])
        self.assertEqual(result["models"], ["qwen3:8b"])

    def test_offline_distinguished_from_empty(self):
        def boom(request, timeout=None):
            raise OSError("connection refused")
        result = list_local_models(boom)
        self.assertFalse(result["online"])
        self.assertEqual(result["models"], [])


class PickerUiTest(unittest.TestCase):
    def test_desktop_picker_beside_fast_mode(self):
        html = (ROOT / "app" / "ui" / "web" / "index.html").read_text(
            encoding="utf-8")
        self.assertIn('id="local-model"', html)
        self.assertLess(html.index('id="local-model"'),
                        html.index('id="chat-mode"'))
        self.assertIn("get_local_models", html)
        self.assertIn("select_local_model", html)

    def test_website_preview_picker_and_disabled_composer(self):
        html = (ROOT / "index.html").read_text(encoding="utf-8")
        self.assertIn('id="pvLocalModel"', html)
        self.assertLess(html.index('id="pvLocalModel"'),
                        html.index('id="pvMode"'))
        self.assertIn('id="pvComposer" rows="2" placeholder="輸入訊息" disabled',
                      html)

    def test_bridge_methods_exist(self):
        source = (ROOT / "app" / "scripts" / "kaptia_webview.py").read_text(
            encoding="utf-8")
        self.assertIn("def get_local_models(self):", source)
        self.assertIn("def select_local_model(self,value):", source)
        # Switching persists through the existing save/download flow.
        self.assertIn("return self.save_model_settings", source)


if __name__ == "__main__":
    unittest.main()
