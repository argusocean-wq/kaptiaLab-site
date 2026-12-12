"""Model-card picker: catalog fields, HF metadata, filters, Node.js ensure."""
from __future__ import annotations

import io
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from scripts.environment_preflight import (
    NODEJS_PACKAGE_ID, ensure_nodejs, nodejs_install_command, probe_nodejs)
from scripts.hf_metadata import catalog_with_metadata, fetch_metadata, parse_metadata
from scripts.model_catalog import (
    catalog_payload, developer_of, format_downloads, model_matches_filter)

ROOT = Path(__file__).resolve().parents[2]


class CatalogCardTests(unittest.TestCase):
    def test_cards_have_developer_author_and_abilities(self):
        payload = catalog_payload(16)
        self.assertEqual(payload["metadata_source"], "builtin")
        by_id = {m["id"]: m for m in payload["models"]}
        qwen = by_id["Qwen/Qwen3-14B"]
        self.assertIn("阿里巴巴", qwen["developer"])
        self.assertEqual(qwen["author"], "Qwen")
        self.assertTrue(qwen["chinese"])
        self.assertTrue(qwen["reasoning"])
        self.assertIn("會中文", qwen["tag_labels"])
        self.assertEqual(by_id["meta-llama/Llama-3.1-8B-Instruct"]["developer"], "Meta")
        self.assertEqual(developer_of("NousResearch/Hermes-4-14B"),
                         "Nous Research（社群）")
        for model in payload["models"]:
            self.assertTrue(model["developer"])
            self.assertTrue(model["author"])
            self.assertEqual(model["downloads_label"], "—")

    def test_filters(self):
        models = catalog_payload(16)["models"]
        chinese = [m for m in models if model_matches_filter(m, "chinese")]
        self.assertTrue(chinese)
        self.assertTrue(all(m["chinese"] for m in chinese))
        reasoning = [m for m in models if model_matches_filter(m, "reasoning")]
        self.assertTrue(all("reasoning" in m["tags"] for m in reasoning))
        recommended = [m for m in models if model_matches_filter(m, "recommended")]
        self.assertTrue(recommended)
        self.assertTrue(all(m["recommended"] for m in recommended))
        official = [m for m in models if model_matches_filter(m, "official")]
        unofficial = [m for m in models if model_matches_filter(m, "unofficial")]
        self.assertEqual(len(official) + len(unofficial), len(models))
        labels = [f["label"] for f in catalog_payload()["filters"]]
        self.assertEqual(labels, ["全部", "會中文", "思考能力強", "推薦", "官方", "非官方"])

    def test_format_downloads(self):
        self.assertEqual(format_downloads(None), "—")
        self.assertEqual(format_downloads(999), "999")
        self.assertEqual(format_downloads(34_000), "34K")
        self.assertEqual(format_downloads(1_234_567), "1.2M")
        self.assertEqual(format_downloads(2_000_000_000), "2B")
        self.assertEqual(format_downloads("x"), "—")


class _Response(io.BytesIO):
    def __init__(self, payload, url):
        super().__init__(json.dumps(payload).encode())
        self.url = url

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class HfMetadataTests(unittest.TestCase):
    def test_parse_and_fetch_https_only(self):
        meta = parse_metadata({"author": "Qwen", "downloads": 123,
                               "likes": 4, "lastModified": "2026-01-01"})
        self.assertEqual(meta["downloads"], 123)

        def opener(request, timeout=None):
            self.assertTrue(request.full_url.startswith(
                "https://huggingface.co/api/models/"))
            return _Response({"author": "Qwen", "downloads": 5, "likes": 1,
                              "lastModified": "2026-01-02"}, request.full_url)
        self.assertEqual(fetch_metadata("Qwen/Qwen3-8B", opener=opener)["author"],
                         "Qwen")

        def evil_opener(request, timeout=None):
            return _Response({}, "https://example.com/steal")
        with self.assertRaises(ValueError):
            fetch_metadata("Qwen/Qwen3-8B", opener=evil_opener)

    def test_live_then_cache_then_offline_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "cache.json"

            def opener(request, timeout=None):
                return _Response({"author": "someone", "downloads": 1_500_000,
                                  "likes": 9, "lastModified": "2026-01-03"},
                                 request.full_url)
            live = catalog_with_metadata(16, cache_path=cache, opener=opener,
                                         now=1_000_000)
            self.assertEqual(live["metadata_source"], "live")
            self.assertEqual(live["models"][0]["downloads_label"], "1.5M")
            self.assertTrue(cache.exists())

            def boom(request, timeout=None):
                raise OSError("offline")
            cached = catalog_with_metadata(16, cache_path=cache, opener=boom,
                                           now=1_000_100)
            self.assertEqual(cached["metadata_source"], "cache")
            self.assertEqual(cached["models"][0]["downloads"], 1_500_000)
            stale = catalog_with_metadata(16, cache_path=cache, opener=boom,
                                          now=1_000_000 + 10 * 3600)
            self.assertEqual(stale["metadata_source"], "cache")  # labelled stale
            self.assertTrue(stale["metadata_fetched_at"])

            builtin = catalog_with_metadata(
                16, cache_path=Path(tmp) / "none.json", opener=boom, now=5)
            self.assertEqual(builtin["metadata_source"], "builtin")
            self.assertIsNone(builtin["models"][0]["downloads"])


class NodeEnsureTests(unittest.TestCase):
    def test_install_command(self):
        command = nodejs_install_command("winget")
        self.assertIn(NODEJS_PACKAGE_ID, command)
        self.assertIn("--silent", command)

    def test_already_installed_and_missing_winget(self):
        ok = ensure_nodejs(probe=lambda: {"path": "node", "version": "v22.0.0"})
        self.assertTrue(ok["ok"])
        skipped = ensure_nodejs(probe=lambda: None, which=lambda _: None)
        self.assertFalse(skipped["ok"])
        self.assertEqual(skipped["status"], "skipped")

    def test_winget_install_then_reverify(self):
        calls = []
        state = {"installed": False}

        def runner(command, **kwargs):
            calls.append(command)
            state["installed"] = True
            return subprocess.CompletedProcess(command, 0, stdout="ok", stderr="")

        def probe():
            return {"path": "node", "version": "v22.0.0"} if state["installed"] else None

        result = ensure_nodejs("winget", runner=runner, probe=probe)
        self.assertTrue(result["ok"])
        self.assertEqual(result["status"], "installed")
        self.assertIn(NODEJS_PACKAGE_ID, calls[0])

    def test_install_failure_reported_not_raised(self):
        def runner(command, **kwargs):
            return subprocess.CompletedProcess(command, 1, stdout="", stderr="no")
        result = ensure_nodejs("winget", runner=runner, probe=lambda: None)
        self.assertFalse(result["ok"])
        self.assertEqual(result["status"], "failed")

    def test_probe_nodejs(self):
        def runner(command, **kwargs):
            self.assertIn("--version", command)
            return subprocess.CompletedProcess(command, 0, stdout="v22.1.0\n",
                                               stderr="")
        found = probe_nodejs(which=lambda _: "/usr/bin/node", runner=runner)
        self.assertEqual(found["version"], "v22.1.0")
        self.assertIsNone(probe_nodejs(which=lambda _: None, runner=runner))


class UiTests(unittest.TestCase):
    def test_card_grid_ui_elements(self):
        html = (ROOT / "app/ui/web/index.html").read_text(encoding="utf-8")
        for marker in ('id="model-grid"', 'id="model-filters"',
                       'id="model-meta-source"', 'id="node-status"',
                       "model-card", "filter-chip", "get_model_catalog",
                       "downloads_label", "developer", "上傳："):
            self.assertIn(marker, html)
        self.assertNotIn('<select id="model-catalog">', html)


if __name__ == "__main__":
    unittest.main()
