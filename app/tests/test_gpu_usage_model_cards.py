"""GPU usage setting (default 30%) + LM Studio-style model cards."""
from __future__ import annotations

import unittest
from pathlib import Path

from scripts.gpu_usage import (gpu_status, normalize_gpu_usage_percent,
                               offload_layers, parse_nvidia_smi_utilization,
                               probe_gpu_utilization)
from scripts.hf_explore import parse_model_files, parse_search_results
from scripts.hf_metadata import parse_metadata
from scripts.model_catalog import catalog_payload, format_context, model_icon
from scripts.system_monitor import monitor_snapshot

ROOT = Path(__file__).resolve().parents[2]


class GpuUsageTests(unittest.TestCase):
    def test_default_and_clamp(self):
        self.assertEqual(normalize_gpu_usage_percent(None), 30)
        self.assertEqual(normalize_gpu_usage_percent("bad"), 30)
        self.assertEqual(normalize_gpu_usage_percent(5), 10)
        self.assertEqual(normalize_gpu_usage_percent(150), 100)
        self.assertEqual(normalize_gpu_usage_percent(45), 45)

    def test_offload_layers(self):
        self.assertEqual(offload_layers(30, 32), 10)
        self.assertEqual(offload_layers(100, 32), 32)
        self.assertEqual(offload_layers(10, 4), 1)
        self.assertEqual(offload_layers(30, 0), 0)
        self.assertEqual(offload_layers(30, None), 0)

    def test_parse_nvidia_smi(self):
        parsed = parse_nvidia_smi_utilization(
            "NVIDIA GeForce RTX 4070, 42, 3210, 12282\n")
        self.assertEqual(parsed["utilization_percent"], 42.0)
        self.assertEqual(parsed["vram_total_mb"], 12282)
        self.assertIsNone(parse_nvidia_smi_utilization(""))
        self.assertIsNone(parse_nvidia_smi_utilization("garbage"))

    def test_probe_unavailable_is_none(self):
        def boom(*args, **kwargs):
            raise OSError("no nvidia-smi")
        self.assertIsNone(probe_gpu_utilization(runner=boom))

    def test_status_honest_scope(self):
        status = gpu_status(30, probe=lambda: None)
        self.assertFalse(status["inference_supported"])
        self.assertEqual(status["target_percent"], 30)
        self.assertIsNone(status["actual_percent"])
        self.assertIn("尚未實際控制 GPU", status["label"])
        snap = monitor_snapshot(gpu_usage_percent=60, gpu_probe=lambda: {
            "name": "RTX", "utilization_percent": 55.0,
            "vram_used_mb": 100, "vram_total_mb": 8000})
        self.assertEqual(snap["gpu"]["target_percent"], 60)
        self.assertEqual(snap["gpu"]["actual_percent"], 55.0)


class ModelCardTests(unittest.TestCase):
    def test_catalog_card_fields(self):
        by_id = {m["id"]: m for m in catalog_payload(16)["models"]}
        qwen = by_id["Qwen/Qwen3-8B"]
        self.assertEqual(qwen["publisher"], "Qwen")
        self.assertIn("阿里巴巴", qwen["vendor"])
        self.assertEqual(qwen["architecture"], "qwen3")
        self.assertEqual(qwen["context_label"], "32K")
        self.assertEqual(qwen["quant_labels"]["4bit"], "Q4_K_M")
        self.assertGreater(qwen["file_size_gb"]["4bit"], 0)
        self.assertTrue(qwen["icon"]["initial"])
        self.assertTrue(qwen["icon"]["color"].startswith("#"))
        dolphin = by_id["dphn/Dolphin3.0-Llama3.1-8B"]
        # Publisher and original vendor stay separate; labels stay apart.
        self.assertEqual(dolphin["publisher"], "dphn")
        self.assertEqual(dolphin["vendor"], "Meta")
        self.assertIn("非官方", dolphin["tag_labels"])
        self.assertIn("去限制／低拒絕", dolphin["tag_labels"])
        for model in by_id.values():
            self.assertTrue(model["icon"]["initial"])
            self.assertTrue(model["vendor"])
            self.assertTrue(model["publisher"])

    def test_format_context_and_icon(self):
        self.assertEqual(format_context(131072), "128K")
        self.assertEqual(format_context(None), "—")
        self.assertEqual(model_icon("Meta")["initial"], "M")

    def test_hf_metadata_parse(self):
        meta = parse_metadata({
            "author": "Qwen", "downloads": 100, "likes": 7,
            "tags": ["license:apache-2.0"],
            "config": {"architectures": ["Qwen3ForCausalLM"],
                       "max_position_embeddings": 32768},
            "safetensors": {"total": 8190000000},
            "cardData": {"base_model": "Qwen/Qwen3-8B"}})
        self.assertEqual(meta["license"], "apache-2.0")
        self.assertEqual(meta["context_length"], 32768)
        self.assertEqual(meta["params_total"], 8190000000)
        self.assertEqual(parse_metadata({})["downloads"], None)

    def test_hf_search_card_fields(self):
        results = parse_search_results([{
            "id": "bartowski/Qwen3-8B-GGUF", "author": "bartowski",
            "downloads": 1200000, "likes": 345,
            "tags": ["license:apache-2.0"],
            "cardData": {"base_model": "Qwen/Qwen3-8B"},
            "safetensors": {"total": 8190000000}}])
        item = results[0]
        self.assertEqual(item["publisher"], "bartowski")
        self.assertIn("阿里巴巴", item["vendor"])
        self.assertEqual(item["likes_label"], "345")
        self.assertEqual(item["params_label"], "8.2B")
        self.assertEqual(item["source_label"], "非官方")
        files = parse_model_files({
            "id": "Qwen/Qwen3-8B-GGUF", "author": "Qwen",
            "downloads": 10, "likes": 2, "tags": ["license:apache-2.0"],
            "siblings": [{"rfilename": "Qwen3-8B-Q4_K_M.gguf",
                          "lfs": {"size": 5000000000}}]})
        self.assertEqual(files["publisher"], "Qwen")
        self.assertEqual(files["likes_label"], "2")
        self.assertEqual(files["files"][0]["quant"], "Q4_K_M")


class UiAssertionTests(unittest.TestCase):
    def test_desktop_and_preview(self):
        desktop = (ROOT / "app" / "ui" / "web" / "index.html").read_text(
            encoding="utf-8")
        for marker in ("gpu-usage", "gpu-usage-value", "gpu-usage-scope",
                       "get_gpu_usage", "save_gpu_usage", "mc-icon",
                       "mc-stats", "mc-specs", "收藏", "原版廠商",
                       "GPU 目標佔用"):
            self.assertIn(marker, desktop)
        bridge = (ROOT / "app" / "scripts" / "kaptia_webview.py").read_text(
            encoding="utf-8")
        for marker in ("def get_gpu_usage", "def save_gpu_usage",
                       "gpu_usage_percent"):
            self.assertIn(marker, bridge)
        preview = (ROOT / "index.html").read_text(encoding="utf-8")
        for marker in ("pvGpuUsage", "pv-mc-icon", "pv-mc-stats",
                       "收藏", "原版廠商", "GPU 佔用率"):
            self.assertIn(marker, preview)
        sw = (ROOT / "sw.js").read_text(encoding="utf-8")
        self.assertIn("kaptia-pages-v38", sw)


if __name__ == "__main__":
    unittest.main()
