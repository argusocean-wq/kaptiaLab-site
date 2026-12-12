"""Integrity tests for the curated model catalog and quantization options."""
from __future__ import annotations

import re
import unittest

from scripts.model_catalog import (
    CATEGORIES,
    MODEL_CATALOG,
    QUANTIZATION_OPTIONS,
    catalog_payload,
    estimate_vram_gb,
    find_model,
    recommended_model_ids,
)
from scripts.kaptia_runtime_config import validate_runtime_config


class ModelCatalogTests(unittest.TestCase):
    def test_catalog_entries_are_well_formed(self):
        ids = [entry["id"] for entry in MODEL_CATALOG]
        self.assertEqual(len(ids), len(set(ids)), "duplicate model ids")
        self.assertGreaterEqual(len(ids), 10)
        for entry in MODEL_CATALOG:
            self.assertRegex(entry["id"], r"^[\w.-]+/[\w.-]+$")
            self.assertIn(entry["category"], CATEGORIES)
            self.assertGreater(entry["params_b"], 0)
            self.assertTrue(entry["license"])
            self.assertTrue(entry["description"])
            self.assertIsInstance(entry["gated"], bool)

    def test_catalog_has_official_and_community_models(self):
        categories = {entry["category"] for entry in MODEL_CATALOG}
        self.assertIn("official", categories)
        self.assertIn("community", categories)
        for entry in MODEL_CATALOG:
            if entry["category"] == "community":
                self.assertIn("非官方", entry["description"])

    def test_quantization_options_are_consistent_everywhere(self):
        self.assertEqual(set(QUANTIZATION_OPTIONS), {"4bit", "8bit", "none"})
        for mode in QUANTIZATION_OPTIONS:
            self.assertEqual(validate_runtime_config(True, mode, False), "cuda")
        with self.assertRaises(ValueError):
            validate_runtime_config(True, "2bit", False)
        for mode in ("4bit", "8bit"):
            with self.assertRaises(RuntimeError):
                validate_runtime_config(False, mode, True)

    def test_vram_estimate_is_monotonic(self):
        for entry in MODEL_CATALOG:
            estimates = [estimate_vram_gb(entry["params_b"], mode)
                         for mode in ("4bit", "8bit", "none")]
            self.assertEqual(estimates, sorted(estimates))
            self.assertLess(estimates[0], estimates[-1])
        self.assertLess(estimate_vram_gb(4, "4bit"), estimate_vram_gb(32, "4bit"))
        with self.assertRaises(ValueError):
            estimate_vram_gb(8, "2bit")

    def test_recommendation_fits_detected_vram(self):
        self.assertIn("Qwen/Qwen3-32B", recommended_model_ids(24))
        small = recommended_model_ids(8)
        for model_id in small:
            entry = find_model(model_id)
            self.assertLessEqual(estimate_vram_gb(entry["params_b"], "4bit"), 8 - 1.5)
        self.assertEqual(recommended_model_ids(None),
                         {"Qwen/Qwen3-14B", "Qwen/Qwen3-32B"})

    def test_payload_is_ui_ready(self):
        payload = catalog_payload(16)
        self.assertEqual(payload["gpu_vram_gb"], 16)
        self.assertEqual(len(payload["models"]), len(MODEL_CATALOG))
        self.assertEqual({o["value"] for o in payload["quantization_options"]},
                         set(QUANTIZATION_OPTIONS))
        for model in payload["models"]:
            self.assertEqual(set(model["vram_gb"]), set(QUANTIZATION_OPTIONS))
            self.assertIn(model["category_label"], CATEGORIES.values())


if __name__ == "__main__":
    unittest.main(verbosity=2)
