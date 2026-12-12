"""Integrity tests for the curated model catalog and quantization options."""
from __future__ import annotations

import re
import unittest

from scripts.model_catalog import (
    CATEGORIES,
    MODEL_CATALOG,
    QUANTIZATION_OPTIONS,
    TAG_LABELS,
    catalog_payload,
    estimate_vram_gb,
    find_model,
    recommendations,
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
            self.assertTrue(entry["tags"])
            self.assertLessEqual(set(entry["tags"]), set(TAG_LABELS))
            self.assertEqual(len(entry["tags"]), len(set(entry["tags"])))

    def test_catalog_has_official_and_community_models(self):
        categories = {entry["category"] for entry in MODEL_CATALOG}
        self.assertIn("official", categories)
        self.assertIn("community", categories)
        for entry in MODEL_CATALOG:
            if entry["category"] == "community":
                self.assertIn("非官方", entry["description"])
                self.assertIn("unofficial", entry["tags"])
                self.assertNotIn("official", entry["tags"])
            else:
                self.assertIn("official", entry["tags"])
                self.assertNotIn("unofficial", entry["tags"])
                self.assertNotIn("uncensored", entry["tags"])
            if entry["gated"]:
                self.assertIn("gated", entry["tags"])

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

    def test_uncensored_models_are_always_labeled_unofficial(self):
        uncensored = [e for e in MODEL_CATALOG if "uncensored" in e["tags"]]
        self.assertGreaterEqual(len(uncensored), 4)
        for entry in uncensored:
            self.assertEqual(entry["category"], "community")
            self.assertIn("unofficial", entry["tags"])

    def test_recommendation_can_include_unofficial_but_keeps_official(self):
        # 16GB fits the 24B unofficial Dolphin at 4-bit, while the largest
        # fitting official model is 14B; both picks must be present and the
        # unofficial one must be labeled as such.
        picks = recommendations(16)
        self.assertEqual(picks["official"], "Qwen/Qwen3-14B")
        overall = find_model(picks["overall"])
        self.assertIn("unofficial", overall["tags"])
        payload = catalog_payload(16)
        by_id = {m["id"]: m for m in payload["models"]}
        self.assertEqual(by_id[picks["official"]]["recommendation_labels"],
                         ["★ 官方推薦"])
        self.assertEqual(by_id[picks["overall"]]["recommendation_labels"],
                         ["★ 整體推薦（非官方·去限制）"])
        self.assertIn("非官方", by_id[picks["overall"]]["tag_labels"])
        # Gated models are never recommended.
        for vram in (8, 12, 16, 24, 48):
            for model_id in recommended_model_ids(vram):
                self.assertFalse(find_model(model_id)["gated"])

    def test_payload_is_ui_ready(self):
        payload = catalog_payload(16)
        self.assertEqual(payload["gpu_vram_gb"], 16)
        self.assertEqual(len(payload["models"]), len(MODEL_CATALOG))
        self.assertEqual({o["value"] for o in payload["quantization_options"]},
                         set(QUANTIZATION_OPTIONS))
        for model in payload["models"]:
            self.assertEqual(set(model["vram_gb"]), set(QUANTIZATION_OPTIONS))
            self.assertIn(model["category_label"], CATEGORIES.values())
            self.assertEqual(model["tag_labels"],
                             [TAG_LABELS[tag] for tag in model["tags"]])
            self.assertEqual(model["recommended"],
                             bool(model["recommendation_labels"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
