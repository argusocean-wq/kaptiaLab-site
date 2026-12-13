"""Unit tests for fail-fast local model runtime configuration."""
from __future__ import annotations

import unittest

from scripts.kaptia_runtime_config import clear_legacy_model_default, resolve_model_id, validate_runtime_config


class RuntimeConfigTests(unittest.TestCase):
    def test_legacy_implicit_qwen8b_default_is_cleared(self):
        settings = {"model_id": "Qwen/Qwen3-8B", "quantization": "4bit"}
        self.assertTrue(clear_legacy_model_default(settings))
        self.assertEqual(settings["model_id"], "")
        self.assertEqual(settings["quantization"], "4bit")

    def test_explicit_nonlegacy_model_is_preserved(self):
        settings = {"model_id": "owner/model"}
        self.assertFalse(clear_legacy_model_default(settings))
        self.assertEqual(settings["model_id"], "owner/model")

    def test_model_id_must_be_explicitly_selected(self):
        with self.assertRaisesRegex(RuntimeError, "尚未選擇本機模型"):
            resolve_model_id("", "")

    def test_configured_model_id_takes_precedence(self):
        self.assertEqual(resolve_model_id("org/model", "env/model"), "org/model")

    def test_environment_model_id_is_an_explicit_fallback(self):
        self.assertEqual(resolve_model_id("", "org/model"), "org/model")

    def test_model_id_rejects_whitespace_and_oversized_values(self):
        for value in ("org/model with spaces", "x" * 201):
            with self.assertRaises(ValueError):
                resolve_model_id(value)

    def test_cuda_accepts_four_bit_quantization(self):
        self.assertEqual(validate_runtime_config(True, "4bit", False), "cuda")

    def test_cuda_accepts_unquantized_configuration(self):
        self.assertEqual(validate_runtime_config(True, "none", False), "cuda")

    def test_cpu_fallback_is_automatic_without_cuda(self):
        # CUDA unavailable must never block the user; degrade to CPU.
        self.assertEqual(validate_runtime_config(False, "none", False), "cpu")
        self.assertEqual(validate_runtime_config(False, "4bit", False), "cpu")
        self.assertEqual(validate_runtime_config(False, "8bit", True), "cpu")

    def test_cpu_fp32_requires_explicit_opt_in(self):
        self.assertEqual(validate_runtime_config(False, "none", True), "cpu")

    def test_cuda_accepts_eight_bit_quantization(self):
        self.assertEqual(validate_runtime_config(True, "8bit", False), "cuda")

    def test_unknown_quantization_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "僅支援 4bit、8bit 或 none"):
            validate_runtime_config(True, "2bit", False)


if __name__ == "__main__":
    unittest.main(verbosity=2)
