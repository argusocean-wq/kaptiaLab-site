"""GGUF model download/list for the LAA engine (no external engine)."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from scripts import gguf_models
from scripts.model_catalog import MODEL_CATALOG, gguf_download_spec


class CatalogGgufTests(unittest.TestCase):
    def test_every_catalog_model_has_gguf_spec(self):
        for entry in MODEL_CATALOG:
            spec = gguf_download_spec(entry["id"], "4bit")
            self.assertIsNotNone(spec, entry["id"])
            self.assertTrue(spec["filename"].endswith("Q4_K_M.gguf"))
            self.assertTrue(spec["url"].startswith("https://huggingface.co/"))

    def test_quant_mapping(self):
        self.assertIn("Q8_0", gguf_download_spec("Qwen/Qwen3-8B", "8bit")["filename"])
        self.assertIn("F16", gguf_download_spec("Qwen/Qwen3-8B", "none")["filename"])
        self.assertIsNone(gguf_download_spec("unknown/model"))


class ModelDownloadTests(unittest.TestCase):
    def test_download_progress_and_existing_skip(self):
        with tempfile.TemporaryDirectory() as tmp:
            models = Path(tmp)
            calls = []

            def fake_download(url, target):
                calls.append(url)
                Path(target).write_bytes(b"GGUF" + b"x" * (11 * 1024 * 1024))

            path = gguf_models.ensure_model_file(
                "Qwen/Qwen3-8B", "4bit", models_dir=models,
                downloader=fake_download)
            self.assertTrue(path.is_file())
            again = gguf_models.ensure_model_file(
                "Qwen/Qwen3-8B", "4bit", models_dir=models,
                downloader=fake_download)
            self.assertEqual(path, again)
            self.assertEqual(len(calls), 1)
            self.assertEqual(gguf_models.list_builtin_models(models), [path.name])

    def test_prepare_never_raises(self):
        result = gguf_models.prepare_builtin_model(
            "unknown/model",
            ensure_model_fn=lambda: (_ for _ in ()).throw(
                gguf_models.ModelUnavailable("no gguf")))
        self.assertFalse(result["ok"])

    def test_no_external_engine_surface(self):
        for name in ("ensure_engine", "LlamaServer", "build_llama_generator"):
            self.assertFalse(hasattr(gguf_models, name), name)


if __name__ == "__main__":
    unittest.main()
