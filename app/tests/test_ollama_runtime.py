"""Ollama-first runtime: mapping, auto-install, pull, chat, fallback."""
from __future__ import annotations

import io
import json
import types
import unittest

from scripts import ollama_runtime as ollama
from scripts.model_catalog import (
    MODEL_CATALOG, ollama_default_name, ollama_model_name)


class MappingTests(unittest.TestCase):
    def test_every_catalog_model_has_ollama_name(self):
        for entry in MODEL_CATALOG:
            for mode in ("4bit", "8bit", "none"):
                self.assertTrue(ollama_model_name(entry["id"], mode), entry["id"])
            self.assertTrue(ollama_default_name(entry["id"]))

    def test_quantization_mapping(self):
        self.assertEqual(ollama_model_name("Qwen/Qwen3-8B", "4bit"),
                         "qwen3:8b-q4_K_M")
        self.assertEqual(ollama_model_name("Qwen/Qwen3-8B", "8bit"),
                         "qwen3:8b-q8_0")
        self.assertEqual(ollama_model_name("Qwen/Qwen3-8B", "none"),
                         "qwen3:8b-fp16")
        self.assertEqual(
            ollama_model_name("dphn/Dolphin3.0-Llama3.2-3B", "4bit"),
            "hf.co/bartowski/Dolphin3.0-Llama3.2-3B-GGUF:Q4_K_M")
        self.assertEqual(
            ollama_model_name("dphn/Dolphin3.0-Llama3.2-3B", "none"),
            "hf.co/bartowski/Dolphin3.0-Llama3.2-3B-GGUF:F16")

    def test_custom_ollama_name_passes_through_unknown_hf_unmapped(self):
        self.assertEqual(ollama_model_name("llama3.2:3b"), "llama3.2:3b")
        self.assertEqual(ollama_model_name("hf.co/user/repo-GGUF:Q4_K_M"),
                         "hf.co/user/repo-GGUF:Q4_K_M")
        self.assertIsNone(ollama_model_name("someone/unknown-model"))


class EnsureTests(unittest.TestCase):
    def test_already_running(self):
        result = ollama.ensure_ollama(probe=lambda: {"version": "0.9"})
        self.assertEqual(result["status"], "already-running")

    def test_installs_via_winget_when_missing(self):
        probes = iter([None, {"version": "0.9"}])
        commands = []

        def runner(cmd, **kwargs):
            commands.append(cmd)
            return types.SimpleNamespace(returncode=0, stdout="", stderr="")

        result = ollama.ensure_ollama(
            probe=lambda: next(probes),
            which=lambda name: "winget.exe" if name == "winget" else None,
            runner=runner, sleeper=lambda _s: None)
        self.assertTrue(result["ok"])
        self.assertEqual(commands[0][1:4], ["install", "--id", "Ollama.Ollama"])
        self.assertIn("--silent", commands[0])

    def test_no_winget_reports_honestly(self):
        result = ollama.ensure_ollama(probe=lambda: None,
                                      which=lambda _name: None)
        self.assertFalse(result["ok"])
        self.assertEqual(result["status"], "skipped")


class _FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _opener_for(lines):
    body = "\n".join(json.dumps(line) for line in lines).encode()
    return lambda request, timeout=None: _FakeResponse(body)


class PullAndChatTests(unittest.TestCase):
    def test_pull_reports_progress(self):
        seen = []
        ollama.pull_model("qwen3:8b-q4_K_M", seen.append, opener=_opener_for([
            {"status": "pulling", "total": 100, "completed": 50},
            {"status": "success"},
        ]))
        self.assertTrue(any("50%" in text for text in seen))

    def test_pull_error_raises_unavailable(self):
        with self.assertRaises(ollama.OllamaUnavailable):
            ollama.pull_model("nope", opener=_opener_for(
                [{"error": "model not found"}]))

    def test_chat_streams_content(self):
        generate = ollama.build_ollama_generator("qwen3:8b", opener=_opener_for([
            {"message": {"content": "你"}},
            {"message": {"content": "好"}, "done": True},
        ]))
        self.assertEqual(generate([{"role": "user", "content": "hi"}]), "你好")

    def test_prepare_falls_back_to_default_tag(self):
        pulled = []

        def pull(name):
            pulled.append(name)
            if name.endswith("-q8_0"):
                raise ollama.OllamaUnavailable("not found")

        result = ollama.prepare_model(
            "Qwen/Qwen3-8B", "8bit",
            ensure=lambda: {"ok": True, "status": "already-running"},
            pull=pull, installed=lambda: [])
        self.assertTrue(result["ok"])
        self.assertEqual(result["ollama_name"], "qwen3:8b")
        self.assertIn("note", result)
        self.assertEqual(pulled, ["qwen3:8b-q8_0", "qwen3:8b"])

    def test_prepare_unmapped_model(self):
        result = ollama.prepare_model("someone/unknown-model")
        self.assertFalse(result["ok"])
        self.assertEqual(result["status"], "unmapped")

    def test_friendly_status_never_leaks_runtime_error(self):
        text = ollama.friendly_status(
            RuntimeError("NVIDIA CUDA：PyTorch 無法使用 CUDA"))
        self.assertNotIn("RuntimeError", text)
        self.assertNotIn("CUDA", text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
