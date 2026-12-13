"""Built-in llama.cpp runtime: standalone, no Ollama required."""
import hashlib
import io
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from scripts import llama_runtime as llama
from scripts.model_catalog import MODEL_CATALOG, gguf_download_spec

ROOT = Path(__file__).resolve().parents[2]
DESKTOP = (ROOT / "app/ui/web/index.html").read_text(encoding="utf-8")
PREVIEW = (ROOT / "index.html").read_text(encoding="utf-8")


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


class EngineTests(unittest.TestCase):
    def test_pinned_asset_and_sha(self):
        self.assertIn(llama.LLAMA_CPP_VERSION, llama.LLAMA_CPP_URL)
        self.assertEqual(len(llama.LLAMA_CPP_SHA256), 64)

    def test_ensure_engine_downloads_verifies_extracts(self):
        with tempfile.TemporaryDirectory() as tmp:
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w") as zf:
                zf.writestr("llama-server.exe", b"MZ")
                zf.writestr("ggml.dll", b"dll")
            payload = buf.getvalue()
            digest = hashlib.sha256(payload).hexdigest()
            original = llama.LLAMA_CPP_SHA256
            llama.LLAMA_CPP_SHA256 = digest
            try:
                def fake_download(url, target):
                    Path(target).write_bytes(payload)
                exe = llama.ensure_engine(engine_dir=Path(tmp) / "engine",
                                          downloader=fake_download)
            finally:
                llama.LLAMA_CPP_SHA256 = original
            self.assertEqual(exe.name, "llama-server.exe")
            self.assertTrue(exe.is_file())

    def test_ensure_engine_rejects_bad_sha(self):
        with tempfile.TemporaryDirectory() as tmp:
            def fake_download(url, target):
                Path(target).write_bytes(b"not the engine")
            with self.assertRaises(llama.LlamaUnavailable):
                llama.ensure_engine(engine_dir=Path(tmp) / "engine",
                                    downloader=fake_download)

    def test_safe_extract_blocks_zip_slip(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "evil.zip"
            with zipfile.ZipFile(archive, "w") as zf:
                zf.writestr("../evil.txt", "x")
            with self.assertRaises(llama.LlamaUnavailable):
                llama._safe_extract(archive, Path(tmp) / "out")


class ModelDownloadTests(unittest.TestCase):
    def test_download_progress_and_existing_skip(self):
        with tempfile.TemporaryDirectory() as tmp:
            models = Path(tmp)
            calls = []
            def fake_download(url, target):
                calls.append(url)
                Path(target).write_bytes(b"x" * (11 * 1024 * 1024))
            path = llama.ensure_model_file("Qwen/Qwen3-8B", "4bit",
                                           models_dir=models,
                                           downloader=fake_download)
            self.assertTrue(path.is_file())
            again = llama.ensure_model_file("Qwen/Qwen3-8B", "4bit",
                                            models_dir=models,
                                            downloader=fake_download)
            self.assertEqual(path, again)
            self.assertEqual(len(calls), 1)
            self.assertEqual(llama.list_builtin_models(models), [path.name])

    def test_prepare_never_raises(self):
        result = llama.prepare_builtin_model(
            "unknown/model",
            ensure_engine_fn=lambda: Path("llama-server.exe"),
            ensure_model_fn=lambda: (_ for _ in ()).throw(
                llama.LlamaUnavailable("no gguf")))
        self.assertFalse(result["ok"])


class _FakeResponse:
    status = 200
    headers = {}

    def __init__(self, lines):
        self._lines = lines

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self, _n=-1):
        return b"{}"

    def __iter__(self):
        return iter(self._lines)


class _FakeProcess:
    def poll(self):
        return None

    def terminate(self):
        pass


def _sse(*chunks):
    lines = []
    for chunk in chunks:
        lines.append(("data: " + json.dumps(
            {"choices": [{"delta": chunk}]}) + "\n").encode())
    lines.append(b"data: [DONE]\n")
    return lines


class GeneratorTests(unittest.TestCase):
    def _generator(self, lines):
        server = llama.LlamaServer(
            "model.gguf", popen=lambda *a, **k: _FakeProcess(),
            opener=lambda *a, **k: _FakeResponse([]),
            executable=Path("llama-server.exe"))
        return llama.build_llama_generator(
            "model.gguf", server=server,
            opener=lambda *a, **k: _FakeResponse(lines))

    def test_streaming_and_think_stripped(self):
        gen = self._generator(_sse(
            {"reasoning_content": "thinking hard"},
            {"content": "<think>secret</think>你好"},
            {"content": "，世界"}))
        seen = []
        answer = gen([{"role": "user", "content": "hi"}],
                     on_token=seen.append)
        self.assertEqual(answer, "你好，世界")
        self.assertNotIn("secret", "".join(seen))
        self.assertNotIn("thinking", "".join(seen))

    def test_system_history_not_forwarded_as_user(self):
        captured = {}
        server = llama.LlamaServer(
            "model.gguf", popen=lambda *a, **k: _FakeProcess(),
            opener=lambda *a, **k: _FakeResponse([]),
            executable=Path("llama-server.exe"))

        def opener(request, timeout=None):
            captured["payload"] = json.loads(request.data.decode())
            return _FakeResponse(_sse({"content": "ok"}))

        gen = llama.build_llama_generator("model.gguf", server=server,
                                          opener=opener)
        gen([{"role": "system", "content": "LEAK"},
             {"role": "user", "content": "hi"}])
        roles = [m["role"] for m in captured["payload"]["messages"]]
        self.assertEqual(roles, ["system", "user"])
        self.assertNotIn("LEAK", json.dumps(captured["payload"],
                                             ensure_ascii=False))

    def test_cancel_stops_generation(self):
        gen = self._generator(_sse({"content": "a"}, {"content": "b"}))
        llama.request_cancel()
        try:
            with self.assertRaises(llama.GenerationCancelled):
                # clear_cancel runs at generate() start; cancel via token cb
                gen([{"role": "user", "content": "hi"}],
                    on_token=lambda _c: llama.request_cancel())
        finally:
            llama.clear_cancel()

    def test_strip_think_unclosed(self):
        self.assertEqual(llama.strip_think("答<think>未完"), "答")


class UiTests(unittest.TestCase):
    def test_single_theme_control_in_settings(self):
        self.assertEqual(DESKTOP.count('id="theme-select"'), 1)
        settings = DESKTOP.split('id="settings"', 1)[1]
        self.assertIn('id="theme-select"', settings)
        topbar = DESKTOP.split('class="topbar"', 1)[1].split("</header>", 1)[0]
        self.assertNotIn("theme-select", topbar)
        self.assertIn("gear-btn", topbar)

    def test_stop_generation_button(self):
        self.assertIn("stop_generation", DESKTOP)
        self.assertIn("停止生成", DESKTOP)

    def test_preview_single_theme_control(self):
        self.assertNotIn('id="pvTheme"', PREVIEW)
        self.assertIn('id="pvThemeSettings"', PREVIEW)


if __name__ == "__main__":
    unittest.main()
