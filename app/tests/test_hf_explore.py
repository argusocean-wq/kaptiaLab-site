"""HF GGUF exploration: search/files parsing, download, local management.

All network access is mocked with fixture payloads; no live HF calls.
"""
from __future__ import annotations

import hashlib
import io
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from scripts.gguf_models import GenerationCancelled, ModelUnavailable  # noqa: E402
from scripts.hf_explore import (  # noqa: E402
    architecture_hint, delete_local_model, download_hf_gguf, format_bytes,
    list_gguf_files, list_local_models_detailed, parse_model_files,
    parse_quant_label, parse_search_results, record_model_source,
    search_gguf_models, source_label)

ROOT = Path(__file__).resolve().parents[2]

SEARCH_FIXTURE = [
    {"id": "Qwen/Qwen3-8B-GGUF", "author": "Qwen", "downloads": 1234567,
     "likes": 42, "gated": False, "lastModified": "2026-01-01T00:00:00Z",
     "tags": ["gguf", "qwen3", "license:apache-2.0"]},
    {"id": "bartowski/Dolphin3.0-Llama3.1-8B-GGUF", "author": "bartowski",
     "downloads": 84000, "likes": 9, "gated": False,
     "tags": ["gguf", "license:llama3.1"]},
    {"id": "bartowski/google_gemma-3-4b-it-GGUF", "author": "bartowski",
     "downloads": 210000, "gated": "manual", "tags": ["gguf", "gemma"]},
    {"no_id": True},
]

FILES_FIXTURE = {
    "id": "Qwen/Qwen3-8B-GGUF", "author": "Qwen", "gated": False,
    "tags": ["gguf", "license:apache-2.0"],
    "config": {"architectures": ["Qwen3ForCausalLM"]},
    "siblings": [
        {"rfilename": "README.md", "size": 100},
        {"rfilename": "Qwen3-8B-Q8_0.gguf",
         "lfs": {"size": 8700000000, "oid": "a" * 64}},
        {"rfilename": "Qwen3-8B-Q4_K_M.gguf",
         "lfs": {"size": 5000000000, "oid": "b" * 64}},
        {"rfilename": "mmproj-Qwen3-8B-F16.gguf", "size": 900000000},
    ],
}


class FakeResponse(io.BytesIO):
    def __init__(self, body: bytes, url: str, status: int = 200,
                 headers: dict | None = None):
        super().__init__(body)
        self.url = url
        self.status = status
        self.headers = headers or {"Content-Length": str(len(body))}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


def json_opener(payload, seen=None):
    def opener(request, timeout=None):
        if seen is not None:
            seen.append(request.full_url)
        return FakeResponse(json.dumps(payload).encode(), request.full_url)
    return opener


class ParseTests(unittest.TestCase):
    def test_search_results_fields_and_labels(self):
        results = parse_search_results(SEARCH_FIXTURE)
        self.assertEqual(len(results), 3)
        qwen, dolphin, gemma = results
        self.assertEqual(qwen["author"], "Qwen")
        self.assertEqual(qwen["license"], "apache-2.0")
        self.assertEqual(qwen["downloads_label"], "1.2M")
        self.assertEqual(qwen["source_label"], "官方")
        self.assertTrue(qwen["architecture"]["supported"])
        self.assertEqual(dolphin["source_label"], "非官方·去限制")
        self.assertEqual(gemma["source_label"], "非官方")
        self.assertTrue(gemma["gated"])
        self.assertTrue(gemma["architecture"]["supported"])
        self.assertEqual(gemma["architecture"]["architecture"], "gemma3")

    def test_search_rejects_non_list(self):
        with self.assertRaises(ModelUnavailable):
            parse_search_results({"id": "x/y"})

    def test_search_url_is_hf_gguf_only(self):
        seen = []
        search_gguf_models("qwen3 8b", opener=json_opener(SEARCH_FIXTURE, seen))
        self.assertTrue(seen[0].startswith("https://huggingface.co/api/models?"))
        self.assertIn("library=gguf", seen[0])

    def test_redirect_off_hf_refused(self):
        def opener(request, timeout=None):
            return FakeResponse(b"[]", "https://evil.example.com/api")
        with self.assertRaises(ValueError):
            search_gguf_models("qwen", opener=opener)

    def test_model_files_quant_size_sha_sorted(self):
        detail = parse_model_files(FILES_FIXTURE)
        self.assertEqual([f["quant"] for f in detail["files"]],
                         ["F16", "Q4_K_M", "Q8_0"])
        q4 = detail["files"][1]
        self.assertEqual(q4["size"], 5000000000)
        self.assertEqual(q4["size_label"], "4.7 GB")
        self.assertEqual(q4["sha256"], "b" * 64)
        self.assertEqual(detail["architecture"]["architecture"], "qwen3")
        self.assertTrue(detail["architecture"]["supported"])

    def test_list_files_validates_repo_id(self):
        with self.assertRaises(ModelUnavailable):
            list_gguf_files("../../etc/passwd", opener=json_opener(FILES_FIXTURE))

    def test_quant_labels(self):
        cases = {"m-Q4_K_M.gguf": "Q4_K_M", "m.Q8_0.gguf": "Q8_0",
                 "m-IQ4_XS.gguf": "IQ4_XS", "m-F16.gguf": "F16",
                 "m-BF16.gguf": "BF16", "m-Q2_K.gguf": "Q2_K",
                 "model.gguf": "GGUF"}
        for name, expected in cases.items():
            self.assertEqual(parse_quant_label(name), expected, name)

    def test_architecture_hints(self):
        self.assertTrue(architecture_hint("x/Mistral-7B-GGUF")["supported"])
        self.assertTrue(architecture_hint("x/phi-4-GGUF")["supported"])
        self.assertIsNone(architecture_hint("x/mystery-model")["supported"])

    def test_source_labels(self):
        self.assertEqual(source_label("Qwen/Qwen3-8B"), "官方")
        self.assertEqual(source_label("someone/Qwen3-8B-GGUF"), "非官方")
        self.assertEqual(source_label("huihui-ai/Qwen3-14B-abliterated"),
                         "非官方·去限制")

    def test_format_bytes(self):
        self.assertEqual(format_bytes(500), "500 B")
        self.assertEqual(format_bytes(5 * 1024 ** 3), "5.0 GB")
        self.assertEqual(format_bytes(None), "—")


class DownloadTests(unittest.TestCase):
    def _opener(self, body: bytes, seen=None):
        def opener(request, timeout=None):
            if seen is not None:
                seen.append(request)
            range_header = request.headers.get("Range")
            if range_header:
                start = int(range_header.removeprefix("bytes=").rstrip("-"))
                chunk = body[start:]
                return FakeResponse(chunk, request.full_url, status=206,
                                    headers={"Content-Length": str(len(chunk))})
            return FakeResponse(body, request.full_url)
        return opener

    def test_download_progress_and_source_recorded(self):
        body = b"x" * 10000
        with tempfile.TemporaryDirectory() as tmp:
            seen_progress = []
            path = download_hf_gguf(
                "Qwen/Qwen3-8B-GGUF", "Qwen3-8B-Q4_K_M.gguf",
                expected_size=len(body),
                sha256=hashlib.sha256(body).hexdigest(),
                progress=lambda d, t: seen_progress.append((d, t)),
                models_dir=Path(tmp), opener=self._opener(body))
            self.assertEqual(path.read_bytes(), body)
            self.assertEqual(seen_progress[-1], (len(body), len(body)))
            listing = list_local_models_detailed(Path(tmp))
            self.assertEqual(listing["models"][0]["source_label"], "官方")
            self.assertEqual(listing["models"][0]["repo"], "Qwen/Qwen3-8B-GGUF")

    def test_resume_uses_range(self):
        body = b"y" * 8000
        with tempfile.TemporaryDirectory() as tmp:
            part = Path(tmp) / "m-Q4_K_M.gguf.part"
            part.write_bytes(body[:3000])
            seen = []
            path = download_hf_gguf(
                "someone/m-GGUF", "m-Q4_K_M.gguf", expected_size=len(body),
                models_dir=Path(tmp), opener=self._opener(body, seen))
            self.assertEqual(seen[0].headers.get("Range"), "bytes=3000-")
            self.assertEqual(path.read_bytes(), body)

    def test_cancel_keeps_part_for_resume(self):
        body = b"z" * 2000000
        cancel = threading.Event()
        cancel.set()
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(GenerationCancelled):
                download_hf_gguf("someone/m-GGUF", "m-Q4_K_M.gguf",
                                 expected_size=len(body), cancel_event=cancel,
                                 models_dir=Path(tmp), opener=self._opener(body))
            self.assertFalse((Path(tmp) / "m-Q4_K_M.gguf").exists())

    def test_sha_mismatch_deletes_and_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ModelUnavailable) as ctx:
                download_hf_gguf("someone/m-GGUF", "m-Q4_K_M.gguf",
                                 sha256="0" * 64, models_dir=Path(tmp),
                                 opener=self._opener(b"data"))
            self.assertIn("SHA-256", str(ctx.exception))
            self.assertFalse((Path(tmp) / "m-Q4_K_M.gguf.part").exists())

    def test_disk_space_checked_before_download(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ModelUnavailable) as ctx:
                download_hf_gguf("someone/m-GGUF", "m-Q4_K_M.gguf",
                                 expected_size=10 ** 12, models_dir=Path(tmp),
                                 opener=self._opener(b"data"),
                                 disk_free=lambda _p: 1024)
            self.assertIn("磁碟空間不足", str(ctx.exception))

    def test_download_redirect_off_hf_refused(self):
        def opener(request, timeout=None):
            return FakeResponse(b"data", "https://evil.example.com/m.gguf")
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ModelUnavailable):
                download_hf_gguf("someone/m-GGUF", "m-Q4_K_M.gguf",
                                 models_dir=Path(tmp), opener=opener)

    def test_traversal_filename_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ModelUnavailable):
                download_hf_gguf("someone/m-GGUF", "../m.gguf",
                                 models_dir=Path(tmp), opener=self._opener(b"x"))


class LocalManagementTests(unittest.TestCase):
    def test_list_total_and_delete(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / "a-Q4_K_M.gguf").write_bytes(b"a" * 3000)
            (base / "b-Q8_0.gguf").write_bytes(b"b" * 5000)
            (base / "note.txt").write_text("ignore")
            record_model_source("a-Q4_K_M.gguf", "Qwen/Qwen3-8B-GGUF", base)
            listing = list_local_models_detailed(base)
            self.assertEqual(len(listing["models"]), 2)
            self.assertEqual(listing["total_bytes"], 8000)
            self.assertEqual(listing["models"][0]["quant"], "Q4_K_M")
            self.assertEqual(listing["models"][1]["source_label"], "本機檔案")
            result = delete_local_model("a-Q4_K_M.gguf", base)
            self.assertEqual(result["freed_bytes"], 3000)
            self.assertFalse((base / "a-Q4_K_M.gguf").exists())
            self.assertEqual(list_local_models_detailed(base)["total_bytes"], 5000)

    def test_delete_refuses_traversal_and_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ModelUnavailable):
                delete_local_model("../secret.gguf", Path(tmp))
            with self.assertRaises(ModelUnavailable):
                delete_local_model("missing.gguf", Path(tmp))


class UiTests(unittest.TestCase):
    def test_desktop_explore_and_manage_ui(self):
        html = (ROOT / "app/ui/web/index.html").read_text(encoding="utf-8")
        for marker in ('id="hf-query"', 'id="hf-results"', 'id="hf-files"',
                       'id="hf-download-cancel"', 'id="local-models-list"',
                       'id="open-models-folder"', "hf_search_models",
                       "hf_model_files", "hf_download_model",
                       "delete_local_model_file", "window.confirm"):
            self.assertIn(marker, html)
        bridge = (ROOT / "app/scripts/kaptia_webview.py").read_text(encoding="utf-8")
        for method in ("def hf_search_models", "def hf_model_files",
                       "def hf_download_model", "def hf_download_status",
                       "def local_models_manage", "def open_models_folder"):
            self.assertIn(method, bridge)

    def test_website_preview_demo_labelled_and_sw_bumped(self):
        html = (ROOT / "index.html").read_text(encoding="utf-8")
        for marker in ('id="pvHfExplore"', 'id="pvHfQuery"',
                       'id="pvLocalModels"', "示範資料", "引擎未支援（gemma）",
                       "非官方·去限制"):
            self.assertIn(marker, html)
        sw = (ROOT / "sw.js").read_text(encoding="utf-8")
        self.assertIn("kaptia-pages-v42", sw)


if __name__ == "__main__":
    unittest.main()
