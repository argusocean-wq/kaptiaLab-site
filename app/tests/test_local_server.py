"""LM Studio stage C: OpenAI-compatible local server (fake backend)."""
from __future__ import annotations

import json
import sys
import unittest
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT / "app" / "scripts"))

from local_server import (  # noqa: E402
    DEFAULT_HOST, DEFAULT_PORT, EXTERNAL_HOST, EXTERNAL_WARNING,
    LocalApiServer, bind_host, normalize_server_settings)
from model_runtime import normalize_params  # noqa: E402


class FakeBackend:
    """Records calls; streams the reply in two chunks."""

    def __init__(self):
        self.calls = []

    def list_models(self):
        return [
            {"id": "Qwen3-8B-Q4_K_M", "owned_by": "Local AI Agent",
             "source": "LAA 引擎",
             "aliases": ["Qwen3-8B-Q4_K_M.gguf",
                         "builtin:Qwen3-8B-Q4_K_M.gguf"]},
            {"id": "qwen3:8b", "owned_by": "Ollama", "source": "Ollama"},
        ]

    def generate(self, model_id, messages, options, on_token):
        self.calls.append({"model": model_id, "messages": messages,
                           "options": dict(options)})
        text = "你好，世界<END>尾巴"
        on_token("你好，")
        on_token("世界<END>尾巴")
        return {"text": text, "prompt_tokens": 11, "completion_tokens": 7}


class ServerTestCase(unittest.TestCase):
    settings: dict = {}

    def setUp(self):
        self.backend = FakeBackend()
        self.logs = []
        panel = normalize_params({
            "temperature": 0.7, "top_p": 0.8, "top_k": 20,
            "repeat_penalty": 1.05, "max_tokens": 256, "seed": 3,
            "system_prompt": "面板系統提示"})
        # Port 0 via settings is normalised to the default, so bind an
        # ephemeral port by overriding after construction for tests.
        self.server = LocalApiServer(
            self.backend, dict(self.settings),
            panel_params=lambda: panel, log_sink=self.logs.append)
        self.server.settings["port"] = 0
        self.server.start()
        self.base = f"http://127.0.0.1:{self.server.port}"

    def tearDown(self):
        self.server.stop()

    def request(self, path, payload=None, headers=None, method=None):
        data = json.dumps(payload).encode() if payload is not None else None
        req = urllib.request.Request(
            self.base + path, data=data,
            method=method or ("POST" if data else "GET"),
            headers={"Content-Type": "application/json", **(headers or {})})
        try:
            with urllib.request.urlopen(req, timeout=10) as response:
                return response.status, response.headers, \
                    response.read().decode()
        except urllib.error.HTTPError as exc:
            return exc.code, exc.headers, exc.read().decode()

    def chat(self, **extra):
        payload = {"model": "Qwen3-8B-Q4_K_M",
                   "messages": [{"role": "user", "content": "祕密問題"}]}
        payload.update(extra)
        return self.request("/v1/chat/completions", payload)


class ModelsTests(ServerTestCase):
    def test_models_list_openai_shape_and_sources(self):
        status, _, body = self.request("/v1/models")
        self.assertEqual(status, 200)
        data = json.loads(body)
        self.assertEqual(data["object"], "list")
        self.assertEqual([m["id"] for m in data["data"]],
                         ["Qwen3-8B-Q4_K_M", "qwen3:8b"])
        for model in data["data"]:
            self.assertEqual(model["object"], "model")
            self.assertIn("created", model)
            self.assertIn("owned_by", model)
            self.assertNotIn("_aliases", model)
        self.assertEqual(data["data"][0]["source"], "LAA 引擎")
        self.assertEqual(data["data"][1]["source"], "Ollama")

    def test_single_model_and_alias(self):
        status, _, body = self.request("/v1/models/Qwen3-8B-Q4_K_M.gguf")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["id"], "Qwen3-8B-Q4_K_M")

    def test_unknown_model_human_error(self):
        status, _, body = self.request("/v1/chat/completions", {
            "model": "nope-9000",
            "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(status, 404)
        error = json.loads(body)["error"]
        self.assertEqual(error["code"], "model_not_found")
        self.assertEqual(error["param"], "model")
        self.assertIn("找不到模型「nope-9000」", error["message"])
        self.assertIn("Qwen3-8B-Q4_K_M", error["message"])  # lists choices
        self.assertEqual(self.backend.calls, [])  # never generated

    def test_missing_model_and_messages(self):
        status, _, body = self.request("/v1/chat/completions",
                                       {"messages": []})
        self.assertEqual(status, 400)
        self.assertEqual(json.loads(body)["error"]["param"], "model")
        status, _, body = self.request("/v1/chat/completions",
                                       {"model": "qwen3:8b"})
        self.assertEqual(status, 400)
        self.assertEqual(json.loads(body)["error"]["param"], "messages")


class ChatTests(ServerTestCase):
    def test_chat_non_streaming_shape_and_usage(self):
        status, headers, body = self.chat()
        self.assertEqual(status, 200)
        self.assertIn("application/json", headers["Content-Type"])
        data = json.loads(body)
        self.assertTrue(data["id"].startswith("chatcmpl-"))
        self.assertEqual(data["object"], "chat.completion")
        self.assertIsInstance(data["created"], int)
        self.assertEqual(data["model"], "Qwen3-8B-Q4_K_M")
        choice = data["choices"][0]
        self.assertEqual(choice["message"],
                         {"role": "assistant", "content": "你好，世界<END>尾巴"})
        self.assertEqual(choice["finish_reason"], "stop")
        self.assertEqual(data["usage"], {"prompt_tokens": 11,
                                         "completion_tokens": 7,
                                         "total_tokens": 18})

    def test_panel_params_apply_and_request_wins(self):
        self.chat()
        options = self.backend.calls[-1]["options"]
        self.assertEqual(options["temperature"], 0.7)   # from panel
        self.assertEqual(options["top_p"], 0.8)
        self.assertEqual(options["top_k"], 20)
        self.assertEqual(options["repeat_penalty"], 1.05)
        self.assertEqual(options["max_tokens"], 256)
        self.assertEqual(options["seed"], 3)
        self.assertEqual(options["system_prompt"], "面板系統提示")
        self.chat(temperature=0.1, max_tokens=16, seed=9,
                  messages=[{"role": "system", "content": "請求系統"},
                            {"role": "user", "content": "hi"}])
        options = self.backend.calls[-1]["options"]
        self.assertEqual(options["temperature"], 0.1)   # request wins
        self.assertEqual(options["max_tokens"], 16)
        self.assertEqual(options["seed"], 9)
        self.assertEqual(options["system_prompt"], "請求系統")

    def test_chat_streaming_sse(self):
        status, headers, body = self.chat(
            stream=True, stream_options={"include_usage": True})
        self.assertEqual(status, 200)
        self.assertIn("text/event-stream", headers["Content-Type"])
        self.assertTrue(body.rstrip().endswith("data: [DONE]"))
        chunks = [json.loads(line[6:]) for line in body.splitlines()
                  if line.startswith("data: ") and "[DONE]" not in line]
        for chunk in chunks:
            self.assertEqual(chunk["object"], "chat.completion.chunk")
            self.assertEqual(chunk["model"], "Qwen3-8B-Q4_K_M")
        self.assertEqual(chunks[0]["choices"][0]["delta"]["role"],
                         "assistant")
        text = "".join(c["choices"][0]["delta"].get("content", "")
                       for c in chunks if c["choices"])
        self.assertEqual(text, "你好，世界<END>尾巴")
        self.assertEqual(chunks[-2]["choices"][0]["finish_reason"], "stop")
        self.assertEqual(chunks[-1]["choices"], [])
        self.assertEqual(chunks[-1]["usage"]["total_tokens"], 18)

    def test_stop_sequence_truncates_stream_and_reply(self):
        _, _, body = self.chat(stop=["<END>"])
        data = json.loads(body)
        self.assertEqual(data["choices"][0]["message"]["content"],
                         "你好，世界")
        _, _, body = self.chat(stream=True, stop="<END>")
        self.assertNotIn("<END>", body)
        self.assertNotIn("尾巴", body)
        chunks = [json.loads(line[6:]) for line in body.splitlines()
                  if line.startswith("data: ") and "[DONE]" not in line]
        text = "".join(c["choices"][0]["delta"].get("content", "")
                       for c in chunks if c["choices"])
        self.assertEqual(text, "你好，世界")

    def test_content_parts_and_bad_role(self):
        status, _, _ = self.chat(messages=[{
            "role": "user",
            "content": [{"type": "text", "text": "hi"}]}])
        self.assertEqual(status, 200)
        status, _, body = self.chat(messages=[
            {"role": "tool", "content": "x"},
            {"role": "user", "content": "hi"}])
        self.assertEqual(status, 400)
        self.assertIn("不支援的訊息角色", json.loads(body)["error"]["message"])


class CompletionsTests(ServerTestCase):
    def test_completion_shape(self):
        status, _, body = self.request("/v1/completions", {
            "model": "qwen3:8b", "prompt": "從前有座山"})
        self.assertEqual(status, 200)
        data = json.loads(body)
        self.assertTrue(data["id"].startswith("cmpl-"))
        self.assertEqual(data["object"], "text_completion")
        self.assertEqual(data["model"], "qwen3:8b")
        self.assertEqual(data["choices"][0]["text"], "你好，世界<END>尾巴")
        self.assertEqual(data["choices"][0]["finish_reason"], "stop")
        self.assertEqual(data["usage"]["total_tokens"], 18)
        # Prompt reaches the backend as the user turn.
        self.assertEqual(self.backend.calls[-1]["messages"],
                         [{"role": "user", "content": "從前有座山"}])

    def test_completion_streaming_and_echo(self):
        status, headers, body = self.request("/v1/completions", {
            "model": "qwen3:8b", "prompt": "開頭", "stream": True,
            "echo": True})
        self.assertEqual(status, 200)
        self.assertIn("text/event-stream", headers["Content-Type"])
        self.assertTrue(body.rstrip().endswith("data: [DONE]"))
        chunks = [json.loads(line[6:]) for line in body.splitlines()
                  if line.startswith("data: ") and "[DONE]" not in line]
        text = "".join(c["choices"][0]["text"] for c in chunks)
        self.assertEqual(text, "開頭你好，世界<END>尾巴")
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "stop")

    def test_completion_requires_prompt(self):
        status, _, body = self.request("/v1/completions",
                                       {"model": "qwen3:8b"})
        self.assertEqual(status, 400)
        self.assertEqual(json.loads(body)["error"]["param"], "prompt")


class ApiKeyTests(ServerTestCase):
    settings = {"api_key": "test-key-123"}

    def test_bearer_required_when_key_set(self):
        status, _, body = self.request("/v1/models")
        self.assertEqual(status, 401)
        self.assertEqual(json.loads(body)["error"]["code"],
                         "invalid_api_key")
        status, _, _ = self.request(
            "/v1/models", headers={"Authorization": "Bearer wrong"})
        self.assertEqual(status, 401)
        status, _, _ = self.request(
            "/v1/models",
            headers={"Authorization": "Bearer test-key-123"})
        self.assertEqual(status, 200)
        status, _, _ = self.request("/v1/chat/completions", {
            "model": "qwen3:8b",
            "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(status, 401)
        self.assertEqual(self.backend.calls, [])


class SettingsAndBindingTests(unittest.TestCase):
    def test_defaults_loopback_port_1234_no_key(self):
        settings = normalize_server_settings(None)
        self.assertEqual(settings["port"], DEFAULT_PORT)
        self.assertEqual(DEFAULT_PORT, 1234)
        self.assertFalse(settings["allow_external"])
        self.assertEqual(settings["api_key"], "")
        self.assertEqual(bind_host(settings), DEFAULT_HOST)
        self.assertEqual(DEFAULT_HOST, "127.0.0.1")

    def test_external_only_on_explicit_true(self):
        for raw in ({"allow_external": "yes"}, {"allow_external": 1},
                    {"allow_external": "true"}, {}):
            self.assertEqual(bind_host(normalize_server_settings(raw)),
                             "127.0.0.1")
        settings = normalize_server_settings({"allow_external": True})
        self.assertEqual(bind_host(settings), EXTERNAL_HOST)
        self.assertEqual(EXTERNAL_HOST, "0.0.0.0")
        self.assertIn("警告", EXTERNAL_WARNING)

    def test_port_validation(self):
        self.assertEqual(normalize_server_settings(
            {"port": 8080})["port"], 8080)
        for bad in (0, -1, 70000, "abc", None):
            self.assertEqual(normalize_server_settings(
                {"port": bad})["port"], DEFAULT_PORT)

    def test_running_server_binds_loopback_by_default(self):
        server = LocalApiServer(FakeBackend(), {})
        server.settings["port"] = 0
        try:
            status = server.start()
            self.assertTrue(status["running"])
            self.assertEqual(status["host"], "127.0.0.1")
            self.assertFalse(status["allow_external"])
            self.assertEqual(status["warning"], "")
            self.assertFalse(status["api_key_set"])
        finally:
            server.stop()
        self.assertFalse(server.running)


class LogTests(ServerTestCase):
    def test_log_has_metadata_never_content(self):
        self.chat()
        self.request("/v1/models")
        self.assertEqual(len(self.logs), 2)
        entry = self.logs[0]
        self.assertEqual(entry["path"], "/v1/chat/completions")
        self.assertEqual(entry["model"], "Qwen3-8B-Q4_K_M")
        self.assertEqual(entry["status"], 200)
        self.assertEqual(entry["prompt_tokens"], 11)
        self.assertEqual(entry["completion_tokens"], 7)
        self.assertIn("duration_ms", entry)
        self.assertIn("time", entry)
        self.assertNotIn("祕密問題", json.dumps(self.logs,
                                                 ensure_ascii=False))
        status = self.server.status()
        self.assertEqual(status["request_count"], 2)
        self.assertEqual(len(status["recent_logs"]), 2)


class ErrorShapeTests(ServerTestCase):
    def test_unknown_path_and_method(self):
        status, _, body = self.request("/v1/embeddings", {"model": "x"})
        self.assertEqual(status, 404)
        self.assertIn("error", json.loads(body))
        status, _, body = self.request("/v1/models", method="DELETE")
        self.assertEqual(status, 405)
        self.assertEqual(json.loads(body)["error"]["code"],
                         "method_not_allowed")

    def test_invalid_json(self):
        req = urllib.request.Request(
            self.base + "/v1/chat/completions", data=b"{nope",
            method="POST", headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(req, timeout=10)
            self.fail("expected HTTPError")
        except urllib.error.HTTPError as exc:
            self.assertEqual(exc.code, 400)
            self.assertIn("JSON", json.loads(exc.read())["error"]["message"])


class UiStageCTests(unittest.TestCase):
    def test_desktop_card_single_entry(self):
        html = (ROOT / "app/ui/web/index.html").read_text(encoding="utf-8")
        self.assertEqual(html.count('id="local-server-card"'), 1)
        for marker in ('id="server-status"', 'id="server-toggle"',
                       'id="server-port"', 'id="server-api-key"',
                       'id="server-external"', 'id="server-warning"',
                       'id="server-curl"', 'id="server-log"',
                       "允許區域網路連線（0.0.0.0）", "警告：開啟後",
                       "curl http://127.0.0.1:",
                       "local_server_status", "start_local_server",
                       "stop_local_server", "loadLocalServerStatus"):
            self.assertIn(marker, html)

    def test_bridge_methods_and_persistence_key(self):
        bridge = (ROOT / "app/scripts/kaptia_webview.py").read_text(
            encoding="utf-8")
        for marker in ("def local_server_status",
                       "def start_local_server", "def stop_local_server",
                       'data["local_server"]=normalized',
                       "class _LocalServerBackend",
                       "build_engine_generator", "build_ollama_generator",
                       "local-server.log", "panel_params=_generation_params"):
            self.assertIn(marker, bridge)

    def test_preview_sync_and_sw_v33(self):
        html = (ROOT / "index.html").read_text(encoding="utf-8")
        for marker in ('id="pvLocalServer"', 'id="pvServerToggle"',
                       'id="pvServerPort"', 'id="pvServerExternal"',
                       'id="pvServerWarning"', 'id="pvServerCurl"',
                       "本地伺服器（OpenAI 相容）", "示範資料",
                       "curl http://127.0.0.1:1234/v1/chat/completions"):
            self.assertIn(marker, html)
        sw = (ROOT / "sw.js").read_text(encoding="utf-8")
        self.assertIn("kaptia-pages-v34", sw)


class BridgeBackendTests(unittest.TestCase):
    """Real bridge wiring with the model sources stubbed out."""

    def setUp(self):
        import socket
        import tempfile
        import types
        sys.modules.setdefault("webview",
                               types.SimpleNamespace(windows=[]))
        # Other suites may have polluted sys.path / the scripts package;
        # restore the layout kaptia_webview expects before importing it.
        for path in (ROOT / "app" / "scripts", ROOT / "app"):
            if str(path) not in sys.path:
                sys.path.insert(0, str(path))
        scripts_pkg = sys.modules.get("scripts")
        if scripts_pkg is not None and str(
                getattr(scripts_pkg, "__file__", "")).find(
                str(ROOT / "app")) < 0:
            for name in [n for n in sys.modules
                         if n == "scripts" or n.startswith("scripts.")]:
                del sys.modules[name]
        import kaptia_webview as bridge_mod
        self.mod = bridge_mod
        self.tmp = tempfile.TemporaryDirectory()
        self.original = (bridge_mod.ROOT, bridge_mod.SETTINGS_PATH,
                         bridge_mod.list_builtin_models,
                         bridge_mod.list_local_models,
                         bridge_mod.build_ollama_generator)
        root = Path(self.tmp.name)
        bridge_mod.ROOT = root
        bridge_mod.SETTINGS_PATH = root / "settings.json"
        bridge_mod.list_builtin_models = lambda: ["Qwen3-8B-Q4_K_M.gguf"]
        bridge_mod.list_local_models = lambda: {"models": ["qwen3:8b"]}
        self.captured = {}

        def fake_ollama(name, params=None):
            self.captured["name"] = name
            self.captured["params"] = params

            def generate(messages, max_new_tokens=512, on_token=None,
                         on_stats=None):
                self.captured["messages"] = messages
                self.captured["max_new_tokens"] = max_new_tokens
                if on_token:
                    on_token("好")
                if on_stats:
                    on_stats(5, 10.0)
                return "好"
            return generate

        bridge_mod.build_ollama_generator = fake_ollama
        bridge_mod._write_settings({
            "generation_params": {"temperature": 0.7, "seed": 3,
                                  "system_prompt": "面板系統"}})
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        self.free_port = sock.getsockname()[1]
        sock.close()

    def tearDown(self):
        (self.mod.ROOT, self.mod.SETTINGS_PATH,
         self.mod.list_builtin_models, self.mod.list_local_models,
         self.mod.build_ollama_generator) = self.original
        self.tmp.cleanup()

    def test_backend_models_labels_and_param_merge(self):
        import types
        fake_bridge = types.SimpleNamespace(
            chat_busy=False, backend_label="", loaded_info={})
        backend = self.mod._LocalServerBackend(fake_bridge)
        models = backend.list_models()
        self.assertEqual([(m["id"], m["source"]) for m in models],
                         [("Qwen3-8B-Q4_K_M", "LAA 引擎"),
                          ("qwen3:8b", "Ollama")])
        chunks = []
        result = backend.generate(
            "qwen3:8b",
            [{"role": "system", "content": "請求系統"},
             {"role": "user", "content": "hi"}],
            {"temperature": 0.1, "top_p": None, "top_k": None,
             "repeat_penalty": None, "max_tokens": 16, "seed": None,
             "system_prompt": "請求系統", "stop": []},
            chunks.append)
        self.assertEqual(result, {"text": "好", "completion_tokens": 5})
        self.assertEqual(chunks, ["好"])
        params = self.captured["params"]
        self.assertEqual(params["temperature"], 0.1)     # request wins
        self.assertEqual(params["seed"], 3)              # panel kept
        self.assertEqual(params["system_prompt"], "請求系統")
        self.assertEqual(self.captured["max_new_tokens"], 16)
        self.assertEqual(self.captured["messages"],
                         [{"role": "user", "content": "hi"}])
        self.assertEqual(fake_bridge.backend_label, "Ollama")

    def test_bridge_start_status_stop_and_log_file(self):
        bridge = object.__new__(self.mod.Bridge)
        bridge.local_server = None
        bridge.chat_busy = False
        bridge.backend_label = ""
        bridge.loaded_info = {}
        result = bridge.start_local_server(
            {"port": self.free_port, "allow_external": False,
             "api_key": ""})
        try:
            self.assertTrue(result["ok"])
            self.assertTrue(result["server"]["running"])
            self.assertEqual(result["server"]["host"], "127.0.0.1")
            self.assertEqual(
                [m["id"] for m in result["models"]],
                ["Qwen3-8B-Q4_K_M", "qwen3:8b"])
            saved = self.mod._read_settings()["local_server"]
            self.assertEqual(saved["port"], self.free_port)
            self.assertFalse(saved["allow_external"])
            with urllib.request.urlopen(
                    f"http://127.0.0.1:{self.free_port}/v1/models",
                    timeout=10) as response:
                self.assertEqual(response.status, 200)
            log_path = (Path(self.tmp.name) / "logs"
                        / "local-server.log")
            for _ in range(50):  # log line lands just after the reply
                if log_path.is_file():
                    break
                __import__("time").sleep(0.02)
            log_text = log_path.read_text(encoding="utf-8")
            self.assertIn("/v1/models", log_text)
        finally:
            stopped = bridge.stop_local_server()
        self.assertFalse(stopped["server"]["running"])


if __name__ == "__main__":
    unittest.main()
