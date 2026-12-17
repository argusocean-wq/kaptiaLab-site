"""OpenAI-compatible local API server (LM Studio stage C).

Stdlib-only HTTP server exposing the locally downloaded models through
the OpenAI API shape so existing clients (Open WebUI, Continue, the
OpenAI SDKs, ...) can point at ``http://127.0.0.1:1234/v1``:

- ``GET  /v1/models``            local model list (LAA engine + Ollama)
- ``GET  /v1/models/{id}``       single model
- ``POST /v1/chat/completions``  chat, optional SSE streaming
- ``POST /v1/completions``       text completion, optional SSE streaming

Safety defaults: binds ``127.0.0.1`` only.  Binding ``0.0.0.0`` (LAN
access) requires the user to explicitly enable it in the UI, which
shows a warning; an optional API key can then be required as
``Authorization: Bearer <key>``.  The server never starts on its own --
the desktop bridge starts/stops it from the settings card.

Request logs keep time/path/model/token counts/duration only, never
message content.  Generation is serialised with a lock because a
single model is resident at a time.

The backend is injected (see ``kaptia_webview`` for the real one wired
to the LAA engine and Ollama); tests inject a fake.  Backend protocol:

- ``list_models()`` -> list of dicts with at least ``id``; optional
  ``owned_by``, ``source`` (display label, e.g. "LAA 引擎"/"Ollama")
  and ``aliases`` (extra accepted model names).
- ``generate(model_id, messages, options, on_token)`` -> reply text,
  or a dict ``{text, prompt_tokens, completion_tokens, finish_reason}``.
  ``messages`` is the validated chat list (system messages included);
  ``options`` carries temperature/top_p/top_k/repeat_penalty/
  max_tokens/seed/system_prompt/stop merged from the request over the
  stage-B parameter panel.  ``on_token(chunk)`` streams visible text.
"""
from __future__ import annotations

import hmac
import json
import secrets
import threading
import time
from collections import deque
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable
from urllib.parse import unquote, urlsplit

DEFAULT_HOST = "127.0.0.1"
EXTERNAL_HOST = "0.0.0.0"
DEFAULT_PORT = 1234
MAX_BODY_BYTES = 2 * 1024 * 1024
MAX_LOG_ENTRIES = 100

EXTERNAL_WARNING = (
    "警告：開啟後，同一網路的裝置都能連到此伺服器並使用你的模型。"
    "建議同時設定 API key，且不要在公共網路開啟。")

DEFAULT_SETTINGS: dict[str, Any] = {
    "port": DEFAULT_PORT,
    "allow_external": False,   # only literal True binds 0.0.0.0
    "api_key": "",             # empty = no auth (loopback default)
}


def normalize_server_settings(raw: Any) -> dict[str, Any]:
    """Validate persisted server settings; unknown keys are dropped."""
    settings = dict(DEFAULT_SETTINGS)
    if not isinstance(raw, dict):
        return settings
    try:
        port = int(raw.get("port"))
    except (TypeError, ValueError):
        port = DEFAULT_PORT
    settings["port"] = port if 1 <= port <= 65535 else DEFAULT_PORT
    settings["allow_external"] = raw.get("allow_external") is True
    settings["api_key"] = str(raw.get("api_key") or "").strip()[:128]
    return settings


def bind_host(settings: dict) -> str:
    """Loopback unless the user explicitly allowed LAN access."""
    return EXTERNAL_HOST if settings.get("allow_external") is True \
        else DEFAULT_HOST


class ApiError(Exception):
    """An error rendered in the OpenAI error envelope."""

    def __init__(self, status: int, message: str, *,
                 error_type: str = "invalid_request_error",
                 param: str | None = None, code: str | None = None):
        super().__init__(message)
        self.status = status
        self.message = message
        self.error_type = error_type
        self.param = param
        self.code = code

    def payload(self) -> dict[str, Any]:
        return {"error": {"message": self.message, "type": self.error_type,
                          "param": self.param, "code": self.code}}


def estimate_tokens(text: str) -> int:
    """Rough token estimate for usage when the backend has no count.

    Completion tokens come from the backend's real counter when it
    provides one; prompt tokens are estimated (the engine does not
    expose its prompt length), so usage is indicative, not billing.
    """
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def _number(value: Any, param: str, low: float, high: float) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ApiError(400, f"參數 {param} 必須是數字。", param=param)
    return max(low, min(high, float(value)))


def parse_options(payload: dict, panel: dict) -> dict[str, Any]:
    """Merge request sampling options over the stage-B panel values.

    Request fields win; missing fields fall back to the panel, so the
    settings-page parameters (temperature/top-p/top-k/repeat penalty/
    max tokens/seed/system prompt) apply to API calls too.
    """
    temperature = _number(payload.get("temperature"), "temperature", 0, 2)
    top_p = _number(payload.get("top_p"), "top_p", 0.01, 1)
    top_k = _number(payload.get("top_k"), "top_k", 0, 1000)
    repeat = payload.get("repeat_penalty")
    if repeat is None:  # some clients send the llama.cpp spelling
        repeat = payload.get("repetition_penalty")
    repeat = _number(repeat, "repeat_penalty", 0.5, 2)
    max_tokens = payload.get("max_completion_tokens",
                             payload.get("max_tokens"))
    max_tokens = _number(max_tokens, "max_tokens", 1, 32768)
    seed = payload.get("seed")
    if seed is not None and (isinstance(seed, bool)
                             or not isinstance(seed, int)):
        raise ApiError(400, "參數 seed 必須是整數。", param="seed")
    n = payload.get("n", 1)
    if n != 1:
        raise ApiError(400, "目前僅支援 n=1（一次產生一則回覆）。",
                       param="n", code="unsupported_parameter")
    stop = payload.get("stop")
    if isinstance(stop, str):
        stop = [stop]
    elif isinstance(stop, list):
        stop = [str(item) for item in stop if str(item)]
    elif stop is not None:
        raise ApiError(400, "參數 stop 必須是字串或字串陣列。", param="stop")
    return {
        "temperature": temperature if temperature is not None
        else panel.get("temperature"),
        "top_p": top_p if top_p is not None else panel.get("top_p", 0.95),
        "top_k": int(top_k) if top_k is not None
        else int(panel.get("top_k", 40)),
        "repeat_penalty": repeat if repeat is not None
        else panel.get("repeat_penalty", 1.1),
        "max_tokens": int(max_tokens) if max_tokens is not None
        else panel.get("max_tokens"),
        "seed": seed if seed is not None else panel.get("seed"),
        "system_prompt": panel.get("system_prompt") or "",
        "stop": stop or [],
    }


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):  # OpenAI content-parts form
        parts = []
        for part in content:
            if not isinstance(part, dict):
                continue
            if part.get("type") == "text":
                parts.append(str(part.get("text") or ""))
            elif part.get("type") in ("image_url", "input_image"):
                raise ApiError(
                    400, "本地伺服器目前不支援圖片輸入，請改用純文字訊息。",
                    param="messages", code="unsupported_parameter")
        return "".join(parts)
    raise ApiError(400, "訊息 content 必須是字串。", param="messages")


def parse_messages(payload: dict) -> list[dict[str, str]]:
    raw = payload.get("messages")
    if not isinstance(raw, list) or not raw:
        raise ApiError(400, "缺少 messages：請提供至少一則訊息。",
                       param="messages")
    messages = []
    for item in raw:
        if not isinstance(item, dict):
            raise ApiError(400, "messages 的每一項必須是物件。",
                           param="messages")
        role = str(item.get("role") or "")
        if role not in ("system", "user", "assistant"):
            raise ApiError(400, f"不支援的訊息角色：{role or '（空）'}。",
                           param="messages")
        messages.append({"role": role,
                         "content": _content_text(item.get("content"))})
    if not any(m["role"] == "user" for m in messages):
        raise ApiError(400, "messages 需要至少一則 user 訊息。",
                       param="messages")
    return messages


class _StopFilter:
    """Hold back text that could still become a stop sequence.

    Streaming clients must never see the stop string itself, so a tail
    that is a prefix of some stop sequence stays buffered until later
    text proves it is ordinary content (or generation ends).
    """

    def __init__(self, stop: list[str], emit: Callable[[str], None]):
        self.stop = [s for s in stop if s]
        self.emit = emit
        self.full = ""
        self.sent = 0
        self.stopped = False

    def feed(self, chunk: str) -> None:
        if self.stopped or not chunk:
            return
        self.full += chunk
        cut = self._stop_at()
        if cut is not None:
            self._flush(cut)
            self.stopped = True
            return
        hold = 0
        for seq in self.stop:
            for size in range(min(len(seq) - 1, len(self.full)), 0, -1):
                if self.full.endswith(seq[:size]):
                    hold = max(hold, size)
                    break
        self._flush(len(self.full) - hold)

    def finish(self) -> str:
        """Flush the held tail (minus any stop sequence); return text."""
        cut = self._stop_at()
        end = cut if cut is not None else len(self.full)
        if cut is not None:
            self.stopped = True
        self._flush(end)
        return self.full[:end]

    def _stop_at(self) -> int | None:
        hits = [self.full.find(seq) for seq in self.stop]
        hits = [hit for hit in hits if hit >= 0]
        return min(hits) if hits else None

    def _flush(self, end: int) -> None:
        if end > self.sent:
            self.emit(self.full[self.sent:end])
            self.sent = end


class LocalApiServer:
    """Threaded OpenAI-compatible server over an injected backend."""

    def __init__(self, backend: Any, settings: dict | None = None, *,
                 panel_params: Callable[[], dict] | None = None,
                 log_sink: Callable[[dict], None] | None = None):
        self.backend = backend
        self.settings = normalize_server_settings(settings)
        self._panel_params = panel_params or (lambda: {})
        self._log_sink = log_sink
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._generate_lock = threading.Lock()
        self._logs: deque[dict] = deque(maxlen=MAX_LOG_ENTRIES)
        self.request_count = 0

    # -- lifecycle ---------------------------------------------------
    @property
    def running(self) -> bool:
        return self._httpd is not None

    @property
    def host(self) -> str:
        return bind_host(self.settings)

    @property
    def port(self) -> int:
        if self._httpd is not None:
            return int(self._httpd.server_address[1])
        return int(self.settings["port"])

    @property
    def base_url(self) -> str:
        shown = "127.0.0.1" if self.host == EXTERNAL_HOST else self.host
        return f"http://{shown}:{self.port}/v1"

    def start(self) -> dict[str, Any]:
        if self.running:
            return self.status()
        handler = _make_handler(self)
        try:
            httpd = ThreadingHTTPServer((self.host, self.settings["port"]),
                                        handler)
        except OSError as exc:
            raise ApiError(
                409, f"無法啟動本地伺服器：port {self.settings['port']} "
                     f"可能已被其他程式占用。請換一個 port 再試。({exc})",
                error_type="server_error", code="port_in_use") from exc
        httpd.daemon_threads = True
        self._httpd = httpd
        self._thread = threading.Thread(
            target=lambda: httpd.serve_forever(poll_interval=0.05),
            name="laa-local-server", daemon=True)
        self._thread.start()
        return self.status()

    def stop(self) -> dict[str, Any]:
        httpd, self._httpd = self._httpd, None
        if httpd is not None:
            httpd.shutdown()
            httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None
        return self.status()

    def status(self) -> dict[str, Any]:
        external = self.settings["allow_external"] is True
        return {
            "running": self.running,
            "host": self.host,
            "port": self.port,
            "base_url": self.base_url,
            "allow_external": external,
            "warning": EXTERNAL_WARNING if external else "",
            "api_key_set": bool(self.settings["api_key"]),
            "request_count": self.request_count,
            "recent_logs": list(self._logs)[-20:],
        }

    # -- models ------------------------------------------------------
    def models(self) -> list[dict[str, Any]]:
        entries, seen = [], set()
        for item in self.backend.list_models() or []:
            if isinstance(item, str):
                item = {"id": item}
            model_id = str(item.get("id") or "").strip()
            if not model_id or model_id in seen:
                continue
            seen.add(model_id)
            entries.append({
                "id": model_id,
                "object": "model",
                "created": int(item.get("created") or 0),
                "owned_by": str(item.get("owned_by") or "local-ai-agent"),
                # Source label keeps LAA-engine vs Ollama models honest
                # in clients that surface unknown fields.
                "source": str(item.get("source") or ""),
                "_aliases": [str(a) for a in item.get("aliases") or []],
            })
        return entries

    def resolve_model(self, requested: Any) -> dict[str, Any]:
        name = str(requested or "").strip()
        if not name:
            raise ApiError(400, "缺少 model：請指定要使用的本地模型。",
                           param="model")
        entries = self.models()
        for entry in entries:
            if name == entry["id"] or name in entry["_aliases"]:
                return entry
        available = "、".join(e["id"] for e in entries) or "（尚無本地模型）"
        raise ApiError(
            404, f"找不到模型「{name}」。本地可用模型：{available}。"
                 "請先在 Local AI Agent 下載模型，或改用清單中的名稱。",
            param="model", code="model_not_found")

    # -- generation --------------------------------------------------
    def generate(self, entry: dict, messages: list[dict], payload: dict,
                 on_token: Callable[[str], None] | None = None
                 ) -> dict[str, Any]:
        """Run one generation; returns text/usage/finish_reason."""
        panel = self._panel_params() or {}
        options = parse_options(payload, panel)
        system = "\n\n".join(m["content"] for m in messages
                              if m["role"] == "system" and m["content"])
        if system:  # request system prompt wins over the panel one
            options["system_prompt"] = system
        streamed: list[str] = []

        def collect(chunk: str) -> None:
            streamed.append(chunk)
            if on_token is not None:
                on_token(chunk)

        sink = _StopFilter(options["stop"], collect)
        with self._generate_lock:
            try:
                result = self.backend.generate(
                    entry["id"], messages, options, sink.feed)
            except ApiError:
                raise
            except Exception as exc:
                status = int(getattr(exc, "http_status", 500) or 500)
                raise ApiError(
                    status, str(exc) or "模型生成失敗，請再試一次。",
                    error_type="server_error",
                    code=str(getattr(exc, "code", "generation_failed"))
                    ) from exc
        if isinstance(result, dict):
            text = str(result.get("text") or "")
            prompt_tokens = result.get("prompt_tokens")
            completion_tokens = result.get("completion_tokens")
            finish = result.get("finish_reason")
        else:
            text, prompt_tokens = str(result or ""), None
            completion_tokens, finish = None, None
        if not sink.full:
            sink.feed(text)  # backend did not stream; replay through filter
        final_text = sink.finish()
        if sink.stopped:
            finish = "stop"
        elif not finish:
            limit = options.get("max_tokens")
            finish = "length" if (limit and completion_tokens
                                  and completion_tokens >= limit) else "stop"
        prompt_text = "\n".join(m["content"] for m in messages)
        return {
            "text": final_text,
            "finish_reason": finish,
            "usage": {
                "prompt_tokens": int(prompt_tokens)
                if prompt_tokens is not None
                else estimate_tokens(prompt_text),
                "completion_tokens": int(completion_tokens)
                if completion_tokens is not None
                else estimate_tokens(final_text),
            },
        }

    def record_log(self, entry: dict) -> None:
        self.request_count += 1
        self._logs.append(entry)
        if self._log_sink is not None:
            try:
                self._log_sink(entry)
            except Exception:
                pass  # logging must never break a request


def _public_model(entry: dict) -> dict[str, Any]:
    return {k: v for k, v in entry.items() if not k.startswith("_")}


def _usage_payload(usage: dict) -> dict[str, int]:
    return {"prompt_tokens": usage["prompt_tokens"],
            "completion_tokens": usage["completion_tokens"],
            "total_tokens": usage["prompt_tokens"]
            + usage["completion_tokens"]}


def _make_handler(server: LocalApiServer):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "LocalAIAgent/1.0"

        def log_message(self, fmt, *args):  # keep stdout clean
            pass

        # -- plumbing ------------------------------------------------
        def _send_json(self, status: int, payload: dict) -> None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _send_error(self, error: ApiError) -> None:
            self._send_json(error.status, error.payload())

        def _check_auth(self) -> None:
            key = server.settings["api_key"]
            if not key:
                return
            header = self.headers.get("Authorization") or ""
            presented = header[7:].strip() \
                if header.lower().startswith("bearer ") else ""
            if not hmac.compare_digest(presented, key):
                raise ApiError(
                    401, "API key 不正確或缺少 Authorization: Bearer 標頭。",
                    param=None, code="invalid_api_key")

        def _read_payload(self) -> dict:
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                raise ApiError(400, "Content-Length 格式不正確。")
            if length > MAX_BODY_BYTES:
                raise ApiError(413, "請求內容過大（上限 2 MB）。",
                               code="request_too_large")
            raw = self.rfile.read(length) if length > 0 else b""
            try:
                payload = json.loads(raw.decode("utf-8") or "{}")
            except (UnicodeDecodeError, json.JSONDecodeError):
                raise ApiError(400, "請求內容不是有效的 JSON。")
            if not isinstance(payload, dict):
                raise ApiError(400, "請求內容必須是 JSON 物件。")
            return payload

        def _log(self, started: float, path: str, status: int,
                 model: str = "", usage: dict | None = None) -> None:
            usage = usage or {}
            server.record_log({
                "time": datetime.now().isoformat(timespec="seconds"),
                "method": self.command,
                "path": path,
                "model": model,
                "status": status,
                "prompt_tokens": usage.get("prompt_tokens", 0),
                "completion_tokens": usage.get("completion_tokens", 0),
                "duration_ms": round((time.monotonic() - started) * 1000),
            })

        # -- routes --------------------------------------------------
        def do_GET(self):
            started = time.monotonic()
            path = urlsplit(self.path).path.rstrip("/") or "/"
            status, model = 200, ""
            try:
                if path in ("/", "/health"):
                    self._send_json(200, {"status": "ok",
                                          "service": "Local AI Agent",
                                          "base_url": server.base_url})
                    return
                self._check_auth()
                if path == "/v1/models":
                    self._send_json(200, {
                        "object": "list",
                        "data": [_public_model(e) for e in server.models()],
                    })
                elif path.startswith("/v1/models/"):
                    entry = server.resolve_model(
                        unquote(path[len("/v1/models/"):]))
                    model = entry["id"]
                    self._send_json(200, _public_model(entry))
                else:
                    raise ApiError(404, f"找不到路徑 {path}。",
                                   code="not_found")
            except ApiError as error:
                status = error.status
                self._send_error(error)
            finally:
                self._log(started, path, status, model)

        def do_POST(self):
            started = time.monotonic()
            path = urlsplit(self.path).path.rstrip("/") or "/"
            status, model, usage = 200, "", None
            try:
                self._check_auth()
                if path not in ("/v1/chat/completions", "/v1/completions"):
                    raise ApiError(404, f"找不到路徑 {path}。",
                                   code="not_found")
                payload = self._read_payload()
                entry = server.resolve_model(payload.get("model"))
                model = entry["id"]
                if path == "/v1/chat/completions":
                    usage = self._chat(entry, payload)
                else:
                    usage = self._completion(entry, payload)
            except ApiError as error:
                status = error.status
                try:
                    if getattr(self, "_streaming", False):
                        # Headers are already SSE; report in-band.
                        self._sse(error.payload())
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                    else:
                        self._send_error(error)
                except (BrokenPipeError, ConnectionResetError):
                    pass
            except (BrokenPipeError, ConnectionResetError):
                status = 499  # client went away mid-stream
            finally:
                self._log(started, path, status, model, usage)

        def do_PUT(self):
            self._method_not_allowed()

        def do_DELETE(self):
            self._method_not_allowed()

        def do_PATCH(self):
            self._method_not_allowed()

        def _method_not_allowed(self):
            started = time.monotonic()
            path = urlsplit(self.path).path.rstrip("/") or "/"
            self._send_error(ApiError(
                405, f"{self.command} 不支援此路徑。", code="method_not_allowed"))
            self._log(started, path, 405)

        # -- completions ---------------------------------------------
        def _stream_headers(self) -> None:
            self._streaming = True
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

        def _sse(self, payload: dict) -> None:
            self.wfile.write(b"data: " + json.dumps(
                payload, ensure_ascii=False).encode("utf-8") + b"\n\n")
            self.wfile.flush()

        def _chat(self, entry: dict, payload: dict) -> dict:
            messages = parse_messages(payload)
            created = int(time.time())
            completion_id = "chatcmpl-" + secrets.token_hex(12)
            base = {"id": completion_id, "object": "chat.completion.chunk",
                    "created": created, "model": entry["id"]}
            if payload.get("stream"):
                include_usage = bool(
                    (payload.get("stream_options") or {})
                    .get("include_usage"))
                self._stream_headers()
                self._sse({**base, "choices": [{
                    "index": 0, "delta": {"role": "assistant", "content": ""},
                    "finish_reason": None}]})
                result = server.generate(
                    entry, messages, payload,
                    on_token=lambda chunk: self._sse({**base, "choices": [{
                        "index": 0, "delta": {"content": chunk},
                        "finish_reason": None}]}))
                self._sse({**base, "choices": [{
                    "index": 0, "delta": {},
                    "finish_reason": result["finish_reason"]}]})
                if include_usage:
                    self._sse({**base, "choices": [],
                               "usage": _usage_payload(result["usage"])})
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return result["usage"]
            result = server.generate(entry, messages, payload)
            self._send_json(200, {
                "id": completion_id, "object": "chat.completion",
                "created": created, "model": entry["id"],
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant",
                                "content": result["text"]},
                    "finish_reason": result["finish_reason"],
                }],
                "usage": _usage_payload(result["usage"]),
            })
            return result["usage"]

        def _completion(self, entry: dict, payload: dict) -> dict:
            prompt = payload.get("prompt")
            if isinstance(prompt, list):
                prompts = [str(p) for p in prompt]
            elif isinstance(prompt, str):
                prompts = [prompt]
            else:
                raise ApiError(400, "缺少 prompt：請提供要續寫的文字。",
                               param="prompt")
            if not prompts or not any(p.strip() for p in prompts):
                raise ApiError(400, "prompt 不可為空。", param="prompt")
            created = int(time.time())
            completion_id = "cmpl-" + secrets.token_hex(12)
            base = {"id": completion_id, "object": "text_completion",
                    "created": created, "model": entry["id"]}
            echo = payload.get("echo") is True
            total_usage = {"prompt_tokens": 0, "completion_tokens": 0}

            def run_one(text: str, on_token=None) -> dict:
                messages = [{"role": "user", "content": text}]
                result = server.generate(entry, messages, payload, on_token)
                total_usage["prompt_tokens"] += \
                    result["usage"]["prompt_tokens"]
                total_usage["completion_tokens"] += \
                    result["usage"]["completion_tokens"]
                if echo:
                    result = {**result, "text": text + result["text"]}
                return result

            if payload.get("stream"):
                if len(prompts) > 1:
                    raise ApiError(400, "串流模式僅支援單一 prompt。",
                                   param="prompt",
                                   code="unsupported_parameter")
                self._stream_headers()
                if echo:
                    self._sse({**base, "choices": [{
                        "index": 0, "text": prompts[0],
                        "finish_reason": None}]})
                result = run_one(prompts[0], on_token=lambda chunk:
                                 self._sse({**base, "choices": [{
                                     "index": 0, "text": chunk,
                                     "finish_reason": None}]}))
                self._sse({**base, "choices": [{
                    "index": 0, "text": "",
                    "finish_reason": result["finish_reason"]}]})
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return total_usage
            choices = []
            for index, text in enumerate(prompts):
                result = run_one(text)
                choices.append({"index": index, "text": result["text"],
                                "finish_reason": result["finish_reason"]})
            self._send_json(200, {**base, "choices": choices,
                                  "usage": _usage_payload(total_usage)})
            return total_usage

    return Handler
