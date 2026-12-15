"""Model download + optional llama.cpp fallback runtime.

Local AI Agent's own engine (``laa_engine``) is the default backend and
needs no external program.  This module downloads GGUF model files on
demand from Hugging Face (progress + resume) and keeps the pinned
llama.cpp build as a labelled fallback for architectures/quant types
the LAA engine does not support yet; it is downloaded only if that
fallback is actually needed.  Ollama remains another optional backend.

llama.cpp is MIT-licensed (ggml-org/llama.cpp); it is invoked as an
external program, not linked or redistributed in this repository.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Callable

try:
    from no_window import no_window_kwargs
    from model_catalog import gguf_download_spec
    from kaptia_identity import SYSTEM_PROMPT
except ImportError:  # package import (scripts.llama_runtime)
    from scripts.no_window import no_window_kwargs
    from scripts.model_catalog import gguf_download_spec
    from scripts.kaptia_identity import SYSTEM_PROMPT

# Pinned official llama.cpp release (verified 2026-12-13 via GitHub API).
LLAMA_CPP_VERSION = "b12977"
LLAMA_CPP_ASSET = f"llama-{LLAMA_CPP_VERSION}-bin-win-cpu-x64.zip"
LLAMA_CPP_URL = (
    "https://github.com/ggml-org/llama.cpp/releases/download/"
    f"{LLAMA_CPP_VERSION}/{LLAMA_CPP_ASSET}"
)
LLAMA_CPP_SHA256 = "1c61e1b217253870cd32b1f8b066c8d9873776b30a3f26720f33468361dd78f8"

ROOT = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "Kaptia"
ENGINE_DIR = ROOT / "runtime" / "llama.cpp"
MODELS_DIR = ROOT / "models"

# Generation guardrails so reasoning models cannot spin forever.
FIRST_TOKEN_TIMEOUT_SECONDS = 180   # model load + first token on CPU
IDLE_TOKEN_TIMEOUT_SECONDS = 60     # max gap between streamed tokens
MAX_THINK_CHARS = 6000              # reasoning is folded/stripped past this


class LlamaUnavailable(RuntimeError):
    """Built-in engine/model could not be prepared; caller falls back."""


class GenerationCancelled(RuntimeError):
    """User pressed stop; not an error."""


_cancel_event = threading.Event()


def request_cancel() -> None:
    _cancel_event.set()


def clear_cancel() -> None:
    _cancel_event.clear()


def cancel_requested() -> bool:
    return _cancel_event.is_set()


def engine_executable(engine_dir: Path | None = None) -> Path | None:
    """Locate llama-server(.exe) in the install dir or a bundled copy."""
    candidates = []
    if engine_dir is not None:
        candidates.append(Path(engine_dir))
    candidates.append(ENGINE_DIR)
    # Bundled layout if a future build ships the engine inside app/.
    candidates.append(Path(__file__).resolve().parent.parent / "runtime" / "llama.cpp")
    for base in candidates:
        for name in ("llama-server.exe", "llama-server"):
            exe = base / name
            if exe.is_file():
                return exe
        if base.is_dir():
            for exe in base.rglob("llama-server.exe"):
                return exe
    return None


def _download(url: str, target: Path, status: Callable[[str], None],
              label: str, *, opener: Callable | None = None,
              resume: bool = True) -> Path:
    """Download with progress + .part resume; returns the finished file."""
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(target.suffix + ".part")
    existing = part.stat().st_size if resume and part.is_file() else 0
    headers = {"User-Agent": "Local-AI-Agent"}
    if existing:
        headers["Range"] = f"bytes={existing}-"
    request = urllib.request.Request(url, headers=headers)
    open_fn = opener or urllib.request.urlopen
    try:
        response = open_fn(request, timeout=60)
    except urllib.error.HTTPError as exc:
        if exc.code == 416 and existing:  # already complete
            part.replace(target)
            return target
        raise
    with response:
        status_code = getattr(response, "status", 200)
        if existing and status_code != 206:
            existing = 0  # server ignored Range; start over
        total = None
        length = response.headers.get("Content-Length") if hasattr(response, "headers") else None
        if length:
            total = int(length) + existing
        done = existing
        last_percent = -1
        with part.open("ab" if existing else "wb") as fh:
            while True:
                if cancel_requested():
                    raise GenerationCancelled("已停止下載。")
                chunk = response.read(1024 * 256)
                if not chunk:
                    break
                fh.write(chunk)
                done += len(chunk)
                if total:
                    percent = int(done * 100 / total)
                    if percent != last_percent:
                        last_percent = percent
                        status(f"正在下載{label}… {percent}%")
    if total and part.stat().st_size != total:
        raise LlamaUnavailable(f"{label}下載不完整，請再試一次。")
    part.replace(target)
    return target


def verify_sha256(path: Path, expected: str) -> bool:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest() == expected.lower()


def _safe_extract(zip_path: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    root = dest.resolve()
    with zipfile.ZipFile(zip_path) as archive:
        for member in archive.infolist():
            target = (dest / member.filename).resolve()
            if root != target and root not in target.parents:
                raise LlamaUnavailable("引擎封存含有不安全的路徑，已停止。")
        archive.extractall(dest)


def ensure_engine(status: Callable[[str], None] | None = None, *,
                  engine_dir: Path | None = None,
                  downloader: Callable | None = None) -> Path:
    """Download + verify + extract the pinned llama.cpp build if needed."""
    say = status or (lambda _text: None)
    exe = engine_executable(engine_dir)
    if exe:
        return exe
    dest = Path(engine_dir) if engine_dir is not None else ENGINE_DIR
    say("正在下載內建模型引擎…")
    zip_path = dest.parent / LLAMA_CPP_ASSET
    fetch = downloader or (lambda url, target: _download(url, target, say, "模型引擎"))
    fetch(LLAMA_CPP_URL, zip_path)
    if not verify_sha256(zip_path, LLAMA_CPP_SHA256):
        zip_path.unlink(missing_ok=True)
        raise LlamaUnavailable("模型引擎下載驗證失敗，請再試一次。")
    _safe_extract(zip_path, dest)
    zip_path.unlink(missing_ok=True)
    exe = engine_executable(dest)
    if not exe:
        raise LlamaUnavailable("模型引擎解壓後找不到 llama-server。")
    say("模型引擎已就緒。")
    return exe


def model_file_path(filename: str, models_dir: Path | None = None) -> Path:
    return (Path(models_dir) if models_dir is not None else MODELS_DIR) / filename


def list_builtin_models(models_dir: Path | None = None) -> list[str]:
    base = Path(models_dir) if models_dir is not None else MODELS_DIR
    if not base.is_dir():
        return []
    return sorted(p.name for p in base.glob("*.gguf") if p.is_file())


def ensure_model_file(model_id: str, quantization: str = "4bit",
                      status: Callable[[str], None] | None = None, *,
                      models_dir: Path | None = None,
                      downloader: Callable | None = None) -> Path:
    """Download the catalog model's GGUF file if not already present."""
    say = status or (lambda _text: None)
    # A locally downloaded GGUF selected directly from the picker.
    if str(model_id).startswith("builtin:"):
        path = model_file_path(str(model_id)[len("builtin:"):], models_dir)
        if path.is_file():
            return path
        raise LlamaUnavailable("找不到所選的本地模型檔案。")
    spec = gguf_download_spec(model_id, quantization)
    if not spec:
        raise LlamaUnavailable("此模型沒有內建引擎版本，將使用其他運行方式。")
    path = model_file_path(spec["filename"], models_dir)
    if path.is_file() and path.stat().st_size > 10 * 1024 * 1024:
        return path
    say(f"正在下載模型 {spec['filename']}…")
    fetch = downloader or (lambda url, target: _download(url, target, say, "模型"))
    try:
        fetch(spec["url"], path)
    except GenerationCancelled:
        raise
    except Exception:
        # Quant file may not exist (e.g. F16); fall back to Q4_K_M.
        if quantization != "4bit":
            fallback = gguf_download_spec(model_id, "4bit")
            if fallback and fallback["filename"] != spec["filename"]:
                say("所選量化版本不存在，改用 4-bit 版本下載…")
                path = model_file_path(fallback["filename"], models_dir)
                if not (path.is_file() and path.stat().st_size > 10 * 1024 * 1024):
                    fetch(fallback["url"], path)
                return path
        raise
    say("模型下載完成。")
    return path


def prepare_builtin_model(model_id: str, quantization: str = "4bit",
                          status: Callable[[str], None] | None = None, *,
                          ensure_engine_fn: Callable | None = None,
                          ensure_model_fn: Callable | None = None) -> dict[str, Any]:
    """Ensure the model file is ready.  Never raises.

    The LAA engine is built in, so no engine download happens here;
    ``ensure_engine_fn`` is accepted for compatibility and unused.
    """
    say = status or (lambda _text: None)
    try:
        path = (ensure_model_fn or
                (lambda: ensure_model_file(model_id, quantization, say)))()
        say("模型已就緒。")
        return {"ok": True, "status": "ready", "backend": "laa-engine",
                "model_path": str(path)}
    except GenerationCancelled:
        return {"ok": False, "status": "cancelled", "reason": "已停止。"}
    except Exception as exc:
        return {"ok": False, "status": "failed",
                "reason": f"內建引擎準備失敗：{exc}"}


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class LlamaServer:
    """One managed llama-server subprocess for one model file."""

    def __init__(self, model_path: str | Path, *,
                 popen: Callable | None = None,
                 opener: Callable | None = None,
                 executable: Path | None = None):
        self.model_path = Path(model_path)
        self._popen = popen or subprocess.Popen
        self._opener = opener or urllib.request.urlopen
        self._executable = executable
        self.process = None
        self.port: int | None = None

    def command(self, port: int) -> list[str]:
        exe = self._executable or engine_executable()
        if not exe:
            raise LlamaUnavailable("找不到內建模型引擎。")
        return [str(exe), "-m", str(self.model_path),
                "--host", "127.0.0.1", "--port", str(port),
                "--ctx-size", "4096", "--n-gpu-layers", "0",
                "--parallel", "1", "--no-webui"]

    def start(self, wait_seconds: float = 300) -> str:
        if self.process is not None and self.process.poll() is None and self.port:
            return f"http://127.0.0.1:{self.port}"
        self.port = _free_port()
        self.process = self._popen(
            self.command(self.port), stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL,
            **no_window_kwargs())
        deadline = time.monotonic() + wait_seconds
        while time.monotonic() < deadline:
            if cancel_requested():
                self.stop()
                raise GenerationCancelled("已停止載入模型。")
            if self.process.poll() is not None:
                raise LlamaUnavailable("模型引擎啟動失敗，模型檔案可能不完整。")
            try:
                with self._opener(
                        f"http://127.0.0.1:{self.port}/health", timeout=2) as resp:
                    if resp.status == 200:
                        return f"http://127.0.0.1:{self.port}"
            except Exception:
                time.sleep(0.5)
        self.stop()
        raise LlamaUnavailable("模型載入逾時，請再試一次或換較小的模型。")

    def stop(self) -> None:
        if self.process is not None:
            try:
                self.process.terminate()
            except Exception:
                pass
            self.process = None


_server: LlamaServer | None = None
_server_lock = threading.Lock()


def _server_for(model_path: str | Path) -> LlamaServer:
    global _server
    with _server_lock:
        if _server is None or _server.model_path != Path(model_path):
            if _server is not None:
                _server.stop()
            _server = LlamaServer(model_path)
        return _server


_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def strip_think(text: str) -> str:
    """Remove reasoning blocks so they never bury the actual answer."""
    cleaned = _THINK_RE.sub("", text)
    if "<think>" in cleaned:  # unclosed think block: drop the tail
        cleaned = cleaned.split("<think>", 1)[0]
    return cleaned.strip()


def build_llama_generator(model_path: str | Path, *,
                          server: LlamaServer | None = None,
                          opener: Callable | None = None) -> Callable:
    """generate(messages, max_new_tokens, temperature, on_token) via SSE."""
    srv = server or _server_for(model_path)
    open_fn = opener or urllib.request.urlopen

    def generate(messages, max_new_tokens=512, temperature=0.35, on_token=None,
                 on_stats=None):
        clear_cancel()
        base = srv.start()
        prepared = [{"role": "system", "content": SYSTEM_PROMPT}]
        prepared.extend(
            {"role": str(m.get("role", "user")),
             "content": str(m.get("content", ""))}
            for m in list(messages)[-8:]
            if isinstance(m, dict) and m.get("role") in {"user", "assistant"})
        payload = {
            "messages": prepared,
            "stream": True,
            "max_tokens": max(1, min(int(max_new_tokens), 2048)),
            "temperature": max(0.0, min(float(temperature), 1.2)),
            "repeat_penalty": 1.1,
            # Cap reasoning so thinking models answer instead of spinning.
            "reasoning_budget": 512,
        }
        request = urllib.request.Request(
            base + "/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"), method="POST",
            headers={"Content-Type": "application/json"})
        parts: list[str] = []
        token_count = 0
        first_token_at = None
        sent_visible = 0
        think_chars = 0
        last_token_at = time.monotonic()
        started = last_token_at
        with open_fn(request, timeout=FIRST_TOKEN_TIMEOUT_SECONDS) as response:
            for raw in response:
                if cancel_requested():
                    raise GenerationCancelled("已停止生成。")
                now = time.monotonic()
                if parts and now - last_token_at > IDLE_TOKEN_TIMEOUT_SECONDS:
                    raise LlamaUnavailable("模型回應中斷，請再試一次。")
                if not parts and now - started > FIRST_TOKEN_TIMEOUT_SECONDS:
                    raise LlamaUnavailable("模型思考逾時，請再試一次或換較小的模型。")
                line = raw.decode("utf-8", "replace").strip() \
                    if isinstance(raw, bytes) else str(raw).strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    event = json.loads(data)
                except ValueError:
                    continue
                delta = ((event.get("choices") or [{}])[0].get("delta") or {})
                reasoning = delta.get("reasoning_content") or ""
                content = delta.get("content") or ""
                if reasoning or content:
                    token_count += 1
                    if first_token_at is None:
                        first_token_at = now
                    if on_stats is not None:
                        elapsed = now - first_token_at
                        rate = (token_count - 1) / elapsed if elapsed > 0 else 0.0
                        try:
                            on_stats(token_count, rate)
                        except Exception:
                            pass
                if reasoning:
                    think_chars += len(reasoning)
                    last_token_at = now
                    continue  # folded away; answer follows
                if content:
                    last_token_at = now
                    parts.append(content)
                    if on_token is not None:
                        visible = strip_think("".join(parts))
                        if len(visible) > sent_visible:
                            chunk = visible[sent_visible:]
                            sent_visible = len(visible)
                            try:
                                on_token(chunk)
                            except Exception:
                                pass
        answer = strip_think("".join(parts))
        if not answer:
            raise LlamaUnavailable("模型沒有產生可用文字，請再試一次。")
        return answer

    return generate
