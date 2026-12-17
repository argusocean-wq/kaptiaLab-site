"""Ollama-first local model runtime.

The user experience mirrors Ollama itself: pick a model, it downloads
(GGUF), and chat just works -- GPU when available, CPU otherwise.  No
CUDA/PyTorch/Python environment is required from the user.  When Ollama
is missing it is installed automatically via winget (Windows) and the
server is started headlessly; failures are reported as short human
status, never as a raw RuntimeError wall.  The Transformers/PyTorch path
remains only as a fallback for unmapped custom models.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

try:
    from no_window import no_window_kwargs
    from model_catalog import ollama_default_name, ollama_model_name
    from kaptia_identity import SYSTEM_PROMPT
except ImportError:  # package import (scripts.ollama_runtime)
    from scripts.no_window import no_window_kwargs
    from scripts.model_catalog import ollama_default_name, ollama_model_name
    from scripts.kaptia_identity import SYSTEM_PROMPT

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "127.0.0.1:11434").strip()
if "://" not in OLLAMA_HOST:
    OLLAMA_HOST = "http://" + OLLAMA_HOST
OLLAMA_PACKAGE_ID = "Ollama.Ollama"
INSTALL_TIMEOUT_SECONDS = 900
SERVER_WAIT_SECONDS = 60


class OllamaUnavailable(RuntimeError):
    """Ollama could not be reached/installed; caller falls back."""


def _request(path: str, payload: dict | None = None, timeout: float = 10,
             opener: Callable | None = None):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = urllib.request.Request(
        OLLAMA_HOST.rstrip("/") + path, data=data, method="POST" if data else "GET",
        headers={"Content-Type": "application/json"})
    return (opener or urllib.request.urlopen)(request, timeout=timeout)


def probe_ollama(opener: Callable | None = None) -> dict[str, Any] | None:
    """Return {"version": ...} when the local Ollama server answers."""
    try:
        with _request("/api/version", timeout=3, opener=opener) as response:
            data = json.loads(response.read().decode("utf-8", "replace"))
        return {"version": str(data.get("version") or "Ollama")}
    except Exception:
        return None


def find_ollama_executable(which: Callable | None = None) -> str | None:
    executable = (which or shutil.which)("ollama")
    if executable:
        return str(executable)
    if os.name == "nt":
        for root in (os.environ.get("LOCALAPPDATA", ""),
                     os.environ.get("ProgramFiles", "")):
            if root:
                candidate = Path(root) / "Programs" / "Ollama" / "ollama.exe"
                if candidate.is_file():
                    return str(candidate)
                candidate = Path(root) / "Ollama" / "ollama.exe"
                if candidate.is_file():
                    return str(candidate)
    return None


def ollama_install_command(winget_executable: str | Path) -> list[str]:
    return [str(winget_executable), "install", "--id", OLLAMA_PACKAGE_ID,
            "--exact", "--source", "winget", "--silent",
            "--accept-package-agreements", "--accept-source-agreements",
            "--disable-interactivity"]


def _wait_for_server(probe: Callable, wait_seconds: float,
                     sleeper: Callable) -> dict[str, Any] | None:
    deadline = time.monotonic() + wait_seconds
    while True:
        info = probe()
        if info:
            return info
        if time.monotonic() >= deadline:
            return None
        sleeper(1.0)


def ensure_ollama(status: Callable[[str], None] | None = None, *,
                  probe: Callable | None = None, which: Callable | None = None,
                  runner: Callable | None = None, popen: Callable | None = None,
                  sleeper: Callable = time.sleep,
                  wait_seconds: float = SERVER_WAIT_SECONDS) -> dict[str, Any]:
    """Make sure the Ollama server is reachable, installing it if needed.

    Returns {"ok", "status", "version"?/"reason"?}; never raises.
    """
    say = status or (lambda _text: None)
    probe_fn = probe or probe_ollama
    info = probe_fn()
    if info:
        return {"ok": True, "status": "already-running", **info}
    executable = find_ollama_executable(which)
    if not executable:
        winget = (which or shutil.which)("winget")
        if not winget:
            return {"ok": False, "status": "skipped",
                    "reason": "找不到 winget，無法自動安裝 Ollama。"}
        say("正在安裝模型運行環境（Ollama）…")
        run = runner or subprocess.run
        try:
            result = run(ollama_install_command(winget), capture_output=True,
                         text=True, encoding="utf-8", errors="replace",
                         timeout=INSTALL_TIMEOUT_SECONDS, check=False,
                         **no_window_kwargs())
        except subprocess.TimeoutExpired:
            return {"ok": False, "status": "failed",
                    "reason": "Ollama 安裝逾時。"}
        except OSError as exc:
            return {"ok": False, "status": "failed", "reason": str(exc)}
        if result.returncode not in (0, 3010):
            return {"ok": False, "status": "failed",
                    "reason": f"Ollama 安裝失敗（exit code {result.returncode}）。"}
        executable = find_ollama_executable(which)
        info = _wait_for_server(probe_fn, wait_seconds, sleeper)
        if info:
            return {"ok": True, "status": "installed", **info}
        if not executable:
            return {"ok": False, "status": "installed-pending-restart",
                    "reason": "Ollama 已安裝，重新啟動 Local AI Agent 後生效。"}
    say("正在啟動模型運行環境…")
    try:
        (popen or subprocess.Popen)(
            [executable, "serve"], stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL,
            **no_window_kwargs())
    except OSError as exc:
        return {"ok": False, "status": "failed", "reason": str(exc)}
    info = _wait_for_server(probe_fn, wait_seconds, sleeper)
    if info:
        return {"ok": True, "status": "started", **info}
    return {"ok": False, "status": "failed",
            "reason": "Ollama 服務啟動後仍無法連線。"}


def list_local_models(opener: Callable | None = None) -> dict[str, Any]:
    """Locally downloaded models; distinguishes offline from none installed."""
    try:
        with _request("/api/tags", timeout=5, opener=opener) as response:
            data = json.loads(response.read().decode("utf-8", "replace"))
        names = [str(item.get("name") or "") for item in data.get("models", [])]
        return {"online": True, "models": [name for name in names if name]}
    except Exception:
        return {"online": False, "models": []}


def installed_models(opener: Callable | None = None) -> list[str]:
    return list_local_models(opener)["models"]


def pull_model(name: str, status: Callable[[str], None] | None = None, *,
               opener: Callable | None = None) -> None:
    """Download a model via the Ollama API, reporting progress percent."""
    say = status or (lambda _text: None)
    say(f"正在下載模型 {name}…")
    last_percent = -1
    with _request("/api/pull", {"name": name, "stream": True},
                  timeout=3600, opener=opener) as response:
        for raw in response:
            line = raw.decode("utf-8", "replace").strip() if isinstance(raw, bytes) else str(raw).strip()
            if not line:
                continue
            event = json.loads(line)
            if event.get("error"):
                raise OllamaUnavailable(str(event["error"]))
            total, completed = event.get("total"), event.get("completed")
            if total and completed is not None:
                percent = int(completed * 100 / total)
                if percent != last_percent:
                    last_percent = percent
                    say(f"正在下載模型… {percent}%")
    say("模型下載完成。")


def prepare_model(model_id: str, quantization: str = "4bit",
                  status: Callable[[str], None] | None = None, *,
                  ensure: Callable | None = None,
                  pull: Callable | None = None,
                  installed: Callable | None = None) -> dict[str, Any]:
    """Ensure Ollama + the selected model are ready.  Never raises.

    Falls back to the catalog entry's default (Q4) tag when the requested
    quant tag does not exist, and reports the actual model name used.
    """
    say = status or (lambda _text: None)
    name = ollama_model_name(model_id, quantization)
    if not name:
        return {"ok": False, "status": "unmapped",
                "reason": "此模型沒有 Ollama 版本，將使用備援運行方式。"}
    ready = (ensure or (lambda: ensure_ollama(say)))()
    if not ready.get("ok"):
        return {"ok": False, "status": ready.get("status", "failed"),
                "reason": ready.get("reason", "Ollama 未就緒。")}
    pull_fn = pull or (lambda target: pull_model(target, say))
    have = (installed or installed_models)()
    candidates = [name]
    default = ollama_default_name(model_id)
    if default and default != name:
        candidates.append(default)
    last_error: Exception | None = None
    for candidate in candidates:
        if candidate in have or f"{candidate}:latest" in have:
            say("模型已就緒。")
            return {"ok": True, "status": "ready", "ollama_name": candidate,
                    "backend": "ollama"}
        try:
            pull_fn(candidate)
            say("模型已就緒。")
            return {"ok": True, "status": "ready", "ollama_name": candidate,
                    "backend": "ollama",
                    **({"note": "所選量化版本不存在，已改用預設版本。"}
                       if candidate != name else {})}
        except Exception as exc:  # try the default tag before giving up
            last_error = exc
    return {"ok": False, "status": "pull-failed",
            "reason": f"模型下載失敗：{last_error}"}


def ollama_options(params: dict | None, max_new_tokens: int,
                   temperature: float | None) -> dict[str, Any]:
    """Map panel parameters to Ollama options (supported ones only).

    Chat-template override and disk-bound mode are LAA-engine features;
    Ollama manages its own template and memory, so they are not faked
    here -- the UI labels them as such.
    """
    panel = params if isinstance(params, dict) else {}
    if temperature is None:
        temperature = panel.get("temperature")
        temperature = 0.35 if temperature is None else temperature
    options: dict[str, Any] = {
        "num_predict": max(1, min(int(max_new_tokens), 32768)),
        "num_ctx": int(panel.get("context_length") or 4096),
        "temperature": max(0.0, min(float(temperature), 2.0)),
        "top_p": float(panel.get("top_p", 0.95)),
        "top_k": int(panel.get("top_k", 40)),
        "repeat_penalty": float(panel.get("repeat_penalty", 1.1)),
    }
    if panel.get("threads"):
        options["num_thread"] = int(panel["threads"])
    if panel.get("seed") is not None:
        options["seed"] = int(panel["seed"])
    return options


def load_ollama_model(ollama_name: str, params: dict | None = None, *,
                      opener: Callable | None = None) -> dict[str, Any]:
    """Ask Ollama to load the model into memory (empty generate)."""
    payload = {"model": ollama_name, "keep_alive": "30m",
               "options": ollama_options(params, 1, 0.0)}
    try:
        with _request("/api/generate", payload, timeout=1800,
                      opener=opener) as response:
            json.loads(response.read().decode("utf-8", "replace") or "{}")
        return {"ok": True, "status": "loaded", "backend": "ollama"}
    except Exception as exc:
        return {"ok": False, "status": "failed",
                "reason": f"Ollama 載入失敗：{exc}"}


def unload_ollama_model(ollama_name: str, *,
                        opener: Callable | None = None) -> dict[str, Any]:
    """Ask Ollama to unload the model (keep_alive=0)."""
    payload = {"model": ollama_name, "keep_alive": 0}
    try:
        with _request("/api/generate", payload, timeout=120,
                      opener=opener) as response:
            response.read()
        return {"ok": True, "status": "unloaded", "backend": "ollama"}
    except Exception as exc:
        return {"ok": False, "status": "failed",
                "reason": f"Ollama 卸載失敗：{exc}"}


def build_ollama_generator(ollama_name: str, *,
                           opener: Callable | None = None,
                           params: Any = None) -> Callable:
    """Return generate(messages, max_new_tokens, temperature) via /api/chat.

    ``params`` is a normalized parameter dict or a callable returning
    one, read fresh per generation.  Explicit call arguments win.
    """
    def _params() -> dict:
        value = params() if callable(params) else params
        return value if isinstance(value, dict) else {}

    def generate(messages, max_new_tokens=512, temperature=None, on_stats=None,
                 on_token=None, seed=None):
        panel = _params()
        if seed is not None:
            panel = {**panel, "seed": seed}
        system = panel.get("system_prompt") or SYSTEM_PROMPT
        prepared = [{"role": "system", "content": system}]
        prepared.extend(
            {"role": str(message.get("role", "user")),
             "content": str(message.get("content", ""))}
            for message in list(messages)[-8:]
            if isinstance(message, dict)
            and message.get("role") in {"user", "assistant"})
        payload = {
            "model": ollama_name,
            "messages": prepared,
            "stream": True,
            # Keep the model resident so follow-up turns do not pay the
            # reload cost again; fast replies stay short by token budget.
            "keep_alive": "30m",
            "options": ollama_options(panel, max_new_tokens, temperature),
        }
        parts: list[str] = []
        token_count = 0
        first_token_at = None
        with _request("/api/chat", payload, timeout=1800, opener=opener) as response:
            for raw in response:
                line = raw.decode("utf-8", "replace").strip() if isinstance(raw, bytes) else str(raw).strip()
                if not line:
                    continue
                event = json.loads(line)
                if event.get("error"):
                    raise OllamaUnavailable(str(event["error"]))
                content = (event.get("message") or {}).get("content") or ""
                if content:
                    token_count += 1
                    now = time.monotonic()
                    if first_token_at is None:
                        first_token_at = now
                    if on_stats is not None:
                        elapsed = now - first_token_at
                        rate = (token_count - 1) / elapsed if elapsed > 0 else 0.0
                        try:
                            on_stats(token_count, rate)
                        except Exception:
                            pass
                    parts.append(content)
                    if on_token is not None:
                        try:
                            on_token(content)
                        except Exception:
                            pass  # display callback must not break chat
        answer = "".join(parts).strip()
        if not answer:
            raise OllamaUnavailable("模型沒有產生可用文字。")
        return answer
    return generate


def friendly_status(exc: BaseException) -> str:
    """Short human status for chat; raw detail belongs in the log only."""
    text = str(exc)
    if "尚未選擇" in text or "未選擇模型" in text:
        return "尚未選擇模型。請到「設定 → 本機模型」選一個模型即可開始。"
    if isinstance(exc, OllamaUnavailable):
        return "模型運行環境暫時無法使用，已自動嘗試備援方式；請稍後再試一次。"
    return "模型暫時無法回應，已自動嘗試備援方式；請稍後再試一次。"
