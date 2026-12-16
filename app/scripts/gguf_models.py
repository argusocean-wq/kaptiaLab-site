"""GGUF model files for LAA's own inference engine.

Models are GGUF files downloaded on demand from Hugging Face with
progress and resume, then run by ``laa_engine`` -- LAA's only local
GGUF engine.  No external inference program is downloaded or managed.
Ollama remains an optional backend for models the user already has
there; architectures the LAA engine does not support are reported
explicitly instead of being silently routed elsewhere.
"""
from __future__ import annotations

import os
import re
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

try:
    from model_catalog import gguf_download_spec
except ImportError:  # package import (scripts.gguf_models)
    from scripts.model_catalog import gguf_download_spec

ROOT = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "Kaptia"
MODELS_DIR = ROOT / "models"


class ModelUnavailable(RuntimeError):
    """Model file could not be prepared; caller reports/falls back."""


class GenerationCancelled(RuntimeError):
    """User pressed stop; not an error."""


_cancel_event = threading.Event()


def request_cancel() -> None:
    _cancel_event.set()


def clear_cancel() -> None:
    _cancel_event.clear()


def cancel_requested() -> bool:
    return _cancel_event.is_set()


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
        raise ModelUnavailable(f"{label}下載不完整，請再試一次。")
    part.replace(target)
    return target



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
        raise ModelUnavailable("找不到所選的本地模型檔案。")
    spec = gguf_download_spec(model_id, quantization)
    if not spec:
        raise ModelUnavailable("此模型沒有 GGUF 版本，將使用其他運行方式。")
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
                          ensure_model_fn: Callable | None = None) -> dict[str, Any]:
    """Ensure the model file is ready for the LAA engine.  Never raises."""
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
                "reason": f"模型準備失敗：{exc}"}




_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def strip_think(text: str) -> str:
    """Remove reasoning blocks so they never bury the actual answer."""
    cleaned = _THINK_RE.sub("", text)
    if "<think>" in cleaned:  # unclosed think block: drop the tail
        cleaned = cleaned.split("<think>", 1)[0]
    return cleaned.strip()
