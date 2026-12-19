"""Hugging Face GGUF exploration: search, file listing, local management.

Search and file listing use only the public HF API over HTTPS on
huggingface.co (redirects validated to stay there).  Downloads reuse
``gguf_models._download`` (progress / Range resume / cancel) with disk
space, size and SHA-256 verification when HF provides them.  Every
result carries a source label (官方 / 非官方 / 去限制) so community
uploads are never mistaken for official releases, plus an architecture
hint: the LAA engine supports llama / qwen2 / qwen3 (+MoE) / gemma*
/ phi3 / starcoder2 / stablelm / olmo* / granite / internlm2 / minicpm;
anything else is
labelled unsupported with Ollama as the optional route.
"""
from __future__ import annotations

import json
import re
import shutil
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable

try:  # package import first so exception identity matches scripts.* users
    from scripts.gguf_models import MODELS_DIR, ModelUnavailable, _download, GenerationCancelled
    from scripts.model_catalog import (developer_of, format_context,
                                       format_downloads, model_icon)
except ImportError:
    from gguf_models import MODELS_DIR, ModelUnavailable, _download, GenerationCancelled
    from model_catalog import (developer_of, format_context,
                                   format_downloads, model_icon)

HF_HOST = "huggingface.co"
API_BASE = "https://huggingface.co/api/models"
TIMEOUT_SECONDS = 15
SUPPORTED_ARCHITECTURES = (
    "llama", "qwen2", "qwen3", "qwen2moe", "qwen3moe", "gemma",
    "gemma2", "gemma3", "phi3", "starcoder2", "stablelm", "olmo",
    "olmo2", "granite", "internlm2", "minicpm",
)
# Authors treated as official publishers for source labelling.
OFFICIAL_AUTHORS = {
    "Qwen", "mistralai", "meta-llama", "google", "microsoft",
    "deepseek-ai", "NousResearch", "openai", "ibm-granite", "HuggingFaceTB",
}
_UNCENSORED_HINTS = ("abliterated", "uncensored", "dolphin", "unrestricted",
                     "low-refusal", "de-censored", "decensored")
_REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
_QUANT_RE = re.compile(
    r"(?<![A-Za-z0-9])(IQ[1-4]_(?:XXS|XS|S|M|NL)|Q[2-8]_(?:K(?:_[SML])?|0|1)|"
    r"F16|F32|BF16|MXFP4)(?![A-Za-z0-9])", re.IGNORECASE)
_ARCH_HINTS = (
    ("qwen3", ("qwen3", "qwen-3")),
    ("qwen2", ("qwen2", "qwen-2", "qwq")),
    ("llama", ("llama", "mistral", "mixtral", "dolphin", "hermes", "vicuna")),
    ("gemma3", ("gemma-3", "gemma3")),
    ("gemma2", ("gemma-2", "gemma2")),
    ("gemma", ("gemma",)),
    ("phi3", ("phi-3", "phi-4", "phi3", "phi4")),
    ("qwen3moe", ("qwen3-moe", "a3b", "a22b")),
    ("starcoder2", ("starcoder2",)),
    ("stablelm", ("stablelm", "stable-lm")),
    ("olmo2", ("olmo-2", "olmo2")),
    ("olmo", ("olmo",)),
    ("granite", ("granite",)),
    ("internlm2", ("internlm2", "internlm-2")),
    ("minicpm", ("minicpm",)),
    ("deepseek2", ("deepseek-v2", "deepseek-v3", "deepseek-r1")),
    ("gpt-oss", ("gpt-oss",)),
)


def format_bytes(size: int | float | None) -> str:
    if not isinstance(size, (int, float)) or size < 0:
        return "—"
    value = float(size)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            return f"{value:.0f} {unit}" if unit in ("B", "KB") else f"{value:.1f} {unit}"
        value /= 1024
    return "—"


def parse_quant_label(filename: str) -> str:
    match = _QUANT_RE.search(Path(str(filename)).name)
    return match.group(1).upper() if match else "GGUF"


def source_label(repo_id: str, tags: list | None = None) -> str:
    haystack = (repo_id + " " + " ".join(tags or [])).lower()
    if any(hint in haystack for hint in _UNCENSORED_HINTS):
        return "非官方·去限制"
    author = repo_id.split("/", 1)[0]
    return "官方" if author in OFFICIAL_AUTHORS else "非官方"


def architecture_hint(repo_id: str, tags: list | None = None,
                      config_architectures: list | None = None) -> dict:
    """Best-effort arch detection; unknown stays unknown, never guessed ok."""
    arch = None
    for name in config_architectures or []:
        lowered = str(name).lower()
        for candidate, hints in (("qwen3moe", ("qwen3moe",)),
                                 ("qwen3", ("qwen3",)), ("qwen2", ("qwen2",)),
                                 ("llama", ("llama", "mistral", "mixtral")),
                                 ("gemma3", ("gemma3",)),
                                 ("gemma2", ("gemma2",)),
                                 ("gemma", ("gemma",)),
                                 ("phi3", ("phi",)),
                                 ("starcoder2", ("starcoder2",)),
                                 ("stablelm", ("stablelm",)),
                                 ("olmo2", ("olmo2",)), ("olmo", ("olmo",)),
                                 ("granite", ("granite",)),
                                 ("internlm2", ("internlm",)),
                                 ("minicpm", ("minicpm",)),
                                 ("deepseek2", ("deepseekv2", "deepseekv3")),
                                 ("gpt-oss", ("gptoss", "gpt-oss"))):
            if any(hint in lowered for hint in hints):
                arch = candidate
                break
        if arch:
            break
    if arch is None:
        haystack = (repo_id + " " + " ".join(tags or [])).lower()
        for candidate, hints in _ARCH_HINTS:
            if any(hint in haystack for hint in hints):
                arch = candidate
                break
    if arch in SUPPORTED_ARCHITECTURES:
        return {"architecture": arch, "supported": True,
                "label": f"LAA 引擎支援（{arch}）"}
    if arch:
        return {"architecture": arch, "supported": False,
                "label": f"引擎未支援（{arch}），可改用 Ollama"}
    return {"architecture": None, "supported": None,
            "label": "架構未知，下載後載入時確認"}


def _validate_hf_url(url: str) -> None:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https" or parsed.hostname != HF_HOST:
        raise ValueError("只允許連線 huggingface.co。")


def _get_json(url: str, opener: Callable | None = None) -> Any:
    _validate_hf_url(url)
    request = urllib.request.Request(
        url, headers={"Accept": "application/json",
                      "User-Agent": "LocalAI-Agent/model-explore"})
    open_fn = opener or urllib.request.urlopen
    try:
        with open_fn(request, timeout=TIMEOUT_SECONDS) as response:
            final_url = getattr(response, "url", None) or getattr(
                response, "geturl", lambda: url)()
            _validate_hf_url(final_url)  # redirect must stay on HF
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise ModelUnavailable(_http_message(exc.code)) from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise ModelUnavailable("無法連線 Hugging Face，請檢查網路後再試。") from exc


def _http_message(code: int) -> str:
    if code in (401, 403):
        return "此模型需要先在 Hugging Face 接受授權，無法直接下載。"
    if code == 404:
        return "找不到這個模型或檔案，可能已被移除。"
    if code == 429:
        return "Hugging Face 請求太頻繁，請稍後再試。"
    return f"Hugging Face 回應錯誤（{code}），請稍後再試。"


def parse_search_results(payload: Any) -> list[dict]:
    if not isinstance(payload, list):
        raise ModelUnavailable("Hugging Face 回應格式異常，請稍後再試。")
    results = []
    for item in payload:
        if not isinstance(item, dict) or not item.get("id"):
            continue
        repo_id = str(item["id"])
        tags = [str(t) for t in item.get("tags") or []]
        license_name = next((t.split(":", 1)[1] for t in tags
                             if t.startswith("license:")), None)
        card = item.get("cardData") or {}
        if not license_name and isinstance(card, dict):
            license_name = card.get("license")
        downloads = item.get("downloads")
        likes = item.get("likes")
        author = item.get("author") or repo_id.split("/", 1)[0]
        developer = developer_of(repo_id)
        safetensors = item.get("safetensors") or {}
        params_total = (safetensors.get("total")
                        if isinstance(safetensors, dict) else None)
        base_model = card.get("base_model") if isinstance(card, dict) else None
        if isinstance(base_model, list):
            base_model = base_model[0] if base_model else None
        config = item.get("config") or {}
        context = None
        if isinstance(config, dict):
            for key in ("max_position_embeddings", "context_length",
                        "max_sequence_length"):
                value = config.get(key)
                if isinstance(value, (int, float)) and value > 0:
                    context = int(value)
                    break
        results.append({
            "id": repo_id,
            "name": repo_id.split("/")[-1],
            "author": author,
            "publisher": author,
            "developer": developer,
            "vendor": developer_of(str(base_model)) if base_model else developer,
            "base_model": str(base_model) if base_model else None,
            "icon": model_icon(developer, author),
            "downloads": downloads if isinstance(downloads, (int, float)) else None,
            "downloads_label": format_downloads(downloads),
            "likes": likes if isinstance(likes, (int, float)) else None,
            "likes_label": format_downloads(likes),
            "params_total": (int(params_total)
                             if isinstance(params_total, (int, float)) else None),
            "params_label": (f"{params_total / 1e9:.1f}B"
                             if isinstance(params_total, (int, float))
                             and params_total > 0 else "—"),
            "context_length": context,
            "context_label": format_context(context),
            "license": license_name or "未標示",
            "gated": bool(item.get("gated")),
            "source_label": source_label(repo_id, tags),
            "architecture": architecture_hint(repo_id, tags),
            "last_modified": item.get("lastModified"),
        })
    return results


def search_gguf_models(query: str, limit: int = 20,
                       opener: Callable | None = None) -> list[dict]:
    query = str(query or "").strip()
    if not query:
        raise ModelUnavailable("請輸入搜尋關鍵字。")
    params = urllib.parse.urlencode({
        "search": query, "library": "gguf", "sort": "downloads",
        "direction": "-1", "limit": max(1, min(int(limit), 50)),
    })
    return parse_search_results(_get_json(f"{API_BASE}?{params}", opener))


def parse_model_files(payload: Any) -> dict:
    if not isinstance(payload, dict) or not payload.get("id"):
        raise ModelUnavailable("Hugging Face 回應格式異常，請稍後再試。")
    repo_id = str(payload["id"])
    tags = [str(t) for t in payload.get("tags") or []]
    config = payload.get("config") or {}
    arch = architecture_hint(repo_id, tags,
                             config.get("architectures") if isinstance(config, dict) else None)
    files = []
    for sibling in payload.get("siblings") or []:
        if not isinstance(sibling, dict):
            continue
        filename = str(sibling.get("rfilename") or "")
        if not filename.lower().endswith(".gguf"):
            continue
        lfs = sibling.get("lfs") or {}
        size = lfs.get("size") if isinstance(lfs, dict) else None
        if not isinstance(size, (int, float)):
            size = sibling.get("size")
        sha = lfs.get("oid") if isinstance(lfs, dict) else None
        files.append({
            "filename": filename,
            "size": int(size) if isinstance(size, (int, float)) else None,
            "size_label": format_bytes(size),
            "quant": parse_quant_label(filename),
            "sha256": sha if isinstance(sha, str) and re.fullmatch(r"[0-9a-fA-F]{64}", sha) else None,
        })
    files.sort(key=lambda f: (f["size"] is None, f["size"] or 0))
    license_name = next((t.split(":", 1)[1] for t in tags
                         if t.startswith("license:")), None)
    card = payload.get("cardData") or {}
    if not license_name and isinstance(card, dict):
        license_name = card.get("license")
    author = payload.get("author") or repo_id.split("/", 1)[0]
    developer = developer_of(repo_id)
    base_model = card.get("base_model") if isinstance(card, dict) else None
    if isinstance(base_model, list):
        base_model = base_model[0] if base_model else None
    downloads = payload.get("downloads")
    likes = payload.get("likes")
    return {
        "id": repo_id, "author": author, "publisher": author,
        "developer": developer,
        "vendor": developer_of(str(base_model)) if base_model else developer,
        "base_model": str(base_model) if base_model else None,
        "icon": model_icon(developer, author),
        "downloads_label": format_downloads(downloads),
        "likes_label": format_downloads(likes),
        "license": license_name or "未標示", "gated": bool(payload.get("gated")),
        "source_label": source_label(repo_id, tags),
        "architecture": arch, "files": files,
    }


def list_gguf_files(repo_id: str, opener: Callable | None = None) -> dict:
    repo_id = str(repo_id or "").strip()
    if not _REPO_RE.fullmatch(repo_id):
        raise ModelUnavailable("模型識別碼格式無效。")
    url = f"{API_BASE}/{urllib.parse.quote(repo_id, safe='/')}?blobs=true"
    return parse_model_files(_get_json(url, opener))


# --- local model management -------------------------------------------------
_META_NAME = ".laa-models.json"


def _read_meta(models_dir: Path) -> dict:
    try:
        data = json.loads((models_dir / _META_NAME).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _write_meta(models_dir: Path, meta: dict) -> None:
    try:
        models_dir.mkdir(parents=True, exist_ok=True)
        temp = models_dir / (_META_NAME + ".tmp")
        temp.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        temp.replace(models_dir / _META_NAME)
    except OSError:
        pass  # metadata is a label, not worth failing a download over


def record_model_source(filename: str, repo_id: str,
                        models_dir: Path | None = None) -> None:
    base = Path(models_dir) if models_dir is not None else MODELS_DIR
    meta = _read_meta(base)
    meta[Path(filename).name] = {"repo": repo_id,
                                 "source_label": source_label(repo_id)}
    _write_meta(base, meta)


def list_local_models_detailed(models_dir: Path | None = None) -> dict:
    base = Path(models_dir) if models_dir is not None else MODELS_DIR
    meta = _read_meta(base)
    models, total = [], 0
    if base.is_dir():
        for path in sorted(base.glob("*.gguf")):
            if not path.is_file():
                continue
            size = path.stat().st_size
            total += size
            info = meta.get(path.name) or {}
            models.append({
                "filename": path.name, "name": path.name[:-5],
                "size": size, "size_label": format_bytes(size),
                "quant": parse_quant_label(path.name),
                "repo": info.get("repo"),
                "source_label": info.get("source_label") or "本機檔案",
                "value": "builtin:" + path.name,
            })
    return {"models": models, "total_bytes": total,
            "total_label": format_bytes(total), "models_dir": str(base)}


def _safe_model_path(filename: str, models_dir: Path | None) -> Path:
    name = Path(str(filename or "")).name
    if not name.lower().endswith(".gguf") or name != str(filename).strip():
        raise ModelUnavailable("模型檔案名稱無效。")
    base = Path(models_dir) if models_dir is not None else MODELS_DIR
    return base / name


def delete_local_model(filename: str, models_dir: Path | None = None) -> dict:
    path = _safe_model_path(filename, models_dir)
    if not path.is_file():
        raise ModelUnavailable("找不到這個模型檔案，可能已被刪除。")
    freed = path.stat().st_size
    path.unlink()
    part = path.with_suffix(path.suffix + ".part")
    if part.is_file():
        part.unlink()
    meta = _read_meta(path.parent)
    if meta.pop(path.name, None) is not None:
        _write_meta(path.parent, meta)
    return {"deleted": path.name, "freed_bytes": freed,
            "freed_label": format_bytes(freed)}


def download_hf_gguf(repo_id: str, filename: str, *,
                     expected_size: int | None = None,
                     sha256: str | None = None,
                     progress: Callable[[int, int | None], None] | None = None,
                     cancel_event: Any = None,
                     models_dir: Path | None = None,
                     opener: Callable | None = None,
                     disk_free: Callable[[Path], int] | None = None) -> Path:
    """Download one GGUF from HF with checks; returns the local path."""
    repo_id = str(repo_id or "").strip()
    if not _REPO_RE.fullmatch(repo_id):
        raise ModelUnavailable("模型識別碼格式無效。")
    remote_name = str(filename or "").strip()
    if (not remote_name.lower().endswith(".gguf") or ".." in remote_name
            or remote_name.startswith(("/", "\\"))):
        raise ModelUnavailable("模型檔案名稱無效。")
    base = Path(models_dir) if models_dir is not None else MODELS_DIR
    base.mkdir(parents=True, exist_ok=True)
    target = base / Path(remote_name).name
    if target.is_file() and expected_size and target.stat().st_size == expected_size:
        record_model_source(target.name, repo_id, base)
        return target
    if expected_size:
        part = target.with_suffix(target.suffix + ".part")
        have = part.stat().st_size if part.is_file() else 0
        free = (disk_free or (lambda p: shutil.disk_usage(p).free))(base)
        if free < max(0, expected_size - have):
            raise ModelUnavailable(
                f"磁碟空間不足：需要 {format_bytes(expected_size - have)}，"
                f"可用 {format_bytes(free)}。")
    url = ("https://huggingface.co/" + urllib.parse.quote(repo_id, safe="/")
           + "/resolve/main/" + urllib.parse.quote(remote_name, safe="/"))
    try:
        path = _download(url, target, lambda _t: None, "模型", opener=opener,
                         progress=progress, cancel_event=cancel_event,
                         expected_size=expected_size, sha256=sha256)
    except GenerationCancelled:
        raise
    except ModelUnavailable:
        raise
    except urllib.error.HTTPError as exc:
        raise ModelUnavailable(_http_message(exc.code)) from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise ModelUnavailable("下載中斷，請檢查網路後再試（可續傳）。") from exc
    record_model_source(path.name, repo_id, base)
    return path
