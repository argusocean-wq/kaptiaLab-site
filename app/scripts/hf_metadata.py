"""Live Hugging Face metadata for the model-card picker.

Only public model metadata (downloads / likes / author / lastModified) is
fetched over HTTPS from huggingface.co; model weights are never downloaded
here.  Results are cached on disk.  When the network is unavailable the
picker falls back to the built-in catalog and says so (``source`` is
``"cache"`` with its fetch time, or ``"builtin"`` when nothing was ever
fetched) instead of pretending the numbers are live.
"""
from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable

try:
    from model_catalog import catalog_payload, format_downloads
except ImportError:  # package import (scripts.hf_metadata)
    from scripts.model_catalog import catalog_payload, format_downloads

HF_API_BASE = "https://huggingface.co/api/models/"
ALLOWED_HOST = "huggingface.co"
CACHE_TTL_SECONDS = 6 * 3600
FETCH_TIMEOUT_SECONDS = 8


def metadata_url(model_id: str) -> str:
    return HF_API_BASE + urllib.parse.quote(model_id, safe="/")


def _validate_url(url: str) -> None:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https" or parsed.hostname != ALLOWED_HOST:
        raise ValueError(f"refusing non-Hugging-Face metadata URL: {url!r}")


def parse_metadata(payload: Any) -> dict[str, Any]:
    """Extract card fields from one HF API model object."""
    if not isinstance(payload, dict):
        raise ValueError("metadata payload is not an object")
    downloads = payload.get("downloads")
    likes = payload.get("likes")
    return {
        "author": payload.get("author") or None,
        "downloads": int(downloads) if isinstance(downloads, (int, float)) else None,
        "likes": int(likes) if isinstance(likes, (int, float)) else None,
        "last_modified": payload.get("lastModified") or None,
    }


def fetch_metadata(model_id: str, *, opener: Callable | None = None,
                   timeout: float = FETCH_TIMEOUT_SECONDS) -> dict[str, Any]:
    url = metadata_url(model_id)
    _validate_url(url)
    request = urllib.request.Request(
        url, headers={"Accept": "application/json",
                      "User-Agent": "LocalAI-Agent/model-catalog"})
    open_fn = opener or urllib.request.urlopen
    with open_fn(request, timeout=timeout) as response:
        # Redirects must stay on huggingface.co over HTTPS.
        final_url = getattr(response, "url", None) or getattr(
            response, "geturl", lambda: url)()
        _validate_url(final_url)
        payload = json.loads(response.read().decode("utf-8"))
    return parse_metadata(payload)


def _read_cache(cache_path: Path) -> dict[str, Any]:
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _write_cache(cache_path: Path, cache: dict[str, Any]) -> None:
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        temp = cache_path.with_suffix(".tmp")
        temp.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
        temp.replace(cache_path)
    except OSError:
        pass  # cache is best-effort; live data still reaches the UI


def catalog_with_metadata(vram_gb: float | None = None, *,
                          cache_path: str | Path | None = None,
                          opener: Callable | None = None,
                          now: float | None = None,
                          ttl_seconds: float = CACHE_TTL_SECONDS) -> dict:
    """Catalog payload enriched with HF downloads/author when reachable.

    ``metadata_source`` is ``"live"`` (fetched now), ``"cache"`` (served
    from the on-disk cache, with ``metadata_fetched_at``), or ``"builtin"``
    (offline and never fetched; download counts stay unknown).
    """
    payload = catalog_payload(vram_gb)
    cache_file = Path(cache_path) if cache_path else None
    cache = _read_cache(cache_file) if cache_file else {}
    entries: dict[str, Any] = cache.get("models") or {}
    fetched_at = cache.get("fetched_at")
    current = time.time() if now is None else now
    fresh = bool(entries) and isinstance(fetched_at, (int, float)) \
        and (current - fetched_at) < ttl_seconds

    source = "builtin"
    if fresh:
        source = "cache"
    else:
        fetched: dict[str, Any] = {}
        for model in payload["models"]:
            try:
                fetched[model["id"]] = fetch_metadata(model["id"], opener=opener)
            except Exception:
                fetched = {}
                break  # one failure -> treat as offline, keep it simple
        if fetched:
            entries = fetched
            fetched_at = current
            source = "live"
            if cache_file:
                _write_cache(cache_file,
                             {"fetched_at": fetched_at, "models": entries})
        elif entries:
            source = "cache"  # stale cache beats no data, labelled by time

    for model in payload["models"]:
        meta = entries.get(model["id"]) or {}
        if meta.get("author"):
            model["author"] = meta["author"]
        model["downloads"] = meta.get("downloads")
        model["downloads_label"] = format_downloads(meta.get("downloads"))
        model["likes"] = meta.get("likes")
        model["last_modified"] = meta.get("last_modified")
    payload["metadata_source"] = source
    payload["metadata_fetched_at"] = (
        time.strftime("%Y-%m-%d %H:%M", time.localtime(fetched_at))
        if source in ("live", "cache") and isinstance(fetched_at, (int, float))
        else None)
    return payload
