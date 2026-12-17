"""Load configuration + generation parameters (LM Studio stage B).

Pure validation/decision logic shared by the desktop bridge, the LAA
engine and the Ollama backend, kept free of heavy imports so it can be
unit-tested anywhere.  Settings persist inside the existing
``settings.json`` under ``generation_params``; ``None`` values mean
"automatic / model default" and preserve the pre-stage-B behaviour.

Disk-bound hard-run: when the GPU/RAM cannot hold a model, the LAA
engine streams weights layer-by-layer from the GGUF mmap with a small
adjustable weight cache and can keep the KV cache in a file on disk.
That trades speed for capacity -- it always runs, but on a spinning
HDD it will be very slow.  The decision helpers here only decide the
mode and budgets; the engine does the streaming.
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any

DISK_MODES = ("auto", "force", "off")

# Sampling defaults match the engine's historical defaults, so saving
# the panel untouched does not change generation behaviour.
DEFAULT_PARAMS: dict[str, Any] = {
    # --- load configuration (applies on next load) ---
    "context_length": None,      # None = model native context
    "threads": 0,                # 0 = automatic
    "disk_mode": "auto",         # auto | force | off
    "weight_cache_mb": 512,      # dequantized-weight cache budget (disk mode)
    "kv_on_disk": False,         # KV cache in a file instead of RAM
    # --- generation parameters (apply to the next reply) ---
    "temperature": None,         # None = automatic (per-message heuristic)
    "top_p": 0.95,
    "top_k": 40,
    "repeat_penalty": 1.1,
    "max_tokens": None,          # None = per-mode budget
    "seed": None,                # None = random
    "system_prompt": "",         # empty = built-in Local AI Agent prompt
    "chat_template": "",         # empty = template from the GGUF file
}

LOAD_FIELDS = ("context_length", "threads", "disk_mode",
               "weight_cache_mb", "kv_on_disk")

# Memory-mode dequantized-weight cache ceiling (historical engine value).
MEMORY_CACHE_MB = 2560


def _num(value: Any) -> float | None:
    if value is None or value == "" or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def normalize_params(raw: Any) -> dict[str, Any]:
    """Validate/clamp user parameters; unknown keys are dropped."""
    params = dict(DEFAULT_PARAMS)
    if not isinstance(raw, dict):
        return params

    ctx = _num(raw.get("context_length"))
    params["context_length"] = (
        int(_clamp(ctx, 256, 1048576)) if ctx else None)
    threads = _num(raw.get("threads"))
    params["threads"] = int(_clamp(threads, 0, 256)) if threads else 0
    mode = str(raw.get("disk_mode") or "auto").strip().lower()
    params["disk_mode"] = mode if mode in DISK_MODES else "auto"
    cache = _num(raw.get("weight_cache_mb"))
    # Extremely low budgets (even 0) are allowed on purpose: pure
    # streaming is the whole point of disk-bound hard-run.
    params["weight_cache_mb"] = (
        int(_clamp(cache, 0, 65536)) if cache is not None else 512)
    params["kv_on_disk"] = raw.get("kv_on_disk") is True

    temp = _num(raw.get("temperature"))
    params["temperature"] = (
        round(_clamp(temp, 0.0, 2.0), 3) if temp is not None else None)
    top_p = _num(raw.get("top_p"))
    params["top_p"] = round(_clamp(top_p, 0.01, 1.0), 3) \
        if top_p is not None else DEFAULT_PARAMS["top_p"]
    top_k = _num(raw.get("top_k"))
    params["top_k"] = int(_clamp(top_k, 0, 1000)) \
        if top_k is not None else DEFAULT_PARAMS["top_k"]
    repeat = _num(raw.get("repeat_penalty"))
    params["repeat_penalty"] = round(_clamp(repeat, 0.5, 2.0), 3) \
        if repeat is not None else DEFAULT_PARAMS["repeat_penalty"]
    max_tokens = _num(raw.get("max_tokens"))
    params["max_tokens"] = (
        int(_clamp(max_tokens, 1, 32768)) if max_tokens else None)
    seed = _num(raw.get("seed"))
    params["seed"] = int(seed) if seed is not None else None
    params["system_prompt"] = str(raw.get("system_prompt") or "")[:8000]
    params["chat_template"] = str(raw.get("chat_template") or "")[:16000]
    return params


def load_fields_changed(old: dict, new: dict) -> bool:
    return any(old.get(field) != new.get(field) for field in LOAD_FIELDS)


def available_ram_bytes() -> int | None:
    """Best-effort free RAM without third-party dependencies."""
    try:  # Linux
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    if os.name == "nt":  # Windows: GlobalMemoryStatusEx via ctypes
        try:
            import ctypes

            class _Status(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong),
                            ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong),
                            ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong),
                            ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong),
                            ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

            status = _Status()
            status.dwLength = ctypes.sizeof(_Status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(
                    ctypes.byref(status)):
                return int(status.ullAvailPhys)
        except Exception:
            pass
    return None


def kv_cache_bytes(n_layer: int, context_length: int, n_head_kv: int,
                   head_dim: int) -> int:
    """Float32 K+V for the full context, all layers."""
    return int(n_layer) * int(context_length) * int(n_head_kv) \
        * int(head_dim) * 4 * 2


def decide_disk_mode(params: dict, *, model_bytes: int,
                     available_ram: int | None = None,
                     kv_bytes: int = 0) -> dict[str, Any]:
    """Resolve auto/force/off into an effective mode + budgets.

    Returns {effective: "memory"|"disk", reason, weight_cache_mb,
    kv_on_disk}.  ``reason`` is a short human sentence for the UI.
    """
    mode = params.get("disk_mode", "auto")
    user_cache = int(params.get("weight_cache_mb", 512))
    kv_on_disk = params.get("kv_on_disk") is True
    if mode == "off":
        return {"effective": "memory", "weight_cache_mb": MEMORY_CACHE_MB,
                "kv_on_disk": kv_on_disk,
                "reason": "記憶體模式（硬碟硬跑已關閉）"}
    if mode == "force":
        return {"effective": "disk", "weight_cache_mb": user_cache,
                "kv_on_disk": kv_on_disk,
                "reason": "硬碟硬跑（強制）：逐層從硬碟讀取權重，速度較慢"}
    # auto: hard-run only when RAM clearly cannot hold the model.
    ram = available_ram if available_ram is not None \
        else available_ram_bytes()
    if ram is not None and model_bytes > 0 and (
            model_bytes > ram or ram < 3 * 1024 ** 3):
        cache = min(user_cache, max(64, ram // (4 * 1024 * 1024)))
        return {"effective": "disk", "weight_cache_mb": int(cache),
                "kv_on_disk": kv_on_disk or kv_bytes > 1024 ** 3,
                "reason": "硬碟硬跑（自動）：可用記憶體不足以容納模型，"
                          "改逐層從硬碟讀取，速度較慢"}
    return {"effective": "memory", "weight_cache_mb": MEMORY_CACHE_MB,
            "kv_on_disk": kv_on_disk, "reason": "記憶體模式"}


def check_disk_space(directory: str | Path, needed_bytes: int) -> str | None:
    """Human error string when free space is short, else None."""
    if needed_bytes <= 0:
        return None
    try:
        free = shutil.disk_usage(str(directory)).free
    except OSError:
        return None  # cannot tell; let the actual write report it
    margin = 256 * 1024 * 1024
    if free < needed_bytes + margin:
        need_gb = (needed_bytes + margin) / 1024 ** 3
        free_gb = free / 1024 ** 3
        return (f"硬碟空間不足：KV 快取需要約 {need_gb:.1f} GB，"
                f"目前只剩 {free_gb:.1f} GB。請清出空間或縮小 context length。")
    return None


def disk_speed_hint(megabytes_per_second: float | None) -> str:
    """Plain-language SSD/HDD expectation for disk-bound mode."""
    base = ("硬碟硬跑速度取決於硬碟：SSD 較快，傳統硬碟（HDD）會非常慢，"
            "大模型可能每秒不到 1 token。")
    if megabytes_per_second:
        base += f"目前實測讀取約 {megabytes_per_second:.0f} MB/s。"
    return base


def measure_read_speed(path: str | Path, sample_bytes: int = 32 * 1024 * 1024,
                       clock=None) -> float | None:
    """Sequential read speed (MB/s) of a model file sample; None on error.

    Uses O_DIRECT-free plain reads; the OS page cache may inflate the
    number for recently-used files, so this is a hint, not a benchmark.
    """
    import time
    now = clock or time.monotonic
    try:
        size = Path(path).stat().st_size
        want = min(sample_bytes, size)
        if want <= 0:
            return None
        started = now()
        read = 0
        with open(path, "rb") as fh:
            while read < want:
                chunk = fh.read(min(1024 * 1024, want - read))
                if not chunk:
                    break
                read += len(chunk)
        elapsed = now() - started
        if elapsed <= 0 or not read:
            return None
        return read / elapsed / (1024 * 1024)
    except OSError:
        return None
