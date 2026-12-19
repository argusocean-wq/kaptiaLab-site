"""Real local hardware monitoring (LM Studio stage D).

RAM / CPU / process memory are read from the OS (Windows ctypes,
Linux /proc).  Anything that cannot be read is reported as ``None``
so the UI can say 不可用 — never invented numbers.  CPU percent is a
delta between two samples; the first sample returns ``None``.
GPU acceleration is not supported by the LAA engine (CPU inference)
yet; the GPU block reports the user's usage target (default 30%) and
the real utilization when nvidia-smi can read it, and states plainly
that the target does not control anything until the GPU path lands.
"""
from __future__ import annotations

import os
import threading

try:
    from gpu_usage import gpu_status
except ImportError:  # package import (scripts.system_monitor)
    from scripts.gpu_usage import gpu_status
from pathlib import Path

_lock = threading.Lock()
_previous_cpu: tuple[int, int] | None = None  # (idle, total)


def _ram_windows() -> tuple[int, int] | None:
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
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return int(status.ullTotalPhys), int(status.ullAvailPhys)
    except Exception:
        pass
    return None


def _ram_linux() -> tuple[int, int] | None:
    try:
        values = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, _, rest = line.partition(":")
            if key in {"MemTotal", "MemAvailable"}:
                values[key] = int(rest.split()[0]) * 1024
        if "MemTotal" in values and "MemAvailable" in values:
            return values["MemTotal"], values["MemAvailable"]
    except (OSError, ValueError, IndexError):
        pass
    return None


def ram_status() -> dict:
    """{total_bytes, available_bytes, used_bytes, used_percent} or Nones."""
    pair = _ram_windows() if os.name == "nt" else _ram_linux()
    if not pair or pair[0] <= 0:
        return {"total_bytes": None, "available_bytes": None,
                "used_bytes": None, "used_percent": None}
    total, available = pair
    used = max(0, total - available)
    return {"total_bytes": total, "available_bytes": available,
            "used_bytes": used,
            "used_percent": round(used / total * 100, 1)}


def _cpu_times() -> tuple[int, int] | None:
    """(idle, total) jiffies/100ns units, platform dependent but consistent."""
    if os.name == "nt":
        try:
            import ctypes

            class _FileTime(ctypes.Structure):
                _fields_ = [("low", ctypes.c_ulong), ("high", ctypes.c_ulong)]

            idle, kernel, user = _FileTime(), _FileTime(), _FileTime()
            if ctypes.windll.kernel32.GetSystemTimes(
                    ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)):
                def value(item): return (item.high << 32) | item.low
                # Kernel time includes idle time on Windows.
                return value(idle), value(kernel) + value(user)
        except Exception:
            pass
        return None
    try:
        for line in Path("/proc/stat").read_text().splitlines():
            if line.startswith("cpu "):
                fields = [int(item) for item in line.split()[1:]]
                idle = fields[3] + (fields[4] if len(fields) > 4 else 0)
                return idle, sum(fields)
    except (OSError, ValueError, IndexError):
        pass
    return None


def cpu_percent() -> float | None:
    """CPU usage since the previous call; None on first/unavailable."""
    global _previous_cpu
    current = _cpu_times()
    if current is None:
        return None
    with _lock:
        previous, _previous_cpu = _previous_cpu, current
    if previous is None:
        return None
    idle_delta = current[0] - previous[0]
    total_delta = current[1] - previous[1]
    if total_delta <= 0:
        return None
    busy = max(0.0, min(1.0, 1.0 - idle_delta / total_delta))
    return round(busy * 100, 1)


def process_rss_bytes() -> int | None:
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            class _Counters(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD),
                            ("PageFaultCount", wintypes.DWORD),
                            ("PeakWorkingSetSize", ctypes.c_size_t),
                            ("WorkingSetSize", ctypes.c_size_t),
                            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                            ("PagefileUsage", ctypes.c_size_t),
                            ("PeakPagefileUsage", ctypes.c_size_t)]

            counters = _Counters()
            counters.cb = ctypes.sizeof(_Counters)
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            if ctypes.windll.psapi.GetProcessMemoryInfo(
                    handle, ctypes.byref(counters), counters.cb):
                return int(counters.WorkingSetSize)
        except Exception:
            pass
        return None
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


# Bits per weight for the catalog quantization choices; GGUF file size
# (when known) always wins over this estimate.
_QUANT_BITS = {"4bit": 4.5, "8bit": 8.5, "none": 16.0, "f16": 16.0}


def estimate_model_memory(*, file_bytes: int | None = None,
                          params_billion: float | None = None,
                          quantization: str = "4bit",
                          context_length: int | None = None,
                          kv_bytes: int | None = None,
                          weight_cache_mb: int | None = None,
                          disk_mode: str = "auto") -> dict:
    """Honest model-memory estimate with its basis stated.

    Weights: exact file size when the GGUF is on disk, otherwise
    params x bits-per-weight for the chosen quantization.  KV cache:
    exact when GGUF metadata supplied it, otherwise ``None`` (the
    total is then labelled partial instead of guessed).
    """
    weights = None
    basis = ""
    if file_bytes and file_bytes > 0:
        weights = int(file_bytes)
        basis = "模型檔案大小"
    elif params_billion and params_billion > 0:
        bits = _QUANT_BITS.get(str(quantization).lower(), 4.5)
        weights = int(params_billion * 1e9 * bits / 8)
        basis = f"{params_billion:g}B × {quantization} 量化估算"
    resident_weights = weights
    if weights is not None and disk_mode == "force" and weight_cache_mb is not None:
        resident_weights = min(weights, max(0, int(weight_cache_mb)) * 1024 * 1024)
        basis += "，硬碟硬跑僅快取部分權重"
    total = None
    if resident_weights is not None:
        total = resident_weights + (kv_bytes or 0)
    return {
        "weights_bytes": weights,
        "resident_weights_bytes": resident_weights,
        "kv_bytes": kv_bytes,
        "context_length": context_length,
        "total_bytes": total,
        "partial": kv_bytes is None,
        "basis": basis or "模型尚未下載，無法估算",
    }


def monitor_snapshot(*, model_estimate: dict | None = None,
                     last_stats: dict | None = None,
                     gpu_usage_percent=None, gpu_probe=None) -> dict:
    return {
        "ok": True,
        "ram": ram_status(),
        "cpu_percent": cpu_percent(),
        "cpu_cores": os.cpu_count(),
        "process_rss_bytes": process_rss_bytes(),
        "gpu": gpu_status(gpu_usage_percent, probe=gpu_probe),
        "model_estimate": model_estimate,
        "last_generation": last_stats or {"ttft_ms": None,
                                          "token_rate": None,
                                          "tokens": None},
    }
