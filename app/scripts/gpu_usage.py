"""GPU usage target setting and real GPU utilization probing.

User decision 2026-12-18: GPU usage defaults to 30% and is adjustable
(10-100%).  The LAA in-house engine does not have a GPU inference path
yet (CPU inference), so today this setting is persisted and converted
to a layer-offload plan for the future GPU path; it does not throttle
anything yet and the UI says so plainly.  Actual utilization is read
from ``nvidia-smi`` when available (NVIDIA only); anything that cannot
be read is ``None`` so the UI can say 不可用 — never invented numbers.
"""
from __future__ import annotations

import subprocess

try:
    from no_window import no_window_kwargs
except ImportError:  # package import (scripts.gpu_usage)
    from scripts.no_window import no_window_kwargs

DEFAULT_GPU_USAGE_PERCENT = 30
MIN_GPU_USAGE_PERCENT = 10
MAX_GPU_USAGE_PERCENT = 100

SCOPE_LABEL = ("GPU 推論路徑未完成（CPU 推論）：此佔用率目前僅保存設定，"
               "供 GPU 路徑啟用時換算 layer offload，尚未實際控制 GPU")


def normalize_gpu_usage_percent(value) -> int:
    """Clamp a stored/user value to 10-100; invalid -> default 30."""
    try:
        percent = int(round(float(value)))
    except (TypeError, ValueError):
        return DEFAULT_GPU_USAGE_PERCENT
    return max(MIN_GPU_USAGE_PERCENT, min(MAX_GPU_USAGE_PERCENT, percent))


def offload_layers(percent, total_layers) -> int:
    """Layers to offload to GPU for a usage target (future GPU path).

    100% offloads every layer; lower targets offload proportionally,
    always at least one layer when the model has layers.
    """
    try:
        total = int(total_layers)
    except (TypeError, ValueError):
        return 0
    if total <= 0:
        return 0
    target = normalize_gpu_usage_percent(percent)
    if target >= 100:
        return total
    return max(1, min(total, round(total * target / 100)))


def parse_nvidia_smi_utilization(text: str) -> dict | None:
    """Parse ``nvidia-smi --query-gpu=... --format=csv,noheader,nounits``.

    Expected columns: name, utilization.gpu, memory.used, memory.total.
    Returns the first GPU or None when nothing parseable is present.
    """
    for line in str(text or "").splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 4 or not parts[0]:
            continue
        try:
            utilization = float(parts[1])
            memory_used = float(parts[2])
            memory_total = float(parts[3])
        except ValueError:
            continue
        return {
            "name": parts[0],
            "utilization_percent": round(max(0.0, min(100.0, utilization)), 1),
            "vram_used_mb": int(memory_used),
            "vram_total_mb": int(memory_total),
        }
    return None


def probe_gpu_utilization(runner=None) -> dict | None:
    """Real GPU utilization via nvidia-smi, or None when unavailable.

    AMD/Intel have no equivalent stable CLI here, so they report None
    (不可用) instead of a guessed number.
    """
    run = runner or subprocess.run
    try:
        result = run(
            ["nvidia-smi",
             "--query-gpu=name,utilization.gpu,memory.used,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
            **no_window_kwargs())
    except (OSError, subprocess.SubprocessError):
        return None
    if getattr(result, "returncode", 1) != 0:
        return None
    return parse_nvidia_smi_utilization(getattr(result, "stdout", ""))


def gpu_status(target_percent=DEFAULT_GPU_USAGE_PERCENT, *, probe=None) -> dict:
    """Monitor-card GPU block: target, actual (or None), honest scope."""
    target = normalize_gpu_usage_percent(target_percent)
    actual = (probe or probe_gpu_utilization)()
    return {
        "inference_supported": False,
        "target_percent": target,
        "actual_percent": actual["utilization_percent"] if actual else None,
        "name": actual["name"] if actual else None,
        "vram_used_mb": actual["vram_used_mb"] if actual else None,
        "vram_total_mb": actual["vram_total_mb"] if actual else None,
        "label": SCOPE_LABEL,
    }
