"""Pure validation for local model runtime configuration.

Kept independent of torch/transformers so configuration can be tested before
large ML dependencies are imported.
"""
from __future__ import annotations

try:
    from model_catalog import QUANTIZATION_OPTIONS
except ImportError:
    from scripts.model_catalog import QUANTIZATION_OPTIONS


def clear_legacy_model_default(settings: dict) -> bool:
    """Remove the implicit 8B default persisted by older app versions."""
    if settings.get("model_id") == "Qwen/Qwen3-8B":
        settings["model_id"] = ""
        return True
    return False


def resolve_model_id(configured_model_id: str | None, environment_model_id: str | None = None) -> str:
    """Resolve only an explicitly configured model; never invent a default download."""
    model_id = str(configured_model_id or environment_model_id or "").strip()
    if not model_id:
        raise RuntimeError(
            "尚未選擇本機模型。請先到「設定 → 本機模型」輸入模型識別碼並儲存；"
            "Local AI Agent 不會在首次啟動或對話時自動下載預設 8B 模型。"
        )
    if len(model_id) > 200 or any(ch.isspace() for ch in model_id):
        raise ValueError("模型識別碼格式無效。")
    return model_id


def validate_runtime_config(cuda_available: bool, quantization: str,
                            allow_cpu: bool) -> str:
    """Return the selected backend or fail before allocating model memory."""
    if quantization not in QUANTIZATION_OPTIONS:
        raise ValueError("KAPTIA_QUANTIZATION 僅支援 4bit、8bit 或 none。")
    if cuda_available:
        return "cuda"
    if not allow_cpu:
        raise RuntimeError(
            "沒有偵測到可用的 NVIDIA CUDA GPU。所選本機模型需要相容的 NVIDIA GPU；"
            "若要在 CPU 上嘗試低速推論，請明確設定 KAPTIA_ALLOW_CPU=1。"
        )
    if quantization in {"4bit", "8bit"}:
        raise RuntimeError(
            "目前 CPU 路徑不支援此設定的 bitsandbytes 量化；"
            "原本的行為會靜默改用 FP32，可能造成大量 RAM 使用或系統記憶體不足。"
            "請改用相容的 CUDA 量化環境。CPU FP32 僅能在具備足夠系統記憶體時，"
            "明確設定 KAPTIA_QUANTIZATION=none 後嘗試。"
        )
    return "cpu"
