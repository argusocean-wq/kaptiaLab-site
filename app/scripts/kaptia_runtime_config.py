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
    # Ollama is the primary runtime and handles GPU/CPU itself; this
    # Transformers path is only a fallback.  CUDA being unavailable must
    # never block the user with an environment error -- degrade to CPU
    # automatically (quantization is ignored on CPU, see the runtime).
    return "cpu"
