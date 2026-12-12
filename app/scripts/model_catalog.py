"""Curated local-model catalog and quantization options for Local AI Agent.

Pure data plus VRAM estimation; no torch/transformers imports so the settings
UI and diagnostics can use it before heavy ML dependencies load.

Model quality comes from the model itself: larger models and lower
quantization loss generally answer better. This catalog only helps users pick
a model that fits their GPU; it does not make a given model smarter.
"""
from __future__ import annotations

# Single source of truth for supported quantization modes.
# bytes_per_param includes a conservative overhead factor for scales,
# embeddings kept in higher precision, and runtime buffers. It estimates
# weight memory only; KV cache for long contexts needs additional VRAM.
QUANTIZATION_OPTIONS = {
    "4bit": {"label": "4-bit（NF4，最省 VRAM）", "bytes_per_param": 0.55},
    "8bit": {"label": "8-bit（品質損失較小）", "bytes_per_param": 1.05},
    "none": {"label": "不量化（FP16/BF16，品質最佳）", "bytes_per_param": 2.1},
}

CATEGORIES = {
    "official": "官方模型",
    "community": "社群模型（低拒絕）",
    "custom": "自訂",
}

# Every id below was verified to exist via the Hugging Face API
# (metadata only; no weights downloaded). "gated" models require the user to
# accept the publisher's license on Hugging Face and authenticate before
# download. Community models are not official releases: they inherit the
# base model's license, may refuse less often, and are used at the user's
# own responsibility.
MODEL_CATALOG = [
    # --- Official models ---
    {"id": "Qwen/Qwen3-4B-Instruct-2507", "name": "Qwen3 4B Instruct", "params_b": 4.0,
     "category": "official", "license": "Apache-2.0", "gated": False,
     "description": "輕量官方指令模型，中英文表現佳，適合 8GB VRAM。"},
    {"id": "mistralai/Mistral-7B-Instruct-v0.3", "name": "Mistral 7B Instruct v0.3", "params_b": 7.2,
     "category": "official", "license": "Apache-2.0", "gated": False,
     "description": "官方指令模型，英文與程式能力穩定。"},
    {"id": "meta-llama/Llama-3.1-8B-Instruct", "name": "Llama 3.1 8B Instruct", "params_b": 8.0,
     "category": "official", "license": "Llama 3.1 Community License", "gated": True,
     "description": "Meta 官方指令模型；需先在 Hugging Face 接受授權。"},
    {"id": "Qwen/Qwen3-8B", "name": "Qwen3 8B", "params_b": 8.2,
     "category": "official", "license": "Apache-2.0", "gated": False,
     "description": "官方混合推理模型，中英文均衡，入門推薦。"},
    {"id": "google/gemma-3-4b-it", "name": "Gemma 3 4B IT", "params_b": 4.3,
     "category": "official", "license": "Gemma Terms of Use", "gated": True,
     "description": "Google 官方多模態指令模型；需先接受 Gemma 條款。"},
    {"id": "Qwen/Qwen3-14B", "name": "Qwen3 14B", "params_b": 14.8,
     "category": "official", "license": "Apache-2.0", "gated": False,
     "description": "高品質官方模型，推理與中文明顯優於 8B 級距。"},
    {"id": "microsoft/phi-4", "name": "Phi-4 14B", "params_b": 14.7,
     "category": "official", "license": "MIT", "gated": False,
     "description": "Microsoft 官方模型，數學與推理強，英文為主。"},
    {"id": "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B", "name": "DeepSeek R1 Distill Qwen 14B",
     "params_b": 14.8, "category": "official", "license": "MIT", "gated": False,
     "description": "DeepSeek 官方蒸餾推理模型，擅長逐步推理。"},
    {"id": "Qwen/Qwen3-30B-A3B-Instruct-2507", "name": "Qwen3 30B-A3B Instruct (MoE)",
     "params_b": 30.5, "category": "official", "license": "Apache-2.0", "gated": False,
     "description": "MoE 架構，總參數 30B、每 token 啟用約 3B，速度快但權重仍佔 30B 記憶體。"},
    {"id": "Qwen/Qwen3-32B", "name": "Qwen3 32B", "params_b": 32.8,
     "category": "official", "license": "Apache-2.0", "gated": False,
     "description": "目錄中品質最高的官方模型，建議 24GB VRAM 以 4-bit 運行。"},
    # --- Community low-refusal models (not official releases) ---
    {"id": "dphn/Dolphin3.0-Llama3.2-3B", "name": "Dolphin 3.0 Llama 3.2 3B", "params_b": 3.1,
     "category": "community", "license": "Llama 3.2 Community License（繼承）", "gated": False,
     "description": "社群微調模型，拒絕率較低；非官方釋出，請自行確認授權與用途責任。"},
    {"id": "dphn/Dolphin3.0-Llama3.1-8B", "name": "Dolphin 3.0 Llama 3.1 8B", "params_b": 8.0,
     "category": "community", "license": "Llama 3.1 Community License（繼承）", "gated": False,
     "description": "社群微調模型，拒絕率較低；非官方釋出，請自行確認授權與用途責任。"},
    {"id": "cognitivecomputations/dolphin-2.9.4-llama3.1-8b", "name": "Dolphin 2.9.4 Llama 3.1 8B",
     "params_b": 8.0, "category": "community",
     "license": "Llama 3.1 Community License（繼承）", "gated": False,
     "description": "社群微調模型，拒絕率較低；非官方釋出，請自行確認授權與用途責任。"},
    {"id": "NousResearch/Hermes-3-Llama-3.1-8B", "name": "Hermes 3 Llama 3.1 8B", "params_b": 8.0,
     "category": "community", "license": "Llama 3 Community License（繼承）", "gated": False,
     "description": "Nous Research 社群模型，指令遵循強、拒絕率較低；非官方釋出。"},
]


def estimate_vram_gb(params_b: float, quantization: str) -> float:
    """Estimate weight VRAM in GiB for a model size and quantization mode."""
    option = QUANTIZATION_OPTIONS.get(quantization)
    if option is None:
        raise ValueError(f"不支援的量化方式：{quantization!r}")
    return round(float(params_b) * option["bytes_per_param"], 1)


def find_model(model_id: str) -> dict | None:
    for entry in MODEL_CATALOG:
        if entry["id"] == model_id:
            return entry
    return None


def recommended_model_ids(vram_gb: float | None) -> set[str]:
    """Recommend the largest official model that fits, reserving KV-cache room.

    Without detected VRAM, flag the high-quality 14B/32B tiers so users see
    where the quality jump is.
    """
    if not vram_gb:
        return {"Qwen/Qwen3-14B", "Qwen/Qwen3-32B"}
    budget = float(vram_gb) - 1.5
    fitting = [e for e in MODEL_CATALOG
               if e["category"] == "official" and not e["gated"]
               and estimate_vram_gb(e["params_b"], "4bit") <= budget]
    if not fitting:
        return {"Qwen/Qwen3-4B-Instruct-2507"}
    best = max(fitting, key=lambda e: e["params_b"])
    return {best["id"]}


def catalog_payload(vram_gb: float | None = None) -> dict:
    """JSON-serializable catalog for the settings UI bridge."""
    recommended = recommended_model_ids(vram_gb)
    models = []
    for entry in MODEL_CATALOG:
        item = dict(entry)
        item["category_label"] = CATEGORIES[entry["category"]]
        item["recommended"] = entry["id"] in recommended
        item["vram_gb"] = {mode: estimate_vram_gb(entry["params_b"], mode)
                           for mode in QUANTIZATION_OPTIONS}
        models.append(item)
    return {
        "models": models,
        "quantization_options": [
            {"value": mode, "label": option["label"]}
            for mode, option in QUANTIZATION_OPTIONS.items()
        ],
        "gpu_vram_gb": vram_gb,
    }
