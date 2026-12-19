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
    "4bit": {"label": "4-bit（Q4_K_M，最省記憶體）", "bytes_per_param": 0.55},
    "8bit": {"label": "8-bit（Q8_0，品質損失較小）", "bytes_per_param": 1.05},
    "none": {"label": "不量化（F16，品質最佳）", "bytes_per_param": 2.1},
}

CATEGORIES = {
    "official": "官方模型",
    "community": "社群模型（非官方）",
    "custom": "自訂",
}

# Factual labels shown as badges in the settings UI. Every catalog entry
# carries "official" or "unofficial"; low-refusal community fine-tunes also
# carry "uncensored" so users never mistake them for official releases.
TAG_LABELS = {
    "official": "官方",
    "unofficial": "非官方",
    "uncensored": "去限制／低拒絕",
    "gated": "需接受授權",
    "moe": "MoE",
    "reasoning": "推理",
    "coding": "程式",
    "multilingual": "多語言",
    "multimodal": "多模態",
    "chinese": "會中文",
}

# Developer (organization behind the model family) by Hugging Face author.
# The uploader shown on cards is the author part of the model id; for
# community fine-tunes the developer is the fine-tune publisher, while the
# base-model origin stays in the description/license.
DEVELOPER_BY_AUTHOR = {
    "Qwen": "阿里巴巴（Alibaba）",
    "mistralai": "Mistral AI",
    "meta-llama": "Meta",
    "google": "Google",
    "microsoft": "Microsoft",
    "deepseek-ai": "DeepSeek（深度求索）",
    "dphn": "Dolphin（社群）",
    "cognitivecomputations": "Cognitive Computations（社群）",
    "NousResearch": "Nous Research（社群）",
    "huihui-ai": "huihui-ai（社群）",
}

# Models with documented strong Chinese support (publisher model cards).
CHINESE_MODEL_IDS = {
    "Qwen/Qwen3-4B-Instruct-2507", "Qwen/Qwen3-8B", "Qwen/Qwen3-14B",
    "Qwen/Qwen3-30B-A3B-Instruct-2507", "Qwen/Qwen3-32B",
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B",
    "google/gemma-3-4b-it",
    "huihui-ai/Qwen3-14B-abliterated",
}

MODEL_FILTERS = [
    {"value": "all", "label": "全部"},
    {"value": "chinese", "label": "會中文"},
    {"value": "reasoning", "label": "思考能力強"},
    {"value": "recommended", "label": "推薦"},
    {"value": "official", "label": "官方"},
    {"value": "unofficial", "label": "非官方"},
]


def author_of(model_id: str) -> str:
    return model_id.split("/", 1)[0] if "/" in model_id else model_id


def developer_of(model_id: str) -> str:
    return DEVELOPER_BY_AUTHOR.get(author_of(model_id), author_of(model_id))


# Original vendor (原版廠商) behind the base model.  For official entries
# this is the developer; for community fine-tunes it stays the base-model
# vendor so cards can show publisher and original vendor separately.
VENDOR_BY_MODEL_ID = {
    "dphn/Dolphin3.0-Llama3.2-3B": "Meta",
    "dphn/Dolphin3.0-Llama3.1-8B": "Meta",
    "cognitivecomputations/dolphin-2.9.4-llama3.1-8b": "Meta",
    "NousResearch/Hermes-3-Llama-3.1-8B": "Meta",
    "NousResearch/Hermes-4-14B": "阿里巴巴（Alibaba）",
    "huihui-ai/Qwen3-14B-abliterated": "阿里巴巴（Alibaba）",
    "cognitivecomputations/Dolphin3.0-R1-Mistral-24B": "Mistral AI",
}

# Architecture + native context length per catalog entry (publisher model
# cards).  Unknown values stay None and render as —, never guessed.
ARCH_CONTEXT_BY_MODEL_ID = {
    "Qwen/Qwen3-4B-Instruct-2507": ("qwen3", 262144),
    "mistralai/Mistral-7B-Instruct-v0.3": ("llama", 32768),
    "meta-llama/Llama-3.1-8B-Instruct": ("llama", 131072),
    "Qwen/Qwen3-8B": ("qwen3", 32768),
    "google/gemma-3-4b-it": ("gemma3", 131072),
    "Qwen/Qwen3-14B": ("qwen3", 32768),
    "microsoft/phi-4": ("phi3", 16384),
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B": ("qwen2", 131072),
    "Qwen/Qwen3-30B-A3B-Instruct-2507": ("qwen3moe", 262144),
    "Qwen/Qwen3-32B": ("qwen3", 32768),
    "dphn/Dolphin3.0-Llama3.2-3B": ("llama", 131072),
    "dphn/Dolphin3.0-Llama3.1-8B": ("llama", 131072),
    "cognitivecomputations/dolphin-2.9.4-llama3.1-8b": ("llama", 131072),
    "NousResearch/Hermes-3-Llama-3.1-8B": ("llama", 131072),
    "NousResearch/Hermes-4-14B": ("qwen3", 32768),
    "huihui-ai/Qwen3-14B-abliterated": ("qwen3", 32768),
    "cognitivecomputations/Dolphin3.0-R1-Mistral-24B": ("llama", 32768),
}

# Card icon: initial letter + a stable brand-ish colour per developer.
# Deliberately not the vendors' trademark logo files.
_ICON_COLORS = {
    "阿里巴巴（Alibaba）": "#6c4bd8", "Meta": "#2f6fed",
    "Mistral AI": "#e07b39", "Google": "#3d8b5f",
    "Microsoft": "#2b7cd3", "DeepSeek（深度求索）": "#4b5cc4",
}
_ICON_PALETTE = ("#6c4bd8", "#2f6fed", "#e07b39", "#3d8b5f",
                 "#b84b6c", "#2b7c8c", "#8c6c2b", "#5c6c2b")


def vendor_of(model_id: str) -> str:
    return VENDOR_BY_MODEL_ID.get(model_id, developer_of(model_id))


def model_icon(developer: str, author: str = "") -> dict:
    name = str(developer or author or "?").strip()
    initial = next((ch for ch in name if ch.isalnum()), "?").upper()
    color = _ICON_COLORS.get(name)
    if color is None:
        color = _ICON_PALETTE[sum(name.encode("utf-8")) % len(_ICON_PALETTE)]
    return {"initial": initial, "color": color}


def format_context(context_length) -> str:
    if not isinstance(context_length, (int, float)) or context_length <= 0:
        return "—"
    value = int(context_length)
    if value >= 1024 and value % 1024 == 0:
        return f"{value // 1024}K"
    return f"{value:,}"


def format_downloads(value) -> str:
    """Format a download count compactly (1.2M / 34K); unknown -> '—'."""
    if value is None:
        return "—"
    try:
        count = int(value)
    except (TypeError, ValueError):
        return "—"
    if count < 0:
        return "—"
    for suffix, threshold in (("B", 1_000_000_000), ("M", 1_000_000), ("K", 1_000)):
        if count >= threshold:
            text = f"{count / threshold:.1f}".rstrip("0").rstrip(".")
            return text + suffix
    return str(count)


def model_matches_filter(item: dict, filter_value: str) -> bool:
    if filter_value in ("all", "", None):
        return True
    if filter_value == "chinese":
        return bool(item.get("chinese"))
    if filter_value == "reasoning":
        return bool(item.get("reasoning"))
    if filter_value == "recommended":
        return bool(item.get("recommended"))
    if filter_value == "official":
        return "official" in item.get("tags", [])
    if filter_value == "unofficial":
        return "unofficial" in item.get("tags", [])
    return False


# Every id below was verified to exist via the Hugging Face API
# (metadata only; no weights downloaded). "gated" models require the user to
# accept the publisher's license on Hugging Face and authenticate before
# download. Community models are not official releases: they inherit the
# base model's license, may refuse less often, and are used at the user's
# own responsibility.
MODEL_CATALOG = [
    # --- Official models ---
    {"id": "Qwen/Qwen3-4B-Instruct-2507", "name": "Qwen3 4B Instruct", "params_b": 4.0,
     "category": "official", "license": "Apache-2.0", "gated": False, "tags": ["official", "multilingual"],
     "description": "輕量官方指令模型，中英文表現佳，適合 8GB VRAM。"},
    {"id": "mistralai/Mistral-7B-Instruct-v0.3", "name": "Mistral 7B Instruct v0.3", "params_b": 7.2,
     "category": "official", "license": "Apache-2.0", "gated": False, "tags": ["official", "coding"],
     "description": "官方指令模型，英文與程式能力穩定。"},
    {"id": "meta-llama/Llama-3.1-8B-Instruct", "name": "Llama 3.1 8B Instruct", "params_b": 8.0,
     "category": "official", "license": "Llama 3.1 Community License", "gated": True, "tags": ["official", "gated", "multilingual"],
     "description": "Meta 官方指令模型；需先在 Hugging Face 接受授權。"},
    {"id": "Qwen/Qwen3-8B", "name": "Qwen3 8B", "params_b": 8.2,
     "category": "official", "license": "Apache-2.0", "gated": False, "tags": ["official", "reasoning", "multilingual"],
     "description": "官方混合推理模型，中英文均衡，入門推薦。"},
    {"id": "google/gemma-3-4b-it", "name": "Gemma 3 4B IT", "params_b": 4.3,
     "category": "official", "license": "Gemma Terms of Use", "gated": True, "tags": ["official", "gated", "multimodal"],
     "description": "Google 官方多模態指令模型；需先接受 Gemma 條款。"},
    {"id": "Qwen/Qwen3-14B", "name": "Qwen3 14B", "params_b": 14.8,
     "category": "official", "license": "Apache-2.0", "gated": False, "tags": ["official", "reasoning", "multilingual"],
     "description": "高品質官方模型，推理與中文明顯優於 8B 級距。"},
    {"id": "microsoft/phi-4", "name": "Phi-4 14B", "params_b": 14.7,
     "category": "official", "license": "MIT", "gated": False, "tags": ["official", "reasoning"],
     "description": "Microsoft 官方模型，數學與推理強，英文為主。"},
    {"id": "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B", "name": "DeepSeek R1 Distill Qwen 14B",
     "params_b": 14.8, "category": "official", "license": "MIT", "gated": False, "tags": ["official", "reasoning"],
     "description": "DeepSeek 官方蒸餾推理模型，擅長逐步推理。"},
    {"id": "Qwen/Qwen3-30B-A3B-Instruct-2507", "name": "Qwen3 30B-A3B Instruct (MoE)",
     "params_b": 30.5, "category": "official", "license": "Apache-2.0", "gated": False, "tags": ["official", "moe", "multilingual"],
     "description": "MoE 架構，總參數 30B、每 token 啟用約 3B，速度快但權重仍佔 30B 記憶體。"},
    {"id": "Qwen/Qwen3-32B", "name": "Qwen3 32B", "params_b": 32.8,
     "category": "official", "license": "Apache-2.0", "gated": False, "tags": ["official", "reasoning", "multilingual"],
     "description": "目錄中品質最高的官方模型，建議 24GB VRAM 以 4-bit 運行。"},
    # --- Community low-refusal models (not official releases) ---
    {"id": "dphn/Dolphin3.0-Llama3.2-3B", "name": "Dolphin 3.0 Llama 3.2 3B", "params_b": 3.1,
     "category": "community", "license": "Llama 3.2 Community License（繼承）", "gated": False, "tags": ["unofficial", "uncensored"],
     "description": "社群微調模型，拒絕率較低；非官方釋出，請自行確認授權與用途責任。"},
    {"id": "dphn/Dolphin3.0-Llama3.1-8B", "name": "Dolphin 3.0 Llama 3.1 8B", "params_b": 8.0,
     "category": "community", "license": "Llama 3.1 Community License（繼承）", "gated": False, "tags": ["unofficial", "uncensored", "coding"],
     "description": "社群微調模型，拒絕率較低；非官方釋出，請自行確認授權與用途責任。"},
    {"id": "cognitivecomputations/dolphin-2.9.4-llama3.1-8b", "name": "Dolphin 2.9.4 Llama 3.1 8B",
     "params_b": 8.0, "category": "community",
     "license": "Llama 3.1 Community License（繼承）", "gated": False, "tags": ["unofficial", "uncensored"],
     "description": "社群微調模型，拒絕率較低；非官方釋出，請自行確認授權與用途責任。"},
    {"id": "NousResearch/Hermes-3-Llama-3.1-8B", "name": "Hermes 3 Llama 3.1 8B", "params_b": 8.0,
     "category": "community", "license": "Llama 3 Community License（繼承）", "gated": False, "tags": ["unofficial", "uncensored"],
     "description": "Nous Research 社群模型，指令遵循強、拒絕率較低；非官方釋出。"},
    {"id": "NousResearch/Hermes-4-14B", "name": "Hermes 4 14B", "params_b": 14.8,
     "category": "community", "license": "Apache-2.0", "gated": False,
     "tags": ["unofficial", "reasoning"],
     "description": "Nous Research 社群模型，混合推理、指令遵循強；非官方釋出。"},
    {"id": "huihui-ai/Qwen3-14B-abliterated", "name": "Qwen3 14B Abliterated（huihui-ai）",
     "params_b": 14.8, "category": "community", "license": "Apache-2.0（繼承）",
     "gated": True, "tags": ["unofficial", "uncensored", "gated", "multilingual"],
     "description": "社群去限制（abliterated）版本，拒絕率大幅降低；非官方釋出，"
                    "需先在 Hugging Face 接受存取條款，請自行確認用途責任。"},
    {"id": "cognitivecomputations/Dolphin3.0-R1-Mistral-24B",
     "name": "Dolphin 3.0 R1 Mistral 24B", "params_b": 24.0,
     "category": "community", "license": "Apache-2.0", "gated": False,
     "tags": ["unofficial", "uncensored", "reasoning", "coding"],
     "description": "社群微調推理模型，拒絕率較低，是目錄中最大的非官方模型；"
                    "非官方釋出，請自行確認授權與用途責任。"},
]


# Ollama is the primary runtime: pick a model, it downloads (GGUF) and runs
# on GPU when available or CPU otherwise -- no CUDA/PyTorch setup for the
# user.  Each catalog entry maps to an Ollama library tag or a Hugging Face
# GGUF repo pulled via ``hf.co/...`` (verified 2026-12-13 against the
# Ollama library / HF API).  ``{quant}`` is substituted per quantization
# mode; when a specific quant tag does not exist the runtime falls back to
# the entry's ``default`` tag and reports the actual model used.
OLLAMA_QUANT_TAGS = {"4bit": "q4_K_M", "8bit": "q8_0", "none": "fp16"}
OLLAMA_HF_QUANT_TAGS = {"4bit": "Q4_K_M", "8bit": "Q8_0", "none": "F16"}

OLLAMA_MODEL_NAMES = {
    "Qwen/Qwen3-4B-Instruct-2507": {"template": "qwen3:4b-instruct-2507-{quant}", "default": "qwen3:4b"},
    "mistralai/Mistral-7B-Instruct-v0.3": {"template": "mistral:7b-instruct-v0.3-{quant}", "default": "mistral:7b"},
    "meta-llama/Llama-3.1-8B-Instruct": {"template": "llama3.1:8b-instruct-{quant}", "default": "llama3.1:8b"},
    "Qwen/Qwen3-8B": {"template": "qwen3:8b-{quant}", "default": "qwen3:8b"},
    "google/gemma-3-4b-it": {"template": "gemma3:4b-it-{quant}", "default": "gemma3:4b"},
    "Qwen/Qwen3-14B": {"template": "qwen3:14b-{quant}", "default": "qwen3:14b"},
    "microsoft/phi-4": {"template": "phi4:14b-{quant}", "default": "phi4:14b"},
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B": {"template": "deepseek-r1:14b-{quant}", "default": "deepseek-r1:14b"},
    "Qwen/Qwen3-30B-A3B-Instruct-2507": {"template": "qwen3:30b-a3b-instruct-2507-{quant}", "default": "qwen3:30b-a3b"},
    "Qwen/Qwen3-32B": {"template": "qwen3:32b-{quant}", "default": "qwen3:32b"},
    "dphn/Dolphin3.0-Llama3.2-3B": {"template": "hf.co/bartowski/Dolphin3.0-Llama3.2-3B-GGUF:{quant}", "default": "hf.co/bartowski/Dolphin3.0-Llama3.2-3B-GGUF:Q4_K_M", "hf": True},
    "dphn/Dolphin3.0-Llama3.1-8B": {"template": "dolphin3:8b-{quant}", "default": "dolphin3:8b"},
    "cognitivecomputations/dolphin-2.9.4-llama3.1-8b": {"template": "hf.co/bartowski/dolphin-2.9.4-llama3.1-8b-GGUF:{quant}", "default": "hf.co/bartowski/dolphin-2.9.4-llama3.1-8b-GGUF:Q4_K_M", "hf": True},
    "NousResearch/Hermes-3-Llama-3.1-8B": {"template": "hermes3:8b-llama3.1-{quant}", "default": "hermes3:8b"},
    "NousResearch/Hermes-4-14B": {"template": "hf.co/bartowski/NousResearch_Hermes-4-14B-GGUF:{quant}", "default": "hf.co/bartowski/NousResearch_Hermes-4-14B-GGUF:Q4_K_M", "hf": True},
    "huihui-ai/Qwen3-14B-abliterated": {"template": "huihui_ai/qwen3-abliterated:14b-{quant}", "default": "huihui_ai/qwen3-abliterated:14b"},
    "cognitivecomputations/Dolphin3.0-R1-Mistral-24B": {"template": "huihui_ai/dolphin3-r1:24b-{quant}", "default": "huihui_ai/dolphin3-r1:24b"},
}


def ollama_model_name(model_id: str, quantization: str = "4bit") -> str | None:
    """Ollama tag for a catalog model + quantization, or None if unmapped.

    Custom ids that already look like Ollama names (``name:tag`` or
    ``hf.co/...``) pass through unchanged.
    """
    model_id = str(model_id or "").strip()
    entry = OLLAMA_MODEL_NAMES.get(model_id)
    if entry is None:
        if model_id.startswith("hf.co/") or (":" in model_id and "/" not in model_id.split(":", 1)[0]):
            return model_id
        return None
    tags = OLLAMA_HF_QUANT_TAGS if entry.get("hf") else OLLAMA_QUANT_TAGS
    quant = tags.get(quantization, tags["4bit"])
    return entry["template"].format(quant=quant)


# LAA's own engine runs GGUF files downloaded directly from Hugging
# Face; no Ollama required.  Repos/files verified 2026-12-13 via HF API.
GGUF_QUANT_TAGS = {"4bit": "Q4_K_M", "8bit": "Q8_0", "none": "F16"}
GGUF_MODEL_FILES = {
    "Qwen/Qwen3-4B-Instruct-2507": ("bartowski/Qwen_Qwen3-4B-Instruct-2507-GGUF", "Qwen_Qwen3-4B-Instruct-2507-{quant}.gguf"),
    "mistralai/Mistral-7B-Instruct-v0.3": ("bartowski/Mistral-7B-Instruct-v0.3-GGUF", "Mistral-7B-Instruct-v0.3-{quant}.gguf"),
    "meta-llama/Llama-3.1-8B-Instruct": ("bartowski/Meta-Llama-3.1-8B-Instruct-GGUF", "Meta-Llama-3.1-8B-Instruct-{quant}.gguf"),
    "Qwen/Qwen3-8B": ("Qwen/Qwen3-8B-GGUF", "Qwen3-8B-{quant}.gguf"),
    "google/gemma-3-4b-it": ("bartowski/google_gemma-3-4b-it-GGUF", "google_gemma-3-4b-it-{quant}.gguf"),
    "Qwen/Qwen3-14B": ("Qwen/Qwen3-14B-GGUF", "Qwen3-14B-{quant}.gguf"),
    "microsoft/phi-4": ("bartowski/phi-4-GGUF", "phi-4-{quant}.gguf"),
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B": ("bartowski/DeepSeek-R1-Distill-Qwen-14B-GGUF", "DeepSeek-R1-Distill-Qwen-14B-{quant}.gguf"),
    "Qwen/Qwen3-30B-A3B-Instruct-2507": ("bartowski/Qwen_Qwen3-30B-A3B-Instruct-2507-GGUF", "Qwen_Qwen3-30B-A3B-Instruct-2507-{quant}.gguf"),
    "Qwen/Qwen3-32B": ("Qwen/Qwen3-32B-GGUF", "Qwen3-32B-{quant}.gguf"),
    "dphn/Dolphin3.0-Llama3.2-3B": ("bartowski/Dolphin3.0-Llama3.2-3B-GGUF", "Dolphin3.0-Llama3.2-3B-{quant}.gguf"),
    "dphn/Dolphin3.0-Llama3.1-8B": ("bartowski/Dolphin3.0-Llama3.1-8B-GGUF", "Dolphin3.0-Llama3.1-8B-{quant}.gguf"),
    "cognitivecomputations/dolphin-2.9.4-llama3.1-8b": ("bartowski/dolphin-2.9.4-llama3.1-8b-GGUF", "dolphin-2.9.4-llama3.1-8b-{quant}.gguf"),
    "NousResearch/Hermes-3-Llama-3.1-8B": ("bartowski/Hermes-3-Llama-3.1-8B-GGUF", "Hermes-3-Llama-3.1-8B-{quant}.gguf"),
    "NousResearch/Hermes-4-14B": ("bartowski/NousResearch_Hermes-4-14B-GGUF", "NousResearch_Hermes-4-14B-{quant}.gguf"),
    "huihui-ai/Qwen3-14B-abliterated": ("mradermacher/Qwen3-14B-abliterated-GGUF", "Qwen3-14B-abliterated.{quant}.gguf"),
    "cognitivecomputations/Dolphin3.0-R1-Mistral-24B": ("bartowski/cognitivecomputations_Dolphin3.0-R1-Mistral-24B-GGUF", "cognitivecomputations_Dolphin3.0-R1-Mistral-24B-{quant}.gguf"),
}


def gguf_download_spec(model_id: str, quantization: str = "4bit") -> dict | None:
    """HF GGUF download spec for the built-in engine, or None if unmapped."""
    entry = GGUF_MODEL_FILES.get(str(model_id or "").strip())
    if entry is None:
        return None
    repo, template = entry
    quant = GGUF_QUANT_TAGS.get(quantization, GGUF_QUANT_TAGS["4bit"])
    filename = template.format(quant=quant)
    return {"repo": repo, "filename": filename,
            "url": f"https://huggingface.co/{repo}/resolve/main/{filename}"}


def ollama_default_name(model_id: str) -> str | None:
    """Fallback Ollama tag (default Q4) when a quant-specific tag is absent."""
    entry = OLLAMA_MODEL_NAMES.get(str(model_id or "").strip())
    return entry["default"] if entry else None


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


def _largest_fitting(vram_gb: float, category: str | None) -> dict | None:
    budget = float(vram_gb) - 1.5
    fitting = [e for e in MODEL_CATALOG
               if (category is None or e["category"] == category)
               and not e["gated"]
               and estimate_vram_gb(e["params_b"], "4bit") <= budget]
    return max(fitting, key=lambda e: e["params_b"]) if fitting else None


def recommendations(vram_gb: float | None) -> dict:
    """Return {"official": id, "overall": id} picks for the detected VRAM.

    The overall pick is the largest model that fits and may be an unofficial
    community model; the official pick is always kept alongside it so users
    can tell the two apart. Gated models are never recommended because they
    need license acceptance before download. Without detected VRAM, flag the
    high-quality official tiers.
    """
    if not vram_gb:
        return {"official": "Qwen/Qwen3-14B", "overall": "Qwen/Qwen3-32B"}
    official = _largest_fitting(vram_gb, "official")
    overall = _largest_fitting(vram_gb, None)
    fallback = "Qwen/Qwen3-4B-Instruct-2507"
    return {
        "official": official["id"] if official else fallback,
        "overall": overall["id"] if overall else fallback,
    }


def recommended_model_ids(vram_gb: float | None) -> set[str]:
    picks = recommendations(vram_gb)
    return {picks["official"], picks["overall"]}


def _recommendation_labels(entry: dict, picks: dict) -> list[str]:
    labels = []
    if entry["id"] == picks["official"]:
        labels.append("★ 官方推薦")
    if entry["id"] == picks["overall"] and picks["overall"] != picks["official"]:
        if "unofficial" in entry["tags"]:
            suffix = "非官方·去限制" if "uncensored" in entry["tags"] else "非官方"
            labels.append(f"★ 整體推薦（{suffix}）")
        else:
            labels.append("★ 整體推薦")
    return labels


def catalog_payload(vram_gb: float | None = None) -> dict:
    """JSON-serializable catalog for the settings UI bridge."""
    picks = recommendations(vram_gb)
    recommended = {picks["official"], picks["overall"]}
    models = []
    for entry in MODEL_CATALOG:
        item = dict(entry)
        item["category_label"] = CATEGORIES[entry["category"]]
        item["recommended"] = entry["id"] in recommended
        item["recommendation_labels"] = _recommendation_labels(entry, picks)
        item["author"] = author_of(entry["id"])
        item["publisher"] = item["author"]
        item["developer"] = developer_of(entry["id"])
        item["vendor"] = vendor_of(entry["id"])
        item["icon"] = model_icon(item["developer"], item["author"])
        architecture, context_length = ARCH_CONTEXT_BY_MODEL_ID.get(
            entry["id"], (None, None))
        item["architecture"] = architecture
        item["context_length"] = context_length
        item["context_label"] = format_context(context_length)
        item["likes_label"] = format_downloads(None)
        item["chinese"] = entry["id"] in CHINESE_MODEL_IDS
        item["reasoning"] = "reasoning" in entry["tags"]
        if item["chinese"] and "chinese" not in item["tags"]:
            item["tags"] = [*entry["tags"], "chinese"]
        item["tag_labels"] = [TAG_LABELS[tag] for tag in item["tags"]]
        item["downloads"] = None
        item["downloads_label"] = format_downloads(None)
        item["likes"] = None
        item["last_modified"] = None
        item["vram_gb"] = {mode: estimate_vram_gb(entry["params_b"], mode)
                           for mode in QUANTIZATION_OPTIONS}
        # Estimated GGUF file size per quantization (same estimate basis
        # as VRAM; exact sizes appear on the HF file list).
        item["file_size_gb"] = dict(item["vram_gb"])
        item["quant_labels"] = {mode: GGUF_QUANT_TAGS[mode]
                                for mode in QUANTIZATION_OPTIONS}
        item["ollama_names"] = {mode: ollama_model_name(entry["id"], mode)
                                for mode in QUANTIZATION_OPTIONS}
        item["backend"] = "builtin" if gguf_download_spec(entry["id"]) else "transformers"
        models.append(item)
    return {
        "models": models,
        "quantization_options": [
            {"value": mode, "label": option["label"]}
            for mode, option in QUANTIZATION_OPTIONS.items()
        ],
        "gpu_vram_gb": vram_gb,
        "filters": MODEL_FILTERS,
        "metadata_source": "builtin",
        "metadata_fetched_at": None,
    }


def _ollama_name_variants(model_id: str) -> set[str]:
    """All Ollama tags that may represent a catalog model locally."""
    names = {ollama_model_name(model_id, mode) for mode in QUANTIZATION_OPTIONS}
    names.add(ollama_default_name(model_id))
    return {name.casefold() for name in names if name}


def catalog_entry_for_ollama_name(ollama_name: str) -> dict | None:
    """Reverse-map a locally installed Ollama tag to its catalog entry."""
    target = str(ollama_name or "").strip().casefold()
    if target.endswith(":latest"):
        target = target[: -len(":latest")]
    for entry in MODEL_CATALOG:
        variants = _ollama_name_variants(entry["id"])
        if target in variants or f"{target}:latest" in variants:
            return entry
    return None


def local_model_options(installed_names, current_model_id: str = "",
                        quantization: str = "4bit") -> list[dict]:
    """Options for the chat local-model picker.

    Lists models already downloaded locally (Ollama /api/tags), using the
    catalog friendly name when the tag maps to a catalog entry and the raw
    tag otherwise.  When the currently selected model is not downloaded
    yet it is prepended with a 「尚未下載」 label so selecting it runs the
    existing automatic download flow.
    """
    current_model_id = str(current_model_id or "").strip()
    current_variants = _ollama_name_variants(current_model_id)
    options: list[dict] = []
    seen_values: set[str] = set()
    current_listed = False
    for raw in installed_names or []:
        name = str(raw or "").strip()
        if not name:
            continue
        entry = catalog_entry_for_ollama_name(name)
        value = entry["id"] if entry else name
        if value in seen_values:
            continue
        seen_values.add(value)
        is_current = (
            value == current_model_id
            or name.casefold() in current_variants
            or f"{name.casefold()}:latest" in current_variants
        )
        current_listed = current_listed or is_current
        options.append({
            "value": value,
            "label": entry["name"] if entry else name,
            "ollama_name": name,
            "downloaded": True,
            "current": is_current,
        })
    if current_model_id and not current_listed:
        entry = find_model(current_model_id)
        label = entry["name"] if entry else current_model_id.split("/")[-1]
        options.insert(0, {
            "value": current_model_id,
            "label": f"{label}（尚未下載）",
            "ollama_name": ollama_model_name(current_model_id, quantization) or "",
            "downloaded": False,
            "current": True,
        })
    return options
