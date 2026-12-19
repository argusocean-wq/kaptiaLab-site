"""Automatic model recovery: plain-language causes + repair decisions.

Goal: download, open, chat -- the user should never have to check a
pile of things.  When a model cannot answer, the runtime first repairs
itself (download the default small model, re-download a corrupt file,
switch to a supported local model, start Ollama); only when every
automatic path fails does the UI show the plain cause here plus a
one-click repair button, never a bare "try again later".
"""
from __future__ import annotations

# Small official model used for first run / automatic recovery:
# Qwen3 4B Instruct Q4_K_M (~2.5 GB), Apache-2.0, not gated, Chinese OK.
DEFAULT_MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
DEFAULT_MODEL_LABEL = "Qwen3 4B Instruct"

_CAUSES = (
    ("no-model", ("尚未選擇", "未選擇模型", "no model selected"),
     "尚未選擇模型。按「一鍵修復」會自動下載預設小模型（"
     + DEFAULT_MODEL_LABEL + "）並直接開始聊天。"),
    ("corrupt", ("損壞", "corrupt", "驗證失敗", "sha-256", "下載不完整",
                 "invalid gguf", "magic", "檔案已不存在", "找不到所選"),
     "模型檔案損壞或不完整。按「一鍵修復」會自動重新下載可用模型。"),
    ("unsupported", ("不支援", "unsupported", "尚未支援"),
     "目前模型不支援此引擎。按「一鍵修復」會自動切換到可用模型。"),
    ("gated", ("401", "403", "gated", "授權", "unauthorized", "forbidden"),
     "此模型需要先接受授權才能下載。按「一鍵修復」會改用免授權的預設模型。"),
    ("ollama", ("ollama",),
     "Ollama 運行環境無法使用。按「一鍵修復」會改用內建引擎與預設模型。"),
    ("network", ("urlerror", "timed out", "timeout", "逾時", "連線",
                 "connection", "network", "name or service", "getaddrinfo",
                 "下載失敗"),
     "網路連不上，模型下載不了。請確認網路後按「一鍵修復」重新下載；"
     "已下載過的模型不受影響。"),
    ("disk", ("no space", "磁碟", "disk full", "errno 28"),
     "磁碟空間不足，模型存不下來。清出空間後按「一鍵修復」。"),
    ("memory", ("memoryerror", "out of memory", "記憶體不足", "cannot allocate"),
     "記憶體不足跑不動目前模型。按「一鍵修復」會切換到較小的預設模型。"),
)


def classify_model_error(exc: BaseException | str) -> dict:
    """Map any runtime failure to {code, message} in plain language."""
    text = str(exc)
    low = text.casefold()
    for code, needles, message in _CAUSES:
        if any(needle in low or needle in text for needle in needles):
            return {"code": code, "message": message, "repair": True}
    return {"code": "unknown", "repair": True,
            "message": "模型無法回應。按「一鍵修復」會自動檢查並切換到可用模型，"
                       "修好後自動重送你的訊息。"}


def friendly_model_status(exc: BaseException | str) -> str:
    return classify_model_error(exc)["message"]
