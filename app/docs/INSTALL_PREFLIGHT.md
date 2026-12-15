# 安裝環境自檢查

Setup 在解壓核心套件前先跑一次環境自檢查（`scripts/environment_preflight.py`，與桌面程式 diagnostics 共用同一套邏輯），結果逐項顯示在安裝 log 並寫入 `%LOCALAPPDATA%\Kaptia\preflight-report.json`。

## 檢查項目

- 作業系統／架構（Windows x64）、可用磁碟空間、網路連通（PyPI 與 PyTorch 下載來源）
- Python 3.10 / 3.11 x64
- GPU 型號、NVIDIA 驅動版本、驅動支援的 CUDA 版本（`nvidia-smi`）
- VC++ Redistributable、WebView2 Runtime、GitHub CLI
- LAA 自研推論引擎隨程式內建，Setup 不下載外部引擎（llama.cpp 僅在模型架構未支援時作為備援、屆時才下載並驗證 SHA-256）
- 插件選用工具：Roblox Studio、Blender、Node.js（缺失只標示，不擋安裝）

## 自動補齊

可自動處理的缺失併入本次安裝並在安裝後複查：Python 套件（pip）、VC++ Redistributable 與 GitHub CLI（winget 靜默安裝）、WebView2（Microsoft 官方安裝程式，驗證簽章）、Python 本身（winget，經使用者同意）。

## 停止並回報

不可靜默處理的項目會停止安裝並明確回報：磁碟空間不足、無網路、非 Windows x64。GPU 驅動太舊只標示警告：LAA 引擎為 CPU 推論，不擋安裝。

## 模型運行環境

模型以 LAA 自研引擎運行（GGUF），不依賴 llama.cpp 或 Ollama；首次選擇
模型時自動下載模型，使用者不需要處理 CUDA/PyTorch。Ollama 為選用
後端（已安裝者可用其本地模型）。
PyTorch/Transformers 重型依賴改為選用備援（`requirements-ml.txt`），
Setup 預設不安裝。
