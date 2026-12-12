# 安裝環境自檢查

Setup 在解壓核心套件前先跑一次環境自檢查（`scripts/environment_preflight.py`，與桌面程式 diagnostics 共用同一套邏輯），結果逐項顯示在安裝 log 並寫入 `%LOCALAPPDATA%\Kaptia\preflight-report.json`。

## 檢查項目

- 作業系統／架構（Windows x64）、可用磁碟空間、網路連通（PyPI 與 PyTorch 下載來源）
- Python 3.10 / 3.11 x64
- GPU 型號、NVIDIA 驅動版本、驅動支援的 CUDA 版本（`nvidia-smi`）
- VC++ Redistributable、WebView2 Runtime、GitHub CLI
- 模型運行套件（torch / transformers / bitsandbytes 等）
- 插件選用工具：Roblox Studio、Blender（缺失只標示，不擋安裝）

## 自動補齊

可自動處理的缺失併入本次安裝並在安裝後複查：Python 套件（pip）、VC++ Redistributable 與 GitHub CLI（winget 靜默安裝）、WebView2（Microsoft 官方安裝程式，驗證簽章）、Python 本身（winget，經使用者同意）。

## 停止並回報

不可靜默處理的項目會停止安裝並明確回報：GPU 驅動太舊（附 NVIDIA 官方下載頁；驅動安裝需使用者同意與重開機，不靜默安裝）、磁碟空間不足、無網路、非 Windows x64。

## CUDA 對應

依驅動支援的 CUDA 版本選 PyTorch wheel 變體（cu128 / cu126 / cu124 / cu121 / cu118，取不超過驅動支援的最新版），避免裝到跑不起來的版本；無 NVIDIA GPU 時安裝 CPU 版並標示 CPU 模式。驅動支援低於 CUDA 11.8 時停止安裝並提示更新驅動。
