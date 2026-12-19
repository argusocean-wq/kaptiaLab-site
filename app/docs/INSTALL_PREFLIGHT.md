# 安裝環境自檢查

Setup 在解壓核心套件前先跑一次環境自檢查（`scripts/environment_preflight.py`，與桌面程式 diagnostics 共用同一套邏輯），結果逐項顯示在安裝 log 並寫入 `%LOCALAPPDATA%\Kaptia\preflight-report.json`。

## 檢查項目

- 作業系統／架構（Windows x64）、可用磁碟空間、網路連通（PyPI 與 PyTorch 下載來源）
- Python 3.10 / 3.11 x64
- 顯卡型號與廠商（NVIDIA／AMD／Intel，以 PCI vendor ID 判定）、驅動版本／日期／裝置錯誤碼（`Win32_VideoController`），NVIDIA 另讀 `nvidia-smi` 的驅動版本與 CUDA 上限
- VC++ Redistributable、WebView2 Runtime、GitHub CLI
- LAA 自研推論引擎隨程式內建，是本機 GGUF 的唯一引擎，Setup 不下載任何外部推論引擎
- 插件選用工具：Roblox Studio、Blender、Node.js（缺失只標示，不擋安裝）

## 自動補齊

可自動處理的缺失併入本次安裝並在安裝後複查：Python 套件（pip）、VC++ Redistributable 與 GitHub CLI（winget 靜默安裝）、WebView2（Microsoft 官方安裝程式，驗證簽章）、Python 本身（winget，經使用者同意）。

## GPU 驅動（強制安裝）

偵測到實體顯卡但驅動缺失（Microsoft Basic Display／錯誤碼 28）、損壞（裝置錯誤碼、NVIDIA 無 `nvidia-smi`）或過舊（NVIDIA 支援 CUDA 低於 11.8 或驅動低於 520.61；AMD／Intel 驅動日期早於 2023-01-01）時，Setup 在本次安裝中自動下載並安裝該廠商官方驅動，安裝後複查；驅動已正常且版本足夠時不重裝。沒偵測到實體顯卡才跳過並標示 CPU 模式（虛擬顯示介面卡不算實體顯卡）。

官方來源（只允許廠商官方網域，NVIDIA／AMD 安裝檔另驗 Authenticode 簽章）：

- NVIDIA：以 nvidia.com／geforce.com 官方目錄依型號解析目前 WHQL 驅動包（download.nvidia.com），以 `-s -noreboot` 安裝。NVIDIA 無 winget 驅動套件，NVIDIA App 不是驅動，不以其替代。
- AMD：官方 Auto-Detect and Install 工具（minimal-setup 網路安裝程式，來源 drivers.amd.com）。AMD 無 winget 驅動套件（先前使用的套件 ID 不存在於 winget-pkgs，該路徑只會失敗），安裝檔檔名含版號，故安裝時即時從 amd.com 官方驅動頁面解析目前下載連結，不寫死版號；下載帶 amd.com Referer（drivers.amd.com 無 Referer 會回 Access Denied），驗證 AMD 簽章後才執行，簽章不符不執行。AMD 未提供通用靜默安裝參數，安裝程式保留自身視窗由使用者確認（Accept & Install），結束後複查；驅動仍未更新完成時明示待完成，不假裝成功。
- Intel：winget 官方套件 `Intel.IntelDriverAndSupportAssistant`。Intel 無穩定的最新驅動直連網址，安裝官方工具後複查；驅動仍未更新完成時會明示待完成，不假裝成功。

驅動安裝需管理員權限，Windows 會跳出 UAC 確認，不繞過。驅動安裝失敗時明確回報原因與官方下載連結，LAA 繼續安裝（不無聲失敗），重新執行 Setup 可重試；結果寫入 `%LOCALAPPDATA%\Kaptia\gpu-driver-report.json`。限制：筆電／AIO 可能需要 OEM 客製驅動；AMD／Intel 官方工具可能顯示自身介面或要求重開機；實際下載、UAC 與各廠商安裝行為待 Windows 實機驗證。

## 停止並回報

不可靜默處理的項目會停止安裝並明確回報：磁碟空間不足、無網路、非 Windows x64。GPU 驅動缺失／損壞／過舊屬自動補齊（見上），失敗只警告並繼續安裝，不擋 LAA 本體。

## 模型運行環境

模型以 LAA 自研引擎運行（GGUF），不依賴外部推論程式或 Ollama；首次選擇
模型時自動下載模型，使用者不需要處理 CUDA/PyTorch。Ollama 為選用
後端（已安裝者可用其本地模型）。
PyTorch/Transformers 重型依賴改為選用備援（`requirements-ml.txt`），
Setup 預設不安裝。
