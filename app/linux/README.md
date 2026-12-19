# Local AI Agent — Linux 版

## 系統需求
- Linux x86_64、Python 3.10+
- GUI：pywebview + GTK/WebKitGTK（優先）或 Qt。Debian/Ubuntu：
  `sudo apt install python3-gi gir1.2-gtk-3.0 gir1.2-webkit2-4.1`
- 記憶體依模型大小；GPU 加速尚未支援（CPU 推論），與 Windows 版相同。

## 安裝
下載 `LocalAI-Agent-linux-x86_64.tar.gz`（官網下載前須同意 EULA），解壓後：
```sh
tar xzf LocalAI-Agent-linux-x86_64.tar.gz
cd LocalAI-Agent-linux-x86_64
./install.sh
./local-ai-agent
```
`install.sh` 建立 venv 安裝 numpy/pywebview 並加入桌面啟動器。
資料存於 `~/.local/share/Kaptia`（XDG）。

無 GUI 先驗證核心：`./local-ai-agent --check`

## 支援矩陣
| 功能 | Linux | 備註 |
|---|---|---|
| 自研引擎聊天、token/s | ✅ | CPU 推論 |
| HF 模型探索/下載/管理 | ✅ | |
| 多對話/匯出、監控、TTFT | ✅ | RAM/CPU 走 /proc |
| OpenAI 相容本地伺服器 | ✅ | 預設 127.0.0.1:1234 |
| 硬碟綁定硬跑 | ✅ | mmap/KV 落盤 |
| 無邊框自訂 titlebar | ❌ | Linux 用原生視窗邊框（WM 圓角/陰影/縮放/Snap） |
| 控制模式（Esc 熱鍵） | ❌ | Windows 專屬 |
| GPU 驅動強制安裝 | ❌ | Windows 安裝器專屬；Linux 驅動由發行版管理 |
| 自動更新 | ⚠️ | 下載新版 tar.gz 覆蓋；Windows 更新器不適用 |

## 建置
```sh
python3 app/linux/build_linux.py
```
產出 `dist-linux/LocalAI-Agent-linux-x86_64.tar.gz` + `.sha256`；
本機有 `appimagetool` 時另外產出 AppImage，沒有會明示未建置。
GitHub Actions 目前只有 Windows 安裝器 workflow，連接器無 workflows
修改權限，Linux asset 需人工以本腳本建置後上傳 release。
