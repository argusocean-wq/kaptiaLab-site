# Python 風格稽核（第一輪）

這份紀錄先描述現況，不把全專案強制格式化。後續實際改動採小批次，並以既有測試鎖住行為。

## 專案既有慣例

- Python 模組與函式以 snake_case 命名，類別採 PascalCase。
- 使用型別提示，但不要求每個簡單函式都補完整 docstring。
- 註解應保留設計原因、相容性與安全邊界；單純重述程式碼可以刪除。
- 對外契約、狀態轉換、檔案系統邊界與 Worker 網路策略不可為了「精簡」而弱化。
- 優先沿用現有模組語意，不新增泛用 utils / helpers 層。

## 已觀察到的風格落差

### 桌面 bridge

檔案：app/scripts/kaptia_webview.py

- 部分 imports 同列多個模組（例如 import json, os, subprocess, sys, threading），與其餘分行 import 不一致。
- 部分常數與賦值缺少空格（例如 APP_DIR=...、self.store=...），可依區塊逐步整理。
- fallback import 區塊大量重複；不應直接抽象化，需先驗證打包與直接執行兩種入口。
- 例外處理範圍較廣。UI bridge 有些例外是為了避免 WebView callback 中斷，但應逐處判斷；不能全域改成窄 catch。

### 任務協調器

檔案：app/core_foundation/orchestrator.py

- 命名與型別表達清楚，主流程沒有必要為了風格而重寫。
- 執行失敗與狀態轉換的 catch 是任務生命週期的一部分，需保留其語意與測試。

### 推論介面

檔案：kaptia_inference/adapter.py

- Protocol 的方法簽名已直接表達契約；不需要替每個方法添加冗長 docstring。
- 方法順序與返回型別是 adapter 相容性契約，重構時不可任意更動。

### 安全稽核與 Sandbox

檔案：security/audit.py、sandbox_workspace/manager.py

- 欄位 allowlist、檔案大小限制、路徑檢查、symlink 阻擋、原子寫入及清理條件屬安全控制，不列入「過度防禦」刪除範圍。
- Sandbox 文件已明確說明它不是 OS 層級程序隔離；這類限制說明應保留。

## 改動規則

1. 先改純風格（空白、imports、明顯重複但不改控制流程），每次限制在少數檔案。
2. 不重新命名公開 API、橋接方法、設定 key、事件名、序列化欄位或測試依賴的符號。
3. 不刪除例外處理，除非確認呼叫端已有等價處理並新增回歸測試。
4. 不對全專案套用 formatter 造成大量無意義 diff。
5. 每一批跑對應測試；Windows、WebView、CUDA 與打包行為仍需 CI／實機分別驗證。

## 下一批建議

從非安全關鍵、測試覆蓋較完整的 Python 模組做 imports 與格式整理；bridge、推論生命週期、Sandbox 與安裝器分開處理。

## Rebase and review note

This audit is rebased on the current Local AI Agent desktop branch. It is documentation guidance only; it does not authorize broad formatting changes or weaken security-sensitive behavior.
