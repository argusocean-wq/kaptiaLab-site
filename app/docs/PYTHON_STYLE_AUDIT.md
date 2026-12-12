# Python 風格稽核（第一輪）

本文件描述現況並規範後續小批次整理；不授權全專案強制格式化或大規模重寫。

## 專案慣例

- Python 模組與函式採 snake_case，類別採 PascalCase。
- 使用型別提示；簡單函式不必為了形式補上冗長 docstring。
- 註解保留設計原因、相容性與安全邊界；避免只重述程式碼。
- 對外契約、狀態轉換、檔案系統邊界及 Worker 網路策略不可為了精簡而弱化。
- 優先沿用現有模組語意，不新增泛用 utils/helpers 層。

## 敏感區域

### WebView bridge
檔案：`app/scripts/kaptia_webview.py`

Imports、空白與常數格式可逐區整理。fallback imports、UI callback 的例外處理及打包入口必須先確認兩種執行方式（直接執行與凍結安裝器）都正常，不可盲目抽象化或縮窄例外處理。

### 任務協調器與推論介面
檔案：`app/core_foundation/orchestrator.py`、`kaptia_inference/adapter.py`

生命週期錯誤處理、狀態轉換、Protocol 方法簽名與返回型別都是相容性契約，不可因風格整理而變更。

### Security 與 Sandbox
檔案：`security/audit.py`、`sandbox_workspace/manager.py`

欄位 allowlist、大小限制、路徑檢查、symlink/reparse-point 阻擋、原子寫入與清理條件均屬安全控制，不能當成冗餘程式碼刪除。Sandbox 的產品說明必須明確區分應用層工作區限制與 OS 層級程序隔離。

## 改動規則

1. 先整理純風格與低風險模組，每批限制在少數檔案。
2. 不任意重命名公開 API、bridge 方法、設定 key、事件名或序列化欄位。
3. 不移除例外處理，除非呼叫端已有等價處理並新增回歸測試。
4. 不對全專案套用 formatter 造成大量無關 diff。
5. 每批執行對應測試；Windows、WebView2、GPU 與 installer 行為仍須分別由 CI 或實機驗證。

## 後續建議

先處理測試覆蓋完整、非安全關鍵的模組。Bridge、推論生命週期、Sandbox 與安裝器應分開變更並各自驗證。
