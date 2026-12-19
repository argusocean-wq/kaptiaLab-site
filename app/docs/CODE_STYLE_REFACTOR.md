# 程式風格重構（分批，行為不變）

目標：務實可維護、同事能快速接手。命名簡短自然；註解只寫不直觀處的
「為什麼」；不用裝飾分隔線；最直接解法優先，不過度抽象/helper；
不加沒要求的功能與多餘 try-catch。每一批只動一類問題、測試全過才算完，
不一次全改。

## 盤點（2026-12-19，app/ 非測試 Python，125 檔）

| 問題 | 最明顯的檔案 |
|---|---|
| 裝飾分隔線註解 | plugins/control（12）、laa_engine（6）、local_server（6）、kaptia_webview（5），全專案共 40 處 |
| 說明式 docstring 堆砌 | laa_engine（101 行）、gpu_driver（68）、local_server（54）、environment_preflight（48） |
| 過多 `except Exception` | kaptia_webview（123）、windows_dependencies 類安裝流程、kaptia_attach（11）、kaptia_agent_loop（11） |
| 過長函式名（>28 字元） | windows_dependencies（4）、gpu_driver（2），其餘零星 |
| 檔案過大 | kaptia_webview（1958 行）、laa_engine（2167 行，含 C 核心接線後） |

## 第一批（v2.65，已完成）

- 移除全專案裝飾分隔線（有標籤的改成普通一行註解），11 檔
- 精簡核心模組 module docstring：laa_engine、gpu_driver、
  environment_preflight、local_server（保留政策/限制/安全邊界，
  砍掉重述與教學式說明）
- 新程式碼（C 核心、laa_core 橋接、build_core）直接照此風格寫
- 行為不變：只動註解/docstring，相關測試全過

## 後續批次（排隊，未排程）

1. kaptia_webview：123 處 `except Exception` 逐一分類——真的會發生的
   留下並縮小範圍，防禦性吞錯的改成明確處理；同時評估拆檔
   （1958 行，依設定頁/聊天/插件切），拆檔需先補行為測試。
2. laa_engine：函式級 docstring 精簡（只留為什麼/限制）；2167 行
   依 GGUF 解析/tokenizer/模型前向拆模組，公開 API 不變。
3. 過長命名：windows_dependencies、gpu_driver 等內部函式改短名
   （只改內部使用、grep 確認無外部引用才動）。
4. helper 審查：只用一次的 helper 內聯回呼叫處；過度抽象的
   adapter/protocol 層評估是否真的有第二個實作。
5. installer（webview_installer 1 空格縮排等歷史格式）：統一格式
   需整檔重排，單獨一批並跑安裝器測試，避免混在功能變更裡。
6. 前端（index.html / app/ui）：內嵌 JS 的說明式註解與過長命名，
   同原則分批處理。

每批完成後更新本檔：範圍、測試結果、剩餘清單。
