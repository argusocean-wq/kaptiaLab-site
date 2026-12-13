# 模型選擇介面

設定頁的本機模型以卡片網格呈現，每張卡顯示模型名、開發商（例如
阿里巴巴）、Hugging Face 上傳用戶、下載量、參數量、授權、標籤
（官方／非官方／去限制／需接受授權／會中文／推理等）與依量化版本
預估的 VRAM。篩選：全部、會中文、思考能力強、推薦（依偵測到的
GPU VRAM；官方推薦與整體推薦分開標示）、官方、非官方。

## 即時資料與離線降級

開啟設定頁時，後端以 HTTPS 只連 `huggingface.co` API 抓取公開
metadata（下載量、likes、上傳用戶、更新時間），不下載模型權重。
結果快取於本機 6 小時。介面會標示資料來源：即時、快取（含時間）
或離線內建目錄（下載量未知），不假裝即時。

## 量化與套用（Ollama 式體驗）

選卡片後選量化版本（4-bit Q4_K_M／8-bit Q8_0／不量化 F16），按
「套用模型」後自動完成：安裝模型運行環境 Ollama（缺失時 winget
靜默安裝 `Ollama.Ollama`）→ 下載模型（GGUF，顯示進度）→ 就緒，
可直接聊天。GPU 能用就用、不能用自動 CPU，不需要處理 CUDA 或
PyTorch 環境。目錄模型對應 Ollama 官方庫或 Hugging Face GGUF
（`hf.co/...`）；所選量化標籤不存在時自動改用預設版本並標示。
自訂模型 ID 可直接填 Ollama 名稱（如 `llama3.2:3b`）；無 Ollama
對應的自訂模型走 Transformers 備援（自動 CPU/GPU 降級）。聊天
錯誤只顯示簡潔狀態，細節寫入本機 log，不丟 RuntimeError 給使用者。

## Node.js

套用模型時會檢查 Node.js（插件／工具的運行環境）；缺失時以
winget 靜默安裝 Node.js LTS（`OpenJS.NodeJS.LTS`）並複查。安裝
失敗會在介面回報，但不阻擋模型設定儲存；winget 安裝後 PATH
可能需要重新啟動 Local AI Agent 才生效。
