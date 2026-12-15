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

## 量化與套用（LAA 自研引擎，自包含）

Local AI Agent 預設使用自研推論引擎（`app/scripts/laa_engine.py`，
GGUF 解析＋NumPy 向量化 Transformer），不依賴 llama.cpp、Ollama、
CUDA 或 PyTorch，Setup 也不再下載外部引擎。支援架構：llama
（Llama 3.x／Mistral／Dolphin／Hermes）、qwen2（Qwen2.5／DeepSeek
蒸餾）、qwen3；量化：F32／F16／BF16／Q8_0／Q4_0／Q4_1／Q5_0／
Q5_1／Q4_K／Q5_K／Q6_K（Q4_K_M、Q8_0、F16 目錄檔案皆涵蓋）。
未支援者（Gemma、Phi、MoE、SentencePiece tokenizer 等）自動改走
備援引擎 llama.cpp（此時才下載釘選版本並驗證 SHA-256）並在狀態列
標示「備援引擎（llama.cpp）」，不假裝由自研引擎運行。自研引擎為
CPU 推論，大模型速度可能低於 llama.cpp；生成時狀態列即時顯示
token/s，結束顯示平均。選卡片後選量化
版本（4-bit Q4_K_M／8-bit Q8_0／不量化 F16），按「套用模型」自動
下載 GGUF 模型（顯示進度、可續傳）→ 就緒，直接聊天。預設 CPU 推論
相容性最高；推理模型思考長度受限、串流顯示，生成中可按停止。
Ollama 降為選用後端：聊天本地模型清單同時列內建已下載 GGUF 與
Ollama 本地模型並標示來源；自訂 Ollama 名稱（如 `llama3.2:3b`）
走 Ollama，無對應者走 Transformers 備援。聊天錯誤只顯示簡潔狀態，
細節寫入本機 log。

## Node.js

套用模型時會檢查 Node.js（插件／工具的運行環境）；缺失時以
winget 靜默安裝 Node.js LTS（`OpenJS.NodeJS.LTS`）並複查。安裝
失敗會在介面回報，但不阻擋模型設定儲存；winget 安裝後 PATH
可能需要重新啟動 Local AI Agent 才生效。
