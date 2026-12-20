# Local AI Agent — 更新說明（各版本）

每版發布前，請把新版說明加到本檔最上方（最新在前），並同步 `docs/release-notes/<版本>.md` 與 `release-notes.json`（官網顯示）。GitHub release 說明由 workflow 以本檔為 body 產生。

## v2.67（2026-12-19）介面圖示修正：標準齒輪、標題列精簡、主題切換圖示
介面圖示修正：側邊欄設定改為標準齒輪圖示（不再像太陽），與其他側邊欄圖示同為 1.5px 線條 SVG；標題列移除標題前的圓點與後面的「/」及模型名，只保留目前頁面標題（如「設定」），並移除標題列中重複的設定圖示，改放獨立的太陽／月亮主題切換圖示，與設定齒輪明顯區隔，點擊直接切換淺色／深色並與設定頁主題下拉同步。視窗控制（最小化／最大化／關閉）統一為同尺寸、同粗細的線條 SVG 並加上 hover 效果（關閉為紅底）。側邊欄圖示加上 tooltip，選取中項目改為明顯的背景高亮。桌面版與官網預覽同步，全部圖示為 SVG、不用 emoji，配色、圓角與間距不變。限制：僅視覺與圖示調整，功能不變；Windows 實機待驗證。版號 v2.67 為推估。
Interface icon fixes: the sidebar Settings icon is now a standard gear (no longer sun-like), a 1.5px line SVG matching the other sidebar icons. The title bar drops the dot before the title, the "/" and model name after it, keeping only the current page title (e.g. "Settings"), and the duplicated settings icon in the title bar is replaced by a distinct sun/moon theme toggle that switches light/dark and stays in sync with the theme dropdown in Settings. Window controls (minimize/maximize/close) are unified as same-size, same-weight line SVGs with hover states (red for close). Sidebar icons gain tooltips and the selected item gets a clear background highlight. Desktop and website preview are in sync; all icons are SVG, no emoji, colours/radii/spacing unchanged. Limits: visual/icon changes only, behaviour unchanged; Windows verification pending. Version v2.67 estimated.

## v2.65（2026-12-19）C 推論核心第一階段＋程式風格重構第一批
逐步把核心用 C 語言重寫，第一階段：新增 LAA 自研 C 推論核心（app/native/laa_core.c，不依賴 llama.cpp），涵蓋量化解碼（Q4_K/Q5_K/Q6_K/Q8_0/Q4_0/Q4_1/Q5_0/Q5_1/Q2_K/Q3_K/IQ4_NL/IQ4_XS/F16/BF16/F32）、融合量化矩陣乘法、RMSNorm/LayerNorm/RoPE/softmax/SwiGLU/GELU 與單 token 注意力。
Python 引擎經 ctypes 自動載入 C 核心；找不到、建置失敗或執行出錯時自動退回 Python 路徑，聊天不中斷。安裝時會嘗試用本機編譯器（MSVC/MinGW/gcc/clang）建置，失敗只記錄不擋安裝。
程式風格重構第一批：核心模組移除裝飾分隔線、精簡說明式 docstring/註解，行為不變；後續批次清單見 app/docs/CODE_STYLE_REFACTOR.md。
限制：C 核心目前只有 CPU 後端，CUDA 僅有介面骨架、尚未實作，GPU 加速仍未支援；權重已快取的小模型速度與原版相近，未快取/硬碟串流權重較快；Windows 實機待驗證。版號 v2.65 為推估。
Gradual C rewrite, phase 1: LAA's own C inference core (app/native/laa_core.c, no llama.cpp) covering quantized dequantization (Q4_K/Q5_K/Q6_K/Q8_0/Q4_0/Q4_1/Q5_0/Q5_1/Q2_K/Q3_K/IQ4_NL/IQ4_XS/F16/BF16/F32), fused quantized matmul, RMSNorm/LayerNorm/RoPE/softmax/SwiGLU/GELU and single-token attention.
The Python engine loads it via ctypes automatically; if it is missing, fails to build or errors, inference falls back to the Python path and chat continues. Setup tries to build it with a local compiler (MSVC/MinGW/gcc/clang); failure is logged, never blocks install.
Code-style refactor batch 1: decorative separator comments removed and explanatory docstrings/comments trimmed in core modules, behaviour unchanged; later batches are listed in app/docs/CODE_STYLE_REFACTOR.md.
Limits: CPU backend only; CUDA is an interface skeleton, not implemented, so GPU acceleration is still unsupported. Small models with cached weights run at about the previous speed; uncached/disk-streamed weights are faster. Windows verification pending. Version v2.65 estimated.

## v2.63（2026-12-19）直接建立在你的電腦＋繪圖插件＋自定義匯入插件
刪除「本地文件」分頁與檔案預覽抽屜：你下指令要求的東西直接建立在你的電腦裡（預設 文件/LAA 資料夾，或你指定的資料夾），完成時白話顯示建立位置，訊息中的檔案晶片點擊直接以系統程式開啟、右鍵開啟所在資料夾，可執行檔案開啟前仍需確認。
新增繪圖插件：聊天中說「幫我畫一張…」即在本機程式化繪圖（場景/圖形/色塊，非 AI 生圖模型，無照片級細節）產生 PNG 直接建立在你的電腦，以圖片檔案晶片呈現。
新增自定義匯入插件：設定頁可匯入插件資料夾/zip，匯入前顯示宣告權限與風險確認，預設停用待啟用，可啟用/停用/刪除；zip 路徑穿越會拒絕。插件以你的權限執行，權限宣告不是沙箱隔離，只匯入信任來源。範例格式見 app/docs/PLUGINS.md。
限制：繪圖為簡單插圖品質；Windows 實機待驗證。版號 v2.63 為推估。
Removed the Local Documents tab and the in-app file preview drawer: things you ask for are created directly on your computer (Documents/LAA by default, or a folder you name), the completion message states where, and file chips open directly in your system program (right-click opens the folder); executables still need confirmation.
New drawing plugin: ask in chat to draw something and a PNG is produced locally with programmatic drawing (scenes/shapes, not an AI image model, no photo-level detail) and created directly on your computer as a clickable file chip.
New custom plugin import: import a plugin folder/zip from Settings with declared permissions and a risk confirmation shown first; imported plugins start disabled and can be enabled/disabled/deleted; zip path traversal is rejected. Plugins run with your rights — permission declarations are not a sandbox — so only import trusted sources. See app/docs/PLUGINS.md for the format.
Limits: drawings are simple illustrations; Windows verification pending. Version v2.63 estimated.

## v2.61（2026-12-19）檔案可點擊開啟＋精美圖標
聊天訊息中的檔案路徑與檔名自動變成可點擊晶片，帶依副檔名的精美 SVG 圖標（程式、JSON、文件、圖片、壓縮檔、執行檔等各有顏色）；點擊在 app 內開啟右側檢視（文字與圖片預覽），並可改以系統程式開啟或開啟資料夾，可執行檔案開啟前需確認。側欄與官網預覽圖標統一為 SVG 線條圖標。限制：找不到的檔案會顯示原因；大檔僅預覽開頭；Windows 實機待驗證。版號 v2.61 為推估。
File paths and filenames in chat messages become clickable chips with refined per-extension SVG icons (code, JSON, documents, images, archives, executables, each colour-coded); clicking opens an in-app viewer (text and image preview) with open-in-system-program and open-folder actions, and executables require confirmation before opening. Sidebar and website-preview icons are unified as SVG line icons. Limits: missing files show a reason; large files preview only the beginning; Windows verification pending. Version v2.61 estimated.

## v2.59（2026-12-19）Antigravity 風格版面（原白色色調）
- 介面版面改為 Antigravity 風格質感（寬鬆浮動面板、膠囊按鈕、大圓角卡片、細線邊框、輕陰影、幾何無襯線標題），色調保留 LAA 原本白色基調不變；桌面版與官網預覽同步，深色模式保留可切換。限制：僅視覺版面調整，功能與操作不變；Windows 實機待驗證。版號 v2.59 為推估。

## v2.57（2026-12-19）追 Hermes 第一批：技能、排程任務、MCP client
- 追 Hermes 第一批：技能系統（SKILL.md 程序檔，設定頁建立/啟用/刪除，聊天輸入 /技能名稱 啟用、觸發詞自動套用，更新自動升版並保留歷史版本，由任務建立的草稿技能預設停用待確認）；排程任務（Cron 五欄或間隔分鐘，設定頁新增/啟停/立即執行/刪除，到時間以本地模型執行並把結果寫入目前對話與排程紀錄）；MCP client（設定頁新增本機 stdio MCP 伺服器、列出工具、逐次確認後呼叫工具；LAA 原有的 MCP server 不變）。官網預覽同步示範卡。限制：排程僅在 LAA 開啟時執行、關閉期間不補跑（尚無背景常駐服務）；技能為程序指引不執行程式碼，自動建立/自我改進技能尚待後續；MCP 僅支援 stdio（HTTP/OAuth 未做），伺服器以使用者權限執行；多平台訊息閘道（Telegram/Discord 等）尚未實作；Windows 實機待驗證。版號 v2.57 為推估。

## v2.55（2026-12-19）模型無法回應自動修復
- 修復「模型暫時無法回應」：首次使用未選模型時自動下載預設小模型（Qwen3 4B Instruct）直接聊天；模型檔案損壞自動隔離並重新下載；引擎不支援或載入失敗自動切換已下載的可用模型或預設模型；Ollama 無法使用時改走內建引擎；全部自動修復失敗時顯示白話原因（網路／磁碟／授權／記憶體等）與「一鍵修復」按鈕，修好後自動重送訊息，不再只顯示「稍後再試」。限制：預設模型首次下載約 2.5GB 需網路；Windows 實機待驗證。

## v2.53（2026-12-19）每次開啟自動檢查最新版本
- 每次開啟 app 自動檢查最新版本：桌面版啟動即向 GitHub 查詢最新 release（移除每日節流），已是最新版本不提示、不更新；有新版才顯示更新提示並可一鍵下載驗證安裝；檢查失敗安靜略過不擋使用；忽略版本後同版不再提示、更新版仍會提示。Linux 版共用同一介面同樣檢查；手機 dev 開啟時顯示最新版本標示，更新需至官網下載（dev 限制）。限制：實際更新安裝待 Windows 實機驗證。

## v2.51（2026-12-19）APK dev 與 IPA dev
- 新增 APK dev 與 IPA dev（Android/iOS 開發版）：Kotlin/WebView Android 專案與 SwiftUI/WKWebView Xcode 專案，共用聊天介面連線桌面 LAA 本地伺服器（/v1/models、/v1/chat/completions 串流）；官網下載區新增 APK dev / IPA dev 入口，同樣須勾選同意 EULA 並標示開發版警告。限制：手機端無裝置端推論；APK 為 debug 簽章、IPA 須 Apple 簽章才能安裝；本機無 Android SDK/Xcode 尚未實際建置驗證，檔案需建置後人工上傳。

## v2.49（2026-12-19）AMD 驅動修復
- AMD 驅動修復：移除不存在的 winget 套件 ID，改走 amd.com 官方 Auto-Detect 安裝程式，即時抓取、驗證 AMD 簽章才執行，失敗警告＋官方連結，不假裝成功。
- 限制：實際驅動安裝與 UAC 待 Windows 實機驗證；GPU 加速仍未支援（CPU 推論）。

## v2.47（2026-12-19）引擎相容性擴充、GPU 佔用率與模型卡、Linux 版
- 自研引擎相容性擴充：新增 gemma/gemma2/gemma3、phi3、qwen2moe/qwen3moe 與 llama MoE、starcoder2、stablelm、olmo/olmo2、granite、internlm2、minicpm 架構，SentencePiece tokenizer，Q2_K/Q3_K/IQ4_NL/IQ4_XS 量化；高速路徑自動探測（einsum/BLAS）與融合運算，附 benchmark 工具與相容性文件。8 個真實小模型實測正確；覆蓋率量測（HF 前 200 名下載量加權下界 68.0%、可分類內 90.4%）誠實標示，尚未宣稱達 90%，GLM/gpt-oss/Hunyuan 等仍不支援並以白話說明。
- GPU 佔用率設定：設定頁滑桿預設 30%、可調 10–100% 並保存；系統監控顯示目標與實際佔用（NVIDIA 經 nvidia-smi，取不到標示不可用）。
- 模型卡升級仿 LM Studio：圖標、下載量、收藏量、參數量、量化與檔案大小、Context、架構、授權、發布者與原版廠商分開顯示；HF 即時 metadata（快取／離線標示），官方／非官方／去限制分開標示；官網預覽同步。
- Linux 版：pywebview GTK/WebKitGTK（Qt 備援）啟動器，資料存於 ~/.local/share/Kaptia；引擎聊天、HF 模型下載、多對話、本地伺服器、硬碟硬跑在 Linux 可用；本地建置腳本產出 LocalAI-Agent-linux-x86_64.tar.gz + SHA-256（有 appimagetool 時另產 AppImage，沒有會明示未建置）；官網下載區新增 Linux 版，同樣須勾選同意 EULA 才可下載。
- 限制：GPU 推論路徑未完成（CPU 推論），佔用率目前僅保存設定供 GPU 路徑換算 layer offload，尚未實際控制 GPU，推論速度尚未達 LM Studio 90%（需自研 CUDA 路徑）；AMD／Intel 實際佔用不可用；Linux 使用原生視窗邊框，控制模式與 GPU 驅動強制安裝為 Windows 專屬，尚無 Linux CI 建置 workflow、Linux asset 需本地建置上傳，GUI 需發行版 GTK/WebKitGTK 套件；待 Windows 與 Linux 桌面實機驗證。

## v2.45（2026-12-18）安裝時強制安裝 GPU 官方驅動
- Setup 偵測顯卡（NVIDIA／AMD／Intel 型號與驅動版本／日期）：有顯卡但驅動缺失、損壞或過舊時，自動下載該廠商官方驅動並安裝、安裝後複查；驅動已正常不重裝；沒偵測到實體顯卡才跳過並標示 CPU 模式。
- 官方來源驗證：只允許廠商官方網域（NVIDIA 目錄解析 WHQL 驅動包並驗簽章；Intel 經 winget 官方套件；AMD 的 winget 套件 ID 經實查不存在，本版 AMD 路徑會失敗並回報官方下載連結，修復排入後續版本），UAC 管理員確認由系統跳出、不繞過。
- 驅動安裝失敗明確回報原因與官方下載連結，LAA 繼續安裝不無聲失敗，重新執行 Setup 可重試。
- 限制：Intel 無穩定最新驅動直連，經官方 Driver & Support Assistant 更新，複查未完成會明示待完成；筆電／AIO 可能需 OEM 驅動；GPU 加速仍未支援（CPU 推論），驅動實際安裝與 UAC 待 Windows 實機驗證。

## v2.41（2026-12-18）Hermes 風格 UI、無邊框視窗與 EULA 把關
- 桌面介面改為 Hermes 風格：80px 左側 icon rail、圓角 workspace card、48px chat bar，官網預覽同步。
- 主視窗無邊框：隱藏預設標題列，頂部 40px 拖曳區（雙擊最大化/還原）、自訂最小化/最大化/關閉、8 向邊緣縮放。
- EULA 授權把關：官網下載前須勾選同意，安裝器未同意不能安裝；同意版本會記錄，更新同版本不重複詢問。
- 限制：EULA 為草稿版本（2026-12-17-draft），未經法律審閱；無邊框下 Windows 11 原生圓角/陰影不保證保留，實際外觀待 Windows 實機驗證。

## v2.39（2026-12-17）多對話管理與硬體監控（LM Studio 同等階段 D）
- 多對話：新增/切換/刪除（需確認）/搜尋/匯出 Markdown・JSON，舊單對話自動遷移不遺失。
- 硬體監控：RAM/CPU 即時占用、LAA 程序記憶體、模型記憶體估算，取不到標示不可用、無假數據。
- TTFT 首 token 時間與 token/s 統計顯示。
- 限制：GPU 加速與 vision 附件尚未支援；監控數值待 Windows 實機驗證。

## v2.37（2026-12-17）OpenAI 相容本地伺服器（階段 C）
- 本地伺服器：GET /v1/models、POST /v1/chat/completions（含 SSE 串流）、/v1/completions。
- 預設僅綁 127.0.0.1:1234，對外開放需明確開啟並警告；可選 API key。
- 設定頁伺服器卡：啟停、port、curl 範例、請求日誌（不記錄內容）。
- 限制：prompt_tokens 為估算；不支援 n>1、tools、圖片與 CORS；待 Windows 實機驗證。

## v2.35（2026-12-17）載入控制、參數面板與硬碟硬跑（階段 B）
- 模型載入/卸載/狀態、context 長度與執行緒設定，設定會保存。
- 參數面板：temperature/top-p/top-k/repeat penalty/max tokens/seed/system prompt 與 chat template 檢視/覆寫，參數實際傳入引擎。
- 硬碟綁定硬跑：顯卡/記憶體不足時以 mmap 逐層串流權重、KV cache 落盤，自動/強制/關閉可選，附 SSD/HDD 速度提示。
- 限制：GPU 加速尚未支援（CPU 推論）；硬碟模式速度明顯較慢，傳統硬碟大模型可能低於 1 token/s；待 Windows 實機驗證。

## v2.33（2026-12-16）Hugging Face 模型探索與下載管理（階段 A）
- HF GGUF 關鍵字搜尋、量化檔案清單（大小/標籤/SHA）、架構支援提示，官方/非官方/去限制標示分開。
- 任意模型下載：進度/取消/斷點續傳/大小與 SHA 驗證/磁碟空間檢查。
- 本地模型管理：清單、大小、來源、刪除確認、總用量、開啟資料夾。
- 限制：Gemma/Phi 等架構自研引擎不支援，會明示並可改用 Ollama；待 Windows 實機驗證。

## v2.31（2026-12-16）自研推論引擎與 token/s，移除 llama.cpp
- 自研 GGUF 推論引擎（llama/qwen2/qwen3 架構），llama.cpp 完全移除，Setup 不再下載外部引擎。
- 聊天即時顯示 token/s 與最終平均速度。
- 不支援的模型（Gemma/Phi/MoE 等）以白話說明原因，Ollama 為標示來源的選用後端。
- 限制：CPU 推論，速度不及原生引擎，大模型較慢；GPU 加速未支援；待 Windows 實機驗證。

## v2.29（2026-12-13）內建引擎與思考卡死修復
- 內建 llama.cpp 引擎由 Setup 下載，下載、打開、選模型即可用（此路線已於 v2.31 由自研引擎取代）。
- 思考卡死修復：串流輸出、reasoning 上限、停止按鈕、不外漏系統提示。
- 主題/設定控制合併為單一入口（頂欄齒輪）。

## v2.26（2026-12-13）聊天品質修復與更新提示
- 快速模式不再套用固定回覆模板，普通聊天不進工具迴圈，Markdown 正確渲染。
- 每日檢查新版本並顯示更新提示，可略過該版本（v2.26 以前版本需先手動更新一次）。

## v2.24（2026-12-13）本地模型選擇器
- 「快速」旁新增本地模型下拉，列出本機已下載模型並可即時切換，未下載者明示標籤。

## v2.22（2026-12-13）Ollama 優先運行（後由自研引擎取代）
- 自動連接本機 Ollama，下載、打開、選模型即可用；舊驅動/CUDA 只警告不阻擋（此路線已於 v2.31 取代）。

## v2.20（2026-12-13）對話泡泡與控制模式
- 使用者訊息改為右側泡泡，AI 回覆在左側。
- 控制模式：AI 可操作電腦，Esc 緊急停止，預設無管理員權限、不繞過 UAC。
- 限制：控制模式截圖模型尚不能直接檢視；待 Windows 實機驗證。

## v2.18（2026-12-12）輸入區樣式
- 圓形送出按鈕、「快速」膠囊圓角、輸入框大圓角、深色模式下拉選單、純齒輪設定按鈕，官網預覽同步。

## v2.16（2026-12-12）Forma/Blender 建模路由
- 簡易建模自動用 Forma，打光/渲染等複雜工作用 Blender，可手動指定，fallback 會說明原因。
- 限制：Forma 僅支援 cube/cylinder 規格轉換。

## v2.14（2026-12-12）卡片式模型選擇
- 模型卡片與篩選（會中文/思考能力強/推薦/官方/非官方），顯示開發者、上傳者與 HF 下載數（即時/快取/離線明示）。
- 套用模型時自動安裝 Node.js（缺失時）。

## v2.12（2026-12-12）安裝前環境檢查
- Setup 先檢查系統/磁碟/網路/Python/GPU 驅動/VC++/WebView2 等，缺失項目自動補齊並複查，驅動不靜默安裝。

## v2.10（2026-12-12）插件系統、Roblox 與 Blender
- 插件系統與設定開關；Roblox Studio bridge（本機 token 驗證、白名單）；Blender headless 建模與渲染。
- 限制：Roblox 本地模型檔需使用者手動 Import 3D，插件不會假裝匯入成功。

## v2.08（2026-12-12）Setup 終端閃窗修復
- 所有子程序以無視窗方式執行，Setup 不再閃出終端視窗，附回歸測試。

## v2.06（2026-12-12）簡潔介面與新圖標
- 介面文案精簡（只留任務必需資訊）；L+圓點圖標改為建置時程式產生。

## v2.00（2026-12-12）Local AI Agent 品牌與模型目錄
- 使用者可見品牌改為 Local AI Agent（內部識別保留相容性，更新路徑不中斷）。
- 更新器支援 vMAJOR.MINOR 與舊標籤；模型目錄上線，官方/非官方分開標示。

## Installer and validation
- Windows Setup is rebuilt from the current application source; CI gates cover compilation, regression tests, embedded archive checks, PE validation and SHA-256 generation.
- 下載檔案：`Kaptia-Setup.exe` 與 `Kaptia-Setup.exe.sha256`。
