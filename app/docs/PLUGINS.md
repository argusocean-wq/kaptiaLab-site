# 插件

插件放在 `app/plugins/<id>/`：`plugin.json`（id、name、version、description、tools 清單）加 Python 套件，套件提供 `get_tools()`、`TOOL_SCHEMAS`、`TOOL_DESCRIPTIONS`。啟用狀態存在 `%LOCALAPPDATA%\Kaptia\settings.json` 的 `plugins_enabled`，設定頁可開關；停用的插件工具不會載入 agent 工具清單。

## Roblox Studio

流程：告訴 agent 想做的遊戲功能即可，agent 會依序呼叫工具。

1. `roblox_status` 檢查 Studio 與連線。
2. `roblox_install_plugin` 把 `KaptiaRobloxBridge.lua`（含本機 bridge token）複製到 `%LOCALAPPDATA%\Roblox\Plugins`。
3. `roblox_open_studio` 啟動 Studio；在 Studio 工具列啟用 **Kaptia Bridge**。
4. `roblox_create_instance` / `roblox_set_properties` / `roblox_set_script_source` / `roblox_delete_instance` / `roblox_list_children` 建立與調整場景。

限制與安全：

- Bridge 只綁 `127.0.0.1`（預設 port 17654），每個請求需 token；指令與類別、屬性皆白名單，沒有任意 Luau eval。寫入 Script 的 `Source` 是遊戲邏輯本體，允許但僅限 Script/LocalScript/ModuleScript。
- 若 Studio 連不上 bridge，在 Game Settings > Security 開啟 **Allow HTTP Requests**，並確認 Kaptia Bridge 已啟用。工具逾時會如實回報未連線，不會假裝成功。
- 本機模型檔（FBX/OBJ/glTF）無法由插件直接匯入 Studio。`roblox_create_model_placeholder` 會建立同名同尺寸佔位 Part 並回報檔案路徑，仍需在 Studio 用 Home > Import 3D 手動匯入。

## Blender

- `blender_status` 偵測 Blender：環境變數 `KAPTIA_BLENDER_PATH`、設定檔 `blender_path`、PATH、常見安裝目錄。
- `blender_build_model` 以基本幾何（cube/sphere/cylinder/cone/torus/plane，含位置、縮放、旋轉、顏色）產生 bpy 腳本，用 `blender --background --python` 後台建模，匯出 FBX/OBJ/glTF 到工作區 `models/`（未設工作區時為 `%LOCALAPPDATA%\Kaptia\models`），回報輸出路徑與 log 摘要。
- `blender_render_model` 複雜建模＋打光渲染：`options` 可設燈光（SUN/POINT/SPOT/AREA、位置、能量、顏色）、相機（位置、旋轉、焦距）、解析度與渲染引擎（Eevee/Cycles），省略時用預設棚燈，輸出 PNG。
- 產生的腳本只含驗證過的數值與字串，不接受模型提供的任意程式碼。

## Forma（簡易建模）

- Forma 是為 AI agent 設計的 headless 宣告式建模引擎，經 Node.js 以 `npx -y forma-3d@0.4.6 eval` 呼叫（版本釘選，首次使用由 npx 下載，屬正常流程）。需要 Node.js 18 以上（含 npx）；套用模型或安裝流程會自動安裝 Node.js。
- `forma_status` 檢查 Node/npx 可用性；`forma_build_model` 接受 Forma-Pipe 腳本（例 `part = box(4, 2, 0.4) | cut(cyl(0.5, 1))`）或基本幾何規格（cube/cylinder），匯出 GLB/OBJ/STL；`forma_inspect` 檢查模型檔幾何資訊。
- forma-3d 為 GPL-3.0-or-later；Local AI Agent 僅以外部程序呼叫，不連結、不打包其程式碼。
- 匯出的 GLB/OBJ 匯入 Roblox Studio 沿用既有流程：`roblox_create_model_placeholder` 佔位＋Home > Import 3D 手動匯入。

## 建模路由（model_build）

建模任務優先用 `model_build`，依任務自動分流，結果回報使用的引擎與原因：

- **簡易建模 → Forma**：基本幾何、零件、道具、家具、布林切割/倒角等低複雜度任務。
- **複雜建模 → Blender**：打光、渲染、動畫、骨骼/綁定、粒子、複雜材質/UV、場景級（物件數超過 40）等任務；含打光/渲染需求時走 `blender_render_model` 輸出 PNG。
- `engine` 可指定 `forma` 或 `blender`，指定時遵從指定、不自動切換；`auto` 時 Forma 失敗或不可用會自動 fallback 到 Blender 並在結果標示 `fallback_from`。

## 控制模式（control）

AI 直接控制這台電腦的滑鼠與鍵盤。**預設關閉**，且有兩道閘門：插件本身預設停用（`default_enabled: false`），每次控制工作階段還必須在設定頁按「啟用控制模式」並確認後才開始；未啟用時所有 `control_*` 工具一律拒絕執行。

- **Esc 緊急停止**：控制期間全域監聽 Esc，按下立即停止、退出控制模式並取消排隊中的動作；設定頁的「停止控制」按鈕效果相同。agent 本身不可送出 Esc。
- **預設無法取得管理員權限**：以一般權限運行，不要求提權、不繞過 UAC。程式若以管理員權限啟動會拒絕啟用控制模式；前景視窗若需要管理員權限，控制會停止並回報，不會嘗試提權。
- 工具：`control_status`、`control_screen_info`（螢幕尺寸/游標）、`control_screenshot`（截圖存 BMP 並回報路徑；目前模型無法直接檢視圖片）、`control_mouse_move`、`control_mouse_click`（left/right/middle、1–3 連擊）、`control_mouse_scroll`、`control_key_type`（輸入文字）、`control_key_press`（按鍵/組合鍵，如 `ctrl+c`）。座標會驗證在螢幕範圍內，動作有最小間隔。
- 輸入經 Windows 原生 `SendInput`（ctypes）送出，不需額外依賴；僅支援 Windows。
- 每個動作寫入 `%LOCALAPPDATA%\Kaptia\control-log.jsonl`（時間、動作、座標）；輸入的文字內容**不記錄**，只記長度。

## 繪圖（drawing）

聊天中說「幫我畫一張夕陽下的海」即可。`draw_picture` 以本機程式化繪圖
（純 Python 場景/圖形/色塊，**非 AI 生圖模型**，無照片級細節）產生
1024×768 PNG，直接建立在你的電腦（預設 `文件/LAA`，可指定資料夾），
訊息中以檔案晶片呈現，點擊以系統程式開啟、右鍵開啟所在資料夾。
支援關鍵字場景：夕陽/夜晚/星空/月亮、太陽、山/雪山、海/湖、房子、
樹/森林、花、彩虹、城市、貓、愛心、雲。

## 自定義匯入插件

設定頁「匯入插件（zip）」或「匯入插件（資料夾）」可匯入自己的插件。
匯入前會顯示名稱、工具、**宣告權限與風險**並要求確認；匯入後複製到
`%LOCALAPPDATA%\Kaptia\plugins\<id>\` 並**預設停用**，勾選啟用（啟用時
再確認一次）、可刪除。內建插件不能刪除、只能停用。

> ⚠️ 插件是 Python 程式，啟用後**以你的權限執行**。`permissions` 只是
> 宣告說明、**不是沙箱隔離**。只匯入你信任來源的插件。

格式：資料夾（或 zip 根目錄 / zip 內單一資料夾）含 `plugin.json` 與
`__init__.py`。

```json
{
  "id": "hello_tool",
  "name": "範例工具",
  "version": "1.0.0",
  "description": "回傳一句問候",
  "tools": ["hello_greet"],
  "permissions": ["files.write"],
  "default_enabled": false
}
```

- `id` 小寫英數與底線，須與資料夾同名；`tools` 非空清單，只有列出的
  工具會註冊；`permissions` 只能是 `files.read`、`files.write`、
  `network`、`subprocess`、`clipboard`、`screen`、`input`，未知權限
  拒絕匯入。zip 路徑穿越（`../`、絕對路徑）整包拒絕，檔案數/大小有上限。

```python
def hello_greet(name: str = "") -> dict:
    return {"ok": True, "message": f"你好，{name or '朋友'}！"}

TOOL_SCHEMAS = {"hello_greet": {"name": str}}
TOOL_DESCRIPTIONS = {"hello_greet": "回傳一句問候"}

def get_tools() -> dict:
    return {"hello_greet": hello_greet}
```

工具回傳 JSON 可序列化 dict（含 `ok`）；參數欄位須與 `TOOL_SCHEMAS`
完全一致，AI 依 `TOOL_DESCRIPTIONS` 決定是否呼叫。
