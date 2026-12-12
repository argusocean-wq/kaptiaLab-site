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
- 產生的腳本只含驗證過的數值與字串，不接受模型提供的任意程式碼。
