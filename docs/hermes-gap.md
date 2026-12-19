# Hermes Agent 對照與差距（2026-12-19，LAA v2.55 → v2.57 推估）

查證來源：Hermes Agent 官方 repo/文件彙整（NousResearch/hermes-agent，MIT）：
技能自我建立/改進、bounded memory（MEMORY.md/USER.md）＋ SQLite FTS5 session
search、多平台訊息閘道（Telegram/Discord/Slack/WhatsApp 等 20+）、cron 排程
（常駐 gateway 執行並投遞到聊天平台）、delegate_task 子代理（隔離 context、
預設 3 並行）、MCP client（stdio/HTTP、OAuth）＋ MCP server、瀏覽器自動化、
終端後端/沙盒、context compression、多 provider、ACP IDE 整合、語音。

標示：COMPLETE＝實作＋驗收通過；IMPLEMENTED＝程式完成、驗收未完；
PARTIAL＝部分；NOT IMPLEMENTED＝未做；NOT TESTED＝未實測。

| 能力 | Hermes | LAA 現況 | 標示 |
|---|---|---|---|
| 本地模型/自研引擎 | 多 provider（API/Ollama） | 自研 GGUF 引擎、HF 探索下載、硬碟硬跑 | IMPLEMENTED（GPU 加速未做） |
| Skills | 自我建立/改進、agentskills.io、slash command | v2.57：SKILL.md 建立/啟用/刪除、/名稱 啟用、觸發詞自動套用、更新升版保留歷史、任務草稿預設停用 | IMPLEMENTED（自動建立/自我改進未做） |
| 排程任務 | cron＋自然語言、常駐投遞 | v2.57：cron/間隔、設定頁管理、結果入對話與紀錄 | PARTIAL（僅 app 開啟時執行，無常駐服務/平台投遞） |
| MCP client | stdio/HTTP、OAuth | v2.57：stdio client、工具清單、逐次確認呼叫 | PARTIAL（HTTP/OAuth 未做） |
| MCP server | 有 | 桌面 bridge MCP server（submit_task） | IMPLEMENTED |
| 子代理委派 | delegate_task 隔離、並行 | 角色子代理循序執行（planner/implementer/reviewer/researcher） | PARTIAL（本地單模型不並行，避免執行緒不安全） |
| 長期記憶 | MEMORY.md/USER.md 上限＋FTS5 全文搜尋 | 記憶事實庫＋封存搜尋＋多對話搜尋 | PARTIAL（無 FTS5 索引、無自動整理 nudge） |
| 多平台訊息閘道 | 20+ 平台、allowlist/pairing | 無；手機 dev 連桌面伺服器 | NOT IMPLEMENTED |
| 瀏覽器自動化 | CDP 瀏覽器工具 | 控制模式（桌面控制，Esc 停止） | PARTIAL（非瀏覽器專用工具） |
| 終端/沙盒執行 | 多終端後端、核准閘門 | 工作區沙盒（讀/提案寫入/批准套用）、core P0 隔離（未接產品） | PARTIAL |
| Context 管理 | compression、session lineage | 歷史上限裁剪、記憶 context 注入 | PARTIAL |
| 語音 | 語音轉錄/回覆 | 無 | NOT IMPLEMENTED |
| IDE 整合 | ACP（VS Code/Zed/JetBrains） | VS Code 擴充（既有） | PARTIAL |
| UI | CLI/TUI、桌面、dashboard | Hermes 風格桌面、官網預覽、Linux、手機 dev | IMPLEMENTED |

下一批建議（依價值）：1) 排程常駐化（Windows 工作排程器/服務＋結果通知）；
2) 記憶 FTS5 索引＋自動整理；3) 技能自動草稿（複雜任務後產生、使用者核准）；
4) MCP HTTP transport；5) 訊息閘道先做 Telegram 單平台（allowlist 預設拒絕）。
