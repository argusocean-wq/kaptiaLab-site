"""Fast and deep task execution policies for Local AI Agent chat.

Deep mode is deliberately transparent: model self-review is not represented as an
executed test. Only externally supplied validator results may count as passed/failed.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Callable, Any

MODES = ("fast", "deep")


@dataclass
class TestReport:
    passed: list[str]
    failed: list[str]
    pending: list[str]

    @property
    def total(self) -> int:
        return len(self.passed) + len(self.failed) + len(self.pending)

    def render(self) -> str:
        return (
            f"測試項目：{self.total} 項｜通過：{len(self.passed)}｜"
            f"未通過：{len(self.failed)}｜尚未執行：{len(self.pending)}\n"
            + _section("通過", self.passed)
            + _section("未通過", self.failed)
            + _section("尚未執行", self.pending)
        )


def _section(title: str, items: list[str]) -> str:
    body = "\n".join(f"- {item}" for item in items) if items else "- 無"
    return f"\n[{title}]\n{body}\n"


def normalize_mode(value: str) -> str:
    value = value.strip().lower()
    aliases = {"quick": "fast", "快速": "fast", "深度思考": "deep", "deep-thinking": "deep"}
    value = aliases.get(value, value)
    if value not in MODES:
        raise ValueError("模式只支援 fast 或 deep。")
    return value


def fast_prompt(user_request: str) -> str:
    """Fast mode sends the request as-is.

    Wrapping every turn in format instructions made small local models
    parrot a fixed template instead of answering.  Conversation policy
    already lives in the system prompt; nothing is added here.
    """
    return user_request


# --- Tool routing -----------------------------------------------------------
# Ordinary chat must never enter a plugin tool loop: a bare keyword such as
# "Blender" or "建模" in a question is not a request to operate anything.
# A tool intent needs both a target and an explicit action/request verb.

_PLUGIN_TARGETS = ("roblox", "blender", "forma")
_PLUGIN_ACTIONS = (
    "打開", "開啟", "啟動", "建立", "新增", "加入", "做一個", "做個", "製作",
    "建模", "渲染", "打光", "匯出", "匯入", "刪除", "移除", "設定", "修改",
    "調整", "寫腳本", "寫一個腳本", "放一個", "生成", "產生", "幫我做",
    "open", "create", "add", "build", "make", "render", "export", "import",
    "delete", "remove", "model a", "model an", "model the",
)
_QUESTION_CUES = ("什麼是", "是什麼", "介紹", "解釋", "為什麼", "怎麼", "如何",
                  "what is", "explain", "why", "how does", "how do")
_GITHUB_TARGETS = ("github", "repository", "repo", "pull request", "branch",
                   "commit", "git 倉庫", "儲存庫", "程式庫")
_GITHUB_ACTIONS = (
    "接手", "讀取", "查看", "檢視", "看看", "分析", "修改", "編輯", "提交",
    "建立", "檢查", "列出", "更新", "修復", "修正", "修好", "新增", "添加",
    "補上", "開發", "寫入", "合併", "推送",
    "read", "check", "fix", "create", "merge", "push", "list", "review",
)
_CONTROL_ACTIONS = ("幫我點", "幫我按", "幫我打字", "點擊", "按下", "輸入",
                    "滑鼠移到", "移動滑鼠", "截圖", "控制電腦", "操作電腦",
                    "click", "type", "screenshot")


def tool_intent(user_text: str, *, control_active: bool = False) -> str | None:
    """Return "github" | "plugin" | "control" for explicit tool requests.

    Returns None for ordinary conversation, including questions that
    merely mention a tool or a modeling term.
    """
    text = str(user_text).casefold().strip()
    if not text:
        return None
    is_question = any(cue in text for cue in _QUESTION_CUES)
    if control_active and any(term in text for term in _CONTROL_ACTIONS):
        return "control"
    if (any(term in text for term in _GITHUB_TARGETS)
            and any(term in text for term in _GITHUB_ACTIONS)
            and not (is_question and "幫我" not in text)):
        return "github"
    if any(term in text for term in _PLUGIN_TARGETS):
        if is_question and "幫我" not in text and "請" not in text:
            return None
        if any(term in text for term in _PLUGIN_ACTIONS):
            return "plugin"
        return None
    # Direct creation: drawing a picture or writing a file the user asked
    # for happens on their computer via tools, not as chat text only.
    if any(term in text for term in (
            "畫一張", "畫個", "畫一個", "幫我畫", "請畫", "繪圖", "畫圖",
            "生成圖片", "產生圖片", "做一張圖", "draw ", "draw a", "draw an")) \
            and not (is_question and "幫我" not in text and "請" not in text):
        return "plugin"
    if any(term in text for term in (
            "建立檔案", "建立一個檔案", "寫成檔案", "存成檔案", "做成檔案",
            "建立文件", "寫一份", "做一份", "create a file", "write a file")) \
            and any(term in text for term in ("幫我", "請", "我要", "想要", "建立", "寫", "做", "存", "create", "write")) \
            and not (is_question and "幫我" not in text and "請" not in text):
        return "plugin"
    # Modeling verbs without a named engine still mean the modeling tools,
    # but only as an explicit request, not as a topic of conversation.
    if any(term in text for term in ("建模", "打光", "渲染", "做一個遊戲", "做個遊戲")):
        if any(term in text for term in ("幫我", "請", "我要", "想要", "做", "進行", "開始")) \
                and not is_question:
            return "plugin"
    return None


def deep_analysis_prompt(user_request: str) -> str:
    return (
        "你正在 Local AI Agent 深度思考模式。現在只做需求理解，不要開始產出最終成果。"
        "請輸出：1. 需求重述 2. 明確目標 3. 範圍內/範圍外 "
        "4. 假設與未知 5. 驗收標準 6. 風險與依賴。"
        "不可把推測當成使用者已確認的要求。\n\n"
        f"原始需求：\n{user_request}"
    )


def deep_baseline_prompt(user_request: str, analysis: str) -> str:
    return (
        "根據需求分析，先製作最小但完整、可檢查的基礎版本。"
        "不要過早加入非必要細節。輸出成果、設計決策、已知限制及如何驗證。"
        "不可聲稱未執行的測試通過。\n\n"
        f"原始需求：\n{user_request}\n\n需求分析：\n{analysis}"
    )


def deep_test_plan_prompt(user_request: str, analysis: str, baseline: str) -> str:
    return (
        "你是測試規劃器。針對基礎成果拆分可觀察、可判定的驗收項目。"
        "只輸出 JSON，不要 Markdown fence，格式："
        '{"tests":[{"id":"T01","name":"...","method":"...","expected":"...","status":"pending"}]}。'
        "每項 status 必須為 pending；你不能自行宣稱測試通過，"
        "因為目前尚未有外部測試執行結果。測試需涵蓋正常、邊界、錯誤處理、回歸與需求符合性。\\n\\n"
        f"需求：\n{user_request}\n\n分析：\n{analysis}\n\n基礎成果：\n{baseline}"
    )


def parse_test_plan(raw: str) -> TestReport:
    text = raw.strip()
    text = re.sub(r"^\`\`\`(?:json)?\s*|\s*\`\`\`$", "", text, flags=re.I)
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return TestReport([], [], ["測試計畫格式無法解析；需要人工修正 JSON 後才能建立測試清單。"])
    tests = data.get("tests") if isinstance(data, dict) else None
    if not isinstance(tests, list):
        return TestReport([], [], ["測試計畫缺少 tests 陣列；需要重新產生。"])
    pending = []
    seen = set()
    for index, item in enumerate(tests, 1):
        if not isinstance(item, dict):
            pending.append(f"T{index:02d}：測試項目格式無效")
            continue
        name = str(item.get("name", "")).strip() or f"未命名測試 T{index:02d}"
        identifier = str(item.get("id", f"T{index:02d}"))
        if identifier in seen:
            pending.append(f"{identifier}：重複 ID，需修正")
        else:
            seen.add(identifier)
            pending.append(f"{identifier} {name}")
    if not pending:
        pending.append("模型未提供測試項目；需重新建立測試計畫。")
    return TestReport([], [], pending)


def deep_refinement_prompt(user_request: str, baseline: str, report: TestReport) -> str:
    return (
        "根據測試報告進行細化。先修正所有未通過項目；對尚未執行項目，"
        "只能補上可驗證性、測試方法或標示待驗證，不可將它們寫成通過。"
        "保留已符合的基礎功能，避免無關重寫。輸出：修正後成果、逐項變更、"
        "仍待執行的測試。\n\n"
        f"需求：\n{user_request}\n\n基礎成果：\n{baseline}\n\n"
        f"目前測試報告：\n{report.render()}"
    )


def run_deep_workflow(generate: Callable[..., str], user_request: str,
                      max_new_tokens: int = 768) -> tuple[str, dict[str, Any]]:
    """Run staged requirement analysis, baseline, test decomposition, and refinement."""
    analysis = generate([{"role": "user", "content": deep_analysis_prompt(user_request)}],
                        max_new_tokens=max_new_tokens, temperature=0.2)
    baseline = generate([{"role": "user", "content": deep_baseline_prompt(user_request, analysis)}],
                        max_new_tokens=max_new_tokens, temperature=0.2)
    plan = generate([{"role": "user", "content": deep_test_plan_prompt(user_request, analysis, baseline)}],
                    max_new_tokens=max_new_tokens, temperature=0.1)
    report = parse_test_plan(plan)
    refined = generate([{"role": "user", "content": deep_refinement_prompt(user_request, baseline, report)}],
                       max_new_tokens=max_new_tokens, temperature=0.2)
    output = (
        "【需求理解】\n" + analysis + "\n\n"
        "【基礎版本】\n" + baseline + "\n\n"
        "【測試拆分】\n" + report.render() + "\n"
        "注意：以上項目尚未由外部測試器實際執行；模型自我檢查不等於測試通過。\n\n"
        "【細化版本】\n" + refined
    )
    meta = {"analysis": analysis, "baseline": baseline, "test_plan_raw": plan,
            "passed": 0, "failed": 0, "pending": report.total}
    return output, meta
