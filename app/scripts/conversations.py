"""Multi-conversation store (LM Studio stage D).

Conversations live in ``memory/conversations.json`` under the same
per-user data directory as the legacy single-history file
(``memory/conversation.jsonl``).  On first use the legacy history is
migrated into one conversation; the legacy file itself is left
untouched so existing memory features keep working and no data is
lost.  Everything is local-only.
"""
from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path

try:
    from kaptia_personal_memory import memory_path, _read_rows
except ImportError:  # package import (scripts.conversations)
    from scripts.kaptia_personal_memory import memory_path, _read_rows

SCHEMA_VERSION = 1
MAX_CONVERSATIONS = 200
MAX_MESSAGES = 2000
MAX_MESSAGE_CHARS = 20_000
MAX_FILE_BYTES = 16_000_000
_ID_RE = re.compile(r"[0-9a-f]{32}")


def conversations_path() -> Path:
    return memory_path().parent / "conversations.json"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _title_from(messages: list[dict]) -> str:
    for message in messages:
        if message.get("role") == "user" and str(message.get("content", "")).strip():
            return str(message["content"]).strip().splitlines()[0][:60]
    return "新對話"


def _new_conversation(messages: list[dict] | None = None,
                      title: str = "") -> dict:
    messages = list(messages or [])
    now = _now()
    return {
        "id": uuid.uuid4().hex,
        "title": (title.strip()[:80] or _title_from(messages)),
        "created_utc": now,
        "updated_utc": now,
        "messages": messages,
    }


def _valid_message(message: object) -> bool:
    return (
        isinstance(message, dict)
        and message.get("role") in {"user", "assistant"}
        and isinstance(message.get("content"), str)
        and len(message["content"]) <= MAX_MESSAGE_CHARS
    )


def _load() -> dict:
    path = conversations_path()
    if path.exists():
        if path.stat().st_size > MAX_FILE_BYTES:
            raise ValueError("對話資料超過安全讀取上限，請先匯出後整理。")
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError("對話資料格式損壞，未自動覆寫。") from exc
        if not isinstance(data, dict) or data.get("schema_version") != SCHEMA_VERSION \
                or not isinstance(data.get("conversations"), list):
            raise ValueError("對話資料不符合支援的格式，未自動覆寫。")
        conversations = []
        for item in data["conversations"][:MAX_CONVERSATIONS]:
            if not isinstance(item, dict) or not _ID_RE.fullmatch(str(item.get("id", ""))):
                continue
            messages = [m for m in item.get("messages", []) if _valid_message(m)]
            conversations.append({
                "id": item["id"],
                "title": str(item.get("title") or "新對話")[:80],
                "created_utc": str(item.get("created_utc") or ""),
                "updated_utc": str(item.get("updated_utc") or ""),
                "messages": messages[-MAX_MESSAGES:],
            })
        if not conversations:
            conversations = [_new_conversation()]
        active = data.get("active_id")
        if active not in {c["id"] for c in conversations}:
            active = conversations[0]["id"]
        return {"schema_version": SCHEMA_VERSION, "active_id": active,
                "conversations": conversations}
    # First use: migrate the legacy single history, keep the old file.
    legacy: list[dict] = []
    try:
        legacy = [{"role": row["role"], "content": row["content"],
                   "timestamp_utc": row.get("timestamp_utc", "")}
                  for row in _read_rows()]
    except Exception:
        legacy = []
    first = _new_conversation(legacy[-MAX_MESSAGES:])
    data = {"schema_version": SCHEMA_VERSION, "active_id": first["id"],
            "conversations": [first]}
    _save(data)
    return data


def _save(data: dict) -> None:
    path = conversations_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(data, ensure_ascii=False)
    if len(encoded.encode("utf-8")) > MAX_FILE_BYTES:
        raise ValueError("對話資料超過容量上限，請先匯出並刪除舊對話。")
    temp = path.with_suffix(".json.tmp")
    temp.write_text(encoded, encoding="utf-8", newline="\n")
    temp.replace(path)


def _find(data: dict, conversation_id: str) -> dict:
    if not isinstance(conversation_id, str) or not _ID_RE.fullmatch(conversation_id):
        raise ValueError("對話識別碼格式無效")
    for conversation in data["conversations"]:
        if conversation["id"] == conversation_id:
            return conversation
    raise FileNotFoundError("找不到指定的對話")


def _summary(conversation: dict, active_id: str) -> dict:
    return {
        "id": conversation["id"],
        "title": conversation["title"],
        "created_utc": conversation["created_utc"],
        "updated_utc": conversation["updated_utc"],
        "messages": len(conversation["messages"]),
        "active": conversation["id"] == active_id,
    }


def list_conversations(query: str = "") -> dict:
    """List conversations newest first; optional title/content search."""
    if not isinstance(query, str) or len(query) > 200:
        raise ValueError("搜尋文字不可超過 200 字元")
    data = _load()
    needle = query.strip().casefold()
    items = []
    for conversation in data["conversations"]:
        if needle and needle not in conversation["title"].casefold() and not any(
                needle in m["content"].casefold() for m in conversation["messages"]):
            continue
        items.append(_summary(conversation, data["active_id"]))
    items.sort(key=lambda item: item["updated_utc"], reverse=True)
    return {"ok": True, "active_id": data["active_id"], "conversations": items}


def create_conversation(title: str = "") -> dict:
    if not isinstance(title, str) or len(title) > 80:
        raise ValueError("對話標題不可超過 80 字元")
    data = _load()
    if len(data["conversations"]) >= MAX_CONVERSATIONS:
        raise ValueError(f"對話數量已達 {MAX_CONVERSATIONS} 上限，請先刪除舊對話。")
    conversation = _new_conversation(title=title)
    data["conversations"].append(conversation)
    data["active_id"] = conversation["id"]
    _save(data)
    return {"ok": True, "conversation": _summary(conversation, data["active_id"]),
            "messages": []}


def switch_conversation(conversation_id: str) -> dict:
    data = _load()
    conversation = _find(data, conversation_id)
    data["active_id"] = conversation["id"]
    _save(data)
    return {"ok": True, "conversation": _summary(conversation, data["active_id"]),
            "messages": [dict(m) for m in conversation["messages"]]}


def delete_conversation(conversation_id: str, confirmed: bool = False) -> dict:
    if confirmed is not True:
        raise ValueError("刪除對話前需要確認。")
    data = _load()
    conversation = _find(data, conversation_id)
    data["conversations"] = [c for c in data["conversations"]
                              if c["id"] != conversation["id"]]
    if not data["conversations"]:
        data["conversations"] = [_new_conversation()]
    if data["active_id"] == conversation["id"]:
        data["active_id"] = data["conversations"][-1]["id"]
    _save(data)
    return {"ok": True, "deleted": conversation["id"],
            "active_id": data["active_id"],
            "conversations": list_conversations()["conversations"]}


def search_conversations(query: str, limit: int = 50) -> dict:
    if not isinstance(query, str) or not query.strip() or len(query) > 200:
        raise ValueError("搜尋文字必須介於 1 到 200 字元")
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100:
        raise ValueError("limit 必須介於 1 到 100")
    data = _load()
    needle = query.casefold()
    matches = []
    for conversation in data["conversations"]:
        for message in conversation["messages"]:
            index = message["content"].casefold().find(needle)
            if index < 0:
                continue
            start = max(0, index - 80)
            matches.append({
                "conversation_id": conversation["id"],
                "title": conversation["title"],
                "role": message["role"],
                "timestamp_utc": message.get("timestamp_utc", ""),
                "content": message["content"][start:index + len(query) + 160],
            })
            if len(matches) >= limit:
                return {"ok": True, "query": query, "matches": matches}
    return {"ok": True, "query": query, "matches": matches}


def export_conversation(conversation_id: str, export_format: str = "markdown") -> dict:
    data = _load()
    conversation = _find(data, conversation_id)
    fmt = str(export_format or "").strip().lower()
    safe_title = re.sub(r"[^\w\- ]+", "", conversation["title"]).strip() or "conversation"
    if fmt == "json":
        content = json.dumps({
            "title": conversation["title"],
            "created_utc": conversation["created_utc"],
            "exported_utc": _now(),
            "messages": conversation["messages"],
        }, ensure_ascii=False, indent=2)
        return {"ok": True, "filename": f"{safe_title}.json",
                "mime": "application/json", "content": content}
    if fmt in {"markdown", "md"}:
        lines = [f"# {conversation['title']}", ""]
        for message in conversation["messages"]:
            label = "你" if message["role"] == "user" else "Local AI Agent"
            lines += [f"## {label}", "", message["content"], ""]
        return {"ok": True, "filename": f"{safe_title}.md",
                "mime": "text/markdown", "content": "\n".join(lines)}
    raise ValueError("匯出格式只支援 markdown 或 json")


def active_messages(max_messages: int = 10, max_chars: int = 12_000) -> list[dict]:
    data = _load()
    conversation = _find(data, data["active_id"])
    result: list[dict] = []
    total = 0
    for message in reversed(conversation["messages"][-max_messages:]):
        if result and total + len(message["content"]) > max_chars:
            break
        result.append({"role": message["role"], "content": message["content"]})
        total += len(message["content"])
    result.reverse()
    return result


def append_exchange_to_active(user_text: str, assistant_text: str) -> dict:
    for label, value in (("user_text", user_text), ("assistant_text", assistant_text)):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{label} 必須是非空字串")
        if len(value) > MAX_MESSAGE_CHARS:
            raise ValueError(f"{label} 超過 {MAX_MESSAGE_CHARS} 字元")
    data = _load()
    conversation = _find(data, data["active_id"])
    now = _now()
    conversation["messages"].extend([
        {"role": "user", "content": user_text, "timestamp_utc": now},
        {"role": "assistant", "content": assistant_text, "timestamp_utc": now},
    ])
    conversation["messages"] = conversation["messages"][-MAX_MESSAGES:]
    if conversation["title"] == "新對話":
        conversation["title"] = _title_from(conversation["messages"])
    conversation["updated_utc"] = now
    _save(data)
    return {"ok": True, "conversation": _summary(conversation, data["active_id"])}
