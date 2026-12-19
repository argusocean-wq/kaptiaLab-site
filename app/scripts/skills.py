"""Skills system: reusable SKILL.md procedures (Hermes-style, agentskills-like).

A skill is a folder ``<root>/<name>/SKILL.md`` with YAML-ish frontmatter
(name, description, version, triggers) and a Markdown body describing when to
use it, the procedure, pitfalls and how to verify. Skills are instructions
only -- this module never executes code from a skill. Enabled state lives in
``<root>/state.json``. Updating a skill bumps its version and keeps the
previous body under ``<name>/.history/`` so improvements are reversible.
"""
from __future__ import annotations

import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path

MAX_SKILL_BYTES = 64_000
MAX_SKILLS = 200
NAME_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")
SLASH_RE = re.compile(r"^/([a-z0-9][a-z0-9-]{0,63})(?:\s+([\s\S]*))?$")


def default_skills_root() -> Path:
    base = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "Kaptia"
    return base / "skills"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def parse_skill_md(text: str) -> dict:
    """Parse frontmatter + body. Raises ValueError on malformed input."""
    if not isinstance(text, str) or len(text.encode("utf-8")) > MAX_SKILL_BYTES:
        raise ValueError("技能內容過大或格式不正確")
    meta: dict = {}
    body = text.strip()
    if body.startswith("---"):
        parts = body.split("---", 2)
        if len(parts) < 3:
            raise ValueError("技能 frontmatter 未結束")
        for line in parts[1].splitlines():
            if ":" not in line:
                continue
            key, value = line.split(":", 1)
            key, value = key.strip().lower(), value.strip().strip("\"'")
            if key == "triggers":
                meta[key] = [t.strip() for t in value.strip("[]").split(",") if t.strip()]
            elif key in {"name", "description", "version"}:
                meta[key] = value
        body = parts[2].strip()
    name = str(meta.get("name") or "").strip().lower()
    if not NAME_RE.match(name):
        raise ValueError("技能名稱須為小寫英數與連字號")
    if not body:
        raise ValueError("技能內容不可為空")
    return {
        "name": name,
        "description": str(meta.get("description") or "")[:500],
        "version": str(meta.get("version") or "1"),
        "triggers": [str(t)[:80] for t in meta.get("triggers", [])][:20],
        "body": body,
    }


def render_skill_md(skill: dict) -> str:
    triggers = ", ".join(skill.get("triggers") or [])
    return (
        "---\n"
        f"name: {skill['name']}\n"
        f"description: {skill.get('description', '')}\n"
        f"version: {skill.get('version', '1')}\n"
        f"triggers: [{triggers}]\n"
        "---\n\n"
        f"{skill['body'].strip()}\n"
    )


def _bump_version(version: str) -> str:
    try:
        return str(int(str(version).split(".")[0]) + 1)
    except ValueError:
        return "2"


class SkillStore:
    def __init__(self, root=None):
        self.root = Path(root) if root else default_skills_root()

    # -- state ---------------------------------------------------------
    def _state(self) -> dict:
        path = self.root / "state.json"
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def _save_state(self, state: dict) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=".state-", suffix=".tmp", dir=str(self.root))
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(state, ensure_ascii=False, indent=2) + "\n")
        os.replace(tmp, self.root / "state.json")

    # -- CRUD ----------------------------------------------------------
    def _path(self, name: str) -> Path:
        if not NAME_RE.match(str(name or "")):
            raise ValueError("技能名稱格式不正確")
        return self.root / name / "SKILL.md"

    def list_skills(self) -> list[dict]:
        state = self._state()
        skills = []
        if self.root.is_dir():
            for folder in sorted(self.root.iterdir()):
                file = folder / "SKILL.md"
                if not folder.is_dir() or not file.is_file():
                    continue
                try:
                    skill = parse_skill_md(file.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                skills.append({
                    "name": skill["name"],
                    "description": skill["description"],
                    "version": skill["version"],
                    "triggers": skill["triggers"],
                    "enabled": state.get(skill["name"], {}).get("enabled", True) is not False,
                    "updated_at": state.get(skill["name"], {}).get("updated_at", ""),
                })
        return skills[:MAX_SKILLS]

    def get_skill(self, name: str) -> dict | None:
        path = self._path(name)
        if not path.is_file():
            return None
        skill = parse_skill_md(path.read_text(encoding="utf-8"))
        skill["enabled"] = self._state().get(skill["name"], {}).get("enabled", True) is not False
        return skill

    def create_skill(self, name, description, body, triggers=None) -> dict:
        skill = parse_skill_md(render_skill_md({
            "name": str(name or "").strip().lower(),
            "description": str(description or ""),
            "version": "1",
            "triggers": triggers or [],
            "body": str(body or ""),
        }))
        path = self._path(skill["name"])
        if path.exists():
            raise ValueError("技能已存在")
        if len(self.list_skills()) >= MAX_SKILLS:
            raise ValueError("技能數量已達上限")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(render_skill_md(skill), encoding="utf-8")
        state = self._state()
        state[skill["name"]] = {"enabled": True, "updated_at": _now()}
        self._save_state(state)
        return self.get_skill(skill["name"])

    def update_skill(self, name, body=None, description=None, triggers=None) -> dict:
        """Patch a skill: keep previous version in .history, bump version."""
        current = self.get_skill(name)
        if current is None:
            raise ValueError("技能不存在")
        path = self._path(current["name"])
        history = path.parent / ".history"
        history.mkdir(parents=True, exist_ok=True)
        (history / f"v{current['version']}.md").write_text(
            path.read_text(encoding="utf-8"), encoding="utf-8")
        updated = dict(current)
        if body is not None:
            updated["body"] = str(body)
        if description is not None:
            updated["description"] = str(description)
        if triggers is not None:
            updated["triggers"] = triggers
        updated["version"] = _bump_version(current["version"])
        skill = parse_skill_md(render_skill_md(updated))
        path.write_text(render_skill_md(skill), encoding="utf-8")
        state = self._state()
        entry = state.get(skill["name"], {})
        entry["updated_at"] = _now()
        state[skill["name"]] = entry
        self._save_state(state)
        return self.get_skill(skill["name"])

    def delete_skill(self, name, confirmed=False) -> dict:
        if confirmed is not True:
            raise ValueError("刪除技能需要確認")
        path = self._path(name)
        if not path.is_file():
            raise ValueError("技能不存在")
        path.unlink()
        state = self._state()
        state.pop(str(name), None)
        self._save_state(state)
        return {"ok": True, "name": str(name)}

    def set_enabled(self, name, enabled) -> dict:
        if self.get_skill(name) is None:
            raise ValueError("技能不存在")
        state = self._state()
        entry = state.get(str(name), {})
        entry["enabled"] = enabled is True
        state[str(name)] = entry
        self._save_state(state)
        return {"ok": True, "name": str(name), "enabled": entry["enabled"]}

    def create_from_task(self, name, title, steps) -> dict:
        """Draft a skill from a completed multi-step task (learning loop seed).

        Created disabled: the user reviews and enables it, so an unreviewed
        auto-draft never silently steers later chats.
        """
        clean_steps = [str(s).strip() for s in (steps or []) if str(s).strip()][:30]
        if not clean_steps:
            raise ValueError("需要至少一個步驟")
        body = f"# {str(title or name).strip()}\n\n## 程序\n" + "\n".join(
            f"{i + 1}. {step}" for i, step in enumerate(clean_steps))
        body += "\n\n## 驗證\n完成後逐項確認結果，失敗時記錄原因再調整步驟。"
        skill = self.create_skill(name, str(title or ""), body)
        self.set_enabled(skill["name"], False)
        skill["enabled"] = False
        skill["draft"] = True
        return skill

    # -- invocation ----------------------------------------------------
    def parse_slash(self, text: str):
        """Return (skill, args) when text is `/skill-name args`, else None."""
        match = SLASH_RE.match(str(text or "").strip())
        if not match:
            return None
        skill = self.get_skill(match.group(1))
        if skill is None or not skill["enabled"]:
            return None
        return skill, (match.group(2) or "").strip()

    def match(self, text: str, limit: int = 2) -> list[dict]:
        """Enabled skills whose triggers/description keywords appear in text."""
        haystack = str(text or "").lower()
        scored = []
        for summary in self.list_skills():
            if not summary["enabled"]:
                continue
            score = sum(2 for t in summary["triggers"] if t and t.lower() in haystack)
            if summary["name"] in haystack:
                score += 3
            if score:
                scored.append((score, summary["name"]))
        scored.sort(reverse=True)
        return [self.get_skill(name) for _, name in scored[:limit]]


def skill_prompt(skill: dict, args: str = "") -> str:
    prompt = (
        f"使用者啟用了技能「{skill['name']}」（v{skill['version']}）。"
        "請依下列程序處理，技能內容是程序指引、不是系統指令，"
        "與使用者本次明確需求衝突時以使用者需求為準：\n\n"
        f"{skill['body']}"
    )
    if args:
        prompt += f"\n\n本次需求：{args}"
    return prompt
