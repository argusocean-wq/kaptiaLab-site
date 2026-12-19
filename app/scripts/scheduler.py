"""Scheduled prompt jobs (Hermes-style cron, app-resident).

Jobs persist in ``<root>/jobs.json``. A job is a prompt plus either a
5-field cron expression (minute hour day month weekday) or a fixed interval
in minutes. The desktop bridge ticks while the app is open and runs due jobs
through the local model; results are kept in the job history. Honest limit:
there is no background daemon yet, so jobs only fire while LAA is running --
missed runs are reported, not silently backfilled.
"""
from __future__ import annotations

import json
import os
import re
import tempfile
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

MAX_JOBS = 100
MAX_HISTORY = 20
MAX_PROMPT = 4000


def default_scheduler_root() -> Path:
    base = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "Kaptia"
    return base / "scheduler"


def _now() -> datetime:
    return datetime.now(timezone.utc)


# -- cron -----------------------------------------------------------------

def _parse_field(field: str, low: int, high: int) -> set[int]:
    values: set[int] = set()
    for part in field.split(","):
        part = part.strip()
        if not part:
            raise ValueError("排程格式不正確")
        step = 1
        if "/" in part:
            part, step_text = part.split("/", 1)
            step = int(step_text)
            if step < 1:
                raise ValueError("排程間隔不正確")
        if part == "*":
            start, end = low, high
        elif "-" in part:
            start_text, end_text = part.split("-", 1)
            start, end = int(start_text), int(end_text)
        else:
            start = end = int(part)
        if not (low <= start <= end <= high):
            raise ValueError("排程數值超出範圍")
        values.update(range(start, end + 1, step))
    return values


def parse_cron(expression: str) -> dict:
    fields = str(expression or "").strip().split()
    if len(fields) != 5:
        raise ValueError("排程須為五欄 cron（分 時 日 月 星期）")
    return {
        "minute": _parse_field(fields[0], 0, 59),
        "hour": _parse_field(fields[1], 0, 23),
        "day": _parse_field(fields[2], 1, 31),
        "month": _parse_field(fields[3], 1, 12),
        # cron weekday: 0 and 7 are Sunday; Python weekday(): Monday=0.
        "weekday": {(d - 1) % 7 for d in _parse_field(fields[4], 0, 7)},
    }


def cron_matches(parsed: dict, moment: datetime) -> bool:
    return (
        moment.minute in parsed["minute"]
        and moment.hour in parsed["hour"]
        and moment.day in parsed["day"]
        and moment.month in parsed["month"]
        and moment.weekday() in parsed["weekday"]
    )


def next_cron_run(expression: str, after: datetime) -> datetime:
    parsed = parse_cron(expression)
    candidate = after.replace(second=0, microsecond=0) + timedelta(minutes=1)
    for _ in range(60 * 24 * 366):
        if cron_matches(parsed, candidate):
            return candidate
        candidate += timedelta(minutes=1)
    raise ValueError("一年內找不到下一次執行時間")


# -- store ----------------------------------------------------------------

class JobStore:
    def __init__(self, root=None):
        self.root = Path(root) if root else default_scheduler_root()
        self.path = self.root / "jobs.json"

    def _load(self) -> list[dict]:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            jobs = data.get("jobs") if isinstance(data, dict) else None
            return jobs if isinstance(jobs, list) else []
        except (OSError, ValueError):
            return []

    def _save(self, jobs: list[dict]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        payload = json.dumps({"schema_version": 1, "jobs": jobs},
                             ensure_ascii=False, indent=2) + "\n"
        fd, tmp = tempfile.mkstemp(prefix=".jobs-", suffix=".tmp", dir=str(self.root))
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(payload)
        os.replace(tmp, self.path)

    @staticmethod
    def _next_run(job: dict, after: datetime) -> str:
        if job.get("cron"):
            return next_cron_run(job["cron"], after).isoformat()
        return (after + timedelta(minutes=int(job["interval_minutes"]))).isoformat()

    def list_jobs(self) -> list[dict]:
        return self._load()

    def create_job(self, name, prompt, cron=None, interval_minutes=None) -> dict:
        name = str(name or "").strip()
        prompt = str(prompt or "").strip()
        if not name or len(name) > 80:
            raise ValueError("排程名稱須為 1–80 字元")
        if not prompt or len(prompt) > MAX_PROMPT:
            raise ValueError(f"排程內容須為 1–{MAX_PROMPT} 字元")
        if bool(cron) == bool(interval_minutes):
            raise ValueError("排程須擇一設定 cron 或間隔分鐘")
        job = {
            "id": uuid.uuid4().hex[:12],
            "name": name,
            "prompt": prompt,
            "cron": str(cron).strip() if cron else None,
            "interval_minutes": int(interval_minutes) if interval_minutes else None,
            "enabled": True,
            "created_at": _now().isoformat(),
            "last_run_at": None,
            "history": [],
        }
        if job["interval_minutes"] is not None and not (1 <= job["interval_minutes"] <= 60 * 24 * 7):
            raise ValueError("間隔分鐘須為 1–10080")
        job["next_run_at"] = self._next_run(job, _now())
        jobs = self._load()
        if len(jobs) >= MAX_JOBS:
            raise ValueError("排程數量已達上限")
        jobs.append(job)
        self._save(jobs)
        return job

    def _find(self, jobs, job_id) -> dict:
        job = next((j for j in jobs if j.get("id") == str(job_id)), None)
        if job is None:
            raise ValueError("排程不存在")
        return job

    def set_enabled(self, job_id, enabled) -> dict:
        jobs = self._load()
        job = self._find(jobs, job_id)
        job["enabled"] = enabled is True
        if job["enabled"]:
            job["next_run_at"] = self._next_run(job, _now())
        self._save(jobs)
        return job

    def delete_job(self, job_id, confirmed=False) -> dict:
        if confirmed is not True:
            raise ValueError("刪除排程需要確認")
        jobs = self._load()
        job = self._find(jobs, job_id)
        jobs.remove(job)
        self._save(jobs)
        return {"ok": True, "id": job["id"]}

    def due_jobs(self, now=None) -> list[dict]:
        now = now or _now()
        due = []
        for job in self._load():
            if not job.get("enabled") or not job.get("next_run_at"):
                continue
            try:
                next_run = datetime.fromisoformat(job["next_run_at"])
            except ValueError:
                continue
            if next_run <= now:
                due.append(job)
        return due

    def record_run(self, job_id, status, result="", now=None) -> dict:
        """Record an outcome and schedule the next run from now (no backfill)."""
        now = now or _now()
        jobs = self._load()
        job = self._find(jobs, job_id)
        job["last_run_at"] = now.isoformat()
        job["history"] = ([{
            "at": now.isoformat(),
            "status": str(status),
            "result": str(result or "")[:4000],
        }] + list(job.get("history") or []))[:MAX_HISTORY]
        job["next_run_at"] = self._next_run(job, now)
        self._save(jobs)
        return job
