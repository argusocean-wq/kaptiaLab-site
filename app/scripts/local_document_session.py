"""Explicitly selected local UTF-8 text document editor API for the desktop UI."""
from __future__ import annotations

import hashlib
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

MAX_DOCUMENT_BYTES = 1_000_000
ALLOWED_SUFFIXES = {".txt", ".md", ".json", ".jsonl", ".yaml", ".yml", ".toml", ".ini", ".py", ".js", ".ts", ".html", ".css", ".xml", ".csv", ".log"}


class LocalDocumentSession:
    """Session bound to one user-picked file, with digest checking and backups."""

    def __init__(self):
        self.path: Path | None = None
        self.digest: str | None = None

    @staticmethod
    def _digest(data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()

    def select(self, selected_path: str) -> dict:
        path = Path(selected_path).expanduser().absolute()
        if path.is_symlink() or not path.is_file():
            raise ValueError("所選項目不是一般檔案，或為符號連結。")
        if path.suffix.lower() not in ALLOWED_SUFFIXES:
            raise ValueError("目前僅允許常見 UTF-8 文字文件格式。")
        raw = path.read_bytes()
        if len(raw) > MAX_DOCUMENT_BYTES:
            raise ValueError(f"文件超過 {MAX_DOCUMENT_BYTES} bytes 的讀取限制。")
        text = raw.decode("utf-8-sig")
        self.path = path.resolve(strict=True)
        self.digest = self._digest(raw)
        return {"ok": True, "path": str(self.path), "content": text, "sha256": self.digest, "bytes": len(raw)}

    def save(self, content: str, expected_sha256: str, approved: bool) -> dict:
        if approved is not True:
            raise ValueError("需要使用者明確批准寫入。")
        if self.path is None or self.digest is None:
            raise ValueError("請先透過檔案選擇器選取文件。")
        path = self.path
        if path.is_symlink() or not path.is_file() or path.resolve(strict=True) != path:
            raise ValueError("文件路徑已變更或不安全，請重新選取。")
        if expected_sha256 != self.digest:
            raise ValueError("編輯工作階段摘要不符，請重新選取文件。")
        current = path.read_bytes()
        if self._digest(current) != self.digest:
            raise ValueError("文件在預覽後已被其他程式修改。請重新載入後再編輯。")
        new_bytes = content.encode("utf-8")
        if len(new_bytes) > MAX_DOCUMENT_BYTES:
            raise ValueError(f"新文件超過 {MAX_DOCUMENT_BYTES} bytes 的寫入限制。")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        backup = path.with_name(path.name + ".localai-backup-" + stamp)
        # Create backup exclusively; never overwrite an existing backup.
        with backup.open("xb") as handle:
            handle.write(current)
            handle.flush()
            os.fsync(handle.fileno())
        fd, temp_name = tempfile.mkstemp(prefix=".localai-edit-", dir=str(path.parent))
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(new_bytes)
                handle.flush()
                os.fsync(handle.fileno())
            # Recheck digest immediately before atomic replacement.
            if path.is_symlink() or self._digest(path.read_bytes()) != self.digest:
                raise ValueError("文件在寫入前發生變化，已取消操作。")
            os.replace(temp_name, path)
        except Exception:
            try:
                os.unlink(temp_name)
            except OSError:
                pass
            raise
        self.digest = self._digest(new_bytes)
        return {"ok": True, "path": str(path), "backup_path": str(backup), "sha256": self.digest, "bytes": len(new_bytes)}
