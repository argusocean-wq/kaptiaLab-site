"""Explicitly selected local UTF-8 text document editor API for the desktop UI."""
from __future__ import annotations

import hashlib
import os
import re
import stat
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

MAX_DOCUMENT_BYTES = 1_000_000
ALLOWED_SUFFIXES = {
    ".txt", ".md", ".json", ".jsonl", ".yaml", ".yml", ".toml", ".ini",
    ".py", ".js", ".ts", ".html", ".css", ".xml", ".csv", ".log",
}
_SHA256_RE = re.compile(r"[0-9a-f]{64}")


class LocalDocumentSession:
    """Session bound to one user-picked file, with bounded reads and backups."""

    def __init__(self):
        self.path: Path | None = None
        self.digest: str | None = None
        self._identity: tuple[int, int, int, int] | None = None
        self._lock = threading.RLock()

    @staticmethod
    def _digest(data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()

    @staticmethod
    def _identity_from_stat(info: Any) -> tuple[int, int, int, int]:
        return (int(info.st_dev), int(info.st_ino), int(info.st_size), int(info.st_mtime_ns))

    @classmethod
    def _read_limited(cls, path: Path) -> tuple[bytes, tuple[int, int, int, int]]:
        if path.is_symlink():
            raise ValueError("所選項目不是一般檔案，或為符號連結。")
        flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
        try:
            descriptor = os.open(str(path), flags)
        except OSError as exc:
            raise ValueError("無法安全開啟所選文件，請重新選取。") from exc
        with os.fdopen(descriptor, "rb") as handle:
            info = os.fstat(handle.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise ValueError("所選項目不是一般檔案。")
            reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
            if os.name == "nt" and getattr(info, "st_file_attributes", 0) & reparse_flag:
                raise ValueError("不允許透過 Windows reparse point 編輯文件。")
            raw = handle.read(MAX_DOCUMENT_BYTES + 1)
            if len(raw) > MAX_DOCUMENT_BYTES:
                raise ValueError(f"文件超過 {MAX_DOCUMENT_BYTES} bytes 的讀取限制。")
            after = os.fstat(handle.fileno())
            before_identity = cls._identity_from_stat(info)
            after_identity = cls._identity_from_stat(after)
            if before_identity != after_identity:
                raise ValueError("文件在讀取期間發生變化，請重新選取。")
            return raw, after_identity

    def select(self, selected_path: str) -> dict:
        with self._lock:
            if not isinstance(selected_path, str) or not selected_path.strip():
                raise ValueError("請先選取有效的文件路徑。")
            path = Path(selected_path).expanduser().absolute()
            if path.suffix.lower() not in ALLOWED_SUFFIXES:
                raise ValueError("目前僅允許常見 UTF-8 文字文件格式。")
            raw, identity = self._read_limited(path)
            text = raw.decode("utf-8-sig")
            resolved = path.resolve(strict=True)
            resolved_identity = self._identity_from_stat(resolved.stat())
            if resolved_identity != identity:
                raise ValueError("文件路徑在讀取期間發生變化，請重新選取。")
            self.path = resolved
            self.digest = self._digest(raw)
            self._identity = identity
            return {
                "ok": True,
                "path": str(self.path),
                "content": text,
                "sha256": self.digest,
                "bytes": len(raw),
            }

    def save(self, content: str, expected_sha256: str, approved: bool) -> dict:
        with self._lock:
            if approved is not True:
                raise ValueError("需要使用者明確批准寫入。")
            if self.path is None or self.digest is None or self._identity is None:
                raise ValueError("請先透過檔案選擇器選取文件。")
            if not isinstance(content, str):
                raise ValueError("文件內容必須是文字。")
            if not isinstance(expected_sha256, str) or not _SHA256_RE.fullmatch(expected_sha256):
                raise ValueError("編輯工作階段摘要格式不正確。")
            path = self.path
            if expected_sha256 != self.digest:
                raise ValueError("編輯工作階段摘要不符，請重新選取文件。")
            current, identity = self._read_limited(path)
            if identity != self._identity or self._digest(current) != self.digest:
                raise ValueError("文件在預覽後已被其他程式修改。請重新載入後再編輯。")

            new_bytes = content.encode("utf-8")
            if len(new_bytes) > MAX_DOCUMENT_BYTES:
                raise ValueError(f"新文件超過 {MAX_DOCUMENT_BYTES} bytes 的寫入限制。")

            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            backup = path.with_name(path.name + ".localai-backup-" + stamp)
            with backup.open("xb") as handle:
                handle.write(current)
                handle.flush()
                os.fsync(handle.fileno())

            descriptor, temp_name = tempfile.mkstemp(prefix=".localai-edit-", dir=str(path.parent))
            try:
                with os.fdopen(descriptor, "wb") as handle:
                    handle.write(new_bytes)
                    handle.flush()
                    os.fsync(handle.fileno())
                latest, latest_identity = self._read_limited(path)
                if latest_identity != self._identity or self._digest(latest) != self.digest:
                    raise ValueError("文件在寫入前發生變化，已取消操作。")
                os.replace(temp_name, path)
            except Exception:
                try:
                    os.unlink(temp_name)
                except OSError:
                    pass
                raise

            self.digest = self._digest(new_bytes)
            self._identity = self._identity_from_stat(path.stat())
            return {
                "ok": True,
                "path": str(path),
                "backup_path": str(backup),
                "sha256": self.digest,
                "bytes": len(new_bytes),
            }
