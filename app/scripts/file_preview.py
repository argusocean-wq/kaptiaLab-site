"""In-app file preview for clickable file chips in chat.

Resolves a file reference from a message (absolute path, ~/path, relative
path, or bare filename) to a real file, classifies it, and returns a safe
preview payload. Text previews are capped; images are returned as data
URIs capped in size; anything else is metadata only. Opening with the
system program is a separate explicit action, and executable/script
files require user confirmation.
"""
from __future__ import annotations

import base64
import mimetypes
import os
import subprocess
import sys
from pathlib import Path

try:
    from no_window import no_window_kwargs
except ImportError:  # pragma: no cover - package import path
    from scripts.no_window import no_window_kwargs

TEXT_LIMIT = 200_000
IMAGE_LIMIT = 8 * 1024 * 1024

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".svg", ".ico", ".avif"}
TEXT_EXTS = {
    ".py", ".js", ".ts", ".tsx", ".jsx", ".json", ".md", ".markdown", ".txt",
    ".html", ".htm", ".css", ".xml", ".yml", ".yaml", ".toml", ".ini", ".cfg",
    ".csv", ".log", ".sh", ".bat", ".cmd", ".ps1", ".c", ".cpp", ".h", ".hpp",
    ".cs", ".java", ".go", ".rs", ".rb", ".php", ".sql", ".env", ".gitignore",
}
EXEC_EXTS = {".exe", ".bat", ".cmd", ".ps1", ".sh", ".msi", ".com", ".scr", ".vbs", ".js", ".jar", ".appimage", ".apk", ".ipa"}
ARCHIVE_EXTS = {".zip", ".7z", ".rar", ".tar", ".gz", ".bz2", ".xz"}
DOC_EXTS = {".pdf", ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx", ".odt", ".rtf"}
AUDIO_EXTS = {".mp3", ".wav", ".ogg", ".flac", ".m4a"}
VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".webm", ".avi"}


def classify(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in IMAGE_EXTS:
        return "image"
    if ext in TEXT_EXTS or ext == "":
        return "text"
    if ext in ARCHIVE_EXTS:
        return "archive"
    if ext in DOC_EXTS:
        return "document"
    if ext in AUDIO_EXTS:
        return "audio"
    if ext in VIDEO_EXTS:
        return "video"
    if ext in EXEC_EXTS:
        return "executable"
    return "file"


def _search_roots() -> list[Path]:
    home = Path.home()
    roots = [Path.cwd(), home, home / "Documents", home / "Downloads", home / "Desktop"]
    local = os.environ.get("LOCALAPPDATA")
    if local:
        roots.append(Path(local) / "Kaptia")
    return roots


def resolve_reference(reference: str) -> Path | None:
    """Resolve a message file reference to an existing file, or None."""
    ref = str(reference or "").strip().strip("`\"'<>")
    if not ref or len(ref) > 1024:
        return None
    candidate = Path(os.path.expandvars(os.path.expanduser(ref)))
    if candidate.is_absolute():
        return candidate if candidate.is_file() else None
    for root in _search_roots():
        joined = root / candidate
        if joined.is_file():
            return joined
    # Bare filename: shallow search under the common roots.
    if "/" not in ref and "\\" not in ref:
        for root in _search_roots():
            if not root.is_dir():
                continue
            for dirpath, dirnames, filenames in os.walk(root):
                depth = len(Path(dirpath).relative_to(root).parts)
                if depth >= 3:
                    dirnames[:] = []
                dirnames[:] = [d for d in dirnames if not d.startswith(".")]
                if ref in filenames:
                    return Path(dirpath) / ref
    return None


def preview_file(reference: str) -> dict:
    path = resolve_reference(reference)
    if path is None:
        return {"ok": False, "error": "找不到這個檔案，可能已被移動或刪除。"}
    try:
        size = path.stat().st_size
    except OSError:
        return {"ok": False, "error": "無法讀取這個檔案。"}
    kind = classify(path)
    payload = {
        "ok": True,
        "path": str(path),
        "name": path.name,
        "kind": kind,
        "size": size,
        "needs_confirm_open": path.suffix.lower() in EXEC_EXTS,
    }
    if kind == "image":
        if size > IMAGE_LIMIT:
            payload["note"] = "圖片太大，請以系統程式開啟。"
            return payload
        try:
            data = path.read_bytes()
        except OSError:
            return {"ok": False, "error": "無法讀取這個檔案。"}
        mime = mimetypes.guess_type(path.name)[0] or "image/png"
        payload["data_uri"] = "data:%s;base64,%s" % (mime, base64.b64encode(data).decode("ascii"))
        return payload
    if kind == "text":
        try:
            raw = path.read_bytes()[: TEXT_LIMIT + 1]
        except OSError:
            return {"ok": False, "error": "無法讀取這個檔案。"}
        if b"\x00" in raw[:4096]:
            payload["kind"] = "file"
            payload["note"] = "這是二進位檔案，請以系統程式開啟。"
            return payload
        payload["text"] = raw[:TEXT_LIMIT].decode("utf-8", errors="replace")
        payload["truncated"] = size > TEXT_LIMIT
        return payload
    payload["note"] = "此類型不支援內建預覽，請以系統程式開啟。"
    return payload


def open_with_system(reference: str, confirmed: bool = False) -> dict:
    path = resolve_reference(reference)
    if path is None:
        return {"ok": False, "error": "找不到這個檔案，可能已被移動或刪除。"}
    if path.suffix.lower() in EXEC_EXTS and not confirmed:
        return {"ok": False, "needs_confirm": True, "error": "這是可執行檔案，開啟前請確認。"}
    try:
        if sys.platform == "win32":
            os.startfile(str(path))  # noqa: S606 - user clicked the file chip
        else:
            opener = "open" if sys.platform == "darwin" else "xdg-open"
            subprocess.Popen([opener, str(path)], **no_window_kwargs())
    except OSError:
        return {"ok": False, "error": "無法以系統程式開啟這個檔案。"}
    return {"ok": True}


def open_containing_folder(reference: str) -> dict:
    path = resolve_reference(reference)
    if path is None:
        return {"ok": False, "error": "找不到這個檔案，可能已被移動或刪除。"}
    folder = path.parent
    try:
        if sys.platform == "win32":
            subprocess.Popen(["explorer", "/select,", str(path)], **no_window_kwargs())
        else:
            opener = "open" if sys.platform == "darwin" else "xdg-open"
            subprocess.Popen([opener, str(folder)], **no_window_kwargs())
    except OSError:
        return {"ok": False, "error": "無法開啟資料夾。"}
    return {"ok": True}
