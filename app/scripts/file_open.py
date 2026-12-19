"""Open files referenced by chat file chips with the system program.

There is no in-app preview: clicking a file chip opens the file
directly in the user's own program. Executable/script files require
explicit confirmation first; opening the containing folder is a
separate action (right-click / long-press in the UI).
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

try:
    from no_window import no_window_kwargs
except ImportError:  # pragma: no cover - package import path
    from scripts.no_window import no_window_kwargs

EXEC_EXTS = {".exe", ".bat", ".cmd", ".ps1", ".sh", ".msi", ".com", ".scr",
             ".vbs", ".js", ".jar", ".appimage", ".apk", ".ipa"}


def _search_roots() -> list[Path]:
    home = Path.home()
    roots = [home / "Documents" / "LAA", Path.cwd(), home,
             home / "Documents", home / "Downloads", home / "Desktop"]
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


def open_with_system(reference: str, confirmed: bool = False) -> dict:
    path = resolve_reference(reference)
    if path is None:
        return {"ok": False, "error": "找不到這個檔案，可能已被移動或刪除。"}
    if path.suffix.lower() in EXEC_EXTS and not confirmed:
        return {"ok": False, "needs_confirm": True,
                "error": "這是可執行檔案，開啟前請確認。"}
    try:
        if sys.platform == "win32":
            os.startfile(str(path))  # noqa: S606 - user clicked the file chip
        else:
            opener = "open" if sys.platform == "darwin" else "xdg-open"
            subprocess.Popen([opener, str(path)], **no_window_kwargs())
    except OSError:
        return {"ok": False, "error": "無法以系統程式開啟這個檔案。"}
    return {"ok": True, "path": str(path)}


def open_containing_folder(reference: str) -> dict:
    path = resolve_reference(reference)
    if path is None:
        return {"ok": False, "error": "找不到這個檔案，可能已被移動或刪除。"}
    try:
        if sys.platform == "win32":
            subprocess.Popen(["explorer", "/select,", str(path)],
                             **no_window_kwargs())
        else:
            opener = "open" if sys.platform == "darwin" else "xdg-open"
            subprocess.Popen([opener, str(path.parent)], **no_window_kwargs())
    except OSError:
        return {"ok": False, "error": "無法開啟資料夾。"}
    return {"ok": True, "path": str(path.parent)}
