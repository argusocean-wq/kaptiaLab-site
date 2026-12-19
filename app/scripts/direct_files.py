"""Create files directly on the user's computer.

When the user asks LAA to make something (a document, code, a picture),
the result is written straight to a real folder on their machine —
``Documents/LAA`` by default, or a folder they named — instead of being
shown in an in-app preview tab. The chat message then carries a file
chip with the full path; clicking it opens the file with the system
program (see ``file_open``).

Writes are bounded and verified: the filename is reduced to a plain
basename, an explicit output folder must live under the user's home
directory, existing files are never overwritten (a ``(1)`` suffix is
added), and the written bytes are read back and hash-checked.
"""
from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path

MAX_TEXT_CHARS = 1_000_000
MAX_BINARY_BYTES = 32 * 1024 * 1024
_ILLEGAL = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_RESERVED = {"con", "prn", "aux", "nul"} | {f"com{i}" for i in range(1, 10)} \
    | {f"lpt{i}" for i in range(1, 10)}


def default_output_dir() -> Path:
    override = os.environ.get("KAPTIA_OUTPUT_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    return Path.home() / "Documents" / "LAA"


def _safe_filename(filename: str) -> str:
    name = str(filename or "").strip().replace("\\", "/").rsplit("/", 1)[-1]
    name = _ILLEGAL.sub("-", name).strip(" .")
    if not name or name in {".", ".."}:
        raise ValueError("檔名無效")
    stem, dot, ext = name.rpartition(".")
    if dot and stem:
        if stem.lower() in _RESERVED:
            stem += "-file"
        name = f"{stem[:120]}.{ext[:16]}"
    else:
        if name.lower() in _RESERVED:
            name += "-file"
        name = name[:140]
    return name


def _resolve_output_dir(output_dir: str | Path | None) -> Path:
    if output_dir is None or str(output_dir).strip() == "":
        return default_output_dir()
    target = Path(os.path.expandvars(os.path.expanduser(str(output_dir).strip())))
    if not target.is_absolute():
        target = Path.home() / target
    target = target.resolve()
    home = Path.home().resolve()
    # An explicit folder named by the user is honoured, but the model
    # must never be able to write into system locations.
    if target != home and home not in target.parents:
        raise ValueError("只能建立在你的使用者資料夾底下（例如 文件/LAA 或桌面）")
    return target


def _unique_path(folder: Path, name: str) -> Path:
    candidate = folder / name
    if not candidate.exists():
        return candidate
    stem, dot, ext = name.rpartition(".")
    for index in range(1, 1000):
        candidate = folder / (f"{stem} ({index}).{ext}" if dot and stem
                              else f"{name} ({index})")
        if not candidate.exists():
            return candidate
    raise ValueError("同名檔案太多，請換一個檔名")


def create_binary_file(filename: str, data: bytes,
                       output_dir: str | Path | None = None) -> dict:
    if not isinstance(data, (bytes, bytearray)) or len(data) > MAX_BINARY_BYTES:
        return {"ok": False, "error": "檔案內容無效或超過大小上限"}
    try:
        folder = _resolve_output_dir(output_dir)
        folder.mkdir(parents=True, exist_ok=True)
        target = _unique_path(folder, _safe_filename(filename))
        payload = bytes(data)
        target.write_bytes(payload)
        reread = target.read_bytes()
        if reread != payload:
            target.unlink(missing_ok=True)
            return {"ok": False, "error": "檔案寫入後驗證失敗，已移除"}
    except (OSError, ValueError) as exc:
        return {"ok": False, "error": f"無法建立檔案：{exc}"}
    return {
        "ok": True,
        "path": str(target),
        "name": target.name,
        "folder": str(folder),
        "size": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "message": f"已建立在你的電腦：{target}",
    }


def create_text_file(filename: str, content: str,
                     output_dir: str | Path | None = None) -> dict:
    if not isinstance(content, str) or len(content) > MAX_TEXT_CHARS:
        return {"ok": False, "error": "內容必須是文字且不超過 1,000,000 字元"}
    return create_binary_file(filename, content.encode("utf-8"), output_dir)
