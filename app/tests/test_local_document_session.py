"""Tests for the explicit file-picker-bound local document session."""
import hashlib
from pathlib import Path

import pytest

from scripts.local_document_session import LocalDocumentSession


def test_select_then_save_requires_approval_and_creates_backup(tmp_path):
    source = tmp_path / "notes.md"
    source.write_text("old content\n", encoding="utf-8")
    session = LocalDocumentSession()
    loaded = session.select(str(source))
    assert loaded["content"] == "old content\n"

    with pytest.raises(ValueError, match="批准"):
        session.save("new content\n", loaded["sha256"], False)

    result = session.save("new content\n", loaded["sha256"], True)
    assert source.read_text(encoding="utf-8") == "new content\n"
    assert Path(result["backup_path"]).read_text(encoding="utf-8") == "old content\n"


def test_external_change_after_selection_is_rejected(tmp_path):
    source = tmp_path / "notes.txt"
    source.write_text("initial", encoding="utf-8")
    session = LocalDocumentSession()
    loaded = session.select(str(source))
    source.write_text("external", encoding="utf-8")

    with pytest.raises(ValueError, match="其他程式修改"):
        session.save("proposal", loaded["sha256"], True)


def test_unsupported_extension_and_symlink_are_rejected(tmp_path):
    binary_like = tmp_path / "image.exe"
    binary_like.write_bytes(b"not a text file")
    session = LocalDocumentSession()
    with pytest.raises(ValueError, match="文字文件格式"):
        session.select(str(binary_like))

    original = tmp_path / "valid.txt"
    original.write_text("safe", encoding="utf-8")
    link = tmp_path / "linked.txt"
    try:
        link.symlink_to(original)
    except (OSError, NotImplementedError):
        pytest.skip("Symlink creation is unavailable on this platform")
    with pytest.raises(ValueError, match="符號連結"):
        session.select(str(link))


def test_document_size_limit_is_enforced(tmp_path):
    source = tmp_path / "large.txt"
    source.write_bytes(b"x" * 1_000_001)
    session = LocalDocumentSession()
    with pytest.raises(ValueError, match="讀取限制"):
        session.select(str(source))


def test_session_supports_sequential_saves_with_updated_digest(tmp_path):
    source = tmp_path / "notes.md"
    source.write_text("version one", encoding="utf-8")
    session = LocalDocumentSession()
    loaded = session.select(str(source))
    first = session.save("version two", loaded["sha256"], True)
    second = session.save("version three", first["sha256"], True)
    assert source.read_text(encoding="utf-8") == "version three"
    assert Path(first["backup_path"]).read_text(encoding="utf-8") == "version one"
    assert Path(second["backup_path"]).read_text(encoding="utf-8") == "version two"


def test_save_rejects_non_text_content_without_touching_file(tmp_path):
    source = tmp_path / "notes.md"
    source.write_text("original", encoding="utf-8")
    session = LocalDocumentSession()
    loaded = session.select(str(source))
    with pytest.raises(ValueError, match="必須是文字"):
        session.save(None, loaded["sha256"], True)
    assert source.read_text(encoding="utf-8") == "original"
