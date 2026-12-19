"""Direct-to-disk files, drawing plugin, custom plugin import (v2.63)."""
import json
import os
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
APP = ROOT / "app"
sys.path.insert(0, str(APP))
sys.path.insert(0, str(APP / "scripts"))

import direct_files  # noqa: E402
from plugins import registry  # noqa: E402
from plugins.drawing import draw_picture, drawing_status, render  # noqa: E402


# -- direct files ----------------------------------------------------------

def test_create_text_file_writes_real_file(tmp_path, monkeypatch):
    monkeypatch.setenv("KAPTIA_OUTPUT_DIR", str(tmp_path / "LAA"))
    r = direct_files.create_text_file("報告.md", "# 標題\n內容\n")
    assert r["ok"] and Path(r["path"]).read_text(encoding="utf-8").startswith("# 標題")
    assert "已建立在你的電腦" in r["message"] and r["path"] in r["message"]


def test_create_never_overwrites_and_sanitises_name(tmp_path, monkeypatch):
    monkeypatch.setenv("KAPTIA_OUTPUT_DIR", str(tmp_path))
    a = direct_files.create_text_file("../../evil.txt", "one")
    b = direct_files.create_text_file("evil.txt", "two")
    assert Path(a["path"]).parent == tmp_path
    assert a["path"] != b["path"]
    assert Path(a["path"]).read_text() == "one"


def test_explicit_folder_must_be_under_home(tmp_path):
    r = direct_files.create_text_file("x.txt", "hi", output_dir="/etc/laa-test")
    assert r["ok"] is False


def test_dispatch_tool_creates_file(tmp_path, monkeypatch):
    monkeypatch.setenv("KAPTIA_OUTPUT_DIR", str(tmp_path))
    from scripts.kaptia_tools import dispatch_tool
    r = dispatch_tool("create_file_on_computer",
                      {"filename": "note.txt", "content": "hello", "output_dir": ""})
    assert r["ok"] and Path(r["path"]).read_text() == "hello"


def test_tool_intent_for_drawing_and_files():
    from scripts.kaptia_modes import tool_intent
    assert tool_intent("幫我畫一張夕陽下的海") == "plugin"
    assert tool_intent("幫我把這份報告建立檔案") == "plugin"
    assert tool_intent("什麼是繪圖插件？") is None
    assert tool_intent("今天天氣如何") is None


# -- drawing plugin --------------------------------------------------------

def test_drawing_registered_and_honest():
    plugins = {p["id"]: p for p in registry.list_plugins({})}
    assert plugins["drawing"]["enabled"] is True
    assert plugins["drawing"]["permissions"] == ["files.write"]
    assert "不是 AI 生圖" in drawing_status()["note"]


def test_render_png_and_draw_to_disk(tmp_path, monkeypatch):
    monkeypatch.setenv("KAPTIA_OUTPUT_DIR", str(tmp_path))
    png = render("夕陽下的海，有山和房子")
    assert png[:8] == b"\x89PNG\r\n\x1a\n" and len(png) > 5000
    r = draw_picture("夜晚星空下的貓", "cat.png", "")
    assert r["ok"] and Path(r["path"]).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert "已建立在你的電腦" in r["message"]


# -- custom plugin import ----------------------------------------------------

def _make_plugin(base: Path, plugin_id="hello_tool", permissions=("files.write",)):
    folder = base / plugin_id
    folder.mkdir(parents=True)
    (folder / "plugin.json").write_text(json.dumps({
        "id": plugin_id, "name": "範例", "version": "1.0.0",
        "description": "問候", "tools": ["hello_greet"],
        "permissions": list(permissions)}), encoding="utf-8")
    (folder / "__init__.py").write_text(
        'def hello_greet(name=""):\n    return {"ok": True, "message": "hi " + name}\n'
        'TOOL_SCHEMAS = {"hello_greet": {"name": str}}\n'
        'TOOL_DESCRIPTIONS = {"hello_greet": "問候"}\n'
        'def get_tools():\n    return {"hello_greet": hello_greet}\n',
        encoding="utf-8")
    return folder


@pytest.fixture()
def user_env(tmp_path, monkeypatch):
    monkeypatch.setenv("KAPTIA_USER_PLUGINS_DIR", str(tmp_path / "user-plugins"))
    settings = tmp_path / "settings.json"
    monkeypatch.setenv("KAPTIA_SETTINGS_PATH", str(settings))
    return tmp_path, settings


def test_import_folder_disabled_then_enable_and_delete(user_env):
    tmp_path, settings = user_env
    src = _make_plugin(tmp_path / "src")
    inspected = registry.inspect_plugin_source(src)
    assert inspected["ok"] and inspected["permission_labels"]
    assert "你的權限" in inspected["risk"]
    # No confirmation, no import.
    assert registry.import_plugin(src, confirmed=False)["ok"] is False
    r = registry.import_plugin(src, confirmed=True, settings=settings)
    assert r["ok"] and r["enabled"] is False
    listed = {p["id"]: p for p in registry.list_plugins(
        json.loads(settings.read_text(encoding="utf-8")))}
    assert listed["hello_tool"]["source"] == "user"
    assert listed["hello_tool"]["enabled"] is False
    assert "hello_greet" not in registry.load_plugin_tools(
        json.loads(settings.read_text(encoding="utf-8")))
    assert registry.set_plugin_enabled("hello_tool", True, settings)["ok"]
    tools = registry.load_plugin_tools(json.loads(settings.read_text(encoding="utf-8")))
    assert tools["hello_greet"](name="爸爸")["message"] == "hi 爸爸"
    # Duplicate import and bundled delete are refused.
    assert registry.import_plugin(src, confirmed=True, settings=settings)["ok"] is False
    assert registry.delete_user_plugin("drawing", True, settings)["ok"] is False
    assert registry.delete_user_plugin("hello_tool", True, settings)["ok"]
    assert "hello_tool" not in {p["id"] for p in registry.list_plugins({})}


def test_import_zip_and_reject_traversal(user_env):
    tmp_path, settings = user_env
    src = _make_plugin(tmp_path / "src2", "zip_tool")
    good = tmp_path / "zip_tool.zip"
    with zipfile.ZipFile(good, "w") as z:
        z.write(src / "plugin.json", "zip_tool/plugin.json")
        z.write(src / "__init__.py", "zip_tool/__init__.py")
    assert registry.import_plugin(good, confirmed=True, settings=settings)["ok"]

    evil = tmp_path / "evil_tool.zip"
    with zipfile.ZipFile(evil, "w") as z:
        z.writestr("evil_tool/plugin.json", json.dumps({
            "id": "evil_tool", "name": "x", "tools": ["x_tool"],
            "permissions": []}))
        z.writestr("evil_tool/__init__.py", "")
        z.writestr("../escape.py", "bad")
    r = registry.inspect_plugin_source(evil)
    assert r["ok"] is False
    assert not (tmp_path / "escape.py").exists()


def test_import_rejects_unknown_permission(user_env):
    tmp_path, _ = user_env
    src = _make_plugin(tmp_path / "src3", "bad_perm", permissions=("root.everything",))
    assert registry.inspect_plugin_source(src)["ok"] is False


# -- UI / notes wiring -------------------------------------------------------

def test_ui_and_release_notes_v263():
    desktop = (APP / "ui/web/index.html").read_text(encoding="utf-8")
    for token in ("plugin-import-zip", "plugin-import-folder",
                  "plugin_import_confirm", "plugin_delete", "openFileChip"):
        assert token in desktop
    site = (ROOT / "index.html").read_text(encoding="utf-8")
    assert "pvPluginImport" in site and "繪圖" in site
    assert "kaptia-pages-v45" in (ROOT / "sw.js").read_text(encoding="utf-8")
    assert "v2.63" in (APP / "RELEASE_NOTES.md").read_text(encoding="utf-8")
    assert (ROOT / "docs/release-notes/v2.63.md").exists()
    data = json.loads((ROOT / "release-notes.json").read_text(encoding="utf-8"))
    assert "v2.63" in data
    assert (ROOT / "release-notes.json").stat().st_size < 100_000
    assert os.path.exists(APP / "docs/PLUGINS.md")
