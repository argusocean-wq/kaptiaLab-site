"""Plugin registry for Local AI Agent.

A plugin is a directory ``app/plugins/<id>/`` containing ``plugin.json``
and a Python package (``__init__.py``) that exposes:

- ``get_tools() -> dict[str, Callable]``: agent tools, each returning a
  JSON-serialisable dict with an ``ok`` field.
- ``TOOL_SCHEMAS: dict[str, dict[str, type]]``: fixed argument schema per
  tool, enforced by the agent loop before dispatch.
- ``TOOL_DESCRIPTIONS: dict[str, str]``: one-line usage notes shown to the
  model in the tool-planner prompt.

Enabled state persists in the desktop settings file
(``%LOCALAPPDATA%\\Kaptia\\settings.json``, key ``plugins_enabled``),
the same file the model/auto-update settings use. Plugins are enabled by
default unless their manifest sets ``"default_enabled": false``.
"""
from __future__ import annotations

import importlib
import importlib.util
import json
import os
import re
import shutil
import sys
import zipfile
from pathlib import Path
from typing import Any, Callable

PLUGINS_DIR = Path(__file__).resolve().parent
APP_DIR = PLUGINS_DIR.parent
_ID_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
_TOOL_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
# Declared permissions a plugin manifest may list. They are shown to the
# user before import/enable; they are a declaration, not a sandbox —
# an enabled plugin runs as Python code with the user's own rights.
KNOWN_PERMISSIONS = {
    "files.read": "讀取你電腦上的檔案",
    "files.write": "在你電腦上建立/修改檔案",
    "network": "連接網路",
    "subprocess": "啟動其他程式",
    "clipboard": "讀寫剪貼簿",
    "screen": "讀取畫面",
    "input": "控制滑鼠與鍵盤",
}
MAX_PLUGIN_FILES = 500
MAX_PLUGIN_BYTES = 64 * 1024 * 1024
RISK_NOTE = ("插件是 Python 程式，啟用後以你的權限執行，"
             "權限宣告只是說明、不是沙箱隔離；只匯入你信任來源的插件。")


def user_plugins_dir() -> Path:
    override = os.environ.get("KAPTIA_USER_PLUGINS_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    return settings_path().parent / "plugins"


def settings_path() -> Path:
    override = os.environ.get("KAPTIA_SETTINGS_PATH", "").strip()
    if override:
        return Path(override)
    root = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "Kaptia"
    return root / "settings.json"


def _read_settings(path: Path | None = None) -> dict[str, Any]:
    try:
        data = json.loads((path or settings_path()).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _write_settings(data: dict[str, Any], path: Path | None = None) -> None:
    target = path or settings_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(target)


def _validate_manifest(manifest: Any, expected_id: str) -> dict[str, Any] | None:
    if not isinstance(manifest, dict):
        return None
    plugin_id = manifest.get("id")
    if plugin_id != expected_id or not _ID_RE.fullmatch(str(plugin_id)):
        return None
    tools = manifest.get("tools")
    if not isinstance(tools, list) or not tools or not all(
            isinstance(t, str) and _TOOL_RE.fullmatch(t) for t in tools):
        return None
    permissions = manifest.get("permissions", [])
    if not isinstance(permissions, list) or not all(
            isinstance(x, str) and x in KNOWN_PERMISSIONS for x in permissions):
        return None
    return {
        "id": plugin_id,
        "name": str(manifest.get("name") or plugin_id)[:80],
        "version": str(manifest.get("version") or "")[:32],
        "description": str(manifest.get("description") or "")[:300],
        "tools": list(tools),
        "permissions": list(permissions),
        "default_enabled": manifest.get("default_enabled") is not False,
    }


def _discover_in(base: Path, source: str) -> list[dict[str, Any]]:
    manifests = []
    if not base.is_dir():
        return manifests
    for child in sorted(base.iterdir()):
        if child.is_symlink():
            continue
        manifest_file = child / "plugin.json"
        if not child.is_dir() or not manifest_file.is_file():
            continue
        try:
            raw = json.loads(manifest_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        # The directory name is the importable package name; they must match
        # so a manifest cannot impersonate another plugin.
        manifest = _validate_manifest(raw, child.name)
        if manifest is None:
            continue
        manifest["source"] = source
        manifest["path"] = str(child)
        if source == "user":
            # Imported plugins never start enabled on their own.
            manifest["default_enabled"] = False
        manifests.append(manifest)
    return manifests


def discover_plugins(plugins_dir: Path | None = None) -> list[dict[str, Any]]:
    """Bundled + user-imported plugin manifests, sorted by id."""
    bundled = _discover_in(plugins_dir or PLUGINS_DIR, "bundled")
    if plugins_dir is not None:
        return bundled
    seen = {m["id"] for m in bundled}
    user = [m for m in _discover_in(user_plugins_dir(), "user")
            if m["id"] not in seen]
    return sorted(bundled + user, key=lambda m: m["id"])


def is_enabled(manifest: dict[str, Any], settings: dict[str, Any] | None = None) -> bool:
    state = (settings if settings is not None else _read_settings()).get("plugins_enabled")
    if isinstance(state, dict) and isinstance(state.get(manifest["id"]), bool):
        return state[manifest["id"]]
    return bool(manifest.get("default_enabled", True))


def list_plugins(settings: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Plugin list with enabled state, for the settings UI."""
    data = settings if settings is not None else _read_settings()
    return [{**manifest, "enabled": is_enabled(manifest, data)}
            for manifest in discover_plugins()]


def set_plugin_enabled(plugin_id: str, enabled: bool,
                       path: Path | None = None) -> dict[str, Any]:
    if not isinstance(enabled, bool):
        return {"ok": False, "error": "enabled 必須是布林值"}
    known = {m["id"] for m in discover_plugins()}
    if plugin_id not in known:
        return {"ok": False, "error": "插件不存在", "plugins": sorted(known)}
    data = _read_settings(path)
    state = data.get("plugins_enabled")
    if not isinstance(state, dict):
        state = {}
    state[plugin_id] = enabled
    data["plugins_enabled"] = state
    try:
        _write_settings(data, path)
    except OSError as exc:
        return {"ok": False, "error": f"無法保存插件設定：{exc}"}
    return {"ok": True, "id": plugin_id, "enabled": enabled}


def _load_module(plugin_id: str, manifest: dict[str, Any] | None = None):
    if manifest is not None and manifest.get("source") == "user":
        package_dir = Path(manifest["path"])
        init_file = package_dir / "__init__.py"
        if not init_file.is_file():
            raise ImportError(f"插件 {plugin_id} 缺少 __init__.py")
        module_name = f"kaptia_user_plugin_{plugin_id}"
        spec = importlib.util.spec_from_file_location(
            module_name, init_file,
            submodule_search_locations=[str(package_dir)])
        if spec is None or spec.loader is None:
            raise ImportError(f"無法載入插件 {plugin_id}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
        return module
    if str(APP_DIR) not in sys.path:
        sys.path.insert(0, str(APP_DIR))
    return importlib.import_module(f"plugins.{plugin_id}")


def _enabled_modules(settings: dict[str, Any] | None = None):
    """Yield (manifest, module) for enabled plugins; broken plugins are skipped."""
    data = settings if settings is not None else _read_settings()
    for manifest in discover_plugins():
        if not is_enabled(manifest, data):
            continue
        try:
            yield manifest, _load_module(manifest["id"], manifest)
        except Exception:
            continue


def load_plugin_tools(settings: dict[str, Any] | None = None) -> dict[str, Callable]:
    """Agent tools from enabled plugins, restricted to manifest-declared names."""
    tools: dict[str, Callable] = {}
    for manifest, module in _enabled_modules(settings):
        try:
            provided = module.get_tools()
        except Exception:
            continue
        if not isinstance(provided, dict):
            continue
        for name in manifest["tools"]:
            function = provided.get(name)
            if callable(function) and name not in tools:
                tools[name] = function
    return tools


def plugin_tool_schemas(settings: dict[str, Any] | None = None) -> dict[str, dict[str, type]]:
    schemas: dict[str, dict[str, type]] = {}
    for manifest, module in _enabled_modules(settings):
        declared = getattr(module, "TOOL_SCHEMAS", None)
        if not isinstance(declared, dict):
            continue
        for name in manifest["tools"]:
            schema = declared.get(name)
            if isinstance(schema, dict) and name not in schemas:
                schemas[name] = schema
    return schemas


def plugin_tool_descriptions(settings: dict[str, Any] | None = None) -> dict[str, str]:
    descriptions: dict[str, str] = {}
    for manifest, module in _enabled_modules(settings):
        declared = getattr(module, "TOOL_DESCRIPTIONS", None)
        if not isinstance(declared, dict):
            continue
        for name in manifest["tools"]:
            text = declared.get(name)
            if isinstance(text, str) and text.strip() and name not in descriptions:
                descriptions[name] = text.strip()
    return descriptions


# --- user plugin import ---------------------------------------------------
# The user may import their own plugin folder or .zip from Settings.
# Import only copies files after the UI showed the manifest, declared
# permissions and the risk note and the user confirmed; the plugin is
# stored disabled and runs (once enabled) with the user's own rights.

def _read_manifest_bytes(raw: bytes, expected_id: str) -> dict[str, Any]:
    try:
        data = json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        raise ValueError("plugin.json 不是有效的 JSON")
    manifest = _validate_manifest(data, expected_id)
    if manifest is None:
        raise ValueError(
            "plugin.json 驗證失敗：id 必須與資料夾同名（小寫英數底線）、"
            "tools 必須是非空清單、permissions 只能是已知權限"
            f"（{', '.join(sorted(KNOWN_PERMISSIONS))}）")
    return manifest


def _zip_layout(names: list[str]) -> str:
    """Return the prefix inside the zip that holds plugin.json ('' or 'id/')."""
    clean = [n.replace("\\", "/") for n in names if n and not n.endswith("/")]
    if "plugin.json" in clean:
        return ""
    tops = {n.split("/", 1)[0] for n in clean if "/" in n}
    for top in tops:
        if f"{top}/plugin.json" in clean:
            return top + "/"
    raise ValueError("zip 裡找不到 plugin.json（放在根目錄或單一資料夾內）")


def _check_zip_member(name: str, prefix: str) -> str:
    rel = name.replace("\\", "/")
    if prefix:
        if not rel.startswith(prefix):
            raise ValueError("zip 內容超出插件資料夾，已拒絕")
        rel = rel[len(prefix):]
    parts = [p for p in rel.split("/") if p not in ("", ".")]
    if not parts or ".." in parts or rel.startswith("/") or ":" in parts[0]:
        raise ValueError("zip 含有不安全的路徑，已拒絕匯入")
    return "/".join(parts)


def inspect_plugin_source(source: str | Path) -> dict[str, Any]:
    """Validate a plugin folder/zip and describe it; installs nothing."""
    path = Path(os.path.expanduser(str(source or "").strip()))
    try:
        if path.is_dir():
            manifest_file = path / "plugin.json"
            if not manifest_file.is_file() or not (path / "__init__.py").is_file():
                raise ValueError("插件資料夾需要 plugin.json 與 __init__.py")
            manifest = _read_manifest_bytes(manifest_file.read_bytes(), path.name)
            files = [p for p in path.rglob("*") if p.is_file()]
            if any(p.is_symlink() for p in path.rglob("*")):
                raise ValueError("插件資料夾含有符號連結，已拒絕匯入")
            total = sum(p.stat().st_size for p in files)
            kind = "folder"
        elif path.is_file() and path.suffix.lower() == ".zip":
            with zipfile.ZipFile(path) as archive:
                infos = [i for i in archive.infolist() if not i.is_dir()]
                prefix = _zip_layout([i.filename for i in infos])
                rels = [_check_zip_member(i.filename, prefix) for i in infos]
                if "__init__.py" not in rels:
                    raise ValueError("插件 zip 需要 __init__.py")
                expected = prefix.rstrip("/") or path.stem
                manifest = _read_manifest_bytes(
                    archive.read(prefix + "plugin.json"), expected)
                files, total, kind = infos, sum(i.file_size for i in infos), "zip"
        else:
            raise ValueError("請選擇插件資料夾或 .zip 檔")
        if len(files) > MAX_PLUGIN_FILES or total > MAX_PLUGIN_BYTES:
            raise ValueError("插件檔案太多或太大，已拒絕匯入")
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        return {"ok": False, "error": str(exc)}
    return {
        "ok": True, "kind": kind, "source_path": str(path),
        "manifest": manifest,
        "permission_labels": [KNOWN_PERMISSIONS[p] for p in manifest["permissions"]],
        "risk": RISK_NOTE,
        "file_count": len(files), "total_bytes": total,
    }


def import_plugin(source: str | Path, confirmed: bool = False,
                  settings: Path | None = None) -> dict[str, Any]:
    """Copy a validated plugin into the user plugins dir, disabled."""
    if confirmed is not True:
        return {"ok": False, "needs_confirm": True,
                "error": "匯入前需先看過權限與風險並確認"}
    inspected = inspect_plugin_source(source)
    if not inspected["ok"]:
        return inspected
    manifest = inspected["manifest"]
    plugin_id = manifest["id"]
    if any(m["id"] == plugin_id for m in discover_plugins()):
        return {"ok": False, "error": f"插件 {plugin_id} 已存在，請先刪除舊的再匯入"}
    dest_root = user_plugins_dir()
    dest = dest_root / plugin_id
    staging = dest_root / f".importing-{plugin_id}"
    try:
        dest_root.mkdir(parents=True, exist_ok=True)
        if staging.exists():
            shutil.rmtree(staging)
        staging.mkdir(parents=True)
        src = Path(inspected["source_path"])
        if inspected["kind"] == "folder":
            for item in src.rglob("*"):
                if item.is_dir() or "__pycache__" in item.parts:
                    continue
                target = staging / item.relative_to(src)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(item, target)
        else:
            with zipfile.ZipFile(src) as archive:
                infos = [i for i in archive.infolist() if not i.is_dir()]
                prefix = _zip_layout([i.filename for i in infos])
                for info in infos:
                    rel = _check_zip_member(info.filename, prefix)
                    if "__pycache__" in rel.split("/"):
                        continue
                    target = (staging / rel).resolve()
                    if staging.resolve() not in target.parents:
                        raise ValueError("zip 含有不安全的路徑，已拒絕匯入")
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(archive.read(info.filename))
        # Re-validate what actually landed before it becomes a plugin.
        landed = _read_manifest_bytes((staging / "plugin.json").read_bytes(),
                                      plugin_id)
        if landed["tools"] != manifest["tools"]:
            raise ValueError("匯入內容與檢查結果不一致，已取消")
        staging.replace(dest)
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        shutil.rmtree(staging, ignore_errors=True)
        return {"ok": False, "error": f"匯入失敗：{exc}"}
    # Default disabled: enabling is a separate, explicit user action.
    set_plugin_enabled(plugin_id, False, settings)
    return {"ok": True, "id": plugin_id, "name": manifest["name"],
            "enabled": False, "path": str(dest),
            "message": f"插件「{manifest['name']}」已匯入，目前停用；"
                       "在設定頁勾選後才會啟用。"}


def delete_user_plugin(plugin_id: str, confirmed: bool = False,
                       settings: Path | None = None) -> dict[str, Any]:
    if confirmed is not True:
        return {"ok": False, "needs_confirm": True, "error": "刪除前請確認"}
    match = [m for m in discover_plugins() if m["id"] == plugin_id]
    if not match:
        return {"ok": False, "error": "插件不存在"}
    if match[0].get("source") != "user":
        return {"ok": False, "error": "內建插件不能刪除，只能停用"}
    target = Path(match[0]["path"]).resolve()
    if target.parent != user_plugins_dir().resolve():
        return {"ok": False, "error": "插件路徑不合法，已拒絕刪除"}
    try:
        shutil.rmtree(target)
    except OSError as exc:
        return {"ok": False, "error": f"刪除失敗：{exc}"}
    data = _read_settings(settings)
    state = data.get("plugins_enabled")
    if isinstance(state, dict) and plugin_id in state:
        del state[plugin_id]
        data["plugins_enabled"] = state
        try:
            _write_settings(data, settings)
        except OSError:
            pass
    sys.modules.pop(f"kaptia_user_plugin_{plugin_id}", None)
    return {"ok": True, "id": plugin_id, "message": "插件已刪除"}
