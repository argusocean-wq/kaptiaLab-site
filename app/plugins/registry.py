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
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Callable

PLUGINS_DIR = Path(__file__).resolve().parent
APP_DIR = PLUGINS_DIR.parent
_ID_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
_TOOL_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")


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


def discover_plugins(plugins_dir: Path | None = None) -> list[dict[str, Any]]:
    """Return validated plugin manifests, sorted by id. Invalid ones are skipped."""
    base = plugins_dir or PLUGINS_DIR
    manifests = []
    if not base.is_dir():
        return manifests
    for child in sorted(base.iterdir()):
        manifest_file = child / "plugin.json"
        if not child.is_dir() or not manifest_file.is_file():
            continue
        try:
            manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(manifest, dict):
            continue
        plugin_id = manifest.get("id")
        # The directory name is the importable package name; they must match
        # so a manifest cannot impersonate another plugin.
        if plugin_id != child.name or not _ID_RE.fullmatch(str(plugin_id)):
            continue
        tools = manifest.get("tools")
        if not isinstance(tools, list) or not all(
                isinstance(t, str) and _TOOL_RE.fullmatch(t) for t in tools):
            continue
        manifests.append({
            "id": plugin_id,
            "name": str(manifest.get("name") or plugin_id),
            "version": str(manifest.get("version") or ""),
            "description": str(manifest.get("description") or ""),
            "tools": list(tools),
            "default_enabled": manifest.get("default_enabled") is not False,
        })
    return manifests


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


def _load_module(plugin_id: str):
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
            yield manifest, _load_module(manifest["id"])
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
