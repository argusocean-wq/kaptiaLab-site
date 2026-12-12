"""Roblox Studio plugin: let the agent build a game by describing it.

Flow: ``roblox_install_plugin`` copies the Studio plugin (with the local
bridge token) into ``%LOCALAPPDATA%\\Roblox\\Plugins``;
``roblox_open_studio`` launches Studio; once the user enables the Kaptia
Bridge toolbar button in Studio, the create/set/delete/list tools send
whitelisted commands through the localhost bridge (see ``bridge.py``).
Writing Script ``Source`` is how game logic is created, so
``roblox_create_instance``/``roblox_set_script_source`` accept Luau code
for script objects only; there is no arbitrary Luau evaluation.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

try:
    from scripts.no_window import no_window_kwargs
except ImportError:  # app/ on sys.path instead of app/scripts
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    from no_window import no_window_kwargs  # type: ignore

from .bridge import get_default_bridge, load_or_create_config

PLUGIN_DIR = Path(__file__).resolve().parent
LUA_SOURCE = PLUGIN_DIR / "KaptiaRobloxBridge.lua"

ALLOWED_CLASSES = {
    "Part", "WedgePart", "CornerWedgePart", "Model", "Folder", "Script",
    "LocalScript", "ModuleScript", "SpawnLocation", "Seat", "VehicleSeat",
    "Tool", "PointLight", "SpotLight", "SurfaceLight", "Sound",
    "StringValue", "IntValue", "NumberValue", "BoolValue", "Vector3Value",
    "Color3Value", "ObjectValue", "ScreenGui", "Frame", "TextLabel",
    "TextButton", "ImageLabel", "ImageButton", "UICorner", "UIListLayout",
    "ParticleEmitter", "Attachment", "WeldConstraint", "HingeConstraint",
    "ProximityPrompt", "ClickDetector", "Decal", "Texture", "Sky",
    "Atmosphere",
}
SCRIPT_CLASSES = {"Script", "LocalScript", "ModuleScript"}
ALLOWED_PROPERTIES = {
    "Name", "Position", "Size", "Color", "BrickColor", "Material",
    "Anchored", "CanCollide", "CanQuery", "CanTouch", "Transparency",
    "Reflectance", "Shape", "TopSurface", "BottomSurface", "CastShadow",
    "Locked", "Text", "TextColor3", "TextSize", "Font", "BackgroundColor3",
    "BackgroundTransparency", "BorderSizePixel", "Value", "Enabled",
    "Brightness", "Range", "Angle", "Volume", "SoundId", "Looped", "Image",
    "Texture", "Visible", "ZIndex", "CornerRadius", "ActionText",
    "ObjectText", "MaxActivationDistance", "HoldDuration",
}
MAX_SOURCE_BYTES = 200_000
COMMAND_TIMEOUT_SECONDS = 30.0


def _result(name: str, ok: bool, **payload: Any) -> dict[str, Any]:
    return {"tool": name, "ok": bool(ok), **payload}


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def validate_properties(properties: Any) -> dict[str, Any]:
    """Validate/normalise a property dict; raises ValueError on bad input.

    Values are JSON scalars or typed dicts, e.g.
    ``{"type": "Vector3", "value": [0, 5, 0]}``,
    ``{"type": "Color3", "value": [1, 0, 0]}`` (components 0-1),
    ``{"type": "Enum", "value": "Material.Plastic"}``,
    ``{"type": "UDim2", "value": [0.5, 0, 0.5, 0]}``,
    ``{"type": "BrickColor", "value": "Bright red"}``.
    """
    if properties is None:
        return {}
    if not isinstance(properties, dict) or len(properties) > 40:
        raise ValueError("properties 必須是最多 40 個欄位的 JSON object")
    clean: dict[str, Any] = {}
    for name, value in properties.items():
        if name not in ALLOWED_PROPERTIES:
            raise ValueError(f"屬性不在白名單：{name}")
        if isinstance(value, (str, bool)) or _is_number(value):
            if isinstance(value, str) and len(value) > 2000:
                raise ValueError(f"屬性 {name} 文字過長")
            clean[name] = value
        elif isinstance(value, dict):
            kind, raw = value.get("type"), value.get("value")
            lengths = {"Vector3": 3, "Color3": 3, "UDim2": 4, "UDim": 2}
            if kind in lengths:
                if (not isinstance(raw, list) or len(raw) != lengths[kind]
                        or not all(_is_number(v) for v in raw)):
                    raise ValueError(f"屬性 {name} 的 {kind} 值格式錯誤")
                clean[name] = {"type": kind, "value": [float(v) for v in raw]}
            elif kind == "Enum":
                if not isinstance(raw, str) or raw.count(".") != 1 or len(raw) > 80:
                    raise ValueError(f"屬性 {name} 的 Enum 值須為「型別.項目」")
                clean[name] = {"type": "Enum", "value": raw}
            elif kind == "BrickColor":
                if not isinstance(raw, str) or not raw.strip() or len(raw) > 60:
                    raise ValueError(f"屬性 {name} 的 BrickColor 值無效")
                clean[name] = {"type": "BrickColor", "value": raw.strip()}
            else:
                raise ValueError(f"屬性 {name} 的型別不受支援：{kind}")
        else:
            raise ValueError(f"屬性 {name} 的值型別不受支援")
    return clean


def _validate_path(path: Any, *, allow_service: bool = True) -> str:
    if not isinstance(path, str) or not path.strip() or len(path) > 500:
        raise ValueError("path 必須是 1–500 字元的物件路徑，例如 Workspace/Model1/Part1")
    segments = path.strip().strip("/").split("/")
    if any(not segment.strip() for segment in segments):
        raise ValueError("path 含空片段")
    if not allow_service and len(segments) < 2:
        raise ValueError("不能操作服務本身，path 至少要有兩層，例如 Workspace/Part1")
    return "/".join(segment.strip() for segment in segments)


def _validate_source(source: Any) -> str:
    if not isinstance(source, str) or len(source.encode("utf-8")) > MAX_SOURCE_BYTES:
        raise ValueError(f"source 必須是不超過 {MAX_SOURCE_BYTES} bytes 的 Luau 程式碼")
    return source


def find_studio_executable(local_app_data: Path | None = None) -> Path | None:
    base = local_app_data or Path(os.environ.get("LOCALAPPDATA", ""))
    versions = base / "Roblox" / "Versions"
    if not versions.is_dir():
        return None
    candidates = [p / "RobloxStudioBeta.exe" for p in versions.iterdir() if p.is_dir()]
    existing = [p for p in candidates if p.is_file()]
    if not existing:
        return None
    return max(existing, key=lambda p: p.stat().st_mtime)


def studio_plugins_dir(local_app_data: Path | None = None) -> Path:
    base = local_app_data or Path(os.environ.get("LOCALAPPDATA", str(Path.home())))
    return base / "Roblox" / "Plugins"


def render_lua_plugin(token: str, port: int) -> str:
    text = LUA_SOURCE.read_text(encoding="utf-8")
    return (text.replace("__KAPTIA_TOKEN__", token)
                .replace('"__KAPTIA_PORT__"', str(port)))


# -- tools -------------------------------------------------------------------

def roblox_status() -> dict[str, Any]:
    bridge = get_default_bridge()
    studio = find_studio_executable()
    installed = (studio_plugins_dir() / "KaptiaRobloxBridge.lua").is_file()
    return _result("roblox_status", True,
                   studio_executable=str(studio) if studio else None,
                   studio_installed=studio is not None,
                   plugin_installed=installed,
                   bridge_running=bridge.running, bridge_port=bridge.port,
                   studio_connected=bridge.studio_connected)


def roblox_install_plugin() -> dict[str, Any]:
    if os.name != "nt" and not os.environ.get("LOCALAPPDATA"):
        return _result("roblox_install_plugin", False,
                       error="Roblox Studio 插件安裝僅支援 Windows（需要 LOCALAPPDATA）。")
    try:
        config = load_or_create_config()
        target_dir = studio_plugins_dir()
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / "KaptiaRobloxBridge.lua"
        target.write_text(render_lua_plugin(config["token"], config["port"]),
                          encoding="utf-8")
    except OSError as exc:
        return _result("roblox_install_plugin", False,
                       error=f"安裝 Studio 插件失敗：{exc}")
    bridge = get_default_bridge()
    started = bridge.start()
    return _result("roblox_install_plugin", True, installed_path=str(target),
                   bridge_port=config["port"], bridge_running=bool(started.get("ok")),
                   note="重新開啟 Roblox Studio 後，在工具列啟用 Kaptia Bridge。")


def roblox_open_studio() -> dict[str, Any]:
    studio = find_studio_executable()
    if studio is None:
        return _result("roblox_open_studio", False,
                       error="找不到 Roblox Studio（%LOCALAPPDATA%\\Roblox\\Versions 下無 "
                             "RobloxStudioBeta.exe）；請先安裝 Roblox Studio。")
    bridge = get_default_bridge()
    started = bridge.start()
    if not started.get("ok"):
        return _result("roblox_open_studio", False, **started)
    try:
        process = subprocess.Popen([str(studio)], shell=False, **no_window_kwargs())
    except OSError as exc:
        return _result("roblox_open_studio", False,
                       error=f"啟動 Roblox Studio 失敗：{exc}")
    return _result("roblox_open_studio", True, studio_executable=str(studio),
                   pid=process.pid, bridge_port=bridge.port,
                   plugin_installed=(studio_plugins_dir() / "KaptiaRobloxBridge.lua").is_file(),
                   note="Studio 開啟後請在工具列啟用 Kaptia Bridge，agent 才能建立物件。")


def roblox_create_instance(class_name: str, name: str, parent_path: str,
                           properties: dict, source: str) -> dict[str, Any]:
    try:
        if class_name not in ALLOWED_CLASSES:
            raise ValueError(f"類別不在白名單：{class_name}")
        if not isinstance(name, str) or not name.strip() or len(name) > 100 or "/" in name:
            raise ValueError("name 必須是 1–100 字元且不含 /")
        parent = _validate_path(parent_path)
        clean_properties = validate_properties(properties)
        clean_source = _validate_source(source) if source else None
        if clean_source is not None and class_name not in SCRIPT_CLASSES:
            raise ValueError("source 只能寫入 Script/LocalScript/ModuleScript")
    except ValueError as exc:
        return _result("roblox_create_instance", False, error=str(exc))
    arguments: dict[str, Any] = {"class_name": class_name, "name": name.strip(),
                                 "parent_path": parent, "properties": clean_properties}
    if clean_source is not None:
        arguments["source"] = clean_source
    outcome = get_default_bridge().enqueue_and_wait(
        "create_instance", arguments, COMMAND_TIMEOUT_SECONDS)
    return _result("roblox_create_instance", outcome.get("ok", False),
                   **{k: v for k, v in outcome.items() if k != "ok"})


def roblox_set_properties(path: str, properties: dict) -> dict[str, Any]:
    try:
        clean_path = _validate_path(path, allow_service=False)
        clean_properties = validate_properties(properties)
        if not clean_properties:
            raise ValueError("properties 不可為空")
    except ValueError as exc:
        return _result("roblox_set_properties", False, error=str(exc))
    outcome = get_default_bridge().enqueue_and_wait(
        "set_properties", {"path": clean_path, "properties": clean_properties},
        COMMAND_TIMEOUT_SECONDS)
    return _result("roblox_set_properties", outcome.get("ok", False),
                   **{k: v for k, v in outcome.items() if k != "ok"})


def roblox_set_script_source(path: str, source: str) -> dict[str, Any]:
    try:
        clean_path = _validate_path(path, allow_service=False)
        clean_source = _validate_source(source)
    except ValueError as exc:
        return _result("roblox_set_script_source", False, error=str(exc))
    outcome = get_default_bridge().enqueue_and_wait(
        "set_script_source", {"path": clean_path, "source": clean_source},
        COMMAND_TIMEOUT_SECONDS)
    return _result("roblox_set_script_source", outcome.get("ok", False),
                   **{k: v for k, v in outcome.items() if k != "ok"})


def roblox_delete_instance(path: str) -> dict[str, Any]:
    try:
        clean_path = _validate_path(path, allow_service=False)
    except ValueError as exc:
        return _result("roblox_delete_instance", False, error=str(exc))
    outcome = get_default_bridge().enqueue_and_wait(
        "delete_instance", {"path": clean_path}, COMMAND_TIMEOUT_SECONDS)
    return _result("roblox_delete_instance", outcome.get("ok", False),
                   **{k: v for k, v in outcome.items() if k != "ok"})


def roblox_list_children(path: str, recursive: bool) -> dict[str, Any]:
    try:
        clean_path = _validate_path(path)
    except ValueError as exc:
        return _result("roblox_list_children", False, error=str(exc))
    outcome = get_default_bridge().enqueue_and_wait(
        "list_children", {"path": clean_path, "recursive": bool(recursive)},
        COMMAND_TIMEOUT_SECONDS)
    return _result("roblox_list_children", outcome.get("ok", False),
                   **{k: v for k, v in outcome.items() if k != "ok"})


def roblox_create_model_placeholder(name: str, model_file_path: str,
                                    position: dict, size: dict) -> dict[str, Any]:
    """Placeholder Part for a local model file Studio cannot import directly.

    Roblox Studio has no supported API for importing a local FBX/OBJ/glTF
    file from a plugin, so this creates an anchored Part with matching
    name/size/position plus a StringValue recording the file to import
    manually (Home > Import 3D), instead of pretending the import worked.
    """
    model_file = Path(model_file_path) if isinstance(model_file_path, str) else None
    if model_file is None or not model_file.is_file():
        return _result("roblox_create_model_placeholder", False,
                       error=f"模型檔不存在：{model_file_path}")
    created = roblox_create_instance(
        "Part", name, "Workspace",
        {"Position": position, "Size": size, "Anchored": True,
         "Transparency": 0.5, "Material": {"type": "Enum", "value": "Material.SmoothPlastic"}},
        "")
    if not created.get("ok"):
        return _result("roblox_create_model_placeholder", False,
                       error=created.get("error", "建立佔位物件失敗"),
                       model_file_path=str(model_file))
    marker = roblox_create_instance(
        "StringValue", "KaptiaModelFile", created["path"],
        {"Value": str(model_file)}, "")
    return _result("roblox_create_model_placeholder", True,
                   placeholder_path=created["path"],
                   marker_created=bool(marker.get("ok")),
                   model_file_path=str(model_file),
                   manual_import_required=True,
                   note="本機模型檔無法由插件直接匯入 Studio；請在 Studio 用 "
                        "Home > Import 3D 手動匯入此檔案，再刪除佔位 Part。")


def get_tools() -> dict[str, Any]:
    return {
        "roblox_status": roblox_status,
        "roblox_install_plugin": roblox_install_plugin,
        "roblox_open_studio": roblox_open_studio,
        "roblox_create_instance": roblox_create_instance,
        "roblox_set_properties": roblox_set_properties,
        "roblox_set_script_source": roblox_set_script_source,
        "roblox_delete_instance": roblox_delete_instance,
        "roblox_list_children": roblox_list_children,
        "roblox_create_model_placeholder": roblox_create_model_placeholder,
    }


TOOL_SCHEMAS = {
    "roblox_status": {},
    "roblox_install_plugin": {},
    "roblox_open_studio": {},
    "roblox_create_instance": {"class_name": str, "name": str, "parent_path": str,
                               "properties": dict, "source": str},
    "roblox_set_properties": {"path": str, "properties": dict},
    "roblox_set_script_source": {"path": str, "source": str},
    "roblox_delete_instance": {"path": str},
    "roblox_list_children": {"path": str, "recursive": bool},
    "roblox_create_model_placeholder": {"name": str, "model_file_path": str,
                                        "position": dict, "size": dict},
}

TOOL_DESCRIPTIONS = {
    "roblox_status": "檢查 Roblox Studio 安裝、Kaptia Bridge 插件與連線狀態",
    "roblox_install_plugin": "安裝 Kaptia Bridge 插件到 Roblox Studio（%LOCALAPPDATA%\\Roblox\\Plugins）",
    "roblox_open_studio": "啟動 Roblox Studio 並啟動本機 bridge",
    "roblox_create_instance": (
        "在 Studio 建立物件（Part/Model/Script/LocalScript 等白名單類別）；"
        "parent_path 如 Workspace 或 ServerScriptService；properties 值可用數字/文字/布林或"
        "{\"type\":\"Vector3\",\"value\":[x,y,z]}、{\"type\":\"Color3\",\"value\":[r,g,b]}（0-1）、"
        "{\"type\":\"Enum\",\"value\":\"Material.Plastic\"}；source 僅 Script 類別，"
        "會把 Luau 程式碼寫入該腳本（遊戲邏輯本體），非腳本填空字串"),
    "roblox_set_properties": "設定 Studio 物件屬性（Position/Size/Color/Material/Anchored 等白名單屬性，型別格式同 roblox_create_instance）",
    "roblox_set_script_source": "把 Luau 程式碼寫入既有 Script/LocalScript/ModuleScript 的 Source（遊戲邏輯本體）",
    "roblox_delete_instance": "刪除 Studio 物件（path 至少兩層，不能刪服務）",
    "roblox_list_children": "列出 Studio 物件的子物件（path 如 Workspace）",
    "roblox_create_model_placeholder": (
        "為本機模型檔（Blender 匯出的 FBX/OBJ/glTF）在 Workspace 建立同名同尺寸佔位 Part；"
        "Studio 無法由插件直接匯入本機模型檔，仍需使用者手動 Import 3D，position/size 為 Vector3 typed dict"),
}
