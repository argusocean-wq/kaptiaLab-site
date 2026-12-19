"""Plugin registry, Roblox bridge, and Blender tool tests (no real apps)."""
import json
import threading
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

import pytest

from plugins import registry
from plugins.blender import build_bpy_script, build_command, validate_spec
from plugins.roblox_studio import (
    LUA_SOURCE, find_studio_executable, render_lua_plugin, validate_properties,
)
from plugins.roblox_studio.bridge import ALLOWED_COMMANDS, RobloxBridge

APP_ROOT = Path(__file__).resolve().parents[1]


# -- registry ----------------------------------------------------------------

def test_discovers_bundled_plugins():
    plugins = {p["id"]: p for p in registry.list_plugins({})}
    assert {"roblox_studio", "blender"} <= set(plugins)
    assert plugins["roblox_studio"]["enabled"] is True
    assert "roblox_create_instance" in plugins["roblox_studio"]["tools"]
    assert "blender_build_model" in plugins["blender"]["tools"]


def test_enabled_state_persists_and_gates_tools(tmp_path):
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"model_id": "keep-me"}), encoding="utf-8")
    result = registry.set_plugin_enabled("blender", False, settings)
    assert result["ok"] is True
    data = json.loads(settings.read_text(encoding="utf-8"))
    assert data["model_id"] == "keep-me"
    assert data["plugins_enabled"] == {"blender": False}
    tools = registry.load_plugin_tools(data)
    assert "blender_build_model" not in tools
    assert "roblox_create_instance" in tools
    assert registry.set_plugin_enabled("nope", True, settings)["ok"] is False


def test_plugin_schemas_match_manifest_tools():
    schemas = registry.plugin_tool_schemas({})
    tools = registry.load_plugin_tools({})
    for manifest in registry.discover_plugins():
        if not registry.is_enabled(manifest, {}):
            continue  # e.g. control ships disabled; its tools must not load
        for name in manifest["tools"]:
            assert name in tools, name
            assert name in schemas, name


def test_dispatch_exposes_plugin_tools_and_rejects_bad_args():
    from scripts.kaptia_tools import dispatch_tool
    assert dispatch_tool("roblox_status", {})["ok"] is True
    bad = dispatch_tool("roblox_create_instance", {
        "class_name": "Workspace", "name": "x", "parent_path": "Workspace",
        "properties": {}, "source": ""})
    assert bad["ok"] is False
    assert dispatch_tool("blender_status", {})["ok"] is True


def test_agent_loop_accepts_plugin_tools_only_when_enabled():
    from scripts.kaptia_agent_loop import _validate_request
    request = _validate_request({"action": "tool", "name": "roblox_list_children",
                                 "arguments": {"path": "Workspace", "recursive": True}})
    assert request["name"] == "roblox_list_children"
    with pytest.raises(ValueError):
        _validate_request({"action": "tool", "name": "roblox_eval_luau",
                           "arguments": {"code": "print(1)"}})


# -- Roblox validation ---------------------------------------------------------

def test_validate_properties_typed_values():
    clean = validate_properties({
        "Position": {"type": "Vector3", "value": [0, 5, 0]},
        "Color": {"type": "Color3", "value": [1, 0, 0]},
        "Material": {"type": "Enum", "value": "Material.Plastic"},
        "Anchored": True,
    })
    assert clean["Position"] == {"type": "Vector3", "value": [0.0, 5.0, 0.0]}
    with pytest.raises(ValueError):
        validate_properties({"Source": "print(1)"})
    with pytest.raises(ValueError):
        validate_properties({"Position": {"type": "Vector3", "value": [0, 5]}})


def test_lua_plugin_source_and_rendering():
    text = LUA_SOURCE.read_text(encoding="utf-8")
    for needle in ("HttpService", "Instance.new", "ChangeHistoryService",
                   "create_instance", "set_script_source", "list_children",
                   "__KAPTIA_TOKEN__"):
        assert needle in text
    rendered = render_lua_plugin("secret-token", 17654)
    assert "secret-token" in rendered
    assert "__KAPTIA_TOKEN__" not in rendered
    assert "__KAPTIA_PORT__" not in rendered
    assert "17654" in rendered


def test_find_studio_executable(tmp_path):
    version = tmp_path / "Roblox" / "Versions" / "version-abc"
    version.mkdir(parents=True)
    exe = version / "RobloxStudioBeta.exe"
    exe.write_bytes(b"MZ")
    assert find_studio_executable(tmp_path) == exe
    assert find_studio_executable(tmp_path / "missing") is None


# -- bridge --------------------------------------------------------------------

def _request(port, path, token, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}", data=data,
        headers={"X-Kaptia-Token": token, "Content-Type": "application/json"},
        method="POST" if data else "GET")
    with urllib.request.urlopen(request, timeout=5) as response:
        return json.loads(response.read().decode())


def test_bridge_round_trip_and_token():
    bridge = RobloxBridge("t" * 40, port=0)
    assert bridge.start()["ok"] is True
    try:
        with pytest.raises(urllib.error.HTTPError) as excinfo:
            _request(bridge.port, "/poll", "wrong-token")
        assert excinfo.value.code == 401

        outcome = {}
        worker = threading.Thread(target=lambda: outcome.update(
            bridge.enqueue_and_wait("list_children",
                                    {"path": "Workspace", "recursive": False}, 5)))
        worker.start()
        command = None
        for _ in range(50):
            command = _request(bridge.port, "/poll", "t" * 40)["command"]
            if command:
                break
            threading.Event().wait(0.05)
        assert command["type"] == "list_children"
        assert bridge.studio_connected is True
        _request(bridge.port, "/result", "t" * 40,
                 {"id": command["id"], "ok": True,
                  "result": {"path": "Workspace", "count": 0, "children": []}})
        worker.join(5)
        assert outcome["ok"] is True and outcome["count"] == 0
    finally:
        bridge.stop()


def test_bridge_whitelist_and_timeout_when_not_connected():
    bridge = RobloxBridge("t" * 40, port=0)
    rejected = bridge.enqueue_and_wait("eval_luau", {"code": "print(1)"}, 0.1)
    assert rejected["ok"] is False
    assert set(rejected["allowed_commands"]) == ALLOWED_COMMANDS
    outcome = bridge.enqueue_and_wait("list_children", {"path": "Workspace"}, 0.3)
    bridge.stop()
    assert outcome["ok"] is False
    assert outcome["connected"] is False
    assert "未連線" in outcome["error"]


# -- Blender -------------------------------------------------------------------

def test_blender_spec_and_script_generation(tmp_path):
    spec = validate_spec([{"type": "cube", "name": "Base",
                           "location": [0, 0, 1], "color": [1, 0, 0]},
                          {"type": "sphere"}])
    assert spec[1]["scale"] == [1.0, 1.0, 1.0]
    output = tmp_path / "model.fbx"
    script = build_bpy_script(spec, output, "fbx")
    assert "primitive_cube_add" in script
    assert "primitive_uv_sphere_add" in script
    assert "export_scene.fbx" in script
    assert "KAPTIA_EXPORT_OK" in script
    compile(script, "model.bpy.py", "exec")
    assert build_command(Path("/opt/blender"), tmp_path / "s.py") == [
        "/opt/blender", "--background", "--python", str(tmp_path / "s.py")]
    with pytest.raises(ValueError):
        validate_spec([{"type": "monkey"}])
    with pytest.raises(ValueError):
        validate_spec([{"type": "cube", "color": [2, 0, 0]}])


def test_blender_build_model_mocks_subprocess(tmp_path):
    from plugins import blender as blender_plugin

    def fake_run(command, **kwargs):
        assert "--background" in command
        assert kwargs.get("shell") is False
        (tmp_path / "Castle.fbx").write_bytes(b"FBX")
        return mock.Mock(returncode=0, stdout="KAPTIA_EXPORT_OK")

    with mock.patch.object(blender_plugin, "find_blender",
                           return_value=Path("/opt/blender")), \
         mock.patch.object(blender_plugin.subprocess, "run", side_effect=fake_run):
        result = blender_plugin.blender_build_model(
            "Castle", [{"type": "cube", "name": "Tower"}], "fbx", str(tmp_path))
    assert result["ok"] is True
    assert result["output_path"].endswith("Castle.fbx")
    assert (tmp_path / "Castle.bpy.py").is_file()


def test_blender_missing_is_honest(tmp_path):
    from plugins import blender as blender_plugin
    with mock.patch.object(blender_plugin, "find_blender", return_value=None):
        result = blender_plugin.blender_build_model(
            "Castle", [{"type": "cube"}], "fbx", str(tmp_path))
    assert result["ok"] is False
    assert result["blender_installed"] is False
