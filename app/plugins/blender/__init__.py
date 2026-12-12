"""Blender plugin: headless modeling via ``blender --background --python``.

The agent describes a model as a list of primitives; this plugin turns
that into a bpy script, runs Blender in the background (no console
window), and exports FBX/OBJ/glTF into the workspace. The generated
script only contains validated numbers/strings from the spec, never
free-form code from the model.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

try:
    from scripts.no_window import no_window_kwargs
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    from no_window import no_window_kwargs  # type: ignore

PRIMITIVES = {"cube", "sphere", "cylinder", "cone", "torus", "plane"}
FORMATS = {"fbx": ".fbx", "obj": ".obj", "gltf": ".glb"}
MAX_OBJECTS = 100
BUILD_TIMEOUT_SECONDS = 300
_NAME_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_ .-]{0,80}$")


def _result(name: str, ok: bool, **payload: Any) -> dict[str, Any]:
    return {"tool": name, "ok": bool(ok), **payload}


def _settings() -> dict[str, Any]:
    try:
        from plugins.registry import _read_settings
        return _read_settings()
    except Exception:
        return {}


def find_blender() -> Path | None:
    """Locate Blender: env/settings override, PATH, then common install dirs."""
    for candidate in (os.environ.get("KAPTIA_BLENDER_PATH", ""),
                      str(_settings().get("blender_path") or "")):
        if candidate.strip() and Path(candidate.strip()).is_file():
            return Path(candidate.strip())
    on_path = shutil.which("blender")
    if on_path:
        return Path(on_path)
    roots = []
    for env_name in ("ProgramFiles", "ProgramFiles(x86)"):
        if os.environ.get(env_name):
            roots.append(Path(os.environ[env_name]) / "Blender Foundation")
    roots += [Path("/Applications/Blender.app/Contents/MacOS"),
              Path("/usr/bin"), Path("/usr/local/bin"), Path("/snap/bin")]
    candidates: list[Path] = []
    for root in roots:
        if not root.is_dir():
            continue
        candidates += list(root.glob("Blender*/blender.exe"))
        candidates += [root / name for name in ("blender", "Blender")
                       if (root / name).is_file()]
    existing = [p for p in candidates if p.is_file()]
    if not existing:
        return None
    return max(existing, key=lambda p: p.stat().st_mtime)


def default_output_dir() -> Path:
    workspace = str(_settings().get("workspace_root") or "").strip()
    if workspace and Path(workspace).is_dir():
        return Path(workspace) / "models"
    root = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "Kaptia"
    return root / "models"


def _vec3(value: Any, field: str, default: list[float]) -> list[float]:
    if value is None:
        return list(default)
    if (not isinstance(value, list) or len(value) != 3
            or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in value)):
        raise ValueError(f"{field} 必須是 3 個數字的陣列")
    return [float(v) for v in value]


def validate_spec(objects: Any) -> list[dict[str, Any]]:
    """Validate the primitive list; raises ValueError on bad input."""
    if not isinstance(objects, list) or not 1 <= len(objects) <= MAX_OBJECTS:
        raise ValueError(f"objects 必須是 1–{MAX_OBJECTS} 個物件的陣列")
    clean = []
    for index, item in enumerate(objects):
        if not isinstance(item, dict):
            raise ValueError(f"objects[{index}] 必須是 JSON object")
        kind = item.get("type")
        if kind not in PRIMITIVES:
            raise ValueError(f"objects[{index}].type 必須是 {sorted(PRIMITIVES)} 之一")
        name = item.get("name") or f"{kind}_{index + 1}"
        if not isinstance(name, str) or not _NAME_RE.fullmatch(name):
            raise ValueError(f"objects[{index}].name 格式無效")
        color = _vec3(item.get("color"), f"objects[{index}].color", [0.8, 0.8, 0.8])
        if any(not 0.0 <= component <= 1.0 for component in color):
            raise ValueError(f"objects[{index}].color 各分量必須介於 0 到 1")
        clean.append({
            "type": kind,
            "name": name,
            "location": _vec3(item.get("location"), f"objects[{index}].location", [0, 0, 0]),
            "scale": _vec3(item.get("scale"), f"objects[{index}].scale", [1, 1, 1]),
            "rotation_deg": _vec3(item.get("rotation_deg"),
                                  f"objects[{index}].rotation_deg", [0, 0, 0]),
            "color": color,
        })
    return clean


_ADD_CALLS = {
    "cube": "bpy.ops.mesh.primitive_cube_add(size=2.0)",
    "sphere": "bpy.ops.mesh.primitive_uv_sphere_add(radius=1.0)",
    "cylinder": "bpy.ops.mesh.primitive_cylinder_add(radius=1.0, depth=2.0)",
    "cone": "bpy.ops.mesh.primitive_cone_add(radius1=1.0, depth=2.0)",
    "torus": "bpy.ops.mesh.primitive_torus_add(major_radius=1.0, minor_radius=0.25)",
    "plane": "bpy.ops.mesh.primitive_plane_add(size=2.0)",
}

_EXPORT_CALLS = {
    "fbx": "bpy.ops.export_scene.fbx(filepath=OUTPUT_PATH, use_selection=False)",
    "obj": ("(bpy.ops.wm.obj_export(filepath=OUTPUT_PATH) "
            "if hasattr(bpy.ops.wm, 'obj_export') "
            "else bpy.ops.export_scene.obj(filepath=OUTPUT_PATH))"),
    "gltf": ("bpy.ops.export_scene.gltf(filepath=OUTPUT_PATH, "
             "export_format='GLB')"),
}


def build_bpy_script(objects: list[dict[str, Any]], output_path: Path,
                     export_format: str) -> str:
    """Render the bpy script for a validated spec. Pure and unit-testable."""
    spec_json = json.dumps(objects, ensure_ascii=False)
    lines = [
        "import bpy, json, math",
        f"SPEC = json.loads({spec_json!r})",
        f"OUTPUT_PATH = {str(output_path)!r}",
        "bpy.ops.object.select_all(action='SELECT')",
        "bpy.ops.object.delete(use_global=False)",
        "for item in SPEC:",
    ]
    for kind, call in _ADD_CALLS.items():
        keyword = "if" if kind == "cube" else "elif"
        lines.append(f"    {keyword} item['type'] == {kind!r}: {call}")
    lines += [
        "    obj = bpy.context.active_object",
        "    obj.name = item['name']",
        "    obj.location = item['location']",
        "    obj.scale = item['scale']",
        "    obj.rotation_euler = [math.radians(v) for v in item['rotation_deg']]",
        "    material = bpy.data.materials.new(name=item['name'] + '_material')",
        "    material.use_nodes = True",
        "    bsdf = material.node_tree.nodes.get('Principled BSDF')",
        "    if bsdf:",
        "        bsdf.inputs['Base Color'].default_value = (*item['color'], 1.0)",
        "    obj.data.materials.append(material)",
        _EXPORT_CALLS[export_format],
        "print('KAPTIA_EXPORT_OK ' + OUTPUT_PATH)",
    ]
    return "\n".join(lines) + "\n"


def build_command(blender: Path, script_path: Path) -> list[str]:
    return [str(blender), "--background", "--python", str(script_path)]


def blender_status() -> dict[str, Any]:
    blender = find_blender()
    return _result("blender_status", True,
                   blender_executable=str(blender) if blender else None,
                   blender_installed=blender is not None,
                   output_dir=str(default_output_dir()))


def blender_build_model(name: str, objects: list, export_format: str,
                        output_dir: str) -> dict[str, Any]:
    if not isinstance(name, str) or not _NAME_RE.fullmatch(name.strip()):
        return _result("blender_build_model", False,
                       error="name 只能含英數字、底線、空格、點與連字號（1–81 字元）")
    fmt = str(export_format or "fbx").strip().lower()
    if fmt not in FORMATS:
        return _result("blender_build_model", False,
                       error=f"export_format 必須是 {sorted(FORMATS)} 之一")
    try:
        spec = validate_spec(objects)
    except ValueError as exc:
        return _result("blender_build_model", False, error=str(exc))
    blender = find_blender()
    if blender is None:
        return _result("blender_build_model", False, blender_installed=False,
                       error="找不到 Blender：請安裝 Blender，或在設定檔設定 blender_path，"
                             "或設定環境變數 KAPTIA_BLENDER_PATH。")
    target_dir = Path(output_dir) if isinstance(output_dir, str) and output_dir.strip() \
        else default_output_dir()
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        return _result("blender_build_model", False, error=f"無法建立輸出目錄：{exc}")
    output_path = target_dir / (name.strip() + FORMATS[fmt])
    script_path = target_dir / (name.strip() + ".bpy.py")
    script_path.write_text(build_bpy_script(spec, output_path, fmt), encoding="utf-8")
    command = build_command(blender, script_path)
    try:
        proc = subprocess.run(command, text=True, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, timeout=BUILD_TIMEOUT_SECONDS,
                              check=False, shell=False, **no_window_kwargs())
    except subprocess.TimeoutExpired:
        return _result("blender_build_model", False, timed_out=True,
                       error=f"Blender 建模逾時（{BUILD_TIMEOUT_SECONDS} 秒）",
                       script_path=str(script_path))
    except OSError as exc:
        return _result("blender_build_model", False,
                       error=f"執行 Blender 失敗：{exc}", script_path=str(script_path))
    log_tail = (proc.stdout or "")[-4000:]
    if proc.returncode != 0 or not output_path.is_file():
        return _result("blender_build_model", False, exit_code=proc.returncode,
                       error="Blender 未成功匯出模型檔", log_tail=log_tail,
                       script_path=str(script_path))
    return _result("blender_build_model", True,
                   output_path=str(output_path), format=fmt,
                   bytes=output_path.stat().st_size, object_count=len(spec),
                   script_path=str(script_path), log_tail=log_tail,
                   note="匯入 Roblox Studio 請用 Home > Import 3D 手動匯入此檔案；"
                        "或先用 roblox_create_model_placeholder 建立佔位物件。")


LIGHT_TYPES = {"SUN", "POINT", "SPOT", "AREA"}
RENDER_TIMEOUT_SECONDS = 900
MAX_LIGHTS = 16


def validate_render_options(options: Any) -> dict[str, Any]:
    """Validate lighting/camera/render options; defaults give a studio setup."""
    if options is None:
        options = {}
    if not isinstance(options, dict):
        raise ValueError("options 必須是 JSON object")
    lights_in = options.get("lights")
    if lights_in is None:
        lights_in = [
            {"type": "SUN", "location": [5, -5, 10], "energy": 3.0},
            {"type": "POINT", "location": [-6, -4, 6], "energy": 300.0},
        ]
    if not isinstance(lights_in, list) or not 1 <= len(lights_in) <= MAX_LIGHTS:
        raise ValueError(f"options.lights 必須是 1–{MAX_LIGHTS} 盞燈的陣列")
    lights = []
    for index, item in enumerate(lights_in):
        if not isinstance(item, dict):
            raise ValueError(f"options.lights[{index}] 必須是 JSON object")
        kind = str(item.get("type") or "POINT").strip().upper()
        if kind not in LIGHT_TYPES:
            raise ValueError(
                f"options.lights[{index}].type 必須是 {sorted(LIGHT_TYPES)} 之一")
        energy = item.get("energy", 100.0)
        if isinstance(energy, bool) or not isinstance(energy, (int, float)) \
                or not 0 < float(energy) <= 100000:
            raise ValueError(f"options.lights[{index}].energy 必須介於 0 到 100000")
        color = _vec3(item.get("color"), f"options.lights[{index}].color",
                      [1, 1, 1])
        if any(not 0.0 <= c <= 1.0 for c in color):
            raise ValueError(f"options.lights[{index}].color 各分量必須介於 0 到 1")
        lights.append({
            "type": kind,
            "location": _vec3(item.get("location"),
                              f"options.lights[{index}].location", [5, -5, 10]),
            "energy": float(energy),
            "color": color,
        })
    camera_in = options.get("camera") or {}
    if not isinstance(camera_in, dict):
        raise ValueError("options.camera 必須是 JSON object")
    camera = {
        "location": _vec3(camera_in.get("location"), "options.camera.location",
                          [8, -8, 6]),
        "rotation_deg": _vec3(camera_in.get("rotation_deg"),
                              "options.camera.rotation_deg", [60, 0, 45]),
        "lens_mm": camera_in.get("lens_mm", 50),
    }
    if isinstance(camera["lens_mm"], bool) \
            or not isinstance(camera["lens_mm"], (int, float)) \
            or not 5 <= float(camera["lens_mm"]) <= 500:
        raise ValueError("options.camera.lens_mm 必須介於 5 到 500")
    camera["lens_mm"] = float(camera["lens_mm"])
    resolution = options.get("resolution") or [1280, 720]
    if not isinstance(resolution, list) or len(resolution) != 2 or any(
            isinstance(v, bool) or not isinstance(v, int)
            or not 16 <= v <= 8192 for v in resolution):
        raise ValueError("options.resolution 必須是 [寬, 高] 整數，各介於 16 到 8192")
    engine = str(options.get("render_engine") or "BLENDER_EEVEE_NEXT").strip().upper()
    if engine not in {"BLENDER_EEVEE_NEXT", "BLENDER_EEVEE", "CYCLES"}:
        raise ValueError("options.render_engine 必須是 BLENDER_EEVEE_NEXT 或 CYCLES")
    return {"lights": lights, "camera": camera,
            "resolution": [int(resolution[0]), int(resolution[1])],
            "render_engine": engine}


def build_render_script(objects: list[dict[str, Any]], render_options: dict[str, Any],
                        output_path: Path) -> str:
    """bpy script: build primitives, add lights/camera, render a PNG."""
    spec_json = json.dumps(objects, ensure_ascii=False)
    opts_json = json.dumps(render_options, ensure_ascii=False)
    lines = [
        "import bpy, json, math",
        f"SPEC = json.loads({spec_json!r})",
        f"OPTS = json.loads({opts_json!r})",
        f"OUTPUT_PATH = {str(output_path)!r}",
        "bpy.ops.object.select_all(action='SELECT')",
        "bpy.ops.object.delete(use_global=False)",
        "for item in SPEC:",
    ]
    for kind, call in _ADD_CALLS.items():
        keyword = "if" if kind == "cube" else "elif"
        lines.append(f"    {keyword} item['type'] == {kind!r}: {call}")
    lines += [
        "    obj = bpy.context.active_object",
        "    obj.name = item['name']",
        "    obj.location = item['location']",
        "    obj.scale = item['scale']",
        "    obj.rotation_euler = [math.radians(v) for v in item['rotation_deg']]",
        "    material = bpy.data.materials.new(name=item['name'] + '_material')",
        "    material.use_nodes = True",
        "    bsdf = material.node_tree.nodes.get('Principled BSDF')",
        "    if bsdf:",
        "        bsdf.inputs['Base Color'].default_value = (*item['color'], 1.0)",
        "    obj.data.materials.append(material)",
        "for index, light in enumerate(OPTS['lights']):",
        "    data = bpy.data.lights.new(name=f'light_{index + 1}', type=light['type'])",
        "    data.energy = light['energy']",
        "    data.color = light['color']",
        "    light_obj = bpy.data.objects.new(name=f'light_{index + 1}', object_data=data)",
        "    light_obj.location = light['location']",
        "    bpy.context.collection.objects.link(light_obj)",
        "cam_data = bpy.data.cameras.new(name='camera')",
        "cam_data.lens = OPTS['camera']['lens_mm']",
        "cam_obj = bpy.data.objects.new(name='camera', object_data=cam_data)",
        "cam_obj.location = OPTS['camera']['location']",
        "cam_obj.rotation_euler = [math.radians(v) for v in OPTS['camera']['rotation_deg']]",
        "bpy.context.collection.objects.link(cam_obj)",
        "scene = bpy.context.scene",
        "scene.camera = cam_obj",
        "try:",
        "    scene.render.engine = OPTS['render_engine']",
        "except TypeError:",
        "    scene.render.engine = 'BLENDER_EEVEE'",
        "scene.render.resolution_x = OPTS['resolution'][0]",
        "scene.render.resolution_y = OPTS['resolution'][1]",
        "scene.render.image_settings.file_format = 'PNG'",
        "scene.render.filepath = OUTPUT_PATH",
        "bpy.ops.render.render(write_still=True)",
        "print('KAPTIA_RENDER_OK ' + OUTPUT_PATH)",
    ]
    return "\n".join(lines) + "\n"


def blender_render_model(name: str, objects: list, options: dict,
                         output_dir: str) -> dict[str, Any]:
    """Complex path: build primitives, light the scene, render a PNG."""
    if not isinstance(name, str) or not _NAME_RE.fullmatch(name.strip()):
        return _result("blender_render_model", False,
                       error="name 只能含英數字、底線、空格、點與連字號（1–81 字元）")
    try:
        spec = validate_spec(objects)
        render_options = validate_render_options(options)
    except ValueError as exc:
        return _result("blender_render_model", False, error=str(exc))
    blender = find_blender()
    if blender is None:
        return _result("blender_render_model", False, blender_installed=False,
                       error="找不到 Blender：請安裝 Blender，或在設定檔設定 blender_path，"
                             "或設定環境變數 KAPTIA_BLENDER_PATH。")
    target_dir = Path(output_dir) if isinstance(output_dir, str) and output_dir.strip() \
        else default_output_dir()
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        return _result("blender_render_model", False, error=f"無法建立輸出目錄：{exc}")
    output_path = target_dir / (name.strip() + ".png")
    script_path = target_dir / (name.strip() + ".render.bpy.py")
    script_path.write_text(
        build_render_script(spec, render_options, output_path), encoding="utf-8")
    try:
        proc = subprocess.run(build_command(blender, script_path), text=True,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              timeout=RENDER_TIMEOUT_SECONDS, check=False,
                              shell=False, **no_window_kwargs())
    except subprocess.TimeoutExpired:
        return _result("blender_render_model", False, timed_out=True,
                       error=f"Blender 渲染逾時（{RENDER_TIMEOUT_SECONDS} 秒）",
                       script_path=str(script_path))
    except OSError as exc:
        return _result("blender_render_model", False,
                       error=f"執行 Blender 失敗：{exc}", script_path=str(script_path))
    log_tail = (proc.stdout or "")[-4000:]
    if proc.returncode != 0 or not output_path.is_file():
        return _result("blender_render_model", False, exit_code=proc.returncode,
                       error="Blender 未成功渲染 PNG", log_tail=log_tail,
                       script_path=str(script_path))
    return _result("blender_render_model", True,
                   output_path=str(output_path), format="png",
                   bytes=output_path.stat().st_size, object_count=len(spec),
                   light_count=len(render_options["lights"]),
                   resolution=render_options["resolution"],
                   script_path=str(script_path), log_tail=log_tail,
                   engine="blender")


def get_tools() -> dict[str, Any]:
    return {"blender_status": blender_status,
            "blender_build_model": blender_build_model,
            "blender_render_model": blender_render_model}


TOOL_SCHEMAS = {
    "blender_status": {},
    "blender_build_model": {"name": str, "objects": list,
                            "export_format": str, "output_dir": str},
    "blender_render_model": {"name": str, "objects": list,
                             "options": dict, "output_dir": str},
}

TOOL_DESCRIPTIONS = {
    "blender_status": "檢查 Blender 安裝路徑與模型輸出目錄",
    "blender_build_model": (
        "Blender 後台建模並匯出模型檔：objects 為基本幾何陣列，每項 "
        "{\"type\":\"cube|sphere|cylinder|cone|torus|plane\",\"name\":\"...\","
        "\"location\":[x,y,z],\"scale\":[x,y,z],\"rotation_deg\":[x,y,z],\"color\":[r,g,b]}"
        "（color 0-1，其餘可省略）；export_format 為 fbx/obj/gltf；output_dir 空字串用預設目錄"),
    "blender_render_model": (
        "Blender 複雜建模＋打光渲染：objects 同 blender_build_model；options 可含 "
        "lights（[{type:SUN|POINT|SPOT|AREA,location,energy,color}]）、"
        "camera（{location,rotation_deg,lens_mm}）、resolution [寬,高]、"
        "render_engine（BLENDER_EEVEE_NEXT/CYCLES），省略用預設棚燈；輸出 PNG"),
}
