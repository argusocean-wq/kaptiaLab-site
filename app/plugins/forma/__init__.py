"""Forma plugin: simple headless modeling via the ``forma-3d`` npm package.

Forma is a declarative pipe-language modeling engine built for AI
agents. It is invoked as an external process through Node.js/npx with a
pinned package version (``npx -y forma-3d@<version> eval ...``); the
first run downloads the package through npx, which is the normal flow.
forma-3d is GPL-3.0-or-later; Local AI Agent only calls it as a
separate process and does not link or bundle it.

Simple geometry (primitives, boolean cut/bevel, props, furniture) goes
through Forma; complex work (lighting, rendering, animation, rigging)
is routed to Blender by the ``modeling`` plugin.
"""
from __future__ import annotations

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

# Pinned after verifying the npm registry metadata (name, version,
# license GPL-3.0-or-later, engines node>=18). Never float to @latest:
# the CLI surface is part of this plugin's contract.
FORMA_PACKAGE = "forma-3d"
FORMA_VERSION = "0.4.6"
FORMA_SPEC = f"{FORMA_PACKAGE}@{FORMA_VERSION}"
MIN_NODE_MAJOR = 18
FORMATS = {"glb": ".glb", "obj": ".obj", "stl": ".stl"}
MAX_SCRIPT_CHARS = 100_000
MAX_OBJECTS = 100
BUILD_TIMEOUT_SECONDS = 300
INSPECT_TIMEOUT_SECONDS = 120
_NAME_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_ .-]{0,80}$")
_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")


def _result(name: str, ok: bool, **payload: Any) -> dict[str, Any]:
    return {"tool": name, "ok": bool(ok), **payload}


def _settings() -> dict[str, Any]:
    try:
        from plugins.registry import _read_settings
        return _read_settings()
    except Exception:
        return {}


def find_node() -> Path | None:
    return Path(shutil.which("node")) if shutil.which("node") else None


def find_npx() -> Path | None:
    # On Windows npx is npx.cmd; shutil.which resolves PATHEXT for us.
    return Path(shutil.which("npx")) if shutil.which("npx") else None


def node_major_version(node: Path | None = None) -> int | None:
    node = node or find_node()
    if node is None:
        return None
    try:
        proc = subprocess.run([str(node), "--version"], text=True,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              timeout=15, check=False, shell=False,
                              **no_window_kwargs())
    except (OSError, subprocess.TimeoutExpired):
        return None
    match = re.search(r"v(\d+)\.", proc.stdout or "")
    return int(match.group(1)) if match else None


def default_output_dir() -> Path:
    workspace = str(_settings().get("workspace_root") or "").strip()
    if workspace and Path(workspace).is_dir():
        return Path(workspace) / "models"
    root = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "Kaptia"
    return root / "models"


def build_command(npx: Path, script_path: Path, output_path: Path) -> list[str]:
    return [str(npx), "-y", FORMA_SPEC, "eval", "--strict",
            "--out", str(output_path), str(script_path)]


def inspect_command(npx: Path, model_path: Path) -> list[str]:
    return [str(npx), "-y", FORMA_SPEC, "inspect", str(model_path)]


def _num(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} 必須是數字")
    return float(value)


def _vec3(value: Any, field: str, default: list[float]) -> list[float]:
    if value is None:
        return list(default)
    if (not isinstance(value, list) or len(value) != 3
            or any(isinstance(v, bool) or not isinstance(v, (int, float))
                   for v in value)):
        raise ValueError(f"{field} 必須是 3 個數字的陣列")
    return [float(v) for v in value]


def objects_to_script(objects: Any) -> str:
    """Convert a simple primitive spec to a Forma-Pipe script.

    Only primitives with a verified Forma-Pipe form are converted
    (cube -> box, cylinder -> cyl); anything else raises ValueError so
    the caller can route it to Blender or supply a script directly.
    Generated lines contain validated numbers/identifiers only.
    """
    if not isinstance(objects, list) or not 1 <= len(objects) <= MAX_OBJECTS:
        raise ValueError(f"objects 必須是 1–{MAX_OBJECTS} 個物件的陣列")
    lines: list[str] = []
    used: set[str] = set()
    for index, item in enumerate(objects):
        if not isinstance(item, dict):
            raise ValueError(f"objects[{index}] 必須是 JSON object")
        kind = item.get("type")
        scale = _vec3(item.get("scale"), f"objects[{index}].scale", [1, 1, 1])
        location = _vec3(item.get("location"),
                         f"objects[{index}].location", [0, 0, 0])
        if kind == "cube":
            dims = [abs(s) * 2.0 for s in scale]
            expr = f"box({dims[0]:g}, {dims[1]:g}, {dims[2]:g})"
        elif kind == "cylinder":
            radius = abs(scale[0]) or 1.0
            height = abs(scale[2]) * 2.0
            expr = f"cyl({radius:g}, {height:g})"
        else:
            raise ValueError(
                f"objects[{index}].type={kind!r} 無法轉成 Forma 腳本；"
                "請改用 script 直接描述，或交給 Blender")
        color = item.get("color")
        if color is not None:
            rgb = _vec3(color, f"objects[{index}].color", [0.8, 0.8, 0.8])
            if any(not 0.0 <= c <= 1.0 for c in rgb):
                raise ValueError(f"objects[{index}].color 各分量必須介於 0 到 1")
            expr += (f' | mat("mat_{index + 1}", '
                     f"color=({rgb[0]:g}, {rgb[1]:g}, {rgb[2]:g}))")
        if any(location):
            expr += (f" | align(x, center, {location[0]:g})"
                     f" | align(y, center, {location[1]:g})"
                     f" | align(z, center, {location[2]:g})")
        raw_name = str(item.get("name") or f"part_{index + 1}")
        ident = re.sub(r"[^A-Za-z0-9_]", "_", raw_name)
        if not _IDENT_RE.fullmatch(ident) or ident in used:
            ident = f"part_{index + 1}"
        used.add(ident)
        lines.append(f"{ident} = {expr}")
    return "\n".join(lines) + "\n"


def validate_script(script: Any) -> str:
    if not isinstance(script, str) or not script.strip():
        raise ValueError("script 不能是空的")
    if len(script) > MAX_SCRIPT_CHARS:
        raise ValueError(f"script 超過 {MAX_SCRIPT_CHARS} 字元上限")
    if "\x00" in script:
        raise ValueError("script 含有無效字元")
    return script


def forma_status() -> dict[str, Any]:
    node, npx = find_node(), find_npx()
    major = node_major_version(node)
    ready = bool(node and npx and major is not None and major >= MIN_NODE_MAJOR)
    return _result(
        "forma_status", True,
        forma_package=FORMA_SPEC,
        node_executable=str(node) if node else None,
        npx_executable=str(npx) if npx else None,
        node_major=major,
        node_ready=ready,
        output_dir=str(default_output_dir()),
        note=None if ready else
        "需要 Node.js 18 以上（含 npx）；套用模型或安裝流程會自動安裝 Node.js。",
    )


def _run(command: list[str], timeout: int) -> tuple[int | None, str, str | None]:
    """Run a command hidden; return (exit_code, log_tail, error)."""
    try:
        proc = subprocess.run(command, text=True, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, timeout=timeout,
                              check=False, shell=False, **no_window_kwargs())
    except subprocess.TimeoutExpired:
        return None, "", f"Forma 執行逾時（{timeout} 秒）"
    except OSError as exc:
        return None, "", f"執行 Forma 失敗：{exc}"
    return proc.returncode, (proc.stdout or "")[-4000:], None


def forma_build_model(name: str, script: str, objects: list,
                      export_format: str, output_dir: str) -> dict[str, Any]:
    if not isinstance(name, str) or not _NAME_RE.fullmatch(name.strip()):
        return _result("forma_build_model", False,
                       error="name 只能含英數字、底線、空格、點與連字號（1–81 字元）")
    fmt = str(export_format or "glb").strip().lower()
    if fmt not in FORMATS:
        return _result("forma_build_model", False,
                       error=f"export_format 必須是 {sorted(FORMATS)} 之一")
    try:
        source = validate_script(script) if isinstance(script, str) and script.strip() \
            else objects_to_script(objects)
    except ValueError as exc:
        return _result("forma_build_model", False, error=str(exc))
    npx = find_npx()
    if npx is None or find_node() is None:
        return _result("forma_build_model", False, node_ready=False,
                       error="找不到 Node.js/npx：Forma 經 npx 呼叫，"
                             "請先安裝 Node.js 18 以上（套用模型時會自動安裝）。")
    target_dir = Path(output_dir) if isinstance(output_dir, str) and output_dir.strip() \
        else default_output_dir()
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        return _result("forma_build_model", False, error=f"無法建立輸出目錄：{exc}")
    output_path = target_dir / (name.strip() + FORMATS[fmt])
    script_path = target_dir / (name.strip() + ".forma")
    script_path.write_text(source, encoding="utf-8")
    exit_code, log_tail, error = _run(
        build_command(npx, script_path, output_path), BUILD_TIMEOUT_SECONDS)
    if error or exit_code != 0 or not output_path.is_file():
        return _result("forma_build_model", False, exit_code=exit_code,
                       error=error or "Forma 未成功匯出模型檔",
                       log_tail=log_tail, script_path=str(script_path))
    return _result("forma_build_model", True,
                   output_path=str(output_path), format=fmt,
                   bytes=output_path.stat().st_size,
                   script_path=str(script_path), log_tail=log_tail,
                   engine="forma", forma_package=FORMA_SPEC,
                   note="匯入 Roblox Studio 請用 Home > Import 3D 手動匯入此檔案；"
                        "或先用 roblox_create_model_placeholder 建立佔位物件。")


def forma_inspect(model_path: str) -> dict[str, Any]:
    if not isinstance(model_path, str) or not model_path.strip():
        return _result("forma_inspect", False, error="model_path 不能是空的")
    path = Path(model_path.strip())
    if not path.is_file():
        return _result("forma_inspect", False, error=f"找不到模型檔：{path}")
    npx = find_npx()
    if npx is None or find_node() is None:
        return _result("forma_inspect", False, node_ready=False,
                       error="找不到 Node.js/npx，無法執行 Forma inspect。")
    exit_code, log_tail, error = _run(
        inspect_command(npx, path), INSPECT_TIMEOUT_SECONDS)
    if error or exit_code != 0:
        return _result("forma_inspect", False, exit_code=exit_code,
                       error=error or "Forma inspect 失敗", log_tail=log_tail)
    return _result("forma_inspect", True, model_path=str(path),
                   report=log_tail, engine="forma", forma_package=FORMA_SPEC)


def get_tools() -> dict[str, Any]:
    return {"forma_status": forma_status,
            "forma_build_model": forma_build_model,
            "forma_inspect": forma_inspect}


TOOL_SCHEMAS = {
    "forma_status": {},
    "forma_build_model": {"name": str, "script": str, "objects": list,
                          "export_format": str, "output_dir": str},
    "forma_inspect": {"model_path": str},
}

TOOL_DESCRIPTIONS = {
    "forma_status": "檢查 Node.js/npx 與 Forma（forma-3d）可用性",
    "forma_build_model": (
        "Forma 簡易建模：script 為 Forma-Pipe 宣告式腳本（例 "
        "part = box(4, 2, 0.4) | cut(cyl(0.5, 1))），或 script 空字串時用 objects "
        "基本幾何陣列（cube/cylinder，含 location/scale/color）；"
        "export_format 為 glb/obj/stl；output_dir 空字串用預設目錄。"
        "簡易建模優先用 model_build 路由"),
    "forma_inspect": "以 Forma inspect 檢查模型檔幾何資訊（model_path 為本機路徑）",
}
