"""Modeling router: simple modeling via Forma, complex via Blender.

Routing rule (user-specified): simple geometry — primitives, boolean
cut/bevel, parts, props, furniture — is built with Forma (headless,
via Node.js/npx). Complex work — lighting, rendering, animation,
rigging, particles, complex materials/UV, scene-level builds — stays
on Blender's background pipeline. An explicitly requested engine is
always honoured; if Forma fails or is unavailable the router falls
back to Blender and says so in the result.
"""
from __future__ import annotations

from typing import Any

# Task features only Blender's pipeline handles here. Matched against
# the free-text description (and a Forma script, defensively).
COMPLEX_TERMS = (
    "打光", "燈光", "光源", "渲染", "render", "lighting", "light rig",
    "動畫", "animation", "骨骼", "綁定", "rigging", "rig ",
    "粒子", "particle", "煙霧", "火焰模擬", "流體", "布料模擬",
    "uv 展開", "uv展開", "uv unwrap", "複雜材質", "材質節點",
    "shader", "場景級", "整個場景", "scene-level", "攝影機", "相機運鏡",
    "camera animation", "cycles", "eevee",
)
SIMPLE_TERMS = (
    "簡易", "簡單", "基本幾何", "零件", "道具", "家具", "桌子", "椅子",
    "箱子", "盒子", "布林", "切割", "倒角", "bevel", "boolean", "cut",
    "primitive", "prop", "furniture", "part",
)
# Specs beyond this many objects are treated as scene-level work.
MAX_SIMPLE_OBJECTS = 40
ENGINES = {"auto", "forma", "blender"}


def _result(ok: bool, **payload: Any) -> dict[str, Any]:
    return {"tool": "model_build", "ok": bool(ok), **payload}


def classify_modeling_task(description: str = "", objects: Any = None,
                           script: str = "", engine: str = "auto") -> dict[str, Any]:
    """Decide the engine for a modeling task. Pure and unit-testable.

    Returns {"engine": "forma"|"blender", "reason": str,
    "complex_terms": [...]}. An explicit engine request wins over
    every heuristic.
    """
    requested = str(engine or "auto").strip().lower()
    if requested not in ENGINES:
        raise ValueError(f"engine 必須是 {sorted(ENGINES)} 之一")
    if requested != "auto":
        return {"engine": requested, "reason": "使用者指定引擎",
                "complex_terms": []}
    text = f"{description or ''}\n{script or ''}".casefold()
    hits = [term for term in COMPLEX_TERMS if term in text]
    if hits:
        return {"engine": "blender",
                "reason": "複雜建模（" + "、".join(hits[:3]) + "），使用 Blender",
                "complex_terms": hits}
    count = len(objects) if isinstance(objects, list) else 0
    if count > MAX_SIMPLE_OBJECTS:
        return {"engine": "blender",
                "reason": f"物件數 {count} 超過簡易上限 {MAX_SIMPLE_OBJECTS}，"
                          "視為場景級建模，使用 Blender",
                "complex_terms": []}
    return {"engine": "forma",
            "reason": "簡易建模，使用 Forma",
            "complex_terms": []}


def _plugin_enabled(plugin_id: str) -> bool:
    try:
        from plugins.registry import discover_plugins, is_enabled
        for manifest in discover_plugins():
            if manifest["id"] == plugin_id:
                return is_enabled(manifest)
    except Exception:
        pass
    return True


def _run_forma(name: str, script: str, objects: list,
               export_format: str, output_dir: str) -> dict[str, Any]:
    from plugins.forma import forma_build_model
    fmt = str(export_format or "glb").strip().lower()
    if fmt == "gltf":
        fmt = "glb"
    if fmt == "fbx":
        return {"ok": False,
                "error": "Forma 不支援 FBX 匯出（支援 glb/obj/stl）"}
    return forma_build_model(name, script, objects, fmt, output_dir)


def _run_blender(name: str, description: str, objects: list,
                 export_format: str, output_dir: str,
                 complex_terms: list[str]) -> dict[str, Any]:
    from plugins.blender import blender_build_model, blender_render_model
    wants_render = any(term in (description or "").casefold()
                       for term in ("渲染", "render", "打光", "燈光", "lighting"))
    if wants_render:
        return blender_render_model(name, objects, {}, output_dir)
    fmt = str(export_format or "fbx").strip().lower()
    if fmt == "glb":
        fmt = "gltf"
    if fmt == "stl":
        return {"ok": False,
                "error": "Blender 路徑不支援 STL 匯出（支援 fbx/obj/gltf）"}
    return blender_build_model(name, objects, fmt, output_dir)


def model_build(name: str, description: str, objects: list, script: str,
                export_format: str, output_dir: str,
                engine: str) -> dict[str, Any]:
    """Route a modeling task to Forma (simple) or Blender (complex)."""
    try:
        decision = classify_modeling_task(description, objects, script, engine)
    except ValueError as exc:
        return _result(False, error=str(exc))
    chosen, reason = decision["engine"], decision["reason"]
    explicit = str(engine or "auto").strip().lower() != "auto"

    if chosen == "forma":
        if not _plugin_enabled("forma"):
            if explicit:
                return _result(False, engine="forma", route_reason=reason,
                               error="Forma 插件已停用；請在設定頁啟用，"
                                     "或指定 engine=blender")
            result = _run_blender(name, description, objects, export_format,
                                  output_dir, decision["complex_terms"]) \
                if objects else {"ok": False, "error": "Forma 已停用且無 objects 可交給 Blender"}
            return _result(bool(result.get("ok")), engine="blender",
                           route_reason=reason, fallback_from="forma",
                           fallback_reason="Forma 插件已停用", result=result)
        result = _run_forma(name, script, objects, export_format, output_dir)
        if result.get("ok") or explicit:
            return _result(bool(result.get("ok")), engine="forma",
                           route_reason=reason, result=result)
        # Auto mode: Forma failed/unavailable -> fall back to Blender
        # when the spec can be expressed as primitives.
        if objects:
            fallback = _run_blender(name, description, objects, export_format,
                                    output_dir, decision["complex_terms"])
            return _result(bool(fallback.get("ok")), engine="blender",
                           route_reason=reason, fallback_from="forma",
                           fallback_reason=result.get("error") or "Forma 失敗",
                           result=fallback)
        return _result(False, engine="forma", route_reason=reason,
                       error=result.get("error") or "Forma 失敗",
                       result=result)

    if not _plugin_enabled("blender"):
        return _result(False, engine="blender", route_reason=reason,
                       error="Blender 插件已停用；請在設定頁啟用")
    if not objects:
        return _result(False, engine="blender", route_reason=reason,
                       error="Blender 路徑需要 objects 基本幾何規格；"
                             "只有 Forma script 時請指定 engine=forma")
    result = _run_blender(name, description, objects, export_format,
                          output_dir, decision["complex_terms"])
    return _result(bool(result.get("ok")), engine="blender",
                   route_reason=reason, result=result)


def get_tools() -> dict[str, Any]:
    return {"model_build": model_build}


TOOL_SCHEMAS = {
    "model_build": {"name": str, "description": str, "objects": list,
                    "script": str, "export_format": str,
                    "output_dir": str, "engine": str},
}

TOOL_DESCRIPTIONS = {
    "model_build": (
        "建模路由（建模任務優先用這個）：description 描述任務，路由自動分流——"
        "簡易建模（基本幾何/零件/道具/布林切割）用 Forma，複雜建模"
        "（打光/渲染/動畫/綁定/粒子/場景級）用 Blender；engine 可填 "
        "auto/forma/blender（指定時遵從）；script 為 Forma-Pipe 腳本（可空），"
        "objects 為基本幾何陣列（可空陣列）；export_format 為 glb/obj/stl/fbx；"
        "output_dir 空字串用預設目錄。結果含 engine 與 route_reason，"
        "Forma 失敗會自動 fallback Blender 並標示"),
}
