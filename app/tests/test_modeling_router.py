"""Modeling router (Forma simple / Blender complex) tests; all mocked."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from plugins import registry
from plugins.blender import build_render_script, validate_render_options
from plugins.forma import (
    FORMA_SPEC, build_command, forma_build_model, inspect_command,
    objects_to_script,
)
from plugins.modeling import classify_modeling_task, model_build

CUBE = [{"type": "cube", "name": "box1", "scale": [1, 1, 1]}]


class ClassifyTests(unittest.TestCase):
    def test_simple_goes_to_forma(self):
        for text in ("做一張簡易桌子", "建模一個道具箱子", "零件布林切割", ""):
            self.assertEqual(
                classify_modeling_task(text, CUBE)["engine"], "forma", text)

    def test_complex_goes_to_blender(self):
        for text in ("幫場景打光並渲染", "lighting and render the scene",
                     "做骨骼綁定動畫", "粒子火焰模擬", "UV 展開複雜材質"):
            decision = classify_modeling_task(text, CUBE)
            self.assertEqual(decision["engine"], "blender", text)
            self.assertTrue(decision["complex_terms"], text)

    def test_many_objects_is_scene_level_blender(self):
        decision = classify_modeling_task("一堆箱子", CUBE * 41)
        self.assertEqual(decision["engine"], "blender")

    def test_explicit_engine_wins(self):
        self.assertEqual(
            classify_modeling_task("渲染打光", CUBE, engine="forma")["engine"],
            "forma")
        self.assertEqual(
            classify_modeling_task("簡易桌子", CUBE, engine="blender")["engine"],
            "blender")
        with self.assertRaises(ValueError):
            classify_modeling_task("x", CUBE, engine="maya")


class FormaTests(unittest.TestCase):
    def test_version_is_pinned(self):
        self.assertRegex(FORMA_SPEC, r"^forma-3d@\d+\.\d+\.\d+$")
        command = build_command(Path("npx"), Path("a.forma"), Path("a.glb"))
        self.assertEqual(command[:3], ["npx", "-y", FORMA_SPEC])
        self.assertIn("eval", command)
        self.assertIn("--out", command)
        inspect = inspect_command(Path("npx"), Path("a.glb"))
        self.assertEqual(inspect[:3], ["npx", "-y", FORMA_SPEC])
        self.assertIn("inspect", inspect)

    def test_objects_to_script(self):
        script = objects_to_script([
            {"type": "cube", "name": "top", "scale": [2, 1, 0.5],
             "color": [1, 0, 0]},
            {"type": "cylinder", "name": "leg", "scale": [0.5, 0.5, 2],
             "location": [1, 0, 0]},
        ])
        self.assertIn("top = box(4, 2, 1)", script)
        self.assertIn("leg = cyl(0.5, 4)", script)
        with self.assertRaises(ValueError):
            objects_to_script([{"type": "sphere"}])
        with self.assertRaises(ValueError):
            objects_to_script([])

    def test_build_model_mocked_subprocess(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "chair.glb"

            def fake_run(command, **kwargs):
                self.assertIn(FORMA_SPEC, command)
                self.assertTrue(kwargs.get("shell") is False)
                out.write_bytes(b"glb")
                return mock.Mock(returncode=0, stdout="ok")

            with mock.patch("plugins.forma.find_npx", return_value=Path("npx")), \
                    mock.patch("plugins.forma.find_node", return_value=Path("node")), \
                    mock.patch("plugins.forma.subprocess.run", side_effect=fake_run):
                result = forma_build_model("chair", "", CUBE, "glb", tmp)
            self.assertTrue(result["ok"], result)
            self.assertEqual(result["engine"], "forma")
            self.assertTrue(Path(result["script_path"]).is_file())

    def test_build_model_without_node_is_honest(self):
        with mock.patch("plugins.forma.find_npx", return_value=None), \
                mock.patch("plugins.forma.find_node", return_value=None):
            result = forma_build_model("chair", "", CUBE, "glb", "")
        self.assertFalse(result["ok"])
        self.assertFalse(result["node_ready"])


class BlenderRenderTests(unittest.TestCase):
    def test_render_options_defaults_and_validation(self):
        options = validate_render_options({})
        self.assertEqual(len(options["lights"]), 2)
        self.assertEqual(options["resolution"], [1280, 720])
        with self.assertRaises(ValueError):
            validate_render_options({"lights": [{"type": "LASER"}]})
        with self.assertRaises(ValueError):
            validate_render_options({"resolution": [0, 720]})
        with self.assertRaises(ValueError):
            validate_render_options({"render_engine": "VRAY"})

    def test_render_script_has_lights_camera_and_png(self):
        from plugins.blender import validate_spec
        script = build_render_script(validate_spec(CUBE),
                                     validate_render_options({}),
                                     Path("out.png"))
        self.assertIn("bpy.data.lights.new", script)
        self.assertIn("bpy.data.cameras.new", script)
        self.assertIn("scene.camera", script)
        self.assertIn("file_format = 'PNG'", script)
        self.assertIn("bpy.ops.render.render(write_still=True)", script)


class RouterTests(unittest.TestCase):
    def test_simple_routes_to_forma(self):
        with mock.patch("plugins.forma.forma_build_model",
                        return_value={"ok": True, "output_path": "x.glb"}) as forma:
            result = model_build("chair", "簡易椅子", CUBE, "", "glb", "", "auto")
        self.assertTrue(result["ok"])
        self.assertEqual(result["engine"], "forma")
        forma.assert_called_once()

    def test_render_routes_to_blender_render(self):
        with mock.patch("plugins.blender.blender_render_model",
                        return_value={"ok": True, "output_path": "x.png"}) as render:
            result = model_build("room", "場景打光渲染", CUBE, "", "glb", "", "auto")
        self.assertTrue(result["ok"])
        self.assertEqual(result["engine"], "blender")
        render.assert_called_once()

    def test_forma_failure_falls_back_to_blender(self):
        with mock.patch("plugins.forma.forma_build_model",
                        return_value={"ok": False, "error": "npx 失敗"}), \
                mock.patch("plugins.blender.blender_build_model",
                           return_value={"ok": True, "output_path": "x.fbx"}):
            result = model_build("chair", "簡易椅子", CUBE, "", "glb", "", "auto")
        self.assertTrue(result["ok"])
        self.assertEqual(result["engine"], "blender")
        self.assertEqual(result["fallback_from"], "forma")

    def test_explicit_forma_does_not_fall_back(self):
        with mock.patch("plugins.forma.forma_build_model",
                        return_value={"ok": False, "error": "npx 失敗"}), \
                mock.patch("plugins.blender.blender_build_model") as blender:
            result = model_build("chair", "簡易椅子", CUBE, "", "glb", "", "forma")
        self.assertFalse(result["ok"])
        self.assertEqual(result["engine"], "forma")
        blender.assert_not_called()

    def test_plugins_registered(self):
        plugins = {p["id"]: p for p in registry.list_plugins({})}
        self.assertIn("forma", plugins)
        self.assertIn("modeling", plugins)
        self.assertIn("forma_build_model", plugins["forma"]["tools"])
        self.assertIn("model_build", plugins["modeling"]["tools"])
        self.assertIn("blender_render_model", plugins["blender"]["tools"])
        tools = registry.load_plugin_tools({})
        for name in ("forma_status", "forma_build_model", "forma_inspect",
                     "model_build", "blender_render_model"):
            self.assertIn(name, tools)


if __name__ == "__main__":
    unittest.main()
