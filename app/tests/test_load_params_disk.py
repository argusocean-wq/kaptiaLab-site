"""LM Studio stage B: load control, parameters, disk-bound hard-run."""
from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT / "app" / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import laa_engine as eng  # noqa: E402
from model_runtime import (  # noqa: E402
    DEFAULT_PARAMS, check_disk_space, decide_disk_mode, disk_speed_hint,
    load_fields_changed, measure_read_speed, normalize_params)
from ollama_runtime import (  # noqa: E402
    build_ollama_generator, load_ollama_model, ollama_options,
    unload_ollama_model)
from test_laa_engine import write_synth_gguf  # noqa: E402


class NormalizeParamsTests(unittest.TestCase):
    def test_defaults_preserve_old_behaviour(self):
        params = normalize_params(None)
        self.assertEqual(params, DEFAULT_PARAMS)
        self.assertIsNone(params["temperature"])   # automatic
        self.assertIsNone(params["max_tokens"])    # per-mode budget
        self.assertEqual(params["disk_mode"], "auto")

    def test_clamps_and_drops_unknown(self):
        params = normalize_params({
            "temperature": 99, "top_p": 0, "top_k": -5,
            "repeat_penalty": 9, "context_length": 10,
            "threads": 9999, "weight_cache_mb": -1,
            "disk_mode": "bogus", "seed": "42", "evil": "x",
            "kv_on_disk": "yes", "max_tokens": 10 ** 9})
        self.assertEqual(params["temperature"], 2.0)
        self.assertEqual(params["top_p"], 0.01)
        self.assertEqual(params["top_k"], 0)
        self.assertEqual(params["repeat_penalty"], 2.0)
        self.assertEqual(params["context_length"], 256)
        self.assertEqual(params["threads"], 256)
        self.assertEqual(params["weight_cache_mb"], 0)  # pure streaming ok
        self.assertEqual(params["disk_mode"], "auto")
        self.assertEqual(params["seed"], 42)
        self.assertNotIn("evil", params)
        self.assertFalse(params["kv_on_disk"])  # only literal True
        self.assertEqual(params["max_tokens"], 32768)

    def test_empty_strings_mean_automatic(self):
        params = normalize_params({"temperature": "", "seed": "",
                                   "context_length": "", "max_tokens": ""})
        self.assertIsNone(params["temperature"])
        self.assertIsNone(params["seed"])
        self.assertIsNone(params["context_length"])
        self.assertIsNone(params["max_tokens"])

    def test_load_fields_changed(self):
        old = normalize_params({})
        self.assertFalse(load_fields_changed(
            old, normalize_params({"temperature": 0.5})))
        self.assertTrue(load_fields_changed(
            old, normalize_params({"disk_mode": "force"})))
        self.assertTrue(load_fields_changed(
            old, normalize_params({"context_length": 2048})))


class DiskDecisionTests(unittest.TestCase):
    def test_force_and_off(self):
        forced = decide_disk_mode(normalize_params(
            {"disk_mode": "force", "weight_cache_mb": 16}),
            model_bytes=10, available_ram=10 ** 12)
        self.assertEqual(forced["effective"], "disk")
        self.assertEqual(forced["weight_cache_mb"], 16)
        off = decide_disk_mode(normalize_params({"disk_mode": "off"}),
                               model_bytes=10 ** 12, available_ram=1)
        self.assertEqual(off["effective"], "memory")

    def test_auto_hard_runs_when_ram_too_small(self):
        decision = decide_disk_mode(
            normalize_params({"disk_mode": "auto", "weight_cache_mb": 512}),
            model_bytes=8 * 1024 ** 3, available_ram=2 * 1024 ** 3,
            kv_bytes=2 * 1024 ** 3)
        self.assertEqual(decision["effective"], "disk")
        self.assertLessEqual(decision["weight_cache_mb"], 512)
        self.assertTrue(decision["kv_on_disk"])  # huge KV goes to disk
        self.assertIn("硬碟硬跑", decision["reason"])

    def test_auto_memory_when_ram_fits(self):
        decision = decide_disk_mode(normalize_params({}),
                                    model_bytes=1024 ** 3,
                                    available_ram=16 * 1024 ** 3)
        self.assertEqual(decision["effective"], "memory")

    def test_space_check_and_hints(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(check_disk_space(tmp, 1024))
            problem = check_disk_space(tmp, 10 ** 15)
            self.assertIn("硬碟空間不足", problem)
            path = Path(tmp) / "m.gguf"
            path.write_bytes(b"x" * (4 * 1024 * 1024))
            speed = measure_read_speed(path)
            self.assertIsNotNone(speed)
            self.assertGreater(speed, 0)
        hint = disk_speed_hint(120.0)
        self.assertIn("SSD", hint)
        self.assertIn("HDD", hint)
        self.assertIn("120 MB/s", hint)


class EngineStageBTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = str(Path(self.tmp.name) / "synth.gguf")
        write_synth_gguf(self.path)

    def tearDown(self):
        eng.unload_model()
        self.tmp.cleanup()

    def _greedy(self, model, tokens=10):
        gen = eng.build_engine_generator(self.path, model=model)
        return gen([{"role": "user", "content": "hi"}],
                   max_new_tokens=tokens, temperature=0.0)

    def test_disk_tiny_cache_greedy_matches_memory(self):
        memory = eng.LAAModel(self.path)
        try:
            expected = self._greedy(memory)
            self.assertGreater(memory.cached_bytes, 0)
        finally:
            memory.close()
        for cache_mb in (0, 1):
            disk = eng.LAAModel(self.path, cache_budget_mb=cache_mb,
                                disk_mode=True, threads=2)
            try:
                self.assertEqual(self._greedy(disk), expected)
                self.assertLessEqual(disk.cached_bytes,
                                     cache_mb * 1024 * 1024)
                stats = disk.stats()
                self.assertEqual(stats["mode"], "disk")
                self.assertEqual(stats["threads"], 2)
                self.assertIn("未支援", stats["gpu"])
            finally:
                disk.close()

    def test_kv_on_disk_matches_and_cleans_up(self):
        kv_dir = Path(self.tmp.name) / "kv"
        model = eng.LAAModel(self.path, cache_budget_mb=0, disk_mode=True,
                             kv_on_disk=True, kv_dir=kv_dir,
                             context_length=256)
        try:
            first = self._greedy(model)
            second = self._greedy(model)  # prefix reuse over disk KV
            self.assertEqual(first, second)
            self.assertTrue(list(kv_dir.glob("kv-*.bin")))
            self.assertEqual(model.context_length, 256)
            self.assertEqual(model.native_context_length, 512)
        finally:
            model.close()
        self.assertFalse(kv_dir.exists())  # deleted on unload/close

    def test_context_clamped_to_native(self):
        model = eng.LAAModel(self.path, context_length=999999)
        try:
            self.assertEqual(model.context_length, 512)
        finally:
            model.close()

    def test_cancel_between_layers(self):
        calls = {"n": 0}

        def cancel():
            calls["n"] += 1
            return calls["n"] > 3

        model = eng.LAAModel(self.path, cache_budget_mb=0, disk_mode=True)
        try:
            gen = eng.build_engine_generator(
                self.path, model=model, cancel_check=cancel)
            with self.assertRaises(eng.GenerationCancelled):
                gen([{"role": "user", "content": "hi"}], max_new_tokens=5,
                    temperature=0.0)
            # A fresh generation after cancel still works (KV truncated).
            model.cancel_check = None
            gen2 = eng.build_engine_generator(self.path, model=model)
            out = gen2([{"role": "user", "content": "hi"}],
                       max_new_tokens=4, temperature=0.0)
            self.assertTrue(out)
        finally:
            model.close()

    def test_params_reach_sampling_system_and_template(self):
        model = eng.LAAModel(self.path)
        try:
            params = normalize_params({
                "temperature": 0.0, "top_p": 0.5, "top_k": 5,
                "repeat_penalty": 1.0, "seed": 7,
                "system_prompt": "SYS", "chat_template":
                    "[{{role}}]{{content}}\n{{generation_prompt}}[assistant]"})
            gen = eng.build_engine_generator(self.path, model=model,
                                             params=params)
            prompt = model.tokenizer.format_chat(
                [{"role": "system", "content": "SYS"},
                 {"role": "user", "content": "hi"}],
                params["chat_template"])
            self.assertEqual(prompt, "[system]SYS\n[user]hi\n[assistant]")
            out1 = gen([{"role": "user", "content": "hi"}],
                       max_new_tokens=8)  # temperature from panel (0.0)
            out2 = gen([{"role": "user", "content": "hi"}],
                       max_new_tokens=8, temperature=0.0, top_p=0.5,
                       top_k=5, repeat_penalty=1.0)
            self.assertEqual(out1, out2)
            # Explicit argument wins over panel temperature.
            out3 = gen([{"role": "user", "content": "hi"}],
                       max_new_tokens=8, temperature=0.0)
            self.assertEqual(out1, out3)
        finally:
            model.close()

    def test_load_unload_round_trip_with_params(self):
        params = normalize_params({"disk_mode": "force",
                                   "weight_cache_mb": 0, "threads": 2,
                                   "context_length": 256})
        model = eng.load_model(self.path, params)
        self.assertTrue(model.disk_mode)
        self.assertEqual(model.cached_bytes, 0)
        self.assertIs(eng.loaded_model(), model)
        self.assertTrue(eng.unload_model())
        self.assertIsNone(eng.loaded_model())
        self.assertFalse(eng.unload_model())

    def test_read_chat_template(self):
        self.assertIn("<|im_start|>", eng.read_chat_template(self.path))


class OllamaStageBTests(unittest.TestCase):
    def _capture(self, payloads, lines):
        def opener(request, timeout=None):
            payloads.append(json.loads(request.data.decode()))
            return io.BytesIO(("\n".join(json.dumps(x) for x in lines)
                               + "\n").encode())
        return opener

    def test_params_reach_ollama_options_and_system(self):
        payloads = []
        params = normalize_params({
            "context_length": 8192, "threads": 6, "temperature": 0.7,
            "top_p": 0.8, "top_k": 20, "repeat_penalty": 1.05,
            "seed": 3, "system_prompt": "自訂系統"})
        gen = build_ollama_generator(
            "qwen3:8b", params=params,
            opener=self._capture(payloads, [
                {"message": {"content": "好"}, "done": True}]))
        self.assertEqual(gen([{"role": "user", "content": "hi"}],
                             max_new_tokens=64), "好")
        payload = payloads[0]
        self.assertEqual(payload["messages"][0]["content"], "自訂系統")
        options = payload["options"]
        self.assertEqual(options["num_ctx"], 8192)
        self.assertEqual(options["num_thread"], 6)
        self.assertEqual(options["temperature"], 0.7)
        self.assertEqual(options["top_p"], 0.8)
        self.assertEqual(options["top_k"], 20)
        self.assertEqual(options["repeat_penalty"], 1.05)
        self.assertEqual(options["seed"], 3)
        self.assertEqual(options["num_predict"], 64)
        self.assertNotIn("template", payload)  # not faked for Ollama

    def test_explicit_temperature_wins(self):
        options = ollama_options(normalize_params({"temperature": 0.7}),
                                 10, 0.0)
        self.assertEqual(options["temperature"], 0.0)

    def test_load_unload_calls(self):
        payloads = []
        opener = self._capture(payloads, [{"done": True}])
        self.assertTrue(load_ollama_model("m", {}, opener=opener)["ok"])
        self.assertEqual(payloads[0]["keep_alive"], "30m")
        self.assertTrue(unload_ollama_model("m", opener=opener)["ok"])
        self.assertEqual(payloads[1]["keep_alive"], 0)


class PersistenceTests(unittest.TestCase):
    def test_settings_round_trip(self):
        # Stub the desktop webview module; only the settings helpers run.
        import types
        sys.modules.setdefault("webview", types.SimpleNamespace(windows=[]))
        import kaptia_webview as bridge
        with tempfile.TemporaryDirectory() as tmp:
            original_root, original_path = bridge.ROOT, bridge.SETTINGS_PATH
            bridge.ROOT = Path(tmp)
            bridge.SETTINGS_PATH = Path(tmp) / "settings.json"
            try:
                bridge._write_settings({
                    "model_id": "builtin:x.gguf",
                    "generation_params": {"temperature": 0.7,
                                          "disk_mode": "force",
                                          "weight_cache_mb": 0}})
                params = bridge._generation_params()
                self.assertEqual(params["temperature"], 0.7)
                self.assertEqual(params["disk_mode"], "force")
                self.assertEqual(params["weight_cache_mb"], 0)
                # Other settings survive a params save.
                data = bridge._read_settings()
                data["generation_params"] = normalize_params(
                    {"seed": 5})
                bridge._write_settings(data)
                self.assertEqual(bridge._read_settings()["model_id"],
                                 "builtin:x.gguf")
                self.assertEqual(bridge._generation_params()["seed"], 5)
            finally:
                bridge.ROOT, bridge.SETTINGS_PATH = original_root, original_path


class UiStageBTests(unittest.TestCase):
    def test_desktop_panel_single_entry(self):
        html = (ROOT / "app/ui/web/index.html").read_text(encoding="utf-8")
        self.assertEqual(html.count('id="load-params-card"'), 1)
        for marker in ('id="load-status"', 'id="load-model-now"',
                       'id="unload-model-now"', 'id="param-context"',
                       'id="param-threads"', 'id="param-disk-mode"',
                       '強制硬碟', 'id="param-weight-cache"',
                       'id="param-kv-disk"', 'LAA 引擎未支援（CPU）',
                       'id="param-temperature"', 'id="param-top-p"',
                       'id="param-top-k"', 'id="param-repeat"',
                       'id="param-max-tokens"', 'id="param-seed"',
                       'id="param-system"', 'id="param-template"',
                       'id="param-template-original"',
                       "get_generation_params", "save_generation_params",
                       "load_model_now", "unload_model_now",
                       "model_load_status"):
            self.assertIn(marker, html)

    def test_bridge_methods_and_persistence_key(self):
        bridge = (ROOT / "app/scripts/kaptia_webview.py").read_text(
            encoding="utf-8")
        for marker in ("def get_generation_params",
                       "def save_generation_params",
                       "def reset_generation_params",
                       "def load_model_now", "def unload_model_now",
                       "def model_load_status",
                       'data["generation_params"]=new',
                       "params=_generation_params"):
            self.assertIn(marker, bridge)

    def test_preview_sync_and_sw_v33(self):
        html = (ROOT / "index.html").read_text(encoding="utf-8")
        for marker in ('id="pvLoadParams"', 'id="pvLoadNow"',
                       'id="pvUnloadNow"', 'id="pvParamDisk"',
                       "硬碟硬跑", "示範資料", "LAA 引擎未支援（CPU）",
                       "Chat template"):
            self.assertIn(marker, html)
        sw = (ROOT / "sw.js").read_text(encoding="utf-8")
        self.assertIn("kaptia-pages-v35", sw)


if __name__ == "__main__":
    unittest.main()
