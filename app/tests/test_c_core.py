"""C core phase 1: parity with the Python engine, fallback, packaging."""
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

APP = Path(__file__).resolve().parent.parent
ROOT = APP.parent
sys.path.insert(0, str(APP / "scripts"))
sys.path.insert(0, str(APP / "native"))
sys.path.insert(0, str(APP))

import laa_core as core  # noqa: E402
import laa_engine as eng  # noqa: E402


def ensure_built():
    if core.available():
        return True
    import build_core
    if not build_core.build()["ok"]:
        return False
    core._tried = False
    core._lib = None
    return core.available()


BUILT = ensure_built()

# f16 scale-field offsets per type, patched to sane values in raw blocks
F16_OFFSETS = {0: [], 1: [0], 2: [0], 3: [0, 2], 6: [0], 7: [0, 2],
               8: [0], 10: [80, 82], 11: [108], 12: [0, 2], 13: [0, 2],
               14: [208], 20: [0], 23: [0], 30: []}


def random_raw(type_id, blocks, rng):
    _name, elems, block_bytes = eng._TENSOR_TYPES[type_id]
    if type_id == 0:
        return rng.standard_normal(blocks).astype("<f4").tobytes()
    raw = bytearray(rng.integers(0, 256, blocks * block_bytes,
                                 dtype=np.uint8).tobytes())
    for b in range(blocks):
        for off in F16_OFFSETS[type_id]:
            raw[b * block_bytes + off:b * block_bytes + off + 2] = \
                struct.pack("<e", float(rng.uniform(0.001, 0.05)))
        if type_id == 30:
            raw[b * 2:b * 2 + 2] = struct.pack(
                "<H", int(rng.integers(0x3C00, 0x4000)))
    return bytes(raw)


@unittest.skipUnless(BUILT, "no C compiler/library on this machine")
class ParityTests(unittest.TestCase):
    def test_dequantize_all_types_bit_exact(self):
        rng = np.random.default_rng(42)
        for type_id, (name, elems, _bb) in eng._TENSOR_TYPES.items():
            raw = random_raw(type_id, 37, rng)
            want = eng._dequantize_python(type_id, raw, 37 * elems)
            got = core.dequantize(type_id, raw, 37 * elems)
            self.assertIsNotNone(got, name)
            np.testing.assert_array_equal(got, want, err_msg=name)

    def test_quant_matmul_matches_python(self):
        rng = np.random.default_rng(1)
        for type_id, (name, elems, _bb) in eng._TENSOR_TYPES.items():
            if elems == 1:
                continue
            rows, cols = 13, elems * 4
            raw = random_raw(type_id, rows * cols // elems, rng)
            x = rng.standard_normal((3, cols)).astype(np.float32)
            want = x @ eng._dequantize_python(
                type_id, raw, rows * cols).reshape(rows, cols).T
            got = core.quant_matmul(type_id, raw, rows, cols, x)
            np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-3,
                                       err_msg=name)

    def test_norms_softmax_gated_rope(self):
        rng = np.random.default_rng(2)
        x = rng.standard_normal((5, 128)).astype(np.float32)
        w = rng.standard_normal(128).astype(np.float32)
        np.testing.assert_allclose(core.rms_norm(x, w, 1e-5),
                                   eng._rms_norm(x, w, 1e-5), atol=1e-5)
        # _rms_norm above already routes to C; check the formula directly
        want = x / np.sqrt(np.mean(x * x, -1, keepdims=True) + 1e-5) * w
        np.testing.assert_allclose(core.rms_norm(x, w, 1e-5), want, atol=1e-5)
        np.testing.assert_allclose(core.layer_norm(x, w, w, 1e-5),
                                   eng._layer_norm(x, w, w, 1e-5), atol=1e-5)
        probs = core.softmax(x)
        np.testing.assert_allclose(probs.sum(-1), 1.0, atol=1e-5)
        g = rng.standard_normal((4, 256)).astype(np.float32)
        u = rng.standard_normal((4, 256)).astype(np.float32)
        np.testing.assert_allclose(core.gated(g, u, "silu"),
                                   eng._activate(g, "silu") * u, atol=1e-5)
        np.testing.assert_allclose(core.gated(g, u, "gelu"),
                                   eng._activate(g, "gelu") * u, atol=1e-5)
        for interleaved in (True, False):
            xr = rng.standard_normal((3, 4, 64)).astype(np.float32)
            ang = rng.standard_normal((3, 1, 32)).astype(np.float32)
            cos, sin = np.cos(ang), np.sin(ang)
            want = xr.copy()
            if interleaved:
                e, o = xr[:, :, 0::2], xr[:, :, 1::2]
                want[:, :, 0:64:2] = e * cos - o * sin
                want[:, :, 1:64:2] = e * sin + o * cos
            else:
                f, s = xr[:, :, :32], xr[:, :, 32:]
                want[:, :, :32] = f * cos - s * sin
                want[:, :, 32:] = f * sin + s * cos
            np.testing.assert_allclose(
                core.rope(xr, cos, sin, 64, interleaved), want, atol=1e-6)

    def test_attention_decode_window_and_softcap(self):
        rng = np.random.default_rng(3)
        past, kvh, hd, nh = 50, 2, 32, 8
        kbuf = np.zeros((128, kvh, hd), np.float32)
        vbuf = np.zeros((128, kvh, hd), np.float32)
        kbuf[:past] = rng.standard_normal((past, kvh, hd))
        vbuf[:past] = rng.standard_normal((past, kvh, hd))
        q = rng.standard_normal((nh, hd)).astype(np.float32)
        for window, cap in [(0, 0.0), (10, 0.0), (0, 30.0)]:
            got = core.attention_decode(
                q, kbuf[:past], vbuf[:past], scale=1 / np.sqrt(hd),
                softcap=cap, window=window, query_pos=past - 1)
            want = np.zeros((nh, hd), np.float32)
            for h in range(nh):
                s = kbuf[:past, h // (nh // kvh)] @ q[h] / np.sqrt(hd)
                if cap:
                    s = cap * np.tanh(s / cap)
                if window:
                    s = np.where(np.arange(past) <= past - 1 - window,
                                 -np.inf, s)
                s = np.exp(s - s.max())
                want[h] = (s / s.sum()) @ vbuf[:past, h // (nh // kvh)]
            np.testing.assert_allclose(got, want, atol=1e-5)

    def test_status_honest_about_cuda(self):
        status = core.status()
        self.assertTrue(status["available"])
        self.assertEqual(status["backend"], "cpu")
        self.assertFalse(status["cuda"])  # skeleton only, not implemented


class FallbackTests(unittest.TestCase):
    def test_wrappers_return_none_when_unavailable(self):
        saved_lib, saved_tried = core._lib, core._tried
        try:
            core._lib, core._tried = None, True
            self.assertIsNone(core.dequantize(8, b"\0" * 34, 32))
            self.assertIsNone(core.rms_norm(
                np.ones((2, 4), np.float32), np.ones(4, np.float32), 1e-5))
            # engine still dequantizes through the Python path
            out = eng.dequantize(8, b"\0" * 34 * 300, 32 * 300)
            self.assertEqual(out.shape, (9600,))
        finally:
            core._lib, core._tried = saved_lib, saved_tried


@unittest.skipUnless(BUILT, "no C compiler/library on this machine")
class SyntheticModelTests(unittest.TestCase):
    def test_logits_match_python_path(self):
        # Reuse the engine test's synthetic GGUF writer, bigger dims via
        # its fixed shape is too small for C thresholds, so compare the
        # full forward with the core on vs off at the default shape too:
        # output matvec / attention / norms must not change results.
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from test_laa_engine import write_synth_gguf
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "synth.gguf"
            write_synth_gguf(path)
            model = eng.LAAModel(path)
            try:
                model.reset()
                logits_c = model.forward([10, 20, 30, 40])
                nxt_c = int(np.argmax(logits_c))
                logits_c2 = model.forward([nxt_c])
                saved = eng._core
                try:
                    eng._core = None
                    model.reset()
                    logits_py = model.forward([10, 20, 30, 40])
                    nxt_py = int(np.argmax(logits_py))
                    logits_py2 = model.forward([nxt_py])
                finally:
                    eng._core = saved
                self.assertEqual(nxt_c, nxt_py)  # greedy step agrees
                np.testing.assert_allclose(logits_c, logits_py, atol=1e-4)
                np.testing.assert_allclose(logits_c2, logits_py2, atol=1e-4)
                stats = model.stats()
                self.assertIn("c-core", stats["execution_path"])
                self.assertFalse(stats["c_core"]["cuda"])
            finally:
                model.close()


class PackagingTests(unittest.TestCase):
    def test_sources_and_build_scripts_present(self):
        for rel in ("native/laa_core.c", "native/laa_core.h",
                    "native/build_core.py", "native/build_core.bat",
                    "native/build_core.sh", "scripts/laa_core.py"):
            self.assertTrue((APP / rel).is_file(), rel)
        c_source = (APP / "native/laa_core.c").read_text(encoding="utf-8")
        self.assertNotIn("llama.cpp", c_source.replace(
            "no llama.cpp", "").replace("No llama.cpp", ""))
        self.assertIn("LAA_WITH_CUDA",
                      (APP / "native/laa_core.h").read_text(encoding="utf-8"))

    def test_installer_builds_core_softly(self):
        installer = (APP / "installer/webview_installer.py").read_text(
            encoding="utf-8")
        self.assertIn('"native"/"build_core.py"', installer)
        self.assertIn('"--soft"', installer)
        self.assertIn("不影響安裝", installer)

    def test_preflight_reports_c_core_without_blocking(self):
        from scripts.environment_preflight import probe_c_core, run_preflight
        probe = probe_c_core()
        self.assertIn("library", probe)
        self.assertIn("compiler", probe)
        report = run_preflight(
            include_network=False, include_vcredist=False,
            probes={"c_core": lambda: {"library": False, "compiler": None},
                    "nvidia": lambda: {"gpus": []},
                    "display_adapters": lambda: [],
                    "optional_tools": lambda: {}})
        check = next(c for c in report["checks"] if c["id"] == "c_core")
        self.assertEqual(check["status"], "warn")
        self.assertEqual(check["action"], "optional")
        self.assertIn("Python", check["detail"])

    def test_release_notes_and_sw(self):
        self.assertIn("kaptia-pages-v45",
                      (ROOT / "sw.js").read_text(encoding="utf-8"))
        self.assertIn("v2.65",
                      (APP / "RELEASE_NOTES.md").read_text(encoding="utf-8"))
        self.assertTrue((ROOT / "docs/release-notes/v2.65.md").exists())
        data = json.loads((ROOT / "release-notes.json").read_text(
            encoding="utf-8"))
        self.assertIn("v2.65", data)
        self.assertIn("CUDA", data["v2.65"]["zh-TW"])


if __name__ == "__main__":
    unittest.main()
