"""LAA's own inference engine + token/s display tests."""
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import laa_engine as eng  # noqa: E402


def write_synth_gguf(path, arch="llama", tokenizer="gpt2", seed=7):
    rng = np.random.default_rng(seed)
    E, H, KV, HD, F, L, V = 64, 4, 2, 16, 128, 2, 259

    def w(*shape):
        return (rng.standard_normal(shape) * 0.08).astype(np.float32)

    tensors = {"token_embd.weight": w(V, E)}
    for i in range(L):
        p = f"blk.{i}."
        tensors[p + "attn_norm.weight"] = np.ones(E, dtype=np.float32)
        tensors[p + "attn_q.weight"] = w(H * HD, E)
        tensors[p + "attn_k.weight"] = w(KV * HD, E)
        tensors[p + "attn_v.weight"] = w(KV * HD, E)
        tensors[p + "attn_output.weight"] = w(E, H * HD)
        tensors[p + "ffn_norm.weight"] = np.ones(E, dtype=np.float32)
        tensors[p + "ffn_gate.weight"] = w(F, E)
        tensors[p + "ffn_up.weight"] = w(F, E)
        tensors[p + "ffn_down.weight"] = w(E, F)
    tensors["output_norm.weight"] = np.ones(E, dtype=np.float32)
    tokens = [eng._BYTE_ENCODER[b] for b in range(256)] + \
        ["<|im_start|>", "<|im_end|>", "<|endoftext|>"]
    meta = {
        "general.architecture": arch, "general.alignment": 32,
        f"{arch}.embedding_length": E, f"{arch}.block_count": L,
        f"{arch}.attention.head_count": H,
        f"{arch}.attention.head_count_kv": KV,
        f"{arch}.attention.layer_norm_rms_epsilon": 1e-5,
        f"{arch}.rope.freq_base": 10000.0, f"{arch}.context_length": 512,
        "tokenizer.ggml.model": tokenizer,
        "tokenizer.ggml.tokens": tokens, "tokenizer.ggml.merges": [],
        "tokenizer.ggml.token_type": [1] * 256 + [3, 3, 3],
        "tokenizer.ggml.bos_token_id": 258,
        "tokenizer.ggml.eos_token_id": 257,
        "tokenizer.ggml.add_bos_token": False,
        "tokenizer.chat_template": "<|im_start|>{% for m in messages %}{% endfor %}",
    }

    def s(x):
        b = x.encode()
        return struct.pack("<Q", len(b)) + b

    def val(v):
        if isinstance(v, str):
            return struct.pack("<I", 8) + s(v)
        if isinstance(v, bool):
            return struct.pack("<I", 7) + struct.pack("<?", v)
        if isinstance(v, int):
            return struct.pack("<I", 4) + struct.pack("<I", v)
        if isinstance(v, float):
            return struct.pack("<I", 6) + struct.pack("<f", v)
        if v and isinstance(v[0], str):
            return (struct.pack("<I", 9) + struct.pack("<I", 8)
                    + struct.pack("<Q", len(v)) + b"".join(s(x) for x in v))
        return (struct.pack("<I", 9) + struct.pack("<I", 5)
                + struct.pack("<Q", len(v))
                + b"".join(struct.pack("<i", x) for x in v))

    out = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(meta))
    for k, v in meta.items():
        out += s(k) + val(v)
    offset, infos, blobs = 0, b"", []
    for name, arr in tensors.items():
        dims = list(reversed(arr.shape))
        infos += (s(name) + struct.pack("<I", len(dims))
                  + b"".join(struct.pack("<Q", d) for d in dims)
                  + struct.pack("<IQ", 0, offset))
        blob = arr.astype("<f4").tobytes()
        blobs.append(blob)
        offset += len(blob)
        pad = (32 - offset % 32) % 32
        blobs.append(b"\0" * pad)
        offset += pad
    out += infos
    out += b"\0" * ((32 - len(out) % 32) % 32)
    Path(path).write_bytes(out + b"".join(blobs))
    return tensors


class DequantTests(unittest.TestCase):
    def test_q8_0_known_vector(self):
        raw = struct.pack("<e", 0.5) + bytes(
            struct.pack("<32b", *range(-16, 16)))
        out = eng.dequantize(8, raw, 32)
        np.testing.assert_allclose(out, np.arange(-16, 16) * 0.5)

    def test_q4_0_known_vector(self):
        raw = struct.pack("<e", 2.0) + bytes([0x21] * 16)
        out = eng.dequantize(2, raw, 32)
        np.testing.assert_allclose(out[:16], (1 - 8) * 2.0)
        np.testing.assert_allclose(out[16:], (2 - 8) * 2.0)

    def test_q5_0_known_vector(self):
        # d=1, qh bit0 set -> first low nibble gains +16, then -16 offset.
        raw = struct.pack("<eI", 1.0, 1) + bytes([0x00] * 16)
        out = eng.dequantize(6, raw, 32)
        self.assertEqual(out[0], 0.0)
        self.assertEqual(out[1], -16.0)
        self.assertEqual(out[16], -16.0)

    def test_q4_k_known_vector(self):
        # d=1, dmin=0, all scales=1 (low 6 bits), qs nibbles = 3 / 5.
        scales = bytes([1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1])
        raw = struct.pack("<ee", 1.0, 0.0) + scales + bytes([0x53] * 128)
        out = eng.dequantize(12, raw, 256)
        np.testing.assert_allclose(out[:32], 3.0)
        np.testing.assert_allclose(out[32:64], 5.0)
        np.testing.assert_allclose(out[64:96], 3.0)

    def test_q6_k_known_vector(self):
        # ql/qh zero -> q=-32; scales=1, d=0.25 -> -8 everywhere.
        raw = bytes(128 + 64) + bytes([1] * 16) + struct.pack("<e", 0.25)
        out = eng.dequantize(14, raw, 256)
        np.testing.assert_allclose(out, -8.0)

    def test_f16_bf16(self):
        np.testing.assert_allclose(
            eng.dequantize(1, struct.pack("<2e", 1.5, -2.0), 2), [1.5, -2.0])
        bits = np.array([0x3F80, 0xC000], dtype="<u2").tobytes()
        np.testing.assert_allclose(eng.dequantize(30, bits, 2), [1.0, -2.0])


class EngineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = str(Path(self.tmp.name) / "synth.gguf")
        write_synth_gguf(self.path)
        self.model = eng.LAAModel(self.path)

    def tearDown(self):
        self.model.close()
        self.tmp.cleanup()

    def test_support_check_and_unsupported(self):
        self.assertEqual(eng.check_supported(self.path)["arch"], "llama")
        bad = str(Path(self.tmp.name) / "gemma.gguf")
        write_synth_gguf(bad, arch="gemma3")
        with self.assertRaises(eng.EngineUnavailable):
            eng.check_supported(bad)
        bad2 = str(Path(self.tmp.name) / "spm.gguf")
        write_synth_gguf(bad2, tokenizer="llama")
        with self.assertRaises(eng.EngineUnavailable):
            eng.check_supported(bad2)

    def test_tokenizer_round_trip_and_specials(self):
        tok = self.model.tokenizer
        for text in ("Hello world", "你好，台灣！123", "line1\nline2"):
            self.assertEqual(tok.decode(tok.encode(text)), text)
        ids = tok.encode("<|im_start|>user\nhi<|im_end|>")
        self.assertEqual(ids[0], 256)
        self.assertEqual(ids[-1], 257)
        prompt = tok.format_chat([{"role": "user", "content": "hi"}])
        self.assertTrue(prompt.startswith("<|im_start|>user"))
        self.assertTrue(prompt.endswith("<|im_start|>assistant\n"))

    def test_kv_cache_matches_full_forward(self):
        ids = self.model.tokenizer.encode("Hello world, this is a test")
        self.model.reset()
        full = self.model.forward(ids)
        self.model.reset()
        self.model.forward(ids[:-1])
        step = self.model.forward([ids[-1]])
        np.testing.assert_allclose(full, step, atol=1e-5)

    def test_generate_stream_stats_and_determinism(self):
        gen = eng.build_engine_generator(self.path, model=self.model)
        stats, chunks = [], []
        out1 = gen([{"role": "user", "content": "hi"}], max_new_tokens=12,
                   temperature=0.0, on_token=chunks.append,
                   on_stats=lambda n, r: stats.append((n, r)))
        out2 = gen([{"role": "user", "content": "hi"}], max_new_tokens=12,
                   temperature=0.0)
        self.assertEqual(out1, out2)
        self.assertTrue(stats)
        self.assertEqual(stats[-1][0], 12)
        self.assertGreater(stats[-1][1], 0)  # average token/s

    def test_prefix_cache_reuse_matches_fresh(self):
        gen = eng.build_engine_generator(self.path, model=self.model)
        first = gen([{"role": "user", "content": "hi"}], max_new_tokens=8,
                    temperature=0.0)
        # Second call shares the system-prompt prefix; result must match
        # a fresh model exactly (KV truncation correctness).
        second = gen([{"role": "user", "content": "hi"}], max_new_tokens=8,
                     temperature=0.0)
        self.assertEqual(first, second)
        self.assertGreater(self.model.n_past, 0)

    def test_generate_cancel(self):
        gen = eng.build_engine_generator(
            self.path, model=self.model, cancel_check=lambda: True)
        with self.assertRaises(eng.GenerationCancelled):
            gen([{"role": "user", "content": "hi"}], max_new_tokens=5)

    def test_sampling_seed_deterministic(self):
        logits = np.random.default_rng(1).standard_normal(100).astype(np.float32)
        a = [eng.sample_token(logits, temperature=0.8,
                              rng=np.random.default_rng(42)) for _ in range(1)]
        b = [eng.sample_token(logits, temperature=0.8,
                              rng=np.random.default_rng(42)) for _ in range(1)]
        self.assertEqual(a, b)
        self.assertEqual(
            eng.sample_token(logits, temperature=0.0), int(np.argmax(logits)))


class TokenRateTests(unittest.TestCase):
    def test_live_and_average_rate(self):
        now = [100.0]
        rate = eng.TokenRate(clock=lambda: now[0])
        rate.start()
        rate.tick()
        now[0] += 0.5
        self.assertAlmostEqual(rate.tick(), 2.0)   # (2-1)/0.5
        now[0] += 0.5
        self.assertAlmostEqual(rate.tick(), 2.0)   # (3-1)/1.0
        self.assertAlmostEqual(rate.average(), 3.0)


class IntegrationTests(unittest.TestCase):
    root = Path(__file__).resolve().parent.parent.parent

    def test_prepare_does_not_download_engine(self):
        import llama_runtime
        called = []
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "m.gguf"
            model.write_bytes(b"x" * (11 * 1024 * 1024))
            result = llama_runtime.prepare_builtin_model(
                "builtin:m.gguf", "4bit",
                ensure_engine_fn=lambda: called.append(True),
                ensure_model_fn=lambda: model)
        self.assertTrue(result["ok"])
        self.assertEqual(result["backend"], "laa-engine")
        self.assertEqual(called, [])

    def test_installer_no_engine_download(self):
        text = (self.root / "app/installer/webview_installer.py").read_text()
        self.assertNotIn("ensure_engine", text)
        self.assertIn("LAA 自研推論引擎已內建", text)

    def test_token_rate_ui_desktop_and_preview(self):
        desktop = (self.root / "app/ui/web/index.html").read_text()
        self.assertIn('id="token-rate"', desktop)
        self.assertIn("token/s", desktop)
        preview = (self.root / "index.html").read_text()
        self.assertIn('id="pvTokenRate"', preview)
        self.assertIn("token/s", preview)
        sw = (self.root / "sw.js").read_text()
        self.assertIn("kaptia-pages-v30", sw)

    def test_numpy_is_runtime_dependency(self):
        req = (self.root / "app/requirements.txt").read_text()
        self.assertIn("numpy", req)


if __name__ == "__main__":
    unittest.main()
