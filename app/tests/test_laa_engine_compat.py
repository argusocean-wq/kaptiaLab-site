"""Compatibility expansion tests: new architectures, SentencePiece
tokenizer, Q2_K/Q3_K/IQ4 dequant, MoE routing, fast-path consistency.

Synthetic GGUFs only -- real-model verification results live in
docs/engine-compat-benchmark.md.
"""
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import laa_engine as eng  # noqa: E402

E, H, KV, HD, F, L, V = 64, 4, 2, 16, 128, 2, 259


def write_gguf(path, arch, tensors, meta_extra=None, tokenizer="gpt2"):
    if tokenizer == "gpt2":
        tokens = [eng._BYTE_ENCODER[b] for b in range(256)] + \
            ["<|im_start|>", "<|im_end|>", "<|endoftext|>"]
        tok_meta = {
            "tokenizer.ggml.tokens": tokens, "tokenizer.ggml.merges": [],
            "tokenizer.ggml.token_type": [1] * 256 + [3, 3, 3],
            "tokenizer.ggml.bos_token_id": 258,
            "tokenizer.ggml.eos_token_id": 257,
            "tokenizer.ggml.add_bos_token": False,
            "tokenizer.chat_template": "<|im_start|>{% endfor %}",
        }
    else:  # SentencePiece-style
        tokens = ["<pad>", "<eos>", "<bos>", "<unk>", "▁", "▁H", "e", "l",
                  "o", "▁world", "你", "好"] + \
            [f"<0x{b:02X}>" for b in range(256)]
        tok_meta = {
            "tokenizer.ggml.tokens": tokens,
            "tokenizer.ggml.scores": [0.0] * 4 + [-1.0, -0.5, -2.0, -2.0,
                                                   -2.0, -0.6, -1.0, -1.0]
            + [-10.0] * 256,
            "tokenizer.ggml.token_type": [3, 3, 3, 3] + [1] * 8 + [6] * 256,
            "tokenizer.ggml.bos_token_id": 2,
            "tokenizer.ggml.eos_token_id": 1,
            "tokenizer.ggml.unknown_token_id": 3,
            "tokenizer.ggml.add_bos_token": True,
            "tokenizer.ggml.add_space_prefix": True,
            "tokenizer.chat_template":
                "<start_of_turn>user\n{{x}}<end_of_turn>\n",
        }
        tensors = dict(tensors)
        embd = tensors["token_embd.weight"]
        tensors["token_embd.weight"] = np.resize(
            embd, (len(tokens), embd.shape[1])).astype(np.float32)
    meta = {
        "general.architecture": arch, "general.alignment": 32,
        f"{arch}.embedding_length": E, f"{arch}.block_count": L,
        f"{arch}.attention.head_count": H,
        f"{arch}.attention.head_count_kv": KV,
        f"{arch}.attention.key_length": HD,
        f"{arch}.attention.layer_norm_rms_epsilon": 1e-5,
        f"{arch}.rope.freq_base": 10000.0, f"{arch}.context_length": 512,
        "tokenizer.ggml.model": tokenizer,
    }
    meta.update(tok_meta)
    meta.update(meta_extra or {})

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
        if v and isinstance(v[0], float):
            return (struct.pack("<I", 9) + struct.pack("<I", 6)
                    + struct.pack("<Q", len(v))
                    + b"".join(struct.pack("<f", x) for x in v))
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


def base_tensors(seed=3, *, post_norms=False, qk_norm=False, biases=False,
                 fused_qkv=False, fused_gate_up=False, ungated=False,
                 moe=False, ln_bias=False, parallel=False):
    rng = np.random.default_rng(seed)

    def w(*shape):
        return (rng.standard_normal(shape) * 0.08).astype(np.float32)

    tensors = {"token_embd.weight": w(V, E)}
    for i in range(L):
        p = f"blk.{i}."
        tensors[p + "attn_norm.weight"] = np.ones(E, dtype=np.float32)
        if ln_bias:
            tensors[p + "attn_norm.bias"] = np.zeros(E, dtype=np.float32)
        if fused_qkv:
            tensors[p + "attn_qkv.weight"] = w((H + 2 * KV) * HD, E)
            if biases:
                tensors[p + "attn_qkv.bias"] = np.zeros(
                    (H + 2 * KV) * HD, dtype=np.float32)
        else:
            tensors[p + "attn_q.weight"] = w(H * HD, E)
            tensors[p + "attn_k.weight"] = w(KV * HD, E)
            tensors[p + "attn_v.weight"] = w(KV * HD, E)
            if biases:
                tensors[p + "attn_q.bias"] = np.zeros(H * HD, np.float32)
                tensors[p + "attn_k.bias"] = np.zeros(KV * HD, np.float32)
                tensors[p + "attn_v.bias"] = np.zeros(KV * HD, np.float32)
        tensors[p + "attn_output.weight"] = w(E, H * HD)
        if biases:
            tensors[p + "attn_output.bias"] = np.zeros(E, np.float32)
        if qk_norm:
            tensors[p + "attn_q_norm.weight"] = np.ones(HD, np.float32)
            tensors[p + "attn_k_norm.weight"] = np.ones(HD, np.float32)
        if post_norms:
            tensors[p + "post_attention_norm.weight"] = np.ones(E, np.float32)
            tensors[p + "post_ffw_norm.weight"] = np.ones(E, np.float32)
        if not parallel:
            tensors[p + "ffn_norm.weight"] = np.ones(E, dtype=np.float32)
            if ln_bias:
                tensors[p + "ffn_norm.bias"] = np.zeros(E, np.float32)
        if moe:
            n_exp = 4
            tensors[p + "ffn_gate_inp.weight"] = w(n_exp, E)
            tensors[p + "ffn_gate_exps.weight"] = w(n_exp, F, E)
            tensors[p + "ffn_up_exps.weight"] = w(n_exp, F, E)
            tensors[p + "ffn_down_exps.weight"] = w(n_exp, E, F)
        elif fused_gate_up:
            tensors[p + "ffn_up.weight"] = w(2 * F, E)
            tensors[p + "ffn_down.weight"] = w(E, F)
        elif ungated:
            tensors[p + "ffn_up.weight"] = w(F, E)
            tensors[p + "ffn_up.bias"] = np.zeros(F, np.float32)
            tensors[p + "ffn_down.weight"] = w(E, F)
            tensors[p + "ffn_down.bias"] = np.zeros(E, np.float32)
        else:
            tensors[p + "ffn_gate.weight"] = w(F, E)
            tensors[p + "ffn_up.weight"] = w(F, E)
            tensors[p + "ffn_down.weight"] = w(E, F)
    tensors["output_norm.weight"] = np.ones(E, dtype=np.float32)
    if ln_bias:
        tensors["output_norm.bias"] = np.zeros(E, np.float32)
    return tensors


class ArchForwardTests(unittest.TestCase):
    def run_arch(self, arch, tensors, meta=None, tokenizer="gpt2"):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "m.gguf")
            write_gguf(path, arch, tensors, meta, tokenizer)
            self.assertEqual(eng.check_supported(path)["arch"], arch)
            model = eng.LAAModel(path)
            try:
                ids = model.tokenizer.encode("Hello world")
                model.reset()
                full = model.forward(ids)
                model.reset()
                model.forward(ids[:-1])
                step = model.forward([ids[-1]])
                np.testing.assert_allclose(full, step, atol=1e-4)
                self.assertTrue(np.all(np.isfinite(full)))
                return model.stats()
            finally:
                model.close()

    def test_gemma3_post_norms_qk_norm_spm(self):
        stats = self.run_arch(
            "gemma3", base_tensors(post_norms=True, qk_norm=True),
            {"gemma3.attention.sliding_window": 64}, tokenizer="llama")
        self.assertEqual(stats["tokenizer"], "llama")

    def test_gemma2_softcap_sliding(self):
        self.run_arch("gemma2", base_tensors(post_norms=True), {
            "gemma2.attention.sliding_window": 64,
            "gemma2.attention.logit_softcapping": 50.0,
            "gemma2.final_logit_softcapping": 30.0,
            "gemma2.attention.query_pre_attn_scalar": 16.0})

    def test_phi3_fused(self):
        self.run_arch("phi3", base_tensors(fused_qkv=True,
                                           fused_gate_up=True,
                                           biases=True),
                      {"phi3.rope.dimension_count": 8})

    def test_qwen3moe_sparse(self):
        stats = self.run_arch("qwen3moe", base_tensors(moe=True), {
            "qwen3moe.expert_count": 4, "qwen3moe.expert_used_count": 2})
        self.assertEqual(stats["experts"], 4)
        self.assertEqual(stats["experts_used"], 2)

    def test_llama_moe_mixtral_style(self):
        self.run_arch("llama", base_tensors(moe=True), {
            "llama.expert_count": 4, "llama.expert_used_count": 2})

    def test_starcoder2_layernorm_ungated(self):
        self.run_arch("starcoder2", base_tensors(
            ungated=True, biases=True, ln_bias=True),
            {"starcoder2.attention.sliding_window": 64})

    def test_stablelm_parallel(self):
        self.run_arch("stablelm", base_tensors(
            biases=True, ln_bias=True, parallel=True),
            {"stablelm.rope.dimension_count": 4})

    def test_olmo2_post_norms(self):
        tensors = base_tensors(post_norms=True)
        for i in range(L):  # full-dim q/k norm
            tensors[f"blk.{i}.attn_q_norm.weight"] = np.ones(H * HD, np.float32)
            tensors[f"blk.{i}.attn_k_norm.weight"] = np.ones(KV * HD, np.float32)
        self.run_arch("olmo2", tensors)

    def test_granite_internlm_minicpm(self):
        self.run_arch("granite", base_tensors(), {
            "granite.embedding_scale": 12.0,
            "granite.residual_scale": 0.5,
            "granite.logits_scale": 0.25})
        self.run_arch("internlm2", base_tensors(biases=True))
        self.run_arch("minicpm", base_tensors(), {
            "minicpm.embedding_scale": 12.0,
            "minicpm.residual_scale": 0.5})

    def test_unsupported_reason_plain_language(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "m.gguf")
            write_gguf(path, "deepseek2", base_tensors())
            with self.assertRaises(eng.EngineUnavailable) as ctx:
                eng.check_supported(path)
            self.assertIn("MLA", str(ctx.exception))


class SentencePieceTests(unittest.TestCase):
    def test_encode_decode_byte_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "m.gguf")
            write_gguf(path, "gemma3",
                       base_tensors(post_norms=True, qk_norm=True),
                       tokenizer="llama")
            model = eng.LAAModel(path)
            try:
                tok = model.tokenizer
                ids = tok.encode("Hello world")
                self.assertEqual(ids[0], 2)  # BOS
                self.assertEqual(tok.decode(ids), "Hello world")
                ids = tok.encode("你好")
                self.assertEqual(tok.decode(ids), "你好")
                # Unknown char falls back to byte pieces and round-trips.
                ids = tok.encode("Hello€")
                self.assertEqual(tok.decode(ids), "Hello€")
                prompt = tok.format_chat(
                    [{"role": "system", "content": "sys"},
                     {"role": "user", "content": "hi"}])
                self.assertTrue(prompt.startswith("<bos><start_of_turn>user"))
                self.assertIn("sys\n\nhi", prompt)
            finally:
                model.close()


class NewQuantTests(unittest.TestCase):
    def test_q2_k_layout(self):
        # d=1, dmin=0, scale=1; qs byte 0xE4 = shifts 0,1,2,3.
        # Layout: sub-block j uses qs half j//8, parity j%2,
        # shift (j//2)%4 (verified vs Q4_K_M twin, corr 0.954).
        raw = bytes([1] * 16) + bytes([0xE4] * 64) + struct.pack("<ee", 1, 0)
        out = eng.dequantize(10, raw, 256)
        np.testing.assert_allclose(out[:16], 0)     # j0 shift0
        np.testing.assert_allclose(out[16:32], 0)   # j1 shift0
        np.testing.assert_allclose(out[32:48], 1)   # j2 shift1
        np.testing.assert_allclose(out[64:80], 2)   # j4 shift2
        np.testing.assert_allclose(out[96:112], 3)  # j6 shift3
        np.testing.assert_allclose(out[128:144], 0)  # j8 half1 shift0

    def test_q3_k_layout(self):
        # scales all 32 (=> factor d*0) would zero out; use 33 => d*1.
        # Pack sc=33: low4=1, high2=2 for all 16.
        raw_scales = bytes([0x11] * 8 + [0xAA] * 4)
        raw = bytes([0xFF] * 32) + bytes([0xE4] * 64) + raw_scales \
            + struct.pack("<e", 1.0)
        out = eng.dequantize(11, raw, 256)
        np.testing.assert_allclose(out[:16], 0)
        np.testing.assert_allclose(out[32:48], 1)
        np.testing.assert_allclose(out[96:112], 3)
        # hmask clear => values drop by 4.
        raw2 = bytes(32) + bytes([0xE4] * 64) + raw_scales \
            + struct.pack("<e", 1.0)
        np.testing.assert_allclose(eng.dequantize(11, raw2, 256)[:16], -4)

    def test_iq4_nl_and_xs(self):
        raw = struct.pack("<e", 1.0) + bytes([0xF0] * 16)
        out = eng.dequantize(20, raw, 32)
        np.testing.assert_allclose(out[:16], -127)
        np.testing.assert_allclose(out[16:], 113)
        # IQ4_XS: d=1, scales_h=0, scales_l nibbles=32-16=16? scale
        # value = nibble | hi<<4; choose nibble=0, hi=2 => 32 => x1.
        scales_h = sum(2 << (2 * j) for j in range(8))
        raw = struct.pack("<eH", 1.0, scales_h) + bytes([0x11] * 4) \
            + bytes([0xF0] * 128)
        out = eng.dequantize(23, raw, 256)
        np.testing.assert_allclose(out[:16], -127)
        np.testing.assert_allclose(out[16:32], 113)

    def test_unsupported_quant_named(self):
        info = eng.TensorInfo("x", (32,), 16, 0)
        self.assertEqual(info.type_name, "IQ2_XXS")


class FastPathTests(unittest.TestCase):
    def test_matmul_paths_agree(self):
        rng = np.random.default_rng(1)
        weight = rng.standard_normal((512, 256), dtype=np.float32)
        x = rng.standard_normal((3, 256), dtype=np.float32)
        expected = x @ weight.T
        for path in ("einsum", "blas"):
            eng._fast_path = path
            np.testing.assert_allclose(
                eng._matmul(x, weight), expected, rtol=1e-4, atol=1e-4)
        eng._fast_path = None
        self.assertIn(eng.fast_path(), ("einsum", "blas"))


if __name__ == "__main__":
    unittest.main()
