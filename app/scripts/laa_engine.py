"""LAA's own GGUF inference engine; the only local GGUF engine.

GGUF parsing, quantized dequantization, BPE/SentencePiece tokenizers
and a Transformer forward pass (RMSNorm, RoPE, GQA, SwiGLU, KV cache).
Hotspots run in LAA's C core (app/native/laa_core.c) when built, with
automatic NumPy fallback; see docs/C_CORE.md. CPU only -- the C core's
CUDA slot is a skeleton, GPU inference is not implemented.

Architectures: llama/qwen2/qwen3 (+MoE), gemma/gemma2/gemma3, phi3,
starcoder2, stablelm, olmo/olmo2, granite, internlm2, minicpm.
Anything else raises EngineUnavailable with a plain reason; there is
no external-engine fallback for GGUF. Compatibility matrix:
docs/engine-compat-benchmark.md.
"""
from __future__ import annotations

import hashlib
import math
import mmap
import os
import re
import shutil
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Iterable

try:
    import numpy as np
except ImportError as exc:  # pragma: no cover - environment dependent
    raise ImportError("LAA engine requires numpy") from exc

try:  # LAA's own C core; absence/failure means NumPy fallback
    import laa_core as _core
except ImportError:
    try:
        from scripts import laa_core as _core
    except ImportError:
        _core = None  # type: ignore[assignment]

try:
    from kaptia_identity import SYSTEM_PROMPT
except ImportError:  # package import (scripts.laa_engine)
    try:
        from scripts.kaptia_identity import SYSTEM_PROMPT
    except ImportError:
        SYSTEM_PROMPT = "You are Local AI Agent, a helpful assistant."

SUPPORTED_ARCHITECTURES = (
    "llama", "qwen2", "qwen3", "qwen2moe", "qwen3moe",
    "gemma", "gemma2", "gemma3", "phi3", "starcoder2", "stablelm",
    "olmo", "olmo2", "granite", "internlm2", "minicpm",
)
SUPPORTED_TOKENIZERS = ("gpt2", "llama")
# Plain-language reasons for known-but-unsupported architectures.
UNSUPPORTED_ARCHITECTURES = {
    "deepseek2": "DeepSeek V2/V3/R1 用 MLA 注意力＋MoE，LAA 引擎尚未實作，目前不支援（可用 Ollama）。",
    "command-r": "Command R 系列只有 35B 以上尺寸、無小模型可驗證，LAA 引擎尚未實作，目前不支援（可用 Ollama）。",
    "gpt-oss": "gpt-oss 用 MoE＋attention sink＋MXFP4 量化，LAA 引擎尚未實作，目前不支援（可用 Ollama）。",
    "llama4": "Llama 4 用 MoE＋交錯注意力，LAA 引擎尚未實作，目前不支援（可用 Ollama）。",
    "qwen3next": "Qwen3-Next 用混合線性注意力（SSM），LAA 引擎尚未實作，目前不支援（可用 Ollama）。",
    "falcon": "Falcon 用平行殘差＋ALiBi 變體，LAA 引擎尚未實作，目前不支援（可用 Ollama）。",
    "mamba": "Mamba 是狀態空間模型、不是 Transformer，LAA 引擎不支援（可用 Ollama）。",
    "rwkv": "RWKV 不是 Transformer，LAA 引擎不支援（可用 Ollama）。",
    "bert": "BERT 是編碼器模型、不能生成文字，LAA 引擎不支援。",
    "t5": "T5 是編碼器-解碼器模型，LAA 引擎尚未實作，目前不支援（可用 Ollama）。",
    "clip": "這是視覺編碼器、不是語言模型，LAA 引擎不支援。",
    "gemma3n": "Gemma 3n 用 MatFormer 巢狀架構，LAA 引擎尚未實作，目前不支援（可用 Ollama）。",
    "glm4": "GLM-4 架構 LAA 引擎尚未實作，目前不支援（可用 Ollama）。",
    "hunyuan-moe": "Hunyuan MoE 架構 LAA 引擎尚未實作，目前不支援（可用 Ollama）。",
}


def unsupported_arch_reason(arch: str) -> str:
    return UNSUPPORTED_ARCHITECTURES.get(
        arch, f"LAA 引擎尚未支援 {arch or '未知'} 架構，目前不支援（可用 Ollama）。")

# ggml tensor type ids -> (block elements, block bytes)
_TENSOR_TYPES = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    20: ("IQ4_NL", 32, 18),
    23: ("IQ4_XS", 256, 136),
    30: ("BF16", 1, 2),
}
# Known ggml type ids we deliberately do not decode yet (IQ1/IQ2/IQ3
# need large codebook grids; naming them keeps errors honest).
_KNOWN_UNSUPPORTED_TYPES = {
    15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS",
    19: "IQ1_S", 21: "IQ3_S", 22: "IQ2_S", 24: "IQ1_M",
    34: "TQ1_0", 35: "TQ2_0", 39: "MXFP4",
}
SUPPORTED_QUANT_TYPES = tuple(sorted({v[0] for v in _TENSOR_TYPES.values()}))


class EngineUnavailable(RuntimeError):
    """Model/architecture/quant not supported by the LAA engine."""


try:  # share the desktop stop exception so one except clause works
    from gguf_models import GenerationCancelled
except ImportError:
    try:
        from scripts.gguf_models import GenerationCancelled
    except ImportError:
        class GenerationCancelled(RuntimeError):
            """User pressed stop; not an error."""


# GGUF

_META_SCALARS = {
    0: ("<B", 1), 1: ("<b", 1), 2: ("<H", 2), 3: ("<h", 2),
    4: ("<I", 4), 5: ("<i", 4), 6: ("<f", 4), 7: ("<?", 1),
    10: ("<Q", 8), 11: ("<q", 8), 12: ("<d", 8),
}


class _Reader:
    def __init__(self, data: mmap.mmap):
        self.data = data
        self.pos = 0

    def take(self, count: int) -> bytes:
        chunk = bytes(self.data[self.pos:self.pos + count])
        if len(chunk) != count:
            raise EngineUnavailable("模型檔案不完整或已損壞。")
        self.pos += count
        return chunk

    def scalar(self, fmt: str) -> Any:
        size = struct.calcsize(fmt)
        return struct.unpack(fmt, self.take(size))[0]

    def string(self) -> str:
        length = self.scalar("<Q")
        if length > 64 * 1024 * 1024:
            raise EngineUnavailable("模型檔案格式異常。")
        return self.take(length).decode("utf-8", "replace")

    def value(self, value_type: int) -> Any:
        if value_type == 8:
            return self.string()
        if value_type == 9:
            elem_type = self.scalar("<I")
            count = self.scalar("<Q")
            if count > 4_000_000:
                raise EngineUnavailable("模型檔案格式異常。")
            return [self.value(elem_type) for _ in range(count)]
        fmt_size = _META_SCALARS.get(value_type)
        if fmt_size is None:
            raise EngineUnavailable("模型檔案含有不支援的 metadata 型別。")
        return self.scalar(fmt_size[0])


class TensorInfo:
    __slots__ = ("name", "shape", "type_id", "offset")

    def __init__(self, name, shape, type_id, offset):
        self.name = name
        self.shape = shape          # GGUF order: (in, out) for matrices
        self.type_id = type_id
        self.offset = offset

    @property
    def type_name(self) -> str:
        info = _TENSOR_TYPES.get(self.type_id)
        if info:
            return info[0]
        return _KNOWN_UNSUPPORTED_TYPES.get(self.type_id,
                                            f"type{self.type_id}")

    @property
    def elements(self) -> int:
        count = 1
        for dim in self.shape:
            count *= dim
        return count

    @property
    def byte_size(self) -> int:
        _name, block_elems, block_bytes = _TENSOR_TYPES[self.type_id]
        return self.elements // block_elems * block_bytes


class GGUFFile:
    """Parsed GGUF header/metadata/tensor table over an mmap."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        if not self.path.is_file():
            raise EngineUnavailable("找不到模型檔案。")
        self._fh = self.path.open("rb")
        try:
            self._mm = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)
        except (ValueError, OSError) as exc:
            self._fh.close()
            raise EngineUnavailable("模型檔案無法讀取。") from exc
        try:
            self._parse()
        except Exception:
            self.close()
            raise

    def _parse(self) -> None:
        reader = _Reader(self._mm)
        if reader.take(4) != b"GGUF":
            raise EngineUnavailable("不是有效的 GGUF 模型檔案。")
        self.version = reader.scalar("<I")
        if self.version not in (2, 3):
            raise EngineUnavailable(f"不支援的 GGUF 版本：{self.version}")
        tensor_count = reader.scalar("<Q")
        metadata_count = reader.scalar("<Q")
        self.metadata: dict[str, Any] = {}
        for _ in range(metadata_count):
            key = reader.string()
            self.metadata[key] = reader.value(reader.scalar("<I"))
        self.tensors: dict[str, TensorInfo] = {}
        for _ in range(tensor_count):
            name = reader.string()
            n_dims = reader.scalar("<I")
            shape = tuple(reader.scalar("<Q") for _ in range(n_dims))
            type_id = reader.scalar("<I")
            offset = reader.scalar("<Q")
            self.tensors[name] = TensorInfo(name, shape, type_id, offset)
        alignment = int(self.metadata.get("general.alignment", 32) or 32)
        self.data_offset = (reader.pos + alignment - 1) // alignment * alignment

    def raw(self, info: TensorInfo) -> memoryview:
        start = self.data_offset + info.offset
        return memoryview(self._mm)[start:start + info.byte_size]

    def close(self) -> None:
        try:
            self._mm.close()
        finally:
            self._fh.close()


# dequantization

def _f16(raw: bytes) -> float:
    return float(np.frombuffer(raw, dtype="<f2")[0].astype(np.float32))


def dequantize(type_id: int, raw: bytes | memoryview,
               elements: int) -> np.ndarray:
    """Dequantize a whole tensor (or row block) to float32.

    Uses LAA's C core for large tensors when available; the NumPy
    implementation (_dequantize_python) is the reference and the
    automatic fallback, so results are identical either way.
    """
    if _core is not None and elements >= 8192:
        out = _core.dequantize(type_id, raw, elements)
        if out is not None:
            return out
    return _dequantize_python(type_id, raw, elements)


def _dequantize_python(type_id: int, raw: bytes | memoryview,
                       elements: int) -> np.ndarray:
    """NumPy reference dequantization (fallback + parity tests)."""
    name = _TENSOR_TYPES[type_id][0]
    buf = np.frombuffer(raw, dtype=np.uint8)
    if name == "F32":
        return np.frombuffer(raw, dtype="<f4").astype(np.float32)
    if name == "F16":
        return np.frombuffer(raw, dtype="<f2").astype(np.float32)
    if name == "BF16":
        bits = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
        return bits.view(np.float32).copy()
    if name == "Q8_0":
        blocks = buf.reshape(-1, 34)
        d = blocks[:, :2].copy().view("<f2").astype(np.float32).ravel()
        q = blocks[:, 2:].copy().view(np.int8).astype(np.float32)
        return (q * d[:, None]).ravel()
    if name == "Q4_0":
        blocks = buf.reshape(-1, 18)
        d = blocks[:, :2].copy().view("<f2").astype(np.float32).ravel()
        qs = blocks[:, 2:].astype(np.int32)
        out = np.empty((len(blocks), 32), dtype=np.float32)
        out[:, :16] = (qs & 0xF) - 8
        out[:, 16:] = (qs >> 4) - 8
        return (out * d[:, None]).ravel()
    if name in ("Q4_1", "Q5_0", "Q5_1"):
        size = {"Q4_1": 20, "Q5_0": 22, "Q5_1": 24}[name]
        blocks = buf.reshape(-1, size)
        d = blocks[:, :2].copy().view("<f2").astype(np.float32).ravel()
        offset = 2
        m = np.zeros(len(blocks), dtype=np.float32)
        if name != "Q5_0":
            m = blocks[:, 2:4].copy().view("<f2").astype(np.float32).ravel()
            offset = 4
        qs = blocks[:, size - 16:].astype(np.int32)
        low, high = qs & 0xF, qs >> 4
        if name != "Q4_1":
            qh = blocks[:, offset:offset + 4].copy().view("<u4").ravel()
            bits = np.arange(16, dtype=np.uint32)
            low = low | (((qh[:, None] >> bits[None, :]) & 1) << 4).astype(np.int32)
            high = high | (((qh[:, None] >> (bits[None, :] + 16)) & 1) << 4).astype(np.int32)
            if name == "Q5_0":
                low, high = low - 16, high - 16
        out = np.empty((len(blocks), 32), dtype=np.float32)
        out[:, :16] = low * d[:, None] + m[:, None]
        out[:, 16:] = high * d[:, None] + m[:, None]
        return out.ravel()
    if name in ("Q4_K", "Q5_K"):
        return _dequant_q45k(buf, with_high=name == "Q5_K")
    if name == "Q6_K":
        return _dequant_q6k(buf)
    if name == "Q2_K":
        return _dequant_q2k(buf)
    if name == "Q3_K":
        return _dequant_q3k(buf)
    if name == "IQ4_NL":
        blocks = buf.reshape(-1, 18)
        d = blocks[:, :2].copy().view("<f2").astype(np.float32).ravel()
        qs = blocks[:, 2:].astype(np.int32)
        out = np.empty((len(blocks), 32), dtype=np.float32)
        out[:, :16] = _IQ4_VALUES[qs & 0xF]
        out[:, 16:] = _IQ4_VALUES[qs >> 4]
        return (out * d[:, None]).ravel()
    if name == "IQ4_XS":
        return _dequant_iq4xs(buf)
    raise EngineUnavailable(f"不支援的量化型別：{name}")


def _scale_min_k4(scales: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unpack the 12-byte scale/min table of Q4_K/Q5_K (per block)."""
    s = scales.astype(np.int32)            # (blocks, 12)
    d = np.empty((len(s), 8), dtype=np.int32)
    m = np.empty((len(s), 8), dtype=np.int32)
    d[:, :4] = s[:, :4] & 63
    m[:, :4] = s[:, 4:8] & 63
    d[:, 4:] = (s[:, 8:12] & 0xF) | ((s[:, :4] >> 6) << 4)
    m[:, 4:] = (s[:, 8:12] >> 4) | ((s[:, 4:8] >> 6) << 4)
    return d, m


def _dequant_q45k(buf: np.ndarray, *, with_high: bool) -> np.ndarray:
    block_bytes = 176 if with_high else 144
    blocks = buf.reshape(-1, block_bytes)
    d = blocks[:, :2].copy().view("<f2").astype(np.float32).ravel()
    dmin = blocks[:, 2:4].copy().view("<f2").astype(np.float32).ravel()
    sc, mn = _scale_min_k4(blocks[:, 4:16])
    if with_high:
        qh = blocks[:, 16:48].astype(np.int32)          # (blocks, 32)
        qs = blocks[:, 48:176].astype(np.int32)         # (blocks, 128)
    else:
        qh = None
        qs = blocks[:, 16:144].astype(np.int32)
    # Vectorized over the 8 sub-blocks (was a Python loop with a
    # temporary per sub-block; ~20% faster dequant on the VM).
    qs4 = qs.reshape(-1, 4, 32)
    nib = np.empty((len(blocks), 8, 32), dtype=np.int32)
    nib[:, 0::2] = qs4 & 0xF
    nib[:, 1::2] = qs4 >> 4
    if qh is not None:
        bits = np.arange(8, dtype=np.int32)
        nib += np.where(qh[:, None, :] & (1 << bits[None, :, None]), 16, 0)
    out = nib * (d[:, None] * sc)[:, :, None] \
        - (dmin[:, None] * mn)[:, :, None]
    return out.reshape(-1, 256).ravel().astype(np.float32, copy=False)

def _dequant_q6k(buf: np.ndarray) -> np.ndarray:
    blocks = buf.reshape(-1, 210)
    ql = blocks[:, :128].astype(np.int32)
    qh = blocks[:, 128:192].astype(np.int32)
    scales = blocks[:, 192:208].copy().view(np.int8).astype(np.float32)
    d = blocks[:, 208:210].copy().view("<f2").astype(np.float32).ravel()
    out = np.empty((len(blocks), 256), dtype=np.float32)
    for half in range(2):
        ql_h = ql[:, half * 64:(half + 1) * 64]
        qh_h = qh[:, half * 32:(half + 1) * 32]
        sc = scales[:, half * 8:(half + 1) * 8]
        base = half * 128
        for group in range(4):
            lo = ql_h[:, group % 2 * 32:(group % 2) * 32 + 32]
            nibble = (lo & 0xF) if group < 2 else (lo >> 4)
            q = (nibble | (((qh_h >> (group * 2)) & 3) << 4)) - 32
            # scale index: sub-block of 16 within each 32-wide group
            scale = np.repeat(sc[:, group * 2:group * 2 + 2], 16, axis=1)
            out[:, base + group * 32:base + group * 32 + 32] = (
                q * (d[:, None] * scale))
    return out.ravel()


# IQ4 non-linear codebook values (format definition, shared NL/XS).
_IQ4_VALUES = np.array(
    [-127, -104, -83, -65, -49, -35, -22, -10,
     1, 13, 25, 38, 53, 69, 89, 113], dtype=np.float32)


def _dequant_q2k(buf: np.ndarray) -> np.ndarray:
    """Q2_K: 16 sub-blocks of 16, 2-bit values, per-sub-block scale/min."""
    blocks = buf.reshape(-1, 84)
    scales = blocks[:, :16].astype(np.int32)
    # qs layout (verified against a Q4_K_M twin): two 128-value
    # halves; within a half, byte groups alternate per 16-value
    # sub-block and the 2-bit shift advances every 32 values.
    qs = blocks[:, 16:80].astype(np.int32).reshape(-1, 2, 2, 16)
    d = blocks[:, 80:82].copy().view("<f2").astype(np.float32).ravel()
    dmin = blocks[:, 82:84].copy().view("<f2").astype(np.float32).ravel()
    sc, mn = scales & 0xF, scales >> 4
    out = np.empty((len(blocks), 256), dtype=np.float32)
    for j in range(16):
        vals = (qs[:, j // 8, j % 2, :] >> (2 * ((j // 2) % 4))) & 3
        out[:, j * 16:(j + 1) * 16] = (
            vals * (d * sc[:, j])[:, None]
            - (dmin * mn[:, j])[:, None])
    return out.ravel()


def _dequant_q3k(buf: np.ndarray) -> np.ndarray:
    """Q3_K: 16 sub-blocks of 16, 2-bit values + inverted high bit."""
    blocks = buf.reshape(-1, 110)
    hmask = blocks[:, :32].astype(np.int32)
    qs = blocks[:, 32:96].astype(np.int32).reshape(-1, 2, 2, 16)
    raw_scales = blocks[:, 96:108].astype(np.int32)
    d = blocks[:, 108:110].copy().view("<f2").astype(np.float32).ravel()
    sc = np.empty((len(blocks), 16), dtype=np.int32)
    for i in range(8):
        hi = raw_scales[:, 8 + (i % 4)]
        sc[:, i] = (raw_scales[:, i] & 0xF) | (((hi >> (2 * (i // 4))) & 3) << 4)
        sc[:, i + 8] = (raw_scales[:, i] >> 4) | (((hi >> (4 + 2 * (i // 4))) & 3) << 4)
    out = np.empty((len(blocks), 256), dtype=np.float32)
    for j in range(16):
        vals = (qs[:, j // 8, j % 2, :] >> (2 * ((j // 2) % 4))) & 3
        high = (hmask[:, 16 * (j % 2):16 * (j % 2) + 16] >> (j // 2)) & 1
        vals = vals - np.where(high, 0, 4)
        out[:, j * 16:(j + 1) * 16] = vals * (d * (sc[:, j] - 32))[:, None]
    return out.ravel()


def _dequant_iq4xs(buf: np.ndarray) -> np.ndarray:
    """IQ4_XS: 8 sub-blocks of 32, IQ4 codebook, 6-bit sub-block scales."""
    blocks = buf.reshape(-1, 136)
    d = blocks[:, :2].copy().view("<f2").astype(np.float32).ravel()
    scales_h = blocks[:, 2:4].copy().view("<u2").astype(np.int32).ravel()
    scales_l = blocks[:, 4:8].astype(np.int32)
    qs = blocks[:, 8:136].astype(np.int32)
    out = np.empty((len(blocks), 256), dtype=np.float32)
    for j in range(8):
        scale = ((scales_l[:, j // 2] >> (4 * (j % 2))) & 0xF) | \
            (((scales_h >> (2 * j)) & 3) << 4)
        segment = qs[:, j * 16:(j + 1) * 16]
        vals = np.empty((len(blocks), 32), dtype=np.float32)
        vals[:, :16] = _IQ4_VALUES[segment & 0xF]
        vals[:, 16:] = _IQ4_VALUES[segment >> 4]
        out[:, j * 32:(j + 1) * 32] = vals * (d * (scale - 32))[:, None]
    return out.ravel()


# tokenizer

def _bytes_to_unicode() -> dict[int, str]:
    bs = (list(range(ord("!"), ord("~") + 1))
          + list(range(ord("¡"), ord("¬") + 1))
          + list(range(ord("®"), ord("ÿ") + 1)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


_BYTE_ENCODER = _bytes_to_unicode()
_BYTE_DECODER = {v: k for k, v in _BYTE_ENCODER.items()}
# GPT-2 style pre-tokenization (approximation with stdlib re).
_PRETOKEN_RE = re.compile(
    r"'s|'t|'re|'ve|'m|'ll|'d| ?[^\W\d_]+| ?\d{1,3}| ?[^\s\w]+|\s+(?!\S)|\s+",
    re.IGNORECASE)


class BPETokenizer:
    """Byte-level BPE from GGUF tokenizer.ggml.* metadata."""

    def __init__(self, metadata: dict[str, Any]):
        model = metadata.get("tokenizer.ggml.model")
        if model != "gpt2":
            raise EngineUnavailable(
                f"LAA 引擎尚未支援此 tokenizer（{model or '未知'}），目前不支援。")
        self.tokens: list[str] = list(metadata.get("tokenizer.ggml.tokens") or [])
        merges = list(metadata.get("tokenizer.ggml.merges") or [])
        if not self.tokens:
            raise EngineUnavailable("模型缺少 tokenizer 資料，目前不支援。")
        self.token_to_id = {t: i for i, t in enumerate(self.tokens)}
        self.ranks: dict[tuple[str, str], int] = {}
        for rank, merge in enumerate(merges):
            parts = str(merge).split(" ")
            if len(parts) == 2:
                self.ranks[(parts[0], parts[1])] = rank
        types = list(metadata.get("tokenizer.ggml.token_type") or [])
        # token_type: 3 = control/special, 4 = user-defined
        self.specials = {self.tokens[i]: i for i, t in enumerate(types)
                         if t in (3, 4) and i < len(self.tokens)}
        self.bos_id = metadata.get("tokenizer.ggml.bos_token_id")
        self.eos_id = metadata.get("tokenizer.ggml.eos_token_id")
        self.add_bos = bool(metadata.get("tokenizer.ggml.add_bos_token", False))
        self.chat_template = str(metadata.get("tokenizer.chat_template") or "")
        self._cache: dict[str, tuple[str, ...]] = {}

    def _bpe(self, piece: str) -> tuple[str, ...]:
        cached = self._cache.get(piece)
        if cached is not None:
            return cached
        word = tuple(piece)
        while len(word) > 1:
            pairs = [(self.ranks.get((word[i], word[i + 1]), 1 << 30), i)
                     for i in range(len(word) - 1)]
            best_rank, best_i = min(pairs)
            if best_rank == 1 << 30:
                break
            merged = word[best_i] + word[best_i + 1]
            word = word[:best_i] + (merged,) + word[best_i + 2:]
        if len(self._cache) < 65536:
            self._cache[piece] = word
        return word

    def encode(self, text: str, *, add_bos: bool | None = None) -> list[int]:
        ids: list[int] = []
        if (self.add_bos if add_bos is None else add_bos) and self.bos_id is not None:
            ids.append(int(self.bos_id))
        # Split out special tokens literally present in the text.
        segments: list[tuple[str, bool]] = [(text, False)]
        for special in sorted(self.specials, key=len, reverse=True):
            if special not in text:
                continue
            split: list[tuple[str, bool]] = []
            for chunk, is_special in segments:
                if is_special or special not in chunk:
                    split.append((chunk, is_special))
                    continue
                for index, part in enumerate(chunk.split(special)):
                    if index:
                        split.append((special, True))
                    if part:
                        split.append((part, False))
            segments = split
        for chunk, is_special in segments:
            if is_special:
                ids.append(self.specials[chunk])
                continue
            for match in _PRETOKEN_RE.finditer(chunk):
                piece = "".join(_BYTE_ENCODER[b]
                                for b in match.group(0).encode("utf-8"))
                for token in self._bpe(piece):
                    token_id = self.token_to_id.get(token)
                    if token_id is None:  # fall back to single bytes
                        ids.extend(self.token_to_id[_BYTE_ENCODER[b]]
                                   for b in token.encode("utf-8", "ignore")
                                   if _BYTE_ENCODER[b] in self.token_to_id)
                    else:
                        ids.append(token_id)
        return ids

    def decode(self, ids: Iterable[int]) -> str:
        pieces: list[str] = []
        raw = bytearray()
        for token_id in ids:
            if token_id in (self.bos_id, self.eos_id):
                continue
            token = self.tokens[token_id] if 0 <= token_id < len(self.tokens) else ""
            if token in self.specials:
                if raw:
                    pieces.append(bytes(raw).decode("utf-8", "replace"))
                    raw.clear()
                pieces.append(token)
            else:
                raw.extend(_BYTE_DECODER.get(ch, 0x3F) for ch in token)
        if raw:
            pieces.append(bytes(raw).decode("utf-8", "replace"))
        return "".join(pieces)

    def format_chat(self, messages: list[dict[str, str]],
                    template_override: str = "") -> str:
        if template_override and template_override.strip():
            # User override: the part before {{generation_prompt}} is
            # repeated per message with {{role}}/{{content}} filled in;
            # the part after it is appended once.  No template engine
            # runs, so an override can never execute code.
            head, _, tail = template_override.partition(
                "{{generation_prompt}}")
            parts = [head.replace("{{role}}", str(m.get("role", "user")))
                     .replace("{{content}}", str(m.get("content", "")))
                     for m in messages]
            parts.append(tail)
            return "".join(parts)
        template = self.chat_template
        if "<|start_header_id|>" in template:  # Llama 3 style
            parts = ["<|begin_of_text|>"]
            for message in messages:
                parts.append(
                    f"<|start_header_id|>{message['role']}<|end_header_id|>\n\n"
                    f"{message['content']}<|eot_id|>")
            parts.append("<|start_header_id|>assistant<|end_header_id|>\n\n")
            return "".join(parts)
        if "<start_of_turn>" in template:  # Gemma style (no system role)
            parts = ["<bos>"]
            pending_system = ""
            for message in messages:
                if message["role"] == "system":
                    pending_system = message["content"]
                    continue
                role = "model" if message["role"] == "assistant" else "user"
                content = message["content"]
                if pending_system and role == "user":
                    content = pending_system + "\n\n" + content
                    pending_system = ""
                parts.append(f"<start_of_turn>{role}\n{content}<end_of_turn>\n")
            parts.append("<start_of_turn>model\n")
            return "".join(parts)
        if "<|user|>" in template:  # Phi-3/4 style
            parts = []
            for message in messages:
                role = message["role"]
                if role == "system":
                    parts.append(f"<|system|>\n{message['content']}<|end|>\n")
                elif role == "user":
                    parts.append(f"<|user|>\n{message['content']}<|end|>\n")
                else:
                    parts.append(f"<|assistant|>\n{message['content']}<|end|>\n")
            parts.append("<|assistant|>\n")
            return "".join(parts)
        if "[INST]" in template:  # Mistral style
            parts = []
            system = ""
            for message in messages:
                if message["role"] == "system":
                    system = message["content"]
                elif message["role"] == "user":
                    content = (system + "\n\n" + message["content"]) if system \
                        else message["content"]
                    system = ""
                    parts.append(f"[INST] {content} [/INST]")
                else:
                    parts.append(f" {message['content']}</s>")
            return "".join(parts)
        # ChatML (Qwen / Hermes / Dolphin default).
        parts = []
        for message in messages:
            parts.append(f"<|im_start|>{message['role']}\n"
                         f"{message['content']}<|im_end|>\n")
        parts.append("<|im_start|>assistant\n")
        return "".join(parts)


class SentencePieceTokenizer(BPETokenizer):
    """SentencePiece unigram tokenizer (GGUF ``llama`` model type).

    Used by Gemma and Llama-2-era models: pieces carry log-scores,
    ``\u2581`` marks a space, unknown characters fall back to byte
    pieces (``<0xXX>``) when the vocabulary has them.  Encoding is
    Viterbi over the piece lattice, matching SentencePiece semantics.
    """

    def __init__(self, metadata: dict[str, Any]):
        model = metadata.get("tokenizer.ggml.model")
        if model != "llama":
            raise EngineUnavailable(
                f"LAA 引擎尚未支援此 tokenizer（{model or '未知'}），目前不支援。")
        self.tokens = list(metadata.get("tokenizer.ggml.tokens") or [])
        if not self.tokens:
            raise EngineUnavailable("模型缺少 tokenizer 資料，目前不支援。")
        self.scores = [float(v) for v in
                       (metadata.get("tokenizer.ggml.scores") or [])]
        if len(self.scores) < len(self.tokens):
            self.scores += [0.0] * (len(self.tokens) - len(self.scores))
        self.token_to_id = {t: i for i, t in enumerate(self.tokens)}
        types = list(metadata.get("tokenizer.ggml.token_type") or [])
        self.specials = {self.tokens[i]: i for i, t in enumerate(types)
                         if t in (3, 4) and i < len(self.tokens)}
        self.bos_id = metadata.get("tokenizer.ggml.bos_token_id")
        self.eos_id = metadata.get("tokenizer.ggml.eos_token_id")
        self.unk_id = metadata.get("tokenizer.ggml.unknown_token_id")
        self.add_bos = bool(metadata.get("tokenizer.ggml.add_bos_token", True))
        self.add_space_prefix = bool(
            metadata.get("tokenizer.ggml.add_space_prefix", True))
        self.chat_template = str(metadata.get("tokenizer.chat_template") or "")
        self._byte_ids = {}
        for i, token in enumerate(self.tokens):
            if len(token) == 6 and token.startswith("<0x") and token.endswith(">"):
                try:
                    self._byte_ids[int(token[3:5], 16)] = i
                except ValueError:
                    pass
        self._max_piece = max(1, min(32, max(len(t) for t in self.tokens
                                             if t not in self.specials)))
        self._cache: dict[str, tuple[int, ...]] = {}

    def _encode_chunk(self, text: str, *, first: bool) -> list[int]:
        cached = self._cache.get(text) if not first else None
        if cached is not None:
            return list(cached)
        normalized = text.replace(" ", "\u2581")
        if first and self.add_space_prefix and not normalized.startswith("\u2581"):
            normalized = "\u2581" + normalized
        n = len(normalized)
        if n == 0:
            return []
        neg = float("-inf")
        best = [neg] * (n + 1)
        best[0] = 0.0
        back: list[tuple[int, list[int]] | None] = [None] * (n + 1)
        for i in range(n):
            if best[i] == neg:
                continue
            upper = min(n, i + self._max_piece)
            for j in range(i + 1, upper + 1):
                piece = normalized[i:j]
                token_id = self.token_to_id.get(piece)
                if token_id is None or piece in self.specials:
                    continue
                score = best[i] + self.scores[token_id]
                if score > best[j]:
                    best[j] = score
                    back[j] = (i, [token_id])
            if back[i + 1] is None or best[i + 1] == neg:
                # Unknown character: byte fallback or <unk>.
                ch = normalized[i]
                if ch == "\u2581":
                    ids = [self.token_to_id["\u2581"]] \
                        if "\u2581" in self.token_to_id else []
                elif self._byte_ids:
                    ids = [self._byte_ids[b] for b in ch.encode("utf-8")
                           if b in self._byte_ids]
                elif self.unk_id is not None:
                    ids = [int(self.unk_id)]
                else:
                    ids = []
                score = best[i] - 20.0
                if ids and score > best[i + 1]:
                    best[i + 1] = score
                    back[i + 1] = (i, ids)
        ids: list[int] = []
        pos = n
        while pos > 0:
            step = back[pos]
            if step is None:  # unreachable in practice; skip a char
                pos -= 1
                continue
            ids = step[1] + ids
            pos = step[0]
        if not first and len(self._cache) < 65536:
            self._cache[text] = tuple(ids)
        return ids

    def encode(self, text: str, *, add_bos: bool | None = None) -> list[int]:
        ids: list[int] = []
        if (self.add_bos if add_bos is None else add_bos) and self.bos_id is not None:
            ids.append(int(self.bos_id))
        segments: list[tuple[str, bool]] = [(text, False)]
        for special in sorted(self.specials, key=len, reverse=True):
            if special not in text:
                continue
            split: list[tuple[str, bool]] = []
            for chunk, is_special in segments:
                if is_special or special not in chunk:
                    split.append((chunk, is_special))
                    continue
                for index, part in enumerate(chunk.split(special)):
                    if index:
                        split.append((special, True))
                    if part:
                        split.append((part, False))
            segments = split
        first = True
        for chunk, is_special in segments:
            if is_special:
                ids.append(self.specials[chunk])
                first = False
            elif chunk:
                ids.extend(self._encode_chunk(chunk, first=first))
                first = False
        return ids

    def decode(self, ids: Iterable[int]) -> str:
        pieces: list[str] = []
        raw = bytearray()
        byte_id_set = set(self._byte_ids.values())
        for token_id in ids:
            if token_id in (self.bos_id, self.eos_id):
                continue
            if token_id in byte_id_set:
                raw.append(next(b for b, i in self._byte_ids.items()
                                if i == token_id))
                continue
            if raw:
                pieces.append(bytes(raw).decode("utf-8", "replace"))
                raw.clear()
            token = self.tokens[token_id] \
                if 0 <= token_id < len(self.tokens) else ""
            pieces.append(token.replace("\u2581", " "))
        if raw:
            pieces.append(bytes(raw).decode("utf-8", "replace"))
        text = "".join(pieces)
        return text[1:] if text.startswith(" ") else text


def make_tokenizer(metadata: dict[str, Any]):
    model = metadata.get("tokenizer.ggml.model")
    if model == "gpt2":
        return BPETokenizer(metadata)
    if model == "llama":
        return SentencePieceTokenizer(metadata)
    raise EngineUnavailable(
        f"LAA 引擎尚未支援此 tokenizer（{model or '未知'}），目前不支援。")


# model

_fast_path: str | None = None
_fast_path_lock = threading.Lock()


def fast_path() -> str:
    """Pick the fastest matmul route on this machine, once.

    ``einsum`` (NumPy SIMD, no BLAS) beats a reference/single-thread
    BLAS by ~4x in our VM measurements, while a tuned multithreaded
    BLAS (typical Windows NumPy wheels) usually wins.  Probing both
    on a representative matrix at load time picks correctly on either
    kind of machine; ``LAA_ENGINE_MATMUL=einsum|blas`` overrides.
    """
    global _fast_path
    if _fast_path is not None:
        return _fast_path
    with _fast_path_lock:
        if _fast_path is not None:
            return _fast_path
        override = os.environ.get("LAA_ENGINE_MATMUL", "").lower()
        if override in ("einsum", "blas"):
            _fast_path = override
            return _fast_path
        rng = np.random.default_rng(0)
        weight = rng.standard_normal((2048, 1024), dtype=np.float32)
        x = rng.standard_normal((1, 1024), dtype=np.float32)

        def timed(fn) -> float:
            fn()
            started = time.perf_counter()
            for _ in range(5):
                fn()
            return time.perf_counter() - started

        einsum_t = timed(lambda: np.einsum("tj,ij->ti", x, weight))
        blas_t = timed(lambda: x @ weight.T)
        _fast_path = "einsum" if einsum_t < blas_t else "blas"
        return _fast_path


def _c_matvec() -> bool:
    """Cached-weight matvec via C only when explicitly enabled.

    Measured on the VM: back-to-back probes flatter the C matvec, but
    in real decode (parked OpenMP threads, weights streamed from RAM)
    NumPy einsum/BLAS wins at vocab-head sizes. The fused quantized
    path is where C wins big. LAA_CORE_MATVEC=on forces C.
    """
    return (_core is not None and _core.available()
            and os.environ.get("LAA_CORE_MATVEC", "").lower() == "on")


def _matmul(x2: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """x2 (tokens, in) @ weight.T where weight is (out, in) float32."""
    if fast_path() == "einsum":
        return np.einsum("tj,ij->ti", x2, weight)
    return x2 @ weight.T


class _Linear:
    """Quantized weight matrix; dequantizes in row blocks per matmul."""

    def __init__(self, gguf: GGUFFile, info: TensorInfo):
        if info.type_id not in _TENSOR_TYPES:
            raise EngineUnavailable(
                f"LAA 引擎尚未支援量化型別 {info.type_name}，目前不支援。")
        self.gguf = gguf
        self.info = info
        self.in_features, self.out_features = int(info.shape[0]), int(info.shape[1])
        _name, block_elems, block_bytes = _TENSOR_TYPES[info.type_id]
        self.row_bytes = self.in_features // block_elems * block_bytes
        self._cache: np.ndarray | None = None
        self.cached_bytes = 0
        # Set by LAAModel: worker pool for disk-streaming dequant+matmul.
        self.executor: ThreadPoolExecutor | None = None
        self.threads = 1

    def _rows(self, start: int, count: int) -> np.ndarray:
        raw = self.gguf.raw(self.info)
        chunk = raw[start * self.row_bytes:(start + count) * self.row_bytes]
        return dequantize(self.info.type_id, chunk,
                          count * self.in_features).reshape(
                              count, self.in_features)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """x: (in,) or (tokens, in) -> (out,) or (tokens, out)."""
        single = x.ndim == 1
        x2 = x[None, :] if single else x
        if self._cache is not None and self._cache.dtype == np.float32:
            cache = self._cache
            if (x2.shape[0] == 1 and cache.size >= 1048576
                    and _c_matvec()):
                out_c = _core.matmul_f32(cache, x2)
                if out_c is not None:
                    return out_c[0] if single else out_c
            if (self.executor is not None and self.threads > 1
                    and cache.shape[0] * cache.shape[1] >= 1_048_576
                    and x2.shape[0] <= 4):
                chunks = np.array_split(cache, self.threads)
                pieces = list(self.executor.map(
                    lambda chunk: _matmul(x2, chunk), chunks))
                out = np.concatenate(pieces, axis=1)
            else:
                out = _matmul(x2, cache)
            return out[0] if single else out
        if self._cache is not None:
            # float16 cache halves RAM; convert in blocks for BLAS sgemm.
            out = np.empty((x2.shape[0], self.out_features), dtype=np.float32)
            rows_per_block = max(1, 8_000_000 // max(1, self.in_features))
            for start in range(0, self.out_features, rows_per_block):
                count = min(rows_per_block, self.out_features - start)
                block = self._cache[start:start + count].astype(np.float32)
                out[:, start:start + count] = _matmul(x2, block)
            return out[0] if single else out
        if (_core is not None and x2.shape[0] >= 8
                and self.in_features * self.out_features * 4
                <= 256 * 1024 * 1024):
            # Prefill: C-dequantize once, then NumPy GEMM (fused
            # per-token dots lose to GEMM at many tokens; measured).
            weight = dequantize(self.info.type_id,
                                self.gguf.raw(self.info),
                                self.out_features * self.in_features)
            out = _matmul(x2, weight.reshape(self.out_features,
                                             self.in_features))
            return out[0] if single else out
        if _core is not None and \
                self.in_features * self.out_features >= 16384:
            # Fused C path: dequantize inside the dot product straight
            # from the mmap, no float32 weight copy.  Any failure
            # returns None and the NumPy path below runs instead.
            fused = _core.quant_matmul(
                self.info.type_id, self.gguf.raw(self.info),
                self.out_features, self.in_features, x2)
            if fused is not None:
                return fused[0] if single else fused
        out = np.empty((x2.shape[0], self.out_features), dtype=np.float32)
        # ~4M elements per block keeps dequant temporaries bounded.
        # Uncached (disk-streaming) blocks dequantize straight from the
        # mmap; with a worker pool the row blocks run in parallel --
        # each block is independent, so results are identical.
        rows_per_block = max(1, 4_000_000 // max(1, self.in_features))
        blocks = [(start, min(rows_per_block, self.out_features - start))
                  for start in range(0, self.out_features, rows_per_block)]
        if (self.executor is not None and self.threads > 1
                and len(blocks) > 1
                and self.in_features * self.out_features >= 262_144):
            def run(block):
                start, count = block
                return start, count, _matmul(x2, self._rows(start, count))
            for start, count, piece in self.executor.map(run, blocks):
                out[:, start:start + count] = piece
        else:
            for start, count in blocks:
                out[:, start:start + count] = _matmul(x2, self._rows(start, count))
        return out[0] if single else out

    def row(self, index: int) -> np.ndarray:
        return self._rows(index, 1)[0]

    def maybe_cache(self, budget_bytes: int) -> int:
        """Cache dequantized weights if they fit the byte budget.

        float32 cache is fastest (BLAS sgemv, no per-token conversion);
        float16 halves RAM when float32 does not fit.
        """
        elements = self.in_features * self.out_features
        if elements * 4 <= budget_bytes:
            self._cache = self._rows(0, self.out_features)
            self.cached_bytes = elements * 4
            return self.cached_bytes
        if elements * 2 <= budget_bytes:
            self._cache = self._rows(0, self.out_features).astype(np.float16)
            self.cached_bytes = elements * 2
            return self.cached_bytes
        return 0


def _rms_norm(x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    if _core is not None and x.size >= 2048:
        out = _core.rms_norm(x, weight, eps)
        if out is not None:
            return out
    variance = np.mean(x * x, axis=-1, keepdims=True)
    return x / np.sqrt(variance + eps) * weight


class _DiskKV:
    """One layer's K/V cache in memory-mapped files on disk.

    Preallocated for the full context; only the pages attention touches
    are resident, so a long context costs disk instead of RAM.  Files
    are deleted when the model unloads.
    """

    def __init__(self, directory: Path, layer: int, context: int,
                 n_head_kv: int, head_dim: int, v_dim: int | None = None):
        self.length = 0
        self._maps: list[np.memmap] = []
        self.k = self._open(directory / f"kv-{layer}-k.bin",
                            context, n_head_kv, head_dim)
        self.v = self._open(directory / f"kv-{layer}-v.bin",
                            context, n_head_kv, v_dim or head_dim)

    def _open(self, path: Path, context, n_head_kv, head_dim):
        nbytes = context * n_head_kv * head_dim * 4
        with path.open("wb") as fh:  # size the file without writing zeros
            fh.seek(max(0, nbytes - 1))
            fh.write(b"\0")
        mm = np.memmap(path, dtype=np.float32, mode="r+",
                       shape=(context, n_head_kv, head_dim))
        self._maps.append(mm)
        return mm

    def append(self, k: np.ndarray, v: np.ndarray):
        count = k.shape[0]
        self.k[self.length:self.length + count] = k
        self.v[self.length:self.length + count] = v
        self.length += count
        return self.k[:self.length], self.v[:self.length]

    def truncate(self, keep: int) -> None:
        self.length = max(0, min(keep, self.length))

    def close(self) -> None:
        for mm in self._maps:
            try:
                mm.flush()
            except Exception:
                pass
            del mm
        self._maps.clear()


_LAYERNORM_ARCHS = {"starcoder2", "stablelm", "olmo"}
_GELU_ARCHS = {"gemma", "gemma2", "gemma3", "starcoder2"}
_EMBD_SCALE_ARCHS = {"gemma", "gemma2", "gemma3"}  # embd * sqrt(n_embd)
_ROPE_INTERLEAVED_ARCHS = {
    "llama", "gemma", "gemma2", "internlm2", "granite", "minicpm",
    "starcoder2",
}
# NOTE: stablelm GGUFs carry use_parallel_residual=True, but the
# sequential residual layout is what produces correct output on a
# real stablelm-2-1_6b Q4_K_M (parallel variants garble); verified
# 2026-12-18.  Keep the parallel code path for future archs only.
_PARALLEL_ARCHS: set = set()


def _layer_norm(x, weight, bias, eps):
    if _core is not None and x.size >= 2048:
        out = _core.layer_norm(x, weight, bias, eps)
        if out is not None:
            return out
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.mean((x - mean) ** 2, axis=-1, keepdims=True)
    out = (x - mean) / np.sqrt(var + eps)
    if weight is not None:
        out = out * weight
    if bias is not None:
        out = out + bias
    return out


def _activate(gate, kind):
    if kind == "gelu":
        return 0.5 * gate * (1.0 + np.tanh(
            0.7978845608028654 * (gate + 0.044715 * gate ** 3)))
    # Numerically stable SiLU (no overflow for large |gate|).
    exp_neg_abs = np.exp(-np.abs(gate))
    sigmoid = np.where(gate >= 0, 1.0 / (1.0 + exp_neg_abs),
                       exp_neg_abs / (1.0 + exp_neg_abs))
    return gate * sigmoid


def _gated(gate, up, kind):
    """act(gate) * up (SwiGLU/GELU-gated); C core when available."""
    if _core is not None and gate.size >= 4096:
        out = _core.gated(gate, up, kind)
        if out is not None:
            return out
    return _activate(gate, kind) * up


class _ExpertLinear:
    """One MoE expert tensor stack (in, out, n_expert); sparse access.

    Only the routed experts are dequantized, per token; dequantized
    experts are cached lazily under a byte cap so hot experts stay in
    RAM while the full stack can remain on disk (mmap).
    """

    def __init__(self, gguf, info, cache_cap_bytes=256 * 1024 * 1024):
        if info.type_id not in _TENSOR_TYPES:
            raise EngineUnavailable(
                f"LAA 引擎尚未支援量化型別 {info.type_name}，目前不支援。")
        self.gguf = gguf
        self.info = info
        self.in_features = int(info.shape[0])
        self.out_features = int(info.shape[1])
        self.n_expert = int(info.shape[2]) if len(info.shape) > 2 else 1
        _name, block_elems, block_bytes = _TENSOR_TYPES[info.type_id]
        self.row_bytes = self.in_features // block_elems * block_bytes
        self.expert_bytes = self.out_features * self.row_bytes
        self._cache: dict[int, np.ndarray] = {}
        self._cache_cap = cache_cap_bytes
        self._cache_bytes = 0

    def __call__(self, x, expert):
        if _core is not None and expert not in self._cache and \
                self.in_features * self.out_features >= 16384:
            raw = self.gguf.raw(self.info)
            chunk = raw[expert * self.expert_bytes:
                        (expert + 1) * self.expert_bytes]
            fused = _core.quant_matmul(
                self.info.type_id, chunk, self.out_features,
                self.in_features, x[None, :])
            if fused is not None:
                return fused[0]
        weight = self._cache.get(expert)
        if weight is None:
            raw = self.gguf.raw(self.info)
            chunk = raw[expert * self.expert_bytes:
                        (expert + 1) * self.expert_bytes]
            weight = dequantize(
                self.info.type_id, chunk,
                self.out_features * self.in_features).reshape(
                    self.out_features, self.in_features)
            size = weight.nbytes
            if size <= self._cache_cap:
                while self._cache and self._cache_bytes + size > self._cache_cap:
                    old = next(iter(self._cache))
                    self._cache_bytes -= self._cache.pop(old).nbytes
                self._cache[expert] = weight
                self._cache_bytes += size
        return _matmul(x[None, :], weight)[0]


class _KVBuffer:
    """In-memory KV cache with doubling growth (no per-token concat)."""

    def __init__(self, kv_heads, k_dim, v_dim):
        self.kv_heads, self.k_dim, self.v_dim = kv_heads, k_dim, v_dim
        self.capacity = 0
        self.length = 0
        self.k = self.v = None

    def append(self, k, v):
        need = self.length + k.shape[0]
        if need > self.capacity:
            capacity = max(256, self.capacity)
            while capacity < need:
                capacity *= 2
            new_k = np.empty((capacity, self.kv_heads, self.k_dim),
                             dtype=np.float32)
            new_v = np.empty((capacity, self.kv_heads, self.v_dim),
                             dtype=np.float32)
            if self.length:
                new_k[:self.length] = self.k[:self.length]
                new_v[:self.length] = self.v[:self.length]
            self.k, self.v, self.capacity = new_k, new_v, capacity
        self.k[self.length:need] = k
        self.v[self.length:need] = v
        self.length = need
        return self.k[:need], self.v[:need]

    def truncate(self, keep):
        self.length = max(0, min(keep, self.length))


class LAAModel:
    """Transformer forward pass for the supported GGUF architectures."""

    def __init__(self, path: str | Path, *, cache_budget_mb: int = 2560,
                 context_length: int | None = None, threads: int = 0,
                 disk_mode: bool = False, kv_on_disk: bool = False,
                 kv_dir: str | Path | None = None):
        self.gguf = GGUFFile(path)
        meta = self.gguf.metadata
        self.arch = str(meta.get("general.architecture") or "")
        if self.arch not in SUPPORTED_ARCHITECTURES:
            self.gguf.close()
            raise EngineUnavailable(unsupported_arch_reason(self.arch))
        prefix = self.arch + "."
        def cfg(key, default=None):
            return meta.get(prefix + key, default)
        self.n_layer = int(cfg("block_count"))
        self.n_embd = int(cfg("embedding_length"))
        self.n_head = int(cfg("attention.head_count"))
        self.n_head_kv = int(cfg("attention.head_count_kv", self.n_head))
        self.head_dim = int(cfg("attention.key_length",
                                self.n_embd // self.n_head))
        self.v_dim = int(cfg("attention.value_length", self.head_dim))
        self.eps = float(cfg("attention.layer_norm_rms_epsilon",
                             cfg("attention.layer_norm_epsilon", 1e-5)))
        self.rope_theta = float(cfg("rope.freq_base", 10000.0))
        self.rope_theta_swa = float(cfg("rope.freq_base_swa", 10000.0))
        self.rope_dims = int(cfg("rope.dimension_count", self.head_dim))
        self.native_context_length = int(cfg("context_length", 4096))
        self.context_length = (
            max(256, min(int(context_length), self.native_context_length))
            if context_length else self.native_context_length)
        self.threads = int(threads) if threads else max(
            1, min(8, os.cpu_count() or 1))
        if _core is not None:
            _core.set_threads(self.threads)
        self.disk_mode = bool(disk_mode)
        self.kv_on_disk = bool(kv_on_disk)
        self.cache_budget_mb = int(cache_budget_mb)
        self._kv_dir = Path(kv_dir) if kv_dir else None
        self.cancel_check: Callable[[], bool] | None = None
        self._executor: ThreadPoolExecutor | None = None
        self.sliding_window = cfg("attention.sliding_window")
        self.sliding_pattern = cfg("attention.sliding_window_pattern")
        self.attn_softcap = cfg("attention.logit_softcapping")
        self.final_softcap = cfg("final_logit_softcapping")
        self.rope_interleaved = self.arch in _ROPE_INTERLEAVED_ARCHS
        self.norm_kind = "layer" if self.arch in _LAYERNORM_ARCHS else "rms"
        self.activation = "gelu" if self.arch in _GELU_ARCHS else "silu"
        self.parallel = self.arch in _PARALLEL_ARCHS
        # Scales: Gemma scales embeddings by sqrt(n_embd); Granite and
        # MiniCPM carry explicit scale metadata.
        self.embd_scale = float(cfg("embedding_scale", 0) or 0) or (
            math.sqrt(self.n_embd)
            if self.arch in _EMBD_SCALE_ARCHS else 1.0)
        self.residual_scale = float(cfg("residual_scale", 1.0) or 1.0)
        self.logit_scale = float(
            cfg("logits_scale", cfg("logit_scale", 1.0)) or 1.0)
        query_scalar = cfg("attention.query_pre_attn_scalar")
        self.attn_scale = (1.0 / math.sqrt(float(query_scalar))
                           if query_scalar else
                           float(cfg("attention.scale", 0) or 0)
                           or 1.0 / math.sqrt(self.head_dim))
        self.clip_qkv = cfg("attention.clip_qkv")
        self.n_expert = int(cfg("expert_count", 0) or 0)
        self.n_expert_used = int(cfg("expert_used_count", 0) or 0)
        self.expert_weights_norm = bool(cfg("expert_weights_norm", True))
        self.expert_weights_scale = float(cfg("expert_weights_scale", 1.0) or 1.0)
        self.rope_original_context = int(
            cfg("rope.scaling.original_context_length", 0) or 0)
        self._rope_cache: dict = {}
        try:
            self.tokenizer = make_tokenizer(meta)
            self._build_layers(cache_budget_mb)
        except Exception:
            self.gguf.close()
            raise

    def _tensor(self, name: str) -> TensorInfo | None:
        return self.gguf.tensors.get(name)

    def _vector(self, name: str) -> np.ndarray | None:
        info = self._tensor(name)
        if info is None:
            return None
        # Note: Gemma RMSNorm weights in GGUF already include the
        # converter's +1 offset; adding it again corrupts output
        # (verified on gemma-3-270m-it Q8_0).
        return dequantize(info.type_id, self.gguf.raw(info), info.elements)

    def _linear(self, name: str) -> _Linear:
        info = self._tensor(name)
        if info is None:
            raise EngineUnavailable(f"模型缺少權重 {name}，目前不支援。")
        return _Linear(self.gguf, info)

    def _maybe_linear(self, name: str) -> _Linear | None:
        info = self._tensor(name)
        return _Linear(self.gguf, info) if info is not None else None

    def _maybe_experts(self, name: str) -> _ExpertLinear | None:
        info = self._tensor(name)
        return _ExpertLinear(self.gguf, info) if info is not None else None

    def _build_layers(self, cache_budget_mb: int) -> None:
        self.embd = self._linear("token_embd.weight")
        self.vocab_size = self.embd.out_features
        self.output_norm = self._vector("output_norm.weight")
        self.output_norm_bias = self._vector("output_norm.bias")
        output_info = self._tensor("output.weight")
        self.output = (_Linear(self.gguf, output_info)
                       if output_info is not None else self.embd)
        self.output_bias = self._vector("output.bias")
        self.rope_freqs = self._vector("rope_freqs.weight")
        self.rope_factors_long = self._vector("rope_factors_long.weight")
        self.rope_factors_short = self._vector("rope_factors_short.weight")
        self.layers = []
        for i in range(self.n_layer):
            p = f"blk.{i}."
            layer = {
                "attn_norm": self._vector(p + "attn_norm.weight"),
                "attn_norm_bias": self._vector(p + "attn_norm.bias"),
                "q": self._maybe_linear(p + "attn_q.weight"),
                "k": self._maybe_linear(p + "attn_k.weight"),
                "v": self._maybe_linear(p + "attn_v.weight"),
                "qkv": self._maybe_linear(p + "attn_qkv.weight"),
                "o": self._linear(p + "attn_output.weight"),
                "o_bias": self._vector(p + "attn_output.bias"),
                "q_bias": self._vector(p + "attn_q.bias"),
                "k_bias": self._vector(p + "attn_k.bias"),
                "v_bias": self._vector(p + "attn_v.bias"),
                "qkv_bias": self._vector(p + "attn_qkv.bias"),
                "q_norm": self._vector(p + "attn_q_norm.weight"),
                "k_norm": self._vector(p + "attn_k_norm.weight"),
                "post_attn_norm": self._vector(p + "post_attention_norm.weight"),
                "post_attn_norm_bias": self._vector(p + "post_attention_norm.bias"),
                "ffn_norm": self._vector(p + "ffn_norm.weight"),
                "ffn_norm_bias": self._vector(p + "ffn_norm.bias"),
                "gate": self._maybe_linear(p + "ffn_gate.weight"),
                "up": self._maybe_linear(p + "ffn_up.weight"),
                "down": self._maybe_linear(p + "ffn_down.weight"),
                "gate_up": self._maybe_linear(p + "ffn_gate_up.weight"),
                "up_bias": self._vector(p + "ffn_up.bias"),
                "down_bias": self._vector(p + "ffn_down.bias"),
                "post_ffw_norm": self._vector(p + "post_ffw_norm.weight"),
                "post_ffw_norm_bias": self._vector(p + "post_ffw_norm.bias"),
                "router": self._maybe_linear(p + "ffn_gate_inp.weight"),
                "router_bias": self._vector(p + "ffn_gate_inp.bias"),
                "gate_exps": self._maybe_experts(p + "ffn_gate_exps.weight"),
                "up_exps": self._maybe_experts(p + "ffn_up_exps.weight"),
                "down_exps": self._maybe_experts(p + "ffn_down_exps.weight"),
                "gate_shexp": self._maybe_linear(p + "ffn_gate_shexp.weight"),
                "up_shexp": self._maybe_linear(p + "ffn_up_shexp.weight"),
                "down_shexp": self._maybe_linear(p + "ffn_down_shexp.weight"),
                "router_shexp": self._vector(p + "ffn_gate_inp_shexp.weight"),
            }
            if layer["q"] is None and layer["qkv"] is None:
                raise EngineUnavailable("模型缺少注意力權重，目前不支援。")
            # Phi-3 fuses gate+up into ffn_up.weight (2x rows).
            if (layer["gate"] is None and layer["up"] is not None
                    and layer["down"] is not None
                    and layer["up"].out_features
                    == 2 * layer["down"].in_features):
                layer["gate_up"] = layer["up"]
                layer["up"] = None
            if layer["router"] is None and layer["down"] is None:
                raise EngineUnavailable("模型缺少 FFN 權重，目前不支援。")
            self.layers.append(layer)
        budget = cache_budget_mb * 1024 * 1024
        linears = [self.output]
        for layer in self.layers:
            linears += [layer[k] for k in
                        ("qkv", "q", "k", "v", "o", "gate_up", "gate",
                         "up", "down", "router", "gate_shexp",
                         "up_shexp", "down_shexp") if layer[k] is not None]
        linears.append(self.embd)
        seen: set[int] = set()
        self.cached_bytes = 0
        for linear in linears:
            if id(linear) in seen:
                continue
            seen.add(id(linear))
            used = linear.maybe_cache(budget)
            budget -= used
            self.cached_bytes += used
            if budget <= 0:
                break
        if self.threads > 1:
            self._executor = ThreadPoolExecutor(
                max_workers=self.threads, thread_name_prefix="laa-engine")
            for linear in linears:
                linear.executor = self._executor
                linear.threads = self.threads
        # Fuse cached Q/K/V and gate/up into single matrices: one
        # matmul instead of three/two, same total bytes (views).
        for layer in self.layers:
            layer["qkv_fused"] = self._fuse(
                [layer["q"], layer["k"], layer["v"]])
            layer["gate_up_fused"] = self._fuse(
                [layer["gate"], layer["up"]])
        self.kv_cache = [_KVBuffer(self.n_head_kv, self.head_dim, self.v_dim)
                         for _ in range(self.n_layer)]
        self._disk_kv: list[_DiskKV] = []
        if self.kv_on_disk:
            self._init_disk_kv()
        self.n_past = 0
        self.seq_ids: list[int] = []

    @staticmethod
    def _fuse(linears):
        if any(l is None or l._cache is None
               or l._cache.dtype != np.float32 for l in linears):
            return None
        fused = np.concatenate([l._cache for l in linears], axis=0)
        sizes, start = [], 0
        for linear in linears:
            sizes.append(linear.out_features)
            linear._cache = fused[start:start + linear.out_features]
            start += linear.out_features
        return fused, sizes

    @property
    def kv_bytes(self) -> int:
        return (self.n_layer * self.context_length * self.n_head_kv
                * (self.head_dim + self.v_dim) * 4)

    def _init_disk_kv(self) -> None:
        if self._kv_dir is None:
            root = Path(os.environ.get(
                "LOCALAPPDATA", str(Path.home()))) / "Kaptia" / "kv-cache"
            digest = hashlib.sha256(
                str(self.gguf.path.resolve()).encode()).hexdigest()[:12]
            self._kv_dir = root / digest
        self._kv_dir.mkdir(parents=True, exist_ok=True)
        try:
            from model_runtime import check_disk_space
        except ImportError:
            from scripts.model_runtime import check_disk_space
        problem = check_disk_space(self._kv_dir, self.kv_bytes)
        if problem:
            raise EngineUnavailable(problem)
        try:
            for layer in range(self.n_layer):
                self._disk_kv.append(_DiskKV(
                    self._kv_dir, layer, self.context_length,
                    self.n_head_kv, self.head_dim, self.v_dim))
        except OSError as exc:
            self._close_disk_kv()
            raise EngineUnavailable(
                "KV 快取檔案建立失敗，請確認硬碟空間後再試。") from exc

    def _close_disk_kv(self) -> None:
        for entry in self._disk_kv:
            entry.close()
        self._disk_kv = []
        if self._kv_dir is not None:
            shutil.rmtree(self._kv_dir, ignore_errors=True)

    def stats(self) -> dict[str, Any]:
        return {
            "arch": self.arch,
            "tokenizer": self.gguf.metadata.get("tokenizer.ggml.model"),
            "quant_types": sorted({t.type_name
                                   for t in self.gguf.tensors.values()}),
            "execution_path": fast_path()
            + (f"+{self.threads}threads" if self.threads > 1 else "")
            + ("+c-core" if _core is not None and _core.available()
               else "+python"),
            "c_core": _core.status() if _core is not None else {
                "available": False, "backend": None, "cuda": False,
                "reason": "C 核心橋接模組不存在，使用 Python 路徑。"},
            "experts": self.n_expert,
            "experts_used": self.n_expert_used,
            "mode": "disk" if self.disk_mode else "memory",
            "context_length": self.context_length,
            "native_context_length": self.native_context_length,
            "threads": self.threads,
            "weight_cache_budget_mb": self.cache_budget_mb,
            "cached_mb": round(self.cached_bytes / 1048576, 1),
            "kv_on_disk": self.kv_on_disk,
            "kv_mb": round(self.kv_bytes / 1048576, 1),
            "model_bytes": self.gguf.path.stat().st_size
            if self.gguf.path.is_file() else 0,
            "gpu": "未支援（CPU 推論；C 核心 CUDA 後端未實作）",
        }

    # forward
    def _norm(self, x, weight, bias=None):
        if weight is None:
            return x
        if self.norm_kind == "layer":
            return _layer_norm(x, weight, bias, self.eps)
        out = _rms_norm(x, weight, self.eps)
        return out + bias if bias is not None else out

    def _layer_sliding_window(self, index):
        if not self.sliding_window:
            return None
        window = int(self.sliding_window)
        if self.arch == "gemma2":
            return window if index % 2 == 0 else None
        if self.arch == "gemma3":
            pattern = int(self.sliding_pattern or 6)
            return None if (index + 1) % pattern == 0 else window
        return window

    def _rope(self, x, positions, layer_index):
        """x: (tokens, heads, head_dim); rotate first rope_dims dims."""
        dims = min(self.rope_dims, self.head_dim)
        sliding = self._layer_sliding_window(layer_index)
        theta = (self.rope_theta_swa
                 if self.arch == "gemma3" and sliding else self.rope_theta)
        long = bool(self.rope_original_context
                    and len(positions)
                    and int(positions[-1]) >= self.rope_original_context)
        key = (theta, dims, long, int(positions[0]), len(positions))
        cached = self._rope_cache.get(key)
        if cached is None:
            freqs = 1.0 / (theta ** (np.arange(0, dims, 2, dtype=np.float32)
                                      / dims))
            factors = None
            if self.rope_factors_long is not None:
                factors = (self.rope_factors_long if long
                           else self.rope_factors_short)
            elif self.rope_freqs is not None:
                factors = self.rope_freqs
            if factors is not None:
                freqs = freqs / np.asarray(factors[:dims // 2],
                                           dtype=np.float32)
            angles = np.outer(positions.astype(np.float32), freqs)
            cached = (np.cos(angles)[:, None, :], np.sin(angles)[:, None, :])
            if len(self._rope_cache) < 4096:
                self._rope_cache[key] = cached
        cos, sin = cached
        if _core is not None and x.size >= 2048:
            rotated = _core.rope(x, cos, sin, dims, self.rope_interleaved)
            if rotated is not None:
                return rotated
        rotated = x.copy()
        part = x[:, :, :dims]
        if self.rope_interleaved:
            even, odd = part[:, :, 0::2], part[:, :, 1::2]
            rotated[:, :, 0:dims:2] = even * cos - odd * sin
            rotated[:, :, 1:dims:2] = even * sin + odd * cos
        else:
            half = dims // 2
            first, second = part[:, :, :half], part[:, :, half:dims]
            rotated[:, :, :half] = first * cos - second * sin
            rotated[:, :, half:dims] = first * sin + second * cos
        return rotated

    def _release_layer_pages(self, layer: dict) -> None:
        madvise = getattr(self.gguf._mm, "madvise", None)
        dontneed = getattr(mmap, "MADV_DONTNEED", None)
        if madvise is None or dontneed is None:
            return
        page = mmap.PAGESIZE
        for key in ("qkv", "q", "k", "v", "o", "gate_up", "gate", "up",
                    "down", "router", "gate_exps", "up_exps", "down_exps"):
            linear = layer.get(key)
            if linear is None or getattr(linear, "_cache", None) is not None:
                continue
            start = self.gguf.data_offset + linear.info.offset
            aligned = start - start % page
            try:
                madvise(dontneed, aligned,
                        start - aligned + linear.info.byte_size)
            except (OSError, ValueError):
                pass

    def _ffn(self, layer, h):
        """h: (tokens, n_embd) normed input -> (tokens, n_embd)."""
        if layer["router"] is not None and layer["gate_exps"] is not None:
            return self._ffn_moe(layer, h)
        if layer["gate_up"] is not None:  # phi3 fused gate+up
            both = layer["gate_up"](h)
            half = both.shape[1] // 2
            hidden = _gated(both[:, :half], both[:, half:], self.activation)
        elif layer["gate"] is not None:
            if layer["gate_up_fused"] is not None:
                fused, sizes = layer["gate_up_fused"]
                both = _matmul(h, fused)
                gate, up = both[:, :sizes[0]], both[:, sizes[0]:]
            else:
                gate, up = layer["gate"](h), layer["up"](h)
            hidden = _gated(gate, up, self.activation)
        else:  # ungated (starcoder2)
            hidden = _activate(layer["up"](h), self.activation)
            if layer["up_bias"] is not None:
                hidden = hidden + layer["up_bias"]
        out = layer["down"](hidden)
        if layer["down_bias"] is not None:
            out = out + layer["down_bias"]
        return out

    def _ffn_moe(self, layer, h):
        """Sparse MoE: only routed experts run, per token."""
        logits = layer["router"](h)
        if layer["router_bias"] is not None:
            logits = logits + layer["router_bias"]
        probs = np.exp(logits - logits.max(axis=-1, keepdims=True))
        probs /= probs.sum(axis=-1, keepdims=True)
        top_k = max(1, min(self.n_expert_used or 1, probs.shape[1]))
        out = np.zeros((h.shape[0], self.n_embd), dtype=np.float32)
        for t in range(h.shape[0]):
            experts = np.argpartition(-probs[t], top_k - 1)[:top_k]
            weights = probs[t][experts].astype(np.float32)
            if self.expert_weights_norm and weights.sum() > 0:
                weights = weights / weights.sum()
            weights = weights * self.expert_weights_scale
            for expert, weight in zip(experts, weights):
                gate = layer["gate_exps"](h[t], int(expert))
                up = layer["up_exps"](h[t], int(expert))
                hidden = _gated(gate, up, self.activation)
                out[t] += weight * layer["down_exps"](hidden, int(expert))
            if layer["gate_shexp"] is not None:  # shared expert (qwen2moe)
                gate = layer["gate_shexp"](h[t:t + 1])[0]
                up = layer["up_shexp"](h[t:t + 1])[0]
                hidden = _gated(gate, up, self.activation)
                shared = layer["down_shexp"](hidden[None, :])[0]
                if layer["router_shexp"] is not None:
                    gate_value = 1.0 / (1.0 + math.exp(
                        -float(h[t] @ layer["router_shexp"])))
                    shared = shared * gate_value
                out[t] += shared
        return out

    def _attention_numpy(self, q, k_all, v_all, tokens, positions,
                         group, window):
        """NumPy attention (prefill + C-core fallback)."""
        q_g = q.reshape(tokens, self.n_head_kv, group, self.head_dim) \
            .transpose(1, 2, 0, 3)                    # kv, group, T, dim
        scores = np.matmul(
            q_g, k_all.transpose(1, 2, 0)[:, None]) * self.attn_scale
        if self.attn_softcap:
            cap = float(self.attn_softcap)
            scores = cap * np.tanh(scores / cap)
        past = k_all.shape[0]
        if tokens > 1 or (window and past > window):
            query_pos = positions[:, None]
            key_pos = np.arange(past)[None, :]
            mask = key_pos > query_pos
            if window:
                mask = mask | (key_pos <= query_pos - window)
            scores = np.where(mask[None, None], -np.inf, scores)
        scores = scores - scores.max(axis=-1, keepdims=True)
        weights = np.exp(scores)
        weights /= weights.sum(axis=-1, keepdims=True)
        attn = np.matmul(weights, v_all.transpose(1, 0, 2)[:, None])
        attn = attn.transpose(2, 0, 1, 3).reshape(
            tokens, self.n_head * self.v_dim)
        return attn

    def forward(self, token_ids: list[int]) -> np.ndarray:
        """Run tokens through the model; return logits for the last one."""
        tokens = len(token_ids)
        positions = np.arange(self.n_past, self.n_past + tokens)
        x = np.stack([self.embd.row(t) for t in token_ids]) * self.embd_scale
        group = self.n_head // self.n_head_kv
        for index, layer in enumerate(self.layers):
            if self.cancel_check is not None and self.cancel_check():
                raise GenerationCancelled("已停止生成。")
            residual = x
            h = self._norm(x, layer["attn_norm"], layer["attn_norm_bias"])
            if layer["qkv"] is not None:
                qkv = layer["qkv"](h)
                if layer["qkv_bias"] is not None:
                    qkv = qkv + layer["qkv_bias"]
                q_size = self.n_head * self.head_dim
                kv_size = self.n_head_kv * self.head_dim
                q = qkv[:, :q_size]
                k = qkv[:, q_size:q_size + kv_size]
                v = qkv[:, q_size + kv_size:q_size + kv_size
                        + self.n_head_kv * self.v_dim]
            elif layer["qkv_fused"] is not None:
                fused, sizes = layer["qkv_fused"]
                qkv = _matmul(h, fused)
                q = qkv[:, :sizes[0]]
                k = qkv[:, sizes[0]:sizes[0] + sizes[1]]
                v = qkv[:, sizes[0] + sizes[1]:]
                if layer["q_bias"] is not None:
                    q = q + layer["q_bias"]
                    k = k + layer["k_bias"]
                    v = v + layer["v_bias"]
            else:
                q, k, v = layer["q"](h), layer["k"](h), layer["v"](h)
                if layer["q_bias"] is not None:
                    q = q + layer["q_bias"]
                    k = k + layer["k_bias"]
                    v = v + layer["v_bias"]
            if self.clip_qkv:
                clip = float(self.clip_qkv)
                q = np.clip(q, -clip, clip)
                k = np.clip(k, -clip, clip)
                v = np.clip(v, -clip, clip)
            # Q/K norm: per-head (qwen3/gemma3) or full-dim (olmo2),
            # distinguished by the norm weight length.
            if layer["q_norm"] is not None:
                if len(layer["q_norm"]) == self.head_dim:
                    q = _rms_norm(q.reshape(tokens, self.n_head,
                                            self.head_dim),
                                  layer["q_norm"], self.eps).reshape(
                                      tokens, -1)
                    k = _rms_norm(k.reshape(tokens, self.n_head_kv,
                                            self.head_dim),
                                  layer["k_norm"], self.eps).reshape(
                                      tokens, -1)
                else:
                    q = _rms_norm(q, layer["q_norm"], self.eps)
                    k = _rms_norm(k, layer["k_norm"], self.eps)
            q = q.reshape(tokens, self.n_head, self.head_dim)
            k = k.reshape(tokens, self.n_head_kv, self.head_dim)
            v = v.reshape(tokens, self.n_head_kv, self.v_dim)
            if self.arch == "gemma3":
                # Gemma3 normalizes V per head with a weightless RMSNorm.
                v = _rms_norm(v, np.ones(self.v_dim, dtype=np.float32),
                              self.eps)
            q = self._rope(q, positions, index)
            k = self._rope(k, positions, index)
            if self._disk_kv:
                k_all, v_all = self._disk_kv[index].append(k, v)
            else:
                k_all, v_all = self.kv_cache[index].append(k, v)
            window = self._layer_sliding_window(index)
            attn = None
            if tokens == 1 and _core is not None:
                # Fused C decode attention (scores+softmax+V mix);
                # None on any failure -> NumPy path below.
                attn_c = _core.attention_decode(
                    q[0], k_all, v_all, scale=self.attn_scale,
                    softcap=float(self.attn_softcap or 0),
                    window=int(window or 0),
                    query_pos=int(positions[0]))
                if attn_c is not None:
                    attn = attn_c.reshape(1, self.n_head * self.v_dim)
            if attn is None:
                attn = self._attention_numpy(
                    q, k_all, v_all, tokens, positions, group, window)
            attn_out = layer["o"](attn)
            if layer["o_bias"] is not None:
                attn_out = attn_out + layer["o_bias"]
            if layer["post_attn_norm"] is not None:
                attn_out = self._norm(attn_out, layer["post_attn_norm"],
                                      layer["post_attn_norm_bias"])
            if self.parallel:
                # StableLM: attention and FFN both read the residual
                # stream, each with its own norm when present.
                h_ffn = (self._norm(residual, layer["ffn_norm"],
                                    layer["ffn_norm_bias"])
                         if layer["ffn_norm"] is not None else h)
                ffn_out = self._ffn(layer, h_ffn)
                x = residual + (attn_out + ffn_out) * self.residual_scale
            else:
                x = residual + attn_out * self.residual_scale
                h = self._norm(x, layer["ffn_norm"], layer["ffn_norm_bias"])
                ffn_out = self._ffn(layer, h)
                if layer["post_ffw_norm"] is not None:
                    ffn_out = self._norm(ffn_out, layer["post_ffw_norm"],
                                         layer["post_ffw_norm_bias"])
                x = x + ffn_out * self.residual_scale
            if self.disk_mode:
                self._release_layer_pages(layer)
        self.n_past += tokens
        self.seq_ids.extend(int(t) for t in token_ids)
        last = self._norm(x[-1:], self.output_norm, self.output_norm_bias)
        logits = self.output(last)[0] * self.logit_scale
        if self.output_bias is not None:
            logits = logits + self.output_bias
        if self.final_softcap:
            cap = float(self.final_softcap)
            logits = cap * np.tanh(logits / cap)
        return logits

    def reset(self) -> None:
        for buffer in self.kv_cache:
            buffer.truncate(0)
        for entry in self._disk_kv:
            entry.truncate(0)
        self.n_past = 0
        self.seq_ids: list[int] = []

    def truncate_kv(self, keep: int) -> None:
        """Keep only the first ``keep`` positions (prefix-cache reuse)."""
        if keep <= 0:
            self.reset()
            return
        for buffer in self.kv_cache:
            buffer.truncate(keep)
        for entry in self._disk_kv:
            entry.truncate(keep)
        self.n_past = keep
        self.seq_ids = self.seq_ids[:keep]

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=False)
            self._executor = None
        self._close_disk_kv()
        self.gguf.close()


def sample_token(logits: np.ndarray, *, temperature: float = 0.35,
                 top_k: int = 40, top_p: float = 0.95,
                 repeat_penalty: float = 1.1,
                 recent_ids: Iterable[int] = (),
                 rng: np.random.Generator | None = None) -> int:
    logits = logits.astype(np.float64).copy()
    if repeat_penalty and repeat_penalty != 1.0:
        for token_id in set(recent_ids):
            if 0 <= token_id < len(logits):
                logits[token_id] = (logits[token_id] / repeat_penalty
                                    if logits[token_id] > 0
                                    else logits[token_id] * repeat_penalty)
    if temperature <= 0:
        return int(np.argmax(logits))
    logits /= temperature
    if top_k and top_k < len(logits):
        threshold = np.partition(logits, -top_k)[-top_k]
        logits = np.where(logits < threshold, -np.inf, logits)
    probs = np.exp(logits - logits.max())
    probs /= probs.sum()
    if top_p and top_p < 1.0:
        order = np.argsort(-probs)
        cumulative = np.cumsum(probs[order])
        keep = cumulative - probs[order] < top_p
        mask = np.zeros_like(probs, dtype=bool)
        mask[order[keep]] = True
        probs = np.where(mask, probs, 0.0)
        probs /= probs.sum()
    generator = rng or np.random.default_rng()
    return int(generator.choice(len(probs), p=probs))


# generator

class TokenRate:
    """token/s meter: live rate while streaming, average at the end."""

    def __init__(self, clock: Callable[[], float] = time.monotonic):
        self.clock = clock
        self.started: float | None = None
        self.first_at: float | None = None
        self.tokens = 0

    def start(self) -> None:
        self.started = self.clock()
        self.first_at = None
        self.tokens = 0

    def tick(self, count: int = 1) -> float:
        now = self.clock()
        if self.started is None:
            self.started = now
        if self.first_at is None:
            self.first_at = now
        self.tokens += count
        return self.rate(now)

    def rate(self, now: float | None = None) -> float:
        if self.first_at is None or self.tokens <= 1:
            return 0.0
        elapsed = (now if now is not None else self.clock()) - self.first_at
        if elapsed <= 0:
            return 0.0
        return (self.tokens - 1) / elapsed

    def average(self) -> float:
        if self.started is None or not self.tokens:
            return 0.0
        elapsed = self.clock() - self.started
        return self.tokens / elapsed if elapsed > 0 else 0.0


_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def strip_think(text: str) -> str:
    cleaned = _THINK_RE.sub("", text)
    if "<think>" in cleaned:
        cleaned = cleaned.split("<think>", 1)[0]
    return cleaned.strip()


_model_cache: dict[str, LAAModel] = {}
_model_lock = threading.Lock()


def _load_kwargs(params: dict | None, model_path: str | Path) -> dict:
    """Translate normalized load params into LAAModel kwargs."""
    if not params:
        return {}
    try:
        from model_runtime import decide_disk_mode, kv_cache_bytes
    except ImportError:
        from scripts.model_runtime import decide_disk_mode, kv_cache_bytes
    path = Path(model_path)
    model_bytes = path.stat().st_size if path.is_file() else 0
    # KV size needs the header; read it cheaply for the auto decision.
    kv_bytes = 0
    try:
        gguf = GGUFFile(path)
        try:
            arch = str(gguf.metadata.get("general.architecture") or "")
            meta = gguf.metadata
            ctx = params.get("context_length") or int(
                meta.get(arch + ".context_length", 4096))
            kv_bytes = kv_cache_bytes(
                int(meta.get(arch + ".block_count", 0)), int(ctx),
                int(meta.get(arch + ".attention.head_count_kv",
                             meta.get(arch + ".attention.head_count", 0))),
                int(meta.get(arch + ".attention.key_length", 0)) or
                (int(meta.get(arch + ".embedding_length", 0)) //
                 max(1, int(meta.get(arch + ".attention.head_count", 1)))))
        finally:
            gguf.close()
    except Exception:
        kv_bytes = 0
    decision = decide_disk_mode(params, model_bytes=model_bytes,
                                kv_bytes=kv_bytes)
    return {
        "cache_budget_mb": decision["weight_cache_mb"],
        "context_length": params.get("context_length"),
        "threads": int(params.get("threads") or 0),
        "disk_mode": decision["effective"] == "disk",
        "kv_on_disk": decision["kv_on_disk"],
        "_decision": decision,
    }


def load_model(model_path: str | Path,
               params: dict | None = None) -> LAAModel:
    """Load (or reuse) the single resident model.

    The cache key includes the load configuration, so changing context
    length / threads / disk mode and loading again really reloads.
    """
    kwargs = _load_kwargs(params, model_path)
    decision = kwargs.pop("_decision", None)
    key = str(Path(model_path).resolve()) + "|" + repr(sorted(kwargs.items()))
    with _model_lock:
        model = _model_cache.get(key)
        if model is None:
            for old in _model_cache.values():
                old.close()
            _model_cache.clear()
            model = LAAModel(model_path, **kwargs)
            model.load_decision = decision
            _model_cache[key] = model
        return model


def unload_model() -> bool:
    """Unload the resident model, freeing weights and disk KV files."""
    with _model_lock:
        models = list(_model_cache.values())
        _model_cache.clear()
    for model in models:
        model.close()
    return bool(models)


def loaded_model() -> LAAModel | None:
    with _model_lock:
        return next(iter(_model_cache.values()), None)


def read_chat_template(model_path: str | Path) -> str:
    """The GGUF's own chat template (header only, no weight load)."""
    gguf = GGUFFile(model_path)
    try:
        return str(gguf.metadata.get("tokenizer.chat_template") or "")
    finally:
        gguf.close()


def check_supported(model_path: str | Path) -> dict[str, Any]:
    """Header-only support check; raises EngineUnavailable if not."""
    gguf = GGUFFile(model_path)
    try:
        arch = str(gguf.metadata.get("general.architecture") or "")
        if arch not in SUPPORTED_ARCHITECTURES:
            raise EngineUnavailable(unsupported_arch_reason(arch))
        tokenizer_model = gguf.metadata.get("tokenizer.ggml.model")
        if tokenizer_model not in SUPPORTED_TOKENIZERS:
            raise EngineUnavailable(
                f"LAA 引擎尚未支援此 tokenizer（{tokenizer_model or '未知'}），目前不支援。")
        bad = sorted({info.type_name for info in gguf.tensors.values()
                      if info.type_id not in _TENSOR_TYPES})
        if bad:
            raise EngineUnavailable(
                f"LAA 引擎尚未支援量化型別 {'/'.join(bad)}，目前不支援。")
        return {"arch": arch, "tensors": len(gguf.tensors),
                "tokenizer": tokenizer_model,
                "quant_types": sorted({t.type_name
                                       for t in gguf.tensors.values()})}
    finally:
        gguf.close()


def build_engine_generator(model_path: str | Path, *,
                           cancel_check: Callable[[], bool] | None = None,
                           model: LAAModel | None = None,
                           params: Any = None) -> Callable:
    """generate(messages, max_new_tokens, temperature, on_token, on_stats).

    ``params`` is a normalized parameter dict (see model_runtime) or a
    callable returning one, read fresh on every generation so panel
    changes apply without reloading.  Explicit call arguments always
    win over panel values, keeping internal flows (probe, tool loop)
    deterministic.  on_stats(tokens, rate) fires per generated token.
    """
    check_supported(model_path) if model is None else None
    loaded = model or load_model(
        model_path, params() if callable(params) else params)
    loaded.cancel_check = cancel_check

    def _params() -> dict:
        value = params() if callable(params) else params
        return value if isinstance(value, dict) else {}

    def generate(messages, max_new_tokens=512, temperature=None,
                 on_token=None, on_stats=None, seed=None, top_p=None,
                 top_k=None, repeat_penalty=None, system_prompt=None,
                 chat_template=None):
        panel = _params()
        if temperature is None:
            temperature = panel.get("temperature")
            temperature = 0.35 if temperature is None else temperature
        if seed is None:
            seed = panel.get("seed")
        top_p = panel.get("top_p", 0.95) if top_p is None else top_p
        top_k = panel.get("top_k", 40) if top_k is None else top_k
        repeat_penalty = (panel.get("repeat_penalty", 1.1)
                          if repeat_penalty is None else repeat_penalty)
        system_prompt = (panel.get("system_prompt", "")
                         if system_prompt is None else system_prompt)
        chat_template = (panel.get("chat_template", "")
                         if chat_template is None else chat_template)
        tokenizer = loaded.tokenizer
        prepared = [{"role": "system",
                     "content": system_prompt or SYSTEM_PROMPT}]
        prepared.extend(
            {"role": str(m.get("role", "user")),
             "content": str(m.get("content", ""))}
            for m in list(messages)[-8:]
            if isinstance(m, dict) and m.get("role") in {"user", "assistant"})
        prompt = tokenizer.format_chat(prepared, chat_template or "")
        # Chat templates already carry BOS for llama3; avoid doubling it.
        add_bos = tokenizer.add_bos and not prompt.startswith(
            ("<|begin_of_text|>", "<bos>"))
        prompt_ids = tokenizer.encode(prompt, add_bos=add_bos)
        # The loaded context length is a hard bound: reserve room for
        # the reply instead of overflowing the KV cache.
        limit = loaded.context_length
        reserve = max(16, min(int(max_new_tokens), limit // 4))
        if len(prompt_ids) > limit - reserve:
            prompt_ids = prompt_ids[-(limit - reserve):]
        stop_ids = {int(tokenizer.eos_id)} if tokenizer.eos_id is not None else set()
        for special in ("<|im_end|>", "<|eot_id|>", "<|end_of_text|>",
                        "<end_of_turn>", "<|end|>", "<|endoftext|>"):
            if special in tokenizer.specials:
                stop_ids.add(tokenizer.specials[special])
        rng = np.random.default_rng(seed)
        rate = TokenRate()
        rate.start()
        started = time.monotonic()
        # Prefix-cache reuse: the (long) system prompt is shared across
        # turns, so keep its KV and only forward the differing suffix.
        keep = 0
        for old, new in zip(loaded.seq_ids, prompt_ids):
            if old != new:
                break
            keep += 1
        keep = min(keep, len(prompt_ids) - 1)
        loaded.truncate_kv(keep)
        suffix = prompt_ids[keep:]
        logits = None
        for start in range(0, len(suffix), 64):
            if cancel_check is not None and cancel_check():
                raise GenerationCancelled("已停止生成。")
            logits = loaded.forward(suffix[start:start + 64])
        generated: list[int] = []
        sent_visible = 0
        think_tokens = 0
        budget = max(1, min(int(max_new_tokens), 32768,
                            limit - len(prompt_ids)))
        while len(generated) < budget:
            if cancel_check is not None and cancel_check():
                raise GenerationCancelled("已停止生成。")
            if time.monotonic() - started > 900:
                raise EngineUnavailable("模型生成逾時，請再試一次或換較小的模型。")
            token_id = sample_token(
                logits, temperature=float(temperature),
                top_k=int(top_k), top_p=float(top_p),
                repeat_penalty=float(repeat_penalty),
                recent_ids=generated[-64:], rng=rng)
            if token_id in stop_ids:
                break
            generated.append(token_id)
            live = rate.tick()
            if on_stats is not None:
                try:
                    on_stats(rate.tokens, live)
                except Exception:
                    pass
            text = tokenizer.decode(generated)
            if "<think>" in text and "</think>" not in text:
                think_tokens += 1
                if think_tokens > 512:  # reasoning cap, like before
                    break
            if on_token is not None:
                visible = strip_think(text)
                if len(visible) > sent_visible:
                    chunk = visible[sent_visible:]
                    sent_visible = len(visible)
                    try:
                        on_token(chunk)
                    except Exception:
                        pass
            if len(generated) >= budget:
                break
            logits = loaded.forward([token_id])
        if on_stats is not None:
            try:
                on_stats(rate.tokens, rate.rate() or rate.average())
            except Exception:
                pass
        answer = strip_think(tokenizer.decode(generated))
        if not answer:
            raise EngineUnavailable("模型沒有產生可用文字，請再試一次。")
        return answer

    generate.token_rate = None  # replaced per-call via on_stats
    return generate
