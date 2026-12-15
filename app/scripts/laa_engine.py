"""Local AI Agent's own inference engine (no llama.cpp required).

A self-contained GGUF runtime written for LAA: GGUF parsing, quantized
weight dequantization (F32/F16/BF16/Q8_0/Q4_0/Q4_1/Q5_0/Q5_1/Q4_K/Q5_K/Q6_K),
byte-level BPE tokenizer from the GGUF metadata, and a NumPy-vectorized
Transformer forward pass (RMSNorm, RoPE, GQA, SwiGLU, KV cache) with
streaming, sampling, cancellation and token/s statistics.

Supported architectures: ``llama`` (Llama 3.x, Mistral, Dolphin, Hermes),
``qwen2`` (Qwen2.5, DeepSeek-R1 distills) and ``qwen3`` (incl. per-head
Q/K norm).  Anything else (Gemma, Phi, MoE, SentencePiece tokenizers,
other quant types) raises :class:`EngineUnavailable` so the caller can
fall back to the optional llama.cpp / Ollama backends, labelled as such.

Performance honesty: this is a CPU NumPy engine.  Correctness comes
first; large models will be slower than llama.cpp.  The UI shows the
measured token/s so the real speed is always visible.
"""
from __future__ import annotations

import math
import mmap
import re
import struct
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterable

try:
    import numpy as np
except ImportError as exc:  # pragma: no cover - environment dependent
    raise ImportError("LAA engine requires numpy") from exc

try:
    from kaptia_identity import SYSTEM_PROMPT
except ImportError:  # package import (scripts.laa_engine)
    try:
        from scripts.kaptia_identity import SYSTEM_PROMPT
    except ImportError:
        SYSTEM_PROMPT = "You are Local AI Agent, a helpful assistant."

SUPPORTED_ARCHITECTURES = ("llama", "qwen2", "qwen3")

# ggml tensor type ids -> (block elements, block bytes)
_TENSOR_TYPES = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    30: ("BF16", 1, 2),
}
SUPPORTED_QUANT_TYPES = tuple(sorted({v[0] for v in _TENSOR_TYPES.values()}))


class EngineUnavailable(RuntimeError):
    """Model/architecture/quant not supported by the LAA engine."""


try:  # share the desktop stop exception so one except clause works
    from llama_runtime import GenerationCancelled
except ImportError:
    try:
        from scripts.llama_runtime import GenerationCancelled
    except ImportError:
        class GenerationCancelled(RuntimeError):
            """User pressed stop; not an error."""


# ---------------------------------------------------------------- GGUF --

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
        return info[0] if info else f"type{self.type_id}"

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


# -------------------------------------------------------- dequantization --

def _f16(raw: bytes) -> float:
    return float(np.frombuffer(raw, dtype="<f2")[0].astype(np.float32))


def dequantize(type_id: int, raw: bytes | memoryview,
               elements: int) -> np.ndarray:
    """Dequantize a whole tensor (or row block) to float32."""
    name = _TENSOR_TYPES[type_id][0]
    buf = np.frombuffer(bytes(raw), dtype=np.uint8)
    if name == "F32":
        return np.frombuffer(bytes(raw), dtype="<f4").astype(np.float32)
    if name == "F16":
        return np.frombuffer(bytes(raw), dtype="<f2").astype(np.float32)
    if name == "BF16":
        bits = np.frombuffer(bytes(raw), dtype="<u2").astype(np.uint32) << 16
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
    out = np.empty((len(blocks), 256), dtype=np.float32)
    for j in range(8):
        pair = qs[:, (j // 2) * 32:(j // 2) * 32 + 32]
        nibble = (pair & 0xF) if j % 2 == 0 else (pair >> 4)
        if qh is not None:
            nibble = nibble + np.where(qh & (1 << j), 16, 0)
        out[:, j * 32:(j + 1) * 32] = (
            nibble * (d * sc[:, j])[:, None] - (dmin * mn[:, j])[:, None])
    return out.ravel()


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


# ------------------------------------------------------------- tokenizer --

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
                f"LAA 引擎尚未支援此 tokenizer（{model or '未知'}），將使用備援引擎。")
        self.tokens: list[str] = list(metadata.get("tokenizer.ggml.tokens") or [])
        merges = list(metadata.get("tokenizer.ggml.merges") or [])
        if not self.tokens:
            raise EngineUnavailable("模型缺少 tokenizer 資料，將使用備援引擎。")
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

    def format_chat(self, messages: list[dict[str, str]]) -> str:
        template = self.chat_template
        if "<|start_header_id|>" in template:  # Llama 3 style
            parts = ["<|begin_of_text|>"]
            for message in messages:
                parts.append(
                    f"<|start_header_id|>{message['role']}<|end_header_id|>\n\n"
                    f"{message['content']}<|eot_id|>")
            parts.append("<|start_header_id|>assistant<|end_header_id|>\n\n")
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


# ----------------------------------------------------------------- model --

class _Linear:
    """Quantized weight matrix; dequantizes in row blocks per matmul."""

    def __init__(self, gguf: GGUFFile, info: TensorInfo):
        if info.type_id not in _TENSOR_TYPES:
            raise EngineUnavailable(
                f"LAA 引擎尚未支援量化型別 {info.type_name}，將使用備援引擎。")
        self.gguf = gguf
        self.info = info
        self.in_features, self.out_features = int(info.shape[0]), int(info.shape[1])
        _name, block_elems, block_bytes = _TENSOR_TYPES[info.type_id]
        self.row_bytes = self.in_features // block_elems * block_bytes
        self._cache: np.ndarray | None = None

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
            out = x2 @ self._cache.T
            return out[0] if single else out
        if self._cache is not None:
            # float16 cache halves RAM; convert in blocks for BLAS sgemm.
            out = np.empty((x2.shape[0], self.out_features), dtype=np.float32)
            rows_per_block = max(1, 8_000_000 // max(1, self.in_features))
            for start in range(0, self.out_features, rows_per_block):
                count = min(rows_per_block, self.out_features - start)
                block = self._cache[start:start + count].astype(np.float32)
                out[:, start:start + count] = x2 @ block.T
            return out[0] if single else out
        out = np.empty((x2.shape[0], self.out_features), dtype=np.float32)
        # ~4M elements per block keeps dequant temporaries bounded.
        rows_per_block = max(1, 4_000_000 // max(1, self.in_features))
        for start in range(0, self.out_features, rows_per_block):
            count = min(rows_per_block, self.out_features - start)
            out[:, start:start + count] = x2 @ self._rows(start, count).T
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
            return elements * 4
        if elements * 2 <= budget_bytes:
            self._cache = self._rows(0, self.out_features).astype(np.float16)
            return elements * 2
        return 0


def _rms_norm(x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    variance = np.mean(x * x, axis=-1, keepdims=True)
    return x / np.sqrt(variance + eps) * weight


class LAAModel:
    """Transformer forward pass for llama/qwen2/qwen3 GGUF models."""

    def __init__(self, path: str | Path, *, cache_budget_mb: int = 2560):
        self.gguf = GGUFFile(path)
        meta = self.gguf.metadata
        self.arch = str(meta.get("general.architecture") or "")
        if self.arch not in SUPPORTED_ARCHITECTURES:
            self.gguf.close()
            raise EngineUnavailable(
                f"LAA 引擎尚未支援 {self.arch or '未知'} 架構，將使用備援引擎。")
        prefix = self.arch + "."
        def cfg(key, default=None):
            return meta.get(prefix + key, default)
        self.n_layer = int(cfg("block_count"))
        self.n_embd = int(cfg("embedding_length"))
        self.n_head = int(cfg("attention.head_count"))
        self.n_head_kv = int(cfg("attention.head_count_kv", self.n_head))
        self.head_dim = int(cfg("attention.key_length",
                                self.n_embd // self.n_head))
        self.eps = float(cfg("attention.layer_norm_rms_epsilon", 1e-5))
        self.rope_theta = float(cfg("rope.freq_base", 10000.0))
        self.rope_dims = int(cfg("rope.dimension_count", self.head_dim))
        self.context_length = int(cfg("context_length", 4096))
        self.sliding_window = cfg("attention.sliding_window")
        self.attn_softcap = cfg("attention.logit_softcapping")
        self.final_softcap = cfg("final_logit_softcapping")
        # llama-arch GGUF weights are permuted for interleaved RoPE;
        # qwen2/qwen3 use half-split (NEOX) RoPE.
        self.rope_interleaved = self.arch == "llama"
        try:
            self.tokenizer = BPETokenizer(meta)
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
        return dequantize(info.type_id, self.gguf.raw(info), info.elements)

    def _linear(self, name: str) -> _Linear:
        info = self._tensor(name)
        if info is None:
            raise EngineUnavailable(f"模型缺少權重 {name}，將使用備援引擎。")
        return _Linear(self.gguf, info)

    def _build_layers(self, cache_budget_mb: int) -> None:
        self.embd = self._linear("token_embd.weight")
        self.vocab_size = self.embd.out_features
        self.output_norm = self._vector("output_norm.weight")
        output_info = self._tensor("output.weight")
        self.output = (_Linear(self.gguf, output_info)
                       if output_info is not None else self.embd)
        self.layers = []
        for i in range(self.n_layer):
            p = f"blk.{i}."
            layer = {
                "attn_norm": self._vector(p + "attn_norm.weight"),
                "q": self._linear(p + "attn_q.weight"),
                "k": self._linear(p + "attn_k.weight"),
                "v": self._linear(p + "attn_v.weight"),
                "o": self._linear(p + "attn_output.weight"),
                "q_bias": self._vector(p + "attn_q.bias"),
                "k_bias": self._vector(p + "attn_k.bias"),
                "v_bias": self._vector(p + "attn_v.bias"),
                "q_norm": self._vector(p + "attn_q_norm.weight"),
                "k_norm": self._vector(p + "attn_k_norm.weight"),
                "ffn_norm": self._vector(p + "ffn_norm.weight"),
                "gate": self._linear(p + "ffn_gate.weight"),
                "up": self._linear(p + "ffn_up.weight"),
                "down": self._linear(p + "ffn_down.weight"),
            }
            self.layers.append(layer)
        # Cache dequantized weights for small models (big speed win);
        # large models dequantize in blocks to bound memory.
        budget = cache_budget_mb * 1024 * 1024
        # Output head + layer weights run every token; embedding rows are
        # dequantized on demand, so they are cached last (usually never).
        linears = [self.output]
        for layer in self.layers:
            linears += [layer[k] for k in
                        ("q", "k", "v", "o", "gate", "up", "down")]
        linears.append(self.embd)
        seen: set[int] = set()
        for linear in linears:
            if id(linear) in seen:
                continue
            seen.add(id(linear))
            budget -= linear.maybe_cache(budget)
            if budget <= 0:
                break
        self.kv_cache: list[tuple[np.ndarray, np.ndarray] | None] = \
            [None] * self.n_layer
        self.n_past = 0
        self.seq_ids: list[int] = []

    # -- forward ---------------------------------------------------------
    def _rope(self, x: np.ndarray, positions: np.ndarray) -> np.ndarray:
        """x: (tokens, heads, head_dim); rotate first rope_dims dims."""
        dims = min(self.rope_dims, self.head_dim)
        freqs = 1.0 / (self.rope_theta
                       ** (np.arange(0, dims, 2, dtype=np.float32) / dims))
        angles = np.outer(positions.astype(np.float32), freqs)  # (T, dims/2)
        cos = np.cos(angles)[:, None, :]
        sin = np.sin(angles)[:, None, :]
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

    def forward(self, token_ids: list[int]) -> np.ndarray:
        """Run tokens through the model; return logits for the last one."""
        tokens = len(token_ids)
        positions = np.arange(self.n_past, self.n_past + tokens)
        x = np.stack([self.embd.row(t) for t in token_ids])
        group = self.n_head // self.n_head_kv
        for index, layer in enumerate(self.layers):
            h = _rms_norm(x, layer["attn_norm"], self.eps)
            q = layer["q"](h).reshape(tokens, self.n_head, self.head_dim)
            k = layer["k"](h).reshape(tokens, self.n_head_kv, self.head_dim)
            v = layer["v"](h).reshape(tokens, self.n_head_kv, self.head_dim)
            if layer["q_bias"] is not None:
                q = q + layer["q_bias"].reshape(self.n_head, self.head_dim)
                k = k + layer["k_bias"].reshape(self.n_head_kv, self.head_dim)
                v = v + layer["v_bias"].reshape(self.n_head_kv, self.head_dim)
            if layer["q_norm"] is not None:
                q = _rms_norm(q, layer["q_norm"], self.eps)
                k = _rms_norm(k, layer["k_norm"], self.eps)
            q = self._rope(q, positions)
            k = self._rope(k, positions)
            cached = self.kv_cache[index]
            if cached is not None:
                k_all = np.concatenate([cached[0], k], axis=0)
                v_all = np.concatenate([cached[1], v], axis=0)
            else:
                k_all, v_all = k, v
            self.kv_cache[index] = (k_all, v_all)
            # Attention: (heads, tokens, past)
            k_exp = np.repeat(k_all, group, axis=1).transpose(1, 0, 2)
            v_exp = np.repeat(v_all, group, axis=1).transpose(1, 0, 2)
            scores = np.matmul(q.transpose(1, 0, 2),
                               k_exp.transpose(0, 2, 1)) \
                / math.sqrt(self.head_dim)
            if self.attn_softcap:
                cap = float(self.attn_softcap)
                scores = cap * np.tanh(scores / cap)
            past = k_all.shape[0]
            query_pos = positions[:, None]
            key_pos = np.arange(past)[None, :]
            mask = key_pos > query_pos
            if self.sliding_window:
                mask = mask | (key_pos <= query_pos - int(self.sliding_window))
            scores = np.where(mask[None, :, :], -np.inf, scores)
            scores = scores - scores.max(axis=-1, keepdims=True)
            weights = np.exp(scores)
            weights /= weights.sum(axis=-1, keepdims=True)
            attn = np.matmul(weights, v_exp)          # (heads, tokens, dim)
            attn = attn.transpose(1, 0, 2).reshape(
                tokens, self.n_head * self.head_dim)
            x = x + layer["o"](attn)
            h = _rms_norm(x, layer["ffn_norm"], self.eps)
            gate = layer["gate"](h)
            silu = gate / (1.0 + np.exp(-gate))
            x = x + layer["down"](silu * layer["up"](h))
        self.n_past += tokens
        self.seq_ids.extend(int(t) for t in token_ids)
        last = _rms_norm(x[-1:], self.output_norm, self.eps)
        logits = self.output(last)[0]
        if self.final_softcap:
            cap = float(self.final_softcap)
            logits = cap * np.tanh(logits / cap)
        return logits

    def reset(self) -> None:
        self.kv_cache = [None] * self.n_layer
        self.n_past = 0
        self.seq_ids: list[int] = []

    def truncate_kv(self, keep: int) -> None:
        """Keep only the first ``keep`` positions (prefix-cache reuse)."""
        if keep <= 0:
            self.reset()
            return
        self.kv_cache = [
            None if cached is None else (cached[0][:keep], cached[1][:keep])
            for cached in self.kv_cache]
        self.n_past = keep
        self.seq_ids = self.seq_ids[:keep]

    def close(self) -> None:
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


# ------------------------------------------------------------- generator --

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


def load_model(model_path: str | Path) -> LAAModel:
    key = str(Path(model_path).resolve())
    with _model_lock:
        model = _model_cache.get(key)
        if model is None:
            for old in _model_cache.values():
                old.close()
            _model_cache.clear()
            model = LAAModel(model_path)
            _model_cache[key] = model
        return model


def check_supported(model_path: str | Path) -> dict[str, Any]:
    """Header-only support check; raises EngineUnavailable if not."""
    gguf = GGUFFile(model_path)
    try:
        arch = str(gguf.metadata.get("general.architecture") or "")
        if arch not in SUPPORTED_ARCHITECTURES:
            raise EngineUnavailable(
                f"LAA 引擎尚未支援 {arch or '未知'} 架構，將使用備援引擎。")
        tokenizer_model = gguf.metadata.get("tokenizer.ggml.model")
        if tokenizer_model != "gpt2":
            raise EngineUnavailable(
                "LAA 引擎尚未支援此 tokenizer，將使用備援引擎。")
        bad = sorted({info.type_name for info in gguf.tensors.values()
                      if info.type_id not in _TENSOR_TYPES})
        if bad:
            raise EngineUnavailable(
                f"LAA 引擎尚未支援量化型別 {'/'.join(bad)}，將使用備援引擎。")
        return {"arch": arch, "tensors": len(gguf.tensors)}
    finally:
        gguf.close()


def build_engine_generator(model_path: str | Path, *,
                           cancel_check: Callable[[], bool] | None = None,
                           model: LAAModel | None = None) -> Callable:
    """generate(messages, max_new_tokens, temperature, on_token, on_stats).

    on_stats(tokens:int, rate:float) fires per generated token so the UI
    can show live token/s; the final call carries the average rate.
    """
    check_supported(model_path) if model is None else None
    loaded = model or load_model(model_path)

    def generate(messages, max_new_tokens=512, temperature=0.35,
                 on_token=None, on_stats=None, seed=None):
        tokenizer = loaded.tokenizer
        prepared = [{"role": "system", "content": SYSTEM_PROMPT}]
        prepared.extend(
            {"role": str(m.get("role", "user")),
             "content": str(m.get("content", ""))}
            for m in list(messages)[-8:]
            if isinstance(m, dict) and m.get("role") in {"user", "assistant"})
        prompt = tokenizer.format_chat(prepared)
        # Chat templates already carry BOS for llama3; avoid doubling it.
        add_bos = tokenizer.add_bos and not prompt.startswith("<|begin_of_text|>")
        prompt_ids = tokenizer.encode(prompt, add_bos=add_bos)
        limit = max(512, loaded.context_length)
        prompt_ids = prompt_ids[-(limit - 64):] if len(prompt_ids) > limit - 64 \
            else prompt_ids
        stop_ids = {int(tokenizer.eos_id)} if tokenizer.eos_id is not None else set()
        for special in ("<|im_end|>", "<|eot_id|>", "<|end_of_text|>"):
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
        budget = max(1, min(int(max_new_tokens), 2048))
        while len(generated) < budget:
            if cancel_check is not None and cancel_check():
                raise GenerationCancelled("已停止生成。")
            if time.monotonic() - started > 900:
                raise EngineUnavailable("模型生成逾時，請再試一次或換較小的模型。")
            token_id = sample_token(
                logits, temperature=float(temperature),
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
