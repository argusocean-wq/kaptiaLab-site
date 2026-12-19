"""ctypes bridge to LAA's C core (app/native/laa_core.c).

Every wrapper returns None when the library is missing, disabled
(LAA_CORE=off) or a call fails; the engine then uses its NumPy path,
so chat never depends on the native build. A failure disables the
core for the rest of the process.
"""
from __future__ import annotations

import ctypes
import os
import platform
import threading
from pathlib import Path

# OpenMP threads spin-waiting between kernels starve the Python/NumPy
# work in between (measured 2x slower decode on the VM); park them.
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
os.environ.setdefault("GOMP_SPINCOUNT", "1000")

import numpy as np

_HERE = Path(__file__).resolve().parent
_LOCK = threading.Lock()
_lib: ctypes.CDLL | None = None
_state: dict = {"available": False, "backend": None, "cuda": False,
                "openmp": False, "path": None, "reason": "尚未載入"}
_tried = False


def _library_names() -> list[str]:
    system = platform.system()
    if system == "Windows":
        return ["laa_core.dll"]
    if system == "Darwin":
        return ["liblaa_core.dylib", "laa_core.dylib"]
    return ["liblaa_core.so", "laa_core.so"]


def _candidate_paths() -> list[Path]:
    env = os.environ.get("LAA_CORE_LIB", "").strip()
    if env:
        return [Path(env)]
    roots = [_HERE.parent / "native" / "build", _HERE.parent / "native",
             _HERE]
    return [root / name for root in roots for name in _library_names()]


def _load() -> ctypes.CDLL | None:
    global _lib, _tried
    if _tried:
        return _lib
    with _LOCK:
        if _tried:
            return _lib
        _tried = True
        if os.environ.get("LAA_CORE", "").strip().lower() in (
                "off", "0", "no", "false"):
            _state["reason"] = "已由 LAA_CORE=off 停用，使用 Python 路徑。"
            return None
        for path in _candidate_paths():
            if not path.is_file():
                continue
            try:
                lib = ctypes.CDLL(str(path))
                _bind(lib)
                version = int(lib.laa_core_version())
                if version != 1:
                    _state["reason"] = f"C 核心 ABI 版本不符（{version}）。"
                    continue
                backend = lib.laa_core_backend_name().decode("utf-8", "replace")
                _lib = lib
                _state.update(
                    available=True, backend=backend,
                    cuda=bool(lib.laa_core_cuda_available()),
                    openmp=bool(lib.laa_core_openmp()),
                    path=str(path),
                    reason=f"C 核心可用（{backend} 後端"
                           f"{'＋OpenMP' if lib.laa_core_openmp() else ''}）。")
                return _lib
            except Exception as exc:  # unloadable/corrupt: keep looking
                _state["reason"] = f"C 核心載入失敗（{path.name}）：{exc}"
        if _state["reason"] == "尚未載入":
            _state["reason"] = "找不到 C 核心函式庫，使用 Python 路徑。"
        return None



def _bind(lib: ctypes.CDLL) -> None:
    i64 = ctypes.c_int64
    f32p = ctypes.POINTER(ctypes.c_float)
    u8p = ctypes.POINTER(ctypes.c_uint8)
    lib.laa_core_version.restype = ctypes.c_int
    lib.laa_core_backend_name.restype = ctypes.c_char_p
    lib.laa_core_cuda_available.restype = ctypes.c_int
    lib.laa_core_openmp.restype = ctypes.c_int
    lib.laa_core_set_threads.argtypes = [ctypes.c_int]
    lib.laa_core_set_threads.restype = None
    lib.laa_dequantize.argtypes = [ctypes.c_int, u8p, i64, f32p]
    lib.laa_dequantize.restype = ctypes.c_int
    lib.laa_quant_matmul.argtypes = [ctypes.c_int, u8p, i64, i64, f32p, i64, f32p]
    lib.laa_quant_matmul.restype = ctypes.c_int
    lib.laa_matmul_f32.argtypes = [f32p, i64, i64, f32p, i64, f32p]
    lib.laa_matmul_f32.restype = ctypes.c_int
    lib.laa_rms_norm.argtypes = [f32p, f32p, f32p, i64, i64, ctypes.c_double]
    lib.laa_rms_norm.restype = ctypes.c_int
    lib.laa_layer_norm.argtypes = [f32p, f32p, f32p, f32p, i64, i64,
                                   ctypes.c_double]
    lib.laa_layer_norm.restype = ctypes.c_int
    lib.laa_rope.argtypes = [f32p, i64, i64, i64, i64, f32p, f32p, ctypes.c_int]
    lib.laa_rope.restype = ctypes.c_int
    lib.laa_softmax.argtypes = [f32p, i64, i64]
    lib.laa_softmax.restype = ctypes.c_int
    lib.laa_gated.argtypes = [f32p, f32p, f32p, i64, ctypes.c_int]
    lib.laa_gated.restype = ctypes.c_int
    lib.laa_attention_decode.argtypes = [
        f32p, f32p, f32p, f32p, i64, i64, i64, i64, i64, i64, i64,
        ctypes.c_double, ctypes.c_double, i64, i64]
    lib.laa_attention_decode.restype = ctypes.c_int


def _disable(reason: str) -> None:
    global _lib
    with _LOCK:
        _lib = None
        _state.update(available=False, reason=reason)


def set_threads(threads: int) -> None:
    lib = _load()
    if lib is not None and threads > 0:
        try:
            lib.laa_core_set_threads(int(threads))
        except Exception:
            pass


def available() -> bool:
    return _load() is not None


def status() -> dict:
    """Honest core status for stats/UI: backend, CUDA (not implemented
    in phase 1), OpenMP, library path and the fallback reason."""
    _load()
    return dict(_state)


def _f32(array: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(array, dtype=np.float32)


def _ptr(array: np.ndarray):
    return array.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def _uptr(array: np.ndarray):
    return array.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))


def dequantize(type_id: int, raw, elements: int) -> np.ndarray | None:
    lib = _load()
    if lib is None:
        return None
    try:
        buf = np.frombuffer(raw, dtype=np.uint8)
        out = np.empty(elements, dtype=np.float32)
        rc = lib.laa_dequantize(int(type_id), _uptr(buf), int(elements),
                                _ptr(out))
        return out if rc == 0 else None
    except Exception as exc:
        _disable(f"C 核心 dequantize 失敗，退回 Python 路徑：{exc}")
        return None


def quant_matmul(type_id: int, raw, rows: int, cols: int,
                 x: np.ndarray) -> np.ndarray | None:
    """out (tokens, rows) = x (tokens, cols) @ dequant(W).T, fused."""
    lib = _load()
    if lib is None:
        return None
    try:
        buf = np.frombuffer(raw, dtype=np.uint8)
        x2 = _f32(x)
        tokens = x2.shape[0]
        out = np.empty((tokens, rows), dtype=np.float32)
        rc = lib.laa_quant_matmul(int(type_id), _uptr(buf), int(rows),
                                  int(cols), _ptr(x2), int(tokens),
                                  _ptr(out))
        return out if rc == 0 else None
    except Exception as exc:
        _disable(f"C 核心 quant_matmul 失敗，退回 Python 路徑：{exc}")
        return None


def matmul_f32(weight: np.ndarray, x: np.ndarray) -> np.ndarray | None:
    lib = _load()
    if lib is None:
        return None
    try:
        w = _f32(weight)
        x2 = _f32(x)
        out = np.empty((x2.shape[0], w.shape[0]), dtype=np.float32)
        rc = lib.laa_matmul_f32(_ptr(w), w.shape[0], w.shape[1], _ptr(x2),
                                x2.shape[0], _ptr(out))
        return out if rc == 0 else None
    except Exception as exc:
        _disable(f"C 核心 matmul 失敗，退回 Python 路徑：{exc}")
        return None


def rms_norm(x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray | None:
    lib = _load()
    if lib is None:
        return None
    try:
        cols = x.shape[-1]
        x2 = _f32(x.reshape(-1, cols))
        w = _f32(weight)
        out = np.empty_like(x2)
        rc = lib.laa_rms_norm(_ptr(x2), _ptr(w), _ptr(out), x2.shape[0],
                              cols, float(eps))
        return out.reshape(x.shape) if rc == 0 else None
    except Exception as exc:
        _disable(f"C 核心 rms_norm 失敗，退回 Python 路徑：{exc}")
        return None


def layer_norm(x: np.ndarray, weight, bias, eps: float) -> np.ndarray | None:
    lib = _load()
    if lib is None:
        return None
    try:
        cols = x.shape[-1]
        x2 = _f32(x.reshape(-1, cols))
        w = _f32(weight) if weight is not None else None
        b = _f32(bias) if bias is not None else None
        out = np.empty_like(x2)
        rc = lib.laa_layer_norm(
            _ptr(x2), _ptr(w) if w is not None else None,
            _ptr(b) if b is not None else None, _ptr(out), x2.shape[0],
            cols, float(eps))
        return out.reshape(x.shape) if rc == 0 else None
    except Exception as exc:
        _disable(f"C 核心 layer_norm 失敗，退回 Python 路徑：{exc}")
        return None


def rope(x: np.ndarray, cos: np.ndarray, sin: np.ndarray, dims: int,
         interleaved: bool) -> np.ndarray | None:
    """x (tokens, heads, head_dim); cos/sin (tokens, 1, dims/2)."""
    lib = _load()
    if lib is None:
        return None
    try:
        tokens, heads, head_dim = x.shape
        out = _f32(x).copy()
        cos2 = _f32(np.asarray(cos).reshape(tokens, dims // 2))
        sin2 = _f32(np.asarray(sin).reshape(tokens, dims // 2))
        rc = lib.laa_rope(_ptr(out), tokens, heads, head_dim, int(dims),
                          _ptr(cos2), _ptr(sin2), 1 if interleaved else 0)
        return out if rc == 0 else None
    except Exception as exc:
        _disable(f"C 核心 rope 失敗，退回 Python 路徑：{exc}")
        return None


def softmax(x: np.ndarray) -> np.ndarray | None:
    lib = _load()
    if lib is None:
        return None
    try:
        cols = x.shape[-1]
        out = _f32(x.reshape(-1, cols)).copy()
        rc = lib.laa_softmax(_ptr(out), out.shape[0], cols)
        return out.reshape(x.shape) if rc == 0 else None
    except Exception as exc:
        _disable(f"C 核心 softmax 失敗，退回 Python 路徑：{exc}")
        return None


def gated(gate: np.ndarray, up: np.ndarray | None,
          kind: str) -> np.ndarray | None:
    """act(gate) * up (SwiGLU / GELU-gated), or act(gate) when up None."""
    lib = _load()
    if lib is None:
        return None
    try:
        g = _f32(gate)
        u = _f32(up) if up is not None else None
        out = np.empty_like(g)
        rc = lib.laa_gated(_ptr(g), _ptr(u) if u is not None else None,
                           _ptr(out), g.size, 1 if kind == "gelu" else 0)
        return out if rc == 0 else None
    except Exception as exc:
        _disable(f"C 核心 gated 失敗，退回 Python 路徑：{exc}")
        return None


def attention_decode(q: np.ndarray, k_all: np.ndarray, v_all: np.ndarray,
                     *, scale: float, softcap: float = 0.0,
                     window: int = 0, query_pos: int = 0) -> np.ndarray | None:
    """Single-token GQA attention.  q (n_head, head_dim);
    k_all/v_all (past, n_head_kv, dim) possibly views into a larger
    KV buffer (position stride is honoured, no copy made)."""
    lib = _load()
    if lib is None:
        return None
    try:
        q2 = _f32(q)
        k = np.asarray(k_all, dtype=np.float32)
        v = np.asarray(v_all, dtype=np.float32)
        if k.ndim != 3 or v.ndim != 3 or k.shape[0] != v.shape[0]:
            return None
        # Inner (head, dim) block of each position must be contiguous.
        if k.strides[1:] != (k.shape[2] * 4, 4) or \
                v.strides[1:] != (v.shape[2] * 4, 4):
            k = np.ascontiguousarray(k)
            v = np.ascontiguousarray(v)
        n_head, head_dim = q2.shape
        past, n_head_kv, _ = k.shape
        v_dim = v.shape[2]
        out = np.empty((n_head, v_dim), dtype=np.float32)
        rc = lib.laa_attention_decode(
            _ptr(q2), _ptr(k), _ptr(v), _ptr(out), n_head, n_head_kv,
            head_dim, v_dim, past, k.strides[0] // 4, v.strides[0] // 4,
            float(scale), float(softcap), int(window or 0), int(query_pos))
        return out if rc == 0 else None
    except Exception as exc:
        _disable(f"C 核心 attention 失敗，退回 Python 路徑：{exc}")
        return None
