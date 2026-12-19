# C 推論核心（第一階段）

`app/native/laa_core.c` 是 LAA 自研的 C 推論核心，不依賴 llama.cpp/ggml。
Python 引擎（`app/scripts/laa_engine.py`）經 `app/scripts/laa_core.py` 用
ctypes 載入；函式庫不存在、載入失敗或呼叫出錯時自動退回 NumPy 路徑，
聊天不中斷。`LAA_CORE=off` 可強制停用，`LAA_CORE_LIB` 可指定函式庫路徑。

## 已搬到 C 的熱點

- 量化解碼：Q4_K/Q5_K/Q6_K/Q8_0/Q4_0/Q4_1/Q5_0/Q5_1/Q2_K/Q3_K/
  IQ4_NL/IQ4_XS/F16/BF16/F32（與 Python 版逐位元一致，測試對照）
- 融合量化矩陣乘法：解碼在 dot product 內完成，不 materialize f32 權重
- f32 matvec（預設不用：實測快取權重 decode 時 NumPy 較快，
  `LAA_CORE_MATVEC=on` 才啟用）、RMSNorm、LayerNorm、RoPE、
  softmax、SwiGLU/GELU gating、單 token GQA 注意力（含 sliding window
  與 logit softcap）
- OpenMP 平行（大矩陣才啟用；執行緒數跟隨引擎 threads 設定）

還在 Python：GGUF 解析、tokenizer、取樣、prefill 注意力、MoE 路由、
KV cache 管理、聊天流程。

## 建置

```
python app/native/build_core.py          # 失敗 exit 1
python app/native/build_core.py --soft   # 安裝器用，永遠 exit 0
```

Windows 用 MSVC（cl）或 MinGW gcc，Linux/macOS 用 gcc/clang；
OpenMP 與 `-march=native` 不支援時自動降級重試。產物在
`app/native/build/`（不進版控）。安裝器在依賴裝完後自動建置，
失敗只寫 log、退回 Python 路徑，不擋安裝；環境自檢查也會標示
C 核心狀態（已建置／可建置／無編譯器）。

## CUDA

只有介面骨架：`laa_core.h` 的 `laa_backend` dispatch table 與
`LAA_WITH_CUDA` 條件編譯宣告。沒有任何 CUDA kernel，
`laa_core_cuda_available()` 回傳 0，UI/stats 誠實標示未實作。
下一步若做 GPU，先在同一 table 後面加 CUDA backend，
Python 介面不用改。

## 後續階段（未排程）

1. prefill 注意力與 MoE expert 批次搬 C
2. tokenizer/取樣熱點評估後再決定
3. CUDA backend（需 Windows 實機驗證）
4. f32 GEMM blocking/SIMD（目前 prefill 大矩陣仍靠 NumPy GEMM）
