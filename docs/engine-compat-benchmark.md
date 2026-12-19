# LAA 自研引擎相容性矩陣與 Benchmark

最後量測：2026-12-18（VM：AMD EPYC 9D25、4 vCPU 可見、共享配額約
1.5 CPU、NumPy 1.26.4 reference BLAS）。所有 token/s 都是這台 VM 的
數字，**不能**直接和 Windows 實機或公開的 LM Studio / llama.cpp
數字比；公開數字多半來自多核桌面 CPU 或 GPU，硬體差異見文末。

## 相容性矩陣

標示：REAL = 真實小模型 GGUF 實測輸出連貫；SYNTH = 合成 GGUF
單元測試通過、真實模型 NOT TESTED；NO = 未實作，載入時給白話原因。

| 架構 | 代表模型 | 狀態 | 備註 |
|---|---|---|---|
| llama | Llama 3.x、Mistral、Mixtral(MoE)、Dolphin、Hermes、SmolLM2 | REAL | Mixtral 式 MoE 為 SYNTH |
| qwen2 | Qwen2.5、DeepSeek-R1 distill | REAL（distill 同架構） | |
| qwen3 | Qwen3 | REAL | Q4_K_M / Q3_K_S / Q2_K 皆實測 |
| qwen2moe | Qwen2-MoE、Qwen3? A14B | SYNTH | 含 shared expert；無小模型可實測 |
| qwen3moe | Qwen3-30B-A3B 等 | SYNTH | 稀疏 top-k，只算被選到的 expert；最小真實模型 30B，NOT TESTED |
| gemma | Gemma 2B/7B | SYNTH | GeGLU、embd scale、SentencePiece |
| gemma2 | Gemma2 2B/9B/27B | REAL（2B-it Q4_K_M，輸出正確） | post-norm、attn/final softcap、交錯滑動視窗；2.6B 超出本 VM 快取預算，decode 僅 0.10 tok/s |
| gemma3 | Gemma3 270M–27B（文字） | REAL（270M） | q/k norm、V 無權重 norm、滑動/全域交錯、雙 rope base；多模態視覺塔不支援 |
| phi3 | Phi-3、Phi-4 | REAL（Phi-3-mini Q4，輸出正確） | fused QKV、fused gate+up、partial rope、longrope、SentencePiece；3.8B 超出本 VM 快取預算，decode 僅 0.04 tok/s |
| starcoder2 | StarCoder2 3B/7B/15B | SYNTH | LayerNorm+bias、無 gate GELU FFN、滑動視窗 |
| stablelm | StableLM 2 1.6B/12B | REAL（1.6B Q4_K_M，輸出正確） | LayerNorm、partial rope；GGUF 標 use_parallel_residual 但實測循序殘差才正確 |
| olmo | OLMo 1B/7B | SYNTH | LayerNorm、clip_qkv |
| olmo2 | OLMo2 1B/7B/13B | REAL（1B Q4_K_M，輸出正確） | post-norm、全維 q/k norm；1.5B 超出本 VM 快取預算，decode 僅 0.28 tok/s（未快取 dequant 主導） |
| granite | IBM Granite 3.x | SYNTH | embedding/residual/logit scale metadata |
| internlm2 | InternLM2/2.5 | SYNTH | qkv bias |
| minicpm | MiniCPM 3/4 | SYNTH | embedding/residual scale metadata |

未實作（NO，載入時白話說明＋建議 Ollama）：deepseek2（MLA+MoE，
DeepSeek V2/V3/R1 本體）、command-r（僅 35B+、無小模型可驗證）、
gpt-oss（MoE+attention sink+MXFP4）、llama4、qwen3next（混合線性
注意力）、falcon、glm4、hunyuan-moe、minimax、gemma3n（MatFormer）、
mamba/rwkv（非 Transformer）、bert/t5/clip（非生成式）。

Tokenizer：byte-level BPE（`gpt2`）與 SentencePiece unigram
（`llama`，Viterbi＋byte fallback）皆支援；`bert` 等未支援。

量化：F32/F16/BF16、Q8_0、Q4_0/Q4_1、Q5_0/Q5_1、Q4_K/Q5_K/Q6_K、
**Q2_K、Q3_K、IQ4_NL、IQ4_XS（新增）**。IQ1/IQ2/IQ3 系列未實作
（需要大型 codebook grid，錯誤訊息會指名型別）；MXFP4/TQ 未實作。
Q2_K/Q3_K 佈局以同模型 Q4_K_M 張量相關係數驗證（0.954 / 0.986）。

## 覆蓋率量測（誠實版）

方法（`app/scripts/benchmark_engine.py --coverage`，可重現）：
HF API 取下載量最高的 GGUF repo（text-generation）前 200 名，
以名稱提示分類架構，未知算未支援，下載量加權。

2026-12-18 結果：

- 下載量加權支援率（未知算未支援，下界）：**68.0%**
- 可分類 repo 內的下載量加權支援率：**90.4%**
- 未加權支援率：68.0%

未知類別混雜了名稱不透明的微調模型（多半是已支援架構的衍生）、
誤標的 embedding/T5/影片 GGUF，因此真實覆蓋率介於 68% 與 90%
之間，**不能宣稱已達 90%**。可分類的未支援大宗是 GLM（約
5.1M 下載）、MiniMax、gpt-oss、Hunyuan——下一步效益排序：
glm4 > gpt-oss（需 MXFP4）> hunyuan-moe > deepseek2 MLA。
主流架構清單本身（llama/qwen/gemma/phi/mistral 系）已全覆蓋。

## 高速路徑

載入時自動探測並標示於 `stats()["execution_path"]`：

1. **matmul 路徑探測**：`einsum`（NumPy SIMD）vs BLAS，量測後選快
   的（`LAA_ENGINE_MATMUL` 可覆寫）。本 VM 的 reference BLAS 約
   1.9 GFLOPS，einsum 快約 4.5 倍；Windows NumPy wheel 的多執行緒
   OpenBLAS 通常反過來，探測會自動選 BLAS。
2. **融合矩陣**：已快取的 Q/K/V 與 gate/up 在載入時合併成單一矩陣
   （view，不多佔 RAM），每層少 3 次 matmul 呼叫。
3. **執行緒切分**：大型已快取矩陣（≥1M 元素）依 threads 切列平行。
4. **KV buffer**：預配置＋倍增成長，取代每 token concat 複製。
5. **RoPE 快取**、單 token attention 免 mask、穩定版 SiLU（修
   overflow）、dequant 免 `bytes()` 複製。
6. **MoE 稀疏**：只 dequantize 被路由到的 expert，熱 expert 快取
   （每張量 256MB 上限），其餘留 mmap/硬碟。
7. 量化專用路徑：未快取（硬碟硬跑）時逐列塊 dequant+matmul 並以
   worker pool 平行；Q2_K/Q3_K/IQ4 皆走同一條向量化 dequant。

### 前後對照（同模型、同 prompt、greedy、VM 約 1.5 CPU）

Prompt：`The capital of Taiwan is`，decode 32 tokens。

| 模型 | 量化 | 改版前 decode | 改版後 decode | 倍率 | greedy 一致 |
|---|---|---|---|---|---|
| SmolLM2-135M-Instruct | Q8_0 | 6.78 tok/s | 30.08 tok/s | 4.4x | 是（ids 完全相同） |
| Qwen3-0.6B | Q4_K_M | 1.58 tok/s | 7.11 tok/s | 4.5x | 是（ids 完全相同） |
| Gemma3-270M-it | Q8_0 | 不支援 | 15.3 tok/s | — | — |
| Qwen3-0.6B | Q2_K | 不支援 | 7.26 tok/s | — | — |
| Qwen3-0.6B | Q3_K_S | 不支援 | 7.07 tok/s | — | — |

注意：4.4x 主要來自繞開這台 VM 的 reference BLAS；Windows 實機
（OpenBLAS）增幅會小得多，必須實機量測，不得外推。

## 距離 LM Studio 90% 有多遠（誠實評估）

LM Studio 底層是原生 C++/CUDA 引擎。CPU 路徑上，原生引擎用
量化權重直接做整數 dot product（不展開 F32）、SIMD 向量化、
多執行緒；LAA 目前把權重展開 F32 快取後用 NumPy matmul，
記憶體頻寬用量約為 Q4 權重的 8 倍。即使在多核桌面 CPU，
預期仍只有原生引擎的約 10–30%（未實機驗證，屬估計）。
**CPU 路徑達不到 LM Studio 的 90%**；要接近必須走 GPU。

### GPU 分階段計畫（自研，不用 llama.cpp；無 GPU 環境未驗證）

1. **P0 探測與標示**：偵測 CUDA 裝置、顯示實際使用率；GPU 使用率
   設定（預設 30%、可調）先只做 UI/標示，引擎未接上前誠實標
   「GPU 推論未支援」。
2. **P1 cuBLAS 路徑**：權重 dequant 後上傳 VRAM，matmul 走
   cuBLAS SGEMM（ctypes 綁定，不引入 llama.cpp）；KV 留 GPU。
   預期 decode 受 VRAM 頻寬主導，F32 權重仍浪費頻寬。
3. **P2 量化 kernel**：自研 CUDA kernel 直接吃 Q4_K/Q8_0 等量化
   權重做 dequant+dot（每格式一個 kernel，即「依格式的高速
   路徑」），權重常駐 VRAM；這是接近 LM Studio 的關鍵一步。
4. **P3 混合卸載**：依 GPU 使用率設定決定上 GPU 的層數比例，
   其餘走 CPU 路徑；實際使用率回報 UI。

以上皆未在真實 GPU 驗證（本 VM 無 GPU），Windows+NVIDIA 實機
驗證前不得宣稱速度數字。

## 重現方式

```bash
python app/scripts/benchmark_engine.py MODEL.gguf --tokens 64
python app/scripts/benchmark_engine.py --coverage --limit 200
python -m unittest app.tests.test_laa_engine_compat
```
