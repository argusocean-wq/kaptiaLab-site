/* LAA's own C inference kernels (phase 1 of the C rewrite).
 * No llama.cpp/ggml code. Block layouts mirror dequantize() in
 * laa_engine.py, which stays the reference for parity tests.
 * Only the CPU backend exists; the CUDA slot below is a skeleton
 * and laa_core_cuda_available() returns 0 until it is real. */
#ifndef LAA_CORE_H
#define LAA_CORE_H

#include <stdint.h>

#ifdef _WIN32
#define LAA_EXPORT __declspec(dllexport)
#else
#define LAA_EXPORT __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ggml tensor type ids handled by this core (same ids as GGUF files). */
enum {
    LAA_TYPE_F32 = 0,
    LAA_TYPE_F16 = 1,
    LAA_TYPE_Q4_0 = 2,
    LAA_TYPE_Q4_1 = 3,
    LAA_TYPE_Q5_0 = 6,
    LAA_TYPE_Q5_1 = 7,
    LAA_TYPE_Q8_0 = 8,
    LAA_TYPE_Q2_K = 10,
    LAA_TYPE_Q3_K = 11,
    LAA_TYPE_Q4_K = 12,
    LAA_TYPE_Q5_K = 13,
    LAA_TYPE_Q6_K = 14,
    LAA_TYPE_IQ4_NL = 20,
    LAA_TYPE_IQ4_XS = 23,
    LAA_TYPE_BF16 = 30
};

/* Return codes: 0 ok, -1 unsupported type, -2 bad arguments. */
#define LAA_OK 0
#define LAA_ERR_UNSUPPORTED (-1)
#define LAA_ERR_ARGS (-2)

LAA_EXPORT int laa_core_version(void);          /* ABI version, currently 1 */
LAA_EXPORT const char *laa_core_backend_name(void); /* "cpu" in phase 1 */
LAA_EXPORT int laa_core_cuda_available(void);   /* 0: CUDA not implemented */
LAA_EXPORT int laa_core_openmp(void);           /* 1 when built with OpenMP */
LAA_EXPORT void laa_core_set_threads(int threads); /* OpenMP thread cap */

/* Dequantize `elements` values of ggml type `type_id` from `raw` to
 * float32 `out`.  elements must be a multiple of the block size. */
LAA_EXPORT int laa_dequantize(int type_id, const uint8_t *raw,
                              int64_t elements, float *out);

/* Fused quantized matmul: out[t][r] = sum_c dequant(W)[r][c] * x[t][c].
 * W is rows x cols in the quantized layout (cols = in_features, must be
 * a multiple of the block size); x is tokens x cols; out tokens x rows.
 * Dequantization happens block-by-block inside the dot product, so no
 * float32 copy of the weight matrix is materialized. */
LAA_EXPORT int laa_quant_matmul(int type_id, const uint8_t *raw,
                                int64_t rows, int64_t cols,
                                const float *x, int64_t tokens, float *out);

/* Plain float32 matmul, same shapes as laa_quant_matmul (W = rows x cols). */
LAA_EXPORT int laa_matmul_f32(const float *w, int64_t rows, int64_t cols,
                              const float *x, int64_t tokens, float *out);

/* Row-wise RMSNorm: out = x / sqrt(mean(x^2) + eps) * weight.
 * x/out are rows x cols and may alias; weight has cols entries. */
LAA_EXPORT int laa_rms_norm(const float *x, const float *weight, float *out,
                            int64_t rows, int64_t cols, double eps);

/* Row-wise LayerNorm; weight and/or bias may be NULL. */
LAA_EXPORT int laa_layer_norm(const float *x, const float *weight,
                              const float *bias, float *out,
                              int64_t rows, int64_t cols, double eps);

/* RoPE in place.  x is tokens x heads x head_dim; only the first `dims`
 * entries of each head rotate.  cos/sin are tokens x (dims/2).
 * interleaved != 0 pairs (2i, 2i+1); otherwise pairs (i, i + dims/2).
 * Mirrors LAAModel._rope in laa_engine.py. */
LAA_EXPORT int laa_rope(float *x, int64_t tokens, int64_t heads,
                        int64_t head_dim, int64_t dims,
                        const float *cosines, const float *sines,
                        int interleaved);

/* Row-wise softmax in place (numerically stable).  -inf entries stay 0. */
LAA_EXPORT int laa_softmax(float *x, int64_t rows, int64_t cols);

/* Gated activation: out[i] = act(gate[i]) * up[i], kind 0 = SiLU
 * (SwiGLU), kind 1 = GELU tanh approximation, matching _activate().
 * up may be NULL for the ungated form out[i] = act(gate[i]). */
LAA_EXPORT int laa_gated(const float *gate, const float *up, float *out,
                         int64_t n, int kind);

/* Single-token decode attention (GQA).
 * q:   n_head x head_dim
 * k:   past positions, each n_head_kv x head_dim, position stride
 *      k_stride floats (allows views into a larger KV buffer)
 * v:   past positions, each n_head_kv x v_dim, stride v_stride
 * out: n_head x v_dim
 * scores are scaled by `scale`, optionally soft-capped with tanh
 * (softcap > 0), and positions <= query_pos - window are masked when
 * window > 0.  Mirrors the tokens == 1 branch of LAAModel.forward. */
LAA_EXPORT int laa_attention_decode(
    const float *q, const float *k, const float *v, float *out,
    int64_t n_head, int64_t n_head_kv, int64_t head_dim, int64_t v_dim,
    int64_t past, int64_t k_stride, int64_t v_stride,
    double scale, double softcap, int64_t window, int64_t query_pos);

/* Backend dispatch table (phase 1: CPU only).                         */
/* A future CUDA backend registers the same signatures behind         */
/* LAA_WITH_CUDA; until then the slot stays NULL and every call is     */
/* served by the CPU kernels above.  This is a skeleton, not GPU       */
/* support.                                                            */
typedef struct laa_backend {
    const char *name;
    int (*dequantize)(int, const uint8_t *, int64_t, float *);
    int (*quant_matmul)(int, const uint8_t *, int64_t, int64_t,
                        const float *, int64_t, float *);
    int (*matmul_f32)(const float *, int64_t, int64_t,
                      const float *, int64_t, float *);
} laa_backend;

LAA_EXPORT const laa_backend *laa_core_cpu_backend(void);
#ifdef LAA_WITH_CUDA
/* Declared only; no CUDA backend is implemented in phase 1. */
LAA_EXPORT const laa_backend *laa_core_cuda_backend(void);
#endif

#ifdef __cplusplus
}
#endif

#endif /* LAA_CORE_H */
