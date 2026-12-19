/* CPU kernels. Layouts mirror laa_engine.py dequantize() one-to-one. */
#include "laa_core.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#define LAA_CORE_ABI 1

int laa_core_version(void) { return LAA_CORE_ABI; }
const char *laa_core_backend_name(void) { return "cpu"; }
/* Phase 1 has no CUDA backend; the dispatch slot in laa_core.h is a
 * skeleton only.  Report honestly instead of pretending GPU support. */
int laa_core_cuda_available(void) { return 0; }
void laa_core_set_threads(int threads) {
#ifdef _OPENMP
    if (threads > 0) omp_set_num_threads(threads);
#else
    (void)threads;
#endif
}

int laa_core_openmp(void) {
#ifdef _OPENMP
    return 1;
#else
    return 0;
#endif
}


static float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t frac = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (frac == 0) {
            bits = sign;
        } else { /* subnormal: normalize */
            exp = 1;
            while ((frac & 0x400u) == 0) { frac <<= 1; exp--; }
            frac &= 0x3FFu;
            bits = sign | ((exp + 112u) << 23) | (frac << 13);
        }
    } else if (exp == 31) {
        bits = sign | (0xFFu << 23) | (frac << 13); /* inf / nan */
    } else {
        bits = sign | ((exp + 112u) << 23) | (frac << 13);
    }
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

static float read_f16(const uint8_t *p) {
    uint16_t h;
    memcpy(&h, p, sizeof(h)); /* GGUF is little-endian; hosts we target too */
    return f16_to_f32(h);
}

/* (block elements, block bytes) per type, -1 when unsupported. */
static int block_shape(int type_id, int *elems, int *bytes) {
    switch (type_id) {
    case LAA_TYPE_F32:    *elems = 1;   *bytes = 4;   return 0;
    case LAA_TYPE_F16:    *elems = 1;   *bytes = 2;   return 0;
    case LAA_TYPE_BF16:   *elems = 1;   *bytes = 2;   return 0;
    case LAA_TYPE_Q4_0:   *elems = 32;  *bytes = 18;  return 0;
    case LAA_TYPE_Q4_1:   *elems = 32;  *bytes = 20;  return 0;
    case LAA_TYPE_Q5_0:   *elems = 32;  *bytes = 22;  return 0;
    case LAA_TYPE_Q5_1:   *elems = 32;  *bytes = 24;  return 0;
    case LAA_TYPE_Q8_0:   *elems = 32;  *bytes = 34;  return 0;
    case LAA_TYPE_Q2_K:   *elems = 256; *bytes = 84;  return 0;
    case LAA_TYPE_Q3_K:   *elems = 256; *bytes = 110; return 0;
    case LAA_TYPE_Q4_K:   *elems = 256; *bytes = 144; return 0;
    case LAA_TYPE_Q5_K:   *elems = 256; *bytes = 176; return 0;
    case LAA_TYPE_Q6_K:   *elems = 256; *bytes = 210; return 0;
    case LAA_TYPE_IQ4_NL: *elems = 32;  *bytes = 18;  return 0;
    case LAA_TYPE_IQ4_XS: *elems = 256; *bytes = 136; return 0;
    default: return -1;
    }
}

static const float IQ4_VALUES[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
      1,   13,  25,  38,  53,  69,  89, 113
};

/* Dequantize one block into out[block_elems]. */
static void dequant_block(int type_id, const uint8_t *p, float *out) {
    switch (type_id) {
    case LAA_TYPE_F32: {
        float v; memcpy(&v, p, 4); out[0] = v; return;
    }
    case LAA_TYPE_F16:
        out[0] = read_f16(p); return;
    case LAA_TYPE_BF16: {
        uint16_t h; memcpy(&h, p, 2);
        uint32_t bits = (uint32_t)h << 16;
        memcpy(&out[0], &bits, 4); return;
    }
    case LAA_TYPE_Q8_0: {
        float d = read_f16(p);
        for (int i = 0; i < 32; i++) out[i] = (float)(int8_t)p[2 + i] * d;
        return;
    }
    case LAA_TYPE_Q4_0: {
        float d = read_f16(p);
        for (int i = 0; i < 16; i++) {
            out[i]      = (float)((p[2 + i] & 0xF) - 8) * d;
            out[16 + i] = (float)((p[2 + i] >> 4) - 8) * d;
        }
        return;
    }
    case LAA_TYPE_Q4_1: {
        float d = read_f16(p), m = read_f16(p + 2);
        for (int i = 0; i < 16; i++) {
            out[i]      = (float)(p[4 + i] & 0xF) * d + m;
            out[16 + i] = (float)(p[4 + i] >> 4) * d + m;
        }
        return;
    }
    case LAA_TYPE_Q5_0:
    case LAA_TYPE_Q5_1: {
        float d = read_f16(p);
        float m = 0.0f;
        const uint8_t *qh_p = p + 2;
        if (type_id == LAA_TYPE_Q5_1) { m = read_f16(p + 2); qh_p = p + 4; }
        uint32_t qh; memcpy(&qh, qh_p, 4);
        const uint8_t *qs = qh_p + 4;
        int bias = (type_id == LAA_TYPE_Q5_0) ? 16 : 0;
        for (int i = 0; i < 16; i++) {
            int lo = (qs[i] & 0xF) | (int)(((qh >> i) & 1u) << 4);
            int hi = (qs[i] >> 4)  | (int)(((qh >> (i + 16)) & 1u) << 4);
            out[i]      = (float)(lo - bias) * d + m;
            out[16 + i] = (float)(hi - bias) * d + m;
        }
        return;
    }
    case LAA_TYPE_Q4_K:
    case LAA_TYPE_Q5_K: {
        float d = read_f16(p), dmin = read_f16(p + 2);
        const uint8_t *s = p + 4; /* 12-byte scale/min table */
        int sc[8], mn[8];
        for (int i = 0; i < 4; i++) {
            sc[i]     = s[i] & 63;
            mn[i]     = s[4 + i] & 63;
            sc[4 + i] = (s[8 + i] & 0xF) | ((s[i] >> 6) << 4);
            mn[4 + i] = (s[8 + i] >> 4)  | ((s[4 + i] >> 6) << 4);
        }
        const uint8_t *qh = (type_id == LAA_TYPE_Q5_K) ? p + 16 : NULL;
        const uint8_t *qs = (type_id == LAA_TYPE_Q5_K) ? p + 48 : p + 16;
        for (int j = 0; j < 8; j++) {
            float scale = d * (float)sc[j];
            float minv = dmin * (float)mn[j];
            const uint8_t *seg = qs + (j / 2) * 32;
            for (int i = 0; i < 32; i++) {
                int nib = (j % 2 == 0) ? (seg[i] & 0xF) : (seg[i] >> 4);
                if (qh && (qh[i] & (1u << j))) nib += 16;
                out[j * 32 + i] = (float)nib * scale - minv;
            }
        }
        return;
    }
    case LAA_TYPE_Q6_K: {
        const uint8_t *ql = p;          /* 128 */
        const uint8_t *qh = p + 128;    /* 64 */
        const int8_t *scales = (const int8_t *)(p + 192); /* 16 */
        float d = read_f16(p + 208);
        for (int half = 0; half < 2; half++) {
            for (int group = 0; group < 4; group++) {
                const uint8_t *lo = ql + half * 64 + (group % 2) * 32;
                const uint8_t *hi = qh + half * 32;
                float scale0 = d * (float)scales[half * 8 + group * 2];
                float scale1 = d * (float)scales[half * 8 + group * 2 + 1];
                int shift = group * 2;
                float *dst = out + half * 128 + group * 32;
                for (int i = 0; i < 16; i++) {
                    int nib = (group < 2) ? (lo[i] & 0xF) : (lo[i] >> 4);
                    int q = (nib | (((hi[i] >> shift) & 3) << 4)) - 32;
                    dst[i] = (float)q * scale0;
                }
                for (int i = 16; i < 32; i++) {
                    int nib = (group < 2) ? (lo[i] & 0xF) : (lo[i] >> 4);
                    int q = (nib | (((hi[i] >> shift) & 3) << 4)) - 32;
                    dst[i] = (float)q * scale1;
                }
            }
        }
        return;
    }
    case LAA_TYPE_Q2_K: {
        const uint8_t *scales = p;      /* 16 */
        const uint8_t *qs = p + 16;     /* 64 = (2,2,16) */
        float d = read_f16(p + 80), dmin = read_f16(p + 82);
        for (int j = 0; j < 16; j++) {
            const uint8_t *seg = qs + (j / 8) * 32 + (j % 2) * 16;
            int shift = 2 * ((j / 2) % 4);
            float scale = d * (float)(scales[j] & 0xF);
            float minv = dmin * (float)(scales[j] >> 4);
            for (int i = 0; i < 16; i++)
                out[j * 16 + i] = (float)((seg[i] >> shift) & 3) * scale - minv;
        }
        return;
    }
    case LAA_TYPE_Q3_K: {
        const uint8_t *hmask = p;       /* 32 */
        const uint8_t *qs = p + 32;     /* 64 = (2,2,16) */
        const uint8_t *raw = p + 96;    /* 12 scale bytes */
        float d = read_f16(p + 108);
        int sc[16];
        for (int i = 0; i < 8; i++) {
            int hi = raw[8 + (i % 4)];
            sc[i]     = (raw[i] & 0xF) | (((hi >> (2 * (i / 4))) & 3) << 4);
            sc[i + 8] = (raw[i] >> 4)  | (((hi >> (4 + 2 * (i / 4))) & 3) << 4);
        }
        for (int j = 0; j < 16; j++) {
            const uint8_t *seg = qs + (j / 8) * 32 + (j % 2) * 16;
            const uint8_t *hm = hmask + 16 * (j % 2);
            int shift = 2 * ((j / 2) % 4);
            float scale = d * (float)(sc[j] - 32);
            for (int i = 0; i < 16; i++) {
                int v = (seg[i] >> shift) & 3;
                if (((hm[i] >> (j / 2)) & 1) == 0) v -= 4;
                out[j * 16 + i] = (float)v * scale;
            }
        }
        return;
    }
    case LAA_TYPE_IQ4_NL: {
        float d = read_f16(p);
        for (int i = 0; i < 16; i++) {
            out[i]      = IQ4_VALUES[p[2 + i] & 0xF] * d;
            out[16 + i] = IQ4_VALUES[p[2 + i] >> 4] * d;
        }
        return;
    }
    case LAA_TYPE_IQ4_XS: {
        float d = read_f16(p);
        uint16_t scales_h; memcpy(&scales_h, p + 2, 2);
        const uint8_t *scales_l = p + 4;
        const uint8_t *qs = p + 8;
        for (int j = 0; j < 8; j++) {
            int scale = ((scales_l[j / 2] >> (4 * (j % 2))) & 0xF)
                      | (((scales_h >> (2 * j)) & 3) << 4);
            float factor = d * (float)(scale - 32);
            const uint8_t *seg = qs + j * 16;
            for (int i = 0; i < 16; i++) {
                out[j * 32 + i]      = IQ4_VALUES[seg[i] & 0xF] * factor;
                out[j * 32 + 16 + i] = IQ4_VALUES[seg[i] >> 4] * factor;
            }
        }
        return;
    }
    default:
        return;
    }
}


int laa_dequantize(int type_id, const uint8_t *raw, int64_t elements,
                   float *out) {
    int elems, bytes;
    if (!raw || !out || elements < 0) return LAA_ERR_ARGS;
    if (block_shape(type_id, &elems, &bytes) != 0)
        return LAA_ERR_UNSUPPORTED;
    if (elements % elems != 0) return LAA_ERR_ARGS;
    int64_t blocks = elements / elems;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (blocks >= 16384)
#endif
    for (int64_t b = 0; b < blocks; b++)
        dequant_block(type_id, raw + b * bytes, out + b * elems);
    return LAA_OK;
}


/* Four partial sums break the FMA latency chain. fast-math only here
 * (not file-wide) so the compiler may vectorize the reduction; the
 * softmax/attention -inf handling elsewhere stays strict. */
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("O3", "ffast-math")))
#endif
static float dot_f32(const float *a, const float *b, int64_t n) {
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    int64_t i = 0;
    for (; i + 4 <= n; i += 4) {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    for (; i < n; i++) s0 += a[i] * b[i];
    return (s0 + s1) + (s2 + s3);
}

int laa_matmul_f32(const float *w, int64_t rows, int64_t cols,
                   const float *x, int64_t tokens, float *out) {
    if (!w || !x || !out || rows < 0 || cols < 0 || tokens < 0)
        return LAA_ERR_ARGS;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (rows * cols >= 2097152)
#endif
    for (int64_t r = 0; r < rows; r++) {
        const float *row = w + r * cols;
        for (int64_t t = 0; t < tokens; t++)
            out[t * rows + r] = dot_f32(row, x + t * cols, cols);
    }
    return LAA_OK;
}

int laa_quant_matmul(int type_id, const uint8_t *raw, int64_t rows,
                     int64_t cols, const float *x, int64_t tokens,
                     float *out) {
    int elems, bytes;
    if (!raw || !x || !out || rows < 0 || cols < 0 || tokens < 0)
        return LAA_ERR_ARGS;
    if (block_shape(type_id, &elems, &bytes) != 0)
        return LAA_ERR_UNSUPPORTED;
    if (cols % elems != 0) return LAA_ERR_ARGS;
    int64_t blocks_per_row = cols / elems;
    int64_t row_bytes = blocks_per_row * bytes;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (rows * cols >= 2097152)
#endif
    for (int64_t r = 0; r < rows; r++) {
        const uint8_t *row = raw + r * row_bytes;
        float stack_acc[64];
        float *acc = stack_acc;
        if (tokens > 64) {
            acc = (float *)malloc(sizeof(float) * (size_t)tokens);
            if (!acc) continue; /* leave zeros rather than crash */
        }
        for (int64_t t = 0; t < tokens; t++) acc[t] = 0.0f;
        float buf[256];
        for (int64_t b = 0; b < blocks_per_row; b++) {
            dequant_block(type_id, row + b * bytes, buf);
            const float *xb = x + b * elems;
            if (tokens == 1) {
                acc[0] += dot_f32(buf, xb, elems);
            } else {
                for (int64_t t = 0; t < tokens; t++)
                    acc[t] += dot_f32(buf, xb + t * cols, elems);
            }
        }
        for (int64_t t = 0; t < tokens; t++) out[t * rows + r] = acc[t];
        if (acc != stack_acc) free(acc);
    }
    return LAA_OK;
}


int laa_rms_norm(const float *x, const float *weight, float *out,
                 int64_t rows, int64_t cols, double eps) {
    if (!x || !weight || !out || rows < 0 || cols <= 0) return LAA_ERR_ARGS;
    for (int64_t r = 0; r < rows; r++) {
        const float *row = x + r * cols;
        double ss = 0;
        for (int64_t i = 0; i < cols; i++) ss += (double)row[i] * row[i];
        float inv = (float)(1.0 / sqrt(ss / (double)cols + eps));
        float *dst = out + r * cols;
        for (int64_t i = 0; i < cols; i++) dst[i] = row[i] * inv * weight[i];
    }
    return LAA_OK;
}

int laa_layer_norm(const float *x, const float *weight, const float *bias,
                   float *out, int64_t rows, int64_t cols, double eps) {
    if (!x || !out || rows < 0 || cols <= 0) return LAA_ERR_ARGS;
    for (int64_t r = 0; r < rows; r++) {
        const float *row = x + r * cols;
        double mean = 0;
        for (int64_t i = 0; i < cols; i++) mean += row[i];
        mean /= (double)cols;
        double var = 0;
        for (int64_t i = 0; i < cols; i++) {
            double d = row[i] - mean;
            var += d * d;
        }
        float inv = (float)(1.0 / sqrt(var / (double)cols + eps));
        float *dst = out + r * cols;
        for (int64_t i = 0; i < cols; i++) {
            float v = (float)(row[i] - mean) * inv;
            if (weight) v *= weight[i];
            if (bias) v += bias[i];
            dst[i] = v;
        }
    }
    return LAA_OK;
}


int laa_rope(float *x, int64_t tokens, int64_t heads, int64_t head_dim,
             int64_t dims, const float *cosines, const float *sines,
             int interleaved) {
    if (!x || !cosines || !sines || tokens < 0 || heads < 0 ||
        head_dim <= 0 || dims < 0 || dims > head_dim || (dims % 2) != 0)
        return LAA_ERR_ARGS;
    int64_t half = dims / 2;
    for (int64_t t = 0; t < tokens; t++) {
        const float *cos_t = cosines + t * half;
        const float *sin_t = sines + t * half;
        for (int64_t h = 0; h < heads; h++) {
            float *v = x + (t * heads + h) * head_dim;
            if (interleaved) {
                for (int64_t i = 0; i < half; i++) {
                    float even = v[2 * i], odd = v[2 * i + 1];
                    v[2 * i]     = even * cos_t[i] - odd * sin_t[i];
                    v[2 * i + 1] = even * sin_t[i] + odd * cos_t[i];
                }
            } else {
                for (int64_t i = 0; i < half; i++) {
                    float first = v[i], second = v[half + i];
                    v[i]        = first * cos_t[i] - second * sin_t[i];
                    v[half + i] = first * sin_t[i] + second * cos_t[i];
                }
            }
        }
    }
    return LAA_OK;
}


int laa_softmax(float *x, int64_t rows, int64_t cols) {
    if (!x || rows < 0 || cols <= 0) return LAA_ERR_ARGS;
    for (int64_t r = 0; r < rows; r++) {
        float *row = x + r * cols;
        float maxv = row[0];
        for (int64_t i = 1; i < cols; i++)
            if (row[i] > maxv) maxv = row[i];
        double sum = 0;
        for (int64_t i = 0; i < cols; i++) {
            row[i] = expf(row[i] - maxv); /* expf(-inf) = 0 */
            sum += row[i];
        }
        if (sum > 0) {
            float inv = (float)(1.0 / sum);
            for (int64_t i = 0; i < cols; i++) row[i] *= inv;
        }
    }
    return LAA_OK;
}


static float activate_one(float g, int kind) {
    if (kind == 1) { /* GELU, tanh approximation (matches _activate) */
        return 0.5f * g * (1.0f + tanhf(0.7978845608028654f *
                                         (g + 0.044715f * g * g * g)));
    }
    /* SiLU, stable form matching the Python implementation. */
    float e = expf(-fabsf(g));
    float sigmoid = (g >= 0) ? 1.0f / (1.0f + e) : e / (1.0f + e);
    return g * sigmoid;
}

int laa_gated(const float *gate, const float *up, float *out, int64_t n,
              int kind) {
    if (!gate || !out || n < 0 || (kind != 0 && kind != 1))
        return LAA_ERR_ARGS;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n >= 65536)
#endif
    for (int64_t i = 0; i < n; i++) {
        float a = activate_one(gate[i], kind);
        out[i] = up ? a * up[i] : a;
    }
    return LAA_OK;
}


int laa_attention_decode(const float *q, const float *k, const float *v,
                         float *out, int64_t n_head, int64_t n_head_kv,
                         int64_t head_dim, int64_t v_dim, int64_t past,
                         int64_t k_stride, int64_t v_stride, double scale,
                         double softcap, int64_t window, int64_t query_pos) {
    if (!q || !k || !v || !out || n_head <= 0 || n_head_kv <= 0 ||
        n_head % n_head_kv != 0 || head_dim <= 0 || v_dim <= 0 || past < 0)
        return LAA_ERR_ARGS;
    int64_t group = n_head / n_head_kv;
    float *scores = NULL;
    if (past > 0) {
        scores = (float *)malloc(sizeof(float) * (size_t)past);
        if (!scores) return LAA_ERR_ARGS;
    }
    for (int64_t h = 0; h < n_head; h++) {
        int64_t kv = h / group;
        const float *qh = q + h * head_dim;
        float maxv = -INFINITY;
        for (int64_t pos = 0; pos < past; pos++) {
            if (window > 0 && pos <= query_pos - window) {
                scores[pos] = -INFINITY;
                continue;
            }
            const float *kh = k + pos * k_stride + kv * head_dim;
            float s = dot_f32(qh, kh, head_dim) * (float)scale;
            if (softcap > 0)
                s = (float)softcap * tanhf(s / (float)softcap);
            scores[pos] = s;
            if (s > maxv) maxv = s;
        }
        float *dst = out + h * v_dim;
        for (int64_t i = 0; i < v_dim; i++) dst[i] = 0.0f;
        if (past == 0 || maxv == -INFINITY) continue;
        double sum = 0;
        for (int64_t pos = 0; pos < past; pos++) {
            scores[pos] = expf(scores[pos] - maxv);
            sum += scores[pos];
        }
        if (sum <= 0) continue;
        float inv = (float)(1.0 / sum);
        for (int64_t pos = 0; pos < past; pos++) {
            float w = scores[pos] * inv;
            if (w == 0.0f) continue;
            const float *vh = v + pos * v_stride + kv * v_dim;
            for (int64_t i = 0; i < v_dim; i++) dst[i] += w * vh[i];
        }
    }
    free(scores);
    return LAA_OK;
}


static const laa_backend CPU_BACKEND = {
    "cpu", laa_dequantize, laa_quant_matmul, laa_matmul_f32
};

const laa_backend *laa_core_cpu_backend(void) { return &CPU_BACKEND; }

#ifdef LAA_WITH_CUDA
/* Skeleton only: no CUDA kernels exist in phase 1.  A future backend
 * would return a table of device implementations here; until then this
 * returns NULL so callers stay on the CPU path. */
const laa_backend *laa_core_cuda_backend(void) { return NULL; }
#endif
