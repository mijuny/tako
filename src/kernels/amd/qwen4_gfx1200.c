// Bare-metal AMDGPU GFX1200 (RDNA4 wave32) Qwen4 35B-A3B Inference Kernels.
// Compiled directly with standard LLVM Clang (ZERO ROCm, ZERO HIP, ZERO device-libs):
//   clang -target amdgcn-amd-amdhsa -mcpu=gfx1200 -O3 -nogpulib \
//         -ffp-contract=off -fno-math-errno -Xclang -fvisibility=default
//
// Argument structs match `src/kernels/abi.zig` byte-for-byte!

#include <stdint.h>

typedef __attribute__((address_space(1))) uint8_t* g_u8_p;
typedef __attribute__((address_space(1))) const uint8_t* g_cu8_p;
typedef __attribute__((address_space(1))) uint16_t* g_u16_p;
typedef __attribute__((address_space(1))) const uint16_t* g_cu16_p;
typedef __attribute__((address_space(1))) uint32_t* g_u32_p;
typedef __attribute__((address_space(1))) const uint32_t* g_cu32_p;
typedef __attribute__((address_space(1))) float* g_f32_p;
typedef __attribute__((address_space(1))) const float* g_cf32_p;

typedef uint32_t u32x2 __attribute__((ext_vector_type(2)));
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
typedef float f32x4 __attribute__((ext_vector_type(4)));
typedef short i16x8 __attribute__((ext_vector_type(8)));
typedef float f32x8 __attribute__((ext_vector_type(8)));

typedef __attribute__((address_space(1))) u32x2* g_u32x2_p;
typedef __attribute__((address_space(1))) const u32x2* g_cu32x2_p;
typedef __attribute__((address_space(1))) u32x4* g_u32x4_p;
typedef __attribute__((address_space(1))) const u32x4* g_cu32x4_p;
typedef __attribute__((address_space(1))) f32x4* g_f32x4_p;
typedef __attribute__((address_space(1))) const f32x4* g_cf32x4_p;

static inline uint32_t f32_to_u32(float f) {
    union { float f; uint32_t u; } v;
    v.f = f;
    return v.u;
}

static inline float u32_to_f32(uint32_t u) {
    union { float f; uint32_t u; } v;
    v.u = u;
    return v.f;
}

static inline float bf16_to_f32(uint16_t h) {
    return u32_to_f32(((uint32_t)h) << 16u);
}

static inline uint16_t f32_to_bf16(float f) {
    uint32_t u = f32_to_u32(f);
    // Preserve NaN as quiet NaN
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16u) | 0x0040u);
    uint32_t round_bias = 0x7fffu + ((u >> 16u) & 1u);
    return (uint16_t)((u + round_bias) >> 16u);
}

static inline uint32_t pack2_bf16(float a, float b) {
    return (uint32_t)f32_to_bf16(a) | ((uint32_t)f32_to_bf16(b) << 16u);
}

static inline uint32_t is_finite_f32(float x) {
    return ((f32_to_u32(x) & 0x7f800000u) != 0x7f800000u) ? 1u : 0u;
}

static inline float fast_expf(float x) {
    if (x <= -88.0f) return 0.0f;
    return __builtin_expf(x);
}

static inline float fast_log1pf(float x) {
    if (x < 1e-4f) return __builtin_fmaf(-0.5f * x, x, x);
    return __builtin_log2f(1.0f + x) * 0.6931471805599453f;
}

static inline float fast_rsqrtf(float x) {
    return __builtin_amdgcn_rsqf(x);
}

static inline float fma_f32(float a, float b, float c) {
    return __builtin_fmaf(a, b, c);
}

static inline void wg_barrier(void) {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

static inline float wave32_shfl_xor(float v, uint32_t mask, uint32_t lane) {
    int32_t src = (int32_t)((lane ^ mask) << 2u);
    int32_t r = __builtin_amdgcn_ds_bpermute(src, (int32_t)f32_to_u32(v));
    return u32_to_f32((uint32_t)r);
}

static inline float wave32_shfl(float v, uint32_t src_lane) {
    int32_t r = __builtin_amdgcn_ds_bpermute((int32_t)(src_lane << 2u), (int32_t)f32_to_u32(v));
    return u32_to_f32((uint32_t)r);
}

static inline float wave32_sum(float v, uint32_t lane) {
    v += wave32_shfl_xor(v, 16u, lane);
    v += wave32_shfl_xor(v, 8u, lane);
    v += wave32_shfl_xor(v, 4u, lane);
    v += wave32_shfl_xor(v, 2u, lane);
    v += wave32_shfl_xor(v, 1u, lane);
    return v;
}

static inline float wave32_max(float v, uint32_t lane) {
    float t;
    t = wave32_shfl_xor(v, 16u, lane); v = (t > v) ? t : v;
    t = wave32_shfl_xor(v, 8u, lane);  v = (t > v) ? t : v;
    t = wave32_shfl_xor(v, 4u, lane);  v = (t > v) ? t : v;
    t = wave32_shfl_xor(v, 2u, lane);  v = (t > v) ? t : v;
    t = wave32_shfl_xor(v, 1u, lane);  v = (t > v) ? t : v;
    return v;
}

// ============================================================================
// 1. BF16 RMSNorm (matching abi.RmsNormArgs)
//    Grid: (S, 1, 1), Block: (256, 1, 1)
// ============================================================================
typedef struct {
    uint64_t x_addr;
    uint64_t w_addr;
    uint64_t out_addr;
    uint32_t dim;
    float eps;
    uint32_t flags;
    uint32_t _pad0;
} RmsNormArgs;

static __attribute__((address_space(3), loader_uninitialized)) float g_rms_lds[8];

__attribute__((amdgpu_kernel))
void amd_rmsnorm(RmsNormArgs p) {
    const uint32_t row = __builtin_amdgcn_workgroup_id_x();
    const uint32_t tid = __builtin_amdgcn_workitem_id_x();
    const uint32_t sg = tid >> 5u;
    const uint32_t lane = tid & 31u;

    g_cu16_p x_buf = (g_cu16_p)p.x_addr;
    g_cu16_p w_buf = (g_cu16_p)p.w_addr;
    g_u16_p out_buf = (g_u16_p)p.out_addr;
    const uint64_t base = (uint64_t)row * (uint64_t)p.dim;

    float sq = 0.0f;
    for (uint32_t i = tid; i < p.dim; i += 256u) {
        float v = bf16_to_f32(x_buf[base + i]);
        sq = fma_f32(v, v, sq);
    }
    sq = wave32_sum(sq, lane);
    if (lane == 0u) g_rms_lds[sg] = sq;
    wg_barrier();

    float tot = (g_rms_lds[0] + g_rms_lds[1]) + (g_rms_lds[2] + g_rms_lds[3])
              + (g_rms_lds[4] + g_rms_lds[5]) + (g_rms_lds[6] + g_rms_lds[7]);
    float inv_r = fast_rsqrtf(tot / (float)p.dim + p.eps);

    for (uint32_t i = tid; i < p.dim; i += 256u) {
        float v = bf16_to_f32(x_buf[base + i]);
        float w = bf16_to_f32(w_buf[i]);
        out_buf[base + i] = f32_to_bf16((v * inv_r) * w);
    }
}

// ============================================================================
// 2. 8-bit Affine Token Embedding Lookup (matching abi.Qwen4EmbedAffine8Args)
//    Grid: (S, 1, 1), Block: (256, 1, 1)
// ============================================================================
typedef struct {
    uint64_t w_addr;
    uint64_t s_addr;
    uint64_t b_addr;
    uint64_t out_bf16;
    uint64_t tok_ids_addr;
    uint32_t tok_id;
    uint32_t dim;
    uint32_t group_size;
    uint32_t tile_count;
    uint64_t ple_src_addr;
    uint64_t ple_dst_addr;
} EmbedAffine8Args;

__attribute__((amdgpu_kernel))
void amd_embed_affine8(EmbedAffine8Args p) {
    const uint32_t s = __builtin_amdgcn_workgroup_id_x();
    const uint32_t tid = __builtin_amdgcn_workitem_id_x();
    const uint32_t tok = (p.tok_ids_addr != 0ull) ? ((g_cu32_p)p.tok_ids_addr)[s] : p.tok_id;

    g_cu8_p w_b = (g_cu8_p)p.w_addr;
    g_cu16_p s_b = (g_cu16_p)p.s_addr;
    g_cu16_p b_b = (g_cu16_p)p.b_addr;
    g_u16_p out_b = (g_u16_p)p.out_bf16;

    const uint64_t w_row = (uint64_t)tok * (uint64_t)p.dim;
    const uint32_t gpr = p.dim / p.group_size;
    const uint64_t g_row = (uint64_t)tok * (uint64_t)gpr;

    for (uint32_t d = tid; d < p.dim; d += 256u) {
        const uint32_t grp = d / p.group_size;
        const float sc = bf16_to_f32(s_b[g_row + grp]);
        const float bi = bf16_to_f32(b_b[g_row + grp]);
        const uint16_t val = f32_to_bf16(fma_f32((float)w_b[w_row + d], sc, bi));
        const uint64_t out_base = (uint64_t)s * (uint64_t)(p.tile_count * p.dim) + d;
        for (uint32_t t = 0u; t < p.tile_count; ++t) {
            out_b[out_base + (uint64_t)t * p.dim] = val;
        }
    }
    if (p.ple_src_addr != 0ull && p.ple_dst_addr != 0ull) {
        g_cu16_p ps = (g_cu16_p)p.ple_src_addr;
        g_u16_p pd = (g_u16_p)p.ple_dst_addr;
        const uint64_t row_off = (uint64_t)s * (uint64_t)p.dim;
        for (uint32_t d = tid; d < p.dim; d += 256u) {
            pd[row_off + d] = ps[row_off + d];
        }
    }
}

// ============================================================================
// 3. 8-bit Affine MatVec/MatMul (g=64 or g=128, matching abi.Qwen4QmmAffine8Args)
//    4 wave32s/WG = 128 threads, 1 wave32 per output row, 128-bit vector loads!
//    Grid: (ceil(M/4), S, 1), Block: (128, 1, 1)
// ============================================================================
typedef struct {
    uint64_t x_addr;
    uint64_t w_addr;
    uint64_t s_addr;
    uint64_t b_addr;
    uint64_t y_addr;
    uint64_t extra_addr;
    uint32_t M;
    uint32_t K;
    uint32_t group_size;
    uint32_t S;
    uint32_t out_mode;
    uint32_t _pad0;
} QmmAffine8Args;

__attribute__((amdgpu_kernel))
void amd_qmm_affine8(QmmAffine8Args p) {
    const uint32_t tid = __builtin_amdgcn_workitem_id_x();
    const uint32_t sg = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t row = __builtin_amdgcn_workgroup_id_x() * 4u + sg;
    const uint32_t batch = __builtin_amdgcn_workgroup_id_y();
    if (row >= p.M || batch >= p.S || (p.group_size != 64u && p.group_size != 128u)) return;

    g_cu32x4_p x_v4 = (g_cu32x4_p)p.x_addr;
    g_cu32x4_p w_v4 = (g_cu32x4_p)p.w_addr;
    g_cu16_p s_buf = (g_cu16_p)p.s_addr;
    g_cu16_p b_buf = (g_cu16_p)p.b_addr;

    const uint32_t v4_x_row = p.K >> 3u; // K/8 uint4 (each uint4 = 8 BF16)
    const uint32_t v4_w_row = p.K >> 4u; // K/16 uint4 (each uint4 = 16 u8)
    const uint32_t gpr = p.K / p.group_size;
    const uint32_t is_g128 = (p.group_size == 128u) ? 1u : 0u;
    const uint64_t xb = (uint64_t)batch * v4_x_row;
    const uint64_t wb = (uint64_t)row * v4_w_row;
    const uint64_t gb = (uint64_t)row * gpr;

    // 32 lanes * 16 u8/lane = 512 elements per stride
    float acc = 0.0f;
    for (uint32_t blk = 0u; blk < v4_w_row; blk += 32u) {
        const uint32_t vi = blk + lane;
        if (vi < v4_w_row) {
            const u32x4 wv = w_v4[wb + vi];
            const u32x4 xa = x_v4[xb + vi * 2u + 0u];
            const u32x4 xb_v = x_v4[xb + vi * 2u + 1u];
            const uint32_t grp = is_g128 ? (vi >> 3u) : (vi >> 2u);
            const float sc = bf16_to_f32(s_buf[gb + grp]);
            const float bi = bf16_to_f32(b_buf[gb + grp]);

            const float x0  = u32_to_f32((xa.x & 0xffffu) << 16u);
            const float x1  = u32_to_f32(xa.x & 0xffff0000u);
            const float x2  = u32_to_f32((xa.y & 0xffffu) << 16u);
            const float x3  = u32_to_f32(xa.y & 0xffff0000u);
            const float x4  = u32_to_f32((xa.z & 0xffffu) << 16u);
            const float x5  = u32_to_f32(xa.z & 0xffff0000u);
            const float x6  = u32_to_f32((xa.w & 0xffffu) << 16u);
            const float x7  = u32_to_f32(xa.w & 0xffff0000u);

            const float x8  = u32_to_f32((xb_v.x & 0xffffu) << 16u);
            const float x9  = u32_to_f32(xb_v.x & 0xffff0000u);
            const float x10 = u32_to_f32((xb_v.y & 0xffffu) << 16u);
            const float x11 = u32_to_f32(xb_v.y & 0xffff0000u);
            const float x12 = u32_to_f32((xb_v.z & 0xffffu) << 16u);
            const float x13 = u32_to_f32(xb_v.z & 0xffff0000u);
            const float x14 = u32_to_f32((xb_v.w & 0xffffu) << 16u);
            const float x15 = u32_to_f32(xb_v.w & 0xffff0000u);

            float dot = 0.0f;
            dot = fma_f32(x0,  (float)((wv.x >> 0u)  & 0xffu), dot);
            dot = fma_f32(x1,  (float)((wv.x >> 8u)  & 0xffu), dot);
            dot = fma_f32(x2,  (float)((wv.x >> 16u) & 0xffu), dot);
            dot = fma_f32(x3,  (float)((wv.x >> 24u) & 0xffu), dot);
            dot = fma_f32(x4,  (float)((wv.y >> 0u)  & 0xffu), dot);
            dot = fma_f32(x5,  (float)((wv.y >> 8u)  & 0xffu), dot);
            dot = fma_f32(x6,  (float)((wv.y >> 16u) & 0xffu), dot);
            dot = fma_f32(x7,  (float)((wv.y >> 24u) & 0xffu), dot);
            dot = fma_f32(x8,  (float)((wv.z >> 0u)  & 0xffu), dot);
            dot = fma_f32(x9,  (float)((wv.z >> 8u)  & 0xffu), dot);
            dot = fma_f32(x10, (float)((wv.z >> 16u) & 0xffu), dot);
            dot = fma_f32(x11, (float)((wv.z >> 24u) & 0xffu), dot);
            dot = fma_f32(x12, (float)((wv.w >> 0u)  & 0xffu), dot);
            dot = fma_f32(x13, (float)((wv.w >> 8u)  & 0xffu), dot);
            dot = fma_f32(x14, (float)((wv.w >> 16u) & 0xffu), dot);
            dot = fma_f32(x15, (float)((wv.w >> 24u) & 0xffu), dot);

            const float xsum = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7))
                             + ((x8 + x9) + (x10 + x11)) + ((x12 + x13) + (x14 + x15));
            acc += fma_f32(dot, sc, xsum * bi);
        }
    }

    const float row_sum = wave32_sum(acc, lane);
    if (lane == 0u) {
        const uint64_t out_idx = (uint64_t)batch * p.M + row;
        if (p.out_mode == 0u) {
            ((g_u16_p)p.y_addr)[out_idx] = f32_to_bf16(row_sum);
        } else if (p.out_mode == 1u) {
            ((g_f32_p)p.y_addr)[out_idx] = row_sum;
        } else if (p.out_mode == 4u) {
            const float xv = bf16_to_f32(f32_to_bf16(row_sum));
            g_cf32_p inj = (g_cf32_p)p.extra_addr;
            g_u16_p hyp = (g_u16_p)p.y_addr;
            const uint64_t hb = (uint64_t)batch * (4u * p.M) + row;
            for (uint32_t c = 0u; c < 4u; ++c) {
                const float hv = bf16_to_f32(hyp[hb + (uint64_t)c * p.M]);
                hyp[hb + (uint64_t)c * p.M] = f32_to_bf16(fma_f32(xv, inj[batch * 4u + c], hv));
            }
        } else {
            const float v = bf16_to_f32(f32_to_bf16(row_sum)) * 0.25f;
            if (p.out_mode == 2u) {
                ((g_u16_p)p.y_addr)[out_idx] = f32_to_bf16(v / (1.0f + fast_expf(-v)));
            } else if (p.out_mode == 3u) {
                ((g_f32_p)p.y_addr)[out_idx] = 2.0f / (1.0f + fast_expf(-v));
            }
        }
    }
}

// ============================================================================
// 4. 6-bit Affine MatVec (g=64, LM Head, matching abi.Qwen4QmmAffine6Args)
//    4 wave32s/WG = 128 threads, 1 wave32 per row, 16 weights = 3 u32 words / lane!
//    Grid: (ceil(M/4), S, 1), Block: (128, 1, 1)
// ============================================================================
typedef struct {
    uint64_t x_addr;
    uint64_t w_addr;
    uint64_t s_addr;
    uint64_t b_addr;
    uint64_t y_addr;
    uint32_t M;
    uint32_t K;
    uint32_t group_size;
    uint32_t S;
} QmmAffine6Args;

__attribute__((amdgpu_kernel))
void amd_qmm_affine6(QmmAffine6Args p) {
    const uint32_t tid = __builtin_amdgcn_workitem_id_x();
    const uint32_t sg = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t row = __builtin_amdgcn_workgroup_id_x() * 4u + sg;
    const uint32_t batch = __builtin_amdgcn_workgroup_id_y();
    if (row >= p.M || batch >= p.S || p.group_size != 64u) return;

    g_cu32x4_p x_v4 = (g_cu32x4_p)p.x_addr;
    g_cu32_p w_u32 = (g_cu32_p)p.w_addr;
    g_cu16_p s_buf = (g_cu16_p)p.s_addr;
    g_cu16_p b_buf = (g_cu16_p)p.b_addr;

    const uint32_t n_blk16 = p.K >> 4u; // 16 weights = 96 bits = 3 u32 words
    const uint32_t w_row_words = n_blk16 * 3u;
    const uint32_t gpr = p.K >> 6u;
    const uint64_t xb = (uint64_t)batch * (p.K >> 3u);
    const uint64_t wb = (uint64_t)row * w_row_words;
    const uint64_t gb = (uint64_t)row * gpr;

    float acc = 0.0f;
    for (uint32_t blk = 0u; blk < n_blk16; blk += 32u) {
        const uint32_t bi16 = blk + lane;
        if (bi16 < n_blk16) {
            const uint32_t w0 = w_u32[wb + bi16 * 3u + 0u];
            const uint32_t w1 = w_u32[wb + bi16 * 3u + 1u];
            const uint32_t w2 = w_u32[wb + bi16 * 3u + 2u];
            const u32x4 xa = x_v4[xb + bi16 * 2u + 0u];
            const u32x4 xb_v = x_v4[xb + bi16 * 2u + 1u];

            const uint32_t grp = bi16 >> 2u;
            const float sc = bf16_to_f32(s_buf[gb + grp]);
            const float bi = bf16_to_f32(b_buf[gb + grp]);

            float xv[16];
            xv[0]  = u32_to_f32((xa.x & 0xffffu) << 16u);
            xv[1]  = u32_to_f32(xa.x & 0xffff0000u);
            xv[2]  = u32_to_f32((xa.y & 0xffffu) << 16u);
            xv[3]  = u32_to_f32(xa.y & 0xffff0000u);
            xv[4]  = u32_to_f32((xa.z & 0xffffu) << 16u);
            xv[5]  = u32_to_f32(xa.z & 0xffff0000u);
            xv[6]  = u32_to_f32((xa.w & 0xffffu) << 16u);
            xv[7]  = u32_to_f32(xa.w & 0xffff0000u);
            xv[8]  = u32_to_f32((xb_v.x & 0xffffu) << 16u);
            xv[9]  = u32_to_f32(xb_v.x & 0xffff0000u);
            xv[10] = u32_to_f32((xb_v.y & 0xffffu) << 16u);
            xv[11] = u32_to_f32(xb_v.y & 0xffff0000u);
            xv[12] = u32_to_f32((xb_v.z & 0xffffu) << 16u);
            xv[13] = u32_to_f32(xb_v.z & 0xffff0000u);
            xv[14] = u32_to_f32((xb_v.w & 0xffffu) << 16u);
            xv[15] = u32_to_f32(xb_v.w & 0xffff0000u);

            float dot = 0.0f;
            dot = fma_f32(xv[0],  (float)((w0 >> 0u)  & 0x3fu), dot);
            dot = fma_f32(xv[1],  (float)((w0 >> 6u)  & 0x3fu), dot);
            dot = fma_f32(xv[2],  (float)((w0 >> 12u) & 0x3fu), dot);
            dot = fma_f32(xv[3],  (float)((w0 >> 18u) & 0x3fu), dot);
            dot = fma_f32(xv[4],  (float)((w0 >> 24u) & 0x3fu), dot);
            dot = fma_f32(xv[5],  (float)(((w0 >> 30u) | (w1 << 2u)) & 0x3fu), dot);
            dot = fma_f32(xv[6],  (float)((w1 >> 4u)  & 0x3fu), dot);
            dot = fma_f32(xv[7],  (float)((w1 >> 10u) & 0x3fu), dot);
            dot = fma_f32(xv[8],  (float)((w1 >> 16u) & 0x3fu), dot);
            dot = fma_f32(xv[9],  (float)((w1 >> 22u) & 0x3fu), dot);
            dot = fma_f32(xv[10], (float)(((w1 >> 28u) | (w2 << 4u)) & 0x3fu), dot);
            dot = fma_f32(xv[11], (float)((w2 >> 2u)  & 0x3fu), dot);
            dot = fma_f32(xv[12], (float)((w2 >> 8u)  & 0x3fu), dot);
            dot = fma_f32(xv[13], (float)((w2 >> 14u) & 0x3fu), dot);
            dot = fma_f32(xv[14], (float)((w2 >> 20u) & 0x3fu), dot);
            dot = fma_f32(xv[15], (float)((w2 >> 26u) & 0x3fu), dot);

            float xsum = 0.0f;
            for (uint32_t j = 0u; j < 16u; ++j) xsum += xv[j];
            acc += fma_f32(dot, sc, xsum * bi);
        }
    }

    const float row_sum = wave32_sum(acc, lane);
    if (lane == 0u) {
        ((g_u16_p)p.y_addr)[(uint64_t)batch * p.M + row] = f32_to_bf16(row_sum);
    }
}

// ============================================================================
// 5. 4-bit Affine MoE Gate+Up+SiLU*Up (g=64, matching abi.Qwen4MoeGateUpArgs)
//    4 wave32s/WG = 128 threads, 1 wave32 per row, 16 u4 = 1 u32x2 / lane!
//    Grid: (ceil(H/4), top_k, S), Block: (128, 1, 1)
// ============================================================================
typedef struct {
    uint64_t x_addr;
    uint64_t gw_addr;
    uint64_t gs_addr;
    uint64_t gb_addr;
    uint64_t uw_addr;
    uint64_t us_addr;
    uint64_t ub_addr;
    uint64_t idx_addr;
    uint64_t out_addr;
    uint32_t H;
    uint32_t K;
    uint32_t top_k;
    uint32_t group_size;
} MoeGateUpArgs;

static inline float dot16_u4_bf16x16(u32x2 wv, u32x4 xa, u32x4 xb_v, float* out_xsum) {
    const float x0  = u32_to_f32((xa.x & 0xffffu) << 16u);
    const float x1  = u32_to_f32(xa.x & 0xffff0000u);
    const float x2  = u32_to_f32((xa.y & 0xffffu) << 16u);
    const float x3  = u32_to_f32(xa.y & 0xffff0000u);
    const float x4  = u32_to_f32((xa.z & 0xffffu) << 16u);
    const float x5  = u32_to_f32(xa.z & 0xffff0000u);
    const float x6  = u32_to_f32((xa.w & 0xffffu) << 16u);
    const float x7  = u32_to_f32(xa.w & 0xffff0000u);
    const float x8  = u32_to_f32((xb_v.x & 0xffffu) << 16u);
    const float x9  = u32_to_f32(xb_v.x & 0xffff0000u);
    const float x10 = u32_to_f32((xb_v.y & 0xffffu) << 16u);
    const float x11 = u32_to_f32(xb_v.y & 0xffff0000u);
    const float x12 = u32_to_f32((xb_v.z & 0xffffu) << 16u);
    const float x13 = u32_to_f32(xb_v.z & 0xffff0000u);
    const float x14 = u32_to_f32((xb_v.w & 0xffffu) << 16u);
    const float x15 = u32_to_f32(xb_v.w & 0xffff0000u);

    float dot = 0.0f;
    dot = fma_f32(x0,  (float)((wv.x >> 0u)  & 0xfu), dot);
    dot = fma_f32(x1,  (float)((wv.x >> 4u)  & 0xfu), dot);
    dot = fma_f32(x2,  (float)((wv.x >> 8u)  & 0xfu), dot);
    dot = fma_f32(x3,  (float)((wv.x >> 12u) & 0xfu), dot);
    dot = fma_f32(x4,  (float)((wv.x >> 16u) & 0xfu), dot);
    dot = fma_f32(x5,  (float)((wv.x >> 20u) & 0xfu), dot);
    dot = fma_f32(x6,  (float)((wv.x >> 24u) & 0xfu), dot);
    dot = fma_f32(x7,  (float)((wv.x >> 28u) & 0xfu), dot);
    dot = fma_f32(x8,  (float)((wv.y >> 0u)  & 0xfu), dot);
    dot = fma_f32(x9,  (float)((wv.y >> 4u)  & 0xfu), dot);
    dot = fma_f32(x10, (float)((wv.y >> 8u)  & 0xfu), dot);
    dot = fma_f32(x11, (float)((wv.y >> 12u) & 0xfu), dot);
    dot = fma_f32(x12, (float)((wv.y >> 16u) & 0xfu), dot);
    dot = fma_f32(x13, (float)((wv.y >> 20u) & 0xfu), dot);
    dot = fma_f32(x14, (float)((wv.y >> 24u) & 0xfu), dot);
    dot = fma_f32(x15, (float)((wv.y >> 28u) & 0xfu), dot);

    *out_xsum = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7))
              + ((x8 + x9) + (x10 + x11)) + ((x12 + x13) + (x14 + x15));
    return dot;
}

__attribute__((amdgpu_kernel))
void amd_moe_gate_up(MoeGateUpArgs p) {
    const uint32_t tid = __builtin_amdgcn_workitem_id_x();
    const uint32_t sg = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t h = __builtin_amdgcn_workgroup_id_x() * 4u + sg;
    const uint32_t k_slot = __builtin_amdgcn_workgroup_id_y();
    const uint32_t s = __builtin_amdgcn_workgroup_id_z();
    if (h >= p.H || k_slot >= p.top_k) return;

    const uint32_t sk = s * p.top_k + k_slot;
    const uint32_t expert = ((g_cu32_p)p.idx_addr)[sk];
    if (expert >= 256u) {
        if (lane == 0u) ((g_u16_p)p.out_addr)[(uint64_t)sk * p.H + h] = 0u;
        return;
    }

    g_cu32x4_p x_v4 = (g_cu32x4_p)p.x_addr;
    g_cu32x2_p gw_v2 = (g_cu32x2_p)p.gw_addr;
    g_cu16_p gs_b = (g_cu16_p)p.gs_addr;
    g_cu16_p gb_b = (g_cu16_p)p.gb_addr;
    g_cu32x2_p uw_v2 = (g_cu32x2_p)p.uw_addr;
    g_cu16_p us_b = (g_cu16_p)p.us_addr;
    g_cu16_p ub_b = (g_cu16_p)p.ub_addr;

    const uint32_t v2_w_row = p.K >> 4u; // 16 u4 per u32x2
    const uint32_t gpr = p.K >> 6u;      // g=64
    const uint64_t e_row = (uint64_t)expert * p.H + h;
    const uint64_t w_off = e_row * v2_w_row;
    const uint64_t g_off = e_row * gpr;
    const uint64_t x_off = (uint64_t)s * (p.K >> 3u);

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    for (uint32_t blk = 0u; blk < v2_w_row; blk += 32u) {
        const uint32_t vi = blk + lane;
        if (vi < v2_w_row) {
            const u32x4 xa = x_v4[x_off + vi * 2u + 0u];
            const u32x4 xb_v = x_v4[x_off + vi * 2u + 1u];
            const uint32_t grp = vi >> 2u;
            const u32x2 gw = gw_v2[w_off + vi];
            const u32x2 uw = uw_v2[w_off + vi];
            const float gsc = bf16_to_f32(gs_b[g_off + grp]);
            const float gbi = bf16_to_f32(gb_b[g_off + grp]);
            const float usc = bf16_to_f32(us_b[g_off + grp]);
            const float ubi = bf16_to_f32(ub_b[g_off + grp]);

            float xsum = 0.0f;
            const float gdot = dot16_u4_bf16x16(gw, xa, xb_v, &xsum);
            float dummy = 0.0f;
            const float udot = dot16_u4_bf16x16(uw, xa, xb_v, &dummy);
            g_acc += fma_f32(gdot, gsc, xsum * gbi);
            u_acc += fma_f32(udot, usc, xsum * ubi);
        }
    }

    const float gv = wave32_sum(g_acc, lane);
    const float uv = wave32_sum(u_acc, lane);
    if (lane == 0u) {
        const float gf = bf16_to_f32(f32_to_bf16(gv));
        const float uf = bf16_to_f32(f32_to_bf16(uv));
        ((g_u16_p)p.out_addr)[(uint64_t)sk * p.H + h] = f32_to_bf16((gf / (1.0f + fast_expf(-gf))) * uf);
    }
}

// ============================================================================
// 6. 4-bit Affine MoE Down + Top-8 Weighted Combine + Shared + HC Inject
//    Grid: (ceil(M/4), S, 1), Block: (128, 1, 1)
// ============================================================================
typedef struct {
    uint64_t mid_addr;
    uint64_t w_addr;
    uint64_t s_addr;
    uint64_t b_addr;
    uint64_t idx_addr;
    uint64_t rw_addr;
    uint64_t sh_out_addr;
    uint64_t sh_egate_addr;
    uint64_t hc_inject_addr;
    uint64_t hyper_addr;
    uint32_t M;
    uint32_t K;
} MoeDownFusedArgs;

__attribute__((amdgpu_kernel))
void amd_moe_down_fused(MoeDownFusedArgs p) {
    const uint32_t tid = __builtin_amdgcn_workitem_id_x();
    const uint32_t sg = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t m = __builtin_amdgcn_workgroup_id_x() * 4u + sg;
    const uint32_t s = __builtin_amdgcn_workgroup_id_y();
    if (m >= p.M) return;

    g_cu32x4_p mid_v4 = (g_cu32x4_p)p.mid_addr;
    g_cu32x2_p w_v2 = (g_cu32x2_p)p.w_addr;
    g_cu16_p s_b = (g_cu16_p)p.s_addr;
    g_cu16_p b_b = (g_cu16_p)p.b_addr;
    g_cu32_p idx_b = (g_cu32_p)p.idx_addr;
    g_cf32_p rw_b = (g_cf32_p)p.rw_addr;

    const uint32_t v2_w_row = p.K >> 4u; // 512 / 16 = 32 (exact 1 wave32 pass!)
    const uint32_t gpr = p.K >> 6u;      // 512 / 64 = 8
    const uint32_t v4_x_row = p.K >> 3u;

    float routed_acc = 0.0f;
    for (uint32_t k = 0u; k < 8u; ++k) {
        const uint32_t sk = s * 8u + k;
        const uint32_t expert = idx_b[sk];
        if (expert >= 256u) continue;
        const float rw = rw_b[sk];
        const uint64_t e_row = (uint64_t)expert * p.M + m;
        const uint64_t w_off = e_row * v2_w_row;
        const uint64_t g_off = e_row * gpr;
        const uint64_t x_off = (uint64_t)sk * v4_x_row;

        float acc = 0.0f;
        for (uint32_t blk = 0u; blk < v2_w_row; blk += 32u) {
            const uint32_t vi = blk + lane;
            if (vi < v2_w_row) {
                const u32x4 xa = mid_v4[x_off + vi * 2u + 0u];
                const u32x4 xb_v = mid_v4[x_off + vi * 2u + 1u];
                const u32x2 wv = w_v2[w_off + vi];
                const uint32_t grp = vi >> 2u;
                const float sc = bf16_to_f32(s_b[g_off + grp]);
                const float bi = bf16_to_f32(b_b[g_off + grp]);
                float xsum = 0.0f;
                const float dot = dot16_u4_bf16x16(wv, xa, xb_v, &xsum);
                acc += fma_f32(dot, sc, xsum * bi);
            }
        }
        const float val = wave32_sum(acc, lane);
        if (lane == 0u) {
            routed_acc = fma_f32(rw, bf16_to_f32(f32_to_bf16(val)), routed_acc);
        }
    }

    if (lane == 0u) {
        const float routed = bf16_to_f32(f32_to_bf16(routed_acc));
        const float sg_logit = bf16_to_f32(((g_cu16_p)p.sh_egate_addr)[s]);
        const float sg_w = 1.0f / (1.0f + fast_expf(-sg_logit));
        const float sh_v = bf16_to_f32(((g_cu16_p)p.sh_out_addr)[(uint64_t)s * p.M + m]);
        const float mlp_out = bf16_to_f32(f32_to_bf16(fma_f32(sg_w, sh_v, routed)));

        g_u16_p hyp = (g_u16_p)p.hyper_addr;
        if (p.hc_inject_addr != 0ull) {
            g_cf32_p inj = (g_cf32_p)p.hc_inject_addr;
            const uint64_t hb = (uint64_t)s * (4u * p.M) + m;
            for (uint32_t c = 0u; c < 4u; ++c) {
                const float hv = bf16_to_f32(hyp[hb + (uint64_t)c * p.M]);
                hyp[hb + (uint64_t)c * p.M] = f32_to_bf16(fma_f32(mlp_out, inj[s * 4u + c], hv));
            }
        } else {
            hyp[(uint64_t)s * p.M + m] = f32_to_bf16(mlp_out);
        }
    }
}

// ============================================================================
// 7. GDN Recurrence (4 dv rows / wave32, float4 state, matching abi.Qwen4GdnDeltaArgs)
//    Grid: (8, 32, 1), Block: (128, 1, 1)
// ============================================================================
typedef struct {
    uint64_t qkv_addr;
    uint64_t a_addr;
    uint64_t b_addr;
    uint64_t A_log_addr;
    uint64_t dt_bias_addr;
    uint64_t state_addr;
    uint64_t state_out_addr;
    uint64_t y_addr;
    uint64_t z_addr;
    uint64_t norm_w_addr;
    uint64_t norm_out_addr;
    uint64_t sync_addr;
    uint32_t S;
    uint32_t flags;
    float eps;
    uint32_t _pad0;
} GdnDeltaArgs;

__attribute__((amdgpu_kernel))
void amd_gdn_delta(GdnDeltaArgs p) {
    const uint32_t tid = __builtin_amdgcn_workitem_id_x();
    const uint32_t sg = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t dv0 = (__builtin_amdgcn_workgroup_id_x() * 4u + sg) * 4u;
    const uint32_t hv = __builtin_amdgcn_workgroup_id_y();
    const uint32_t hk = hv >> 1u;

    g_cf32x4_p st_in = (g_cf32x4_p)p.state_addr;
    const uint32_t st0 = (hv * 128u + dv0) * 32u + lane;
    f32x4 a = st_in[st0 +  0u];
    f32x4 b = st_in[st0 + 32u];
    f32x4 c = st_in[st0 + 64u];
    f32x4 d = st_in[st0 + 96u];

    float neg_exp_A_l0 = 0.0f, dt_b_l0 = 0.0f;
    if (lane == 0u) {
        neg_exp_A_l0 = -fast_expf(bf16_to_f32(((g_cu16_p)p.A_log_addr)[hv]));
        dt_b_l0 = bf16_to_f32(((g_cu16_p)p.dt_bias_addr)[hv]);
    }
    const float neg_exp_A = wave32_shfl(neg_exp_A_l0, 0u);
    const float dt_b = wave32_shfl(dt_b_l0, 0u);

    g_cu32x2_p qkv_v2 = (g_cu32x2_p)p.qkv_addr;
    g_cu16_p a_buf = (g_cu16_p)p.a_addr;
    g_cu16_p b_buf = (g_cu16_p)p.b_addr;
    g_u32x2_p y_v2 = (g_u32x2_p)p.y_addr;

    const uint32_t do_y = (p.flags & 1u);
    const uint32_t do_st = (p.flags & 2u);
    const uint32_t q_v2_off = hk * 32u + lane;
    const uint32_t k_v2_off = 512u + hk * 32u + lane;
    const uint32_t v_v2_off = 1024u + hv * 32u + (dv0 >> 2u);
    const uint32_t y_v2_off = hv * 32u + (dv0 >> 2u);

    for (uint32_t t = 0u; t < p.S; ++t) {
        float g_l0 = 0.0f, beta_l0 = 0.0f;
        if (lane == 0u) {
            const float av = bf16_to_f32(a_buf[t * 32u + hv]) + dt_b;
            const float sp = (av > 20.0f) ? av : fast_log1pf(fast_expf(av));
            g_l0 = fast_expf(neg_exp_A * sp);
            const float bv = bf16_to_f32(b_buf[t * 32u + hv]);
            beta_l0 = 1.0f / (1.0f + fast_expf(-bv));
        }
        const float g = wave32_shfl(g_l0, 0u);
        const float beta = wave32_shfl(beta_l0, 0u);

        const uint32_t t_v2 = t * 2048u;
        const u32x2 kv = qkv_v2[t_v2 + k_v2_off];
        const u32x2 vv = qkv_v2[t_v2 + v_v2_off];

        const float k0 = u32_to_f32((kv.x & 0xffffu) << 16u);
        const float k1 = u32_to_f32(kv.x & 0xffff0000u);
        const float k2 = u32_to_f32((kv.y & 0xffffu) << 16u);
        const float k3 = u32_to_f32(kv.y & 0xffff0000u);

        const float v0 = u32_to_f32((vv.x & 0xffffu) << 16u);
        const float v1 = u32_to_f32(vv.x & 0xffff0000u);
        const float v2 = u32_to_f32((vv.y & 0xffffu) << 16u);
        const float v3 = u32_to_f32(vv.y & 0xffff0000u);

        a *= g; b *= g; c *= g; d *= g;

        const float da = (v0 - wave32_sum(fma_f32(a.x, k0, fma_f32(a.y, k1, fma_f32(a.z, k2, a.w * k3))), lane)) * beta;
        const float db = (v1 - wave32_sum(fma_f32(b.x, k0, fma_f32(b.y, k1, fma_f32(b.z, k2, b.w * k3))), lane)) * beta;
        const float dc = (v2 - wave32_sum(fma_f32(c.x, k0, fma_f32(c.y, k1, fma_f32(c.z, k2, c.w * k3))), lane)) * beta;
        const float dd = (v3 - wave32_sum(fma_f32(d.x, k0, fma_f32(d.y, k1, fma_f32(d.z, k2, d.w * k3))), lane)) * beta;

        a.x = fma_f32(k0, da, a.x); a.y = fma_f32(k1, da, a.y); a.z = fma_f32(k2, da, a.z); a.w = fma_f32(k3, da, a.w);
        b.x = fma_f32(k0, db, b.x); b.y = fma_f32(k1, db, b.y); b.z = fma_f32(k2, db, b.z); b.w = fma_f32(k3, db, b.w);
        c.x = fma_f32(k0, dc, c.x); c.y = fma_f32(k1, dc, c.y); c.z = fma_f32(k2, dc, c.z); c.w = fma_f32(k3, dc, c.w);
        d.x = fma_f32(k0, dd, d.x); d.y = fma_f32(k1, dd, d.y); d.z = fma_f32(k2, dd, d.z); d.w = fma_f32(k3, dd, d.w);

        if (do_y) {
            const u32x2 qv = qkv_v2[t_v2 + q_v2_off];
            const float q0 = u32_to_f32((qv.x & 0xffffu) << 16u);
            const float q1 = u32_to_f32(qv.x & 0xffff0000u);
            const float q2 = u32_to_f32((qv.y & 0xffffu) << 16u);
            const float q3 = u32_to_f32(qv.y & 0xffff0000u);
            const float ya = wave32_sum(fma_f32(a.x, q0, fma_f32(a.y, q1, fma_f32(a.z, q2, a.w * q3))), lane);
            const float yb = wave32_sum(fma_f32(b.x, q0, fma_f32(b.y, q1, fma_f32(b.z, q2, b.w * q3))), lane);
            const float yc = wave32_sum(fma_f32(c.x, q0, fma_f32(c.y, q1, fma_f32(c.z, q2, c.w * q3))), lane);
            const float yd = wave32_sum(fma_f32(d.x, q0, fma_f32(d.y, q1, fma_f32(d.z, q2, d.w * q3))), lane);
            if (lane == 0u) {
                y_v2[t * 1024u + y_v2_off] = (u32x2){ pack2_bf16(ya, yb), pack2_bf16(yc, yd) };
            }
        }
    }

    if (do_st) {
        g_f32x4_p st_out = (g_f32x4_p)p.state_out_addr;
        st_out[st0 +  0u] = a;
        st_out[st0 + 32u] = b;
        st_out[st0 + 64u] = c;
        st_out[st0 + 96u] = d;
    }
}

// ============================================================================
// 8. GFX1200 BF16 WMMA 16x16x16 Hardware Probe (`v_wmma_f32_16x16x16_bf16`)
//    Loads 8 BF16 elements per lane for A and B (32 lanes x 8 = 256 = 16x16)
//    and writes 8 FP32 accumulator elements per lane to C[32 * 8]!
//    Grid: (1, 1, 1), Block: (32, 1, 1)
// ============================================================================
typedef struct {
    uint64_t a_addr;
    uint64_t b_addr;
    uint64_t c_addr;
    uint32_t flags;
    uint32_t _pad0;
} WmmaProbeArgs;

__attribute__((amdgpu_kernel))
void amd_wmma_bf16_probe(WmmaProbeArgs p) {
    const uint32_t lane = __builtin_amdgcn_workitem_id_x() & 31u;
    g_cu16_p a_b = (g_cu16_p)p.a_addr;
    g_cu16_p b_b = (g_cu16_p)p.b_addr;
    g_f32_p c_b = (g_f32_p)p.c_addr;

    i16x8 va;
    i16x8 vb;
    for (uint32_t i = 0u; i < 8u; ++i) {
        va[i] = (short)a_b[lane * 8u + i];
        vb[i] = (short)b_b[lane * 8u + i];
    }
    f32x8 vc = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    vc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(va, vb, vc);
    for (uint32_t i = 0u; i < 8u; ++i) {
        c_b[lane * 8u + i] = vc[i];
    }
}

// ============================================================================
// Exact range-reduced sinf/cosf for RoPE (zero libm, <=2 ULP across 131K positions)
// ============================================================================
static const float ROPE_INV_FREQ_10M[32] = {
    1.000000000e+00f, 6.042963862e-01f, 3.651741147e-01f, 2.206734121e-01f,
    1.333521456e-01f, 8.058422059e-02f, 4.869675264e-02f, 2.942727134e-02f,
    1.778279431e-02f, 1.074607857e-02f, 6.493816152e-03f, 3.924189601e-03f,
    2.371373819e-03f, 1.433012541e-03f, 8.659643354e-04f, 5.232990952e-04f,
    3.162277571e-04f, 1.910952997e-04f, 1.154782003e-04f, 6.978306192e-05f,
    4.216964953e-05f, 2.548296834e-05f, 1.539926598e-05f, 9.305720596e-06f,
    5.623413472e-06f, 3.398208264e-06f, 2.053525122e-06f, 1.240937763e-06f,
    7.498941841e-07f, 4.531583500e-07f, 2.738419767e-07f, 1.654817083e-07f,
};

static inline void fast_sincosf(float x, float* out_s, float* out_c) {
    // Cody-Waite reduction to [-pi/4, pi/4] modulo pi/2
    const float inv_pio2 = 0.636619772367581343f;
    float qf = __builtin_rintf(x * inv_pio2);
    int32_t q = (int32_t)qf;
    // 3-piece pi/2 for high-pos precision (up to pos=1M!)
    float r = fma_f32(qf, -1.5707962512969971f, x);
    r = fma_f32(qf, -7.549789415861596e-8f, r);
    r = fma_f32(qf, -5.390302529957765e-15f, r);
    float r2 = r * r;
    // Cephes degree-9 sin(r) and degree-8 cos(r) on [-pi/4, pi/4] (<= 1 ULP)
    float s = fma_f32(fma_f32(fma_f32(fma_f32(2.75573143e-6f, r2, -1.98412698e-4f), r2, 8.33333333e-3f), r2, -1.66666667e-1f), r2 * r, r);
    float c = fma_f32(fma_f32(fma_f32(fma_f32(2.44331571e-5f, r2, -1.38873163e-3f), r2, 4.16666457e-2f), r2, -0.5f), r2, 1.0f);
    uint32_t quad = ((uint32_t)q) & 3u;
    float sin_v = (quad & 1u) ? c : s;
    float cos_v = (quad & 1u) ? s : c;
    if (quad >= 2u) sin_v = -sin_v;
    if (quad == 1u || quad == 2u) cos_v = -cos_v;
    *out_s = sin_v;
    *out_c = cos_v;
}

static inline float fast_powf_pos(float base, float exp_v) {
    return fast_expf(exp_v * (__builtin_log2f(base) * 0.6931471805599453f));
}

// ============================================================================
// 9. Fused HC Group RMSNorm (mode 0) + Up-Proj (mode 1) + Combine (mode 2)
//    Matching abi.Qwen4HcFuseArgs
// ============================================================================
typedef struct {
    uint64_t a_addr;
    uint64_t b_addr;
    uint64_t c_addr;
    uint64_t d_addr;
    uint64_t e_addr;
    uint64_t f_addr;
    uint32_t dim;
    uint32_t lowrank;
    float eps;
    uint32_t mode;
} HcFuseArgs;

static __attribute__((address_space(3), loader_uninitialized)) float g_hc_lds[4];

__attribute__((amdgpu_kernel))
void amd_hc_fuse(HcFuseArgs p) {
    const uint32_t tid = __builtin_amdgcn_workitem_id_x();
    const uint32_t sg = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t s = __builtin_amdgcn_workgroup_id_y();

    if (p.mode == 0u) {
        // Grid: (4, S, 1), Block: (128, 1, 1), 16 BF16 = 2 u32x4 per thread
        const uint32_t ch = __builtin_amdgcn_workgroup_id_x();
        const uint32_t v4_dim = p.dim >> 3u; // 256
        g_cu32x4_p xv4 = (g_cu32x4_p)p.a_addr;
        g_cu32x4_p nw = (g_cu32x4_p)p.b_addr;
        g_u32x4_p ov4 = (g_u32x4_p)p.c_addr;
        const uint64_t base = (uint64_t)(s * 4u + ch) * v4_dim;
        const uint64_t w_base = (uint64_t)ch * v4_dim;

        float sq = 0.0f;
        for (uint32_t vi = tid; vi < v4_dim; vi += 128u) {
            const u32x4 v = xv4[base + vi];
            float a0 = u32_to_f32((v.x & 0xffffu) << 16u), a1 = u32_to_f32(v.x & 0xffff0000u);
            float a2 = u32_to_f32((v.y & 0xffffu) << 16u), a3 = u32_to_f32(v.y & 0xffff0000u);
            float a4 = u32_to_f32((v.z & 0xffffu) << 16u), a5 = u32_to_f32(v.z & 0xffff0000u);
            float a6 = u32_to_f32((v.w & 0xffffu) << 16u), a7 = u32_to_f32(v.w & 0xffff0000u);
            sq += ((a0*a0 + a1*a1) + (a2*a2 + a3*a3)) + ((a4*a4 + a5*a5) + (a6*a6 + a7*a7));
        }
        sq = wave32_sum(sq, lane);
        if (lane == 0u) g_hc_lds[sg] = sq;
        wg_barrier();
        const float sum_sq = (g_hc_lds[0] + g_hc_lds[1]) + (g_hc_lds[2] + g_hc_lds[3]);
        const float inv_r = fast_rsqrtf(sum_sq / (float)p.dim + p.eps);

        for (uint32_t vi = tid; vi < v4_dim; vi += 128u) {
            const u32x4 v = xv4[base + vi];
            const u32x4 w = nw[w_base + vi];
            ov4[base + vi] = (u32x4){
                pack2_bf16((u32_to_f32((v.x & 0xffffu) << 16u) * inv_r) * u32_to_f32((w.x & 0xffffu) << 16u),
                           (u32_to_f32(v.x & 0xffff0000u)      * inv_r) * u32_to_f32(w.x & 0xffff0000u)),
                pack2_bf16((u32_to_f32((v.y & 0xffffu) << 16u) * inv_r) * u32_to_f32((w.y & 0xffffu) << 16u),
                           (u32_to_f32(v.y & 0xffff0000u)      * inv_r) * u32_to_f32(w.y & 0xffff0000u)),
                pack2_bf16((u32_to_f32((v.z & 0xffffu) << 16u) * inv_r) * u32_to_f32((w.z & 0xffffu) << 16u),
                           (u32_to_f32(v.z & 0xffff0000u)      * inv_r) * u32_to_f32(w.z & 0xffff0000u)),
                pack2_bf16((u32_to_f32((v.w & 0xffffu) << 16u) * inv_r) * u32_to_f32((w.w & 0xffffu) << 16u),
                           (u32_to_f32(v.w & 0xffff0000u)      * inv_r) * u32_to_f32(w.w & 0xffff0000u)),
            };
        }
    } else if (p.mode == 1u) {
        // Grid: (ceil(dim/4), S, 1), Block: (128, 1, 1)
        const uint32_t d = __builtin_amdgcn_workgroup_id_x() * 4u + sg;
        if (d >= p.dim) return;
        const u32x4 xv = ((g_cu32x4_p)p.a_addr)[s * 32u + lane];
        const float x0 = u32_to_f32((xv.x & 0xffffu) << 16u), x1 = u32_to_f32(xv.x & 0xffff0000u);
        const float x2 = u32_to_f32((xv.y & 0xffffu) << 16u), x3 = u32_to_f32(xv.y & 0xffff0000u);
        const float x4 = u32_to_f32((xv.z & 0xffffu) << 16u), x5 = u32_to_f32(xv.z & 0xffff0000u);
        const float x6 = u32_to_f32((xv.w & 0xffffu) << 16u), x7 = u32_to_f32(xv.w & 0xffff0000u);
        const float xsum = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));

        g_cu32x2_p w_v2 = (g_cu32x2_p)p.b_addr;
        g_cu16_p s_buf = (g_cu16_p)p.c_addr;
        g_cu16_p b_buf = (g_cu16_p)p.d_addr;
        g_cu16_p norm_buf = (g_cu16_p)p.e_addr;
        const uint32_t g = lane >> 3u;

        float mixed_acc = 0.0f;
        for (uint32_t c = 0u; c < 4u; ++c) {
            const uint32_t row = c * p.dim + d;
            const u32x2 ww = w_v2[(uint64_t)row * 32u + lane];
            const float sc = bf16_to_f32(s_buf[(uint64_t)row * 4u + g]);
            const float bi = bf16_to_f32(b_buf[(uint64_t)row * 4u + g]);
            float dot = 0.0f;
            dot = fma_f32(x0, (float)((ww.x >> 0u)  & 0xffu), dot);
            dot = fma_f32(x1, (float)((ww.x >> 8u)  & 0xffu), dot);
            dot = fma_f32(x2, (float)((ww.x >> 16u) & 0xffu), dot);
            dot = fma_f32(x3, (float)((ww.x >> 24u) & 0xffu), dot);
            dot = fma_f32(x4, (float)((ww.y >> 0u)  & 0xffu), dot);
            dot = fma_f32(x5, (float)((ww.y >> 8u)  & 0xffu), dot);
            dot = fma_f32(x6, (float)((ww.y >> 16u) & 0xffu), dot);
            dot = fma_f32(x7, (float)((ww.y >> 24u) & 0xffu), dot);
            const float u_val = wave32_sum(fma_f32(dot, sc, xsum * bi), lane);
            if (lane == 0u) {
                const float u_bf = bf16_to_f32(f32_to_bf16(u_val));
                const float sig_u = 1.0f / (1.0f + fast_expf(-u_bf));
                const float n_val = bf16_to_f32(norm_buf[(uint64_t)s * (4u * p.dim) + row]);
                mixed_acc = fma_f32(sig_u, n_val, mixed_acc);
            }
        }
        if (lane == 0u) {
            ((g_u16_p)p.f_addr)[(uint64_t)s * p.dim + d] = f32_to_bf16(mixed_acc * 0.25f);
        }
    } else if (p.mode == 2u) {
        const uint32_t d = __builtin_amdgcn_workgroup_id_x() * 128u + tid;
        if (d >= p.dim) return;
        g_cu16_p up_buf = (g_cu16_p)p.a_addr;
        g_cu16_p norm_buf = (g_cu16_p)p.e_addr;
        const uint64_t base = (uint64_t)s * (4u * p.dim) + d;
        float acc = 0.0f;
        for (uint32_t c = 0u; c < 4u; ++c) {
            const uint64_t off = base + (uint64_t)c * p.dim;
            const float u = bf16_to_f32(up_buf[off]);
            const float n = bf16_to_f32(norm_buf[off]);
            acc = fma_f32(1.0f / (1.0f + fast_expf(-u)), n, acc);
        }
        ((g_u16_p)p.f_addr)[(uint64_t)s * p.dim + d] = f32_to_bf16(acc * 0.25f);
    } else if (p.mode == 3u) {
        // S=2 dual-token HC up-mix: loads hc.up weights ONCE for both s=0 and s=1!
        // Grid: (ceil(dim/4), 1, 1), Block: (128, 1, 1)
        const uint32_t d = __builtin_amdgcn_workgroup_id_x() * 4u + sg;
        if (d >= p.dim) return;
        const u32x4 xv0 = ((g_cu32x4_p)p.a_addr)[0u * 32u + lane];
        const u32x4 xv1 = ((g_cu32x4_p)p.a_addr)[1u * 32u + lane];
        const float a0 = u32_to_f32((xv0.x & 0xffffu) << 16u), a1 = u32_to_f32(xv0.x & 0xffff0000u);
        const float a2 = u32_to_f32((xv0.y & 0xffffu) << 16u), a3 = u32_to_f32(xv0.y & 0xffff0000u);
        const float a4 = u32_to_f32((xv0.z & 0xffffu) << 16u), a5 = u32_to_f32(xv0.z & 0xffff0000u);
        const float a6 = u32_to_f32((xv0.w & 0xffffu) << 16u), a7 = u32_to_f32(xv0.w & 0xffff0000u);
        const float xsum0 = ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7));

        const float b0 = u32_to_f32((xv1.x & 0xffffu) << 16u), b1 = u32_to_f32(xv1.x & 0xffff0000u);
        const float b2 = u32_to_f32((xv1.y & 0xffffu) << 16u), b3 = u32_to_f32(xv1.y & 0xffff0000u);
        const float b4 = u32_to_f32((xv1.z & 0xffffu) << 16u), b5 = u32_to_f32(xv1.z & 0xffff0000u);
        const float b6 = u32_to_f32((xv1.w & 0xffffu) << 16u), b7 = u32_to_f32(xv1.w & 0xffff0000u);
        const float xsum1 = ((b0 + b1) + (b2 + b3)) + ((b4 + b5) + (b6 + b7));

        g_cu32x2_p w_v2 = (g_cu32x2_p)p.b_addr;
        g_cu16_p s_buf = (g_cu16_p)p.c_addr;
        g_cu16_p b_buf = (g_cu16_p)p.d_addr;
        g_cu16_p norm_buf = (g_cu16_p)p.e_addr;
        const uint32_t g = lane >> 3u;

        float mixed0 = 0.0f;
        float mixed1 = 0.0f;
        for (uint32_t c = 0u; c < 4u; ++c) {
            const uint32_t row = c * p.dim + d;
            const u32x2 ww = w_v2[(uint64_t)row * 32u + lane];
            const float sc = bf16_to_f32(s_buf[(uint64_t)row * 4u + g]);
            const float bi = bf16_to_f32(b_buf[(uint64_t)row * 4u + g]);
            const float w0 = (float)((ww.x >> 0u) & 0xffu);
            const float w1 = (float)((ww.x >> 8u) & 0xffu);
            const float w2 = (float)((ww.x >> 16u) & 0xffu);
            const float w3 = (float)((ww.x >> 24u) & 0xffu);
            const float w4 = (float)((ww.y >> 0u) & 0xffu);
            const float w5 = (float)((ww.y >> 8u) & 0xffu);
            const float w6 = (float)((ww.y >> 16u) & 0xffu);
            const float w7 = (float)((ww.y >> 24u) & 0xffu);

            float d0 = 0.0f;
            d0 = fma_f32(a0, w0, d0); d0 = fma_f32(a1, w1, d0);
            d0 = fma_f32(a2, w2, d0); d0 = fma_f32(a3, w3, d0);
            d0 = fma_f32(a4, w4, d0); d0 = fma_f32(a5, w5, d0);
            d0 = fma_f32(a6, w6, d0); d0 = fma_f32(a7, w7, d0);

            float d1 = 0.0f;
            d1 = fma_f32(b0, w0, d1); d1 = fma_f32(b1, w1, d1);
            d1 = fma_f32(b2, w2, d1); d1 = fma_f32(b3, w3, d1);
            d1 = fma_f32(b4, w4, d1); d1 = fma_f32(b5, w5, d1);
            d1 = fma_f32(b6, w6, d1); d1 = fma_f32(b7, w7, d1);

            const float u0 = wave32_sum(fma_f32(d0, sc, xsum0 * bi), lane);
            const float u1 = wave32_sum(fma_f32(d1, sc, xsum1 * bi), lane);
            if (lane == 0u) {
                const float u0_bf = bf16_to_f32(f32_to_bf16(u0));
                const float u1_bf = bf16_to_f32(f32_to_bf16(u1));
                mixed0 = fma_f32(1.0f / (1.0f + fast_expf(-u0_bf)), bf16_to_f32(norm_buf[row]), mixed0);
                mixed1 = fma_f32(1.0f / (1.0f + fast_expf(-u1_bf)), bf16_to_f32(norm_buf[(uint64_t)(4u * p.dim) + row]), mixed1);
            }
        }
        if (lane == 0u) {
            ((g_u16_p)p.f_addr)[d] = f32_to_bf16(mixed0 * 0.25f);
            ((g_u16_p)p.f_addr)[(uint64_t)p.dim + d] = f32_to_bf16(mixed1 * 0.25f);
        }
    }
}

// ============================================================================
// 10. PLE Gate (mode 0) & Causal Conv1d (mode 1) (matching abi.Qwen4PlePostArgs)
// ============================================================================
typedef struct {
    uint64_t a_addr;
    uint64_t b_addr;
    uint64_t c_addr;
    uint64_t d_addr;
    uint64_t e_addr;
    uint64_t f_addr;
    uint64_t g_addr;
    uint64_t h_addr;
    uint32_t dim;
    uint32_t S;
    float eps;
    uint32_t mode;
} PlePostArgs;

static __attribute__((address_space(3), loader_uninitialized)) float g_ple_lds[32];

__attribute__((amdgpu_kernel))
void amd_ple_gate(PlePostArgs p) {
    // Grid: (4, S, 1), Block: (256, 1, 1)
    const uint32_t c = __builtin_amdgcn_workgroup_id_x();
    const uint32_t s = __builtin_amdgcn_workgroup_id_y();
    const uint32_t tid = __builtin_amdgcn_workitem_id_x();
    const uint32_t sg = tid >> 5u;
    const uint32_t lane = tid & 31u;

    g_cu16_p key_b = (g_cu16_p)p.a_addr;
    g_cu16_p hyp_b = (g_cu16_p)p.b_addr;
    g_cu16_p val_b = (g_cu16_p)p.c_addr;
    g_cu16_p nk_b = (g_cu16_p)p.d_addr;
    g_cu16_p nq_b = (g_cu16_p)p.e_addr;
    g_cu16_p nc_b = (g_cu16_p)p.f_addr;
    g_u16_p gated_b = (g_u16_p)p.g_addr;
    g_u16_p cin_b = (g_u16_p)p.h_addr;

    const uint64_t hc_off = (uint64_t)s * (4u * p.dim) + (uint64_t)c * p.dim;
    const uint64_t v_off = (uint64_t)s * p.dim;

    float k_sq = 0.0f, q_sq = 0.0f;
    for (uint32_t d = tid; d < p.dim; d += 256u) {
        const float kv = bf16_to_f32(key_b[hc_off + d]);
        const float qv = bf16_to_f32(hyp_b[hc_off + d]);
        k_sq = fma_f32(kv, kv, k_sq);
        q_sq = fma_f32(qv, qv, q_sq);
    }
    k_sq = wave32_sum(k_sq, lane);
    q_sq = wave32_sum(q_sq, lane);
    if (lane == 0u) {
        g_ple_lds[sg] = k_sq;
        g_ple_lds[8u + sg] = q_sq;
    }
    wg_barrier();
    float k_tot = 0.0f, q_tot = 0.0f;
    for (uint32_t i = 0u; i < 8u; ++i) { k_tot += g_ple_lds[i]; q_tot += g_ple_lds[8u + i]; }
    const float inv_k = fast_rsqrtf(k_tot / (float)p.dim + p.eps);
    const float inv_q = fast_rsqrtf(q_tot / (float)p.dim + p.eps);

    float gdot = 0.0f;
    for (uint32_t d = tid; d < p.dim; d += 256u) {
        const float kn = bf16_to_f32(f32_to_bf16((bf16_to_f32(key_b[hc_off + d]) * inv_k) * bf16_to_f32(nk_b[c * p.dim + d])));
        const float qn = bf16_to_f32(f32_to_bf16((bf16_to_f32(hyp_b[hc_off + d]) * inv_q) * bf16_to_f32(nq_b[c * p.dim + d])));
        gdot = fma_f32(kn, qn, gdot);
    }
    gdot = wave32_sum(gdot, lane);
    if (lane == 0u) g_ple_lds[16u + sg] = gdot;
    wg_barrier();
    float d_tot = 0.0f;
    for (uint32_t i = 0u; i < 8u; ++i) d_tot += g_ple_lds[16u + i];
    const float g = d_tot * fast_rsqrtf((float)p.dim);
    const float sgn = (g > 0.0f) ? 1.0f : ((g < 0.0f) ? -1.0f : 0.0f);
    const float abs_g = (g < 0.0f) ? -g : g;
    const float clamped_g = (abs_g > 1e-6f) ? abs_g : 1e-6f;
    const float sg_val = __builtin_sqrtf(clamped_g) * sgn;
    const float gate = 1.0f / (1.0f + fast_expf(-sg_val));

    float sc_sq = 0.0f;
    for (uint32_t d = tid; d < p.dim; d += 256u) {
        const float gv = bf16_to_f32(f32_to_bf16(gate * bf16_to_f32(val_b[v_off + d])));
        gated_b[hc_off + d] = f32_to_bf16(gv);
        sc_sq = fma_f32(gv, gv, sc_sq);
    }
    sc_sq = wave32_sum(sc_sq, lane);
    if (lane == 0u) g_ple_lds[24u + sg] = sc_sq;
    wg_barrier();
    float c_tot = 0.0f;
    for (uint32_t i = 0u; i < 8u; ++i) c_tot += g_ple_lds[24u + i];
    const float inv_c = fast_rsqrtf(c_tot / (float)p.dim + p.eps);

    for (uint32_t d = tid; d < p.dim; d += 256u) {
        const float gv = bf16_to_f32(gated_b[hc_off + d]);
        cin_b[hc_off + d] = f32_to_bf16((gv * inv_c) * bf16_to_f32(nc_b[c * p.dim + d]));
    }
}

__attribute__((amdgpu_kernel))
void amd_ple_conv(PlePostArgs p) {
    // Grid: (ceil(HC_DIM/256), 1, 1), Block: (256, 1, 1)
    const uint32_t ch = __builtin_amdgcn_workgroup_id_x() * 256u + __builtin_amdgcn_workitem_id_x();
    if (ch >= p.dim) return;
    const uint32_t C = p.dim;
    g_u16_p st = (g_u16_p)p.e_addr;
    float st0 = bf16_to_f32(st[0u * C + ch]), st1 = bf16_to_f32(st[1u * C + ch]), st2 = bf16_to_f32(st[2u * C + ch]);
    float st3 = bf16_to_f32(st[3u * C + ch]), st4 = bf16_to_f32(st[4u * C + ch]), st5 = bf16_to_f32(st[5u * C + ch]);
    float st6 = bf16_to_f32(st[6u * C + ch]), st7 = bf16_to_f32(st[7u * C + ch]), st8 = bf16_to_f32(st[8u * C + ch]);

    const uint32_t save_hist = (p.f_addr != 0ull) ? 1u : 0u;
    g_u16_p hb = (g_u16_p)p.f_addr;
    if (save_hist) {
        hb[0u * C + ch] = f32_to_bf16(st0); hb[1u * C + ch] = f32_to_bf16(st1); hb[2u * C + ch] = f32_to_bf16(st2);
        hb[3u * C + ch] = f32_to_bf16(st3); hb[4u * C + ch] = f32_to_bf16(st4); hb[5u * C + ch] = f32_to_bf16(st5);
        hb[6u * C + ch] = f32_to_bf16(st6); hb[7u * C + ch] = f32_to_bf16(st7); hb[8u * C + ch] = f32_to_bf16(st8);
    }

    g_cu16_p cw = (g_cu16_p)p.d_addr;
    const float w0 = bf16_to_f32(cw[ch * 4u + 0u]), w1 = bf16_to_f32(cw[ch * 4u + 1u]);
    const float w2 = bf16_to_f32(cw[ch * 4u + 2u]), w3 = bf16_to_f32(cw[ch * 4u + 3u]);

    g_cu16_p cin = (g_cu16_p)p.a_addr;
    g_cu16_p gated = (g_cu16_p)p.b_addr;
    g_u16_p hyp = (g_u16_p)p.c_addr;

    for (uint32_t s = 0u; s < p.S; ++s) {
        const uint16_t raw = cin[(uint64_t)s * C + ch];
        const float x = bf16_to_f32(raw);
        if (save_hist) hb[(uint64_t)(9u + s) * C + ch] = raw;
        const float csum = fma_f32(st0, w0, fma_f32(st3, w1, fma_f32(st6, w2, x * w3)));
        const float c_silu = csum / (1.0f + fast_expf(-csum));
        const float ple_val = bf16_to_f32(gated[(uint64_t)s * C + ch]) + c_silu;
        const float hv = bf16_to_f32(hyp[(uint64_t)s * C + ch]);
        hyp[(uint64_t)s * C + ch] = f32_to_bf16(hv + ple_val);
        st0 = st1; st1 = st2; st2 = st3; st3 = st4; st4 = st5; st5 = st6; st6 = st7; st7 = st8; st8 = x;
    }

    st[0u * C + ch] = f32_to_bf16(st0); st[1u * C + ch] = f32_to_bf16(st1); st[2u * C + ch] = f32_to_bf16(st2);
    st[3u * C + ch] = f32_to_bf16(st3); st[4u * C + ch] = f32_to_bf16(st4); st[5u * C + ch] = f32_to_bf16(st5);
    st[6u * C + ch] = f32_to_bf16(st6); st[7u * C + ch] = f32_to_bf16(st7); st[8u * C + ch] = f32_to_bf16(st8);
}

// ============================================================================
// 11. GDN Fused Conv1d (k=4) + SiLU + Q/K L2 Norm (matching abi.Qwen4GdnConvArgs)
//     Grid: (64, 1, 1), Block: (128, 1, 1)
// ============================================================================
typedef struct {
    uint64_t x_addr;
    uint64_t state_addr;
    uint64_t w_addr;
    uint64_t out_addr;
    uint64_t hist_addr;
    uint32_t C;
    uint32_t key_dim;
    uint32_t S;
    float eps;
    uint32_t mode;
    uint32_t _pad0;
} GdnConvArgs;

static __attribute__((address_space(3), loader_uninitialized)) float g_gdn_conv_lds[4];

__attribute__((amdgpu_kernel))
void amd_gdn_conv(GdnConvArgs p) {
    const uint32_t wg = __builtin_amdgcn_workgroup_id_x();
    const uint32_t tid = __builtin_amdgcn_workitem_id_x();
    const uint32_t sg = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t c = wg * 128u + tid;
    if (c >= p.C) return;

    g_u16_p st = (g_u16_p)p.state_addr;
    float s0 = bf16_to_f32(st[0u * p.C + c]);
    float s1 = bf16_to_f32(st[1u * p.C + c]);
    float s2 = bf16_to_f32(st[2u * p.C + c]);

    const uint32_t save_hist = (p.hist_addr != 0ull) ? 1u : 0u;
    g_u16_p hb = (g_u16_p)p.hist_addr;
    if (save_hist) {
        hb[0u * p.C + c] = f32_to_bf16(s0);
        hb[1u * p.C + c] = f32_to_bf16(s1);
        hb[2u * p.C + c] = f32_to_bf16(s2);
    }

    const u32x2 wv = ((g_cu32x2_p)p.w_addr)[c];
    const float w0 = u32_to_f32((wv.x & 0xffffu) << 16u);
    const float w1 = u32_to_f32(wv.x & 0xffff0000u);
    const float w2 = u32_to_f32((wv.y & 0xffffu) << 16u);
    const float w3 = u32_to_f32(wv.y & 0xffff0000u);

    g_cu16_p xb = (g_cu16_p)p.x_addr;
    g_u16_p ob = (g_u16_p)p.out_addr;
    const uint32_t do_norm = (wg < 32u) ? 1u : 0u;
    const float head_scale = (wg < 16u) ? 0.08838834764831845f : 1.0f;

    for (uint32_t s = 0u; s < p.S; ++s) {
        const uint16_t raw = xb[(uint64_t)s * p.C + c];
        const float x = bf16_to_f32(raw);
        if (save_hist) hb[(uint64_t)(3u + s) * p.C + c] = raw;
        const float csum = fma_f32(s0, w0, fma_f32(s1, w1, fma_f32(s2, w2, x * w3)));
        const float y = csum / (1.0f + fast_expf(-csum));
        const uint16_t y_b16 = f32_to_bf16(y);

        if (do_norm) {
            const float yf = bf16_to_f32(y_b16);
            const float wsum = wave32_sum(yf * yf, lane);
            if (lane == 0u) g_gdn_conv_lds[sg] = wsum;
            wg_barrier();
            const float sum_sq = (g_gdn_conv_lds[0] + g_gdn_conv_lds[1]) + (g_gdn_conv_lds[2] + g_gdn_conv_lds[3]);
            const float sc = fast_rsqrtf(sum_sq + p.eps) * head_scale;
            ob[(uint64_t)s * p.C + c] = f32_to_bf16(yf * sc);
            wg_barrier();
        } else {
            ob[(uint64_t)s * p.C + c] = y_b16;
        }
        s0 = s1; s1 = s2; s2 = x;
    }

    st[0u * p.C + c] = f32_to_bf16(s0);
    st[1u * p.C + c] = f32_to_bf16(s1);
    st[2u * p.C + c] = f32_to_bf16(s2);
}

// ============================================================================
// 12. GDN Gated RMSNorm (1 wave32 = 1 head of 128 elems, ZERO LDS!)
//     Grid: (32, S, 1), Block: (32, 1, 1)
// ============================================================================
typedef struct {
    uint64_t x_addr;
    uint64_t z_addr;
    uint64_t w_addr;
    uint64_t out_addr;
    float eps;
    uint32_t _pad0;
} RmsNormGatedArgs;

__attribute__((amdgpu_kernel))
void amd_rmsnorm_gated(RmsNormGatedArgs p) {
    const uint32_t h = __builtin_amdgcn_workgroup_id_x();
    const uint32_t s = __builtin_amdgcn_workgroup_id_y();
    const uint32_t lane = __builtin_amdgcn_workitem_id_x() & 31u;
    const uint64_t v2_idx = (uint64_t)s * 1024u + (uint64_t)h * 32u + lane;

    const u32x2 xv = ((g_cu32x2_p)p.x_addr)[v2_idx];
    const float x0 = u32_to_f32((xv.x & 0xffffu) << 16u);
    const float x1 = u32_to_f32(xv.x & 0xffff0000u);
    const float x2 = u32_to_f32((xv.y & 0xffffu) << 16u);
    const float x3 = u32_to_f32(xv.y & 0xffff0000u);

    const float sum_sq = wave32_sum((x0*x0 + x1*x1) + (x2*x2 + x3*x3), lane);
    const float inv_r = fast_rsqrtf(sum_sq * (1.0f / 128.0f) + p.eps);

    const u32x2 wv = ((g_cu32x2_p)p.w_addr)[lane];
    const u32x2 zv = ((g_cu32x2_p)p.z_addr)[v2_idx];

    const float n0 = bf16_to_f32(f32_to_bf16((x0 * inv_r) * u32_to_f32((wv.x & 0xffffu) << 16u)));
    const float n1 = bf16_to_f32(f32_to_bf16((x1 * inv_r) * u32_to_f32(wv.x & 0xffff0000u)));
    const float n2 = bf16_to_f32(f32_to_bf16((x2 * inv_r) * u32_to_f32((wv.y & 0xffffu) << 16u)));
    const float n3 = bf16_to_f32(f32_to_bf16((x3 * inv_r) * u32_to_f32(wv.y & 0xffff0000u)));

    const float z0 = u32_to_f32((zv.x & 0xffffu) << 16u);
    const float z1 = u32_to_f32(zv.x & 0xffff0000u);
    const float z2 = u32_to_f32((zv.y & 0xffffu) << 16u);
    const float z3 = u32_to_f32(zv.y & 0xffff0000u);

    ((g_u32x2_p)p.out_addr)[v2_idx] = (u32x2){
        pack2_bf16(n0 / (1.0f + fast_expf(-z0)), n1 / (1.0f + fast_expf(-z1))),
        pack2_bf16(n2 / (1.0f + fast_expf(-z2)), n3 / (1.0f + fast_expf(-z3))),
    };
}

// ============================================================================
// 13. FullAttention Q/K RMSNorm + Partial NeoX RoPE (64d) + Q8_0 KV Write
//     Grid: (20, S, 1), Block: (256, 1, 1) (matching abi.Qwen4AttnQkRopeQ8Args)
// ============================================================================
typedef struct {
    uint64_t qg_in_addr;
    uint64_t k_in_addr;
    uint64_t v_in_addr;
    uint64_t q_norm_addr;
    uint64_t k_norm_addr;
    uint64_t q_out_addr;
    uint64_t k_cache_addr;
    uint64_t v_cache_addr;
    uint64_t k_scale_addr;
    uint64_t v_scale_addr;
    uint32_t pos0;
    uint32_t max_ctx;
    float rope_theta;
    float eps;
    uint64_t pos_addr;
} AttnQkRopeQ8Args;

static __attribute__((address_space(3), loader_uninitialized)) float g_qkr_lds[8];
static __attribute__((address_space(3), loader_uninitialized)) float g_qkr_val[256];

__attribute__((amdgpu_kernel))
void amd_attn_qk_rope_q8(AttnQkRopeQ8Args p) {
    const uint32_t wg = __builtin_amdgcn_workgroup_id_x();
    const uint32_t s = __builtin_amdgcn_workgroup_id_y();
    const uint32_t tid = __builtin_amdgcn_workitem_id_x();
    const uint32_t sg = tid >> 5u;
    const uint32_t lane = tid & 31u;

    const uint32_t base_pos = (p.pos_addr != 0ull) ? ((g_cu32_p)p.pos_addr)[0] : p.pos0;
    const uint32_t pos = base_pos + s;
    if (pos >= p.max_ctx) return;

    if (wg < 18u) {
        const uint32_t is_q = (wg < 16u) ? 1u : 0u;
        if (is_q && p.q_out_addr == 0ull) return;
        const uint32_t h = is_q ? wg : (wg - 16u);
        const float x = is_q
            ? bf16_to_f32(((g_cu16_p)p.qg_in_addr)[(uint64_t)s * 8192u + h * 512u + tid])
            : bf16_to_f32(((g_cu16_p)p.k_in_addr)[(uint64_t)s * 512u + h * 256u + tid]);
        const float nw = is_q
            ? bf16_to_f32(((g_cu16_p)p.q_norm_addr)[tid])
            : bf16_to_f32(((g_cu16_p)p.k_norm_addr)[tid]);

        const float wsum = wave32_sum(x * x, lane);
        if (lane == 0u) g_qkr_lds[sg] = wsum;
        wg_barrier();
        const float tot = (g_qkr_lds[0] + g_qkr_lds[1]) + (g_qkr_lds[2] + g_qkr_lds[3])
                        + (g_qkr_lds[4] + g_qkr_lds[5]) + (g_qkr_lds[6] + g_qkr_lds[7]);
        const float inv_r = fast_rsqrtf(tot * (1.0f / 256.0f) + p.eps);
        // Keep normalized Q/K in FP32 through RoPE rotation (matches CUDA qwen4_attn_qk_rope_q8!)
        const float normed = (x * inv_r) * nw;
        g_qkr_val[tid] = normed;
        wg_barrier();

        float out_v = normed;
        if (tid < 64u) {
            const uint32_t pair = tid & 31u;
            const float inv_freq = (p.rope_theta == 10000000.0f)
                ? ROPE_INV_FREQ_10M[pair]
                : (1.0f / fast_powf_pos(p.rope_theta, (float)(pair * 2u) * (1.0f / 64.0f)));
            float sin_a, cos_a;
            fast_sincosf((float)pos * inv_freq, &sin_a, &cos_a);
            const float x_lo = g_qkr_val[pair];
            const float x_hi = g_qkr_val[pair + 32u];
            out_v = (tid < 32u) ? fma_f32(x_lo, cos_a, -x_hi * sin_a) : fma_f32(x_lo, sin_a, x_hi * cos_a);
        }

        if (is_q) {
            ((g_u16_p)p.q_out_addr)[(uint64_t)s * 4096u + h * 256u + tid] = f32_to_bf16(out_v);
        } else {
            const float qv = is_finite_f32(out_v) ? out_v : 0.0f;
            const float am = wave32_max((qv < 0.0f) ? -qv : qv, lane);
            if (lane == 0u) g_qkr_lds[sg] = am;
            wg_barrier();
            float mx = g_qkr_lds[0];
            for (uint32_t i = 1u; i < 8u; ++i) mx = (g_qkr_lds[i] > mx) ? g_qkr_lds[i] : mx;
            const float sc = (mx > 0.0f && is_finite_f32(mx)) ? (mx / 127.0f) : 0.0f;
            const float inv_sc = (mx > 0.0f && is_finite_f32(mx)) ? (127.0f / mx) : 0.0f;
            int32_t q = is_finite_f32(qv * inv_sc) ? (int32_t)__builtin_rintf(qv * inv_sc) : 0;
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            const uint64_t slot = (uint64_t)h * p.max_ctx + pos;
            ((g_u8_p)p.k_cache_addr)[slot * 256u + tid] = (uint8_t)(int8_t)q;
            if (tid == 0u) ((g_f32_p)p.k_scale_addr)[slot] = sc;
        }
    } else {
        const uint32_t h = wg - 18u;
        const float v_raw = bf16_to_f32(((g_cu16_p)p.v_in_addr)[(uint64_t)s * 512u + h * 256u + tid]);
        const float v = is_finite_f32(v_raw) ? v_raw : 0.0f;
        const float am = wave32_max((v < 0.0f) ? -v : v, lane);
        if (lane == 0u) g_qkr_lds[sg] = am;
        wg_barrier();
        float mx = g_qkr_lds[0];
        for (uint32_t i = 1u; i < 8u; ++i) mx = (g_qkr_lds[i] > mx) ? g_qkr_lds[i] : mx;
        const float sc = (mx > 0.0f && is_finite_f32(mx)) ? (mx / 127.0f) : 0.0f;
        const float inv_sc = (mx > 0.0f && is_finite_f32(mx)) ? (127.0f / mx) : 0.0f;
        int32_t q = is_finite_f32(v * inv_sc) ? (int32_t)__builtin_rintf(v * inv_sc) : 0;
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        const uint64_t slot = (uint64_t)h * p.max_ctx + pos;
        ((g_u8_p)p.v_cache_addr)[slot * 256u + tid] = (uint8_t)(int8_t)q;
        if (tid == 0u) ((g_f32_p)p.v_scale_addr)[slot] = sc;
    }
}

// ============================================================================
// 14. FullAttention Q8_0 SDPA (GQA 16:2, online softmax, unsplit phase 0 + split 1/2)
//     Matching abi.Qwen4AttnSdpaQ8Args
// ============================================================================
typedef struct {
    uint64_t q_addr;
    uint64_t qg_addr;
    uint64_t k_cache_addr;
    uint64_t v_cache_addr;
    uint64_t k_scale_addr;
    uint64_t v_scale_addr;
    uint64_t out_addr;
    uint64_t split_addr;
    uint32_t pos0;
    uint32_t max_ctx;
    float scale;
    uint32_t num_splits;
    uint32_t phase;
    uint32_t _pad0;
    uint64_t pos_addr;
} AttnSdpaQ8Args;

static __attribute__((address_space(3), loader_uninitialized)) float g_sdpa_m[128];
static __attribute__((address_space(3), loader_uninitialized)) float g_sdpa_l[128];
static __attribute__((address_space(3), loader_uninitialized)) float g_sdpa_a[8][256];

static inline float s8_from_u32(uint32_t w, uint32_t sh) {
    int32_t v = (int32_t)(int8_t)((w >> sh) & 0xffu);
    return (float)v;
}

__attribute__((amdgpu_kernel))
void amd_attn_sdpa_q8(AttnSdpaQ8Args p) {
    const uint32_t s = __builtin_amdgcn_workgroup_id_y();
    const uint32_t tid = __builtin_amdgcn_workitem_id_x();
    const uint32_t sg = tid >> 5u;
    const uint32_t lane = tid & 31u;

    if (p.phase == 2u) {
        const uint32_t hq = __builtin_amdgcn_workgroup_id_x();
        const uint32_t base_part = (s * 16u + hq) * p.num_splits;
        g_cf32_p s_f32 = (g_cf32_p)p.split_addr;
        if (tid < p.num_splits) {
            const uint32_t meta_off = (base_part + tid) * 260u;
            g_sdpa_m[tid] = s_f32[meta_off + 256u];
            g_sdpa_l[tid] = s_f32[meta_off + 257u];
        }
        wg_barrier();
        if (tid == 0u) {
            float m_max = g_sdpa_m[0];
            for (uint32_t k = 1u; k < p.num_splits; ++k) m_max = (g_sdpa_m[k] > m_max) ? g_sdpa_m[k] : m_max;
            float l_tot = 0.0f;
            for (uint32_t k = 0u; k < p.num_splits; ++k) {
                const float ls = g_sdpa_l[k];
                const float w = (ls > 0.0f) ? fast_expf(g_sdpa_m[k] - m_max) : 0.0f;
                g_sdpa_m[k] = w;
                l_tot = fma_f32(ls, w, l_tot);
            }
            g_sdpa_l[0] = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
        }
        wg_barrier();
        float v_tot = 0.0f;
        for (uint32_t k = 0u; k < p.num_splits; ++k) {
            const float w = g_sdpa_m[k];
            if (w > 0.0f) v_tot = fma_f32(s_f32[(base_part + k) * 260u + tid], w, v_tot);
        }
        const float o_val = v_tot * g_sdpa_l[0];
        const float g_val = bf16_to_f32(((g_cu16_p)p.qg_addr)[(uint64_t)s * 8192u + hq * 512u + 256u + tid]);
        ((g_u16_p)p.out_addr)[(uint64_t)s * 4096u + hq * 256u + tid] = f32_to_bf16(o_val / (1.0f + fast_expf(-g_val)));
        return;
    }

    const uint32_t base_pos = (p.pos_addr != 0ull) ? ((g_cu32_p)p.pos_addr)[0] : p.pos0;
    const uint32_t my_pos = base_pos + s;
    const uint32_t hq = (p.phase == 1u) ? (__builtin_amdgcn_workgroup_id_x() * 8u + sg) : __builtin_amdgcn_workgroup_id_x();
    const uint32_t kv_h = (p.phase == 1u) ? __builtin_amdgcn_workgroup_id_x() : (hq >> 3u);

    const u32x4 qv = ((g_cu32x4_p)p.q_addr)[(uint64_t)s * 512u + hq * 32u + lane];
    const float q0 = u32_to_f32((qv.x & 0xffffu) << 16u), q1 = u32_to_f32(qv.x & 0xffff0000u);
    const float q2 = u32_to_f32((qv.y & 0xffffu) << 16u), q3 = u32_to_f32(qv.y & 0xffff0000u);
    const float q4 = u32_to_f32((qv.z & 0xffffu) << 16u), q5 = u32_to_f32(qv.z & 0xffff0000u);
    const float q6 = u32_to_f32((qv.w & 0xffffu) << 16u), q7 = u32_to_f32(qv.w & 0xffff0000u);

    uint32_t kp_start, kp_end, kp_step;
    if (p.phase == 1u) {
        const uint32_t sp = __builtin_amdgcn_workgroup_id_z();
        const uint32_t total_kv = my_pos + 1u;
        const uint32_t chunk = (total_kv + p.num_splits - 1u) / p.num_splits;
        kp_start = sp * chunk;
        kp_end = (kp_start + chunk < total_kv) ? (kp_start + chunk) : total_kv;
        kp_step = 1u;
    } else {
        kp_start = sg;
        kp_end = my_pos + 1u;
        kp_step = 8u;
    }

    g_cu32x2_p kc_v2 = (g_cu32x2_p)p.k_cache_addr;
    g_cu32x2_p vc_v2 = (g_cu32x2_p)p.v_cache_addr;
    g_cf32_p ks_b = (g_cf32_p)p.k_scale_addr;
    g_cf32_p vs_b = (g_cf32_p)p.v_scale_addr;
    const uint64_t kv_base = (uint64_t)kv_h * p.max_ctx;

    float m = -1e30f, l = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    for (uint32_t kp = kp_start; kp < kp_end; kp += kp_step) {
        const uint64_t slot = kv_base + kp;
        const u32x2 kv = kc_v2[slot * 32u + lane];
        const float ks = ks_b[slot];
        float dot = 0.0f;
        dot = fma_f32(q0, s8_from_u32(kv.x, 0u), dot);
        dot = fma_f32(q1, s8_from_u32(kv.x, 8u), dot);
        dot = fma_f32(q2, s8_from_u32(kv.x, 16u), dot);
        dot = fma_f32(q3, s8_from_u32(kv.x, 24u), dot);
        dot = fma_f32(q4, s8_from_u32(kv.y, 0u), dot);
        dot = fma_f32(q5, s8_from_u32(kv.y, 8u), dot);
        dot = fma_f32(q6, s8_from_u32(kv.y, 16u), dot);
        dot = fma_f32(q7, s8_from_u32(kv.y, 24u), dot);
        const float score = wave32_sum(dot, lane) * ks * p.scale;

        const float m_new = (score > m) ? score : m;
        const float alpha = fast_expf(m - m_new);
        const float w_p = fast_expf(score - m_new);
        l = fma_f32(l, alpha, w_p);
        m = m_new;

        const u32x2 vv = vc_v2[slot * 32u + lane];
        const float vw = w_p * vs_b[slot];
        a0 = fma_f32(a0, alpha, vw * s8_from_u32(vv.x, 0u));
        a1 = fma_f32(a1, alpha, vw * s8_from_u32(vv.x, 8u));
        a2 = fma_f32(a2, alpha, vw * s8_from_u32(vv.x, 16u));
        a3 = fma_f32(a3, alpha, vw * s8_from_u32(vv.x, 24u));
        a4 = fma_f32(a4, alpha, vw * s8_from_u32(vv.y, 0u));
        a5 = fma_f32(a5, alpha, vw * s8_from_u32(vv.y, 8u));
        a6 = fma_f32(a6, alpha, vw * s8_from_u32(vv.y, 16u));
        a7 = fma_f32(a7, alpha, vw * s8_from_u32(vv.y, 24u));
    }

    if (p.phase == 1u) {
        const uint32_t sp = __builtin_amdgcn_workgroup_id_z();
        const uint32_t part_idx = (s * 16u + hq) * p.num_splits + sp;
        g_f32x4_p sv4 = (g_f32x4_p)p.split_addr;
        sv4[part_idx * 65u + lane * 2u + 0u] = (f32x4){ a0, a1, a2, a3 };
        sv4[part_idx * 65u + lane * 2u + 1u] = (f32x4){ a4, a5, a6, a7 };
        if (lane == 0u) {
            g_f32_p sf = (g_f32_p)p.split_addr;
            sf[part_idx * 260u + 256u] = m;
            sf[part_idx * 260u + 257u] = l;
        }
        return;
    }

    if (lane == 0u) { g_sdpa_m[sg] = m; g_sdpa_l[sg] = l; }
    const uint32_t db = lane * 8u;
    g_sdpa_a[sg][db + 0u] = a0; g_sdpa_a[sg][db + 1u] = a1; g_sdpa_a[sg][db + 2u] = a2; g_sdpa_a[sg][db + 3u] = a3;
    g_sdpa_a[sg][db + 4u] = a4; g_sdpa_a[sg][db + 5u] = a5; g_sdpa_a[sg][db + 6u] = a6; g_sdpa_a[sg][db + 7u] = a7;
    wg_barrier();

    float m_max = g_sdpa_m[0];
    for (uint32_t k = 1u; k < 8u; ++k) m_max = (g_sdpa_m[k] > m_max) ? g_sdpa_m[k] : m_max;
    float l_tot = 0.0f, v_tot = 0.0f;
    for (uint32_t k = 0u; k < 8u; ++k) {
        const float ls = g_sdpa_l[k];
        if (ls > 0.0f) {
            const float w = fast_expf(g_sdpa_m[k] - m_max);
            l_tot = fma_f32(ls, w, l_tot);
            v_tot = fma_f32(g_sdpa_a[k][tid], w, v_tot);
        }
    }
    const float o_val = v_tot / l_tot;
    const float g_val = bf16_to_f32(((g_cu16_p)p.qg_addr)[(uint64_t)s * 8192u + hq * 512u + 256u + tid]);
    ((g_u16_p)p.out_addr)[(uint64_t)s * 4096u + hq * 256u + tid] = f32_to_bf16(o_val / (1.0f + fast_expf(-g_val)));
}

// ============================================================================
// 15. MoE Router (phase 0 logits + phase 1 top-8 softmax, matching abi.Qwen4MoeRouterArgs)
// ============================================================================
typedef struct {
    uint64_t x_addr;
    uint64_t w_addr;
    uint64_t idx_out_addr;
    uint64_t w_out_addr;
    uint32_t dim;
    uint32_t num_experts;
    uint32_t top_k;
    uint32_t phase;
    uint64_t logits_addr;
    uint64_t sync_addr;
} MoeRouterArgs;

__attribute__((amdgpu_kernel))
void amd_moe_router(MoeRouterArgs p) {
    const uint32_t tid = __builtin_amdgcn_workitem_id_x();
    const uint32_t sg = tid >> 5u;
    const uint32_t lane = tid & 31u;

    if (p.phase == 0u) {
        const uint32_t s = __builtin_amdgcn_workgroup_id_y();
        const uint32_t e = __builtin_amdgcn_workgroup_id_x() * 4u + sg;
        if (e >= p.num_experts) return;
        const uint32_t v4_row = p.dim >> 3u;
        g_cu32x4_p xv4 = (g_cu32x4_p)p.x_addr;
        g_cu32x4_p wv4 = (g_cu32x4_p)p.w_addr;
        const uint64_t xb = (uint64_t)s * v4_row;
        const uint64_t wb = (uint64_t)e * v4_row;
        float acc = 0.0f;
        for (uint32_t vi = lane; vi < v4_row; vi += 32u) {
            const u32x4 x = xv4[xb + vi];
            const u32x4 w = wv4[wb + vi];
            acc = fma_f32(u32_to_f32((x.x & 0xffffu) << 16u), u32_to_f32((w.x & 0xffffu) << 16u), acc);
            acc = fma_f32(u32_to_f32(x.x & 0xffff0000u),      u32_to_f32(w.x & 0xffff0000u),      acc);
            acc = fma_f32(u32_to_f32((x.y & 0xffffu) << 16u), u32_to_f32((w.y & 0xffffu) << 16u), acc);
            acc = fma_f32(u32_to_f32(x.y & 0xffff0000u),      u32_to_f32(w.y & 0xffff0000u),      acc);
            acc = fma_f32(u32_to_f32((x.z & 0xffffu) << 16u), u32_to_f32((w.z & 0xffffu) << 16u), acc);
            acc = fma_f32(u32_to_f32(x.z & 0xffff0000u),      u32_to_f32(w.z & 0xffff0000u),      acc);
            acc = fma_f32(u32_to_f32((x.w & 0xffffu) << 16u), u32_to_f32((w.w & 0xffffu) << 16u), acc);
            acc = fma_f32(u32_to_f32(x.w & 0xffff0000u),      u32_to_f32(w.w & 0xffff0000u),      acc);
        }
        const float logit = wave32_sum(acc, lane);
        if (lane == 0u) {
            const uint64_t dst = (p.logits_addr != 0ull) ? p.logits_addr : p.idx_out_addr;
            ((g_f32_p)dst)[(uint64_t)s * p.num_experts + e] = logit;
        }
    } else if (p.phase == 1u) {
        // Phase 1: 1 wave32 per token selects top-8 on RAW finite logits first (exact CUDA parity!),
        // tie-breaking by lowest ID, then softmaxes ONLY the 8 selected logits!
        const uint32_t s = __builtin_amdgcn_workgroup_id_x() * 4u + sg;
        if (s >= p.dim || p.num_experts != 256u || p.top_k != 8u) return;
        g_cf32_p lg = (g_cf32_p)p.x_addr;
        const uint64_t base = (uint64_t)s * 256u;
        const float neg_inf = u32_to_f32(0xff800000u);

        float vals[8];
        uint32_t bad_finite = 0u;
        for (uint32_t i = 0u; i < 8u; ++i) {
            float v = lg[base + lane + i * 32u];
            if (!is_finite_f32(v)) {
                v = neg_inf;
                bad_finite = 1u;
            }
            vals[i] = v;
        }
        const uint32_t any_bad = (wave32_sum((float)bad_finite, lane) > 0.0f) ? 1u : 0u;

        uint32_t my_top_idx = 0u;
        float my_top_val = neg_inf;
        float top0_val = neg_inf;

        for (uint32_t k = 0u; k < 8u; ++k) {
            float bv = vals[0];
            uint32_t bi = lane;
            for (uint32_t i = 1u; i < 8u; ++i) {
                if (vals[i] > bv) {
                    bv = vals[i];
                    bi = lane + i * 32u;
                }
            }
            for (uint32_t off = 16u; off >= 1u; off >>= 1u) {
                const float ov = wave32_shfl_xor(bv, off, lane);
                const uint32_t oi = (uint32_t)__builtin_amdgcn_ds_bpermute((int32_t)((lane ^ off) << 2u), (int32_t)bi);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (bi >= 256u) bi = k;
            if (k == 0u) top0_val = bv;
            if (lane == k) {
                my_top_idx = bi;
                my_top_val = bv;
            }
            for (uint32_t i = 0u; i < 8u; ++i) {
                if (lane + i * 32u == bi) vals[i] = neg_inf;
            }
        }

        const float ev = (lane < 8u && !any_bad && is_finite_f32(my_top_val) && is_finite_f32(top0_val))
            ? fast_expf(my_top_val - top0_val)
            : 0.0f;
        const float sum_e = wave32_sum(ev, lane);
        if (lane < 8u) {
            const uint32_t valid_row = (!any_bad && sum_e > 0.0f && is_finite_f32(sum_e)) ? 1u : 0u;
            ((g_u32_p)p.idx_out_addr)[(uint64_t)s * 8u + lane] = valid_row ? my_top_idx : lane;
            ((g_f32_p)p.w_out_addr)[(uint64_t)s * 8u + lane] = valid_row ? (ev / sum_e) : 0.0f;
        }
    }
}

// ============================================================================
// 16. Shared Expert Fused Affine8 (g=128) Gate+Up+SiLU*Up (abi.Qwen4ShGateUpArgs)
//     Grid: (ceil(H/4), S, 1), Block: (128, 1, 1)
// ============================================================================
typedef struct {
    uint64_t x_addr;
    uint64_t gw_addr;
    uint64_t gs_addr;
    uint64_t gb_addr;
    uint64_t uw_addr;
    uint64_t us_addr;
    uint64_t ub_addr;
    uint64_t out_addr;
    uint32_t H;
    uint32_t K;
} ShGateUpArgs;

__attribute__((amdgpu_kernel))
void amd_sh_gate_up(ShGateUpArgs p) {
    const uint32_t tid = __builtin_amdgcn_workitem_id_x();
    const uint32_t sg = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t h = __builtin_amdgcn_workgroup_id_x() * 4u + sg;
    const uint32_t s = __builtin_amdgcn_workgroup_id_y();
    if (h >= p.H) return;

    g_cu32x4_p xv4 = (g_cu32x4_p)p.x_addr;
    g_cu32x4_p gwv = (g_cu32x4_p)p.gw_addr;
    g_cu16_p gsb = (g_cu16_p)p.gs_addr;
    g_cu16_p gbb = (g_cu16_p)p.gb_addr;
    g_cu32x4_p uwv = (g_cu32x4_p)p.uw_addr;
    g_cu16_p usb = (g_cu16_p)p.us_addr;
    g_cu16_p ubb = (g_cu16_p)p.ub_addr;

    const uint32_t v4_w_row = p.K >> 4u;
    const uint32_t gpr = p.K >> 7u;
    const uint64_t xb = (uint64_t)s * (p.K >> 3u);
    const uint64_t wb = (uint64_t)h * v4_w_row;
    const uint64_t gb = (uint64_t)h * gpr;

    float g_acc = 0.0f, u_acc = 0.0f;
    for (uint32_t blk = 0u; blk < v4_w_row; blk += 32u) {
        const uint32_t vi = blk + lane;
        if (vi < v4_w_row) {
            const u32x4 xa = xv4[xb + vi * 2u + 0u];
            const u32x4 xb_v = xv4[xb + vi * 2u + 1u];
            const u32x4 gw = gwv[wb + vi];
            const u32x4 uw = uwv[wb + vi];
            const uint32_t grp = vi >> 3u;
            const float gsc = bf16_to_f32(gsb[gb + grp]), gbi = bf16_to_f32(gbb[gb + grp]);
            const float usc = bf16_to_f32(usb[gb + grp]), ubi = bf16_to_f32(ubb[gb + grp]);

            float x[16];
            x[0]  = u32_to_f32((xa.x & 0xffffu) << 16u); x[1]  = u32_to_f32(xa.x & 0xffff0000u);
            x[2]  = u32_to_f32((xa.y & 0xffffu) << 16u); x[3]  = u32_to_f32(xa.y & 0xffff0000u);
            x[4]  = u32_to_f32((xa.z & 0xffffu) << 16u); x[5]  = u32_to_f32(xa.z & 0xffff0000u);
            x[6]  = u32_to_f32((xa.w & 0xffffu) << 16u); x[7]  = u32_to_f32(xa.w & 0xffff0000u);
            x[8]  = u32_to_f32((xb_v.x & 0xffffu) << 16u); x[9]  = u32_to_f32(xb_v.x & 0xffff0000u);
            x[10] = u32_to_f32((xb_v.y & 0xffffu) << 16u); x[11] = u32_to_f32(xb_v.y & 0xffff0000u);
            x[12] = u32_to_f32((xb_v.z & 0xffffu) << 16u); x[13] = u32_to_f32(xb_v.z & 0xffff0000u);
            x[14] = u32_to_f32((xb_v.w & 0xffffu) << 16u); x[15] = u32_to_f32(xb_v.w & 0xffff0000u);

            float gd = 0.0f, ud = 0.0f, xs = 0.0f;
            for (uint32_t j = 0u; j < 16u; ++j) xs += x[j];
            gd = fma_f32(x[0],  (float)((gw.x >> 0u)  & 0xffu), gd); ud = fma_f32(x[0],  (float)((uw.x >> 0u)  & 0xffu), ud);
            gd = fma_f32(x[1],  (float)((gw.x >> 8u)  & 0xffu), gd); ud = fma_f32(x[1],  (float)((uw.x >> 8u)  & 0xffu), ud);
            gd = fma_f32(x[2],  (float)((gw.x >> 16u) & 0xffu), gd); ud = fma_f32(x[2],  (float)((uw.x >> 16u) & 0xffu), ud);
            gd = fma_f32(x[3],  (float)((gw.x >> 24u) & 0xffu), gd); ud = fma_f32(x[3],  (float)((uw.x >> 24u) & 0xffu), ud);
            gd = fma_f32(x[4],  (float)((gw.y >> 0u)  & 0xffu), gd); ud = fma_f32(x[4],  (float)((uw.y >> 0u)  & 0xffu), ud);
            gd = fma_f32(x[5],  (float)((gw.y >> 8u)  & 0xffu), gd); ud = fma_f32(x[5],  (float)((uw.y >> 8u)  & 0xffu), ud);
            gd = fma_f32(x[6],  (float)((gw.y >> 16u) & 0xffu), gd); ud = fma_f32(x[6],  (float)((uw.y >> 16u) & 0xffu), ud);
            gd = fma_f32(x[7],  (float)((gw.y >> 24u) & 0xffu), gd); ud = fma_f32(x[7],  (float)((uw.y >> 24u) & 0xffu), ud);
            gd = fma_f32(x[8],  (float)((gw.z >> 0u)  & 0xffu), gd); ud = fma_f32(x[8],  (float)((uw.z >> 0u)  & 0xffu), ud);
            gd = fma_f32(x[9],  (float)((gw.z >> 8u)  & 0xffu), gd); ud = fma_f32(x[9],  (float)((uw.z >> 8u)  & 0xffu), ud);
            gd = fma_f32(x[10], (float)((gw.z >> 16u) & 0xffu), gd); ud = fma_f32(x[10], (float)((uw.z >> 16u) & 0xffu), ud);
            gd = fma_f32(x[11], (float)((gw.z >> 24u) & 0xffu), gd); ud = fma_f32(x[11], (float)((uw.z >> 24u) & 0xffu), ud);
            gd = fma_f32(x[12], (float)((gw.w >> 0u)  & 0xffu), gd); ud = fma_f32(x[12], (float)((uw.w >> 0u)  & 0xffu), ud);
            gd = fma_f32(x[13], (float)((gw.w >> 8u)  & 0xffu), gd); ud = fma_f32(x[13], (float)((uw.w >> 8u)  & 0xffu), ud);
            gd = fma_f32(x[14], (float)((gw.w >> 16u) & 0xffu), gd); ud = fma_f32(x[14], (float)((uw.w >> 16u) & 0xffu), ud);
            gd = fma_f32(x[15], (float)((gw.w >> 24u) & 0xffu), gd); ud = fma_f32(x[15], (float)((uw.w >> 24u) & 0xffu), ud);
            g_acc += fma_f32(gd, gsc, xs * gbi);
            u_acc += fma_f32(ud, usc, xs * ubi);
        }
    }
    const float gv = wave32_sum(g_acc, lane);
    const float uv = wave32_sum(u_acc, lane);
    if (lane == 0u) {
        const float gf = bf16_to_f32(f32_to_bf16(gv));
        const float uf = bf16_to_f32(f32_to_bf16(uv));
        ((g_u16_p)p.out_addr)[(uint64_t)s * p.H + h] = f32_to_bf16((gf / (1.0f + fast_expf(-gf))) * uf);
    }
}

// ============================================================================
// 17. 2-Stage Fast Argmax over BF16 Logits (matching abi.Qwen4ArgmaxFastArgs)
// ============================================================================
typedef struct {
    uint64_t logits_bf16;
    uint64_t part_val_addr;
    uint64_t part_idx_addr;
    uint64_t out_tok_addr;
    uint64_t out_val_addr;
    uint64_t cand_cnt_addr;
    uint32_t vocab_size;
    uint32_t phase;
} ArgmaxFastArgs;

static __attribute__((address_space(3), loader_uninitialized)) float g_am_v[8];
static __attribute__((address_space(3), loader_uninitialized)) uint32_t g_am_i[8];
static __attribute__((address_space(3), loader_uninitialized)) uint32_t g_am_bad[8];

__attribute__((amdgpu_kernel))
void amd_argmax_fast(ArgmaxFastArgs p) {
    const uint32_t tid = __builtin_amdgcn_workitem_id_x();
    const uint32_t sg = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t s = __builtin_amdgcn_workgroup_id_y();

    float bv = -3.402823466e+38f;
    uint32_t bi = 0xffffffffu;
    uint32_t any_bad = 0u;
    if (p.phase == 0u) {
        const uint32_t wg = __builtin_amdgcn_workgroup_id_x();
        const uint32_t stride = 64u * 256u;
        g_cu16_p lb = (g_cu16_p)p.logits_bf16;
        const uint64_t base = (uint64_t)s * p.vocab_size;
        for (uint32_t idx = wg * 256u + tid; idx < p.vocab_size; idx += stride) {
            const float v = bf16_to_f32(lb[base + idx]);
            if (!is_finite_f32(v)) {
                any_bad = 1u;
            } else if (bi == 0xffffffffu || v > bv || (v == bv && idx < bi)) {
                bv = v;
                bi = idx;
            }
        }
    } else {
        if (tid < 64u) {
            const float pv = ((g_cf32_p)p.part_val_addr)[s * 64u + tid];
            const uint32_t pi = ((g_cu32_p)p.part_idx_addr)[s * 64u + tid];
            if (!is_finite_f32(pv)) {
                any_bad = 1u;
            } else if (pi < p.vocab_size) {
                bv = pv;
                bi = pi;
            }
        }
    }

    const uint32_t wave_bad = (wave32_sum((float)any_bad, lane) > 0.0f) ? 1u : 0u;
    for (uint32_t off = 16u; off >= 1u; off >>= 1u) {
        const float ov = wave32_shfl_xor(bv, off, lane);
        const uint32_t oi = (uint32_t)__builtin_amdgcn_ds_bpermute((int32_t)((lane ^ off) << 2u), (int32_t)bi);
        if (oi != 0xffffffffu && (bi == 0xffffffffu || ov > bv || (ov == bv && oi < bi))) {
            bv = ov;
            bi = oi;
        }
    }
    if (lane == 0u) {
        g_am_v[sg] = bv;
        g_am_i[sg] = bi;
        g_am_bad[sg] = wave_bad;
    }
    wg_barrier();

    if (tid == 0u) {
        float fv = -3.402823466e+38f;
        uint32_t fi = 0xffffffffu;
        uint32_t wg_bad = 0u;
        for (uint32_t k = 0u; k < 8u; ++k) {
            wg_bad |= g_am_bad[k];
            const float kv = g_am_v[k];
            const uint32_t ki = g_am_i[k];
            if (ki < p.vocab_size && (fi == 0xffffffffu || kv > fv || (kv == fv && ki < fi))) {
                fv = kv;
                fi = ki;
            }
        }
        if (p.phase == 0u) {
            const uint32_t wg = __builtin_amdgcn_workgroup_id_x();
            if (wg_bad) {
                fv = u32_to_f32(0x7fc00000u);
                fi = 0xffffffffu;
            }
            ((g_f32_p)p.part_val_addr)[s * 64u + wg] = fv;
            ((g_u32_p)p.part_idx_addr)[s * 64u + wg] = fi;
        } else {
            if (wg_bad || fi >= p.vocab_size) {
                fv = u32_to_f32(0x7fc00000u);
                fi = 0xffffffffu;
            }
            ((g_u32_p)p.out_tok_addr)[s] = fi;
            if (p.out_val_addr != 0ull) ((g_f32_p)p.out_val_addr)[s] = fv;
            if (p.cand_cnt_addr != 0ull) ((g_u32_p)p.cand_cnt_addr)[s] = 0u;
        }
    }
}

// ============================================================================
// 18. GPU Candidate Compaction (device-scoped atomic, abi.Qwen4CandCompactArgs)
// ============================================================================
typedef struct {
    uint64_t logits_bf16;
    uint64_t out_val_addr;
    uint64_t cand_cnt_addr;
    uint64_t cand_ids_addr;
    uint64_t cand_vals_addr;
    uint32_t vocab_size;
    uint32_t max_cands;
    float delta;
    uint32_t _pad0;
    uint64_t delta_addr;
} CandCompactArgs;

__attribute__((amdgpu_kernel))
void amd_cand_compact(CandCompactArgs p) {
    const float delta = (p.delta_addr != 0ull) ? ((g_cf32_p)p.delta_addr)[0] : p.delta;
    if (delta <= 0.0f) return;
    const uint32_t s = __builtin_amdgcn_workgroup_id_y();
    const uint32_t wg = __builtin_amdgcn_workgroup_id_x();
    const uint32_t tid = __builtin_amdgcn_workitem_id_x();
    const float thr = ((g_cf32_p)p.out_val_addr)[s] - delta;

    g_cu16_p lb = (g_cu16_p)p.logits_bf16;
    g_u32_p cnt_p = &((g_u32_p)p.cand_cnt_addr)[s];
    g_u32_p ids_o = &((g_u32_p)p.cand_ids_addr)[(uint64_t)s * p.max_cands];
    g_f32_p val_o = &((g_f32_p)p.cand_vals_addr)[(uint64_t)s * p.max_cands];
    const uint64_t base = (uint64_t)s * p.vocab_size;

    for (uint32_t idx = wg * 256u + tid; idx < p.vocab_size; idx += 64u * 256u) {
        const float v = bf16_to_f32(lb[base + idx]);
        if (v >= thr) {
            const uint32_t slot = __scoped_atomic_fetch_add(cnt_p, 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            if (slot < p.max_cands) {
                ids_o[slot] = idx;
                val_o[slot] = v;
            }
        }
    }
}

// ============================================================================
// 19. MTP Prep Utilities (modes 0/1/2/3, matching abi.Qwen4MtpPrepArgs)
// ============================================================================
typedef struct {
    uint64_t a_addr;
    uint64_t b_addr;
    uint64_t c_addr;
    uint32_t dim;
    float eps;
    uint32_t mode;
    uint32_t _pad0;
} MtpPrepArgs;

static __attribute__((address_space(3), loader_uninitialized)) float g_mtp_lds[8];

__attribute__((amdgpu_kernel))
void amd_mtp_prep(MtpPrepArgs p) {
    const uint32_t tid = __builtin_amdgcn_workitem_id_x();
    const uint32_t sg = tid >> 5u;
    const uint32_t lane = tid & 31u;

    if (p.mode == 0u) {
        const uint32_t s = __builtin_amdgcn_workgroup_id_x();
        g_cu16_p x_b = (g_cu16_p)p.a_addr;
        g_cu16_p w_b = (g_cu16_p)p.b_addr;
        g_u16_p o_b = (g_u16_p)p.c_addr;
        const uint64_t base = (uint64_t)s * p.dim;
        float sq = 0.0f;
        for (uint32_t i = tid; i < p.dim; i += 256u) {
            const float v = bf16_to_f32(x_b[base + i]);
            sq = fma_f32(v, v, sq);
        }
        sq = wave32_sum(sq, lane);
        if (lane == 0u) g_mtp_lds[sg] = sq;
        wg_barrier();
        const float tot = (g_mtp_lds[0] + g_mtp_lds[1]) + (g_mtp_lds[2] + g_mtp_lds[3])
                        + (g_mtp_lds[4] + g_mtp_lds[5]) + (g_mtp_lds[6] + g_mtp_lds[7]);
        const float inv_r = fast_rsqrtf(tot / (float)p.dim + p.eps);
        for (uint32_t i = tid; i < p.dim; i += 256u) {
            o_b[base + i] = f32_to_bf16((bf16_to_f32(x_b[base + i]) * inv_r) * bf16_to_f32(w_b[i]));
        }
    } else if (p.mode == 1u) {
        const uint32_t d = __builtin_amdgcn_workgroup_id_x() * 256u + tid;
        if (d >= p.dim) return;
        const uint32_t s = __builtin_amdgcn_workgroup_id_y();
        g_cu16_p fh = (g_cu16_p)p.a_addr;
        g_cu16_p fe = (g_cu16_p)p.b_addr;
        g_u16_p ob = (g_u16_p)p.c_addr;
        const float ev = bf16_to_f32(fe[(uint64_t)s * p.dim + d]);
        const uint64_t base = (uint64_t)s * (4u * p.dim) + d;
        for (uint32_t c = 0u; c < 4u; ++c) {
            const float hv = bf16_to_f32(fh[base + (uint64_t)c * p.dim]);
            ob[base + (uint64_t)c * p.dim] = f32_to_bf16(hv + ev);
        }
    } else if (p.mode == 2u) {
        const uint32_t i = __builtin_amdgcn_workgroup_id_x() * 256u + tid;
        if (i >= p.dim) return;
        ((g_u16_p)p.c_addr)[i] = ((g_cu16_p)p.a_addr)[i];
    } else if (p.mode == 3u) {
        if (__builtin_amdgcn_workgroup_id_x() == 0u && tid == 0u && p.dim >= 1u) {
            g_u32_p dst = (g_u32_p)p.c_addr;
            g_cu32_p tok_in = (g_cu32_p)p.a_addr;
            g_cu32_p out_t = (g_cu32_p)p.b_addr;
            for (uint32_t k = 0u; k + 1u < p.dim; ++k) {
                const uint32_t t = tok_in[k + 1u];
                dst[k] = (t < 248320u) ? t : 0u;
            }
            // Guard device-side scratch seed against 0xFFFFFFFF from non-finite logits while
            // preserving out_t[dim-1] in io_buf so the host still reports InvalidModelOutput!
            const uint32_t last_t = out_t[p.dim - 1u];
            dst[p.dim - 1u] = (last_t < 248320u) ? last_t : 0u;
        }
    }
}

// ============================================================================
// 21-22. Tiered VRAM+GTT Pointer-Table MoE Kernels (Zero-Host-Roundtrip!)
//        Each expert entry is 128 bytes (2 cache lines):
//          CL0: { gw, gs, gb, uw, us, ub, flags, _pad0 }
//          CL1: { dw, ds, db, _pad1[5] }
//        Hot experts resolve to 274 GB/s ReBAR VRAM; cold experts stream
//        directly over unified 48-bit GPUVM from 28 GB/s pinned GTT!
// ============================================================================
typedef struct {
    uint64_t gw;
    uint64_t gs;
    uint64_t gb;
    uint64_t uw;
    uint64_t us;
    uint64_t ub;
    uint64_t flags;
    uint64_t _pad0;
    uint64_t dw;
    uint64_t ds;
    uint64_t db;
    uint64_t _pad1[5];
} AmdExpertTierEntry;

typedef const __attribute__((address_space(1))) AmdExpertTierEntry* g_ctier_p;

typedef struct {
    uint64_t x_addr;
    uint64_t table_addr;
    uint64_t idx_addr;
    uint64_t out_addr;
    uint32_t H;
    uint32_t K;
    uint32_t top_k;
    uint32_t group_size;
    uint32_t num_experts;
    uint32_t _pad0;
} AmdMoeGateUpTierArgs;

__attribute__((amdgpu_kernel))
void amd_moe_gate_up_tier(AmdMoeGateUpTierArgs p) {
    const uint32_t tid = __builtin_amdgcn_workitem_id_x();
    const uint32_t sg = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t h = __builtin_amdgcn_workgroup_id_x() * 4u + sg;
    const uint32_t k_slot = __builtin_amdgcn_workgroup_id_y();
    const uint32_t s = __builtin_amdgcn_workgroup_id_z();
    if (h >= p.H || k_slot >= p.top_k || p.group_size != 64u) return;

    const uint32_t sk = s * p.top_k + k_slot;
    const uint32_t expert = ((g_cu32_p)p.idx_addr)[sk];
    if (expert >= 256u || expert >= p.num_experts) {
        if (lane == 0u) ((g_u16_p)p.out_addr)[(uint64_t)sk * p.H + h] = 0x7fc0u;
        return;
    }

    const g_ctier_p ent = ((g_ctier_p)p.table_addr) + expert;
    const uint64_t gw_addr = ent->gw;
    const uint64_t gs_addr = ent->gs;
    const uint64_t gb_addr = ent->gb;
    const uint64_t uw_addr = ent->uw;
    const uint64_t us_addr = ent->us;
    const uint64_t ub_addr = ent->ub;
    if (gw_addr == 0ull || gs_addr == 0ull || gb_addr == 0ull ||
        uw_addr == 0ull || us_addr == 0ull || ub_addr == 0ull) {
        if (lane == 0u) ((g_u16_p)p.out_addr)[(uint64_t)sk * p.H + h] = 0x7fc0u;
        return;
    }

    g_cu32x4_p x_v4 = (g_cu32x4_p)p.x_addr;
    g_cu32x2_p gw_v2 = (g_cu32x2_p)gw_addr;
    g_cu16_p gs_b = (g_cu16_p)gs_addr;
    g_cu16_p gb_b = (g_cu16_p)gb_addr;
    g_cu32x2_p uw_v2 = (g_cu32x2_p)uw_addr;
    g_cu16_p us_b = (g_cu16_p)us_addr;
    g_cu16_p ub_b = (g_cu16_p)ub_addr;

    const uint32_t v2_w_row = p.K >> 4u;
    const uint32_t gpr = p.K >> 6u;
    const uint64_t w_off = (uint64_t)h * v2_w_row;
    const uint64_t g_off = (uint64_t)h * gpr;
    const uint64_t x_off = (uint64_t)s * (p.K >> 3u);

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    for (uint32_t blk = 0u; blk < v2_w_row; blk += 32u) {
        const uint32_t vi = blk + lane;
        if (vi < v2_w_row) {
            const u32x4 xa = x_v4[x_off + vi * 2u + 0u];
            const u32x4 xb_v = x_v4[x_off + vi * 2u + 1u];
            const uint32_t grp = vi >> 2u;
            const u32x2 gw = gw_v2[w_off + vi];
            const u32x2 uw = uw_v2[w_off + vi];
            const float gsc = bf16_to_f32(gs_b[g_off + grp]);
            const float gbi = bf16_to_f32(gb_b[g_off + grp]);
            const float usc = bf16_to_f32(us_b[g_off + grp]);
            const float ubi = bf16_to_f32(ub_b[g_off + grp]);

            float xsum = 0.0f;
            const float gdot = dot16_u4_bf16x16(gw, xa, xb_v, &xsum);
            float dummy = 0.0f;
            const float udot = dot16_u4_bf16x16(uw, xa, xb_v, &dummy);
            g_acc += fma_f32(gdot, gsc, xsum * gbi);
            u_acc += fma_f32(udot, usc, xsum * ubi);
        }
    }

    const float gv = wave32_sum(g_acc, lane);
    const float uv = wave32_sum(u_acc, lane);
    if (lane == 0u) {
        const float gf = bf16_to_f32(f32_to_bf16(gv));
        const float uf = bf16_to_f32(f32_to_bf16(uv));
        ((g_u16_p)p.out_addr)[(uint64_t)sk * p.H + h] = f32_to_bf16((gf / (1.0f + fast_expf(-gf))) * uf);
    }
}

typedef struct {
    uint64_t mid_addr;
    uint64_t table_addr;
    uint64_t idx_addr;
    uint64_t rw_addr;
    uint64_t sh_out_addr;
    uint64_t sh_egate_addr;
    uint64_t hc_inject_addr;
    uint64_t hyper_addr;
    uint32_t M;
    uint32_t K;
    uint32_t num_experts;
    uint32_t _pad0;
} AmdMoeDownFusedTierArgs;

__attribute__((amdgpu_kernel))
void amd_moe_down_fused_tier(AmdMoeDownFusedTierArgs p) {
    const uint32_t tid = __builtin_amdgcn_workitem_id_x();
    const uint32_t sg = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t m = __builtin_amdgcn_workgroup_id_x() * 4u + sg;
    const uint32_t s = __builtin_amdgcn_workgroup_id_y();
    if (m >= p.M) return;

    g_cu32x4_p mid_v4 = (g_cu32x4_p)p.mid_addr;
    g_ctier_p tbl = (g_ctier_p)p.table_addr;
    g_cu32_p idx_b = (g_cu32_p)p.idx_addr;
    g_cf32_p rw_b = (g_cf32_p)p.rw_addr;

    const uint32_t v2_w_row = p.K >> 4u;
    const uint32_t gpr = p.K >> 6u;
    const uint32_t v4_x_row = p.K >> 3u;
    const uint64_t w_off = (uint64_t)m * v2_w_row;
    const uint64_t g_off = (uint64_t)m * gpr;

    float routed_acc = 0.0f;
    uint32_t bad_ent = 0u;
    for (uint32_t k = 0u; k < 8u; ++k) {
        const uint32_t sk = s * 8u + k;
        const uint32_t expert = idx_b[sk];
        if (expert >= p.num_experts) {
            bad_ent = 1u;
            continue;
        }
        const g_ctier_p ent = tbl + expert;
        const uint64_t dw = ent->dw;
        const uint64_t ds = ent->ds;
        const uint64_t db = ent->db;
        if (dw == 0ull || ds == 0ull || db == 0ull) {
            bad_ent = 1u;
            continue;
        }

        g_cu32x2_p w_v2 = (g_cu32x2_p)dw;
        g_cu16_p s_b = (g_cu16_p)ds;
        g_cu16_p b_b = (g_cu16_p)db;

        const float rw = rw_b[sk];
        const uint64_t x_off = (uint64_t)sk * v4_x_row;

        float acc = 0.0f;
        for (uint32_t blk = 0u; blk < v2_w_row; blk += 32u) {
            const uint32_t vi = blk + lane;
            if (vi < v2_w_row) {
                const u32x4 xa = mid_v4[x_off + vi * 2u + 0u];
                const u32x4 xb_v = mid_v4[x_off + vi * 2u + 1u];
                const u32x2 wv = w_v2[w_off + vi];
                const uint32_t grp = vi >> 2u;
                const float sc = bf16_to_f32(s_b[g_off + grp]);
                const float bi = bf16_to_f32(b_b[g_off + grp]);
                float xsum = 0.0f;
                const float dot = dot16_u4_bf16x16(wv, xa, xb_v, &xsum);
                acc += fma_f32(dot, sc, xsum * bi);
            }
        }
        const float val = wave32_sum(acc, lane);
        if (lane == 0u) {
            routed_acc = fma_f32(rw, bf16_to_f32(f32_to_bf16(val)), routed_acc);
        }
    }

    if (lane == 0u) {
        if (bad_ent) {
            g_u16_p hyp = (g_u16_p)p.hyper_addr;
            if (p.hc_inject_addr != 0ull) {
                const uint64_t hb = (uint64_t)s * (4u * p.M) + m;
                for (uint32_t c = 0u; c < 4u; ++c) hyp[hb + (uint64_t)c * p.M] = 0x7fc0u;
            } else {
                hyp[(uint64_t)s * p.M + m] = 0x7fc0u;
            }
            return;
        }
        const float routed = bf16_to_f32(f32_to_bf16(routed_acc));
        const float sg_logit = bf16_to_f32(((g_cu16_p)p.sh_egate_addr)[s]);
        const float sg_w = 1.0f / (1.0f + fast_expf(-sg_logit));
        const float sh_v = bf16_to_f32(((g_cu16_p)p.sh_out_addr)[(uint64_t)s * p.M + m]);
        const float mlp_out = bf16_to_f32(f32_to_bf16(fma_f32(sg_w, sh_v, routed)));

        g_u16_p hyp = (g_u16_p)p.hyper_addr;
        if (p.hc_inject_addr != 0ull) {
            g_cf32_p inj = (g_cf32_p)p.hc_inject_addr;
            const uint64_t hb = (uint64_t)s * (4u * p.M) + m;
            for (uint32_t c = 0u; c < 4u; ++c) {
                const float hv = bf16_to_f32(hyp[hb + (uint64_t)c * p.M]);
                hyp[hb + (uint64_t)c * p.M] = f32_to_bf16(fma_f32(mlp_out, inj[s * 4u + c], hv));
            }
        } else {
            hyp[(uint64_t)s * p.M + m] = f32_to_bf16(mlp_out);
        }
    }
}

// ============================================================================
// 23. RDNA 4 Exact Integer-Code WMMA 8-bit Affine MatMul (`v_wmma_f32_16x16x16_bf16`)
//     Matches abi.Qwen4QmmAffine8Args (`group_size` 64 or 128, `K % group_size == 0`,
//     all 5 `out_mode`s). Zero LDS, zero workgroup barriers, zero stack!
//     Grid: (ceil(M/64), ceil(S/16), 1), Block: (128, 1, 1) -> 4 waves x 16 rows x 16 tokens!
// ============================================================================
static inline int16_t u8_to_exact_bf16(uint32_t q) {
    // Every integer 0..255 is 100% bit-exact in BF16 (lower 16 bits of float32 are all zero).
    return (int16_t)(uint16_t)(f32_to_u32((float)q) >> 16u);
}

__attribute__((amdgpu_kernel))
void amd_qmm_affine8_wmma(QmmAffine8Args p) {
    const uint32_t tid = __builtin_amdgcn_workitem_id_x();
    const uint32_t w = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t half = lane >> 4u;
    const uint32_t rc = lane & 15u;

    const uint32_t m_tile = __builtin_amdgcn_workgroup_id_x() * 64u + w * 16u;
    const uint32_t s_tile = __builtin_amdgcn_workgroup_id_y() * 16u;
    if (m_tile >= p.M || s_tile >= p.S || (p.group_size != 64u && p.group_size != 128u)) return;
    if ((p.K & (p.group_size - 1u)) != 0u) return;

    const uint32_t m_load = m_tile + rc;
    const uint32_t s_load = s_tile + rc;
    const uint32_t gpr = p.K / p.group_size;
    const uint32_t sub_per_grp = p.group_size >> 4u; // 4 (g=64) or 8 (g=128)

    g_cu32x2_p w_v2 = (g_cu32x2_p)p.w_addr;
    g_cu32x4_p x_v4 = (g_cu32x4_p)p.x_addr;
    g_cu16_p s_b = (g_cu16_p)p.s_addr;
    g_cu16_p b_b = (g_cu16_p)p.b_addr;

    const uint64_t w_row_v2 = (uint64_t)m_load * (uint64_t)(p.K >> 3u);
    const uint64_t x_row_v4 = (uint64_t)s_load * (uint64_t)(p.K >> 3u);
    const uint64_t g_row = (uint64_t)m_load * (uint64_t)gpr;

    f32x8 total = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };

    for (uint32_t g = 0u; g < gpr; ++g) {
        f32x8 acc_q = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
        float xsum_half = 0.0f;
        const uint32_t g_v8_base = g * (p.group_size >> 3u);

        for (uint32_t sub = 0u; sub < sub_per_grp; ++sub) {
            const uint32_t v8_idx = g_v8_base + sub * 2u + half;
            i16x8 va;
            if (m_load < p.M) {
                const u32x2 wv = w_v2[w_row_v2 + v8_idx];
                va[0] = u8_to_exact_bf16(wv.x & 0xffu);
                va[1] = u8_to_exact_bf16((wv.x >> 8u) & 0xffu);
                va[2] = u8_to_exact_bf16((wv.x >> 16u) & 0xffu);
                va[3] = u8_to_exact_bf16(wv.x >> 24u);
                va[4] = u8_to_exact_bf16(wv.y & 0xffu);
                va[5] = u8_to_exact_bf16((wv.y >> 8u) & 0xffu);
                va[6] = u8_to_exact_bf16((wv.y >> 16u) & 0xffu);
                va[7] = u8_to_exact_bf16(wv.y >> 24u);
            } else {
                for (uint32_t i = 0u; i < 8u; ++i) va[i] = 0;
            }

            i16x8 vb;
            if (s_load < p.S) {
                const u32x4 xv = x_v4[x_row_v4 + v8_idx];
                vb[0] = (int16_t)(uint16_t)(xv.x & 0xffffu);
                vb[1] = (int16_t)(uint16_t)(xv.x >> 16u);
                vb[2] = (int16_t)(uint16_t)(xv.y & 0xffffu);
                vb[3] = (int16_t)(uint16_t)(xv.y >> 16u);
                vb[4] = (int16_t)(uint16_t)(xv.z & 0xffffu);
                vb[5] = (int16_t)(uint16_t)(xv.z >> 16u);
                vb[6] = (int16_t)(uint16_t)(xv.w & 0xffffu);
                vb[7] = (int16_t)(uint16_t)(xv.w >> 16u);
                xsum_half += u32_to_f32((xv.x & 0xffffu) << 16u) + u32_to_f32(xv.x & 0xffff0000u) +
                             u32_to_f32((xv.y & 0xffffu) << 16u) + u32_to_f32(xv.y & 0xffff0000u) +
                             u32_to_f32((xv.z & 0xffffu) << 16u) + u32_to_f32(xv.z & 0xffff0000u) +
                             u32_to_f32((xv.w & 0xffffu) << 16u) + u32_to_f32(xv.w & 0xffff0000u);
            } else {
                for (uint32_t i = 0u; i < 8u; ++i) vb[i] = 0;
            }

            acc_q = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(va, vb, acc_q);
        }

        const float xsum = xsum_half + wave32_shfl_xor(xsum_half, 16u, lane);
        const float my_sc = (m_load < p.M) ? bf16_to_f32(s_b[g_row + g]) : 0.0f;
        const float my_bi = (m_load < p.M) ? bf16_to_f32(b_b[g_row + g]) : 0.0f;
        const uint32_t row_base = half * 8u;
        for (uint32_t i = 0u; i < 8u; ++i) {
            const float sc = wave32_shfl(my_sc, row_base + i);
            const float bi = wave32_shfl(my_bi, row_base + i);
            total[i] += fma_f32(acc_q[i], sc, xsum * bi);
        }
    }

    if (s_load < p.S) {
        const uint32_t row_base = m_tile + half * 8u;
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t row = row_base + i;
            if (row >= p.M) continue;
            const float row_sum = total[i];
            const uint64_t out_idx = (uint64_t)s_load * p.M + row;
            if (p.out_mode == 0u) {
                ((g_u16_p)p.y_addr)[out_idx] = f32_to_bf16(row_sum);
            } else if (p.out_mode == 1u) {
                ((g_f32_p)p.y_addr)[out_idx] = row_sum;
            } else if (p.out_mode == 4u) {
                const float xv = bf16_to_f32(f32_to_bf16(row_sum));
                g_cf32_p inj = (g_cf32_p)p.extra_addr;
                g_u16_p hyp = (g_u16_p)p.y_addr;
                const uint64_t hb = (uint64_t)s_load * (4u * p.M) + row;
                for (uint32_t c = 0u; c < 4u; ++c) {
                    const float hv = bf16_to_f32(hyp[hb + (uint64_t)c * p.M]);
                    hyp[hb + (uint64_t)c * p.M] = f32_to_bf16(fma_f32(xv, inj[s_load * 4u + c], hv));
                }
            } else {
                const float v = bf16_to_f32(f32_to_bf16(row_sum)) * 0.25f;
                if (p.out_mode == 2u) {
                    ((g_u16_p)p.y_addr)[out_idx] = f32_to_bf16(v / (1.0f + fast_expf(-v)));
                } else if (p.out_mode == 3u) {
                    ((g_f32_p)p.y_addr)[out_idx] = 2.0f / (1.0f + fast_expf(-v));
                }
            }
        }
    }
}

// ============================================================================
// 24. RDNA 4 WMMA Fused Shared Expert Affine8 (g=128) Gate+Up+SiLU*Up
//     Matches abi.AmdShGateUpWmmaArgs. Reads X once for both Gate and Up!
//     Grid: (ceil(H/64), ceil(S/16), 1), Block: (128, 1, 1)
// ============================================================================
typedef struct {
    uint64_t x_addr;
    uint64_t gw_addr;
    uint64_t gs_addr;
    uint64_t gb_addr;
    uint64_t uw_addr;
    uint64_t us_addr;
    uint64_t ub_addr;
    uint64_t out_addr;
    uint32_t H;
    uint32_t K;
    uint32_t S;
    uint32_t _pad0;
} AmdShGateUpWmmaArgs;

__attribute__((amdgpu_kernel))
void amd_sh_gate_up_wmma(AmdShGateUpWmmaArgs p) {
    const uint32_t tid = __builtin_amdgcn_workitem_id_x();
    const uint32_t w = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t half = lane >> 4u;
    const uint32_t rc = lane & 15u;

    const uint32_t h_tile = __builtin_amdgcn_workgroup_id_x() * 64u + w * 16u;
    const uint32_t s_tile = __builtin_amdgcn_workgroup_id_y() * 16u;
    if (h_tile >= p.H || s_tile >= p.S || (p.K & 127u) != 0u) return;

    const uint32_t h_load = h_tile + rc;
    const uint32_t s_load = s_tile + rc;
    const uint32_t gpr = p.K >> 7u; // group_size = 128

    g_cu32x2_p gw_v2 = (g_cu32x2_p)p.gw_addr;
    g_cu16_p gs_b = (g_cu16_p)p.gs_addr;
    g_cu16_p gb_b = (g_cu16_p)p.gb_addr;
    g_cu32x2_p uw_v2 = (g_cu32x2_p)p.uw_addr;
    g_cu16_p us_b = (g_cu16_p)p.us_addr;
    g_cu16_p ub_b = (g_cu16_p)p.ub_addr;
    g_cu32x4_p x_v4 = (g_cu32x4_p)p.x_addr;

    const uint64_t w_row_v2 = (uint64_t)h_load * (uint64_t)(p.K >> 3u);
    const uint64_t x_row_v4 = (uint64_t)s_load * (uint64_t)(p.K >> 3u);
    const uint64_t g_row = (uint64_t)h_load * (uint64_t)gpr;

    f32x8 g_tot = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    f32x8 u_tot = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };

    for (uint32_t g = 0u; g < gpr; ++g) {
        f32x8 g_acc = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
        f32x8 u_acc = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
        float xsum_half = 0.0f;
        const uint32_t g_v8_base = g * 16u;

        for (uint32_t sub = 0u; sub < 8u; ++sub) {
            const uint32_t v8_idx = g_v8_base + sub * 2u + half;
            i16x8 vb;
            if (s_load < p.S) {
                const u32x4 xv = x_v4[x_row_v4 + v8_idx];
                vb[0] = (int16_t)(uint16_t)(xv.x & 0xffffu);
                vb[1] = (int16_t)(uint16_t)(xv.x >> 16u);
                vb[2] = (int16_t)(uint16_t)(xv.y & 0xffffu);
                vb[3] = (int16_t)(uint16_t)(xv.y >> 16u);
                vb[4] = (int16_t)(uint16_t)(xv.z & 0xffffu);
                vb[5] = (int16_t)(uint16_t)(xv.z >> 16u);
                vb[6] = (int16_t)(uint16_t)(xv.w & 0xffffu);
                vb[7] = (int16_t)(uint16_t)(xv.w >> 16u);
                xsum_half += u32_to_f32((xv.x & 0xffffu) << 16u) + u32_to_f32(xv.x & 0xffff0000u) +
                             u32_to_f32((xv.y & 0xffffu) << 16u) + u32_to_f32(xv.y & 0xffff0000u) +
                             u32_to_f32((xv.z & 0xffffu) << 16u) + u32_to_f32(xv.z & 0xffff0000u) +
                             u32_to_f32((xv.w & 0xffffu) << 16u) + u32_to_f32(xv.w & 0xffff0000u);
            } else {
                for (uint32_t i = 0u; i < 8u; ++i) vb[i] = 0;
            }

            i16x8 va_g;
            i16x8 va_u;
            if (h_load < p.H) {
                const u32x2 gw = gw_v2[w_row_v2 + v8_idx];
                const u32x2 uw = uw_v2[w_row_v2 + v8_idx];
                va_g[0] = u8_to_exact_bf16(gw.x & 0xffu);
                va_g[1] = u8_to_exact_bf16((gw.x >> 8u) & 0xffu);
                va_g[2] = u8_to_exact_bf16((gw.x >> 16u) & 0xffu);
                va_g[3] = u8_to_exact_bf16(gw.x >> 24u);
                va_g[4] = u8_to_exact_bf16(gw.y & 0xffu);
                va_g[5] = u8_to_exact_bf16((gw.y >> 8u) & 0xffu);
                va_g[6] = u8_to_exact_bf16((gw.y >> 16u) & 0xffu);
                va_g[7] = u8_to_exact_bf16(gw.y >> 24u);

                va_u[0] = u8_to_exact_bf16(uw.x & 0xffu);
                va_u[1] = u8_to_exact_bf16((uw.x >> 8u) & 0xffu);
                va_u[2] = u8_to_exact_bf16((uw.x >> 16u) & 0xffu);
                va_u[3] = u8_to_exact_bf16(uw.x >> 24u);
                va_u[4] = u8_to_exact_bf16(uw.y & 0xffu);
                va_u[5] = u8_to_exact_bf16((uw.y >> 8u) & 0xffu);
                va_u[6] = u8_to_exact_bf16((uw.y >> 16u) & 0xffu);
                va_u[7] = u8_to_exact_bf16(uw.y >> 24u);
            } else {
                for (uint32_t i = 0u; i < 8u; ++i) { va_g[i] = 0; va_u[i] = 0; }
            }

            g_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(va_g, vb, g_acc);
            u_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(va_u, vb, u_acc);
        }

        const float xsum = xsum_half + wave32_shfl_xor(xsum_half, 16u, lane);
        const float my_gsc = (h_load < p.H) ? bf16_to_f32(gs_b[g_row + g]) : 0.0f;
        const float my_gbi = (h_load < p.H) ? bf16_to_f32(gb_b[g_row + g]) : 0.0f;
        const float my_usc = (h_load < p.H) ? bf16_to_f32(us_b[g_row + g]) : 0.0f;
        const float my_ubi = (h_load < p.H) ? bf16_to_f32(ub_b[g_row + g]) : 0.0f;
        const uint32_t row_base = half * 8u;
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t sl = row_base + i;
            g_tot[i] += fma_f32(g_acc[i], wave32_shfl(my_gsc, sl), xsum * wave32_shfl(my_gbi, sl));
            u_tot[i] += fma_f32(u_acc[i], wave32_shfl(my_usc, sl), xsum * wave32_shfl(my_ubi, sl));
        }
    }

    if (s_load < p.S) {
        g_u16_p out_b = (g_u16_p)p.out_addr;
        const uint32_t row_base = h_tile + half * 8u;
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t h = row_base + i;
            if (h >= p.H) continue;
            const float gf = bf16_to_f32(f32_to_bf16(g_tot[i]));
            const float uf = bf16_to_f32(f32_to_bf16(u_tot[i]));
            out_b[(uint64_t)s_load * p.H + h] = f32_to_bf16((gf / (1.0f + fast_expf(-gf))) * uf);
        }
    }
}

// ============================================================================
// 25. Expert-Grouped MoE Prefill Tile Builder (TILE_T=16, NUM_EXPERTS=256)
//     Matches abi.Qwen4MoeGroupArgs. Grid: (1, 1, 1), Block: (256, 1, 1)
// ============================================================================
typedef struct {
    uint64_t idx_addr;
    uint64_t tile_expert_addr;
    uint64_t tile_count_addr;
    uint64_t tile_sk_addr;
    uint64_t num_tiles_addr;
    uint32_t total_pairs;
    uint32_t max_tiles;
    uint64_t hist_addr;
} MoeGroupArgs;

static __attribute__((address_space(3), loader_uninitialized)) uint32_t g_mg_cnt[256];
static __attribute__((address_space(3), loader_uninitialized)) uint32_t g_mg_base[256];
static __attribute__((address_space(3), loader_uninitialized)) uint32_t g_mg_cur[256];
static __attribute__((address_space(3), loader_uninitialized)) uint32_t g_mg_wgtot[8];

static inline uint32_t wave32_shfl_u32(uint32_t v, uint32_t src_lane) {
    return (uint32_t)__builtin_amdgcn_ds_bpermute((int32_t)(src_lane << 2u), (int32_t)v);
}

__attribute__((amdgpu_kernel))
void amd_moe_group(MoeGroupArgs p) {
    const uint32_t tid = __builtin_amdgcn_workitem_id_x();
    const uint32_t sg = tid >> 5u;
    const uint32_t lane = tid & 31u;
    g_cu32_p idx_b = (g_cu32_p)p.idx_addr;

    g_mg_cnt[tid] = 0u;
    g_mg_cur[tid] = 0u;
    wg_barrier();

    for (uint32_t i = tid; i < p.total_pairs; i += 256u) {
        const uint32_t e = idx_b[i];
        if (e < 256u) __atomic_fetch_add(&g_mg_cnt[e], 1u, __ATOMIC_RELAXED);
    }
    wg_barrier();

    const uint32_t cnt = g_mg_cnt[tid];
    if (p.hist_addr != 0ull && cnt > 0u) {
        ((g_u32_p)p.hist_addr)[tid] += cnt;
    }
    const uint32_t my_tiles = (cnt + 31u) >> 5u;

    uint32_t val = my_tiles;
    uint32_t prev;
    prev = wave32_shfl_u32(val, (lane >= 1u) ? (lane - 1u) : 0u);   if (lane >= 1u) val += prev;
    prev = wave32_shfl_u32(val, (lane >= 2u) ? (lane - 2u) : 0u);   if (lane >= 2u) val += prev;
    prev = wave32_shfl_u32(val, (lane >= 4u) ? (lane - 4u) : 0u);   if (lane >= 4u) val += prev;
    prev = wave32_shfl_u32(val, (lane >= 8u) ? (lane - 8u) : 0u);   if (lane >= 8u) val += prev;
    prev = wave32_shfl_u32(val, (lane >= 16u) ? (lane - 16u) : 0u); if (lane >= 16u) val += prev;

    const uint32_t sg_exc = val - my_tiles;
    if (lane == 31u) g_mg_wgtot[sg] = val;
    wg_barrier();

    uint32_t sg_off = 0u;
    for (uint32_t s = 0u; s < sg; ++s) sg_off += g_mg_wgtot[s];
    const uint32_t t_base = sg_off + sg_exc;
    g_mg_base[tid] = t_base;

    if (tid == 255u) {
        const uint32_t tot = t_base + my_tiles;
        ((g_u32_p)p.num_tiles_addr)[0] = (tot < p.max_tiles) ? tot : p.max_tiles;
    }

    g_u32_p te_b = (g_u32_p)p.tile_expert_addr;
    g_u32_p tc_b = (g_u32_p)p.tile_count_addr;
    for (uint32_t t = 0u; t < my_tiles; ++t) {
        const uint32_t tidx = t_base + t;
        if (tidx < p.max_tiles) {
            te_b[tidx] = tid;
            const uint32_t rem = cnt - t * 32u;
            tc_b[tidx] = (rem < 32u) ? rem : 32u;
        }
    }
    wg_barrier();

    g_u32_p tsk_b = (g_u32_p)p.tile_sk_addr;
    for (uint32_t i = tid; i < p.total_pairs; i += 256u) {
        const uint32_t e = idx_b[i];
        if (e < 256u) {
            const uint32_t pos = __atomic_fetch_add(&g_mg_cur[e], 1u, __ATOMIC_RELAXED);
            const uint32_t tidx = g_mg_base[e] + (pos >> 5u);
            if (tidx < p.max_tiles) {
                tsk_b[tidx * 32u + (pos & 31u)] = i;
            }
        }
    }
}

// ============================================================================
// 26. RDNA 4 Grouped WMMA Tiered MoE Gate+Up+SiLU*Up (Q4 g=64, TILE_T=32)
//     Matches abi.AmdMoeGateUpWmmaTierArgs.
//     Loads each expert's 128B coalesced Q4 weight super-block into wave-private
//     LDS ONCE and reuses it across up to 32 tokens (2x 16-tok WMMA sub-tiles)!
//     Grid: (ceil(H/64), max_tiles, 1), Block: (128, 1, 1)
// ============================================================================
typedef struct {
    uint64_t x_addr;
    uint64_t table_addr;
    uint64_t tile_expert_addr;
    uint64_t tile_count_addr;
    uint64_t tile_sk_addr;
    uint64_t num_tiles_addr;
    uint64_t out_addr;
    uint32_t H;
    uint32_t K;
    uint32_t num_experts;
    uint32_t _pad0;
} AmdMoeGateUpWmmaTierArgs;

static __attribute__((address_space(3), loader_uninitialized)) uint32_t g_mgu_sk[32];
static __attribute__((address_space(3), loader_uninitialized)) uint32_t g_mgu_gw[4][16][32];
static __attribute__((address_space(3), loader_uninitialized)) uint32_t g_mgu_uw[4][16][32];

static inline int16_t u4_to_exact_bf16(uint32_t q) {
    // Every 4-bit integer 0..15 is 100% bit-exact in BF16.
    return (int16_t)(uint16_t)(f32_to_u32((float)q) >> 16u);
}

__attribute__((amdgpu_kernel))
void amd_moe_gate_up_wmma_tier(AmdMoeGateUpWmmaTierArgs p) {
    const uint32_t tile_id = __builtin_amdgcn_workgroup_id_y();
    if (tile_id >= ((g_cu32_p)p.num_tiles_addr)[0]) return;
    if ((p.K & 255u) != 0u) return;

    const uint32_t tid = __builtin_amdgcn_workitem_id_x();
    const uint32_t expert = ((g_cu32_p)p.tile_expert_addr)[tile_id];
    const uint32_t cnt = ((g_cu32_p)p.tile_count_addr)[tile_id];
    if (tid < 32u) {
        g_mgu_sk[tid] = (tid < cnt) ? ((g_cu32_p)p.tile_sk_addr)[tile_id * 32u + tid] : 0u;
    }
    wg_barrier();

    const uint32_t w = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t half = lane >> 4u;
    const uint32_t rc = lane & 15u;
    const uint32_t h_tile = __builtin_amdgcn_workgroup_id_x() * 64u + w * 16u;
    if (h_tile >= p.H) return;

    const uint32_t tok0_valid = (rc < cnt) ? 1u : 0u;
    const uint32_t tok1_valid = ((rc + 16u) < cnt) ? 1u : 0u;
    const uint32_t has_t1 = (cnt > 16u) ? 1u : 0u;
    const uint32_t sk0 = tok0_valid ? g_mgu_sk[rc] : 0u;
    const uint32_t sk1 = tok1_valid ? g_mgu_sk[rc + 16u] : 0u;

    if (expert >= 256u || expert >= p.num_experts) {
        g_u16_p out_b = (g_u16_p)p.out_addr;
        const uint32_t row_base = h_tile + half * 8u;
        for (uint32_t i = 0u; i < 8u; ++i) {
            if (row_base + i < p.H) {
                if (tok0_valid) out_b[(uint64_t)sk0 * p.H + (row_base + i)] = 0x7fc0u;
                if (tok1_valid) out_b[(uint64_t)sk1 * p.H + (row_base + i)] = 0x7fc0u;
            }
        }
        return;
    }

    const g_ctier_p ent = ((g_ctier_p)p.table_addr) + expert;
    const uint64_t gw_addr = ent->gw;
    const uint64_t gs_addr = ent->gs;
    const uint64_t gb_addr = ent->gb;
    const uint64_t uw_addr = ent->uw;
    const uint64_t us_addr = ent->us;
    const uint64_t ub_addr = ent->ub;
    if (gw_addr == 0ull || gs_addr == 0ull || gb_addr == 0ull ||
        uw_addr == 0ull || us_addr == 0ull || ub_addr == 0ull) {
        g_u16_p out_b = (g_u16_p)p.out_addr;
        const uint32_t row_base = h_tile + half * 8u;
        for (uint32_t i = 0u; i < 8u; ++i) {
            if (row_base + i < p.H) {
                if (tok0_valid) out_b[(uint64_t)sk0 * p.H + (row_base + i)] = 0x7fc0u;
                if (tok1_valid) out_b[(uint64_t)sk1 * p.H + (row_base + i)] = 0x7fc0u;
            }
        }
        return;
    }

    const uint32_t h_load = h_tile + rc;
    const uint32_t gpr = p.K >> 6u;
    const uint32_t v8_row = p.K >> 3u;
    const uint32_t n_sb = p.K >> 8u;

    g_cu32_p gw_u32 = (g_cu32_p)gw_addr;
    g_cu16_p gs_b = (g_cu16_p)gs_addr;
    g_cu16_p gb_b = (g_cu16_p)gb_addr;
    g_cu32_p uw_u32 = (g_cu32_p)uw_addr;
    g_cu16_p us_b = (g_cu16_p)us_addr;
    g_cu16_p ub_b = (g_cu16_p)ub_addr;
    g_cu32x4_p x_v4 = (g_cu32x4_p)p.x_addr;

    const uint64_t x0_row_v4 = (uint64_t)(sk0 >> 3u) * (uint64_t)v8_row;
    const uint64_t x1_row_v4 = (uint64_t)(sk1 >> 3u) * (uint64_t)v8_row;
    const uint64_t g_row = (uint64_t)h_load * (uint64_t)gpr;

    f32x8 g_tot0 = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    f32x8 u_tot0 = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    f32x8 g_tot1 = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    f32x8 u_tot1 = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };

    for (uint32_t sb = 0u; sb < n_sb; ++sb) {
        const uint32_t sb_v8 = sb * 32u;
        for (uint32_t r = 0u; r < 16u; ++r) {
            const uint32_t hr = h_tile + r;
            if (hr < p.H) {
                const uint64_t off = (uint64_t)hr * (uint64_t)v8_row + sb_v8 + lane;
                g_mgu_gw[w][r][lane] = gw_u32[off];
                g_mgu_uw[w][r][lane] = uw_u32[off];
            } else {
                g_mgu_gw[w][r][lane] = 0u;
                g_mgu_uw[w][r][lane] = 0u;
            }
        }

        for (uint32_t gg = 0u; gg < 4u; ++gg) {
            const uint32_t g = sb * 4u + gg;
            f32x8 g_acc0 = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
            f32x8 u_acc0 = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
            f32x8 g_acc1 = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
            f32x8 u_acc1 = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
            float xsum0_half = 0.0f;
            float xsum1_half = 0.0f;
            const uint32_t g_v8_base = g * 8u;
            const uint32_t l_base = gg * 8u;

            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                const uint32_t v8_idx = g_v8_base + sub * 2u + half;
                const uint32_t l_idx = l_base + sub * 2u + half;

                const uint32_t gw = g_mgu_gw[w][rc][l_idx];
                const uint32_t uw = g_mgu_uw[w][rc][l_idx];
                i16x8 va_g;
                i16x8 va_u;
                va_g[0] = u4_to_exact_bf16((gw >> 0u) & 0xfu);
                va_g[1] = u4_to_exact_bf16((gw >> 4u) & 0xfu);
                va_g[2] = u4_to_exact_bf16((gw >> 8u) & 0xfu);
                va_g[3] = u4_to_exact_bf16((gw >> 12u) & 0xfu);
                va_g[4] = u4_to_exact_bf16((gw >> 16u) & 0xfu);
                va_g[5] = u4_to_exact_bf16((gw >> 20u) & 0xfu);
                va_g[6] = u4_to_exact_bf16((gw >> 24u) & 0xfu);
                va_g[7] = u4_to_exact_bf16((gw >> 28u) & 0xfu);

                va_u[0] = u4_to_exact_bf16((uw >> 0u) & 0xfu);
                va_u[1] = u4_to_exact_bf16((uw >> 4u) & 0xfu);
                va_u[2] = u4_to_exact_bf16((uw >> 8u) & 0xfu);
                va_u[3] = u4_to_exact_bf16((uw >> 12u) & 0xfu);
                va_u[4] = u4_to_exact_bf16((uw >> 16u) & 0xfu);
                va_u[5] = u4_to_exact_bf16((uw >> 20u) & 0xfu);
                va_u[6] = u4_to_exact_bf16((uw >> 24u) & 0xfu);
                va_u[7] = u4_to_exact_bf16((uw >> 28u) & 0xfu);

                i16x8 vb0;
                if (tok0_valid) {
                    const u32x4 xv = x_v4[x0_row_v4 + v8_idx];
                    vb0[0] = (int16_t)(uint16_t)(xv.x & 0xffffu);
                    vb0[1] = (int16_t)(uint16_t)(xv.x >> 16u);
                    vb0[2] = (int16_t)(uint16_t)(xv.y & 0xffffu);
                    vb0[3] = (int16_t)(uint16_t)(xv.y >> 16u);
                    vb0[4] = (int16_t)(uint16_t)(xv.z & 0xffffu);
                    vb0[5] = (int16_t)(uint16_t)(xv.z >> 16u);
                    vb0[6] = (int16_t)(uint16_t)(xv.w & 0xffffu);
                    vb0[7] = (int16_t)(uint16_t)(xv.w >> 16u);
                    xsum0_half += u32_to_f32((xv.x & 0xffffu) << 16u) + u32_to_f32(xv.x & 0xffff0000u) +
                                  u32_to_f32((xv.y & 0xffffu) << 16u) + u32_to_f32(xv.y & 0xffff0000u) +
                                  u32_to_f32((xv.z & 0xffffu) << 16u) + u32_to_f32(xv.z & 0xffff0000u) +
                                  u32_to_f32((xv.w & 0xffffu) << 16u) + u32_to_f32(xv.w & 0xffff0000u);
                } else {
                    for (uint32_t i = 0u; i < 8u; ++i) vb0[i] = 0;
                }
                g_acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(va_g, vb0, g_acc0);
                u_acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(va_u, vb0, u_acc0);

                if (has_t1) {
                    i16x8 vb1;
                    if (tok1_valid) {
                        const u32x4 xv = x_v4[x1_row_v4 + v8_idx];
                        vb1[0] = (int16_t)(uint16_t)(xv.x & 0xffffu);
                        vb1[1] = (int16_t)(uint16_t)(xv.x >> 16u);
                        vb1[2] = (int16_t)(uint16_t)(xv.y & 0xffffu);
                        vb1[3] = (int16_t)(uint16_t)(xv.y >> 16u);
                        vb1[4] = (int16_t)(uint16_t)(xv.z & 0xffffu);
                        vb1[5] = (int16_t)(uint16_t)(xv.z >> 16u);
                        vb1[6] = (int16_t)(uint16_t)(xv.w & 0xffffu);
                        vb1[7] = (int16_t)(uint16_t)(xv.w >> 16u);
                        xsum1_half += u32_to_f32((xv.x & 0xffffu) << 16u) + u32_to_f32(xv.x & 0xffff0000u) +
                                      u32_to_f32((xv.y & 0xffffu) << 16u) + u32_to_f32(xv.y & 0xffff0000u) +
                                      u32_to_f32((xv.z & 0xffffu) << 16u) + u32_to_f32(xv.z & 0xffff0000u) +
                                      u32_to_f32((xv.w & 0xffffu) << 16u) + u32_to_f32(xv.w & 0xffff0000u);
                    } else {
                        for (uint32_t i = 0u; i < 8u; ++i) vb1[i] = 0;
                    }
                    g_acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(va_g, vb1, g_acc1);
                    u_acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(va_u, vb1, u_acc1);
                }
            }

            const float xsum0 = xsum0_half + wave32_shfl_xor(xsum0_half, 16u, lane);
            const float xsum1 = has_t1 ? (xsum1_half + wave32_shfl_xor(xsum1_half, 16u, lane)) : 0.0f;
            const float my_gsc = (h_load < p.H) ? bf16_to_f32(gs_b[g_row + g]) : 0.0f;
            const float my_gbi = (h_load < p.H) ? bf16_to_f32(gb_b[g_row + g]) : 0.0f;
            const float my_usc = (h_load < p.H) ? bf16_to_f32(us_b[g_row + g]) : 0.0f;
            const float my_ubi = (h_load < p.H) ? bf16_to_f32(ub_b[g_row + g]) : 0.0f;
            const uint32_t row_base = half * 8u;
            for (uint32_t i = 0u; i < 8u; ++i) {
                const uint32_t sl = row_base + i;
                const float gsc = wave32_shfl(my_gsc, sl);
                const float gbi = wave32_shfl(my_gbi, sl);
                const float usc = wave32_shfl(my_usc, sl);
                const float ubi = wave32_shfl(my_ubi, sl);
                g_tot0[i] += fma_f32(g_acc0[i], gsc, xsum0 * gbi);
                u_tot0[i] += fma_f32(u_acc0[i], usc, xsum0 * ubi);
                if (has_t1) {
                    g_tot1[i] += fma_f32(g_acc1[i], gsc, xsum1 * gbi);
                    u_tot1[i] += fma_f32(u_acc1[i], usc, xsum1 * ubi);
                }
            }
        }
    }

    g_u16_p out_b = (g_u16_p)p.out_addr;
    const uint32_t row_base = h_tile + half * 8u;
    if (tok0_valid) {
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t h = row_base + i;
            if (h >= p.H) continue;
            const float gf = bf16_to_f32(f32_to_bf16(g_tot0[i]));
            const float uf = bf16_to_f32(f32_to_bf16(u_tot0[i]));
            out_b[(uint64_t)sk0 * p.H + h] = f32_to_bf16((gf / (1.0f + fast_expf(-gf))) * uf);
        }
    }
    if (tok1_valid) {
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t h = row_base + i;
            if (h >= p.H) continue;
            const float gf = bf16_to_f32(f32_to_bf16(g_tot1[i]));
            const float uf = bf16_to_f32(f32_to_bf16(u_tot1[i]));
            out_b[(uint64_t)sk1 * p.H + h] = f32_to_bf16((gf / (1.0f + fast_expf(-gf))) * uf);
        }
    }
}

// ============================================================================
// 27. RDNA 4 Grouped WMMA Tiered MoE Down (Q4 g=64, TILE_T=32)
//     Matches abi.AmdMoeDownWmmaTierArgs.
//     Grid: (ceil(M/64), max_tiles, 1), Block: (128, 1, 1)
// ============================================================================
typedef struct {
    uint64_t mid_addr;
    uint64_t table_addr;
    uint64_t tile_expert_addr;
    uint64_t tile_count_addr;
    uint64_t tile_sk_addr;
    uint64_t num_tiles_addr;
    uint64_t out_addr;
    uint32_t M;
    uint32_t K;
    uint32_t num_experts;
    uint32_t _pad0;
} AmdMoeDownWmmaTierArgs;

static __attribute__((address_space(3), loader_uninitialized)) uint32_t g_mdn_sk[32];
static __attribute__((address_space(3), loader_uninitialized)) uint32_t g_mdn_dw[4][16][32];

__attribute__((amdgpu_kernel))
void amd_moe_down_wmma_tier(AmdMoeDownWmmaTierArgs p) {
    const uint32_t tile_id = __builtin_amdgcn_workgroup_id_y();
    if (tile_id >= ((g_cu32_p)p.num_tiles_addr)[0]) return;
    if ((p.K & 255u) != 0u) return;

    const uint32_t tid = __builtin_amdgcn_workitem_id_x();
    const uint32_t expert = ((g_cu32_p)p.tile_expert_addr)[tile_id];
    const uint32_t cnt = ((g_cu32_p)p.tile_count_addr)[tile_id];
    if (tid < 32u) {
        g_mdn_sk[tid] = (tid < cnt) ? ((g_cu32_p)p.tile_sk_addr)[tile_id * 32u + tid] : 0u;
    }
    wg_barrier();

    const uint32_t w = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t half = lane >> 4u;
    const uint32_t rc = lane & 15u;
    const uint32_t m_tile = __builtin_amdgcn_workgroup_id_x() * 64u + w * 16u;
    if (m_tile >= p.M) return;

    const uint32_t tok0_valid = (rc < cnt) ? 1u : 0u;
    const uint32_t tok1_valid = ((rc + 16u) < cnt) ? 1u : 0u;
    const uint32_t has_t1 = (cnt > 16u) ? 1u : 0u;
    const uint32_t sk0 = tok0_valid ? g_mdn_sk[rc] : 0u;
    const uint32_t sk1 = tok1_valid ? g_mdn_sk[rc + 16u] : 0u;

    if (expert >= 256u || expert >= p.num_experts) {
        g_u16_p out_b = (g_u16_p)p.out_addr;
        const uint32_t row_base = m_tile + half * 8u;
        for (uint32_t i = 0u; i < 8u; ++i) {
            if (row_base + i < p.M) {
                if (tok0_valid) out_b[(uint64_t)sk0 * p.M + (row_base + i)] = 0x7fc0u;
                if (tok1_valid) out_b[(uint64_t)sk1 * p.M + (row_base + i)] = 0x7fc0u;
            }
        }
        return;
    }

    const g_ctier_p ent = ((g_ctier_p)p.table_addr) + expert;
    const uint64_t dw_addr = ent->dw;
    const uint64_t ds_addr = ent->ds;
    const uint64_t db_addr = ent->db;
    if (dw_addr == 0ull || ds_addr == 0ull || db_addr == 0ull) {
        g_u16_p out_b = (g_u16_p)p.out_addr;
        const uint32_t row_base = m_tile + half * 8u;
        for (uint32_t i = 0u; i < 8u; ++i) {
            if (row_base + i < p.M) {
                if (tok0_valid) out_b[(uint64_t)sk0 * p.M + (row_base + i)] = 0x7fc0u;
                if (tok1_valid) out_b[(uint64_t)sk1 * p.M + (row_base + i)] = 0x7fc0u;
            }
        }
        return;
    }

    const uint32_t m_load = m_tile + rc;
    const uint32_t gpr = p.K >> 6u;
    const uint32_t v8_row = p.K >> 3u;
    const uint32_t n_sb = p.K >> 8u;

    g_cu32_p dw_u32 = (g_cu32_p)dw_addr;
    g_cu16_p ds_b = (g_cu16_p)ds_addr;
    g_cu16_p db_b = (g_cu16_p)db_addr;
    g_cu32x4_p mid_v4 = (g_cu32x4_p)p.mid_addr;

    const uint64_t x0_row_v4 = (uint64_t)sk0 * (uint64_t)v8_row;
    const uint64_t x1_row_v4 = (uint64_t)sk1 * (uint64_t)v8_row;
    const uint64_t g_row = (uint64_t)m_load * (uint64_t)gpr;

    f32x8 d_tot0 = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    f32x8 d_tot1 = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };

    for (uint32_t sb = 0u; sb < n_sb; ++sb) {
        const uint32_t sb_v8 = sb * 32u;
        for (uint32_t r = 0u; r < 16u; ++r) {
            const uint32_t mr = m_tile + r;
            if (mr < p.M) {
                g_mdn_dw[w][r][lane] = dw_u32[(uint64_t)mr * (uint64_t)v8_row + sb_v8 + lane];
            } else {
                g_mdn_dw[w][r][lane] = 0u;
            }
        }

        for (uint32_t gg = 0u; gg < 4u; ++gg) {
            const uint32_t g = sb * 4u + gg;
            f32x8 d_acc0 = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
            f32x8 d_acc1 = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
            float xsum0_half = 0.0f;
            float xsum1_half = 0.0f;
            const uint32_t g_v8_base = g * 8u;
            const uint32_t l_base = gg * 8u;

            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                const uint32_t v8_idx = g_v8_base + sub * 2u + half;
                const uint32_t l_idx = l_base + sub * 2u + half;

                const uint32_t dw = g_mdn_dw[w][rc][l_idx];
                i16x8 va;
                va[0] = u4_to_exact_bf16((dw >> 0u) & 0xfu);
                va[1] = u4_to_exact_bf16((dw >> 4u) & 0xfu);
                va[2] = u4_to_exact_bf16((dw >> 8u) & 0xfu);
                va[3] = u4_to_exact_bf16((dw >> 12u) & 0xfu);
                va[4] = u4_to_exact_bf16((dw >> 16u) & 0xfu);
                va[5] = u4_to_exact_bf16((dw >> 20u) & 0xfu);
                va[6] = u4_to_exact_bf16((dw >> 24u) & 0xfu);
                va[7] = u4_to_exact_bf16((dw >> 28u) & 0xfu);

                i16x8 vb0;
                if (tok0_valid) {
                    const u32x4 xv = mid_v4[x0_row_v4 + v8_idx];
                    vb0[0] = (int16_t)(uint16_t)(xv.x & 0xffffu);
                    vb0[1] = (int16_t)(uint16_t)(xv.x >> 16u);
                    vb0[2] = (int16_t)(uint16_t)(xv.y & 0xffffu);
                    vb0[3] = (int16_t)(uint16_t)(xv.y >> 16u);
                    vb0[4] = (int16_t)(uint16_t)(xv.z & 0xffffu);
                    vb0[5] = (int16_t)(uint16_t)(xv.z >> 16u);
                    vb0[6] = (int16_t)(uint16_t)(xv.w & 0xffffu);
                    vb0[7] = (int16_t)(uint16_t)(xv.w >> 16u);
                    xsum0_half += u32_to_f32((xv.x & 0xffffu) << 16u) + u32_to_f32(xv.x & 0xffff0000u) +
                                  u32_to_f32((xv.y & 0xffffu) << 16u) + u32_to_f32(xv.y & 0xffff0000u) +
                                  u32_to_f32((xv.z & 0xffffu) << 16u) + u32_to_f32(xv.z & 0xffff0000u) +
                                  u32_to_f32((xv.w & 0xffffu) << 16u) + u32_to_f32(xv.w & 0xffff0000u);
                } else {
                    for (uint32_t i = 0u; i < 8u; ++i) vb0[i] = 0;
                }
                d_acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(va, vb0, d_acc0);

                if (has_t1) {
                    i16x8 vb1;
                    if (tok1_valid) {
                        const u32x4 xv = mid_v4[x1_row_v4 + v8_idx];
                        vb1[0] = (int16_t)(uint16_t)(xv.x & 0xffffu);
                        vb1[1] = (int16_t)(uint16_t)(xv.x >> 16u);
                        vb1[2] = (int16_t)(uint16_t)(xv.y & 0xffffu);
                        vb1[3] = (int16_t)(uint16_t)(xv.y >> 16u);
                        vb1[4] = (int16_t)(uint16_t)(xv.z & 0xffffu);
                        vb1[5] = (int16_t)(uint16_t)(xv.z >> 16u);
                        vb1[6] = (int16_t)(uint16_t)(xv.w & 0xffffu);
                        vb1[7] = (int16_t)(uint16_t)(xv.w >> 16u);
                        xsum1_half += u32_to_f32((xv.x & 0xffffu) << 16u) + u32_to_f32(xv.x & 0xffff0000u) +
                                      u32_to_f32((xv.y & 0xffffu) << 16u) + u32_to_f32(xv.y & 0xffff0000u) +
                                      u32_to_f32((xv.z & 0xffffu) << 16u) + u32_to_f32(xv.z & 0xffff0000u) +
                                      u32_to_f32((xv.w & 0xffffu) << 16u) + u32_to_f32(xv.w & 0xffff0000u);
                    } else {
                        for (uint32_t i = 0u; i < 8u; ++i) vb1[i] = 0;
                    }
                    d_acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(va, vb1, d_acc1);
                }
            }

            const float xsum0 = xsum0_half + wave32_shfl_xor(xsum0_half, 16u, lane);
            const float xsum1 = has_t1 ? (xsum1_half + wave32_shfl_xor(xsum1_half, 16u, lane)) : 0.0f;
            const float my_sc = (m_load < p.M) ? bf16_to_f32(ds_b[g_row + g]) : 0.0f;
            const float my_bi = (m_load < p.M) ? bf16_to_f32(db_b[g_row + g]) : 0.0f;
            const uint32_t row_base = half * 8u;
            for (uint32_t i = 0u; i < 8u; ++i) {
                const uint32_t sl = row_base + i;
                const float sc = wave32_shfl(my_sc, sl);
                const float bi = wave32_shfl(my_bi, sl);
                d_tot0[i] += fma_f32(d_acc0[i], sc, xsum0 * bi);
                if (has_t1) {
                    d_tot1[i] += fma_f32(d_acc1[i], sc, xsum1 * bi);
                }
            }
        }
    }

    g_u16_p out_b = (g_u16_p)p.out_addr;
    const uint32_t row_base = m_tile + half * 8u;
    if (tok0_valid) {
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t m = row_base + i;
            if (m >= p.M) continue;
            out_b[(uint64_t)sk0 * p.M + m] = f32_to_bf16(d_tot0[i]);
        }
    }
    if (tok1_valid) {
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t m = row_base + i;
            if (m >= p.M) continue;
            out_b[(uint64_t)sk1 * p.M + m] = f32_to_bf16(d_tot1[i]);
        }
    }
}

// ============================================================================
// 28. Batched MoE Combine + Shared Expert Gate + Fused HC Residual Inject
//     Matches abi.Qwen4MoeCombineArgs. Grid: (ceil(M/256), S, 1), Block: (256, 1, 1)
// ============================================================================
typedef struct {
    uint64_t moe_out_addr;
    uint64_t rw_addr;
    uint64_t sh_out_addr;
    uint64_t sh_egate_addr;
    uint64_t hc_inject_addr;
    uint64_t hyper_addr;
    uint32_t M;
    uint32_t _pad0;
} MoeCombineArgs;

__attribute__((amdgpu_kernel))
void amd_moe_combine_s(MoeCombineArgs p) {
    const uint32_t m = __builtin_amdgcn_workgroup_id_x() * 256u + __builtin_amdgcn_workitem_id_x();
    if (m >= p.M) return;
    const uint32_t s = __builtin_amdgcn_workgroup_id_y();

    g_cu16_p moe_b = (g_cu16_p)p.moe_out_addr;
    g_cf32_p rw_b = (g_cf32_p)p.rw_addr;
    g_cu16_p sh_b = (g_cu16_p)p.sh_out_addr;
    g_cu16_p seg_b = (g_cu16_p)p.sh_egate_addr;

    float acc = 0.0f;
    const uint64_t sk0 = (uint64_t)s * 8u;
    for (uint32_t k = 0u; k < 8u; ++k) {
        const float w = rw_b[sk0 + k];
        const float v = bf16_to_f32(moe_b[(sk0 + k) * p.M + m]);
        acc = fma_f32(w, v, acc);
    }
    const float routed = bf16_to_f32(f32_to_bf16(acc));
    const float sg_in = bf16_to_f32(seg_b[s]);
    const float sg_w = 1.0f / (1.0f + fast_expf(-sg_in));
    const float sh_v = bf16_to_f32(sh_b[(uint64_t)s * p.M + m]);
    const float tot = bf16_to_f32(f32_to_bf16(fma_f32(sg_w, sh_v, routed)));

    g_u16_p hyp = (g_u16_p)p.hyper_addr;
    if (p.hc_inject_addr != 0ull) {
        g_cf32_p inj = (g_cf32_p)p.hc_inject_addr;
        const uint64_t h_base = (uint64_t)s * (4u * p.M) + m;
        for (uint32_t c = 0u; c < 4u; ++c) {
            const float cur = bf16_to_f32(hyp[h_base + (uint64_t)c * p.M]);
            hyp[h_base + (uint64_t)c * p.M] = f32_to_bf16(fma_f32(tot, inj[(uint64_t)s * 4u + c], cur));
        }
    } else {
        hyp[(uint64_t)s * p.M + m] = f32_to_bf16(tot);
    }
}

// ============================================================================
// 29. RDNA 4 BF16 WMMA MoE Router Phase 0 (Matches abi.AmdMoeRouterWmmaArgs)
//     Grid: (ceil(num_experts/64), ceil(S/16), 1), Block: (128, 1, 1)
// ============================================================================
typedef struct {
    uint64_t x_addr;
    uint64_t w_addr;
    uint64_t out_addr;
    uint32_t dim;
    uint32_t num_experts;
    uint32_t S;
    uint32_t _pad0;
} AmdMoeRouterWmmaArgs;

__attribute__((amdgpu_kernel))
void amd_moe_router_wmma(AmdMoeRouterWmmaArgs p) {
    const uint32_t tid = __builtin_amdgcn_workitem_id_x();
    const uint32_t w = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t half = lane >> 4u;
    const uint32_t rc = lane & 15u;

    const uint32_t e_tile = __builtin_amdgcn_workgroup_id_x() * 64u + w * 16u;
    const uint32_t s_tile = __builtin_amdgcn_workgroup_id_y() * 16u;
    if (e_tile >= p.num_experts || s_tile >= p.S || (p.dim & 15u) != 0u) return;

    const uint32_t e_load = e_tile + rc;
    const uint32_t s_load = s_tile + rc;
    const uint32_t v8_row = p.dim >> 3u;
    const uint32_t k_steps = p.dim >> 4u;

    g_cu32x4_p w_v4 = (g_cu32x4_p)p.w_addr;
    g_cu32x4_p x_v4 = (g_cu32x4_p)p.x_addr;
    const uint64_t w_base = (uint64_t)e_load * (uint64_t)v8_row;
    const uint64_t x_base = (uint64_t)s_load * (uint64_t)v8_row;

    f32x8 acc = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint32_t ks = 0u; ks < k_steps; ++ks) {
        const uint32_t v8_idx = ks * 2u + half;
        i16x8 va;
        if (e_load < p.num_experts) {
            const u32x4 wv = w_v4[w_base + v8_idx];
            va[0] = (int16_t)(uint16_t)(wv.x & 0xffffu);
            va[1] = (int16_t)(uint16_t)(wv.x >> 16u);
            va[2] = (int16_t)(uint16_t)(wv.y & 0xffffu);
            va[3] = (int16_t)(uint16_t)(wv.y >> 16u);
            va[4] = (int16_t)(uint16_t)(wv.z & 0xffffu);
            va[5] = (int16_t)(uint16_t)(wv.z >> 16u);
            va[6] = (int16_t)(uint16_t)(wv.w & 0xffffu);
            va[7] = (int16_t)(uint16_t)(wv.w >> 16u);
        } else {
            for (uint32_t i = 0u; i < 8u; ++i) va[i] = 0;
        }
        i16x8 vb;
        if (s_load < p.S) {
            const u32x4 xv = x_v4[x_base + v8_idx];
            vb[0] = (int16_t)(uint16_t)(xv.x & 0xffffu);
            vb[1] = (int16_t)(uint16_t)(xv.x >> 16u);
            vb[2] = (int16_t)(uint16_t)(xv.y & 0xffffu);
            vb[3] = (int16_t)(uint16_t)(xv.y >> 16u);
            vb[4] = (int16_t)(uint16_t)(xv.z & 0xffffu);
            vb[5] = (int16_t)(uint16_t)(xv.z >> 16u);
            vb[6] = (int16_t)(uint16_t)(xv.w & 0xffffu);
            vb[7] = (int16_t)(uint16_t)(xv.w >> 16u);
        } else {
            for (uint32_t i = 0u; i < 8u; ++i) vb[i] = 0;
        }
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(va, vb, acc);
    }

    if (s_load < p.S) {
        g_f32_p out_f = (g_f32_p)p.out_addr;
        const uint32_t row_base = e_tile + half * 8u;
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t e = row_base + i;
            if (e < p.num_experts) out_f[(uint64_t)s_load * p.num_experts + e] = acc[i];
        }
    }
}

// ============================================================================
// 30. S=2 Weight-Sharing 8-bit Affine MatMul (Matches abi.Qwen4QmmAffine8Args)
//     Loads each weight + scale/bias ONCE for BOTH s=0 and s=1!
//     Grid: (ceil(M/4), 1, 1), Block: (128, 1, 1)
// ============================================================================
__attribute__((amdgpu_kernel))
void amd_qmm_affine8_s2(QmmAffine8Args p) {
    const uint32_t tid = __builtin_amdgcn_workitem_id_x();
    const uint32_t sg = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t row = __builtin_amdgcn_workgroup_id_x() * 4u + sg;
    if (row >= p.M || p.S != 2u || (p.group_size != 64u && p.group_size != 128u)) return;

    g_cu32x4_p x_v4 = (g_cu32x4_p)p.x_addr;
    g_cu32x4_p w_v4 = (g_cu32x4_p)p.w_addr;
    g_cu16_p s_buf = (g_cu16_p)p.s_addr;
    g_cu16_p b_buf = (g_cu16_p)p.b_addr;

    const uint32_t v4_x_row = p.K >> 3u;
    const uint32_t v4_w_row = p.K >> 4u;
    const uint32_t gpr = p.K / p.group_size;
    const uint32_t is_g128 = (p.group_size == 128u) ? 1u : 0u;
    const uint64_t wb = (uint64_t)row * v4_w_row;
    const uint64_t gb = (uint64_t)row * gpr;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint32_t blk = 0u; blk < v4_w_row; blk += 32u) {
        const uint32_t vi = blk + lane;
        if (vi < v4_w_row) {
            const u32x4 wv = w_v4[wb + vi];
            const uint32_t grp = is_g128 ? (vi >> 3u) : (vi >> 2u);
            const float sc = bf16_to_f32(s_buf[gb + grp]);
            const float bi = bf16_to_f32(b_buf[gb + grp]);

            const float w0  = (float)((wv.x >> 0u)  & 0xffu);
            const float w1  = (float)((wv.x >> 8u)  & 0xffu);
            const float w2  = (float)((wv.x >> 16u) & 0xffu);
            const float w3  = (float)((wv.x >> 24u) & 0xffu);
            const float w4  = (float)((wv.y >> 0u)  & 0xffu);
            const float w5  = (float)((wv.y >> 8u)  & 0xffu);
            const float w6  = (float)((wv.y >> 16u) & 0xffu);
            const float w7  = (float)((wv.y >> 24u) & 0xffu);
            const float w8  = (float)((wv.z >> 0u)  & 0xffu);
            const float w9  = (float)((wv.z >> 8u)  & 0xffu);
            const float w10 = (float)((wv.z >> 16u) & 0xffu);
            const float w11 = (float)((wv.z >> 24u) & 0xffu);
            const float w12 = (float)((wv.w >> 0u)  & 0xffu);
            const float w13 = (float)((wv.w >> 8u)  & 0xffu);
            const float w14 = (float)((wv.w >> 16u) & 0xffu);
            const float w15 = (float)((wv.w >> 24u) & 0xffu);

            // Token 0
            {
                const u32x4 xa = x_v4[vi * 2u + 0u];
                const u32x4 xb_v = x_v4[vi * 2u + 1u];
                const float x0 = u32_to_f32((xa.x & 0xffffu) << 16u), x1 = u32_to_f32(xa.x & 0xffff0000u);
                const float x2 = u32_to_f32((xa.y & 0xffffu) << 16u), x3 = u32_to_f32(xa.y & 0xffff0000u);
                const float x4 = u32_to_f32((xa.z & 0xffffu) << 16u), x5 = u32_to_f32(xa.z & 0xffff0000u);
                const float x6 = u32_to_f32((xa.w & 0xffffu) << 16u), x7 = u32_to_f32(xa.w & 0xffff0000u);
                const float x8 = u32_to_f32((xb_v.x & 0xffffu) << 16u), x9 = u32_to_f32(xb_v.x & 0xffff0000u);
                const float x10 = u32_to_f32((xb_v.y & 0xffffu) << 16u), x11 = u32_to_f32(xb_v.y & 0xffff0000u);
                const float x12 = u32_to_f32((xb_v.z & 0xffffu) << 16u), x13 = u32_to_f32(xb_v.z & 0xffff0000u);
                const float x14 = u32_to_f32((xb_v.w & 0xffffu) << 16u), x15 = u32_to_f32(xb_v.w & 0xffff0000u);
                float dot = 0.0f;
                dot = fma_f32(x0, w0, dot); dot = fma_f32(x1, w1, dot); dot = fma_f32(x2, w2, dot); dot = fma_f32(x3, w3, dot);
                dot = fma_f32(x4, w4, dot); dot = fma_f32(x5, w5, dot); dot = fma_f32(x6, w6, dot); dot = fma_f32(x7, w7, dot);
                dot = fma_f32(x8, w8, dot); dot = fma_f32(x9, w9, dot); dot = fma_f32(x10, w10, dot); dot = fma_f32(x11, w11, dot);
                dot = fma_f32(x12, w12, dot); dot = fma_f32(x13, w13, dot); dot = fma_f32(x14, w14, dot); dot = fma_f32(x15, w15, dot);
                const float xsum = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7))
                                 + ((x8 + x9) + (x10 + x11)) + ((x12 + x13) + (x14 + x15));
                acc0 += fma_f32(dot, sc, xsum * bi);
            }
            // Token 1
            {
                const u32x4 xa = x_v4[(uint64_t)v4_x_row + vi * 2u + 0u];
                const u32x4 xb_v = x_v4[(uint64_t)v4_x_row + vi * 2u + 1u];
                const float x0 = u32_to_f32((xa.x & 0xffffu) << 16u), x1 = u32_to_f32(xa.x & 0xffff0000u);
                const float x2 = u32_to_f32((xa.y & 0xffffu) << 16u), x3 = u32_to_f32(xa.y & 0xffff0000u);
                const float x4 = u32_to_f32((xa.z & 0xffffu) << 16u), x5 = u32_to_f32(xa.z & 0xffff0000u);
                const float x6 = u32_to_f32((xa.w & 0xffffu) << 16u), x7 = u32_to_f32(xa.w & 0xffff0000u);
                const float x8 = u32_to_f32((xb_v.x & 0xffffu) << 16u), x9 = u32_to_f32(xb_v.x & 0xffff0000u);
                const float x10 = u32_to_f32((xb_v.y & 0xffffu) << 16u), x11 = u32_to_f32(xb_v.y & 0xffff0000u);
                const float x12 = u32_to_f32((xb_v.z & 0xffffu) << 16u), x13 = u32_to_f32(xb_v.z & 0xffff0000u);
                const float x14 = u32_to_f32((xb_v.w & 0xffffu) << 16u), x15 = u32_to_f32(xb_v.w & 0xffff0000u);
                float dot = 0.0f;
                dot = fma_f32(x0, w0, dot); dot = fma_f32(x1, w1, dot); dot = fma_f32(x2, w2, dot); dot = fma_f32(x3, w3, dot);
                dot = fma_f32(x4, w4, dot); dot = fma_f32(x5, w5, dot); dot = fma_f32(x6, w6, dot); dot = fma_f32(x7, w7, dot);
                dot = fma_f32(x8, w8, dot); dot = fma_f32(x9, w9, dot); dot = fma_f32(x10, w10, dot); dot = fma_f32(x11, w11, dot);
                dot = fma_f32(x12, w12, dot); dot = fma_f32(x13, w13, dot); dot = fma_f32(x14, w14, dot); dot = fma_f32(x15, w15, dot);
                const float xsum = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7))
                                 + ((x8 + x9) + (x10 + x11)) + ((x12 + x13) + (x14 + x15));
                acc1 += fma_f32(dot, sc, xsum * bi);
            }
        }
    }

    const float sum0 = wave32_sum(acc0, lane);
    const float sum1 = wave32_sum(acc1, lane);
    if (lane == 0u) {
        const float sums[2] = { sum0, sum1 };
        for (uint32_t batch = 0u; batch < 2u; ++batch) {
            const float row_sum = sums[batch];
            const uint64_t out_idx = (uint64_t)batch * p.M + row;
            if (p.out_mode == 0u) {
                ((g_u16_p)p.y_addr)[out_idx] = f32_to_bf16(row_sum);
            } else if (p.out_mode == 1u) {
                ((g_f32_p)p.y_addr)[out_idx] = row_sum;
            } else if (p.out_mode == 4u) {
                const float xv = bf16_to_f32(f32_to_bf16(row_sum));
                g_cf32_p inj = (g_cf32_p)p.extra_addr;
                g_u16_p hyp = (g_u16_p)p.y_addr;
                const uint64_t hb = (uint64_t)batch * (4u * p.M) + row;
                for (uint32_t c = 0u; c < 4u; ++c) {
                    const float hv = bf16_to_f32(hyp[hb + (uint64_t)c * p.M]);
                    hyp[hb + (uint64_t)c * p.M] = f32_to_bf16(fma_f32(xv, inj[batch * 4u + c], hv));
                }
            } else {
                const float v = bf16_to_f32(f32_to_bf16(row_sum)) * 0.25f;
                if (p.out_mode == 2u) {
                    ((g_u16_p)p.y_addr)[out_idx] = f32_to_bf16(v / (1.0f + fast_expf(-v)));
                } else if (p.out_mode == 3u) {
                    ((g_f32_p)p.y_addr)[out_idx] = 2.0f / (1.0f + fast_expf(-v));
                }
            }
        }
    }
}

// ============================================================================
// 31. S=2 Weight-Sharing 6-bit Affine LM Head (Matches abi.Qwen4QmmAffine6Args)
//     Reads the 394 MiB lm_head ONCE for BOTH s=0 and s=1!
//     Grid: (ceil(M/4), 1, 1), Block: (128, 1, 1)
// ============================================================================
__attribute__((amdgpu_kernel))
void amd_qmm_affine6_s2(QmmAffine6Args p) {
    const uint32_t tid = __builtin_amdgcn_workitem_id_x();
    const uint32_t sg = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t row = __builtin_amdgcn_workgroup_id_x() * 4u + sg;
    if (row >= p.M || p.S != 2u || p.group_size != 64u) return;

    g_cu32x4_p x_v4 = (g_cu32x4_p)p.x_addr;
    g_cu32_p w_u32 = (g_cu32_p)p.w_addr;
    g_cu16_p s_buf = (g_cu16_p)p.s_addr;
    g_cu16_p b_buf = (g_cu16_p)p.b_addr;

    const uint32_t n_blk16 = p.K >> 4u;
    const uint32_t w_row_words = n_blk16 * 3u;
    const uint32_t gpr = p.K >> 6u;
    const uint64_t x1_off = (uint64_t)(p.K >> 3u);
    const uint64_t wb = (uint64_t)row * w_row_words;
    const uint64_t gb = (uint64_t)row * gpr;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint32_t blk = 0u; blk < n_blk16; blk += 32u) {
        const uint32_t bi16 = blk + lane;
        if (bi16 < n_blk16) {
            const uint32_t w0 = w_u32[wb + bi16 * 3u + 0u];
            const uint32_t w1 = w_u32[wb + bi16 * 3u + 1u];
            const uint32_t w2 = w_u32[wb + bi16 * 3u + 2u];
            const uint32_t grp = bi16 >> 2u;
            const float sc = bf16_to_f32(s_buf[gb + grp]);
            const float bi = bf16_to_f32(b_buf[gb + grp]);

            const float q0  = (float)((w0 >> 0u)  & 0x3fu);
            const float q1  = (float)((w0 >> 6u)  & 0x3fu);
            const float q2  = (float)((w0 >> 12u) & 0x3fu);
            const float q3  = (float)((w0 >> 18u) & 0x3fu);
            const float q4  = (float)((w0 >> 24u) & 0x3fu);
            const float q5  = (float)(((w0 >> 30u) | (w1 << 2u)) & 0x3fu);
            const float q6  = (float)((w1 >> 4u)  & 0x3fu);
            const float q7  = (float)((w1 >> 10u) & 0x3fu);
            const float q8  = (float)((w1 >> 16u) & 0x3fu);
            const float q9  = (float)((w1 >> 22u) & 0x3fu);
            const float q10 = (float)(((w1 >> 28u) | (w2 << 4u)) & 0x3fu);
            const float q11 = (float)((w2 >> 2u)  & 0x3fu);
            const float q12 = (float)((w2 >> 8u)  & 0x3fu);
            const float q13 = (float)((w2 >> 14u) & 0x3fu);
            const float q14 = (float)((w2 >> 20u) & 0x3fu);
            const float q15 = (float)((w2 >> 26u) & 0x3fu);

            // Token 0
            {
                const u32x4 xa = x_v4[bi16 * 2u + 0u];
                const u32x4 xb_v = x_v4[bi16 * 2u + 1u];
                const float x0 = u32_to_f32((xa.x & 0xffffu) << 16u), x1 = u32_to_f32(xa.x & 0xffff0000u);
                const float x2 = u32_to_f32((xa.y & 0xffffu) << 16u), x3 = u32_to_f32(xa.y & 0xffff0000u);
                const float x4 = u32_to_f32((xa.z & 0xffffu) << 16u), x5 = u32_to_f32(xa.z & 0xffff0000u);
                const float x6 = u32_to_f32((xa.w & 0xffffu) << 16u), x7 = u32_to_f32(xa.w & 0xffff0000u);
                const float x8 = u32_to_f32((xb_v.x & 0xffffu) << 16u), x9 = u32_to_f32(xb_v.x & 0xffff0000u);
                const float x10 = u32_to_f32((xb_v.y & 0xffffu) << 16u), x11 = u32_to_f32(xb_v.y & 0xffff0000u);
                const float x12 = u32_to_f32((xb_v.z & 0xffffu) << 16u), x13 = u32_to_f32(xb_v.z & 0xffff0000u);
                const float x14 = u32_to_f32((xb_v.w & 0xffffu) << 16u), x15 = u32_to_f32(xb_v.w & 0xffff0000u);
                float dot = 0.0f;
                dot = fma_f32(x0, q0, dot); dot = fma_f32(x1, q1, dot); dot = fma_f32(x2, q2, dot); dot = fma_f32(x3, q3, dot);
                dot = fma_f32(x4, q4, dot); dot = fma_f32(x5, q5, dot); dot = fma_f32(x6, q6, dot); dot = fma_f32(x7, q7, dot);
                dot = fma_f32(x8, q8, dot); dot = fma_f32(x9, q9, dot); dot = fma_f32(x10, q10, dot); dot = fma_f32(x11, q11, dot);
                dot = fma_f32(x12, q12, dot); dot = fma_f32(x13, q13, dot); dot = fma_f32(x14, q14, dot); dot = fma_f32(x15, q15, dot);
                // Sequential xsum matching amd_qmm_affine6 (S=1) bit-for-bit under -ffp-contract=off
                float xsum = 0.0f;
                xsum += x0;  xsum += x1;  xsum += x2;  xsum += x3;
                xsum += x4;  xsum += x5;  xsum += x6;  xsum += x7;
                xsum += x8;  xsum += x9;  xsum += x10; xsum += x11;
                xsum += x12; xsum += x13; xsum += x14; xsum += x15;
                acc0 += fma_f32(dot, sc, xsum * bi);
            }
            // Token 1
            {
                const u32x4 xa = x_v4[x1_off + bi16 * 2u + 0u];
                const u32x4 xb_v = x_v4[x1_off + bi16 * 2u + 1u];
                const float x0 = u32_to_f32((xa.x & 0xffffu) << 16u), x1 = u32_to_f32(xa.x & 0xffff0000u);
                const float x2 = u32_to_f32((xa.y & 0xffffu) << 16u), x3 = u32_to_f32(xa.y & 0xffff0000u);
                const float x4 = u32_to_f32((xa.z & 0xffffu) << 16u), x5 = u32_to_f32(xa.z & 0xffff0000u);
                const float x6 = u32_to_f32((xa.w & 0xffffu) << 16u), x7 = u32_to_f32(xa.w & 0xffff0000u);
                const float x8 = u32_to_f32((xb_v.x & 0xffffu) << 16u), x9 = u32_to_f32(xb_v.x & 0xffff0000u);
                const float x10 = u32_to_f32((xb_v.y & 0xffffu) << 16u), x11 = u32_to_f32(xb_v.y & 0xffff0000u);
                const float x12 = u32_to_f32((xb_v.z & 0xffffu) << 16u), x13 = u32_to_f32(xb_v.z & 0xffff0000u);
                const float x14 = u32_to_f32((xb_v.w & 0xffffu) << 16u), x15 = u32_to_f32(xb_v.w & 0xffff0000u);
                float dot = 0.0f;
                dot = fma_f32(x0, q0, dot); dot = fma_f32(x1, q1, dot); dot = fma_f32(x2, q2, dot); dot = fma_f32(x3, q3, dot);
                dot = fma_f32(x4, q4, dot); dot = fma_f32(x5, q5, dot); dot = fma_f32(x6, q6, dot); dot = fma_f32(x7, q7, dot);
                dot = fma_f32(x8, q8, dot); dot = fma_f32(x9, q9, dot); dot = fma_f32(x10, q10, dot); dot = fma_f32(x11, q11, dot);
                dot = fma_f32(x12, q12, dot); dot = fma_f32(x13, q13, dot); dot = fma_f32(x14, q14, dot); dot = fma_f32(x15, q15, dot);
                // Sequential xsum matching amd_qmm_affine6 (S=1) bit-for-bit under -ffp-contract=off
                float xsum = 0.0f;
                xsum += x0;  xsum += x1;  xsum += x2;  xsum += x3;
                xsum += x4;  xsum += x5;  xsum += x6;  xsum += x7;
                xsum += x8;  xsum += x9;  xsum += x10; xsum += x11;
                xsum += x12; xsum += x13; xsum += x14; xsum += x15;
                acc1 += fma_f32(dot, sc, xsum * bi);
            }
        }
    }

    const float sum0 = wave32_sum(acc0, lane);
    const float sum1 = wave32_sum(acc1, lane);
    if (lane == 0u) {
        ((g_u16_p)p.y_addr)[row] = f32_to_bf16(sum0);
        ((g_u16_p)p.y_addr)[(uint64_t)p.M + row] = f32_to_bf16(sum1);
    }
}

// ============================================================================
// 32. S=2 Weight-Sharing Shared Expert Gate+Up+SiLU*Up (abi.Qwen4ShGateUpArgs)
//     Grid: (ceil(H/4), 1, 1), Block: (128, 1, 1)
// ============================================================================
__attribute__((amdgpu_kernel))
void amd_sh_gate_up_s2(ShGateUpArgs p) {
    const uint32_t tid = __builtin_amdgcn_workitem_id_x();
    const uint32_t sg = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t h = __builtin_amdgcn_workgroup_id_x() * 4u + sg;
    if (h >= p.H) return;

    g_cu32x4_p x_v4 = (g_cu32x4_p)p.x_addr;
    g_cu32x4_p gw_v4 = (g_cu32x4_p)p.gw_addr;
    g_cu16_p gs_b = (g_cu16_p)p.gs_addr;
    g_cu16_p gb_b = (g_cu16_p)p.gb_addr;
    g_cu32x4_p uw_v4 = (g_cu32x4_p)p.uw_addr;
    g_cu16_p us_b = (g_cu16_p)p.us_addr;
    g_cu16_p ub_b = (g_cu16_p)p.ub_addr;

    const uint32_t v4_x_row = p.K >> 3u;
    const uint32_t v4_w_row = p.K >> 4u;
    const uint32_t gpr = p.K >> 7u; // group_size = 128
    const uint64_t wb = (uint64_t)h * v4_w_row;
    const uint64_t gb = (uint64_t)h * gpr;

    float g_acc0 = 0.0f, u_acc0 = 0.0f;
    float g_acc1 = 0.0f, u_acc1 = 0.0f;
    for (uint32_t blk = 0u; blk < v4_w_row; blk += 32u) {
        const uint32_t vi = blk + lane;
        if (vi < v4_w_row) {
            const u32x4 gw = gw_v4[wb + vi];
            const u32x4 uw = uw_v4[wb + vi];
            const uint32_t grp = vi >> 3u;
            const float gsc = bf16_to_f32(gs_b[gb + grp]);
            const float gbi = bf16_to_f32(gb_b[gb + grp]);
            const float usc = bf16_to_f32(us_b[gb + grp]);
            const float ubi = bf16_to_f32(ub_b[gb + grp]);

            for (uint32_t tok = 0u; tok < 2u; ++tok) {
                const uint64_t xb = (uint64_t)tok * v4_x_row;
                const u32x4 xa = x_v4[xb + vi * 2u + 0u];
                const u32x4 xb_v = x_v4[xb + vi * 2u + 1u];
                const float x0 = u32_to_f32((xa.x & 0xffffu) << 16u), x1 = u32_to_f32(xa.x & 0xffff0000u);
                const float x2 = u32_to_f32((xa.y & 0xffffu) << 16u), x3 = u32_to_f32(xa.y & 0xffff0000u);
                const float x4 = u32_to_f32((xa.z & 0xffffu) << 16u), x5 = u32_to_f32(xa.z & 0xffff0000u);
                const float x6 = u32_to_f32((xa.w & 0xffffu) << 16u), x7 = u32_to_f32(xa.w & 0xffff0000u);
                const float x8 = u32_to_f32((xb_v.x & 0xffffu) << 16u), x9 = u32_to_f32(xb_v.x & 0xffff0000u);
                const float x10 = u32_to_f32((xb_v.y & 0xffffu) << 16u), x11 = u32_to_f32(xb_v.y & 0xffff0000u);
                const float x12 = u32_to_f32((xb_v.z & 0xffffu) << 16u), x13 = u32_to_f32(xb_v.z & 0xffff0000u);
                const float x14 = u32_to_f32((xb_v.w & 0xffffu) << 16u), x15 = u32_to_f32(xb_v.w & 0xffff0000u);
                // Sequential xsum matching amd_sh_gate_up (S=1) bit-for-bit under -ffp-contract=off
                float xsum = 0.0f;
                xsum += x0;  xsum += x1;  xsum += x2;  xsum += x3;
                xsum += x4;  xsum += x5;  xsum += x6;  xsum += x7;
                xsum += x8;  xsum += x9;  xsum += x10; xsum += x11;
                xsum += x12; xsum += x13; xsum += x14; xsum += x15;

                float gd = 0.0f;
                gd = fma_f32(x0,  (float)((gw.x >> 0u)  & 0xffu), gd); gd = fma_f32(x1,  (float)((gw.x >> 8u)  & 0xffu), gd);
                gd = fma_f32(x2,  (float)((gw.x >> 16u) & 0xffu), gd); gd = fma_f32(x3,  (float)((gw.x >> 24u) & 0xffu), gd);
                gd = fma_f32(x4,  (float)((gw.y >> 0u)  & 0xffu), gd); gd = fma_f32(x5,  (float)((gw.y >> 8u)  & 0xffu), gd);
                gd = fma_f32(x6,  (float)((gw.y >> 16u) & 0xffu), gd); gd = fma_f32(x7,  (float)((gw.y >> 24u) & 0xffu), gd);
                gd = fma_f32(x8,  (float)((gw.z >> 0u)  & 0xffu), gd); gd = fma_f32(x9,  (float)((gw.z >> 8u)  & 0xffu), gd);
                gd = fma_f32(x10, (float)((gw.z >> 16u) & 0xffu), gd); gd = fma_f32(x11, (float)((gw.z >> 24u) & 0xffu), gd);
                gd = fma_f32(x12, (float)((gw.w >> 0u)  & 0xffu), gd); gd = fma_f32(x13, (float)((gw.w >> 8u)  & 0xffu), gd);
                gd = fma_f32(x14, (float)((gw.w >> 16u) & 0xffu), gd); gd = fma_f32(x15, (float)((gw.w >> 24u) & 0xffu), gd);

                float ud = 0.0f;
                ud = fma_f32(x0,  (float)((uw.x >> 0u)  & 0xffu), ud); ud = fma_f32(x1,  (float)((uw.x >> 8u)  & 0xffu), ud);
                ud = fma_f32(x2,  (float)((uw.x >> 16u) & 0xffu), ud); ud = fma_f32(x3,  (float)((uw.x >> 24u) & 0xffu), ud);
                ud = fma_f32(x4,  (float)((uw.y >> 0u)  & 0xffu), ud); ud = fma_f32(x5,  (float)((uw.y >> 8u)  & 0xffu), ud);
                ud = fma_f32(x6,  (float)((uw.y >> 16u) & 0xffu), ud); ud = fma_f32(x7,  (float)((uw.y >> 24u) & 0xffu), ud);
                ud = fma_f32(x8,  (float)((uw.z >> 0u)  & 0xffu), ud); ud = fma_f32(x9,  (float)((uw.z >> 8u)  & 0xffu), ud);
                ud = fma_f32(x10, (float)((uw.z >> 16u) & 0xffu), ud); ud = fma_f32(x11, (float)((uw.z >> 24u) & 0xffu), ud);
                ud = fma_f32(x12, (float)((uw.w >> 0u)  & 0xffu), ud); ud = fma_f32(x13, (float)((uw.w >> 8u)  & 0xffu), ud);
                ud = fma_f32(x14, (float)((uw.w >> 16u) & 0xffu), ud); ud = fma_f32(x15, (float)((uw.w >> 24u) & 0xffu), ud);

                if (tok == 0u) {
                    g_acc0 += fma_f32(gd, gsc, xsum * gbi);
                    u_acc0 += fma_f32(ud, usc, xsum * ubi);
                } else {
                    g_acc1 += fma_f32(gd, gsc, xsum * gbi);
                    u_acc1 += fma_f32(ud, usc, xsum * ubi);
                }
            }
        }
    }

    const float gv0 = wave32_sum(g_acc0, lane);
    const float uv0 = wave32_sum(u_acc0, lane);
    const float gv1 = wave32_sum(g_acc1, lane);
    const float uv1 = wave32_sum(u_acc1, lane);
    if (lane == 0u) {
        const float gf0 = bf16_to_f32(f32_to_bf16(gv0));
        const float uf0 = bf16_to_f32(f32_to_bf16(uv0));
        ((g_u16_p)p.out_addr)[h] = f32_to_bf16((gf0 / (1.0f + fast_expf(-gf0))) * uf0);

        const float gf1 = bf16_to_f32(f32_to_bf16(gv1));
        const float uf1 = bf16_to_f32(f32_to_bf16(uv1));
        ((g_u16_p)p.out_addr)[(uint64_t)p.H + h] = f32_to_bf16((gf1 / (1.0f + fast_expf(-gf1))) * uf1);
    }
}
