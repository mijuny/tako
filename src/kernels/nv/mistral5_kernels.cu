// Bare-metal NVIDIA CUDA C Mistral 5 Nano (NemoChonk-Nano-95B-A7B) Kernel Suite
// Compiled AOT via nvcc --cubin -O3 -arch=sm_86 / -arch=sm_120 (exact IEEE FP32, NO --use_fast_math).
// Executed directly over QMDv3/QMDv5 + MMIO doorbell with ZERO libcuda.so / libcudart.so dependency.
// Invariant: EVERY kernel MUST compile with 0 bytes stack frame (local_mem_high_bytes == 0).

#include <stdint.h>

static __device__ __forceinline__ float bf16_to_f32(uint16_t h) {
    return __uint_as_float(((uint32_t)h) << 16u);
}

static __device__ __forceinline__ uint16_t f32_to_bf16(float f) {
    uint16_t out;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(out) : "f"(f));
    return out;
}

static __device__ __forceinline__ float warp_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

static __device__ __forceinline__ float warp_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

static __device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

static __device__ __forceinline__ float softplus_f32(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

static __device__ __forceinline__ float squared_relu_clamp16(float x) {
    if (x <= 0.0f) return 0.0f;
    const float y = 16.0f * tanhf(x * 0.0625f);
    return y * y;
}

// OCP FP4 E2M1 nibble (0..15) -> bit-exact IEEE-754 float32 (zero LUT memory)
static __device__ __forceinline__ float e2m1_to_f32(uint32_t nib) {
    const uint32_t mag = nib & 7u;
    const uint32_t bits = (mag >= 2u) ? ((mag + 0xfcu) << 22u) : (mag ? 0x3f000000u : 0u);
    return __uint_as_float(bits | ((nib & 8u) << 28u));
}

// OCP UE8M0 scale byte -> IEEE-754 float32 power-of-two (2^(s - 127))
static __device__ __forceinline__ float ue8m0_to_f32(uint32_t s) {
    const uint32_t bits = (s == 0u) ? 0x00400000u : ((s < 255u) ? (s << 23u) : 0u);
    return __uint_as_float(bits);
}

// OCP FP8 E4M3FN byte -> bit-exact IEEE-754 float32 (zero LUT memory)
static __device__ __forceinline__ float fp8_e4m3_to_f32(uint32_t b) {
    const uint32_t sign = (b & 0x80u) << 24u;
    const uint32_t exp = (b >> 3u) & 0xfu;
    const uint32_t mant = b & 7u;
    if (exp != 0u) {
        return __uint_as_float(sign | ((exp + 120u) << 23u) | (mant << 20u));
    }
    return __uint_as_float(sign | __float_as_uint((float)mant * 0.001953125f));
}

// Two OCP FP8 E4M3FN bytes packed in low 16 bits -> bit-exact packed bf16x2 (zero rounding!)
static __device__ __forceinline__ uint32_t fp8x2_to_bf16x2(uint32_t packed16) {
    const uint32_t b0 = __float_as_uint(fp8_e4m3_to_f32(packed16 & 0xffu)) >> 16u;
    const uint32_t b1 = __float_as_uint(fp8_e4m3_to_f32((packed16 >> 8u) & 0xffu)) & 0xffff0000u;
    return b0 | b1;
}

static __device__ __forceinline__ float dot4_bf16u2_fp8u32(uint2 x_bf16, uint32_t w_fp8x4) {
    float acc = 0.0f;
    acc = fmaf(__uint_as_float((x_bf16.x & 0xffffu) << 16u), fp8_e4m3_to_f32(w_fp8x4 & 0xffu), acc);
    acc = fmaf(__uint_as_float(x_bf16.x & 0xffff0000u),      fp8_e4m3_to_f32((w_fp8x4 >> 8u) & 0xffu), acc);
    acc = fmaf(__uint_as_float((x_bf16.y & 0xffffu) << 16u), fp8_e4m3_to_f32((w_fp8x4 >> 16u) & 0xffu), acc);
    acc = fmaf(__uint_as_float(x_bf16.y & 0xffff0000u),      fp8_e4m3_to_f32((w_fp8x4 >> 24u) & 0xffu), acc);
    return acc;
}

// Dot product of 8 BF16 values packed in uint4 against 8 E2M1 nibbles packed in 32-bit word
// Even element = low nibble (raw & 0xF), odd element = high nibble (raw >> 4)
static __device__ __forceinline__ float dot8_bf16_e2m1(uint4 x_bf16, uint32_t w_u32) {
    float acc = 0.0f;
    acc = fmaf(__uint_as_float((x_bf16.x & 0xffffu) << 16u), e2m1_to_f32(w_u32 & 0xfu), acc);
    acc = fmaf(__uint_as_float(x_bf16.x & 0xffff0000u),      e2m1_to_f32((w_u32 >> 4u) & 0xfu), acc);
    acc = fmaf(__uint_as_float((x_bf16.y & 0xffffu) << 16u), e2m1_to_f32((w_u32 >> 8u) & 0xfu), acc);
    acc = fmaf(__uint_as_float(x_bf16.y & 0xffff0000u),      e2m1_to_f32((w_u32 >> 12u) & 0xfu), acc);
    acc = fmaf(__uint_as_float((x_bf16.z & 0xffffu) << 16u), e2m1_to_f32((w_u32 >> 16u) & 0xfu), acc);
    acc = fmaf(__uint_as_float(x_bf16.z & 0xffff0000u),      e2m1_to_f32((w_u32 >> 20u) & 0xfu), acc);
    acc = fmaf(__uint_as_float((x_bf16.w & 0xffffu) << 16u), e2m1_to_f32((w_u32 >> 24u) & 0xfu), acc);
    acc = fmaf(__uint_as_float(x_bf16.w & 0xffff0000u),      e2m1_to_f32((w_u32 >> 28u) & 0xfu), acc);
    return acc;
}

static __device__ __forceinline__ float dot8_bf16_bf16(uint4 a, uint4 b) {
    float acc = 0.0f;
    acc = fmaf(__uint_as_float((a.x & 0xffffu) << 16u), __uint_as_float((b.x & 0xffffu) << 16u), acc);
    acc = fmaf(__uint_as_float(a.x & 0xffff0000u),      __uint_as_float(b.x & 0xffff0000u),      acc);
    acc = fmaf(__uint_as_float((a.y & 0xffffu) << 16u), __uint_as_float((b.y & 0xffffu) << 16u), acc);
    acc = fmaf(__uint_as_float(a.y & 0xffff0000u),      __uint_as_float(b.y & 0xffff0000u),      acc);
    acc = fmaf(__uint_as_float((a.z & 0xffffu) << 16u), __uint_as_float((b.z & 0xffffu) << 16u), acc);
    acc = fmaf(__uint_as_float(a.z & 0xffff0000u),      __uint_as_float(b.z & 0xffff0000u),      acc);
    acc = fmaf(__uint_as_float((a.w & 0xffffu) << 16u), __uint_as_float((b.w & 0xffffu) << 16u), acc);
    acc = fmaf(__uint_as_float(a.w & 0xffff0000u),      __uint_as_float(b.w & 0xffff0000u),      acc);
    return acc;
}

static __device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// ============================================================================
// 1. Embedding Lookup + Wide Residual Broadcast (tile_count = 3 for trunk, 1 for MTP)
//    Grid: (S, 1, 1), Block: (256, 1, 1)
// ============================================================================
struct M5EmbedWideArgs {
    uint64_t w_addr;
    uint64_t out_bf16;
    uint64_t tok_ids_addr;
    uint32_t tok_id;
    uint32_t dim;
    uint32_t vocab_size;
    uint32_t tile_count;
};

extern "C" __global__ __launch_bounds__(256)
void m5_embed_wide(M5EmbedWideArgs p) {
    const uint32_t s = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t tok = (p.tok_ids_addr != 0ull)
        ? ((const uint32_t*)(uintptr_t)p.tok_ids_addr)[s]
        : p.tok_id;
    if (tok >= p.vocab_size) return;

    const uint32_t v4_dim = p.dim >> 3u;
    const uint4* w_v4 = (const uint4*)(uintptr_t)p.w_addr;
    uint4* out_v4 = (uint4*)(uintptr_t)p.out_bf16;
    const uint64_t src_base = (uint64_t)tok * v4_dim;
    const uint64_t dst_s_base = (uint64_t)s * p.tile_count * v4_dim;

    for (uint32_t i = tid; i < v4_dim; i += 256u) {
        const uint4 v = w_v4[src_base + i];
        for (uint32_t c = 0u; c < p.tile_count; ++c) {
            out_v4[dst_s_base + (uint64_t)c * v4_dim + i] = v;
        }
    }
}

// ============================================================================
// 2. Wide Residual Read + RMSNorm (supports 3-stream dual read for shortcut_moe_pos1,
//    and 1-stream plain RMSNorm when num_streams == 1)
//    Grid: (S, 1, 1), Block: (256, 1, 1)
// ============================================================================
struct M5WideReadNormArgs {
    uint64_t streams_addr;  // BF16 [S, num_streams, dim]
    uint64_t norm1_w_addr;  // BF16 [dim]
    uint64_t out1_addr;     // BF16 [S, dim]
    uint64_t norm2_w_addr;  // Optional BF16 [dim] (0 = single read)
    uint64_t out2_addr;     // Optional BF16 [S, dim] (shortcut_moe)
    uint64_t add_f32_addr;  // Optional F32 [S, dim] added to 1-stream input before RMSNorm (hybrid CPU merge!)
    float r1_0, r1_1, r1_2; // Precomputed sigmoid(read_logit) for primary read
    float r2_0, r2_1, r2_2; // Precomputed sigmoid(shortcut_moe_reader.read_logit)
    float eps;
    uint32_t dim;
    uint32_t num_streams;   // 3 for Wide Residual, 1 for plain RMSNorm
    uint32_t in_f32;        // 1 = streams_addr is F32 (when num_streams == 1), 0 = BF16
};

extern "C" __global__ __launch_bounds__(256)
void m5_wide_read_norm(M5WideReadNormArgs p) {
    __shared__ float s_sum1[8];
    __shared__ float s_sum2[8];

    const uint32_t s = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t dim = p.dim;
    const bool dual = (p.out2_addr != 0ull);
    const float* add_f32 = (p.add_f32_addr != 0ull) ? ((const float*)(uintptr_t)p.add_f32_addr + (uint64_t)s * dim) : nullptr;

    const uint16_t* st = (const uint16_t*)(uintptr_t)p.streams_addr + (uint64_t)s * p.num_streams * dim;
    const float* st_f32 = (p.in_f32 != 0u) ? ((const float*)(uintptr_t)p.streams_addr + (uint64_t)s * dim) : nullptr;
    const uint16_t* nw1 = (const uint16_t*)(uintptr_t)p.norm1_w_addr;
    uint16_t* o1 = (uint16_t*)(uintptr_t)p.out1_addr + (uint64_t)s * dim;

    float sq1 = 0.0f;
    float sq2 = 0.0f;

    if (p.num_streams == 3u) {
        const uint16_t* s0 = st;
        const uint16_t* s1 = st + dim;
        const uint16_t* s2 = st + 2u * dim;
        for (uint32_t i = tid; i < dim; i += 256u) {
            const float x0 = bf16_to_f32(s0[i]);
            const float x1 = bf16_to_f32(s1[i]);
            const float x2 = bf16_to_f32(s2[i]);
            const float v1 = fmaf(p.r1_2, x2, fmaf(p.r1_1, x1, p.r1_0 * x0));
            sq1 = fmaf(v1, v1, sq1);
            if (dual) {
                const float v2 = fmaf(p.r2_2, x2, fmaf(p.r2_1, x1, p.r2_0 * x0));
                sq2 = fmaf(v2, v2, sq2);
            }
        }
    } else {
        for (uint32_t i = tid; i < dim; i += 256u) {
            float v1 = (st_f32 != nullptr) ? st_f32[i] : bf16_to_f32(st[i]);
            if (add_f32 != nullptr) v1 += add_f32[i];
            sq1 = fmaf(v1, v1, sq1);
        }
    }

    sq1 = warp_sum(sq1);
    if (dual) sq2 = warp_sum(sq2);
    if (lane == 0u) {
        s_sum1[warp] = sq1;
        if (dual) s_sum2[warp] = sq2;
    }
    __syncthreads();

    float tot1 = (tid < 8u) ? s_sum1[tid] : 0.0f;
    tot1 = warp_sum(tot1);
    float tot2 = (dual && tid < 8u) ? s_sum2[tid] : 0.0f;
    if (dual) tot2 = warp_sum(tot2);
    if (tid == 0u) {
        s_sum1[0] = rsqrtf(tot1 / (float)dim + p.eps);
        if (dual) s_sum2[0] = rsqrtf(tot2 / (float)dim + p.eps);
    }
    __syncthreads();

    const float inv1 = s_sum1[0];
    const float inv2 = dual ? s_sum2[0] : 0.0f;

    if (p.num_streams == 3u) {
        const uint16_t* s0 = st;
        const uint16_t* s1 = st + dim;
        const uint16_t* s2 = st + 2u * dim;
        const uint16_t* nw2 = dual ? (const uint16_t*)(uintptr_t)p.norm2_w_addr : nullptr;
        uint16_t* o2 = dual ? ((uint16_t*)(uintptr_t)p.out2_addr + (uint64_t)s * dim) : nullptr;
        for (uint32_t i = tid; i < dim; i += 256u) {
            const float x0 = bf16_to_f32(s0[i]);
            const float x1 = bf16_to_f32(s1[i]);
            const float x2 = bf16_to_f32(s2[i]);
            const float v1 = fmaf(p.r1_2, x2, fmaf(p.r1_1, x1, p.r1_0 * x0));
            o1[i] = f32_to_bf16(v1 * inv1 * bf16_to_f32(nw1[i]));
            if (dual) {
                const float v2 = fmaf(p.r2_2, x2, fmaf(p.r2_1, x1, p.r2_0 * x0));
                o2[i] = f32_to_bf16(v2 * inv2 * bf16_to_f32(nw2[i]));
            }
        }
    } else {
        for (uint32_t i = tid; i < dim; i += 256u) {
            float v1 = (st_f32 != nullptr) ? st_f32[i] : bf16_to_f32(st[i]);
            if (add_f32 != nullptr) v1 += add_f32[i];
            o1[i] = f32_to_bf16(v1 * inv1 * bf16_to_f32(nw1[i]));
        }
    }
}

// ============================================================================
// 3. Wide Residual Write (streams[c] = ret[c]*streams[c] + w[c]*(u1 + optional u2))
//    Also supports mode==1: plain residual add dst[i] = streams[i] + u1[i] (+ optional u2[i])
//    Grid: (S, 1, 1), Block: (256, 1, 1)
// ============================================================================
struct M5WideWriteArgs {
    uint64_t streams_addr;  // BF16 [S, 3, dim] (in-place) or [S, dim] when mode==1
    uint64_t update1_addr;  // BF16 [S, dim]
    uint64_t update2_addr;  // Optional BF16 [S, dim] (e.g. shared + routed fused!)
    float w0, w1, w2;       // Precomputed 2 * sigmoid(write_logit)
    float ret0, ret1, ret2; // Precomputed 1 - 0.1 * sigmoid(-retention_logit)
    uint32_t dim;
    uint32_t mode;          // 0 = 3-stream wide write, 1 = 1-stream residual add
};

extern "C" __global__ __launch_bounds__(256)
void m5_wide_write(M5WideWriteArgs p) {
    const uint32_t s = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t dim = p.dim;
    const uint16_t* u1 = (const uint16_t*)(uintptr_t)p.update1_addr + (uint64_t)s * dim;
    const uint16_t* u2 = (p.update2_addr != 0ull)
        ? ((const uint16_t*)(uintptr_t)p.update2_addr + (uint64_t)s * dim)
        : nullptr;

    if (p.mode == 0u) {
        uint16_t* st = (uint16_t*)(uintptr_t)p.streams_addr + (uint64_t)s * 3u * dim;
        uint16_t* s0 = st;
        uint16_t* s1 = st + dim;
        uint16_t* s2 = st + 2u * dim;
        for (uint32_t i = tid; i < dim; i += 256u) {
            float u = bf16_to_f32(u1[i]);
            if (u2 != nullptr) u += bf16_to_f32(u2[i]);
            s0[i] = f32_to_bf16(fmaf(u, p.w0, bf16_to_f32(s0[i]) * p.ret0));
            s1[i] = f32_to_bf16(fmaf(u, p.w1, bf16_to_f32(s1[i]) * p.ret1));
            s2[i] = f32_to_bf16(fmaf(u, p.w2, bf16_to_f32(s2[i]) * p.ret2));
        }
    } else {
        uint16_t* dst = (uint16_t*)(uintptr_t)p.streams_addr + (uint64_t)s * dim;
        for (uint32_t i = tid; i < dim; i += 256u) {
            float u = bf16_to_f32(u1[i]);
            if (u2 != nullptr) u += bf16_to_f32(u2[i]);
            dst[i] = f32_to_bf16(bf16_to_f32(dst[i]) + u);
        }
    }
}

// ============================================================================
// 4. Coalesced BF16 GEMV (4 warps = 4 rows/CTA, 128-bit uint4 loads)
//    Grid: (ceil(M/4), S, 1), Block: (128, 1, 1)
//    out_mode: 0 = BF16, 1 = SquaredReLU(clamp=16)->BF16, 2 = F32, 3 = BF16 + extra_addr
// ============================================================================
struct M5Bf16MatmulArgs {
    uint64_t x_addr;
    uint64_t w_addr;
    uint64_t y_addr;
    uint64_t extra_addr;
    uint32_t M;
    uint32_t K;
    uint32_t S;
    uint32_t out_mode;
};

extern "C" __global__ __launch_bounds__(128)
void m5_bf16_gemv(M5Bf16MatmulArgs p) {
    const uint32_t sg = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + sg;
    const uint32_t batch = blockIdx.y;
    if (row >= p.M) return;

    const uint32_t v4_per_row = p.K >> 3u;
    const uint4* x_v4 = (const uint4*)(uintptr_t)p.x_addr + (uint64_t)batch * v4_per_row;
    const uint4* w_v4 = (const uint4*)(uintptr_t)p.w_addr + (uint64_t)row * v4_per_row;

    float acc = 0.0f;
    for (uint32_t vi = lane; vi < v4_per_row; vi += 32u) {
        acc += dot8_bf16_bf16(x_v4[vi], __ldg(&w_v4[vi]));
    }
    acc = warp_sum(acc);

    if (lane == 0u) {
        const uint64_t idx = (uint64_t)batch * p.M + row;
        if (p.out_mode == 0u) {
            ((uint16_t*)(uintptr_t)p.y_addr)[idx] = f32_to_bf16(acc);
        } else if (p.out_mode == 1u) {
            ((uint16_t*)(uintptr_t)p.y_addr)[idx] = f32_to_bf16(squared_relu_clamp16(acc));
        } else if (p.out_mode == 2u) {
            ((float*)(uintptr_t)p.y_addr)[idx] = acc;
        } else {
            const float ex = bf16_to_f32(((const uint16_t*)(uintptr_t)p.extra_addr)[idx]);
            ((uint16_t*)(uintptr_t)p.y_addr)[idx] = f32_to_bf16(acc + ex);
        }
    }
}

// ============================================================================
// 5. BF16 Tensor-Core GEMM (mma.sync.aligned.m16n8k16): Y[S, M] = X[S, K] * W[M, K]^T
//    Requires K % 64 == 0 (true for all Mistral 5 dense projections).
//    Grid: (ceil(M/64), ceil(S/32), 1), Block: (128, 1, 1)
// ============================================================================
__device__ __forceinline__ void m5_gemm_store_elem(
    uint64_t y_addr, uint64_t extra_addr, uint32_t out_mode, uint64_t idx, float val
) {
    if (out_mode == 2u) {
        ((float*)(uintptr_t)y_addr)[idx] = val;
        return;
    }
    if (out_mode == 1u) {
        val = squared_relu_clamp16(val);
    } else if (out_mode == 3u) {
        val += bf16_to_f32(((const uint16_t*)(uintptr_t)extra_addr)[idx]);
    }
    ((uint16_t*)(uintptr_t)y_addr)[idx] = f32_to_bf16(val);
}

extern "C" __global__ __launch_bounds__(128)
void m5_bf16_gemm(M5Bf16MatmulArgs p) {
    __align__(16) __shared__ uint16_t sX[32][72];

    const uint32_t tid = threadIdx.x;
    const uint32_t sg = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t g_id = lane >> 2u;
    const uint32_t t = lane & 3u;

    const uint32_t m0 = blockIdx.x * 64u + sg * 16u + g_id;
    const uint32_t m1 = m0 + 8u;
    const uint32_t s_base = blockIdx.y * 32u;

    const uint4* x_v4 = (const uint4*)(uintptr_t)p.x_addr;
    const uint32_t* w_u32 = (const uint32_t*)(uintptr_t)p.w_addr;

    const uint32_t v4_x_row = p.K >> 3u;
    const uint32_t u32_w_row = p.K >> 1u;
    const uint32_t n_k64 = p.K >> 6u;

    const uint32_t xr0 = tid >> 3u;
    const uint32_t xr1 = xr0 + 16u;
    const uint32_t xk = tid & 7u;
    const uint32_t gs0 = s_base + xr0;
    const uint32_t gs1 = s_base + xr1;

    float d00 = 0.0f, d01 = 0.0f, d02 = 0.0f, d03 = 0.0f;
    float d10 = 0.0f, d11 = 0.0f, d12 = 0.0f, d13 = 0.0f;
    float d20 = 0.0f, d21 = 0.0f, d22 = 0.0f, d23 = 0.0f;
    float d30 = 0.0f, d31 = 0.0f, d32 = 0.0f, d33 = 0.0f;

    for (uint32_t k64 = 0u; k64 < n_k64; ++k64) {
        const uint4 xv0 = (gs0 < p.S) ? x_v4[(uint64_t)gs0 * v4_x_row + k64 * 8u + xk] : make_uint4(0u, 0u, 0u, 0u);
        const uint4 xv1 = (gs1 < p.S) ? x_v4[(uint64_t)gs1 * v4_x_row + k64 * 8u + xk] : make_uint4(0u, 0u, 0u, 0u);
        *(uint4*)&sX[xr0][xk * 8u] = xv0;
        *(uint4*)&sX[xr1][xk * 8u] = xv1;
        __syncthreads();

        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            const uint32_t k_u32 = k64 * 32u + ks * 8u + t;
            const uint32_t a0 = (m0 < p.M) ? __ldg(&w_u32[(uint64_t)m0 * u32_w_row + k_u32])      : 0u;
            const uint32_t a2 = (m0 < p.M) ? __ldg(&w_u32[(uint64_t)m0 * u32_w_row + k_u32 + 4u]) : 0u;
            const uint32_t a1 = (m1 < p.M) ? __ldg(&w_u32[(uint64_t)m1 * u32_w_row + k_u32])      : 0u;
            const uint32_t a3 = (m1 < p.M) ? __ldg(&w_u32[(uint64_t)m1 * u32_w_row + k_u32 + 4u]) : 0u;

            const uint32_t k_sub = ks * 16u + t * 2u;
            mma_m16n8k16_bf16(d00, d01, d02, d03, a0, a1, a2, a3, *(const uint32_t*)&sX[0u  + g_id][k_sub], *(const uint32_t*)&sX[0u  + g_id][k_sub + 8u]);
            mma_m16n8k16_bf16(d10, d11, d12, d13, a0, a1, a2, a3, *(const uint32_t*)&sX[8u  + g_id][k_sub], *(const uint32_t*)&sX[8u  + g_id][k_sub + 8u]);
            mma_m16n8k16_bf16(d20, d21, d22, d23, a0, a1, a2, a3, *(const uint32_t*)&sX[16u + g_id][k_sub], *(const uint32_t*)&sX[16u + g_id][k_sub + 8u]);
            mma_m16n8k16_bf16(d30, d31, d32, d33, a0, a1, a2, a3, *(const uint32_t*)&sX[24u + g_id][k_sub], *(const uint32_t*)&sX[24u + g_id][k_sub + 8u]);
        }
        __syncthreads();
    }

#define M5_ST_UNIFIED(NT, V0, V1, V2, V3) do { \
        const uint32_t os0 = s_base + (NT) * 8u + t * 2u; \
        const uint32_t os1 = os0 + 1u; \
        if (m0 < p.M) { \
            if (os0 < p.S) m5_gemm_store_elem(p.y_addr, p.extra_addr, p.out_mode, (uint64_t)os0 * p.M + m0, V0); \
            if (os1 < p.S) m5_gemm_store_elem(p.y_addr, p.extra_addr, p.out_mode, (uint64_t)os1 * p.M + m0, V1); \
        } \
        if (m1 < p.M) { \
            if (os0 < p.S) m5_gemm_store_elem(p.y_addr, p.extra_addr, p.out_mode, (uint64_t)os0 * p.M + m1, V2); \
            if (os1 < p.S) m5_gemm_store_elem(p.y_addr, p.extra_addr, p.out_mode, (uint64_t)os1 * p.M + m1, V3); \
        } \
    } while (0)
    M5_ST_UNIFIED(0u, d00, d01, d02, d03);
    M5_ST_UNIFIED(1u, d10, d11, d12, d13);
    M5_ST_UNIFIED(2u, d20, d21, d22, d23);
    M5_ST_UNIFIED(3u, d30, d31, d32, d33);
#undef M5_ST_UNIFIED
}

// ============================================================================
// 6. GDP Causal Depthwise Conv1D (k=4) + SiLU (exact for any S >= 1)
//    Grid: (ceil(C/256), 1, 1), Block: (256, 1, 1)
// ============================================================================
struct M5GdpConvArgs {
    uint64_t x_addr;     // BF16 [S, C]
    uint64_t state_addr; // F32 [C, 3] (in-place shift register [x_{t-3}, x_{t-2}, x_{t-1}])
    uint64_t w_addr;     // BF16 [C, 4]
    uint64_t out_addr;   // BF16 [S, C]
    uint32_t C;
    uint32_t S;
};

extern "C" __global__ __launch_bounds__(256)
void m5_gdp_conv(M5GdpConvArgs p) {
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    if (c >= p.C) return;

    const uint16_t* x_buf = (const uint16_t*)(uintptr_t)p.x_addr;
    const uint16_t* w_buf = (const uint16_t*)(uintptr_t)p.w_addr + (uint64_t)c * 4u;
    float* st = (float*)(uintptr_t)p.state_addr + (uint64_t)c * 3u;
    uint16_t* out_buf = (uint16_t*)(uintptr_t)p.out_addr;

    const float w0 = bf16_to_f32(w_buf[0]);
    const float w1 = bf16_to_f32(w_buf[1]);
    const float w2 = bf16_to_f32(w_buf[2]);
    const float w3 = bf16_to_f32(w_buf[3]);

    float h0 = st[0];
    float h1 = st[1];
    float h2 = st[2];

    for (uint32_t s = 0u; s < p.S; ++s) {
        const float x = bf16_to_f32(x_buf[(uint64_t)s * p.C + c]);
        const float conv = fmaf(w3, x, fmaf(w2, h2, fmaf(w1, h1, w0 * h0)));
        out_buf[(uint64_t)s * p.C + c] = f32_to_bf16(silu_f32(conv));
        h0 = h1;
        h1 = h2;
        h2 = x;
    }

    st[0] = h0;
    st[1] = h1;
    st[2] = h2;
}

// ============================================================================
// 7. Gated DeltaProduct (GDP, H=24, dk=128, dv=64, R=3 Householder updates/tok)
//    Fused with Mamba-2 output gate + per-head RMSNorm (norm_before_gate=False) + o_norm!
//    State layout: F32 [24, 64, 128] (32 KiB/head).
//    512 threads = 64 v-lanes (j = tid & 63) x 8 d-chunks (p = tid >> 6),
//    16 floats of S per thread in registers -> ZERO SMEM state, ZERO stack spill!
//    Grid: (24, 1, 1), Block: (512, 1, 1)
// ============================================================================
struct M5GdpDeltaH3Args {
    uint64_t q_addr;        // BF16 [S, 24, 128] (post conv+silu)
    uint64_t k_addr;        // BF16 [S, 24, 3, 128] (post conv+silu)
    uint64_t v_addr;        // BF16 [S, 24, 3, 64] (post conv+silu)
    uint64_t beta_addr;     // F32  [S, 24, 3] (raw logits before sigmoid)
    uint64_t decay_addr;    // F32  [S, 24] (raw w_decay output)
    uint64_t neg_exp_a_addr;// F32  [24] (precomputed -exp(A_log))
    uint64_t dt_bias_addr;  // F32  [24]
    uint64_t z_addr;        // BF16 [S, 24, 64] (wo_gate output)
    uint64_t o_norm_addr;   // BF16 [24, 64]
    uint64_t state_addr;    // F32  [24, 64, 128] (in-place)
    uint64_t out_addr;      // BF16 [S, 24, 64]
    uint32_t S;
    float norm_eps;         // 1e-5
};

extern "C" __global__ __launch_bounds__(512)
void m5_gdp_delta_h3(M5GdpDeltaH3Args p) {
    __shared__ float s_vec[128];     // L2-normalized k or q (128 floats)
    __shared__ float s_part[8][64];  // 8 partial dot-products per v-lane (2 KiB)
    __shared__ float s_v[64];        // v[0..63] or gated y[0..63]
    __shared__ float s_red[4];       // warp reduction scratch

    const uint32_t h = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t j = tid & 63u;      // v_dim index (0..63)
    const uint32_t chunk = tid >> 6u;  // d-chunk index (0..7), covers d = chunk*16 .. chunk*16+15
    const uint32_t d_base = chunk * 16u;

    float* st_head = (float*)(uintptr_t)p.state_addr + (uint64_t)h * 64u * 128u;
    float* st_row = st_head + (uint64_t)j * 128u + d_base;

    // Load 16 floats of S[h, j, d_base..d_base+15] into registers once for all S tokens
    float s0  = st_row[0],  s1  = st_row[1],  s2  = st_row[2],  s3  = st_row[3];
    float s4  = st_row[4],  s5  = st_row[5],  s6  = st_row[6],  s7  = st_row[7];
    float s8  = st_row[8],  s9  = st_row[9],  s10 = st_row[10], s11 = st_row[11];
    float s12 = st_row[12], s13 = st_row[13], s14 = st_row[14], s15 = st_row[15];

    const float neg_exp_a = ((const float*)(uintptr_t)p.neg_exp_a_addr)[h];
    const float dt_b = ((const float*)(uintptr_t)p.dt_bias_addr)[h];
    const uint16_t* o_norm = (const uint16_t*)(uintptr_t)p.o_norm_addr + (uint64_t)h * 64u;
    const float o_nw = (chunk == 0u) ? bf16_to_f32(o_norm[j]) : 0.0f;

    const uint16_t* q_all = (const uint16_t*)(uintptr_t)p.q_addr;
    const uint16_t* k_all = (const uint16_t*)(uintptr_t)p.k_addr;
    const uint16_t* v_all = (const uint16_t*)(uintptr_t)p.v_addr;
    const float* beta_all = (const float*)(uintptr_t)p.beta_addr;
    const float* decay_all = (const float*)(uintptr_t)p.decay_addr;
    const uint16_t* z_all = (const uint16_t*)(uintptr_t)p.z_addr;
    uint16_t* out_all = (uint16_t*)(uintptr_t)p.out_addr;

    constexpr float INV_SQRT_128 = 0.08838834764831845f;

    for (uint32_t tok = 0u; tok < p.S; ++tok) {
        // 1. Apply scalar exponential decay to S once per token
        const float g_raw = decay_all[(uint64_t)tok * 24u + h];
        const float decay = expf(neg_exp_a * softplus_f32(g_raw + dt_b));
        s0  *= decay; s1  *= decay; s2  *= decay; s3  *= decay;
        s4  *= decay; s5  *= decay; s6  *= decay; s7  *= decay;
        s8  *= decay; s9  *= decay; s10 *= decay; s11 *= decay;
        s12 *= decay; s13 *= decay; s14 *= decay; s15 *= decay;

        // 2. Three sequential Householder delta-rule updates (r = 0, 1, 2)
        for (uint32_t r = 0u; r < 3u; ++r) {
            if (tid < 128u) {
                const uint64_t k_off = (((uint64_t)tok * 24u + h) * 3u + r) * 128u + tid;
                const float kv = bf16_to_f32(k_all[k_off]);
                s_vec[tid] = kv;
                const float ws = warp_sum(kv * kv);
                if ((tid & 31u) == 0u) s_red[tid >> 5u] = ws;
            }
            if (tid < 64u) {
                const uint64_t v_off = (((uint64_t)tok * 24u + h) * 3u + r) * 64u + tid;
                s_v[tid] = bf16_to_f32(v_all[v_off]);
            }
            __syncthreads();

            if (tid < 128u) {
                const float inv_n = rsqrtf(s_red[0] + s_red[1] + s_red[2] + s_red[3] + 1e-6f);
                s_vec[tid] *= inv_n;
            }
            __syncthreads();

            const float k0  = s_vec[d_base + 0],  k1  = s_vec[d_base + 1],  k2  = s_vec[d_base + 2],  k3  = s_vec[d_base + 3];
            const float k4  = s_vec[d_base + 4],  k5  = s_vec[d_base + 5],  k6  = s_vec[d_base + 6],  k7  = s_vec[d_base + 7];
            const float k8  = s_vec[d_base + 8],  k9  = s_vec[d_base + 9],  k10 = s_vec[d_base + 10], k11 = s_vec[d_base + 11];
            const float k12 = s_vec[d_base + 12], k13 = s_vec[d_base + 13], k14 = s_vec[d_base + 14], k15 = s_vec[d_base + 15];

            float part = 0.0f;
            part = fmaf(s0,  k0,  part); part = fmaf(s1,  k1,  part);
            part = fmaf(s2,  k2,  part); part = fmaf(s3,  k3,  part);
            part = fmaf(s4,  k4,  part); part = fmaf(s5,  k5,  part);
            part = fmaf(s6,  k6,  part); part = fmaf(s7,  k7,  part);
            part = fmaf(s8,  k8,  part); part = fmaf(s9,  k9,  part);
            part = fmaf(s10, k10, part); part = fmaf(s11, k11, part);
            part = fmaf(s12, k12, part); part = fmaf(s13, k13, part);
            part = fmaf(s14, k14, part); part = fmaf(s15, k15, part);
            s_part[chunk][j] = part;
            __syncthreads();

            const float pred = (s_part[0][j] + s_part[1][j]) + (s_part[2][j] + s_part[3][j])
                             + (s_part[4][j] + s_part[5][j]) + (s_part[6][j] + s_part[7][j]);
            const float beta = 1.0f / (1.0f + expf(-beta_all[((uint64_t)tok * 24u + h) * 3u + r]));
            const float delta = beta * (s_v[j] - pred);

            s0  = fmaf(delta, k0,  s0);  s1  = fmaf(delta, k1,  s1);
            s2  = fmaf(delta, k2,  s2);  s3  = fmaf(delta, k3,  s3);
            s4  = fmaf(delta, k4,  s4);  s5  = fmaf(delta, k5,  s5);
            s6  = fmaf(delta, k6,  s6);  s7  = fmaf(delta, k7,  s7);
            s8  = fmaf(delta, k8,  s8);  s9  = fmaf(delta, k9,  s9);
            s10 = fmaf(delta, k10, s10); s11 = fmaf(delta, k11, s11);
            s12 = fmaf(delta, k12, s12); s13 = fmaf(delta, k13, s13);
            s14 = fmaf(delta, k14, s14); s15 = fmaf(delta, k15, s15);
            __syncthreads();
        }

        // 3. Query read: L2-norm(q) * (1/sqrt(128))
        if (tid < 128u) {
            const uint64_t q_off = ((uint64_t)tok * 24u + h) * 128u + tid;
            const float qv = bf16_to_f32(q_all[q_off]);
            s_vec[tid] = qv;
            const float ws = warp_sum(qv * qv);
            if ((tid & 31u) == 0u) s_red[tid >> 5u] = ws;
        }
        __syncthreads();

        if (tid < 128u) {
            const float inv_n = rsqrtf(s_red[0] + s_red[1] + s_red[2] + s_red[3] + 1e-6f) * INV_SQRT_128;
            s_vec[tid] *= inv_n;
        }
        __syncthreads();

        float qpart = 0.0f;
        qpart = fmaf(s0,  s_vec[d_base + 0],  qpart); qpart = fmaf(s1,  s_vec[d_base + 1],  qpart);
        qpart = fmaf(s2,  s_vec[d_base + 2],  qpart); qpart = fmaf(s3,  s_vec[d_base + 3],  qpart);
        qpart = fmaf(s4,  s_vec[d_base + 4],  qpart); qpart = fmaf(s5,  s_vec[d_base + 5],  qpart);
        qpart = fmaf(s6,  s_vec[d_base + 6],  qpart); qpart = fmaf(s7,  s_vec[d_base + 7],  qpart);
        qpart = fmaf(s8,  s_vec[d_base + 8],  qpart); qpart = fmaf(s9,  s_vec[d_base + 9],  qpart);
        qpart = fmaf(s10, s_vec[d_base + 10], qpart); qpart = fmaf(s11, s_vec[d_base + 11], qpart);
        qpart = fmaf(s12, s_vec[d_base + 12], qpart); qpart = fmaf(s13, s_vec[d_base + 13], qpart);
        qpart = fmaf(s14, s_vec[d_base + 14], qpart); qpart = fmaf(s15, s_vec[d_base + 15], qpart);
        s_part[chunk][j] = qpart;
        __syncthreads();

        // 4. Fused Mamba-2 output gate + per-head RMSNorm (norm_before_gate=False) + o_norm
        if (chunk == 0u) {
            const float y = (s_part[0][j] + s_part[1][j]) + (s_part[2][j] + s_part[3][j])
                          + (s_part[4][j] + s_part[5][j]) + (s_part[6][j] + s_part[7][j]);
            const uint64_t zo = ((uint64_t)tok * 24u + h) * 64u + j;
            const float yg = y * silu_f32(bf16_to_f32(z_all[zo]));
            s_v[j] = yg;
            const float ws = warp_sum(yg * yg);
            if ((j & 31u) == 0u) s_red[j >> 5u] = ws;
        }
        __syncthreads();

        if (chunk == 0u) {
            const float inv_rms = rsqrtf((s_red[0] + s_red[1]) * (1.0f / 64.0f) + p.norm_eps);
            const uint64_t oo = ((uint64_t)tok * 24u + h) * 64u + j;
            out_all[oo] = f32_to_bf16(s_v[j] * inv_rms * o_nw);
        }
        __syncthreads();
    }

    st_row[0]  = s0;  st_row[1]  = s1;  st_row[2]  = s2;  st_row[3]  = s3;
    st_row[4]  = s4;  st_row[5]  = s5;  st_row[6]  = s6;  st_row[7]  = s7;
    st_row[8]  = s8;  st_row[9]  = s9;  st_row[10] = s10; st_row[11] = s11;
    st_row[12] = s12; st_row[13] = s13; st_row[14] = s14; st_row[15] = s15;
}

// ============================================================================
// 8. Standard LayerNorm (eps=1e-6 for DSA indexer k_norm[128] & q_input_norm[3072])
//    Supports writing directly into cache at offset (pos0 + s) * dim!
//    Grid: (S, 1, 1), Block: (256, 1, 1)
// ============================================================================
struct M5LayerNormArgs {
    uint64_t x_addr;    // BF16 [S, dim]
    uint64_t w_addr;    // BF16 [dim]
    uint64_t b_addr;    // BF16 [dim]
    uint64_t out_addr;  // BF16 [*, dim]
    uint64_t pos_addr;  // Optional U32* dynamic pos0 (for ReplayGraph!)
    uint32_t dim;
    uint32_t dst_pos0;  // 0 for normal buffer, pos0 when writing into k_idx_cache
    float eps;
    uint32_t _pad0;
};

extern "C" __global__ __launch_bounds__(256)
void m5_layernorm(M5LayerNormArgs p) {
    __shared__ float s_sum[8];
    __shared__ float s_sq[8];

    const uint32_t s = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t dim = p.dim;
    const uint32_t pos0 = (p.pos_addr != 0ull) ? *(const uint32_t*)(uintptr_t)p.pos_addr : p.dst_pos0;

    const uint16_t* x = (const uint16_t*)(uintptr_t)p.x_addr + (uint64_t)s * dim;
    const uint16_t* w = (const uint16_t*)(uintptr_t)p.w_addr;
    const uint16_t* b = (const uint16_t*)(uintptr_t)p.b_addr;
    uint16_t* out = (uint16_t*)(uintptr_t)p.out_addr + (uint64_t)(pos0 + s) * dim;

    float sum = 0.0f;
    for (uint32_t i = tid; i < dim; i += 256u) {
        sum += bf16_to_f32(x[i]);
    }
    sum = warp_sum(sum);
    if (lane == 0u) s_sum[warp] = sum;
    __syncthreads();

    float tot_mean = (tid < 8u) ? s_sum[tid] : 0.0f;
    tot_mean = warp_sum(tot_mean);
    if (tid == 0u) s_sum[0] = tot_mean / (float)dim;
    __syncthreads();
    const float mean = s_sum[0];

    float var = 0.0f;
    for (uint32_t i = tid; i < dim; i += 256u) {
        const float d = bf16_to_f32(x[i]) - mean;
        var = fmaf(d, d, var);
    }
    var = warp_sum(var);
    if (lane == 0u) s_sq[warp] = var;
    __syncthreads();

    float tot_var = (tid < 8u) ? s_sq[tid] : 0.0f;
    tot_var = warp_sum(tot_var);
    if (tid == 0u) s_sq[0] = rsqrtf(tot_var / (float)dim + p.eps);
    __syncthreads();
    const float inv_std = s_sq[0];

    for (uint32_t i = tid; i < dim; i += 256u) {
        const float v = (bf16_to_f32(x[i]) - mean) * inv_std;
        out[i] = f32_to_bf16(fmaf(v, bf16_to_f32(w[i]), bf16_to_f32(b[i])));
    }
}

// ============================================================================
// 9. KV Cache Store for Sparse MQA (n_kv_heads=1, head_dim=256, NoPE)
//    Grid: (S, 1, 1), Block: (32, 1, 1) (1 warp: 32 lanes x 8 BF16 = 256!)
// ============================================================================
struct M5KvStoreArgs {
    uint64_t k_in_addr;    // BF16 [S, 256]
    uint64_t v_in_addr;    // BF16 [S, 256]
    uint64_t k_cache_addr; // BF16 [max_ctx, 256]
    uint64_t v_cache_addr; // BF16 [max_ctx, 256]
    uint64_t pos_addr;     // Optional U32* dynamic pos0 (for ReplayGraph!)
    uint32_t pos0;
    uint32_t S;
};

extern "C" __global__ __launch_bounds__(32)
void m5_kv_store(M5KvStoreArgs p) {
    const uint32_t s = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    const uint32_t pos0 = (p.pos_addr != 0ull) ? *(const uint32_t*)(uintptr_t)p.pos_addr : p.pos0;
    const uint64_t src = (uint64_t)s * 32u + lane;
    const uint64_t dst = (uint64_t)(pos0 + s) * 32u + lane;
    ((uint4*)(uintptr_t)p.k_cache_addr)[dst] = ((const uint4*)(uintptr_t)p.k_in_addr)[src];
    ((uint4*)(uintptr_t)p.v_cache_addr)[dst] = ((const uint4*)(uintptr_t)p.v_in_addr)[src];
}

// ============================================================================
// 10A. DSA Lightning Indexer Score Computation (when kv_len > topk = 2048)
//      score[s, j] = sum_{h=0..3} (w[s, h] / sqrt(512)) * ReLU(dot(q[s, h], k_cache[j]))
//      Grid: (ceil(kv_len / 8), S, 1), Block: (256, 1, 1) (8 warps = 8 positions/CTA)
// ============================================================================
struct M5DsaScoreArgs {
    uint64_t q_idx_addr;     // BF16 [S, 4, 128]
    uint64_t k_idx_cache;    // BF16 [max_ctx, 128]
    uint64_t w_idx_addr;     // F32  [S, 4] (raw weights_proj output)
    uint64_t scores_addr;    // F32  [S, max_kv_len]
    uint64_t pos_addr;       // Optional U32* dynamic pos0 (for Sparse ReplayGraph!)
    uint32_t pos0;
    uint32_t kv_stride;      // stride between tokens in scores_addr
    uint32_t S;
    uint32_t _pad0;
};

extern "C" __global__ __launch_bounds__(256)
void m5_dsa_score(M5DsaScoreArgs p) {
    __shared__ float s_q[4][128];
    __shared__ float s_w[4];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t s = blockIdx.y;
    const uint32_t pos0 = (p.pos_addr != 0ull) ? *(const uint32_t*)(uintptr_t)p.pos_addr : p.pos0;
    const uint32_t pos = pos0 + s;

    const uint16_t* q_tok = (const uint16_t*)(uintptr_t)p.q_idx_addr + (uint64_t)s * 512u;
    for (uint32_t i = tid; i < 512u; i += 256u) {
        s_q[i >> 7u][i & 127u] = bf16_to_f32(q_tok[i]);
    }
    if (tid < 4u) {
        constexpr float INV_SQRT_512 = 0.04419417382415922f;
        s_w[tid] = ((const float*)(uintptr_t)p.w_idx_addr)[(uint64_t)s * 4u + tid] * INV_SQRT_512;
    }
    __syncthreads();

    const uint32_t d = lane * 4u;
    const uint32_t j_stride = gridDim.x * 8u;
    const uint16_t* k_base = (const uint16_t*)(uintptr_t)p.k_idx_cache;
    float* scores_s = (float*)(uintptr_t)p.scores_addr + (uint64_t)s * p.kv_stride;

    // Grid-stride loop supports arbitrary context lengths with fixed ReplayGraph grid!
    for (uint32_t j = blockIdx.x * 8u + warp; j <= pos && j < p.kv_stride; j += j_stride) {
        const uint16_t* k_row = k_base + (uint64_t)j * 128u;
        const float k0 = bf16_to_f32(k_row[d + 0]);
        const float k1 = bf16_to_f32(k_row[d + 1]);
        const float k2 = bf16_to_f32(k_row[d + 2]);
        const float k3 = bf16_to_f32(k_row[d + 3]);

        float total = 0.0f;
        #pragma unroll
        for (uint32_t h = 0u; h < 4u; ++h) {
            float dot = s_q[h][d + 0] * k0 + s_q[h][d + 1] * k1
                      + s_q[h][d + 2] * k2 + s_q[h][d + 3] * k3;
            dot = warp_sum(dot);
            if (dot > 0.0f) total = fmaf(s_w[h], dot, total);
        }

        if (lane == 0u) {
            scores_s[j] = total;
        }
    }
}

// ============================================================================
// 10B. Exact Deterministic O(N) 4-pass Radix Top-K Selection (topk=2048)
//      Uses ballot+prefix-scan per 256-pos chunk: zero race, ascending tie order!
//      Grid: (S, 1, 1), Block: (256, 1, 1)
// ============================================================================
struct M5DsaTopkArgs {
    uint64_t scores_addr; // F32 [S, kv_stride]
    uint64_t topk_addr;   // U32 [S, topk]
    uint64_t pos_addr;    // Optional U32* dynamic pos0 (for Sparse ReplayGraph!)
    uint32_t pos0;
    uint32_t kv_stride;
    uint32_t topk;        // 2048
    uint32_t _pad0;
};

static __device__ __forceinline__ uint32_t f32_to_ordered_u32(float f) {
    if (!isfinite(f)) return 0u;
    if (f == 0.0f) f = 0.0f; // normalize -0.0f -> +0.0f
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

extern "C" __global__ __launch_bounds__(256)
void m5_dsa_topk(M5DsaTopkArgs p) {
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_warp_cnt[8];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_rem;
    __shared__ uint32_t s_out_cnt;

    const uint32_t s = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t pos0 = (p.pos_addr != 0ull) ? *(const uint32_t*)(uintptr_t)p.pos_addr : p.pos0;
    const uint32_t kv_len = pos0 + s + 1u;
    const uint32_t K = p.topk;
    if (kv_len <= K) return;

    const float* scores = (const float*)(uintptr_t)p.scores_addr + (uint64_t)s * p.kv_stride;
    uint32_t* out_idx = (uint32_t*)(uintptr_t)p.topk_addr + (uint64_t)s * K;

    if (tid == 0u) {
        s_prefix = 0u;
        s_rem = K;
        s_out_cnt = 0u;
    }
    __syncthreads();

    // 4-pass MSB-first 8-bit radix selection finds exact K-th largest ordered u32 key
    for (int shift = 24; shift >= 0; shift -= 8) {
        s_hist[tid] = 0u;
        __syncthreads();

        const uint32_t mask = (shift == 24) ? 0u : (~0u << (shift + 8));
        const uint32_t pref = s_prefix;
        for (uint32_t j = tid; j < kv_len; j += 256u) {
            const uint32_t key = f32_to_ordered_u32(scores[j]);
            if ((key & mask) == pref) {
                atomicAdd(&s_hist[(key >> shift) & 0xffu], 1u);
            }
        }
        __syncthreads();

        if (tid == 0u) {
            uint32_t rem = s_rem;
            uint32_t chosen = 0u;
            for (int b = 255; b >= 0; --b) {
                const uint32_t c = s_hist[b];
                if (rem <= c) {
                    chosen = (uint32_t)b;
                    break;
                }
                rem -= c;
            }
            s_prefix = pref | (chosen << shift);
            s_rem = rem;
        }
        __syncthreads();
    }

    const uint32_t thresh = s_prefix;
    const uint32_t lane_mask = (1u << lane) - 1u;

    // Pass 1: emit all strictly greater keys in deterministic ascending position order
    for (uint32_t base = 0u; base < kv_len; base += 256u) {
        const uint32_t j = base + tid;
        const bool match = (j < kv_len) && (f32_to_ordered_u32(scores[j]) > thresh);
        const uint32_t mask = __ballot_sync(0xffffffffu, match);
        if (lane == 0u) s_warp_cnt[warp] = __popc(mask);
        __syncthreads();

        uint32_t w_off = 0u;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            if (w < warp) w_off += s_warp_cnt[w];
        }
        const uint32_t cur_base = s_out_cnt;
        if (match) {
            const uint32_t pos = cur_base + w_off + __popc(mask & lane_mask);
            if (pos < K) out_idx[pos] = j;
        }
        __syncthreads();
        if (tid == 0u) {
            uint32_t csum = 0u;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) csum += s_warp_cnt[w];
            s_out_cnt = cur_base + csum;
        }
        __syncthreads();
    }

    // Pass 2: fill remaining ties equal to threshold in deterministic ascending position order
    for (uint32_t base = 0u; base < kv_len; base += 256u) {
        const uint32_t cur_base = s_out_cnt;
        if (cur_base >= K) break;
        const uint32_t j = base + tid;
        const bool match = (j < kv_len) && (f32_to_ordered_u32(scores[j]) == thresh);
        const uint32_t mask = __ballot_sync(0xffffffffu, match);
        if (lane == 0u) s_warp_cnt[warp] = __popc(mask);
        __syncthreads();

        uint32_t w_off = 0u;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            if (w < warp) w_off += s_warp_cnt[w];
        }
        if (match) {
            const uint32_t pos = cur_base + w_off + __popc(mask & lane_mask);
            if (pos < K) out_idx[pos] = j;
        }
        __syncthreads();
        if (tid == 0u) {
            uint32_t csum = 0u;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) csum += s_warp_cnt[w];
            s_out_cnt = cur_base + csum;
        }
        __syncthreads();
    }
}

// ============================================================================
// 11. Sparse / Dense MQA SDPA (16 Q heads, 1 KV head, head_dim=256, NoPE)
//     8 warps split sequence positions, 32 lanes x 8 BF16 = 256 dims/load!
//     Grid: (16, S, 1), Block: (256, 1, 1)
// ============================================================================
struct M5SparseMqaSdpaArgs {
    uint64_t q_addr;       // BF16 [S, 16, 256]
    uint64_t k_cache_addr; // BF16 [max_ctx, 256]
    uint64_t v_cache_addr; // BF16 [max_ctx, 256]
    uint64_t topk_addr;    // Optional U32 [S, topk] (used when pos+1 > topk)
    uint64_t out_addr;     // BF16 [S, 16, 256]
    uint64_t pos_addr;     // Optional U32* dynamic pos0 (for ReplayGraph!)
    uint32_t pos0;
    uint32_t topk;         // 2048
    float scale;           // 1/sqrt(256) = 0.0625
    uint32_t _pad0;
};

extern "C" __global__ __launch_bounds__(256)
void m5_sparse_mqa_sdpa(M5SparseMqaSdpaArgs p) {
    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_acc[8][256]; // 8 KiB

    const uint32_t h = blockIdx.x;
    const uint32_t s = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    const uint32_t pos0 = (p.pos_addr != 0ull) ? *(const uint32_t*)(uintptr_t)p.pos_addr : p.pos0;
    const uint32_t kv_len = pos0 + s + 1u;
    const bool is_sparse = (kv_len > p.topk) && (p.topk_addr != 0ull);
    const uint32_t n_iter = is_sparse ? p.topk : kv_len;

    const uint4* q_v4 = (const uint4*)(uintptr_t)p.q_addr + ((uint64_t)s * 16u + h) * 32u;
    const uint4 qv = q_v4[lane];
    const float q0 = __uint_as_float((qv.x & 0xffffu) << 16u);
    const float q1 = __uint_as_float(qv.x & 0xffff0000u);
    const float q2 = __uint_as_float((qv.y & 0xffffu) << 16u);
    const float q3 = __uint_as_float(qv.y & 0xffff0000u);
    const float q4 = __uint_as_float((qv.z & 0xffffu) << 16u);
    const float q5 = __uint_as_float(qv.z & 0xffff0000u);
    const float q6 = __uint_as_float((qv.w & 0xffffu) << 16u);
    const float q7 = __uint_as_float(qv.w & 0xffff0000u);

    const uint4* k_cache = (const uint4*)(uintptr_t)p.k_cache_addr;
    const uint4* v_cache = (const uint4*)(uintptr_t)p.v_cache_addr;
    const uint32_t* topk_idx = is_sparse ? ((const uint32_t*)(uintptr_t)p.topk_addr + (uint64_t)s * p.topk) : nullptr;

    float m_val = -1e30f;
    float l_val = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    for (uint32_t it = warp; it < n_iter; it += 8u) {
        const uint32_t j = is_sparse ? topk_idx[it] : it;
        const uint64_t kv_off = (uint64_t)j * 32u + lane;
        const uint4 kv = __ldg(&k_cache[kv_off]);
        float dot = 0.0f;
        dot = fmaf(q0, __uint_as_float((kv.x & 0xffffu) << 16u), dot);
        dot = fmaf(q1, __uint_as_float(kv.x & 0xffff0000u),      dot);
        dot = fmaf(q2, __uint_as_float((kv.y & 0xffffu) << 16u), dot);
        dot = fmaf(q3, __uint_as_float(kv.y & 0xffff0000u),      dot);
        dot = fmaf(q4, __uint_as_float((kv.z & 0xffffu) << 16u), dot);
        dot = fmaf(q5, __uint_as_float(kv.z & 0xffff0000u),      dot);
        dot = fmaf(q6, __uint_as_float((kv.w & 0xffffu) << 16u), dot);
        dot = fmaf(q7, __uint_as_float(kv.w & 0xffff0000u),      dot);
        const float score = warp_sum(dot) * p.scale;

        const float m_new = fmaxf(m_val, score);
        const float alpha = (l_val > 0.0f) ? expf(m_val - m_new) : 0.0f;
        const float beta = expf(score - m_new);
        l_val = l_val * alpha + beta;
        m_val = m_new;

        const uint4 vv = __ldg(&v_cache[kv_off]);
        a0 = fmaf(beta, __uint_as_float((vv.x & 0xffffu) << 16u), a0 * alpha);
        a1 = fmaf(beta, __uint_as_float(vv.x & 0xffff0000u),      a1 * alpha);
        a2 = fmaf(beta, __uint_as_float((vv.y & 0xffffu) << 16u), a2 * alpha);
        a3 = fmaf(beta, __uint_as_float(vv.y & 0xffff0000u),      a3 * alpha);
        a4 = fmaf(beta, __uint_as_float((vv.z & 0xffffu) << 16u), a4 * alpha);
        a5 = fmaf(beta, __uint_as_float(vv.z & 0xffff0000u),      a5 * alpha);
        a6 = fmaf(beta, __uint_as_float((vv.w & 0xffffu) << 16u), a6 * alpha);
        a7 = fmaf(beta, __uint_as_float(vv.w & 0xffff0000u),      a7 * alpha);
    }

    if (lane == 0u) {
        s_m[warp] = m_val;
        s_l[warp] = l_val;
    }
    const uint32_t d0 = lane * 8u;
    s_acc[warp][d0 + 0] = a0; s_acc[warp][d0 + 1] = a1;
    s_acc[warp][d0 + 2] = a2; s_acc[warp][d0 + 3] = a3;
    s_acc[warp][d0 + 4] = a4; s_acc[warp][d0 + 5] = a5;
    s_acc[warp][d0 + 6] = a6; s_acc[warp][d0 + 7] = a7;
    __syncthreads();

    // All 256 threads each reduce one head_dim element (tid = 0..255) across the 8 warps!
    float g_m = -1e30f;
    #pragma unroll
    for (uint32_t w = 0u; w < 8u; ++w) {
        if (s_l[w] > 0.0f) g_m = fmaxf(g_m, s_m[w]);
    }
    float g_l = 0.0f;
    float g_a = 0.0f;
    #pragma unroll
    for (uint32_t w = 0u; w < 8u; ++w) {
        if (s_l[w] > 0.0f) {
            const float sc = expf(s_m[w] - g_m);
            g_l += s_l[w] * sc;
            g_a = fmaf(s_acc[w][tid], sc, g_a);
        }
    }
    uint16_t* out_h = (uint16_t*)(uintptr_t)p.out_addr + ((uint64_t)s * 16u + h) * 256u;
    out_h[tid] = f32_to_bf16((g_l > 0.0f) ? (g_a / g_l) : 0.0f);
}

// ============================================================================
// 12. MoE Router: NORMALIZED_SIGMOID + score-space router_biases + top-10 + scale 3.16
//     Grid: (S, 1, 1), Block: (256, 1, 1)
// ============================================================================
struct M5MoeRouterArgs {
    uint64_t logits_f32_addr;  // F32 [S, 512]
    uint64_t bias_f32_addr;    // F32 [512]
    uint64_t idx_out_addr;     // VRAM U32 [S, 10]
    uint64_t w_out_addr;       // VRAM F32 [S, 10]
    uint64_t hyb_idx_out_addr; // Optional host-mapped U32 [10] mirror (0 = off)
    uint64_t hyb_w_out_addr;   // Optional host-mapped F32 [10] mirror (0 = off)
    uint64_t hyb_lat_src_addr; // Optional VRAM BF16 [lat_dim] source to export (0 = off)
    uint64_t hyb_lat_dst_addr; // Optional host-mapped BF16 [lat_dim] dest for CPU (0 = off)
    uint32_t num_experts;      // 512
    uint32_t top_k;            // 10
    float routed_scale;        // 3.16
    uint32_t lat_dim;          // 768 (used when hyb_lat_src_addr != 0)
};

extern "C" __global__ __launch_bounds__(256)
void m5_moe_router(M5MoeRouterArgs p) {
    __shared__ float s_prob[512];
    __shared__ float s_score[512];
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_widx[8];
    __shared__ uint32_t s_top_idx[16];
    __shared__ float s_top_prob[16];

    const uint32_t s = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t E = (p.num_experts <= 512u) ? p.num_experts : 512u;
    const uint32_t K = (p.top_k <= 16u) ? p.top_k : 16u;

    // Export VRAM lat_in -> host-mapped hyb_lat_in inside the SAME kernel before sysBarrier()!
    // Eliminates 840 MiB/token of uncached PCIe reads by hot GPU experts & guarantees visibility!
    if (s == 0u && p.hyb_lat_src_addr != 0ull && p.hyb_lat_dst_addr != 0ull) {
        const uint32_t* src_u32 = (const uint32_t*)(uintptr_t)p.hyb_lat_src_addr;
        uint32_t* dst_u32 = (uint32_t*)(uintptr_t)p.hyb_lat_dst_addr;
        const uint32_t n_u32 = p.lat_dim >> 1u;
        for (uint32_t i = tid; i < n_u32; i += 256u) {
            dst_u32[i] = src_u32[i];
        }
    }

    const float* logits = (const float*)(uintptr_t)p.logits_f32_addr + (uint64_t)s * E;
    const float* bias = (const float*)(uintptr_t)p.bias_f32_addr;

    for (uint32_t e = tid; e < E; e += 256u) {
        const float lg = logits[e];
        float prob = isfinite(lg) ? (1.0f / (1.0f + expf(-lg))) : 0.0f;
        if (!isfinite(prob)) prob = 0.0f;
        float sc = prob + bias[e];
        if (!isfinite(sc)) sc = -1e30f;
        s_prob[e] = prob;
        s_score[e] = sc;
    }
    __syncthreads();

    for (uint32_t k = 0u; k < K; ++k) {
        float best_v = -3.402823466e+38f;
        uint32_t best_i = 0u;
        for (uint32_t e = tid; e < E; e += 256u) {
            const float v = s_score[e];
            if (v > best_v || (v == best_v && e < best_i)) {
                best_v = v;
                best_i = e;
            }
        }
        // Warp reduction keeping tie-break to lower index
        #pragma unroll
        for (uint32_t off = 16u; off > 0u; off >>= 1u) {
            const float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
            const uint32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0u) {
            s_wmax[warp] = best_v;
            s_widx[warp] = best_i;
        }
        __syncthreads();

        if (tid == 0u) {
            float gv = s_wmax[0];
            uint32_t gi = s_widx[0];
            #pragma unroll
            for (uint32_t w = 1u; w < 8u; ++w) {
                if (s_wmax[w] > gv || (s_wmax[w] == gv && s_widx[w] < gi)) {
                    gv = s_wmax[w];
                    gi = s_widx[w];
                }
            }
            if (gi >= E) gi = 0u;
            s_top_idx[k] = gi;
            s_top_prob[k] = s_prob[gi];
            s_score[gi] = -3.402823466e+38f;
        }
        __syncthreads();
    }

    if (tid == 0u) {
        float psum = 0.0f;
        for (uint32_t k = 0u; k < K; ++k) psum += s_top_prob[k];
        const float inv = p.routed_scale / fmaxf(psum, 1e-20f);
        uint32_t* idx_out = (uint32_t*)(uintptr_t)p.idx_out_addr + (uint64_t)s * K;
        float* w_out = (float*)(uintptr_t)p.w_out_addr + (uint64_t)s * K;
        uint32_t* hyb_idx = (s == 0u && p.hyb_idx_out_addr != 0ull) ? (uint32_t*)(uintptr_t)p.hyb_idx_out_addr : nullptr;
        float* hyb_w = (s == 0u && p.hyb_w_out_addr != 0ull) ? (float*)(uintptr_t)p.hyb_w_out_addr : nullptr;
        for (uint32_t k = 0u; k < K; ++k) {
            const uint32_t eid = s_top_idx[k];
            const float rw = s_top_prob[k] * inv;
            idx_out[k] = eid;
            w_out[k] = rw;
            if (hyb_idx != nullptr) hyb_idx[k] = eid;
            if (hyb_w != nullptr) hyb_w[k] = rw;
        }
    }
}

// ============================================================================
// 13. Tiered MXFP4 MoE W1 + SquaredReLU(clamp=16)
//     Expert block layout (3,342,336 B = 3.1875 MiB):
//       +0:         w1 [4096, 384] U8 (E2M1, 24 blocks of 32/row)
//       +1,572,864: w1_scale [4096, 24] U8 (UE8M0)
//       +1,671,168: w2 [768, 2048] U8 (E2M1, 128 blocks of 32/row)
//       +3,244,032: w2_scale [768, 128] U8 (UE8M0)
//     Grid: (ceil(4096 / 4), top_k, S), Block: (128, 1, 1)
// ============================================================================
struct M5ExpertTierEntry {
    uint64_t base_va;
    uint64_t flags; // bit 0: 1 = VRAM resident, 0 = host RAM
};

constexpr uint64_t M5_OFF_W1  = 0ull;
constexpr uint64_t M5_OFF_W1S = 1572864ull;
constexpr uint64_t M5_OFF_W2  = 1671168ull;
constexpr uint64_t M5_OFF_W2S = 3244032ull;

struct M5MoeW1TierArgs {
    uint64_t x_addr;      // BF16 [S, 768] (latent input)
    uint64_t table_addr;  // M5ExpertTierEntry[512]
    uint64_t idx_addr;    // U32 [S, top_k]
    uint64_t out_addr;    // BF16 [S, top_k, 4096]
    uint32_t H;           // 4096
    uint32_t K;           // 768 (24 blocks of 32)
    uint32_t top_k;       // 10
    uint32_t skip_cold;   // 1 = skip experts with (flags & 1) == 0 (CPU handles them!)
};

extern "C" __global__ __launch_bounds__(128)
void m5_mxfp4_moe_w1_tier(M5MoeW1TierArgs p) {
    const uint32_t sg = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + sg;
    const uint32_t k_slot = blockIdx.y;
    const uint32_t s = blockIdx.z;
    if (row >= p.H) return;

    const uint32_t eid = ((const uint32_t*)(uintptr_t)p.idx_addr)[(uint64_t)s * p.top_k + k_slot];
    if (eid >= 512u) return;
    const M5ExpertTierEntry ent = ((const M5ExpertTierEntry*)(uintptr_t)p.table_addr)[eid];
    if (p.skip_cold != 0u && (ent.flags & 1ull) == 0ull) return;

    const uint32_t n_blk = p.K >> 5u; // 24 for K=768
    float acc = 0.0f;
    if (lane < n_blk) {
        const uint4* x_v4 = (const uint4*)(uintptr_t)p.x_addr + (uint64_t)s * (p.K >> 3u) + (uint64_t)lane * 4u;
        const uint4* w_v4 = (const uint4*)(uintptr_t)(ent.base_va + M5_OFF_W1) + (uint64_t)row * n_blk + lane;
        const uint8_t* sc_buf = (const uint8_t*)(uintptr_t)(ent.base_va + M5_OFF_W1S) + (uint64_t)row * n_blk;

        const uint4 w = __ldg(w_v4);
        const float sc = ue8m0_to_f32(__ldg(&sc_buf[lane]));
        float dot = dot8_bf16_e2m1(x_v4[0], w.x);
        dot += dot8_bf16_e2m1(x_v4[1], w.y);
        dot += dot8_bf16_e2m1(x_v4[2], w.z);
        dot += dot8_bf16_e2m1(x_v4[3], w.w);
        acc = dot * sc;
    }
    acc = warp_sum(acc);

    if (lane == 0u) {
        uint16_t* out = (uint16_t*)(uintptr_t)p.out_addr + ((uint64_t)s * p.top_k + k_slot) * p.H;
        out[row] = f32_to_bf16(squared_relu_clamp16(acc));
    }
}

// ============================================================================
// 14. Tiered MXFP4 MoE W2 + Weighted Combine (+ optional CPU cold-expert merge)
//     Grid: (ceil(768 / 4), S, 1), Block: (128, 1, 1)
// ============================================================================
struct M5MoeW2TierArgs {
    uint64_t mid_addr;     // BF16 [S, top_k, 4096]
    uint64_t table_addr;   // M5ExpertTierEntry[512]
    uint64_t idx_addr;     // U32 [S, top_k]
    uint64_t rw_addr;      // F32 [S, top_k]
    uint64_t cpu_out_addr; // Optional F32 [S, 768] (non-zero = add cpu_out directly)
    uint64_t out_addr;     // BF16 [S, 768]
    uint32_t M;            // 768
    uint32_t K;            // 4096 (128 blocks of 32)
    uint32_t top_k;        // 10
    uint32_t skip_cold;    // 1 = skip cold experts (even when cpu_out_addr == 0, merged later in routed_norm!)
};

extern "C" __global__ __launch_bounds__(128)
void m5_mxfp4_moe_w2_tier(M5MoeW2TierArgs p) {
    const uint32_t sg = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + sg;
    const uint32_t s = blockIdx.y;
    if (row >= p.M) return;

    const uint32_t* idx_s = (const uint32_t*)(uintptr_t)p.idx_addr + (uint64_t)s * p.top_k;
    const float* rw_s = (const float*)(uintptr_t)p.rw_addr + (uint64_t)s * p.top_k;
    const M5ExpertTierEntry* tbl = (const M5ExpertTierEntry*)(uintptr_t)p.table_addr;
    const uint32_t n_blk = p.K >> 5u; // 128 for K=4096
    const bool add_cpu = (p.cpu_out_addr != 0ull);
    const bool skip_cold = add_cpu || ((p.skip_cold & 1u) != 0u);
    const bool out_f32 = ((p.skip_cold & 2u) != 0u);

    float total = 0.0f;
    for (uint32_t k_slot = 0u; k_slot < p.top_k; ++k_slot) {
        const uint32_t eid = idx_s[k_slot];
        if (eid >= 512u) continue;
        const M5ExpertTierEntry ent = tbl[eid];
        if (skip_cold && (ent.flags & 1ull) == 0ull) continue;

        const uint4* mid_v4 = (const uint4*)(uintptr_t)p.mid_addr + ((uint64_t)s * p.top_k + k_slot) * (p.K >> 3u);
        const uint4* w_v4 = (const uint4*)(uintptr_t)(ent.base_va + M5_OFF_W2) + (uint64_t)row * n_blk;
        const uint8_t* sc_buf = (const uint8_t*)(uintptr_t)(ent.base_va + M5_OFF_W2S) + (uint64_t)row * n_blk;

        float e_acc = 0.0f;
        for (uint32_t blk = lane; blk < n_blk; blk += 32u) {
            const uint4 w = __ldg(&w_v4[blk]);
            const float sc = ue8m0_to_f32(__ldg(&sc_buf[blk]));
            const uint4* xm = mid_v4 + (uint64_t)blk * 4u;
            float dot = dot8_bf16_e2m1(xm[0], w.x);
            dot += dot8_bf16_e2m1(xm[1], w.y);
            dot += dot8_bf16_e2m1(xm[2], w.z);
            dot += dot8_bf16_e2m1(xm[3], w.w);
            e_acc = fmaf(dot, sc, e_acc);
        }
        total = fmaf(e_acc, rw_s[k_slot], total);
    }
    total = warp_sum(total);

    if (lane == 0u) {
        if (add_cpu) {
            total += ((const float*)(uintptr_t)p.cpu_out_addr)[(uint64_t)s * p.M + row];
        }
        if (out_f32) {
            ((float*)(uintptr_t)p.out_addr)[(uint64_t)s * p.M + row] = total;
        } else {
            ((uint16_t*)(uintptr_t)p.out_addr)[(uint64_t)s * p.M + row] = f32_to_bf16(total);
        }
    }
}

// ============================================================================
// 15. Exact FP32 Argmax (2-phase for vocab_size=262144, unemb_logits_in_fp32=true)
//     Phase 0: Grid (256, 1, 1), Block (256, 1, 1)
//     Phase 1: Grid (1, 1, 1),   Block (256, 1, 1)
// ============================================================================
struct M5ArgmaxF32Args {
    uint64_t logits_f32;
    uint64_t part_val_addr;
    uint64_t part_idx_addr;
    uint64_t out_tok_addr;
    uint64_t out_val_addr;
    uint64_t cand_cnt_addr;
    uint32_t vocab_size;
    uint32_t phase;
};

extern "C" __global__ __launch_bounds__(256)
void m5_argmax_f32(M5ArgmaxF32Args p) {
    __shared__ float s_v[8];
    __shared__ uint32_t s_i[8];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    float best_v = -1e30f;
    uint32_t best_i = 0u;

    if (p.phase == 0u) {
        const float* logits = (const float*)(uintptr_t)p.logits_f32;
        const uint32_t stride = gridDim.x * 256u;
        for (uint32_t i = blockIdx.x * 256u + tid; i < p.vocab_size; i += stride) {
            const float v = logits[i];
            if (v > best_v || (v == best_v && i < best_i)) {
                best_v = v;
                best_i = i;
            }
        }
    } else {
        best_v = ((const float*)(uintptr_t)p.part_val_addr)[tid];
        best_i = ((const uint32_t*)(uintptr_t)p.part_idx_addr)[tid];
    }

    #pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1u) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        const uint32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0u) {
        s_v[warp] = best_v;
        s_i[warp] = best_i;
    }
    __syncthreads();

    if (tid == 0u) {
        float gv = s_v[0];
        uint32_t gi = s_i[0];
        #pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) {
            if (s_v[w] > gv || (s_v[w] == gv && s_i[w] < gi)) {
                gv = s_v[w];
                gi = s_i[w];
            }
        }
        if (p.phase == 0u) {
            ((float*)(uintptr_t)p.part_val_addr)[blockIdx.x] = gv;
            ((uint32_t*)(uintptr_t)p.part_idx_addr)[blockIdx.x] = gi;
        } else {
            ((uint32_t*)(uintptr_t)p.out_tok_addr)[0] = gi;
            ((float*)(uintptr_t)p.out_val_addr)[0] = gv;
            if (p.cand_cnt_addr != 0ull) ((uint32_t*)(uintptr_t)p.cand_cnt_addr)[0] = 0u;
        }
    }
}

// ============================================================================
// 16. FP32 Candidate Compaction for fast temperature/top-p sampling
//     Grid: (256, 1, 1), Block: (256, 1, 1)
// ============================================================================
struct M5CandCompactF32Args {
    uint64_t logits_f32;
    uint64_t out_val_addr;
    uint64_t cand_cnt_addr;
    uint64_t cand_ids_addr;
    uint64_t cand_vals_addr;
    uint32_t vocab_size;
    uint32_t max_cands;
    float delta;
    uint32_t _pad0;
};

extern "C" __global__ __launch_bounds__(256)
void m5_cand_compact_f32(M5CandCompactF32Args p) {
    const float thresh = ((const float*)(uintptr_t)p.out_val_addr)[0] - p.delta;
    const float* logits = (const float*)(uintptr_t)p.logits_f32;
    uint32_t* cnt_ptr = (uint32_t*)(uintptr_t)p.cand_cnt_addr;
    uint32_t* ids = (uint32_t*)(uintptr_t)p.cand_ids_addr;
    float* vals = (float*)(uintptr_t)p.cand_vals_addr;

    const uint32_t stride = gridDim.x * 256u;
    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < p.vocab_size; i += stride) {
        const float v = logits[i];
        if (v >= thresh) {
            const uint32_t slot = atomicAdd(cnt_ptr, 1u);
            if (slot < p.max_cands) {
                ids[slot] = i;
                vals[slot] = v;
            }
        }
    }
}

// ============================================================================
// 17. MTP Prep: concat(RMSNorm(e, e_norm), RMSNorm(h, h_norm)) -> [S, 2*dim]
//     Grid: (S, 1, 1), Block: (256, 1, 1)
// ============================================================================
struct M5MtpConcatNormArgs {
    uint64_t e_addr;      // BF16 [S, dim]
    uint64_t e_norm_addr; // BF16 [dim]
    uint64_t h_addr;      // BF16 [S, dim]
    uint64_t h_norm_addr; // BF16 [dim]
    uint64_t out_addr;    // BF16 [S, 2*dim]
    uint32_t dim;
    float eps;
};

extern "C" __global__ __launch_bounds__(256)
void m5_mtp_concat_norm(M5MtpConcatNormArgs p) {
    __shared__ float s_e[8];
    __shared__ float s_h[8];

    const uint32_t s = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t dim = p.dim;

    const uint16_t* eb = (const uint16_t*)(uintptr_t)p.e_addr + (uint64_t)s * dim;
    const uint16_t* hb = (const uint16_t*)(uintptr_t)p.h_addr + (uint64_t)s * dim;
    const uint16_t* en = (const uint16_t*)(uintptr_t)p.e_norm_addr;
    const uint16_t* hn = (const uint16_t*)(uintptr_t)p.h_norm_addr;
    uint16_t* ob = (uint16_t*)(uintptr_t)p.out_addr + (uint64_t)s * 2u * dim;

    float sq_e = 0.0f, sq_h = 0.0f;
    for (uint32_t i = tid; i < dim; i += 256u) {
        const float ve = bf16_to_f32(eb[i]);
        const float vh = bf16_to_f32(hb[i]);
        sq_e = fmaf(ve, ve, sq_e);
        sq_h = fmaf(vh, vh, sq_h);
    }
    sq_e = warp_sum(sq_e);
    sq_h = warp_sum(sq_h);
    if (lane == 0u) { s_e[warp] = sq_e; s_h[warp] = sq_h; }
    __syncthreads();

    float te = (tid < 8u) ? s_e[tid] : 0.0f;
    float th = (tid < 8u) ? s_h[tid] : 0.0f;
    te = warp_sum(te);
    th = warp_sum(th);
    if (tid == 0u) {
        s_e[0] = rsqrtf(te / (float)dim + p.eps);
        s_h[0] = rsqrtf(th / (float)dim + p.eps);
    }
    __syncthreads();

    const float inv_e = s_e[0];
    const float inv_h = s_h[0];
    for (uint32_t i = tid; i < dim; i += 256u) {
        ob[i]       = f32_to_bf16(bf16_to_f32(eb[i]) * inv_e * bf16_to_f32(en[i]));
        ob[dim + i] = f32_to_bf16(bf16_to_f32(hb[i]) * inv_h * bf16_to_f32(hn[i]));
    }
}

// ============================================================================
// 18. Block-32 OCP FP8 E4M3FN + UE8M0 Coalesced GEMV (2x less VRAM & BW than BF16!)
//     Weight layout: w_addr = U8 [M, K], s_addr = U8 [M, K/32] (UE8M0)
//     Grid: (ceil(M/4), S, 1), Block: (128, 1, 1)
//     out_mode: 0 = BF16, 1 = SquaredReLU(clamp=16)->BF16, 2 = F32, 3 = BF16 + extra
// ============================================================================
struct M5Fp8MatmulArgs {
    uint64_t x_addr;     // BF16 [S, K]
    uint64_t w_addr;     // U8 (FP8 E4M3FN) [M, K]
    uint64_t s_addr;     // U8 (UE8M0) [M, K/32]
    uint64_t y_addr;     // BF16 or F32 [S, M]
    uint64_t extra_addr; // Optional BF16 [S, M]
    uint32_t M;
    uint32_t K;          // Multiple of 64
    uint32_t S;
    uint32_t out_mode;
};

extern "C" __global__ __launch_bounds__(128)
void m5_fp8_gemv(M5Fp8MatmulArgs p) {
    const uint32_t sg = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + sg;
    const uint32_t batch = blockIdx.y;
    if (row >= p.M) return;

    const uint32_t v4w_per_row = p.K >> 4u; // 16 FP8 weights per uint4
    const uint32_t n_blk = p.K >> 5u;       // 1 UE8M0 scale per 32 weights = per 2 uint4s
    const uint2* x_v2 = (const uint2*)(uintptr_t)p.x_addr + (uint64_t)batch * (p.K >> 2u);
    const uint4* w_v4 = (const uint4*)(uintptr_t)p.w_addr + (uint64_t)row * v4w_per_row;
    const uint8_t* sc_row = (const uint8_t*)(uintptr_t)p.s_addr + (uint64_t)row * n_blk;

    float acc = 0.0f;
    for (uint32_t vi = lane; vi < v4w_per_row; vi += 32u) {
        const uint4 w = __ldg(&w_v4[vi]);
        const float sc = ue8m0_to_f32(__ldg(&sc_row[vi >> 1u]));
        const uint2* xp = x_v2 + (uint64_t)vi * 4u;
        float dot = dot4_bf16u2_fp8u32(xp[0], w.x);
        dot += dot4_bf16u2_fp8u32(xp[1], w.y);
        dot += dot4_bf16u2_fp8u32(xp[2], w.z);
        dot += dot4_bf16u2_fp8u32(xp[3], w.w);
        acc = fmaf(dot, sc, acc);
    }
    acc = warp_sum(acc);

    if (lane == 0u) {
        const uint64_t idx = (uint64_t)batch * p.M + row;
        if (p.out_mode == 0u) {
            ((uint16_t*)(uintptr_t)p.y_addr)[idx] = f32_to_bf16(acc);
        } else if (p.out_mode == 1u) {
            ((uint16_t*)(uintptr_t)p.y_addr)[idx] = f32_to_bf16(squared_relu_clamp16(acc));
        } else if (p.out_mode == 2u) {
            ((float*)(uintptr_t)p.y_addr)[idx] = acc;
        } else {
            const float ex = bf16_to_f32(((const uint16_t*)(uintptr_t)p.extra_addr)[idx]);
            ((uint16_t*)(uintptr_t)p.y_addr)[idx] = f32_to_bf16(acc + ex);
        }
    }
}

// ============================================================================
// 19. Block-32 OCP FP8 E4M3FN + UE8M0 BF16 Tensor-Core GEMM (mma.sync.m16n8k16)
//     Every FP8 E4M3FN value converts 100% bit-exact to BF16 -> 200+ TFLOPS prefill!
//     Grid: (ceil(M/64), ceil(S/32), 1), Block: (128, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(128)
void m5_fp8_gemm(M5Fp8MatmulArgs p) {
    __align__(16) __shared__ uint16_t sX[32][40]; // 32 tokens x 32 k-elems (padded to 40)

    const uint32_t tid = threadIdx.x;
    const uint32_t sg = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t g_id = lane >> 2u;
    const uint32_t t = lane & 3u;

    const uint32_t m0 = blockIdx.x * 64u + sg * 16u + g_id;
    const uint32_t m1 = m0 + 8u;
    const uint32_t s_base = blockIdx.y * 32u;

    const uint4* x_v4 = (const uint4*)(uintptr_t)p.x_addr;
    const uint16_t* w_u16 = (const uint16_t*)(uintptr_t)p.w_addr;
    const uint8_t* sc_buf = (const uint8_t*)(uintptr_t)p.s_addr;

    const uint32_t v4_x_row = p.K >> 3u;
    const uint32_t u16_w_row = p.K >> 1u;
    const uint32_t n_k32 = p.K >> 5u;

    // 128 threads load 32 x 32 BF16s = 128 uint4s (1 uint4 per thread!)
    const uint32_t xr = tid >> 2u;   // 0..31
    const uint32_t xk = tid & 3u;    // 0..3 (each uint4 = 8 BF16s)
    const uint32_t gs = s_base + xr;

    float d00 = 0.0f, d01 = 0.0f, d02 = 0.0f, d03 = 0.0f;
    float d10 = 0.0f, d11 = 0.0f, d12 = 0.0f, d13 = 0.0f;
    float d20 = 0.0f, d21 = 0.0f, d22 = 0.0f, d23 = 0.0f;
    float d30 = 0.0f, d31 = 0.0f, d32 = 0.0f, d33 = 0.0f;

    for (uint32_t k32 = 0u; k32 < n_k32; ++k32) {
        const uint4 xv = (gs < p.S) ? x_v4[(uint64_t)gs * v4_x_row + k32 * 4u + xk] : make_uint4(0u, 0u, 0u, 0u);
        *(uint4*)&sX[xr][xk * 8u] = xv;
        __syncthreads();

        const float sc0 = (m0 < p.M) ? ue8m0_to_f32(__ldg(&sc_buf[(uint64_t)m0 * n_k32 + k32])) : 0.0f;
        const float sc1 = (m1 < p.M) ? ue8m0_to_f32(__ldg(&sc_buf[(uint64_t)m1 * n_k32 + k32])) : 0.0f;

        float t00 = 0.0f, t01 = 0.0f, t02 = 0.0f, t03 = 0.0f;
        float t10 = 0.0f, t11 = 0.0f, t12 = 0.0f, t13 = 0.0f;
        float t20 = 0.0f, t21 = 0.0f, t22 = 0.0f, t23 = 0.0f;
        float t30 = 0.0f, t31 = 0.0f, t32 = 0.0f, t33 = 0.0f;

        #pragma unroll
        for (uint32_t ks = 0u; ks < 2u; ++ks) {
            const uint32_t k_u16 = k32 * 16u + ks * 8u + t;
            const uint32_t a0 = (m0 < p.M) ? fp8x2_to_bf16x2(__ldg(&w_u16[(uint64_t)m0 * u16_w_row + k_u16]))      : 0u;
            const uint32_t a2 = (m0 < p.M) ? fp8x2_to_bf16x2(__ldg(&w_u16[(uint64_t)m0 * u16_w_row + k_u16 + 4u])) : 0u;
            const uint32_t a1 = (m1 < p.M) ? fp8x2_to_bf16x2(__ldg(&w_u16[(uint64_t)m1 * u16_w_row + k_u16]))      : 0u;
            const uint32_t a3 = (m1 < p.M) ? fp8x2_to_bf16x2(__ldg(&w_u16[(uint64_t)m1 * u16_w_row + k_u16 + 4u])) : 0u;

            const uint32_t k_sub = ks * 16u + t * 2u;
            mma_m16n8k16_bf16(t00, t01, t02, t03, a0, a1, a2, a3, *(const uint32_t*)&sX[0u  + g_id][k_sub], *(const uint32_t*)&sX[0u  + g_id][k_sub + 8u]);
            mma_m16n8k16_bf16(t10, t11, t12, t13, a0, a1, a2, a3, *(const uint32_t*)&sX[8u  + g_id][k_sub], *(const uint32_t*)&sX[8u  + g_id][k_sub + 8u]);
            mma_m16n8k16_bf16(t20, t21, t22, t23, a0, a1, a2, a3, *(const uint32_t*)&sX[16u + g_id][k_sub], *(const uint32_t*)&sX[16u + g_id][k_sub + 8u]);
            mma_m16n8k16_bf16(t30, t31, t32, t33, a0, a1, a2, a3, *(const uint32_t*)&sX[24u + g_id][k_sub], *(const uint32_t*)&sX[24u + g_id][k_sub + 8u]);
        }

        d00 = fmaf(t00, sc0, d00); d01 = fmaf(t01, sc0, d01); d02 = fmaf(t02, sc1, d02); d03 = fmaf(t03, sc1, d03);
        d10 = fmaf(t10, sc0, d10); d11 = fmaf(t11, sc0, d11); d12 = fmaf(t12, sc1, d12); d13 = fmaf(t13, sc1, d13);
        d20 = fmaf(t20, sc0, d20); d21 = fmaf(t21, sc0, d21); d22 = fmaf(t22, sc1, d22); d23 = fmaf(t23, sc1, d23);
        d30 = fmaf(t30, sc0, d30); d31 = fmaf(t31, sc0, d31); d32 = fmaf(t32, sc1, d32); d33 = fmaf(t33, sc1, d33);
        __syncthreads();
    }

#define M5_FP8_ST_UNIFIED(NT, V0, V1, V2, V3) do { \
        const uint32_t os0 = s_base + (NT) * 8u + t * 2u; \
        const uint32_t os1 = os0 + 1u; \
        if (m0 < p.M) { \
            if (os0 < p.S) m5_gemm_store_elem(p.y_addr, p.extra_addr, p.out_mode, (uint64_t)os0 * p.M + m0, V0); \
            if (os1 < p.S) m5_gemm_store_elem(p.y_addr, p.extra_addr, p.out_mode, (uint64_t)os1 * p.M + m0, V1); \
        } \
        if (m1 < p.M) { \
            if (os0 < p.S) m5_gemm_store_elem(p.y_addr, p.extra_addr, p.out_mode, (uint64_t)os0 * p.M + m1, V2); \
            if (os1 < p.S) m5_gemm_store_elem(p.y_addr, p.extra_addr, p.out_mode, (uint64_t)os1 * p.M + m1, V3); \
        } \
    } while (0)
    M5_FP8_ST_UNIFIED(0u, d00, d01, d02, d03);
    M5_FP8_ST_UNIFIED(1u, d10, d11, d12, d13);
    M5_FP8_ST_UNIFIED(2u, d20, d21, d22, d23);
    M5_FP8_ST_UNIFIED(3u, d30, d31, d32, d33);
#undef M5_FP8_ST_UNIFIED
}

// ============================================================================
// 20. Grouped MoE Prefill Tile Builder (512 experts, top_k=10, TILE_T=8)
//     Grid: (1, 1, 1), Block: (256, 1, 1)
// ============================================================================
struct M5MoeGroupArgs {
    uint64_t idx_addr;         // U32 [S * 10]
    uint64_t tile_expert_addr; // U32 [max_tiles]
    uint64_t tile_count_addr;  // U32 [max_tiles]
    uint64_t tile_sk_addr;     // U32 [max_tiles * 8] (encoded as (s << 4) | k_slot)
    uint64_t num_tiles_addr;   // U32 [1]
    uint32_t total_pairs;      // S * 10 (<= 1280 for S=128)
    uint32_t max_tiles;        // 640
};

extern "C" __global__ __launch_bounds__(256)
void m5_moe_group(M5MoeGroupArgs p) {
    __shared__ uint32_t s_cnt[512];
    __shared__ uint32_t s_tile_base[512];
    __shared__ uint32_t s_cursor[512];

    const uint32_t tid = threadIdx.x;
    s_cnt[tid] = 0u;
    s_cnt[tid + 256u] = 0u;
    s_cursor[tid] = 0u;
    s_cursor[tid + 256u] = 0u;
    __syncthreads();

    const uint32_t* idx = (const uint32_t*)(uintptr_t)p.idx_addr;
    for (uint32_t i = tid; i < p.total_pairs; i += 256u) {
        const uint32_t e = idx[i];
        if (e < 512u) atomicAdd(&s_cnt[e], 1u);
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t* t_exp = (uint32_t*)(uintptr_t)p.tile_expert_addr;
        uint32_t* t_cnt = (uint32_t*)(uintptr_t)p.tile_count_addr;
        uint32_t total_tiles = 0u;
        for (uint32_t e = 0u; e < 512u; ++e) {
            s_tile_base[e] = total_tiles;
            uint32_t rem = s_cnt[e];
            while (rem > 0u) {
                const uint32_t take = (rem > 8u) ? 8u : rem;
                if (total_tiles < p.max_tiles) {
                    t_exp[total_tiles] = e;
                    t_cnt[total_tiles] = take;
                }
                total_tiles += 1u;
                rem -= take;
            }
        }
        ((uint32_t*)(uintptr_t)p.num_tiles_addr)[0] = (total_tiles < p.max_tiles) ? total_tiles : p.max_tiles;
    }
    __syncthreads();

    uint32_t* t_sk = (uint32_t*)(uintptr_t)p.tile_sk_addr;
    for (uint32_t i = tid; i < p.total_pairs; i += 256u) {
        const uint32_t e = idx[i];
        if (e < 512u) {
            const uint32_t pos = atomicAdd(&s_cursor[e], 1u);
            const uint32_t tile = s_tile_base[e] + (pos >> 3u);
            const uint32_t slot = pos & 7u;
            if (tile < p.max_tiles) {
                const uint32_t s = i / 10u;
                const uint32_t k = i - s * 10u;
                t_sk[tile * 8u + slot] = (s << 4u) | k;
            }
        }
    }
}

// ============================================================================
// 21. Grouped MXFP4 MoE W1 + SquaredReLU(clamp=16) for Prefill (TILE_T = 8!)
//     Loads each MXFP4 w1 row ONCE and reuses across all cnt (1..8) tokens in the tile!
//     Grid: (ceil(4096 / 4), max_tiles, 1), Block: (128, 1, 1)
// ============================================================================
struct M5MoeW1GroupedArgs {
    uint64_t x_addr;           // BF16 [S, 768]
    uint64_t table_addr;       // M5ExpertTierEntry[512]
    uint64_t tile_expert_addr; // U32 [max_tiles]
    uint64_t tile_count_addr;  // U32 [max_tiles]
    uint64_t tile_sk_addr;     // U32 [max_tiles * 8]
    uint64_t num_tiles_addr;   // U32 [1]
    uint64_t out_addr;         // BF16 [S, 10, 4096]
    uint32_t H;                // 4096
    uint32_t K;                // 768
};

extern "C" __global__ __launch_bounds__(128)
void m5_mxfp4_moe_w1_grouped(M5MoeW1GroupedArgs p) {
    const uint32_t tile = blockIdx.y;
    const uint32_t num_tiles = ((const uint32_t*)(uintptr_t)p.num_tiles_addr)[0];
    if (tile >= num_tiles) return;

    const uint32_t sg = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + sg;
    if (row >= p.H) return;

    const uint32_t eid = ((const uint32_t*)(uintptr_t)p.tile_expert_addr)[tile];
    if (eid >= 512u) return;
    const uint32_t cnt = ((const uint32_t*)(uintptr_t)p.tile_count_addr)[tile];
    const uint32_t* sk_tile = (const uint32_t*)(uintptr_t)p.tile_sk_addr + (uint64_t)tile * 8u;
    const M5ExpertTierEntry ent = ((const M5ExpertTierEntry*)(uintptr_t)p.table_addr)[eid];

    const uint32_t n_blk = p.K >> 5u; // 24
    const uint32_t v4_x_row = p.K >> 3u; // 96
    const uint4* x_all = (const uint4*)(uintptr_t)p.x_addr;

    // Load MXFP4 w1 block + UE8M0 scale ONCE per lane and reuse across all cnt tokens!
    uint4 w = make_uint4(0u, 0u, 0u, 0u);
    float sc = 0.0f;
    if (lane < n_blk) {
        const uint4* w_v4 = (const uint4*)(uintptr_t)(ent.base_va + M5_OFF_W1) + (uint64_t)row * n_blk + lane;
        const uint8_t* sc_buf = (const uint8_t*)(uintptr_t)(ent.base_va + M5_OFF_W1S) + (uint64_t)row * n_blk;
        w = __ldg(w_v4);
        sc = ue8m0_to_f32(__ldg(&sc_buf[lane]));
    }

    uint16_t* out_all = (uint16_t*)(uintptr_t)p.out_addr;
    for (uint32_t t = 0u; t < cnt; ++t) {
        const uint32_t sk = sk_tile[t];
        const uint32_t s = sk >> 4u;
        const uint32_t k_slot = sk & 15u;
        float acc = 0.0f;
        if (lane < n_blk) {
            const uint4* xp = x_all + (uint64_t)s * v4_x_row + (uint64_t)lane * 4u;
            float dot = dot8_bf16_e2m1(xp[0], w.x);
            dot += dot8_bf16_e2m1(xp[1], w.y);
            dot += dot8_bf16_e2m1(xp[2], w.z);
            dot += dot8_bf16_e2m1(xp[3], w.w);
            acc = dot * sc;
        }
        acc = warp_sum(acc);
        if (lane == 0u) {
            out_all[((uint64_t)s * 10u + k_slot) * p.H + row] = f32_to_bf16(squared_relu_clamp16(acc));
        }
    }
}

// ============================================================================
// 22. Grouped MXFP4 MoE W2 for Prefill (TILE_T = 8!)
//     Loads each MXFP4 w2 row ONCE and accumulates all cnt (1..8) tokens in registers!
//     Grid: (ceil(768 / 4), max_tiles, 1), Block: (128, 1, 1)
// ============================================================================
struct M5MoeW2GroupedArgs {
    uint64_t mid_addr;         // BF16 [S, 10, 4096]
    uint64_t table_addr;       // M5ExpertTierEntry[512]
    uint64_t tile_expert_addr; // U32 [max_tiles]
    uint64_t tile_count_addr;  // U32 [max_tiles]
    uint64_t tile_sk_addr;     // U32 [max_tiles * 8]
    uint64_t num_tiles_addr;   // U32 [1]
    uint64_t out_addr;         // BF16 [S, 10, 768]
    uint32_t M;                // 768
    uint32_t K;                // 4096
};

extern "C" __global__ __launch_bounds__(128)
void m5_mxfp4_moe_w2_grouped(M5MoeW2GroupedArgs p) {
    const uint32_t tile = blockIdx.y;
    const uint32_t num_tiles = ((const uint32_t*)(uintptr_t)p.num_tiles_addr)[0];
    if (tile >= num_tiles) return;

    const uint32_t sg = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + sg;
    if (row >= p.M) return;

    const uint32_t eid = ((const uint32_t*)(uintptr_t)p.tile_expert_addr)[tile];
    if (eid >= 512u) return;
    const uint32_t cnt = ((const uint32_t*)(uintptr_t)p.tile_count_addr)[tile];
    const uint32_t* sk_tile = (const uint32_t*)(uintptr_t)p.tile_sk_addr + (uint64_t)tile * 8u;
    const M5ExpertTierEntry ent = ((const M5ExpertTierEntry*)(uintptr_t)p.table_addr)[eid];

    const uint32_t n_blk = p.K >> 5u;    // 128
    const uint32_t v4_mid_row = p.K >> 3u; // 512
    const uint4* mid_all = (const uint4*)(uintptr_t)p.mid_addr;
    const uint4* w_v4 = (const uint4*)(uintptr_t)(ent.base_va + M5_OFF_W2) + (uint64_t)row * n_blk;
    const uint8_t* sc_buf = (const uint8_t*)(uintptr_t)(ent.base_va + M5_OFF_W2S) + (uint64_t)row * n_blk;

    // Pre-decode tile's (s*10 + k) indices into registers (cnt <= 8)
    const uint32_t sk0 = (cnt > 0u) ? ((sk_tile[0] >> 4u) * 10u + (sk_tile[0] & 15u)) : 0u;
    const uint32_t sk1 = (cnt > 1u) ? ((sk_tile[1] >> 4u) * 10u + (sk_tile[1] & 15u)) : 0u;
    const uint32_t sk2 = (cnt > 2u) ? ((sk_tile[2] >> 4u) * 10u + (sk_tile[2] & 15u)) : 0u;
    const uint32_t sk3 = (cnt > 3u) ? ((sk_tile[3] >> 4u) * 10u + (sk_tile[3] & 15u)) : 0u;
    const uint32_t sk4 = (cnt > 4u) ? ((sk_tile[4] >> 4u) * 10u + (sk_tile[4] & 15u)) : 0u;
    const uint32_t sk5 = (cnt > 5u) ? ((sk_tile[5] >> 4u) * 10u + (sk_tile[5] & 15u)) : 0u;
    const uint32_t sk6 = (cnt > 6u) ? ((sk_tile[6] >> 4u) * 10u + (sk_tile[6] & 15u)) : 0u;
    const uint32_t sk7 = (cnt > 7u) ? ((sk_tile[7] >> 4u) * 10u + (sk_tile[7] & 15u)) : 0u;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    for (uint32_t blk = lane; blk < n_blk; blk += 32u) {
        // Load w2 ONCE and reuse across all cnt tokens!
        const uint4 w = __ldg(&w_v4[blk]);
        const float sc = ue8m0_to_f32(__ldg(&sc_buf[blk]));
        const uint64_t bo = (uint64_t)blk * 4u;

#define M5_W2_ACC(IDX, SK, ACC) do { \
            if (cnt > (IDX)) { \
                const uint4* xm = mid_all + (uint64_t)(SK) * v4_mid_row + bo; \
                float d = dot8_bf16_e2m1(xm[0], w.x); \
                d += dot8_bf16_e2m1(xm[1], w.y); \
                d += dot8_bf16_e2m1(xm[2], w.z); \
                d += dot8_bf16_e2m1(xm[3], w.w); \
                (ACC) = fmaf(d, sc, (ACC)); \
            } \
        } while (0)
        M5_W2_ACC(0u, sk0, a0);
        M5_W2_ACC(1u, sk1, a1);
        M5_W2_ACC(2u, sk2, a2);
        M5_W2_ACC(3u, sk3, a3);
        M5_W2_ACC(4u, sk4, a4);
        M5_W2_ACC(5u, sk5, a5);
        M5_W2_ACC(6u, sk6, a6);
        M5_W2_ACC(7u, sk7, a7);
#undef M5_W2_ACC
    }

    // Store exact FP32 per-route W2 output (zero intermediate BF16 double-rounding!)
    float* out_all = (float*)(uintptr_t)p.out_addr;
#define M5_W2_ST(IDX, SK, ACC) do { \
        if (cnt > (IDX)) { \
            const float v = warp_sum(ACC); \
            if (lane == 0u) out_all[(uint64_t)(SK) * p.M + row] = v; \
        } \
    } while (0)
    M5_W2_ST(0u, sk0, a0);
    M5_W2_ST(1u, sk1, a1);
    M5_W2_ST(2u, sk2, a2);
    M5_W2_ST(3u, sk3, a3);
    M5_W2_ST(4u, sk4, a4);
    M5_W2_ST(5u, sk5, a5);
    M5_W2_ST(6u, sk6, a6);
    M5_W2_ST(7u, sk7, a7);
#undef M5_W2_ST
}

// ============================================================================
// 23. Weighted Combine across top_k=10 grouped MoE FP32 outputs -> lat_out F32 [S, 768]
//     Grid: (ceil(768 / 256), S, 1), Block: (256, 1, 1)
// ============================================================================
struct M5MoeCombineArgs {
    uint64_t moe_out_addr; // F32 [S, 10, 768]
    uint64_t idx_addr;     // U32 [S, 10] (skip any invalid eid >= 512)
    uint64_t rw_addr;      // F32 [S, 10]
    uint64_t out_addr;     // F32 [S, 768]
    uint32_t M;            // 768
    uint32_t top_k;        // 10
};

extern "C" __global__ __launch_bounds__(256)
void m5_moe_combine_s(M5MoeCombineArgs p) {
    const uint32_t row = blockIdx.x * 256u + threadIdx.x;
    const uint32_t s = blockIdx.y;
    if (row >= p.M) return;

    const float* moe_s = (const float*)(uintptr_t)p.moe_out_addr + (uint64_t)s * p.top_k * p.M;
    const uint32_t* idx_s = (const uint32_t*)(uintptr_t)p.idx_addr + (uint64_t)s * p.top_k;
    const float* rw_s = (const float*)(uintptr_t)p.rw_addr + (uint64_t)s * p.top_k;
    float acc = 0.0f;
    for (uint32_t k = 0u; k < p.top_k; ++k) {
        if (idx_s[k] >= 512u) continue;
        acc = fmaf(moe_s[(uint64_t)k * p.M + row], rw_s[k], acc);
    }
    ((float*)(uintptr_t)p.out_addr)[(uint64_t)s * p.M + row] = acc;
}
