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

// OCP FP4 E2M1 nibble -> exact BF16 u16 (zero rounding)
static __device__ __forceinline__ uint32_t e2m1_to_bf16_u16(uint32_t nib) {
    const uint32_t mag = nib & 7u;
    const uint32_t bits = (mag >= 2u) ? ((mag + 0xfcu) << 6u) : (mag ? 0x3f00u : 0u);
    return bits | ((nib & 8u) << 12u);
}

// One MXFP4 byte (low nibble = even elem, high nibble = odd elem) -> bit-exact packed bf16x2
static __device__ __forceinline__ uint32_t e2m1x2_to_bf16x2(uint32_t b) {
    return e2m1_to_bf16_u16(b & 0xfu) | (e2m1_to_bf16_u16((b >> 4u) & 0xfu) << 16u);
}

// OCP FP8 E4M3FN byte -> bit-exact IEEE-754 float32 (branchless, zero LUT memory)
static __device__ __forceinline__ float fp8_e4m3_to_f32(uint32_t b) {
    const uint32_t sign = (b & 0x80u) << 24u;
    const uint32_t exp = (b >> 3u) & 0xfu;
    const uint32_t mant = b & 7u;
    const uint32_t norm_bits = ((exp + 120u) << 23u) | (mant << 20u);
    const uint32_t sub_bits = __float_as_uint((float)mant * 0.001953125f);
    return __uint_as_float(sign | (exp ? norm_bits : sub_bits));
}

// Two OCP FP8 E4M3FN bytes packed in low 16 bits -> bit-exact packed bf16x2 (zero rounding!)
static __device__ __forceinline__ uint32_t fp8x2_to_bf16x2(uint32_t packed16) {
    const uint32_t b0 = __float_as_uint(fp8_e4m3_to_f32(packed16 & 0xffu)) >> 16u;
    const uint32_t b1 = __float_as_uint(fp8_e4m3_to_f32((packed16 >> 8u) & 0xffu)) & 0xffff0000u;
    return b0 | b1;
}

static __device__ __forceinline__ float dot8_bf16u4_fp8u64(uint4 x_bf16, uint32_t w0, uint32_t w1) {
    float acc = 0.0f;
    acc = fmaf(__uint_as_float((x_bf16.x & 0xffffu) << 16u), fp8_e4m3_to_f32(w0 & 0xffu), acc);
    acc = fmaf(__uint_as_float(x_bf16.x & 0xffff0000u),      fp8_e4m3_to_f32((w0 >> 8u) & 0xffu), acc);
    acc = fmaf(__uint_as_float((x_bf16.y & 0xffffu) << 16u), fp8_e4m3_to_f32((w0 >> 16u) & 0xffu), acc);
    acc = fmaf(__uint_as_float(x_bf16.y & 0xffff0000u),      fp8_e4m3_to_f32((w0 >> 24u) & 0xffu), acc);
    acc = fmaf(__uint_as_float((x_bf16.z & 0xffffu) << 16u), fp8_e4m3_to_f32(w1 & 0xffu), acc);
    acc = fmaf(__uint_as_float(x_bf16.z & 0xffff0000u),      fp8_e4m3_to_f32((w1 >> 8u) & 0xffu), acc);
    acc = fmaf(__uint_as_float((x_bf16.w & 0xffffu) << 16u), fp8_e4m3_to_f32((w1 >> 16u) & 0xffu), acc);
    acc = fmaf(__uint_as_float(x_bf16.w & 0xffff0000u),      fp8_e4m3_to_f32((w1 >> 24u) & 0xffu), acc);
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
        const uint16_t* nw2 = dual ? (const uint16_t*)(uintptr_t)p.norm2_w_addr : nullptr;
        uint16_t* o2 = dual ? ((uint16_t*)(uintptr_t)p.out2_addr + (uint64_t)s * dim) : nullptr;
        for (uint32_t i = tid; i < dim; i += 256u) {
            float v1 = (st_f32 != nullptr) ? st_f32[i] : bf16_to_f32(st[i]);
            if (add_f32 != nullptr) v1 += add_f32[i];
            const float vn = v1 * inv1;
            o1[i] = f32_to_bf16(vn * bf16_to_f32(nw1[i]));
            if (dual) {
                o2[i] = f32_to_bf16(vn * bf16_to_f32(nw2[i]));
            }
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
// 7B. Fused Causal Conv1d + SiLU + Gated DeltaProduct H3 for S == 1 Decode (0-ULP exact!)
//     Eliminates 96 m5_gdp_conv launches + 32 barriers + 1.08 MiB conv DRAM traffic/token!
//     Grid: (24, 1, 1), Block: (512, 1, 1)
// ============================================================================
struct M5GdpConvDeltaS1Args {
    uint64_t q_in_addr;      // BF16 [24, 128] (raw wq output)
    uint64_t k_in_addr;      // BF16 [24, 3, 128] (raw wk output)
    uint64_t v_in_addr;      // BF16 [24, 3, 64] (raw wv output)
    uint64_t q_conv_st_addr; // F32  [3072, 3] (in-place)
    uint64_t k_conv_st_addr; // F32  [9216, 3] (in-place)
    uint64_t v_conv_st_addr; // F32  [4608, 3] (in-place)
    uint64_t q_conv_w_addr;  // BF16 [3072, 4]
    uint64_t k_conv_w_addr;  // BF16 [9216, 4]
    uint64_t v_conv_w_addr;  // BF16 [4608, 4]
    uint64_t beta_addr;      // F32  [24, 3]
    uint64_t decay_addr;     // F32  [24]
    uint64_t neg_exp_a_addr; // F32  [24]
    uint64_t dt_bias_addr;   // F32  [24]
    uint64_t z_addr;         // BF16 [24, 64]
    uint64_t o_norm_addr;    // BF16 [24, 64]
    uint64_t state_addr;     // F32  [24, 64, 128] (in-place)
    uint64_t out_addr;       // BF16 [24, 64]
    float norm_eps;
    uint32_t _pad0;
};

static __device__ __forceinline__ float gdp_conv_step_s1(
    uint16_t x_bf16, float* st, const uint16_t* w
) {
    const float x = bf16_to_f32(x_bf16);
    const float h0 = st[0];
    const float h1 = st[1];
    const float h2 = st[2];
    const float conv = fmaf(bf16_to_f32(w[3]), x,
                       fmaf(bf16_to_f32(w[2]), h2,
                       fmaf(bf16_to_f32(w[1]), h1, bf16_to_f32(w[0]) * h0)));
    st[0] = h1;
    st[1] = h2;
    st[2] = x;
    return bf16_to_f32(f32_to_bf16(silu_f32(conv)));
}

extern "C" __global__ __launch_bounds__(512)
void m5_gdp_conv_delta_h3_s1(M5GdpConvDeltaS1Args p) {
    __shared__ float s_vec[128];
    __shared__ float s_part[8][64];
    __shared__ float s_v[64];
    __shared__ float s_red[4];

    const uint32_t h = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t j = tid & 63u;
    const uint32_t chunk = tid >> 6u;
    const uint32_t d_base = chunk * 16u;

    float* st_row = (float*)(uintptr_t)p.state_addr + ((uint64_t)h * 64u + j) * 128u + d_base;
    float s0  = st_row[0],  s1  = st_row[1],  s2  = st_row[2],  s3  = st_row[3];
    float s4  = st_row[4],  s5  = st_row[5],  s6  = st_row[6],  s7  = st_row[7];
    float s8  = st_row[8],  s9  = st_row[9],  s10 = st_row[10], s11 = st_row[11];
    float s12 = st_row[12], s13 = st_row[13], s14 = st_row[14], s15 = st_row[15];

    const float neg_exp_a = ((const float*)(uintptr_t)p.neg_exp_a_addr)[h];
    const float dt_b = ((const float*)(uintptr_t)p.dt_bias_addr)[h];
    const float o_nw = (chunk == 0u) ? bf16_to_f32(((const uint16_t*)(uintptr_t)p.o_norm_addr)[(uint64_t)h * 64u + j]) : 0.0f;

    const float g_raw = ((const float*)(uintptr_t)p.decay_addr)[h];
    const float decay = expf(neg_exp_a * softplus_f32(g_raw + dt_b));
    s0  *= decay; s1  *= decay; s2  *= decay; s3  *= decay;
    s4  *= decay; s5  *= decay; s6  *= decay; s7  *= decay;
    s8  *= decay; s9  *= decay; s10 *= decay; s11 *= decay;
    s12 *= decay; s13 *= decay; s14 *= decay; s15 *= decay;

    const uint16_t* k_in = (const uint16_t*)(uintptr_t)p.k_in_addr;
    const uint16_t* v_in = (const uint16_t*)(uintptr_t)p.v_in_addr;
    float* k_cst = (float*)(uintptr_t)p.k_conv_st_addr;
    float* v_cst = (float*)(uintptr_t)p.v_conv_st_addr;
    const uint16_t* k_cw = (const uint16_t*)(uintptr_t)p.k_conv_w_addr;
    const uint16_t* v_cw = (const uint16_t*)(uintptr_t)p.v_conv_w_addr;
    const float* beta_all = (const float*)(uintptr_t)p.beta_addr;

    for (uint32_t r = 0u; r < 3u; ++r) {
        if (tid < 128u) {
            const uint32_t kc = (h * 3u + r) * 128u + tid;
            const float kv = gdp_conv_step_s1(k_in[kc], k_cst + (uint64_t)kc * 3u, k_cw + (uint64_t)kc * 4u);
            s_vec[tid] = kv;
            const float ws = warp_sum(kv * kv);
            if ((tid & 31u) == 0u) s_red[tid >> 5u] = ws;
        }
        if (tid < 64u) {
            const uint32_t vc = (h * 3u + r) * 64u + tid;
            s_v[tid] = gdp_conv_step_s1(v_in[vc], v_cst + (uint64_t)vc * 3u, v_cw + (uint64_t)vc * 4u);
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
        const float beta = 1.0f / (1.0f + expf(-beta_all[h * 3u + r]));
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

    // Query conv + L2-norm
    constexpr float INV_SQRT_128 = 0.08838834764831845f;
    if (tid < 128u) {
        const uint32_t qc = h * 128u + tid;
        const float qv = gdp_conv_step_s1(
            ((const uint16_t*)(uintptr_t)p.q_in_addr)[qc],
            (float*)(uintptr_t)p.q_conv_st_addr + (uint64_t)qc * 3u,
            (const uint16_t*)(uintptr_t)p.q_conv_w_addr + (uint64_t)qc * 4u
        );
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

    if (chunk == 0u) {
        const float y = (s_part[0][j] + s_part[1][j]) + (s_part[2][j] + s_part[3][j])
                      + (s_part[4][j] + s_part[5][j]) + (s_part[6][j] + s_part[7][j]);
        const float yg = y * silu_f32(bf16_to_f32(((const uint16_t*)(uintptr_t)p.z_addr)[(uint64_t)h * 64u + j]));
        s_v[j] = yg;
        const float ws = warp_sum(yg * yg);
        if ((j & 31u) == 0u) s_red[j >> 5u] = ws;
    }
    __syncthreads();

    if (chunk == 0u) {
        const float inv_rms = rsqrtf((s_red[0] + s_red[1]) * (1.0f / 64.0f) + p.norm_eps);
        ((uint16_t*)(uintptr_t)p.out_addr)[(uint64_t)h * 64u + j] = f32_to_bf16(s_v[j] * inv_rms * o_nw);
    }

    st_row[0]  = s0;  st_row[1]  = s1;  st_row[2]  = s2;  st_row[3]  = s3;
    st_row[4]  = s4;  st_row[5]  = s5;  st_row[6]  = s6;  st_row[7]  = s7;
    st_row[8]  = s8;  st_row[9]  = s9;  st_row[10] = s10; st_row[11] = s11;
    st_row[12] = s12; st_row[13] = s13; st_row[14] = s14; st_row[15] = s15;
}

// ============================================================================
// 7C. 96-Block Split GDP Delta H3 for Prefill (4x more SMs active on RTX 5090!)
//     Writes gated F32 [S, 24, 64] to out_addr; followed by m5_gdp_onorm!
//     Grid: (24, 4, 1), Block: (128, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(128)
void m5_gdp_delta_h3_split(M5GdpDeltaH3Args p) {
    __shared__ float s_vec[128];
    __shared__ float s_part[8][16];
    __shared__ float s_v[16];
    __shared__ float s_red[4];

    const uint32_t h = blockIdx.x;
    const uint32_t qtr = blockIdx.y; // 0..3 -> 16 v-rows per quarter!
    const uint32_t tid = threadIdx.x;
    const uint32_t jl = tid & 15u;   // 0..15
    const uint32_t j = qtr * 16u + jl;
    const uint32_t chunk = tid >> 4u; // 0..7
    const uint32_t d_base = chunk * 16u;

    float* st_row = (float*)(uintptr_t)p.state_addr + ((uint64_t)h * 64u + j) * 128u + d_base;
    float s0  = st_row[0],  s1  = st_row[1],  s2  = st_row[2],  s3  = st_row[3];
    float s4  = st_row[4],  s5  = st_row[5],  s6  = st_row[6],  s7  = st_row[7];
    float s8  = st_row[8],  s9  = st_row[9],  s10 = st_row[10], s11 = st_row[11];
    float s12 = st_row[12], s13 = st_row[13], s14 = st_row[14], s15 = st_row[15];

    const float neg_exp_a = ((const float*)(uintptr_t)p.neg_exp_a_addr)[h];
    const float dt_b = ((const float*)(uintptr_t)p.dt_bias_addr)[h];
    const uint16_t* q_all = (const uint16_t*)(uintptr_t)p.q_addr;
    const uint16_t* k_all = (const uint16_t*)(uintptr_t)p.k_addr;
    const uint16_t* v_all = (const uint16_t*)(uintptr_t)p.v_addr;
    const float* beta_all = (const float*)(uintptr_t)p.beta_addr;
    const float* decay_all = (const float*)(uintptr_t)p.decay_addr;
    const uint16_t* z_all = (const uint16_t*)(uintptr_t)p.z_addr;
    float* out_f32 = (float*)(uintptr_t)p.out_addr;

    constexpr float INV_SQRT_128 = 0.08838834764831845f;

    for (uint32_t tok = 0u; tok < p.S; ++tok) {
        const float g_raw = decay_all[(uint64_t)tok * 24u + h];
        const float decay = expf(neg_exp_a * softplus_f32(g_raw + dt_b));
        s0  *= decay; s1  *= decay; s2  *= decay; s3  *= decay;
        s4  *= decay; s5  *= decay; s6  *= decay; s7  *= decay;
        s8  *= decay; s9  *= decay; s10 *= decay; s11 *= decay;
        s12 *= decay; s13 *= decay; s14 *= decay; s15 *= decay;

        for (uint32_t r = 0u; r < 3u; ++r) {
            const uint64_t k_off = (((uint64_t)tok * 24u + h) * 3u + r) * 128u + tid;
            const float kv = bf16_to_f32(k_all[k_off]);
            s_vec[tid] = kv;
            const float ws = warp_sum(kv * kv);
            if ((tid & 31u) == 0u) s_red[tid >> 5u] = ws;
            if (tid < 16u) {
                const uint64_t v_off = (((uint64_t)tok * 24u + h) * 3u + r) * 64u + qtr * 16u + tid;
                s_v[tid] = bf16_to_f32(v_all[v_off]);
            }
            __syncthreads();

            const float inv_n = rsqrtf(s_red[0] + s_red[1] + s_red[2] + s_red[3] + 1e-6f);
            s_vec[tid] *= inv_n;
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
            s_part[chunk][jl] = part;
            __syncthreads();

            const float pred = (s_part[0][jl] + s_part[1][jl]) + (s_part[2][jl] + s_part[3][jl])
                             + (s_part[4][jl] + s_part[5][jl]) + (s_part[6][jl] + s_part[7][jl]);
            const float beta = 1.0f / (1.0f + expf(-beta_all[((uint64_t)tok * 24u + h) * 3u + r]));
            const float delta = beta * (s_v[jl] - pred);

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

        const uint64_t q_off = ((uint64_t)tok * 24u + h) * 128u + tid;
        const float qv = bf16_to_f32(q_all[q_off]);
        s_vec[tid] = qv;
        const float ws = warp_sum(qv * qv);
        if ((tid & 31u) == 0u) s_red[tid >> 5u] = ws;
        __syncthreads();

        const float inv_n = rsqrtf(s_red[0] + s_red[1] + s_red[2] + s_red[3] + 1e-6f) * INV_SQRT_128;
        s_vec[tid] *= inv_n;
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
        s_part[chunk][jl] = qpart;
        __syncthreads();

        if (chunk == 0u) {
            const float y = (s_part[0][jl] + s_part[1][jl]) + (s_part[2][jl] + s_part[3][jl])
                          + (s_part[4][jl] + s_part[5][jl]) + (s_part[6][jl] + s_part[7][jl]);
            const uint64_t zo = ((uint64_t)tok * 24u + h) * 64u + j;
            out_f32[zo] = y * silu_f32(bf16_to_f32(z_all[zo]));
        }
        __syncthreads();
    }

    st_row[0]  = s0;  st_row[1]  = s1;  st_row[2]  = s2;  st_row[3]  = s3;
    st_row[4]  = s4;  st_row[5]  = s5;  st_row[6]  = s6;  st_row[7]  = s7;
    st_row[8]  = s8;  st_row[9]  = s9;  st_row[10] = s10; st_row[11] = s11;
    st_row[12] = s12; st_row[13] = s13; st_row[14] = s14; st_row[15] = s15;
}

// ============================================================================
// 7D. Per-Head RMSNorm + o_norm after m5_gdp_delta_h3_split (Grid: (S, 24, 1), Block: (64, 1, 1))
// ============================================================================
struct M5GdpOnormArgs {
    uint64_t in_f32_addr;  // F32  [S, 24, 64]
    uint64_t o_norm_addr;  // BF16 [24, 64]
    uint64_t out_bf16_addr;// BF16 [S, 24, 64]
    float norm_eps;
    uint32_t _pad0;
};

extern "C" __global__ __launch_bounds__(64)
void m5_gdp_onorm(M5GdpOnormArgs p) {
    __shared__ float s_red[2];
    const uint32_t tok = blockIdx.x;
    const uint32_t h = blockIdx.y;
    const uint32_t j = threadIdx.x;
    const uint64_t off = ((uint64_t)tok * 24u + h) * 64u + j;
    const float yg = ((const float*)(uintptr_t)p.in_f32_addr)[off];
    const float ws = warp_sum(yg * yg);
    if ((j & 31u) == 0u) s_red[j >> 5u] = ws;
    __syncthreads();
    const float inv_rms = rsqrtf((s_red[0] + s_red[1]) * (1.0f / 64.0f) + p.norm_eps);
    const float nw = bf16_to_f32(((const uint16_t*)(uintptr_t)p.o_norm_addr)[(uint64_t)h * 64u + j]);
    ((uint16_t*)(uintptr_t)p.out_bf16_addr)[off] = f32_to_bf16(yg * inv_rms * nw);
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
    // Supports both S==1 and S==2 hybrid decode!
    if (p.hyb_lat_src_addr != 0ull && p.hyb_lat_dst_addr != 0ull) {
        const uint32_t n_u32 = p.lat_dim >> 1u;
        const uint32_t* src_u32 = (const uint32_t*)(uintptr_t)p.hyb_lat_src_addr + (uint64_t)s * n_u32;
        uint32_t* dst_u32 = (uint32_t*)(uintptr_t)p.hyb_lat_dst_addr + (uint64_t)s * n_u32;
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
        uint32_t* hyb_idx = (p.hyb_idx_out_addr != 0ull) ? ((uint32_t*)(uintptr_t)p.hyb_idx_out_addr + (uint64_t)s * K) : nullptr;
        float* hyb_w = (p.hyb_w_out_addr != 0ull) ? ((float*)(uintptr_t)p.hyb_w_out_addr + (uint64_t)s * K) : nullptr;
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
    const uint4* x_v4 = (const uint4*)(uintptr_t)p.x_addr + (uint64_t)batch * (p.K >> 3u);
    const uint4* w_v4 = (const uint4*)(uintptr_t)p.w_addr + (uint64_t)row * v4w_per_row;
    const uint8_t* sc_row = (const uint8_t*)(uintptr_t)p.s_addr + (uint64_t)row * n_blk;

    float acc = 0.0f;
    if (n_blk >= 32u) {
        // 1 full 32-element UE8M0 block per lane per iter -> 2x fewer scale loads & 128-bit x_v4 loads!
        for (uint32_t blk = lane; blk < n_blk; blk += 32u) {
            const uint4 w0 = __ldg(&w_v4[blk * 2u]);
            const uint4 w1 = __ldg(&w_v4[blk * 2u + 1u]);
            const float sc = ue8m0_to_f32(__ldg(&sc_row[blk]));
            const uint4* xp = x_v4 + (uint64_t)blk * 4u;
            float dot = dot8_bf16u4_fp8u64(__ldg(&xp[0]), w0.x, w0.y);
            dot += dot8_bf16u4_fp8u64(__ldg(&xp[1]), w0.z, w0.w);
            dot += dot8_bf16u4_fp8u64(__ldg(&xp[2]), w1.x, w1.y);
            dot += dot8_bf16u4_fp8u64(__ldg(&xp[3]), w1.z, w1.w);
            acc = fmaf(dot, sc, acc);
        }
    } else {
        for (uint32_t vi = lane; vi < v4w_per_row; vi += 32u) {
            const uint4 w = __ldg(&w_v4[vi]);
            const float sc = ue8m0_to_f32(__ldg(&sc_row[vi >> 1u]));
            const uint4* xp = x_v4 + (uint64_t)vi * 2u;
            float dot = dot8_bf16u4_fp8u64(__ldg(&xp[0]), w.x, w.y);
            dot += dot8_bf16u4_fp8u64(__ldg(&xp[1]), w.z, w.w);
            acc = fmaf(dot, sc, acc);
        }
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

// ============================================================================
// 24. Fused Wide Residual Write + Next Sublayer Wide Read & RMSNorm (0-ULP bit-exact!)
//     Eliminates 1 full streams DRAM round-trip + 72 launches + 72 barriers/token!
//     Grid: (S, 1, 1), Block: (256, 1, 1)
// ============================================================================
struct M5WideWriteReadNormArgs {
    uint64_t streams_addr;  // BF16 [S, 3, dim] (in-place updated)
    uint64_t update1_addr;  // BF16 [S, dim]
    uint64_t update2_addr;  // Optional BF16 [S, dim]
    uint64_t norm1_w_addr;  // BF16 [dim]
    uint64_t out1_addr;     // BF16 [S, dim]
    uint64_t norm2_w_addr;  // Optional BF16 [dim] (dual shortcut read)
    uint64_t out2_addr;     // Optional BF16 [S, dim]
    float w0, w1, w2;
    float ret0, ret1, ret2;
    float r1_0, r1_1, r1_2;
    float r2_0, r2_1, r2_2;
    float eps;
    uint32_t dim;
};

extern "C" __global__ __launch_bounds__(256)
void m5_wide_write_read_norm(M5WideWriteReadNormArgs p) {
    __shared__ float s_sum1[8];
    __shared__ float s_sum2[8];

    const uint32_t s = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t dim = p.dim;
    const bool dual = (p.out2_addr != 0ull);

    const uint16_t* u1 = (const uint16_t*)(uintptr_t)p.update1_addr + (uint64_t)s * dim;
    const uint16_t* u2 = (p.update2_addr != 0ull)
        ? ((const uint16_t*)(uintptr_t)p.update2_addr + (uint64_t)s * dim)
        : nullptr;
    uint16_t* st = (uint16_t*)(uintptr_t)p.streams_addr + (uint64_t)s * 3u * dim;
    uint16_t* s0 = st;
    uint16_t* s1 = st + dim;
    uint16_t* s2 = st + 2u * dim;

    float sq1 = 0.0f;
    float sq2 = 0.0f;
    for (uint32_t i = tid; i < dim; i += 256u) {
        float u = bf16_to_f32(u1[i]);
        if (u2 != nullptr) u += bf16_to_f32(u2[i]);
        const uint16_t n0 = f32_to_bf16(fmaf(u, p.w0, bf16_to_f32(s0[i]) * p.ret0));
        const uint16_t n1 = f32_to_bf16(fmaf(u, p.w1, bf16_to_f32(s1[i]) * p.ret1));
        const uint16_t n2 = f32_to_bf16(fmaf(u, p.w2, bf16_to_f32(s2[i]) * p.ret2));
        s0[i] = n0;
        s1[i] = n1;
        s2[i] = n2;
        const float x0 = bf16_to_f32(n0);
        const float x1 = bf16_to_f32(n1);
        const float x2 = bf16_to_f32(n2);
        const float v1 = fmaf(p.r1_2, x2, fmaf(p.r1_1, x1, p.r1_0 * x0));
        sq1 = fmaf(v1, v1, sq1);
        if (dual) {
            const float v2 = fmaf(p.r2_2, x2, fmaf(p.r2_1, x1, p.r2_0 * x0));
            sq2 = fmaf(v2, v2, sq2);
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
    const uint16_t* nw1 = (const uint16_t*)(uintptr_t)p.norm1_w_addr;
    uint16_t* o1 = (uint16_t*)(uintptr_t)p.out1_addr + (uint64_t)s * dim;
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
}

// ============================================================================
// 25. Fused Grouped MoE Combine + Routed RMSNorm (M = 768, top_k = 10 -> BF16 lat_norm)
//     Zero lat_out DRAM round-trip & -28 prefill barriers!
//     Grid: (S, 1, 1), Block: (256, 1, 1)
// ============================================================================
struct M5MoeCombineNormArgs {
    uint64_t moe_out_addr; // F32 [S, 10, 768]
    uint64_t idx_addr;     // U32 [S, 10]
    uint64_t rw_addr;      // F32 [S, 10]
    uint64_t norm_w_addr;  // BF16 [768]
    uint64_t out_addr;     // BF16 [S, 768]
    uint32_t M;            // 768 (3 elems/thread for block 256!)
    uint32_t top_k;        // 10
    float eps;
    uint32_t _pad0;
};

extern "C" __global__ __launch_bounds__(256)
void m5_moe_combine_norm(M5MoeCombineNormArgs p) {
    __shared__ float s_sum[8];

    const uint32_t s = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t M = p.M;

    const float* moe_s = (const float*)(uintptr_t)p.moe_out_addr + (uint64_t)s * p.top_k * M;
    const uint32_t* idx_s = (const uint32_t*)(uintptr_t)p.idx_addr + (uint64_t)s * p.top_k;
    const float* rw_s = (const float*)(uintptr_t)p.rw_addr + (uint64_t)s * p.top_k;
    const uint16_t* nw = (const uint16_t*)(uintptr_t)p.norm_w_addr;
    uint16_t* out = (uint16_t*)(uintptr_t)p.out_addr + (uint64_t)s * M;

    // For M=768, 256 threads hold all 3 elements in registers -> zero second read of moe_s!
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f;
    const uint32_t i0 = tid;
    const uint32_t i1 = tid + 256u;
    const uint32_t i2 = tid + 512u;
    for (uint32_t k = 0u; k < p.top_k; ++k) {
        if (idx_s[k] >= 512u) continue;
        const float w = rw_s[k];
        const float* row_k = moe_s + (uint64_t)k * M;
        if (i0 < M) v0 = fmaf(row_k[i0], w, v0);
        if (i1 < M) v1 = fmaf(row_k[i1], w, v1);
        if (i2 < M) v2 = fmaf(row_k[i2], w, v2);
    }

    float sq = 0.0f;
    if (i0 < M) sq = fmaf(v0, v0, sq);
    if (i1 < M) sq = fmaf(v1, v1, sq);
    if (i2 < M) sq = fmaf(v2, v2, sq);
    sq = warp_sum(sq);
    if (lane == 0u) s_sum[warp] = sq;
    __syncthreads();

    float tot = (tid < 8u) ? s_sum[tid] : 0.0f;
    tot = warp_sum(tot);
    if (tid == 0u) s_sum[0] = rsqrtf(tot / (float)M + p.eps);
    __syncthreads();

    const float inv = s_sum[0];
    if (i0 < M) out[i0] = f32_to_bf16(v0 * inv * bf16_to_f32(nw[i0]));
    if (i1 < M) out[i1] = f32_to_bf16(v1 * inv * bf16_to_f32(nw[i1]));
    if (i2 < M) out[i2] = f32_to_bf16(v2 * inv * bf16_to_f32(nw[i2]));
}

// ============================================================================
// 26. Grouped MoE Prefill Tile Builder (TILE_T = 32, S <= 1024, max_tiles <= 832)
//     Grid: (1, 1, 1), Block: (256, 1, 1)
// ============================================================================
struct M5MoeGroupT32Args {
    uint64_t idx_addr;         // U32 [S * 10]
    uint64_t tile_expert_addr; // U32 [max_tiles]
    uint64_t tile_count_addr;  // U32 [max_tiles]
    uint64_t tile_sk_addr;     // U32 [max_tiles * 32] (encoded as (s << 4) | k_slot)
    uint64_t num_tiles_addr;   // U32 [1]
    uint64_t counts_out_addr;  // Optional U32 [512] histogram output (0 = skip)
    uint32_t total_pairs;      // S * 10 (<= 10240)
    uint32_t max_tiles;        // 832
};

extern "C" __global__ __launch_bounds__(256)
void m5_moe_group_t32(M5MoeGroupT32Args p) {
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

    if (p.counts_out_addr != 0ull) {
        uint32_t* co = (uint32_t*)(uintptr_t)p.counts_out_addr;
        co[tid] = s_cnt[tid];
        co[tid + 256u] = s_cnt[tid + 256u];
    }

    if (tid == 0u) {
        uint32_t* t_exp = (uint32_t*)(uintptr_t)p.tile_expert_addr;
        uint32_t* t_cnt = (uint32_t*)(uintptr_t)p.tile_count_addr;
        uint32_t total_tiles = 0u;
        for (uint32_t e = 0u; e < 512u; ++e) {
            s_tile_base[e] = total_tiles;
            uint32_t rem = s_cnt[e];
            while (rem > 0u) {
                const uint32_t take = (rem > 32u) ? 32u : rem;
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
            const uint32_t tile = s_tile_base[e] + (pos >> 5u);
            const uint32_t slot = pos & 31u;
            if (tile < p.max_tiles) {
                const uint32_t s = i / 10u;
                const uint32_t k = i - s * 10u;
                t_sk[tile * 32u + slot] = (s << 4u) | k;
            }
        }
    }
}

// ============================================================================
// 27. Grouped MXFP4 MoE W1 + SquaredReLU(clamp=16) via BF16 Tensor Cores (TILE_T = 32!)
//     128-byte-coalesced uint4 SMEM load of sW[64][128] (0 PCIe amplification!) + mma.sync.m16n8k16!
//     Requires K % 256 == 0 (K=768 = 3*256).
//     Grid: (ceil(4096 / 64) = 64, launch_tiles, 1), Block: (128, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(128)
void m5_mxfp4_moe_w1_grouped_t32(M5MoeW1GroupedArgs p) {
    __shared__ uint32_t s_tok[32];
    __shared__ uint32_t s_out_idx[32];
    __align__(16) __shared__ uint8_t sW[64][128];
    __align__(8)  __shared__ uint8_t sSc[64][8];
    __align__(16) __shared__ uint16_t sX[32][40];

    const uint32_t tile = blockIdx.y;
    const uint32_t num_tiles = ((const uint32_t*)(uintptr_t)p.num_tiles_addr)[0];
    if (tile >= num_tiles) return;

    const uint32_t eid = ((const uint32_t*)(uintptr_t)p.tile_expert_addr)[tile];
    if (eid >= 512u) return;
    const uint32_t cnt = ((const uint32_t*)(uintptr_t)p.tile_count_addr)[tile];
    const uint32_t tid = threadIdx.x;

    if (tid < 32u) {
        if (tid < cnt) {
            const uint32_t sk = ((const uint32_t*)(uintptr_t)p.tile_sk_addr)[(uint64_t)tile * 32u + tid];
            const uint32_t s = sk >> 4u;
            const uint32_t k = sk & 15u;
            s_tok[tid] = s;
            s_out_idx[tid] = s * 10u + k;
        } else {
            s_tok[tid] = 0u;
            s_out_idx[tid] = 0u;
        }
    }
    __syncthreads();

    const uint32_t sg = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t g_id = lane >> 2u;
    const uint32_t t = lane & 3u;

    const uint32_t m_base = blockIdx.x * 64u;
    const uint32_t m0_l = sg * 16u + g_id;
    const uint32_t m1_l = m0_l + 8u;
    const uint32_t m0 = m_base + m0_l;
    const uint32_t m1 = m_base + m1_l;

    const M5ExpertTierEntry ent = ((const M5ExpertTierEntry*)(uintptr_t)p.table_addr)[eid];
    const uint4* x_v4 = (const uint4*)(uintptr_t)p.x_addr;
    const uint4* w_v4 = (const uint4*)(uintptr_t)(ent.base_va + M5_OFF_W1);
    const uint2* sc_v2 = (const uint2*)(uintptr_t)(ent.base_va + M5_OFF_W1S);

    const uint32_t v4_x_row = p.K >> 3u; // 96
    const uint32_t v4_w_row = p.K >> 5u; // 24 uint4s = 384 B/row
    const uint32_t n_k256 = p.K >> 8u;   // 3

    const uint32_t xr = tid >> 2u;       // 0..31
    const uint32_t xk = tid & 3u;        // 0..3
    const uint32_t row_tok = s_tok[xr];
    const uint32_t r_grp = tid >> 3u;    // 0..15 (16 rows at once, 8 threads = 128 B coalesced/row!)
    const uint32_t lane8 = tid & 7u;     // 0..7

    float d00 = 0.0f, d01 = 0.0f, d02 = 0.0f, d03 = 0.0f;
    float d10 = 0.0f, d11 = 0.0f, d12 = 0.0f, d13 = 0.0f;
    float d20 = 0.0f, d21 = 0.0f, d22 = 0.0f, d23 = 0.0f;
    float d30 = 0.0f, d31 = 0.0f, d32 = 0.0f, d33 = 0.0f;

    for (uint32_t k256 = 0u; k256 < n_k256; ++k256) {
        // 100% 128-byte cacheline coalesced load of 64 rows x 128 B into SMEM!
        #pragma unroll
        for (uint32_t it = 0u; it < 4u; ++it) {
            const uint32_t r = r_grp + it * 16u;
            const uint32_t gm = m_base + r;
            *(uint4*)&sW[r][lane8 * 16u] = (gm < p.H)
                ? __ldg(&w_v4[(uint64_t)gm * v4_w_row + k256 * 8u + lane8])
                : make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid < 64u) {
            const uint32_t gm = m_base + tid;
            *(uint2*)&sSc[tid][0] = (gm < p.H)
                ? __ldg(&sc_v2[(uint64_t)gm * n_k256 + k256])
                : make_uint2(0u, 0u);
        }
        __syncthreads();

        for (uint32_t sub = 0u; sub < 8u; ++sub) {
            const uint32_t k32 = k256 * 8u + sub;
            const uint4 xv = (xr < cnt) ? x_v4[(uint64_t)row_tok * v4_x_row + k32 * 4u + xk] : make_uint4(0u, 0u, 0u, 0u);
            *(uint4*)&sX[xr][xk * 8u] = xv;
            __syncthreads();

            const float sc0 = ue8m0_to_f32(sSc[m0_l][sub]);
            const float sc1 = ue8m0_to_f32(sSc[m1_l][sub]);

            float t00 = 0.0f, t01 = 0.0f, t02 = 0.0f, t03 = 0.0f;
            float t10 = 0.0f, t11 = 0.0f, t12 = 0.0f, t13 = 0.0f;
            float t20 = 0.0f, t21 = 0.0f, t22 = 0.0f, t23 = 0.0f;
            float t30 = 0.0f, t31 = 0.0f, t32 = 0.0f, t33 = 0.0f;

            #pragma unroll
            for (uint32_t ks = 0u; ks < 2u; ++ks) {
                const uint32_t kb = sub * 16u + ks * 8u + t;
                const uint32_t a0 = e2m1x2_to_bf16x2(sW[m0_l][kb]);
                const uint32_t a2 = e2m1x2_to_bf16x2(sW[m0_l][kb + 4u]);
                const uint32_t a1 = e2m1x2_to_bf16x2(sW[m1_l][kb]);
                const uint32_t a3 = e2m1x2_to_bf16x2(sW[m1_l][kb + 4u]);

                const uint32_t k_sub = ks * 16u + t * 2u;
                mma_m16n8k16_bf16(t00, t01, t02, t03, a0, a1, a2, a3, *(const uint32_t*)&sX[0u  + g_id][k_sub], *(const uint32_t*)&sX[0u  + g_id][k_sub + 8u]);
                if (cnt > 8u)  mma_m16n8k16_bf16(t10, t11, t12, t13, a0, a1, a2, a3, *(const uint32_t*)&sX[8u  + g_id][k_sub], *(const uint32_t*)&sX[8u  + g_id][k_sub + 8u]);
                if (cnt > 16u) mma_m16n8k16_bf16(t20, t21, t22, t23, a0, a1, a2, a3, *(const uint32_t*)&sX[16u + g_id][k_sub], *(const uint32_t*)&sX[16u + g_id][k_sub + 8u]);
                if (cnt > 24u) mma_m16n8k16_bf16(t30, t31, t32, t33, a0, a1, a2, a3, *(const uint32_t*)&sX[24u + g_id][k_sub], *(const uint32_t*)&sX[24u + g_id][k_sub + 8u]);
            }

            d00 = fmaf(t00, sc0, d00); d01 = fmaf(t01, sc0, d01); d02 = fmaf(t02, sc1, d02); d03 = fmaf(t03, sc1, d03);
            if (cnt > 8u)  { d10 = fmaf(t10, sc0, d10); d11 = fmaf(t11, sc0, d11); d12 = fmaf(t12, sc1, d12); d13 = fmaf(t13, sc1, d13); }
            if (cnt > 16u) { d20 = fmaf(t20, sc0, d20); d21 = fmaf(t21, sc0, d21); d22 = fmaf(t22, sc1, d22); d23 = fmaf(t23, sc1, d23); }
            if (cnt > 24u) { d30 = fmaf(t30, sc0, d30); d31 = fmaf(t31, sc0, d31); d32 = fmaf(t32, sc1, d32); d33 = fmaf(t33, sc1, d33); }
            __syncthreads();
        }
    }

    uint16_t* out_all = (uint16_t*)(uintptr_t)p.out_addr;
#define M5_W1T32_ST(NT, V0, V1, V2, V3) do { \
        const uint32_t os0 = (NT) * 8u + t * 2u; \
        const uint32_t os1 = os0 + 1u; \
        if (m0 < p.H) { \
            if (os0 < cnt) out_all[(uint64_t)s_out_idx[os0] * p.H + m0] = f32_to_bf16(squared_relu_clamp16(V0)); \
            if (os1 < cnt) out_all[(uint64_t)s_out_idx[os1] * p.H + m0] = f32_to_bf16(squared_relu_clamp16(V1)); \
        } \
        if (m1 < p.H) { \
            if (os0 < cnt) out_all[(uint64_t)s_out_idx[os0] * p.H + m1] = f32_to_bf16(squared_relu_clamp16(V2)); \
            if (os1 < cnt) out_all[(uint64_t)s_out_idx[os1] * p.H + m1] = f32_to_bf16(squared_relu_clamp16(V3)); \
        } \
    } while (0)
    M5_W1T32_ST(0u, d00, d01, d02, d03);
    if (cnt > 8u)  M5_W1T32_ST(1u, d10, d11, d12, d13);
    if (cnt > 16u) M5_W1T32_ST(2u, d20, d21, d22, d23);
    if (cnt > 24u) M5_W1T32_ST(3u, d30, d31, d32, d33);
#undef M5_W1T32_ST
}

// ============================================================================
// 28. Grouped MXFP4 MoE W2 via BF16 Tensor Cores (TILE_M = 32, TILE_T = 32, exact FP32!)
//     2x more blocks (24/tile) + half SMEM (6.7 KiB) + 128-byte coalesced uint4 PCIe loads!
//     Requires K % 256 == 0 (K=4096 = 16*256).
//     Grid: (ceil(768 / 32) = 24, launch_tiles, 1), Block: (64, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(64)
void m5_mxfp4_moe_w2_grouped_t32(M5MoeW2GroupedArgs p) {
    __shared__ uint32_t s_sk[32];
    __align__(16) __shared__ uint8_t sW[32][128];
    __align__(8)  __shared__ uint8_t sSc[32][8];
    __align__(16) __shared__ uint16_t sX[32][40];

    const uint32_t tile = blockIdx.y;
    const uint32_t num_tiles = ((const uint32_t*)(uintptr_t)p.num_tiles_addr)[0];
    if (tile >= num_tiles) return;

    const uint32_t eid = ((const uint32_t*)(uintptr_t)p.tile_expert_addr)[tile];
    if (eid >= 512u) return;
    const uint32_t cnt = ((const uint32_t*)(uintptr_t)p.tile_count_addr)[tile];
    const uint32_t tid = threadIdx.x;

    if (tid < 32u) {
        if (tid < cnt) {
            const uint32_t sk = ((const uint32_t*)(uintptr_t)p.tile_sk_addr)[(uint64_t)tile * 32u + tid];
            s_sk[tid] = (sk >> 4u) * 10u + (sk & 15u);
        } else {
            s_sk[tid] = 0u;
        }
    }
    __syncthreads();

    const uint32_t sg = tid >> 5u; // 0 or 1
    const uint32_t lane = tid & 31u;
    const uint32_t g_id = lane >> 2u;
    const uint32_t t = lane & 3u;

    const uint32_t m_base = blockIdx.x * 32u;
    const uint32_t m0_l = sg * 16u + g_id;
    const uint32_t m1_l = m0_l + 8u;
    const uint32_t m0 = m_base + m0_l;
    const uint32_t m1 = m_base + m1_l;

    const M5ExpertTierEntry ent = ((const M5ExpertTierEntry*)(uintptr_t)p.table_addr)[eid];
    const uint4* mid_v4 = (const uint4*)(uintptr_t)p.mid_addr;
    const uint4* w_v4 = (const uint4*)(uintptr_t)(ent.base_va + M5_OFF_W2);
    const uint2* sc_v2 = (const uint2*)(uintptr_t)(ent.base_va + M5_OFF_W2S);

    const uint32_t v4_mid_row = p.K >> 3u; // 512
    const uint32_t v4_w_row = p.K >> 5u;   // 128 uint4s = 2048 B/row
    const uint32_t n_k256 = p.K >> 8u;     // 16

    const uint32_t xr0 = tid >> 2u;        // 0..15
    const uint32_t xr1 = xr0 + 16u;        // 16..31
    const uint32_t xk = tid & 3u;          // 0..3
    const uint32_t row_sk0 = s_sk[xr0];
    const uint32_t row_sk1 = s_sk[xr1];
    const uint32_t r_grp = tid >> 3u;      // 0..7 (8 rows at once, 8 threads = 128 B coalesced/row!)
    const uint32_t lane8 = tid & 7u;       // 0..7

    float d00 = 0.0f, d01 = 0.0f, d02 = 0.0f, d03 = 0.0f;
    float d10 = 0.0f, d11 = 0.0f, d12 = 0.0f, d13 = 0.0f;
    float d20 = 0.0f, d21 = 0.0f, d22 = 0.0f, d23 = 0.0f;
    float d30 = 0.0f, d31 = 0.0f, d32 = 0.0f, d33 = 0.0f;

    for (uint32_t k256 = 0u; k256 < n_k256; ++k256) {
        #pragma unroll
        for (uint32_t it = 0u; it < 4u; ++it) {
            const uint32_t r = r_grp + it * 8u;
            const uint32_t gm = m_base + r;
            *(uint4*)&sW[r][lane8 * 16u] = (gm < p.M)
                ? __ldg(&w_v4[(uint64_t)gm * v4_w_row + k256 * 8u + lane8])
                : make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid < 32u) {
            const uint32_t gm = m_base + tid;
            *(uint2*)&sSc[tid][0] = (gm < p.M)
                ? __ldg(&sc_v2[(uint64_t)gm * n_k256 + k256])
                : make_uint2(0u, 0u);
        }
        __syncthreads();

        for (uint32_t sub = 0u; sub < 8u; ++sub) {
            const uint32_t k32 = k256 * 8u + sub;
            *(uint4*)&sX[xr0][xk * 8u] = (xr0 < cnt) ? mid_v4[(uint64_t)row_sk0 * v4_mid_row + k32 * 4u + xk] : make_uint4(0u, 0u, 0u, 0u);
            *(uint4*)&sX[xr1][xk * 8u] = (xr1 < cnt) ? mid_v4[(uint64_t)row_sk1 * v4_mid_row + k32 * 4u + xk] : make_uint4(0u, 0u, 0u, 0u);
            __syncthreads();

            const float sc0 = ue8m0_to_f32(sSc[m0_l][sub]);
            const float sc1 = ue8m0_to_f32(sSc[m1_l][sub]);

            float t00 = 0.0f, t01 = 0.0f, t02 = 0.0f, t03 = 0.0f;
            float t10 = 0.0f, t11 = 0.0f, t12 = 0.0f, t13 = 0.0f;
            float t20 = 0.0f, t21 = 0.0f, t22 = 0.0f, t23 = 0.0f;
            float t30 = 0.0f, t31 = 0.0f, t32 = 0.0f, t33 = 0.0f;

            #pragma unroll
            for (uint32_t ks = 0u; ks < 2u; ++ks) {
                const uint32_t kb = sub * 16u + ks * 8u + t;
                const uint32_t a0 = e2m1x2_to_bf16x2(sW[m0_l][kb]);
                const uint32_t a2 = e2m1x2_to_bf16x2(sW[m0_l][kb + 4u]);
                const uint32_t a1 = e2m1x2_to_bf16x2(sW[m1_l][kb]);
                const uint32_t a3 = e2m1x2_to_bf16x2(sW[m1_l][kb + 4u]);

                const uint32_t k_sub = ks * 16u + t * 2u;
                mma_m16n8k16_bf16(t00, t01, t02, t03, a0, a1, a2, a3, *(const uint32_t*)&sX[0u  + g_id][k_sub], *(const uint32_t*)&sX[0u  + g_id][k_sub + 8u]);
                if (cnt > 8u)  mma_m16n8k16_bf16(t10, t11, t12, t13, a0, a1, a2, a3, *(const uint32_t*)&sX[8u  + g_id][k_sub], *(const uint32_t*)&sX[8u  + g_id][k_sub + 8u]);
                if (cnt > 16u) mma_m16n8k16_bf16(t20, t21, t22, t23, a0, a1, a2, a3, *(const uint32_t*)&sX[16u + g_id][k_sub], *(const uint32_t*)&sX[16u + g_id][k_sub + 8u]);
                if (cnt > 24u) mma_m16n8k16_bf16(t30, t31, t32, t33, a0, a1, a2, a3, *(const uint32_t*)&sX[24u + g_id][k_sub], *(const uint32_t*)&sX[24u + g_id][k_sub + 8u]);
            }

            d00 = fmaf(t00, sc0, d00); d01 = fmaf(t01, sc0, d01); d02 = fmaf(t02, sc1, d02); d03 = fmaf(t03, sc1, d03);
            if (cnt > 8u)  { d10 = fmaf(t10, sc0, d10); d11 = fmaf(t11, sc0, d11); d12 = fmaf(t12, sc1, d12); d13 = fmaf(t13, sc1, d13); }
            if (cnt > 16u) { d20 = fmaf(t20, sc0, d20); d21 = fmaf(t21, sc0, d21); d22 = fmaf(t22, sc1, d22); d23 = fmaf(t23, sc1, d23); }
            if (cnt > 24u) { d30 = fmaf(t30, sc0, d30); d31 = fmaf(t31, sc0, d31); d32 = fmaf(t32, sc1, d32); d33 = fmaf(t33, sc1, d33); }
            __syncthreads();
        }
    }

    float* out_all = (float*)(uintptr_t)p.out_addr;
#define M5_W2T32_ST(NT, V0, V1, V2, V3) do { \
        const uint32_t os0 = (NT) * 8u + t * 2u; \
        const uint32_t os1 = os0 + 1u; \
        if (m0 < p.M) { \
            if (os0 < cnt) out_all[(uint64_t)s_sk[os0] * p.M + m0] = (V0); \
            if (os1 < cnt) out_all[(uint64_t)s_sk[os1] * p.M + m0] = (V1); \
        } \
        if (m1 < p.M) { \
            if (os0 < cnt) out_all[(uint64_t)s_sk[os0] * p.M + m1] = (V2); \
            if (os1 < cnt) out_all[(uint64_t)s_sk[os1] * p.M + m1] = (V3); \
        } \
    } while (0)
    M5_W2T32_ST(0u, d00, d01, d02, d03);
    if (cnt > 8u)  M5_W2T32_ST(1u, d10, d11, d12, d13);
    if (cnt > 16u) M5_W2T32_ST(2u, d20, d21, d22, d23);
    if (cnt > 24u) M5_W2T32_ST(3u, d30, d31, d32, d33);
#undef M5_W2T32_ST
}

// ============================================================================
// 29. Lossless 2-Stage Cauchy-Schwarz LM Head — Stage 1 Filter
//     Computes exact certified lower/upper bounds on BF16 logits from VRAM FP8 logits
//     + precomputed row quantization L2 error `err_coeff[vocab_size]`, compacting ONLY
//     the surviving candidate IDs for 0-ULP BF16 rescore!
//     Phases (Block 256):
//       0: Grid (1, S, 1)   -> ||x||_2 upward-inflated + zero rescore_cnt & overflow
//       1: Grid (256, S, 1) -> per-block max lower bound -> part_lb[s, bx]
//       2: Grid (1, S, 1)   -> global max_lb[s]
//       3: Grid (256, S, 1) -> compact rows with ub >= max_lb - eff_delta -> rescore_ids
// ============================================================================
struct M5LmCsFilterArgs {
    uint64_t x_addr;           // BF16 [S, K]
    uint64_t logits_fp8_addr;  // F32  [S, vocab_size]
    uint64_t err_coeff_addr;   // F32  [vocab_size]
    uint64_t x_norm_addr;      // F32  [S]
    uint64_t part_lb_addr;     // F32  [S, 256]
    uint64_t max_lb_addr;      // F32  [S]
    uint64_t rescore_cnt_addr; // U32  [S]
    uint64_t rescore_ids_addr; // U32  [S, max_rescore]
    uint64_t overflow_addr;    // U32  [1]
    uint64_t delta_addr;       // Optional F32* dynamic cand_delta
    uint32_t K;                // 3072
    uint32_t vocab_size;       // 262144
    uint32_t num_wgs_x;        // 256
    uint32_t max_rescore;      // 4096
    uint32_t phase;            // 0, 1, 2, 3
    float delta;               // fallback delta when delta_addr == 0
};

extern "C" __global__ __launch_bounds__(256)
void m5_lm_cs_filter(M5LmCsFilterArgs p) {
    __shared__ float s_v[8];
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t s = blockIdx.y;

    if (p.phase == 0u) {
        if (s == 0u && tid == 0u) {
            ((uint32_t*)(uintptr_t)p.overflow_addr)[0] = 0u;
        }
        const uint16_t* xb = (const uint16_t*)(uintptr_t)p.x_addr + (uint64_t)s * p.K;
        float sum_sq = 0.0f;
        bool bad = false;
        for (uint32_t i = tid; i < p.K; i += 256u) {
            const float v = bf16_to_f32(xb[i]);
            if (isnan(v) || isinf(v)) bad = true;
            sum_sq = fmaf(v, v, sum_sq);
        }
        sum_sq = warp_sum(sum_sq);
        if (lane == 0u) s_v[warp] = sum_sq;
        if (bad) atomicOr((uint32_t*)(uintptr_t)p.overflow_addr, 1u);
        __syncthreads();
        if (tid == 0u) {
            float tot = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) tot += s_v[w];
            float xn_up = sqrtf(tot) * 1.0001f + 1e-6f;
            if (isnan(xn_up) || isinf(xn_up)) {
                atomicOr((uint32_t*)(uintptr_t)p.overflow_addr, 1u);
                xn_up = 0.0f;
            }
            ((float*)(uintptr_t)p.x_norm_addr)[s] = xn_up;
            ((uint32_t*)(uintptr_t)p.rescore_cnt_addr)[s] = 0u;
        }
        return;
    }

    if (p.phase == 1u) {
        const float xn = ((const float*)(uintptr_t)p.x_norm_addr)[s];
        const float* lf_buf = (const float*)(uintptr_t)p.logits_fp8_addr + (uint64_t)s * p.vocab_size;
        const float* ec_buf = (const float*)(uintptr_t)p.err_coeff_addr;
        float best_lb = -3.402823466e+38f;
        bool bad = false;
        const uint32_t stride = p.num_wgs_x * 256u;
        for (uint32_t i = blockIdx.x * 256u + tid; i < p.vocab_size; i += stride) {
            const float lf = lf_buf[i];
            const float ec = ec_buf[i];
            if (isnan(lf) || isinf(lf) || isnan(ec) || isinf(ec)) {
                bad = true;
            } else {
                float lb = lf - xn * ec;
                lb = lb - fabsf(lb) * 1e-6f - 1e-6f;
                if (isnan(lb) || isinf(lb)) {
                    bad = true;
                } else if (lb > best_lb) {
                    best_lb = lb;
                }
            }
        }
        if (bad) atomicOr((uint32_t*)(uintptr_t)p.overflow_addr, 1u);
        best_lb = warp_max(best_lb);
        if (lane == 0u) s_v[warp] = best_lb;
        __syncthreads();
        if (tid == 0u) {
            float gv = s_v[0];
            #pragma unroll
            for (uint32_t w = 1u; w < 8u; ++w) gv = fmaxf(gv, s_v[w]);
            ((float*)(uintptr_t)p.part_lb_addr + (uint64_t)s * 256u)[blockIdx.x] = gv;
        }
        return;
    }

    if (p.phase == 2u) {
        if (((const uint32_t*)(uintptr_t)p.overflow_addr)[0] != 0u) return;
        float v = (tid < p.num_wgs_x)
            ? ((const float*)(uintptr_t)p.part_lb_addr + (uint64_t)s * 256u)[tid]
            : -3.402823466e+38f;
        v = warp_max(v);
        if (lane == 0u) s_v[warp] = v;
        __syncthreads();
        if (tid == 0u) {
            float gv = s_v[0];
            #pragma unroll
            for (uint32_t w = 1u; w < 8u; ++w) gv = fmaxf(gv, s_v[w]);
            ((float*)(uintptr_t)p.max_lb_addr)[s] = gv;
        }
        return;
    }

    // phase == 3: compact surviving vocab rows with ub_i >= max_lb[s] - eff_delta
    const float xn = ((const float*)(uintptr_t)p.x_norm_addr)[s];
    const float raw_delta = (p.delta_addr != 0ull) ? ((const float*)(uintptr_t)p.delta_addr)[0] : p.delta;
    bool overflowed = (isnan(raw_delta) || isinf(raw_delta));
    const float eff_delta = overflowed ? 0.0f : fmaxf(raw_delta, 0.0f);
    const float mlb = ((const float*)(uintptr_t)p.max_lb_addr)[s];
    float thresh = mlb - eff_delta;
    thresh = thresh - fabsf(thresh) * 1e-6f - 1e-5f;
    if (isnan(thresh) || isinf(thresh)) overflowed = true;

    const float* lf_buf = (const float*)(uintptr_t)p.logits_fp8_addr + (uint64_t)s * p.vocab_size;
    const float* ec_buf = (const float*)(uintptr_t)p.err_coeff_addr;
    uint32_t* cnt_ptr = (uint32_t*)(uintptr_t)p.rescore_cnt_addr + s;
    uint32_t* ids_buf = (uint32_t*)(uintptr_t)p.rescore_ids_addr + (uint64_t)s * p.max_rescore;

    const uint32_t stride = p.num_wgs_x * 256u;
    for (uint32_t i = blockIdx.x * 256u + tid; i < p.vocab_size; i += stride) {
        const float lf = lf_buf[i];
        const float ub = lf + xn * ec_buf[i] + fabsf(lf) * 1e-6f + 1e-6f;
        if (isnan(ub) || isinf(ub)) {
            overflowed = true;
        } else if (ub >= thresh) {
            const uint32_t pos = atomicAdd(cnt_ptr, 1u);
            if (pos < p.max_rescore) {
                ids_buf[pos] = i;
            } else {
                overflowed = true;
            }
        }
    }
    if (overflowed) atomicOr((uint32_t*)(uintptr_t)p.overflow_addr, 1u);
}

// ============================================================================
// 30. Lossless 2-Stage Cauchy-Schwarz LM Head — Stage 2 Bit-Exact BF16 Rescore
//     Uses IDENTICAL lane partition & reduction as `m5_bf16_gemv` -> 0-ULP bit-identical!
//     Phases (Block 128 = 4 warps):
//       0: Grid (max_rescore / 4, S, 1) -> exact BF16 dot for surviving rows -> rescore_vals
//       1: Grid (1, S, 1)               -> exact argmax + exact cand_delta compaction
// ============================================================================
struct M5LmBf16RescoreArgs {
    uint64_t x_addr;            // BF16 [S, K]
    uint64_t w_addr;            // BF16 [vocab_size, K] (pinned host RAM!)
    uint64_t rescore_cnt_addr;  // U32  [S]
    uint64_t rescore_ids_addr;  // U32  [S, max_rescore]
    uint64_t rescore_vals_addr; // F32  [S, max_rescore]
    uint64_t out_tok_addr;      // U32  [S]
    uint64_t out_val_addr;      // F32  [S]
    uint64_t cand_cnt_addr;     // U32  [S]
    uint64_t cand_ids_addr;     // U32  [S, max_cands]
    uint64_t cand_vals_addr;    // F32  [S, max_cands]
    uint64_t overflow_addr;     // U32  [1]
    uint64_t delta_addr;        // Optional F32* dynamic cand_delta
    uint32_t K;                 // 3072
    uint32_t max_rescore;       // 4096
    uint32_t max_cands;         // 512
    uint32_t phase;             // 0 or 1
    float delta;
    uint32_t _pad0;
};

extern "C" __global__ __launch_bounds__(128)
void m5_lm_bf16_rescore(M5LmBf16RescoreArgs p) {
    __shared__ float s_v[4];
    __shared__ uint32_t s_i[4];
    __shared__ float s_best_v;

    if (((const uint32_t*)(uintptr_t)p.overflow_addr)[0] != 0u) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t sg = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t s = blockIdx.y;
    const uint32_t cnt = ((const uint32_t*)(uintptr_t)p.rescore_cnt_addr)[s];
    if (cnt == 0u || cnt > p.max_rescore) return;

    const uint32_t* ids_in = (const uint32_t*)(uintptr_t)p.rescore_ids_addr + (uint64_t)s * p.max_rescore;
    float* vals_buf = (float*)(uintptr_t)p.rescore_vals_addr + (uint64_t)s * p.max_rescore;

    if (p.phase == 0u) {
        if (blockIdx.x == 0u && tid == 0u) {
            ((uint32_t*)(uintptr_t)p.cand_cnt_addr)[s] = 0u;
        }
        const uint32_t idx = blockIdx.x * 4u + sg;
        if (idx >= cnt) return;
        const uint32_t vocab_id = ids_in[idx];

        const uint32_t v4_per_row = p.K >> 3u;
        const uint4* x_v4 = (const uint4*)(uintptr_t)p.x_addr + (uint64_t)s * v4_per_row;
        const uint4* w_v4 = (const uint4*)(uintptr_t)p.w_addr + (uint64_t)vocab_id * v4_per_row;

        float acc = 0.0f;
        for (uint32_t vi = lane; vi < v4_per_row; vi += 32u) {
            acc += dot8_bf16_bf16(x_v4[vi], __ldg(&w_v4[vi]));
        }
        acc = warp_sum(acc);
        if (lane == 0u) vals_buf[idx] = acc;
        return;
    }

    // phase == 1: exact argmax + optional cand_delta compaction
    float best_v = -3.402823466e+38f;
    uint32_t best_i = 0xffffffffu;
    for (uint32_t idx = tid; idx < cnt; idx += 128u) {
        const float v = vals_buf[idx];
        const uint32_t vid = ids_in[idx];
        if (!isnan(v) && (v > best_v || (v == best_v && vid < best_i))) {
            best_v = v;
            best_i = vid;
        }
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
    if (lane == 0u) { s_v[sg] = best_v; s_i[sg] = best_i; }
    __syncthreads();

    if (tid == 0u) {
        float gv = s_v[0];
        uint32_t gi = s_i[0];
        #pragma unroll
        for (uint32_t w = 1u; w < 4u; ++w) {
            if (s_v[w] > gv || (s_v[w] == gv && s_i[w] < gi)) {
                gv = s_v[w];
                gi = s_i[w];
            }
        }
        ((uint32_t*)(uintptr_t)p.out_tok_addr)[s] = gi;
        ((float*)(uintptr_t)p.out_val_addr)[s] = gv;
        s_best_v = gv;
    }
    __syncthreads();

    const float raw_delta = (p.delta_addr != 0ull) ? ((const float*)(uintptr_t)p.delta_addr)[0] : p.delta;
    if (raw_delta > 0.0f) {
        const float thresh = s_best_v - raw_delta;
        uint32_t* cc_ptr = (uint32_t*)(uintptr_t)p.cand_cnt_addr + s;
        uint32_t* cid_buf = (uint32_t*)(uintptr_t)p.cand_ids_addr + (uint64_t)s * p.max_cands;
        float* cval_buf = (float*)(uintptr_t)p.cand_vals_addr + (uint64_t)s * p.max_cands;
        for (uint32_t idx = tid; idx < cnt; idx += 128u) {
            const float v = vals_buf[idx];
            if (v >= thresh) {
                const uint32_t slot = atomicAdd(cc_ptr, 1u);
                if (slot < p.max_cands) {
                    cid_buf[slot] = ids_in[idx];
                    cval_buf[slot] = v;
                }
            }
        }
    }
}

// ============================================================================
// 31. Weight-Sharing S=2 Block-32 FP8 E4M3FN GEMV (2x less VRAM BW on S=2 verify!)
//     Reads each FP8 weight & UE8M0 scale ONCE and computes both batch 0 and batch 1!
//     Grid: (ceil(M/4), 1, 1), Block: (128, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(128)
void m5_fp8_gemv_s2(M5Fp8MatmulArgs p) {
    const uint32_t sg = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + sg;
    if (row >= p.M) return;

    const uint32_t v4w_per_row = p.K >> 4u;
    const uint32_t n_blk = p.K >> 5u;
    const uint32_t v4x_per_row = p.K >> 3u;
    const uint4* x0_v4 = (const uint4*)(uintptr_t)p.x_addr;
    const uint4* x1_v4 = x0_v4 + v4x_per_row;
    const uint4* w_v4 = (const uint4*)(uintptr_t)p.w_addr + (uint64_t)row * v4w_per_row;
    const uint8_t* sc_row = (const uint8_t*)(uintptr_t)p.s_addr + (uint64_t)row * n_blk;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    if (n_blk >= 32u) {
        for (uint32_t blk = lane; blk < n_blk; blk += 32u) {
            const uint4 w0 = __ldg(&w_v4[blk * 2u]);
            const uint4 w1 = __ldg(&w_v4[blk * 2u + 1u]);
            const float sc = ue8m0_to_f32(__ldg(&sc_row[blk]));
            const uint64_t xo = (uint64_t)blk * 4u;
            const uint4* p0 = x0_v4 + xo;
            const uint4* p1 = x1_v4 + xo;
            float d0 = dot8_bf16u4_fp8u64(__ldg(&p0[0]), w0.x, w0.y);
            d0 += dot8_bf16u4_fp8u64(__ldg(&p0[1]), w0.z, w0.w);
            d0 += dot8_bf16u4_fp8u64(__ldg(&p0[2]), w1.x, w1.y);
            d0 += dot8_bf16u4_fp8u64(__ldg(&p0[3]), w1.z, w1.w);
            acc0 = fmaf(d0, sc, acc0);

            float d1 = dot8_bf16u4_fp8u64(__ldg(&p1[0]), w0.x, w0.y);
            d1 += dot8_bf16u4_fp8u64(__ldg(&p1[1]), w0.z, w0.w);
            d1 += dot8_bf16u4_fp8u64(__ldg(&p1[2]), w1.x, w1.y);
            d1 += dot8_bf16u4_fp8u64(__ldg(&p1[3]), w1.z, w1.w);
            acc1 = fmaf(d1, sc, acc1);
        }
    } else {
        for (uint32_t vi = lane; vi < v4w_per_row; vi += 32u) {
            const uint4 w = __ldg(&w_v4[vi]);
            const float sc = ue8m0_to_f32(__ldg(&sc_row[vi >> 1u]));
            const uint64_t xo = (uint64_t)vi * 2u;
            float d0 = dot8_bf16u4_fp8u64(__ldg(&x0_v4[xo]), w.x, w.y)
                     + dot8_bf16u4_fp8u64(__ldg(&x0_v4[xo + 1u]), w.z, w.w);
            float d1 = dot8_bf16u4_fp8u64(__ldg(&x1_v4[xo]), w.x, w.y)
                     + dot8_bf16u4_fp8u64(__ldg(&x1_v4[xo + 1u]), w.z, w.w);
            acc0 = fmaf(d0, sc, acc0);
            acc1 = fmaf(d1, sc, acc1);
        }
    }
    acc0 = warp_sum(acc0);
    acc1 = warp_sum(acc1);

    if (lane == 0u) {
        const uint64_t idx0 = (uint64_t)row;
        const uint64_t idx1 = (uint64_t)p.M + row;
        if (p.out_mode == 2u) {
            float* y = (float*)(uintptr_t)p.y_addr;
            y[idx0] = acc0;
            y[idx1] = acc1;
        } else {
            if (p.out_mode == 1u) {
                acc0 = squared_relu_clamp16(acc0);
                acc1 = squared_relu_clamp16(acc1);
            } else if (p.out_mode != 0u) {
                const uint16_t* ex = (const uint16_t*)(uintptr_t)p.extra_addr;
                acc0 += bf16_to_f32(ex[idx0]);
                acc1 += bf16_to_f32(ex[idx1]);
            }
            uint16_t* y = (uint16_t*)(uintptr_t)p.y_addr;
            y[idx0] = f32_to_bf16(acc0);
            y[idx1] = f32_to_bf16(acc1);
        }
    }
}

// ============================================================================
// 32. Weight-Sharing S=2 BF16 GEMV (2x less VRAM BW on S=2 verify!)
//     Grid: (ceil(M/4), 1, 1), Block: (128, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(128)
void m5_bf16_gemv_s2(M5Bf16MatmulArgs p) {
    const uint32_t sg = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + sg;
    if (row >= p.M) return;

    const uint32_t v4_per_row = p.K >> 3u;
    const uint4* x0_v4 = (const uint4*)(uintptr_t)p.x_addr;
    const uint4* x1_v4 = x0_v4 + v4_per_row;
    const uint4* w_v4 = (const uint4*)(uintptr_t)p.w_addr + (uint64_t)row * v4_per_row;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint32_t vi = lane; vi < v4_per_row; vi += 32u) {
        const uint4 w = __ldg(&w_v4[vi]);
        acc0 += dot8_bf16_bf16(x0_v4[vi], w);
        acc1 += dot8_bf16_bf16(x1_v4[vi], w);
    }
    acc0 = warp_sum(acc0);
    acc1 = warp_sum(acc1);

    if (lane == 0u) {
        const uint64_t idx0 = (uint64_t)row;
        const uint64_t idx1 = (uint64_t)p.M + row;
        if (p.out_mode == 2u) {
            float* y = (float*)(uintptr_t)p.y_addr;
            y[idx0] = acc0;
            y[idx1] = acc1;
        } else {
            if (p.out_mode == 1u) {
                acc0 = squared_relu_clamp16(acc0);
                acc1 = squared_relu_clamp16(acc1);
            } else if (p.out_mode != 0u) {
                const uint16_t* ex = (const uint16_t*)(uintptr_t)p.extra_addr;
                acc0 += bf16_to_f32(ex[idx0]);
                acc1 += bf16_to_f32(ex[idx1]);
            }
            uint16_t* y = (uint16_t*)(uintptr_t)p.y_addr;
            y[idx0] = f32_to_bf16(acc0);
            y[idx1] = f32_to_bf16(acc1);
        }
    }
}

// ============================================================================
// 33. Mistral 5 Native MTP Input Builder (`m5_mtp_mix`)
//     eh[s, 0..2*dim-1] = concat(RMSNorm(emb[tok[s]], norm_e), RMSNorm(h[s], norm_h))
//     Supports num_streams==3 (wide readout) and num_streams==1 (saved h), optional h_save_addr!
//     Grid: (S, 1, 1), Block: (256, 1, 1)
// ============================================================================
struct M5MtpMixArgs {
    uint64_t emb_w_addr;    // BF16 [vocab_size, dim]
    uint64_t tok_ids_addr;  // U32  [S]
    uint64_t h_addr;        // BF16 [S, num_streams, dim]
    uint64_t norm_e_addr;   // BF16 [dim]
    uint64_t norm_h_addr;   // BF16 [dim]
    uint64_t out_eh_addr;   // BF16 [S, 2*dim]
    uint64_t h_save_addr;   // Optional BF16 [S, dim] (0 to skip)
    float r0, r1, r2;
    float eps;
    uint32_t dim;           // 3072
    uint32_t vocab_size;    // 262144
    uint32_t num_streams;   // 3 or 1
    uint32_t flags;         // bit 0: swap [h, e]
};

extern "C" __global__ __launch_bounds__(256)
void m5_mtp_mix(M5MtpMixArgs p) {
    __shared__ float s_e[8];
    __shared__ float s_h[8];

    const uint32_t s = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t dim = p.dim;

    uint32_t tok = ((const uint32_t*)(uintptr_t)p.tok_ids_addr)[s];
    if (tok >= p.vocab_size) tok = 0u;
    const uint16_t* emb = (const uint16_t*)(uintptr_t)p.emb_w_addr + (uint64_t)tok * dim;
    const uint16_t* hb = (const uint16_t*)(uintptr_t)p.h_addr + (uint64_t)s * p.num_streams * dim;

    float sq_e = 0.0f;
    float sq_h = 0.0f;
    for (uint32_t i = tid; i < dim; i += 256u) {
        const float ve = bf16_to_f32(emb[i]);
        sq_e = fmaf(ve, ve, sq_e);
        float vh;
        if (p.num_streams == 3u) {
            vh = fmaf(p.r2, bf16_to_f32(hb[2u * dim + i]),
                 fmaf(p.r1, bf16_to_f32(hb[dim + i]), p.r0 * bf16_to_f32(hb[i])));
        } else {
            vh = bf16_to_f32(hb[i]);
        }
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
    const uint16_t* nwe = (const uint16_t*)(uintptr_t)p.norm_e_addr;
    const uint16_t* nwh = (const uint16_t*)(uintptr_t)p.norm_h_addr;
    const bool swap_eh = (p.flags & 1u) != 0u;
    uint16_t* out_base = (uint16_t*)(uintptr_t)p.out_eh_addr + (uint64_t)s * 2u * dim;
    uint16_t* out_e = swap_eh ? (out_base + dim) : out_base;
    uint16_t* out_h = swap_eh ? out_base : (out_base + dim);
    uint16_t* h_save = (p.h_save_addr != 0ull) ? ((uint16_t*)(uintptr_t)p.h_save_addr + (uint64_t)s * dim) : nullptr;

    for (uint32_t i = tid; i < dim; i += 256u) {
        const float ve = bf16_to_f32(emb[i]);
        out_e[i] = f32_to_bf16(ve * inv_e * bf16_to_f32(nwe[i]));
        float vh;
        if (p.num_streams == 3u) {
            vh = fmaf(p.r2, bf16_to_f32(hb[2u * dim + i]),
                 fmaf(p.r1, bf16_to_f32(hb[dim + i]), p.r0 * bf16_to_f32(hb[i])));
        } else {
            vh = bf16_to_f32(hb[i]);
        }
        if (h_save != nullptr) h_save[i] = f32_to_bf16(vh);
        out_h[i] = f32_to_bf16(vh * inv_h * bf16_to_f32(nwh[i]));
    }
}

// ============================================================================
// 34. 3-Bank Rollback-Safe Fused Conv1d + SiLU + GDP Delta H3 for S == 2 Verify!
//     Reads state from `src_*`, runs tok=0 -> writes `mid_*` (pos0+1),
//     runs tok=1 -> writes `dst_*` (pos0+2). 0.000 ms rollback on reject!
//     Grid: (24, 1, 1), Block: (512, 1, 1)
// ============================================================================
struct M5GdpConvDeltaS2Args {
    uint64_t q_in_addr;          // BF16 [2, 24, 128]
    uint64_t k_in_addr;          // BF16 [2, 24, 3, 128]
    uint64_t v_in_addr;          // BF16 [2, 24, 3, 64]
    uint64_t q_conv_src_addr;    // F32  [3072, 3]
    uint64_t q_conv_mid_addr;    // F32  [3072, 3]
    uint64_t q_conv_dst_addr;    // F32  [3072, 3]
    uint64_t k_conv_src_addr;    // F32  [9216, 3]
    uint64_t k_conv_mid_addr;    // F32  [9216, 3]
    uint64_t k_conv_dst_addr;    // F32  [9216, 3]
    uint64_t v_conv_src_addr;    // F32  [4608, 3]
    uint64_t v_conv_mid_addr;    // F32  [4608, 3]
    uint64_t v_conv_dst_addr;    // F32  [4608, 3]
    uint64_t q_conv_w_addr;      // BF16 [3072, 4]
    uint64_t k_conv_w_addr;      // BF16 [9216, 4]
    uint64_t v_conv_w_addr;      // BF16 [4608, 4]
    uint64_t beta_addr;          // F32  [2, 24, 3]
    uint64_t decay_addr;         // F32  [2, 24]
    uint64_t neg_exp_a_addr;     // F32  [24]
    uint64_t dt_bias_addr;       // F32  [24]
    uint64_t z_addr;             // BF16 [2, 24, 64]
    uint64_t o_norm_addr;        // BF16 [24, 64]
    uint64_t state_src_addr;     // F32  [24, 64, 128]
    uint64_t state_mid_addr;     // F32  [24, 64, 128]
    uint64_t state_dst_addr;     // F32  [24, 64, 128]
    uint64_t out_addr;           // BF16 [2, 24, 64]
    float norm_eps;
    uint32_t _pad0;
};

static __device__ __forceinline__ float gdp_conv_step_bank(
    uint16_t x_bf16, const float* st_in, float* st_out, const uint16_t* w
) {
    const float x = bf16_to_f32(x_bf16);
    const float h0 = st_in[0];
    const float h1 = st_in[1];
    const float h2 = st_in[2];
    const float conv = fmaf(bf16_to_f32(w[3]), x,
                       fmaf(bf16_to_f32(w[2]), h2,
                       fmaf(bf16_to_f32(w[1]), h1, bf16_to_f32(w[0]) * h0)));
    st_out[0] = h1;
    st_out[1] = h2;
    st_out[2] = x;
    return bf16_to_f32(f32_to_bf16(silu_f32(conv)));
}

extern "C" __global__ __launch_bounds__(512)
void m5_gdp_conv_delta_h3_s2(M5GdpConvDeltaS2Args p) {
    __shared__ float s_vec[128];
    __shared__ float s_part[8][64];
    __shared__ float s_v[64];
    __shared__ float s_red[4];

    const uint32_t h = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t j = tid & 63u;
    const uint32_t chunk = tid >> 6u;
    const uint32_t d_base = chunk * 16u;

    const uint64_t row_off = ((uint64_t)h * 64u + j) * 128u + d_base;
    const float* st_src = (const float*)(uintptr_t)p.state_src_addr + row_off;
    float* st_mid = (float*)(uintptr_t)p.state_mid_addr + row_off;
    float* st_dst = (float*)(uintptr_t)p.state_dst_addr + row_off;

    float s0  = st_src[0],  s1  = st_src[1],  s2  = st_src[2],  s3  = st_src[3];
    float s4  = st_src[4],  s5  = st_src[5],  s6  = st_src[6],  s7  = st_src[7];
    float s8  = st_src[8],  s9  = st_src[9],  s10 = st_src[10], s11 = st_src[11];
    float s12 = st_src[12], s13 = st_src[13], s14 = st_src[14], s15 = st_src[15];

    const float neg_exp_a = ((const float*)(uintptr_t)p.neg_exp_a_addr)[h];
    const float dt_b = ((const float*)(uintptr_t)p.dt_bias_addr)[h];
    const float o_nw = (chunk == 0u) ? bf16_to_f32(((const uint16_t*)(uintptr_t)p.o_norm_addr)[(uint64_t)h * 64u + j]) : 0.0f;

    const uint16_t* q_in = (const uint16_t*)(uintptr_t)p.q_in_addr;
    const uint16_t* k_in = (const uint16_t*)(uintptr_t)p.k_in_addr;
    const uint16_t* v_in = (const uint16_t*)(uintptr_t)p.v_in_addr;
    const uint16_t* q_cw = (const uint16_t*)(uintptr_t)p.q_conv_w_addr;
    const uint16_t* k_cw = (const uint16_t*)(uintptr_t)p.k_conv_w_addr;
    const uint16_t* v_cw = (const uint16_t*)(uintptr_t)p.v_conv_w_addr;
    const float* beta_all = (const float*)(uintptr_t)p.beta_addr;
    const float* decay_all = (const float*)(uintptr_t)p.decay_addr;
    const uint16_t* z_all = (const uint16_t*)(uintptr_t)p.z_addr;
    uint16_t* out_all = (uint16_t*)(uintptr_t)p.out_addr;

    constexpr float INV_SQRT_128 = 0.08838834764831845f;

    for (uint32_t tok = 0u; tok < 2u; ++tok) {
        const float* q_c_in = (const float*)(uintptr_t)(tok == 0u ? p.q_conv_src_addr : p.q_conv_mid_addr);
        float*       q_c_out = (float*)(uintptr_t)(tok == 0u ? p.q_conv_mid_addr : p.q_conv_dst_addr);
        const float* k_c_in = (const float*)(uintptr_t)(tok == 0u ? p.k_conv_src_addr : p.k_conv_mid_addr);
        float*       k_c_out = (float*)(uintptr_t)(tok == 0u ? p.k_conv_mid_addr : p.k_conv_dst_addr);
        const float* v_c_in = (const float*)(uintptr_t)(tok == 0u ? p.v_conv_src_addr : p.v_conv_mid_addr);
        float*       v_c_out = (float*)(uintptr_t)(tok == 0u ? p.v_conv_mid_addr : p.v_conv_dst_addr);

        const float g_raw = decay_all[tok * 24u + h];
        const float decay = expf(neg_exp_a * softplus_f32(g_raw + dt_b));
        s0  *= decay; s1  *= decay; s2  *= decay; s3  *= decay;
        s4  *= decay; s5  *= decay; s6  *= decay; s7  *= decay;
        s8  *= decay; s9  *= decay; s10 *= decay; s11 *= decay;
        s12 *= decay; s13 *= decay; s14 *= decay; s15 *= decay;

        for (uint32_t r = 0u; r < 3u; ++r) {
            if (tid < 128u) {
                const uint32_t kc = (h * 3u + r) * 128u + tid;
                const float kv = gdp_conv_step_bank(k_in[tok * 9216u + kc], k_c_in + (uint64_t)kc * 3u, k_c_out + (uint64_t)kc * 3u, k_cw + (uint64_t)kc * 4u);
                s_vec[tid] = kv;
                const float ws = warp_sum(kv * kv);
                if ((tid & 31u) == 0u) s_red[tid >> 5u] = ws;
            }
            if (tid < 64u) {
                const uint32_t vc = (h * 3u + r) * 64u + tid;
                s_v[tid] = gdp_conv_step_bank(v_in[tok * 4608u + vc], v_c_in + (uint64_t)vc * 3u, v_c_out + (uint64_t)vc * 3u, v_cw + (uint64_t)vc * 4u);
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
            const float beta = 1.0f / (1.0f + expf(-beta_all[(tok * 24u + h) * 3u + r]));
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

        if (tid < 128u) {
            const uint32_t qc = h * 128u + tid;
            const float qv = gdp_conv_step_bank(q_in[tok * 3072u + qc], q_c_in + (uint64_t)qc * 3u, q_c_out + (uint64_t)qc * 3u, q_cw + (uint64_t)qc * 4u);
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

        if (chunk == 0u) {
            const float y = (s_part[0][j] + s_part[1][j]) + (s_part[2][j] + s_part[3][j])
                          + (s_part[4][j] + s_part[5][j]) + (s_part[6][j] + s_part[7][j]);
            const uint64_t zo = (tok * 24u + h) * 64u + j;
            const float yg = y * silu_f32(bf16_to_f32(z_all[zo]));
            s_v[j] = yg;
            const float ws = warp_sum(yg * yg);
            if ((j & 31u) == 0u) s_red[j >> 5u] = ws;
        }
        __syncthreads();

        if (chunk == 0u) {
            const float inv_rms = rsqrtf((s_red[0] + s_red[1]) * (1.0f / 64.0f) + p.norm_eps);
            const uint64_t oo = (tok * 24u + h) * 64u + j;
            out_all[oo] = f32_to_bf16(s_v[j] * inv_rms * o_nw);
        }

        float* st_save = (tok == 0u) ? st_mid : st_dst;
        st_save[0]  = s0;  st_save[1]  = s1;  st_save[2]  = s2;  st_save[3]  = s3;
        st_save[4]  = s4;  st_save[5]  = s5;  st_save[6]  = s6;  st_save[7]  = s7;
        st_save[8]  = s8;  st_save[9]  = s9;  st_save[10] = s10; st_save[11] = s11;
        st_save[12] = s12; st_save[13] = s13; st_save[14] = s14; st_save[15] = s15;
        __syncthreads();
    }
}
