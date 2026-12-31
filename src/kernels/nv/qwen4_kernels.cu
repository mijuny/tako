// Bare-metal NVIDIA CUDA C Qwen4 35B-A3B Kernel Suite (compiled AOT via nvcc --cubin to sm_86 & sm_120).
// Loaded directly through tako's strict ELF64 cubin loader and executed over QMDv3/QMDv5 + MMIO doorbell
// with ZERO libcuda.so / libcudart.so runtime dependency.

#include <stdint.h>

static __device__ __forceinline__ float bf16_to_f32(uint16_t h) {
    return __uint_as_float(((uint32_t)h) << 16u);
}

static __device__ __forceinline__ uint16_t f32_to_bf16(float f) {
    uint16_t out;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(out) : "f"(f));
    return out;
}

static __device__ __forceinline__ uint32_t pack2_bf16(float a, float b) {
    return (uint32_t)f32_to_bf16(a) | (((uint32_t)f32_to_bf16(b)) << 16u);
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

static __device__ __forceinline__ uint32_t warp_min_u32(uint32_t v) {
    v = min(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = min(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = min(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = min(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = min(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

// ============================================================================
// 1. Embed Affine8 (+ optional 4x Hyper-Connection tile)
//    Grid: (S, 1, 1), Block: (256, 1, 1)
// ============================================================================
struct EmbedAffine8Args {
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
};

extern "C" __global__ __launch_bounds__(256)
void qwen4_embed_affine8(EmbedAffine8Args p) {
    const uint32_t s = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t tok = (p.tok_ids_addr != 0ull)
        ? ((const uint32_t*)(uintptr_t)p.tok_ids_addr)[s]
        : p.tok_id;
    if (tok >= 248320u) return;

    // Optional zero-extra-dispatch VRAM staging of 4 KiB PLE embedding per token (256 threads x 16 B = 4096 B!)
    if (p.ple_dst_addr != 0ull && p.ple_src_addr != 0ull) {
        const uint32_t v4_off = s * 256u + tid;
        ((uint4*)(uintptr_t)p.ple_dst_addr)[v4_off] = ((const uint4*)(uintptr_t)p.ple_src_addr)[v4_off];
    }

    const uint32_t words_per_row = p.dim >> 2u;
    const uint32_t groups_per_row = p.dim / p.group_size;
    const uint32_t* w_buf = (const uint32_t*)(uintptr_t)p.w_addr;
    const uint16_t* s_buf = (const uint16_t*)(uintptr_t)p.s_addr;
    const uint16_t* b_buf = (const uint16_t*)(uintptr_t)p.b_addr;
    uint16_t* ob = (uint16_t*)(uintptr_t)p.out_bf16;

    const uint64_t w_base = (uint64_t)tok * words_per_row;
    const uint64_t g_base = (uint64_t)tok * groups_per_row;
    const uint64_t out_s_base = (uint64_t)s * p.tile_count * p.dim;

    for (uint32_t i = tid; i < p.dim; i += 256u) {
        const uint32_t wi = i >> 2u;
        const uint32_t shift = (i & 3u) * 8u;
        const uint32_t q = (w_buf[w_base + wi] >> shift) & 0xffu;
        const uint32_t g = i / p.group_size;
        const float sc = bf16_to_f32(s_buf[g_base + g]);
        const float bi = bf16_to_f32(b_buf[g_base + g]);
        const uint16_t val = f32_to_bf16(fmaf((float)q, sc, bi));
        for (uint32_t c = 0u; c < p.tile_count; ++c) {
            ob[out_s_base + (uint64_t)c * p.dim + i] = val;
        }
    }
}

// ============================================================================
// 2. Qmm Affine8 (S=1..16, out_mode 0..4 including fused HC inject out_mode==4)
//    Grid: (ceil(M/4), S, 1), Block: (128, 1, 1)
// ============================================================================
struct QmmAffine8Args {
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
};

extern "C" __global__ __launch_bounds__(128)
void qwen4_qmm_affine8(QmmAffine8Args p) {
    const uint32_t sg = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + sg;
    const uint32_t batch = blockIdx.y;
    if (row >= p.M) return;

    const uint32_t v4w_per_row = p.K >> 4u;
    const uint32_t v4x_per_row = p.K >> 3u;
    const uint32_t g_shift = (p.group_size == 128u) ? 3u : 2u;
    const uint32_t groups_per_row = v4w_per_row >> g_shift;

    const uint4* x_v4 = (const uint4*)(uintptr_t)p.x_addr;
    const uint4* w_v4 = (const uint4*)(uintptr_t)p.w_addr;
    const uint16_t* s_buf = (const uint16_t*)(uintptr_t)p.s_addr;
    const uint16_t* b_buf = (const uint16_t*)(uintptr_t)p.b_addr;

    const uint64_t x_base = (uint64_t)batch * v4x_per_row;
    const uint64_t w_base = (uint64_t)row * v4w_per_row;
    const uint64_t g_base = (uint64_t)row * groups_per_row;

    float acc = 0.0f;
    uint4 ww_next = (lane < v4w_per_row) ? __ldg(&w_v4[w_base + lane]) : make_uint4(0u, 0u, 0u, 0u);
    uint32_t g_next = lane >> g_shift;
    float sc_next = (lane < v4w_per_row) ? bf16_to_f32(__ldg(&s_buf[g_base + g_next])) : 0.0f;
    float bi_next = (lane < v4w_per_row) ? bf16_to_f32(__ldg(&b_buf[g_base + g_next])) : 0.0f;

    for (uint32_t vi = lane; vi < v4w_per_row; vi += 32u) {
        const uint4 ww = ww_next;
        const float sc = sc_next;
        const float bi = bi_next;
        const uint32_t vi_n = vi + 32u;
        if (vi_n < v4w_per_row) {
            ww_next = __ldg(&w_v4[w_base + vi_n]);
            const uint32_t gn = vi_n >> g_shift;
            sc_next = bf16_to_f32(__ldg(&s_buf[g_base + gn]));
            bi_next = bf16_to_f32(__ldg(&b_buf[g_base + gn]));
        }
        const uint64_t xi = x_base + ((uint64_t)vi << 1u);

        {
            const uint4 xv = x_v4[xi];
            const float x0 = __uint_as_float((xv.x & 0xffffu) << 16u);
            const float x1 = __uint_as_float(xv.x & 0xffff0000u);
            const float x2 = __uint_as_float((xv.y & 0xffffu) << 16u);
            const float x3 = __uint_as_float(xv.y & 0xffff0000u);
            const float x4 = __uint_as_float((xv.z & 0xffffu) << 16u);
            const float x5 = __uint_as_float(xv.z & 0xffff0000u);
            const float x6 = __uint_as_float((xv.w & 0xffffu) << 16u);
            const float x7 = __uint_as_float(xv.w & 0xffff0000u);
            const float dot =
                (x0 * (float)((ww.x >> 0u) & 0xffu) + x1 * (float)((ww.x >> 8u) & 0xffu) +
                 x2 * (float)((ww.x >> 16u) & 0xffu) + x3 * (float)((ww.x >> 24u) & 0xffu)) +
                (x4 * (float)((ww.y >> 0u) & 0xffu) + x5 * (float)((ww.y >> 8u) & 0xffu) +
                 x6 * (float)((ww.y >> 16u) & 0xffu) + x7 * (float)((ww.y >> 24u) & 0xffu));
            const float xsum = (x0 + x1 + x2 + x3) + (x4 + x5 + x6 + x7);
            acc = fmaf(dot, sc, fmaf(xsum, bi, acc));
        }
        {
            const uint4 xv = x_v4[xi + 1u];
            const float x0 = __uint_as_float((xv.x & 0xffffu) << 16u);
            const float x1 = __uint_as_float(xv.x & 0xffff0000u);
            const float x2 = __uint_as_float((xv.y & 0xffffu) << 16u);
            const float x3 = __uint_as_float(xv.y & 0xffff0000u);
            const float x4 = __uint_as_float((xv.z & 0xffffu) << 16u);
            const float x5 = __uint_as_float(xv.z & 0xffff0000u);
            const float x6 = __uint_as_float((xv.w & 0xffffu) << 16u);
            const float x7 = __uint_as_float(xv.w & 0xffff0000u);
            const float dot =
                (x0 * (float)((ww.z >> 0u) & 0xffu) + x1 * (float)((ww.z >> 8u) & 0xffu) +
                 x2 * (float)((ww.z >> 16u) & 0xffu) + x3 * (float)((ww.z >> 24u) & 0xffu)) +
                (x4 * (float)((ww.w >> 0u) & 0xffu) + x5 * (float)((ww.w >> 8u) & 0xffu) +
                 x6 * (float)((ww.w >> 16u) & 0xffu) + x7 * (float)((ww.w >> 24u) & 0xffu));
            const float xsum = (x0 + x1 + x2 + x3) + (x4 + x5 + x6 + x7);
            acc = fmaf(dot, sc, fmaf(xsum, bi, acc));
        }
    }

    const float row_sum = warp_sum(acc);
    if (lane == 0u) {
        const uint64_t out_idx = (uint64_t)batch * p.M + row;
        if (p.out_mode == 0u) {
            ((uint16_t*)(uintptr_t)p.y_addr)[out_idx] = f32_to_bf16(row_sum);
        } else if (p.out_mode == 4u) {
            const float xv = bf16_to_f32(f32_to_bf16(row_sum));
            const float* inj = (const float*)(uintptr_t)p.extra_addr;
            uint16_t* hyp = (uint16_t*)(uintptr_t)p.y_addr;
            const uint64_t hb = (uint64_t)batch * (4u * p.M) + row;
            for (uint32_t c = 0u; c < 4u; ++c) {
                const float hv = bf16_to_f32(hyp[hb + (uint64_t)c * p.M]);
                hyp[hb + (uint64_t)c * p.M] = f32_to_bf16(fmaf(xv, inj[batch * 4u + c], hv));
            }
        } else if (p.out_mode == 1u) {
            ((float*)(uintptr_t)p.y_addr)[out_idx] = row_sum;
        } else {
            const float v = bf16_to_f32(f32_to_bf16(row_sum)) * 0.25f;
            if (p.out_mode == 2u) {
                ((uint16_t*)(uintptr_t)p.y_addr)[out_idx] = f32_to_bf16(v / (1.0f + expf(-v)));
            } else {
                ((float*)(uintptr_t)p.y_addr)[out_idx] = 2.0f / (1.0f + expf(-v));
            }
        }
    }
}

// ============================================================================
// 3. PLE Post (mode 0 = ple_gate+norm_conv, mode 1 = dilated conv1d k=4 d=3)
//    mode 0: Grid (4, S, 1), Block (256, 1, 1)
//    mode 1: Grid (32, 1, 1), Block (256, 1, 1)
// ============================================================================
struct PlePostArgs {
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
};

extern "C" __global__ __launch_bounds__(256)
void qwen4_ple_gate(PlePostArgs p) {
    __shared__ float sg_a[8];
    __shared__ float sg_b[8];
    __shared__ float s_inv_k;
    __shared__ float s_inv_q;
    __shared__ float s_gate;
    __shared__ float s_inv_c;

    const uint32_t tid = threadIdx.x;
    const uint32_t sg = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t c = blockIdx.x;
    const uint32_t s = blockIdx.y;
    const uint32_t hc_base = s * (4u * p.dim) + c * p.dim;
    const uint32_t w_base = c * p.dim;

    const uint16_t* key_in = (const uint16_t*)(uintptr_t)p.a_addr;
    const uint16_t* hyp_in = (const uint16_t*)(uintptr_t)p.b_addr;
    const uint16_t* val_in = (const uint16_t*)(uintptr_t)p.c_addr;
    const uint16_t* nk = (const uint16_t*)(uintptr_t)p.d_addr;
    const uint16_t* nq = (const uint16_t*)(uintptr_t)p.e_addr;
    const uint16_t* nc = (const uint16_t*)(uintptr_t)p.f_addr;

    float sk = 0.0f, sq = 0.0f;
    for (uint32_t i = tid; i < p.dim; i += 256u) {
        const float kv = bf16_to_f32(key_in[hc_base + i]);
        const float qv = bf16_to_f32(hyp_in[hc_base + i]);
        sk += kv * kv;
        sq += qv * qv;
    }
    const float sgk = warp_sum(sk);
    const float sgq = warp_sum(sq);
    if (lane == 0u) { sg_a[sg] = sgk; sg_b[sg] = sgq; }
    __syncthreads();
    if (tid == 0u) {
        float tk = 0.0f, tq = 0.0f;
        for (uint32_t j = 0u; j < 8u; ++j) { tk += sg_a[j]; tq += sg_b[j]; }
        s_inv_k = rsqrtf(tk / (float)p.dim + p.eps);
        s_inv_q = rsqrtf(tq / (float)p.dim + p.eps);
    }
    __syncthreads();

    const float ik = s_inv_k;
    const float iq = s_inv_q;
    float dot_kq = 0.0f;
    for (uint32_t i = tid; i < p.dim; i += 256u) {
        const float kn = bf16_to_f32(f32_to_bf16((bf16_to_f32(key_in[hc_base + i]) * ik) * bf16_to_f32(nk[w_base + i])));
        const float qn = bf16_to_f32(f32_to_bf16((bf16_to_f32(hyp_in[hc_base + i]) * iq) * bf16_to_f32(nq[w_base + i])));
        dot_kq += kn * qn;
    }
    const float sgd = warp_sum(dot_kq);
    if (lane == 0u) sg_a[sg] = sgd;
    __syncthreads();
    if (tid == 0u) {
        float dt = 0.0f;
        for (uint32_t j = 0u; j < 8u; ++j) dt += sg_a[j];
        const float g = dt * rsqrtf((float)p.dim);
        const float sgn = (g > 0.0f) ? 1.0f : ((g < 0.0f) ? -1.0f : 0.0f);
        const float sg_val = sqrtf(fmaxf(fabsf(g), 1e-6f)) * sgn;
        s_gate = 1.0f / (1.0f + expf(-sg_val));
    }
    __syncthreads();

    const float gate = s_gate;
    const uint32_t v_base = s * p.dim;
    uint16_t* gated_out = (uint16_t*)(uintptr_t)p.g_addr;
    float sc_sq = 0.0f;
    for (uint32_t i = tid; i < p.dim; i += 256u) {
        const float gv = bf16_to_f32(f32_to_bf16(gate * bf16_to_f32(val_in[v_base + i])));
        gated_out[hc_base + i] = f32_to_bf16(gv);
        sc_sq += gv * gv;
    }
    const float sgc = warp_sum(sc_sq);
    if (lane == 0u) sg_a[sg] = sgc;
    __syncthreads();
    if (tid == 0u) {
        float tc = 0.0f;
        for (uint32_t j = 0u; j < 8u; ++j) tc += sg_a[j];
        s_inv_c = rsqrtf(tc / (float)p.dim + p.eps);
    }
    __syncthreads();

    const float ic = s_inv_c;
    uint16_t* conv_out = (uint16_t*)(uintptr_t)p.h_addr;
    for (uint32_t i = tid; i < p.dim; i += 256u) {
        const float gv = bf16_to_f32(gated_out[hc_base + i]);
        conv_out[hc_base + i] = f32_to_bf16((gv * ic) * bf16_to_f32(nc[w_base + i]));
    }
}

extern "C" __global__ __launch_bounds__(256)
void qwen4_ple_conv(PlePostArgs p) {
    const uint32_t ch = blockIdx.x * 256u + threadIdx.x;
    if (ch >= p.dim) return;
    const uint32_t C = p.dim;
    uint16_t* st = (uint16_t*)(uintptr_t)p.e_addr;
    float st0 = bf16_to_f32(st[0u * C + ch]);
    float st1 = bf16_to_f32(st[1u * C + ch]);
    float st2 = bf16_to_f32(st[2u * C + ch]);
    float st3 = bf16_to_f32(st[3u * C + ch]);
    float st4 = bf16_to_f32(st[4u * C + ch]);
    float st5 = bf16_to_f32(st[5u * C + ch]);
    float st6 = bf16_to_f32(st[6u * C + ch]);
    float st7 = bf16_to_f32(st[7u * C + ch]);
    float st8 = bf16_to_f32(st[8u * C + ch]);

    const bool save_hist = (p.f_addr != 0ull);
    uint16_t* hb = (uint16_t*)(uintptr_t)p.f_addr;
    if (save_hist) {
        hb[0u * C + ch] = f32_to_bf16(st0);
        hb[1u * C + ch] = f32_to_bf16(st1);
        hb[2u * C + ch] = f32_to_bf16(st2);
        hb[3u * C + ch] = f32_to_bf16(st3);
        hb[4u * C + ch] = f32_to_bf16(st4);
        hb[5u * C + ch] = f32_to_bf16(st5);
        hb[6u * C + ch] = f32_to_bf16(st6);
        hb[7u * C + ch] = f32_to_bf16(st7);
        hb[8u * C + ch] = f32_to_bf16(st8);
    }

    const uint16_t* cw = (const uint16_t*)(uintptr_t)p.d_addr;
    const float w0 = bf16_to_f32(cw[ch * 4u + 0u]);
    const float w1 = bf16_to_f32(cw[ch * 4u + 1u]);
    const float w2 = bf16_to_f32(cw[ch * 4u + 2u]);
    const float w3 = bf16_to_f32(cw[ch * 4u + 3u]);

    const uint16_t* cin = (const uint16_t*)(uintptr_t)p.a_addr;
    const uint16_t* gated = (const uint16_t*)(uintptr_t)p.b_addr;
    uint16_t* hyp = (uint16_t*)(uintptr_t)p.c_addr;

    for (uint32_t s = 0u; s < p.S; ++s) {
        const uint16_t raw = cin[s * C + ch];
        const float x = bf16_to_f32(raw);
        if (save_hist) hb[(9u + s) * C + ch] = raw;
        const float csum = st0 * w0 + st3 * w1 + st6 * w2 + x * w3;
        const float c_silu = csum / (1.0f + expf(-csum));
        const float ple_val = bf16_to_f32(gated[s * C + ch]) + c_silu;
        const float hv = bf16_to_f32(hyp[s * C + ch]);
        hyp[s * C + ch] = f32_to_bf16(hv + ple_val);
        st0 = st1; st1 = st2; st2 = st3; st3 = st4;
        st4 = st5; st5 = st6; st6 = st7; st7 = st8;
        st8 = x;
    }
    st[0u * C + ch] = f32_to_bf16(st0);
    st[1u * C + ch] = f32_to_bf16(st1);
    st[2u * C + ch] = f32_to_bf16(st2);
    st[3u * C + ch] = f32_to_bf16(st3);
    st[4u * C + ch] = f32_to_bf16(st4);
    st[5u * C + ch] = f32_to_bf16(st5);
    st[6u * C + ch] = f32_to_bf16(st6);
    st[7u * C + ch] = f32_to_bf16(st7);
    st[8u * C + ch] = f32_to_bf16(st8);
}

// ============================================================================
// 4. Super-Fused Hyper-Connection RMSNorm + Down-Proj + Inject-Proj
//    Grid: (has_inject ? 65 : 64, S, 1), Block: (128, 1, 1)
// ============================================================================
struct HcNormDownArgs {
    uint64_t hyper_addr;
    uint64_t hc_norm_addr;
    uint64_t hc_normed_addr;
    uint64_t down_w_addr;
    uint64_t down_s_addr;
    uint64_t down_b_addr;
    uint64_t down_out_addr;
    uint64_t inj_w_addr;
    uint64_t inj_s_addr;
    uint64_t inj_b_addr;
    uint64_t inj_out_addr;
    float eps;
    uint32_t _pad0;
};

#define SN_SWIZ(i) ((i) ^ (((i) >> 3u) & 1u))

extern "C" __global__ __launch_bounds__(128)
void qwen4_hc_norm_down(HcNormDownArgs p) {
    __shared__ uint4 s_norm[1024];

    const uint32_t wg = blockIdx.x;
    const uint32_t s = blockIdx.y;
    const uint32_t sg = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;

    const uint4* hyp_v4 = (const uint4*)(uintptr_t)p.hyper_addr;
    const uint4* nw_v4 = (const uint4*)(uintptr_t)p.hc_norm_addr;
    const uint32_t s_hyp_base = s * 1024u + sg * 256u;
    const uint32_t nw_base = sg * 256u;

    float sum_sq = 0.0f;
    for (uint32_t vi = lane; vi < 256u; vi += 32u) {
        const uint4 xv = hyp_v4[s_hyp_base + vi];
        const float f0 = __uint_as_float((xv.x & 0xffffu) << 16u);
        const float f1 = __uint_as_float(xv.x & 0xffff0000u);
        const float f2 = __uint_as_float((xv.y & 0xffffu) << 16u);
        const float f3 = __uint_as_float(xv.y & 0xffff0000u);
        const float f4 = __uint_as_float((xv.z & 0xffffu) << 16u);
        const float f5 = __uint_as_float(xv.z & 0xffff0000u);
        const float f6 = __uint_as_float((xv.w & 0xffffu) << 16u);
        const float f7 = __uint_as_float(xv.w & 0xffff0000u);
        sum_sq += (f0*f0 + f1*f1) + (f2*f2 + f3*f3) + (f4*f4 + f5*f5) + (f6*f6 + f7*f7);
    }
    const float inv_r = rsqrtf(warp_sum(sum_sq) * (1.0f / 2048.0f) + p.eps);

    const bool write_global = (wg == 0u);
    uint4* norm_out_v4 = (uint4*)(uintptr_t)p.hc_normed_addr;
    const uint32_t sm_base = sg * 256u;
    for (uint32_t vi = lane; vi < 256u; vi += 32u) {
        const uint4 xv = hyp_v4[s_hyp_base + vi];
        const uint4 wv = __ldg(&nw_v4[nw_base + vi]);
        const uint4 nv = make_uint4(
            pack2_bf16((__uint_as_float((xv.x & 0xffffu) << 16u) * inv_r) * __uint_as_float((wv.x & 0xffffu) << 16u),
                       (__uint_as_float(xv.x & 0xffff0000u)      * inv_r) * __uint_as_float(wv.x & 0xffff0000u)),
            pack2_bf16((__uint_as_float((xv.y & 0xffffu) << 16u) * inv_r) * __uint_as_float((wv.y & 0xffffu) << 16u),
                       (__uint_as_float(xv.y & 0xffff0000u)      * inv_r) * __uint_as_float(wv.y & 0xffff0000u)),
            pack2_bf16((__uint_as_float((xv.z & 0xffffu) << 16u) * inv_r) * __uint_as_float((wv.z & 0xffffu) << 16u),
                       (__uint_as_float(xv.z & 0xffff0000u)      * inv_r) * __uint_as_float(wv.z & 0xffff0000u)),
            pack2_bf16((__uint_as_float((xv.w & 0xffffu) << 16u) * inv_r) * __uint_as_float((wv.w & 0xffffu) << 16u),
                       (__uint_as_float(xv.w & 0xffff0000u)      * inv_r) * __uint_as_float(wv.w & 0xffff0000u))
        );
        s_norm[SN_SWIZ(sm_base + vi)] = nv;
        if (write_global) norm_out_v4[s_hyp_base + vi] = nv;
    }
    __syncthreads();

    const bool is_inj = (wg == 64u);
    const uint32_t row = is_inj ? sg : (wg * 4u + sg);
    const uint4* w_v4 = (const uint4*)(uintptr_t)(is_inj ? p.inj_w_addr : p.down_w_addr);
    const uint16_t* s_buf = (const uint16_t*)(uintptr_t)(is_inj ? p.inj_s_addr : p.down_s_addr);
    const uint16_t* b_buf = (const uint16_t*)(uintptr_t)(is_inj ? p.inj_b_addr : p.down_b_addr);

    const uint32_t w_base = row * 512u;
    const uint32_t g_base = row * 128u;
    float acc = 0.0f;
    for (uint32_t vi = lane; vi < 512u; vi += 32u) {
        const uint4 ww = __ldg(&w_v4[w_base + vi]);
        const uint32_t g = vi >> 2u;
        const float sc = bf16_to_f32(__ldg(&s_buf[g_base + g]));
        const float bi = bf16_to_f32(__ldg(&b_buf[g_base + g]));
        const uint32_t xi = vi << 1u;
        {
            const uint4 xv0 = s_norm[SN_SWIZ(xi)];
            float x0 = __uint_as_float(xv0.x << 16u), x1 = __uint_as_float(xv0.x & 0xffff0000u);
            float x2 = __uint_as_float(xv0.y << 16u), x3 = __uint_as_float(xv0.y & 0xffff0000u);
            const float d_a = x0 * (float)((ww.x >> 0u) & 0xffu) + x1 * (float)((ww.x >> 8u) & 0xffu)
                            + x2 * (float)((ww.x >> 16u) & 0xffu) + x3 * (float)((ww.x >> 24u) & 0xffu);
            const float s_a = x0 + x1 + x2 + x3;
            x0 = __uint_as_float(xv0.z << 16u); x1 = __uint_as_float(xv0.z & 0xffff0000u);
            x2 = __uint_as_float(xv0.w << 16u); x3 = __uint_as_float(xv0.w & 0xffff0000u);
            const float d_b = x0 * (float)((ww.y >> 0u) & 0xffu) + x1 * (float)((ww.y >> 8u) & 0xffu)
                            + x2 * (float)((ww.y >> 16u) & 0xffu) + x3 * (float)((ww.y >> 24u) & 0xffu);
            const float s_b = x0 + x1 + x2 + x3;
            acc = fmaf(d_a + d_b, sc, fmaf(s_a + s_b, bi, acc));
        }
        {
            const uint4 xv1 = s_norm[SN_SWIZ(xi + 1u)];
            float x0 = __uint_as_float(xv1.x << 16u), x1 = __uint_as_float(xv1.x & 0xffff0000u);
            float x2 = __uint_as_float(xv1.y << 16u), x3 = __uint_as_float(xv1.y & 0xffff0000u);
            const float d_a = x0 * (float)((ww.z >> 0u) & 0xffu) + x1 * (float)((ww.z >> 8u) & 0xffu)
                            + x2 * (float)((ww.z >> 16u) & 0xffu) + x3 * (float)((ww.z >> 24u) & 0xffu);
            const float s_a = x0 + x1 + x2 + x3;
            x0 = __uint_as_float(xv1.z << 16u); x1 = __uint_as_float(xv1.z & 0xffff0000u);
            x2 = __uint_as_float(xv1.w << 16u); x3 = __uint_as_float(xv1.w & 0xffff0000u);
            const float d_b = x0 * (float)((ww.w >> 0u) & 0xffu) + x1 * (float)((ww.w >> 8u) & 0xffu)
                            + x2 * (float)((ww.w >> 16u) & 0xffu) + x3 * (float)((ww.w >> 24u) & 0xffu);
            const float s_b = x0 + x1 + x2 + x3;
            acc = fmaf(d_a + d_b, sc, fmaf(s_a + s_b, bi, acc));
        }
    }

    const float row_sum = warp_sum(acc);
    if (lane == 0u) {
        const float v = bf16_to_f32(f32_to_bf16(row_sum)) * 0.25f;
        if (is_inj) {
            ((float*)(uintptr_t)p.inj_out_addr)[s * 4u + row] = 2.0f / (1.0f + expf(-v));
        } else {
            ((uint16_t*)(uintptr_t)p.down_out_addr)[s * 256u + row] = f32_to_bf16(v / (1.0f + expf(-v)));
        }
    }
}

// ============================================================================
// 4b. High-SM Discrete GPU Zero-Smem Split-K=8 HC Down + Inject
//     Grid: (has_inject ? 260 : 256, S, 1), Block: (256, 1, 1)
// ============================================================================
static __device__ __forceinline__ float sq8_u4(uint4 v) {
    const float f0 = __uint_as_float(v.x << 16u), f1 = __uint_as_float(v.x & 0xffff0000u);
    const float f2 = __uint_as_float(v.y << 16u), f3 = __uint_as_float(v.y & 0xffff0000u);
    const float f4 = __uint_as_float(v.z << 16u), f5 = __uint_as_float(v.z & 0xffff0000u);
    const float f6 = __uint_as_float(v.w << 16u), f7 = __uint_as_float(v.w & 0xffff0000u);
    return ((f0*f0 + f1*f1) + (f2*f2 + f3*f3)) + ((f4*f4 + f5*f5) + (f6*f6 + f7*f7));
}

static __device__ __forceinline__ uint4 norm8_u4(uint4 xv, uint4 wv, float inv_r) {
    return make_uint4(
        pack2_bf16((__uint_as_float(xv.x << 16u) * inv_r) * __uint_as_float(wv.x << 16u),
                   (__uint_as_float(xv.x & 0xffff0000u) * inv_r) * __uint_as_float(wv.x & 0xffff0000u)),
        pack2_bf16((__uint_as_float(xv.y << 16u) * inv_r) * __uint_as_float(wv.y << 16u),
                   (__uint_as_float(xv.y & 0xffff0000u) * inv_r) * __uint_as_float(wv.y & 0xffff0000u)),
        pack2_bf16((__uint_as_float(xv.z << 16u) * inv_r) * __uint_as_float(wv.z << 16u),
                   (__uint_as_float(xv.z & 0xffff0000u) * inv_r) * __uint_as_float(wv.z & 0xffff0000u)),
        pack2_bf16((__uint_as_float(xv.w << 16u) * inv_r) * __uint_as_float(wv.w << 16u),
                   (__uint_as_float(xv.w & 0xffff0000u) * inv_r) * __uint_as_float(wv.w & 0xffff0000u))
    );
}

extern "C" __global__ __launch_bounds__(256)
void qwen4_hc_norm_down_d(HcNormDownArgs p) {
    __shared__ float s_sg[8];
    __shared__ float s_ss[8];

    const uint32_t wg = blockIdx.x;
    const uint32_t s = blockIdx.y;
    const uint32_t sg = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;

    const bool is_inj = (wg >= 256u);
    const uint32_t row = is_inj ? (wg - 256u) : wg;

    const uint4* w_v4 = (const uint4*)(uintptr_t)(is_inj ? p.inj_w_addr : p.down_w_addr);
    const uint16_t* s_buf = (const uint16_t*)(uintptr_t)(is_inj ? p.inj_s_addr : p.down_s_addr);
    const uint16_t* b_buf = (const uint16_t*)(uintptr_t)(is_inj ? p.inj_b_addr : p.down_b_addr);

    const uint32_t x_base = s * 1024u;
    const uint32_t w_base = row * 512u;
    const uint32_t g_base = row * 128u;
    const uint32_t vi0 = sg * 64u + lane;
    const uint32_t vi1 = vi0 + 32u;

    // Issue BOTH weight loads FIRST so RMSNorm executes in the GDDR7 latency shadow;
    // keep scale/bias loads after norm to avoid register pressure spill on sm_86 default-math!
    const uint4 ww0 = __ldg(&w_v4[w_base + vi0]);
    const uint4 ww1 = __ldg(&w_v4[w_base + vi1]);

    const uint32_t xo0 = vi0 << 1u;
    const uint32_t xo1 = vi1 << 1u;

    uint4 x0a, x0b, x1a, x1b;
    if (p.hyper_addr != 0ull) {
        const uint4* hyp_v4 = (const uint4*)(uintptr_t)p.hyper_addr;
        const uint4 h0a = hyp_v4[x_base + xo0];
        const uint4 h0b = hyp_v4[x_base + xo0 + 1u];
        const uint4 h1a = hyp_v4[x_base + xo1];
        const uint4 h1b = hyp_v4[x_base + xo1 + 1u];

        const float ws = warp_sum((sq8_u4(h0a) + sq8_u4(h0b)) + (sq8_u4(h1a) + sq8_u4(h1b)));
        if (lane == 0u) s_ss[sg] = ws;
        __syncthreads();

        const uint32_t c_pair = sg & ~1u;
        const float inv_r = rsqrtf((s_ss[c_pair] + s_ss[c_pair + 1u]) * (1.0f / 2048.0f) + p.eps);
        const uint4* nw_v4 = (const uint4*)(uintptr_t)p.hc_norm_addr;
        x0a = norm8_u4(h0a, __ldg(&nw_v4[xo0]),      inv_r);
        x0b = norm8_u4(h0b, __ldg(&nw_v4[xo0 + 1u]), inv_r);
        x1a = norm8_u4(h1a, __ldg(&nw_v4[xo1]),      inv_r);
        x1b = norm8_u4(h1b, __ldg(&nw_v4[xo1 + 1u]), inv_r);
        if (wg == 0u) {
            uint4* out_n = (uint4*)(uintptr_t)p.hc_normed_addr;
            out_n[x_base + xo0]      = x0a;
            out_n[x_base + xo0 + 1u] = x0b;
            out_n[x_base + xo1]      = x1a;
            out_n[x_base + xo1 + 1u] = x1b;
        }
    } else {
        const uint4* x_v4 = (const uint4*)(uintptr_t)p.hc_normed_addr;
        x0a = x_v4[x_base + xo0];
        x0b = x_v4[x_base + xo0 + 1u];
        x1a = x_v4[x_base + xo1];
        x1b = x_v4[x_base + xo1 + 1u];
    }

    const uint32_t g0 = vi0 >> 2u;
    const uint32_t g1 = vi1 >> 2u;
    const float sc0 = bf16_to_f32(__ldg(&s_buf[g_base + g0]));
    const float bi0 = bf16_to_f32(__ldg(&b_buf[g_base + g0]));
    const float sc1 = bf16_to_f32(__ldg(&s_buf[g_base + g1]));
    const float bi1 = bf16_to_f32(__ldg(&b_buf[g_base + g1]));
    float acc = 0.0f;
#define HC_D_STEP(WW, SC, BI, XV0, XV1) do { \
    { \
        const uint4 xv0 = (XV0); \
        float x0 = __uint_as_float(xv0.x << 16u), x1 = __uint_as_float(xv0.x & 0xffff0000u); \
        float x2 = __uint_as_float(xv0.y << 16u), x3 = __uint_as_float(xv0.y & 0xffff0000u); \
        const float d_a = x0 * (float)(((WW).x >> 0u) & 0xffu) + x1 * (float)(((WW).x >> 8u) & 0xffu) \
                        + x2 * (float)(((WW).x >> 16u) & 0xffu) + x3 * (float)(((WW).x >> 24u) & 0xffu); \
        const float s_a = x0 + x1 + x2 + x3; \
        x0 = __uint_as_float(xv0.z << 16u); x1 = __uint_as_float(xv0.z & 0xffff0000u); \
        x2 = __uint_as_float(xv0.w << 16u); x3 = __uint_as_float(xv0.w & 0xffff0000u); \
        const float d_b = x0 * (float)(((WW).y >> 0u) & 0xffu) + x1 * (float)(((WW).y >> 8u) & 0xffu) \
                        + x2 * (float)(((WW).y >> 16u) & 0xffu) + x3 * (float)(((WW).y >> 24u) & 0xffu); \
        const float s_b = x0 + x1 + x2 + x3; \
        acc = fmaf(d_a + d_b, (SC), fmaf(s_a + s_b, (BI), acc)); \
    } \
    { \
        const uint4 xv1 = (XV1); \
        float x0 = __uint_as_float(xv1.x << 16u), x1 = __uint_as_float(xv1.x & 0xffff0000u); \
        float x2 = __uint_as_float(xv1.y << 16u), x3 = __uint_as_float(xv1.y & 0xffff0000u); \
        const float d_a = x0 * (float)(((WW).z >> 0u) & 0xffu) + x1 * (float)(((WW).z >> 8u) & 0xffu) \
                        + x2 * (float)(((WW).z >> 16u) & 0xffu) + x3 * (float)(((WW).z >> 24u) & 0xffu); \
        const float s_a = x0 + x1 + x2 + x3; \
        x0 = __uint_as_float(xv1.z << 16u); x1 = __uint_as_float(xv1.z & 0xffff0000u); \
        x2 = __uint_as_float(xv1.w << 16u); x3 = __uint_as_float(xv1.w & 0xffff0000u); \
        const float d_b = x0 * (float)(((WW).w >> 0u) & 0xffu) + x1 * (float)(((WW).w >> 8u) & 0xffu) \
                        + x2 * (float)(((WW).w >> 16u) & 0xffu) + x3 * (float)(((WW).w >> 24u) & 0xffu); \
        const float s_b = x0 + x1 + x2 + x3; \
        acc = fmaf(d_a + d_b, (SC), fmaf(s_a + s_b, (BI), acc)); \
    } \
} while (0)
    HC_D_STEP(ww0, sc0, bi0, x0a, x0b);
    HC_D_STEP(ww1, sc1, bi1, x1a, x1b);
#undef HC_D_STEP

    const float sg_sum = warp_sum(acc);
    if (lane == 0u) s_sg[sg] = sg_sum;
    __syncthreads();

    if (threadIdx.x == 0u) {
        const float row_sum = ((s_sg[0] + s_sg[1]) + (s_sg[2] + s_sg[3])) + ((s_sg[4] + s_sg[5]) + (s_sg[6] + s_sg[7]));
        const float v = bf16_to_f32(f32_to_bf16(row_sum)) * 0.25f;
        if (is_inj) {
            ((float*)(uintptr_t)p.inj_out_addr)[s * 4u + row] = 2.0f / (1.0f + expf(-v));
        } else {
            ((uint16_t*)(uintptr_t)p.down_out_addr)[s * 256u + row] = f32_to_bf16(v / (1.0f + expf(-v)));
        }
    }
}

// ============================================================================
// 5. Fused HC Group RMSNorm (mode 0) + Up-Proj + Sigmoid * Normed + Mean4 (mode 1)
//    mode 0: Grid (4, S, 1), Block (128, 1, 1)
//    mode 1: Grid (ceil(dim/4), S, 1), Block (128, 1, 1) (4-stream parallel weight load!)
// ============================================================================
struct HcFuseArgs {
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
};

extern "C" __global__ __launch_bounds__(128)
void qwen4_hc_fuse(HcFuseArgs p) {
    __shared__ float sg_sq[4];
    __shared__ float s_inv_rms;

    const uint32_t tid = threadIdx.x;
    const uint32_t sg = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t s = blockIdx.y;

    if (p.mode == 0u) {
        const uint32_t c = blockIdx.x;
        const uint32_t v4_dim = p.dim >> 3u;
        const uint32_t base = s * (4u * v4_dim) + c * v4_dim;
        const uint32_t w_base = c * v4_dim;
        const uint4* h_v4 = (const uint4*)(uintptr_t)p.a_addr;
        const uint4 h0 = h_v4[base + tid];
        const uint4 h1 = h_v4[base + tid + 128u];

        const float a0 = __uint_as_float((h0.x & 0xffffu) << 16u), a1 = __uint_as_float(h0.x & 0xffff0000u);
        const float a2 = __uint_as_float((h0.y & 0xffffu) << 16u), a3 = __uint_as_float(h0.y & 0xffff0000u);
        const float a4 = __uint_as_float((h0.z & 0xffffu) << 16u), a5 = __uint_as_float(h0.z & 0xffff0000u);
        const float a6 = __uint_as_float((h0.w & 0xffffu) << 16u), a7 = __uint_as_float(h0.w & 0xffff0000u);
        const float b0 = __uint_as_float((h1.x & 0xffffu) << 16u), b1 = __uint_as_float(h1.x & 0xffff0000u);
        const float b2 = __uint_as_float((h1.y & 0xffffu) << 16u), b3 = __uint_as_float(h1.y & 0xffff0000u);
        const float b4 = __uint_as_float((h1.z & 0xffffu) << 16u), b5 = __uint_as_float(h1.z & 0xffff0000u);
        const float b6 = __uint_as_float((h1.w & 0xffffu) << 16u), b7 = __uint_as_float(h1.w & 0xffff0000u);

        const float sum_sq = ((a0*a0 + a1*a1) + (a2*a2 + a3*a3)) + ((a4*a4 + a5*a5) + (a6*a6 + a7*a7))
                           + ((b0*b0 + b1*b1) + (b2*b2 + b3*b3)) + ((b4*b4 + b5*b5) + (b6*b6 + b7*b7));
        const float ws = warp_sum(sum_sq);
        if (lane == 0u) sg_sq[sg] = ws;
        __syncthreads();
        if (tid == 0u) {
            const float tot = (sg_sq[0] + sg_sq[1]) + (sg_sq[2] + sg_sq[3]);
            s_inv_rms = rsqrtf(tot / (float)p.dim + p.eps);
        }
        __syncthreads();
        const float inv_r = s_inv_rms;
        const uint4* nw = (const uint4*)(uintptr_t)p.b_addr;
        uint4* out_v4 = (uint4*)(uintptr_t)p.c_addr;

        const uint4 w0 = __ldg(&nw[w_base + tid]);
        out_v4[base + tid] = make_uint4(
            pack2_bf16((a0 * inv_r) * __uint_as_float((w0.x & 0xffffu) << 16u), (a1 * inv_r) * __uint_as_float(w0.x & 0xffff0000u)),
            pack2_bf16((a2 * inv_r) * __uint_as_float((w0.y & 0xffffu) << 16u), (a3 * inv_r) * __uint_as_float(w0.y & 0xffff0000u)),
            pack2_bf16((a4 * inv_r) * __uint_as_float((w0.z & 0xffffu) << 16u), (a5 * inv_r) * __uint_as_float(w0.z & 0xffff0000u)),
            pack2_bf16((a6 * inv_r) * __uint_as_float((w0.w & 0xffffu) << 16u), (a7 * inv_r) * __uint_as_float(w0.w & 0xffff0000u))
        );
        const uint4 w1 = __ldg(&nw[w_base + tid + 128u]);
        out_v4[base + tid + 128u] = make_uint4(
            pack2_bf16((b0 * inv_r) * __uint_as_float((w1.x & 0xffffu) << 16u), (b1 * inv_r) * __uint_as_float(w1.x & 0xffff0000u)),
            pack2_bf16((b2 * inv_r) * __uint_as_float((w1.y & 0xffffu) << 16u), (b3 * inv_r) * __uint_as_float(w1.y & 0xffff0000u)),
            pack2_bf16((b4 * inv_r) * __uint_as_float((w1.z & 0xffffu) << 16u), (b5 * inv_r) * __uint_as_float(w1.z & 0xffff0000u)),
            pack2_bf16((b6 * inv_r) * __uint_as_float((w1.w & 0xffffu) << 16u), (b7 * inv_r) * __uint_as_float(w1.w & 0xffff0000u))
        );
    } else if (p.mode == 1u) {
        const uint32_t d = blockIdx.x * 4u + sg;
        if (d >= p.dim) return;

        const uint4 xv = ((const uint4*)(uintptr_t)p.a_addr)[s * 32u + lane];
        const float x0 = __uint_as_float((xv.x & 0xffffu) << 16u);
        const float x1 = __uint_as_float(xv.x & 0xffff0000u);
        const float x2 = __uint_as_float((xv.y & 0xffffu) << 16u);
        const float x3 = __uint_as_float(xv.y & 0xffff0000u);
        const float x4 = __uint_as_float((xv.z & 0xffffu) << 16u);
        const float x5 = __uint_as_float(xv.z & 0xffff0000u);
        const float x6 = __uint_as_float((xv.w & 0xffffu) << 16u);
        const float x7 = __uint_as_float(xv.w & 0xffff0000u);
        const float xsum = (x0 + x1 + x2 + x3) + (x4 + x5 + x6 + x7);

        const uint2* w_v2 = (const uint2*)(uintptr_t)p.b_addr;
        const uint16_t* s_buf = (const uint16_t*)(uintptr_t)p.c_addr;
        const uint16_t* b_buf = (const uint16_t*)(uintptr_t)p.d_addr;
        const uint16_t* norm_buf = (const uint16_t*)(uintptr_t)p.e_addr;
        const uint32_t g = lane >> 3u;

        // Issue ALL 4 streams' weight/scale/bias loads in parallel (1 GDDR7 trip instead of 4!)
        const uint32_t r0 = d;
        const uint32_t r1 = p.dim + d;
        const uint32_t r2 = 2u * p.dim + d;
        const uint32_t r3 = 3u * p.dim + d;
        const uint2 ww0 = __ldg(&w_v2[r0 * 32u + lane]);
        const uint2 ww1 = __ldg(&w_v2[r1 * 32u + lane]);
        const uint2 ww2 = __ldg(&w_v2[r2 * 32u + lane]);
        const uint2 ww3 = __ldg(&w_v2[r3 * 32u + lane]);
        const float sc0 = bf16_to_f32(__ldg(&s_buf[r0 * 4u + g])), bi0 = bf16_to_f32(__ldg(&b_buf[r0 * 4u + g]));
        const float sc1 = bf16_to_f32(__ldg(&s_buf[r1 * 4u + g])), bi1 = bf16_to_f32(__ldg(&b_buf[r1 * 4u + g]));
        const float sc2 = bf16_to_f32(__ldg(&s_buf[r2 * 4u + g])), bi2 = bf16_to_f32(__ldg(&b_buf[r2 * 4u + g]));
        const float sc3 = bf16_to_f32(__ldg(&s_buf[r3 * 4u + g])), bi3 = bf16_to_f32(__ldg(&b_buf[r3 * 4u + g]));

        float mixed_acc = 0.0f;
#define HC_UP_CH(WW, SC, BI, ROW) do { \
            const float dot_a = x0 * (float)(((WW).x >> 0u) & 0xffu) + x1 * (float)(((WW).x >> 8u) & 0xffu) \
                              + x2 * (float)(((WW).x >> 16u) & 0xffu) + x3 * (float)(((WW).x >> 24u) & 0xffu); \
            const float dot_b = x4 * (float)(((WW).y >> 0u) & 0xffu) + x5 * (float)(((WW).y >> 8u) & 0xffu) \
                              + x6 * (float)(((WW).y >> 16u) & 0xffu) + x7 * (float)(((WW).y >> 24u) & 0xffu); \
            const float dot = dot_a + dot_b; \
            const float u_val = warp_sum(fmaf(dot, (SC), xsum * (BI))); \
            if (lane == 0u) { \
                const float u_bf = bf16_to_f32(f32_to_bf16(u_val)); \
                const float sig_u = 1.0f / (1.0f + expf(-u_bf)); \
                const float n_val = bf16_to_f32(norm_buf[s * (4u * p.dim) + (ROW)]); \
                mixed_acc = fmaf(sig_u, n_val, mixed_acc); \
            } \
        } while (0)
        HC_UP_CH(ww0, sc0, bi0, r0);
        HC_UP_CH(ww1, sc1, bi1, r1);
        HC_UP_CH(ww2, sc2, bi2, r2);
        HC_UP_CH(ww3, sc3, bi3, r3);
#undef HC_UP_CH
        if (lane == 0u) {
            ((uint16_t*)(uintptr_t)p.f_addr)[s * p.dim + d] = f32_to_bf16(mixed_acc * 0.25f);
        }
    } else if (p.mode == 2u) {
        // Combine pre-computed HC up projection (a_addr: bf16 [S, 4*dim]) with hc_normed (e_addr: bf16 [S, 4*dim]) -> mixed (f_addr: bf16 [S, dim])
        // Grid: (ceil(dim/128), S, 1), Block: (128, 1, 1)
        const uint32_t d = blockIdx.x * 128u + tid;
        if (d >= p.dim) return;
        const uint16_t* up_buf = (const uint16_t*)(uintptr_t)p.a_addr;
        const uint16_t* norm_buf = (const uint16_t*)(uintptr_t)p.e_addr;
        const uint32_t base = s * (4u * p.dim) + d;
        float acc = 0.0f;
        #pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
            const uint32_t off = base + c * p.dim;
            const float u = bf16_to_f32(up_buf[off]);
            const float n = bf16_to_f32(norm_buf[off]);
            acc = fmaf(1.0f / (1.0f + expf(-u)), n, acc);
        }
        ((uint16_t*)(uintptr_t)p.f_addr)[s * p.dim + d] = f32_to_bf16(acc * 0.25f);
    }
}

// ============================================================================
// 6. GDN Fused Conv1d (k=4) + SiLU + Q/K L2 Normalize (mode 2)
//    Grid: (64, 1, 1), Block: (128, 1, 1)
// ============================================================================
struct GdnConvArgs {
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
};

extern "C" __global__ __launch_bounds__(128)
void qwen4_gdn_conv(GdnConvArgs p) {
    __shared__ float sg_sq[4];
    const uint32_t wg = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t sg = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t c = wg * 128u + tid;
    if (c >= p.C) return;

    uint16_t* st = (uint16_t*)(uintptr_t)p.state_addr;
    float s0 = bf16_to_f32(st[0u * p.C + c]);
    float s1 = bf16_to_f32(st[1u * p.C + c]);
    float s2 = bf16_to_f32(st[2u * p.C + c]);

    const bool save_hist = (p.hist_addr != 0ull);
    uint16_t* hb = (uint16_t*)(uintptr_t)p.hist_addr;
    if (save_hist) {
        hb[0u * p.C + c] = f32_to_bf16(s0);
        hb[1u * p.C + c] = f32_to_bf16(s1);
        hb[2u * p.C + c] = f32_to_bf16(s2);
    }

    const uint2 wv = __ldg(&((const uint2*)(uintptr_t)p.w_addr)[c]);
    const float w0 = __uint_as_float((wv.x & 0xffffu) << 16u);
    const float w1 = __uint_as_float(wv.x & 0xffff0000u);
    const float w2 = __uint_as_float((wv.y & 0xffffu) << 16u);
    const float w3 = __uint_as_float(wv.y & 0xffff0000u);

    const uint16_t* xb = (const uint16_t*)(uintptr_t)p.x_addr;
    uint16_t* ob = (uint16_t*)(uintptr_t)p.out_addr;
    const bool do_norm = (wg < 32u);
    const float head_scale = (wg < 16u) ? 0.08838834764831845f : 1.0f;

    for (uint32_t s = 0u; s < p.S; ++s) {
        const uint16_t raw = xb[s * p.C + c];
        const float x = bf16_to_f32(raw);
        if (save_hist) hb[(3u + s) * p.C + c] = raw;
        const float csum = s0 * w0 + s1 * w1 + s2 * w2 + x * w3;
        const float y = csum / (1.0f + expf(-csum));
        const uint16_t y_b16 = f32_to_bf16(y);

        if (do_norm) {
            const float yf = bf16_to_f32(y_b16);
            const float wsum = warp_sum(yf * yf);
            if (lane == 0u) sg_sq[sg] = wsum;
            __syncthreads();
            const float sum_sq = sg_sq[0] + sg_sq[1] + sg_sq[2] + sg_sq[3];
            const float sc = rsqrtf(sum_sq + p.eps) * head_scale;
            ob[s * p.C + c] = f32_to_bf16(yf * sc);
            __syncthreads();
        } else {
            ob[s * p.C + c] = y_b16;
        }
        s0 = s1; s1 = s2; s2 = x;
    }

    st[0u * p.C + c] = f32_to_bf16(s0);
    st[1u * p.C + c] = f32_to_bf16(s1);
    st[2u * p.C + c] = f32_to_bf16(s2);
}

// ============================================================================
// 7. GDN Recurrence (4 dv rows/warp, float4 state loads/stores + optional fused rmsnorm_gated!)
//    Grid: (8, 32, 1), Block: (128, 1, 1)
// ============================================================================
struct GdnDeltaArgs {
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
    uint32_t flags; // bit 0: write_y, bit 1: write_state, bit 2: fuse_rmsnorm_gated
    float eps;
    uint32_t _pad0;
};

extern "C" __global__ __launch_bounds__(128)
void qwen4_gdn_delta(GdnDeltaArgs p) {
    __shared__ float s_sg_sq[16][4];
    __shared__ uint32_t s_is_last;

    const uint32_t sg = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t dv0 = (blockIdx.x * 4u + sg) * 4u;
    const uint32_t hv = blockIdx.y;
    const uint32_t hk = hv >> 1u;

    const float4* st_in = (const float4*)(uintptr_t)p.state_addr;
    const uint32_t st0 = (hv * 128u + dv0) * 32u + lane;
    float4 a = st_in[st0 +  0u];
    float4 b = st_in[st0 + 32u];
    float4 c = st_in[st0 + 64u];
    float4 d = st_in[st0 + 96u];

    float neg_exp_A_l0 = 0.0f, dt_b_l0 = 0.0f;
    if (lane == 0u) {
        neg_exp_A_l0 = -expf(bf16_to_f32(((const uint16_t*)(uintptr_t)p.A_log_addr)[hv]));
        dt_b_l0 = bf16_to_f32(((const uint16_t*)(uintptr_t)p.dt_bias_addr)[hv]);
    }
    const float neg_exp_A = __shfl_sync(0xffffffffu, neg_exp_A_l0, 0);
    const float dt_b = __shfl_sync(0xffffffffu, dt_b_l0, 0);

    const uint2* qkv_v2 = (const uint2*)(uintptr_t)p.qkv_addr;
    const uint16_t* a_buf = (const uint16_t*)(uintptr_t)p.a_addr;
    const uint16_t* b_buf = (const uint16_t*)(uintptr_t)p.b_addr;
    uint2* y_v2 = (uint2*)(uintptr_t)p.y_addr;
    const bool do_y = (p.flags & 1u) != 0u;
    const bool do_st = (p.flags & 2u) != 0u;
    const bool do_norm = ((p.flags & 4u) != 0u) && do_y;

    const uint32_t q_v2_off = hk * 32u + lane;
    const uint32_t k_v2_off = 512u + hk * 32u + lane;
    const uint32_t v_v2_off = 1024u + hv * 32u + (dv0 >> 2u);
    const uint32_t y_v2_off = hv * 32u + (dv0 >> 2u);

    if (do_norm && p.S > 16u) return;

    float g_block = 0.0f, beta_block = 0.0f;
    for (uint32_t t = 0u; t < p.S; ++t) {
        const uint32_t sub_t = t & 31u;
        if (sub_t == 0u) {
            const uint32_t tj = t + lane;
            if (tj < p.S) {
                const float av = bf16_to_f32(a_buf[tj * 32u + hv]) + dt_b;
                const float sp = (av > 20.0f) ? av : log1pf(expf(av));
                g_block = expf(neg_exp_A * sp);
                const float bv = bf16_to_f32(b_buf[tj * 32u + hv]);
                beta_block = 1.0f / (1.0f + expf(-bv));
            }
        }
        const float g = __shfl_sync(0xffffffffu, g_block, sub_t);
        const float beta = __shfl_sync(0xffffffffu, beta_block, sub_t);

        const uint32_t t_v2 = t * 2048u;
        const uint2 kv = qkv_v2[t_v2 + k_v2_off];
        const uint2 vv = qkv_v2[t_v2 + v_v2_off];
        const uint2 qv = do_y ? qkv_v2[t_v2 + q_v2_off] : make_uint2(0u, 0u);

        const float k0 = __uint_as_float((kv.x & 0xffffu) << 16u);
        const float k1 = __uint_as_float(kv.x & 0xffff0000u);
        const float k2 = __uint_as_float((kv.y & 0xffffu) << 16u);
        const float k3 = __uint_as_float(kv.y & 0xffff0000u);

        const float v0 = __uint_as_float((vv.x & 0xffffu) << 16u);
        const float v1 = __uint_as_float(vv.x & 0xffff0000u);
        const float v2 = __uint_as_float((vv.y & 0xffffu) << 16u);
        const float v3 = __uint_as_float(vv.y & 0xffff0000u);

        a.x *= g; a.y *= g; a.z *= g; a.w *= g;
        b.x *= g; b.y *= g; b.z *= g; b.w *= g;
        c.x *= g; c.y *= g; c.z *= g; c.w *= g;
        d.x *= g; d.y *= g; d.z *= g; d.w *= g;

        const float da = (v0 - warp_sum(a.x*k0 + a.y*k1 + a.z*k2 + a.w*k3)) * beta;
        const float db = (v1 - warp_sum(b.x*k0 + b.y*k1 + b.z*k2 + b.w*k3)) * beta;
        const float dc = (v2 - warp_sum(c.x*k0 + c.y*k1 + c.z*k2 + c.w*k3)) * beta;
        const float dd = (v3 - warp_sum(d.x*k0 + d.y*k1 + d.z*k2 + d.w*k3)) * beta;

        a.x = fmaf(k0, da, a.x); a.y = fmaf(k1, da, a.y); a.z = fmaf(k2, da, a.z); a.w = fmaf(k3, da, a.w);
        b.x = fmaf(k0, db, b.x); b.y = fmaf(k1, db, b.y); b.z = fmaf(k2, db, b.z); b.w = fmaf(k3, db, b.w);
        c.x = fmaf(k0, dc, c.x); c.y = fmaf(k1, dc, c.y); c.z = fmaf(k2, dc, c.z); c.w = fmaf(k3, dc, c.w);
        d.x = fmaf(k0, dd, d.x); d.y = fmaf(k1, dd, d.y); d.z = fmaf(k2, dd, d.z); d.w = fmaf(k3, dd, d.w);

        if (do_y) {
            const float q0 = __uint_as_float((qv.x & 0xffffu) << 16u);
            const float q1 = __uint_as_float(qv.x & 0xffff0000u);
            const float q2 = __uint_as_float((qv.y & 0xffffu) << 16u);
            const float q3 = __uint_as_float(qv.y & 0xffff0000u);
            const float ya = warp_sum(a.x*q0 + a.y*q1 + a.z*q2 + a.w*q3);
            const float yb = warp_sum(b.x*q0 + b.y*q1 + b.z*q2 + b.w*q3);
            const float yc = warp_sum(c.x*q0 + c.y*q1 + c.z*q2 + c.w*q3);
            const float yd = warp_sum(d.x*q0 + d.y*q1 + d.z*q2 + d.w*q3);
            if (lane == 0u) {
                const uint32_t b0 = (uint32_t)f32_to_bf16(ya);
                const uint32_t b1 = (uint32_t)f32_to_bf16(yb);
                const uint32_t b2 = (uint32_t)f32_to_bf16(yc);
                const uint32_t b3 = (uint32_t)f32_to_bf16(yd);
                const uint2 y_pack = make_uint2(b0 | (b1 << 16u), b2 | (b3 << 16u));
                if (do_norm) {
                    __stcg(&y_v2[t * 1024u + y_v2_off], y_pack);
                    const float r0 = __uint_as_float(b0 << 16u);
                    const float r1 = __uint_as_float(b1 << 16u);
                    const float r2 = __uint_as_float(b2 << 16u);
                    const float r3 = __uint_as_float(b3 << 16u);
                    s_sg_sq[t][sg] = (r0 * r0 + r1 * r1) + (r2 * r2 + r3 * r3);
                } else {
                    y_v2[t * 1024u + y_v2_off] = y_pack;
                }
            }
        }
    }

    if (do_st) {
        float4* st_out = (float4*)(uintptr_t)p.state_out_addr;
        st_out[st0 +  0u] = a;
        st_out[st0 + 32u] = b;
        st_out[st0 + 64u] = c;
        st_out[st0 + 96u] = d;
    }

    if (do_norm) {
        if (lane == 0u) __threadfence();
        __syncthreads();
        const uint32_t tid = threadIdx.x;
        const uint32_t wx = blockIdx.x;
        const uint32_t n_wx = gridDim.x;
        if (tid == 0u) {
            float* wsq = (float*)(uintptr_t)(p.sync_addr + 1024ull);
            for (uint32_t t = 0u; t < p.S; ++t) {
                const float w_sum = (s_sg_sq[t][0u] + s_sg_sq[t][1u]) + (s_sg_sq[t][2u] + s_sg_sq[t][3u]);
                __stcg(&wsq[(t * 32u + hv) * n_wx + wx], w_sum);
            }
            __threadfence();
            const uint32_t prev = atomicAdd(&((uint32_t*)(uintptr_t)p.sync_addr)[hv], 1u);
            const uint32_t is_last = (prev == (n_wx - 1u)) ? 1u : 0u;
            if (is_last != 0u) __threadfence();
            s_is_last = is_last;
        }
        __syncthreads();
        if (s_is_last != 0u) {
            const float* wsq = (const float*)(uintptr_t)(p.sync_addr + 1024ull);
            const uint2* w_v2 = (const uint2*)(uintptr_t)p.norm_w_addr;
            const uint2* z_v2 = (const uint2*)(uintptr_t)p.z_addr;
            uint2* out_v2 = (uint2*)(uintptr_t)p.norm_out_addr;

            const uint2 wv = __ldg(&w_v2[lane]);
            const float w0 = __uint_as_float((wv.x & 0xffffu) << 16u);
            const float w1 = __uint_as_float(wv.x & 0xffff0000u);
            const float w2 = __uint_as_float((wv.y & 0xffffu) << 16u);
            const float w3 = __uint_as_float(wv.y & 0xffff0000u);

            for (uint32_t t = sg; t < p.S; t += 4u) {
                float sum_sq = 0.0f;
                const uint32_t sq_base = (t * 32u + hv) * n_wx;
                for (uint32_t wi = 0u; wi < n_wx; ++wi) {
                    sum_sq += __ldcg(&wsq[sq_base + wi]);
                }
                const float inv_r = rsqrtf(sum_sq * (1.0f / 128.0f) + p.eps);

                const uint32_t v2_idx = t * 1024u + hv * 32u + lane;
                const uint2 xv = __ldcg(&y_v2[v2_idx]);
                const uint2 zv = z_v2[v2_idx];

                const float n0 = bf16_to_f32(f32_to_bf16((__uint_as_float((xv.x & 0xffffu) << 16u) * inv_r) * w0));
                const float n1 = bf16_to_f32(f32_to_bf16((__uint_as_float(xv.x & 0xffff0000u)      * inv_r) * w1));
                const float n2 = bf16_to_f32(f32_to_bf16((__uint_as_float((xv.y & 0xffffu) << 16u) * inv_r) * w2));
                const float n3 = bf16_to_f32(f32_to_bf16((__uint_as_float(xv.y & 0xffff0000u)      * inv_r) * w3));

                const float z0 = __uint_as_float((zv.x & 0xffffu) << 16u);
                const float z1 = __uint_as_float(zv.x & 0xffff0000u);
                const float z2 = __uint_as_float((zv.y & 0xffffu) << 16u);
                const float z3 = __uint_as_float(zv.y & 0xffff0000u);

                out_v2[v2_idx] = make_uint2(
                    pack2_bf16(n0 / (1.0f + expf(-z0)), n1 / (1.0f + expf(-z1))),
                    pack2_bf16(n2 / (1.0f + expf(-z2)), n3 / (1.0f + expf(-z3)))
                );
            }
            __syncthreads();
            if (tid == 0u) {
                __stcg(&((uint32_t*)(uintptr_t)p.sync_addr)[hv], 0u);
            }
        }
    }
}

// ============================================================================
// 8. GDN Gated RMSNorm (1 warp = 1 head of 128 elems, ZERO smem, ZERO barrier)
//    Grid: (32, S, 1), Block: (32, 1, 1)
// ============================================================================
struct RmsNormGatedArgs {
    uint64_t x_addr;
    uint64_t z_addr;
    uint64_t w_addr;
    uint64_t out_addr;
    float eps;
    uint32_t _pad0;
};

extern "C" __global__ __launch_bounds__(32)
void qwen4_rmsnorm_gated(RmsNormGatedArgs p) {
    const uint32_t h = blockIdx.x;
    const uint32_t s = blockIdx.y;
    const uint32_t lane = threadIdx.x;
    const uint32_t v2_idx = s * 1024u + h * 32u + lane;

    const uint2 xv = ((const uint2*)(uintptr_t)p.x_addr)[v2_idx];
    const float x0 = __uint_as_float((xv.x & 0xffffu) << 16u);
    const float x1 = __uint_as_float(xv.x & 0xffff0000u);
    const float x2 = __uint_as_float((xv.y & 0xffffu) << 16u);
    const float x3 = __uint_as_float(xv.y & 0xffff0000u);

    const float sum_sq = warp_sum((x0*x0 + x1*x1) + (x2*x2 + x3*x3));
    const float inv_r = rsqrtf(sum_sq * (1.0f / 128.0f) + p.eps);

    const uint2 wv = __ldg(&((const uint2*)(uintptr_t)p.w_addr)[lane]);
    const uint2 zv = ((const uint2*)(uintptr_t)p.z_addr)[v2_idx];

    const float n0 = bf16_to_f32(f32_to_bf16((x0 * inv_r) * __uint_as_float((wv.x & 0xffffu) << 16u)));
    const float n1 = bf16_to_f32(f32_to_bf16((x1 * inv_r) * __uint_as_float(wv.x & 0xffff0000u)));
    const float n2 = bf16_to_f32(f32_to_bf16((x2 * inv_r) * __uint_as_float((wv.y & 0xffffu) << 16u)));
    const float n3 = bf16_to_f32(f32_to_bf16((x3 * inv_r) * __uint_as_float(wv.y & 0xffff0000u)));

    const float z0 = __uint_as_float((zv.x & 0xffffu) << 16u);
    const float z1 = __uint_as_float(zv.x & 0xffff0000u);
    const float z2 = __uint_as_float((zv.y & 0xffffu) << 16u);
    const float z3 = __uint_as_float(zv.y & 0xffff0000u);

    ((uint2*)(uintptr_t)p.out_addr)[v2_idx] = make_uint2(
        pack2_bf16(n0 / (1.0f + expf(-z0)), n1 / (1.0f + expf(-z1))),
        pack2_bf16(n2 / (1.0f + expf(-z2)), n3 / (1.0f + expf(-z3)))
    );
}

// ============================================================================
// 9. FullAttention Q/K RMSNorm + Partial NeoX RoPE (64d) + BF16 KV Cache Store
//    Grid: (20, S, 1), Block: (256, 1, 1)
// ============================================================================
struct AttnQkRopeArgs {
    uint64_t qg_in_addr;
    uint64_t k_in_addr;
    uint64_t v_in_addr;
    uint64_t q_norm_addr;
    uint64_t k_norm_addr;
    uint64_t q_out_addr;
    uint64_t k_cache_addr;
    uint64_t v_cache_addr;
    uint32_t pos0;
    uint32_t kv_stride;
    float rope_theta;
    float eps;
    uint64_t pos_addr;
};

extern "C" __global__ __launch_bounds__(256)
void qwen4_attn_qk_rope(AttnQkRopeArgs p) {
    __shared__ float s_vec[64];
    __shared__ float sg_sq[8];

    const uint32_t wg = blockIdx.x;
    const uint32_t s = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t sg = tid >> 5u;
    const uint32_t lane = tid & 31u;

    const uint32_t base_pos = (p.pos_addr != 0ull) ? ((const uint32_t*)(uintptr_t)p.pos_addr)[0] : p.pos0;
    const uint32_t my_pos = base_pos + s;

    if (wg < 18u) {
        const bool is_q = (wg < 16u);
        if (is_q && p.q_out_addr == 0ull) return;
        const uint32_t h = is_q ? wg : (wg - 16u);
        const float v = is_q
            ? bf16_to_f32(((const uint16_t*)(uintptr_t)p.qg_in_addr)[s * 8192u + h * 512u + tid])
            : bf16_to_f32(((const uint16_t*)(uintptr_t)p.k_in_addr)[s * 512u + h * 256u + tid]);
        const uint64_t nw_addr = is_q ? p.q_norm_addr : p.k_norm_addr;

        const float wsum = warp_sum(v * v);
        if (lane == 0u) sg_sq[sg] = wsum;
        __syncthreads();
        const float tot = (sg_sq[0] + sg_sq[1] + sg_sq[2] + sg_sq[3])
                        + (sg_sq[4] + sg_sq[5] + sg_sq[6] + sg_sq[7]);
        const float inv_r = rsqrtf(tot * (1.0f / 256.0f) + p.eps);
        const float normed = (v * inv_r) * bf16_to_f32(__ldg(&((const uint16_t*)(uintptr_t)nw_addr)[tid]));
        if (tid < 64u) s_vec[tid] = normed;
        __syncthreads();

        float rot = normed;
        if (tid < 64u) {
            const uint32_t pair = tid & 31u;
            const float freq = __expf(-__logf(p.rope_theta) * ((float)(pair * 2u) * (1.0f / 64.0f)));
            const float angle = (float)my_pos * freq;
            float sn, cs;
            __sincosf(angle, &sn, &cs);
            const float x1 = s_vec[pair];
            const float x2 = s_vec[pair + 32u];
            rot = (tid < 32u) ? (x1 * cs - x2 * sn) : (x2 * cs + x1 * sn);
        }
        if (is_q) {
            ((uint16_t*)(uintptr_t)p.q_out_addr)[s * 4096u + h * 256u + tid] = f32_to_bf16(rot);
        } else {
            ((uint16_t*)(uintptr_t)p.k_cache_addr)[(uint64_t)h * p.kv_stride + (uint64_t)my_pos * 256u + tid] = f32_to_bf16(rot);
        }
    } else {
        const uint32_t h = wg - 18u;
        const uint16_t vv = ((const uint16_t*)(uintptr_t)p.v_in_addr)[s * 512u + h * 256u + tid];
        ((uint16_t*)(uintptr_t)p.v_cache_addr)[(uint64_t)h * p.kv_stride + (uint64_t)my_pos * 256u + tid] = vv;
    }
}

// ============================================================================
// 10. FullAttention Causal GQA SDPA + Output Sigmoid Gate (BF16 KV Cache!)
//     phase=0 (1-pass 8-warp FlashDecoding): Grid (16, S, 1), Block (256, 1, 1)
//     phase=1 (Split-KV map): Grid (2, S, num_splits), Block (256, 1, 1)
//     phase=2 (Split-KV reduce+gate): Grid (16, S, 1), Block (256, 1, 1)
// ============================================================================
struct AttnSdpaArgs {
    uint64_t q_addr;
    uint64_t qg_addr;
    uint64_t k_cache_addr;
    uint64_t v_cache_addr;
    uint64_t out_addr;
    uint64_t split_addr;
    uint32_t pos0;
    uint32_t kv_stride;
    float scale;
    uint32_t num_splits;
    uint32_t phase;
    uint32_t seq_len;
    uint64_t pos_addr;
};

extern "C" __global__ __launch_bounds__(256)
void qwen4_attn_sdpa(AttnSdpaArgs p) {
    __shared__ float s_m[128];
    __shared__ float s_l[128];
    __shared__ float s_a[8][256];

    const uint32_t s = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t sg = tid >> 5u;
    const uint32_t lane = tid & 31u;

    if (p.phase == 2u) {
        const uint32_t hq = blockIdx.x;
        const uint32_t base_part = (s * 16u + hq) * p.num_splits;
        const float* s_f32 = (const float*)(uintptr_t)p.split_addr;
        if (tid < p.num_splits) {
            const uint32_t meta_off = (base_part + tid) * 260u;
            s_m[tid] = s_f32[meta_off + 256u];
            s_l[tid] = s_f32[meta_off + 257u];
        }
        __syncthreads();
        if (tid == 0u) {
            float m_max = s_m[0];
            for (uint32_t k = 1u; k < p.num_splits; ++k) m_max = fmaxf(m_max, s_m[k]);
            float l_tot = 0.0f;
            for (uint32_t k = 0u; k < p.num_splits; ++k) {
                const float ls = s_l[k];
                const float w = (ls > 0.0f) ? expf(s_m[k] - m_max) : 0.0f;
                s_m[k] = w;
                l_tot = fmaf(ls, w, l_tot);
            }
            s_l[0] = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
        }
        __syncthreads();
        float v_tot = 0.0f;
        for (uint32_t k = 0u; k < p.num_splits; ++k) {
            const float w = s_m[k];
            if (w > 0.0f) {
                v_tot = fmaf(s_f32[(base_part + k) * 260u + tid], w, v_tot);
            }
        }
        const float o_val = v_tot * s_l[0];
        const float g_val = bf16_to_f32(((const uint16_t*)(uintptr_t)p.qg_addr)[s * 8192u + hq * 512u + 256u + tid]);
        ((uint16_t*)(uintptr_t)p.out_addr)[s * 4096u + hq * 256u + tid] = f32_to_bf16(o_val / (1.0f + expf(-g_val)));
        return;
    }

    const uint32_t base_pos = (p.pos_addr != 0ull) ? ((const uint32_t*)(uintptr_t)p.pos_addr)[0] : p.pos0;
    const uint32_t my_pos = base_pos + s;
    const uint32_t hq = (p.phase == 1u) ? (blockIdx.x * 8u + sg) : blockIdx.x;
    const uint32_t kv_h = (p.phase == 1u) ? blockIdx.x : (hq >> 3u);

    const uint4 qv = ((const uint4*)(uintptr_t)p.q_addr)[s * 512u + hq * 32u + lane];
    const float q0 = __uint_as_float((qv.x & 0xffffu) << 16u);
    const float q1 = __uint_as_float(qv.x & 0xffff0000u);
    const float q2 = __uint_as_float((qv.y & 0xffffu) << 16u);
    const float q3 = __uint_as_float(qv.y & 0xffff0000u);
    const float q4 = __uint_as_float((qv.z & 0xffffu) << 16u);
    const float q5 = __uint_as_float(qv.z & 0xffff0000u);
    const float q6 = __uint_as_float((qv.w & 0xffffu) << 16u);
    const float q7 = __uint_as_float(qv.w & 0xffff0000u);

    const uint4* k_v4 = (const uint4*)(uintptr_t)p.k_cache_addr;
    const uint4* v_v4 = (const uint4*)(uintptr_t)p.v_cache_addr;
    const uint64_t kv_v4_base = ((uint64_t)kv_h * p.kv_stride) >> 3u;

    uint32_t kp_start, kp_end, kp_step;
    if (p.phase == 1u) {
        const uint32_t sp = blockIdx.z;
        const uint32_t total_kv = my_pos + 1u;
        const uint32_t chunk = (total_kv + p.num_splits - 1u) / p.num_splits;
        kp_start = sp * chunk;
        kp_end = min(kp_start + chunk, total_kv);
        kp_step = 1u;
    } else {
        kp_start = sg;
        kp_end = my_pos + 1u;
        kp_step = 8u;
    }

    float m = -1e30f, l = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    for (uint32_t kp = kp_start; kp < kp_end; kp += kp_step) {
        const uint64_t row_v4 = kv_v4_base + (uint64_t)kp * 32u + lane;
        const uint4 kv = k_v4[row_v4];
        const uint4 vv = v_v4[row_v4];
        const float dot_p = q0 * __uint_as_float((kv.x & 0xffffu) << 16u)
                          + q1 * __uint_as_float(kv.x & 0xffff0000u)
                          + q2 * __uint_as_float((kv.y & 0xffffu) << 16u)
                          + q3 * __uint_as_float(kv.y & 0xffff0000u)
                          + q4 * __uint_as_float((kv.z & 0xffffu) << 16u)
                          + q5 * __uint_as_float(kv.z & 0xffff0000u)
                          + q6 * __uint_as_float((kv.w & 0xffffu) << 16u)
                          + q7 * __uint_as_float(kv.w & 0xffff0000u);
        const float score = warp_sum(dot_p) * p.scale;

        float alpha = 1.0f, beta;
        if (score > m) {
            alpha = (l > 0.0f) ? expf(m - score) : 0.0f;
            beta = 1.0f;
            m = score;
        } else {
            beta = expf(score - m);
        }
        a0 = fmaf(a0, alpha, beta * __uint_as_float((vv.x & 0xffffu) << 16u));
        a1 = fmaf(a1, alpha, beta * __uint_as_float(vv.x & 0xffff0000u));
        a2 = fmaf(a2, alpha, beta * __uint_as_float((vv.y & 0xffffu) << 16u));
        a3 = fmaf(a3, alpha, beta * __uint_as_float(vv.y & 0xffff0000u));
        a4 = fmaf(a4, alpha, beta * __uint_as_float((vv.z & 0xffffu) << 16u));
        a5 = fmaf(a5, alpha, beta * __uint_as_float(vv.z & 0xffff0000u));
        a6 = fmaf(a6, alpha, beta * __uint_as_float((vv.w & 0xffffu) << 16u));
        a7 = fmaf(a7, alpha, beta * __uint_as_float(vv.w & 0xffff0000u));
        l = fmaf(l, alpha, beta);
    }

    if (p.phase == 1u) {
        const uint32_t part_idx = (s * 16u + hq) * p.num_splits + blockIdx.z;
        float4* split_v4 = (float4*)(uintptr_t)p.split_addr;
        split_v4[part_idx * 65u + lane * 2u + 0u] = make_float4(a0, a1, a2, a3);
        split_v4[part_idx * 65u + lane * 2u + 1u] = make_float4(a4, a5, a6, a7);
        if (lane == 0u) {
            float* s_f32 = (float*)(uintptr_t)p.split_addr;
            s_f32[part_idx * 260u + 256u] = m;
            s_f32[part_idx * 260u + 257u] = l;
        }
        return;
    }

    if (lane == 0u) { s_m[sg] = m; s_l[sg] = l; }
    const uint32_t a_off = lane * 8u;
    s_a[sg][a_off + 0u] = a0; s_a[sg][a_off + 1u] = a1;
    s_a[sg][a_off + 2u] = a2; s_a[sg][a_off + 3u] = a3;
    s_a[sg][a_off + 4u] = a4; s_a[sg][a_off + 5u] = a5;
    s_a[sg][a_off + 6u] = a6; s_a[sg][a_off + 7u] = a7;
    __syncthreads();

    float m_max = s_m[0];
    for (uint32_t k = 1u; k < 8u; ++k) m_max = fmaxf(m_max, s_m[k]);
    float l_tot = 0.0f, v_tot = 0.0f;
    for (uint32_t k = 0u; k < 8u; ++k) {
        const float ls = s_l[k];
        if (ls > 0.0f) {
            const float w = expf(s_m[k] - m_max);
            l_tot = fmaf(ls, w, l_tot);
            v_tot = fmaf(s_a[k][tid], w, v_tot);
        }
    }
    const float o_val = v_tot / l_tot;
    const float g_val = bf16_to_f32(((const uint16_t*)(uintptr_t)p.qg_addr)[s * 8192u + hq * 512u + 256u + tid]);
    ((uint16_t*)(uintptr_t)p.out_addr)[s * 4096u + hq * 256u + tid] = f32_to_bf16(o_val / (1.0f + expf(-g_val)));
}

// ============================================================================
// 11. Sparse MoE Router (phase 0 = logits [S,256], phase 1 = top-8 softmax)
//     phase 0: Grid (64, S, 1), Block (128, 1, 1)
//     phase 1: Grid (ceil(S/4), 1, 1), Block (128, 1, 1)
// ============================================================================
struct MoeRouterArgs {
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
};

static __device__ __forceinline__ void router_top8_warp(
    uint64_t logits_addr,
    uint64_t idx_out_addr,
    uint64_t w_out_addr,
    uint32_t s,
    uint32_t num_experts,
    uint32_t lane,
    bool use_ldcg
) {
    const float* in_b = (const float*)(uintptr_t)logits_addr;
    const uint32_t in_base = s * 256u;

    float v0 = use_ldcg ? __ldcg(&in_b[in_base + lane +   0u]) : in_b[in_base + lane +   0u];
    float v1 = use_ldcg ? __ldcg(&in_b[in_base + lane +  32u]) : in_b[in_base + lane +  32u];
    float v2 = use_ldcg ? __ldcg(&in_b[in_base + lane +  64u]) : in_b[in_base + lane +  64u];
    float v3 = use_ldcg ? __ldcg(&in_b[in_base + lane +  96u]) : in_b[in_base + lane +  96u];
    float v4 = use_ldcg ? __ldcg(&in_b[in_base + lane + 128u]) : in_b[in_base + lane + 128u];
    float v5 = use_ldcg ? __ldcg(&in_b[in_base + lane + 160u]) : in_b[in_base + lane + 160u];
    float v6 = use_ldcg ? __ldcg(&in_b[in_base + lane + 192u]) : in_b[in_base + lane + 192u];
    float v7 = use_ldcg ? __ldcg(&in_b[in_base + lane + 224u]) : in_b[in_base + lane + 224u];

    const float neg_inf = __int_as_float(0xff800000);
    uint32_t my_top_idx = 0u;
    float my_top_val = neg_inf;
    float top0_val = neg_inf;

    uint32_t bad_finite = 0u;
    if (!isfinite(v0)) { v0 = neg_inf; bad_finite = 1u; }
    if (!isfinite(v1)) { v1 = neg_inf; bad_finite = 1u; }
    if (!isfinite(v2)) { v2 = neg_inf; bad_finite = 1u; }
    if (!isfinite(v3)) { v3 = neg_inf; bad_finite = 1u; }
    if (!isfinite(v4)) { v4 = neg_inf; bad_finite = 1u; }
    if (!isfinite(v5)) { v5 = neg_inf; bad_finite = 1u; }
    if (!isfinite(v6)) { v6 = neg_inf; bad_finite = 1u; }
    if (!isfinite(v7)) { v7 = neg_inf; bad_finite = 1u; }
    const bool any_bad = (__ballot_sync(0xffffffffu, bad_finite != 0u) != 0u);

    #pragma unroll 1
    for (uint32_t k = 0u; k < 8u; ++k) {
        float mv = v0; uint32_t mi = lane + 0u;
        if (v1 > mv) { mv = v1; mi = lane +  32u; }
        if (v2 > mv) { mv = v2; mi = lane +  64u; }
        if (v3 > mv) { mv = v3; mi = lane +  96u; }
        if (v4 > mv) { mv = v4; mi = lane + 128u; }
        if (v5 > mv) { mv = v5; mi = lane + 160u; }
        if (v6 > mv) { mv = v6; mi = lane + 192u; }
        if (v7 > mv) { mv = v7; mi = lane + 224u; }

        const float smax = warp_max(mv);
        uint32_t chosen = warp_min_u32((mv == smax && isfinite(smax)) ? mi : 0xffffffffu);
        if (chosen >= num_experts) chosen = k;

        if (k == 0u) top0_val = smax;
        if (lane == k) { my_top_idx = chosen; my_top_val = smax; }

        if (chosen == lane +   0u) v0 = neg_inf;
        if (chosen == lane +  32u) v1 = neg_inf;
        if (chosen == lane +  64u) v2 = neg_inf;
        if (chosen == lane +  96u) v3 = neg_inf;
        if (chosen == lane + 128u) v4 = neg_inf;
        if (chosen == lane + 160u) v5 = neg_inf;
        if (chosen == lane + 192u) v6 = neg_inf;
        if (chosen == lane + 224u) v7 = neg_inf;
    }

    const float ev = (lane < 8u && !any_bad && isfinite(my_top_val) && isfinite(top0_val)) ? expf(my_top_val - top0_val) : 0.0f;
    const float sum_e = warp_sum(ev);
    if (lane < 8u) {
        const uint32_t out_base = s * 8u;
        const bool valid_row = (!any_bad && sum_e > 0.0f && isfinite(sum_e));
        ((uint32_t*)(uintptr_t)idx_out_addr)[out_base + lane] = valid_row ? my_top_idx : lane;
        ((float*)(uintptr_t)w_out_addr)[out_base + lane] = valid_row ? (ev / sum_e) : 0.0f;
    }
}

extern "C" __global__ __launch_bounds__(128)
void qwen4_moe_router(MoeRouterArgs p) {
    __shared__ uint32_t s_win;
    const uint32_t sg = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;

    if (p.phase == 0u) {
        const uint32_t s = blockIdx.y;
        const uint32_t e = blockIdx.x * 4u + sg;
        if (e < p.num_experts) {
            const uint32_t v4_row = p.dim >> 3u;
            const uint4* x_v4 = (const uint4*)(uintptr_t)p.x_addr;
            const uint4* w_v4 = (const uint4*)(uintptr_t)p.w_addr;
            const uint32_t xb = s * v4_row;
            const uint32_t wb = e * v4_row;

            float acc = 0.0f;
            for (uint32_t vi = lane; vi < v4_row; vi += 32u) {
                const uint4 xv = x_v4[xb + vi];
                const uint4 wv = __ldg(&w_v4[wb + vi]);
                acc = fmaf(__uint_as_float((xv.x & 0xffffu) << 16u), __uint_as_float((wv.x & 0xffffu) << 16u), acc);
                acc = fmaf(__uint_as_float(xv.x & 0xffff0000u),      __uint_as_float(wv.x & 0xffff0000u),      acc);
                acc = fmaf(__uint_as_float((xv.y & 0xffffu) << 16u), __uint_as_float((wv.y & 0xffffu) << 16u), acc);
                acc = fmaf(__uint_as_float(xv.y & 0xffff0000u),      __uint_as_float(wv.y & 0xffff0000u),      acc);
                acc = fmaf(__uint_as_float((xv.z & 0xffffu) << 16u), __uint_as_float((wv.z & 0xffffu) << 16u), acc);
                acc = fmaf(__uint_as_float(xv.z & 0xffff0000u),      __uint_as_float(wv.z & 0xffff0000u),      acc);
                acc = fmaf(__uint_as_float((xv.w & 0xffffu) << 16u), __uint_as_float((wv.w & 0xffffu) << 16u), acc);
                acc = fmaf(__uint_as_float(xv.w & 0xffff0000u),      __uint_as_float(wv.w & 0xffff0000u),      acc);
            }
            const float logit = warp_sum(acc);
            if (lane == 0u) {
                const uint64_t dst = (p.logits_addr != 0ull) ? p.logits_addr : p.idx_out_addr;
                float* ob = &((float*)(uintptr_t)dst)[s * p.num_experts + e];
                if (p.logits_addr != 0ull) {
                    __stcg(ob, logit);
                    __threadfence();
                } else {
                    *ob = logit;
                }
            }
        }
        if (p.logits_addr != 0ull) {
            __syncthreads();
            if (threadIdx.x == 0u) {
                uint32_t* cnt = &((uint32_t*)(uintptr_t)p.sync_addr)[blockIdx.y * 32u];
                uint32_t old;
                asm volatile("atom.acq_rel.gpu.add.u32 %0, [%1], 1;" : "=r"(old) : "l"(cnt) : "memory");
                const uint32_t win = (old == gridDim.x - 1u) ? 1u : 0u;
                if (win) asm volatile("st.relaxed.gpu.u32 [%0], 0;" :: "l"(cnt) : "memory");
                s_win = win;
            }
            __syncthreads();
            if (s_win != 0u && sg == 0u) {
                router_top8_warp(p.logits_addr, p.idx_out_addr, p.w_out_addr, s, p.num_experts, lane, true);
            }
        }
    } else if (p.phase == 2u) {
        const uint32_t s0 = blockIdx.y * 2u;
        const uint32_t s1 = s0 + 1u;
        const uint32_t e = blockIdx.x * 4u + sg;
        if (e < p.num_experts) {
            const uint32_t v4_row = p.dim >> 3u;
            const uint4* x_v4 = (const uint4*)(uintptr_t)p.x_addr;
            const uint4* w_v4 = (const uint4*)(uintptr_t)p.w_addr;
            const uint32_t xb0 = s0 * v4_row;
            const uint32_t xb1 = s1 * v4_row;
            const uint32_t wb = e * v4_row;

            float acc0 = 0.0f, acc1 = 0.0f;
            for (uint32_t vi = lane; vi < v4_row; vi += 32u) {
                const uint4 wv = __ldg(&w_v4[wb + vi]);
                const float w0 = __uint_as_float((wv.x & 0xffffu) << 16u), w1 = __uint_as_float(wv.x & 0xffff0000u);
                const float w2 = __uint_as_float((wv.y & 0xffffu) << 16u), w3 = __uint_as_float(wv.y & 0xffff0000u);
                const float w4 = __uint_as_float((wv.z & 0xffffu) << 16u), w5 = __uint_as_float(wv.z & 0xffff0000u);
                const float w6 = __uint_as_float((wv.w & 0xffffu) << 16u), w7 = __uint_as_float(wv.w & 0xffff0000u);

                const uint4 xv0 = x_v4[xb0 + vi];
                acc0 = fmaf(__uint_as_float((xv0.x & 0xffffu) << 16u), w0, acc0);
                acc0 = fmaf(__uint_as_float(xv0.x & 0xffff0000u),      w1, acc0);
                acc0 = fmaf(__uint_as_float((xv0.y & 0xffffu) << 16u), w2, acc0);
                acc0 = fmaf(__uint_as_float(xv0.y & 0xffff0000u),      w3, acc0);
                acc0 = fmaf(__uint_as_float((xv0.z & 0xffffu) << 16u), w4, acc0);
                acc0 = fmaf(__uint_as_float(xv0.z & 0xffff0000u),      w5, acc0);
                acc0 = fmaf(__uint_as_float((xv0.w & 0xffffu) << 16u), w6, acc0);
                acc0 = fmaf(__uint_as_float(xv0.w & 0xffff0000u),      w7, acc0);

                const uint4 xv1 = x_v4[xb1 + vi];
                acc1 = fmaf(__uint_as_float((xv1.x & 0xffffu) << 16u), w0, acc1);
                acc1 = fmaf(__uint_as_float(xv1.x & 0xffff0000u),      w1, acc1);
                acc1 = fmaf(__uint_as_float((xv1.y & 0xffffu) << 16u), w2, acc1);
                acc1 = fmaf(__uint_as_float(xv1.y & 0xffff0000u),      w3, acc1);
                acc1 = fmaf(__uint_as_float((xv1.z & 0xffffu) << 16u), w4, acc1);
                acc1 = fmaf(__uint_as_float(xv1.z & 0xffff0000u),      w5, acc1);
                acc1 = fmaf(__uint_as_float((xv1.w & 0xffffu) << 16u), w6, acc1);
                acc1 = fmaf(__uint_as_float(xv1.w & 0xffff0000u),      w7, acc1);
            }
            const float logit0 = warp_sum(acc0);
            const float logit1 = warp_sum(acc1);
            if (lane == 0u) {
                const uint64_t dst = (p.logits_addr != 0ull) ? p.logits_addr : p.idx_out_addr;
                float* ob = (float*)(uintptr_t)dst;
                if (p.logits_addr != 0ull) {
                    __stcg(&ob[s0 * p.num_experts + e], logit0);
                    __stcg(&ob[s1 * p.num_experts + e], logit1);
                    __threadfence();
                } else {
                    ob[s0 * p.num_experts + e] = logit0;
                    ob[s1 * p.num_experts + e] = logit1;
                }
            }
        }
        if (p.logits_addr != 0ull) {
            __syncthreads();
            if (threadIdx.x == 0u) {
                uint32_t* cnt = &((uint32_t*)(uintptr_t)p.sync_addr)[blockIdx.y * 32u];
                uint32_t old;
                asm volatile("atom.acq_rel.gpu.add.u32 %0, [%1], 1;" : "=r"(old) : "l"(cnt) : "memory");
                const uint32_t win = (old == gridDim.x - 1u) ? 1u : 0u;
                if (win) asm volatile("st.relaxed.gpu.u32 [%0], 0;" :: "l"(cnt) : "memory");
                s_win = win;
            }
            __syncthreads();
            if (s_win != 0u && sg < 2u) {
                router_top8_warp(p.logits_addr, p.idx_out_addr, p.w_out_addr, s0 + sg, p.num_experts, lane, true);
            }
        }
    } else {
        const uint32_t s = blockIdx.x * 4u + sg;
        if (s >= p.dim) return;
        router_top8_warp(p.x_addr, p.idx_out_addr, p.w_out_addr, s, p.num_experts, lane, false);
    }
}

// ============================================================================
// 12. Shared Expert Fused Affine8 (g=128) Gate + Up + SiLU*Up
//     Grid: (ceil(H/4), S, 1), Block: (128, 1, 1)
// ============================================================================
struct ShGateUpArgs {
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
};

extern "C" __global__ __launch_bounds__(128)
void qwen4_sh_gate_up(ShGateUpArgs p) {
    const uint32_t sg = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + sg;
    const uint32_t s = blockIdx.y;
    if (row >= p.H) return;

    const uint32_t v4w_per_row = p.K >> 4u;
    const uint32_t v4x_per_row = p.K >> 3u;
    const uint32_t groups_per_row = v4w_per_row >> 3u;

    const uint4* x_v4 = (const uint4*)(uintptr_t)p.x_addr;
    const uint4* gw_v4 = (const uint4*)(uintptr_t)p.gw_addr;
    const uint16_t* gs_b = (const uint16_t*)(uintptr_t)p.gs_addr;
    const uint16_t* gb_b = (const uint16_t*)(uintptr_t)p.gb_addr;
    const uint4* uw_v4 = (const uint4*)(uintptr_t)p.uw_addr;
    const uint16_t* us_b = (const uint16_t*)(uintptr_t)p.us_addr;
    const uint16_t* ub_b = (const uint16_t*)(uintptr_t)p.ub_addr;

    const uint32_t x_base = s * v4x_per_row;
    const uint32_t w_base = row * v4w_per_row;
    const uint32_t g_base = row * groups_per_row;

    float acc_g = 0.0f, acc_u = 0.0f;
    for (uint32_t vi = lane; vi < v4w_per_row; vi += 32u) {
        const uint32_t g = vi >> 3u;
        const uint4 gw = __ldg(&gw_v4[w_base + vi]);
        const uint4 uw = __ldg(&uw_v4[w_base + vi]);
        const float sc_g = bf16_to_f32(__ldg(&gs_b[g_base + g]));
        const float bi_g = bf16_to_f32(__ldg(&gb_b[g_base + g]));
        const float sc_u = bf16_to_f32(__ldg(&us_b[g_base + g]));
        const float bi_u = bf16_to_f32(__ldg(&ub_b[g_base + g]));

        const uint32_t xi = x_base + (vi << 1u);
        uint4 xv = x_v4[xi];
        float x0 = __uint_as_float((xv.x & 0xffffu) << 16u), x1 = __uint_as_float(xv.x & 0xffff0000u);
        float x2 = __uint_as_float((xv.y & 0xffffu) << 16u), x3 = __uint_as_float(xv.y & 0xffff0000u);
        float x4 = __uint_as_float((xv.z & 0xffffu) << 16u), x5 = __uint_as_float(xv.z & 0xffff0000u);
        float x6 = __uint_as_float((xv.w & 0xffffu) << 16u), x7 = __uint_as_float(xv.w & 0xffff0000u);
        float xsum = (x0 + x1 + x2 + x3) + (x4 + x5 + x6 + x7);
        float dg = x0*(float)((gw.x>>0u)&0xffu) + x1*(float)((gw.x>>8u)&0xffu) + x2*(float)((gw.x>>16u)&0xffu) + x3*(float)((gw.x>>24u)&0xffu)
                 + x4*(float)((gw.y>>0u)&0xffu) + x5*(float)((gw.y>>8u)&0xffu) + x6*(float)((gw.y>>16u)&0xffu) + x7*(float)((gw.y>>24u)&0xffu);
        float du = x0*(float)((uw.x>>0u)&0xffu) + x1*(float)((uw.x>>8u)&0xffu) + x2*(float)((uw.x>>16u)&0xffu) + x3*(float)((uw.x>>24u)&0xffu)
                 + x4*(float)((uw.y>>0u)&0xffu) + x5*(float)((uw.y>>8u)&0xffu) + x6*(float)((uw.y>>16u)&0xffu) + x7*(float)((uw.y>>24u)&0xffu);

        xv = x_v4[xi + 1u];
        x0 = __uint_as_float((xv.x & 0xffffu) << 16u); x1 = __uint_as_float(xv.x & 0xffff0000u);
        x2 = __uint_as_float((xv.y & 0xffffu) << 16u); x3 = __uint_as_float(xv.y & 0xffff0000u);
        x4 = __uint_as_float((xv.z & 0xffffu) << 16u); x5 = __uint_as_float(xv.z & 0xffff0000u);
        x6 = __uint_as_float((xv.w & 0xffffu) << 16u); x7 = __uint_as_float(xv.w & 0xffff0000u);
        xsum += (x0 + x1 + x2 + x3) + (x4 + x5 + x6 + x7);
        dg += x0*(float)((gw.z>>0u)&0xffu) + x1*(float)((gw.z>>8u)&0xffu) + x2*(float)((gw.z>>16u)&0xffu) + x3*(float)((gw.z>>24u)&0xffu)
            + x4*(float)((gw.w>>0u)&0xffu) + x5*(float)((gw.w>>8u)&0xffu) + x6*(float)((gw.w>>16u)&0xffu) + x7*(float)((gw.w>>24u)&0xffu);
        du += x0*(float)((uw.z>>0u)&0xffu) + x1*(float)((uw.z>>8u)&0xffu) + x2*(float)((uw.z>>16u)&0xffu) + x3*(float)((uw.z>>24u)&0xffu)
            + x4*(float)((uw.w>>0u)&0xffu) + x5*(float)((uw.w>>8u)&0xffu) + x6*(float)((uw.w>>16u)&0xffu) + x7*(float)((uw.w>>24u)&0xffu);

        acc_g = fmaf(dg, sc_g, fmaf(xsum, bi_g, acc_g));
        acc_u = fmaf(du, sc_u, fmaf(xsum, bi_u, acc_u));
    }

    const float gv = warp_sum(acc_g);
    const float uv = warp_sum(acc_u);
    if (lane == 0u) {
        const float gf = bf16_to_f32(f32_to_bf16(gv));
        const float uf = bf16_to_f32(f32_to_bf16(uv));
        ((uint16_t*)(uintptr_t)p.out_addr)[s * p.H + row] = f32_to_bf16((gf / (1.0f + expf(-gf))) * uf);
    }
}

// ============================================================================
// 13. MoE Routed Fused Affine4 (g=64) Gate + Up + SiLU*Up
//     Grid: (ceil(H/4), top_k, S), Block: (128, 1, 1)
// ============================================================================
struct MoeGateUpArgs {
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
};

extern "C" __global__ __launch_bounds__(128)
void qwen4_moe_gate_up(MoeGateUpArgs p) {
    const uint32_t sg = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t j = blockIdx.x * 4u + sg;
    if (j >= p.H) return;

    const uint32_t k_slot = blockIdx.y;
    const uint32_t s = blockIdx.z;
    const uint32_t sk = s * p.top_k + k_slot;
    const uint32_t expert = ((const uint32_t*)(uintptr_t)p.idx_addr)[sk];

    const uint32_t wpr = p.K >> 3u;
    const uint32_t gpr = p.K >> 6u;
    const uint64_t row = (uint64_t)expert * p.H + j;
    const uint64_t w_v4_base = row * (wpr >> 2u);
    const uint64_t g_base = row * gpr;
    const uint32_t x_base = s * wpr;

    const uint4* x_v4 = (const uint4*)(uintptr_t)p.x_addr;
    const uint4* gw_v4 = (const uint4*)(uintptr_t)p.gw_addr;
    const uint16_t* gs = (const uint16_t*)(uintptr_t)p.gs_addr;
    const uint16_t* gb = (const uint16_t*)(uintptr_t)p.gb_addr;
    const uint4* uw_v4 = (const uint4*)(uintptr_t)p.uw_addr;
    const uint16_t* us = (const uint16_t*)(uintptr_t)p.us_addr;
    const uint16_t* ub = (const uint16_t*)(uintptr_t)p.ub_addr;

    // Coalesced 512-byte warp loads (4 full 128B cache lines per LDG.E.128, zero stride-2 sector waste!)
    const uint32_t g0 = lane >> 1u;
    const uint32_t g1 = 16u + g0;
    const float sc_g0 = bf16_to_f32(__ldg(&gs[g_base + g0]));
    const float bi_g0 = bf16_to_f32(__ldg(&gb[g_base + g0]));
    const float sc_g1 = bf16_to_f32(__ldg(&gs[g_base + g1]));
    const float bi_g1 = bf16_to_f32(__ldg(&gb[g_base + g1]));
    const float sc_u0 = bf16_to_f32(__ldg(&us[g_base + g0]));
    const float bi_u0 = bf16_to_f32(__ldg(&ub[g_base + g0]));
    const float sc_u1 = bf16_to_f32(__ldg(&us[g_base + g1]));
    const float bi_u1 = bf16_to_f32(__ldg(&ub[g_base + g1]));

    const uint4 gwa = __ldg(&gw_v4[w_v4_base + lane]);
    const uint4 gwb = __ldg(&gw_v4[w_v4_base + 32u + lane]);
    const uint4 uwa = __ldg(&uw_v4[w_v4_base + lane]);
    const uint4 uwb = __ldg(&uw_v4[w_v4_base + 32u + lane]);

    float dg0 = 0.0f, du0 = 0.0f, xsum0 = 0.0f;
    float dg1 = 0.0f, du1 = 0.0f, xsum1 = 0.0f;
    const uint32_t xa_base = x_base + lane * 4u;
    const uint32_t xb_base = x_base + 128u + lane * 4u;

#define ACC_W8_4B(XBASE, OFF, PG, PU, DG, DU, XSUM) do { \
    const uint4 xv = x_v4[(XBASE) + (OFF)]; \
    const float x0 = __uint_as_float(xv.x << 16u), x1 = __uint_as_float(xv.x & 0xffff0000u); \
    const float x2 = __uint_as_float(xv.y << 16u), x3 = __uint_as_float(xv.y & 0xffff0000u); \
    const float x4 = __uint_as_float(xv.z << 16u), x5 = __uint_as_float(xv.z & 0xffff0000u); \
    const float x6 = __uint_as_float(xv.w << 16u), x7 = __uint_as_float(xv.w & 0xffff0000u); \
    (XSUM) += (x0 + x1 + x2 + x3) + (x4 + x5 + x6 + x7); \
    (DG) += x0*(float)(((PG)>>0u)&0xfu)  + x1*(float)(((PG)>>4u)&0xfu)  + x2*(float)(((PG)>>8u)&0xfu)  + x3*(float)(((PG)>>12u)&0xfu) \
          + x4*(float)(((PG)>>16u)&0xfu) + x5*(float)(((PG)>>20u)&0xfu) + x6*(float)(((PG)>>24u)&0xfu) + x7*(float)(((PG)>>28u)&0xfu); \
    (DU) += x0*(float)(((PU)>>0u)&0xfu)  + x1*(float)(((PU)>>4u)&0xfu)  + x2*(float)(((PU)>>8u)&0xfu)  + x3*(float)(((PU)>>12u)&0xfu) \
          + x4*(float)(((PU)>>16u)&0xfu) + x5*(float)(((PU)>>20u)&0xfu) + x6*(float)(((PU)>>24u)&0xfu) + x7*(float)(((PU)>>28u)&0xfu); \
} while (0)

    ACC_W8_4B(xa_base, 0u, gwa.x, uwa.x, dg0, du0, xsum0);
    ACC_W8_4B(xa_base, 1u, gwa.y, uwa.y, dg0, du0, xsum0);
    ACC_W8_4B(xa_base, 2u, gwa.z, uwa.z, dg0, du0, xsum0);
    ACC_W8_4B(xa_base, 3u, gwa.w, uwa.w, dg0, du0, xsum0);
    ACC_W8_4B(xb_base, 0u, gwb.x, uwb.x, dg1, du1, xsum1);
    ACC_W8_4B(xb_base, 1u, gwb.y, uwb.y, dg1, du1, xsum1);
    ACC_W8_4B(xb_base, 2u, gwb.z, uwb.z, dg1, du1, xsum1);
    ACC_W8_4B(xb_base, 3u, gwb.w, uwb.w, dg1, du1, xsum1);
#undef ACC_W8_4B

    const float g_val = warp_sum(fmaf(dg0, sc_g0, xsum0 * bi_g0) + fmaf(dg1, sc_g1, xsum1 * bi_g1));
    const float u_val = warp_sum(fmaf(du0, sc_u0, xsum0 * bi_u0) + fmaf(du1, sc_u1, xsum1 * bi_u1));
    if (lane == 0u) {
        const float gf = bf16_to_f32(f32_to_bf16(g_val));
        const float uf = bf16_to_f32(f32_to_bf16(u_val));
        ((uint16_t*)(uintptr_t)p.out_addr)[sk * p.H + j] = f32_to_bf16((gf / (1.0f + expf(-gf))) * uf);
    }
}

// ============================================================================
// 14. Super-Fused MoE Down (all 8 experts) + Combine + Shared Expert + HC Inject
//     Grid: (ceil(M/4), S, 1), Block: (128, 1, 1)
// ============================================================================
struct MoeDownFusedArgs {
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
};

extern "C" __global__ __launch_bounds__(128)
void qwen4_moe_down_fused(MoeDownFusedArgs p) {
    const uint32_t sg = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t m = blockIdx.x * 4u + sg;
    const uint32_t s = blockIdx.y;
    if (m >= p.M) return;

    const uint32_t wpr = p.K >> 3u;
    const uint32_t gpr = p.K >> 6u;
    const uint32_t g = lane >> 2u;

    const uint4* x_v4 = (const uint4*)(uintptr_t)p.mid_addr;
    const uint2* w_v2 = (const uint2*)(uintptr_t)p.w_addr;
    const uint16_t* s_b = (const uint16_t*)(uintptr_t)p.s_addr;
    const uint16_t* b_b = (const uint16_t*)(uintptr_t)p.b_addr;
    const uint32_t* idx_b = (const uint32_t*)(uintptr_t)p.idx_addr;
    const float* rw_b = (const float*)(uintptr_t)p.rw_addr;

    float routed_acc = 0.0f;
    const uint32_t base_sk = s * 8u;

    // 2-step software-pipelined expert weight prefetch (keeps 2 upcoming experts in flight across GDDR7 latency!)
    const uint64_t row0 = (uint64_t)idx_b[base_sk + 0u] * p.M + m;
    const uint64_t row1 = (uint64_t)idx_b[base_sk + 1u] * p.M + m;
    uint2 pw0 = __ldg(&w_v2[row0 * 32u + lane]);
    float sc0 = bf16_to_f32(__ldg(&s_b[row0 * gpr + g]));
    float bi0 = bf16_to_f32(__ldg(&b_b[row0 * gpr + g]));
    uint2 pw1 = __ldg(&w_v2[row1 * 32u + lane]);
    float sc1 = bf16_to_f32(__ldg(&s_b[row1 * gpr + g]));
    float bi1 = bf16_to_f32(__ldg(&b_b[row1 * gpr + g]));

    for (uint32_t k = 0u; k < 8u; ++k) {
        const uint32_t sk = base_sk + k;
        const uint2 pw = pw0;
        const float sc = sc0;
        const float bi = bi0;
        pw0 = pw1; sc0 = sc1; bi0 = bi1;
        if (k + 2u < 8u) {
            const uint64_t row_n = (uint64_t)idx_b[sk + 2u] * p.M + m;
            pw1 = __ldg(&w_v2[row_n * 32u + lane]);
            sc1 = bf16_to_f32(__ldg(&s_b[row_n * gpr + g]));
            bi1 = bf16_to_f32(__ldg(&b_b[row_n * gpr + g]));
        }

        const uint32_t xb = sk * wpr + lane * 2u;
        const uint4 xa = x_v4[xb + 0u];
        const uint4 xb_v = x_v4[xb + 1u];
        float x0 = __uint_as_float(xa.x << 16u), x1 = __uint_as_float(xa.x & 0xffff0000u);
        float x2 = __uint_as_float(xa.y << 16u), x3 = __uint_as_float(xa.y & 0xffff0000u);
        float x4 = __uint_as_float(xa.z << 16u), x5 = __uint_as_float(xa.z & 0xffff0000u);
        float x6 = __uint_as_float(xa.w << 16u), x7 = __uint_as_float(xa.w & 0xffff0000u);
        float dot = x0*(float)((pw.x>>0u)&0xfu)  + x1*(float)((pw.x>>4u)&0xfu)  + x2*(float)((pw.x>>8u)&0xfu)  + x3*(float)((pw.x>>12u)&0xfu)
                  + x4*(float)((pw.x>>16u)&0xfu) + x5*(float)((pw.x>>20u)&0xfu) + x6*(float)((pw.x>>24u)&0xfu) + x7*(float)((pw.x>>28u)&0xfu);
        float xsum = (x0 + x1 + x2 + x3) + (x4 + x5 + x6 + x7);

        x0 = __uint_as_float(xb_v.x << 16u); x1 = __uint_as_float(xb_v.x & 0xffff0000u);
        x2 = __uint_as_float(xb_v.y << 16u); x3 = __uint_as_float(xb_v.y & 0xffff0000u);
        x4 = __uint_as_float(xb_v.z << 16u); x5 = __uint_as_float(xb_v.z & 0xffff0000u);
        x6 = __uint_as_float(xb_v.w << 16u); x7 = __uint_as_float(xb_v.w & 0xffff0000u);
        dot += x0*(float)((pw.y>>0u)&0xfu)  + x1*(float)((pw.y>>4u)&0xfu)  + x2*(float)((pw.y>>8u)&0xfu)  + x3*(float)((pw.y>>12u)&0xfu)
             + x4*(float)((pw.y>>16u)&0xfu) + x5*(float)((pw.y>>20u)&0xfu) + x6*(float)((pw.y>>24u)&0xfu) + x7*(float)((pw.y>>28u)&0xfu);
        xsum += (x0 + x1 + x2 + x3) + (x4 + x5 + x6 + x7);

        const float val_k = warp_sum(fmaf(dot, sc, xsum * bi));
        if (lane == 0u) {
            routed_acc = fmaf(bf16_to_f32(f32_to_bf16(val_k)), rw_b[sk], routed_acc);
        }
    }

    if (lane == 0u) {
        const float routed = bf16_to_f32(f32_to_bf16(routed_acc));
        const float sg_logit = bf16_to_f32(((const uint16_t*)(uintptr_t)p.sh_egate_addr)[s]);
        const float sg_w = 1.0f / (1.0f + expf(-sg_logit));
        const float sh_val = bf16_to_f32(((const uint16_t*)(uintptr_t)p.sh_out_addr)[s * p.M + m]);
        const float mlp_out = bf16_to_f32(f32_to_bf16(fmaf(sg_w, sh_val, routed)));

        const float* inj = (const float*)(uintptr_t)p.hc_inject_addr;
        uint16_t* hyp = (uint16_t*)(uintptr_t)p.hyper_addr;
        const uint32_t h_base = s * (4u * p.M) + m;
        for (uint32_t c = 0u; c < 4u; ++c) {
            const float hv = bf16_to_f32(hyp[h_base + c * p.M]);
            hyp[h_base + c * p.M] = f32_to_bf16(fmaf(mlp_out, inj[s * 4u + c], hv));
        }
    }
}

// ============================================================================
// 15. 6-bit Affine LM Head (16 elems = 3 x uint32 = 96 bits, group_size=64)
//     Grid: (ceil(M/4), S, 1), Block: (128, 1, 1)
// ============================================================================
struct QmmAffine6Args {
    uint64_t x_addr;
    uint64_t w_addr;
    uint64_t s_addr;
    uint64_t b_addr;
    uint64_t y_addr;
    uint32_t M;
    uint32_t K;
    uint32_t group_size;
    uint32_t S;
};

extern "C" __global__ __launch_bounds__(128)
void qwen4_qmm_affine6(QmmAffine6Args p) {
    const uint32_t sg = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + sg;
    const uint32_t s = blockIdx.y;
    if (row >= p.M || s >= p.S) return;

    const uint32_t blks_per_row = p.K >> 4u;
    const uint32_t words_per_row = blks_per_row * 3u;
    const uint32_t v4_per_row = p.K >> 3u;
    const uint32_t groups_per_row = p.K >> 6u;

    const uint4* x_v4 = (const uint4*)(uintptr_t)p.x_addr;
    const uint32_t* w_buf = (const uint32_t*)(uintptr_t)p.w_addr;
    const uint16_t* s_buf = (const uint16_t*)(uintptr_t)p.s_addr;
    const uint16_t* b_buf = (const uint16_t*)(uintptr_t)p.b_addr;

    const uint64_t w_base = (uint64_t)row * words_per_row;
    const uint64_t g_base = (uint64_t)row * groups_per_row;
    const uint32_t x_row = s * v4_per_row;

    float acc = 0.0f;
    for (uint32_t blk = lane; blk < blks_per_row; blk += 32u) {
        const uint64_t w_off = w_base + blk * 3u;
        const uint32_t u0 = __ldg(&w_buf[w_off + 0u]);
        const uint32_t u1 = __ldg(&w_buf[w_off + 1u]);
        const uint32_t u2 = __ldg(&w_buf[w_off + 2u]);
        const uint32_t g = blk >> 2u;
        const float sc = bf16_to_f32(__ldg(&s_buf[g_base + g]));
        const float bi = bf16_to_f32(__ldg(&b_buf[g_base + g]));
        const uint32_t xb = x_row + (blk << 1u);

        const uint4 xa = x_v4[xb];
        float f0 = __uint_as_float((xa.x & 0xffffu) << 16u), f1 = __uint_as_float(xa.x & 0xffff0000u);
        float f2 = __uint_as_float((xa.y & 0xffffu) << 16u), f3 = __uint_as_float(xa.y & 0xffff0000u);
        float f4 = __uint_as_float((xa.z & 0xffffu) << 16u), f5 = __uint_as_float(xa.z & 0xffff0000u);
        float f6 = __uint_as_float((xa.w & 0xffffu) << 16u), f7 = __uint_as_float(xa.w & 0xffff0000u);
        float xsum = (f0 + f1 + f2 + f3) + (f4 + f5 + f6 + f7);
        float dot = f0*(float)((u0>>0u)&0x3fu)  + f1*(float)((u0>>6u)&0x3fu)
                  + f2*(float)((u0>>12u)&0x3fu) + f3*(float)((u0>>18u)&0x3fu)
                  + f4*(float)((u0>>24u)&0x3fu) + f5*(float)(((u0>>30u) | ((u1&0xfu)<<2u))&0x3fu)
                  + f6*(float)((u1>>4u)&0x3fu)  + f7*(float)((u1>>10u)&0x3fu);

        const uint4 xb_v = x_v4[xb + 1u];
        f0 = __uint_as_float((xb_v.x & 0xffffu) << 16u); f1 = __uint_as_float(xb_v.x & 0xffff0000u);
        f2 = __uint_as_float((xb_v.y & 0xffffu) << 16u); f3 = __uint_as_float(xb_v.y & 0xffff0000u);
        f4 = __uint_as_float((xb_v.z & 0xffffu) << 16u); f5 = __uint_as_float(xb_v.z & 0xffff0000u);
        f6 = __uint_as_float((xb_v.w & 0xffffu) << 16u); f7 = __uint_as_float(xb_v.w & 0xffff0000u);
        xsum += (f0 + f1 + f2 + f3) + (f4 + f5 + f6 + f7);
        dot += f0*(float)((u1>>16u)&0x3fu) + f1*(float)((u1>>22u)&0x3fu)
             + f2*(float)(((u1>>28u) | ((u2&0x3u)<<4u))&0x3fu) + f3*(float)((u2>>2u)&0x3fu)
             + f4*(float)((u2>>8u)&0x3fu)  + f5*(float)((u2>>14u)&0x3fu)
             + f6*(float)((u2>>20u)&0x3fu) + f7*(float)((u2>>26u)&0x3fu);

        acc += fmaf(dot, sc, xsum * bi);
    }
    const float r = warp_sum(acc);
    if (lane == 0u) {
        ((uint16_t*)(uintptr_t)p.y_addr)[(uint64_t)s * p.M + row] = f32_to_bf16(r);
    }
}

// ============================================================================
// 15b. Dedicated S=1 Coalesced 128-bit 6-bit Affine LM Head (6 KB s_w[4][384])
//      Grid: (ceil(M/4), 1, 1), Block: (128, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(128)
void qwen4_qmm_affine6_s1(QmmAffine6Args p) {
    __shared__ uint32_t s_w[4][384];

    const uint32_t sg = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + sg;
    if (row >= p.M) return;

    const uint4* x_v4 = (const uint4*)(uintptr_t)p.x_addr;
    const uint4* w_v4 = (const uint4*)(uintptr_t)p.w_addr;
    const uint16_t* s_buf = (const uint16_t*)(uintptr_t)p.s_addr;
    const uint16_t* b_buf = (const uint16_t*)(uintptr_t)p.b_addr;

    const uint64_t w_v4_base = (uint64_t)row * 96u;
    const uint64_t g_base = (uint64_t)row * 32u;

    const uint4 c0 = __ldg(&w_v4[w_v4_base + lane]);
    const uint4 c1 = __ldg(&w_v4[w_v4_base + 32u + lane]);
    const uint4 c2 = __ldg(&w_v4[w_v4_base + 64u + lane]);
    const uint32_t o0 = lane * 4u;
    s_w[sg][o0 + 0u] = c0.x; s_w[sg][o0 + 1u] = c0.y; s_w[sg][o0 + 2u] = c0.z; s_w[sg][o0 + 3u] = c0.w;
    const uint32_t o1 = (32u + lane) * 4u;
    s_w[sg][o1 + 0u] = c1.x; s_w[sg][o1 + 1u] = c1.y; s_w[sg][o1 + 2u] = c1.z; s_w[sg][o1 + 3u] = c1.w;
    const uint32_t o2 = (64u + lane) * 4u;
    s_w[sg][o2 + 0u] = c2.x; s_w[sg][o2 + 1u] = c2.y; s_w[sg][o2 + 2u] = c2.z; s_w[sg][o2 + 3u] = c2.w;
    __syncwarp();

    const float sc = bf16_to_f32(__ldg(&s_buf[g_base + lane]));
    const float bi = bf16_to_f32(__ldg(&b_buf[g_base + lane]));
    const uint32_t w_off = lane * 12u;
    const uint32_t x_off = lane * 8u;

    float dot = 0.0f;
    float xsum = 0.0f;
    #pragma unroll
    for (uint32_t b = 0u; b < 4u; ++b) {
        const uint32_t u0 = s_w[sg][w_off + b * 3u + 0u];
        const uint32_t u1 = s_w[sg][w_off + b * 3u + 1u];
        const uint32_t u2 = s_w[sg][w_off + b * 3u + 2u];
        const uint4 xa = x_v4[x_off + b * 2u];
        float f0 = __uint_as_float(xa.x << 16u), f1 = __uint_as_float(xa.x & 0xffff0000u);
        float f2 = __uint_as_float(xa.y << 16u), f3 = __uint_as_float(xa.y & 0xffff0000u);
        float f4 = __uint_as_float(xa.z << 16u), f5 = __uint_as_float(xa.z & 0xffff0000u);
        float f6 = __uint_as_float(xa.w << 16u), f7 = __uint_as_float(xa.w & 0xffff0000u);
        xsum += (f0 + f1 + f2 + f3) + (f4 + f5 + f6 + f7);
        dot += f0*(float)((u0>>0u)&0x3fu)  + f1*(float)((u0>>6u)&0x3fu)
             + f2*(float)((u0>>12u)&0x3fu) + f3*(float)((u0>>18u)&0x3fu)
             + f4*(float)((u0>>24u)&0x3fu) + f5*(float)(((u0>>30u) | ((u1&0xfu)<<2u))&0x3fu)
             + f6*(float)((u1>>4u)&0x3fu)  + f7*(float)((u1>>10u)&0x3fu);

        const uint4 xb = x_v4[x_off + b * 2u + 1u];
        f0 = __uint_as_float(xb.x << 16u); f1 = __uint_as_float(xb.x & 0xffff0000u);
        f2 = __uint_as_float(xb.y << 16u); f3 = __uint_as_float(xb.y & 0xffff0000u);
        f4 = __uint_as_float(xb.z << 16u); f5 = __uint_as_float(xb.z & 0xffff0000u);
        f6 = __uint_as_float(xb.w << 16u); f7 = __uint_as_float(xb.w & 0xffff0000u);
        xsum += (f0 + f1 + f2 + f3) + (f4 + f5 + f6 + f7);
        dot += f0*(float)((u1>>16u)&0x3fu) + f1*(float)((u1>>22u)&0x3fu)
             + f2*(float)(((u1>>28u) | ((u2&0x3u)<<4u))&0x3fu) + f3*(float)((u2>>2u)&0x3fu)
             + f4*(float)((u2>>8u)&0x3fu)  + f5*(float)((u2>>14u)&0x3fu)
             + f6*(float)((u2>>20u)&0x3fu) + f7*(float)((u2>>26u)&0x3fu);
    }

    const float r0 = warp_sum(fmaf(dot, sc, xsum * bi));
    if (lane == 0u) {
        ((uint16_t*)(uintptr_t)p.y_addr)[row] = f32_to_bf16(r0);
    }
}

// ============================================================================
// 16. Fast 2-Stage 64-WG Parallel Vectorized Argmax (bit-exact lowest-idx tie-break)
//     phase 0: Grid (64, S, 1), Block (256, 1, 1)
//     phase 1: Grid (1,  S, 1), Block (256, 1, 1)
// ============================================================================
struct ArgmaxFastArgs {
    uint64_t logits_bf16;
    uint64_t part_val_addr;
    uint64_t part_idx_addr;
    uint64_t out_tok_addr;
    uint64_t out_val_addr;
    uint64_t cand_cnt_addr;
    uint32_t vocab_size;
    uint32_t phase;
};

extern "C" __global__ __launch_bounds__(256)
void qwen4_argmax_fast(ArgmaxFastArgs p) {
    __shared__ float sg_val[8];
    __shared__ uint32_t sg_idx[8];

    const uint32_t s = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t sg = tid >> 5u;
    const uint32_t lane = tid & 31u;

    if (p.phase == 0u) {
        const uint32_t wg = blockIdx.x;
        const uint32_t v4_vocab = p.vocab_size >> 3u;
        const uint64_t base_v4 = (uint64_t)s * v4_vocab;
        const uint4* in_v4 = (const uint4*)(uintptr_t)p.logits_bf16;

        float best_v = __int_as_float(0xff800000);
        uint32_t best_i = 0xffffffffu;
        const uint32_t stride = 64u * 256u;
        for (uint32_t vi = wg * 256u + tid; vi < v4_vocab; vi += stride) {
            const uint4 xv = in_v4[base_v4 + vi];
            const uint32_t i0 = vi << 3u;
            const float vals[8] = {
                __uint_as_float((xv.x & 0xffffu) << 16u), __uint_as_float(xv.x & 0xffff0000u),
                __uint_as_float((xv.y & 0xffffu) << 16u), __uint_as_float(xv.y & 0xffff0000u),
                __uint_as_float((xv.z & 0xffffu) << 16u), __uint_as_float(xv.z & 0xffff0000u),
                __uint_as_float((xv.w & 0xffffu) << 16u), __uint_as_float(xv.w & 0xffff0000u),
            };
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                if (vals[j] > best_v || (vals[j] == best_v && (i0 + j) < best_i)) {
                    best_v = vals[j];
                    best_i = i0 + j;
                }
            }
        }
        const float smax = warp_max(best_v);
        const uint32_t sidx = warp_min_u32((best_v == smax) ? best_i : 0xffffffffu);
        if (lane == 0u) { sg_val[sg] = smax; sg_idx[sg] = sidx; }
        __syncthreads();
        if (tid == 0u) {
            float bv = sg_val[0]; uint32_t bi = sg_idx[0];
            for (uint32_t k = 1u; k < 8u; ++k) {
                if (sg_val[k] > bv || (sg_val[k] == bv && sg_idx[k] < bi)) {
                    bv = sg_val[k]; bi = sg_idx[k];
                }
            }
            ((float*)(uintptr_t)p.part_val_addr)[s * 64u + wg] = bv;
            ((uint32_t*)(uintptr_t)p.part_idx_addr)[s * 64u + wg] = bi;
        }
    } else {
        float bv = __int_as_float(0xff800000);
        uint32_t bi = 0xffffffffu;
        if (tid < 64u) {
            bv = ((const float*)(uintptr_t)p.part_val_addr)[s * 64u + tid];
            bi = ((const uint32_t*)(uintptr_t)p.part_idx_addr)[s * 64u + tid];
        }
        const float smax = warp_max(bv);
        const uint32_t sidx = warp_min_u32((bv == smax && isfinite(smax)) ? bi : 0xffffffffu);
        if (lane == 0u) { sg_val[sg] = smax; sg_idx[sg] = sidx; }
        __syncthreads();
        if (tid == 0u) {
            float fv = sg_val[0]; uint32_t fi = sg_idx[0];
            if (sg_val[1] > fv || (sg_val[1] == fv && sg_idx[1] < fi)) {
                fv = sg_val[1]; fi = sg_idx[1];
            }
            ((uint32_t*)(uintptr_t)p.out_tok_addr)[s] = fi;
            if (p.out_val_addr != 0ull) ((float*)(uintptr_t)p.out_val_addr)[s] = fv;
            if (p.cand_cnt_addr != 0ull) ((uint32_t*)(uintptr_t)p.cand_cnt_addr)[s] = 0u;
        }
    }
}


// ============================================================================
// 17. MTP Pre-Layer Helpers (mode 0=rmsnorm, 1=4-stream combine, 2=bf16 copy, 3=spec seed)
// ============================================================================
struct MtpPrepArgs {
    uint64_t a_addr;
    uint64_t b_addr;
    uint64_t c_addr;
    uint32_t dim;
    float eps;
    uint32_t mode;
    uint32_t _pad0;
};

extern "C" __global__ __launch_bounds__(256)
void qwen4_mtp_prep(MtpPrepArgs p) {
    __shared__ float sg_sq[8];
    __shared__ float s_inv;

    const uint32_t tid = threadIdx.x;
    const uint32_t sg = tid >> 5u;
    const uint32_t lane = tid & 31u;

    if (p.mode == 0u) {
        const uint32_t s = blockIdx.x;
        const uint32_t base = s * p.dim;
        const uint16_t* in_b = (const uint16_t*)(uintptr_t)p.a_addr;
        float sum_sq = 0.0f;
        for (uint32_t i = tid; i < p.dim; i += 256u) {
            const float v = bf16_to_f32(in_b[base + i]);
            sum_sq += v * v;
        }
        const float ws = warp_sum(sum_sq);
        if (lane == 0u) sg_sq[sg] = ws;
        __syncthreads();
        if (tid == 0u) {
            const float tot = (sg_sq[0] + sg_sq[1]) + (sg_sq[2] + sg_sq[3])
                            + (sg_sq[4] + sg_sq[5]) + (sg_sq[6] + sg_sq[7]);
            s_inv = rsqrtf(tot / (float)p.dim + p.eps);
        }
        __syncthreads();
        const float inv_r = s_inv;
        const uint16_t* wb = (const uint16_t*)(uintptr_t)p.b_addr;
        uint16_t* ob = (uint16_t*)(uintptr_t)p.c_addr;
        for (uint32_t i = tid; i < p.dim; i += 256u) {
            const float v = bf16_to_f32(in_b[base + i]);
            ob[base + i] = f32_to_bf16((v * inv_r) * bf16_to_f32(__ldg(&wb[i])));
        }
    } else if (p.mode == 1u) {
        const uint32_t d = blockIdx.x * 256u + tid;
        const uint32_t s = blockIdx.y;
        if (d >= p.dim) return;
        const float ev = bf16_to_f32(((const uint16_t*)(uintptr_t)p.b_addr)[s * p.dim + d]);
        const uint16_t* hf = (const uint16_t*)(uintptr_t)p.a_addr;
        uint16_t* ob = (uint16_t*)(uintptr_t)p.c_addr;
        const uint32_t base = s * (4u * p.dim) + d;
        for (uint32_t c = 0u; c < 4u; ++c) {
            const float hv = bf16_to_f32(hf[base + c * p.dim]);
            ob[base + c * p.dim] = f32_to_bf16(hv + ev);
        }
    } else if (p.mode == 2u) {
        const uint32_t i = blockIdx.x * 256u + tid;
        if (i >= p.dim) return;
        ((uint16_t*)(uintptr_t)p.c_addr)[i] = ((const uint16_t*)(uintptr_t)p.a_addr)[i];
    } else {
        if (tid == 0u) {
            uint32_t* dst = (uint32_t*)(uintptr_t)p.c_addr;
            const uint32_t* tok_in = (const uint32_t*)(uintptr_t)p.a_addr;
            const uint32_t* out_t = (const uint32_t*)(uintptr_t)p.b_addr;
            for (uint32_t k = 0u; k + 1u < p.dim; ++k) {
                const uint32_t t = tok_in[k + 1u];
                dst[k] = (t < 248320u) ? t : 0u;
            }
            const uint32_t last_t = out_t[p.dim - 1u];
            dst[p.dim - 1u] = (last_t < 248320u) ? last_t : 0u;
        }
    }
}

// ============================================================================
// 18. FullAttention Q/K RMSNorm + Partial NeoX RoPE (64) + Symmetric Q8_0 KV Write
//     Grid: (20, S, 1), Block: (256, 1, 1)
// ============================================================================
struct AttnQkRopeQ8Args {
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
};

static __device__ __forceinline__ float qk_norm_partial_rope_q8(
    float v, uint64_t nw_addr, uint32_t my_pos, uint32_t tid,
    float rope_theta, float eps, float* sg_tmp, float* s_vec
) {
    const uint32_t sg = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const float ws = warp_sum(v * v);
    if (lane == 0u) sg_tmp[sg] = ws;
    __syncthreads();
    const float tot = (sg_tmp[0] + sg_tmp[1]) + (sg_tmp[2] + sg_tmp[3])
                    + (sg_tmp[4] + sg_tmp[5]) + (sg_tmp[6] + sg_tmp[7]);
    const float inv_r = rsqrtf(tot * (1.0f / 256.0f) + eps);
    const float normed = (v * inv_r) * bf16_to_f32(__ldg(&((const uint16_t*)(uintptr_t)nw_addr)[tid]));
    if (tid < 64u) s_vec[tid] = normed;
    __syncthreads();

    if (tid < 64u) {
        const uint32_t pair = tid & 31u;
        const float freq = __expf(-__logf(rope_theta) * ((float)(pair * 2u) * (1.0f / 64.0f)));
        const float angle = (float)my_pos * freq;
        float sn, c;
        __sincosf(angle, &sn, &c);
        const float x1 = s_vec[pair];
        const float x2 = s_vec[pair + 32u];
        return (tid < 32u) ? (x1 * c - x2 * sn) : (x2 * c + x1 * sn);
    }
    return normed;
}

static __device__ __forceinline__ void write_q8_vec(
    float val, uint64_t data_addr, uint64_t scale_addr,
    uint32_t h, uint32_t my_pos, uint32_t max_ctx, uint32_t tid, float* sg_tmp
) {
    const uint32_t sg = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const float smax = warp_max(fabsf(val));
    if (lane == 0u) sg_tmp[sg] = smax;
    __syncthreads();
    const float m0 = fmaxf(fmaxf(sg_tmp[0], sg_tmp[1]), fmaxf(sg_tmp[2], sg_tmp[3]));
    const float m1 = fmaxf(fmaxf(sg_tmp[4], sg_tmp[5]), fmaxf(sg_tmp[6], sg_tmp[7]));
    const float max_abs = fmaxf(m0, m1);

    const float scale = max_abs * (1.0f / 127.0f);
    const float inv_s = (max_abs > 0.0f) ? (127.0f / max_abs) : 0.0f;
    const int32_t qi = max(-127, min(127, __float2int_rn(val * inv_s)));
    const uint32_t b = ((uint32_t)qi) & 0xffu;

    const uint32_t base_l = lane & ~3u;
    const uint32_t b0 = __shfl_sync(0xffffffffu, b, base_l + 0u);
    const uint32_t b1 = __shfl_sync(0xffffffffu, b, base_l + 1u);
    const uint32_t b2 = __shfl_sync(0xffffffffu, b, base_l + 2u);
    const uint32_t b3 = __shfl_sync(0xffffffffu, b, base_l + 3u);

    if ((lane & 3u) == 0u) {
        const uint64_t word_idx = ((uint64_t)h * max_ctx + my_pos) * 64ull + (tid >> 2u);
        ((uint32_t*)(uintptr_t)data_addr)[word_idx] = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
    }
    if (tid == 0u) {
        ((float*)(uintptr_t)scale_addr)[(uint64_t)h * max_ctx + my_pos] = scale;
    }
}

extern "C" __global__ __launch_bounds__(256)
void qwen4_attn_qk_rope_q8(AttnQkRopeQ8Args p) {
    __shared__ float s_vec[64];
    __shared__ float sg_tmp[8];

    const uint32_t wg = blockIdx.x;
    const uint32_t s = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t base_pos = (p.pos_addr != 0ull) ? ((const uint32_t*)(uintptr_t)p.pos_addr)[0] : p.pos0;
    const uint32_t my_pos = base_pos + s;

    if (wg < 16u) {
        if (p.q_out_addr == 0ull) return;
        const uint32_t h = wg;
        const uint32_t q_idx = (p.k_in_addr == 0ull) ? (s * 4096u + h * 256u + tid) : (s * 8192u + h * 512u + tid);
        const float v = bf16_to_f32(((const uint16_t*)(uintptr_t)p.qg_in_addr)[q_idx]);
        const float rot = qk_norm_partial_rope_q8(v, p.q_norm_addr, my_pos, tid, p.rope_theta, p.eps, sg_tmp, s_vec);
        ((uint16_t*)(uintptr_t)p.q_out_addr)[s * 4096u + h * 256u + tid] = f32_to_bf16(rot);
    } else if (wg < 18u) {
        if (p.k_in_addr == 0ull) return;
        const uint32_t h = wg - 16u;
        const float v = bf16_to_f32(((const uint16_t*)(uintptr_t)p.k_in_addr)[s * 512u + h * 256u + tid]);
        const float rot = qk_norm_partial_rope_q8(v, p.k_norm_addr, my_pos, tid, p.rope_theta, p.eps, sg_tmp, s_vec);
        write_q8_vec(rot, p.k_cache_addr, p.k_scale_addr, h, my_pos, p.max_ctx, tid, sg_tmp);
    } else {
        if (p.k_in_addr == 0ull) return;
        const uint32_t h = wg - 18u;
        const float v = bf16_to_f32(((const uint16_t*)(uintptr_t)p.v_in_addr)[s * 512u + h * 256u + tid]);
        write_q8_vec(v, p.v_cache_addr, p.v_scale_addr, h, my_pos, p.max_ctx, tid, sg_tmp);
    }
}

// ============================================================================
// 19. FullAttention Causal GQA SDPA for Symmetric Q8_0 KV Cache
//     phase 0: Grid (16, S, 1), Block (256, 1, 1)
//     phase 1: Grid (2,  S, num_splits), Block (256, 1, 1)
//     phase 2: Grid (16, S, 1), Block (256, 1, 1)
// ============================================================================
struct AttnSdpaQ8Args {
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
    uint32_t seq_len;
    uint64_t pos_addr;
};

static __device__ __forceinline__ float s8_at(uint32_t w, uint32_t shift) {
    return (float)(int8_t)((w >> shift) & 0xffu);
}

static __device__ __forceinline__ void run_kv_loop_q8(
    const AttnSdpaQ8Args& p,
    uint32_t kv_h, uint32_t kp_start, uint32_t kp_end, uint32_t kp_step, uint32_t lane,
    float q0, float q1, float q2, float q3, float q4, float q5, float q6, float q7,
    float& m, float& l,
    float& a0, float& a1, float& a2, float& a3,
    float& a4, float& a5, float& a6, float& a7
) {
    const uint2* k_v2 = (const uint2*)(uintptr_t)p.k_cache_addr;
    const uint2* v_v2 = (const uint2*)(uintptr_t)p.v_cache_addr;
    const float* k_sc = (const float*)(uintptr_t)p.k_scale_addr;
    const float* v_sc = (const float*)(uintptr_t)p.v_scale_addr;
    const uint64_t sc_base = (uint64_t)kv_h * p.max_ctx;
    const uint64_t kv_base_v2 = sc_base * 32ull;

    m = -1e30f;
    l = 0.0f;
    a0 = 0.0f; a1 = 0.0f; a2 = 0.0f; a3 = 0.0f;
    a4 = 0.0f; a5 = 0.0f; a6 = 0.0f; a7 = 0.0f;

    for (uint32_t kp = kp_start; kp < kp_end; kp += kp_step) {
        const uint64_t off_v2 = kv_base_v2 + (uint64_t)kp * 32ull + lane;
        const uint2 kv = k_v2[off_v2];
        const uint2 vv = v_v2[off_v2];
        const float ks = k_sc[sc_base + kp];
        const float vs = v_sc[sc_base + kp];

        const float dot_p =
            q0 * s8_at(kv.x,  0u) + q1 * s8_at(kv.x,  8u) + q2 * s8_at(kv.x, 16u) + q3 * s8_at(kv.x, 24u) +
            q4 * s8_at(kv.y,  0u) + q5 * s8_at(kv.y,  8u) + q6 * s8_at(kv.y, 16u) + q7 * s8_at(kv.y, 24u);
        const float score = warp_sum(dot_p) * (ks * p.scale);

        float alpha = 1.0f;
        float beta;
        if (score > m) {
            alpha = (l > 0.0f) ? expf(m - score) : 0.0f;
            beta = 1.0f;
            m = score;
        } else {
            beta = expf(score - m);
        }
        const float bv = beta * vs;
        a0 = fmaf(a0, alpha, bv * s8_at(vv.x,  0u));
        a1 = fmaf(a1, alpha, bv * s8_at(vv.x,  8u));
        a2 = fmaf(a2, alpha, bv * s8_at(vv.x, 16u));
        a3 = fmaf(a3, alpha, bv * s8_at(vv.x, 24u));
        a4 = fmaf(a4, alpha, bv * s8_at(vv.y,  0u));
        a5 = fmaf(a5, alpha, bv * s8_at(vv.y,  8u));
        a6 = fmaf(a6, alpha, bv * s8_at(vv.y, 16u));
        a7 = fmaf(a7, alpha, bv * s8_at(vv.y, 24u));
        l = fmaf(l, alpha, beta);
    }
}

extern "C" __global__ __launch_bounds__(256)
void qwen4_attn_sdpa_q8(AttnSdpaQ8Args p) {
    __shared__ float s_m[128];
    __shared__ float s_l[128];
    __shared__ float s_a[8][256];

    const uint32_t s = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t sg = tid >> 5u;
    const uint32_t lane = tid & 31u;

    if (p.phase == 2u) {
        const uint32_t hq = blockIdx.x;
        const uint32_t base_part = (s * 16u + hq) * p.num_splits;
        const float* s_f32 = (const float*)(uintptr_t)p.split_addr;
        if (tid < p.num_splits) {
            const uint32_t meta_off = (base_part + tid) * 260u;
            s_m[tid] = s_f32[meta_off + 256u];
            s_l[tid] = s_f32[meta_off + 257u];
        }
        __syncthreads();
        if (tid == 0u) {
            float m_max = s_m[0];
            for (uint32_t k = 1u; k < p.num_splits; ++k) m_max = fmaxf(m_max, s_m[k]);
            float l_tot = 0.0f;
            for (uint32_t k = 0u; k < p.num_splits; ++k) {
                const float ls = s_l[k];
                const float w = (ls > 0.0f) ? expf(s_m[k] - m_max) : 0.0f;
                s_m[k] = w;
                l_tot = fmaf(ls, w, l_tot);
            }
            s_l[0] = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
        }
        __syncthreads();
        float v_tot = 0.0f;
        for (uint32_t k = 0u; k < p.num_splits; ++k) {
            const float w = s_m[k];
            if (w > 0.0f) {
                v_tot = fmaf(s_f32[(base_part + k) * 260u + tid], w, v_tot);
            }
        }
        const float o_val = v_tot * s_l[0];
        const float g_val = bf16_to_f32(((const uint16_t*)(uintptr_t)p.qg_addr)[s * 8192u + hq * 512u + 256u + tid]);
        ((uint16_t*)(uintptr_t)p.out_addr)[s * 4096u + hq * 256u + tid] = f32_to_bf16(o_val / (1.0f + expf(-g_val)));
        return;
    }

    const uint32_t base_pos = (p.pos_addr != 0ull) ? ((const uint32_t*)(uintptr_t)p.pos_addr)[0] : p.pos0;
    const uint32_t my_pos = base_pos + s;
    const uint32_t hq = (p.phase == 1u) ? (blockIdx.x * 8u + sg) : blockIdx.x;
    const uint32_t kv_h = (p.phase == 1u) ? blockIdx.x : (hq >> 3u);

    const uint4 qv = ((const uint4*)(uintptr_t)p.q_addr)[s * 512u + hq * 32u + lane];
    const float q0 = __uint_as_float((qv.x & 0xffffu) << 16u), q1 = __uint_as_float(qv.x & 0xffff0000u);
    const float q2 = __uint_as_float((qv.y & 0xffffu) << 16u), q3 = __uint_as_float(qv.y & 0xffff0000u);
    const float q4 = __uint_as_float((qv.z & 0xffffu) << 16u), q5 = __uint_as_float(qv.z & 0xffff0000u);
    const float q6 = __uint_as_float((qv.w & 0xffffu) << 16u), q7 = __uint_as_float(qv.w & 0xffff0000u);

    float m, l, a0, a1, a2, a3, a4, a5, a6, a7;
    if (p.phase == 1u) {
        const uint32_t sp = blockIdx.z;
        const uint32_t total_kv = my_pos + 1u;
        const uint32_t chunk = (total_kv + p.num_splits - 1u) / p.num_splits;
        const uint32_t kp_start = sp * chunk;
        const uint32_t kp_end = min(kp_start + chunk, total_kv);
        run_kv_loop_q8(p, kv_h, kp_start, kp_end, 1u, lane, q0, q1, q2, q3, q4, q5, q6, q7, m, l, a0, a1, a2, a3, a4, a5, a6, a7);

        const uint32_t part_idx = (s * 16u + hq) * p.num_splits + sp;
        float4* split_v4 = (float4*)(uintptr_t)p.split_addr;
        split_v4[part_idx * 65u + lane * 2u + 0u] = make_float4(a0, a1, a2, a3);
        split_v4[part_idx * 65u + lane * 2u + 1u] = make_float4(a4, a5, a6, a7);
        if (lane == 0u) {
            float* s_f32 = (float*)(uintptr_t)p.split_addr;
            s_f32[part_idx * 260u + 256u] = m;
            s_f32[part_idx * 260u + 257u] = l;
        }
        return;
    }

    run_kv_loop_q8(p, kv_h, sg, my_pos + 1u, 8u, lane, q0, q1, q2, q3, q4, q5, q6, q7, m, l, a0, a1, a2, a3, a4, a5, a6, a7);

    if (lane == 0u) { s_m[sg] = m; s_l[sg] = l; }
    const uint32_t d_base = lane * 8u;
    s_a[sg][d_base + 0u] = a0; s_a[sg][d_base + 1u] = a1;
    s_a[sg][d_base + 2u] = a2; s_a[sg][d_base + 3u] = a3;
    s_a[sg][d_base + 4u] = a4; s_a[sg][d_base + 5u] = a5;
    s_a[sg][d_base + 6u] = a6; s_a[sg][d_base + 7u] = a7;
    __syncthreads();

    float m_max = s_m[0];
    for (uint32_t k = 1u; k < 8u; ++k) m_max = fmaxf(m_max, s_m[k]);
    float l_tot = 0.0f, v_tot = 0.0f;
    for (uint32_t k = 0u; k < 8u; ++k) {
        const float ls = s_l[k];
        if (ls > 0.0f) {
            const float w = expf(s_m[k] - m_max);
            l_tot = fmaf(ls, w, l_tot);
            v_tot = fmaf(s_a[k][tid], w, v_tot);
        }
    }
    const float o_val = v_tot / l_tot;
    const float g_val = bf16_to_f32(((const uint16_t*)(uintptr_t)p.qg_addr)[s * 8192u + hq * 512u + 256u + tid]);
    ((uint16_t*)(uintptr_t)p.out_addr)[s * 4096u + hq * 256u + tid] = f32_to_bf16(o_val / (1.0f + expf(-g_val)));
}

// ============================================================================
// 20. Dedicated S=2 Weight-Sharing 8-bit Affine MatMul (1-step prefetch!)
//     Grid: (ceil(M/4), 1, 1), Block: (128, 1, 1)
// ============================================================================
static __device__ __forceinline__ void store_qmm8_s2(const QmmAffine8Args& p, uint32_t s_idx, uint32_t row, uint32_t lane, float acc) {
    const float rs = warp_sum(acc);
    if (lane == 0u) {
        const uint64_t out_idx = (uint64_t)s_idx * p.M + row;
        if (p.out_mode == 0u) {
            ((uint16_t*)(uintptr_t)p.y_addr)[out_idx] = f32_to_bf16(rs);
        } else if (p.out_mode == 4u) {
            const float xv = bf16_to_f32(f32_to_bf16(rs));
            const float* inj = (const float*)(uintptr_t)p.extra_addr;
            uint16_t* hyp = (uint16_t*)(uintptr_t)p.y_addr;
            const uint64_t hb = (uint64_t)s_idx * (4u * p.M) + row;
            for (uint32_t c = 0u; c < 4u; ++c) {
                const float hv = bf16_to_f32(hyp[hb + (uint64_t)c * p.M]);
                hyp[hb + (uint64_t)c * p.M] = f32_to_bf16(fmaf(xv, inj[s_idx * 4u + c], hv));
            }
        } else {
            ((float*)(uintptr_t)p.y_addr)[out_idx] = rs;
        }
    }
}

extern "C" __global__ __launch_bounds__(128)
void qwen4_qmm_affine8_s2(QmmAffine8Args p) {
    const uint32_t sg = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + sg;
    if (row >= p.M) return;

    const uint32_t v4w_per_row = p.K >> 4u;
    const uint32_t v4x_per_row = p.K >> 3u;
    const uint32_t g_shift = (p.group_size == 128u) ? 3u : 2u;
    const uint32_t groups_per_row = v4w_per_row >> g_shift;

    const uint4* x_v4 = (const uint4*)(uintptr_t)p.x_addr;
    const uint4* w_v4 = (const uint4*)(uintptr_t)p.w_addr;
    const uint16_t* s_buf = (const uint16_t*)(uintptr_t)p.s_addr;
    const uint16_t* b_buf = (const uint16_t*)(uintptr_t)p.b_addr;

    const uint64_t w_base = (uint64_t)row * v4w_per_row;
    const uint64_t g_base = (uint64_t)row * groups_per_row;

    float a0 = 0.0f, a1 = 0.0f;
    uint4 ww_next = (lane < v4w_per_row) ? __ldg(&w_v4[w_base + lane]) : make_uint4(0u, 0u, 0u, 0u);
    uint32_t g_next = lane >> g_shift;
    float sc_next = (lane < v4w_per_row) ? bf16_to_f32(__ldg(&s_buf[g_base + g_next])) : 0.0f;
    float bi_next = (lane < v4w_per_row) ? bf16_to_f32(__ldg(&b_buf[g_base + g_next])) : 0.0f;

#define HALF8_QMM_S2(WLO, WHI, XOFF) do { \
    const uint4 xv0 = x_v4[(XOFF)]; \
    const uint4 xv1 = x_v4[v4x_per_row + (XOFF)]; \
    float d0_a, s0_a, d1_a, s1_a; \
    { \
        const float q0 = (float)(((WLO) >> 0u) & 0xffu), q1 = (float)(((WLO) >> 8u) & 0xffu); \
        const float q2 = (float)(((WLO) >> 16u) & 0xffu), q3 = (float)(((WLO) >> 24u) & 0xffu); \
        float x0 = __uint_as_float(xv0.x << 16u), x1 = __uint_as_float(xv0.x & 0xffff0000u); \
        float x2 = __uint_as_float(xv0.y << 16u), x3 = __uint_as_float(xv0.y & 0xffff0000u); \
        d0_a = x0*q0 + x1*q1 + x2*q2 + x3*q3; \
        s0_a = x0 + x1 + x2 + x3; \
        x0 = __uint_as_float(xv1.x << 16u); x1 = __uint_as_float(xv1.x & 0xffff0000u); \
        x2 = __uint_as_float(xv1.y << 16u); x3 = __uint_as_float(xv1.y & 0xffff0000u); \
        d1_a = x0*q0 + x1*q1 + x2*q2 + x3*q3; \
        s1_a = x0 + x1 + x2 + x3; \
    } \
    float d0_b, s0_b, d1_b, s1_b; \
    { \
        const float q0 = (float)(((WHI) >> 0u) & 0xffu), q1 = (float)(((WHI) >> 8u) & 0xffu); \
        const float q2 = (float)(((WHI) >> 16u) & 0xffu), q3 = (float)(((WHI) >> 24u) & 0xffu); \
        float x0 = __uint_as_float(xv0.z << 16u), x1 = __uint_as_float(xv0.z & 0xffff0000u); \
        float x2 = __uint_as_float(xv0.w << 16u), x3 = __uint_as_float(xv0.w & 0xffff0000u); \
        d0_b = x0*q0 + x1*q1 + x2*q2 + x3*q3; \
        s0_b = x0 + x1 + x2 + x3; \
        x0 = __uint_as_float(xv1.z << 16u); x1 = __uint_as_float(xv1.z & 0xffff0000u); \
        x2 = __uint_as_float(xv1.w << 16u); x3 = __uint_as_float(xv1.w & 0xffff0000u); \
        d1_b = x0*q0 + x1*q1 + x2*q2 + x3*q3; \
        s1_b = x0 + x1 + x2 + x3; \
    } \
    a0 = fmaf(d0_a + d0_b, sc, fmaf(s0_a + s0_b, bi, a0)); \
    a1 = fmaf(d1_a + d1_b, sc, fmaf(s1_a + s1_b, bi, a1)); \
} while (0)

    for (uint32_t vi = lane; vi < v4w_per_row; vi += 32u) {
        const uint4 ww = ww_next;
        const float sc = sc_next;
        const float bi = bi_next;
        const uint32_t vi_n = vi + 32u;
        if (vi_n < v4w_per_row) {
            ww_next = __ldg(&w_v4[w_base + vi_n]);
            const uint32_t gn = vi_n >> g_shift;
            sc_next = bf16_to_f32(__ldg(&s_buf[g_base + gn]));
            bi_next = bf16_to_f32(__ldg(&b_buf[g_base + gn]));
        }
        const uint32_t xi = vi << 1u;
        HALF8_QMM_S2(ww.x, ww.y, xi);
        HALF8_QMM_S2(ww.z, ww.w, xi + 1u);
    }
#undef HALF8_QMM_S2

    store_qmm8_s2(p, 0u, row, lane, a0);
    store_qmm8_s2(p, 1u, row, lane, a1);
}

// ============================================================================
// 21. Even-S High-SM Split-K=8 Zero-Smem Weight-Sharing HC Down + Inject
//     Grid: (has_inj ? 260 : 256, S / 2, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(256)
void qwen4_hc_norm_down_s2_d(HcNormDownArgs p) {
    __shared__ float s_sg0[8];
    __shared__ float s_sg1[8];
    __shared__ float s_ss0[8];
    __shared__ float s_ss1[8];

    const uint32_t wg = blockIdx.x;
    const uint32_t s0 = blockIdx.y * 2u;
    const uint32_t sg = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;

    const bool is_inj = (wg >= 256u);
    const uint32_t row = is_inj ? (wg - 256u) : wg;

    const uint4* w_v4 = (const uint4*)(uintptr_t)(is_inj ? p.inj_w_addr : p.down_w_addr);
    const uint16_t* s_buf = (const uint16_t*)(uintptr_t)(is_inj ? p.inj_s_addr : p.down_s_addr);
    const uint16_t* b_buf = (const uint16_t*)(uintptr_t)(is_inj ? p.inj_b_addr : p.down_b_addr);

    const uint32_t x0_base = s0 * 1024u;
    const uint32_t x1_base = (s0 + 1u) * 1024u;
    const uint32_t w_base = row * 512u;
    const uint32_t g_base = row * 128u;
    const uint32_t vi0 = sg * 64u + lane;
    const uint32_t vi1 = vi0 + 32u;

    // Issue GDDR7 weight loads FIRST so fused in-register RMSNorm hides completely in their latency shadow!
    const uint4 ww0 = __ldg(&w_v4[w_base + vi0]);
    const uint4 ww1 = __ldg(&w_v4[w_base + vi1]);
    const uint32_t g0 = vi0 >> 2u;
    const uint32_t g1 = vi1 >> 2u;
    const float sc0 = bf16_to_f32(__ldg(&s_buf[g_base + g0]));
    const float bi0 = bf16_to_f32(__ldg(&b_buf[g_base + g0]));
    const float sc1 = bf16_to_f32(__ldg(&s_buf[g_base + g1]));
    const float bi1 = bf16_to_f32(__ldg(&b_buf[g_base + g1]));

    const uint32_t xo0 = vi0 << 1u;
    const uint32_t xo1 = vi1 << 1u;

    uint4 a0_0, a0_1, a1_0, a1_1;
    uint4 b0_0, b0_1, b1_0, b1_1;
    if (p.hyper_addr != 0ull) {
        const uint4* hyp_v4 = (const uint4*)(uintptr_t)p.hyper_addr;
        const uint4 ha0 = hyp_v4[x0_base + xo0];
        const uint4 ha1 = hyp_v4[x0_base + xo0 + 1u];
        const uint4 ha2 = hyp_v4[x0_base + xo1];
        const uint4 ha3 = hyp_v4[x0_base + xo1 + 1u];
        const uint4 hb0 = hyp_v4[x1_base + xo0];
        const uint4 hb1 = hyp_v4[x1_base + xo0 + 1u];
        const uint4 hb2 = hyp_v4[x1_base + xo1];
        const uint4 hb3 = hyp_v4[x1_base + xo1 + 1u];

        const float ws0 = warp_sum((sq8_u4(ha0) + sq8_u4(ha1)) + (sq8_u4(ha2) + sq8_u4(ha3)));
        const float ws1 = warp_sum((sq8_u4(hb0) + sq8_u4(hb1)) + (sq8_u4(hb2) + sq8_u4(hb3)));
        if (lane == 0u) { s_ss0[sg] = ws0; s_ss1[sg] = ws1; }
        __syncthreads();

        const uint32_t c_pair = sg & ~1u;
        const float inv_r0 = rsqrtf((s_ss0[c_pair] + s_ss0[c_pair + 1u]) * (1.0f / 2048.0f) + p.eps);
        const float inv_r1 = rsqrtf((s_ss1[c_pair] + s_ss1[c_pair + 1u]) * (1.0f / 2048.0f) + p.eps);
        const uint4* nw_v4 = (const uint4*)(uintptr_t)p.hc_norm_addr;
        {
            const uint4 nw = __ldg(&nw_v4[xo0]);
            a0_0 = norm8_u4(ha0, nw, inv_r0);
            b0_0 = norm8_u4(hb0, nw, inv_r1);
        }
        {
            const uint4 nw = __ldg(&nw_v4[xo0 + 1u]);
            a0_1 = norm8_u4(ha1, nw, inv_r0);
            b0_1 = norm8_u4(hb1, nw, inv_r1);
        }
        {
            const uint4 nw = __ldg(&nw_v4[xo1]);
            a1_0 = norm8_u4(ha2, nw, inv_r0);
            b1_0 = norm8_u4(hb2, nw, inv_r1);
        }
        {
            const uint4 nw = __ldg(&nw_v4[xo1 + 1u]);
            a1_1 = norm8_u4(ha3, nw, inv_r0);
            b1_1 = norm8_u4(hb3, nw, inv_r1);
        }
        if (wg == 0u) {
            uint4* out_n = (uint4*)(uintptr_t)p.hc_normed_addr;
            out_n[x0_base + xo0]      = a0_0;
            out_n[x0_base + xo0 + 1u] = a0_1;
            out_n[x0_base + xo1]      = a1_0;
            out_n[x0_base + xo1 + 1u] = a1_1;
            out_n[x1_base + xo0]      = b0_0;
            out_n[x1_base + xo0 + 1u] = b0_1;
            out_n[x1_base + xo1]      = b1_0;
            out_n[x1_base + xo1 + 1u] = b1_1;
        }
    } else {
        const uint4* x_v4 = (const uint4*)(uintptr_t)p.hc_normed_addr;
        a0_0 = x_v4[x0_base + xo0];      b0_0 = x_v4[x1_base + xo0];
        a0_1 = x_v4[x0_base + xo0 + 1u]; b0_1 = x_v4[x1_base + xo0 + 1u];
        a1_0 = x_v4[x0_base + xo1];      b1_0 = x_v4[x1_base + xo1];
        a1_1 = x_v4[x0_base + xo1 + 1u]; b1_1 = x_v4[x1_base + xo1 + 1u];
    }

    float a0 = 0.0f, a1 = 0.0f;
#define HC_HALF8_S2(WLO, WHI, XV0, XV1, SC, BI) do { \
    const uint4 xv0 = (XV0); \
    const uint4 xv1 = (XV1); \
    float d0_a, s0_a, d1_a, s1_a; \
    { \
        const float q0 = (float)(((WLO) >> 0u) & 0xffu), q1 = (float)(((WLO) >> 8u) & 0xffu); \
        const float q2 = (float)(((WLO) >> 16u) & 0xffu), q3 = (float)(((WLO) >> 24u) & 0xffu); \
        float x0 = __uint_as_float(xv0.x << 16u), x1 = __uint_as_float(xv0.x & 0xffff0000u); \
        float x2 = __uint_as_float(xv0.y << 16u), x3 = __uint_as_float(xv0.y & 0xffff0000u); \
        d0_a = x0*q0 + x1*q1 + x2*q2 + x3*q3; s0_a = x0 + x1 + x2 + x3; \
        x0 = __uint_as_float(xv1.x << 16u); x1 = __uint_as_float(xv1.x & 0xffff0000u); \
        x2 = __uint_as_float(xv1.y << 16u); x3 = __uint_as_float(xv1.y & 0xffff0000u); \
        d1_a = x0*q0 + x1*q1 + x2*q2 + x3*q3; s1_a = x0 + x1 + x2 + x3; \
    } \
    float d0_b, s0_b, d1_b, s1_b; \
    { \
        const float q0 = (float)(((WHI) >> 0u) & 0xffu), q1 = (float)(((WHI) >> 8u) & 0xffu); \
        const float q2 = (float)(((WHI) >> 16u) & 0xffu), q3 = (float)(((WHI) >> 24u) & 0xffu); \
        float x0 = __uint_as_float(xv0.z << 16u), x1 = __uint_as_float(xv0.z & 0xffff0000u); \
        float x2 = __uint_as_float(xv0.w << 16u), x3 = __uint_as_float(xv0.w & 0xffff0000u); \
        d0_b = x0*q0 + x1*q1 + x2*q2 + x3*q3; s0_b = x0 + x1 + x2 + x3; \
        x0 = __uint_as_float(xv1.z << 16u); x1 = __uint_as_float(xv1.z & 0xffff0000u); \
        x2 = __uint_as_float(xv1.w << 16u); x3 = __uint_as_float(xv1.w & 0xffff0000u); \
        d1_b = x0*q0 + x1*q1 + x2*q2 + x3*q3; s1_b = x0 + x1 + x2 + x3; \
    } \
    a0 = fmaf(d0_a + d0_b, (SC), fmaf(s0_a + s0_b, (BI), a0)); \
    a1 = fmaf(d1_a + d1_b, (SC), fmaf(s1_a + s1_b, (BI), a1)); \
} while (0)

    HC_HALF8_S2(ww0.x, ww0.y, a0_0, b0_0, sc0, bi0);
    HC_HALF8_S2(ww0.z, ww0.w, a0_1, b0_1, sc0, bi0);
    HC_HALF8_S2(ww1.x, ww1.y, a1_0, b1_0, sc1, bi1);
    HC_HALF8_S2(ww1.z, ww1.w, a1_1, b1_1, sc1, bi1);
#undef HC_HALF8_S2

    const float r0 = warp_sum(a0);
    const float r1 = warp_sum(a1);
    if (lane == 0u) { s_sg0[sg] = r0; s_sg1[sg] = r1; }
    __syncthreads();

    if (threadIdx.x == 0u) {
        const float sum0 = ((s_sg0[0] + s_sg0[1]) + (s_sg0[2] + s_sg0[3])) + ((s_sg0[4] + s_sg0[5]) + (s_sg0[6] + s_sg0[7]));
        const float sum1 = ((s_sg1[0] + s_sg1[1]) + (s_sg1[2] + s_sg1[3])) + ((s_sg1[4] + s_sg1[5]) + (s_sg1[6] + s_sg1[7]));
        const float v0 = bf16_to_f32(f32_to_bf16(sum0)) * 0.25f;
        const float v1 = bf16_to_f32(f32_to_bf16(sum1)) * 0.25f;
        if (is_inj) {
            float* io = (float*)(uintptr_t)p.inj_out_addr;
            io[(s0 + 0u) * 4u + row] = 2.0f / (1.0f + expf(-v0));
            io[(s0 + 1u) * 4u + row] = 2.0f / (1.0f + expf(-v1));
        } else {
            uint16_t* dob = (uint16_t*)(uintptr_t)p.down_out_addr;
            dob[(s0 + 0u) * 256u + row] = f32_to_bf16(v0 / (1.0f + expf(-v0)));
            dob[(s0 + 1u) * 256u + row] = f32_to_bf16(v1 / (1.0f + expf(-v1)));
        }
    }
}

// ============================================================================
// 22. Dedicated Even-S Weight-Sharing HC Up-Proj + Sigmoid * Normed + Mean4
//     Grid: (ceil(dim/4), S / 2, 1), Block: (128, 1, 1) (4-stream parallel load!)
// ============================================================================
extern "C" __global__ __launch_bounds__(128)
void qwen4_hc_up_s2(HcFuseArgs p) {
    const uint32_t sg = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t d = blockIdx.x * 4u + sg;
    if (d >= p.dim) return;
    const uint32_t s0 = blockIdx.y * 2u;
    const uint32_t s1 = s0 + 1u;

    const uint4* da_v4 = (const uint4*)(uintptr_t)p.a_addr;
    const uint4 xa = da_v4[s0 * 32u + lane];
    const uint4 xb = da_v4[s1 * 32u + lane];

    const float a0 = __uint_as_float(xa.x << 16u), a1 = __uint_as_float(xa.x & 0xffff0000u);
    const float a2 = __uint_as_float(xa.y << 16u), a3 = __uint_as_float(xa.y & 0xffff0000u);
    const float a4 = __uint_as_float(xa.z << 16u), a5 = __uint_as_float(xa.z & 0xffff0000u);
    const float a6 = __uint_as_float(xa.w << 16u), a7 = __uint_as_float(xa.w & 0xffff0000u);
    const float asum = (a0 + a1 + a2 + a3) + (a4 + a5 + a6 + a7);

    const float b0 = __uint_as_float(xb.x << 16u), b1 = __uint_as_float(xb.x & 0xffff0000u);
    const float b2 = __uint_as_float(xb.y << 16u), b3 = __uint_as_float(xb.y & 0xffff0000u);
    const float b4 = __uint_as_float(xb.z << 16u), b5 = __uint_as_float(xb.z & 0xffff0000u);
    const float b6 = __uint_as_float(xb.w << 16u), b7 = __uint_as_float(xb.w & 0xffff0000u);
    const float bsum = (b0 + b1 + b2 + b3) + (b4 + b5 + b6 + b7);

    const uint2* w_v2 = (const uint2*)(uintptr_t)p.b_addr;
    const uint16_t* s_buf = (const uint16_t*)(uintptr_t)p.c_addr;
    const uint16_t* b_buf = (const uint16_t*)(uintptr_t)p.d_addr;
    const uint16_t* norm_buf = (const uint16_t*)(uintptr_t)p.e_addr;
    const uint32_t g = lane >> 3u;

    const uint32_t r0 = d, r1 = p.dim + d, r2 = 2u * p.dim + d, r3 = 3u * p.dim + d;
    const uint2 ww0 = __ldg(&w_v2[r0 * 32u + lane]);
    const uint2 ww1 = __ldg(&w_v2[r1 * 32u + lane]);
    const uint2 ww2 = __ldg(&w_v2[r2 * 32u + lane]);
    const uint2 ww3 = __ldg(&w_v2[r3 * 32u + lane]);
    const float sc0 = bf16_to_f32(__ldg(&s_buf[r0 * 4u + g])), bi0 = bf16_to_f32(__ldg(&b_buf[r0 * 4u + g]));
    const float sc1 = bf16_to_f32(__ldg(&s_buf[r1 * 4u + g])), bi1 = bf16_to_f32(__ldg(&b_buf[r1 * 4u + g]));
    const float sc2 = bf16_to_f32(__ldg(&s_buf[r2 * 4u + g])), bi2 = bf16_to_f32(__ldg(&b_buf[r2 * 4u + g]));
    const float sc3 = bf16_to_f32(__ldg(&s_buf[r3 * 4u + g])), bi3 = bf16_to_f32(__ldg(&b_buf[r3 * 4u + g]));

    float mixed_acc0 = 0.0f, mixed_acc1 = 0.0f;
#define HC_UP_S2_CH(WW, SC, BI, ROW) do { \
    float w0 = (float)(((WW).x >> 0u) & 0xffu), w1 = (float)(((WW).x >> 8u) & 0xffu); \
    float w2 = (float)(((WW).x >> 16u) & 0xffu), w3 = (float)(((WW).x >> 24u) & 0xffu); \
    float dot0 = a0*w0 + a1*w1 + a2*w2 + a3*w3; \
    float dot1 = b0*w0 + b1*w1 + b2*w2 + b3*w3; \
    w0 = (float)(((WW).y >> 0u) & 0xffu); w1 = (float)(((WW).y >> 8u) & 0xffu); \
    w2 = (float)(((WW).y >> 16u) & 0xffu); w3 = (float)(((WW).y >> 24u) & 0xffu); \
    dot0 += a4*w0 + a5*w1 + a6*w2 + a7*w3; \
    dot1 += b4*w0 + b5*w1 + b6*w2 + b7*w3; \
    const float u_val0 = warp_sum(fmaf(dot0, (SC), asum * (BI))); \
    const float u_val1 = warp_sum(fmaf(dot1, (SC), bsum * (BI))); \
    if (lane == 0u) { \
        const float u_bf0 = bf16_to_f32(f32_to_bf16(u_val0)); \
        const float sig_u0 = 1.0f / (1.0f + expf(-u_bf0)); \
        mixed_acc0 = fmaf(sig_u0, bf16_to_f32(norm_buf[s0 * (4u * p.dim) + (ROW)]), mixed_acc0); \
        const float u_bf1 = bf16_to_f32(f32_to_bf16(u_val1)); \
        const float sig_u1 = 1.0f / (1.0f + expf(-u_bf1)); \
        mixed_acc1 = fmaf(sig_u1, bf16_to_f32(norm_buf[s1 * (4u * p.dim) + (ROW)]), mixed_acc1); \
    } \
} while (0)
    HC_UP_S2_CH(ww0, sc0, bi0, r0);
    HC_UP_S2_CH(ww1, sc1, bi1, r1);
    HC_UP_S2_CH(ww2, sc2, bi2, r2);
    HC_UP_S2_CH(ww3, sc3, bi3, r3);
#undef HC_UP_S2_CH

    if (lane == 0u) {
        uint16_t* ob = (uint16_t*)(uintptr_t)p.f_addr;
        ob[s0 * p.dim + d] = f32_to_bf16(mixed_acc0 * 0.25f);
        ob[s1 * p.dim + d] = f32_to_bf16(mixed_acc1 * 0.25f);
    }
}

// ============================================================================
// 23. Even-S Pair-Batched Shared Expert Affine8 (g=128) Gate + Up + SiLU*Up
//     Grid: (ceil(H/4), S / 2, 1), Block: (128, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(128)
void qwen4_sh_gate_up_s2(ShGateUpArgs p) {
    const uint32_t sg = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + sg;
    if (row >= p.H) return;

    const uint32_t s0 = blockIdx.y * 2u;
    const uint32_t v4w_per_row = p.K >> 4u;
    const uint32_t v4x_per_row = p.K >> 3u;
    const uint32_t x_base0 = s0 * v4x_per_row;
    const uint32_t x_base1 = x_base0 + v4x_per_row;
    const uint32_t groups_per_row = v4w_per_row >> 3u;

    const uint4* x_v4 = (const uint4*)(uintptr_t)p.x_addr;
    const uint4* gw_v4 = (const uint4*)(uintptr_t)p.gw_addr;
    const uint16_t* gs_b = (const uint16_t*)(uintptr_t)p.gs_addr;
    const uint16_t* gb_b = (const uint16_t*)(uintptr_t)p.gb_addr;
    const uint4* uw_v4 = (const uint4*)(uintptr_t)p.uw_addr;
    const uint16_t* us_b = (const uint16_t*)(uintptr_t)p.us_addr;
    const uint16_t* ub_b = (const uint16_t*)(uintptr_t)p.ub_addr;

    const uint32_t w_base = row * v4w_per_row;
    const uint32_t g_base = row * groups_per_row;

    float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
    for (uint32_t vi = lane; vi < v4w_per_row; vi += 32u) {
        const uint32_t g = vi >> 3u;
        const uint4 gw = __ldg(&gw_v4[w_base + vi]);
        const uint4 uw = __ldg(&uw_v4[w_base + vi]);
        const float sc_g = bf16_to_f32(__ldg(&gs_b[g_base + g]));
        const float bi_g = bf16_to_f32(__ldg(&gb_b[g_base + g]));
        const float sc_u = bf16_to_f32(__ldg(&us_b[g_base + g]));
        const float bi_u = bf16_to_f32(__ldg(&ub_b[g_base + g]));

        const uint32_t xi = vi << 1u;
        float dg0 = 0.0f, dg1 = 0.0f, du0 = 0.0f, du1 = 0.0f, asum = 0.0f, bsum = 0.0f;
        {
            const uint4 xv0 = x_v4[x_base0 + xi];
            const float a0 = __uint_as_float(xv0.x << 16u), a1 = __uint_as_float(xv0.x & 0xffff0000u);
            const float a2 = __uint_as_float(xv0.y << 16u), a3 = __uint_as_float(xv0.y & 0xffff0000u);
            const float a4 = __uint_as_float(xv0.z << 16u), a5 = __uint_as_float(xv0.z & 0xffff0000u);
            const float a6 = __uint_as_float(xv0.w << 16u), a7 = __uint_as_float(xv0.w & 0xffff0000u);
            asum = (a0 + a1 + a2 + a3) + (a4 + a5 + a6 + a7);

            const uint4 xv1 = x_v4[x_base1 + xi];
            const float b0 = __uint_as_float(xv1.x << 16u), b1 = __uint_as_float(xv1.x & 0xffff0000u);
            const float b2 = __uint_as_float(xv1.y << 16u), b3 = __uint_as_float(xv1.y & 0xffff0000u);
            const float b4 = __uint_as_float(xv1.z << 16u), b5 = __uint_as_float(xv1.z & 0xffff0000u);
            const float b6 = __uint_as_float(xv1.w << 16u), b7 = __uint_as_float(xv1.w & 0xffff0000u);
            bsum = (b0 + b1 + b2 + b3) + (b4 + b5 + b6 + b7);

            float w0 = (float)((gw.x>>0u)&0xffu), w1 = (float)((gw.x>>8u)&0xffu), w2 = (float)((gw.x>>16u)&0xffu), w3 = (float)((gw.x>>24u)&0xffu);
            float w4 = (float)((gw.y>>0u)&0xffu), w5 = (float)((gw.y>>8u)&0xffu), w6 = (float)((gw.y>>16u)&0xffu), w7 = (float)((gw.y>>24u)&0xffu);
            dg0 = a0*w0 + a1*w1 + a2*w2 + a3*w3 + a4*w4 + a5*w5 + a6*w6 + a7*w7;
            dg1 = b0*w0 + b1*w1 + b2*w2 + b3*w3 + b4*w4 + b5*w5 + b6*w6 + b7*w7;

            w0 = (float)((uw.x>>0u)&0xffu); w1 = (float)((uw.x>>8u)&0xffu); w2 = (float)((uw.x>>16u)&0xffu); w3 = (float)((uw.x>>24u)&0xffu);
            w4 = (float)((uw.y>>0u)&0xffu); w5 = (float)((uw.y>>8u)&0xffu); w6 = (float)((uw.y>>16u)&0xffu); w7 = (float)((uw.y>>24u)&0xffu);
            du0 = a0*w0 + a1*w1 + a2*w2 + a3*w3 + a4*w4 + a5*w5 + a6*w6 + a7*w7;
            du1 = b0*w0 + b1*w1 + b2*w2 + b3*w3 + b4*w4 + b5*w5 + b6*w6 + b7*w7;
        }
        {
            const uint4 xv0 = x_v4[x_base0 + xi + 1u];
            const float a0 = __uint_as_float(xv0.x << 16u), a1 = __uint_as_float(xv0.x & 0xffff0000u);
            const float a2 = __uint_as_float(xv0.y << 16u), a3 = __uint_as_float(xv0.y & 0xffff0000u);
            const float a4 = __uint_as_float(xv0.z << 16u), a5 = __uint_as_float(xv0.z & 0xffff0000u);
            const float a6 = __uint_as_float(xv0.w << 16u), a7 = __uint_as_float(xv0.w & 0xffff0000u);
            asum += (a0 + a1 + a2 + a3) + (a4 + a5 + a6 + a7);

            const uint4 xv1 = x_v4[x_base1 + xi + 1u];
            const float b0 = __uint_as_float(xv1.x << 16u), b1 = __uint_as_float(xv1.x & 0xffff0000u);
            const float b2 = __uint_as_float(xv1.y << 16u), b3 = __uint_as_float(xv1.y & 0xffff0000u);
            const float b4 = __uint_as_float(xv1.z << 16u), b5 = __uint_as_float(xv1.z & 0xffff0000u);
            const float b6 = __uint_as_float(xv1.w << 16u), b7 = __uint_as_float(xv1.w & 0xffff0000u);
            bsum += (b0 + b1 + b2 + b3) + (b4 + b5 + b6 + b7);

            float w0 = (float)((gw.z>>0u)&0xffu), w1 = (float)((gw.z>>8u)&0xffu), w2 = (float)((gw.z>>16u)&0xffu), w3 = (float)((gw.z>>24u)&0xffu);
            float w4 = (float)((gw.w>>0u)&0xffu), w5 = (float)((gw.w>>8u)&0xffu), w6 = (float)((gw.w>>16u)&0xffu), w7 = (float)((gw.w>>24u)&0xffu);
            dg0 += a0*w0 + a1*w1 + a2*w2 + a3*w3 + a4*w4 + a5*w5 + a6*w6 + a7*w7;
            dg1 += b0*w0 + b1*w1 + b2*w2 + b3*w3 + b4*w4 + b5*w5 + b6*w6 + b7*w7;

            w0 = (float)((uw.z>>0u)&0xffu); w1 = (float)((uw.z>>8u)&0xffu); w2 = (float)((uw.z>>16u)&0xffu); w3 = (float)((uw.z>>24u)&0xffu);
            w4 = (float)((uw.w>>0u)&0xffu); w5 = (float)((uw.w>>8u)&0xffu); w6 = (float)((uw.w>>16u)&0xffu); w7 = (float)((uw.w>>24u)&0xffu);
            du0 += a0*w0 + a1*w1 + a2*w2 + a3*w3 + a4*w4 + a5*w5 + a6*w6 + a7*w7;
            du1 += b0*w0 + b1*w1 + b2*w2 + b3*w3 + b4*w4 + b5*w5 + b6*w6 + b7*w7;
        }
        ag0 = fmaf(dg0, sc_g, fmaf(asum, bi_g, ag0));
        ag1 = fmaf(dg1, sc_g, fmaf(bsum, bi_g, ag1));
        au0 = fmaf(du0, sc_u, fmaf(asum, bi_u, au0));
        au1 = fmaf(du1, sc_u, fmaf(bsum, bi_u, au1));
    }

    const float gv0 = warp_sum(ag0), uv0 = warp_sum(au0);
    const float gv1 = warp_sum(ag1), uv1 = warp_sum(au1);
    if (lane == 0u) {
        uint16_t* ob = (uint16_t*)(uintptr_t)p.out_addr;
        const float gf0 = bf16_to_f32(f32_to_bf16(gv0)), uf0 = bf16_to_f32(f32_to_bf16(uv0));
        ob[s0 * p.H + row] = f32_to_bf16((gf0 / (1.0f + expf(-gf0))) * uf0);
        const float gf1 = bf16_to_f32(f32_to_bf16(gv1)), uf1 = bf16_to_f32(f32_to_bf16(uv1));
        ob[(s0 + 1u) * p.H + row] = f32_to_bf16((gf1 / (1.0f + expf(-gf1))) * uf1);
    }
}

// ============================================================================
// 24. S=2..8 Expert-Deduplicated MoE Fused Affine4 Gate + Up + SiLU*Up
//     Grid: (ceil(H/4), S * 8, 1), Block: (128, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(128)
void qwen4_moe_gate_up_s2(MoeGateUpArgs p) {
    const uint32_t sg = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t j = blockIdx.x * 4u + sg;
    if (j >= p.H) return;

    const uint32_t slot = blockIdx.y;
    const uint32_t S = gridDim.y >> 3u;
    const uint32_t s_primary = slot >> 3u;
    const uint32_t* idx_b = (const uint32_t*)(uintptr_t)p.idx_addr;
    const uint32_t expert = idx_b[slot];

    const uint32_t prior_end = s_primary << 3u;
    for (uint32_t k0 = 0u; k0 < prior_end; ++k0) {
        if (idx_b[k0] == expert) return;
    }

    const uint32_t wpr = p.K >> 3u;
    const uint32_t gpr = p.K >> 6u;
    const uint64_t row = (uint64_t)expert * p.H + j;
    const uint64_t w_v4_base = row * (wpr >> 2u);
    const uint64_t g_base = row * gpr;

    const uint4* x_v4 = (const uint4*)(uintptr_t)p.x_addr;
    const uint4* gw_v4 = (const uint4*)(uintptr_t)p.gw_addr;
    const uint16_t* gs = (const uint16_t*)(uintptr_t)p.gs_addr;
    const uint16_t* gb = (const uint16_t*)(uintptr_t)p.gb_addr;
    const uint4* uw_v4 = (const uint4*)(uintptr_t)p.uw_addr;
    const uint16_t* us = (const uint16_t*)(uintptr_t)p.us_addr;
    const uint16_t* ub = (const uint16_t*)(uintptr_t)p.ub_addr;

    const uint32_t g0 = lane >> 1u;
    const uint32_t g1 = 16u + g0;
    const float sc_g0 = bf16_to_f32(__ldg(&gs[g_base + g0]));
    const float bi_g0 = bf16_to_f32(__ldg(&gb[g_base + g0]));
    const float sc_g1 = bf16_to_f32(__ldg(&gs[g_base + g1]));
    const float bi_g1 = bf16_to_f32(__ldg(&gb[g_base + g1]));
    const float sc_u0 = bf16_to_f32(__ldg(&us[g_base + g0]));
    const float bi_u0 = bf16_to_f32(__ldg(&ub[g_base + g0]));
    const float sc_u1 = bf16_to_f32(__ldg(&us[g_base + g1]));
    const float bi_u1 = bf16_to_f32(__ldg(&ub[g_base + g1]));

    const uint4 gwa = __ldg(&gw_v4[w_v4_base + lane]);
    const uint4 gwb = __ldg(&gw_v4[w_v4_base + 32u + lane]);
    const uint4 uwa = __ldg(&uw_v4[w_v4_base + lane]);
    const uint4 uwb = __ldg(&uw_v4[w_v4_base + 32u + lane]);

#define ACC_W8_S2(XGRP, OFF, PG, PU, DG, DU, XSUM) do { \
    const uint4 xv = x_v4[(XGRP) + (OFF)]; \
    const float x0 = __uint_as_float(xv.x << 16u), x1 = __uint_as_float(xv.x & 0xffff0000u); \
    const float x2 = __uint_as_float(xv.y << 16u), x3 = __uint_as_float(xv.y & 0xffff0000u); \
    const float x4 = __uint_as_float(xv.z << 16u), x5 = __uint_as_float(xv.z & 0xffff0000u); \
    const float x6 = __uint_as_float(xv.w << 16u), x7 = __uint_as_float(xv.w & 0xffff0000u); \
    (XSUM) += (x0 + x1 + x2 + x3) + (x4 + x5 + x6 + x7); \
    (DG) += x0*(float)(((PG)>>0u)&0xfu)  + x1*(float)(((PG)>>4u)&0xfu)  + x2*(float)(((PG)>>8u)&0xfu)  + x3*(float)(((PG)>>12u)&0xfu) \
          + x4*(float)(((PG)>>16u)&0xfu) + x5*(float)(((PG)>>20u)&0xfu) + x6*(float)(((PG)>>24u)&0xfu) + x7*(float)(((PG)>>28u)&0xfu); \
    (DU) += x0*(float)(((PU)>>0u)&0xfu)  + x1*(float)(((PU)>>4u)&0xfu)  + x2*(float)(((PU)>>8u)&0xfu)  + x3*(float)(((PU)>>12u)&0xfu) \
          + x4*(float)(((PU)>>16u)&0xfu) + x5*(float)(((PU)>>20u)&0xfu) + x6*(float)(((PU)>>24u)&0xfu) + x7*(float)(((PU)>>28u)&0xfu); \
} while (0)

    for (uint32_t s2 = s_primary; s2 < S; ++s2) {
        int32_t out_slot = -1;
        if (s2 == s_primary) {
            out_slot = (int32_t)slot;
        } else {
            const uint32_t base2 = s2 << 3u;
            for (uint32_t k2 = 0u; k2 < 8u; ++k2) {
                if (idx_b[base2 + k2] == expert) {
                    out_slot = (int32_t)(base2 + k2);
                    break;
                }
            }
        }
        if (out_slot < 0) continue;
        // Prevent ptxas from LICM-hoisting 128 nibble-to-float unpacks out of the s2 loop (keeps regs<=60, stack=0).
        uint4 lgwa = gwa, lgwb = gwb, luwa = uwa, luwb = uwb;
        asm("" : "+r"(lgwa.x), "+r"(lgwa.y), "+r"(lgwa.z), "+r"(lgwa.w),
                 "+r"(lgwb.x), "+r"(lgwb.y), "+r"(lgwb.z), "+r"(lgwb.w),
                 "+r"(luwa.x), "+r"(luwa.y), "+r"(luwa.z), "+r"(luwa.w),
                 "+r"(luwb.x), "+r"(luwb.y), "+r"(luwb.z), "+r"(luwb.w));
        const uint32_t _xa = s2 * wpr + lane * 4u;
        const uint32_t _xb = _xa + 128u;
        float _dga = 0.0f, _dua = 0.0f, _xsa = 0.0f;
        float _dgb = 0.0f, _dub = 0.0f, _xsb = 0.0f;
        ACC_W8_S2(_xa, 0u, lgwa.x, luwa.x, _dga, _dua, _xsa);
        ACC_W8_S2(_xa, 1u, lgwa.y, luwa.y, _dga, _dua, _xsa);
        ACC_W8_S2(_xa, 2u, lgwa.z, luwa.z, _dga, _dua, _xsa);
        ACC_W8_S2(_xa, 3u, lgwa.w, luwa.w, _dga, _dua, _xsa);
        ACC_W8_S2(_xb, 0u, lgwb.x, luwb.x, _dgb, _dub, _xsb);
        ACC_W8_S2(_xb, 1u, lgwb.y, luwb.y, _dgb, _dub, _xsb);
        ACC_W8_S2(_xb, 2u, lgwb.z, luwb.z, _dgb, _dub, _xsb);
        ACC_W8_S2(_xb, 3u, lgwb.w, luwb.w, _dgb, _dub, _xsb);
        const float _gv = warp_sum(fmaf(_dga, sc_g0, _xsa * bi_g0) + fmaf(_dgb, sc_g1, _xsb * bi_g1));
        const float _uv = warp_sum(fmaf(_dua, sc_u0, _xsa * bi_u0) + fmaf(_dub, sc_u1, _xsb * bi_u1));
        if (lane == 0u) {
            const float _gf = bf16_to_f32(f32_to_bf16(_gv));
            const float _uf = bf16_to_f32(f32_to_bf16(_uv));
            ((uint16_t*)(uintptr_t)p.out_addr)[(uint32_t)out_slot * p.H + j] = f32_to_bf16((_gf / (1.0f + expf(-_gf))) * _uf);
        }
    }
#undef ACC_W8_S2
}

// ============================================================================
// 25. S=2..8 Expert-Deduplicated Super-Fused MoE Down + Combine + Shared + HC Inject
//     Grid: (ceil(M/4), 1, 1), Block: (128, 1, 1)
// ============================================================================
struct MoeDownFusedS2Args {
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
    uint32_t S;
    uint32_t _pad0;
};

static __device__ __forceinline__ float dot16_q4_down(
    const uint4* x_v4, uint32_t xb, uint2 pw, float sc, float bi
) {
    const uint4 xa = x_v4[xb + 0u];
    const uint4 xb_v = x_v4[xb + 1u];

    const float x0  = __uint_as_float(xa.x << 16u),   x1  = __uint_as_float(xa.x & 0xffff0000u);
    const float x2  = __uint_as_float(xa.y << 16u),   x3  = __uint_as_float(xa.y & 0xffff0000u);
    const float x4  = __uint_as_float(xa.z << 16u),   x5  = __uint_as_float(xa.z & 0xffff0000u);
    const float x6  = __uint_as_float(xa.w << 16u),   x7  = __uint_as_float(xa.w & 0xffff0000u);
    const float x8  = __uint_as_float(xb_v.x << 16u), x9  = __uint_as_float(xb_v.x & 0xffff0000u);
    const float x10 = __uint_as_float(xb_v.y << 16u), x11 = __uint_as_float(xb_v.y & 0xffff0000u);
    const float x12 = __uint_as_float(xb_v.z << 16u), x13 = __uint_as_float(xb_v.z & 0xffff0000u);
    const float x14 = __uint_as_float(xb_v.w << 16u), x15 = __uint_as_float(xb_v.w & 0xffff0000u);

    float dot =
        x0 *(float)((pw.x>>0u)&0xfu)  + x1 *(float)((pw.x>>4u)&0xfu)  + x2 *(float)((pw.x>>8u)&0xfu)  + x3 *(float)((pw.x>>12u)&0xfu) +
        x4 *(float)((pw.x>>16u)&0xfu) + x5 *(float)((pw.x>>20u)&0xfu) + x6 *(float)((pw.x>>24u)&0xfu) + x7 *(float)((pw.x>>28u)&0xfu);
    dot +=
        x8 *(float)((pw.y>>0u)&0xfu)  + x9 *(float)((pw.y>>4u)&0xfu)  + x10*(float)((pw.y>>8u)&0xfu)  + x11*(float)((pw.y>>12u)&0xfu) +
        x12*(float)((pw.y>>16u)&0xfu) + x13*(float)((pw.y>>20u)&0xfu) + x14*(float)((pw.y>>24u)&0xfu) + x15*(float)((pw.y>>28u)&0xfu);
    float xsum = (x0 + x1 + x2 + x3) + (x4 + x5 + x6 + x7);
    xsum += (x8 + x9 + x10 + x11) + (x12 + x13 + x14 + x15);
    return warp_sum(fmaf(dot, sc, xsum * bi));
}

extern "C" __global__ __launch_bounds__(128)
void qwen4_moe_down_fused_s2(MoeDownFusedS2Args p) {
    __shared__ uint32_t s_e[64];
    __shared__ float s_rw[64];
    __shared__ uint32_t s_uexp[64];
    __shared__ int8_t s_uk[64][8];
    __shared__ uint32_t s_ncnt;
    __shared__ float s_v[4][8][8];

    const uint32_t tid = threadIdx.x;
    const uint32_t S = p.S;
    const uint32_t total_slots = S * 8u;
    if (tid < total_slots) {
        s_e[tid] = ((const uint32_t*)(uintptr_t)p.idx_addr)[tid];
        s_rw[tid] = ((const float*)(uintptr_t)p.rw_addr)[tid];
    }
    __syncthreads();

    if (S == 2u) {
        if (tid < 8u) {
            s_uexp[tid] = s_e[tid];
            s_uk[tid][0u] = (int8_t)tid;
            s_uk[tid][1u] = (int8_t)-1;
        }
        __syncthreads();
        if (tid < 32u) {
            uint32_t is_new = 0u;
            int32_t match_u = -1;
            uint32_t e1 = 0u;
            if (tid < 8u) {
                e1 = s_e[8u + tid];
                for (uint32_t u = 0u; u < 8u; ++u) {
                    if (s_uexp[u] == e1) { match_u = (int32_t)u; break; }
                }
                is_new = (match_u < 0) ? 1u : 0u;
            }
            const uint32_t mask = __ballot_sync(0xffffffffu, is_new != 0u);
            const uint32_t new_off = __popc(mask & ((1u << tid) - 1u));
            const uint32_t n_new = __popc(mask);
            if (tid < 8u) {
                if (match_u >= 0) {
                    s_uk[(uint32_t)match_u][1u] = (int8_t)tid;
                } else {
                    const uint32_t slot = 8u + new_off;
                    s_uexp[slot] = e1;
                    s_uk[slot][0u] = (int8_t)-1;
                    s_uk[slot][1u] = (int8_t)tid;
                }
            }
            if (tid == 0u) s_ncnt = 8u + n_new;
        }
        __syncthreads();
    } else {
        if (tid == 0u) {
            uint32_t cnt = 0u;
            for (uint32_t s = 0u; s < S; ++s) {
                const uint32_t base = s * 8u;
                for (uint32_t k = 0u; k < 8u; ++k) {
                    const uint32_t e = s_e[base + k];
                    int32_t found = -1;
                    for (uint32_t u = 0u; u < cnt; ++u) {
                        if (s_uexp[u] == e) { found = (int32_t)u; break; }
                    }
                    if (found >= 0) {
                        s_uk[(uint32_t)found][s] = (int8_t)k;
                    } else {
                        s_uexp[cnt] = e;
                        for (uint32_t s2 = 0u; s2 < S; ++s2) s_uk[cnt][s2] = (int8_t)-1;
                        s_uk[cnt][s] = (int8_t)k;
                        cnt += 1u;
                    }
                }
            }
            s_ncnt = cnt;
        }
        __syncthreads();
    }

    const uint32_t sg = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t m = blockIdx.x * 4u + sg;
    if (m >= p.M) return;

    const uint32_t wpr = p.K >> 3u;
    const uint32_t gpr = p.K >> 6u;
    const uint32_t g = lane >> 2u;

    const uint4* x_v4 = (const uint4*)(uintptr_t)p.mid_addr;
    const uint2* w_v2 = (const uint2*)(uintptr_t)p.w_addr;
    const uint16_t* s_b = (const uint16_t*)(uintptr_t)p.s_addr;
    const uint16_t* b_b = (const uint16_t*)(uintptr_t)p.b_addr;

    const uint32_t n_uniq = s_ncnt;

    const uint64_t r0 = (uint64_t)s_uexp[0u] * p.M + m;
    uint2 pw0 = __ldg(&w_v2[r0 * 32ull + lane]);
    float sc0 = bf16_to_f32(__ldg(&s_b[r0 * gpr + g]));
    float bi0 = bf16_to_f32(__ldg(&b_b[r0 * gpr + g]));

    uint2 pw1 = make_uint2(0u, 0u);
    float sc1 = 0.0f, bi1 = 0.0f;
    if (n_uniq > 1u) {
        const uint64_t r1 = (uint64_t)s_uexp[1u] * p.M + m;
        pw1 = __ldg(&w_v2[r1 * 32ull + lane]);
        sc1 = bf16_to_f32(__ldg(&s_b[r1 * gpr + g]));
        bi1 = bf16_to_f32(__ldg(&b_b[r1 * gpr + g]));
    }

    for (uint32_t i = 0u; i < n_uniq; ++i) {
        const uint2 pw = pw0;
        const float sc = sc0;
        const float bi = bi0;
        pw0 = pw1; sc0 = sc1; bi0 = bi1;
        if (i + 2u < n_uniq) {
            const uint64_t rn = (uint64_t)s_uexp[i + 2u] * p.M + m;
            pw1 = __ldg(&w_v2[rn * 32ull + lane]);
            sc1 = bf16_to_f32(__ldg(&s_b[rn * gpr + g]));
            bi1 = bf16_to_f32(__ldg(&b_b[rn * gpr + g]));
        }

        if (S == 2u) {
            const int32_t k0 = (int32_t)s_uk[i][0u];
            const int32_t k1 = (int32_t)s_uk[i][1u];
            if (k0 >= 0) {
                const float val0 = dot16_q4_down(x_v4, (uint32_t)k0 * wpr + lane * 2u, pw, sc, bi);
                if (lane == 0u) s_v[sg][0u][(uint32_t)k0] = val0;
            }
            if (k1 >= 0) {
                const float val1 = dot16_q4_down(x_v4, (8u + (uint32_t)k1) * wpr + lane * 2u, pw, sc, bi);
                if (lane == 0u) s_v[sg][1u][(uint32_t)k1] = val1;
            }
        } else {
            for (uint32_t s = 0u; s < S; ++s) {
                const int32_t ks = (int32_t)s_uk[i][s];
                if (ks >= 0) {
                    const float val = dot16_q4_down(x_v4, (s * 8u + (uint32_t)ks) * wpr + lane * 2u, pw, sc, bi);
                    if (lane == 0u) s_v[sg][s][(uint32_t)ks] = val;
                }
            }
        }
    }

    if (lane == 0u) {
        const uint16_t* sh_out = (const uint16_t*)(uintptr_t)p.sh_out_addr;
        const uint16_t* sh_eg = (const uint16_t*)(uintptr_t)p.sh_egate_addr;
        const float* inj = (const float*)(uintptr_t)p.hc_inject_addr;
        uint16_t* hyp = (uint16_t*)(uintptr_t)p.hyper_addr;

        for (uint32_t s = 0u; s < S; ++s) {
            float routed_acc = 0.0f;
            const uint32_t rw_base = s * 8u;
            for (uint32_t k = 0u; k < 8u; ++k) {
                routed_acc = fmaf(bf16_to_f32(f32_to_bf16(s_v[sg][s][k])), s_rw[rw_base + k], routed_acc);
            }
            const float routed = bf16_to_f32(f32_to_bf16(routed_acc));
            const float sg_logit = bf16_to_f32(sh_eg[s]);
            const float sg_w = 1.0f / (1.0f + expf(-sg_logit));
            const float sh_val = bf16_to_f32(sh_out[s * p.M + m]);
            const float mlp_out = bf16_to_f32(f32_to_bf16(fmaf(sg_w, sh_val, routed)));

            const uint32_t h_base = s * (4u * p.M) + m;
            const uint32_t inj_base = s * 4u;
            for (uint32_t c = 0u; c < 4u; ++c) {
                const float hv = bf16_to_f32(hyp[h_base + c * p.M]);
                hyp[h_base + c * p.M] = f32_to_bf16(fmaf(mlp_out, inj[inj_base + c], hv));
            }
        }
    }
}

// ============================================================================
// 26. Dedicated S=2 Coalesced 128-bit 6-bit Affine LM Head (6 KB s_w[4][384])
//     Loads the ENTIRE 381 MiB LM head ONCE for BOTH tokens in coalesced 512B bursts!
//     Grid: (ceil(M/4), 1, 1), Block: (128, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(128)
void qwen4_qmm_affine6_s2(QmmAffine6Args p) {
    __shared__ uint32_t s_w[4][384];

    const uint32_t sg = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + sg;
    if (row >= p.M) return;

    const uint4* x_v4 = (const uint4*)(uintptr_t)p.x_addr;
    const uint4* w_v4 = (const uint4*)(uintptr_t)p.w_addr;
    const uint16_t* s_buf = (const uint16_t*)(uintptr_t)p.s_addr;
    const uint16_t* b_buf = (const uint16_t*)(uintptr_t)p.b_addr;

    const uint64_t w_v4_base = (uint64_t)row * 96ull;
    const uint64_t g_base = (uint64_t)row * 32ull;

    const uint4 c0 = __ldg(&w_v4[w_v4_base + lane]);
    const uint4 c1 = __ldg(&w_v4[w_v4_base + 32u + lane]);
    const uint4 c2 = __ldg(&w_v4[w_v4_base + 64u + lane]);
    const uint32_t o0 = lane * 4u;
    s_w[sg][o0 + 0u] = c0.x; s_w[sg][o0 + 1u] = c0.y; s_w[sg][o0 + 2u] = c0.z; s_w[sg][o0 + 3u] = c0.w;
    const uint32_t o1 = (32u + lane) * 4u;
    s_w[sg][o1 + 0u] = c1.x; s_w[sg][o1 + 1u] = c1.y; s_w[sg][o1 + 2u] = c1.z; s_w[sg][o1 + 3u] = c1.w;
    const uint32_t o2 = (64u + lane) * 4u;
    s_w[sg][o2 + 0u] = c2.x; s_w[sg][o2 + 1u] = c2.y; s_w[sg][o2 + 2u] = c2.z; s_w[sg][o2 + 3u] = c2.w;
    __syncwarp();

    const float sc = bf16_to_f32(__ldg(&s_buf[g_base + lane]));
    const float bi = bf16_to_f32(__ldg(&b_buf[g_base + lane]));
    const uint32_t w_off = lane * 12u;
    const uint32_t x0_off = lane * 8u;
    const uint32_t x1_off = 256u + lane * 8u;

    float dot0 = 0.0f, xsum0 = 0.0f;
    float dot1 = 0.0f, xsum1 = 0.0f;
    #pragma unroll
    for (uint32_t b = 0u; b < 4u; ++b) {
        const uint32_t u0 = s_w[sg][w_off + b * 3u + 0u];
        const uint32_t u1 = s_w[sg][w_off + b * 3u + 1u];
        const uint32_t u2 = s_w[sg][w_off + b * 3u + 2u];

        const float w0 = (float)((u0>>0u)&0x3fu),  w1 = (float)((u0>>6u)&0x3fu);
        const float w2 = (float)((u0>>12u)&0x3fu), w3 = (float)((u0>>18u)&0x3fu);
        const float w4 = (float)((u0>>24u)&0x3fu), w5 = (float)(((u0>>30u) | ((u1&0xfu)<<2u))&0x3fu);
        const float w6 = (float)((u1>>4u)&0x3fu),  w7 = (float)((u1>>10u)&0x3fu);

        {
            const uint4 xa0 = x_v4[x0_off + b * 2u];
            const float f0 = __uint_as_float(xa0.x << 16u), f1 = __uint_as_float(xa0.x & 0xffff0000u);
            const float f2 = __uint_as_float(xa0.y << 16u), f3 = __uint_as_float(xa0.y & 0xffff0000u);
            const float f4 = __uint_as_float(xa0.z << 16u), f5 = __uint_as_float(xa0.z & 0xffff0000u);
            const float f6 = __uint_as_float(xa0.w << 16u), f7 = __uint_as_float(xa0.w & 0xffff0000u);
            xsum0 += (f0 + f1 + f2 + f3) + (f4 + f5 + f6 + f7);
            dot0 += f0*w0 + f1*w1 + f2*w2 + f3*w3 + f4*w4 + f5*w5 + f6*w6 + f7*w7;
        }
        {
            const uint4 xa1 = x_v4[x1_off + b * 2u];
            const float f0 = __uint_as_float(xa1.x << 16u), f1 = __uint_as_float(xa1.x & 0xffff0000u);
            const float f2 = __uint_as_float(xa1.y << 16u), f3 = __uint_as_float(xa1.y & 0xffff0000u);
            const float f4 = __uint_as_float(xa1.z << 16u), f5 = __uint_as_float(xa1.z & 0xffff0000u);
            const float f6 = __uint_as_float(xa1.w << 16u), f7 = __uint_as_float(xa1.w & 0xffff0000u);
            xsum1 += (f0 + f1 + f2 + f3) + (f4 + f5 + f6 + f7);
            dot1 += f0*w0 + f1*w1 + f2*w2 + f3*w3 + f4*w4 + f5*w5 + f6*w6 + f7*w7;
        }

        const float v0 = (float)((u1>>16u)&0x3fu), v1 = (float)((u1>>22u)&0x3fu);
        const float v2 = (float)(((u1>>28u) | ((u2&0x3u)<<4u))&0x3fu), v3 = (float)((u2>>2u)&0x3fu);
        const float v4 = (float)((u2>>8u)&0x3fu),  v5 = (float)((u2>>14u)&0x3fu);
        const float v6 = (float)((u2>>20u)&0x3fu), v7 = (float)((u2>>26u)&0x3fu);

        {
            const uint4 xb0 = x_v4[x0_off + b * 2u + 1u];
            const float f0 = __uint_as_float(xb0.x << 16u), f1 = __uint_as_float(xb0.x & 0xffff0000u);
            const float f2 = __uint_as_float(xb0.y << 16u), f3 = __uint_as_float(xb0.y & 0xffff0000u);
            const float f4 = __uint_as_float(xb0.z << 16u), f5 = __uint_as_float(xb0.z & 0xffff0000u);
            const float f6 = __uint_as_float(xb0.w << 16u), f7 = __uint_as_float(xb0.w & 0xffff0000u);
            xsum0 += (f0 + f1 + f2 + f3) + (f4 + f5 + f6 + f7);
            dot0 += f0*v0 + f1*v1 + f2*v2 + f3*v3 + f4*v4 + f5*v5 + f6*v6 + f7*v7;
        }
        {
            const uint4 xb1 = x_v4[x1_off + b * 2u + 1u];
            const float f0 = __uint_as_float(xb1.x << 16u), f1 = __uint_as_float(xb1.x & 0xffff0000u);
            const float f2 = __uint_as_float(xb1.y << 16u), f3 = __uint_as_float(xb1.y & 0xffff0000u);
            const float f4 = __uint_as_float(xb1.z << 16u), f5 = __uint_as_float(xb1.z & 0xffff0000u);
            const float f6 = __uint_as_float(xb1.w << 16u), f7 = __uint_as_float(xb1.w & 0xffff0000u);
            xsum1 += (f0 + f1 + f2 + f3) + (f4 + f5 + f6 + f7);
            dot1 += f0*v0 + f1*v1 + f2*v2 + f3*v3 + f4*v4 + f5*v5 + f6*v6 + f7*v7;
        }
    }

    const float r0 = warp_sum(fmaf(dot0, sc, xsum0 * bi));
    const float r1 = warp_sum(fmaf(dot1, sc, xsum1 * bi));
    if (lane == 0u) {
        uint16_t* ob = (uint16_t*)(uintptr_t)p.y_addr;
        ob[0ull * p.M + row] = f32_to_bf16(r0);
        ob[1ull * p.M + row] = f32_to_bf16(r1);
    }
}

// ============================================================================
// 27. 64-WG Vectorized GPU Candidate Compaction for Fast Temperature Sampling
//     Grid: (64, S, 1), Block: (256, 1, 1)
//     If delta_addr != 0, reads dynamic delta from io_buf (delta <= 0 skips in 1 cycle!).
// ============================================================================
struct CandCompactArgs {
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
};

extern "C" __global__ __launch_bounds__(256)
void qwen4_cand_compact(CandCompactArgs p) {
    const float delta = (p.delta_addr != 0ull) ? ((const float*)(uintptr_t)p.delta_addr)[0] : p.delta;
    if (!(delta > 0.0f)) return;

    const uint32_t wg = blockIdx.x;
    const uint32_t s = blockIdx.y;
    const uint32_t tid = threadIdx.x;

    const float max_v = ((const float*)(uintptr_t)p.out_val_addr)[s];
    if (!isfinite(max_v)) return;
    const float thresh = max_v - delta;

    const uint32_t v4_vocab = p.vocab_size >> 3u;
    const uint64_t base_v4 = (uint64_t)s * v4_vocab;
    const uint32_t cand_base = s * p.max_cands;

    const uint4* in_v4 = (const uint4*)(uintptr_t)p.logits_bf16;
    uint32_t* cnt_buf = (uint32_t*)(uintptr_t)p.cand_cnt_addr;
    uint32_t* ids_out = (uint32_t*)(uintptr_t)p.cand_ids_addr;
    float* vals_out = (float*)(uintptr_t)p.cand_vals_addr;

    const uint32_t stride = 64u * 256u;
    for (uint32_t vi = wg * 256u + tid; vi < v4_vocab; vi += stride) {
        const uint4 xv = in_v4[base_v4 + vi];
        const uint32_t i0 = vi << 3u;
        const float f0 = __uint_as_float(xv.x << 16u), f1 = __uint_as_float(xv.x & 0xffff0000u);
        const float f2 = __uint_as_float(xv.y << 16u), f3 = __uint_as_float(xv.y & 0xffff0000u);
        const float f4 = __uint_as_float(xv.z << 16u), f5 = __uint_as_float(xv.z & 0xffff0000u);
        const float f6 = __uint_as_float(xv.w << 16u), f7 = __uint_as_float(xv.w & 0xffff0000u);

        const float hi = fmaxf(fmaxf(fmaxf(f0, f1), fmaxf(f2, f3)), fmaxf(fmaxf(f4, f5), fmaxf(f6, f7)));
        if (hi < thresh) continue;

#define EMIT_CAND(VAL, OFF) do { \
            if ((VAL) >= thresh) { \
                const uint32_t idx = atomicAdd(&cnt_buf[s], 1u); \
                if (idx < p.max_cands) { \
                    ids_out[cand_base + idx] = i0 + (OFF); \
                    vals_out[cand_base + idx] = (VAL); \
                } \
            } \
        } while (0)
        EMIT_CAND(f0, 0u);
        EMIT_CAND(f1, 1u);
        EMIT_CAND(f2, 2u);
        EMIT_CAND(f3, 3u);
        EMIT_CAND(f4, 4u);
        EMIT_CAND(f5, 5u);
        EMIT_CAND(f6, 6u);
        EMIT_CAND(f7, 7u);
#undef EMIT_CAND
    }
}

// ============================================================================
// NV-8: BF16 Tensor Core (mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32)
//       Batched Prefill Kernels (S <= 512, SM86 + SM120, STACK:0!)
// ============================================================================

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

static __device__ __forceinline__ uint32_t u8_pair_to_bf16x2(uint32_t packed16) {
    // Every integer 0..255 is 100% bit-exact in BF16 (at most 7 explicit mantissa bits).
    const uint32_t b0 = __float_as_uint((float)(packed16 & 0xffu)) >> 16u;
    const uint32_t b1 = __float_as_uint((float)((packed16 >> 8u) & 0xffu)) & 0xffff0000u;
    return b0 | b1;
}

static __device__ __forceinline__ uint32_t u4_pair_to_bf16x2_p16(uint32_t word, uint32_t shift) {
    // 0x4180 | (n << 3) is 100% bit-exact BF16 for (16.0f + n), n in 0..15 (zero float ops!).
    const uint32_t lo = 0x4180u | (((word >> shift) & 0xfu) << 3u);
    const uint32_t hi = 0x4180u | (((word >> (shift + 4u)) & 0xfu) << 3u);
    return lo | (hi << 16u);
}

static __device__ __forceinline__ float sum_bf16_u4(uint4 v) {
    return (__uint_as_float((v.x & 0xffffu) << 16u) + __uint_as_float(v.x & 0xffff0000u))
         + (__uint_as_float((v.y & 0xffffu) << 16u) + __uint_as_float(v.y & 0xffff0000u))
         + (__uint_as_float((v.z & 0xffffu) << 16u) + __uint_as_float(v.z & 0xffff0000u))
         + (__uint_as_float((v.w & 0xffffu) << 16u) + __uint_as_float(v.w & 0xffff0000u));
}

static __device__ __forceinline__ float sum_bf16_u2(uint2 v) {
    return (__uint_as_float((v.x & 0xffffu) << 16u) + __uint_as_float(v.x & 0xffff0000u))
         + (__uint_as_float((v.y & 0xffffu) << 16u) + __uint_as_float(v.y & 0xffff0000u));
}

static __device__ __forceinline__ float reduce8_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

static __device__ __forceinline__ float reduce16_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

// ----------------------------------------------------------------------------
// 24. Affine8 Tensor-Core GEMM (g=64 or g=128): Y[S, M] = X[S, K] * W[M, K]^T
//     Grid: (ceil(M/64), ceil(S/32), 1), Block: (128, 1, 1)
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128)
void qwen4_qmm_affine8_gemm(QmmAffine8Args p) {
    __align__(16) __shared__ uint16_t sX[32][72];
    __shared__ float sXSum[32];

    const uint32_t tid = threadIdx.x;
    const uint32_t sg = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t g_id = lane >> 2u;
    const uint32_t t = lane & 3u;
    const uint32_t lane_base = lane & ~3u;

    const uint32_t m0 = blockIdx.x * 64u + sg * 16u + g_id;
    const uint32_t m1 = m0 + 8u;
    const uint32_t s_base = blockIdx.y * 32u;

    const uint4* x_v4 = (const uint4*)(uintptr_t)p.x_addr;
    const uint4* w_v4 = (const uint4*)(uintptr_t)p.w_addr;
    const uint16_t* s_buf = (const uint16_t*)(uintptr_t)p.s_addr;
    const uint16_t* b_buf = (const uint16_t*)(uintptr_t)p.b_addr;

    const uint32_t v4_x_row = p.K >> 3u;
    const uint32_t v4_w_row = p.K >> 4u;
    const uint32_t n_k64 = p.K >> 6u;
    const uint32_t gpr = p.K / p.group_size;
    const bool is_g128 = (p.group_size == 128u);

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
        const uint4 xv0 = (gs0 < p.S) ? x_v4[gs0 * v4_x_row + k64 * 8u + xk] : make_uint4(0u, 0u, 0u, 0u);
        const uint4 xv1 = (gs1 < p.S) ? x_v4[gs1 * v4_x_row + k64 * 8u + xk] : make_uint4(0u, 0u, 0u, 0u);
        *(uint4*)&sX[xr0][xk * 8u] = xv0;
        *(uint4*)&sX[xr1][xk * 8u] = xv1;
        const float rs0 = reduce8_sum(sum_bf16_u4(xv0));
        const float rs1 = reduce8_sum(sum_bf16_u4(xv1));
        if (xk == 0u) { sXSum[xr0] = rs0; sXSum[xr1] = rs1; }
        __syncthreads();

        const uint32_t grp = is_g128 ? (k64 >> 1u) : k64;
        const uint4 w0 = (m0 < p.M) ? __ldg(&w_v4[m0 * v4_w_row + k64 * 4u + t]) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 w1 = (m1 < p.M) ? __ldg(&w_v4[m1 * v4_w_row + k64 * 4u + t]) : make_uint4(0u, 0u, 0u, 0u);
        const float sc0 = (m0 < p.M) ? bf16_to_f32(__ldg(&s_buf[m0 * gpr + grp])) : 0.0f;
        const float bi0 = (m0 < p.M) ? bf16_to_f32(__ldg(&b_buf[m0 * gpr + grp])) : 0.0f;
        const float sc1 = (m1 < p.M) ? bf16_to_f32(__ldg(&s_buf[m1 * gpr + grp])) : 0.0f;
        const float bi1 = (m1 < p.M) ? bf16_to_f32(__ldg(&b_buf[m1 * gpr + grp])) : 0.0f;

        float t00 = 0.0f, t01 = 0.0f, t02 = 0.0f, t03 = 0.0f;
        float t10 = 0.0f, t11 = 0.0f, t12 = 0.0f, t13 = 0.0f;
        float t20 = 0.0f, t21 = 0.0f, t22 = 0.0f, t23 = 0.0f;
        float t30 = 0.0f, t31 = 0.0f, t32 = 0.0f, t33 = 0.0f;

        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            const uint32_t src = lane_base + ks;
            const uint32_t bx0 = __shfl_sync(0xffffffffu, w0.x, src);
            const uint32_t by0 = __shfl_sync(0xffffffffu, w0.y, src);
            const uint32_t bz0 = __shfl_sync(0xffffffffu, w0.z, src);
            const uint32_t bw0 = __shfl_sync(0xffffffffu, w0.w, src);
            const uint32_t a0 = u8_pair_to_bf16x2((t < 2u) ? ((t == 0u) ? (bx0 & 0xffffu) : (bx0 >> 16u)) : ((t == 2u) ? (by0 & 0xffffu) : (by0 >> 16u)));
            const uint32_t a2 = u8_pair_to_bf16x2((t < 2u) ? ((t == 0u) ? (bz0 & 0xffffu) : (bz0 >> 16u)) : ((t == 2u) ? (bw0 & 0xffffu) : (bw0 >> 16u)));

            const uint32_t bx1 = __shfl_sync(0xffffffffu, w1.x, src);
            const uint32_t by1 = __shfl_sync(0xffffffffu, w1.y, src);
            const uint32_t bz1 = __shfl_sync(0xffffffffu, w1.z, src);
            const uint32_t bw1 = __shfl_sync(0xffffffffu, w1.w, src);
            const uint32_t a1 = u8_pair_to_bf16x2((t < 2u) ? ((t == 0u) ? (bx1 & 0xffffu) : (bx1 >> 16u)) : ((t == 2u) ? (by1 & 0xffffu) : (by1 >> 16u)));
            const uint32_t a3 = u8_pair_to_bf16x2((t < 2u) ? ((t == 0u) ? (bz1 & 0xffffu) : (bz1 >> 16u)) : ((t == 2u) ? (bw1 & 0xffffu) : (bw1 >> 16u)));

            const uint32_t k_sub = ks * 16u + t * 2u;
            mma_m16n8k16_bf16(t00, t01, t02, t03, a0, a1, a2, a3, *(const uint32_t*)&sX[0u  + g_id][k_sub], *(const uint32_t*)&sX[0u  + g_id][k_sub + 8u]);
            mma_m16n8k16_bf16(t10, t11, t12, t13, a0, a1, a2, a3, *(const uint32_t*)&sX[8u  + g_id][k_sub], *(const uint32_t*)&sX[8u  + g_id][k_sub + 8u]);
            mma_m16n8k16_bf16(t20, t21, t22, t23, a0, a1, a2, a3, *(const uint32_t*)&sX[16u + g_id][k_sub], *(const uint32_t*)&sX[16u + g_id][k_sub + 8u]);
            mma_m16n8k16_bf16(t30, t31, t32, t33, a0, a1, a2, a3, *(const uint32_t*)&sX[24u + g_id][k_sub], *(const uint32_t*)&sX[24u + g_id][k_sub + 8u]);
        }

        const float sx00 = sXSum[0u  + t * 2u], sx01 = sXSum[1u  + t * 2u];
        const float sx10 = sXSum[8u  + t * 2u], sx11 = sXSum[9u  + t * 2u];
        const float sx20 = sXSum[16u + t * 2u], sx21 = sXSum[17u + t * 2u];
        const float sx30 = sXSum[24u + t * 2u], sx31 = sXSum[25u + t * 2u];
        d00 += fmaf(t00, sc0, sx00 * bi0); d01 += fmaf(t01, sc0, sx01 * bi0);
        d02 += fmaf(t02, sc1, sx00 * bi1); d03 += fmaf(t03, sc1, sx01 * bi1);
        d10 += fmaf(t10, sc0, sx10 * bi0); d11 += fmaf(t11, sc0, sx11 * bi0);
        d12 += fmaf(t12, sc1, sx10 * bi1); d13 += fmaf(t13, sc1, sx11 * bi1);
        d20 += fmaf(t20, sc0, sx20 * bi0); d21 += fmaf(t21, sc0, sx21 * bi0);
        d22 += fmaf(t22, sc1, sx20 * bi1); d23 += fmaf(t23, sc1, sx21 * bi1);
        d30 += fmaf(t30, sc0, sx30 * bi0); d31 += fmaf(t31, sc0, sx31 * bi0);
        d32 += fmaf(t32, sc1, sx30 * bi1); d33 += fmaf(t33, sc1, sx31 * bi1);
        __syncthreads();
    }

    if (p.out_mode == 0u) {
        uint16_t* y_out = (uint16_t*)(uintptr_t)p.y_addr;
#define ST0(NT, V0, V1, V2, V3) do { \
            const uint32_t os0 = s_base + (NT) * 8u + t * 2u; \
            const uint32_t os1 = os0 + 1u; \
            if (m0 < p.M) { if (os0 < p.S) y_out[(uint64_t)os0 * p.M + m0] = f32_to_bf16(V0); if (os1 < p.S) y_out[(uint64_t)os1 * p.M + m0] = f32_to_bf16(V1); } \
            if (m1 < p.M) { if (os0 < p.S) y_out[(uint64_t)os0 * p.M + m1] = f32_to_bf16(V2); if (os1 < p.S) y_out[(uint64_t)os1 * p.M + m1] = f32_to_bf16(V3); } \
        } while (0)
        ST0(0u, d00, d01, d02, d03);
        ST0(1u, d10, d11, d12, d13);
        ST0(2u, d20, d21, d22, d23);
        ST0(3u, d30, d31, d32, d33);
#undef ST0
        return;
    }
    if ((p.out_mode & 4u) != 0u) {
        const float* inj = (const float*)(uintptr_t)p.extra_addr;
        uint16_t* hyp = (uint16_t*)(uintptr_t)p.y_addr;
#define ST4_ONE(OS, MM, VAL) do { \
            if ((OS) < p.S && (MM) < p.M) { \
                const float xv = bf16_to_f32(f32_to_bf16(VAL)); \
                const uint64_t hb = (uint64_t)(OS) * (4u * p.M) + (MM); \
                for (uint32_t c = 0u; c < 4u; ++c) { \
                    const float hv = bf16_to_f32(hyp[hb + (uint64_t)c * p.M]); \
                    hyp[hb + (uint64_t)c * p.M] = f32_to_bf16(fmaf(xv, inj[(OS) * 4u + c], hv)); \
                } \
            } \
        } while (0)
#define ST4(NT, V0, V1, V2, V3) do { \
            const uint32_t os0 = s_base + (NT) * 8u + t * 2u; \
            const uint32_t os1 = os0 + 1u; \
            ST4_ONE(os0, m0, V0); ST4_ONE(os1, m0, V1); ST4_ONE(os0, m1, V2); ST4_ONE(os1, m1, V3); \
        } while (0)
        ST4(0u, d00, d01, d02, d03);
        ST4(1u, d10, d11, d12, d13);
        ST4(2u, d20, d21, d22, d23);
        ST4(3u, d30, d31, d32, d33);
#undef ST4
#undef ST4_ONE
        return;
    }
    if ((p.out_mode & 2u) != 0u) {
        uint16_t* y_out = (uint16_t*)(uintptr_t)p.y_addr;
#define ST2_ONE(OS, MM, VAL) do { \
            if ((OS) < p.S && (MM) < p.M) { \
                const float v = bf16_to_f32(f32_to_bf16(VAL)) * 0.25f; \
                y_out[(uint64_t)(OS) * p.M + (MM)] = f32_to_bf16(v / (1.0f + expf(-v))); \
            } \
        } while (0)
#define ST2(NT, V0, V1, V2, V3) do { \
            const uint32_t os0 = s_base + (NT) * 8u + t * 2u; \
            const uint32_t os1 = os0 + 1u; \
            ST2_ONE(os0, m0, V0); ST2_ONE(os1, m0, V1); ST2_ONE(os0, m1, V2); ST2_ONE(os1, m1, V3); \
        } while (0)
        ST2(0u, d00, d01, d02, d03);
        ST2(1u, d10, d11, d12, d13);
        ST2(2u, d20, d21, d22, d23);
        ST2(3u, d30, d31, d32, d33);
#undef ST2
#undef ST2_ONE
    }
}

// ----------------------------------------------------------------------------
// 25. Shared Expert Fused Affine8 (g=128) Gate + Up + SiLU*Up Tensor-Core GEMM
//     Grid: (ceil(H/64), ceil(S/32), 1), Block: (128, 1, 1)
// ----------------------------------------------------------------------------
struct ShGateUpGemmArgs {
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
};

extern "C" __global__ __launch_bounds__(128)
void qwen4_sh_gate_up_gemm(ShGateUpGemmArgs p) {
    __align__(16) __shared__ uint16_t sX[32][72];
    __shared__ float sXSum[32];

    const uint32_t tid = threadIdx.x;
    const uint32_t sg = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t g_id = lane >> 2u;
    const uint32_t t = lane & 3u;
    const uint32_t lane_base = lane & ~3u;

    const uint32_t h0 = blockIdx.x * 64u + sg * 16u + g_id;
    const uint32_t h1 = h0 + 8u;
    const uint32_t s_base = blockIdx.y * 32u;

    const uint4* x_v4 = (const uint4*)(uintptr_t)p.x_addr;
    const uint4* gw_v4 = (const uint4*)(uintptr_t)p.gw_addr;
    const uint16_t* gs_b = (const uint16_t*)(uintptr_t)p.gs_addr;
    const uint16_t* gb_b = (const uint16_t*)(uintptr_t)p.gb_addr;
    const uint4* uw_v4 = (const uint4*)(uintptr_t)p.uw_addr;
    const uint16_t* us_b = (const uint16_t*)(uintptr_t)p.us_addr;
    const uint16_t* ub_b = (const uint16_t*)(uintptr_t)p.ub_addr;

    const uint32_t v4_x_row = p.K >> 3u;
    const uint32_t v4_w_row = p.K >> 4u;
    const uint32_t n_k64 = p.K >> 6u;
    const uint32_t gpr = p.K >> 7u;

    const uint32_t xr0 = tid >> 3u;
    const uint32_t xr1 = xr0 + 16u;
    const uint32_t xk = tid & 7u;
    const uint32_t gs0 = s_base + xr0;
    const uint32_t gs1 = s_base + xr1;

    float g00 = 0.0f, g01 = 0.0f, g02 = 0.0f, g03 = 0.0f;
    float g10 = 0.0f, g11 = 0.0f, g12 = 0.0f, g13 = 0.0f;
    float g20 = 0.0f, g21 = 0.0f, g22 = 0.0f, g23 = 0.0f;
    float g30 = 0.0f, g31 = 0.0f, g32 = 0.0f, g33 = 0.0f;

    float u00 = 0.0f, u01 = 0.0f, u02 = 0.0f, u03 = 0.0f;
    float u10 = 0.0f, u11 = 0.0f, u12 = 0.0f, u13 = 0.0f;
    float u20 = 0.0f, u21 = 0.0f, u22 = 0.0f, u23 = 0.0f;
    float u30 = 0.0f, u31 = 0.0f, u32 = 0.0f, u33 = 0.0f;

    for (uint32_t k64 = 0u; k64 < n_k64; ++k64) {
        const uint4 xv0 = (gs0 < p.S) ? x_v4[gs0 * v4_x_row + k64 * 8u + xk] : make_uint4(0u, 0u, 0u, 0u);
        const uint4 xv1 = (gs1 < p.S) ? x_v4[gs1 * v4_x_row + k64 * 8u + xk] : make_uint4(0u, 0u, 0u, 0u);
        *(uint4*)&sX[xr0][xk * 8u] = xv0;
        *(uint4*)&sX[xr1][xk * 8u] = xv1;
        const float rs0 = reduce8_sum(sum_bf16_u4(xv0));
        const float rs1 = reduce8_sum(sum_bf16_u4(xv1));
        if (xk == 0u) { sXSum[xr0] = rs0; sXSum[xr1] = rs1; }
        __syncthreads();

        const float sx00 = sXSum[0u  + t * 2u], sx01 = sXSum[1u  + t * 2u];
        const float sx10 = sXSum[8u  + t * 2u], sx11 = sXSum[9u  + t * 2u];
        const float sx20 = sXSum[16u + t * 2u], sx21 = sXSum[17u + t * 2u];
        const float sx30 = sXSum[24u + t * 2u], sx31 = sXSum[25u + t * 2u];

        const uint32_t grp = k64 >> 1u;
        const uint4 gw0 = (h0 < p.H) ? __ldg(&gw_v4[h0 * v4_w_row + k64 * 4u + t]) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 gw1 = (h1 < p.H) ? __ldg(&gw_v4[h1 * v4_w_row + k64 * 4u + t]) : make_uint4(0u, 0u, 0u, 0u);
        const float gsc0 = (h0 < p.H) ? bf16_to_f32(__ldg(&gs_b[h0 * gpr + grp])) : 0.0f;
        const float gbi0 = (h0 < p.H) ? bf16_to_f32(__ldg(&gb_b[h0 * gpr + grp])) : 0.0f;
        const float gsc1 = (h1 < p.H) ? bf16_to_f32(__ldg(&gs_b[h1 * gpr + grp])) : 0.0f;
        const float gbi1 = (h1 < p.H) ? bf16_to_f32(__ldg(&gb_b[h1 * gpr + grp])) : 0.0f;

        {
            float t00 = 0.0f, t01 = 0.0f, t02 = 0.0f, t03 = 0.0f;
            float t10 = 0.0f, t11 = 0.0f, t12 = 0.0f, t13 = 0.0f;
            float t20 = 0.0f, t21 = 0.0f, t22 = 0.0f, t23 = 0.0f;
            float t30 = 0.0f, t31 = 0.0f, t32 = 0.0f, t33 = 0.0f;
            #pragma unroll
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
                const uint32_t src = lane_base + ks;
                const uint32_t bx0 = __shfl_sync(0xffffffffu, gw0.x, src);
                const uint32_t by0 = __shfl_sync(0xffffffffu, gw0.y, src);
                const uint32_t bz0 = __shfl_sync(0xffffffffu, gw0.z, src);
                const uint32_t bw0 = __shfl_sync(0xffffffffu, gw0.w, src);
                const uint32_t a0 = u8_pair_to_bf16x2((t < 2u) ? ((t == 0u) ? (bx0 & 0xffffu) : (bx0 >> 16u)) : ((t == 2u) ? (by0 & 0xffffu) : (by0 >> 16u)));
                const uint32_t a2 = u8_pair_to_bf16x2((t < 2u) ? ((t == 0u) ? (bz0 & 0xffffu) : (bz0 >> 16u)) : ((t == 2u) ? (bw0 & 0xffffu) : (bw0 >> 16u)));
                const uint32_t bx1 = __shfl_sync(0xffffffffu, gw1.x, src);
                const uint32_t by1 = __shfl_sync(0xffffffffu, gw1.y, src);
                const uint32_t bz1 = __shfl_sync(0xffffffffu, gw1.z, src);
                const uint32_t bw1 = __shfl_sync(0xffffffffu, gw1.w, src);
                const uint32_t a1 = u8_pair_to_bf16x2((t < 2u) ? ((t == 0u) ? (bx1 & 0xffffu) : (bx1 >> 16u)) : ((t == 2u) ? (by1 & 0xffffu) : (by1 >> 16u)));
                const uint32_t a3 = u8_pair_to_bf16x2((t < 2u) ? ((t == 0u) ? (bz1 & 0xffffu) : (bz1 >> 16u)) : ((t == 2u) ? (bw1 & 0xffffu) : (bw1 >> 16u)));
                const uint32_t k_sub = ks * 16u + t * 2u;
                mma_m16n8k16_bf16(t00, t01, t02, t03, a0, a1, a2, a3, *(const uint32_t*)&sX[0u  + g_id][k_sub], *(const uint32_t*)&sX[0u  + g_id][k_sub + 8u]);
                mma_m16n8k16_bf16(t10, t11, t12, t13, a0, a1, a2, a3, *(const uint32_t*)&sX[8u  + g_id][k_sub], *(const uint32_t*)&sX[8u  + g_id][k_sub + 8u]);
                mma_m16n8k16_bf16(t20, t21, t22, t23, a0, a1, a2, a3, *(const uint32_t*)&sX[16u + g_id][k_sub], *(const uint32_t*)&sX[16u + g_id][k_sub + 8u]);
                mma_m16n8k16_bf16(t30, t31, t32, t33, a0, a1, a2, a3, *(const uint32_t*)&sX[24u + g_id][k_sub], *(const uint32_t*)&sX[24u + g_id][k_sub + 8u]);
            }
            g00 += fmaf(t00, gsc0, sx00 * gbi0); g01 += fmaf(t01, gsc0, sx01 * gbi0);
            g02 += fmaf(t02, gsc1, sx00 * gbi1); g03 += fmaf(t03, gsc1, sx01 * gbi1);
            g10 += fmaf(t10, gsc0, sx10 * gbi0); g11 += fmaf(t11, gsc0, sx11 * gbi0);
            g12 += fmaf(t12, gsc1, sx10 * gbi1); g13 += fmaf(t13, gsc1, sx11 * gbi1);
            g20 += fmaf(t20, gsc0, sx20 * gbi0); g21 += fmaf(t21, gsc0, sx21 * gbi0);
            g22 += fmaf(t22, gsc1, sx20 * gbi1); g23 += fmaf(t23, gsc1, sx21 * gbi1);
            g30 += fmaf(t30, gsc0, sx30 * gbi0); g31 += fmaf(t31, gsc0, sx31 * gbi0);
            g32 += fmaf(t32, gsc1, sx30 * gbi1); g33 += fmaf(t33, gsc1, sx31 * gbi1);
        }

        const uint4 uw0 = (h0 < p.H) ? __ldg(&uw_v4[h0 * v4_w_row + k64 * 4u + t]) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 uw1 = (h1 < p.H) ? __ldg(&uw_v4[h1 * v4_w_row + k64 * 4u + t]) : make_uint4(0u, 0u, 0u, 0u);
        const float usc0 = (h0 < p.H) ? bf16_to_f32(__ldg(&us_b[h0 * gpr + grp])) : 0.0f;
        const float ubi0 = (h0 < p.H) ? bf16_to_f32(__ldg(&ub_b[h0 * gpr + grp])) : 0.0f;
        const float usc1 = (h1 < p.H) ? bf16_to_f32(__ldg(&us_b[h1 * gpr + grp])) : 0.0f;
        const float ubi1 = (h1 < p.H) ? bf16_to_f32(__ldg(&ub_b[h1 * gpr + grp])) : 0.0f;

        {
            float t00 = 0.0f, t01 = 0.0f, t02 = 0.0f, t03 = 0.0f;
            float t10 = 0.0f, t11 = 0.0f, t12 = 0.0f, t13 = 0.0f;
            float t20 = 0.0f, t21 = 0.0f, t22 = 0.0f, t23 = 0.0f;
            float t30 = 0.0f, t31 = 0.0f, t32 = 0.0f, t33 = 0.0f;
            #pragma unroll
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
                const uint32_t src = lane_base + ks;
                const uint32_t bx0 = __shfl_sync(0xffffffffu, uw0.x, src);
                const uint32_t by0 = __shfl_sync(0xffffffffu, uw0.y, src);
                const uint32_t bz0 = __shfl_sync(0xffffffffu, uw0.z, src);
                const uint32_t bw0 = __shfl_sync(0xffffffffu, uw0.w, src);
                const uint32_t a0 = u8_pair_to_bf16x2((t < 2u) ? ((t == 0u) ? (bx0 & 0xffffu) : (bx0 >> 16u)) : ((t == 2u) ? (by0 & 0xffffu) : (by0 >> 16u)));
                const uint32_t a2 = u8_pair_to_bf16x2((t < 2u) ? ((t == 0u) ? (bz0 & 0xffffu) : (bz0 >> 16u)) : ((t == 2u) ? (bw0 & 0xffffu) : (bw0 >> 16u)));
                const uint32_t bx1 = __shfl_sync(0xffffffffu, uw1.x, src);
                const uint32_t by1 = __shfl_sync(0xffffffffu, uw1.y, src);
                const uint32_t bz1 = __shfl_sync(0xffffffffu, uw1.z, src);
                const uint32_t bw1 = __shfl_sync(0xffffffffu, uw1.w, src);
                const uint32_t a1 = u8_pair_to_bf16x2((t < 2u) ? ((t == 0u) ? (bx1 & 0xffffu) : (bx1 >> 16u)) : ((t == 2u) ? (by1 & 0xffffu) : (by1 >> 16u)));
                const uint32_t a3 = u8_pair_to_bf16x2((t < 2u) ? ((t == 0u) ? (bz1 & 0xffffu) : (bz1 >> 16u)) : ((t == 2u) ? (bw1 & 0xffffu) : (bw1 >> 16u)));
                const uint32_t k_sub = ks * 16u + t * 2u;
                mma_m16n8k16_bf16(t00, t01, t02, t03, a0, a1, a2, a3, *(const uint32_t*)&sX[0u  + g_id][k_sub], *(const uint32_t*)&sX[0u  + g_id][k_sub + 8u]);
                mma_m16n8k16_bf16(t10, t11, t12, t13, a0, a1, a2, a3, *(const uint32_t*)&sX[8u  + g_id][k_sub], *(const uint32_t*)&sX[8u  + g_id][k_sub + 8u]);
                mma_m16n8k16_bf16(t20, t21, t22, t23, a0, a1, a2, a3, *(const uint32_t*)&sX[16u + g_id][k_sub], *(const uint32_t*)&sX[16u + g_id][k_sub + 8u]);
                mma_m16n8k16_bf16(t30, t31, t32, t33, a0, a1, a2, a3, *(const uint32_t*)&sX[24u + g_id][k_sub], *(const uint32_t*)&sX[24u + g_id][k_sub + 8u]);
            }
            u00 += fmaf(t00, usc0, sx00 * ubi0); u01 += fmaf(t01, usc0, sx01 * ubi0);
            u02 += fmaf(t02, usc1, sx00 * ubi1); u03 += fmaf(t03, usc1, sx01 * ubi1);
            u10 += fmaf(t10, usc0, sx10 * ubi0); u11 += fmaf(t11, usc0, sx11 * ubi0);
            u12 += fmaf(t12, usc1, sx10 * ubi1); u13 += fmaf(t13, usc1, sx11 * ubi1);
            u20 += fmaf(t20, usc0, sx20 * ubi0); u21 += fmaf(t21, usc0, sx21 * ubi0);
            u22 += fmaf(t22, usc1, sx20 * ubi1); u23 += fmaf(t23, usc1, sx21 * ubi1);
            u30 += fmaf(t30, usc0, sx30 * ubi0); u31 += fmaf(t31, usc0, sx31 * ubi0);
            u32 += fmaf(t32, usc1, sx30 * ubi1); u33 += fmaf(t33, usc1, sx31 * ubi1);
        }
        __syncthreads();
    }

    uint16_t* y_out = (uint16_t*)(uintptr_t)p.out_addr;
#define STORE_SH_SILU(OS, HH, GV, UV) do { \
        if ((OS) < p.S && (HH) < p.H) { \
            const float gf = bf16_to_f32(f32_to_bf16(GV)); \
            const float uf = bf16_to_f32(f32_to_bf16(UV)); \
            y_out[(OS) * p.H + (HH)] = f32_to_bf16((gf / (1.0f + expf(-gf))) * uf); \
        } \
    } while (0)
#define STORE_SH_NT(NT, G0, G1, G2, G3, U0, U1, U2, U3) do { \
        const uint32_t os0 = s_base + (NT) * 8u + t * 2u; \
        const uint32_t os1 = os0 + 1u; \
        STORE_SH_SILU(os0, h0, G0, U0); \
        STORE_SH_SILU(os1, h0, G1, U1); \
        STORE_SH_SILU(os0, h1, G2, U2); \
        STORE_SH_SILU(os1, h1, G3, U3); \
    } while (0)
    STORE_SH_NT(0u, g00, g01, g02, g03, u00, u01, u02, u03);
    STORE_SH_NT(1u, g10, g11, g12, g13, u10, u11, u12, u13);
    STORE_SH_NT(2u, g20, g21, g22, g23, u20, u21, u22, u23);
    STORE_SH_NT(3u, g30, g31, g32, g33, u30, u31, u32, u33);
#undef STORE_SH_NT
#undef STORE_SH_SILU
}

// ----------------------------------------------------------------------------
// 26. MoE Router BF16 Tensor-Core GEMM: logits[S, num_experts] = X[S, dim] * W^T
//     Writes F32 logits to p.idx_out_addr (compatible with qwen4_moe_router phase=1).
//     Grid: (ceil(num_experts/64), ceil(S/32), 1), Block: (128, 1, 1)
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128)
void qwen4_moe_router_gemm(MoeRouterArgs p) {
    __align__(16) __shared__ uint16_t sX[32][72];

    const uint32_t tid = threadIdx.x;
    const uint32_t sg = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t g_id = lane >> 2u;
    const uint32_t t = lane & 3u;

    const uint32_t e0 = blockIdx.x * 64u + sg * 16u + g_id;
    const uint32_t e1 = e0 + 8u;
    const uint32_t s_base = blockIdx.y * 32u;
    const uint32_t S_total = p.phase; // pass S via p.phase for router_gemm!

    const uint4* x_v4 = (const uint4*)(uintptr_t)p.x_addr;
    const uint16_t* w_bf = (const uint16_t*)(uintptr_t)p.w_addr;

    const uint32_t v4_row = p.dim >> 3u;
    const uint32_t n_k64 = p.dim >> 6u;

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
        const uint4 xv0 = (gs0 < S_total) ? x_v4[gs0 * v4_row + k64 * 8u + xk] : make_uint4(0u, 0u, 0u, 0u);
        const uint4 xv1 = (gs1 < S_total) ? x_v4[gs1 * v4_row + k64 * 8u + xk] : make_uint4(0u, 0u, 0u, 0u);
        *(uint4*)&sX[xr0][xk * 8u] = xv0;
        *(uint4*)&sX[xr1][xk * 8u] = xv1;
        __syncthreads();

        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            const uint32_t k_off = k64 * 64u + ks * 16u + t * 2u;
            const uint32_t a0 = (e0 < p.num_experts) ? *(const uint32_t*)&w_bf[e0 * p.dim + k_off] : 0u;
            const uint32_t a2 = (e0 < p.num_experts) ? *(const uint32_t*)&w_bf[e0 * p.dim + k_off + 8u] : 0u;
            const uint32_t a1 = (e1 < p.num_experts) ? *(const uint32_t*)&w_bf[e1 * p.dim + k_off] : 0u;
            const uint32_t a3 = (e1 < p.num_experts) ? *(const uint32_t*)&w_bf[e1 * p.dim + k_off + 8u] : 0u;

            const uint32_t k_sub = ks * 16u + t * 2u;
            mma_m16n8k16_bf16(d00, d01, d02, d03, a0, a1, a2, a3, *(const uint32_t*)&sX[0u  + g_id][k_sub], *(const uint32_t*)&sX[0u  + g_id][k_sub + 8u]);
            mma_m16n8k16_bf16(d10, d11, d12, d13, a0, a1, a2, a3, *(const uint32_t*)&sX[8u  + g_id][k_sub], *(const uint32_t*)&sX[8u  + g_id][k_sub + 8u]);
            mma_m16n8k16_bf16(d20, d21, d22, d23, a0, a1, a2, a3, *(const uint32_t*)&sX[16u + g_id][k_sub], *(const uint32_t*)&sX[16u + g_id][k_sub + 8u]);
            mma_m16n8k16_bf16(d30, d31, d32, d33, a0, a1, a2, a3, *(const uint32_t*)&sX[24u + g_id][k_sub], *(const uint32_t*)&sX[24u + g_id][k_sub + 8u]);
        }
        __syncthreads();
    }

    float* out_f = (float*)(uintptr_t)p.idx_out_addr;
#define STORE_RT_NT(NT, V0, V1, V2, V3) do { \
        const uint32_t os0 = s_base + (NT) * 8u + t * 2u; \
        const uint32_t os1 = os0 + 1u; \
        if (e0 < p.num_experts) { \
            if (os0 < S_total) out_f[os0 * p.num_experts + e0] = (V0); \
            if (os1 < S_total) out_f[os1 * p.num_experts + e0] = (V1); \
        } \
        if (e1 < p.num_experts) { \
            if (os0 < S_total) out_f[os0 * p.num_experts + e1] = (V2); \
            if (os1 < S_total) out_f[os1 * p.num_experts + e1] = (V3); \
        } \
    } while (0)
    STORE_RT_NT(0u, d00, d01, d02, d03);
    STORE_RT_NT(1u, d10, d11, d12, d13);
    STORE_RT_NT(2u, d20, d21, d22, d23);
    STORE_RT_NT(3u, d30, d31, d32, d33);
#undef STORE_RT_NT
}

// ----------------------------------------------------------------------------
// 27. 1-CTA Expert Coalescer (256 experts, TILE_T = 16 tokens/tile)
//     Grid: (1, 1, 1), Block: (256, 1, 1)
// ----------------------------------------------------------------------------
struct MoeGroupArgs {
    uint64_t idx_addr;
    uint64_t tile_expert_addr;
    uint64_t tile_count_addr;
    uint64_t tile_sk_addr;
    uint64_t num_tiles_addr;
    uint32_t total_pairs;
    uint32_t max_tiles;
};

extern "C" __global__ __launch_bounds__(256)
void qwen4_moe_group(MoeGroupArgs p) {
    __shared__ uint32_t s_cnt[256];
    __shared__ uint32_t s_tile_base[256];
    __shared__ uint32_t s_cur[256];
    __shared__ uint32_t sg_tot[8];

    const uint32_t tid = threadIdx.x;
    const uint32_t sg = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t* idx_b = (const uint32_t*)(uintptr_t)p.idx_addr;

    s_cnt[tid] = 0u;
    s_cur[tid] = 0u;
    __syncthreads();

    for (uint32_t i = tid; i < p.total_pairs; i += 256u) {
        const uint32_t e = idx_b[i];
        if (e < 256u) atomicAdd(&s_cnt[e], 1u);
    }
    __syncthreads();

    const uint32_t cnt = s_cnt[tid];
    const uint32_t my_tiles = (cnt + 15u) >> 4u;

    // Warp inclusive prefix sum -> exclusive
    uint32_t val = my_tiles;
    #pragma unroll
    for (uint32_t off = 1u; off < 32u; off <<= 1u) {
        const uint32_t n = __shfl_up_sync(0xffffffffu, val, off);
        if (lane >= off) val += n;
    }
    const uint32_t sg_exc = val - my_tiles;
    if (lane == 31u) sg_tot[sg] = val;
    __syncthreads();

    uint32_t sg_off = 0u;
    for (uint32_t s = 0u; s < sg; ++s) sg_off += sg_tot[s];
    const uint32_t t_base = sg_off + sg_exc;
    s_tile_base[tid] = t_base;

    if (tid == 255u) {
        const uint32_t n_t = min(t_base + my_tiles, p.max_tiles);
        ((uint32_t*)(uintptr_t)p.num_tiles_addr)[0] = n_t;
    }

    uint32_t* te_b = (uint32_t*)(uintptr_t)p.tile_expert_addr;
    uint32_t* tc_b = (uint32_t*)(uintptr_t)p.tile_count_addr;
    for (uint32_t t = 0u; t < my_tiles; ++t) {
        const uint32_t tidx = t_base + t;
        if (tidx < p.max_tiles) {
            te_b[tidx] = tid;
            tc_b[tidx] = min(16u, cnt - t * 16u);
        }
    }
    __syncthreads();

    uint32_t* tsk_b = (uint32_t*)(uintptr_t)p.tile_sk_addr;
    for (uint32_t i = tid; i < p.total_pairs; i += 256u) {
        const uint32_t e = idx_b[i];
        if (e < 256u) {
            const uint32_t pos = atomicAdd(&s_cur[e], 1u);
            const uint32_t tidx = s_tile_base[e] + (pos >> 4u);
            if (tidx < p.max_tiles) {
                tsk_b[tidx * 16u + (pos & 15u)] = i;
            }
        }
    }
}

// ----------------------------------------------------------------------------
// Tiered VRAM+RAM Pointer-Table Entry (`NV-7B`, matches `abi.NvExpertTierEntry` 128B)
// Shared by grouped Tensor-Core MoE prefill (`qwen4_moe_*_gemm`) and decode (`qwen4_moe_*_tier`).
// ----------------------------------------------------------------------------
struct NvExpertTierEntry {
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
};

// ----------------------------------------------------------------------------
// 28. Grouped MoE Affine4 (g=64) Gate + Up + SiLU*Up Tensor-Core GEMM (TILE_T=16)
//     Grid: (ceil(H/64), max_tiles, 1), Block: (128, 1, 1)
//     When `table_addr != 0`, resolves per-expert hot VRAM / cold host pointers via
//     `NvExpertTierEntry[expert]` (zero extra overhead on the classic path).
// ----------------------------------------------------------------------------
struct MoeGateUpGemmArgs {
    uint64_t x_addr;
    uint64_t gw_addr;
    uint64_t gs_addr;
    uint64_t gb_addr;
    uint64_t uw_addr;
    uint64_t us_addr;
    uint64_t ub_addr;
    uint64_t tile_expert_addr;
    uint64_t tile_count_addr;
    uint64_t tile_sk_addr;
    uint64_t num_tiles_addr;
    uint64_t out_addr;
    uint32_t H;
    uint32_t K;
    uint64_t table_addr;
    uint32_t num_experts;
    uint32_t _pad0;
};

__device__ __forceinline__ uint16_t extract_sb_u4(uint4 v, uint32_t src_sb, uint32_t wi, uint32_t shift) {
    const uint32_t w_lo = (wi & 1u) ? v.y : v.x;
    const uint32_t w_hi = (wi & 1u) ? v.w : v.z;
    const uint32_t w = (wi & 2u) ? w_hi : w_lo;
    const uint32_t shuf = __shfl_sync(0xffffffffu, w, src_sb);
    return (uint16_t)(shuf >> shift);
}

extern "C" __global__ __launch_bounds__(128)
void qwen4_moe_gate_up_gemm(MoeGateUpGemmArgs p) {
    const uint32_t tile_id = blockIdx.y;
    if (tile_id >= ((const uint32_t*)(uintptr_t)p.num_tiles_addr)[0]) return;

    __shared__ uint32_t s_sk[16];
    __align__(16) __shared__ uint16_t sX[16][72];
    __shared__ float sXSum[16];

    const uint32_t tid = threadIdx.x;
    const uint32_t sg = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t g_id = lane >> 2u;
    const uint32_t t = lane & 3u;
    const uint32_t lane_base = lane & ~3u;

    const uint32_t expert = ((const uint32_t*)(uintptr_t)p.tile_expert_addr)[tile_id];
    const uint32_t cnt = ((const uint32_t*)(uintptr_t)p.tile_count_addr)[tile_id];
    if (tid < 16u) {
        s_sk[tid] = (tid < cnt) ? ((const uint32_t*)(uintptr_t)p.tile_sk_addr)[tile_id * 16u + tid] : 0u;
    }
    __syncthreads();

    const uint32_t h0 = blockIdx.x * 64u + sg * 16u + g_id;
    const uint32_t h1 = h0 + 8u;
    const uint32_t v4_x_row = p.K >> 3u;
    const uint32_t v2_w_row = p.K >> 4u; // K/8 u32 = K/16 uint2
    const uint32_t gpr = p.K >> 6u;

    const uint32_t xr = tid >> 3u; // 0..15
    const uint32_t xk = tid & 7u;  // 0..7
    const bool valid_x = (xr < cnt);
    const uint32_t x_row_base = valid_x ? ((s_sk[xr] >> 3u) * v4_x_row) : 0u;

    uint64_t e_row0 = (uint64_t)expert * p.H + h0;
    uint64_t e_row1 = (uint64_t)expert * p.H + h1;
    uint64_t gw_base = p.gw_addr;
    uint64_t gs_base = p.gs_addr;
    uint64_t gb_base = p.gb_addr;
    uint64_t uw_base = p.uw_addr;
    uint64_t us_base = p.us_addr;
    uint64_t ub_base = p.ub_addr;
    if (p.table_addr != 0ull) {
        bool invalid = (expert >= p.num_experts);
        if (!invalid) {
            const NvExpertTierEntry* ent = &((const NvExpertTierEntry*)(uintptr_t)p.table_addr)[expert];
            gw_base = ent->gw;
            gs_base = ent->gs;
            gb_base = ent->gb;
            uw_base = ent->uw;
            us_base = ent->us;
            ub_base = ent->ub;
            invalid = (gw_base == 0ull || gs_base == 0ull || gb_base == 0ull ||
                       uw_base == 0ull || us_base == 0ull || ub_base == 0ull);
        }
        if (invalid) {
            uint16_t* out_b = (uint16_t*)(uintptr_t)p.out_addr;
            for (uint32_t sl = 0u; sl < cnt; ++sl) {
                const uint64_t base = (uint64_t)s_sk[sl] * p.H;
                if (t == 0u && h0 < p.H) out_b[base + h0] = 0x7fc0u;
                if (t == 0u && h1 < p.H) out_b[base + h1] = 0x7fc0u;
            }
            return;
        }
        e_row0 = (uint64_t)h0;
        e_row1 = (uint64_t)h1;
    }

    const uint64_t w_row0 = e_row0 * v2_w_row;
    const uint64_t w_row1 = e_row1 * v2_w_row;
    const uint64_t g_row0 = e_row0 * gpr;
    const uint64_t g_row1 = e_row1 * gpr;

    const uint4* x_v4 = (const uint4*)(uintptr_t)p.x_addr;
    const uint2* gw_v2 = (const uint2*)(uintptr_t)gw_base;
    const uint16_t* gs_b = (const uint16_t*)(uintptr_t)gs_base;
    const uint16_t* gb_b = (const uint16_t*)(uintptr_t)gb_base;
    const uint2* uw_v2 = (const uint2*)(uintptr_t)uw_base;
    const uint16_t* us_b = (const uint16_t*)(uintptr_t)us_base;
    const uint16_t* ub_b = (const uint16_t*)(uintptr_t)ub_base;

    // Coalesced one-shot preload of each row's 32 bf16 (64 B = 4 x uint4) scales/biases
    // distributed across the 4 lanes `t = 0..3` sharing `(h0, h1)`: eliminates 16x uncached
    // 32-byte PCIe sector amplification on cold host_coherent experts while keeping 0 extra SMEM.
    const bool preload_sb = (gpr == 32u);
    uint4 gs0_v = make_uint4(0u, 0u, 0u, 0u), gb0_v = make_uint4(0u, 0u, 0u, 0u);
    uint4 gs1_v = make_uint4(0u, 0u, 0u, 0u), gb1_v = make_uint4(0u, 0u, 0u, 0u);
    uint4 us0_v = make_uint4(0u, 0u, 0u, 0u), ub0_v = make_uint4(0u, 0u, 0u, 0u);
    uint4 us1_v = make_uint4(0u, 0u, 0u, 0u), ub1_v = make_uint4(0u, 0u, 0u, 0u);
    if (preload_sb) {
        const uint4* gs_v4 = (const uint4*)(uintptr_t)gs_base;
        const uint4* gb_v4 = (const uint4*)(uintptr_t)gb_base;
        const uint4* us_v4 = (const uint4*)(uintptr_t)us_base;
        const uint4* ub_v4 = (const uint4*)(uintptr_t)ub_base;
        if (h0 < p.H) {
            const uint64_t sb0 = e_row0 * 4u + t;
            gs0_v = __ldg(&gs_v4[sb0]);
            gb0_v = __ldg(&gb_v4[sb0]);
            us0_v = __ldg(&us_v4[sb0]);
            ub0_v = __ldg(&ub_v4[sb0]);
        }
        if (h1 < p.H) {
            const uint64_t sb1 = e_row1 * 4u + t;
            gs1_v = __ldg(&gs_v4[sb1]);
            gb1_v = __ldg(&gb_v4[sb1]);
            us1_v = __ldg(&us_v4[sb1]);
            ub1_v = __ldg(&ub_v4[sb1]);
        }
    }

    float g00 = 0.0f, g01 = 0.0f, g02 = 0.0f, g03 = 0.0f;
    float g10 = 0.0f, g11 = 0.0f, g12 = 0.0f, g13 = 0.0f;
    float u00 = 0.0f, u01 = 0.0f, u02 = 0.0f, u03 = 0.0f;
    float u10 = 0.0f, u11 = 0.0f, u12 = 0.0f, u13 = 0.0f;

    const uint32_t sh = t * 8u;
    for (uint32_t g = 0u; g < gpr; ++g) {
        const uint4 xv = valid_x ? x_v4[x_row_base + g * 8u + xk] : make_uint4(0u, 0u, 0u, 0u);
        *(uint4*)&sX[xr][xk * 8u] = xv;
        const float rs = reduce8_sum(sum_bf16_u4(xv));
        if (xk == 0u) sXSum[xr] = rs;
        __syncthreads();

        const uint2 gw0 = (h0 < p.H) ? __ldg(&gw_v2[w_row0 + g * 4u + t]) : make_uint2(0u, 0u);
        const uint2 gw1 = (h1 < p.H) ? __ldg(&gw_v2[w_row1 + g * 4u + t]) : make_uint2(0u, 0u);
        const uint2 uw0 = (h0 < p.H) ? __ldg(&uw_v2[w_row0 + g * 4u + t]) : make_uint2(0u, 0u);
        const uint2 uw1 = (h1 < p.H) ? __ldg(&uw_v2[w_row1 + g * 4u + t]) : make_uint2(0u, 0u);

        float tg00 = 0.0f, tg01 = 0.0f, tg02 = 0.0f, tg03 = 0.0f;
        float tg10 = 0.0f, tg11 = 0.0f, tg12 = 0.0f, tg13 = 0.0f;
        float tu00 = 0.0f, tu01 = 0.0f, tu02 = 0.0f, tu03 = 0.0f;
        float tu10 = 0.0f, tu11 = 0.0f, tu12 = 0.0f, tu13 = 0.0f;

        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            const uint32_t src = lane_base + ks;
            const uint32_t k_sub = ks * 16u + t * 2u;
            const uint32_t b00 = *(const uint32_t*)&sX[0u + g_id][k_sub];
            const uint32_t b01 = *(const uint32_t*)&sX[0u + g_id][k_sub + 8u];
            const uint32_t b10 = *(const uint32_t*)&sX[8u + g_id][k_sub];
            const uint32_t b11 = *(const uint32_t*)&sX[8u + g_id][k_sub + 8u];

            const uint32_t g0x = __shfl_sync(0xffffffffu, gw0.x, src);
            const uint32_t g0y = __shfl_sync(0xffffffffu, gw0.y, src);
            const uint32_t g1x = __shfl_sync(0xffffffffu, gw1.x, src);
            const uint32_t g1y = __shfl_sync(0xffffffffu, gw1.y, src);
            const uint32_t ga0 = u4_pair_to_bf16x2_p16(g0x, sh);
            const uint32_t ga2 = u4_pair_to_bf16x2_p16(g0y, sh);
            const uint32_t ga1 = u4_pair_to_bf16x2_p16(g1x, sh);
            const uint32_t ga3 = u4_pair_to_bf16x2_p16(g1y, sh);
            mma_m16n8k16_bf16(tg00, tg01, tg02, tg03, ga0, ga1, ga2, ga3, b00, b01);
            mma_m16n8k16_bf16(tg10, tg11, tg12, tg13, ga0, ga1, ga2, ga3, b10, b11);

            const uint32_t u0x = __shfl_sync(0xffffffffu, uw0.x, src);
            const uint32_t u0y = __shfl_sync(0xffffffffu, uw0.y, src);
            const uint32_t u1x = __shfl_sync(0xffffffffu, uw1.x, src);
            const uint32_t u1y = __shfl_sync(0xffffffffu, uw1.y, src);
            const uint32_t ua0 = u4_pair_to_bf16x2_p16(u0x, sh);
            const uint32_t ua2 = u4_pair_to_bf16x2_p16(u0y, sh);
            const uint32_t ua1 = u4_pair_to_bf16x2_p16(u1x, sh);
            const uint32_t ua3 = u4_pair_to_bf16x2_p16(u1y, sh);
            mma_m16n8k16_bf16(tu00, tu01, tu02, tu03, ua0, ua1, ua2, ua3, b00, b01);
            mma_m16n8k16_bf16(tu10, tu11, tu12, tu13, ua0, ua1, ua2, ua3, b10, b11);
        }

        uint16_t r_gs0, r_gb0, r_gs1, r_gb1, r_us0, r_ub0, r_us1, r_ub1;
        if (preload_sb) {
            const uint32_t src_sb = lane_base + (g >> 3u);
            const uint32_t wi = (g >> 1u) & 3u;
            const uint32_t shift = (g & 1u) << 4u;
            r_gs0 = extract_sb_u4(gs0_v, src_sb, wi, shift);
            r_gb0 = extract_sb_u4(gb0_v, src_sb, wi, shift);
            r_gs1 = extract_sb_u4(gs1_v, src_sb, wi, shift);
            r_gb1 = extract_sb_u4(gb1_v, src_sb, wi, shift);
            r_us0 = extract_sb_u4(us0_v, src_sb, wi, shift);
            r_ub0 = extract_sb_u4(ub0_v, src_sb, wi, shift);
            r_us1 = extract_sb_u4(us1_v, src_sb, wi, shift);
            r_ub1 = extract_sb_u4(ub1_v, src_sb, wi, shift);
        } else {
            r_gs0 = (h0 < p.H) ? __ldg(&gs_b[g_row0 + g]) : 0u;
            r_gb0 = (h0 < p.H) ? __ldg(&gb_b[g_row0 + g]) : 0u;
            r_gs1 = (h1 < p.H) ? __ldg(&gs_b[g_row1 + g]) : 0u;
            r_gb1 = (h1 < p.H) ? __ldg(&gb_b[g_row1 + g]) : 0u;
            r_us0 = (h0 < p.H) ? __ldg(&us_b[g_row0 + g]) : 0u;
            r_ub0 = (h0 < p.H) ? __ldg(&ub_b[g_row0 + g]) : 0u;
            r_us1 = (h1 < p.H) ? __ldg(&us_b[g_row1 + g]) : 0u;
            r_ub1 = (h1 < p.H) ? __ldg(&ub_b[g_row1 + g]) : 0u;
        }
        const float gsc0 = (h0 < p.H) ? bf16_to_f32(r_gs0) : 0.0f;
        const float gbi0 = (h0 < p.H) ? fmaf(-16.0f, gsc0, bf16_to_f32(r_gb0)) : 0.0f;
        const float gsc1 = (h1 < p.H) ? bf16_to_f32(r_gs1) : 0.0f;
        const float gbi1 = (h1 < p.H) ? fmaf(-16.0f, gsc1, bf16_to_f32(r_gb1)) : 0.0f;
        const float usc0 = (h0 < p.H) ? bf16_to_f32(r_us0) : 0.0f;
        const float ubi0 = (h0 < p.H) ? fmaf(-16.0f, usc0, bf16_to_f32(r_ub0)) : 0.0f;
        const float usc1 = (h1 < p.H) ? bf16_to_f32(r_us1) : 0.0f;
        const float ubi1 = (h1 < p.H) ? fmaf(-16.0f, usc1, bf16_to_f32(r_ub1)) : 0.0f;

        const float sx00 = sXSum[0u + t * 2u], sx01 = sXSum[1u + t * 2u];
        const float sx10 = sXSum[8u + t * 2u], sx11 = sXSum[9u + t * 2u];
        g00 += fmaf(tg00, gsc0, sx00 * gbi0); g01 += fmaf(tg01, gsc0, sx01 * gbi0);
        g02 += fmaf(tg02, gsc1, sx00 * gbi1); g03 += fmaf(tg03, gsc1, sx01 * gbi1);
        g10 += fmaf(tg10, gsc0, sx10 * gbi0); g11 += fmaf(tg11, gsc0, sx11 * gbi0);
        g12 += fmaf(tg12, gsc1, sx10 * gbi1); g13 += fmaf(tg13, gsc1, sx11 * gbi1);

        u00 += fmaf(tu00, usc0, sx00 * ubi0); u01 += fmaf(tu01, usc0, sx01 * ubi0);
        u02 += fmaf(tu02, usc1, sx00 * ubi1); u03 += fmaf(tu03, usc1, sx01 * ubi1);
        u10 += fmaf(tu10, usc0, sx10 * ubi0); u11 += fmaf(tu11, usc0, sx11 * ubi0);
        u12 += fmaf(tu12, usc1, sx10 * ubi1); u13 += fmaf(tu13, usc1, sx11 * ubi1);
        __syncthreads();
    }

    uint16_t* out_b = (uint16_t*)(uintptr_t)p.out_addr;
#define STORE_MOE_SILU(SL, HH, GV, UV) do { \
        if ((SL) < cnt && (HH) < p.H) { \
            const uint32_t sk = s_sk[SL]; \
            const float gf = bf16_to_f32(f32_to_bf16(GV)); \
            const float uf = bf16_to_f32(f32_to_bf16(UV)); \
            out_b[(uint64_t)sk * p.H + (HH)] = f32_to_bf16((gf / (1.0f + expf(-gf))) * uf); \
        } \
    } while (0)
    STORE_MOE_SILU(t * 2u,      h0, g00, u00);
    STORE_MOE_SILU(t * 2u + 1u, h0, g01, u01);
    STORE_MOE_SILU(t * 2u,      h1, g02, u02);
    STORE_MOE_SILU(t * 2u + 1u, h1, g03, u03);
    STORE_MOE_SILU(8u + t * 2u,      h0, g10, u10);
    STORE_MOE_SILU(8u + t * 2u + 1u, h0, g11, u11);
    STORE_MOE_SILU(8u + t * 2u,      h1, g12, u12);
    STORE_MOE_SILU(8u + t * 2u + 1u, h1, g13, u13);
#undef STORE_MOE_SILU
}

// ----------------------------------------------------------------------------
// 29. Grouped MoE Affine4 (g=64) Down Tensor-Core GEMM (TILE_T=16)
//     Grid: (ceil(M/128), max_tiles, 1), Block: (256, 1, 1)
//     When `table_addr != 0`, resolves per-expert hot VRAM / cold host pointers via
//     `NvExpertTierEntry[expert]` (zero extra overhead on the classic path).
// ----------------------------------------------------------------------------
struct MoeDownGemmArgs {
    uint64_t mid_addr;
    uint64_t w_addr;
    uint64_t s_addr;
    uint64_t b_addr;
    uint64_t tile_expert_addr;
    uint64_t tile_count_addr;
    uint64_t tile_sk_addr;
    uint64_t num_tiles_addr;
    uint64_t out_addr;
    uint32_t M;
    uint32_t K;
    uint64_t table_addr;
    uint32_t num_experts;
    uint32_t _pad0;
};

extern "C" __global__ __launch_bounds__(256)
void qwen4_moe_down_gemm(MoeDownGemmArgs p) {
    const uint32_t tile_id = blockIdx.y;
    if (tile_id >= ((const uint32_t*)(uintptr_t)p.num_tiles_addr)[0]) return;

    __shared__ uint32_t s_sk[16];
    __align__(16) __shared__ uint16_t sX[16][72];
    __shared__ float sXSum[16];

    const uint32_t tid = threadIdx.x;
    const uint32_t sg = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t g_id = lane >> 2u;
    const uint32_t t = lane & 3u;
    const uint32_t lane_base = lane & ~3u;

    const uint32_t expert = ((const uint32_t*)(uintptr_t)p.tile_expert_addr)[tile_id];
    const uint32_t cnt = ((const uint32_t*)(uintptr_t)p.tile_count_addr)[tile_id];
    if (tid < 16u) {
        s_sk[tid] = (tid < cnt) ? ((const uint32_t*)(uintptr_t)p.tile_sk_addr)[tile_id * 16u + tid] : 0u;
    }
    __syncthreads();

    const uint32_t m0 = blockIdx.x * 128u + sg * 16u + g_id;
    const uint32_t m1 = m0 + 8u;
    const uint32_t v2_x_row = p.K >> 2u;
    const uint32_t v2_w_row = p.K >> 4u;
    const uint32_t gpr = p.K >> 6u;

    const uint32_t xr = tid >> 4u; // 0..15
    const uint32_t xk = tid & 15u; // 0..15 (each uint2 = 4 BF16)
    const bool valid_x = (xr < cnt);
    const uint32_t x_row_base = valid_x ? (s_sk[xr] * v2_x_row) : 0u;

    uint64_t e_row0 = (uint64_t)expert * p.M + m0;
    uint64_t e_row1 = (uint64_t)expert * p.M + m1;
    uint64_t w_base = p.w_addr;
    uint64_t s_base = p.s_addr;
    uint64_t b_base = p.b_addr;
    if (p.table_addr != 0ull) {
        bool invalid = (expert >= p.num_experts);
        if (!invalid) {
            const NvExpertTierEntry* ent = &((const NvExpertTierEntry*)(uintptr_t)p.table_addr)[expert];
            w_base = ent->dw;
            s_base = ent->ds;
            b_base = ent->db;
            invalid = (w_base == 0ull || s_base == 0ull || b_base == 0ull);
        }
        if (invalid) {
            uint16_t* out_b = (uint16_t*)(uintptr_t)p.out_addr;
            for (uint32_t sl = 0u; sl < cnt; ++sl) {
                const uint64_t base = (uint64_t)s_sk[sl] * p.M;
                if (t == 0u && m0 < p.M) out_b[base + m0] = 0x7fc0u;
                if (t == 0u && m1 < p.M) out_b[base + m1] = 0x7fc0u;
            }
            return;
        }
        e_row0 = (uint64_t)m0;
        e_row1 = (uint64_t)m1;
    }

    const uint64_t w_row0 = e_row0 * v2_w_row;
    const uint64_t w_row1 = e_row1 * v2_w_row;
    const uint64_t g_row0 = e_row0 * gpr;
    const uint64_t g_row1 = e_row1 * gpr;

    const uint2* x_v2 = (const uint2*)(uintptr_t)p.mid_addr;
    const uint2* w_v2 = (const uint2*)(uintptr_t)w_base;
    const uint16_t* s_b = (const uint16_t*)(uintptr_t)s_base;
    const uint16_t* b_b = (const uint16_t*)(uintptr_t)b_base;

    // Coalesced one-shot preload of each row's 8 bf16 (16 B = 4 x uint32) scales/biases
    // distributed across the 4 lanes `t = 0..3` sharing `(m0, m1)`: all 32 warp lanes read
    // 128 contiguous bytes per array, eliminating 8x uncached PCIe sector amplification.
    const bool preload_sb = (gpr == 8u);
    uint32_t s0_pack = 0u, b0_pack = 0u, s1_pack = 0u, b1_pack = 0u;
    if (preload_sb) {
        const uint32_t* s_u32 = (const uint32_t*)(uintptr_t)s_base;
        const uint32_t* b_u32 = (const uint32_t*)(uintptr_t)b_base;
        if (m0 < p.M) {
            const uint64_t sb0 = e_row0 * 4u + t;
            s0_pack = __ldg(&s_u32[sb0]);
            b0_pack = __ldg(&b_u32[sb0]);
        }
        if (m1 < p.M) {
            const uint64_t sb1 = e_row1 * 4u + t;
            s1_pack = __ldg(&s_u32[sb1]);
            b1_pack = __ldg(&b_u32[sb1]);
        }
    }

    float d00 = 0.0f, d01 = 0.0f, d02 = 0.0f, d03 = 0.0f;
    float d10 = 0.0f, d11 = 0.0f, d12 = 0.0f, d13 = 0.0f;

    const uint32_t sh = t * 8u;
    for (uint32_t g = 0u; g < gpr; ++g) {
        const uint2 xv = valid_x ? x_v2[x_row_base + g * 16u + xk] : make_uint2(0u, 0u);
        *(uint2*)&sX[xr][xk * 4u] = xv;
        const float rs = reduce16_sum(sum_bf16_u2(xv));
        if (xk == 0u) sXSum[xr] = rs;
        __syncthreads();

        const uint2 w0 = (m0 < p.M) ? __ldg(&w_v2[w_row0 + g * 4u + t]) : make_uint2(0u, 0u);
        const uint2 w1 = (m1 < p.M) ? __ldg(&w_v2[w_row1 + g * 4u + t]) : make_uint2(0u, 0u);

        float t00 = 0.0f, t01 = 0.0f, t02 = 0.0f, t03 = 0.0f;
        float t10 = 0.0f, t11 = 0.0f, t12 = 0.0f, t13 = 0.0f;

        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            const uint32_t src = lane_base + ks;
            const uint32_t k_sub = ks * 16u + t * 2u;
            const uint32_t w0x = __shfl_sync(0xffffffffu, w0.x, src);
            const uint32_t w0y = __shfl_sync(0xffffffffu, w0.y, src);
            const uint32_t w1x = __shfl_sync(0xffffffffu, w1.x, src);
            const uint32_t w1y = __shfl_sync(0xffffffffu, w1.y, src);
            const uint32_t a0 = u4_pair_to_bf16x2_p16(w0x, sh);
            const uint32_t a2 = u4_pair_to_bf16x2_p16(w0y, sh);
            const uint32_t a1 = u4_pair_to_bf16x2_p16(w1x, sh);
            const uint32_t a3 = u4_pair_to_bf16x2_p16(w1y, sh);
            mma_m16n8k16_bf16(t00, t01, t02, t03, a0, a1, a2, a3, *(const uint32_t*)&sX[0u + g_id][k_sub], *(const uint32_t*)&sX[0u + g_id][k_sub + 8u]);
            mma_m16n8k16_bf16(t10, t11, t12, t13, a0, a1, a2, a3, *(const uint32_t*)&sX[8u + g_id][k_sub], *(const uint32_t*)&sX[8u + g_id][k_sub + 8u]);
        }

        uint16_t r_s0, r_b0, r_s1, r_b1;
        if (preload_sb) {
            const uint32_t src_sb = lane_base + (g >> 1u);
            const uint32_t shift = (g & 1u) << 4u;
            r_s0 = (uint16_t)(__shfl_sync(0xffffffffu, s0_pack, src_sb) >> shift);
            r_b0 = (uint16_t)(__shfl_sync(0xffffffffu, b0_pack, src_sb) >> shift);
            r_s1 = (uint16_t)(__shfl_sync(0xffffffffu, s1_pack, src_sb) >> shift);
            r_b1 = (uint16_t)(__shfl_sync(0xffffffffu, b1_pack, src_sb) >> shift);
        } else {
            r_s0 = (m0 < p.M) ? __ldg(&s_b[g_row0 + g]) : 0u;
            r_b0 = (m0 < p.M) ? __ldg(&b_b[g_row0 + g]) : 0u;
            r_s1 = (m1 < p.M) ? __ldg(&s_b[g_row1 + g]) : 0u;
            r_b1 = (m1 < p.M) ? __ldg(&b_b[g_row1 + g]) : 0u;
        }
        const float sc0 = (m0 < p.M) ? bf16_to_f32(r_s0) : 0.0f;
        const float bi0 = (m0 < p.M) ? fmaf(-16.0f, sc0, bf16_to_f32(r_b0)) : 0.0f;
        const float sc1 = (m1 < p.M) ? bf16_to_f32(r_s1) : 0.0f;
        const float bi1 = (m1 < p.M) ? fmaf(-16.0f, sc1, bf16_to_f32(r_b1)) : 0.0f;

        const float sx00 = sXSum[0u + t * 2u], sx01 = sXSum[1u + t * 2u];
        const float sx10 = sXSum[8u + t * 2u], sx11 = sXSum[9u + t * 2u];
        d00 += fmaf(t00, sc0, sx00 * bi0); d01 += fmaf(t01, sc0, sx01 * bi0);
        d02 += fmaf(t02, sc1, sx00 * bi1); d03 += fmaf(t03, sc1, sx01 * bi1);
        d10 += fmaf(t10, sc0, sx10 * bi0); d11 += fmaf(t11, sc0, sx11 * bi0);
        d12 += fmaf(t12, sc1, sx10 * bi1); d13 += fmaf(t13, sc1, sx11 * bi1);
        __syncthreads();
    }

    uint16_t* out_b = (uint16_t*)(uintptr_t)p.out_addr;
#define STORE_MOE_DN(SL, MM, V) do { \
        if ((SL) < cnt && (MM) < p.M) { \
            out_b[(uint64_t)s_sk[SL] * p.M + (MM)] = f32_to_bf16(V); \
        } \
    } while (0)
    STORE_MOE_DN(t * 2u,      m0, d00);
    STORE_MOE_DN(t * 2u + 1u, m0, d01);
    STORE_MOE_DN(t * 2u,      m1, d02);
    STORE_MOE_DN(t * 2u + 1u, m1, d03);
    STORE_MOE_DN(8u + t * 2u,      m0, d10);
    STORE_MOE_DN(8u + t * 2u + 1u, m0, d11);
    STORE_MOE_DN(8u + t * 2u,      m1, d12);
    STORE_MOE_DN(8u + t * 2u + 1u, m1, d13);
#undef STORE_MOE_DN
}

// ----------------------------------------------------------------------------
// 30. Batched MoE Combine + Shared Expert Gate + Fused HC Residual Inject
//     Grid: (ceil(M/256), S, 1), Block: (256, 1, 1)
// ----------------------------------------------------------------------------
struct MoeCombineArgs {
    uint64_t moe_out_addr;   // bf16 [S * 8, M]
    uint64_t rw_addr;        // f32  [S * 8]
    uint64_t sh_out_addr;    // bf16 [S, M]
    uint64_t sh_egate_addr;  // bf16 [S]
    uint64_t hc_inject_addr; // f32  [S, 4] (optional, 0 -> write block_out_addr)
    uint64_t hyper_addr;     // bf16 [S, 4 * M] or block_out [S, M]
    uint32_t M;
    uint32_t _pad0;
};

extern "C" __global__ __launch_bounds__(256)
void qwen4_moe_combine_s(MoeCombineArgs p) {
    const uint32_t m = blockIdx.x * 256u + threadIdx.x;
    if (m >= p.M) return;
    const uint32_t s = blockIdx.y;

    const uint16_t* moe_b = (const uint16_t*)(uintptr_t)p.moe_out_addr;
    const float* rw_b = (const float*)(uintptr_t)p.rw_addr;
    const uint16_t* sh_b = (const uint16_t*)(uintptr_t)p.sh_out_addr;
    const uint16_t* seg_b = (const uint16_t*)(uintptr_t)p.sh_egate_addr;

    float acc = 0.0f;
    const uint64_t sk0 = (uint64_t)s * 8u;
    #pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        const float w = rw_b[sk0 + k];
        const float v = bf16_to_f32(moe_b[(sk0 + k) * p.M + m]);
        acc = fmaf(w, v, acc);
    }
    const float routed = bf16_to_f32(f32_to_bf16(acc));
    const float sg_in = bf16_to_f32(seg_b[s]);
    const float sg_w = 1.0f / (1.0f + expf(-sg_in));
    const float sh_v = bf16_to_f32(sh_b[(uint64_t)s * p.M + m]);
    const float tot = bf16_to_f32(f32_to_bf16(fmaf(sg_w, sh_v, routed)));

    uint16_t* hyp = (uint16_t*)(uintptr_t)p.hyper_addr;
    if (p.hc_inject_addr != 0ull) {
        const float* inj = (const float*)(uintptr_t)p.hc_inject_addr;
        const uint64_t h_base = (uint64_t)s * (4u * p.M) + m;
        #pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
            const float cur = bf16_to_f32(hyp[h_base + (uint64_t)c * p.M]);
            hyp[h_base + (uint64_t)c * p.M] = f32_to_bf16(fmaf(tot, inj[(uint64_t)s * 4u + c], cur));
        }
    } else {
        hyp[(uint64_t)s * p.M + m] = f32_to_bf16(tot);
    }
}

// ============================================================================
// 31-32. Tiered VRAM+RAM Pointer-Table MoE Kernels (`NV-7B`, 8 GB Hybrid MoE)
//        Matches `abi.NvExpertTierEntry` (128B), `NvMoeGateUpTierArgs` (56B),
//        and `NvMoeDownFusedTierArgs` (88B).
//        - `skip_cold == 0` / `cpu_out_addr == 0`: GPU runs ALL 8 experts
//          (hot VRAM + cold UVM pinned RAM) with ZERO host roundtrip!
//        - `skip_cold == 1` / `cpu_out_addr != 0`: GPU skips `(flags & 1) == 0`
//          cold experts and fuses `cpu_out_f32[s*M + m]` from CpuMoePool!
// ============================================================================
struct NvMoeGateUpTierArgs {
    uint64_t x_addr;
    uint64_t table_addr;
    uint64_t idx_addr;
    uint64_t out_addr;
    uint32_t H;
    uint32_t K;
    uint32_t top_k;
    uint32_t group_size;
    uint32_t num_experts;
    uint32_t skip_cold;
};

struct NvMoeDownFusedTierArgs {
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
    uint64_t cpu_out_addr;
};

extern "C" __global__ __launch_bounds__(128)
void qwen4_moe_gate_up_tier(NvMoeGateUpTierArgs p) {
    const uint32_t sg = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t j = blockIdx.x * 4u + sg;
    if (j >= p.H) return;

    const uint32_t k_slot = blockIdx.y;
    const uint32_t s = blockIdx.z;
    const uint32_t sk = s * p.top_k + k_slot;
    const uint32_t expert = ((const uint32_t*)(uintptr_t)p.idx_addr)[sk];
    if (expert >= p.num_experts) {
        if (lane == 0u) ((uint16_t*)(uintptr_t)p.out_addr)[sk * p.H + j] = 0x7fc0u;
        return;
    }

    const NvExpertTierEntry* ent = &((const NvExpertTierEntry*)(uintptr_t)p.table_addr)[expert];
    const uint64_t flags = ent->flags;
    if (p.skip_cold != 0u && (flags & 1ull) == 0ull) return;
    if (ent->gw == 0ull || ent->uw == 0ull) {
        if (lane == 0u) ((uint16_t*)(uintptr_t)p.out_addr)[sk * p.H + j] = 0x7fc0u;
        return;
    }

    const uint32_t wpr = p.K >> 3u;
    const uint32_t gpr = p.K >> 6u;
    const uint64_t w_v4_base = (uint64_t)j * (wpr >> 2u);
    const uint64_t g_base = (uint64_t)j * gpr;
    const uint32_t x_base = s * wpr;

    const uint4* x_v4 = (const uint4*)(uintptr_t)p.x_addr;
    const uint4* gw_v4 = (const uint4*)(uintptr_t)ent->gw;
    const uint16_t* gs = (const uint16_t*)(uintptr_t)ent->gs;
    const uint16_t* gb = (const uint16_t*)(uintptr_t)ent->gb;
    const uint4* uw_v4 = (const uint4*)(uintptr_t)ent->uw;
    const uint16_t* us = (const uint16_t*)(uintptr_t)ent->us;
    const uint16_t* ub = (const uint16_t*)(uintptr_t)ent->ub;

    const uint32_t g0 = lane >> 1u;
    const uint32_t g1 = 16u + g0;
    const float sc_g0 = bf16_to_f32(__ldg(&gs[g_base + g0]));
    const float bi_g0 = bf16_to_f32(__ldg(&gb[g_base + g0]));
    const float sc_g1 = bf16_to_f32(__ldg(&gs[g_base + g1]));
    const float bi_g1 = bf16_to_f32(__ldg(&gb[g_base + g1]));
    const float sc_u0 = bf16_to_f32(__ldg(&us[g_base + g0]));
    const float bi_u0 = bf16_to_f32(__ldg(&ub[g_base + g0]));
    const float sc_u1 = bf16_to_f32(__ldg(&us[g_base + g1]));
    const float bi_u1 = bf16_to_f32(__ldg(&ub[g_base + g1]));

    const uint4 gwa = __ldg(&gw_v4[w_v4_base + lane]);
    const uint4 gwb = __ldg(&gw_v4[w_v4_base + 32u + lane]);
    const uint4 uwa = __ldg(&uw_v4[w_v4_base + lane]);
    const uint4 uwb = __ldg(&uw_v4[w_v4_base + 32u + lane]);

    float dg0 = 0.0f, du0 = 0.0f, xsum0 = 0.0f;
    float dg1 = 0.0f, du1 = 0.0f, xsum1 = 0.0f;
    const uint32_t xa_base = x_base + lane * 4u;
    const uint32_t xb_base = x_base + 128u + lane * 4u;

#define ACC_W8_4B_T(XBASE, OFF, PG, PU, DG, DU, XSUM) do { \
    const uint4 xv = x_v4[(XBASE) + (OFF)]; \
    const float x0 = __uint_as_float(xv.x << 16u), x1 = __uint_as_float(xv.x & 0xffff0000u); \
    const float x2 = __uint_as_float(xv.y << 16u), x3 = __uint_as_float(xv.y & 0xffff0000u); \
    const float x4 = __uint_as_float(xv.z << 16u), x5 = __uint_as_float(xv.z & 0xffff0000u); \
    const float x6 = __uint_as_float(xv.w << 16u), x7 = __uint_as_float(xv.w & 0xffff0000u); \
    (XSUM) += (x0 + x1 + x2 + x3) + (x4 + x5 + x6 + x7); \
    (DG) += x0*(float)(((PG)>>0u)&0xfu)  + x1*(float)(((PG)>>4u)&0xfu)  + x2*(float)(((PG)>>8u)&0xfu)  + x3*(float)(((PG)>>12u)&0xfu) \
          + x4*(float)(((PG)>>16u)&0xfu) + x5*(float)(((PG)>>20u)&0xfu) + x6*(float)(((PG)>>24u)&0xfu) + x7*(float)(((PG)>>28u)&0xfu); \
    (DU) += x0*(float)(((PU)>>0u)&0xfu)  + x1*(float)(((PU)>>4u)&0xfu)  + x2*(float)(((PU)>>8u)&0xfu)  + x3*(float)(((PU)>>12u)&0xfu) \
          + x4*(float)(((PU)>>16u)&0xfu) + x5*(float)(((PU)>>20u)&0xfu) + x6*(float)(((PU)>>24u)&0xfu) + x7*(float)(((PU)>>28u)&0xfu); \
} while (0)

    ACC_W8_4B_T(xa_base, 0u, gwa.x, uwa.x, dg0, du0, xsum0);
    ACC_W8_4B_T(xa_base, 1u, gwa.y, uwa.y, dg0, du0, xsum0);
    ACC_W8_4B_T(xa_base, 2u, gwa.z, uwa.z, dg0, du0, xsum0);
    ACC_W8_4B_T(xa_base, 3u, gwa.w, uwa.w, dg0, du0, xsum0);
    ACC_W8_4B_T(xb_base, 0u, gwb.x, uwb.x, dg1, du1, xsum1);
    ACC_W8_4B_T(xb_base, 1u, gwb.y, uwb.y, dg1, du1, xsum1);
    ACC_W8_4B_T(xb_base, 2u, gwb.z, uwb.z, dg1, du1, xsum1);
    ACC_W8_4B_T(xb_base, 3u, gwb.w, uwb.w, dg1, du1, xsum1);
#undef ACC_W8_4B_T

    const float g_val = warp_sum(fmaf(dg0, sc_g0, xsum0 * bi_g0) + fmaf(dg1, sc_g1, xsum1 * bi_g1));
    const float u_val = warp_sum(fmaf(du0, sc_u0, xsum0 * bi_u0) + fmaf(du1, sc_u1, xsum1 * bi_u1));
    if (lane == 0u) {
        const float gf = bf16_to_f32(f32_to_bf16(g_val));
        const float uf = bf16_to_f32(f32_to_bf16(u_val));
        ((uint16_t*)(uintptr_t)p.out_addr)[sk * p.H + j] = f32_to_bf16((gf / (1.0f + expf(-gf))) * uf);
    }
}

extern "C" __global__ __launch_bounds__(128)
void qwen4_moe_down_fused_tier(NvMoeDownFusedTierArgs p) {
    const uint32_t sg = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t m = blockIdx.x * 4u + sg;
    const uint32_t s = blockIdx.y;
    if (m >= p.M) return;

    const uint32_t wpr = p.K >> 3u;
    const uint32_t gpr = p.K >> 6u;
    const uint32_t g = lane >> 2u;

    const uint4* x_v4 = (const uint4*)(uintptr_t)p.mid_addr;
    const NvExpertTierEntry* tbl = (const NvExpertTierEntry*)(uintptr_t)p.table_addr;
    const uint32_t* idx_b = (const uint32_t*)(uintptr_t)p.idx_addr;
    const float* rw_b = (const float*)(uintptr_t)p.rw_addr;
    const bool skip_cold = (p.cpu_out_addr != 0ull);

    float routed_acc = 0.0f;
    const uint32_t base_sk = s * 8u;

    for (uint32_t k = 0u; k < 8u; ++k) {
        const uint32_t sk = base_sk + k;
        const uint32_t expert = idx_b[sk];
        if (expert >= p.num_experts) {
            if (lane == 0u) routed_acc = __uint_as_float(0x7fc00000u);
            continue;
        }
        const NvExpertTierEntry* ent = &tbl[expert];
        if (skip_cold && (ent->flags & 1ull) == 0ull) continue;
        if (ent->dw == 0ull) {
            if (lane == 0u) routed_acc = __uint_as_float(0x7fc00000u);
            continue;
        }

        const uint2* w_v2 = (const uint2*)(uintptr_t)ent->dw;
        const uint16_t* s_b = (const uint16_t*)(uintptr_t)ent->ds;
        const uint16_t* b_b = (const uint16_t*)(uintptr_t)ent->db;

        const uint2 pw = __ldg(&w_v2[(uint64_t)m * 32u + lane]);
        const float sc = bf16_to_f32(__ldg(&s_b[(uint64_t)m * gpr + g]));
        const float bi = bf16_to_f32(__ldg(&b_b[(uint64_t)m * gpr + g]));

        const uint32_t xb = sk * wpr + lane * 2u;
        const uint4 xa = x_v4[xb + 0u];
        const uint4 xb_v = x_v4[xb + 1u];
        float x0 = __uint_as_float(xa.x << 16u), x1 = __uint_as_float(xa.x & 0xffff0000u);
        float x2 = __uint_as_float(xa.y << 16u), x3 = __uint_as_float(xa.y & 0xffff0000u);
        float x4 = __uint_as_float(xa.z << 16u), x5 = __uint_as_float(xa.z & 0xffff0000u);
        float x6 = __uint_as_float(xa.w << 16u), x7 = __uint_as_float(xa.w & 0xffff0000u);
        float dot = x0*(float)((pw.x>>0u)&0xfu)  + x1*(float)((pw.x>>4u)&0xfu)  + x2*(float)((pw.x>>8u)&0xfu)  + x3*(float)((pw.x>>12u)&0xfu)
                  + x4*(float)((pw.x>>16u)&0xfu) + x5*(float)((pw.x>>20u)&0xfu) + x6*(float)((pw.x>>24u)&0xfu) + x7*(float)((pw.x>>28u)&0xfu);
        float xsum = (x0 + x1 + x2 + x3) + (x4 + x5 + x6 + x7);

        x0 = __uint_as_float(xb_v.x << 16u); x1 = __uint_as_float(xb_v.x & 0xffff0000u);
        x2 = __uint_as_float(xb_v.y << 16u); x3 = __uint_as_float(xb_v.y & 0xffff0000u);
        x4 = __uint_as_float(xb_v.z << 16u); x5 = __uint_as_float(xb_v.z & 0xffff0000u);
        x6 = __uint_as_float(xb_v.w << 16u); x7 = __uint_as_float(xb_v.w & 0xffff0000u);
        dot += x0*(float)((pw.y>>0u)&0xfu)  + x1*(float)((pw.y>>4u)&0xfu)  + x2*(float)((pw.y>>8u)&0xfu)  + x3*(float)((pw.y>>12u)&0xfu)
             + x4*(float)((pw.y>>16u)&0xfu) + x5*(float)((pw.y>>20u)&0xfu) + x6*(float)((pw.y>>24u)&0xfu) + x7*(float)((pw.y>>28u)&0xfu);
        xsum += (x0 + x1 + x2 + x3) + (x4 + x5 + x6 + x7);

        const float val_k = warp_sum(fmaf(dot, sc, xsum * bi));
        if (lane == 0u) {
            routed_acc = fmaf(bf16_to_f32(f32_to_bf16(val_k)), rw_b[sk], routed_acc);
        }
    }

    if (lane == 0u) {
        if (skip_cold) {
            routed_acc += ((const float*)(uintptr_t)p.cpu_out_addr)[(uint64_t)s * p.M + m];
        }
        const float routed = bf16_to_f32(f32_to_bf16(routed_acc));
        const float sg_logit = bf16_to_f32(((const uint16_t*)(uintptr_t)p.sh_egate_addr)[s]);
        const float sg_w = 1.0f / (1.0f + expf(-sg_logit));
        const float sh_val = bf16_to_f32(((const uint16_t*)(uintptr_t)p.sh_out_addr)[s * p.M + m]);
        const float mlp_out = bf16_to_f32(f32_to_bf16(fmaf(sg_w, sh_val, routed)));

        const float* inj = (const float*)(uintptr_t)p.hc_inject_addr;
        uint16_t* hyp = (uint16_t*)(uintptr_t)p.hyper_addr;
        const uint32_t h_base = s * (4u * p.M) + m;
        for (uint32_t c = 0u; c < 4u; ++c) {
            const float hv = bf16_to_f32(hyp[h_base + c * p.M]);
            hyp[h_base + c * p.M] = f32_to_bf16(fmaf(mlp_out, inj[s * 4u + c], hv));
        }
    }
}

// ============================================================================
// 32. FlashAttention-2 Tensor-Core Prefill SDPA (Q8_0 & BF16 KV, HD=256, GQA=8)
//     Grid: (ATTN_NKV=2, ceil(S/8), num_splits), Block: (128, 1, 1) (4 warps)
//     Tile: Br = 8 tokens x 8 GQA heads = 64 rows, Bc = 32 KV positions
//     SMEM: sQ[64][256] (32 KiB) + reused sKV[32*256] (16 KiB) = 48 KiB static
//     Works on SM_86 & SM_120 with existing mma_m16n8k16_bf16, zero STACK spills.
// ============================================================================
static __device__ __forceinline__ float rcp_pos(float x) {
    float r;
    asm("rcp.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

static __device__ __forceinline__ float exp_neg_mufu(float x) {
    // Hardware MUFU.EX2 on Ampere/Blackwell: 1 instruction, ~22-bit accuracy (1000x finer than BF16),
    // exact 1.0f at x==0, clean flush to 0.0f for large negative x (never NaN/Inf).
    float r;
    const float y = x * 1.4426950408889634f;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(y));
    return r;
}

static __device__ __forceinline__ uint32_t s8_pair_to_bf16x2(uint32_t w, uint32_t shift) {
    const float f0 = (float)(int8_t)((w >> shift) & 0xffu);
    const float f1 = (float)(int8_t)((w >> (shift + 8u)) & 0xffu);
    const uint32_t b0 = __float_as_uint(f0) >> 16u;
    const uint32_t b1 = __float_as_uint(f1) & 0xffff0000u;
    return b0 | b1;
}

static __device__ __forceinline__ uint32_t sw_vt(uint32_t d, uint32_t k) {
    const uint32_t s = ((d & 7u) << 2u) ^ (((d >> 3u) & 15u) << 1u);
    return k ^ (s & 30u);
}

static __device__ __forceinline__ float reduce4_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    return v;
}

static __device__ __forceinline__ float reduce4_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    return v;
}

static __device__ __forceinline__ int reduce4_or(int v) {
    v |= __shfl_xor_sync(0xffffffffu, v, 1);
    v |= __shfl_xor_sync(0xffffffffu, v, 2);
    return v;
}

extern "C" __global__ __launch_bounds__(128)
void qwen4_attn_prefill_q8(AttnSdpaQ8Args p) {
    __shared__ uint16_t sQ[64][256];
    __shared__ uint16_t sKV[32u * 256u];

    const uint32_t kv_h = blockIdx.x;
    const uint32_t hq_base = kv_h * 8u;
    const uint32_t s_base = blockIdx.y * 8u;
    const uint32_t sp = blockIdx.z;

    const uint32_t tid = threadIdx.x;
    const uint32_t wg = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t g_id = lane >> 2u;
    const uint32_t t = lane & 3u;

    const uint32_t seq_len = p.seq_len;
    const uint32_t base_pos = (p.pos_addr != 0ull) ? ((const uint32_t*)(uintptr_t)p.pos_addr)[0] : p.pos0;

    // 1. Load Q[64][256] BF16 into swizzled SMEM (16 uint4 loads per thread)
    const uint4* q_v4 = (const uint4*)(uintptr_t)p.q_addr;
    const uint32_t qr_sub = tid >> 5u;
    const uint32_t qc8 = tid & 31u;
    #pragma unroll 1
    for (uint32_t ri = 0u; ri < 16u; ++ri) {
        const uint32_t r = ri * 4u + qr_sub;
        const uint32_t local_h = r >> 3u;
        const uint32_t local_s = r & 7u;
        const uint32_t s = s_base + local_s;
        const uint32_t hq = hq_base + local_h;
        const uint4 qv = (s < seq_len)
            ? q_v4[(uint64_t)s * 512ull + (uint64_t)hq * 32ull + qc8]
            : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t sw_c8 = qc8 ^ (r & 7u);
        *(uint4*)&sQ[r][sw_c8 * 8u] = qv;
    }
    __syncthreads();

    // 2. Compute KV split bounds (clamped strictly to p.max_ctx, aligned to Bc=32)
    const uint32_t s_end_tile = min(s_base + 8u, seq_len);
    const uint32_t total_kv_tile = min(base_pos + s_end_tile, p.max_ctx);
    uint32_t kp_start = 0u;
    uint32_t kp_end = total_kv_tile;
    if (p.num_splits > 1u) {
        const uint32_t raw_chunk = (total_kv_tile + p.num_splits - 1u) / p.num_splits;
        const uint32_t chunk = (raw_chunk + 31u) & ~31u;
        kp_start = sp * chunk;
        kp_end = min(kp_start + chunk, total_kv_tile);
    }

    const uint32_t r0 = wg * 16u + g_id;
    const uint32_t r1 = r0 + 8u;
    const uint32_t my_s = s_base + g_id;
    const bool s_valid = (my_s < seq_len);
    const uint32_t my_pos = base_pos + my_s;

    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;
    float o[32][4];
    #pragma unroll
    for (uint32_t nd = 0u; nd < 32u; ++nd) {
        o[nd][0] = 0.0f; o[nd][1] = 0.0f; o[nd][2] = 0.0f; o[nd][3] = 0.0f;
    }

    #pragma unroll 1
    for (uint32_t kb = kp_start; kb < kp_end; kb += 32u) {
        const uint32_t sc_base = kv_h * p.max_ctx;
        // 3a. Stage K[32][256] (Q8 int8 -> bit-exact BF16) into swizzled sKV
        {
            const uint2* k_v2 = (const uint2*)(uintptr_t)p.k_cache_addr + ((uint64_t)sc_base << 5u);
            #pragma unroll 1
            for (uint32_t ki = 0u; ki < 8u; ++ki) {
                const uint32_t kr = ki * 4u + qr_sub;
                const uint32_t kp = kb + kr;
                const uint2 kv = (kp < kp_end)
                    ? __ldg(&k_v2[(uint64_t)kp * 32ull + qc8])
                    : make_uint2(0u, 0u);
                const uint4 kbf = make_uint4(
                    s8_pair_to_bf16x2(kv.x, 0u),
                    s8_pair_to_bf16x2(kv.x, 16u),
                    s8_pair_to_bf16x2(kv.y, 0u),
                    s8_pair_to_bf16x2(kv.y, 16u)
                );
                const uint32_t sw_c8 = qc8 ^ (kr & 7u);
                *(uint4*)&sKV[kr * 256u + sw_c8 * 8u] = kbf;
            }
        }
        __syncthreads();

        // 3b. QK^T via BF16 MMA: S[16][32] = Q[16][256] * K[32][256]^T
        float sc[4][4];
        #pragma unroll
        for (uint32_t nt = 0u; nt < 4u; ++nt) {
            sc[nt][0] = 0.0f; sc[nt][1] = 0.0f; sc[nt][2] = 0.0f; sc[nt][3] = 0.0f;
        }
        #pragma unroll 1
        for (uint32_t ks = 0u; ks < 16u; ++ks) {
            const uint32_t d_base = ks * 16u;
            const uint32_t qa0 = *(const uint32_t*)&sQ[r0][(d_base + 2u * t) ^ ((r0 & 7u) << 3u)];
            const uint32_t qa1 = *(const uint32_t*)&sQ[r1][(d_base + 2u * t) ^ ((r1 & 7u) << 3u)];
            const uint32_t qa2 = *(const uint32_t*)&sQ[r0][(d_base + 8u + 2u * t) ^ ((r0 & 7u) << 3u)];
            const uint32_t qa3 = *(const uint32_t*)&sQ[r1][(d_base + 8u + 2u * t) ^ ((r1 & 7u) << 3u)];
            #pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                const uint32_t kr = nt * 8u + g_id;
                const uint32_t kb0 = *(const uint32_t*)&sKV[kr * 256u + ((d_base + 2u * t) ^ ((kr & 7u) << 3u))];
                const uint32_t kb1 = *(const uint32_t*)&sKV[kr * 256u + ((d_base + 8u + 2u * t) ^ ((kr & 7u) << 3u))];
                mma_m16n8k16_bf16(sc[nt][0], sc[nt][1], sc[nt][2], sc[nt][3], qa0, qa1, qa2, qa3, kb0, kb1);
            }
        }
        __syncthreads();

        // 3c. Stage V[32][256] transposed into sKV as sV_T[256][32] (Q8 int8 -> bit-exact BF16)
        {
            const uint2* v_v2 = (const uint2*)(uintptr_t)p.v_cache_addr + ((uint64_t)sc_base << 5u);
            const uint32_t d0 = qc8 * 8u;
            #pragma unroll 1
            for (uint32_t ki = 0u; ki < 8u; ++ki) {
                const uint32_t kr = ki * 4u + qr_sub;
                const uint32_t kp = kb + kr;
                const uint2 vv = (kp < kp_end)
                    ? __ldg(&v_v2[(uint64_t)kp * 32ull + qc8])
                    : make_uint2(0u, 0u);
                const uint32_t b01 = s8_pair_to_bf16x2(vv.x, 0u);
                const uint32_t b23 = s8_pair_to_bf16x2(vv.x, 16u);
                const uint32_t b45 = s8_pair_to_bf16x2(vv.y, 0u);
                const uint32_t b67 = s8_pair_to_bf16x2(vv.y, 16u);
                sKV[(d0 + 0u) * 32u + sw_vt(d0 + 0u, kr)] = (uint16_t)(b01 & 0xffffu);
                sKV[(d0 + 1u) * 32u + sw_vt(d0 + 1u, kr)] = (uint16_t)(b01 >> 16u);
                sKV[(d0 + 2u) * 32u + sw_vt(d0 + 2u, kr)] = (uint16_t)(b23 & 0xffffu);
                sKV[(d0 + 3u) * 32u + sw_vt(d0 + 3u, kr)] = (uint16_t)(b23 >> 16u);
                sKV[(d0 + 4u) * 32u + sw_vt(d0 + 4u, kr)] = (uint16_t)(b45 & 0xffffu);
                sKV[(d0 + 5u) * 32u + sw_vt(d0 + 5u, kr)] = (uint16_t)(b45 >> 16u);
                sKV[(d0 + 6u) * 32u + sw_vt(d0 + 6u, kr)] = (uint16_t)(b67 & 0xffffu);
                sKV[(d0 + 7u) * 32u + sw_vt(d0 + 7u, kr)] = (uint16_t)(b67 >> 16u);
            }
        }
        __syncthreads();

        // 3d. Apply k_scale*scale, explicit causal mask, online softmax, convex-corrected BF16(P*v_scale), and PV MMA
        uint32_t vmask = 0u;
        float tm0 = -1e30f;
        float tm1 = -1e30f;
        {
            const float* k_sc = (const float*)(uintptr_t)p.k_scale_addr;
            #pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                const uint32_t kp0 = kb + nt * 8u + 2u * t;
                const uint32_t kp1 = kp0 + 1u;
                const bool v0 = s_valid && (kp0 < kp_end) && (kp0 <= my_pos);
                const bool v1 = s_valid && (kp1 < kp_end) && (kp1 <= my_pos);
                const float ks0 = (kp0 < kp_end) ? (__ldg(&k_sc[sc_base + kp0]) * p.scale) : 0.0f;
                const float ks1 = (kp1 < kp_end) ? (__ldg(&k_sc[sc_base + kp1]) * p.scale) : 0.0f;
                sc[nt][0] *= ks0;
                sc[nt][1] *= ks1;
                sc[nt][2] *= ks0;
                sc[nt][3] *= ks1;
                if (v0) { vmask |= (1u << (nt * 2u));      tm0 = fmaxf(tm0, sc[nt][0]); tm1 = fmaxf(tm1, sc[nt][2]); }
                if (v1) { vmask |= (1u << (nt * 2u + 1u)); tm0 = fmaxf(tm0, sc[nt][1]); tm1 = fmaxf(tm1, sc[nt][3]); }
            }
        }
        const bool row_has = (reduce4_or((int)vmask) != 0);
        if (__any_sync(0xffffffffu, row_has)) {
            tm0 = reduce4_max(tm0);
            tm1 = reduce4_max(tm1);
            if (row_has) {
                const float m0_new = (l0 > 0.0f) ? fmaxf(m0, tm0) : tm0;
                if (l0 > 0.0f && m0_new > m0) {
                    const float a0 = exp_neg_mufu(m0 - m0_new);
                    l0 *= a0;
                    #pragma unroll
                    for (uint32_t nd = 0u; nd < 32u; ++nd) { o[nd][0] *= a0; o[nd][1] *= a0; }
                }
                m0 = m0_new;

                const float m1_new = (l1 > 0.0f) ? fmaxf(m1, tm1) : tm1;
                if (l1 > 0.0f && m1_new > m1) {
                    const float a1 = exp_neg_mufu(m1 - m1_new);
                    l1 *= a1;
                    #pragma unroll
                    for (uint32_t nd = 0u; nd < 32u; ++nd) { o[nd][2] *= a1; o[nd][3] *= a1; }
                }
                m1 = m1_new;
            }

            uint32_t pa0[4], pa1[4];
            float l0_part = 0.0f, l1_part = 0.0f;
            {
                const float* v_sc = (const float*)(uintptr_t)p.v_scale_addr;
                #pragma unroll
                for (uint32_t nt = 0u; nt < 4u; ++nt) {
                    const uint32_t kp0 = kb + nt * 8u + 2u * t;
                    const uint32_t kp1 = kp0 + 1u;
                    const float vs0 = (kp0 < kp_end) ? __ldg(&v_sc[sc_base + kp0]) : 0.0f;
                    const float vs1 = (kp1 < kp_end) ? __ldg(&v_sc[sc_base + kp1]) : 0.0f;
                    const float inv_vs0 = (vs0 > 0.0f) ? rcp_pos(vs0) : 0.0f;
                    const float inv_vs1 = (vs1 > 0.0f) ? rcp_pos(vs1) : 0.0f;

                    const bool v0 = (vmask & (1u << (nt * 2u))) != 0u;
                    const bool v1 = (vmask & (1u << (nt * 2u + 1u))) != 0u;
                    const float p00 = v0 ? exp_neg_mufu(sc[nt][0] - m0) : 0.0f;
                    const float p01 = v1 ? exp_neg_mufu(sc[nt][1] - m0) : 0.0f;
                    const float p10 = v0 ? exp_neg_mufu(sc[nt][2] - m1) : 0.0f;
                    const float p11 = v1 ? exp_neg_mufu(sc[nt][3] - m1) : 0.0f;

                    const uint16_t b00 = f32_to_bf16(p00 * vs0);
                    const uint16_t b01 = f32_to_bf16(p01 * vs1);
                    const uint16_t b10 = f32_to_bf16(p10 * vs0);
                    const uint16_t b11 = f32_to_bf16(p11 * vs1);

                    l0_part += (vs0 > 0.0f) ? (bf16_to_f32(b00) * inv_vs0) : p00;
                    l0_part += (vs1 > 0.0f) ? (bf16_to_f32(b01) * inv_vs1) : p01;
                    l1_part += (vs0 > 0.0f) ? (bf16_to_f32(b10) * inv_vs0) : p10;
                    l1_part += (vs1 > 0.0f) ? (bf16_to_f32(b11) * inv_vs1) : p11;

                    pa0[nt] = (uint32_t)b00 | ((uint32_t)b01 << 16u);
                    pa1[nt] = (uint32_t)b10 | ((uint32_t)b11 << 16u);
                }
            }
            l0 += reduce4_sum(l0_part);
            l1 += reduce4_sum(l1_part);

            #pragma unroll
            for (uint32_t nd = 0u; nd < 32u; ++nd) {
                const uint32_t dr = nd * 8u + g_id;
                const uint32_t vb0 = *(const uint32_t*)&sKV[dr * 32u + sw_vt(dr, 2u * t)];
                const uint32_t vb1 = *(const uint32_t*)&sKV[dr * 32u + sw_vt(dr, 8u + 2u * t)];
                mma_m16n8k16_bf16(o[nd][0], o[nd][1], o[nd][2], o[nd][3], pa0[0], pa1[0], pa0[1], pa1[1], vb0, vb1);
            }
            #pragma unroll
            for (uint32_t nd = 0u; nd < 32u; ++nd) {
                const uint32_t dr = nd * 8u + g_id;
                const uint32_t vb0 = *(const uint32_t*)&sKV[dr * 32u + sw_vt(dr, 16u + 2u * t)];
                const uint32_t vb1 = *(const uint32_t*)&sKV[dr * 32u + sw_vt(dr, 24u + 2u * t)];
                mma_m16n8k16_bf16(o[nd][0], o[nd][1], o[nd][2], o[nd][3], pa0[2], pa1[2], pa0[3], pa1[3], vb0, vb1);
            }
        }
        __syncthreads();
    }

    if (!s_valid) return;

    const uint32_t hq0 = hq_base + wg * 2u;
    const uint32_t hq1 = hq0 + 1u;

    if (p.num_splits > 1u) {
        const uint64_t part0 = (uint64_t)(my_s * 16u + hq0) * p.num_splits + sp;
        const uint64_t part1 = (uint64_t)(my_s * 16u + hq1) * p.num_splits + sp;
        float* s_f32 = (float*)(uintptr_t)p.split_addr;
        #pragma unroll
        for (uint32_t nd = 0u; nd < 32u; ++nd) {
            const uint32_t d_off = nd * 8u + 2u * t;
            *(float2*)&s_f32[part0 * 260ull + d_off] = make_float2(o[nd][0], o[nd][1]);
            *(float2*)&s_f32[part1 * 260ull + d_off] = make_float2(o[nd][2], o[nd][3]);
        }
        if (t == 0u) {
            s_f32[part0 * 260ull + 256ull] = m0;
            s_f32[part0 * 260ull + 257ull] = l0;
            s_f32[part1 * 260ull + 256ull] = m1;
            s_f32[part1 * 260ull + 257ull] = l1;
        }
        return;
    }

    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    const uint16_t* qg_ptr = (const uint16_t*)(uintptr_t)p.qg_addr;
    uint16_t* out_ptr = (uint16_t*)(uintptr_t)p.out_addr;
    const uint64_t qg_b0 = (uint64_t)my_s * 8192ull + (uint64_t)hq0 * 512ull + 256ull;
    const uint64_t qg_b1 = (uint64_t)my_s * 8192ull + (uint64_t)hq1 * 512ull + 256ull;
    const uint64_t o_b0 = (uint64_t)my_s * 4096ull + (uint64_t)hq0 * 256ull;
    const uint64_t o_b1 = (uint64_t)my_s * 4096ull + (uint64_t)hq1 * 256ull;
    #pragma unroll
    for (uint32_t nd = 0u; nd < 32u; ++nd) {
        const uint32_t d_off = nd * 8u + 2u * t;
        const uint32_t g0p = *(const uint32_t*)&qg_ptr[qg_b0 + d_off];
        const float g0a = bf16_to_f32(g0p & 0xffffu);
        const float g0b = bf16_to_f32(g0p >> 16u);
        const uint16_t y0a = f32_to_bf16((o[nd][0] * inv_l0) / (1.0f + expf(-g0a)));
        const uint16_t y0b = f32_to_bf16((o[nd][1] * inv_l0) / (1.0f + expf(-g0b)));
        *(uint32_t*)&out_ptr[o_b0 + d_off] = (uint32_t)y0a | ((uint32_t)y0b << 16u);

        const uint32_t g1p = *(const uint32_t*)&qg_ptr[qg_b1 + d_off];
        const float g1a = bf16_to_f32(g1p & 0xffffu);
        const float g1b = bf16_to_f32(g1p >> 16u);
        const uint16_t y1a = f32_to_bf16((o[nd][2] * inv_l1) / (1.0f + expf(-g1a)));
        const uint16_t y1b = f32_to_bf16((o[nd][3] * inv_l1) / (1.0f + expf(-g1b)));
        *(uint32_t*)&out_ptr[o_b1 + d_off] = (uint32_t)y1a | ((uint32_t)y1b << 16u);
    }
}

extern "C" __global__ __launch_bounds__(128)
void qwen4_attn_prefill_bf16(AttnSdpaArgs p) {
    __shared__ uint16_t sQ[64][256];
    __shared__ uint16_t sKV[32u * 256u];

    const uint32_t kv_h = blockIdx.x;
    const uint32_t hq_base = kv_h * 8u;
    const uint32_t s_base = blockIdx.y * 8u;
    const uint32_t sp = blockIdx.z;

    const uint32_t tid = threadIdx.x;
    const uint32_t wg = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t g_id = lane >> 2u;
    const uint32_t t = lane & 3u;

    const uint32_t seq_len = p.seq_len;
    const uint32_t max_ctx = p.kv_stride >> 8u;
    const uint32_t base_pos = (p.pos_addr != 0ull) ? ((const uint32_t*)(uintptr_t)p.pos_addr)[0] : p.pos0;

    const uint4* q_v4 = (const uint4*)(uintptr_t)p.q_addr;
    const uint32_t qr_sub = tid >> 5u;
    const uint32_t qc8 = tid & 31u;
    #pragma unroll
    for (uint32_t ri = 0u; ri < 16u; ++ri) {
        const uint32_t r = ri * 4u + qr_sub;
        const uint32_t local_h = r >> 3u;
        const uint32_t local_s = r & 7u;
        const uint32_t s = s_base + local_s;
        const uint32_t hq = hq_base + local_h;
        const uint4 qv = (s < seq_len)
            ? q_v4[(uint64_t)s * 512ull + (uint64_t)hq * 32ull + qc8]
            : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t sw_c8 = qc8 ^ (r & 7u);
        *(uint4*)&sQ[r][sw_c8 * 8u] = qv;
    }
    __syncthreads();

    const uint32_t s_end_tile = min(s_base + 8u, seq_len);
    const uint32_t total_kv_tile = min(base_pos + s_end_tile, max_ctx);
    uint32_t kp_start = 0u;
    uint32_t kp_end = total_kv_tile;
    if (p.num_splits > 1u) {
        const uint32_t raw_chunk = (total_kv_tile + p.num_splits - 1u) / p.num_splits;
        const uint32_t chunk = (raw_chunk + 31u) & ~31u;
        kp_start = sp * chunk;
        kp_end = min(kp_start + chunk, total_kv_tile);
    }

    const uint4* k_v4 = (const uint4*)(uintptr_t)p.k_cache_addr;
    const uint4* v_v4 = (const uint4*)(uintptr_t)p.v_cache_addr;
    const uint64_t kv_base_v4 = (uint64_t)kv_h * ((uint64_t)p.kv_stride >> 3u);

    const uint32_t r0 = wg * 16u + g_id;
    const uint32_t r1 = r0 + 8u;
    const uint32_t my_s = s_base + g_id;
    const bool s_valid = (my_s < seq_len);
    const uint32_t my_pos = base_pos + my_s;

    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;
    float o[32][4];
    #pragma unroll
    for (uint32_t nd = 0u; nd < 32u; ++nd) {
        o[nd][0] = 0.0f; o[nd][1] = 0.0f; o[nd][2] = 0.0f; o[nd][3] = 0.0f;
    }

    for (uint32_t kb = kp_start; kb < kp_end; kb += 32u) {
        #pragma unroll
        for (uint32_t ki = 0u; ki < 8u; ++ki) {
            const uint32_t kr = ki * 4u + qr_sub;
            const uint32_t kp = kb + kr;
            const uint4 kbf = (kp < kp_end)
                ? __ldg(&k_v4[kv_base_v4 + (uint64_t)kp * 32ull + qc8])
                : make_uint4(0u, 0u, 0u, 0u);
            const uint32_t sw_c8 = qc8 ^ (kr & 7u);
            *(uint4*)&sKV[kr * 256u + sw_c8 * 8u] = kbf;
        }
        __syncthreads();

        float sc[4][4];
        #pragma unroll
        for (uint32_t nt = 0u; nt < 4u; ++nt) {
            sc[nt][0] = 0.0f; sc[nt][1] = 0.0f; sc[nt][2] = 0.0f; sc[nt][3] = 0.0f;
        }
        #pragma unroll 1
        for (uint32_t ks = 0u; ks < 16u; ++ks) {
            const uint32_t d_base = ks * 16u;
            const uint32_t qa0 = *(const uint32_t*)&sQ[r0][(d_base + 2u * t) ^ ((r0 & 7u) << 3u)];
            const uint32_t qa1 = *(const uint32_t*)&sQ[r1][(d_base + 2u * t) ^ ((r1 & 7u) << 3u)];
            const uint32_t qa2 = *(const uint32_t*)&sQ[r0][(d_base + 8u + 2u * t) ^ ((r0 & 7u) << 3u)];
            const uint32_t qa3 = *(const uint32_t*)&sQ[r1][(d_base + 8u + 2u * t) ^ ((r1 & 7u) << 3u)];
            #pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                const uint32_t kr = nt * 8u + g_id;
                const uint32_t kb0 = *(const uint32_t*)&sKV[kr * 256u + ((d_base + 2u * t) ^ ((kr & 7u) << 3u))];
                const uint32_t kb1 = *(const uint32_t*)&sKV[kr * 256u + ((d_base + 8u + 2u * t) ^ ((kr & 7u) << 3u))];
                mma_m16n8k16_bf16(sc[nt][0], sc[nt][1], sc[nt][2], sc[nt][3], qa0, qa1, qa2, qa3, kb0, kb1);
            }
        }
        __syncthreads();

        const uint32_t d0 = qc8 * 8u;
        #pragma unroll 1
        for (uint32_t ki = 0u; ki < 8u; ++ki) {
            const uint32_t kr = ki * 4u + qr_sub;
            const uint32_t kp = kb + kr;
            const uint4 vbf = (kp < kp_end)
                ? __ldg(&v_v4[kv_base_v4 + (uint64_t)kp * 32ull + qc8])
                : make_uint4(0u, 0u, 0u, 0u);
            sKV[(d0 + 0u) * 32u + sw_vt(d0 + 0u, kr)] = (uint16_t)(vbf.x & 0xffffu);
            sKV[(d0 + 1u) * 32u + sw_vt(d0 + 1u, kr)] = (uint16_t)(vbf.x >> 16u);
            sKV[(d0 + 2u) * 32u + sw_vt(d0 + 2u, kr)] = (uint16_t)(vbf.y & 0xffffu);
            sKV[(d0 + 3u) * 32u + sw_vt(d0 + 3u, kr)] = (uint16_t)(vbf.y >> 16u);
            sKV[(d0 + 4u) * 32u + sw_vt(d0 + 4u, kr)] = (uint16_t)(vbf.z & 0xffffu);
            sKV[(d0 + 5u) * 32u + sw_vt(d0 + 5u, kr)] = (uint16_t)(vbf.z >> 16u);
            sKV[(d0 + 6u) * 32u + sw_vt(d0 + 6u, kr)] = (uint16_t)(vbf.w & 0xffffu);
            sKV[(d0 + 7u) * 32u + sw_vt(d0 + 7u, kr)] = (uint16_t)(vbf.w >> 16u);
        }
        __syncthreads();

        uint32_t vmask = 0u;
        float tm0 = -1e30f;
        float tm1 = -1e30f;
        #pragma unroll
        for (uint32_t nt = 0u; nt < 4u; ++nt) {
            const uint32_t kp0 = kb + nt * 8u + 2u * t;
            const uint32_t kp1 = kp0 + 1u;
            const bool v0 = s_valid && (kp0 < kp_end) && (kp0 <= my_pos);
            const bool v1 = s_valid && (kp1 < kp_end) && (kp1 <= my_pos);
            sc[nt][0] *= p.scale;
            sc[nt][1] *= p.scale;
            sc[nt][2] *= p.scale;
            sc[nt][3] *= p.scale;
            if (v0) { vmask |= (1u << (nt * 2u));      tm0 = fmaxf(tm0, sc[nt][0]); tm1 = fmaxf(tm1, sc[nt][2]); }
            if (v1) { vmask |= (1u << (nt * 2u + 1u)); tm0 = fmaxf(tm0, sc[nt][1]); tm1 = fmaxf(tm1, sc[nt][3]); }
        }
        const bool row_has = (reduce4_or((int)vmask) != 0);
        if (__any_sync(0xffffffffu, row_has)) {
            tm0 = reduce4_max(tm0);
            tm1 = reduce4_max(tm1);
            if (row_has) {
                const float m0_new = (l0 > 0.0f) ? fmaxf(m0, tm0) : tm0;
                if (l0 > 0.0f && m0_new > m0) {
                    const float a0 = exp_neg_mufu(m0 - m0_new);
                    l0 *= a0;
                    #pragma unroll
                    for (uint32_t nd = 0u; nd < 32u; ++nd) { o[nd][0] *= a0; o[nd][1] *= a0; }
                }
                m0 = m0_new;

                const float m1_new = (l1 > 0.0f) ? fmaxf(m1, tm1) : tm1;
                if (l1 > 0.0f && m1_new > m1) {
                    const float a1 = exp_neg_mufu(m1 - m1_new);
                    l1 *= a1;
                    #pragma unroll
                    for (uint32_t nd = 0u; nd < 32u; ++nd) { o[nd][2] *= a1; o[nd][3] *= a1; }
                }
                m1 = m1_new;
            }

            uint32_t pa0[4], pa1[4];
            float l0_part = 0.0f, l1_part = 0.0f;
            #pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                const bool v0 = (vmask & (1u << (nt * 2u))) != 0u;
                const bool v1 = (vmask & (1u << (nt * 2u + 1u))) != 0u;
                const float p00 = v0 ? exp_neg_mufu(sc[nt][0] - m0) : 0.0f;
                const float p01 = v1 ? exp_neg_mufu(sc[nt][1] - m0) : 0.0f;
                const float p10 = v0 ? exp_neg_mufu(sc[nt][2] - m1) : 0.0f;
                const float p11 = v1 ? exp_neg_mufu(sc[nt][3] - m1) : 0.0f;

                const uint16_t b00 = f32_to_bf16(p00);
                const uint16_t b01 = f32_to_bf16(p01);
                const uint16_t b10 = f32_to_bf16(p10);
                const uint16_t b11 = f32_to_bf16(p11);

                l0_part += bf16_to_f32(b00) + bf16_to_f32(b01);
                l1_part += bf16_to_f32(b10) + bf16_to_f32(b11);

                pa0[nt] = (uint32_t)b00 | ((uint32_t)b01 << 16u);
                pa1[nt] = (uint32_t)b10 | ((uint32_t)b11 << 16u);
            }
            l0 += reduce4_sum(l0_part);
            l1 += reduce4_sum(l1_part);

            #pragma unroll
            for (uint32_t nd = 0u; nd < 32u; ++nd) {
                const uint32_t dr = nd * 8u + g_id;
                const uint32_t vb0_0 = *(const uint32_t*)&sKV[dr * 32u + sw_vt(dr, 2u * t)];
                const uint32_t vb1_0 = *(const uint32_t*)&sKV[dr * 32u + sw_vt(dr, 8u + 2u * t)];
                mma_m16n8k16_bf16(o[nd][0], o[nd][1], o[nd][2], o[nd][3], pa0[0], pa1[0], pa0[1], pa1[1], vb0_0, vb1_0);
            }
            #pragma unroll
            for (uint32_t nd = 0u; nd < 32u; ++nd) {
                const uint32_t dr = nd * 8u + g_id;
                const uint32_t vb0_1 = *(const uint32_t*)&sKV[dr * 32u + sw_vt(dr, 16u + 2u * t)];
                const uint32_t vb1_1 = *(const uint32_t*)&sKV[dr * 32u + sw_vt(dr, 24u + 2u * t)];
                mma_m16n8k16_bf16(o[nd][0], o[nd][1], o[nd][2], o[nd][3], pa0[2], pa1[2], pa0[3], pa1[3], vb0_1, vb1_1);
            }
        }
        __syncthreads();
    }

    if (!s_valid) return;

    const uint32_t hq0 = hq_base + wg * 2u;
    const uint32_t hq1 = hq0 + 1u;

    if (p.num_splits > 1u) {
        const uint64_t part0 = (uint64_t)(my_s * 16u + hq0) * p.num_splits + sp;
        const uint64_t part1 = (uint64_t)(my_s * 16u + hq1) * p.num_splits + sp;
        float* s_f32 = (float*)(uintptr_t)p.split_addr;
        #pragma unroll
        for (uint32_t nd = 0u; nd < 32u; ++nd) {
            const uint32_t d_off = nd * 8u + 2u * t;
            *(float2*)&s_f32[part0 * 260ull + d_off] = make_float2(o[nd][0], o[nd][1]);
            *(float2*)&s_f32[part1 * 260ull + d_off] = make_float2(o[nd][2], o[nd][3]);
        }
        if (t == 0u) {
            s_f32[part0 * 260ull + 256ull] = m0;
            s_f32[part0 * 260ull + 257ull] = l0;
            s_f32[part1 * 260ull + 256ull] = m1;
            s_f32[part1 * 260ull + 257ull] = l1;
        }
        return;
    }

    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    const uint16_t* qg_ptr = (const uint16_t*)(uintptr_t)p.qg_addr;
    uint16_t* out_ptr = (uint16_t*)(uintptr_t)p.out_addr;
    const uint64_t qg_b0 = (uint64_t)my_s * 8192ull + (uint64_t)hq0 * 512ull + 256ull;
    const uint64_t qg_b1 = (uint64_t)my_s * 8192ull + (uint64_t)hq1 * 512ull + 256ull;
    const uint64_t o_b0 = (uint64_t)my_s * 4096ull + (uint64_t)hq0 * 256ull;
    const uint64_t o_b1 = (uint64_t)my_s * 4096ull + (uint64_t)hq1 * 256ull;
    #pragma unroll
    for (uint32_t nd = 0u; nd < 32u; ++nd) {
        const uint32_t d_off = nd * 8u + 2u * t;
        const uint32_t g0p = *(const uint32_t*)&qg_ptr[qg_b0 + d_off];
        const float g0a = bf16_to_f32(g0p & 0xffffu);
        const float g0b = bf16_to_f32(g0p >> 16u);
        const uint16_t y0a = f32_to_bf16((o[nd][0] * inv_l0) / (1.0f + expf(-g0a)));
        const uint16_t y0b = f32_to_bf16((o[nd][1] * inv_l0) / (1.0f + expf(-g0b)));
        *(uint32_t*)&out_ptr[o_b0 + d_off] = (uint32_t)y0a | ((uint32_t)y0b << 16u);

        const uint32_t g1p = *(const uint32_t*)&qg_ptr[qg_b1 + d_off];
        const float g1a = bf16_to_f32(g1p & 0xffffu);
        const float g1b = bf16_to_f32(g1p >> 16u);
        const uint16_t y1a = f32_to_bf16((o[nd][2] * inv_l1) / (1.0f + expf(-g1a)));
        const uint16_t y1b = f32_to_bf16((o[nd][3] * inv_l1) / (1.0f + expf(-g1b)));
        *(uint32_t*)&out_ptr[o_b1 + d_off] = (uint32_t)y1a | ((uint32_t)y1b << 16u);
    }
}
