// Bare-metal AMDGPU (gfx1200 RDNA4) verification & benchmark kernels.
// Compiled directly with:
//   clang -target amdgcn-amd-amdhsa -mcpu=gfx1200 -O3 -nogpulib -Xclang -fvisibility=default
// Zero ROCm SDK headers, zero HIP, zero OpenCL device libraries, zero stack!

#include <stdint.h>

typedef __attribute__((address_space(1))) float* g_f32_p;
typedef __attribute__((address_space(1))) const float* g_cf32_p;
typedef __attribute__((address_space(1))) uint32_t* g_u32_p;
typedef __attribute__((address_space(1))) const uint32_t* g_cu32_p;

typedef float f32x4 __attribute__((ext_vector_type(4)));
typedef __attribute__((address_space(1))) f32x4* g_f32x4_p;
typedef __attribute__((address_space(1))) const f32x4* g_cf32x4_p;

typedef struct {
    uint64_t a_addr;
    uint64_t b_addr;
    uint64_t out_addr;
    uint32_t n;
    uint32_t _pad;
} VecAddArgs;

typedef struct {
    uint64_t src_addr;
    uint64_t dst_addr;
    uint32_t n_vec4;
    uint32_t stride;
} MembwCopyArgs;

typedef struct {
    uint64_t counter_addr;
    uint32_t expected;
    uint32_t _pad;
} ChainStepArgs;

__attribute__((amdgpu_kernel))
void nano_nop(uint64_t dummy) {
    (void)dummy;
}

__attribute__((amdgpu_kernel))
void nano_vec_add(VecAddArgs p) {
    uint32_t gid = __builtin_amdgcn_workgroup_id_x() * 64u + __builtin_amdgcn_workitem_id_x();
    if (gid < p.n) {
        g_cf32_p a = (g_cf32_p)p.a_addr;
        g_cf32_p b = (g_cf32_p)p.b_addr;
        g_f32_p out = (g_f32_p)p.out_addr;
        out[gid] = a[gid] + b[gid];
    }
}

__attribute__((amdgpu_kernel))
void nano_chain_inc(ChainStepArgs p) {
    if (__builtin_amdgcn_workgroup_id_x() == 0u && __builtin_amdgcn_workitem_id_x() == 0u) {
        g_u32_p cnt = (g_u32_p)p.counter_addr;
        uint32_t cur = cnt[0];
        if (cur == p.expected) {
            cnt[0] = cur + 1u;
        } else {
            cnt[1] = 0xdead0000u | p.expected;
        }
    }
}

__attribute__((amdgpu_kernel))
void nano_membw_copy(MembwCopyArgs p) {
    if (p.stride == 0u) return;
    uint32_t gid = __builtin_amdgcn_workgroup_id_x() * 256u + __builtin_amdgcn_workitem_id_x();
    g_cf32x4_p src = (g_cf32x4_p)p.src_addr;
    g_f32x4_p dst = (g_f32x4_p)p.dst_addr;
    for (uint32_t i = gid; i < p.n_vec4; i += p.stride) {
        dst[i] = src[i];
    }
}
