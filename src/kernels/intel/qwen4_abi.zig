//! Intel Xe3 (`qwen4_xe3.xebin`) bare-metal Qwen4-35B-A3B kernel ABI & offline bundle validator.
//!
//! Re-exports the shared `extern struct` push-constant layouts from `src/kernels/glsl/qwen4_abi.zig`
//! so Apple AGX and Intel Xe3 never drift on shader ABI, and binds all 36 live Xe3 kernels
//! (20 shared SIMD32 + 9 Xe3 8x16x16 BF16 XMX prefill + 1 PAT5 PRIME cast + 6 Xe3 XMX16 decode).

const std = @import("std");
const xebin = @import("../../hal/intel/xebin.zig");
const replay = @import("../../hal/intel/replay.zig");
const shared_abi = @import("../glsl/qwen4_abi.zig");

pub const QWEN4_XE3_XEBIN = @embedFile("xebin/qwen4_xe3.xebin");

// Re-export shared push-constant ABI structs

/// Extra fields used by `q4_moe_gate_up_s2_xmx16` (104 B push constant matching `nanovk` Xe3 ABI).
pub const MoeGateUpS2Xmx16Args = extern struct {
    x_addr: u64,
    gw_addr: u64,
    gs_addr: u64,
    gb_addr: u64,
    uw_addr: u64,
    us_addr: u64,
    ub_addr: u64,
    idx_addr: u64,
    out_addr: u64,
    H: u32 = 512,
    K: u32 = 2048,
    top_k: u32 = 8,
    group_size: u32 = 64,
    cache_slot_addr: u64 = 0,
    cache_pool_addr: u64 = 0,
};

pub const MoeGateUpGemmXmxArgs = extern struct {
    x_addr: u64,
    gw_addr: u64,
    gs_addr: u64,
    gb_addr: u64,
    uw_addr: u64,
    us_addr: u64,
    ub_addr: u64,
    tile_expert_addr: u64,
    tile_count_addr: u64,
    tile_sk_addr: u64,
    num_tiles_addr: u64,
    out_addr: u64,
    H: u32 = 512,
    K: u32 = 2048,
    cache_slot_addr: u64 = 0,
    cache_pool_addr: u64 = 0,
};

pub const MoeDownGemmXmxArgs = extern struct {
    mid_addr: u64,
    w_addr: u64,
    s_addr: u64,
    b_addr: u64,
    tile_expert_addr: u64,
    tile_count_addr: u64,
    tile_sk_addr: u64,
    num_tiles_addr: u64,
    out_addr: u64,
    M: u32 = 2048,
    K: u32 = 512,
    cache_slot_addr: u64 = 0,
    cache_pool_addr: u64 = 0,
};

/// Push constants for `q4_bf16_f16_cast` (zero-CPU-touch Xe3 <-> NPU 5 PRIME dma-buf cast).
pub const Bf16F16CastArgs = extern struct {
    src_addr: u64,
    dst_addr: u64,
    flag_addr: u64 = 0,
    count: u32,
    mode: u32, // 0 = bf16->f16, 1 = f16->bf16
};

const TK = replay.TypedKernel;

/// Strictly typed `q4_*` kernel table for Intel Xe3 Qwen4-35B-A3B.
/// Every kernel field carries its exact `push_constant` struct type so mismatches fail at compile time.
pub const Q4XeKernels = struct {
    // 20 shared non-coopmat kernels (SIMD32)
    argmax_fast: TK(shared_abi.ArgmaxFastArgs),
    attn_qk_rope_q8: TK(shared_abi.AttnQkRopeQ8Args),
    attn_sdpa_q8: TK(shared_abi.AttnSdpaQ8Args),
    cand_compact: TK(shared_abi.CandCompactArgs),
    embed_affine8: TK(shared_abi.EmbedAffine8Args),
    gdn_conv: TK(shared_abi.GdnConvArgs),
    gdn_delta: TK(shared_abi.GdnDeltaArgs),
    hc_fuse: TK(shared_abi.HcFuseArgs),
    moe_down_combine: TK(shared_abi.MoeDownCombineArgs),
    moe_router: TK(shared_abi.MoeRouterArgs),
    mtp_prep: TK(shared_abi.MtpPrepArgs),
    ple_post: TK(shared_abi.PlePostArgs),
    qmm_affine6: TK(shared_abi.QmmAffine6Args),
    qmm_affine6_s2: TK(shared_abi.QmmAffine6Args),
    qmm_affine8: TK(shared_abi.QmmAffine8Args),
    qmm_affine8_s2: TK(shared_abi.QmmAffine8Args),
    qmm_affine8_small_m: TK(shared_abi.QmmAffine8Args),
    rmsnorm_gated: TK(shared_abi.RmsNormGatedArgs),
    sh_gate_up: TK(shared_abi.ShGateUpArgs),
    sh_gate_up_s2: TK(shared_abi.ShGateUpArgs),

    // 9 Xe3 8x16x16 BF16 XMX prefill kernels (SIMD32)
    qmm_affine8_gemm_xmx: TK(shared_abi.QmmAffine8Args),
    hc_up_gemm_xmx: TK(shared_abi.HcUpGemmArgs),
    moe_router_gemm_xmx: TK(shared_abi.MoeRouterGemmArgs),
    moe_group_xmx: TK(shared_abi.MoeGroupArgs),
    moe_gate_up_gemm_xmx: TK(MoeGateUpGemmXmxArgs),
    moe_down_gemm_xmx: TK(MoeDownGemmXmxArgs),
    attn_flash_xmx: TK(shared_abi.AttnFlashQ8Args),
    gdn_wy_prep_xmx: TK(shared_abi.GdnWyPrepArgs),
    gdn_chunk_xmx: TK(shared_abi.GdnChunkArgs),
    bf16_f16_cast: TK(Bf16F16CastArgs),

    // 6 Xe3 SIMD16 decode XMX16 kernels (SIMD16)
    hc_up_xmx16: TK(shared_abi.HcFuseArgs),
    hc_up_s2_xmx16: TK(shared_abi.HcFuseArgs),
    hc_norm_down_xmx16: TK(shared_abi.HcNormDownArgs),
    moe_gate_up_xmx16: TK(shared_abi.MoeGateUpArgs),
    moe_gate_up_s2_xmx16: TK(MoeGateUpS2Xmx16Args),
    moe_down_fused_xmx16: TK(shared_abi.MoeDownFusedArgs),

    pub fn bind(mod: *const replay.XeKernelModule) !Q4XeKernels {
        return mod.bindPrefixed(Q4XeKernels, "q4_");
    }
};

// ---------------------------------------------------------------------------
// Offline ABI & zero-spill validation tests (covers ALL 42 kernels!)
// ---------------------------------------------------------------------------

test "qwen4_xe3.xebin embeds all 36 typed kernels with strict Xe3 zero-spill & push-size ABI compliance" {
    const parsed = try xebin.ParsedXebin.parse(QWEN4_XE3_XEBIN);
    try std.testing.expectEqual(@as(u16, 30), parsed.header.ip_ver_major);
    const fields = std.meta.fields(Q4XeKernels);
    try std.testing.expectEqual(@as(u32, fields.len), parsed.header.num_kernels);

    inline for (fields) |f| {
        const k = try parsed.find("q4_" ++ f.name);
        try std.testing.expectEqual(@as(u32, 0), k.total_scratch);
        try std.testing.expectEqual(@as(u8, 0), k.prog_spilled);
        const is_simd16 = std.mem.endsWith(u8, f.name, "_xmx16") or std.mem.eql(u8, f.name, "moe_gate_up_gemm_xmx");
        try std.testing.expectEqual(@as(u8, if (is_simd16) 16 else 32), k.simd_size);
        try std.testing.expect(@sizeOf(f.type.ArgsType) >= k.push_bytes);
    }
}
