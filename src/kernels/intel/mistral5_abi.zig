//! Intel Xe3 (`mistral5_xe3.xebin`) bare-metal Mistral 5 Nano 95B-A7B kernel ABI & offline validator.
//!
//! Re-exports every shared `extern struct` push-constant layout from `src/kernels/glsl/mistral5_abi.zig`
//! so Apple AGX and Intel Xe3 never drift on shader ABI, and binds all 31 live SIMD32 Xe3 kernels
//! (including 8 native Xe3 hardware XMX `8x16x16` FP16->FP32 `dpas` cooperative-matrix kernels) with strict
//! compile-time `TypedKernel(Args)` enforcement and offline zero-spill / zero-scratch checks.

const std = @import("std");
const xebin = @import("../../hal/intel/xebin.zig");
const replay = @import("../../hal/intel/replay.zig");
const shared_abi = @import("../glsl/mistral5_abi.zig");

pub const MISTRAL5_XE3_XEBIN: []const u8 = @embedFile("xebin/mistral5_xe3.xebin");

const TK = replay.TypedKernel;

/// Strictly typed 31-kernel Mistral 5 Nano Xe3 table.
pub const M5XeKernels = struct {
    embed_wide: TK(shared_abi.EmbedWideArgs),
    wide_read_norm: TK(shared_abi.WideReadNormArgs),
    wide_write: TK(shared_abi.WideWriteArgs),
    bf16_gemv: TK(shared_abi.Bf16MatmulArgs),
    bf16_gemm: TK(shared_abi.Bf16MatmulArgs),
    fp8_gemv: TK(shared_abi.Fp8MatmulArgs),
    fp8_gemm: TK(shared_abi.Fp8MatmulArgs),
    gdp_conv: TK(shared_abi.GdpConvArgs),
    gdp_delta_h3: TK(shared_abi.GdpDeltaH3Args),
    layernorm: TK(shared_abi.LayerNormArgs),
    kv_store: TK(shared_abi.KvStoreArgs),
    dsa_score: TK(shared_abi.DsaScoreArgs),
    dsa_topk: TK(shared_abi.DsaTopkArgs),
    sparse_mqa_sdpa: TK(shared_abi.SparseMqaSdpaArgs),
    moe_router: TK(shared_abi.MoeRouterArgs),
    mxfp4_moe_w1: TK(shared_abi.MoeW1Args),
    mxfp4_moe_w2: TK(shared_abi.MoeW2Args),
    moe_group: TK(shared_abi.MoeGroupArgs),
    mxfp4_moe_w1_grouped: TK(shared_abi.MoeW1GroupedArgs),
    mxfp4_moe_w2_grouped: TK(shared_abi.MoeW2GroupedArgs),
    argmax_f32: TK(shared_abi.ArgmaxF32Args),
    cand_compact_f32: TK(shared_abi.CandCompactF32Args),
    fp8_gemv_s2: TK(shared_abi.Fp8MatmulArgs),
    fp8_gemv_s4: TK(shared_abi.Fp8MatmulArgs),
    bf16_gemv_s4: TK(shared_abi.Bf16MatmulArgs),
    fp8_gemm_64: TK(shared_abi.Fp8MatmulArgs),
    moe_combine_norm: TK(shared_abi.MoeCombineNormArgs),
    gdp_conv_delta_h3: TK(shared_abi.GdpConvDeltaH3Args),
    fp8_gemm_64x128: TK(shared_abi.Fp8MatmulArgs),
    mxfp4_moe_w1_grouped_t32: TK(shared_abi.MoeW1GroupedArgs),
    mxfp4_moe_w2_grouped_t32: TK(shared_abi.MoeW2GroupedArgs),

    pub fn bind(mod: *const replay.XeKernelModule) !M5XeKernels {
        return mod.bindPrefixed(M5XeKernels, "m5_");
    }
};

test "mistral5_xe3.xebin embeds all 31 typed kernels with strict Xe3 zero-spill & push-size ABI compliance" {
    const parsed = try xebin.ParsedXebin.parse(MISTRAL5_XE3_XEBIN);
    try std.testing.expectEqual(@as(u16, 30), parsed.header.ip_ver_major);
    const fields = std.meta.fields(M5XeKernels);
    try std.testing.expectEqual(@as(u32, fields.len), parsed.header.num_kernels);

    inline for (fields) |f| {
        const k = try parsed.find("m5_" ++ f.name);
        try std.testing.expectEqual(@as(u32, 0), k.total_scratch);
        try std.testing.expectEqual(@as(u8, 0), k.prog_spilled);
        try std.testing.expectEqual(@as(u8, 32), k.simd_size);
        try std.testing.expect(@sizeOf(f.type.ArgsType) >= k.push_bytes);
    }
    try std.testing.expectEqual(@as(usize, 56), @sizeOf(shared_abi.MoeGroupArgs));
}
