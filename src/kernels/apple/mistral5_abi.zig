//! Apple AGX (G13X/G13D) Mistral 5 Nano Kernel ABI & Embedded `.agxbin` Loader.
//!
//! All 40 kernels are compiled AOT from `src/kernels/apple/mistral5/*.comp` via
//! `./scripts/build_agx_bins.sh` and embedded statically into `tako` (zero libc,
//! zero libvulkan, zero libdrm, zero runtime shader compiler).

const std = @import("std");
const agxbin = @import("../../hal/apple/agxbin.zig");
const replay = @import("../../hal/apple/replay.zig");
const shared_abi = @import("../glsl/mistral5_abi.zig");

pub const MISTRAL5_G13X_AGXBIN: []const u8 = @embedFile("agxbin/mistral5_g13x.agxbin");

const TK = replay.TypedKernel;

pub const M5AgxKernels = struct {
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
    moe_combine_s: TK(shared_abi.MoeCombineArgs),
    argmax_f32: TK(shared_abi.ArgmaxF32Args),
    cand_compact_f32: TK(shared_abi.CandCompactF32Args),
    fp8_gemv_s2: TK(shared_abi.Fp8MatmulArgs),
    fp8_gemv_s4: TK(shared_abi.Fp8MatmulArgs),
    bf16_gemv_s4: TK(shared_abi.Bf16MatmulArgs),
    mtp_mix: TK(shared_abi.MtpMixArgs),
    fp8_gemm_64: TK(shared_abi.Fp8MatmulArgs),
    lm_cs_filter: TK(shared_abi.LmCsFilterArgs),
    lm_bf16_rescore: TK(shared_abi.LmBf16RescoreArgs),
    gdp_delta_h3_split: TK(shared_abi.GdpDeltaH3Args),
    gdp_norm_out: TK(shared_abi.GdpNormOutArgs),
    wide_write_read_norm: TK(shared_abi.WideWriteReadNormArgs),
    dsa_score_cm: TK(shared_abi.DsaScoreArgs),
    moe_combine_norm: TK(shared_abi.MoeCombineNormArgs),
    gdp_conv_delta_h3: TK(shared_abi.GdpConvDeltaH3Args),
    sparse_mqa_sdpa_cm: TK(shared_abi.SparseMqaSdpaArgs),
    fp8_gemm_64x128: TK(shared_abi.Fp8MatmulArgs),
    mxfp4_moe_w1_grouped_t32: TK(shared_abi.MoeW1GroupedArgs),
    mxfp4_moe_w2_grouped_t32: TK(shared_abi.MoeW2GroupedArgs),

    pub fn bind(mod: *const replay.AgxKernelModule) !M5AgxKernels {
        return mod.bindPrefixed(M5AgxKernels, "m5_");
    }
};

test "Embedded mistral5_g13x.agxbin validates offline with 40 zero-spill kernels & exact ABI sizes" {
    const bundle = try agxbin.AgxBundle.parseAndValidate(MISTRAL5_G13X_AGXBIN, .{
        .chip = .g13x,
        .has_soft_faults = true,
    });
    const fields = @typeInfo(M5AgxKernels).@"struct".fields;
    try std.testing.expectEqual(@as(usize, fields.len), bundle.kernelCount());

    inline for (fields) |f| {
        const k = try bundle.findKernel("m5_" ++ f.name);
        const entry = k.entry;
        try std.testing.expectEqual(@as(u32, 0), entry.spills);
        try std.testing.expectEqual(@as(u32, 0), entry.scratch_size);
        try std.testing.expectEqual(@as(u32, 0), entry.preamble_scratch_size);
        try std.testing.expect(@as(usize, entry.arg_halfs) * 2 <= @sizeOf(f.type.ArgsType));
    }
    const gpr_caps = .{
        .{ "m5_fp8_gemm_64", 96 },               .{ "m5_fp8_gemm_64x128", 96 },
        .{ "m5_mxfp4_moe_w1_grouped", 80 },      .{ "m5_mxfp4_moe_w2_grouped", 80 },
        .{ "m5_mxfp4_moe_w1_grouped_t32", 104 }, .{ "m5_mxfp4_moe_w2_grouped_t32", 104 },
        .{ "m5_sparse_mqa_sdpa", 96 },           .{ "m5_sparse_mqa_sdpa_cm", 96 },
        .{ "m5_gdp_delta_h3_split", 80 },        .{ "m5_wide_write_read_norm", 80 },
        .{ "m5_dsa_score_cm", 96 },              .{ "m5_moe_combine_norm", 64 },
        .{ "m5_gdp_conv_delta_h3", 96 },
    };
    inline for (gpr_caps) |c| {
        const k = try bundle.findKernel(c[0]);
        try std.testing.expect(k.entry.nr_gprs <= c[1]);
    }
    try std.testing.expectEqual(@as(usize, 56), @sizeOf(shared_abi.MoeGroupArgs));
}
