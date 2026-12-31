//! Apple AGX G13X (`qwen4_g13x.agxbin`) bare-metal kernel ABI structs and offline bundle validator.
//!
//! Every struct layout is `extern struct` matching the exact GLSL 460 std430 `push_constant`
//! block of the corresponding `src/kernels/apple/qwen4/q4_*.comp` shader.

const std = @import("std");
const agxbin = @import("../../hal/apple/agxbin.zig");
const replay = @import("../../hal/apple/replay.zig");
const shared_abi = @import("../glsl/qwen4_abi.zig");

pub const QWEN4_G13X_AGXBIN = @embedFile("agxbin/qwen4_g13x.agxbin");

const TK = replay.TypedKernel;

pub const Q4AgxKernels = struct {
    embed_affine8: TK(shared_abi.EmbedAffine8Args),
    qmm_affine8: TK(shared_abi.QmmAffine8Args),
    qmm_affine8_s2: TK(shared_abi.QmmAffine8Args),
    qmm_affine8_gemm: TK(shared_abi.QmmAffine8Args),
    qmm_affine8_gemm_m32: TK(shared_abi.QmmAffine8Args),
    qmm_affine8_small_m: TK(shared_abi.QmmAffine8Args),
    qmm_affine6: TK(shared_abi.QmmAffine6Args),
    qmm_affine6_s2: TK(shared_abi.QmmAffine6Args),
    ple_post: TK(shared_abi.PlePostArgs),
    hc_fuse: TK(shared_abi.HcFuseArgs),
    hc_norm_down: TK(shared_abi.HcNormDownArgs),
    hc_up_s2: TK(shared_abi.HcFuseArgs),
    hc_up_gemm: TK(shared_abi.HcUpGemmArgs),
    gdn_conv: TK(shared_abi.GdnConvArgs),
    gdn_delta: TK(shared_abi.GdnDeltaArgs),
    rmsnorm_gated: TK(shared_abi.RmsNormGatedArgs),
    gdn_wy_prep: TK(shared_abi.GdnWyPrepArgs),
    gdn_chunk: TK(shared_abi.GdnChunkArgs),
    attn_qk_rope_q8: TK(shared_abi.AttnQkRopeQ8Args),
    attn_sdpa_q8: TK(shared_abi.AttnSdpaQ8Args),
    attn_sdpa_q8_cm: TK(shared_abi.AttnSdpaQ8Args),
    attn_flash_q8: TK(shared_abi.AttnFlashQ8Args),
    attn_qk_gemm: TK(shared_abi.AttnQkGemmArgs),
    attn_softmax: TK(shared_abi.AttnSoftmaxArgs),
    attn_pv_gemm: TK(shared_abi.AttnPvGemmArgs),
    attn_qk_dec: TK(shared_abi.AttnQkDecArgs),
    attn_softmax_dec: TK(shared_abi.AttnSoftmaxDecArgs),
    attn_pv_dec: TK(shared_abi.AttnPvDecArgs),
    moe_router: TK(shared_abi.MoeRouterArgs),
    moe_router_gemm: TK(shared_abi.MoeRouterGemmArgs),
    moe_group: TK(shared_abi.MoeGroupArgs),
    sh_gate_up: TK(shared_abi.ShGateUpArgs),
    sh_gate_up_s2: TK(shared_abi.ShGateUpArgs),
    moe_gate_up: TK(shared_abi.MoeGateUpArgs),
    moe_gate_up_s2: TK(shared_abi.MoeGateUpS2Args),
    moe_gate_up_gemm: TK(shared_abi.MoeGateUpGemmArgs),
    moe_down_fused: TK(shared_abi.MoeDownFusedArgs),
    moe_down_fused_s2: TK(shared_abi.MoeDownFusedS2Args),
    moe_down_gemm: TK(shared_abi.MoeDownGemmArgs),
    moe_down_combine: TK(shared_abi.MoeDownCombineArgs),
    argmax_fast: TK(shared_abi.ArgmaxFastArgs),
    cand_compact: TK(shared_abi.CandCompactArgs),
    mtp_prep: TK(shared_abi.MtpPrepArgs),

    pub fn bind(mod: *const replay.AgxKernelModule) !Q4AgxKernels {
        return mod.bindPrefixed(Q4AgxKernels, "q4_");
    }
};

test "Embedded qwen4_g13x.agxbin validates offline with 43 zero-spill kernels & exact ABI sizes" {
    const bundle = try agxbin.AgxBundle.parseAndValidate(QWEN4_G13X_AGXBIN, .{
        .chip = .g13x,
        .has_soft_faults = true,
    });
    const fields = @typeInfo(Q4AgxKernels).@"struct".fields;
    try std.testing.expectEqual(@as(usize, fields.len), bundle.kernelCount());

    inline for (fields) |f| {
        const k = try bundle.findKernel("q4_" ++ f.name);
        const entry = k.entry;
        try std.testing.expectEqual(@as(u32, 0), entry.spills);
        try std.testing.expectEqual(@as(u32, 0), entry.scratch_size);
        try std.testing.expectEqual(@as(u32, 0), entry.preamble_scratch_size);
        try std.testing.expect(@as(usize, entry.arg_halfs) * 2 <= @sizeOf(f.type.ArgsType));
    }

    // Explicit std430 push-constant offset assertions for Gate 4 attention super-tile & dec ABI
    try std.testing.expectEqual(@as(usize, 24), @offsetOf(shared_abi.AttnQkGemmArgs, "scores_addr"));
    try std.testing.expectEqual(@as(usize, 44), @offsetOf(shared_abi.AttnQkGemmArgs, "k_start"));
    try std.testing.expectEqual(@as(usize, 52), @offsetOf(shared_abi.AttnQkGemmArgs, "k_stride"));
    try std.testing.expectEqual(@as(usize, 16), @offsetOf(shared_abi.AttnSoftmaxArgs, "p_addr"));
    try std.testing.expectEqual(@as(usize, 52), @offsetOf(shared_abi.AttnSoftmaxArgs, "k_start"));
    try std.testing.expectEqual(@as(usize, 60), @offsetOf(shared_abi.AttnSoftmaxArgs, "k_stride"));
    try std.testing.expectEqual(@as(usize, 68), @offsetOf(shared_abi.AttnPvGemmArgs, "k_start"));
    try std.testing.expectEqual(@as(usize, 76), @offsetOf(shared_abi.AttnPvGemmArgs, "k_stride"));
    try std.testing.expectEqual(@as(usize, 80), @offsetOf(shared_abi.AttnPvGemmArgs, "is_last"));
    try std.testing.expectEqual(@as(usize, 72), @sizeOf(shared_abi.AttnQkDecArgs));
    try std.testing.expectEqual(@as(usize, 32), @offsetOf(shared_abi.AttnQkDecArgs, "tile_max_addr"));
    try std.testing.expectEqual(@as(usize, 64), @offsetOf(shared_abi.AttnQkDecArgs, "max_tiles"));
    try std.testing.expectEqual(@as(usize, 68), @offsetOf(shared_abi.AttnQkDecArgs, "scale"));
    try std.testing.expectEqual(@as(usize, 72), @sizeOf(shared_abi.AttnSoftmaxDecArgs));
    try std.testing.expectEqual(@as(usize, 32), @offsetOf(shared_abi.AttnSoftmaxDecArgs, "l_part_addr"));
    try std.testing.expectEqual(@as(usize, 64), @offsetOf(shared_abi.AttnSoftmaxDecArgs, "max_tiles"));
    try std.testing.expectEqual(@as(usize, 68), @offsetOf(shared_abi.AttnSoftmaxDecArgs, "sm_splits"));
    try std.testing.expectEqual(@as(usize, 88), @sizeOf(shared_abi.AttnPvDecArgs));
    try std.testing.expectEqual(@as(usize, 24), @offsetOf(shared_abi.AttnPvDecArgs, "l_part_addr"));
    try std.testing.expectEqual(@as(usize, 72), @offsetOf(shared_abi.AttnPvDecArgs, "num_splits"));
    try std.testing.expectEqual(@as(usize, 76), @offsetOf(shared_abi.AttnPvDecArgs, "sm_splits"));
    try std.testing.expectEqual(@as(usize, 80), @offsetOf(shared_abi.AttnPvDecArgs, "phase"));
}
