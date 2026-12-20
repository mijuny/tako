//! Embedded compiled NVIDIA cubin registry (sm_86 Ampere + sm_120 Blackwell).
//! Zero runtime NVRTC / libcuda dependency: binaries are compiled ahead-of-time via ptxas/nvcc.

const capabilities = @import("../../hal/capabilities.zig");

pub const KernelId = enum {
    add,
    reduce_f32,
    membw,
    rmsnorm,
    affine8,
    // Qwen4 35B-A3B bare-metal kernel suite
    qwen4_embed_affine8,
    qwen4_qmm_affine8,
    qwen4_ple_gate,
    qwen4_ple_conv,
    qwen4_hc_norm_down,
    qwen4_hc_norm_down_d,
    qwen4_hc_fuse,
    qwen4_gdn_conv,
    qwen4_gdn_delta,
    qwen4_rmsnorm_gated,
    qwen4_attn_qk_rope,
    qwen4_attn_sdpa,
    qwen4_moe_router,
    qwen4_sh_gate_up,
    qwen4_moe_gate_up,
    qwen4_moe_down_fused,
    qwen4_qmm_affine6,
    qwen4_qmm_affine6_s1,
    qwen4_argmax_fast,
    // NV-6: Q8_0 KV + MTP + S=2 weight-sharing kernels
    qwen4_mtp_prep,
    qwen4_attn_qk_rope_q8,
    qwen4_attn_sdpa_q8,
    qwen4_qmm_affine8_s2,
    qwen4_hc_norm_down_s2_d,
    qwen4_hc_up_s2,
    qwen4_sh_gate_up_s2,
    qwen4_moe_gate_up_s2,
    qwen4_moe_down_fused_s2,
    qwen4_qmm_affine6_s2,
    // NV-7: GPU candidate compaction for fast temperature sampling
    qwen4_cand_compact,
    // NV-8: BF16 Tensor Core (mma.sync) batched prefill + grouped MoE
    qwen4_qmm_affine8_gemm,
    qwen4_sh_gate_up_gemm,
    qwen4_moe_router_gemm,
    qwen4_moe_group,
    qwen4_moe_gate_up_gemm,
    qwen4_moe_down_gemm,
    qwen4_moe_combine_s,
    // NV-7B: Tiered VRAM+RAM pointer-table MoE + CPU+GPU Hybrid MoE
    qwen4_moe_gate_up_tier,
    qwen4_moe_down_fused_tier,
    // NV-9: FlashAttention-2 BF16 Tensor-Core Prefill SDPA (Q8_0 & BF16 KV)
    qwen4_attn_prefill_q8,
    qwen4_attn_prefill_bf16,
    // Mistral 5 Nano (NemoChonk-Nano-95B-A7B) bare-metal kernel suite
    m5_embed_wide,
    m5_wide_read_norm,
    m5_wide_write,
    m5_bf16_gemv,
    m5_bf16_gemm,
    m5_gdp_conv,
    m5_gdp_delta_h3,
    m5_layernorm,
    m5_kv_store,
    m5_dsa_score,
    m5_dsa_topk,
    m5_sparse_mqa_sdpa,
    m5_moe_router,
    m5_mxfp4_moe_w1_tier,
    m5_mxfp4_moe_w2_tier,
    m5_argmax_f32,
    m5_cand_compact_f32,
    m5_mtp_concat_norm,
    m5_fp8_gemv,
    m5_fp8_gemm,
    m5_moe_group,
    m5_mxfp4_moe_w1_grouped,
    m5_mxfp4_moe_w2_grouped,
    m5_moe_combine_s,
    m5_wide_write_read_norm,
    m5_moe_combine_norm,
    m5_moe_group_t32,
    m5_mxfp4_moe_w1_grouped_t32,
    m5_mxfp4_moe_w2_grouped_t32,
    m5_lm_cs_filter,
    m5_lm_bf16_rescore,
    m5_gdp_conv_delta_h3_s1,
    m5_gdp_delta_h3_split,
    m5_gdp_onorm,
    m5_fp8_gemv_s2,
    m5_bf16_gemv_s2,
    m5_mtp_mix,
    m5_gdp_conv_delta_h3_s2,
};

pub const KernelArtifact = struct {
    entry: []const u8,
    cubin: []const u8,
};

pub const RegistryError = error{
    UnsupportedIsaForKernel,
};

const add_sm_86 = @embedFile("cubin/add_sm_86.cubin");
const add_sm_120 = @embedFile("cubin/add_sm_120.cubin");
const reduce_sm_86 = @embedFile("cubin/reduce_sm_86.cubin");
const reduce_sm_120 = @embedFile("cubin/reduce_sm_120.cubin");
const membw_sm_86 = @embedFile("cubin/membw_sm_86.cubin");
const membw_sm_120 = @embedFile("cubin/membw_sm_120.cubin");
const rmsnorm_sm_86 = @embedFile("cubin/rmsnorm_sm_86.cubin");
const rmsnorm_sm_120 = @embedFile("cubin/rmsnorm_sm_120.cubin");
const affine8_sm_86 = @embedFile("cubin/affine8_sm_86.cubin");
const affine8_sm_120 = @embedFile("cubin/affine8_sm_120.cubin");
const qwen4_sm_86 = @embedFile("cubin/qwen4_sm_86.cubin");
const qwen4_sm_120 = @embedFile("cubin/qwen4_sm_120.cubin");
const mistral5_sm_86 = @embedFile("cubin/mistral5_sm_86.cubin");
const mistral5_sm_120 = @embedFile("cubin/mistral5_sm_120.cubin");

pub fn getKernel(isa: capabilities.ComputeIsa, id: KernelId) RegistryError!KernelArtifact {
    const q4 = switch (isa) {
        .nv_sm86 => qwen4_sm_86,
        .nv_sm120 => qwen4_sm_120,
        else => return RegistryError.UnsupportedIsaForKernel,
    };
    const m5 = switch (isa) {
        .nv_sm86 => mistral5_sm_86,
        .nv_sm120 => mistral5_sm_120,
        else => return RegistryError.UnsupportedIsaForKernel,
    };
    return switch (id) {
        .add => .{ .entry = "nano_add", .cubin = if (isa == .nv_sm86) add_sm_86 else add_sm_120 },
        .reduce_f32 => .{ .entry = "nano_reduce_f32", .cubin = if (isa == .nv_sm86) reduce_sm_86 else reduce_sm_120 },
        .membw => .{ .entry = "nano_membw", .cubin = if (isa == .nv_sm86) membw_sm_86 else membw_sm_120 },
        .rmsnorm => .{ .entry = "nano_rmsnorm", .cubin = if (isa == .nv_sm86) rmsnorm_sm_86 else rmsnorm_sm_120 },
        .affine8 => .{ .entry = "nano_affine8", .cubin = if (isa == .nv_sm86) affine8_sm_86 else affine8_sm_120 },
        .qwen4_embed_affine8 => .{ .entry = "qwen4_embed_affine8", .cubin = q4 },
        .qwen4_qmm_affine8 => .{ .entry = "qwen4_qmm_affine8", .cubin = q4 },
        .qwen4_ple_gate => .{ .entry = "qwen4_ple_gate", .cubin = q4 },
        .qwen4_ple_conv => .{ .entry = "qwen4_ple_conv", .cubin = q4 },
        .qwen4_hc_norm_down => .{ .entry = "qwen4_hc_norm_down", .cubin = q4 },
        .qwen4_hc_norm_down_d => .{ .entry = "qwen4_hc_norm_down_d", .cubin = q4 },
        .qwen4_hc_fuse => .{ .entry = "qwen4_hc_fuse", .cubin = q4 },
        .qwen4_gdn_conv => .{ .entry = "qwen4_gdn_conv", .cubin = q4 },
        .qwen4_gdn_delta => .{ .entry = "qwen4_gdn_delta", .cubin = q4 },
        .qwen4_rmsnorm_gated => .{ .entry = "qwen4_rmsnorm_gated", .cubin = q4 },
        .qwen4_attn_qk_rope => .{ .entry = "qwen4_attn_qk_rope", .cubin = q4 },
        .qwen4_attn_sdpa => .{ .entry = "qwen4_attn_sdpa", .cubin = q4 },
        .qwen4_moe_router => .{ .entry = "qwen4_moe_router", .cubin = q4 },
        .qwen4_sh_gate_up => .{ .entry = "qwen4_sh_gate_up", .cubin = q4 },
        .qwen4_moe_gate_up => .{ .entry = "qwen4_moe_gate_up", .cubin = q4 },
        .qwen4_moe_down_fused => .{ .entry = "qwen4_moe_down_fused", .cubin = q4 },
        .qwen4_qmm_affine6 => .{ .entry = "qwen4_qmm_affine6", .cubin = q4 },
        .qwen4_qmm_affine6_s1 => .{ .entry = "qwen4_qmm_affine6_s1", .cubin = q4 },
        .qwen4_argmax_fast => .{ .entry = "qwen4_argmax_fast", .cubin = q4 },
        .qwen4_mtp_prep => .{ .entry = "qwen4_mtp_prep", .cubin = q4 },
        .qwen4_attn_qk_rope_q8 => .{ .entry = "qwen4_attn_qk_rope_q8", .cubin = q4 },
        .qwen4_attn_sdpa_q8 => .{ .entry = "qwen4_attn_sdpa_q8", .cubin = q4 },
        .qwen4_qmm_affine8_s2 => .{ .entry = "qwen4_qmm_affine8_s2", .cubin = q4 },
        .qwen4_hc_norm_down_s2_d => .{ .entry = "qwen4_hc_norm_down_s2_d", .cubin = q4 },
        .qwen4_hc_up_s2 => .{ .entry = "qwen4_hc_up_s2", .cubin = q4 },
        .qwen4_sh_gate_up_s2 => .{ .entry = "qwen4_sh_gate_up_s2", .cubin = q4 },
        .qwen4_moe_gate_up_s2 => .{ .entry = "qwen4_moe_gate_up_s2", .cubin = q4 },
        .qwen4_moe_down_fused_s2 => .{ .entry = "qwen4_moe_down_fused_s2", .cubin = q4 },
        .qwen4_qmm_affine6_s2 => .{ .entry = "qwen4_qmm_affine6_s2", .cubin = q4 },
        .qwen4_cand_compact => .{ .entry = "qwen4_cand_compact", .cubin = q4 },
        .qwen4_qmm_affine8_gemm => .{ .entry = "qwen4_qmm_affine8_gemm", .cubin = q4 },
        .qwen4_sh_gate_up_gemm => .{ .entry = "qwen4_sh_gate_up_gemm", .cubin = q4 },
        .qwen4_moe_router_gemm => .{ .entry = "qwen4_moe_router_gemm", .cubin = q4 },
        .qwen4_moe_group => .{ .entry = "qwen4_moe_group", .cubin = q4 },
        .qwen4_moe_gate_up_gemm => .{ .entry = "qwen4_moe_gate_up_gemm", .cubin = q4 },
        .qwen4_moe_down_gemm => .{ .entry = "qwen4_moe_down_gemm", .cubin = q4 },
        .qwen4_moe_combine_s => .{ .entry = "qwen4_moe_combine_s", .cubin = q4 },
        .qwen4_moe_gate_up_tier => .{ .entry = "qwen4_moe_gate_up_tier", .cubin = q4 },
        .qwen4_moe_down_fused_tier => .{ .entry = "qwen4_moe_down_fused_tier", .cubin = q4 },
        .qwen4_attn_prefill_q8 => .{ .entry = "qwen4_attn_prefill_q8", .cubin = q4 },
        .qwen4_attn_prefill_bf16 => .{ .entry = "qwen4_attn_prefill_bf16", .cubin = q4 },
        .m5_embed_wide => .{ .entry = "m5_embed_wide", .cubin = m5 },
        .m5_wide_read_norm => .{ .entry = "m5_wide_read_norm", .cubin = m5 },
        .m5_wide_write => .{ .entry = "m5_wide_write", .cubin = m5 },
        .m5_bf16_gemv => .{ .entry = "m5_bf16_gemv", .cubin = m5 },
        .m5_bf16_gemm => .{ .entry = "m5_bf16_gemm", .cubin = m5 },
        .m5_gdp_conv => .{ .entry = "m5_gdp_conv", .cubin = m5 },
        .m5_gdp_delta_h3 => .{ .entry = "m5_gdp_delta_h3", .cubin = m5 },
        .m5_layernorm => .{ .entry = "m5_layernorm", .cubin = m5 },
        .m5_kv_store => .{ .entry = "m5_kv_store", .cubin = m5 },
        .m5_dsa_score => .{ .entry = "m5_dsa_score", .cubin = m5 },
        .m5_dsa_topk => .{ .entry = "m5_dsa_topk", .cubin = m5 },
        .m5_sparse_mqa_sdpa => .{ .entry = "m5_sparse_mqa_sdpa", .cubin = m5 },
        .m5_moe_router => .{ .entry = "m5_moe_router", .cubin = m5 },
        .m5_mxfp4_moe_w1_tier => .{ .entry = "m5_mxfp4_moe_w1_tier", .cubin = m5 },
        .m5_mxfp4_moe_w2_tier => .{ .entry = "m5_mxfp4_moe_w2_tier", .cubin = m5 },
        .m5_argmax_f32 => .{ .entry = "m5_argmax_f32", .cubin = m5 },
        .m5_cand_compact_f32 => .{ .entry = "m5_cand_compact_f32", .cubin = m5 },
        .m5_mtp_concat_norm => .{ .entry = "m5_mtp_concat_norm", .cubin = m5 },
        .m5_fp8_gemv => .{ .entry = "m5_fp8_gemv", .cubin = m5 },
        .m5_fp8_gemm => .{ .entry = "m5_fp8_gemm", .cubin = m5 },
        .m5_moe_group => .{ .entry = "m5_moe_group", .cubin = m5 },
        .m5_mxfp4_moe_w1_grouped => .{ .entry = "m5_mxfp4_moe_w1_grouped", .cubin = m5 },
        .m5_mxfp4_moe_w2_grouped => .{ .entry = "m5_mxfp4_moe_w2_grouped", .cubin = m5 },
        .m5_moe_combine_s => .{ .entry = "m5_moe_combine_s", .cubin = m5 },
        .m5_wide_write_read_norm => .{ .entry = "m5_wide_write_read_norm", .cubin = m5 },
        .m5_moe_combine_norm => .{ .entry = "m5_moe_combine_norm", .cubin = m5 },
        .m5_moe_group_t32 => .{ .entry = "m5_moe_group_t32", .cubin = m5 },
        .m5_mxfp4_moe_w1_grouped_t32 => .{ .entry = "m5_mxfp4_moe_w1_grouped_t32", .cubin = m5 },
        .m5_mxfp4_moe_w2_grouped_t32 => .{ .entry = "m5_mxfp4_moe_w2_grouped_t32", .cubin = m5 },
        .m5_lm_cs_filter => .{ .entry = "m5_lm_cs_filter", .cubin = m5 },
        .m5_lm_bf16_rescore => .{ .entry = "m5_lm_bf16_rescore", .cubin = m5 },
        .m5_gdp_conv_delta_h3_s1 => .{ .entry = "m5_gdp_conv_delta_h3_s1", .cubin = m5 },
        .m5_gdp_delta_h3_split => .{ .entry = "m5_gdp_delta_h3_split", .cubin = m5 },
        .m5_gdp_onorm => .{ .entry = "m5_gdp_onorm", .cubin = m5 },
        .m5_fp8_gemv_s2 => .{ .entry = "m5_fp8_gemv_s2", .cubin = m5 },
        .m5_bf16_gemv_s2 => .{ .entry = "m5_bf16_gemv_s2", .cubin = m5 },
        .m5_mtp_mix => .{ .entry = "m5_mtp_mix", .cubin = m5 },
        .m5_gdp_conv_delta_h3_s2 => .{ .entry = "m5_gdp_conv_delta_h3_s2", .cubin = m5 },
    };
}

test "all registered NVIDIA cubins parse cleanly with zero spills and no unsupported constant banks" {
    const std = @import("std");
    const cubin = @import("../../hal/nv/cubin.zig");
    const isas = [_]capabilities.ComputeIsa{ .nv_sm86, .nv_sm120 };
    for (isas) |isa| {
        for (std.meta.tags(KernelId)) |id| {
            const art = try getKernel(isa, id);
            const parsed = cubin.parse(art.cubin, art.entry, .{ .allow_local_mem = false }) catch |e| {
                std.debug.print("CUBIN PARSE FAILED: isa={s} entry={s} err={s}\n", .{ @tagName(isa), art.entry, @errorName(e) });
                return e;
            };
            try std.testing.expectEqual(@as(u32, 0), parsed.frame_size);
            try std.testing.expectEqual(@as(u32, 0), parsed.min_stack_size);
            try std.testing.expect(parsed.text.len > 0);
            const expected_param_base: u16 = if (isa == .nv_sm86) 0x160 else 0x380;
            try std.testing.expectEqual(expected_param_base, parsed.param_base_offset);
        }
    }
}
