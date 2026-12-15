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

pub fn getKernel(isa: capabilities.ComputeIsa, id: KernelId) RegistryError!KernelArtifact {
    const q4 = switch (isa) {
        .nv_sm86 => qwen4_sm_86,
        .nv_sm120 => qwen4_sm_120,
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
    };
}
