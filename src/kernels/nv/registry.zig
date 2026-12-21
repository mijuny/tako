//! Embedded compiled NVIDIA cubin registry (sm_86 Ampere + sm_120 Blackwell).
//! Zero runtime NVRTC / libcuda dependency: binaries are compiled ahead-of-time via ptxas/nvcc.

const std = @import("std");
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
        else => blk: {
            const name = @tagName(id);
            if (std.mem.startsWith(u8, name, "qwen4_")) break :blk .{ .entry = name, .cubin = q4 };
            if (std.mem.startsWith(u8, name, "m5_")) break :blk .{ .entry = name, .cubin = m5 };
            unreachable;
        },
    };
}

/// Comptime binder: loads every `LoadedKernel` field in `T` by looking up `<prefix><field_name>`
/// in `KernelId`, rolling back cleanly via `unloadStruct` on partial failure.
pub fn loadKernelStruct(comptime T: type, comptime prefix: []const u8, dev: anytype) !T {
    var k: T = .{};
    errdefer unloadKernelStruct(&k, dev);
    const isa = dev.caps.isa;
    inline for (std.meta.fields(T)) |f| {
        const kid: KernelId = @field(KernelId, prefix ++ f.name);
        const art = try getKernel(isa, kid);
        @field(k, f.name) = try dev.loadKernel(art.cubin, art.entry);
    }
    return k;
}

pub fn unloadKernelStructChecked(k: anytype, dev: anytype) !void {
    const T = @typeInfo(@TypeOf(k)).pointer.child;
    var had_err = false;
    inline for (std.meta.fields(T)) |f| {
        const kp = &@field(k, f.name);
        if (kp.loaded) {
            dev.unloadKernelChecked(kp) catch {
                had_err = true;
            };
        }
    }
    if (had_err) return error.KernelUnloadFailed;
}

pub fn unloadKernelStruct(k: anytype, dev: anytype) void {
    unloadKernelStructChecked(k, dev) catch {};
}

test "all registered NVIDIA cubins parse cleanly with zero spills and no unsupported constant banks" {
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
