//! Composable Intel Xe3 (`xe` DRM) Qwen4-35B-A3B replay graph emitters.
//!
//! Uses:
//!   - Xe3 SIMD16 XMX16 decode kernels (`q4_hc_norm_down_xmx16`, `q4_hc_up_xmx16`,
//!     `q4_hc_up_s2_xmx16`, `q4_moe_gate_up_xmx16`, `q4_moe_gate_up_s2_xmx16`,
//!     `q4_moe_down_fused_xmx16`) for low-latency `S=1..2` decode & MTP.
//!   - Xe3 8x16x16 BF16 XMX32 prefill kernels (`q4_qmm_affine8_gemm_xmx`,
//!     `q4_hc_up_gemm_xmx`, `q4_moe_router_gemm_xmx`, `q4_moe_group_xmx`,
//!     `q4_moe_gate_up_gemm_xmx`, `q4_moe_down_gemm_xmx`, `q4_attn_flash_xmx`,
//!     `q4_gdn_wy_prep_xmx`, `q4_gdn_chunk_xmx`) for high-throughput `S>=16` prefill.
//!   - Supports both single-graph Full-UMA mode and segmented Desktop-Safe Hybrid
//!     UMA+NVMe mode (splitting only around cold routed-expert layers).

const std = @import("std");
const replay = @import("../../hal/intel/replay.zig");
const q4_abi = @import("../../kernels/intel/qwen4_abi.zig");
const q4_glsl = @import("../../kernels/glsl/qwen4_abi.zig");
const q4_sw = @import("../paged_kv/qwen4_weights.zig");
const shared_g = @import("../paged_kv/qwen4_graphs.zig");
const q4_mod = @import("../qwen4_xe.zig");

const Qwen4Xe = q4_mod.Qwen4Xe;
const bucketNumSplits = Qwen4Xe.bucketNumSplits;
const GdnCacheEntry = q4_mod.GdnCacheEntry;
const AttnCacheEntry = q4_mod.AttnCacheEntry;
const QuantLinear = q4_sw.QuantLinear;
const HcWeights = q4_sw.HcWeights;
const LayerWeights = q4_sw.LayerWeights;
const MtpWeights = q4_sw.MtpWeights;

const DIM = q4_sw.DIM;
const HC_COUNT = q4_sw.HC_COUNT;
const HC_DIM = q4_sw.HC_DIM;
const HC_LOWRANK = q4_sw.HC_LOWRANK;
const NUM_LAYERS = q4_sw.NUM_LAYERS;
const GDN_NV = q4_sw.GDN_NV;
const GDN_DV = q4_sw.GDN_DV;
const GDN_KEY_DIM = q4_sw.GDN_KEY_DIM;
const GDN_VAL_DIM = q4_sw.GDN_VAL_DIM;
const GDN_CONV_DIM = q4_sw.GDN_CONV_DIM;
const ATTN_NH = q4_sw.ATTN_NH;
const ATTN_NKV = q4_sw.ATTN_NKV;
const ATTN_HD = q4_sw.ATTN_HD;
const ATTN_Q_DIM = q4_sw.ATTN_Q_DIM;
const ATTN_QG_DIM = q4_sw.ATTN_QG_DIM;
const ATTN_KV_DIM = q4_sw.ATTN_KV_DIM;
const NUM_EXPERTS = q4_sw.NUM_EXPERTS;
const TOP_K = q4_sw.TOP_K;
const MOE_INTER = q4_sw.MOE_INTER;
const SHARED_INTER = q4_sw.SHARED_INTER;
const VOCAB = q4_sw.VOCAB;
const RMS_EPS = q4_sw.RMS_EPS;
const ROPE_THETA = q4_sw.ROPE_THETA;
const MAX_MOE_TILES = q4_sw.MAX_MOE_TILES;
const MAX_CANDS = q4_sw.MAX_CANDS;

pub fn recordEmbed(self: *const Qwen4Xe, g: *replay.XeReplayGraph, tok_ids_addr: u64, out_addr: u64, S: u32, tile_count: u32) !void {
    return shared_g.recordEmbed(.compute, self, g, tok_ids_addr, out_addr, S, tile_count);
}

pub fn recordQmm8(
    self: *const Qwen4Xe,
    g: *replay.XeReplayGraph,
    lin: QuantLinear,
    x_addr: u64,
    y_addr: u64,
    extra_addr: u64,
    M: u32,
    K: u32,
    S: u32,
    out_mode: u32,
    barrier_after: replay.BarrierKind,
) !void {
    const args: q4_glsl.QmmAffine8Args = .{
        .x_addr = x_addr,
        .w_addr = lin.w,
        .s_addr = lin.s,
        .b_addr = lin.b,
        .y_addr = y_addr,
        .extra_addr = extra_addr,
        .M = M,
        .K = K,
        .group_size = lin.group_size,
        .S = S,
        .out_mode = out_mode,
        .split_k = 1,
    };
    if (S >= 16) {
        std.debug.assert(out_mode <= 4 and (K & 63) == 0);
        if (M <= 32 and out_mode <= 3) {
            try g.add(self.kernels.qmm_affine8_small_m, .{ (S + 3) / 4, (M + 3) / 4, 1 }, args, barrier_after);
        } else {
            try g.add(self.kernels.qmm_affine8_gemm_xmx, .{ (M + 63) / 64, (S + 63) / 64, 1 }, args, barrier_after);
        }
    } else if (S == 2) {
        try g.add(self.kernels.qmm_affine8_s2, .{ (M + 3) / 4, 1, 1 }, args, barrier_after);
    } else {
        try g.add(self.kernels.qmm_affine8, .{ (M + 3) / 4, S, 1 }, args, barrier_after);
    }
}

pub fn recordPleLayer1(self: *const Qwen4Xe, g: *replay.XeReplayGraph, S: u32, save_hist: bool) !void {
    return shared_g.recordPleLayer1(.compute, self, g, S, save_hist);
}

pub fn recordHcMix(self: *const Qwen4Xe, g: *replay.XeReplayGraph, hc: HcWeights, hyper_addr: u64, S: u32) !void {
    const has_inj = (hc.inject.w != 0);
    if (S <= 4) {
        try g.add(self.kernels.hc_norm_down_xmx16, .{ if (has_inj) 33 else 32, S, 1 }, q4_glsl.HcNormDownArgs{
            .hyper_addr = hyper_addr,
            .hc_norm_addr = hc.hc_norm,
            .hc_normed_addr = self.dAddr(self.sl.hc_normed),
            .down_w_addr = hc.down.w,
            .down_s_addr = hc.down.s,
            .down_b_addr = hc.down.b,
            .down_out_addr = self.dAddr(self.sl.hc_down),
            .inj_w_addr = hc.inject.w,
            .inj_s_addr = hc.inject.s,
            .inj_b_addr = hc.inject.b,
            .inj_out_addr = if (has_inj) self.dAddr(self.sl.hc_inject) else 0,
            .eps = RMS_EPS,
        }, .compute);
        const use_s2 = ((S & 1) == 0);
        const up: q4_glsl.HcFuseArgs = .{
            .a_addr = self.dAddr(self.sl.hc_down),
            .b_addr = hc.up.w,
            .c_addr = hc.up.s,
            .d_addr = hc.up.b,
            .e_addr = self.dAddr(self.sl.hc_normed),
            .f_addr = self.dAddr(self.sl.mixed),
            .dim = DIM,
            .lowrank = HC_LOWRANK,
            .eps = RMS_EPS,
            .mode = if (use_s2) 4 else 1,
        };
        if (use_s2) {
            try g.add(self.kernels.hc_up_s2_xmx16, .{ DIM / 8, S / 2, 1 }, up, .compute);
        } else {
            try g.add(self.kernels.hc_up_xmx16, .{ DIM / 8, S, 1 }, up, .compute);
        }
    } else {
        try g.add(self.kernels.hc_fuse, .{ HC_COUNT, S, 1 }, q4_glsl.HcFuseArgs{
            .a_addr = hyper_addr,
            .b_addr = hc.hc_norm,
            .c_addr = self.dAddr(self.sl.hc_normed),
            .dim = DIM,
            .lowrank = HC_LOWRANK,
            .eps = RMS_EPS,
            .mode = 0,
        }, .compute);
        try self.recordQmm8(g, hc.down, self.dAddr(self.sl.hc_normed), self.dAddr(self.sl.hc_down), 0, HC_LOWRANK, HC_DIM, S, 2, if (has_inj) .none else .compute);
        if (has_inj) try self.recordQmm8(g, hc.inject, self.dAddr(self.sl.hc_normed), self.dAddr(self.sl.hc_inject), 0, HC_COUNT, HC_DIM, S, 3, .compute);
        if (S >= 32) {
            try g.add(self.kernels.hc_up_gemm_xmx, .{ (DIM + 63) / 64, (S + 63) / 64, 1 }, q4_glsl.HcUpGemmArgs{
                .down_act_addr = self.dAddr(self.sl.hc_down),
                .up_w_addr = hc.up.w,
                .up_s_addr = hc.up.s,
                .up_b_addr = hc.up.b,
                .normed_addr = self.dAddr(self.sl.hc_normed),
                .mixed_addr = self.dAddr(self.sl.mixed),
                .dim = DIM,
                .S = S,
                .eps = RMS_EPS,
            }, .compute);
        } else {
            try g.add(self.kernels.hc_up_xmx16, .{ DIM / 8, S, 1 }, q4_glsl.HcFuseArgs{
                .a_addr = self.dAddr(self.sl.hc_down),
                .b_addr = hc.up.w,
                .c_addr = hc.up.s,
                .d_addr = hc.up.b,
                .e_addr = self.dAddr(self.sl.hc_normed),
                .f_addr = self.dAddr(self.sl.mixed),
                .dim = DIM,
                .lowrank = HC_LOWRANK,
                .eps = RMS_EPS,
                .mode = 1,
            }, .compute);
        }
    }
}

pub fn recordCastBf16ToF16(
    self: *const Qwen4Xe,
    g: *replay.XeReplayGraph,
    src_bf16_va: u64,
    dst_f16_va: u64,
    flag_va: u64,
    count: u32,
    barrier_after: replay.BarrierKind,
) !void {
    try g.add(self.kernels.bf16_f16_cast, .{ (count + 1023) / 1024, 1, 1 }, q4_abi.Bf16F16CastArgs{
        .src_addr = src_bf16_va,
        .dst_addr = dst_f16_va,
        .flag_addr = flag_va,
        .count = count,
        .mode = 0,
    }, barrier_after);
}

pub fn recordCastF16ToBf16(
    self: *const Qwen4Xe,
    g: *replay.XeReplayGraph,
    src_f16_va: u64,
    dst_bf16_va: u64,
    flag_va: u64,
    count: u32,
    barrier_after: replay.BarrierKind,
) !void {
    try g.add(self.kernels.bf16_f16_cast, .{ (count + 1023) / 1024, 1, 1 }, q4_abi.Bf16F16CastArgs{
        .src_addr = src_f16_va,
        .dst_addr = dst_bf16_va,
        .flag_addr = flag_va,
        .count = count,
        .mode = 1,
    }, barrier_after);
}

pub fn recordGdnPrefillCore(
    self: *const Qwen4Xe,
    g: *replay.XeReplayGraph,
    lw: LayerWeights,
    gc: GdnCacheEntry,
    qkv_silu_addr: u64,
    a_addr: u64,
    b_addr: u64,
    cur_st: u64,
    out_st: u64,
    S: u32,
) !void {
    try recordGdnPrefillCoreMode(self, g, lw, gc, qkv_silu_addr, a_addr, b_addr, cur_st, out_st, S, false);
}

pub fn recordGdnPrefillCoreMode(
    self: *const Qwen4Xe,
    g: *replay.XeReplayGraph,
    lw: LayerWeights,
    gc: GdnCacheEntry,
    qkv_silu_addr: u64,
    a_addr: u64,
    b_addr: u64,
    cur_st: u64,
    out_st: u64,
    S: u32,
    skip_in_proj_z: bool,
) !void {
    const cv_base: q4_glsl.GdnConvArgs = .{
        .x_addr = self.dAddr(self.sl.gdn_qkv),
        .state_addr = self.gdnAddr(gc.conv_off),
        .w_addr = lw.gdn_conv_w,
        .out_addr = qkv_silu_addr,
        .C = GDN_CONV_DIM,
        .key_dim = GDN_KEY_DIM,
        .S = S,
        .eps = RMS_EPS,
        .mode = 3,
    };
    try g.add(self.kernels.gdn_conv, .{ 64, (S + 7) / 8, 1 }, cv_base, .compute);
    var cv4 = cv_base;
    cv4.mode = 4;
    try g.add(self.kernels.gdn_conv, .{ 64, 1, 1 }, cv4, .none);
    // Xe3 XMX chunkwise WY prep uses C=32 chunks!
    try g.add(self.kernels.gdn_wy_prep_xmx, .{ (S + 31) / 32, GDN_NV, 1 }, q4_glsl.GdnWyPrepArgs{
        .qkv_addr = qkv_silu_addr,
        .a_addr = a_addr,
        .b_addr = b_addr,
        .A_log_addr = lw.gdn_A_log,
        .dt_bias_addr = lw.gdn_dt_bias,
        .wy_addr = self.dAddr(self.sl.gdn_wy),
        .S = S,
    }, if (skip_in_proj_z) .compute else .none);
    if (!skip_in_proj_z) {
        try self.recordQmm8(g, lw.in_proj_z, self.dAddr(self.sl.mixed), self.dAddr(self.sl.gdn_z), 0, GDN_VAL_DIM, DIM, S, 0, .compute);
    }
    // Zero-spill Xe3 XMX chunk pass 2: Dv/16 = 8 workgroups along x, Hv=32 along y
    try g.add(self.kernels.gdn_chunk_xmx, .{ GDN_DV / 16, GDN_NV, 1 }, q4_glsl.GdnChunkArgs{
        .qkv_addr = qkv_silu_addr,
        .wy_addr = self.dAddr(self.sl.gdn_wy),
        .state_addr = cur_st,
        .state_out_addr = out_st,
        .y_addr = self.dAddr(self.sl.gdn_y),
        .S = S,
        .flags = 3,
    }, .compute);
}

pub fn recordAttnQkRope(
    self: *const Qwen4Xe,
    g: *replay.XeReplayGraph,
    kv_base: u64,
    ac: AttnCacheEntry,
    qg_addr: u64,
    k_addr: u64,
    v_addr: u64,
    q_norm: u64,
    k_norm: u64,
    q_out_addr: u64,
    pos0: u32,
    S: u32,
    pos_addr: u64,
) !void {
    return shared_g.recordAttnQkRope(.compute, self, g, kv_base, ac, qg_addr, k_addr, v_addr, q_norm, k_norm, q_out_addr, pos0, S, pos_addr);
}

pub fn recordAttnSdpaOrFlash(
    self: *const Qwen4Xe,
    g: *replay.XeReplayGraph,
    kv_base: u64,
    ac: AttnCacheEntry,
    q_addr: u64,
    qg_addr: u64,
    out_addr: u64,
    pos0: u32,
    S: u32,
    bk: usize,
    pos_addr: u64,
) !void {
    const scale: f32 = 1.0 / @sqrt(@as(f32, ATTN_HD));
    if (S >= 5 and pos_addr == 0) {
        // Single fused zero-spill Xe3 XMX FlashAttention-2 (2 heads x 4 D-quarters -> grid.x = 8).
        // Kept for plain prefill S>=5 (25-145% faster than SDPA for S=5..15 at 1K-4K ctx),
        // while S<=4 decode/verification uses bit-exact attn_sdpa_q8 (also faster at S=3..4).
        try g.add(self.kernels.attn_flash_xmx, .{ 8, (S + 15) / 16, 1 }, q4_glsl.AttnFlashQ8Args{
            .q_addr = q_addr,
            .qg_addr = qg_addr,
            .k_cache_addr = kv_base + ac.k_off,
            .v_cache_addr = kv_base + ac.v_off,
            .k_scale_addr = kv_base + ac.ks_off,
            .v_scale_addr = kv_base + ac.vs_off,
            .out_addr = out_addr,
            .pos0 = pos0,
            .max_ctx = self.max_ctx,
            .scale = scale,
            .S = S,
        }, .compute);
        return;
    }

    const num_splits = bucketNumSplits(bk, S);
    var sdpa: q4_glsl.AttnSdpaQ8Args = .{
        .q_addr = q_addr,
        .qg_addr = qg_addr,
        .k_cache_addr = kv_base + ac.k_off,
        .v_cache_addr = kv_base + ac.v_off,
        .k_scale_addr = kv_base + ac.ks_off,
        .v_scale_addr = kv_base + ac.vs_off,
        .out_addr = out_addr,
        .split_addr = self.dAddr(self.sl.attn_split),
        .pos0 = pos0,
        .max_ctx = self.max_ctx,
        .scale = scale,
        .num_splits = num_splits,
        .phase = if (num_splits > 1) 1 else 0,
        .s_total = S,
        .pos_addr = pos_addr,
    };
    if (num_splits > 1) {
        try g.add(self.kernels.attn_sdpa_q8, .{ ATTN_NKV, S, num_splits }, sdpa, .compute);
        sdpa.phase = 2;
    }
    try g.add(self.kernels.attn_sdpa_q8, .{ ATTN_NH, S, 1 }, sdpa, .compute);
}

/// Record Attention/GDN + MLP HC mix + router + (if `prime_a_va != 0`, skips `sh_gate_up` &
/// `sh_down` and casts `sl.mixed -> prime_a_va` FP16 directly on GPU for zero-CPU-touch NPU 5!).
/// For Full-Attn layers with `S >= 16` and `pos_ctrl_addr == 0`, writes the exact `push_bo` byte
/// offsets of `attn_qk_rope_q8.pos0` and `attn_flash_xmx.pos0` into `pos0_patch_out` for graph reuse.
pub fn recordLayerPreRoutedNpu(
    self: *const Qwen4Xe,
    g: *replay.XeReplayGraph,
    lw: LayerWeights,
    hyper_addr: u64,
    S: u32,
    pos0: u32,
    bk: usize,
    gdn_bank: u1,
    prime_a_va: u64,
    sat_flag_va: u64,
    pos0_patch_out: ?*[2]u32,
) !void {
    if (lw.has_ple) try self.recordPleLayer1(g, S, false);
    try self.recordHcMix(g, lw.attn_hc, hyper_addr, S);

    if (!lw.is_full_attn) {
        const gc = self.gdn_caches[lw.gdn_slot];
        const qkv_silu_addr = self.dAddr(self.sl.gdn_qkv_silu);
        const a_addr = self.dAddr(self.sl.gdn_a);
        const b_addr = self.dAddr(self.sl.gdn_b);
        const cur_st = self.gdnStateAddr(gc, gdn_bank);
        try self.recordQmm8(g, lw.in_proj_qkv, self.dAddr(self.sl.mixed), self.dAddr(self.sl.gdn_qkv), 0, GDN_CONV_DIM, DIM, S, 0, .none);
        try self.recordQmm8(g, lw.in_proj_a, self.dAddr(self.sl.mixed), a_addr, 0, GDN_NV, DIM, S, 0, .none);
        try self.recordQmm8(g, lw.in_proj_b, self.dAddr(self.sl.mixed), b_addr, 0, GDN_NV, DIM, S, 0, .compute);
        try self.recordGdnPrefillCore(g, lw, gc, qkv_silu_addr, a_addr, b_addr, cur_st, cur_st, S);
        try g.add(self.kernels.rmsnorm_gated, .{ GDN_NV, S, 1 }, q4_glsl.RmsNormGatedArgs{
            .x_addr = self.dAddr(self.sl.gdn_y),
            .z_addr = self.dAddr(self.sl.gdn_z),
            .w_addr = lw.gdn_norm_w,
            .out_addr = self.dAddr(self.sl.gdn_norm_out),
            .eps = RMS_EPS,
        }, .compute);
        try self.recordQmm8(g, lw.out_proj_gdn, self.dAddr(self.sl.gdn_norm_out), hyper_addr, self.dAddr(self.sl.hc_inject), DIM, GDN_VAL_DIM, S, 4, .compute);
    } else {
        const ac = self.attn_caches[lw.attn_slot];
        try self.recordQmm8(g, lw.q_proj, self.dAddr(self.sl.mixed), self.dAddr(self.sl.attn_qg), 0, ATTN_QG_DIM, DIM, S, 0, .none);
        try self.recordQmm8(g, lw.k_proj, self.dAddr(self.sl.mixed), self.dAddr(self.sl.attn_k), 0, ATTN_KV_DIM, DIM, S, 0, .none);
        try self.recordQmm8(g, lw.v_proj, self.dAddr(self.sl.mixed), self.dAddr(self.sl.attn_v), 0, ATTN_KV_DIM, DIM, S, 0, .compute);
        const rope_off = try g.addTracked(self.kernels.attn_qk_rope_q8, .{ 20, S, 1 }, q4_glsl.AttnQkRopeQ8Args{
            .qg_in_addr = self.dAddr(self.sl.attn_qg),
            .k_in_addr = self.dAddr(self.sl.attn_k),
            .v_in_addr = self.dAddr(self.sl.attn_v),
            .q_norm_addr = lw.q_norm,
            .k_norm_addr = lw.k_norm,
            .q_out_addr = self.dAddr(self.sl.attn_q),
            .k_cache_addr = self.attn_kv_buf.gpu_va + ac.k_off,
            .v_cache_addr = self.attn_kv_buf.gpu_va + ac.v_off,
            .k_scale_addr = self.attn_kv_buf.gpu_va + ac.ks_off,
            .v_scale_addr = self.attn_kv_buf.gpu_va + ac.vs_off,
            .pos0 = pos0,
            .max_ctx = self.max_ctx,
            .rope_theta = ROPE_THETA,
            .eps = RMS_EPS,
            .pos_addr = 0,
        }, .compute);
        const scale: f32 = 1.0 / @sqrt(@as(f32, ATTN_HD));
        const flash_off = try g.addTracked(self.kernels.attn_flash_xmx, .{ 8, (S + 15) / 16, 1 }, q4_glsl.AttnFlashQ8Args{
            .q_addr = self.dAddr(self.sl.attn_q),
            .qg_addr = self.dAddr(self.sl.attn_qg),
            .k_cache_addr = self.attn_kv_buf.gpu_va + ac.k_off,
            .v_cache_addr = self.attn_kv_buf.gpu_va + ac.v_off,
            .k_scale_addr = self.attn_kv_buf.gpu_va + ac.ks_off,
            .v_scale_addr = self.attn_kv_buf.gpu_va + ac.vs_off,
            .out_addr = self.dAddr(self.sl.attn_out),
            .pos0 = pos0,
            .max_ctx = self.max_ctx,
            .scale = scale,
            .S = S,
        }, .compute);
        if (pos0_patch_out) |out| {
            out[0] = rope_off + @offsetOf(q4_glsl.AttnQkRopeQ8Args, "pos0");
            out[1] = flash_off + @offsetOf(q4_glsl.AttnFlashQ8Args, "pos0");
        }
        _ = bk;
        try self.recordQmm8(g, lw.o_proj, self.dAddr(self.sl.attn_out), hyper_addr, self.dAddr(self.sl.hc_inject), DIM, ATTN_Q_DIM, S, 4, .compute);
    }

    try recordMlpPreRoutedNpu(self, g, lw, hyper_addr, S, prime_a_va, sat_flag_va);
}

/// MLP HC mix + router + `sh_expert_gate` + cast `sl.mixed -> prime_a_va` (skips `sh_gate_up` & `sh_down`!).
pub fn recordMlpPreRoutedNpu(
    self: *const Qwen4Xe,
    g: *replay.XeReplayGraph,
    lw: LayerWeights,
    hyper_addr: u64,
    S: u32,
    prime_a_va: u64,
    sat_flag_va: u64,
) !void {
    try self.recordHcMix(g, lw.mlp_hc, hyper_addr, S);
    try g.add(self.kernels.moe_router_gemm_xmx, .{ NUM_EXPERTS / 32, (S + 63) / 64, 1 }, q4_glsl.MoeRouterGemmArgs{
        .x_addr = self.dAddr(self.sl.mixed),
        .w_addr = lw.router_w,
        .out_addr = self.dAddr(self.sl.router_logits),
        .dim = DIM,
        .num_experts = NUM_EXPERTS,
        .S = S,
    }, .none);
    try self.recordQmm8(g, lw.sh_expert_gate, self.dAddr(self.sl.mixed), self.dAddr(self.sl.sh_egate), 0, 1, DIM, S, 0, .none);
    try recordCastBf16ToF16(self, g, self.dAddr(self.sl.mixed), prime_a_va, sat_flag_va, S * DIM, .compute);
    try g.add(self.kernels.moe_router, .{ (S + 3) / 4, 1, 1 }, q4_glsl.MoeRouterArgs{
        .x_addr = self.dAddr(self.sl.router_logits),
        .w_addr = 0,
        .idx_out_addr = self.dAddr(self.sl.top8_idx),
        .w_out_addr = self.dAddr(self.sl.top8_w),
        .dim = S,
        .num_experts = NUM_EXPERTS,
        .top_k = TOP_K,
        .phase = 1,
    }, .compute);
}

/// GDN Part 1 (when NPU 5 runs `in_proj_z`): PLE (if layer 1) + `attn_hc` + cast `sl.mixed -> prime_a_va`.
pub fn recordGdnPreZ(
    self: *const Qwen4Xe,
    g: *replay.XeReplayGraph,
    lw: LayerWeights,
    hyper_addr: u64,
    S: u32,
    prime_a_va: u64,
    sat_flag_va: u64,
) !void {
    if (lw.has_ple) try self.recordPleLayer1(g, S, false);
    try self.recordHcMix(g, lw.attn_hc, hyper_addr, S);
    try recordCastBf16ToF16(self, g, self.dAddr(self.sl.mixed), prime_a_va, sat_flag_va, S * DIM, .compute);
}

/// GDN Part 2 (overlaps 100% concurrently with NPU 5 `in_proj_z`!): `in_proj_qkv + a + b + conv + WY + chunk`.
pub fn recordGdnCoreWithoutZ(
    self: *const Qwen4Xe,
    g: *replay.XeReplayGraph,
    lw: LayerWeights,
    S: u32,
    gdn_bank: u1,
) !void {
    const gc = self.gdn_caches[lw.gdn_slot];
    const cur_st = self.gdnStateAddr(gc, gdn_bank);
    try self.recordQmm8(g, lw.in_proj_qkv, self.dAddr(self.sl.mixed), self.dAddr(self.sl.gdn_qkv), 0, GDN_CONV_DIM, DIM, S, 0, .none);
    try self.recordQmm8(g, lw.in_proj_a, self.dAddr(self.sl.mixed), self.dAddr(self.sl.gdn_a), 0, GDN_NV, DIM, S, 0, .none);
    try self.recordQmm8(g, lw.in_proj_b, self.dAddr(self.sl.mixed), self.dAddr(self.sl.gdn_b), 0, GDN_NV, DIM, S, 0, .compute);
    try recordGdnPrefillCoreMode(self, g, lw, gc, self.dAddr(self.sl.gdn_qkv_silu), self.dAddr(self.sl.gdn_a), self.dAddr(self.sl.gdn_b), cur_st, cur_st, S, true);
}

/// Cast NPU 5 `sh_full` output (`prime_c_va` FP16 -> `sl.sh_out` BF16) + `moe_down_combine` -> `hyper_addr`.
pub fn recordCastShOutAndCombine(
    self: *const Qwen4Xe,
    g: *replay.XeReplayGraph,
    hyper_addr: u64,
    prime_c_va: u64,
    sat_flag_va: u64,
    S: u32,
) !void {
    try recordCastF16ToBf16(self, g, prime_c_va, self.dAddr(self.sl.sh_out), sat_flag_va, S * DIM, .compute);
    try g.add(self.kernels.moe_down_combine, .{ DIM / 128, S, 1 }, q4_glsl.MoeDownCombineArgs{
        .mid_addr = self.dAddr(self.sl.moe_down_tmp),
        .w_addr = self.dAddr(self.sl.sh_out),
        .s_addr = self.dAddr(self.sl.sh_egate),
        .b_addr = self.dAddr(self.sl.hc_inject),
        .idx_addr = self.dAddr(self.sl.top8_w),
        .out_addr = hyper_addr,
        .M = DIM,
        .K = MOE_INTER,
        .top_k = TOP_K,
        .group_size = 64,
        .phase = 1,
    }, .compute);
}

/// Record the attention/GDN sub-block + MLP HC mix + router + shared expert up to `top8_idx` & `sh_out`.
pub fn recordLayerPreRouted(
    self: *const Qwen4Xe,
    g: *replay.XeReplayGraph,
    lw: LayerWeights,
    hyper_addr: u64,
    S: u32,
    pos0: u32,
    bk: usize,
    gdn_bank: u1,
    spec_verify_mtp: bool,
    pos_ctrl_addr: u64,
) !void {
    const alt_bank: u1 = gdn_bank ^ 1;
    if (lw.has_ple) try self.recordPleLayer1(g, S, spec_verify_mtp);
    try self.recordHcMix(g, lw.attn_hc, hyper_addr, S);

    if (!lw.is_full_attn) {
        const gc = self.gdn_caches[lw.gdn_slot];
        const qkv_silu_addr = if (spec_verify_mtp) self.gdnAddr(gc.spec_qkv_off) else self.dAddr(self.sl.gdn_qkv_silu);
        const a_addr = if (spec_verify_mtp) self.gdnAddr(gc.spec_a_off) else self.dAddr(self.sl.gdn_a);
        const b_addr = if (spec_verify_mtp) self.gdnAddr(gc.spec_b_off) else self.dAddr(self.sl.gdn_b);
        const cur_st = self.gdnStateAddr(gc, gdn_bank);
        const out_st = if (spec_verify_mtp) self.gdnStateAddr(gc, alt_bank) else cur_st;

        if (S >= 16) {
            try self.recordQmm8(g, lw.in_proj_qkv, self.dAddr(self.sl.mixed), self.dAddr(self.sl.gdn_qkv), 0, GDN_CONV_DIM, DIM, S, 0, .none);
            try self.recordQmm8(g, lw.in_proj_a, self.dAddr(self.sl.mixed), a_addr, 0, GDN_NV, DIM, S, 0, .none);
            try self.recordQmm8(g, lw.in_proj_b, self.dAddr(self.sl.mixed), b_addr, 0, GDN_NV, DIM, S, 0, .compute);
            try self.recordGdnPrefillCore(g, lw, gc, qkv_silu_addr, a_addr, b_addr, cur_st, out_st, S);
            try g.add(self.kernels.rmsnorm_gated, .{ GDN_NV, S, 1 }, q4_glsl.RmsNormGatedArgs{
                .x_addr = self.dAddr(self.sl.gdn_y),
                .z_addr = self.dAddr(self.sl.gdn_z),
                .w_addr = lw.gdn_norm_w,
                .out_addr = self.dAddr(self.sl.gdn_norm_out),
                .eps = RMS_EPS,
            }, .compute);
        } else {
            try self.recordQmm8(g, lw.in_proj_qkv, self.dAddr(self.sl.mixed), self.dAddr(self.sl.gdn_qkv), 0, GDN_CONV_DIM, DIM, S, 0, .none);
            try self.recordQmm8(g, lw.in_proj_z, self.dAddr(self.sl.mixed), self.dAddr(self.sl.gdn_z), 0, GDN_VAL_DIM, DIM, S, 0, .none);
            try self.recordQmm8(g, lw.in_proj_a, self.dAddr(self.sl.mixed), a_addr, 0, GDN_NV, DIM, S, 0, .none);
            try self.recordQmm8(g, lw.in_proj_b, self.dAddr(self.sl.mixed), b_addr, 0, GDN_NV, DIM, S, 0, .compute);
            try g.add(self.kernels.gdn_conv, .{ 64, 1, 1 }, q4_glsl.GdnConvArgs{
                .x_addr = self.dAddr(self.sl.gdn_qkv),
                .state_addr = self.gdnAddr(gc.conv_off),
                .w_addr = lw.gdn_conv_w,
                .out_addr = qkv_silu_addr,
                .hist_addr = if (spec_verify_mtp) self.gdnAddr(gc.hist_off) else 0,
                .C = GDN_CONV_DIM,
                .key_dim = GDN_KEY_DIM,
                .S = S,
                .eps = RMS_EPS,
                .mode = 2,
            }, .compute);
            try g.add(self.kernels.gdn_delta, .{ GDN_DV / 16, GDN_NV, 1 }, q4_glsl.GdnDeltaArgs{
                .qkv_addr = qkv_silu_addr,
                .a_addr = a_addr,
                .b_addr = b_addr,
                .A_log_addr = lw.gdn_A_log,
                .dt_bias_addr = lw.gdn_dt_bias,
                .state_addr = cur_st,
                .state_out_addr = out_st,
                .y_addr = self.dAddr(self.sl.gdn_y),
                .z_addr = self.dAddr(self.sl.gdn_z),
                .norm_w_addr = lw.gdn_norm_w,
                .norm_out_addr = self.dAddr(self.sl.gdn_norm_out),
                .sync_addr = self.dAddr(self.sl.gdn_sync),
                .S = S,
                .flags = 7,
                .eps = RMS_EPS,
            }, .compute);
        }
        try self.recordQmm8(g, lw.out_proj_gdn, self.dAddr(self.sl.gdn_norm_out), hyper_addr, self.dAddr(self.sl.hc_inject), DIM, GDN_VAL_DIM, S, 4, .compute);
    } else {
        const ac = self.attn_caches[lw.attn_slot];
        try self.recordQmm8(g, lw.q_proj, self.dAddr(self.sl.mixed), self.dAddr(self.sl.attn_qg), 0, ATTN_QG_DIM, DIM, S, 0, .none);
        try self.recordQmm8(g, lw.k_proj, self.dAddr(self.sl.mixed), self.dAddr(self.sl.attn_k), 0, ATTN_KV_DIM, DIM, S, 0, .none);
        try self.recordQmm8(g, lw.v_proj, self.dAddr(self.sl.mixed), self.dAddr(self.sl.attn_v), 0, ATTN_KV_DIM, DIM, S, 0, .compute);
        try self.recordAttnQkRope(g, self.attn_kv_buf.gpu_va, ac, self.dAddr(self.sl.attn_qg), self.dAddr(self.sl.attn_k), self.dAddr(self.sl.attn_v), lw.q_norm, lw.k_norm, self.dAddr(self.sl.attn_q), pos0, S, pos_ctrl_addr);
        try self.recordAttnSdpaOrFlash(g, self.attn_kv_buf.gpu_va, ac, self.dAddr(self.sl.attn_q), self.dAddr(self.sl.attn_qg), self.dAddr(self.sl.attn_out), pos0, S, bk, pos_ctrl_addr);
        try self.recordQmm8(g, lw.o_proj, self.dAddr(self.sl.attn_out), hyper_addr, self.dAddr(self.sl.hc_inject), DIM, ATTN_Q_DIM, S, 4, .compute);
    }

    // MLP hyper-connection mix + router + shared expert
    try self.recordHcMix(g, lw.mlp_hc, hyper_addr, S);
    if (S >= 16) {
        try g.add(self.kernels.moe_router_gemm_xmx, .{ NUM_EXPERTS / 32, (S + 63) / 64, 1 }, q4_glsl.MoeRouterGemmArgs{
            .x_addr = self.dAddr(self.sl.mixed),
            .w_addr = lw.router_w,
            .out_addr = self.dAddr(self.sl.router_logits),
            .dim = DIM,
            .num_experts = NUM_EXPERTS,
            .S = S,
        }, .none);
    } else {
        try g.add(self.kernels.moe_router, .{ NUM_EXPERTS / 4, if (S == 2) 1 else S, 1 }, q4_glsl.MoeRouterArgs{
            .x_addr = self.dAddr(self.sl.mixed),
            .w_addr = lw.router_w,
            .idx_out_addr = self.dAddr(self.sl.router_logits),
            .dim = DIM,
            .num_experts = NUM_EXPERTS,
            .top_k = TOP_K,
            .phase = if (S == 2) 2 else 0,
        }, .none);
    }

    const sh_gu: q4_glsl.ShGateUpArgs = .{
        .x_addr = self.dAddr(self.sl.mixed),
        .gw_addr = lw.sh_gate.w,
        .gs_addr = lw.sh_gate.s,
        .gb_addr = lw.sh_gate.b,
        .uw_addr = lw.sh_up.w,
        .us_addr = lw.sh_up.s,
        .ub_addr = lw.sh_up.b,
        .out_addr = self.dAddr(self.sl.sh_mid),
        .H = SHARED_INTER,
        .K = DIM,
    };
    if ((S & 1) == 0 and S >= 4) {
        try g.add(self.kernels.sh_gate_up_s2, .{ SHARED_INTER / 4, S / 2, 1 }, sh_gu, .none);
    } else {
        try g.add(self.kernels.sh_gate_up, .{ SHARED_INTER / 4, S, 1 }, sh_gu, .none);
    }
    try self.recordQmm8(g, lw.sh_expert_gate, self.dAddr(self.sl.mixed), self.dAddr(self.sl.sh_egate), 0, 1, DIM, S, 0, .compute);

    try g.add(self.kernels.moe_router, .{ (S + 3) / 4, 1, 1 }, q4_glsl.MoeRouterArgs{
        .x_addr = self.dAddr(self.sl.router_logits),
        .w_addr = 0,
        .idx_out_addr = self.dAddr(self.sl.top8_idx),
        .w_out_addr = self.dAddr(self.sl.top8_w),
        .dim = S,
        .num_experts = NUM_EXPERTS,
        .top_k = TOP_K,
        .phase = 1,
    }, .none);
    try self.recordQmm8(g, lw.sh_down, self.dAddr(self.sl.sh_mid), self.dAddr(self.sl.sh_out), 0, DIM, SHARED_INTER, S, 0, .compute);
}

/// First half of S>=16 routed MoE (`moe_group_xmx` -> `moe_gate_up_gemm_xmx` -> `moe_down_gemm_xmx` -> `sl.moe_down_tmp`).
/// Does NOT depend on `sh_out`, so it runs 100% concurrently with async NPU 5 `sh_gate+sh_up`!
pub fn recordRoutedMoeGemmOnly(
    self: *const Qwen4Xe,
    g: *replay.XeReplayGraph,
    lw: LayerWeights,
    idx_addr: u64,
    S: u32,
) !void {
    std.debug.assert(S >= 16);
    const max_tiles: u32 = @min(MAX_MOE_TILES, @min(S * TOP_K, NUM_EXPERTS + (S * TOP_K) / 32));
    try g.add(self.kernels.moe_group_xmx, .{ 1, 1, 1 }, q4_glsl.MoeGroupArgs{
        .idx_addr = idx_addr,
        .tile_expert_addr = self.dAddr(self.sl.tile_expert),
        .tile_count_addr = self.dAddr(self.sl.tile_count),
        .tile_sk_addr = self.dAddr(self.sl.tile_sk),
        .num_tiles_addr = self.dAddr(self.sl.num_tiles),
        .total_pairs = S * TOP_K,
        .max_tiles = max_tiles,
    }, .compute);
    try g.add(self.kernels.moe_gate_up_gemm_xmx, .{ MOE_INTER / 64, max_tiles, 1 }, q4_abi.MoeGateUpGemmXmxArgs{
        .x_addr = self.dAddr(self.sl.mixed),
        .gw_addr = lw.exp_gate.w,
        .gs_addr = lw.exp_gate.s,
        .gb_addr = lw.exp_gate.b,
        .uw_addr = lw.exp_up.w,
        .us_addr = lw.exp_up.s,
        .ub_addr = lw.exp_up.b,
        .tile_expert_addr = self.dAddr(self.sl.tile_expert),
        .tile_count_addr = self.dAddr(self.sl.tile_count),
        .tile_sk_addr = self.dAddr(self.sl.tile_sk),
        .num_tiles_addr = self.dAddr(self.sl.num_tiles),
        .out_addr = self.dAddr(self.sl.moe_mid),
        .H = MOE_INTER,
        .K = DIM,
    }, .compute);
    try g.add(self.kernels.moe_down_gemm_xmx, .{ DIM / 128, max_tiles, 1 }, q4_abi.MoeDownGemmXmxArgs{
        .mid_addr = self.dAddr(self.sl.moe_mid),
        .w_addr = lw.exp_down.w,
        .s_addr = lw.exp_down.s,
        .b_addr = lw.exp_down.b,
        .tile_expert_addr = self.dAddr(self.sl.tile_expert),
        .tile_count_addr = self.dAddr(self.sl.tile_count),
        .tile_sk_addr = self.dAddr(self.sl.tile_sk),
        .num_tiles_addr = self.dAddr(self.sl.num_tiles),
        .out_addr = self.dAddr(self.sl.moe_down_tmp),
        .M = DIM,
        .K = MOE_INTER,
    }, .compute);
}

/// Second half after overlapped NPU 5 finishes `sh_mid`: runs `sh_down` + `moe_down_combine` -> `hyper_addr`.
pub fn recordShDownAndCombineOnly(
    self: *const Qwen4Xe,
    g: *replay.XeReplayGraph,
    lw: LayerWeights,
    hyper_addr: u64,
    sh_mid_addr: u64,
    S: u32,
) !void {
    try self.recordQmm8(g, lw.sh_down, sh_mid_addr, self.dAddr(self.sl.sh_out), 0, DIM, SHARED_INTER, S, 0, .compute);
    try g.add(self.kernels.moe_down_combine, .{ DIM / 128, S, 1 }, q4_glsl.MoeDownCombineArgs{
        .mid_addr = self.dAddr(self.sl.moe_down_tmp),
        .w_addr = self.dAddr(self.sl.sh_out),
        .s_addr = self.dAddr(self.sl.sh_egate),
        .b_addr = self.dAddr(self.sl.hc_inject),
        .idx_addr = self.dAddr(self.sl.top8_w),
        .out_addr = hyper_addr,
        .M = DIM,
        .K = MOE_INTER,
        .top_k = TOP_K,
        .group_size = 64,
        .phase = 1,
    }, .compute);
}

/// Record routed MoE execution (`idx_addr` is `top8_idx` for hot layers or `staged_idx` for cold layers).
pub fn recordRoutedMoe(
    self: *const Qwen4Xe,
    g: *replay.XeReplayGraph,
    lw: LayerWeights,
    hyper_addr: u64,
    idx_addr: u64,
    S: u32,
) !void {
    if (S >= 16) {
        // q4_moe_group_xmx uses 32-slot tiles!
        const max_tiles: u32 = @min(MAX_MOE_TILES, @min(S * TOP_K, NUM_EXPERTS + (S * TOP_K) / 32));
        try g.add(self.kernels.moe_group_xmx, .{ 1, 1, 1 }, q4_glsl.MoeGroupArgs{
            .idx_addr = idx_addr,
            .tile_expert_addr = self.dAddr(self.sl.tile_expert),
            .tile_count_addr = self.dAddr(self.sl.tile_count),
            .tile_sk_addr = self.dAddr(self.sl.tile_sk),
            .num_tiles_addr = self.dAddr(self.sl.num_tiles),
            .total_pairs = S * TOP_K,
            .max_tiles = max_tiles,
        }, .compute);
        try g.add(self.kernels.moe_gate_up_gemm_xmx, .{ MOE_INTER / 64, max_tiles, 1 }, q4_abi.MoeGateUpGemmXmxArgs{
            .x_addr = self.dAddr(self.sl.mixed),
            .gw_addr = lw.exp_gate.w,
            .gs_addr = lw.exp_gate.s,
            .gb_addr = lw.exp_gate.b,
            .uw_addr = lw.exp_up.w,
            .us_addr = lw.exp_up.s,
            .ub_addr = lw.exp_up.b,
            .tile_expert_addr = self.dAddr(self.sl.tile_expert),
            .tile_count_addr = self.dAddr(self.sl.tile_count),
            .tile_sk_addr = self.dAddr(self.sl.tile_sk),
            .num_tiles_addr = self.dAddr(self.sl.num_tiles),
            .out_addr = self.dAddr(self.sl.moe_mid),
            .H = MOE_INTER,
            .K = DIM,
        }, .compute);
        try g.add(self.kernels.moe_down_gemm_xmx, .{ DIM / 128, max_tiles, 1 }, q4_abi.MoeDownGemmXmxArgs{
            .mid_addr = self.dAddr(self.sl.moe_mid),
            .w_addr = lw.exp_down.w,
            .s_addr = lw.exp_down.s,
            .b_addr = lw.exp_down.b,
            .tile_expert_addr = self.dAddr(self.sl.tile_expert),
            .tile_count_addr = self.dAddr(self.sl.tile_count),
            .tile_sk_addr = self.dAddr(self.sl.tile_sk),
            .num_tiles_addr = self.dAddr(self.sl.num_tiles),
            .out_addr = self.dAddr(self.sl.moe_down_tmp),
            .M = DIM,
            .K = MOE_INTER,
        }, .compute);
        try g.add(self.kernels.moe_down_combine, .{ DIM / 128, S, 1 }, q4_glsl.MoeDownCombineArgs{
            .mid_addr = self.dAddr(self.sl.moe_down_tmp),
            .w_addr = self.dAddr(self.sl.sh_out),
            .s_addr = self.dAddr(self.sl.sh_egate),
            .b_addr = self.dAddr(self.sl.hc_inject),
            .idx_addr = self.dAddr(self.sl.top8_w),
            .out_addr = hyper_addr,
            .M = DIM,
            .K = MOE_INTER,
            .top_k = TOP_K,
            .group_size = 64,
            .phase = 1,
        }, .compute);
    } else {
        if (S >= 2 and S <= 7) {
            try g.add(self.kernels.moe_gate_up_s2_xmx16, .{ MOE_INTER / 8, S * TOP_K, 1 }, q4_abi.MoeGateUpS2Xmx16Args{
                .x_addr = self.dAddr(self.sl.mixed),
                .gw_addr = lw.exp_gate.w,
                .gs_addr = lw.exp_gate.s,
                .gb_addr = lw.exp_gate.b,
                .uw_addr = lw.exp_up.w,
                .us_addr = lw.exp_up.s,
                .ub_addr = lw.exp_up.b,
                .idx_addr = idx_addr,
                .out_addr = self.dAddr(self.sl.moe_mid),
                .H = MOE_INTER,
                .K = DIM,
                .top_k = TOP_K,
                .group_size = 64,
            }, .compute);
        } else {
            try g.add(self.kernels.moe_gate_up_xmx16, .{ MOE_INTER / 8, TOP_K, S }, q4_glsl.MoeGateUpArgs{
                .x_addr = self.dAddr(self.sl.mixed),
                .gw_addr = lw.exp_gate.w,
                .gs_addr = lw.exp_gate.s,
                .gb_addr = lw.exp_gate.b,
                .uw_addr = lw.exp_up.w,
                .us_addr = lw.exp_up.s,
                .ub_addr = lw.exp_up.b,
                .idx_addr = idx_addr,
                .out_addr = self.dAddr(self.sl.moe_mid),
                .H = MOE_INTER,
                .K = DIM,
                .top_k = TOP_K,
                .group_size = 64,
            }, .compute);
        }
        try g.add(self.kernels.moe_down_fused_xmx16, .{ DIM / 8, S, 1 }, q4_glsl.MoeDownFusedArgs{
            .mid_addr = self.dAddr(self.sl.moe_mid),
            .w_addr = lw.exp_down.w,
            .s_addr = lw.exp_down.s,
            .b_addr = lw.exp_down.b,
            .idx_addr = idx_addr,
            .rw_addr = self.dAddr(self.sl.top8_w),
            .sh_out_addr = self.dAddr(self.sl.sh_out),
            .sh_egate_addr = self.dAddr(self.sl.sh_egate),
            .hc_inject_addr = self.dAddr(self.sl.hc_inject),
            .hyper_addr = hyper_addr,
            .M = DIM,
            .K = MOE_INTER,
        }, .compute);
    }
}

pub fn recordMtpStep(
    self: *const Qwen4Xe,
    g: *replay.XeReplayGraph,
    mtp: MtpWeights,
    tok_ids_addr: u64,
    hidden_in_addr: u64,
    S: u32,
    pos0: u32,
    bk: usize,
    out_tok_addr: u64,
    compute_logits: bool,
    pos_addr_qk: u64,
    pos_addr_sdpa: u64,
) !void {
    try self.recordEmbed(g, tok_ids_addr, self.dAddr(self.sl.ple_emb), S, 1);
    try g.add(self.kernels.mtp_prep, .{ S, 1, 1 }, q4_glsl.MtpPrepArgs{ .a_addr = self.dAddr(self.sl.ple_emb), .b_addr = mtp.pre_fc_norm_embedding, .c_addr = self.dAddr(self.sl.ple_val), .dim = DIM, .eps = RMS_EPS, .mode = 0 }, .none);
    try g.add(self.kernels.mtp_prep, .{ S, 1, 1 }, q4_glsl.MtpPrepArgs{ .a_addr = hidden_in_addr, .b_addr = mtp.pre_fc_norm_hidden, .c_addr = self.dAddr(self.sl.hc_normed), .dim = HC_DIM, .eps = RMS_EPS, .mode = 0 }, .compute);
    try self.recordQmm8(g, mtp.fc_embedding, self.dAddr(self.sl.ple_val), self.dAddr(self.sl.block_out), 0, DIM, DIM, S, 0, .none);
    if (S <= 4) {
        // Keep S<=4 (including k=4 -> 16-row) MTP fc_hidden on exact scalar qmm_affine8 so
        // full S=4 commits match 2x S=2 MTP KV, scales, and drafts bit-for-bit (never BF16 XMX).
        try g.add(self.kernels.qmm_affine8, .{ (DIM + 3) / 4, S * HC_COUNT, 1 }, q4_glsl.QmmAffine8Args{
            .x_addr = self.dAddr(self.sl.hc_normed),
            .w_addr = mtp.fc_hidden.w,
            .s_addr = mtp.fc_hidden.s,
            .b_addr = mtp.fc_hidden.b,
            .y_addr = self.dAddr(self.sl.ple_key),
            .extra_addr = 0,
            .M = DIM,
            .K = DIM,
            .group_size = mtp.fc_hidden.group_size,
            .S = S * HC_COUNT,
            .out_mode = 0,
            .split_k = 1,
        }, .compute);
    } else {
        try self.recordQmm8(g, mtp.fc_hidden, self.dAddr(self.sl.hc_normed), self.dAddr(self.sl.ple_key), 0, DIM, DIM, S * HC_COUNT, 0, .compute);
    }
    try g.add(self.kernels.mtp_prep, .{ DIM / 256, S, 1 }, q4_glsl.MtpPrepArgs{ .a_addr = self.dAddr(self.sl.ple_key), .b_addr = self.dAddr(self.sl.block_out), .c_addr = self.dAddr(self.sl.hyper), .dim = DIM, .eps = RMS_EPS, .mode = 1 }, .compute);

    const lw = mtp.layer;
    const kv_base = self.mtp_kv_buf.?.gpu_va;
    try self.recordHcMix(g, lw.attn_hc, self.dAddr(self.sl.hyper), S);
    if (compute_logits) try self.recordQmm8(g, lw.q_proj, self.dAddr(self.sl.mixed), self.dAddr(self.sl.attn_qg), 0, ATTN_QG_DIM, DIM, S, 0, .none);
    try self.recordQmm8(g, lw.k_proj, self.dAddr(self.sl.mixed), self.dAddr(self.sl.attn_k), 0, ATTN_KV_DIM, DIM, S, 0, .none);
    try self.recordQmm8(g, lw.v_proj, self.dAddr(self.sl.mixed), self.dAddr(self.sl.attn_v), 0, ATTN_KV_DIM, DIM, S, 0, .compute);
    try self.recordAttnQkRope(g, kv_base, self.mtp_kv_cache, self.dAddr(self.sl.attn_qg), self.dAddr(self.sl.attn_k), self.dAddr(self.sl.attn_v), lw.q_norm, lw.k_norm, if (compute_logits) self.dAddr(self.sl.attn_q) else 0, pos0, S, pos_addr_qk);
    if (!compute_logits) return;

    const last_s: u64 = @as(u64, S - 1);
    const last_h_addr = self.dAddr(self.sl.hyper) + last_s * HC_DIM * 2;
    try self.recordAttnSdpaOrFlash(g, kv_base, self.mtp_kv_cache, self.dAddr(self.sl.attn_q) + last_s * ATTN_Q_DIM * 2, self.dAddr(self.sl.attn_qg) + last_s * ATTN_QG_DIM * 2, self.dAddr(self.sl.attn_out), pos0 + (S - 1), 1, bk, pos_addr_sdpa);
    try self.recordQmm8(g, lw.o_proj, self.dAddr(self.sl.attn_out), last_h_addr, self.dAddr(self.sl.hc_inject) + last_s * HC_COUNT * 4, DIM, ATTN_Q_DIM, 1, 4, .compute);
    try self.recordHcMix(g, lw.mlp_hc, last_h_addr, 1);
    // MTP layer's router + shared + routed MoE (MTP layer is always hot in UMA!)
    try g.add(self.kernels.moe_router, .{ NUM_EXPERTS / 4, 1, 1 }, q4_glsl.MoeRouterArgs{
        .x_addr = self.dAddr(self.sl.mixed),
        .w_addr = lw.router_w,
        .idx_out_addr = self.dAddr(self.sl.router_logits),
        .dim = DIM,
        .num_experts = NUM_EXPERTS,
        .top_k = TOP_K,
        .phase = 0,
    }, .none);
    try g.add(self.kernels.sh_gate_up, .{ SHARED_INTER / 4, 1, 1 }, q4_glsl.ShGateUpArgs{
        .x_addr = self.dAddr(self.sl.mixed),
        .gw_addr = lw.sh_gate.w,
        .gs_addr = lw.sh_gate.s,
        .gb_addr = lw.sh_gate.b,
        .uw_addr = lw.sh_up.w,
        .us_addr = lw.sh_up.s,
        .ub_addr = lw.sh_up.b,
        .out_addr = self.dAddr(self.sl.sh_mid),
        .H = SHARED_INTER,
        .K = DIM,
    }, .none);
    try self.recordQmm8(g, lw.sh_expert_gate, self.dAddr(self.sl.mixed), self.dAddr(self.sl.sh_egate), 0, 1, DIM, 1, 0, .compute);
    try g.add(self.kernels.moe_router, .{ 1, 1, 1 }, q4_glsl.MoeRouterArgs{
        .x_addr = self.dAddr(self.sl.router_logits),
        .w_addr = 0,
        .idx_out_addr = self.dAddr(self.sl.top8_idx),
        .w_out_addr = self.dAddr(self.sl.top8_w),
        .dim = 1,
        .num_experts = NUM_EXPERTS,
        .top_k = TOP_K,
        .phase = 1,
    }, .none);
    try self.recordQmm8(g, lw.sh_down, self.dAddr(self.sl.sh_mid), self.dAddr(self.sl.sh_out), 0, DIM, SHARED_INTER, 1, 0, .compute);
    try self.recordRoutedMoe(g, lw, last_h_addr, self.dAddr(self.sl.top8_idx), 1);

    try self.recordHcMix(g, mtp.final_mixer, last_h_addr, 1);
    try g.add(self.kernels.qmm_affine6, .{ (VOCAB + 3) / 4, 1, 1 }, q4_glsl.QmmAffine6Args{
        .x_addr = self.dAddr(self.sl.mixed),
        .w_addr = self.lm_head.w,
        .s_addr = self.lm_head.s,
        .b_addr = self.lm_head.b,
        .y_addr = self.dAddr(self.sl.mtp_logits_bf16),
        .M = VOCAB,
        .K = DIM,
        .group_size = self.lm_head.group_size,
        .S = 1,
    }, .compute);
    var am: q4_glsl.ArgmaxFastArgs = .{
        .logits_bf16 = self.dAddr(self.sl.mtp_logits_bf16),
        .part_val_addr = self.dAddr(self.sl.argmax_part_val),
        .part_idx_addr = self.dAddr(self.sl.argmax_part_idx),
        .out_tok_addr = out_tok_addr,
        .vocab_size = VOCAB,
        .phase = 0,
    };
    try g.add(self.kernels.argmax_fast, .{ 64, 1, 1 }, am, .compute);
    am.phase = 1;
    try g.add(self.kernels.argmax_fast, .{ 1, 1, 1 }, am, .compute);
}

pub fn recordPrefillMtpObserve(self: *const Qwen4Xe, g: *replay.XeReplayGraph, S: u32, is_first: bool, mtp_pos0: u32) !void {
    return shared_g.recordPrefillMtpObserve(.compute, self, g, S, is_first, mtp_pos0);
}

pub fn recordStandardHead(self: *const Qwen4Xe, g: *replay.XeReplayGraph, S: u32) !void {
    return shared_g.recordStandardHead(.compute, self, g, S);
}

pub const ForwardSpecMode = enum { none, s2_mtp, s4_verify };

pub fn recordForwardTail(
    self: *const Qwen4Xe,
    g: *replay.XeReplayGraph,
    S: u32,
    pos0: u32,
    bk: usize,
    compute_head: bool,
    spec_mode: ForwardSpecMode,
    use_dynamic_pos: bool,
) !void {
    const pos_ctrl_addr = if (use_dynamic_pos) self.ioAddr(self.io_layout.step_ctrl) else 0;
    const mtp_pos_qk_addr = if (use_dynamic_pos) (pos_ctrl_addr + 64) else 0;
    const mtp_pos_sdpa_addr = if (use_dynamic_pos) (pos_ctrl_addr + 128) else 0;

    if (!compute_head) return;

    switch (spec_mode) {
        .s2_mtp => {
            // S=2 fused MTP verify + draft:
            // 1. Copy hyper[0..1] into mtp_hidden_in[0..1] (for MTP step + possible redraft)
            //    and hyper[1] into mtp_prev_tail so commitFastAccept keeps State P tail intact!
            try g.add(self.kernels.mtp_prep, .{ (2 * HC_DIM) / 256, 1, 1 }, q4_glsl.MtpPrepArgs{
                .a_addr = self.dAddr(self.sl.hyper),
                .c_addr = self.dAddr(self.sl.mtp_hidden_in),
                .dim = 2 * HC_DIM,
                .eps = 0.0,
                .mode = 2,
            }, .none);
            try g.add(self.kernels.mtp_prep, .{ HC_DIM / 256, 1, 1 }, q4_glsl.MtpPrepArgs{
                .a_addr = self.dAddr(self.sl.hyper) + @as(u64, HC_DIM) * 2,
                .c_addr = self.dAddr(self.sl.mtp_prev_tail),
                .dim = HC_DIM,
                .eps = 0.0,
                .mode = 2,
            }, .none);
            // 2. Final mixer & LM head for BOTH slots (S=2)
            try self.recordHcMix(g, self.final_mixer, self.dAddr(self.sl.hyper), 2);
            try g.add(self.kernels.qmm_affine6_s2, .{ (VOCAB + 3) / 4, 1, 1 }, q4_glsl.QmmAffine6Args{
                .x_addr = self.dAddr(self.sl.mixed),
                .w_addr = self.lm_head.w,
                .s_addr = self.lm_head.s,
                .b_addr = self.lm_head.b,
                .y_addr = self.dAddr(self.sl.logits_bf16),
                .M = VOCAB,
                .K = DIM,
                .group_size = self.lm_head.group_size,
                .S = 2,
            }, .compute);
            var am: q4_glsl.ArgmaxFastArgs = .{
                .logits_bf16 = self.dAddr(self.sl.logits_bf16),
                .part_val_addr = self.dAddr(self.sl.argmax_part_val),
                .part_idx_addr = self.dAddr(self.sl.argmax_part_idx),
                .out_tok_addr = self.ioAddr(self.io_layout.out_tok),
                .out_val_addr = self.ioAddr(self.io_layout.out_val),
                .vocab_size = VOCAB,
                .phase = 0,
            };
            try g.add(self.kernels.argmax_fast, .{ 64, 2, 1 }, am, .compute);
            am.phase = 1;
            am.cand_cnt_addr = self.dAddr(self.sl.cand_cnt);
            try g.add(self.kernels.argmax_fast, .{ 1, 2, 1 }, am, .compute);
            // Build [actual_draft (tok_ids[1]), target_argmax1 (out_tok[1])] on GPU so non-argmax
            // temperature>0 draft acceptances seed MTP row 0 with the actually emitted draft token!
            try g.add(self.kernels.mtp_prep, .{ 1, 1, 1 }, q4_glsl.MtpPrepArgs{
                .a_addr = self.ioAddr(self.io_layout.tok_ids),
                .b_addr = self.ioAddr(self.io_layout.out_tok),
                .c_addr = self.dAddr(self.sl.mtp_tok_ids),
                .dim = 2,
                .eps = 0.0,
                .mode = 3,
            }, .none);
            try g.add(self.kernels.cand_compact, .{ 64, 2, 1 }, q4_glsl.CandCompactArgs{
                .logits_bf16 = self.dAddr(self.sl.logits_bf16),
                .out_val_addr = self.ioAddr(self.io_layout.out_val),
                .cand_cnt_addr = self.dAddr(self.sl.cand_cnt),
                .cand_ids_addr = self.ioAddr(self.io_layout.cand_ids),
                .cand_vals_addr = self.ioAddr(self.io_layout.cand_vals),
                .vocab_size = VOCAB,
                .max_cands = MAX_CANDS,
                .delta = 0.0,
                .delta_addr = self.ioAddr(self.io_layout.cand_delta),
            }, .compute);
            // 3. Fused speculative MTP draft assuming draft token was accepted (consumes [tok_ids[1], out_tok[1]]!)
            try self.recordMtpStep(g, self.mtp.?, self.dAddr(self.sl.mtp_tok_ids), self.dAddr(self.sl.mtp_hidden_in), 2, pos0, bk, self.ioAddr(self.io_layout.mtp_draft_toks), true, mtp_pos_qk_addr, mtp_pos_sdpa_addr);
        },
        .s4_verify => {
            // S=4 Prompt-Lookup + Reflex verify tail (no speculative MTP draft until commitS4):
            // 1. Copy hyper[0..3] into mtp_hidden_in[0..3] for commitS4 MTP observation / tail preservation
            try g.add(self.kernels.mtp_prep, .{ (4 * HC_DIM) / 256, 1, 1 }, q4_glsl.MtpPrepArgs{
                .a_addr = self.dAddr(self.sl.hyper),
                .c_addr = self.dAddr(self.sl.mtp_hidden_in),
                .dim = 4 * HC_DIM,
                .eps = 0.0,
                .mode = 2,
            }, .none);
            // 2. Final mixer & LM head for all 4 slots (2x qmm_affine6_s2: slots 0..1 and 2..3)
            try self.recordHcMix(g, self.final_mixer, self.dAddr(self.sl.hyper), 4);
            try g.add(self.kernels.qmm_affine6_s2, .{ (VOCAB + 3) / 4, 1, 1 }, q4_glsl.QmmAffine6Args{
                .x_addr = self.dAddr(self.sl.mixed),
                .w_addr = self.lm_head.w,
                .s_addr = self.lm_head.s,
                .b_addr = self.lm_head.b,
                .y_addr = self.dAddr(self.sl.logits_bf16),
                .M = VOCAB,
                .K = DIM,
                .group_size = self.lm_head.group_size,
                .S = 2,
            }, .none);
            try g.add(self.kernels.qmm_affine6_s2, .{ (VOCAB + 3) / 4, 1, 1 }, q4_glsl.QmmAffine6Args{
                .x_addr = self.dAddr(self.sl.mixed) + @as(u64, 2) * DIM * 2,
                .w_addr = self.lm_head.w,
                .s_addr = self.lm_head.s,
                .b_addr = self.lm_head.b,
                .y_addr = self.dAddr(self.sl.logits_bf16) + @as(u64, 2) * VOCAB * 2,
                .M = VOCAB,
                .K = DIM,
                .group_size = self.lm_head.group_size,
                .S = 2,
            }, .compute);
            var am: q4_glsl.ArgmaxFastArgs = .{
                .logits_bf16 = self.dAddr(self.sl.logits_bf16),
                .part_val_addr = self.dAddr(self.sl.argmax_part_val),
                .part_idx_addr = self.dAddr(self.sl.argmax_part_idx),
                .out_tok_addr = self.ioAddr(self.io_layout.out_tok),
                .out_val_addr = self.ioAddr(self.io_layout.out_val),
                .vocab_size = VOCAB,
                .phase = 0,
            };
            try g.add(self.kernels.argmax_fast, .{ 64, 4, 1 }, am, .compute);
            am.phase = 1;
            am.cand_cnt_addr = self.dAddr(self.sl.cand_cnt);
            try g.add(self.kernels.argmax_fast, .{ 1, 4, 1 }, am, .compute);
            try g.add(self.kernels.cand_compact, .{ 64, 4, 1 }, q4_glsl.CandCompactArgs{
                .logits_bf16 = self.dAddr(self.sl.logits_bf16),
                .out_val_addr = self.ioAddr(self.io_layout.out_val),
                .cand_cnt_addr = self.dAddr(self.sl.cand_cnt),
                .cand_ids_addr = self.ioAddr(self.io_layout.cand_ids),
                .cand_vals_addr = self.ioAddr(self.io_layout.cand_vals),
                .vocab_size = VOCAB,
                .max_cands = MAX_CANDS,
                .delta = 0.0,
                .delta_addr = self.ioAddr(self.io_layout.cand_delta),
            }, .compute);
        },
        .none => try self.recordStandardHead(g, S),
    }
}

/// Record a full single-submit 40-layer forward pass (used in Full-UMA mode where all 40 layers are hot).
pub fn recordForwardFull(
    self: *const Qwen4Xe,
    g: *replay.XeReplayGraph,
    S: u32,
    pos0: u32,
    bk: usize,
    gdn_bank: u1,
    compute_head: bool,
    spec_mode: ForwardSpecMode,
    use_dynamic_pos: bool,
) !void {
    const pos_ctrl_addr = if (use_dynamic_pos) self.ioAddr(self.io_layout.step_ctrl) else 0;
    const spec_verify = (spec_mode != .none);
    try self.recordEmbed(g, self.ioAddr(self.io_layout.tok_ids), self.dAddr(self.sl.hyper), S, HC_COUNT);
    for (self.layers) |lw| {
        try self.recordLayerPreRouted(g, lw, self.dAddr(self.sl.hyper), S, pos0, bk, gdn_bank, spec_verify, pos_ctrl_addr);
        try self.recordRoutedMoe(g, lw, self.dAddr(self.sl.hyper), self.dAddr(self.sl.top8_idx), S);
    }
    try self.recordForwardTail(g, S, pos0, bk, compute_head, spec_mode, use_dynamic_pos);
}
