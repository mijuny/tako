//! Composable Apple AGX Qwen4-35B-A3B replay graph emitters (forward, MTP, prefill, ANE, profiler).

const std = @import("std");
const replay = @import("../../hal/apple/replay.zig");
const q4_abi = @import("../../kernels/apple/qwen4_abi.zig");
const q4_w = @import("qwen4_weights.zig");
const q4_mod = @import("../qwen4_agx.zig");

const Qwen4Agx = q4_mod.Qwen4Agx;
const bucketNumSplits = Qwen4Agx.bucketNumSplits;
const GdnCacheEntry = q4_mod.GdnCacheEntry;
const AttnCacheEntry = q4_mod.AttnCacheEntry;
const QuantLinear = q4_w.QuantLinear;
const HcWeights = q4_w.HcWeights;
const LayerWeights = q4_w.LayerWeights;
const MtpWeights = q4_w.MtpWeights;

const DIM = q4_w.DIM;
const HC_COUNT = q4_w.HC_COUNT;
const HC_DIM = q4_w.HC_DIM;
const HC_LOWRANK = q4_w.HC_LOWRANK;
const NUM_LAYERS = q4_w.NUM_LAYERS;
const GDN_NK = q4_w.GDN_NK;
const GDN_NV = q4_w.GDN_NV;
const GDN_DK = q4_w.GDN_DK;
const GDN_DV = q4_w.GDN_DV;
const GDN_KEY_DIM = q4_w.GDN_KEY_DIM;
const GDN_VAL_DIM = q4_w.GDN_VAL_DIM;
const GDN_CONV_DIM = q4_w.GDN_CONV_DIM;
const ATTN_NH = q4_w.ATTN_NH;
const ATTN_NKV = q4_w.ATTN_NKV;
const ATTN_HD = q4_w.ATTN_HD;
const ATTN_Q_DIM = q4_w.ATTN_Q_DIM;
const ATTN_QG_DIM = q4_w.ATTN_QG_DIM;
const ATTN_KV_DIM = q4_w.ATTN_KV_DIM;
const NUM_EXPERTS = q4_w.NUM_EXPERTS;
const TOP_K = q4_w.TOP_K;
const MOE_INTER = q4_w.MOE_INTER;
const SHARED_INTER = q4_w.SHARED_INTER;
const VOCAB = q4_w.VOCAB;
const RMS_EPS = q4_w.RMS_EPS;
const ROPE_THETA = q4_w.ROPE_THETA;
const MAX_SPLIT_SLOTS = q4_w.MAX_SPLIT_SLOTS;
const ATTN_K_SUPER = q4_w.ATTN_K_SUPER;
const MAX_MOE_TILES = q4_w.MAX_MOE_TILES;
const MAX_CANDS = q4_w.MAX_CANDS;
const PLE_HEADS = q4_w.PLE_HEADS;
const PLE_HEAD_DIM = q4_w.PLE_HEAD_DIM;

pub fn recordEmbed(self: *const Qwen4Agx, g: *replay.AgxReplayGraph, tok_ids_addr: u64, out_addr: u64, S: u32, tile_count: u32) !void {
    try g.add(self.kernels.embed_affine8, .{ S, 1, 1 }, .{
        .w_addr = self.embed_tokens.w,
        .s_addr = self.embed_tokens.s,
        .b_addr = self.embed_tokens.b,
        .out_bf16 = out_addr,
        .tok_ids_addr = tok_ids_addr,
        .dim = DIM,
        .group_size = self.embed_tokens.group_size,
        .tile_count = tile_count,
    }, .g13x);
}

pub fn recordQmm8(
    self: *const Qwen4Agx,
    g: *replay.AgxReplayGraph,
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
    const args: q4_abi.QmmAffine8Args = .{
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
        } else if (M <= 512) {
            try g.add(self.kernels.qmm_affine8_gemm_m32, .{ (M + 31) / 32, (S + 31) / 32, 1 }, args, barrier_after);
        } else {
            try g.add(self.kernels.qmm_affine8_gemm, .{ (M + 63) / 64, (S + 127) / 128, 1 }, args, barrier_after);
        }
    } else if (S == 2) {
        try g.add(self.kernels.qmm_affine8_s2, .{ (M + 3) / 4, 1, 1 }, args, barrier_after);
    } else {
        try g.add(self.kernels.qmm_affine8, .{ (M + 3) / 4, S, 1 }, args, barrier_after);
    }
}

pub fn recordPleLayer1(self: *const Qwen4Agx, g: *replay.AgxReplayGraph, S: u32, save_hist: bool) !void {
    try self.recordQmm8(g, self.ple.key_proj, self.dAddr(self.sl.ple_emb), self.dAddr(self.sl.ple_key), 0, HC_DIM, DIM, S, 0, .none);
    try self.recordQmm8(g, self.ple.value_proj, self.dAddr(self.sl.ple_emb), self.dAddr(self.sl.ple_val), 0, DIM, DIM, S, 0, .g13x);
    try g.add(self.kernels.ple_post, .{ HC_COUNT, S, 1 }, .{
        .a_addr = self.dAddr(self.sl.ple_key),
        .b_addr = self.dAddr(self.sl.hyper),
        .c_addr = self.dAddr(self.sl.ple_val),
        .d_addr = self.ple.norm_key,
        .e_addr = self.ple.norm_query,
        .f_addr = self.ple.norm_conv,
        .g_addr = self.dAddr(self.sl.ple_gated),
        .h_addr = self.dAddr(self.sl.ple_conv_in),
        .dim = DIM,
        .S = S,
        .eps = RMS_EPS,
        .mode = 0,
    }, .g13x);
    try g.add(self.kernels.ple_post, .{ (HC_DIM + 255) / 256, 1, 1 }, .{
        .a_addr = self.dAddr(self.sl.ple_conv_in),
        .b_addr = self.dAddr(self.sl.ple_gated),
        .c_addr = self.dAddr(self.sl.hyper),
        .d_addr = self.ple.conv1d_w,
        .e_addr = self.dAddr(self.sl.ple_conv_state),
        .f_addr = if (save_hist) self.dAddr(self.sl.ple_conv_hist) else 0,
        .dim = HC_DIM,
        .S = S,
        .eps = RMS_EPS,
        .mode = 1,
    }, .g13x);
}

pub fn recordHcMix(self: *const Qwen4Agx, g: *replay.AgxReplayGraph, hc: HcWeights, hyper_addr: u64, S: u32) !void {
    const has_inj = (hc.inject.w != 0);
    if (S <= 2) {
        try g.add(self.kernels.hc_norm_down, .{ if (has_inj) 65 else 64, S, 1 }, .{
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
        }, .g13x);
        const up: q4_abi.HcFuseArgs = .{
            .a_addr = self.dAddr(self.sl.hc_down),
            .b_addr = hc.up.w,
            .c_addr = hc.up.s,
            .d_addr = hc.up.b,
            .e_addr = self.dAddr(self.sl.hc_normed),
            .f_addr = self.dAddr(self.sl.mixed),
            .dim = DIM,
            .lowrank = HC_LOWRANK,
            .eps = RMS_EPS,
            .mode = if (S == 2) 4 else 1,
        };
        try g.add(if (S == 2) self.kernels.hc_up_s2 else self.kernels.hc_fuse, .{ DIM / 4, 1, 1 }, up, .g13x);
    } else {
        try g.add(self.kernels.hc_fuse, .{ HC_COUNT, S, 1 }, .{
            .a_addr = hyper_addr,
            .b_addr = hc.hc_norm,
            .c_addr = self.dAddr(self.sl.hc_normed),
            .dim = DIM,
            .lowrank = HC_LOWRANK,
            .eps = RMS_EPS,
            .mode = 0,
        }, .g13x);
        try self.recordQmm8(g, hc.down, self.dAddr(self.sl.hc_normed), self.dAddr(self.sl.hc_down), 0, HC_LOWRANK, HC_DIM, S, 2, if (has_inj) .none else .g13x);
        if (has_inj) try self.recordQmm8(g, hc.inject, self.dAddr(self.sl.hc_normed), self.dAddr(self.sl.hc_inject), 0, HC_COUNT, HC_DIM, S, 3, .g13x);
        if (S >= 32) {
            try g.add(self.kernels.hc_up_gemm, .{ (DIM + 63) / 64, (S + 63) / 64, 1 }, .{
                .down_act_addr = self.dAddr(self.sl.hc_down),
                .up_w_addr = hc.up.w,
                .up_s_addr = hc.up.s,
                .up_b_addr = hc.up.b,
                .normed_addr = self.dAddr(self.sl.hc_normed),
                .mixed_addr = self.dAddr(self.sl.mixed),
                .dim = DIM,
                .S = S,
                .eps = RMS_EPS,
            }, .g13x);
        } else {
            try g.add(self.kernels.hc_fuse, .{ DIM / 4, S, 1 }, .{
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
            }, .g13x);
        }
    }
}

pub fn recordGdnPrefillCore(
    self: *const Qwen4Agx,
    g: *replay.AgxReplayGraph,
    lw: LayerWeights,
    gc: GdnCacheEntry,
    qkv_silu_addr: u64,
    a_addr: u64,
    b_addr: u64,
    cur_st: u64,
    out_st: u64,
    S: u32,
    with_z: bool,
) !void {
    const cv_base: q4_abi.GdnConvArgs = .{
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
    try g.add(self.kernels.gdn_conv, .{ 64, (S + 7) / 8, 1 }, cv_base, .g13x);
    var cv4 = cv_base;
    cv4.mode = 4;
    try g.add(self.kernels.gdn_conv, .{ 64, 1, 1 }, cv4, .none);
    try g.add(self.kernels.gdn_wy_prep, .{ (S + 15) / 16, GDN_NV, 1 }, .{
        .qkv_addr = qkv_silu_addr,
        .a_addr = a_addr,
        .b_addr = b_addr,
        .A_log_addr = lw.gdn_A_log,
        .dt_bias_addr = lw.gdn_dt_bias,
        .wy_addr = self.dAddr(self.sl.gdn_wy),
        .S = S,
    }, if (with_z) .none else .g13x);
    if (with_z) {
        try self.recordQmm8(g, lw.in_proj_z, self.dAddr(self.sl.mixed), self.dAddr(self.sl.gdn_z), 0, GDN_VAL_DIM, DIM, S, 0, .g13x);
    }
    try g.add(self.kernels.gdn_chunk, .{ GDN_DV / 16, GDN_NV, 1 }, .{
        .qkv_addr = qkv_silu_addr,
        .wy_addr = self.dAddr(self.sl.gdn_wy),
        .state_addr = cur_st,
        .state_out_addr = out_st,
        .y_addr = self.dAddr(self.sl.gdn_y),
        .S = S,
        .flags = 3,
    }, .g13x);
}

pub fn recordMoeCombine(self: *const Qwen4Agx, g: *replay.AgxReplayGraph, hyper_addr: u64, S: u32) !void {
    try g.add(self.kernels.moe_down_combine, .{ DIM / 128, S, 1 }, .{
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
    }, .g13x);
}

pub fn recordRoutedMoePrefill(self: *const Qwen4Agx, g: *replay.AgxReplayGraph, lw: LayerWeights, S: u32) !void {
    const max_tiles: u32 = @min(MAX_MOE_TILES, @min(S * TOP_K, NUM_EXPERTS + (S * TOP_K) / 16));
    try g.add(self.kernels.moe_group, .{ 1, 1, 1 }, .{
        .idx_addr = self.dAddr(self.sl.top8_idx),
        .tile_expert_addr = self.dAddr(self.sl.tile_expert),
        .tile_count_addr = self.dAddr(self.sl.tile_count),
        .tile_sk_addr = self.dAddr(self.sl.tile_sk),
        .num_tiles_addr = self.dAddr(self.sl.num_tiles),
        .total_pairs = S * TOP_K,
        .max_tiles = max_tiles,
    }, .g13x);
    try g.add(self.kernels.moe_gate_up_gemm, .{ MOE_INTER / 64, max_tiles, 1 }, .{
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
    }, .g13x);
    try g.add(self.kernels.moe_down_gemm, .{ DIM / 128, max_tiles, 1 }, .{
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
    }, .g13x);
}

pub fn recordMoeBlock(self: *const Qwen4Agx, g: *replay.AgxReplayGraph, lw: LayerWeights, hyper_addr: u64, S: u32) !void {
    if (S >= 16) {
        try g.add(self.kernels.moe_router_gemm, .{ NUM_EXPERTS / 32, (S + 63) / 64, 1 }, .{
            .x_addr = self.dAddr(self.sl.mixed),
            .w_addr = lw.router_w,
            .out_addr = self.dAddr(self.sl.router_logits),
            .dim = DIM,
            .num_experts = NUM_EXPERTS,
            .S = S,
        }, .none);
    } else {
        try g.add(self.kernels.moe_router, .{ NUM_EXPERTS / 4, if (S == 2) 1 else S, 1 }, .{
            .x_addr = self.dAddr(self.sl.mixed),
            .w_addr = lw.router_w,
            .idx_out_addr = self.dAddr(self.sl.router_logits),
            .dim = DIM,
            .num_experts = NUM_EXPERTS,
            .top_k = TOP_K,
            .phase = if (S == 2) 2 else 0,
        }, .none);
    }

    const sh_gu: q4_abi.ShGateUpArgs = .{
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
    try self.recordQmm8(g, lw.sh_expert_gate, self.dAddr(self.sl.mixed), self.dAddr(self.sl.sh_egate), 0, 1, DIM, S, 0, .g13x);

    try g.add(self.kernels.moe_router, .{ (S + 3) / 4, 1, 1 }, .{
        .x_addr = self.dAddr(self.sl.router_logits),
        .w_addr = 0,
        .idx_out_addr = self.dAddr(self.sl.top8_idx),
        .w_out_addr = self.dAddr(self.sl.top8_w),
        .dim = S,
        .num_experts = NUM_EXPERTS,
        .top_k = TOP_K,
        .phase = 1,
    }, .none);
    try self.recordQmm8(g, lw.sh_down, self.dAddr(self.sl.sh_mid), self.dAddr(self.sl.sh_out), 0, DIM, SHARED_INTER, S, 0, .g13x);

    if (S >= 16) {
        try self.recordRoutedMoePrefill(g, lw, S);
        try self.recordMoeCombine(g, hyper_addr, S);
    } else {
        if (S >= 2 and S <= 8) {
            try g.add(self.kernels.moe_gate_up_s2, .{ MOE_INTER / 4, S * TOP_K, 1 }, .{
                .x_addr = self.dAddr(self.sl.mixed),
                .gw_addr = lw.exp_gate.w,
                .gs_addr = lw.exp_gate.s,
                .gb_addr = lw.exp_gate.b,
                .uw_addr = lw.exp_up.w,
                .us_addr = lw.exp_up.s,
                .ub_addr = lw.exp_up.b,
                .idx_addr = self.dAddr(self.sl.top8_idx),
                .out_addr = self.dAddr(self.sl.moe_mid),
                .H = MOE_INTER,
                .K = DIM,
                .top_k = TOP_K,
                .group_size = 64,
                .S = S,
            }, .g13x);
        } else {
            try g.add(self.kernels.moe_gate_up, .{ MOE_INTER / 4, TOP_K, S }, .{
                .x_addr = self.dAddr(self.sl.mixed),
                .gw_addr = lw.exp_gate.w,
                .gs_addr = lw.exp_gate.s,
                .gb_addr = lw.exp_gate.b,
                .uw_addr = lw.exp_up.w,
                .us_addr = lw.exp_up.s,
                .ub_addr = lw.exp_up.b,
                .idx_addr = self.dAddr(self.sl.top8_idx),
                .out_addr = self.dAddr(self.sl.moe_mid),
                .H = MOE_INTER,
                .K = DIM,
                .top_k = TOP_K,
                .group_size = 64,
            }, .g13x);
        }
        try g.add(self.kernels.moe_down_fused, .{ DIM / 4, S, 1 }, .{
            .mid_addr = self.dAddr(self.sl.moe_mid),
            .w_addr = lw.exp_down.w,
            .s_addr = lw.exp_down.s,
            .b_addr = lw.exp_down.b,
            .idx_addr = self.dAddr(self.sl.top8_idx),
            .rw_addr = self.dAddr(self.sl.top8_w),
            .sh_out_addr = self.dAddr(self.sl.sh_out),
            .sh_egate_addr = self.dAddr(self.sl.sh_egate),
            .hc_inject_addr = self.dAddr(self.sl.hc_inject),
            .hyper_addr = hyper_addr,
            .M = DIM,
            .K = MOE_INTER,
        }, .g13x);
    }
}

pub fn recordAttnQkRope(
    self: *const Qwen4Agx,
    g: *replay.AgxReplayGraph,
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
    try g.add(self.kernels.attn_qk_rope_q8, .{ 20, S, 1 }, .{
        .qg_in_addr = qg_addr,
        .k_in_addr = k_addr,
        .v_in_addr = v_addr,
        .q_norm_addr = q_norm,
        .k_norm_addr = k_norm,
        .q_out_addr = q_out_addr,
        .k_cache_addr = kv_base + ac.k_off,
        .v_cache_addr = kv_base + ac.v_off,
        .k_scale_addr = kv_base + ac.ks_off,
        .v_scale_addr = kv_base + ac.vs_off,
        .pos0 = pos0,
        .max_ctx = self.max_ctx,
        .rope_theta = ROPE_THETA,
        .eps = RMS_EPS,
        .pos_addr = pos_addr,
    }, .g13x);
}

pub fn recordAttnSdpaOrFlash(
    self: *const Qwen4Agx,
    g: *replay.AgxReplayGraph,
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
    if (S >= 16 and pos_addr == 0 and (pos0 + S) >= 512) {
        const total_keys: u32 = pos0 + S;
        const q_rows_total: u32 = S * 8;
        var k_start: u32 = 0;
        while (k_start < total_keys) {
            const k_len: u32 = @min(ATTN_K_SUPER, total_keys - k_start);
            try g.add(self.kernels.attn_qk_gemm, .{ (k_len + 63) / 64, (q_rows_total + 127) / 128, ATTN_NKV }, .{
                .q_addr = q_addr,
                .k_cache_addr = kv_base + ac.k_off,
                .k_scale_addr = kv_base + ac.ks_off,
                .scores_addr = self.dAddr(self.sl.attn_scores),
                .pos0 = pos0,
                .max_ctx = self.max_ctx,
                .S = S,
                .k_start = k_start,
                .k_len = k_len,
                .k_stride = ATTN_K_SUPER,
                .scale = scale,
            }, .g13x);
            try g.add(self.kernels.attn_softmax, .{ (q_rows_total + 7) / 8, ATTN_NKV, 1 }, .{
                .scores_addr = self.dAddr(self.sl.attn_scores),
                .v_scale_addr = kv_base + ac.vs_off,
                .p_addr = self.dAddr(self.sl.attn_p),
                .ml_addr = self.dAddr(self.sl.attn_ml),
                .alpha_addr = self.dAddr(self.sl.attn_alpha),
                .pos0 = pos0,
                .max_ctx = self.max_ctx,
                .S = S,
                .k_start = k_start,
                .k_len = k_len,
                .k_stride = ATTN_K_SUPER,
            }, .g13x);
            try g.add(self.kernels.attn_pv_gemm, .{ ATTN_HD / 64, (q_rows_total + 127) / 128, ATTN_NKV }, .{
                .p_addr = self.dAddr(self.sl.attn_p),
                .v_cache_addr = kv_base + ac.v_off,
                .qg_addr = qg_addr,
                .o_acc_addr = self.dAddr(self.sl.attn_o_acc),
                .ml_addr = self.dAddr(self.sl.attn_ml),
                .alpha_addr = self.dAddr(self.sl.attn_alpha),
                .out_addr = out_addr,
                .pos0 = pos0,
                .max_ctx = self.max_ctx,
                .S = S,
                .k_start = k_start,
                .k_len = k_len,
                .k_stride = ATTN_K_SUPER,
                .is_last = if (k_start + k_len >= total_keys) 1 else 0,
            }, .g13x);
            k_start += k_len;
        }
        return;
    }
    if (S >= 3 and pos_addr == 0) {
        try g.add(self.kernels.attn_flash_q8, .{ ATTN_NH, (S + 15) / 16, 1 }, .{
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
        }, .g13x);
        return;
    }
    if (S <= 2 and bk >= 4) {
        const k_stride: u32 = (self.max_ctx + 31) & ~@as(u32, 31);
        const max_tiles: u32 = (self.max_ctx + 127) / 128;
        const sm_splits: u32 = 16;
        const bucket_max_kv: u32 = if (pos_addr == 0)
            @min(pos0 + S, self.max_ctx)
        else switch (bk) {
            4 => @min(16384 + S, self.max_ctx),
            5 => @min(32768 + S, self.max_ctx),
            6 => @min(65536 + S, self.max_ctx),
            else => self.max_ctx,
        };
        try g.add(self.kernels.attn_qk_dec, .{ (bucket_max_kv + 127) / 128, ATTN_NKV, 1 }, .{
            .q_addr = q_addr,
            .k_cache_addr = kv_base + ac.k_off,
            .k_scale_addr = kv_base + ac.ks_off,
            .scores_addr = self.dAddr(self.sl.attn_scores),
            .tile_max_addr = self.dAddr(self.sl.attn_o_acc),
            .pos_addr = pos_addr,
            .pos0 = pos0,
            .max_ctx = self.max_ctx,
            .S = S,
            .k_stride = k_stride,
            .max_tiles = max_tiles,
            .scale = scale,
        }, .g13x);
        try g.add(self.kernels.attn_softmax_dec, .{ S * 8, ATTN_NKV, sm_splits }, .{
            .scores_addr = self.dAddr(self.sl.attn_scores),
            .tile_max_addr = self.dAddr(self.sl.attn_o_acc),
            .v_scale_addr = kv_base + ac.vs_off,
            .p_addr = self.dAddr(self.sl.attn_p),
            .l_part_addr = self.dAddr(self.sl.attn_ml),
            .pos_addr = pos_addr,
            .pos0 = pos0,
            .max_ctx = self.max_ctx,
            .S = S,
            .k_stride = k_stride,
            .max_tiles = max_tiles,
            .sm_splits = sm_splits,
        }, .g13x);
        const pv_splits: u32 = if (bk == 4) 48 else 72;
        var pvd: q4_abi.AttnPvDecArgs = .{
            .p_addr = self.dAddr(self.sl.attn_p),
            .v_cache_addr = kv_base + ac.v_off,
            .qg_addr = qg_addr,
            .l_part_addr = self.dAddr(self.sl.attn_ml),
            .split_addr = self.dAddr(self.sl.attn_split),
            .out_addr = out_addr,
            .pos_addr = pos_addr,
            .pos0 = pos0,
            .max_ctx = self.max_ctx,
            .S = S,
            .k_stride = k_stride,
            .num_splits = pv_splits,
            .sm_splits = sm_splits,
            .phase = 0,
        };
        try g.add(self.kernels.attn_pv_dec, .{ 1, ATTN_NKV, pv_splits }, pvd, .g13x);
        pvd.phase = 1;
        try g.add(self.kernels.attn_pv_dec, .{ ATTN_NH, S, 1 }, pvd, .g13x);
        return;
    }

    const num_splits = bucketNumSplits(bk, S);
    var sdpa: q4_abi.AttnSdpaQ8Args = .{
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
        try g.add(self.kernels.attn_sdpa_q8_cm, .{ ATTN_NKV, (S + 1) / 2, num_splits }, sdpa, .g13x);
        sdpa.phase = 2;
    }
    try g.add(self.kernels.attn_sdpa_q8, .{ ATTN_NH, S, 1 }, sdpa, .g13x);
}

pub fn recordMtpStep(
    self: *const Qwen4Agx,
    g: *replay.AgxReplayGraph,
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
    try g.add(self.kernels.mtp_prep, .{ S, 1, 1 }, .{ .a_addr = self.dAddr(self.sl.ple_emb), .b_addr = mtp.pre_fc_norm_embedding, .c_addr = self.dAddr(self.sl.ple_val), .dim = DIM, .eps = RMS_EPS, .mode = 0 }, .none);
    try g.add(self.kernels.mtp_prep, .{ S, 1, 1 }, .{ .a_addr = hidden_in_addr, .b_addr = mtp.pre_fc_norm_hidden, .c_addr = self.dAddr(self.sl.hc_normed), .dim = HC_DIM, .eps = RMS_EPS, .mode = 0 }, .g13x);
    try self.recordQmm8(g, mtp.fc_embedding, self.dAddr(self.sl.ple_val), self.dAddr(self.sl.block_out), 0, DIM, DIM, S, 0, .none);
    try self.recordQmm8(g, mtp.fc_hidden, self.dAddr(self.sl.hc_normed), self.dAddr(self.sl.ple_key), 0, DIM, DIM, S * HC_COUNT, 0, .g13x);
    try g.add(self.kernels.mtp_prep, .{ DIM / 256, S, 1 }, .{ .a_addr = self.dAddr(self.sl.ple_key), .b_addr = self.dAddr(self.sl.block_out), .c_addr = self.dAddr(self.sl.hyper), .dim = DIM, .eps = RMS_EPS, .mode = 1 }, .g13x);

    const lw = mtp.layer;
    const kv_base = self.mtp_kv_buf.?.gpu_va;
    try self.recordHcMix(g, lw.attn_hc, self.dAddr(self.sl.hyper), S);
    if (compute_logits) try self.recordQmm8(g, lw.q_proj, self.dAddr(self.sl.mixed), self.dAddr(self.sl.attn_qg), 0, ATTN_QG_DIM, DIM, S, 0, .none);
    try self.recordQmm8(g, lw.k_proj, self.dAddr(self.sl.mixed), self.dAddr(self.sl.attn_k), 0, ATTN_KV_DIM, DIM, S, 0, .none);
    try self.recordQmm8(g, lw.v_proj, self.dAddr(self.sl.mixed), self.dAddr(self.sl.attn_v), 0, ATTN_KV_DIM, DIM, S, 0, .g13x);
    try self.recordAttnQkRope(g, kv_base, self.mtp_kv_cache, self.dAddr(self.sl.attn_qg), self.dAddr(self.sl.attn_k), self.dAddr(self.sl.attn_v), lw.q_norm, lw.k_norm, if (compute_logits) self.dAddr(self.sl.attn_q) else 0, pos0, S, pos_addr_qk);
    if (!compute_logits) return;

    const last_s: u64 = @as(u64, S - 1);
    const last_h_addr = self.dAddr(self.sl.hyper) + last_s * HC_DIM * 2;
    try self.recordAttnSdpaOrFlash(g, kv_base, self.mtp_kv_cache, self.dAddr(self.sl.attn_q) + last_s * ATTN_Q_DIM * 2, self.dAddr(self.sl.attn_qg) + last_s * ATTN_QG_DIM * 2, self.dAddr(self.sl.attn_out), pos0 + (S - 1), 1, bk, pos_addr_sdpa);
    try self.recordQmm8(g, lw.o_proj, self.dAddr(self.sl.attn_out), last_h_addr, self.dAddr(self.sl.hc_inject) + last_s * HC_COUNT * 4, DIM, ATTN_Q_DIM, 1, 4, .g13x);
    try self.recordHcMix(g, lw.mlp_hc, last_h_addr, 1);
    try recordMoeBlock(self, g, lw, last_h_addr, 1);
    try self.recordHcMix(g, mtp.final_mixer, last_h_addr, 1);
    try g.add(self.kernels.qmm_affine6, .{ (VOCAB + 3) / 4, 1, 1 }, .{
        .x_addr = self.dAddr(self.sl.mixed),
        .w_addr = self.lm_head.w,
        .s_addr = self.lm_head.s,
        .b_addr = self.lm_head.b,
        .y_addr = self.dAddr(self.sl.mtp_logits_bf16),
        .M = VOCAB,
        .K = DIM,
        .group_size = self.lm_head.group_size,
        .S = 1,
    }, .g13x);
    var am: q4_abi.ArgmaxFastArgs = .{
        .logits_bf16 = self.dAddr(self.sl.mtp_logits_bf16),
        .part_val_addr = self.dAddr(self.sl.argmax_part_val),
        .part_idx_addr = self.dAddr(self.sl.argmax_part_idx),
        .out_tok_addr = out_tok_addr,
        .vocab_size = VOCAB,
        .phase = 0,
    };
    try g.add(self.kernels.argmax_fast, .{ 64, 1, 1 }, am, .g13x);
    am.phase = 1;
    try g.add(self.kernels.argmax_fast, .{ 1, 1, 1 }, am, .g13x);
}

pub fn recordPrefillMtpObserve(self: *const Qwen4Agx, g: *replay.AgxReplayGraph, S: u32, is_first: bool, mtp_pos0: u32) !void {
    if (!is_first) {
        try g.add(self.kernels.mtp_prep, .{ HC_DIM / 256, 1, 1 }, .{ .a_addr = self.dAddr(self.sl.mtp_prev_tail), .c_addr = self.dAddr(self.sl.mtp_hidden_in), .dim = HC_DIM, .eps = 0.0, .mode = 2 }, .g13x);
    }
    if (S > 1) {
        const shift: u64 = if (!is_first) 1 else 0;
        try g.add(self.kernels.mtp_prep, .{ (HC_DIM * (S - 1)) / 256, 1, 1 }, .{ .a_addr = self.dAddr(self.sl.hyper), .c_addr = self.dAddr(self.sl.mtp_hidden_in) + shift * HC_DIM * 2, .dim = HC_DIM * (S - 1), .eps = 0.0, .mode = 2 }, .none);
    }
    try g.add(self.kernels.mtp_prep, .{ HC_DIM / 256, 1, 1 }, .{ .a_addr = self.dAddr(self.sl.hyper) + @as(u64, S - 1) * HC_DIM * 2, .c_addr = self.dAddr(self.sl.mtp_prev_tail), .dim = HC_DIM, .eps = 0.0, .mode = 2 }, .g13x);
    const obs_count: u32 = if (is_first) (S - 1) else S;
    if (obs_count > 0) {
        const obs_tok_addr = self.ioAddr(self.io_layout.tok_ids) + (if (is_first) @as(u64, 4) else @as(u64, 0));
        try self.recordMtpStep(g, self.mtp.?, obs_tok_addr, self.dAddr(self.sl.mtp_hidden_in), obs_count, mtp_pos0, 0, 0, false, 0, 0);
    }
}

pub fn recordStandardHead(self: *const Qwen4Agx, g: *replay.AgxReplayGraph, S: u32) !void {
    try self.recordHcMix(g, self.final_mixer, self.dAddr(self.sl.hyper) + @as(u64, S - 1) * HC_DIM * 2, 1);
    try g.add(self.kernels.qmm_affine6, .{ (VOCAB + 3) / 4, 1, 1 }, .{
        .x_addr = self.dAddr(self.sl.mixed),
        .w_addr = self.lm_head.w,
        .s_addr = self.lm_head.s,
        .b_addr = self.lm_head.b,
        .y_addr = self.dAddr(self.sl.logits_bf16),
        .M = VOCAB,
        .K = DIM,
        .group_size = self.lm_head.group_size,
        .S = 1,
    }, .g13x);
    var am: q4_abi.ArgmaxFastArgs = .{
        .logits_bf16 = self.dAddr(self.sl.logits_bf16),
        .part_val_addr = self.dAddr(self.sl.argmax_part_val),
        .part_idx_addr = self.dAddr(self.sl.argmax_part_idx),
        .out_tok_addr = self.ioAddr(self.io_layout.out_tok),
        .out_val_addr = self.ioAddr(self.io_layout.out_val),
        .vocab_size = VOCAB,
        .phase = 0,
    };
    try g.add(self.kernels.argmax_fast, .{ 64, 1, 1 }, am, .g13x);
    am.phase = 1;
    am.cand_cnt_addr = self.dAddr(self.sl.cand_cnt);
    try g.add(self.kernels.argmax_fast, .{ 1, 1, 1 }, am, .g13x);
    try g.add(self.kernels.cand_compact, .{ 64, 1, 1 }, .{
        .logits_bf16 = self.dAddr(self.sl.logits_bf16),
        .out_val_addr = self.ioAddr(self.io_layout.out_val),
        .cand_cnt_addr = self.dAddr(self.sl.cand_cnt),
        .cand_ids_addr = self.ioAddr(self.io_layout.cand_ids),
        .cand_vals_addr = self.ioAddr(self.io_layout.cand_vals),
        .vocab_size = VOCAB,
        .max_cands = MAX_CANDS,
        .delta = 0.0,
        .delta_addr = self.ioAddr(self.io_layout.cand_delta),
    }, .g13x);
}

pub fn recordForward(
    self: *const Qwen4Agx,
    g: *replay.AgxReplayGraph,
    S: u32,
    pos0: u32,
    bk: usize,
    gdn_bank: u1,
    compute_head: bool,
    spec_verify_mtp: bool,
    use_dynamic_pos: bool,
) !void {
    const pos_ctrl_addr = if (use_dynamic_pos) self.ioAddr(self.io_layout.step_ctrl) else 0;
    const mtp_pos_qk_addr = if (use_dynamic_pos) (pos_ctrl_addr + 64) else 0;
    const mtp_pos_sdpa_addr = if (use_dynamic_pos) (pos_ctrl_addr + 128) else 0;

    try self.recordEmbed(g, self.ioAddr(self.io_layout.tok_ids), self.dAddr(self.sl.hyper), S, HC_COUNT);
    const alt_bank: u1 = gdn_bank ^ 1;

    for (self.layers) |lw| {
        if (lw.has_ple) try self.recordPleLayer1(g, S, spec_verify_mtp);
        try self.recordHcMix(g, lw.attn_hc, self.dAddr(self.sl.hyper), S);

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
                try self.recordQmm8(g, lw.in_proj_b, self.dAddr(self.sl.mixed), b_addr, 0, GDN_NV, DIM, S, 0, .g13x);
                try self.recordGdnPrefillCore(g, lw, gc, qkv_silu_addr, a_addr, b_addr, cur_st, out_st, S, true);
                try g.add(self.kernels.rmsnorm_gated, .{ GDN_NV, S, 1 }, .{
                    .x_addr = self.dAddr(self.sl.gdn_y),
                    .z_addr = self.dAddr(self.sl.gdn_z),
                    .w_addr = lw.gdn_norm_w,
                    .out_addr = self.dAddr(self.sl.gdn_norm_out),
                    .eps = RMS_EPS,
                }, .g13x);
            } else {
                try self.recordQmm8(g, lw.in_proj_qkv, self.dAddr(self.sl.mixed), self.dAddr(self.sl.gdn_qkv), 0, GDN_CONV_DIM, DIM, S, 0, .none);
                try self.recordQmm8(g, lw.in_proj_z, self.dAddr(self.sl.mixed), self.dAddr(self.sl.gdn_z), 0, GDN_VAL_DIM, DIM, S, 0, .none);
                try self.recordQmm8(g, lw.in_proj_a, self.dAddr(self.sl.mixed), a_addr, 0, GDN_NV, DIM, S, 0, .none);
                try self.recordQmm8(g, lw.in_proj_b, self.dAddr(self.sl.mixed), b_addr, 0, GDN_NV, DIM, S, 0, .g13x);
                try g.add(self.kernels.gdn_conv, .{ 64, 1, 1 }, .{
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
                }, .g13x);
                try g.add(self.kernels.gdn_delta, .{ GDN_DV / 16, GDN_NV, 1 }, .{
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
                }, .g13x);
            }
            try self.recordQmm8(g, lw.out_proj_gdn, self.dAddr(self.sl.gdn_norm_out), self.dAddr(self.sl.hyper), self.dAddr(self.sl.hc_inject), DIM, GDN_VAL_DIM, S, 4, .g13x);
        } else {
            const ac = self.attn_caches[lw.attn_slot];
            const kv_base = self.attn_kv_buf.gpu_va;
            try self.recordQmm8(g, lw.q_proj, self.dAddr(self.sl.mixed), self.dAddr(self.sl.attn_qg), 0, ATTN_QG_DIM, DIM, S, 0, .none);
            try self.recordQmm8(g, lw.k_proj, self.dAddr(self.sl.mixed), self.dAddr(self.sl.attn_k), 0, ATTN_KV_DIM, DIM, S, 0, .none);
            try self.recordQmm8(g, lw.v_proj, self.dAddr(self.sl.mixed), self.dAddr(self.sl.attn_v), 0, ATTN_KV_DIM, DIM, S, 0, .g13x);
            try self.recordAttnQkRope(g, kv_base, ac, self.dAddr(self.sl.attn_qg), self.dAddr(self.sl.attn_k), self.dAddr(self.sl.attn_v), lw.q_norm, lw.k_norm, self.dAddr(self.sl.attn_q), pos0, S, pos_ctrl_addr);
            try self.recordAttnSdpaOrFlash(g, kv_base, ac, self.dAddr(self.sl.attn_q), self.dAddr(self.sl.attn_qg), self.dAddr(self.sl.attn_out), pos0, S, bk, pos_ctrl_addr);
            try self.recordQmm8(g, lw.o_proj, self.dAddr(self.sl.attn_out), self.dAddr(self.sl.hyper), self.dAddr(self.sl.hc_inject), DIM, ATTN_Q_DIM, S, 4, .g13x);
        }

        try self.recordHcMix(g, lw.mlp_hc, self.dAddr(self.sl.hyper), S);
        try recordMoeBlock(self, g, lw, self.dAddr(self.sl.hyper), S);
    }

    if (!compute_head) return;

    if (spec_verify_mtp and S == 2) {
        try self.recordHcMix(g, self.final_mixer, self.dAddr(self.sl.hyper), 2);
        try g.add(self.kernels.qmm_affine6_s2, .{ (VOCAB + 3) / 4, 1, 1 }, .{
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
        try g.add(self.kernels.mtp_prep, .{ (HC_DIM * 2) / 256, 1, 1 }, .{ .a_addr = self.dAddr(self.sl.hyper), .c_addr = self.dAddr(self.sl.mtp_hidden_in), .dim = HC_DIM * 2, .eps = 0.0, .mode = 2 }, .g13x);

        var am: q4_abi.ArgmaxFastArgs = .{
            .logits_bf16 = self.dAddr(self.sl.logits_bf16),
            .part_val_addr = self.dAddr(self.sl.argmax_part_val),
            .part_idx_addr = self.dAddr(self.sl.argmax_part_idx),
            .out_tok_addr = self.ioAddr(self.io_layout.out_tok),
            .out_val_addr = self.ioAddr(self.io_layout.out_val),
            .vocab_size = VOCAB,
            .phase = 0,
        };
        try g.add(self.kernels.argmax_fast, .{ 64, 2, 1 }, am, .g13x);
        am.phase = 1;
        am.cand_cnt_addr = self.dAddr(self.sl.cand_cnt);
        try g.add(self.kernels.argmax_fast, .{ 1, 2, 1 }, am, .g13x);
        try g.add(self.kernels.mtp_prep, .{ 1, 1, 1 }, .{ .a_addr = self.ioAddr(self.io_layout.tok_ids), .b_addr = self.ioAddr(self.io_layout.out_tok), .c_addr = self.dAddr(self.sl.mtp_tok_ids), .dim = 2, .eps = 0.0, .mode = 3 }, .g13x);
        try g.add(self.kernels.cand_compact, .{ 64, 2, 1 }, .{
            .logits_bf16 = self.dAddr(self.sl.logits_bf16),
            .out_val_addr = self.ioAddr(self.io_layout.out_val),
            .cand_cnt_addr = self.dAddr(self.sl.cand_cnt),
            .cand_ids_addr = self.ioAddr(self.io_layout.cand_ids),
            .cand_vals_addr = self.ioAddr(self.io_layout.cand_vals),
            .vocab_size = VOCAB,
            .max_cands = MAX_CANDS,
            .delta = 0.0,
            .delta_addr = self.ioAddr(self.io_layout.cand_delta),
        }, .none);
        if (self.mtp) |mtp| {
            try self.recordMtpStep(g, mtp, self.dAddr(self.sl.mtp_tok_ids), self.dAddr(self.sl.mtp_hidden_in), 2, pos0, bk, self.ioAddr(self.io_layout.mtp_draft_toks), true, mtp_pos_qk_addr, mtp_pos_sdpa_addr);
        }
        return;
    }
    try self.recordStandardHead(g, S);
}
