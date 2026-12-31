//! Composable Apple AGX Mistral 5 Nano replay graph emitters (forward, MTP, ANE plan).

const std = @import("std");
const agx_replay = @import("../../hal/apple/replay.zig");
const m5_glsl = @import("../../kernels/glsl/mistral5_abi.zig");
const mw = @import("m5_weights.zig");
const m5_sw = @import("../paged_kv/m5_weights.zig");
const m5_mod = @import("../mistral5_agx.zig");

const Mistral5Agx = m5_mod.Mistral5Agx;
const LayerOpenNorm = m5_mod.LayerOpenNorm;
const DenseLinear = m5_sw.DenseLinear;
const WideReadCoeff = m5_sw.WideReadCoeff;
const WideWriteCoeff = m5_sw.WideWriteCoeff;
const GdpWeights = m5_sw.GdpWeights;
const MqaWeights = m5_sw.MqaWeights;
const MtpWeights = mw.MtpWeights;
const LayerWeights = m5_sw.LayerWeights;
const GdpCachePtrs = m5_sw.GdpCachePtrs;
const MqaCachePtrs = m5_sw.MqaCachePtrs;

const DIM = m5_sw.DIM;
const NUM_STREAMS = m5_sw.NUM_STREAMS;
const VOCAB = m5_sw.VOCAB;
const NORM_EPS = m5_sw.NORM_EPS;
const GDP_NH = m5_sw.GDP_NH;
const GDP_Q_DIM = m5_sw.GDP_Q_DIM;
const GDP_K_DIM = m5_sw.GDP_K_DIM;
const GDP_V_DIM = m5_sw.GDP_V_DIM;
const GDP_O_DIM = m5_sw.GDP_O_DIM;
const GDP_BETA_DIM = m5_sw.GDP_BETA_DIM;
const MQA_Q_DIM = m5_sw.MQA_Q_DIM;
const MQA_KV_DIM = m5_sw.MQA_KV_DIM;
const MQA_SCALE = m5_sw.MQA_SCALE;
const DSA_NH = m5_sw.DSA_NH;
const DSA_HD = m5_sw.DSA_HD;
const DSA_Q_DIM = m5_sw.DSA_Q_DIM;
const DSA_TOPK = m5_sw.DSA_TOPK;
const DSA_EPS = m5_sw.DSA_EPS;
const DENSE_FFN_INTER = m5_sw.DENSE_FFN_INTER;
const MOE_NUM_EXPERTS = m5_sw.MOE_NUM_EXPERTS;
const MOE_TOP_K = m5_sw.MOE_TOP_K;
const MOE_LATENT = m5_sw.MOE_LATENT;
const MOE_INTER = m5_sw.MOE_INTER;
const MOE_SHARED_INTER = m5_sw.MOE_SHARED_INTER;
const MOE_ROUTED_SCALE = m5_sw.MOE_ROUTED_SCALE;
const MAX_MOE_TILES = m5_sw.MAX_MOE_TILES;
const GDP_SPLIT_Y = m5_sw.GDP_SPLIT_Y;
const DSA_STRIPE = m5_sw.DSA_STRIPE;
const MAX_CANDS = m5_sw.MAX_CANDS;
const MAX_RESCORE = m5_sw.MAX_RESCORE;
const SDPA_SPLITS = m5_sw.SDPA_SPLITS;

pub fn emitLinear(
    self: *const Mistral5Agx,
    g: *agx_replay.AgxReplayGraph,
    x_va: u64,
    w: DenseLinear,
    y_va: u64,
    extra_va: u64,
    M: u32,
    K: u32,
    S: u32,
    out_mode: u32,
    barrier_after: bool,
) !void {
    const b = self.bar(barrier_after);
    if (w.scale_addr != 0) {
        const a: m5_glsl.Fp8MatmulArgs = .{ .x_addr = x_va, .w_addr = w.addr, .s_addr = w.scale_addr, .y_addr = y_va, .extra_addr = extra_va, .M = M, .K = K, .S = S, .out_mode = out_mode };
        if ((S >= 448 and S < 768 and M >= 1536 and M <= 3072) or (S >= 768 and M >= 9216)) {
            try g.add(self.kernels.fp8_gemm_64x128, .{ (M + 63) / 64, (S + 127) / 128, 1 }, a, b);
        } else if (S >= 64) {
            try g.add(self.kernels.fp8_gemm_64, .{ (M + 63) / 64, (S + 63) / 64, 1 }, a, b);
        } else if (S >= 8) {
            try g.add(self.kernels.fp8_gemm, .{ (M + 63) / 64, (S + 31) / 32, 1 }, a, b);
        } else if (S == 2) {
            try g.add(self.kernels.fp8_gemv_s2, .{ (M + 3) / 4, 1, 1 }, a, b);
        } else if (S == 3 or S == 4) {
            try g.add(self.kernels.fp8_gemv_s4, .{ (M + 3) / 4, 1, 1 }, a, b);
        } else {
            try g.add(self.kernels.fp8_gemv, .{ (M + 3) / 4, S, 1 }, a, b);
        }
    } else {
        const a: m5_glsl.Bf16MatmulArgs = .{ .x_addr = x_va, .w_addr = w.addr, .y_addr = y_va, .extra_addr = extra_va, .M = M, .K = K, .S = S, .out_mode = out_mode };
        if (S >= 8) {
            try g.add(self.kernels.bf16_gemm, .{ (M + 63) / 64, (S + 31) / 32, 1 }, a, b);
        } else if (S >= 2 and S <= 4) {
            try g.add(self.kernels.bf16_gemv_s4, .{ (M + 3) / 4, 1, 1 }, a, b);
        } else {
            try g.add(self.kernels.bf16_gemv, .{ (M + 3) / 4, S, 1 }, a, b);
        }
    }
}

pub fn emitDsaScoreAndTopk(self: *const Mistral5Agx, g: *agx_replay.AgxReplayGraph, S: u32, k_idx_va: u64, pos_va: u64, dsa_wgs_x: u32) !void {
    var q0: u32 = 0;
    while (q0 < S) : (q0 += DSA_STRIPE) {
        const chunk_s: u32 = @min(DSA_STRIPE, S - q0);
        const sc: m5_glsl.DsaScoreArgs = .{
            .q_idx_addr = self.dAddr(self.sl.dsa_q) + @as(u64, q0) * DSA_Q_DIM * 2,
            .k_idx_cache = k_idx_va,
            .w_idx_addr = self.dAddr(self.sl.dsa_w) + @as(u64, q0) * DSA_NH * 4,
            .scores_addr = self.dAddr(self.sl.dsa_scores),
            .pos_addr = pos_va,
            .pos0 = q0,
            .kv_stride = self.max_ctx,
            .S = chunk_s,
            .num_wgs_x = dsa_wgs_x,
        };
        if (S >= 8) try g.add(self.kernels.dsa_score_cm, .{ dsa_wgs_x, (chunk_s + 7) / 8, 1 }, sc, .g13x) else try g.add(self.kernels.dsa_score, .{ dsa_wgs_x, (chunk_s + 3) / 4, 1 }, sc, .g13x);

        const topk_dst = self.dAddr(self.sl.dsa_topk) + @as(u64, q0) * DSA_TOPK * 4;
        if (S <= 4) {
            var a: m5_glsl.DsaTopkArgs = .{
                .scores_addr = self.dAddr(self.sl.dsa_scores),
                .topk_addr = topk_dst,
                .pos_addr = pos_va,
                .tmp_addr = self.dAddr(self.sl.dsa_topk_tmp),
                .pos0 = q0,
                .kv_stride = self.max_ctx,
                .topk = DSA_TOPK,
                .num_wgs_x = 32,
                .phase = 1,
                .shift = 24,
            };
            inline for ([_]u32{ 24, 16, 8, 0 }) |sh| {
                a.phase = 1;
                a.shift = sh;
                try g.add(self.kernels.dsa_topk, .{ 32, chunk_s, 1 }, a, .g13x);
            }
            a.phase = 4;
            a.shift = 0;
            try g.add(self.kernels.dsa_topk, .{ 32, chunk_s, 1 }, a, .g13x);
        } else {
            try g.add(self.kernels.dsa_topk, .{ chunk_s, 1, 1 }, .{
                .scores_addr = self.dAddr(self.sl.dsa_scores),
                .topk_addr = topk_dst,
                .pos_addr = pos_va,
                .pos0 = q0,
                .kv_stride = self.max_ctx,
                .topk = DSA_TOPK,
            }, .g13x);
        }
    }
}

pub fn emitGdpPrefillBody(
    self: *const Mistral5Agx,
    g: *agx_replay.AgxReplayGraph,
    gw: *const GdpWeights,
    gc: *const GdpCachePtrs,
    gc_k1: ?*const GdpCachePtrs,
    gc_k2: ?*const GdpCachePtrs,
    gc_k3: ?*const GdpCachePtrs,
    gc_out: ?*const GdpCachePtrs,
    S: u32,
) !void {
    try g.add(self.kernels.gdp_conv, .{ (GDP_Q_DIM + 255) / 256, 1, 1 }, .{
        .x_addr = self.dAddr(self.sl.q_buf),
        .state_addr = gc.q_conv_va,
        .w_addr = gw.q_conv1d,
        .out_addr = self.dAddr(self.sl.q_conv),
        .C = GDP_Q_DIM,
        .S = S,
        .state_out_addr = if (gc_out) |o| o.q_conv_va else 0,
        .state_keep1_addr = if (gc_k1) |k| k.q_conv_va else 0,
        .state_keep2_addr = if (gc_k2) |k| k.q_conv_va else 0,
        .state_keep3_addr = if (gc_k3) |k| k.q_conv_va else 0,
    }, self.bar(false));
    try g.add(self.kernels.gdp_conv, .{ (GDP_K_DIM + 255) / 256, 1, 1 }, .{
        .x_addr = self.dAddr(self.sl.k_buf),
        .state_addr = gc.k_conv_va,
        .w_addr = gw.k_conv1d,
        .out_addr = self.dAddr(self.sl.k_conv),
        .C = GDP_K_DIM,
        .S = S,
        .state_out_addr = if (gc_out) |o| o.k_conv_va else 0,
        .state_keep1_addr = if (gc_k1) |k| k.k_conv_va else 0,
        .state_keep2_addr = if (gc_k2) |k| k.k_conv_va else 0,
        .state_keep3_addr = if (gc_k3) |k| k.k_conv_va else 0,
    }, self.bar(false));
    try g.add(self.kernels.gdp_conv, .{ (GDP_V_DIM + 255) / 256, 1, 1 }, .{
        .x_addr = self.dAddr(self.sl.v_buf),
        .state_addr = gc.v_conv_va,
        .w_addr = gw.v_conv1d,
        .out_addr = self.dAddr(self.sl.v_conv),
        .C = GDP_V_DIM,
        .S = S,
        .state_out_addr = if (gc_out) |o| o.v_conv_va else 0,
        .state_keep1_addr = if (gc_k1) |k| k.v_conv_va else 0,
        .state_keep2_addr = if (gc_k2) |k| k.v_conv_va else 0,
        .state_keep3_addr = if (gc_k3) |k| k.v_conv_va else 0,
    }, .g13x);

    const use_split = (gc_k1 == null and gc_k2 == null and gc_k3 == null);
    const da: m5_glsl.GdpDeltaH3Args = .{
        .q_addr = self.dAddr(self.sl.q_conv),
        .k_addr = self.dAddr(self.sl.k_conv),
        .v_addr = self.dAddr(self.sl.v_conv),
        .beta_addr = self.dAddr(self.sl.beta_f32),
        .decay_addr = self.dAddr(self.sl.decay_f32),
        .neg_exp_a_addr = gw.neg_exp_a_va,
        .dt_bias_addr = gw.dt_bias_va,
        .z_addr = self.dAddr(self.sl.z_buf),
        .o_norm_addr = gw.o_norm,
        .state_addr = gc.state_va,
        .out_addr = self.dAddr(if (use_split) self.sl.gdp_yg else self.sl.attn_mid),
        .S = S,
        .norm_eps = NORM_EPS,
        .state_out_addr = if (gc_out) |o| o.state_va else 0,
        .state_keep1_addr = if (gc_k1) |k| k.state_va else 0,
        .state_keep2_addr = if (gc_k2) |k| k.state_va else 0,
        .state_keep3_addr = if (gc_k3) |k| k.state_va else 0,
    };
    if (use_split) {
        try g.add(self.kernels.gdp_delta_h3_split, .{ GDP_NH, GDP_SPLIT_Y, 1 }, da, .g13x);
        try g.add(self.kernels.gdp_norm_out, .{ 3, S, 1 }, .{ .yg_addr = self.dAddr(self.sl.gdp_yg), .o_norm_addr = gw.o_norm, .out_addr = self.dAddr(self.sl.attn_mid), .S = S, .norm_eps = NORM_EPS }, .g13x);
    } else {
        try g.add(self.kernels.gdp_delta_h3, .{ GDP_NH, 1, 1 }, da, .g13x);
    }
}

pub fn emitMqaKvAndDsa(self: *const Mistral5Agx, g: *agx_replay.AgxReplayGraph, mqa: *const MqaWeights, ac: *const MqaCachePtrs, S: u32, pos_va: u64, need_sparse: bool, dsa_wgs_x: u32) !void {
    try g.add(self.kernels.kv_store, .{ S, 1, 1 }, .{ .k_in_addr = self.dAddr(self.sl.k_buf), .v_in_addr = self.dAddr(self.sl.v_buf), .k_cache_addr = ac.k_va, .v_cache_addr = ac.v_va, .pos_addr = pos_va, .pos0 = 0, .S = S }, self.bar(false));
    try g.add(self.kernels.layernorm, .{ S, 1, 1 }, .{ .x_addr = self.dAddr(self.sl.dsa_k), .w_addr = mqa.idx_k_norm_w, .b_addr = mqa.idx_k_norm_b, .out_addr = ac.k_idx_va, .pos_addr = pos_va, .dim = DSA_HD, .dst_pos0 = 0, .eps = DSA_EPS }, self.bar(!need_sparse));
    if (need_sparse) {
        try self.emitLinear(g, self.dAddr(self.sl.dsa_q_norm), mqa.idx_wq_b, self.dAddr(self.sl.dsa_q), 0, DSA_Q_DIM, DIM, S, 0, true);
        try self.emitDsaScoreAndTopk(g, S, ac.k_idx_va, pos_va, dsa_wgs_x);
    }
}

pub fn emitMoeRouter(self: *const Mistral5Agx, g: *agx_replay.AgxReplayGraph, S: u32, logits_va: u64, bias_va: u64, idx_va: u64, w_va: u64, barrier_after: bool) !void {
    try g.add(self.kernels.moe_router, .{ S, 1, 1 }, .{
        .logits_f32_addr = logits_va,
        .bias_f32_addr = bias_va,
        .idx_out_addr = idx_va,
        .w_out_addr = w_va,
        .num_experts = MOE_NUM_EXPERTS,
        .top_k = MOE_TOP_K,
        .routed_scale = MOE_ROUTED_SCALE,
    }, self.bar(barrier_after));
}

pub fn emitMoeCombineNorm(self: *const Mistral5Agx, g: *agx_replay.AgxReplayGraph, S: u32, w2_out_va: u64, idx_va: u64, rw_va: u64, norm_va: u64, out_va: u64, barrier_after: bool) !void {
    try g.add(self.kernels.moe_combine_norm, .{ S, 1, 1 }, .{
        .moe_out_addr = w2_out_va,
        .idx_addr = idx_va,
        .rw_addr = rw_va,
        .norm_w_addr = norm_va,
        .out_addr = out_va,
        .M = MOE_LATENT,
        .top_k = MOE_TOP_K,
        .eps = NORM_EPS,
    }, self.bar(barrier_after));
}

pub fn layerOpenNorm(self: *const Mistral5Agx, li: usize) LayerOpenNorm {
    const lw = &self.layers[li];
    const d = lw.desc;
    if (d.kind == .dense_ffn_only) return .{ .norm1_w = lw.ffn_norm, .out1 = self.dAddr(self.sl.x_norm), .r1 = lw.ffn_read };
    const has_sc = (d.kind == .gdp_moe or d.kind == .mqa_moe);
    return .{
        .norm1_w = lw.attn_norm,
        .out1 = self.dAddr(self.sl.x_norm),
        .r1 = lw.attn_read,
        .norm2_w = if (has_sc) lw.moe.shortcut_norm else 0,
        .out2 = if (has_sc) self.dAddr(self.sl.shortcut) else 0,
        .r2 = if (has_sc) lw.moe.shortcut_read else .{ .r = .{ 0.0, 0.0, 0.0 } },
    };
}

pub fn emitOpenNorm(self: *const Mistral5Agx, g: *agx_replay.AgxReplayGraph, S: u32, n: LayerOpenNorm) !void {
    try g.add(self.kernels.wide_read_norm, .{ S, 1, 1 }, .{
        .streams_addr = self.dAddr(self.sl.streams),
        .norm1_w_addr = n.norm1_w,
        .out1_addr = n.out1,
        .norm2_w_addr = n.norm2_w,
        .out2_addr = n.out2,
        .r1_0 = n.r1.r[0],
        .r1_1 = n.r1.r[1],
        .r1_2 = n.r1.r[2],
        .r2_0 = n.r2.r[0],
        .r2_1 = n.r2.r[1],
        .r2_2 = n.r2.r[2],
        .eps = NORM_EPS,
        .dim = DIM,
        .num_streams = NUM_STREAMS,
    }, .g13x);
}

pub fn emitWideWriteMaybeFuse(
    self: *const Mistral5Agx,
    g: *agx_replay.AgxReplayGraph,
    S: u32,
    update1_va: u64,
    update2_va: u64,
    wc: WideWriteCoeff,
    next_norm: ?LayerOpenNorm,
    barrier_after: bool,
) !void {
    const b = self.bar(barrier_after);
    if (next_norm) |nn| {
        try g.add(self.kernels.wide_write_read_norm, .{ S, 1, 1 }, .{
            .streams_addr = self.dAddr(self.sl.streams),
            .update1_addr = update1_va,
            .update2_addr = update2_va,
            .norm1_w_addr = nn.norm1_w,
            .out1_addr = nn.out1,
            .norm2_w_addr = nn.norm2_w,
            .out2_addr = nn.out2,
            .w0 = wc.w[0],
            .w1 = wc.w[1],
            .w2 = wc.w[2],
            .ret0 = wc.ret[0],
            .ret1 = wc.ret[1],
            .ret2 = wc.ret[2],
            .r1_0 = nn.r1.r[0],
            .r1_1 = nn.r1.r[1],
            .r1_2 = nn.r1.r[2],
            .r2_0 = nn.r2.r[0],
            .r2_1 = nn.r2.r[1],
            .r2_2 = nn.r2.r[2],
            .eps = NORM_EPS,
            .dim = DIM,
        }, b);
    } else {
        try g.add(self.kernels.wide_write, .{ S, 1, 1 }, .{
            .streams_addr = self.dAddr(self.sl.streams),
            .update1_addr = update1_va,
            .update2_addr = update2_va,
            .w0 = wc.w[0],
            .w1 = wc.w[1],
            .w2 = wc.w[2],
            .ret0 = wc.ret[0],
            .ret1 = wc.ret[1],
            .ret2 = wc.ret[2],
            .dim = DIM,
            .mode = 0,
        }, b);
    }
}

pub fn emitMtpMix(self: *const Mistral5Agx, g: *agx_replay.AgxReplayGraph, mtp: *const MtpWeights, S: u32, tok_va: u64, h_va: u64, out_eh_va: u64, h_save_va: u64, num_streams: u32, barrier_after: bool) !void {
    try g.add(self.kernels.mtp_mix, .{ S, 1, 1 }, .{
        .emb_w_addr = self.tok_embeddings,
        .tok_ids_addr = tok_va,
        .h_addr = h_va,
        .norm_e_addr = mtp.norm_e,
        .norm_h_addr = mtp.norm_h,
        .out_eh_addr = out_eh_va,
        .h_save_addr = h_save_va,
        .r0 = if (num_streams > 1) self.readout_read.r[0] else 1.0,
        .r1 = if (num_streams > 1) self.readout_read.r[1] else 0.0,
        .r2 = if (num_streams > 1) self.readout_read.r[2] else 0.0,
        .eps = NORM_EPS,
        .dim = DIM,
        .vocab_size = VOCAB,
        .num_streams = num_streams,
        .flags = @intFromBool(self.mtp_swap_eh),
    }, self.bar(barrier_after));
}

// -------------------------------------------------------------------------
// Main forward & MTP graph recorders
// -------------------------------------------------------------------------

pub fn recordForwardGraph(
    self: *const Mistral5Agx,
    g: *agx_replay.AgxReplayGraph,
    S: u32,
    gdp_bank: u2,
    keep_banks: [3]?u2,
    out_bank: ?u2,
    need_sparse: bool,
    num_logits: u32,
    force_full_lm: bool,
) !void {
    const pos_va = self.ioAddr(self.io_layout.cur_pos);
    g.leading_barrier = .g13x;
    try g.add(self.kernels.embed_wide, .{ S, 1, 1 }, .{
        .w_addr = self.tok_embeddings,
        .out_bf16 = self.dAddr(self.sl.streams),
        .tok_ids_addr = self.ioAddr(self.io_layout.tok_ids),
        .tok_id = 0,
        .dim = DIM,
        .vocab_size = VOCAB,
        .tile_count = NUM_STREAMS,
    }, .g13x);

    const use_grouped = (S >= 8);
    const moe_tile_t: u32 = if (S > 512) 32 else 16;
    const tile_cap: u32 = @min(S * MOE_TOP_K, (S * MOE_TOP_K + moe_tile_t - 1) / moe_tile_t + MOE_NUM_EXPERTS);
    std.debug.assert(tile_cap <= MAX_MOE_TILES);
    const launch_tiles = @min(MAX_MOE_TILES, tile_cap);
    const dsa_wgs_x: u32 = @max(@as(u32, 1), @min(@as(u32, 256), (self.max_ctx + 7) / 8));
    const final_fuse_norm: ?LayerOpenNorm = if (num_logits > 0 and num_logits == S and self.num_layers > 0) .{
        .norm1_w = self.output_norm,
        .out1 = self.dAddr(self.sl.x_norm),
        .r1 = self.readout_read,
    } else null;
    if (self.num_layers > 0) try self.emitOpenNorm(g, S, self.layerOpenNorm(0));

    for (0..self.num_layers) |li| {
        const lw = &self.layers[li];
        const d = lw.desc;
        const next_layer_norm: ?LayerOpenNorm = if (li + 1 < self.num_layers) self.layerOpenNorm(li + 1) else final_fuse_norm;
        const interleave_moe = (S <= 4) and (d.kind == .gdp_moe or d.kind == .mqa_moe);

        if (d.kind == .gdp_only or d.kind == .gdp_moe) {
            const gi: usize = @intCast(d.gdp_idx);
            const gc = &self.gdp_caches[gdp_bank][gi];
            const gc_k1: ?*const GdpCachePtrs = if (keep_banks[0]) |kb| &self.gdp_caches[kb][gi] else null;
            const gc_k2: ?*const GdpCachePtrs = if (keep_banks[1]) |kb| &self.gdp_caches[kb][gi] else null;
            const gc_k3: ?*const GdpCachePtrs = if (keep_banks[2]) |kb| &self.gdp_caches[kb][gi] else null;
            const gc_out: ?*const GdpCachePtrs = if (out_bank) |ob| &self.gdp_caches[ob][gi] else null;
            const gw = &lw.gdp;
            const moe = &lw.moe;

            try self.emitLinear(g, self.dAddr(self.sl.x_norm), gw.wq, self.dAddr(self.sl.q_buf), 0, GDP_Q_DIM, DIM, S, 0, false);
            try self.emitLinear(g, self.dAddr(self.sl.x_norm), gw.wk, self.dAddr(self.sl.k_buf), 0, GDP_K_DIM, DIM, S, 0, false);
            try self.emitLinear(g, self.dAddr(self.sl.x_norm), gw.wv, self.dAddr(self.sl.v_buf), 0, GDP_V_DIM, DIM, S, 0, false);
            try self.emitLinear(g, self.dAddr(self.sl.x_norm), gw.wo_gate, self.dAddr(self.sl.z_buf), 0, GDP_O_DIM, DIM, S, 0, false);
            try self.emitLinear(g, self.dAddr(self.sl.x_norm), gw.w_beta, self.dAddr(self.sl.beta_f32), 0, GDP_BETA_DIM, DIM, S, 2, false);
            try self.emitLinear(g, self.dAddr(self.sl.x_norm), gw.w_decay, self.dAddr(self.sl.decay_f32), 0, GDP_NH, DIM, S, 2, !interleave_moe);
            if (interleave_moe) {
                try self.emitLinear(g, self.dAddr(self.sl.shortcut), moe.gate_w, self.dAddr(self.sl.dec_moe_logits), 0, MOE_NUM_EXPERTS, DIM, S, 2, false);
                try self.emitLinear(g, self.dAddr(self.sl.shortcut), moe.down_proj, self.dAddr(self.sl.dec_lat_in), 0, MOE_LATENT, DIM, S, 0, true);
            }

            const mixer_next: ?LayerOpenNorm = if (d.kind == .gdp_moe) .{ .norm1_w = lw.ffn_norm, .out1 = self.dAddr(self.sl.x_norm), .r1 = lw.ffn_read } else next_layer_norm;
            if (S <= 4) {
                if (interleave_moe) try self.emitMoeRouter(g, S, self.dAddr(self.sl.dec_moe_logits), moe.router_biases, self.dAddr(self.sl.dec_moe_idx), self.dAddr(self.sl.dec_moe_w), false);
                try g.add(self.kernels.gdp_conv_delta_h3, .{ GDP_NH, 1, 1 }, .{
                    .q_addr = self.dAddr(self.sl.q_buf),
                    .k_addr = self.dAddr(self.sl.k_buf),
                    .v_addr = self.dAddr(self.sl.v_buf),
                    .beta_addr = self.dAddr(self.sl.beta_f32),
                    .decay_addr = self.dAddr(self.sl.decay_f32),
                    .neg_exp_a_addr = gw.neg_exp_a_va,
                    .dt_bias_addr = gw.dt_bias_va,
                    .z_addr = self.dAddr(self.sl.z_buf),
                    .o_norm_addr = gw.o_norm,
                    .state_addr = gc.state_va,
                    .out_addr = self.dAddr(self.sl.attn_mid),
                    .q_conv_w_addr = gw.q_conv1d,
                    .k_conv_w_addr = gw.k_conv1d,
                    .v_conv_w_addr = gw.v_conv1d,
                    .conv_state_addr = gc.q_conv_va,
                    .conv_out_addr = if (gc_out) |o| o.q_conv_va else 0,
                    .conv_keep1_addr = if (gc_k1) |k| k.q_conv_va else 0,
                    .conv_keep2_addr = if (gc_k2) |k| k.q_conv_va else 0,
                    .conv_keep3_addr = if (gc_k3) |k| k.q_conv_va else 0,
                    .state_out_addr = if (gc_out) |o| o.state_va else 0,
                    .state_keep1_addr = if (gc_k1) |k| k.state_va else 0,
                    .state_keep2_addr = if (gc_k2) |k| k.state_va else 0,
                    .state_keep3_addr = if (gc_k3) |k| k.state_va else 0,
                    .S = S,
                    .norm_eps = NORM_EPS,
                }, .g13x);
                try self.emitLinear(g, self.dAddr(self.sl.attn_mid), gw.wo, self.dAddr(self.sl.attn_out), 0, DIM, GDP_O_DIM, S, 0, !interleave_moe);
                if (interleave_moe) {
                    try g.add(self.kernels.mxfp4_moe_w1, .{ MOE_INTER / 32, MOE_TOP_K, S }, .{ .x_addr = self.dAddr(self.sl.dec_lat_in), .experts_base_va = moe.experts_base_va, .idx_addr = self.dAddr(self.sl.dec_moe_idx), .out_addr = self.dAddr(self.sl.dec_moe_mid), .H = MOE_INTER, .K = MOE_LATENT, .top_k = MOE_TOP_K }, .g13x);
                }
                try self.emitWideWriteMaybeFuse(g, S, self.dAddr(self.sl.attn_out), 0, lw.attn_write, mixer_next, !interleave_moe);
                if (interleave_moe) {
                    try g.add(self.kernels.mxfp4_moe_w2, .{ MOE_LATENT / 4, MOE_TOP_K, S }, .{ .mid_addr = self.dAddr(self.sl.dec_moe_mid), .experts_base_va = moe.experts_base_va, .idx_addr = self.dAddr(self.sl.dec_moe_idx), .rw_addr = self.dAddr(self.sl.dec_moe_w), .out_addr = self.dAddr(self.sl.dec_moe_w2_out), .M = MOE_LATENT, .K = MOE_INTER, .top_k = MOE_TOP_K, .out_f32 = 2 }, .g13x);
                }
            } else {
                try self.emitGdpPrefillBody(g, gw, gc, gc_k1, gc_k2, gc_k3, gc_out, S);
                try self.emitLinear(g, self.dAddr(self.sl.attn_mid), gw.wo, self.dAddr(self.sl.attn_out), 0, DIM, GDP_O_DIM, S, 0, true);
                try self.emitWideWriteMaybeFuse(g, S, self.dAddr(self.sl.attn_out), 0, lw.attn_write, mixer_next, true);
            }
        } else if (d.kind == .mqa_moe) {
            const ac = &self.mqa_caches[@intCast(d.mqa_idx)];
            const mqa = &lw.mqa;
            const moe = &lw.moe;

            try self.emitLinear(g, self.dAddr(self.sl.x_norm), mqa.wq, self.dAddr(self.sl.q_buf), 0, MQA_Q_DIM, DIM, S, 0, false);
            try self.emitLinear(g, self.dAddr(self.sl.x_norm), mqa.wk, self.dAddr(self.sl.k_buf), 0, MQA_KV_DIM, DIM, S, 0, false);
            try self.emitLinear(g, self.dAddr(self.sl.x_norm), mqa.wv, self.dAddr(self.sl.v_buf), 0, MQA_KV_DIM, DIM, S, 0, false);
            try self.emitLinear(g, self.dAddr(self.sl.x_norm), mqa.idx_wk, self.dAddr(self.sl.dsa_k), 0, DSA_HD, DIM, S, 0, !need_sparse and !interleave_moe);
            if (need_sparse) {
                try g.add(self.kernels.layernorm, .{ S, 1, 1 }, .{ .x_addr = self.dAddr(self.sl.x_norm), .w_addr = mqa.idx_q_norm_w, .b_addr = mqa.idx_q_norm_b, .out_addr = self.dAddr(self.sl.dsa_q_norm), .dim = DIM, .dst_pos0 = 0, .eps = DSA_EPS }, self.bar(false));
                try self.emitLinear(g, self.dAddr(self.sl.x_norm), mqa.idx_weights_proj, self.dAddr(self.sl.dsa_w), 0, DSA_NH, DIM, S, 2, !interleave_moe);
            }
            if (interleave_moe) {
                try self.emitLinear(g, self.dAddr(self.sl.shortcut), moe.gate_w, self.dAddr(self.sl.dec_moe_logits), 0, MOE_NUM_EXPERTS, DIM, S, 2, false);
                try self.emitLinear(g, self.dAddr(self.sl.shortcut), moe.down_proj, self.dAddr(self.sl.dec_lat_in), 0, MOE_LATENT, DIM, S, 0, true);
                try self.emitMoeRouter(g, S, self.dAddr(self.sl.dec_moe_logits), moe.router_biases, self.dAddr(self.sl.dec_moe_idx), self.dAddr(self.sl.dec_moe_w), false);
            }
            try self.emitMqaKvAndDsa(g, mqa, ac, S, pos_va, need_sparse, dsa_wgs_x);

            const ffn_open: LayerOpenNorm = .{ .norm1_w = lw.ffn_norm, .out1 = self.dAddr(self.sl.x_norm), .r1 = lw.ffn_read };
            if (S <= 4) {
                var sdpa: m5_glsl.SparseMqaSdpaArgs = .{
                    .q_addr = self.dAddr(self.sl.q_buf),
                    .k_cache_addr = ac.k_va,
                    .v_cache_addr = ac.v_va,
                    .topk_addr = if (need_sparse) self.dAddr(self.sl.dsa_topk) else 0,
                    .out_addr = self.dAddr(self.sl.attn_mid),
                    .pos_addr = pos_va,
                    .split_addr = self.dAddr(self.sl.sdpa_split),
                    .pos0 = 0,
                    .topk = DSA_TOPK,
                    .scale = MQA_SCALE,
                    .num_splits = SDPA_SPLITS,
                    .phase = 0,
                };
                try g.add(self.kernels.sparse_mqa_sdpa, .{ SDPA_SPLITS, S, 1 }, sdpa, self.bar(false));
                try g.add(self.kernels.mxfp4_moe_w1, .{ MOE_INTER / 32, MOE_TOP_K, S }, .{ .x_addr = self.dAddr(self.sl.dec_lat_in), .experts_base_va = moe.experts_base_va, .idx_addr = self.dAddr(self.sl.dec_moe_idx), .out_addr = self.dAddr(self.sl.dec_moe_mid), .H = MOE_INTER, .K = MOE_LATENT, .top_k = MOE_TOP_K }, .g13x);
                sdpa.phase = 1;
                try g.add(self.kernels.sparse_mqa_sdpa, .{ S, 1, 1 }, sdpa, self.bar(false));
                try g.add(self.kernels.mxfp4_moe_w2, .{ MOE_LATENT / 4, MOE_TOP_K, S }, .{ .mid_addr = self.dAddr(self.sl.dec_moe_mid), .experts_base_va = moe.experts_base_va, .idx_addr = self.dAddr(self.sl.dec_moe_idx), .rw_addr = self.dAddr(self.sl.dec_moe_w), .out_addr = self.dAddr(self.sl.dec_moe_w2_out), .M = MOE_LATENT, .K = MOE_INTER, .top_k = MOE_TOP_K, .out_f32 = 2 }, .g13x);
                try self.emitMoeCombineNorm(g, S, self.dAddr(self.sl.dec_moe_w2_out), self.dAddr(self.sl.dec_moe_idx), self.dAddr(self.sl.dec_moe_w), moe.routed_norm, self.dAddr(self.sl.dec_lat_norm), false);
                try self.emitLinear(g, self.dAddr(self.sl.attn_mid), mqa.wo, self.dAddr(self.sl.attn_out), 0, DIM, MQA_Q_DIM, S, 0, true);
                try self.emitWideWriteMaybeFuse(g, S, self.dAddr(self.sl.attn_out), 0, lw.attn_write, ffn_open, false);
                try self.emitLinear(g, self.dAddr(self.sl.dec_lat_norm), moe.up_proj, self.dAddr(self.sl.dec_routed_out), 0, DIM, MOE_LATENT, S, 0, true);
            } else {
                try g.add(self.kernels.sparse_mqa_sdpa_cm, .{ S, 1, 1 }, .{
                    .q_addr = self.dAddr(self.sl.q_buf),
                    .k_cache_addr = ac.k_va,
                    .v_cache_addr = ac.v_va,
                    .topk_addr = if (need_sparse) self.dAddr(self.sl.dsa_topk) else 0,
                    .out_addr = self.dAddr(self.sl.attn_mid),
                    .pos_addr = pos_va,
                    .pos0 = 0,
                    .topk = DSA_TOPK,
                    .scale = MQA_SCALE,
                    .num_splits = 1,
                    .phase = 0,
                }, .g13x);
                try self.emitLinear(g, self.dAddr(self.sl.attn_mid), mqa.wo, self.dAddr(self.sl.attn_out), 0, DIM, MQA_Q_DIM, S, 0, true);
                try self.emitWideWriteMaybeFuse(g, S, self.dAddr(self.sl.attn_out), 0, lw.attn_write, ffn_open, true);
            }
        }

        // FFN / MoE Sublayer
        if (d.kind == .dense_ffn_only) {
            try self.emitLinear(g, self.dAddr(self.sl.x_norm), lw.dense_ffn.w1, self.dAddr(self.sl.ffn_mid), 0, DENSE_FFN_INTER, DIM, S, 1, true);
            try self.emitLinear(g, self.dAddr(self.sl.ffn_mid), lw.dense_ffn.w2, self.dAddr(self.sl.sh_out), 0, DIM, DENSE_FFN_INTER, S, 0, true);
            try self.emitWideWriteMaybeFuse(g, S, self.dAddr(self.sl.sh_out), 0, lw.ffn_write, next_layer_norm, true);
        } else if (interleave_moe) {
            const moe = &lw.moe;
            if (d.kind == .gdp_moe) {
                try self.emitMoeCombineNorm(g, S, self.dAddr(self.sl.dec_moe_w2_out), self.dAddr(self.sl.dec_moe_idx), self.dAddr(self.sl.dec_moe_w), moe.routed_norm, self.dAddr(self.sl.dec_lat_norm), false);
                try self.emitLinear(g, self.dAddr(self.sl.x_norm), moe.sh_w1, self.dAddr(self.sl.ffn_mid), 0, MOE_SHARED_INTER, DIM, S, 1, true);
                try self.emitLinear(g, self.dAddr(self.sl.dec_lat_norm), moe.up_proj, self.dAddr(self.sl.dec_routed_out), 0, DIM, MOE_LATENT, S, 0, false);
                try self.emitLinear(g, self.dAddr(self.sl.ffn_mid), moe.sh_w2, self.dAddr(self.sl.sh_out), 0, DIM, MOE_SHARED_INTER, S, 0, true);
            } else {
                try self.emitLinear(g, self.dAddr(self.sl.x_norm), moe.sh_w1, self.dAddr(self.sl.ffn_mid), 0, MOE_SHARED_INTER, DIM, S, 1, true);
                try self.emitLinear(g, self.dAddr(self.sl.ffn_mid), moe.sh_w2, self.dAddr(self.sl.sh_out), 0, DIM, MOE_SHARED_INTER, S, 0, true);
            }
            try self.emitWideWriteMaybeFuse(g, S, self.dAddr(self.sl.sh_out), self.dAddr(self.sl.dec_routed_out), lw.ffn_write, next_layer_norm, true);
        } else if (d.kind == .gdp_moe or d.kind == .mqa_moe) {
            const moe = &lw.moe;
            try self.emitLinear(g, self.dAddr(self.sl.shortcut), moe.gate_w, self.dAddr(self.sl.moe_logits), 0, MOE_NUM_EXPERTS, DIM, S, 2, false);
            try self.emitLinear(g, self.dAddr(self.sl.shortcut), moe.down_proj, self.dAddr(self.sl.lat_in), 0, MOE_LATENT, DIM, S, 0, false);
            try self.emitLinear(g, self.dAddr(self.sl.x_norm), moe.sh_w1, self.dAddr(self.sl.ffn_mid), 0, MOE_SHARED_INTER, DIM, S, 1, true);
            try self.emitMoeRouter(g, S, self.dAddr(self.sl.moe_logits), moe.router_biases, self.dAddr(self.sl.moe_idx), self.dAddr(self.sl.moe_w), false);
            try self.emitLinear(g, self.dAddr(self.sl.ffn_mid), moe.sh_w2, self.dAddr(self.sl.sh_out), 0, DIM, MOE_SHARED_INTER, S, 0, true);

            if (use_grouped) {
                try g.add(self.kernels.moe_group, .{ 1, 1, 1 }, .{
                    .idx_addr = self.dAddr(self.sl.moe_idx),
                    .tile_expert_addr = self.dAddr(self.sl.tile_expert),
                    .tile_count_addr = self.dAddr(self.sl.tile_count),
                    .tile_sk_addr = self.dAddr(self.sl.tile_sk),
                    .num_tiles_addr = self.dAddr(self.sl.num_tiles),
                    .total_pairs = S * MOE_TOP_K,
                    .max_tiles = MAX_MOE_TILES,
                    .tile_t = moe_tile_t,
                }, .g13x);
                try g.add(if (moe_tile_t == 32) self.kernels.mxfp4_moe_w1_grouped_t32 else self.kernels.mxfp4_moe_w1_grouped, .{ (MOE_INTER + 127) / 128, launch_tiles, 1 }, .{
                    .x_addr = self.dAddr(self.sl.lat_in),
                    .experts_base_va = moe.experts_base_va,
                    .tile_expert_addr = self.dAddr(self.sl.tile_expert),
                    .tile_count_addr = self.dAddr(self.sl.tile_count),
                    .tile_sk_addr = self.dAddr(self.sl.tile_sk),
                    .num_tiles_addr = self.dAddr(self.sl.num_tiles),
                    .out_addr = self.dAddr(self.sl.moe_mid),
                    .H = MOE_INTER,
                    .K = MOE_LATENT,
                }, .g13x);
                try g.add(if (moe_tile_t == 32) self.kernels.mxfp4_moe_w2_grouped_t32 else self.kernels.mxfp4_moe_w2_grouped, .{ (MOE_LATENT + 127) / 128, launch_tiles, 1 }, .{
                    .mid_addr = self.dAddr(self.sl.moe_mid),
                    .experts_base_va = moe.experts_base_va,
                    .tile_expert_addr = self.dAddr(self.sl.tile_expert),
                    .tile_count_addr = self.dAddr(self.sl.tile_count),
                    .tile_sk_addr = self.dAddr(self.sl.tile_sk),
                    .num_tiles_addr = self.dAddr(self.sl.num_tiles),
                    .out_addr = self.dAddr(self.sl.moe_w2_out),
                    .M = MOE_LATENT,
                    .K = MOE_INTER,
                }, .g13x);
            } else {
                try g.add(self.kernels.mxfp4_moe_w1, .{ MOE_INTER / 32, MOE_TOP_K, S }, .{ .x_addr = self.dAddr(self.sl.lat_in), .experts_base_va = moe.experts_base_va, .idx_addr = self.dAddr(self.sl.moe_idx), .out_addr = self.dAddr(self.sl.moe_mid), .H = MOE_INTER, .K = MOE_LATENT, .top_k = MOE_TOP_K }, .g13x);
                try g.add(self.kernels.mxfp4_moe_w2, .{ MOE_LATENT / 4, MOE_TOP_K, S }, .{ .mid_addr = self.dAddr(self.sl.moe_mid), .experts_base_va = moe.experts_base_va, .idx_addr = self.dAddr(self.sl.moe_idx), .rw_addr = self.dAddr(self.sl.moe_w), .out_addr = self.dAddr(self.sl.moe_w2_out), .M = MOE_LATENT, .K = MOE_INTER, .top_k = MOE_TOP_K, .out_f32 = 2 }, .g13x);
            }
            try self.emitMoeCombineNorm(g, S, self.dAddr(self.sl.moe_w2_out), self.dAddr(self.sl.moe_idx), self.dAddr(self.sl.moe_w), moe.routed_norm, self.dAddr(self.sl.lat_norm), true);
            try self.emitLinear(g, self.dAddr(self.sl.lat_norm), moe.up_proj, self.dAddr(self.sl.routed_out), 0, DIM, MOE_LATENT, S, 0, true);
            try self.emitWideWriteMaybeFuse(g, S, self.dAddr(self.sl.sh_out), self.dAddr(self.sl.routed_out), lw.ffn_write, next_layer_norm, true);
        }
    }

    if (num_logits == 0) return;

    if (final_fuse_norm == null) {
        const base_va = if (num_logits > 1) self.dAddr(self.sl.streams) else self.dAddr(self.sl.streams) + @as(u64, S - 1) * NUM_STREAMS * DIM * 2;
        try g.add(self.kernels.wide_read_norm, .{ num_logits, 1, 1 }, .{
            .streams_addr = base_va,
            .norm1_w_addr = self.output_norm,
            .out1_addr = self.dAddr(self.sl.x_norm),
            .r1_0 = self.readout_read.r[0],
            .r1_1 = self.readout_read.r[1],
            .r1_2 = self.readout_read.r[2],
            .eps = NORM_EPS,
            .dim = DIM,
            .num_streams = NUM_STREAMS,
        }, .g13x);
    }

    if (self.usesTwoStageLmHead(num_logits) and !force_full_lm) {
        const ovf_va = self.ioAddr(self.io_layout.lm_overflow);
        const delta_va = self.ioAddr(self.io_layout.cand_delta);
        var csf: m5_glsl.LmCsFilterArgs = .{
            .x_addr = self.dAddr(self.sl.x_norm),
            .x_save_addr = self.dAddr(self.sl.lm_x_save),
            .logits_fp8_addr = self.logits_buf.gpu_va,
            .err_coeff_addr = self.lm_err_coeff_va,
            .part_lb_addr = self.dAddr(self.sl.lm_part_lb),
            .max_lb_addr = self.dAddr(self.sl.lm_max_lb),
            .x_norm_addr = self.dAddr(self.sl.lm_x_norm),
            .rescore_cnt_addr = self.dAddr(self.sl.lm_rescore_cnt),
            .rescore_ids_addr = self.dAddr(self.sl.lm_rescore_ids),
            .overflow_addr = ovf_va,
            .delta_addr = delta_va,
            .vocab_size = VOCAB,
            .K = DIM,
            .max_rescore = MAX_RESCORE,
            .phase = 0,
            .num_wgs_x = 256,
            .delta = 0.0,
        };
        try g.add(self.kernels.lm_cs_filter, .{ 1, num_logits, 1 }, csf, self.bar(false));
        try self.emitLinear(g, self.dAddr(self.sl.x_norm), self.lm_fp8_weight, self.logits_buf.gpu_va, ovf_va, VOCAB, DIM, num_logits, 5, true);
        csf.phase = 1;
        try g.add(self.kernels.lm_cs_filter, .{ 256, num_logits, 1 }, csf, .g13x);
        csf.phase = 3;
        try g.add(self.kernels.lm_cs_filter, .{ 256, num_logits, 1 }, csf, .g13x);

        var rsc: m5_glsl.LmBf16RescoreArgs = .{
            .x_addr = self.dAddr(self.sl.x_norm),
            .w_addr = self.output_weight.addr,
            .rescore_cnt_addr = self.dAddr(self.sl.lm_rescore_cnt),
            .rescore_ids_addr = self.dAddr(self.sl.lm_rescore_ids),
            .rescore_vals_addr = self.dAddr(self.sl.lm_rescore_vals),
            .out_tok_addr = self.ioAddr(self.io_layout.out_tok),
            .out_val_addr = self.ioAddr(self.io_layout.out_val),
            .cand_cnt_addr = self.ioAddr(self.io_layout.cand_cnt),
            .cand_ids_addr = self.ioAddr(self.io_layout.cand_ids),
            .cand_vals_addr = self.ioAddr(self.io_layout.cand_vals),
            .overflow_addr = ovf_va,
            .delta_addr = delta_va,
            .K = DIM,
            .S = num_logits,
            .max_rescore = MAX_RESCORE,
            .max_cands = MAX_CANDS,
            .phase = 0,
            .delta = 0.0,
        };
        try g.add(self.kernels.lm_bf16_rescore, .{ MAX_RESCORE / 4, num_logits, 1 }, rsc, .g13x);
        rsc.phase = 1;
        try g.add(self.kernels.lm_bf16_rescore, .{ 1, num_logits, 1 }, rsc, .g13x);
    } else {
        try self.emitLinear(g, self.dAddr(self.sl.x_norm), self.output_weight, self.logits_buf.gpu_va, 0, VOCAB, DIM, num_logits, 2, true);
        for (0..num_logits) |slot| {
            const slot_logits_va = self.logits_buf.gpu_va + @as(u64, slot) * VOCAB * 4;
            const slot_val_va = self.ioAddr(self.io_layout.out_val) + @as(u64, slot) * 4;
            const slot_cnt_va = self.ioAddr(self.io_layout.cand_cnt) + @as(u64, slot) * 4;
            var am: m5_glsl.ArgmaxF32Args = .{
                .logits_f32 = slot_logits_va,
                .part_val_addr = self.dAddr(self.sl.argmax_part_v),
                .part_idx_addr = self.dAddr(self.sl.argmax_part_i),
                .out_tok_addr = self.ioAddr(self.io_layout.out_tok) + @as(u64, slot) * 4,
                .out_val_addr = slot_val_va,
                .cand_cnt_addr = slot_cnt_va,
                .vocab_size = VOCAB,
                .phase = 0,
                .num_wgs_x = 256,
            };
            try g.add(self.kernels.argmax_f32, .{ 256, 1, 1 }, am, .g13x);
            am.phase = 1;
            try g.add(self.kernels.argmax_f32, .{ 1, 1, 1 }, am, .g13x);
            try g.add(self.kernels.cand_compact_f32, .{ 256, 1, 1 }, .{
                .logits_f32 = slot_logits_va,
                .out_val_addr = slot_val_va,
                .cand_cnt_addr = slot_cnt_va,
                .cand_ids_addr = self.ioAddr(self.io_layout.cand_ids) + @as(u64, slot) * MAX_CANDS * 4,
                .cand_vals_addr = self.ioAddr(self.io_layout.cand_vals) + @as(u64, slot) * MAX_CANDS * 4,
                .delta_addr = self.ioAddr(self.io_layout.cand_delta),
                .vocab_size = VOCAB,
                .max_cands = MAX_CANDS,
                .delta = 0.0,
                .num_wgs_x = 256,
            }, .g13x);
        }
    }
}

pub fn recordMtpCore(self: *const Mistral5Agx, g: *agx_replay.AgxReplayGraph, mtp: *const MtpWeights, S: u32, need_sparse: bool, compute_draft: bool) !void {
    return recordMtpCoreAt(self, g, mtp, S, self.ioAddr(self.io_layout.mtp_pos), need_sparse, compute_draft, self.ioAddr(self.io_layout.mtp_draft_tok), self.ioAddr(self.io_layout.mtp_draft_val));
}

pub fn recordMtpCoreAt(
    self: *const Mistral5Agx,
    g: *agx_replay.AgxReplayGraph,
    mtp: *const MtpWeights,
    S: u32,
    mtp_pos_va: u64,
    need_sparse: bool,
    compute_draft: bool,
    out_tok_va: u64,
    out_val_va: u64,
) !void {
    const dsa_wgs_x: u32 = @max(@as(u32, 1), @min(@as(u32, 256), (self.max_ctx + 7) / 8));
    try self.emitLinear(g, self.dAddr(self.sl.mtp_eh), mtp.eh_linear, self.dAddr(self.sl.mtp_x), 0, DIM, DIM * 2, S, 0, true);
    try g.add(self.kernels.wide_read_norm, .{ S, 1, 1 }, .{
        .streams_addr = self.dAddr(self.sl.mtp_x),
        .norm1_w_addr = mtp.attn_norm,
        .out1_addr = self.dAddr(self.sl.x_norm),
        .norm2_w_addr = if (compute_draft) mtp.moe.shortcut_norm else 0,
        .out2_addr = if (compute_draft) self.dAddr(self.sl.shortcut) else 0,
        .eps = NORM_EPS,
        .dim = DIM,
        .num_streams = 1,
    }, .g13x);

    const mqa = &mtp.mqa;
    const ac = &mtp.kv_cache;
    const moe = &mtp.moe;
    const interleave_mtp = (S <= 4) and compute_draft;
    const last_off = @as(u64, S - 1) * DIM * 2;
    const last_sc = self.dAddr(self.sl.shortcut) + last_off;

    if (compute_draft) try self.emitLinear(g, self.dAddr(self.sl.x_norm), mqa.wq, self.dAddr(self.sl.q_buf), 0, MQA_Q_DIM, DIM, S, 0, false);
    try self.emitLinear(g, self.dAddr(self.sl.x_norm), mqa.wk, self.dAddr(self.sl.k_buf), 0, MQA_KV_DIM, DIM, S, 0, false);
    try self.emitLinear(g, self.dAddr(self.sl.x_norm), mqa.wv, self.dAddr(self.sl.v_buf), 0, MQA_KV_DIM, DIM, S, 0, false);
    try self.emitLinear(g, self.dAddr(self.sl.x_norm), mqa.idx_wk, self.dAddr(self.sl.dsa_k), 0, DSA_HD, DIM, S, 0, !(compute_draft and need_sparse) and !interleave_mtp);

    if (compute_draft and need_sparse) {
        try g.add(self.kernels.layernorm, .{ S, 1, 1 }, .{ .x_addr = self.dAddr(self.sl.x_norm), .w_addr = mqa.idx_q_norm_w, .b_addr = mqa.idx_q_norm_b, .out_addr = self.dAddr(self.sl.dsa_q_norm), .dim = DIM, .dst_pos0 = 0, .eps = DSA_EPS }, self.bar(false));
        try self.emitLinear(g, self.dAddr(self.sl.x_norm), mqa.idx_weights_proj, self.dAddr(self.sl.dsa_w), 0, DSA_NH, DIM, S, 2, !interleave_mtp);
    }
    if (interleave_mtp) {
        try self.emitLinear(g, last_sc, moe.gate_w, self.dAddr(self.sl.dec_moe_logits), 0, MOE_NUM_EXPERTS, DIM, 1, 2, false);
        try self.emitLinear(g, last_sc, moe.down_proj, self.dAddr(self.sl.dec_lat_in), 0, MOE_LATENT, DIM, 1, 0, true);
        try self.emitMoeRouter(g, 1, self.dAddr(self.sl.dec_moe_logits), moe.router_biases, self.dAddr(self.sl.dec_moe_idx), self.dAddr(self.sl.dec_moe_w), false);
    }

    if (!compute_draft) {
        try g.add(self.kernels.kv_store, .{ S, 1, 1 }, .{ .k_in_addr = self.dAddr(self.sl.k_buf), .v_in_addr = self.dAddr(self.sl.v_buf), .k_cache_addr = ac.k_va, .v_cache_addr = ac.v_va, .pos_addr = mtp_pos_va, .pos0 = 0, .S = S }, self.bar(false));
        try g.add(self.kernels.layernorm, .{ S, 1, 1 }, .{ .x_addr = self.dAddr(self.sl.dsa_k), .w_addr = mqa.idx_k_norm_w, .b_addr = mqa.idx_k_norm_b, .out_addr = ac.k_idx_va, .pos_addr = mtp_pos_va, .dim = DSA_HD, .dst_pos0 = 0, .eps = DSA_EPS }, .g13x);
        return;
    }
    try self.emitMqaKvAndDsa(g, mqa, ac, S, mtp_pos_va, need_sparse, dsa_wgs_x);

    const routed_va = if (interleave_mtp) self.dAddr(self.sl.dec_routed_out) else self.dAddr(self.sl.routed_out);
    if (interleave_mtp) {
        var sdpa: m5_glsl.SparseMqaSdpaArgs = .{
            .q_addr = self.dAddr(self.sl.q_buf),
            .k_cache_addr = ac.k_va,
            .v_cache_addr = ac.v_va,
            .topk_addr = if (need_sparse) self.dAddr(self.sl.dsa_topk) else 0,
            .out_addr = self.dAddr(self.sl.attn_mid),
            .pos_addr = mtp_pos_va,
            .split_addr = self.dAddr(self.sl.sdpa_split),
            .pos0 = 0,
            .topk = DSA_TOPK,
            .scale = MQA_SCALE,
            .num_splits = SDPA_SPLITS,
            .phase = 0,
        };
        try g.add(self.kernels.sparse_mqa_sdpa, .{ SDPA_SPLITS, S, 1 }, sdpa, self.bar(false));
        try g.add(self.kernels.mxfp4_moe_w1, .{ MOE_INTER / 32, MOE_TOP_K, 1 }, .{ .x_addr = self.dAddr(self.sl.dec_lat_in), .experts_base_va = moe.experts_base_va, .idx_addr = self.dAddr(self.sl.dec_moe_idx), .out_addr = self.dAddr(self.sl.dec_moe_mid), .H = MOE_INTER, .K = MOE_LATENT, .top_k = MOE_TOP_K }, .g13x);
        sdpa.phase = 1;
        try g.add(self.kernels.sparse_mqa_sdpa, .{ S, 1, 1 }, sdpa, self.bar(false));
        try g.add(self.kernels.mxfp4_moe_w2, .{ MOE_LATENT / 4, MOE_TOP_K, 1 }, .{ .mid_addr = self.dAddr(self.sl.dec_moe_mid), .experts_base_va = moe.experts_base_va, .idx_addr = self.dAddr(self.sl.dec_moe_idx), .rw_addr = self.dAddr(self.sl.dec_moe_w), .out_addr = self.dAddr(self.sl.dec_moe_w2_out), .M = MOE_LATENT, .K = MOE_INTER, .top_k = MOE_TOP_K, .out_f32 = 2 }, .g13x);
        try self.emitMoeCombineNorm(g, 1, self.dAddr(self.sl.dec_moe_w2_out), self.dAddr(self.sl.dec_moe_idx), self.dAddr(self.sl.dec_moe_w), moe.routed_norm, self.dAddr(self.sl.dec_lat_norm), false);
        try self.emitLinear(g, self.dAddr(self.sl.attn_mid), mqa.wo, self.dAddr(self.sl.attn_out), 0, DIM, MQA_Q_DIM, S, 0, true);
        try g.add(self.kernels.wide_write, .{ S, 1, 1 }, .{ .streams_addr = self.dAddr(self.sl.mtp_x), .update1_addr = self.dAddr(self.sl.attn_out), .dim = DIM, .mode = 1 }, self.bar(false));
        try self.emitLinear(g, self.dAddr(self.sl.dec_lat_norm), moe.up_proj, routed_va, 0, DIM, MOE_LATENT, 1, 0, true);
        try g.add(self.kernels.wide_read_norm, .{ 1, 1, 1 }, .{ .streams_addr = self.dAddr(self.sl.mtp_x) + last_off, .norm1_w_addr = mtp.ffn_norm, .out1_addr = self.dAddr(self.sl.x_norm), .eps = NORM_EPS, .dim = DIM, .num_streams = 1 }, .g13x);
        try self.emitLinear(g, self.dAddr(self.sl.x_norm), moe.sh_w1, self.dAddr(self.sl.ffn_mid), 0, MOE_SHARED_INTER, DIM, 1, 1, true);
        try self.emitLinear(g, self.dAddr(self.sl.ffn_mid), moe.sh_w2, self.dAddr(self.sl.sh_out), 0, DIM, MOE_SHARED_INTER, 1, 0, true);
    } else {
        try g.add(self.kernels.sparse_mqa_sdpa, .{ S, 1, 1 }, .{
            .q_addr = self.dAddr(self.sl.q_buf),
            .k_cache_addr = ac.k_va,
            .v_cache_addr = ac.v_va,
            .topk_addr = if (need_sparse) self.dAddr(self.sl.dsa_topk) else 0,
            .out_addr = self.dAddr(self.sl.attn_mid),
            .pos_addr = mtp_pos_va,
            .pos0 = 0,
            .topk = DSA_TOPK,
            .scale = MQA_SCALE,
            .num_splits = 1,
            .phase = 0,
        }, .g13x);
        try self.emitLinear(g, self.dAddr(self.sl.attn_mid), mqa.wo, self.dAddr(self.sl.attn_out), 0, DIM, MQA_Q_DIM, S, 0, true);
        try g.add(self.kernels.wide_write, .{ S, 1, 1 }, .{ .streams_addr = self.dAddr(self.sl.mtp_x), .update1_addr = self.dAddr(self.sl.attn_out), .dim = DIM, .mode = 1 }, .g13x);
        try g.add(self.kernels.wide_read_norm, .{ 1, 1, 1 }, .{ .streams_addr = self.dAddr(self.sl.mtp_x) + last_off, .norm1_w_addr = mtp.ffn_norm, .out1_addr = self.dAddr(self.sl.x_norm), .eps = NORM_EPS, .dim = DIM, .num_streams = 1 }, .g13x);
        try self.emitLinear(g, last_sc, moe.gate_w, self.dAddr(self.sl.moe_logits), 0, MOE_NUM_EXPERTS, DIM, 1, 2, false);
        try self.emitLinear(g, last_sc, moe.down_proj, self.dAddr(self.sl.lat_in), 0, MOE_LATENT, DIM, 1, 0, false);
        try self.emitLinear(g, self.dAddr(self.sl.x_norm), moe.sh_w1, self.dAddr(self.sl.ffn_mid), 0, MOE_SHARED_INTER, DIM, 1, 1, true);
        try self.emitMoeRouter(g, 1, self.dAddr(self.sl.moe_logits), moe.router_biases, self.dAddr(self.sl.moe_idx), self.dAddr(self.sl.moe_w), false);
        try self.emitLinear(g, self.dAddr(self.sl.ffn_mid), moe.sh_w2, self.dAddr(self.sl.sh_out), 0, DIM, MOE_SHARED_INTER, 1, 0, true);
        try g.add(self.kernels.mxfp4_moe_w1, .{ MOE_INTER / 32, MOE_TOP_K, 1 }, .{ .x_addr = self.dAddr(self.sl.lat_in), .experts_base_va = moe.experts_base_va, .idx_addr = self.dAddr(self.sl.moe_idx), .out_addr = self.dAddr(self.sl.moe_mid), .H = MOE_INTER, .K = MOE_LATENT, .top_k = MOE_TOP_K }, .g13x);
        try g.add(self.kernels.mxfp4_moe_w2, .{ MOE_LATENT / 4, MOE_TOP_K, 1 }, .{ .mid_addr = self.dAddr(self.sl.moe_mid), .experts_base_va = moe.experts_base_va, .idx_addr = self.dAddr(self.sl.moe_idx), .rw_addr = self.dAddr(self.sl.moe_w), .out_addr = self.dAddr(self.sl.moe_w2_out), .M = MOE_LATENT, .K = MOE_INTER, .top_k = MOE_TOP_K, .out_f32 = 2 }, .g13x);
        try self.emitMoeCombineNorm(g, 1, self.dAddr(self.sl.moe_w2_out), self.dAddr(self.sl.moe_idx), self.dAddr(self.sl.moe_w), moe.routed_norm, self.dAddr(self.sl.lat_norm), true);
        try self.emitLinear(g, self.dAddr(self.sl.lat_norm), moe.up_proj, routed_va, 0, DIM, MOE_LATENT, 1, 0, true);
    }

    try g.add(self.kernels.wide_write, .{ 1, 1, 1 }, .{ .streams_addr = self.dAddr(self.sl.mtp_x) + last_off, .update1_addr = self.dAddr(self.sl.sh_out), .update2_addr = routed_va, .dim = DIM, .mode = 1 }, .g13x);
    try g.add(self.kernels.wide_read_norm, .{ 1, 1, 1 }, .{ .streams_addr = self.dAddr(self.sl.mtp_x) + last_off, .norm1_w_addr = mtp.final_norm, .out1_addr = self.dAddr(self.sl.x_norm), .eps = NORM_EPS, .dim = DIM, .num_streams = 1 }, .g13x);
    try self.emitLinear(g, self.dAddr(self.sl.x_norm), mtp.draft_output_weight, mtp.logits_buf.gpu_va, 0, VOCAB, DIM, 1, 2, true);
    var am: m5_glsl.ArgmaxF32Args = .{
        .logits_f32 = mtp.logits_buf.gpu_va,
        .part_val_addr = self.dAddr(self.sl.argmax_part_v),
        .part_idx_addr = self.dAddr(self.sl.argmax_part_i),
        .out_tok_addr = out_tok_va,
        .out_val_addr = out_val_va,
        .cand_cnt_addr = 0,
        .vocab_size = VOCAB,
        .phase = 0,
        .num_wgs_x = 256,
    };
    try g.add(self.kernels.argmax_f32, .{ 256, 1, 1 }, am, .g13x);
    am.phase = 1;
    try g.add(self.kernels.argmax_f32, .{ 1, 1, 1 }, am, .g13x);
}
