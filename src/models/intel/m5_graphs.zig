//! Composable Intel Xe3 (`XeReplayGraph`) Mistral 5 Nano 95B-A7B graph emitters.
//!
//! Symmetric with `src/models/agx/m5_graphs.zig`, using strictly typed `M5XeKernels`
//! (`TypedKernel(Args)` -> compile-time push-constant verification) and Intel Xe3 CCS
//! `.compute` / `.none` barriers:
//!   - Full 44-entry / 72-sublayer hybrid GDP + Sparse-MQA + 512-expert MXFP4 MoE forward graph
//!   - Supports S=1 decode, S=2 MTP verify, S=4 Prompt-Lookup/MTP verify, and S=64..512 XMX prefill
//!   - Supports lossless 2-stage LM head (`m5_lm_cs_filter` + `m5_lm_bf16_rescore`) and native MTP draft!

const std = @import("std");
const replay = @import("../../hal/intel/replay.zig");
const m5_glsl = @import("../../kernels/glsl/mistral5_abi.zig");
const m5_sw = @import("../paged_kv/m5_weights.zig");
const m5_mod = @import("../mistral5_xe.zig");

const Mistral5Xe = m5_mod.Mistral5Xe;
const DenseLinear = m5_sw.DenseLinear;
const WideReadCoeff = m5_sw.WideReadCoeff;
const WideWriteCoeff = m5_sw.WideWriteCoeff;
const LayerWeights = m5_sw.LayerWeights;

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
const DSA_STRIPE = m5_sw.DSA_STRIPE;
const MAX_CANDS = m5_sw.MAX_CANDS;
const SDPA_SPLITS = m5_sw.SDPA_SPLITS;

inline fn bar(need: bool) replay.BarrierKind {
    return if (need) .compute else .none;
}

pub fn emitLinear(
    self: *const Mistral5Xe,
    g: *replay.XeReplayGraph,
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
    const b = bar(barrier_after);
    if (w.scale_addr != 0) {
        const a: m5_glsl.Fp8MatmulArgs = .{
            .x_addr = x_va,
            .w_addr = w.addr,
            .s_addr = w.scale_addr,
            .y_addr = y_va,
            .extra_addr = extra_va,
            .M = M,
            .K = K,
            .S = S,
            .out_mode = out_mode,
        };
        if (S >= 256 and M >= 1536) {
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
        const a: m5_glsl.Bf16MatmulArgs = .{
            .x_addr = x_va,
            .w_addr = w.addr,
            .y_addr = y_va,
            .extra_addr = extra_va,
            .M = M,
            .K = K,
            .S = S,
            .out_mode = out_mode,
        };
        if (S >= 8) {
            try g.add(self.kernels.bf16_gemm, .{ (M + 63) / 64, (S + 31) / 32, 1 }, a, b);
        } else if (S >= 2 and S <= 4) {
            try g.add(self.kernels.bf16_gemv_s4, .{ (M + 3) / 4, 1, 1 }, a, b);
        } else {
            try g.add(self.kernels.bf16_gemv, .{ (M + 3) / 4, S, 1 }, a, b);
        }
    }
}

pub fn emitWideReadNorm(
    self: *const Mistral5Xe,
    g: *replay.XeReplayGraph,
    S: u32,
    streams_va: u64,
    norm1_va: u64,
    out1_va: u64,
    r1: WideReadCoeff,
    norm2_va: u64,
    out2_va: u64,
    r2: WideReadCoeff,
    barrier_after: bool,
) !void {
    try g.add(self.kernels.wide_read_norm, .{ S, 1, 1 }, m5_glsl.WideReadNormArgs{
        .streams_addr = streams_va,
        .norm1_w_addr = norm1_va,
        .out1_addr = out1_va,
        .norm2_w_addr = norm2_va,
        .out2_addr = out2_va,
        .r1_0 = r1.r[0],
        .r1_1 = r1.r[1],
        .r1_2 = r1.r[2],
        .r2_0 = r2.r[0],
        .r2_1 = r2.r[1],
        .r2_2 = r2.r[2],
        .eps = NORM_EPS,
        .dim = DIM,
        .num_streams = NUM_STREAMS,
    }, bar(barrier_after));
}

pub fn emitWideWrite(
    self: *const Mistral5Xe,
    g: *replay.XeReplayGraph,
    S: u32,
    upd1_va: u64,
    upd2_va: u64,
    wc: WideWriteCoeff,
    barrier_after: bool,
) !void {
    try g.add(self.kernels.wide_write, .{ S, 1, 1 }, m5_glsl.WideWriteArgs{
        .streams_addr = self.dAddr(self.sl.streams),
        .update1_addr = upd1_va,
        .update2_addr = upd2_va,
        .w0 = wc.w[0],
        .w1 = wc.w[1],
        .w2 = wc.w[2],
        .ret0 = wc.ret[0],
        .ret1 = wc.ret[1],
        .ret2 = wc.ret[2],
        .dim = DIM,
        .mode = 0,
    }, bar(barrier_after));
}

pub fn emitDsaScoreAndTopk(
    self: *const Mistral5Xe,
    g: *replay.XeReplayGraph,
    S: u32,
    k_idx_va: u64,
    pos_va: u64,
    dsa_wgs_x: u32,
) !void {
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
        // Use exact non-coopmat SIMD32 `m5_dsa_score` on Xe3 (avoids Apple 8x8x8 coopmat truncation!)
        try g.add(self.kernels.dsa_score, .{ dsa_wgs_x, (chunk_s + 3) / 4, 1 }, sc, .compute);

        const topk_dst = self.dAddr(self.sl.dsa_topk) + @as(u64, q0) * DSA_TOPK * 4;
        if (S <= 4) {
            var tk: m5_glsl.DsaTopkArgs = .{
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
                tk.phase = 1;
                tk.shift = sh;
                try g.add(self.kernels.dsa_topk, .{ 32, chunk_s, 1 }, tk, .compute);
            }
            tk.phase = 4;
            tk.shift = 0;
            try g.add(self.kernels.dsa_topk, .{ 32, chunk_s, 1 }, tk, .compute);
        } else {
            try g.add(self.kernels.dsa_topk, .{ chunk_s, 1, 1 }, m5_glsl.DsaTopkArgs{
                .scores_addr = self.dAddr(self.sl.dsa_scores),
                .topk_addr = topk_dst,
                .pos_addr = pos_va,
                .pos0 = q0,
                .kv_stride = self.max_ctx,
                .topk = DSA_TOPK,
                .num_wgs_x = 1,
                .phase = 0,
            }, .compute);
        }
    }
}

pub fn emitRoutedMoe(
    self: *const Mistral5Xe,
    g: *replay.XeReplayGraph,
    experts_base_va: u64,
    idx_va: u64,
    w_va: u64,
    routed_norm_va: u64,
    up_proj: DenseLinear,
    S: u32,
) !void {
    if (S >= 8) {
        const tile_t: u32 = if (S >= 512) 32 else 16;
        const launch_tiles: u32 = @min(MAX_MOE_TILES, (S * MOE_TOP_K + (tile_t - 1) * MOE_NUM_EXPERTS) / tile_t);
        try g.add(self.kernels.moe_group, .{ 1, 1, 1 }, m5_glsl.MoeGroupArgs{
            .idx_addr = idx_va,
            .tile_expert_addr = self.dAddr(self.sl.tile_expert),
            .tile_count_addr = self.dAddr(self.sl.tile_count),
            .tile_sk_addr = self.dAddr(self.sl.tile_sk),
            .num_tiles_addr = self.dAddr(self.sl.num_tiles),
            .total_pairs = S * MOE_TOP_K,
            .max_tiles = MAX_MOE_TILES,
            .tile_t = tile_t,
        }, .compute);
        const w1_args: m5_glsl.MoeW1GroupedArgs = .{
            .x_addr = self.dAddr(self.sl.lat_in),
            .experts_base_va = experts_base_va,
            .tile_expert_addr = self.dAddr(self.sl.tile_expert),
            .tile_count_addr = self.dAddr(self.sl.tile_count),
            .tile_sk_addr = self.dAddr(self.sl.tile_sk),
            .num_tiles_addr = self.dAddr(self.sl.num_tiles),
            .out_addr = self.dAddr(self.sl.moe_mid),
            .H = MOE_INTER,
            .K = MOE_LATENT,
        };
        const w2_args: m5_glsl.MoeW2GroupedArgs = .{
            .mid_addr = self.dAddr(self.sl.moe_mid),
            .experts_base_va = experts_base_va,
            .tile_expert_addr = self.dAddr(self.sl.tile_expert),
            .tile_count_addr = self.dAddr(self.sl.tile_count),
            .tile_sk_addr = self.dAddr(self.sl.tile_sk),
            .num_tiles_addr = self.dAddr(self.sl.num_tiles),
            .out_addr = self.dAddr(self.sl.moe_w2_out),
            .M = MOE_LATENT,
            .K = MOE_INTER,
        };
        if (tile_t == 32) {
            try g.add(self.kernels.mxfp4_moe_w1_grouped_t32, .{ (MOE_INTER + 127) / 128, launch_tiles, 1 }, w1_args, .compute);
            try g.add(self.kernels.mxfp4_moe_w2_grouped_t32, .{ (MOE_LATENT + 127) / 128, launch_tiles, 1 }, w2_args, .compute);
        } else {
            try g.add(self.kernels.mxfp4_moe_w1_grouped, .{ (MOE_INTER + 127) / 128, launch_tiles, 1 }, w1_args, .compute);
            try g.add(self.kernels.mxfp4_moe_w2_grouped, .{ (MOE_LATENT + 127) / 128, launch_tiles, 1 }, w2_args, .compute);
        }
    } else {
        try g.add(self.kernels.mxfp4_moe_w1, .{ MOE_INTER / 32, MOE_TOP_K, S }, m5_glsl.MoeW1Args{
            .x_addr = self.dAddr(self.sl.lat_in),
            .experts_base_va = experts_base_va,
            .idx_addr = idx_va,
            .out_addr = self.dAddr(self.sl.moe_mid),
            .H = MOE_INTER,
            .K = MOE_LATENT,
            .top_k = MOE_TOP_K,
        }, .compute);
        try g.add(self.kernels.mxfp4_moe_w2, .{ MOE_LATENT / 4, MOE_TOP_K, S }, m5_glsl.MoeW2Args{
            .mid_addr = self.dAddr(self.sl.moe_mid),
            .experts_base_va = experts_base_va,
            .idx_addr = idx_va,
            .rw_addr = w_va,
            .out_addr = self.dAddr(self.sl.moe_w2_out),
            .M = MOE_LATENT,
            .K = MOE_INTER,
            .top_k = MOE_TOP_K,
            .out_f32 = 2,
        }, .compute);
    }

    try g.add(self.kernels.moe_combine_norm, .{ S, 1, 1 }, m5_glsl.MoeCombineNormArgs{
        .moe_out_addr = self.dAddr(self.sl.moe_w2_out),
        .idx_addr = idx_va,
        .rw_addr = w_va,
        .norm_w_addr = routed_norm_va,
        .out_addr = self.dAddr(self.sl.lat_norm),
        .M = MOE_LATENT,
        .top_k = MOE_TOP_K,
        .eps = NORM_EPS,
    }, .compute);
    try emitLinear(self, g, self.dAddr(self.sl.lat_norm), up_proj, self.dAddr(self.sl.routed_out), 0, DIM, MOE_LATENT, S, 0, true);
}

/// Emit one Mistral 5 Nano layer entry (`dense_ffn_only`, `gdp_moe`, or `mqa_moe`).
/// When `skip_routed_moe == true` (NVMe-tiered / CPU cold-expert split), stops right after
/// `moe_router` + `sh_w2` so the host stages or runs cold experts before resuming!
pub fn emitLayerPreMoe(
    self: *const Mistral5Xe,
    g: *replay.XeReplayGraph,
    lw: *const LayerWeights,
    S: u32,
    pos_va: u64,
    need_sparse: bool,
    dsa_wgs_x: u32,
    state_bank: u1,
    spec_s4: bool,
) !void {
    const d = lw.desc;
    const has_moe = (d.kind == .gdp_moe or d.kind == .mqa_moe);
    if (d.kind == .gdp_only or d.kind == .gdp_moe) {
        const gdp = &lw.gdp;
        const gs: usize = @intCast(d.gdp_idx);
        const gc = self.gdp_caches[gs];
        const alt = self.gdp_alt_caches[gs];
        const st_in = if (state_bank == 0) gc.state_va else alt.state_va;
        const st_out = if (spec_s4) (if (state_bank == 0) alt.state_va else gc.state_va) else st_in;
        const q_cv_in = if (state_bank == 0) gc.q_conv_va else alt.q_conv_va;
        const q_cv_out = if (spec_s4) (if (state_bank == 0) alt.q_conv_va else gc.q_conv_va) else q_cv_in;
        const k_cv_in = if (state_bank == 0) gc.k_conv_va else alt.k_conv_va;
        const k_cv_out = if (spec_s4) (if (state_bank == 0) alt.k_conv_va else gc.k_conv_va) else k_cv_in;
        const v_cv_in = if (state_bank == 0) gc.v_conv_va else alt.v_conv_va;
        const v_cv_out = if (spec_s4) (if (state_bank == 0) alt.v_conv_va else gc.v_conv_va) else v_cv_in;

        try emitWideReadNorm(
            self,
            g,
            S,
            self.dAddr(self.sl.streams),
            lw.attn_norm,
            self.dAddr(self.sl.x_norm),
            lw.attn_read,
            if (has_moe) lw.moe.shortcut_norm else 0,
            if (has_moe) self.dAddr(self.sl.shortcut) else 0,
            if (has_moe) lw.moe.shortcut_read else .{},
            true,
        );
        try emitLinear(self, g, self.dAddr(self.sl.x_norm), gdp.wq, self.dAddr(self.sl.q_buf), 0, GDP_Q_DIM, DIM, S, 0, false);
        try emitLinear(self, g, self.dAddr(self.sl.x_norm), gdp.wk, self.dAddr(self.sl.k_buf), 0, GDP_K_DIM, DIM, S, 0, false);
        try emitLinear(self, g, self.dAddr(self.sl.x_norm), gdp.wv, self.dAddr(self.sl.v_buf), 0, GDP_V_DIM, DIM, S, 0, false);
        try emitLinear(self, g, self.dAddr(self.sl.x_norm), gdp.wo_gate, self.dAddr(self.sl.z_buf), 0, GDP_O_DIM, DIM, S, 0, false);
        try emitLinear(self, g, self.dAddr(self.sl.x_norm), gdp.w_beta, self.dAddr(self.sl.beta_f32), 0, GDP_BETA_DIM, DIM, S, 2, false);
        try emitLinear(self, g, self.dAddr(self.sl.x_norm), gdp.w_decay, self.dAddr(self.sl.decay_f32), 0, GDP_NH, DIM, S, 2, true);

        if (S <= 4) {
            try g.add(self.kernels.gdp_conv_delta_h3, .{ GDP_NH, 1, 1 }, m5_glsl.GdpConvDeltaH3Args{
                .q_addr = self.dAddr(self.sl.q_buf),
                .k_addr = self.dAddr(self.sl.k_buf),
                .v_addr = self.dAddr(self.sl.v_buf),
                .beta_addr = self.dAddr(self.sl.beta_f32),
                .decay_addr = self.dAddr(self.sl.decay_f32),
                .neg_exp_a_addr = gdp.neg_exp_a_va,
                .dt_bias_addr = gdp.dt_bias_va,
                .z_addr = self.dAddr(self.sl.z_buf),
                .o_norm_addr = gdp.o_norm,
                .state_addr = st_in,
                .out_addr = self.dAddr(self.sl.attn_mid),
                .q_conv_w_addr = gdp.q_conv1d,
                .k_conv_w_addr = gdp.k_conv1d,
                .v_conv_w_addr = gdp.v_conv1d,
                .conv_state_addr = q_cv_in,
                .conv_out_addr = q_cv_out,
                .state_out_addr = st_out,
                .S = S,
                .norm_eps = NORM_EPS,
            }, .compute);
        } else {
            try g.add(self.kernels.gdp_conv, .{ (GDP_Q_DIM + 255) / 256, 1, 1 }, m5_glsl.GdpConvArgs{
                .x_addr = self.dAddr(self.sl.q_buf),
                .state_addr = q_cv_in,
                .w_addr = gdp.q_conv1d,
                .out_addr = self.dAddr(self.sl.q_conv),
                .C = GDP_Q_DIM,
                .S = S,
                .state_out_addr = q_cv_out,
            }, .none);
            try g.add(self.kernels.gdp_conv, .{ (GDP_K_DIM + 255) / 256, 1, 1 }, m5_glsl.GdpConvArgs{
                .x_addr = self.dAddr(self.sl.k_buf),
                .state_addr = k_cv_in,
                .w_addr = gdp.k_conv1d,
                .out_addr = self.dAddr(self.sl.k_conv),
                .C = GDP_K_DIM,
                .S = S,
                .state_out_addr = k_cv_out,
            }, .none);
            try g.add(self.kernels.gdp_conv, .{ (GDP_V_DIM + 255) / 256, 1, 1 }, m5_glsl.GdpConvArgs{
                .x_addr = self.dAddr(self.sl.v_buf),
                .state_addr = v_cv_in,
                .w_addr = gdp.v_conv1d,
                .out_addr = self.dAddr(self.sl.v_conv),
                .C = GDP_V_DIM,
                .S = S,
                .state_out_addr = v_cv_out,
            }, .compute);
            try g.add(self.kernels.gdp_delta_h3, .{ GDP_NH, 1, 1 }, m5_glsl.GdpDeltaH3Args{
                .q_addr = self.dAddr(self.sl.q_conv),
                .k_addr = self.dAddr(self.sl.k_conv),
                .v_addr = self.dAddr(self.sl.v_conv),
                .beta_addr = self.dAddr(self.sl.beta_f32),
                .decay_addr = self.dAddr(self.sl.decay_f32),
                .neg_exp_a_addr = gdp.neg_exp_a_va,
                .dt_bias_addr = gdp.dt_bias_va,
                .z_addr = self.dAddr(self.sl.z_buf),
                .o_norm_addr = gdp.o_norm,
                .state_addr = st_in,
                .out_addr = self.dAddr(self.sl.attn_mid),
                .S = S,
                .norm_eps = NORM_EPS,
                .state_out_addr = st_out,
            }, .compute);
        }
        try emitLinear(self, g, self.dAddr(self.sl.attn_mid), gdp.wo, self.dAddr(self.sl.attn_out), 0, DIM, GDP_O_DIM, S, 0, true);
        try emitWideWrite(self, g, S, self.dAddr(self.sl.attn_out), 0, lw.attn_write, true);
    } else if (d.kind == .mqa_moe) {
        const mqa = &lw.mqa;
        const ac = self.mqa_caches[@intCast(d.mqa_idx)];
        try emitWideReadNorm(
            self,
            g,
            S,
            self.dAddr(self.sl.streams),
            lw.attn_norm,
            self.dAddr(self.sl.x_norm),
            lw.attn_read,
            lw.moe.shortcut_norm,
            self.dAddr(self.sl.shortcut),
            lw.moe.shortcut_read,
            true,
        );
        try emitLinear(self, g, self.dAddr(self.sl.x_norm), mqa.wq, self.dAddr(self.sl.q_buf), 0, MQA_Q_DIM, DIM, S, 0, false);
        try emitLinear(self, g, self.dAddr(self.sl.x_norm), mqa.wk, self.dAddr(self.sl.k_buf), 0, MQA_KV_DIM, DIM, S, 0, false);
        try emitLinear(self, g, self.dAddr(self.sl.x_norm), mqa.wv, self.dAddr(self.sl.v_buf), 0, MQA_KV_DIM, DIM, S, 0, false);
        try emitLinear(self, g, self.dAddr(self.sl.x_norm), mqa.idx_wk, self.dAddr(self.sl.dsa_k), 0, DSA_HD, DIM, S, 0, true);

        try g.add(self.kernels.kv_store, .{ S, 1, 1 }, m5_glsl.KvStoreArgs{
            .k_in_addr = self.dAddr(self.sl.k_buf),
            .v_in_addr = self.dAddr(self.sl.v_buf),
            .k_cache_addr = ac.k_va,
            .v_cache_addr = ac.v_va,
            .pos_addr = pos_va,
            .pos0 = 0,
            .S = S,
        }, .none);
        try g.add(self.kernels.layernorm, .{ S, 1, 1 }, m5_glsl.LayerNormArgs{
            .x_addr = self.dAddr(self.sl.dsa_k),
            .w_addr = mqa.idx_k_norm_w,
            .b_addr = mqa.idx_k_norm_b,
            .out_addr = ac.k_idx_va,
            .pos_addr = pos_va,
            .dim = DSA_HD,
            .eps = DSA_EPS,
        }, .compute);

        if (need_sparse) {
            try g.add(self.kernels.layernorm, .{ S, 1, 1 }, m5_glsl.LayerNormArgs{
                .x_addr = self.dAddr(self.sl.x_norm),
                .w_addr = mqa.idx_q_norm_w,
                .b_addr = mqa.idx_q_norm_b,
                .out_addr = self.dAddr(self.sl.dsa_q_norm),
                .dim = DIM,
                .dst_pos0 = 0,
                .eps = DSA_EPS,
            }, .compute);
            try emitLinear(self, g, self.dAddr(self.sl.dsa_q_norm), mqa.idx_wq_b, self.dAddr(self.sl.dsa_q), 0, DSA_Q_DIM, DIM, S, 0, false);
            try emitLinear(self, g, self.dAddr(self.sl.x_norm), mqa.idx_weights_proj, self.dAddr(self.sl.dsa_w), 0, DSA_NH, DIM, S, 2, true);
            try emitDsaScoreAndTopk(self, g, S, ac.k_idx_va, pos_va, dsa_wgs_x);
        }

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
            try g.add(self.kernels.sparse_mqa_sdpa, .{ SDPA_SPLITS, S, 1 }, sdpa, .compute);
            sdpa.phase = 1;
            try g.add(self.kernels.sparse_mqa_sdpa, .{ S, 1, 1 }, sdpa, .compute);
        } else {
            // Use exact non-coopmat SIMD32 `m5_sparse_mqa_sdpa` on Xe3 (avoids Apple 8x8x8 coopmat truncation!)
            try g.add(self.kernels.sparse_mqa_sdpa, .{ S, 1, 1 }, m5_glsl.SparseMqaSdpaArgs{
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
            }, .compute);
        }
        try emitLinear(self, g, self.dAddr(self.sl.attn_mid), mqa.wo, self.dAddr(self.sl.attn_out), 0, DIM, MQA_Q_DIM, S, 0, true);
        try emitWideWrite(self, g, S, self.dAddr(self.sl.attn_out), 0, lw.attn_write, true);
    }

    // FFN / MoE Pre-Routed Sublayer (`.gdp_only` has NO FFN/MoE sublayer!)
    if (d.kind == .dense_ffn_only) {
        try emitWideReadNorm(self, g, S, self.dAddr(self.sl.streams), lw.ffn_norm, self.dAddr(self.sl.x_norm), lw.ffn_read, 0, 0, .{}, true);
        try emitLinear(self, g, self.dAddr(self.sl.x_norm), lw.dense_ffn.w1, self.dAddr(self.sl.ffn_mid), 0, DENSE_FFN_INTER, DIM, S, 1, true);
        try emitLinear(self, g, self.dAddr(self.sl.ffn_mid), lw.dense_ffn.w2, self.dAddr(self.sl.sh_out), 0, DIM, DENSE_FFN_INTER, S, 0, true);
        try emitWideWrite(self, g, S, self.dAddr(self.sl.sh_out), 0, lw.ffn_write, true);
    } else if (has_moe) {
        const moe = &lw.moe;
        try emitWideReadNorm(self, g, S, self.dAddr(self.sl.streams), lw.ffn_norm, self.dAddr(self.sl.x_norm), lw.ffn_read, 0, 0, .{}, true);
        try emitLinear(self, g, self.dAddr(self.sl.shortcut), moe.gate_w, self.dAddr(self.sl.moe_logits), 0, MOE_NUM_EXPERTS, DIM, S, 2, false);
        try emitLinear(self, g, self.dAddr(self.sl.shortcut), moe.down_proj, self.dAddr(self.sl.lat_in), 0, MOE_LATENT, DIM, S, 0, false);
        try emitLinear(self, g, self.dAddr(self.sl.x_norm), moe.sh_w1, self.dAddr(self.sl.ffn_mid), 0, MOE_SHARED_INTER, DIM, S, 1, true);
        try g.add(self.kernels.moe_router, .{ S, 1, 1 }, m5_glsl.MoeRouterArgs{
            .logits_f32_addr = self.dAddr(self.sl.moe_logits),
            .bias_f32_addr = moe.router_biases,
            .idx_out_addr = self.dAddr(self.sl.moe_idx),
            .w_out_addr = self.dAddr(self.sl.moe_w),
            .num_experts = MOE_NUM_EXPERTS,
            .top_k = MOE_TOP_K,
            .routed_scale = MOE_ROUTED_SCALE,
        }, .none);
        try emitLinear(self, g, self.dAddr(self.sl.ffn_mid), moe.sh_w2, self.dAddr(self.sl.sh_out), 0, DIM, MOE_SHARED_INTER, S, 0, true);
    }
}

pub fn emitForwardHead(self: *const Mistral5Xe, g: *replay.XeReplayGraph, S: u32, num_logits: u32) !void {
    if (num_logits == 0) return;
    const base_va = if (num_logits > 1)
        self.dAddr(self.sl.streams)
    else
        self.dAddr(self.sl.streams) + @as(u64, S - 1) * NUM_STREAMS * DIM * 2;

    try g.add(self.kernels.wide_read_norm, .{ num_logits, 1, 1 }, m5_glsl.WideReadNormArgs{
        .streams_addr = base_va,
        .norm1_w_addr = self.output_norm,
        .out1_addr = self.dAddr(self.sl.x_norm),
        .r1_0 = self.readout_read.r[0],
        .r1_1 = self.readout_read.r[1],
        .r1_2 = self.readout_read.r[2],
        .eps = NORM_EPS,
        .dim = DIM,
        .num_streams = NUM_STREAMS,
    }, .compute);

    try emitLinear(self, g, self.dAddr(self.sl.x_norm), self.lm_head, self.dAddr(self.sl.logits_f32), 0, VOCAB, DIM, num_logits, 2, true);

    const num_wgs: u32 = 256;
    for (0..num_logits) |slot| {
        const s_u64: u64 = @intCast(slot);
        var am: m5_glsl.ArgmaxF32Args = .{
            .logits_f32 = self.dAddr(self.sl.logits_f32) + s_u64 * VOCAB * 4,
            .part_val_addr = self.dAddr(self.sl.argmax_part_val) + s_u64 * num_wgs * 4,
            .part_idx_addr = self.dAddr(self.sl.argmax_part_idx) + s_u64 * num_wgs * 4,
            .out_tok_addr = self.ioAddr(self.io_layout.out_tok) + s_u64 * 4,
            .out_val_addr = self.ioAddr(self.io_layout.out_val) + s_u64 * 4,
            .cand_cnt_addr = self.dAddr(self.sl.cand_cnt) + s_u64 * 4,
            .vocab_size = VOCAB,
            .phase = 0,
            .num_wgs_x = num_wgs,
        };
        try g.add(self.kernels.argmax_f32, .{ num_wgs, 1, 1 }, am, .compute);
        am.phase = 1;
        try g.add(self.kernels.argmax_f32, .{ 1, 1, 1 }, am, .compute);
        try g.add(self.kernels.cand_compact_f32, .{ num_wgs, 1, 1 }, m5_glsl.CandCompactF32Args{
            .logits_f32 = self.dAddr(self.sl.logits_f32) + s_u64 * VOCAB * 4,
            .out_val_addr = self.ioAddr(self.io_layout.out_val) + s_u64 * 4,
            .cand_cnt_addr = self.dAddr(self.sl.cand_cnt) + s_u64 * 4,
            .cand_ids_addr = self.ioAddr(self.io_layout.cand_ids) + s_u64 * MAX_CANDS * 4,
            .cand_vals_addr = self.ioAddr(self.io_layout.cand_vals) + s_u64 * MAX_CANDS * 4,
            .delta_addr = self.ioAddr(self.io_layout.cand_delta),
            .vocab_size = VOCAB,
            .max_cands = MAX_CANDS,
            .delta = 0.0,
            .num_wgs_x = num_wgs,
        }, .compute);
    }
}

/// Record a full single-submit Mistral 5 Nano forward pass (Full-UMA mode & offline digest lock).
pub fn recordForwardFull(
    self: *const Mistral5Xe,
    g: *replay.XeReplayGraph,
    S: u32,
    num_logits: u32,
    need_sparse: bool,
    dsa_wgs_x: u32,
    state_bank: u1,
    spec_s4: bool,
) !void {
    const pos_va = self.ioAddr(self.io_layout.pos_ctrl);
    try g.add(self.kernels.embed_wide, .{ S, 1, 1 }, m5_glsl.EmbedWideArgs{
        .w_addr = self.embed_tokens,
        .out_bf16 = self.dAddr(self.sl.streams),
        .tok_ids_addr = self.ioAddr(self.io_layout.tok_ids),
        .tok_id = 0,
        .dim = DIM,
        .vocab_size = VOCAB,
        .tile_count = NUM_STREAMS,
    }, .compute);

    for (0..self.num_entries) |ei| {
        const lw = &self.layers[ei];
        try emitLayerPreMoe(self, g, lw, S, pos_va, need_sparse, dsa_wgs_x, state_bank, spec_s4);
        if (lw.desc.kind == .gdp_moe or lw.desc.kind == .mqa_moe) {
            try emitRoutedMoe(self, g, lw.moe.experts_base_va, self.dAddr(self.sl.moe_idx), self.dAddr(self.sl.moe_w), lw.moe.routed_norm, lw.moe.up_proj, S);
            try emitWideWrite(self, g, S, self.dAddr(self.sl.sh_out), self.dAddr(self.sl.routed_out), lw.ffn_write, true);
        }
    }
    try emitForwardHead(self, g, S, num_logits);
}
