//! Composable Bare-Metal NVIDIA (`sm_86`/`sm_120`) Mistral 5 Nano Replay Graph & Layer Emitters.

const std = @import("std");
const hal = @import("../../hal/device.zig");
const kabi = @import("../../kernels/abi.zig");
const m5l = @import("m5_layout.zig");
const m5_mod = @import("../mistral5_nv.zig");

const Mistral5Nv = m5_mod.Mistral5Nv;
const DispatchSink = m5l.DispatchSink;
const DenseLinear = m5l.DenseLinear;
const LayerWeights = m5l.LayerWeights;
const MoeWeights = m5l.MoeWeights;
const MtpWeights = m5l.MtpWeights;

const DIM = m5l.DIM;
const NUM_STREAMS = m5l.NUM_STREAMS;
const DENSE_FFN_INTER = m5l.DENSE_FFN_INTER;
const GDP_NH = m5l.GDP_NH;
const GDP_DK = m5l.GDP_DK;
const GDP_DV = m5l.GDP_DV;
const GDP_R = m5l.GDP_R;
const GDP_Q_DIM = m5l.GDP_Q_DIM;
const GDP_K_DIM = m5l.GDP_K_DIM;
const GDP_V_DIM = m5l.GDP_V_DIM;
const GDP_O_DIM = m5l.GDP_O_DIM;
const GDP_BETA_DIM = m5l.GDP_BETA_DIM;
const MQA_NH = m5l.MQA_NH;
const MQA_NKV = m5l.MQA_NKV;
const MQA_HD = m5l.MQA_HD;
const MQA_Q_DIM = m5l.MQA_Q_DIM;
const MQA_KV_DIM = m5l.MQA_KV_DIM;
const DSA_NH = m5l.DSA_NH;
const DSA_HD = m5l.DSA_HD;
const DSA_Q_DIM = m5l.DSA_Q_DIM;
const DSA_TOPK = m5l.DSA_TOPK;
const DSA_NORM_EPS = m5l.DSA_NORM_EPS;
const MOE_NUM_EXPERTS = m5l.MOE_NUM_EXPERTS;
const MOE_TOP_K = m5l.MOE_TOP_K;
const MOE_LATENT = m5l.MOE_LATENT;
const MOE_INTER = m5l.MOE_INTER;
const MOE_SHARED_INTER = m5l.MOE_SHARED_INTER;
const MOE_ROUTED_SCALE = m5l.MOE_ROUTED_SCALE;
const VOCAB = m5l.VOCAB;
const NORM_EPS = m5l.NORM_EPS;
const MAX_BATCH = m5l.MAX_BATCH;
const DSA_SCORE_BATCH = m5l.DSA_SCORE_BATCH;
const MAX_MOE_TILES = m5l.MAX_MOE_TILES;
const GEMM_S_MIN = m5l.GEMM_S_MIN;
const MAX_CANDS = m5l.MAX_CANDS;
const MAX_CS_RESCORE = m5l.MAX_CS_RESCORE;

pub fn emitLmHead(self: *Mistral5Nv, sink: *DispatchSink, is_graph: bool, S: u32) !void {
    if (self.lm_cs_err_va != 0) {
        // Lossless 2-stage Cauchy-Schwarz FP8 LM Head (0-ULP bit-identical to full BF16!)
        // For S == 2, m5_fp8_gemv_s2 reads the 768 MiB FP8 LM head ONCE for both tokens!
        try emitLinear(self, sink, self.dAddr(self.sl.x_norm), self.lm_cs_fp8, self.dAddr(self.sl.logits_f32), 0, VOCAB, DIM, S, 2);
        sink.barrier();

        for (0..S) |s_idx| {
            const su: u64 = s_idx;
            var f0 = kabi.M5LmCsFilterArgs{
                .x_addr = self.dAddr(self.sl.x_norm) + su * DIM * 2,
                .logits_fp8_addr = self.dAddr(self.sl.logits_f32) + su * VOCAB * 4,
                .err_coeff_addr = self.lm_cs_err_va,
                .x_norm_addr = self.dAddr(self.sl.cs_x_norm) + su * 4,
                .part_lb_addr = self.dAddr(self.sl.cs_part_lb) + su * 256 * 4,
                .max_lb_addr = self.dAddr(self.sl.cs_max_lb) + su * 4,
                .rescore_cnt_addr = self.dAddr(self.sl.cs_rescore_cnt) + su * 4,
                .rescore_ids_addr = self.dAddr(self.sl.cs_rescore_ids) + su * MAX_CS_RESCORE * 4,
                .overflow_addr = self.ioAddr(self.io_layout.lm_overflow) + su * 4,
                .delta_addr = self.ioAddr(self.io_layout.lm_delta),
                .K = DIM,
                .vocab_size = VOCAB,
                .num_wgs_x = 256,
                .max_rescore = MAX_CS_RESCORE,
                .phase = 0,
            };
            try sink.dispatch(&self.kernels.lm_cs_filter, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &f0);
            sink.barrier();
            f0.phase = 1;
            try sink.dispatch(&self.kernels.lm_cs_filter, .{ 256, 1, 1 }, .{ 256, 1, 1 }, &f0);
            sink.barrier();
            f0.phase = 2;
            try sink.dispatch(&self.kernels.lm_cs_filter, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &f0);
            sink.barrier();
            f0.phase = 3;
            try sink.dispatch(&self.kernels.lm_cs_filter, .{ 256, 1, 1 }, .{ 256, 1, 1 }, &f0);
            sink.barrier();

            var r0 = kabi.M5LmBf16RescoreArgs{
                .x_addr = self.dAddr(self.sl.x_norm) + su * DIM * 2,
                .w_addr = self.output_weight.w,
                .rescore_cnt_addr = self.dAddr(self.sl.cs_rescore_cnt) + su * 4,
                .rescore_ids_addr = self.dAddr(self.sl.cs_rescore_ids) + su * MAX_CS_RESCORE * 4,
                .rescore_vals_addr = self.dAddr(self.sl.cs_rescore_vals) + su * MAX_CS_RESCORE * 4,
                .out_tok_addr = self.ioAddr(self.io_layout.out_tok) + su * 4,
                .out_val_addr = self.ioAddr(self.io_layout.out_val) + su * 4,
                .cand_cnt_addr = self.ioAddr(self.io_layout.cand_cnt) + su * 4,
                .cand_ids_addr = self.ioAddr(self.io_layout.cand_ids) + su * MAX_CANDS * 4,
                .cand_vals_addr = self.ioAddr(self.io_layout.cand_vals) + su * MAX_CANDS * 4,
                .overflow_addr = self.ioAddr(self.io_layout.lm_overflow) + su * 4,
                .delta_addr = self.ioAddr(self.io_layout.lm_delta),
                .K = DIM,
                .max_rescore = MAX_CS_RESCORE,
                .max_cands = MAX_CANDS,
                .phase = 0,
            };
            try sink.dispatch(&self.kernels.lm_bf16_rescore, .{ MAX_CS_RESCORE / 4, 1, 1 }, .{ 128, 1, 1 }, &r0);
            sink.barrier();
            r0.phase = 1;
            try sink.dispatch(&self.kernels.lm_bf16_rescore, .{ 1, 1, 1 }, .{ 128, 1, 1 }, &r0);
            if (s_idx + 1 < S) {
                sink.barrier();
            } else {
                if (is_graph) sink.sysBarrier() else sink.barrier();
            }
        }
        return;
    }

    try emitLinear(self, sink, self.dAddr(self.sl.x_norm), self.output_weight, self.dAddr(self.sl.logits_f32), 0, VOCAB, DIM, S, 2);
    sink.barrier();
    for (0..S) |s_idx| {
        const su: u64 = s_idx;
        const am0 = kabi.M5ArgmaxF32Args{
            .logits_f32 = self.dAddr(self.sl.logits_f32) + su * VOCAB * 4,
            .part_val_addr = self.dAddr(self.sl.argmax_part_v),
            .part_idx_addr = self.dAddr(self.sl.argmax_part_i),
            .out_tok_addr = self.ioAddr(self.io_layout.out_tok) + su * 4,
            .out_val_addr = self.ioAddr(self.io_layout.out_val) + su * 4,
            .cand_cnt_addr = self.ioAddr(self.io_layout.cand_cnt) + su * 4,
            .vocab_size = VOCAB,
            .phase = 0,
        };
        try sink.dispatch(&self.kernels.argmax_f32, .{ 256, 1, 1 }, .{ 256, 1, 1 }, &am0);
        sink.barrier();
        var am1 = am0;
        am1.phase = 1;
        try sink.dispatch(&self.kernels.argmax_f32, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &am1);
        if (s_idx + 1 < S) {
            sink.barrier();
        } else {
            if (is_graph) sink.sysBarrier() else sink.barrier();
        }
    }
}

pub fn emitLinear(
    self: *Mistral5Nv,
    sink: *DispatchSink,
    x_addr: u64,
    lin: DenseLinear,
    y_addr: u64,
    extra_addr: u64,
    M: u32,
    K: u32,
    S: u32,
    out_mode: u32,
) !void {
    if (lin.s != 0) {
        const a = kabi.M5Fp8MatmulArgs{
            .x_addr = x_addr,
            .w_addr = lin.w,
            .s_addr = lin.s,
            .y_addr = y_addr,
            .extra_addr = extra_addr,
            .M = M,
            .K = K,
            .S = S,
            .out_mode = out_mode,
        };
        if (S >= GEMM_S_MIN and (K % 32) == 0) {
            try sink.dispatch(&self.kernels.fp8_gemm, .{ (M + 63) / 64, (S + 31) / 32, 1 }, .{ 128, 1, 1 }, &a);
        } else if (S == 2 and (K % 32) == 0) {
            try sink.dispatch(&self.kernels.fp8_gemv_s2, .{ (M + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, &a);
        } else {
            try sink.dispatch(&self.kernels.fp8_gemv, .{ (M + 3) / 4, S, 1 }, .{ 128, 1, 1 }, &a);
        }
    } else {
        const a = kabi.M5Bf16MatmulArgs{
            .x_addr = x_addr,
            .w_addr = lin.w,
            .y_addr = y_addr,
            .extra_addr = extra_addr,
            .M = M,
            .K = K,
            .S = S,
            .out_mode = out_mode,
        };
        if (S >= GEMM_S_MIN and (K % 64) == 0) {
            try sink.dispatch(&self.kernels.bf16_gemm, .{ (M + 63) / 64, (S + 31) / 32, 1 }, .{ 128, 1, 1 }, &a);
        } else if (S == 2 and (K % 8) == 0) {
            try sink.dispatch(&self.kernels.bf16_gemv_s2, .{ (M + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, &a);
        } else {
            try sink.dispatch(&self.kernels.bf16_gemv, .{ (M + 3) / 4, S, 1 }, .{ 128, 1, 1 }, &a);
        }
    }
}

pub fn emitMixer(self: *Mistral5Nv, sink: *DispatchSink, lw: *const LayerWeights, S: u32, pos0: u32, pos_addr: u64, need_sparse: bool, src_bank: u2, use_3bank_s2: bool) !void {
    const d = lw.desc;
    const has_moe = (d.kind == .gdp_moe or d.kind == .mqa_moe);
    const rn = kabi.M5WideReadNormArgs{
        .streams_addr = self.dAddr(self.sl.streams),
        .norm1_w_addr = lw.attn_norm,
        .out1_addr = self.dAddr(self.sl.x_norm),
        .norm2_w_addr = if (has_moe) lw.moe.shortcut_norm else 0,
        .out2_addr = if (has_moe) self.dAddr(self.sl.shortcut) else 0,
        .r1_0 = lw.attn_read.r[0],
        .r1_1 = lw.attn_read.r[1],
        .r1_2 = lw.attn_read.r[2],
        .r2_0 = if (has_moe) lw.moe.shortcut_read.r[0] else 0.0,
        .r2_1 = if (has_moe) lw.moe.shortcut_read.r[1] else 0.0,
        .r2_2 = if (has_moe) lw.moe.shortcut_read.r[2] else 0.0,
        .eps = NORM_EPS,
        .dim = DIM,
        .num_streams = NUM_STREAMS,
    };
    try sink.emitWideReadNorm(&self.kernels, rn, S, true);

    if (d.kind == .gdp_only or d.kind == .gdp_moe) {
        const gi: usize = @intCast(d.gdp_idx);
        const gc = &self.gdp_caches[src_bank][gi];
        const gw = &lw.gdp;

        // 6 independent projections run CONCURRENTLY between barriers inside flat ReplayGraph!
        try emitLinear(self, sink, self.dAddr(self.sl.x_norm), gw.wq, self.dAddr(self.sl.q_buf), 0, GDP_Q_DIM, DIM, S, 0);
        try emitLinear(self, sink, self.dAddr(self.sl.x_norm), gw.wk, self.dAddr(self.sl.k_buf), 0, GDP_K_DIM, DIM, S, 0);
        try emitLinear(self, sink, self.dAddr(self.sl.x_norm), gw.wv, self.dAddr(self.sl.v_buf), 0, GDP_V_DIM, DIM, S, 0);
        try emitLinear(self, sink, self.dAddr(self.sl.x_norm), gw.wo_gate, self.dAddr(self.sl.z_buf), 0, GDP_O_DIM, DIM, S, 0);
        try emitLinear(self, sink, self.dAddr(self.sl.x_norm), gw.w_beta, self.dAddr(self.sl.beta_f32), 0, GDP_BETA_DIM, DIM, S, 2);
        try emitLinear(self, sink, self.dAddr(self.sl.x_norm), gw.w_decay, self.dAddr(self.sl.decay_f32), 0, GDP_NH, DIM, S, 2);
        sink.barrier();

        if (S == 1) {
            // Fused Conv1d + SiLU + DeltaProduct H3 for S==1 decode (-96 launches & -32 barriers/token, 0-ULP exact!)
            const cd = kabi.M5GdpConvDeltaS1Args{
                .q_in_addr = self.dAddr(self.sl.q_buf),
                .k_in_addr = self.dAddr(self.sl.k_buf),
                .v_in_addr = self.dAddr(self.sl.v_buf),
                .q_conv_st_addr = gc.q_conv_va,
                .k_conv_st_addr = gc.k_conv_va,
                .v_conv_st_addr = gc.v_conv_va,
                .q_conv_w_addr = gw.q_conv1d,
                .k_conv_w_addr = gw.k_conv1d,
                .v_conv_w_addr = gw.v_conv1d,
                .beta_addr = self.dAddr(self.sl.beta_f32),
                .decay_addr = self.dAddr(self.sl.decay_f32),
                .neg_exp_a_addr = gw.neg_exp_a_va,
                .dt_bias_addr = gw.dt_bias_va,
                .z_addr = self.dAddr(self.sl.z_buf),
                .o_norm_addr = gw.o_norm,
                .state_addr = gc.state_va,
                .out_addr = self.dAddr(self.sl.attn_mid),
                .norm_eps = NORM_EPS,
            };
            try sink.dispatch(&self.kernels.gdp_conv_delta_h3_s1, .{ GDP_NH, 1, 1 }, .{ 512, 1, 1 }, &cd);
            sink.barrier();
            try emitLinear(self, sink, self.dAddr(self.sl.attn_mid), gw.wo, self.dAddr(self.sl.attn_out), 0, DIM, GDP_O_DIM, S, 0);
            sink.barrier();
        } else if (S == 2 and use_3bank_s2) {
            // 3-Bank rollback-safe fused Conv1d + SiLU + DeltaProduct H3 for S==2 MTP verify!
            const mid_bank: usize = (@as(usize, src_bank) + 1) % 3;
            const dst_bank: usize = (@as(usize, src_bank) + 2) % 3;
            const gc_mid = &self.gdp_caches[mid_bank][gi];
            const gc_dst = &self.gdp_caches[dst_bank][gi];
            const cd2 = kabi.M5GdpConvDeltaS2Args{
                .q_in_addr = self.dAddr(self.sl.q_buf),
                .k_in_addr = self.dAddr(self.sl.k_buf),
                .v_in_addr = self.dAddr(self.sl.v_buf),
                .q_conv_src_addr = gc.q_conv_va,
                .q_conv_mid_addr = gc_mid.q_conv_va,
                .q_conv_dst_addr = gc_dst.q_conv_va,
                .k_conv_src_addr = gc.k_conv_va,
                .k_conv_mid_addr = gc_mid.k_conv_va,
                .k_conv_dst_addr = gc_dst.k_conv_va,
                .v_conv_src_addr = gc.v_conv_va,
                .v_conv_mid_addr = gc_mid.v_conv_va,
                .v_conv_dst_addr = gc_dst.v_conv_va,
                .q_conv_w_addr = gw.q_conv1d,
                .k_conv_w_addr = gw.k_conv1d,
                .v_conv_w_addr = gw.v_conv1d,
                .beta_addr = self.dAddr(self.sl.beta_f32),
                .decay_addr = self.dAddr(self.sl.decay_f32),
                .neg_exp_a_addr = gw.neg_exp_a_va,
                .dt_bias_addr = gw.dt_bias_va,
                .z_addr = self.dAddr(self.sl.z_buf),
                .o_norm_addr = gw.o_norm,
                .state_src_addr = gc.state_va,
                .state_mid_addr = gc_mid.state_va,
                .state_dst_addr = gc_dst.state_va,
                .out_addr = self.dAddr(self.sl.attn_mid),
                .norm_eps = NORM_EPS,
            };
            try sink.dispatch(&self.kernels.gdp_conv_delta_h3_s2, .{ GDP_NH, 1, 1 }, .{ 512, 1, 1 }, &cd2);
            sink.barrier();
            try emitLinear(self, sink, self.dAddr(self.sl.attn_mid), gw.wo, self.dAddr(self.sl.attn_out), 0, DIM, GDP_O_DIM, S, 0);
            sink.barrier();
        } else {
            // 3 independent causal depthwise convs run concurrently!
            const cq = kabi.M5GdpConvArgs{ .x_addr = self.dAddr(self.sl.q_buf), .state_addr = gc.q_conv_va, .w_addr = gw.q_conv1d, .out_addr = self.dAddr(self.sl.q_conv), .C = GDP_Q_DIM, .S = S };
            const ck = kabi.M5GdpConvArgs{ .x_addr = self.dAddr(self.sl.k_buf), .state_addr = gc.k_conv_va, .w_addr = gw.k_conv1d, .out_addr = self.dAddr(self.sl.k_conv), .C = GDP_K_DIM, .S = S };
            const cv = kabi.M5GdpConvArgs{ .x_addr = self.dAddr(self.sl.v_buf), .state_addr = gc.v_conv_va, .w_addr = gw.v_conv1d, .out_addr = self.dAddr(self.sl.v_conv), .C = GDP_V_DIM, .S = S };
            try sink.dispatch(&self.kernels.gdp_conv, .{ (GDP_Q_DIM + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, &cq);
            try sink.dispatch(&self.kernels.gdp_conv, .{ (GDP_K_DIM + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, &ck);
            try sink.dispatch(&self.kernels.gdp_conv, .{ (GDP_V_DIM + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, &cv);
            sink.barrier();

            if (S >= 8) {
                // 96-block split GDP (4x more SMs active!) -> F32 gated out in attn_mid -> BF16 o_norm in z_buf -> wo!
                const dg = kabi.M5GdpDeltaH3Args{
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
                    .out_addr = self.dAddr(self.sl.attn_mid),
                    .S = S,
                    .norm_eps = NORM_EPS,
                };
                try sink.dispatch(&self.kernels.gdp_delta_h3_split, .{ GDP_NH, 4, 1 }, .{ 128, 1, 1 }, &dg);
                sink.barrier();
                const on = kabi.M5GdpOnormArgs{
                    .in_f32_addr = self.dAddr(self.sl.attn_mid),
                    .o_norm_addr = gw.o_norm,
                    .out_bf16_addr = self.dAddr(self.sl.z_buf),
                    .norm_eps = NORM_EPS,
                };
                try sink.dispatch(&self.kernels.gdp_onorm, .{ S, GDP_NH, 1 }, .{ 64, 1, 1 }, &on);
                sink.barrier();
                try emitLinear(self, sink, self.dAddr(self.sl.z_buf), gw.wo, self.dAddr(self.sl.attn_out), 0, DIM, GDP_O_DIM, S, 0);
                sink.barrier();
            } else {
                const dg = kabi.M5GdpDeltaH3Args{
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
                    .out_addr = self.dAddr(self.sl.attn_mid),
                    .S = S,
                    .norm_eps = NORM_EPS,
                };
                try sink.dispatch(&self.kernels.gdp_delta_h3, .{ GDP_NH, 1, 1 }, .{ 512, 1, 1 }, &dg);
                sink.barrier();
                try emitLinear(self, sink, self.dAddr(self.sl.attn_mid), gw.wo, self.dAddr(self.sl.attn_out), 0, DIM, GDP_O_DIM, S, 0);
                sink.barrier();
            }
        }
    } else {
        const ai: usize = @intCast(d.mqa_idx);
        const ac = &self.mqa_caches[ai];
        const aw = &lw.mqa;

        // Q, K, V, and DSA idx_wk run concurrently!
        try emitLinear(self, sink, self.dAddr(self.sl.x_norm), aw.wq, self.dAddr(self.sl.q_buf), 0, MQA_Q_DIM, DIM, S, 0);
        try emitLinear(self, sink, self.dAddr(self.sl.x_norm), aw.wk, self.dAddr(self.sl.k_buf), 0, MQA_KV_DIM, DIM, S, 0);
        try emitLinear(self, sink, self.dAddr(self.sl.x_norm), aw.wv, self.dAddr(self.sl.v_buf), 0, MQA_KV_DIM, DIM, S, 0);
        try emitLinear(self, sink, self.dAddr(self.sl.x_norm), aw.idx_wk, self.dAddr(self.sl.dsa_k), 0, DSA_HD, DIM, S, 0);
        sink.barrier();

        const kvs = kabi.M5KvStoreArgs{
            .k_in_addr = self.dAddr(self.sl.k_buf),
            .v_in_addr = self.dAddr(self.sl.v_buf),
            .k_cache_addr = ac.k_va,
            .v_cache_addr = ac.v_va,
            .pos_addr = pos_addr,
            .pos0 = pos0,
            .S = S,
        };
        const kn = kabi.M5LayerNormArgs{
            .x_addr = self.dAddr(self.sl.dsa_k),
            .w_addr = aw.idx_k_norm_w,
            .b_addr = aw.idx_k_norm_b,
            .out_addr = ac.k_idx_va,
            .pos_addr = pos_addr,
            .dim = DSA_HD,
            .dst_pos0 = pos0,
            .eps = DSA_NORM_EPS,
        };
        try sink.dispatch(&self.kernels.kv_store, .{ S, 1, 1 }, .{ 32, 1, 1 }, &kvs);
        try sink.dispatch(&self.kernels.layernorm, .{ S, 1, 1 }, .{ 256, 1, 1 }, &kn);
        sink.barrier();

        if (need_sparse) {
            const qn = kabi.M5LayerNormArgs{
                .x_addr = self.dAddr(self.sl.x_norm),
                .w_addr = aw.idx_q_norm_w,
                .b_addr = aw.idx_q_norm_b,
                .out_addr = self.dAddr(self.sl.dsa_q_norm),
                .dim = DIM,
                .dst_pos0 = 0,
                .eps = DSA_NORM_EPS,
            };
            try sink.dispatch(&self.kernels.layernorm, .{ S, 1, 1 }, .{ 256, 1, 1 }, &qn);
            sink.barrier();
            try emitLinear(self, sink, self.dAddr(self.sl.dsa_q_norm), aw.idx_wq_b, self.dAddr(self.sl.dsa_q), 0, DSA_Q_DIM, DIM, S, 0);
            try emitLinear(self, sink, self.dAddr(self.sl.x_norm), aw.idx_weights_proj, self.dAddr(self.sl.dsa_w), 0, DSA_NH, DIM, S, 2);
            sink.barrier();

            // Process DSA score + topk in chunks of DSA_SCORE_BATCH (128) so dsa_scores stays fixed at 32 MiB!
            var dsa_off: u32 = 0;
            while (dsa_off < S) {
                const sub_s: u32 = @min(DSA_SCORE_BATCH, S - dsa_off);
                const sub_pos0: u32 = pos0 + dsa_off;
                const sub_max_kv: u32 = sub_pos0 + sub_s;
                const sc_a = kabi.M5DsaScoreArgs{
                    .q_idx_addr = self.dAddr(self.sl.dsa_q) + @as(u64, dsa_off) * DSA_Q_DIM * 2,
                    .k_idx_cache = ac.k_idx_va,
                    .w_idx_addr = self.dAddr(self.sl.dsa_w) + @as(u64, dsa_off) * DSA_NH * 4,
                    .scores_addr = self.dAddr(self.sl.dsa_scores),
                    .pos_addr = pos_addr,
                    .pos0 = sub_pos0,
                    .kv_stride = self.max_ctx,
                    .S = sub_s,
                };
                // Fixed 64-CTA grid-stride when recording ReplayGraph (pos_addr != 0) works for any ctx up to max_ctx!
                const score_grid_x: u32 = if (pos_addr != 0) 64 else (sub_max_kv + 7) / 8;
                try sink.dispatch(&self.kernels.dsa_score, .{ score_grid_x, sub_s, 1 }, .{ 256, 1, 1 }, &sc_a);
                sink.barrier();

                const tk_a = kabi.M5DsaTopkArgs{
                    .scores_addr = self.dAddr(self.sl.dsa_scores),
                    .topk_addr = self.dAddr(self.sl.dsa_topk) + @as(u64, dsa_off) * DSA_TOPK * 4,
                    .pos_addr = pos_addr,
                    .pos0 = sub_pos0,
                    .kv_stride = self.max_ctx,
                    .topk = DSA_TOPK,
                };
                try sink.dispatch(&self.kernels.dsa_topk, .{ sub_s, 1, 1 }, .{ 256, 1, 1 }, &tk_a);
                sink.barrier();
                dsa_off += sub_s;
            }
        }

        const sdpa_a = kabi.M5SparseMqaSdpaArgs{
            .q_addr = self.dAddr(self.sl.q_buf),
            .k_cache_addr = ac.k_va,
            .v_cache_addr = ac.v_va,
            .topk_addr = if (need_sparse) self.dAddr(self.sl.dsa_topk) else 0,
            .out_addr = self.dAddr(self.sl.attn_mid),
            .pos_addr = pos_addr,
            .pos0 = pos0,
            .topk = DSA_TOPK,
            .scale = 0.0625,
        };
        try sink.dispatch(&self.kernels.sparse_mqa_sdpa, .{ MQA_NH, S, 1 }, .{ 256, 1, 1 }, &sdpa_a);
        sink.barrier();

        try emitLinear(self, sink, self.dAddr(self.sl.attn_mid), aw.wo, self.dAddr(self.sl.attn_out), 0, DIM, MQA_Q_DIM, S, 0);
        sink.barrier();
    }

    const ww = kabi.M5WideWriteArgs{
        .streams_addr = self.dAddr(self.sl.streams),
        .update1_addr = self.dAddr(self.sl.attn_out),
        .w0 = lw.attn_write.w[0],
        .w1 = lw.attn_write.w[1],
        .w2 = lw.attn_write.w[2],
        .ret0 = lw.attn_write.ret[0],
        .ret1 = lw.attn_write.ret[1],
        .ret2 = lw.attn_write.ret[2],
        .dim = DIM,
        .mode = 0,
    };
    try sink.queueWideWrite(&self.kernels, ww, S);
}

pub fn emitDenseFfn(self: *Mistral5Nv, sink: *DispatchSink, lw: *const LayerWeights, S: u32) !void {
    const rn = kabi.M5WideReadNormArgs{
        .streams_addr = self.dAddr(self.sl.streams),
        .norm1_w_addr = lw.ffn_norm,
        .out1_addr = self.dAddr(self.sl.x_norm),
        .r1_0 = lw.ffn_read.r[0],
        .r1_1 = lw.ffn_read.r[1],
        .r1_2 = lw.ffn_read.r[2],
        .eps = NORM_EPS,
        .dim = DIM,
        .num_streams = NUM_STREAMS,
    };
    try sink.emitWideReadNorm(&self.kernels, rn, S, true);
    try emitLinear(self, sink, self.dAddr(self.sl.x_norm), lw.dense_ffn.w1, self.dAddr(self.sl.ffn_mid), 0, DENSE_FFN_INTER, DIM, S, 1);
    sink.barrier();
    try emitLinear(self, sink, self.dAddr(self.sl.ffn_mid), lw.dense_ffn.w2, self.dAddr(self.sl.sh_out), 0, DIM, DENSE_FFN_INTER, S, 0);
    sink.barrier();

    const ww = kabi.M5WideWriteArgs{
        .streams_addr = self.dAddr(self.sl.streams),
        .update1_addr = self.dAddr(self.sl.sh_out),
        .w0 = lw.ffn_write.w[0],
        .w1 = lw.ffn_write.w[1],
        .w2 = lw.ffn_write.w[2],
        .ret0 = lw.ffn_write.ret[0],
        .ret1 = lw.ffn_write.ret[1],
        .ret2 = lw.ffn_write.ret[2],
        .dim = DIM,
        .mode = 0,
    };
    try sink.queueWideWrite(&self.kernels, ww, S);
}

pub fn emitMoePre(self: *Mistral5Nv, sink: *DispatchSink, lw: *const LayerWeights, S: u32, use_hybrid: bool) !void {
    const mw = &lw.moe;
    // ALWAYS keep lat_in, moe_idx, and moe_w in 1.8 TB/s VRAM for hot GPU experts!
    // In hybrid decode, m5_moe_router mirrors lat_in + idx + w to host-mapped io_buf right before sysBarrier(),
    // eliminating 840 MiB/token of uncached PCIe reads by hot GPU experts & guaranteeing GPU->CPU visibility!
    const rn = kabi.M5WideReadNormArgs{
        .streams_addr = self.dAddr(self.sl.streams),
        .norm1_w_addr = lw.ffn_norm,
        .out1_addr = self.dAddr(self.sl.x_norm),
        .r1_0 = lw.ffn_read.r[0],
        .r1_1 = lw.ffn_read.r[1],
        .r1_2 = lw.ffn_read.r[2],
        .eps = NORM_EPS,
        .dim = DIM,
        .num_streams = NUM_STREAMS,
    };
    // Fused wide_write_read_norm runs CONCURRENTLY with shortcut gate_w & down_proj!
    try sink.emitWideReadNorm(&self.kernels, rn, S, false);
    try emitLinear(self, sink, self.dAddr(self.sl.shortcut), mw.gate_w, self.dAddr(self.sl.moe_logits), 0, MOE_NUM_EXPERTS, DIM, S, 2);
    try emitLinear(self, sink, self.dAddr(self.sl.shortcut), mw.down_proj, self.dAddr(self.sl.lat_in), 0, MOE_LATENT, DIM, S, 0);
    sink.barrier();

    const rtr = kabi.M5MoeRouterArgs{
        .logits_f32_addr = self.dAddr(self.sl.moe_logits),
        .bias_f32_addr = mw.router_biases,
        .idx_out_addr = self.dAddr(self.sl.moe_idx),
        .w_out_addr = self.dAddr(self.sl.moe_w),
        .hyb_idx_out_addr = if (use_hybrid) self.ioAddr(self.io_layout.hyb_idx) else 0,
        .hyb_w_out_addr = if (use_hybrid) self.ioAddr(self.io_layout.hyb_w) else 0,
        .hyb_lat_src_addr = if (use_hybrid) self.dAddr(self.sl.lat_in) else 0,
        .hyb_lat_dst_addr = if (use_hybrid) self.ioAddr(self.io_layout.hyb_lat_in) else 0,
        .num_experts = MOE_NUM_EXPERTS,
        .top_k = MOE_TOP_K,
        .routed_scale = MOE_ROUTED_SCALE,
        .lat_dim = MOE_LATENT,
    };
    try sink.dispatch(&self.kernels.moe_router, .{ S, 1, 1 }, .{ 256, 1, 1 }, &rtr);
    if (use_hybrid) {
        sink.sysBarrier();
    } else {
        sink.barrier();
    }
}

pub fn emitMoeUpAndWrite(self: *Mistral5Nv, sink: *DispatchSink, lw: *const LayerWeights, S: u32) !void {
    const mw = &lw.moe;
    try emitLinear(self, sink, self.dAddr(self.sl.lat_norm), mw.up_proj, self.dAddr(self.sl.routed_out), 0, DIM, MOE_LATENT, S, 0);
    sink.barrier();
    const ww = kabi.M5WideWriteArgs{
        .streams_addr = self.dAddr(self.sl.streams),
        .update1_addr = self.dAddr(self.sl.sh_out),
        .update2_addr = self.dAddr(self.sl.routed_out),
        .w0 = lw.ffn_write.w[0],
        .w1 = lw.ffn_write.w[1],
        .w2 = lw.ffn_write.w[2],
        .ret0 = lw.ffn_write.ret[0],
        .ret1 = lw.ffn_write.ret[1],
        .ret2 = lw.ffn_write.ret[2],
        .dim = DIM,
        .mode = 0,
    };
    try sink.queueWideWrite(&self.kernels, ww, S);
}

pub fn emitFoldedRoutedNorm(self: *Mistral5Nv, sink: *DispatchSink, mw: *const MoeWeights, S: u32) !void {
    // Exact FP32 merge + RMSNorm of GPU hot sum (`lat_out`) + CPU cold sum (`hyb_cpu_out`),
    // folded as Node 0 of the next pre/tail ReplayGraph -> zero extra compute kicks!
    const rn_lat = kabi.M5WideReadNormArgs{
        .streams_addr = self.dAddr(self.sl.lat_out),
        .norm1_w_addr = mw.routed_norm,
        .out1_addr = self.dAddr(self.sl.lat_norm),
        .add_f32_addr = self.ioAddr(self.io_layout.hyb_cpu_out),
        .eps = NORM_EPS,
        .dim = MOE_LATENT,
        .num_streams = 1,
        .in_f32 = 1,
    };
    try sink.dispatch(&self.kernels.wide_read_norm, .{ S, 1, 1 }, .{ 256, 1, 1 }, &rn_lat);
    sink.barrier();
}

pub fn recordHybridOvSegment(self: *Mistral5Nv, sink: *DispatchSink, mi: usize, S: u32) !void {
    const cur_li = self.moe_layer_idx[mi];
    const mw = &self.layers[cur_li].moe;

    // Shared W1 and Hot Routed W1 are 100% independent -> execute CONCURRENTLY on SMs!
    try emitLinear(self, sink, self.dAddr(self.sl.x_norm), mw.sh_w1, self.dAddr(self.sl.ffn_mid), 0, MOE_SHARED_INTER, DIM, S, 1);
    const w1_a = kabi.M5MoeW1TierArgs{
        .x_addr = self.dAddr(self.sl.lat_in),
        .table_addr = mw.table_va,
        .idx_addr = self.dAddr(self.sl.moe_idx),
        .out_addr = self.dAddr(self.sl.moe_mid),
        .H = MOE_INTER,
        .K = MOE_LATENT,
        .top_k = MOE_TOP_K,
        .skip_cold = 1,
    };
    try sink.dispatch(&self.kernels.mxfp4_moe_w1_tier, .{ MOE_INTER / 4, MOE_TOP_K, S }, .{ 128, 1, 1 }, &w1_a);
    sink.barrier();

    // Shared W2 and Hot Routed W2 (exact FP32 -> 0.0f when all cold!) execute CONCURRENTLY on SMs!
    try emitLinear(self, sink, self.dAddr(self.sl.ffn_mid), mw.sh_w2, self.dAddr(self.sl.sh_out), 0, DIM, MOE_SHARED_INTER, S, 0);
    const w2_a = kabi.M5MoeW2TierArgs{
        .mid_addr = self.dAddr(self.sl.moe_mid),
        .table_addr = mw.table_va,
        .idx_addr = self.dAddr(self.sl.moe_idx),
        .rw_addr = self.dAddr(self.sl.moe_w),
        .cpu_out_addr = 0,
        .out_addr = self.dAddr(self.sl.lat_out),
        .M = MOE_LATENT,
        .K = MOE_INTER,
        .top_k = MOE_TOP_K,
        .skip_cold = 1 | 2, // bit 0 = skip_cold, bit 1 = exact FP32 output
    };
    try sink.dispatch(&self.kernels.mxfp4_moe_w2_tier, .{ MOE_LATENT / 4, S, 1 }, .{ 128, 1, 1 }, &w2_a);
    sink.barrier();
}

pub fn recordHybridPreSegment(self: *Mistral5Nv, sink: *DispatchSink, mi: usize, S: u32, pos0: u32, pos_addr: u64, need_sparse: bool, src_bank: u2) !void {
    const cur_li = self.moe_layer_idx[mi];
    const use_3bank_s2 = (S == 2);
    if (mi == 0) {
        const emb_args = kabi.M5EmbedWideArgs{
            .w_addr = self.tok_embeddings,
            .out_bf16 = self.dAddr(self.sl.streams),
            .tok_ids_addr = self.ioAddr(self.io_layout.tok_ids),
            .tok_id = 0,
            .dim = DIM,
            .vocab_size = VOCAB,
            .tile_count = NUM_STREAMS,
        };
        try sink.dispatch(&self.kernels.embed_wide, .{ S, 1, 1 }, .{ 256, 1, 1 }, &emb_args);
        sink.barrier();
        for (0..cur_li) |li| {
            const lw = &self.layers[li];
            if (lw.desc.kind == .dense_ffn_only) {
                try emitDenseFfn(self, sink, lw, S);
            } else {
                try emitMixer(self, sink, lw, S, pos0, pos_addr, need_sparse, src_bank, use_3bank_s2);
            }
        }
    } else {
        const prev_li = self.moe_layer_idx[mi - 1];
        try emitFoldedRoutedNorm(self, sink, &self.layers[prev_li].moe, S);
        try emitMoeUpAndWrite(self, sink, &self.layers[prev_li], S);
        for (prev_li + 1..cur_li) |li| {
            const lw = &self.layers[li];
            if (lw.desc.kind == .dense_ffn_only) {
                try emitDenseFfn(self, sink, lw, S);
            } else {
                try emitMixer(self, sink, lw, S, pos0, pos_addr, need_sparse, src_bank, use_3bank_s2);
            }
        }
    }
    try emitMixer(self, sink, &self.layers[cur_li], S, pos0, pos_addr, need_sparse, src_bank, use_3bank_s2);
    try emitMoePre(self, sink, &self.layers[cur_li], S, true);
}

pub fn recordHybridTailSegment(self: *Mistral5Nv, sink: *DispatchSink, S: u32, src_bank: u2) !void {
    const last_li = self.moe_layer_idx[self.num_moe - 1];
    const use_3bank_s2 = (S == 2);
    try emitFoldedRoutedNorm(self, sink, &self.layers[last_li].moe, S);
    try emitMoeUpAndWrite(self, sink, &self.layers[last_li], S);
    for (last_li + 1..self.num_layers) |li| {
        const lw = &self.layers[li];
        if (lw.desc.kind == .dense_ffn_only) {
            try emitDenseFfn(self, sink, lw, S);
        } else {
            try emitMixer(self, sink, lw, S, 0, self.ioAddr(self.io_layout.cur_pos), false, src_bank, use_3bank_s2);
        }
    }
    const rn_out = kabi.M5WideReadNormArgs{
        .streams_addr = self.dAddr(self.sl.streams),
        .norm1_w_addr = self.output_norm,
        .out1_addr = self.dAddr(self.sl.x_norm),
        .r1_0 = self.readout_read.r[0],
        .r1_1 = self.readout_read.r[1],
        .r1_2 = self.readout_read.r[2],
        .eps = NORM_EPS,
        .dim = DIM,
        .num_streams = NUM_STREAMS,
    };
    try sink.emitWideReadNorm(&self.kernels, rn_out, S, true);
    if (S == 2) {
        if (self.mtp) |*mw| {
            // Save un-normalized wide-residual readout vectors `h_save[0..1]` for MTP observe/draft!
            const sv = kabi.M5MtpMixArgs{
                .emb_w_addr = self.tok_embeddings,
                .tok_ids_addr = self.ioAddr(self.io_layout.tok_ids),
                .h_addr = self.dAddr(self.sl.streams),
                .norm_e_addr = mw.norm_e,
                .norm_h_addr = mw.norm_h,
                .out_eh_addr = self.dAddr(self.sl.mtp_eh),
                .h_save_addr = self.dAddr(self.sl.mtp_h_save),
                .r0 = self.readout_read.r[0],
                .r1 = self.readout_read.r[1],
                .r2 = self.readout_read.r[2],
                .eps = NORM_EPS,
                .dim = DIM,
                .vocab_size = VOCAB,
                .num_streams = NUM_STREAMS,
                .flags = 0,
            };
            try sink.dispatch(&self.kernels.mtp_mix, .{ 2, 1, 1 }, .{ 256, 1, 1 }, &sv);
            sink.barrier();
        }
    }
    try emitLmHead(self, sink, true, S);
}

pub fn ensureDecodeGraphs(self: *Mistral5Nv) !void {
    if (self.tail_graph != null) return;
    const pos_va = self.ioAddr(self.io_layout.cur_pos);
    for (0..self.num_moe) |mi| {
        const cur_li = self.moe_layer_idx[mi];
        const is_mqa = (self.layers[cur_li].desc.kind == .mqa_moe);
        self.pre_graph_has_mqa[mi] = is_mqa;
        if (self.pre_graphs[mi] == null) {
            var g = hal.nv_replay.NvReplayGraph.init(self.allocator);
            errdefer g.deinit(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, &self.dev.nv.compute);
            var sink = DispatchSink{ .dev = self.dev, .graph = &g };
            try recordHybridPreSegment(self, &sink, mi, 1, 0, pos_va, false, 0);
            try g.compileFlatVram(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, &self.dev.nv.copy);
            self.pre_graphs[mi] = g;
        }
        if (is_mqa and self.sparse_pre_graphs[mi] == null) {
            var sg = hal.nv_replay.NvReplayGraph.init(self.allocator);
            errdefer sg.deinit(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, &self.dev.nv.compute);
            var ssink = DispatchSink{ .dev = self.dev, .graph = &sg };
            try recordHybridPreSegment(self, &ssink, mi, 1, 0, pos_va, true, 0);
            try sg.compileFlatVram(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, &self.dev.nv.copy);
            self.sparse_pre_graphs[mi] = sg;
        }
        if (self.ov_graphs[mi] == null) {
            var og = hal.nv_replay.NvReplayGraph.init(self.allocator);
            errdefer og.deinit(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, &self.dev.nv.compute);
            var osink = DispatchSink{ .dev = self.dev, .graph = &og };
            try recordHybridOvSegment(self, &osink, mi, 1);
            try og.compileFlatVram(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, &self.dev.nv.copy);
            self.ov_graphs[mi] = og;
        }
    }
    if (self.tail_graph == null) {
        var tg = hal.nv_replay.NvReplayGraph.init(self.allocator);
        errdefer tg.deinit(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, &self.dev.nv.compute);
        var tsink = DispatchSink{ .dev = self.dev, .graph = &tg };
        try recordHybridTailSegment(self, &tsink, 1, 0);
        try tg.compileFlatVram(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, &self.dev.nv.copy);
        self.tail_graph = tg;
    }
}

pub fn ensureS2DecodeGraphs(self: *Mistral5Nv) !void {
    if (self.s2_graphs_ready) return;
    const pos_va = self.ioAddr(self.io_layout.cur_pos);
    for (0..self.num_moe) |mi| {
        const cur_li = self.moe_layer_idx[mi];
        const is_mqa = (self.layers[cur_li].desc.kind == .mqa_moe);
        self.pre_graph_has_mqa[mi] = is_mqa;
        if (self.s2_ov_graphs[mi] == null) {
            var og = hal.nv_replay.NvReplayGraph.init(self.allocator);
            errdefer og.deinit(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, &self.dev.nv.compute);
            var osink = DispatchSink{ .dev = self.dev, .graph = &og };
            try recordHybridOvSegment(self, &osink, mi, 2);
            try og.compileFlatVram(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, &self.dev.nv.copy);
            self.s2_ov_graphs[mi] = og;
        }
        for (0..3) |bi| {
            const bank: u2 = @intCast(bi);
            if (self.s2_pre_graphs[bi][mi] == null) {
                var g = hal.nv_replay.NvReplayGraph.init(self.allocator);
                errdefer g.deinit(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, &self.dev.nv.compute);
                var sink = DispatchSink{ .dev = self.dev, .graph = &g };
                try recordHybridPreSegment(self, &sink, mi, 2, 0, pos_va, false, bank);
                try g.compileFlatVram(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, &self.dev.nv.copy);
                self.s2_pre_graphs[bi][mi] = g;
            }
            if (is_mqa and self.s2_sparse_pre_graphs[bi][mi] == null) {
                var sg = hal.nv_replay.NvReplayGraph.init(self.allocator);
                errdefer sg.deinit(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, &self.dev.nv.compute);
                var ssink = DispatchSink{ .dev = self.dev, .graph = &sg };
                try recordHybridPreSegment(self, &ssink, mi, 2, 0, pos_va, true, bank);
                try sg.compileFlatVram(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, &self.dev.nv.copy);
                self.s2_sparse_pre_graphs[bi][mi] = sg;
            }
        }
    }
    for (0..3) |bi| {
        const bank: u2 = @intCast(bi);
        if (self.s2_tail_graphs[bi] == null) {
            var tg = hal.nv_replay.NvReplayGraph.init(self.allocator);
            errdefer tg.deinit(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, &self.dev.nv.compute);
            var tsink = DispatchSink{ .dev = self.dev, .graph = &tg };
            try recordHybridTailSegment(self, &tsink, 2, bank);
            try tg.compileFlatVram(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, &self.dev.nv.copy);
            self.s2_tail_graphs[bi] = tg;
        }
    }
    self.s2_graphs_ready = true;
}

/// Ultra-fast `S=1` Hybrid CPU+GPU decode:
///   - Only **57 VRAM ReplayGraph kicks** & **29 host waits** per token (down from 169 kicks / 57 waits!)
///   - Concurrent `(sh_w1 || hot_w1) -> (sh_w2 || hot_w2)` in `ov_graphs[mi]` overlapped with CPU cold!
///   - Zero CPU wait on `ov_graphs[mi]`: hardware WFI orders `ov_graphs[mi]` before folded `rn_lat` in `pre_graphs[mi+1]`!
///   - Global end-of-token top-4 admission-gated promotion across all 28 MoE layers!
pub fn emitMtpObserveOnly(
    self: *Mistral5Nv,
    sink: *DispatchSink,
    mw: *const MtpWeights,
    tok_ids_addr: u64,
    h_addr: u64,
    num_streams: u32,
    mtp_pos0: u32,
    S: u32,
) !void {
    const mix = kabi.M5MtpMixArgs{
        .emb_w_addr = self.tok_embeddings,
        .tok_ids_addr = tok_ids_addr,
        .h_addr = h_addr,
        .norm_e_addr = mw.norm_e,
        .norm_h_addr = mw.norm_h,
        .out_eh_addr = self.dAddr(self.sl.mtp_eh),
        .h_save_addr = 0,
        .r0 = self.readout_read.r[0],
        .r1 = self.readout_read.r[1],
        .r2 = self.readout_read.r[2],
        .eps = NORM_EPS,
        .dim = DIM,
        .vocab_size = VOCAB,
        .num_streams = num_streams,
        .flags = 0,
    };
    try sink.dispatch(&self.kernels.mtp_mix, .{ S, 1, 1 }, .{ 256, 1, 1 }, &mix);
    try emitLinear(self, sink, self.dAddr(self.sl.mtp_eh), mw.eh_linear, self.dAddr(self.sl.mtp_x), 0, DIM, DIM * 2, S, 0);

    const rn = kabi.M5WideReadNormArgs{
        .streams_addr = self.dAddr(self.sl.mtp_x),
        .norm1_w_addr = mw.attn_norm,
        .out1_addr = self.dAddr(self.sl.x_norm),
        .eps = NORM_EPS,
        .dim = DIM,
        .num_streams = 1,
    };
    try sink.dispatch(&self.kernels.wide_read_norm, .{ S, 1, 1 }, .{ 256, 1, 1 }, &rn);

    const aw = &mw.mqa;
    const ac = &mw.kv_cache;
    try emitLinear(self, sink, self.dAddr(self.sl.x_norm), aw.wk, self.dAddr(self.sl.k_buf), 0, MQA_KV_DIM, DIM, S, 0);
    try emitLinear(self, sink, self.dAddr(self.sl.x_norm), aw.wv, self.dAddr(self.sl.v_buf), 0, MQA_KV_DIM, DIM, S, 0);
    try emitLinear(self, sink, self.dAddr(self.sl.x_norm), aw.idx_wk, self.dAddr(self.sl.dsa_k), 0, DSA_HD, DIM, S, 0);

    const kvs = kabi.M5KvStoreArgs{
        .k_in_addr = self.dAddr(self.sl.k_buf),
        .v_in_addr = self.dAddr(self.sl.v_buf),
        .k_cache_addr = ac.k_va,
        .v_cache_addr = ac.v_va,
        .pos_addr = 0,
        .pos0 = mtp_pos0,
        .S = S,
    };
    const kn = kabi.M5LayerNormArgs{
        .x_addr = self.dAddr(self.sl.dsa_k),
        .w_addr = aw.idx_k_norm_w,
        .b_addr = aw.idx_k_norm_b,
        .out_addr = ac.k_idx_va,
        .pos_addr = 0,
        .dim = DSA_HD,
        .dst_pos0 = mtp_pos0,
        .eps = DSA_NORM_EPS,
    };
    try sink.dispatch(&self.kernels.kv_store, .{ S, 1, 1 }, .{ 32, 1, 1 }, &kvs);
    try sink.dispatch(&self.kernels.layernorm, .{ S, 1, 1 }, .{ 256, 1, 1 }, &kn);
}

/// Observe all causal MTP `(token_{p+1}, h_p)` pairs from the current `forwardBatch` streams
/// and save `h_{pos0+S-1}` into `sl.mtp_prev_tail` for subsequent chunks or `mtpDraftInitial`.
pub fn observeMtpFromStreams(self: *Mistral5Nv, sink: *DispatchSink, pos0: u32, S: u32) !void {
    const mw = &(self.mtp orelse return);
    if (pos0 > 0 and !self.mtp_ready) return;

    // 1. Pair `tokens[0]` with previously saved `h_{pos0-1}` in `sl.mtp_prev_tail`
    if (pos0 > 0 and self.mtp_ready) {
        if (self.mtp_pos == pos0) self.mtp_pos = pos0 - 1;
        try emitMtpObserveOnly(
            self,
            sink,
            mw,
            self.ioAddr(self.io_layout.tok_ids),
            self.dAddr(self.sl.mtp_prev_tail),
            1,
            pos0 - 1,
            1,
        );
        self.mtp_pos = pos0;
    } else {
        self.mtp_pos = 0;
    }

    // 2. Pair `tokens[1..S-1]` with `sl.streams[0..S-2]`
    if (S > 1) {
        try emitMtpObserveOnly(
            self,
            sink,
            mw,
            self.ioAddr(self.io_layout.tok_ids) + 4,
            self.dAddr(self.sl.streams),
            NUM_STREAMS,
            pos0,
            S - 1,
        );
        self.mtp_pos = pos0 + S - 1;
    }

    // 3. Save `h_{pos0+S-1}` (un-normalized wide readout of `sl.streams[S-1]`) into `sl.mtp_prev_tail`
    const last_streams_va = self.dAddr(self.sl.streams) + @as(u64, S - 1) * NUM_STREAMS * DIM * 2;
    const sv = kabi.M5MtpMixArgs{
        .emb_w_addr = self.tok_embeddings,
        .tok_ids_addr = self.ioAddr(self.io_layout.tok_ids),
        .h_addr = last_streams_va,
        .norm_e_addr = mw.norm_e,
        .norm_h_addr = mw.norm_h,
        .out_eh_addr = self.dAddr(self.sl.mtp_eh),
        .h_save_addr = self.dAddr(self.sl.mtp_prev_tail),
        .r0 = self.readout_read.r[0],
        .r1 = self.readout_read.r[1],
        .r2 = self.readout_read.r[2],
        .eps = NORM_EPS,
        .dim = DIM,
        .vocab_size = VOCAB,
        .num_streams = NUM_STREAMS,
        .flags = 0,
    };
    try sink.dispatch(&self.kernels.mtp_mix, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &sv);
    self.mtp_ready = true;
}
