//! Shared Qwen4-35B-A3B GLSL/UMA replay-graph emitters used identically by
//! Apple AGX (`models/agx/qwen4_graphs.zig`, barrier `.g13x`) and
//! Intel Xe3 (`models/intel/qwen4_graphs.zig`, barrier `.compute`).

const q4_abi = @import("../../kernels/glsl/qwen4_abi.zig");
const q4_w = @import("qwen4_weights.zig");

const DIM = q4_w.DIM;
const HC_COUNT = q4_w.HC_COUNT;
const HC_DIM = q4_w.HC_DIM;
const VOCAB = q4_w.VOCAB;
const RMS_EPS = q4_w.RMS_EPS;
const ROPE_THETA = q4_w.ROPE_THETA;
const MAX_CANDS = q4_w.MAX_CANDS;

pub fn recordEmbed(comptime barrier: anytype, self: anytype, g: anytype, tok_ids_addr: u64, out_addr: u64, S: u32, tile_count: u32) !void {
    try g.add(self.kernels.embed_affine8, .{ S, 1, 1 }, q4_abi.EmbedAffine8Args{
        .w_addr = self.embed_tokens.w,
        .s_addr = self.embed_tokens.s,
        .b_addr = self.embed_tokens.b,
        .out_bf16 = out_addr,
        .tok_ids_addr = tok_ids_addr,
        .dim = DIM,
        .group_size = self.embed_tokens.group_size,
        .tile_count = tile_count,
    }, barrier);
}

pub fn recordPleLayer1(comptime barrier: anytype, self: anytype, g: anytype, S: u32, save_hist: bool) !void {
    try self.recordQmm8(g, self.ple.key_proj, self.dAddr(self.sl.ple_emb), self.dAddr(self.sl.ple_key), 0, HC_DIM, DIM, S, 0, .none);
    try self.recordQmm8(g, self.ple.value_proj, self.dAddr(self.sl.ple_emb), self.dAddr(self.sl.ple_val), 0, DIM, DIM, S, 0, barrier);
    try g.add(self.kernels.ple_post, .{ HC_COUNT, S, 1 }, q4_abi.PlePostArgs{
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
    }, barrier);
    try g.add(self.kernels.ple_post, .{ (HC_DIM + 255) / 256, 1, 1 }, q4_abi.PlePostArgs{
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
    }, barrier);
}

pub fn recordAttnQkRope(
    comptime barrier: anytype,
    self: anytype,
    g: anytype,
    kv_base: u64,
    ac: anytype,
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
    try g.add(self.kernels.attn_qk_rope_q8, .{ 20, S, 1 }, q4_abi.AttnQkRopeQ8Args{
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
    }, barrier);
}

pub fn recordPrefillMtpObserve(comptime barrier: anytype, self: anytype, g: anytype, S: u32, is_first: bool, mtp_pos0: u32) !void {
    if (!is_first) {
        try g.add(self.kernels.mtp_prep, .{ HC_DIM / 256, 1, 1 }, q4_abi.MtpPrepArgs{ .a_addr = self.dAddr(self.sl.mtp_prev_tail), .c_addr = self.dAddr(self.sl.mtp_hidden_in), .dim = HC_DIM, .eps = 0.0, .mode = 2 }, barrier);
    }
    if (S > 1) {
        const shift: u64 = if (!is_first) 1 else 0;
        try g.add(self.kernels.mtp_prep, .{ (HC_DIM * (S - 1)) / 256, 1, 1 }, q4_abi.MtpPrepArgs{ .a_addr = self.dAddr(self.sl.hyper), .c_addr = self.dAddr(self.sl.mtp_hidden_in) + shift * HC_DIM * 2, .dim = HC_DIM * (S - 1), .eps = 0.0, .mode = 2 }, .none);
    }
    try g.add(self.kernels.mtp_prep, .{ HC_DIM / 256, 1, 1 }, q4_abi.MtpPrepArgs{ .a_addr = self.dAddr(self.sl.hyper) + @as(u64, S - 1) * HC_DIM * 2, .c_addr = self.dAddr(self.sl.mtp_prev_tail), .dim = HC_DIM, .eps = 0.0, .mode = 2 }, barrier);
    const obs_count: u32 = if (is_first) (S - 1) else S;
    if (obs_count > 0) {
        const obs_tok_addr = self.ioAddr(self.io_layout.tok_ids) + (if (is_first) @as(u64, 4) else @as(u64, 0));
        try self.recordMtpStep(g, self.mtp.?, obs_tok_addr, self.dAddr(self.sl.mtp_hidden_in), obs_count, mtp_pos0, 0, 0, false, 0, 0);
    }
}

pub fn recordStandardHead(comptime barrier: anytype, self: anytype, g: anytype, S: u32) !void {
    try self.recordHcMix(g, self.final_mixer, self.dAddr(self.sl.hyper) + @as(u64, S - 1) * HC_DIM * 2, 1);
    try g.add(self.kernels.qmm_affine6, .{ (VOCAB + 3) / 4, 1, 1 }, q4_abi.QmmAffine6Args{
        .x_addr = self.dAddr(self.sl.mixed),
        .w_addr = self.lm_head.w,
        .s_addr = self.lm_head.s,
        .b_addr = self.lm_head.b,
        .y_addr = self.dAddr(self.sl.logits_bf16),
        .M = VOCAB,
        .K = DIM,
        .group_size = self.lm_head.group_size,
        .S = 1,
    }, barrier);
    var am: q4_abi.ArgmaxFastArgs = .{
        .logits_bf16 = self.dAddr(self.sl.logits_bf16),
        .part_val_addr = self.dAddr(self.sl.argmax_part_val),
        .part_idx_addr = self.dAddr(self.sl.argmax_part_idx),
        .out_tok_addr = self.ioAddr(self.io_layout.out_tok),
        .out_val_addr = self.ioAddr(self.io_layout.out_val),
        .vocab_size = VOCAB,
        .phase = 0,
    };
    try g.add(self.kernels.argmax_fast, .{ 64, 1, 1 }, am, barrier);
    am.phase = 1;
    am.cand_cnt_addr = self.dAddr(self.sl.cand_cnt);
    try g.add(self.kernels.argmax_fast, .{ 1, 1, 1 }, am, barrier);
    try g.add(self.kernels.cand_compact, .{ 64, 1, 1 }, q4_abi.CandCompactArgs{
        .logits_bf16 = self.dAddr(self.sl.logits_bf16),
        .out_val_addr = self.ioAddr(self.io_layout.out_val),
        .cand_cnt_addr = self.dAddr(self.sl.cand_cnt),
        .cand_ids_addr = self.ioAddr(self.io_layout.cand_ids),
        .cand_vals_addr = self.ioAddr(self.io_layout.cand_vals),
        .vocab_size = VOCAB,
        .max_cands = MAX_CANDS,
        .delta = 0.0,
        .delta_addr = self.ioAddr(self.io_layout.cand_delta),
    }, barrier);
}
