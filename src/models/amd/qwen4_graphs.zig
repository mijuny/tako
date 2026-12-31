//! Composable Bare-Metal AMD RDNA 4 (`gfx1200`) Qwen4-35B-A3B AQL Replay Graph Emitters.

const std = @import("std");
const replay = @import("../../hal/amd/replay.zig");
const kabi = @import("../../kernels/amd/abi.zig");
const sabi = @import("../../kernels/abi.zig");
const qw = @import("qwen4_weights.zig");
const q4_mod = @import("../qwen4_amd.zig");

const Qwen4Amd = q4_mod.Qwen4Amd;
const QuantLinear = qw.QuantLinear;
const HcWeights = qw.HcWeights;
const LayerWeights = qw.LayerWeights;
const MtpWeights = qw.MtpWeights;
const AttnCacheEntry = qw.AttnCacheEntry;

const DIM = qw.DIM;
const HC_COUNT = qw.HC_COUNT;
const HC_DIM = qw.HC_DIM;
const HC_LOWRANK = qw.HC_LOWRANK;
const GDN_NV = qw.GDN_NV;
const GDN_DK = qw.GDN_DK;
const GDN_DV = qw.GDN_DV;
const GDN_KEY_DIM = qw.GDN_KEY_DIM;
const GDN_VAL_DIM = qw.GDN_VAL_DIM;
const GDN_CONV_DIM = qw.GDN_CONV_DIM;
const ATTN_NH = qw.ATTN_NH;
const ATTN_NKV = qw.ATTN_NKV;
const ATTN_HD = qw.ATTN_HD;
const ATTN_Q_DIM = qw.ATTN_Q_DIM;
const ATTN_QG_DIM = qw.ATTN_QG_DIM;
const ATTN_KV_DIM = qw.ATTN_KV_DIM;
const NUM_EXPERTS = qw.NUM_EXPERTS;
const MAX_TIER_LAYERS = qw.MAX_TIER_LAYERS;
const TOP_K = qw.TOP_K;
const MOE_INTER = qw.MOE_INTER;
const SHARED_INTER = qw.SHARED_INTER;
const VOCAB = qw.VOCAB;
const RMS_EPS = qw.RMS_EPS;
const ROPE_THETA = qw.ROPE_THETA;
const MAX_SPLIT_SLOTS = qw.MAX_SPLIT_SLOTS;
const MAX_MOE_TILES = qw.MAX_MOE_TILES;
const MAX_CANDS = qw.MAX_CANDS;

pub fn recordQmm8(
    self: *const Qwen4Amd,
    g: *replay.AmdReplayGraph,
    q: QuantLinear,
    x_addr: u64,
    y_addr: u64,
    extra_addr: u64,
    M: u32,
    K: u32,
    group_size: u32,
    S: u32,
    out_mode: u32,
) !void {
    const args = sabi.Qwen4QmmAffine8Args{
        .x_addr = x_addr,
        .w_addr = q.w,
        .s_addr = q.s,
        .b_addr = q.b,
        .y_addr = y_addr,
        .extra_addr = extra_addr,
        .M = M,
        .K = K,
        .group_size = group_size,
        .S = S,
        .out_mode = out_mode,
    };
    if (S >= 16 and M >= 16 and (K % group_size == 0)) {
        try g.addDispatch(self.kernels.qmm_affine8_wmma, .{ (M + 63) / 64, (S + 15) / 16, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&args));
    } else if (S == 2) {
        try g.addDispatch(self.kernels.qmm_affine8_s2, .{ (M + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&args));
    } else {
        try g.addDispatch(self.kernels.qmm_affine8, .{ (M + 3) / 4, S, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&args));
    }
}

pub fn recordHcMix(self: *const Qwen4Amd, g: *replay.AmdReplayGraph, hc: HcWeights, hyper_addr: u64, S: u32) !void {
    const norm_args = sabi.Qwen4HcFuseArgs{
        .a_addr = hyper_addr,
        .b_addr = hc.hc_norm,
        .c_addr = self.dAddr(self.sl.hc_normed),
        .d_addr = 0,
        .e_addr = 0,
        .f_addr = 0,
        .dim = DIM,
        .lowrank = HC_LOWRANK,
        .eps = RMS_EPS,
        .mode = 0,
    };
    try g.addDispatch(self.kernels.hc_fuse, .{ HC_COUNT, S, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&norm_args));
    g.addBarrier();

    try recordQmm8(self, g, hc.down, self.dAddr(self.sl.hc_normed), self.dAddr(self.sl.hc_down_act), 0, HC_LOWRANK, HC_DIM, 64, S, 2);
    if (hc.inject.w != 0) {
        try recordQmm8(self, g, hc.inject, self.dAddr(self.sl.hc_normed), self.dAddr(self.sl.hc_inject), 0, HC_COUNT, HC_DIM, 64, S, 3);
    }
    g.addBarrier();

    if (S >= 16) {
        // WMMA HC up-projection into scratch `gdn_qkv` (unused during HC mix) + mode=2 sigmoid combine!
        try recordQmm8(self, g, hc.up, self.dAddr(self.sl.hc_down_act), self.dAddr(self.sl.gdn_qkv), 0, HC_DIM, HC_LOWRANK, 64, S, 0);
        g.addBarrier();
        const comb_args = sabi.Qwen4HcFuseArgs{
            .a_addr = self.dAddr(self.sl.gdn_qkv),
            .b_addr = 0,
            .c_addr = 0,
            .d_addr = 0,
            .e_addr = self.dAddr(self.sl.hc_normed),
            .f_addr = self.dAddr(self.sl.mixed),
            .dim = DIM,
            .lowrank = HC_LOWRANK,
            .eps = RMS_EPS,
            .mode = 2,
        };
        try g.addDispatch(self.kernels.hc_fuse, .{ (DIM + 127) / 128, S, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&comb_args));
        g.addBarrier();
    } else if (S == 2) {
        const up_args = sabi.Qwen4HcFuseArgs{
            .a_addr = self.dAddr(self.sl.hc_down_act),
            .b_addr = hc.up.w,
            .c_addr = hc.up.s,
            .d_addr = hc.up.b,
            .e_addr = self.dAddr(self.sl.hc_normed),
            .f_addr = self.dAddr(self.sl.mixed),
            .dim = DIM,
            .lowrank = HC_LOWRANK,
            .eps = RMS_EPS,
            .mode = 3,
        };
        try g.addDispatch(self.kernels.hc_fuse, .{ (DIM + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&up_args));
        g.addBarrier();
    } else {
        const up_args = sabi.Qwen4HcFuseArgs{
            .a_addr = self.dAddr(self.sl.hc_down_act),
            .b_addr = hc.up.w,
            .c_addr = hc.up.s,
            .d_addr = hc.up.b,
            .e_addr = self.dAddr(self.sl.hc_normed),
            .f_addr = self.dAddr(self.sl.mixed),
            .dim = DIM,
            .lowrank = HC_LOWRANK,
            .eps = RMS_EPS,
            .mode = 1,
        };
        try g.addDispatch(self.kernels.hc_fuse, .{ (DIM + 3) / 4, S, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&up_args));
        g.addBarrier();
    }
}

pub fn recordMoeBlock(self: *const Qwen4Amd, g: *replay.AmdReplayGraph, lw: LayerWeights, layer_slot: usize, hyper_addr: u64, S: u32) !void {
    if (S >= 16) {
        const rpw = kabi.AmdMoeRouterWmmaArgs{
            .x_addr = self.dAddr(self.sl.mixed),
            .w_addr = lw.router_w,
            .out_addr = self.dAddr(self.sl.router_logits),
            .dim = DIM,
            .num_experts = NUM_EXPERTS,
            .S = S,
        };
        try g.addDispatch(self.kernels.moe_router_wmma, .{ (NUM_EXPERTS + 63) / 64, (S + 15) / 16, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&rpw));
    } else {
        const rp0 = sabi.Qwen4MoeRouterArgs{
            .x_addr = self.dAddr(self.sl.mixed),
            .w_addr = lw.router_w,
            .idx_out_addr = self.dAddr(self.sl.router_logits),
            .w_out_addr = 0,
            .dim = DIM,
            .num_experts = NUM_EXPERTS,
            .top_k = TOP_K,
            .phase = 0,
            .logits_addr = 0,
            .sync_addr = 0,
        };
        try g.addDispatch(self.kernels.moe_router, .{ NUM_EXPERTS / 4, S, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&rp0));
    }

    if (S >= 16) {
        const sh_gu_w = kabi.AmdShGateUpWmmaArgs{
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
            .S = S,
        };
        try g.addDispatch(self.kernels.sh_gate_up_wmma, .{ (SHARED_INTER + 63) / 64, (S + 15) / 16, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&sh_gu_w));
    } else if (S == 2) {
        const sh_gu = sabi.Qwen4ShGateUpArgs{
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
        try g.addDispatch(self.kernels.sh_gate_up_s2, .{ SHARED_INTER / 4, 1, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&sh_gu));
    } else {
        const sh_gu = sabi.Qwen4ShGateUpArgs{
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
        try g.addDispatch(self.kernels.sh_gate_up, .{ SHARED_INTER / 4, S, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&sh_gu));
    }
    try recordQmm8(self, g, lw.sh_expert_gate, self.dAddr(self.sl.mixed), self.dAddr(self.sl.sh_egate), 0, 1, DIM, 64, S, 0);
    g.addBarrier();

    const use_io_top8 = (S <= 2 and layer_slot < MAX_TIER_LAYERS);
    const top8_idx_addr = if (use_io_top8)
        self.ioAddr(self.io_layout.layer_top8_idx) + @as(u64, layer_slot) * 2 * TOP_K * 4
    else
        self.dAddr(self.sl.top8_idx);

    const rp1 = sabi.Qwen4MoeRouterArgs{
        .x_addr = self.dAddr(self.sl.router_logits),
        .w_addr = 0,
        .idx_out_addr = top8_idx_addr,
        .w_out_addr = self.dAddr(self.sl.top8_w),
        .dim = S,
        .num_experts = NUM_EXPERTS,
        .top_k = TOP_K,
        .phase = 1,
        .logits_addr = 0,
        .sync_addr = 0,
    };
    try g.addDispatch(self.kernels.moe_router, .{ (S + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&rp1));
    try recordQmm8(self, g, lw.sh_down, self.dAddr(self.sl.sh_mid), self.dAddr(self.sl.sh_out), 0, DIM, SHARED_INTER, 128, S, 0);
    g.addBarrier();

    if (S >= 16) {
        const total_pairs: u32 = S * TOP_K;
        const max_tiles: u32 = @min(total_pairs, @min(NUM_EXPERTS + total_pairs / 32, MAX_MOE_TILES));
        const hist_addr: u64 = if (layer_slot < MAX_TIER_LAYERS)
            self.ioAddr(self.io_layout.layer_exp_hist) + @as(u64, layer_slot) * NUM_EXPERTS * 4
        else
            0;

        const grp = kabi.AmdMoeGroupArgs{
            .idx_addr = top8_idx_addr,
            .tile_expert_addr = self.dAddr(self.sl.moe_tile_expert),
            .tile_count_addr = self.dAddr(self.sl.moe_tile_count),
            .tile_sk_addr = self.dAddr(self.sl.moe_tile_sk),
            .num_tiles_addr = self.dAddr(self.sl.moe_num_tiles),
            .total_pairs = total_pairs,
            .max_tiles = max_tiles,
            .hist_addr = hist_addr,
        };
        try g.addDispatch(self.kernels.moe_group, .{ 1, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&grp));
        g.addBarrier();

        const gu_w = kabi.AmdMoeGateUpWmmaTierArgs{
            .x_addr = self.dAddr(self.sl.mixed),
            .table_addr = lw.expert_table_va,
            .tile_expert_addr = self.dAddr(self.sl.moe_tile_expert),
            .tile_count_addr = self.dAddr(self.sl.moe_tile_count),
            .tile_sk_addr = self.dAddr(self.sl.moe_tile_sk),
            .num_tiles_addr = self.dAddr(self.sl.moe_num_tiles),
            .out_addr = self.dAddr(self.sl.moe_mid),
            .H = MOE_INTER,
            .K = DIM,
            .num_experts = NUM_EXPERTS,
        };
        try g.addDispatch(self.kernels.moe_gate_up_wmma_tier, .{ (MOE_INTER + 63) / 64, max_tiles, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&gu_w));
        g.addBarrier();

        const dn_w = kabi.AmdMoeDownWmmaTierArgs{
            .mid_addr = self.dAddr(self.sl.moe_mid),
            .table_addr = lw.expert_table_va,
            .tile_expert_addr = self.dAddr(self.sl.moe_tile_expert),
            .tile_count_addr = self.dAddr(self.sl.moe_tile_count),
            .tile_sk_addr = self.dAddr(self.sl.moe_tile_sk),
            .num_tiles_addr = self.dAddr(self.sl.moe_num_tiles),
            .out_addr = self.dAddr(self.sl.moe_down_out),
            .M = DIM,
            .K = MOE_INTER,
            .num_experts = NUM_EXPERTS,
        };
        try g.addDispatch(self.kernels.moe_down_wmma_tier, .{ (DIM + 63) / 64, max_tiles, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&dn_w));
        g.addBarrier();

        const comb = sabi.Qwen4MoeCombineArgs{
            .moe_out_addr = self.dAddr(self.sl.moe_down_out),
            .rw_addr = self.dAddr(self.sl.top8_w),
            .sh_out_addr = self.dAddr(self.sl.sh_out),
            .sh_egate_addr = self.dAddr(self.sl.sh_egate),
            .hc_inject_addr = self.dAddr(self.sl.hc_inject),
            .hyper_addr = hyper_addr,
            .M = DIM,
        };
        try g.addDispatch(self.kernels.moe_combine_s, .{ (DIM + 255) / 256, S, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&comb));
        g.addBarrier();
        return;
    }

    const gu_t = kabi.AmdMoeGateUpTierArgs{
        .x_addr = self.dAddr(self.sl.mixed),
        .table_addr = lw.expert_table_va,
        .idx_addr = top8_idx_addr,
        .out_addr = self.dAddr(self.sl.moe_mid),
        .H = MOE_INTER,
        .K = DIM,
        .top_k = TOP_K,
        .group_size = 64,
        .num_experts = NUM_EXPERTS,
    };
    try g.addDispatch(self.kernels.moe_gate_up_tier, .{ MOE_INTER / 4, TOP_K, S }, .{ 128, 1, 1 }, std.mem.asBytes(&gu_t));
    g.addBarrier();

    const dn_t = kabi.AmdMoeDownFusedTierArgs{
        .mid_addr = self.dAddr(self.sl.moe_mid),
        .table_addr = lw.expert_table_va,
        .idx_addr = top8_idx_addr,
        .rw_addr = self.dAddr(self.sl.top8_w),
        .sh_out_addr = self.dAddr(self.sl.sh_out),
        .sh_egate_addr = self.dAddr(self.sl.sh_egate),
        .hc_inject_addr = self.dAddr(self.sl.hc_inject),
        .hyper_addr = hyper_addr,
        .M = DIM,
        .K = MOE_INTER,
        .num_experts = NUM_EXPERTS,
    };
    try g.addDispatch(self.kernels.moe_down_fused_tier, .{ DIM / 4, S, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&dn_t));
    g.addBarrier();
}

pub fn recordAttnQkRope(
    self: *const Qwen4Amd,
    g: *replay.AmdReplayGraph,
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
    const qkr = sabi.Qwen4AttnQkRopeQ8Args{
        .qg_in_addr = qg_addr,
        .k_in_addr = k_addr,
        .v_in_addr = v_addr,
        .q_norm_addr = q_norm,
        .k_norm_addr = k_norm,
        .q_out_addr = q_out_addr,
        .k_cache_addr = ac.k_addr,
        .v_cache_addr = ac.v_addr,
        .k_scale_addr = ac.k_scale_addr,
        .v_scale_addr = ac.v_scale_addr,
        .pos0 = pos0,
        .max_ctx = self.max_ctx,
        .rope_theta = ROPE_THETA,
        .eps = RMS_EPS,
        .pos_addr = pos_addr,
    };
    try g.addDispatch(self.kernels.attn_qk_rope_q8, .{ 20, S, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&qkr));
}

pub fn recordAttnSdpa(
    self: *const Qwen4Amd,
    g: *replay.AmdReplayGraph,
    ac: AttnCacheEntry,
    q_addr: u64,
    qg_addr: u64,
    out_addr: u64,
    pos0: u32,
    S: u32,
    bk: usize,
    pos_addr: u64,
) !void {
    const num_splits: u32 = Qwen4Amd.bucketNumSplits(bk, S);
    const use_split = (num_splits > 1);
    var sdpa = sabi.Qwen4AttnSdpaQ8Args{
        .q_addr = q_addr,
        .qg_addr = qg_addr,
        .k_cache_addr = ac.k_addr,
        .v_cache_addr = ac.v_addr,
        .k_scale_addr = ac.k_scale_addr,
        .v_scale_addr = ac.v_scale_addr,
        .out_addr = out_addr,
        .split_addr = self.dAddr(self.sl.attn_split),
        .pos0 = pos0,
        .max_ctx = self.max_ctx,
        .scale = 1.0 / @sqrt(@as(f32, ATTN_HD)),
        .num_splits = num_splits,
        .phase = if (use_split) 1 else 0,
        .pos_addr = pos_addr,
    };
    if (use_split) {
        try g.addDispatch(self.kernels.attn_sdpa_q8, .{ ATTN_NKV, S, num_splits }, .{ 256, 1, 1 }, std.mem.asBytes(&sdpa));
        g.addBarrier();
        sdpa.phase = 2;
        try g.addDispatch(self.kernels.attn_sdpa_q8, .{ ATTN_NH, S, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&sdpa));
    } else {
        try g.addDispatch(self.kernels.attn_sdpa_q8, .{ ATTN_NH, S, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&sdpa));
    }
}

pub fn recordMtpStep(
    self: *const Qwen4Amd,
    g: *replay.AmdReplayGraph,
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
    // 1. Embed affine8 (1 stream -> sl.ple_emb_vram[S, 2048])
    const emb = sabi.Qwen4EmbedAffine8Args{
        .w_addr = self.embed_tokens.w,
        .s_addr = self.embed_tokens.s,
        .b_addr = self.embed_tokens.b,
        .out_bf16 = self.dAddr(self.sl.ple_emb_vram),
        .tok_ids_addr = tok_ids_addr,
        .tok_id = 0,
        .dim = DIM,
        .group_size = 64,
        .tile_count = 1,
        .ple_src_addr = 0,
        .ple_dst_addr = 0,
    };
    try g.addDispatch(self.kernels.embed_affine8, .{ S, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&emb));
    g.addBarrier();

    // 2. Concurrent pre_fc_norm_embedding & pre_fc_norm_hidden
    const ne = sabi.Qwen4MtpPrepArgs{ .a_addr = self.dAddr(self.sl.ple_emb_vram), .b_addr = mtp.pre_fc_norm_embedding, .c_addr = self.dAddr(self.sl.ple_val), .dim = DIM, .eps = RMS_EPS, .mode = 0 };
    const nh = sabi.Qwen4MtpPrepArgs{ .a_addr = hidden_in_addr, .b_addr = mtp.pre_fc_norm_hidden, .c_addr = self.dAddr(self.sl.hc_normed), .dim = HC_DIM, .eps = RMS_EPS, .mode = 0 };
    try g.addDispatch(self.kernels.mtp_prep, .{ S, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&ne));
    try g.addDispatch(self.kernels.mtp_prep, .{ S, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&nh));
    g.addBarrier();

    // 3. Concurrent fc_embedding (S rows) & fc_hidden (S * 4 stream rows)
    try recordQmm8(self, g, mtp.fc_embedding, self.dAddr(self.sl.ple_val), self.dAddr(self.sl.block_out), 0, DIM, DIM, 64, S, 0);
    try recordQmm8(self, g, mtp.fc_hidden, self.dAddr(self.sl.hc_normed), self.dAddr(self.sl.ple_key), 0, DIM, DIM, 64, S * HC_COUNT, 0);
    g.addBarrier();

    // 4. Unit-weight combine into 4 HC streams -> sl.hyper[S, 8192]
    const cb = sabi.Qwen4MtpPrepArgs{ .a_addr = self.dAddr(self.sl.ple_key), .b_addr = self.dAddr(self.sl.block_out), .c_addr = self.dAddr(self.sl.hyper), .dim = DIM, .eps = RMS_EPS, .mode = 1 };
    try g.addDispatch(self.kernels.mtp_prep, .{ DIM / 256, S, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&cb));
    g.addBarrier();

    // 5. MTP Full-Attention layer (mtp.layers.0)
    const lw = mtp.layer;
    const ac = self.mtp_kv_cache;
    try recordHcMix(self, g, lw.attn_hc, self.dAddr(self.sl.hyper), S);
    if (compute_logits) {
        try recordQmm8(self, g, lw.q_proj, self.dAddr(self.sl.mixed), self.dAddr(self.sl.attn_qg), 0, ATTN_QG_DIM, DIM, 64, S, 0);
    }
    try recordQmm8(self, g, lw.k_proj, self.dAddr(self.sl.mixed), self.dAddr(self.sl.attn_k), 0, ATTN_KV_DIM, DIM, 64, S, 0);
    try recordQmm8(self, g, lw.v_proj, self.dAddr(self.sl.mixed), self.dAddr(self.sl.attn_v), 0, ATTN_KV_DIM, DIM, 64, S, 0);
    g.addBarrier();

    try recordAttnQkRope(
        self,
        g,
        ac,
        self.dAddr(self.sl.attn_qg),
        self.dAddr(self.sl.attn_k),
        self.dAddr(self.sl.attn_v),
        lw.q_norm,
        lw.k_norm,
        if (compute_logits) self.dAddr(self.sl.attn_q) else 0,
        pos0,
        S,
        pos_addr_qk,
    );
    g.addBarrier();

    if (!compute_logits) return;

    // Only the LAST token (S - 1) needs SDPA, o_proj, MoE, final_mixer, LM Head, and Argmax!
    const last_s: u64 = @as(u64, S - 1);
    const last_h_addr = self.dAddr(self.sl.hyper) + last_s * HC_DIM * 2;

    try recordAttnSdpa(
        self,
        g,
        ac,
        self.dAddr(self.sl.attn_q) + last_s * ATTN_Q_DIM * 2,
        self.dAddr(self.sl.attn_qg) + last_s * ATTN_QG_DIM * 2,
        self.dAddr(self.sl.attn_out),
        pos0 + (S - 1),
        1,
        bk,
        pos_addr_sdpa,
    );
    g.addBarrier();

    try recordQmm8(self, g, lw.o_proj, self.dAddr(self.sl.attn_out), last_h_addr, self.dAddr(self.sl.hc_inject) + last_s * HC_COUNT * 4, DIM, ATTN_Q_DIM, 64, 1, 4);
    g.addBarrier();

    try recordHcMix(self, g, lw.mlp_hc, last_h_addr, 1);
    try recordMoeBlock(self, g, lw, self.layers.len, last_h_addr, 1);

    // 6. Final HC mixer + 6-bit LM head + 2-stage Argmax -> out_tok_addr
    try recordHcMix(self, g, mtp.final_mixer, last_h_addr, 1);
    const lm = sabi.Qwen4QmmAffine6Args{
        .x_addr = self.dAddr(self.sl.mixed),
        .w_addr = self.lm_head.w,
        .s_addr = self.lm_head.s,
        .b_addr = self.lm_head.b,
        .y_addr = self.dAddr(self.sl.mtp_logits_bf16),
        .M = VOCAB,
        .K = DIM,
        .group_size = 64,
        .S = 1,
    };
    try g.addDispatch(self.kernels.qmm_affine6, .{ (VOCAB + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&lm));
    g.addBarrier();

    const am0 = sabi.Qwen4ArgmaxFastArgs{
        .logits_bf16 = self.dAddr(self.sl.mtp_logits_bf16),
        .part_val_addr = self.dAddr(self.sl.argmax_part_val),
        .part_idx_addr = self.dAddr(self.sl.argmax_part_idx),
        .out_tok_addr = out_tok_addr,
        .out_val_addr = 0,
        .cand_cnt_addr = 0,
        .vocab_size = VOCAB,
        .phase = 0,
    };
    try g.addDispatch(self.kernels.argmax_fast, .{ 64, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&am0));
    g.addBarrier();
    var am1 = am0;
    am1.phase = 1;
    try g.addDispatch(self.kernels.argmax_fast, .{ 1, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&am1));
}

pub fn recordPrefillMtpObserve(
    self: *const Qwen4Amd,
    g: *replay.AmdReplayGraph,
    S: u32,
    is_first: bool,
    bk: usize,
    mtp_pos_addr: u64,
) !void {
    g.addBarrier();
    if (!is_first) {
        const cp_tail = sabi.Qwen4MtpPrepArgs{
            .a_addr = self.dAddr(self.sl.mtp_prev_tail),
            .b_addr = 0,
            .c_addr = self.dAddr(self.sl.mtp_hidden_in),
            .dim = HC_DIM,
            .eps = 0.0,
            .mode = 2,
        };
        try g.addDispatch(self.kernels.mtp_prep, .{ HC_DIM / 256, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&cp_tail));
    }
    if (S > 1) {
        const shift: u64 = if (!is_first) 1 else 0;
        const cp_mid = sabi.Qwen4MtpPrepArgs{
            .a_addr = self.dAddr(self.sl.hyper),
            .b_addr = 0,
            .c_addr = self.dAddr(self.sl.mtp_hidden_in) + shift * HC_DIM * 2,
            .dim = HC_DIM * (S - 1),
            .eps = 0.0,
            .mode = 2,
        };
        try g.addDispatch(self.kernels.mtp_prep, .{ (HC_DIM * (S - 1)) / 256, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&cp_mid));
    }
    g.addBarrier();
    const cp_save = sabi.Qwen4MtpPrepArgs{
        .a_addr = self.dAddr(self.sl.hyper) + @as(u64, S - 1) * HC_DIM * 2,
        .b_addr = 0,
        .c_addr = self.dAddr(self.sl.mtp_prev_tail),
        .dim = HC_DIM,
        .eps = 0.0,
        .mode = 2,
    };
    try g.addDispatch(self.kernels.mtp_prep, .{ HC_DIM / 256, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&cp_save));

    const obs_count: u32 = if (is_first) (S - 1) else S;
    if (obs_count > 0) {
        const obs_tok_addr = self.ioAddr(self.io_layout.tok_ids) + (if (is_first) @as(u64, 4) else @as(u64, 0));
        try recordMtpStep(
            self,
            g,
            self.mtp.?,
            obs_tok_addr,
            self.dAddr(self.sl.mtp_hidden_in),
            obs_count,
            0,
            bk,
            0,
            false,
            mtp_pos_addr,
            0,
        );
    }
}

pub fn recordLmHeadAndArgmax(
    self: *const Qwen4Amd,
    g: *replay.AmdReplayGraph,
    hyper_addr: u64,
    head_s: u32,
    for_spec_mtp: bool,
) !void {
    try recordHcMix(self, g, self.final_mixer, hyper_addr, head_s);

    const lm = sabi.Qwen4QmmAffine6Args{
        .x_addr = self.dAddr(self.sl.mixed),
        .w_addr = self.lm_head.w,
        .s_addr = self.lm_head.s,
        .b_addr = self.lm_head.b,
        .y_addr = self.dAddr(self.sl.logits_bf16),
        .M = VOCAB,
        .K = DIM,
        .group_size = 64,
        .S = head_s,
    };
    const lm_kern = if (head_s == 2) self.kernels.qmm_affine6_s2 else self.kernels.qmm_affine6;
    try g.addDispatch(lm_kern, .{ (VOCAB + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&lm));

    if (for_spec_mtp) {
        // Concurrently with LM Head, snapshot trunk hyper[0..2] -> mtp_hidden_in[0..2]
        const cp_h = sabi.Qwen4MtpPrepArgs{
            .a_addr = hyper_addr,
            .b_addr = 0,
            .c_addr = self.dAddr(self.sl.mtp_hidden_in),
            .dim = HC_DIM * 2,
            .eps = 0.0,
            .mode = 2,
        };
        try g.addDispatch(self.kernels.mtp_prep, .{ (HC_DIM * 2) / 256, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&cp_h));
    }
    g.addBarrier();

    const am0 = sabi.Qwen4ArgmaxFastArgs{
        .logits_bf16 = self.dAddr(self.sl.logits_bf16),
        .part_val_addr = self.dAddr(self.sl.argmax_part_val),
        .part_idx_addr = self.dAddr(self.sl.argmax_part_idx),
        .out_tok_addr = self.ioAddr(self.io_layout.out_tok),
        .out_val_addr = self.ioAddr(self.io_layout.out_val),
        .cand_cnt_addr = 0,
        .vocab_size = VOCAB,
        .phase = 0,
    };
    try g.addDispatch(self.kernels.argmax_fast, .{ 64, head_s, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&am0));
    g.addBarrier();

    var am1 = am0;
    am1.phase = 1;
    am1.cand_cnt_addr = self.dAddr(self.sl.cand_cnt);
    try g.addDispatch(self.kernels.argmax_fast, .{ 1, head_s, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&am1));
    g.addBarrier();

    if (for_spec_mtp) {
        const mk_toks = sabi.Qwen4MtpPrepArgs{
            .a_addr = self.ioAddr(self.io_layout.tok_ids),
            .b_addr = self.ioAddr(self.io_layout.out_tok),
            .c_addr = self.dAddr(self.sl.mtp_tok_ids),
            .dim = 2,
            .eps = 0.0,
            .mode = 3,
        };
        try g.addDispatch(self.kernels.mtp_prep, .{ 1, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&mk_toks));
    }

    const cc = sabi.Qwen4CandCompactArgs{
        .logits_bf16 = self.dAddr(self.sl.logits_bf16),
        .out_val_addr = self.ioAddr(self.io_layout.out_val),
        .cand_cnt_addr = self.dAddr(self.sl.cand_cnt),
        .cand_ids_addr = self.ioAddr(self.io_layout.cand_ids),
        .cand_vals_addr = self.ioAddr(self.io_layout.cand_vals),
        .vocab_size = VOCAB,
        .max_cands = MAX_CANDS,
        .delta = 0.0,
        .delta_addr = self.ioAddr(self.io_layout.cand_delta),
    };
    try g.addDispatch(self.kernels.cand_compact, .{ 64, head_s, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&cc));
    if (for_spec_mtp) g.addBarrier();
}

pub fn recordForward(self: *const Qwen4Amd, g: *replay.AmdReplayGraph, S: u32, bk: usize, gdn_bank: u1, compute_head: bool, spec_verify_mtp: bool) !void {
    const pos_ctrl_addr = self.ioAddr(self.io_layout.step_ctrl);
    const mtp_pos_qk_addr = pos_ctrl_addr + 64;
    const mtp_pos_sdpa_addr = pos_ctrl_addr + 128;

    // 1. Embed affine8 + 4x HC tile (+ optional PLE staging)
    const emb = sabi.Qwen4EmbedAffine8Args{
        .w_addr = self.embed_tokens.w,
        .s_addr = self.embed_tokens.s,
        .b_addr = self.embed_tokens.b,
        .out_bf16 = self.dAddr(self.sl.hyper),
        .tok_ids_addr = self.ioAddr(self.io_layout.tok_ids),
        .tok_id = 0,
        .dim = DIM,
        .group_size = 64,
        .tile_count = HC_COUNT,
        .ple_src_addr = if (self.ple_table != null) self.ioAddr(self.io_layout.ple_emb) else 0,
        .ple_dst_addr = if (self.ple_table != null) self.dAddr(self.sl.ple_emb_vram) else 0,
    };
    try g.addDispatch(self.kernels.embed_affine8, .{ S, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&emb));
    g.addBarrier();

    const alt_bank: u1 = gdn_bank ^ 1;

    // 2. Decoder layers (full 40 layers or active slice)
    for (self.layers, 0..) |lw, layer_slot| {
        if (lw.has_ple and self.ple_table != null) {
            try recordQmm8(self, g, self.ple.key_proj, self.dAddr(self.sl.ple_emb_vram), self.dAddr(self.sl.ple_key), 0, HC_DIM, DIM, 64, S, 0);
            try recordQmm8(self, g, self.ple.value_proj, self.dAddr(self.sl.ple_emb_vram), self.dAddr(self.sl.ple_val), 0, DIM, DIM, 64, S, 0);
            g.addBarrier();

            const pg = sabi.Qwen4PlePostArgs{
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
            };
            try g.addDispatch(self.kernels.ple_gate, .{ HC_COUNT, S, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&pg));
            g.addBarrier();

            const pc = sabi.Qwen4PlePostArgs{
                .a_addr = self.dAddr(self.sl.ple_conv_in),
                .b_addr = self.dAddr(self.sl.ple_gated),
                .c_addr = self.dAddr(self.sl.hyper),
                .d_addr = self.ple.conv1d_w,
                .e_addr = self.dAddr(self.sl.ple_conv_state),
                .f_addr = if (spec_verify_mtp) self.dAddr(self.sl.ple_conv_hist) else 0,
                .g_addr = 0,
                .h_addr = 0,
                .dim = HC_DIM,
                .S = S,
                .eps = RMS_EPS,
                .mode = 1,
            };
            try g.addDispatch(self.kernels.ple_conv, .{ (HC_DIM + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&pc));
            g.addBarrier();
        }

        // A. Attention/GDN HC Mix
        try recordHcMix(self, g, lw.attn_hc, self.dAddr(self.sl.hyper), S);

        // B. Token Mixer
        if (!lw.is_full_attn) {
            const gc = self.gdn_caches[lw.gdn_slot];
            const qkv_silu_addr = if (spec_verify_mtp) gc.spec_qkv_addr else self.dAddr(self.sl.gdn_qkv_silu);
            const a_addr = if (spec_verify_mtp) gc.spec_a_addr else self.dAddr(self.sl.gdn_a);
            const b_addr = if (spec_verify_mtp) gc.spec_b_addr else self.dAddr(self.sl.gdn_b);

            try recordQmm8(self, g, lw.in_proj_qkv, self.dAddr(self.sl.mixed), self.dAddr(self.sl.gdn_qkv), 0, GDN_CONV_DIM, DIM, 64, S, 0);
            try recordQmm8(self, g, lw.in_proj_a, self.dAddr(self.sl.mixed), a_addr, 0, GDN_NV, DIM, 64, S, 0);
            try recordQmm8(self, g, lw.in_proj_b, self.dAddr(self.sl.mixed), b_addr, 0, GDN_NV, DIM, 64, S, 0);
            g.addBarrier();

            const cv = sabi.Qwen4GdnConvArgs{
                .x_addr = self.dAddr(self.sl.gdn_qkv),
                .state_addr = gc.conv_addr,
                .w_addr = lw.gdn_conv_w,
                .out_addr = qkv_silu_addr,
                .hist_addr = if (spec_verify_mtp) gc.hist_addr else 0,
                .C = GDN_CONV_DIM,
                .key_dim = GDN_KEY_DIM,
                .S = S,
                .eps = RMS_EPS,
                .mode = 2,
            };
            try g.addDispatch(self.kernels.gdn_conv, .{ 64, 1, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&cv));
            g.addBarrier();

            const cur_st = self.gdnStateAddrFor(gc, gdn_bank);
            const out_st = if (spec_verify_mtp) self.gdnStateAddrFor(gc, alt_bank) else cur_st;
            // Overlap `in_proj_z` with `gdn_delta` (`flags=3` skips reading `gdn_z`; `rmsnorm_gated` consumes both after barrier!)
            const dl = sabi.Qwen4GdnDeltaArgs{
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
                .sync_addr = 0,
                .S = S,
                .flags = 3,
                .eps = RMS_EPS,
            };
            try g.addDispatch(self.kernels.gdn_delta, .{ GDN_DV / 16, GDN_NV, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&dl));
            try recordQmm8(self, g, lw.in_proj_z, self.dAddr(self.sl.mixed), self.dAddr(self.sl.gdn_z), 0, GDN_VAL_DIM, DIM, 64, S, 0);
            g.addBarrier();

            const rn = sabi.Qwen4RmsNormGatedArgs{
                .x_addr = self.dAddr(self.sl.gdn_y),
                .z_addr = self.dAddr(self.sl.gdn_z),
                .w_addr = lw.gdn_norm_w,
                .out_addr = self.dAddr(self.sl.gdn_norm_out),
                .eps = RMS_EPS,
            };
            try g.addDispatch(self.kernels.rmsnorm_gated, .{ GDN_NV, S, 1 }, .{ 32, 1, 1 }, std.mem.asBytes(&rn));
            g.addBarrier();

            try recordQmm8(self, g, lw.out_proj_gdn, self.dAddr(self.sl.gdn_norm_out), self.dAddr(self.sl.hyper), self.dAddr(self.sl.hc_inject), DIM, GDN_VAL_DIM, 64, S, 4);
            g.addBarrier();
        } else {
            const ac = self.attn_caches[lw.attn_slot];
            try recordQmm8(self, g, lw.q_proj, self.dAddr(self.sl.mixed), self.dAddr(self.sl.attn_qg), 0, ATTN_QG_DIM, DIM, 64, S, 0);
            try recordQmm8(self, g, lw.k_proj, self.dAddr(self.sl.mixed), self.dAddr(self.sl.attn_k), 0, ATTN_KV_DIM, DIM, 64, S, 0);
            try recordQmm8(self, g, lw.v_proj, self.dAddr(self.sl.mixed), self.dAddr(self.sl.attn_v), 0, ATTN_KV_DIM, DIM, 64, S, 0);
            g.addBarrier();

            try recordAttnQkRope(self, g, ac, self.dAddr(self.sl.attn_qg), self.dAddr(self.sl.attn_k), self.dAddr(self.sl.attn_v), lw.q_norm, lw.k_norm, self.dAddr(self.sl.attn_q), 0, S, pos_ctrl_addr);
            g.addBarrier();

            try recordAttnSdpa(self, g, ac, self.dAddr(self.sl.attn_q), self.dAddr(self.sl.attn_qg), self.dAddr(self.sl.attn_out), 0, S, bk, pos_ctrl_addr);
            g.addBarrier();

            try recordQmm8(self, g, lw.o_proj, self.dAddr(self.sl.attn_out), self.dAddr(self.sl.hyper), self.dAddr(self.sl.hc_inject), DIM, ATTN_Q_DIM, 64, S, 4);
            g.addBarrier();
        }

        // C. MLP HC Mix
        try recordHcMix(self, g, lw.mlp_hc, self.dAddr(self.sl.hyper), S);

        // D. Tiered Sparse MoE + Shared Expert (Zero Host Roundtrip!)
        try recordMoeBlock(self, g, lw, layer_slot, self.dAddr(self.sl.hyper), S);
    }

    if (!compute_head) return;

    if (spec_verify_mtp and S == 2) {
        // 3a. Fused S=2 Verify + Speculative MTP Draft 1 (ONE SINGLE DOORBELL!)
        try recordLmHeadAndArgmax(self, g, self.dAddr(self.sl.hyper), 2, true);
        if (self.mtp) |mtp| {
            try recordMtpStep(
                self,
                g,
                mtp,
                self.dAddr(self.sl.mtp_tok_ids),
                self.dAddr(self.sl.mtp_hidden_in),
                2,
                0,
                bk,
                self.ioAddr(self.io_layout.mtp_draft_toks),
                true,
                mtp_pos_qk_addr,
                mtp_pos_sdpa_addr,
            );
        }
        return;
    }

    // 3b. Final HC Mixer + 6-bit LM Head + 2-stage Argmax on LAST token (s = S - 1) ONLY!
    const last_hyper = self.dAddr(self.sl.hyper) + @as(u64, S - 1) * HC_DIM * 2;
    try recordLmHeadAndArgmax(self, g, last_hyper, 1, false);
}
