//! Intel Xe3 Qwen4-35B-A3B scratch/IO buffer layouts, KV/GDN cache descriptors,
//! SDPA split-bucket helpers, and CPU cold-MoE combine helper.
//!
//! Symmetric with `src/models/nv/qwen4_layout.zig`.

const std = @import("std");
const weights_mod = @import("../../tensor_io.zig");
const q4c = @import("../qwen4_common.zig");
const q4_sw = @import("../paged_kv/qwen4_weights.zig");
const xe_common = @import("xe_common.zig");

const DIM = q4_sw.DIM;
const HC_COUNT = q4_sw.HC_COUNT;
const HC_DIM = q4_sw.HC_DIM;
const HC_LOWRANK = q4_sw.HC_LOWRANK;
const GDN_NV = q4_sw.GDN_NV;
const GDN_CONV_DIM = q4_sw.GDN_CONV_DIM;
const GDN_VAL_DIM = q4_sw.GDN_VAL_DIM;
const ATTN_NH = q4_sw.ATTN_NH;
const ATTN_Q_DIM = q4_sw.ATTN_Q_DIM;
const ATTN_QG_DIM = q4_sw.ATTN_QG_DIM;
const ATTN_KV_DIM = q4_sw.ATTN_KV_DIM;
const NUM_EXPERTS = q4_sw.NUM_EXPERTS;
const TOP_K = q4_sw.TOP_K;
const MOE_INTER = q4_sw.MOE_INTER;
const SHARED_INTER = q4_sw.SHARED_INTER;
const VOCAB = q4_sw.VOCAB;
const MAX_SPLIT_SLOTS = q4_sw.MAX_SPLIT_SLOTS;
const MAX_BATCH = q4_sw.MAX_BATCH;
const MAX_MOE_TILES = q4_sw.MAX_MOE_TILES;
const MAX_CANDS = q4_sw.MAX_CANDS;
const bump256 = xe_common.bump256;

pub const SPLIT_BUCKETS: usize = 8;
/// Intel Xe3 SDPA split-KV scratch holds `4 * 128 = 512` split-slots across `S <= 4` so
/// `S=1`, `S=2`, and `S=4` always get the identical `num_splits` at every context length.
pub const MAX_SPLIT_SLOTS_XE: u32 = MAX_SPLIT_SLOTS * 4;
/// `[0..1023]`: `done_cnt[256]`; `[1024..]`: `wg_sq[S, 32, 8]` f32 for `S <= 15` (16 KiB needed; reserve 17 KiB).
pub const GDN_SYNC_BYTES: u64 = 1024 + 16 * @as(u64, GDN_NV) * 8 * 4;
/// WY scratch for C=32 XMX prep: W(+0: 4 MiB), U_tilde(+4 MiB: 4 MiB), L(+8 MiB: 1 MiB), gamma(+9 MiB: 1 MiB) = 10 MiB.
pub const GDN_WY_BYTES: u64 = 10 * 1024 * 1024;
/// SDPA split-KV scratch bytes (`16 * 512 * 260 * 4 = 8,519,680` B = 8.125 MiB), aliased onto `gdn_wy`.
pub const ATTN_SPLIT_BYTES: u64 = @as(u64, ATTN_NH) * MAX_SPLIT_SLOTS_XE * 260 * 4;

pub const GdnCacheEntry = struct {
    conv_off: u64,
    hist_off: u64,
    state0_off: u64,
    state1_off: u64,
    spec_qkv_off: u64,
    spec_a_off: u64,
    spec_b_off: u64,
};

pub const AttnCacheEntry = struct {
    k_off: u64,
    v_off: u64,
    ks_off: u64,
    vs_off: u64,
};

pub fn splitBucket(pos: u32) usize {
    return q4c.splitBucket8(pos);
}

/// True when an S-token batch starting at `pos0` crosses a split-KV bucket edge
/// (`splitBucket(pos0) != splitBucket(pos0 + S - 1)`). Callers take a cached S=1
/// step across the edge instead of building a one-shot per-row graph.
pub fn crossesSplitBucket(pos0: u32, S: u32) bool {
    return S > 1 and splitBucket(pos0) != splitBucket(pos0 +| (S - 1));
}

pub fn bucketNumSplits(bk: usize, S: u32) u32 {
    return q4c.bucketNumSplits8(bk, S, MAX_SPLIT_SLOTS_XE);
}

pub const ScratchLayout = struct {
    hyper: u64 = 0,
    hc_normed: u64 = 0,
    hc_down: u64 = 0,
    hc_inject: u64 = 0,
    mixed: u64 = 0,
    block_out: u64 = 0,
    ple_emb: u64 = 0,
    ple_key: u64 = 0,
    ple_val: u64 = 0,
    ple_gated: u64 = 0,
    ple_conv_in: u64 = 0,
    ple_conv_state: u64 = 0,
    ple_conv_hist: u64 = 0,
    gdn_qkv: u64 = 0,
    gdn_qkv_silu: u64 = 0,
    gdn_z: u64 = 0,
    gdn_a: u64 = 0,
    gdn_b: u64 = 0,
    gdn_y: u64 = 0,
    gdn_norm_out: u64 = 0,
    gdn_sync: u64 = 0,
    gdn_wy: u64 = 0,
    attn_qg: u64 = 0,
    attn_q: u64 = 0,
    attn_k: u64 = 0,
    attn_v: u64 = 0,
    attn_out: u64 = 0,
    attn_split: u64 = 0,
    router_logits: u64 = 0,
    top8_idx: u64 = 0,
    staged_idx: u64 = 0,
    top8_w: u64 = 0,
    tile_expert: u64 = 0,
    tile_count: u64 = 0,
    tile_sk: u64 = 0,
    num_tiles: u64 = 0,
    sh_mid: u64 = 0,
    sh_egate: u64 = 0,
    sh_out: u64 = 0,
    moe_mid: u64 = 0,
    moe_down_tmp: u64 = 0,
    mtp_hidden_in: u64 = 0,
    mtp_prev_tail: u64 = 0,
    mtp_tok_ids: u64 = 0,
    logits_bf16: u64 = 0,
    mtp_logits_bf16: u64 = 0,
    argmax_part_val: u64 = 0,
    argmax_part_idx: u64 = 0,
    cand_cnt: u64 = 0,
    total_bytes: u64 = 0,

    pub fn build() ScratchLayout {
        var cur: u64 = 0;
        var sl: ScratchLayout = .{};
        const mb: u64 = MAX_BATCH;

        sl.hyper = bump256(&cur, mb * HC_DIM * 2);
        sl.hc_normed = bump256(&cur, mb * HC_DIM * 2);
        sl.hc_down = bump256(&cur, mb * HC_LOWRANK * 2);
        sl.hc_inject = bump256(&cur, mb * HC_COUNT * 4);
        sl.mixed = bump256(&cur, mb * DIM * 2);
        sl.block_out = bump256(&cur, mb * DIM * 2);

        sl.ple_emb = bump256(&cur, mb * DIM * 2);
        sl.ple_key = bump256(&cur, mb * HC_DIM * 2);
        sl.ple_val = bump256(&cur, mb * DIM * 2);
        sl.ple_gated = bump256(&cur, mb * HC_DIM * 2);
        sl.ple_conv_in = bump256(&cur, mb * HC_DIM * 2);
        sl.ple_conv_state = bump256(&cur, 9 * HC_DIM * 2);
        sl.ple_conv_hist = bump256(&cur, 13 * HC_DIM * 2);

        sl.gdn_qkv = bump256(&cur, mb * GDN_CONV_DIM * 2);
        sl.gdn_qkv_silu = bump256(&cur, mb * GDN_CONV_DIM * 2);
        sl.gdn_z = bump256(&cur, mb * GDN_VAL_DIM * 2);
        sl.gdn_a = bump256(&cur, mb * GDN_NV * 2);
        sl.gdn_b = bump256(&cur, mb * GDN_NV * 2);
        sl.gdn_y = bump256(&cur, mb * GDN_VAL_DIM * 2);
        sl.gdn_norm_out = bump256(&cur, mb * GDN_VAL_DIM * 2);
        sl.gdn_sync = bump256(&cur, GDN_SYNC_BYTES);
        sl.gdn_wy = bump256(&cur, GDN_WY_BYTES);

        sl.attn_qg = bump256(&cur, mb * ATTN_QG_DIM * 2);
        sl.attn_q = bump256(&cur, mb * ATTN_Q_DIM * 2);
        sl.attn_k = bump256(&cur, mb * ATTN_KV_DIM * 2);
        sl.attn_v = bump256(&cur, mb * ATTN_KV_DIM * 2);
        sl.attn_out = bump256(&cur, mb * ATTN_Q_DIM * 2);
        // Reuse the 10 MiB `gdn_wy` region for `attn_split` (8.125 MiB): WY ends with a compute
        // barrier on GDN layers and SDPA runs only on separate Full-Attn/MTP layers.
        comptime std.debug.assert(GDN_WY_BYTES >= ATTN_SPLIT_BYTES);
        sl.attn_split = sl.gdn_wy;

        sl.router_logits = bump256(&cur, mb * NUM_EXPERTS * 4);
        sl.top8_idx = bump256(&cur, mb * TOP_K * 4);
        sl.staged_idx = bump256(&cur, mb * TOP_K * 4);
        sl.top8_w = bump256(&cur, mb * TOP_K * 4);
        sl.tile_expert = bump256(&cur, @as(u64, MAX_MOE_TILES) * 4);
        sl.tile_count = bump256(&cur, @as(u64, MAX_MOE_TILES) * 4);
        sl.tile_sk = bump256(&cur, @as(u64, MAX_MOE_TILES) * 32 * 4);
        sl.num_tiles = bump256(&cur, 256);
        sl.sh_mid = bump256(&cur, mb * SHARED_INTER * 2);
        sl.sh_egate = bump256(&cur, mb * 2);
        sl.sh_out = bump256(&cur, mb * DIM * 2);
        sl.moe_mid = bump256(&cur, mb * TOP_K * MOE_INTER * 2);
        sl.moe_down_tmp = bump256(&cur, mb * TOP_K * DIM * 2);

        sl.mtp_hidden_in = bump256(&cur, (mb + 1) * HC_DIM * 2);
        sl.mtp_prev_tail = bump256(&cur, HC_DIM * 2);
        sl.mtp_tok_ids = bump256(&cur, 256);

        sl.logits_bf16 = bump256(&cur, 4 * @as(u64, VOCAB) * 2);
        sl.mtp_logits_bf16 = bump256(&cur, @as(u64, VOCAB) * 2);
        sl.argmax_part_val = bump256(&cur, 4 * 64 * 4);
        sl.argmax_part_idx = bump256(&cur, 4 * 64 * 4);
        sl.cand_cnt = bump256(&cur, 256);

        sl.total_bytes = std.mem.alignForward(u64, cur, 4096);
        return sl;
    }
};

pub const IoLayout = struct {
    tok_ids: u64 = 0,
    step_ctrl: u64 = 0,
    out_tok: u64 = 0,
    out_val: u64 = 0,
    mtp_draft_toks: u64 = 0,
    cand_delta: u64 = 0,
    cand_ids: u64 = 0,
    cand_vals: u64 = 0,
    total_bytes: u64 = 0,

    pub fn build() IoLayout {
        var cur: u64 = 0;
        var io: IoLayout = .{};
        io.tok_ids = bump256(&cur, @as(u64, MAX_BATCH) * 4);
        io.step_ctrl = bump256(&cur, 256);
        io.out_tok = bump256(&cur, 256);
        io.out_val = bump256(&cur, 256);
        io.mtp_draft_toks = bump256(&cur, 256);
        io.cand_delta = bump256(&cur, 256);
        io.cand_ids = bump256(&cur, 4 * @as(u64, MAX_CANDS) * 4);
        io.cand_vals = bump256(&cur, 4 * @as(u64, MAX_CANDS) * 4);
        io.total_bytes = std.mem.alignForward(u64, cur, 4096);
        return io;
    }
};

/// Bit-exact CPU counterpart of `q4_moe_down_fused_xmx16` / `q4_moe_down_combine` (phase=1):
/// combines CPU-computed `routed_f32[DIM]` with GPU-computed `sh_out[DIM]`, `sh_egate`, and
/// injects into the 4-stream `hyper[4, DIM]` BF16 residual tensor.
pub fn combineRoutedSharedHyperCpu(
    routed_f32: *const [DIM]f32,
    sh_out: *const [DIM]u16,
    sh_egate_bf16: u16,
    hc_inject: *const [HC_COUNT]f32,
    hyper_streams: *[HC_DIM]u16,
) void {
    const sg_logit = weights_mod.bf16ToF32(sh_egate_bf16);
    const sg: f32 = 1.0 / (1.0 + @exp(-sg_logit));
    const inj0 = hc_inject[0];
    const inj1 = hc_inject[1];
    const inj2 = hc_inject[2];
    const inj3 = hc_inject[3];
    for (0..DIM) |m| {
        const routed = weights_mod.bf16ToF32(weights_mod.f32ToBf16(routed_f32[m]));
        const sh_val = weights_mod.bf16ToF32(sh_out[m]);
        const mlp_out = weights_mod.bf16ToF32(weights_mod.f32ToBf16(@mulAdd(f32, sg, sh_val, routed)));
        hyper_streams[0 * DIM + m] = weights_mod.f32ToBf16(@mulAdd(f32, mlp_out, inj0, weights_mod.bf16ToF32(hyper_streams[0 * DIM + m])));
        hyper_streams[1 * DIM + m] = weights_mod.f32ToBf16(@mulAdd(f32, mlp_out, inj1, weights_mod.bf16ToF32(hyper_streams[1 * DIM + m])));
        hyper_streams[2 * DIM + m] = weights_mod.f32ToBf16(@mulAdd(f32, mlp_out, inj2, weights_mod.bf16ToF32(hyper_streams[2 * DIM + m])));
        hyper_streams[3 * DIM + m] = weights_mod.f32ToBf16(@mulAdd(f32, mlp_out, inj3, weights_mod.bf16ToF32(hyper_streams[3 * DIM + m])));
    }
}

test "Qwen4Xe offline ScratchLayout & IoLayout fit cleanly in UMA" {
    const sl = ScratchLayout.build();
    const io = IoLayout.build();
    try std.testing.expect(sl.total_bytes > 40 * 1024 * 1024 and sl.total_bytes < 160 * 1024 * 1024);
    try std.testing.expect(io.total_bytes >= 8192 and io.total_bytes < 64 * 1024);
    try std.testing.expectEqual(@as(usize, 0), splitBucket(128));
    try std.testing.expectEqual(@as(usize, 4), splitBucket(12000));
    // Intel Xe3 keeps num_splits identical across S=1, S=2, S=4 for all 8 buckets (zero split-cap drift).
    const want_splits = [_]u32{ 1, 8, 16, 32, 48, 64, 96, 128 };
    for (want_splits, 0..) |want, bk| {
        try std.testing.expectEqual(want, bucketNumSplits(bk, 1));
        try std.testing.expectEqual(want, bucketNumSplits(bk, 2));
        try std.testing.expectEqual(want, bucketNumSplits(bk, 4));
    }
    // Shared qwen4_common.bucketNumSplits8 remains unchanged for non-Intel callers (MAX_SPLIT_SLOTS=128).
    try std.testing.expectEqual(@as(u32, 64), q4c.bucketNumSplits8(7, 2, MAX_SPLIT_SLOTS));
    // `attn_split` aliases `gdn_wy` (zero scratch growth over v0.8.0) and `gdn_sync` fits S=15 without OOB.
    try std.testing.expectEqual(sl.gdn_wy, sl.attn_split);
    try std.testing.expect(sl.attn_qg - sl.gdn_wy >= ATTN_SPLIT_BYTES);
    try std.testing.expect(sl.gdn_wy - sl.gdn_sync >= 1024 + 15 * @as(u64, GDN_NV) * 8 * 4);
    try std.testing.expect(sl.total_bytes < 144 * 1024 * 1024);
}

test "Qwen4Xe combineRoutedSharedHyperCpu matches GPU moe_down_fused formula bit-for-bit" {
    var routed: [DIM]f32 = [_]f32{0.0} ** DIM;
    var sh_out: [DIM]u16 = [_]u16{0} ** DIM;
    var hyper: [HC_DIM]u16 = [_]u16{0} ** HC_DIM;
    const hc_inj: [HC_COUNT]f32 = .{ 0.75, -0.25, 1.5, 0.125 };
    const sh_egate = weights_mod.f32ToBf16(0.5);

    for (0..DIM) |m| {
        const mf: f32 = @floatFromInt(@as(i32, @intCast(m % 17)) - 8);
        routed[m] = mf * 0.125;
        sh_out[m] = weights_mod.f32ToBf16(mf * -0.25);
        for (0..HC_COUNT) |c| {
            hyper[c * DIM + m] = weights_mod.f32ToBf16(@as(f32, @floatFromInt(c + 1)) * 0.5);
        }
    }

    const expected = hyper;
    combineRoutedSharedHyperCpu(&routed, &sh_out, sh_egate, &hc_inj, &hyper);

    const sg: f32 = 1.0 / (1.0 + @exp(-weights_mod.bf16ToF32(sh_egate)));
    for (0..DIM) |m| {
        const r = weights_mod.bf16ToF32(weights_mod.f32ToBf16(routed[m]));
        const sh = weights_mod.bf16ToF32(sh_out[m]);
        const mlp_out = weights_mod.bf16ToF32(weights_mod.f32ToBf16(@mulAdd(f32, sg, sh, r)));
        for (0..HC_COUNT) |c| {
            const hv = weights_mod.bf16ToF32(expected[c * DIM + m]);
            const want = weights_mod.f32ToBf16(@mulAdd(f32, mlp_out, hc_inj[c], hv));
            try std.testing.expectEqual(want, hyper[c * DIM + m]);
        }
    }
}
