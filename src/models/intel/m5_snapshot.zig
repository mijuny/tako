//! Intel Xe3 Mistral 5 Nano 95B-A7B scratch/IO layouts & PrefixSnapshot capture/restore.
//!
//! Symmetric with `src/models/agx/m5_snapshot.zig` & `src/models/nv/m5_snapshot.zig`.

const std = @import("std");
const capabilities = @import("../../hal/capabilities.zig");
const mw = @import("m5_weights.zig");
const m5_sw = @import("../paged_kv/m5_weights.zig");
const m5_snap = @import("../paged_kv/m5_snapshot.zig");
const xe_common = @import("xe_common.zig");
const m5_mod = @import("../mistral5_xe.zig");

const Mistral5Xe = m5_mod.Mistral5Xe;
const AgxPrefixSnapshot = m5_snap.AgxPrefixSnapshot;
const clflushRange = xe_common.clflushRange;
const take256 = xe_common.bump256;

const DIM = m5_sw.DIM;
const NUM_STREAMS = m5_sw.NUM_STREAMS;
const VOCAB = m5_sw.VOCAB;
const GDP_NH = m5_sw.GDP_NH;
const GDP_Q_DIM = m5_sw.GDP_Q_DIM;
const GDP_K_DIM = m5_sw.GDP_K_DIM;
const GDP_V_DIM = m5_sw.GDP_V_DIM;
const GDP_O_DIM = m5_sw.GDP_O_DIM;
const GDP_BETA_DIM = m5_sw.GDP_BETA_DIM;
const MQA_NQ = m5_sw.MQA_NQ;
const MQA_Q_DIM = m5_sw.MQA_Q_DIM;
const MQA_KV_DIM = m5_sw.MQA_KV_DIM;
const DSA_NH = m5_sw.DSA_NH;
const DSA_HD = m5_sw.DSA_HD;
const DSA_Q_DIM = m5_sw.DSA_Q_DIM;
const DSA_TOPK = m5_sw.DSA_TOPK;
const DENSE_FFN_INTER = m5_sw.DENSE_FFN_INTER;
const MOE_NUM_EXPERTS = m5_sw.MOE_NUM_EXPERTS;
const MOE_TOP_K = m5_sw.MOE_TOP_K;
const MOE_LATENT = m5_sw.MOE_LATENT;
const MOE_INTER = m5_sw.MOE_INTER;
const MOE_SHARED_INTER = m5_sw.MOE_SHARED_INTER;
const MAX_BATCH = mw.MAX_BATCH;
const MAX_MOE_TILES = m5_sw.MAX_MOE_TILES;
const DSA_STRIPE = m5_sw.DSA_STRIPE;
const MAX_CANDS = m5_sw.MAX_CANDS;
const SDPA_SPLITS = m5_sw.SDPA_SPLITS;
const DSA_TOPK_TMP_SLOT_U32 = m5_sw.DSA_TOPK_TMP_SLOT_U32;

pub const ScratchLayout = struct {
    streams: u64 = 0,
    x_norm: u64 = 0,
    shortcut: u64 = 0,
    q_buf: u64 = 0,
    k_buf: u64 = 0,
    v_buf: u64 = 0,
    q_conv: u64 = 0,
    k_conv: u64 = 0,
    v_conv: u64 = 0,
    z_buf: u64 = 0,
    beta_f32: u64 = 0,
    decay_f32: u64 = 0,
    attn_mid: u64 = 0,
    attn_out: u64 = 0,
    ffn_mid: u64 = 0,
    sh_out: u64 = 0,
    lat_in: u64 = 0,
    moe_logits: u64 = 0,
    moe_idx: u64 = 0,
    moe_staged_idx: u64 = 0,
    moe_w: u64 = 0,
    moe_mid: u64 = 0,
    moe_w2_out: u64 = 0,
    tile_expert: u64 = 0,
    tile_count: u64 = 0,
    tile_sk: u64 = 0,
    num_tiles: u64 = 0,
    lat_norm: u64 = 0,
    routed_out: u64 = 0,
    dsa_q_norm: u64 = 0,
    dsa_q: u64 = 0,
    dsa_k: u64 = 0,
    dsa_w: u64 = 0,
    dsa_scores: u64 = 0,
    dsa_topk: u64 = 0,
    dsa_topk_tmp: u64 = 0,
    sdpa_split: u64 = 0,
    mtp_eh: u64 = 0,
    logits_f32: u64 = 0,
    argmax_part_val: u64 = 0,
    argmax_part_idx: u64 = 0,
    cand_cnt: u64 = 0,
    total_bytes: u64 = 0,

    pub fn build(max_ctx: u32) ScratchLayout {
        var cur: u64 = 0;
        var sl: ScratchLayout = .{};
        const mb: u64 = MAX_BATCH;

        sl.streams = take256(&cur, mb * NUM_STREAMS * DIM * 2);
        sl.x_norm = take256(&cur, mb * DIM * 2);
        sl.shortcut = take256(&cur, mb * DIM * 2);
        sl.q_buf = take256(&cur, mb * @max(GDP_Q_DIM, MQA_Q_DIM) * 2);
        sl.k_buf = take256(&cur, mb * @max(GDP_K_DIM, MQA_KV_DIM) * 2);
        sl.v_buf = take256(&cur, mb * @max(GDP_V_DIM, MQA_KV_DIM) * 2);
        sl.q_conv = take256(&cur, mb * GDP_Q_DIM * 2);
        sl.k_conv = take256(&cur, mb * GDP_K_DIM * 2);
        sl.v_conv = take256(&cur, mb * GDP_V_DIM * 2);
        sl.z_buf = take256(&cur, mb * GDP_O_DIM * 2);
        sl.beta_f32 = take256(&cur, mb * GDP_BETA_DIM * 4);
        sl.decay_f32 = take256(&cur, mb * GDP_NH * 4);
        sl.attn_mid = take256(&cur, mb * @max(GDP_O_DIM, MQA_Q_DIM) * 2);
        sl.attn_out = take256(&cur, mb * DIM * 2);
        sl.ffn_mid = take256(&cur, mb * @max(DENSE_FFN_INTER, MOE_SHARED_INTER) * 2);
        sl.sh_out = take256(&cur, mb * DIM * 2);
        sl.lat_in = take256(&cur, mb * MOE_LATENT * 2);
        sl.moe_logits = take256(&cur, mb * MOE_NUM_EXPERTS * 4);
        sl.moe_idx = take256(&cur, mb * MOE_TOP_K * 4);
        sl.moe_staged_idx = take256(&cur, mb * MOE_TOP_K * 4);
        sl.moe_w = take256(&cur, mb * MOE_TOP_K * 4);
        sl.moe_mid = take256(&cur, mb * MOE_TOP_K * MOE_INTER * 2);
        sl.moe_w2_out = take256(&cur, mb * MOE_TOP_K * MOE_LATENT * 4);
        sl.tile_expert = take256(&cur, @as(u64, MAX_MOE_TILES) * 4);
        sl.tile_count = take256(&cur, @as(u64, MAX_MOE_TILES) * 4);
        sl.tile_sk = take256(&cur, @as(u64, MAX_MOE_TILES) * 32 * 4);
        sl.num_tiles = take256(&cur, 256);
        sl.lat_norm = take256(&cur, mb * MOE_LATENT * 2);
        sl.routed_out = take256(&cur, mb * DIM * 2);
        sl.dsa_q_norm = take256(&cur, mb * DIM * 2);
        sl.dsa_q = take256(&cur, mb * DSA_Q_DIM * 2);
        sl.dsa_k = take256(&cur, mb * DSA_HD * 2);
        sl.dsa_w = take256(&cur, mb * DSA_NH * 4);
        sl.dsa_scores = take256(&cur, @as(u64, DSA_STRIPE) * max_ctx * 4);
        sl.dsa_topk = take256(&cur, mb * DSA_TOPK * 4);
        sl.dsa_topk_tmp = take256(&cur, 4 * @as(u64, DSA_TOPK_TMP_SLOT_U32) * 4);
        sl.sdpa_split = take256(&cur, 4 * @as(u64, SDPA_SPLITS) * (MQA_Q_DIM + 2 * MQA_NQ) * 4);
        sl.mtp_eh = take256(&cur, 4 * DIM * 2 * 2);
        sl.logits_f32 = take256(&cur, 4 * @as(u64, VOCAB) * 4);
        sl.argmax_part_val = take256(&cur, 4 * 256 * 4);
        sl.argmax_part_idx = take256(&cur, 4 * 256 * 4);
        sl.cand_cnt = take256(&cur, 256);

        sl.total_bytes = std.mem.alignForward(u64, cur, 4096);
        return sl;
    }
};

pub const IoLayout = struct {
    tok_ids: u64 = 0,
    pos_ctrl: u64 = 0,
    out_tok: u64 = 0,
    out_val: u64 = 0,
    mtp_draft_toks: u64 = 0,
    mtp_out_val: u64 = 0,
    cand_delta: u64 = 0,
    cand_ids: u64 = 0,
    cand_vals: u64 = 0,
    total_bytes: u64 = 0,

    pub fn build() IoLayout {
        var cur: u64 = 0;
        var io: IoLayout = .{};
        io.tok_ids = take256(&cur, @as(u64, MAX_BATCH) * 4);
        io.pos_ctrl = take256(&cur, 256);
        io.out_tok = take256(&cur, 256);
        io.out_val = take256(&cur, 256);
        io.mtp_draft_toks = take256(&cur, 256);
        io.mtp_out_val = take256(&cur, 256);
        io.cand_delta = take256(&cur, 256);
        io.cand_ids = take256(&cur, 4 * @as(u64, MAX_CANDS) * 4);
        io.cand_vals = take256(&cur, 4 * @as(u64, MAX_CANDS) * 4);
        io.total_bytes = std.mem.alignForward(u64, cur, 4096);
        return io;
    }
};

/// Capture self-contained PrefixSnapshot (GDP state + GDP conv + MQA KV) for `ServeEngine` PrefixCache.
pub fn captureAgxPrefixSnapshot(self: *Mistral5Xe, allocator: std.mem.Allocator, prefix_tokens: []const u32, observe_mtp: bool) !AgxPrefixSnapshot {
    _ = observe_mtp;
    if (self.isDeviceFaulted()) return error.DeviceFaulted;
    if (self.poisoned) return error.ModelPoisoned;
    if (self.s4_verify_pending or self.mtp_verify_pending) return error.MtpVerifyPending;
    if (prefix_tokens.len != self.pos) return error.SnapshotLengthMismatch;
    capabilities.cpuLoadFence();

    const toks_copy = try allocator.dupe(u32, prefix_tokens);
    errdefer {
        std.crypto.secureZero(u32, toks_copy);
        allocator.free(toks_copy);
    }

    const s_len: usize = @intCast(self.gdp_state_bytes);
    const c_len: usize = @intCast(self.gdp_conv_bytes);
    const bank_off: usize = if (self.gdp_state_bank == 0) 0 else (s_len + c_len);
    const mqa_per_layer: usize = @as(usize, self.pos) * (MQA_KV_DIM * 4 + DSA_HD * 2);

    const gdp_state = try allocator.alloc(u8, s_len);
    errdefer {
        std.crypto.secureZero(u8, gdp_state);
        allocator.free(gdp_state);
    }
    const gdp_conv = try allocator.alloc(u8, c_len);
    errdefer {
        std.crypto.secureZero(u8, gdp_conv);
        allocator.free(gdp_conv);
    }
    const mqa_tail = try allocator.alloc(u8, self.num_mqa * mqa_per_layer);
    errdefer {
        std.crypto.secureZero(u8, mqa_tail);
        allocator.free(mqa_tail);
    }

    if (s_len + c_len > 0) {
        const gs = self.gdp_state_buf.hostSlice().?;
        clflushRange(gs.ptr + bank_off, s_len + c_len);
        @memcpy(gdp_state, gs[bank_off..][0..s_len]);
        @memcpy(gdp_conv, gs[bank_off + s_len ..][0..c_len]);
    }

    if (self.pos > 0 and self.num_mqa > 0) {
        const kv_src = self.mqa_kv_buf.hostSlice().?;
        const k_b: usize = @as(usize, self.pos) * MQA_KV_DIM * 2;
        const ki_b: usize = @as(usize, self.pos) * DSA_HD * 2;
        var off: usize = 0;
        for (0..self.num_mqa) |ai| {
            const ac = &self.mqa_caches[ai];
            const spans = .{
                .{ @as(usize, @intCast(ac.k_off)), k_b },
                .{ @as(usize, @intCast(ac.v_off)), k_b },
                .{ @as(usize, @intCast(ac.k_idx_off)), ki_b },
            };
            inline for (spans) |sp| {
                clflushRange(kv_src.ptr + sp[0], sp[1]);
                @memcpy(mqa_tail[off..][0..sp[1]], kv_src[sp[0]..][0..sp[1]]);
                off += sp[1];
            }
        }
    }
    return .{ .tokens = toks_copy, .pos = self.pos, .gdp_state = gdp_state, .gdp_conv = gdp_conv, .mqa_tail = mqa_tail };
}

pub fn restoreAgxPrefixSnapshot(self: *Mistral5Xe, snap: *const AgxPrefixSnapshot) !void {
    if (self.isDeviceFaulted()) return error.DeviceFaulted;
    if (snap.pos > self.max_ctx) return error.ContextOverflow;
    if (snap.tokens.len != snap.pos) return error.InvalidSnapshot;
    if (snap.mqa_blocks.len != 0) return error.InvalidSnapshot;
    const s_len: usize = @intCast(self.gdp_state_bytes);
    const c_len: usize = @intCast(self.gdp_conv_bytes);
    const exp_mqa: usize = self.num_mqa * @as(usize, snap.pos) * (MQA_KV_DIM * 4 + DSA_HD * 2);
    if (snap.gdp_state.len != s_len or snap.gdp_conv.len != c_len or snap.mqa_tail.len != exp_mqa) return error.InvalidSnapshot;

    self.poisoned = true;
    self.gdp_state_bank = 0;
    if (s_len + c_len > 0) {
        const gs = self.gdp_state_buf.hostSlice().?;
        @memcpy(gs[0..s_len], snap.gdp_state);
        @memcpy(gs[s_len..][0..c_len], snap.gdp_conv);
        clflushRange(gs.ptr, s_len + c_len);
    }
    if (snap.pos > 0 and self.num_mqa > 0) {
        const kv_dst = self.mqa_kv_buf.hostSlice().?;
        const k_b: usize = @as(usize, snap.pos) * MQA_KV_DIM * 2;
        const ki_b: usize = @as(usize, snap.pos) * DSA_HD * 2;
        var off: usize = 0;
        for (0..self.num_mqa) |ai| {
            const ac = &self.mqa_caches[ai];
            const spans = .{
                .{ @as(usize, @intCast(ac.k_off)), k_b },
                .{ @as(usize, @intCast(ac.v_off)), k_b },
                .{ @as(usize, @intCast(ac.k_idx_off)), ki_b },
            };
            inline for (spans) |sp| {
                @memcpy(kv_dst[sp[0]..][0..sp[1]], snap.mqa_tail[off..][0..sp[1]]);
                clflushRange(kv_dst.ptr + sp[0], sp[1]);
                off += sp[1];
            }
        }
    }
    capabilities.cpuStoreFence();
    self.pos = snap.pos;
    self.mtp_pos = 0;
    self.mtp_ready = false;
    self.mtp_verify_pending = false;
    self.s4_verify_pending = false;
    self.logits_valid = false;
    self.poisoned = false;
}
