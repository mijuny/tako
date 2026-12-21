//! Self-contained UMA Prefix Snapshot capture & restore for Apple AGX Qwen4-35B-A3B.

const std = @import("std");
const capabilities = @import("../../hal/capabilities.zig");
const w = @import("qwen4_weights.zig");

pub const AgxQwen4PrefixSnapshot = struct {
    tokens: []u32,
    pos: u32,
    mtp_pos: u32,
    mtp_ready: bool,
    ple_prev_toks: [2]u32,
    ple_conv_state: []u8,
    gdn_conv: []u8,
    gdn_state: []u8,
    attn_kv: []u8,
    mtp_kv: []u8,
    mtp_prev_tail: []u8,

    pub fn deinit(self: *AgxQwen4PrefixSnapshot, allocator: std.mem.Allocator) void {
        allocator.free(self.tokens);
        allocator.free(self.ple_conv_state);
        allocator.free(self.gdn_conv);
        allocator.free(self.gdn_state);
        allocator.free(self.attn_kv);
        allocator.free(self.mtp_kv);
        allocator.free(self.mtp_prev_tail);
        self.* = undefined;
    }

    pub fn byteSize(self: *const AgxQwen4PrefixSnapshot) usize {
        return self.tokens.len * @sizeOf(u32) +
            self.ple_conv_state.len +
            self.gdn_conv.len +
            self.gdn_state.len +
            self.attn_kv.len +
            self.mtp_kv.len +
            self.mtp_prev_tail.len;
    }
};

const CopyDir = enum { capture, restore };

fn kvLayerBytes(n_toks: u32) usize {
    return w.ATTN_NKV * (2 * @as(usize, n_toks) * w.ATTN_HD + 2 * @as(usize, n_toks) * 4);
}

fn transferKvLayer(
    comptime dir: CopyDir,
    kv_raw: []u8,
    packed_buf: if (dir == .capture) []u8 else []const u8,
    ac: anytype,
    max_ctx: u32,
    n_toks: u32,
    packed_off: *usize,
) void {
    const per_kv = @as(usize, n_toks) * w.ATTN_HD;
    const per_sc = @as(usize, n_toks) * 4;
    const ctx_kv = @as(usize, max_ctx) * w.ATTN_HD;
    const ctx_sc = @as(usize, max_ctx) * 4;
    for (0..w.ATTN_NKV) |h| {
        const spans = .{
            .{ @as(usize, @intCast(ac.k_off)) + h * ctx_kv, per_kv },
            .{ @as(usize, @intCast(ac.v_off)) + h * ctx_kv, per_kv },
            .{ @as(usize, @intCast(ac.ks_off)) + h * ctx_sc, per_sc },
            .{ @as(usize, @intCast(ac.vs_off)) + h * ctx_sc, per_sc },
        };
        inline for (spans) |sp| {
            const raw_sl = kv_raw[sp[0]..][0..sp[1]];
            const pkg_sl = packed_buf[packed_off.*..][0..sp[1]];
            if (dir == .capture) @memcpy(pkg_sl, raw_sl) else @memcpy(raw_sl, pkg_sl);
            packed_off.* += sp[1];
        }
    }
}

pub fn capture(
    model: anytype,
    allocator: std.mem.Allocator,
    prefix_tokens: []const u32,
    observe_mtp: bool,
) !AgxQwen4PrefixSnapshot {
    if (model.poisoned) return error.ModelPoisoned;
    if (model.dev.quarantined) return error.DeviceQuarantined;
    if (model.mtp_verify_pending) return error.MtpVerifyPending;
    if (prefix_tokens.len != model.pos) return error.SnapshotLengthMismatch;
    capabilities.cpuLoadFence();

    const tok_copy = try allocator.dupe(u32, prefix_tokens);
    errdefer allocator.free(tok_copy);

    const sc = model.scratch_buf.hostSlice().?;
    const ple_conv = try allocator.dupe(u8, sc[@intCast(model.sl.ple_conv_state)..][0 .. 9 * w.HC_DIM * 2]);
    errdefer allocator.free(ple_conv);

    const gdn_raw = model.gdn_cache_buf.hostSlice().?;
    const conv_one = 3 * w.GDN_CONV_DIM * 2;
    const state_one = @as(usize, w.GDN_NV) * w.GDN_DV * w.GDN_DK * 4;
    const gdn_conv = try allocator.alloc(u8, w.NUM_GDN_LAYERS * conv_one);
    errdefer allocator.free(gdn_conv);
    const gdn_state = try allocator.alloc(u8, w.NUM_GDN_LAYERS * state_one);
    errdefer allocator.free(gdn_state);

    const bank = model.gdn_state_buf_idx;
    for (0..w.NUM_GDN_LAYERS) |gi| {
        const gc = model.gdn_caches[gi];
        @memcpy(gdn_conv[gi * conv_one ..][0..conv_one], gdn_raw[@intCast(gc.conv_off)..][0..conv_one]);
        const st_off = if (bank == 0) gc.state0_off else gc.state1_off;
        @memcpy(gdn_state[gi * state_one ..][0..state_one], gdn_raw[@intCast(st_off)..][0..state_one]);
    }

    const kv_raw = model.attn_kv_buf.hostSlice().?;
    const attn_kv = try allocator.alloc(u8, w.NUM_ATTN_LAYERS * kvLayerBytes(model.pos));
    errdefer allocator.free(attn_kv);
    var dst_off: usize = 0;
    for (0..w.NUM_ATTN_LAYERS) |ai| {
        transferKvLayer(.capture, kv_raw, attn_kv, model.attn_caches[ai], model.max_ctx, model.pos, &dst_off);
    }

    const save_mtp = observe_mtp and model.mtp != null and model.mtp_kv_buf != null and model.mtp_ready and model.pos > 0 and model.mtp_pos + 1 == model.pos;
    const mtp_kv = try allocator.alloc(u8, if (save_mtp) kvLayerBytes(model.mtp_pos) else 0);
    errdefer allocator.free(mtp_kv);
    if (save_mtp and model.mtp_pos > 0) {
        var moff: usize = 0;
        transferKvLayer(.capture, model.mtp_kv_buf.?.hostSlice().?, mtp_kv, model.mtp_kv_cache, model.max_ctx, model.mtp_pos, &moff);
    }

    const mtp_tail = if (save_mtp)
        try allocator.dupe(u8, sc[@intCast(model.sl.mtp_prev_tail)..][0 .. w.HC_DIM * 2])
    else
        try allocator.alloc(u8, 0);
    errdefer allocator.free(mtp_tail);

    return .{
        .tokens = tok_copy,
        .pos = model.pos,
        .mtp_pos = if (save_mtp) model.mtp_pos else 0,
        .mtp_ready = save_mtp,
        .ple_prev_toks = model.ple_prev_toks,
        .ple_conv_state = ple_conv,
        .gdn_conv = gdn_conv,
        .gdn_state = gdn_state,
        .attn_kv = attn_kv,
        .mtp_kv = mtp_kv,
        .mtp_prev_tail = mtp_tail,
    };
}

pub fn restore(model: anytype, snap: *const AgxQwen4PrefixSnapshot) !void {
    if (model.dev.quarantined) return error.DeviceQuarantined;
    if (snap.pos > model.max_ctx or snap.mtp_pos > model.max_ctx) return error.ContextFull;
    if (snap.tokens.len != snap.pos) return error.InvalidSnapshot;

    const expected_ple = 9 * w.HC_DIM * 2;
    const conv_one = 3 * w.GDN_CONV_DIM * 2;
    const state_one = @as(usize, w.GDN_NV) * w.GDN_DV * w.GDN_DK * 4;
    if (snap.ple_conv_state.len != expected_ple or
        snap.gdn_conv.len != w.NUM_GDN_LAYERS * conv_one or
        snap.gdn_state.len != w.NUM_GDN_LAYERS * state_one or
        snap.attn_kv.len != w.NUM_ATTN_LAYERS * kvLayerBytes(snap.pos))
    {
        return error.InvalidSnapshot;
    }
    if (snap.mtp_ready) {
        if (snap.pos == 0 or snap.mtp_pos + 1 != snap.pos or
            snap.mtp_kv.len != kvLayerBytes(snap.mtp_pos) or
            snap.mtp_prev_tail.len != w.HC_DIM * 2) return error.InvalidSnapshot;
    }

    const sc = model.scratch_buf.hostSlice().?;
    @memcpy(sc[@intCast(model.sl.ple_conv_state)..][0..expected_ple], snap.ple_conv_state);
    @memset(sc[@intCast(model.sl.gdn_sync)..][0..1024], 0);

    const gdn_raw = model.gdn_cache_buf.hostSlice().?;
    for (0..w.NUM_GDN_LAYERS) |gi| {
        const gc = model.gdn_caches[gi];
        @memcpy(gdn_raw[@intCast(gc.conv_off)..][0..conv_one], snap.gdn_conv[gi * conv_one ..][0..conv_one]);
        @memcpy(gdn_raw[@intCast(gc.state0_off)..][0..state_one], snap.gdn_state[gi * state_one ..][0..state_one]);
    }

    const kv_raw = model.attn_kv_buf.hostSlice().?;
    var src_off: usize = 0;
    for (0..w.NUM_ATTN_LAYERS) |ai| {
        transferKvLayer(.restore, kv_raw, snap.attn_kv, model.attn_caches[ai], model.max_ctx, snap.pos, &src_off);
    }

    if (snap.mtp_ready and model.mtp_kv_buf != null) {
        if (snap.mtp_pos > 0) {
            var moff: usize = 0;
            transferKvLayer(.restore, model.mtp_kv_buf.?.hostSlice().?, snap.mtp_kv, model.mtp_kv_cache, model.max_ctx, snap.mtp_pos, &moff);
        }
        if (snap.mtp_prev_tail.len == w.HC_DIM * 2) {
            @memcpy(sc[@intCast(model.sl.mtp_prev_tail)..][0 .. w.HC_DIM * 2], snap.mtp_prev_tail);
        }
    }

    model.pos = snap.pos;
    model.mtp_pos = if (snap.mtp_ready and model.mtp != null) snap.mtp_pos else 0;
    model.mtp_ready = snap.mtp_ready and model.mtp != null;
    model.mtp_verify_pending = false;
    model.mtp_redraft_ready = false;
    model.gdn_state_buf_idx = 0;
    model.ple_prev_toks = snap.ple_prev_toks;
    model.logits_valid = false;
    model.poisoned = false;
    capabilities.cpuStoreFence();
}
