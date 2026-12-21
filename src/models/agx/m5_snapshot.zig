//! Direct UMA `GEM_WRITEBACK` PrefixSnapshot capture & restore for Apple AGX Mistral 5 Nano.

const std = @import("std");
const capabilities = @import("../../hal/capabilities.zig");
const m5_nv = @import("../mistral5_nv.zig");
const mw = @import("m5_weights.zig");

pub const PrefixSnapshot = m5_nv.PrefixSnapshot;

pub const AgxPrefixSnapshot = struct {
    tokens: []u32,
    pos: u32,
    gdp_state: []u8,
    gdp_conv: []u8,
    mqa_kv: []u8,
    mtp_kv: []u8 = &.{},
    mtp_h_tail: []u8 = &.{},
    mtp_pos: u32 = 0,
    mtp_ready: bool = false,

    pub fn deinit(self: *AgxPrefixSnapshot, allocator: std.mem.Allocator) void {
        if (self.tokens.len > 0) {
            std.crypto.secureZero(u32, self.tokens);
            allocator.free(self.tokens);
        }
        inline for (.{ "gdp_state", "gdp_conv", "mqa_kv", "mtp_kv", "mtp_h_tail" }) |f| {
            const sl = @field(self, f);
            if (sl.len > 0) {
                std.crypto.secureZero(u8, sl);
                allocator.free(sl);
            }
        }
        self.* = .{ .tokens = &.{}, .pos = 0, .gdp_state = &.{}, .gdp_conv = &.{}, .mqa_kv = &.{} };
    }
};

const CopyDir = enum { capture, restore };

fn transferMqaCache(
    comptime dir: CopyDir,
    kv_slab: []u8,
    packed_buf: if (dir == .capture) []u8 else []const u8,
    ac: *const mw.MqaCachePtrs,
    n_toks: u32,
    packed_off: *usize,
) void {
    const k_b: usize = @as(usize, n_toks) * mw.MQA_KV_DIM * 2;
    const ki_b: usize = @as(usize, n_toks) * mw.DSA_HD * 2;
    const spans = .{
        .{ @as(usize, @intCast(ac.k_off)), k_b },
        .{ @as(usize, @intCast(ac.v_off)), k_b },
        .{ @as(usize, @intCast(ac.k_idx_off)), ki_b },
    };
    inline for (spans) |sp| {
        const raw = kv_slab[sp[0]..][0..sp[1]];
        const pkg = packed_buf[packed_off.*..][0..sp[1]];
        if (dir == .capture) @memcpy(pkg, raw) else @memcpy(raw, pkg);
        packed_off.* += sp[1];
    }
}

pub fn capturePrefixSnapshot(model: anytype, allocator: std.mem.Allocator, prefix_tokens: []const u32) !PrefixSnapshot {
    if (model.isDeviceFaulted()) return error.DeviceFaulted;
    if (model.poisoned) return error.ModelPoisoned;
    if (model.mtp_pending_mode != .none) return error.MtpVerifyPending;
    if (prefix_tokens.len != model.pos) return error.SnapshotLengthMismatch;
    capabilities.cpuLoadFence();

    const toks_copy = try allocator.dupe(u32, prefix_tokens);
    errdefer {
        std.crypto.secureZero(u32, toks_copy);
        allocator.free(toks_copy);
    }

    const gdp_s_len: usize = @intCast(model.gdp_state_bytes);
    const gdp_c_len: usize = @intCast(model.gdp_conv_bytes);
    const mqa_per_layer: usize = @as(usize, model.pos) * (mw.MQA_KV_DIM * 4 + mw.DSA_HD * 2);

    const gdp_state = try allocator.alloc(u8, gdp_s_len);
    errdefer {
        std.crypto.secureZero(u8, gdp_state);
        allocator.free(gdp_state);
    }
    const gdp_conv = try allocator.alloc(u8, gdp_c_len);
    errdefer {
        std.crypto.secureZero(u8, gdp_conv);
        allocator.free(gdp_conv);
    }
    const mqa_kv = try allocator.alloc(u8, model.num_mqa * mqa_per_layer);
    errdefer {
        std.crypto.secureZero(u8, mqa_kv);
        allocator.free(mqa_kv);
    }

    const bank = model.gdp_bank_idx;
    @memcpy(gdp_state, model.gdp_state_banks[bank].hostSlice().?[0..gdp_s_len]);
    @memcpy(gdp_conv, model.gdp_conv_banks[bank].hostSlice().?[0..gdp_c_len]);

    if (model.pos > 0) {
        const kv_src = model.mqa_kv_slab.hostSlice().?;
        var off: usize = 0;
        for (0..model.num_mqa) |ai| transferMqaCache(.capture, kv_src, mqa_kv, &model.mqa_caches[ai], model.pos, &off);
    }
    return .{ .tokens = toks_copy, .pos = model.pos, .gdp_state = gdp_state, .gdp_conv = gdp_conv, .mqa_kv = mqa_kv };
}

pub fn restorePrefixSnapshot(model: anytype, snap: *const PrefixSnapshot) !void {
    if (model.isDeviceFaulted()) return error.DeviceFaulted;
    if (snap.pos > model.max_ctx) return error.ContextOverflow;
    if (snap.tokens.len != snap.pos) return error.InvalidSnapshot;
    const gdp_s_len: usize = @intCast(model.gdp_state_bytes);
    const gdp_c_len: usize = @intCast(model.gdp_conv_bytes);
    const exp_mqa: usize = model.num_mqa * @as(usize, snap.pos) * (mw.MQA_KV_DIM * 4 + mw.DSA_HD * 2);
    if (snap.gdp_state.len != gdp_s_len or snap.gdp_conv.len != gdp_c_len or snap.mqa_kv.len != exp_mqa) return error.InvalidSnapshot;

    model.poisoned = true;
    model.gdp_bank_idx = 0;
    @memcpy(model.gdp_state_banks[0].hostSlice().?[0..gdp_s_len], snap.gdp_state);
    @memcpy(model.gdp_conv_banks[0].hostSlice().?[0..gdp_c_len], snap.gdp_conv);

    if (snap.pos > 0) {
        const kv_dst = model.mqa_kv_slab.hostSlice().?;
        var off: usize = 0;
        for (0..model.num_mqa) |ai| transferMqaCache(.restore, kv_dst, snap.mqa_kv, &model.mqa_caches[ai], snap.pos, &off);
    }
    capabilities.cpuStoreFence();
    model.pos = snap.pos;
    model.mtp_pos = 0;
    model.mtp_ready = false;
    model.mtp_pending_mode = .none;
    model.valid_logit_slots = 0;
    model.mtp_redraft_ready = false;
    model.mtp_expect_tok = null;
    model.poisoned = false;
}

pub fn captureAgxPrefixSnapshot(model: anytype, allocator: std.mem.Allocator, prefix_tokens: []const u32, observe_mtp: bool) !AgxPrefixSnapshot {
    const base = try capturePrefixSnapshot(model, allocator, prefix_tokens);
    var out = AgxPrefixSnapshot{ .tokens = base.tokens, .pos = base.pos, .gdp_state = base.gdp_state, .gdp_conv = base.gdp_conv, .mqa_kv = base.mqa_kv };
    errdefer out.deinit(allocator);

    if (observe_mtp and model.mtp != null and model.mtp_ready and model.pos > 0 and model.mtp_pos + 1 == model.pos) {
        const m = &model.mtp.?;
        const mpos = model.mtp_pos;
        const mtp_kv = try allocator.alloc(u8, @as(usize, mpos) * (mw.MQA_KV_DIM * 4 + mw.DSA_HD * 2));
        errdefer allocator.free(mtp_kv);
        if (mpos > 0) {
            var off: usize = 0;
            transferMqaCache(.capture, m.kv_slab.hostSlice().?, mtp_kv, &m.kv_cache, mpos, &off);
        }
        const tail = try allocator.dupe(u8, model.scratch_buf.hostSlice().?[@intCast(model.sl.mtp_h_tail)..][0 .. mw.DIM * 2]);
        out.mtp_kv = mtp_kv;
        out.mtp_h_tail = tail;
        out.mtp_pos = mpos;
        out.mtp_ready = true;
    }
    return out;
}

pub fn restoreAgxPrefixSnapshot(model: anytype, snap: *const AgxPrefixSnapshot) !void {
    try restorePrefixSnapshot(model, &.{ .tokens = snap.tokens, .pos = snap.pos, .gdp_state = snap.gdp_state, .gdp_conv = snap.gdp_conv, .mqa_kv = snap.mqa_kv });
    if (snap.mtp_ready and model.mtp != null and snap.mtp_pos + 1 == snap.pos and snap.mtp_h_tail.len == mw.DIM * 2) {
        const m = &model.mtp.?;
        const mpos = snap.mtp_pos;
        if (snap.mtp_kv.len == @as(usize, mpos) * (mw.MQA_KV_DIM * 4 + mw.DSA_HD * 2)) {
            if (mpos > 0) {
                var off: usize = 0;
                transferMqaCache(.restore, m.kv_slab.hostSlice().?, snap.mtp_kv, &m.kv_cache, mpos, &off);
            }
            @memcpy(model.scratch_buf.hostSlice().?[@intCast(model.sl.mtp_h_tail)..][0 .. mw.DIM * 2], snap.mtp_h_tail);
            capabilities.cpuStoreFence();
            model.mtp_pos = mpos;
            model.mtp_ready = true;
            model.mtp_expect_tok = null;
        }
    }
}
