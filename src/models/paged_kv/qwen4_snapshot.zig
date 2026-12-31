//! Self-contained UMA Prefix Snapshot capture & restore for Apple AGX Qwen4-35B-A3B.
//! Uses refcounted 256-token `KvBlock` pages (`kv_blocks.zig`) for zero-copy prefix sharing,
//! live-lineage skip on capture/restore, parallel P-core copies, and full `secureZero` teardown.

const std = @import("std");
const capabilities = @import("../../hal/capabilities.zig");
const w = @import("qwen4_weights.zig");
const kv_blocks = @import("kv_blocks.zig");

pub const BLOCK_TOKENS = kv_blocks.BLOCK_TOKENS;
pub const KvBlock = kv_blocks.KvBlock;
pub const KvLineage = kv_blocks.KvLineage;

pub const AgxQwen4PrefixSnapshot = struct {
    tokens: []u32,
    pos: u32,
    mtp_pos: u32,
    mtp_ready: bool,
    ple_prev_toks: [2]u32,
    ple_conv_state: []u8,
    gdn_conv: []u8,
    gdn_state: []u8,
    attn_blocks: []*KvBlock = &.{},
    attn_tail: []u8 = &.{},
    mtp_blocks: []*KvBlock = &.{},
    mtp_tail: []u8 = &.{},
    mtp_prev_tail: []u8 = &.{},

    pub fn deinit(self: *AgxQwen4PrefixSnapshot, allocator: std.mem.Allocator) void {
        if (self.tokens.len > 0) {
            std.crypto.secureZero(u32, self.tokens);
            allocator.free(self.tokens);
        }
        kv_blocks.releaseSlice(allocator, self.attn_blocks);
        kv_blocks.releaseSlice(allocator, self.mtp_blocks);
        inline for (.{ "ple_conv_state", "gdn_conv", "gdn_state", "attn_tail", "mtp_tail", "mtp_prev_tail" }) |f| {
            const sl = @field(self, f);
            if (sl.len > 0) {
                std.crypto.secureZero(u8, sl);
                allocator.free(sl);
            }
        }
        self.* = .{
            .tokens = &.{},
            .pos = 0,
            .mtp_pos = 0,
            .mtp_ready = false,
            .ple_prev_toks = .{ 0, 0 },
            .ple_conv_state = &.{},
            .gdn_conv = &.{},
            .gdn_state = &.{},
        };
    }

    pub fn privateBytes(self: *const AgxQwen4PrefixSnapshot) usize {
        return self.tokens.len * @sizeOf(u32) +
            self.ple_conv_state.len +
            self.gdn_conv.len +
            self.gdn_state.len +
            self.attn_tail.len +
            self.mtp_tail.len +
            self.mtp_prev_tail.len;
    }

    pub fn byteSize(self: *const AgxQwen4PrefixSnapshot) usize {
        var total = self.privateBytes();
        for (self.attn_blocks) |b| total += b.data.len;
        for (self.mtp_blocks) |b| total += b.data.len;
        return total;
    }

    pub fn visitKvBlocks(self: *const AgxQwen4PrefixSnapshot, ctx: anytype, comptime cb: fn (@TypeOf(ctx), u64, usize) void) void {
        for (self.attn_blocks) |b| cb(ctx, b.block_id, b.data.len);
        for (self.mtp_blocks) |b| cb(ctx, b.block_id, b.data.len);
    }
};

const CopyDir = enum { capture, restore };

pub fn kvLayerBytes(n_toks: u32) usize {
    return w.ATTN_NKV * (2 * @as(usize, n_toks) * w.ATTN_HD + 2 * @as(usize, n_toks) * 4);
}

fn transferKvLayerRange(
    comptime dir: CopyDir,
    kv_raw: []u8,
    packed_buf: if (dir == .capture) []u8 else []const u8,
    ac: anytype,
    max_ctx: u32,
    tok_start: u32,
    n_toks: u32,
    packed_off: *usize,
) void {
    const start_kv = @as(usize, tok_start) * w.ATTN_HD;
    const per_kv = @as(usize, n_toks) * w.ATTN_HD;
    const start_sc = @as(usize, tok_start) * 4;
    const per_sc = @as(usize, n_toks) * 4;
    const ctx_kv = @as(usize, max_ctx) * w.ATTN_HD;
    const ctx_sc = @as(usize, max_ctx) * 4;
    for (0..w.ATTN_NKV) |h| {
        const spans = .{
            .{ @as(usize, @intCast(ac.k_off)) + h * ctx_kv + start_kv, per_kv },
            .{ @as(usize, @intCast(ac.v_off)) + h * ctx_kv + start_kv, per_kv },
            .{ @as(usize, @intCast(ac.ks_off)) + h * ctx_sc + start_sc, per_sc },
            .{ @as(usize, @intCast(ac.vs_off)) + h * ctx_sc + start_sc, per_sc },
        };
        inline for (spans) |sp| {
            const raw_sl = kv_raw[sp[0]..][0..sp[1]];
            const pkg_sl = packed_buf[packed_off.*..][0..sp[1]];
            if (dir == .capture) @memcpy(pkg_sl, raw_sl) else @memcpy(raw_sl, pkg_sl);
            packed_off.* += sp[1];
        }
    }
}

fn verifyKvLayerRangeEq(
    kv_raw: []const u8,
    packed_buf: []const u8,
    ac: anytype,
    max_ctx: u32,
    tok_start: u32,
    n_toks: u32,
    packed_off: *usize,
) bool {
    const start_kv = @as(usize, tok_start) * w.ATTN_HD;
    const per_kv = @as(usize, n_toks) * w.ATTN_HD;
    const start_sc = @as(usize, tok_start) * 4;
    const per_sc = @as(usize, n_toks) * 4;
    const ctx_kv = @as(usize, max_ctx) * w.ATTN_HD;
    const ctx_sc = @as(usize, max_ctx) * 4;
    for (0..w.ATTN_NKV) |h| {
        const spans = .{
            .{ @as(usize, @intCast(ac.k_off)) + h * ctx_kv + start_kv, per_kv },
            .{ @as(usize, @intCast(ac.v_off)) + h * ctx_kv + start_kv, per_kv },
            .{ @as(usize, @intCast(ac.ks_off)) + h * ctx_sc + start_sc, per_sc },
            .{ @as(usize, @intCast(ac.vs_off)) + h * ctx_sc + start_sc, per_sc },
        };
        inline for (spans) |sp| {
            if (!std.mem.eql(u8, kv_raw[sp[0]..][0..sp[1]], packed_buf[packed_off.*..][0..sp[1]])) return false;
            packed_off.* += sp[1];
        }
    }
    return true;
}

fn transferKvLayersRange(
    comptime dir: CopyDir,
    kv_raw: []u8,
    packed_buf: if (dir == .capture) []u8 else []const u8,
    caches: anytype,
    max_ctx: u32,
    tok_start: u32,
    n_toks: u32,
) void {
    var off: usize = 0;
    for (caches) |ac| transferKvLayerRange(dir, kv_raw, packed_buf, ac, max_ctx, tok_start, n_toks, &off);
}

fn KvXfer(comptime CachesT: type) type {
    return struct {
        raw: []u8,
        caches: CachesT,
        max_ctx: u32,

        fn captureRange(self: @This(), dst: []u8, tok_start: u32, n_toks: u32) void {
            transferKvLayersRange(.capture, self.raw, dst, self.caches, self.max_ctx, tok_start, n_toks);
        }
        fn restoreRange(self: @This(), src: []const u8, tok_start: u32, n_toks: u32) void {
            transferKvLayersRange(.restore, self.raw, src, self.caches, self.max_ctx, tok_start, n_toks);
        }
        fn verifyRange(self: @This(), src: []const u8, tok_start: u32, n_toks: u32) bool {
            var off: usize = 0;
            for (self.caches) |ac| {
                if (!verifyKvLayerRangeEq(self.raw, src, ac, self.max_ctx, tok_start, n_toks, &off)) return false;
            }
            return true;
        }
    };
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

    const n_full: usize = @intCast(model.pos / BLOCK_TOKENS);
    const save_mtp = observe_mtp and model.mtp != null and model.mtp_kv_buf != null and model.mtp_ready and model.pos > 0 and model.mtp_pos + 1 == model.pos;
    const mtp_full: usize = if (save_mtp) @intCast(model.mtp_pos / BLOCK_TOKENS) else 0;

    try model.live_kv_blocks.reserve(model.allocator, n_full);
    if (save_mtp) try model.live_mtp_blocks.reserve(model.allocator, mtp_full);

    // Single ownership via `out` + single `errdefer out.deinit(allocator)` eliminates any OOM double-free.
    var out = AgxQwen4PrefixSnapshot{
        .tokens = &.{},
        .pos = model.pos,
        .mtp_pos = 0,
        .mtp_ready = false,
        .ple_prev_toks = model.ple_prev_toks,
        .ple_conv_state = &.{},
        .gdn_conv = &.{},
        .gdn_state = &.{},
    };
    errdefer out.deinit(allocator);

    out.tokens = try allocator.dupe(u32, prefix_tokens);

    const sc = model.scratch_buf.hostSlice().?;
    out.ple_conv_state = try allocator.dupe(u8, sc[@intCast(model.sl.ple_conv_state)..][0 .. 9 * w.HC_DIM * 2]);

    const gdn_raw = model.gdn_cache_buf.hostSlice().?;
    const conv_one = 3 * w.GDN_CONV_DIM * 2;
    const state_one = @as(usize, w.GDN_NV) * w.GDN_DV * w.GDN_DK * 4;
    out.gdn_conv = try allocator.alloc(u8, w.NUM_GDN_LAYERS * conv_one);
    out.gdn_state = try allocator.alloc(u8, w.NUM_GDN_LAYERS * state_one);

    const bank = model.gdn_state_buf_idx;
    for (0..w.NUM_GDN_LAYERS) |gi| {
        const gc = model.gdn_caches[gi];
        @memcpy(out.gdn_conv[gi * conv_one ..][0..conv_one], gdn_raw[@intCast(gc.conv_off)..][0..conv_one]);
        const st_off = if (bank == 0) gc.state0_off else gc.state1_off;
        @memcpy(out.gdn_state[gi * state_one ..][0..state_one], gdn_raw[@intCast(st_off)..][0..state_one]);
    }

    // Shared `KvBlock`s use `model.allocator` so `live_*_blocks` can never outlive its allocator.
    const AttnCachesT = @TypeOf(model.attn_caches[0..]);
    const attn_paged = try kv_blocks.capturePagedBlocks(
        allocator,
        model.allocator,
        model.attn_caches.len * kvLayerBytes(1),
        model.pos,
        &model.live_kv_blocks,
        KvXfer(AttnCachesT){ .raw = model.attn_kv_buf.hostSlice().?, .caches = model.attn_caches[0..], .max_ctx = model.max_ctx },
        KvXfer(AttnCachesT).captureRange,
    );
    out.attn_blocks = attn_paged.blocks;
    out.attn_tail = attn_paged.tail;

    if (save_mtp) {
        const single_cache = [_]@TypeOf(model.mtp_kv_cache){model.mtp_kv_cache};
        const MtpCachesT = @TypeOf(single_cache[0..]);
        const mtp_paged = try kv_blocks.capturePagedBlocks(
            allocator,
            model.allocator,
            kvLayerBytes(1),
            model.mtp_pos,
            &model.live_mtp_blocks,
            KvXfer(MtpCachesT){ .raw = model.mtp_kv_buf.?.hostSlice().?, .caches = single_cache[0..], .max_ctx = model.max_ctx },
            KvXfer(MtpCachesT).captureRange,
        );
        out.mtp_blocks = mtp_paged.blocks;
        out.mtp_tail = mtp_paged.tail;
        out.mtp_prev_tail = try allocator.dupe(u8, sc[@intCast(model.sl.mtp_prev_tail)..][0 .. w.HC_DIM * 2]);
        out.mtp_pos = model.mtp_pos;
        out.mtp_ready = true;
    }

    model.live_kv_blocks.replaceWith(model.allocator, out.attn_blocks) catch unreachable;
    if (save_mtp) {
        model.live_mtp_blocks.replaceWith(model.allocator, out.mtp_blocks) catch unreachable;
    }
    return out;
}

pub fn restoreImpl(model: anytype, snap: *const AgxQwen4PrefixSnapshot, verify_skipped: bool) !void {
    if (model.dev.quarantined) return error.DeviceQuarantined;
    if (snap.pos > model.max_ctx or snap.mtp_pos > model.max_ctx) return error.ContextFull;
    if (snap.tokens.len != snap.pos) return error.InvalidSnapshot;

    const expected_ple = 9 * w.HC_DIM * 2;
    const conv_one = 3 * w.GDN_CONV_DIM * 2;
    const state_one = @as(usize, w.GDN_NV) * w.GDN_DV * w.GDN_DK * 4;
    const exp_full: usize = @intCast(snap.pos / BLOCK_TOKENS);
    const rem: u32 = snap.pos % BLOCK_TOKENS;
    const exp_blk_bytes = w.NUM_ATTN_LAYERS * kvLayerBytes(BLOCK_TOKENS);
    const exp_tail_bytes = w.NUM_ATTN_LAYERS * kvLayerBytes(rem);

    if (snap.ple_conv_state.len != expected_ple or
        snap.gdn_conv.len != w.NUM_GDN_LAYERS * conv_one or
        snap.gdn_state.len != w.NUM_GDN_LAYERS * state_one or
        snap.attn_blocks.len != exp_full or
        snap.attn_tail.len != exp_tail_bytes)
    {
        return error.InvalidSnapshot;
    }
    for (snap.attn_blocks) |b| if (b.data.len != exp_blk_bytes) return error.InvalidSnapshot;

    if (snap.mtp_ready) {
        const exp_mtp_full: usize = @intCast(snap.mtp_pos / BLOCK_TOKENS);
        const mtp_rem: u32 = snap.mtp_pos % BLOCK_TOKENS;
        if (snap.pos == 0 or snap.mtp_pos + 1 != snap.pos or
            snap.mtp_blocks.len != exp_mtp_full or
            snap.mtp_tail.len != kvLayerBytes(mtp_rem) or
            snap.mtp_prev_tail.len != w.HC_DIM * 2) return error.InvalidSnapshot;
        for (snap.mtp_blocks) |b| if (b.data.len != kvLayerBytes(BLOCK_TOKENS)) return error.InvalidSnapshot;
    }

    if (model.poisoned) {
        model.live_kv_blocks.clear();
        model.live_mtp_blocks.clear();
    }

    try model.live_kv_blocks.reserve(model.allocator, snap.attn_blocks.len);
    const restore_mtp = snap.mtp_ready and model.mtp != null and model.mtp_kv_buf != null;
    if (restore_mtp) try model.live_mtp_blocks.reserve(model.allocator, snap.mtp_blocks.len);

    model.poisoned = true;

    const sc = model.scratch_buf.hostSlice().?;
    @memcpy(sc[@intCast(model.sl.ple_conv_state)..][0..expected_ple], snap.ple_conv_state);
    @memset(sc[@intCast(model.sl.gdn_sync)..][0..1024], 0);

    const gdn_raw = model.gdn_cache_buf.hostSlice().?;
    for (0..w.NUM_GDN_LAYERS) |gi| {
        const gc = model.gdn_caches[gi];
        @memcpy(gdn_raw[@intCast(gc.conv_off)..][0..conv_one], snap.gdn_conv[gi * conv_one ..][0..conv_one]);
        @memcpy(gdn_raw[@intCast(gc.state0_off)..][0..state_one], snap.gdn_state[gi * state_one ..][0..state_one]);
    }

    const AttnCachesT = @TypeOf(model.attn_caches[0..]);
    try kv_blocks.restorePagedBlocks(
        model.attn_caches.len * kvLayerBytes(1),
        snap.attn_blocks,
        snap.attn_tail,
        rem,
        &model.live_kv_blocks,
        verify_skipped,
        KvXfer(AttnCachesT){ .raw = model.attn_kv_buf.hostSlice().?, .caches = model.attn_caches[0..], .max_ctx = model.max_ctx },
        KvXfer(AttnCachesT).restoreRange,
        KvXfer(AttnCachesT).verifyRange,
    );

    if (restore_mtp) {
        const single_cache = [_]@TypeOf(model.mtp_kv_cache){model.mtp_kv_cache};
        const MtpCachesT = @TypeOf(single_cache[0..]);
        try kv_blocks.restorePagedBlocks(
            kvLayerBytes(1),
            snap.mtp_blocks,
            snap.mtp_tail,
            snap.mtp_pos % BLOCK_TOKENS,
            &model.live_mtp_blocks,
            verify_skipped,
            KvXfer(MtpCachesT){ .raw = model.mtp_kv_buf.?.hostSlice().?, .caches = single_cache[0..], .max_ctx = model.max_ctx },
            KvXfer(MtpCachesT).restoreRange,
            KvXfer(MtpCachesT).verifyRange,
        );
        @memcpy(sc[@intCast(model.sl.mtp_prev_tail)..][0 .. w.HC_DIM * 2], snap.mtp_prev_tail);
        model.live_mtp_blocks.replaceWith(model.allocator, snap.mtp_blocks) catch unreachable;
        model.mtp_pos = snap.mtp_pos;
        model.mtp_ready = true;
    } else {
        model.live_mtp_blocks.clear();
        model.mtp_pos = 0;
        model.mtp_ready = false;
    }

    model.live_kv_blocks.replaceWith(model.allocator, snap.attn_blocks) catch unreachable;
    model.pos = snap.pos;
    model.mtp_verify_pending = false;
    model.mtp_redraft_ready = false;
    model.gdn_state_buf_idx = 0;
    model.ple_prev_toks = snap.ple_prev_toks;
    model.logits_valid = false;
    model.poisoned = false;
    capabilities.cpuStoreFence();
}

pub fn restore(model: anytype, snap: *const AgxQwen4PrefixSnapshot) !void {
    return restoreImpl(model, snap, false);
}

test "Qwen4 AGX paged KV snapshot: 255/256/257 boundaries, lineage skip, fork & mtp_ready=false" {
    const alloc = std.testing.allocator;
    const FakeBuf = struct {
        data: []u8,
        pub fn hostSlice(self: *const @This()) ?[]u8 {
            return self.data;
        }
    };
    const FakeDev = struct { quarantined: bool = false };
    const FakeSl = struct { ple_conv_state: u64 = 0, gdn_sync: u64 = 9 * w.HC_DIM * 2, mtp_prev_tail: u64 = 9 * w.HC_DIM * 2 + 1024 };
    const FakeGdn = struct { conv_off: u64 = 0, state0_off: u64 = 0, state1_off: u64 = 0 };
    const FakeAttn = struct { k_off: u64 = 0, v_off: u64 = 0, ks_off: u64 = 0, vs_off: u64 = 0 };
    const FakeModel = struct {
        allocator: std.mem.Allocator,
        dev: FakeDev = .{},
        max_ctx: u32 = 1024,
        pos: u32 = 0,
        mtp_pos: u32 = 0,
        mtp_ready: bool = false,
        mtp_verify_pending: bool = false,
        mtp_redraft_ready: bool = false,
        gdn_state_buf_idx: u1 = 0,
        ple_prev_toks: [2]u32 = .{ 1, 2 },
        logits_valid: bool = false,
        poisoned: bool = false,
        sl: FakeSl = .{},
        scratch_buf: FakeBuf,
        gdn_cache_buf: FakeBuf,
        gdn_caches: [w.NUM_GDN_LAYERS]FakeGdn,
        attn_kv_buf: FakeBuf,
        attn_caches: [w.NUM_ATTN_LAYERS]FakeAttn,
        mtp: ?u8 = 1,
        mtp_kv_buf: ?FakeBuf,
        mtp_kv_cache: FakeAttn,
        live_kv_blocks: KvLineage = .{},
        live_mtp_blocks: KvLineage = .{},
    };

    const max_ctx: usize = 1024;
    const ctx_kv = max_ctx * w.ATTN_HD;
    const ctx_sc = max_ctx * 4;
    const layer_stride = w.ATTN_NKV * (2 * ctx_kv + 2 * ctx_sc);

    const sc_raw = try alloc.alloc(u8, 9 * w.HC_DIM * 2 + 1024 + w.HC_DIM * 2);
    defer alloc.free(sc_raw);
    @memset(sc_raw, 0x3A);
    const conv_one = 3 * w.GDN_CONV_DIM * 2;
    const state_one = @as(usize, w.GDN_NV) * w.GDN_DV * w.GDN_DK * 4;
    const gdn_raw = try alloc.alloc(u8, conv_one + state_one);
    defer alloc.free(gdn_raw);
    @memset(gdn_raw, 0x5B);
    const attn_raw = try alloc.alloc(u8, w.NUM_ATTN_LAYERS * layer_stride);
    defer alloc.free(attn_raw);
    @memset(attn_raw, 0);
    const mtp_raw = try alloc.alloc(u8, layer_stride);
    defer alloc.free(mtp_raw);
    @memset(mtp_raw, 0);

    var gdn_caches: [w.NUM_GDN_LAYERS]FakeGdn = undefined;
    for (&gdn_caches) |*gc| gc.* = .{ .conv_off = 0, .state0_off = conv_one, .state1_off = conv_one };
    var attn_caches: [w.NUM_ATTN_LAYERS]FakeAttn = undefined;
    for (&attn_caches, 0..) |*ac, ai| {
        const base = ai * layer_stride;
        ac.* = .{
            .k_off = base,
            .v_off = base + w.ATTN_NKV * ctx_kv,
            .ks_off = base + 2 * w.ATTN_NKV * ctx_kv,
            .vs_off = base + 2 * w.ATTN_NKV * ctx_kv + w.ATTN_NKV * ctx_sc,
        };
    }
    const mtp_ac = FakeAttn{
        .k_off = 0,
        .v_off = w.ATTN_NKV * ctx_kv,
        .ks_off = 2 * w.ATTN_NKV * ctx_kv,
        .vs_off = 2 * w.ATTN_NKV * ctx_kv + w.ATTN_NKV * ctx_sc,
    };

    var model = FakeModel{
        .allocator = alloc,
        .scratch_buf = .{ .data = sc_raw },
        .gdn_cache_buf = .{ .data = gdn_raw },
        .gdn_caches = gdn_caches,
        .attn_kv_buf = .{ .data = attn_raw },
        .attn_caches = attn_caches,
        .mtp_kv_buf = .{ .data = mtp_raw },
        .mtp_kv_cache = mtp_ac,
    };
    defer {
        model.live_kv_blocks.deinit(alloc);
        model.live_mtp_blocks.deinit(alloc);
    }

    const fillTok = struct {
        fn write(buf: []u8, ac: FakeAttn, tok: u32, tag: u8) void {
            for (0..w.ATTN_NKV) |h| {
                const ko = @as(usize, @intCast(ac.k_off)) + h * ctx_kv + @as(usize, tok) * w.ATTN_HD;
                const vo = @as(usize, @intCast(ac.v_off)) + h * ctx_kv + @as(usize, tok) * w.ATTN_HD;
                const kso = @as(usize, @intCast(ac.ks_off)) + h * ctx_sc + @as(usize, tok) * 4;
                const vso = @as(usize, @intCast(ac.vs_off)) + h * ctx_sc + @as(usize, tok) * 4;
                @memset(buf[ko..][0..w.ATTN_HD], tag ^ @as(u8, @truncate(h + 1)));
                @memset(buf[vo..][0..w.ATTN_HD], tag ^ @as(u8, @truncate(h + 0x20)));
                @memset(buf[kso..][0..4], tag ^ 0x40);
                @memset(buf[vso..][0..4], tag ^ 0x80);
            }
        }
    }.write;

    var toks: [520]u32 = undefined;
    for (0..520) |i| toks[i] = @intCast(i + 10);

    for (0..256) |t| {
        for (attn_caches) |ac| fillTok(attn_raw, ac, @intCast(t), @truncate(t));
    }
    for (0..255) |t| fillTok(mtp_raw, mtp_ac, @intCast(t), @truncate(t + 3));
    model.pos = 256;
    model.mtp_pos = 255;
    model.mtp_ready = true;

    var s256 = try capture(&model, alloc, toks[0..256], true);
    defer s256.deinit(alloc);
    try std.testing.expectEqual(@as(usize, 1), s256.attn_blocks.len);
    try std.testing.expectEqual(@as(usize, 0), s256.attn_tail.len);
    try std.testing.expectEqual(@as(usize, 0), s256.mtp_blocks.len);

    // Advance to 513 (shares block 0, adds block 1 + 1-tok tail; mtp_pos=512 -> 2 full blocks!)
    for (256..513) |t| {
        for (attn_caches) |ac| fillTok(attn_raw, ac, @intCast(t), @truncate(t));
    }
    for (255..512) |t| fillTok(mtp_raw, mtp_ac, @intCast(t), @truncate(t + 3));
    model.pos = 513;
    model.mtp_pos = 512;
    var s513 = try capture(&model, alloc, toks[0..513], true);
    defer s513.deinit(alloc);
    try std.testing.expectEqual(s256.attn_blocks[0].block_id, s513.attn_blocks[0].block_id);
    try std.testing.expectEqual(@as(usize, 2), s513.mtp_blocks.len);

    // Fork at 256 -> restore s256 (skips block 0), write different block 1, restore s513 & verify!
    try restoreImpl(&model, &s256, true);
    for (256..513) |t| {
        for (attn_caches) |ac| fillTok(attn_raw, ac, @intCast(t), @truncate(t ^ 0xAA));
    }
    try restoreImpl(&model, &s513, true);
    var chk: usize = 0;
    try std.testing.expect(verifyKvLayerRangeEq(attn_raw, s513.attn_blocks[1].data, attn_caches[0], 1024, 256, 256, &chk));

    // Restoring mtp_ready=false clears live_mtp_blocks
    var s_nomtp = try capture(&model, alloc, toks[0..513], false);
    defer s_nomtp.deinit(alloc);
    try restoreImpl(&model, &s_nomtp, true);
    try std.testing.expectEqual(@as(usize, 0), model.live_mtp_blocks.len());

    // OOM injection at every allocation index during MTP-enabled capture: zero double-free, zero leaks!
    model.live_kv_blocks.clear();
    model.live_mtp_blocks.clear();
    model.pos = 513;
    model.mtp_pos = 512;
    model.mtp_ready = true;
    for (0..18) |fail_idx| {
        var fa = std.testing.FailingAllocator.init(alloc, .{ .fail_index = fail_idx });
        const res = capture(&model, fa.allocator(), toks[0..513], true);
        if (res) |*ok| {
            var owned = ok.*;
            owned.deinit(fa.allocator());
            break;
        } else |err| {
            try std.testing.expectEqual(error.OutOfMemory, err);
            try std.testing.expectEqual(@as(usize, 0), model.live_kv_blocks.len());
            try std.testing.expectEqual(@as(usize, 0), model.live_mtp_blocks.len());
        }
    }

    // OOM injection on model.allocator (exercises KvBlock.create partial-fill cleanup!)
    const orig_model_alloc = model.allocator;
    defer model.allocator = orig_model_alloc;
    for (0..8) |fail_idx| {
        model.live_kv_blocks.clear();
        model.live_mtp_blocks.clear();
        var mfa = std.testing.FailingAllocator.init(alloc, .{ .fail_index = fail_idx });
        model.allocator = mfa.allocator();
        const res = capture(&model, alloc, toks[0..513], true);
        if (res) |*ok| {
            var owned = ok.*;
            owned.deinit(alloc);
            model.live_kv_blocks.deinit(mfa.allocator());
            model.live_mtp_blocks.deinit(mfa.allocator());
            break;
        } else |err| {
            try std.testing.expectEqual(error.OutOfMemory, err);
            model.live_kv_blocks.deinit(mfa.allocator());
            model.live_mtp_blocks.deinit(mfa.allocator());
        }
    }
    model.allocator = orig_model_alloc;

    // Distinct caller arena lifetime with empty live lineage (forces fresh KvBlock creation!):
    // snapshot freed + arena destroyed BEFORE model teardown!
    model.live_kv_blocks.clear();
    model.live_mtp_blocks.clear();
    {
        var arena = std.heap.ArenaAllocator.init(alloc);
        defer arena.deinit();
        var s_arena = try capture(&model, arena.allocator(), toks[0..513], true);
        s_arena.deinit(arena.allocator());
    }
    try std.testing.expectEqual(@as(usize, 2), model.live_kv_blocks.len());
    model.live_kv_blocks.deinit(alloc);
    model.live_kv_blocks.deinit(alloc); // Idempotent retry
    model.live_mtp_blocks.deinit(alloc);
    model.live_mtp_blocks.deinit(alloc);
}
