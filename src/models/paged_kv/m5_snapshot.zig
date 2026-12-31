//! Direct UMA `GEM_WRITEBACK` PrefixSnapshot capture & restore for Apple AGX Mistral 5 Nano.
//! Uses refcounted 256-token `KvBlock` pages (`kv_blocks.zig`) for zero-copy prefix sharing,
//! live-lineage skip on capture/restore, and parallel P-core copies on cross-session switches.

const std = @import("std");
const capabilities = @import("../../hal/capabilities.zig");
const mw = @import("m5_weights.zig");
const kv_blocks = @import("kv_blocks.zig");

pub const BLOCK_TOKENS = kv_blocks.BLOCK_TOKENS;
pub const KvBlock = kv_blocks.KvBlock;
pub const KvLineage = kv_blocks.KvLineage;

pub const MQA_TOK_BYTES_PER_LAYER: usize = mw.MQA_KV_DIM * 4 + mw.DSA_HD * 2;

pub const AgxPrefixSnapshot = struct {
    tokens: []u32,
    pos: u32,
    gdp_state: []u8,
    gdp_conv: []u8,
    mqa_blocks: []*KvBlock = &.{},
    mqa_tail: []u8 = &.{},
    mtp_blocks: []*KvBlock = &.{},
    mtp_tail: []u8 = &.{},
    mtp_h_tail: []u8 = &.{},
    mtp_pos: u32 = 0,
    mtp_ready: bool = false,

    pub fn deinit(self: *AgxPrefixSnapshot, allocator: std.mem.Allocator) void {
        if (self.tokens.len > 0) {
            std.crypto.secureZero(u32, self.tokens);
            allocator.free(self.tokens);
        }
        kv_blocks.releaseSlice(allocator, self.mqa_blocks);
        kv_blocks.releaseSlice(allocator, self.mtp_blocks);
        inline for (.{ "gdp_state", "gdp_conv", "mqa_tail", "mtp_tail", "mtp_h_tail" }) |f| {
            const sl = @field(self, f);
            if (sl.len > 0) {
                std.crypto.secureZero(u8, sl);
                allocator.free(sl);
            }
        }
        self.* = .{ .tokens = &.{}, .pos = 0, .gdp_state = &.{}, .gdp_conv = &.{} };
    }

    pub fn privateBytes(self: *const AgxPrefixSnapshot) usize {
        return self.tokens.len * @sizeOf(u32) +
            self.gdp_state.len +
            self.gdp_conv.len +
            self.mqa_tail.len +
            self.mtp_tail.len +
            self.mtp_h_tail.len;
    }

    pub fn byteSize(self: *const AgxPrefixSnapshot) usize {
        var total = self.privateBytes();
        for (self.mqa_blocks) |b| total += b.data.len;
        for (self.mtp_blocks) |b| total += b.data.len;
        return total;
    }

    pub fn visitKvBlocks(self: *const AgxPrefixSnapshot, ctx: anytype, comptime cb: fn (@TypeOf(ctx), u64, usize) void) void {
        for (self.mqa_blocks) |b| cb(ctx, b.block_id, b.data.len);
        for (self.mtp_blocks) |b| cb(ctx, b.block_id, b.data.len);
    }
};

const CopyDir = enum { capture, restore };

fn transferMqaCacheRange(
    comptime dir: CopyDir,
    kv_slab: []u8,
    packed_buf: if (dir == .capture) []u8 else []const u8,
    ac: *const mw.MqaCachePtrs,
    tok_start: u32,
    n_toks: u32,
    packed_off: *usize,
) void {
    const k_start: usize = @as(usize, tok_start) * mw.MQA_KV_DIM * 2;
    const k_b: usize = @as(usize, n_toks) * mw.MQA_KV_DIM * 2;
    const ki_start: usize = @as(usize, tok_start) * mw.DSA_HD * 2;
    const ki_b: usize = @as(usize, n_toks) * mw.DSA_HD * 2;
    const spans = .{
        .{ @as(usize, @intCast(ac.k_off)) + k_start, k_b },
        .{ @as(usize, @intCast(ac.v_off)) + k_start, k_b },
        .{ @as(usize, @intCast(ac.k_idx_off)) + ki_start, ki_b },
    };
    inline for (spans) |sp| {
        const raw = kv_slab[sp[0]..][0..sp[1]];
        const pkg = packed_buf[packed_off.*..][0..sp[1]];
        if (dir == .capture) @memcpy(pkg, raw) else @memcpy(raw, pkg);
        packed_off.* += sp[1];
    }
}

fn verifyMqaCacheRangeEq(
    kv_slab: []const u8,
    packed_buf: []const u8,
    ac: *const mw.MqaCachePtrs,
    tok_start: u32,
    n_toks: u32,
    packed_off: *usize,
) bool {
    const k_start: usize = @as(usize, tok_start) * mw.MQA_KV_DIM * 2;
    const k_b: usize = @as(usize, n_toks) * mw.MQA_KV_DIM * 2;
    const ki_start: usize = @as(usize, tok_start) * mw.DSA_HD * 2;
    const ki_b: usize = @as(usize, n_toks) * mw.DSA_HD * 2;
    const spans = .{
        .{ @as(usize, @intCast(ac.k_off)) + k_start, k_b },
        .{ @as(usize, @intCast(ac.v_off)) + k_start, k_b },
        .{ @as(usize, @intCast(ac.k_idx_off)) + ki_start, ki_b },
    };
    inline for (spans) |sp| {
        const raw = kv_slab[sp[0]..][0..sp[1]];
        const pkg = packed_buf[packed_off.*..][0..sp[1]];
        if (!std.mem.eql(u8, raw, pkg)) return false;
        packed_off.* += sp[1];
    }
    return true;
}

fn transferMqaLayersRange(
    comptime dir: CopyDir,
    kv_slab: []u8,
    packed_buf: if (dir == .capture) []u8 else []const u8,
    caches: []const mw.MqaCachePtrs,
    tok_start: u32,
    n_toks: u32,
) void {
    var off: usize = 0;
    for (caches) |*ac| transferMqaCacheRange(dir, kv_slab, packed_buf, ac, tok_start, n_toks, &off);
}

const MqaXfer = struct {
    slab: []u8,
    caches: []const mw.MqaCachePtrs,

    fn captureRange(self: MqaXfer, dst: []u8, tok_start: u32, n_toks: u32) void {
        transferMqaLayersRange(.capture, self.slab, dst, self.caches, tok_start, n_toks);
    }
    fn restoreRange(self: MqaXfer, src: []const u8, tok_start: u32, n_toks: u32) void {
        transferMqaLayersRange(.restore, self.slab, src, self.caches, tok_start, n_toks);
    }
    fn verifyRange(self: MqaXfer, src: []const u8, tok_start: u32, n_toks: u32) bool {
        var off: usize = 0;
        for (self.caches) |*ac| {
            if (!verifyMqaCacheRangeEq(self.slab, src, ac, tok_start, n_toks, &off)) return false;
        }
        return true;
    }
};

pub fn captureAgxPrefixSnapshot(model: anytype, allocator: std.mem.Allocator, prefix_tokens: []const u32, observe_mtp: bool) !AgxPrefixSnapshot {
    if (model.isDeviceFaulted()) return error.DeviceFaulted;
    if (model.poisoned) return error.ModelPoisoned;
    if (model.mtp_pending_mode != .none) return error.MtpVerifyPending;
    if (prefix_tokens.len != model.pos) return error.SnapshotLengthMismatch;
    capabilities.cpuLoadFence();

    const n_full: usize = @intCast(model.pos / BLOCK_TOKENS);
    const save_mtp = observe_mtp and model.mtp != null and model.mtp_ready and model.pos > 0 and model.mtp_pos + 1 == model.pos;
    const mtp_full: usize = if (save_mtp) @intCast(model.mtp_pos / BLOCK_TOKENS) else 0;

    // Reserve live lineage metadata up front so final publication is infallible.
    try model.live_kv_blocks.reserve(model.allocator, n_full);
    if (save_mtp) try model.live_mtp_blocks.reserve(model.allocator, mtp_full);

    // Single ownership via `out` + single `errdefer out.deinit(allocator)` eliminates any OOM double-free.
    var out = AgxPrefixSnapshot{
        .tokens = &.{},
        .pos = model.pos,
        .gdp_state = &.{},
        .gdp_conv = &.{},
    };
    errdefer out.deinit(allocator);

    out.tokens = try allocator.dupe(u32, prefix_tokens);

    const gdp_s_len: usize = @intCast(model.gdp_state_bytes);
    const gdp_c_len: usize = @intCast(model.gdp_conv_bytes);
    out.gdp_state = try allocator.alloc(u8, gdp_s_len);
    out.gdp_conv = try allocator.alloc(u8, gdp_c_len);

    const bank = model.gdp_bank_idx;
    @memcpy(out.gdp_state, model.gdp_state_banks[bank].hostSlice().?[0..gdp_s_len]);
    @memcpy(out.gdp_conv, model.gdp_conv_banks[bank].hostSlice().?[0..gdp_c_len]);

    // Shared `KvBlock`s use `model.allocator` so `live_*_blocks` can never outlive its allocator.
    const mqa_paged = try kv_blocks.capturePagedBlocks(
        allocator,
        model.allocator,
        model.num_mqa * MQA_TOK_BYTES_PER_LAYER,
        model.pos,
        &model.live_kv_blocks,
        MqaXfer{ .slab = model.mqa_kv_slab.hostSlice().?, .caches = model.mqa_caches[0..model.num_mqa] },
        MqaXfer.captureRange,
    );
    out.mqa_blocks = mqa_paged.blocks;
    out.mqa_tail = mqa_paged.tail;

    if (save_mtp) {
        const m = &model.mtp.?;
        const mpos = model.mtp_pos;
        const single_cache = [_]mw.MqaCachePtrs{m.kv_cache};
        const mtp_paged = try kv_blocks.capturePagedBlocks(
            allocator,
            model.allocator,
            MQA_TOK_BYTES_PER_LAYER,
            mpos,
            &model.live_mtp_blocks,
            MqaXfer{ .slab = m.kv_slab.hostSlice().?, .caches = &single_cache },
            MqaXfer.captureRange,
        );
        out.mtp_blocks = mtp_paged.blocks;
        out.mtp_tail = mtp_paged.tail;
        out.mtp_h_tail = try allocator.dupe(u8, model.scratch_buf.hostSlice().?[@intCast(model.sl.mtp_h_tail)..][0 .. mw.DIM * 2]);
        out.mtp_pos = mpos;
        out.mtp_ready = true;
    }

    // Publish captured blocks into live lineage LAST (atomic on error, capacity already reserved).
    model.live_kv_blocks.replaceWith(model.allocator, out.mqa_blocks) catch unreachable;
    if (save_mtp) {
        model.live_mtp_blocks.replaceWith(model.allocator, out.mtp_blocks) catch unreachable;
    }
    return out;
}

fn validateAgxSnapshot(model: anytype, snap: *const AgxPrefixSnapshot) !void {
    if (snap.pos > model.max_ctx) return error.ContextOverflow;
    if (snap.tokens.len != snap.pos) return error.InvalidSnapshot;
    const gdp_s_len: usize = @intCast(model.gdp_state_bytes);
    const gdp_c_len: usize = @intCast(model.gdp_conv_bytes);
    if (snap.gdp_state.len != gdp_s_len or snap.gdp_conv.len != gdp_c_len) return error.InvalidSnapshot;

    const exp_full: usize = @intCast(snap.pos / BLOCK_TOKENS);
    const rem: u32 = snap.pos % BLOCK_TOKENS;
    const exp_blk_bytes: usize = model.num_mqa * @as(usize, BLOCK_TOKENS) * MQA_TOK_BYTES_PER_LAYER;
    const exp_tail_bytes: usize = model.num_mqa * @as(usize, rem) * MQA_TOK_BYTES_PER_LAYER;
    if (snap.mqa_blocks.len != exp_full or snap.mqa_tail.len != exp_tail_bytes) return error.InvalidSnapshot;
    for (snap.mqa_blocks) |b| if (b.data.len != exp_blk_bytes) return error.InvalidSnapshot;

    if (snap.mtp_ready) {
        if (snap.pos == 0 or snap.mtp_pos + 1 != snap.pos or snap.mtp_h_tail.len != mw.DIM * 2) return error.InvalidSnapshot;
        const exp_mtp_full: usize = @intCast(snap.mtp_pos / BLOCK_TOKENS);
        const mtp_rem: u32 = snap.mtp_pos % BLOCK_TOKENS;
        const exp_mtp_blk: usize = @as(usize, BLOCK_TOKENS) * MQA_TOK_BYTES_PER_LAYER;
        const exp_mtp_tail: usize = @as(usize, mtp_rem) * MQA_TOK_BYTES_PER_LAYER;
        if (snap.mtp_blocks.len != exp_mtp_full or snap.mtp_tail.len != exp_mtp_tail) return error.InvalidSnapshot;
        for (snap.mtp_blocks) |b| if (b.data.len != exp_mtp_blk) return error.InvalidSnapshot;
    }
}

pub fn restoreAgxPrefixSnapshotImpl(model: anytype, snap: *const AgxPrefixSnapshot, verify_skipped: bool) !void {
    if (model.isDeviceFaulted()) return error.DeviceFaulted;
    try validateAgxSnapshot(model, snap);

    // If live state was already poisoned before restore began, do not trust any resident blocks.
    if (model.poisoned) {
        model.live_kv_blocks.clear();
        model.live_mtp_blocks.clear();
    }

    // Reserve live lineage capacities BEFORE mutating live UMA slabs.
    try model.live_kv_blocks.reserve(model.allocator, snap.mqa_blocks.len);
    const restore_mtp = snap.mtp_ready and model.mtp != null;
    if (restore_mtp) try model.live_mtp_blocks.reserve(model.allocator, snap.mtp_blocks.len);

    const gdp_s_len: usize = @intCast(model.gdp_state_bytes);
    const gdp_c_len: usize = @intCast(model.gdp_conv_bytes);

    model.poisoned = true;
    model.gdp_bank_idx = 0;
    @memcpy(model.gdp_state_banks[0].hostSlice().?[0..gdp_s_len], snap.gdp_state);
    @memcpy(model.gdp_conv_banks[0].hostSlice().?[0..gdp_c_len], snap.gdp_conv);

    try kv_blocks.restorePagedBlocks(
        model.num_mqa * MQA_TOK_BYTES_PER_LAYER,
        snap.mqa_blocks,
        snap.mqa_tail,
        snap.pos % BLOCK_TOKENS,
        &model.live_kv_blocks,
        verify_skipped,
        MqaXfer{ .slab = model.mqa_kv_slab.hostSlice().?, .caches = model.mqa_caches[0..model.num_mqa] },
        MqaXfer.restoreRange,
        MqaXfer.verifyRange,
    );

    if (restore_mtp) {
        const m = &model.mtp.?;
        const single_cache = [_]mw.MqaCachePtrs{m.kv_cache};
        try kv_blocks.restorePagedBlocks(
            MQA_TOK_BYTES_PER_LAYER,
            snap.mtp_blocks,
            snap.mtp_tail,
            snap.mtp_pos % BLOCK_TOKENS,
            &model.live_mtp_blocks,
            verify_skipped,
            MqaXfer{ .slab = m.kv_slab.hostSlice().?, .caches = &single_cache },
            MqaXfer.restoreRange,
            MqaXfer.verifyRange,
        );
        @memcpy(model.scratch_buf.hostSlice().?[@intCast(model.sl.mtp_h_tail)..][0 .. mw.DIM * 2], snap.mtp_h_tail);
        model.live_mtp_blocks.replaceWith(model.allocator, snap.mtp_blocks) catch unreachable;
        model.mtp_pos = snap.mtp_pos;
        model.mtp_ready = true;
    } else {
        model.live_mtp_blocks.clear();
        model.mtp_pos = 0;
        model.mtp_ready = false;
    }

    capabilities.cpuStoreFence();
    model.live_kv_blocks.replaceWith(model.allocator, snap.mqa_blocks) catch unreachable;
    model.pos = snap.pos;
    model.mtp_pending_mode = .none;
    model.valid_logit_slots = 0;
    model.mtp_redraft_ready = false;
    model.mtp_expect_tok = null;
    model.poisoned = false;
}

pub fn restoreAgxPrefixSnapshot(model: anytype, snap: *const AgxPrefixSnapshot) !void {
    return restoreAgxPrefixSnapshotImpl(model, snap, false);
}

test "Mistral5 AGX paged KV snapshot: 255/256/257 boundaries, lineage skip, fork & self-restore" {
    const alloc = std.testing.allocator;
    const FakeBuf = struct {
        data: []u8,
        pub fn hostSlice(self: *const @This()) ?[]u8 {
            return self.data;
        }
    };
    const FakeMtp = struct {
        kv_slab: FakeBuf,
        kv_cache: mw.MqaCachePtrs,
    };
    const FakeSl = struct { mtp_h_tail: u64 = 0 };
    const FakeModel = struct {
        allocator: std.mem.Allocator,
        max_ctx: u32 = 1024,
        pos: u32 = 0,
        mtp_pos: u32 = 0,
        mtp_ready: bool = false,
        mtp_pending_mode: enum { none, s2, s4 } = .none,
        valid_logit_slots: u32 = 0,
        mtp_redraft_ready: bool = false,
        mtp_expect_tok: ?u32 = null,
        poisoned: bool = false,
        gdp_bank_idx: u2 = 0,
        gdp_state_bytes: u64 = 64,
        gdp_conv_bytes: u64 = 32,
        gdp_state_banks: [4]FakeBuf,
        gdp_conv_banks: [4]FakeBuf,
        num_mqa: usize = 1,
        mqa_caches: [1]mw.MqaCachePtrs,
        mqa_kv_slab: FakeBuf,
        mtp: ?FakeMtp,
        scratch_buf: FakeBuf,
        sl: FakeSl = .{},
        live_kv_blocks: KvLineage = .{},
        live_mtp_blocks: KvLineage = .{},
        pub fn isDeviceFaulted(_: *const @This()) bool {
            return false;
        }
    };

    const max_ctx: usize = 1024;
    const k_span = max_ctx * mw.MQA_KV_DIM * 2;
    const ki_span = max_ctx * mw.DSA_HD * 2;
    const slab_bytes = 2 * k_span + ki_span;
    const mqa_raw = try alloc.alloc(u8, slab_bytes);
    defer alloc.free(mqa_raw);
    const mtp_raw = try alloc.alloc(u8, slab_bytes);
    defer alloc.free(mtp_raw);
    const sc_raw = try alloc.alloc(u8, mw.DIM * 2);
    defer alloc.free(sc_raw);
    var gdp_s_arr: [4][]u8 = undefined;
    var gdp_c_arr: [4][]u8 = undefined;
    for (0..4) |i| {
        gdp_s_arr[i] = try alloc.alloc(u8, 64);
        gdp_c_arr[i] = try alloc.alloc(u8, 32);
    }
    defer for (0..4) |i| {
        alloc.free(gdp_s_arr[i]);
        alloc.free(gdp_c_arr[i]);
    };

    const ac = mw.MqaCachePtrs{ .k_off = 0, .v_off = k_span, .k_idx_off = 2 * k_span };
    var model = FakeModel{
        .allocator = alloc,
        .gdp_state_banks = .{ .{ .data = gdp_s_arr[0] }, .{ .data = gdp_s_arr[1] }, .{ .data = gdp_s_arr[2] }, .{ .data = gdp_s_arr[3] } },
        .gdp_conv_banks = .{ .{ .data = gdp_c_arr[0] }, .{ .data = gdp_c_arr[1] }, .{ .data = gdp_c_arr[2] }, .{ .data = gdp_c_arr[3] } },
        .mqa_caches = .{ac},
        .mqa_kv_slab = .{ .data = mqa_raw },
        .mtp = .{ .kv_slab = .{ .data = mtp_raw }, .kv_cache = ac },
        .scratch_buf = .{ .data = sc_raw },
    };
    defer {
        model.live_kv_blocks.deinit(alloc);
        model.live_mtp_blocks.deinit(alloc);
    }

    const fillTok = struct {
        fn write(buf: []u8, cache: mw.MqaCachePtrs, tok: u32, tag: u8) void {
            const ks = @as(usize, @intCast(cache.k_off)) + @as(usize, tok) * mw.MQA_KV_DIM * 2;
            const vs = @as(usize, @intCast(cache.v_off)) + @as(usize, tok) * mw.MQA_KV_DIM * 2;
            const is = @as(usize, @intCast(cache.k_idx_off)) + @as(usize, tok) * mw.DSA_HD * 2;
            @memset(buf[ks .. ks + mw.MQA_KV_DIM * 2], tag ^ 0x11);
            @memset(buf[vs .. vs + mw.MQA_KV_DIM * 2], tag ^ 0x22);
            @memset(buf[is .. is + mw.DSA_HD * 2], tag ^ 0x33);
        }
    }.write;

    var toks: [600]u32 = undefined;
    for (0..600) |i| toks[i] = @intCast(i + 1);

    // 1. Capture at pos=255 (0 full blocks, 255 tail; mtp_pos=254)
    for (0..255) |t| fillTok(mqa_raw, ac, @intCast(t), @truncate(t));
    for (0..254) |t| fillTok(mtp_raw, ac, @intCast(t), @truncate(t + 7));
    @memset(gdp_s_arr[0], 0xA1);
    @memset(gdp_c_arr[0], 0xB1);
    @memset(sc_raw, 0xC1);
    model.pos = 255;
    model.mtp_pos = 254;
    model.mtp_ready = true;
    var s255 = try captureAgxPrefixSnapshot(&model, alloc, toks[0..255], true);
    defer s255.deinit(alloc);
    try std.testing.expectEqual(@as(usize, 0), s255.mqa_blocks.len);
    try std.testing.expectEqual(@as(usize, 0), s255.mtp_blocks.len);

    // 2. Grow to pos=256 (1 full MQA block, 0 full MTP block since mtp_pos=255!)
    fillTok(mqa_raw, ac, 255, @truncate(255));
    fillTok(mtp_raw, ac, 254, @truncate(254 + 7));
    model.pos = 256;
    model.mtp_pos = 255;
    var s256 = try captureAgxPrefixSnapshot(&model, alloc, toks[0..256], true);
    defer s256.deinit(alloc);
    try std.testing.expectEqual(@as(usize, 1), s256.mqa_blocks.len);
    try std.testing.expectEqual(@as(usize, 0), s256.mqa_tail.len);
    try std.testing.expectEqual(@as(usize, 0), s256.mtp_blocks.len);

    // 3. Grow to pos=513 (2 full MQA blocks, shares block 0 with s256! 2 full MTP blocks since mtp_pos=512!)
    for (256..513) |t| fillTok(mqa_raw, ac, @intCast(t), @truncate(t));
    for (255..512) |t| fillTok(mtp_raw, ac, @intCast(t), @truncate(t + 7));
    @memset(gdp_s_arr[0], 0xA2);
    @memset(sc_raw, 0xC2);
    model.pos = 513;
    model.mtp_pos = 512;
    var s513 = try captureAgxPrefixSnapshot(&model, alloc, toks[0..513], true);
    defer s513.deinit(alloc);
    try std.testing.expectEqual(@as(usize, 2), s513.mqa_blocks.len);
    try std.testing.expectEqual(s256.mqa_blocks[0].block_id, s513.mqa_blocks[0].block_id);
    try std.testing.expectEqual(@as(u32, 3), s256.mqa_blocks[0].refcnt); // s256 + s513 + live
    try std.testing.expectEqual(@as(usize, 2), s513.mtp_blocks.len);

    // 4. Self-restore s513 with skipped-block byte verification
    try restoreAgxPrefixSnapshotImpl(&model, &s513, true);
    try std.testing.expectEqual(@as(u32, 513), model.pos);
    try std.testing.expectEqual(@as(u32, 512), model.mtp_pos);

    // 5. Restore s256 (shares block 0 -> skipped & verified!), then fork tokens 256..513 with different bytes!
    try restoreAgxPrefixSnapshotImpl(&model, &s256, true);
    try std.testing.expectEqual(@as(usize, 1), model.live_kv_blocks.len());
    try std.testing.expectEqual(@as(usize, 0), model.live_mtp_blocks.len());
    for (256..513) |t| fillTok(mqa_raw, ac, @intCast(t), @truncate(t ^ 0xFF));
    for (255..512) |t| fillTok(mtp_raw, ac, @intCast(t), @truncate(t ^ 0xEE));
    model.pos = 513;
    model.mtp_pos = 512;
    var s513_fork = try captureAgxPrefixSnapshot(&model, alloc, toks[0..513], true);
    defer s513_fork.deinit(alloc);
    try std.testing.expectEqual(s256.mqa_blocks[0].block_id, s513_fork.mqa_blocks[0].block_id);
    try std.testing.expect(s513.mqa_blocks[1].block_id != s513_fork.mqa_blocks[1].block_id);

    // 6. Switch back to original s513: block 0 skipped & verified, block 1 + tail overwritten cleanly!
    try restoreAgxPrefixSnapshotImpl(&model, &s513, true);
    var chk_off: usize = 0;
    try std.testing.expect(verifyMqaCacheRangeEq(mqa_raw, s513.mqa_blocks[1].data, &ac, 256, 256, &chk_off));
    chk_off = 0;
    try std.testing.expect(verifyMqaCacheRangeEq(mqa_raw, s513.mqa_tail, &ac, 512, 1, &chk_off));

    // 7. Restoring a snapshot with mtp_ready=false clears live_mtp_blocks!
    var s_nomtp = try captureAgxPrefixSnapshot(&model, alloc, toks[0..513], false);
    defer s_nomtp.deinit(alloc);
    try std.testing.expect(!s_nomtp.mtp_ready);
    try restoreAgxPrefixSnapshotImpl(&model, &s_nomtp, true);
    try std.testing.expectEqual(@as(usize, 0), model.live_mtp_blocks.len());

    // 8. OOM injection at every allocation index during MTP-enabled capture: zero double-free, zero leaks!
    model.live_kv_blocks.clear();
    model.live_mtp_blocks.clear();
    model.pos = 513;
    model.mtp_pos = 512;
    model.mtp_ready = true;
    for (0..16) |fail_idx| {
        var fa = std.testing.FailingAllocator.init(alloc, .{ .fail_index = fail_idx });
        const res = captureAgxPrefixSnapshot(&model, fa.allocator(), toks[0..513], true);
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

    // 8b. OOM injection on model.allocator (exercises KvBlock.create partial-fill cleanup!)
    const orig_model_alloc = model.allocator;
    defer model.allocator = orig_model_alloc;
    for (0..8) |fail_idx| {
        model.live_kv_blocks.clear();
        model.live_mtp_blocks.clear();
        var mfa = std.testing.FailingAllocator.init(alloc, .{ .fail_index = fail_idx });
        model.allocator = mfa.allocator();
        const res = captureAgxPrefixSnapshot(&model, alloc, toks[0..513], true);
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

    // 9. Distinct caller arena lifetime with empty live lineage (forces fresh KvBlock creation!):
    //    snapshot freed + arena destroyed BEFORE model teardown!
    model.live_kv_blocks.clear();
    model.live_mtp_blocks.clear();
    {
        var arena = std.heap.ArenaAllocator.init(alloc);
        defer arena.deinit();
        var s_arena = try captureAgxPrefixSnapshot(&model, arena.allocator(), toks[0..513], true);
        s_arena.deinit(arena.allocator());
    }
    try std.testing.expectEqual(@as(usize, 2), model.live_kv_blocks.len());
    model.live_kv_blocks.deinit(alloc);
    model.live_kv_blocks.deinit(alloc); // Idempotent retry
    model.live_mtp_blocks.deinit(alloc);
    model.live_mtp_blocks.deinit(alloc);
}
