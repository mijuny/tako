//! Shared Refcounted Paged KV Blocks, Live-Lineage Tracking, and Parallel P-Core Copy
//! for Apple AGX Prefix Snapshots (`m5_snapshot.zig` & `qwen4_snapshot.zig`).
//!
//! Design invariants:
//!   - Full blocks cover exactly `BLOCK_TOKENS = 256` contiguous token rows across all
//!     KV layers/planes of one cache slab (trunk KV or MTP KV), and are strictly immutable
//!     once captured. Partial tails (`pos % BLOCK_TOKENS`) live unshared per snapshot.
//!   - `KvBlock.refcnt` is owned exclusively by the request/model thread (workers only read
//!     or write disjoint byte spans and are joined before publication or cleanup).
//!   - Every block holds its owning long-lived allocator (`model`/`PrefixCache` allocator,
//!     never a per-request arena) and `std.crypto.secureZero`s its payload when `refcnt == 0`.
//!   - `KvLineage` tracks the full blocks currently resident in a live UMA KV slab:
//!       * Before any GPU KV write at token `p`, callers cap `live.truncateTo(p)` so no
//!         shared block can ever alias overwritten rows.
//!       * After `PrefixCache` evictions or rejected saves, `live.pruneUnshared()` drops
//!         any suffix starting at the first block with `refcnt <= 1` so uncached blocks
//!         never remain pinned outside `PrefixCache`'s memory budget.

const std = @import("std");
const capabilities = @import("../../hal/capabilities.zig");
const futex_pool = @import("../../kernels/cpu/futex_pool.zig");

pub const BLOCK_TOKENS: u32 = 256;
pub const PARALLEL_MIN_BYTES: usize = 16 * 1024 * 1024;
pub const PARALLEL_MIN_BLOCKS: usize = 4;
pub const MAX_COPY_THREADS: usize = 8;

var next_block_id: std.atomic.Value(u64) = .init(1);

pub const KvBlock = struct {
    refcnt: u32 = 1,
    block_id: u64,
    allocator: std.mem.Allocator,
    data: []u8,

    pub fn create(allocator: std.mem.Allocator, byte_len: usize) !*KvBlock {
        const blk = try allocator.create(KvBlock);
        errdefer allocator.destroy(blk);
        const data = try allocator.alloc(u8, byte_len);
        const id = next_block_id.fetchAdd(1, .monotonic);
        blk.* = .{
            .refcnt = 1,
            .block_id = if (id == 0) next_block_id.fetchAdd(1, .monotonic) else id,
            .allocator = allocator,
            .data = data,
        };
        return blk;
    }

    pub fn retain(self: *KvBlock) void {
        std.debug.assert(self.refcnt > 0);
        self.refcnt += 1;
    }

    pub fn release(self: *KvBlock) void {
        std.debug.assert(self.refcnt > 0);
        self.refcnt -= 1;
        if (self.refcnt == 0) {
            const alloc = self.allocator;
            if (self.data.len > 0) {
                std.crypto.secureZero(u8, self.data);
                alloc.free(self.data);
            }
            alloc.destroy(self);
        }
    }
};

pub fn releaseSlice(allocator: std.mem.Allocator, blocks: []*KvBlock) void {
    for (blocks) |b| b.release();
    if (blocks.len > 0) allocator.free(blocks);
}

pub const KvLineage = struct {
    blocks: std.ArrayListUnmanaged(*KvBlock) = .empty,

    pub fn len(self: *const KvLineage) usize {
        return self.blocks.items.len;
    }

    /// Cap resident lineage to `floor(first_overwritten_tok / BLOCK_TOKENS)` full blocks.
    pub fn truncateTo(self: *KvLineage, first_overwritten_tok: u32) void {
        const keep: usize = @min(self.blocks.items.len, @as(usize, first_overwritten_tok / BLOCK_TOKENS));
        if (keep == self.blocks.items.len) return;
        for (self.blocks.items[keep..]) |b| b.release();
        self.blocks.items.len = keep;
    }

    /// Truncate at `keep_blocks` (used before restore writes diverged blocks or a partial tail).
    pub fn truncateBlocks(self: *KvLineage, keep_blocks: usize) void {
        const keep = @min(self.blocks.items.len, keep_blocks);
        if (keep == self.blocks.items.len) return;
        for (self.blocks.items[keep..]) |b| b.release();
        self.blocks.items.len = keep;
    }

    /// Drop any blocks from the first live-only block (`refcnt <= 1`) onward so evicted or
    /// rejected snapshots never stay pinned in host RAM outside `PrefixCache`'s byte budget.
    pub fn pruneUnshared(self: *KvLineage) void {
        var keep: usize = 0;
        while (keep < self.blocks.items.len and self.blocks.items[keep].refcnt > 1) : (keep += 1) {}
        if (keep < self.blocks.items.len) self.truncateBlocks(keep);
    }

    pub fn clear(self: *KvLineage) void {
        for (self.blocks.items) |b| b.release();
        self.blocks.items.len = 0;
    }

    pub fn deinit(self: *KvLineage, allocator: std.mem.Allocator) void {
        self.clear();
        self.blocks.deinit(allocator);
        self.blocks = .empty;
    }

    /// Count leading blocks whose `block_id` matches `snap_blocks`.
    pub fn commonPrefixLen(self: *const KvLineage, snap_blocks: []const *KvBlock) usize {
        const n = @min(self.blocks.items.len, snap_blocks.len);
        var k: usize = 0;
        while (k < n and self.blocks.items[k].block_id == snap_blocks[k].block_id) : (k += 1) {}
        return k;
    }

    pub fn reserve(self: *KvLineage, allocator: std.mem.Allocator, cap: usize) !void {
        try self.blocks.ensureTotalCapacity(allocator, cap);
    }

    /// Replace resident blocks with `new_blocks` (retain-before-release, safe on self-restore).
    /// Caller must have called `reserve(allocator, new_blocks.len)` beforehand if infallible
    /// publication is required.
    pub fn replaceWith(self: *KvLineage, allocator: std.mem.Allocator, new_blocks: []const *KvBlock) !void {
        try self.blocks.ensureTotalCapacity(allocator, new_blocks.len);
        for (new_blocks) |b| b.retain();
        for (self.blocks.items) |b| b.release();
        self.blocks.items.len = new_blocks.len;
        @memcpy(self.blocks.items, new_blocks);
    }
};

/// Execute `workerFn(ctx, start_idx, end_idx)` over `[begin_idx .. end_idx)` in parallel
/// across up to `MAX_COPY_THREADS` P-cores when the transfer is large enough to amortize
/// thread spawn overhead; falls back cleanly to serial execution on small transfers or if
/// thread spawning fails.
/// When `fence_stores` is true (restoring into a live UMA slab), every worker emits a
/// per-core `cpuStoreFence()` before returning, followed by a final fence on the caller thread.
pub fn copyBlocksParallel(
    ctx: anytype,
    begin_idx: usize,
    end_idx: usize,
    bytes_per_block: usize,
    comptime fence_stores: bool,
    comptime workerFn: fn (@TypeOf(ctx), usize, usize) void,
) void {
    if (begin_idx >= end_idx) return;
    const count = end_idx - begin_idx;
    const total_bytes = count * bytes_per_block;

    if (count < PARALLEL_MIN_BLOCKS or total_bytes < PARALLEL_MIN_BYTES) {
        workerFn(ctx, begin_idx, end_idx);
        if (fence_stores) capabilities.cpuStoreFence();
        return;
    }

    // Respect the process's inherited CPU affinity mask (`taskset`) while prioritizing P-cores.
    const topo = futex_pool.detectTopologyPlan();
    const avail_cores: usize = if (topo.pcore_count > 0) topo.pcore_count else @max(@as(usize, 1), topo.avail_cpus);
    const desired = @min(MAX_COPY_THREADS, @min(count, avail_cores));
    if (desired <= 1) {
        workerFn(ctx, begin_idx, end_idx);
        if (fence_stores) capabilities.cpuStoreFence();
        return;
    }

    const CtxT = @TypeOf(ctx);
    const WorkerArg = struct {
        c: CtxT,
        lo: usize,
        hi: usize,
        pin_cpu: ?u16,
    };
    const Runner = struct {
        fn entry(arg: WorkerArg) void {
            if (arg.pin_cpu) |cpu| futex_pool.pinCurrentThreadToCpu(cpu);
            workerFn(arg.c, arg.lo, arg.hi);
            if (fence_stores) capabilities.cpuStoreFence();
        }
    };

    var threads: [MAX_COPY_THREADS - 1]?std.Thread = .{null} ** (MAX_COPY_THREADS - 1);
    const chunk = (count + desired - 1) / desired;
    const main_hi = @min(end_idx, begin_idx + chunk);

    const pin_pool_len: usize = if (topo.pcore_count > 0) @min(topo.pcore_count, topo.count) else topo.count;
    var spawned_end: usize = main_hi;
    var t_idx: usize = 0;
    while (spawned_end < end_idx and t_idx < threads.len) : (t_idx += 1) {
        const lo = spawned_end;
        const hi = @min(end_idx, lo + chunk);
        const pin_cpu: ?u16 = if (pin_pool_len > 1) topo.cpus[(t_idx + 1) % pin_pool_len] else null;
        if (std.Thread.spawn(.{}, Runner.entry, .{WorkerArg{ .c = ctx, .lo = lo, .hi = hi, .pin_cpu = pin_cpu }})) |thr| {
            threads[t_idx] = thr;
            spawned_end = hi;
        } else |_| {
            // Clean serial fallback for remaining blocks on spawn failure.
            break;
        }
    }

    workerFn(ctx, begin_idx, main_hi);
    if (spawned_end < end_idx) {
        workerFn(ctx, spawned_end, end_idx);
    }
    for (threads) |t_opt| {
        if (t_opt) |thr| thr.join();
    }
    if (fence_stores) capabilities.cpuStoreFence();
}

pub const PagedSlab = struct {
    blocks: []*KvBlock,
    tail: []u8,
};

/// Capture `n_toks` from a live UMA KV slab into refcounted 256-token `KvBlock`s (reusing
/// matching `live` prefix blocks) plus a private partial tail, copying new full blocks in parallel.
pub fn capturePagedBlocks(
    slice_allocator: std.mem.Allocator,
    block_allocator: std.mem.Allocator,
    bytes_per_tok: usize,
    n_toks: u32,
    live: *const KvLineage,
    xfer_ctx: anytype,
    comptime captureRange: fn (@TypeOf(xfer_ctx), []u8, u32, u32) void,
) !PagedSlab {
    const n_full: usize = @intCast(n_toks / BLOCK_TOKENS);
    const rem: u32 = n_toks % BLOCK_TOKENS;
    const blk_bytes: usize = @as(usize, BLOCK_TOKENS) * bytes_per_tok;
    const tail_bytes: usize = @as(usize, rem) * bytes_per_tok;

    var blocks: []*KvBlock = &.{};
    var filled: usize = 0;
    errdefer {
        for (blocks[0..filled]) |b| b.release();
        if (blocks.len > 0) slice_allocator.free(blocks);
    }

    if (n_full > 0) {
        blocks = try slice_allocator.alloc(*KvBlock, n_full);
        const k_reuse = @min(live.len(), n_full);
        for (0..k_reuse) |bi| {
            const b = live.blocks.items[bi];
            b.retain();
            blocks[bi] = b;
            filled = bi + 1;
        }
        for (k_reuse..n_full) |bi| {
            blocks[bi] = try KvBlock.create(block_allocator, blk_bytes);
            filled = bi + 1;
        }
        if (k_reuse < n_full) {
            const Ctx = struct { xfer: @TypeOf(xfer_ctx), blocks: []*KvBlock };
            copyBlocksParallel(
                Ctx{ .xfer = xfer_ctx, .blocks = blocks },
                k_reuse,
                n_full,
                blk_bytes,
                false,
                struct {
                    fn run(c: Ctx, lo: usize, hi: usize) void {
                        for (lo..hi) |bi| {
                            captureRange(c.xfer, c.blocks[bi].data, @as(u32, @intCast(bi)) * BLOCK_TOKENS, BLOCK_TOKENS);
                        }
                    }
                }.run,
            );
        }
    }

    const tail = if (tail_bytes > 0) try slice_allocator.alloc(u8, tail_bytes) else @as([]u8, &.{});
    errdefer if (tail.len > 0) {
        std.crypto.secureZero(u8, tail);
        slice_allocator.free(tail);
    };
    if (rem > 0) {
        captureRange(xfer_ctx, tail, @as(u32, @intCast(n_full)) * BLOCK_TOKENS, rem);
    }
    return .{ .blocks = blocks, .tail = tail };
}

/// Restore paged `KvBlock`s + partial tail into a live UMA KV slab, skipping leading blocks
/// already resident in `live` (with optional byte-equality verification for tests).
pub fn restorePagedBlocks(
    bytes_per_tok: usize,
    blocks: []const *KvBlock,
    tail: []const u8,
    rem: u32,
    live: *KvLineage,
    verify_skipped: bool,
    xfer_ctx: anytype,
    comptime restoreRange: fn (@TypeOf(xfer_ctx), []const u8, u32, u32) void,
    comptime verifyRange: fn (@TypeOf(xfer_ctx), []const u8, u32, u32) bool,
) !void {
    const k_match = live.commonPrefixLen(blocks);
    if (verify_skipped) {
        for (0..k_match) |bi| {
            if (!verifyRange(xfer_ctx, blocks[bi].data, @as(u32, @intCast(bi)) * BLOCK_TOKENS, BLOCK_TOKENS)) {
                return error.SkippedBlockMismatch;
            }
        }
    }
    // Truncate BEFORE writing diverged blocks or partial tail so no stale full block survives.
    live.truncateBlocks(k_match);

    const blk_bytes: usize = @as(usize, BLOCK_TOKENS) * bytes_per_tok;
    if (k_match < blocks.len) {
        const Ctx = struct { xfer: @TypeOf(xfer_ctx), blocks: []const *KvBlock };
        copyBlocksParallel(
            Ctx{ .xfer = xfer_ctx, .blocks = blocks },
            k_match,
            blocks.len,
            blk_bytes,
            true,
            struct {
                fn run(c: Ctx, lo: usize, hi: usize) void {
                    for (lo..hi) |bi| {
                        restoreRange(c.xfer, c.blocks[bi].data, @as(u32, @intCast(bi)) * BLOCK_TOKENS, BLOCK_TOKENS);
                    }
                }
            }.run,
        );
    }
    if (rem > 0) {
        restoreRange(xfer_ctx, tail, @as(u32, @intCast(blocks.len)) * BLOCK_TOKENS, rem);
    }
}

test "KvBlock refcounting, KvLineage 255/256/257 boundaries, self-restore & pruneUnshared" {
    const alloc = std.testing.allocator;
    var live: KvLineage = .{};
    defer live.deinit(alloc);

    const b0 = try KvBlock.create(alloc, 64);
    const b1 = try KvBlock.create(alloc, 64);
    const b2 = try KvBlock.create(alloc, 64);
    defer {
        b0.release();
        b1.release();
        b2.release();
    }
    try std.testing.expect(b0.block_id != 0 and b0.block_id < b1.block_id and b1.block_id < b2.block_id);

    const snap_a = [_]*KvBlock{ b0, b1 };
    try live.replaceWith(alloc, &snap_a);
    try std.testing.expectEqual(@as(usize, 2), live.len());
    try std.testing.expectEqual(@as(u32, 2), b0.refcnt);
    try std.testing.expectEqual(@as(u32, 2), b1.refcnt);

    // Self-restore retains before releasing -> refcnts stay 2 and commonPrefixLen == 2.
    try std.testing.expectEqual(@as(usize, 2), live.commonPrefixLen(&snap_a));
    try live.replaceWith(alloc, &snap_a);
    try std.testing.expectEqual(@as(u32, 2), b0.refcnt);
    try std.testing.expectEqual(@as(u32, 2), b1.refcnt);

    // Truncate by first overwritten token: 512 keeps 2 blocks, 511 keeps 1, 256 keeps 1, 255 keeps 0.
    live.truncateTo(512);
    try std.testing.expectEqual(@as(usize, 2), live.len());
    live.truncateTo(511);
    try std.testing.expectEqual(@as(usize, 1), live.len());
    try std.testing.expectEqual(@as(u32, 1), b1.refcnt);
    live.truncateTo(256);
    try std.testing.expectEqual(@as(usize, 1), live.len());
    live.truncateTo(255);
    try std.testing.expectEqual(@as(usize, 0), live.len());
    try std.testing.expectEqual(@as(u32, 1), b0.refcnt);

    // Fork at block 1: commonPrefixLen == 1 when block 0 matches and block 1 diverges.
    const snap_b = [_]*KvBlock{ b0, b2 };
    try live.replaceWith(alloc, &snap_a);
    try std.testing.expectEqual(@as(usize, 1), live.commonPrefixLen(&snap_b));

    // pruneUnshared drops from the first live-only (refcnt == 1) block onward.
    const orphan = try KvBlock.create(alloc, 32);
    const snap_c = [_]*KvBlock{ b0, orphan };
    try live.replaceWith(alloc, &snap_c);
    orphan.release(); // now only `live` holds `orphan` (refcnt == 1), while `b0` has refcnt == 2
    try std.testing.expectEqual(@as(u32, 1), orphan.refcnt);
    live.pruneUnshared();
    try std.testing.expectEqual(@as(usize, 1), live.len());
    try std.testing.expectEqual(b0.block_id, live.blocks.items[0].block_id);

    // Idempotent double-deinit (safe if quarantined teardown is retried).
    live.deinit(alloc);
    live.deinit(alloc);
    try std.testing.expectEqual(@as(usize, 0), live.len());
}

test "copyBlocksParallel writes exact disjoint spans across parallel & serial thresholds" {
    const alloc = std.testing.allocator;
    const N = 8;
    const B = 64;
    var dst = try alloc.alloc(u8, N * B);
    defer alloc.free(dst);
    @memset(dst, 0);

    const Ctx = struct { buf: []u8 };
    const fill = struct {
        fn run(c: Ctx, lo: usize, hi: usize) void {
            for (lo..hi) |bi| {
                @memset(c.buf[bi * B ..][0..B], @truncate(bi + 1));
            }
        }
    }.run;

    // Small transfer -> serial path
    copyBlocksParallel(Ctx{ .buf = dst }, 0, N, B, true, fill);
    for (0..N) |bi| {
        for (dst[bi * B ..][0..B]) |v| try std.testing.expectEqual(@as(u8, @truncate(bi + 1)), v);
    }

    // Simulated large bytes_per_block -> forces parallel thread path
    @memset(dst, 0);
    copyBlocksParallel(Ctx{ .buf = dst }, 0, N, PARALLEL_MIN_BYTES, true, fill);
    for (0..N) |bi| {
        for (dst[bi * B ..][0..B]) |v| try std.testing.expectEqual(@as(u8, @truncate(bi + 1)), v);
    }
}
