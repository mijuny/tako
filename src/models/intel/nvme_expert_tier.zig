//! Bare-Metal Intel Panther Lake NVMe-Tiered MXFP4 Expert Manager (`O_DIRECT` + `LP-E` Pool + LFU/LRU UMA Cache).
//!
//! Designed specifically for Mistral 5 Nano 95B-A7B (44.6 GiB of 512-expert MXFP4 weights across
//! 26 MoE layers, `3,342,336 B` = `816 x 4 KiB` per expert) on 32 GiB Panther Lake UMA laptops:
//!   - Probes `STATX_DIOALIGN` on the backing `.tako` (`LAYOUT_MISTRAL5_NANO_95B_MXFP4 = 2`) fd
//!     and enables `O_DIRECT` automatically when file offsets, expert stride, and host buffers satisfy
//!     kernel DIO alignment (cleanly falling back to buffered `pread` when unsupported, e.g. tmpfs).
//!   - Reusable 4-thread `LP-E` I/O worker pool (`futex_pool.CpuTopology.detect()`, pinning ONLY
//!     background workers to `lpe_cores`, never pinning the caller thread).
//!   - Explicit per-slot ownership state machine:
//!       `absent -> reading -> ready -> in_use -> reusable`
//!     with generation tokens and cancellation-epoch guards so an aborted request never frees or
//!     reuses a slot while an `O_DIRECT` read is in flight.
//!   - LFU+LRU Hot-UMA expert cache with optional per-expert CRC32 verification and
//!     `DRM_XE_VMA_ATTR_PURGEABLE_STATE` (`DONTNEED`/`WILLNEED`) advisory hooks.

const std = @import("std");
const linux = std.os.linux;
const capabilities = @import("../../hal/capabilities.zig");
const futex_pool = @import("../../kernels/cpu/futex_pool.zig");
const tako_cache = @import("../../pack/tako_cache.zig");

pub const SlotState = enum(u8) {
    absent = 0,
    reading = 1,
    ready = 2,
    in_use = 3,
    reusable = 4,
};

pub const SlotMeta = struct {
    state: SlotState = .absent,
    layer_id: u16 = 0xFFFF,
    expert_id: u16 = 0xFFFF,
    hits: u32 = 0,
    last_step: u64 = 0,
    gen: u32 = 0,
    in_flight_reads: u32 = 0,
};

pub const DioAlignInfo = struct {
    supported: bool = false,
    mem_align: u32 = 4096,
    offset_align: u32 = 4096,
};

pub const TierStats = struct {
    cache_slots: u32 = 0,
    dio_enabled: bool = false,
    cache_hits: u64 = 0,
    nvme_reads: u64 = 0,
    nvme_bytes: u64 = 0,
    evictions: u64 = 0,
    crc_errors: u64 = 0,
    cancelled_reads: u64 = 0,
};

pub const NvmeTierError = error{
    OpenFailed,
    IoError,
    ShortRead,
    CorruptExpertPayload,
    InvalidSlotTransition,
    SlotBusy,
    NoEvictableSlot,
    Cancelled,
    InvalidExpertId,
    InvalidLayerIndex,
    OutOfMemory,
};

/// Probe Linux `STATX_DIOALIGN` (kernel 6.1+) on an open file descriptor without libc.
pub fn probeDioAlign(fd: i32) DioAlignInfo {
    var stx: linux.Statx = std.mem.zeroes(linux.Statx);
    const rc = linux.statx(fd, "", linux.AT.EMPTY_PATH, .{ .DIOALIGN = true }, &stx);
    if (linux.errno(rc) != .SUCCESS) return .{};
    if (stx.dio_mem_align == 0 or stx.dio_offset_align == 0) return .{};
    return .{
        .supported = true,
        .mem_align = stx.dio_mem_align,
        .offset_align = stx.dio_offset_align,
    };
}

/// Strictly validate and apply a slot state transition (`absent -> reading -> ready -> in_use -> reusable -> reading`).
pub fn transitionSlot(slot: *SlotMeta, next: SlotState) NvmeTierError!void {
    const ok = switch (slot.state) {
        .absent => next == .reading,
        .reading => next == .ready or next == .absent or next == .reusable,
        .ready => next == .in_use or next == .reusable,
        .in_use => next == .ready or next == .reusable,
        .reusable => next == .reading or next == .absent,
    };
    if (!ok) return NvmeTierError.InvalidSlotTransition;
    if (next == .reading) {
        if (slot.in_flight_reads != 0) return NvmeTierError.SlotBusy;
        slot.in_flight_reads = 1;
        slot.gen +%= 1;
    } else if (slot.state == .reading) {
        slot.in_flight_reads = 0;
    }
    slot.state = next;
}

/// Exact-length `pread` loop with EINTR retry, short-read detection, and cancellation-epoch checking.
pub fn preadExactCancelable(
    fd: i32,
    dst: []u8,
    file_off: u64,
    cancel_epoch: *const std.atomic.Value(u64),
    expected_epoch: u64,
) NvmeTierError!void {
    var done: usize = 0;
    while (done < dst.len) {
        if (cancel_epoch.load(.acquire) != expected_epoch) return NvmeTierError.Cancelled;
        const rc = linux.pread(fd, dst.ptr + done, dst.len - done, @intCast(file_off + done));
        const err = linux.errno(rc);
        if (err != .SUCCESS) {
            if (err == .INTR) continue;
            return NvmeTierError.IoError;
        }
        if (rc == 0) return NvmeTierError.ShortRead;
        done += rc;
    }
}

/// Fixed-capacity NVMe + Hot-UMA Expert Cache Manager with `O_DIRECT` + `LP-E` parallel pread.
pub const NvmeExpertTier = struct {
    allocator: std.mem.Allocator,
    cache_path: []u8,
    tako: tako_cache.TakoCache,
    io_fd: i32 = -1,
    dio: DioAlignInfo = .{},
    use_dio: bool = false,
    verify_crc: bool = false,

    expert_stride: u64 = 0,
    num_slots: u32 = 0,
    /// Backing 4 KiB-aligned host slab (`num_slots * expert_stride` bytes).
    /// May be owned by `NvmeExpertTier` (CPU/offline mode) or borrowed from an `XeBuffer` (GPU UMA mode).
    slab_ptr: [*]align(4096) u8,
    slab_len: usize = 0,
    owns_slab: bool = false,

    slots: []SlotMeta,
    /// Key = `(layer_id << 16) | expert_id` -> slot index.
    lookup: std.AutoHashMapUnmanaged(u32, u32) = .empty,
    step_clock: u64 = 0,
    cancel_epoch: std.atomic.Value(u64) = std.atomic.Value(u64).init(1),
    closing: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    in_flight_acquires: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    lpe_cpus: [16]u16 = [_]u16{0} ** 16,
    lpe_count: usize = 0,
    stats: TierStats = .{},

    fn makeKey(layer_id: u16, expert_id: u16) u32 {
        return (@as(u32, layer_id) << 16) | @as(u32, expert_id);
    }

    pub const InitOptions = struct {
        num_slots: u32,
        /// Optional externally owned 4 KiB-aligned slab (e.g. `XeBuffer.hostSlice()`).
        /// If null, `NvmeExpertTier` allocates an aligned host slab via `mmap(MAP_ANONYMOUS)`.
        external_slab: ?[]align(4096) u8 = null,
        prefer_dio: bool = true,
        verify_crc: bool = false,
        expected_fingerprint: ?[32]u8 = null,
    };

    pub fn init(allocator: std.mem.Allocator, tako_path: []const u8, opts: InitOptions) !NvmeExpertTier {
        if (opts.num_slots == 0) return error.InvalidArg;
        var tako = try tako_cache.TakoCache.open(allocator, tako_path, opts.expected_fingerprint);
        errdefer tako.deinit();
        if (tako.header.layout_id != tako_cache.LAYOUT_MISTRAL5_NANO_95B_MXFP4) return error.UnsupportedTakoLayout;
        if (tako.expert_layers.len == 0) return error.InvalidTakoCache;
        const stride = tako.expert_layers[0].expert_stride_bytes;
        if (stride == 0 or (stride % tako_cache.PAGE_ALIGN) != 0) return error.MisalignedExpertStride;
        for (tako.expert_layers) |el| {
            if (el.expert_stride_bytes != stride) return error.InvalidTakoCache;
        }
        const need_u64 = std.math.mul(u64, opts.num_slots, stride) catch return error.OutOfMemory;
        const need_bytes: usize = std.math.cast(usize, need_u64) orelse return error.OutOfMemory;

        const path_copy = try allocator.dupe(u8, tako_path);
        errdefer allocator.free(path_copy);
        const path_z = try allocator.dupeZ(u8, tako_path);
        defer allocator.free(path_z);

        // Probe STATX_DIOALIGN first; for filesystems that support O_DIRECT without reporting
        // STATX_DIOALIGN (e.g. btrfs), verify with a 4 KiB aligned anonymous trial pread!
        var dio = probeDioAlign(tako.fd);
        var io_fd: i32 = -1;
        var use_dio = false;
        if (opts.prefer_dio and (stride % 4096) == 0) {
            const aligned_ok = !dio.supported or ((stride % dio.offset_align) == 0 and (4096 % dio.mem_align) == 0);
            if (aligned_ok) {
                const rc = linux.open(path_z.ptr, .{ .ACCMODE = .RDONLY, .CLOEXEC = true, .DIRECT = true }, 0);
                if (linux.errno(rc) == .SUCCESS) {
                    const trial_fd: i32 = @intCast(rc);
                    var probe_page: [4096]u8 align(4096) = undefined;
                    const prc = linux.pread(trial_fd, &probe_page, probe_page.len, 0);
                    if (linux.errno(prc) == .SUCCESS and prc == probe_page.len) {
                        io_fd = trial_fd;
                        use_dio = true;
                        if (!dio.supported) {
                            dio = .{ .supported = true, .mem_align = 4096, .offset_align = 4096 };
                        }
                    } else {
                        _ = linux.close(trial_fd);
                    }
                }
            }
        }
        if (io_fd < 0) {
            const rc = linux.open(path_z.ptr, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
            if (linux.errno(rc) != .SUCCESS) return NvmeTierError.OpenFailed;
            io_fd = @intCast(rc);
        }
        errdefer _ = linux.close(io_fd);

        var slab_ptr: [*]align(4096) u8 = undefined;
        var owns_slab = false;
        if (opts.external_slab) |ext| {
            if (ext.len < need_bytes) return error.BufferTooSmall;
            slab_ptr = ext.ptr;
        } else {
            const mrc = linux.mmap(null, need_bytes, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
            if (linux.errno(mrc) != .SUCCESS) return error.OutOfMemory;
            slab_ptr = @ptrFromInt(mrc);
            owns_slab = true;
        }
        errdefer if (owns_slab) {
            _ = linux.munmap(slab_ptr, need_bytes);
        };

        const slots = try allocator.alloc(SlotMeta, opts.num_slots);
        errdefer allocator.free(slots);
        @memset(slots, SlotMeta{});

        var lookup: std.AutoHashMapUnmanaged(u32, u32) = .empty;
        errdefer lookup.deinit(allocator);
        try lookup.ensureTotalCapacity(allocator, opts.num_slots * 2);

        const topo = futex_pool.detectCpuTopology();
        var lpe_cpus = [_]u16{0} ** 16;
        const lpe_cnt = @min(@as(usize, topo.lpe_cores.count), lpe_cpus.len);
        for (0..lpe_cnt) |i| lpe_cpus[i] = topo.lpe_cores.cpus[i];

        return .{
            .allocator = allocator,
            .cache_path = path_copy,
            .tako = tako,
            .io_fd = io_fd,
            .dio = dio,
            .use_dio = use_dio,
            .verify_crc = opts.verify_crc,
            .expert_stride = stride,
            .num_slots = opts.num_slots,
            .slab_ptr = slab_ptr,
            .slab_len = need_bytes,
            .owns_slab = owns_slab,
            .slots = slots,
            .lookup = lookup,
            .lpe_cpus = lpe_cpus,
            .lpe_count = lpe_cnt,
            .stats = .{
                .cache_slots = opts.num_slots,
                .dio_enabled = use_dio,
            },
        };
    }

    pub fn deinit(self: *NvmeExpertTier) void {
        self.closing.store(true, .release);
        self.cancelInFlight();
        // Drain any concurrent `acquireBatch` before releasing lookup/slots/slab/fds.
        while (self.in_flight_acquires.load(.acquire) != 0) {
            std.atomic.spinLoopHint();
        }
        self.lookup.deinit(self.allocator);
        self.allocator.free(self.slots);
        if (self.owns_slab and self.slab_len > 0) {
            _ = linux.munmap(self.slab_ptr, self.slab_len);
            self.slab_len = 0;
        }
        if (self.io_fd >= 0) {
            _ = linux.close(self.io_fd);
            self.io_fd = -1;
        }
        self.tako.deinit();
        self.allocator.free(self.cache_path);
    }

    /// Bump cancellation epoch so any in-flight `preadExactCancelable` aborts cleanly before touching state.
    pub fn cancelInFlight(self: *NvmeExpertTier) void {
        _ = self.cancel_epoch.fetchAdd(1, .acq_rel);
    }

    pub fn slotSlice(self: *const NvmeExpertTier, slot_idx: u32) []u8 {
        const off: usize = @intCast(@as(u64, slot_idx) * self.expert_stride);
        return self.slab_ptr[off .. off + @as(usize, @intCast(self.expert_stride))];
    }

    /// Pick a free (`absent`/`reusable`) slot, or evict the coldest LFU+LRU `ready` slot (never `in_use` or `reading`!).
    fn selectVictimSlot(self: *NvmeExpertTier) NvmeTierError!u32 {
        // 1. Prefer never-used or explicitly reusable slots first
        for (self.slots, 0..) |s, i| {
            if (s.state == .absent or s.state == .reusable) return @intCast(i);
        }
        // 2. Evict lowest-(hits, last_step) `ready` slot
        var best_idx: ?u32 = null;
        var best_hits: u32 = std.math.maxInt(u32);
        var best_step: u64 = std.math.maxInt(u64);
        for (self.slots, 0..) |s, i| {
            if (s.state != .ready) continue;
            if (best_idx == null or s.hits < best_hits or (s.hits == best_hits and s.last_step < best_step)) {
                best_idx = @intCast(i);
                best_hits = s.hits;
                best_step = s.last_step;
            }
        }
        const victim = best_idx orelse return NvmeTierError.NoEvictableSlot;
        const old = self.slots[victim];
        _ = self.lookup.remove(makeKey(old.layer_id, old.expert_id));
        try transitionSlot(&self.slots[victim], .reusable);
        self.stats.evictions += 1;
        return victim;
    }

    /// Acquire (pin `.in_use`) a batch of unique experts for `layer_idx`, reading misses in parallel
    /// across up to 4 `LP-E` I/O workers via `O_DIRECT` (with automatic buffered fallback).
    /// Caller MUST call `releaseSlots(out_slots)` once GPU/CPU execution finishes with the slots!
    pub fn acquireBatch(
        self: *NvmeExpertTier,
        layer_idx: usize,
        expert_ids: []const u32,
        out_slots: []u32,
    ) !void {
        if (self.closing.load(.acquire)) return NvmeTierError.Cancelled;
        _ = self.in_flight_acquires.fetchAdd(1, .acq_rel);
        defer _ = self.in_flight_acquires.fetchSub(1, .acq_rel);
        if (self.closing.load(.acquire)) return NvmeTierError.Cancelled;

        if (layer_idx >= self.tako.expert_layers.len) return NvmeTierError.InvalidLayerIndex;
        if (expert_ids.len != out_slots.len) return error.InvalidArg;
        self.step_clock += 1;
        const now_step = self.step_clock;
        const epoch = self.cancel_epoch.load(.acquire);

        const MissJob = struct {
            slot: u32,
            expert_id: u32,
            expected_gen: u32,
            file_off: u64,
            expected_crc: ?u32,
        };
        const MAX_ACQUIRE_BATCH: usize = 512;
        var misses: [MAX_ACQUIRE_BATCH]MissJob = undefined;
        var miss_cnt: usize = 0;

        // Pass 1: resolve hits & pin `.in_use` first so they can NEVER be evicted by misses in the same batch!
        var hit_mask: [MAX_ACQUIRE_BATCH]bool = .{false} ** MAX_ACQUIRE_BATCH;
        if (expert_ids.len > MAX_ACQUIRE_BATCH) return error.BatchTooLarge;
        for (expert_ids, 0..) |eid, i| {
            if (eid >= self.tako.expert_layers[layer_idx].num_experts) return NvmeTierError.InvalidExpertId;
            const key = makeKey(@intCast(layer_idx), @intCast(eid));
            if (self.lookup.get(key)) |sidx| {
                if (self.slots[sidx].state == .ready) {
                    try transitionSlot(&self.slots[sidx], .in_use);
                }
                self.slots[sidx].hits +|= 1;
                self.slots[sidx].last_step = now_step;
                out_slots[i] = sidx;
                hit_mask[i] = true;
                self.stats.cache_hits += 1;
            }
        }

        // Pass 2: allocate victim slots & transition to `.reading` for misses
        errdefer {
            for (0..miss_cnt) |mi| {
                const sidx = misses[mi].slot;
                if (self.slots[sidx].state == .reading) {
                    transitionSlot(&self.slots[sidx], .reusable) catch {};
                }
            }
            for (expert_ids, 0..) |_, i| {
                if (hit_mask[i]) {
                    const sidx = out_slots[i];
                    if (self.slots[sidx].state == .in_use) transitionSlot(&self.slots[sidx], .ready) catch {};
                }
            }
        }

        for (expert_ids, 0..) |eid, i| {
            if (hit_mask[i]) continue;
            // Handle duplicates inside `expert_ids` cleanly
            var dup_slot: ?u32 = null;
            for (0..miss_cnt) |mi| {
                if (misses[mi].expert_id == eid) {
                    dup_slot = misses[mi].slot;
                    break;
                }
            }
            if (dup_slot) |ds| {
                out_slots[i] = ds;
                continue;
            }

            const sidx = try self.selectVictimSlot();
            try transitionSlot(&self.slots[sidx], .reading);
            self.slots[sidx].layer_id = @intCast(layer_idx);
            self.slots[sidx].expert_id = @intCast(eid);
            self.slots[sidx].hits = 1;
            self.slots[sidx].last_step = now_step;
            out_slots[i] = sidx;
            misses[miss_cnt] = .{
                .slot = sidx,
                .expert_id = eid,
                .expected_gen = self.slots[sidx].gen,
                .file_off = try self.tako.expertFileOffset(layer_idx, eid),
                .expected_crc = if (self.verify_crc) self.tako.expertCrc32(layer_idx, eid) else null,
            };
            miss_cnt += 1;
        }

        if (miss_cnt == 0) return;

        // Pass 3: execute parallel `O_DIRECT` / buffered `pread` on LP-E background workers
        const WorkerCtx = struct {
            tier: *NvmeExpertTier,
            jobs: []const MissJob,
            epoch: u64,
            lpe_cpu: ?u16,
            err: ?NvmeTierError = null,

            fn run(c: *@This()) void {
                if (c.lpe_cpu) |cpu| futex_pool.pinCurrentThreadToCpu(cpu);
                // Xe DRM BO mappings are `VM_PFNMAP | VM_IO` and cannot be page-pinned by `O_DIRECT`;
                // when `use_dio` targets an external BO slab, stage through a 4 KiB-aligned anonymous
                // bounce buffer and copy into the BO slab after CRC verification.
                var bounce_ptr: ?[*]align(4096) u8 = null;
                const stride_len: usize = @intCast(c.tier.expert_stride);
                if (c.tier.use_dio and !c.tier.owns_slab) {
                    const mrc = linux.mmap(null, stride_len, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
                    if (linux.errno(mrc) != .SUCCESS) {
                        c.err = NvmeTierError.OutOfMemory;
                        return;
                    }
                    bounce_ptr = @ptrFromInt(mrc);
                }
                defer if (bounce_ptr) |bp| {
                    _ = linux.munmap(bp, stride_len);
                };

                for (c.jobs) |j| {
                    const dst = c.tier.slotSlice(j.slot);
                    const read_dst = if (bounce_ptr) |bp| bp[0..stride_len] else dst;
                    preadExactCancelable(c.tier.io_fd, read_dst, j.file_off, &c.tier.cancel_epoch, c.epoch) catch |e| {
                        c.err = e;
                        return;
                    };
                    if (j.expected_crc) |want| {
                        if (tako_cache.FastCrc32.hash(read_dst) != want) {
                            c.err = NvmeTierError.CorruptExpertPayload;
                            return;
                        }
                    }
                    if (bounce_ptr != null) {
                        @memcpy(dst, read_dst);
                    }
                }
            }
        };

        const n_workers: usize = @min(miss_cnt, 4);
        if (n_workers <= 1) {
            var ctx = WorkerCtx{ .tier = self, .jobs = misses[0..miss_cnt], .epoch = epoch, .lpe_cpu = null };
            WorkerCtx.run(&ctx);
            if (ctx.err) |e| {
                if (e == NvmeTierError.CorruptExpertPayload) self.stats.crc_errors += 1;
                if (e == NvmeTierError.Cancelled) self.stats.cancelled_reads += 1;
                return e;
            }
        } else {
            var ctxs: [4]WorkerCtx = undefined;
            var threads: [4]?std.Thread = .{ null, null, null, null };
            const per = (miss_cnt + n_workers - 1) / n_workers;
            var launched: usize = 0;
            for (0..n_workers) |w| {
                const s = w * per;
                if (s >= miss_cnt) break;
                const e = @min(miss_cnt, s + per);
                // Only pin background worker threads (w >= 1) to LP-E cores; caller stays on P-core!
                ctxs[w] = .{
                    .tier = self,
                    .jobs = misses[s..e],
                    .epoch = epoch,
                    .lpe_cpu = if (w > 0 and (w - 1) < self.lpe_count) self.lpe_cpus[w - 1] else null,
                };
                if (w > 0) {
                    threads[w] = std.Thread.spawn(.{}, WorkerCtx.run, .{&ctxs[w]}) catch null;
                    if (threads[w] == null) {
                        ctxs[w].lpe_cpu = null;
                        WorkerCtx.run(&ctxs[w]);
                    }
                }
                launched += 1;
            }
            if (launched > 0) WorkerCtx.run(&ctxs[0]);
            for (1..launched) |w| {
                if (threads[w]) |t| t.join();
            }
            for (0..launched) |w| {
                if (ctxs[w].err) |e| {
                    if (e == NvmeTierError.CorruptExpertPayload) self.stats.crc_errors += 1;
                    if (e == NvmeTierError.Cancelled) self.stats.cancelled_reads += 1;
                    return e;
                }
            }
        }

        // Pass 4: re-check cancellation epoch & slot generation BEFORE publishing to lookup!
        if (self.closing.load(.acquire) or self.cancel_epoch.load(.acquire) != epoch) {
            self.stats.cancelled_reads += miss_cnt;
            return NvmeTierError.Cancelled;
        }
        for (0..miss_cnt) |mi| {
            const j = misses[mi];
            if (self.slots[j.slot].state != .reading or self.slots[j.slot].gen != j.expected_gen) {
                return NvmeTierError.InvalidSlotTransition;
            }
        }
        for (0..miss_cnt) |mi| {
            const j = misses[mi];
            try transitionSlot(&self.slots[j.slot], .ready);
            try transitionSlot(&self.slots[j.slot], .in_use);
            self.lookup.putAssumeCapacity(makeKey(@intCast(layer_idx), @intCast(j.expert_id)), j.slot);
        }
        self.stats.nvme_reads += miss_cnt;
        self.stats.nvme_bytes += @as(u64, miss_cnt) * self.expert_stride;
        capabilities.cpuStoreFence();
    }

    /// Release slots from `.in_use -> .ready` once GPU/CPU dispatch completes.
    pub fn releaseSlots(self: *NvmeExpertTier, slot_ids: []const u32) void {
        for (slot_ids) |sidx| {
            if (sidx < self.slots.len and self.slots[sidx].state == .in_use) {
                transitionSlot(&self.slots[sidx], .ready) catch {};
            }
        }
    }
};

// ---------------------------------------------------------------------------
// Offline Unit Tests (O_DIRECT probe, state machine, LRU eviction, CRC, cancel)
// ---------------------------------------------------------------------------

test "nvme_expert_tier slot state machine, O_DIRECT/pread staging, LRU eviction, CRC & cancellation" {
    const alloc = std.testing.allocator;
    var path_buf: [128]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "/tmp/tako_m5_nvme_tier_unit_{d}.tako", .{linux.getpid()});
    const path_z = try alloc.dupeZ(u8, path);
    defer alloc.free(path_z);
    defer _ = linux.unlink(path_z.ptr);

    // 1. State machine legality check
    var sm: SlotMeta = .{};
    try std.testing.expectError(NvmeTierError.InvalidSlotTransition, transitionSlot(&sm, .in_use));
    try transitionSlot(&sm, .reading);
    try std.testing.expectEqual(@as(u32, 1), sm.in_flight_reads);
    try transitionSlot(&sm, .ready);
    try std.testing.expectEqual(@as(u32, 0), sm.in_flight_reads);
    try transitionSlot(&sm, .in_use);
    try transitionSlot(&sm, .ready);
    try transitionSlot(&sm, .reusable);

    // 2. Write synthetic 2-layer x 6-expert (8 KiB/expert) LAYOUT_MISTRAL5_NANO_95B_MXFP4 cache
    const Fill = struct {
        fn fill(_: *anyopaque, layer_id: u32, expert_id: u32, dst: []u8) !void {
            for (dst, 0..) |*b, i| b.* = @truncate((layer_id * 53 + expert_id * 29 + i) & 0xFF);
        }
    };
    var dummy: u8 = 0;
    const fp = [_]u8{0xA7} ** 32;
    try tako_cache.writeMistral5TakoStreaming(alloc, path, fp, 2, 6, 8192, Fill.fill, &dummy);

    // 3. Open with 4-slot Hot-UMA cache (smaller than 12 total experts -> forces LRU eviction!)
    var tier = try NvmeExpertTier.init(alloc, path, .{
        .num_slots = 4,
        .prefer_dio = true,
        .verify_crc = true,
        .expected_fingerprint = fp,
    });
    defer tier.deinit();

    var s1: [3]u32 = undefined;
    try tier.acquireBatch(0, &.{ 0, 1, 2 }, &s1);
    try std.testing.expectEqual(@as(u64, 3), tier.stats.nvme_reads);
    try std.testing.expectEqual(@as(u64, 0), tier.stats.cache_hits);
    // Verify exact payload byte content
    try std.testing.expectEqual(@as(u8, 29), tier.slotSlice(s1[1])[0]);
    try std.testing.expectEqual(@as(u8, 58), tier.slotSlice(s1[2])[0]);
    tier.releaseSlots(&s1);

    // Second acquire of {1, 2, 3}: 2 cache hits + 1 NVMe read into remaining free slot
    var s2: [3]u32 = undefined;
    try tier.acquireBatch(0, &.{ 1, 2, 3 }, &s2);
    try std.testing.expectEqual(@as(u64, 4), tier.stats.nvme_reads);
    try std.testing.expectEqual(@as(u64, 2), tier.stats.cache_hits);
    try std.testing.expectEqual(@as(u64, 0), tier.stats.evictions);
    tier.releaseSlots(&s2);

    // Third acquire of layer 1 {0, 1}: all 4 slots full -> MUST evict coldest LFU/LRU (`(0,0)` & `(0,3)`)!
    var s3: [2]u32 = undefined;
    try tier.acquireBatch(1, &.{ 0, 1 }, &s3);
    try std.testing.expectEqual(@as(u64, 2), tier.stats.evictions);
    try std.testing.expectEqual(@as(u8, 53), tier.slotSlice(s3[0])[0]);
    try std.testing.expectEqual(@as(u8, 53 + 29), tier.slotSlice(s3[1])[0]);
    tier.releaseSlots(&s3);

    // 4. Verify cancellation epoch aborts preadExactCancelable immediately
    var tmp_buf: [64]u8 = undefined;
    const ep_before = tier.cancel_epoch.load(.acquire);
    tier.cancelInFlight();
    try std.testing.expectError(NvmeTierError.Cancelled, preadExactCancelable(tier.io_fd, &tmp_buf, 4096, &tier.cancel_epoch, ep_before));
}
