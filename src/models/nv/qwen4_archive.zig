//! Bare-Metal NVIDIA Qwen4-35B-A3B Zero-Retention Scrub, Prefix Snapshots & VRAM/Host KV Archive.

const std = @import("std");
const linux = std.os.linux;
const hal = @import("../../hal/device.zig");
const kv_archive = @import("../kv_archive.zig");
const ql = @import("qwen4_layout.zig");
const q4_mod = @import("../qwen4_nv.zig");

const Qwen4Nv = q4_mod.Qwen4Nv;
const zeroVramBuf = ql.zeroVramBuf;

const HC_DIM = ql.HC_DIM;
const NUM_ATTN_LAYERS = ql.NUM_ATTN_LAYERS;
const ATTN_NKV = ql.ATTN_NKV;
const ATTN_HD = ql.ATTN_HD;
const EOS_TOKEN_ID = ql.EOS_TOKEN_ID;
const MAX_BATCH = ql.MAX_BATCH;

pub fn scrubSessionMemoryChecked(self: *Qwen4Nv) !void {
    self.poisoned = true;
    if (self.isDeviceFaulted()) return error.DeviceFaulted;
    try self.dev.drainAll(Qwen4Nv.STEP_TIMEOUT_NS);
    try zeroVramBuf(self.dev, &self.gdn_state_slab, &self.zero_stg, 0, self.gdn_state_slab.requested_size);
    try zeroVramBuf(self.dev, &self.gdn_conv_slab, &self.zero_stg, 0, self.gdn_conv_slab.requested_size);
    try zeroVramBuf(self.dev, &self.vram_scratch, &self.zero_stg, 0, self.sl.total_size);
    try zeroVramBuf(self.dev, &self.attn_kv_slab, &self.zero_stg, 0, self.attn_kv_slab.requested_size);
    if (self.mtp_kv_slab) |*b| {
        try zeroVramBuf(self.dev, b, &self.zero_stg, 0, b.requested_size);
    }
    try clearKvArchiveChecked(self);
    if (self.io_buf.hostSlice()) |s| std.crypto.secureZero(u8, s);
    if (self.logits_host_stg.hostSlice()) |s| std.crypto.secureZero(u8, s);
    if (self.cpu_pool) |*cp| cp.scrubSensitiveState();
    if (self.tier_mgr) |*tm| tm.resetRoutingHistory();
    hal.nv_memory.cpuStoreFence();
    self.ple_prev_toks = .{ EOS_TOKEN_ID, EOS_TOKEN_ID };
    self.ple_tok_hist = [_]u32{EOS_TOKEN_ID} ** (2 + MAX_BATCH);
    self.pos = 0;
    self.mtp_pos = 0;
    self.mtp_ready = false;
    self.mtp_redraft_ready = false;
    self.gdn_state_buf_idx = 0;
    self.mtp_verify_pending = false;
    self.bumpKvGen();
    self.poisoned = false;
}

pub const KvArchiveEntry = struct {
    snap: PrefixSnapshot,
    session_tag: u64,
    last_used_seq: u64,
    trunk_pos: u32,
    mtp_pos: u32,
    kv_q8: bool,
    storage: union(enum) {
        vram: hal.buffer.Buffer,
        host: []u8,
    },
};

const KV_ARCHIVE_HOST_BUDGET: u64 = 4096 * 1024 * 1024;
const KV_ARCHIVE_VRAM_RESERVE: u64 = 2048 * 1024 * 1024;
const KV_ARCHIVE_DMA_BATCH: usize = 16;

pub const ClonedLiveSnap = struct {
    snap: PrefixSnapshot,
    session_tag: u64,
};

/// Recurrent state checkpoint for instant multi-turn prefix reuse (FullAttn KV stays in VRAM!).
pub const PrefixSnapshot = struct {
    tokens: []u32,
    pos: u32,
    mtp_pos: u32,
    mtp_ready: bool,
    gdn_state_buf_idx: u1,
    ple_prev_toks: [2]u32,
    ple_conv_state: []u8,
    gdn_conv_slab: []u8,
    gdn_state_bank: []u8,
    mtp_prev_tail: []u8,
    kv_gen: u64 = 0,
    model_tag: usize = 0,

    pub fn clone(self: *const PrefixSnapshot, allocator: std.mem.Allocator) !PrefixSnapshot {
        const toks = try allocator.dupe(u32, self.tokens);
        errdefer {
            std.crypto.secureZero(u8, std.mem.sliceAsBytes(toks));
            allocator.free(toks);
        }
        const ple_b = try allocator.dupe(u8, self.ple_conv_state);
        errdefer {
            std.crypto.secureZero(u8, ple_b);
            allocator.free(ple_b);
        }
        const conv_b = try allocator.dupe(u8, self.gdn_conv_slab);
        errdefer {
            std.crypto.secureZero(u8, conv_b);
            allocator.free(conv_b);
        }
        const st_b = try allocator.dupe(u8, self.gdn_state_bank);
        errdefer {
            std.crypto.secureZero(u8, st_b);
            allocator.free(st_b);
        }
        const tail_b = try allocator.dupe(u8, self.mtp_prev_tail);
        return .{
            .tokens = toks,
            .pos = self.pos,
            .mtp_pos = self.mtp_pos,
            .mtp_ready = self.mtp_ready,
            .gdn_state_buf_idx = self.gdn_state_buf_idx,
            .ple_prev_toks = self.ple_prev_toks,
            .ple_conv_state = ple_b,
            .gdn_conv_slab = conv_b,
            .gdn_state_bank = st_b,
            .mtp_prev_tail = tail_b,
            .kv_gen = self.kv_gen,
            .model_tag = self.model_tag,
        };
    }

    pub fn deinit(self: *PrefixSnapshot, allocator: std.mem.Allocator) void {
        std.crypto.secureZero(u8, std.mem.sliceAsBytes(self.tokens));
        std.crypto.secureZero(u8, self.ple_conv_state);
        std.crypto.secureZero(u8, self.gdn_conv_slab);
        std.crypto.secureZero(u8, self.gdn_state_bank);
        std.crypto.secureZero(u8, self.mtp_prev_tail);
        allocator.free(self.tokens);
        allocator.free(self.ple_conv_state);
        allocator.free(self.gdn_conv_slab);
        allocator.free(self.gdn_state_bank);
        allocator.free(self.mtp_prev_tail);
    }
};

pub fn copyVramToHost(self: *Qwen4Nv, src: *hal.buffer.Buffer, src_off: u64, dst: []u8) !void {
    if (self.isDeviceFaulted()) return error.DeviceFaulted;
    const chunk = self.snap_stg.requested_size;
    var off: usize = 0;
    while (off < dst.len) {
        const take: usize = @min(dst.len - off, @as(usize, @intCast(chunk)));
        self.dev.copySync(&self.snap_stg, 0, src, src_off + off, take, Qwen4Nv.STEP_TIMEOUT_NS) catch |e| {
            // Do NOT wipe or free snap_stg if DMA retirement is uncertain!
            self.poisoned = true;
            return e;
        };
        hal.nv_memory.cpuFullFence();
        const stg_slice = self.snap_stg.hostSlice().?[0..take];
        @memcpy(dst[off .. off + take], stg_slice);
        // Safe to wipe ONLY after proven DMA completion!
        std.crypto.secureZero(u8, stg_slice);
        off += take;
    }
}

pub fn copyHostToVram(self: *Qwen4Nv, dst: *hal.buffer.Buffer, dst_off: u64, src: []const u8) !void {
    if (self.isDeviceFaulted()) return error.DeviceFaulted;
    const chunk = self.snap_stg.requested_size;
    var off: usize = 0;
    while (off < src.len) {
        const take: usize = @min(src.len - off, @as(usize, @intCast(chunk)));
        const stg_slice = self.snap_stg.hostSlice().?[0..take];
        @memcpy(stg_slice, src[off .. off + take]);
        hal.nv_memory.cpuStoreFence();
        self.dev.copySync(dst, dst_off + off, &self.snap_stg, 0, take, Qwen4Nv.STEP_TIMEOUT_NS) catch |e| {
            // Do NOT wipe or free snap_stg while DMA may still be reading from it!
            self.poisoned = true;
            return e;
        };
        // Safe to wipe ONLY after proven DMA completion!
        std.crypto.secureZero(u8, stg_slice);
        off += take;
    }
}

pub fn capturePrefixSnapshot(self: *Qwen4Nv, allocator: std.mem.Allocator, prefix_tokens: []const u32, mtp_observed: bool) !PrefixSnapshot {
    if (self.poisoned) return error.ModelPoisoned;
    if (self.isDeviceFaulted()) return error.DeviceFaulted;
    if (self.mtp_verify_pending) return error.MtpVerifyPending;
    try self.dev.drainAll(Qwen4Nv.STEP_TIMEOUT_NS);

    if (prefix_tokens.len != self.pos or self.pos > self.max_ctx) return error.InvalidSnapshot;
    const toks = try allocator.dupe(u32, prefix_tokens);
    errdefer {
        std.crypto.secureZero(u8, std.mem.sliceAsBytes(toks));
        allocator.free(toks);
    }

    const ple_len: usize = 9 * HC_DIM * 2;
    const gdn_conv_len: usize = @intCast(self.gdn_conv_slab.requested_size);
    const gdn_st_len: usize = @intCast(self.gdn_state_bank_stride);
    const tail_len: usize = HC_DIM * 2;

    const ple_buf = try allocator.alloc(u8, ple_len);
    errdefer {
        std.crypto.secureZero(u8, ple_buf);
        allocator.free(ple_buf);
    }
    const conv_buf = try allocator.alloc(u8, gdn_conv_len);
    errdefer {
        std.crypto.secureZero(u8, conv_buf);
        allocator.free(conv_buf);
    }
    const st_buf = try allocator.alloc(u8, gdn_st_len);
    errdefer {
        std.crypto.secureZero(u8, st_buf);
        allocator.free(st_buf);
    }
    const tail_buf = try allocator.alloc(u8, tail_len);
    errdefer {
        std.crypto.secureZero(u8, tail_buf);
        allocator.free(tail_buf);
    }

    try copyVramToHost(self, &self.vram_scratch, self.sl.ple_conv_state, ple_buf);
    try copyVramToHost(self, &self.gdn_conv_slab, 0, conv_buf);
    const bank_off = @as(u64, self.gdn_state_buf_idx) * self.gdn_state_bank_stride;
    try copyVramToHost(self, &self.gdn_state_slab, bank_off, st_buf);
    try copyVramToHost(self, &self.vram_scratch, self.sl.mtp_prev_tail, tail_buf);

    const mtp_ok = mtp_observed and self.mtp_ready and self.mtp != null and self.pos > 0 and self.mtp_pos + 1 == self.pos and self.pos == prefix_tokens.len;
    return .{
        .tokens = toks,
        .pos = self.pos,
        .mtp_pos = self.mtp_pos,
        .mtp_ready = mtp_ok,
        .gdn_state_buf_idx = self.gdn_state_buf_idx,
        .ple_prev_toks = self.ple_prev_toks,
        .ple_conv_state = ple_buf,
        .gdn_conv_slab = conv_buf,
        .gdn_state_bank = st_buf,
        .mtp_prev_tail = tail_buf,
        .kv_gen = self.kv_gen,
        .model_tag = @intFromPtr(self),
    };
}

pub fn restorePrefixSnapshot(self: *Qwen4Nv, snap: *const PrefixSnapshot) !void {
    if (self.isDeviceFaulted()) return error.DeviceFaulted;
    const ple_len: usize = 9 * HC_DIM * 2;
    const tail_len: usize = HC_DIM * 2;
    const gdn_st_len: usize = @intCast(self.gdn_state_bank_stride);
    const max_bank_idx: u1 = if (self.mtp != null) 1 else 0;
    if (snap.model_tag != @intFromPtr(self) or
        snap.kv_gen != self.kv_gen or
        snap.tokens.len != snap.pos or
        snap.pos > self.max_ctx or
        snap.mtp_pos > self.max_ctx or
        (snap.mtp_ready and (snap.pos == 0 or snap.mtp_pos + 1 != snap.pos)) or
        snap.gdn_state_buf_idx > max_bank_idx or
        snap.ple_conv_state.len != ple_len or
        snap.gdn_conv_slab.len != self.gdn_conv_slab.requested_size or
        snap.gdn_state_bank.len != gdn_st_len or
        snap.mtp_prev_tail.len != tail_len)
    {
        return error.InvalidSnapshot;
    }
    self.poisoned = true;
    try self.dev.drainAll(Qwen4Nv.STEP_TIMEOUT_NS);
    try copyHostToVram(self, &self.vram_scratch, self.sl.ple_conv_state, snap.ple_conv_state);
    try copyHostToVram(self, &self.gdn_conv_slab, 0, snap.gdn_conv_slab);
    const bank_off = @as(u64, snap.gdn_state_buf_idx) * self.gdn_state_bank_stride;
    try copyHostToVram(self, &self.gdn_state_slab, bank_off, snap.gdn_state_bank);
    try copyHostToVram(self, &self.vram_scratch, self.sl.mtp_prev_tail, snap.mtp_prev_tail);
    try zeroVramBuf(self.dev, &self.vram_scratch, &self.zero_stg, self.sl.gdn_sync, 1024);
    try zeroVramBuf(self.dev, &self.vram_scratch, &self.zero_stg, self.sl.router_sync, MAX_BATCH * 128);
    self.pos = snap.pos;
    self.mtp_pos = snap.mtp_pos;
    self.mtp_ready = snap.mtp_ready and self.mtp != null;
    self.mtp_redraft_ready = false;
    self.gdn_state_buf_idx = snap.gdn_state_buf_idx;
    self.ple_prev_toks = snap.ple_prev_toks;
    self.mtp_verify_pending = false;
    self.poisoned = false;
}

pub fn copySpansVramBatch(self: *Qwen4Nv, arch_buf: *hal.buffer.Buffer, spans: []const kv_archive.SpanCopy, to_archive: bool) !void {
    if (self.isDeviceFaulted()) return error.DeviceFaulted;
    var batch_cnt: usize = 0;
    var last_c = hal.completion.Completion.none;
    for (spans) |sp| {
        const live_buf: *hal.buffer.Buffer = if (sp.is_mtp)
            &(self.mtp_kv_slab orelse return error.InvalidArchiveBounds)
        else
            &self.attn_kv_slab;
        const c = if (to_archive)
            self.dev.copyAsync(arch_buf, sp.arch_off, live_buf, sp.slab_off, sp.len)
        else
            self.dev.copyAsync(live_buf, sp.slab_off, arch_buf, sp.arch_off, sp.len);
        last_c = c catch |e| {
            self.poisoned = true;
            return e;
        };
        batch_cnt += 1;
        if (batch_cnt >= KV_ARCHIVE_DMA_BATCH) {
            self.dev.nv.copy.chan.wait(last_c, Qwen4Nv.STEP_TIMEOUT_NS) catch |e| {
                self.poisoned = true;
                return e;
            };
            batch_cnt = 0;
        }
    }
    if (batch_cnt > 0) {
        self.dev.nv.copy.chan.wait(last_c, Qwen4Nv.STEP_TIMEOUT_NS) catch |e| {
            self.poisoned = true;
            return e;
        };
    }
}

pub fn freeArchiveEntryChecked(self: *Qwen4Nv, entry: *KvArchiveEntry) !void {
    switch (entry.storage) {
        .vram => |*buf| {
            const sz = buf.requested_size;
            if (!self.isDeviceFaulted()) {
                zeroVramBuf(self.dev, buf, &self.zero_stg, 0, sz) catch {};
            }
            try self.dev.freeBufferChecked(buf);
            self.kv_archive_vram_used -|= sz;
        },
        .host => |slice| {
            const sz: u64 = slice.len;
            std.crypto.secureZero(u8, slice);
            self.allocator.free(slice);
            self.kv_archive_host_used -|= sz;
        },
    }
    entry.snap.deinit(self.allocator);
}

pub fn clearKvArchiveChecked(self: *Qwen4Nv) !void {
    var had_err = false;
    for (&self.kv_archive) |*slot_opt| {
        if (slot_opt.*) |*entry| {
            freeArchiveEntryChecked(self, entry) catch {
                had_err = true;
                continue;
            };
            slot_opt.* = null;
        }
    }
    if (had_err) return error.ArchiveClearFailed;
}

pub fn archiveSlotViews(self: *const Qwen4Nv) [kv_archive.MAX_SLOTS]?kv_archive.SlotView {
    var views: [kv_archive.MAX_SLOTS]?kv_archive.SlotView = .{null} ** kv_archive.MAX_SLOTS;
    for (self.kv_archive, 0..) |opt, i| {
        if (opt) |e| {
            views[i] = .{
                .tokens = e.snap.tokens,
                .session_tag = e.session_tag,
                .last_used_seq = e.last_used_seq,
                .mtp_ready = e.snap.mtp_ready,
                .pos = e.snap.pos,
                .mtp_pos = e.snap.mtp_pos,
            };
        }
    }
    return views;
}

pub fn findBestArchiveMatch(
    self: *const Qwen4Nv,
    prompt_ids: []const u32,
    require_mtp: bool,
    session_tag: u64,
) ?kv_archive.ArchiveMatch {
    if (self.kv_archive_slots == 0) return null;
    const views = archiveSlotViews(
        self,
    );
    const idx = kv_archive.findBestMatch(views[0..self.kv_archive_slots], prompt_ids, require_mtp, session_tag) orelse return null;
    const e = self.kv_archive[idx] orelse return null;
    return .{ .slot = idx, .len = e.snap.tokens.len };
}

/// Archive the live KV rows `[0..snap.pos)` (+ MTP `[0..snap.mtp_pos)`) paired with an already-captured
/// prompt-end `PrefixSnapshot` BEFORE destructive `resetCache()` / `invalidateBeyond()` / archive swap.
pub fn archiveLiveSnapshot(
    self: *Qwen4Nv,
    snap: *const PrefixSnapshot,
    session_tag: u64,
    pinned_slot: ?usize,
) !bool {
    if (self.kv_archive_slots == 0) return false;
    if (self.poisoned or self.isDeviceFaulted()) return false;
    if (snap.model_tag != @intFromPtr(self) or snap.kv_gen != self.kv_gen) return false;
    if (snap.tokens.len < kv_archive.MIN_ARCHIVE_TOKENS or snap.tokens.len != snap.pos or snap.pos > self.max_ctx) return false;

    const views = archiveSlotViews(
        self,
    );
    const target = kv_archive.chooseArchiveSlot(views[0..self.kv_archive_slots], self.kv_archive_slots, snap.tokens, pinned_slot) orelse return false;

    const mtp_rows: u32 = if (self.mtp_kv_slab != null and snap.mtp_ready and snap.mtp_pos > 0 and snap.mtp_pos <= self.max_ctx)
        snap.mtp_pos
    else
        0;
    var spans: [kv_archive.MAX_SPANS]kv_archive.SpanCopy = undefined;
    const layout = try kv_archive.buildCompactSpans(&spans, NUM_ATTN_LAYERS, ATTN_NKV, ATTN_HD, self.max_ctx, snap.pos, mtp_rows, self.kv_q8);

    try self.dev.drainAll(Qwen4Nv.STEP_TIMEOUT_NS);

    var reclaim_vram: u64 = 0;
    var reclaim_host: u64 = 0;
    if (self.kv_archive[target]) |*old| {
        switch (old.storage) {
            .vram => |b| reclaim_vram = b.requested_size,
            .host => |h| reclaim_host = h.len,
        }
    }

    const free_vram = self.dev.queryFreeVram() catch 0;
    const proj_vram = (self.kv_archive_vram_used -| reclaim_vram) + layout.total_bytes;
    const want_vram = self.kv_archive_vram_budget > 0 and
        proj_vram <= self.kv_archive_vram_budget and
        free_vram + reclaim_vram >= layout.total_bytes + KV_ARCHIVE_VRAM_RESERVE;
    const proj_host = (self.kv_archive_host_used -| reclaim_host) + layout.total_bytes;
    if (!want_vram and proj_host > KV_ARCHIVE_HOST_BUDGET) return false;

    var cloned_snap = try snap.clone(self.allocator);
    errdefer cloned_snap.deinit(self.allocator);

    if (self.kv_archive[target]) |*old| {
        try freeArchiveEntryChecked(self, old);
        self.kv_archive[target] = null;
    }

    var storage: @FieldType(KvArchiveEntry, "storage") = undefined;
    if (want_vram) {
        var vbuf = self.dev.allocBuffer(layout.total_bytes, .vram_local, .bulk, false) catch blk_fb: {
            if (proj_host > KV_ARCHIVE_HOST_BUDGET) return false;
            const hbuf = try self.allocator.alloc(u8, @intCast(layout.total_bytes));
            errdefer {
                std.crypto.secureZero(u8, hbuf);
                self.allocator.free(hbuf);
            }
            for (spans[0..layout.count]) |sp| {
                const live_buf: *hal.buffer.Buffer = if (sp.is_mtp) &(self.mtp_kv_slab.?) else &self.attn_kv_slab;
                try copyVramToHost(self, live_buf, sp.slab_off, hbuf[@intCast(sp.arch_off)..][0..@intCast(sp.len)]);
            }
            self.kv_archive_host_used += layout.total_bytes;
            storage = .{ .host = hbuf };
            break :blk_fb null;
        };
        if (vbuf) |*vb| {
            copySpansVramBatch(self, vb, spans[0..layout.count], true) catch |e| {
                if (!self.isDeviceFaulted()) {
                    self.dev.freeBuffer(vb);
                }
                return e;
            };
            self.kv_archive_vram_used += vb.requested_size;
            storage = .{ .vram = vb.* };
        }
    } else {
        const hbuf = try self.allocator.alloc(u8, @intCast(layout.total_bytes));
        errdefer {
            std.crypto.secureZero(u8, hbuf);
            self.allocator.free(hbuf);
        }
        for (spans[0..layout.count]) |sp| {
            const live_buf: *hal.buffer.Buffer = if (sp.is_mtp) &(self.mtp_kv_slab.?) else &self.attn_kv_slab;
            try copyVramToHost(self, live_buf, sp.slab_off, hbuf[@intCast(sp.arch_off)..][0..@intCast(sp.len)]);
        }
        self.kv_archive_host_used += layout.total_bytes;
        storage = .{ .host = hbuf };
    }

    self.kv_archive_seq +%= 1;
    self.kv_archive[target] = .{
        .snap = cloned_snap,
        .session_tag = session_tag,
        .last_used_seq = self.kv_archive_seq,
        .trunk_pos = snap.pos,
        .mtp_pos = mtp_rows,
        .kv_q8 = self.kv_q8,
        .storage = storage,
    };
    return true;
}

/// Restore full KV + MTP KV + recurrent state from archive `slot`, assigning a fresh monotonic `kv_gen`.
pub fn restoreFromKvArchive(self: *Qwen4Nv, slot: usize) !kv_archive.RestoreInfo {
    if (slot >= self.kv_archive_slots) return error.InvalidSnapshot;
    if (self.isDeviceFaulted()) return error.DeviceFaulted;
    const entry = &(self.kv_archive[slot] orelse return error.InvalidSnapshot);
    if (entry.kv_q8 != self.kv_q8 or entry.trunk_pos != entry.snap.pos or entry.trunk_pos > self.max_ctx) {
        return error.InvalidSnapshot;
    }
    var ts0: linux.timespec = undefined;
    _ = linux.clock_gettime(.MONOTONIC, &ts0);
    const t0_ns: u64 = @as(u64, @intCast(ts0.sec)) * 1_000_000_000 + @as(u64, @intCast(ts0.nsec));

    var spans: [kv_archive.MAX_SPANS]kv_archive.SpanCopy = undefined;
    const layout = try kv_archive.buildCompactSpans(&spans, NUM_ATTN_LAYERS, ATTN_NKV, ATTN_HD, self.max_ctx, entry.trunk_pos, entry.mtp_pos, self.kv_q8);

    self.poisoned = true;
    try self.dev.drainAll(Qwen4Nv.STEP_TIMEOUT_NS);

    var backend: kv_archive.ArchiveBackend = .none;
    switch (entry.storage) {
        .vram => |*vb| {
            try copySpansVramBatch(self, vb, spans[0..layout.count], false);
            backend = .vram;
        },
        .host => |hbuf| {
            if (hbuf.len < layout.total_bytes) return error.InvalidSnapshot;
            for (spans[0..layout.count]) |sp| {
                const live_buf: *hal.buffer.Buffer = if (sp.is_mtp) &(self.mtp_kv_slab orelse return error.InvalidSnapshot) else &self.attn_kv_slab;
                try copyHostToVram(self, live_buf, sp.slab_off, hbuf[@intCast(sp.arch_off)..][0..@intCast(sp.len)]);
            }
            backend = .host;
        },
    }

    const snap = &entry.snap;
    try copyHostToVram(self, &self.vram_scratch, self.sl.ple_conv_state, snap.ple_conv_state);
    try copyHostToVram(self, &self.gdn_conv_slab, 0, snap.gdn_conv_slab);
    const bank_off = @as(u64, snap.gdn_state_buf_idx) * self.gdn_state_bank_stride;
    try copyHostToVram(self, &self.gdn_state_slab, bank_off, snap.gdn_state_bank);
    try copyHostToVram(self, &self.vram_scratch, self.sl.mtp_prev_tail, snap.mtp_prev_tail);
    try zeroVramBuf(self.dev, &self.vram_scratch, &self.zero_stg, self.sl.gdn_sync, 1024);
    try zeroVramBuf(self.dev, &self.vram_scratch, &self.zero_stg, self.sl.router_sync, MAX_BATCH * 128);

    self.pos = snap.pos;
    self.mtp_pos = snap.mtp_pos;
    self.mtp_ready = snap.mtp_ready and self.mtp != null and entry.mtp_pos == snap.mtp_pos;
    self.mtp_redraft_ready = false;
    self.gdn_state_buf_idx = snap.gdn_state_buf_idx;
    self.ple_prev_toks = snap.ple_prev_toks;
    self.mtp_verify_pending = false;
    self.bumpKvGen();
    self.kv_archive_seq +%= 1;
    entry.last_used_seq = self.kv_archive_seq;
    self.poisoned = false;

    var ts1: linux.timespec = undefined;
    _ = linux.clock_gettime(.MONOTONIC, &ts1);
    const t1_ns: u64 = @as(u64, @intCast(ts1.sec)) * 1_000_000_000 + @as(u64, @intCast(ts1.nsec));
    return .{
        .cached_tokens = snap.tokens.len,
        .backend = backend,
        .elapsed_ns = t1_ns -| t0_ns,
    };
}

pub fn cloneArchiveSnapshotForLive(self: *const Qwen4Nv, slot: usize, allocator: std.mem.Allocator) !ClonedLiveSnap {
    if (slot >= self.kv_archive_slots) return error.InvalidSnapshot;
    const entry = &(self.kv_archive[slot] orelse return error.InvalidSnapshot);
    var c = try entry.snap.clone(allocator);
    c.kv_gen = self.kv_gen;
    c.model_tag = @intFromPtr(self);
    return .{ .snap = c, .session_tag = entry.session_tag };
}
