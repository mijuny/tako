//! Bare-Metal NVIDIA Mistral 5 Nano Zero-Retention Scrub & DMA PrefixSnapshot Capture/Restore.

const std = @import("std");
const hal = @import("../../hal/nv/device.zig");
const m5l = @import("m5_layout.zig");
const m5c = @import("../mistral5_common.zig");
const m5_mod = @import("../mistral5_nv.zig");

const Mistral5Nv = m5_mod.Mistral5Nv;
const DIM = m5c.DIM;
const MQA_KV_DIM = m5c.MQA_KV_DIM;
const DSA_HD = m5c.DSA_HD;
const MOE_LATENT = m5c.MOE_LATENT;
const STEP_TIMEOUT_NS = m5l.STEP_TIMEOUT_NS;

pub const PrefixSnapshot = struct {
    tokens: []u32,
    pos: u32,
    gdp_state: []u8,
    gdp_conv: []u8,
    mqa_kv: []u8, // Packed 8 layers × (pos*512 K + pos*512 V + pos*256 K_idx)
    mtp_kv: []u8 = &.{}, // Optional MTP layer KV rows (`mtp_pos` rows)
    mtp_prev_tail: []u8 = &.{}, // Optional BF16 [DIM] readout tail for MTP resume
    mtp_pos: u32 = 0,
    mtp_ready: bool = false,

    pub fn deinit(self: *PrefixSnapshot, allocator: std.mem.Allocator) void {
        if (self.tokens.len > 0) std.crypto.secureZero(u32, self.tokens);
        if (self.gdp_state.len > 0) std.crypto.secureZero(u8, self.gdp_state);
        if (self.gdp_conv.len > 0) std.crypto.secureZero(u8, self.gdp_conv);
        if (self.mqa_kv.len > 0) std.crypto.secureZero(u8, self.mqa_kv);
        if (self.mtp_kv.len > 0) std.crypto.secureZero(u8, self.mtp_kv);
        if (self.mtp_prev_tail.len > 0) std.crypto.secureZero(u8, self.mtp_prev_tail);
        allocator.free(self.tokens);
        allocator.free(self.gdp_state);
        allocator.free(self.gdp_conv);
        allocator.free(self.mqa_kv);
        if (self.mtp_kv.len > 0) allocator.free(self.mtp_kv);
        if (self.mtp_prev_tail.len > 0) allocator.free(self.mtp_prev_tail);
    }
};

pub fn zeroVramRangeChunked(self: *Mistral5Nv, dst: *hal.buffer.Buffer, base_off: u64, total_bytes: u64) !void {
    const chunk_cap = self.zero_stg.requested_size;
    var off: u64 = 0;
    while (off < total_bytes) {
        const take = @min(total_bytes - off, chunk_cap);
        try self.dev.copySync(dst, base_off + off, &self.zero_stg, 0, take, STEP_TIMEOUT_NS);
        off += take;
    }
}

pub fn zeroVramChunked(self: *Mistral5Nv, dst: *hal.buffer.Buffer, total_bytes: u64) !void {
    return zeroVramRangeChunked(self, dst, 0, total_bytes);
}

/// Full cross-tenant / shutdown scrub: zeroes all VRAM slabs, host staging buffers,
/// CPU pool state, AND expert tier routing history.
pub fn scrubSessionMemoryChecked(self: *Mistral5Nv) !void {
    if (self.isDeviceFaulted()) return error.DeviceFaulted;
    self.poisoned = true;
    try self.dev.drainAll(STEP_TIMEOUT_NS);
    try zeroVramChunked(self, &self.gdp_state_slab, self.gdp_state_slab.requested_size);
    try zeroVramChunked(self, &self.gdp_conv_slab, self.gdp_conv_slab.requested_size);
    try zeroVramChunked(self, &self.mqa_kv_slab, self.mqa_kv_slab.requested_size);
    if (self.mtp_kv_slab.size > 0) try zeroVramChunked(self, &self.mtp_kv_slab, self.mtp_kv_slab.requested_size);
    try zeroVramChunked(self, &self.vram_scratch, self.vram_scratch.requested_size);
    if (self.io_buf.hostSlice()) |s| std.crypto.secureZero(u8, s);
    if (self.logits_host_stg.hostSlice()) |s| std.crypto.secureZero(u8, s);
    if (self.snap_stg.hostSlice()) |s| std.crypto.secureZero(u8, s);
    if (self.cpu_pool) |*cp| cp.scrubSensitiveState();
    self.tier.resetRoutingHistory();
    self.pos = 0;
    self.active_bank = 0;
    self.mtp_pos = 0;
    self.mtp_ready = false;
    self.last_mtp_routed = null;
    self.poisoned = false;
}

/// Same-owner per-request scrub (`--no-prefix-cache`): erases 100% of request/patient data
/// (GDP state/conv, all written MQA KV/indexer rows, scratch, host staging, CPU pool) while
/// preserving VRAM hot-expert routing warmth across batch items under the same API key owner!
pub fn scrubRequestMemoryChecked(self: *Mistral5Nv) !void {
    if (self.isDeviceFaulted()) return error.DeviceFaulted;
    const was_poisoned = self.poisoned;
    const dirty_pos = self.pos;
    const dirty_mtp_pos = self.mtp_pos;
    self.poisoned = true;
    try self.dev.drainAll(STEP_TIMEOUT_NS);
    try zeroVramChunked(self, &self.gdp_state_slab, self.gdp_state_slab.requested_size);
    try zeroVramChunked(self, &self.gdp_conv_slab, self.gdp_conv_slab.requested_size);
    if (was_poisoned) {
        try zeroVramChunked(self, &self.mqa_kv_slab, self.mqa_kv_slab.requested_size);
        if (self.mtp_kv_slab.size > 0) try zeroVramChunked(self, &self.mtp_kv_slab, self.mtp_kv_slab.requested_size);
    } else {
        // Include +2 speculative rows so a final rejected S=2 MTP draft never leaves residual KV/index rows!
        if (dirty_pos > 0 or dirty_mtp_pos > 0) {
            const kv_rows = @min(dirty_pos + 2, self.max_ctx);
            const k_bytes: u64 = @as(u64, kv_rows) * MQA_KV_DIM * 2;
            const kidx_bytes: u64 = @as(u64, kv_rows) * DSA_HD * 2;
            for (0..self.num_mqa) |ai| {
                const ac = &self.mqa_caches[ai];
                try zeroVramRangeChunked(self, &self.mqa_kv_slab, ac.k_off, k_bytes);
                try zeroVramRangeChunked(self, &self.mqa_kv_slab, ac.v_off, k_bytes);
                try zeroVramRangeChunked(self, &self.mqa_kv_slab, ac.k_idx_off, kidx_bytes);
            }
        }
        if (self.mtp) |*mw| {
            const m_rows = if (dirty_pos > 0 or dirty_mtp_pos > 0) @min(@max(dirty_mtp_pos, dirty_pos) + 2, self.max_ctx) else 0;
            if (m_rows > 0) {
                const k_bytes: u64 = @as(u64, m_rows) * MQA_KV_DIM * 2;
                const kidx_bytes: u64 = @as(u64, m_rows) * DSA_HD * 2;
                try zeroVramRangeChunked(self, &self.mtp_kv_slab, mw.kv_cache.k_off, k_bytes);
                try zeroVramRangeChunked(self, &self.mtp_kv_slab, mw.kv_cache.v_off, k_bytes);
                try zeroVramRangeChunked(self, &self.mtp_kv_slab, mw.kv_cache.k_idx_off, kidx_bytes);
            }
        }
    }
    try zeroVramChunked(self, &self.vram_scratch, self.vram_scratch.requested_size);
    if (self.io_buf.hostSlice()) |s| std.crypto.secureZero(u8, s);
    if (self.logits_host_stg.hostSlice()) |s| std.crypto.secureZero(u8, s);
    if (self.snap_stg.hostSlice()) |s| std.crypto.secureZero(u8, s);
    if (self.cpu_pool) |*cp| cp.scrubSensitiveState();
    self.pos = 0;
    self.active_bank = 0;
    self.mtp_pos = 0;
    self.mtp_ready = false;
    self.last_mtp_routed = null;
    self.poisoned = false;
}

/// Capture compact DMA snapshot of current recurrent GDP + active Sparse MQA KV/indexer state.
pub fn capturePrefixSnapshot(self: *Mistral5Nv, allocator: std.mem.Allocator, prefix_tokens: []const u32) !PrefixSnapshot {
    if (self.isDeviceFaulted()) return error.DeviceFaulted;
    if (self.poisoned) return error.ModelPoisoned;
    if (prefix_tokens.len != self.pos) return error.SnapshotLengthMismatch;
    try self.dev.drainAll(STEP_TIMEOUT_NS);

    const gdp_s_len: usize = @intCast(self.gdp_state_bank_bytes);
    const gdp_c_len: usize = @intCast(self.gdp_conv_bank_bytes);
    const stg_slice = self.snap_stg.hostSlice().?;
    if (gdp_s_len > stg_slice.len or gdp_c_len > stg_slice.len) return error.SnapshotStagingTooSmall;

    const toks_copy = try allocator.dupe(u32, prefix_tokens);
    errdefer {
        std.crypto.secureZero(u32, toks_copy);
        allocator.free(toks_copy);
    }

    const k_row_bytes: usize = @as(usize, self.pos) * MQA_KV_DIM * 2;
    const kidx_row_bytes: usize = @as(usize, self.pos) * DSA_HD * 2;
    const mqa_layer_bytes: usize = k_row_bytes * 2 + kidx_row_bytes;
    const mqa_total_bytes: usize = self.num_mqa * mqa_layer_bytes;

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
    const mqa_kv = try allocator.alloc(u8, mqa_total_bytes);
    errdefer {
        std.crypto.secureZero(u8, mqa_kv);
        allocator.free(mqa_kv);
    }

    const bank_off_s: u64 = @as(u64, self.active_bank) * self.gdp_state_bank_bytes;
    const bank_off_c: u64 = @as(u64, self.active_bank) * self.gdp_conv_bank_bytes;

    // 1. GDP recurrent states (24 MiB <= 32 MiB snap_stg)
    try self.dev.copySync(&self.snap_stg, 0, &self.gdp_state_slab, bank_off_s, gdp_s_len, STEP_TIMEOUT_NS);
    hal.nv_memory.cpuFullFence();
    @memcpy(gdp_state, stg_slice[0..gdp_s_len]);

    // 2. GDP conv states (6.2 MiB)
    try self.dev.copySync(&self.snap_stg, 0, &self.gdp_conv_slab, bank_off_c, gdp_c_len, STEP_TIMEOUT_NS);
    hal.nv_memory.cpuFullFence();
    @memcpy(gdp_conv, stg_slice[0..gdp_c_len]);

    const copyChunkedD2H = struct {
        fn f(dev: *hal.Device, stg: *hal.buffer.Buffer, stg_s: []u8, src: *hal.buffer.Buffer, src_off: u64, dst: []u8) !void {
            var off: usize = 0;
            while (off < dst.len) {
                const take = @min(dst.len - off, stg_s.len);
                try dev.copySync(stg, 0, src, src_off + off, take, STEP_TIMEOUT_NS);
                hal.nv_memory.cpuFullFence();
                @memcpy(dst[off .. off + take], stg_s[0..take]);
                off += take;
            }
        }
    }.f;

    // 3. Active MQA K, V, K_idx rows (`0..pos`) across 8 layers
    if (self.pos > 0) {
        var dst_off: usize = 0;
        for (0..self.num_mqa) |ai| {
            const ac = &self.mqa_caches[ai];
            try copyChunkedD2H(self.dev, &self.snap_stg, stg_slice, &self.mqa_kv_slab, ac.k_off, mqa_kv[dst_off .. dst_off + k_row_bytes]);
            dst_off += k_row_bytes;
            try copyChunkedD2H(self.dev, &self.snap_stg, stg_slice, &self.mqa_kv_slab, ac.v_off, mqa_kv[dst_off .. dst_off + k_row_bytes]);
            dst_off += k_row_bytes;
            try copyChunkedD2H(self.dev, &self.snap_stg, stg_slice, &self.mqa_kv_slab, ac.k_idx_off, mqa_kv[dst_off .. dst_off + kidx_row_bytes]);
            dst_off += kidx_row_bytes;
        }
    }

    // 4. Optional MTP layer KV rows (`0..pos-1`) + `mtp_prev_tail` readout vector
    var mtp_kv: []u8 = &.{};
    errdefer if (mtp_kv.len > 0) {
        std.crypto.secureZero(u8, mtp_kv);
        allocator.free(mtp_kv);
    };
    var mtp_prev_tail: []u8 = &.{};
    errdefer if (mtp_prev_tail.len > 0) {
        std.crypto.secureZero(u8, mtp_prev_tail);
        allocator.free(mtp_prev_tail);
    };
    var snap_mtp_pos: u32 = 0;
    var snap_mtp_ready: bool = false;
    if (self.mtp) |*mw| {
        if (self.mtp_ready and self.pos > 0 and self.mtp_pos >= self.pos - 1) {
            snap_mtp_pos = self.pos - 1;
            snap_mtp_ready = true;
            const mk_bytes: usize = @as(usize, snap_mtp_pos) * MQA_KV_DIM * 2;
            const mkidx_bytes: usize = @as(usize, snap_mtp_pos) * DSA_HD * 2;
            const m_total: usize = mk_bytes * 2 + mkidx_bytes;
            if (m_total > 0) {
                mtp_kv = try allocator.alloc(u8, m_total);
                try copyChunkedD2H(self.dev, &self.snap_stg, stg_slice, &self.mtp_kv_slab, mw.kv_cache.k_off, mtp_kv[0..mk_bytes]);
                try copyChunkedD2H(self.dev, &self.snap_stg, stg_slice, &self.mtp_kv_slab, mw.kv_cache.v_off, mtp_kv[mk_bytes .. mk_bytes * 2]);
                try copyChunkedD2H(self.dev, &self.snap_stg, stg_slice, &self.mtp_kv_slab, mw.kv_cache.k_idx_off, mtp_kv[mk_bytes * 2 .. m_total]);
            }
            const tail_bytes: usize = @as(usize, DIM) * 2;
            mtp_prev_tail = try allocator.alloc(u8, tail_bytes);
            try self.dev.copySync(&self.snap_stg, 0, &self.vram_scratch, self.sl.mtp_prev_tail, tail_bytes, STEP_TIMEOUT_NS);
            hal.nv_memory.cpuFullFence();
            @memcpy(mtp_prev_tail, stg_slice[0..tail_bytes]);
        }
    }

    return .{
        .tokens = toks_copy,
        .pos = self.pos,
        .gdp_state = gdp_state,
        .gdp_conv = gdp_conv,
        .mqa_kv = mqa_kv,
        .mtp_kv = mtp_kv,
        .mtp_prev_tail = mtp_prev_tail,
        .mtp_pos = snap_mtp_pos,
        .mtp_ready = snap_mtp_ready,
    };
}

/// Restore recurrent GDP + Sparse MQA KV/indexer state from a captured `PrefixSnapshot`.
pub fn restorePrefixSnapshot(self: *Mistral5Nv, snap: *const PrefixSnapshot) !void {
    if (self.isDeviceFaulted()) return error.DeviceFaulted;
    if (snap.pos > self.max_ctx) return error.ContextOverflow;
    if (snap.tokens.len != snap.pos) return error.InvalidSnapshot;
    const exp_gdp_s: usize = @intCast(self.gdp_state_bank_bytes);
    const exp_gdp_c: usize = @intCast(self.gdp_conv_bank_bytes);
    const k_row_bytes: usize = @as(usize, snap.pos) * MQA_KV_DIM * 2;
    const kidx_row_bytes: usize = @as(usize, snap.pos) * DSA_HD * 2;
    const exp_mqa: usize = self.num_mqa * (k_row_bytes * 2 + kidx_row_bytes);
    const stg_slice = self.snap_stg.hostSlice().?;
    if (snap.gdp_state.len != exp_gdp_s or snap.gdp_conv.len != exp_gdp_c or snap.mqa_kv.len != exp_mqa) {
        return error.InvalidSnapshot;
    }
    if (exp_gdp_s > stg_slice.len or exp_gdp_c > stg_slice.len) return error.SnapshotStagingTooSmall;

    try self.dev.drainAll(STEP_TIMEOUT_NS);
    self.poisoned = true;

    // 1. GDP recurrent states -> Bank 0
    @memcpy(stg_slice[0..snap.gdp_state.len], snap.gdp_state);
    hal.nv_memory.cpuStoreFence();
    try self.dev.copySync(&self.gdp_state_slab, 0, &self.snap_stg, 0, snap.gdp_state.len, STEP_TIMEOUT_NS);

    // 2. GDP conv states -> Bank 0
    @memcpy(stg_slice[0..snap.gdp_conv.len], snap.gdp_conv);
    hal.nv_memory.cpuStoreFence();
    try self.dev.copySync(&self.gdp_conv_slab, 0, &self.snap_stg, 0, snap.gdp_conv.len, STEP_TIMEOUT_NS);

    const copyChunkedH2D = struct {
        fn f(dev: *hal.Device, stg: *hal.buffer.Buffer, stg_s: []u8, dst: *hal.buffer.Buffer, dst_off: u64, src: []const u8) !void {
            var off: usize = 0;
            while (off < src.len) {
                const take = @min(src.len - off, stg_s.len);
                @memcpy(stg_s[0..take], src[off .. off + take]);
                hal.nv_memory.cpuStoreFence();
                try dev.copySync(dst, dst_off + off, stg, 0, take, STEP_TIMEOUT_NS);
                off += take;
            }
        }
    }.f;

    // 3. Active MQA K, V, K_idx rows
    if (snap.pos > 0) {
        var src_off: usize = 0;
        for (0..self.num_mqa) |ai| {
            const ac = &self.mqa_caches[ai];
            try copyChunkedH2D(self.dev, &self.snap_stg, stg_slice, &self.mqa_kv_slab, ac.k_off, snap.mqa_kv[src_off .. src_off + k_row_bytes]);
            src_off += k_row_bytes;
            try copyChunkedH2D(self.dev, &self.snap_stg, stg_slice, &self.mqa_kv_slab, ac.v_off, snap.mqa_kv[src_off .. src_off + k_row_bytes]);
            src_off += k_row_bytes;
            try copyChunkedH2D(self.dev, &self.snap_stg, stg_slice, &self.mqa_kv_slab, ac.k_idx_off, snap.mqa_kv[src_off .. src_off + kidx_row_bytes]);
            src_off += kidx_row_bytes;
        }
    }

    // 4. Optional MTP KV + readout tail restore
    self.mtp_pos = 0;
    self.mtp_ready = false;
    if (self.mtp) |*mw| {
        const tail_bytes: usize = @as(usize, DIM) * 2;
        const mk_bytes: usize = @as(usize, snap.mtp_pos) * MQA_KV_DIM * 2;
        const mkidx_bytes: usize = @as(usize, snap.mtp_pos) * DSA_HD * 2;
        const exp_mk: usize = mk_bytes * 2 + mkidx_bytes;
        if (snap.mtp_ready and snap.mtp_prev_tail.len == tail_bytes and snap.mtp_kv.len == exp_mk and snap.mtp_pos <= self.max_ctx) {
            if (exp_mk > 0) {
                try copyChunkedH2D(self.dev, &self.snap_stg, stg_slice, &self.mtp_kv_slab, mw.kv_cache.k_off, snap.mtp_kv[0..mk_bytes]);
                try copyChunkedH2D(self.dev, &self.snap_stg, stg_slice, &self.mtp_kv_slab, mw.kv_cache.v_off, snap.mtp_kv[mk_bytes .. mk_bytes * 2]);
                try copyChunkedH2D(self.dev, &self.snap_stg, stg_slice, &self.mtp_kv_slab, mw.kv_cache.k_idx_off, snap.mtp_kv[mk_bytes * 2 .. exp_mk]);
            }
            @memcpy(stg_slice[0..tail_bytes], snap.mtp_prev_tail);
            hal.nv_memory.cpuStoreFence();
            try self.dev.copySync(&self.vram_scratch, self.sl.mtp_prev_tail, &self.snap_stg, 0, tail_bytes, STEP_TIMEOUT_NS);
            self.mtp_pos = snap.mtp_pos;
            self.mtp_ready = true;
        }
    }

    // Ensure zero_lat is zeroed in VRAM before clearing poisoned
    try self.dev.copySync(&self.vram_scratch, self.sl.zero_lat, &self.zero_stg, 0, @as(u64, MOE_LATENT) * 4, STEP_TIMEOUT_NS);
    self.pos = snap.pos;
    self.active_bank = 0;
    self.poisoned = false;
}
