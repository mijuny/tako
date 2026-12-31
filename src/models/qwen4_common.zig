//! Shared Qwen4-35B-A3B Architecture Constants, Weight Types, PLE Mmap Table & Loaders.
//!
//! Used by both `qwen4_nv.zig` (NVIDIA RM/UVM) and `qwen4_amd.zig` (AMD KFD/AQL), and
//! re-exported from `qwen4_nv.zig` so Apple AGX and server callers stay 100% unchanged.

const std = @import("std");
const linux = std.os.linux;
const safetensors = @import("../safetensors.zig");
const weights_mod = @import("../tensor_io.zig");
const pool_mod = @import("../kernels/cpu/futex_pool.zig");

pub const DIM: u32 = 2048;
pub const HC_COUNT: u32 = 4;
pub const HC_DIM: u32 = DIM * HC_COUNT; // 8192
pub const HC_LOWRANK: u32 = 256;
pub const NUM_LAYERS: usize = 40;
pub const NUM_GDN_LAYERS: usize = 30;
pub const NUM_ATTN_LAYERS: usize = 10;

pub const GDN_NK: u32 = 16;
pub const GDN_NV: u32 = 32;
pub const GDN_DK: u32 = 128;
pub const GDN_DV: u32 = 128;
pub const GDN_KEY_DIM: u32 = GDN_NK * GDN_DK; // 2048
pub const GDN_VAL_DIM: u32 = GDN_NV * GDN_DV; // 4096
pub const GDN_CONV_DIM: u32 = GDN_KEY_DIM * 2 + GDN_VAL_DIM; // 8192

pub const ATTN_NH: u32 = 16;
pub const ATTN_NKV: u32 = 2;
pub const ATTN_HD: u32 = 256;
pub const ATTN_Q_DIM: u32 = ATTN_NH * ATTN_HD; // 4096
pub const ATTN_QG_DIM: u32 = ATTN_Q_DIM * 2; // 8192
pub const ATTN_KV_DIM: u32 = ATTN_NKV * ATTN_HD; // 512

pub const NUM_EXPERTS: u32 = 256;
pub const TOP_K: u32 = 8;
pub const MOE_INTER: u32 = 512;
pub const SHARED_INTER: u32 = 512;
pub const VOCAB: u32 = 248320;
pub const EOS_TOKEN_ID: u32 = 248044;
pub const RMS_EPS: f32 = 1e-6;
pub const ROPE_THETA: f32 = 10_000_000.0;
pub const MAX_BATCH: u32 = 512;
pub const MTP_SPEC_BATCH: u32 = 2;
pub const MAX_CANDS: u32 = 512;

pub const PLE_SHARDS: usize = 128;
pub const PLE_ROWS_PER_SHARD: u64 = 1250028;
pub const PLE_HEADS: usize = 16;
pub const PLE_HEAD_DIM: usize = 128;

pub const QuantLinear = struct {
    w: u64 = 0,
    s: u64 = 0,
    b: u64 = 0,
};

pub const HcWeights = struct {
    hc_norm: u64 = 0,
    down: QuantLinear = .{},
    up: QuantLinear = .{},
    inject: QuantLinear = .{},
};

pub const PleWeights = struct {
    key_proj: QuantLinear = .{},
    value_proj: QuantLinear = .{},
    norm_key: u64 = 0,
    norm_query: u64 = 0,
    norm_conv: u64 = 0,
    conv1d_w: u64 = 0,
};

pub const StepResult = struct {
    next_tok: u32,
    max_logit: f32,
    dispatches: u32,
};

pub const VerifyDraftResult = struct {
    tok0: u32,
    tok1: u32,
    logit0: f32,
    logit1: f32,
    spec_next_draft: u32,
    dispatches: u32,
};

pub const VerifyS4Result = struct {
    toks: [4]u32,
    logits: [4]f32,
    dispatches: u32,
};

pub const S4NextAction = enum { finish, observe, draft1 };

/// 6-bucket SDPA split-KV schedule shared by NVIDIA RTX (`qwen4_nv.zig`) and AMD RDNA 4 (`qwen4_amd.zig`).
pub fn splitBucket6(p: u32) usize {
    if (p >= 32768) return 5;
    if (p >= 8192) return 4;
    if (p >= 2048) return 3;
    if (p >= 768) return 2;
    if (p >= 256) return 1;
    return 0;
}

pub fn bucketNumSplits6(bk: usize, S: u32, max_split_slots: u32) u32 {
    if (bk == 0 or S > max_split_slots / 2) return 1;
    const want: u32 = switch (bk) {
        1 => 8,
        2 => 16,
        3 => 32,
        4 => 64,
        else => 128,
    };
    const cap: u32 = @min(@as(u32, 128), max_split_slots / @max(S, 1));
    return @max(@as(u32, 1), @min(want, cap));
}

/// 8-bucket SDPA split-KV schedule shared by Apple AGX (`qwen4_agx.zig`) and Intel Xe3 (`intel/qwen4_layout.zig`).
pub fn splitBucket8(pos: u32) usize {
    if (pos < 256) return 0;
    if (pos < 1024) return 1;
    if (pos < 4096) return 2;
    if (pos < 8192) return 3;
    if (pos < 16384) return 4;
    if (pos < 32768) return 5;
    if (pos < 65536) return 6;
    return 7;
}

pub fn bucketNumSplits8(bk: usize, S: u32, max_split_slots: u32) u32 {
    const base = ([_]u32{ 1, 8, 16, 32, 48, 64, 96, 128 })[@min(bk, 7)];
    return if (S > 1) @min(base, max_split_slots / S) else base;
}

pub fn shouldFoldOne(name: []const u8) bool {
    return std.mem.endsWith(u8, name, ".hc_norm.weight") or
        std.mem.endsWith(u8, name, ".ple.norm_key.weight") or
        std.mem.endsWith(u8, name, ".ple.norm_query.weight") or
        std.mem.endsWith(u8, name, ".ple.norm_conv.weight") or
        std.mem.endsWith(u8, name, ".self_attn.q_norm.weight") or
        std.mem.endsWith(u8, name, ".self_attn.k_norm.weight") or
        std.mem.endsWith(u8, name, "pre_fc_norm_embedding.weight") or
        std.mem.endsWith(u8, name, "pre_fc_norm_hidden.weight");
}

pub fn loadQuantChecked(store: anytype, comptime fmt: []const u8, args: anytype, M: u64, K: u64, bits: u64, group_size: u64) !QuantLinear {
    var b1: [256]u8 = undefined;
    var b2: [256]u8 = undefined;
    const p = try std.fmt.bufPrint(&b1, fmt, args);
    const wt = try store.require(try std.fmt.bufPrint(&b2, "{s}.weight", .{p}));
    const st = try store.require(try std.fmt.bufPrint(&b2, "{s}.scales", .{p}));
    const bt = try store.require(try std.fmt.bufPrint(&b2, "{s}.biases", .{p}));

    const exp_w = M * (K * bits / 8);
    const exp_sb = M * (K / group_size) * 2;
    if (wt.bytes != exp_w or st.bytes != exp_sb or bt.bytes != exp_sb) {
        return error.TensorShapeMismatch;
    }
    return .{ .w = wt.addr, .s = st.addr, .b = bt.addr };
}

pub fn loadFoldedNormChecked(store: anytype, comptime fmt: []const u8, args: anytype, elems: u64) !u64 {
    const t = try store.requireFmt(fmt, args);
    if (!t.folded_one) return error.ExpectedFoldedNorm;
    if (!std.mem.eql(u8, t.dtype, "BF16")) return error.TensorDtypeMismatch;
    if (t.bytes != elems * 2) return error.TensorShapeMismatch;
    return t.addr;
}

pub fn requireBf16ShapeChecked(
    store: anytype,
    comptime fmt: []const u8,
    args: anytype,
    expected_shape: []const u64,
) !u64 {
    const t = try store.requireFmt(fmt, args);
    if (!std.mem.eql(u8, t.dtype, "BF16")) return error.TensorDtypeMismatch;
    if (t.ndim != expected_shape.len) return error.TensorShapeMismatch;
    var elems: u64 = 1;
    for (expected_shape, 0..) |dim, d| {
        if (t.shape[d] != dim) return error.TensorShapeMismatch;
        elems *= dim;
    }
    if (t.bytes != elems * 2) return error.TensorShapeMismatch;
    return t.addr;
}

pub fn requireBf16ElemsChecked(store: anytype, comptime fmt: []const u8, args: anytype, expected_elems: u64) !u64 {
    const t = try store.requireFmt(fmt, args);
    if (!std.mem.eql(u8, t.dtype, "BF16") or t.bytes != expected_elems * 2) return error.TensorShapeMismatch;
    return t.addr;
}

pub fn loadHc(store: anytype, comptime prefix_fmt: []const u8, args: anytype, has_inject: bool) !HcWeights {
    var b1: [256]u8 = undefined;
    const p = try std.fmt.bufPrint(&b1, prefix_fmt, args);
    return .{
        .hc_norm = try loadFoldedNormChecked(store, "{s}.hc_norm.weight", .{p}, HC_DIM),
        .down = try loadQuantChecked(store, "{s}.input_mix_weight_down", .{p}, HC_LOWRANK, HC_DIM, 8, 64),
        .up = try loadQuantChecked(store, "{s}.input_mix_weight_up", .{p}, HC_DIM, HC_LOWRANK, 8, 64),
        .inject = if (has_inject) try loadQuantChecked(store, "{s}.block_inject_weight", .{p}, HC_COUNT, HC_DIM, 8, 64) else .{},
    };
}

/// Shared hyper-connection loader for UMA backends (`agx`/`intel`) whose weight stores carry `group_size`.
pub fn loadHcWeights(comptime Mod: type, store: anytype, comptime fmt: []const u8, args: anytype, has_inject: bool) !Mod.HcWeights {
    var buf: [256]u8 = undefined;
    const p = try std.fmt.bufPrint(&buf, fmt, args);
    var hc: Mod.HcWeights = .{
        .hc_norm = try Mod.loadNormChecked(store, "{s}.hc_norm.weight", .{p}, HC_DIM),
        .down = try Mod.loadQuantChecked(store, "{s}.input_mix_weight_down", .{p}, HC_LOWRANK, HC_DIM, 8, 64),
        .up = try Mod.loadQuantChecked(store, "{s}.input_mix_weight_up", .{p}, HC_DIM, HC_LOWRANK, 8, 64),
    };
    if (has_inject) hc.inject = try Mod.loadQuantChecked(store, "{s}.block_inject_weight", .{p}, HC_COUNT, HC_DIM, 8, 64);
    return hc;
}

/// 128-shard mmap'd PLE (Per-Layer Embedding) n-gram lookup table shared across NVIDIA & AMD.
pub const PleShardMmap = struct {
    w_ptr: [*]align(1) const u32 = undefined,
    s_ptr: [*]align(1) const u16 = undefined,
    b_ptr: [*]align(1) const u16 = undefined,
};

pub const PLE_PAGEIN_DEFAULT_THREADS: usize = 32;
pub const PLE_PAGEIN_MAX_THREADS: usize = 32;
// S >= 16 always uses PlePageInPool; 1 < S < 16 stays serial while warm and switches to the pool for 64 rounds on major faults.
pub const PLE_PAGEIN_MIN_BATCH: usize = 16;

const PlePageInCtx = struct {
    shards: *const [PLE_SHARDS]PleShardMmap = undefined,
    coords_sid: []const u16 = &.{},
    coords_rin: []const u32 = &.{},
    page_mask: usize = ~@as(usize, 4095),
    chunk: u32 = 1,
    cursor: std.atomic.Value(u32) align(64) = .init(0),
};

inline fn touchSpan(addr: usize, len: usize, page_mask: usize) void {
    const first: *const volatile u8 = @ptrFromInt(addr);
    _ = first.*;
    const last_addr = addr + len - 1;
    if ((addr & page_mask) != (last_addr & page_mask)) {
        const last: *const volatile u8 = @ptrFromInt(last_addr);
        _ = last.*;
    }
}

fn runPageInWork(st: *PlePageInCtx) void {
    const total_items: u32 = @intCast(st.coords_sid.len * 3);
    const chunk = st.chunk;
    const page_mask = st.page_mask;
    const shards = st.shards;

    while (true) {
        const start = st.cursor.fetchAdd(chunk, .monotonic);
        if (start >= total_items) break;
        const end = @min(start + chunk, total_items);
        for (start..end) |item| {
            const idx = item / 3;
            const sh = shards[st.coords_sid[idx]];
            const r_in: usize = st.coords_rin[idx];
            switch (item % 3) {
                0 => touchSpan(@intFromPtr(sh.w_ptr + r_in * 16), 64, page_mask),
                1 => touchSpan(@intFromPtr(sh.s_ptr + r_in * 4), 8, page_mask),
                else => touchSpan(@intFromPtr(sh.b_ptr + r_in * 4), 8, page_mask),
            }
        }
    }
}

const PlePageInPool = pool_mod.TwoPhasePool(PlePageInCtx, runPageInWork, null, null, .{
    .inter_layer_spins = 0,
    .barrier_spins = 0,
    .pin_p_cores = false,
});

pub const PleMmapTable = struct {
    allocator: std.mem.Allocator,
    mapped_files: std.ArrayListUnmanaged(safetensors.SafetensorsFile) = .empty,
    shards: [PLE_SHARDS]PleShardMmap = undefined,
    mults: [3]i64 = undefined,
    sizes: [PLE_HEADS]i64 = undefined,
    offsets: [PLE_HEADS]i64 = undefined,
    weight_scale: f32 = 1.0,
    skip_madvise: bool = false,
    pagein_pool: ?PlePageInPool = null,
    pagein_threads: usize = PLE_PAGEIN_DEFAULT_THREADS,
    pagein_pool_failed: bool = false,
    parallel_left: u32 = 0,

    const MADV_RANDOM: u32 = 1;
    const MADV_HUGEPAGE: u32 = 14;

    inline fn majorFaults(who: i32) isize {
        var ru: linux.rusage = undefined;
        const rc = linux.getrusage(who, &ru);
        if (@as(isize, @bitCast(rc)) < 0) return 0;
        return ru.majflt;
    }

    const EXPECTED_W_BYTES: usize = PLE_ROWS_PER_SHARD * 16 * 4;
    const EXPECTED_SB_BYTES: usize = PLE_ROWS_PER_SHARD * 4 * 2;

    pub fn initFromStore(allocator: std.mem.Allocator, model_dir: []const u8, store: anytype, skip_madvise: bool) !PleMmapTable {
        const mult_t = try store.require("language_model.model.layers.1.ple.ple_embedding.layer_multipliers");
        const size_t = try store.require("language_model.model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes");
        const off_t = try store.require("language_model.model.layers.1.ple.ple_embedding.ngram_heads_offsets");
        const ws_t = try store.require("language_model.model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale");
        const StoreT = @typeInfo(@TypeOf(store)).pointer.child;
        const mult_b = if (@hasDecl(StoreT, "hostPtr")) try store.hostPtr(mult_t) else try store.hostSlice(mult_t);
        const size_b = if (@hasDecl(StoreT, "hostPtr")) try store.hostPtr(size_t) else try store.hostSlice(size_t);
        const off_b = if (@hasDecl(StoreT, "hostPtr")) try store.hostPtr(off_t) else try store.hostSlice(off_t);
        const ws_b = if (@hasDecl(StoreT, "hostPtr")) try store.hostPtr(ws_t) else try store.hostSlice(ws_t);
        return initFromMetadata(allocator, model_dir, mult_b, size_b, off_b, ws_b, skip_madvise);
    }

    pub fn initFromMetadata(
        allocator: std.mem.Allocator,
        model_dir: []const u8,
        mult_b: []const u8,
        size_b: []const u8,
        off_b: []const u8,
        ws_b: []const u8,
        skip_madvise: bool,
    ) !PleMmapTable {
        const idx_path = try std.fmt.allocPrint(allocator, "{s}/model.safetensors.index.json", .{model_dir});
        defer allocator.free(idx_path);
        const idx_bytes = try weights_mod.readAllFileLinux(allocator, idx_path);
        defer allocator.free(idx_bytes);

        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, idx_bytes, .{});
        defer parsed.deinit();
        const root_obj = switch (parsed.value) {
            .object => |o| o,
            else => return error.InvalidModelIndex,
        };
        const wmap = switch (root_obj.get("weight_map") orelse return error.InvalidModelIndex) {
            .object => |o| o,
            else => return error.InvalidModelIndex,
        };

        var ple_files_set = std.StringHashMap(void).init(allocator);
        defer ple_files_set.deinit();
        var it = wmap.iterator();
        while (it.next()) |e| {
            if (std.mem.indexOf(u8, e.key_ptr.*, ".ngram_embedding.shards.") != null) {
                const sname = switch (e.value_ptr.*) {
                    .string => |s| s,
                    else => return error.InvalidModelIndex,
                };
                try ple_files_set.put(sname, {});
            }
        }

        var self: PleMmapTable = .{ .allocator = allocator, .skip_madvise = skip_madvise };
        errdefer self.deinit();

        var seen_w = [_]bool{false} ** PLE_SHARDS;
        var seen_s = [_]bool{false} ** PLE_SHARDS;
        var seen_b = [_]bool{false} ** PLE_SHARDS;

        var fit = ple_files_set.keyIterator();
        while (fit.next()) |sname_ptr| {
            const full = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ model_dir, sname_ptr.* });
            defer allocator.free(full);
            try self.mapped_files.ensureUnusedCapacity(allocator, 1);
            const sf = try safetensors.SafetensorsFile.open(allocator, full);
            _ = linux.madvise(@constCast(sf.mapped.ptr), sf.mapped.len, MADV_RANDOM);
            _ = linux.madvise(@constCast(sf.mapped.ptr), sf.mapped.len, MADV_HUGEPAGE);
            self.mapped_files.appendAssumeCapacity(sf);
            const sf_ref = &self.mapped_files.items[self.mapped_files.items.len - 1];

            for (sf_ref.tensors) |t| {
                const mapped_val = wmap.get(t.name) orelse continue;
                const mapped_fname = switch (mapped_val) {
                    .string => |s| s,
                    else => continue,
                };
                if (!std.mem.eql(u8, mapped_fname, sname_ptr.*)) continue;
                const needle = ".ngram_embedding.shards.";
                const pos = std.mem.indexOf(u8, t.name, needle) orelse continue;
                const rest = t.name[pos + needle.len ..];
                const dot = std.mem.indexOfScalar(u8, rest, '.') orelse continue;
                const sid = try std.fmt.parseInt(usize, rest[0..dot], 10);
                if (sid >= PLE_SHARDS) return error.InvalidPleShard;
                const field = rest[dot + 1 ..];
                const bytes = sf_ref.tensorBytes(t);
                if (std.mem.eql(u8, field, "weight")) {
                    if (bytes.len != EXPECTED_W_BYTES or seen_w[sid]) return error.InvalidPleShard;
                    self.shards[sid].w_ptr = @ptrCast(bytes.ptr);
                    seen_w[sid] = true;
                } else if (std.mem.eql(u8, field, "scales")) {
                    if (bytes.len != EXPECTED_SB_BYTES or seen_s[sid]) return error.InvalidPleShard;
                    self.shards[sid].s_ptr = @ptrCast(bytes.ptr);
                    seen_s[sid] = true;
                } else if (std.mem.eql(u8, field, "biases")) {
                    if (bytes.len != EXPECTED_SB_BYTES or seen_b[sid]) return error.InvalidPleShard;
                    self.shards[sid].b_ptr = @ptrCast(bytes.ptr);
                    seen_b[sid] = true;
                }
            }
        }
        for (0..PLE_SHARDS) |i| {
            if (!seen_w[i] or !seen_s[i] or !seen_b[i]) return error.MissingPleShard;
        }

        if (mult_b.len < 3 * 8 or size_b.len < PLE_HEADS * 8 or off_b.len < PLE_HEADS * 8 or ws_b.len < 2) {
            return error.InvalidPleMetadata;
        }
        const total_rows: u64 = @as(u64, PLE_SHARDS) * PLE_ROWS_PER_SHARD;
        for (0..3) |i| self.mults[i] = std.mem.readInt(i64, mult_b[i * 8 ..][0..8], .little);
        for (0..PLE_HEADS) |i| {
            self.sizes[i] = std.mem.readInt(i64, size_b[i * 8 ..][0..8], .little);
            self.offsets[i] = std.mem.readInt(i64, off_b[i * 8 ..][0..8], .little);
            if (self.sizes[i] <= 0 or self.offsets[i] < 0) return error.InvalidPleMetadata;
            const end_row = std.math.add(u64, @intCast(self.offsets[i]), @intCast(self.sizes[i])) catch return error.InvalidPleMetadata;
            if (end_row > total_rows) return error.InvalidPleMetadata;
        }
        self.weight_scale = weights_mod.bf16ToF32(std.mem.readInt(u16, ws_b[0..2], .little));
        if (!std.math.isFinite(self.weight_scale)) return error.InvalidPleMetadata;
        return self;
    }

    pub fn initPageInPool(self: *PleMmapTable, requested_threads: usize) !void {
        if (self.pagein_pool != null) return;
        const n_threads = if (requested_threads == 0) self.pagein_threads else requested_threads;
        self.pagein_pool = try PlePageInPool.init(self.allocator, n_threads, PLE_PAGEIN_MAX_THREADS, PLE_PAGEIN_DEFAULT_THREADS);
    }

    fn ensurePageInPool(self: *PleMmapTable) ?*PlePageInPool {
        if (self.pagein_pool) |*p| return p;
        if (self.pagein_pool_failed) return null;
        self.initPageInPool(0) catch {
            self.pagein_pool_failed = true;
            return null;
        };
        return if (self.pagein_pool) |*p| p else null;
    }

    fn pageInCoords(self: *PleMmapTable, coords_sid: []const u16, coords_rin: []const u32) void {
        if (coords_sid.len == 0) return;
        const pool = self.ensurePageInPool() orelse return;
        if (pool.num_threads <= 1) return;

        const page_sz: usize = std.heap.pageSize();
        const total_items: u32 = @intCast(coords_sid.len * 3);
        const n_threads: u32 = @intCast(pool.num_threads);
        const chunk: u32 = @max(@as(u32, 1), @min(@as(u32, 24), total_items / (n_threads * 4)));

        const st = pool.ctx();
        st.shards = &self.shards;
        st.coords_sid = coords_sid;
        st.coords_rin = coords_rin;
        st.page_mask = ~(page_sz - 1);
        st.chunk = chunk;
        st.cursor.store(0, .monotonic);

        pool.dispatch();

        st.coords_sid = &.{};
        st.coords_rin = &.{};
    }

    pub fn deinit(self: *PleMmapTable) void {
        if (self.pagein_pool) |*p| {
            p.deinit();
            self.pagein_pool = null;
        }
        for (self.mapped_files.items) |*f| f.deinit();
        self.mapped_files.clearAndFree(self.allocator);
    }

    inline fn dequantHead(sh: PleShardMmap, r_in: usize, ws: f32, dst_h: [*]u16) void {
        const w_row = sh.w_ptr + r_in * 16;
        const s_row = sh.s_ptr + r_in * 4;
        const b_row = sh.b_ptr + r_in * 4;
        for (0..4) |g| {
            const sc = weights_mod.bf16ToF32(s_row[g]) * ws;
            const bi = weights_mod.bf16ToF32(b_row[g]) * ws;
            for (0..4) |wi| {
                const packed_w = w_row[g * 4 + wi];
                const base_d = g * 32 + wi * 8;
                inline for (0..8) |ni| {
                    const nib: f32 = @floatFromInt((packed_w >> @intCast(ni * 4)) & 0xF);
                    dst_h[base_d + ni] = weights_mod.f32ToBf16(nib * sc + bi);
                }
            }
        }
    }

    /// Single-token PLE lookup (does not mutate caller's `prev`; returns next `[prev0, prev1]`).
    pub fn lookupSingle(self: *const PleMmapTable, tok: u32, prev: [2]u32, dst_bf16: [*]u16) [2]u32 {
        const eos = EOS_TOKEN_ID;
        const t0: i64 = @intCast(tok);
        const t1: i64 = @intCast(prev[1]);
        const t2: i64 = @intCast(if (prev[1] == eos) eos else prev[0]);

        const m0 = t0 *% self.mults[0];
        const m1 = t1 *% self.mults[1];
        const h2: u64 = @bitCast(m0 ^ m1);
        const h3: u64 = @bitCast((m0 ^ m1) ^ (t2 *% self.mults[2]));

        for (0..PLE_HEADS) |h| {
            const hval = if (h < 8) h2 else h3;
            const global_row = @as(u64, @intCast(self.offsets[h])) + (hval % @as(u64, @intCast(self.sizes[h])));
            const sid: usize = @intCast(global_row / PLE_ROWS_PER_SHARD);
            const r_in: usize = @intCast(global_row % PLE_ROWS_PER_SHARD);
            dequantHead(self.shards[sid], r_in, self.weight_scale, dst_bf16 + h * PLE_HEAD_DIM);
        }
        return .{ prev[1], tok };
    }

    /// Computes PLE embeddings for `tokens[0..S]` without mutating caller's committed `prev`.
    /// Writes full `[prev0, prev1, tokens...]` into `out_hist` and returns the next `[prev0, prev1]`.
    /// For `S >= PLE_PAGEIN_MIN_BATCH`, faults all required `w`/`s`/`b` pages in parallel via `PlePageInPool`;
    /// for `1 < S < PLE_PAGEIN_MIN_BATCH`, stays serial while warm and switches to `PlePageInPool` for 64 rounds
    /// whenever a serial read incurs >= 2 major faults (`ru_majflt`); then runs the exact serial `dequantHead`
    /// loop so output bytes are bit-identical.
    pub fn lookupBatchStaged(
        self: *PleMmapTable,
        tokens: []const u32,
        prev: [2]u32,
        out_hist: *[2 + MAX_BATCH]u32,
        dst_bf16: [*]u16,
    ) [2]u32 {
        const S = tokens.len;
        std.debug.assert(S >= 1 and S <= MAX_BATCH);
        out_hist[0] = prev[0];
        out_hist[1] = prev[1];
        for (tokens, 0..) |t, i| out_hist[2 + i] = t;
        const next_prev: [2]u32 = .{ out_hist[S], out_hist[S + 1] };

        const eos = EOS_TOKEN_ID;
        const ws = self.weight_scale;
        const total: usize = S * PLE_HEADS;

        var coords_sid: [MAX_BATCH * PLE_HEADS]u16 = undefined;
        var coords_rin: [MAX_BATCH * PLE_HEADS]u32 = undefined;

        for (0..S) |t| {
            const t0: i64 = @intCast(out_hist[2 + t]);
            const t1: i64 = @intCast(out_hist[1 + t]);
            const t2_raw = out_hist[0 + t];
            const t2: i64 = @intCast(if (out_hist[1 + t] == eos) eos else t2_raw);

            const m0 = t0 *% self.mults[0];
            const m1 = t1 *% self.mults[1];
            const h2: u64 = @bitCast(m0 ^ m1);
            const h3: u64 = @bitCast((m0 ^ m1) ^ (t2 *% self.mults[2]));

            const base = t * PLE_HEADS;
            for (0..PLE_HEADS) |h| {
                const hval = if (h < 8) h2 else h3;
                const global_row = @as(u64, @intCast(self.offsets[h])) + (hval % @as(u64, @intCast(self.sizes[h])));
                coords_sid[base + h] = @intCast(global_row / PLE_ROWS_PER_SHARD);
                coords_rin[base + h] = @intCast(global_row % PLE_ROWS_PER_SHARD);
            }
        }

        var probe_majflt: ?isize = null;
        if (S >= PLE_PAGEIN_MIN_BATCH) {
            self.pageInCoords(coords_sid[0..total], coords_rin[0..total]);
        } else if (S > 1) {
            if (self.parallel_left > 0) {
                self.parallel_left -= 1;
                const self_before = majorFaults(linux.rusage.SELF);
                self.pageInCoords(coords_sid[0..total], coords_rin[0..total]);
                if (majorFaults(linux.rusage.SELF) - self_before >= 2) {
                    self.parallel_left = 64;
                }
            } else {
                probe_majflt = majorFaults(linux.rusage.THREAD);
            }
        }

        for (0..S) |t| {
            const out_row = dst_bf16 + t * DIM;
            const base = t * PLE_HEADS;
            for (0..PLE_HEADS) |h| {
                dequantHead(self.shards[coords_sid[base + h]], coords_rin[base + h], ws, out_row + h * PLE_HEAD_DIM);
            }
        }
        if (probe_majflt) |before| {
            if (majorFaults(linux.rusage.THREAD) - before >= 2) {
                self.parallel_left = 64;
            }
        }
        return next_prev;
    }
};

test "PleMmapTable parallel batch page-in matches serial lookupSingle" {
    const alloc = std.testing.allocator;
    const ROWS_PER_SYNTH_SHARD: usize = 128;
    const UNALIGNED_OFF: usize = 5; // forces unaligned spans that straddle 4 KiB page boundaries
    const W_BYTES = ROWS_PER_SYNTH_SHARD * 16 * 4;
    const SB_BYTES = ROWS_PER_SYNTH_SHARD * 4 * 2;
    const SHARD_STRIDE = UNALIGNED_OFF + W_BYTES + SB_BYTES + SB_BYTES;

    const backing = try alloc.alloc(u8, PLE_HEADS * SHARD_STRIDE);
    defer alloc.free(backing);

    var prng = std.Random.DefaultPrng.init(0x51a7_c0de_2026_0001);
    const rng = prng.random();
    for (backing) |*byte| byte.* = rng.int(u8);

    // Ensure every bf16 scale/bias in the synthetic table is finite (exponent != 0xFF).
    for (0..PLE_HEADS) |sid| {
        const base = sid * SHARD_STRIDE + UNALIGNED_OFF;
        const sb_slice = backing[base + W_BYTES .. base + W_BYTES + 2 * SB_BYTES];
        var off: usize = 0;
        while (off < sb_slice.len) : (off += 2) {
            var val = std.mem.readInt(u16, sb_slice[off..][0..2], .little);
            if ((val & 0x7f80) == 0x7f80) val &= ~@as(u16, 0x0080);
            std.mem.writeInt(u16, sb_slice[off..][0..2], val, .little);
        }
    }

    var ple: PleMmapTable = .{
        .allocator = alloc,
        .mults = .{ 0x517cc1b727220a95, 0x2545f4914f6cdd1d, @bitCast(@as(u64, 0x9e3779b97f4a7c15)) },
        .weight_scale = 0.25,
        .pagein_threads = 4,
    };
    defer ple.deinit();

    for (0..PLE_HEADS) |h| {
        const base = h * SHARD_STRIDE + UNALIGNED_OFF;
        ple.shards[h] = .{
            .w_ptr = @ptrCast(backing.ptr + base),
            .s_ptr = @ptrCast(backing.ptr + base + W_BYTES),
            .b_ptr = @ptrCast(backing.ptr + base + W_BYTES + SB_BYTES),
        };
        ple.offsets[h] = @intCast(@as(u64, h) * PLE_ROWS_PER_SHARD);
        ple.sizes[h] = @intCast(ROWS_PER_SYNTH_SHARD);
    }
    for (PLE_HEADS..PLE_SHARDS) |sid| ple.shards[sid] = ple.shards[0];

    const batch_lens = [_]usize{ 1, 2, 8, PLE_PAGEIN_MIN_BATCH, 65 };
    const init_prev: [2]u32 = .{ EOS_TOKEN_ID, 42 };
    var out_hist: [2 + MAX_BATCH]u32 = undefined;

    // 1. Small warm batches (1, 2, 8) stay serial with parallel_left == 0; S = 2 also exercises the adaptive pool state.
    for (batch_lens) |S| {
        const tokens = try alloc.alloc(u32, S);
        defer alloc.free(tokens);
        for (tokens, 0..) |*tok, i| {
            tok.* = if (i % 13 == 5) EOS_TOKEN_ID else @intCast((i * 197 + 11) % VOCAB);
        }

        const ref_bf16 = try alloc.alloc(u16, S * DIM);
        defer alloc.free(ref_bf16);
        const par_bf16 = try alloc.alloc(u16, S * DIM);
        defer alloc.free(par_bf16);

        var ref_prev = init_prev;
        for (tokens, 0..) |tok, i| {
            ref_prev = ple.lookupSingle(tok, ref_prev, ref_bf16.ptr + i * DIM);
        }

        const par_prev = ple.lookupBatchStaged(tokens, init_prev, &out_hist, par_bf16.ptr);
        try std.testing.expectEqual(ref_prev, par_prev);
        try std.testing.expectEqual(init_prev[0], out_hist[0]);
        try std.testing.expectEqual(init_prev[1], out_hist[1]);
        try std.testing.expectEqualSlices(u32, tokens, out_hist[2 .. 2 + S]);
        try std.testing.expectEqualSlices(u16, ref_bf16, par_bf16);
        if (S < PLE_PAGEIN_MIN_BATCH) try std.testing.expect(ple.pagein_pool == null);
        if (S >= PLE_PAGEIN_MIN_BATCH) try std.testing.expect(ple.pagein_pool != null);

        if (S == 2) {
            // Exercise adaptive parallel state for S = 2: decrements parallel_left and uses PlePageInPool.
            ple.parallel_left = 2;
            const ad_prev = ple.lookupBatchStaged(tokens, init_prev, &out_hist, par_bf16.ptr);
            try std.testing.expectEqual(ref_prev, ad_prev);
            try std.testing.expectEqualSlices(u16, ref_bf16, par_bf16);
            try std.testing.expectEqual(@as(u32, 1), ple.parallel_left);
            try std.testing.expect(ple.pagein_pool != null);
            ple.parallel_left = 0;
            ple.pagein_pool.?.deinit();
            ple.pagein_pool = null;
        }
    }
}
