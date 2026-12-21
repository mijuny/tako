//! Shared Qwen4-35B-A3B Architecture Constants, Weight Types, PLE Mmap Table & Loaders.
//!
//! Used by both `qwen4_nv.zig` (NVIDIA RM/UVM) and `qwen4_amd.zig` (AMD KFD/AQL), and
//! re-exported from `qwen4_nv.zig` so Apple AGX and server callers stay 100% unchanged.

const std = @import("std");
const linux = std.os.linux;
const safetensors = @import("../safetensors.zig");
const weights_mod = @import("../weights.zig");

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

/// 128-shard mmap'd PLE (Per-Layer Embedding) n-gram lookup table shared across NVIDIA & AMD.
pub const PleShardMmap = struct {
    w_ptr: [*]align(1) const u32 = undefined,
    s_ptr: [*]align(1) const u16 = undefined,
    b_ptr: [*]align(1) const u16 = undefined,
};

pub const PleMmapTable = struct {
    allocator: std.mem.Allocator,
    mapped_files: std.ArrayListUnmanaged(safetensors.SafetensorsFile) = .empty,
    shards: [PLE_SHARDS]PleShardMmap = undefined,
    mults: [3]i64 = undefined,
    sizes: [PLE_HEADS]i64 = undefined,
    offsets: [PLE_HEADS]i64 = undefined,
    weight_scale: f32 = 1.0,
    skip_madvise: bool = false,

    const MADV_RANDOM: u32 = 1;
    const MADV_WILLNEED: u32 = 3;
    const MADV_HUGEPAGE: u32 = 14;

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

    pub fn deinit(self: *PleMmapTable) void {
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
    pub fn lookupBatchStaged(
        self: *const PleMmapTable,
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
        const page_sz: usize = std.heap.pageSize();
        const page_mask: usize = ~(page_sz - 1);

        var coords_sid: [MAX_BATCH][PLE_HEADS]u16 = undefined;
        var coords_rin: [MAX_BATCH][PLE_HEADS]u32 = undefined;

        for (0..S) |t| {
            const t0: i64 = @intCast(out_hist[2 + t]);
            const t1: i64 = @intCast(out_hist[1 + t]);
            const t2_raw = out_hist[0 + t];
            const t2: i64 = @intCast(if (out_hist[1 + t] == eos) eos else t2_raw);

            const m0 = t0 *% self.mults[0];
            const m1 = t1 *% self.mults[1];
            const h2: u64 = @bitCast(m0 ^ m1);
            const h3: u64 = @bitCast((m0 ^ m1) ^ (t2 *% self.mults[2]));

            for (0..PLE_HEADS) |h| {
                const hval = if (h < 8) h2 else h3;
                const global_row = @as(u64, @intCast(self.offsets[h])) + (hval % @as(u64, @intCast(self.sizes[h])));
                const sid: usize = @intCast(global_row / PLE_ROWS_PER_SHARD);
                const r_in: usize = @intCast(global_row % PLE_ROWS_PER_SHARD);
                coords_sid[t][h] = @intCast(sid);
                coords_rin[t][h] = @intCast(r_in);

                if (!self.skip_madvise and S > 1) {
                    const sh = self.shards[sid];
                    const w_start = @intFromPtr(sh.w_ptr + r_in * 16);
                    const wa = w_start & page_mask;
                    const s_start = @intFromPtr(sh.s_ptr + r_in * 4);
                    const sa = s_start & page_mask;
                    const b_start = @intFromPtr(sh.b_ptr + r_in * 4);
                    const ba = b_start & page_mask;
                    _ = linux.madvise(@ptrFromInt(wa), (((w_start + 63) & page_mask) - wa) + page_sz, MADV_WILLNEED);
                    _ = linux.madvise(@ptrFromInt(sa), (((s_start + 7) & page_mask) - sa) + page_sz, MADV_WILLNEED);
                    _ = linux.madvise(@ptrFromInt(ba), (((b_start + 7) & page_mask) - ba) + page_sz, MADV_WILLNEED);
                }
            }
        }

        for (0..S) |t| {
            const out_row = dst_bf16 + t * DIM;
            for (0..PLE_HEADS) |h| {
                dequantHead(self.shards[coords_sid[t][h]], coords_rin[t][h], ws, out_row + h * PLE_HEAD_DIM);
            }
        }
        return next_prev;
    }
};
