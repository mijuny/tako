//! Qwen4-35B-A3B Apple AGX model geometry, UMA weight slab store, mmap'd PLE table,
//! and strict tensor shape/dtype validators.

const std = @import("std");
const agx_dev = @import("../../hal/apple/agx_device.zig");
const capabilities = @import("../../hal/capabilities.zig");
const safetensors = @import("../../safetensors.zig");
const weights_mod = @import("../../weights.zig");
const q4_ane = @import("../qwen4_ane_prefill.zig");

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
pub const MAX_SPLIT_SLOTS: u32 = 128;
pub const ATTN_K_SUPER: u32 = 1024;
pub const MAX_BATCH: u32 = 512;
pub const MAX_MOE_TILES: u32 = 512; // >= 256 + (512 * 8) / 16
pub const MAX_CANDS: u32 = 512;
pub const MAX_SUPPORTED_CTX: u32 = 131_072;

pub const PLE_SHARDS: usize = 128;
pub const PLE_ROWS_PER_SHARD: u64 = 1250028;
pub const PLE_HEADS: usize = 16;
pub const PLE_HEAD_DIM: usize = 128;

const WEIGHT_SLAB_SIZE: u64 = 256 * 1024 * 1024;

pub const QuantLinear = struct {
    w: u64 = 0,
    s: u64 = 0,
    b: u64 = 0,
    group_size: u32 = 64,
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

pub const LayerWeights = struct {
    orig_idx: usize = 0,
    is_full_attn: bool = false,
    has_ple: bool = false,
    gdn_slot: usize = 0,
    attn_slot: usize = 0,

    attn_hc: HcWeights = .{},
    mlp_hc: HcWeights = .{},

    in_proj_qkv: QuantLinear = .{},
    in_proj_z: QuantLinear = .{},
    in_proj_a: QuantLinear = .{},
    in_proj_b: QuantLinear = .{},
    out_proj_gdn: QuantLinear = .{},
    gdn_conv_w: u64 = 0,
    gdn_A_log: u64 = 0,
    gdn_dt_bias: u64 = 0,
    gdn_norm_w: u64 = 0,

    q_proj: QuantLinear = .{},
    k_proj: QuantLinear = .{},
    v_proj: QuantLinear = .{},
    o_proj: QuantLinear = .{},
    q_norm: u64 = 0,
    k_norm: u64 = 0,

    router_w: u64 = 0,
    exp_gate: QuantLinear = .{},
    exp_up: QuantLinear = .{},
    exp_down: QuantLinear = .{},
    sh_gate: QuantLinear = .{},
    sh_up: QuantLinear = .{},
    sh_down: QuantLinear = .{},
    sh_expert_gate: QuantLinear = .{},
};

pub const MtpWeights = struct {
    pre_fc_norm_embedding: u64,
    pre_fc_norm_hidden: u64,
    fc_embedding: QuantLinear,
    fc_hidden: QuantLinear,
    layer: LayerWeights,
    final_mixer: HcWeights,
};

fn isFoldedOneNormTensor(name: []const u8) bool {
    inline for (.{
        ".hc_norm.weight",
        ".q_norm.weight",
        ".k_norm.weight",
        ".ple.norm_key.weight",
        ".ple.norm_query.weight",
        ".ple.norm_conv.weight",
        "mtp.pre_fc_norm_embedding.weight",
        "mtp.pre_fc_norm_hidden.weight",
    }) |sfx| {
        if (std.mem.endsWith(u8, name, sfx)) return true;
    }
    return false;
}

fn tensorWanted(name: []const u8, load_mtp: bool) bool {
    if (std.mem.startsWith(u8, name, "vision_tower.")) return false;
    if (std.mem.indexOf(u8, name, ".indexer.") != null) return false;
    if (std.mem.indexOf(u8, name, ".ngram_embedding.shards.") != null) return false;
    if (!load_mtp and std.mem.startsWith(u8, name, "mtp.")) return false;
    return true;
}

fn loadWeightMap(allocator: std.mem.Allocator, model_dir: []const u8) !std.json.Parsed(std.json.Value) {
    const idx_path = try std.fmt.allocPrint(allocator, "{s}/model.safetensors.index.json", .{model_dir});
    defer allocator.free(idx_path);
    const idx_bytes = try weights_mod.readAllFileLinux(allocator, idx_path);
    defer allocator.free(idx_bytes);
    return try std.json.parseFromSlice(std.json.Value, allocator, idx_bytes, .{});
}

fn extractWeightMap(root: std.json.Value) !std.json.ObjectMap {
    const root_obj = switch (root) {
        .object => |o| o,
        else => return error.InvalidModelIndex,
    };
    return switch (root_obj.get("weight_map") orelse return error.InvalidModelIndex) {
        .object => |o| o,
        else => return error.InvalidModelIndex,
    };
}

pub const TensorDtype = enum(u8) {
    bf16,
    u32,
    f32,
    other,

    fn fromSafetensors(s: []const u8) TensorDtype {
        if (std.mem.eql(u8, s, "BF16")) return .bf16;
        if (std.mem.eql(u8, s, "U32")) return .u32;
        if (std.mem.eql(u8, s, "F32")) return .f32;
        return .other;
    }
};

pub const TensorEntry = struct {
    va: u64,
    host_ptr: [*]u8,
    nbytes: u64,
    shape: [4]u64 = .{ 0, 0, 0, 0 },
    ndim: u8 = 0,
    dtype: TensorDtype = .other,
};

const SlabEntry = struct {
    buf: agx_dev.AgxBuffer,
    used: u64 = 0,
};

pub const AgxQ4WeightStore = struct {
    allocator: std.mem.Allocator,
    slabs: std.ArrayListUnmanaged(SlabEntry) = .empty,
    tensors: std.StringHashMapUnmanaged(TensorEntry) = .empty,
    names: std.ArrayListUnmanaged([]u8) = .empty,
    total_bytes: u64 = 0,

    pub fn deinit(self: *AgxQ4WeightStore, dev: *agx_dev.AgxDevice) void {
        for (self.slabs.items) |*s| dev.freeBuffer(&s.buf);
        self.slabs.deinit(self.allocator);
        for (self.names.items) |n| self.allocator.free(n);
        self.names.deinit(self.allocator);
        self.tensors.deinit(self.allocator);
        self.total_bytes = 0;
    }

    pub fn totalBytes(self: *const AgxQ4WeightStore) u64 {
        return self.total_bytes;
    }

    fn allocInSlab(self: *AgxQ4WeightStore, dev: *agx_dev.AgxDevice, nbytes: u64) !struct { va: u64, ptr: [*]u8 } {
        const aligned = std.mem.alignForward(u64, nbytes, 256);
        for (self.slabs.items) |*s| {
            if (s.used + aligned <= s.buf.size) {
                const off = s.used;
                s.used += aligned;
                return .{
                    .va = s.buf.gpu_va + off,
                    .ptr = s.buf.hostSlice().?.ptr + @as(usize, @intCast(off)),
                };
            }
        }
        const buf = try dev.allocBuffer(@max(WEIGHT_SLAB_SIZE, aligned), false, false, true);
        errdefer {
            var tmp = buf;
            dev.freeBuffer(&tmp);
        }
        try self.slabs.append(self.allocator, .{ .buf = buf, .used = aligned });
        self.total_bytes += buf.size;
        return .{ .va = buf.gpu_va, .ptr = buf.hostSlice().?.ptr };
    }

    pub fn loadFromDir(
        allocator: std.mem.Allocator,
        dev: *agx_dev.AgxDevice,
        model_dir: []const u8,
        load_mtp: bool,
    ) !AgxQ4WeightStore {
        const parsed = try loadWeightMap(allocator, model_dir);
        defer parsed.deinit();
        const wmap = try extractWeightMap(parsed.value);

        var files_set = std.StringHashMap(void).init(allocator);
        defer files_set.deinit();
        var it = wmap.iterator();
        while (it.next()) |e| {
            if (!tensorWanted(e.key_ptr.*, load_mtp)) continue;
            if (e.value_ptr.* == .string) try files_set.put(e.value_ptr.string, {});
        }

        var store: AgxQ4WeightStore = .{ .allocator = allocator };
        errdefer store.deinit(dev);

        var fit = files_set.keyIterator();
        while (fit.next()) |fname_ptr| {
            const full_path = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ model_dir, fname_ptr.* });
            defer allocator.free(full_path);
            var sf = try safetensors.SafetensorsFile.open(allocator, full_path);
            defer sf.deinit();

            for (sf.tensors) |meta| {
                const tname = meta.name;
                if (!tensorWanted(tname, load_mtp)) continue;
                const mapped = wmap.get(tname) orelse continue;
                if (mapped != .string or !std.mem.eql(u8, mapped.string, fname_ptr.*)) continue;

                const raw = sf.tensorBytes(meta);
                const loc = try store.allocInSlab(dev, raw.len);
                @memcpy(loc.ptr[0..raw.len], raw);

                if (isFoldedOneNormTensor(tname)) {
                    const dst_u16: [*]u16 = @ptrCast(@alignCast(loc.ptr));
                    for (0..raw.len / 2) |i| {
                        dst_u16[i] = weights_mod.f32ToBf16(1.0 + weights_mod.bf16ToF32(dst_u16[i]));
                    }
                }

                const owned = try allocator.dupe(u8, tname);
                var owned_in_list = false;
                errdefer if (!owned_in_list) allocator.free(owned);
                try store.names.append(allocator, owned);
                owned_in_list = true;

                var entry: TensorEntry = .{
                    .va = loc.va,
                    .host_ptr = loc.ptr,
                    .nbytes = raw.len,
                    .ndim = @intCast(@min(meta.shape.len, 4)),
                    .dtype = TensorDtype.fromSafetensors(meta.dtype),
                };
                for (0..entry.ndim) |d| entry.shape[d] = meta.shape[d];
                try store.tensors.put(allocator, owned, entry);
            }
        }
        capabilities.cpuStoreFence();
        return store;
    }

    pub fn require(self: *const AgxQ4WeightStore, name: []const u8) !TensorEntry {
        return self.tensors.get(name) orelse {
            std.debug.print("qwen4_agx: missing tensor '{s}'\n", .{name});
            return error.MissingTensor;
        };
    }

    pub fn requireFmt(self: *const AgxQ4WeightStore, comptime fmt: []const u8, args: anytype) !TensorEntry {
        var buf: [256]u8 = undefined;
        return self.require(try std.fmt.bufPrint(&buf, fmt, args));
    }

    pub fn hostSlice(entry: TensorEntry) []const u8 {
        return entry.host_ptr[0..@intCast(entry.nbytes)];
    }
};

const PleShardMmap = struct {
    w_ptr: [*]const u32 = undefined,
    s_ptr: [*]const u16 = undefined,
    b_ptr: [*]const u16 = undefined,
};

pub const PleMmapTable = struct {
    allocator: std.mem.Allocator,
    mapped_files: std.ArrayListUnmanaged(safetensors.SafetensorsFile) = .empty,
    shards: [PLE_SHARDS]PleShardMmap = undefined,
    mults: [3]i64 = undefined,
    sizes: [PLE_HEADS]i64 = undefined,
    offsets: [PLE_HEADS]i64 = undefined,
    weight_scale: f32 = 1.0,

    const EXPECTED_W_BYTES: usize = PLE_ROWS_PER_SHARD * 16 * 4;
    const EXPECTED_SB_BYTES: usize = PLE_ROWS_PER_SHARD * 4 * 2;

    pub fn init(allocator: std.mem.Allocator, model_dir: []const u8, store: *const AgxQ4WeightStore) !PleMmapTable {
        const parsed = try loadWeightMap(allocator, model_dir);
        defer parsed.deinit();
        const wmap = try extractWeightMap(parsed.value);

        var ple_files_set = std.StringHashMap(void).init(allocator);
        defer ple_files_set.deinit();
        var it = wmap.iterator();
        while (it.next()) |e| {
            if (std.mem.indexOf(u8, e.key_ptr.*, ".ngram_embedding.shards.") != null and e.value_ptr.* == .string) {
                try ple_files_set.put(e.value_ptr.string, {});
            }
        }

        var self: PleMmapTable = .{ .allocator = allocator };
        errdefer self.deinit();
        var seen = [_][3]bool{.{ false, false, false }} ** PLE_SHARDS;

        var fit = ple_files_set.keyIterator();
        while (fit.next()) |fname_ptr| {
            const full_path = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ model_dir, fname_ptr.* });
            defer allocator.free(full_path);
            var sf = try safetensors.SafetensorsFile.open(allocator, full_path);
            errdefer sf.deinit();

            for (sf.tensors) |meta| {
                const k = meta.name;
                const mapped = wmap.get(k) orelse continue;
                if (mapped != .string or !std.mem.eql(u8, mapped.string, fname_ptr.*)) continue;
                const marker = ".ngram_embedding.shards.";
                const p = std.mem.indexOf(u8, k, marker) orelse continue;
                const rest = k[p + marker.len ..];
                const dot = std.mem.indexOfScalar(u8, rest, '.') orelse continue;
                const sid = std.fmt.parseInt(usize, rest[0..dot], 10) catch continue;
                if (sid >= PLE_SHARDS) continue;
                const suffix = rest[dot + 1 ..];
                const raw = sf.tensorBytes(meta);
                if (std.mem.eql(u8, suffix, "weight")) {
                    if (seen[sid][0] or !std.mem.eql(u8, meta.dtype, "U32") or meta.shape.len != 2 or meta.shape[0] != PLE_ROWS_PER_SHARD or meta.shape[1] != 16 or raw.len != EXPECTED_W_BYTES) return error.InvalidPleShardSize;
                    self.shards[sid].w_ptr = @ptrCast(@alignCast(raw.ptr));
                    seen[sid][0] = true;
                } else if (std.mem.eql(u8, suffix, "scales")) {
                    if (seen[sid][1] or !std.mem.eql(u8, meta.dtype, "BF16") or meta.shape.len != 2 or meta.shape[0] != PLE_ROWS_PER_SHARD or meta.shape[1] != 4 or raw.len != EXPECTED_SB_BYTES) return error.InvalidPleShardSize;
                    self.shards[sid].s_ptr = @ptrCast(@alignCast(raw.ptr));
                    seen[sid][1] = true;
                } else if (std.mem.eql(u8, suffix, "biases")) {
                    if (seen[sid][2] or !std.mem.eql(u8, meta.dtype, "BF16") or meta.shape.len != 2 or meta.shape[0] != PLE_ROWS_PER_SHARD or meta.shape[1] != 4 or raw.len != EXPECTED_SB_BYTES) return error.InvalidPleShardSize;
                    self.shards[sid].b_ptr = @ptrCast(@alignCast(raw.ptr));
                    seen[sid][2] = true;
                }
            }
            try self.mapped_files.append(allocator, sf);
        }

        for (seen) |s| if (!s[0] or !s[1] or !s[2]) return error.MissingPleShard;

        const mult_b = AgxQ4WeightStore.hostSlice(try store.require("language_model.model.layers.1.ple.ple_embedding.layer_multipliers"));
        const size_b = AgxQ4WeightStore.hostSlice(try store.require("language_model.model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes"));
        const off_b = AgxQ4WeightStore.hostSlice(try store.require("language_model.model.layers.1.ple.ple_embedding.ngram_heads_offsets"));
        const ws_b = AgxQ4WeightStore.hostSlice(try store.require("language_model.model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale"));
        if (mult_b.len < 3 * 8 or size_b.len < PLE_HEADS * 8 or off_b.len < PLE_HEADS * 8 or ws_b.len < 2) return error.InvalidPleMetadata;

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

    pub fn lookupSingle(self: *const PleMmapTable, tok: u32, prev: [2]u32, dst_bf16: [*]u16) [2]u32 {
        const ws = self.weight_scale;
        const m0 = @as(i64, @intCast(tok)) *% self.mults[0];
        const m1 = @as(i64, @intCast(prev[1])) *% self.mults[1];
        const t2: i64 = @intCast(if (prev[1] == EOS_TOKEN_ID) EOS_TOKEN_ID else prev[0]);
        const h2: u64 = @bitCast(m0 ^ m1);
        const h3: u64 = @bitCast((m0 ^ m1) ^ (t2 *% self.mults[2]));

        for (0..PLE_HEADS) |h| {
            const local_row = (if (h < 8) h2 else h3) % @as(u64, @intCast(self.sizes[h]));
            const global_row = @as(u64, @intCast(self.offsets[h])) + local_row;
            const sh = self.shards[@intCast(global_row / PLE_ROWS_PER_SHARD)];
            const r_in: usize = @intCast(global_row % PLE_ROWS_PER_SHARD);
            const w_base = r_in * 16;
            const sb_base = r_in * 4;
            const out_base = h * PLE_HEAD_DIM;

            for (0..4) |g| {
                const sc = weights_mod.bf16ToF32(sh.s_ptr[sb_base + g]);
                const bi = weights_mod.bf16ToF32(sh.b_ptr[sb_base + g]);
                for (0..4) |wi| {
                    const word = sh.w_ptr[w_base + g * 4 + wi];
                    inline for (0..8) |ni| {
                        const q: f32 = @floatFromInt((word >> @intCast(ni * 4)) & 0xF);
                        dst_bf16[out_base + g * 32 + wi * 8 + ni] = weights_mod.f32ToBf16((q * sc + bi) * ws);
                    }
                }
            }
        }
        return .{ prev[1], tok };
    }
};

fn loadAneHostDesc(
    store: *const AgxQ4WeightStore,
    comptime fmt: []const u8,
    args: anytype,
    M: usize,
    K: usize,
    gs: u32,
) !q4_ane.Affine8HostDesc {
    var name_buf: [256]u8 = undefined;
    const prefix = try std.fmt.bufPrint(&name_buf, fmt, args);
    const w = try store.requireFmt("{s}.weight", .{prefix});
    const s = try store.requireFmt("{s}.scales", .{prefix});
    const b = try store.requireFmt("{s}.biases", .{prefix});
    return .{
        .w_ptr = w.host_ptr,
        .s_ptr = @ptrCast(@alignCast(s.host_ptr)),
        .b_ptr = @ptrCast(@alignCast(b.host_ptr)),
        .M = M,
        .K = K,
        .group_size = @intCast(gs),
    };
}

pub fn buildAneLayerHostWeights(
    store: *const AgxQ4WeightStore,
    layers: *const [NUM_LAYERS]LayerWeights,
) ![NUM_LAYERS]q4_ane.LayerAneHostWeights {
    var out: [NUM_LAYERS]q4_ane.LayerAneHostWeights = undefined;
    var pbuf: [64]u8 = undefined;
    for (0..NUM_LAYERS) |l| {
        const lw = layers[l];
        const prefix = try std.fmt.bufPrint(&pbuf, "language_model.model.layers.{d}", .{l});
        var entry: q4_ane.LayerAneHostWeights = .{
            .sh_gate = try loadAneHostDesc(store, "{s}.mlp.shared_expert.gate_proj", .{prefix}, SHARED_INTER, DIM, lw.sh_gate.group_size),
            .sh_up = try loadAneHostDesc(store, "{s}.mlp.shared_expert.up_proj", .{prefix}, SHARED_INTER, DIM, lw.sh_up.group_size),
            .sh_down = try loadAneHostDesc(store, "{s}.mlp.shared_expert.down_proj", .{prefix}, DIM, SHARED_INTER, lw.sh_down.group_size),
            .is_full_attn = lw.is_full_attn,
            .gdn_slot = lw.gdn_slot,
            .attn_slot = lw.attn_slot,
        };
        if (!lw.is_full_attn) {
            entry.in_proj_z = try loadAneHostDesc(store, "{s}.linear_attn.in_proj_z", .{prefix}, GDN_VAL_DIM, DIM, lw.in_proj_z.group_size);
            entry.in_proj_qkv = try loadAneHostDesc(store, "{s}.linear_attn.in_proj_qkv", .{prefix}, GDN_CONV_DIM, DIM, lw.in_proj_qkv.group_size);
            entry.out_proj_gdn = try loadAneHostDesc(store, "{s}.linear_attn.out_proj", .{prefix}, DIM, GDN_VAL_DIM, lw.out_proj_gdn.group_size);
        } else {
            entry.q_proj = try loadAneHostDesc(store, "{s}.self_attn.q_proj", .{prefix}, ATTN_QG_DIM, DIM, lw.q_proj.group_size);
            entry.o_proj = try loadAneHostDesc(store, "{s}.self_attn.o_proj", .{prefix}, DIM, ATTN_Q_DIM, lw.o_proj.group_size);
        }
        out[l] = entry;
    }
    return out;
}

pub fn loadQuantChecked(
    store: *const AgxQ4WeightStore,
    comptime fmt: []const u8,
    args: anytype,
    M: u64,
    K: u64,
    bits: u64,
    expected_gs: u32,
) !QuantLinear {
    var name_buf: [256]u8 = undefined;
    const prefix = try std.fmt.bufPrint(&name_buf, fmt, args);
    const w = try store.requireFmt("{s}.weight", .{prefix});
    const s = try store.requireFmt("{s}.scales", .{prefix});
    const b = try store.requireFmt("{s}.biases", .{prefix});

    if (w.dtype != .u32 or s.dtype != .bf16 or b.dtype != .bf16) return error.InvalidTensorDtype;
    if ((K * bits) % 32 != 0) return error.InvalidTensorSize;
    const exp_w = M * (K * bits / 8);
    if (w.nbytes != exp_w) {
        std.debug.print("qwen4_agx: {s}.weight size {d} != expected {d}\n", .{ prefix, w.nbytes, exp_w });
        return error.InvalidTensorSize;
    }
    if (s.nbytes != b.nbytes or s.nbytes == 0 or (s.nbytes & 1) != 0) return error.InvalidTensorSize;
    const groups_total = s.nbytes / 2;
    if (groups_total % M != 0) return error.InvalidTensorSize;
    const groups_per_row = groups_total / M;
    if (K % groups_per_row != 0) return error.InvalidTensorSize;
    const gs: u32 = @intCast(K / groups_per_row);
    if ((gs != 64 and gs != 128) or (expected_gs != 0 and gs != expected_gs)) return error.UnsupportedGroupSize;

    const w_cols = (K * bits) / 32;
    if (w.ndim != s.ndim or w.ndim != b.ndim) return error.InvalidTensorShape;
    if (w.ndim == 2) {
        if (w.shape[0] != M or s.shape[0] != M or b.shape[0] != M or
            w.shape[1] != w_cols or s.shape[1] != groups_per_row or b.shape[1] != groups_per_row) return error.InvalidTensorShape;
    } else if (w.ndim == 3) {
        const rows_3d = std.math.mul(u64, w.shape[0], w.shape[1]) catch return error.InvalidTensorShape;
        if (rows_3d != M or s.shape[0] != w.shape[0] or s.shape[1] != w.shape[1] or
            b.shape[0] != w.shape[0] or b.shape[1] != w.shape[1] or
            w.shape[2] != w_cols or s.shape[2] != groups_per_row or b.shape[2] != groups_per_row) return error.InvalidTensorShape;
    } else return error.InvalidTensorShape;
    return .{ .w = w.va, .s = s.va, .b = b.va, .group_size = gs };
}

pub fn loadNormChecked(store: *const AgxQ4WeightStore, comptime fmt: []const u8, args: anytype, elems: u64) !u64 {
    const t = try store.requireFmt(fmt, args);
    if (t.dtype != .bf16) return error.InvalidTensorDtype;
    if (t.nbytes != elems * 2) return error.InvalidTensorSize;
    if (t.ndim != 1 or t.shape[0] != elems) return error.InvalidTensorShape;
    return t.va;
}

pub fn loadConv1dChecked(store: *const AgxQ4WeightStore, comptime fmt: []const u8, args: anytype, channels: u64, kernel: u64) !u64 {
    const t = try store.requireFmt(fmt, args);
    if (t.dtype != .bf16) return error.InvalidTensorDtype;
    if (t.nbytes != channels * kernel * 2) return error.InvalidTensorSize;
    const ok_2d = (t.ndim == 2 and t.shape[0] == channels and t.shape[1] == kernel);
    const ok_3d = (t.ndim == 3 and t.shape[0] == channels and
        ((t.shape[1] == kernel and t.shape[2] == 1) or (t.shape[1] == 1 and t.shape[2] == kernel)));
    if (!ok_2d and !ok_3d) return error.InvalidTensorShape;
    return t.va;
}

pub fn loadHcWeights(store: *const AgxQ4WeightStore, comptime fmt: []const u8, args: anytype, has_inject: bool) !HcWeights {
    var buf: [256]u8 = undefined;
    const p = try std.fmt.bufPrint(&buf, fmt, args);
    var hc: HcWeights = .{
        .hc_norm = try loadNormChecked(store, "{s}.hc_norm.weight", .{p}, HC_DIM),
        .down = try loadQuantChecked(store, "{s}.input_mix_weight_down", .{p}, HC_LOWRANK, HC_DIM, 8, 64),
        .up = try loadQuantChecked(store, "{s}.input_mix_weight_up", .{p}, HC_DIM, HC_LOWRANK, 8, 64),
    };
    if (has_inject) hc.inject = try loadQuantChecked(store, "{s}.block_inject_weight", .{p}, HC_COUNT, HC_DIM, 8, 64);
    return hc;
}

pub fn loadLayerWeights(
    store: *const AgxQ4WeightStore,
    prefix: []const u8,
    orig_idx: usize,
    is_full_attn: bool,
    gdn_slot: usize,
    attn_slot: usize,
) !LayerWeights {
    var lw: LayerWeights = .{
        .orig_idx = orig_idx,
        .is_full_attn = is_full_attn,
        .has_ple = (orig_idx == 1),
        .gdn_slot = gdn_slot,
        .attn_slot = attn_slot,
        .attn_hc = try loadHcWeights(store, "{s}.attn_hyper_connection", .{prefix}, true),
        .mlp_hc = try loadHcWeights(store, "{s}.mlp_hyper_connection", .{prefix}, true),
    };

    if (is_full_attn) {
        lw.q_proj = try loadQuantChecked(store, "{s}.self_attn.q_proj", .{prefix}, ATTN_QG_DIM, DIM, 8, 0);
        lw.k_proj = try loadQuantChecked(store, "{s}.self_attn.k_proj", .{prefix}, ATTN_KV_DIM, DIM, 8, 0);
        lw.v_proj = try loadQuantChecked(store, "{s}.self_attn.v_proj", .{prefix}, ATTN_KV_DIM, DIM, 8, 0);
        lw.o_proj = try loadQuantChecked(store, "{s}.self_attn.o_proj", .{prefix}, DIM, ATTN_Q_DIM, 8, 0);
        lw.q_norm = try loadNormChecked(store, "{s}.self_attn.q_norm.weight", .{prefix}, ATTN_HD);
        lw.k_norm = try loadNormChecked(store, "{s}.self_attn.k_norm.weight", .{prefix}, ATTN_HD);
    } else {
        lw.in_proj_qkv = try loadQuantChecked(store, "{s}.linear_attn.in_proj_qkv", .{prefix}, GDN_CONV_DIM, DIM, 8, 0);
        lw.in_proj_z = try loadQuantChecked(store, "{s}.linear_attn.in_proj_z", .{prefix}, GDN_VAL_DIM, DIM, 8, 0);
        lw.in_proj_a = try loadQuantChecked(store, "{s}.linear_attn.in_proj_a", .{prefix}, GDN_NV, DIM, 8, 0);
        lw.in_proj_b = try loadQuantChecked(store, "{s}.linear_attn.in_proj_b", .{prefix}, GDN_NV, DIM, 8, 0);
        lw.out_proj_gdn = try loadQuantChecked(store, "{s}.linear_attn.out_proj", .{prefix}, DIM, GDN_VAL_DIM, 8, 0);
        lw.gdn_conv_w = try loadConv1dChecked(store, "{s}.linear_attn.conv1d.weight", .{prefix}, GDN_CONV_DIM, 4);
        lw.gdn_A_log = try loadNormChecked(store, "{s}.linear_attn.A_log", .{prefix}, GDN_NV);
        lw.gdn_dt_bias = try loadNormChecked(store, "{s}.linear_attn.dt_bias", .{prefix}, GDN_NV);
        lw.gdn_norm_w = try loadNormChecked(store, "{s}.linear_attn.norm.weight", .{prefix}, GDN_DV);
    }

    const rw = try store.requireFmt("{s}.mlp.gate.weight", .{prefix});
    if (rw.dtype != .bf16) return error.InvalidTensorDtype;
    if (rw.nbytes != @as(u64, NUM_EXPERTS) * DIM * 2) return error.InvalidTensorSize;
    if (rw.ndim != 2 or rw.shape[0] != NUM_EXPERTS or rw.shape[1] != DIM) return error.InvalidTensorShape;
    lw.router_w = rw.va;

    lw.exp_gate = try loadQuantChecked(store, "{s}.mlp.switch_mlp.gate_proj", .{prefix}, @as(u64, NUM_EXPERTS) * MOE_INTER, DIM, 4, 64);
    lw.exp_up = try loadQuantChecked(store, "{s}.mlp.switch_mlp.up_proj", .{prefix}, @as(u64, NUM_EXPERTS) * MOE_INTER, DIM, 4, 64);
    lw.exp_down = try loadQuantChecked(store, "{s}.mlp.switch_mlp.down_proj", .{prefix}, @as(u64, NUM_EXPERTS) * DIM, MOE_INTER, 4, 64);

    lw.sh_gate = try loadQuantChecked(store, "{s}.mlp.shared_expert.gate_proj", .{prefix}, SHARED_INTER, DIM, 8, 128);
    lw.sh_up = try loadQuantChecked(store, "{s}.mlp.shared_expert.up_proj", .{prefix}, SHARED_INTER, DIM, 8, 128);
    lw.sh_down = try loadQuantChecked(store, "{s}.mlp.shared_expert.down_proj", .{prefix}, DIM, SHARED_INTER, 8, 0);
    lw.sh_expert_gate = try loadQuantChecked(store, "{s}.mlp.shared_expert_gate", .{prefix}, 1, DIM, 8, 0);
    return lw;
}
