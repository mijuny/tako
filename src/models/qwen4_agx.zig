//! Bare-Metal Apple Silicon (`G13D` / `G13X`) Qwen4-35B-A3B Inference Engine.
//!
//! Pure-Zig, zero-libc, zero-Vulkan, zero-libane. Talks directly to Linux
//! `/dev/dri/renderD*` (`asahi_drm.h`) with:
//!   - 43 native zero-spill `g13x` kernels embedded from `qwen4_g13x.agxbin`
//!   - First-fit 256 MiB UMA weight slabs (100% resident 20.03 GiB Qwen4-oQ4e-mtp weights)
//!   - Zero-copy mmap PLE 128-shard n-gram table staged into coherent UMA BO
//!   - 1-submit full-model `AgxReplayGraph` for S=1 decode and S=2 fused MTP verify+draft
//!   - Chunkwise WY-GDN (C=16, 16x16x16 coopmat), Q8_0 KV FlashAttention-2 & GQA-8 Split-KV
//!   - Self-contained `AgxQwen4PrefixSnapshot` for multi-slot UMA prefix caching

const std = @import("std");
const agx_dev = @import("../hal/apple/agx_device.zig");
const replay = @import("../hal/apple/replay.zig");
const q4_abi = @import("../kernels/apple/qwen4_abi.zig");
const capabilities = @import("../hal/capabilities.zig");
const safetensors = @import("../safetensors.zig");
const weights_mod = @import("../weights.zig");
const sampler = @import("../sampler.zig");
const qwen4_nv = @import("qwen4_nv.zig");
const q4_ane = @import("qwen4_ane_prefill.zig");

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

const STEP_TIMEOUT_NS: u64 = 120 * std.time.ns_per_s;
const PREFILL_TIMEOUT_NS: u64 = 180 * std.time.ns_per_s;
const WEIGHT_SLAB_SIZE: u64 = 256 * 1024 * 1024;

pub const StepResult = qwen4_nv.StepResult;
pub const VerifyDraftResult = qwen4_nv.VerifyDraftResult;

pub const InitOptions = struct {
    max_ctx: u32 = 98304,
    load_mtp: bool = true,
    enable_ane_prefill: bool = false,
};

pub const QuantLinear = struct {
    w: u64 = 0,
    s: u64 = 0,
    b: u64 = 0,
    group_size: u32 = 64,
};

const HcWeights = struct {
    hc_norm: u64 = 0,
    down: QuantLinear = .{},
    up: QuantLinear = .{},
    inject: QuantLinear = .{},
};

const PleWeights = struct {
    key_proj: QuantLinear = .{},
    value_proj: QuantLinear = .{},
    norm_key: u64 = 0,
    norm_query: u64 = 0,
    norm_conv: u64 = 0,
    conv1d_w: u64 = 0,
};

const LayerWeights = struct {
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

const MtpWeights = struct {
    pre_fc_norm_embedding: u64,
    pre_fc_norm_hidden: u64,
    fc_embedding: QuantLinear,
    fc_hidden: QuantLinear,
    layer: LayerWeights,
    final_mixer: HcWeights,
};

pub const AgxQwen4PrefixSnapshot = struct {
    tokens: []u32,
    pos: u32,
    mtp_pos: u32,
    mtp_ready: bool,
    ple_prev_toks: [2]u32,
    ple_conv_state: []u8,
    gdn_conv: []u8,
    gdn_state: []u8,
    attn_kv: []u8,
    mtp_kv: []u8,
    mtp_prev_tail: []u8,

    pub fn deinit(self: *AgxQwen4PrefixSnapshot, allocator: std.mem.Allocator) void {
        allocator.free(self.tokens);
        allocator.free(self.ple_conv_state);
        allocator.free(self.gdn_conv);
        allocator.free(self.gdn_state);
        allocator.free(self.attn_kv);
        allocator.free(self.mtp_kv);
        allocator.free(self.mtp_prev_tail);
        self.* = undefined;
    }

    pub fn byteSize(self: *const AgxQwen4PrefixSnapshot) usize {
        return self.tokens.len * @sizeOf(u32) +
            self.ple_conv_state.len +
            self.gdn_conv.len +
            self.gdn_state.len +
            self.attn_kv.len +
            self.mtp_kv.len +
            self.mtp_prev_tail.len;
    }
};

fn isFoldedOneNormTensor(name: []const u8) bool {
    return std.mem.endsWith(u8, name, ".hc_norm.weight") or
        std.mem.endsWith(u8, name, ".q_norm.weight") or
        std.mem.endsWith(u8, name, ".k_norm.weight") or
        std.mem.endsWith(u8, name, ".ple.norm_key.weight") or
        std.mem.endsWith(u8, name, ".ple.norm_query.weight") or
        std.mem.endsWith(u8, name, ".ple.norm_conv.weight") or
        std.mem.endsWith(u8, name, "mtp.pre_fc_norm_embedding.weight") or
        std.mem.endsWith(u8, name, "mtp.pre_fc_norm_hidden.weight");
}

fn tensorWanted(name: []const u8, load_mtp: bool) bool {
    if (std.mem.startsWith(u8, name, "vision_tower.")) return false;
    if (std.mem.indexOf(u8, name, ".indexer.") != null) return false;
    if (std.mem.indexOf(u8, name, ".ngram_embedding.shards.") != null) return false;
    if (!load_mtp and std.mem.startsWith(u8, name, "mtp.")) return false;
    return true;
}

const TensorDtype = enum(u8) {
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

const TensorEntry = struct {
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
        const slab_sz = @max(WEIGHT_SLAB_SIZE, aligned);
        const buf = try dev.allocBuffer(slab_sz, false, false, true);
        errdefer {
            var tmp = buf;
            dev.freeBuffer(&tmp);
        }
        try self.slabs.append(self.allocator, .{ .buf = buf, .used = aligned });
        self.total_bytes += buf.size;
        return .{
            .va = buf.gpu_va,
            .ptr = buf.hostSlice().?.ptr,
        };
    }

    fn loadFromDir(
        allocator: std.mem.Allocator,
        dev: *agx_dev.AgxDevice,
        model_dir: []const u8,
        load_mtp: bool,
    ) !AgxQ4WeightStore {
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

        // Group wanted tensor names by safetensors file so each shard opens once
        var files_set = std.StringHashMap(void).init(allocator);
        defer files_set.deinit();
        var it = wmap.iterator();
        while (it.next()) |e| {
            if (!tensorWanted(e.key_ptr.*, load_mtp)) continue;
            const sname = switch (e.value_ptr.*) {
                .string => |s| s,
                else => continue,
            };
            try files_set.put(sname, {});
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
                const mapped_val = wmap.get(tname) orelse continue;
                const mapped_fname = switch (mapped_val) {
                    .string => |s| s,
                    else => continue,
                };
                if (!std.mem.eql(u8, mapped_fname, fname_ptr.*)) continue;

                const raw = sf.tensorBytes(meta);
                const loc = try store.allocInSlab(dev, raw.len);
                @memcpy(loc.ptr[0..raw.len], raw);

                if (isFoldedOneNormTensor(tname)) {
                    const n_elems = raw.len / 2;
                    const dst_u16: [*]u16 = @ptrCast(@alignCast(loc.ptr));
                    for (0..n_elems) |i| {
                        const v = weights_mod.bf16ToF32(dst_u16[i]);
                        dst_u16[i] = weights_mod.f32ToBf16(1.0 + v);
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

    fn require(self: *const AgxQ4WeightStore, name: []const u8) !TensorEntry {
        return self.tensors.get(name) orelse {
            std.debug.print("qwen4_agx: missing tensor '{s}'\n", .{name});
            return error.MissingTensor;
        };
    }

    fn requireFmt(self: *const AgxQ4WeightStore, comptime fmt: []const u8, args: anytype) !TensorEntry {
        var buf: [256]u8 = undefined;
        const name = try std.fmt.bufPrint(&buf, fmt, args);
        return self.require(name);
    }

    fn hostSlice(entry: TensorEntry) []const u8 {
        return entry.host_ptr[0..@intCast(entry.nbytes)];
    }
};

const PleShardMmap = struct {
    w_ptr: [*]const u32 = undefined,
    s_ptr: [*]const u16 = undefined,
    b_ptr: [*]const u16 = undefined,
};

const PleMmapTable = struct {
    allocator: std.mem.Allocator,
    mapped_files: std.ArrayListUnmanaged(safetensors.SafetensorsFile) = .empty,
    shards: [PLE_SHARDS]PleShardMmap = undefined,
    mults: [3]i64 = undefined,
    sizes: [PLE_HEADS]i64 = undefined,
    offsets: [PLE_HEADS]i64 = undefined,
    weight_scale: f32 = 1.0,

    const EXPECTED_W_BYTES: usize = PLE_ROWS_PER_SHARD * 16 * 4;
    const EXPECTED_SB_BYTES: usize = PLE_ROWS_PER_SHARD * 4 * 2;

    fn init(allocator: std.mem.Allocator, model_dir: []const u8, store: *const AgxQ4WeightStore) !PleMmapTable {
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
                    else => continue,
                };
                try ple_files_set.put(sname, {});
            }
        }

        var self: PleMmapTable = .{ .allocator = allocator };
        errdefer self.deinit();

        var seen_w = [_]bool{false} ** PLE_SHARDS;
        var seen_s = [_]bool{false} ** PLE_SHARDS;
        var seen_b = [_]bool{false} ** PLE_SHARDS;

        var fit = ple_files_set.keyIterator();
        while (fit.next()) |fname_ptr| {
            const full_path = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ model_dir, fname_ptr.* });
            defer allocator.free(full_path);
            var sf = try safetensors.SafetensorsFile.open(allocator, full_path);
            errdefer sf.deinit();

            for (sf.tensors) |meta| {
                const k = meta.name;
                const mapped_val = wmap.get(k) orelse continue;
                const mapped_fname = switch (mapped_val) {
                    .string => |s| s,
                    else => continue,
                };
                if (!std.mem.eql(u8, mapped_fname, fname_ptr.*)) continue;
                const marker = ".ngram_embedding.shards.";
                const p = std.mem.indexOf(u8, k, marker) orelse continue;
                const rest = k[p + marker.len ..];
                const dot = std.mem.indexOfScalar(u8, rest, '.') orelse continue;
                const sid = std.fmt.parseInt(usize, rest[0..dot], 10) catch continue;
                if (sid >= PLE_SHARDS) continue;
                const suffix = rest[dot + 1 ..];
                const raw = sf.tensorBytes(meta);
                if (std.mem.eql(u8, suffix, "weight")) {
                    if (seen_w[sid] or !std.mem.eql(u8, meta.dtype, "U32") or
                        meta.shape.len != 2 or meta.shape[0] != PLE_ROWS_PER_SHARD or meta.shape[1] != 16 or
                        raw.len != EXPECTED_W_BYTES) return error.InvalidPleShardSize;
                    self.shards[sid].w_ptr = @ptrCast(@alignCast(raw.ptr));
                    seen_w[sid] = true;
                } else if (std.mem.eql(u8, suffix, "scales")) {
                    if (seen_s[sid] or !std.mem.eql(u8, meta.dtype, "BF16") or
                        meta.shape.len != 2 or meta.shape[0] != PLE_ROWS_PER_SHARD or meta.shape[1] != 4 or
                        raw.len != EXPECTED_SB_BYTES) return error.InvalidPleShardSize;
                    self.shards[sid].s_ptr = @ptrCast(@alignCast(raw.ptr));
                    seen_s[sid] = true;
                } else if (std.mem.eql(u8, suffix, "biases")) {
                    if (seen_b[sid] or !std.mem.eql(u8, meta.dtype, "BF16") or
                        meta.shape.len != 2 or meta.shape[0] != PLE_ROWS_PER_SHARD or meta.shape[1] != 4 or
                        raw.len != EXPECTED_SB_BYTES) return error.InvalidPleShardSize;
                    self.shards[sid].b_ptr = @ptrCast(@alignCast(raw.ptr));
                    seen_b[sid] = true;
                }
            }
            try self.mapped_files.append(allocator, sf);
        }

        for (0..PLE_SHARDS) |i| {
            if (!seen_w[i] or !seen_s[i] or !seen_b[i]) return error.MissingPleShard;
        }

        const mult_b = AgxQ4WeightStore.hostSlice(try store.require("language_model.model.layers.1.ple.ple_embedding.layer_multipliers"));
        const size_b = AgxQ4WeightStore.hostSlice(try store.require("language_model.model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes"));
        const off_b = AgxQ4WeightStore.hostSlice(try store.require("language_model.model.layers.1.ple.ple_embedding.ngram_heads_offsets"));
        const ws_b = AgxQ4WeightStore.hostSlice(try store.require("language_model.model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale"));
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

    fn deinit(self: *PleMmapTable) void {
        for (self.mapped_files.items) |*f| f.deinit();
        self.mapped_files.clearAndFree(self.allocator);
    }

    fn lookupSingle(self: *const PleMmapTable, tok: u32, prev: [2]u32, dst_bf16: [*]u16) [2]u32 {
        const eos = EOS_TOKEN_ID;
        const ws = self.weight_scale;
        const t0: i64 = @intCast(tok);
        const t1: i64 = @intCast(prev[1]);
        const t2: i64 = @intCast(if (prev[1] == eos) eos else prev[0]);

        const m0 = t0 *% self.mults[0];
        const m1 = t1 *% self.mults[1];
        const h2: u64 = @bitCast(m0 ^ m1);
        const h3: u64 = @bitCast((m0 ^ m1) ^ (t2 *% self.mults[2]));

        for (0..PLE_HEADS) |h| {
            const hval = if (h < 8) h2 else h3;
            const local_row = hval % @as(u64, @intCast(self.sizes[h]));
            const global_row = @as(u64, @intCast(self.offsets[h])) + local_row;
            const sid: usize = @intCast(global_row / PLE_ROWS_PER_SHARD);
            const r_in: usize = @intCast(global_row % PLE_ROWS_PER_SHARD);
            const sh = self.shards[sid];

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
                        const v = (q * sc + bi) * ws;
                        dst_bf16[out_base + g * 32 + wi * 8 + ni] = weights_mod.f32ToBf16(v);
                    }
                }
            }
        }
        return .{ prev[1], tok };
    }
};

const GdnCacheEntry = struct {
    conv_off: u64, // bf16 [3, 8192] = 49,152 B
    hist_off: u64, // bf16 [5, 8192] = 81,920 B
    state0_off: u64, // f32 [32, 128, 128] = 2,097,152 B
    state1_off: u64, // f32 [32, 128, 128] = 2,097,152 B
    spec_qkv_off: u64, // bf16 [2, 8192] = 32,768 B
    spec_a_off: u64, // bf16 [2, 32] = 128 B
    spec_b_off: u64, // bf16 [2, 32] = 128 B
};

const AttnCacheEntry = struct {
    k_off: u64, // i8 [2, max_ctx, 256]
    v_off: u64, // i8 [2, max_ctx, 256]
    ks_off: u64, // f32 [2, max_ctx]
    vs_off: u64, // f32 [2, max_ctx]
};

const ScratchLayout = struct {
    hyper: u64 = 0, // bf16 [B, 8192]
    hc_normed: u64 = 0, // bf16 [B, 8192]
    hc_down: u64 = 0, // bf16 [B, 256]
    hc_inject: u64 = 0, // f32  [B, 4]
    mixed: u64 = 0, // bf16 [B, 2048]
    block_out: u64 = 0, // bf16 [B, 2048]

    ple_emb: u64 = 0, // bf16 [B, 2048] (host-written PLE lookup!)
    ple_key: u64 = 0, // bf16 [B, 8192]
    ple_val: u64 = 0, // bf16 [B, 2048]
    ple_gated: u64 = 0, // bf16 [B, 8192]
    ple_conv_in: u64 = 0, // bf16 [B, 8192]
    ple_conv_state: u64 = 0, // bf16 [9, 8192]
    ple_conv_hist: u64 = 0, // bf16 [11, 8192]

    gdn_qkv: u64 = 0, // bf16 [B, 8192]
    gdn_qkv_silu: u64 = 0, // bf16 [B, 8192]
    gdn_z: u64 = 0, // bf16 [B, 4096]
    gdn_a: u64 = 0, // bf16 [B, 32]
    gdn_b: u64 = 0, // bf16 [B, 32]
    gdn_y: u64 = 0, // bf16 [B, 4096]
    gdn_norm_out: u64 = 0, // bf16 [B, 4096]
    gdn_sync: u64 = 0, // 1024 B done_cnt + 16*32*8*4 B wg_sq
    gdn_wy: u64 = 0, // 10 MiB WY-GDN scratch (W +0, U_tilde +4M, L +8M, gamma +9M)

    attn_qg: u64 = 0, // bf16 [B, 8192]
    attn_q: u64 = 0, // bf16 [B, 4096]
    attn_k: u64 = 0, // bf16 [B, 512]
    attn_v: u64 = 0, // bf16 [B, 512]
    attn_out: u64 = 0, // bf16 [B, 4096]
    attn_split: u64 = 0, // f32  [2, 16, 128, 260]
    attn_scores: u64 = 0, // f32  [2, B*8, 1024] (32 MiB SLC-resident exact FP32 super-tile scores)
    attn_p: u64 = 0, // f16  [2, B*8, 1024] (16 MiB SLC-resident pre-scaled FP16 P for pure PV GEMM)
    attn_o_acc: u64 = 0, // f32  [B, 16, 256] (8 MiB online softmax accumulator @ B=512)
    attn_ml: u64 = 0, // f32  [2, B*8, 2] (64 KiB online softmax m/l)
    attn_alpha: u64 = 0, // f32  [2, B*8] (32 KiB online softmax rescale alpha)

    router_logits: u64 = 0, // f32  [B, 256]
    top8_idx: u64 = 0, // u32  [B, 8]
    top8_w: u64 = 0, // f32  [B, 8]
    sh_mid: u64 = 0, // bf16 [B, 512]
    sh_out: u64 = 0, // bf16 [B, 2048]
    sh_egate: u64 = 0, // bf16 [B, 1]
    moe_mid: u64 = 0, // bf16 [B, 8, 512]
    moe_down_tmp: u64 = 0, // bf16 [B, 8, 2048]
    tile_expert: u64 = 0, // u32 [MAX_MOE_TILES]
    tile_count: u64 = 0, // u32 [MAX_MOE_TILES]
    tile_sk: u64 = 0, // u32 [MAX_MOE_TILES * 16]
    num_tiles: u64 = 0, // u32 [16]

    logits_bf16: u64 = 0, // bf16 [2, VOCAB]
    mtp_logits_bf16: u64 = 0, // bf16 [1, VOCAB]
    argmax_part_val: u64 = 0, // f32 [2, 64]
    argmax_part_idx: u64 = 0, // u32 [2, 64]
    cand_cnt: u64 = 0, // u32 [2]

    mtp_hidden_in: u64 = 0, // bf16 [B, 8192]
    mtp_prev_tail: u64 = 0, // bf16 [8192]
    mtp_tok_ids: u64 = 0, // u32 [16]

    total_bytes: u64 = 0,

    fn build(B: u64) ScratchLayout {
        var l: ScratchLayout = .{};
        var off: u64 = 0;
        const alloc = struct {
            fn next(cur: *u64, sz: u64) u64 {
                const a = std.mem.alignForward(u64, cur.*, 256);
                cur.* = a + sz;
                return a;
            }
        }.next;

        l.hyper = alloc(&off, B * HC_DIM * 2);
        l.hc_normed = alloc(&off, B * HC_DIM * 2);
        l.hc_down = alloc(&off, B * HC_LOWRANK * 2);
        l.hc_inject = alloc(&off, B * HC_COUNT * 4);
        l.mixed = alloc(&off, B * DIM * 2);
        l.block_out = alloc(&off, B * DIM * 2);

        l.ple_emb = alloc(&off, B * DIM * 2);
        l.ple_key = alloc(&off, B * HC_DIM * 2);
        l.ple_val = alloc(&off, B * DIM * 2);
        l.ple_gated = alloc(&off, B * HC_DIM * 2);
        l.ple_conv_in = alloc(&off, B * HC_DIM * 2);
        l.ple_conv_state = alloc(&off, 9 * HC_DIM * 2);
        l.ple_conv_hist = alloc(&off, 11 * HC_DIM * 2);

        l.gdn_qkv = alloc(&off, B * GDN_CONV_DIM * 2);
        l.gdn_qkv_silu = alloc(&off, B * GDN_CONV_DIM * 2);
        l.gdn_z = alloc(&off, B * GDN_VAL_DIM * 2);
        l.gdn_a = alloc(&off, B * GDN_NV * 2);
        l.gdn_b = alloc(&off, B * GDN_NV * 2);
        l.gdn_y = alloc(&off, B * GDN_VAL_DIM * 2);
        l.gdn_norm_out = alloc(&off, B * GDN_VAL_DIM * 2);
        l.gdn_sync = alloc(&off, 1024 + 16 * 32 * 8 * 4);
        l.gdn_wy = alloc(&off, 10 * 1024 * 1024);

        l.attn_qg = alloc(&off, B * ATTN_QG_DIM * 2);
        l.attn_q = alloc(&off, B * ATTN_Q_DIM * 2);
        l.attn_k = alloc(&off, B * ATTN_KV_DIM * 2);
        l.attn_v = alloc(&off, B * ATTN_KV_DIM * 2);
        l.attn_out = alloc(&off, B * ATTN_Q_DIM * 2);
        l.attn_split = alloc(&off, 2 * ATTN_NH * MAX_SPLIT_SLOTS * 260 * 4);
        l.attn_scores = alloc(&off, ATTN_NKV * (B * 8) * ATTN_K_SUPER * 4);
        l.attn_p = alloc(&off, ATTN_NKV * (B * 8) * ATTN_K_SUPER * 2);
        l.attn_o_acc = alloc(&off, B * ATTN_NH * ATTN_HD * 4);
        l.attn_ml = alloc(&off, ATTN_NKV * (B * 8) * 2 * 4);
        l.attn_alpha = alloc(&off, ATTN_NKV * (B * 8) * 4);

        l.router_logits = alloc(&off, B * NUM_EXPERTS * 4);
        l.top8_idx = alloc(&off, B * TOP_K * 4);
        l.top8_w = alloc(&off, B * TOP_K * 4);
        l.sh_mid = alloc(&off, B * SHARED_INTER * 2);
        l.sh_out = alloc(&off, B * DIM * 2);
        l.sh_egate = alloc(&off, B * 2);
        l.moe_mid = alloc(&off, B * TOP_K * MOE_INTER * 2);
        l.moe_down_tmp = alloc(&off, B * TOP_K * DIM * 2);
        l.tile_expert = alloc(&off, MAX_MOE_TILES * 4);
        l.tile_count = alloc(&off, MAX_MOE_TILES * 4);
        l.tile_sk = alloc(&off, MAX_MOE_TILES * 16 * 4);
        l.num_tiles = alloc(&off, 16 * 4);

        l.logits_bf16 = alloc(&off, 2 * VOCAB * 2);
        l.mtp_logits_bf16 = alloc(&off, VOCAB * 2);
        l.argmax_part_val = alloc(&off, 2 * 64 * 4);
        l.argmax_part_idx = alloc(&off, 2 * 64 * 4);
        l.cand_cnt = alloc(&off, 4 * 4);

        l.mtp_hidden_in = alloc(&off, B * HC_DIM * 2);
        l.mtp_prev_tail = alloc(&off, HC_DIM * 2);
        l.mtp_tok_ids = alloc(&off, 16 * 4);

        l.total_bytes = std.mem.alignForward(u64, off, 16384);
        return l;
    }
};

const IoLayout = struct {
    tok_ids: u64 = 0, // u32 [MAX_BATCH]
    step_ctrl: u64 = 0, // u32 [64]: [0]=pos, [16]=mtp_pos, [32]=mtp_pos+1, [48]=rb_pos
    out_tok: u64 = 0, // u32 [4]
    out_val: u64 = 0, // f32 [4]
    cand_ids: u64 = 0, // u32 [2 * MAX_CANDS]
    cand_vals: u64 = 0, // f32 [2 * MAX_CANDS]
    cand_delta: u64 = 0, // f32 [4]
    mtp_draft_toks: u64 = 0, // u32 [4]
    total_bytes: u64 = 0,

    fn build() IoLayout {
        var l: IoLayout = .{};
        var off: u64 = 0;
        const alloc = struct {
            fn next(cur: *u64, sz: u64) u64 {
                const a = std.mem.alignForward(u64, cur.*, 256);
                cur.* = a + sz;
                return a;
            }
        }.next;
        l.tok_ids = alloc(&off, MAX_BATCH * 4);
        l.step_ctrl = alloc(&off, 64 * 4);
        l.out_tok = alloc(&off, 4 * 4);
        l.out_val = alloc(&off, 4 * 4);
        l.cand_ids = alloc(&off, 2 * MAX_CANDS * 4);
        l.cand_vals = alloc(&off, 2 * MAX_CANDS * 4);
        l.cand_delta = alloc(&off, 4 * 4);
        l.mtp_draft_toks = alloc(&off, 4 * 4);
        l.total_bytes = std.mem.alignForward(u64, off, 16384);
        return l;
    }
};

const SPLIT_BUCKETS: usize = 8;

fn splitBucket(pos: u32) usize {
    if (pos < 256) return 0;
    if (pos < 1024) return 1;
    if (pos < 4096) return 2;
    if (pos < 8192) return 3;
    if (pos < 16384) return 4;
    if (pos < 32768) return 5;
    if (pos < 65536) return 6;
    return 7;
}

fn bucketNumSplits(bk: usize, S: u32) u32 {
    if (S > 2) return 1;
    return switch (bk) {
        0 => 1,
        1 => 8,
        2 => 16,
        3 => 32,
        4 => 48,
        5 => 64,
        6 => 96,
        else => 128,
    };
}

pub const Qwen4Agx = struct {
    allocator: std.mem.Allocator,
    dev: *agx_dev.AgxDevice,
    kmod: replay.AgxKernelModule,
    kernels: q4_abi.Q4AgxKernels,
    wstore: AgxQ4WeightStore,
    ple_table: PleMmapTable,

    embed_tokens: QuantLinear,
    lm_head: QuantLinear,
    final_mixer: HcWeights,
    ple: PleWeights,
    layers: [NUM_LAYERS]LayerWeights,
    mtp: ?MtpWeights = null,

    sl: ScratchLayout,
    scratch_buf: agx_dev.AgxBuffer,
    io_layout: IoLayout,
    io_buf: agx_dev.AgxBuffer,

    gdn_cache_buf: agx_dev.AgxBuffer,
    gdn_caches: [NUM_GDN_LAYERS]GdnCacheEntry,
    attn_kv_buf: agx_dev.AgxBuffer,
    attn_caches: [NUM_ATTN_LAYERS]AttnCacheEntry,
    mtp_kv_buf: ?agx_dev.AgxBuffer = null,
    mtp_kv_cache: AttnCacheEntry = .{ .k_off = 0, .v_off = 0, .ks_off = 0, .vs_off = 0 },

    max_ctx: u32,
    pos: u32 = 0,
    mtp_pos: u32 = 0,
    mtp_ready: bool = false,
    mtp_verify_pending: bool = false,
    mtp_pending_pos0: u32 = 0,
    mtp_pending_bank: u1 = 0,
    mtp_redraft_ready: bool = false,
    gdn_state_buf_idx: u1 = 0,
    ple_prev_toks: [2]u32 = .{ EOS_TOKEN_ID, EOS_TOKEN_ID },
    ple_tok_hist: [MAX_BATCH + 2]u32 = undefined,
    logits_valid: bool = false,
    poisoned: bool = false,
    cand_delta: f32 = 0.0,

    // Cached 1-submit replay graphs
    s1_graphs: [2][SPLIT_BUCKETS]?replay.AgxReplayGraph = .{.{null} ** SPLIT_BUCKETS} ** 2,
    s2_mtp_graphs: [2][SPLIT_BUCKETS]?replay.AgxReplayGraph = .{.{null} ** SPLIT_BUCKETS} ** 2,
    rollback_graphs: [2][SPLIT_BUCKETS][2]?replay.AgxReplayGraph = .{.{.{ null, null }} ** SPLIT_BUCKETS} ** 2,
    mtp_init_graphs: [SPLIT_BUCKETS]?replay.AgxReplayGraph = .{null} ** SPLIT_BUCKETS,
    mtp_redraft_graphs: [SPLIT_BUCKETS]?replay.AgxReplayGraph = .{null} ** SPLIT_BUCKETS,
    scratch_graph: ?replay.AgxReplayGraph = null,

    // Gate 3: Resident-BO Dual-ANE prefill rig & cached S=512 per-layer overlap graphs
    ane_rig: ?*q4_ane.Qwen4AnePrefillRig = null,
    ane_chunks: u64 = 0,
    ane_chunk_graphs: [2]?*AneChunkGraphs = .{ null, null },

    const AneLayerGraphs = struct {
        /// `.se_only`: `gdn_trunk_gpu` is the complete GDN trunk; `attn_pre_gpu` has `[prev]+attn_hc+q/k/v`; `attn_post_gpu` has `o_proj+mlp_hc`.
        /// `.full_dense`: `gdn_trunk_gpu` is `[embed/prev]+PLE+attn_hc`, followed by `gdn_qkv_lo_gpu || ANE qkv_hi`, `gdn_core_gpu || ANE z`, `gdn_post_gpu`;
        ///   `attn_pre_gpu` is `[prev]+attn_hc`, followed by `attn_qkv_lo_gpu || ANE q_hi`, `ga`, `attn_post_gpu` (`o_proj[0..511]+mlp_hc`).
        gdn_trunk_gpu: ?replay.AgxReplayGraph = null,
        gdn_qkv_lo_gpu: ?replay.AgxReplayGraph = null,
        gdn_core_gpu: ?replay.AgxReplayGraph = null,
        gdn_post_gpu: ?replay.AgxReplayGraph = null,
        gdn_qkv_hi_fb: ?replay.AgxReplayGraph = null,
        gdn_z_fb: ?replay.AgxReplayGraph = null,
        attn_pre_gpu: ?replay.AgxReplayGraph = null,
        attn_qkv_lo_gpu: ?replay.AgxReplayGraph = null,
        attn_post_gpu: ?replay.AgxReplayGraph = null,
        attn_pos0_tail_gpu: ?replay.AgxReplayGraph = null, // Fused pos0==0 qk_rope + flash_q8 + o_proj + mlp_hc (0 compile, -10 submits!)
        attn_q_hi_fb: ?replay.AgxReplayGraph = null,
        moe_routed_gpu: replay.AgxReplayGraph, // Routed 256-expert Q4 MoE (overlaps Dual-ANE Shared Expert!)
        se_fb: ?replay.AgxReplayGraph = null, // Lazy GPU fallback for Shared Expert

        fn deinit(self: *AneLayerGraphs, dev: *agx_dev.AgxDevice) void {
            if (self.gdn_trunk_gpu) |*g| g.deinit(dev);
            if (self.gdn_qkv_lo_gpu) |*g| g.deinit(dev);
            if (self.gdn_core_gpu) |*g| g.deinit(dev);
            if (self.gdn_post_gpu) |*g| g.deinit(dev);
            if (self.gdn_qkv_hi_fb) |*g| g.deinit(dev);
            if (self.gdn_z_fb) |*g| g.deinit(dev);
            if (self.attn_pre_gpu) |*g| g.deinit(dev);
            if (self.attn_qkv_lo_gpu) |*g| g.deinit(dev);
            if (self.attn_post_gpu) |*g| g.deinit(dev);
            if (self.attn_pos0_tail_gpu) |*g| g.deinit(dev);
            if (self.attn_q_hi_fb) |*g| g.deinit(dev);
            self.moe_routed_gpu.deinit(dev);
            if (self.se_fb) |*g| g.deinit(dev);
        }
    };

    const AneChunkGraphs = struct {
        layers: [NUM_LAYERS]AneLayerGraphs,
        final_combine: replay.AgxReplayGraph,
        inited_layers: usize = 0,
        final_inited: bool = false,

        fn deinit(self: *AneChunkGraphs, dev: *agx_dev.AgxDevice) void {
            if (self.final_inited) self.final_combine.deinit(dev);
            for (0..self.inited_layers) |l| self.layers[l].deinit(dev);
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

    fn buildAneLayerHostWeights(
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

    fn loadQuantChecked(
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
        if (gs != 64 and gs != 128) return error.UnsupportedGroupSize;
        if (expected_gs != 0 and gs != expected_gs) return error.UnsupportedGroupSize;

        // Validate exact tensor rank and shape (2D [M, cols] or 3D switch_mlp [E, M_e, cols]).
        const w_cols = (K * bits) / 32;
        if (w.ndim != s.ndim or w.ndim != b.ndim) return error.InvalidTensorShape;
        if (w.ndim == 2) {
            if (w.shape[0] != M or s.shape[0] != M or b.shape[0] != M or
                w.shape[1] != w_cols or s.shape[1] != groups_per_row or b.shape[1] != groups_per_row)
            {
                return error.InvalidTensorShape;
            }
        } else if (w.ndim == 3) {
            const rows_3d = std.math.mul(u64, w.shape[0], w.shape[1]) catch return error.InvalidTensorShape;
            if (rows_3d != M or s.shape[0] != w.shape[0] or s.shape[1] != w.shape[1] or
                b.shape[0] != w.shape[0] or b.shape[1] != w.shape[1] or
                w.shape[2] != w_cols or s.shape[2] != groups_per_row or b.shape[2] != groups_per_row)
            {
                return error.InvalidTensorShape;
            }
        } else {
            return error.InvalidTensorShape;
        }
        return .{ .w = w.va, .s = s.va, .b = b.va, .group_size = gs };
    }

    fn loadNormChecked(store: *const AgxQ4WeightStore, comptime fmt: []const u8, args: anytype, elems: u64) !u64 {
        const t = try store.requireFmt(fmt, args);
        if (t.dtype != .bf16) return error.InvalidTensorDtype;
        if (t.nbytes != elems * 2) return error.InvalidTensorSize;
        if (t.ndim != 1 or t.shape[0] != elems) return error.InvalidTensorShape;
        return t.va;
    }

    fn loadConv1dChecked(store: *const AgxQ4WeightStore, comptime fmt: []const u8, args: anytype, channels: u64, kernel: u64) !u64 {
        const t = try store.requireFmt(fmt, args);
        if (t.dtype != .bf16) return error.InvalidTensorDtype;
        if (t.nbytes != channels * kernel * 2) return error.InvalidTensorSize;
        const ok_2d = (t.ndim == 2 and t.shape[0] == channels and t.shape[1] == kernel);
        const ok_3d = (t.ndim == 3 and t.shape[0] == channels and
            ((t.shape[1] == kernel and t.shape[2] == 1) or (t.shape[1] == 1 and t.shape[2] == kernel)));
        if (!ok_2d and !ok_3d) return error.InvalidTensorShape;
        return t.va;
    }

    fn loadHcWeights(store: *const AgxQ4WeightStore, comptime fmt: []const u8, args: anytype, has_inject: bool) !HcWeights {
        var buf: [256]u8 = undefined;
        const p = try std.fmt.bufPrint(&buf, fmt, args);
        var hc: HcWeights = .{
            .hc_norm = try loadNormChecked(store, "{s}.hc_norm.weight", .{p}, HC_DIM),
            .down = try loadQuantChecked(store, "{s}.input_mix_weight_down", .{p}, HC_LOWRANK, HC_DIM, 8, 64),
            .up = try loadQuantChecked(store, "{s}.input_mix_weight_up", .{p}, HC_DIM, HC_LOWRANK, 8, 64),
        };
        if (has_inject) {
            hc.inject = try loadQuantChecked(store, "{s}.block_inject_weight", .{p}, HC_COUNT, HC_DIM, 8, 64);
        }
        return hc;
    }

    fn loadLayerWeights(store: *const AgxQ4WeightStore, prefix: []const u8, orig_idx: usize, is_full_attn: bool, gdn_slot: usize, attn_slot: usize) !LayerWeights {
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

    pub fn init(
        allocator: std.mem.Allocator,
        dev: *agx_dev.AgxDevice,
        model_dir: []const u8,
        opts: InitOptions,
    ) !Qwen4Agx {
        if (opts.max_ctx == 0 or opts.max_ctx > MAX_SUPPORTED_CTX) return error.InvalidContextLength;

        var kmod = try replay.AgxKernelModule.load(allocator, dev, q4_abi.QWEN4_G13X_AGXBIN);
        errdefer kmod.deinit(dev);
        const kernels = try q4_abi.Q4AgxKernels.bind(&kmod);

        var wstore = try AgxQ4WeightStore.loadFromDir(allocator, dev, model_dir, opts.load_mtp);
        errdefer wstore.deinit(dev);

        var ple_table = try PleMmapTable.init(allocator, model_dir, &wstore);
        errdefer ple_table.deinit();

        const embed_tokens = try loadQuantChecked(&wstore, "language_model.model.embed_tokens", .{}, VOCAB, DIM, 8, 64);
        const lm_head = try loadQuantChecked(&wstore, "language_model.lm_head", .{}, VOCAB, DIM, 6, 64);
        const final_mixer = try loadHcWeights(&wstore, "language_model.model.hyper_connection_mixer", .{}, false);
        const ple: PleWeights = .{
            .key_proj = try loadQuantChecked(&wstore, "language_model.model.layers.1.ple.key_proj", .{}, HC_DIM, DIM, 8, 0),
            .value_proj = try loadQuantChecked(&wstore, "language_model.model.layers.1.ple.value_proj", .{}, DIM, DIM, 8, 0),
            .norm_key = try loadNormChecked(&wstore, "language_model.model.layers.1.ple.norm_key.weight", .{}, HC_DIM),
            .norm_query = try loadNormChecked(&wstore, "language_model.model.layers.1.ple.norm_query.weight", .{}, HC_DIM),
            .norm_conv = try loadNormChecked(&wstore, "language_model.model.layers.1.ple.norm_conv.weight", .{}, HC_DIM),
            .conv1d_w = try loadConv1dChecked(&wstore, "language_model.model.layers.1.ple.conv1d.weight", .{}, HC_DIM, 4),
        };

        var layers: [NUM_LAYERS]LayerWeights = undefined;
        var gdn_i: usize = 0;
        var attn_i: usize = 0;
        var pbuf: [64]u8 = undefined;
        for (0..NUM_LAYERS) |l| {
            const is_fa = ((l + 1) % 4 == 0);
            const prefix = try std.fmt.bufPrint(&pbuf, "language_model.model.layers.{d}", .{l});
            layers[l] = try loadLayerWeights(&wstore, prefix, l, is_fa, gdn_i, attn_i);
            if (is_fa) attn_i += 1 else gdn_i += 1;
        }

        var mtp: ?MtpWeights = null;
        if (opts.load_mtp) {
            var mlw = try loadLayerWeights(&wstore, "mtp.layers.0", 99, true, 0, 0);
            mlw.has_ple = false;
            mtp = .{
                .pre_fc_norm_embedding = try loadNormChecked(&wstore, "mtp.pre_fc_norm_embedding.weight", .{}, DIM),
                .pre_fc_norm_hidden = try loadNormChecked(&wstore, "mtp.pre_fc_norm_hidden.weight", .{}, HC_DIM),
                .fc_embedding = try loadQuantChecked(&wstore, "mtp.fc_embedding", .{}, DIM, DIM, 8, 0),
                .fc_hidden = try loadQuantChecked(&wstore, "mtp.fc_hidden", .{}, DIM, DIM, 8, 0),
                .layer = mlw,
                .final_mixer = try loadHcWeights(&wstore, "mtp.hyper_connection_mixer", .{}, false),
            };
        }

        const sl = ScratchLayout.build(MAX_BATCH);
        var scratch_buf = try dev.allocBuffer(sl.total_bytes, false, true, true);
        errdefer dev.freeBuffer(&scratch_buf);
        @memset(scratch_buf.hostSlice().?, 0);

        const io_layout = IoLayout.build();
        var io_buf = try dev.allocBuffer(io_layout.total_bytes, false, true, true);
        errdefer dev.freeBuffer(&io_buf);
        @memset(io_buf.hostSlice().?, 0);

        // Allocate GDN cache slab (30 layers)
        const gdn_per_layer: u64 = blk: {
            var o: u64 = 0;
            o = std.mem.alignForward(u64, o, 256) + 3 * GDN_CONV_DIM * 2;
            o = std.mem.alignForward(u64, o, 256) + 5 * GDN_CONV_DIM * 2;
            o = std.mem.alignForward(u64, o, 256) + @as(u64, GDN_NV) * GDN_DV * GDN_DK * 4;
            o = std.mem.alignForward(u64, o, 256) + @as(u64, GDN_NV) * GDN_DV * GDN_DK * 4;
            o = std.mem.alignForward(u64, o, 256) + 2 * GDN_CONV_DIM * 2;
            o = std.mem.alignForward(u64, o, 256) + 2 * GDN_NV * 2;
            o = std.mem.alignForward(u64, o, 256) + 2 * GDN_NV * 2;
            break :blk std.mem.alignForward(u64, o, 256);
        };
        var gdn_cache_buf = try dev.allocBuffer(gdn_per_layer * NUM_GDN_LAYERS, false, true, true);
        errdefer dev.freeBuffer(&gdn_cache_buf);
        @memset(gdn_cache_buf.hostSlice().?, 0);

        var gdn_caches: [NUM_GDN_LAYERS]GdnCacheEntry = undefined;
        for (0..NUM_GDN_LAYERS) |gi| {
            var o: u64 = @as(u64, gi) * gdn_per_layer;
            const conv_off = o;
            o = std.mem.alignForward(u64, o + 3 * GDN_CONV_DIM * 2, 256);
            const hist_off = o;
            o = std.mem.alignForward(u64, o + 5 * GDN_CONV_DIM * 2, 256);
            const s0_off = o;
            o = std.mem.alignForward(u64, o + @as(u64, GDN_NV) * GDN_DV * GDN_DK * 4, 256);
            const s1_off = o;
            o = std.mem.alignForward(u64, o + @as(u64, GDN_NV) * GDN_DV * GDN_DK * 4, 256);
            const sq_off = o;
            o = std.mem.alignForward(u64, o + 2 * GDN_CONV_DIM * 2, 256);
            const sa_off = o;
            o = std.mem.alignForward(u64, o + 2 * GDN_NV * 2, 256);
            const sb_off = o;
            gdn_caches[gi] = .{
                .conv_off = conv_off,
                .hist_off = hist_off,
                .state0_off = s0_off,
                .state1_off = s1_off,
                .spec_qkv_off = sq_off,
                .spec_a_off = sa_off,
                .spec_b_off = sb_off,
            };
        }

        // Allocate FullAttn Q8_0 KV cache slab (10 layers)
        const kv_data_bytes: u64 = @as(u64, ATTN_NKV) * opts.max_ctx * ATTN_HD; // i8
        const kv_scale_bytes: u64 = @as(u64, ATTN_NKV) * opts.max_ctx * 4; // f32
        const kv_layer_stride: u64 = blk: {
            var o: u64 = 0;
            o = std.mem.alignForward(u64, o + kv_data_bytes, 256);
            o = std.mem.alignForward(u64, o + kv_data_bytes, 256);
            o = std.mem.alignForward(u64, o + kv_scale_bytes, 256);
            o = std.mem.alignForward(u64, o + kv_scale_bytes, 256);
            break :blk o;
        };
        var attn_kv_buf = try dev.allocBuffer(kv_layer_stride * NUM_ATTN_LAYERS, false, true, true);
        errdefer dev.freeBuffer(&attn_kv_buf);
        @memset(attn_kv_buf.hostSlice().?, 0);

        var attn_caches: [NUM_ATTN_LAYERS]AttnCacheEntry = undefined;
        for (0..NUM_ATTN_LAYERS) |ai| {
            var o: u64 = @as(u64, ai) * kv_layer_stride;
            const k_off = o;
            o = std.mem.alignForward(u64, o + kv_data_bytes, 256);
            const v_off = o;
            o = std.mem.alignForward(u64, o + kv_data_bytes, 256);
            const ks_off = o;
            o = std.mem.alignForward(u64, o + kv_scale_bytes, 256);
            const vs_off = o;
            attn_caches[ai] = .{ .k_off = k_off, .v_off = v_off, .ks_off = ks_off, .vs_off = vs_off };
        }

        var mtp_kv_buf: ?agx_dev.AgxBuffer = null;
        var mtp_kv_cache: AttnCacheEntry = .{ .k_off = 0, .v_off = 0, .ks_off = 0, .vs_off = 0 };
        if (mtp != null) {
            var mb = try dev.allocBuffer(kv_layer_stride, false, true, true);
            errdefer dev.freeBuffer(&mb);
            @memset(mb.hostSlice().?, 0);
            var o: u64 = 0;
            const k_off = o;
            o = std.mem.alignForward(u64, o + kv_data_bytes, 256);
            const v_off = o;
            o = std.mem.alignForward(u64, o + kv_data_bytes, 256);
            const ks_off = o;
            o = std.mem.alignForward(u64, o + kv_scale_bytes, 256);
            const vs_off = o;
            mtp_kv_buf = mb;
            mtp_kv_cache = .{ .k_off = k_off, .v_off = v_off, .ks_off = ks_off, .vs_off = vs_off };
        }

        var ane_rig: ?*q4_ane.Qwen4AnePrefillRig = null;
        var ane_uma_charged: u64 = 0;
        errdefer if (ane_rig) |rig| {
            const rel = rig.deinitAndReleasedBytes();
            dev.uma_allocated_bytes -|= @min(rel, ane_uma_charged);
        };
        if (opts.enable_ane_prefill) {
            const dvfs_ok = q4_ane.Qwen4AnePrefillRig.areBothDiesHealthyDvfs();
            const want_full = dvfs_ok and (dev.uma_allocated_bytes + q4_ane.Qwen4AnePrefillRig.ESTIMATED_DUAL_DIE_BYTES <= dev.uma_budget_bytes);
            const want_se = (dev.uma_allocated_bytes + q4_ane.Qwen4AnePrefillRig.ESTIMATED_SE_ONLY_BYTES <= dev.uma_budget_bytes);
            if (!want_se) {
                std.debug.print("qwen4_agx: Dual-ANE prefill skipped (UMA budget {d} MiB insufficient for +{d} MiB resident ANE BOs)\n", .{
                    dev.uma_budget_bytes / (1024 * 1024),
                    q4_ane.Qwen4AnePrefillRig.ESTIMATED_SE_ONLY_BYTES / (1024 * 1024),
                });
            } else {
                if (!dvfs_ok) {
                    std.debug.print("qwen4_agx: Dual-ANE DVFS degraded on accel0/accel1 -> using se_only (avoiding slow Die-1 dense split)\n", .{});
                }
                const ane_layers = try buildAneLayerHostWeights(&wstore, &layers);
                const ane_mode: q4_ane.Qwen4AnePrefillRig.InitMode = if (want_full) .full_dense else .se_only;
                ane_rig = q4_ane.Qwen4AnePrefillRig.initWithMode(&ane_layers, ane_mode) catch |err| blk_ane: {
                    if (ane_mode == .full_dense) {
                        std.debug.print("qwen4_agx: Dual-ANE full_dense unavailable ({s}), falling back to se_only\n", .{@errorName(err)});
                        break :blk_ane q4_ane.Qwen4AnePrefillRig.initWithMode(&ane_layers, .se_only) catch |err2| {
                            std.debug.print("qwen4_agx: Dual-ANE prefill unavailable ({s}), continuing GPU-only\n", .{@errorName(err2)});
                            break :blk_ane null;
                        };
                    }
                    std.debug.print("qwen4_agx: Dual-ANE prefill unavailable ({s}), continuing GPU-only\n", .{@errorName(err)});
                    break :blk_ane null;
                };
                if (ane_rig) |rig| {
                    ane_uma_charged = rig.totalBytes();
                    dev.uma_allocated_bytes += ane_uma_charged;
                }
            }
        }

        capabilities.cpuStoreFence();
        return .{
            .allocator = allocator,
            .dev = dev,
            .kmod = kmod,
            .kernels = kernels,
            .wstore = wstore,
            .ple_table = ple_table,
            .embed_tokens = embed_tokens,
            .lm_head = lm_head,
            .final_mixer = final_mixer,
            .ple = ple,
            .layers = layers,
            .mtp = mtp,
            .sl = sl,
            .scratch_buf = scratch_buf,
            .io_layout = io_layout,
            .io_buf = io_buf,
            .gdn_cache_buf = gdn_cache_buf,
            .gdn_caches = gdn_caches,
            .attn_kv_buf = attn_kv_buf,
            .attn_caches = attn_caches,
            .mtp_kv_buf = mtp_kv_buf,
            .mtp_kv_cache = mtp_kv_cache,
            .max_ctx = opts.max_ctx,
            .ane_rig = ane_rig,
        };
    }

    pub fn clearGraphs(self: *Qwen4Agx) void {
        for (0..2) |b| {
            for (0..SPLIT_BUCKETS) |bk| {
                if (self.s1_graphs[b][bk]) |*g| {
                    g.deinit(self.dev);
                    self.s1_graphs[b][bk] = null;
                }
                if (self.s2_mtp_graphs[b][bk]) |*g| {
                    g.deinit(self.dev);
                    self.s2_mtp_graphs[b][bk] = null;
                }
                for (0..2) |d| {
                    if (self.rollback_graphs[b][bk][d]) |*g| {
                        g.deinit(self.dev);
                        self.rollback_graphs[b][bk][d] = null;
                    }
                }
            }
        }
        for (0..SPLIT_BUCKETS) |bk| {
            if (self.mtp_init_graphs[bk]) |*g| {
                g.deinit(self.dev);
                self.mtp_init_graphs[bk] = null;
            }
            if (self.mtp_redraft_graphs[bk]) |*g| {
                g.deinit(self.dev);
                self.mtp_redraft_graphs[bk] = null;
            }
        }
        if (self.scratch_graph) |*g| {
            g.deinit(self.dev);
            self.scratch_graph = null;
        }
        for (0..2) |b| {
            if (self.ane_chunk_graphs[b]) |cg| {
                cg.deinit(self.dev);
                self.allocator.destroy(cg);
                self.ane_chunk_graphs[b] = null;
            }
        }
    }

    pub fn deinitChecked(self: *Qwen4Agx) !void {
        var ane_err: ?anyerror = null;
        if (self.ane_rig) |rig| {
            const res = rig.deinitAndReport();
            self.dev.uma_allocated_bytes -|= res.released_bytes;
            self.ane_rig = null;
            if (res.quarantined or res.retained_bos > 0) ane_err = error.AneTeardownIncomplete;
        }
        if (self.dev.quarantined) return error.DeviceQuarantined;
        self.clearGraphs();
        if (self.mtp_kv_buf) |*mb| {
            self.dev.freeBuffer(mb);
            self.mtp_kv_buf = null;
        }
        self.dev.freeBuffer(&self.attn_kv_buf);
        self.dev.freeBuffer(&self.gdn_cache_buf);
        self.dev.freeBuffer(&self.io_buf);
        self.dev.freeBuffer(&self.scratch_buf);
        self.ple_table.deinit();
        self.wstore.deinit(self.dev);
        self.kmod.deinit(self.dev);
        if (ane_err) |e| return e;
    }

    pub fn deinit(self: *Qwen4Agx) void {
        self.deinitChecked() catch {};
    }

    pub fn isDeviceFaulted(self: *const Qwen4Agx) bool {
        return self.dev.quarantined;
    }

    pub fn isAnePrefillActive(self: *const Qwen4Agx) bool {
        if (self.ane_rig) |rig| return rig.isUsable();
        return false;
    }

    pub fn aneChunksExecuted(self: *const Qwen4Agx) u64 {
        return self.ane_chunks;
    }

    pub fn setAneFaultInjectAt(self: *Qwen4Agx, op_num: u64) void {
        if (self.ane_rig) |rig| rig.fault_inject_at = op_num;
    }

    pub fn setCandDelta(self: *Qwen4Agx, delta: f32) void {
        if (self.dev.quarantined or self.poisoned) return;
        self.cand_delta = delta;
        const io_base = self.io_buf.hostSlice().?.ptr;
        const ptr: *f32 = @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.cand_delta))));
        ptr.* = delta;
        capabilities.cpuStoreFence();
    }

    pub fn setLmForceFull(self: *Qwen4Agx, force: bool) void {
        _ = self;
        _ = force;
    }

    pub fn resetCache(self: *Qwen4Agx) void {
        if (self.dev.quarantined) return;
        const sc = self.scratch_buf.hostSlice().?;
        @memset(sc[@intCast(self.sl.ple_conv_state)..][0 .. 9 * HC_DIM * 2], 0);
        @memset(sc[@intCast(self.sl.gdn_sync)..][0..1024], 0);
        @memset(sc[@intCast(self.sl.mtp_prev_tail)..][0 .. HC_DIM * 2], 0);
        @memset(self.gdn_cache_buf.hostSlice().?, 0);
        self.pos = 0;
        self.mtp_pos = 0;
        self.mtp_ready = false;
        self.mtp_verify_pending = false;
        self.mtp_redraft_ready = false;
        self.gdn_state_buf_idx = 0;
        self.ple_prev_toks = .{ EOS_TOKEN_ID, EOS_TOKEN_ID };
        self.logits_valid = false;
        self.poisoned = false;
        capabilities.cpuStoreFence();
    }

    pub fn scrubSessionMemoryChecked(self: *Qwen4Agx) !void {
        if (self.dev.quarantined) return error.DeviceQuarantined;
        std.crypto.secureZero(u8, self.scratch_buf.hostSlice().?);
        std.crypto.secureZero(u8, self.io_buf.hostSlice().?);
        std.crypto.secureZero(u8, self.gdn_cache_buf.hostSlice().?);
        std.crypto.secureZero(u8, self.attn_kv_buf.hostSlice().?);
        if (self.mtp_kv_buf) |mb| std.crypto.secureZero(u8, mb.hostSlice().?);
        std.crypto.secureZero(u32, &self.ple_tok_hist);
        if (self.ane_rig) |rig| rig.scrubActivationBuffers();
        self.pos = 0;
        self.mtp_pos = 0;
        self.mtp_ready = false;
        self.mtp_verify_pending = false;
        self.mtp_redraft_ready = false;
        self.gdn_state_buf_idx = 0;
        self.ple_prev_toks = .{ EOS_TOKEN_ID, EOS_TOKEN_ID };
        self.logits_valid = false;
        self.poisoned = false;
        self.setCandDelta(self.cand_delta);
        capabilities.cpuStoreFence();
    }

    inline fn dAddr(self: *const Qwen4Agx, off: u64) u64 {
        return self.scratch_buf.gpu_va + off;
    }

    inline fn ioAddr(self: *const Qwen4Agx, off: u64) u64 {
        return self.io_buf.gpu_va + off;
    }

    inline fn gdnAddr(self: *const Qwen4Agx, off: u64) u64 {
        return self.gdn_cache_buf.gpu_va + off;
    }

    inline fn gdnStateAddr(self: *const Qwen4Agx, gc: GdnCacheEntry, bank: u1) u64 {
        return self.gdn_cache_buf.gpu_va + (if (bank == 0) gc.state0_off else gc.state1_off);
    }

    inline fn attnAddr(self: *const Qwen4Agx, off: u64) u64 {
        return self.attn_kv_buf.gpu_va + off;
    }

    inline fn mtpKvAddr(self: *const Qwen4Agx, off: u64) u64 {
        return self.mtp_kv_buf.?.gpu_va + off;
    }

    // -------------------------------------------------------------------------
    // Kernel dispatch helpers
    // -------------------------------------------------------------------------

    fn recordQmm8(
        self: *const Qwen4Agx,
        g: *replay.AgxReplayGraph,
        lin: QuantLinear,
        x_addr: u64,
        y_addr: u64,
        extra_addr: u64,
        M: u32,
        K: u32,
        S: u32,
        out_mode: u32,
        barrier_after: replay.BarrierKind,
    ) !void {
        const args = q4_abi.QmmAffine8Args{
            .x_addr = x_addr,
            .w_addr = lin.w,
            .s_addr = lin.s,
            .b_addr = lin.b,
            .y_addr = y_addr,
            .extra_addr = extra_addr,
            .M = M,
            .K = K,
            .group_size = lin.group_size,
            .S = S,
            .out_mode = out_mode,
            .split_k = 1,
        };
        if (S >= 16) {
            std.debug.assert(out_mode <= 4);
            std.debug.assert((K & 63) == 0);
            if (M <= 32 and out_mode <= 3) {
                try g.addDispatch(self.kernels.qmm_affine8_small_m, .{ (S + 3) / 4, (M + 3) / 4, 1 }, std.mem.asBytes(&args), barrier_after);
            } else if (M <= 512) {
                try g.addDispatch(self.kernels.qmm_affine8_gemm_m32, .{ (M + 31) / 32, (S + 31) / 32, 1 }, std.mem.asBytes(&args), barrier_after);
            } else {
                try g.addDispatch(self.kernels.qmm_affine8_gemm, .{ (M + 63) / 64, (S + 127) / 128, 1 }, std.mem.asBytes(&args), barrier_after);
            }
        } else if (S == 2) {
            try g.addDispatch(self.kernels.qmm_affine8_s2, .{ (M + 3) / 4, 1, 1 }, std.mem.asBytes(&args), barrier_after);
        } else {
            try g.addDispatch(self.kernels.qmm_affine8, .{ (M + 3) / 4, S, 1 }, std.mem.asBytes(&args), barrier_after);
        }
    }

    fn recordHcMix(
        self: *const Qwen4Agx,
        g: *replay.AgxReplayGraph,
        hc: HcWeights,
        hyper_addr: u64,
        S: u32,
    ) !void {
        const has_inj = (hc.inject.w != 0);
        if (S == 1) {
            const nd = q4_abi.HcNormDownArgs{
                .hyper_addr = hyper_addr,
                .hc_norm_addr = hc.hc_norm,
                .hc_normed_addr = self.dAddr(self.sl.hc_normed),
                .down_w_addr = hc.down.w,
                .down_s_addr = hc.down.s,
                .down_b_addr = hc.down.b,
                .down_out_addr = self.dAddr(self.sl.hc_down),
                .inj_w_addr = hc.inject.w,
                .inj_s_addr = hc.inject.s,
                .inj_b_addr = hc.inject.b,
                .inj_out_addr = if (has_inj) self.dAddr(self.sl.hc_inject) else 0,
                .eps = RMS_EPS,
            };
            try g.addDispatch(self.kernels.hc_norm_down, .{ if (has_inj) 65 else 64, 1, 1 }, std.mem.asBytes(&nd), .g13x);

            const up = q4_abi.HcFuseArgs{
                .a_addr = self.dAddr(self.sl.hc_down),
                .b_addr = hc.up.w,
                .c_addr = hc.up.s,
                .d_addr = hc.up.b,
                .e_addr = self.dAddr(self.sl.hc_normed),
                .f_addr = self.dAddr(self.sl.mixed),
                .dim = DIM,
                .lowrank = HC_LOWRANK,
                .eps = RMS_EPS,
                .mode = 1,
            };
            try g.addDispatch(self.kernels.hc_fuse, .{ DIM / 4, 1, 1 }, std.mem.asBytes(&up), .g13x);
        } else if (S == 2) {
            const nd = q4_abi.HcNormDownArgs{
                .hyper_addr = hyper_addr,
                .hc_norm_addr = hc.hc_norm,
                .hc_normed_addr = self.dAddr(self.sl.hc_normed),
                .down_w_addr = hc.down.w,
                .down_s_addr = hc.down.s,
                .down_b_addr = hc.down.b,
                .down_out_addr = self.dAddr(self.sl.hc_down),
                .inj_w_addr = hc.inject.w,
                .inj_s_addr = hc.inject.s,
                .inj_b_addr = hc.inject.b,
                .inj_out_addr = if (has_inj) self.dAddr(self.sl.hc_inject) else 0,
                .eps = RMS_EPS,
            };
            try g.addDispatch(self.kernels.hc_norm_down, .{ if (has_inj) 65 else 64, 2, 1 }, std.mem.asBytes(&nd), .g13x);

            const up = q4_abi.HcFuseArgs{
                .a_addr = self.dAddr(self.sl.hc_down),
                .b_addr = hc.up.w,
                .c_addr = hc.up.s,
                .d_addr = hc.up.b,
                .e_addr = self.dAddr(self.sl.hc_normed),
                .f_addr = self.dAddr(self.sl.mixed),
                .dim = DIM,
                .lowrank = HC_LOWRANK,
                .eps = RMS_EPS,
                .mode = 4,
            };
            try g.addDispatch(self.kernels.hc_up_s2, .{ DIM / 4, 1, 1 }, std.mem.asBytes(&up), .g13x);
        } else {
            const norm = q4_abi.HcFuseArgs{
                .a_addr = hyper_addr,
                .b_addr = hc.hc_norm,
                .c_addr = self.dAddr(self.sl.hc_normed),
                .dim = DIM,
                .lowrank = HC_LOWRANK,
                .eps = RMS_EPS,
                .mode = 0,
            };
            try g.addDispatch(self.kernels.hc_fuse, .{ HC_COUNT, S, 1 }, std.mem.asBytes(&norm), .g13x);

            try self.recordQmm8(g, hc.down, self.dAddr(self.sl.hc_normed), self.dAddr(self.sl.hc_down), 0, HC_LOWRANK, HC_DIM, S, 2, if (has_inj) .none else .g13x);
            if (has_inj) {
                try self.recordQmm8(g, hc.inject, self.dAddr(self.sl.hc_normed), self.dAddr(self.sl.hc_inject), 0, HC_COUNT, HC_DIM, S, 3, .g13x);
            }

            if (S >= 32) {
                const upg = q4_abi.HcUpGemmArgs{
                    .down_act_addr = self.dAddr(self.sl.hc_down),
                    .up_w_addr = hc.up.w,
                    .up_s_addr = hc.up.s,
                    .up_b_addr = hc.up.b,
                    .normed_addr = self.dAddr(self.sl.hc_normed),
                    .mixed_addr = self.dAddr(self.sl.mixed),
                    .dim = DIM,
                    .S = S,
                    .eps = RMS_EPS,
                };
                try g.addDispatch(self.kernels.hc_up_gemm, .{ (DIM + 63) / 64, (S + 63) / 64, 1 }, std.mem.asBytes(&upg), .g13x);
            } else {
                const up = q4_abi.HcFuseArgs{
                    .a_addr = self.dAddr(self.sl.hc_down),
                    .b_addr = hc.up.w,
                    .c_addr = hc.up.s,
                    .d_addr = hc.up.b,
                    .e_addr = self.dAddr(self.sl.hc_normed),
                    .f_addr = self.dAddr(self.sl.mixed),
                    .dim = DIM,
                    .lowrank = HC_LOWRANK,
                    .eps = RMS_EPS,
                    .mode = 1,
                };
                try g.addDispatch(self.kernels.hc_fuse, .{ DIM / 4, S, 1 }, std.mem.asBytes(&up), .g13x);
            }
        }
    }

    fn recordMoeBlock(
        self: *const Qwen4Agx,
        g: *replay.AgxReplayGraph,
        lw: LayerWeights,
        hyper_addr: u64,
        S: u32,
    ) !void {
        // 1. Router logits + shared expert gate/up + shared expert scalar gate concurrently!
        if (S >= 16) {
            const rg = q4_abi.MoeRouterGemmArgs{
                .x_addr = self.dAddr(self.sl.mixed),
                .w_addr = lw.router_w,
                .out_addr = self.dAddr(self.sl.router_logits),
                .dim = DIM,
                .num_experts = NUM_EXPERTS,
                .S = S,
            };
            try g.addDispatch(self.kernels.moe_router_gemm, .{ NUM_EXPERTS / 32, (S + 63) / 64, 1 }, std.mem.asBytes(&rg), .none);
        } else if (S == 2) {
            const rp = q4_abi.MoeRouterArgs{
                .x_addr = self.dAddr(self.sl.mixed),
                .w_addr = lw.router_w,
                .idx_out_addr = self.dAddr(self.sl.router_logits),
                .dim = DIM,
                .num_experts = NUM_EXPERTS,
                .top_k = TOP_K,
                .phase = 2,
            };
            try g.addDispatch(self.kernels.moe_router, .{ NUM_EXPERTS / 4, 1, 1 }, std.mem.asBytes(&rp), .none);
        } else {
            const rp = q4_abi.MoeRouterArgs{
                .x_addr = self.dAddr(self.sl.mixed),
                .w_addr = lw.router_w,
                .idx_out_addr = self.dAddr(self.sl.router_logits),
                .dim = DIM,
                .num_experts = NUM_EXPERTS,
                .top_k = TOP_K,
                .phase = 0,
            };
            try g.addDispatch(self.kernels.moe_router, .{ NUM_EXPERTS / 4, S, 1 }, std.mem.asBytes(&rp), .none);
        }

        const sh_gu = q4_abi.ShGateUpArgs{
            .x_addr = self.dAddr(self.sl.mixed),
            .gw_addr = lw.sh_gate.w,
            .gs_addr = lw.sh_gate.s,
            .gb_addr = lw.sh_gate.b,
            .uw_addr = lw.sh_up.w,
            .us_addr = lw.sh_up.s,
            .ub_addr = lw.sh_up.b,
            .out_addr = self.dAddr(self.sl.sh_mid),
            .H = SHARED_INTER,
            .K = DIM,
        };
        if ((S & 1) == 0 and S >= 4) {
            try g.addDispatch(self.kernels.sh_gate_up_s2, .{ SHARED_INTER / 4, S / 2, 1 }, std.mem.asBytes(&sh_gu), .none);
        } else {
            try g.addDispatch(self.kernels.sh_gate_up, .{ SHARED_INTER / 4, S, 1 }, std.mem.asBytes(&sh_gu), .none);
        }
        try self.recordQmm8(g, lw.sh_expert_gate, self.dAddr(self.sl.mixed), self.dAddr(self.sl.sh_egate), 0, 1, DIM, S, 0, .g13x);

        // 2. Router top-8 selection! Run sh_down concurrently with router phase=1 (hides 1-WG router behind 512-WG sh_down!)
        const rp1 = q4_abi.MoeRouterArgs{
            .x_addr = self.dAddr(self.sl.router_logits),
            .w_addr = 0,
            .idx_out_addr = self.dAddr(self.sl.top8_idx),
            .w_out_addr = self.dAddr(self.sl.top8_w),
            .dim = S,
            .num_experts = NUM_EXPERTS,
            .top_k = TOP_K,
            .phase = 1,
        };
        try g.addDispatch(self.kernels.moe_router, .{ (S + 3) / 4, 1, 1 }, std.mem.asBytes(&rp1), .none);
        try self.recordQmm8(g, lw.sh_down, self.dAddr(self.sl.sh_mid), self.dAddr(self.sl.sh_out), 0, DIM, SHARED_INTER, S, 0, .g13x);

        // 3. Routed 256-expert Q4 MoE!
        if (S >= 16) {
            const max_tiles: u32 = @min(MAX_MOE_TILES, @min(S * TOP_K, NUM_EXPERTS + (S * TOP_K) / 16));
            const grp = q4_abi.MoeGroupArgs{
                .idx_addr = self.dAddr(self.sl.top8_idx),
                .tile_expert_addr = self.dAddr(self.sl.tile_expert),
                .tile_count_addr = self.dAddr(self.sl.tile_count),
                .tile_sk_addr = self.dAddr(self.sl.tile_sk),
                .num_tiles_addr = self.dAddr(self.sl.num_tiles),
                .total_pairs = S * TOP_K,
                .max_tiles = max_tiles,
            };
            try g.addDispatch(self.kernels.moe_group, .{ 1, 1, 1 }, std.mem.asBytes(&grp), .g13x);

            const gu = q4_abi.MoeGateUpGemmArgs{
                .x_addr = self.dAddr(self.sl.mixed),
                .gw_addr = lw.exp_gate.w,
                .gs_addr = lw.exp_gate.s,
                .gb_addr = lw.exp_gate.b,
                .uw_addr = lw.exp_up.w,
                .us_addr = lw.exp_up.s,
                .ub_addr = lw.exp_up.b,
                .tile_expert_addr = self.dAddr(self.sl.tile_expert),
                .tile_count_addr = self.dAddr(self.sl.tile_count),
                .tile_sk_addr = self.dAddr(self.sl.tile_sk),
                .num_tiles_addr = self.dAddr(self.sl.num_tiles),
                .out_addr = self.dAddr(self.sl.moe_mid),
                .H = MOE_INTER,
                .K = DIM,
            };
            try g.addDispatch(self.kernels.moe_gate_up_gemm, .{ MOE_INTER / 64, max_tiles, 1 }, std.mem.asBytes(&gu), .g13x);

            const dn = q4_abi.MoeDownGemmArgs{
                .mid_addr = self.dAddr(self.sl.moe_mid),
                .w_addr = lw.exp_down.w,
                .s_addr = lw.exp_down.s,
                .b_addr = lw.exp_down.b,
                .tile_expert_addr = self.dAddr(self.sl.tile_expert),
                .tile_count_addr = self.dAddr(self.sl.tile_count),
                .tile_sk_addr = self.dAddr(self.sl.tile_sk),
                .num_tiles_addr = self.dAddr(self.sl.num_tiles),
                .out_addr = self.dAddr(self.sl.moe_down_tmp),
                .M = DIM,
                .K = MOE_INTER,
            };
            try g.addDispatch(self.kernels.moe_down_gemm, .{ DIM / 128, max_tiles, 1 }, std.mem.asBytes(&dn), .g13x);

            const comb = q4_abi.MoeDownCombineArgs{
                .mid_addr = self.dAddr(self.sl.moe_down_tmp),
                .w_addr = self.dAddr(self.sl.sh_out),
                .s_addr = self.dAddr(self.sl.sh_egate),
                .b_addr = self.dAddr(self.sl.hc_inject),
                .idx_addr = self.dAddr(self.sl.top8_w),
                .out_addr = hyper_addr,
                .M = DIM,
                .K = MOE_INTER,
                .top_k = TOP_K,
                .group_size = 64,
                .phase = 1,
            };
            try g.addDispatch(self.kernels.moe_down_combine, .{ DIM / 128, S, 1 }, std.mem.asBytes(&comb), .g13x);
        } else if (S >= 2 and S <= 8) {
            const gu2 = q4_abi.MoeGateUpS2Args{
                .x_addr = self.dAddr(self.sl.mixed),
                .gw_addr = lw.exp_gate.w,
                .gs_addr = lw.exp_gate.s,
                .gb_addr = lw.exp_gate.b,
                .uw_addr = lw.exp_up.w,
                .us_addr = lw.exp_up.s,
                .ub_addr = lw.exp_up.b,
                .idx_addr = self.dAddr(self.sl.top8_idx),
                .out_addr = self.dAddr(self.sl.moe_mid),
                .H = MOE_INTER,
                .K = DIM,
                .top_k = TOP_K,
                .group_size = 64,
                .S = S,
            };
            try g.addDispatch(self.kernels.moe_gate_up_s2, .{ MOE_INTER / 4, S * TOP_K, 1 }, std.mem.asBytes(&gu2), .g13x);

            const dn1 = q4_abi.MoeDownFusedArgs{
                .mid_addr = self.dAddr(self.sl.moe_mid),
                .w_addr = lw.exp_down.w,
                .s_addr = lw.exp_down.s,
                .b_addr = lw.exp_down.b,
                .idx_addr = self.dAddr(self.sl.top8_idx),
                .rw_addr = self.dAddr(self.sl.top8_w),
                .sh_out_addr = self.dAddr(self.sl.sh_out),
                .sh_egate_addr = self.dAddr(self.sl.sh_egate),
                .hc_inject_addr = self.dAddr(self.sl.hc_inject),
                .hyper_addr = hyper_addr,
                .M = DIM,
                .K = MOE_INTER,
            };
            try g.addDispatch(self.kernels.moe_down_fused, .{ DIM / 4, S, 1 }, std.mem.asBytes(&dn1), .g13x);
        } else {
            const gu1 = q4_abi.MoeGateUpArgs{
                .x_addr = self.dAddr(self.sl.mixed),
                .gw_addr = lw.exp_gate.w,
                .gs_addr = lw.exp_gate.s,
                .gb_addr = lw.exp_gate.b,
                .uw_addr = lw.exp_up.w,
                .us_addr = lw.exp_up.s,
                .ub_addr = lw.exp_up.b,
                .idx_addr = self.dAddr(self.sl.top8_idx),
                .out_addr = self.dAddr(self.sl.moe_mid),
                .H = MOE_INTER,
                .K = DIM,
                .top_k = TOP_K,
                .group_size = 64,
            };
            try g.addDispatch(self.kernels.moe_gate_up, .{ MOE_INTER / 4, TOP_K, S }, std.mem.asBytes(&gu1), .g13x);

            const dn1 = q4_abi.MoeDownFusedArgs{
                .mid_addr = self.dAddr(self.sl.moe_mid),
                .w_addr = lw.exp_down.w,
                .s_addr = lw.exp_down.s,
                .b_addr = lw.exp_down.b,
                .idx_addr = self.dAddr(self.sl.top8_idx),
                .rw_addr = self.dAddr(self.sl.top8_w),
                .sh_out_addr = self.dAddr(self.sl.sh_out),
                .sh_egate_addr = self.dAddr(self.sl.sh_egate),
                .hc_inject_addr = self.dAddr(self.sl.hc_inject),
                .hyper_addr = hyper_addr,
                .M = DIM,
                .K = MOE_INTER,
            };
            try g.addDispatch(self.kernels.moe_down_fused, .{ DIM / 4, S, 1 }, std.mem.asBytes(&dn1), .g13x);
        }
    }

    fn recordAttnQkRope(
        self: *const Qwen4Agx,
        g: *replay.AgxReplayGraph,
        kv_base: u64,
        ac: AttnCacheEntry,
        qg_addr: u64,
        k_addr: u64,
        v_addr: u64,
        q_norm: u64,
        k_norm: u64,
        q_out_addr: u64,
        pos0: u32,
        S: u32,
        pos_addr: u64,
    ) !void {
        const qkr = q4_abi.AttnQkRopeQ8Args{
            .qg_in_addr = qg_addr,
            .k_in_addr = k_addr,
            .v_in_addr = v_addr,
            .q_norm_addr = q_norm,
            .k_norm_addr = k_norm,
            .q_out_addr = q_out_addr,
            .k_cache_addr = kv_base + ac.k_off,
            .v_cache_addr = kv_base + ac.v_off,
            .k_scale_addr = kv_base + ac.ks_off,
            .v_scale_addr = kv_base + ac.vs_off,
            .pos0 = pos0,
            .max_ctx = self.max_ctx,
            .rope_theta = ROPE_THETA,
            .eps = RMS_EPS,
            .pos_addr = pos_addr,
        };
        try g.addDispatch(self.kernels.attn_qk_rope_q8, .{ 20, S, 1 }, std.mem.asBytes(&qkr), .g13x);
    }

    fn recordAttnSdpaOrFlash(
        self: *const Qwen4Agx,
        g: *replay.AgxReplayGraph,
        kv_base: u64,
        ac: AttnCacheEntry,
        q_addr: u64,
        qg_addr: u64,
        out_addr: u64,
        pos0: u32,
        S: u32,
        bk: usize,
        pos_addr: u64,
    ) !void {
        if (S >= 16 and pos_addr == 0 and (pos0 + S) >= 512) {
            const total_keys: u32 = pos0 + S;
            const q_rows_total: u32 = S * 8;
            const scale: f32 = 1.0 / @sqrt(@as(f32, ATTN_HD));
            var k_start: u32 = 0;
            while (k_start < total_keys) {
                const k_len: u32 = @min(ATTN_K_SUPER, total_keys - k_start);
                const is_last: u32 = if (k_start + k_len >= total_keys) 1 else 0;
                const qk = q4_abi.AttnQkGemmArgs{
                    .q_addr = q_addr,
                    .k_cache_addr = kv_base + ac.k_off,
                    .k_scale_addr = kv_base + ac.ks_off,
                    .scores_addr = self.dAddr(self.sl.attn_scores),
                    .pos0 = pos0,
                    .max_ctx = self.max_ctx,
                    .S = S,
                    .k_start = k_start,
                    .k_len = k_len,
                    .k_stride = ATTN_K_SUPER,
                    .scale = scale,
                };
                try g.addDispatch(self.kernels.attn_qk_gemm, .{ (k_len + 63) / 64, (q_rows_total + 127) / 128, ATTN_NKV }, std.mem.asBytes(&qk), .g13x);

                const sm = q4_abi.AttnSoftmaxArgs{
                    .scores_addr = self.dAddr(self.sl.attn_scores),
                    .v_scale_addr = kv_base + ac.vs_off,
                    .p_addr = self.dAddr(self.sl.attn_p),
                    .ml_addr = self.dAddr(self.sl.attn_ml),
                    .alpha_addr = self.dAddr(self.sl.attn_alpha),
                    .pos0 = pos0,
                    .max_ctx = self.max_ctx,
                    .S = S,
                    .k_start = k_start,
                    .k_len = k_len,
                    .k_stride = ATTN_K_SUPER,
                };
                try g.addDispatch(self.kernels.attn_softmax, .{ (q_rows_total + 7) / 8, ATTN_NKV, 1 }, std.mem.asBytes(&sm), .g13x);

                const pv = q4_abi.AttnPvGemmArgs{
                    .p_addr = self.dAddr(self.sl.attn_p),
                    .v_cache_addr = kv_base + ac.v_off,
                    .qg_addr = qg_addr,
                    .o_acc_addr = self.dAddr(self.sl.attn_o_acc),
                    .ml_addr = self.dAddr(self.sl.attn_ml),
                    .alpha_addr = self.dAddr(self.sl.attn_alpha),
                    .out_addr = out_addr,
                    .pos0 = pos0,
                    .max_ctx = self.max_ctx,
                    .S = S,
                    .k_start = k_start,
                    .k_len = k_len,
                    .k_stride = ATTN_K_SUPER,
                    .is_last = is_last,
                };
                try g.addDispatch(self.kernels.attn_pv_gemm, .{ ATTN_HD / 64, (q_rows_total + 127) / 128, ATTN_NKV }, std.mem.asBytes(&pv), .g13x);
                k_start += k_len;
            }
            return;
        }
        if (S >= 3 and pos_addr == 0) {
            const fl = q4_abi.AttnFlashQ8Args{
                .q_addr = q_addr,
                .qg_addr = qg_addr,
                .k_cache_addr = kv_base + ac.k_off,
                .v_cache_addr = kv_base + ac.v_off,
                .k_scale_addr = kv_base + ac.ks_off,
                .v_scale_addr = kv_base + ac.vs_off,
                .out_addr = out_addr,
                .pos0 = pos0,
                .max_ctx = self.max_ctx,
                .scale = 1.0 / @sqrt(@as(f32, ATTN_HD)),
                .S = S,
            };
            try g.addDispatch(self.kernels.attn_flash_q8, .{ ATTN_NH, (S + 15) / 16, 1 }, std.mem.asBytes(&fl), .g13x);
            return;
        }

        if (S <= 2 and bk >= 4) {
            // High-occupancy 3-pass long-ctx decode attention v2!
            // Reuses existing attn_scores (<=16 MiB), attn_o_acc (tile_max <=256 KiB), attn_p (<=8 MiB),
            // attn_ml (l_part <=2 KiB), attn_split (<=2.4 MiB) — ZERO extra UMA bytes!
            const k_stride: u32 = (self.max_ctx + 31) & ~@as(u32, 31);
            const max_tiles: u32 = (self.max_ctx + 127) / 128;
            const sm_splits: u32 = 16;
            const bucket_max_kv: u32 = if (pos_addr == 0)
                @min(pos0 + S, self.max_ctx)
            else switch (bk) {
                4 => @min(16384 + S, self.max_ctx),
                5 => @min(32768 + S, self.max_ctx),
                6 => @min(65536 + S, self.max_ctx),
                else => self.max_ctx,
            };
            const scale: f32 = 1.0 / @sqrt(@as(f32, ATTN_HD));
            const qkd = q4_abi.AttnQkDecArgs{
                .q_addr = q_addr,
                .k_cache_addr = kv_base + ac.k_off,
                .k_scale_addr = kv_base + ac.ks_off,
                .scores_addr = self.dAddr(self.sl.attn_scores),
                .tile_max_addr = self.dAddr(self.sl.attn_o_acc),
                .pos_addr = pos_addr,
                .pos0 = pos0,
                .max_ctx = self.max_ctx,
                .S = S,
                .k_stride = k_stride,
                .max_tiles = max_tiles,
                .scale = scale,
            };
            try g.addDispatch(self.kernels.attn_qk_dec, .{ (bucket_max_kv + 127) / 128, ATTN_NKV, 1 }, std.mem.asBytes(&qkd), .g13x);

            const smd = q4_abi.AttnSoftmaxDecArgs{
                .scores_addr = self.dAddr(self.sl.attn_scores),
                .tile_max_addr = self.dAddr(self.sl.attn_o_acc),
                .v_scale_addr = kv_base + ac.vs_off,
                .p_addr = self.dAddr(self.sl.attn_p),
                .l_part_addr = self.dAddr(self.sl.attn_ml),
                .pos_addr = pos_addr,
                .pos0 = pos0,
                .max_ctx = self.max_ctx,
                .S = S,
                .k_stride = k_stride,
                .max_tiles = max_tiles,
                .sm_splits = sm_splits,
            };
            try g.addDispatch(self.kernels.attn_softmax_dec, .{ S * 8, ATTN_NKV, sm_splits }, std.mem.asBytes(&smd), .g13x);

            // Full-256-dim PV map: 48-core wave-aligned split counts (48 -> 96 WGs = 2.0/core, 72 -> 144 WGs = 3.0/core)
            const pv_splits: u32 = if (bk == 4) 48 else 72;
            var pvd = q4_abi.AttnPvDecArgs{
                .p_addr = self.dAddr(self.sl.attn_p),
                .v_cache_addr = kv_base + ac.v_off,
                .qg_addr = qg_addr,
                .l_part_addr = self.dAddr(self.sl.attn_ml),
                .split_addr = self.dAddr(self.sl.attn_split),
                .out_addr = out_addr,
                .pos_addr = pos_addr,
                .pos0 = pos0,
                .max_ctx = self.max_ctx,
                .S = S,
                .k_stride = k_stride,
                .num_splits = pv_splits,
                .sm_splits = sm_splits,
                .phase = 0,
            };
            try g.addDispatch(self.kernels.attn_pv_dec, .{ 1, ATTN_NKV, pv_splits }, std.mem.asBytes(&pvd), .g13x);
            pvd.phase = 1;
            try g.addDispatch(self.kernels.attn_pv_dec, .{ ATTN_NH, S, 1 }, std.mem.asBytes(&pvd), .g13x);
            return;
        }

        const num_splits = bucketNumSplits(bk, S);
        var sdpa = q4_abi.AttnSdpaQ8Args{
            .q_addr = q_addr,
            .qg_addr = qg_addr,
            .k_cache_addr = kv_base + ac.k_off,
            .v_cache_addr = kv_base + ac.v_off,
            .k_scale_addr = kv_base + ac.ks_off,
            .v_scale_addr = kv_base + ac.vs_off,
            .out_addr = out_addr,
            .split_addr = self.dAddr(self.sl.attn_split),
            .pos0 = pos0,
            .max_ctx = self.max_ctx,
            .scale = 1.0 / @sqrt(@as(f32, ATTN_HD)),
            .num_splits = num_splits,
            .phase = if (num_splits > 1) 1 else 0,
            .s_total = S,
            .pos_addr = pos_addr,
        };
        if (num_splits > 1) {
            try g.addDispatch(self.kernels.attn_sdpa_q8_cm, .{ ATTN_NKV, (S + 1) / 2, num_splits }, std.mem.asBytes(&sdpa), .g13x);
            sdpa.phase = 2;
            try g.addDispatch(self.kernels.attn_sdpa_q8, .{ ATTN_NH, S, 1 }, std.mem.asBytes(&sdpa), .g13x);
        } else {
            try g.addDispatch(self.kernels.attn_sdpa_q8, .{ ATTN_NH, S, 1 }, std.mem.asBytes(&sdpa), .g13x);
        }
    }

    fn recordMtpStep(
        self: *const Qwen4Agx,
        g: *replay.AgxReplayGraph,
        mtp: MtpWeights,
        tok_ids_addr: u64,
        hidden_in_addr: u64,
        S: u32,
        pos0: u32,
        bk: usize,
        out_tok_addr: u64,
        compute_logits: bool,
        pos_addr_qk: u64,
        pos_addr_sdpa: u64,
    ) !void {
        // 1. Embed affine8 (1 stream -> sl.ple_emb[S, 2048] reused as temp)
        const emb = q4_abi.EmbedAffine8Args{
            .w_addr = self.embed_tokens.w,
            .s_addr = self.embed_tokens.s,
            .b_addr = self.embed_tokens.b,
            .out_bf16 = self.dAddr(self.sl.ple_emb),
            .tok_ids_addr = tok_ids_addr,
            .tok_id = 0,
            .dim = DIM,
            .group_size = self.embed_tokens.group_size,
            .tile_count = 1,
        };
        try g.addDispatch(self.kernels.embed_affine8, .{ S, 1, 1 }, std.mem.asBytes(&emb), .g13x);

        // 2. Concurrent pre_fc_norm_embedding & pre_fc_norm_hidden
        const ne = q4_abi.MtpPrepArgs{
            .a_addr = self.dAddr(self.sl.ple_emb),
            .b_addr = mtp.pre_fc_norm_embedding,
            .c_addr = self.dAddr(self.sl.ple_val),
            .dim = DIM,
            .eps = RMS_EPS,
            .mode = 0,
        };
        const nh = q4_abi.MtpPrepArgs{
            .a_addr = hidden_in_addr,
            .b_addr = mtp.pre_fc_norm_hidden,
            .c_addr = self.dAddr(self.sl.hc_normed),
            .dim = HC_DIM,
            .eps = RMS_EPS,
            .mode = 0,
        };
        try g.addDispatch(self.kernels.mtp_prep, .{ S, 1, 1 }, std.mem.asBytes(&ne), .none);
        try g.addDispatch(self.kernels.mtp_prep, .{ S, 1, 1 }, std.mem.asBytes(&nh), .g13x);

        // 3. Concurrent fc_embedding (S rows) & fc_hidden (S * 4 stream rows)
        try self.recordQmm8(g, mtp.fc_embedding, self.dAddr(self.sl.ple_val), self.dAddr(self.sl.block_out), 0, DIM, DIM, S, 0, .none);
        try self.recordQmm8(g, mtp.fc_hidden, self.dAddr(self.sl.hc_normed), self.dAddr(self.sl.ple_key), 0, DIM, DIM, S * HC_COUNT, 0, .g13x);

        // 4. Broadcast combine into 4 HC streams -> sl.hyper[S, 8192]
        const cb = q4_abi.MtpPrepArgs{
            .a_addr = self.dAddr(self.sl.ple_key),
            .b_addr = self.dAddr(self.sl.block_out),
            .c_addr = self.dAddr(self.sl.hyper),
            .dim = DIM,
            .eps = RMS_EPS,
            .mode = 1,
        };
        try g.addDispatch(self.kernels.mtp_prep, .{ DIM / 256, S, 1 }, std.mem.asBytes(&cb), .g13x);

        // 5. MTP Full-Attention layer
        const lw = mtp.layer;
        const kv_base = self.mtp_kv_buf.?.gpu_va;
        try self.recordHcMix(g, lw.attn_hc, self.dAddr(self.sl.hyper), S);
        if (compute_logits) {
            try self.recordQmm8(g, lw.q_proj, self.dAddr(self.sl.mixed), self.dAddr(self.sl.attn_qg), 0, ATTN_QG_DIM, DIM, S, 0, .none);
        }
        try self.recordQmm8(g, lw.k_proj, self.dAddr(self.sl.mixed), self.dAddr(self.sl.attn_k), 0, ATTN_KV_DIM, DIM, S, 0, .none);
        try self.recordQmm8(g, lw.v_proj, self.dAddr(self.sl.mixed), self.dAddr(self.sl.attn_v), 0, ATTN_KV_DIM, DIM, S, 0, .g13x);

        try self.recordAttnQkRope(
            g,
            kv_base,
            self.mtp_kv_cache,
            self.dAddr(self.sl.attn_qg),
            self.dAddr(self.sl.attn_k),
            self.dAddr(self.sl.attn_v),
            lw.q_norm,
            lw.k_norm,
            if (compute_logits) self.dAddr(self.sl.attn_q) else 0,
            pos0,
            S,
            pos_addr_qk,
        );
        if (!compute_logits) return;

        // Only LAST token (S - 1) needs SDPA, o_proj, MoE, final_mixer, LM head, Argmax!
        const last_s: u64 = @as(u64, S - 1);
        const last_h_addr = self.dAddr(self.sl.hyper) + last_s * HC_DIM * 2;

        try self.recordAttnSdpaOrFlash(
            g,
            kv_base,
            self.mtp_kv_cache,
            self.dAddr(self.sl.attn_q) + last_s * ATTN_Q_DIM * 2,
            self.dAddr(self.sl.attn_qg) + last_s * ATTN_QG_DIM * 2,
            self.dAddr(self.sl.attn_out),
            pos0 + (S - 1),
            1,
            bk,
            pos_addr_sdpa,
        );
        try self.recordQmm8(g, lw.o_proj, self.dAddr(self.sl.attn_out), last_h_addr, self.dAddr(self.sl.hc_inject) + last_s * HC_COUNT * 4, DIM, ATTN_Q_DIM, 1, 4, .g13x);

        try self.recordHcMix(g, lw.mlp_hc, last_h_addr, 1);
        try self.recordMoeBlock(g, lw, last_h_addr, 1);

        try self.recordHcMix(g, mtp.final_mixer, last_h_addr, 1);
        const lm = q4_abi.QmmAffine6Args{
            .x_addr = self.dAddr(self.sl.mixed),
            .w_addr = self.lm_head.w,
            .s_addr = self.lm_head.s,
            .b_addr = self.lm_head.b,
            .y_addr = self.dAddr(self.sl.mtp_logits_bf16),
            .M = VOCAB,
            .K = DIM,
            .group_size = self.lm_head.group_size,
            .S = 1,
        };
        try g.addDispatch(self.kernels.qmm_affine6, .{ (VOCAB + 3) / 4, 1, 1 }, std.mem.asBytes(&lm), .g13x);

        const am0 = q4_abi.ArgmaxFastArgs{
            .logits_bf16 = self.dAddr(self.sl.mtp_logits_bf16),
            .part_val_addr = self.dAddr(self.sl.argmax_part_val),
            .part_idx_addr = self.dAddr(self.sl.argmax_part_idx),
            .out_tok_addr = out_tok_addr,
            .out_val_addr = 0,
            .cand_cnt_addr = 0,
            .vocab_size = VOCAB,
            .phase = 0,
        };
        try g.addDispatch(self.kernels.argmax_fast, .{ 64, 1, 1 }, std.mem.asBytes(&am0), .g13x);
        var am1 = am0;
        am1.phase = 1;
        try g.addDispatch(self.kernels.argmax_fast, .{ 1, 1, 1 }, std.mem.asBytes(&am1), .g13x);
    }

    fn recordPrefillMtpObserve(
        self: *const Qwen4Agx,
        g: *replay.AgxReplayGraph,
        S: u32,
        is_first: bool,
        mtp_pos0: u32,
    ) !void {
        if (!is_first) {
            const cp_tail = q4_abi.MtpPrepArgs{
                .a_addr = self.dAddr(self.sl.mtp_prev_tail),
                .c_addr = self.dAddr(self.sl.mtp_hidden_in),
                .dim = HC_DIM,
                .eps = 0.0,
                .mode = 2,
            };
            // Barrier before cp_save overwrites mtp_prev_tail!
            try g.addDispatch(self.kernels.mtp_prep, .{ HC_DIM / 256, 1, 1 }, std.mem.asBytes(&cp_tail), .g13x);
        }
        if (S > 1) {
            const shift: u64 = if (!is_first) 1 else 0;
            const cp_mid = q4_abi.MtpPrepArgs{
                .a_addr = self.dAddr(self.sl.hyper),
                .c_addr = self.dAddr(self.sl.mtp_hidden_in) + shift * HC_DIM * 2,
                .dim = HC_DIM * (S - 1),
                .eps = 0.0,
                .mode = 2,
            };
            try g.addDispatch(self.kernels.mtp_prep, .{ (HC_DIM * (S - 1)) / 256, 1, 1 }, std.mem.asBytes(&cp_mid), .none);
        }
        const cp_save = q4_abi.MtpPrepArgs{
            .a_addr = self.dAddr(self.sl.hyper) + @as(u64, S - 1) * HC_DIM * 2,
            .c_addr = self.dAddr(self.sl.mtp_prev_tail),
            .dim = HC_DIM,
            .eps = 0.0,
            .mode = 2,
        };
        try g.addDispatch(self.kernels.mtp_prep, .{ HC_DIM / 256, 1, 1 }, std.mem.asBytes(&cp_save), .g13x);

        const obs_count: u32 = if (is_first) (S - 1) else S;
        if (obs_count > 0) {
            const obs_tok_addr = self.ioAddr(self.io_layout.tok_ids) + (if (is_first) @as(u64, 4) else @as(u64, 0));
            try self.recordMtpStep(
                g,
                self.mtp.?,
                obs_tok_addr,
                self.dAddr(self.sl.mtp_hidden_in),
                obs_count,
                mtp_pos0,
                0,
                0,
                false,
                0,
                0,
            );
        }
    }

    fn recordForward(
        self: *const Qwen4Agx,
        g: *replay.AgxReplayGraph,
        S: u32,
        pos0: u32,
        bk: usize,
        gdn_bank: u1,
        compute_head: bool,
        spec_verify_mtp: bool,
        use_dynamic_pos: bool,
    ) !void {
        const pos_ctrl_addr = if (use_dynamic_pos) self.ioAddr(self.io_layout.step_ctrl) else 0;
        const mtp_pos_qk_addr = if (use_dynamic_pos) (pos_ctrl_addr + 64) else 0;
        const mtp_pos_sdpa_addr = if (use_dynamic_pos) (pos_ctrl_addr + 128) else 0;

        // 1. Embed affine8 + 4x HC tile
        const emb = q4_abi.EmbedAffine8Args{
            .w_addr = self.embed_tokens.w,
            .s_addr = self.embed_tokens.s,
            .b_addr = self.embed_tokens.b,
            .out_bf16 = self.dAddr(self.sl.hyper),
            .tok_ids_addr = self.ioAddr(self.io_layout.tok_ids),
            .tok_id = 0,
            .dim = DIM,
            .group_size = self.embed_tokens.group_size,
            .tile_count = HC_COUNT,
        };
        try g.addDispatch(self.kernels.embed_affine8, .{ S, 1, 1 }, std.mem.asBytes(&emb), .g13x);

        const alt_bank: u1 = gdn_bank ^ 1;

        // 2. All 40 decoder layers
        for (self.layers) |lw| {
            if (lw.has_ple) {
                try self.recordQmm8(g, self.ple.key_proj, self.dAddr(self.sl.ple_emb), self.dAddr(self.sl.ple_key), 0, HC_DIM, DIM, S, 0, .none);
                try self.recordQmm8(g, self.ple.value_proj, self.dAddr(self.sl.ple_emb), self.dAddr(self.sl.ple_val), 0, DIM, DIM, S, 0, .g13x);

                const pg = q4_abi.PlePostArgs{
                    .a_addr = self.dAddr(self.sl.ple_key),
                    .b_addr = self.dAddr(self.sl.hyper),
                    .c_addr = self.dAddr(self.sl.ple_val),
                    .d_addr = self.ple.norm_key,
                    .e_addr = self.ple.norm_query,
                    .f_addr = self.ple.norm_conv,
                    .g_addr = self.dAddr(self.sl.ple_gated),
                    .h_addr = self.dAddr(self.sl.ple_conv_in),
                    .dim = DIM,
                    .S = S,
                    .eps = RMS_EPS,
                    .mode = 0,
                };
                try g.addDispatch(self.kernels.ple_post, .{ HC_COUNT, S, 1 }, std.mem.asBytes(&pg), .g13x);

                const pc = q4_abi.PlePostArgs{
                    .a_addr = self.dAddr(self.sl.ple_conv_in),
                    .b_addr = self.dAddr(self.sl.ple_gated),
                    .c_addr = self.dAddr(self.sl.hyper),
                    .d_addr = self.ple.conv1d_w,
                    .e_addr = self.dAddr(self.sl.ple_conv_state),
                    .f_addr = if (spec_verify_mtp) self.dAddr(self.sl.ple_conv_hist) else 0,
                    .dim = HC_DIM,
                    .S = S,
                    .eps = RMS_EPS,
                    .mode = 1,
                };
                try g.addDispatch(self.kernels.ple_post, .{ (HC_DIM + 255) / 256, 1, 1 }, std.mem.asBytes(&pc), .g13x);
            }

            // A. Attention / GDN HC Mix
            try self.recordHcMix(g, lw.attn_hc, self.dAddr(self.sl.hyper), S);

            // B. Token Mixer
            if (!lw.is_full_attn) {
                const gc = self.gdn_caches[lw.gdn_slot];
                const qkv_silu_addr = if (spec_verify_mtp) self.gdnAddr(gc.spec_qkv_off) else self.dAddr(self.sl.gdn_qkv_silu);
                const a_addr = if (spec_verify_mtp) self.gdnAddr(gc.spec_a_off) else self.dAddr(self.sl.gdn_a);
                const b_addr = if (spec_verify_mtp) self.gdnAddr(gc.spec_b_off) else self.dAddr(self.sl.gdn_b);
                const cur_st = self.gdnStateAddr(gc, gdn_bank);
                const out_st = if (spec_verify_mtp) self.gdnStateAddr(gc, alt_bank) else cur_st;

                if (S >= 16) {
                    // Prefill: WY-GDN chunkwise (C=16, 16x16x16 coopmat)!
                    try self.recordQmm8(g, lw.in_proj_qkv, self.dAddr(self.sl.mixed), self.dAddr(self.sl.gdn_qkv), 0, GDN_CONV_DIM, DIM, S, 0, .none);
                    try self.recordQmm8(g, lw.in_proj_a, self.dAddr(self.sl.mixed), a_addr, 0, GDN_NV, DIM, S, 0, .none);
                    try self.recordQmm8(g, lw.in_proj_b, self.dAddr(self.sl.mixed), b_addr, 0, GDN_NV, DIM, S, 0, .g13x);

                    const cv3 = q4_abi.GdnConvArgs{
                        .x_addr = self.dAddr(self.sl.gdn_qkv),
                        .state_addr = self.gdnAddr(gc.conv_off),
                        .w_addr = lw.gdn_conv_w,
                        .out_addr = qkv_silu_addr,
                        .C = GDN_CONV_DIM,
                        .key_dim = GDN_KEY_DIM,
                        .S = S,
                        .eps = RMS_EPS,
                        .mode = 3,
                    };
                    try g.addDispatch(self.kernels.gdn_conv, .{ 64, (S + 7) / 8, 1 }, std.mem.asBytes(&cv3), .g13x);

                    const cv4 = q4_abi.GdnConvArgs{
                        .x_addr = self.dAddr(self.sl.gdn_qkv),
                        .state_addr = self.gdnAddr(gc.conv_off),
                        .w_addr = lw.gdn_conv_w,
                        .out_addr = qkv_silu_addr,
                        .C = GDN_CONV_DIM,
                        .key_dim = GDN_KEY_DIM,
                        .S = S,
                        .eps = RMS_EPS,
                        .mode = 4,
                    };
                    try g.addDispatch(self.kernels.gdn_conv, .{ 64, 1, 1 }, std.mem.asBytes(&cv4), .none);

                    const wy = q4_abi.GdnWyPrepArgs{
                        .qkv_addr = qkv_silu_addr,
                        .a_addr = a_addr,
                        .b_addr = b_addr,
                        .A_log_addr = lw.gdn_A_log,
                        .dt_bias_addr = lw.gdn_dt_bias,
                        .wy_addr = self.dAddr(self.sl.gdn_wy),
                        .S = S,
                    };
                    try g.addDispatch(self.kernels.gdn_wy_prep, .{ (S + 15) / 16, GDN_NV, 1 }, std.mem.asBytes(&wy), .none);
                    try self.recordQmm8(g, lw.in_proj_z, self.dAddr(self.sl.mixed), self.dAddr(self.sl.gdn_z), 0, GDN_VAL_DIM, DIM, S, 0, .g13x);

                    const ch = q4_abi.GdnChunkArgs{
                        .qkv_addr = qkv_silu_addr,
                        .wy_addr = self.dAddr(self.sl.gdn_wy),
                        .state_addr = cur_st,
                        .state_out_addr = out_st,
                        .y_addr = self.dAddr(self.sl.gdn_y),
                        .S = S,
                        .flags = 3,
                    };
                    try g.addDispatch(self.kernels.gdn_chunk, .{ GDN_DV / 16, GDN_NV, 1 }, std.mem.asBytes(&ch), .g13x);

                    const rn = q4_abi.RmsNormGatedArgs{
                        .x_addr = self.dAddr(self.sl.gdn_y),
                        .z_addr = self.dAddr(self.sl.gdn_z),
                        .w_addr = lw.gdn_norm_w,
                        .out_addr = self.dAddr(self.sl.gdn_norm_out),
                        .eps = RMS_EPS,
                    };
                    try g.addDispatch(self.kernels.rmsnorm_gated, .{ GDN_NV, S, 1 }, std.mem.asBytes(&rn), .g13x);
                } else {
                    // Decode / small S (<= 15): fuse in_proj_z into Stage 1 + gdn_delta flags=7 (fused rmsnorm_gated -> -30 barriers/tok!)
                    try self.recordQmm8(g, lw.in_proj_qkv, self.dAddr(self.sl.mixed), self.dAddr(self.sl.gdn_qkv), 0, GDN_CONV_DIM, DIM, S, 0, .none);
                    try self.recordQmm8(g, lw.in_proj_z, self.dAddr(self.sl.mixed), self.dAddr(self.sl.gdn_z), 0, GDN_VAL_DIM, DIM, S, 0, .none);
                    try self.recordQmm8(g, lw.in_proj_a, self.dAddr(self.sl.mixed), a_addr, 0, GDN_NV, DIM, S, 0, .none);
                    try self.recordQmm8(g, lw.in_proj_b, self.dAddr(self.sl.mixed), b_addr, 0, GDN_NV, DIM, S, 0, .g13x);

                    const cv = q4_abi.GdnConvArgs{
                        .x_addr = self.dAddr(self.sl.gdn_qkv),
                        .state_addr = self.gdnAddr(gc.conv_off),
                        .w_addr = lw.gdn_conv_w,
                        .out_addr = qkv_silu_addr,
                        .hist_addr = if (spec_verify_mtp) self.gdnAddr(gc.hist_off) else 0,
                        .C = GDN_CONV_DIM,
                        .key_dim = GDN_KEY_DIM,
                        .S = S,
                        .eps = RMS_EPS,
                        .mode = 2,
                    };
                    try g.addDispatch(self.kernels.gdn_conv, .{ 64, 1, 1 }, std.mem.asBytes(&cv), .g13x);

                    const dl = q4_abi.GdnDeltaArgs{
                        .qkv_addr = qkv_silu_addr,
                        .a_addr = a_addr,
                        .b_addr = b_addr,
                        .A_log_addr = lw.gdn_A_log,
                        .dt_bias_addr = lw.gdn_dt_bias,
                        .state_addr = cur_st,
                        .state_out_addr = out_st,
                        .y_addr = self.dAddr(self.sl.gdn_y),
                        .z_addr = self.dAddr(self.sl.gdn_z),
                        .norm_w_addr = lw.gdn_norm_w,
                        .norm_out_addr = self.dAddr(self.sl.gdn_norm_out),
                        .sync_addr = self.dAddr(self.sl.gdn_sync),
                        .S = S,
                        .flags = 7, // write_y + write_state + fused rmsnorm_gated!
                        .eps = RMS_EPS,
                    };
                    try g.addDispatch(self.kernels.gdn_delta, .{ GDN_DV / 16, GDN_NV, 1 }, std.mem.asBytes(&dl), .g13x);
                }

                try self.recordQmm8(g, lw.out_proj_gdn, self.dAddr(self.sl.gdn_norm_out), self.dAddr(self.sl.hyper), self.dAddr(self.sl.hc_inject), DIM, GDN_VAL_DIM, S, 4, .g13x);
            } else {
                const ac = self.attn_caches[lw.attn_slot];
                const kv_base = self.attn_kv_buf.gpu_va;
                try self.recordQmm8(g, lw.q_proj, self.dAddr(self.sl.mixed), self.dAddr(self.sl.attn_qg), 0, ATTN_QG_DIM, DIM, S, 0, .none);
                try self.recordQmm8(g, lw.k_proj, self.dAddr(self.sl.mixed), self.dAddr(self.sl.attn_k), 0, ATTN_KV_DIM, DIM, S, 0, .none);
                try self.recordQmm8(g, lw.v_proj, self.dAddr(self.sl.mixed), self.dAddr(self.sl.attn_v), 0, ATTN_KV_DIM, DIM, S, 0, .g13x);

                try self.recordAttnQkRope(g, kv_base, ac, self.dAddr(self.sl.attn_qg), self.dAddr(self.sl.attn_k), self.dAddr(self.sl.attn_v), lw.q_norm, lw.k_norm, self.dAddr(self.sl.attn_q), pos0, S, pos_ctrl_addr);
                try self.recordAttnSdpaOrFlash(g, kv_base, ac, self.dAddr(self.sl.attn_q), self.dAddr(self.sl.attn_qg), self.dAddr(self.sl.attn_out), pos0, S, bk, pos_ctrl_addr);
                try self.recordQmm8(g, lw.o_proj, self.dAddr(self.sl.attn_out), self.dAddr(self.sl.hyper), self.dAddr(self.sl.hc_inject), DIM, ATTN_Q_DIM, S, 4, .g13x);
            }

            // C. MLP HC Mix + MoE
            try self.recordHcMix(g, lw.mlp_hc, self.dAddr(self.sl.hyper), S);
            try self.recordMoeBlock(g, lw, self.dAddr(self.sl.hyper), S);
        }

        if (!compute_head) return;

        if (spec_verify_mtp and S == 2) {
            try self.recordHcMix(g, self.final_mixer, self.dAddr(self.sl.hyper), 2);
            const lm2 = q4_abi.QmmAffine6Args{
                .x_addr = self.dAddr(self.sl.mixed),
                .w_addr = self.lm_head.w,
                .s_addr = self.lm_head.s,
                .b_addr = self.lm_head.b,
                .y_addr = self.dAddr(self.sl.logits_bf16),
                .M = VOCAB,
                .K = DIM,
                .group_size = self.lm_head.group_size,
                .S = 2,
            };
            try g.addDispatch(self.kernels.qmm_affine6_s2, .{ (VOCAB + 3) / 4, 1, 1 }, std.mem.asBytes(&lm2), .none);

            const cp_h = q4_abi.MtpPrepArgs{
                .a_addr = self.dAddr(self.sl.hyper),
                .c_addr = self.dAddr(self.sl.mtp_hidden_in),
                .dim = HC_DIM * 2,
                .eps = 0.0,
                .mode = 2,
            };
            try g.addDispatch(self.kernels.mtp_prep, .{ (HC_DIM * 2) / 256, 1, 1 }, std.mem.asBytes(&cp_h), .g13x);

            const am0 = q4_abi.ArgmaxFastArgs{
                .logits_bf16 = self.dAddr(self.sl.logits_bf16),
                .part_val_addr = self.dAddr(self.sl.argmax_part_val),
                .part_idx_addr = self.dAddr(self.sl.argmax_part_idx),
                .out_tok_addr = self.ioAddr(self.io_layout.out_tok),
                .out_val_addr = self.ioAddr(self.io_layout.out_val),
                .cand_cnt_addr = 0,
                .vocab_size = VOCAB,
                .phase = 0,
            };
            try g.addDispatch(self.kernels.argmax_fast, .{ 64, 2, 1 }, std.mem.asBytes(&am0), .g13x);
            var am1 = am0;
            am1.phase = 1;
            am1.cand_cnt_addr = self.dAddr(self.sl.cand_cnt);
            try g.addDispatch(self.kernels.argmax_fast, .{ 1, 2, 1 }, std.mem.asBytes(&am1), .g13x);

            const mk_toks = q4_abi.MtpPrepArgs{
                .a_addr = self.ioAddr(self.io_layout.tok_ids),
                .b_addr = self.ioAddr(self.io_layout.out_tok),
                .c_addr = self.dAddr(self.sl.mtp_tok_ids),
                .dim = 2,
                .eps = 0.0,
                .mode = 3,
            };
            // cand_compact writes only host-read io_buf; mk_toks feeds recordMtpStep!
            // Run mk_toks with barrier first, then dispatch cand_compact concurrently with MTP!
            try g.addDispatch(self.kernels.mtp_prep, .{ 1, 1, 1 }, std.mem.asBytes(&mk_toks), .g13x);

            const cc = q4_abi.CandCompactArgs{
                .logits_bf16 = self.dAddr(self.sl.logits_bf16),
                .out_val_addr = self.ioAddr(self.io_layout.out_val),
                .cand_cnt_addr = self.dAddr(self.sl.cand_cnt),
                .cand_ids_addr = self.ioAddr(self.io_layout.cand_ids),
                .cand_vals_addr = self.ioAddr(self.io_layout.cand_vals),
                .vocab_size = VOCAB,
                .max_cands = MAX_CANDS,
                .delta = 0.0,
                .delta_addr = self.ioAddr(self.io_layout.cand_delta),
            };
            try g.addDispatch(self.kernels.cand_compact, .{ 64, 2, 1 }, std.mem.asBytes(&cc), .none);

            if (self.mtp) |mtp| {
                try self.recordMtpStep(
                    g,
                    mtp,
                    self.dAddr(self.sl.mtp_tok_ids),
                    self.dAddr(self.sl.mtp_hidden_in),
                    2,
                    pos0,
                    bk,
                    self.ioAddr(self.io_layout.mtp_draft_toks),
                    true,
                    mtp_pos_qk_addr,
                    mtp_pos_sdpa_addr,
                );
            }
            return;
        }

        // Standard head on LAST token (s = S - 1)
        const last_hyper = self.dAddr(self.sl.hyper) + @as(u64, S - 1) * HC_DIM * 2;
        try self.recordHcMix(g, self.final_mixer, last_hyper, 1);

        const lm = q4_abi.QmmAffine6Args{
            .x_addr = self.dAddr(self.sl.mixed),
            .w_addr = self.lm_head.w,
            .s_addr = self.lm_head.s,
            .b_addr = self.lm_head.b,
            .y_addr = self.dAddr(self.sl.logits_bf16),
            .M = VOCAB,
            .K = DIM,
            .group_size = self.lm_head.group_size,
            .S = 1,
        };
        try g.addDispatch(self.kernels.qmm_affine6, .{ (VOCAB + 3) / 4, 1, 1 }, std.mem.asBytes(&lm), .g13x);

        const am0 = q4_abi.ArgmaxFastArgs{
            .logits_bf16 = self.dAddr(self.sl.logits_bf16),
            .part_val_addr = self.dAddr(self.sl.argmax_part_val),
            .part_idx_addr = self.dAddr(self.sl.argmax_part_idx),
            .out_tok_addr = self.ioAddr(self.io_layout.out_tok),
            .out_val_addr = self.ioAddr(self.io_layout.out_val),
            .cand_cnt_addr = 0,
            .vocab_size = VOCAB,
            .phase = 0,
        };
        try g.addDispatch(self.kernels.argmax_fast, .{ 64, 1, 1 }, std.mem.asBytes(&am0), .g13x);
        var am1 = am0;
        am1.phase = 1;
        am1.cand_cnt_addr = self.dAddr(self.sl.cand_cnt);
        try g.addDispatch(self.kernels.argmax_fast, .{ 1, 1, 1 }, std.mem.asBytes(&am1), .g13x);

        const cc = q4_abi.CandCompactArgs{
            .logits_bf16 = self.dAddr(self.sl.logits_bf16),
            .out_val_addr = self.ioAddr(self.io_layout.out_val),
            .cand_cnt_addr = self.dAddr(self.sl.cand_cnt),
            .cand_ids_addr = self.ioAddr(self.io_layout.cand_ids),
            .cand_vals_addr = self.ioAddr(self.io_layout.cand_vals),
            .vocab_size = VOCAB,
            .max_cands = MAX_CANDS,
            .delta = 0.0,
            .delta_addr = self.ioAddr(self.io_layout.cand_delta),
        };
        try g.addDispatch(self.kernels.cand_compact, .{ 64, 1, 1 }, std.mem.asBytes(&cc), .g13x);
    }

    fn stageInputs(self: *Qwen4Agx, tokens: []const u32, pos0: u32, mtp_pos0: u32) [2]u32 {
        const io_base = self.io_buf.hostSlice().?.ptr;
        const sc_base = self.scratch_buf.hostSlice().?.ptr;
        const tok_dst: [*]u32 = @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.tok_ids))));
        const ctrl_dst: [*]u32 = @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.step_ctrl))));
        const ple_dst: [*]u16 = @ptrCast(@alignCast(sc_base + @as(usize, @intCast(self.sl.ple_emb))));

        self.ple_tok_hist[0] = self.ple_prev_toks[0];
        self.ple_tok_hist[1] = self.ple_prev_toks[1];
        for (tokens, 0..) |t, ci| {
            tok_dst[ci] = t;
            self.ple_tok_hist[2 + ci] = t;
        }
        ctrl_dst[0] = pos0;
        ctrl_dst[16] = mtp_pos0;
        ctrl_dst[32] = mtp_pos0 + 1;

        var next_prev = self.ple_prev_toks;
        for (tokens, 0..) |t, ci| {
            next_prev = self.ple_table.lookupSingle(t, next_prev, ple_dst + ci * DIM);
        }
        capabilities.cpuStoreFence();
        return next_prev;
    }

    fn releaseScratchGraph(self: *Qwen4Agx) void {
        if (self.scratch_graph) |*g| {
            g.deinit(self.dev);
            self.scratch_graph = null;
        }
    }

    pub fn stepOne(self: *Qwen4Agx, tok: u32) !StepResult {
        if (self.poisoned) return error.ModelPoisoned;
        if (self.dev.quarantined) return error.DeviceQuarantined;
        if (self.mtp_verify_pending) return error.MtpVerifyPending;
        if (tok >= VOCAB) return error.InvalidTokenId;
        if (self.pos >= self.max_ctx) return error.ContextFull;

        errdefer self.poisoned = true;
        const bk = splitBucket(self.pos);
        const bank = self.gdn_state_buf_idx;
        const toks = [_]u32{tok};
        const next_prev = self.stageInputs(&toks, self.pos, self.mtp_pos);

        if (self.s1_graphs[bank][bk] == null) {
            var g = replay.AgxReplayGraph.init(self.allocator);
            errdefer g.deinit(self.dev);
            try self.recordForward(&g, 1, 0, bk, bank, true, false, true);
            try g.compile(self.dev, &self.kmod, false);
            self.s1_graphs[bank][bk] = g;
        }
        const g = &self.s1_graphs[bank][bk].?;
        _ = try g.submitAndWait(self.dev, STEP_TIMEOUT_NS);

        capabilities.cpuLoadFence();
        const io_base = self.io_buf.hostSlice().?.ptr;
        const out_tok: *const u32 = @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.out_tok))));
        const out_val: *const f32 = @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.out_val))));
        if (out_tok.* >= VOCAB or !std.math.isFinite(out_val.*)) return error.InvalidModelOutput;

        self.ple_prev_toks = next_prev;
        self.pos += 1;
        self.logits_valid = true;
        self.mtp_ready = false;
        return .{
            .next_tok = out_tok.*,
            .max_logit = out_val.*,
            .dispatches = @intCast(g.ops.items.len),
        };
    }

    fn recordPleLayer1(self: *const Qwen4Agx, g: *replay.AgxReplayGraph, S: u32) !void {
        try self.recordQmm8(g, self.ple.key_proj, self.dAddr(self.sl.ple_emb), self.dAddr(self.sl.ple_key), 0, HC_DIM, DIM, S, 0, .none);
        try self.recordQmm8(g, self.ple.value_proj, self.dAddr(self.sl.ple_emb), self.dAddr(self.sl.ple_val), 0, DIM, DIM, S, 0, .g13x);

        const pg = q4_abi.PlePostArgs{
            .a_addr = self.dAddr(self.sl.ple_key),
            .b_addr = self.dAddr(self.sl.hyper),
            .c_addr = self.dAddr(self.sl.ple_val),
            .d_addr = self.ple.norm_key,
            .e_addr = self.ple.norm_query,
            .f_addr = self.ple.norm_conv,
            .g_addr = self.dAddr(self.sl.ple_gated),
            .h_addr = self.dAddr(self.sl.ple_conv_in),
            .dim = DIM,
            .S = S,
            .eps = RMS_EPS,
            .mode = 0,
        };
        try g.addDispatch(self.kernels.ple_post, .{ HC_COUNT, S, 1 }, std.mem.asBytes(&pg), .g13x);

        const pc = q4_abi.PlePostArgs{
            .a_addr = self.dAddr(self.sl.ple_conv_in),
            .b_addr = self.dAddr(self.sl.ple_gated),
            .c_addr = self.dAddr(self.sl.hyper),
            .d_addr = self.ple.conv1d_w,
            .e_addr = self.dAddr(self.sl.ple_conv_state),
            .f_addr = 0,
            .dim = HC_DIM,
            .S = S,
            .eps = RMS_EPS,
            .mode = 1,
        };
        try g.addDispatch(self.kernels.ple_post, .{ (HC_DIM + 255) / 256, 1, 1 }, std.mem.asBytes(&pc), .g13x);
    }

    fn recordStandardHead(self: *const Qwen4Agx, g: *replay.AgxReplayGraph, S: u32) !void {
        const last_hyper = self.dAddr(self.sl.hyper) + @as(u64, S - 1) * HC_DIM * 2;
        try self.recordHcMix(g, self.final_mixer, last_hyper, 1);

        const lm = q4_abi.QmmAffine6Args{
            .x_addr = self.dAddr(self.sl.mixed),
            .w_addr = self.lm_head.w,
            .s_addr = self.lm_head.s,
            .b_addr = self.lm_head.b,
            .y_addr = self.dAddr(self.sl.logits_bf16),
            .M = VOCAB,
            .K = DIM,
            .group_size = self.lm_head.group_size,
            .S = 1,
        };
        try g.addDispatch(self.kernels.qmm_affine6, .{ (VOCAB + 3) / 4, 1, 1 }, std.mem.asBytes(&lm), .g13x);

        const am0 = q4_abi.ArgmaxFastArgs{
            .logits_bf16 = self.dAddr(self.sl.logits_bf16),
            .part_val_addr = self.dAddr(self.sl.argmax_part_val),
            .part_idx_addr = self.dAddr(self.sl.argmax_part_idx),
            .out_tok_addr = self.ioAddr(self.io_layout.out_tok),
            .out_val_addr = self.ioAddr(self.io_layout.out_val),
            .cand_cnt_addr = 0,
            .vocab_size = VOCAB,
            .phase = 0,
        };
        try g.addDispatch(self.kernels.argmax_fast, .{ 64, 1, 1 }, std.mem.asBytes(&am0), .g13x);
        var am1 = am0;
        am1.phase = 1;
        am1.cand_cnt_addr = self.dAddr(self.sl.cand_cnt);
        try g.addDispatch(self.kernels.argmax_fast, .{ 1, 1, 1 }, std.mem.asBytes(&am1), .g13x);

        const cc = q4_abi.CandCompactArgs{
            .logits_bf16 = self.dAddr(self.sl.logits_bf16),
            .out_val_addr = self.ioAddr(self.io_layout.out_val),
            .cand_cnt_addr = self.dAddr(self.sl.cand_cnt),
            .cand_ids_addr = self.ioAddr(self.io_layout.cand_ids),
            .cand_vals_addr = self.ioAddr(self.io_layout.cand_vals),
            .vocab_size = VOCAB,
            .max_cands = MAX_CANDS,
            .delta = 0.0,
            .delta_addr = self.ioAddr(self.io_layout.cand_delta),
        };
        try g.addDispatch(self.kernels.cand_compact, .{ 64, 1, 1 }, std.mem.asBytes(&cc), .g13x);
    }

    fn getOrBuildAneChunkGraphs(self: *Qwen4Agx, bank: u1) !*AneChunkGraphs {
        if (self.ane_chunk_graphs[bank]) |cg| return cg;
        const S: u32 = MAX_BATCH;

        const cg = try self.allocator.create(AneChunkGraphs);
        errdefer self.allocator.destroy(cg);
        cg.inited_layers = 0;
        cg.final_inited = false;

        errdefer cg.deinit(self.dev);

        const full_dense = (self.ane_rig != null and self.ane_rig.?.mode == .full_dense);
        const HALF_S: u32 = S / 2;
        const max_tiles: u32 = @min(MAX_MOE_TILES, @min(S * TOP_K, NUM_EXPERTS + (S * TOP_K) / 16));
        for (0..NUM_LAYERS) |l| {
            const lw = self.layers[l];

            var gdn_trunk_gpu: ?replay.AgxReplayGraph = null;
            errdefer if (gdn_trunk_gpu) |*g| g.deinit(self.dev);
            var gdn_qkv_lo_gpu: ?replay.AgxReplayGraph = null;
            errdefer if (gdn_qkv_lo_gpu) |*g| g.deinit(self.dev);
            var gdn_core_gpu: ?replay.AgxReplayGraph = null;
            errdefer if (gdn_core_gpu) |*g| g.deinit(self.dev);
            var gdn_post_gpu: ?replay.AgxReplayGraph = null;
            errdefer if (gdn_post_gpu) |*g| g.deinit(self.dev);
            var attn_pre_gpu: ?replay.AgxReplayGraph = null;
            errdefer if (attn_pre_gpu) |*g| g.deinit(self.dev);
            var attn_qkv_lo_gpu: ?replay.AgxReplayGraph = null;
            errdefer if (attn_qkv_lo_gpu) |*g| g.deinit(self.dev);
            var attn_post_gpu: ?replay.AgxReplayGraph = null;
            errdefer if (attn_post_gpu) |*g| g.deinit(self.dev);
            var attn_pos0_tail_gpu: ?replay.AgxReplayGraph = null;
            errdefer if (attn_pos0_tail_gpu) |*g| g.deinit(self.dev);

            // Start of layer trunk: either embed (l==0) or prev layer's moe_down_combine (l>0), then [PLE] + attn_hc!
            if (!lw.is_full_attn) {
                const gc = self.gdn_caches[lw.gdn_slot];
                const cur_st = self.gdnStateAddr(gc, bank);

                var gt = replay.AgxReplayGraph.init(self.allocator);
                var gt_owned = true;
                errdefer if (gt_owned) gt.deinit(self.dev);

                if (l == 0) {
                    const emb = q4_abi.EmbedAffine8Args{
                        .w_addr = self.embed_tokens.w,
                        .s_addr = self.embed_tokens.s,
                        .b_addr = self.embed_tokens.b,
                        .out_bf16 = self.dAddr(self.sl.hyper),
                        .tok_ids_addr = self.ioAddr(self.io_layout.tok_ids),
                        .tok_id = 0,
                        .dim = DIM,
                        .group_size = self.embed_tokens.group_size,
                        .tile_count = HC_COUNT,
                    };
                    try gt.addDispatch(self.kernels.embed_affine8, .{ S, 1, 1 }, std.mem.asBytes(&emb), .g13x);
                } else {
                    const comb = q4_abi.MoeDownCombineArgs{
                        .mid_addr = self.dAddr(self.sl.moe_down_tmp),
                        .w_addr = self.dAddr(self.sl.sh_out),
                        .s_addr = self.dAddr(self.sl.sh_egate),
                        .b_addr = self.dAddr(self.sl.hc_inject),
                        .idx_addr = self.dAddr(self.sl.top8_w),
                        .out_addr = self.dAddr(self.sl.hyper),
                        .M = DIM,
                        .K = MOE_INTER,
                        .top_k = TOP_K,
                        .group_size = 64,
                        .phase = 1,
                    };
                    try gt.addDispatch(self.kernels.moe_down_combine, .{ DIM / 128, S, 1 }, std.mem.asBytes(&comb), .g13x);
                }
                if (lw.has_ple) try self.recordPleLayer1(&gt, S);
                try self.recordHcMix(&gt, lw.attn_hc, self.dAddr(self.sl.hyper), S);

                if (!full_dense) {
                    // `.se_only`: Full uninterrupted GDN block on GPU!
                    try self.recordQmm8(&gt, lw.in_proj_qkv, self.dAddr(self.sl.mixed), self.dAddr(self.sl.gdn_qkv), 0, GDN_CONV_DIM, DIM, S, 0, .none);
                    try self.recordQmm8(&gt, lw.in_proj_a, self.dAddr(self.sl.mixed), self.dAddr(self.sl.gdn_a), 0, GDN_NV, DIM, S, 0, .none);
                    try self.recordQmm8(&gt, lw.in_proj_b, self.dAddr(self.sl.mixed), self.dAddr(self.sl.gdn_b), 0, GDN_NV, DIM, S, 0, .g13x);

                    const cv3 = q4_abi.GdnConvArgs{ .x_addr = self.dAddr(self.sl.gdn_qkv), .state_addr = self.gdnAddr(gc.conv_off), .w_addr = lw.gdn_conv_w, .out_addr = self.dAddr(self.sl.gdn_qkv_silu), .C = GDN_CONV_DIM, .key_dim = GDN_KEY_DIM, .S = S, .eps = RMS_EPS, .mode = 3 };
                    try gt.addDispatch(self.kernels.gdn_conv, .{ 64, (S + 7) / 8, 1 }, std.mem.asBytes(&cv3), .g13x);
                    const cv4 = q4_abi.GdnConvArgs{ .x_addr = self.dAddr(self.sl.gdn_qkv), .state_addr = self.gdnAddr(gc.conv_off), .w_addr = lw.gdn_conv_w, .out_addr = self.dAddr(self.sl.gdn_qkv_silu), .C = GDN_CONV_DIM, .key_dim = GDN_KEY_DIM, .S = S, .eps = RMS_EPS, .mode = 4 };
                    try gt.addDispatch(self.kernels.gdn_conv, .{ 64, 1, 1 }, std.mem.asBytes(&cv4), .none);
                    const wy = q4_abi.GdnWyPrepArgs{ .qkv_addr = self.dAddr(self.sl.gdn_qkv_silu), .a_addr = self.dAddr(self.sl.gdn_a), .b_addr = self.dAddr(self.sl.gdn_b), .A_log_addr = lw.gdn_A_log, .dt_bias_addr = lw.gdn_dt_bias, .wy_addr = self.dAddr(self.sl.gdn_wy), .S = S };
                    try gt.addDispatch(self.kernels.gdn_wy_prep, .{ (S + 15) / 16, GDN_NV, 1 }, std.mem.asBytes(&wy), .none);
                    try self.recordQmm8(&gt, lw.in_proj_z, self.dAddr(self.sl.mixed), self.dAddr(self.sl.gdn_z), 0, GDN_VAL_DIM, DIM, S, 0, .g13x);

                    const ch = q4_abi.GdnChunkArgs{ .qkv_addr = self.dAddr(self.sl.gdn_qkv_silu), .wy_addr = self.dAddr(self.sl.gdn_wy), .state_addr = cur_st, .state_out_addr = cur_st, .y_addr = self.dAddr(self.sl.gdn_y), .S = S, .flags = 3 };
                    try gt.addDispatch(self.kernels.gdn_chunk, .{ GDN_DV / 16, GDN_NV, 1 }, std.mem.asBytes(&ch), .g13x);
                    const rn = q4_abi.RmsNormGatedArgs{ .x_addr = self.dAddr(self.sl.gdn_y), .z_addr = self.dAddr(self.sl.gdn_z), .w_addr = lw.gdn_norm_w, .out_addr = self.dAddr(self.sl.gdn_norm_out), .eps = RMS_EPS };
                    try gt.addDispatch(self.kernels.rmsnorm_gated, .{ GDN_NV, S, 1 }, std.mem.asBytes(&rn), .g13x);
                    try self.recordQmm8(&gt, lw.out_proj_gdn, self.dAddr(self.sl.gdn_norm_out), self.dAddr(self.sl.hyper), self.dAddr(self.sl.hc_inject), DIM, GDN_VAL_DIM, S, 4, .g13x);
                    try self.recordHcMix(&gt, lw.mlp_hc, self.dAddr(self.sl.hyper), S);
                    try gt.compile(self.dev, &self.kmod, false);
                    gt_owned = false;
                    gdn_trunk_gpu = gt;
                } else {
                    // `.full_dense`:
                    // 1) gt = [embed/prev combine] + [PLE] + attn_hc -> mixed[0..511]
                    try gt.compile(self.dev, &self.kmod, false);
                    gt_owned = false;
                    gdn_trunk_gpu = gt;

                    // 2) gdn_qkv_lo_gpu: in_proj_qkv[0..255] + a[0..511] + b[0..511] || ANE in_proj_qkv[256..511]!
                    {
                        var gq = replay.AgxReplayGraph.init(self.allocator);
                        var gq_owned = true;
                        errdefer if (gq_owned) gq.deinit(self.dev);
                        try self.recordQmm8(&gq, lw.in_proj_qkv, self.dAddr(self.sl.mixed), self.dAddr(self.sl.gdn_qkv), 0, GDN_CONV_DIM, DIM, HALF_S, 0, .none);
                        try self.recordQmm8(&gq, lw.in_proj_a, self.dAddr(self.sl.mixed), self.dAddr(self.sl.gdn_a), 0, GDN_NV, DIM, S, 0, .none);
                        try self.recordQmm8(&gq, lw.in_proj_b, self.dAddr(self.sl.mixed), self.dAddr(self.sl.gdn_b), 0, GDN_NV, DIM, S, 0, .g13x);
                        try gq.compile(self.dev, &self.kmod, false);
                        gq_owned = false;
                        gdn_qkv_lo_gpu = gq;
                    }
                    // 3) gdn_core_gpu: conv(3,4) + wy_prep + gdn_chunk || 100%-hidden ANE in_proj_z[0..511]!
                    {
                        var gc_g = replay.AgxReplayGraph.init(self.allocator);
                        var gc_owned = true;
                        errdefer if (gc_owned) gc_g.deinit(self.dev);
                        const cv3 = q4_abi.GdnConvArgs{ .x_addr = self.dAddr(self.sl.gdn_qkv), .state_addr = self.gdnAddr(gc.conv_off), .w_addr = lw.gdn_conv_w, .out_addr = self.dAddr(self.sl.gdn_qkv_silu), .C = GDN_CONV_DIM, .key_dim = GDN_KEY_DIM, .S = S, .eps = RMS_EPS, .mode = 3 };
                        try gc_g.addDispatch(self.kernels.gdn_conv, .{ 64, (S + 7) / 8, 1 }, std.mem.asBytes(&cv3), .g13x);
                        const cv4 = q4_abi.GdnConvArgs{ .x_addr = self.dAddr(self.sl.gdn_qkv), .state_addr = self.gdnAddr(gc.conv_off), .w_addr = lw.gdn_conv_w, .out_addr = self.dAddr(self.sl.gdn_qkv_silu), .C = GDN_CONV_DIM, .key_dim = GDN_KEY_DIM, .S = S, .eps = RMS_EPS, .mode = 4 };
                        try gc_g.addDispatch(self.kernels.gdn_conv, .{ 64, 1, 1 }, std.mem.asBytes(&cv4), .none);
                        const wy = q4_abi.GdnWyPrepArgs{ .qkv_addr = self.dAddr(self.sl.gdn_qkv_silu), .a_addr = self.dAddr(self.sl.gdn_a), .b_addr = self.dAddr(self.sl.gdn_b), .A_log_addr = lw.gdn_A_log, .dt_bias_addr = lw.gdn_dt_bias, .wy_addr = self.dAddr(self.sl.gdn_wy), .S = S };
                        try gc_g.addDispatch(self.kernels.gdn_wy_prep, .{ (S + 15) / 16, GDN_NV, 1 }, std.mem.asBytes(&wy), .g13x);
                        const ch = q4_abi.GdnChunkArgs{ .qkv_addr = self.dAddr(self.sl.gdn_qkv_silu), .wy_addr = self.dAddr(self.sl.gdn_wy), .state_addr = cur_st, .state_out_addr = cur_st, .y_addr = self.dAddr(self.sl.gdn_y), .S = S, .flags = 3 };
                        try gc_g.addDispatch(self.kernels.gdn_chunk, .{ GDN_DV / 16, GDN_NV, 1 }, std.mem.asBytes(&ch), .g13x);
                        try gc_g.compile(self.dev, &self.kmod, false);
                        gc_owned = false;
                        gdn_core_gpu = gc_g;
                    }
                    // 4) gdn_post_gpu: rmsnorm_gated + out_proj_gdn[0..511] + hc_inject + mlp_hc (zero extra submit boundary!)
                    {
                        var gp_g = replay.AgxReplayGraph.init(self.allocator);
                        var gp_owned = true;
                        errdefer if (gp_owned) gp_g.deinit(self.dev);
                        const rn = q4_abi.RmsNormGatedArgs{ .x_addr = self.dAddr(self.sl.gdn_y), .z_addr = self.dAddr(self.sl.gdn_z), .w_addr = lw.gdn_norm_w, .out_addr = self.dAddr(self.sl.gdn_norm_out), .eps = RMS_EPS };
                        try gp_g.addDispatch(self.kernels.rmsnorm_gated, .{ GDN_NV, S, 1 }, std.mem.asBytes(&rn), .g13x);
                        try self.recordQmm8(&gp_g, lw.out_proj_gdn, self.dAddr(self.sl.gdn_norm_out), self.dAddr(self.sl.hyper), self.dAddr(self.sl.hc_inject), DIM, GDN_VAL_DIM, S, 4, .g13x);
                        try self.recordHcMix(&gp_g, lw.mlp_hc, self.dAddr(self.sl.hyper), S);
                        try gp_g.compile(self.dev, &self.kmod, false);
                        gp_owned = false;
                        gdn_post_gpu = gp_g;
                    }
                }
            } else {
                // FullAttn pre: [prev combine] + attn_hc (+ q/k/v in se_only; split q[0..255]+k+v || ANE q[256..511] in full_dense!)
                {
                    var gp = replay.AgxReplayGraph.init(self.allocator);
                    var gp_owned = true;
                    errdefer if (gp_owned) gp.deinit(self.dev);
                    const comb = q4_abi.MoeDownCombineArgs{
                        .mid_addr = self.dAddr(self.sl.moe_down_tmp),
                        .w_addr = self.dAddr(self.sl.sh_out),
                        .s_addr = self.dAddr(self.sl.sh_egate),
                        .b_addr = self.dAddr(self.sl.hc_inject),
                        .idx_addr = self.dAddr(self.sl.top8_w),
                        .out_addr = self.dAddr(self.sl.hyper),
                        .M = DIM,
                        .K = MOE_INTER,
                        .top_k = TOP_K,
                        .group_size = 64,
                        .phase = 1,
                    };
                    try gp.addDispatch(self.kernels.moe_down_combine, .{ DIM / 128, S, 1 }, std.mem.asBytes(&comb), .g13x);
                    try self.recordHcMix(&gp, lw.attn_hc, self.dAddr(self.sl.hyper), S);
                    if (!full_dense) {
                        try self.recordQmm8(&gp, lw.q_proj, self.dAddr(self.sl.mixed), self.dAddr(self.sl.attn_qg), 0, ATTN_QG_DIM, DIM, S, 0, .none);
                        try self.recordQmm8(&gp, lw.k_proj, self.dAddr(self.sl.mixed), self.dAddr(self.sl.attn_k), 0, ATTN_KV_DIM, DIM, S, 0, .none);
                        try self.recordQmm8(&gp, lw.v_proj, self.dAddr(self.sl.mixed), self.dAddr(self.sl.attn_v), 0, ATTN_KV_DIM, DIM, S, 0, .g13x);
                    }
                    try gp.compile(self.dev, &self.kmod, false);
                    gp_owned = false;
                    attn_pre_gpu = gp;
                }
                if (full_dense) {
                    var gqkv = replay.AgxReplayGraph.init(self.allocator);
                    var gqkv_owned = true;
                    errdefer if (gqkv_owned) gqkv.deinit(self.dev);
                    try self.recordQmm8(&gqkv, lw.q_proj, self.dAddr(self.sl.mixed), self.dAddr(self.sl.attn_qg), 0, ATTN_QG_DIM, DIM, HALF_S, 0, .none);
                    try self.recordQmm8(&gqkv, lw.k_proj, self.dAddr(self.sl.mixed), self.dAddr(self.sl.attn_k), 0, ATTN_KV_DIM, DIM, S, 0, .none);
                    try self.recordQmm8(&gqkv, lw.v_proj, self.dAddr(self.sl.mixed), self.dAddr(self.sl.attn_v), 0, ATTN_KV_DIM, DIM, S, 0, .g13x);
                    try gqkv.compile(self.dev, &self.kmod, false);
                    gqkv_owned = false;
                    attn_qkv_lo_gpu = gqkv;
                }
                // FullAttn post: fused o_proj[0..511] + hc_inject + mlp_hc on GPU (faster & zero extra submit boundary)
                {
                    var gq = replay.AgxReplayGraph.init(self.allocator);
                    var gq_owned = true;
                    errdefer if (gq_owned) gq.deinit(self.dev);
                    try self.recordQmm8(&gq, lw.o_proj, self.dAddr(self.sl.attn_out), self.dAddr(self.sl.hyper), self.dAddr(self.sl.hc_inject), DIM, ATTN_Q_DIM, S, 4, .g13x);
                    try self.recordHcMix(&gq, lw.mlp_hc, self.dAddr(self.sl.hyper), S);
                    try gq.compile(self.dev, &self.kmod, false);
                    gq_owned = false;
                    attn_post_gpu = gq;
                }
                // Fused pos0==0 tail: qk_rope(pos0=0) + flash_q8(pos0=0) + o_proj + hc_inject + mlp_hc in ONE submit!
                {
                    var gt0 = replay.AgxReplayGraph.init(self.allocator);
                    var gt0_owned = true;
                    errdefer if (gt0_owned) gt0.deinit(self.dev);
                    const ac = self.attn_caches[lw.attn_slot];
                    const kv_base = self.attn_kv_buf.gpu_va;
                    try self.recordAttnQkRope(&gt0, kv_base, ac, self.dAddr(self.sl.attn_qg), self.dAddr(self.sl.attn_k), self.dAddr(self.sl.attn_v), lw.q_norm, lw.k_norm, self.dAddr(self.sl.attn_q), 0, S, 0);
                    const fl = q4_abi.AttnFlashQ8Args{
                        .q_addr = self.dAddr(self.sl.attn_q),
                        .qg_addr = self.dAddr(self.sl.attn_qg),
                        .k_cache_addr = kv_base + ac.k_off,
                        .v_cache_addr = kv_base + ac.v_off,
                        .k_scale_addr = kv_base + ac.ks_off,
                        .v_scale_addr = kv_base + ac.vs_off,
                        .out_addr = self.dAddr(self.sl.attn_out),
                        .pos0 = 0,
                        .max_ctx = self.max_ctx,
                        .scale = 1.0 / @sqrt(@as(f32, ATTN_HD)),
                        .S = S,
                    };
                    try gt0.addDispatch(self.kernels.attn_flash_q8, .{ ATTN_NH, (S + 15) / 16, 1 }, std.mem.asBytes(&fl), .g13x);
                    try self.recordQmm8(&gt0, lw.o_proj, self.dAddr(self.sl.attn_out), self.dAddr(self.sl.hyper), self.dAddr(self.sl.hc_inject), DIM, ATTN_Q_DIM, S, 4, .g13x);
                    try self.recordHcMix(&gt0, lw.mlp_hc, self.dAddr(self.sl.hyper), S);
                    try gt0.compile(self.dev, &self.kmod, false);
                    gt0_owned = false;
                    attn_pos0_tail_gpu = gt0;
                }
            }

            // Routed 256-expert Q4 MoE + sh_expert_gate (overlaps Dual-ANE Shared Expert [0..511] 100%!)
            var moe_routed_gpu = replay.AgxReplayGraph.init(self.allocator);
            errdefer moe_routed_gpu.deinit(self.dev);
            {
                const rg = q4_abi.MoeRouterGemmArgs{
                    .x_addr = self.dAddr(self.sl.mixed),
                    .w_addr = lw.router_w,
                    .out_addr = self.dAddr(self.sl.router_logits),
                    .dim = DIM,
                    .num_experts = NUM_EXPERTS,
                    .S = S,
                };
                try moe_routed_gpu.addDispatch(self.kernels.moe_router_gemm, .{ NUM_EXPERTS / 32, (S + 63) / 64, 1 }, std.mem.asBytes(&rg), .none);
                try self.recordQmm8(&moe_routed_gpu, lw.sh_expert_gate, self.dAddr(self.sl.mixed), self.dAddr(self.sl.sh_egate), 0, 1, DIM, S, 0, .g13x);

                const rp1 = q4_abi.MoeRouterArgs{
                    .x_addr = self.dAddr(self.sl.router_logits),
                    .w_addr = 0,
                    .idx_out_addr = self.dAddr(self.sl.top8_idx),
                    .w_out_addr = self.dAddr(self.sl.top8_w),
                    .dim = S,
                    .num_experts = NUM_EXPERTS,
                    .top_k = TOP_K,
                    .phase = 1,
                };
                try moe_routed_gpu.addDispatch(self.kernels.moe_router, .{ (S + 3) / 4, 1, 1 }, std.mem.asBytes(&rp1), .g13x);

                const grp = q4_abi.MoeGroupArgs{
                    .idx_addr = self.dAddr(self.sl.top8_idx),
                    .tile_expert_addr = self.dAddr(self.sl.tile_expert),
                    .tile_count_addr = self.dAddr(self.sl.tile_count),
                    .tile_sk_addr = self.dAddr(self.sl.tile_sk),
                    .num_tiles_addr = self.dAddr(self.sl.num_tiles),
                    .total_pairs = S * TOP_K,
                    .max_tiles = max_tiles,
                };
                try moe_routed_gpu.addDispatch(self.kernels.moe_group, .{ 1, 1, 1 }, std.mem.asBytes(&grp), .g13x);

                const gu = q4_abi.MoeGateUpGemmArgs{
                    .x_addr = self.dAddr(self.sl.mixed),
                    .gw_addr = lw.exp_gate.w,
                    .gs_addr = lw.exp_gate.s,
                    .gb_addr = lw.exp_gate.b,
                    .uw_addr = lw.exp_up.w,
                    .us_addr = lw.exp_up.s,
                    .ub_addr = lw.exp_up.b,
                    .tile_expert_addr = self.dAddr(self.sl.tile_expert),
                    .tile_count_addr = self.dAddr(self.sl.tile_count),
                    .tile_sk_addr = self.dAddr(self.sl.tile_sk),
                    .num_tiles_addr = self.dAddr(self.sl.num_tiles),
                    .out_addr = self.dAddr(self.sl.moe_mid),
                    .H = MOE_INTER,
                    .K = DIM,
                };
                try moe_routed_gpu.addDispatch(self.kernels.moe_gate_up_gemm, .{ MOE_INTER / 64, max_tiles, 1 }, std.mem.asBytes(&gu), .g13x);

                const dn = q4_abi.MoeDownGemmArgs{
                    .mid_addr = self.dAddr(self.sl.moe_mid),
                    .w_addr = lw.exp_down.w,
                    .s_addr = lw.exp_down.s,
                    .b_addr = lw.exp_down.b,
                    .tile_expert_addr = self.dAddr(self.sl.tile_expert),
                    .tile_count_addr = self.dAddr(self.sl.tile_count),
                    .tile_sk_addr = self.dAddr(self.sl.tile_sk),
                    .num_tiles_addr = self.dAddr(self.sl.num_tiles),
                    .out_addr = self.dAddr(self.sl.moe_down_tmp),
                    .M = DIM,
                    .K = MOE_INTER,
                };
                try moe_routed_gpu.addDispatch(self.kernels.moe_down_gemm, .{ DIM / 128, max_tiles, 1 }, std.mem.asBytes(&dn), .g13x);
                try moe_routed_gpu.compile(self.dev, &self.kmod, false);
            }

            cg.layers[l] = .{
                .gdn_trunk_gpu = gdn_trunk_gpu,
                .gdn_qkv_lo_gpu = gdn_qkv_lo_gpu,
                .gdn_core_gpu = gdn_core_gpu,
                .gdn_post_gpu = gdn_post_gpu,
                .attn_pre_gpu = attn_pre_gpu,
                .attn_qkv_lo_gpu = attn_qkv_lo_gpu,
                .attn_post_gpu = attn_post_gpu,
                .attn_pos0_tail_gpu = attn_pos0_tail_gpu,
                .moe_routed_gpu = moe_routed_gpu,
            };
            cg.inited_layers = l + 1;
        }

        // Layer 39 final moe_down_combine
        cg.final_combine = replay.AgxReplayGraph.init(self.allocator);
        {
            const comb = q4_abi.MoeDownCombineArgs{
                .mid_addr = self.dAddr(self.sl.moe_down_tmp),
                .w_addr = self.dAddr(self.sl.sh_out),
                .s_addr = self.dAddr(self.sl.sh_egate),
                .b_addr = self.dAddr(self.sl.hc_inject),
                .idx_addr = self.dAddr(self.sl.top8_w),
                .out_addr = self.dAddr(self.sl.hyper),
                .M = DIM,
                .K = MOE_INTER,
                .top_k = TOP_K,
                .group_size = 64,
                .phase = 1,
            };
            try cg.final_combine.addDispatch(self.kernels.moe_down_combine, .{ DIM / 128, S, 1 }, std.mem.asBytes(&comb), .g13x);
            try cg.final_combine.compile(self.dev, &self.kmod, false);
            cg.final_inited = true;
        }

        self.ane_chunk_graphs[bank] = cg;
        return cg;
    }

    fn runLazySeFallback(self: *Qwen4Agx, slot: *?replay.AgxReplayGraph, lw: LayerWeights) !void {
        const S: u32 = MAX_BATCH;
        if (slot.* == null) {
            var g = replay.AgxReplayGraph.init(self.allocator);
            errdefer g.deinit(self.dev);
            const sh_gu = q4_abi.ShGateUpArgs{
                .x_addr = self.dAddr(self.sl.mixed),
                .gw_addr = lw.sh_gate.w,
                .gs_addr = lw.sh_gate.s,
                .gb_addr = lw.sh_gate.b,
                .uw_addr = lw.sh_up.w,
                .us_addr = lw.sh_up.s,
                .ub_addr = lw.sh_up.b,
                .out_addr = self.dAddr(self.sl.sh_mid),
                .H = SHARED_INTER,
                .K = DIM,
            };
            try g.addDispatch(self.kernels.sh_gate_up_s2, .{ SHARED_INTER / 4, S / 2, 1 }, std.mem.asBytes(&sh_gu), .g13x);
            try self.recordQmm8(&g, lw.sh_down, self.dAddr(self.sl.sh_mid), self.dAddr(self.sl.sh_out), 0, DIM, SHARED_INTER, S, 0, .g13x);
            try g.compile(self.dev, &self.kmod, false);
            slot.* = g;
        }
        _ = try slot.*.?.submitAndWait(self.dev, PREFILL_TIMEOUT_NS);
    }

    fn runLazyQmmFallback(
        self: *Qwen4Agx,
        slot: *?replay.AgxReplayGraph,
        lin: QuantLinear,
        x_addr: u64,
        y_addr: u64,
        extra_addr: u64,
        M: u32,
        K: u32,
        S: u32,
        out_mode: u32,
    ) !void {
        if (slot.* == null) {
            var g = replay.AgxReplayGraph.init(self.allocator);
            errdefer g.deinit(self.dev);
            try self.recordQmm8(&g, lin, x_addr, y_addr, extra_addr, M, K, S, out_mode, .g13x);
            try g.compile(self.dev, &self.kmod, false);
            slot.* = g;
        }
        _ = try slot.*.?.submitAndWait(self.dev, PREFILL_TIMEOUT_NS);
    }

    fn runAneChunk512(
        self: *Qwen4Agx,
        bank: u1,
        pos0: u32,
        compute_head: bool,
        do_mtp_observe: bool,
        is_first_mtp: bool,
        mtp_pos0: u32,
    ) !u32 {
        const S: u32 = MAX_BATCH;
        const HALF_S: u32 = S / 2;
        const rig = self.ane_rig.?;
        const full_dense = (rig.mode == .full_dense);
        const cg = try self.getOrBuildAneChunkGraphs(bank);

        const sc_base = self.scratch_buf.hostSlice().?.ptr;
        const mixed_ptr: [*]const u16 = @ptrCast(@alignCast(sc_base + @as(usize, @intCast(self.sl.mixed))));
        const gdn_qkv_ptr: [*]u16 = @ptrCast(@alignCast(sc_base + @as(usize, @intCast(self.sl.gdn_qkv))));
        const gdn_z_ptr: [*]u16 = @ptrCast(@alignCast(sc_base + @as(usize, @intCast(self.sl.gdn_z))));
        const attn_qg_ptr: [*]u16 = @ptrCast(@alignCast(sc_base + @as(usize, @intCast(self.sl.attn_qg))));
        const sh_out_ptr: [*]u16 = @ptrCast(@alignCast(sc_base + @as(usize, @intCast(self.sl.sh_out))));

        for (0..NUM_LAYERS) |l| {
            const lw = self.layers[l];
            const lg = &cg.layers[l];

            if (!lw.is_full_attn) {
                if (!full_dense) {
                    // Single uninterrupted GPU trunk: [prev combine] + [PLE] + attn_hc + full GDN + mlp_hc!
                    _ = try lg.gdn_trunk_gpu.?.submitAndWait(self.dev, PREFILL_TIMEOUT_NS);
                } else {
                    // 1) [embed/prev combine] + [PLE] + attn_hc -> mixed[0..511]
                    _ = try lg.gdn_trunk_gpu.?.submitAndWait(self.dev, PREFILL_TIMEOUT_NS);

                    // 2) 50/50 split in_proj_qkv: GPU [0..255]+a+b || Dual-ANE [256..511]!
                    const t_qkv = try lg.gdn_qkv_lo_gpu.?.submitAsync(self.dev);
                    var qkv_ok = false;
                    if (rig.isUsable()) {
                        if (rig.runLinear256Hi8K(false, lw.gdn_slot, mixed_ptr, gdn_qkv_ptr)) {
                            qkv_ok = true;
                        } else |_| {}
                    }
                    _ = try lg.gdn_qkv_lo_gpu.?.wait(self.dev, t_qkv, PREFILL_TIMEOUT_NS);
                    if (!qkv_ok) {
                        try self.runLazyQmmFallback(
                            &lg.gdn_qkv_hi_fb,
                            lw.in_proj_qkv,
                            self.dAddr(self.sl.mixed) + @as(u64, HALF_S) * DIM * 2,
                            self.dAddr(self.sl.gdn_qkv) + @as(u64, HALF_S) * GDN_CONV_DIM * 2,
                            0,
                            GDN_CONV_DIM,
                            DIM,
                            HALF_S,
                            0,
                        );
                    }

                    // 3) 100%-hidden Dual-ANE in_proj_z[0..511] || GPU gdn_conv + gdn_wy_prep + gdn_chunk!
                    const t_core = try lg.gdn_core_gpu.?.submitAsync(self.dev);
                    var z_ok = false;
                    if (rig.isUsable()) {
                        if (rig.runGdnZ512(lw.gdn_slot, mixed_ptr, gdn_z_ptr)) {
                            z_ok = true;
                        } else |_| {}
                    }
                    _ = try lg.gdn_core_gpu.?.wait(self.dev, t_core, PREFILL_TIMEOUT_NS);
                    if (!z_ok) {
                        try self.runLazyQmmFallback(
                            &lg.gdn_z_fb,
                            lw.in_proj_z,
                            self.dAddr(self.sl.mixed),
                            self.dAddr(self.sl.gdn_z),
                            0,
                            GDN_VAL_DIM,
                            DIM,
                            S,
                            0,
                        );
                    }

                    // 4) rmsnorm_gated + out_proj_gdn + hc_inject + mlp_hc (single fused GPU submit!)
                    _ = try lg.gdn_post_gpu.?.submitAndWait(self.dev, PREFILL_TIMEOUT_NS);
                }
            } else {
                // FullAttn pre: [prev combine] + attn_hc (+ q/k/v in se_only)
                _ = try lg.attn_pre_gpu.?.submitAndWait(self.dev, PREFILL_TIMEOUT_NS);

                if (full_dense) {
                    // 50/50 split q_proj: GPU q[0..255]+k+v || Dual-ANE q[256..511]!
                    const t_qg = try lg.attn_qkv_lo_gpu.?.submitAsync(self.dev);
                    var qg_ok = false;
                    if (rig.isUsable()) {
                        if (rig.runLinear256Hi8K(true, lw.attn_slot, mixed_ptr, attn_qg_ptr)) {
                            qg_ok = true;
                        } else |_| {}
                    }
                    _ = try lg.attn_qkv_lo_gpu.?.wait(self.dev, t_qg, PREFILL_TIMEOUT_NS);
                    if (!qg_ok) {
                        try self.runLazyQmmFallback(
                            &lg.attn_q_hi_fb,
                            lw.q_proj,
                            self.dAddr(self.sl.mixed) + @as(u64, HALF_S) * DIM * 2,
                            self.dAddr(self.sl.attn_qg) + @as(u64, HALF_S) * ATTN_QG_DIM * 2,
                            0,
                            ATTN_QG_DIM,
                            DIM,
                            HALF_S,
                            0,
                        );
                    }
                }

                if (pos0 == 0) {
                    // Single fused GPU submit: qk_rope(pos0=0) + flash_q8(pos0=0) + o_proj + hc_inject + mlp_hc!
                    _ = try lg.attn_pos0_tail_gpu.?.submitAndWait(self.dev, PREFILL_TIMEOUT_NS);
                } else {
                    self.releaseScratchGraph();
                    var ga = replay.AgxReplayGraph.init(self.allocator);
                    var ga_owned = true;
                    errdefer if (ga_owned) ga.deinit(self.dev);
                    const ac = self.attn_caches[lw.attn_slot];
                    const kv_base = self.attn_kv_buf.gpu_va;
                    try self.recordAttnQkRope(&ga, kv_base, ac, self.dAddr(self.sl.attn_qg), self.dAddr(self.sl.attn_k), self.dAddr(self.sl.attn_v), lw.q_norm, lw.k_norm, self.dAddr(self.sl.attn_q), pos0, S, 0);
                    try self.recordAttnSdpaOrFlash(&ga, kv_base, ac, self.dAddr(self.sl.attn_q), self.dAddr(self.sl.attn_qg), self.dAddr(self.sl.attn_out), pos0, S, 0, 0);
                    try ga.compile(self.dev, &self.kmod, false);
                    ga_owned = false;
                    self.scratch_graph = ga;
                    _ = try self.scratch_graph.?.submitAndWait(self.dev, PREFILL_TIMEOUT_NS);
                    _ = try lg.attn_post_gpu.?.submitAndWait(self.dev, PREFILL_TIMEOUT_NS);
                }
            }

            // 100% hidden Dual-ANE Shared Expert [0..511] || GPU Routed 256-expert Q4 MoE!
            const t_moe = try lg.moe_routed_gpu.submitAsync(self.dev);
            var se_ane_ok = false;
            if (rig.isUsable()) {
                if (rig.runSharedExpert512(l, mixed_ptr, sh_out_ptr)) {
                    se_ane_ok = true;
                } else |_| {}
            }
            _ = try lg.moe_routed_gpu.wait(self.dev, t_moe, PREFILL_TIMEOUT_NS);
            if (!se_ane_ok) try self.runLazySeFallback(&lg.se_fb, lw);
        }

        // Layer 39 final combine + optional head + optional MTP observe
        if (compute_head or do_mtp_observe) {
            self.releaseScratchGraph();
            var gt = replay.AgxReplayGraph.init(self.allocator);
            var gt_owned = true;
            errdefer if (gt_owned) gt.deinit(self.dev);
            const comb = q4_abi.MoeDownCombineArgs{
                .mid_addr = self.dAddr(self.sl.moe_down_tmp),
                .w_addr = self.dAddr(self.sl.sh_out),
                .s_addr = self.dAddr(self.sl.sh_egate),
                .b_addr = self.dAddr(self.sl.hc_inject),
                .idx_addr = self.dAddr(self.sl.top8_w),
                .out_addr = self.dAddr(self.sl.hyper),
                .M = DIM,
                .K = MOE_INTER,
                .top_k = TOP_K,
                .group_size = 64,
                .phase = 1,
            };
            try gt.addDispatch(self.kernels.moe_down_combine, .{ DIM / 128, S, 1 }, std.mem.asBytes(&comb), .g13x);
            if (compute_head) try self.recordStandardHead(&gt, S);
            if (do_mtp_observe) try self.recordPrefillMtpObserve(&gt, S, is_first_mtp, mtp_pos0);
            try gt.compile(self.dev, &self.kmod, false);
            gt_owned = false;
            self.scratch_graph = gt;
            _ = try self.scratch_graph.?.submitAndWait(self.dev, PREFILL_TIMEOUT_NS);
        } else {
            _ = try cg.final_combine.submitAndWait(self.dev, PREFILL_TIMEOUT_NS);
        }

        if (rig.isUsable()) self.ane_chunks += 1;
        return 400;
    }

    pub fn prefillBatch(self: *Qwen4Agx, tokens: []const u32, compute_head: bool) !StepResult {
        if (tokens.len == 0) return error.EmptyPrompt;
        if (self.poisoned) return error.ModelPoisoned;
        if (self.dev.quarantined) return error.DeviceQuarantined;
        if (self.mtp_verify_pending) return error.MtpVerifyPending;
        if (self.pos + tokens.len > self.max_ctx) return error.ContextFull;
        for (tokens) |t| {
            if (t >= VOCAB) return error.InvalidTokenId;
        }

        if (tokens.len == 1 and compute_head) return self.stepOne(tokens[0]);

        errdefer self.poisoned = true;
        var last_res: StepResult = .{ .next_tok = 0, .max_logit = 0.0, .dispatches = 0 };
        var off: usize = 0;
        while (off < tokens.len) {
            const chunk_len = @min(tokens.len - off, MAX_BATCH);
            const is_last = (off + chunk_len == tokens.len);
            const chunk = tokens[off .. off + chunk_len];
            const S: u32 = @intCast(chunk_len);
            const bank = self.gdn_state_buf_idx;
            const bk = splitBucket(self.pos + S - 1);
            const next_prev = self.stageInputs(chunk, self.pos, self.mtp_pos);

            if (S == MAX_BATCH and self.isAnePrefillActive()) {
                last_res.dispatches = try self.runAneChunk512(bank, self.pos, is_last and compute_head, false, false, 0);
            } else {
                self.releaseScratchGraph();
                var g = replay.AgxReplayGraph.init(self.allocator);
                var g_owned = true;
                errdefer if (g_owned) g.deinit(self.dev);
                try self.recordForward(&g, S, self.pos, bk, bank, is_last and compute_head, false, false);
                try g.compile(self.dev, &self.kmod, false);
                g_owned = false;
                self.scratch_graph = g;
                _ = try self.scratch_graph.?.submitAndWait(self.dev, PREFILL_TIMEOUT_NS);
                last_res.dispatches = @intCast(self.scratch_graph.?.ops.items.len);
            }

            self.ple_prev_toks = next_prev;
            self.pos += S;
            self.mtp_ready = false;
            off += chunk_len;
        }

        if (compute_head) {
            capabilities.cpuLoadFence();
            const io_base = self.io_buf.hostSlice().?.ptr;
            const out_tok: *const u32 = @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.out_tok))));
            const out_val: *const f32 = @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.out_val))));
            if (out_tok.* >= VOCAB or !std.math.isFinite(out_val.*)) return error.InvalidModelOutput;
            last_res.next_tok = out_tok.*;
            last_res.max_logit = out_val.*;
            self.logits_valid = true;
        } else {
            self.logits_valid = false;
        }
        return last_res;
    }

    pub fn prefillForMtpChunk(
        self: *Qwen4Agx,
        tokens: []const u32,
        compute_logits: bool,
        next_tok_hint: ?u32,
    ) !StepResult {
        _ = next_tok_hint;
        if (tokens.len == 0) return error.EmptyPrompt;
        if (self.mtp == null) return self.prefillBatch(tokens, compute_logits);
        if (self.poisoned) return error.ModelPoisoned;
        if (self.dev.quarantined) return error.DeviceQuarantined;
        if (self.mtp_verify_pending) return error.MtpVerifyPending;
        if (self.pos + tokens.len > self.max_ctx) return error.ContextFull;
        for (tokens) |t| {
            if (t >= VOCAB) return error.InvalidTokenId;
        }

        errdefer self.poisoned = true;
        var last_res: StepResult = .{ .next_tok = 0, .max_logit = 0.0, .dispatches = 0 };
        var off: usize = 0;
        while (off < tokens.len) {
            const chunk_len = @min(tokens.len - off, MAX_BATCH);
            const is_last = (off + chunk_len == tokens.len);
            const chunk = tokens[off .. off + chunk_len];
            const S: u32 = @intCast(chunk_len);
            const is_first = (self.pos == 0);
            const bank = self.gdn_state_buf_idx;
            const bk = splitBucket(self.pos + S - 1);
            const next_prev = self.stageInputs(chunk, self.pos, self.mtp_pos);

            if (S == MAX_BATCH and self.isAnePrefillActive()) {
                last_res.dispatches = try self.runAneChunk512(bank, self.pos, is_last and compute_logits, true, is_first, self.mtp_pos);
            } else {
                self.releaseScratchGraph();
                var g = replay.AgxReplayGraph.init(self.allocator);
                var g_owned = true;
                errdefer if (g_owned) g.deinit(self.dev);
                try self.recordForward(&g, S, self.pos, bk, bank, is_last and compute_logits, false, false);
                try self.recordPrefillMtpObserve(&g, S, is_first, self.mtp_pos);
                try g.compile(self.dev, &self.kmod, false);
                g_owned = false;
                self.scratch_graph = g;
                _ = try self.scratch_graph.?.submitAndWait(self.dev, PREFILL_TIMEOUT_NS);
                last_res.dispatches = @intCast(self.scratch_graph.?.ops.items.len);
            }

            self.ple_prev_toks = next_prev;
            const obs_count: u32 = if (is_first) (S - 1) else S;
            self.pos += S;
            self.mtp_pos += obs_count;
            self.mtp_ready = (self.pos > 0 and self.mtp_pos + 1 == self.pos);
            off += chunk_len;
        }

        if (compute_logits) {
            capabilities.cpuLoadFence();
            const io_base = self.io_buf.hostSlice().?.ptr;
            const out_tok: *const u32 = @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.out_tok))));
            const out_val: *const f32 = @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.out_val))));
            if (out_tok.* >= VOCAB or !std.math.isFinite(out_val.*)) return error.InvalidModelOutput;
            last_res.next_tok = out_tok.*;
            last_res.max_logit = out_val.*;
            self.logits_valid = true;
        } else {
            self.logits_valid = false;
        }
        return last_res;
    }

    pub fn prefillForMtp(self: *Qwen4Agx, tokens: []const u32) !StepResult {
        return self.prefillForMtpChunk(tokens, true, null);
    }

    pub fn mtpDraftInitial(self: *Qwen4Agx, anchor: u32) !u32 {
        if (self.poisoned) return error.ModelPoisoned;
        if (self.dev.quarantined) return error.DeviceQuarantined;
        const mtp = self.mtp orelse return error.MtpNotLoaded;
        if (!self.mtp_ready or self.mtp_pos + 1 != self.pos) return error.MtpStateDesync;
        if (anchor >= VOCAB) return error.InvalidTokenId;
        if (self.mtp_pos >= self.max_ctx) return error.ContextFull;

        errdefer self.poisoned = true;
        const io_base = self.io_buf.hostSlice().?.ptr;
        const tok_dst: [*]u32 = @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.tok_ids))));
        const ctrl_dst: [*]u32 = @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.step_ctrl))));
        tok_dst[0] = anchor;
        ctrl_dst[48] = self.mtp_pos;
        capabilities.cpuStoreFence();

        const bk = splitBucket(self.mtp_pos);
        const pos_addr = self.ioAddr(self.io_layout.step_ctrl) + 192;
        if (self.mtp_init_graphs[bk] == null) {
            var g = replay.AgxReplayGraph.init(self.allocator);
            errdefer g.deinit(self.dev);
            try self.recordMtpStep(
                &g,
                mtp,
                self.ioAddr(self.io_layout.tok_ids),
                self.dAddr(self.sl.mtp_prev_tail),
                1,
                0,
                bk,
                self.ioAddr(self.io_layout.mtp_draft_toks),
                true,
                pos_addr,
                pos_addr,
            );
            try g.compile(self.dev, &self.kmod, false);
            self.mtp_init_graphs[bk] = g;
        }
        _ = try self.mtp_init_graphs[bk].?.submitAndWait(self.dev, STEP_TIMEOUT_NS);

        capabilities.cpuLoadFence();
        const draft_ptr: *const u32 = @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.mtp_draft_toks))));
        if (draft_ptr.* >= VOCAB) return error.InvalidModelOutput;
        self.mtp_pos += 1;
        self.mtp_ready = false;
        return draft_ptr.*;
    }

    pub fn stepVerifyAndDraft(self: *Qwen4Agx, anchor: u32, draft: u32) !VerifyDraftResult {
        if (self.poisoned) return error.ModelPoisoned;
        if (self.dev.quarantined) return error.DeviceQuarantined;
        if (self.mtp == null) return error.MtpNotLoaded;
        if (self.mtp_verify_pending) return error.MtpVerifyAlreadyPending;
        if (self.mtp_pos != self.pos) return error.MtpPositionDesync;
        if (self.pos + 2 > self.max_ctx or self.mtp_pos + 2 > self.max_ctx) return error.ContextFull;
        if (anchor >= VOCAB or draft >= VOCAB) return error.InvalidTokenId;

        self.mtp_redraft_ready = false;
        self.logits_valid = false;
        const toks = [_]u32{ anchor, draft };
        const next_prev = self.stageInputs(&toks, self.pos, self.mtp_pos);
        const bk = splitBucket(self.pos + 1);
        const bank = self.gdn_state_buf_idx;

        errdefer self.poisoned = true;
        if (self.s2_mtp_graphs[bank][bk] == null) {
            var g = replay.AgxReplayGraph.init(self.allocator);
            errdefer g.deinit(self.dev);
            try self.recordForward(&g, 2, 0, bk, bank, true, true, true);
            try g.compile(self.dev, &self.kmod, false);
            self.s2_mtp_graphs[bank][bk] = g;
        }
        const g = &self.s2_mtp_graphs[bank][bk].?;
        _ = try g.submitAndWait(self.dev, STEP_TIMEOUT_NS);

        capabilities.cpuLoadFence();
        const io_base = self.io_buf.hostSlice().?.ptr;
        const out_tok: [*]const u32 = @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.out_tok))));
        const out_val: [*]const f32 = @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.out_val))));
        const draft_ptr: *const u32 = @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.mtp_draft_toks))));
        if (out_tok[0] >= VOCAB or out_tok[1] >= VOCAB or draft_ptr.* >= VOCAB or !std.math.isFinite(out_val[0]) or !std.math.isFinite(out_val[1])) {
            return error.InvalidModelOutput;
        }

        self.ple_prev_toks = next_prev;
        self.logits_valid = true;
        self.mtp_verify_pending = true;
        self.mtp_pending_pos0 = self.pos;
        self.mtp_pending_bank = bank;
        return .{
            .tok0 = out_tok[0],
            .tok1 = out_tok[1],
            .logit0 = out_val[0],
            .logit1 = out_val[1],
            .spec_next_draft = draft_ptr.*,
            .dispatches = @intCast(g.ops.items.len),
        };
    }

    pub fn commitFastAccept(self: *Qwen4Agx, pos0: u32) void {
        if (self.mtp == null or !self.mtp_verify_pending or pos0 != self.mtp_pending_pos0 or self.gdn_state_buf_idx != self.mtp_pending_bank) {
            self.poisoned = true;
            return;
        }
        self.mtp_verify_pending = false;
        self.gdn_state_buf_idx ^= 1;
        self.pos = pos0 + 2;
        self.mtp_pos = pos0 + 2;
        self.mtp_ready = false;
        self.mtp_redraft_ready = true;
    }

    pub fn mtpRollbackAndDraft(self: *Qwen4Agx, pos0: u32, bonus_tok: u32, draft_next: bool) !u32 {
        if (self.poisoned) return error.ModelPoisoned;
        if (self.dev.quarantined) return error.DeviceQuarantined;
        const mtp = self.mtp orelse return error.MtpNotLoaded;
        if (!self.mtp_verify_pending or pos0 != self.mtp_pending_pos0 or self.gdn_state_buf_idx != self.mtp_pending_bank) {
            self.poisoned = true;
            return error.MtpVerifyNotPending;
        }
        if (bonus_tok >= VOCAB) return error.InvalidTokenId;
        if (pos0 >= self.max_ctx) return error.ContextFull;

        errdefer self.poisoned = true;
        self.mtp_verify_pending = false;
        self.mtp_redraft_ready = false;
        self.logits_valid = false;
        self.ple_prev_toks[0] = self.ple_tok_hist[1];
        self.ple_prev_toks[1] = self.ple_tok_hist[2];

        const io_base = self.io_buf.hostSlice().?.ptr;
        const tok_dst: [*]u32 = @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.tok_ids))));
        const ctrl_dst: [*]u32 = @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.step_ctrl))));
        tok_dst[0] = bonus_tok;
        ctrl_dst[48] = pos0;
        capabilities.cpuStoreFence();

        const bank = self.gdn_state_buf_idx;
        const bk = splitBucket(pos0);
        const d_idx: usize = if (draft_next) 1 else 0;
        const rb_pos_addr = self.ioAddr(self.io_layout.step_ctrl) + 192;

        if (self.rollback_graphs[bank][bk][d_idx] == null) {
            var g = replay.AgxReplayGraph.init(self.allocator);
            errdefer g.deinit(self.dev);

            const ple_rw = q4_abi.MtpPrepArgs{
                .a_addr = self.dAddr(self.sl.ple_conv_hist) + @as(u64, HC_DIM) * 2,
                .c_addr = self.dAddr(self.sl.ple_conv_state),
                .dim = 9 * HC_DIM,
                .eps = 0.0,
                .mode = 2,
            };
            try g.addDispatch(self.kernels.mtp_prep, .{ (9 * HC_DIM) / 256, 1, 1 }, std.mem.asBytes(&ple_rw), .none);

            for (self.layers) |lw| {
                if (lw.is_full_attn) continue;
                const gc = self.gdn_caches[lw.gdn_slot];
                const gdn_rw = q4_abi.MtpPrepArgs{
                    .a_addr = self.gdnAddr(gc.hist_off) + @as(u64, GDN_CONV_DIM) * 2,
                    .c_addr = self.gdnAddr(gc.conv_off),
                    .dim = 3 * GDN_CONV_DIM,
                    .eps = 0.0,
                    .mode = 2,
                };
                try g.addDispatch(self.kernels.mtp_prep, .{ (3 * GDN_CONV_DIM) / 256, 1, 1 }, std.mem.asBytes(&gdn_rw), .none);

                const cur_st = self.gdnStateAddr(gc, bank);
                const dl = q4_abi.GdnDeltaArgs{
                    .qkv_addr = self.gdnAddr(gc.spec_qkv_off),
                    .a_addr = self.gdnAddr(gc.spec_a_off),
                    .b_addr = self.gdnAddr(gc.spec_b_off),
                    .A_log_addr = lw.gdn_A_log,
                    .dt_bias_addr = lw.gdn_dt_bias,
                    .state_addr = cur_st,
                    .state_out_addr = cur_st,
                    .y_addr = 0,
                    .S = 1,
                    .flags = 2,
                    .eps = RMS_EPS,
                };
                try g.addDispatch(self.kernels.gdn_delta, .{ GDN_DV / 16, GDN_NV, 1 }, std.mem.asBytes(&dl), .none);
            }

            try self.recordMtpStep(
                &g,
                mtp,
                self.ioAddr(self.io_layout.tok_ids),
                self.dAddr(self.sl.mtp_hidden_in),
                1,
                0,
                bk,
                if (draft_next) self.ioAddr(self.io_layout.mtp_draft_toks) else 0,
                draft_next,
                rb_pos_addr,
                rb_pos_addr,
            );
            try g.compile(self.dev, &self.kmod, false);
            self.rollback_graphs[bank][bk][d_idx] = g;
        }
        _ = try self.rollback_graphs[bank][bk][d_idx].?.submitAndWait(self.dev, STEP_TIMEOUT_NS);

        self.pos = pos0 + 1;
        self.mtp_pos = pos0 + 1;
        self.mtp_ready = false;
        if (!draft_next) return 0;

        capabilities.cpuLoadFence();
        const draft_ptr: *const u32 = @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.mtp_draft_toks))));
        if (draft_ptr.* >= VOCAB) return error.InvalidModelOutput;
        return draft_ptr.*;
    }

    pub fn mtpRedraftSlot1(self: *Qwen4Agx, mtp_pos_target: u32, sampled_tok1: u32) !u32 {
        if (self.poisoned) return error.ModelPoisoned;
        if (self.dev.quarantined) return error.DeviceQuarantined;
        if (self.mtp_verify_pending) return error.MtpVerifyPending;
        const mtp = self.mtp orelse return error.MtpNotLoaded;
        if (!self.mtp_redraft_ready or self.mtp_pos == 0 or mtp_pos_target != self.mtp_pos - 1) return error.MtpStateDesync;
        if (sampled_tok1 >= VOCAB) return error.InvalidTokenId;
        if (mtp_pos_target >= self.max_ctx) return error.ContextFull;

        self.mtp_redraft_ready = false;
        errdefer self.poisoned = true;
        const io_base = self.io_buf.hostSlice().?.ptr;
        const tok_dst: [*]u32 = @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.tok_ids))));
        const ctrl_dst: [*]u32 = @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.step_ctrl))));
        tok_dst[0] = sampled_tok1;
        ctrl_dst[48] = mtp_pos_target;
        capabilities.cpuStoreFence();

        const bk = splitBucket(mtp_pos_target);
        const pos_addr = self.ioAddr(self.io_layout.step_ctrl) + 192;
        if (self.mtp_redraft_graphs[bk] == null) {
            var g = replay.AgxReplayGraph.init(self.allocator);
            errdefer g.deinit(self.dev);
            try self.recordMtpStep(
                &g,
                mtp,
                self.ioAddr(self.io_layout.tok_ids),
                self.dAddr(self.sl.mtp_hidden_in) + @as(u64, HC_DIM) * 2,
                1,
                0,
                bk,
                self.ioAddr(self.io_layout.mtp_draft_toks),
                true,
                pos_addr,
                pos_addr,
            );
            try g.compile(self.dev, &self.kmod, false);
            self.mtp_redraft_graphs[bk] = g;
        }
        _ = try self.mtp_redraft_graphs[bk].?.submitAndWait(self.dev, STEP_TIMEOUT_NS);

        capabilities.cpuLoadFence();
        const draft_ptr: *const u32 = @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.mtp_draft_toks))));
        if (draft_ptr.* >= VOCAB) return error.InvalidModelOutput;
        return draft_ptr.*;
    }

    // -------------------------------------------------------------------------
    // Sampling & Self-Contained UMA Prefix Snapshot
    // -------------------------------------------------------------------------

    pub fn lastMaxLogit(self: *Qwen4Agx) f32 {
        capabilities.cpuLoadFence();
        const io_base = self.io_buf.hostSlice().?.ptr;
        const out_val: *const f32 = @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.out_val))));
        return out_val.*;
    }

    /// Build the sampling distribution for logit slot 0/1 (same contract as Qwen4Nv/Mistral5Agx):
    /// GPU top-candidate fast path when cand_delta is active and penalties are off, otherwise an exact
    /// full-vocab BF16 read straight from the UMA scratch buffer (zero-copy, no staging DMA).
    pub fn buildDistForSlot(
        self: *Qwen4Agx,
        slot: usize,
        cfg: sampler.SampleConfig,
        seen_counts: ?*const std.AutoHashMapUnmanaged(u32, u32),
    ) !sampler.FilteredDist {
        if (slot >= 2) return error.InvalidLogitSlot;
        if (self.isDeviceFaulted()) return error.DeviceFaulted;
        capabilities.cpuLoadFence();
        const io_base = self.io_buf.hostSlice().?.ptr;
        const sc_base = self.scratch_buf.hostSlice().?.ptr;

        if (self.cand_delta > 0.0 and !cfg.hasPenalties() and cfg.top_k >= 1 and cfg.top_k <= sampler.FilteredDist.MAX_CANDS) {
            const cand_cnt: [*]const u32 = @ptrCast(@alignCast(sc_base + @as(usize, @intCast(self.sl.cand_cnt))));
            const cnt = cand_cnt[slot];
            const min_p_exact = cfg.min_p > 0.0 and cfg.min_p < 1.0 and cfg.top_p >= 1.0 and self.cand_delta >= -@log(cfg.min_p) * cfg.temperature;
            const tail_negligible = self.cand_delta >= 11.5 * cfg.temperature or min_p_exact;
            if (cnt >= 1 and cnt <= MAX_CANDS and (tail_negligible or cnt >= cfg.top_k)) {
                const c_ids: [*]const u32 = @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.cand_ids))));
                const c_vals: [*]const f32 = @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.cand_vals))));
                const off = slot * MAX_CANDS;
                return sampler.buildFilteredDistFromCands(c_ids[off .. off + cnt], c_vals[off .. off + cnt], cfg);
            }
        }

        const logits: [*]const u16 = @ptrCast(@alignCast(sc_base + @as(usize, @intCast(self.sl.logits_bf16)) + slot * @as(usize, VOCAB) * 2));
        return sampler.buildFilteredDist(logits[0..VOCAB], cfg, seen_counts);
    }

    pub fn captureAgxPrefixSnapshot(
        self: *Qwen4Agx,
        allocator: std.mem.Allocator,
        prefix_tokens: []const u32,
        observe_mtp: bool,
    ) !AgxQwen4PrefixSnapshot {
        if (self.poisoned) return error.ModelPoisoned;
        if (self.dev.quarantined) return error.DeviceQuarantined;
        if (self.mtp_verify_pending) return error.MtpVerifyPending;
        if (prefix_tokens.len != self.pos) return error.SnapshotLengthMismatch;
        capabilities.cpuLoadFence();

        const tok_copy = try allocator.dupe(u32, prefix_tokens);
        errdefer allocator.free(tok_copy);

        const sc = self.scratch_buf.hostSlice().?;
        const ple_sz = 9 * HC_DIM * 2;
        const ple_conv = try allocator.dupe(u8, sc[@intCast(self.sl.ple_conv_state)..][0..ple_sz]);
        errdefer allocator.free(ple_conv);

        const gdn_raw = self.gdn_cache_buf.hostSlice().?;
        const conv_one = 3 * GDN_CONV_DIM * 2;
        const state_one = @as(usize, GDN_NV) * GDN_DV * GDN_DK * 4;
        const gdn_conv = try allocator.alloc(u8, NUM_GDN_LAYERS * conv_one);
        errdefer allocator.free(gdn_conv);
        const gdn_state = try allocator.alloc(u8, NUM_GDN_LAYERS * state_one);
        errdefer allocator.free(gdn_state);

        const bank = self.gdn_state_buf_idx;
        for (0..NUM_GDN_LAYERS) |gi| {
            const gc = self.gdn_caches[gi];
            @memcpy(gdn_conv[gi * conv_one ..][0..conv_one], gdn_raw[@intCast(gc.conv_off)..][0..conv_one]);
            const st_off = if (bank == 0) gc.state0_off else gc.state1_off;
            @memcpy(gdn_state[gi * state_one ..][0..state_one], gdn_raw[@intCast(st_off)..][0..state_one]);
        }

        // Pack compact 0..pos Q8_0 KV slices for all 10 FullAttn layers
        const kv_raw = self.attn_kv_buf.hostSlice().?;
        const per_head_kv = @as(usize, self.pos) * ATTN_HD;
        const per_head_sc = @as(usize, self.pos) * 4;
        const per_layer_kv = ATTN_NKV * (2 * per_head_kv + 2 * per_head_sc);
        const attn_kv = try allocator.alloc(u8, NUM_ATTN_LAYERS * per_layer_kv);
        errdefer allocator.free(attn_kv);

        var dst_off: usize = 0;
        for (0..NUM_ATTN_LAYERS) |ai| {
            const ac = self.attn_caches[ai];
            for (0..ATTN_NKV) |h| {
                const k_src = @as(usize, @intCast(ac.k_off)) + h * @as(usize, self.max_ctx) * ATTN_HD;
                @memcpy(attn_kv[dst_off..][0..per_head_kv], kv_raw[k_src..][0..per_head_kv]);
                dst_off += per_head_kv;
                const v_src = @as(usize, @intCast(ac.v_off)) + h * @as(usize, self.max_ctx) * ATTN_HD;
                @memcpy(attn_kv[dst_off..][0..per_head_kv], kv_raw[v_src..][0..per_head_kv]);
                dst_off += per_head_kv;
                const ks_src = @as(usize, @intCast(ac.ks_off)) + h * @as(usize, self.max_ctx) * 4;
                @memcpy(attn_kv[dst_off..][0..per_head_sc], kv_raw[ks_src..][0..per_head_sc]);
                dst_off += per_head_sc;
                const vs_src = @as(usize, @intCast(ac.vs_off)) + h * @as(usize, self.max_ctx) * 4;
                @memcpy(attn_kv[dst_off..][0..per_head_sc], kv_raw[vs_src..][0..per_head_sc]);
                dst_off += per_head_sc;
            }
        }

        const save_mtp = observe_mtp and self.mtp != null and self.mtp_kv_buf != null and self.mtp_ready and self.pos > 0 and self.mtp_pos + 1 == self.pos;
        const mtp_kv_len = if (save_mtp) (ATTN_NKV * (2 * @as(usize, self.mtp_pos) * ATTN_HD + 2 * @as(usize, self.mtp_pos) * 4)) else 0;
        const mtp_kv = try allocator.alloc(u8, mtp_kv_len);
        errdefer allocator.free(mtp_kv);
        if (save_mtp and self.mtp_pos > 0) {
            const mraw = self.mtp_kv_buf.?.hostSlice().?;
            const m_kv = @as(usize, self.mtp_pos) * ATTN_HD;
            const m_sc = @as(usize, self.mtp_pos) * 4;
            var moff: usize = 0;
            for (0..ATTN_NKV) |h| {
                const k_src = @as(usize, @intCast(self.mtp_kv_cache.k_off)) + h * @as(usize, self.max_ctx) * ATTN_HD;
                @memcpy(mtp_kv[moff..][0..m_kv], mraw[k_src..][0..m_kv]);
                moff += m_kv;
                const v_src = @as(usize, @intCast(self.mtp_kv_cache.v_off)) + h * @as(usize, self.max_ctx) * ATTN_HD;
                @memcpy(mtp_kv[moff..][0..m_kv], mraw[v_src..][0..m_kv]);
                moff += m_kv;
                const ks_src = @as(usize, @intCast(self.mtp_kv_cache.ks_off)) + h * @as(usize, self.max_ctx) * 4;
                @memcpy(mtp_kv[moff..][0..m_sc], mraw[ks_src..][0..m_sc]);
                moff += m_sc;
                const vs_src = @as(usize, @intCast(self.mtp_kv_cache.vs_off)) + h * @as(usize, self.max_ctx) * 4;
                @memcpy(mtp_kv[moff..][0..m_sc], mraw[vs_src..][0..m_sc]);
                moff += m_sc;
            }
        }

        const tail_sz: usize = if (save_mtp) HC_DIM * 2 else 0;
        const mtp_tail = if (save_mtp)
            try allocator.dupe(u8, sc[@intCast(self.sl.mtp_prev_tail)..][0..tail_sz])
        else
            try allocator.alloc(u8, 0);
        errdefer allocator.free(mtp_tail);

        return .{
            .tokens = tok_copy,
            .pos = self.pos,
            .mtp_pos = if (save_mtp) self.mtp_pos else 0,
            .mtp_ready = save_mtp,
            .ple_prev_toks = self.ple_prev_toks,
            .ple_conv_state = ple_conv,
            .gdn_conv = gdn_conv,
            .gdn_state = gdn_state,
            .attn_kv = attn_kv,
            .mtp_kv = mtp_kv,
            .mtp_prev_tail = mtp_tail,
        };
    }

    pub fn restoreAgxPrefixSnapshot(self: *Qwen4Agx, snap: *const AgxQwen4PrefixSnapshot) !void {
        if (self.dev.quarantined) return error.DeviceQuarantined;
        if (snap.pos > self.max_ctx or snap.mtp_pos > self.max_ctx) return error.ContextFull;
        if (snap.tokens.len != snap.pos) return error.InvalidSnapshot;

        const expected_ple = 9 * HC_DIM * 2;
        const conv_one = 3 * GDN_CONV_DIM * 2;
        const state_one = @as(usize, GDN_NV) * GDN_DV * GDN_DK * 4;
        const per_head_kv = @as(usize, snap.pos) * ATTN_HD;
        const per_head_sc = @as(usize, snap.pos) * 4;
        const expected_attn = NUM_ATTN_LAYERS * ATTN_NKV * (2 * per_head_kv + 2 * per_head_sc);
        if (snap.ple_conv_state.len != expected_ple or
            snap.gdn_conv.len != NUM_GDN_LAYERS * conv_one or
            snap.gdn_state.len != NUM_GDN_LAYERS * state_one or
            snap.attn_kv.len != expected_attn)
        {
            return error.InvalidSnapshot;
        }
        if (snap.mtp_ready) {
            if (snap.pos == 0 or snap.mtp_pos + 1 != snap.pos) return error.InvalidSnapshot;
            const expected_mtp_kv = ATTN_NKV * (2 * @as(usize, snap.mtp_pos) * ATTN_HD + 2 * @as(usize, snap.mtp_pos) * 4);
            if (snap.mtp_kv.len != expected_mtp_kv or snap.mtp_prev_tail.len != HC_DIM * 2) {
                return error.InvalidSnapshot;
            }
        }

        const sc = self.scratch_buf.hostSlice().?;
        @memcpy(sc[@intCast(self.sl.ple_conv_state)..][0..expected_ple], snap.ple_conv_state);
        @memset(sc[@intCast(self.sl.gdn_sync)..][0..1024], 0);

        const gdn_raw = self.gdn_cache_buf.hostSlice().?;
        for (0..NUM_GDN_LAYERS) |gi| {
            const gc = self.gdn_caches[gi];
            @memcpy(gdn_raw[@intCast(gc.conv_off)..][0..conv_one], snap.gdn_conv[gi * conv_one ..][0..conv_one]);
            @memcpy(gdn_raw[@intCast(gc.state0_off)..][0..state_one], snap.gdn_state[gi * state_one ..][0..state_one]);
        }

        const kv_raw = self.attn_kv_buf.hostSlice().?;
        var src_off: usize = 0;
        for (0..NUM_ATTN_LAYERS) |ai| {
            const ac = self.attn_caches[ai];
            for (0..ATTN_NKV) |h| {
                const k_dst = @as(usize, @intCast(ac.k_off)) + h * @as(usize, self.max_ctx) * ATTN_HD;
                @memcpy(kv_raw[k_dst..][0..per_head_kv], snap.attn_kv[src_off..][0..per_head_kv]);
                src_off += per_head_kv;
                const v_dst = @as(usize, @intCast(ac.v_off)) + h * @as(usize, self.max_ctx) * ATTN_HD;
                @memcpy(kv_raw[v_dst..][0..per_head_kv], snap.attn_kv[src_off..][0..per_head_kv]);
                src_off += per_head_kv;
                const ks_dst = @as(usize, @intCast(ac.ks_off)) + h * @as(usize, self.max_ctx) * 4;
                @memcpy(kv_raw[ks_dst..][0..per_head_sc], snap.attn_kv[src_off..][0..per_head_sc]);
                src_off += per_head_sc;
                const vs_dst = @as(usize, @intCast(ac.vs_off)) + h * @as(usize, self.max_ctx) * 4;
                @memcpy(kv_raw[vs_dst..][0..per_head_sc], snap.attn_kv[src_off..][0..per_head_sc]);
                src_off += per_head_sc;
            }
        }

        if (snap.mtp_ready and self.mtp_kv_buf != null) {
            if (snap.mtp_pos > 0) {
                const mraw = self.mtp_kv_buf.?.hostSlice().?;
                const m_kv = @as(usize, snap.mtp_pos) * ATTN_HD;
                const m_sc = @as(usize, snap.mtp_pos) * 4;
                var moff: usize = 0;
                for (0..ATTN_NKV) |h| {
                    const k_dst = @as(usize, @intCast(self.mtp_kv_cache.k_off)) + h * @as(usize, self.max_ctx) * ATTN_HD;
                    @memcpy(mraw[k_dst..][0..m_kv], snap.mtp_kv[moff..][0..m_kv]);
                    moff += m_kv;
                    const v_dst = @as(usize, @intCast(self.mtp_kv_cache.v_off)) + h * @as(usize, self.max_ctx) * ATTN_HD;
                    @memcpy(mraw[v_dst..][0..m_kv], snap.mtp_kv[moff..][0..m_kv]);
                    moff += m_kv;
                    const ks_dst = @as(usize, @intCast(self.mtp_kv_cache.ks_off)) + h * @as(usize, self.max_ctx) * 4;
                    @memcpy(mraw[ks_dst..][0..m_sc], snap.mtp_kv[moff..][0..m_sc]);
                    moff += m_sc;
                    const vs_dst = @as(usize, @intCast(self.mtp_kv_cache.vs_off)) + h * @as(usize, self.max_ctx) * 4;
                    @memcpy(mraw[vs_dst..][0..m_sc], snap.mtp_kv[moff..][0..m_sc]);
                    moff += m_sc;
                }
            }
            if (snap.mtp_prev_tail.len == HC_DIM * 2) {
                @memcpy(sc[@intCast(self.sl.mtp_prev_tail)..][0 .. HC_DIM * 2], snap.mtp_prev_tail);
            }
        }

        self.pos = snap.pos;
        self.mtp_pos = if (snap.mtp_ready and self.mtp != null) snap.mtp_pos else 0;
        self.mtp_ready = snap.mtp_ready and self.mtp != null;
        self.mtp_verify_pending = false;
        self.mtp_redraft_ready = false;
        self.gdn_state_buf_idx = 0;
        self.ple_prev_toks = snap.ple_prev_toks;
        self.logits_valid = false;
        self.poisoned = false;
        capabilities.cpuStoreFence();
    }

    /// Pre-compile S=2 MTP decode, rollback, redraft, and Dual-ANE chunk replay graphs at startup
    /// so the very first request in every KV bucket (0..98K) and the first 2K+ Pi turn hit peak speed
    /// with zero lazy CDM/USC graph compilation stalls inside TTFT or decode timers.
    /// Budget exhaustion during optional warmup is non-fatal (stops warming additional buckets cleanly).
    pub fn warmupGraphs(self: *Qwen4Agx) !void {
        if (self.ane_rig) |rig| {
            for ([_]u1{ 0, 1 }) |bank| {
                _ = self.getOrBuildAneChunkGraphs(bank) catch |e| switch (e) {
                    error.UmaBudgetExceeded, error.OutOfMemory => {
                        for (0..2) |b| {
                            if (self.ane_chunk_graphs[b]) |cg| {
                                cg.deinit(self.dev);
                                self.allocator.destroy(cg);
                                self.ane_chunk_graphs[b] = null;
                            }
                        }
                        const res = rig.deinitAndReport();
                        self.dev.uma_allocated_bytes -|= res.released_bytes;
                        self.ane_rig = null;
                        if (res.quarantined or res.retained_bos > 0) return error.AneTeardownIncomplete;
                        std.debug.print("qwen4_agx: UMA budget too tight for Dual-ANE chunk graphs ({s}); released {d} MiB ANE BOs and falling back to GPU-only\n", .{
                            @errorName(e),
                            res.released_bytes / (1024 * 1024),
                        });
                        break;
                    },
                    else => return e,
                };
            }
        }
        const max_bk: usize = @min(SPLIT_BUCKETS, splitBucket(if (self.max_ctx > 0) self.max_ctx - 1 else 0) + 1);
        for (0..max_bk) |bk| {
            for ([_]u1{ 0, 1 }) |bank| {
                if (self.s1_graphs[bank][bk] == null) {
                    var g = replay.AgxReplayGraph.init(self.allocator);
                    errdefer g.deinit(self.dev);
                    try self.recordForward(&g, 1, 0, bk, bank, true, false, true);
                    g.compile(self.dev, &self.kmod, false) catch |e| switch (e) {
                        error.UmaBudgetExceeded, error.OutOfMemory => {
                            g.deinit(self.dev);
                            return;
                        },
                        else => return e,
                    };
                    self.s1_graphs[bank][bk] = g;
                }
            }
        }
        const pos_addr = self.ioAddr(self.io_layout.step_ctrl) + 192;
        if (self.mtp) |mtp| {
            for (0..max_bk) |bk| {
                if (self.mtp_init_graphs[bk] == null) {
                    var g = replay.AgxReplayGraph.init(self.allocator);
                    errdefer g.deinit(self.dev);
                    try self.recordMtpStep(&g, mtp, self.ioAddr(self.io_layout.tok_ids), self.dAddr(self.sl.mtp_prev_tail), 1, 0, bk, self.ioAddr(self.io_layout.mtp_draft_toks), true, pos_addr, pos_addr);
                    g.compile(self.dev, &self.kmod, false) catch |e| switch (e) {
                        error.UmaBudgetExceeded, error.OutOfMemory => {
                            g.deinit(self.dev);
                            return;
                        },
                        else => return e,
                    };
                    self.mtp_init_graphs[bk] = g;
                }
                if (self.mtp_redraft_graphs[bk] == null) {
                    var g = replay.AgxReplayGraph.init(self.allocator);
                    errdefer g.deinit(self.dev);
                    try self.recordMtpStep(&g, mtp, self.ioAddr(self.io_layout.tok_ids), self.dAddr(self.sl.mtp_hidden_in) + @as(u64, HC_DIM) * 2, 1, 0, bk, self.ioAddr(self.io_layout.mtp_draft_toks), true, pos_addr, pos_addr);
                    g.compile(self.dev, &self.kmod, false) catch |e| switch (e) {
                        error.UmaBudgetExceeded, error.OutOfMemory => {
                            g.deinit(self.dev);
                            return;
                        },
                        else => return e,
                    };
                    self.mtp_redraft_graphs[bk] = g;
                }
                for ([_]u1{ 0, 1 }) |bank| {
                    if (self.s2_mtp_graphs[bank][bk] == null) {
                        var g = replay.AgxReplayGraph.init(self.allocator);
                        errdefer g.deinit(self.dev);
                        try self.recordForward(&g, 2, 0, bk, bank, true, true, true);
                        g.compile(self.dev, &self.kmod, false) catch |e| switch (e) {
                            error.UmaBudgetExceeded, error.OutOfMemory => {
                                g.deinit(self.dev);
                                return;
                            },
                            else => return e,
                        };
                        self.s2_mtp_graphs[bank][bk] = g;
                    }
                    for ([_]usize{ 0, 1 }) |d_idx| {
                        if (self.rollback_graphs[bank][bk][d_idx] == null) {
                            const draft_next = (d_idx == 1);
                            var g = replay.AgxReplayGraph.init(self.allocator);
                            errdefer g.deinit(self.dev);
                            const ple_rw = q4_abi.MtpPrepArgs{
                                .a_addr = self.dAddr(self.sl.ple_conv_hist) + @as(u64, HC_DIM) * 2,
                                .c_addr = self.dAddr(self.sl.ple_conv_state),
                                .dim = 9 * HC_DIM,
                                .eps = 0.0,
                                .mode = 2,
                            };
                            try g.addDispatch(self.kernels.mtp_prep, .{ (9 * HC_DIM) / 256, 1, 1 }, std.mem.asBytes(&ple_rw), .none);
                            for (self.layers) |lw| {
                                if (lw.is_full_attn) continue;
                                const gc = self.gdn_caches[lw.gdn_slot];
                                const gdn_rw = q4_abi.MtpPrepArgs{
                                    .a_addr = self.gdnAddr(gc.hist_off) + @as(u64, GDN_CONV_DIM) * 2,
                                    .c_addr = self.gdnAddr(gc.conv_off),
                                    .dim = 3 * GDN_CONV_DIM,
                                    .eps = 0.0,
                                    .mode = 2,
                                };
                                try g.addDispatch(self.kernels.mtp_prep, .{ (3 * GDN_CONV_DIM) / 256, 1, 1 }, std.mem.asBytes(&gdn_rw), .none);
                                const cur_st = self.gdnStateAddr(gc, bank);
                                const dl = q4_abi.GdnDeltaArgs{
                                    .qkv_addr = self.gdnAddr(gc.spec_qkv_off),
                                    .a_addr = self.gdnAddr(gc.spec_a_off),
                                    .b_addr = self.gdnAddr(gc.spec_b_off),
                                    .A_log_addr = lw.gdn_A_log,
                                    .dt_bias_addr = lw.gdn_dt_bias,
                                    .state_addr = cur_st,
                                    .state_out_addr = cur_st,
                                    .y_addr = 0,
                                    .S = 1,
                                    .flags = 2,
                                    .eps = RMS_EPS,
                                };
                                try g.addDispatch(self.kernels.gdn_delta, .{ GDN_DV / 16, GDN_NV, 1 }, std.mem.asBytes(&dl), .none);
                            }
                            try self.recordMtpStep(
                                &g,
                                mtp,
                                self.ioAddr(self.io_layout.tok_ids),
                                self.dAddr(self.sl.mtp_hidden_in),
                                1,
                                0,
                                bk,
                                if (draft_next) self.ioAddr(self.io_layout.mtp_draft_toks) else 0,
                                draft_next,
                                pos_addr,
                                pos_addr,
                            );
                            g.compile(self.dev, &self.kmod, false) catch |e| switch (e) {
                                error.UmaBudgetExceeded, error.OutOfMemory => {
                                    g.deinit(self.dev);
                                    return;
                                },
                                else => return e,
                            };
                            self.rollback_graphs[bank][bk][d_idx] = g;
                        }
                    }
                }
            }
        }
    }

    pub fn profileBreakdown(self: *Qwen4Agx) !void {
        if (self.max_ctx < 66) return error.ContextFull;
        const timeGraph = struct {
            fn run(dev: *agx_dev.AgxDevice, g: *replay.AgxReplayGraph, iters: usize) !f64 {
                _ = try g.submitAndWait(dev, PREFILL_TIMEOUT_NS);
                const t0 = agx_dev.clockMonotonicNs();
                for (0..iters) |_| {
                    _ = try g.submitAndWait(dev, PREFILL_TIMEOUT_NS);
                }
                const dt = agx_dev.clockMonotonicNs() - t0;
                return @as(f64, @floatFromInt(dt)) / @as(f64, @floatFromInt(iters)) / 1e6;
            }
        }.run;

        const seed_toks = [_]u32{ 100, 200, 300, 400 };
        _ = try self.prefillForMtp(&seed_toks);

        std.debug.print("\n=== QWEN4 AGX DECODE BREAKDOWN (S=1 vs S=2 MTP, 40 layers) ===\n", .{});
        inline for (.{ @as(u32, 1), @as(u32, 2) }) |S| {
            var g_hc = replay.AgxReplayGraph.init(self.allocator);
            defer g_hc.deinit(self.dev);
            var g_gdn_in = replay.AgxReplayGraph.init(self.allocator);
            defer g_gdn_in.deinit(self.dev);
            var g_gdn_cd = replay.AgxReplayGraph.init(self.allocator);
            defer g_gdn_cd.deinit(self.dev);
            var g_gdn_out = replay.AgxReplayGraph.init(self.allocator);
            defer g_gdn_out.deinit(self.dev);
            var g_attn_qkv = replay.AgxReplayGraph.init(self.allocator);
            defer g_attn_qkv.deinit(self.dev);
            var g_sdpa0 = replay.AgxReplayGraph.init(self.allocator);
            defer g_sdpa0.deinit(self.dev);
            var g_sdpa50k = replay.AgxReplayGraph.init(self.allocator);
            defer g_sdpa50k.deinit(self.dev);
            var g_moe_sh = replay.AgxReplayGraph.init(self.allocator);
            defer g_moe_sh.deinit(self.dev);
            var g_moe_gu = replay.AgxReplayGraph.init(self.allocator);
            defer g_moe_gu.deinit(self.dev);
            var g_moe_dn = replay.AgxReplayGraph.init(self.allocator);
            defer g_moe_dn.deinit(self.dev);
            var g_head = replay.AgxReplayGraph.init(self.allocator);
            defer g_head.deinit(self.dev);

            for (self.layers) |lw| {
                try self.recordHcMix(&g_hc, lw.attn_hc, self.dAddr(self.sl.hyper), S);
                try self.recordHcMix(&g_hc, lw.mlp_hc, self.dAddr(self.sl.hyper), S);
                if (!lw.is_full_attn) {
                    const gc = self.gdn_caches[lw.gdn_slot];
                    try self.recordQmm8(&g_gdn_in, lw.in_proj_qkv, self.dAddr(self.sl.mixed), self.dAddr(self.sl.gdn_qkv), 0, GDN_CONV_DIM, DIM, S, 0, .none);
                    try self.recordQmm8(&g_gdn_in, lw.in_proj_z, self.dAddr(self.sl.mixed), self.dAddr(self.sl.gdn_z), 0, GDN_VAL_DIM, DIM, S, 0, .none);
                    try self.recordQmm8(&g_gdn_in, lw.in_proj_a, self.dAddr(self.sl.mixed), self.dAddr(self.sl.gdn_a), 0, GDN_NV, DIM, S, 0, .none);
                    try self.recordQmm8(&g_gdn_in, lw.in_proj_b, self.dAddr(self.sl.mixed), self.dAddr(self.sl.gdn_b), 0, GDN_NV, DIM, S, 0, .g13x);

                    const cv = q4_abi.GdnConvArgs{
                        .x_addr = self.dAddr(self.sl.gdn_qkv),
                        .state_addr = self.gdnAddr(gc.conv_off),
                        .w_addr = lw.gdn_conv_w,
                        .out_addr = self.dAddr(self.sl.gdn_qkv_silu),
                        .C = GDN_CONV_DIM,
                        .key_dim = GDN_KEY_DIM,
                        .S = S,
                        .eps = RMS_EPS,
                        .mode = 2,
                    };
                    try g_gdn_cd.addDispatch(self.kernels.gdn_conv, .{ 64, 1, 1 }, std.mem.asBytes(&cv), .g13x);
                    const dl = q4_abi.GdnDeltaArgs{
                        .qkv_addr = self.dAddr(self.sl.gdn_qkv_silu),
                        .a_addr = self.dAddr(self.sl.gdn_a),
                        .b_addr = self.dAddr(self.sl.gdn_b),
                        .A_log_addr = lw.gdn_A_log,
                        .dt_bias_addr = lw.gdn_dt_bias,
                        .state_addr = self.gdnStateAddr(gc, 0),
                        .state_out_addr = self.gdnStateAddr(gc, 0),
                        .y_addr = self.dAddr(self.sl.gdn_y),
                        .z_addr = self.dAddr(self.sl.gdn_z),
                        .norm_w_addr = lw.gdn_norm_w,
                        .norm_out_addr = self.dAddr(self.sl.gdn_norm_out),
                        .sync_addr = self.dAddr(self.sl.gdn_sync),
                        .S = S,
                        .flags = 7,
                        .eps = RMS_EPS,
                    };
                    try g_gdn_cd.addDispatch(self.kernels.gdn_delta, .{ GDN_DV / 16, GDN_NV, 1 }, std.mem.asBytes(&dl), .g13x);
                    try self.recordQmm8(&g_gdn_out, lw.out_proj_gdn, self.dAddr(self.sl.gdn_norm_out), self.dAddr(self.sl.hyper), self.dAddr(self.sl.hc_inject), DIM, GDN_VAL_DIM, S, 4, .g13x);
                } else {
                    const ac = self.attn_caches[lw.attn_slot];
                    const kv_base = self.attn_kv_buf.gpu_va;
                    try self.recordQmm8(&g_attn_qkv, lw.q_proj, self.dAddr(self.sl.mixed), self.dAddr(self.sl.attn_qg), 0, ATTN_QG_DIM, DIM, S, 0, .none);
                    try self.recordQmm8(&g_attn_qkv, lw.k_proj, self.dAddr(self.sl.mixed), self.dAddr(self.sl.attn_k), 0, ATTN_KV_DIM, DIM, S, 0, .none);
                    try self.recordQmm8(&g_attn_qkv, lw.v_proj, self.dAddr(self.sl.mixed), self.dAddr(self.sl.attn_v), 0, ATTN_KV_DIM, DIM, S, 0, .g13x);
                    try self.recordAttnQkRope(&g_attn_qkv, kv_base, ac, self.dAddr(self.sl.attn_qg), self.dAddr(self.sl.attn_k), self.dAddr(self.sl.attn_v), lw.q_norm, lw.k_norm, self.dAddr(self.sl.attn_q), 64, S, 0);
                    try self.recordQmm8(&g_attn_qkv, lw.o_proj, self.dAddr(self.sl.attn_out), self.dAddr(self.sl.hyper), self.dAddr(self.sl.hc_inject), DIM, ATTN_Q_DIM, S, 4, .g13x);

                    try self.recordAttnSdpaOrFlash(&g_sdpa0, kv_base, ac, self.dAddr(self.sl.attn_q), self.dAddr(self.sl.attn_qg), self.dAddr(self.sl.attn_out), 64, S, 0, 0);
                    if (self.max_ctx > 52000) {
                        try self.recordAttnSdpaOrFlash(&g_sdpa50k, kv_base, ac, self.dAddr(self.sl.attn_q), self.dAddr(self.sl.attn_qg), self.dAddr(self.sl.attn_out), 51200, S, splitBucket(51200), 0);
                    }
                }
                const rp = q4_abi.MoeRouterArgs{
                    .x_addr = self.dAddr(self.sl.mixed),
                    .w_addr = lw.router_w,
                    .idx_out_addr = self.dAddr(self.sl.router_logits),
                    .dim = DIM,
                    .num_experts = NUM_EXPERTS,
                    .top_k = TOP_K,
                    .phase = if (S == 2) 2 else 0,
                };
                try g_moe_sh.addDispatch(self.kernels.moe_router, .{ NUM_EXPERTS / 4, if (S == 2) 1 else S, 1 }, std.mem.asBytes(&rp), .none);
                const sh_gu = q4_abi.ShGateUpArgs{
                    .x_addr = self.dAddr(self.sl.mixed),
                    .gw_addr = lw.sh_gate.w,
                    .gs_addr = lw.sh_gate.s,
                    .gb_addr = lw.sh_gate.b,
                    .uw_addr = lw.sh_up.w,
                    .us_addr = lw.sh_up.s,
                    .ub_addr = lw.sh_up.b,
                    .out_addr = self.dAddr(self.sl.sh_mid),
                    .H = SHARED_INTER,
                    .K = DIM,
                };
                if (S == 2) {
                    try g_moe_sh.addDispatch(self.kernels.sh_gate_up_s2, .{ SHARED_INTER / 4, 1, 1 }, std.mem.asBytes(&sh_gu), .none);
                } else {
                    try g_moe_sh.addDispatch(self.kernels.sh_gate_up, .{ SHARED_INTER / 4, 1, 1 }, std.mem.asBytes(&sh_gu), .none);
                }
                try self.recordQmm8(&g_moe_sh, lw.sh_expert_gate, self.dAddr(self.sl.mixed), self.dAddr(self.sl.sh_egate), 0, 1, DIM, S, 0, .g13x);
                const rp1 = q4_abi.MoeRouterArgs{
                    .x_addr = self.dAddr(self.sl.router_logits),
                    .w_addr = 0,
                    .idx_out_addr = self.dAddr(self.sl.top8_idx),
                    .w_out_addr = self.dAddr(self.sl.top8_w),
                    .dim = S,
                    .num_experts = NUM_EXPERTS,
                    .top_k = TOP_K,
                    .phase = 1,
                };
                try g_moe_sh.addDispatch(self.kernels.moe_router, .{ 1, 1, 1 }, std.mem.asBytes(&rp1), .none);
                try self.recordQmm8(&g_moe_sh, lw.sh_down, self.dAddr(self.sl.sh_mid), self.dAddr(self.sl.sh_out), 0, DIM, SHARED_INTER, S, 0, .g13x);

                if (S == 2) {
                    const gu2 = q4_abi.MoeGateUpS2Args{
                        .x_addr = self.dAddr(self.sl.mixed),
                        .gw_addr = lw.exp_gate.w,
                        .gs_addr = lw.exp_gate.s,
                        .gb_addr = lw.exp_gate.b,
                        .uw_addr = lw.exp_up.w,
                        .us_addr = lw.exp_up.s,
                        .ub_addr = lw.exp_up.b,
                        .idx_addr = self.dAddr(self.sl.top8_idx),
                        .out_addr = self.dAddr(self.sl.moe_mid),
                        .H = MOE_INTER,
                        .K = DIM,
                        .top_k = TOP_K,
                        .group_size = 64,
                        .S = 2,
                    };
                    try g_moe_gu.addDispatch(self.kernels.moe_gate_up_s2, .{ MOE_INTER / 4, 16, 1 }, std.mem.asBytes(&gu2), .g13x);
                    const dn1_p = q4_abi.MoeDownFusedArgs{
                        .mid_addr = self.dAddr(self.sl.moe_mid),
                        .w_addr = lw.exp_down.w,
                        .s_addr = lw.exp_down.s,
                        .b_addr = lw.exp_down.b,
                        .idx_addr = self.dAddr(self.sl.top8_idx),
                        .rw_addr = self.dAddr(self.sl.top8_w),
                        .sh_out_addr = self.dAddr(self.sl.sh_out),
                        .sh_egate_addr = self.dAddr(self.sl.sh_egate),
                        .hc_inject_addr = self.dAddr(self.sl.hc_inject),
                        .hyper_addr = self.dAddr(self.sl.hyper),
                        .M = DIM,
                        .K = MOE_INTER,
                    };
                    try g_moe_dn.addDispatch(self.kernels.moe_down_fused, .{ DIM / 4, 2, 1 }, std.mem.asBytes(&dn1_p), .g13x);
                } else {
                    const gu1 = q4_abi.MoeGateUpArgs{
                        .x_addr = self.dAddr(self.sl.mixed),
                        .gw_addr = lw.exp_gate.w,
                        .gs_addr = lw.exp_gate.s,
                        .gb_addr = lw.exp_gate.b,
                        .uw_addr = lw.exp_up.w,
                        .us_addr = lw.exp_up.s,
                        .ub_addr = lw.exp_up.b,
                        .idx_addr = self.dAddr(self.sl.top8_idx),
                        .out_addr = self.dAddr(self.sl.moe_mid),
                        .H = MOE_INTER,
                        .K = DIM,
                        .top_k = TOP_K,
                        .group_size = 64,
                    };
                    try g_moe_gu.addDispatch(self.kernels.moe_gate_up, .{ MOE_INTER / 4, TOP_K, 1 }, std.mem.asBytes(&gu1), .g13x);
                    const dn1 = q4_abi.MoeDownFusedArgs{
                        .mid_addr = self.dAddr(self.sl.moe_mid),
                        .w_addr = lw.exp_down.w,
                        .s_addr = lw.exp_down.s,
                        .b_addr = lw.exp_down.b,
                        .idx_addr = self.dAddr(self.sl.top8_idx),
                        .rw_addr = self.dAddr(self.sl.top8_w),
                        .sh_out_addr = self.dAddr(self.sl.sh_out),
                        .sh_egate_addr = self.dAddr(self.sl.sh_egate),
                        .hc_inject_addr = self.dAddr(self.sl.hc_inject),
                        .hyper_addr = self.dAddr(self.sl.hyper),
                        .M = DIM,
                        .K = MOE_INTER,
                    };
                    try g_moe_dn.addDispatch(self.kernels.moe_down_fused, .{ DIM / 4, 1, 1 }, std.mem.asBytes(&dn1), .g13x);
                }
            }
            const lm = q4_abi.QmmAffine6Args{
                .x_addr = self.dAddr(self.sl.mixed),
                .w_addr = self.lm_head.w,
                .s_addr = self.lm_head.s,
                .b_addr = self.lm_head.b,
                .y_addr = self.dAddr(self.sl.logits_bf16),
                .M = VOCAB,
                .K = DIM,
                .group_size = self.lm_head.group_size,
                .S = S,
            };
            try g_head.addDispatch(if (S == 2) self.kernels.qmm_affine6_s2 else self.kernels.qmm_affine6, .{ (VOCAB + 3) / 4, 1, 1 }, std.mem.asBytes(&lm), .g13x);

            try g_hc.compile(self.dev, &self.kmod, false);
            try g_gdn_in.compile(self.dev, &self.kmod, false);
            try g_gdn_cd.compile(self.dev, &self.kmod, false);
            try g_gdn_out.compile(self.dev, &self.kmod, false);
            try g_attn_qkv.compile(self.dev, &self.kmod, false);
            try g_sdpa0.compile(self.dev, &self.kmod, false);
            if (self.max_ctx > 52000) try g_sdpa50k.compile(self.dev, &self.kmod, false);
            try g_moe_sh.compile(self.dev, &self.kmod, false);
            try g_moe_gu.compile(self.dev, &self.kmod, false);
            try g_moe_dn.compile(self.dev, &self.kmod, false);
            try g_head.compile(self.dev, &self.kmod, false);

            _ = try g_moe_sh.submitAndWait(self.dev, PREFILL_TIMEOUT_NS);

            const t_hc = try timeGraph(self.dev, &g_hc, 5);
            const t_gdn_in = try timeGraph(self.dev, &g_gdn_in, 5);
            const t_gdn_cd = try timeGraph(self.dev, &g_gdn_cd, 5);
            const t_gdn_out = try timeGraph(self.dev, &g_gdn_out, 5);
            const t_attn_qkv = try timeGraph(self.dev, &g_attn_qkv, 5);
            const t_sdpa0 = try timeGraph(self.dev, &g_sdpa0, 5);
            const t_sdpa50k = if (self.max_ctx > 52000) try timeGraph(self.dev, &g_sdpa50k, 5) else 0.0;
            var t_sdpa50k_sc: f64 = 0.0;
            if (self.max_ctx > 52000) {
                var g_sc = replay.AgxReplayGraph.init(self.allocator);
                defer g_sc.deinit(self.dev);
                const kv_base = self.attn_kv_buf.gpu_va;
                const bk50 = splitBucket(51200);
                const nsp = bucketNumSplits(bk50, S);
                for (self.layers) |lw| {
                    if (!lw.is_full_attn) continue;
                    const ac = self.attn_caches[lw.attn_slot];
                    var sd = q4_abi.AttnSdpaQ8Args{
                        .q_addr = self.dAddr(self.sl.attn_q),
                        .qg_addr = self.dAddr(self.sl.attn_qg),
                        .k_cache_addr = kv_base + ac.k_off,
                        .v_cache_addr = kv_base + ac.v_off,
                        .k_scale_addr = kv_base + ac.ks_off,
                        .v_scale_addr = kv_base + ac.vs_off,
                        .out_addr = self.dAddr(self.sl.attn_out),
                        .split_addr = self.dAddr(self.sl.attn_split),
                        .pos0 = 51200,
                        .max_ctx = self.max_ctx,
                        .scale = 1.0 / @sqrt(@as(f32, ATTN_HD)),
                        .num_splits = nsp,
                        .phase = 1,
                        .s_total = S,
                        .pos_addr = 0,
                    };
                    try g_sc.addDispatch(self.kernels.attn_sdpa_q8, .{ ATTN_NKV, S, nsp }, std.mem.asBytes(&sd), .g13x);
                    sd.phase = 2;
                    try g_sc.addDispatch(self.kernels.attn_sdpa_q8, .{ ATTN_NH, S, 1 }, std.mem.asBytes(&sd), .g13x);
                }
                try g_sc.compile(self.dev, &self.kmod, false);
                t_sdpa50k_sc = try timeGraph(self.dev, &g_sc, 5);

                // Break down 3-pass dec attention at 51K (QK vs SM vs PV0 vs PV1)
                var g_qk = replay.AgxReplayGraph.init(self.allocator);
                defer g_qk.deinit(self.dev);
                var g_sm = replay.AgxReplayGraph.init(self.allocator);
                defer g_sm.deinit(self.dev);
                var g_pv0 = replay.AgxReplayGraph.init(self.allocator);
                defer g_pv0.deinit(self.dev);
                var g_pv1 = replay.AgxReplayGraph.init(self.allocator);
                defer g_pv1.deinit(self.dev);
                const k_stride: u32 = (self.max_ctx + 31) & ~@as(u32, 31);
                const max_tiles: u32 = (self.max_ctx + 127) / 128;
                const sm_splits: u32 = 16;
                const scale: f32 = 1.0 / @sqrt(@as(f32, ATTN_HD));
                for (self.layers) |lw| {
                    if (!lw.is_full_attn) continue;
                    const ac = self.attn_caches[lw.attn_slot];
                    const qkd = q4_abi.AttnQkDecArgs{
                        .q_addr = self.dAddr(self.sl.attn_q),
                        .k_cache_addr = kv_base + ac.k_off,
                        .k_scale_addr = kv_base + ac.ks_off,
                        .scores_addr = self.dAddr(self.sl.attn_scores),
                        .tile_max_addr = self.dAddr(self.sl.attn_o_acc),
                        .pos_addr = 0,
                        .pos0 = 51200,
                        .max_ctx = self.max_ctx,
                        .S = S,
                        .k_stride = k_stride,
                        .max_tiles = max_tiles,
                        .scale = scale,
                    };
                    try g_qk.addDispatch(self.kernels.attn_qk_dec, .{ (51200 + S + 127) / 128, ATTN_NKV, 1 }, std.mem.asBytes(&qkd), .g13x);
                    const smd = q4_abi.AttnSoftmaxDecArgs{
                        .scores_addr = self.dAddr(self.sl.attn_scores),
                        .tile_max_addr = self.dAddr(self.sl.attn_o_acc),
                        .v_scale_addr = kv_base + ac.vs_off,
                        .p_addr = self.dAddr(self.sl.attn_p),
                        .l_part_addr = self.dAddr(self.sl.attn_ml),
                        .pos_addr = 0,
                        .pos0 = 51200,
                        .max_ctx = self.max_ctx,
                        .S = S,
                        .k_stride = k_stride,
                        .max_tiles = max_tiles,
                        .sm_splits = sm_splits,
                    };
                    try g_sm.addDispatch(self.kernels.attn_softmax_dec, .{ S * 8, ATTN_NKV, sm_splits }, std.mem.asBytes(&smd), .g13x);
                    var pvd = q4_abi.AttnPvDecArgs{
                        .p_addr = self.dAddr(self.sl.attn_p),
                        .v_cache_addr = kv_base + ac.v_off,
                        .qg_addr = self.dAddr(self.sl.attn_qg),
                        .l_part_addr = self.dAddr(self.sl.attn_ml),
                        .split_addr = self.dAddr(self.sl.attn_split),
                        .out_addr = self.dAddr(self.sl.attn_out),
                        .pos_addr = 0,
                        .pos0 = 51200,
                        .max_ctx = self.max_ctx,
                        .S = S,
                        .k_stride = k_stride,
                        .num_splits = 72,
                        .sm_splits = sm_splits,
                        .phase = 0,
                    };
                    try g_pv0.addDispatch(self.kernels.attn_pv_dec, .{ 1, ATTN_NKV, 72 }, std.mem.asBytes(&pvd), .g13x);
                    pvd.phase = 1;
                    try g_pv1.addDispatch(self.kernels.attn_pv_dec, .{ ATTN_NH, S, 1 }, std.mem.asBytes(&pvd), .g13x);
                }
                try g_qk.compile(self.dev, &self.kmod, false);
                try g_sm.compile(self.dev, &self.kmod, false);
                try g_pv0.compile(self.dev, &self.kmod, false);
                try g_pv1.compile(self.dev, &self.kmod, false);
                const t_qk = try timeGraph(self.dev, &g_qk, 5);
                const t_sm = try timeGraph(self.dev, &g_sm, 5);
                const t_pv0 = try timeGraph(self.dev, &g_pv0, 5);
                const t_pv1 = try timeGraph(self.dev, &g_pv1, 5);
                std.debug.print("  SDPA@51K S={d} 3-pass split: QK={d:.2} SM={d:.2} PV0={d:.2} PV1={d:.2} (sum={d:.2} ms)\n", .{ S, t_qk, t_sm, t_pv0, t_pv1, t_qk + t_sm + t_pv0 + t_pv1 });
            }
            const t_moe_sh = try timeGraph(self.dev, &g_moe_sh, 5);
            const t_moe_gu = try timeGraph(self.dev, &g_moe_gu, 5);
            const t_moe_dn = try timeGraph(self.dev, &g_moe_dn, 5);
            const t_head = try timeGraph(self.dev, &g_head, 5);
            var t_mtp: f64 = 0.0;
            if (S == 2 and self.mtp != null) {
                var g_mtp = replay.AgxReplayGraph.init(self.allocator);
                defer g_mtp.deinit(self.dev);
                try self.recordMtpStep(&g_mtp, self.mtp.?, self.dAddr(self.sl.mtp_tok_ids), self.dAddr(self.sl.mtp_hidden_in), 2, 64, 0, self.ioAddr(self.io_layout.mtp_draft_toks), true, 0, 0);
                try g_mtp.compile(self.dev, &self.kmod, false);
                t_mtp = try timeGraph(self.dev, &g_mtp, 5);
            }
            const sum = t_hc + t_gdn_in + t_gdn_cd + t_gdn_out + t_attn_qkv + t_sdpa0 + t_moe_sh + t_moe_gu + t_moe_dn + t_head + t_mtp;
            std.debug.print(
                "S={d}: HC={d:.2} GDN_in={d:.2} GDN_cd={d:.2} GDN_out={d:.2} ATTN_qkv={d:.2} SDPA@64={d:.2} SDPA@51K(cm={d:.2}/sc={d:.2}) MOE_sh={d:.2} MOE_gu={d:.2} MOE_dn={d:.2} LM_head={d:.2} MTP={d:.2} | SUM={d:.2} ms\n",
                .{ S, t_hc, t_gdn_in, t_gdn_cd, t_gdn_out, t_attn_qkv, t_sdpa0, t_sdpa50k, t_sdpa50k_sc, t_moe_sh, t_moe_gu, t_moe_dn, t_head, t_mtp, sum },
            );
        }

        std.debug.print("\n=== QWEN4 AGX PREFILL S=512 BREAKDOWN ===\n", .{});
        const S: u32 = MAX_BATCH;
        if (self.ane_rig) |rig| {
            const cg = try self.getOrBuildAneChunkGraphs(0);
            const full_dense = (rig.mode == .full_dense);
            const sc_base = self.scratch_buf.hostSlice().?.ptr;
            const mixed_ptr: [*]const u16 = @ptrCast(@alignCast(sc_base + @as(usize, @intCast(self.sl.mixed))));
            const gdn_qkv_ptr: [*]u16 = @ptrCast(@alignCast(sc_base + @as(usize, @intCast(self.sl.gdn_qkv))));
            const gdn_z_ptr: [*]u16 = @ptrCast(@alignCast(sc_base + @as(usize, @intCast(self.sl.gdn_z))));
            const attn_qg_ptr: [*]u16 = @ptrCast(@alignCast(sc_base + @as(usize, @intCast(self.sl.attn_qg))));
            const sh_out_ptr: [*]u16 = @ptrCast(@alignCast(sc_base + @as(usize, @intCast(self.sl.sh_out))));

            var t_gdn_ms: f64 = 0;
            var t_gdn_pre_ms: f64 = 0;
            var t_gdn_qkv_ms: f64 = 0;
            var t_gdn_core_ms: f64 = 0;
            var t_gdn_post_ms: f64 = 0;
            var t_apre_ms: f64 = 0;
            var t_apost_ms: f64 = 0;
            var t_moe_ms: f64 = 0;
            for (0..NUM_LAYERS) |l| {
                const lw = self.layers[l];
                const lg = &cg.layers[l];
                if (!lw.is_full_attn) {
                    const t0 = agx_dev.clockMonotonicNs();
                    _ = try lg.gdn_trunk_gpu.?.submitAndWait(self.dev, PREFILL_TIMEOUT_NS);
                    const t1 = agx_dev.clockMonotonicNs();
                    if (full_dense) {
                        const tq = try lg.gdn_qkv_lo_gpu.?.submitAsync(self.dev);
                        if (rig.isUsable()) rig.runLinear256Hi8K(false, lw.gdn_slot, mixed_ptr, gdn_qkv_ptr) catch {};
                        _ = try lg.gdn_qkv_lo_gpu.?.wait(self.dev, tq, PREFILL_TIMEOUT_NS);
                        const t2 = agx_dev.clockMonotonicNs();

                        const tc = try lg.gdn_core_gpu.?.submitAsync(self.dev);
                        if (rig.isUsable()) rig.runGdnZ512(lw.gdn_slot, mixed_ptr, gdn_z_ptr) catch {};
                        _ = try lg.gdn_core_gpu.?.wait(self.dev, tc, PREFILL_TIMEOUT_NS);
                        const t3 = agx_dev.clockMonotonicNs();

                        _ = try lg.gdn_post_gpu.?.submitAndWait(self.dev, PREFILL_TIMEOUT_NS);
                        const t4 = agx_dev.clockMonotonicNs();
                        t_gdn_pre_ms += @as(f64, @floatFromInt(t1 - t0)) / 1e6;
                        t_gdn_qkv_ms += @as(f64, @floatFromInt(t2 - t1)) / 1e6;
                        t_gdn_core_ms += @as(f64, @floatFromInt(t3 - t2)) / 1e6;
                        t_gdn_post_ms += @as(f64, @floatFromInt(t4 - t3)) / 1e6;
                        t_gdn_ms += @as(f64, @floatFromInt(t4 - t0)) / 1e6;
                    } else {
                        t_gdn_ms += @as(f64, @floatFromInt(t1 - t0)) / 1e6;
                    }
                } else {
                    const t0 = agx_dev.clockMonotonicNs();
                    _ = try lg.attn_pre_gpu.?.submitAndWait(self.dev, PREFILL_TIMEOUT_NS);
                    if (full_dense) {
                        const tq = try lg.attn_qkv_lo_gpu.?.submitAsync(self.dev);
                        if (rig.isUsable()) rig.runLinear256Hi8K(true, lw.attn_slot, mixed_ptr, attn_qg_ptr) catch {};
                        _ = try lg.attn_qkv_lo_gpu.?.wait(self.dev, tq, PREFILL_TIMEOUT_NS);
                    }
                    const t1 = agx_dev.clockMonotonicNs();
                    _ = try lg.attn_post_gpu.?.submitAndWait(self.dev, PREFILL_TIMEOUT_NS);
                    const t2 = agx_dev.clockMonotonicNs();
                    t_apre_ms += @as(f64, @floatFromInt(t1 - t0)) / 1e6;
                    t_apost_ms += @as(f64, @floatFromInt(t2 - t1)) / 1e6;
                }
                const tm0 = agx_dev.clockMonotonicNs();
                const tm = try lg.moe_routed_gpu.submitAsync(self.dev);
                if (rig.isUsable()) rig.runSharedExpert512(l, mixed_ptr, sh_out_ptr) catch {};
                _ = try lg.moe_routed_gpu.wait(self.dev, tm, PREFILL_TIMEOUT_NS);
                t_moe_ms += @as(f64, @floatFromInt(agx_dev.clockMonotonicNs() - tm0)) / 1e6;
            }
            std.debug.print("Fixed S=512 (40L, ane={s}): GDN_30L={d:.1}ms ATTN_pre_10L={d:.1}ms ATTN_post_10L={d:.1}ms MOE_40L={d:.1}ms | fixed_sum={d:.1}ms ({d:.1} tok/s ceiling)\n", .{
                @tagName(rig.mode),
                t_gdn_ms, t_apre_ms, t_apost_ms, t_moe_ms,
                t_gdn_ms + t_apre_ms + t_apost_ms + t_moe_ms,
                512000.0 / (t_gdn_ms + t_apre_ms + t_apost_ms + t_moe_ms),
            });
            if (full_dense) {
                std.debug.print("  GDN_30L full_dense split: pre(hc)={d:.1}ms qkv50={d:.1}ms core||z={d:.1}ms post(rn+out+hc)={d:.1}ms | ane_usable={} ops={d} nf={d} max={d:.1}\n", .{
                    t_gdn_pre_ms, t_gdn_qkv_ms, t_gdn_core_ms, t_gdn_post_ms,
                    rig.isUsable(), rig.ops_executed, rig.total_non_finite, rig.max_abs_val,
                });
                // Standalone micro-timings of each ANE op & GPU half-graph (5 iterations)
                var a_se: f64 = 0;
                var a_z: f64 = 0;
                var a_qkv: f64 = 0;
                const prev_dis = rig.num_disabled;
                rig.num_disabled = false;
                @memset(self.scratch_buf.hostSlice().?, 0);
                for (0..5) |_| {
                    var t0 = agx_dev.clockMonotonicNs();
                    rig.runSharedExpert512(0, mixed_ptr, sh_out_ptr) catch {};
                    var t1 = agx_dev.clockMonotonicNs();
                    a_se += @as(f64, @floatFromInt(t1 - t0)) / 1e6;

                    t0 = agx_dev.clockMonotonicNs();
                    rig.runGdnZ512(0, mixed_ptr, gdn_z_ptr) catch {};
                    t1 = agx_dev.clockMonotonicNs();
                    a_z += @as(f64, @floatFromInt(t1 - t0)) / 1e6;

                    t0 = agx_dev.clockMonotonicNs();
                    rig.runLinear256Hi8K(false, 0, mixed_ptr, gdn_qkv_ptr) catch {};
                    t1 = agx_dev.clockMonotonicNs();
                    a_qkv += @as(f64, @floatFromInt(t1 - t0)) / 1e6;
                }
                rig.num_disabled = prev_dis;
                const g_qkv_lo = try timeGraph(self.dev, &cg.layers[0].gdn_qkv_lo_gpu.?, 5);
                const g_core = try timeGraph(self.dev, &cg.layers[0].gdn_core_gpu.?, 5);
                const g_post = try timeGraph(self.dev, &cg.layers[0].gdn_post_gpu.?, 5);
                const g_aqkv = try timeGraph(self.dev, &cg.layers[3].attn_qkv_lo_gpu.?, 5);
                const g_apost = try timeGraph(self.dev, &cg.layers[3].attn_post_gpu.?, 5);
                std.debug.print("  Standalone ANE (avg/call): SE512={d:.2}ms GDN_Z512={d:.2}ms LIN_256x8K={d:.2}ms\n", .{
                    a_se / 5.0, a_z / 5.0, a_qkv / 5.0,
                });
                std.debug.print("  Standalone GPU (1L): gdn_qkv_lo={d:.2}ms gdn_core={d:.2}ms gdn_post={d:.2}ms | attn_qkv_lo={d:.2}ms attn_post={d:.2}ms\n", .{
                    g_qkv_lo, g_core, g_post, g_aqkv, g_apost,
                });
                rig.profileSingleDieSubTimings(mixed_ptr, gdn_qkv_ptr);
            }

            // Sub-breakdown of 1 HC (x80 across 40L) and 1 MoE (x40)
            const lw0 = self.layers[0];
            {
                var gh_norm = replay.AgxReplayGraph.init(self.allocator);
                defer gh_norm.deinit(self.dev);
                var gh_down = replay.AgxReplayGraph.init(self.allocator);
                defer gh_down.deinit(self.dev);
                var gh_inj = replay.AgxReplayGraph.init(self.allocator);
                defer gh_inj.deinit(self.dev);
                var gh_up = replay.AgxReplayGraph.init(self.allocator);
                defer gh_up.deinit(self.dev);
                const hn = q4_abi.HcFuseArgs{ .a_addr = self.dAddr(self.sl.hyper), .b_addr = lw0.attn_hc.hc_norm, .c_addr = self.dAddr(self.sl.hc_normed), .dim = DIM, .lowrank = HC_LOWRANK, .eps = RMS_EPS, .mode = 0 };
                try gh_norm.addDispatch(self.kernels.hc_fuse, .{ HC_COUNT, S, 1 }, std.mem.asBytes(&hn), .g13x);
                try self.recordQmm8(&gh_down, lw0.attn_hc.down, self.dAddr(self.sl.hc_normed), self.dAddr(self.sl.hc_down), 0, HC_LOWRANK, HC_DIM, S, 2, .g13x);
                try self.recordQmm8(&gh_inj, lw0.attn_hc.inject, self.dAddr(self.sl.hc_normed), self.dAddr(self.sl.hc_inject), 0, HC_COUNT, HC_DIM, S, 3, .g13x);
                const upg = q4_abi.HcUpGemmArgs{ .down_act_addr = self.dAddr(self.sl.hc_down), .up_w_addr = lw0.attn_hc.up.w, .up_s_addr = lw0.attn_hc.up.s, .up_b_addr = lw0.attn_hc.up.b, .normed_addr = self.dAddr(self.sl.hc_normed), .mixed_addr = self.dAddr(self.sl.mixed), .dim = DIM, .S = S, .eps = RMS_EPS };
                try gh_up.addDispatch(self.kernels.hc_up_gemm, .{ (DIM + 63) / 64, (S + 63) / 64, 1 }, std.mem.asBytes(&upg), .g13x);
                try gh_norm.compile(self.dev, &self.kmod, false);
                try gh_down.compile(self.dev, &self.kmod, false);
                try gh_inj.compile(self.dev, &self.kmod, false);
                try gh_up.compile(self.dev, &self.kmod, false);
                // Warm GPU clock back up to 1.296 GHz after ANE CPU sub-timings!
                _ = try timeGraph(self.dev, &cg.layers[0].moe_routed_gpu, 3);
                std.debug.print("HC sub (x80 across 40L): norm={d:.1}ms down={d:.1}ms inject={d:.1}ms up={d:.1}ms\n", .{
                    (try timeGraph(self.dev, &gh_norm, 5)) * 80.0,
                    (try timeGraph(self.dev, &gh_down, 5)) * 80.0,
                    (try timeGraph(self.dev, &gh_inj, 5)) * 80.0,
                    (try timeGraph(self.dev, &gh_up, 5)) * 80.0,
                });

                var gm_rtr = replay.AgxReplayGraph.init(self.allocator);
                defer gm_rtr.deinit(self.dev);
                var gm_gu = replay.AgxReplayGraph.init(self.allocator);
                defer gm_gu.deinit(self.dev);
                var gm_dn = replay.AgxReplayGraph.init(self.allocator);
                defer gm_dn.deinit(self.dev);
                const max_tiles: u32 = NUM_EXPERTS + (S * TOP_K) / 32;
                const rg = q4_abi.MoeRouterGemmArgs{ .x_addr = self.dAddr(self.sl.mixed), .w_addr = lw0.router_w, .out_addr = self.dAddr(self.sl.router_logits), .dim = DIM, .num_experts = NUM_EXPERTS, .S = S };
                try gm_rtr.addDispatch(self.kernels.moe_router_gemm, .{ NUM_EXPERTS / 32, (S + 63) / 64, 1 }, std.mem.asBytes(&rg), .none);
                try self.recordQmm8(&gm_rtr, lw0.sh_expert_gate, self.dAddr(self.sl.mixed), self.dAddr(self.sl.sh_egate), 0, 1, DIM, S, 0, .g13x);
                const rp1 = q4_abi.MoeRouterArgs{ .x_addr = self.dAddr(self.sl.router_logits), .w_addr = 0, .idx_out_addr = self.dAddr(self.sl.top8_idx), .w_out_addr = self.dAddr(self.sl.top8_w), .dim = S, .num_experts = NUM_EXPERTS, .top_k = TOP_K, .phase = 1 };
                try gm_rtr.addDispatch(self.kernels.moe_router, .{ (S + 3) / 4, 1, 1 }, std.mem.asBytes(&rp1), .g13x);
                const grp = q4_abi.MoeGroupArgs{ .idx_addr = self.dAddr(self.sl.top8_idx), .tile_expert_addr = self.dAddr(self.sl.tile_expert), .tile_count_addr = self.dAddr(self.sl.tile_count), .tile_sk_addr = self.dAddr(self.sl.tile_sk), .num_tiles_addr = self.dAddr(self.sl.num_tiles), .total_pairs = S * TOP_K, .max_tiles = max_tiles };
                try gm_rtr.addDispatch(self.kernels.moe_group, .{ 1, 1, 1 }, std.mem.asBytes(&grp), .g13x);
                const gu = q4_abi.MoeGateUpGemmArgs{ .x_addr = self.dAddr(self.sl.mixed), .gw_addr = lw0.exp_gate.w, .gs_addr = lw0.exp_gate.s, .gb_addr = lw0.exp_gate.b, .uw_addr = lw0.exp_up.w, .us_addr = lw0.exp_up.s, .ub_addr = lw0.exp_up.b, .tile_expert_addr = self.dAddr(self.sl.tile_expert), .tile_count_addr = self.dAddr(self.sl.tile_count), .tile_sk_addr = self.dAddr(self.sl.tile_sk), .num_tiles_addr = self.dAddr(self.sl.num_tiles), .out_addr = self.dAddr(self.sl.moe_mid), .H = MOE_INTER, .K = DIM };
                try gm_gu.addDispatch(self.kernels.moe_gate_up_gemm, .{ MOE_INTER / 64, max_tiles, 1 }, std.mem.asBytes(&gu), .g13x);
                const dn = q4_abi.MoeDownGemmArgs{ .mid_addr = self.dAddr(self.sl.moe_mid), .w_addr = lw0.exp_down.w, .s_addr = lw0.exp_down.s, .b_addr = lw0.exp_down.b, .tile_expert_addr = self.dAddr(self.sl.tile_expert), .tile_count_addr = self.dAddr(self.sl.tile_count), .tile_sk_addr = self.dAddr(self.sl.tile_sk), .num_tiles_addr = self.dAddr(self.sl.num_tiles), .out_addr = self.dAddr(self.sl.moe_down_tmp), .M = DIM, .K = MOE_INTER };
                try gm_dn.addDispatch(self.kernels.moe_down_gemm, .{ DIM / 128, max_tiles, 1 }, std.mem.asBytes(&dn), .g13x);
                try gm_rtr.compile(self.dev, &self.kmod, false);
                try gm_gu.compile(self.dev, &self.kmod, false);
                try gm_dn.compile(self.dev, &self.kmod, false);
                std.debug.print("MoE sub (x40): rtr+egate+grp={d:.1}ms gate_up={d:.1}ms down={d:.1}ms\n", .{
                    (try timeGraph(self.dev, &gm_rtr, 5)) * 40.0,
                    (try timeGraph(self.dev, &gm_gu, 5)) * 40.0,
                    (try timeGraph(self.dev, &gm_dn, 5)) * 40.0,
                });
            }

            // Sub-breakdown of 1 GDN layer x 30 (HC vs in_proj vs conv vs wy_prep vs gdn_chunk vs rmsnorm vs out_proj)!
            const gc0 = self.gdn_caches[lw0.gdn_slot];
            var g1 = replay.AgxReplayGraph.init(self.allocator);
            defer g1.deinit(self.dev);
            var g2 = replay.AgxReplayGraph.init(self.allocator);
            defer g2.deinit(self.dev);
            var g3 = replay.AgxReplayGraph.init(self.allocator);
            defer g3.deinit(self.dev);
            var g4 = replay.AgxReplayGraph.init(self.allocator);
            defer g4.deinit(self.dev);
            var g5 = replay.AgxReplayGraph.init(self.allocator);
            defer g5.deinit(self.dev);
            try self.recordHcMix(&g1, lw0.attn_hc, self.dAddr(self.sl.hyper), S);
            try self.recordHcMix(&g1, lw0.mlp_hc, self.dAddr(self.sl.hyper), S);
            try self.recordQmm8(&g2, lw0.in_proj_qkv, self.dAddr(self.sl.mixed), self.dAddr(self.sl.gdn_qkv), 0, GDN_CONV_DIM, DIM, S, 0, .none);
            try self.recordQmm8(&g2, lw0.in_proj_z, self.dAddr(self.sl.mixed), self.dAddr(self.sl.gdn_z), 0, GDN_VAL_DIM, DIM, S, 0, .none);
            try self.recordQmm8(&g2, lw0.in_proj_a, self.dAddr(self.sl.mixed), self.dAddr(self.sl.gdn_a), 0, GDN_NV, DIM, S, 0, .none);
            try self.recordQmm8(&g2, lw0.in_proj_b, self.dAddr(self.sl.mixed), self.dAddr(self.sl.gdn_b), 0, GDN_NV, DIM, S, 0, .g13x);
            try self.recordQmm8(&g2, lw0.out_proj_gdn, self.dAddr(self.sl.gdn_norm_out), self.dAddr(self.sl.hyper), self.dAddr(self.sl.hc_inject), DIM, GDN_VAL_DIM, S, 4, .g13x);
            const cv3 = q4_abi.GdnConvArgs{ .x_addr = self.dAddr(self.sl.gdn_qkv), .state_addr = self.gdnAddr(gc0.conv_off), .w_addr = lw0.gdn_conv_w, .out_addr = self.dAddr(self.sl.gdn_qkv_silu), .C = GDN_CONV_DIM, .key_dim = GDN_KEY_DIM, .S = S, .eps = RMS_EPS, .mode = 3 };
            try g3.addDispatch(self.kernels.gdn_conv, .{ 64, (S + 7) / 8, 1 }, std.mem.asBytes(&cv3), .g13x);
            const wy = q4_abi.GdnWyPrepArgs{ .qkv_addr = self.dAddr(self.sl.gdn_qkv_silu), .a_addr = self.dAddr(self.sl.gdn_a), .b_addr = self.dAddr(self.sl.gdn_b), .A_log_addr = lw0.gdn_A_log, .dt_bias_addr = lw0.gdn_dt_bias, .wy_addr = self.dAddr(self.sl.gdn_wy), .S = S };
            try g4.addDispatch(self.kernels.gdn_wy_prep, .{ (S + 15) / 16, GDN_NV, 1 }, std.mem.asBytes(&wy), .g13x);
            const ch = q4_abi.GdnChunkArgs{ .qkv_addr = self.dAddr(self.sl.gdn_qkv_silu), .wy_addr = self.dAddr(self.sl.gdn_wy), .state_addr = self.gdnStateAddr(gc0, 0), .state_out_addr = self.gdnStateAddr(gc0, 0), .y_addr = self.dAddr(self.sl.gdn_y), .S = S, .flags = 3 };
            try g5.addDispatch(self.kernels.gdn_chunk, .{ GDN_DV / 16, GDN_NV, 1 }, std.mem.asBytes(&ch), .g13x);
            try g1.compile(self.dev, &self.kmod, false);
            try g2.compile(self.dev, &self.kmod, false);
            try g3.compile(self.dev, &self.kmod, false);
            try g4.compile(self.dev, &self.kmod, false);
            try g5.compile(self.dev, &self.kmod, false);
            std.debug.print("GDN_30L sub (x30): 2xHC={d:.1}ms GEMMs(in+out)={d:.1}ms conv={d:.1}ms wy_prep={d:.1}ms gdn_chunk={d:.1}ms\n", .{
                (try timeGraph(self.dev, &g1, 3)) * 30.0,
                (try timeGraph(self.dev, &g2, 3)) * 30.0,
                (try timeGraph(self.dev, &g3, 3)) * 30.0,
                (try timeGraph(self.dev, &g4, 3)) * 30.0,
                (try timeGraph(self.dev, &g5, 3)) * 30.0,
            });
        }

        const kv_base = self.attn_kv_buf.gpu_va;
        const ac = self.attn_caches[0];
        for ([_]u32{ 0, 20480, 51200 }) |p0| {
            if (p0 + S > self.max_ctx) continue;
            const total_keys: u32 = p0 + S;
            const q_rows_total: u32 = S * 8;
            const scale: f32 = 1.0 / @sqrt(@as(f32, ATTN_HD));

            var g_qk = replay.AgxReplayGraph.init(self.allocator);
            defer g_qk.deinit(self.dev);
            var g_sm = replay.AgxReplayGraph.init(self.allocator);
            defer g_sm.deinit(self.dev);
            var g_pv = replay.AgxReplayGraph.init(self.allocator);
            defer g_pv.deinit(self.dev);
            var g_fl = replay.AgxReplayGraph.init(self.allocator);
            defer g_fl.deinit(self.dev);

            const tc0 = agx_dev.clockMonotonicNs();
            var ks: u32 = 0;
            while (ks < total_keys) {
                const kl = @min(ATTN_K_SUPER, total_keys - ks);
                const is_last: u32 = if (ks + kl >= total_keys) 1 else 0;
                const qk = q4_abi.AttnQkGemmArgs{
                    .q_addr = self.dAddr(self.sl.attn_q),
                    .k_cache_addr = kv_base + ac.k_off,
                    .k_scale_addr = kv_base + ac.ks_off,
                    .scores_addr = self.dAddr(self.sl.attn_scores),
                    .pos0 = p0,
                    .max_ctx = self.max_ctx,
                    .S = S,
                    .k_start = ks,
                    .k_len = kl,
                    .k_stride = ATTN_K_SUPER,
                    .scale = scale,
                };
                try g_qk.addDispatch(self.kernels.attn_qk_gemm, .{ (kl + 63) / 64, (q_rows_total + 127) / 128, ATTN_NKV }, std.mem.asBytes(&qk), .g13x);
                const sm = q4_abi.AttnSoftmaxArgs{
                    .scores_addr = self.dAddr(self.sl.attn_scores),
                    .v_scale_addr = kv_base + ac.vs_off,
                    .p_addr = self.dAddr(self.sl.attn_p),
                    .ml_addr = self.dAddr(self.sl.attn_ml),
                    .alpha_addr = self.dAddr(self.sl.attn_alpha),
                    .pos0 = p0,
                    .max_ctx = self.max_ctx,
                    .S = S,
                    .k_start = ks,
                    .k_len = kl,
                    .k_stride = ATTN_K_SUPER,
                };
                try g_sm.addDispatch(self.kernels.attn_softmax, .{ (q_rows_total + 7) / 8, ATTN_NKV, 1 }, std.mem.asBytes(&sm), .g13x);
                const pv = q4_abi.AttnPvGemmArgs{
                    .p_addr = self.dAddr(self.sl.attn_p),
                    .v_cache_addr = kv_base + ac.v_off,
                    .qg_addr = self.dAddr(self.sl.attn_qg),
                    .o_acc_addr = self.dAddr(self.sl.attn_o_acc),
                    .ml_addr = self.dAddr(self.sl.attn_ml),
                    .alpha_addr = self.dAddr(self.sl.attn_alpha),
                    .out_addr = self.dAddr(self.sl.attn_out),
                    .pos0 = p0,
                    .max_ctx = self.max_ctx,
                    .S = S,
                    .k_start = ks,
                    .k_len = kl,
                    .k_stride = ATTN_K_SUPER,
                    .is_last = is_last,
                };
                try g_pv.addDispatch(self.kernels.attn_pv_gemm, .{ ATTN_HD / 64, (q_rows_total + 127) / 128, ATTN_NKV }, std.mem.asBytes(&pv), .g13x);
                ks += kl;
            }
            try g_qk.compile(self.dev, &self.kmod, false);
            try g_sm.compile(self.dev, &self.kmod, false);
            try g_pv.compile(self.dev, &self.kmod, false);
            const t_compile_10l = @as(f64, @floatFromInt(agx_dev.clockMonotonicNs() - tc0)) / 1e6 * 10.0;

            const fl = q4_abi.AttnFlashQ8Args{
                .q_addr = self.dAddr(self.sl.attn_q),
                .qg_addr = self.dAddr(self.sl.attn_qg),
                .k_cache_addr = kv_base + ac.k_off,
                .v_cache_addr = kv_base + ac.v_off,
                .k_scale_addr = kv_base + ac.ks_off,
                .v_scale_addr = kv_base + ac.vs_off,
                .out_addr = self.dAddr(self.sl.attn_out),
                .pos0 = p0,
                .max_ctx = self.max_ctx,
                .scale = scale,
                .S = S,
            };
            try g_fl.addDispatch(self.kernels.attn_flash_q8, .{ ATTN_NH, (S + 15) / 16, 1 }, std.mem.asBytes(&fl), .g13x);
            try g_fl.compile(self.dev, &self.kmod, false);

            const t_qk_10l = (try timeGraph(self.dev, &g_qk, 2)) * 10.0;
            const t_sm_10l = (try timeGraph(self.dev, &g_sm, 2)) * 10.0;
            const t_pv_10l = (try timeGraph(self.dev, &g_pv, 2)) * 10.0;
            const t_fl_10l = (try timeGraph(self.dev, &g_fl, 2)) * 10.0;
            std.debug.print("Attn 10L @ pos0={d}: QK={d:.1}ms SM={d:.1}ms PV={d:.1}ms (SUM={d:.1}ms) compile_10L={d:.1}ms | old_FLASH_Q8={d:.1}ms\n", .{
                p0, t_qk_10l, t_sm_10l, t_pv_10l, t_qk_10l + t_sm_10l + t_pv_10l, t_compile_10l, t_fl_10l,
            });
        }
    }
};
