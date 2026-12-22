//! Bare-Metal AMD RDNA 4 (`gfx1200`) Qwen4-35B-A3B Weight Store, Tiered Hot Pool & Scratch Layouts.

const std = @import("std");
const kfd = @import("../../hal/amd/kfd.zig");
const capabilities = @import("../../hal/capabilities.zig");
const kabi = @import("../../kernels/abi.zig");
const safetensors = @import("../../safetensors.zig");
const weights_mod = @import("../../weights.zig");
const tako_cache = @import("../../pack/tako_cache.zig");
const q4c = @import("../qwen4_common.zig");

pub const DIM: u32 = q4c.DIM;
pub const HC_COUNT: u32 = q4c.HC_COUNT;
pub const HC_DIM: u32 = q4c.HC_DIM;
pub const HC_LOWRANK: u32 = q4c.HC_LOWRANK;
pub const NUM_LAYERS: usize = q4c.NUM_LAYERS;

pub const GDN_NK: u32 = q4c.GDN_NK;
pub const GDN_NV: u32 = q4c.GDN_NV;
pub const GDN_DK: u32 = q4c.GDN_DK;
pub const GDN_DV: u32 = q4c.GDN_DV;
pub const GDN_KEY_DIM: u32 = q4c.GDN_KEY_DIM;
pub const GDN_VAL_DIM: u32 = q4c.GDN_VAL_DIM;
pub const GDN_CONV_DIM: u32 = q4c.GDN_CONV_DIM;

pub const ATTN_NH: u32 = q4c.ATTN_NH;
pub const ATTN_NKV: u32 = q4c.ATTN_NKV;
pub const ATTN_HD: u32 = q4c.ATTN_HD;
pub const ATTN_Q_DIM: u32 = q4c.ATTN_Q_DIM;
pub const ATTN_QG_DIM: u32 = q4c.ATTN_QG_DIM;
pub const ATTN_KV_DIM: u32 = q4c.ATTN_KV_DIM;

pub const NUM_EXPERTS: u32 = q4c.NUM_EXPERTS;
pub const TOP_K: u32 = q4c.TOP_K;
pub const MOE_INTER: u32 = q4c.MOE_INTER;
pub const SHARED_INTER: u32 = q4c.SHARED_INTER;
pub const VOCAB: u32 = q4c.VOCAB;
pub const EOS_TOKEN_ID: u32 = q4c.EOS_TOKEN_ID;
pub const RMS_EPS: f32 = q4c.RMS_EPS;
pub const ROPE_THETA: f32 = q4c.ROPE_THETA;
pub const MAX_SPLIT_SLOTS: u32 = 128;
pub const MAX_BATCH: u32 = q4c.MAX_BATCH;
pub const MAX_MOE_TILES: u32 = NUM_EXPERTS + (MAX_BATCH * TOP_K) / 32;
pub const MAX_CANDS: u32 = q4c.MAX_CANDS;
pub const MAX_SUPPORTED_CTX: u32 = 131_072;

pub const EXP_W_BYTES: u64 = 512 * 1024;
pub const EXP_SB_BYTES: u64 = 32 * 1024;
pub const EXP_ONE_PROJ_BYTES: u64 = EXP_W_BYTES + 2 * EXP_SB_BYTES;
pub const EXP_TOTAL_BYTES: u64 = 3 * EXP_ONE_PROJ_BYTES;

pub const QuantLinear = q4c.QuantLinear;
pub const HcWeights = q4c.HcWeights;
pub const PleWeights = q4c.PleWeights;
pub const PleMmapTable = q4c.PleMmapTable;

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
    expert_table_va: u64 = 0,
    expert_table_host: ?[*]kabi.AmdExpertTierEntry = null,
    orig_expert_table: ?[]kabi.AmdExpertTierEntry = null,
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

pub const VerifyDraftResult = q4c.VerifyDraftResult;

pub const AmdTensorInfo = struct {
    addr: u64,
    bytes: u64,
    dtype: []const u8,
    shape: [4]u64,
    ndim: u8,
    slab_idx: u16 = 0,
    slab_off: u64 = 0,
    is_vram: bool = false,
    folded_one: bool = false,
};

const shouldFoldOne = q4c.shouldFoldOne;

fn shouldKeepHostOnly(name: []const u8) bool {
    // PLE metadata stays in host GTT; embed_tokens only reads 1 row (2 KiB) per token so keeping
    // its ~515 MiB out of VRAM frees room for ~305 additional hot MoE experts!
    return std.mem.indexOf(u8, name, ".ple.ple_embedding.") != null or
        std.mem.indexOf(u8, name, ".embed_tokens.") != null;
}

fn isSwitchMlpTensor(name: []const u8) bool {
    return std.mem.indexOf(u8, name, ".mlp.switch_mlp.") != null;
}

fn copyWithOptionalFold(dst: [*]u8, src: []const u8, fold_one: bool) !void {
    if (!fold_one) {
        @memcpy(dst[0..src.len], src);
        return;
    }
    if ((src.len & 1) != 0) return error.InvalidBf16Length;
    const dst_u16: [*]u16 = @ptrCast(@alignCast(dst));
    var i: usize = 0;
    while (i < src.len) : (i += 2) {
        const raw = std.mem.readInt(u16, src[i..][0..2], .little);
        dst_u16[i >> 1] = weights_mod.f32ToBf16(weights_mod.bf16ToF32(raw) + 1.0);
    }
}

pub const MAX_TIER_LAYERS: usize = NUM_LAYERS + 1;

pub const AmdHotSlot = struct {
    gpu_va: u64 = 0,
    host_ptr: ?[*]u8 = null,
    owner_expert: u16 = 0xFFFF,
};

pub const AmdHotPool = struct {
    enabled: bool = false,
    num_layers: usize = 0,
    slots: []AmdHotSlot = &.{},
    layer_slot_start: [MAX_TIER_LAYERS]u32 = [_]u32{0} ** MAX_TIER_LAYERS,
    layer_slot_count: [MAX_TIER_LAYERS]u32 = [_]u32{0} ** MAX_TIER_LAYERS,
    gtt_va: [MAX_TIER_LAYERS][NUM_EXPERTS]u64 = .{[_]u64{0} ** NUM_EXPERTS} ** MAX_TIER_LAYERS,
    gtt_host: [MAX_TIER_LAYERS][NUM_EXPERTS]?[*]const u8 = .{[_]?[*]const u8{null} ** NUM_EXPERTS} ** MAX_TIER_LAYERS,
    expert_slot: [MAX_TIER_LAYERS][NUM_EXPERTS]i32 = .{[_]i32{-1} ** NUM_EXPERTS} ** MAX_TIER_LAYERS,
    scores: [MAX_TIER_LAYERS][NUM_EXPERTS]u32 = .{[_]u32{0} ** NUM_EXPERTS} ** MAX_TIER_LAYERS,
    last_step: [MAX_TIER_LAYERS][NUM_EXPERTS]u32 = .{[_]u32{0} ** NUM_EXPERTS} ** MAX_TIER_LAYERS,
    step_clock: u32 = 0,
    vram_hits: u64 = 0,
    gtt_hits: u64 = 0,
    promotions: u64 = 0,
    prefill_promotions: u64 = 0,
    decode_promo_ns: u64 = 0,
};

pub fn makeExpertTierEntry(va: u64, is_vram: bool) kabi.AmdExpertTierEntry {
    return .{
        .gw = va + tako_cache.EXP_OFF_GW,
        .gs = va + tako_cache.EXP_OFF_GS,
        .gb = va + tako_cache.EXP_OFF_GB,
        .uw = va + tako_cache.EXP_OFF_UW,
        .us = va + tako_cache.EXP_OFF_US,
        .ub = va + tako_cache.EXP_OFF_UB,
        .flags = if (is_vram) 1 else 0,
        .dw = va + tako_cache.EXP_OFF_DW,
        .ds = va + tako_cache.EXP_OFF_DS,
        .db = va + tako_cache.EXP_OFF_DB,
    };
}

/// Tiered ReBAR VRAM + Pinned GTT weight store over `kfd.KfdDevice`.
pub const AmdWeightStore = struct {
    allocator: std.mem.Allocator,
    dev: *kfd.KfdDevice,

    vram_slabs: std.ArrayListUnmanaged(kfd.KfdMem) = .empty,
    vram_pack_slab: ?usize = null,
    vram_cur_off: u64 = 0,
    // Exact multiple of 32 experts (32 * 1,728 KiB = 54 MiB) -> 0 bytes stranded per expert slab!
    vram_slab_size: u64 = 32 * EXP_TOTAL_BYTES,
    vram_budget_bytes: u64 = 0,
    vram_alloc_bytes: u64 = 0,
    vram_bytes: u64 = 0,

    gtt_slabs: std.ArrayListUnmanaged(kfd.KfdMem) = .empty,
    gtt_pack_slab: ?usize = null,
    gtt_cur_off: u64 = 0,
    gtt_slab_size: u64 = 128 * 1024 * 1024,
    gtt_bytes: u64 = 0,

    vram_experts: u32 = 0,
    gtt_experts: u32 = 0,
    hot_pool: AmdHotPool = .{},

    map: std.StringHashMap(AmdTensorInfo),
    owned_keys: std.ArrayListUnmanaged([]u8) = .empty,

    pub fn init(allocator: std.mem.Allocator, dev: *kfd.KfdDevice, vram_budget_bytes: u64) AmdWeightStore {
        return .{
            .allocator = allocator,
            .dev = dev,
            .vram_budget_bytes = vram_budget_bytes,
            .map = std.StringHashMap(AmdTensorInfo).init(allocator),
        };
    }

    pub fn deinitChecked(self: *AmdWeightStore) !void {
        var had_err = false;
        // Retain any slab whose free fails so handles are never dropped on partial teardown!
        var v_keep: usize = 0;
        for (self.vram_slabs.items) |*s| {
            self.dev.freeMemChecked(s) catch {
                self.vram_slabs.items[v_keep] = s.*;
                v_keep += 1;
                had_err = true;
            };
        }
        self.vram_slabs.items.len = v_keep;
        if (v_keep == 0) {
            self.vram_slabs.clearAndFree(self.allocator);
            self.vram_pack_slab = null;
        }

        var g_keep: usize = 0;
        for (self.gtt_slabs.items) |*s| {
            self.dev.freeMemChecked(s) catch {
                self.gtt_slabs.items[g_keep] = s.*;
                g_keep += 1;
                had_err = true;
            };
        }
        self.gtt_slabs.items.len = g_keep;
        if (g_keep == 0) {
            self.gtt_slabs.clearAndFree(self.allocator);
            self.gtt_pack_slab = null;
        }

        for (self.owned_keys.items) |k| self.allocator.free(k);
        self.owned_keys.clearAndFree(self.allocator);
        if (self.hot_pool.slots.len > 0) {
            self.allocator.free(self.hot_pool.slots);
            self.hot_pool.slots = &.{};
            self.hot_pool.enabled = false;
        }
        self.map.deinit();
        self.map = std.StringHashMap(AmdTensorInfo).init(self.allocator);
        if (had_err) return error.WeightStoreTeardownFailed;
    }

    pub fn deinit(self: *AmdWeightStore) void {
        self.deinitChecked() catch {};
    }

    const AllocResult = struct {
        addr: u64,
        host_ptr: [*]u8,
        slab_idx: u16,
        slab_off: u64,
        is_vram: bool,
    };

    fn allocRaw(self: *AmdWeightStore, bytes: u64, prefer_vram: bool) !AllocResult {
        const aligned = (bytes + 255) & ~@as(u64, 255);
        if (prefer_vram and self.dev.node.vram_public and aligned <= self.vram_budget_bytes) {
            if (try self.tryAllocVram(aligned)) |res| return res;
        }
        return try self.allocGtt(aligned);
    }

    fn tryAllocVram(self: *AmdWeightStore, aligned: u64) !?AllocResult {
        if (aligned >= 32 * 1024 * 1024) {
            if (self.vram_alloc_bytes + aligned > self.vram_budget_bytes) return null;
            try self.vram_slabs.ensureUnusedCapacity(self.allocator, 1);
            var slab = self.dev.allocVram(aligned, false, true) catch {
                self.vram_budget_bytes = self.vram_alloc_bytes;
                return null;
            };
            const hp = slab.host_ptr orelse {
                self.dev.freeMem(&slab);
                return null;
            };
            self.vram_slabs.appendAssumeCapacity(slab);
            const sidx = self.vram_slabs.items.len - 1;
            self.vram_alloc_bytes += slab.size;
            self.vram_bytes += aligned;
            return .{ .addr = slab.gpu_va, .host_ptr = hp, .slab_idx = @intCast(sidx), .slab_off = 0, .is_vram = true };
        }

        const need_new = if (self.vram_pack_slab) |idx|
            self.vram_cur_off + aligned > self.vram_slabs.items[idx].size
        else
            true;
        if (need_new) {
            if (self.vram_alloc_bytes + aligned > self.vram_budget_bytes) return null;
            try self.vram_slabs.ensureUnusedCapacity(self.allocator, 1);
            const remaining = self.vram_budget_bytes - self.vram_alloc_bytes;
            const sz = std.mem.alignForward(u64, @max(@min(self.vram_slab_size, remaining), aligned), 4096);
            if (self.vram_alloc_bytes + sz > self.vram_budget_bytes) {
                const tight = std.mem.alignForward(u64, aligned, 4096);
                if (self.vram_alloc_bytes + tight > self.vram_budget_bytes) return null;
                var slab = self.dev.allocVram(tight, false, true) catch {
                    self.vram_budget_bytes = self.vram_alloc_bytes;
                    return null;
                };
                if (slab.host_ptr == null) {
                    self.dev.freeMem(&slab);
                    return null;
                }
                self.vram_slabs.appendAssumeCapacity(slab);
                self.vram_pack_slab = self.vram_slabs.items.len - 1;
                self.vram_cur_off = 0;
                self.vram_alloc_bytes += slab.size;
            } else {
                var slab = self.dev.allocVram(sz, false, true) catch {
                    self.vram_budget_bytes = self.vram_alloc_bytes;
                    return null;
                };
                if (slab.host_ptr == null) {
                    self.dev.freeMem(&slab);
                    return null;
                }
                self.vram_slabs.appendAssumeCapacity(slab);
                self.vram_pack_slab = self.vram_slabs.items.len - 1;
                self.vram_cur_off = 0;
                self.vram_alloc_bytes += slab.size;
            }
        }
        const sidx = self.vram_pack_slab.?;
        const off = self.vram_cur_off;
        self.vram_cur_off += aligned;
        self.vram_bytes += aligned;
        const slab = self.vram_slabs.items[sidx];
        return .{
            .addr = slab.gpu_va + off,
            .host_ptr = slab.host_ptr.? + @as(usize, @intCast(off)),
            .slab_idx = @intCast(sidx),
            .slab_off = off,
            .is_vram = true,
        };
    }

    fn allocGtt(self: *AmdWeightStore, aligned: u64) !AllocResult {
        if (aligned >= 64 * 1024 * 1024) {
            try self.gtt_slabs.ensureUnusedCapacity(self.allocator, 1);
            var slab = try self.dev.allocHostCached(aligned);
            const hp = slab.host_ptr orelse {
                self.dev.freeMem(&slab);
                return error.HostMappingMissing;
            };
            self.gtt_slabs.appendAssumeCapacity(slab);
            const sidx = self.gtt_slabs.items.len - 1;
            self.gtt_bytes += aligned;
            return .{ .addr = slab.gpu_va, .host_ptr = hp, .slab_idx = @intCast(sidx), .slab_off = 0, .is_vram = false };
        }
        const need_new = if (self.gtt_pack_slab) |idx|
            self.gtt_cur_off + aligned > self.gtt_slabs.items[idx].size
        else
            true;
        if (need_new) {
            try self.gtt_slabs.ensureUnusedCapacity(self.allocator, 1);
            const sz = std.mem.alignForward(u64, @max(self.gtt_slab_size, aligned), 4096);
            var slab = try self.dev.allocHostCached(sz);
            if (slab.host_ptr == null) {
                self.dev.freeMem(&slab);
                return error.HostMappingMissing;
            }
            self.gtt_slabs.appendAssumeCapacity(slab);
            self.gtt_pack_slab = self.gtt_slabs.items.len - 1;
            self.gtt_cur_off = 0;
        }
        const sidx = self.gtt_pack_slab.?;
        const off = self.gtt_cur_off;
        self.gtt_cur_off += aligned;
        self.gtt_bytes += aligned;
        const slab = self.gtt_slabs.items[sidx];
        return .{
            .addr = slab.gpu_va + off,
            .host_ptr = slab.host_ptr.? + @as(usize, @intCast(off)),
            .slab_idx = @intCast(sidx),
            .slab_off = off,
            .is_vram = false,
        };
    }

    pub fn require(self: *const AmdWeightStore, name: []const u8) !AmdTensorInfo {
        return self.map.get(name) orelse {
            std.debug.print("Missing AMD tensor: {s}\n", .{name});
            return error.MissingTensor;
        };
    }

    pub fn requireFmt(self: *const AmdWeightStore, comptime fmt: []const u8, args: anytype) !AmdTensorInfo {
        var buf: [256]u8 = undefined;
        const name = try std.fmt.bufPrint(&buf, fmt, args);
        return self.require(name);
    }

    pub fn hostSlice(self: *const AmdWeightStore, t: AmdTensorInfo) ![]const u8 {
        const slab = if (t.is_vram) self.vram_slabs.items[t.slab_idx] else self.gtt_slabs.items[t.slab_idx];
        const base = slab.host_ptr orelse return error.HostMappingMissing;
        const off: usize = @intCast(t.slab_off);
        const len: usize = @intCast(t.bytes);
        return base[off .. off + len];
    }

    fn tensorWanted(name: []const u8, active_layers: []const usize, need_ple: bool, load_mtp: bool) bool {
        if (std.mem.startsWith(u8, name, "visual.") or
            std.mem.startsWith(u8, name, "vision_tower.") or
            std.mem.startsWith(u8, name, "model.visual."))
        {
            return false;
        }
        if (std.mem.startsWith(u8, name, "mtp.") or
            std.mem.startsWith(u8, name, "model.mtp.") or
            std.mem.startsWith(u8, name, "language_model.mtp."))
        {
            return load_mtp and std.mem.startsWith(u8, name, "mtp.");
        }
        if (std.mem.indexOf(u8, name, ".ngram_embedding.shards.") != null) return false;
        if (!need_ple and std.mem.indexOf(u8, name, ".ple.") != null) return false;

        const layer_prefix = "language_model.model.layers.";
        if (std.mem.startsWith(u8, name, layer_prefix)) {
            const rest = name[layer_prefix.len..];
            const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return false;
            const lidx = std.fmt.parseInt(usize, rest[0..dot], 10) catch return false;
            for (active_layers) |al| {
                if (al == lidx) return true;
            }
            return false;
        }
        return true;
    }

    /// Two-pass tiered loader:
    ///   Pass 1: Load all dense weights (prioritizing ReBAR VRAM for non-giant dense tensors).
    ///   Pass 2: Load MoE switch_mlp weights per-expert into ReBAR VRAM (hot) or GTT (cold),
    ///           populating `[NUM_EXPERTS]AmdExpertTierEntry` GPU pointer tables!
    fn allocCoherentTable(self: *AmdWeightStore, bytes: u64) !struct { addr: u64, host_ptr: [*]u8 } {
        const aligned = std.mem.alignForward(u64, bytes, 4096);
        // Prefer ReBAR VRAM so GPU kernels read expert pointer tables from L2/VRAM (274 GB/s)
        // instead of uncached PCIe GTT! CPU writes become GPU-visible via sfence + AQL SYSTEM fence.
        if (self.dev.node.vram_public and aligned <= self.vram_budget_bytes) {
            if (try self.tryAllocVram(aligned)) |vres| {
                return .{ .addr = vres.addr, .host_ptr = vres.host_ptr };
            }
        }
        var mem = try self.dev.allocHostCoherent(aligned);
        errdefer self.dev.freeMem(&mem);
        const hp = mem.host_ptr orelse return error.HostMappingMissing;
        try self.gtt_slabs.append(self.allocator, mem);
        self.gtt_bytes += aligned;
        return .{ .addr = mem.gpu_va, .host_ptr = hp };
    }

    /// Carve remaining VRAM budget into a fixed preallocated ReBAR hot-slot pool partitioned
    /// evenly across ALL loaded layers (trunk + MTP) with zero post-init BO alloc/free!
    fn initHotPoolBalanced(
        self: *AmdWeightStore,
        num_layers: usize,
        expert_tables_host: []?[*]kabi.AmdExpertTierEntry,
        mtp_table_host: ?[*]kabi.AmdExpertTierEntry,
    ) !void {
        if (!self.dev.node.vram_public or num_layers == 0 or num_layers > MAX_TIER_LAYERS) return;
        const rem_vram = self.vram_budget_bytes -| self.vram_alloc_bytes;
        const max_total: u64 = @as(u64, num_layers) * NUM_EXPERTS;
        const affordable: u32 = @intCast(@min(max_total, rem_vram / EXP_TOTAL_BYTES));
        if (affordable == 0) return;

        self.hot_pool.slots = try self.allocator.alloc(AmdHotSlot, affordable);
        @memset(self.hot_pool.slots, AmdHotSlot{});
        errdefer {
            self.allocator.free(self.hot_pool.slots);
            self.hot_pool.slots = &.{};
        }

        const SLAB_EXPERTS: u32 = 32; // 54 MiB exact -> 0 stranded bytes
        var rem = affordable;
        var s_idx: usize = 0;
        while (rem > 0) {
            const take: u32 = @min(rem, SLAB_EXPERTS);
            const slab_bytes = @as(u64, take) * EXP_TOTAL_BYTES;
            try self.vram_slabs.ensureUnusedCapacity(self.allocator, 1);
            var slab = self.dev.allocVram(slab_bytes, false, true) catch break;
            const hp = slab.host_ptr orelse {
                self.dev.freeMem(&slab);
                break;
            };
            self.vram_slabs.appendAssumeCapacity(slab);
            self.vram_alloc_bytes += slab.size;
            self.vram_bytes += slab_bytes;
            for (0..take) |k| {
                const off: usize = k * @as(usize, @intCast(EXP_TOTAL_BYTES));
                self.hot_pool.slots[s_idx] = .{
                    .gpu_va = slab.gpu_va + @as(u64, off),
                    .host_ptr = hp + off,
                    .owner_expert = 0xFFFF,
                };
                s_idx += 1;
            }
            rem -= take;
        }
        if (s_idx == 0) {
            self.allocator.free(self.hot_pool.slots);
            self.hot_pool.slots = &.{};
            return;
        }
        if (s_idx < affordable) {
            self.hot_pool.slots = try self.allocator.realloc(self.hot_pool.slots, s_idx);
        }

        const total_slots: u32 = @intCast(self.hot_pool.slots.len);
        const base_per_layer: u32 = total_slots / @as(u32, @intCast(num_layers));
        const extra: u32 = total_slots % @as(u32, @intCast(num_layers));
        var cursor: u32 = 0;
        for (0..num_layers) |l| {
            const cnt: u32 = @min(@as(u32, NUM_EXPERTS), base_per_layer + (if (l < extra) @as(u32, 1) else 0));
            self.hot_pool.layer_slot_start[l] = cursor;
            self.hot_pool.layer_slot_count[l] = cnt;
            cursor += cnt;

            const tbl_opt = if (l < expert_tables_host.len) expert_tables_host[l] else mtp_table_host;
            const tbl = tbl_opt orelse continue;
            for (0..cnt) |k| {
                const eid: u32 = @intCast(k);
                const slot_idx = self.hot_pool.layer_slot_start[l] + @as(u32, @intCast(k));
                const sl = &self.hot_pool.slots[slot_idx];
                const src = self.hot_pool.gtt_host[l][eid] orelse continue;
                @memcpy(sl.host_ptr.?[0..EXP_TOTAL_BYTES], src[0..EXP_TOTAL_BYTES]);
                sl.owner_expert = @intCast(eid);
                self.hot_pool.expert_slot[l][eid] = @intCast(slot_idx);
                tbl[eid] = makeExpertTierEntry(sl.gpu_va, true);
                self.vram_experts += 1;
                self.gtt_experts -|= 1;
            }
        }
        self.hot_pool.num_layers = num_layers;
        self.hot_pool.enabled = true;
    }

    /// Fast zero-scatter loader from a pre-packed `.tako` v1 binary cache!
    /// Verifies header CRC32, directory SHA-256, and `model_dir` source fingerprint;
    /// preserves `t.folded_one` verbatim (zero double norm-folding!) and copies each
    /// contiguous `1.6875 MiB` expert block in one single memcpy!
    pub fn loadModelFromCache(
        self: *AmdWeightStore,
        model_dir: []const u8,
        cache_path: []const u8,
        active_layers: []const usize,
        need_ple: bool,
        load_mtp: bool,
        expert_tables_va: []u64,
        expert_tables_host: []?[*]kabi.AmdExpertTierEntry,
        mtp_table_va: *u64,
        mtp_table_host: *?[*]kabi.AmdExpertTierEntry,
    ) !void {
        const expected_fp = try tako_cache.computeSourceFingerprint(self.allocator, model_dir);
        var cache = try tako_cache.TakoCache.open(self.allocator, cache_path, expected_fp);
        defer cache.deinit();

        // Pass 1: Dense tensors (already +1.0 folded where tagged `folded_one` — never double-fold!)
        // Match `loadModelTiered` VRAM priority: small/medium layer weights (< 64 MiB) first,
        // giant lm_head/embed (>= 64 MiB) second so tight VRAM budgets keep layer weights hot.
        for (0..2) |size_pass| {
            for (cache.tensors) |t| {
                if (!tensorWanted(t.name, active_layers, need_ple, load_mtp)) continue;
                if (isSwitchMlpTensor(t.name)) continue;
                const is_big = t.data_bytes >= 64 * 1024 * 1024;
                if ((size_pass == 0) == is_big) continue;
                const raw = cache.tensorBytes(t);
                if (cache.hasPayloadCrcs()) {
                    if (tako_cache.FastCrc32.hash(raw) != t.data_crc32) return error.CorruptTensorPayload;
                }
                const want_vram = !t.host_only and !shouldKeepHostOnly(t.name);
                const alloc_res = try self.allocRaw(raw.len, want_vram);
                const need_fold = shouldFoldOne(t.name) and std.mem.eql(u8, t.dtype, "BF16") and !t.folded_one;
                try copyWithOptionalFold(alloc_res.host_ptr, raw, need_fold);

                // Reserve both containers BEFORE duplicating the key so OOM can never double-free!
                try self.owned_keys.ensureUnusedCapacity(self.allocator, 1);
                try self.map.ensureUnusedCapacity(1);
                const key_owned = try self.allocator.dupe(u8, t.name);
                self.owned_keys.appendAssumeCapacity(key_owned);
                self.map.putAssumeCapacity(key_owned, .{
                    .addr = alloc_res.addr,
                    .bytes = t.data_bytes,
                    .dtype = t.dtype,
                    .shape = t.shape,
                    .ndim = t.ndim,
                    .slab_idx = alloc_res.slab_idx,
                    .slab_off = alloc_res.slab_off,
                    .is_vram = alloc_res.is_vram,
                    .folded_one = t.folded_one or need_fold,
                });
            }
        }

        // Pass 2: Contiguous 1.6875 MiB routed-expert blocks!
        // If all active experts fit in VRAM, place them directly in VRAM; otherwise back ALL experts
        // in immutable GTT and carve remaining VRAM into a balanced fixed hot-slot pool across ALL layers!
        const total_exp_layers = active_layers.len + (if (load_mtp) @as(usize, 1) else 0);
        const rem_vram = self.vram_budget_bytes -| self.vram_alloc_bytes;
        const all_fit_vram = self.dev.node.vram_public and
            (@as(u64, total_exp_layers) * NUM_EXPERTS * EXP_TOTAL_BYTES + @as(u64, total_exp_layers) * 32768 <= rem_vram);

        const loadLayerExperts = struct {
            fn run(
                store: *AmdWeightStore,
                c: *const tako_cache.TakoCache,
                layer_id: u32,
                tier_slot: usize,
                direct_vram: bool,
                tbl_va_out: *u64,
                tbl_host_out: *?[*]kabi.AmdExpertTierEntry,
            ) !void {
                const el = c.findExpertLayer(layer_id) orelse return error.MissingCachedExpertLayer;
                const tbl_bytes: u64 = @as(u64, NUM_EXPERTS) * @sizeOf(kabi.AmdExpertTierEntry);
                const tbl_alloc = try store.allocCoherentTable(tbl_bytes);
                const tbl_ptr: [*]kabi.AmdExpertTierEntry = @ptrCast(@alignCast(tbl_alloc.host_ptr));
                @memset(tbl_ptr[0..NUM_EXPERTS], kabi.AmdExpertTierEntry{});
                tbl_va_out.* = tbl_alloc.addr;
                tbl_host_out.* = tbl_ptr;

                const check_crc = c.hasPayloadCrcs();
                var crc = tako_cache.FastCrc32.init();
                for (0..NUM_EXPERTS) |e| {
                    const src = try c.expertBytes(el, @intCast(e));
                    if (check_crc) crc.update(src);
                    const e_alloc = try store.allocRaw(EXP_TOTAL_BYTES, direct_vram);
                    @memcpy(e_alloc.host_ptr[0..EXP_TOTAL_BYTES], src);
                    const va = e_alloc.addr;
                    tbl_ptr[e] = makeExpertTierEntry(va, e_alloc.is_vram);
                    if (!direct_vram and tier_slot < MAX_TIER_LAYERS) {
                        store.hot_pool.gtt_va[tier_slot][e] = va;
                        store.hot_pool.gtt_host[tier_slot][e] = e_alloc.host_ptr;
                    }
                    if (e_alloc.is_vram) store.vram_experts += 1 else store.gtt_experts += 1;
                }
                if (check_crc and crc.final() != el.layer_crc32) return error.CorruptExpertPayload;
            }
        }.run;

        for (active_layers, 0..) |lidx, slot| {
            try loadLayerExperts(self, &cache, @intCast(lidx), slot, all_fit_vram, &expert_tables_va[slot], &expert_tables_host[slot]);
        }
        if (load_mtp) {
            try loadLayerExperts(self, &cache, tako_cache.MTP_LAYER_ID, active_layers.len, all_fit_vram, mtp_table_va, mtp_table_host);
        }
        if (!all_fit_vram) {
            try self.initHotPoolBalanced(total_exp_layers, expert_tables_host, mtp_table_host.*);
        }
        capabilities.cpuStoreFence();
    }

    pub fn loadModelTiered(
        self: *AmdWeightStore,
        model_dir: []const u8,
        active_layers: []const usize,
        need_ple: bool,
        load_mtp: bool,
        expert_tables_va: []u64,
        expert_tables_host: []?[*]kabi.AmdExpertTierEntry,
        mtp_table_va: *u64,
        mtp_table_host: *?[*]kabi.AmdExpertTierEntry,
    ) !void {
        const idx_path = try std.fmt.allocPrint(self.allocator, "{s}/model.safetensors.index.json", .{model_dir});
        defer self.allocator.free(idx_path);
        const idx_bytes = try weights_mod.readAllFileLinux(self.allocator, idx_path);
        defer self.allocator.free(idx_bytes);

        const parsed = try std.json.parseFromSlice(std.json.Value, self.allocator, idx_bytes, .{});
        defer parsed.deinit();
        const root_obj = switch (parsed.value) {
            .object => |o| o,
            else => return error.InvalidModelIndex,
        };
        const wmap = switch (root_obj.get("weight_map") orelse return error.InvalidModelIndex) {
            .object => |o| o,
            else => return error.InvalidModelIndex,
        };

        // Collect only the unique shard files that contain at least one wanted tensor
        var shard_set = std.StringHashMap(void).init(self.allocator);
        defer shard_set.deinit();
        var shard_list: std.ArrayListUnmanaged([]const u8) = .empty;
        defer shard_list.deinit(self.allocator);

        var it = wmap.iterator();
        while (it.next()) |e| {
            if (!tensorWanted(e.key_ptr.*, active_layers, need_ple, load_mtp)) continue;
            const sname = switch (e.value_ptr.*) {
                .string => |s| s,
                else => continue,
            };
            const gop = try shard_set.getOrPut(sname);
            if (!gop.found_existing) try shard_list.append(self.allocator, sname);
        }

        // Open needed shards (kept mapped only during loading)
        var open_shards: std.ArrayListUnmanaged(safetensors.SafetensorsFile) = .empty;
        defer {
            for (open_shards.items) |*sf| sf.deinit();
            open_shards.deinit(self.allocator);
        }
        var shard_by_name = std.StringHashMap(usize).init(self.allocator);
        defer shard_by_name.deinit();

        try open_shards.ensureTotalCapacity(self.allocator, shard_list.items.len);
        try shard_by_name.ensureTotalCapacity(@intCast(shard_list.items.len));
        for (shard_list.items) |sname| {
            const full_path = try std.fmt.allocPrint(self.allocator, "{s}/{s}", .{ model_dir, sname });
            defer self.allocator.free(full_path);
            var sf = try safetensors.SafetensorsFile.open(self.allocator, full_path);
            errdefer sf.deinit();
            const idx = open_shards.items.len;
            open_shards.appendAssumeCapacity(sf);
            shard_by_name.putAssumeCapacity(sname, idx);
        }

        // PASS 1: Load all dense (non-switch_mlp) tensors first so hot layer weights win VRAM!
        // Put small/medium layer weights (< 64 MiB) before giant embed/lm_head (> 64 MiB)
        // so low-VRAM slice mode still keeps active layer dense weights + hot experts in VRAM.
        for (0..2) |size_pass| {
            for (open_shards.items, 0..) |*sf, s_idx| {
                const cur_fname = shard_list.items[s_idx];
                for (sf.tensors) |info| {
                    const tname = info.name;
                    const mapped_val = wmap.get(tname) orelse continue;
                    const mapped_fname = switch (mapped_val) {
                        .string => |s| s,
                        else => continue,
                    };
                    if (!std.mem.eql(u8, mapped_fname, cur_fname)) continue;
                    if (!tensorWanted(tname, active_layers, need_ple, load_mtp)) continue;
                    if (isSwitchMlpTensor(tname)) continue;
                    const is_giant = info.byteLen() >= 64 * 1024 * 1024;
                    if ((size_pass == 0 and is_giant) or (size_pass == 1 and !is_giant)) continue;
                    if (self.map.contains(tname)) return error.DuplicateTensor;

                    try self.owned_keys.ensureUnusedCapacity(self.allocator, 1);
                    try self.map.ensureUnusedCapacity(1);

                    const raw = sf.tensorBytes(info);
                    const host_only = shouldKeepHostOnly(tname);
                    const fold = shouldFoldOne(tname);
                    const alloc_res = try self.allocRaw(raw.len, !host_only);
                    try copyWithOptionalFold(alloc_res.host_ptr, raw, fold);
                    sf.releaseTensorPages(info);

                    var sh: [4]u64 = .{ 0, 0, 0, 0 };
                    const nd: u8 = @intCast(@min(info.shape.len, 4));
                    for (0..nd) |di| sh[di] = info.shape[di];

                    const kdup = try self.allocator.dupe(u8, tname);
                    self.owned_keys.appendAssumeCapacity(kdup);
                    self.map.putAssumeCapacityNoClobber(kdup, .{
                        .addr = alloc_res.addr,
                        .bytes = raw.len,
                        .dtype = if (std.mem.eql(u8, info.dtype, "BF16")) "BF16" else if (std.mem.eql(u8, info.dtype, "U32")) "U32" else if (std.mem.eql(u8, info.dtype, "I64")) "I64" else "RAW",
                        .shape = sh,
                        .ndim = nd,
                        .slab_idx = alloc_res.slab_idx,
                        .slab_off = alloc_res.slab_off,
                        .is_vram = alloc_res.is_vram,
                        .folded_one = fold,
                    });
                }
            }
        }

        // PASS 2: Allocate per-layer [256]AmdExpertTierEntry tables and load experts into VRAM / GTT!
        const lookupRaw = struct {
            fn find(
                wm: std.json.ObjectMap,
                sbn: *const std.StringHashMap(usize),
                shards: []const safetensors.SafetensorsFile,
                name: []const u8,
                expected_bytes: u64,
            ) ![]const u8 {
                const sv = wm.get(name) orelse return error.MissingTensor;
                const sname = switch (sv) {
                    .string => |s| s,
                    else => return error.MissingTensor,
                };
                const sidx = sbn.get(sname) orelse return error.MissingTensor;
                const sf = &shards[sidx];
                for (sf.tensors) |meta| {
                    if (std.mem.eql(u8, meta.name, name)) {
                        if (meta.byteLen() != expected_bytes) return error.TensorShapeMismatch;
                        return sf.tensorBytes(meta);
                    }
                }
                return error.MissingTensor;
            }
        }.find;

        const total_exp_layers = active_layers.len + (if (load_mtp) @as(usize, 1) else 0);
        const rem_vram = self.vram_budget_bytes -| self.vram_alloc_bytes;
        const all_fit_vram = self.dev.node.vram_public and
            (@as(u64, total_exp_layers) * NUM_EXPERTS * EXP_TOTAL_BYTES + @as(u64, total_exp_layers) * 32768 <= rem_vram);

        const packSwitchMlpLayer = struct {
            fn run(
                store: *AmdWeightStore,
                wm: std.json.ObjectMap,
                sbn: *const std.StringHashMap(usize),
                shards: []const safetensors.SafetensorsFile,
                prefix: []const u8,
                tier_slot: usize,
                direct_vram: bool,
                tbl_va_out: *u64,
                tbl_host_out: *?[*]kabi.AmdExpertTierEntry,
            ) !void {
                const tbl_bytes: u64 = @as(u64, NUM_EXPERTS) * @sizeOf(kabi.AmdExpertTierEntry);
                const tbl_alloc = try store.allocCoherentTable(tbl_bytes);
                const tbl_ptr: [*]kabi.AmdExpertTierEntry = @ptrCast(@alignCast(tbl_alloc.host_ptr));
                @memset(tbl_ptr[0..NUM_EXPERTS], kabi.AmdExpertTierEntry{});
                tbl_va_out.* = tbl_alloc.addr;
                tbl_host_out.* = tbl_ptr;

                var nb: [256]u8 = undefined;
                const gw_all = try lookupRaw(wm, sbn, shards, try std.fmt.bufPrint(&nb, "{s}.mlp.switch_mlp.gate_proj.weight", .{prefix}), @as(u64, NUM_EXPERTS) * EXP_W_BYTES);
                const gs_all = try lookupRaw(wm, sbn, shards, try std.fmt.bufPrint(&nb, "{s}.mlp.switch_mlp.gate_proj.scales", .{prefix}), @as(u64, NUM_EXPERTS) * EXP_SB_BYTES);
                const gb_all = try lookupRaw(wm, sbn, shards, try std.fmt.bufPrint(&nb, "{s}.mlp.switch_mlp.gate_proj.biases", .{prefix}), @as(u64, NUM_EXPERTS) * EXP_SB_BYTES);

                const uw_all = try lookupRaw(wm, sbn, shards, try std.fmt.bufPrint(&nb, "{s}.mlp.switch_mlp.up_proj.weight", .{prefix}), @as(u64, NUM_EXPERTS) * EXP_W_BYTES);
                const us_all = try lookupRaw(wm, sbn, shards, try std.fmt.bufPrint(&nb, "{s}.mlp.switch_mlp.up_proj.scales", .{prefix}), @as(u64, NUM_EXPERTS) * EXP_SB_BYTES);
                const ub_all = try lookupRaw(wm, sbn, shards, try std.fmt.bufPrint(&nb, "{s}.mlp.switch_mlp.up_proj.biases", .{prefix}), @as(u64, NUM_EXPERTS) * EXP_SB_BYTES);

                const dw_all = try lookupRaw(wm, sbn, shards, try std.fmt.bufPrint(&nb, "{s}.mlp.switch_mlp.down_proj.weight", .{prefix}), @as(u64, NUM_EXPERTS) * EXP_W_BYTES);
                const ds_all = try lookupRaw(wm, sbn, shards, try std.fmt.bufPrint(&nb, "{s}.mlp.switch_mlp.down_proj.scales", .{prefix}), @as(u64, NUM_EXPERTS) * EXP_SB_BYTES);
                const db_all = try lookupRaw(wm, sbn, shards, try std.fmt.bufPrint(&nb, "{s}.mlp.switch_mlp.down_proj.biases", .{prefix}), @as(u64, NUM_EXPERTS) * EXP_SB_BYTES);

                for (0..NUM_EXPERTS) |e| {
                    const e_alloc = try store.allocRaw(EXP_TOTAL_BYTES, direct_vram);
                    const hp = e_alloc.host_ptr;
                    const va = e_alloc.addr;

                    const w_off: usize = e * @as(usize, @intCast(EXP_W_BYTES));
                    const sb_off: usize = e * @as(usize, @intCast(EXP_SB_BYTES));

                    var off: usize = 0;
                    @memcpy(hp[off .. off + EXP_W_BYTES], gw_all[w_off .. w_off + EXP_W_BYTES]);
                    off += EXP_W_BYTES;
                    @memcpy(hp[off .. off + EXP_SB_BYTES], gs_all[sb_off .. sb_off + EXP_SB_BYTES]);
                    off += EXP_SB_BYTES;
                    @memcpy(hp[off .. off + EXP_SB_BYTES], gb_all[sb_off .. sb_off + EXP_SB_BYTES]);
                    off += EXP_SB_BYTES;

                    @memcpy(hp[off .. off + EXP_W_BYTES], uw_all[w_off .. w_off + EXP_W_BYTES]);
                    off += EXP_W_BYTES;
                    @memcpy(hp[off .. off + EXP_SB_BYTES], us_all[sb_off .. sb_off + EXP_SB_BYTES]);
                    off += EXP_SB_BYTES;
                    @memcpy(hp[off .. off + EXP_SB_BYTES], ub_all[sb_off .. sb_off + EXP_SB_BYTES]);
                    off += EXP_SB_BYTES;

                    @memcpy(hp[off .. off + EXP_W_BYTES], dw_all[w_off .. w_off + EXP_W_BYTES]);
                    off += EXP_W_BYTES;
                    @memcpy(hp[off .. off + EXP_SB_BYTES], ds_all[sb_off .. sb_off + EXP_SB_BYTES]);
                    off += EXP_SB_BYTES;
                    @memcpy(hp[off .. off + EXP_SB_BYTES], db_all[sb_off .. sb_off + EXP_SB_BYTES]);

                    tbl_ptr[e] = makeExpertTierEntry(va, e_alloc.is_vram);
                    if (!direct_vram and tier_slot < MAX_TIER_LAYERS) {
                        store.hot_pool.gtt_va[tier_slot][e] = va;
                        store.hot_pool.gtt_host[tier_slot][e] = hp;
                    }
                    if (e_alloc.is_vram) {
                        store.vram_experts += 1;
                    } else {
                        store.gtt_experts += 1;
                    }
                }
            }
        }.run;

        for (active_layers, 0..) |lidx, slot| {
            var pbuf: [64]u8 = undefined;
            const pstr = try std.fmt.bufPrint(&pbuf, "language_model.model.layers.{d}", .{lidx});
            try packSwitchMlpLayer(self, wmap, &shard_by_name, open_shards.items, pstr, slot, all_fit_vram, &expert_tables_va[slot], &expert_tables_host[slot]);
        }
        if (load_mtp) {
            try packSwitchMlpLayer(self, wmap, &shard_by_name, open_shards.items, "mtp.layers.0", active_layers.len, all_fit_vram, mtp_table_va, mtp_table_host);
        }
        if (!all_fit_vram) {
            try self.initHotPoolBalanced(total_exp_layers, expert_tables_host, mtp_table_host.*);
        }
        capabilities.cpuStoreFence();
    }
};

pub const AmdQwen4Kernels = struct {
    embed_affine8: kfd.AmdKernel,
    qmm_affine8: kfd.AmdKernel,
    qmm_affine8_s2: kfd.AmdKernel,
    qmm_affine8_wmma: kfd.AmdKernel,
    qmm_affine6: kfd.AmdKernel,
    qmm_affine6_s2: kfd.AmdKernel,
    ple_gate: kfd.AmdKernel,
    ple_conv: kfd.AmdKernel,
    hc_fuse: kfd.AmdKernel,
    gdn_conv: kfd.AmdKernel,
    gdn_delta: kfd.AmdKernel,
    rmsnorm_gated: kfd.AmdKernel,
    attn_qk_rope_q8: kfd.AmdKernel,
    attn_sdpa_q8: kfd.AmdKernel,
    moe_router: kfd.AmdKernel,
    moe_router_wmma: kfd.AmdKernel,
    sh_gate_up: kfd.AmdKernel,
    sh_gate_up_s2: kfd.AmdKernel,
    sh_gate_up_wmma: kfd.AmdKernel,
    moe_gate_up_tier: kfd.AmdKernel,
    moe_down_fused_tier: kfd.AmdKernel,
    moe_group: kfd.AmdKernel,
    moe_gate_up_wmma_tier: kfd.AmdKernel,
    moe_down_wmma_tier: kfd.AmdKernel,
    moe_combine_s: kfd.AmdKernel,
    argmax_fast: kfd.AmdKernel,
    cand_compact: kfd.AmdKernel,
    mtp_prep: kfd.AmdKernel,

    pub fn loadFromCodeObject(dev: *const kfd.KfdDevice, co: *const kfd.LoadedHsaco, hsaco_bytes: []const u8) !AmdQwen4Kernels {
        var k: AmdQwen4Kernels = undefined;
        inline for (std.meta.fields(AmdQwen4Kernels)) |f| {
            @field(k, f.name) = try dev.getKernel(co, hsaco_bytes, "amd_" ++ f.name);
        }
        return k;
    }
};

pub const IoLayout = struct {
    tok_ids: u64,
    step_ctrl: u64,
    ple_emb: u64,
    out_tok: u64,
    out_val: u64,
    mtp_draft_toks: u64,
    cand_delta: u64,
    cand_ids: u64,
    cand_vals: u64,
    layer_top8_idx: u64,
    layer_exp_hist: u64,
    total_size: u64,

    pub fn compute() IoLayout {
        var off: u64 = 0;
        const next = struct {
            fn f(cur: *u64, bytes: u64) u64 {
                const s = cur.*;
                cur.* = (s + bytes + 255) & ~@as(u64, 255);
                return s;
            }
        }.f;
        var l: IoLayout = undefined;
        l.tok_ids = next(&off, @as(u64, MAX_BATCH) * 4);
        l.step_ctrl = next(&off, 256);
        l.ple_emb = next(&off, @as(u64, MAX_BATCH) * DIM * 2);
        l.out_tok = next(&off, 64);
        l.out_val = next(&off, 64);
        l.mtp_draft_toks = next(&off, 64);
        l.cand_delta = next(&off, 64);
        l.cand_ids = next(&off, 2 * MAX_CANDS * 4);
        l.cand_vals = next(&off, 2 * MAX_CANDS * 4);
        l.layer_top8_idx = next(&off, @as(u64, MAX_TIER_LAYERS) * 2 * TOP_K * 4);
        l.layer_exp_hist = next(&off, @as(u64, MAX_TIER_LAYERS) * NUM_EXPERTS * 4);
        l.total_size = std.mem.alignForward(u64, @max(off, 4096), 4096);
        return l;
    }
};

pub const ScratchLayout = struct {
    hyper: u64,
    hc_normed: u64,
    hc_down_act: u64,
    hc_inject: u64,
    mixed: u64,
    block_out: u64,

    ple_emb_vram: u64,
    ple_key: u64,
    ple_val: u64,
    ple_gated: u64,
    ple_conv_in: u64,
    ple_conv_state: u64,
    ple_conv_hist: u64,

    gdn_qkv: u64,
    gdn_qkv_silu: u64,
    gdn_z: u64,
    gdn_a: u64,
    gdn_b: u64,
    gdn_y: u64,
    gdn_norm_out: u64,

    attn_qg: u64,
    attn_q: u64,
    attn_k: u64,
    attn_v: u64,
    attn_out: u64,
    attn_split: u64,

    router_logits: u64,
    top8_idx: u64,
    top8_w: u64,
    moe_mid: u64,
    moe_down_out: u64,
    moe_tile_expert: u64,
    moe_tile_count: u64,
    moe_tile_sk: u64,
    moe_num_tiles: u64,
    sh_mid: u64,
    sh_out: u64,
    sh_egate: u64,

    mtp_prev_tail: u64,
    mtp_hidden_in: u64,
    mtp_tok_ids: u64,
    mtp_logits_bf16: u64,

    logits_bf16: u64,
    argmax_part_val: u64,
    argmax_part_idx: u64,
    cand_cnt: u64,
    total_size: u64,

    pub fn compute() ScratchLayout {
        var off: u64 = 0;
        const next = struct {
            fn f(cur: *u64, bytes: u64) u64 {
                const s = cur.*;
                cur.* = (s + bytes + 255) & ~@as(u64, 255);
                return s;
            }
        }.f;
        var l: ScratchLayout = undefined;
        const B: u64 = MAX_BATCH;
        l.hyper = next(&off, B * HC_DIM * 2);
        l.hc_normed = next(&off, B * HC_DIM * 2);
        l.hc_down_act = next(&off, B * HC_LOWRANK * 2);
        l.hc_inject = next(&off, B * HC_COUNT * 4);
        l.mixed = next(&off, B * DIM * 2);
        l.block_out = next(&off, B * DIM * 2);

        l.ple_emb_vram = next(&off, B * DIM * 2);
        l.ple_key = next(&off, B * HC_DIM * 2);
        l.ple_val = next(&off, B * DIM * 2);
        l.ple_gated = next(&off, B * HC_DIM * 2);
        l.ple_conv_in = next(&off, B * HC_DIM * 2);
        l.ple_conv_state = next(&off, 9 * HC_DIM * 2);
        l.ple_conv_hist = next(&off, 11 * HC_DIM * 2);

        l.gdn_qkv = next(&off, B * GDN_CONV_DIM * 2);
        l.gdn_qkv_silu = next(&off, B * GDN_CONV_DIM * 2);
        l.gdn_z = next(&off, B * GDN_VAL_DIM * 2);
        l.gdn_a = next(&off, B * GDN_NV * 2);
        l.gdn_b = next(&off, B * GDN_NV * 2);
        l.gdn_y = next(&off, B * GDN_VAL_DIM * 2);
        l.gdn_norm_out = next(&off, B * GDN_VAL_DIM * 2);

        l.attn_qg = next(&off, B * ATTN_QG_DIM * 2);
        l.attn_q = next(&off, B * ATTN_Q_DIM * 2);
        l.attn_k = next(&off, B * ATTN_KV_DIM * 2);
        l.attn_v = next(&off, B * ATTN_KV_DIM * 2);
        l.attn_out = next(&off, B * ATTN_Q_DIM * 2);
        l.attn_split = next(&off, @as(u64, MAX_SPLIT_SLOTS) * ATTN_NH * 260 * 4);

        l.router_logits = next(&off, B * NUM_EXPERTS * 4);
        l.top8_idx = next(&off, B * TOP_K * 4);
        l.top8_w = next(&off, B * TOP_K * 4);
        l.moe_mid = next(&off, B * TOP_K * MOE_INTER * 2);
        l.moe_down_out = next(&off, B * TOP_K * DIM * 2);
        l.moe_tile_expert = next(&off, @as(u64, MAX_MOE_TILES) * 4);
        l.moe_tile_count = next(&off, @as(u64, MAX_MOE_TILES) * 4);
        l.moe_tile_sk = next(&off, @as(u64, MAX_MOE_TILES) * 32 * 4);
        l.moe_num_tiles = next(&off, 64);
        l.sh_mid = next(&off, B * SHARED_INTER * 2);
        l.sh_out = next(&off, B * DIM * 2);
        l.sh_egate = next(&off, @max(B * 2, 64));

        l.mtp_prev_tail = next(&off, HC_DIM * 2);
        l.mtp_hidden_in = next(&off, B * HC_DIM * 2);
        l.mtp_tok_ids = next(&off, @as(u64, MAX_BATCH) * 4);
        l.mtp_logits_bf16 = next(&off, VOCAB * 2);

        l.logits_bf16 = next(&off, 2 * VOCAB * 2);
        l.argmax_part_val = next(&off, 2 * 64 * 4);
        l.argmax_part_idx = next(&off, 2 * 64 * 4);
        l.cand_cnt = next(&off, 2 * 64);
        l.total_size = std.mem.alignForward(u64, off, 4096);
        return l;
    }
};

pub const GdnCacheEntry = struct {
    conv_addr: u64,
    state_off: u64,
    hist_addr: u64 = 0,
    spec_qkv_addr: u64 = 0,
    spec_a_addr: u64 = 0,
    spec_b_addr: u64 = 0,
};

pub const AttnCacheEntry = struct {
    k_addr: u64,
    v_addr: u64,
    k_scale_addr: u64,
    v_scale_addr: u64,
};
