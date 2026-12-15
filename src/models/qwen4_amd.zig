//! Bare-Metal AMD RDNA4 (`gfx1200`) Qwen4-35B-A3B Inference Engine.
//!
//! Zero ROCm, zero libhsa-runtime64, zero Vulkan, zero libc.
//! Talks directly to Linux `/dev/kfd` + `/dev/dri/renderD*` with:
//!   - 22 native `gfx1200` kernels embedded from `qwen4_gfx1200.hsaco`
//!   - Tiered ReBAR VRAM (274 GB/s) + Pinned GTT (28 GB/s) expert pointer tables
//!     (`AmdExpertTierEntry[256]` per layer) for zero-host-roundtrip hybrid execution
//!   - 1-doorbell full-model `AmdReplayGraph` per attention split bucket
//!   - Full 40-layer Qwen4 Hybrid (30 GDN + 10 FullAttn + PLE + 256E MoE + 4-stream HC + Q8_0 KV)
//!     plus `--layers` / explicit layer-slice mode for low-VRAM validation alongside live services

const std = @import("std");
const linux = std.os.linux;
const kfd = @import("../hal/amd/kfd.zig");
const topo = @import("../hal/amd/topology.zig");
const replay = @import("../hal/amd/replay.zig");
const kabi = @import("../kernels/abi.zig");
const safetensors = @import("../safetensors.zig");
const weights_mod = @import("../weights.zig");
const tako_cache = @import("../pack/tako_cache.zig");
const sampler = @import("../sampler.zig");
const kv_archive = @import("kv_archive.zig");
const qwen4_nv = @import("qwen4_nv.zig");

const QWEN4_GFX1200_HSACO = @embedFile("../kernels/amd/hsaco/qwen4_gfx1200.hsaco");

pub const DIM: u32 = 2048;
pub const HC_COUNT: u32 = 4;
pub const HC_DIM: u32 = DIM * HC_COUNT; // 8192
pub const HC_LOWRANK: u32 = 256;
pub const NUM_LAYERS: usize = 40;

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
pub const MAX_BATCH: u32 = 512;
pub const MAX_MOE_TILES: u32 = NUM_EXPERTS + (MAX_BATCH * TOP_K) / 32; // 384 (mathematical upper bound for TILE_T=32)
pub const MAX_CANDS: u32 = 512;
pub const MAX_SUPPORTED_CTX: u32 = 131_072;

pub const PLE_SHARDS: usize = 128;
pub const PLE_ROWS_PER_SHARD: u64 = 1250028;
pub const PLE_HEADS: usize = 16;
pub const PLE_HEAD_DIM: usize = 128;

// Per-expert byte sizes for 4-bit g=64 Qwen4 MoE weights:
// gate/up: [512, 2048] -> W=512 KiB, S=32 KiB, B=32 KiB
// down:    [2048, 512] -> W=512 KiB, S=32 KiB, B=32 KiB
const EXP_W_BYTES: u64 = 512 * 1024;
const EXP_SB_BYTES: u64 = 32 * 1024;
const EXP_ONE_PROJ_BYTES: u64 = EXP_W_BYTES + 2 * EXP_SB_BYTES; // 576 KiB
const EXP_TOTAL_BYTES: u64 = 3 * EXP_ONE_PROJ_BYTES; // 1,728 KiB (1.6875 MiB)

pub const InitOptions = struct {
    max_ctx: u32 = 4096,
    /// Optional explicit cap on VRAM allocation in MiB (0 = auto from DRM free VRAM minus reserve).
    vram_budget_mb: u64 = 0,
    /// Optional MiB reserved inside `vram_budget_mb` for live `GTT -> VRAM` expert promotions.
    reloc_reserve_mb: u64 = 0,
    /// Optional subset of layer indices to load (null = all 40 layers).
    layer_subset: ?[]const usize = null,
    /// Load built-in 1-layer Multi-Token Prediction (MTP) head for 1-submit S=2 speculative decoding.
    load_mtp: bool = false,
    /// Optional pre-packed `.tako` v1 weight cache file (verified against `model_dir` fingerprint).
    cache_path: ?[]const u8 = null,
    /// Skip madvise on PLE shards.
    skip_ple_madvise: bool = false,
    /// Number of multi-slot compact KV+GDN archive slots in Host RAM (`0` disables archiving).
    kv_archive_slots: usize = kv_archive.DEFAULT_SLOTS,
};

pub const QuantLinear = struct {
    w: u64 = 0,
    s: u64 = 0,
    b: u64 = 0,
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
    expert_table_va: u64 = 0,
    expert_table_host: ?[*]kabi.AmdExpertTierEntry = null,
    orig_expert_table: ?[]kabi.AmdExpertTierEntry = null,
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

pub const VerifyDraftResult = struct {
    tok0: u32,
    tok1: u32,
    logit0: f32,
    logit1: f32,
    spec_next_draft: u32,
    dispatches: u32,
};

const AmdTensorInfo = struct {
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

fn shouldFoldOne(name: []const u8) bool {
    return std.mem.endsWith(u8, name, ".hc_norm.weight") or
        std.mem.endsWith(u8, name, ".ple.norm_key.weight") or
        std.mem.endsWith(u8, name, ".ple.norm_query.weight") or
        std.mem.endsWith(u8, name, ".ple.norm_conv.weight") or
        std.mem.endsWith(u8, name, ".self_attn.q_norm.weight") or
        std.mem.endsWith(u8, name, ".self_attn.k_norm.weight") or
        std.mem.endsWith(u8, name, "pre_fc_norm_embedding.weight") or
        std.mem.endsWith(u8, name, "pre_fc_norm_hidden.weight");
}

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

fn makeExpertTierEntry(va: u64, is_vram: bool) kabi.AmdExpertTierEntry {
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
        asm volatile ("sfence" ::: .{ .memory = true });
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
        asm volatile ("sfence" ::: .{ .memory = true });
    }
};

const PleShardMmap = struct {
    w_ptr: [*]align(1) const u32,
    s_ptr: [*]align(1) const u16,
    b_ptr: [*]align(1) const u16,
};

const PleMmapTable = struct {
    allocator: std.mem.Allocator,
    mapped_files: std.ArrayListUnmanaged(safetensors.SafetensorsFile) = .empty,
    shards: [PLE_SHARDS]PleShardMmap = undefined,
    mults: [3]i64 = undefined,
    sizes: [PLE_HEADS]i64 = undefined,
    offsets: [PLE_HEADS]i64 = undefined,
    weight_scale: f32 = 1.0,
    skip_madvise: bool = false,

    const EXPECTED_W_BYTES: usize = PLE_ROWS_PER_SHARD * 16 * 4;
    const EXPECTED_SB_BYTES: usize = PLE_ROWS_PER_SHARD * 4 * 2;

    fn init(allocator: std.mem.Allocator, model_dir: []const u8, store: *const AmdWeightStore, skip_madvise: bool) !PleMmapTable {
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

        var self: PleMmapTable = .{ .allocator = allocator, .skip_madvise = skip_madvise };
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
                    if (seen_w[sid]) return error.DuplicatePleShard;
                    if (raw.len != EXPECTED_W_BYTES) return error.InvalidPleShardSize;
                    self.shards[sid].w_ptr = @ptrCast(raw.ptr);
                    seen_w[sid] = true;
                } else if (std.mem.eql(u8, suffix, "scales")) {
                    if (seen_s[sid]) return error.DuplicatePleShard;
                    if (raw.len != EXPECTED_SB_BYTES) return error.InvalidPleShardSize;
                    self.shards[sid].s_ptr = @ptrCast(raw.ptr);
                    seen_s[sid] = true;
                } else if (std.mem.eql(u8, suffix, "biases")) {
                    if (seen_b[sid]) return error.DuplicatePleShard;
                    if (raw.len != EXPECTED_SB_BYTES) return error.InvalidPleShardSize;
                    self.shards[sid].b_ptr = @ptrCast(raw.ptr);
                    seen_b[sid] = true;
                }
            }
            try self.mapped_files.append(allocator, sf);
        }

        for (0..PLE_SHARDS) |i| {
            if (!seen_w[i] or !seen_s[i] or !seen_b[i]) return error.MissingPleShard;
        }

        const mult_b = try store.hostSlice(try store.require("language_model.model.layers.1.ple.ple_embedding.layer_multipliers"));
        const size_b = try store.hostSlice(try store.require("language_model.model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes"));
        const off_b = try store.hostSlice(try store.require("language_model.model.layers.1.ple.ple_embedding.ngram_heads_offsets"));
        const ws_b = try store.hostSlice(try store.require("language_model.model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale"));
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

const AmdQwen4Kernels = struct {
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

    fn loadFromCodeObject(dev: *const kfd.KfdDevice, co: *const kfd.LoadedHsaco) !AmdQwen4Kernels {
        return .{
            .embed_affine8 = try dev.getKernel(co, QWEN4_GFX1200_HSACO, "amd_embed_affine8"),
            .qmm_affine8 = try dev.getKernel(co, QWEN4_GFX1200_HSACO, "amd_qmm_affine8"),
            .qmm_affine8_s2 = try dev.getKernel(co, QWEN4_GFX1200_HSACO, "amd_qmm_affine8_s2"),
            .qmm_affine8_wmma = try dev.getKernel(co, QWEN4_GFX1200_HSACO, "amd_qmm_affine8_wmma"),
            .qmm_affine6 = try dev.getKernel(co, QWEN4_GFX1200_HSACO, "amd_qmm_affine6"),
            .qmm_affine6_s2 = try dev.getKernel(co, QWEN4_GFX1200_HSACO, "amd_qmm_affine6_s2"),
            .ple_gate = try dev.getKernel(co, QWEN4_GFX1200_HSACO, "amd_ple_gate"),
            .ple_conv = try dev.getKernel(co, QWEN4_GFX1200_HSACO, "amd_ple_conv"),
            .hc_fuse = try dev.getKernel(co, QWEN4_GFX1200_HSACO, "amd_hc_fuse"),
            .gdn_conv = try dev.getKernel(co, QWEN4_GFX1200_HSACO, "amd_gdn_conv"),
            .gdn_delta = try dev.getKernel(co, QWEN4_GFX1200_HSACO, "amd_gdn_delta"),
            .rmsnorm_gated = try dev.getKernel(co, QWEN4_GFX1200_HSACO, "amd_rmsnorm_gated"),
            .attn_qk_rope_q8 = try dev.getKernel(co, QWEN4_GFX1200_HSACO, "amd_attn_qk_rope_q8"),
            .attn_sdpa_q8 = try dev.getKernel(co, QWEN4_GFX1200_HSACO, "amd_attn_sdpa_q8"),
            .moe_router = try dev.getKernel(co, QWEN4_GFX1200_HSACO, "amd_moe_router"),
            .moe_router_wmma = try dev.getKernel(co, QWEN4_GFX1200_HSACO, "amd_moe_router_wmma"),
            .sh_gate_up = try dev.getKernel(co, QWEN4_GFX1200_HSACO, "amd_sh_gate_up"),
            .sh_gate_up_s2 = try dev.getKernel(co, QWEN4_GFX1200_HSACO, "amd_sh_gate_up_s2"),
            .sh_gate_up_wmma = try dev.getKernel(co, QWEN4_GFX1200_HSACO, "amd_sh_gate_up_wmma"),
            .moe_gate_up_tier = try dev.getKernel(co, QWEN4_GFX1200_HSACO, "amd_moe_gate_up_tier"),
            .moe_down_fused_tier = try dev.getKernel(co, QWEN4_GFX1200_HSACO, "amd_moe_down_fused_tier"),
            .moe_group = try dev.getKernel(co, QWEN4_GFX1200_HSACO, "amd_moe_group"),
            .moe_gate_up_wmma_tier = try dev.getKernel(co, QWEN4_GFX1200_HSACO, "amd_moe_gate_up_wmma_tier"),
            .moe_down_wmma_tier = try dev.getKernel(co, QWEN4_GFX1200_HSACO, "amd_moe_down_wmma_tier"),
            .moe_combine_s = try dev.getKernel(co, QWEN4_GFX1200_HSACO, "amd_moe_combine_s"),
            .argmax_fast = try dev.getKernel(co, QWEN4_GFX1200_HSACO, "amd_argmax_fast"),
            .cand_compact = try dev.getKernel(co, QWEN4_GFX1200_HSACO, "amd_cand_compact"),
            .mtp_prep = try dev.getKernel(co, QWEN4_GFX1200_HSACO, "amd_mtp_prep"),
        };
    }
};

const IoLayout = struct {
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

    fn compute() IoLayout {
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

const ScratchLayout = struct {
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

    fn compute() ScratchLayout {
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

const GdnCacheEntry = struct {
    conv_addr: u64,
    state_off: u64,
    hist_addr: u64 = 0,
    spec_qkv_addr: u64 = 0,
    spec_a_addr: u64 = 0,
    spec_b_addr: u64 = 0,
};

const AttnCacheEntry = struct {
    k_addr: u64,
    v_addr: u64,
    k_scale_addr: u64,
    v_scale_addr: u64,
};

pub const StepResult = struct {
    next_tok: u32,
    max_logit: f32,
    dispatches: u32,
};

pub const Qwen4Amd = struct {
    allocator: std.mem.Allocator,
    dev: *kfd.KfdDevice,
    code_obj: kfd.LoadedHsaco,
    kernels: AmdQwen4Kernels,
    store: AmdWeightStore,
    ple_table: ?PleMmapTable = null,

    io_layout: IoLayout,
    io_buf: kfd.KfdMem,
    sl: ScratchLayout,
    scratch_buf: kfd.KfdMem,
    gdn_state_buf: kfd.KfdMem = .{},
    gdn_state_bank_stride: u64 = 0,
    gdn_conv_buf: kfd.KfdMem = .{},
    gdn_conv_hist_buf: kfd.KfdMem = .{},
    gdn_spec_buf: kfd.KfdMem = .{},
    attn_kv_buf: kfd.KfdMem = .{},
    mtp_kv_buf: kfd.KfdMem = .{},

    // Extra relocated buffers created by relocateExpertTier (freed on deinit)
    reloc_bufs: std.ArrayListUnmanaged(kfd.KfdMem) = .empty,
    reloc_vram_bytes: u64 = 0,

    embed_tokens: QuantLinear,
    final_mixer: HcWeights,
    lm_head: QuantLinear,
    ple: PleWeights = .{},
    layers: []LayerWeights,
    mtp: ?MtpWeights = null,
    gdn_caches: []GdnCacheEntry,
    attn_caches: []AttnCacheEntry,
    mtp_kv_cache: AttnCacheEntry = .{ .k_addr = 0, .v_addr = 0, .k_scale_addr = 0, .v_scale_addr = 0 },

    max_ctx: u32,
    pos: u32 = 0,
    mtp_pos: u32 = 0,
    gdn_state_buf_idx: u1 = 0,
    kv_gen: u64 = 1,
    logits_valid: bool = false,
    cand_delta: f32 = 0.0,
    ple_prev_toks: [2]u32 = .{ EOS_TOKEN_ID, EOS_TOKEN_ID },
    ple_tok_hist: [2 + MAX_BATCH]u32 = [_]u32{EOS_TOKEN_ID} ** (2 + MAX_BATCH),
    mtp_verify_pending: bool = false,
    mtp_ready: bool = false,
    mtp_redraft_ready: bool = false,
    mtp_pending_pos0: u32 = 0,
    mtp_pending_bank: u1 = 0,
    poisoned: bool = false,
    logits_host_stg: []u16 = &.{},

    // Multi-slot compact Host-RAM KV+GDN archive (zero extra VRAM!)
    kv_archive_slots: usize = 0,
    kv_archive_host_used: u64 = 0,
    kv_archive_seq: u64 = 0,
    kv_archive: [kv_archive.MAX_SLOTS]?AmdKvArchiveEntry = .{null} ** kv_archive.MAX_SLOTS,

    // Compiled 1-doorbell replay graphs indexed by GDN ping-pong bank [0..1]:
    s1_graphs: [2][6]?replay.AmdReplayGraph = .{ .{ null, null, null, null, null, null }, .{ null, null, null, null, null, null } },
    s1_nohead_graphs: [2][6]?replay.AmdReplayGraph = .{ .{ null, null, null, null, null, null }, .{ null, null, null, null, null, null } },
    prefill_batch_graphs: [2][2]?replay.AmdReplayGraph = .{ .{ null, null }, .{ null, null } },
    prefill_batch_mtp_graphs: [2][2][2]?replay.AmdReplayGraph = .{ .{ .{ null, null }, .{ null, null } }, .{ .{ null, null }, .{ null, null } } },
    s2_mtp_graphs: [2][6]?replay.AmdReplayGraph = .{ .{ null, null, null, null, null, null }, .{ null, null, null, null, null, null } },
    rollback_graphs: [2][6][2]?replay.AmdReplayGraph = .{
        .{ .{ null, null }, .{ null, null }, .{ null, null }, .{ null, null }, .{ null, null }, .{ null, null } },
        .{ .{ null, null }, .{ null, null }, .{ null, null }, .{ null, null }, .{ null, null }, .{ null, null } },
    },
    mtp_draft_init_graphs: [6]?replay.AmdReplayGraph = .{ null, null, null, null, null, null },
    mtp_redraft_graphs: [6]?replay.AmdReplayGraph = .{ null, null, null, null, null, null },
    /// Model-owned transient graph slot so failed checked frees never drop a GPU BO handle!
    scratch_graph: ?replay.AmdReplayGraph = null,

    const STEP_TIMEOUT_NS: u64 = 30_000_000_000;

    fn loadQuantChecked(store: *const AmdWeightStore, comptime fmt: []const u8, args: anytype, M: u64, K: u64, bits: u64, group_size: u64) !QuantLinear {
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

    fn loadFoldedNormChecked(store: *const AmdWeightStore, comptime fmt: []const u8, args: anytype, elems: u64) !u64 {
        const t = try store.requireFmt(fmt, args);
        if (!t.folded_one) return error.ExpectedFoldedNorm;
        if (!std.mem.eql(u8, t.dtype, "BF16") or t.bytes != elems * 2) return error.TensorShapeMismatch;
        return t.addr;
    }

    fn requireBf16Checked(store: *const AmdWeightStore, comptime fmt: []const u8, args: anytype, expected_elems: u64) !u64 {
        const t = try store.requireFmt(fmt, args);
        if (!std.mem.eql(u8, t.dtype, "BF16") or t.bytes != expected_elems * 2) return error.TensorShapeMismatch;
        return t.addr;
    }

    fn loadHc(store: *const AmdWeightStore, comptime fmt: []const u8, args: anytype, has_inject: bool) !HcWeights {
        var b1: [256]u8 = undefined;
        const p = try std.fmt.bufPrint(&b1, fmt, args);
        return .{
            .hc_norm = try loadFoldedNormChecked(store, "{s}.hc_norm.weight", .{p}, HC_DIM),
            .down = try loadQuantChecked(store, "{s}.input_mix_weight_down", .{p}, HC_LOWRANK, HC_DIM, 8, 64),
            .up = try loadQuantChecked(store, "{s}.input_mix_weight_up", .{p}, HC_DIM, HC_LOWRANK, 8, 64),
            .inject = if (has_inject) try loadQuantChecked(store, "{s}.block_inject_weight", .{p}, HC_COUNT, HC_DIM, 8, 64) else .{},
        };
    }

    pub fn init(allocator: std.mem.Allocator, dev: *kfd.KfdDevice, model_dir: []const u8, opts: InitOptions) !Qwen4Amd {
        if (dev.node.isa != .amd_gfx1200) return kfd.KfdError.UnsupportedAmdIsa;
        if (opts.max_ctx == 0 or opts.max_ctx > MAX_SUPPORTED_CTX) return error.InvalidMaxCtx;
        const max_ctx = opts.max_ctx;

        var default_layers: [NUM_LAYERS]usize = undefined;
        for (0..NUM_LAYERS) |i| default_layers[i] = i;
        const active_layers: []const usize = opts.layer_subset orelse default_layers[0..];
        if (active_layers.len == 0 or active_layers.len > NUM_LAYERS) return error.InvalidLayerSubset;

        var seen_layers = [_]bool{false} ** NUM_LAYERS;
        var num_gdn: usize = 0;
        var num_attn: usize = 0;
        var need_ple = false;
        for (active_layers) |lidx| {
            if (lidx >= NUM_LAYERS or seen_layers[lidx]) return error.InvalidLayerSubset;
            seen_layers[lidx] = true;
            if (lidx == 1) need_ple = true;
            if (lidx % 4 == 3) num_attn += 1 else num_gdn += 1;
        }

        // Load 22-kernel gfx1200 HSACO
        var code_obj = try dev.loadHsaco(QWEN4_GFX1200_HSACO);
        errdefer dev.unloadHsaco(&code_obj);
        const kernels = try AmdQwen4Kernels.loadFromCodeObject(dev, &code_obj);

        // Compute runtime scratch + cache sizes
        const io_layout = IoLayout.compute();
        const sl = ScratchLayout.compute();
        const one_gdn_state_sz: u64 = (@as(u64, GDN_NV) * GDN_DK * GDN_DV * 4 + 255) & ~@as(u64, 255); // 2 MiB
        const one_gdn_conv_sz: u64 = (3 * GDN_CONV_DIM * 2 + 255) & ~@as(u64, 255); // 48 KiB
        const one_gdn_hist_sz: u64 = (5 * GDN_CONV_DIM * 2 + 255) & ~@as(u64, 255); // 80 KiB
        const one_gdn_spec_qkv_sz: u64 = (2 * GDN_CONV_DIM * 2 + 255) & ~@as(u64, 255);
        const one_gdn_spec_ab_sz: u64 = (2 * GDN_NV * 2 + 255) & ~@as(u64, 255);
        const one_gdn_spec_sz: u64 = one_gdn_spec_qkv_sz + 2 * one_gdn_spec_ab_sz;
        const one_kv_data_sz: u64 = (@as(u64, ATTN_NKV) * max_ctx * ATTN_HD + 255) & ~@as(u64, 255);
        const one_kv_sc_sz: u64 = (@as(u64, ATTN_NKV) * max_ctx * 4 + 255) & ~@as(u64, 255);
        const per_layer_kv_sz: u64 = 2 * one_kv_data_sz + 2 * one_kv_sc_sz;

        const gdn_state_bank_stride: u64 = @max(1, num_gdn) * one_gdn_state_sz;
        const gdn_banks: u64 = if (opts.load_mtp) 2 else 1;
        const gdn_state_total: u64 = gdn_banks * gdn_state_bank_stride;
        const gdn_conv_total: u64 = @max(1, num_gdn) * one_gdn_conv_sz;
        const gdn_hist_total: u64 = if (opts.load_mtp) @max(1, num_gdn) * one_gdn_hist_sz else 0;
        const gdn_spec_total: u64 = if (opts.load_mtp) @max(1, num_gdn) * one_gdn_spec_sz else 0;
        const kv_total: u64 = @max(1, num_attn) * per_layer_kv_sz;
        const mtp_kv_total: u64 = if (opts.load_mtp) per_layer_kv_sz else 0;
        const pageUp = struct {
            fn f(sz: u64) u64 {
                return if (sz == 0) 0 else std.mem.alignForward(u64, sz, 4096);
            }
        }.f;
        const runtime_vram_need: u64 = pageUp(sl.total_size) + pageUp(gdn_state_total) + pageUp(gdn_conv_total) + pageUp(gdn_hist_total) + pageUp(gdn_spec_total) + pageUp(kv_total) + pageUp(mtp_kv_total);

        // Compute safe VRAM budget from live DRM free VRAM bounded by KFD availability (never evict co-resident services!).
        // Fail closed to GTT-only (0 VRAM) if DRM live usage counters are unreadable!
        const drm_mem = topo.readDrmMemInfo(dev.node.drm_render_minor);
        const kfd_avail = dev.queryAvailableVram() catch 0;
        const live_free_vram: u64 = if (drm_mem.valid)
            @min(drm_mem.vram_total -| drm_mem.vram_used, kfd_avail)
        else
            0;
        const safety_reserve: u64 = 2048 * 1024 * 1024;
        const max_safe_vram: u64 = live_free_vram -| safety_reserve;

        const requested_vram: u64 = if (opts.vram_budget_mb > 0) blk: {
            const cap_bytes = std.math.mul(u64, opts.vram_budget_mb, 1024 * 1024) catch std.math.maxInt(u64);
            break :blk @min(cap_bytes, max_safe_vram);
        } else max_safe_vram;
        const use_vram_runtime = dev.node.vram_public and requested_vram >= runtime_vram_need + 16 * 1024 * 1024;
        const weight_vram_budget: u64 = if (use_vram_runtime)
            requested_vram - runtime_vram_need
        else
            0;

        // Allocate IO, scratch, and state/KV buffers
        var io_buf = try dev.allocHostCoherent(io_layout.total_size);
        errdefer dev.freeMem(&io_buf);
        @memset(io_buf.slice().?, 0);

        var scratch_buf = if (use_vram_runtime)
            try dev.allocVram(sl.total_size, false, true)
        else
            try dev.allocHostCoherent(sl.total_size);
        errdefer dev.freeMem(&scratch_buf);
        @memset(scratch_buf.slice().?, 0);

        var gdn_state_buf = if (use_vram_runtime)
            try dev.allocVram(gdn_state_total, false, true)
        else
            try dev.allocHostCoherent(gdn_state_total);
        errdefer dev.freeMem(&gdn_state_buf);
        @memset(gdn_state_buf.slice().?, 0);

        var gdn_conv_buf = if (use_vram_runtime)
            try dev.allocVram(gdn_conv_total, false, true)
        else
            try dev.allocHostCoherent(gdn_conv_total);
        errdefer dev.freeMem(&gdn_conv_buf);
        @memset(gdn_conv_buf.slice().?, 0);

        var attn_kv_buf = if (use_vram_runtime)
            try dev.allocVram(kv_total, false, true)
        else
            try dev.allocHostCoherent(kv_total);
        errdefer dev.freeMem(&attn_kv_buf);
        @memset(attn_kv_buf.slice().?, 0);

        var gdn_conv_hist_buf: kfd.KfdMem = .{};
        errdefer if (gdn_conv_hist_buf.allocated) dev.freeMem(&gdn_conv_hist_buf);
        var gdn_spec_buf: kfd.KfdMem = .{};
        errdefer if (gdn_spec_buf.allocated) dev.freeMem(&gdn_spec_buf);
        var mtp_kv_buf: kfd.KfdMem = .{};
        errdefer if (mtp_kv_buf.allocated) dev.freeMem(&mtp_kv_buf);
        if (opts.load_mtp) {
            gdn_conv_hist_buf = if (use_vram_runtime)
                try dev.allocVram(gdn_hist_total, false, true)
            else
                try dev.allocHostCoherent(gdn_hist_total);
            @memset(gdn_conv_hist_buf.slice().?, 0);
            gdn_spec_buf = if (use_vram_runtime)
                try dev.allocVram(gdn_spec_total, false, true)
            else
                try dev.allocHostCoherent(gdn_spec_total);
            @memset(gdn_spec_buf.slice().?, 0);
            mtp_kv_buf = if (use_vram_runtime)
                try dev.allocVram(mtp_kv_total, false, true)
            else
                try dev.allocHostCoherent(mtp_kv_total);
            @memset(mtp_kv_buf.slice().?, 0);
        }

        // Allocate tiered weight store & load tensors + expert pointer tables.
        // Hold back `reloc_reserve_mb` from initial static packing while keeping total weight+reloc
        // VRAM strictly <= `weight_vram_budget`!
        const reloc_reserve_bytes = std.math.mul(u64, opts.reloc_reserve_mb, 1024 * 1024) catch weight_vram_budget;
        const init_weight_budget = weight_vram_budget -| reloc_reserve_bytes;
        var store = AmdWeightStore.init(allocator, dev, init_weight_budget);
        errdefer store.deinit();

        const expert_tables_va = try allocator.alloc(u64, active_layers.len);
        defer allocator.free(expert_tables_va);
        const expert_tables_host = try allocator.alloc(?[*]kabi.AmdExpertTierEntry, active_layers.len);
        defer allocator.free(expert_tables_host);
        @memset(expert_tables_va, 0);
        @memset(expert_tables_host, null);
        var mtp_table_va: u64 = 0;
        var mtp_table_host: ?[*]kabi.AmdExpertTierEntry = null;

        if (opts.cache_path) |cp| {
            try store.loadModelFromCache(model_dir, cp, active_layers, need_ple, opts.load_mtp, expert_tables_va, expert_tables_host, &mtp_table_va, &mtp_table_host);
        } else {
            try store.loadModelTiered(model_dir, active_layers, need_ple, opts.load_mtp, expert_tables_va, expert_tables_host, &mtp_table_va, &mtp_table_host);
        }
        // Restore full bounded ceiling so reserved headroom is available for live promotions!
        if (store.vram_budget_bytes == init_weight_budget) {
            store.vram_budget_bytes = weight_vram_budget;
        }

        var ple_table: ?PleMmapTable = null;
        errdefer if (ple_table) |*pt| pt.deinit();
        if (need_ple) {
            ple_table = try PleMmapTable.init(allocator, model_dir, &store, opts.skip_ple_madvise);
        }

        const embed_tokens = try loadQuantChecked(&store, "language_model.model.embed_tokens", .{}, VOCAB, DIM, 8, 64);
        const final_mixer = try loadHc(&store, "language_model.model.hyper_connection_mixer", .{}, false);
        const lm_head = try loadQuantChecked(&store, "language_model.lm_head", .{}, VOCAB, DIM, 6, 64);

        var ple: PleWeights = .{};
        if (need_ple) {
            const ple_cw_t = try store.require("language_model.model.layers.1.ple.conv1d.weight");
            if (ple_cw_t.bytes != @as(u64, HC_DIM) * 4 * 2) return error.TensorShapeMismatch;
            ple = .{
                .key_proj = try loadQuantChecked(&store, "language_model.model.layers.1.ple.key_proj", .{}, HC_DIM, DIM, 8, 64),
                .value_proj = try loadQuantChecked(&store, "language_model.model.layers.1.ple.value_proj", .{}, DIM, DIM, 8, 64),
                .norm_key = try loadFoldedNormChecked(&store, "language_model.model.layers.1.ple.norm_key.weight", .{}, HC_DIM),
                .norm_query = try loadFoldedNormChecked(&store, "language_model.model.layers.1.ple.norm_query.weight", .{}, HC_DIM),
                .norm_conv = try loadFoldedNormChecked(&store, "language_model.model.layers.1.ple.norm_conv.weight", .{}, HC_DIM),
                .conv1d_w = ple_cw_t.addr,
            };
        }

        const layers = try allocator.alloc(LayerWeights, active_layers.len);
        @memset(layers, LayerWeights{});
        errdefer {
            for (layers) |lw| {
                if (lw.orig_expert_table) |ot| allocator.free(ot);
            }
            allocator.free(layers);
        }
        const gdn_caches = try allocator.alloc(GdnCacheEntry, @max(1, num_gdn));
        errdefer allocator.free(gdn_caches);
        const attn_caches = try allocator.alloc(AttnCacheEntry, @max(1, num_attn));
        errdefer allocator.free(attn_caches);

        for (0..@max(1, num_gdn)) |gi| {
            const sb = if (opts.load_mtp) gdn_spec_buf.gpu_va + gi * one_gdn_spec_sz else 0;
            gdn_caches[gi] = .{
                .conv_addr = gdn_conv_buf.gpu_va + gi * one_gdn_conv_sz,
                .state_off = gi * one_gdn_state_sz,
                .hist_addr = if (opts.load_mtp) gdn_conv_hist_buf.gpu_va + gi * one_gdn_hist_sz else 0,
                .spec_qkv_addr = sb,
                .spec_a_addr = if (opts.load_mtp) sb + one_gdn_spec_qkv_sz else 0,
                .spec_b_addr = if (opts.load_mtp) sb + one_gdn_spec_qkv_sz + one_gdn_spec_ab_sz else 0,
            };
        }
        for (0..@max(1, num_attn)) |ai| {
            const lb = attn_kv_buf.gpu_va + ai * per_layer_kv_sz;
            attn_caches[ai] = .{
                .k_addr = lb,
                .v_addr = lb + one_kv_data_sz,
                .k_scale_addr = lb + 2 * one_kv_data_sz,
                .v_scale_addr = lb + 2 * one_kv_data_sz + one_kv_sc_sz,
            };
        }
        const mtp_kv_cache: AttnCacheEntry = if (opts.load_mtp) .{
            .k_addr = mtp_kv_buf.gpu_va,
            .v_addr = mtp_kv_buf.gpu_va + one_kv_data_sz,
            .k_scale_addr = mtp_kv_buf.gpu_va + 2 * one_kv_data_sz,
            .v_scale_addr = mtp_kv_buf.gpu_va + 2 * one_kv_data_sz + one_kv_sc_sz,
        } else .{ .k_addr = 0, .v_addr = 0, .k_scale_addr = 0, .v_scale_addr = 0 };

        var gdn_i: usize = 0;
        var attn_i: usize = 0;
        for (active_layers, 0..) |lidx, slot| {
            var orig_tbl: ?[]kabi.AmdExpertTierEntry = null;
            if (expert_tables_host[slot]) |th| {
                const copy = try allocator.alloc(kabi.AmdExpertTierEntry, NUM_EXPERTS);
                @memcpy(copy, th[0..NUM_EXPERTS]);
                orig_tbl = copy;
            }
            var lw: LayerWeights = .{
                .orig_idx = lidx,
                .is_full_attn = (lidx % 4 == 3),
                .has_ple = (lidx == 1),
                .expert_table_va = expert_tables_va[slot],
                .expert_table_host = expert_tables_host[slot],
                .orig_expert_table = orig_tbl,
            };
            errdefer if (orig_tbl) |ot| allocator.free(ot);
            lw.attn_hc = try loadHc(&store, "language_model.model.layers.{d}.attn_hyper_connection", .{lidx}, true);
            lw.mlp_hc = try loadHc(&store, "language_model.model.layers.{d}.mlp_hyper_connection", .{lidx}, true);

            if (lw.is_full_attn) {
                lw.attn_slot = attn_i;
                attn_i += 1;
                lw.q_proj = try loadQuantChecked(&store, "language_model.model.layers.{d}.self_attn.q_proj", .{lidx}, ATTN_QG_DIM, DIM, 8, 64);
                lw.k_proj = try loadQuantChecked(&store, "language_model.model.layers.{d}.self_attn.k_proj", .{lidx}, ATTN_KV_DIM, DIM, 8, 64);
                lw.v_proj = try loadQuantChecked(&store, "language_model.model.layers.{d}.self_attn.v_proj", .{lidx}, ATTN_KV_DIM, DIM, 8, 64);
                lw.o_proj = try loadQuantChecked(&store, "language_model.model.layers.{d}.self_attn.o_proj", .{lidx}, DIM, ATTN_Q_DIM, 8, 64);
                lw.q_norm = try loadFoldedNormChecked(&store, "language_model.model.layers.{d}.self_attn.q_norm.weight", .{lidx}, ATTN_HD);
                lw.k_norm = try loadFoldedNormChecked(&store, "language_model.model.layers.{d}.self_attn.k_norm.weight", .{lidx}, ATTN_HD);
            } else {
                lw.gdn_slot = gdn_i;
                gdn_i += 1;
                lw.in_proj_qkv = try loadQuantChecked(&store, "language_model.model.layers.{d}.linear_attn.in_proj_qkv", .{lidx}, GDN_CONV_DIM, DIM, 8, 64);
                lw.in_proj_z = try loadQuantChecked(&store, "language_model.model.layers.{d}.linear_attn.in_proj_z", .{lidx}, GDN_VAL_DIM, DIM, 8, 64);
                lw.in_proj_a = try loadQuantChecked(&store, "language_model.model.layers.{d}.linear_attn.in_proj_a", .{lidx}, GDN_NV, DIM, 8, 64);
                lw.in_proj_b = try loadQuantChecked(&store, "language_model.model.layers.{d}.linear_attn.in_proj_b", .{lidx}, GDN_NV, DIM, 8, 64);
                lw.out_proj_gdn = try loadQuantChecked(&store, "language_model.model.layers.{d}.linear_attn.out_proj", .{lidx}, DIM, GDN_VAL_DIM, 8, 64);
                lw.gdn_conv_w = try requireBf16Checked(&store, "language_model.model.layers.{d}.linear_attn.conv1d.weight", .{lidx}, @as(u64, GDN_CONV_DIM) * 4);
                lw.gdn_A_log = try requireBf16Checked(&store, "language_model.model.layers.{d}.linear_attn.A_log", .{lidx}, GDN_NV);
                lw.gdn_dt_bias = try requireBf16Checked(&store, "language_model.model.layers.{d}.linear_attn.dt_bias", .{lidx}, GDN_NV);
                const gdn_norm_t = try store.requireFmt("language_model.model.layers.{d}.linear_attn.norm.weight", .{lidx});
                if (gdn_norm_t.folded_one or !std.mem.eql(u8, gdn_norm_t.dtype, "BF16") or gdn_norm_t.bytes != @as(u64, GDN_DV) * 2) {
                    return error.TensorShapeMismatch;
                }
                lw.gdn_norm_w = gdn_norm_t.addr;
            }

            lw.router_w = try requireBf16Checked(&store, "language_model.model.layers.{d}.mlp.gate.weight", .{lidx}, @as(u64, NUM_EXPERTS) * DIM);
            lw.sh_gate = try loadQuantChecked(&store, "language_model.model.layers.{d}.mlp.shared_expert.gate_proj", .{lidx}, SHARED_INTER, DIM, 8, 128);
            lw.sh_up = try loadQuantChecked(&store, "language_model.model.layers.{d}.mlp.shared_expert.up_proj", .{lidx}, SHARED_INTER, DIM, 8, 128);
            lw.sh_down = try loadQuantChecked(&store, "language_model.model.layers.{d}.mlp.shared_expert.down_proj", .{lidx}, DIM, SHARED_INTER, 8, 128);
            lw.sh_expert_gate = try loadQuantChecked(&store, "language_model.model.layers.{d}.mlp.shared_expert_gate", .{lidx}, 1, DIM, 8, 64);
            layers[slot] = lw;
        }

        var mtp: ?MtpWeights = null;
        if (opts.load_mtp) {
            var mlw: LayerWeights = .{
                .orig_idx = 0,
                .is_full_attn = true,
                .expert_table_va = mtp_table_va,
                .expert_table_host = mtp_table_host,
            };
            mlw.attn_hc = try loadHc(&store, "mtp.layers.0.attn_hyper_connection", .{}, true);
            mlw.mlp_hc = try loadHc(&store, "mtp.layers.0.mlp_hyper_connection", .{}, true);
            mlw.q_proj = try loadQuantChecked(&store, "mtp.layers.0.self_attn.q_proj", .{}, ATTN_QG_DIM, DIM, 8, 64);
            mlw.k_proj = try loadQuantChecked(&store, "mtp.layers.0.self_attn.k_proj", .{}, ATTN_KV_DIM, DIM, 8, 64);
            mlw.v_proj = try loadQuantChecked(&store, "mtp.layers.0.self_attn.v_proj", .{}, ATTN_KV_DIM, DIM, 8, 64);
            mlw.o_proj = try loadQuantChecked(&store, "mtp.layers.0.self_attn.o_proj", .{}, DIM, ATTN_Q_DIM, 8, 64);
            mlw.q_norm = try loadFoldedNormChecked(&store, "mtp.layers.0.self_attn.q_norm.weight", .{}, ATTN_HD);
            mlw.k_norm = try loadFoldedNormChecked(&store, "mtp.layers.0.self_attn.k_norm.weight", .{}, ATTN_HD);
            mlw.router_w = try requireBf16Checked(&store, "mtp.layers.0.mlp.gate.weight", .{}, @as(u64, NUM_EXPERTS) * DIM);
            mlw.sh_gate = try loadQuantChecked(&store, "mtp.layers.0.mlp.shared_expert.gate_proj", .{}, SHARED_INTER, DIM, 8, 128);
            mlw.sh_up = try loadQuantChecked(&store, "mtp.layers.0.mlp.shared_expert.up_proj", .{}, SHARED_INTER, DIM, 8, 128);
            mlw.sh_down = try loadQuantChecked(&store, "mtp.layers.0.mlp.shared_expert.down_proj", .{}, DIM, SHARED_INTER, 8, 128);
            mlw.sh_expert_gate = try loadQuantChecked(&store, "mtp.layers.0.mlp.shared_expert_gate", .{}, 1, DIM, 8, 64);
            mtp = .{
                .pre_fc_norm_embedding = try loadFoldedNormChecked(&store, "mtp.pre_fc_norm_embedding.weight", .{}, DIM),
                .pre_fc_norm_hidden = try loadFoldedNormChecked(&store, "mtp.pre_fc_norm_hidden.weight", .{}, HC_DIM),
                .fc_embedding = try loadQuantChecked(&store, "mtp.fc_embedding", .{}, DIM, DIM, 8, 64),
                .fc_hidden = try loadQuantChecked(&store, "mtp.fc_hidden", .{}, DIM, DIM, 8, 64),
                .layer = mlw,
                .final_mixer = try loadHc(&store, "mtp.hyper_connection_mixer", .{}, false),
            };
        }

        const logits_host_stg = try allocator.alloc(u16, VOCAB);
        errdefer {
            std.crypto.secureZero(u8, std.mem.sliceAsBytes(logits_host_stg));
            allocator.free(logits_host_stg);
        }
        @memset(logits_host_stg, 0);

        asm volatile ("sfence" ::: .{ .memory = true });

        return .{
            .allocator = allocator,
            .dev = dev,
            .code_obj = code_obj,
            .kernels = kernels,
            .store = store,
            .ple_table = ple_table,
            .io_layout = io_layout,
            .io_buf = io_buf,
            .sl = sl,
            .scratch_buf = scratch_buf,
            .gdn_state_buf = gdn_state_buf,
            .gdn_state_bank_stride = gdn_state_bank_stride,
            .gdn_conv_buf = gdn_conv_buf,
            .gdn_conv_hist_buf = gdn_conv_hist_buf,
            .gdn_spec_buf = gdn_spec_buf,
            .attn_kv_buf = attn_kv_buf,
            .mtp_kv_buf = mtp_kv_buf,
            .embed_tokens = embed_tokens,
            .final_mixer = final_mixer,
            .lm_head = lm_head,
            .ple = ple,
            .layers = layers,
            .mtp = mtp,
            .gdn_caches = gdn_caches,
            .attn_caches = attn_caches,
            .mtp_kv_cache = mtp_kv_cache,
            .max_ctx = max_ctx,
            .logits_host_stg = logits_host_stg,
            .kv_archive_slots = @min(opts.kv_archive_slots, kv_archive.MAX_SLOTS),
        };
    }

    pub fn deinitChecked(self: *Qwen4Amd) !void {
        if (!self.dev.queue.isIdle() or self.dev.queue.hasStickyFault()) {
            std.debug.print("Qwen4Amd teardown deferred: queue not idle or faulted (retaining buffers)\n", .{});
            return error.ModelTeardownFailed;
        }
        var had_err = false;
        const freeGraph = struct {
            fn f(dev: *kfd.KfdDevice, g_opt: *?replay.AmdReplayGraph, err_flag: *bool) void {
                if (g_opt.*) |*g| {
                    g.deinitChecked(dev) catch {
                        err_flag.* = true;
                        return;
                    };
                    g_opt.* = null;
                }
            }
        }.f;
        for (&self.s1_graphs) |*ba| {
            for (ba) |*g| freeGraph(self.dev, g, &had_err);
        }
        for (&self.s1_nohead_graphs) |*ba| {
            for (ba) |*g| freeGraph(self.dev, g, &had_err);
        }
        for (&self.prefill_batch_graphs) |*ba| {
            for (ba) |*g| freeGraph(self.dev, g, &had_err);
        }
        for (&self.prefill_batch_mtp_graphs) |*ba| {
            for (ba) |*fa| {
                for (fa) |*g| freeGraph(self.dev, g, &had_err);
            }
        }
        for (&self.s2_mtp_graphs) |*ba| {
            for (ba) |*g| freeGraph(self.dev, g, &had_err);
        }
        for (&self.rollback_graphs) |*ba| {
            for (ba) |*bka| {
                for (bka) |*g| freeGraph(self.dev, g, &had_err);
            }
        }
        for (&self.mtp_draft_init_graphs) |*g| freeGraph(self.dev, g, &had_err);
        for (&self.mtp_redraft_graphs) |*g| freeGraph(self.dev, g, &had_err);
        freeGraph(self.dev, &self.scratch_graph, &had_err);
        var r_keep: usize = 0;
        var kept_vram: u64 = 0;
        for (self.reloc_bufs.items) |*rb| {
            self.dev.freeMemChecked(rb) catch {
                if (rb.is_vram) kept_vram += rb.size;
                self.reloc_bufs.items[r_keep] = rb.*;
                r_keep += 1;
                had_err = true;
            };
        }
        self.reloc_bufs.items.len = r_keep;
        self.reloc_vram_bytes = kept_vram;
        if (r_keep == 0) self.reloc_bufs.clearAndFree(self.allocator);

        self.clearKvArchive();
        if (self.mtp_kv_buf.allocated) self.dev.freeMemChecked(&self.mtp_kv_buf) catch {
            had_err = true;
        };
        if (self.gdn_spec_buf.allocated) self.dev.freeMemChecked(&self.gdn_spec_buf) catch {
            had_err = true;
        };
        if (self.gdn_conv_hist_buf.allocated) self.dev.freeMemChecked(&self.gdn_conv_hist_buf) catch {
            had_err = true;
        };
        self.dev.freeMemChecked(&self.attn_kv_buf) catch {
            had_err = true;
        };
        self.dev.freeMemChecked(&self.gdn_conv_buf) catch {
            had_err = true;
        };
        self.dev.freeMemChecked(&self.gdn_state_buf) catch {
            had_err = true;
        };
        self.dev.freeMemChecked(&self.scratch_buf) catch {
            had_err = true;
        };
        self.dev.freeMemChecked(&self.io_buf) catch {
            had_err = true;
        };
        if (self.ple_table) |*pt| {
            pt.deinit();
            self.ple_table = null;
        }
        self.store.deinitChecked() catch {
            had_err = true;
        };
        self.dev.unloadHsacoChecked(&self.code_obj) catch {
            had_err = true;
        };
        if (self.layers.len > 0) {
            for (self.layers) |lw| {
                if (lw.orig_expert_table) |ot| self.allocator.free(ot);
            }
            self.allocator.free(self.layers);
            self.layers = &.{};
        }
        if (self.gdn_caches.len > 0) {
            self.allocator.free(self.gdn_caches);
            self.gdn_caches = &.{};
        }
        if (self.attn_caches.len > 0) {
            self.allocator.free(self.attn_caches);
            self.attn_caches = &.{};
        }
        if (self.logits_host_stg.len > 0) {
            std.crypto.secureZero(u8, std.mem.sliceAsBytes(self.logits_host_stg));
            self.allocator.free(self.logits_host_stg);
            self.logits_host_stg = &.{};
        }
        if (had_err) return error.ModelTeardownFailed;
    }

    pub fn deinit(self: *Qwen4Amd) void {
        self.deinitChecked() catch {};
    }

    pub fn resetCache(self: *Qwen4Amd) !void {
        if (self.dev.queue.hasStickyFault() or !self.dev.queue.isIdle()) return error.QueueNotIdle;
        @memset(self.gdn_state_buf.slice().?, 0);
        @memset(self.gdn_conv_buf.slice().?, 0);
        @memset(self.attn_kv_buf.slice().?, 0);
        @memset(self.scratch_buf.slice().?, 0);
        if (self.gdn_conv_hist_buf.slice()) |s| @memset(s, 0);
        if (self.gdn_spec_buf.slice()) |s| @memset(s, 0);
        if (self.mtp_kv_buf.slice()) |s| @memset(s, 0);
        asm volatile ("sfence" ::: .{ .memory = true });
        self.ple_prev_toks = .{ EOS_TOKEN_ID, EOS_TOKEN_ID };
        self.ple_tok_hist = [_]u32{EOS_TOKEN_ID} ** (2 + MAX_BATCH);
        self.pos = 0;
        self.mtp_pos = 0;
        self.kv_gen +%= 1;
        self.gdn_state_buf_idx = 0;
        self.mtp_verify_pending = false;
        self.mtp_ready = false;
        self.mtp_redraft_ready = false;
        self.logits_valid = false;
        self.poisoned = false;
    }

    inline fn ioAddr(self: *const Qwen4Amd, off: u64) u64 {
        return self.io_buf.gpu_va + off;
    }

    inline fn dAddr(self: *const Qwen4Amd, off: u64) u64 {
        return self.scratch_buf.gpu_va + off;
    }

    inline fn gdnStateAddrFor(self: *const Qwen4Amd, gc: GdnCacheEntry, bank: u1) u64 {
        return self.gdn_state_buf.gpu_va + @as(u64, bank) * self.gdn_state_bank_stride + gc.state_off;
    }

    fn splitBucket(p: u32) usize {
        if (p >= 32768) return 5;
        if (p >= 8192) return 4;
        if (p >= 2048) return 3;
        if (p >= 768) return 2;
        if (p >= 256) return 1;
        return 0;
    }

    fn bucketNumSplits(bk: usize, S: u32) u32 {
        if (bk == 0 or S > MAX_SPLIT_SLOTS / 2) return 1;
        const want: u32 = switch (bk) {
            1 => 8,
            2 => 16,
            3 => 32,
            4 => 64,
            else => 128,
        };
        const cap: u32 = @min(@as(u32, 128), MAX_SPLIT_SLOTS / @max(S, 1));
        return @max(@as(u32, 1), @min(want, cap));
    }

    fn recordQmm8(
        self: *const Qwen4Amd,
        g: *replay.AmdReplayGraph,
        q: QuantLinear,
        x_addr: u64,
        y_addr: u64,
        extra_addr: u64,
        M: u32,
        K: u32,
        group_size: u32,
        S: u32,
        out_mode: u32,
    ) !void {
        const args = kabi.Qwen4QmmAffine8Args{
            .x_addr = x_addr,
            .w_addr = q.w,
            .s_addr = q.s,
            .b_addr = q.b,
            .y_addr = y_addr,
            .extra_addr = extra_addr,
            .M = M,
            .K = K,
            .group_size = group_size,
            .S = S,
            .out_mode = out_mode,
        };
        if (S >= 16 and M >= 16 and (K % group_size == 0)) {
            try g.addDispatch(self.kernels.qmm_affine8_wmma, .{ (M + 63) / 64, (S + 15) / 16, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&args));
        } else if (S == 2) {
            try g.addDispatch(self.kernels.qmm_affine8_s2, .{ (M + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&args));
        } else {
            try g.addDispatch(self.kernels.qmm_affine8, .{ (M + 3) / 4, S, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&args));
        }
    }

    fn recordHcMix(self: *const Qwen4Amd, g: *replay.AmdReplayGraph, hc: HcWeights, hyper_addr: u64, S: u32) !void {
        const norm_args = kabi.Qwen4HcFuseArgs{
            .a_addr = hyper_addr,
            .b_addr = hc.hc_norm,
            .c_addr = self.dAddr(self.sl.hc_normed),
            .d_addr = 0,
            .e_addr = 0,
            .f_addr = 0,
            .dim = DIM,
            .lowrank = HC_LOWRANK,
            .eps = RMS_EPS,
            .mode = 0,
        };
        try g.addDispatch(self.kernels.hc_fuse, .{ HC_COUNT, S, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&norm_args));
        g.addBarrier();

        try self.recordQmm8(g, hc.down, self.dAddr(self.sl.hc_normed), self.dAddr(self.sl.hc_down_act), 0, HC_LOWRANK, HC_DIM, 64, S, 2);
        if (hc.inject.w != 0) {
            try self.recordQmm8(g, hc.inject, self.dAddr(self.sl.hc_normed), self.dAddr(self.sl.hc_inject), 0, HC_COUNT, HC_DIM, 64, S, 3);
        }
        g.addBarrier();

        if (S >= 16) {
            // WMMA HC up-projection into scratch `gdn_qkv` (unused during HC mix) + mode=2 sigmoid combine!
            try self.recordQmm8(g, hc.up, self.dAddr(self.sl.hc_down_act), self.dAddr(self.sl.gdn_qkv), 0, HC_DIM, HC_LOWRANK, 64, S, 0);
            g.addBarrier();
            const comb_args = kabi.Qwen4HcFuseArgs{
                .a_addr = self.dAddr(self.sl.gdn_qkv),
                .b_addr = 0,
                .c_addr = 0,
                .d_addr = 0,
                .e_addr = self.dAddr(self.sl.hc_normed),
                .f_addr = self.dAddr(self.sl.mixed),
                .dim = DIM,
                .lowrank = HC_LOWRANK,
                .eps = RMS_EPS,
                .mode = 2,
            };
            try g.addDispatch(self.kernels.hc_fuse, .{ (DIM + 127) / 128, S, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&comb_args));
            g.addBarrier();
        } else if (S == 2) {
            const up_args = kabi.Qwen4HcFuseArgs{
                .a_addr = self.dAddr(self.sl.hc_down_act),
                .b_addr = hc.up.w,
                .c_addr = hc.up.s,
                .d_addr = hc.up.b,
                .e_addr = self.dAddr(self.sl.hc_normed),
                .f_addr = self.dAddr(self.sl.mixed),
                .dim = DIM,
                .lowrank = HC_LOWRANK,
                .eps = RMS_EPS,
                .mode = 3,
            };
            try g.addDispatch(self.kernels.hc_fuse, .{ (DIM + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&up_args));
            g.addBarrier();
        } else {
            const up_args = kabi.Qwen4HcFuseArgs{
                .a_addr = self.dAddr(self.sl.hc_down_act),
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
            try g.addDispatch(self.kernels.hc_fuse, .{ (DIM + 3) / 4, S, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&up_args));
            g.addBarrier();
        }
    }

    fn recordMoeBlock(self: *const Qwen4Amd, g: *replay.AmdReplayGraph, lw: LayerWeights, layer_slot: usize, hyper_addr: u64, S: u32) !void {
        if (S >= 16) {
            const rpw = kabi.AmdMoeRouterWmmaArgs{
                .x_addr = self.dAddr(self.sl.mixed),
                .w_addr = lw.router_w,
                .out_addr = self.dAddr(self.sl.router_logits),
                .dim = DIM,
                .num_experts = NUM_EXPERTS,
                .S = S,
            };
            try g.addDispatch(self.kernels.moe_router_wmma, .{ (NUM_EXPERTS + 63) / 64, (S + 15) / 16, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&rpw));
        } else {
            const rp0 = kabi.Qwen4MoeRouterArgs{
                .x_addr = self.dAddr(self.sl.mixed),
                .w_addr = lw.router_w,
                .idx_out_addr = self.dAddr(self.sl.router_logits),
                .w_out_addr = 0,
                .dim = DIM,
                .num_experts = NUM_EXPERTS,
                .top_k = TOP_K,
                .phase = 0,
                .logits_addr = 0,
                .sync_addr = 0,
            };
            try g.addDispatch(self.kernels.moe_router, .{ NUM_EXPERTS / 4, S, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&rp0));
        }

        if (S >= 16) {
            const sh_gu_w = kabi.AmdShGateUpWmmaArgs{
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
                .S = S,
            };
            try g.addDispatch(self.kernels.sh_gate_up_wmma, .{ (SHARED_INTER + 63) / 64, (S + 15) / 16, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&sh_gu_w));
        } else if (S == 2) {
            const sh_gu = kabi.Qwen4ShGateUpArgs{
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
            try g.addDispatch(self.kernels.sh_gate_up_s2, .{ SHARED_INTER / 4, 1, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&sh_gu));
        } else {
            const sh_gu = kabi.Qwen4ShGateUpArgs{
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
            try g.addDispatch(self.kernels.sh_gate_up, .{ SHARED_INTER / 4, S, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&sh_gu));
        }
        try self.recordQmm8(g, lw.sh_expert_gate, self.dAddr(self.sl.mixed), self.dAddr(self.sl.sh_egate), 0, 1, DIM, 64, S, 0);
        g.addBarrier();

        const use_io_top8 = (S <= 2 and layer_slot < MAX_TIER_LAYERS);
        const top8_idx_addr = if (use_io_top8)
            self.ioAddr(self.io_layout.layer_top8_idx) + @as(u64, layer_slot) * 2 * TOP_K * 4
        else
            self.dAddr(self.sl.top8_idx);

        const rp1 = kabi.Qwen4MoeRouterArgs{
            .x_addr = self.dAddr(self.sl.router_logits),
            .w_addr = 0,
            .idx_out_addr = top8_idx_addr,
            .w_out_addr = self.dAddr(self.sl.top8_w),
            .dim = S,
            .num_experts = NUM_EXPERTS,
            .top_k = TOP_K,
            .phase = 1,
            .logits_addr = 0,
            .sync_addr = 0,
        };
        try g.addDispatch(self.kernels.moe_router, .{ (S + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&rp1));
        try self.recordQmm8(g, lw.sh_down, self.dAddr(self.sl.sh_mid), self.dAddr(self.sl.sh_out), 0, DIM, SHARED_INTER, 128, S, 0);
        g.addBarrier();

        if (S >= 16) {
            const total_pairs: u32 = S * TOP_K;
            const max_tiles: u32 = @min(total_pairs, @min(NUM_EXPERTS + total_pairs / 32, MAX_MOE_TILES));
            const hist_addr: u64 = if (layer_slot < MAX_TIER_LAYERS)
                self.ioAddr(self.io_layout.layer_exp_hist) + @as(u64, layer_slot) * NUM_EXPERTS * 4
            else
                0;

            const grp = kabi.AmdMoeGroupArgs{
                .idx_addr = top8_idx_addr,
                .tile_expert_addr = self.dAddr(self.sl.moe_tile_expert),
                .tile_count_addr = self.dAddr(self.sl.moe_tile_count),
                .tile_sk_addr = self.dAddr(self.sl.moe_tile_sk),
                .num_tiles_addr = self.dAddr(self.sl.moe_num_tiles),
                .total_pairs = total_pairs,
                .max_tiles = max_tiles,
                .hist_addr = hist_addr,
            };
            try g.addDispatch(self.kernels.moe_group, .{ 1, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&grp));
            g.addBarrier();

            const gu_w = kabi.AmdMoeGateUpWmmaTierArgs{
                .x_addr = self.dAddr(self.sl.mixed),
                .table_addr = lw.expert_table_va,
                .tile_expert_addr = self.dAddr(self.sl.moe_tile_expert),
                .tile_count_addr = self.dAddr(self.sl.moe_tile_count),
                .tile_sk_addr = self.dAddr(self.sl.moe_tile_sk),
                .num_tiles_addr = self.dAddr(self.sl.moe_num_tiles),
                .out_addr = self.dAddr(self.sl.moe_mid),
                .H = MOE_INTER,
                .K = DIM,
                .num_experts = NUM_EXPERTS,
            };
            try g.addDispatch(self.kernels.moe_gate_up_wmma_tier, .{ (MOE_INTER + 63) / 64, max_tiles, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&gu_w));
            g.addBarrier();

            const dn_w = kabi.AmdMoeDownWmmaTierArgs{
                .mid_addr = self.dAddr(self.sl.moe_mid),
                .table_addr = lw.expert_table_va,
                .tile_expert_addr = self.dAddr(self.sl.moe_tile_expert),
                .tile_count_addr = self.dAddr(self.sl.moe_tile_count),
                .tile_sk_addr = self.dAddr(self.sl.moe_tile_sk),
                .num_tiles_addr = self.dAddr(self.sl.moe_num_tiles),
                .out_addr = self.dAddr(self.sl.moe_down_out),
                .M = DIM,
                .K = MOE_INTER,
                .num_experts = NUM_EXPERTS,
            };
            try g.addDispatch(self.kernels.moe_down_wmma_tier, .{ (DIM + 63) / 64, max_tiles, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&dn_w));
            g.addBarrier();

            const comb = kabi.Qwen4MoeCombineArgs{
                .moe_out_addr = self.dAddr(self.sl.moe_down_out),
                .rw_addr = self.dAddr(self.sl.top8_w),
                .sh_out_addr = self.dAddr(self.sl.sh_out),
                .sh_egate_addr = self.dAddr(self.sl.sh_egate),
                .hc_inject_addr = self.dAddr(self.sl.hc_inject),
                .hyper_addr = hyper_addr,
                .M = DIM,
            };
            try g.addDispatch(self.kernels.moe_combine_s, .{ (DIM + 255) / 256, S, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&comb));
            g.addBarrier();
            return;
        }

        const gu_t = kabi.AmdMoeGateUpTierArgs{
            .x_addr = self.dAddr(self.sl.mixed),
            .table_addr = lw.expert_table_va,
            .idx_addr = top8_idx_addr,
            .out_addr = self.dAddr(self.sl.moe_mid),
            .H = MOE_INTER,
            .K = DIM,
            .top_k = TOP_K,
            .group_size = 64,
            .num_experts = NUM_EXPERTS,
        };
        try g.addDispatch(self.kernels.moe_gate_up_tier, .{ MOE_INTER / 4, TOP_K, S }, .{ 128, 1, 1 }, std.mem.asBytes(&gu_t));
        g.addBarrier();

        const dn_t = kabi.AmdMoeDownFusedTierArgs{
            .mid_addr = self.dAddr(self.sl.moe_mid),
            .table_addr = lw.expert_table_va,
            .idx_addr = top8_idx_addr,
            .rw_addr = self.dAddr(self.sl.top8_w),
            .sh_out_addr = self.dAddr(self.sl.sh_out),
            .sh_egate_addr = self.dAddr(self.sl.sh_egate),
            .hc_inject_addr = self.dAddr(self.sl.hc_inject),
            .hyper_addr = hyper_addr,
            .M = DIM,
            .K = MOE_INTER,
            .num_experts = NUM_EXPERTS,
        };
        try g.addDispatch(self.kernels.moe_down_fused_tier, .{ DIM / 4, S, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&dn_t));
        g.addBarrier();
    }

    fn recordAttnQkRope(
        self: *const Qwen4Amd,
        g: *replay.AmdReplayGraph,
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
        const qkr = kabi.Qwen4AttnQkRopeQ8Args{
            .qg_in_addr = qg_addr,
            .k_in_addr = k_addr,
            .v_in_addr = v_addr,
            .q_norm_addr = q_norm,
            .k_norm_addr = k_norm,
            .q_out_addr = q_out_addr,
            .k_cache_addr = ac.k_addr,
            .v_cache_addr = ac.v_addr,
            .k_scale_addr = ac.k_scale_addr,
            .v_scale_addr = ac.v_scale_addr,
            .pos0 = pos0,
            .max_ctx = self.max_ctx,
            .rope_theta = ROPE_THETA,
            .eps = RMS_EPS,
            .pos_addr = pos_addr,
        };
        try g.addDispatch(self.kernels.attn_qk_rope_q8, .{ 20, S, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&qkr));
    }

    fn recordAttnSdpa(
        self: *const Qwen4Amd,
        g: *replay.AmdReplayGraph,
        ac: AttnCacheEntry,
        q_addr: u64,
        qg_addr: u64,
        out_addr: u64,
        pos0: u32,
        S: u32,
        bk: usize,
        pos_addr: u64,
    ) !void {
        const num_splits: u32 = bucketNumSplits(bk, S);
        const use_split = (num_splits > 1);
        var sdpa = kabi.Qwen4AttnSdpaQ8Args{
            .q_addr = q_addr,
            .qg_addr = qg_addr,
            .k_cache_addr = ac.k_addr,
            .v_cache_addr = ac.v_addr,
            .k_scale_addr = ac.k_scale_addr,
            .v_scale_addr = ac.v_scale_addr,
            .out_addr = out_addr,
            .split_addr = self.dAddr(self.sl.attn_split),
            .pos0 = pos0,
            .max_ctx = self.max_ctx,
            .scale = 1.0 / @sqrt(@as(f32, ATTN_HD)),
            .num_splits = num_splits,
            .phase = if (use_split) 1 else 0,
            .pos_addr = pos_addr,
        };
        if (use_split) {
            try g.addDispatch(self.kernels.attn_sdpa_q8, .{ ATTN_NKV, S, num_splits }, .{ 256, 1, 1 }, std.mem.asBytes(&sdpa));
            g.addBarrier();
            sdpa.phase = 2;
            try g.addDispatch(self.kernels.attn_sdpa_q8, .{ ATTN_NH, S, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&sdpa));
        } else {
            try g.addDispatch(self.kernels.attn_sdpa_q8, .{ ATTN_NH, S, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&sdpa));
        }
    }

    fn recordMtpStep(
        self: *const Qwen4Amd,
        g: *replay.AmdReplayGraph,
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
        // 1. Embed affine8 (1 stream -> sl.ple_emb_vram[S, 2048])
        const emb = kabi.Qwen4EmbedAffine8Args{
            .w_addr = self.embed_tokens.w,
            .s_addr = self.embed_tokens.s,
            .b_addr = self.embed_tokens.b,
            .out_bf16 = self.dAddr(self.sl.ple_emb_vram),
            .tok_ids_addr = tok_ids_addr,
            .tok_id = 0,
            .dim = DIM,
            .group_size = 64,
            .tile_count = 1,
            .ple_src_addr = 0,
            .ple_dst_addr = 0,
        };
        try g.addDispatch(self.kernels.embed_affine8, .{ S, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&emb));
        g.addBarrier();

        // 2. Concurrent pre_fc_norm_embedding & pre_fc_norm_hidden
        const ne = kabi.Qwen4MtpPrepArgs{ .a_addr = self.dAddr(self.sl.ple_emb_vram), .b_addr = mtp.pre_fc_norm_embedding, .c_addr = self.dAddr(self.sl.ple_val), .dim = DIM, .eps = RMS_EPS, .mode = 0 };
        const nh = kabi.Qwen4MtpPrepArgs{ .a_addr = hidden_in_addr, .b_addr = mtp.pre_fc_norm_hidden, .c_addr = self.dAddr(self.sl.hc_normed), .dim = HC_DIM, .eps = RMS_EPS, .mode = 0 };
        try g.addDispatch(self.kernels.mtp_prep, .{ S, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&ne));
        try g.addDispatch(self.kernels.mtp_prep, .{ S, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&nh));
        g.addBarrier();

        // 3. Concurrent fc_embedding (S rows) & fc_hidden (S * 4 stream rows)
        try self.recordQmm8(g, mtp.fc_embedding, self.dAddr(self.sl.ple_val), self.dAddr(self.sl.block_out), 0, DIM, DIM, 64, S, 0);
        try self.recordQmm8(g, mtp.fc_hidden, self.dAddr(self.sl.hc_normed), self.dAddr(self.sl.ple_key), 0, DIM, DIM, 64, S * HC_COUNT, 0);
        g.addBarrier();

        // 4. Unit-weight combine into 4 HC streams -> sl.hyper[S, 8192]
        const cb = kabi.Qwen4MtpPrepArgs{ .a_addr = self.dAddr(self.sl.ple_key), .b_addr = self.dAddr(self.sl.block_out), .c_addr = self.dAddr(self.sl.hyper), .dim = DIM, .eps = RMS_EPS, .mode = 1 };
        try g.addDispatch(self.kernels.mtp_prep, .{ DIM / 256, S, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&cb));
        g.addBarrier();

        // 5. MTP Full-Attention layer (mtp.layers.0)
        const lw = mtp.layer;
        const ac = self.mtp_kv_cache;
        try self.recordHcMix(g, lw.attn_hc, self.dAddr(self.sl.hyper), S);
        if (compute_logits) {
            try self.recordQmm8(g, lw.q_proj, self.dAddr(self.sl.mixed), self.dAddr(self.sl.attn_qg), 0, ATTN_QG_DIM, DIM, 64, S, 0);
        }
        try self.recordQmm8(g, lw.k_proj, self.dAddr(self.sl.mixed), self.dAddr(self.sl.attn_k), 0, ATTN_KV_DIM, DIM, 64, S, 0);
        try self.recordQmm8(g, lw.v_proj, self.dAddr(self.sl.mixed), self.dAddr(self.sl.attn_v), 0, ATTN_KV_DIM, DIM, 64, S, 0);
        g.addBarrier();

        try self.recordAttnQkRope(
            g,
            ac,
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
        g.addBarrier();

        if (!compute_logits) return;

        // Only the LAST token (S - 1) needs SDPA, o_proj, MoE, final_mixer, LM Head, and Argmax!
        const last_s: u64 = @as(u64, S - 1);
        const last_h_addr = self.dAddr(self.sl.hyper) + last_s * HC_DIM * 2;

        try self.recordAttnSdpa(
            g,
            ac,
            self.dAddr(self.sl.attn_q) + last_s * ATTN_Q_DIM * 2,
            self.dAddr(self.sl.attn_qg) + last_s * ATTN_QG_DIM * 2,
            self.dAddr(self.sl.attn_out),
            pos0 + (S - 1),
            1,
            bk,
            pos_addr_sdpa,
        );
        g.addBarrier();

        try self.recordQmm8(g, lw.o_proj, self.dAddr(self.sl.attn_out), last_h_addr, self.dAddr(self.sl.hc_inject) + last_s * HC_COUNT * 4, DIM, ATTN_Q_DIM, 64, 1, 4);
        g.addBarrier();

        try self.recordHcMix(g, lw.mlp_hc, last_h_addr, 1);
        try self.recordMoeBlock(g, lw, self.layers.len, last_h_addr, 1);

        // 6. Final HC mixer + 6-bit LM head + 2-stage Argmax -> out_tok_addr
        try self.recordHcMix(g, mtp.final_mixer, last_h_addr, 1);
        const lm = kabi.Qwen4QmmAffine6Args{
            .x_addr = self.dAddr(self.sl.mixed),
            .w_addr = self.lm_head.w,
            .s_addr = self.lm_head.s,
            .b_addr = self.lm_head.b,
            .y_addr = self.dAddr(self.sl.mtp_logits_bf16),
            .M = VOCAB,
            .K = DIM,
            .group_size = 64,
            .S = 1,
        };
        try g.addDispatch(self.kernels.qmm_affine6, .{ (VOCAB + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&lm));
        g.addBarrier();

        const am0 = kabi.Qwen4ArgmaxFastArgs{
            .logits_bf16 = self.dAddr(self.sl.mtp_logits_bf16),
            .part_val_addr = self.dAddr(self.sl.argmax_part_val),
            .part_idx_addr = self.dAddr(self.sl.argmax_part_idx),
            .out_tok_addr = out_tok_addr,
            .out_val_addr = 0,
            .cand_cnt_addr = 0,
            .vocab_size = VOCAB,
            .phase = 0,
        };
        try g.addDispatch(self.kernels.argmax_fast, .{ 64, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&am0));
        g.addBarrier();
        var am1 = am0;
        am1.phase = 1;
        try g.addDispatch(self.kernels.argmax_fast, .{ 1, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&am1));
    }

    fn recordPrefillMtpObserve(
        self: *const Qwen4Amd,
        g: *replay.AmdReplayGraph,
        S: u32,
        is_first: bool,
        bk: usize,
        mtp_pos_addr: u64,
    ) !void {
        g.addBarrier();
        if (!is_first) {
            const cp_tail = kabi.Qwen4MtpPrepArgs{
                .a_addr = self.dAddr(self.sl.mtp_prev_tail),
                .b_addr = 0,
                .c_addr = self.dAddr(self.sl.mtp_hidden_in),
                .dim = HC_DIM,
                .eps = 0.0,
                .mode = 2,
            };
            try g.addDispatch(self.kernels.mtp_prep, .{ HC_DIM / 256, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&cp_tail));
        }
        if (S > 1) {
            const shift: u64 = if (!is_first) 1 else 0;
            const cp_mid = kabi.Qwen4MtpPrepArgs{
                .a_addr = self.dAddr(self.sl.hyper),
                .b_addr = 0,
                .c_addr = self.dAddr(self.sl.mtp_hidden_in) + shift * HC_DIM * 2,
                .dim = HC_DIM * (S - 1),
                .eps = 0.0,
                .mode = 2,
            };
            try g.addDispatch(self.kernels.mtp_prep, .{ (HC_DIM * (S - 1)) / 256, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&cp_mid));
        }
        g.addBarrier();
        const cp_save = kabi.Qwen4MtpPrepArgs{
            .a_addr = self.dAddr(self.sl.hyper) + @as(u64, S - 1) * HC_DIM * 2,
            .b_addr = 0,
            .c_addr = self.dAddr(self.sl.mtp_prev_tail),
            .dim = HC_DIM,
            .eps = 0.0,
            .mode = 2,
        };
        try g.addDispatch(self.kernels.mtp_prep, .{ HC_DIM / 256, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&cp_save));

        const obs_count: u32 = if (is_first) (S - 1) else S;
        if (obs_count > 0) {
            const obs_tok_addr = self.ioAddr(self.io_layout.tok_ids) + (if (is_first) @as(u64, 4) else @as(u64, 0));
            try self.recordMtpStep(
                g,
                self.mtp.?,
                obs_tok_addr,
                self.dAddr(self.sl.mtp_hidden_in),
                obs_count,
                0,
                bk,
                0,
                false,
                mtp_pos_addr,
                0,
            );
        }
    }

    fn recordForward(self: *const Qwen4Amd, g: *replay.AmdReplayGraph, S: u32, bk: usize, gdn_bank: u1, compute_head: bool, spec_verify_mtp: bool) !void {
        const pos_ctrl_addr = self.ioAddr(self.io_layout.step_ctrl);
        const mtp_pos_qk_addr = pos_ctrl_addr + 64;
        const mtp_pos_sdpa_addr = pos_ctrl_addr + 128;

        // 1. Embed affine8 + 4x HC tile (+ optional PLE staging)
        const emb = kabi.Qwen4EmbedAffine8Args{
            .w_addr = self.embed_tokens.w,
            .s_addr = self.embed_tokens.s,
            .b_addr = self.embed_tokens.b,
            .out_bf16 = self.dAddr(self.sl.hyper),
            .tok_ids_addr = self.ioAddr(self.io_layout.tok_ids),
            .tok_id = 0,
            .dim = DIM,
            .group_size = 64,
            .tile_count = HC_COUNT,
            .ple_src_addr = if (self.ple_table != null) self.ioAddr(self.io_layout.ple_emb) else 0,
            .ple_dst_addr = if (self.ple_table != null) self.dAddr(self.sl.ple_emb_vram) else 0,
        };
        try g.addDispatch(self.kernels.embed_affine8, .{ S, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&emb));
        g.addBarrier();

        const alt_bank: u1 = gdn_bank ^ 1;

        // 2. Decoder layers (full 40 layers or active slice)
        for (self.layers, 0..) |lw, layer_slot| {
            if (lw.has_ple and self.ple_table != null) {
                try self.recordQmm8(g, self.ple.key_proj, self.dAddr(self.sl.ple_emb_vram), self.dAddr(self.sl.ple_key), 0, HC_DIM, DIM, 64, S, 0);
                try self.recordQmm8(g, self.ple.value_proj, self.dAddr(self.sl.ple_emb_vram), self.dAddr(self.sl.ple_val), 0, DIM, DIM, 64, S, 0);
                g.addBarrier();

                const pg = kabi.Qwen4PlePostArgs{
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
                try g.addDispatch(self.kernels.ple_gate, .{ HC_COUNT, S, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&pg));
                g.addBarrier();

                const pc = kabi.Qwen4PlePostArgs{
                    .a_addr = self.dAddr(self.sl.ple_conv_in),
                    .b_addr = self.dAddr(self.sl.ple_gated),
                    .c_addr = self.dAddr(self.sl.hyper),
                    .d_addr = self.ple.conv1d_w,
                    .e_addr = self.dAddr(self.sl.ple_conv_state),
                    .f_addr = if (spec_verify_mtp) self.dAddr(self.sl.ple_conv_hist) else 0,
                    .g_addr = 0,
                    .h_addr = 0,
                    .dim = HC_DIM,
                    .S = S,
                    .eps = RMS_EPS,
                    .mode = 1,
                };
                try g.addDispatch(self.kernels.ple_conv, .{ (HC_DIM + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&pc));
                g.addBarrier();
            }

            // A. Attention/GDN HC Mix
            try self.recordHcMix(g, lw.attn_hc, self.dAddr(self.sl.hyper), S);

            // B. Token Mixer
            if (!lw.is_full_attn) {
                const gc = self.gdn_caches[lw.gdn_slot];
                const qkv_silu_addr = if (spec_verify_mtp) gc.spec_qkv_addr else self.dAddr(self.sl.gdn_qkv_silu);
                const a_addr = if (spec_verify_mtp) gc.spec_a_addr else self.dAddr(self.sl.gdn_a);
                const b_addr = if (spec_verify_mtp) gc.spec_b_addr else self.dAddr(self.sl.gdn_b);

                try self.recordQmm8(g, lw.in_proj_qkv, self.dAddr(self.sl.mixed), self.dAddr(self.sl.gdn_qkv), 0, GDN_CONV_DIM, DIM, 64, S, 0);
                try self.recordQmm8(g, lw.in_proj_a, self.dAddr(self.sl.mixed), a_addr, 0, GDN_NV, DIM, 64, S, 0);
                try self.recordQmm8(g, lw.in_proj_b, self.dAddr(self.sl.mixed), b_addr, 0, GDN_NV, DIM, 64, S, 0);
                g.addBarrier();

                const cv = kabi.Qwen4GdnConvArgs{
                    .x_addr = self.dAddr(self.sl.gdn_qkv),
                    .state_addr = gc.conv_addr,
                    .w_addr = lw.gdn_conv_w,
                    .out_addr = qkv_silu_addr,
                    .hist_addr = if (spec_verify_mtp) gc.hist_addr else 0,
                    .C = GDN_CONV_DIM,
                    .key_dim = GDN_KEY_DIM,
                    .S = S,
                    .eps = RMS_EPS,
                    .mode = 2,
                };
                try g.addDispatch(self.kernels.gdn_conv, .{ 64, 1, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&cv));
                g.addBarrier();

                const cur_st = self.gdnStateAddrFor(gc, gdn_bank);
                const out_st = if (spec_verify_mtp) self.gdnStateAddrFor(gc, alt_bank) else cur_st;
                // Overlap `in_proj_z` with `gdn_delta` (`flags=3` skips reading `gdn_z`; `rmsnorm_gated` consumes both after barrier!)
                const dl = kabi.Qwen4GdnDeltaArgs{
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
                    .sync_addr = 0,
                    .S = S,
                    .flags = 3,
                    .eps = RMS_EPS,
                };
                try g.addDispatch(self.kernels.gdn_delta, .{ GDN_DV / 16, GDN_NV, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&dl));
                try self.recordQmm8(g, lw.in_proj_z, self.dAddr(self.sl.mixed), self.dAddr(self.sl.gdn_z), 0, GDN_VAL_DIM, DIM, 64, S, 0);
                g.addBarrier();

                const rn = kabi.Qwen4RmsNormGatedArgs{
                    .x_addr = self.dAddr(self.sl.gdn_y),
                    .z_addr = self.dAddr(self.sl.gdn_z),
                    .w_addr = lw.gdn_norm_w,
                    .out_addr = self.dAddr(self.sl.gdn_norm_out),
                    .eps = RMS_EPS,
                };
                try g.addDispatch(self.kernels.rmsnorm_gated, .{ GDN_NV, S, 1 }, .{ 32, 1, 1 }, std.mem.asBytes(&rn));
                g.addBarrier();

                try self.recordQmm8(g, lw.out_proj_gdn, self.dAddr(self.sl.gdn_norm_out), self.dAddr(self.sl.hyper), self.dAddr(self.sl.hc_inject), DIM, GDN_VAL_DIM, 64, S, 4);
                g.addBarrier();
            } else {
                const ac = self.attn_caches[lw.attn_slot];
                try self.recordQmm8(g, lw.q_proj, self.dAddr(self.sl.mixed), self.dAddr(self.sl.attn_qg), 0, ATTN_QG_DIM, DIM, 64, S, 0);
                try self.recordQmm8(g, lw.k_proj, self.dAddr(self.sl.mixed), self.dAddr(self.sl.attn_k), 0, ATTN_KV_DIM, DIM, 64, S, 0);
                try self.recordQmm8(g, lw.v_proj, self.dAddr(self.sl.mixed), self.dAddr(self.sl.attn_v), 0, ATTN_KV_DIM, DIM, 64, S, 0);
                g.addBarrier();

                try self.recordAttnQkRope(g, ac, self.dAddr(self.sl.attn_qg), self.dAddr(self.sl.attn_k), self.dAddr(self.sl.attn_v), lw.q_norm, lw.k_norm, self.dAddr(self.sl.attn_q), 0, S, pos_ctrl_addr);
                g.addBarrier();

                try self.recordAttnSdpa(g, ac, self.dAddr(self.sl.attn_q), self.dAddr(self.sl.attn_qg), self.dAddr(self.sl.attn_out), 0, S, bk, pos_ctrl_addr);
                g.addBarrier();

                try self.recordQmm8(g, lw.o_proj, self.dAddr(self.sl.attn_out), self.dAddr(self.sl.hyper), self.dAddr(self.sl.hc_inject), DIM, ATTN_Q_DIM, 64, S, 4);
                g.addBarrier();
            }

            // C. MLP HC Mix
            try self.recordHcMix(g, lw.mlp_hc, self.dAddr(self.sl.hyper), S);

            // D. Tiered Sparse MoE + Shared Expert (Zero Host Roundtrip!)
            try self.recordMoeBlock(g, lw, layer_slot, self.dAddr(self.sl.hyper), S);
        }

        if (!compute_head) return;

        if (spec_verify_mtp and S == 2) {
            // 3a. Fused S=2 Verify + Speculative MTP Draft 1 (ONE SINGLE DOORBELL!)
            try self.recordHcMix(g, self.final_mixer, self.dAddr(self.sl.hyper), 2);

            const lm2 = kabi.Qwen4QmmAffine6Args{
                .x_addr = self.dAddr(self.sl.mixed),
                .w_addr = self.lm_head.w,
                .s_addr = self.lm_head.s,
                .b_addr = self.lm_head.b,
                .y_addr = self.dAddr(self.sl.logits_bf16),
                .M = VOCAB,
                .K = DIM,
                .group_size = 64,
                .S = 2,
            };
            try g.addDispatch(self.kernels.qmm_affine6_s2, .{ (VOCAB + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&lm2));

            // Concurrently with LM Head, snapshot trunk hyper[0..2] -> mtp_hidden_in[0..2]
            const cp_h = kabi.Qwen4MtpPrepArgs{
                .a_addr = self.dAddr(self.sl.hyper),
                .b_addr = 0,
                .c_addr = self.dAddr(self.sl.mtp_hidden_in),
                .dim = HC_DIM * 2,
                .eps = 0.0,
                .mode = 2,
            };
            try g.addDispatch(self.kernels.mtp_prep, .{ (HC_DIM * 2) / 256, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&cp_h));
            g.addBarrier();

            const am0 = kabi.Qwen4ArgmaxFastArgs{
                .logits_bf16 = self.dAddr(self.sl.logits_bf16),
                .part_val_addr = self.dAddr(self.sl.argmax_part_val),
                .part_idx_addr = self.dAddr(self.sl.argmax_part_idx),
                .out_tok_addr = self.ioAddr(self.io_layout.out_tok),
                .out_val_addr = self.ioAddr(self.io_layout.out_val),
                .cand_cnt_addr = 0,
                .vocab_size = VOCAB,
                .phase = 0,
            };
            try g.addDispatch(self.kernels.argmax_fast, .{ 64, 2, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&am0));
            g.addBarrier();

            var am1 = am0;
            am1.phase = 1;
            am1.cand_cnt_addr = self.dAddr(self.sl.cand_cnt);
            try g.addDispatch(self.kernels.argmax_fast, .{ 1, 2, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&am1));
            g.addBarrier();

            // Build speculative seed tokens [tok_ids[1], out_tok[1]] AND compact temperature candidates concurrently!
            const mk_toks = kabi.Qwen4MtpPrepArgs{
                .a_addr = self.ioAddr(self.io_layout.tok_ids),
                .b_addr = self.ioAddr(self.io_layout.out_tok),
                .c_addr = self.dAddr(self.sl.mtp_tok_ids),
                .dim = 2,
                .eps = 0.0,
                .mode = 3,
            };
            try g.addDispatch(self.kernels.mtp_prep, .{ 1, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&mk_toks));

            const cc = kabi.Qwen4CandCompactArgs{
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
            try g.addDispatch(self.kernels.cand_compact, .{ 64, 2, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&cc));
            g.addBarrier();

            if (self.mtp) |mtp| {
                try self.recordMtpStep(
                    g,
                    mtp,
                    self.dAddr(self.sl.mtp_tok_ids),
                    self.dAddr(self.sl.mtp_hidden_in),
                    2,
                    0,
                    bk,
                    self.ioAddr(self.io_layout.mtp_draft_toks),
                    true,
                    mtp_pos_qk_addr,
                    mtp_pos_sdpa_addr,
                );
            }
            return;
        }

        // 3b. Final HC Mixer + 6-bit LM Head + 2-stage Argmax on LAST token (s = S - 1) ONLY!
        const last_hyper = self.dAddr(self.sl.hyper) + @as(u64, S - 1) * HC_DIM * 2;
        try self.recordHcMix(g, self.final_mixer, last_hyper, 1);

        const lm = kabi.Qwen4QmmAffine6Args{
            .x_addr = self.dAddr(self.sl.mixed),
            .w_addr = self.lm_head.w,
            .s_addr = self.lm_head.s,
            .b_addr = self.lm_head.b,
            .y_addr = self.dAddr(self.sl.logits_bf16),
            .M = VOCAB,
            .K = DIM,
            .group_size = 64,
            .S = 1,
        };
        try g.addDispatch(self.kernels.qmm_affine6, .{ (VOCAB + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&lm));
        g.addBarrier();

        const am0 = kabi.Qwen4ArgmaxFastArgs{
            .logits_bf16 = self.dAddr(self.sl.logits_bf16),
            .part_val_addr = self.dAddr(self.sl.argmax_part_val),
            .part_idx_addr = self.dAddr(self.sl.argmax_part_idx),
            .out_tok_addr = self.ioAddr(self.io_layout.out_tok),
            .out_val_addr = self.ioAddr(self.io_layout.out_val),
            .cand_cnt_addr = 0,
            .vocab_size = VOCAB,
            .phase = 0,
        };
        try g.addDispatch(self.kernels.argmax_fast, .{ 64, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&am0));
        g.addBarrier();

        var am1 = am0;
        am1.phase = 1;
        am1.cand_cnt_addr = self.dAddr(self.sl.cand_cnt);
        try g.addDispatch(self.kernels.argmax_fast, .{ 1, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&am1));
        g.addBarrier();

        const cc = kabi.Qwen4CandCompactArgs{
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
        try g.addDispatch(self.kernels.cand_compact, .{ 64, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&cc));
    }

    fn prepareHostInputsStaged(self: *Qwen4Amd, tokens: []const u32, pos0: u32, mtp_pos0: u32) [2]u32 {
        const io_base = self.io_buf.host_ptr.?;
        const tok_dst: [*]u32 = @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.tok_ids))));
        const ctrl_dst: [*]u32 = @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.step_ctrl))));
        const ple_dst: [*]u16 = @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.ple_emb))));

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
        if (self.ple_table) |*pt| {
            for (tokens, 0..) |t, ci| {
                next_prev = pt.lookupSingle(t, next_prev, ple_dst + ci * DIM);
            }
        } else {
            for (tokens) |t| {
                next_prev = .{ next_prev[1], t };
            }
        }
        asm volatile ("sfence" ::: .{ .memory = true });
        return next_prev;
    }

    fn releaseScratchGraph(self: *Qwen4Amd) !void {
        if (self.scratch_graph) |*g| {
            try g.deinitChecked(self.dev);
            self.scratch_graph = null;
        }
    }

    /// Execute one token step via a cached 1-doorbell `AmdReplayGraph`!
    pub fn stepOne(self: *Qwen4Amd, tok: u32) !StepResult {
        return self.stepOneInner(tok, true);
    }

    fn stepOneInner(self: *Qwen4Amd, tok: u32, compute_head: bool) !StepResult {
        if (self.poisoned) return error.ModelPoisoned;
        if (self.dev.queue.hasStickyFault()) return error.DeviceFaulted;
        if (self.mtp_verify_pending) return error.MtpVerifyPending;
        if (tok >= VOCAB) return error.InvalidTokenId;
        if (self.pos >= self.max_ctx) return error.ContextFull;

        errdefer self.poisoned = true;
        const bk = splitBucket(self.pos);
        const bank = self.gdn_state_buf_idx;
        const slot_arr = if (compute_head) &self.s1_graphs[bank] else &self.s1_nohead_graphs[bank];
        if (slot_arr[bk] == null) {
            var g = replay.AmdReplayGraph.init(self.allocator);
            errdefer g.deinit(self.dev);
            try self.recordForward(&g, 1, bk, bank, compute_head, false);
            try g.compile(self.dev);
            slot_arr[bk] = g;
        }

        const toks = [_]u32{tok};
        const next_prev = self.prepareHostInputsStaged(&toks, self.pos, self.mtp_pos);

        const g = &slot_arr[bk].?;
        try g.submitAndWait(&self.dev.queue, 0, STEP_TIMEOUT_NS);

        self.mtp_ready = false;
        self.mtp_redraft_ready = false;
        if (!compute_head) {
            self.ple_prev_toks = next_prev;
            self.pos += 1;
            self.logits_valid = false;
            return .{ .next_tok = 0, .max_logit = 0.0, .dispatches = @intCast(g.templates.len) };
        }

        asm volatile ("lfence" ::: .{ .memory = true });
        self.updateDecodeHotPool(1, false);
        const io_base = self.io_buf.host_ptr.?;
        const out_tok_ptr: *const u32 = @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.out_tok))));
        const out_val_ptr: *const f32 = @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.out_val))));
        const next_tok = out_tok_ptr.*;
        const max_logit = out_val_ptr.*;
        if (next_tok >= VOCAB or !std.math.isFinite(max_logit)) return error.InvalidModelOutput;

        self.ple_prev_toks = next_prev;
        self.pos += 1;
        self.logits_valid = true;
        return .{
            .next_tok = next_tok,
            .max_logit = max_logit,
            .dispatches = @intCast(g.templates.len),
        };
    }

    pub fn prefill(self: *Qwen4Amd, tokens: []const u32) !StepResult {
        return self.prefillInner(tokens, false);
    }

    pub fn prefillForMtp(self: *Qwen4Amd, tokens: []const u32) !StepResult {
        if (self.mtp == null) return error.MtpNotLoaded;
        return self.prefillInner(tokens, true);
    }

    fn prefillInner(self: *Qwen4Amd, tokens: []const u32, observe_mtp: bool) !StepResult {
        if (self.poisoned) return error.ModelPoisoned;
        if (self.dev.queue.hasStickyFault()) return error.DeviceFaulted;
        if (self.mtp_verify_pending) return error.MtpVerifyPending;
        if (tokens.len == 0) return error.EmptyPrompt;
        if (self.pos + tokens.len > self.max_ctx) return error.ContextFull;
        if (observe_mtp) {
            if (self.pos == 0) {
                if (self.mtp_pos != 0) return error.MtpStateDesync;
                if (tokens.len - 1 > self.max_ctx) return error.ContextFull;
            } else {
                if (!self.mtp_ready or self.mtp_pos + 1 != self.pos) return error.MtpStateDesync;
                if (self.mtp_pos + tokens.len > self.max_ctx) return error.ContextFull;
            }
        }
        // Prevalidate EVERY token before mutating recurrent/KV state!
        for (tokens) |t| {
            if (t >= VOCAB) return error.InvalidTokenId;
        }
        if (tokens.len == 1 and !observe_mtp) return self.stepOne(tokens[0]);

        self.mtp_ready = false;
        self.mtp_redraft_ready = false;
        errdefer self.poisoned = true;
        const io_base = self.io_buf.host_ptr orelse return error.HostMappingMissing;
        self.zeroPrefillHist();

        var off: usize = 0;
        var res: StepResult = .{ .next_tok = 0, .max_logit = 0.0, .dispatches = 0 };
        while (off < tokens.len) {
            const rem = tokens.len - off;
            const take: usize = @min(rem, MAX_BATCH);
            const is_first = (self.pos == 0 and off == 0);
            const is_last = (off + take == tokens.len);
            const chunk = tokens[off .. off + take];
            const S: u32 = @intCast(take);
            const bk = splitBucket(self.pos + S - 1);
            const bank = self.gdn_state_buf_idx;

            if (S == 1 and !observe_mtp) {
                res = try self.stepOneInner(chunk[0], is_last);
                off += 1;
                continue;
            }

            const next_prev = self.prepareHostInputsStaged(chunk, self.pos, self.mtp_pos);

            var dispatches: u32 = 0;
            if (S == MAX_BATCH and bucketNumSplits(bk, MAX_BATCH) == 1) {
                const lidx: usize = if (is_last) 1 else 0;
                if (!observe_mtp) {
                    if (self.prefill_batch_graphs[bank][lidx] == null) {
                        var g = replay.AmdReplayGraph.init(self.allocator);
                        errdefer g.deinit(self.dev);
                        try self.recordForward(&g, MAX_BATCH, 0, bank, is_last, false);
                        try g.compile(self.dev);
                        self.prefill_batch_graphs[bank][lidx] = g;
                    }
                    const g = &self.prefill_batch_graphs[bank][lidx].?;
                    dispatches = @intCast(g.templates.len);
                    try g.submitAndWait(&self.dev.queue, 0, STEP_TIMEOUT_NS);
                } else {
                    const fidx: usize = if (is_first) 1 else 0;
                    if (self.prefill_batch_mtp_graphs[bank][fidx][lidx] == null) {
                        var g = replay.AmdReplayGraph.init(self.allocator);
                        errdefer g.deinit(self.dev);
                        try self.recordForward(&g, MAX_BATCH, 0, bank, is_last, false);
                        try self.recordPrefillMtpObserve(&g, MAX_BATCH, is_first, 0, self.ioAddr(self.io_layout.step_ctrl) + 64);
                        try g.compile(self.dev);
                        self.prefill_batch_mtp_graphs[bank][fidx][lidx] = g;
                    }
                    const g = &self.prefill_batch_mtp_graphs[bank][fidx][lidx].?;
                    dispatches = @intCast(g.templates.len);
                    try g.submitAndWait(&self.dev.queue, 0, STEP_TIMEOUT_NS);
                }
            } else {
                try self.releaseScratchGraph();
                var g = replay.AmdReplayGraph.init(self.allocator);
                var g_owned = true;
                errdefer if (g_owned) g.deinit(self.dev);
                try self.recordForward(&g, S, bk, bank, is_last, false);
                if (observe_mtp) {
                    try self.recordPrefillMtpObserve(&g, S, is_first, bk, self.ioAddr(self.io_layout.step_ctrl) + 64);
                }
                try g.compile(self.dev);
                dispatches = @intCast(g.templates.len);
                self.scratch_graph = g;
                g_owned = false;
                try self.scratch_graph.?.submitAndWait(&self.dev.queue, 0, STEP_TIMEOUT_NS);
                try self.releaseScratchGraph();
            }

            self.ple_prev_toks = next_prev;
            self.pos += S;
            if (observe_mtp) {
                self.mtp_pos += if (is_first) (S - 1) else S;
            }
            if (is_last) {
                asm volatile ("lfence" ::: .{ .memory = true });
                const out_tok_ptr: *const u32 = @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.out_tok))));
                const out_val_ptr: *const f32 = @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.out_val))));
                const next_tok = out_tok_ptr.*;
                const max_logit = out_val_ptr.*;
                if (next_tok >= VOCAB or !std.math.isFinite(max_logit)) return error.InvalidModelOutput;
                self.logits_valid = true;
                res = .{ .next_tok = next_tok, .max_logit = max_logit, .dispatches = dispatches };
            } else {
                self.logits_valid = false;
            }
            off += take;
        }
        if (observe_mtp) self.mtp_ready = true;
        if (tokens.len >= 16) self.applyPrefillHistPromotions(2400);
        return res;
    }

    /// Generate the initial MTP draft token after `prefillForMtp` using `(mtp_prev_tail, anchor)`!
    pub fn mtpDraftInitial(self: *Qwen4Amd, anchor: u32) !u32 {
        if (self.poisoned) return error.ModelPoisoned;
        if (self.isDeviceFaulted() or !self.dev.queue.isIdle()) return error.DeviceFaulted;
        if (self.mtp_verify_pending) return error.MtpVerifyPending;
        const mtp = self.mtp orelse return error.MtpNotLoaded;
        if (!self.mtp_ready or self.pos == 0 or self.mtp_pos + 1 != self.pos) return error.MtpStateDesync;
        if (anchor >= VOCAB) return error.InvalidTokenId;
        if (self.mtp_pos >= self.max_ctx) return error.ContextFull;

        self.mtp_ready = false;
        self.mtp_redraft_ready = false;
        errdefer self.poisoned = true;
        const io_base = self.io_buf.host_ptr orelse return error.HostMappingMissing;
        self.zeroPrefillHist();
        const tok_dst: [*]u32 = @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.tok_ids))));
        const ctrl_dst: [*]u32 = @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.step_ctrl))));
        tok_dst[0] = anchor;
        ctrl_dst[48] = self.mtp_pos;
        asm volatile ("sfence" ::: .{ .memory = true });

        const bk = splitBucket(self.mtp_pos);
        const pos_addr = self.ioAddr(self.io_layout.step_ctrl) + 192;
        if (self.mtp_draft_init_graphs[bk] == null) {
            var g = replay.AmdReplayGraph.init(self.allocator);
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
            try g.compile(self.dev);
            self.mtp_draft_init_graphs[bk] = g;
        }
        try self.mtp_draft_init_graphs[bk].?.submitAndWait(&self.dev.queue, 0, STEP_TIMEOUT_NS);

        asm volatile ("lfence" ::: .{ .memory = true });
        const draft_ptr: *const u32 = @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.mtp_draft_toks))));
        if (draft_ptr.* >= VOCAB) return error.InvalidModelOutput;
        self.mtp_pos += 1;
        return draft_ptr.*;
    }

    /// 1-Submit Fused Speculative Verify (`[anchor, draft]`) + Next-Round MTP Draft 1!
    /// Caller MUST call either `commitFastAccept(pos0)` OR `mtpRollbackAndDraft(pos0, tok0, draft_next)`!
    pub fn stepVerifyAndDraft(self: *Qwen4Amd, anchor: u32, draft: u32) !VerifyDraftResult {
        if (self.poisoned) return error.ModelPoisoned;
        if (self.isDeviceFaulted() or !self.dev.queue.isIdle()) return error.DeviceFaulted;
        if (self.mtp == null) return error.MtpNotLoaded;
        if (self.mtp_verify_pending) return error.MtpVerifyAlreadyPending;
        if (self.mtp_pos != self.pos) return error.MtpPositionDesync;
        if (self.pos + 2 > self.max_ctx or self.mtp_pos + 2 > self.max_ctx) return error.ContextFull;
        if (anchor >= VOCAB or draft >= VOCAB) return error.InvalidTokenId;

        self.mtp_redraft_ready = false;
        self.logits_valid = false;
        const toks = [_]u32{ anchor, draft };
        const next_prev = self.prepareHostInputsStaged(&toks, self.pos, self.mtp_pos);
        const bk = splitBucket(self.pos + 1);
        const bank = self.gdn_state_buf_idx;

        errdefer self.poisoned = true;
        if (self.s2_mtp_graphs[bank][bk] == null) {
            var g = replay.AmdReplayGraph.init(self.allocator);
            errdefer g.deinit(self.dev);
            try self.recordForward(&g, 2, bk, bank, true, true);
            try g.compile(self.dev);
            self.s2_mtp_graphs[bank][bk] = g;
        }
        const g = &self.s2_mtp_graphs[bank][bk].?;
        try g.submitAndWait(&self.dev.queue, 0, STEP_TIMEOUT_NS);

        asm volatile ("lfence" ::: .{ .memory = true });
        self.updateDecodeHotPool(2, self.mtp != null);
        const io_base = self.io_buf.host_ptr orelse return error.HostMappingMissing;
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
            .dispatches = @intCast(g.templates.len),
        };
    }

    /// O(1) zero-GPU-cost commit on speculative ACCEPT (`tok0 == draft`)!
    pub fn commitFastAccept(self: *Qwen4Amd, pos0: u32) void {
        if (self.mtp == null or !self.mtp_verify_pending or pos0 != self.mtp_pending_pos0 or self.gdn_state_buf_idx != self.mtp_pending_bank) {
            self.poisoned = true;
            return;
        }
        self.mtp_verify_pending = false;
        self.gdn_state_buf_idx ^= 1;
        self.pos = pos0 + 2;
        self.mtp_pos = pos0 + 2;
        self.mtp_redraft_ready = true;
    }

    /// Single-submit GPU rollback + keep=1 GDN commit + fresh MTP draft on speculative REJECT (`tok0 != draft`)!
    pub fn mtpRollbackAndDraft(self: *Qwen4Amd, pos0: u32, bonus_tok: u32, draft_next: bool) !u32 {
        if (self.poisoned) return error.ModelPoisoned;
        if (self.isDeviceFaulted() or !self.dev.queue.isIdle()) return error.DeviceFaulted;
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
        // 1. Rewind host PLE prev tokens to keep = 1
        self.ple_prev_toks[0] = self.ple_tok_hist[1];
        self.ple_prev_toks[1] = self.ple_tok_hist[2];

        const io_base = self.io_buf.host_ptr orelse return error.HostMappingMissing;
        const tok_dst: [*]u32 = @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.tok_ids))));
        const ctrl_dst: [*]u32 = @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.step_ctrl))));
        tok_dst[0] = bonus_tok;
        ctrl_dst[48] = pos0; // dynamic rollback MTP position (+192B into step_ctrl)
        asm volatile ("sfence" ::: .{ .memory = true });

        const bank = self.gdn_state_buf_idx;
        const bk = splitBucket(pos0);
        const d_idx: usize = if (draft_next) 1 else 0;
        const rb_pos_addr = self.ioAddr(self.io_layout.step_ctrl) + 192;

        if (self.rollback_graphs[bank][bk][d_idx] == null) {
            var g = replay.AmdReplayGraph.init(self.allocator);
            errdefer g.deinit(self.dev);

            // 2. Rewind PLE conv state (if active) & all GDN conv states + keep=1 GDN delta commit!
            if (self.ple_table != null) {
                const ple_rw = kabi.Qwen4MtpPrepArgs{
                    .a_addr = self.dAddr(self.sl.ple_conv_hist) + @as(u64, HC_DIM) * 2,
                    .b_addr = 0,
                    .c_addr = self.dAddr(self.sl.ple_conv_state),
                    .dim = 9 * HC_DIM,
                    .eps = 0.0,
                    .mode = 2,
                };
                try g.addDispatch(self.kernels.mtp_prep, .{ (9 * HC_DIM) / 256, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&ple_rw));
            }

            for (self.layers) |lw| {
                if (lw.is_full_attn) continue;
                const gc = self.gdn_caches[lw.gdn_slot];
                const gdn_rw = kabi.Qwen4MtpPrepArgs{
                    .a_addr = gc.hist_addr + @as(u64, GDN_CONV_DIM) * 2,
                    .b_addr = 0,
                    .c_addr = gc.conv_addr,
                    .dim = 3 * GDN_CONV_DIM,
                    .eps = 0.0,
                    .mode = 2,
                };
                try g.addDispatch(self.kernels.mtp_prep, .{ (3 * GDN_CONV_DIM) / 256, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&gdn_rw));

                const cur_st = self.gdnStateAddrFor(gc, bank);
                const dl = kabi.Qwen4GdnDeltaArgs{
                    .qkv_addr = gc.spec_qkv_addr,
                    .a_addr = gc.spec_a_addr,
                    .b_addr = gc.spec_b_addr,
                    .A_log_addr = lw.gdn_A_log,
                    .dt_bias_addr = lw.gdn_dt_bias,
                    .state_addr = cur_st,
                    .state_out_addr = cur_st,
                    .y_addr = 0,
                    .S = 1,
                    .flags = 2,
                    .eps = RMS_EPS,
                };
                try g.addDispatch(self.kernels.gdn_delta, .{ GDN_DV / 16, GDN_NV, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&dl));
            }

            // 3. Concurrently run 1-layer MTP step on (bonus_tok, mtp_hidden_in[0]) at dynamic pos0!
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

            try g.compile(self.dev);
            self.rollback_graphs[bank][bk][d_idx] = g;
        }
        const g = &self.rollback_graphs[bank][bk][d_idx].?;
        try g.submitAndWait(&self.dev.queue, 0, STEP_TIMEOUT_NS);

        self.pos = pos0 + 1;
        self.mtp_pos = pos0 + 1;
        if (!draft_next) return 0;

        asm volatile ("lfence" ::: .{ .memory = true });
        const draft_ptr: *const u32 = @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.mtp_draft_toks))));
        if (draft_ptr.* >= VOCAB) return error.InvalidModelOutput;
        return draft_ptr.*;
    }

    /// Re-run 1-layer MTP draft at `mtp_pos_target` using `mtp_hidden_in[1]` when temperature
    /// sampling picked `sampled_tok1 != vr.tok1` on an accepted speculative round!
    pub fn mtpRedraftSlot1(self: *Qwen4Amd, mtp_pos_target: u32, sampled_tok1: u32) !u32 {
        if (self.poisoned) return error.ModelPoisoned;
        if (self.isDeviceFaulted() or !self.dev.queue.isIdle()) return error.DeviceFaulted;
        if (self.mtp_verify_pending) return error.MtpVerifyPending;
        const mtp = self.mtp orelse return error.MtpNotLoaded;
        if (!self.mtp_redraft_ready or self.mtp_pos == 0 or mtp_pos_target != self.mtp_pos - 1) return error.MtpStateDesync;
        if (sampled_tok1 >= VOCAB) return error.InvalidTokenId;
        if (mtp_pos_target >= self.max_ctx) return error.ContextFull;

        self.mtp_redraft_ready = false;
        errdefer self.poisoned = true;
        const io_base = self.io_buf.host_ptr orelse return error.HostMappingMissing;
        const tok_dst: [*]u32 = @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.tok_ids))));
        const ctrl_dst: [*]u32 = @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.step_ctrl))));
        tok_dst[0] = sampled_tok1;
        ctrl_dst[48] = mtp_pos_target;
        asm volatile ("sfence" ::: .{ .memory = true });

        const bk = splitBucket(mtp_pos_target);
        const pos_addr = self.ioAddr(self.io_layout.step_ctrl) + 192;
        if (self.mtp_redraft_graphs[bk] == null) {
            var g = replay.AmdReplayGraph.init(self.allocator);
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
            try g.compile(self.dev);
            self.mtp_redraft_graphs[bk] = g;
        }
        try self.mtp_redraft_graphs[bk].?.submitAndWait(&self.dev.queue, 0, STEP_TIMEOUT_NS);

        asm volatile ("lfence" ::: .{ .memory = true });
        const draft_ptr: *const u32 = @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.mtp_draft_toks))));
        if (draft_ptr.* >= VOCAB) return error.InvalidModelOutput;
        return draft_ptr.*;
    }

    fn hotPoolTableHost(self: *Qwen4Amd, layer_slot: usize) ?[*]kabi.AmdExpertTierEntry {
        if (layer_slot < self.layers.len) return self.layers[layer_slot].expert_table_host;
        if (layer_slot == self.layers.len) {
            if (self.mtp) |mtp| return mtp.layer.expert_table_host;
        }
        return null;
    }

    fn zeroPrefillHist(self: *Qwen4Amd) void {
        if (!self.store.hot_pool.enabled) return;
        const io_base = self.io_buf.host_ptr orelse return;
        const hist_bytes: usize = MAX_TIER_LAYERS * NUM_EXPERTS * 4;
        @memset(io_base[@intCast(self.io_layout.layer_exp_hist)..][0..hist_bytes], 0);
        asm volatile ("sfence" ::: .{ .memory = true });
    }

    /// Promote cold expert `eid` into `layer_slot`'s lowest-score resident ReBAR VRAM hot slot.
    /// Caller MUST ensure GPU queue is idle and issue `sfence` after a batch of promotions!
    fn promoteInLayerIdle(self: *Qwen4Amd, layer_slot: usize, eid: u32, min_margin: u32) bool {
        var hp = &self.store.hot_pool;
        if (!hp.enabled or layer_slot >= hp.num_layers or eid >= NUM_EXPERTS) return false;
        if (hp.expert_slot[layer_slot][eid] >= 0) return false;
        const cnt = hp.layer_slot_count[layer_slot];
        if (cnt == 0) return false;
        const tbl = self.hotPoolTableHost(layer_slot) orelse return false;
        const src_gtt = hp.gtt_host[layer_slot][eid] orelse return false;

        const start = hp.layer_slot_start[layer_slot];
        const cand_score = hp.scores[layer_slot][eid];
        var best_slot: u32 = start;
        var best_score: u32 = std.math.maxInt(u32);
        var best_step: u32 = std.math.maxInt(u32);
        var victim_eid: u16 = 0xFFFF;
        for (start .. start + cnt) |s_idx_u| {
            const s_idx: u32 = @intCast(s_idx_u);
            const oe = hp.slots[s_idx].owner_expert;
            if (oe >= NUM_EXPERTS) {
                best_slot = s_idx;
                best_score = 0;
                victim_eid = 0xFFFF;
                break;
            }
            const sc = hp.scores[layer_slot][oe];
            const ls = hp.last_step[layer_slot][oe];
            if (sc < best_score or (sc == best_score and ls < best_step)) {
                best_score = sc;
                best_step = ls;
                best_slot = s_idx;
                victim_eid = oe;
            }
        }
        if (victim_eid < NUM_EXPERTS and cand_score < best_score +| min_margin) return false;

        // 1. Evict victim back to its immutable GTT backing (O(1) pointer flip, zero copy!)
        if (victim_eid < NUM_EXPERTS) {
            const gtt_va = hp.gtt_va[layer_slot][victim_eid];
            if (gtt_va == 0) return false;
            tbl[victim_eid] = makeExpertTierEntry(gtt_va, false);
            hp.expert_slot[layer_slot][victim_eid] = -1;
        }
        // 2. Copy promoted expert into fixed ReBAR VRAM slot & publish VRAM entry
        const dst_sl = &hp.slots[best_slot];
        const dst_ptr = dst_sl.host_ptr orelse return false;
        @memcpy(dst_ptr[0..EXP_TOTAL_BYTES], src_gtt[0..EXP_TOTAL_BYTES]);
        dst_sl.owner_expert = @intCast(eid);
        hp.expert_slot[layer_slot][eid] = @intCast(best_slot);
        tbl[eid] = makeExpertTierEntry(dst_sl.gpu_va, true);
        hp.promotions += 1;
        return true;
    }

    fn applyPrefillHistPromotions(self: *Qwen4Amd, max_promos: u32) void {
        var hp = &self.store.hot_pool;
        if (!hp.enabled) return;
        const io_base = self.io_buf.host_ptr orelse return;
        asm volatile ("lfence" ::: .{ .memory = true });
        const hist: [*]const u32 = @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.layer_exp_hist))));

        hp.step_clock +%= 1;
        const n_layers = @min(self.layers.len, hp.num_layers);
        for (0..n_layers) |l| {
            const row = hist + l * NUM_EXPERTS;
            for (0..NUM_EXPERTS) |e| {
                const c = row[e];
                if (c > 0) {
                    hp.scores[l][e] = @min(hp.scores[l][e] +| (c *| 4), 1_000_000);
                    hp.last_step[l][e] = hp.step_clock;
                }
            }
        }

        // Round-robin top-scoring cold promotions across all layers so every layer warms evenly!
        // Only promote experts seen >= 2 times in prefill (`score >= 8`) to avoid copying 1-hit noise.
        var total_promos: u32 = 0;
        const per_layer_cap: u32 = @max(1, max_promos / @as(u32, @intCast(@max(1, n_layers))));
        for (0..n_layers) |l| {
            var lp: u32 = 0;
            while (lp < per_layer_cap and total_promos < max_promos) : (lp += 1) {
                var best_e: ?u32 = null;
                var best_sc: u32 = 7; // require score >= 8 (seen >= 2 times in prefill)
                for (0..NUM_EXPERTS) |e| {
                    if (hp.expert_slot[l][e] >= 0) continue;
                    const sc = hp.scores[l][e];
                    if (sc > best_sc) {
                        best_sc = sc;
                        best_e = @intCast(e);
                    }
                }
                const cand = best_e orelse break;
                if (!self.promoteInLayerIdle(l, cand, 4)) break;
                total_promos += 1;
            }
        }
        hp.prefill_promotions += total_promos;
        if (total_promos > 0) asm volatile ("sfence" ::: .{ .memory = true });
    }

    fn updateDecodeHotPool(self: *Qwen4Amd, S: u32, include_mtp: bool) void {
        var hp = &self.store.hot_pool;
        if (!hp.enabled) return;
        const io_base = self.io_buf.host_ptr orelse return;
        const top8_base: [*]const u32 = @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.layer_top8_idx))));

        hp.step_clock +%= 1;
        // Exponential decay every 64 steps so residency adapts cleanly across topic shifts!
        if ((hp.step_clock & 63) == 0) {
            for (0..hp.num_layers) |l| {
                for (0..NUM_EXPERTS) |e| hp.scores[l][e] >>= 1;
            }
        }

        const n_layers = @min(self.layers.len + (if (include_mtp and self.mtp != null) @as(usize, 1) else 0), hp.num_layers);
        const MAX_PROMOS_PER_STEP: u32 = 2;
        var promos: u32 = 0;
        var ts0: linux.timespec = undefined;
        _ = linux.clock_gettime(.MONOTONIC, &ts0);
        const t0_ns: u64 = @as(u64, @intCast(ts0.sec)) * 1_000_000_000 + @as(u64, @intCast(ts0.nsec));

        for (0..n_layers) |l| {
            const is_mtp_layer = (l == self.layers.len);
            const n_ids: usize = if (is_mtp_layer) TOP_K else @as(usize, S) * TOP_K;
            const row = top8_base + l * (2 * TOP_K);
            for (0..n_ids) |k| {
                const e = row[k];
                if (e >= NUM_EXPERTS) continue;
                const resident = hp.expert_slot[l][e] >= 0;
                if (resident) {
                    hp.vram_hits += 1;
                } else {
                    hp.gtt_hits += 1;
                }
                hp.scores[l][e] = @min(hp.scores[l][e] +| 2, 1_000_000);
                hp.last_step[l][e] = hp.step_clock;
                // Hysteresis: require at least 2 observations (score >= 4) and margin >= 4 over victim!
                if (!resident and promos < MAX_PROMOS_PER_STEP and hp.scores[l][e] >= 4) {
                    if (self.promoteInLayerIdle(l, e, 4)) {
                        promos += 1;
                    }
                }
            }
        }
        if (promos > 0) {
            asm volatile ("sfence" ::: .{ .memory = true });
            var ts1: linux.timespec = undefined;
            _ = linux.clock_gettime(.MONOTONIC, &ts1);
            const t1_ns: u64 = @as(u64, @intCast(ts1.sec)) * 1_000_000_000 + @as(u64, @intCast(ts1.nsec));
            hp.decode_promo_ns += t1_ns -| t0_ns;
        }
    }

    /// Read the last layer's top-8 routed expert indices (from coherent io_buf for S<=2 decode).
    pub fn readLastTop8(self: *const Qwen4Amd, out: *[TOP_K]u32) !void {
        const io_base = self.io_buf.host_ptr orelse return error.HostMappingMissing;
        asm volatile ("lfence" ::: .{ .memory = true });
        const last_slot: usize = if (self.layers.len > 0) self.layers.len - 1 else 0;
        const src: [*]const u32 = @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.layer_top8_idx)) + last_slot * 2 * TOP_K * 4));
        for (0..TOP_K) |k| out[k] = src[k];
    }

    /// Live zero-recompile tier relocation of a single expert (`GTT <-> VRAM`).
    /// Updates the 128-byte `AmdExpertTierEntry` in-place while reusing the SAME compiled `AmdReplayGraph`!
    pub fn relocateExpertTier(self: *Qwen4Amd, layer_slot: usize, expert_id: u32, to_vram: bool) !void {
        if (layer_slot >= self.layers.len or expert_id >= NUM_EXPERTS) return error.InvalidArgument;
        if (!self.dev.queue.isIdle()) return error.QueueNotIdle;
        const tbl = self.layers[layer_slot].expert_table_host orelse return error.HostMappingMissing;
        const old = tbl[expert_id];
        if ((old.flags & 1) == (if (to_vram) @as(u64, 1) else @as(u64, 0))) return;

        // Locate old host slice (and check if it came from a previous reloc_buf we can reclaim!)
        var old_reloc_idx: ?usize = null;
        const old_host: [*]const u8 = blk: {
            const slabs = if ((old.flags & 1) != 0) self.store.vram_slabs.items else self.store.gtt_slabs.items;
            for (slabs) |slab| {
                if (old.gw >= slab.gpu_va and old.gw + EXP_TOTAL_BYTES <= slab.gpu_va + slab.size) {
                    const off: usize = @intCast(old.gw - slab.gpu_va);
                    break :blk slab.host_ptr.? + off;
                }
            }
            for (self.reloc_bufs.items, 0..) |rb, ri| {
                if (old.gw >= rb.gpu_va and old.gw + EXP_TOTAL_BYTES <= rb.gpu_va + rb.size) {
                    old_reloc_idx = ri;
                    const off: usize = @intCast(old.gw - rb.gpu_va);
                    break :blk rb.host_ptr.? + off;
                }
            }
            return error.ExpertBufferNotFound;
        };

        // Fast zero-alloc return: if moving back to the expert's original immutable weight slab, reuse it!
        if (self.layers[layer_slot].orig_expert_table) |orig_tbl| {
            const orig = orig_tbl[expert_id];
            if ((orig.flags & 1) == (if (to_vram) @as(u64, 1) else @as(u64, 0))) {
                asm volatile ("sfence" ::: .{ .memory = true });
                tbl[expert_id] = orig;
                asm volatile ("sfence" ::: .{ .memory = true });
                if (old_reloc_idx) |ri| {
                    const was_vram = self.reloc_bufs.items[ri].is_vram;
                    const old_sz = self.reloc_bufs.items[ri].size;
                    if (self.dev.freeMemChecked(&self.reloc_bufs.items[ri])) |_| {
                        if (was_vram) self.reloc_vram_bytes -|= old_sz;
                        _ = self.reloc_bufs.swapRemove(ri);
                    } else |_| {}
                }
                if (to_vram) {
                    self.store.vram_experts += 1;
                    self.store.gtt_experts -|= 1;
                } else {
                    self.store.gtt_experts += 1;
                    self.store.vram_experts -|= 1;
                }
                return;
            }
        }

        // Enforce VRAM budget strictly BEFORE allocating a promoted expert buffer!
        if (to_vram) {
            const need_sz = std.mem.alignForward(u64, EXP_TOTAL_BYTES, 4096);
            const used_vram = std.math.add(u64, self.store.vram_alloc_bytes, self.reloc_vram_bytes) catch return error.VramBudgetExceeded;
            const next_vram = std.math.add(u64, used_vram, need_sz) catch return error.VramBudgetExceeded;
            if (!self.dev.node.vram_public or next_vram > self.store.vram_budget_bytes) {
                return error.VramBudgetExceeded;
            }
        }

        // Reserve tracking slot BEFORE allocating GPU memory so post-publish OOM is impossible!
        try self.reloc_bufs.ensureUnusedCapacity(self.allocator, 1);

        var new_mem = if (to_vram)
            try self.dev.allocVram(EXP_TOTAL_BYTES, false, true)
        else
            try self.dev.allocHostCached(EXP_TOTAL_BYTES);
        var new_published = false;
        errdefer if (!new_published) self.dev.freeMem(&new_mem);
        const new_hp = new_mem.host_ptr orelse return error.HostMappingMissing;
        @memcpy(new_hp[0..EXP_TOTAL_BYTES], old_host[0..EXP_TOTAL_BYTES]);

        const va = new_mem.gpu_va;
        const gw_va = va;
        const gs_va = gw_va + EXP_W_BYTES;
        const gb_va = gs_va + EXP_SB_BYTES;
        const uw_va = gb_va + EXP_SB_BYTES;
        const us_va = uw_va + EXP_W_BYTES;
        const ub_va = us_va + EXP_SB_BYTES;
        const dw_va = ub_va + EXP_SB_BYTES;
        const ds_va = dw_va + EXP_W_BYTES;
        const db_va = ds_va + EXP_SB_BYTES;

        asm volatile ("sfence" ::: .{ .memory = true });
        tbl[expert_id] = .{
            .gw = gw_va,
            .gs = gs_va,
            .gb = gb_va,
            .uw = uw_va,
            .us = us_va,
            .ub = ub_va,
            .flags = if (to_vram) 1 else 0,
            .dw = dw_va,
            .ds = ds_va,
            .db = db_va,
        };
        asm volatile ("sfence" ::: .{ .memory = true });
        new_published = true;

        if (new_mem.is_vram) self.reloc_vram_bytes += new_mem.size;

        // Reclaim previous relocated buffer (queue is idle!) — mutate in-place so partial UNMAP progress is retained on FREE failure!
        if (old_reloc_idx) |ri| {
            const was_vram = self.reloc_bufs.items[ri].is_vram;
            const old_sz = self.reloc_bufs.items[ri].size;
            if (self.dev.freeMemChecked(&self.reloc_bufs.items[ri])) |_| {
                if (was_vram) self.reloc_vram_bytes -|= old_sz;
                self.reloc_bufs.items[ri] = new_mem;
            } else |_| {
                self.reloc_bufs.appendAssumeCapacity(new_mem);
            }
        } else {
            self.reloc_bufs.appendAssumeCapacity(new_mem);
        }
        if (to_vram) {
            self.store.vram_experts += 1;
            self.store.gtt_experts -|= 1;
        } else {
            self.store.gtt_experts += 1;
            self.store.vram_experts -|= 1;
        }
    }

    pub fn isDeviceFaulted(self: *const Qwen4Amd) bool {
        return self.dev.queue.hasStickyFault() or (self.poisoned and !self.dev.queue.isIdle());
    }

    pub fn setCandDelta(self: *Qwen4Amd, delta: f32) void {
        if (self.isDeviceFaulted() or !self.dev.queue.isIdle()) return;
        self.cand_delta = delta;
        const io_base = self.io_buf.host_ptr orelse return;
        const ptr: *f32 = @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.cand_delta))));
        ptr.* = delta;
        asm volatile ("sfence" ::: .{ .memory = true });
    }

    /// Build the exact filtered sampling distribution for logits `slot` (`0` or `1`).
    pub fn buildDistForSlot(
        self: *Qwen4Amd,
        slot: usize,
        cfg: sampler.SampleConfig,
        seen_counts: ?*const std.AutoHashMapUnmanaged(u32, u32),
    ) !sampler.FilteredDist {
        if (slot >= 2) return error.InvalidLogitSlot;
        if (self.poisoned) return error.ModelPoisoned;
        if (!self.logits_valid) return error.LogitsInvalid;
        if (slot == 1 and !self.mtp_verify_pending and !self.mtp_redraft_ready) return error.InvalidLogitSlot;
        if (self.isDeviceFaulted() or !self.dev.queue.isIdle()) return error.DeviceFaulted;
        asm volatile ("lfence" ::: .{ .memory = true });
        self.updateDecodeHotPool(2, self.mtp != null);
        const io_base = self.io_buf.host_ptr orelse return error.HostMappingMissing;
        const sc_base = self.scratch_buf.host_ptr orelse return error.HostMappingMissing;

        if (self.cand_delta > 0.0 and !cfg.hasPenalties() and cfg.top_k >= 1 and cfg.top_k <= sampler.FilteredDist.MAX_CANDS) {
            const cnts: [*]const u32 = @ptrCast(@alignCast(sc_base + @as(usize, @intCast(self.sl.cand_cnt))));
            const cnt = cnts[slot];
            if (cnt >= cfg.top_k and cnt <= MAX_CANDS) {
                const ids_all: [*]const u32 = @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.cand_ids))));
                const vals_all: [*]const f32 = @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.cand_vals))));
                const off = slot * MAX_CANDS;
                return sampler.buildFilteredDistFromCands(ids_all[off .. off + cnt], vals_all[off .. off + cnt], cfg);
            }
        }

        // Copy BF16 logits into reusable cached host buffer in one burst before scanning (avoids 248K scalar WC/BAR reads & per-token alloc!)
        if (self.logits_host_stg.len != VOCAB) return error.HostMappingMissing;
        const bf16_src: [*]const u16 = @ptrCast(@alignCast(sc_base + @as(usize, @intCast(self.sl.logits_bf16)) + slot * VOCAB * 2));
        @memcpy(self.logits_host_stg, bf16_src[0..VOCAB]);
        defer std.crypto.secureZero(u8, std.mem.sliceAsBytes(self.logits_host_stg));
        return sampler.buildFilteredDist(self.logits_host_stg, cfg, seen_counts);
    }

    /// Zero-retention cryptographic scrub of ALL session VRAM/GTT & host I/O buffers.
    pub fn scrubSessionMemoryChecked(self: *Qwen4Amd) !void {
        self.poisoned = true;
        if (self.dev.queue.hasStickyFault() or !self.dev.queue.isIdle()) return error.DeviceFaulted;
        const gdn_s = self.gdn_state_buf.slice() orelse return error.HostMappingMissing;
        const gdn_c = self.gdn_conv_buf.slice() orelse return error.HostMappingMissing;
        const kv_s = self.attn_kv_buf.slice() orelse return error.HostMappingMissing;
        const sc_s = self.scratch_buf.slice() orelse return error.HostMappingMissing;
        const io_s = self.io_buf.slice() orelse return error.HostMappingMissing;
        @memset(gdn_s, 0);
        @memset(gdn_c, 0);
        @memset(kv_s, 0);
        @memset(sc_s, 0);
        if (self.gdn_conv_hist_buf.slice()) |s| @memset(s, 0);
        if (self.gdn_spec_buf.slice()) |s| @memset(s, 0);
        if (self.mtp_kv_buf.slice()) |s| @memset(s, 0);
        self.clearKvArchive();
        std.crypto.secureZero(u8, io_s);
        if (self.logits_host_stg.len > 0) std.crypto.secureZero(u8, std.mem.sliceAsBytes(self.logits_host_stg));
        asm volatile ("sfence" ::: .{ .memory = true });
        self.ple_prev_toks = .{ EOS_TOKEN_ID, EOS_TOKEN_ID };
        self.ple_tok_hist = [_]u32{EOS_TOKEN_ID} ** (2 + MAX_BATCH);
        self.pos = 0;
        self.mtp_pos = 0;
        self.gdn_state_buf_idx = 0;
        self.mtp_verify_pending = false;
        self.mtp_ready = false;
        self.mtp_redraft_ready = false;
        self.bumpKvGen();
        self.logits_valid = false;
        self.cand_delta = 0.0;
        self.poisoned = false;
    }

    inline fn bumpKvGen(self: *Qwen4Amd) void {
        self.kv_gen +%= 1;
        if (self.kv_gen == 0) self.kv_gen = 1;
    }

    const AmdKvArchiveEntry = struct {
        snap: qwen4_nv.Qwen4Nv.PrefixSnapshot,
        session_tag: u64,
        last_used_seq: u64,
        trunk_pos: u32,
        mtp_pos: u32,
        host_kv: []u8,
    };

    const KV_ARCHIVE_HOST_BUDGET: u64 = 4096 * 1024 * 1024;

    pub fn capturePrefixSnapshot(self: *Qwen4Amd, allocator: std.mem.Allocator, prefix_tokens: []const u32, mtp_observed: bool) !qwen4_nv.Qwen4Nv.PrefixSnapshot {
        if (self.poisoned) return error.ModelPoisoned;
        if (self.isDeviceFaulted() or !self.dev.queue.isIdle()) return error.DeviceFaulted;
        if (self.mtp_verify_pending) return error.MtpVerifyPending;
        if (prefix_tokens.len != self.pos or self.pos > self.max_ctx) return error.InvalidSnapshot;
        asm volatile ("lfence" ::: .{ .memory = true });

        const toks = try allocator.dupe(u32, prefix_tokens);
        errdefer {
            std.crypto.secureZero(u8, std.mem.sliceAsBytes(toks));
            allocator.free(toks);
        }

        const ple_len: usize = 9 * HC_DIM * 2;
        const gdn_conv_len: usize = @intCast(self.gdn_conv_buf.size);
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

        const sc_hp = self.scratch_buf.host_ptr orelse return error.HostMappingMissing;
        const ple_off: usize = @intCast(self.sl.ple_conv_state);
        const tail_off: usize = @intCast(self.sl.mtp_prev_tail);
        const bank_off: usize = @intCast(@as(u64, self.gdn_state_buf_idx) * self.gdn_state_bank_stride);
        @memcpy(ple_buf, sc_hp[ple_off .. ple_off + ple_len]);
        @memcpy(conv_buf, self.gdn_conv_buf.slice().?[0..gdn_conv_len]);
        @memcpy(st_buf, self.gdn_state_buf.slice().?[bank_off .. bank_off + gdn_st_len]);
        @memcpy(tail_buf, sc_hp[tail_off .. tail_off + tail_len]);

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

    pub fn restorePrefixSnapshot(self: *Qwen4Amd, snap: *const qwen4_nv.Qwen4Nv.PrefixSnapshot) !void {
        if (self.isDeviceFaulted() or !self.dev.queue.isIdle()) return error.DeviceFaulted;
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
            snap.gdn_conv_slab.len != self.gdn_conv_buf.size or
            snap.gdn_state_bank.len != gdn_st_len or
            snap.mtp_prev_tail.len != tail_len)
        {
            return error.InvalidSnapshot;
        }
        const sc_hp = self.scratch_buf.host_ptr orelse return error.HostMappingMissing;
        self.poisoned = true;
        const ple_off: usize = @intCast(self.sl.ple_conv_state);
        const tail_off: usize = @intCast(self.sl.mtp_prev_tail);
        const bank_off: usize = @intCast(@as(u64, snap.gdn_state_buf_idx) * self.gdn_state_bank_stride);
        @memcpy(sc_hp[ple_off .. ple_off + ple_len], snap.ple_conv_state);
        @memcpy(self.gdn_conv_buf.slice().?, snap.gdn_conv_slab);
        @memcpy(self.gdn_state_buf.slice().?[bank_off .. bank_off + gdn_st_len], snap.gdn_state_bank);
        @memcpy(sc_hp[tail_off .. tail_off + tail_len], snap.mtp_prev_tail);
        asm volatile ("sfence" ::: .{ .memory = true });
        self.pos = snap.pos;
        self.mtp_pos = snap.mtp_pos;
        self.mtp_ready = snap.mtp_ready and self.mtp != null;
        self.mtp_redraft_ready = false;
        self.gdn_state_buf_idx = snap.gdn_state_buf_idx;
        self.ple_prev_toks = snap.ple_prev_toks;
        self.mtp_verify_pending = false;
        self.logits_valid = false;
        self.poisoned = false;
    }

    fn freeArchiveEntry(self: *Qwen4Amd, entry: *AmdKvArchiveEntry) void {
        const sz: u64 = entry.host_kv.len;
        std.crypto.secureZero(u8, entry.host_kv);
        self.allocator.free(entry.host_kv);
        self.kv_archive_host_used -|= sz;
        entry.snap.deinit(self.allocator);
    }

    pub fn clearKvArchive(self: *Qwen4Amd) void {
        for (&self.kv_archive) |*slot_opt| {
            if (slot_opt.*) |*entry| {
                self.freeArchiveEntry(entry);
                slot_opt.* = null;
            }
        }
    }

    fn archiveSlotViews(self: *const Qwen4Amd) [kv_archive.MAX_SLOTS]?kv_archive.SlotView {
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
        self: *const Qwen4Amd,
        prompt_ids: []const u32,
        require_mtp: bool,
        session_tag: u64,
    ) ?kv_archive.ArchiveMatch {
        if (self.kv_archive_slots == 0) return null;
        const views = self.archiveSlotViews();
        const idx = kv_archive.findBestMatch(views[0..self.kv_archive_slots], prompt_ids, require_mtp, session_tag) orelse return null;
        const e = self.kv_archive[idx] orelse return null;
        return .{ .slot = idx, .len = e.snap.tokens.len };
    }

    pub fn archiveLiveSnapshot(
        self: *Qwen4Amd,
        snap: *const qwen4_nv.Qwen4Nv.PrefixSnapshot,
        session_tag: u64,
        pinned_slot: ?usize,
    ) !bool {
        if (self.kv_archive_slots == 0) return false;
        if (self.poisoned or self.isDeviceFaulted() or !self.dev.queue.isIdle()) return false;
        if (snap.model_tag != @intFromPtr(self) or snap.kv_gen != self.kv_gen) return false;
        if (snap.tokens.len < kv_archive.MIN_ARCHIVE_TOKENS or snap.tokens.len != snap.pos or snap.pos > self.max_ctx) return false;

        const views = self.archiveSlotViews();
        const target = kv_archive.chooseArchiveSlot(views[0..self.kv_archive_slots], self.kv_archive_slots, snap.tokens, pinned_slot) orelse return false;

        const mtp_rows: u32 = if (self.mtp_kv_buf.allocated and snap.mtp_ready and snap.mtp_pos > 0 and snap.mtp_pos <= self.max_ctx)
            snap.mtp_pos
        else
            0;
        var spans: [kv_archive.MAX_SPANS]kv_archive.SpanCopy = undefined;
        const layout = try kv_archive.buildCompactSpans(&spans, self.attn_caches.len, ATTN_NKV, ATTN_HD, self.max_ctx, snap.pos, mtp_rows, true);

        const kv_src = self.attn_kv_buf.slice() orelse return error.HostMappingMissing;
        const mtp_src = if (mtp_rows > 0) (self.mtp_kv_buf.slice() orelse return error.HostMappingMissing) else &[_]u8{};

        var reclaim_host: u64 = 0;
        if (self.kv_archive[target]) |*old| reclaim_host = old.host_kv.len;
        if ((self.kv_archive_host_used -| reclaim_host) + layout.total_bytes > KV_ARCHIVE_HOST_BUDGET) return false;

        var cloned_snap = try snap.clone(self.allocator);
        errdefer cloned_snap.deinit(self.allocator);

        if (self.kv_archive[target]) |*old| {
            self.freeArchiveEntry(old);
            self.kv_archive[target] = null;
        }

        const hbuf = try self.allocator.alloc(u8, @intCast(layout.total_bytes));
        errdefer {
            std.crypto.secureZero(u8, hbuf);
            self.allocator.free(hbuf);
        }

        asm volatile ("lfence" ::: .{ .memory = true });
        for (spans[0..layout.count]) |sp| {
            const src = if (sp.is_mtp) mtp_src else kv_src;
            const s_off: usize = @intCast(sp.slab_off);
            const a_off: usize = @intCast(sp.arch_off);
            const len: usize = @intCast(sp.len);
            if (s_off + len > src.len or a_off + len > hbuf.len) return error.InvalidArchiveBounds;
            @memcpy(hbuf[a_off .. a_off + len], src[s_off .. s_off + len]);
        }

        self.kv_archive_host_used += layout.total_bytes;
        self.kv_archive_seq +%= 1;
        self.kv_archive[target] = .{
            .snap = cloned_snap,
            .session_tag = session_tag,
            .last_used_seq = self.kv_archive_seq,
            .trunk_pos = snap.pos,
            .mtp_pos = mtp_rows,
            .host_kv = hbuf,
        };
        return true;
    }

    pub fn restoreFromKvArchive(self: *Qwen4Amd, slot: usize) !kv_archive.RestoreInfo {
        if (slot >= self.kv_archive_slots) return error.InvalidSnapshot;
        if (self.isDeviceFaulted() or !self.dev.queue.isIdle()) return error.DeviceFaulted;
        const entry = &(self.kv_archive[slot] orelse return error.InvalidSnapshot);
        if (entry.trunk_pos != entry.snap.pos or entry.trunk_pos > self.max_ctx) return error.InvalidSnapshot;

        var ts0: linux.timespec = undefined;
        _ = linux.clock_gettime(.MONOTONIC, &ts0);
        const t0_ns: u64 = @as(u64, @intCast(ts0.sec)) * 1_000_000_000 + @as(u64, @intCast(ts0.nsec));

        var spans: [kv_archive.MAX_SPANS]kv_archive.SpanCopy = undefined;
        const layout = try kv_archive.buildCompactSpans(&spans, self.attn_caches.len, ATTN_NKV, ATTN_HD, self.max_ctx, entry.trunk_pos, entry.mtp_pos, true);
        if (entry.host_kv.len < layout.total_bytes) return error.InvalidSnapshot;

        const kv_dst = self.attn_kv_buf.slice() orelse return error.HostMappingMissing;
        var empty_dst = [_]u8{};
        const mtp_dst: []u8 = if (entry.mtp_pos > 0) (self.mtp_kv_buf.slice() orelse return error.HostMappingMissing) else &empty_dst;
        const sc_hp = self.scratch_buf.host_ptr orelse return error.HostMappingMissing;

        self.poisoned = true;
        for (spans[0..layout.count]) |sp| {
            const dst = if (sp.is_mtp) mtp_dst else kv_dst;
            const s_off: usize = @intCast(sp.slab_off);
            const a_off: usize = @intCast(sp.arch_off);
            const len: usize = @intCast(sp.len);
            if (s_off + len > dst.len or a_off + len > entry.host_kv.len) return error.InvalidSnapshot;
            @memcpy(dst[s_off .. s_off + len], entry.host_kv[a_off .. a_off + len]);
        }

        const snap = &entry.snap;
        const ple_len: usize = 9 * HC_DIM * 2;
        const tail_len: usize = HC_DIM * 2;
        const ple_off: usize = @intCast(self.sl.ple_conv_state);
        const tail_off: usize = @intCast(self.sl.mtp_prev_tail);
        const bank_off: usize = @intCast(@as(u64, snap.gdn_state_buf_idx) * self.gdn_state_bank_stride);
        const gdn_st_len: usize = @intCast(self.gdn_state_bank_stride);
        @memcpy(sc_hp[ple_off .. ple_off + ple_len], snap.ple_conv_state);
        @memcpy(self.gdn_conv_buf.slice().?, snap.gdn_conv_slab);
        @memcpy(self.gdn_state_buf.slice().?[bank_off .. bank_off + gdn_st_len], snap.gdn_state_bank);
        @memcpy(sc_hp[tail_off .. tail_off + tail_len], snap.mtp_prev_tail);
        asm volatile ("sfence" ::: .{ .memory = true });

        self.pos = snap.pos;
        self.mtp_pos = snap.mtp_pos;
        self.mtp_ready = snap.mtp_ready and self.mtp != null and entry.mtp_pos == snap.mtp_pos;
        self.mtp_redraft_ready = false;
        self.gdn_state_buf_idx = snap.gdn_state_buf_idx;
        self.ple_prev_toks = snap.ple_prev_toks;
        self.mtp_verify_pending = false;
        self.logits_valid = false;
        self.bumpKvGen();
        self.kv_archive_seq +%= 1;
        entry.last_used_seq = self.kv_archive_seq;
        self.poisoned = false;

        var ts1: linux.timespec = undefined;
        _ = linux.clock_gettime(.MONOTONIC, &ts1);
        const t1_ns: u64 = @as(u64, @intCast(ts1.sec)) * 1_000_000_000 + @as(u64, @intCast(ts1.nsec));
        return .{
            .cached_tokens = snap.tokens.len,
            .backend = .host,
            .elapsed_ns = t1_ns -| t0_ns,
        };
    }

    pub fn cloneArchiveSnapshotForLive(self: *const Qwen4Amd, slot: usize, allocator: std.mem.Allocator) !qwen4_nv.Qwen4Nv.ClonedLiveSnap {
        if (slot >= self.kv_archive_slots) return error.InvalidSnapshot;
        const entry = &(self.kv_archive[slot] orelse return error.InvalidSnapshot);
        var c = try entry.snap.clone(allocator);
        c.kv_gen = self.kv_gen;
        c.model_tag = @intFromPtr(self);
        return .{ .snap = c, .session_tag = entry.session_tag };
    }
};
