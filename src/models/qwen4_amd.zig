//! Bare-Metal AMD RDNA4 (`gfx1200`) Qwen4-35B-A3B Inference Engine.
//!
//! Zero ROCm, zero libhsa-runtime64, zero Vulkan, zero libc.
//! Talks directly to Linux `/dev/kfd` + `/dev/dri/renderD*` with:
//!   - 28 native `gfx1200` kernels bound from `qwen4_gfx1200.hsaco`
//!   - Tiered ReBAR VRAM (274 GB/s) + Pinned GTT (28 GB/s) expert pointer tables
//!     (`AmdExpertTierEntry[256]` per layer) for zero-host-roundtrip hybrid execution
//!   - 1-doorbell full-model `AmdReplayGraph` per attention split bucket
//!   - Full 40-layer Qwen4 Hybrid (30 GDN + 10 FullAttn + PLE + 256E MoE + 4-stream HC + Q8_0 KV)
//!     plus `--layers` / explicit layer-slice mode for low-VRAM validation alongside live services

const std = @import("std");
const kfd = @import("../hal/amd/kfd.zig");
const topo = @import("../hal/amd/topology.zig");
const replay = @import("../hal/amd/replay.zig");
const capabilities = @import("../hal/capabilities.zig");
const sabi = @import("../kernels/abi.zig");
const sampler = @import("../sampler.zig");
const kv_archive = @import("kv_archive.zig");
const q4c = @import("qwen4_common.zig");

const QWEN4_GFX1200_HSACO = @embedFile("../kernels/amd/hsaco/qwen4_gfx1200.hsaco");

const qw = @import("amd/qwen4_weights.zig");
const qg = @import("amd/qwen4_graphs.zig");
const qc = @import("amd/qwen4_cache.zig");

pub const DIM: u32 = q4c.DIM;
pub const HC_DIM: u32 = q4c.HC_DIM;
pub const NUM_LAYERS: usize = q4c.NUM_LAYERS;

pub const GDN_NV: u32 = q4c.GDN_NV;
pub const GDN_DK: u32 = q4c.GDN_DK;
pub const GDN_DV: u32 = q4c.GDN_DV;
pub const GDN_VAL_DIM: u32 = q4c.GDN_VAL_DIM;
pub const GDN_CONV_DIM: u32 = q4c.GDN_CONV_DIM;

pub const ATTN_NKV: u32 = q4c.ATTN_NKV;
pub const ATTN_HD: u32 = q4c.ATTN_HD;
pub const ATTN_Q_DIM: u32 = q4c.ATTN_Q_DIM;
pub const ATTN_QG_DIM: u32 = q4c.ATTN_QG_DIM;
pub const ATTN_KV_DIM: u32 = q4c.ATTN_KV_DIM;

pub const NUM_EXPERTS: u32 = q4c.NUM_EXPERTS;
pub const TOP_K: u32 = q4c.TOP_K;
pub const SHARED_INTER: u32 = q4c.SHARED_INTER;
pub const VOCAB: u32 = q4c.VOCAB;
pub const EOS_TOKEN_ID: u32 = q4c.EOS_TOKEN_ID;
pub const RMS_EPS: f32 = q4c.RMS_EPS;
pub const MAX_SPLIT_SLOTS: u32 = qw.MAX_SPLIT_SLOTS;
pub const MAX_BATCH: u32 = q4c.MAX_BATCH;
pub const MAX_CANDS: u32 = q4c.MAX_CANDS;
pub const MAX_SUPPORTED_CTX: u32 = qw.MAX_SUPPORTED_CTX;

const EXP_W_BYTES: u64 = qw.EXP_W_BYTES;
const EXP_SB_BYTES: u64 = qw.EXP_SB_BYTES;
const EXP_ONE_PROJ_BYTES: u64 = qw.EXP_ONE_PROJ_BYTES;
const EXP_TOTAL_BYTES: u64 = qw.EXP_TOTAL_BYTES;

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

pub const QuantLinear = q4c.QuantLinear;
const HcWeights = q4c.HcWeights;
const PleWeights = q4c.PleWeights;
const PleMmapTable = q4c.PleMmapTable;

pub const AmdWeightStore = qw.AmdWeightStore;
pub const VerifyDraftResult = qw.VerifyDraftResult;
pub const LayerWeights = qw.LayerWeights;
pub const MtpWeights = qw.MtpWeights;
pub const AmdQwen4Kernels = qw.AmdQwen4Kernels;
pub const IoLayout = qw.IoLayout;
pub const ScratchLayout = qw.ScratchLayout;
pub const GdnCacheEntry = qw.GdnCacheEntry;
pub const AttnCacheEntry = qw.AttnCacheEntry;
pub const AmdKvArchiveEntry = qc.AmdKvArchiveEntry;

pub const StepResult = q4c.StepResult;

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

    const loadQuantChecked = q4c.loadQuantChecked;
    const loadFoldedNormChecked = q4c.loadFoldedNormChecked;
    const requireBf16Checked = q4c.requireBf16ElemsChecked;
    const loadHc = q4c.loadHc;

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

        // Load 28-kernel gfx1200 HSACO
        var code_obj = try dev.loadHsaco(QWEN4_GFX1200_HSACO);
        errdefer dev.unloadHsaco(&code_obj);
        const kernels = try AmdQwen4Kernels.loadFromCodeObject(dev, &code_obj, QWEN4_GFX1200_HSACO);

        // Compute runtime scratch + cache sizes
        const io_layout = IoLayout.compute();
        const sl = ScratchLayout.compute(max_ctx);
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
        const allocZeroed = struct {
            fn f(d: *kfd.KfdDevice, bytes: u64, vram: bool) !kfd.KfdMem {
                var m = if (vram) try d.allocVram(bytes, false, true) else try d.allocHostCoherent(bytes);
                @memset(m.slice().?, 0);
                return m;
            }
        }.f;

        var io_buf = try allocZeroed(dev, io_layout.total_size, false);
        errdefer dev.freeMem(&io_buf);
        var scratch_buf = try allocZeroed(dev, sl.total_size, use_vram_runtime);
        errdefer dev.freeMem(&scratch_buf);
        var gdn_state_buf = try allocZeroed(dev, gdn_state_total, use_vram_runtime);
        errdefer dev.freeMem(&gdn_state_buf);
        var gdn_conv_buf = try allocZeroed(dev, gdn_conv_total, use_vram_runtime);
        errdefer dev.freeMem(&gdn_conv_buf);
        var attn_kv_buf = try allocZeroed(dev, kv_total, use_vram_runtime);
        errdefer dev.freeMem(&attn_kv_buf);

        var gdn_conv_hist_buf: kfd.KfdMem = .{};
        errdefer if (gdn_conv_hist_buf.allocated) dev.freeMem(&gdn_conv_hist_buf);
        var gdn_spec_buf: kfd.KfdMem = .{};
        errdefer if (gdn_spec_buf.allocated) dev.freeMem(&gdn_spec_buf);
        var mtp_kv_buf: kfd.KfdMem = .{};
        errdefer if (mtp_kv_buf.allocated) dev.freeMem(&mtp_kv_buf);
        if (opts.load_mtp) {
            gdn_conv_hist_buf = try allocZeroed(dev, gdn_hist_total, use_vram_runtime);
            gdn_spec_buf = try allocZeroed(dev, gdn_spec_total, use_vram_runtime);
            mtp_kv_buf = try allocZeroed(dev, mtp_kv_total, use_vram_runtime);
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
        const expert_tables_host = try allocator.alloc(?[*]sabi.ExpertTierEntry, active_layers.len);
        defer allocator.free(expert_tables_host);
        @memset(expert_tables_va, 0);
        @memset(expert_tables_host, null);
        var mtp_table_va: u64 = 0;
        var mtp_table_host: ?[*]sabi.ExpertTierEntry = null;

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
            ple_table = try PleMmapTable.initFromStore(allocator, model_dir, &store, opts.skip_ple_madvise);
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
            var orig_tbl: ?[]sabi.ExpertTierEntry = null;
            if (expert_tables_host[slot]) |th| {
                const copy = try allocator.alloc(sabi.ExpertTierEntry, NUM_EXPERTS);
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

        capabilities.cpuStoreFence();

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
        const freeGraphTree = struct {
            fn f(dev: *kfd.KfdDevice, ptr: anytype, err_flag: *bool) void {
                const T = @typeInfo(@TypeOf(ptr)).pointer.child;
                if (T == ?replay.AmdReplayGraph) {
                    if (ptr.*) |*g| {
                        g.deinitChecked(dev) catch {
                            err_flag.* = true;
                            return;
                        };
                        ptr.* = null;
                    }
                } else {
                    for (ptr) |*elem| f(dev, elem, err_flag);
                }
            }
        }.f;
        inline for (.{
            &self.s1_graphs,
            &self.s1_nohead_graphs,
            &self.prefill_batch_graphs,
            &self.prefill_batch_mtp_graphs,
            &self.s2_mtp_graphs,
            &self.rollback_graphs,
            &self.mtp_draft_init_graphs,
            &self.mtp_redraft_graphs,
            &self.scratch_graph,
        }) |slot| freeGraphTree(self.dev, slot, &had_err);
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
        capabilities.cpuStoreFence();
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

    pub inline fn ioAddr(self: *const Qwen4Amd, off: u64) u64 {
        return self.io_buf.gpu_va + off;
    }

    pub inline fn dAddr(self: *const Qwen4Amd, off: u64) u64 {
        return self.scratch_buf.gpu_va + off;
    }

    pub inline fn gdnStateAddrFor(self: *const Qwen4Amd, gc: GdnCacheEntry, bank: u1) u64 {
        return self.gdn_state_buf.gpu_va + @as(u64, bank) * self.gdn_state_bank_stride + gc.state_off;
    }

    pub fn splitBucket(p: u32) usize {
        return q4c.splitBucket6(p);
    }

    pub fn bucketNumSplits(bk: usize, S: u32) u32 {
        // S=2 must match S=1's exact split count across all 6 buckets (including bk=5 -> 128 splits),
        // while keeping v0.8.0's exact prefill (S > 2) split schedule so S=1 outputs stay unchanged.
        return q4c.bucketNumSplits6(bk, if (S == 2) 1 else S, 128);
    }

    fn prepareHostInputsStaged(self: *Qwen4Amd, tokens: []const u32, pos0: u32, mtp_pos0: u32) [2]u32 {
        const io_base = self.io_buf.host_ptr.?;
        const tok_dst: [*]u32 = @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.tok_ids))));
        const ctrl_dst: [*]u32 = @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.step_ctrl))));
        const ple_dst: [*]u16 = @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.ple_emb))));

        for (tokens, 0..) |t, ci| {
            tok_dst[ci] = t;
        }
        ctrl_dst[0] = pos0;
        ctrl_dst[16] = mtp_pos0;
        ctrl_dst[32] = mtp_pos0 + 1;

        var next_prev = self.ple_prev_toks;
        if (self.ple_table) |*pt| {
            next_prev = pt.lookupBatchStaged(tokens, self.ple_prev_toks, &self.ple_tok_hist, ple_dst);
        } else {
            self.ple_tok_hist[0] = self.ple_prev_toks[0];
            self.ple_tok_hist[1] = self.ple_prev_toks[1];
            for (tokens, 0..) |t, ci| {
                self.ple_tok_hist[2 + ci] = t;
                next_prev = .{ next_prev[1], t };
            }
        }
        capabilities.cpuStoreFence();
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

    /// Execute one cached `S=1` step while keeping MTP KV (`mtp_kv`, `mtp_pos`, `mtp_prev_tail`)
    /// synchronized and ready for `mtpDraftInitial(next_tok)` on the following step.
    pub fn stepOneTrackedMtp(self: *Qwen4Amd, tok: u32) !StepResult {
        if (self.mtp != null and self.mtp_ready and self.pos > 0 and self.mtp_pos + 1 == self.pos) {
            _ = try self.mtpDraftInitial(tok);
        }
        return self.stepOne(tok);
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
            try qg.recordForward(self, &g, 1, bk, bank, compute_head, false);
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

        capabilities.cpuLoadFence();
        qc.updateDecodeHotPool(self, 1, false);
        const io_base = self.io_buf.host_ptr.?;
        const out_tok_ptr: *const u32 = @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.out_tok))));
        const out_val_ptr: *const f32 = @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.out_val))));
        const next_tok = out_tok_ptr.*;
        const max_logit = out_val_ptr.*;
        if (next_tok >= VOCAB or !std.math.isFinite(max_logit)) return error.InvalidModelOutput;

        self.ple_prev_toks = next_prev;
        self.pos += 1;
        self.logits_valid = true;
        // When stepping S=1 from a synced MTP state (e.g. a split-bucket edge where mtp_pos == pos0),
        // preserve `hyper[pos0] -> mtp_prev_tail` so the caller can resume MTP with `mtpDraftInitial`.
        if (self.mtp != null and self.mtp_pos + 1 == self.pos) {
            if (self.scratch_buf.host_ptr) |sc_base| {
                const h_bytes: usize = @as(usize, HC_DIM) * 2;
                const src = sc_base + @as(usize, @intCast(self.sl.hyper));
                const dst = sc_base + @as(usize, @intCast(self.sl.mtp_prev_tail));
                @memcpy(dst[0..h_bytes], src[0..h_bytes]);
                capabilities.cpuStoreFence();
                self.mtp_ready = true;
            }
        }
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
        qc.zeroPrefillHist(self);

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
                        try qg.recordForward(self, &g, MAX_BATCH, 0, bank, is_last, false);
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
                        try qg.recordForward(self, &g, MAX_BATCH, 0, bank, is_last, false);
                        try qg.recordPrefillMtpObserve(self, &g, MAX_BATCH, is_first, 0, self.ioAddr(self.io_layout.step_ctrl) + 64);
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
                try qg.recordForward(self, &g, S, bk, bank, is_last, false);
                if (observe_mtp) {
                    try qg.recordPrefillMtpObserve(self, &g, S, is_first, bk, self.ioAddr(self.io_layout.step_ctrl) + 64);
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
                capabilities.cpuLoadFence();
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
        if (tokens.len >= 16) qc.applyPrefillHistPromotions(self, 2400);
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
        qc.zeroPrefillHist(self);
        const tok_dst: [*]u32 = @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.tok_ids))));
        const ctrl_dst: [*]u32 = @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.step_ctrl))));
        tok_dst[0] = anchor;
        ctrl_dst[48] = self.mtp_pos;
        capabilities.cpuStoreFence();

        const bk = splitBucket(self.mtp_pos);
        const pos_addr = self.ioAddr(self.io_layout.step_ctrl) + 192;
        if (self.mtp_draft_init_graphs[bk] == null) {
            var g = replay.AmdReplayGraph.init(self.allocator);
            errdefer g.deinit(self.dev);
            try qg.recordMtpStep(
                self,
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

        capabilities.cpuLoadFence();
        const draft_ptr: *const u32 = @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.mtp_draft_toks))));
        if (draft_ptr.* >= VOCAB) return error.InvalidModelOutput;
        self.mtp_pos += 1;
        return draft_ptr.*;
    }

    /// 1-Submit Fused Speculative Verify (`[anchor, draft]`) + Next-Round MTP Draft 1!
    /// Caller MUST avoid split-bucket edges (`splitBucket(pos) != splitBucket(pos + 1)`) by taking
    /// one cached `S=1` step first, and MUST call either `commitFastAccept(pos0)` or
    /// `mtpRollbackAndDraft(pos0, tok0, draft_next)` afterwards.
    pub fn stepVerifyAndDraft(self: *Qwen4Amd, anchor: u32, draft: u32) !VerifyDraftResult {
        if (self.poisoned) return error.ModelPoisoned;
        if (self.isDeviceFaulted() or !self.dev.queue.isIdle()) return error.DeviceFaulted;
        if (self.mtp == null) return error.MtpNotLoaded;
        if (self.mtp_verify_pending) return error.MtpVerifyAlreadyPending;
        if (self.mtp_pos != self.pos) return error.MtpPositionDesync;
        if (self.pos + 2 > self.max_ctx or self.mtp_pos + 2 > self.max_ctx) return error.ContextFull;
        if (anchor >= VOCAB or draft >= VOCAB) return error.InvalidTokenId;

        const bk0 = splitBucket(self.pos);
        const bk1 = splitBucket(self.pos + 1);
        if (bk0 != bk1) return error.SplitBucketEdgeUnsupported;

        self.mtp_redraft_ready = false;
        self.logits_valid = false;
        const toks = [_]u32{ anchor, draft };
        const next_prev = self.prepareHostInputsStaged(&toks, self.pos, self.mtp_pos);
        const bank = self.gdn_state_buf_idx;

        errdefer self.poisoned = true;
        if (self.s2_mtp_graphs[bank][bk0] == null) {
            var g = replay.AmdReplayGraph.init(self.allocator);
            errdefer g.deinit(self.dev);
            try qg.recordForward(self, &g, 2, bk0, bank, true, true);
            try g.compile(self.dev);
            self.s2_mtp_graphs[bank][bk0] = g;
        }
        const g = &self.s2_mtp_graphs[bank][bk0].?;
        const dispatches: u32 = @intCast(g.templates.len);
        try g.submitAndWait(&self.dev.queue, 0, STEP_TIMEOUT_NS);

        capabilities.cpuLoadFence();
        qc.updateDecodeHotPool(self, 2, self.mtp != null);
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
            .dispatches = dispatches,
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
        capabilities.cpuStoreFence();

        const bank = self.gdn_state_buf_idx;
        const bk = splitBucket(pos0);
        const d_idx: usize = if (draft_next) 1 else 0;
        const rb_pos_addr = self.ioAddr(self.io_layout.step_ctrl) + 192;

        if (self.rollback_graphs[bank][bk][d_idx] == null) {
            var g = replay.AmdReplayGraph.init(self.allocator);
            errdefer g.deinit(self.dev);

            // 2. Rewind PLE conv state (if active) & all GDN conv states + keep=1 GDN delta commit!
            if (self.ple_table != null) {
                const ple_rw = sabi.Qwen4MtpPrepArgs{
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
                const gdn_rw = sabi.Qwen4MtpPrepArgs{
                    .a_addr = gc.hist_addr + @as(u64, GDN_CONV_DIM) * 2,
                    .b_addr = 0,
                    .c_addr = gc.conv_addr,
                    .dim = 3 * GDN_CONV_DIM,
                    .eps = 0.0,
                    .mode = 2,
                };
                try g.addDispatch(self.kernels.mtp_prep, .{ (3 * GDN_CONV_DIM) / 256, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&gdn_rw));

                const cur_st = self.gdnStateAddrFor(gc, bank);
                const dl = sabi.Qwen4GdnDeltaArgs{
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
            try qg.recordMtpStep(
                self,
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

        capabilities.cpuLoadFence();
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
        capabilities.cpuStoreFence();

        const bk = splitBucket(mtp_pos_target);
        const pos_addr = self.ioAddr(self.io_layout.step_ctrl) + 192;
        if (self.mtp_redraft_graphs[bk] == null) {
            var g = replay.AmdReplayGraph.init(self.allocator);
            errdefer g.deinit(self.dev);
            try qg.recordMtpStep(
                self,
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

        capabilities.cpuLoadFence();
        const draft_ptr: *const u32 = @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.mtp_draft_toks))));
        if (draft_ptr.* >= VOCAB) return error.InvalidModelOutput;
        return draft_ptr.*;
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
        capabilities.cpuStoreFence();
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
        capabilities.cpuLoadFence();
        qc.updateDecodeHotPool(self, 2, self.mtp != null);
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

    pub fn readLastTop8(self: *const Qwen4Amd, out: *[TOP_K]u32) !void {
        return qc.readLastTop8(self, out);
    }

    pub fn relocateExpertTier(self: *Qwen4Amd, layer_slot: usize, expert_id: u32, to_vram: bool) !void {
        return qc.relocateExpertTier(self, layer_slot, expert_id, to_vram);
    }

    /// Zero-retention cryptographic scrub of ALL session VRAM/GTT & host I/O buffers.
    pub fn scrubSessionMemoryChecked(self: *Qwen4Amd) !void {
        return qc.scrubSessionMemoryChecked(self);
    }

    pub fn capturePrefixSnapshot(self: *Qwen4Amd, allocator: std.mem.Allocator, prefix_tokens: []const u32, mtp_observed: bool) !kv_archive.Qwen4PrefixSnapshot {
        return qc.capturePrefixSnapshot(self, allocator, prefix_tokens, mtp_observed);
    }

    pub fn restorePrefixSnapshot(self: *Qwen4Amd, snap: *const kv_archive.Qwen4PrefixSnapshot) !void {
        return qc.restorePrefixSnapshot(self, snap);
    }

    pub fn clearKvArchive(self: *Qwen4Amd) void {
        qc.clearKvArchive(self);
    }

    pub fn findBestArchiveMatch(
        self: *const Qwen4Amd,
        prompt_ids: []const u32,
        require_mtp: bool,
        session_tag: u64,
    ) ?kv_archive.ArchiveMatch {
        return qc.findBestArchiveMatch(self, prompt_ids, require_mtp, session_tag);
    }

    pub fn archiveLiveSnapshot(
        self: *Qwen4Amd,
        snap: *const kv_archive.Qwen4PrefixSnapshot,
        session_tag: u64,
        pinned_slot: ?usize,
    ) !bool {
        return qc.archiveLiveSnapshot(self, snap, session_tag, pinned_slot);
    }

    pub fn restoreFromKvArchive(self: *Qwen4Amd, slot: usize) !kv_archive.RestoreInfo {
        return qc.restoreFromKvArchive(self, slot);
    }

    pub fn cloneArchiveSnapshotForLive(self: *const Qwen4Amd, slot: usize, allocator: std.mem.Allocator) !kv_archive.Qwen4ClonedLiveSnap {
        return qc.cloneArchiveSnapshotForLive(self, slot, allocator);
    }
};

test "Qwen4Amd offline dispatch-stream digest lock (S=1, S=2 MTP, S=16/64 WMMA)" {
    const amd_hsaco = @import("../hal/amd/hsaco.zig");
    const alloc = std.testing.allocator;

    const img = try amd_hsaco.inspectImage(QWEN4_GFX1200_HSACO);
    const seg = try alloc.alloc(u8, @intCast(img.load_span));
    defer alloc.free(seg);
    try amd_hsaco.loadSegments(QWEN4_GFX1200_HSACO, img, seg, 0x2_0000_0000);

    var kernels: AmdQwen4Kernels = undefined;
    var kidx: u64 = 1;
    inline for (std.meta.fields(AmdQwen4Kernels)) |f| {
        const fk = try amd_hsaco.findKernel(QWEN4_GFX1200_HSACO, img, seg, "amd_" ++ f.name);
        @field(kernels, f.name) = .{
            .kernel_object = 0x9000_0000 + kidx * 0x100,
            .group_segment_size = fk.desc.group_segment_fixed_size,
            .private_segment_size = fk.desc.private_segment_fixed_size,
            .kernarg_size = fk.desc.kernarg_size,
        };
        kidx += 1;
    }

    const mkQ = struct {
        fn f(base: u64) QuantLinear {
            return .{ .w = base, .s = base + 0x1000, .b = base + 0x2000 };
        }
    }.f;
    const mkHc = struct {
        fn f(base: u64, has_inj: bool) HcWeights {
            return .{
                .hc_norm = base,
                .down = .{ .w = base + 0x100, .s = base + 0x200, .b = base + 0x300 },
                .up = .{ .w = base + 0x400, .s = base + 0x500, .b = base + 0x600 },
                .inject = if (has_inj) .{ .w = base + 0x700, .s = base + 0x800, .b = base + 0x900 } else .{},
            };
        }
    }.f;

    var layers: [4]LayerWeights = undefined;
    for (0..4) |i| {
        const b: u64 = 0x3_0000_0000 + @as(u64, i) * 0x100_0000;
        layers[i] = .{
            .orig_idx = i,
            .is_full_attn = (i == 3),
            .has_ple = (i == 1),
            .gdn_slot = if (i < 3) i else 0,
            .attn_slot = 0,
            .attn_hc = mkHc(b + 0x1000, true),
            .mlp_hc = mkHc(b + 0x2000, true),
            .in_proj_qkv = mkQ(b + 0x3000),
            .in_proj_z = mkQ(b + 0x4000),
            .in_proj_a = mkQ(b + 0x5000),
            .in_proj_b = mkQ(b + 0x6000),
            .out_proj_gdn = mkQ(b + 0x7000),
            .gdn_conv_w = b + 0x8000,
            .gdn_A_log = b + 0x8100,
            .gdn_dt_bias = b + 0x8200,
            .gdn_norm_w = b + 0x8300,
            .q_proj = mkQ(b + 0x9000),
            .k_proj = mkQ(b + 0xa000),
            .v_proj = mkQ(b + 0xb000),
            .o_proj = mkQ(b + 0xc000),
            .q_norm = b + 0xd000,
            .k_norm = b + 0xd100,
            .router_w = b + 0xe000,
            .expert_table_va = b + 0xe100,
            .sh_gate = mkQ(b + 0xf000),
            .sh_up = mkQ(b + 0x10000),
            .sh_down = mkQ(b + 0x11000),
            .sh_expert_gate = mkQ(b + 0x12000),
        };
    }
    var gdn_caches = [_]GdnCacheEntry{
        .{ .conv_addr = 0x5_0000_0000, .state_off = 0, .hist_addr = 0x5_0100_0000, .spec_qkv_addr = 0x5_0200_0000, .spec_a_addr = 0x5_0210_0000, .spec_b_addr = 0x5_0220_0000 },
        .{ .conv_addr = 0x5_0001_0000, .state_off = 0x20_0000, .hist_addr = 0x5_0102_0000, .spec_qkv_addr = 0x5_0230_0000, .spec_a_addr = 0x5_0240_0000, .spec_b_addr = 0x5_0250_0000 },
        .{ .conv_addr = 0x5_0002_0000, .state_off = 0x40_0000, .hist_addr = 0x5_0104_0000, .spec_qkv_addr = 0x5_0260_0000, .spec_a_addr = 0x5_0270_0000, .spec_b_addr = 0x5_0280_0000 },
    };
    var attn_caches = [_]AttnCacheEntry{
        .{ .k_addr = 0x6_0000_0000, .v_addr = 0x6_0100_0000, .k_scale_addr = 0x6_0200_0000, .v_scale_addr = 0x6_0300_0000 },
    };

    var dummy_dev: kfd.KfdDevice = undefined;
    var model: Qwen4Amd = .{
        .allocator = alloc,
        .dev = &dummy_dev,
        .code_obj = undefined,
        .kernels = kernels,
        .store = undefined,
        .io_layout = IoLayout.compute(),
        .io_buf = .{ .gpu_va = 0x1_0000_0000 },
        .sl = ScratchLayout.compute(4096),
        .scratch_buf = .{ .gpu_va = 0x1_1000_0000 },
        .gdn_state_buf = .{ .gpu_va = 0x1_2000_0000 },
        .gdn_state_bank_stride = 0x60_0000,
        .embed_tokens = mkQ(0x4_0000_0000),
        .final_mixer = mkHc(0x4_0010_0000, false),
        .lm_head = mkQ(0x4_0020_0000),
        .ple = .{
            .key_proj = mkQ(0x4_0030_0000),
            .value_proj = mkQ(0x4_0040_0000),
            .norm_key = 0x4_0050_0000,
            .norm_query = 0x4_0050_1000,
            .norm_conv = 0x4_0050_2000,
            .conv1d_w = 0x4_0050_3000,
        },
        .layers = &layers,
        .mtp = .{
            .pre_fc_norm_embedding = 0x4_0100_0000,
            .pre_fc_norm_hidden = 0x4_0100_1000,
            .fc_embedding = mkQ(0x4_0110_0000),
            .fc_hidden = mkQ(0x4_0120_0000),
            .layer = layers[3],
            .final_mixer = mkHc(0x4_0130_0000, false),
        },
        .gdn_caches = &gdn_caches,
        .attn_caches = &attn_caches,
        .mtp_kv_cache = .{ .k_addr = 0x6_1000_0000, .v_addr = 0x6_1100_0000, .k_scale_addr = 0x6_1200_0000, .v_scale_addr = 0x6_1300_0000 },
        .max_ctx = 4096,
    };

    const digestGraph = struct {
        fn run(g: *const replay.AmdReplayGraph) u64 {
            var h = std.hash.Wyhash.init(0x7a6b_5c4d_3e2f_1098);
            const n: u64 = g.nodes.items.len;
            h.update(std.mem.asBytes(&n));
            for (g.nodes.items) |node| {
                h.update(std.mem.asBytes(&node.kern.kernel_object));
                h.update(std.mem.asBytes(&node.grid_groups));
                h.update(std.mem.asBytes(&node.block_threads));
                const b: u8 = @intFromBool(node.barrier_before);
                h.update(&.{b});
                const off: usize = @intCast(node.kernarg_off);
                h.update(g.staged_args.items[off .. off + node.kern.kernarg_size]);
            }
            return h.final();
        }
    }.run;

    const Case = struct { S: u32, bk: usize, bank: u1, head: bool, spec: bool };
    const cases = [_]Case{
        .{ .S = 1, .bk = 0, .bank = 0, .head = true, .spec = false },
        .{ .S = 2, .bk = 2, .bank = 1, .head = true, .spec = true },
        .{ .S = 16, .bk = 3, .bank = 0, .head = false, .spec = false },
        .{ .S = 64, .bk = 0, .bank = 0, .head = true, .spec = false },
    };
    var digests: [cases.len]u64 = undefined;
    var counts: [cases.len]usize = undefined;
    for (cases, 0..) |c, ci| {
        var g = replay.AmdReplayGraph.init(alloc);
        defer {
            g.nodes.deinit(alloc);
            g.staged_args.deinit(alloc);
        }
        try qg.recordForward(&model, &g, c.S, c.bk, c.bank, c.head, c.spec);
        counts[ci] = g.nodes.items.len;
        digests[ci] = digestGraph(&g);
    }
    try std.testing.expectEqualSlices(usize, &.{ 98, 135, 108, 114 }, &counts);
    try std.testing.expectEqualSlices(u64, &.{
        0xee20bae348e4b592,
        0x5453fc4a52ccc6d1,
        0x3027f322f508f2db,
        0x2b23fd65523b0a72,
    }, &digests);

    // Regression: keep v0.8.0 128-slot scratch size (134,414,336 B) when max_ctx <= 32768
    // and only expand to 256 slots (136,544,256 B) when bk=5 (pos >= 32768) is reachable.
    try std.testing.expectEqual(@as(u64, 134_414_336), ScratchLayout.compute(4096).total_size);
    try std.testing.expectEqual(@as(u64, 134_414_336), ScratchLayout.compute(32768).total_size);
    try std.testing.expectEqual(@as(u64, 136_544_256), ScratchLayout.compute(32769).total_size);
    try std.testing.expectEqual(@as(u64, 136_544_256), ScratchLayout.compute(65536).total_size);

    // Regression: S=2 must use S=1's exact split count across all 6 buckets (incl. bk=5 -> 128).
    for (0..6) |bk| {
        const s1 = Qwen4Amd.bucketNumSplits(bk, 1);
        const s2 = Qwen4Amd.bucketNumSplits(bk, 2);
        try std.testing.expectEqual(s1, s2);
        try std.testing.expect(2 * s2 <= MAX_SPLIT_SLOTS);
    }
    // Verify the 5 bucket edges (255, 767, 2047, 8191, 32767) transition buckets cleanly
    // and stepVerifyAndDraft refuses every edge.
    dummy_dev.queue = .{};
    model.max_ctx = 65536;
    for ([_]u32{ 255, 767, 2047, 8191, 32767 }) |edge_pos| {
        try std.testing.expectEqual(Qwen4Amd.splitBucket(edge_pos) + 1, Qwen4Amd.splitBucket(edge_pos + 1));
        model.pos = edge_pos;
        model.mtp_pos = edge_pos;
        try std.testing.expectError(error.SplitBucketEdgeUnsupported, model.stepVerifyAndDraft(10, 11));
    }
}

test {
    _ = qw;
    _ = qg;
    _ = qc;
}
