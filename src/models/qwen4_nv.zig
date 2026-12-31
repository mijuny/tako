//! Bare-metal Qwen4 35B-A3B inference engine over `hal.Device` + `NvReplayGraph`.
//!
//! Zero Vulkan, zero libcuda.so/libcudart.so, zero libc.
//! Executes the full 40-layer Qwen4 Hybrid (30 GDN + 10 FullAttn + PLE + 256E MoE +
//! 4-stream Hyper-Connections + 6-bit LM Head + 2-stage Argmax) with:
//!   - Symmetric Q8_0 KV cache (default, 2x smaller & faster long-context) or BF16 KV cache
//!   - 1-submit fused Built-in MTP S=2 speculative decoding (zero-copy ping-pong GDN states!)
//!   - Dedicated S=2 weight-sharing & expert-dedup kernels across dense, HC, MoE, and LM head
//!   - VRAM-resident `.flat` / `.chained` QMDv3/QMDv5 replay graphs + `.immediate` oracle

const std = @import("std");
const linux = std.os.linux;
const hal = @import("../hal/nv/device.zig");
const kabi = @import("../kernels/nv/abi.zig");
const sabi = @import("../kernels/abi.zig");
const nv_reg = @import("../kernels/nv/registry.zig");
const weights_mod = @import("nv/weight_store.zig");
const tensor_io = @import("../tensor_io.zig");
const tako_cache = @import("../pack/tako_cache.zig");
const nv_tier = @import("nv/q4_expert_tier.zig");
const cpu_moe = @import("../kernels/cpu/moe_q4_simd.zig");
const sampler = @import("../sampler.zig");
pub const kv_archive = @import("kv_archive.zig");
const q4c = @import("qwen4_common.zig");
const ql = @import("nv/qwen4_layout.zig");
const qg = @import("nv/qwen4_graphs.zig");
const qa = @import("nv/qwen4_archive.zig");

pub const DIM: u32 = q4c.DIM;
pub const HC_COUNT: u32 = q4c.HC_COUNT;
pub const HC_DIM: u32 = q4c.HC_DIM;
pub const NUM_LAYERS: usize = q4c.NUM_LAYERS;
pub const NUM_GDN_LAYERS: usize = q4c.NUM_GDN_LAYERS;
pub const NUM_ATTN_LAYERS: usize = q4c.NUM_ATTN_LAYERS;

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
pub const MOE_INTER: u32 = q4c.MOE_INTER;
pub const SHARED_INTER: u32 = q4c.SHARED_INTER;
pub const VOCAB: u32 = q4c.VOCAB;
pub const EOS_TOKEN_ID: u32 = q4c.EOS_TOKEN_ID;
pub const RMS_EPS: f32 = q4c.RMS_EPS;
pub const MAX_BATCH: u32 = q4c.MAX_BATCH;
pub const MTP_SPEC_BATCH: u32 = q4c.MTP_SPEC_BATCH;
pub const MAX_MOE_TILES: u32 = ql.MAX_MOE_TILES;
comptime {
    if (NUM_EXPERTS != 256) @compileError("qwen4_moe_group assumes NUM_EXPERTS == 256");
    if (MAX_MOE_TILES < (MAX_BATCH * TOP_K + 15 * NUM_EXPERTS) / 16) {
        @compileError("MAX_MOE_TILES is below worst-case tile bound for MAX_BATCH");
    }
}
pub const MAX_CANDS: u32 = q4c.MAX_CANDS;
pub const MAX_SPLIT_SLOTS: u32 = ql.MAX_SPLIT_SLOTS;
pub const MAX_SUPPORTED_CTX: u32 = ql.MAX_SUPPORTED_CTX;

pub const ExecMode = ql.ExecMode;
pub const InitOptions = ql.InitOptions;
pub const QuantLinear = ql.QuantLinear;
const HcWeights = ql.HcWeights;
const PleWeights = ql.PleWeights;
const PleMmapTable = q4c.PleMmapTable;
const LayerWeights = ql.LayerWeights;
const MtpWeights = ql.MtpWeights;
const Qwen4Kernels = ql.Qwen4Kernels;
const IoLayout = ql.IoLayout;
const VramScratchLayout = ql.VramScratchLayout;
const GdnCacheEntry = ql.GdnCacheEntry;
const AttnCacheEntry = ql.AttnCacheEntry;
const shouldFoldOne = q4c.shouldFoldOne;
const shouldKeepHostOnly = ql.shouldKeepHostOnly;
const shouldKeepHostOnlyTiered = ql.shouldKeepHostOnlyTiered;
const zeroVramBuf = ql.zeroVramBuf;
pub const StepResult = ql.StepResult;
pub const VerifyDraftResult = ql.VerifyDraftResult;
const DispatchSink = ql.DispatchSink;
const KvArchiveEntry = qa.KvArchiveEntry;

pub const Qwen4Nv = struct {
    allocator: std.mem.Allocator,
    dev: *hal.Device,
    store: weights_mod.WeightStore,
    tier_mgr: ?nv_tier.NvExpertTierManager = null,
    cpu_pool: ?cpu_moe.CpuMoePool = null,
    hybrid_moe: bool = false,
    enable_dma_promote: bool = true,
    ple_table: PleMmapTable,
    kernels: Qwen4Kernels,

    io_layout: IoLayout,
    io_buf: hal.buffer.Buffer,
    zero_stg: hal.buffer.Buffer,
    logits_host_stg: hal.buffer.Buffer,
    snap_stg: hal.buffer.Buffer,
    cand_delta: f32 = 0.0,

    sl: VramScratchLayout,
    vram_scratch: hal.buffer.Buffer,
    gdn_state_slab: hal.buffer.Buffer,
    gdn_state_bank_stride: u64,
    gdn_conv_slab: hal.buffer.Buffer,
    attn_kv_slab: hal.buffer.Buffer,
    mtp_kv_slab: ?hal.buffer.Buffer = null,
    gdn_caches: [NUM_GDN_LAYERS]GdnCacheEntry,
    attn_caches: [NUM_ATTN_LAYERS]AttnCacheEntry,
    mtp_kv_cache: AttnCacheEntry = .{ .k_addr = 0, .v_addr = 0, .k_scale_addr = 0, .v_scale_addr = 0, .kv_stride = 0 },

    embed_tokens: QuantLinear,
    final_mixer: HcWeights,
    lm_head: QuantLinear,
    ple: PleWeights,
    layers: [NUM_LAYERS]LayerWeights,
    mtp: ?MtpWeights = null,

    kv_q8: bool,
    max_ctx: u32,
    pos: u32 = 0,
    mtp_pos: u32 = 0,
    gdn_state_buf_idx: u1 = 0,
    kv_gen: u64 = 1,
    ple_prev_toks: [2]u32 = .{ EOS_TOKEN_ID, EOS_TOKEN_ID },
    ple_tok_hist: [2 + MAX_BATCH]u32 = [_]u32{EOS_TOKEN_ID} ** (2 + MAX_BATCH),
    mtp_verify_pending: bool = false,
    mtp_ready: bool = false,
    mtp_redraft_ready: bool = false,
    mtp_pending_pos0: u32 = 0,
    mtp_pending_bank: u1 = 0,
    poisoned: bool = false,

    // Multi-slot compact KV+GDN archive (VRAM-first when spare VRAM permits, Host-RAM fallback)
    kv_archive_slots: usize = 0,
    kv_archive_vram_budget: u64 = 0,
    kv_archive_vram_used: u64 = 0,
    kv_archive_host_used: u64 = 0,
    kv_archive_seq: u64 = 0,
    kv_archive: [kv_archive.MAX_SLOTS]?KvArchiveEntry = .{null} ** kv_archive.MAX_SLOTS,

    // Compiled VRAM-resident S=1 decode graphs: [mode_idx: 0=chained, 1=flat][gdn_buf_idx: 0..1][split_bucket: 0..5]
    s1_graphs: [2][2][6]?hal.nv_replay.NvReplayGraph = .{
        .{ .{ null, null, null, null, null, null }, .{ null, null, null, null, null, null } },
        .{ .{ null, null, null, null, null, null }, .{ null, null, null, null, null, null } },
    },

    // Compiled VRAM-resident S=2 fused verify+draft1 graphs: [gdn_buf_idx: 0..1][split_bucket: 0..5]
    s2_mtp_graphs: [2][6]?hal.nv_replay.NvReplayGraph = .{
        .{ null, null, null, null, null, null },
        .{ null, null, null, null, null, null },
    },

    // Compiled VRAM-resident S=MAX_BATCH prefill graphs:
    // [gdn_buf_idx: 0..1][split_idx: 0=(bk<3,1split), 1=(bk>=3,4splits)][is_last: 0=mid, 1=last]
    prefill512_graphs: [2][2][2]?hal.nv_replay.NvReplayGraph = .{
        .{ .{ null, null }, .{ null, null } },
        .{ .{ null, null }, .{ null, null } },
    },

    // Compiled VRAM-resident S=MAX_BATCH MTP-observe prefill graphs:
    // [gdn_buf_idx: 0..1][split_idx: 0..1][is_first: 0=cont, 1=first][is_last: 0=mid, 1=last]
    prefill512_mtp_graphs: [2][2][2][2]?hal.nv_replay.NvReplayGraph = .{
        .{ .{ .{ null, null }, .{ null, null } }, .{ .{ null, null }, .{ null, null } } },
        .{ .{ .{ null, null }, .{ null, null } }, .{ .{ null, null }, .{ null, null } } },
    },

    // Compiled VRAM-resident MTP rollback+draft graphs: [gdn_buf_idx][bucket][draft_next: 0=obs_only, 1=draft]
    rollback_graphs: [2][6][2]?hal.nv_replay.NvReplayGraph = .{
        .{ .{ null, null }, .{ null, null }, .{ null, null }, .{ null, null }, .{ null, null }, .{ null, null } },
        .{ .{ null, null }, .{ null, null }, .{ null, null }, .{ null, null }, .{ null, null }, .{ null, null } },
    },

    // Compiled per-layer pre-MoE graphs for CPU+GPU Hybrid MoE (`NV-7B`): [gdn_buf_idx][bucket][layer]
    hybrid_pre_graphs: [2][6][NUM_LAYERS]?hal.nv_replay.NvReplayGraph = .{
        .{.{null} ** NUM_LAYERS} ** 6,
        .{.{null} ** NUM_LAYERS} ** 6,
    },
    hybrid_head_graph: ?hal.nv_replay.NvReplayGraph = null,

    pub const STEP_TIMEOUT_NS: u64 = 10_000_000_000;
    pub const ClonedLiveSnap = qa.ClonedLiveSnap;
    pub const PrefixSnapshot = qa.PrefixSnapshot;

    pub fn prefillTimeoutNs(S: u32) u64 {
        return STEP_TIMEOUT_NS + @as(u64, S) * 100_000_000;
    }

    fn waitPrefillChunk(self: *Qwen4Nv, comp: hal.completion.Completion, S: u32) !void {
        const deadline_ns = prefillTimeoutNs(S);
        self.dev.nv.compute.chan.wait(comp, deadline_ns) catch |err| {
            std.debug.print(
                "Qwen4Nv prefill wait failed: S={d} pos={d} deadline_ms={d} err={s}\n",
                .{ S, self.pos, deadline_ns / 1_000_000, @errorName(err) },
            );
            return err;
        };
    }

    const loadQuantChecked = q4c.loadQuantChecked;
    const loadFoldedNormChecked = q4c.loadFoldedNormChecked;
    const requireBf16Checked = q4c.requireBf16ShapeChecked;
    const loadHc = q4c.loadHc;

    fn loadFullAttnMoELayer(store: *const weights_mod.WeightStore, comptime prefix_fmt: []const u8, args: anytype, tiered: bool, tier_table_va: u64, tier_layer_idx: u16) !LayerWeights {
        var b1: [256]u8 = undefined;
        const p = try std.fmt.bufPrint(&b1, prefix_fmt, args);
        var lw: LayerWeights = std.mem.zeroes(LayerWeights);
        lw.is_full_attn = true;
        lw.attn_hc = try loadHc(store, "{s}.attn_hyper_connection", .{p}, true);
        lw.mlp_hc = try loadHc(store, "{s}.mlp_hyper_connection", .{p}, true);
        lw.q_proj = try loadQuantChecked(store, "{s}.self_attn.q_proj", .{p}, ATTN_QG_DIM, DIM, 8, 64);
        lw.k_proj = try loadQuantChecked(store, "{s}.self_attn.k_proj", .{p}, ATTN_KV_DIM, DIM, 8, 64);
        lw.v_proj = try loadQuantChecked(store, "{s}.self_attn.v_proj", .{p}, ATTN_KV_DIM, DIM, 8, 64);
        lw.o_proj = try loadQuantChecked(store, "{s}.self_attn.o_proj", .{p}, DIM, ATTN_Q_DIM, 8, 64);
        lw.q_norm = try loadFoldedNormChecked(store, "{s}.self_attn.q_norm.weight", .{p}, ATTN_HD);
        lw.k_norm = try loadFoldedNormChecked(store, "{s}.self_attn.k_norm.weight", .{p}, ATTN_HD);

        lw.router_w = try requireBf16Checked(store, "{s}.mlp.gate.weight", .{p}, &.{ NUM_EXPERTS, DIM });
        if (tiered) {
            lw.expert_table_va = tier_table_va;
            lw.tier_layer_idx = tier_layer_idx;
        } else {
            lw.sw_gate = try loadQuantChecked(store, "{s}.mlp.switch_mlp.gate_proj", .{p}, @as(u64, NUM_EXPERTS) * MOE_INTER, DIM, 4, 64);
            lw.sw_up = try loadQuantChecked(store, "{s}.mlp.switch_mlp.up_proj", .{p}, @as(u64, NUM_EXPERTS) * MOE_INTER, DIM, 4, 64);
            lw.sw_down = try loadQuantChecked(store, "{s}.mlp.switch_mlp.down_proj", .{p}, @as(u64, NUM_EXPERTS) * DIM, MOE_INTER, 4, 64);
        }
        lw.sh_gate = try loadQuantChecked(store, "{s}.mlp.shared_expert.gate_proj", .{p}, SHARED_INTER, DIM, 8, 128);
        lw.sh_up = try loadQuantChecked(store, "{s}.mlp.shared_expert.up_proj", .{p}, SHARED_INTER, DIM, 8, 128);
        lw.sh_down = try loadQuantChecked(store, "{s}.mlp.shared_expert.down_proj", .{p}, DIM, SHARED_INTER, 8, 128);
        lw.sh_expert_gate = try loadQuantChecked(store, "{s}.mlp.shared_expert_gate", .{p}, 1, DIM, 8, 64);
        return lw;
    }

    pub fn init(allocator: std.mem.Allocator, dev: *hal.Device, model_dir: []const u8, max_ctx: u32) !Qwen4Nv {
        return initWithOptions(allocator, dev, model_dir, .{ .max_ctx = max_ctx });
    }

    pub fn initWithOptions(allocator: std.mem.Allocator, dev: *hal.Device, model_dir: []const u8, opts: InitOptions) !Qwen4Nv {
        if (opts.max_ctx == 0 or opts.max_ctx > MAX_SUPPORTED_CTX) return error.InvalidMaxCtx;
        const max_ctx = opts.max_ctx;
        const kv_q8 = opts.kv_q8;

        const elem_bytes: u64 = if (kv_q8) 1 else 2;
        const one_kv_data_sz: u64 = (@as(u64, ATTN_NKV) * max_ctx * ATTN_HD * elem_bytes + 255) & ~@as(u64, 255);
        const one_kv_sc_sz: u64 = if (kv_q8) ((@as(u64, ATTN_NKV) * max_ctx * 4 + 255) & ~@as(u64, 255)) else 0;
        const per_layer_kv_sz: u64 = 2 * one_kv_data_sz + 2 * one_kv_sc_sz;
        const kv_total_sz: u64 = NUM_ATTN_LAYERS * per_layer_kv_sz;
        const mtp_kv_sz: u64 = if (opts.load_mtp) per_layer_kv_sz else 0;
        const sl_est = VramScratchLayout.compute();
        const io_est = IoLayout.compute();
        const gdn_est: u64 = NUM_GDN_LAYERS * (if (opts.load_mtp) @as(u64, 2) else @as(u64, 1)) * (2 * 1024 * 1024) + 8 * 1024 * 1024;
        const graph_headroom: u64 = (if (opts.load_mtp) @as(u64, 448) else @as(u64, 320)) * 1024 * 1024;
        const vram_reserve: u64 = kv_total_sz + mtp_kv_sz + sl_est.total_size + io_est.total_size + gdn_est + graph_headroom;

        const free_vram = try dev.queryFreeVram();
        const req_vram_cap: ?u64 = if (opts.vram_budget_mb > 0)
            std.math.mul(u64, opts.vram_budget_mb, 1024 * 1024) catch return error.VramBudgetOverflow
        else
            null;
        const effective_vram_cap: u64 = if (req_vram_cap) |rc| @min(rc, free_vram) else free_vram;
        if (req_vram_cap != null and effective_vram_cap <= vram_reserve) return error.VramBudgetTooSmall;
        const full_model_vram_need: u64 = (if (opts.load_mtp) @as(u64, 21500) else @as(u64, 21000)) * 1024 * 1024;
        const use_tiered = (effective_vram_cap < full_model_vram_need) or opts.hybrid_moe;
        const total_weight_budget: u64 = effective_vram_cap -| vram_reserve;

        var opened_cache: ?tako_cache.TakoCache = null;
        defer if (opened_cache) |*c| c.deinit();
        if (opts.cache_path) |cp| {
            const expected_fp = try tako_cache.computeSourceFingerprint(allocator, model_dir);
            opened_cache = try tako_cache.TakoCache.open(allocator, cp, expected_fp);
        }

        var store = try weights_mod.WeightStore.initWithBudget(allocator, dev, if (req_vram_cap != null) total_weight_budget else null, vram_reserve);
        errdefer store.deinit();

        const skip_prefixes_no_mtp = [_][]const u8{
            "visual.",
            "vision_tower.",
            "model.visual.",
            "mtp.",
            "model.mtp.",
            "language_model.mtp.",
        };
        const skip_prefixes_with_mtp = [_][]const u8{
            "visual.",
            "vision_tower.",
            "model.visual.",
        };
        const skip_substrs_full = [_][]const u8{
            ".ngram_embedding.shards.",
            ".indexer.",
        };
        const skip_substrs_tiered = [_][]const u8{
            ".ngram_embedding.shards.",
            ".indexer.",
            ".switch_mlp.",
        };
        const loaded = if (opened_cache) |*c| blk: {
            const n_dense = try store.loadDenseFromTakoCache(
                c,
                if (opts.load_mtp) &skip_prefixes_with_mtp else &skip_prefixes_no_mtp,
                &skip_substrs_tiered,
                shouldFoldOne,
                if (use_tiered) shouldKeepHostOnlyTiered else shouldKeepHostOnly,
            );
            if (!use_tiered) {
                const n_exp = try store.loadClassicExpertsFromTakoCache(c, opts.load_mtp);
                break :blk n_dense + n_exp;
            }
            break :blk n_dense;
        } else try store.loadShardedDir(
            model_dir,
            if (opts.load_mtp) &skip_prefixes_with_mtp else &skip_prefixes_no_mtp,
            if (use_tiered) &skip_substrs_tiered else &skip_substrs_full,
            shouldFoldOne,
            if (use_tiered) shouldKeepHostOnlyTiered else shouldKeepHostOnly,
        );

        var tier_mgr: ?nv_tier.NvExpertTierManager = null;
        errdefer if (tier_mgr) |*tm| tm.deinit();
        if (use_tiered) {
            const rem_vram_for_experts = total_weight_budget -| store.vram_alloc_bytes;
            tier_mgr = try nv_tier.NvExpertTierManager.init(
                allocator,
                dev,
                model_dir,
                if (opened_cache) |*c| c else null,
                opts.load_mtp,
                rem_vram_for_experts,
            );
        }

        var cpu_pool: ?cpu_moe.CpuMoePool = null;
        errdefer if (cpu_pool) |*cp| cp.deinit();
        if (use_tiered and opts.hybrid_moe) {
            cpu_pool = try cpu_moe.CpuMoePool.init(allocator, opts.cpu_threads);
        }

        if (tier_mgr) |tm| {
            std.debug.print("Qwen4-tako NV-7B loaded {d} dense + {d} tiered experts ({d} VRAM hot [{d:.2} GiB] / {d} RAM [{d:.2} GiB]; dense VRAM={d:.2} GiB; KV={s}; MTP={s}; hybrid={}; dma_promote={}; cache={})\n", .{
                loaded,
                tm.stats.total_experts,
                tm.stats.vram_slots,
                @as(f64, @floatFromInt(tm.stats.vram_bytes)) / (1024.0 * 1024.0 * 1024.0),
                tm.stats.total_experts -| tm.stats.vram_slots,
                @as(f64, @floatFromInt(tm.stats.host_bytes)) / (1024.0 * 1024.0 * 1024.0),
                @as(f64, @floatFromInt(store.vram_bytes)) / (1024.0 * 1024.0 * 1024.0),
                if (kv_q8) "Q8_0" else "BF16",
                if (opts.load_mtp) "ON" else "OFF",
                opts.hybrid_moe,
                opts.enable_dma_promote,
                opts.cache_path != null,
            });
        } else {
            std.debug.print("Qwen4-tako loaded {d} tensors ({d:.2} GiB total: {d:.2} GiB VRAM/{d} slabs + {d:.2} GiB RAM/{d} slabs; KV={s}; MTP={s})\n", .{
                loaded,
                @as(f64, @floatFromInt(store.total_bytes)) / (1024.0 * 1024.0 * 1024.0),
                @as(f64, @floatFromInt(store.vram_bytes)) / (1024.0 * 1024.0 * 1024.0),
                store.vram_slabs.items.len,
                @as(f64, @floatFromInt(store.host_bytes)) / (1024.0 * 1024.0 * 1024.0),
                store.host_slabs.items.len,
                if (kv_q8) "Q8_0" else "BF16",
                if (opts.load_mtp) "ON" else "OFF",
            });
        }

        var ple_table = try PleMmapTable.initFromStore(allocator, model_dir, &store, opts.skip_ple_madvise);
        errdefer ple_table.deinit();

        var kernels = try Qwen4Kernels.loadAll(dev);
        errdefer kernels.unloadAll(dev);

        const io_layout = IoLayout.compute();
        var io_buf = try dev.allocBuffer(io_layout.total_size, .host_coherent, .bulk, true);
        errdefer dev.freeBuffer(&io_buf);
        @memset(io_buf.hostSlice().?, 0);

        var zero_stg = try dev.allocBuffer(4 * 1024 * 1024, .host_upload_wc, .bulk, true);
        errdefer dev.freeBuffer(&zero_stg);
        @memset(zero_stg.hostSlice().?, 0);
        hal.nv_memory.cpuStoreFence();

        var logits_host_stg = try dev.allocBuffer(@as(u64, VOCAB) * 2, .host_readback_cached, .bulk, true);
        errdefer dev.freeBuffer(&logits_host_stg);

        var snap_stg = try dev.allocBuffer(4 * 1024 * 1024, .host_coherent, .bulk, true);
        errdefer dev.freeBuffer(&snap_stg);
        @memset(snap_stg.hostSlice().?, 0);
        @memset(logits_host_stg.hostSlice().?, 0);

        const sl = VramScratchLayout.compute();
        var vram_scratch = try dev.allocBuffer(sl.total_size, .vram_local, .bulk, false);
        errdefer dev.freeBuffer(&vram_scratch);
        try zeroVramBuf(dev, &vram_scratch, &zero_stg, 0, sl.total_size);

        const one_state_sz: u64 = (@as(u64, GDN_NV) * GDN_DV * GDN_DK * 4 + 255) & ~@as(u64, 255);
        const gdn_state_bank_stride: u64 = NUM_GDN_LAYERS * one_state_sz;
        const gdn_banks: u64 = if (opts.load_mtp) 2 else 1;
        const gdn_state_total: u64 = gdn_banks * gdn_state_bank_stride;
        var gdn_state_slab = try dev.allocBuffer(gdn_state_total, .vram_local, .bulk, false);
        errdefer dev.freeBuffer(&gdn_state_slab);
        try zeroVramBuf(dev, &gdn_state_slab, &zero_stg, 0, gdn_state_total);

        const conv_sz: u64 = (3 * GDN_CONV_DIM * 2 + 255) & ~@as(u64, 255);
        const hist_sz: u64 = ((3 + MTP_SPEC_BATCH) * GDN_CONV_DIM * 2 + 255) & ~@as(u64, 255);
        const spec_qkv_sz: u64 = (MTP_SPEC_BATCH * GDN_CONV_DIM * 2 + 255) & ~@as(u64, 255);
        const spec_ab_sz: u64 = (MTP_SPEC_BATCH * GDN_NV * 2 + 255) & ~@as(u64, 255);
        const per_layer_conv_sz: u64 = if (opts.load_mtp) (conv_sz + hist_sz + spec_qkv_sz + 2 * spec_ab_sz) else conv_sz;
        const gdn_conv_total: u64 = NUM_GDN_LAYERS * per_layer_conv_sz;
        var gdn_conv_slab = try dev.allocBuffer(gdn_conv_total, .vram_local, .bulk, false);
        errdefer dev.freeBuffer(&gdn_conv_slab);
        try zeroVramBuf(dev, &gdn_conv_slab, &zero_stg, 0, gdn_conv_total);

        var gdn_caches: [NUM_GDN_LAYERS]GdnCacheEntry = undefined;
        for (0..NUM_GDN_LAYERS) |idx| {
            const cb = gdn_conv_slab.gpu_va + idx * per_layer_conv_sz;
            gdn_caches[idx] = .{
                .conv_addr = cb,
                .hist_addr = if (opts.load_mtp) (cb + conv_sz) else 0,
                .spec_qkv_addr = if (opts.load_mtp) (cb + conv_sz + hist_sz) else 0,
                .spec_a_addr = if (opts.load_mtp) (cb + conv_sz + hist_sz + spec_qkv_sz) else 0,
                .spec_b_addr = if (opts.load_mtp) (cb + conv_sz + hist_sz + spec_qkv_sz + spec_ab_sz) else 0,
                .state_off = idx * one_state_sz,
            };
        }

        var attn_kv_slab = try dev.allocBuffer(kv_total_sz, .vram_local, .bulk, false);
        errdefer dev.freeBuffer(&attn_kv_slab);

        var attn_caches: [NUM_ATTN_LAYERS]AttnCacheEntry = undefined;
        for (0..NUM_ATTN_LAYERS) |idx| {
            const lb = attn_kv_slab.gpu_va + idx * per_layer_kv_sz;
            attn_caches[idx] = .{
                .k_addr = lb,
                .v_addr = lb + one_kv_data_sz,
                .k_scale_addr = if (kv_q8) (lb + 2 * one_kv_data_sz) else 0,
                .v_scale_addr = if (kv_q8) (lb + 2 * one_kv_data_sz + one_kv_sc_sz) else 0,
                .kv_stride = max_ctx * ATTN_HD,
            };
        }

        var mtp_kv_slab: ?hal.buffer.Buffer = null;
        var mtp_kv_cache: AttnCacheEntry = .{ .k_addr = 0, .v_addr = 0, .k_scale_addr = 0, .v_scale_addr = 0, .kv_stride = 0 };
        errdefer if (mtp_kv_slab) |*b| dev.freeBuffer(b);
        if (opts.load_mtp) {
            const mb = try dev.allocBuffer(per_layer_kv_sz, .vram_local, .bulk, false);
            mtp_kv_slab = mb;
            mtp_kv_cache = .{
                .k_addr = mb.gpu_va,
                .v_addr = mb.gpu_va + one_kv_data_sz,
                .k_scale_addr = if (kv_q8) (mb.gpu_va + 2 * one_kv_data_sz) else 0,
                .v_scale_addr = if (kv_q8) (mb.gpu_va + 2 * one_kv_data_sz + one_kv_sc_sz) else 0,
                .kv_stride = max_ctx * ATTN_HD,
            };
        }

        const embed_tokens = try loadQuantChecked(&store, "language_model.model.embed_tokens", .{}, VOCAB, DIM, 8, 64);
        const final_mixer = try loadHc(&store, "language_model.model.hyper_connection_mixer", .{}, false);
        const lm_head = try loadQuantChecked(&store, "language_model.lm_head", .{}, VOCAB, DIM, 6, 64);

        const ple_cw_t = try store.require("language_model.model.layers.1.ple.conv1d.weight");
        if (ple_cw_t.bytes != @as(u64, HC_DIM) * 4 * 2) return error.TensorShapeMismatch;
        const ple = PleWeights{
            .key_proj = try loadQuantChecked(&store, "language_model.model.layers.1.ple.key_proj", .{}, HC_DIM, DIM, 8, 64),
            .value_proj = try loadQuantChecked(&store, "language_model.model.layers.1.ple.value_proj", .{}, DIM, DIM, 8, 64),
            .norm_key = try loadFoldedNormChecked(&store, "language_model.model.layers.1.ple.norm_key.weight", .{}, HC_DIM),
            .norm_query = try loadFoldedNormChecked(&store, "language_model.model.layers.1.ple.norm_query.weight", .{}, HC_DIM),
            .norm_conv = try loadFoldedNormChecked(&store, "language_model.model.layers.1.ple.norm_conv.weight", .{}, HC_DIM),
            .conv1d_w = ple_cw_t.addr,
        };

        var layers: [NUM_LAYERS]LayerWeights = undefined;
        var gdn_i: usize = 0;
        var attn_i: usize = 0;
        for (0..NUM_LAYERS) |i| {
            const is_full = (i % 4 == 3);
            const t_va: u64 = if (tier_mgr) |*tm| tm.tableGpuVa(i) else 0;
            if (is_full) {
                var lw = try loadFullAttnMoELayer(&store, "language_model.model.layers.{d}", .{i}, use_tiered, t_va, @intCast(i));
                lw.attn_idx = attn_i;
                attn_i += 1;
                layers[i] = lw;
            } else {
                var lw: LayerWeights = std.mem.zeroes(LayerWeights);
                lw.is_full_attn = false;
                lw.has_ple = (i == 1);
                lw.gdn_idx = gdn_i;
                gdn_i += 1;

                lw.attn_hc = try loadHc(&store, "language_model.model.layers.{d}.attn_hyper_connection", .{i}, true);
                lw.mlp_hc = try loadHc(&store, "language_model.model.layers.{d}.mlp_hyper_connection", .{i}, true);
                lw.in_proj_qkv = try loadQuantChecked(&store, "language_model.model.layers.{d}.linear_attn.in_proj_qkv", .{i}, GDN_CONV_DIM, DIM, 8, 64);
                lw.in_proj_z = try loadQuantChecked(&store, "language_model.model.layers.{d}.linear_attn.in_proj_z", .{i}, GDN_VAL_DIM, DIM, 8, 64);
                lw.in_proj_a = try loadQuantChecked(&store, "language_model.model.layers.{d}.linear_attn.in_proj_a", .{i}, GDN_NV, DIM, 8, 64);
                lw.in_proj_b = try loadQuantChecked(&store, "language_model.model.layers.{d}.linear_attn.in_proj_b", .{i}, GDN_NV, DIM, 8, 64);
                lw.out_proj_gdn = try loadQuantChecked(&store, "language_model.model.layers.{d}.linear_attn.out_proj", .{i}, DIM, GDN_VAL_DIM, 8, 64);
                const gdn_cw_t = try store.requireFmt("language_model.model.layers.{d}.linear_attn.conv1d.weight", .{i});
                if (!std.mem.eql(u8, gdn_cw_t.dtype, "BF16") or gdn_cw_t.bytes != @as(u64, GDN_CONV_DIM) * 4 * 2) return error.TensorShapeMismatch;
                lw.gdn_conv_w = gdn_cw_t.addr;
                lw.gdn_A_log = try requireBf16Checked(&store, "language_model.model.layers.{d}.linear_attn.A_log", .{i}, &.{GDN_NV});
                lw.gdn_dt_bias = try requireBf16Checked(&store, "language_model.model.layers.{d}.linear_attn.dt_bias", .{i}, &.{GDN_NV});
                const gdn_norm_t = try store.requireFmt("language_model.model.layers.{d}.linear_attn.norm.weight", .{i});
                if (gdn_norm_t.folded_one) return error.UnexpectedFoldedGdnNorm;
                if (!std.mem.eql(u8, gdn_norm_t.dtype, "BF16") or gdn_norm_t.ndim != 1 or gdn_norm_t.shape[0] != GDN_DV or gdn_norm_t.bytes != @as(u64, GDN_DV) * 2) return error.TensorShapeMismatch;
                lw.gdn_norm_w = gdn_norm_t.addr;

                lw.router_w = try requireBf16Checked(&store, "language_model.model.layers.{d}.mlp.gate.weight", .{i}, &.{ NUM_EXPERTS, DIM });
                if (use_tiered) {
                    lw.expert_table_va = t_va;
                    lw.tier_layer_idx = @intCast(i);
                } else {
                    lw.sw_gate = try loadQuantChecked(&store, "language_model.model.layers.{d}.mlp.switch_mlp.gate_proj", .{i}, @as(u64, NUM_EXPERTS) * MOE_INTER, DIM, 4, 64);
                    lw.sw_up = try loadQuantChecked(&store, "language_model.model.layers.{d}.mlp.switch_mlp.up_proj", .{i}, @as(u64, NUM_EXPERTS) * MOE_INTER, DIM, 4, 64);
                    lw.sw_down = try loadQuantChecked(&store, "language_model.model.layers.{d}.mlp.switch_mlp.down_proj", .{i}, @as(u64, NUM_EXPERTS) * DIM, MOE_INTER, 4, 64);
                }
                lw.sh_gate = try loadQuantChecked(&store, "language_model.model.layers.{d}.mlp.shared_expert.gate_proj", .{i}, SHARED_INTER, DIM, 8, 128);
                lw.sh_up = try loadQuantChecked(&store, "language_model.model.layers.{d}.mlp.shared_expert.up_proj", .{i}, SHARED_INTER, DIM, 8, 128);
                lw.sh_down = try loadQuantChecked(&store, "language_model.model.layers.{d}.mlp.shared_expert.down_proj", .{i}, DIM, SHARED_INTER, 8, 128);
                lw.sh_expert_gate = try loadQuantChecked(&store, "language_model.model.layers.{d}.mlp.shared_expert_gate", .{i}, 1, DIM, 8, 64);
                layers[i] = lw;
            }
        }

        var mtp: ?MtpWeights = null;
        if (opts.load_mtp) {
            const mtp_t_va: u64 = if (tier_mgr) |*tm| tm.tableGpuVa(nv_tier.MTP_SLOT_IDX) else 0;
            mtp = .{
                .pre_fc_norm_embedding = try loadFoldedNormChecked(&store, "mtp.pre_fc_norm_embedding.weight", .{}, DIM),
                .pre_fc_norm_hidden = try loadFoldedNormChecked(&store, "mtp.pre_fc_norm_hidden.weight", .{}, HC_DIM),
                .fc_embedding = try loadQuantChecked(&store, "mtp.fc_embedding", .{}, DIM, DIM, 8, 64),
                .fc_hidden = try loadQuantChecked(&store, "mtp.fc_hidden", .{}, DIM, DIM, 8, 64),
                .layer = try loadFullAttnMoELayer(&store, "mtp.layers.0", .{}, use_tiered, mtp_t_va, nv_tier.MTP_SLOT_IDX),
                .final_mixer = try loadHc(&store, "mtp.hyper_connection_mixer", .{}, false),
            };
        }

        const post_free_vram = dev.queryFreeVram() catch 0;
        const arch_slots = @min(opts.kv_archive_slots, kv_archive.MAX_SLOTS);
        const arch_vram_headroom: u64 = 2048 * 1024 * 1024;
        const arch_vram_budget: u64 = if (arch_slots > 0 and !use_tiered and post_free_vram > arch_vram_headroom)
            @min(post_free_vram - arch_vram_headroom, 4096 * 1024 * 1024)
        else
            0;

        return .{
            .allocator = allocator,
            .dev = dev,
            .store = store,
            .tier_mgr = tier_mgr,
            .cpu_pool = cpu_pool,
            .hybrid_moe = use_tiered and opts.hybrid_moe,
            .enable_dma_promote = opts.enable_dma_promote,
            .ple_table = ple_table,
            .kernels = kernels,
            .io_layout = io_layout,
            .io_buf = io_buf,
            .zero_stg = zero_stg,
            .logits_host_stg = logits_host_stg,
            .snap_stg = snap_stg,
            .sl = sl,
            .vram_scratch = vram_scratch,
            .gdn_state_slab = gdn_state_slab,
            .gdn_state_bank_stride = gdn_state_bank_stride,
            .gdn_conv_slab = gdn_conv_slab,
            .attn_kv_slab = attn_kv_slab,
            .mtp_kv_slab = mtp_kv_slab,
            .gdn_caches = gdn_caches,
            .attn_caches = attn_caches,
            .mtp_kv_cache = mtp_kv_cache,
            .embed_tokens = embed_tokens,
            .final_mixer = final_mixer,
            .lm_head = lm_head,
            .ple = ple,
            .layers = layers,
            .mtp = mtp,
            .kv_q8 = kv_q8,
            .max_ctx = max_ctx,
            .kv_archive_slots = arch_slots,
            .kv_archive_vram_budget = arch_vram_budget,
        };
    }

    pub fn deinitChecked(self: *Qwen4Nv) !void {
        // Always stop & join host CPU worker threads independently of GPU fault state!
        if (self.cpu_pool) |*cp| {
            cp.deinit();
            self.cpu_pool = null;
        }
        // Require proven GPU quiescence BEFORE releasing ANY graph, slab, or weight buffer!
        if (self.isDeviceFaulted()) return error.ModelTeardownFailed;
        self.dev.drainAll(STEP_TIMEOUT_NS) catch {
            return error.ModelTeardownFailed;
        };
        var had_err = false;
        const freeGraphSlot = struct {
            fn f(dev: *hal.Device, g_opt: *?hal.nv_replay.NvReplayGraph, err_flag: *bool) void {
                if (g_opt.*) |*g| {
                    g.deinitChecked(&dev.nv.rm, &dev.nv.uvm, &dev.nv.mem, &dev.nv.compute) catch {
                        err_flag.* = true;
                        return;
                    };
                    g_opt.* = null;
                }
            }
        }.f;
        for (&self.s1_graphs) |*mode_arr| {
            for (mode_arr) |*bank_arr| {
                for (bank_arr) |*g_opt| freeGraphSlot(self.dev, g_opt, &had_err);
            }
        }
        for (&self.s2_mtp_graphs) |*bank_arr| {
            for (bank_arr) |*g_opt| freeGraphSlot(self.dev, g_opt, &had_err);
        }
        for (&self.prefill512_graphs) |*bank_arr| {
            for (bank_arr) |*sp_arr| {
                for (sp_arr) |*g_opt| freeGraphSlot(self.dev, g_opt, &had_err);
            }
        }
        for (&self.prefill512_mtp_graphs) |*bank_arr| {
            for (bank_arr) |*sp_arr| {
                for (sp_arr) |*f_arr| {
                    for (f_arr) |*g_opt| freeGraphSlot(self.dev, g_opt, &had_err);
                }
            }
        }
        for (&self.rollback_graphs) |*bank_arr| {
            for (bank_arr) |*bk_arr| {
                for (bk_arr) |*g_opt| freeGraphSlot(self.dev, g_opt, &had_err);
            }
        }
        for (&self.hybrid_pre_graphs) |*bank_arr| {
            for (bank_arr) |*bk_arr| {
                for (bk_arr) |*g_opt| freeGraphSlot(self.dev, g_opt, &had_err);
            }
        }
        freeGraphSlot(self.dev, &self.hybrid_head_graph, &had_err);
        if (had_err) return error.ModelTeardownFailed;

        self.clearKvArchiveChecked() catch {
            had_err = true;
        };
        if (self.mtp_kv_slab) |*b| {
            self.dev.freeBufferChecked(b) catch {
                had_err = true;
            };
            self.mtp_kv_slab = null;
        }
        self.dev.freeBufferChecked(&self.attn_kv_slab) catch {
            had_err = true;
        };
        self.dev.freeBufferChecked(&self.gdn_conv_slab) catch {
            had_err = true;
        };
        self.dev.freeBufferChecked(&self.gdn_state_slab) catch {
            had_err = true;
        };
        self.dev.freeBufferChecked(&self.vram_scratch) catch {
            had_err = true;
        };
        self.dev.freeBufferChecked(&self.snap_stg) catch {
            had_err = true;
        };
        self.dev.freeBufferChecked(&self.logits_host_stg) catch {
            had_err = true;
        };
        self.dev.freeBufferChecked(&self.zero_stg) catch {
            had_err = true;
        };
        self.dev.freeBufferChecked(&self.io_buf) catch {
            had_err = true;
        };
        self.kernels.unloadAllChecked(self.dev) catch {
            had_err = true;
        };
        self.ple_table.deinit();
        if (self.cpu_pool) |*cp| {
            cp.deinit();
            self.cpu_pool = null;
        }
        if (self.tier_mgr) |*tm| {
            tm.deinitChecked() catch {
                had_err = true;
            };
            self.tier_mgr = null;
        }
        self.store.deinitChecked() catch {
            had_err = true;
        };
        if (had_err) return error.ModelTeardownFailed;
    }

    pub fn deinit(self: *Qwen4Nv) void {
        self.deinitChecked() catch {};
    }

    pub fn isDeviceFaulted(self: *const Qwen4Nv) bool {
        return self.dev.isDeviceFaulted();
    }

    pub fn resetCache(self: *Qwen4Nv) !void {
        self.poisoned = true;
        if (self.isDeviceFaulted()) return error.DeviceFaulted;
        try self.dev.drainAll(STEP_TIMEOUT_NS);
        self.mtp_verify_pending = false;
        try zeroVramBuf(self.dev, &self.gdn_state_slab, &self.zero_stg, 0, self.gdn_state_slab.requested_size);
        try zeroVramBuf(self.dev, &self.gdn_conv_slab, &self.zero_stg, 0, self.gdn_conv_slab.requested_size);
        try zeroVramBuf(self.dev, &self.vram_scratch, &self.zero_stg, self.sl.ple_conv_state, 9 * HC_DIM * 2);
        try zeroVramBuf(self.dev, &self.vram_scratch, &self.zero_stg, self.sl.gdn_sync, 1024);
        try zeroVramBuf(self.dev, &self.vram_scratch, &self.zero_stg, self.sl.router_sync, MAX_BATCH * 128);
        self.ple_prev_toks = .{ EOS_TOKEN_ID, EOS_TOKEN_ID };
        self.ple_tok_hist = [_]u32{EOS_TOKEN_ID} ** (2 + MAX_BATCH);
        self.pos = 0;
        self.mtp_pos = 0;
        self.mtp_ready = false;
        self.mtp_redraft_ready = false;
        self.gdn_state_buf_idx = 0;
        self.bumpKvGen();
        self.poisoned = false;
    }

    pub inline fn bumpKvGen(self: *Qwen4Nv) void {
        self.kv_gen +%= 1;
        if (self.kv_gen == 0) self.kv_gen = 1;
    }

    pub inline fn ioAddr(self: *const Qwen4Nv, off: u64) u64 {
        return self.io_buf.gpu_va + off;
    }

    pub inline fn dAddr(self: *const Qwen4Nv, off: u64) u64 {
        return self.vram_scratch.gpu_va + off;
    }

    pub inline fn gdnStateAddrFor(self: *const Qwen4Nv, gc: GdnCacheEntry, bank: u1) u64 {
        return self.gdn_state_slab.gpu_va + @as(u64, bank) * self.gdn_state_bank_stride + gc.state_off;
    }

    pub fn splitBucket(p: u32) usize {
        return q4c.splitBucket6(p);
    }

    pub fn bucketNumSplits(bk: usize, S: u32) u32 {
        return q4c.bucketNumSplits6(bk, S, MAX_SPLIT_SLOTS);
    }

    pub fn prefillNumSplits(bk: usize, S: u32) u32 {
        if (bk < 3) return 1;
        const cap: u32 = @min(@as(u32, 16), MAX_SPLIT_SLOTS / @max(S, 1));
        return @max(@as(u32, 1), cap);
    }

    fn validateTokens(tokens: []const u32) !void {
        for (tokens) |t| {
            if (t >= VOCAB) return error.InvalidTokenId;
        }
    }

    fn prepareHostInputsStaged(self: *Qwen4Nv, tokens: []const u32, pos0: u32, mtp_pos0: u32) [2]u32 {
        const base = self.io_buf.hostSlice().?;
        const tok_dst: [*]u32 = @ptrCast(@alignCast(base.ptr + @as(usize, @intCast(self.io_layout.tok_ids))));
        const ctrl_dst: [*]u32 = @ptrCast(@alignCast(base.ptr + @as(usize, @intCast(self.io_layout.step_ctrl))));
        const ple_dst: [*]u16 = @ptrCast(@alignCast(base.ptr + @as(usize, @intCast(self.io_layout.ple_emb))));

        for (tokens, 0..) |t, i| tok_dst[i] = t;
        ctrl_dst[0] = pos0;
        ctrl_dst[16] = mtp_pos0;
        ctrl_dst[32] = mtp_pos0 + 1;
        const next_prev = self.ple_table.lookupBatchStaged(tokens, self.ple_prev_toks, &self.ple_tok_hist, ple_dst);
        hal.nv_memory.cpuStoreFence();
        return next_prev;
    }

    fn readHostOutput(self: *const Qwen4Nv) !struct { tok: u32, val: f32 } {
        hal.nv_memory.cpuFullFence();
        const base = self.io_buf.hostSlice().?;
        const out_tok: *const u32 = @ptrCast(@alignCast(base.ptr + @as(usize, @intCast(self.io_layout.out_tok))));
        const out_val: *const f32 = @ptrCast(@alignCast(base.ptr + @as(usize, @intCast(self.io_layout.out_val))));
        if (out_tok.* >= VOCAB) return error.InvalidModelOutput;
        return .{ .tok = out_tok.*, .val = out_val.* };
    }

    fn recordAndPromoteTieredRouting(self: *Qwen4Nv) !void {
        if (self.tier_mgr) |*tm| {
            hal.nv_memory.cpuFullFence();
            const base = self.io_buf.hostSlice().?;
            const all_idx: [*]const u32 = @ptrCast(@alignCast(base.ptr + @as(usize, @intCast(self.io_layout.tier_top8_all))));
            var promos_this_step: u32 = 0;
            for (0..NUM_LAYERS) |l| {
                const before = tm.stats.dma_promotions;
                const allow = self.enable_dma_promote and promos_this_step < 8;
                const ids_ptr: *const [TOP_K]u32 = @ptrCast(all_idx + l * TOP_K);
                try tm.recordLayerRouting(l, ids_ptr, allow);
                if (tm.stats.dma_promotions > before) promos_this_step += 1;
            }
        }
    }

    /// Execute one S=1 decode step in CPU+GPU Hybrid MoE mode (`NV-7B`):
    ///   - GPU executes dense layers + router + shared expert + VRAM-resident hot experts
    ///   - Persistent AVX2/FMA `CpuMoePool` concurrently executes RAM-resident cold experts
    ///     directly from pinned RAM (transferring only 4 KiB activation + 8 KiB output!)
    fn stepOneHybrid(self: *Qwen4Nv, tok_id: u32) !StepResult {
        const tm = &(self.tier_mgr orelse return error.TierManagerNotLoaded);
        const pool = &(self.cpu_pool orelse return error.CpuPoolNotLoaded);
        const toks = [_]u32{tok_id};
        const next_prev = self.prepareHostInputsStaged(&toks, self.pos, self.mtp_pos);
        const bk = splitBucket(self.pos);
        const bank = self.gdn_state_buf_idx;

        errdefer self.poisoned = true;
        const base = self.io_buf.hostSlice().?;
        const hyb_mixed: *const [DIM]u16 = @ptrCast(@alignCast(base.ptr + @as(usize, @intCast(self.io_layout.hybrid_mixed))));
        const hyb_idx: *const [TOP_K]u32 = @ptrCast(@alignCast(base.ptr + @as(usize, @intCast(self.io_layout.hybrid_idx))));
        const hyb_w: *const [TOP_K]f32 = @ptrCast(@alignCast(base.ptr + @as(usize, @intCast(self.io_layout.hybrid_w))));
        const hyb_cpu_out: *[DIM]f32 = @ptrCast(@alignCast(base.ptr + @as(usize, @intCast(self.io_layout.hybrid_cpu_out))));

        var total_dispatches: u32 = 0;
        var promos_this_step: u32 = 0;

        for (0..NUM_LAYERS) |l| {
            const lw = self.layers[l];
            if (self.hybrid_pre_graphs[bank][bk][l] == null) {
                var g = hal.nv_replay.NvReplayGraph.init(self.allocator);
                errdefer g.deinit(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, &self.dev.nv.compute);
                var sink = DispatchSink{ .target = .{ .graph = &g } };

                if (l == 0) {
                    const emb = sabi.Qwen4EmbedAffine8Args{
                        .w_addr = self.embed_tokens.w,
                        .s_addr = self.embed_tokens.s,
                        .b_addr = self.embed_tokens.b,
                        .out_bf16 = self.dAddr(self.sl.hyper),
                        .tok_ids_addr = self.ioAddr(self.io_layout.tok_ids),
                        .tok_id = 0,
                        .dim = DIM,
                        .group_size = 64,
                        .tile_count = HC_COUNT,
                        .ple_src_addr = self.ioAddr(self.io_layout.ple_emb),
                        .ple_dst_addr = self.dAddr(self.sl.ple_emb_vram),
                    };
                    try sink.dispatch(&self.kernels.embed_affine8, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &emb);
                    sink.barrier();
                }

                try qg.recordLayerPreMoe(self, &sink, l, 1, bk, bank, false);

                // Router (writing top8_idx & top8_w directly to coherent io_buf) + Shared Expert + 4 KiB mixed copy!
                const rp0 = sabi.Qwen4MoeRouterArgs{
                    .x_addr = self.dAddr(self.sl.mixed),
                    .w_addr = lw.router_w,
                    .idx_out_addr = self.ioAddr(self.io_layout.hybrid_idx),
                    .w_out_addr = self.ioAddr(self.io_layout.hybrid_w),
                    .dim = DIM,
                    .num_experts = NUM_EXPERTS,
                    .top_k = TOP_K,
                    .phase = 0,
                    .logits_addr = self.dAddr(self.sl.router_logits),
                    .sync_addr = self.dAddr(self.sl.router_sync),
                };
                try sink.dispatch(&self.kernels.moe_router, .{ NUM_EXPERTS / 4, 1, 1 }, .{ 128, 1, 1 }, &rp0);

                const sh_gu = sabi.Qwen4ShGateUpArgs{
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
                try sink.dispatch(&self.kernels.sh_gate_up, .{ SHARED_INTER / 4, 1, 1 }, .{ 128, 1, 1 }, &sh_gu);
                try qg.recordQmm8(self, &sink, lw.sh_expert_gate, self.dAddr(self.sl.mixed), self.dAddr(self.sl.sh_egate), 0, 1, DIM, 64, 1, 0);

                // Copy 4 KiB BF16 activation `mixed` -> `io_buf.hybrid_mixed` concurrently with router/shared!
                const cp_m = sabi.Qwen4MtpPrepArgs{
                    .a_addr = self.dAddr(self.sl.mixed),
                    .b_addr = 0,
                    .c_addr = self.ioAddr(self.io_layout.hybrid_mixed),
                    .dim = DIM,
                    .eps = 0.0,
                    .mode = 2,
                };
                try sink.dispatch(&self.kernels.mtp_prep, .{ DIM / 256, 1, 1 }, .{ 256, 1, 1 }, &cp_m);
                sink.barrier();
                try qg.recordQmm8(self, &sink, lw.sh_down, self.dAddr(self.sl.sh_mid), self.dAddr(self.sl.sh_out), 0, DIM, SHARED_INTER, 128, 1, 0);
                sink.sysBarrier();

                try g.compileFlatVram(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, &self.dev.nv.copy);
                self.hybrid_pre_graphs[bank][bk][l] = g;
            }

            const pre_g = &self.hybrid_pre_graphs[bank][bk][l].?;
            total_dispatches += @intCast(pre_g.nodes.items.len);
            const pre_comp = try pre_g.submitAsync(&self.dev.nv.rm, &self.dev.nv.compute);
            try self.dev.nv.compute.chan.wait(pre_comp, STEP_TIMEOUT_NS);
            pre_g.in_flight = hal.completion.Completion.none;

            hal.nv_memory.cpuFullFence();
            const ids = hyb_idx.*;
            const ws = hyb_w.*;

            var hot_cnt: usize = 0;
            var cold_jobs: [TOP_K]cpu_moe.ExpertJob = undefined;
            var cold_cnt: usize = 0;
            for (0..TOP_K) |k| {
                const eid = ids[k];
                if (eid >= NUM_EXPERTS) return error.InvalidModelOutput;
                if (tm.isResident(l, eid)) {
                    hot_cnt += 1;
                } else {
                    cold_jobs[cold_cnt] = .{
                        .block_ptr = tm.expertHostPtr(l, eid),
                        .weight = ws[k],
                    };
                    cold_cnt += 1;
                }
            }

            // Overlap GPU hot-expert gate_up (VRAM) with CPU SIMD cold-expert execution (RAM)!
            var hot_comp: ?hal.completion.Completion = null;
            if (hot_cnt > 0) {
                const gu_t = kabi.NvMoeGateUpTierArgs{
                    .x_addr = self.dAddr(self.sl.mixed),
                    .table_addr = lw.expert_table_va,
                    .idx_addr = self.ioAddr(self.io_layout.hybrid_idx),
                    .out_addr = self.dAddr(self.sl.moe_mid),
                    .H = MOE_INTER,
                    .K = DIM,
                    .top_k = TOP_K,
                    .group_size = 64,
                    .num_experts = NUM_EXPERTS,
                    .skip_cold = if (cold_cnt > 0) 1 else 0,
                };
                hot_comp = try self.dev.dispatchAsync(&self.kernels.moe_gate_up_tier, .{ MOE_INTER / 4, TOP_K, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&gu_t), 0);
                total_dispatches += 1;
            }
            if (cold_cnt > 0) {
                pool.executeBatch(hyb_mixed, cold_jobs[0..cold_cnt], hyb_cpu_out);
                tm.stats.cpu_experts += cold_cnt;
                hal.nv_memory.cpuStoreFence();
            }
            if (hot_comp) |hc| {
                try self.dev.nv.compute.chan.wait(hc, STEP_TIMEOUT_NS);
            }

            const dn_t = kabi.NvMoeDownFusedTierArgs{
                .mid_addr = self.dAddr(self.sl.moe_mid),
                .table_addr = lw.expert_table_va,
                .idx_addr = self.ioAddr(self.io_layout.hybrid_idx),
                .rw_addr = self.ioAddr(self.io_layout.hybrid_w),
                .sh_out_addr = self.dAddr(self.sl.sh_out),
                .sh_egate_addr = self.dAddr(self.sl.sh_egate),
                .hc_inject_addr = self.dAddr(self.sl.hc_inject),
                .hyper_addr = self.dAddr(self.sl.hyper),
                .M = DIM,
                .K = MOE_INTER,
                .num_experts = NUM_EXPERTS,
                .cpu_out_addr = if (cold_cnt > 0) self.ioAddr(self.io_layout.hybrid_cpu_out) else 0,
            };
            const dn_comp = try self.dev.dispatchAsync(&self.kernels.moe_down_fused_tier, .{ DIM / 4, 1, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&dn_t), 0);
            total_dispatches += 1;

            // Record routing & optionally promote hot expert via DMA_COPY once `down` retires!
            if (self.enable_dma_promote and promos_this_step < 8 and cold_cnt > 0) {
                try self.dev.nv.compute.chan.wait(dn_comp, STEP_TIMEOUT_NS);
                const before = tm.stats.dma_promotions;
                try tm.recordLayerRouting(l, &ids, true);
                if (tm.stats.dma_promotions > before) promos_this_step += 1;
            } else {
                try tm.recordLayerRouting(l, &ids, false);
            }
        }

        // Final HC Mixer + 6-bit LM Head + 2-stage Argmax + CandCompact
        if (self.hybrid_head_graph == null) {
            var g = hal.nv_replay.NvReplayGraph.init(self.allocator);
            errdefer g.deinit(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, &self.dev.nv.compute);
            var sink = DispatchSink{ .target = .{ .graph = &g } };
            try qg.recordLmHeadAndArgmax(self, &sink, self.dAddr(self.sl.hyper), 1, false);
            try g.compileFlatVram(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, &self.dev.nv.copy);
            self.hybrid_head_graph = g;
        }
        const hg = &self.hybrid_head_graph.?;
        total_dispatches += @intCast(hg.nodes.items.len);
        const h_comp = try hg.submitAsync(&self.dev.nv.rm, &self.dev.nv.compute);
        try self.dev.nv.compute.chan.wait(h_comp, STEP_TIMEOUT_NS);
        hg.in_flight = hal.completion.Completion.none;

        const out = try self.readHostOutput();
        self.ple_prev_toks = next_prev;
        self.pos += 1;
        self.mtp_ready = false;
        self.mtp_redraft_ready = false;
        return .{ .next_tok = out.tok, .max_logit = out.val, .dispatches = total_dispatches };
    }

    /// Execute a single S=1 decode step using `.chained`, `.flat`, or `.immediate` mode.
    pub fn stepOne(self: *Qwen4Nv, tok_id: u32, mode: ExecMode) !StepResult {
        if (self.poisoned) return error.ModelPoisoned;
        if (self.isDeviceFaulted()) return error.DeviceFaulted;
        if (self.mtp_verify_pending) return error.MtpVerifyPending;
        if (self.pos >= self.max_ctx) return error.ContextFull;
        const toks = [_]u32{tok_id};
        try validateTokens(&toks);

        if (self.hybrid_moe and self.tier_mgr != null and self.cpu_pool != null and mode != .immediate) {
            return self.stepOneHybrid(tok_id);
        }

        const next_prev = self.prepareHostInputsStaged(&toks, self.pos, self.mtp_pos);
        const bk = splitBucket(self.pos);
        const bank = self.gdn_state_buf_idx;
        var dispatches: u32 = 0;

        errdefer self.poisoned = true;
        switch (mode) {
            .chained, .flat => {
                const mode_idx: usize = if (mode == .chained) 0 else 1;
                if (self.s1_graphs[mode_idx][bank][bk] == null) {
                    var g = hal.nv_replay.NvReplayGraph.init(self.allocator);
                    errdefer g.deinit(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, &self.dev.nv.compute);
                    var sink = DispatchSink{ .target = .{ .graph = &g } };
                    try qg.recordForward(self, &sink, 1, bk, bank, true, false);
                    if (mode == .chained) {
                        try g.compileChainedVram(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, &self.dev.nv.copy);
                    } else {
                        try g.compileFlatVram(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, &self.dev.nv.copy);
                    }
                    self.s1_graphs[mode_idx][bank][bk] = g;
                }
                const g = &self.s1_graphs[mode_idx][bank][bk].?;
                dispatches = @intCast(g.nodes.items.len);
                const comp = try g.submitAsync(&self.dev.nv.rm, &self.dev.nv.compute);
                try self.dev.nv.compute.chan.wait(comp, STEP_TIMEOUT_NS);
                g.in_flight = hal.completion.Completion.none;
            },
            .immediate => {
                var sink = DispatchSink{ .target = .{ .immediate = self.dev } };
                try qg.recordForward(self, &sink, 1, bk, bank, true, false);
                dispatches = sink.count;
            },
        }

        if (self.tier_mgr != null) {
            try self.recordAndPromoteTieredRouting();
        }

        const out = try self.readHostOutput();
        self.ple_prev_toks = next_prev;
        self.pos += 1;
        self.mtp_ready = false;
        self.mtp_redraft_ready = false;
        return .{ .next_tok = out.tok, .max_logit = out.val, .dispatches = dispatches };
    }

    /// Execute one ordinary S=1 step while keeping MTP KV/tail state aligned (`mtp_ready = true`,
    /// `mtp_pos + 1 == pos`, `mtp_prev_tail = hyper[pos - 1]`) so the next iteration can call
    /// `mtpDraftInitial`. Used at split-KV bucket edges so S=2 never spans two split buckets.
    pub fn stepOneTrackedMtp(self: *Qwen4Nv, tok: u32) !StepResult {
        if (self.mtp != null and self.mtp_ready and self.mtp_pos + 1 == self.pos) {
            return try self.prefillForMtp(&.{tok});
        }
        const res = try self.stepOne(tok, .flat);
        if (self.mtp != null and self.mtp_pos + 1 == self.pos) {
            errdefer self.poisoned = true;
            try self.dev.copySync(
                &self.vram_scratch,
                self.sl.mtp_prev_tail,
                &self.vram_scratch,
                self.sl.hyper,
                @as(u64, HC_DIM) * 2,
                STEP_TIMEOUT_NS,
            );
            self.mtp_ready = true;
        }
        return res;
    }

    /// Prefill a prompt of arbitrary length. When `observe_mtp == true` and MTP is loaded,
    /// also populates `mtp_kv_cache` for `tokens[1..]` paired with `hyper[0..N-2]` and saves
    /// `hyper[N-1]` -> `mtp_prev_tail` so `mtpDraftInitial(first_pred)` is immediately ready!
    pub fn prefill(self: *Qwen4Nv, tokens: []const u32, mode: ExecMode) !StepResult {
        return self.prefillInner(tokens, mode, false);
    }

    pub fn prefillForMtp(self: *Qwen4Nv, tokens: []const u32) !StepResult {
        if (self.mtp == null) return error.MtpNotLoaded;
        return self.prefillInner(tokens, .flat, true);
    }

    fn prefillInner(self: *Qwen4Nv, tokens: []const u32, mode: ExecMode, observe_mtp: bool) !StepResult {
        if (self.poisoned) return error.ModelPoisoned;
        if (self.isDeviceFaulted()) return error.DeviceFaulted;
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
        try validateTokens(tokens);

        self.mtp_ready = false;
        self.mtp_redraft_ready = false;
        if (mode == .immediate and !observe_mtp) {
            errdefer self.poisoned = true;
            var res: StepResult = .{ .next_tok = 0, .max_logit = 0.0, .dispatches = 0 };
            for (tokens, 0..) |tok, i| {
                const is_last = (i + 1 == tokens.len);
                const toks = [_]u32{tok};
                const next_prev = self.prepareHostInputsStaged(&toks, self.pos, self.mtp_pos);
                var sink = DispatchSink{ .target = .{ .immediate = self.dev } };
                try qg.recordForward(self, &sink, 1, splitBucket(self.pos), self.gdn_state_buf_idx, is_last, false);
                self.ple_prev_toks = next_prev;
                self.pos += 1;
                if (is_last) {
                    const out = try self.readHostOutput();
                    res = .{ .next_tok = out.tok, .max_logit = out.val, .dispatches = sink.count };
                }
            }
            return res;
        }

        errdefer self.poisoned = true;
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

            if (S == 1 and is_last and !observe_mtp) {
                return try self.stepOne(chunk[0], mode);
            }

            const next_prev = self.prepareHostInputsStaged(chunk, self.pos, self.mtp_pos);

            if (S == MAX_BATCH) {
                const lidx: usize = if (is_last) 1 else 0;
                const sp_idx: usize = if (bk >= 3) 1 else 0;
                const rec_bk: usize = if (sp_idx == 1) 3 else 0;
                if (!observe_mtp) {
                    if (self.prefill512_graphs[bank][sp_idx][lidx] == null) {
                        var g = hal.nv_replay.NvReplayGraph.init(self.allocator);
                        errdefer g.deinit(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, &self.dev.nv.compute);
                        var sink = DispatchSink{ .target = .{ .graph = &g } };
                        try qg.recordForward(self, &sink, MAX_BATCH, rec_bk, bank, is_last, false);
                        try g.compileFlatVram(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, &self.dev.nv.copy);
                        self.prefill512_graphs[bank][sp_idx][lidx] = g;
                    }
                    const g = &self.prefill512_graphs[bank][sp_idx][lidx].?;
                    const comp = try g.submitAsync(&self.dev.nv.rm, &self.dev.nv.compute);
                    try self.waitPrefillChunk(comp, S);
                    g.in_flight = hal.completion.Completion.none;
                    if (is_last) res.dispatches = @intCast(g.nodes.items.len);
                } else {
                    const fidx: usize = if (is_first) 1 else 0;
                    if (self.prefill512_mtp_graphs[bank][sp_idx][fidx][lidx] == null) {
                        var g = hal.nv_replay.NvReplayGraph.init(self.allocator);
                        errdefer g.deinit(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, &self.dev.nv.compute);
                        var sink = DispatchSink{ .target = .{ .graph = &g } };
                        try qg.recordForward(self, &sink, MAX_BATCH, rec_bk, bank, is_last, false);
                        try qg.recordPrefillMtpObserve(self, &sink, MAX_BATCH, is_first, rec_bk, is_last, self.ioAddr(self.io_layout.step_ctrl) + 64);
                        try g.compileFlatVram(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, &self.dev.nv.copy);
                        self.prefill512_mtp_graphs[bank][sp_idx][fidx][lidx] = g;
                    }
                    const g = &self.prefill512_mtp_graphs[bank][sp_idx][fidx][lidx].?;
                    const comp = try g.submitAsync(&self.dev.nv.rm, &self.dev.nv.compute);
                    try self.waitPrefillChunk(comp, S);
                    g.in_flight = hal.completion.Completion.none;
                    if (is_last) res.dispatches = @intCast(g.nodes.items.len);
                }
            } else {
                var g = hal.nv_replay.NvReplayGraph.init(self.allocator);
                defer g.deinit(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, &self.dev.nv.compute);
                var sink = DispatchSink{ .target = .{ .graph = &g } };
                try qg.recordForward(self, &sink, S, bk, bank, is_last, false);
                if (observe_mtp) {
                    try qg.recordPrefillMtpObserve(self, &sink, S, is_first, bk, is_last, self.ioAddr(self.io_layout.step_ctrl) + 64);
                }
                try g.compile(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, .flat);
                const comp = try g.submitAsync(&self.dev.nv.rm, &self.dev.nv.compute);
                try self.waitPrefillChunk(comp, S);
                g.in_flight = hal.completion.Completion.none;
                if (is_last) res.dispatches = @intCast(g.nodes.items.len);
            }

            self.ple_prev_toks = next_prev;
            self.pos += S;
            if (observe_mtp) {
                self.mtp_pos += if (is_first) (S - 1) else S;
            }
            if (is_last) {
                const out = try self.readHostOutput();
                res.next_tok = out.tok;
                res.max_logit = out.val;
            }
            off += take;
        }
        if (observe_mtp) self.mtp_ready = true;
        return res;
    }

    /// Generate the initial MTP draft token after `prefillForMtp` using `(mtp_prev_tail, anchor)`!
    pub fn mtpDraftInitial(self: *Qwen4Nv, anchor: u32) !u32 {
        if (self.poisoned) return error.ModelPoisoned;
        if (self.isDeviceFaulted()) return error.DeviceFaulted;
        if (self.mtp_verify_pending) return error.MtpVerifyPending;
        const mtp = self.mtp orelse return error.MtpNotLoaded;
        if (!self.mtp_ready or self.pos == 0 or self.mtp_pos + 1 != self.pos) return error.MtpStateDesync;
        if (anchor >= VOCAB) return error.InvalidTokenId;
        if (self.mtp_pos >= self.max_ctx) return error.ContextFull;

        self.mtp_ready = false;
        self.mtp_redraft_ready = false;
        errdefer self.poisoned = true;
        const base = self.io_buf.hostSlice().?;
        const tok_dst: [*]u32 = @ptrCast(@alignCast(base.ptr + @as(usize, @intCast(self.io_layout.tok_ids))));
        tok_dst[0] = anchor;
        hal.nv_memory.cpuStoreFence();

        var g = hal.nv_replay.NvReplayGraph.init(self.allocator);
        defer g.deinit(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, &self.dev.nv.compute);
        var sink = DispatchSink{ .target = .{ .graph = &g } };
        try qg.recordMtpStep(
            self,
            &sink,
            mtp,
            self.ioAddr(self.io_layout.tok_ids),
            self.dAddr(self.sl.mtp_prev_tail),
            1,
            self.mtp_pos,
            splitBucket(self.mtp_pos),
            self.ioAddr(self.io_layout.mtp_draft_toks),
            true,
            0,
            0,
        );
        try g.compile(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, .flat);
        const comp = try g.submitAsync(&self.dev.nv.rm, &self.dev.nv.compute);
        try self.dev.nv.compute.chan.wait(comp, STEP_TIMEOUT_NS);
        g.in_flight = hal.completion.Completion.none;

        hal.nv_memory.cpuFullFence();
        const draft_ptr: *const u32 = @ptrCast(@alignCast(base.ptr + @as(usize, @intCast(self.io_layout.mtp_draft_toks))));
        if (draft_ptr.* >= VOCAB) return error.InvalidModelOutput;
        self.mtp_pos += 1;
        return draft_ptr.*;
    }

    /// 1-Submit Fused Speculative Verify (`[anchor, draft]`) + Next-Round MTP Draft 1!
    /// Uses cached VRAM-resident `.flat` replay graphs (`s2_mtp_graphs[gdn_buf_idx][bk]`)!
    /// Caller MUST call either `commitFastAccept(pos0)` (when `tok0 == draft`) OR `mtpRollbackAndDraft(pos0, tok0, draft_next)`!
    pub fn stepVerifyAndDraft(self: *Qwen4Nv, anchor: u32, draft: u32) !VerifyDraftResult {
        return self.stepVerifyAndDraftMode(anchor, draft, false);
    }

    pub fn stepVerifyAndDraftMode(self: *Qwen4Nv, anchor: u32, draft: u32, immediate: bool) !VerifyDraftResult {
        if (self.poisoned) return error.ModelPoisoned;
        if (self.mtp == null) return error.MtpNotLoaded;
        if (self.mtp_verify_pending) return error.MtpVerifyAlreadyPending;
        if (self.mtp_pos != self.pos) return error.MtpPositionDesync;
        if (self.pos + 2 > self.max_ctx or self.mtp_pos + 2 > self.max_ctx) return error.ContextFull;
        if (splitBucket(self.pos) != splitBucket(self.pos + 1)) return error.SplitBucketEdge;
        const toks = [_]u32{ anchor, draft };
        try validateTokens(&toks);

        self.mtp_redraft_ready = false;
        const next_prev = self.prepareHostInputsStaged(&toks, self.pos, self.mtp_pos);
        const bk = splitBucket(self.pos + 1);
        const bank = self.gdn_state_buf_idx;

        errdefer self.poisoned = true;
        var dispatches: u32 = 0;
        if (immediate) {
            var sink = DispatchSink{ .target = .{ .immediate = self.dev } };
            try qg.recordForward(self, &sink, 2, bk, bank, true, true);
            dispatches = sink.count;
        } else {
            if (self.s2_mtp_graphs[bank][bk] == null) {
                var g = hal.nv_replay.NvReplayGraph.init(self.allocator);
                errdefer g.deinit(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, &self.dev.nv.compute);
                var sink = DispatchSink{ .target = .{ .graph = &g } };
                try qg.recordForward(self, &sink, 2, bk, bank, true, true);
                try g.compileFlatVram(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, &self.dev.nv.copy);
                self.s2_mtp_graphs[bank][bk] = g;
            }
            const g = &self.s2_mtp_graphs[bank][bk].?;
            dispatches = @intCast(g.nodes.items.len);
            const comp = try g.submitAsync(&self.dev.nv.rm, &self.dev.nv.compute);
            try self.dev.nv.compute.chan.wait(comp, STEP_TIMEOUT_NS);
            g.in_flight = hal.completion.Completion.none;
        }

        hal.nv_memory.cpuFullFence();
        const base = self.io_buf.hostSlice().?;
        const out_tok: [*]const u32 = @ptrCast(@alignCast(base.ptr + @as(usize, @intCast(self.io_layout.out_tok))));
        const out_val: [*]const f32 = @ptrCast(@alignCast(base.ptr + @as(usize, @intCast(self.io_layout.out_val))));
        const draft_ptr: *const u32 = @ptrCast(@alignCast(base.ptr + @as(usize, @intCast(self.io_layout.mtp_draft_toks))));
        if (out_tok[0] >= VOCAB or out_tok[1] >= VOCAB or draft_ptr.* >= VOCAB) return error.InvalidModelOutput;

        self.ple_prev_toks = next_prev;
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
    pub fn commitFastAccept(self: *Qwen4Nv, pos0: u32) void {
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
    pub fn mtpRollbackAndDraft(self: *Qwen4Nv, pos0: u32, bonus_tok: u32, draft_next: bool) !u32 {
        if (self.poisoned) return error.ModelPoisoned;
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
        // 1. Rewind host PLE prev tokens to keep = 1
        self.ple_prev_toks[0] = self.ple_tok_hist[1];
        self.ple_prev_toks[1] = self.ple_tok_hist[2];

        const base = self.io_buf.hostSlice().?;
        const tok_dst: [*]u32 = @ptrCast(@alignCast(base.ptr + @as(usize, @intCast(self.io_layout.tok_ids))));
        const ctrl_dst: [*]u32 = @ptrCast(@alignCast(base.ptr + @as(usize, @intCast(self.io_layout.step_ctrl))));
        tok_dst[0] = bonus_tok;
        ctrl_dst[48] = pos0; // dynamic rollback MTP position (+192B into step_ctrl)
        hal.nv_memory.cpuStoreFence();

        const bank = self.gdn_state_buf_idx;
        const bk = splitBucket(pos0);
        const d_idx: usize = if (draft_next) 1 else 0;
        const rb_pos_addr = self.ioAddr(self.io_layout.step_ctrl) + 192;

        if (self.rollback_graphs[bank][bk][d_idx] == null) {
            var g = hal.nv_replay.NvReplayGraph.init(self.allocator);
            errdefer g.deinit(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, &self.dev.nv.compute);
            var sink = DispatchSink{ .target = .{ .graph = &g } };

            // 2. Rewind PLE conv state (9 rows starting at hist[1]) & all 30 GDN conv states (3 rows starting at hist[1])
            const ple_rw = sabi.Qwen4MtpPrepArgs{
                .a_addr = self.dAddr(self.sl.ple_conv_hist) + @as(u64, HC_DIM) * 2,
                .b_addr = 0,
                .c_addr = self.dAddr(self.sl.ple_conv_state),
                .dim = 9 * HC_DIM,
                .eps = 0.0,
                .mode = 2,
            };
            try sink.dispatch(&self.kernels.mtp_prep, .{ (9 * HC_DIM) / 256, 1, 1 }, .{ 256, 1, 1 }, &ple_rw);

            for (0..NUM_LAYERS) |l| {
                const lw = self.layers[l];
                if (lw.is_full_attn) continue;
                const gc = self.gdn_caches[lw.gdn_idx];
                const gdn_rw = sabi.Qwen4MtpPrepArgs{
                    .a_addr = gc.hist_addr + @as(u64, GDN_CONV_DIM) * 2,
                    .b_addr = 0,
                    .c_addr = gc.conv_addr,
                    .dim = 3 * GDN_CONV_DIM,
                    .eps = 0.0,
                    .mode = 2,
                };
                try sink.dispatch(&self.kernels.mtp_prep, .{ (3 * GDN_CONV_DIM) / 256, 1, 1 }, .{ 256, 1, 1 }, &gdn_rw);

                // Advance the original GDN bank in-place by keep=1 (flags=2: write_state ONLY!)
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
                try sink.dispatch(&self.kernels.gdn_delta, .{ GDN_DV / 16, GDN_NV, 1 }, .{ 128, 1, 1 }, &dl);
            }

            // 3. Concurrently run 1-layer MTP step on (bonus_tok, mtp_hidden_in[0]) at dynamic pos0!
            //    Even when draft_next==false, run compute_logits=false so MTP KV row pos0 stays aligned (mtp_pos==pos)!
            try qg.recordMtpStep(
                self,
                &sink,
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

            try g.compileFlatVram(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, &self.dev.nv.copy);
            self.rollback_graphs[bank][bk][d_idx] = g;
        }
        const g = &self.rollback_graphs[bank][bk][d_idx].?;
        const comp = try g.submitAsync(&self.dev.nv.rm, &self.dev.nv.compute);
        try self.dev.nv.compute.chan.wait(comp, STEP_TIMEOUT_NS);
        g.in_flight = hal.completion.Completion.none;

        self.pos = pos0 + 1;
        self.mtp_pos = pos0 + 1;
        if (!draft_next) return 0;

        hal.nv_memory.cpuFullFence();
        const draft_ptr: *const u32 = @ptrCast(@alignCast(base.ptr + @as(usize, @intCast(self.io_layout.mtp_draft_toks))));
        if (draft_ptr.* >= VOCAB) return error.InvalidModelOutput;
        return draft_ptr.*;
    }

    /// Re-run 1-layer MTP draft at `mtp_pos_target` using `mtp_hidden_in[1]` when temperature
    /// sampling picked `sampled_tok1 != vr.tok1` on an accepted speculative round!
    pub fn mtpRedraftSlot1(self: *Qwen4Nv, mtp_pos_target: u32, sampled_tok1: u32) !u32 {
        if (self.poisoned) return error.ModelPoisoned;
        if (self.isDeviceFaulted()) return error.DeviceFaulted;
        if (self.mtp_verify_pending) return error.MtpVerifyPending;
        const mtp = self.mtp orelse return error.MtpNotLoaded;
        if (!self.mtp_redraft_ready or self.mtp_pos == 0 or mtp_pos_target != self.mtp_pos - 1) return error.MtpStateDesync;
        if (sampled_tok1 >= VOCAB) return error.InvalidTokenId;
        if (mtp_pos_target >= self.max_ctx) return error.ContextFull;

        self.mtp_redraft_ready = false;
        errdefer self.poisoned = true;
        const base = self.io_buf.hostSlice().?;
        const tok_dst: [*]u32 = @ptrCast(@alignCast(base.ptr + @as(usize, @intCast(self.io_layout.tok_ids))));
        tok_dst[0] = sampled_tok1;
        hal.nv_memory.cpuStoreFence();

        var g = hal.nv_replay.NvReplayGraph.init(self.allocator);
        defer g.deinit(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, &self.dev.nv.compute);
        var sink = DispatchSink{ .target = .{ .graph = &g } };
        try qg.recordMtpStep(
            self,
            &sink,
            mtp,
            self.ioAddr(self.io_layout.tok_ids),
            self.dAddr(self.sl.mtp_hidden_in) + @as(u64, HC_DIM) * 2,
            1,
            mtp_pos_target,
            splitBucket(mtp_pos_target),
            self.ioAddr(self.io_layout.mtp_draft_toks),
            true,
            0,
            0,
        );
        try g.compile(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, .flat);
        const comp = try g.submitAsync(&self.dev.nv.rm, &self.dev.nv.compute);
        try self.dev.nv.compute.chan.wait(comp, STEP_TIMEOUT_NS);
        g.in_flight = hal.completion.Completion.none;

        hal.nv_memory.cpuFullFence();
        const draft_ptr: *const u32 = @ptrCast(@alignCast(base.ptr + @as(usize, @intCast(self.io_layout.mtp_draft_toks))));
        if (draft_ptr.* >= VOCAB) return error.InvalidModelOutput;
        return draft_ptr.*;
    }

    /// Set dynamic GPU candidate compaction threshold (`<= 0` skips compaction on cycle 1).
    /// Skips host-buffer mutation if device is faulted/poisoned so live in-flight GPU work cannot observe tearing.
    pub fn setCandDelta(self: *Qwen4Nv, delta: f32) void {
        if (self.isDeviceFaulted() or self.poisoned) return;
        self.cand_delta = delta;
        const base = self.io_buf.hostSlice().?;
        const ptr: *f32 = @ptrCast(@alignCast(base.ptr + @as(usize, @intCast(self.io_layout.cand_delta))));
        ptr.* = delta;
        hal.nv_memory.cpuStoreFence();
    }

    /// Build the exact filtered sampling distribution for logits `slot` (`0` or `1`).
    /// Fast path: reads GPU-compacted `{id, val}` candidates from `io_buf` (~200 bytes!)
    /// when `1 <= top_k <= MAX_CANDS` and `top_k <= cnt <= MAX_CANDS` (guaranteeing exact top-K parity!).
    /// Exact fallback: DMA-copies full `VOCAB` bf16 logits to `logits_host_stg`.
    pub fn buildDistForSlot(
        self: *Qwen4Nv,
        slot: usize,
        cfg: sampler.SampleConfig,
        seen_counts: ?*const std.AutoHashMapUnmanaged(u32, u32),
    ) !sampler.FilteredDist {
        if (slot >= 2) return error.InvalidLogitSlot;
        if (self.isDeviceFaulted()) return error.DeviceFaulted;
        hal.nv_memory.cpuFullFence();
        const base = self.io_buf.hostSlice().?;

        if (self.cand_delta > 0.0 and !cfg.hasPenalties() and cfg.top_k >= 1 and cfg.top_k <= sampler.FilteredDist.MAX_CANDS) {
            const cnts: [*]const u32 = @ptrCast(@alignCast(base.ptr + @as(usize, @intCast(self.io_layout.cand_cnt))));
            const cnt = cnts[slot];
            if (cnt >= cfg.top_k and cnt <= MAX_CANDS) {
                const ids_all: [*]const u32 = @ptrCast(@alignCast(base.ptr + @as(usize, @intCast(self.io_layout.cand_ids))));
                const vals_all: [*]const f32 = @ptrCast(@alignCast(base.ptr + @as(usize, @intCast(self.io_layout.cand_vals))));
                const off = slot * MAX_CANDS;
                return sampler.buildFilteredDistFromCands(ids_all[off .. off + cnt], vals_all[off .. off + cnt], cfg);
            }
        }

        // Full-vocab exact fallback via CE DMA copy (496 KiB -> ~0.04 ms on PCIe Gen5)
        const src_off = self.sl.logits_bf16 + @as(u64, slot) * @as(u64, VOCAB) * 2;
        try self.dev.copySync(&self.logits_host_stg, 0, &self.vram_scratch, src_off, @as(u64, VOCAB) * 2, STEP_TIMEOUT_NS);
        hal.nv_memory.cpuFullFence();
        const bf16_ptr: [*]const u16 = @ptrCast(@alignCast(self.logits_host_stg.hostSlice().?.ptr));
        return sampler.buildFilteredDist(bf16_ptr[0..VOCAB], cfg, seen_counts);
    }

    /// Zero-retention cryptographic scrub of ALL session VRAM & host I/O buffers.
    /// Fails closed (keeps `poisoned = true` and skips overwriting live buffers) if GPU drain fails!
    pub fn scrubSessionMemoryChecked(self: *Qwen4Nv) !void {
        return qa.scrubSessionMemoryChecked(self);
    }

    pub fn capturePrefixSnapshot(self: *Qwen4Nv, allocator: std.mem.Allocator, prefix_tokens: []const u32, mtp_observed: bool) !PrefixSnapshot {
        return qa.capturePrefixSnapshot(self, allocator, prefix_tokens, mtp_observed);
    }

    pub fn restorePrefixSnapshot(self: *Qwen4Nv, snap: *const PrefixSnapshot) !void {
        return qa.restorePrefixSnapshot(self, snap);
    }

    pub fn clearKvArchiveChecked(self: *Qwen4Nv) !void {
        return qa.clearKvArchiveChecked(self);
    }

    pub fn findBestArchiveMatch(
        self: *const Qwen4Nv,
        prompt_ids: []const u32,
        require_mtp: bool,
        session_tag: u64,
    ) ?kv_archive.ArchiveMatch {
        return qa.findBestArchiveMatch(self, prompt_ids, require_mtp, session_tag);
    }

    pub fn archiveLiveSnapshot(
        self: *Qwen4Nv,
        snap: *const PrefixSnapshot,
        session_tag: u64,
        pinned_slot: ?usize,
    ) !bool {
        return qa.archiveLiveSnapshot(self, snap, session_tag, pinned_slot);
    }

    pub fn restoreFromKvArchive(self: *Qwen4Nv, slot: usize) !kv_archive.RestoreInfo {
        return qa.restoreFromKvArchive(self, slot);
    }

    pub fn cloneArchiveSnapshotForLive(self: *const Qwen4Nv, slot: usize, allocator: std.mem.Allocator) !ClonedLiveSnap {
        return qa.cloneArchiveSnapshotForLive(self, slot, allocator);
    }
};

test "Qwen4Nv.prefillTimeoutNs scales linearly per chunk with 10s base" {
    try std.testing.expectEqual(@as(u64, 10_000_000_000), Qwen4Nv.prefillTimeoutNs(0));
    try std.testing.expectEqual(@as(u64, 10_100_000_000), Qwen4Nv.prefillTimeoutNs(1));
    try std.testing.expectEqual(@as(u64, 22_800_000_000), Qwen4Nv.prefillTimeoutNs(128));
    try std.testing.expectEqual(@as(u64, 61_200_000_000), Qwen4Nv.prefillTimeoutNs(512));
}

test "Qwen4Nv offline dispatch-stream digest lock (S=1, S=2 MTP, S=16 GEMM)" {
    const cubin = @import("../hal/nv/cubin.zig");
    const alloc = std.testing.allocator;

    var kernels: Qwen4Kernels = .{};
    var kidx: u64 = 1;
    inline for (std.meta.fields(Qwen4Kernels)) |f| {
        const kid: nv_reg.KernelId = @field(nv_reg.KernelId, "qwen4_" ++ f.name);
        const art = try nv_reg.getKernel(.nv_sm120, kid);
        const parsed = try cubin.parse(art.cubin, art.entry, .{ .allow_local_mem = false });
        @field(kernels, f.name) = .{
            .meta = parsed,
            .code_buf = .{ .gpu_va = 0x8000_0000 + kidx * 0x100 },
            .loaded = true,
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

    var layers: [NUM_LAYERS]LayerWeights = undefined;
    var gdn_i: usize = 0;
    var attn_i: usize = 0;
    for (0..NUM_LAYERS) |i| {
        const b: u64 = 0x3_0000_0000 + @as(u64, i) * 0x10_0000;
        const is_attn = (i % 4 == 3);
        layers[i] = .{
            .is_full_attn = is_attn,
            .has_ple = (i == 1),
            .gdn_idx = if (!is_attn) gdn_i else 0,
            .attn_idx = if (is_attn) attn_i else 0,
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
            .sw_gate = mkQ(b + 0xe100),
            .sw_up = mkQ(b + 0xe400),
            .sw_down = mkQ(b + 0xe700),
            .sh_gate = mkQ(b + 0xf000),
            .sh_up = mkQ(b + 0x10000),
            .sh_down = mkQ(b + 0x11000),
            .sh_expert_gate = mkQ(b + 0x12000),
        };
        if (is_attn) attn_i += 1 else gdn_i += 1;
    }

    var gdn_caches: [NUM_GDN_LAYERS]GdnCacheEntry = undefined;
    for (0..NUM_GDN_LAYERS) |i| {
        gdn_caches[i] = .{
            .conv_addr = 0x5_0000_0000 + @as(u64, i) * 0x1_0000,
            .state_off = @as(u64, i) * 0x20_0000,
            .hist_addr = 0x5_0100_0000 + @as(u64, i) * 0x2_0000,
            .spec_qkv_addr = 0x5_0200_0000 + @as(u64, i) * 0x3_0000,
            .spec_a_addr = 0x5_0201_0000 + @as(u64, i) * 0x3_0000,
            .spec_b_addr = 0x5_0202_0000 + @as(u64, i) * 0x3_0000,
        };
    }
    var attn_caches: [NUM_ATTN_LAYERS]AttnCacheEntry = undefined;
    for (0..NUM_ATTN_LAYERS) |i| {
        const b: u64 = 0x6_0000_0000 + @as(u64, i) * 0x100_0000;
        attn_caches[i] = .{ .k_addr = b, .v_addr = b + 0x10_0000, .k_scale_addr = b + 0x20_0000, .v_scale_addr = b + 0x30_0000, .kv_stride = 4096 };
    }

    var dummy_dev: hal.Device = .{};
    var model: Qwen4Nv = .{
        .allocator = alloc,
        .dev = &dummy_dev,
        .store = undefined,
        .ple_table = undefined,
        .kernels = kernels,
        .io_layout = IoLayout.compute(),
        .io_buf = .{ .gpu_va = 0x1_0000_0000 },
        .zero_stg = .{},
        .logits_host_stg = .{},
        .snap_stg = .{},
        .sl = VramScratchLayout.compute(),
        .vram_scratch = .{ .gpu_va = 0x1_1000_0000 },
        .gdn_state_slab = .{ .gpu_va = 0x1_2000_0000 },
        .gdn_state_bank_stride = 0x400_0000,
        .gdn_conv_slab = .{},
        .attn_kv_slab = .{},
        .gdn_caches = gdn_caches,
        .attn_caches = attn_caches,
        .mtp_kv_cache = .{ .k_addr = 0x6_2000_0000, .v_addr = 0x6_2100_0000, .k_scale_addr = 0x6_2200_0000, .v_scale_addr = 0x6_2300_0000, .kv_stride = 4096 },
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
        .layers = layers,
        .mtp = .{
            .pre_fc_norm_embedding = 0x4_0100_0000,
            .pre_fc_norm_hidden = 0x4_0100_1000,
            .fc_embedding = mkQ(0x4_0110_0000),
            .fc_hidden = mkQ(0x4_0120_0000),
            .layer = layers[3],
            .final_mixer = mkHc(0x4_0130_0000, false),
        },
        .kv_q8 = true,
        .max_ctx = 4096,
    };

    const digestGraph = struct {
        fn run(g: *const hal.nv_replay.NvReplayGraph) u64 {
            var h = std.hash.Wyhash.init(0x1f2e_3d4c_5b6a_7988);
            const n: u64 = g.nodes.items.len;
            h.update(std.mem.asBytes(&n));
            for (g.nodes.items) |node| {
                h.update(std.mem.asBytes(&node.kern.code_buf.gpu_va));
                h.update(std.mem.asBytes(&node.grid));
                h.update(std.mem.asBytes(&node.block));
                h.update(std.mem.asBytes(&node.dynamic_shared_bytes));
                const flags: u8 = (@as(u8, @intFromBool(node.barrier_after)) << 0) | (@as(u8, @intFromBool(node.sysmembar_after)) << 1);
                h.update(&.{flags});
                h.update(g.args_blob.items[node.args_off .. node.args_off + node.args_len]);
            }
            return h.final();
        }
    }.run;

    const Case = struct { S: u32, bk: usize, bank: u1, logits: bool, spec: bool };
    const cases = [_]Case{
        .{ .S = 1, .bk = 0, .bank = 0, .logits = true, .spec = false },
        .{ .S = 2, .bk = 2, .bank = 1, .logits = true, .spec = true },
        .{ .S = 16, .bk = 3, .bank = 0, .logits = false, .spec = false },
    };
    var digests: [cases.len]u64 = undefined;
    var counts: [cases.len]usize = undefined;
    for (cases, 0..) |c, ci| {
        var g = hal.nv_replay.NvReplayGraph.init(alloc);
        defer {
            g.nodes.deinit(alloc);
            g.args_blob.deinit(alloc);
        }
        var sink: DispatchSink = .{ .target = .{ .graph = &g } };
        try qg.recordForward(&model, &sink, c.S, c.bk, c.bank, c.logits, c.spec);
        counts[ci] = g.nodes.items.len;
        digests[ci] = digestGraph(&g);
    }
    try std.testing.expectEqualSlices(usize, &.{ 681, 721, 1045 }, &counts);
    try std.testing.expectEqualSlices(u64, &.{
        0x2e96dc3886f80641,
        0x4234b802c488f5ae,
        0x96ff7b8fc3e08a20,
    }, &digests);

    // Split count must be independent of S for S=1,2, and stepVerifyAndDraft must refuse bucket edges.
    for (0..6) |bk| {
        try std.testing.expectEqual(Qwen4Nv.bucketNumSplits(bk, 1), Qwen4Nv.bucketNumSplits(bk, 2));
    }
    model.max_ctx = 65536;
    for ([_]u32{ 255, 767, 2047, 8191, 32767 }) |edge_pos| {
        model.pos = edge_pos;
        model.mtp_pos = edge_pos;
        try std.testing.expectError(error.SplitBucketEdge, model.stepVerifyAndDraft(10, 11));
    }
}

test {
    _ = ql;
    _ = qg;
    _ = qa;
}
