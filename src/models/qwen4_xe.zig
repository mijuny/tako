//! Pure-Zig Bare-Metal Intel Xe3 (`xe` DRM, Arc B390 / Panther Lake) Qwen4-35B-A3B Engine.
//!
//! 100% zero-libc, zero-Vulkan, zero-libdrm bare-metal `XeReplayGraph` architecture:
//!   - 40 layers (30 GDN + 10 Full-Attention) + Layer-1 mmap'd PLE + native S=2 MTP drafting
//!   - Adaptive UMA residency:
//!       * Full-UMA mode (when admitted UMA >= ~20.8 GiB): single-submit `XeReplayGraph`!
//!       * Desktop-Safe Hybrid UMA+NVMe mode (default on live 30 GiB Wayland desktop):
//!         dense + shared + head + MTP + ~24-28 hot layers in GPU BOs + 432 MiB reusable staging BO
//!         with 4-thread LP-E parallel NVMe active-expert staging (`<= 8` experts/layer on S=1!).
//!   - Reuses `AgxQwen4PrefixSnapshot` (`src/models/agx/qwen4_snapshot.zig`) directly so
//!     `ServeEngine` + `src/server/speculate.zig` (S=4 Prompt-Lookup + Reflex + MTP + SSE) work out of the box!

const std = @import("std");
const xe_dev = @import("../hal/intel/xe_device.zig");
const replay = @import("../hal/intel/replay.zig");
const q4_abi = @import("../kernels/intel/qwen4_abi.zig");
const q4_glsl = @import("../kernels/glsl/qwen4_abi.zig");
const capabilities = @import("../hal/capabilities.zig");
const futex_pool = @import("../kernels/cpu/futex_pool.zig");
const moe_q4_simd = @import("../kernels/cpu/moe_q4_simd.zig");
const weights_mod = @import("../tensor_io.zig");
const sampler = @import("../sampler.zig");
const q4c = @import("qwen4_common.zig");
const q4_w = @import("intel/qwen4_weights.zig");
const q4_sw = @import("paged_kv/qwen4_weights.zig");
const q4_layout = @import("intel/qwen4_layout.zig");
const q4_s4 = @import("intel/qwen4_s4.zig");
const xe_common = @import("intel/xe_common.zig");
const q4_snap = @import("paged_kv/qwen4_snapshot.zig");
const q4_graphs = @import("intel/qwen4_graphs.zig");
const q4_npu = @import("intel/qwen4_npu.zig");

pub const DIM = q4_sw.DIM;
pub const HC_COUNT = q4_sw.HC_COUNT;
pub const HC_DIM = q4_sw.HC_DIM;
pub const NUM_LAYERS = q4_sw.NUM_LAYERS;
pub const NUM_GDN_LAYERS = q4_sw.NUM_GDN_LAYERS;
pub const NUM_ATTN_LAYERS = q4_sw.NUM_ATTN_LAYERS;
pub const GDN_NV = q4_sw.GDN_NV;
pub const GDN_DK = q4_sw.GDN_DK;
pub const GDN_DV = q4_sw.GDN_DV;
pub const GDN_CONV_DIM = q4_sw.GDN_CONV_DIM;
pub const ATTN_NKV = q4_sw.ATTN_NKV;
pub const ATTN_HD = q4_sw.ATTN_HD;
pub const TOP_K = q4_sw.TOP_K;
pub const VOCAB = q4_sw.VOCAB;
pub const EOS_TOKEN_ID = q4_sw.EOS_TOKEN_ID;
pub const RMS_EPS = q4_sw.RMS_EPS;
pub const MAX_BATCH = q4_sw.MAX_BATCH;
pub const MAX_CANDS = q4_sw.MAX_CANDS;
pub const MAX_SUPPORTED_CTX = q4_sw.MAX_SUPPORTED_CTX;

pub const StepResult = q4c.StepResult;
pub const VerifyDraftResult = q4c.VerifyDraftResult;
pub const VerifyS4Result = q4c.VerifyS4Result;
pub const S4NextAction = q4c.S4NextAction;
pub const MtpPendingMode = enum { none, s2, s4 };
pub const QuantLinear = q4_sw.QuantLinear;
pub const XeQ4WeightStore = q4_w.XeQ4WeightStore;
pub const AgxQwen4PrefixSnapshot = q4_snap.AgxQwen4PrefixSnapshot;

const HcWeights = q4_sw.HcWeights;
const PleWeights = q4_sw.PleWeights;
const LayerWeights = q4_sw.LayerWeights;
const MtpWeights = q4_sw.MtpWeights;
const PleMmapTable = q4c.PleMmapTable;

// Watchdog > 5 s kernel job_timeout_ms per AGENTS.md Rule 4; prefill batches are tightly layer-split
// (<= 6 layers/submit) on a PRIORITY_LOW CCS queue so live Wayland `rcs` page flips never starve!
const STEP_TIMEOUT_NS: u64 = 7 * std.time.ns_per_s;
pub const PREFILL_TIMEOUT_NS: u64 = 7 * std.time.ns_per_s;
const HYBRID_PREFILL_LAYERS_PER_SUBMIT: usize = 6;
const FULL_UMA_PREFILL_LAYERS_PER_SUBMIT: usize = 6;
const MAX_DESKTOP_PREFILL_CHUNK: u32 = 256;
const SPLIT_BUCKETS = q4_layout.SPLIT_BUCKETS;
pub const GdnCacheEntry = q4_layout.GdnCacheEntry;
pub const AttnCacheEntry = q4_layout.AttnCacheEntry;
pub const ScratchLayout = q4_layout.ScratchLayout;
pub const IoLayout = q4_layout.IoLayout;
pub const combineRoutedSharedHyperCpu = q4_layout.combineRoutedSharedHyperCpu;
const monotonicNs = xe_common.monotonicNs;
const clflushRange = xe_common.clflushRange;
const bump256 = xe_common.bump256;

pub const InitOptions = struct {
    max_ctx: u32 = 16384,
    load_mtp: bool = true,
    enable_npu_prefill: bool = false,
    /// Number of GDN layers (0..30) whose `in_proj_z` (`4096x2048`) is also offloaded to NPU 5.
    npu_z_layers: usize = 0,
    /// Preferred NPU prefill chunk size (`256` or `512`).
    npu_chunk_s: u32 = q4_npu.NPU_CHUNK_S_512,
};

const NpuChunkPlan = q4_npu.NpuChunkPlan;

/// Pre-compiled segmented replay graph chain for Hybrid UMA+NVMe mode.
/// Decode (`S <= 4`) keeps all hot layers fused in 1 prefix submit; prefill (`S > 4`) splits hot layers
/// across `<= 6`-layer prefix submits so every individual CCS submit stays well below the 5 s timeout!
pub const HybridPlan = struct {
    prefix_chunks: [8]replay.XeReplayGraph = undefined,
    num_prefix: usize = 0,
    /// `cont[i]` runs cold layer `hot + i`'s routed MoE (omitted when `cpu_cold_moe == true`)
    /// + next layer's dense/router (or final head/MTP on last).
    cont: []replay.XeReplayGraph,
    total_dispatches: u32 = 0,
    cpu_cold_moe: bool = false,

    pub fn deinit(self: *HybridPlan, dev: *xe_dev.XeDevice, allocator: std.mem.Allocator) void {
        for (0..self.num_prefix) |i| self.prefix_chunks[i].deinit(dev);
        self.num_prefix = 0;
        for (self.cont) |*g| g.deinit(dev);
        allocator.free(self.cont);
    }
};

pub const Qwen4Xe = struct {
    allocator: std.mem.Allocator,
    dev: *xe_dev.XeDevice,
    kmod: replay.XeKernelModule,
    kernels: q4_abi.Q4XeKernels,
    wstore: XeQ4WeightStore,
    ple_table: PleMmapTable,

    embed_tokens: QuantLinear,
    final_mixer: HcWeights,
    lm_head: QuantLinear,
    ple: PleWeights,
    layers: [NUM_LAYERS]LayerWeights,
    mtp: ?MtpWeights = null,

    sl: ScratchLayout,
    scratch_buf: xe_dev.XeBuffer,
    io_layout: IoLayout,
    io_buf: xe_dev.XeBuffer,

    gdn_cache_buf: xe_dev.XeBuffer,
    gdn_caches: [NUM_GDN_LAYERS]GdnCacheEntry,
    attn_kv_buf: xe_dev.XeBuffer,
    attn_caches: [NUM_ATTN_LAYERS]AttnCacheEntry,
    mtp_kv_buf: ?xe_dev.XeBuffer = null,
    mtp_kv_cache: AttnCacheEntry = .{ .k_off = 0, .v_off = 0, .ks_off = 0, .vs_off = 0 },

    max_ctx: u32,
    pos: u32 = 0,
    mtp_pos: u32 = 0,
    mtp_ready: bool = false,
    mtp_verify_pending: bool = false,
    mtp_pending_mode: MtpPendingMode = .none,
    mtp_redraft_ready: bool = false,
    mtp_pending_pos0: u32 = 0,
    mtp_pending_bank: u1 = 0,
    mtp_pending_drafts: [3]u32 = .{ 0, 0, 0 },
    mtp_expect_tok: ?u32 = null,
    valid_logit_slots: usize = 0,
    s4_uma_disabled: bool = false,
    gdn_state_buf_idx: u1 = 0,
    ple_prev_toks: [2]u32 = .{ EOS_TOKEN_ID, EOS_TOKEN_ID },
    ple_tok_hist: [MAX_BATCH + 2]u32 = [_]u32{EOS_TOKEN_ID} ** (MAX_BATCH + 2),
    cand_delta: f32 = 0.0,
    logits_valid: bool = false,
    poisoned: bool = false,
    live_kv_blocks: q4_snap.KvLineage = .{},
    live_mtp_blocks: q4_snap.KvLineage = .{},
    npu_rig: ?*q4_npu.Qwen4NpuPrefill = null,
    /// Cached reusable pre-compiled NPU chunk plans keyed by `[gdn_bank][0=S256, 1=S512]`.
    npu_plans: [2][2]?NpuChunkPlan = .{.{ null, null }} ** 2,
    /// Persistent AVX2/FMA P+E CPU MoE thread pool for ultra-fast `S <= 4` cold-layer decode (0 pinned Xe BOs!).
    cpu_moe_pool: ?moe_q4_simd.CpuMoePool = null,
    cpu_cold_moe_dispatches: u64 = 0,
    /// Default prefill chunk starts at 128 on desktop so every CCS submit stays short (< 500 ms).
    adaptive_chunk_s: u32 = 128,
    /// When true (e.g. `--parity`), keep the prefill chunk schedule fixed across runs.
    freeze_adaptive_chunk: bool = false,
    max_chunk_ms: f64 = 0.0,
    max_submit_ms: f64 = 0.0,

    // Cached Full-UMA single-submit decode graphs (active when `wstore.isFullUma()`)
    s1_graphs: [2][SPLIT_BUCKETS]?replay.XeReplayGraph = .{.{null} ** SPLIT_BUCKETS} ** 2,
    s2_mtp_graphs: [2][SPLIT_BUCKETS]?replay.XeReplayGraph = .{.{null} ** SPLIT_BUCKETS} ** 2,
    s4_graphs: [2][SPLIT_BUCKETS]?replay.XeReplayGraph = .{.{null} ** SPLIT_BUCKETS} ** 2,
    // Cached Hybrid-UMA segmented decode plans (active when `!wstore.isFullUma()`)
    s1_hybrid: [2][SPLIT_BUCKETS]?HybridPlan = .{.{null} ** SPLIT_BUCKETS} ** 2,
    s2_hybrid: [2][SPLIT_BUCKETS]?HybridPlan = .{.{null} ** SPLIT_BUCKETS} ** 2,
    s4_hybrid: [2][SPLIT_BUCKETS]?HybridPlan = .{.{null} ** SPLIT_BUCKETS} ** 2,

    rollback_graphs: [2][SPLIT_BUCKETS][2]?replay.XeReplayGraph = .{.{.{ null, null }} ** SPLIT_BUCKETS} ** 2,
    mtp_init_graphs: [SPLIT_BUCKETS]?replay.XeReplayGraph = .{null} ** SPLIT_BUCKETS,
    mtp_redraft_graphs: [SPLIT_BUCKETS]?replay.XeReplayGraph = .{null} ** SPLIT_BUCKETS,
    mtp_prime_graph: ?replay.XeReplayGraph = null,
    s4_commit_finish_graphs: [2][4]?replay.XeReplayGraph = .{.{null} ** 4} ** 2,
    s4_commit_observe_graphs: [2][4]?replay.XeReplayGraph = .{.{null} ** 4} ** 2,
    s4_commit_draft1_graphs: [2][4][SPLIT_BUCKETS]?replay.XeReplayGraph = .{.{.{null} ** SPLIT_BUCKETS} ** 4} ** 2,

    pub const splitBucket = q4_layout.splitBucket;
    pub const bucketNumSplits = q4_layout.bucketNumSplits;

    fn calcDynamicBytes(max_ctx: u32, load_mtp: bool) u64 {
        const sl = ScratchLayout.build();
        const io = IoLayout.build();
        const gdn_one = (3 * GDN_CONV_DIM * 2 + 7 * GDN_CONV_DIM * 2 + 2 * @as(u64, GDN_NV) * GDN_DV * GDN_DK * 4 + 4 * GDN_CONV_DIM * 2 + 65536);
        const gdn_tot = @as(u64, NUM_GDN_LAYERS) * gdn_one;
        const attn_one = @as(u64, ATTN_NKV) * (2 * @as(u64, max_ctx) * ATTN_HD + 2 * @as(u64, max_ctx) * 4 + 4096);
        const attn_tot = @as(u64, NUM_ATTN_LAYERS + (if (load_mtp) @as(usize, 1) else 0)) * attn_one;
        return sl.total_bytes + io.total_bytes + gdn_tot + attn_tot + 64 * 1024 * 1024;
    }

    pub fn init(allocator: std.mem.Allocator, dev: *xe_dev.XeDevice, model_dir: []const u8, opts: InitOptions) !Qwen4Xe {
        if (opts.max_ctx == 0 or opts.max_ctx > MAX_SUPPORTED_CTX) return error.InvalidMaxCtx;

        var kmod = try replay.XeKernelModule.load(dev, q4_abi.QWEN4_XE3_XEBIN);
        errdefer kmod.deinit(dev);
        const kernels = try q4_abi.Q4XeKernels.bind(&kmod);

        const npu_reserve: u64 = if (opts.enable_npu_prefill) q4_npu.requiredReserveBytes(opts.npu_z_layers) else 0;
        const dyn_reserve = calcDynamicBytes(opts.max_ctx, opts.load_mtp) + npu_reserve;
        var wstore = try XeQ4WeightStore.loadFromDir(allocator, dev, model_dir, opts.load_mtp, dyn_reserve);
        errdefer wstore.deinit(dev);

        var ple_table = try PleMmapTable.initFromStore(allocator, model_dir, &wstore, false);
        errdefer ple_table.deinit();

        const embed_tokens = try q4_sw.loadQuantChecked(&wstore, "language_model.model.embed_tokens", .{}, VOCAB, DIM, 8, 64);
        const final_mixer = try q4_w.loadHcWeights(&wstore, "language_model.model.hyper_connection_mixer", .{}, false);
        const lm_head = try q4_sw.loadQuantChecked(&wstore, "language_model.lm_head", .{}, VOCAB, DIM, 6, 64);

        const ple: PleWeights = .{
            .key_proj = try q4_sw.loadQuantChecked(&wstore, "language_model.model.layers.1.ple.key_proj", .{}, HC_DIM, DIM, 8, 0),
            .value_proj = try q4_sw.loadQuantChecked(&wstore, "language_model.model.layers.1.ple.value_proj", .{}, DIM, DIM, 8, 0),
            .norm_key = try q4_sw.loadNormChecked(&wstore, "language_model.model.layers.1.ple.norm_key.weight", .{}, HC_DIM),
            .norm_query = try q4_sw.loadNormChecked(&wstore, "language_model.model.layers.1.ple.norm_query.weight", .{}, HC_DIM),
            .norm_conv = try q4_sw.loadNormChecked(&wstore, "language_model.model.layers.1.ple.norm_conv.weight", .{}, HC_DIM),
            .conv1d_w = try q4_sw.loadConv1dChecked(&wstore, "language_model.model.layers.1.ple.conv1d.weight", .{}, HC_DIM, 4),
        };

        var layers: [NUM_LAYERS]LayerWeights = undefined;
        var gdn_slot: usize = 0;
        var attn_slot: usize = 0;
        var pbuf: [64]u8 = undefined;
        for (0..NUM_LAYERS) |l| {
            const is_full = ((l + 1) % 4 == 0);
            const prefix = try std.fmt.bufPrint(&pbuf, "language_model.model.layers.{d}", .{l});
            layers[l] = try q4_w.loadLayerWeights(&wstore, prefix, l, is_full, gdn_slot, attn_slot, false);
            if (is_full) attn_slot += 1 else gdn_slot += 1;
        }
        std.debug.assert(gdn_slot == NUM_GDN_LAYERS and attn_slot == NUM_ATTN_LAYERS);

        var mtp_opt: ?MtpWeights = null;
        if (opts.load_mtp) {
            mtp_opt = .{
                .pre_fc_norm_embedding = try q4_sw.loadNormChecked(&wstore, "mtp.pre_fc_norm_embedding.weight", .{}, DIM),
                .pre_fc_norm_hidden = try q4_sw.loadNormChecked(&wstore, "mtp.pre_fc_norm_hidden.weight", .{}, HC_DIM),
                .fc_embedding = try q4_sw.loadQuantChecked(&wstore, "mtp.fc_embedding", .{}, DIM, DIM, 8, 0),
                .fc_hidden = try q4_sw.loadQuantChecked(&wstore, "mtp.fc_hidden", .{}, DIM, DIM, 8, 0),
                .layer = try q4_w.loadLayerWeights(&wstore, "mtp.layers.0", 99, true, 0, 0, true),
                .final_mixer = try q4_w.loadHcWeights(&wstore, "mtp.hyper_connection_mixer", .{}, false),
            };
        }

        const sl = ScratchLayout.build();
        var scratch_buf = try dev.allocBuffer(sl.total_bytes, .{ .writeback = true, .gpu_writable = true });
        errdefer dev.freeBuffer(&scratch_buf) catch {};
        @memset(scratch_buf.hostSlice().?, 0);

        const io_layout = IoLayout.build();
        var io_buf = try dev.allocBuffer(io_layout.total_bytes, .{ .writeback = true, .gpu_writable = true });
        errdefer dev.freeBuffer(&io_buf) catch {};
        @memset(io_buf.hostSlice().?, 0);

        var gdn_cur: u64 = 0;
        var gdn_caches: [NUM_GDN_LAYERS]GdnCacheEntry = undefined;
        const gdn_state_bytes: u64 = @as(u64, GDN_NV) * GDN_DV * GDN_DK * 4;
        for (0..NUM_GDN_LAYERS) |gi| {
            gdn_caches[gi] = .{
                .conv_off = bump256(&gdn_cur, 3 * GDN_CONV_DIM * 2),
                .hist_off = bump256(&gdn_cur, 7 * GDN_CONV_DIM * 2),
                .state0_off = bump256(&gdn_cur, gdn_state_bytes),
                .state1_off = bump256(&gdn_cur, gdn_state_bytes),
                .spec_qkv_off = bump256(&gdn_cur, 4 * GDN_CONV_DIM * 2),
                .spec_a_off = bump256(&gdn_cur, 4 * GDN_NV * 2),
                .spec_b_off = bump256(&gdn_cur, 4 * GDN_NV * 2),
            };
        }
        var gdn_cache_buf = try dev.allocBuffer(std.mem.alignForward(u64, gdn_cur, 4096), .{ .writeback = true, .gpu_writable = true });
        errdefer dev.freeBuffer(&gdn_cache_buf) catch {};
        @memset(gdn_cache_buf.hostSlice().?, 0);

        var attn_cur: u64 = 0;
        var attn_caches: [NUM_ATTN_LAYERS]AttnCacheEntry = undefined;
        const kv_q8_bytes: u64 = @as(u64, ATTN_NKV) * opts.max_ctx * ATTN_HD;
        const kv_sc_bytes: u64 = @as(u64, ATTN_NKV) * opts.max_ctx * 4;
        for (0..NUM_ATTN_LAYERS) |ai| {
            attn_caches[ai] = .{
                .k_off = bump256(&attn_cur, kv_q8_bytes),
                .v_off = bump256(&attn_cur, kv_q8_bytes),
                .ks_off = bump256(&attn_cur, kv_sc_bytes),
                .vs_off = bump256(&attn_cur, kv_sc_bytes),
            };
        }
        var attn_kv_buf = try dev.allocBuffer(std.mem.alignForward(u64, attn_cur, 4096), .{ .writeback = true, .gpu_writable = true });
        errdefer dev.freeBuffer(&attn_kv_buf) catch {};
        @memset(attn_kv_buf.hostSlice().?, 0);

        var mtp_kv_buf: ?xe_dev.XeBuffer = null;
        var mtp_kv_cache: AttnCacheEntry = .{ .k_off = 0, .v_off = 0, .ks_off = 0, .vs_off = 0 };
        errdefer if (mtp_kv_buf) |*mb| dev.freeBuffer(mb) catch {};
        if (mtp_opt != null) {
            var mcur: u64 = 0;
            mtp_kv_cache = .{
                .k_off = bump256(&mcur, kv_q8_bytes),
                .v_off = bump256(&mcur, kv_q8_bytes),
                .ks_off = bump256(&mcur, kv_sc_bytes),
                .vs_off = bump256(&mcur, kv_sc_bytes),
            };
            var mb = try dev.allocBuffer(std.mem.alignForward(u64, mcur, 4096), .{ .writeback = true, .gpu_writable = true });
            @memset(mb.hostSlice().?, 0);
            clflushRange(mb.hostSlice().?.ptr, @intCast(mb.size));
            mtp_kv_buf = mb;
        }
        clflushRange(gdn_cache_buf.hostSlice().?.ptr, @intCast(gdn_cache_buf.size));
        clflushRange(attn_kv_buf.hostSlice().?.ptr, @intCast(attn_kv_buf.size));
        clflushRange(scratch_buf.hostSlice().?.ptr, @intCast(scratch_buf.size));
        clflushRange(io_buf.hostSlice().?.ptr, @intCast(io_buf.size));
        capabilities.cpuStoreFence();

        var npu_rig: ?*q4_npu.Qwen4NpuPrefill = null;
        if (opts.enable_npu_prefill) {
            npu_rig = q4_npu.Qwen4NpuPrefill.init(allocator, dev, &wstore, opts.npu_z_layers) catch |err| blk: {
                std.debug.print("qwen4_xe: NPU 5 prefill unavailable ({s}); falling back to Xe3 GPU\n", .{@errorName(err)});
                break :blk null;
            };
        }
        errdefer if (npu_rig) |nr| nr.deinit();

        var cpu_moe_pool: ?moe_q4_simd.CpuMoePool = null;
        if (!wstore.isFullUma() and wstore.hasCpuColdPath()) {
            const topo = futex_pool.detectCpuTopology();
            const pe_threads = topo.p_cores.count + topo.e_cores.count;
            const req_threads: usize = if (pe_threads >= 4) @min(pe_threads, 12) else 8;
            cpu_moe_pool = moe_q4_simd.CpuMoePool.init(allocator, req_threads) catch null;
        }
        errdefer if (cpu_moe_pool) |*p| p.deinit();

        std.debug.print("qwen4_xe: loaded ({s}, hot_layers={d}/{d}, weights={d} MiB, scratch={d} MiB, kv={d} MiB, max_ctx={d}, mtp={}, npu_prefill={}, cpu_cold_moe={s}({d}t/{s}))\n", .{
            if (wstore.isFullUma()) "Full-UMA" else "Desktop-Safe Hybrid UMA+NVMe",
            wstore.num_hot_layers,
            NUM_LAYERS,
            wstore.totalBytes() / (1024 * 1024),
            scratch_buf.size / (1024 * 1024),
            (attn_kv_buf.size + gdn_cache_buf.size + (if (mtp_kv_buf) |m| m.size else 0)) / (1024 * 1024),
            opts.max_ctx,
            mtp_opt != null,
            npu_rig != null,
            if (cpu_moe_pool != null) "on" else "off",
            if (cpu_moe_pool) |p| p.num_threads else 0,
            if (wstore.cold_direct_mmap) "mmap" else "lru",
        });

        return .{
            .allocator = allocator,
            .dev = dev,
            .kmod = kmod,
            .kernels = kernels,
            .wstore = wstore,
            .ple_table = ple_table,
            .embed_tokens = embed_tokens,
            .final_mixer = final_mixer,
            .lm_head = lm_head,
            .ple = ple,
            .layers = layers,
            .mtp = mtp_opt,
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
            .npu_rig = npu_rig,
            .cpu_moe_pool = cpu_moe_pool,
            .adaptive_chunk_s = if (npu_rig != null) (if (opts.npu_chunk_s == q4_npu.NPU_CHUNK_S_256) q4_npu.NPU_CHUNK_S_256 else q4_npu.NPU_CHUNK_S_512) else 128,
        };
    }

    pub fn clearGraphs(self: *Qwen4Xe) void {
        for (0..2) |bank| {
            for (0..SPLIT_BUCKETS) |bk| {
                if (self.s1_graphs[bank][bk]) |*g| {
                    g.deinit(self.dev);
                    self.s1_graphs[bank][bk] = null;
                }
                if (self.s2_mtp_graphs[bank][bk]) |*g| {
                    g.deinit(self.dev);
                    self.s2_mtp_graphs[bank][bk] = null;
                }
                if (self.s4_graphs[bank][bk]) |*g| {
                    g.deinit(self.dev);
                    self.s4_graphs[bank][bk] = null;
                }
                if (self.s1_hybrid[bank][bk]) |*hp| {
                    hp.deinit(self.dev, self.allocator);
                    self.s1_hybrid[bank][bk] = null;
                }
                if (self.s2_hybrid[bank][bk]) |*hp| {
                    hp.deinit(self.dev, self.allocator);
                    self.s2_hybrid[bank][bk] = null;
                }
                if (self.s4_hybrid[bank][bk]) |*hp| {
                    hp.deinit(self.dev, self.allocator);
                    self.s4_hybrid[bank][bk] = null;
                }
                for (0..2) |d| {
                    if (self.rollback_graphs[bank][bk][d]) |*g| {
                        g.deinit(self.dev);
                        self.rollback_graphs[bank][bk][d] = null;
                    }
                }
            }
            for (0..4) |ki| {
                if (self.s4_commit_finish_graphs[bank][ki]) |*g| {
                    g.deinit(self.dev);
                    self.s4_commit_finish_graphs[bank][ki] = null;
                }
                if (self.s4_commit_observe_graphs[bank][ki]) |*g| {
                    g.deinit(self.dev);
                    self.s4_commit_observe_graphs[bank][ki] = null;
                }
                for (0..SPLIT_BUCKETS) |bk| {
                    if (self.s4_commit_draft1_graphs[bank][ki][bk]) |*g| {
                        g.deinit(self.dev);
                        self.s4_commit_draft1_graphs[bank][ki][bk] = null;
                    }
                }
            }
        }
        if (self.mtp_prime_graph) |*g| {
            g.deinit(self.dev);
            self.mtp_prime_graph = null;
        }
        for (0..2) |b| {
            for (0..2) |ci| {
                if (self.npu_plans[b][ci]) |*np| {
                    np.deinit(self.dev);
                    self.npu_plans[b][ci] = null;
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
    }

    pub fn deinitChecked(self: *Qwen4Xe) !void {
        var npu_err: ?anyerror = null;
        if (self.npu_rig) |nr| {
            self.npu_rig = null;
            nr.deinitChecked() catch |e| {
                npu_err = e;
            };
        }
        if (self.cpu_moe_pool) |*p| {
            p.deinit();
            self.cpu_moe_pool = null;
        }
        self.live_kv_blocks.deinit(self.allocator);
        self.live_mtp_blocks.deinit(self.allocator);
        if (self.dev.quarantined) return error.DeviceQuarantined;
        self.clearGraphs();
        if (self.mtp_kv_buf) |*mb| {
            try self.dev.freeBuffer(mb);
            self.mtp_kv_buf = null;
        }
        try self.dev.freeBuffer(&self.attn_kv_buf);
        try self.dev.freeBuffer(&self.gdn_cache_buf);
        try self.dev.freeBuffer(&self.io_buf);
        try self.dev.freeBuffer(&self.scratch_buf);
        self.ple_table.deinit();
        self.wstore.deinit(self.dev);
        self.kmod.deinit(self.dev);
        if (npu_err) |e| return e;
    }

    pub fn isNpuPrefillActive(self: *const Qwen4Xe) bool {
        return if (self.npu_rig) |nr| nr.active and !nr.quarantined else false;
    }

    pub fn npuChunksExecuted(self: *const Qwen4Xe) u64 {
        return if (self.npu_rig) |nr| nr.chunks_executed else 0;
    }

    pub fn npuDispatchesExecuted(self: *const Qwen4Xe) u64 {
        return if (self.npu_rig) |nr| nr.dispatches_executed else 0;
    }

    pub fn npuSatFallbacks(self: *const Qwen4Xe) u64 {
        return if (self.npu_rig) |nr| nr.sat_fallbacks else 0;
    }

    pub fn deinit(self: *Qwen4Xe) void {
        self.deinitChecked() catch {};
    }

    pub fn isDeviceFaulted(self: *const Qwen4Xe) bool {
        return self.dev.quarantined;
    }

    pub fn setCandDelta(self: *Qwen4Xe, delta: f32) void {
        if (self.dev.quarantined or self.poisoned) return;
        self.cand_delta = delta;
        const ptr: *f32 = @ptrCast(@alignCast(self.io_buf.hostSlice().?.ptr + @as(usize, @intCast(self.io_layout.cand_delta))));
        ptr.* = delta;
        capabilities.cpuStoreFence();
    }

    pub fn setLmForceFull(self: *Qwen4Xe, force: bool) void {
        _ = self;
        _ = force;
    }

    fn resetTransientState(self: *Qwen4Xe) void {
        self.live_kv_blocks.clear();
        self.live_mtp_blocks.clear();
        self.pos = 0;
        self.mtp_pos = 0;
        self.mtp_ready = false;
        self.mtp_verify_pending = false;
        self.mtp_pending_mode = .none;
        self.mtp_redraft_ready = false;
        self.mtp_expect_tok = null;
        self.valid_logit_slots = 0;
        self.gdn_state_buf_idx = 0;
        self.ple_prev_toks = .{ EOS_TOKEN_ID, EOS_TOKEN_ID };
        self.logits_valid = false;
        self.poisoned = false;
    }

    pub fn pruneUnsharedLiveBlocks(self: *Qwen4Xe) void {
        self.live_kv_blocks.pruneUnshared();
        self.live_mtp_blocks.pruneUnshared();
    }

    pub fn resetCache(self: *Qwen4Xe) !void {
        if (self.dev.quarantined) return error.DeviceQuarantined;
        const sc = self.scratch_buf.hostSlice().?;
        @memset(sc[@intCast(self.sl.ple_conv_state)..][0 .. 9 * HC_DIM * 2], 0);
        @memset(sc[@intCast(self.sl.gdn_sync)..][0..1024], 0);
        @memset(sc[@intCast(self.sl.mtp_prev_tail)..][0 .. HC_DIM * 2], 0);
        @memset(self.gdn_cache_buf.hostSlice().?, 0);
        // Flush CPU-dirty zeroes out to DRAM so 1-way coherent Xe3 GPU writes never collide with dirty CPU lines!
        clflushRange(sc.ptr + @as(usize, @intCast(self.sl.ple_conv_state)), 9 * HC_DIM * 2);
        clflushRange(sc.ptr + @as(usize, @intCast(self.sl.gdn_sync)), 1024);
        clflushRange(sc.ptr + @as(usize, @intCast(self.sl.mtp_prev_tail)), HC_DIM * 2);
        clflushRange(self.gdn_cache_buf.hostSlice().?.ptr, @intCast(self.gdn_cache_buf.size));
        self.resetTransientState();
        capabilities.cpuStoreFence();
    }

    pub fn scrubSessionMemoryChecked(self: *Qwen4Xe) !void {
        if (self.dev.quarantined) return error.DeviceQuarantined;
        std.crypto.secureZero(u8, self.scratch_buf.hostSlice().?);
        std.crypto.secureZero(u8, self.io_buf.hostSlice().?);
        std.crypto.secureZero(u8, self.gdn_cache_buf.hostSlice().?);
        std.crypto.secureZero(u8, self.attn_kv_buf.hostSlice().?);
        if (self.mtp_kv_buf) |mb| std.crypto.secureZero(u8, mb.hostSlice().?);
        if (self.cpu_moe_pool) |*p| p.scrubSensitiveState();
        std.crypto.secureZero(u32, &self.ple_tok_hist);
        self.resetTransientState();
        self.setCandDelta(self.cand_delta);
        clflushRange(self.scratch_buf.hostSlice().?.ptr, @intCast(self.scratch_buf.size));
        clflushRange(self.io_buf.hostSlice().?.ptr, @intCast(self.io_buf.size));
        clflushRange(self.gdn_cache_buf.hostSlice().?.ptr, @intCast(self.gdn_cache_buf.size));
        clflushRange(self.attn_kv_buf.hostSlice().?.ptr, @intCast(self.attn_kv_buf.size));
        if (self.mtp_kv_buf) |mb| clflushRange(mb.hostSlice().?.ptr, @intCast(mb.size));
        capabilities.cpuStoreFence();
    }

    pub inline fn dAddr(self: *const Qwen4Xe, off: u64) u64 {
        return self.scratch_buf.gpu_va + off;
    }
    pub inline fn ioAddr(self: *const Qwen4Xe, off: u64) u64 {
        return self.io_buf.gpu_va + off;
    }
    pub inline fn gdnAddr(self: *const Qwen4Xe, off: u64) u64 {
        return self.gdn_cache_buf.gpu_va + off;
    }
    pub inline fn gdnStateAddr(self: *const Qwen4Xe, gc: GdnCacheEntry, bank: u1) u64 {
        return self.gdn_cache_buf.gpu_va + (if (bank == 0) gc.state0_off else gc.state1_off);
    }

    pub const recordEmbed = q4_graphs.recordEmbed;
    pub const recordQmm8 = q4_graphs.recordQmm8;
    pub const recordPleLayer1 = q4_graphs.recordPleLayer1;
    pub const recordHcMix = q4_graphs.recordHcMix;
    pub const recordGdnPrefillCore = q4_graphs.recordGdnPrefillCore;
    pub const recordCastF16ToBf16 = q4_graphs.recordCastF16ToBf16;
    pub const recordAttnQkRope = q4_graphs.recordAttnQkRope;
    pub const recordAttnSdpaOrFlash = q4_graphs.recordAttnSdpaOrFlash;
    pub const recordLayerPreRouted = q4_graphs.recordLayerPreRouted;
    pub const recordLayerPreRoutedNpu = q4_graphs.recordLayerPreRoutedNpu;
    pub const recordMlpPreRoutedNpu = q4_graphs.recordMlpPreRoutedNpu;
    pub const recordGdnPreZ = q4_graphs.recordGdnPreZ;
    pub const recordGdnCoreWithoutZ = q4_graphs.recordGdnCoreWithoutZ;
    pub const recordCastShOutAndCombine = q4_graphs.recordCastShOutAndCombine;
    pub const recordRoutedMoeGemmOnly = q4_graphs.recordRoutedMoeGemmOnly;
    pub const recordShDownAndCombineOnly = q4_graphs.recordShDownAndCombineOnly;
    pub const recordRoutedMoe = q4_graphs.recordRoutedMoe;
    pub const recordMtpStep = q4_graphs.recordMtpStep;
    pub const recordPrefillMtpObserve = q4_graphs.recordPrefillMtpObserve;
    pub const recordStandardHead = q4_graphs.recordStandardHead;
    pub const recordForwardTail = q4_graphs.recordForwardTail;
    pub const recordForwardFull = q4_graphs.recordForwardFull;
    pub const crossesSplitBucket = q4_layout.crossesSplitBucket;

    pub fn buildHybridPlan(
        self: *Qwen4Xe,
        S: u32,
        pos0: u32,
        bk: usize,
        bank: u1,
        compute_head: bool,
        spec_mode: q4_graphs.ForwardSpecMode,
        use_dynamic_pos: bool,
        with_prefill_mtp: bool,
        is_first_prefill: bool,
        mtp_pos0: u32,
    ) !HybridPlan {
        const hot = self.wstore.num_hot_layers;
        std.debug.assert(hot < NUM_LAYERS);
        const n_cold = NUM_LAYERS - hot;
        const pos_ctrl_addr = if (use_dynamic_pos) self.ioAddr(self.io_layout.step_ctrl) else 0;
        const spec_verify = (spec_mode != .none);

        var prefix_chunks: [8]replay.XeReplayGraph = undefined;
        var num_prefix: usize = 0;
        errdefer for (0..num_prefix) |i| prefix_chunks[i].deinit(self.dev);

        var tot_disp: u32 = 0;
        if (S <= 4 or hot <= HYBRID_PREFILL_LAYERS_PER_SUBMIT) {
            var prefix = replay.XeReplayGraph.init(self.allocator);
            errdefer prefix.deinit(self.dev);
            try self.recordEmbed(&prefix, self.ioAddr(self.io_layout.tok_ids), self.dAddr(self.sl.hyper), S, HC_COUNT);
            for (0..hot) |l| {
                try self.recordLayerPreRouted(&prefix, self.layers[l], self.dAddr(self.sl.hyper), S, pos0, bk, bank, spec_verify, pos_ctrl_addr);
                try self.recordRoutedMoe(&prefix, self.layers[l], self.dAddr(self.sl.hyper), self.dAddr(self.sl.top8_idx), S);
            }
            // First cold layer's dense + router ends the prefix graph!
            try self.recordLayerPreRouted(&prefix, self.layers[hot], self.dAddr(self.sl.hyper), S, pos0, bk, bank, spec_verify, pos_ctrl_addr);
            try prefix.compile(self.dev);
            tot_disp += @intCast(prefix.numDispatches());
            prefix_chunks[0] = prefix;
            num_prefix = 1;
        } else {
            // Split hot prefill layers into `<= 6`-layer submits so every CCS batch stays well < 5 s!
            var l_start: usize = 0;
            while (l_start < hot) {
                const l_end = @min(hot, l_start + HYBRID_PREFILL_LAYERS_PER_SUBMIT);
                const is_last_prefix = (l_end == hot);
                var pg = replay.XeReplayGraph.init(self.allocator);
                errdefer pg.deinit(self.dev);
                if (l_start == 0) {
                    try self.recordEmbed(&pg, self.ioAddr(self.io_layout.tok_ids), self.dAddr(self.sl.hyper), S, HC_COUNT);
                }
                for (l_start..l_end) |l| {
                    try self.recordLayerPreRouted(&pg, self.layers[l], self.dAddr(self.sl.hyper), S, pos0, bk, bank, spec_verify, pos_ctrl_addr);
                    try self.recordRoutedMoe(&pg, self.layers[l], self.dAddr(self.sl.hyper), self.dAddr(self.sl.top8_idx), S);
                }
                if (is_last_prefix) {
                    try self.recordLayerPreRouted(&pg, self.layers[hot], self.dAddr(self.sl.hyper), S, pos0, bk, bank, spec_verify, pos_ctrl_addr);
                }
                try pg.compile(self.dev);
                tot_disp += @intCast(pg.numDispatches());
                prefix_chunks[num_prefix] = pg;
                num_prefix += 1;
                l_start = l_end;
            }
        }

        const cont = try self.allocator.alloc(replay.XeReplayGraph, n_cold);
        var built: usize = 0;
        errdefer {
            for (0..built) |i| cont[i].deinit(self.dev);
            self.allocator.free(cont);
        }

        const use_cpu_cold = (S <= 4 and self.cpu_moe_pool != null and self.wstore.hasCpuColdPath());
        for (0..n_cold) |ci| {
            const l = hot + ci;
            var g = replay.XeReplayGraph.init(self.allocator);
            errdefer g.deinit(self.dev);

            // When `use_cpu_cold` is true (`S <= 4`), CPU AVX2/FMA `CpuMoePool` runs cold routed MoE
            // + shared-expert/HC hyper combine directly in UMA, eliminating GPU MoE dispatches & staging!
            if (!use_cpu_cold) {
                try self.recordRoutedMoe(&g, self.layers[l], self.dAddr(self.sl.hyper), self.dAddr(self.sl.staged_idx), S);
            }
            if (l + 1 < NUM_LAYERS) {
                try self.recordLayerPreRouted(&g, self.layers[l + 1], self.dAddr(self.sl.hyper), S, pos0, bk, bank, spec_verify, pos_ctrl_addr);
            } else {
                try self.recordForwardTail(&g, S, pos0, bk, compute_head, spec_mode, use_dynamic_pos);
                if (with_prefill_mtp) {
                    try self.recordPrefillMtpObserve(&g, S, is_first_prefill, mtp_pos0);
                }
            }
            if (g.numDispatches() > 0) {
                try g.compile(self.dev);
                tot_disp += @intCast(g.numDispatches());
            }
            cont[ci] = g;
            built += 1;
        }

        return .{
            .prefix_chunks = prefix_chunks,
            .num_prefix = num_prefix,
            .cont = cont,
            .total_dispatches = tot_disp,
            .cpu_cold_moe = use_cpu_cold,
        };
    }

    fn executeColdLayerCpuMoe(self: *Qwen4Xe, layer_idx: usize, S: u32) !void {
        const pool = &(self.cpu_moe_pool.?);
        const sc_base = self.scratch_buf.hostSlice().?.ptr;
        const n_pairs: usize = @as(usize, S) * TOP_K;

        const raw_idx_ptr = sc_base + @as(usize, @intCast(self.sl.top8_idx));
        const top8_w_ptr = sc_base + @as(usize, @intCast(self.sl.top8_w));
        const mixed_ptr = sc_base + @as(usize, @intCast(self.sl.mixed));
        const sh_out_ptr = sc_base + @as(usize, @intCast(self.sl.sh_out));
        const sh_egate_ptr = sc_base + @as(usize, @intCast(self.sl.sh_egate));
        const hc_inj_ptr = sc_base + @as(usize, @intCast(self.sl.hc_inject));
        const hyper_ptr = sc_base + @as(usize, @intCast(self.sl.hyper));

        // 1-Way Coherent (PAT 1) GPU->CPU handoff: invalidate any stale clean CPU cache lines
        // before reading GPU-written scratch outputs!
        clflushRange(raw_idx_ptr, n_pairs * 4);
        clflushRange(top8_w_ptr, n_pairs * 4);
        clflushRange(mixed_ptr, @as(usize, S) * DIM * 2);
        clflushRange(sh_out_ptr, @as(usize, S) * DIM * 2);
        clflushRange(sh_egate_ptr, @as(usize, S) * 2);
        clflushRange(hc_inj_ptr, @as(usize, S) * HC_COUNT * 4);
        clflushRange(hyper_ptr, @as(usize, S) * HC_DIM * 2);

        const raw_idx: [*]const u32 = @ptrCast(@alignCast(raw_idx_ptr));
        const top8_w: [*]const f32 = @ptrCast(@alignCast(top8_w_ptr));
        const mixed_u16: [*]const u16 = @ptrCast(@alignCast(mixed_ptr));
        const sh_out_u16: [*]const u16 = @ptrCast(@alignCast(sh_out_ptr));
        const sh_egate_u16: [*]const u16 = @ptrCast(@alignCast(sh_egate_ptr));
        const hc_inj_f32: [*]const f32 = @ptrCast(@alignCast(hc_inj_ptr));
        const hyper_u16: [*]u16 = @ptrCast(@alignCast(hyper_ptr));

        var routed_f32: [DIM]f32 align(64) = undefined;
        if (self.wstore.cold_direct_mmap) {
            var djobs: [TOP_K]moe_q4_simd.DirectExpertJob = undefined;
            for (0..S) |s| {
                const base_k = s * TOP_K;
                try self.wstore.buildDirectColdJobs(layer_idx, raw_idx[base_k .. base_k + TOP_K], top8_w[base_k .. base_k + TOP_K], &djobs);
                const x_row: *const [DIM]u16 = @ptrCast(mixed_u16 + s * DIM);
                pool.executeBatchDirect(x_row, &djobs, &routed_f32);

                const sh_row: *const [DIM]u16 = @ptrCast(sh_out_u16 + s * DIM);
                const inj_row: *const [HC_COUNT]f32 = @ptrCast(hc_inj_f32 + s * HC_COUNT);
                const hyp_row: *[HC_DIM]u16 = @ptrCast(hyper_u16 + s * HC_DIM);
                combineRoutedSharedHyperCpu(&routed_f32, sh_row, sh_egate_u16[s], inj_row, hyp_row);
            }
        } else {
            var block_ptrs: [32][*]const u8 = undefined;
            _ = try self.wstore.acquireColdExpertsForCpu(layer_idx, raw_idx[0..n_pairs], block_ptrs[0..n_pairs]);

            var jobs: [TOP_K]moe_q4_simd.ExpertJob = undefined;
            for (0..S) |s| {
                const base_k = s * TOP_K;
                for (0..TOP_K) |k| {
                    jobs[k] = .{
                        .block_ptr = block_ptrs[base_k + k],
                        .weight = top8_w[base_k + k],
                    };
                }
                const x_row: *const [DIM]u16 = @ptrCast(mixed_u16 + s * DIM);
                pool.executeBatch(x_row, &jobs, &routed_f32);

                const sh_row: *const [DIM]u16 = @ptrCast(sh_out_u16 + s * DIM);
                const inj_row: *const [HC_COUNT]f32 = @ptrCast(hc_inj_f32 + s * HC_COUNT);
                const hyp_row: *[HC_DIM]u16 = @ptrCast(hyper_u16 + s * HC_DIM);
                combineRoutedSharedHyperCpu(&routed_f32, sh_row, sh_egate_u16[s], inj_row, hyp_row);
            }
        }

        // Write back and evict CPU-dirty `hyper` lines immediately so GPU reads fresh values AND
        // subsequent GPU writes to `hyper` are NEVER clobbered by stale dirty CPU cache lines!
        clflushRange(hyper_ptr, @as(usize, S) * HC_DIM * 2);
        capabilities.cpuStoreFence();
        self.cpu_cold_moe_dispatches += 1;
    }

    pub fn submitTimed(self: *Qwen4Xe, g: *replay.XeReplayGraph, timeout_ns: u64) !f64 {
        const t0 = monotonicNs();
        try g.submitAndWait(self.dev, timeout_ns);
        const ms: f64 = @as(f64, @floatFromInt(monotonicNs() -| t0)) / 1e6;
        if (ms > self.max_submit_ms) self.max_submit_ms = ms;
        return ms;
    }

    pub fn executeHybridPlan(self: *Qwen4Xe, hp: *HybridPlan, S: u32, timeout_ns: u64) !f64 {
        const hot = self.wstore.num_hot_layers;
        const sc_base = self.scratch_buf.hostSlice().?.ptr;
        const raw_idx: [*]const u32 = @ptrCast(@alignCast(sc_base + @as(usize, @intCast(self.sl.top8_idx))));
        const stg_idx: [*]u32 = @ptrCast(@alignCast(sc_base + @as(usize, @intCast(self.sl.staged_idx))));
        const n_pairs: usize = @as(usize, S) * TOP_K;

        var peak_submit: f64 = 0.0;
        for (0..hp.num_prefix) |pi| {
            const ms = try self.submitTimed(&hp.prefix_chunks[pi], timeout_ns);
            if (ms > peak_submit) peak_submit = ms;
        }
        for (hp.cont, 0..) |*cg, ci| {
            if (hp.cpu_cold_moe) {
                try self.executeColdLayerCpuMoe(hot + ci, S);
            } else {
                clflushRange(@ptrCast(raw_idx), n_pairs * 4);
                _ = try self.wstore.stageColdActiveExperts(hot + ci, raw_idx[0..n_pairs], stg_idx[0..n_pairs]);
            }
            if (cg.numDispatches() > 0) {
                const ms = try self.submitTimed(cg, timeout_ns);
                if (ms > peak_submit) peak_submit = ms;
            }
        }
        return peak_submit;
    }

    fn ensureS1Full(self: *Qwen4Xe, bank: u1, bk: usize) !*replay.XeReplayGraph {
        if (self.s1_graphs[bank][bk] == null) {
            var g = replay.XeReplayGraph.init(self.allocator);
            errdefer g.deinit(self.dev);
            try self.recordForwardFull(&g, 1, 0, bk, bank, true, .none, true);
            try g.compile(self.dev);
            self.s1_graphs[bank][bk] = g;
        }
        return &self.s1_graphs[bank][bk].?;
    }

    fn ensureS1Hybrid(self: *Qwen4Xe, bank: u1, bk: usize) !*HybridPlan {
        if (self.s1_hybrid[bank][bk] == null) {
            self.s1_hybrid[bank][bk] = try self.buildHybridPlan(1, 0, bk, bank, true, .none, true, false, false, 0);
        }
        return &self.s1_hybrid[bank][bk].?;
    }

    fn ensureS2Full(self: *Qwen4Xe, bank: u1, bk: usize) !*replay.XeReplayGraph {
        if (self.s2_mtp_graphs[bank][bk] == null) {
            var g = replay.XeReplayGraph.init(self.allocator);
            errdefer g.deinit(self.dev);
            try self.recordForwardFull(&g, 2, 0, bk, bank, true, .s2_mtp, true);
            try g.compile(self.dev);
            self.s2_mtp_graphs[bank][bk] = g;
        }
        return &self.s2_mtp_graphs[bank][bk].?;
    }

    fn ensureS2Hybrid(self: *Qwen4Xe, bank: u1, bk: usize) !*HybridPlan {
        if (self.s2_hybrid[bank][bk] == null) {
            self.s2_hybrid[bank][bk] = try self.buildHybridPlan(2, 0, bk, bank, true, .s2_mtp, true, false, false, 0);
        }
        return &self.s2_hybrid[bank][bk].?;
    }

    pub fn ensureS4Full(self: *Qwen4Xe, bank: u1, bk: usize) !*replay.XeReplayGraph {
        if (self.s4_graphs[bank][bk] == null) {
            var g = replay.XeReplayGraph.init(self.allocator);
            errdefer g.deinit(self.dev);
            try self.recordForwardFull(&g, 4, 0, bk, bank, true, .s4_verify, true);
            try g.compile(self.dev);
            self.s4_graphs[bank][bk] = g;
        }
        return &self.s4_graphs[bank][bk].?;
    }

    pub fn ensureS4Hybrid(self: *Qwen4Xe, bank: u1, bk: usize) !*HybridPlan {
        if (self.s4_hybrid[bank][bk] == null) {
            self.s4_hybrid[bank][bk] = try self.buildHybridPlan(4, 0, bk, bank, true, .s4_verify, true, false, false, 0);
        }
        return &self.s4_hybrid[bank][bk].?;
    }

    pub fn ensureMtpPrimeGraph(self: *Qwen4Xe, mtp: MtpWeights) !*replay.XeReplayGraph {
        if (self.mtp_prime_graph == null) {
            const pos_addr = self.ioAddr(self.io_layout.step_ctrl) + 192;
            var g = replay.XeReplayGraph.init(self.allocator);
            errdefer g.deinit(self.dev);
            try self.recordMtpStep(&g, mtp, self.ioAddr(self.io_layout.tok_ids), self.dAddr(self.sl.mtp_prev_tail), 1, 0, 0, 0, false, pos_addr, 0);
            try g.compile(self.dev);
            self.mtp_prime_graph = g;
        }
        return &self.mtp_prime_graph.?;
    }

    pub const recordS4CommitGraph = q4_s4.recordS4CommitGraph;
    pub const rewindToTail = q4_s4.rewindToTail;
    pub const ensurePrimedForS4 = q4_s4.ensurePrimedForS4;
    pub const stepVerifyS4 = q4_s4.stepVerifyS4;
    pub const commitS4 = q4_s4.commitS4;

    fn ensureMtpSingleGraph(self: *Qwen4Xe, slot: *?replay.XeReplayGraph, mtp: MtpWeights, hidden_addr: u64, bk: usize) !*replay.XeReplayGraph {
        if (slot.* == null) {
            const pos_addr = self.ioAddr(self.io_layout.step_ctrl) + 192;
            var g = replay.XeReplayGraph.init(self.allocator);
            errdefer g.deinit(self.dev);
            try self.recordMtpStep(&g, mtp, self.ioAddr(self.io_layout.tok_ids), hidden_addr, 1, 0, bk, self.ioAddr(self.io_layout.mtp_draft_toks), true, pos_addr, pos_addr);
            try g.compile(self.dev);
            slot.* = g;
        }
        return &slot.*.?;
    }

    fn ensureRollbackGraph(self: *Qwen4Xe, mtp: MtpWeights, bank: u1, bk: usize, draft_next: bool) !*replay.XeReplayGraph {
        const d_idx: usize = if (draft_next) 1 else 0;
        if (self.rollback_graphs[bank][bk][d_idx] == null) {
            const rb_pos_addr = self.ioAddr(self.io_layout.step_ctrl) + 192;
            var g = replay.XeReplayGraph.init(self.allocator);
            errdefer g.deinit(self.dev);
            // Restore `mtp_prev_tail = hyper[pos0]` (slot 0) on S=2 reject so `rewindToTail()` stays exact!
            try g.add(self.kernels.mtp_prep, .{ HC_DIM / 256, 1, 1 }, q4_glsl.MtpPrepArgs{ .a_addr = self.dAddr(self.sl.mtp_hidden_in), .c_addr = self.dAddr(self.sl.mtp_prev_tail), .dim = HC_DIM, .eps = 0.0, .mode = 2 }, .none);
            try g.add(self.kernels.mtp_prep, .{ (9 * HC_DIM) / 256, 1, 1 }, q4_glsl.MtpPrepArgs{ .a_addr = self.dAddr(self.sl.ple_conv_hist) + @as(u64, HC_DIM) * 2, .c_addr = self.dAddr(self.sl.ple_conv_state), .dim = 9 * HC_DIM, .eps = 0.0, .mode = 2 }, .none);
            for (self.layers) |lw| {
                if (lw.is_full_attn) continue;
                const gc = self.gdn_caches[lw.gdn_slot];
                try g.add(self.kernels.mtp_prep, .{ (3 * GDN_CONV_DIM) / 256, 1, 1 }, q4_glsl.MtpPrepArgs{ .a_addr = self.gdnAddr(gc.hist_off) + @as(u64, GDN_CONV_DIM) * 2, .c_addr = self.gdnAddr(gc.conv_off), .dim = 3 * GDN_CONV_DIM, .eps = 0.0, .mode = 2 }, .none);
                const cur_st = self.gdnStateAddr(gc, bank);
                try g.add(self.kernels.gdn_delta, .{ GDN_DV / 16, GDN_NV, 1 }, q4_glsl.GdnDeltaArgs{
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
                }, .none);
            }
            try self.recordMtpStep(&g, mtp, self.ioAddr(self.io_layout.tok_ids), self.dAddr(self.sl.mtp_hidden_in), 1, 0, bk, if (draft_next) self.ioAddr(self.io_layout.mtp_draft_toks) else 0, draft_next, rb_pos_addr, rb_pos_addr);
            try g.compile(self.dev);
            self.rollback_graphs[bank][bk][d_idx] = g;
        }
        return &self.rollback_graphs[bank][bk][d_idx].?;
    }

    pub fn stageInputs(self: *Qwen4Xe, tokens: []const u32, pos0: u32, mtp_pos0: u32) [2]u32 {
        const io_base = self.io_buf.hostSlice().?.ptr;
        const sc_base = self.scratch_buf.hostSlice().?.ptr;
        const tok_dst: [*]u32 = @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.tok_ids))));
        const ctrl_dst: [*]u32 = @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.step_ctrl))));
        const ple_dst: [*]u16 = @ptrCast(@alignCast(sc_base + @as(usize, @intCast(self.sl.ple_emb))));

        for (tokens, 0..) |t, ci| {
            tok_dst[ci] = t;
        }
        ctrl_dst[0] = pos0;
        ctrl_dst[16] = mtp_pos0;
        ctrl_dst[32] = mtp_pos0 + 1;

        const next_prev = self.ple_table.lookupBatchStaged(tokens, self.ple_prev_toks, &self.ple_tok_hist, ple_dst);
        capabilities.cpuStoreFence();
        return next_prev;
    }

    fn readHeadResult(self: *const Qwen4Xe) !struct { tok: u32, val: f32 } {
        const io_base = self.io_buf.hostSlice().?.ptr;
        clflushRange(io_base + @as(usize, @intCast(self.io_layout.out_tok)), 64);
        clflushRange(io_base + @as(usize, @intCast(self.io_layout.out_val)), 64);
        const tok: u32 = @as(*const u32, @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.out_tok))))).*;
        const val: f32 = @as(*const f32, @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.out_val))))).*;
        if (tok >= VOCAB or !std.math.isFinite(val)) return error.InvalidModelOutput;
        return .{ .tok = tok, .val = val };
    }

    pub fn stageMtpSingle(self: *Qwen4Xe, tok: u32, pos_val: u32) void {
        const io_base = self.io_buf.hostSlice().?.ptr;
        @as([*]u32, @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.tok_ids)))))[0] = tok;
        @as([*]u32, @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.step_ctrl)))))[48] = pos_val;
        capabilities.cpuStoreFence();
    }

    pub fn readMtpDraftTok(self: *const Qwen4Xe) !u32 {
        const io_base = self.io_buf.hostSlice().?.ptr;
        clflushRange(io_base + @as(usize, @intCast(self.io_layout.mtp_draft_toks)), 64);
        const draft: u32 = @as(*const u32, @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.mtp_draft_toks))))).*;
        if (draft >= VOCAB) return error.InvalidModelOutput;
        return draft;
    }

    pub fn stepOne(self: *Qwen4Xe, tok: u32) !StepResult {
        if (self.poisoned) return error.ModelPoisoned;
        if (self.dev.quarantined) return error.DeviceQuarantined;
        if (self.mtp_verify_pending) return error.MtpVerifyPending;
        if (tok >= VOCAB) return error.InvalidTokenId;
        if (self.pos >= self.max_ctx) return error.ContextFull;

        errdefer self.poisoned = true;
        const bk = splitBucket(self.pos);
        const bank = self.gdn_state_buf_idx;
        const next_prev = self.stageInputs(&[_]u32{tok}, self.pos, self.mtp_pos);
        self.live_kv_blocks.truncateTo(self.pos);

        var dispatches: u32 = 0;
        if (self.wstore.isFullUma()) {
            const g = try self.ensureS1Full(bank, bk);
            try g.submitAndWait(self.dev, STEP_TIMEOUT_NS);
            dispatches = @intCast(g.numDispatches());
        } else {
            const hp = try self.ensureS1Hybrid(bank, bk);
            _ = try self.executeHybridPlan(hp, 1, STEP_TIMEOUT_NS);
            dispatches = hp.total_dispatches;
        }
        const hr = try self.readHeadResult();

        self.ple_prev_toks = next_prev;
        self.pos += 1;
        self.logits_valid = true;
        self.valid_logit_slots = 1;
        self.mtp_ready = false;
        self.mtp_expect_tok = null;
        return .{ .next_tok = hr.tok, .max_logit = hr.val, .dispatches = dispatches };
    }

    const executeNpuAssistedChunk = q4_npu.executeNpuAssistedChunk;

    /// Execute a Full-UMA prefill chunk, splitting large `S >= 128` chunks across `<= 14`-layer
    /// batches so every individual CCS submit stays well under the 5 s kernel job timeout even on
    /// cold first-touch weight page walks.
    fn executeFullUmaPrefillChunk(
        self: *Qwen4Xe,
        S: u32,
        pos0: u32,
        bk: usize,
        bank: u1,
        compute_head: bool,
        with_mtp: bool,
        is_first: bool,
        mtp_pos0: u32,
    ) !struct { dispatches: u32, peak_submit_ms: f64 } {
        if (S < 128) {
            var g = replay.XeReplayGraph.init(self.allocator);
            defer g.deinit(self.dev);
            try self.recordForwardFull(&g, S, pos0, bk, bank, compute_head, .none, false);
            if (with_mtp) try self.recordPrefillMtpObserve(&g, S, is_first, mtp_pos0);
            try g.compile(self.dev);
            const ms = try self.submitTimed(&g, PREFILL_TIMEOUT_NS);
            return .{ .dispatches = @intCast(g.numDispatches()), .peak_submit_ms = ms };
        }
        var total_disp: u32 = 0;
        var peak_submit: f64 = 0.0;
        var l_start: usize = 0;
        while (l_start < NUM_LAYERS) {
            const l_end = @min(NUM_LAYERS, l_start + FULL_UMA_PREFILL_LAYERS_PER_SUBMIT);
            var g = replay.XeReplayGraph.init(self.allocator);
            defer g.deinit(self.dev);
            if (l_start == 0) {
                try self.recordEmbed(&g, self.ioAddr(self.io_layout.tok_ids), self.dAddr(self.sl.hyper), S, HC_COUNT);
            }
            for (l_start..l_end) |l| {
                try self.recordLayerPreRouted(&g, self.layers[l], self.dAddr(self.sl.hyper), S, pos0, bk, bank, false, 0);
                try self.recordRoutedMoe(&g, self.layers[l], self.dAddr(self.sl.hyper), self.dAddr(self.sl.top8_idx), S);
            }
            if (l_end == NUM_LAYERS) {
                try self.recordForwardTail(&g, S, pos0, bk, compute_head, .none, false);
                if (with_mtp) try self.recordPrefillMtpObserve(&g, S, is_first, mtp_pos0);
            }
            try g.compile(self.dev);
            const ms = try self.submitTimed(&g, PREFILL_TIMEOUT_NS);
            if (ms > peak_submit) peak_submit = ms;
            total_disp += @intCast(g.numDispatches());
            l_start = l_end;
        }
        return .{ .dispatches = total_disp, .peak_submit_ms = peak_submit };
    }

    fn prefillImpl(self: *Qwen4Xe, tokens: []const u32, compute_head: bool, with_mtp: bool) !StepResult {
        if (tokens.len == 0) return error.EmptyPrompt;
        if (self.poisoned) return error.ModelPoisoned;
        if (self.dev.quarantined) return error.DeviceQuarantined;
        if (self.mtp_verify_pending) return error.MtpVerifyPending;
        if (self.pos + tokens.len > self.max_ctx) return error.ContextFull;
        for (tokens) |t| if (t >= VOCAB) return error.InvalidTokenId;

        if (!with_mtp and tokens.len == 1 and compute_head) return self.stepOne(tokens[0]);

        // Cached S=1 tracked-MTP fast path (used at split-KV bucket edges and context-end tail):
        // reuses cached `ensureMtpPrimeGraph` + cached `stepOne` with ZERO one-shot graphs!
        if (with_mtp and tokens.len == 1 and compute_head and self.pos > 0 and self.mtp_ready and self.mtp_pos + 1 == self.pos) {
            const mtp = self.mtp.?;
            const mg = try self.ensureMtpPrimeGraph(mtp);
            errdefer self.poisoned = true;
            self.stageMtpSingle(tokens[0], self.mtp_pos);
            self.live_mtp_blocks.truncateTo(self.mtp_pos);
            try mg.submitAndWait(self.dev, STEP_TIMEOUT_NS);
            self.mtp_pos += 1;
            const res = try self.stepOne(tokens[0]);
            const sc = self.scratch_buf.hostSlice().?;
            const hyp_off: usize = @intCast(self.sl.hyper);
            const tail_off: usize = @intCast(self.sl.mtp_prev_tail);
            clflushRange(sc.ptr + hyp_off, HC_DIM * 2);
            @memcpy(sc[tail_off .. tail_off + HC_DIM * 2], sc[hyp_off .. hyp_off + HC_DIM * 2]);
            capabilities.cpuStoreFence();
            self.mtp_ready = true;
            self.mtp_expect_tok = null;
            return res;
        }

        errdefer self.poisoned = true;
        var last_res: StepResult = .{ .next_tok = 0, .max_logit = 0.0, .dispatches = 0 };
        var off: usize = 0;
        while (off < tokens.len) {
            // Keep individual chunk exec time well below the 5 s kernel CCS job_timeout_ms!
            // Adaptive chunk halving shrinks chunk size if a long-context chunk exceeds 2.8 s.
            const npu_avail = if (self.npu_rig) |nr| (nr.active and !nr.quarantined) else false;
            if (!npu_avail and self.adaptive_chunk_s > MAX_DESKTOP_PREFILL_CHUNK) {
                self.adaptive_chunk_s = MAX_DESKTOP_PREFILL_CHUNK;
            }
            const max_s: usize = @max(@as(usize, 64), @as(usize, self.adaptive_chunk_s));
            const rem_toks = tokens.len - off;
            const chunk_len: usize = if (npu_avail and rem_toks >= q4_npu.NPU_CHUNK_S_256 and rem_toks < max_s)
                q4_npu.NPU_CHUNK_S_256
            else
                @min(rem_toks, max_s);
            const is_last = (off + chunk_len == tokens.len);
            const chunk = tokens[off .. off + chunk_len];
            const S: u32 = @intCast(chunk_len);
            const is_first = (self.pos == 0);
            const bank = self.gdn_state_buf_idx;
            const bk = splitBucket(self.pos + S - 1);
            const next_prev = self.stageInputs(chunk, self.pos, self.mtp_pos);
            self.live_kv_blocks.truncateTo(self.pos);
            if (with_mtp) self.live_mtp_blocks.truncateTo(self.mtp_pos);

            const t_chunk0 = monotonicNs();
            var peak_submit_ms: f64 = 0.0;
            const npu_ready = if (self.npu_rig) |nr| nr.supportsChunk(S) else false;
            if (npu_ready) {
                last_res.dispatches = try self.executeNpuAssistedChunk(self.npu_rig.?, S, self.pos, bk, bank, is_last and compute_head, with_mtp, is_first, self.mtp_pos);
            } else if (self.wstore.isFullUma()) {
                const fr = try self.executeFullUmaPrefillChunk(S, self.pos, bk, bank, is_last and compute_head, with_mtp, is_first, self.mtp_pos);
                last_res.dispatches = fr.dispatches;
                peak_submit_ms = fr.peak_submit_ms;
            } else {
                var hp = try self.buildHybridPlan(S, self.pos, bk, bank, is_last and compute_head, .none, false, with_mtp, is_first, self.mtp_pos);
                defer hp.deinit(self.dev, self.allocator);
                peak_submit_ms = try self.executeHybridPlan(&hp, S, PREFILL_TIMEOUT_NS);
                last_res.dispatches = hp.total_dispatches;
            }
            const chunk_ms: f64 = @as(f64, @floatFromInt(monotonicNs() -| t_chunk0)) / 1e6;
            if (chunk_ms > self.max_chunk_ms) self.max_chunk_ms = chunk_ms;
            // Adapt chunk size based on per-submit GPU time (NOT disk staging), and recover when fast!
            if (!npu_ready and !self.freeze_adaptive_chunk) {
                if (peak_submit_ms > 1500.0 and self.adaptive_chunk_s > 64) {
                    self.adaptive_chunk_s = @max(@as(u32, 64), self.adaptive_chunk_s / 2);
                } else if (peak_submit_ms > 0.0 and peak_submit_ms < 350.0 and self.adaptive_chunk_s < MAX_DESKTOP_PREFILL_CHUNK) {
                    self.adaptive_chunk_s = @min(MAX_DESKTOP_PREFILL_CHUNK, self.adaptive_chunk_s * 2);
                }
            }

            self.ple_prev_toks = next_prev;
            self.pos += S;
            if (with_mtp) {
                self.mtp_pos += if (is_first) (S - 1) else S;
                self.mtp_ready = (self.pos > 0 and self.mtp_pos + 1 == self.pos);
            } else {
                self.mtp_ready = false;
            }
            self.mtp_expect_tok = null;
            off += chunk_len;
        }

        if (compute_head) {
            const hr = try self.readHeadResult();
            last_res.next_tok = hr.tok;
            last_res.max_logit = hr.val;
            self.logits_valid = true;
            self.valid_logit_slots = 1;
        } else {
            self.logits_valid = false;
            self.valid_logit_slots = 0;
        }
        return last_res;
    }

    pub fn prefillBatch(self: *Qwen4Xe, tokens: []const u32, compute_head: bool) !StepResult {
        return self.prefillImpl(tokens, compute_head, false);
    }

    pub fn prefillForMtpChunk(self: *Qwen4Xe, tokens: []const u32, compute_logits: bool, next_tok_hint: ?u32) !StepResult {
        _ = next_tok_hint;
        return self.prefillImpl(tokens, compute_logits, self.mtp != null);
    }

    pub fn prefillForMtp(self: *Qwen4Xe, tokens: []const u32) !StepResult {
        return self.prefillForMtpChunk(tokens, true, null);
    }

    pub fn mtpDraftInitial(self: *Qwen4Xe, anchor: u32) !u32 {
        if (self.poisoned) return error.ModelPoisoned;
        if (self.dev.quarantined) return error.DeviceQuarantined;
        const mtp = self.mtp orelse return error.MtpNotLoaded;
        if (self.mtp_pending_mode != .none) return error.MtpVerifyPending;
        if (!self.mtp_ready or self.mtp_pos + 1 != self.pos) return error.MtpStateDesync;
        if (anchor >= VOCAB) return error.InvalidTokenId;
        if (self.mtp_pos >= self.max_ctx) return error.ContextFull;

        errdefer self.poisoned = true;
        self.stageMtpSingle(anchor, self.mtp_pos);
        self.live_mtp_blocks.truncateTo(self.mtp_pos);
        const bk = splitBucket(self.mtp_pos);
        const g = try self.ensureMtpSingleGraph(&self.mtp_init_graphs[bk], mtp, self.dAddr(self.sl.mtp_prev_tail), bk);
        try g.submitAndWait(self.dev, STEP_TIMEOUT_NS);
        const draft = try self.readMtpDraftTok();
        self.mtp_pos += 1;
        self.mtp_ready = false;
        self.mtp_redraft_ready = false;
        self.mtp_expect_tok = anchor;
        self.valid_logit_slots = 0;
        return draft;
    }

    pub fn canVerifyS4(self: *const Qwen4Xe) bool {
        return self.mtp != null and !self.s4_uma_disabled and !self.poisoned and !self.dev.quarantined;
    }

    pub fn stepVerifyAndDraft(self: *Qwen4Xe, anchor: u32, draft: u32) !VerifyDraftResult {
        if (self.poisoned) return error.ModelPoisoned;
        if (self.dev.quarantined) return error.DeviceQuarantined;
        if (self.mtp == null) return error.MtpNotLoaded;
        if (self.mtp_pending_mode != .none) return error.MtpVerifyAlreadyPending;
        if (self.pos == 0 or self.mtp_ready or self.mtp_pos != self.pos) return error.MtpPositionDesync;
        if (self.mtp_expect_tok == null or self.mtp_expect_tok.? != anchor) return error.MtpTokenDesync;
        if (self.pos + 2 > self.max_ctx or self.mtp_pos + 2 > self.max_ctx) return error.ContextFull;
        if (crossesSplitBucket(self.pos, 2)) return error.SplitBucketEdgeUnsupported;
        if (anchor >= VOCAB or draft >= VOCAB) return error.InvalidTokenId;

        const bk = splitBucket(self.pos);
        const bank = self.gdn_state_buf_idx;

        // Build/compile cached S=2 graph BEFORE staging inputs or arming `poisoned` so a pre-submit
        // build/UMA failure leaves live model state clean (matching `stepVerifyS4`).
        var full_g: ?*replay.XeReplayGraph = null;
        var hyb_p: ?*HybridPlan = null;
        if (self.wstore.isFullUma()) {
            full_g = try self.ensureS2Full(bank, bk);
        } else {
            hyb_p = try self.ensureS2Hybrid(bank, bk);
        }

        self.mtp_redraft_ready = false;
        self.logits_valid = false;
        self.valid_logit_slots = 0;
        const next_prev = self.stageInputs(&[_]u32{ anchor, draft }, self.pos, self.mtp_pos);
        self.live_kv_blocks.truncateTo(self.pos);
        self.live_mtp_blocks.truncateTo(self.mtp_pos);

        errdefer self.poisoned = true;
        var dispatches: u32 = 0;
        if (full_g) |g| {
            try g.submitAndWait(self.dev, STEP_TIMEOUT_NS);
            dispatches = @intCast(g.numDispatches());
        } else {
            const hp = hyb_p.?;
            _ = try self.executeHybridPlan(hp, 2, STEP_TIMEOUT_NS);
            dispatches = hp.total_dispatches;
        }

        const io_base = self.io_buf.hostSlice().?.ptr;
        clflushRange(io_base + @as(usize, @intCast(self.io_layout.out_tok)), 64);
        clflushRange(io_base + @as(usize, @intCast(self.io_layout.out_val)), 64);
        const out_tok: [*]const u32 = @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.out_tok))));
        const out_val: [*]const f32 = @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.out_val))));
        const spec_draft = try self.readMtpDraftTok();
        if (out_tok[0] >= VOCAB or out_tok[1] >= VOCAB or !std.math.isFinite(out_val[0]) or !std.math.isFinite(out_val[1])) {
            return error.InvalidModelOutput;
        }

        self.ple_prev_toks = next_prev;
        self.logits_valid = true;
        self.valid_logit_slots = 2;
        self.mtp_verify_pending = true;
        self.mtp_pending_mode = .s2;
        self.mtp_pending_pos0 = self.pos;
        self.mtp_pending_bank = bank;
        return .{
            .tok0 = out_tok[0],
            .tok1 = out_tok[1],
            .logit0 = out_val[0],
            .logit1 = out_val[1],
            .spec_next_draft = spec_draft,
            .dispatches = dispatches,
        };
    }

    pub fn commitFastAccept(self: *Qwen4Xe, pos0: u32) void {
        if (self.mtp == null or self.mtp_pending_mode != .s2 or pos0 != self.mtp_pending_pos0 or self.gdn_state_buf_idx != self.mtp_pending_bank) {
            self.poisoned = true;
            return;
        }
        const io_base = self.io_buf.hostSlice().?.ptr;
        const out_tok: [*]const u32 = @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.out_tok))));
        self.mtp_verify_pending = false;
        self.mtp_pending_mode = .none;
        self.gdn_state_buf_idx ^= 1;
        self.pos = pos0 + 2;
        self.mtp_pos = pos0 + 2;
        self.mtp_ready = false;
        self.mtp_redraft_ready = true;
        self.mtp_expect_tok = out_tok[1];
    }

    pub fn mtpRollbackAndDraft(self: *Qwen4Xe, pos0: u32, bonus_tok: u32, draft_next: bool) !u32 {
        if (self.poisoned) return error.ModelPoisoned;
        if (self.dev.quarantined) return error.DeviceQuarantined;
        const mtp = self.mtp orelse return error.MtpNotLoaded;
        if (self.mtp_pending_mode != .s2 or pos0 != self.mtp_pending_pos0 or self.gdn_state_buf_idx != self.mtp_pending_bank) {
            self.poisoned = true;
            return error.MtpVerifyNotPending;
        }
        if (bonus_tok >= VOCAB) return error.InvalidTokenId;
        if (pos0 >= self.max_ctx) return error.ContextFull;

        errdefer self.poisoned = true;
        self.mtp_verify_pending = false;
        self.mtp_pending_mode = .none;
        self.mtp_redraft_ready = false;
        self.logits_valid = false;
        self.valid_logit_slots = 0;
        self.ple_prev_toks = .{ self.ple_tok_hist[1], self.ple_tok_hist[2] };
        self.stageMtpSingle(bonus_tok, pos0);
        self.live_kv_blocks.truncateTo(pos0 + 1);
        self.live_mtp_blocks.truncateTo(pos0);

        const g = try self.ensureRollbackGraph(mtp, self.gdn_state_buf_idx, splitBucket(pos0), draft_next);
        try g.submitAndWait(self.dev, STEP_TIMEOUT_NS);

        self.pos = pos0 + 1;
        self.mtp_pos = pos0 + 1;
        self.mtp_ready = false;
        self.mtp_expect_tok = bonus_tok;
        return if (draft_next) try self.readMtpDraftTok() else 0;
    }

    pub fn mtpRedraftSlot1(self: *Qwen4Xe, mtp_pos_target: u32, sampled_tok1: u32) !u32 {
        if (self.poisoned) return error.ModelPoisoned;
        if (self.dev.quarantined) return error.DeviceQuarantined;
        if (self.mtp_pending_mode != .none) return error.MtpVerifyPending;
        const mtp = self.mtp orelse return error.MtpNotLoaded;
        if (!self.mtp_redraft_ready or self.mtp_pos == 0 or mtp_pos_target != self.mtp_pos - 1) return error.MtpStateDesync;
        if (sampled_tok1 >= VOCAB) return error.InvalidTokenId;
        if (mtp_pos_target >= self.max_ctx) return error.ContextFull;

        self.mtp_redraft_ready = false;
        self.valid_logit_slots = 0;
        errdefer self.poisoned = true;
        self.stageMtpSingle(sampled_tok1, mtp_pos_target);
        self.live_mtp_blocks.truncateTo(mtp_pos_target);

        const bk = splitBucket(mtp_pos_target);
        const g = try self.ensureMtpSingleGraph(&self.mtp_redraft_graphs[bk], mtp, self.dAddr(self.sl.mtp_hidden_in) + @as(u64, HC_DIM) * 2, bk);
        try g.submitAndWait(self.dev, STEP_TIMEOUT_NS);
        self.mtp_expect_tok = sampled_tok1;
        return try self.readMtpDraftTok();
    }

    pub fn lastMaxLogit(self: *Qwen4Xe) f32 {
        const io_base = self.io_buf.hostSlice().?.ptr;
        clflushRange(io_base + @as(usize, @intCast(self.io_layout.out_val)), 64);
        return @as(*const f32, @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.out_val))))).*;
    }

    pub fn buildDistForSlot(
        self: *Qwen4Xe,
        slot: usize,
        cfg: sampler.SampleConfig,
        seen_counts: ?*const std.AutoHashMapUnmanaged(u32, u32),
    ) !sampler.FilteredDist {
        if (slot >= self.valid_logit_slots) return error.InvalidLogitSlot;
        if (self.isDeviceFaulted()) return error.DeviceFaulted;
        const io_base = self.io_buf.hostSlice().?.ptr;
        const sc_base = self.scratch_buf.hostSlice().?.ptr;

        if (self.cand_delta > 0.0 and !cfg.hasPenalties() and cfg.top_k >= 1 and cfg.top_k <= sampler.FilteredDist.MAX_CANDS) {
            clflushRange(sc_base + @as(usize, @intCast(self.sl.cand_cnt)), 64);
            const cnt = @as([*]const u32, @ptrCast(@alignCast(sc_base + @as(usize, @intCast(self.sl.cand_cnt)))))[slot];
            const min_p_exact = cfg.min_p > 0.0 and cfg.min_p < 1.0 and cfg.top_p >= 1.0 and self.cand_delta >= -@log(cfg.min_p) * cfg.temperature;
            if (cnt >= 1 and cnt <= MAX_CANDS and (self.cand_delta >= 11.5 * cfg.temperature or min_p_exact or cnt >= cfg.top_k)) {
                const off = slot * MAX_CANDS;
                clflushRange(io_base + @as(usize, @intCast(self.io_layout.cand_ids)) + off * 4, cnt * 4);
                clflushRange(io_base + @as(usize, @intCast(self.io_layout.cand_vals)) + off * 4, cnt * 4);
                const c_ids: [*]const u32 = @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.cand_ids))));
                const c_vals: [*]const f32 = @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.cand_vals))));
                return sampler.buildFilteredDistFromCands(c_ids[off .. off + cnt], c_vals[off .. off + cnt], cfg);
            }
        }
        const logits_off: usize = @as(usize, @intCast(self.sl.logits_bf16)) + slot * @as(usize, VOCAB) * 2;
        clflushRange(sc_base + logits_off, @as(usize, VOCAB) * 2);
        const logits: [*]const u16 = @ptrCast(@alignCast(sc_base + logits_off));
        return sampler.buildFilteredDist(logits[0..VOCAB], cfg, seen_counts);
    }

    fn flushSnapshotBuffers(self: *const Qwen4Xe) void {
        const sc = self.scratch_buf.hostSlice().?;
        clflushRange(sc.ptr + @as(usize, @intCast(self.sl.ple_conv_state)), 9 * HC_DIM * 2);
        clflushRange(sc.ptr + @as(usize, @intCast(self.sl.gdn_sync)), 1024);
        clflushRange(sc.ptr + @as(usize, @intCast(self.sl.mtp_prev_tail)), HC_DIM * 2);
        clflushRange(self.gdn_cache_buf.hostSlice().?.ptr, @intCast(self.gdn_cache_buf.size));
        clflushRange(self.attn_kv_buf.hostSlice().?.ptr, @intCast(self.attn_kv_buf.size));
        if (self.mtp_kv_buf) |mb| clflushRange(mb.hostSlice().?.ptr, @intCast(mb.size));
    }

    pub fn captureAgxPrefixSnapshot(self: *Qwen4Xe, allocator: std.mem.Allocator, prefix_tokens: []const u32, observe_mtp: bool) !AgxQwen4PrefixSnapshot {
        // 1-Way Coherent (PAT 1): invalidate clean CPU cache lines before reading GPU-written KV/GDN state!
        self.flushSnapshotBuffers();
        return q4_snap.capture(self, allocator, prefix_tokens, observe_mtp);
    }

    pub fn restoreAgxPrefixSnapshot(self: *Qwen4Xe, snap: *const AgxQwen4PrefixSnapshot) !void {
        try q4_snap.restore(self, snap);
        self.mtp_pending_mode = .none;
        self.mtp_expect_tok = null;
        self.valid_logit_slots = 0;
        // Write back & evict CPU-dirty restored lines so GPU reads fresh state and future GPU writes aren't clobbered!
        self.flushSnapshotBuffers();
        capabilities.cpuStoreFence();
    }
};

// ---------------------------------------------------------------------------
// Offline Wyhash dispatch-stream digest lock unit test
// ---------------------------------------------------------------------------

test "Qwen4Xe offline Wyhash dispatch-stream digest lock (S=1, S=2 MTP, S=64 XMX prefill)" {
    const alloc = std.testing.allocator;
    const xebin = @import("../hal/intel/xebin.zig");
    const parsed = try xebin.ParsedXebin.parse(q4_abi.QWEN4_XE3_XEBIN);
    const fake_mod = replay.XeKernelModule{ .parsed = parsed, .base_ksp = 0x1000 };
    const kernels = try q4_abi.Q4XeKernels.bind(&fake_mod);

    var fake: Qwen4Xe = undefined;
    fake.allocator = alloc;
    fake.kernels = kernels;
    fake.sl = ScratchLayout.build();
    fake.io_layout = IoLayout.build();
    fake.scratch_buf = .{ .gpu_va = 0x4_1000_0000, .size = fake.sl.total_bytes };
    fake.io_buf = .{ .gpu_va = 0x4_2000_0000, .size = fake.io_layout.total_bytes };
    fake.gdn_cache_buf = .{ .gpu_va = 0x4_3000_0000, .size = 256 * 1024 * 1024 };
    fake.attn_kv_buf = .{ .gpu_va = 0x4_4000_0000, .size = 256 * 1024 * 1024 };
    fake.mtp_kv_buf = .{ .gpu_va = 0x4_5000_0000, .size = 16 * 1024 * 1024 };
    fake.mtp_kv_cache = .{ .k_off = 0, .v_off = 0x100000, .ks_off = 0x200000, .vs_off = 0x210000 };
    fake.max_ctx = 4096;
    fake.embed_tokens = .{ .w = 0x4_6000_0000, .s = 0x4_6100_0000, .b = 0x4_6200_0000, .group_size = 64 };
    fake.lm_head = .{ .w = 0x4_6300_0000, .s = 0x4_6400_0000, .b = 0x4_6500_0000, .group_size = 64 };
    fake.final_mixer = .{ .hc_norm = 0x4_6600_0000, .down = .{ .w = 0x4_6601_0000, .s = 0x4_6602_0000, .b = 0x4_6603_0000 }, .up = .{ .w = 0x4_6604_0000, .s = 0x4_6605_0000, .b = 0x4_6606_0000 } };
    fake.ple = .{ .key_proj = .{ .w = 0x4_6700_0000, .s = 0x4_6701_0000, .b = 0x4_6702_0000 }, .value_proj = .{ .w = 0x4_6703_0000, .s = 0x4_6704_0000, .b = 0x4_6705_0000 }, .norm_key = 0x4_6706_0000, .norm_query = 0x4_6707_0000, .norm_conv = 0x4_6708_0000, .conv1d_w = 0x4_6709_0000 };

    for (0..NUM_GDN_LAYERS) |gi| {
        const base: u64 = @as(u64, gi) * 0x40_0000;
        fake.gdn_caches[gi] = .{ .conv_off = base, .hist_off = base + 0x10000, .state0_off = base + 0x20000, .state1_off = base + 0x220000, .spec_qkv_off = base + 0x380000, .spec_a_off = base + 0x390000, .spec_b_off = base + 0x3A0000 };
    }
    for (0..NUM_ATTN_LAYERS) |ai| {
        const base: u64 = @as(u64, ai) * 0x40_0000;
        fake.attn_caches[ai] = .{ .k_off = base, .v_off = base + 0x100000, .ks_off = base + 0x200000, .vs_off = base + 0x210000 };
    }
    var gdn_i: usize = 0;
    var attn_i: usize = 0;
    for (0..NUM_LAYERS) |l| {
        const is_fa = ((l + 1) % 4 == 0);
        const lb: u64 = 0x4_7000_0000 + @as(u64, l) * 0x100_0000;
        fake.layers[l] = .{
            .orig_idx = l,
            .is_full_attn = is_fa,
            .has_ple = (l == 1),
            .gdn_slot = gdn_i,
            .attn_slot = attn_i,
            .attn_hc = .{ .hc_norm = lb + 0x1000, .down = .{ .w = lb + 0x2000, .s = lb + 0x3000, .b = lb + 0x4000 }, .up = .{ .w = lb + 0x5000, .s = lb + 0x6000, .b = lb + 0x7000 }, .inject = .{ .w = lb + 0x8000, .s = lb + 0x9000, .b = lb + 0xA000 } },
            .mlp_hc = .{ .hc_norm = lb + 0x11000, .down = .{ .w = lb + 0x12000, .s = lb + 0x13000, .b = lb + 0x14000 }, .up = .{ .w = lb + 0x15000, .s = lb + 0x16000, .b = lb + 0x17000 }, .inject = .{ .w = lb + 0x18000, .s = lb + 0x19000, .b = lb + 0x1A000 } },
            .in_proj_qkv = .{ .w = lb + 0x20000, .s = lb + 0x21000, .b = lb + 0x22000 },
            .in_proj_z = .{ .w = lb + 0x23000, .s = lb + 0x24000, .b = lb + 0x25000 },
            .in_proj_a = .{ .w = lb + 0x26000, .s = lb + 0x27000, .b = lb + 0x28000 },
            .in_proj_b = .{ .w = lb + 0x29000, .s = lb + 0x2A000, .b = lb + 0x2B000 },
            .out_proj_gdn = .{ .w = lb + 0x2C000, .s = lb + 0x2D000, .b = lb + 0x2E000 },
            .gdn_conv_w = lb + 0x2F000,
            .gdn_A_log = lb + 0x30000,
            .gdn_dt_bias = lb + 0x31000,
            .gdn_norm_w = lb + 0x32000,
            .q_proj = .{ .w = lb + 0x33000, .s = lb + 0x34000, .b = lb + 0x35000 },
            .k_proj = .{ .w = lb + 0x36000, .s = lb + 0x37000, .b = lb + 0x38000 },
            .v_proj = .{ .w = lb + 0x39000, .s = lb + 0x3A000, .b = lb + 0x3B000 },
            .o_proj = .{ .w = lb + 0x3C000, .s = lb + 0x3D000, .b = lb + 0x3E000 },
            .q_norm = lb + 0x3F000,
            .k_norm = lb + 0x40000,
            .router_w = lb + 0x41000,
            .exp_gate = .{ .w = lb + 0x42000, .s = lb + 0x43000, .b = lb + 0x44000 },
            .exp_up = .{ .w = lb + 0x45000, .s = lb + 0x46000, .b = lb + 0x47000 },
            .exp_down = .{ .w = lb + 0x48000, .s = lb + 0x49000, .b = lb + 0x4A000 },
            .sh_gate = .{ .w = lb + 0x4B000, .s = lb + 0x4C000, .b = lb + 0x4D000, .group_size = 128 },
            .sh_up = .{ .w = lb + 0x4E000, .s = lb + 0x4F000, .b = lb + 0x50000, .group_size = 128 },
            .sh_down = .{ .w = lb + 0x51000, .s = lb + 0x52000, .b = lb + 0x53000 },
            .sh_expert_gate = .{ .w = lb + 0x54000, .s = lb + 0x55000, .b = lb + 0x56000 },
        };
        if (is_fa) attn_i += 1 else gdn_i += 1;
    }
    fake.mtp = .{
        .pre_fc_norm_embedding = 0x4_9900_0000,
        .pre_fc_norm_hidden = 0x4_9901_0000,
        .fc_embedding = .{ .w = 0x4_9902_0000, .s = 0x4_9903_0000, .b = 0x4_9904_0000 },
        .fc_hidden = .{ .w = 0x4_9905_0000, .s = 0x4_9906_0000, .b = 0x4_9907_0000 },
        .layer = fake.layers[3],
        .final_mixer = fake.final_mixer,
    };

    const Case = struct { S: u32, spec: q4_graphs.ForwardSpecMode, dyn: bool };
    const cases = [_]Case{
        .{ .S = 1, .spec = .none, .dyn = true },
        .{ .S = 2, .spec = .s2_mtp, .dyn = true },
        .{ .S = 4, .spec = .s4_verify, .dyn = true },
        .{ .S = 64, .spec = .none, .dyn = false },
    };
    var digests: [cases.len]u64 = undefined;
    for (cases, 0..) |c, ci| {
        var g1 = replay.XeReplayGraph.init(alloc);
        defer g1.dispatches.deinit(alloc);
        defer g1.push_staging.deinit(alloc);
        try fake.recordForwardFull(&g1, c.S, 0, 0, 0, true, c.spec, c.dyn);

        var g2 = replay.XeReplayGraph.init(alloc);
        defer g2.dispatches.deinit(alloc);
        defer g2.push_staging.deinit(alloc);
        try fake.recordForwardFull(&g2, c.S, 0, 0, 0, true, c.spec, c.dyn);

        try std.testing.expect(g1.numDispatches() >= 700);
        try std.testing.expectEqual(g1.numDispatches(), g2.numDispatches());

        var h1 = std.hash.Wyhash.init(0x5441_4B4F_5845_3300);
        for (g1.dispatches.items) |d| {
            h1.update(std.mem.asBytes(&d.kernel.ksp));
            h1.update(std.mem.asBytes(&d.grid));
            h1.update(std.mem.asBytes(&d.push_off));
            h1.update(std.mem.asBytes(&d.push_len));
            h1.update(&[_]u8{@intFromEnum(d.barrier_after)});
        }
        h1.update(g1.push_staging.items);

        var h2 = std.hash.Wyhash.init(0x5441_4B4F_5845_3300);
        for (g2.dispatches.items) |d| {
            h2.update(std.mem.asBytes(&d.kernel.ksp));
            h2.update(std.mem.asBytes(&d.grid));
            h2.update(std.mem.asBytes(&d.push_off));
            h2.update(std.mem.asBytes(&d.push_len));
            h2.update(&[_]u8{@intFromEnum(d.barrier_after)});
        }
        h2.update(g2.push_staging.items);

        digests[ci] = h1.final();
        try std.testing.expectEqual(digests[ci], h2.final());
    }
    try std.testing.expect(digests[0] != digests[1]);
    try std.testing.expect(digests[1] != digests[2]);
    try std.testing.expect(digests[2] != digests[3]);

    // Lock all 12 S=4 commit graphs (`accepted_k in 1..4` x `{finish, observe, draft1}`):
    // partial accept (k=1..3) emits 1 PLE + 30x2 GDN rollback dispatches; full accept (k=4) skips all 61!
    const actions = [_]S4NextAction{ .finish, .observe, .draft1 };
    for (actions) |act| {
        var counts: [4]usize = undefined;
        for (1..5) |k_u| {
            const k: u32 = @intCast(k_u);
            var gc = replay.XeReplayGraph.init(alloc);
            defer gc.dispatches.deinit(alloc);
            defer gc.push_staging.deinit(alloc);
            try fake.recordS4CommitGraph(&gc, fake.mtp.?, 0, k, act, 0);
            counts[k_u - 1] = gc.numDispatches();
            try std.testing.expect(gc.numDispatches() >= 1);
        }
        // k=4 fast-flip has strictly 61 fewer rollback dispatches than k=3!
        if (act == .finish) {
            try std.testing.expectEqual(@as(usize, 62), counts[0]); // 1 tail + 1 PLE + 60 GDN, 0 MTP
            try std.testing.expect(counts[1] > counts[0]); // obs_cnt=1 adds MTP observe
            try std.testing.expect(counts[3] < counts[2]); // k=4 skips 61 rollback dispatches
        } else {
            try std.testing.expect(counts[3] < counts[2]); // k=4 skips 61 rollback dispatches
        }
    }

    // Also lock the zero-CPU-touch PAT 5 NPU-split S=512 prefill path (`recordLayerPreRoutedNpu` + `recordRoutedMoeGemmOnly`).
    var gn1 = replay.XeReplayGraph.init(alloc);
    defer gn1.dispatches.deinit(alloc);
    defer gn1.push_staging.deinit(alloc);
    try fake.recordLayerPreRoutedNpu(&gn1, fake.layers[0], fake.dAddr(fake.sl.hyper), 512, 0, 0, 0, 0x4_9000_0000, 0x4_9100_0000, null);
    try fake.recordRoutedMoeGemmOnly(&gn1, fake.layers[0], fake.dAddr(fake.sl.top8_idx), 512);
    try std.testing.expect(gn1.numDispatches() >= 10);

    // Bit-exact S=1/S=2/S=4 invariants inside buckets + edge detection:
    // (a) Bucket-edge predicate flags every split-KV boundary and stays false inside buckets.
    for ([_]u32{ 255, 1023, 4095, 8191, 16383, 32767, 65535 }) |p| {
        try std.testing.expect(Qwen4Xe.crossesSplitBucket(p, 2));
    }
    for ([_]u32{ 253, 254, 255, 1021, 4093, 32765 }) |p| {
        try std.testing.expect(Qwen4Xe.crossesSplitBucket(p, 4));
    }
    for ([_]u32{ 0, 256, 1024, 32768, 65536 }) |p| {
        try std.testing.expect(!Qwen4Xe.crossesSplitBucket(p, 2));
        try std.testing.expect(!Qwen4Xe.crossesSplitBucket(p, 4));
    }

    // (b) S=4 HC mix uses SIMD16 hc_norm_down_xmx16 + hc_up_s2_xmx16 (zero SIMD32 hc_fuse/qmm8 drift).
    var ghc = replay.XeReplayGraph.init(alloc);
    defer ghc.dispatches.deinit(alloc);
    defer ghc.push_staging.deinit(alloc);
    try fake.recordHcMix(&ghc, fake.layers[0].attn_hc, fake.dAddr(fake.sl.hyper), 4);
    try std.testing.expectEqual(@as(usize, 2), ghc.numDispatches());
    try std.testing.expectEqual(kernels.hc_norm_down_xmx16.raw.ksp, ghc.dispatches.items[0].kernel.ksp);
    try std.testing.expectEqual([3]u32{ 33, 4, 1 }, ghc.dispatches.items[0].grid);
    try std.testing.expectEqual(kernels.hc_up_s2_xmx16.raw.ksp, ghc.dispatches.items[1].kernel.ksp);
    try std.testing.expectEqual([3]u32{ DIM / 8, 2, 1 }, ghc.dispatches.items[1].grid);

    // (c) S<=4 with pos_addr=0 uses exact attn_sdpa_q8; S>=5 plain prefill uses attn_flash_xmx.
    var g_s4_int = replay.XeReplayGraph.init(alloc);
    defer g_s4_int.dispatches.deinit(alloc);
    defer g_s4_int.push_staging.deinit(alloc);
    try fake.recordAttnSdpaOrFlash(&g_s4_int, fake.attn_kv_buf.gpu_va, fake.attn_caches[0], fake.dAddr(fake.sl.attn_q), fake.dAddr(fake.sl.attn_qg), fake.dAddr(fake.sl.attn_out), 100, 4, 0, 0);
    try std.testing.expectEqual(@as(usize, 1), g_s4_int.numDispatches());
    try std.testing.expectEqual(kernels.attn_sdpa_q8.raw.ksp, g_s4_int.dispatches.items[0].kernel.ksp);

    var g_s5_pre = replay.XeReplayGraph.init(alloc);
    defer g_s5_pre.dispatches.deinit(alloc);
    defer g_s5_pre.push_staging.deinit(alloc);
    try fake.recordAttnSdpaOrFlash(&g_s5_pre, fake.attn_kv_buf.gpu_va, fake.attn_caches[0], fake.dAddr(fake.sl.attn_q), fake.dAddr(fake.sl.attn_qg), fake.dAddr(fake.sl.attn_out), 1024, 5, 2, 0);
    try std.testing.expectEqual(@as(usize, 1), g_s5_pre.numDispatches());
    try std.testing.expectEqual(kernels.attn_flash_xmx.raw.ksp, g_s5_pre.dispatches.items[0].kernel.ksp);

    // (d) Interior S=4 graphs at 32K (bk=6 -> 96 splits) and 64K (bk=7 -> 128 splits) use dynamic pos
    //     and full S=1 split counts (old 128-slot cap would drop S=2 to 64 and S=4 to 32).
    for ([_]struct { bk: usize, splits: u32 }{
        .{ .bk = 6, .splits = 96 },
        .{ .bk = 7, .splits = 128 },
    }) |tc| {
        var g_v4_hi = replay.XeReplayGraph.init(alloc);
        defer g_v4_hi.dispatches.deinit(alloc);
        defer g_v4_hi.push_staging.deinit(alloc);
        try fake.recordForwardFull(&g_v4_hi, 4, 0, tc.bk, 0, true, .s4_verify, true);
        var layer_sdpa: usize = 0;
        for (g_v4_hi.dispatches.items) |d| {
            if (d.kernel.ksp != kernels.attn_sdpa_q8.raw.ksp) continue;
            const sa: *const q4_glsl.AttnSdpaQ8Args = @ptrCast(@alignCast(g_v4_hi.push_staging.items[d.push_off..].ptr));
            try std.testing.expectEqual(fake.ioAddr(fake.io_layout.step_ctrl), sa.pos_addr);
            try std.testing.expectEqual(@as(u32, 4), sa.s_total);
            try std.testing.expectEqual(tc.splits, sa.num_splits);
            try std.testing.expectEqual(@as(u32, if ((layer_sdpa & 1) == 0) 1 else 2), sa.phase);
            try std.testing.expectEqual(replay.BarrierKind.compute, d.barrier_after);
            layer_sdpa += 1;
        }
        try std.testing.expectEqual(@as(usize, NUM_ATTN_LAYERS * 2), layer_sdpa);
    }

    // (e) k=4 S=4 MTP commit (`S*HC_COUNT == 16`) uses exact scalar `qmm_affine8` for `fc_hidden` (never BF16 XMX).
    {
        var gc4 = replay.XeReplayGraph.init(alloc);
        defer gc4.dispatches.deinit(alloc);
        defer gc4.push_staging.deinit(alloc);
        try fake.recordS4CommitGraph(&gc4, fake.mtp.?, 0, 4, .draft1, 0);
        var found_fc_hidden = false;
        for (gc4.dispatches.items) |d| {
            if (d.push_len < @sizeOf(q4_glsl.QmmAffine8Args)) continue;
            const qa: *const q4_glsl.QmmAffine8Args = @ptrCast(@alignCast(gc4.push_staging.items[d.push_off..].ptr));
            if (qa.w_addr == fake.mtp.?.fc_hidden.w) {
                try std.testing.expectEqual(kernels.qmm_affine8.raw.ksp, d.kernel.ksp);
                try std.testing.expectEqual([3]u32{ (DIM + 3) / 4, 4 * HC_COUNT, 1 }, d.grid);
                try std.testing.expectEqual(@as(u32, 4 * HC_COUNT), qa.S);
                found_fc_hidden = true;
            }
        }
        try std.testing.expect(found_fc_hidden);
    }

    // (f) S=2 speculative MTP tail builds [tok_ids[1], out_tok[1]] via mtp_prep mode=3 into sl.mtp_tok_ids
    //     and feeds sl.mtp_tok_ids (not io.out_tok) to recordMtpStep's embed_affine8.
    var g_s2_tail = replay.XeReplayGraph.init(alloc);
    defer g_s2_tail.dispatches.deinit(alloc);
    defer g_s2_tail.push_staging.deinit(alloc);
    try fake.recordForwardTail(&g_s2_tail, 2, 0, 0, true, .s2_mtp, true);
    var found_seed_prep = false;
    var found_mtp_embed = false;
    for (g_s2_tail.dispatches.items) |d| {
        if (d.kernel.ksp == kernels.mtp_prep.raw.ksp and d.push_len >= @sizeOf(q4_glsl.MtpPrepArgs)) {
            const pa: *const q4_glsl.MtpPrepArgs = @ptrCast(@alignCast(g_s2_tail.push_staging.items[d.push_off..].ptr));
            if (pa.mode == 3) {
                try std.testing.expectEqual(fake.ioAddr(fake.io_layout.tok_ids), pa.a_addr);
                try std.testing.expectEqual(fake.ioAddr(fake.io_layout.out_tok), pa.b_addr);
                try std.testing.expectEqual(fake.dAddr(fake.sl.mtp_tok_ids), pa.c_addr);
                try std.testing.expectEqual(@as(u32, 2), pa.dim);
                found_seed_prep = true;
            }
        }
        if (d.kernel.ksp == kernels.embed_affine8.raw.ksp and d.push_len >= @sizeOf(q4_glsl.EmbedAffine8Args)) {
            const ea: *const q4_glsl.EmbedAffine8Args = @ptrCast(@alignCast(g_s2_tail.push_staging.items[d.push_off..].ptr));
            try std.testing.expectEqual(fake.dAddr(fake.sl.mtp_tok_ids), ea.tok_ids_addr);
            found_mtp_embed = true;
        }
    }
    try std.testing.expect(found_seed_prep and found_mtp_embed);

    // (g) Backend guards: stepVerifyAndDraft and stepVerifyS4 must refuse every split-KV bucket edge.
    // Using anchor=VOCAB ensures removing either guard returns InvalidTokenId cleanly.
    var dummy_xe_dev: xe_dev.XeDevice = undefined;
    dummy_xe_dev.quarantined = false;
    fake.dev = &dummy_xe_dev;
    fake.max_ctx = 131072;
    fake.poisoned = false;
    fake.s4_uma_disabled = false;
    fake.mtp_ready = false;
    fake.mtp_pending_mode = .none;
    fake.mtp_expect_tok = VOCAB;
    for ([_]u32{ 255, 1023, 4095, 8191, 16383, 32767, 65535 }) |p| {
        fake.pos = p;
        fake.mtp_pos = p;
        try std.testing.expectError(error.SplitBucketEdgeUnsupported, fake.stepVerifyAndDraft(VOCAB, VOCAB));
    }
    for ([_]u32{ 253, 254, 255, 1021, 1022, 1023, 65533, 65534, 65535 }) |p| {
        fake.pos = p;
        fake.mtp_pos = p;
        try std.testing.expectError(error.SplitBucketEdgeUnsupported, fake.stepVerifyS4(VOCAB, .{ VOCAB, VOCAB, VOCAB }));
    }
}
