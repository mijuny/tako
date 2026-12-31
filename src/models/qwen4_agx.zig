//! Pure-Zig Bare-Metal Apple AGX (G13X / Asahi Linux) Qwen4-35B-A3B Inference Engine.
//!
//! 100% zero-libc, zero-Vulkan, zero-libdrm, single-submit `AgxReplayGraph` architecture:
//!   - 40 layers (30 GDN + 10 Full-Attention) + Layer-1 mmap'd PLE + native S=2 MTP drafting
//!   - All weights resident in UMA slab BOs (~27.7 GiB total; PLE shards stay mmap'd on host)
//!   - Per-head Q8_0 KV cache (up to 128K context) + self-contained `AgxQwen4PrefixSnapshot`
//!   - Optional resident-BO Dual-ANE (`accel0`+`accel1`) overlapped `S=512` prefill rig

const std = @import("std");
const agx_dev = @import("../hal/apple/agx_device.zig");
const replay = @import("../hal/apple/replay.zig");
const q4_abi = @import("../kernels/apple/qwen4_abi.zig");
const capabilities = @import("../hal/capabilities.zig");
const sampler = @import("../sampler.zig");
const q4c = @import("qwen4_common.zig");
const q4_ane = @import("agx/qwen4_ane_prefill.zig");
const q4_w = @import("agx/qwen4_weights.zig");
const q4_sw = @import("paged_kv/qwen4_weights.zig");
const q4_snap = @import("paged_kv/qwen4_snapshot.zig");
const q4_ane_graph = @import("agx/qwen4_ane.zig");
const q4_prof = @import("agx/qwen4_profile.zig");
const q4_graphs = @import("agx/qwen4_graphs.zig");

// Re-export geometry & data types for server.zig / agx_cli.zig compatibility
pub const DIM = q4_sw.DIM;
pub const HC_COUNT = q4_sw.HC_COUNT;
pub const HC_DIM = q4_sw.HC_DIM;
pub const HC_LOWRANK = q4_sw.HC_LOWRANK;
pub const NUM_LAYERS = q4_sw.NUM_LAYERS;
pub const NUM_GDN_LAYERS = q4_sw.NUM_GDN_LAYERS;
pub const NUM_ATTN_LAYERS = q4_sw.NUM_ATTN_LAYERS;
pub const GDN_NV = q4_sw.GDN_NV;
pub const GDN_DK = q4_sw.GDN_DK;
pub const GDN_DV = q4_sw.GDN_DV;
pub const GDN_VAL_DIM = q4_sw.GDN_VAL_DIM;
pub const GDN_CONV_DIM = q4_sw.GDN_CONV_DIM;
pub const ATTN_NH = q4_sw.ATTN_NH;
pub const ATTN_NKV = q4_sw.ATTN_NKV;
pub const ATTN_HD = q4_sw.ATTN_HD;
pub const ATTN_Q_DIM = q4_sw.ATTN_Q_DIM;
pub const ATTN_QG_DIM = q4_sw.ATTN_QG_DIM;
pub const ATTN_KV_DIM = q4_sw.ATTN_KV_DIM;
pub const NUM_EXPERTS = q4_sw.NUM_EXPERTS;
pub const TOP_K = q4_sw.TOP_K;
pub const MOE_INTER = q4_sw.MOE_INTER;
pub const SHARED_INTER = q4_sw.SHARED_INTER;
pub const VOCAB = q4_sw.VOCAB;
pub const EOS_TOKEN_ID = q4_sw.EOS_TOKEN_ID;
pub const RMS_EPS = q4_sw.RMS_EPS;
pub const MAX_SPLIT_SLOTS = q4_sw.MAX_SPLIT_SLOTS;
pub const ATTN_K_SUPER = q4_sw.ATTN_K_SUPER;
pub const MAX_BATCH = q4_sw.MAX_BATCH;
pub const MAX_MOE_TILES = q4_sw.MAX_MOE_TILES;
pub const MAX_CANDS = q4_sw.MAX_CANDS;
pub const MAX_SUPPORTED_CTX = q4_sw.MAX_SUPPORTED_CTX;

pub const StepResult = q4c.StepResult;
pub const VerifyDraftResult = q4c.VerifyDraftResult;
pub const QuantLinear = q4_sw.QuantLinear;
pub const AgxQ4WeightStore = q4_w.AgxQ4WeightStore;
pub const AgxQwen4PrefixSnapshot = q4_snap.AgxQwen4PrefixSnapshot;

const HcWeights = q4_sw.HcWeights;
const PleWeights = q4_sw.PleWeights;
const LayerWeights = q4_sw.LayerWeights;
const MtpWeights = q4_sw.MtpWeights;
const PleMmapTable = q4c.PleMmapTable;

const STEP_TIMEOUT_NS: u64 = 120 * std.time.ns_per_s;
const PREFILL_TIMEOUT_NS: u64 = 180 * std.time.ns_per_s;
const SPLIT_BUCKETS: usize = 8;

pub const InitOptions = struct {
    max_ctx: u32 = 16384,
    load_mtp: bool = true,
    enable_ane_prefill: bool = false,
};

pub const GdnCacheEntry = struct {
    conv_off: u64,
    hist_off: u64,
    state0_off: u64,
    state1_off: u64,
    spec_qkv_off: u64,
    spec_a_off: u64,
    spec_b_off: u64,
};

pub const AttnCacheEntry = struct {
    k_off: u64,
    v_off: u64,
    ks_off: u64,
    vs_off: u64,
};

fn bump256(cur: *u64, sz: u64) u64 {
    const a = std.mem.alignForward(u64, cur.*, 256);
    cur.* = a + sz;
    return a;
}

pub const ScratchLayout = struct {
    hyper: u64 = 0,
    hc_normed: u64 = 0,
    hc_down: u64 = 0,
    hc_inject: u64 = 0,
    mixed: u64 = 0,
    block_out: u64 = 0,
    ple_emb: u64 = 0,
    ple_key: u64 = 0,
    ple_val: u64 = 0,
    ple_gated: u64 = 0,
    ple_conv_in: u64 = 0,
    ple_conv_state: u64 = 0,
    ple_conv_hist: u64 = 0,
    gdn_qkv: u64 = 0,
    gdn_qkv_silu: u64 = 0,
    gdn_z: u64 = 0,
    gdn_a: u64 = 0,
    gdn_b: u64 = 0,
    gdn_y: u64 = 0,
    gdn_norm_out: u64 = 0,
    gdn_sync: u64 = 0,
    gdn_wy: u64 = 0,
    attn_qg: u64 = 0,
    attn_q: u64 = 0,
    attn_k: u64 = 0,
    attn_v: u64 = 0,
    attn_out: u64 = 0,
    attn_split: u64 = 0,
    attn_scores: u64 = 0,
    attn_p: u64 = 0,
    attn_o_acc: u64 = 0,
    attn_ml: u64 = 0,
    attn_alpha: u64 = 0,
    router_logits: u64 = 0,
    top8_idx: u64 = 0,
    top8_w: u64 = 0,
    sh_mid: u64 = 0,
    sh_out: u64 = 0,
    sh_egate: u64 = 0,
    moe_mid: u64 = 0,
    moe_down_tmp: u64 = 0,
    tile_expert: u64 = 0,
    tile_count: u64 = 0,
    tile_sk: u64 = 0,
    num_tiles: u64 = 0,
    logits_bf16: u64 = 0,
    mtp_logits_bf16: u64 = 0,
    argmax_part_val: u64 = 0,
    argmax_part_idx: u64 = 0,
    cand_cnt: u64 = 0,
    mtp_hidden_in: u64 = 0,
    mtp_prev_tail: u64 = 0,
    mtp_tok_ids: u64 = 0,
    total_bytes: u64 = 0,

    fn build(B: u64) ScratchLayout {
        var l: ScratchLayout = .{};
        var off: u64 = 0;
        l.hyper = bump256(&off, B * HC_DIM * 2);
        l.hc_normed = bump256(&off, B * HC_DIM * 2);
        l.hc_down = bump256(&off, B * HC_LOWRANK * 2);
        l.hc_inject = bump256(&off, B * HC_COUNT * 4);
        l.mixed = bump256(&off, B * DIM * 2);
        l.block_out = bump256(&off, B * DIM * 2);
        l.ple_emb = bump256(&off, B * DIM * 2);
        l.ple_key = bump256(&off, B * HC_DIM * 2);
        l.ple_val = bump256(&off, B * DIM * 2);
        l.ple_gated = bump256(&off, B * HC_DIM * 2);
        l.ple_conv_in = bump256(&off, B * HC_DIM * 2);
        l.ple_conv_state = bump256(&off, 9 * HC_DIM * 2);
        l.ple_conv_hist = bump256(&off, 11 * HC_DIM * 2);
        l.gdn_qkv = bump256(&off, B * GDN_CONV_DIM * 2);
        l.gdn_qkv_silu = bump256(&off, B * GDN_CONV_DIM * 2);
        l.gdn_z = bump256(&off, B * GDN_VAL_DIM * 2);
        l.gdn_a = bump256(&off, B * GDN_NV * 2);
        l.gdn_b = bump256(&off, B * GDN_NV * 2);
        l.gdn_y = bump256(&off, B * GDN_VAL_DIM * 2);
        l.gdn_norm_out = bump256(&off, B * GDN_VAL_DIM * 2);
        l.gdn_sync = bump256(&off, 1024 + 16 * 32 * 8 * 4);
        l.gdn_wy = bump256(&off, 10 * 1024 * 1024);
        l.attn_qg = bump256(&off, B * ATTN_QG_DIM * 2);
        l.attn_q = bump256(&off, B * ATTN_Q_DIM * 2);
        l.attn_k = bump256(&off, B * ATTN_KV_DIM * 2);
        l.attn_v = bump256(&off, B * ATTN_KV_DIM * 2);
        l.attn_out = bump256(&off, B * ATTN_Q_DIM * 2);
        l.attn_split = bump256(&off, 2 * ATTN_NH * MAX_SPLIT_SLOTS * 260 * 4);
        l.attn_scores = bump256(&off, ATTN_NKV * (B * 8) * ATTN_K_SUPER * 4);
        l.attn_p = bump256(&off, ATTN_NKV * (B * 8) * ATTN_K_SUPER * 2);
        l.attn_o_acc = bump256(&off, B * ATTN_NH * ATTN_HD * 4);
        l.attn_ml = bump256(&off, ATTN_NKV * (B * 8) * 2 * 4);
        l.attn_alpha = bump256(&off, ATTN_NKV * (B * 8) * 4);
        l.router_logits = bump256(&off, B * NUM_EXPERTS * 4);
        l.top8_idx = bump256(&off, B * TOP_K * 4);
        l.top8_w = bump256(&off, B * TOP_K * 4);
        l.sh_mid = bump256(&off, B * SHARED_INTER * 2);
        l.sh_out = bump256(&off, B * DIM * 2);
        l.sh_egate = bump256(&off, B * 2);
        l.moe_mid = bump256(&off, B * TOP_K * MOE_INTER * 2);
        l.moe_down_tmp = bump256(&off, B * TOP_K * DIM * 2);
        l.tile_expert = bump256(&off, MAX_MOE_TILES * 4);
        l.tile_count = bump256(&off, MAX_MOE_TILES * 4);
        l.tile_sk = bump256(&off, MAX_MOE_TILES * 16 * 4);
        l.num_tiles = bump256(&off, 16 * 4);
        l.logits_bf16 = bump256(&off, 2 * VOCAB * 2);
        l.mtp_logits_bf16 = bump256(&off, VOCAB * 2);
        l.argmax_part_val = bump256(&off, 2 * 64 * 4);
        l.argmax_part_idx = bump256(&off, 2 * 64 * 4);
        l.cand_cnt = bump256(&off, 4 * 4);
        l.mtp_hidden_in = bump256(&off, B * HC_DIM * 2);
        l.mtp_prev_tail = bump256(&off, HC_DIM * 2);
        l.mtp_tok_ids = bump256(&off, 16 * 4);
        l.total_bytes = std.mem.alignForward(u64, off, 16384);
        return l;
    }
};

pub const IoLayout = struct {
    tok_ids: u64 = 0,
    step_ctrl: u64 = 0, // [0]=pos, [16]=mtp_pos, [32]=mtp_pos+1, [48]=rb_pos
    out_tok: u64 = 0,
    out_val: u64 = 0,
    cand_ids: u64 = 0,
    cand_vals: u64 = 0,
    cand_delta: u64 = 0,
    mtp_draft_toks: u64 = 0,
    total_bytes: u64 = 0,

    fn build() IoLayout {
        var l: IoLayout = .{};
        var off: u64 = 0;
        l.tok_ids = bump256(&off, MAX_BATCH * 4);
        l.step_ctrl = bump256(&off, 64 * 4);
        l.out_tok = bump256(&off, 4 * 4);
        l.out_val = bump256(&off, 4 * 4);
        l.cand_ids = bump256(&off, 2 * MAX_CANDS * 4);
        l.cand_vals = bump256(&off, 2 * MAX_CANDS * 4);
        l.cand_delta = bump256(&off, 4 * 4);
        l.mtp_draft_toks = bump256(&off, 4 * 4);
        l.total_bytes = std.mem.alignForward(u64, off, 16384);
        return l;
    }
};

fn buildAttnCacheEntry(base: u64, kv_data_bytes: u64, kv_scale_bytes: u64) AttnCacheEntry {
    var o = base;
    return .{
        .k_off = bump256(&o, kv_data_bytes),
        .v_off = bump256(&o, kv_data_bytes),
        .ks_off = bump256(&o, kv_scale_bytes),
        .vs_off = bump256(&o, kv_scale_bytes),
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
    live_kv_blocks: q4_snap.KvLineage = .{},
    live_mtp_blocks: q4_snap.KvLineage = .{},

    s1_graphs: [2][SPLIT_BUCKETS]?replay.AgxReplayGraph = .{.{null} ** SPLIT_BUCKETS} ** 2,
    s2_mtp_graphs: [2][SPLIT_BUCKETS]?replay.AgxReplayGraph = .{.{null} ** SPLIT_BUCKETS} ** 2,
    rollback_graphs: [2][SPLIT_BUCKETS][2]?replay.AgxReplayGraph = .{.{.{ null, null }} ** SPLIT_BUCKETS} ** 2,
    mtp_init_graphs: [SPLIT_BUCKETS]?replay.AgxReplayGraph = .{null} ** SPLIT_BUCKETS,
    mtp_redraft_graphs: [SPLIT_BUCKETS]?replay.AgxReplayGraph = .{null} ** SPLIT_BUCKETS,
    scratch_graph: ?replay.AgxReplayGraph = null,

    ane_rig: ?*q4_ane.Qwen4AnePrefillRig = null,
    ane_chunks: u64 = 0,
    ane_chunk_graphs: [2]?*q4_ane_graph.AneChunkGraphs = .{ null, null },

    pub fn splitBucket(pos: u32) usize {
        return q4c.splitBucket8(pos);
    }

    pub fn bucketNumSplits(bk: usize, S: u32) u32 {
        if (S > 2) return 1;
        return q4c.bucketNumSplits8(bk, 1, 128);
    }

    pub fn init(allocator: std.mem.Allocator, dev: *agx_dev.AgxDevice, model_dir: []const u8, opts: InitOptions) !Qwen4Agx {
        if (opts.max_ctx == 0 or opts.max_ctx > MAX_SUPPORTED_CTX) return error.InvalidContextLength;

        var kmod = try replay.AgxKernelModule.load(allocator, dev, q4_abi.QWEN4_G13X_AGXBIN);
        errdefer kmod.deinit(dev);
        const kernels = try q4_abi.Q4AgxKernels.bind(&kmod);

        var wstore = try AgxQ4WeightStore.loadFromDir(allocator, dev, model_dir, opts.load_mtp);
        errdefer wstore.deinit(dev);
        var ple_table = try PleMmapTable.initFromStore(allocator, model_dir, &wstore, false);
        errdefer ple_table.deinit();

        const embed_tokens = try q4_sw.loadQuantChecked(&wstore, "language_model.model.embed_tokens", .{}, VOCAB, DIM, 8, 64);
        const lm_head = try q4_sw.loadQuantChecked(&wstore, "language_model.lm_head", .{}, VOCAB, DIM, 6, 64);
        const final_mixer = try q4_w.loadHcWeights(&wstore, "language_model.model.hyper_connection_mixer", .{}, false);
        const ple: PleWeights = .{
            .key_proj = try q4_sw.loadQuantChecked(&wstore, "language_model.model.layers.1.ple.key_proj", .{}, HC_DIM, DIM, 8, 0),
            .value_proj = try q4_sw.loadQuantChecked(&wstore, "language_model.model.layers.1.ple.value_proj", .{}, DIM, DIM, 8, 0),
            .norm_key = try q4_sw.loadNormChecked(&wstore, "language_model.model.layers.1.ple.norm_key.weight", .{}, HC_DIM),
            .norm_query = try q4_sw.loadNormChecked(&wstore, "language_model.model.layers.1.ple.norm_query.weight", .{}, HC_DIM),
            .norm_conv = try q4_sw.loadNormChecked(&wstore, "language_model.model.layers.1.ple.norm_conv.weight", .{}, HC_DIM),
            .conv1d_w = try q4_sw.loadConv1dChecked(&wstore, "language_model.model.layers.1.ple.conv1d.weight", .{}, HC_DIM, 4),
        };

        var layers: [NUM_LAYERS]LayerWeights = undefined;
        var gdn_i: usize = 0;
        var attn_i: usize = 0;
        var pbuf: [64]u8 = undefined;
        for (0..NUM_LAYERS) |l| {
            const is_fa = ((l + 1) % 4 == 0);
            const prefix = try std.fmt.bufPrint(&pbuf, "language_model.model.layers.{d}", .{l});
            layers[l] = try q4_w.loadLayerWeights(&wstore, prefix, l, is_fa, gdn_i, attn_i);
            if (is_fa) attn_i += 1 else gdn_i += 1;
        }

        var mtp: ?MtpWeights = null;
        if (opts.load_mtp) {
            var mlw = try q4_w.loadLayerWeights(&wstore, "mtp.layers.0", 99, true, 0, 0);
            mlw.has_ple = false;
            mtp = .{
                .pre_fc_norm_embedding = try q4_sw.loadNormChecked(&wstore, "mtp.pre_fc_norm_embedding.weight", .{}, DIM),
                .pre_fc_norm_hidden = try q4_sw.loadNormChecked(&wstore, "mtp.pre_fc_norm_hidden.weight", .{}, HC_DIM),
                .fc_embedding = try q4_sw.loadQuantChecked(&wstore, "mtp.fc_embedding", .{}, DIM, DIM, 8, 0),
                .fc_hidden = try q4_sw.loadQuantChecked(&wstore, "mtp.fc_hidden", .{}, DIM, DIM, 8, 0),
                .layer = mlw,
                .final_mixer = try q4_w.loadHcWeights(&wstore, "mtp.hyper_connection_mixer", .{}, false),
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

        var gdn_per_layer: u64 = 0;
        _ = bump256(&gdn_per_layer, 3 * GDN_CONV_DIM * 2);
        _ = bump256(&gdn_per_layer, 5 * GDN_CONV_DIM * 2);
        _ = bump256(&gdn_per_layer, @as(u64, GDN_NV) * GDN_DV * GDN_DK * 4);
        _ = bump256(&gdn_per_layer, @as(u64, GDN_NV) * GDN_DV * GDN_DK * 4);
        _ = bump256(&gdn_per_layer, 2 * GDN_CONV_DIM * 2);
        _ = bump256(&gdn_per_layer, 2 * GDN_NV * 2);
        _ = bump256(&gdn_per_layer, 2 * GDN_NV * 2);
        gdn_per_layer = std.mem.alignForward(u64, gdn_per_layer, 256);

        var gdn_cache_buf = try dev.allocBuffer(gdn_per_layer * NUM_GDN_LAYERS, false, true, true);
        errdefer dev.freeBuffer(&gdn_cache_buf);
        @memset(gdn_cache_buf.hostSlice().?, 0);

        var gdn_caches: [NUM_GDN_LAYERS]GdnCacheEntry = undefined;
        for (0..NUM_GDN_LAYERS) |gi| {
            var o: u64 = @as(u64, gi) * gdn_per_layer;
            gdn_caches[gi] = .{
                .conv_off = bump256(&o, 3 * GDN_CONV_DIM * 2),
                .hist_off = bump256(&o, 5 * GDN_CONV_DIM * 2),
                .state0_off = bump256(&o, @as(u64, GDN_NV) * GDN_DV * GDN_DK * 4),
                .state1_off = bump256(&o, @as(u64, GDN_NV) * GDN_DV * GDN_DK * 4),
                .spec_qkv_off = bump256(&o, 2 * GDN_CONV_DIM * 2),
                .spec_a_off = bump256(&o, 2 * GDN_NV * 2),
                .spec_b_off = bump256(&o, 2 * GDN_NV * 2),
            };
        }

        const kv_data_bytes: u64 = @as(u64, ATTN_NKV) * opts.max_ctx * ATTN_HD;
        const kv_scale_bytes: u64 = @as(u64, ATTN_NKV) * opts.max_ctx * 4;
        var kv_layer_stride: u64 = 0;
        _ = bump256(&kv_layer_stride, kv_data_bytes);
        _ = bump256(&kv_layer_stride, kv_data_bytes);
        _ = bump256(&kv_layer_stride, kv_scale_bytes);
        _ = bump256(&kv_layer_stride, kv_scale_bytes);
        kv_layer_stride = std.mem.alignForward(u64, kv_layer_stride, 256);

        var attn_kv_buf = try dev.allocBuffer(kv_layer_stride * NUM_ATTN_LAYERS, false, true, true);
        errdefer dev.freeBuffer(&attn_kv_buf);
        @memset(attn_kv_buf.hostSlice().?, 0);
        var attn_caches: [NUM_ATTN_LAYERS]AttnCacheEntry = undefined;
        for (0..NUM_ATTN_LAYERS) |ai| {
            attn_caches[ai] = buildAttnCacheEntry(@as(u64, ai) * kv_layer_stride, kv_data_bytes, kv_scale_bytes);
        }

        var mtp_kv_buf: ?agx_dev.AgxBuffer = null;
        var mtp_kv_cache: AttnCacheEntry = .{ .k_off = 0, .v_off = 0, .ks_off = 0, .vs_off = 0 };
        if (mtp != null) {
            var mb = try dev.allocBuffer(kv_layer_stride, false, true, true);
            errdefer dev.freeBuffer(&mb);
            @memset(mb.hostSlice().?, 0);
            mtp_kv_buf = mb;
            mtp_kv_cache = buildAttnCacheEntry(0, kv_data_bytes, kv_scale_bytes);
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
                const ane_layers = try q4_w.buildAneLayerHostWeights(&wstore, &layers);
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
        const cc = replay.AgxReplayGraph.clearCache;
        cc(self.dev, &self.s1_graphs);
        cc(self.dev, &self.s2_mtp_graphs);
        cc(self.dev, &self.rollback_graphs);
        cc(self.dev, &self.mtp_init_graphs);
        cc(self.dev, &self.mtp_redraft_graphs);
        cc(self.dev, &self.scratch_graph);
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
        self.live_kv_blocks.deinit(self.allocator);
        self.live_mtp_blocks.deinit(self.allocator);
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
        return if (self.ane_rig) |rig| rig.isUsable() else false;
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
        const ptr: *f32 = @ptrCast(@alignCast(self.io_buf.hostSlice().?.ptr + @as(usize, @intCast(self.io_layout.cand_delta))));
        ptr.* = delta;
        capabilities.cpuStoreFence();
    }

    pub fn setLmForceFull(self: *Qwen4Agx, force: bool) void {
        _ = self;
        _ = force;
    }

    fn resetTransientState(self: *Qwen4Agx) void {
        self.live_kv_blocks.clear();
        self.live_mtp_blocks.clear();
        self.pos = 0;
        self.mtp_pos = 0;
        self.mtp_ready = false;
        self.mtp_verify_pending = false;
        self.mtp_redraft_ready = false;
        self.gdn_state_buf_idx = 0;
        self.ple_prev_toks = .{ EOS_TOKEN_ID, EOS_TOKEN_ID };
        self.logits_valid = false;
        self.poisoned = false;
    }

    pub fn pruneUnsharedLiveBlocks(self: *Qwen4Agx) void {
        self.live_kv_blocks.pruneUnshared();
        self.live_mtp_blocks.pruneUnshared();
    }

    pub fn resetCache(self: *Qwen4Agx) void {
        if (self.dev.quarantined) return;
        const sc = self.scratch_buf.hostSlice().?;
        @memset(sc[@intCast(self.sl.ple_conv_state)..][0 .. 9 * HC_DIM * 2], 0);
        @memset(sc[@intCast(self.sl.gdn_sync)..][0..1024], 0);
        @memset(sc[@intCast(self.sl.mtp_prev_tail)..][0 .. HC_DIM * 2], 0);
        @memset(self.gdn_cache_buf.hostSlice().?, 0);
        self.resetTransientState();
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
        self.resetTransientState();
        self.setCandDelta(self.cand_delta);
        capabilities.cpuStoreFence();
    }

    pub inline fn dAddr(self: *const Qwen4Agx, off: u64) u64 {
        return self.scratch_buf.gpu_va + off;
    }
    pub inline fn ioAddr(self: *const Qwen4Agx, off: u64) u64 {
        return self.io_buf.gpu_va + off;
    }
    pub inline fn gdnAddr(self: *const Qwen4Agx, off: u64) u64 {
        return self.gdn_cache_buf.gpu_va + off;
    }
    pub inline fn gdnStateAddr(self: *const Qwen4Agx, gc: GdnCacheEntry, bank: u1) u64 {
        return self.gdn_cache_buf.gpu_va + (if (bank == 0) gc.state0_off else gc.state1_off);
    }

    pub fn releaseScratchGraph(self: *Qwen4Agx) void {
        replay.AgxReplayGraph.clearCache(self.dev, &self.scratch_graph);
    }

    // -------------------------------------------------------------------------
    // Composable kernel dispatch recorders (shared by decode, prefill, ANE, profile)
    // -------------------------------------------------------------------------

    pub const recordEmbed = q4_graphs.recordEmbed;
    pub const recordQmm8 = q4_graphs.recordQmm8;
    pub const recordPleLayer1 = q4_graphs.recordPleLayer1;
    pub const recordHcMix = q4_graphs.recordHcMix;
    pub const recordGdnPrefillCore = q4_graphs.recordGdnPrefillCore;
    pub const recordMoeCombine = q4_graphs.recordMoeCombine;
    pub const recordRoutedMoePrefill = q4_graphs.recordRoutedMoePrefill;
    pub const recordAttnQkRope = q4_graphs.recordAttnQkRope;
    pub const recordAttnSdpaOrFlash = q4_graphs.recordAttnSdpaOrFlash;
    pub const recordMtpStep = q4_graphs.recordMtpStep;
    pub const recordPrefillMtpObserve = q4_graphs.recordPrefillMtpObserve;
    pub const recordStandardHead = q4_graphs.recordStandardHead;
    const recordForward = q4_graphs.recordForward;

    // -------------------------------------------------------------------------
    // Cached decode/MTP graph builders (shared by warmupGraphs & runtime callers)
    // -------------------------------------------------------------------------

    fn ensureS1Graph(self: *Qwen4Agx, bank: u1, bk: usize) !*replay.AgxReplayGraph {
        if (self.s1_graphs[bank][bk] == null) {
            var g = replay.AgxReplayGraph.init(self.allocator);
            errdefer g.deinit(self.dev);
            try self.recordForward(&g, 1, 0, bk, bank, true, false, true);
            try g.compile(self.dev, &self.kmod, false);
            self.s1_graphs[bank][bk] = g;
        }
        return &self.s1_graphs[bank][bk].?;
    }

    fn ensureS2MtpGraph(self: *Qwen4Agx, bank: u1, bk: usize) !*replay.AgxReplayGraph {
        if (self.s2_mtp_graphs[bank][bk] == null) {
            var g = replay.AgxReplayGraph.init(self.allocator);
            errdefer g.deinit(self.dev);
            try self.recordForward(&g, 2, 0, bk, bank, true, true, true);
            try g.compile(self.dev, &self.kmod, false);
            self.s2_mtp_graphs[bank][bk] = g;
        }
        return &self.s2_mtp_graphs[bank][bk].?;
    }

    fn ensureMtpSingleGraph(self: *Qwen4Agx, slot: *?replay.AgxReplayGraph, mtp: MtpWeights, hidden_addr: u64, bk: usize) !*replay.AgxReplayGraph {
        if (slot.* == null) {
            const pos_addr = self.ioAddr(self.io_layout.step_ctrl) + 192;
            var g = replay.AgxReplayGraph.init(self.allocator);
            errdefer g.deinit(self.dev);
            try self.recordMtpStep(&g, mtp, self.ioAddr(self.io_layout.tok_ids), hidden_addr, 1, 0, bk, self.ioAddr(self.io_layout.mtp_draft_toks), true, pos_addr, pos_addr);
            try g.compile(self.dev, &self.kmod, false);
            slot.* = g;
        }
        return &slot.*.?;
    }

    fn ensureRollbackGraph(self: *Qwen4Agx, mtp: MtpWeights, bank: u1, bk: usize, draft_next: bool) !*replay.AgxReplayGraph {
        const d_idx: usize = if (draft_next) 1 else 0;
        if (self.rollback_graphs[bank][bk][d_idx] == null) {
            const rb_pos_addr = self.ioAddr(self.io_layout.step_ctrl) + 192;
            var g = replay.AgxReplayGraph.init(self.allocator);
            errdefer g.deinit(self.dev);
            try g.add(self.kernels.mtp_prep, .{ (9 * HC_DIM) / 256, 1, 1 }, .{ .a_addr = self.dAddr(self.sl.ple_conv_hist) + @as(u64, HC_DIM) * 2, .c_addr = self.dAddr(self.sl.ple_conv_state), .dim = 9 * HC_DIM, .eps = 0.0, .mode = 2 }, .none);
            for (self.layers) |lw| {
                if (lw.is_full_attn) continue;
                const gc = self.gdn_caches[lw.gdn_slot];
                try g.add(self.kernels.mtp_prep, .{ (3 * GDN_CONV_DIM) / 256, 1, 1 }, .{ .a_addr = self.gdnAddr(gc.hist_off) + @as(u64, GDN_CONV_DIM) * 2, .c_addr = self.gdnAddr(gc.conv_off), .dim = 3 * GDN_CONV_DIM, .eps = 0.0, .mode = 2 }, .none);
                const cur_st = self.gdnStateAddr(gc, bank);
                try g.add(self.kernels.gdn_delta, .{ GDN_DV / 16, GDN_NV, 1 }, .{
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
            try g.compile(self.dev, &self.kmod, false);
            self.rollback_graphs[bank][bk][d_idx] = g;
        }
        return &self.rollback_graphs[bank][bk][d_idx].?;
    }

    // -------------------------------------------------------------------------
    // Public inference API (stepOne, prefill, MTP, sampling, snapshots, warmup)
    // -------------------------------------------------------------------------

    fn stageInputs(self: *Qwen4Agx, tokens: []const u32, pos0: u32, mtp_pos0: u32) [2]u32 {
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

    fn readHeadResult(self: *const Qwen4Agx) !struct { tok: u32, val: f32 } {
        capabilities.cpuLoadFence();
        const io_base = self.io_buf.hostSlice().?.ptr;
        const tok: u32 = @as(*const u32, @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.out_tok))))).*;
        const val: f32 = @as(*const f32, @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.out_val))))).*;
        if (tok >= VOCAB or !std.math.isFinite(val)) return error.InvalidModelOutput;
        return .{ .tok = tok, .val = val };
    }

    fn stageMtpSingle(self: *Qwen4Agx, tok: u32, pos_val: u32) void {
        const io_base = self.io_buf.hostSlice().?.ptr;
        @as([*]u32, @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.tok_ids)))))[0] = tok;
        @as([*]u32, @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.step_ctrl)))))[48] = pos_val;
        capabilities.cpuStoreFence();
    }

    fn readMtpDraftTok(self: *const Qwen4Agx) !u32 {
        capabilities.cpuLoadFence();
        const draft: u32 = @as(*const u32, @ptrCast(@alignCast(self.io_buf.hostSlice().?.ptr + @as(usize, @intCast(self.io_layout.mtp_draft_toks))))).*;
        if (draft >= VOCAB) return error.InvalidModelOutput;
        return draft;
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
        const next_prev = self.stageInputs(&[_]u32{tok}, self.pos, self.mtp_pos);
        self.live_kv_blocks.truncateTo(self.pos);
        const g = try self.ensureS1Graph(bank, bk);
        _ = try g.submitAndWait(self.dev, STEP_TIMEOUT_NS);
        const hr = try self.readHeadResult();

        self.ple_prev_toks = next_prev;
        self.pos += 1;
        self.logits_valid = true;
        self.mtp_ready = false;
        return .{ .next_tok = hr.tok, .max_logit = hr.val, .dispatches = @intCast(g.ops.items.len) };
    }

    fn prefillImpl(self: *Qwen4Agx, tokens: []const u32, compute_head: bool, with_mtp: bool) !StepResult {
        if (tokens.len == 0) return error.EmptyPrompt;
        if (self.poisoned) return error.ModelPoisoned;
        if (self.dev.quarantined) return error.DeviceQuarantined;
        if (self.mtp_verify_pending) return error.MtpVerifyPending;
        if (self.pos + tokens.len > self.max_ctx) return error.ContextFull;
        for (tokens) |t| if (t >= VOCAB) return error.InvalidTokenId;

        if (!with_mtp and tokens.len == 1 and compute_head) return self.stepOne(tokens[0]);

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
            self.live_kv_blocks.truncateTo(self.pos);
            if (with_mtp) self.live_mtp_blocks.truncateTo(self.mtp_pos);

            if (S == MAX_BATCH and self.isAnePrefillActive()) {
                last_res.dispatches = try q4_ane_graph.runChunk512(self, bank, self.pos, is_last and compute_head, with_mtp, is_first, self.mtp_pos);
            } else {
                self.releaseScratchGraph();
                self.scratch_graph = blk: {
                    var g = replay.AgxReplayGraph.init(self.allocator);
                    errdefer g.deinit(self.dev);
                    try self.recordForward(&g, S, self.pos, bk, bank, is_last and compute_head, false, false);
                    if (with_mtp) try self.recordPrefillMtpObserve(&g, S, is_first, self.mtp_pos);
                    try g.compile(self.dev, &self.kmod, false);
                    break :blk g;
                };
                _ = try self.scratch_graph.?.submitAndWait(self.dev, PREFILL_TIMEOUT_NS);
                last_res.dispatches = @intCast(self.scratch_graph.?.ops.items.len);
            }

            self.ple_prev_toks = next_prev;
            self.pos += S;
            if (with_mtp) {
                self.mtp_pos += if (is_first) (S - 1) else S;
                self.mtp_ready = (self.pos > 0 and self.mtp_pos + 1 == self.pos);
            } else {
                self.mtp_ready = false;
            }
            off += chunk_len;
        }

        if (compute_head) {
            const hr = try self.readHeadResult();
            last_res.next_tok = hr.tok;
            last_res.max_logit = hr.val;
            self.logits_valid = true;
        } else {
            self.logits_valid = false;
        }
        return last_res;
    }

    pub fn prefillBatch(self: *Qwen4Agx, tokens: []const u32, compute_head: bool) !StepResult {
        return self.prefillImpl(tokens, compute_head, false);
    }

    pub fn prefillForMtpChunk(self: *Qwen4Agx, tokens: []const u32, compute_logits: bool, next_tok_hint: ?u32) !StepResult {
        _ = next_tok_hint;
        return self.prefillImpl(tokens, compute_logits, self.mtp != null);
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
        self.stageMtpSingle(anchor, self.mtp_pos);
        self.live_mtp_blocks.truncateTo(self.mtp_pos);
        const bk = splitBucket(self.mtp_pos);
        const g = try self.ensureMtpSingleGraph(&self.mtp_init_graphs[bk], mtp, self.dAddr(self.sl.mtp_prev_tail), bk);
        _ = try g.submitAndWait(self.dev, STEP_TIMEOUT_NS);
        const draft = try self.readMtpDraftTok();
        self.mtp_pos += 1;
        self.mtp_ready = false;
        return draft;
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
        const next_prev = self.stageInputs(&[_]u32{ anchor, draft }, self.pos, self.mtp_pos);
        const bk = splitBucket(self.pos + 1);
        const bank = self.gdn_state_buf_idx;

        errdefer self.poisoned = true;
        self.live_kv_blocks.truncateTo(self.pos);
        self.live_mtp_blocks.truncateTo(self.mtp_pos);
        const g = try self.ensureS2MtpGraph(bank, bk);
        _ = try g.submitAndWait(self.dev, STEP_TIMEOUT_NS);

        capabilities.cpuLoadFence();
        const io_base = self.io_buf.hostSlice().?.ptr;
        const out_tok: [*]const u32 = @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.out_tok))));
        const out_val: [*]const f32 = @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.out_val))));
        const spec_draft = try self.readMtpDraftTok();
        if (out_tok[0] >= VOCAB or out_tok[1] >= VOCAB or !std.math.isFinite(out_val[0]) or !std.math.isFinite(out_val[1])) {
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
            .spec_next_draft = spec_draft,
            .dispatches = @intCast(g.ops.items.len),
        };
    }

    /// Transition cleanly from State P (primed: mtp_pos == pos, mtp_ready == false) back to
    /// State R (tail: mtp_pos == pos - 1, mtp_ready == true, mtp_prev_tail == h[pos - 1]) so a
    /// turn-end snapshot can be captured or a context-edge S=1 step can preserve MTP state.
    pub fn rewindToTail(self: *Qwen4Agx) void {
        if (!self.mtp_verify_pending and !self.mtp_ready and self.pos > 0 and self.mtp_pos == self.pos) {
            self.mtp_pos -= 1;
            self.live_mtp_blocks.truncateTo(self.mtp_pos);
            self.mtp_ready = true;
            self.mtp_redraft_ready = false;
        }
    }

    pub fn commitFastAccept(self: *Qwen4Agx, pos0: u32) void {
        if (self.mtp == null or !self.mtp_verify_pending or pos0 != self.mtp_pending_pos0 or self.gdn_state_buf_idx != self.mtp_pending_bank) {
            self.poisoned = true;
            return;
        }
        // Preserve slot-1 hidden state in `mtp_prev_tail` (`[HC_DIM*2 .. HC_DIM*4]` bytes) so
        // `rewindToTail()` / `saveTurnEnd()` always retain valid State R MTP hidden state!
        capabilities.cpuLoadFence();
        const sc_raw = self.scratch_buf.hostSlice().?;
        const h_bytes: usize = @as(usize, HC_DIM) * 2;
        const src_off: usize = @intCast(self.sl.mtp_hidden_in + h_bytes);
        const dst_off: usize = @intCast(self.sl.mtp_prev_tail);
        @memcpy(sc_raw[dst_off..][0..h_bytes], sc_raw[src_off..][0..h_bytes]);
        capabilities.cpuStoreFence();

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
        self.ple_prev_toks = .{ self.ple_tok_hist[1], self.ple_tok_hist[2] };
        self.stageMtpSingle(bonus_tok, pos0);
        self.live_kv_blocks.truncateTo(pos0 + 1);
        self.live_mtp_blocks.truncateTo(pos0);

        const g = try self.ensureRollbackGraph(mtp, self.gdn_state_buf_idx, splitBucket(pos0), draft_next);
        _ = try g.submitAndWait(self.dev, STEP_TIMEOUT_NS);

        // Preserve slot-0 hidden state (`h[pos0]`) in `mtp_prev_tail` (`[0 .. HC_DIM*2]` bytes)
        // so `rewindToTail()` / `saveTurnEnd()` works identically after rollback exits!
        capabilities.cpuLoadFence();
        const sc_raw = self.scratch_buf.hostSlice().?;
        const h_bytes: usize = @as(usize, HC_DIM) * 2;
        const src_off: usize = @intCast(self.sl.mtp_hidden_in);
        const dst_off: usize = @intCast(self.sl.mtp_prev_tail);
        @memcpy(sc_raw[dst_off..][0..h_bytes], sc_raw[src_off..][0..h_bytes]);
        capabilities.cpuStoreFence();

        self.pos = pos0 + 1;
        self.mtp_pos = pos0 + 1;
        self.mtp_ready = false;
        return if (draft_next) try self.readMtpDraftTok() else 0;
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
        self.stageMtpSingle(sampled_tok1, mtp_pos_target);
        self.live_mtp_blocks.truncateTo(mtp_pos_target);

        const bk = splitBucket(mtp_pos_target);
        const g = try self.ensureMtpSingleGraph(&self.mtp_redraft_graphs[bk], mtp, self.dAddr(self.sl.mtp_hidden_in) + @as(u64, HC_DIM) * 2, bk);
        _ = try g.submitAndWait(self.dev, STEP_TIMEOUT_NS);
        return try self.readMtpDraftTok();
    }

    pub fn lastMaxLogit(self: *Qwen4Agx) f32 {
        capabilities.cpuLoadFence();
        return @as(*const f32, @ptrCast(@alignCast(self.io_buf.hostSlice().?.ptr + @as(usize, @intCast(self.io_layout.out_val))))).*;
    }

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
            const cnt = @as([*]const u32, @ptrCast(@alignCast(sc_base + @as(usize, @intCast(self.sl.cand_cnt)))))[slot];
            const min_p_exact = cfg.min_p > 0.0 and cfg.min_p < 1.0 and cfg.top_p >= 1.0 and self.cand_delta >= -@log(cfg.min_p) * cfg.temperature;
            if (cnt >= 1 and cnt <= MAX_CANDS and (self.cand_delta >= 11.5 * cfg.temperature or min_p_exact or cnt >= cfg.top_k)) {
                const c_ids: [*]const u32 = @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.cand_ids))));
                const c_vals: [*]const f32 = @ptrCast(@alignCast(io_base + @as(usize, @intCast(self.io_layout.cand_vals))));
                const off = slot * MAX_CANDS;
                return sampler.buildFilteredDistFromCands(c_ids[off .. off + cnt], c_vals[off .. off + cnt], cfg);
            }
        }
        const logits: [*]const u16 = @ptrCast(@alignCast(sc_base + @as(usize, @intCast(self.sl.logits_bf16)) + slot * @as(usize, VOCAB) * 2));
        return sampler.buildFilteredDist(logits[0..VOCAB], cfg, seen_counts);
    }

    pub fn captureAgxPrefixSnapshot(self: *Qwen4Agx, allocator: std.mem.Allocator, prefix_tokens: []const u32, observe_mtp: bool) !AgxQwen4PrefixSnapshot {
        return q4_snap.capture(self, allocator, prefix_tokens, observe_mtp);
    }

    pub fn restoreAgxPrefixSnapshot(self: *Qwen4Agx, snap: *const AgxQwen4PrefixSnapshot) !void {
        return q4_snap.restore(self, snap);
    }

    pub fn warmupGraphs(self: *Qwen4Agx) !void {
        if (self.ane_rig) |rig| {
            for ([_]u1{ 0, 1 }) |bank| {
                _ = q4_ane_graph.getOrBuildChunkGraphs(self, bank) catch |e| switch (e) {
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
                            @errorName(e), res.released_bytes / (1024 * 1024),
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
                _ = self.ensureS1Graph(bank, bk) catch |e| switch (e) {
                    error.UmaBudgetExceeded, error.OutOfMemory => return,
                    else => return e,
                };
            }
        }
        if (self.mtp) |mtp| {
            for (0..max_bk) |bk| {
                _ = self.ensureMtpSingleGraph(&self.mtp_init_graphs[bk], mtp, self.dAddr(self.sl.mtp_prev_tail), bk) catch |e| switch (e) {
                    error.UmaBudgetExceeded, error.OutOfMemory => return,
                    else => return e,
                };
                _ = self.ensureMtpSingleGraph(&self.mtp_redraft_graphs[bk], mtp, self.dAddr(self.sl.mtp_hidden_in) + @as(u64, HC_DIM) * 2, bk) catch |e| switch (e) {
                    error.UmaBudgetExceeded, error.OutOfMemory => return,
                    else => return e,
                };
                for ([_]u1{ 0, 1 }) |bank| {
                    _ = self.ensureS2MtpGraph(bank, bk) catch |e| switch (e) {
                        error.UmaBudgetExceeded, error.OutOfMemory => return,
                        else => return e,
                    };
                    for ([_]bool{ false, true }) |draft_next| {
                        _ = self.ensureRollbackGraph(mtp, bank, bk, draft_next) catch |e| switch (e) {
                            error.UmaBudgetExceeded, error.OutOfMemory => return,
                            else => return e,
                        };
                    }
                }
            }
        }
    }

    pub fn profileBreakdown(self: *Qwen4Agx) !void {
        return q4_prof.run(self);
    }
};
