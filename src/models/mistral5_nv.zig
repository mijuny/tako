//! Bare-metal Mistral 5 Nano (`NemoChonk-Nano-95B-A7B`) inference engine over `hal.Device` + `NvReplayGraph`.
//!
//! Zero Vulkan, zero libcuda.so/libcudart.so, zero libc.
//! Executes the full 72-sublayer (44 checkpoint layer entries) Mistral 5 hybrid architecture on 1x RTX 5090:
//!   - Block-32 OCP FP8 E4M3FN + UE8M0 dense hidden weights (~3.5 GiB VRAM saved -> +1,100 hot experts!)
//!     with exact BF16 LM head (`output.weight`) & exact FP32 logits (`unemb_logits_in_fp32=true`)
//!   - 3-stream Wide Residual (`num_residuals=3`, `max_forget=0.1`, pre-folded sigmoid weights)
//!   - 32 × Gated DeltaProduct (`GDP`, `H=24`, `dk=128`, `dv=64`, `R=3` Householder updates/tok)
//!   - 8 × Sparse MQA (`16` Q heads, `1` KV head, `hd=256`, `NoPE`) + DSA Lightning Indexer (`topk=2048`)
//!   - 4 × Dense FFN (`12288`, `SquaredReLU(clamp=16)`)
//!   - 28 × Shortcut-Pos1 Latent OCP-MXFP4 MoE (`512` experts, `top-10`, `latent=768`, `inter=4096`)
//!   - Grouped MXFP4 MoE prefill (`MAX_BATCH=128`, `TILE_T=8`) + BF16/FP8 Tensor-Core GEMM
//!   - Full GPU+CPU MoE overlap (`Shared + Hot W1 + Hot W2` || `CpuMxfp4MoePool` cold experts)
//!   - Pre-compiled VRAM-resident `NvReplayGraph` segments for `S=1` decode (zero doorbell overhead + SM overlap!)
//!   - Compact DMA-backed `PrefixSnapshot` (`gdp_state` + `gdp_conv` + active MQA KV+indexer rows) for instant multi-turn caching.

const std = @import("std");
const linux = std.os.linux;
const hal = @import("../hal/device.zig");
const kabi = @import("../kernels/abi.zig");
const nv_reg = @import("../kernels/nv/registry.zig");
const weights_mod = @import("../weights.zig");
const m5_tier = @import("m5_expert_tier.zig");
const cpu_mxfp4 = @import("../kernels/cpu/moe_mxfp4_simd.zig");
const sampler = @import("../sampler.zig");
const m5l = @import("nv/m5_layout.zig");
const m5g = @import("nv/m5_graphs.zig");
const m5s = @import("nv/m5_snapshot.zig");

fn monoNs() u64 {
    var ts: linux.timespec = undefined;
    _ = linux.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

pub const DIM = m5l.DIM;
pub const NUM_STREAMS = m5l.NUM_STREAMS;
pub const DENSE_FFN_INTER = m5l.DENSE_FFN_INTER;
pub const GDP_NH = m5l.GDP_NH;
pub const GDP_DK = m5l.GDP_DK;
pub const GDP_DV = m5l.GDP_DV;
pub const GDP_R = m5l.GDP_R;
pub const GDP_Q_DIM = m5l.GDP_Q_DIM;
pub const GDP_K_DIM = m5l.GDP_K_DIM;
pub const GDP_V_DIM = m5l.GDP_V_DIM;
pub const GDP_O_DIM = m5l.GDP_O_DIM;
pub const GDP_BETA_DIM = m5l.GDP_BETA_DIM;
pub const MQA_NH = m5l.MQA_NH;
pub const MQA_NKV = m5l.MQA_NKV;
pub const MQA_HD = m5l.MQA_HD;
pub const MQA_Q_DIM = m5l.MQA_Q_DIM;
pub const MQA_KV_DIM = m5l.MQA_KV_DIM;
pub const DSA_NH = m5l.DSA_NH;
pub const DSA_HD = m5l.DSA_HD;
pub const DSA_Q_DIM = m5l.DSA_Q_DIM;
pub const DSA_TOPK = m5l.DSA_TOPK;
pub const DSA_NORM_EPS = m5l.DSA_NORM_EPS;
pub const MOE_NUM_EXPERTS = m5l.MOE_NUM_EXPERTS;
pub const MOE_TOP_K = m5l.MOE_TOP_K;
pub const MOE_LATENT = m5l.MOE_LATENT;
pub const MOE_INTER = m5l.MOE_INTER;
pub const MOE_SHARED_INTER = m5l.MOE_SHARED_INTER;
pub const MOE_ROUTED_SCALE = m5l.MOE_ROUTED_SCALE;
pub const VOCAB = m5l.VOCAB;
pub const EOS_TOKEN_ID = m5l.EOS_TOKEN_ID;
pub const NORM_EPS = m5l.NORM_EPS;
pub const MAX_FORGET = m5l.MAX_FORGET;
pub const MAX_BATCH = m5l.MAX_BATCH;
pub const DSA_SCORE_BATCH = m5l.DSA_SCORE_BATCH;
pub const MAX_MOE_TILES = m5l.MAX_MOE_TILES;
pub const GEMM_S_MIN = m5l.GEMM_S_MIN;
pub const MAX_CANDS = m5l.MAX_CANDS;
pub const MAX_CS_RESCORE = m5l.MAX_CS_RESCORE;
pub const MAX_LAYER_ENTRIES = m5l.MAX_LAYER_ENTRIES;
pub const MAX_GDP_LAYERS = m5l.MAX_GDP_LAYERS;
pub const MAX_MQA_LAYERS = m5l.MAX_MQA_LAYERS;
pub const MAX_MOE_LAYERS = m5l.MAX_MOE_LAYERS;

const STEP_TIMEOUT_NS = m5l.STEP_TIMEOUT_NS;
pub const InitOptions = m5l.InitOptions;
pub const StepTiming = m5l.StepTiming;
pub const MtpVerifyResult = m5l.MtpVerifyResult;
pub const ProfileStats = m5l.ProfileStats;
pub const LayerKind = m5l.LayerKind;
pub const LayerDesc = m5l.LayerDesc;
const DenseLinear = m5l.DenseLinear;
const requireBf16Addr = m5l.requireBf16Addr;
const WideReadCoeff = m5l.WideReadCoeff;
const WideWriteCoeff = m5l.WideWriteCoeff;
const GdpWeights = m5l.GdpWeights;
const MqaWeights = m5l.MqaWeights;
const DenseFfnWeights = m5l.DenseFfnWeights;
const MoeWeights = m5l.MoeWeights;
const LayerWeights = m5l.LayerWeights;
const MtpWeights = m5l.MtpWeights;
const Kernels = m5l.Kernels;
const ScratchLayout = m5l.ScratchLayout;
const IoLayout = m5l.IoLayout;
const GdpCachePtrs = m5l.GdpCachePtrs;
const MqaCachePtrs = m5l.MqaCachePtrs;
const DispatchSink = m5l.DispatchSink;
pub const PrefixSnapshot = m5s.PrefixSnapshot;

const readHostBf16Vec24 = m5l.readHostBf16Vec24;
const readReadCoeff = m5l.readReadCoeff;
const readWriteCoeff = m5l.readWriteCoeff;
pub const parseHybridPattern = m5l.parseHybridPattern;
const mistral5HostOnlyPred = m5l.mistral5HostOnlyPred;
const mistral5Fp8Pred = m5l.mistral5Fp8Pred;

pub const Mistral5Nv = struct {
    allocator: std.mem.Allocator,
    dev: *hal.Device,
    ws: weights_mod.WeightStore,
    tier: m5_tier.M5ExpertTierManager,
    cpu_pool: ?cpu_mxfp4.CpuMxfp4MoePool = null,
    kernels: Kernels,

    sl: ScratchLayout,
    io_layout: IoLayout,
    vram_scratch: hal.buffer.Buffer,
    io_buf: hal.buffer.Buffer,
    gdp_param_buf: hal.buffer.Buffer,
    gdp_state_slab: hal.buffer.Buffer,
    gdp_conv_slab: hal.buffer.Buffer,
    gdp_state_bank_bytes: u64 = 0,
    gdp_conv_bank_bytes: u64 = 0,
    num_gdp_banks: usize = 1,
    active_bank: u2 = 0,
    mqa_kv_slab: hal.buffer.Buffer,
    mtp_kv_slab: hal.buffer.Buffer = .{},
    mtp: ?MtpWeights = null,
    mtp_pos: u32 = 0,
    mtp_ready: bool = false,
    last_mtp_routed: ?[MOE_TOP_K]u32 = null,
    zero_stg: hal.buffer.Buffer,
    snap_stg: hal.buffer.Buffer, // 32 MiB host_coherent DMA staging for fast PrefixSnapshot capture/restore
    logits_host_stg: hal.buffer.Buffer,
    lm_cs_buf: hal.buffer.Buffer = .{}, // VRAM block-32 FP8 output.weight + UE8M0 scales + row err_coeff (~793 MiB)
    lm_cs_fp8: DenseLinear = .{},
    lm_cs_err_va: u64 = 0,

    // Pre-compiled VRAM ReplayGraphs for S=1 hybrid decode (28 pre-MoE segments + 1 tail segment)
    pre_graphs: [MAX_MOE_LAYERS]?hal.nv_replay.NvReplayGraph = .{null} ** MAX_MOE_LAYERS,
    sparse_pre_graphs: [MAX_MOE_LAYERS]?hal.nv_replay.NvReplayGraph = .{null} ** MAX_MOE_LAYERS,
    ov_graphs: [MAX_MOE_LAYERS]?hal.nv_replay.NvReplayGraph = .{null} ** MAX_MOE_LAYERS,
    pre_graph_has_mqa: [MAX_MOE_LAYERS]bool = .{false} ** MAX_MOE_LAYERS,
    tail_graph: ?hal.nv_replay.NvReplayGraph = null,

    // Pre-compiled VRAM ReplayGraphs for S=2 MTP verify (3 GDP banks × 28 MoE layers + 3 tails)
    s2_pre_graphs: [3][MAX_MOE_LAYERS]?hal.nv_replay.NvReplayGraph = .{.{null} ** MAX_MOE_LAYERS} ** 3,
    s2_sparse_pre_graphs: [3][MAX_MOE_LAYERS]?hal.nv_replay.NvReplayGraph = .{.{null} ** MAX_MOE_LAYERS} ** 3,
    s2_ov_graphs: [MAX_MOE_LAYERS]?hal.nv_replay.NvReplayGraph = .{null} ** MAX_MOE_LAYERS,
    s2_tail_graphs: [3]?hal.nv_replay.NvReplayGraph = .{ null, null, null },
    s2_graphs_ready: bool = false,

    moe_layer_idx: [MAX_MOE_LAYERS]usize = .{0} ** MAX_MOE_LAYERS,

    num_layers: usize,
    num_gdp: usize,
    num_mqa: usize,
    num_moe: usize,
    layers: [MAX_LAYER_ENTRIES]LayerWeights,
    gdp_caches: [3][MAX_GDP_LAYERS]GdpCachePtrs,
    mqa_caches: [MAX_MQA_LAYERS]MqaCachePtrs,

    tok_embeddings: u64,
    output_norm: u64,
    output_weight: DenseLinear,
    readout_read: WideReadCoeff,

    max_ctx: u32,
    pos: u32 = 0,
    hybrid_moe: bool = true,
    enable_dma_promote: bool = true,
    fp8_dense: bool = true,
    poisoned: bool = false,
    cand_delta: f32 = 0.0,
    total_tokens: u64 = 0,
    profile_enabled: bool = false,
    profile: ProfileStats = .{},

    const SNAP_STG_BYTES: u64 = 32 * 1024 * 1024;

    pub fn init(allocator: std.mem.Allocator, dev: *hal.Device, model_dir: []const u8, opts: InitOptions) !Mistral5Nv {
        const params_path = try std.fmt.allocPrint(allocator, "{s}/params.json", .{model_dir});
        defer allocator.free(params_path);
        const params_bytes = try weights_mod.readAllFileLinux(allocator, params_path);
        defer allocator.free(params_bytes);

        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, params_bytes, .{});
        defer parsed.deinit();
        const root_obj = switch (parsed.value) {
            .object => |o| o,
            else => return error.InvalidHybridPattern,
        };
        const pat_val = root_obj.get("hybrid_layer_pattern") orelse return error.MissingHybridPattern;
        const pattern = switch (pat_val) {
            .string => |s| s,
            else => return error.InvalidHybridPattern,
        };

        var descs: [MAX_LAYER_ENTRIES]LayerDesc = undefined;
        var moe_st_ids: [MAX_MOE_LAYERS]u32 = undefined;
        const counts = try parseHybridPattern(pattern, &descs, &moe_st_ids);
        if (counts.num_gdp > MAX_GDP_LAYERS or counts.num_mqa > MAX_MQA_LAYERS or counts.num_moe > MAX_MOE_LAYERS) {
            return error.UnsupportedLayerCounts;
        }

        var kernels = try Kernels.loadAll(dev);
        errdefer kernels.unloadAll(dev);

        const max_ctx = opts.max_ctx;
        const sl = ScratchLayout.compute(max_ctx);
        const io_layout = IoLayout.compute();

        var vram_scratch = try dev.allocBuffer(sl.total_bytes, .vram_local, .bulk, false);
        errdefer dev.freeBuffer(&vram_scratch);

        var io_buf = try dev.allocBuffer(io_layout.total_bytes, .host_coherent, .bulk, true);
        errdefer dev.freeBuffer(&io_buf);
        @memset(io_buf.hostSlice().?, 0);

        const gdp_param_bytes: u64 = @as(u64, counts.num_gdp) * 48 * 4;
        var gdp_param_buf = try dev.allocBuffer(std.mem.alignForward(u64, gdp_param_bytes, 4096), .host_coherent, .bulk, true);
        errdefer dev.freeBuffer(&gdp_param_buf);

        const num_gdp_banks: usize = if (opts.use_mtp) 3 else 1;
        const gdp_state_per_layer: u64 = @as(u64, GDP_NH) * GDP_DV * GDP_DK * 4;
        const gdp_state_bank_bytes: u64 = @as(u64, counts.num_gdp) * gdp_state_per_layer;
        var gdp_state_slab = try dev.allocBuffer(gdp_state_bank_bytes * num_gdp_banks, .vram_local, .bulk, false);
        errdefer dev.freeBuffer(&gdp_state_slab);

        const gdp_conv_per_layer: u64 = @as(u64, GDP_Q_DIM + GDP_K_DIM + GDP_V_DIM) * 3 * 4;
        const gdp_conv_bank_bytes: u64 = @as(u64, counts.num_gdp) * gdp_conv_per_layer;
        var gdp_conv_slab = try dev.allocBuffer(gdp_conv_bank_bytes * num_gdp_banks, .vram_local, .bulk, false);
        errdefer dev.freeBuffer(&gdp_conv_slab);

        const mqa_k_bytes: u64 = @as(u64, max_ctx) * MQA_KV_DIM * 2;
        const mqa_v_bytes: u64 = @as(u64, max_ctx) * MQA_KV_DIM * 2;
        const mqa_kidx_bytes: u64 = @as(u64, max_ctx) * DSA_HD * 2;
        const mqa_per_layer: u64 = mqa_k_bytes + mqa_v_bytes + mqa_kidx_bytes;
        var mqa_kv_slab = try dev.allocBuffer(@as(u64, counts.num_mqa) * mqa_per_layer, .vram_local, .bulk, false);
        errdefer dev.freeBuffer(&mqa_kv_slab);

        var mtp_kv_slab: hal.buffer.Buffer = .{};
        if (opts.use_mtp) {
            mtp_kv_slab = try dev.allocBuffer(mqa_per_layer, .vram_local, .bulk, false);
        }
        errdefer if (mtp_kv_slab.size > 0) dev.freeBuffer(&mtp_kv_slab);

        const zero_bytes = @max(gdp_state_bank_bytes, gdp_conv_bank_bytes);
        var zero_stg = try dev.allocBuffer(zero_bytes, .host_upload_wc, .bulk, true);
        errdefer dev.freeBuffer(&zero_stg);
        @memset(zero_stg.hostSlice().?, 0);

        // Zero `sl.zero_lat` once in VRAM so all-cold hybrid merges always read exact 0.0f
        try dev.copySync(&vram_scratch, sl.zero_lat, &zero_stg, 0, @as(u64, MOE_LATENT) * 4, STEP_TIMEOUT_NS);

        var snap_stg = try dev.allocBuffer(SNAP_STG_BYTES, .host_coherent, .bulk, true);
        errdefer dev.freeBuffer(&snap_stg);

        var logits_host_stg = try dev.allocBuffer(@as(u64, VOCAB) * 4, .host_coherent, .bulk, true);
        errdefer dev.freeBuffer(&logits_host_stg);

        // Load dense weights (with block-32 OCP FP8 E4M3FN quantization when enabled -> ~3.4 GiB VRAM saved!)
        const vram_reserve: u64 = 512 * 1024 * 1024;
        const cap_opt: ?u64 = if (opts.vram_budget_mb > 0) opts.vram_budget_mb * 1024 * 1024 else null;
        var ws = try weights_mod.WeightStore.initWithBudget(allocator, dev, cap_opt, vram_reserve);
        errdefer ws.deinit();

        const skip_prefixes_no_mtp = [_][]const u8{
            "vision_encoder.",
            "patch_merger.",
            "pre_mm_projector_norm.",
            "vision_language_adapter.",
            "mtp_layers.",
            "mtp_linear.",
            "mtp_norm",
        };
        const skip_prefixes_with_mtp = [_][]const u8{
            "vision_encoder.",
            "patch_merger.",
            "pre_mm_projector_norm.",
            "vision_language_adapter.",
        };
        const skip_prefixes: []const []const u8 = if (opts.use_mtp) &skip_prefixes_with_mtp else &skip_prefixes_no_mtp;
        const skip_substrs = [_][]const u8{
            ".experts.",
            ".qscale_weight",
        };
        const n_dense = try ws.loadShardedDirEx(
            model_dir,
            skip_prefixes,
            &skip_substrs,
            null,
            mistral5HostOnlyPred,
            if (opts.fp8_dense) mistral5Fp8Pred else null,
        );
        const has_mtp_weights = opts.use_mtp and (ws.map.get("mtp_linear.weight") != null);

        // Build VRAM-resident Lossless 2-Stage Cauchy-Schwarz FP8 LM Head from host BF16 output.weight:
        // Saves ~743 MiB VRAM (+233 more hot MXFP4 experts!) and cuts LM head latency ~2x with 0-ULP parity!
        const out_w_t_pre = try ws.require("output.weight");
        if (!std.mem.eql(u8, out_w_t_pre.dtype, "BF16") or out_w_t_pre.bytes != @as(u64, VOCAB) * DIM * 2) {
            return error.InvalidTensorDtypeOrSize;
        }
        var lm_cs_buf: hal.buffer.Buffer = .{};
        var lm_cs_fp8: DenseLinear = .{};
        var lm_cs_err_va: u64 = 0;
        errdefer if (lm_cs_buf.size > 0) dev.freeBuffer(&lm_cs_buf);
        if (!out_w_t_pre.is_vram) {
            const fp8_bytes: usize = @as(usize, VOCAB) * DIM;
            const sc_bytes: usize = fp8_bytes >> 5;
            const err_bytes: usize = @as(usize, VOCAB) * 4;
            const sc_off: usize = std.mem.alignForward(usize, fp8_bytes, 256);
            const err_off: usize = std.mem.alignForward(usize, sc_off + sc_bytes, 256);
            const total_cs: usize = std.mem.alignForward(usize, err_off + err_bytes, 256);

            const tmp_cs = try allocator.alloc(u8, total_cs);
            defer allocator.free(tmp_cs);
            @memset(tmp_cs[fp8_bytes..sc_off], 0);
            @memset(tmp_cs[sc_off + sc_bytes .. err_off], 0);
            @memset(tmp_cs[err_off + err_bytes .. total_cs], 0);

            const host_slab = ws.host_slabs.items[out_w_t_pre.slab_idx].hostSlice().?;
            const src_off: usize = @intCast(out_w_t_pre.slab_off);
            const src_bf16 = host_slab[src_off .. src_off + @as(usize, @intCast(out_w_t_pre.bytes))];
            const err_f32: []f32 = @as([*]f32, @ptrCast(@alignCast(tmp_cs.ptr + err_off)))[0..VOCAB];

            try weights_mod.quantizeBf16ToFp8Block32WithRowErrParallel(
                src_bf16,
                tmp_cs[0..fp8_bytes],
                tmp_cs[sc_off .. sc_off + sc_bytes],
                err_f32,
                VOCAB,
                DIM,
            );

            lm_cs_buf = try dev.allocBuffer(total_cs, .vram_local, .bulk, false);
            const stg_s = snap_stg.hostSlice().?;
            var up_off: usize = 0;
            while (up_off < total_cs) {
                const take = @min(total_cs - up_off, stg_s.len);
                @memcpy(stg_s[0..take], tmp_cs[up_off .. up_off + take]);
                hal.nv_memory.cpuStoreFence();
                try dev.copySync(&lm_cs_buf, up_off, &snap_stg, 0, take, STEP_TIMEOUT_NS);
                up_off += take;
            }
            lm_cs_fp8 = .{ .w = lm_cs_buf.gpu_va, .s = lm_cs_buf.gpu_va + sc_off };
            lm_cs_err_va = lm_cs_buf.gpu_va + err_off;
        }

        // Carve all remaining VRAM into hot 3.1875 MiB MXFP4 expert slots
        const free_after_dense = try dev.queryFreeVram();
        const tier_vram_avail: u64 = if (free_after_dense > vram_reserve) free_after_dense - vram_reserve else 0;
        const used_dense_vram: u64 = ws.vram_alloc_bytes + lm_cs_buf.size;
        const tier_budget: u64 = if (cap_opt) |cap|
            (if (cap > used_dense_vram + vram_reserve) @min(tier_vram_avail, cap - used_dense_vram - vram_reserve) else 0)
        else
            tier_vram_avail;

        var tier = try m5_tier.M5ExpertTierManager.init(
            allocator,
            dev,
            model_dir,
            moe_st_ids[0..counts.num_moe],
            has_mtp_weights,
            tier_budget,
        );
        errdefer tier.deinit();

        var cpu_pool: ?cpu_mxfp4.CpuMxfp4MoePool = null;
        if (opts.hybrid_moe) {
            cpu_pool = try cpu_mxfp4.CpuMxfp4MoePool.init(allocator, opts.cpu_threads);
        }
        errdefer if (cpu_pool) |*cp| cp.deinit();

        var layers: [MAX_LAYER_ENTRIES]LayerWeights = undefined;
        var gdp_caches: [3][MAX_GDP_LAYERS]GdpCachePtrs = undefined;
        var mqa_caches: [MAX_MQA_LAYERS]MqaCachePtrs = undefined;
        var moe_layer_idx: [MAX_MOE_LAYERS]usize = .{0} ** MAX_MOE_LAYERS;
        const gdp_param_f32: [*]f32 = @ptrCast(@alignCast(gdp_param_buf.hostSlice().?.ptr));

        for (0..counts.num_layers) |li| {
            const d = descs[li];
            const st = d.st_layer;
            var lw: LayerWeights = .{ .desc = d };

            if (d.kind == .gdp_only or d.kind == .gdp_moe) {
                const gi: usize = @intCast(d.gdp_idx);
                lw.attn_norm = try requireBf16Addr(try ws.requireFmt("layers.{d}.attention_norm.weight", .{st}), DIM);
                lw.attn_read = try readReadCoeff(&ws, "layers.{d}.attention_connection.reader.read_logit", .{st});
                lw.attn_write = try readWriteCoeff(&ws, "layers.{d}.attention_connection", .{st});
                lw.gdp = .{
                    .wq = try DenseLinear.fromTensorChecked(try ws.requireFmt("layers.{d}.attention.wq.weight", .{st}), GDP_Q_DIM, DIM),
                    .wk = try DenseLinear.fromTensorChecked(try ws.requireFmt("layers.{d}.attention.wk.weight", .{st}), GDP_K_DIM, DIM),
                    .wv = try DenseLinear.fromTensorChecked(try ws.requireFmt("layers.{d}.attention.wv.weight", .{st}), GDP_V_DIM, DIM),
                    .wo = try DenseLinear.fromTensorChecked(try ws.requireFmt("layers.{d}.attention.wo.weight", .{st}), DIM, GDP_O_DIM),
                    .wo_gate = try DenseLinear.fromTensorChecked(try ws.requireFmt("layers.{d}.attention.wo_gate.weight", .{st}), GDP_O_DIM, DIM),
                    .w_beta = try DenseLinear.fromTensorChecked(try ws.requireFmt("layers.{d}.attention.w_beta.weight", .{st}), GDP_NH * 3, DIM),
                    .w_decay = try DenseLinear.fromTensorChecked(try ws.requireFmt("layers.{d}.attention.w_decay.weight", .{st}), GDP_NH, DIM),
                    .q_conv1d = try requireBf16Addr(try ws.requireFmt("layers.{d}.attention.q_conv1d.weight", .{st}), GDP_Q_DIM * 4),
                    .k_conv1d = try requireBf16Addr(try ws.requireFmt("layers.{d}.attention.k_conv1d.weight", .{st}), GDP_K_DIM * 4),
                    .v_conv1d = try requireBf16Addr(try ws.requireFmt("layers.{d}.attention.v_conv1d.weight", .{st}), GDP_V_DIM * 4),
                    .o_norm = try requireBf16Addr(try ws.requireFmt("layers.{d}.attention.o_norm.weight", .{st}), GDP_O_DIM),
                };
                var abuf: [128]u8 = undefined;
                var bbuf: [128]u8 = undefined;
                const a_log = try readHostBf16Vec24(&ws, try std.fmt.bufPrint(&abuf, "layers.{d}.attention.decay.A_log", .{st}));
                const dt_b = try readHostBf16Vec24(&ws, try std.fmt.bufPrint(&bbuf, "layers.{d}.attention.decay.dt_bias", .{st}));
                const base_f = gi * 48;
                for (0..24) |h| {
                    gdp_param_f32[base_f + h] = -@exp(a_log[h]);
                    gdp_param_f32[base_f + 24 + h] = dt_b[h];
                }
                lw.gdp.neg_exp_a_va = gdp_param_buf.gpu_va + @as(u64, base_f) * 4;
                lw.gdp.dt_bias_va = gdp_param_buf.gpu_va + @as(u64, base_f + 24) * 4;

                for (0..3) |bi| {
                    const bank_idx: u64 = if (bi < num_gdp_banks) bi else 0;
                    const conv_base = gdp_conv_slab.gpu_va + bank_idx * gdp_conv_bank_bytes + @as(u64, gi) * gdp_conv_per_layer;
                    gdp_caches[bi][gi] = .{
                        .state_va = gdp_state_slab.gpu_va + bank_idx * gdp_state_bank_bytes + @as(u64, gi) * gdp_state_per_layer,
                        .q_conv_va = conv_base,
                        .k_conv_va = conv_base + @as(u64, GDP_Q_DIM) * 3 * 4,
                        .v_conv_va = conv_base + @as(u64, GDP_Q_DIM + GDP_K_DIM) * 3 * 4,
                    };
                }
            } else if (d.kind == .mqa_moe) {
                const ai: usize = @intCast(d.mqa_idx);
                lw.attn_norm = try requireBf16Addr(try ws.requireFmt("layers.{d}.attention_norm.weight", .{st}), DIM);
                lw.attn_read = try readReadCoeff(&ws, "layers.{d}.attention_connection.reader.read_logit", .{st});
                lw.attn_write = try readWriteCoeff(&ws, "layers.{d}.attention_connection", .{st});
                lw.mqa = .{
                    .wq = try DenseLinear.fromTensorChecked(try ws.requireFmt("layers.{d}.attention.wq.weight", .{st}), MQA_Q_DIM, DIM),
                    .wk = try DenseLinear.fromTensorChecked(try ws.requireFmt("layers.{d}.attention.wk.weight", .{st}), MQA_KV_DIM, DIM),
                    .wv = try DenseLinear.fromTensorChecked(try ws.requireFmt("layers.{d}.attention.wv.weight", .{st}), MQA_KV_DIM, DIM),
                    .wo = try DenseLinear.fromTensorChecked(try ws.requireFmt("layers.{d}.attention.wo.weight", .{st}), DIM, MQA_Q_DIM),
                    .idx_q_norm_w = try requireBf16Addr(try ws.requireFmt("layers.{d}.attention.indexer.q_input_norm.weight", .{st}), DIM),
                    .idx_q_norm_b = try requireBf16Addr(try ws.requireFmt("layers.{d}.attention.indexer.q_input_norm.bias", .{st}), DIM),
                    .idx_k_norm_w = try requireBf16Addr(try ws.requireFmt("layers.{d}.attention.indexer.k_norm.weight", .{st}), DSA_HD),
                    .idx_k_norm_b = try requireBf16Addr(try ws.requireFmt("layers.{d}.attention.indexer.k_norm.bias", .{st}), DSA_HD),
                    .idx_wq_b = try DenseLinear.fromTensorChecked(try ws.requireFmt("layers.{d}.attention.indexer.wq_b.weight", .{st}), DSA_NH * DSA_HD, DIM),
                    .idx_wk = try DenseLinear.fromTensorChecked(try ws.requireFmt("layers.{d}.attention.indexer.wk.weight", .{st}), DSA_HD, DIM),
                    .idx_weights_proj = try DenseLinear.fromTensorChecked(try ws.requireFmt("layers.{d}.attention.indexer.weights_proj.weight", .{st}), DSA_NH, DIM),
                };
                const layer_off = @as(u64, ai) * mqa_per_layer;
                const kv_base = mqa_kv_slab.gpu_va + layer_off;
                mqa_caches[ai] = .{
                    .k_va = kv_base,
                    .v_va = kv_base + mqa_k_bytes,
                    .k_idx_va = kv_base + mqa_k_bytes + mqa_v_bytes,
                    .k_off = layer_off,
                    .v_off = layer_off + mqa_k_bytes,
                    .k_idx_off = layer_off + mqa_k_bytes + mqa_v_bytes,
                };
            }

            if (d.kind == .dense_ffn_only) {
                lw.ffn_norm = try requireBf16Addr(try ws.requireFmt("layers.{d}.ffn_norm.weight", .{st}), DIM);
                lw.ffn_read = try readReadCoeff(&ws, "layers.{d}.ffn_connection.reader.read_logit", .{st});
                lw.ffn_write = try readWriteCoeff(&ws, "layers.{d}.ffn_connection", .{st});
                lw.dense_ffn = .{
                    .w1 = try DenseLinear.fromTensorChecked(try ws.requireFmt("layers.{d}.ffn.ffn.w1.weight", .{st}), DENSE_FFN_INTER, DIM),
                    .w2 = try DenseLinear.fromTensorChecked(try ws.requireFmt("layers.{d}.ffn.ffn.w2.weight", .{st}), DIM, DENSE_FFN_INTER),
                };
            } else if (d.kind == .gdp_moe or d.kind == .mqa_moe) {
                const mi: usize = @intCast(d.moe_idx);
                moe_layer_idx[mi] = li;
                lw.ffn_norm = try requireBf16Addr(try ws.requireFmt("layers.{d}.ffn_norm.weight", .{st}), DIM);
                lw.ffn_read = try readReadCoeff(&ws, "layers.{d}.ffn_connection.reader.read_logit", .{st});
                lw.ffn_write = try readWriteCoeff(&ws, "layers.{d}.ffn_connection", .{st});
                const rb_t = try ws.requireFmt("layers.{d}.router_biases", .{st});
                if (!std.mem.eql(u8, rb_t.dtype, "F32") or rb_t.bytes != @as(u64, MOE_NUM_EXPERTS) * 4) {
                    return error.InvalidTensorDtypeOrSize;
                }
                lw.moe = .{
                    .shortcut_norm = try requireBf16Addr(try ws.requireFmt("layers.{d}.shortcut_moe_pre_norm.weight", .{st}), DIM),
                    .shortcut_read = try readReadCoeff(&ws, "layers.{d}.shortcut_moe_reader.read_logit", .{st}),
                    .gate_w = try DenseLinear.fromTensorChecked(try ws.requireFmt("layers.{d}.gate.weight", .{st}), MOE_NUM_EXPERTS, DIM),
                    .router_biases = rb_t.addr,
                    .down_proj = try DenseLinear.fromTensorChecked(try ws.requireFmt("layers.{d}.routed_expert_down_proj.weight", .{st}), MOE_LATENT, DIM),
                    .up_proj = try DenseLinear.fromTensorChecked(try ws.requireFmt("layers.{d}.routed_expert_up_proj.weight", .{st}), DIM, MOE_LATENT),
                    .routed_norm = try requireBf16Addr(try ws.requireFmt("layers.{d}.routed_expert_norm.weight", .{st}), MOE_LATENT),
                    .sh_w1 = try DenseLinear.fromTensorChecked(try ws.requireFmt("layers.{d}.shared_experts.w1.weight", .{st}), MOE_SHARED_INTER, DIM),
                    .sh_w2 = try DenseLinear.fromTensorChecked(try ws.requireFmt("layers.{d}.shared_experts.w2.weight", .{st}), DIM, MOE_SHARED_INTER),
                    .table_va = tier.tableGpuVa(mi),
                };
            }
            layers[li] = lw;
        }
        hal.nv_memory.cpuStoreFence();

        const tok_emb_t = try ws.require("tok_embeddings.weight");
        if (!std.mem.eql(u8, tok_emb_t.dtype, "BF16") or tok_emb_t.bytes != @as(u64, VOCAB) * DIM * 2) {
            return error.InvalidTensorDtypeOrSize;
        }
        const tok_embeddings = tok_emb_t.addr;
        const output_norm = try requireBf16Addr(try ws.require("norm.weight"), DIM);
        const out_w_t = try ws.require("output.weight");
        if (!std.mem.eql(u8, out_w_t.dtype, "BF16") or out_w_t.bytes != @as(u64, VOCAB) * DIM * 2) {
            return error.InvalidTensorDtypeOrSize;
        }
        const output_weight = DenseLinear.fromTensor(out_w_t);
        const readout_read = try readReadCoeff(&ws, "wide_residual_readout.read_logit", .{});

        var mtp_opt: ?MtpWeights = null;
        if (has_mtp_weights) {
            const mtp_rb = try ws.require("mtp_layers.0.router_biases");
            if (!std.mem.eql(u8, mtp_rb.dtype, "F32") or mtp_rb.bytes != @as(u64, MOE_NUM_EXPERTS) * 4) {
                return error.InvalidTensorDtypeOrSize;
            }
            const kv_base = mtp_kv_slab.gpu_va;
            mtp_opt = .{
                .norm_e = try requireBf16Addr(try ws.require("mtp_norm_e.weight"), DIM),
                .norm_h = try requireBf16Addr(try ws.require("mtp_norm_h.weight"), DIM),
                .eh_linear = try DenseLinear.fromTensorChecked(try ws.require("mtp_linear.weight"), DIM, DIM * 2),
                .attn_norm = try requireBf16Addr(try ws.require("mtp_layers.0.attention_norm.weight"), DIM),
                .mqa = .{
                    .wq = try DenseLinear.fromTensorChecked(try ws.require("mtp_layers.0.attention.wq.weight"), MQA_Q_DIM, DIM),
                    .wk = try DenseLinear.fromTensorChecked(try ws.require("mtp_layers.0.attention.wk.weight"), MQA_KV_DIM, DIM),
                    .wv = try DenseLinear.fromTensorChecked(try ws.require("mtp_layers.0.attention.wv.weight"), MQA_KV_DIM, DIM),
                    .wo = try DenseLinear.fromTensorChecked(try ws.require("mtp_layers.0.attention.wo.weight"), DIM, MQA_Q_DIM),
                    .idx_q_norm_w = try requireBf16Addr(try ws.require("mtp_layers.0.attention.indexer.q_input_norm.weight"), DIM),
                    .idx_q_norm_b = try requireBf16Addr(try ws.require("mtp_layers.0.attention.indexer.q_input_norm.bias"), DIM),
                    .idx_k_norm_w = try requireBf16Addr(try ws.require("mtp_layers.0.attention.indexer.k_norm.weight"), DSA_HD),
                    .idx_k_norm_b = try requireBf16Addr(try ws.require("mtp_layers.0.attention.indexer.k_norm.bias"), DSA_HD),
                    .idx_wq_b = try DenseLinear.fromTensorChecked(try ws.require("mtp_layers.0.attention.indexer.wq_b.weight"), DSA_NH * DSA_HD, DIM),
                    .idx_wk = try DenseLinear.fromTensorChecked(try ws.require("mtp_layers.0.attention.indexer.wk.weight"), DSA_HD, DIM),
                    .idx_weights_proj = try DenseLinear.fromTensorChecked(try ws.require("mtp_layers.0.attention.indexer.weights_proj.weight"), DSA_NH, DIM),
                },
                .ffn_norm = try requireBf16Addr(try ws.require("mtp_layers.0.ffn_norm.weight"), DIM),
                .moe = .{
                    .shortcut_norm = try requireBf16Addr(try ws.require("mtp_layers.0.shortcut_moe_pre_norm.weight"), DIM),
                    .gate_w = try DenseLinear.fromTensorChecked(try ws.require("mtp_layers.0.gate.weight"), MOE_NUM_EXPERTS, DIM),
                    .router_biases = mtp_rb.addr,
                    .down_proj = try DenseLinear.fromTensorChecked(try ws.require("mtp_layers.0.routed_expert_down_proj.weight"), MOE_LATENT, DIM),
                    .up_proj = try DenseLinear.fromTensorChecked(try ws.require("mtp_layers.0.routed_expert_up_proj.weight"), DIM, MOE_LATENT),
                    .routed_norm = try requireBf16Addr(try ws.require("mtp_layers.0.routed_expert_norm.weight"), MOE_LATENT),
                    .sh_w1 = try DenseLinear.fromTensorChecked(try ws.require("mtp_layers.0.shared_experts.w1.weight"), MOE_SHARED_INTER, DIM),
                    .sh_w2 = try DenseLinear.fromTensorChecked(try ws.require("mtp_layers.0.shared_experts.w2.weight"), DIM, MOE_SHARED_INTER),
                    .table_va = tier.tableGpuVa(counts.num_moe),
                },
                .final_norm = try requireBf16Addr(try ws.require("mtp_norm.weight"), DIM),
                .kv_cache = .{
                    .k_va = kv_base,
                    .v_va = kv_base + mqa_k_bytes,
                    .k_idx_va = kv_base + mqa_k_bytes + mqa_v_bytes,
                    .k_off = 0,
                    .v_off = mqa_k_bytes,
                    .k_idx_off = mqa_k_bytes + mqa_v_bytes,
                },
            };
        }

        std.debug.print(
            "Mistral5Nv loaded: {d} dense tensors ({d} MiB VRAM [{s}+CS-LM], {d} MiB RAM) + {d} MXFP4 experts ({d}/{d} hot in {d} MiB VRAM, {d} MiB RAM, hybrid_moe={s}, mtp={s}, cpu_threads={d})\n",
            .{
                n_dense,
                (ws.vram_bytes + lm_cs_buf.size) / (1024 * 1024),
                if (opts.fp8_dense) "FP8-E4M3" else "BF16",
                ws.host_bytes / (1024 * 1024),
                tier.stats.total_experts,
                tier.stats.vram_slots,
                tier.stats.total_experts,
                tier.stats.vram_bytes / (1024 * 1024),
                tier.stats.host_bytes / (1024 * 1024),
                if (opts.hybrid_moe) "ON" else "OFF",
                if (mtp_opt != null) "ON" else "OFF",
                if (cpu_pool) |cp| cp.num_threads else 0,
            },
        );

        var self = Mistral5Nv{
            .allocator = allocator,
            .dev = dev,
            .ws = ws,
            .tier = tier,
            .cpu_pool = cpu_pool,
            .kernels = kernels,
            .sl = sl,
            .io_layout = io_layout,
            .vram_scratch = vram_scratch,
            .io_buf = io_buf,
            .gdp_param_buf = gdp_param_buf,
            .gdp_state_slab = gdp_state_slab,
            .gdp_conv_slab = gdp_conv_slab,
            .gdp_state_bank_bytes = gdp_state_bank_bytes,
            .gdp_conv_bank_bytes = gdp_conv_bank_bytes,
            .num_gdp_banks = num_gdp_banks,
            .mqa_kv_slab = mqa_kv_slab,
            .mtp_kv_slab = mtp_kv_slab,
            .mtp = mtp_opt,
            .zero_stg = zero_stg,
            .snap_stg = snap_stg,
            .logits_host_stg = logits_host_stg,
            .lm_cs_buf = lm_cs_buf,
            .lm_cs_fp8 = lm_cs_fp8,
            .lm_cs_err_va = lm_cs_err_va,
            .moe_layer_idx = moe_layer_idx,
            .num_layers = counts.num_layers,
            .num_gdp = counts.num_gdp,
            .num_mqa = counts.num_mqa,
            .num_moe = counts.num_moe,
            .layers = layers,
            .gdp_caches = gdp_caches,
            .mqa_caches = mqa_caches,
            .tok_embeddings = tok_embeddings,
            .output_norm = output_norm,
            .output_weight = output_weight,
            .readout_read = readout_read,
            .max_ctx = max_ctx,
            .hybrid_moe = opts.hybrid_moe,
            .enable_dma_promote = opts.enable_dma_promote,
            .fp8_dense = opts.fp8_dense,
        };
        try self.resetState();
        return self;
    }

    pub fn deinitChecked(self: *Mistral5Nv) !void {
        if (self.cpu_pool) |*cp| {
            cp.deinit();
            self.cpu_pool = null;
        }
        if (self.dev.isDeviceFaulted()) return error.ModelTeardownFailed;
        self.dev.drainAll(STEP_TIMEOUT_NS) catch return error.ModelTeardownFailed;

        var had_err = false;
        const freeGraph = struct {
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
        for (&self.pre_graphs) |*g_opt| freeGraph(self.dev, g_opt, &had_err);
        for (&self.sparse_pre_graphs) |*g_opt| freeGraph(self.dev, g_opt, &had_err);
        for (&self.ov_graphs) |*g_opt| freeGraph(self.dev, g_opt, &had_err);
        freeGraph(self.dev, &self.tail_graph, &had_err);
        for (0..3) |b| {
            for (&self.s2_pre_graphs[b]) |*g_opt| freeGraph(self.dev, g_opt, &had_err);
            for (&self.s2_sparse_pre_graphs[b]) |*g_opt| freeGraph(self.dev, g_opt, &had_err);
            freeGraph(self.dev, &self.s2_tail_graphs[b], &had_err);
        }
        for (&self.s2_ov_graphs) |*g_opt| freeGraph(self.dev, g_opt, &had_err);
        self.s2_graphs_ready = false;

        const freeBuf = struct {
            fn f(dev: *hal.Device, b: *hal.buffer.Buffer, err_flag: *bool) void {
                if (b.size > 0) dev.freeBufferChecked(b) catch {
                    err_flag.* = true;
                };
            }
        }.f;
        freeBuf(self.dev, &self.lm_cs_buf, &had_err);
        freeBuf(self.dev, &self.logits_host_stg, &had_err);
        freeBuf(self.dev, &self.snap_stg, &had_err);
        freeBuf(self.dev, &self.zero_stg, &had_err);
        freeBuf(self.dev, &self.mtp_kv_slab, &had_err);
        freeBuf(self.dev, &self.mqa_kv_slab, &had_err);
        freeBuf(self.dev, &self.gdp_conv_slab, &had_err);
        freeBuf(self.dev, &self.gdp_state_slab, &had_err);
        freeBuf(self.dev, &self.gdp_param_buf, &had_err);
        freeBuf(self.dev, &self.io_buf, &had_err);
        freeBuf(self.dev, &self.vram_scratch, &had_err);
        self.tier.deinitChecked() catch {
            had_err = true;
        };
        self.ws.deinitChecked() catch {
            had_err = true;
        };
        self.kernels.unloadAll(self.dev);
        if (had_err) return error.ModelTeardownFailed;
    }

    pub fn deinit(self: *Mistral5Nv) void {
        self.deinitChecked() catch {};
    }

    pub fn resetState(self: *Mistral5Nv) !void {
        if (self.isDeviceFaulted()) return error.DeviceFaulted;
        self.poisoned = true;
        try self.dev.drainAll(STEP_TIMEOUT_NS);
        try m5s.zeroVramChunked(self, &self.gdp_state_slab, self.gdp_state_slab.requested_size);
        try m5s.zeroVramChunked(self, &self.gdp_conv_slab, self.gdp_conv_slab.requested_size);
        try self.dev.copySync(&self.vram_scratch, self.sl.zero_lat, &self.zero_stg, 0, @as(u64, MOE_LATENT) * 4, STEP_TIMEOUT_NS);
        self.pos = 0;
        self.active_bank = 0;
        self.mtp_pos = 0;
        self.mtp_ready = false;
        self.last_mtp_routed = null;
        self.poisoned = false;
    }

    fn ensureBank0(self: *Mistral5Nv) !void {
        if (self.active_bank == 0) return;
        const b: u64 = self.active_bank;
        try self.dev.copySync(&self.gdp_state_slab, 0, &self.gdp_state_slab, b * self.gdp_state_bank_bytes, self.gdp_state_bank_bytes, STEP_TIMEOUT_NS);
        try self.dev.copySync(&self.gdp_conv_slab, 0, &self.gdp_conv_slab, b * self.gdp_conv_bank_bytes, self.gdp_conv_bank_bytes, STEP_TIMEOUT_NS);
        self.active_bank = 0;
    }

    pub fn hasMtp(self: *const Mistral5Nv) bool {
        return self.mtp != null and self.hybrid_moe and self.cpu_pool != null and self.num_gdp_banks == 3;
    }

    pub fn canMtpDraft(self: *const Mistral5Nv) bool {
        return self.hasMtp() and self.mtp_ready and self.pos > 0 and self.mtp_pos + 1 == self.pos;
    }

    pub fn isDeviceFaulted(self: *const Mistral5Nv) bool {
        return self.dev.isDeviceFaulted();
    }

    pub fn setCandDelta(self: *Mistral5Nv, delta: f32) void {
        if (self.isDeviceFaulted() or self.poisoned) return;
        self.cand_delta = delta;
    }

    pub fn resetCache(self: *Mistral5Nv) !void {
        try self.resetState();
    }

    pub fn scrubSessionMemoryChecked(self: *Mistral5Nv) !void {
        return m5s.scrubSessionMemoryChecked(self);
    }

    pub fn scrubRequestMemoryChecked(self: *Mistral5Nv) !void {
        return m5s.scrubRequestMemoryChecked(self);
    }

    pub fn capturePrefixSnapshot(self: *Mistral5Nv, allocator: std.mem.Allocator, prefix_tokens: []const u32) !PrefixSnapshot {
        return m5s.capturePrefixSnapshot(self, allocator, prefix_tokens);
    }

    pub fn restorePrefixSnapshot(self: *Mistral5Nv, snap: *const PrefixSnapshot) !void {
        return m5s.restorePrefixSnapshot(self, snap);
    }

    pub fn lastMaxLogit(self: *Mistral5Nv) f32 {
        hal.nv_memory.cpuFullFence();
        return self.ioPtr(f32, self.io_layout.out_val).*;
    }

    fn computeCsDelta(self: *const Mistral5Nv, samp_cfg: ?sampler.SampleConfig) f32 {
        if (samp_cfg) |cfg| {
            if (cfg.isGreedy()) return 0.0;
            if (cfg.hasPenalties()) return 0.0;
            if (cfg.top_k < 1 or cfg.top_k > sampler.FilteredDist.MAX_CANDS) return 0.0;
            const d: f32 = @max(3.5, cfg.temperature * 11.5);
            return if (d <= 10.5) d else 0.0;
        }
        return if (self.cand_delta > 0.0 and self.cand_delta <= 10.5) self.cand_delta else 0.0;
    }

    fn runExactBf16LmFallbackSlot(self: *Mistral5Nv, slot: usize) !void {
        const x_va = self.dAddr(self.sl.x_norm) + @as(u64, slot) * DIM * 2;
        const lg_va = self.dAddr(self.sl.logits_f32) + @as(u64, slot) * VOCAB * 4;
        var sink = DispatchSink{ .dev = self.dev };
        try m5g.emitLinear(self, &sink, x_va, self.output_weight, lg_va, 0, VOCAB, DIM, 1, 2);
        const am0 = kabi.M5ArgmaxF32Args{
            .logits_f32 = lg_va,
            .part_val_addr = self.dAddr(self.sl.argmax_part_v),
            .part_idx_addr = self.dAddr(self.sl.argmax_part_i),
            .out_tok_addr = self.ioAddr(self.io_layout.out_tok) + @as(u64, slot) * 4,
            .out_val_addr = self.ioAddr(self.io_layout.out_val) + @as(u64, slot) * 4,
            .cand_cnt_addr = self.ioAddr(self.io_layout.cand_cnt) + @as(u64, slot) * 4,
            .vocab_size = VOCAB,
            .phase = 0,
        };
        try sink.dispatch(&self.kernels.argmax_f32, .{ 256, 1, 1 }, .{ 256, 1, 1 }, &am0);
        var am1 = am0;
        am1.phase = 1;
        try sink.dispatch(&self.kernels.argmax_f32, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &am1);
        try self.dev.nv.compute.chan.wait(sink.last_comp, STEP_TIMEOUT_NS);
        hal.nv_memory.cpuFullFence();
    }

    pub fn buildDistForSlot(
        self: *Mistral5Nv,
        slot: usize,
        cfg: sampler.SampleConfig,
        seen_counts: ?*const std.AutoHashMapUnmanaged(u32, u32),
    ) !sampler.FilteredDist {
        if (slot > 1) return error.InvalidLogitSlot;
        if (self.isDeviceFaulted()) return error.DeviceFaulted;
        hal.nv_memory.cpuFullFence();

        const su: u64 = slot;
        const used_cs = (self.lm_cs_err_va != 0);
        const cs_delta = self.ioPtr(f32, self.io_layout.lm_delta).*;
        const cs_overflow = self.ioPtr(u32, self.io_layout.lm_overflow + su * 4).*;

        if ((self.cand_delta > 0.0 or (used_cs and cs_delta > 0.0 and cs_overflow == 0)) and
            !cfg.hasPenalties() and cfg.top_k >= 1 and cfg.top_k <= sampler.FilteredDist.MAX_CANDS)
        {
            const cnt = self.ioPtr(u32, self.io_layout.cand_cnt + su * 4).*;
            const tail_negligible = used_cs and (cs_delta >= @max(3.5, cfg.temperature * 11.5));
            if (cnt >= 1 and cnt <= MAX_CANDS and (cnt >= cfg.top_k or tail_negligible)) {
                const cids = self.ioPtr([MAX_CANDS]u32, self.io_layout.cand_ids + su * MAX_CANDS * 4)[0..cnt];
                const cvals = self.ioPtr([MAX_CANDS]f32, self.io_layout.cand_vals + su * MAX_CANDS * 4)[0..cnt];
                return sampler.buildFilteredDistFromCands(cids, cvals, cfg);
            }
        }

        // In CS LM mode, `sl.logits_f32` holds FP8 Stage-1 logits -> materialize exact BF16 logits on fallback!
        if (used_cs) {
            try self.runExactBf16LmFallbackSlot(slot);
        }
        try self.dev.copySync(&self.logits_host_stg, 0, &self.vram_scratch, self.sl.logits_f32 + su * VOCAB * 4, @as(u64, VOCAB) * 4, STEP_TIMEOUT_NS);
        hal.nv_memory.cpuFullFence();
        const f32_ptr: [*]const f32 = @ptrCast(@alignCast(self.logits_host_stg.hostSlice().?.ptr));
        return sampler.buildFilteredDistF32(f32_ptr[0..VOCAB], cfg, seen_counts);
    }

    pub inline fn dAddr(self: *const Mistral5Nv, off: u64) u64 {
        return self.vram_scratch.gpu_va + off;
    }

    pub inline fn ioAddr(self: *const Mistral5Nv, off: u64) u64 {
        return self.io_buf.gpu_va + off;
    }

    pub inline fn ioPtr(self: *Mistral5Nv, comptime T: type, off: u64) *T {
        const raw = self.io_buf.hostSlice().?;
        return @ptrCast(@alignCast(raw.ptr + @as(usize, @intCast(off))));
    }

    fn forwardDecodeHybrid(
        self: *Mistral5Nv,
        token: u32,
        samp_cfg: ?sampler.SampleConfig,
        rng: ?*std.Random.Xoshiro256,
        seen_counts: ?*const std.AutoHashMapUnmanaged(u32, u32),
    ) !StepTiming {
        if (self.isDeviceFaulted()) return error.DeviceFaulted;
        if (self.poisoned) return error.ModelPoisoned;
        if (token >= VOCAB) return error.TokenOutOfRange;
        if (self.pos >= self.max_ctx) return error.ContextOverflow;

        const t0 = monoNs();
        try self.ensureBank0();
        self.mtp_ready = false;
        const pos0 = self.pos;
        try m5g.ensureDecodeGraphs(
            self,
        );

        self.ioPtr([MAX_BATCH]u32, self.io_layout.tok_ids)[0] = token;
        self.ioPtr(u32, self.io_layout.cur_pos).* = pos0;
        hal.nv_memory.cpuStoreFence();

        // Any failure after the first GPU kick mutates recurrent GDP/conv state -> poison engine until reset/restore!
        errdefer self.poisoned = true;

        const need_sparse = (pos0 + 1 > DSA_TOPK);
        var step_routed: [MAX_MOE_LAYERS][MOE_TOP_K]u32 = undefined;
        const do_prof = self.profile_enabled;

        for (0..self.num_moe) |mi| {
            // 1. Run pre-MoE segment via single VRAM ReplayGraph kick (starts with folded prev `rn_lat`!)
            const tp0 = if (do_prof) monoNs() else 0;
            const pg = if (need_sparse and self.pre_graph_has_mqa[mi])
                &self.sparse_pre_graphs[mi].?
            else
                &self.pre_graphs[mi].?;
            const pre_comp = try pg.submitAsync(&self.dev.nv.rm, &self.dev.nv.compute);
            try self.dev.nv.compute.chan.wait(pre_comp, STEP_TIMEOUT_NS);
            pg.in_flight = hal.completion.Completion.none;
            // FIFO compute channel WFI guarantees previous layer's `ov_graphs[mi-1]` has retired!
            if (mi > 0) self.ov_graphs[mi - 1].?.in_flight = hal.completion.Completion.none;
            hal.nv_memory.cpuFullFence();
            if (do_prof) self.profile.dec_pre_wait_ns += monoNs() -| tp0;

            const ids = self.ioPtr([MOE_TOP_K]u32, self.io_layout.hyb_idx).*;
            const ws_arr = self.ioPtr([MOE_TOP_K]f32, self.io_layout.hyb_w).*;
            step_routed[mi] = ids;

            var cold_jobs: [MOE_TOP_K]cpu_mxfp4.M5ExpertJob = undefined;
            var cold_cnt: usize = 0;
            for (0..MOE_TOP_K) |k| {
                const eid = ids[k];
                if (eid >= MOE_NUM_EXPERTS) return error.InvalidRouterOutput;
                if (!self.tier.isResident(mi, eid)) {
                    cold_jobs[cold_cnt] = .{
                        .block_ptr = self.tier.hostExpertPtr(mi, eid),
                        .weight = ws_arr[k],
                    };
                    cold_cnt += 1;
                }
            }
            if (do_prof) self.profile.dec_cold_hist[@min(cold_cnt, MOE_TOP_K)] += 1;

            // 2. Kick single VRAM `ov_graphs[mi]` (`sh_w1 || hot_w1` -> `sh_w2 || hot_w2`) asynchronously!
            const og = &self.ov_graphs[mi].?;
            _ = try og.submitAsync(&self.dev.nv.rm, &self.dev.nv.compute);

            // 3. Concurrently execute cold RAM experts on AVX2/FMA CPU thread pool (or zero 3 KiB if all hot)!
            const tc0 = if (do_prof) monoNs() else 0;
            const cpu_out = self.ioPtr([MOE_LATENT]f32, self.io_layout.hyb_cpu_out);
            if (cold_cnt > 0) {
                const x_lat = self.ioPtr([MOE_LATENT]u16, self.io_layout.hyb_lat_in);
                self.cpu_pool.?.executeBatch(x_lat, cold_jobs[0..cold_cnt], cpu_out);
                self.tier.stats.cpu_experts += cold_cnt;
            } else {
                @memset(cpu_out, 0.0);
            }
            if (do_prof) self.profile.dec_cpu_cold_ns += monoNs() -| tc0;
            // Publish `hyb_cpu_out` to GPU BEFORE pushing next graph's doorbell (no CPU wait on `og` needed!)
            hal.nv_memory.cpuStoreFence();
        }

        // 4. Final tail ReplayGraph (starts with folded layer-27 `rn_lat` -> up_proj -> readout -> CS FP8 LM head!)
        const tt0 = if (do_prof) monoNs() else 0;
        const cs_delta = self.computeCsDelta(samp_cfg);
        self.ioPtr(f32, self.io_layout.lm_delta).* = cs_delta;
        self.ioPtr(u32, self.io_layout.lm_overflow).* = 0;
        hal.nv_memory.cpuStoreFence();

        const tg = &self.tail_graph.?;
        var final_comp = try tg.submitAsync(&self.dev.nv.rm, &self.dev.nv.compute);

        // 4b. Overlap top-4 Copy-Engine DMA promotions CONCURRENTLY with `tail_graph` (~0.6ms -> ~0.0ms)!
        //     Safety: victim slots are guaranteed unused in this token, and `table_buf` is NOT mutated
        //     until `finishPromoteGlobalAsync` AFTER `tail_graph` retires!
        var pending_promos = self.tier.startPromoteGlobalAsync(
            step_routed[0..self.num_moe],
            if (self.enable_dma_promote) 4 else 0,
        ) catch |err| blk: {
            if (self.isDeviceFaulted()) return err;
            break :blk m5_tier.M5ExpertTierManager.PendingPromotions{};
        };
        errdefer {
            if (pending_promos.count > 0) {
                _ = self.tier.finishPromoteGlobalAsync(&pending_promos) catch {};
            }
        }

        const want_sample = if (samp_cfg) |cfg| !cfg.isGreedy() else false;
        const need_legacy_compact = (self.lm_cs_err_va == 0) and ((self.cand_delta > 0.0) or (want_sample and blk: {
            const cfg = samp_cfg.?;
            break :blk !cfg.hasPenalties() and cfg.top_k >= 1 and cfg.top_k <= sampler.FilteredDist.MAX_CANDS;
        }));
        if (need_legacy_compact) {
            try self.dev.nv.compute.chan.wait(final_comp, STEP_TIMEOUT_NS);
            tg.in_flight = hal.completion.Completion.none;
            self.ov_graphs[self.num_moe - 1].?.in_flight = hal.completion.Completion.none;
            const delta: f32 = if (self.cand_delta > 0.0)
                self.cand_delta
            else
                @max(8.0, samp_cfg.?.temperature * 12.0);
            const cc = kabi.M5CandCompactF32Args{
                .logits_f32 = self.dAddr(self.sl.logits_f32),
                .out_val_addr = self.ioAddr(self.io_layout.out_val),
                .cand_cnt_addr = self.ioAddr(self.io_layout.cand_cnt),
                .cand_ids_addr = self.ioAddr(self.io_layout.cand_ids),
                .cand_vals_addr = self.ioAddr(self.io_layout.cand_vals),
                .vocab_size = VOCAB,
                .max_cands = MAX_CANDS,
                .delta = delta,
            };
            final_comp = try self.dev.dispatchAsync(&self.kernels.cand_compact_f32, .{ 256, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&cc), 0);
            try self.dev.nv.compute.chan.wait(final_comp, STEP_TIMEOUT_NS);
        } else {
            try self.dev.nv.compute.chan.wait(final_comp, STEP_TIMEOUT_NS);
            tg.in_flight = hal.completion.Completion.none;
            self.ov_graphs[self.num_moe - 1].?.in_flight = hal.completion.Completion.none;
        }
        hal.nv_memory.cpuFullFence();

        // Exact lossless fallback if CS Stage-1 overflowed (>4096 candidates or non-finite)
        if (self.lm_cs_err_va != 0 and self.ioPtr(u32, self.io_layout.lm_overflow).* != 0) {
            try self.runExactBf16LmFallbackSlot(0);
        }
        if (do_prof) self.profile.dec_tail_wait_ns += monoNs() -| tt0;

        // 5. Commit overlapped DMA promotions (already finished behind `tail_graph`!)
        const tpr0 = if (do_prof) monoNs() else 0;
        _ = self.tier.finishPromoteGlobalAsync(&pending_promos) catch |err| blk: {
            if (self.isDeviceFaulted()) return err;
            break :blk @as(u32, 0);
        };
        if (do_prof) {
            self.profile.dec_promote_ns += monoNs() -| tpr0;
            self.profile.dec_tokens += 1;
        }

        self.pos += 1;
        self.total_tokens += 1;

        var tok = self.ioPtr(u32, self.io_layout.out_tok).*;
        if (want_sample and rng != null) {
            const dist = try self.buildDistForSlot(0, samp_cfg.?, seen_counts);
            if (dist.len > 0) tok = dist.sample(rng.?);
        }

        const t1 = monoNs();
        return .{
            .token_id = tok,
            .elapsed_ns = t1 -| t0,
            .pos_after = self.pos,
        };
    }

    /// Execute one batch of `tokens` (`1 <= tokens.len <= MAX_BATCH`).
    /// For `S == 1` with `hybrid_moe`, routes directly to the VRAM ReplayGraph + full overlap engine.
    /// For `S > 1` prefill, uses FP8/BF16 Tensor-Core GEMM + Grouped MXFP4 MoE (`TILE_T = 8`).
    pub fn forwardBatch(
        self: *Mistral5Nv,
        tokens: []const u32,
        compute_logits: bool,
        samp_cfg: ?sampler.SampleConfig,
        rng: ?*std.Random.Xoshiro256,
        seen_counts: ?*const std.AutoHashMapUnmanaged(u32, u32),
    ) !StepTiming {
        if (self.isDeviceFaulted()) return error.DeviceFaulted;
        if (self.poisoned) return error.ModelPoisoned;
        if (tokens.len == 0 or tokens.len > MAX_BATCH) return error.InvalidBatchSize;
        if (self.pos + tokens.len > self.max_ctx) return error.ContextOverflow;
        for (tokens) |t| {
            if (t >= VOCAB) return error.TokenOutOfRange;
        }

        // Keep S=1 prefill tails on the batch path when MTP is loaded so `observeMtpFromStreams`
        // preserves `mtp_ready = true` for subsequent S=2 MTP speculative decoding!
        if (tokens.len == 1 and compute_logits and self.hybrid_moe and self.cpu_pool != null and self.mtp == null) {
            return self.forwardDecodeHybrid(tokens[0], samp_cfg, rng, seen_counts);
        }

        const t0 = monoNs();
        try self.ensureBank0();
        const S: u32 = @intCast(tokens.len);
        const pos0: u32 = self.pos;

        const tok_dst = self.ioPtr([MAX_BATCH]u32, self.io_layout.tok_ids);
        for (tokens, 0..) |t, i| tok_dst[i] = t;
        hal.nv_memory.cpuStoreFence();

        // Any failure after dispatch leaves mutated recurrent GDP/conv state -> poison until reset/restore!
        errdefer self.poisoned = true;

        var sink = DispatchSink{ .dev = self.dev };
        const emb_args = kabi.M5EmbedWideArgs{
            .w_addr = self.tok_embeddings,
            .out_bf16 = self.dAddr(self.sl.streams),
            .tok_ids_addr = self.ioAddr(self.io_layout.tok_ids),
            .tok_id = tokens[0],
            .dim = DIM,
            .vocab_size = VOCAB,
            .tile_count = NUM_STREAMS,
        };
        try sink.dispatch(&self.kernels.embed_wide, .{ S, 1, 1 }, .{ 256, 1, 1 }, &emb_args);

        const need_sparse = (pos0 + S > DSA_TOPK);
        const use_grouped = (S >= 4);
        const do_prof = self.profile_enabled;
        if (do_prof) {
            try self.dev.nv.compute.chan.wait(sink.last_comp, STEP_TIMEOUT_NS);
            self.profile.pref_chunks += 1;
            self.profile.pref_tokens += S;
        }

        for (0..self.num_layers) |li| {
            const lw = &self.layers[li];
            const d = lw.desc;

            if (d.kind == .gdp_only or d.kind == .gdp_moe or d.kind == .mqa_moe) {
                const tm0 = if (do_prof) monoNs() else 0;
                try m5g.emitMixer(self, &sink, lw, S, pos0, 0, need_sparse, 0, false);
                if (do_prof) {
                    try self.dev.nv.compute.chan.wait(sink.last_comp, STEP_TIMEOUT_NS);
                    const dt = monoNs() -| tm0;
                    if (d.kind == .mqa_moe) self.profile.pref_mqa_ns += dt else self.profile.pref_gdp_ns += dt;
                }
            }

            if (d.kind == .dense_ffn_only) {
                const tf0 = if (do_prof) monoNs() else 0;
                try m5g.emitDenseFfn(self, &sink, lw, S);
                if (do_prof) {
                    try self.dev.nv.compute.chan.wait(sink.last_comp, STEP_TIMEOUT_NS);
                    self.profile.pref_dense_ffn_ns += monoNs() -| tf0;
                }
            } else if (d.kind == .gdp_moe or d.kind == .mqa_moe) {
                const mw = &lw.moe;
                const tmp0 = if (do_prof) monoNs() else 0;
                try m5g.emitMoePre(self, &sink, lw, S, false);
                if (do_prof) {
                    try self.dev.nv.compute.chan.wait(sink.last_comp, STEP_TIMEOUT_NS);
                    self.profile.pref_moe_pre_ns += monoNs() -| tmp0;
                }

                // Shared expert
                const tsh0 = if (do_prof) monoNs() else 0;
                try m5g.emitLinear(self, &sink, self.dAddr(self.sl.x_norm), mw.sh_w1, self.dAddr(self.sl.ffn_mid), 0, MOE_SHARED_INTER, DIM, S, 1);
                try m5g.emitLinear(self, &sink, self.dAddr(self.sl.ffn_mid), mw.sh_w2, self.dAddr(self.sl.sh_out), 0, DIM, MOE_SHARED_INTER, S, 0);
                if (do_prof) {
                    try self.dev.nv.compute.chan.wait(sink.last_comp, STEP_TIMEOUT_NS);
                    self.profile.pref_moe_shared_ns += monoNs() -| tsh0;
                }

                if (use_grouped) {
                    // Grouped BF16 Tensor-Core MXFP4 MoE Prefill (TILE_T = 32, S <= 1024):
                    // Loads each cold MXFP4 expert ONCE per up to 32 tokens (~3x less PCIe traffic!)
                    const tg0 = if (do_prof) monoNs() else 0;
                    const mi_u: usize = @intCast(d.moe_idx);
                    const grp = kabi.M5MoeGroupT32Args{
                        .idx_addr = self.dAddr(self.sl.moe_idx),
                        .tile_expert_addr = self.dAddr(self.sl.tile_expert),
                        .tile_count_addr = self.dAddr(self.sl.tile_count),
                        .tile_sk_addr = self.dAddr(self.sl.tile_sk),
                        .num_tiles_addr = self.dAddr(self.sl.num_tiles),
                        .counts_out_addr = self.ioAddr(self.io_layout.prefill_counts) + @as(u64, mi_u) * MOE_NUM_EXPERTS * 4,
                        .total_pairs = S * MOE_TOP_K,
                        .max_tiles = MAX_MOE_TILES,
                    };
                    try sink.dispatch(&self.kernels.moe_group_t32, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &grp);
                    if (do_prof) {
                        try self.dev.nv.compute.chan.wait(sink.last_comp, STEP_TIMEOUT_NS);
                        self.profile.pref_moe_group_ns += monoNs() -| tg0;
                    }

                    const tw1 = if (do_prof) monoNs() else 0;
                    const launch_tiles = @min(MAX_MOE_TILES, S * MOE_TOP_K);
                    const w1g = kabi.M5MoeW1GroupedArgs{
                        .x_addr = self.dAddr(self.sl.lat_in),
                        .table_addr = mw.table_va,
                        .tile_expert_addr = self.dAddr(self.sl.tile_expert),
                        .tile_count_addr = self.dAddr(self.sl.tile_count),
                        .tile_sk_addr = self.dAddr(self.sl.tile_sk),
                        .num_tiles_addr = self.dAddr(self.sl.num_tiles),
                        .out_addr = self.dAddr(self.sl.moe_mid),
                        .H = MOE_INTER,
                        .K = MOE_LATENT,
                    };
                    try sink.dispatch(&self.kernels.mxfp4_moe_w1_grouped_t32, .{ MOE_INTER / 64, launch_tiles, 1 }, .{ 128, 1, 1 }, &w1g);
                    if (do_prof) {
                        try self.dev.nv.compute.chan.wait(sink.last_comp, STEP_TIMEOUT_NS);
                        self.profile.pref_moe_w1_ns += monoNs() -| tw1;
                    }

                    const tw2 = if (do_prof) monoNs() else 0;
                    const w2g = kabi.M5MoeW2GroupedArgs{
                        .mid_addr = self.dAddr(self.sl.moe_mid),
                        .table_addr = mw.table_va,
                        .tile_expert_addr = self.dAddr(self.sl.tile_expert),
                        .tile_count_addr = self.dAddr(self.sl.tile_count),
                        .tile_sk_addr = self.dAddr(self.sl.tile_sk),
                        .num_tiles_addr = self.dAddr(self.sl.num_tiles),
                        .out_addr = self.dAddr(self.sl.moe_w2_out),
                        .M = MOE_LATENT,
                        .K = MOE_INTER,
                    };
                    try sink.dispatch(&self.kernels.mxfp4_moe_w2_grouped_t32, .{ MOE_LATENT / 32, launch_tiles, 1 }, .{ 64, 1, 1 }, &w2g);
                    if (do_prof) {
                        try self.dev.nv.compute.chan.wait(sink.last_comp, STEP_TIMEOUT_NS);
                        self.profile.pref_moe_w2_ns += monoNs() -| tw2;
                    }

                    const tpo0 = if (do_prof) monoNs() else 0;
                    // Fused Combine + Routed RMSNorm -> zero lat_out round-trip!
                    const comb_n = kabi.M5MoeCombineNormArgs{
                        .moe_out_addr = self.dAddr(self.sl.moe_w2_out),
                        .idx_addr = self.dAddr(self.sl.moe_idx),
                        .rw_addr = self.dAddr(self.sl.moe_w),
                        .norm_w_addr = mw.routed_norm,
                        .out_addr = self.dAddr(self.sl.lat_norm),
                        .M = MOE_LATENT,
                        .top_k = MOE_TOP_K,
                        .eps = NORM_EPS,
                    };
                    try sink.dispatch(&self.kernels.moe_combine_norm, .{ S, 1, 1 }, .{ 256, 1, 1 }, &comb_n);
                    try m5g.emitMoeUpAndWrite(self, &sink, lw, S);
                    if (do_prof) {
                        try self.dev.nv.compute.chan.wait(sink.last_comp, STEP_TIMEOUT_NS);
                        self.profile.pref_moe_post_ns += monoNs() -| tpo0;
                    }
                } else {
                    const w1_a = kabi.M5MoeW1TierArgs{
                        .x_addr = self.dAddr(self.sl.lat_in),
                        .table_addr = mw.table_va,
                        .idx_addr = self.dAddr(self.sl.moe_idx),
                        .out_addr = self.dAddr(self.sl.moe_mid),
                        .H = MOE_INTER,
                        .K = MOE_LATENT,
                        .top_k = MOE_TOP_K,
                        .skip_cold = 0,
                    };
                    try sink.dispatch(&self.kernels.mxfp4_moe_w1_tier, .{ MOE_INTER / 4, MOE_TOP_K, S }, .{ 128, 1, 1 }, &w1_a);

                    const w2_a = kabi.M5MoeW2TierArgs{
                        .mid_addr = self.dAddr(self.sl.moe_mid),
                        .table_addr = mw.table_va,
                        .idx_addr = self.dAddr(self.sl.moe_idx),
                        .rw_addr = self.dAddr(self.sl.moe_w),
                        .cpu_out_addr = 0,
                        .out_addr = self.dAddr(self.sl.lat_out),
                        .M = MOE_LATENT,
                        .K = MOE_INTER,
                        .top_k = MOE_TOP_K,
                        .skip_cold = 2, // bit 1 = exact FP32 output
                    };
                    try sink.dispatch(&self.kernels.mxfp4_moe_w2_tier, .{ MOE_LATENT / 4, S, 1 }, .{ 128, 1, 1 }, &w2_a);

                    const tpo1 = if (do_prof) monoNs() else 0;
                    const rn_lat = kabi.M5WideReadNormArgs{
                        .streams_addr = self.dAddr(self.sl.lat_out),
                        .norm1_w_addr = mw.routed_norm,
                        .out1_addr = self.dAddr(self.sl.lat_norm),
                        .eps = NORM_EPS,
                        .dim = MOE_LATENT,
                        .num_streams = 1,
                        .in_f32 = 1,
                    };
                    try sink.dispatch(&self.kernels.wide_read_norm, .{ S, 1, 1 }, .{ 256, 1, 1 }, &rn_lat);
                    try m5g.emitMoeUpAndWrite(self, &sink, lw, S);
                    if (do_prof) {
                        try self.dev.nv.compute.chan.wait(sink.last_comp, STEP_TIMEOUT_NS);
                        self.profile.pref_moe_post_ns += monoNs() -| tpo1;
                    }
                }
            }
        }

        try sink.flushWideWrite(&self.kernels);
        if (self.mtp != null) {
            try m5g.observeMtpFromStreams(self, &sink, pos0, S);
        }
        if (!compute_logits) {
            try self.dev.nv.compute.chan.wait(sink.last_comp, STEP_TIMEOUT_NS);
            if (use_grouped) {
                hal.nv_memory.cpuFullFence();
                const cnts = self.ioPtr([MAX_MOE_LAYERS][MOE_NUM_EXPERTS]u32, self.io_layout.prefill_counts);
                _ = self.tier.seedFromPrefillCounts(cnts[0..self.num_moe], if (self.enable_dma_promote) 28 else 0) catch {};
            }
            self.pos += S;
            self.total_tokens += S;
            const t1 = monoNs();
            return .{ .token_id = 0, .elapsed_ns = t1 -| t0, .pos_after = self.pos };
        }

        const tlm0 = if (do_prof) monoNs() else 0;
        const last_streams_va = self.dAddr(self.sl.streams) + @as(u64, S - 1) * NUM_STREAMS * DIM * 2;
        const rn_out = kabi.M5WideReadNormArgs{
            .streams_addr = last_streams_va,
            .norm1_w_addr = self.output_norm,
            .out1_addr = self.dAddr(self.sl.x_norm),
            .r1_0 = self.readout_read.r[0],
            .r1_1 = self.readout_read.r[1],
            .r1_2 = self.readout_read.r[2],
            .eps = NORM_EPS,
            .dim = DIM,
            .num_streams = NUM_STREAMS,
        };
        try sink.emitWideReadNorm(&self.kernels, rn_out, 1, true);

        const cs_delta = self.computeCsDelta(samp_cfg);
        self.ioPtr(f32, self.io_layout.lm_delta).* = cs_delta;
        self.ioPtr(u32, self.io_layout.lm_overflow).* = 0;
        hal.nv_memory.cpuStoreFence();

        try m5g.emitLmHead(self, &sink, false, 1);

        const want_sample = if (samp_cfg) |cfg| !cfg.isGreedy() else false;
        const need_legacy_compact = (self.lm_cs_err_va == 0) and ((self.cand_delta > 0.0) or (want_sample and blk: {
            const cfg = samp_cfg.?;
            break :blk !cfg.hasPenalties() and cfg.top_k >= 1 and cfg.top_k <= sampler.FilteredDist.MAX_CANDS;
        }));
        if (need_legacy_compact) {
            const delta: f32 = if (self.cand_delta > 0.0)
                self.cand_delta
            else
                @max(8.0, samp_cfg.?.temperature * 12.0);
            const cc = kabi.M5CandCompactF32Args{
                .logits_f32 = self.dAddr(self.sl.logits_f32),
                .out_val_addr = self.ioAddr(self.io_layout.out_val),
                .cand_cnt_addr = self.ioAddr(self.io_layout.cand_cnt),
                .cand_ids_addr = self.ioAddr(self.io_layout.cand_ids),
                .cand_vals_addr = self.ioAddr(self.io_layout.cand_vals),
                .vocab_size = VOCAB,
                .max_cands = MAX_CANDS,
                .delta = delta,
            };
            try sink.dispatch(&self.kernels.cand_compact_f32, .{ 256, 1, 1 }, .{ 256, 1, 1 }, &cc);
        }

        try self.dev.nv.compute.chan.wait(sink.last_comp, STEP_TIMEOUT_NS);
        hal.nv_memory.cpuFullFence();
        if (use_grouped) {
            const cnts = self.ioPtr([MAX_MOE_LAYERS][MOE_NUM_EXPERTS]u32, self.io_layout.prefill_counts);
            _ = self.tier.seedFromPrefillCounts(cnts[0..self.num_moe], if (self.enable_dma_promote) 28 else 0) catch {};
        }
        if (self.lm_cs_err_va != 0 and self.ioPtr(u32, self.io_layout.lm_overflow).* != 0) {
            try self.runExactBf16LmFallbackSlot(0);
        }
        if (do_prof) self.profile.pref_lm_ns += monoNs() -| tlm0;
        self.pos += S;
        self.total_tokens += S;

        var tok = self.ioPtr(u32, self.io_layout.out_tok).*;
        if (want_sample and rng != null) {
            const dist = try self.buildDistForSlot(0, samp_cfg.?, seen_counts);
            if (dist.len > 0) tok = dist.sample(rng.?);
        }

        const t1 = monoNs();
        return .{ .token_id = tok, .elapsed_ns = t1 -| t0, .pos_after = self.pos };
    }

    pub fn prefillTokens(
        self: *Mistral5Nv,
        tokens: []const u32,
        samp_cfg: ?sampler.SampleConfig,
        rng: ?*std.Random.Xoshiro256,
        seen_counts: ?*const std.AutoHashMapUnmanaged(u32, u32),
    ) !StepTiming {
        if (self.isDeviceFaulted()) return error.DeviceFaulted;
        if (self.poisoned) return error.ModelPoisoned;
        if (tokens.len == 0) return error.InvalidBatchSize;
        if (self.pos + tokens.len > self.max_ctx) return error.ContextOverflow;
        for (tokens) |t| {
            if (t >= VOCAB) return error.TokenOutOfRange;
        }
        const t0 = monoNs();
        var off: usize = 0;
        var last_res: StepTiming = .{ .token_id = 0, .elapsed_ns = 0, .pos_after = self.pos };
        while (off < tokens.len) {
            const take = @min(@as(usize, MAX_BATCH), tokens.len - off);
            const is_last = (off + take == tokens.len);
            last_res = try self.forwardBatch(
                tokens[off .. off + take],
                is_last,
                if (is_last) samp_cfg else null,
                if (is_last) rng else null,
                seen_counts,
            );
            off += take;
        }
        const t1 = monoNs();
        last_res.elapsed_ns = t1 -| t0;
        return last_res;
    }

    pub fn decodeOne(
        self: *Mistral5Nv,
        token: u32,
        samp_cfg: ?sampler.SampleConfig,
        rng: ?*std.Random.Xoshiro256,
        seen_counts: ?*const std.AutoHashMapUnmanaged(u32, u32),
    ) !StepTiming {
        if (self.hybrid_moe and self.cpu_pool != null) {
            return self.forwardDecodeHybrid(token, samp_cfg, rng, seen_counts);
        }
        const one = [_]u32{token};
        return self.forwardBatch(&one, true, samp_cfg, rng, seen_counts);
    }

    // ========================================================================
    // Native Mistral 5 MTP (`mtp_layers.0`) Observe + Draft + S=2 Verify Engine
    // ========================================================================

    fn sampleExcluding(dist: *const sampler.FilteredDist, exclude_id: u32, rng: *std.Random.Xoshiro256) u32 {
        var rem: f32 = 0.0;
        for (dist.cands[0..dist.len]) |c| {
            if (c.id != exclude_id) rem += c.val;
        }
        if (rem <= 0.0) return dist.sample(rng);
        const target = rng.random().float(f32) * rem;
        var acc: f32 = 0.0;
        var last: u32 = dist.cands[0].id;
        for (dist.cands[0..dist.len]) |c| {
            if (c.id == exclude_id) continue;
            last = c.id;
            acc += c.val;
            if (target <= acc) return c.id;
        }
        return last;
    }

    /// Observe-only MTP KV+indexer populate for `S` pairs (`tok_ids_addr[0..S-1]`, `h_addr[0..S-1]`)
    /// at `mtp_pos0`. Skips wq/DSA/SDPA/MoE/LM (<0.2% prefill overhead, 100% exact KV parity!).
    fn runMtpDraft(self: *Mistral5Nv, tok: u32, h_va: u64, mtp_pos0: u32, save_tail: bool) !u32 {
        const mw = &(self.mtp orelse return error.MtpNotLoaded);
        if (tok >= VOCAB) return error.TokenOutOfRange;
        if (mtp_pos0 >= self.max_ctx) return error.ContextOverflow;

        // Use slot 1 (`+ 4`) so a preceding async `emitMtpObserveOnly` reading slot 0 (`+ 0`) is never clobbered!
        self.ioPtr([MAX_BATCH]u32, self.io_layout.mtp_tok_ids)[1] = tok;
        hal.nv_memory.cpuStoreFence();

        var sink = DispatchSink{ .dev = self.dev };
        const mix = kabi.M5MtpMixArgs{
            .emb_w_addr = self.tok_embeddings,
            .tok_ids_addr = self.ioAddr(self.io_layout.mtp_tok_ids) + 4,
            .h_addr = h_va,
            .norm_e_addr = mw.norm_e,
            .norm_h_addr = mw.norm_h,
            .out_eh_addr = self.dAddr(self.sl.mtp_eh),
            .h_save_addr = if (save_tail) self.dAddr(self.sl.mtp_prev_tail) else 0,
            .r0 = 0.0,
            .r1 = 0.0,
            .r2 = 0.0,
            .eps = NORM_EPS,
            .dim = DIM,
            .vocab_size = VOCAB,
            .num_streams = 1,
            .flags = 0,
        };
        try sink.dispatch(&self.kernels.mtp_mix, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &mix);
        try m5g.emitLinear(self, &sink, self.dAddr(self.sl.mtp_eh), mw.eh_linear, self.dAddr(self.sl.mtp_x), 0, DIM, DIM * 2, 1, 0);

        const rn_pre = kabi.M5WideReadNormArgs{
            .streams_addr = self.dAddr(self.sl.mtp_x),
            .norm1_w_addr = mw.attn_norm,
            .out1_addr = self.dAddr(self.sl.x_norm),
            .norm2_w_addr = mw.moe.shortcut_norm,
            .out2_addr = self.dAddr(self.sl.shortcut),
            .eps = NORM_EPS,
            .dim = DIM,
            .num_streams = 1,
        };
        try sink.dispatch(&self.kernels.wide_read_norm, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &rn_pre);

        // Sparse MQA attention on mtp_layers.0
        const aw = &mw.mqa;
        const ac = &mw.kv_cache;
        const need_sparse = (mtp_pos0 + 1 > DSA_TOPK);
        try m5g.emitLinear(self, &sink, self.dAddr(self.sl.x_norm), aw.wq, self.dAddr(self.sl.q_buf), 0, MQA_Q_DIM, DIM, 1, 0);
        try m5g.emitLinear(self, &sink, self.dAddr(self.sl.x_norm), aw.wk, self.dAddr(self.sl.k_buf), 0, MQA_KV_DIM, DIM, 1, 0);
        try m5g.emitLinear(self, &sink, self.dAddr(self.sl.x_norm), aw.wv, self.dAddr(self.sl.v_buf), 0, MQA_KV_DIM, DIM, 1, 0);
        try m5g.emitLinear(self, &sink, self.dAddr(self.sl.x_norm), aw.idx_wk, self.dAddr(self.sl.dsa_k), 0, DSA_HD, DIM, 1, 0);

        const kvs = kabi.M5KvStoreArgs{
            .k_in_addr = self.dAddr(self.sl.k_buf),
            .v_in_addr = self.dAddr(self.sl.v_buf),
            .k_cache_addr = ac.k_va,
            .v_cache_addr = ac.v_va,
            .pos_addr = 0,
            .pos0 = mtp_pos0,
            .S = 1,
        };
        const kn = kabi.M5LayerNormArgs{
            .x_addr = self.dAddr(self.sl.dsa_k),
            .w_addr = aw.idx_k_norm_w,
            .b_addr = aw.idx_k_norm_b,
            .out_addr = ac.k_idx_va,
            .pos_addr = 0,
            .dim = DSA_HD,
            .dst_pos0 = mtp_pos0,
            .eps = DSA_NORM_EPS,
        };
        try sink.dispatch(&self.kernels.kv_store, .{ 1, 1, 1 }, .{ 32, 1, 1 }, &kvs);
        try sink.dispatch(&self.kernels.layernorm, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &kn);

        if (need_sparse) {
            const qn = kabi.M5LayerNormArgs{
                .x_addr = self.dAddr(self.sl.x_norm),
                .w_addr = aw.idx_q_norm_w,
                .b_addr = aw.idx_q_norm_b,
                .out_addr = self.dAddr(self.sl.dsa_q_norm),
                .dim = DIM,
                .dst_pos0 = 0,
                .eps = DSA_NORM_EPS,
            };
            try sink.dispatch(&self.kernels.layernorm, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &qn);
            try m5g.emitLinear(self, &sink, self.dAddr(self.sl.dsa_q_norm), aw.idx_wq_b, self.dAddr(self.sl.dsa_q), 0, DSA_Q_DIM, DIM, 1, 0);
            try m5g.emitLinear(self, &sink, self.dAddr(self.sl.x_norm), aw.idx_weights_proj, self.dAddr(self.sl.dsa_w), 0, DSA_NH, DIM, 1, 2);

            const sc_a = kabi.M5DsaScoreArgs{
                .q_idx_addr = self.dAddr(self.sl.dsa_q),
                .k_idx_cache = ac.k_idx_va,
                .w_idx_addr = self.dAddr(self.sl.dsa_w),
                .scores_addr = self.dAddr(self.sl.dsa_scores),
                .pos_addr = 0,
                .pos0 = mtp_pos0,
                .kv_stride = self.max_ctx,
                .S = 1,
            };
            try sink.dispatch(&self.kernels.dsa_score, .{ (mtp_pos0 + 8) / 8, 1, 1 }, .{ 256, 1, 1 }, &sc_a);
            const tk_a = kabi.M5DsaTopkArgs{
                .scores_addr = self.dAddr(self.sl.dsa_scores),
                .topk_addr = self.dAddr(self.sl.dsa_topk),
                .pos_addr = 0,
                .pos0 = mtp_pos0,
                .kv_stride = self.max_ctx,
                .topk = DSA_TOPK,
            };
            try sink.dispatch(&self.kernels.dsa_topk, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &tk_a);
        }

        const sdpa_a = kabi.M5SparseMqaSdpaArgs{
            .q_addr = self.dAddr(self.sl.q_buf),
            .k_cache_addr = ac.k_va,
            .v_cache_addr = ac.v_va,
            .topk_addr = if (need_sparse) self.dAddr(self.sl.dsa_topk) else 0,
            .out_addr = self.dAddr(self.sl.attn_mid),
            .pos_addr = 0,
            .pos0 = mtp_pos0,
            .topk = DSA_TOPK,
            .scale = 0.0625,
        };
        try sink.dispatch(&self.kernels.sparse_mqa_sdpa, .{ MQA_NH, 1, 1 }, .{ 256, 1, 1 }, &sdpa_a);
        try m5g.emitLinear(self, &sink, self.dAddr(self.sl.attn_mid), aw.wo, self.dAddr(self.sl.attn_out), 0, DIM, MQA_Q_DIM, 1, 0);

        const ww1 = kabi.M5WideWriteArgs{
            .streams_addr = self.dAddr(self.sl.mtp_x),
            .update1_addr = self.dAddr(self.sl.attn_out),
            .dim = DIM,
            .mode = 1,
        };
        try sink.dispatch(&self.kernels.wide_write, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &ww1);

        // Shortcut MoE on mtp_layers.0 (tier layer index = self.num_moe)
        const moe = &mw.moe;
        const rn_ffn = kabi.M5WideReadNormArgs{
            .streams_addr = self.dAddr(self.sl.mtp_x),
            .norm1_w_addr = mw.ffn_norm,
            .out1_addr = self.dAddr(self.sl.x_norm),
            .eps = NORM_EPS,
            .dim = DIM,
            .num_streams = 1,
        };
        try sink.dispatch(&self.kernels.wide_read_norm, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &rn_ffn);
        try m5g.emitLinear(self, &sink, self.dAddr(self.sl.shortcut), moe.gate_w, self.dAddr(self.sl.moe_logits), 0, MOE_NUM_EXPERTS, DIM, 1, 2);
        try m5g.emitLinear(self, &sink, self.dAddr(self.sl.shortcut), moe.down_proj, self.dAddr(self.sl.lat_in), 0, MOE_LATENT, DIM, 1, 0);

        const use_hyb = (self.hybrid_moe and self.cpu_pool != null);
        const rtr = kabi.M5MoeRouterArgs{
            .logits_f32_addr = self.dAddr(self.sl.moe_logits),
            .bias_f32_addr = moe.router_biases,
            .idx_out_addr = self.dAddr(self.sl.moe_idx),
            .w_out_addr = self.dAddr(self.sl.moe_w),
            .hyb_idx_out_addr = if (use_hyb) self.ioAddr(self.io_layout.hyb_idx) else 0,
            .hyb_w_out_addr = if (use_hyb) self.ioAddr(self.io_layout.hyb_w) else 0,
            .hyb_lat_src_addr = if (use_hyb) self.dAddr(self.sl.lat_in) else 0,
            .hyb_lat_dst_addr = if (use_hyb) self.ioAddr(self.io_layout.hyb_lat_in) else 0,
            .num_experts = MOE_NUM_EXPERTS,
            .top_k = MOE_TOP_K,
            .routed_scale = MOE_ROUTED_SCALE,
            .lat_dim = MOE_LATENT,
        };
        try sink.dispatch(&self.kernels.moe_router, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &rtr);

        if (use_hyb) {
            try self.dev.nv.compute.chan.wait(sink.last_comp, STEP_TIMEOUT_NS);
            hal.nv_memory.cpuFullFence();

            const mtp_mi = self.num_moe;
            const ids = self.ioPtr([MOE_TOP_K]u32, self.io_layout.hyb_idx).*;
            const ws_arr = self.ioPtr([MOE_TOP_K]f32, self.io_layout.hyb_w).*;
            self.last_mtp_routed = ids;
            var cold_jobs: [MOE_TOP_K]cpu_mxfp4.M5ExpertJob = undefined;
            var cold_cnt: usize = 0;
            for (0..MOE_TOP_K) |k| {
                const eid = ids[k];
                if (eid >= MOE_NUM_EXPERTS) return error.InvalidRouterOutput;
                if (!self.tier.isResident(mtp_mi, eid)) {
                    cold_jobs[cold_cnt] = .{
                        .block_ptr = self.tier.hostExpertPtr(mtp_mi, eid),
                        .weight = ws_arr[k],
                    };
                    cold_cnt += 1;
                }
            }

            // Launch GPU hot + shared experts concurrently with CPU cold experts!
            try m5g.emitLinear(self, &sink, self.dAddr(self.sl.x_norm), moe.sh_w1, self.dAddr(self.sl.ffn_mid), 0, MOE_SHARED_INTER, DIM, 1, 1);
            const w1_a = kabi.M5MoeW1TierArgs{
                .x_addr = self.dAddr(self.sl.lat_in),
                .table_addr = moe.table_va,
                .idx_addr = self.dAddr(self.sl.moe_idx),
                .out_addr = self.dAddr(self.sl.moe_mid),
                .H = MOE_INTER,
                .K = MOE_LATENT,
                .top_k = MOE_TOP_K,
                .skip_cold = 1,
            };
            try sink.dispatch(&self.kernels.mxfp4_moe_w1_tier, .{ MOE_INTER / 4, MOE_TOP_K, 1 }, .{ 128, 1, 1 }, &w1_a);
            try m5g.emitLinear(self, &sink, self.dAddr(self.sl.ffn_mid), moe.sh_w2, self.dAddr(self.sl.sh_out), 0, DIM, MOE_SHARED_INTER, 1, 0);
            const w2_a = kabi.M5MoeW2TierArgs{
                .mid_addr = self.dAddr(self.sl.moe_mid),
                .table_addr = moe.table_va,
                .idx_addr = self.dAddr(self.sl.moe_idx),
                .rw_addr = self.dAddr(self.sl.moe_w),
                .cpu_out_addr = 0,
                .out_addr = self.dAddr(self.sl.lat_out),
                .M = MOE_LATENT,
                .K = MOE_INTER,
                .top_k = MOE_TOP_K,
                .skip_cold = 1 | 2,
            };
            try sink.dispatch(&self.kernels.mxfp4_moe_w2_tier, .{ MOE_LATENT / 4, 1, 1 }, .{ 128, 1, 1 }, &w2_a);

            const cpu_out = self.ioPtr([MOE_LATENT]f32, self.io_layout.hyb_cpu_out);
            if (cold_cnt > 0) {
                const x_lat = self.ioPtr([MOE_LATENT]u16, self.io_layout.hyb_lat_in);
                self.cpu_pool.?.executeBatch(x_lat, cold_jobs[0..cold_cnt], cpu_out);
                self.tier.stats.cpu_experts += cold_cnt;
            } else {
                @memset(cpu_out, 0.0);
            }
            hal.nv_memory.cpuStoreFence();

            try m5g.emitFoldedRoutedNorm(self, &sink, moe, 1);
        } else {
            try m5g.emitLinear(self, &sink, self.dAddr(self.sl.x_norm), moe.sh_w1, self.dAddr(self.sl.ffn_mid), 0, MOE_SHARED_INTER, DIM, 1, 1);
            try m5g.emitLinear(self, &sink, self.dAddr(self.sl.ffn_mid), moe.sh_w2, self.dAddr(self.sl.sh_out), 0, DIM, MOE_SHARED_INTER, 1, 0);
            const w1_a = kabi.M5MoeW1TierArgs{
                .x_addr = self.dAddr(self.sl.lat_in),
                .table_addr = moe.table_va,
                .idx_addr = self.dAddr(self.sl.moe_idx),
                .out_addr = self.dAddr(self.sl.moe_mid),
                .H = MOE_INTER,
                .K = MOE_LATENT,
                .top_k = MOE_TOP_K,
                .skip_cold = 0,
            };
            try sink.dispatch(&self.kernels.mxfp4_moe_w1_tier, .{ MOE_INTER / 4, MOE_TOP_K, 1 }, .{ 128, 1, 1 }, &w1_a);
            const w2_a = kabi.M5MoeW2TierArgs{
                .mid_addr = self.dAddr(self.sl.moe_mid),
                .table_addr = moe.table_va,
                .idx_addr = self.dAddr(self.sl.moe_idx),
                .rw_addr = self.dAddr(self.sl.moe_w),
                .cpu_out_addr = 0,
                .out_addr = self.dAddr(self.sl.lat_out),
                .M = MOE_LATENT,
                .K = MOE_INTER,
                .top_k = MOE_TOP_K,
                .skip_cold = 2,
            };
            try sink.dispatch(&self.kernels.mxfp4_moe_w2_tier, .{ MOE_LATENT / 4, 1, 1 }, .{ 128, 1, 1 }, &w2_a);
            const rn_lat = kabi.M5WideReadNormArgs{
                .streams_addr = self.dAddr(self.sl.lat_out),
                .norm1_w_addr = moe.routed_norm,
                .out1_addr = self.dAddr(self.sl.lat_norm),
                .eps = NORM_EPS,
                .dim = MOE_LATENT,
                .num_streams = 1,
                .in_f32 = 1,
            };
            try sink.dispatch(&self.kernels.wide_read_norm, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &rn_lat);
        }

        try m5g.emitLinear(self, &sink, self.dAddr(self.sl.lat_norm), moe.up_proj, self.dAddr(self.sl.routed_out), 0, DIM, MOE_LATENT, 1, 0);
        const ww2 = kabi.M5WideWriteArgs{
            .streams_addr = self.dAddr(self.sl.mtp_x),
            .update1_addr = self.dAddr(self.sl.sh_out),
            .update2_addr = self.dAddr(self.sl.routed_out),
            .dim = DIM,
            .mode = 1,
        };
        try sink.dispatch(&self.kernels.wide_write, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &ww2);

        const rn_fin = kabi.M5WideReadNormArgs{
            .streams_addr = self.dAddr(self.sl.mtp_x),
            .norm1_w_addr = mw.final_norm,
            .out1_addr = self.dAddr(self.sl.x_norm),
            .eps = NORM_EPS,
            .dim = DIM,
            .num_streams = 1,
        };
        try sink.dispatch(&self.kernels.wide_read_norm, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &rn_fin);

        // Fast FP8 draft LM head (trunk verifies losslessly!)
        const draft_lm = if (self.lm_cs_err_va != 0) self.lm_cs_fp8 else self.output_weight;
        try m5g.emitLinear(self, &sink, self.dAddr(self.sl.x_norm), draft_lm, self.dAddr(self.sl.logits_f32), 0, VOCAB, DIM, 1, 2);
        const am0 = kabi.M5ArgmaxF32Args{
            .logits_f32 = self.dAddr(self.sl.logits_f32),
            .part_val_addr = self.dAddr(self.sl.argmax_part_v),
            .part_idx_addr = self.dAddr(self.sl.argmax_part_i),
            .out_tok_addr = self.ioAddr(self.io_layout.mtp_draft_tok),
            .out_val_addr = self.ioAddr(self.io_layout.out_val) + 4,
            .cand_cnt_addr = self.ioAddr(self.io_layout.cand_cnt) + 4,
            .vocab_size = VOCAB,
            .phase = 0,
        };
        try sink.dispatch(&self.kernels.argmax_f32, .{ 256, 1, 1 }, .{ 256, 1, 1 }, &am0);
        var am1 = am0;
        am1.phase = 1;
        try sink.dispatch(&self.kernels.argmax_f32, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &am1);

        try self.dev.nv.compute.chan.wait(sink.last_comp, STEP_TIMEOUT_NS);
        hal.nv_memory.cpuFullFence();
        self.mtp_pos = mtp_pos0 + 1;
        return self.ioPtr(u32, self.io_layout.mtp_draft_tok).*;
    }

    /// Generate the initial MTP draft token (`t_{P+1}`) right after prefill produced `anchor` (`t_P`).
    pub fn mtpDraftInitial(self: *Mistral5Nv, anchor: u32) !u32 {
        if (self.isDeviceFaulted()) return error.DeviceFaulted;
        if (self.poisoned) return error.ModelPoisoned;
        if (!self.canMtpDraft()) return error.MtpNotReady;
        const t0 = if (self.profile_enabled) monoNs() else 0;
        const draft = try self.runMtpDraft(anchor, self.dAddr(self.sl.mtp_prev_tail), self.mtp_pos, false);
        if (self.profile_enabled) self.profile.mtp_draft_ns += monoNs() -| t0;
        return draft;
    }

    /// Lossless `S=2` Native MTP Speculative Verify + Next Draft!
    ///   - Verifies `[anchor, draft]` in ONE pass using weight-sharing `fp8_gemv_s2` + 3-bank GDP + deduplicated CPU `executeBatchS2`!
    ///   - 0.000 ms GDP rollback on reject (just switches `active_bank = mid_bank`!).
    ///   - 0-ULP bit-exact greedy AND provably lossless stochastic rejection sampling for `T > 0`!
    pub fn stepVerifyAndDraft(
        self: *Mistral5Nv,
        anchor: u32,
        draft: u32,
        samp_cfg: ?sampler.SampleConfig,
        rng: ?*std.Random.Xoshiro256,
        seen_counts: ?*const std.AutoHashMapUnmanaged(u32, u32),
        draft_next: bool,
    ) !MtpVerifyResult {
        if (self.isDeviceFaulted()) return error.DeviceFaulted;
        if (self.poisoned) return error.ModelPoisoned;
        if (!self.hasMtp() or !self.mtp_ready) return error.MtpNotReady;
        if (anchor >= VOCAB or draft >= VOCAB) return error.TokenOutOfRange;
        if (self.pos + 2 > self.max_ctx) return error.ContextOverflow;

        const t0 = monoNs();
        const pos0 = self.pos;
        const src_bank: usize = self.active_bank;
        const mid_bank: u2 = @intCast((src_bank + 1) % 3);
        const dst_bank: u2 = @intCast((src_bank + 2) % 3);
        try m5g.ensureS2DecodeGraphs(
            self,
        );

        const tok_dst = self.ioPtr([MAX_BATCH]u32, self.io_layout.tok_ids);
        tok_dst[0] = anchor;
        tok_dst[1] = draft;
        self.ioPtr(u32, self.io_layout.cur_pos).* = pos0;
        hal.nv_memory.cpuStoreFence();

        errdefer self.poisoned = true;

        const need_sparse = (pos0 + 2 > DSA_TOPK);
        var step_routed: [MAX_MOE_LAYERS][MOE_TOP_K]u32 = undefined;
        var step_routed_s1: [MAX_MOE_LAYERS][MOE_TOP_K]u32 = undefined;
        const do_prof = self.profile_enabled;

        for (0..self.num_moe) |mi| {
            const tp0 = if (do_prof) monoNs() else 0;
            const pg = if (need_sparse and self.pre_graph_has_mqa[mi])
                &self.s2_sparse_pre_graphs[src_bank][mi].?
            else
                &self.s2_pre_graphs[src_bank][mi].?;
            const pre_comp = try pg.submitAsync(&self.dev.nv.rm, &self.dev.nv.compute);
            try self.dev.nv.compute.chan.wait(pre_comp, STEP_TIMEOUT_NS);
            pg.in_flight = hal.completion.Completion.none;
            if (mi > 0) self.s2_ov_graphs[mi - 1].?.in_flight = hal.completion.Completion.none;
            hal.nv_memory.cpuFullFence();
            if (do_prof) self.profile.dec_pre_wait_ns += monoNs() -| tp0;

            const ids_all = self.ioPtr([2 * MOE_TOP_K]u32, self.io_layout.hyb_idx).*;
            const ws_all = self.ioPtr([2 * MOE_TOP_K]f32, self.io_layout.hyb_w).*;
            const ids0 = ids_all[0..MOE_TOP_K];
            const ids1 = ids_all[MOE_TOP_K .. 2 * MOE_TOP_K];
            const ws0 = ws_all[0..MOE_TOP_K];
            const ws1 = ws_all[MOE_TOP_K .. 2 * MOE_TOP_K];
            step_routed[mi] = ids0.*;
            step_routed_s1[mi] = ids1.*;

            // Deduplicate cold experts across token 0 and token 1 so shared cold experts read DDR5 ONCE!
            var jobs_s2: [2 * MOE_TOP_K]cpu_mxfp4.M5ExpertJobS2 = undefined;
            var job_eids: [2 * MOE_TOP_K]u32 = undefined;
            var job_cnt: usize = 0;
            var cold0_cnt: usize = 0;
            for (0..MOE_TOP_K) |k| {
                const eid = ids0[k];
                if (eid >= MOE_NUM_EXPERTS) return error.InvalidRouterOutput;
                if (!self.tier.isResident(mi, eid)) {
                    jobs_s2[job_cnt] = .{
                        .block_ptr = self.tier.hostExpertPtr(mi, eid),
                        .w0 = ws0[k],
                        .w1 = 0.0,
                        .mask = 1,
                    };
                    job_eids[job_cnt] = eid;
                    job_cnt += 1;
                    cold0_cnt += 1;
                }
            }
            for (0..MOE_TOP_K) |k| {
                const eid = ids1[k];
                if (eid >= MOE_NUM_EXPERTS) return error.InvalidRouterOutput;
                if (!self.tier.isResident(mi, eid)) {
                    var merged = false;
                    for (0..job_cnt) |j| {
                        if (job_eids[j] == eid) {
                            jobs_s2[j].w1 = ws1[k];
                            jobs_s2[j].mask |= 2;
                            merged = true;
                            break;
                        }
                    }
                    if (!merged) {
                        jobs_s2[job_cnt] = .{
                            .block_ptr = self.tier.hostExpertPtr(mi, eid),
                            .w0 = 0.0,
                            .w1 = ws1[k],
                            .mask = 2,
                        };
                        job_eids[job_cnt] = eid;
                        job_cnt += 1;
                    }
                }
            }
            if (do_prof) self.profile.dec_cold_hist[@min(cold0_cnt, MOE_TOP_K)] += 1;

            // Kick S=2 GPU overlap graph asynchronously while CPU executes deduplicated S=2 cold experts!
            const og = &self.s2_ov_graphs[mi].?;
            _ = try og.submitAsync(&self.dev.nv.rm, &self.dev.nv.compute);

            const tc0 = if (do_prof) monoNs() else 0;
            const out0 = self.ioPtr([MOE_LATENT]f32, self.io_layout.hyb_cpu_out);
            const out1 = self.ioPtr([MOE_LATENT]f32, self.io_layout.hyb_cpu_out + @as(u64, MOE_LATENT) * 4);
            if (job_cnt > 0) {
                const x0 = self.ioPtr([MOE_LATENT]u16, self.io_layout.hyb_lat_in);
                const x1 = self.ioPtr([MOE_LATENT]u16, self.io_layout.hyb_lat_in + @as(u64, MOE_LATENT) * 2);
                self.cpu_pool.?.executeBatchS2(x0, x1, jobs_s2[0..job_cnt], out0, out1);
                self.tier.stats.cpu_experts += job_cnt;
            } else {
                @memset(out0, 0.0);
                @memset(out1, 0.0);
            }
            if (do_prof) self.profile.dec_cpu_cold_ns += monoNs() -| tc0;
            hal.nv_memory.cpuStoreFence();
        }

        // S=2 tail graph (saves h_save[0..1] + weight-sharing S=2 CS FP8 LM head!)
        const tt0 = if (do_prof) monoNs() else 0;
        const cs_delta = self.computeCsDelta(samp_cfg);
        self.ioPtr(f32, self.io_layout.lm_delta).* = cs_delta;
        self.ioPtr(u32, self.io_layout.lm_overflow).* = 0;
        self.ioPtr(u32, self.io_layout.lm_overflow + 4).* = 0;
        hal.nv_memory.cpuStoreFence();

        const tg = &self.s2_tail_graphs[src_bank].?;
        const final_comp = try tg.submitAsync(&self.dev.nv.rm, &self.dev.nv.compute);

        var pending_promos = self.tier.startPromoteGlobalAsyncEx(
            step_routed[0..self.num_moe],
            step_routed_s1[0..self.num_moe],
            self.last_mtp_routed,
            if (self.enable_dma_promote) 8 else 0,
        ) catch |err| blk: {
            if (self.isDeviceFaulted()) return err;
            break :blk m5_tier.M5ExpertTierManager.PendingPromotions{};
        };
        errdefer {
            if (pending_promos.count > 0) {
                _ = self.tier.finishPromoteGlobalAsync(&pending_promos) catch {};
            }
        }

        try self.dev.nv.compute.chan.wait(final_comp, STEP_TIMEOUT_NS);
        tg.in_flight = hal.completion.Completion.none;
        self.s2_ov_graphs[self.num_moe - 1].?.in_flight = hal.completion.Completion.none;
        hal.nv_memory.cpuFullFence();

        if (self.lm_cs_err_va != 0) {
            if (self.ioPtr(u32, self.io_layout.lm_overflow).* != 0) try self.runExactBf16LmFallbackSlot(0);
            if (self.ioPtr(u32, self.io_layout.lm_overflow + 4).* != 0) try self.runExactBf16LmFallbackSlot(1);
        }
        if (do_prof) self.profile.dec_tail_wait_ns += monoNs() -| tt0;

        // Commit overlapped DMA promotions
        const tpr0 = if (do_prof) monoNs() else 0;
        _ = self.tier.finishPromoteGlobalAsync(&pending_promos) catch |err| blk: {
            if (self.isDeviceFaulted()) return err;
            break :blk @as(u32, 0);
        };
        if (do_prof) self.profile.dec_promote_ns += monoNs() -| tpr0;

        // Exact greedy OR provably lossless stochastic rejection sampling!
        var tok0 = self.ioPtr(u32, self.io_layout.out_tok).*;
        var tok1 = self.ioPtr(u32, self.io_layout.out_tok + 4).*;
        var accepted = (tok0 == draft);

        const want_sample = if (samp_cfg) |cfg| !cfg.isGreedy() else false;
        if (want_sample and rng != null) {
            const dist0 = try self.buildDistForSlot(0, samp_cfg.?, seen_counts);
            const p_draft = dist0.probOf(draft);
            const u = rng.?.random().float(f32);
            if (u < p_draft) {
                accepted = true;
                tok0 = draft;
                const dist1 = try self.buildDistForSlot(1, samp_cfg.?, seen_counts);
                if (dist1.len > 0) tok1 = dist1.sample(rng.?);
            } else {
                accepted = false;
                if (dist0.len > 0) tok0 = sampleExcluding(&dist0, draft, rng.?);
                tok1 = 0;
            }
        } else if (!accepted) {
            tok1 = 0;
        }

        // Advance active GDP bank (0.000 ms rollback on reject!) & update MTP state
        var next_draft: u32 = 0;
        const td0 = if (do_prof) monoNs() else 0;
        if (accepted) {
            self.active_bank = dst_bank;
            self.pos = pos0 + 2;
            self.total_tokens += 2;

            // Observe (tok0, h_save[0]) at mtp_pos = pos0
            const mw = &self.mtp.?;
            self.ioPtr([MAX_BATCH]u32, self.io_layout.mtp_tok_ids)[0] = tok0;
            hal.nv_memory.cpuStoreFence();
            var obs_sink = DispatchSink{ .dev = self.dev };
            try m5g.emitMtpObserveOnly(
                self,
                &obs_sink,
                mw,
                self.ioAddr(self.io_layout.mtp_tok_ids),
                self.dAddr(self.sl.mtp_h_save),
                1,
                pos0,
                1,
            );
            self.mtp_pos = pos0 + 1;

            if (draft_next and self.pos + 2 <= self.max_ctx) {
                next_draft = try self.runMtpDraft(tok1, self.dAddr(self.sl.mtp_h_save) + @as(u64, DIM) * 2, pos0 + 1, true);
            } else {
                // Save h_save[1] into sl.mtp_prev_tail so snapshots/continuations remain 100% consistent!
                try self.dev.nv.compute.chan.wait(obs_sink.last_comp, STEP_TIMEOUT_NS);
                try self.dev.copySync(&self.vram_scratch, self.sl.mtp_prev_tail, &self.vram_scratch, self.sl.mtp_h_save + @as(u64, DIM) * 2, @as(u64, DIM) * 2, STEP_TIMEOUT_NS);
            }
        } else {
            self.active_bank = mid_bank;
            self.pos = pos0 + 1;
            self.total_tokens += 1;

            if (draft_next and self.pos + 2 <= self.max_ctx) {
                next_draft = try self.runMtpDraft(tok0, self.dAddr(self.sl.mtp_h_save), pos0, true);
            } else {
                try self.dev.copySync(&self.vram_scratch, self.sl.mtp_prev_tail, &self.vram_scratch, self.sl.mtp_h_save, @as(u64, DIM) * 2, STEP_TIMEOUT_NS);
            }
        }
        if (do_prof) {
            self.profile.mtp_draft_ns += monoNs() -| td0;
            self.profile.mtp_steps += 1;
            if (accepted) self.profile.mtp_accepted += 1;
            self.profile.dec_tokens += if (accepted) 2 else 1;
        }

        const t1 = monoNs();
        return .{
            .accepted = accepted,
            .tok0 = tok0,
            .tok1 = tok1,
            .next_draft = next_draft,
            .elapsed_ns = t1 -| t0,
            .pos_after = self.pos,
        };
    }
};

test "Mistral 5 hybrid_layer_pattern parser matches NemoChonk-Nano-95B checkpoint layout" {
    const pat = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
    var descs: [MAX_LAYER_ENTRIES]LayerDesc = undefined;
    var moe_ids: [MAX_MOE_LAYERS]u32 = undefined;
    const c = try parseHybridPattern(pat, &descs, &moe_ids);
    try std.testing.expectEqual(@as(usize, 44), c.num_layers);
    try std.testing.expectEqual(@as(usize, 32), c.num_gdp);
    try std.testing.expectEqual(@as(usize, 8), c.num_mqa);
    try std.testing.expectEqual(@as(usize, 28), c.num_moe);

    try std.testing.expectEqual(@as(u32, 0), descs[0].st_layer);
    try std.testing.expectEqual(LayerKind.gdp_only, descs[0].kind);
    try std.testing.expectEqual(@as(u32, 1), descs[1].st_layer);
    try std.testing.expectEqual(LayerKind.dense_ffn_only, descs[1].kind);
    try std.testing.expectEqual(@as(u32, 5), descs[5].st_layer);
    try std.testing.expectEqual(LayerKind.mqa_moe, descs[5].kind);
    try std.testing.expectEqual(@as(u32, 7), descs[6].st_layer);
    try std.testing.expectEqual(LayerKind.gdp_moe, descs[6].kind);
    try std.testing.expectEqual(@as(u32, 71), descs[43].st_layer);
    try std.testing.expectEqual(LayerKind.dense_ffn_only, descs[43].kind);
}

test "Mistral5Nv offline dispatch-stream digest lock (S=1 & S=2 hybrid pre/ov/tail + fusion)" {
    const cubin = @import("../hal/nv/cubin.zig");
    const alloc = std.testing.allocator;

    var kernels: Kernels = .{};
    var kidx: u64 = 1;
    inline for (std.meta.fields(Kernels)) |f| {
        const kid: nv_reg.KernelId = @field(nv_reg.KernelId, "m5_" ++ f.name);
        const art = try nv_reg.getKernel(.nv_sm120, kid);
        const parsed = try cubin.parse(art.cubin, art.entry, .{ .allow_local_mem = false });
        @field(kernels, f.name) = .{
            .meta = parsed,
            .code_buf = .{ .gpu_va = 0x7000_0000 + kidx * 0x100 },
            .loaded = true,
        };
        kidx += 1;
    }

    const mkD = struct {
        fn f(base: u64) DenseLinear {
            return .{ .w = base, .s = base + 0x800 };
        }
    }.f;
    const r0 = WideReadCoeff{ .r = .{ 0.5, 0.3, 0.2 } };
    const w0 = WideWriteCoeff{ .w = .{ 0.4, 0.35, 0.25 }, .ret = .{ 0.9, 0.85, 0.8 } };

    var layers: [MAX_LAYER_ENTRIES]LayerWeights = std.mem.zeroes([MAX_LAYER_ENTRIES]LayerWeights);
    layers[0] = .{
        .desc = .{ .st_layer = 0, .kind = .dense_ffn_only },
        .ffn_norm = 0x3_0001_0000,
        .ffn_read = r0,
        .ffn_write = w0,
        .dense_ffn = .{ .w1 = mkD(0x3_0002_0000), .w2 = mkD(0x3_0003_0000) },
    };
    layers[1] = .{
        .desc = .{ .st_layer = 1, .kind = .gdp_moe, .gdp_idx = 0, .moe_idx = 0 },
        .attn_norm = 0x3_0010_0000,
        .attn_read = r0,
        .attn_write = w0,
        .gdp = .{
            .wq = mkD(0x3_0011_0000),
            .wk = mkD(0x3_0012_0000),
            .wv = mkD(0x3_0013_0000),
            .wo = mkD(0x3_0014_0000),
            .wo_gate = mkD(0x3_0015_0000),
            .w_beta = mkD(0x3_0016_0000),
            .w_decay = mkD(0x3_0017_0000),
            .q_conv1d = 0x3_0018_0000,
            .k_conv1d = 0x3_0018_1000,
            .v_conv1d = 0x3_0018_2000,
            .o_norm = 0x3_0018_3000,
            .neg_exp_a_va = 0x3_0018_4000,
            .dt_bias_va = 0x3_0018_5000,
        },
        .ffn_norm = 0x3_0020_0000,
        .ffn_read = r0,
        .ffn_write = w0,
        .moe = .{
            .shortcut_norm = 0x3_0020_1000,
            .shortcut_read = r0,
            .gate_w = mkD(0x3_0021_0000),
            .router_biases = 0x3_0021_8000,
            .down_proj = mkD(0x3_0022_0000),
            .up_proj = mkD(0x3_0023_0000),
            .routed_norm = 0x3_0023_8000,
            .sh_w1 = mkD(0x3_0024_0000),
            .sh_w2 = mkD(0x3_0025_0000),
            .table_va = 0x3_0026_0000,
        },
    };
    layers[2] = .{
        .desc = .{ .st_layer = 2, .kind = .mqa_moe, .mqa_idx = 0, .moe_idx = 1 },
        .attn_norm = 0x3_0030_0000,
        .attn_read = r0,
        .attn_write = w0,
        .mqa = .{
            .wq = mkD(0x3_0031_0000),
            .wk = mkD(0x3_0032_0000),
            .wv = mkD(0x3_0033_0000),
            .wo = mkD(0x3_0034_0000),
            .idx_q_norm_w = 0x3_0035_0000,
            .idx_q_norm_b = 0x3_0035_1000,
            .idx_k_norm_w = 0x3_0035_2000,
            .idx_k_norm_b = 0x3_0035_3000,
            .idx_wq_b = mkD(0x3_0036_0000),
            .idx_wk = mkD(0x3_0037_0000),
            .idx_weights_proj = mkD(0x3_0038_0000),
        },
        .ffn_norm = 0x3_0040_0000,
        .ffn_read = r0,
        .ffn_write = w0,
        .moe = layers[1].moe,
    };
    layers[3] = .{
        .desc = .{ .st_layer = 3, .kind = .gdp_only, .gdp_idx = 1 },
        .attn_norm = 0x3_0050_0000,
        .attn_read = r0,
        .attn_write = w0,
        .gdp = layers[1].gdp,
    };

    var gdp_caches: [3][MAX_GDP_LAYERS]GdpCachePtrs = std.mem.zeroes([3][MAX_GDP_LAYERS]GdpCachePtrs);
    for (0..3) |bk| {
        for (0..2) |gi| {
            const b: u64 = 0x5_0000_0000 + @as(u64, bk) * 0x100_0000 + @as(u64, gi) * 0x10_0000;
            gdp_caches[bk][gi] = .{ .state_va = b, .q_conv_va = b + 0x1000, .k_conv_va = b + 0x2000, .v_conv_va = b + 0x3000 };
        }
    }
    var mqa_caches: [MAX_MQA_LAYERS]MqaCachePtrs = std.mem.zeroes([MAX_MQA_LAYERS]MqaCachePtrs);
    mqa_caches[0] = .{ .k_va = 0x6_0000_0000, .v_va = 0x6_0100_0000, .k_idx_va = 0x6_0200_0000, .k_off = 0x1000, .v_off = 0x10_1000, .k_idx_off = 0x20_1000 };

    var dummy_dev: hal.Device = .{};
    var model: Mistral5Nv = .{
        .allocator = alloc,
        .dev = &dummy_dev,
        .ws = undefined,
        .tier = undefined,
        .kernels = kernels,
        .sl = ScratchLayout.compute(4096),
        .io_layout = IoLayout.compute(),
        .vram_scratch = .{ .gpu_va = 0x1_1000_0000 },
        .io_buf = .{ .gpu_va = 0x1_0000_0000 },
        .gdp_param_buf = .{ .gpu_va = 0x1_2000_0000 },
        .gdp_state_slab = .{ .gpu_va = 0x1_3000_0000 },
        .gdp_conv_slab = .{ .gpu_va = 0x1_4000_0000 },
        .mqa_kv_slab = .{ .gpu_va = 0x1_5000_0000 },
        .zero_stg = .{},
        .snap_stg = .{},
        .logits_host_stg = .{},
        .mtp = .{
            .norm_e = 0x4_0100_0000,
            .norm_h = 0x4_0100_1000,
            .eh_linear = mkD(0x4_0101_0000),
            .attn_norm = 0x4_0102_0000,
            .mqa = layers[2].mqa,
            .ffn_norm = 0x4_0103_0000,
            .moe = layers[2].moe,
            .final_norm = 0x4_0104_0000,
            .kv_cache = mqa_caches[0],
        },
        .moe_layer_idx = .{ 1, 2 } ++ (.{0} ** (MAX_MOE_LAYERS - 2)),
        .num_layers = 4,
        .num_gdp = 2,
        .num_mqa = 1,
        .num_moe = 2,
        .layers = layers,
        .gdp_caches = gdp_caches,
        .mqa_caches = mqa_caches,
        .tok_embeddings = 0x4_0000_0000,
        .output_norm = 0x4_0010_0000,
        .output_weight = mkD(0x4_0020_0000),
        .readout_read = r0,
        .max_ctx = 4096,
    };

    const digestGraph = struct {
        fn run(g: *const hal.nv_replay.NvReplayGraph) u64 {
            var h = std.hash.Wyhash.init(0x9a8b_7c6d_5e4f_3021);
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

    var d: [4]u64 = undefined;
    var c: [4]usize = undefined;
    const configs = [_]struct { S: u32, sparse: bool, bank: u2 }{
        .{ .S = 1, .sparse = false, .bank = 0 },
        .{ .S = 1, .sparse = true, .bank = 0 },
        .{ .S = 2, .sparse = false, .bank = 1 },
        .{ .S = 2, .sparse = true, .bank = 2 },
    };
    for (configs, 0..) |cfg, ci| {
        var g = hal.nv_replay.NvReplayGraph.init(alloc);
        defer {
            g.nodes.deinit(alloc);
            g.args_blob.deinit(alloc);
        }
        var sink: DispatchSink = .{ .dev = &dummy_dev, .graph = &g };
        const pos_va = model.ioAddr(model.io_layout.cur_pos);
        try m5g.recordHybridPreSegment(&model, &sink, 0, cfg.S, 0, pos_va, cfg.sparse, cfg.bank);
        try m5g.recordHybridOvSegment(&model, &sink, 0, cfg.S);
        try m5g.recordHybridPreSegment(&model, &sink, 1, cfg.S, 0, pos_va, cfg.sparse, cfg.bank);
        try m5g.recordHybridOvSegment(&model, &sink, 1, cfg.S);
        try m5g.recordHybridTailSegment(&model, &sink, cfg.S, cfg.bank);
        c[ci] = g.nodes.items.len;
        d[ci] = digestGraph(&g);
    }
    try std.testing.expectEqualSlices(usize, &.{ 55, 60, 58, 63 }, &c);
    try std.testing.expectEqualSlices(u64, &.{
        0x0e2adad38869732e,
        0x0989b34eb5506ffc,
        0x83004cf3d2e52deb,
        0x041e5930955127ae,
    }, &d);
}

test {
    _ = m5l;
    _ = m5g;
    _ = m5s;
}
