//! Bare-Metal Apple AGX (G13D / M1 Ultra) Mistral 5 Nano (`NemoChonk-Nano-95B-A7B`) Engine.
//!
//! Zero libc, zero libdrm, zero libvulkan. Executes the 44-entry / 72-sublayer hybrid
//! GDP + Sparse-MQA + 512-expert MXFP4 MoE model 100% resident in UMA (~51.4 GiB),
//! with single-submit `AgxReplayGraph` decode, exact-S prefill, lossless 2-stage LM head,
//! native S=2 / S=4 depth=3 MTP speculative decoding, and opt-in Dual-ANE Hybrid A+ prefill.

const std = @import("std");
const capabilities = @import("../hal/capabilities.zig");
const agx_dev = @import("../hal/apple/agx_device.zig");
const agx_replay = @import("../hal/apple/replay.zig");
const m5_abi = @import("../kernels/apple/mistral5_abi.zig");
const m5_nv = @import("mistral5_nv.zig");
const m5_ane = @import("m5_ane_prefill.zig");
const ane_tmpls = @import("../hal/apple/ane_templates.zig");
const weights_mod = @import("../weights.zig");
const sampler = @import("../sampler.zig");
const mw = @import("agx/m5_weights.zig");
const m5_snap = @import("agx/m5_snapshot.zig");
const m5_ane_plan = @import("agx/m5_ane_plan.zig");
const m5_graphs = @import("agx/m5_graphs.zig");

// Public geometry & types re-exported for server.zig / agx_cli.zig / agx_m5_test.zig
pub const DIM = mw.DIM;
pub const NUM_STREAMS = mw.NUM_STREAMS;
pub const VOCAB = mw.VOCAB;
pub const MAX_SUPPORTED_CTX: u32 = 131072;
pub const EOS_TOKEN_ID = mw.EOS_TOKEN_ID;
pub const NORM_EPS = mw.NORM_EPS;
pub const MAX_FORGET = mw.MAX_FORGET;
pub const GDP_NH = mw.GDP_NH;
pub const GDP_DK = mw.GDP_DK;
pub const GDP_DV = mw.GDP_DV;
pub const GDP_R = mw.GDP_R;
pub const GDP_Q_DIM = mw.GDP_Q_DIM;
pub const GDP_K_DIM = mw.GDP_K_DIM;
pub const GDP_V_DIM = mw.GDP_V_DIM;
pub const GDP_O_DIM = mw.GDP_O_DIM;
pub const GDP_BETA_DIM = mw.GDP_BETA_DIM;
pub const MQA_NQ = mw.MQA_NQ;
pub const MQA_NKV = mw.MQA_NKV;
pub const MQA_HD = mw.MQA_HD;
pub const MQA_Q_DIM = mw.MQA_Q_DIM;
pub const MQA_KV_DIM = mw.MQA_KV_DIM;
pub const MQA_SCALE = mw.MQA_SCALE;
pub const DSA_NH = mw.DSA_NH;
pub const DSA_HD = mw.DSA_HD;
pub const DSA_Q_DIM = mw.DSA_Q_DIM;
pub const DSA_TOPK = mw.DSA_TOPK;
pub const DSA_EPS = mw.DSA_EPS;
pub const DENSE_FFN_INTER = mw.DENSE_FFN_INTER;
pub const MOE_NUM_EXPERTS = mw.MOE_NUM_EXPERTS;
pub const MOE_TOP_K = mw.MOE_TOP_K;
pub const MOE_LATENT = mw.MOE_LATENT;
pub const MOE_INTER = mw.MOE_INTER;
pub const MOE_SHARED_INTER = mw.MOE_SHARED_INTER;
pub const MOE_ROUTED_SCALE = mw.MOE_ROUTED_SCALE;
pub const MAX_LAYER_ENTRIES = mw.MAX_LAYER_ENTRIES;
pub const MAX_GDP_LAYERS = mw.MAX_GDP_LAYERS;
pub const MAX_MQA_LAYERS = mw.MAX_MQA_LAYERS;
pub const MAX_MOE_LAYERS = mw.MAX_MOE_LAYERS;
pub const MAX_BATCH = mw.MAX_BATCH;
pub const MAX_MOE_TILES = mw.MAX_MOE_TILES;
pub const GDP_SPLIT_Y = mw.GDP_SPLIT_Y;
pub const DSA_STRIPE = mw.DSA_STRIPE;
pub const MAX_CANDS = mw.MAX_CANDS;

pub const AgxM5Weights = mw.AgxM5Weights;
pub const PrefixSnapshot = m5_snap.PrefixSnapshot;
pub const AgxPrefixSnapshot = m5_snap.AgxPrefixSnapshot;
pub const StepTiming = m5_nv.StepTiming;
pub const computeLmErrCoeffs = mw.computeLmErrCoeffs;

const DenseLinear = mw.DenseLinear;
const WideReadCoeff = mw.WideReadCoeff;
const WideWriteCoeff = mw.WideWriteCoeff;
const GdpWeights = mw.GdpWeights;
const MqaWeights = mw.MqaWeights;
const MtpWeights = mw.MtpWeights;
const LayerWeights = mw.LayerWeights;
const GdpCachePtrs = mw.GdpCachePtrs;
const MqaCachePtrs = mw.MqaCachePtrs;
const MAX_RESCORE = mw.MAX_RESCORE;
const SDPA_SPLITS = mw.SDPA_SPLITS;
const DSA_TOPK_TMP_SLOT_U32 = mw.DSA_TOPK_TMP_SLOT_U32;
const STEP_TIMEOUT_NS: u64 = 120_000_000_000;
const EXACT_GRAPH_SLOTS: usize = 4;

comptime {
    if ((512 * MOE_TOP_K + 15 * MOE_NUM_EXPERTS) / 16 > MAX_MOE_TILES) @compileError("S=512 T=16 overflows MAX_MOE_TILES");
    if ((1024 * MOE_TOP_K + 31 * MOE_NUM_EXPERTS) / 32 > MAX_MOE_TILES) @compileError("S=1024 T=32 overflows MAX_MOE_TILES");
}

pub const VerifyDraftResult = struct {
    tok0: u32,
    tok1: u32,
    logit0: f32,
    logit1: f32,
    spec_next_draft: u32,
    dispatches: u32,
};

pub const VerifyS4Result = struct { toks: [4]u32, logits: [4]f32, dispatches: u32 };
pub const Draft3Result = struct { drafts: [3]u32, dispatches: u32 };
pub const MtpPrefillResult = struct { next_tok: u32, max_logit: f32, dispatches: u32 };

pub const InitOptions = struct {
    max_ctx: u32 = 8192,
    fp8_dense: bool = true,
    use_mtp: bool = false,
    mtp_swap_eh: bool = false,
    all_barriers: bool = false,
    ane_prefill: bool = false,
};

pub const AneStats = struct {
    requested: bool = false,
    active: bool = false,
    quarantined: bool = false,
    chunks_executed: u64 = 0,
    max_abs_x: f32 = 0,
    max_abs_y: f32 = 0,
    total_non_finite: u64 = 0,
    ane_bytes: u64 = 0,
    active_bos: usize = 0,
    prof_open_ns: u64 = 0,
    prof_gdp_split_ns: u64 = 0,
    prof_gdp_ane_ns: u64 = 0,
    prof_w1_ane_ns: u64 = 0,
    prof_w1_total_ns: u64 = 0,
    prof_mid_ns: u64 = 0,
    prof_w2_ane_ns: u64 = 0,
    prof_w2_total_ns: u64 = 0,
    prof_post_ns: u64 = 0,
};

fn take256(c: *u64, bytes: u64) u64 {
    const off = c.*;
    c.* = std.mem.alignForward(u64, off + bytes, 256);
    return off;
}

pub const ScratchLayout = struct {
    streams: u64 = 0,
    x_norm: u64 = 0,
    shortcut: u64 = 0,
    q_buf: u64 = 0,
    k_buf: u64 = 0,
    v_buf: u64 = 0,
    q_conv: u64 = 0,
    k_conv: u64 = 0,
    v_conv: u64 = 0,
    z_buf: u64 = 0,
    beta_f32: u64 = 0,
    decay_f32: u64 = 0,
    attn_mid: u64 = 0,
    attn_out: u64 = 0,
    ffn_mid: u64 = 0,
    sh_out: u64 = 0,
    lat_in: u64 = 0,
    moe_logits: u64 = 0,
    moe_idx: u64 = 0,
    moe_w: u64 = 0,
    moe_mid: u64 = 0,
    moe_w2_out: u64 = 0,
    tile_expert: u64 = 0,
    tile_count: u64 = 0,
    tile_sk: u64 = 0,
    num_tiles: u64 = 0,
    lat_out: u64 = 0,
    lat_norm: u64 = 0,
    routed_out: u64 = 0,
    dsa_q_norm: u64 = 0,
    dsa_q: u64 = 0,
    dsa_k: u64 = 0,
    dsa_w: u64 = 0,
    dsa_scores: u64 = 0,
    dsa_topk: u64 = 0,
    dsa_topk_tmp: u64 = 0,
    sdpa_split: u64 = 0,
    argmax_part_v: u64 = 0,
    argmax_part_i: u64 = 0,
    mtp_eh: u64 = 0,
    mtp_x: u64 = 0,
    mtp_h_tail: u64 = 0,
    mtp_h_slot1: u64 = 0,
    mtp_h_slots: u64 = 0,
    lm_x_save: u64 = 0,
    lm_part_lb: u64 = 0,
    lm_max_lb: u64 = 0,
    lm_x_norm: u64 = 0,
    lm_rescore_cnt: u64 = 0,
    lm_rescore_ids: u64 = 0,
    lm_rescore_vals: u64 = 0,
    dec_moe_logits: u64 = 0,
    dec_lat_in: u64 = 0,
    dec_moe_idx: u64 = 0,
    dec_moe_w: u64 = 0,
    dec_moe_mid: u64 = 0,
    dec_moe_w2_out: u64 = 0,
    dec_lat_out: u64 = 0,
    dec_lat_norm: u64 = 0,
    dec_routed_out: u64 = 0,
    gdp_yg: u64 = 0,
    total_bytes: u64 = 0,

    fn compute(max_ctx: u32, disjoint_moe: bool) ScratchLayout {
        var s: ScratchLayout = .{};
        var cur: u64 = 0;
        const B: u64 = MAX_BATCH;
        const S_DEC: u64 = 4;
        // Region 1: Persistent
        s.streams = take256(&cur, B * NUM_STREAMS * DIM * 2);
        s.x_norm = take256(&cur, B * DIM * 2);
        s.shortcut = take256(&cur, B * DIM * 2);
        s.argmax_part_v = take256(&cur, 256 * 4);
        s.argmax_part_i = take256(&cur, 256 * 4);
        s.mtp_eh = take256(&cur, B * 2 * DIM * 2);
        s.mtp_x = take256(&cur, B * DIM * 2);
        s.mtp_h_tail = take256(&cur, DIM * 2);
        s.mtp_h_slot1 = take256(&cur, DIM * 2);
        s.mtp_h_slots = take256(&cur, 4 * DIM * 2);
        s.lm_x_save = take256(&cur, 4 * DIM * 2);
        s.lm_part_lb = take256(&cur, 4 * 256 * 4);
        s.lm_max_lb = take256(&cur, 4 * 4);
        s.lm_x_norm = take256(&cur, 4 * 4);
        s.lm_rescore_cnt = take256(&cur, 4 * 4);
        s.lm_rescore_ids = take256(&cur, 4 * @as(u64, MAX_RESCORE) * 4);
        s.lm_rescore_vals = take256(&cur, 4 * @as(u64, MAX_RESCORE) * 4);
        s.dec_moe_logits = take256(&cur, S_DEC * MOE_NUM_EXPERTS * 4);
        s.dec_lat_in = take256(&cur, S_DEC * MOE_LATENT * 2);
        s.dec_moe_idx = take256(&cur, S_DEC * MOE_TOP_K * 4);
        s.dec_moe_w = take256(&cur, S_DEC * MOE_TOP_K * 4);
        s.dec_moe_mid = take256(&cur, S_DEC * MOE_TOP_K * MOE_INTER * 2);
        s.dec_moe_w2_out = take256(&cur, S_DEC * MOE_TOP_K * MOE_LATENT * 4);
        s.dec_lat_out = take256(&cur, S_DEC * MOE_LATENT * 4);
        s.dec_lat_norm = take256(&cur, S_DEC * MOE_LATENT * 2);
        s.dec_routed_out = take256(&cur, S_DEC * DIM * 2);

        // Region 2: Phase A (Mixer) vs Phase B (FFN/MoE)
        const phase_base = cur;
        var cur_a = phase_base;
        s.q_buf = take256(&cur_a, B * MQA_Q_DIM * 2);
        s.k_buf = take256(&cur_a, B * GDP_K_DIM * 2);
        s.v_buf = take256(&cur_a, B * GDP_V_DIM * 2);
        s.attn_mid = take256(&cur_a, B * MQA_Q_DIM * 2);
        s.attn_out = take256(&cur_a, B * DIM * 2);

        var cur_a1 = cur_a;
        s.q_conv = take256(&cur_a1, B * GDP_Q_DIM * 2);
        s.k_conv = take256(&cur_a1, B * GDP_K_DIM * 2);
        s.v_conv = take256(&cur_a1, B * GDP_V_DIM * 2);
        s.z_buf = take256(&cur_a1, B * GDP_O_DIM * 2);
        s.beta_f32 = take256(&cur_a1, B * GDP_BETA_DIM * 4);
        s.decay_f32 = take256(&cur_a1, B * GDP_NH * 4);
        s.gdp_yg = take256(&cur_a1, B * GDP_O_DIM * 4);

        var cur_a2 = cur_a;
        s.dsa_q_norm = take256(&cur_a2, B * DIM * 2);
        s.dsa_q = take256(&cur_a2, B * DSA_Q_DIM * 2);
        s.dsa_k = take256(&cur_a2, B * DSA_HD * 2);
        s.dsa_w = take256(&cur_a2, B * DSA_NH * 4);
        s.dsa_scores = take256(&cur_a2, @as(u64, DSA_STRIPE) * @as(u64, max_ctx) * 4);
        s.dsa_topk = take256(&cur_a2, B * DSA_TOPK * 4);
        s.dsa_topk_tmp = take256(&cur_a2, 4 * @as(u64, DSA_TOPK_TMP_SLOT_U32) * 4);
        s.sdpa_split = take256(&cur_a2, 4 * @as(u64, MQA_NQ) * SDPA_SPLITS * 258 * 4);

        var cur_b = if (disjoint_moe) @max(cur_a1, cur_a2) else phase_base;
        s.ffn_mid = take256(&cur_b, B * DENSE_FFN_INTER * 2);
        s.sh_out = take256(&cur_b, B * DIM * 2);
        s.lat_in = take256(&cur_b, B * MOE_LATENT * 2);
        s.moe_logits = take256(&cur_b, B * MOE_NUM_EXPERTS * 4);
        s.moe_idx = take256(&cur_b, B * MOE_TOP_K * 4);
        s.moe_w = take256(&cur_b, B * MOE_TOP_K * 4);
        s.moe_mid = take256(&cur_b, B * MOE_TOP_K * MOE_INTER * 2);
        s.moe_w2_out = take256(&cur_b, B * MOE_TOP_K * MOE_LATENT * 4);
        s.tile_expert = take256(&cur_b, @as(u64, MAX_MOE_TILES) * 4);
        s.tile_count = take256(&cur_b, @as(u64, MAX_MOE_TILES) * 4);
        s.tile_sk = take256(&cur_b, @as(u64, MAX_MOE_TILES) * 32 * 4);
        s.num_tiles = take256(&cur_b, 4);
        s.lat_out = take256(&cur_b, B * MOE_LATENT * 4);
        s.lat_norm = take256(&cur_b, B * MOE_LATENT * 2);
        s.routed_out = take256(&cur_b, B * DIM * 2);

        s.total_bytes = @max(cur_a1, @max(cur_a2, cur_b));
        return s;
    }
};

pub const IoLayout = struct {
    tok_ids: u64 = 0,
    cur_pos: u64 = 0,
    mtp_pos: u64 = 0,
    mtp_tok_id: u64 = 0,
    cand_delta: u64 = 0,
    lm_overflow: u64 = 0,
    out_tok: u64 = 0,
    out_val: u64 = 0,
    mtp_draft_tok: u64 = 0,
    mtp_draft_val: u64 = 0,
    mtp_pos_arr: u64 = 0,
    mtp_obs_toks: u64 = 0,
    mtp_draft_toks: u64 = 0,
    mtp_draft_vals: u64 = 0,
    cand_cnt: u64 = 0,
    cand_ids: u64 = 0,
    cand_vals: u64 = 0,
    total_bytes: u64 = 0,

    fn compute() IoLayout {
        var io: IoLayout = .{};
        var cur: u64 = 0;
        io.tok_ids = take256(&cur, @as(u64, MAX_BATCH) * 4);
        io.cur_pos = take256(&cur, 4);
        io.mtp_pos = take256(&cur, 4);
        io.mtp_tok_id = take256(&cur, 4);
        io.cand_delta = take256(&cur, 4);
        io.lm_overflow = take256(&cur, 4);
        io.out_tok = take256(&cur, 4 * 4);
        io.out_val = take256(&cur, 4 * 4);
        io.mtp_draft_tok = take256(&cur, 4);
        io.mtp_draft_val = take256(&cur, 4);
        io.mtp_pos_arr = take256(&cur, 4 * 4);
        io.mtp_obs_toks = take256(&cur, 4 * 4);
        io.mtp_draft_toks = take256(&cur, 4 * 4);
        io.mtp_draft_vals = take256(&cur, 4 * 4);
        io.cand_cnt = take256(&cur, 4 * 4);
        io.cand_ids = take256(&cur, 4 * @as(u64, MAX_CANDS) * 4);
        io.cand_vals = take256(&cur, 4 * @as(u64, MAX_CANDS) * 4);
        io.total_bytes = cur;
        return io;
    }
};

const ExactGraphKey = struct { S: u32, gdp_bank: u2, need_sparse: bool, lg_idx: u2 };
const ExactGraphEntry = struct { key: ExactGraphKey, lru: u64, graph: agx_replay.AgxReplayGraph };
const ExactMtpKey = struct { S_obs: u32, need_sparse: bool, save_tail_slot: ?u32 };
const ExactMtpEntry = struct { key: ExactMtpKey, lru: u64, graph: agx_replay.AgxReplayGraph };

pub const LayerOpenNorm = struct {
    norm1_w: u64,
    out1: u64,
    r1: WideReadCoeff,
    norm2_w: u64 = 0,
    out2: u64 = 0,
    r2: WideReadCoeff = .{ .r = .{ 0.0, 0.0, 0.0 } },
};

fn takeChunkSize(max_take: usize) usize {
    if (max_take >= 8) return max_take;
    var p2: u4 = 0;
    while (p2 < 2 and (@as(usize, 1) << (p2 + 1)) <= max_take) : (p2 += 1) {}
    return @as(usize, 1) << p2;
}

pub const Mistral5Agx = struct {
    pub const AneFaultStage = enum { gdp, w1, wo, sh };
    pub const S4NextAction = enum { finish, observe, draft1 };

    allocator: std.mem.Allocator,
    dev: *agx_dev.AgxDevice,
    mod: agx_replay.AgxKernelModule,
    kernels: m5_abi.M5AgxKernels,
    wstore: AgxM5Weights,

    sl: ScratchLayout,
    io_layout: IoLayout,
    scratch_buf: agx_dev.AgxBuffer,
    logits_buf: agx_dev.AgxBuffer,
    io_buf: agx_dev.AgxBuffer,
    gdp_param_buf: agx_dev.AgxBuffer,
    gdp_state_banks: [4]agx_dev.AgxBuffer = .{agx_dev.AgxBuffer{}} ** 4,
    gdp_conv_banks: [4]agx_dev.AgxBuffer = .{agx_dev.AgxBuffer{}} ** 4,
    mqa_kv_slab: agx_dev.AgxBuffer,

    gdp_state_bytes: u64,
    gdp_conv_bytes: u64,
    mqa_kv_bytes: u64,

    graphs: [4][11][2][3]?agx_replay.AgxReplayGraph = .{.{.{.{ null, null, null }} ** 2} ** 11} ** 4,
    exact_graphs: [EXACT_GRAPH_SLOTS]?ExactGraphEntry = .{null} ** EXACT_GRAPH_SLOTS,
    exact_mtp_graphs: [EXACT_GRAPH_SLOTS]?ExactMtpEntry = .{null} ** EXACT_GRAPH_SLOTS,
    exact_lru_clock: u64 = 0,
    s2_verify_graphs: [4][2][2]?agx_replay.AgxReplayGraph = .{.{.{ null, null }} ** 2} ** 4,
    s4_verify_graphs: [4][2]?agx_replay.AgxReplayGraph = .{.{ null, null }} ** 4,
    mtp_draft3_graphs: [4][2][2]?agx_replay.AgxReplayGraph = .{.{.{ null, null }} ** 2} ** 4,
    mtp_s4_obs_graphs: [4]?agx_replay.AgxReplayGraph = .{null} ** 4, // obs_n = 1..4 (observe-only, no draft head)
    mtp_s4_draft1_graphs: [4][2]?agx_replay.AgxReplayGraph = .{.{ null, null }} ** 4, // obs_cnt = 0..3 x need_sparse (fused observe + draft1)
    mtp_draft_graphs: [2][2]?agx_replay.AgxReplayGraph = .{.{ null, null }} ** 2,
    mtp_observe_graphs: [11][2]?agx_replay.AgxReplayGraph = .{.{ null, null }} ** 11,
    mtp_observe_tail_graph: ?agx_replay.AgxReplayGraph = null,
    save_tail_graph: ?agx_replay.AgxReplayGraph = null,
    head_bf16_s1_graph: ?agx_replay.AgxReplayGraph = null,
    head_bf16_s2_graph: ?agx_replay.AgxReplayGraph = null,
    ane_plan: ?*m5_ane_plan.AneS1024Plan = null,
    ane_rig: ?*m5_ane.M5AnePrefillRig = null,
    ane_uma_reserved: u64 = 0,
    ane_requested: bool = false,
    ane_inject_fault_mi: ?usize = null,
    ane_inject_fault_stage: AneFaultStage = .w1,

    num_layers: usize,
    num_gdp: usize,
    num_mqa: usize,
    num_moe: usize,
    layers: [MAX_LAYER_ENTRIES]LayerWeights,
    gdp_caches: [4][MAX_GDP_LAYERS]GdpCachePtrs,
    mqa_caches: [MAX_MQA_LAYERS]MqaCachePtrs,
    mtp: ?MtpWeights = null,

    tok_embeddings: u64,
    output_norm: u64,
    output_weight: DenseLinear,
    lm_fp8_weight: DenseLinear = .{},
    lm_err_coeff_va: u64 = 0,
    readout_read: WideReadCoeff,

    max_ctx: u32,
    pos: u32 = 0,
    gdp_bank_idx: u2 = 0,
    mtp_pos: u32 = 0,
    mtp_ready: bool = false,
    mtp_pending_mode: enum { none, s2, s4 } = .none,
    mtp_pending_pos0: u32 = 0,
    mtp_pending_bank: u2 = 0,
    mtp_pending_drafts: [3]u32 = .{ 0, 0, 0 },
    valid_logit_slots: u8 = 0,
    lm_last_width: u8 = 0,
    lm_full_logits_valid: [4]bool = .{ false, false, false, false },
    lm_force_full: bool = false,
    force_2stage_overflow: bool = false,
    lm_2stage_calls: u64 = 0,
    lm_2stage_fallbacks: u64 = 0,
    mtp_redraft_ready: bool = false,
    mtp_expect_tok: ?u32 = null,
    s4_uma_disabled: bool = false,
    mtp_swap_eh: bool = false,
    fp8_dense: bool = true,
    all_barriers: bool = false,
    poisoned: bool = false,
    cand_delta: f32 = 0.0,
    total_tokens: u64 = 0,

    pub fn init(allocator: std.mem.Allocator, dev: *agx_dev.AgxDevice, model_dir: []const u8, opts: InitOptions) !Mistral5Agx {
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
        const pattern = switch (root_obj.get("hybrid_layer_pattern") orelse return error.MissingHybridPattern) {
            .string => |s| s,
            else => return error.InvalidHybridPattern,
        };

        var descs: [MAX_LAYER_ENTRIES]m5_nv.LayerDesc = undefined;
        var moe_st_ids: [MAX_MOE_LAYERS]u32 = undefined;
        const counts = try m5_nv.parseHybridPattern(pattern, &descs, &moe_st_ids);
        if (counts.num_gdp > MAX_GDP_LAYERS or counts.num_mqa > MAX_MQA_LAYERS or counts.num_moe > MAX_MOE_LAYERS) return error.UnsupportedLayerCounts;

        const idx_path = try std.fmt.allocPrint(allocator, "{s}/consolidated.safetensors.index.json", .{model_dir});
        defer allocator.free(idx_path);
        const idx_bytes = try weights_mod.readAllFileLinux(allocator, idx_path);
        defer allocator.free(idx_bytes);
        const idx_parsed = try std.json.parseFromSlice(std.json.Value, allocator, idx_bytes, .{});
        defer idx_parsed.deinit();
        const idx_root = switch (idx_parsed.value) {
            .object => |o| o,
            else => return error.InvalidModelIndex,
        };
        const wmap = switch (idx_root.get("weight_map") orelse return error.InvalidModelIndex) {
            .object => |o| o,
            else => return error.InvalidModelIndex,
        };
        const load_mtp = opts.use_mtp and wmap.contains("mtp_linear.weight") and wmap.contains("mtp_layers.0.experts.0.w1.weight");

        var mod = try agx_replay.AgxKernelModule.load(allocator, dev, m5_abi.MISTRAL5_G13X_AGXBIN);
        errdefer mod.deinit(dev);
        const kernels = try m5_abi.M5AgxKernels.bind(&mod);

        const max_ctx = opts.max_ctx;
        const want_ane = opts.ane_prefill and opts.fp8_dense;
        if (opts.ane_prefill and !opts.fp8_dense) std.debug.print("Mistral5Agx: --ane-prefill requires --fp8-dense; falling back to GPU-only\n", .{});
        const sl = ScratchLayout.compute(max_ctx, want_ane);
        const io_layout = IoLayout.compute();

        var scratch_buf = try dev.allocBuffer(sl.total_bytes, false, true, want_ane);
        errdefer dev.freeBuffer(&scratch_buf);
        var logits_buf = try dev.allocBuffer(@as(u64, VOCAB) * 4 * 4, false, true, true);
        errdefer dev.freeBuffer(&logits_buf);
        var io_buf = try dev.allocBuffer(io_layout.total_bytes, false, true, true);
        errdefer dev.freeBuffer(&io_buf);
        @memset(io_buf.hostSlice().?, 0);

        var gdp_param_buf = try dev.allocBuffer(@as(u64, counts.num_gdp) * 48 * 4, false, false, false);
        errdefer dev.freeBuffer(&gdp_param_buf);

        const gdp_state_bytes: u64 = @as(u64, counts.num_gdp) * GDP_NH * GDP_DV * GDP_DK * 4;
        const gdp_conv_bytes: u64 = @as(u64, counts.num_gdp) * (GDP_Q_DIM + GDP_K_DIM + GDP_V_DIM) * 3 * 4;
        var gdp_state_banks: [4]agx_dev.AgxBuffer = .{agx_dev.AgxBuffer{}} ** 4;
        var gdp_conv_banks: [4]agx_dev.AgxBuffer = .{agx_dev.AgxBuffer{}} ** 4;
        errdefer for (0..4) |bi| {
            if (gdp_state_banks[bi].size > 0) dev.freeBuffer(&gdp_state_banks[bi]);
            if (gdp_conv_banks[bi].size > 0) dev.freeBuffer(&gdp_conv_banks[bi]);
        };
        for (0..(if (load_mtp) @as(usize, 4) else 1)) |bi| {
            gdp_state_banks[bi] = try dev.allocBuffer(gdp_state_bytes, false, true, true);
            gdp_conv_banks[bi] = try dev.allocBuffer(gdp_conv_bytes, false, true, true);
        }

        const mqa_kv_bytes: u64 = @as(u64, counts.num_mqa) * @as(u64, max_ctx) * (MQA_KV_DIM * 4 + DSA_HD * 2);
        var mqa_kv_slab = try dev.allocBuffer(mqa_kv_bytes, false, true, true);
        errdefer dev.freeBuffer(&mqa_kv_slab);

        const t_load0 = agx_dev.clockMonotonicNs();
        var loaded = try mw.loadAllWeights(
            allocator,
            dev,
            model_dir,
            wmap,
            &descs,
            &moe_st_ids,
            counts,
            max_ctx,
            opts.fp8_dense,
            load_mtp,
            want_ane,
            &gdp_param_buf,
            &gdp_state_banks,
            &gdp_conv_banks,
            &mqa_kv_slab,
        );
        errdefer {
            if (loaded.mtp) |*m| {
                dev.freeBuffer(&m.logits_buf);
                dev.freeBuffer(&m.kv_slab);
                dev.freeBuffer(&m.expert_slab);
            }
            loaded.wstore.deinit();
        }

        var ane_rig: ?*m5_ane.M5AnePrefillRig = null;
        var ane_uma_reserved: u64 = 0;
        errdefer if (ane_rig) |rig| {
            const retained = rig.deinit(allocator);
            allocator.destroy(rig);
            dev.uma_allocated_bytes -|= (ane_uma_reserved -| retained);
        };
        if (want_ane) {
            const need_ane = ane_tmpls.totalDualDieBytes();
            if (!loaded.ane_host_ptrs_ok) {
                std.debug.print("Mistral5Agx: --ane-prefill missing FP8 host pointers; falling back to GPU-only\n", .{});
            } else if (dev.uma_allocated_bytes + need_ane > dev.uma_budget_bytes) {
                std.debug.print("Mistral5Agx: --ane-prefill needs {d} MiB but only {d} MiB UMA budget remains; falling back to GPU-only\n", .{
                    need_ane / (1024 * 1024), (dev.uma_budget_bytes -| dev.uma_allocated_bytes) / (1024 * 1024),
                });
            } else {
                const rig = try allocator.create(m5_ane.M5AnePrefillRig);
                if (rig.init(allocator)) |_| {
                    ane_rig = rig;
                    ane_uma_reserved = rig.total_bytes;
                    dev.uma_allocated_bytes += ane_uma_reserved;
                } else |err| {
                    allocator.destroy(rig);
                    std.debug.print("Mistral5Agx: --ane-prefill unavailable ({s}); falling back to GPU-only\n", .{@errorName(err)});
                }
            }
        }

        const load_s = @as(f64, @floatFromInt(agx_dev.clockMonotonicNs() - t_load0)) / 1e9;
        const mtp_exp_sz: u64 = if (loaded.mtp) |m| m.expert_slab.size else 0;
        std.debug.print(
            "Mistral5Agx loaded in {d:.1}s: {d} dense tensors ({d} MiB [{s}]) + {d} MXFP4 experts ({d} MiB, mtp={s}, ane_prefill={s}, 100% UMA resident, {d} BOs, ue8m0_zero={d}, ue8m0_ff={d})\n",
            .{
                load_s,                                     loaded.n_dense,                           loaded.wstore.dense_bytes / (1024 * 1024),
                if (opts.fp8_dense) "FP8-E4M3" else "BF16", loaded.total_moe_slabs * MOE_NUM_EXPERTS, (loaded.wstore.expert_bytes + mtp_exp_sz) / (1024 * 1024),
                if (loaded.mtp != null) "on" else "off",    if (ane_rig != null) "on" else "off",     dev.live_binds.items.len,
                loaded.wstore.ue8m0_zero_count,             loaded.wstore.ue8m0_ff_count,
            },
        );

        var self = Mistral5Agx{
            .allocator = allocator,
            .dev = dev,
            .mod = mod,
            .kernels = kernels,
            .wstore = loaded.wstore,
            .sl = sl,
            .io_layout = io_layout,
            .scratch_buf = scratch_buf,
            .logits_buf = logits_buf,
            .io_buf = io_buf,
            .gdp_param_buf = gdp_param_buf,
            .gdp_state_banks = gdp_state_banks,
            .gdp_conv_banks = gdp_conv_banks,
            .mqa_kv_slab = mqa_kv_slab,
            .gdp_state_bytes = gdp_state_bytes,
            .gdp_conv_bytes = gdp_conv_bytes,
            .mqa_kv_bytes = mqa_kv_bytes,
            .ane_rig = ane_rig,
            .ane_uma_reserved = ane_uma_reserved,
            .ane_requested = opts.ane_prefill,
            .num_layers = counts.num_layers,
            .num_gdp = counts.num_gdp,
            .num_mqa = counts.num_mqa,
            .num_moe = counts.num_moe,
            .layers = loaded.layers,
            .gdp_caches = loaded.gdp_caches,
            .mqa_caches = loaded.mqa_caches,
            .mtp = loaded.mtp,
            .tok_embeddings = loaded.tok_embeddings,
            .output_norm = loaded.output_norm,
            .output_weight = loaded.output_weight,
            .lm_fp8_weight = loaded.lm_fp8_weight,
            .lm_err_coeff_va = loaded.lm_err_coeff_va,
            .readout_read = loaded.readout_read,
            .max_ctx = max_ctx,
            .mtp_swap_eh = opts.mtp_swap_eh,
            .fp8_dense = opts.fp8_dense,
            .all_barriers = opts.all_barriers,
        };
        try self.resetState();
        return self;
    }

    pub fn clearGraphs(self: *Mistral5Agx) void {
        const cc = agx_replay.AgxReplayGraph.clearCache;
        cc(self.dev, &self.graphs);
        cc(self.dev, &self.s2_verify_graphs);
        cc(self.dev, &self.s4_verify_graphs);
        cc(self.dev, &self.mtp_observe_graphs);
        cc(self.dev, &self.mtp_draft_graphs);
        cc(self.dev, &self.mtp_draft3_graphs);
        cc(self.dev, &self.mtp_s4_obs_graphs);
        cc(self.dev, &self.mtp_s4_draft1_graphs);
        cc(self.dev, &self.exact_graphs);
        cc(self.dev, &self.exact_mtp_graphs);
        cc(self.dev, &self.mtp_observe_tail_graph);
        cc(self.dev, &self.save_tail_graph);
        cc(self.dev, &self.head_bf16_s1_graph);
        cc(self.dev, &self.head_bf16_s2_graph);
        if (self.ane_plan) |p| {
            p.deinit(self.dev);
            self.allocator.destroy(p);
            self.ane_plan = null;
        }
    }

    pub fn deinitChecked(self: *Mistral5Agx) !void {
        if (self.dev.quarantined) return error.DeviceQuarantined;
        self.clearGraphs();
        var ane_err: ?anyerror = null;
        if (self.ane_rig) |rig| {
            const res = rig.deinitAndReport(self.allocator);
            self.allocator.destroy(rig);
            self.dev.uma_allocated_bytes -|= (self.ane_uma_reserved -| res.retained_bytes);
            self.ane_uma_reserved = res.retained_bytes;
            self.ane_rig = null;
            if (res.quarantined or res.retained_bos > 0) ane_err = error.AneTeardownIncomplete;
        }
        if (self.mtp) |*m| {
            self.dev.freeBuffer(&m.logits_buf);
            self.dev.freeBuffer(&m.kv_slab);
            self.dev.freeBuffer(&m.expert_slab);
            self.mtp = null;
        }
        self.dev.freeBuffer(&self.mqa_kv_slab);
        for (0..4) |bi| {
            if (self.gdp_conv_banks[bi].size > 0) self.dev.freeBuffer(&self.gdp_conv_banks[bi]);
            if (self.gdp_state_banks[bi].size > 0) self.dev.freeBuffer(&self.gdp_state_banks[bi]);
        }
        self.dev.freeBuffer(&self.gdp_param_buf);
        self.dev.freeBuffer(&self.io_buf);
        self.dev.freeBuffer(&self.logits_buf);
        self.dev.freeBuffer(&self.scratch_buf);
        self.wstore.deinit();
        self.mod.deinit(self.dev);
        if (ane_err) |e| return e;
    }

    pub fn deinit(self: *Mistral5Agx) void {
        self.deinitChecked() catch {};
    }

    pub fn isDeviceFaulted(self: *const Mistral5Agx) bool {
        return self.dev.quarantined;
    }

    pub fn setCandDelta(self: *Mistral5Agx, delta: f32) void {
        if (!self.isDeviceFaulted() and !self.poisoned) self.cand_delta = delta;
    }

    pub fn setLmForceFull(self: *Mistral5Agx, force: bool) void {
        if (!self.isDeviceFaulted() and !self.poisoned) self.lm_force_full = force;
    }

    pub fn isAnePrefillActive(self: *const Mistral5Agx) bool {
        if (self.num_moe == 0) return false;
        return if (self.ane_rig) |rig| !rig.quarantined else false;
    }

    pub fn aneChunksExecuted(self: *const Mistral5Agx) u64 {
        return if (self.ane_rig) |rig| rig.chunks_executed else 0;
    }

    pub fn aneStats(self: *const Mistral5Agx) AneStats {
        if (self.ane_rig) |rig| return .{
            .requested = self.ane_requested,
            .active = !rig.quarantined and self.num_moe > 0,
            .quarantined = rig.quarantined,
            .chunks_executed = rig.chunks_executed,
            .max_abs_x = rig.max_abs_x,
            .max_abs_y = rig.max_abs_y,
            .total_non_finite = rig.total_non_finite,
            .ane_bytes = rig.total_bytes,
            .active_bos = rig.activeBos(),
            .prof_open_ns = rig.prof_open_ns,
            .prof_gdp_split_ns = rig.prof_gdp_split_ns,
            .prof_gdp_ane_ns = rig.prof_gdp_ane_ns,
            .prof_w1_ane_ns = rig.prof_w1_ane_ns,
            .prof_w1_total_ns = rig.prof_w1_total_ns,
            .prof_mid_ns = rig.prof_mid_ns,
            .prof_w2_ane_ns = rig.prof_w2_ane_ns,
            .prof_w2_total_ns = rig.prof_w2_total_ns,
            .prof_post_ns = rig.prof_post_ns,
        };
        return .{ .requested = self.ane_requested };
    }

    fn resetTransientState(self: *Mistral5Agx) void {
        self.pos = 0;
        self.gdp_bank_idx = 0;
        self.mtp_pos = 0;
        self.mtp_ready = false;
        self.mtp_pending_mode = .none;
        self.valid_logit_slots = 0;
        self.mtp_redraft_ready = false;
        self.mtp_expect_tok = null;
        self.poisoned = false;
    }

    pub fn resetState(self: *Mistral5Agx) !void {
        if (self.isDeviceFaulted()) return error.DeviceFaulted;
        self.poisoned = true;
        @memset(self.gdp_state_banks[0].hostSlice().?[0..@intCast(self.gdp_state_bytes)], 0);
        @memset(self.gdp_conv_banks[0].hostSlice().?[0..@intCast(self.gdp_conv_bytes)], 0);
        capabilities.cpuStoreFence();
        self.resetTransientState();
    }

    pub fn resetCache(self: *Mistral5Agx) !void {
        try self.resetState();
    }

    pub fn scrubSessionMemoryChecked(self: *Mistral5Agx) !void {
        if (self.isDeviceFaulted()) return error.DeviceFaulted;
        self.poisoned = true;
        for (0..4) |bi| {
            if (self.gdp_state_banks[bi].size > 0) std.crypto.secureZero(u8, self.gdp_state_banks[bi].hostSlice().?);
            if (self.gdp_conv_banks[bi].size > 0) std.crypto.secureZero(u8, self.gdp_conv_banks[bi].hostSlice().?);
        }
        std.crypto.secureZero(u8, self.mqa_kv_slab.hostSlice().?);
        if (self.mtp) |*m| std.crypto.secureZero(u8, m.kv_slab.hostSlice().?);
        std.crypto.secureZero(u8, self.scratch_buf.hostSlice().?);
        std.crypto.secureZero(u8, self.logits_buf.hostSlice().?);
        std.crypto.secureZero(u8, self.io_buf.hostSlice().?);
        if (self.ane_rig) |rig| rig.scrubActivationBuffers();
        capabilities.cpuStoreFence();
        self.resetTransientState();
    }

    pub fn capturePrefixSnapshot(self: *Mistral5Agx, allocator: std.mem.Allocator, prefix_tokens: []const u32) !PrefixSnapshot {
        return m5_snap.capturePrefixSnapshot(self, allocator, prefix_tokens);
    }
    pub fn restorePrefixSnapshot(self: *Mistral5Agx, snap: *const PrefixSnapshot) !void {
        return m5_snap.restorePrefixSnapshot(self, snap);
    }
    pub fn captureAgxPrefixSnapshot(self: *Mistral5Agx, allocator: std.mem.Allocator, prefix_tokens: []const u32, observe_mtp: bool) !AgxPrefixSnapshot {
        return m5_snap.captureAgxPrefixSnapshot(self, allocator, prefix_tokens, observe_mtp);
    }
    pub fn restoreAgxPrefixSnapshot(self: *Mistral5Agx, snap: *const AgxPrefixSnapshot) !void {
        return m5_snap.restoreAgxPrefixSnapshot(self, snap);
    }

    pub fn lastMaxLogit(self: *Mistral5Agx) f32 {
        capabilities.cpuLoadFence();
        return self.ioPtr([4]f32, self.io_layout.out_val)[0];
    }

    pub fn buildDistForSlot(
        self: *Mistral5Agx,
        slot: usize,
        cfg: sampler.SampleConfig,
        seen_counts: ?*const std.AutoHashMapUnmanaged(u32, u32),
    ) !sampler.FilteredDist {
        if (slot >= self.valid_logit_slots) return error.InvalidLogitSlot;
        if (self.isDeviceFaulted()) return error.DeviceFaulted;
        capabilities.cpuLoadFence();

        const active_delta = self.ioPtr(f32, self.io_layout.cand_delta).*;
        if (active_delta > 0.0 and !cfg.hasPenalties() and cfg.top_k >= 1 and cfg.top_k <= sampler.FilteredDist.MAX_CANDS) {
            const cnt = self.ioPtr([4]u32, self.io_layout.cand_cnt)[slot];
            const min_p_exact = cfg.min_p > 0.0 and cfg.min_p < 1.0 and cfg.top_p >= 1.0 and active_delta >= -@log(cfg.min_p) * cfg.temperature;
            if (cnt >= 1 and cnt <= MAX_CANDS and (active_delta >= 11.5 * cfg.temperature or min_p_exact or cnt >= cfg.top_k)) {
                const cids_all = self.ioPtr([4][MAX_CANDS]u32, self.io_layout.cand_ids);
                const cvals_all = self.ioPtr([4][MAX_CANDS]f32, self.io_layout.cand_vals);
                return sampler.buildFilteredDistFromCands(cids_all[slot][0..cnt], cvals_all[slot][0..cnt], cfg);
            }
        }
        if (!self.lm_full_logits_valid[slot]) try self.materializeFullBf16LogitsForSlot(slot);
        const f32_ptr: [*]const f32 = @ptrCast(@alignCast(self.logits_buf.hostSlice().?.ptr));
        return sampler.buildFilteredDistF32(f32_ptr[slot * VOCAB .. (slot + 1) * VOCAB], cfg, seen_counts);
    }

    pub inline fn usesTwoStageLmHead(self: *const Mistral5Agx, n_logits: u32) bool {
        return (n_logits == 1 or n_logits == 2) and self.lm_err_coeff_va != 0 and self.lm_fp8_weight.scale_addr != 0;
    }

    fn materializeFullBf16LogitsForSlot(self: *Mistral5Agx, slot: usize) !void {
        if (slot >= 4) return error.InvalidLogitSlot;
        errdefer self.poisoned = true;
        const is_s2 = (self.lm_last_width == 2);
        const slot_g = if (is_s2) &self.head_bf16_s2_graph else &self.head_bf16_s1_graph;
        if (slot_g.* == null) {
            var g = agx_replay.AgxReplayGraph.init(self.allocator);
            errdefer g.deinit(self.dev);
            g.leading_barrier = .g13x;
            try self.emitLinear(&g, self.dAddr(self.sl.lm_x_save), self.output_weight, self.logits_buf.gpu_va, 0, VOCAB, DIM, if (is_s2) 2 else 1, 2, true);
            try g.compile(self.dev, &self.mod, false);
            slot_g.* = g;
        }
        _ = try slot_g.*.?.submitAndWait(self.dev, STEP_TIMEOUT_NS);
        capabilities.cpuLoadFence();
        self.lm_full_logits_valid[0] = true;
        if (is_s2) self.lm_full_logits_valid[1] = true;
    }

    fn recoverTwoStageOverflow(self: *Mistral5Agx, width: u32, pos0: u32, repair_mtp_slot1: bool) !void {
        if (width != 1 and width != 2) return error.InvalidBatchSize;
        self.lm_last_width = @intCast(width);
        self.lm_full_logits_valid = .{ false, false, false, false };
        try self.materializeFullBf16LogitsForSlot(0);

        const f32_ptr: [*]const f32 = @ptrCast(@alignCast(self.logits_buf.hostSlice().?.ptr));
        const out_tok = self.ioPtr([4]u32, self.io_layout.out_tok);
        const out_val = self.ioPtr([4]f32, self.io_layout.out_val);
        const cand_cnt = self.ioPtr([4]u32, self.io_layout.cand_cnt);
        for (0..width) |slot| {
            var best_i: u32 = 0;
            var best_v: f32 = -std.math.inf(f32);
            var have_any: bool = false;
            for (f32_ptr[slot * VOCAB .. (slot + 1) * VOCAB], 0..) |v, idx| {
                if (std.math.isNan(v)) continue;
                if (!have_any or v > best_v) {
                    best_v = v;
                    best_i = @intCast(idx);
                    have_any = true;
                }
            }
            if (!have_any) return error.InvalidModelOutput;
            out_tok[slot] = best_i;
            out_val[slot] = best_v;
            cand_cnt[slot] = 0;
        }
        capabilities.cpuStoreFence();

        if (repair_mtp_slot1 and width == 2 and self.mtp != null) {
            self.ioPtr(u32, self.io_layout.mtp_tok_id).* = out_tok[1];
            self.ioPtr(u32, self.io_layout.mtp_pos).* = pos0 + 1;
            capabilities.cpuStoreFence();
            const dg = try self.getOrCompileMtpDraftGraph(true, pos0 + 2 > DSA_TOPK);
            _ = try dg.submitAndWait(self.dev, STEP_TIMEOUT_NS);
            capabilities.cpuLoadFence();
        }
    }

    pub inline fn dAddr(self: *const Mistral5Agx, off: u64) u64 {
        return self.scratch_buf.gpu_va + off;
    }
    pub inline fn ioAddr(self: *const Mistral5Agx, off: u64) u64 {
        return self.io_buf.gpu_va + off;
    }
    pub inline fn ioPtr(self: *Mistral5Agx, comptime T: type, off: u64) *T {
        return @ptrCast(@alignCast(self.io_buf.hostSlice().?.ptr + @as(usize, @intCast(off))));
    }
    pub inline fn scratchBf16Ptr(self: *const Mistral5Agx, off: u64) [*]u16 {
        return @ptrCast(@alignCast(self.scratch_buf.hostSlice().?.ptr + @as(usize, @intCast(off))));
    }
    pub inline fn bar(self: *const Mistral5Agx, want_barrier: bool) agx_replay.BarrierKind {
        return if (self.all_barriers or want_barrier) .g13x else .none;
    }

    // -------------------------------------------------------------------------
    // Composable TypedKernel emitters (shared by forward, MTP, and ANE plan)
    // -------------------------------------------------------------------------

    pub const emitLinear = m5_graphs.emitLinear;
    pub const emitDsaScoreAndTopk = m5_graphs.emitDsaScoreAndTopk;
    pub const emitGdpPrefillBody = m5_graphs.emitGdpPrefillBody;
    pub const emitMqaKvAndDsa = m5_graphs.emitMqaKvAndDsa;
    pub const emitMoeRouter = m5_graphs.emitMoeRouter;
    pub const emitMoeCombineNorm = m5_graphs.emitMoeCombineNorm;
    pub const layerOpenNorm = m5_graphs.layerOpenNorm;
    pub const emitOpenNorm = m5_graphs.emitOpenNorm;
    pub const emitWideWriteMaybeFuse = m5_graphs.emitWideWriteMaybeFuse;
    const emitMtpMix = m5_graphs.emitMtpMix;
    const recordForwardGraph = m5_graphs.recordForwardGraph;
    const recordMtpCore = m5_graphs.recordMtpCore;
    const recordMtpCoreAt = m5_graphs.recordMtpCoreAt;

    // -------------------------------------------------------------------------
    // Cached replay graph compilation + bounded exact-S LRU
    // -------------------------------------------------------------------------

    fn pow2Idx(S: u32) ?u4 {
        if (S == 0 or S > MAX_BATCH or (S & (S - 1)) != 0) return null;
        return @intCast(@ctz(S));
    }

    fn findOrEvictLru(self: *Mistral5Agx, comptime EntryT: type, slots: *[EXACT_GRAPH_SLOTS]?EntryT, key: anytype) struct { hit: ?*agx_replay.AgxReplayGraph, victim: usize } {
        var victim: usize = 0;
        var oldest: u64 = std.math.maxInt(u64);
        var found_empty = false;
        for (slots, 0..) |*slot, i| {
            if (slot.*) |*e| {
                if (std.meta.eql(e.key, key)) {
                    self.exact_lru_clock +%= 1;
                    e.lru = self.exact_lru_clock;
                    return .{ .hit = &e.graph, .victim = i };
                }
                if (!found_empty and e.lru < oldest) {
                    oldest = e.lru;
                    victim = i;
                }
            } else if (!found_empty) {
                victim = i;
                found_empty = true;
            }
        }
        if (slots[victim]) |*old| {
            if (!self.isDeviceFaulted() and !self.poisoned) old.graph.deinit(self.dev);
            slots[victim] = null;
        }
        return .{ .hit = null, .victim = victim };
    }

    fn getOrCompileGraph(self: *Mistral5Agx, gdp_bank: u2, p2: u4, need_sparse: bool, compute_logits: bool, force_full_lm: bool) !*agx_replay.AgxReplayGraph {
        const sp_idx: usize = @intFromBool(need_sparse);
        const lg_idx: usize = if (!compute_logits) 0 else if (force_full_lm) 2 else 1;
        if (self.graphs[gdp_bank][p2][sp_idx][lg_idx] == null) {
            var g = agx_replay.AgxReplayGraph.init(self.allocator);
            errdefer g.deinit(self.dev);
            try self.recordForwardGraph(&g, @as(u32, 1) << p2, gdp_bank, .{ null, null, null }, null, need_sparse, if (compute_logits) 1 else 0, force_full_lm);
            try g.compile(self.dev, &self.mod, true);
            self.graphs[gdp_bank][p2][sp_idx][lg_idx] = g;
        }
        return &self.graphs[gdp_bank][p2][sp_idx][lg_idx].?;
    }

    fn getOrCompileMtpObserveGraph(self: *Mistral5Agx, p2: u4, need_sparse: bool) !*agx_replay.AgxReplayGraph {
        const mtp = &(self.mtp orelse return error.MtpNotLoaded);
        const sp_idx: usize = @intFromBool(need_sparse);
        if (self.mtp_observe_graphs[p2][sp_idx] == null) {
            const S: u32 = @as(u32, 1) << p2;
            var g = agx_replay.AgxReplayGraph.init(self.allocator);
            errdefer g.deinit(self.dev);
            g.leading_barrier = .g13x;
            try self.emitMtpMix(&g, mtp, S, self.ioAddr(self.io_layout.tok_ids), self.dAddr(self.sl.streams), self.dAddr(self.sl.mtp_eh), 0, NUM_STREAMS, true);
            try self.recordMtpCore(&g, mtp, S, need_sparse, false);
            try g.compile(self.dev, &self.mod, true);
            self.mtp_observe_graphs[p2][sp_idx] = g;
        }
        return &self.mtp_observe_graphs[p2][sp_idx].?;
    }

    fn getOrCompileGraphExact(self: *Mistral5Agx, S: u32, gdp_bank: u2, need_sparse: bool, compute_logits: bool, force_full_lm: bool) !*agx_replay.AgxReplayGraph {
        if (pow2Idx(S)) |p2| return self.getOrCompileGraph(gdp_bank, p2, need_sparse, compute_logits, force_full_lm);
        if (S < 8 or S > MAX_BATCH) return error.InvalidBatchSize;
        const lg_idx: u2 = if (!compute_logits) 0 else if (force_full_lm) 2 else 1;
        const key = ExactGraphKey{ .S = S, .gdp_bank = gdp_bank, .need_sparse = need_sparse, .lg_idx = lg_idx };
        const res = self.findOrEvictLru(ExactGraphEntry, &self.exact_graphs, key);
        if (res.hit) |h| return h;

        var g = agx_replay.AgxReplayGraph.init(self.allocator);
        errdefer g.deinit(self.dev);
        try self.recordForwardGraph(&g, S, gdp_bank, .{ null, null, null }, null, need_sparse, if (compute_logits) 1 else 0, force_full_lm);
        try g.compile(self.dev, &self.mod, true);
        self.exact_lru_clock +%= 1;
        self.exact_graphs[res.victim] = .{ .key = key, .lru = self.exact_lru_clock, .graph = g };
        return &self.exact_graphs[res.victim].?.graph;
    }

    fn getOrCompileMtpObserveExact(self: *Mistral5Agx, S_obs: u32, need_sparse: bool, save_tail_slot: ?u32) !*agx_replay.AgxReplayGraph {
        if (save_tail_slot == null) {
            if (pow2Idx(S_obs)) |p2| return self.getOrCompileMtpObserveGraph(p2, need_sparse);
        }
        const mtp = &(self.mtp orelse return error.MtpNotLoaded);
        const key = ExactMtpKey{ .S_obs = S_obs, .need_sparse = need_sparse, .save_tail_slot = save_tail_slot };
        const res = self.findOrEvictLru(ExactMtpEntry, &self.exact_mtp_graphs, key);
        if (res.hit) |h| return h;

        var g = agx_replay.AgxReplayGraph.init(self.allocator);
        errdefer g.deinit(self.dev);
        g.leading_barrier = .g13x;
        try self.emitMtpMix(&g, mtp, S_obs, self.ioAddr(self.io_layout.tok_ids), self.dAddr(self.sl.streams), self.dAddr(self.sl.mtp_eh), 0, NUM_STREAMS, true);
        try self.recordMtpCore(&g, mtp, S_obs, need_sparse, false);
        if (save_tail_slot) |tail_row| {
            try self.emitMtpMix(&g, mtp, 1, self.ioAddr(self.io_layout.tok_ids), self.dAddr(self.sl.streams) + @as(u64, tail_row) * NUM_STREAMS * DIM * 2, self.dAddr(self.sl.mtp_eh), self.dAddr(self.sl.mtp_h_tail), NUM_STREAMS, true);
        }
        try g.compile(self.dev, &self.mod, true);
        self.exact_lru_clock +%= 1;
        self.exact_mtp_graphs[res.victim] = .{ .key = key, .lru = self.exact_lru_clock, .graph = g };
        return &self.exact_mtp_graphs[res.victim].?.graph;
    }

    fn getOrCompileMtpDraftGraph(self: *Mistral5Agx, use_slot1: bool, need_sparse: bool) !*agx_replay.AgxReplayGraph {
        const mtp = &(self.mtp orelse return error.MtpNotLoaded);
        const slot = &self.mtp_draft_graphs[@intFromBool(use_slot1)][@intFromBool(need_sparse)];
        if (slot.* == null) {
            var g = agx_replay.AgxReplayGraph.init(self.allocator);
            errdefer g.deinit(self.dev);
            g.leading_barrier = .g13x;
            try self.emitMtpMix(&g, mtp, 1, self.ioAddr(self.io_layout.mtp_tok_id), self.dAddr(if (use_slot1) self.sl.mtp_h_slot1 else self.sl.mtp_h_tail), self.dAddr(self.sl.mtp_eh), 0, 1, true);
            try self.recordMtpCore(&g, mtp, 1, need_sparse, true);
            try g.compile(self.dev, &self.mod, true);
            slot.* = g;
        }
        return &slot.*.?;
    }

    fn getOrCompileS2VerifyGraph(self: *Mistral5Agx, bank: u2, need_sparse: bool, force_full_lm: bool) !*agx_replay.AgxReplayGraph {
        const mtp = &(self.mtp orelse return error.MtpNotLoaded);
        const slot = &self.s2_verify_graphs[bank][@intFromBool(need_sparse)][@intFromBool(force_full_lm)];
        if (slot.* == null) {
            var g = agx_replay.AgxReplayGraph.init(self.allocator);
            errdefer g.deinit(self.dev);
            try self.recordForwardGraph(&g, 2, bank, .{ bank +% 1, null, null }, bank +% 2, need_sparse, 2, force_full_lm);
            try self.emitMtpMix(&g, mtp, 1, self.ioAddr(self.io_layout.tok_ids) + 4, self.dAddr(self.sl.streams), self.dAddr(self.sl.mtp_eh), self.dAddr(self.sl.mtp_h_tail), NUM_STREAMS, false);
            try self.emitMtpMix(&g, mtp, 1, self.ioAddr(self.io_layout.out_tok) + 4, self.dAddr(self.sl.streams) + @as(u64, NUM_STREAMS) * DIM * 2, self.dAddr(self.sl.mtp_eh) + @as(u64, DIM) * 4, self.dAddr(self.sl.mtp_h_slot1), NUM_STREAMS, true);
            try self.recordMtpCore(&g, mtp, 2, need_sparse, true);
            try g.compile(self.dev, &self.mod, true);
            slot.* = g;
        }
        return &slot.*.?;
    }

    fn getOrCompileS4VerifyGraph(self: *Mistral5Agx, bank: u2, need_sparse: bool) !*agx_replay.AgxReplayGraph {
        const mtp = &(self.mtp orelse return error.MtpNotLoaded);
        const slot = &self.s4_verify_graphs[bank][@intFromBool(need_sparse)];
        if (slot.* == null) {
            var g = agx_replay.AgxReplayGraph.init(self.allocator);
            errdefer g.deinit(self.dev);
            try self.recordForwardGraph(&g, 4, bank, .{ bank +% 1, bank +% 2, bank +% 3 }, bank, need_sparse, 4, true);
            try self.emitMtpMix(&g, mtp, 4, self.ioAddr(self.io_layout.tok_ids), self.dAddr(self.sl.streams), self.dAddr(self.sl.mtp_eh), self.dAddr(self.sl.mtp_h_slots), NUM_STREAMS, true);
            try g.compile(self.dev, &self.mod, true);
            slot.* = g;
        }
        return &slot.*.?;
    }

    fn getOrCompileMtpS4ObsGraph(self: *Mistral5Agx, obs_n: u32) !*agx_replay.AgxReplayGraph {
        std.debug.assert(obs_n >= 1 and obs_n <= 4);
        const mtp = &(self.mtp orelse return error.MtpNotLoaded);
        const slot = &self.mtp_s4_obs_graphs[obs_n - 1];
        if (slot.* == null) {
            var g = agx_replay.AgxReplayGraph.init(self.allocator);
            errdefer g.deinit(self.dev);
            g.leading_barrier = .g13x;
            try self.emitMtpMix(&g, mtp, obs_n, self.ioAddr(self.io_layout.mtp_obs_toks), self.dAddr(self.sl.mtp_h_slots), self.dAddr(self.sl.mtp_eh), 0, 1, true);
            try self.recordMtpCoreAt(&g, mtp, obs_n, self.ioAddr(self.io_layout.mtp_pos_arr), false, false, self.ioAddr(self.io_layout.mtp_draft_toks), self.ioAddr(self.io_layout.mtp_draft_vals));
            try g.compile(self.dev, &self.mod, true);
            slot.* = g;
        }
        return &slot.*.?;
    }

    fn getOrCompileMtpS4Draft1Graph(self: *Mistral5Agx, obs_cnt: u32, need_sparse: bool) !*agx_replay.AgxReplayGraph {
        std.debug.assert(obs_cnt <= 3);
        const mtp = &(self.mtp orelse return error.MtpNotLoaded);
        const slot = &self.mtp_s4_draft1_graphs[obs_cnt][@intFromBool(need_sparse)];
        if (slot.* == null) {
            var g = agx_replay.AgxReplayGraph.init(self.allocator);
            errdefer g.deinit(self.dev);
            g.leading_barrier = .g13x;
            const pos_arr_va = self.ioAddr(self.io_layout.mtp_pos_arr);
            const draft_toks_va = self.ioAddr(self.io_layout.mtp_draft_toks);
            const draft_vals_va = self.ioAddr(self.io_layout.mtp_draft_vals);
            if (obs_cnt > 0) {
                try self.emitMtpMix(&g, mtp, obs_cnt, self.ioAddr(self.io_layout.mtp_obs_toks), self.dAddr(self.sl.mtp_h_slots), self.dAddr(self.sl.mtp_eh), 0, 1, true);
                try self.recordMtpCoreAt(&g, mtp, obs_cnt, pos_arr_va, false, false, draft_toks_va, draft_vals_va);
            }
            try self.emitMtpMix(&g, mtp, 1, self.ioAddr(self.io_layout.mtp_tok_id), self.dAddr(self.sl.mtp_h_tail), self.dAddr(self.sl.mtp_eh), 0, 1, true);
            try self.recordMtpCoreAt(&g, mtp, 1, pos_arr_va + 4, need_sparse, true, draft_toks_va, draft_vals_va);
            try g.compile(self.dev, &self.mod, true);
            slot.* = g;
        }
        return &slot.*.?;
    }

    fn ensureS4CommitGraphsReady(self: *Mistral5Agx, need_sparse: bool) !void {
        for (1..5) |n| _ = try self.getOrCompileMtpS4ObsGraph(@intCast(n));
        for (0..4) |c| _ = try self.getOrCompileMtpS4Draft1Graph(@intCast(c), need_sparse);
    }

    fn getOrCompileMtpDraft3Graph(self: *Mistral5Agx, obs_cnt: u32, need_sparse: bool, do_draft: bool) !*agx_replay.AgxReplayGraph {
        const mtp = &(self.mtp orelse return error.MtpNotLoaded);
        const slot = &self.mtp_draft3_graphs[obs_cnt][@intFromBool(need_sparse)][@intFromBool(do_draft)];
        if (slot.* == null) {
            var g = agx_replay.AgxReplayGraph.init(self.allocator);
            errdefer g.deinit(self.dev);
            g.leading_barrier = .g13x;
            const pos_arr_va = self.ioAddr(self.io_layout.mtp_pos_arr);
            const draft_toks_va = self.ioAddr(self.io_layout.mtp_draft_toks);
            const draft_vals_va = self.ioAddr(self.io_layout.mtp_draft_vals);

            if (obs_cnt > 0) {
                try self.emitMtpMix(&g, mtp, obs_cnt, self.ioAddr(self.io_layout.mtp_obs_toks), self.dAddr(self.sl.mtp_h_slots), self.dAddr(self.sl.mtp_eh), 0, 1, true);
                try self.recordMtpCoreAt(&g, mtp, obs_cnt, pos_arr_va, need_sparse, false, draft_toks_va, draft_vals_va);
            }
            if (do_draft) {
                const steps = .{
                    .{ self.ioAddr(self.io_layout.mtp_tok_id), self.dAddr(self.sl.mtp_h_tail), @as(u64, 4), @as(u64, 0) },
                    .{ draft_toks_va, self.dAddr(self.sl.mtp_x), @as(u64, 8), @as(u64, 4) },
                    .{ draft_toks_va + 4, self.dAddr(self.sl.mtp_x), @as(u64, 12), @as(u64, 8) },
                };
                inline for (steps) |st| {
                    try self.emitMtpMix(&g, mtp, 1, st[0], st[1], self.dAddr(self.sl.mtp_eh), 0, 1, true);
                    try self.recordMtpCoreAt(&g, mtp, 1, pos_arr_va + st[2], need_sparse, true, draft_toks_va + st[3], draft_vals_va + st[3]);
                }
            }
            try g.compile(self.dev, &self.mod, true);
            slot.* = g;
        }
        return &slot.*.?;
    }

    // -------------------------------------------------------------------------
    // Public inference API (forwardBatch, prefill, decodeOne, S=2 & S=4 MTP)
    // -------------------------------------------------------------------------

    fn finishTwoStageCheck(self: *Mistral5Agx, run_2stage: bool, width: u32, pos0: u32, compute_logits: bool, repair_mtp_slot1: bool) !void {
        const ovf_out = self.ioPtr(u32, self.io_layout.lm_overflow).*;
        if (run_2stage) {
            if (!self.force_2stage_overflow) {
                self.lm_2stage_calls += 1;
                if (ovf_out != 0) self.lm_2stage_fallbacks += 1;
            }
            if (ovf_out != 0) {
                try self.recoverTwoStageOverflow(width, pos0, repair_mtp_slot1);
            } else {
                self.lm_full_logits_valid = .{ false, false, false, false };
            }
        } else {
            self.lm_full_logits_valid = .{ compute_logits, compute_logits and width >= 2, false, false };
        }
    }

    fn forwardSingle(
        self: *Mistral5Agx,
        tokens: []const u32,
        compute_logits: bool,
        samp_cfg: ?sampler.SampleConfig,
        rng: ?*std.Random.Xoshiro256,
        seen_counts: ?*const std.AutoHashMapUnmanaged(u32, u32),
    ) !StepTiming {
        const t0 = agx_dev.clockMonotonicNs();
        const S: u32 = @intCast(tokens.len);
        const pos0 = self.pos;
        const need_sparse = (pos0 + S > DSA_TOPK);

        const tok_dst = self.ioPtr([MAX_BATCH]u32, self.io_layout.tok_ids);
        for (tokens, 0..) |t, i| tok_dst[i] = t;
        self.ioPtr(u32, self.io_layout.cur_pos).* = pos0;

        const want_sample = if (samp_cfg) |cfg| !cfg.isGreedy() else false;
        var fused_delta: f32 = 0.0;
        var can_compact = false;
        if (compute_logits) {
            if (self.cand_delta > 0.0) {
                can_compact = true;
                fused_delta = self.cand_delta;
            } else if (want_sample) {
                const cfg = samp_cfg.?;
                if (!cfg.hasPenalties() and cfg.top_k >= 1 and cfg.top_k <= sampler.FilteredDist.MAX_CANDS) {
                    var d = @max(3.5, cfg.temperature * 11.5);
                    if (cfg.min_p > 0.0 and cfg.min_p < 1.0 and cfg.top_p >= 1.0) d = @min(d, -@log(cfg.min_p) * cfg.temperature + 0.5);
                    if (d <= 10.5) {
                        can_compact = true;
                        fused_delta = d;
                    }
                }
            }
        }
        const force_full = self.lm_force_full or (compute_logits and want_sample and !can_compact);
        const run_2stage = compute_logits and self.usesTwoStageLmHead(1) and !force_full;
        self.ioPtr(f32, self.io_layout.cand_delta).* = fused_delta;
        self.ioPtr(u32, self.io_layout.lm_overflow).* = @intFromBool(run_2stage and self.force_2stage_overflow);
        if (compute_logits) self.ioPtr([4]u32, self.io_layout.out_tok)[0] = 0xffffffff;
        capabilities.cpuStoreFence();

        errdefer self.poisoned = true;
        if (S == MAX_BATCH and !compute_logits and self.isAnePrefillActive()) {
            _ = try m5_ane_plan.executeS1024Chunk(self, need_sparse);
        } else {
            const g = try self.getOrCompileGraphExact(S, self.gdp_bank_idx, need_sparse, compute_logits, force_full);
            _ = try g.submitAndWait(self.dev, STEP_TIMEOUT_NS);
        }
        capabilities.cpuLoadFence();

        self.pos += S;
        self.total_tokens += S;
        self.valid_logit_slots = if (compute_logits) 1 else 0;
        self.lm_last_width = if (compute_logits) 1 else 0;
        try self.finishTwoStageCheck(run_2stage, 1, pos0, compute_logits, false);

        var tok: u32 = 0;
        if (compute_logits) {
            tok = self.ioPtr([4]u32, self.io_layout.out_tok)[0];
            if (tok >= VOCAB) return error.InvalidModelOutput;
            if (want_sample and rng != null) {
                const dist = try self.buildDistForSlot(0, samp_cfg.?, seen_counts);
                if (dist.len > 0) tok = dist.sample(rng.?);
            }
        }
        return .{ .token_id = tok, .elapsed_ns = agx_dev.clockMonotonicNs() -| t0, .pos_after = self.pos };
    }

    pub fn forwardBatch(
        self: *Mistral5Agx,
        tokens: []const u32,
        compute_logits: bool,
        samp_cfg: ?sampler.SampleConfig,
        rng: ?*std.Random.Xoshiro256,
        seen_counts: ?*const std.AutoHashMapUnmanaged(u32, u32),
    ) !StepTiming {
        if (self.isDeviceFaulted()) return error.DeviceFaulted;
        if (self.poisoned) return error.ModelPoisoned;
        if (self.mtp_pending_mode != .none) return error.MtpVerifyPending;
        if (tokens.len == 0) return error.InvalidBatchSize;
        if (self.pos + tokens.len > self.max_ctx) return error.ContextOverflow;
        for (tokens) |t| if (t >= VOCAB) return error.TokenOutOfRange;
        self.mtp_ready = false;
        self.mtp_expect_tok = null;

        const t0 = agx_dev.clockMonotonicNs();
        var off: usize = 0;
        var last_res: StepTiming = .{ .token_id = 0, .elapsed_ns = 0, .pos_after = self.pos };
        while (off < tokens.len) {
            var seg_rem = tokens.len - off;
            if (self.pos < DSA_TOPK and self.pos + seg_rem > DSA_TOPK) seg_rem = DSA_TOPK - self.pos;
            const take = takeChunkSize(@min(@as(usize, MAX_BATCH), seg_rem));
            const is_last = (off + take == tokens.len);
            last_res = try self.forwardSingle(tokens[off .. off + take], compute_logits and is_last, if (is_last) samp_cfg else null, if (is_last) rng else null, seen_counts);
            off += take;
        }
        last_res.elapsed_ns = agx_dev.clockMonotonicNs() -| t0;
        return last_res;
    }

    pub fn prefillTokens(self: *Mistral5Agx, tokens: []const u32, samp_cfg: ?sampler.SampleConfig, rng: ?*std.Random.Xoshiro256, seen_counts: ?*const std.AutoHashMapUnmanaged(u32, u32)) !StepTiming {
        return self.forwardBatch(tokens, true, samp_cfg, rng, seen_counts);
    }

    pub fn decodeOne(self: *Mistral5Agx, token: u32, samp_cfg: ?sampler.SampleConfig, rng: ?*std.Random.Xoshiro256, seen_counts: ?*const std.AutoHashMapUnmanaged(u32, u32)) !StepTiming {
        return self.forwardBatch(&[_]u32{token}, true, samp_cfg, rng, seen_counts);
    }

    fn saveLastStreamToTailH(self: *Mistral5Agx) !void {
        const mtp = &(self.mtp orelse return error.MtpNotLoaded);
        if (self.save_tail_graph == null) {
            var g = agx_replay.AgxReplayGraph.init(self.allocator);
            errdefer g.deinit(self.dev);
            g.leading_barrier = .g13x;
            try self.emitMtpMix(&g, mtp, 1, self.ioAddr(self.io_layout.tok_ids), self.dAddr(self.sl.streams), self.dAddr(self.sl.mtp_eh), self.dAddr(self.sl.mtp_h_tail), NUM_STREAMS, true);
            try g.compile(self.dev, &self.mod, false);
            self.save_tail_graph = g;
        }
        _ = try self.save_tail_graph.?.submitAndWait(self.dev, STEP_TIMEOUT_NS);
    }

    fn observeMtpTailToken(self: *Mistral5Agx, tok_id: u32) !void {
        const mtp = &(self.mtp orelse return error.MtpNotLoaded);
        if (self.mtp_observe_tail_graph == null) {
            var g = agx_replay.AgxReplayGraph.init(self.allocator);
            errdefer g.deinit(self.dev);
            g.leading_barrier = .g13x;
            try self.emitMtpMix(&g, mtp, 1, self.ioAddr(self.io_layout.mtp_tok_id), self.dAddr(self.sl.mtp_h_tail), self.dAddr(self.sl.mtp_eh), 0, 1, true);
            try self.recordMtpCore(&g, mtp, 1, false, false);
            try g.compile(self.dev, &self.mod, false);
            self.mtp_observe_tail_graph = g;
        }
        self.ioPtr(u32, self.io_layout.mtp_tok_id).* = tok_id;
        self.ioPtr(u32, self.io_layout.mtp_pos).* = self.mtp_pos;
        capabilities.cpuStoreFence();
        _ = try self.mtp_observe_tail_graph.?.submitAndWait(self.dev, STEP_TIMEOUT_NS);
        self.mtp_pos += 1;
    }

    fn runPrefillMtpSegment(self: *Mistral5Agx, tokens: []const u32, off: usize, take: usize, obs_n: u32, next_tok_hint: ?u32, save_tail_slot: ?u32) !u32 {
        const pos0 = self.pos;
        const need_sparse = (pos0 + take > DSA_TOPK);
        const tok_dst = self.ioPtr([MAX_BATCH]u32, self.io_layout.tok_ids);
        for (tokens[off .. off + take], 0..) |t, i| tok_dst[i] = t;
        self.ioPtr(u32, self.io_layout.cur_pos).* = pos0;
        self.ioPtr(f32, self.io_layout.cand_delta).* = 0.0;
        capabilities.cpuStoreFence();

        var disps: u32 = 0;
        if (take == MAX_BATCH and self.isAnePrefillActive()) {
            disps += try m5_ane_plan.executeS1024Chunk(self, need_sparse);
        } else {
            const g = try self.getOrCompileGraphExact(@intCast(take), self.gdp_bank_idx, need_sparse, false, false);
            _ = try g.submitAndWait(self.dev, STEP_TIMEOUT_NS);
            disps += @intCast(g.ops.items.len);
        }
        self.pos += @intCast(take);
        self.total_tokens += take;

        for (0..obs_n) |i| {
            const nxt = off + 1 + i;
            tok_dst[i] = if (nxt < tokens.len) tokens[nxt] else next_tok_hint.?;
        }
        self.ioPtr(u32, self.io_layout.mtp_pos).* = self.mtp_pos;
        capabilities.cpuStoreFence();
        const mg = try self.getOrCompileMtpObserveExact(obs_n, false, save_tail_slot);
        _ = try mg.submitAndWait(self.dev, STEP_TIMEOUT_NS);
        disps += @intCast(mg.ops.items.len);
        self.mtp_pos += obs_n;
        return disps;
    }

    pub fn prefillForMtp(self: *Mistral5Agx, tokens: []const u32) !MtpPrefillResult {
        return self.prefillForMtpChunk(tokens, true, null);
    }

    pub fn prefillForMtpChunk(self: *Mistral5Agx, tokens: []const u32, compute_logits: bool, next_tok_hint: ?u32) !MtpPrefillResult {
        if (self.isDeviceFaulted()) return error.DeviceFaulted;
        if (self.poisoned) return error.ModelPoisoned;
        if (self.mtp == null) return error.MtpNotLoaded;
        if (self.mtp_pending_mode != .none) return error.MtpVerifyPending;
        if (tokens.len == 0) return error.InvalidBatchSize;
        if (self.pos + tokens.len > self.max_ctx) return error.ContextOverflow;
        for (tokens) |t| if (t >= VOCAB) return error.TokenOutOfRange;
        if (next_tok_hint) |nt| if (nt >= VOCAB) return error.TokenOutOfRange;

        if (self.pos > 0) {
            if (self.mtp_ready and self.mtp_pos + 1 == self.pos) {
                try self.observeMtpTailToken(tokens[0]);
            } else if (!self.mtp_ready and self.mtp_pos == self.pos and self.mtp_expect_tok == tokens[0]) {} else {
                return error.MtpStateDesync;
            }
        } else {
            self.mtp_pos = 0;
        }
        self.mtp_ready = false;
        self.mtp_redraft_ready = false;
        self.mtp_expect_tok = null;

        errdefer self.poisoned = true;
        var total_dispatches: u32 = 0;
        var off: usize = 0;

        if (!compute_logits and next_tok_hint != null) {
            while (off < tokens.len) {
                var seg_rem = tokens.len - off;
                if (self.pos < DSA_TOPK and self.pos + seg_rem > DSA_TOPK) seg_rem = DSA_TOPK - self.pos;
                const take = takeChunkSize(@min(@as(usize, MAX_BATCH), seg_rem));
                total_dispatches += try self.runPrefillMtpSegment(tokens, off, take, @intCast(take), next_tok_hint, null);
                off += take;
            }
            self.mtp_expect_tok = next_tok_hint;
            self.valid_logit_slots = 0;
            return .{ .next_tok = 0, .max_logit = 0.0, .dispatches = total_dispatches };
        }

        while (off + 1 < tokens.len) {
            var seg_rem_full = tokens.len - off;
            if (self.pos < DSA_TOPK and self.pos + seg_rem_full > DSA_TOPK) seg_rem_full = DSA_TOPK - self.pos;
            const max_full = @min(@as(usize, MAX_BATCH), seg_rem_full);
            if (!compute_logits and off + max_full == tokens.len and max_full >= 9) {
                const obs_n: u32 = @intCast(max_full - 1);
                total_dispatches += try self.runPrefillMtpSegment(tokens, off, max_full, obs_n, null, obs_n);
                self.mtp_ready = true;
                self.valid_logit_slots = 0;
                self.lm_last_width = 0;
                self.lm_full_logits_valid = .{ false, false, false, false };
                return .{ .next_tok = 0, .max_logit = 0.0, .dispatches = total_dispatches };
            }
            var prefix_rem = (tokens.len - 1) - off;
            if (self.pos < DSA_TOPK and self.pos + prefix_rem > DSA_TOPK) prefix_rem = DSA_TOPK - self.pos;
            const take = takeChunkSize(@min(@as(usize, MAX_BATCH), prefix_rem));
            total_dispatches += try self.runPrefillMtpSegment(tokens, off, take, @intCast(take), null, null);
            off += take;
        }

        const pos_last = self.pos;
        const tok_dst = self.ioPtr([MAX_BATCH]u32, self.io_layout.tok_ids);
        tok_dst[0] = tokens[tokens.len - 1];
        self.ioPtr(u32, self.io_layout.cur_pos).* = pos_last;
        const force_full = self.lm_force_full;
        const run_2stage = compute_logits and self.usesTwoStageLmHead(1) and !force_full;
        self.ioPtr(f32, self.io_layout.cand_delta).* = if (compute_logits and self.cand_delta > 0.0) self.cand_delta else 0.0;
        self.ioPtr(u32, self.io_layout.lm_overflow).* = @intFromBool(run_2stage and self.force_2stage_overflow);
        if (compute_logits) self.ioPtr([4]u32, self.io_layout.out_tok)[0] = 0xffffffff;
        capabilities.cpuStoreFence();

        const g_last = try self.getOrCompileGraph(self.gdp_bank_idx, 0, pos_last + 1 > DSA_TOPK, compute_logits, force_full);
        _ = try g_last.submitAndWait(self.dev, STEP_TIMEOUT_NS);
        total_dispatches += @intCast(g_last.ops.items.len);
        self.pos += 1;
        self.total_tokens += 1;
        try self.saveLastStreamToTailH();
        capabilities.cpuLoadFence();

        self.mtp_ready = true;
        self.valid_logit_slots = if (compute_logits) 1 else 0;
        self.lm_last_width = if (compute_logits) 1 else 0;
        try self.finishTwoStageCheck(run_2stage, 1, pos_last, compute_logits, false);

        var next_tok: u32 = 0;
        var max_logit: f32 = 0.0;
        if (compute_logits) {
            next_tok = self.ioPtr([4]u32, self.io_layout.out_tok)[0];
            max_logit = self.ioPtr([4]f32, self.io_layout.out_val)[0];
            if (next_tok >= VOCAB) return error.InvalidModelOutput;
        }
        return .{ .next_tok = next_tok, .max_logit = max_logit, .dispatches = total_dispatches };
    }

    fn runSingleMtpDraft(self: *Mistral5Agx, use_slot1: bool, tok: u32, mtp_pos: u32) !u32 {
        self.ioPtr(u32, self.io_layout.mtp_tok_id).* = tok;
        self.ioPtr(u32, self.io_layout.mtp_pos).* = mtp_pos;
        capabilities.cpuStoreFence();
        const dg = try self.getOrCompileMtpDraftGraph(use_slot1, mtp_pos + 1 > DSA_TOPK);
        _ = try dg.submitAndWait(self.dev, STEP_TIMEOUT_NS);
        capabilities.cpuLoadFence();
        const draft = self.ioPtr(u32, self.io_layout.mtp_draft_tok).*;
        if (draft >= VOCAB) return error.InvalidModelOutput;
        return draft;
    }

    pub fn mtpDraftInitial(self: *Mistral5Agx, anchor: u32) !u32 {
        if (self.isDeviceFaulted()) return error.DeviceFaulted;
        if (self.poisoned) return error.ModelPoisoned;
        if (self.mtp == null) return error.MtpNotLoaded;
        if (self.mtp_pending_mode != .none) return error.MtpVerifyPending;
        if (!self.mtp_ready or self.pos == 0 or self.mtp_pos + 1 != self.pos) return error.MtpStateDesync;
        if (anchor >= VOCAB) return error.TokenOutOfRange;
        if (self.mtp_pos >= self.max_ctx) return error.ContextOverflow;
        self.mtp_ready = false;
        self.mtp_redraft_ready = false;
        self.valid_logit_slots = 0;
        errdefer self.poisoned = true;
        const draft = try self.runSingleMtpDraft(false, anchor, self.mtp_pos);
        self.mtp_pos += 1;
        self.mtp_expect_tok = anchor;
        return draft;
    }

    /// Transition cleanly from State P (primed: mtp_pos == pos, mtp_ready == false) back to
    /// State R (tail: mtp_pos == pos - 1, mtp_ready == true, h_tail == h[pos - 1]) so a
    /// turn-end snapshot can be captured or a fresh anchor can be re-observed.
    pub fn rewindToTail(self: *Mistral5Agx) void {
        if (self.mtp_pending_mode == .none and !self.mtp_ready and self.pos > 0 and self.mtp_pos == self.pos) {
            self.mtp_pos -= 1;
            self.mtp_ready = true;
            self.mtp_redraft_ready = false;
            self.mtp_expect_tok = null;
        }
    }

    /// True when S=4 multi-token verify is available and has not tripped UMA budget limits.
    pub fn canVerifyS4(self: *const Mistral5Agx) bool {
        return self.mtp != null and !self.s4_uma_disabled and !self.poisoned and !self.isDeviceFaulted();
    }

    /// Ensure State P primed with `anchor` before calling `stepVerifyS4`.
    pub fn ensurePrimedForS4(self: *Mistral5Agx, anchor: u32) !void {
        if (self.isDeviceFaulted()) return error.DeviceFaulted;
        if (self.poisoned) return error.ModelPoisoned;
        if (self.mtp == null) return error.MtpNotLoaded;
        if (self.mtp_pending_mode != .none) return error.MtpVerifyPending;
        if (anchor >= VOCAB) return error.TokenOutOfRange;
        if (!self.mtp_ready and self.mtp_pos == self.pos) {
            if (self.mtp_expect_tok == anchor) return;
            self.rewindToTail();
        }
        if (!self.mtp_ready or self.pos == 0 or self.mtp_pos + 1 != self.pos) return error.MtpStateDesync;
        if (self.mtp_pos >= self.max_ctx) return error.ContextOverflow;
        errdefer self.poisoned = true;
        try self.observeMtpTailToken(anchor);
        self.mtp_ready = false;
        self.mtp_redraft_ready = false;
        self.mtp_expect_tok = anchor;
    }

    pub fn stepVerifyAndDraft(self: *Mistral5Agx, anchor: u32, draft: u32) !VerifyDraftResult {
        if (self.isDeviceFaulted()) return error.DeviceFaulted;
        if (self.poisoned) return error.ModelPoisoned;
        if (self.mtp == null) return error.MtpNotLoaded;
        if (self.mtp_pending_mode != .none) return error.MtpVerifyAlreadyPending;
        if (self.mtp_pos != self.pos) return error.MtpPositionDesync;
        if (self.mtp_expect_tok) |exp| {
            if (exp != anchor) return error.MtpTokenDesync;
        }
        if (self.pos + 2 > self.max_ctx or self.mtp_pos + 2 > self.max_ctx) return error.ContextOverflow;
        if (anchor >= VOCAB or draft >= VOCAB) return error.TokenOutOfRange;

        self.mtp_redraft_ready = false;
        const pos0 = self.pos;
        const bank = self.gdp_bank_idx;
        const tok_dst = self.ioPtr([MAX_BATCH]u32, self.io_layout.tok_ids);
        tok_dst[0] = anchor;
        tok_dst[1] = draft;
        self.ioPtr(u32, self.io_layout.cur_pos).* = pos0;
        self.ioPtr(u32, self.io_layout.mtp_pos).* = self.mtp_pos;
        const force_full = self.lm_force_full;
        const run_2stage = self.usesTwoStageLmHead(2) and !force_full;
        self.ioPtr(f32, self.io_layout.cand_delta).* = if (self.cand_delta > 0.0) self.cand_delta else 0.0;
        self.ioPtr(u32, self.io_layout.lm_overflow).* = @intFromBool(run_2stage and self.force_2stage_overflow);
        const ot = self.ioPtr([4]u32, self.io_layout.out_tok);
        ot[0] = 0xffffffff;
        ot[1] = 0xffffffff;
        capabilities.cpuStoreFence();

        errdefer self.poisoned = true;
        const g = try self.getOrCompileS2VerifyGraph(bank, pos0 + 2 > DSA_TOPK, force_full);
        _ = try g.submitAndWait(self.dev, STEP_TIMEOUT_NS);
        capabilities.cpuLoadFence();

        self.valid_logit_slots = 2;
        self.lm_last_width = 2;
        try self.finishTwoStageCheck(run_2stage, 2, pos0, true, true);

        const out_tok = self.ioPtr([4]u32, self.io_layout.out_tok);
        const out_val = self.ioPtr([4]f32, self.io_layout.out_val);
        const next_draft = self.ioPtr(u32, self.io_layout.mtp_draft_tok).*;
        if (out_tok[0] >= VOCAB or out_tok[1] >= VOCAB or next_draft >= VOCAB) return error.InvalidModelOutput;

        self.mtp_pending_mode = .s2;
        self.mtp_pending_pos0 = pos0;
        self.mtp_pending_bank = bank;
        self.mtp_pending_drafts = .{ draft, 0, 0 };
        return .{ .tok0 = out_tok[0], .tok1 = out_tok[1], .logit0 = out_val[0], .logit1 = out_val[1], .spec_next_draft = next_draft, .dispatches = @intCast(g.ops.items.len) };
    }

    pub fn commitFastAccept(self: *Mistral5Agx, pos0: u32) void {
        if (self.mtp == null or self.mtp_pending_mode != .s2 or pos0 != self.mtp_pending_pos0 or self.gdp_bank_idx != self.mtp_pending_bank) {
            self.poisoned = true;
            return;
        }
        // Keep h_tail == h[pos - 1] invariant in State P so rewindToTail() / saveTurnEnd() always succeed!
        const sc_raw = self.scratch_buf.hostSlice().?;
        const h_bytes: usize = DIM * 2;
        const src_off: usize = @intCast(self.sl.mtp_h_slot1);
        const dst_off: usize = @intCast(self.sl.mtp_h_tail);
        @memcpy(sc_raw[dst_off .. dst_off + h_bytes], sc_raw[src_off .. src_off + h_bytes]);
        capabilities.cpuStoreFence();

        self.mtp_pending_mode = .none;
        self.gdp_bank_idx = self.gdp_bank_idx +% 2;
        self.pos = pos0 + 2;
        self.mtp_pos = pos0 + 2;
        self.total_tokens += 2;
        self.mtp_redraft_ready = true;
        self.mtp_expect_tok = self.ioPtr([4]u32, self.io_layout.out_tok)[1];
    }

    pub fn mtpRollbackAndDraft(self: *Mistral5Agx, pos0: u32, bonus_tok: u32, draft_next: bool) !u32 {
        if (self.isDeviceFaulted()) return error.DeviceFaulted;
        if (self.poisoned) return error.ModelPoisoned;
        if (self.mtp == null) return error.MtpNotLoaded;
        if (self.mtp_pending_mode != .s2 or pos0 != self.mtp_pending_pos0 or self.gdp_bank_idx != self.mtp_pending_bank) {
            self.poisoned = true;
            return error.MtpVerifyNotPending;
        }
        if (bonus_tok >= VOCAB) return error.TokenOutOfRange;

        errdefer self.poisoned = true;
        self.mtp_pending_mode = .none;
        self.mtp_redraft_ready = false;
        self.valid_logit_slots = 0;
        self.gdp_bank_idx = self.gdp_bank_idx +% 1;
        self.pos = pos0 + 1;
        self.mtp_pos = pos0;
        self.total_tokens += 1;

        if (!draft_next) {
            self.mtp_ready = true;
            self.mtp_expect_tok = null;
            return 0;
        }
        const draft = try self.runSingleMtpDraft(false, bonus_tok, self.mtp_pos);
        self.mtp_pos = pos0 + 1;
        self.mtp_expect_tok = bonus_tok;
        return draft;
    }

    pub fn mtpRedraftSlot1(self: *Mistral5Agx, mtp_pos_target: u32, sampled_tok1: u32) !u32 {
        if (self.isDeviceFaulted()) return error.DeviceFaulted;
        if (self.poisoned) return error.ModelPoisoned;
        if (self.mtp == null) return error.MtpNotLoaded;
        if (!self.mtp_redraft_ready or self.mtp_pending_mode != .none) return error.MtpRedraftNotReady;
        if (mtp_pos_target + 1 != self.pos or mtp_pos_target + 1 != self.mtp_pos) return error.MtpPositionDesync;
        if (sampled_tok1 >= VOCAB) return error.TokenOutOfRange;

        self.mtp_redraft_ready = false;
        self.valid_logit_slots = 0;
        errdefer self.poisoned = true;
        const draft = try self.runSingleMtpDraft(true, sampled_tok1, mtp_pos_target);
        self.mtp_expect_tok = sampled_tok1;
        return draft;
    }

    pub fn mtpDraft3Initial(self: *Mistral5Agx, anchor: u32) !Draft3Result {
        if (self.isDeviceFaulted()) return error.DeviceFaulted;
        if (self.poisoned) return error.ModelPoisoned;
        if (self.mtp == null) return error.MtpNotLoaded;
        if (self.mtp_pending_mode != .none) return error.MtpVerifyPending;
        if (!self.mtp_ready or self.pos == 0 or self.mtp_pos + 1 != self.pos) return error.MtpStateDesync;
        if (anchor >= VOCAB) return error.TokenOutOfRange;
        if (self.mtp_pos + 3 > self.max_ctx) return error.ContextOverflow;

        self.mtp_ready = false;
        self.mtp_redraft_ready = false;
        self.valid_logit_slots = 0;
        errdefer self.poisoned = true;

        const mpos = self.mtp_pos;
        const pos_arr = self.ioPtr([4]u32, self.io_layout.mtp_pos_arr);
        pos_arr.* = .{ mpos, mpos, mpos + 1, mpos + 2 };
        self.ioPtr(u32, self.io_layout.mtp_tok_id).* = anchor;
        capabilities.cpuStoreFence();

        const dg = try self.getOrCompileMtpDraft3Graph(0, mpos + 3 > DSA_TOPK, true);
        _ = try dg.submitAndWait(self.dev, STEP_TIMEOUT_NS);
        capabilities.cpuLoadFence();

        const dtoks = self.ioPtr([4]u32, self.io_layout.mtp_draft_toks);
        if (dtoks[0] >= VOCAB or dtoks[1] >= VOCAB or dtoks[2] >= VOCAB) return error.InvalidModelOutput;
        self.mtp_pos = mpos + 1;
        self.mtp_expect_tok = anchor;
        return .{ .drafts = .{ dtoks[0], dtoks[1], dtoks[2] }, .dispatches = @intCast(dg.ops.items.len) };
    }

    pub fn stepVerifyS4(self: *Mistral5Agx, anchor: u32, drafts: [3]u32) !VerifyS4Result {
        if (self.isDeviceFaulted()) return error.DeviceFaulted;
        if (self.poisoned) return error.ModelPoisoned;
        if (self.mtp == null) return error.MtpNotLoaded;
        if (self.s4_uma_disabled) return error.S4UmaUnavailable;
        if (self.mtp_pending_mode != .none) return error.MtpVerifyAlreadyPending;
        if (self.mtp_pos != self.pos) return error.MtpPositionDesync;
        if (self.mtp_expect_tok) |exp| {
            if (exp != anchor) return error.MtpTokenDesync;
        }
        if (self.pos + 4 > self.max_ctx) return error.ContextOverflow;
        if (anchor >= VOCAB or drafts[0] >= VOCAB or drafts[1] >= VOCAB or drafts[2] >= VOCAB) return error.TokenOutOfRange;

        const pos0 = self.pos;
        const bank = self.gdp_bank_idx;
        const need_sparse = (pos0 + 4 > DSA_TOPK);

        // Compile verify + commit graphs BEFORE submitting anything so any non-fault
        // resource/allocation failure falls back cleanly to S=2 without poisoning live state!
        const g = self.getOrCompileS4VerifyGraph(bank, need_sparse) catch |err| {
            if (err == error.DeviceFaulted or err == error.DeviceQuarantined) return err;
            self.s4_uma_disabled = true;
            return error.S4UmaUnavailable;
        };
        self.ensureS4CommitGraphsReady(need_sparse) catch |err| {
            if (err == error.DeviceFaulted or err == error.DeviceQuarantined) return err;
            self.s4_uma_disabled = true;
            return error.S4UmaUnavailable;
        };

        self.mtp_redraft_ready = false;
        const tok_dst = self.ioPtr([MAX_BATCH]u32, self.io_layout.tok_ids);
        tok_dst[0] = anchor;
        tok_dst[1] = drafts[0];
        tok_dst[2] = drafts[1];
        tok_dst[3] = drafts[2];
        self.ioPtr(u32, self.io_layout.cur_pos).* = pos0;
        self.ioPtr(f32, self.io_layout.cand_delta).* = if (self.cand_delta > 0.0) self.cand_delta else 0.0;
        capabilities.cpuStoreFence();

        errdefer self.poisoned = true;
        _ = try g.submitAndWait(self.dev, STEP_TIMEOUT_NS);
        capabilities.cpuLoadFence();

        const out_tok = self.ioPtr([4]u32, self.io_layout.out_tok);
        const out_val = self.ioPtr([4]f32, self.io_layout.out_val);
        for (0..4) |i| if (out_tok[i] >= VOCAB) return error.InvalidModelOutput;

        self.mtp_pending_mode = .s4;
        self.mtp_pending_pos0 = pos0;
        self.mtp_pending_bank = bank;
        self.mtp_pending_drafts = drafts;
        self.valid_logit_slots = 4;
        self.lm_last_width = 4;
        self.lm_full_logits_valid = .{ true, true, true, true };
        return .{ .toks = out_tok.*, .logits = out_val.*, .dispatches = @intCast(g.ops.items.len) };
    }

    /// Commit an in-flight `stepVerifyS4` with `accepted_k` in 1..4:
    ///   - `.finish`  -> ends in State R (`mtp_ready=true`, snapshot-safe)
    ///   - `.observe` -> observes `obs_toks ++ {bonus_tok}`, ends in State P ready for immediate next S=4
    ///   - `.draft1`  -> observes `obs_toks` and runs 1 MTP draft for `bonus_tok`, ends in State P ready for S=2
    pub fn commitS4(self: *Mistral5Agx, pos0: u32, accepted_k: u32, obs_toks: []const u32, bonus_tok: u32, next: S4NextAction) !u32 {
        if (self.isDeviceFaulted()) return error.DeviceFaulted;
        if (self.poisoned) return error.ModelPoisoned;
        if (self.mtp == null) return error.MtpNotLoaded;
        if (self.mtp_pending_mode != .s4 or pos0 != self.mtp_pending_pos0 or self.gdp_bank_idx != self.mtp_pending_bank) {
            self.poisoned = true;
            return error.MtpVerifyNotPending;
        }
        if (accepted_k < 1 or accepted_k > 4) return error.InvalidBatchSize;
        const obs_cnt: u32 = accepted_k - 1;
        if (obs_toks.len != obs_cnt) return error.InvalidBatchSize;
        for (obs_toks, 0..) |t, i| {
            if (t != self.mtp_pending_drafts[i]) {
                self.poisoned = true;
                return error.MtpDraftMismatch;
            }
        }
        if (next != .finish and bonus_tok >= VOCAB) return error.TokenOutOfRange;

        errdefer self.poisoned = true;
        self.mtp_pending_mode = .none;
        self.mtp_redraft_ready = false;
        self.valid_logit_slots = 0;
        self.gdp_bank_idx = self.gdp_bank_idx +% @as(u2, @truncate(accepted_k));
        self.pos = pos0 + accepted_k;
        self.total_tokens += accepted_k;

        const sc_raw = self.scratch_buf.hostSlice().?;
        const h_bytes: usize = DIM * 2;
        const src_off: usize = @intCast(self.sl.mtp_h_slots + @as(u64, obs_cnt) * h_bytes);
        const dst_off: usize = @intCast(self.sl.mtp_h_tail);
        @memcpy(sc_raw[dst_off .. dst_off + h_bytes], sc_raw[src_off .. src_off + h_bytes]);

        switch (next) {
            .finish => {
                if (obs_cnt == 0) {
                    capabilities.cpuStoreFence();
                    self.mtp_pos = pos0;
                    self.mtp_ready = true;
                    self.mtp_expect_tok = null;
                    return 0;
                }
                const pos_arr = self.ioPtr([4]u32, self.io_layout.mtp_pos_arr);
                pos_arr[0] = pos0;
                const obs_dst = self.ioPtr([4]u32, self.io_layout.mtp_obs_toks);
                for (obs_toks, 0..) |t, i| obs_dst[i] = t;
                capabilities.cpuStoreFence();
                const og = try self.getOrCompileMtpS4ObsGraph(obs_cnt);
                _ = try og.submitAndWait(self.dev, STEP_TIMEOUT_NS);
                capabilities.cpuLoadFence();
                self.mtp_pos = pos0 + obs_cnt;
                self.mtp_ready = true;
                self.mtp_expect_tok = null;
                return 0;
            },
            .observe => {
                const pos_arr = self.ioPtr([4]u32, self.io_layout.mtp_pos_arr);
                pos_arr[0] = pos0;
                const obs_dst = self.ioPtr([4]u32, self.io_layout.mtp_obs_toks);
                for (obs_toks, 0..) |t, i| obs_dst[i] = t;
                obs_dst[obs_cnt] = bonus_tok;
                capabilities.cpuStoreFence();
                const og = try self.getOrCompileMtpS4ObsGraph(accepted_k);
                _ = try og.submitAndWait(self.dev, STEP_TIMEOUT_NS);
                capabilities.cpuLoadFence();
                self.mtp_pos = pos0 + accepted_k;
                self.mtp_ready = false;
                self.mtp_expect_tok = bonus_tok;
                return 0;
            },
            .draft1 => {
                const pos_arr = self.ioPtr([4]u32, self.io_layout.mtp_pos_arr);
                pos_arr[0] = pos0;
                pos_arr[1] = pos0 + obs_cnt;
                const obs_dst = self.ioPtr([4]u32, self.io_layout.mtp_obs_toks);
                for (obs_toks, 0..) |t, i| obs_dst[i] = t;
                self.ioPtr(u32, self.io_layout.mtp_tok_id).* = bonus_tok;
                capabilities.cpuStoreFence();
                const dg = try self.getOrCompileMtpS4Draft1Graph(obs_cnt, pos0 + accepted_k > DSA_TOPK);
                _ = try dg.submitAndWait(self.dev, STEP_TIMEOUT_NS);
                capabilities.cpuLoadFence();
                const d0 = self.ioPtr([4]u32, self.io_layout.mtp_draft_toks)[0];
                if (d0 >= VOCAB) return error.InvalidModelOutput;
                self.mtp_pos = pos0 + accepted_k;
                self.mtp_ready = false;
                self.mtp_expect_tok = bonus_tok;
                return d0;
            },
        }
    }

    pub fn commitS4AndDraft3(self: *Mistral5Agx, pos0: u32, accepted_k: u32, obs_toks: []const u32, bonus_tok: u32, want_more: bool) !Draft3Result {
        if (self.isDeviceFaulted()) return error.DeviceFaulted;
        if (self.poisoned) return error.ModelPoisoned;
        if (self.mtp == null) return error.MtpNotLoaded;
        if (self.mtp_pending_mode != .s4 or pos0 != self.mtp_pending_pos0 or self.gdp_bank_idx != self.mtp_pending_bank) {
            self.poisoned = true;
            return error.MtpVerifyNotPending;
        }
        if (accepted_k < 1 or accepted_k > 4) return error.InvalidBatchSize;
        const obs_cnt: u32 = accepted_k - 1;
        if (obs_toks.len != obs_cnt) return error.InvalidBatchSize;
        for (obs_toks, 0..) |t, i| {
            if (t != self.mtp_pending_drafts[i]) {
                self.poisoned = true;
                return error.MtpDraftMismatch;
            }
        }
        if (want_more and bonus_tok >= VOCAB) return error.TokenOutOfRange;
        if (want_more and pos0 + accepted_k + 2 > self.max_ctx) return error.ContextOverflow;

        errdefer self.poisoned = true;
        self.mtp_pending_mode = .none;
        self.mtp_redraft_ready = false;
        self.valid_logit_slots = 0;
        self.gdp_bank_idx = self.gdp_bank_idx +% @as(u2, @truncate(accepted_k));
        self.pos = pos0 + accepted_k;
        self.total_tokens += accepted_k;

        const sc_raw = self.scratch_buf.hostSlice().?;
        const h_bytes: usize = DIM * 2;
        const src_off: usize = @intCast(self.sl.mtp_h_slots + @as(u64, obs_cnt) * h_bytes);
        const dst_off: usize = @intCast(self.sl.mtp_h_tail);
        @memcpy(sc_raw[dst_off .. dst_off + h_bytes], sc_raw[src_off .. src_off + h_bytes]);

        if (obs_cnt == 0 and !want_more) {
            capabilities.cpuStoreFence();
            self.mtp_pos = pos0;
            self.mtp_ready = true;
            return .{ .drafts = .{ 0, 0, 0 }, .dispatches = 0 };
        }

        const pos_arr = self.ioPtr([4]u32, self.io_layout.mtp_pos_arr);
        pos_arr.* = .{ pos0, pos0 + obs_cnt, pos0 + obs_cnt + 1, pos0 + obs_cnt + 2 };
        const obs_dst = self.ioPtr([4]u32, self.io_layout.mtp_obs_toks);
        for (obs_toks, 0..) |t, i| obs_dst[i] = t;
        self.ioPtr(u32, self.io_layout.mtp_tok_id).* = if (want_more) bonus_tok else 0;
        capabilities.cpuStoreFence();

        const max_mtp_pos = if (want_more) (pos0 + obs_cnt + 3) else (pos0 + obs_cnt);
        const dg = try self.getOrCompileMtpDraft3Graph(obs_cnt, max_mtp_pos > DSA_TOPK, want_more);
        _ = try dg.submitAndWait(self.dev, STEP_TIMEOUT_NS);
        capabilities.cpuLoadFence();

        if (!want_more) {
            self.mtp_pos = pos0 + obs_cnt;
            self.mtp_ready = true;
            self.mtp_expect_tok = null;
            return .{ .drafts = .{ 0, 0, 0 }, .dispatches = @intCast(dg.ops.items.len) };
        }
        const dtoks = self.ioPtr([4]u32, self.io_layout.mtp_draft_toks);
        if (dtoks[0] >= VOCAB or dtoks[1] >= VOCAB or dtoks[2] >= VOCAB) return error.InvalidModelOutput;
        self.mtp_pos = pos0 + accepted_k;
        self.mtp_ready = false;
        self.mtp_expect_tok = bonus_tok;
        return .{ .drafts = .{ dtoks[0], dtoks[1], dtoks[2] }, .dispatches = @intCast(dg.ops.items.len) };
    }
};

test "Mistral5Agx ScratchLayout and IoLayout alignment invariants" {
    const sl = ScratchLayout.compute(65536, false);
    const io = IoLayout.compute();
    try std.testing.expect(sl.total_bytes > 0 and (sl.total_bytes & 255) == 0);
    try std.testing.expect(sl.total_bytes < 220 * 1024 * 1024);
    try std.testing.expect(io.total_bytes > 0 and (io.total_bytes & 255) == 0);
    try std.testing.expect((sl.streams & 255) == 0 and (sl.dsa_scores & 255) == 0 and (sl.gdp_yg & 255) == 0);
    const dec_end = sl.dec_routed_out + 4 * @as(u64, DIM) * 2;
    try std.testing.expect(sl.dec_moe_logits >= sl.lm_rescore_vals + 4 * @as(u64, MAX_RESCORE) * 4);
    try std.testing.expect(sl.dec_moe_mid >= sl.dec_moe_w + 4 * @as(u64, MOE_TOP_K) * 4);
    try std.testing.expect(sl.dec_moe_w2_out >= sl.dec_moe_mid + 4 * @as(u64, MOE_TOP_K) * MOE_INTER * 2);
    try std.testing.expect(sl.dec_lat_out >= sl.dec_moe_w2_out + 4 * @as(u64, MOE_TOP_K) * MOE_LATENT * 4);
    try std.testing.expect(sl.q_buf >= dec_end and sl.ffn_mid == sl.q_buf);
    try std.testing.expect(sl.sdpa_split >= sl.dsa_topk_tmp + 4 * @as(u64, DSA_TOPK_TMP_SLOT_U32) * 4);
    const common_a_end = sl.attn_out + @as(u64, MAX_BATCH) * DIM * 2;
    try std.testing.expect(sl.q_conv >= common_a_end and sl.dsa_q_norm >= common_a_end);
    try std.testing.expect(sl.sh_out >= sl.ffn_mid + @as(u64, MAX_BATCH) * DENSE_FFN_INTER * 2);
    try std.testing.expect((io.cur_pos & 255) == 0);

    const sl_disj = ScratchLayout.compute(65536, true);
    const a1_end = sl_disj.gdp_yg + @as(u64, MAX_BATCH) * GDP_O_DIM * 4;
    const a2_end = sl_disj.sdpa_split + 4 * @as(u64, MQA_NQ) * SDPA_SPLITS * 258 * 4;
    try std.testing.expect(sl_disj.ffn_mid >= @max(a1_end, a2_end));
    try std.testing.expect(sl_disj.sh_out >= sl_disj.ffn_mid + @as(u64, MAX_BATCH) * DENSE_FFN_INTER * 2);
    try std.testing.expect(sl_disj.total_bytes < 360 * 1024 * 1024);

    // 128K context scratch alignment & budget invariant (zero shader changes required)
    const sl_128k = ScratchLayout.compute(MAX_SUPPORTED_CTX, false);
    const sl_128k_disj = ScratchLayout.compute(MAX_SUPPORTED_CTX, true);
    try std.testing.expect((sl_128k.total_bytes & 255) == 0 and (sl_128k_disj.total_bytes & 255) == 0);
    try std.testing.expect((sl_128k.dsa_scores & 255) == 0 and (sl_128k_disj.dsa_scores & 255) == 0);
    try std.testing.expect(sl_128k_disj.ffn_mid >= @max(
        sl_128k_disj.gdp_yg + @as(u64, MAX_BATCH) * GDP_O_DIM * 4,
        sl_128k_disj.sdpa_split + 4 * @as(u64, MQA_NQ) * SDPA_SPLITS * 258 * 4,
    ));
    try std.testing.expect(sl_128k_disj.total_bytes < 400 * 1024 * 1024);
}
