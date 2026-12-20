//! Bare-Metal Apple AGX (G13D / M1 Ultra) Mistral 5 Nano (`NemoChonk-Nano-95B-A7B`) Engine.
//!
//! Zero libc, zero libdrm, zero libvulkan. Talks directly to `/dev/dri/renderD*` via
//! `AgxDevice` and executes the entire 44-entry / 72-sublayer model 100% resident in
//! Apple Silicon UMA (~51.4 GiB total):
//!   - 28 MoE layers × 512 OCP-MXFP4 experts = 28 GPU-RO BOs (`1,632 MiB` each = `44.63 GiB`)
//!   - Direct UMA expert addressing (`layer_va + eid * 3,342,336`) — zero tiering, zero spill
//!   - Dense hidden projections quantized on-load to Block-32 OCP FP8 E4M3FN + UE8M0
//!   - Dedicated `1.5 GiB` GPU-RO BOs for `tok_embeddings.weight` & `output.weight` (exact BF16)
//!   - Single-submit `AgxReplayGraph` for `S=1` decode (1 `DRM_IOCTL_ASAHI_SUBMIT` per token!)
//!   - Lazily cached power-of-2 prefill graphs (`S = 1, 2, 4, 8, 16, 32, 64, 128`, dense & sparse)
//!     -> ZERO monotonic USC VA leakage across arbitrary uptime!
//!   - G13D hardware `simd_matrix_fmadd32` (`m5_fp8_gemm`) + Grouped MXFP4 MoE (`TILE_T=8`) prefill
//!   - Direct `GEM_WRITEBACK` UMA `PrefixSnapshot` capture/restore (<1 ms, zero staging DMA!)

const std = @import("std");
const capabilities = @import("../hal/capabilities.zig");
const agx_dev = @import("../hal/apple/agx_device.zig");
const agx_replay = @import("../hal/apple/replay.zig");
const m5_abi = @import("../kernels/apple/mistral5_abi.zig");
const m5_nv = @import("mistral5_nv.zig");
const m5_ane = @import("m5_ane_prefill.zig");
const ane_tmpls = @import("../hal/apple/ane_templates.zig");
const safetensors = @import("../safetensors.zig");
const weights_mod = @import("../weights.zig");
const sampler = @import("../sampler.zig");

pub const DIM: u32 = m5_nv.DIM;
pub const NUM_STREAMS: u32 = m5_nv.NUM_STREAMS;
pub const VOCAB: u32 = m5_nv.VOCAB;
pub const EOS_TOKEN_ID: u32 = m5_nv.EOS_TOKEN_ID;
pub const NORM_EPS: f32 = m5_nv.NORM_EPS;
pub const MAX_FORGET: f32 = m5_nv.MAX_FORGET;

pub const GDP_NH: u32 = m5_nv.GDP_NH;
pub const GDP_DK: u32 = m5_nv.GDP_DK;
pub const GDP_DV: u32 = m5_nv.GDP_DV;
pub const GDP_R: u32 = m5_nv.GDP_R;
pub const GDP_Q_DIM: u32 = m5_nv.GDP_Q_DIM;
pub const GDP_K_DIM: u32 = m5_nv.GDP_K_DIM;
pub const GDP_V_DIM: u32 = m5_nv.GDP_V_DIM;
pub const GDP_O_DIM: u32 = m5_nv.GDP_O_DIM;
pub const GDP_BETA_DIM: u32 = m5_nv.GDP_BETA_DIM;

pub const MQA_NQ: u32 = m5_nv.MQA_NH;
pub const MQA_NKV: u32 = m5_nv.MQA_NKV;
pub const MQA_HD: u32 = m5_nv.MQA_HD;
pub const MQA_Q_DIM: u32 = m5_nv.MQA_Q_DIM;
pub const MQA_KV_DIM: u32 = m5_nv.MQA_KV_DIM;
pub const MQA_SCALE: f32 = 0.0625; // 1 / sqrt(256)

pub const DSA_NH: u32 = m5_nv.DSA_NH;
pub const DSA_HD: u32 = m5_nv.DSA_HD;
pub const DSA_Q_DIM: u32 = m5_nv.DSA_Q_DIM;
pub const DSA_TOPK: u32 = m5_nv.DSA_TOPK;
pub const DSA_EPS: f32 = m5_nv.DSA_NORM_EPS;

pub const DENSE_FFN_INTER: u32 = m5_nv.DENSE_FFN_INTER;
pub const MOE_NUM_EXPERTS: u32 = m5_nv.MOE_NUM_EXPERTS;
pub const MOE_TOP_K: u32 = m5_nv.MOE_TOP_K;
pub const MOE_LATENT: u32 = m5_nv.MOE_LATENT;
pub const MOE_INTER: u32 = m5_nv.MOE_INTER;
pub const MOE_SHARED_INTER: u32 = m5_nv.MOE_SHARED_INTER;
pub const MOE_ROUTED_SCALE: f32 = m5_nv.MOE_ROUTED_SCALE;

pub const MAX_LAYER_ENTRIES: usize = m5_nv.MAX_LAYER_ENTRIES;
pub const MAX_GDP_LAYERS: usize = m5_nv.MAX_GDP_LAYERS;
pub const MAX_MQA_LAYERS: usize = m5_nv.MAX_MQA_LAYERS;
pub const MAX_MOE_LAYERS: usize = m5_nv.MAX_MOE_LAYERS;

pub const MAX_BATCH: u32 = 1024;
pub const MAX_MOE_TILES: u32 = 1024;
pub const GDP_SPLIT_Y: u32 = 4; // 96 WGs (24 heads x 4 quarters = 2 WGs/core!)
pub const DSA_STRIPE: u32 = 48;

comptime {
    // Provable worst-case grouped MoE tile bounds for both S=512 (TILE_T=16) and S=1024 (TILE_T=32):
    //   floor((S * top_k + (tile_t - 1) * num_experts) / tile_t) <= MAX_MOE_TILES
    if ((512 * MOE_TOP_K + 15 * MOE_NUM_EXPERTS) / 16 > MAX_MOE_TILES) @compileError("S=512 T=16 overflows MAX_MOE_TILES");
    if ((1024 * MOE_TOP_K + 31 * MOE_NUM_EXPERTS) / 32 > MAX_MOE_TILES) @compileError("S=1024 T=32 overflows MAX_MOE_TILES");
}
pub const MAX_CANDS: u32 = 4096;
const STEP_TIMEOUT_NS: u64 = 120_000_000_000;
const EXP_W1_BYTES: u64 = 1_572_864;
const EXP_W1S_BYTES: u64 = 98_304;
const EXP_W2_BYTES: u64 = 1_572_864;
const EXP_W2S_BYTES: u64 = 98_304;

pub const PrefixSnapshot = m5_nv.PrefixSnapshot;
pub const StepTiming = m5_nv.StepTiming;

pub const VerifyDraftResult = struct {
    tok0: u32,
    tok1: u32,
    logit0: f32,
    logit1: f32,
    spec_next_draft: u32,
    dispatches: u32,
};

pub const VerifyS4Result = struct {
    toks: [4]u32,
    logits: [4]f32,
    dispatches: u32,
};

pub const Draft3Result = struct {
    drafts: [3]u32,
    dispatches: u32,
};

pub const MtpPrefillResult = struct {
    next_tok: u32,
    max_logit: f32,
    dispatches: u32,
};

pub const AgxPrefixSnapshot = struct {
    tokens: []u32,
    pos: u32,
    gdp_state: []u8,
    gdp_conv: []u8,
    mqa_kv: []u8,
    mtp_kv: []u8 = &.{},
    mtp_h_tail: []u8 = &.{},
    mtp_pos: u32 = 0,
    mtp_ready: bool = false,

    pub fn deinit(self: *AgxPrefixSnapshot, allocator: std.mem.Allocator) void {
        if (self.tokens.len > 0) {
            std.crypto.secureZero(u32, self.tokens);
            allocator.free(self.tokens);
        }
        if (self.gdp_state.len > 0) {
            std.crypto.secureZero(u8, self.gdp_state);
            allocator.free(self.gdp_state);
        }
        if (self.gdp_conv.len > 0) {
            std.crypto.secureZero(u8, self.gdp_conv);
            allocator.free(self.gdp_conv);
        }
        if (self.mqa_kv.len > 0) {
            std.crypto.secureZero(u8, self.mqa_kv);
            allocator.free(self.mqa_kv);
        }
        if (self.mtp_kv.len > 0) {
            std.crypto.secureZero(u8, self.mtp_kv);
            allocator.free(self.mtp_kv);
        }
        if (self.mtp_h_tail.len > 0) {
            std.crypto.secureZero(u8, self.mtp_h_tail);
            allocator.free(self.mtp_h_tail);
        }
        self.* = .{ .tokens = &.{}, .pos = 0, .gdp_state = &.{}, .gdp_conv = &.{}, .mqa_kv = &.{} };
    }
};

pub const InitOptions = struct {
    max_ctx: u32 = 8192,
    fp8_dense: bool = true,
    /// Load native Mistral 5 MTP head (`mtp_layers.0` + `mtp_linear`, ~1.8 GiB extra UMA)
    /// for 1-submit lossless speculative decoding (`stepVerifyAndDraft`).
    use_mtp: bool = false,
    /// Debug toggle: swap `[e, h]` -> `[h, e]` in `m5_mtp_mix` to verify checkpoint order.
    mtp_swap_eh: bool = false,
    /// Debug/verification toggle: emit G13X 0x17f barrier after EVERY dispatch (disables sibling elision).
    all_barriers: bool = false,
    /// Opt-in Dual-ANE Hybrid A+ prefill offload for S=1024 chunks (default OFF).
    /// Requires Block-32 FP8 dense weights and `/dev/accel/accel{0,1}`; falls back cleanly to GPU-only if unavailable.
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

const DenseLinear = struct {
    addr: u64 = 0,
    scale_addr: u64 = 0, // Non-zero => Block-32 OCP FP8 E4M3FN + UE8M0
    w_host: ?[*]const u8 = null,
    s_host: ?[*]const u8 = null,
};

const WideReadCoeff = struct {
    r: [3]f32 = .{ 1.0, 0.0, 0.0 },
};

const WideWriteCoeff = struct {
    w: [3]f32 = .{ 0.0, 0.0, 0.0 },
    ret: [3]f32 = .{ 1.0, 1.0, 1.0 },
};

const GdpWeights = struct {
    wq: DenseLinear = .{},
    wk: DenseLinear = .{},
    wv: DenseLinear = .{},
    wo: DenseLinear = .{},
    wo_gate: DenseLinear = .{},
    w_beta: DenseLinear = .{},
    w_decay: DenseLinear = .{},
    q_conv1d: u64 = 0,
    k_conv1d: u64 = 0,
    v_conv1d: u64 = 0,
    o_norm: u64 = 0,
    neg_exp_a_va: u64 = 0,
    dt_bias_va: u64 = 0,
};

const MqaWeights = struct {
    wq: DenseLinear = .{},
    wk: DenseLinear = .{},
    wv: DenseLinear = .{},
    wo: DenseLinear = .{},
    idx_q_norm_w: u64 = 0,
    idx_q_norm_b: u64 = 0,
    idx_k_norm_w: u64 = 0,
    idx_k_norm_b: u64 = 0,
    idx_wq_b: DenseLinear = .{},
    idx_wk: DenseLinear = .{},
    idx_weights_proj: DenseLinear = .{},
};

const DenseFfnWeights = struct {
    w1: DenseLinear = .{},
    w2: DenseLinear = .{},
};

const MoeWeights = struct {
    shortcut_norm: u64 = 0,
    shortcut_read: WideReadCoeff = .{},
    gate_w: DenseLinear = .{},
    router_biases: u64 = 0,
    down_proj: DenseLinear = .{},
    up_proj: DenseLinear = .{},
    routed_norm: u64 = 0,
    sh_w1: DenseLinear = .{},
    sh_w2: DenseLinear = .{},
    experts_base_va: u64 = 0,
};

const MtpWeights = struct {
    norm_e: u64 = 0,
    norm_h: u64 = 0,
    eh_linear: DenseLinear = .{},
    attn_norm: u64 = 0,
    mqa: MqaWeights = .{},
    ffn_norm: u64 = 0,
    moe: MoeWeights = .{},
    final_norm: u64 = 0,
    draft_output_weight: DenseLinear = .{},
    kv_slab: agx_dev.AgxBuffer = .{},
    kv_cache: MqaCachePtrs = .{},
    expert_slab: agx_dev.AgxBuffer = .{},
    logits_buf: agx_dev.AgxBuffer = .{},
    kv_bytes: u64 = 0,
};

const LayerWeights = struct {
    desc: m5_nv.LayerDesc,
    attn_norm: u64 = 0,
    attn_read: WideReadCoeff = .{},
    attn_write: WideWriteCoeff = .{},
    gdp: GdpWeights = .{},
    mqa: MqaWeights = .{},

    ffn_norm: u64 = 0,
    ffn_norm_host: ?[*]const u16 = null,
    ffn_read: WideReadCoeff = .{},
    ffn_write: WideWriteCoeff = .{},
    dense_ffn: DenseFfnWeights = .{},
    moe: MoeWeights = .{},
};

const ScratchLayout = struct {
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
    mtp_h_slots: u64 = 0, // [4, DIM] BF16 for S=4 depth=3 verify
    lm_x_save: u64 = 0, // [4, DIM] BF16 preserved across MTP for lazy head-only BF16 fallback
    lm_part_lb: u64 = 0, // [4, 256] F32
    lm_max_lb: u64 = 0, // [4] F32
    lm_x_norm: u64 = 0, // [4] F32
    lm_rescore_cnt: u64 = 0, // [4] U32
    lm_rescore_ids: u64 = 0, // [4, MAX_RESCORE] U32
    lm_rescore_vals: u64 = 0, // [4, MAX_RESCORE] F32
    // Dedicated Region 1 non-aliased routed-MoE scratch for S <= 4 Mixer/MoE interleaving (~508 KiB).
    dec_moe_logits: u64 = 0,
    dec_lat_in: u64 = 0,
    dec_moe_idx: u64 = 0,
    dec_moe_w: u64 = 0,
    dec_moe_mid: u64 = 0,
    dec_moe_w2_out: u64 = 0,
    dec_lat_out: u64 = 0,
    dec_lat_norm: u64 = 0,
    dec_routed_out: u64 = 0,
    gdp_yg: u64 = 0, // [B, 24, 64] F32 gated pre-norm output for split 48-WG GDP prefill
    total_bytes: u64 = 0,

    fn compute(max_ctx: u32, disjoint_moe: bool) ScratchLayout {
        var s: ScratchLayout = .{};
        var cur: u64 = 0;
        const B: u64 = MAX_BATCH;
        const S_DEC: u64 = 4;
        const take = struct {
            fn f(c: *u64, bytes: u64) u64 {
                const off = c.*;
                c.* = std.mem.alignForward(u64, off + bytes, 256);
                return off;
            }
        }.f;
        // Region 1: Persistent across Attention/FFN sublayers and MTP steps (never aliased).
        s.streams = take(&cur, B * NUM_STREAMS * DIM * 2);
        s.x_norm = take(&cur, B * DIM * 2);
        s.shortcut = take(&cur, B * DIM * 2);
        s.argmax_part_v = take(&cur, 256 * 4);
        s.argmax_part_i = take(&cur, 256 * 4);
        s.mtp_eh = take(&cur, B * 2 * DIM * 2);
        s.mtp_x = take(&cur, B * DIM * 2);
        s.mtp_h_tail = take(&cur, DIM * 2);
        s.mtp_h_slot1 = take(&cur, DIM * 2);
        s.mtp_h_slots = take(&cur, 4 * DIM * 2);
        s.lm_x_save = take(&cur, 4 * DIM * 2);
        s.lm_part_lb = take(&cur, 4 * 256 * 4);
        s.lm_max_lb = take(&cur, 4 * 4);
        s.lm_x_norm = take(&cur, 4 * 4);
        s.lm_rescore_cnt = take(&cur, 4 * 4);
        s.lm_rescore_ids = take(&cur, 4 * @as(u64, MAX_RESCORE) * 4);
        s.lm_rescore_vals = take(&cur, 4 * @as(u64, MAX_RESCORE) * 4);
        // Non-aliased S <= 4 decode routed-MoE scratch (strictly disjoint from Phase A & Phase B).
        s.dec_moe_logits = take(&cur, S_DEC * MOE_NUM_EXPERTS * 4);
        s.dec_lat_in = take(&cur, S_DEC * MOE_LATENT * 2);
        s.dec_moe_idx = take(&cur, S_DEC * MOE_TOP_K * 4);
        s.dec_moe_w = take(&cur, S_DEC * MOE_TOP_K * 4);
        s.dec_moe_mid = take(&cur, S_DEC * MOE_TOP_K * MOE_INTER * 2);
        s.dec_moe_w2_out = take(&cur, S_DEC * MOE_TOP_K * MOE_LATENT * 4);
        s.dec_lat_out = take(&cur, S_DEC * MOE_LATENT * 4);
        s.dec_lat_norm = take(&cur, S_DEC * MOE_LATENT * 2);
        s.dec_routed_out = take(&cur, S_DEC * DIM * 2);

        // Region 2: Disjoint sublayer scratch — Phase A (Mixer: GDP or MQA+DSA) vs Phase B (FFN/MoE).
        // Within Phase A, GDP-only and MQA/DSA-only buffers also alias safely.
        // With DSA_STRIPE=48, B=512 uses ~101 MiB total (< v8's 143 MiB at B=256!).
        const phase_base = cur;

        var cur_a = phase_base;
        s.q_buf = take(&cur_a, B * MQA_Q_DIM * 2);
        s.k_buf = take(&cur_a, B * GDP_K_DIM * 2);
        s.v_buf = take(&cur_a, B * GDP_V_DIM * 2);
        s.attn_mid = take(&cur_a, B * MQA_Q_DIM * 2);
        s.attn_out = take(&cur_a, B * DIM * 2);

        var cur_a1 = cur_a;
        s.q_conv = take(&cur_a1, B * GDP_Q_DIM * 2);
        s.k_conv = take(&cur_a1, B * GDP_K_DIM * 2);
        s.v_conv = take(&cur_a1, B * GDP_V_DIM * 2);
        s.z_buf = take(&cur_a1, B * GDP_O_DIM * 2);
        s.beta_f32 = take(&cur_a1, B * GDP_BETA_DIM * 4);
        s.decay_f32 = take(&cur_a1, B * GDP_NH * 4);
        s.gdp_yg = take(&cur_a1, B * GDP_O_DIM * 4);

        var cur_a2 = cur_a;
        s.dsa_q_norm = take(&cur_a2, B * DIM * 2);
        s.dsa_q = take(&cur_a2, B * DSA_Q_DIM * 2);
        s.dsa_k = take(&cur_a2, B * DSA_HD * 2);
        s.dsa_w = take(&cur_a2, B * DSA_NH * 4);
        s.dsa_scores = take(&cur_a2, @as(u64, DSA_STRIPE) * @as(u64, max_ctx) * 4);
        s.dsa_topk = take(&cur_a2, B * DSA_TOPK * 4);
        s.dsa_topk_tmp = take(&cur_a2, 4 * @as(u64, DSA_TOPK_TMP_SLOT_U32) * 4);
        s.sdpa_split = take(&cur_a2, 4 * @as(u64, MQA_NQ) * SDPA_SPLITS * 258 * 4);

        var cur_b = if (disjoint_moe) @max(cur_a1, cur_a2) else phase_base;
        s.ffn_mid = take(&cur_b, B * DENSE_FFN_INTER * 2);
        s.sh_out = take(&cur_b, B * DIM * 2);
        s.lat_in = take(&cur_b, B * MOE_LATENT * 2);
        s.moe_logits = take(&cur_b, B * MOE_NUM_EXPERTS * 4);
        s.moe_idx = take(&cur_b, B * MOE_TOP_K * 4);
        s.moe_w = take(&cur_b, B * MOE_TOP_K * 4);
        s.moe_mid = take(&cur_b, B * MOE_TOP_K * MOE_INTER * 2);
        s.moe_w2_out = take(&cur_b, B * MOE_TOP_K * MOE_LATENT * 4);
        s.tile_expert = take(&cur_b, @as(u64, MAX_MOE_TILES) * 4);
        s.tile_count = take(&cur_b, @as(u64, MAX_MOE_TILES) * 4);
        s.tile_sk = take(&cur_b, @as(u64, MAX_MOE_TILES) * 32 * 4); // 128 B/tile for TILE_T=32 (S=1024)
        s.num_tiles = take(&cur_b, 4);
        s.lat_out = take(&cur_b, B * MOE_LATENT * 4);
        s.lat_norm = take(&cur_b, B * MOE_LATENT * 2);
        s.routed_out = take(&cur_b, B * DIM * 2);

        s.total_bytes = @max(cur_a1, @max(cur_a2, cur_b));
        return s;
    }
};

const MAX_RESCORE: u32 = 16384;
const SDPA_SPLITS: u32 = 32;
const DSA_TOPK_TMP_SLOT_U32: u32 = 32784;

const IoLayout = struct {
    tok_ids: u64 = 0,
    cur_pos: u64 = 0,
    mtp_pos: u64 = 0,
    mtp_tok_id: u64 = 0,
    cand_delta: u64 = 0,
    lm_overflow: u64 = 0,    // u32: host resets to 0; GPU ORs 1 on CS overflow/non-finite
    out_tok: u64 = 0,        // [4]u32 (slots 0..3)
    out_val: u64 = 0,        // [4]f32 (slots 0..3)
    mtp_draft_tok: u64 = 0,  // u32 (S=2 fast path)
    mtp_draft_val: u64 = 0,  // f32
    mtp_pos_arr: u64 = 0,    // [4]u32 (obs, d0, d1, d2 positions)
    mtp_obs_toks: u64 = 0,   // [4]u32 (k-1 observed real tokens)
    mtp_draft_toks: u64 = 0, // [4]u32 (chained d0, d1, d2)
    mtp_draft_vals: u64 = 0, // [4]f32
    cand_cnt: u64 = 0,       // [4]u32
    cand_ids: u64 = 0,       // [4][MAX_CANDS]u32
    cand_vals: u64 = 0,      // [4][MAX_CANDS]f32
    total_bytes: u64 = 0,

    fn compute() IoLayout {
        var io: IoLayout = .{};
        var cur: u64 = 0;
        const take = struct {
            fn f(c: *u64, bytes: u64) u64 {
                const off = c.*;
                c.* = std.mem.alignForward(u64, off + bytes, 256);
                return off;
            }
        }.f;
        io.tok_ids = take(&cur, @as(u64, MAX_BATCH) * 4);
        io.cur_pos = take(&cur, 4);
        io.mtp_pos = take(&cur, 4);
        io.mtp_tok_id = take(&cur, 4);
        io.cand_delta = take(&cur, 4);
        io.lm_overflow = take(&cur, 4);
        io.out_tok = take(&cur, 4 * 4);
        io.out_val = take(&cur, 4 * 4);
        io.mtp_draft_tok = take(&cur, 4);
        io.mtp_draft_val = take(&cur, 4);
        io.mtp_pos_arr = take(&cur, 4 * 4);
        io.mtp_obs_toks = take(&cur, 4 * 4);
        io.mtp_draft_toks = take(&cur, 4 * 4);
        io.mtp_draft_vals = take(&cur, 4 * 4);
        io.cand_cnt = take(&cur, 4 * 4);
        io.cand_ids = take(&cur, 4 * @as(u64, MAX_CANDS) * 4);
        io.cand_vals = take(&cur, 4 * @as(u64, MAX_CANDS) * 4);
        io.total_bytes = cur;
        return io;
    }
};

const GdpCachePtrs = struct {
    state_va: u64 = 0,
    q_conv_va: u64 = 0,
    k_conv_va: u64 = 0,
    v_conv_va: u64 = 0,
};

const MqaCachePtrs = struct {
    k_va: u64 = 0,
    v_va: u64 = 0,
    k_idx_va: u64 = 0,
    k_off: u64 = 0,
    v_off: u64 = 0,
    k_idx_off: u64 = 0,
};

const LoadedDenseTensor = struct {
    addr: u64 = 0,
    scale_addr: u64 = 0,
    w_host: ?[*]const u8 = null,
    s_host: ?[*]const u8 = null,
    bytes: u64 = 0,
    is_f32: bool = false,
    is_bf16: bool = false,
    ndim: u8 = 0,
    shape: [4]u64 = .{ 0, 0, 0, 0 },
};

fn sigmoidF32(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}

fn shouldSkipTensor(name: []const u8, load_mtp: bool) bool {
    const skip_prefixes = [_][]const u8{
        "vision_encoder.",
        "patch_merger.",
        "pre_mm_projector_norm.",
        "vision_language_adapter.",
    };
    for (skip_prefixes) |p| {
        if (std.mem.startsWith(u8, name, p)) return true;
    }
    if (!load_mtp) {
        if (std.mem.startsWith(u8, name, "mtp_layers.") or
            std.mem.startsWith(u8, name, "mtp_linear.") or
            std.mem.startsWith(u8, name, "mtp_norm"))
        {
            return true;
        }
    }
    if (std.mem.indexOf(u8, name, ".qscale_weight") != null) return true;
    return false;
}

fn isHostScalarTensor(name: []const u8) bool {
    return std.mem.endsWith(u8, name, ".read_logit") or
        std.mem.endsWith(u8, name, ".write_logit") or
        std.mem.endsWith(u8, name, ".retention_logit") or
        std.mem.endsWith(u8, name, ".decay.A_log") or
        std.mem.endsWith(u8, name, ".decay.dt_bias");
}

fn shouldQuantizeFp8(name: []const u8) bool {
    if (std.mem.eql(u8, name, "mtp_linear.weight")) return true;
    if (!std.mem.startsWith(u8, name, "layers.") and !std.mem.startsWith(u8, name, "mtp_layers.")) return false;
    return std.mem.endsWith(u8, name, ".attention.wq.weight") or
        std.mem.endsWith(u8, name, ".attention.wk.weight") or
        std.mem.endsWith(u8, name, ".attention.wv.weight") or
        std.mem.endsWith(u8, name, ".attention.wo.weight") or
        std.mem.endsWith(u8, name, ".attention.wo_gate.weight") or
        std.mem.endsWith(u8, name, ".ffn.ffn.w1.weight") or
        std.mem.endsWith(u8, name, ".ffn.ffn.w2.weight") or
        std.mem.endsWith(u8, name, ".shared_experts.w1.weight") or
        std.mem.endsWith(u8, name, ".shared_experts.w2.weight") or
        std.mem.endsWith(u8, name, ".routed_expert_down_proj.weight") or
        std.mem.endsWith(u8, name, ".routed_expert_up_proj.weight");
}

/// Pure UMA GPU-RO Weight Store for Apple M1 Ultra (dense slabs + 28 MXFP4 expert BOs).
pub const AgxM5Weights = struct {
    allocator: std.mem.Allocator,
    dev: *agx_dev.AgxDevice,
    dense_writeback: bool = false,
    dense_slabs: std.ArrayListUnmanaged(agx_dev.AgxBuffer) = .empty,
    slab_used: std.ArrayListUnmanaged(u64) = .empty,
    expert_slabs: [MAX_MOE_LAYERS]agx_dev.AgxBuffer = .{agx_dev.AgxBuffer{}} ** MAX_MOE_LAYERS,
    num_moe: usize = 0,
    dense_bytes: u64 = 0,
    expert_bytes: u64 = 0,
    ue8m0_zero_count: u64 = 0,
    ue8m0_ff_count: u64 = 0,

    const DENSE_SLAB_SIZE: u64 = 256 * 1024 * 1024; // 256 MiB slabs (< 2 GiB)

    fn allocDenseSlice(self: *AgxM5Weights, byte_len: u64) !struct { va: u64, dst: []u8 } {
        const aligned = std.mem.alignForward(u64, byte_len, 256);
        // Dedicated BO for huge tensors >= 256 MiB (e.g., 1.5 GiB tok_embeddings & output.weight!)
        if (aligned >= DENSE_SLAB_SIZE) {
            try self.dense_slabs.ensureUnusedCapacity(self.allocator, 1);
            try self.slab_used.ensureUnusedCapacity(self.allocator, 1);
            const bo = try self.dev.allocBuffer(aligned, false, false, false);
            self.dense_slabs.appendAssumeCapacity(bo);
            self.slab_used.appendAssumeCapacity(DENSE_SLAB_SIZE); // mark full so packable tensors skip dedicated BOs
            self.dense_bytes += bo.size;
            return .{ .va = bo.gpu_va, .dst = bo.hostSlice().?[0..@intCast(byte_len)] };
        }
        // First-fit into existing 256 MiB writeback slabs to eliminate internal slab fragmentation!
        var chosen: ?usize = null;
        for (self.slab_used.items, 0..) |used, idx| {
            if (used + aligned <= DENSE_SLAB_SIZE) {
                chosen = idx;
                break;
            }
        }
        if (chosen == null) {
            try self.dense_slabs.ensureUnusedCapacity(self.allocator, 1);
            try self.slab_used.ensureUnusedCapacity(self.allocator, 1);
            const bo = try self.dev.allocBuffer(DENSE_SLAB_SIZE, false, false, self.dense_writeback);
            chosen = self.dense_slabs.items.len;
            self.dense_slabs.appendAssumeCapacity(bo);
            self.slab_used.appendAssumeCapacity(0);
            self.dense_bytes += bo.size;
        }
        const idx = chosen.?;
        const bo = &self.dense_slabs.items[idx];
        const off = self.slab_used.items[idx];
        self.slab_used.items[idx] = off + aligned;
        return .{
            .va = bo.gpu_va + off,
            .dst = bo.hostSlice().?[@intCast(off) .. @intCast(off + byte_len)],
        };
    }

    pub fn deinit(self: *AgxM5Weights) void {
        for (0..self.num_moe) |i| {
            self.dev.freeBuffer(&self.expert_slabs[i]);
        }
        for (self.dense_slabs.items) |*s| {
            self.dev.freeBuffer(s);
        }
        self.dense_slabs.deinit(self.allocator);
        self.slab_used.deinit(self.allocator);
        self.num_moe = 0;
    }

    pub fn totalBytes(self: *const AgxM5Weights) u64 {
        return self.dense_bytes + self.expert_bytes;
    }
};

fn readHostBf16Vec3(host_map: *const std.StringHashMap([]u8), name: []const u8) ![3]f32 {
    const raw = host_map.get(name) orelse return error.MissingTensor;
    if (raw.len != 6) return error.UnexpectedScalarTensor;
    var out: [3]f32 = undefined;
    for (0..3) |i| {
        out[i] = weights_mod.bf16ToF32(std.mem.readInt(u16, raw[i * 2 ..][0..2], .little));
    }
    return out;
}

fn readHostBf16Vec24(host_map: *const std.StringHashMap([]u8), name: []const u8) ![24]f32 {
    const raw = host_map.get(name) orelse return error.MissingTensor;
    if (raw.len != 48) return error.UnexpectedScalarTensor;
    var out: [24]f32 = undefined;
    for (0..24) |i| {
        out[i] = weights_mod.bf16ToF32(std.mem.readInt(u16, raw[i * 2 ..][0..2], .little));
    }
    return out;
}

fn readReadCoeff(host_map: *const std.StringHashMap([]u8), comptime fmt: []const u8, args: anytype) !WideReadCoeff {
    var buf: [256]u8 = undefined;
    const name = try std.fmt.bufPrint(&buf, fmt, args);
    const v = try readHostBf16Vec3(host_map, name);
    return .{ .r = .{ sigmoidF32(v[0]), sigmoidF32(v[1]), sigmoidF32(v[2]) } };
}

fn readWriteCoeff(host_map: *const std.StringHashMap([]u8), comptime prefix_fmt: []const u8, args: anytype) !WideWriteCoeff {
    var pbuf: [200]u8 = undefined;
    const pref = try std.fmt.bufPrint(&pbuf, prefix_fmt, args);
    var wbuf: [256]u8 = undefined;
    var rbuf: [256]u8 = undefined;
    const wv = try readHostBf16Vec3(host_map, try std.fmt.bufPrint(&wbuf, "{s}.writer.write_logit", .{pref}));
    const rv = try readHostBf16Vec3(host_map, try std.fmt.bufPrint(&rbuf, "{s}.writer.discount.retention_logit", .{pref}));
    return .{
        .w = .{ 2.0 * sigmoidF32(wv[0]), 2.0 * sigmoidF32(wv[1]), 2.0 * sigmoidF32(wv[2]) },
        .ret = .{
            1.0 - MAX_FORGET * sigmoidF32(-rv[0]),
            1.0 - MAX_FORGET * sigmoidF32(-rv[1]),
            1.0 - MAX_FORGET * sigmoidF32(-rv[2]),
        },
    };
}

fn reqDense(map: *const std.StringHashMap(LoadedDenseTensor), comptime fmt: []const u8, args: anytype) !LoadedDenseTensor {
    var buf: [256]u8 = undefined;
    const name = try std.fmt.bufPrint(&buf, fmt, args);
    return map.get(name) orelse {
        std.debug.print("Mistral5Agx: missing tensor {s}\n", .{name});
        return error.MissingTensor;
    };
}

fn toLin(t: LoadedDenseTensor) DenseLinear {
    return .{
        .addr = t.addr,
        .scale_addr = t.scale_addr,
        .w_host = t.w_host,
        .s_host = t.s_host,
    };
}

fn toLinChecked(t: LoadedDenseTensor, out_dim: u64, in_dim: u64) !DenseLinear {
    const elems = out_dim * in_dim;
    if (!t.is_bf16 or t.is_f32) return error.InvalidTensorDtypeOrSize;
    if (t.ndim != 2 or t.shape[0] != out_dim or t.shape[1] != in_dim) return error.InvalidTensorDtypeOrSize;
    if (t.scale_addr != 0) {
        if (t.bytes != elems) return error.InvalidTensorDtypeOrSize;
    } else {
        if (t.bytes != elems * 2) return error.InvalidTensorDtypeOrSize;
    }
    return toLin(t);
}

fn reqBf16Addr(t: LoadedDenseTensor, elems: u64) !u64 {
    if (!t.is_bf16 or t.is_f32 or t.scale_addr != 0 or t.bytes != elems * 2) return error.InvalidTensorDtypeOrSize;
    if (t.ndim != 1 or t.shape[0] != elems) return error.InvalidTensorDtypeOrSize;
    return t.addr;
}

fn reqBf16ConvAddr(t: LoadedDenseTensor, rows: u64, kernel: u64) !u64 {
    if (!t.is_bf16 or t.is_f32 or t.scale_addr != 0 or t.bytes != rows * kernel * 2) return error.InvalidTensorDtypeOrSize;
    const ok_2d = (t.ndim == 2 and t.shape[0] == rows and t.shape[1] == kernel);
    const ok_3d = (t.ndim == 3 and t.shape[0] == rows and
        ((t.shape[1] == kernel and t.shape[2] == 1) or (t.shape[1] == 1 and t.shape[2] == kernel)));
    if (!ok_2d and !ok_3d) return error.InvalidTensorDtypeOrSize;
    return t.addr;
}

const AneS1024Plan = struct {
    embed_g: ?agx_replay.AgxReplayGraph = null,
    gdp_proj_lo_g: [MAX_LAYER_ENTRIES]?agx_replay.AgxReplayGraph = .{null} ** MAX_LAYER_ENTRIES,
    fb_gdp_hi_g: [MAX_LAYER_ENTRIES]?agx_replay.AgxReplayGraph = .{null} ** MAX_LAYER_ENTRIES,
    gdp_body_g: [MAX_LAYER_ENTRIES]?agx_replay.AgxReplayGraph = .{null} ** MAX_LAYER_ENTRIES,
    dense_ffn_g: [MAX_LAYER_ENTRIES]?agx_replay.AgxReplayGraph = .{null} ** MAX_LAYER_ENTRIES,
    moe_w1_g: [MAX_MOE_LAYERS]?agx_replay.AgxReplayGraph = .{null} ** MAX_MOE_LAYERS,
    mid_g: [MAX_MOE_LAYERS][2]?agx_replay.AgxReplayGraph = .{.{ null, null }} ** MAX_MOE_LAYERS,
    moe_w2_g: [MAX_MOE_LAYERS]?agx_replay.AgxReplayGraph = .{null} ** MAX_MOE_LAYERS,
    join_g: [MAX_MOE_LAYERS]?agx_replay.AgxReplayGraph = .{null} ** MAX_MOE_LAYERS,
    fb_w1_g: [MAX_MOE_LAYERS]?agx_replay.AgxReplayGraph = .{null} ** MAX_MOE_LAYERS,
    fb_wo_g: [MAX_MOE_LAYERS]?agx_replay.AgxReplayGraph = .{null} ** MAX_MOE_LAYERS,
    fb_w2_g: [MAX_MOE_LAYERS]?agx_replay.AgxReplayGraph = .{null} ** MAX_MOE_LAYERS,

    fn deinit(self: *AneS1024Plan, dev: *agx_dev.AgxDevice) void {
        if (self.embed_g) |*g| {
            g.deinit(dev);
            self.embed_g = null;
        }
        for (0..MAX_LAYER_ENTRIES) |li| {
            if (self.gdp_proj_lo_g[li]) |*g| {
                g.deinit(dev);
                self.gdp_proj_lo_g[li] = null;
            }
            if (self.fb_gdp_hi_g[li]) |*g| {
                g.deinit(dev);
                self.fb_gdp_hi_g[li] = null;
            }
            if (self.gdp_body_g[li]) |*g| {
                g.deinit(dev);
                self.gdp_body_g[li] = null;
            }
            if (self.dense_ffn_g[li]) |*g| {
                g.deinit(dev);
                self.dense_ffn_g[li] = null;
            }
        }
        for (0..MAX_MOE_LAYERS) |mi| {
            if (self.moe_w1_g[mi]) |*g| {
                g.deinit(dev);
                self.moe_w1_g[mi] = null;
            }
            for (0..2) |sp| {
                if (self.mid_g[mi][sp]) |*g| {
                    g.deinit(dev);
                    self.mid_g[mi][sp] = null;
                }
            }
            if (self.moe_w2_g[mi]) |*g| {
                g.deinit(dev);
                self.moe_w2_g[mi] = null;
            }
            if (self.join_g[mi]) |*g| {
                g.deinit(dev);
                self.join_g[mi] = null;
            }
            if (self.fb_w1_g[mi]) |*g| {
                g.deinit(dev);
                self.fb_w1_g[mi] = null;
            }
            if (self.fb_wo_g[mi]) |*g| {
                g.deinit(dev);
                self.fb_wo_g[mi] = null;
            }
            if (self.fb_w2_g[mi]) |*g| {
                g.deinit(dev);
                self.fb_w2_g[mi] = null;
            }
        }
    }
};

const EXACT_GRAPH_SLOTS: usize = 4;

const ExactGraphKey = struct {
    S: u32,
    gdp_bank: u2,
    need_sparse: bool,
    lg_idx: u2,
};

const ExactGraphEntry = struct {
    key: ExactGraphKey,
    lru: u64,
    graph: agx_replay.AgxReplayGraph,
};

const ExactMtpKey = struct {
    S_obs: u32,
    need_sparse: bool,
    save_tail_slot: ?u32,
};

const ExactMtpEntry = struct {
    key: ExactMtpKey,
    lru: u64,
    graph: agx_replay.AgxReplayGraph,
};

pub const Mistral5Agx = struct {
    pub const AneFaultStage = enum { gdp, w1, wo, sh };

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

    // Lazily cached power-of-2 AgxReplayGraphs:
    //   [gdp_bank (0..3)][pow2_idx (S=1..1024)][is_sparse (0/1)][logits_mode (0=none, 1=auto/2stage, 2=direct-bf16)]
    graphs: [4][11][2][3]?agx_replay.AgxReplayGraph = .{.{.{.{ null, null, null }} ** 2} ** 11} ** 4,
    // Bounded 4-slot LRU caches for arbitrary non-pow2 prefill S in [8..1023] (and closed MTP tail-save):
    //   Eliminates 4-9x pow2 binary fragmentation on agentic Pi turns & long-ctx tail remainders!
    exact_graphs: [EXACT_GRAPH_SLOTS]?ExactGraphEntry = .{null} ** EXACT_GRAPH_SLOTS,
    exact_mtp_graphs: [EXACT_GRAPH_SLOTS]?ExactMtpEntry = .{null} ** EXACT_GRAPH_SLOTS,
    exact_lru_clock: u64 = 0,
    // Lazily cached MTP graphs (allocated only when mtp != null):
    //   s2_verify_graphs[gdp_bank (0..3)][is_sparse (0/1)][force_full (0=2stage, 1=direct-bf16)]
    //   s4_verify_graphs[gdp_bank (0..3)][is_sparse (0/1)]
    //   mtp_draft3_graphs[obs_cnt (0..3)][is_sparse (0/1)][do_draft (0/1)]
    //   mtp_draft_graphs[src_is_slot1 (0=h_tail, 1=h_slot1)][is_sparse (0/1)]
    //   mtp_observe_graphs[pow2_idx (0..10)][is_sparse (0/1)]
    s2_verify_graphs: [4][2][2]?agx_replay.AgxReplayGraph = .{.{.{ null, null }} ** 2} ** 4,
    s4_verify_graphs: [4][2]?agx_replay.AgxReplayGraph = .{.{ null, null }} ** 4,
    mtp_draft3_graphs: [4][2][2]?agx_replay.AgxReplayGraph = .{.{.{ null, null }} ** 2} ** 4,
    mtp_draft_graphs: [2][2]?agx_replay.AgxReplayGraph = .{.{ null, null }} ** 2,
    mtp_observe_graphs: [11][2]?agx_replay.AgxReplayGraph = .{.{ null, null }} ** 11,
    mtp_observe_tail_graph: ?agx_replay.AgxReplayGraph = null,
    save_tail_graph: ?agx_replay.AgxReplayGraph = null,
    head_bf16_s1_graph: ?agx_replay.AgxReplayGraph = null,
    head_bf16_s2_graph: ?agx_replay.AgxReplayGraph = null,
    ane_plan: ?*AneS1024Plan = null,
    ane_rig: ?*m5_ane.M5AnePrefillRig = null,
    ane_uma_reserved: u64 = 0,
    ane_requested: bool = false,
    /// Optional debug fault-injection trigger (CLI-only): forces an ANE fallback on chunk 0
    /// at the specified stage (`gdp`: layer index `li`, `w1`/`wo`/`sh`: MoE index `mi`).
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
        const pat_val = root_obj.get("hybrid_layer_pattern") orelse return error.MissingHybridPattern;
        const pattern = switch (pat_val) {
            .string => |s| s,
            else => return error.InvalidHybridPattern,
        };

        var descs: [MAX_LAYER_ENTRIES]m5_nv.LayerDesc = undefined;
        var moe_st_ids: [MAX_MOE_LAYERS]u32 = undefined;
        const counts = try m5_nv.parseHybridPattern(pattern, &descs, &moe_st_ids);
        if (counts.num_gdp > MAX_GDP_LAYERS or counts.num_mqa > MAX_MQA_LAYERS or counts.num_moe > MAX_MOE_LAYERS) {
            return error.UnsupportedLayerCounts;
        }

        // Parse consolidated.safetensors.index.json early so we know whether MTP weights exist!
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

        // Load embedded Mistral 5 AGX kernel bundle
        var mod = try agx_replay.AgxKernelModule.load(allocator, dev, m5_abi.MISTRAL5_G13X_AGXBIN);
        errdefer mod.deinit(dev);
        const kernels = try m5_abi.M5AgxKernels.bind(&mod);

        const max_ctx = opts.max_ctx;
        const want_ane = opts.ane_prefill and opts.fp8_dense;
        if (opts.ane_prefill and !opts.fp8_dense) {
            std.debug.print("Mistral5Agx: --ane-prefill requires --fp8-dense; falling back to GPU-only\n", .{});
        }
        const sl = ScratchLayout.compute(max_ctx, want_ane);
        const io_layout = IoLayout.compute();

        // Allocate mutable UMA buffers
        var scratch_buf = try dev.allocBuffer(sl.total_bytes, false, true, want_ane);
        errdefer dev.freeBuffer(&scratch_buf);
        // 4 logit slots (4 MiB) for S=4 depth=3 lossless MTP rejection sampling
        var logits_buf = try dev.allocBuffer(@as(u64, VOCAB) * 4 * 4, false, true, true);
        errdefer dev.freeBuffer(&logits_buf);
        var io_buf = try dev.allocBuffer(io_layout.total_bytes, false, true, true);
        errdefer dev.freeBuffer(&io_buf);
        @memset(io_buf.hostSlice().?, 0);

        const gdp_param_bytes: u64 = @as(u64, counts.num_gdp) * 48 * 4;
        var gdp_param_buf = try dev.allocBuffer(gdp_param_bytes, false, false, false);
        errdefer dev.freeBuffer(&gdp_param_buf);

        const gdp_state_per_layer: u64 = @as(u64, GDP_NH) * GDP_DV * GDP_DK * 4;
        const gdp_state_bytes: u64 = @as(u64, counts.num_gdp) * gdp_state_per_layer;
        const gdp_conv_per_layer: u64 = @as(u64, GDP_Q_DIM + GDP_K_DIM + GDP_V_DIM) * 3 * 4;
        const gdp_conv_bytes: u64 = @as(u64, counts.num_gdp) * gdp_conv_per_layer;

        var gdp_state_banks: [4]agx_dev.AgxBuffer = .{agx_dev.AgxBuffer{}} ** 4;
        var gdp_conv_banks: [4]agx_dev.AgxBuffer = .{agx_dev.AgxBuffer{}} ** 4;
        const num_banks: usize = if (load_mtp) 4 else 1;
        errdefer {
            for (0..4) |bi| {
                if (gdp_state_banks[bi].size > 0) dev.freeBuffer(&gdp_state_banks[bi]);
                if (gdp_conv_banks[bi].size > 0) dev.freeBuffer(&gdp_conv_banks[bi]);
            }
        }
        for (0..num_banks) |bi| {
            gdp_state_banks[bi] = try dev.allocBuffer(gdp_state_bytes, false, true, true);
            gdp_conv_banks[bi] = try dev.allocBuffer(gdp_conv_bytes, false, true, true);
        }

        const mqa_k_bytes: u64 = @as(u64, max_ctx) * MQA_KV_DIM * 2;
        const mqa_v_bytes: u64 = @as(u64, max_ctx) * MQA_KV_DIM * 2;
        const mqa_kidx_bytes: u64 = @as(u64, max_ctx) * DSA_HD * 2;
        const mqa_per_layer: u64 = mqa_k_bytes + mqa_v_bytes + mqa_kidx_bytes;
        const mqa_kv_bytes: u64 = @as(u64, counts.num_mqa) * mqa_per_layer;
        var mqa_kv_slab = try dev.allocBuffer(mqa_kv_bytes, false, true, true);
        errdefer dev.freeBuffer(&mqa_kv_slab);

        // Stream ALL dense + MXFP4 weights in ONE sequential pass over safetensors shards!
        var wstore = AgxM5Weights{
            .allocator = allocator,
            .dev = dev,
            .dense_writeback = want_ane,
            .num_moe = counts.num_moe,
        };
        errdefer wstore.deinit();

        const layer_exp_bytes: u64 = @as(u64, MOE_NUM_EXPERTS) * m5_abi.EXP_TOTAL_BYTES;
        for (0..counts.num_moe) |mi| {
            wstore.expert_slabs[mi] = try dev.allocBuffer(layer_exp_bytes, false, false, false);
            wstore.expert_bytes += wstore.expert_slabs[mi].size;
        }

        var mtp_expert_slab: agx_dev.AgxBuffer = .{};
        var mtp_kv_slab: agx_dev.AgxBuffer = .{};
        var mtp_logits_buf: agx_dev.AgxBuffer = .{};
        errdefer {
            if (mtp_expert_slab.size > 0) dev.freeBuffer(&mtp_expert_slab);
            if (mtp_kv_slab.size > 0) dev.freeBuffer(&mtp_kv_slab);
            if (mtp_logits_buf.size > 0) dev.freeBuffer(&mtp_logits_buf);
        }
        if (load_mtp) {
            mtp_expert_slab = try dev.allocBuffer(layer_exp_bytes, false, false, false);
            mtp_kv_slab = try dev.allocBuffer(mqa_per_layer, false, true, true);
            mtp_logits_buf = try dev.allocBuffer(@as(u64, VOCAB) * 4, false, true, false);
        }

        var st_to_moe: [80]i8 = [_]i8{-1} ** 80;
        for (moe_st_ids[0..counts.num_moe], 0..) |st_id, mi| {
            if (st_id < st_to_moe.len) st_to_moe[st_id] = @intCast(mi);
        }

        var dense_map = std.StringHashMap(LoadedDenseTensor).init(allocator);
        defer dense_map.deinit();
        var host_map = std.StringHashMap([]u8).init(allocator);
        defer {
            var hit = host_map.valueIterator();
            while (hit.next()) |v| allocator.free(v.*);
            host_map.deinit();
        }
        var owned_keys: std.ArrayListUnmanaged([]u8) = .empty;
        defer {
            for (owned_keys.items) |k| allocator.free(k);
            owned_keys.deinit(allocator);
        }

        var seen_shards = std.StringHashMap(void).init(allocator);
        defer seen_shards.deinit();
        var shard_names: std.ArrayListUnmanaged([]const u8) = .empty;
        defer shard_names.deinit(allocator);

        var wit = wmap.iterator();
        while (wit.next()) |e| {
            const sname = switch (e.value_ptr.*) {
                .string => |s| s,
                else => return error.InvalidModelIndex,
            };
            if (!seen_shards.contains(sname)) {
                try seen_shards.put(sname, {});
                try shard_names.append(allocator, sname);
            }
        }
        std.mem.sort([]const u8, shard_names.items, {}, struct {
            fn lt(_: void, a: []const u8, b: []const u8) bool {
                return std.mem.order(u8, a, b) == .lt;
            }
        }.lt);

        const total_moe_slabs: usize = counts.num_moe + @as(usize, @intFromBool(load_mtp));
        const part_masks = try allocator.alloc(u8, total_moe_slabs * MOE_NUM_EXPERTS);
        defer allocator.free(part_masks);
        @memset(part_masks, 0);
        var loaded_exp_parts: usize = 0;
        const expected_exp_parts: usize = total_moe_slabs * MOE_NUM_EXPERTS * 4;
        var n_dense: usize = 0;

        // Reusable ordinary-RAM buffers for FP8 quantization (never read back WC BOs!)
        var fp8_w_tmp: []u8 = &.{};
        defer if (fp8_w_tmp.len > 0) allocator.free(fp8_w_tmp);
        var fp8_s_tmp: []u8 = &.{};
        defer if (fp8_s_tmp.len > 0) allocator.free(fp8_s_tmp);

        const t_load0 = agx_dev.clockMonotonicNs();
        for (shard_names.items) |sname| {
            const full = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ model_dir, sname });
            defer allocator.free(full);

            var sf = try safetensors.SafetensorsFile.open(allocator, full);
            defer sf.deinit();

            for (sf.tensors) |t| {
                defer sf.releaseTensorPages(t);
                if (shouldSkipTensor(t.name, load_mtp)) continue;

                // 1. Check if this is an MXFP4 expert tensor:
                //    "layers.<L>.experts.<E>.w{1,2}.weight{_scale}" OR "mtp_layers.0.experts.<E>..."
                if (std.mem.indexOf(u8, t.name, ".experts.") != null) {
                    var moe_l: usize = 0;
                    var is_mtp_exp = false;
                    var rest: []const u8 = "";
                    if (std.mem.startsWith(u8, t.name, "layers.")) {
                        const after_l = t.name["layers.".len..];
                        const dot1 = std.mem.indexOfScalar(u8, after_l, '.') orelse continue;
                        const st_l = std.fmt.parseInt(u32, after_l[0..dot1], 10) catch continue;
                        if (st_l >= st_to_moe.len or st_to_moe[st_l] < 0) continue;
                        moe_l = @intCast(st_to_moe[st_l]);
                        rest = after_l[dot1 + 1 ..];
                    } else if (load_mtp and std.mem.startsWith(u8, t.name, "mtp_layers.0.")) {
                        moe_l = counts.num_moe;
                        is_mtp_exp = true;
                        rest = t.name["mtp_layers.0.".len..];
                    } else {
                        continue;
                    }
                    if (!std.mem.startsWith(u8, rest, "experts.")) continue;
                    const after_e = rest["experts.".len..];
                    const dot2 = std.mem.indexOfScalar(u8, after_e, '.') orelse continue;
                    const eid = std.fmt.parseInt(usize, after_e[0..dot2], 10) catch continue;
                    if (eid >= MOE_NUM_EXPERTS) continue;
                    const leaf = after_e[dot2 + 1 ..];

                    var sub_off: u64 = 0;
                    var exp_len: u64 = 0;
                    var part_bit: u8 = 0;
                    var is_scale = false;
                    if (std.mem.eql(u8, leaf, "w1.weight")) {
                        sub_off = m5_abi.EXP_OFF_W1;
                        exp_len = EXP_W1_BYTES;
                        part_bit = 1;
                    } else if (std.mem.eql(u8, leaf, "w1.weight_scale")) {
                        sub_off = m5_abi.EXP_OFF_W1S;
                        exp_len = EXP_W1S_BYTES;
                        part_bit = 2;
                        is_scale = true;
                    } else if (std.mem.eql(u8, leaf, "w2.weight")) {
                        sub_off = m5_abi.EXP_OFF_W2;
                        exp_len = EXP_W2_BYTES;
                        part_bit = 4;
                    } else if (std.mem.eql(u8, leaf, "w2.weight_scale")) {
                        sub_off = m5_abi.EXP_OFF_W2S;
                        exp_len = EXP_W2S_BYTES;
                        part_bit = 8;
                        is_scale = true;
                    } else {
                        continue;
                    }

                    const mask_idx = moe_l * MOE_NUM_EXPERTS + eid;
                    if ((part_masks[mask_idx] & part_bit) != 0) return error.DuplicateExpertTensor;
                    part_masks[mask_idx] |= part_bit;

                    const src = sf.tensorBytes(t);
                    if (src.len != exp_len) return error.InvalidExpertTensorSize;
                    if (is_scale) {
                        for (src) |b| {
                            if (b == 0) wstore.ue8m0_zero_count += 1;
                            if (b == 255) wstore.ue8m0_ff_count += 1;
                        }
                    }

                    const dst_base = if (is_mtp_exp) mtp_expert_slab.hostSlice().? else wstore.expert_slabs[moe_l].hostSlice().?;
                    const dst_off: usize = @intCast(@as(u64, eid) * m5_abi.EXP_TOTAL_BYTES + sub_off);
                    @memcpy(dst_base[dst_off .. dst_off + src.len], src);
                    loaded_exp_parts += 1;
                    continue;
                }

                const src = sf.tensorBytes(t);
                const key_copy = try allocator.dupe(u8, t.name);
                try owned_keys.append(allocator, key_copy);

                // 2. Host-only tiny scalar / vec3 / vec24 tensors
                if (isHostScalarTensor(t.name)) {
                    const copy = try allocator.dupe(u8, src);
                    try host_map.put(key_copy, copy);
                    continue;
                }

                var t_shape: [4]u64 = .{ 0, 0, 0, 0 };
                const t_ndim: u8 = @intCast(@min(t.shape.len, 4));
                for (0..t_ndim) |di| t_shape[di] = t.shape[di];
                const t_is_bf16 = std.mem.eql(u8, t.dtype, "BF16");

                // 3. Dense GPU-RO tensor (optionally quantized on-load to Block-32 FP8 E4M3FN + UE8M0)
                if (opts.fp8_dense and shouldQuantizeFp8(t.name) and t_is_bf16 and (src.len & 63) == 0) {
                    const n_elems = src.len >> 1;
                    const n_blocks = n_elems >> 5;
                    if (fp8_w_tmp.len < n_elems) {
                        const new_buf = try allocator.alloc(u8, n_elems);
                        if (fp8_w_tmp.len > 0) allocator.free(fp8_w_tmp);
                        fp8_w_tmp = new_buf;
                    }
                    if (fp8_s_tmp.len < n_blocks) {
                        const new_buf = try allocator.alloc(u8, n_blocks);
                        if (fp8_s_tmp.len > 0) allocator.free(fp8_s_tmp);
                        fp8_s_tmp = new_buf;
                    }
                    try weights_mod.quantizeBf16ToFp8Block32(src, fp8_w_tmp[0..n_elems], fp8_s_tmp[0..n_blocks]);

                    const w_slot = try wstore.allocDenseSlice(n_elems);
                    @memcpy(w_slot.dst, fp8_w_tmp[0..n_elems]);
                    const s_slot = try wstore.allocDenseSlice(n_blocks);
                    @memcpy(s_slot.dst, fp8_s_tmp[0..n_blocks]);
                    try dense_map.put(key_copy, .{
                        .addr = w_slot.va,
                        .scale_addr = s_slot.va,
                        .w_host = if (want_ane) w_slot.dst.ptr else null,
                        .s_host = if (want_ane) s_slot.dst.ptr else null,
                        .bytes = n_elems,
                        .is_f32 = false,
                        .is_bf16 = true,
                        .ndim = t_ndim,
                        .shape = t_shape,
                    });
                } else {
                    const slot = try wstore.allocDenseSlice(src.len);
                    @memcpy(slot.dst, src);
                    try dense_map.put(key_copy, .{
                        .addr = slot.va,
                        .scale_addr = 0,
                        .w_host = if (want_ane and src.len < AgxM5Weights.DENSE_SLAB_SIZE) slot.dst.ptr else null,
                        .bytes = src.len,
                        .is_f32 = std.mem.eql(u8, t.dtype, "F32"),
                        .is_bf16 = t_is_bf16,
                        .ndim = t_ndim,
                        .shape = t_shape,
                    });
                    // When MTP is enabled, also build a draft-only Block-32 FP8 copy of `output.weight`
                    // (~792 MiB) so MTP drafting runs ~2x faster while the main verifier stays 100% BF16!
                    if (load_mtp and std.mem.eql(u8, t.name, "output.weight") and t_is_bf16 and (src.len & 63) == 0) {
                        const n_elems = src.len >> 1;
                        const n_blocks = n_elems >> 5;
                        const dw_tmp = try allocator.alloc(u8, n_elems);
                        defer allocator.free(dw_tmp);
                        const ds_tmp = try allocator.alloc(u8, n_blocks);
                        defer allocator.free(ds_tmp);
                        try weights_mod.quantizeBf16ToFp8Block32(src, dw_tmp, ds_tmp);
                        const dw_slot = try wstore.allocDenseSlice(n_elems);
                        @memcpy(dw_slot.dst, dw_tmp);
                        const ds_slot = try wstore.allocDenseSlice(n_blocks);
                        @memcpy(ds_slot.dst, ds_tmp);
                        const dk = try allocator.dupe(u8, "output.weight.mtp_fp8");
                        try owned_keys.append(allocator, dk);
                        try dense_map.put(dk, .{
                            .addr = dw_slot.va,
                            .scale_addr = ds_slot.va,
                            .bytes = n_elems,
                            .is_f32 = false,
                            .is_bf16 = true,
                            .ndim = t_ndim,
                            .shape = t_shape,
                        });
                        // Precompute upward-rounded per-row Cauchy-Schwarz error bounds (1 MiB)
                        // from the exact in-memory BF16 and quantized FP8 bytes for lossless 2-stage LM head!
                        if (src.len != @as(usize, VOCAB) * DIM * 2) return error.InvalidOutputWeightShape;
                        const err_slot = try wstore.allocDenseSlice(@as(usize, VOCAB) * 4);
                        const err_f32: [*]f32 = @ptrCast(@alignCast(err_slot.dst.ptr));
                        try computeLmErrCoeffs(src, dw_tmp, ds_tmp, err_f32[0..VOCAB]);
                        const ek = try allocator.dupe(u8, "output.weight.err_coeff");
                        try owned_keys.append(allocator, ek);
                        try dense_map.put(ek, .{
                            .addr = err_slot.va,
                            .scale_addr = 0,
                            .bytes = @as(usize, VOCAB) * 4,
                            .is_f32 = true,
                        });
                    }
                }
                n_dense += 1;
            }
        }

        if (loaded_exp_parts != expected_exp_parts) {
            std.debug.print("Mistral5Agx: loaded {d}/{d} MXFP4 expert parts\n", .{ loaded_exp_parts, expected_exp_parts });
            return error.IncompleteMxfp4Experts;
        }

        var layers: [MAX_LAYER_ENTRIES]LayerWeights = undefined;
        var gdp_caches: [4][MAX_GDP_LAYERS]GdpCachePtrs = .{.{GdpCachePtrs{}} ** MAX_GDP_LAYERS} ** 4;
        var mqa_caches: [MAX_MQA_LAYERS]MqaCachePtrs = undefined;
        const gdp_param_f32: [*]f32 = @ptrCast(@alignCast(gdp_param_buf.hostSlice().?.ptr));

        for (0..counts.num_layers) |li| {
            const d = descs[li];
            const st = d.st_layer;
            var lw: LayerWeights = .{ .desc = d };

            if (d.kind == .gdp_only or d.kind == .gdp_moe) {
                const gi: usize = @intCast(d.gdp_idx);
                lw.attn_norm = try reqBf16Addr(try reqDense(&dense_map, "layers.{d}.attention_norm.weight", .{st}), DIM);
                lw.attn_read = try readReadCoeff(&host_map, "layers.{d}.attention_connection.reader.read_logit", .{st});
                lw.attn_write = try readWriteCoeff(&host_map, "layers.{d}.attention_connection", .{st});
                lw.gdp = .{
                    .wq = try toLinChecked(try reqDense(&dense_map, "layers.{d}.attention.wq.weight", .{st}), GDP_Q_DIM, DIM),
                    .wk = try toLinChecked(try reqDense(&dense_map, "layers.{d}.attention.wk.weight", .{st}), GDP_K_DIM, DIM),
                    .wv = try toLinChecked(try reqDense(&dense_map, "layers.{d}.attention.wv.weight", .{st}), GDP_V_DIM, DIM),
                    .wo = try toLinChecked(try reqDense(&dense_map, "layers.{d}.attention.wo.weight", .{st}), DIM, GDP_O_DIM),
                    .wo_gate = try toLinChecked(try reqDense(&dense_map, "layers.{d}.attention.wo_gate.weight", .{st}), GDP_O_DIM, DIM),
                    .w_beta = try toLinChecked(try reqDense(&dense_map, "layers.{d}.attention.w_beta.weight", .{st}), GDP_NH * 3, DIM),
                    .w_decay = try toLinChecked(try reqDense(&dense_map, "layers.{d}.attention.w_decay.weight", .{st}), GDP_NH, DIM),
                    .q_conv1d = try reqBf16ConvAddr(try reqDense(&dense_map, "layers.{d}.attention.q_conv1d.weight", .{st}), GDP_Q_DIM, 4),
                    .k_conv1d = try reqBf16ConvAddr(try reqDense(&dense_map, "layers.{d}.attention.k_conv1d.weight", .{st}), GDP_K_DIM, 4),
                    .v_conv1d = try reqBf16ConvAddr(try reqDense(&dense_map, "layers.{d}.attention.v_conv1d.weight", .{st}), GDP_V_DIM, 4),
                    .o_norm = try reqBf16Addr(try reqDense(&dense_map, "layers.{d}.attention.o_norm.weight", .{st}), GDP_O_DIM),
                };
                var abuf: [128]u8 = undefined;
                var bbuf: [128]u8 = undefined;
                const a_log = try readHostBf16Vec24(&host_map, try std.fmt.bufPrint(&abuf, "layers.{d}.attention.decay.A_log", .{st}));
                const dt_b = try readHostBf16Vec24(&host_map, try std.fmt.bufPrint(&bbuf, "layers.{d}.attention.decay.dt_bias", .{st}));
                const base_f = gi * 48;
                for (0..24) |h| {
                    gdp_param_f32[base_f + h] = -@exp(a_log[h]);
                    gdp_param_f32[base_f + 24 + h] = dt_b[h];
                }
                lw.gdp.neg_exp_a_va = gdp_param_buf.gpu_va + @as(u64, base_f) * 4;
                lw.gdp.dt_bias_va = gdp_param_buf.gpu_va + @as(u64, base_f + 24) * 4;

                for (0..num_banks) |bi| {
                    const conv_base = gdp_conv_banks[bi].gpu_va + @as(u64, gi) * gdp_conv_per_layer;
                    gdp_caches[bi][gi] = .{
                        .state_va = gdp_state_banks[bi].gpu_va + @as(u64, gi) * gdp_state_per_layer,
                        .q_conv_va = conv_base,
                        .k_conv_va = conv_base + @as(u64, GDP_Q_DIM) * 3 * 4,
                        .v_conv_va = conv_base + @as(u64, GDP_Q_DIM + GDP_K_DIM) * 3 * 4,
                    };
                }
            } else if (d.kind == .mqa_moe) {
                const ai: usize = @intCast(d.mqa_idx);
                lw.attn_norm = try reqBf16Addr(try reqDense(&dense_map, "layers.{d}.attention_norm.weight", .{st}), DIM);
                lw.attn_read = try readReadCoeff(&host_map, "layers.{d}.attention_connection.reader.read_logit", .{st});
                lw.attn_write = try readWriteCoeff(&host_map, "layers.{d}.attention_connection", .{st});
                lw.mqa = .{
                    .wq = try toLinChecked(try reqDense(&dense_map, "layers.{d}.attention.wq.weight", .{st}), MQA_Q_DIM, DIM),
                    .wk = try toLinChecked(try reqDense(&dense_map, "layers.{d}.attention.wk.weight", .{st}), MQA_KV_DIM, DIM),
                    .wv = try toLinChecked(try reqDense(&dense_map, "layers.{d}.attention.wv.weight", .{st}), MQA_KV_DIM, DIM),
                    .wo = try toLinChecked(try reqDense(&dense_map, "layers.{d}.attention.wo.weight", .{st}), DIM, MQA_Q_DIM),
                    .idx_q_norm_w = try reqBf16Addr(try reqDense(&dense_map, "layers.{d}.attention.indexer.q_input_norm.weight", .{st}), DIM),
                    .idx_q_norm_b = try reqBf16Addr(try reqDense(&dense_map, "layers.{d}.attention.indexer.q_input_norm.bias", .{st}), DIM),
                    .idx_k_norm_w = try reqBf16Addr(try reqDense(&dense_map, "layers.{d}.attention.indexer.k_norm.weight", .{st}), DSA_HD),
                    .idx_k_norm_b = try reqBf16Addr(try reqDense(&dense_map, "layers.{d}.attention.indexer.k_norm.bias", .{st}), DSA_HD),
                    .idx_wq_b = try toLinChecked(try reqDense(&dense_map, "layers.{d}.attention.indexer.wq_b.weight", .{st}), DSA_NH * DSA_HD, DIM),
                    .idx_wk = try toLinChecked(try reqDense(&dense_map, "layers.{d}.attention.indexer.wk.weight", .{st}), DSA_HD, DIM),
                    .idx_weights_proj = try toLinChecked(try reqDense(&dense_map, "layers.{d}.attention.indexer.weights_proj.weight", .{st}), DSA_NH, DIM),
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
                lw.ffn_norm = try reqBf16Addr(try reqDense(&dense_map, "layers.{d}.ffn_norm.weight", .{st}), DIM);
                lw.ffn_read = try readReadCoeff(&host_map, "layers.{d}.ffn_connection.reader.read_logit", .{st});
                lw.ffn_write = try readWriteCoeff(&host_map, "layers.{d}.ffn_connection", .{st});
                lw.dense_ffn = .{
                    .w1 = try toLinChecked(try reqDense(&dense_map, "layers.{d}.ffn.ffn.w1.weight", .{st}), DENSE_FFN_INTER, DIM),
                    .w2 = try toLinChecked(try reqDense(&dense_map, "layers.{d}.ffn.ffn.w2.weight", .{st}), DIM, DENSE_FFN_INTER),
                };
            } else if (d.kind == .gdp_moe or d.kind == .mqa_moe) {
                const mi: usize = @intCast(d.moe_idx);
                const fn_t = try reqDense(&dense_map, "layers.{d}.ffn_norm.weight", .{st});
                lw.ffn_norm = try reqBf16Addr(fn_t, DIM);
                if (fn_t.w_host) |p| {
                    lw.ffn_norm_host = @ptrCast(@alignCast(p));
                }
                lw.ffn_read = try readReadCoeff(&host_map, "layers.{d}.ffn_connection.reader.read_logit", .{st});
                lw.ffn_write = try readWriteCoeff(&host_map, "layers.{d}.ffn_connection", .{st});
                const rb_t = try reqDense(&dense_map, "layers.{d}.router_biases", .{st});
                if (!rb_t.is_f32 or rb_t.bytes != @as(u64, MOE_NUM_EXPERTS) * 4) {
                    return error.InvalidTensorDtypeOrSize;
                }
                lw.moe = .{
                    .shortcut_norm = try reqBf16Addr(try reqDense(&dense_map, "layers.{d}.shortcut_moe_pre_norm.weight", .{st}), DIM),
                    .shortcut_read = try readReadCoeff(&host_map, "layers.{d}.shortcut_moe_reader.read_logit", .{st}),
                    .gate_w = try toLinChecked(try reqDense(&dense_map, "layers.{d}.gate.weight", .{st}), MOE_NUM_EXPERTS, DIM),
                    .router_biases = rb_t.addr,
                    .down_proj = try toLinChecked(try reqDense(&dense_map, "layers.{d}.routed_expert_down_proj.weight", .{st}), MOE_LATENT, DIM),
                    .up_proj = try toLinChecked(try reqDense(&dense_map, "layers.{d}.routed_expert_up_proj.weight", .{st}), DIM, MOE_LATENT),
                    .routed_norm = try reqBf16Addr(try reqDense(&dense_map, "layers.{d}.routed_expert_norm.weight", .{st}), MOE_LATENT),
                    .sh_w1 = try toLinChecked(try reqDense(&dense_map, "layers.{d}.shared_experts.w1.weight", .{st}), MOE_SHARED_INTER, DIM),
                    .sh_w2 = try toLinChecked(try reqDense(&dense_map, "layers.{d}.shared_experts.w2.weight", .{st}), DIM, MOE_SHARED_INTER),
                    .experts_base_va = wstore.expert_slabs[mi].gpu_va,
                };
            }
            layers[li] = lw;
        }

        const tok_emb_t = try reqDense(&dense_map, "tok_embeddings.weight", .{});
        if (tok_emb_t.scale_addr != 0) return error.InvalidTensorDtypeOrSize;
        _ = try toLinChecked(tok_emb_t, VOCAB, DIM);
        const output_norm = try reqBf16Addr(try reqDense(&dense_map, "norm.weight", .{}), DIM);
        const out_w_t = try reqDense(&dense_map, "output.weight", .{});
        if (out_w_t.scale_addr != 0) return error.InvalidTensorDtypeOrSize;
        _ = try toLinChecked(out_w_t, VOCAB, DIM);
        const readout_read = try readReadCoeff(&host_map, "wide_residual_readout.read_logit", .{});

        var mtp_opt: ?MtpWeights = null;
        if (load_mtp) {
            const mtp_rb = try reqDense(&dense_map, "mtp_layers.0.router_biases", .{});
            if (!mtp_rb.is_f32 or mtp_rb.bytes != @as(u64, MOE_NUM_EXPERTS) * 4) return error.InvalidTensorDtypeOrSize;
            const kv_base = mtp_kv_slab.gpu_va;
            mtp_opt = .{
                .norm_e = try reqBf16Addr(try reqDense(&dense_map, "mtp_norm_e.weight", .{}), DIM),
                .norm_h = try reqBf16Addr(try reqDense(&dense_map, "mtp_norm_h.weight", .{}), DIM),
                .eh_linear = try toLinChecked(try reqDense(&dense_map, "mtp_linear.weight", .{}), DIM, DIM * 2),
                .attn_norm = try reqBf16Addr(try reqDense(&dense_map, "mtp_layers.0.attention_norm.weight", .{}), DIM),
                .mqa = .{
                    .wq = try toLinChecked(try reqDense(&dense_map, "mtp_layers.0.attention.wq.weight", .{}), MQA_Q_DIM, DIM),
                    .wk = try toLinChecked(try reqDense(&dense_map, "mtp_layers.0.attention.wk.weight", .{}), MQA_KV_DIM, DIM),
                    .wv = try toLinChecked(try reqDense(&dense_map, "mtp_layers.0.attention.wv.weight", .{}), MQA_KV_DIM, DIM),
                    .wo = try toLinChecked(try reqDense(&dense_map, "mtp_layers.0.attention.wo.weight", .{}), DIM, MQA_Q_DIM),
                    .idx_q_norm_w = try reqBf16Addr(try reqDense(&dense_map, "mtp_layers.0.attention.indexer.q_input_norm.weight", .{}), DIM),
                    .idx_q_norm_b = try reqBf16Addr(try reqDense(&dense_map, "mtp_layers.0.attention.indexer.q_input_norm.bias", .{}), DIM),
                    .idx_k_norm_w = try reqBf16Addr(try reqDense(&dense_map, "mtp_layers.0.attention.indexer.k_norm.weight", .{}), DSA_HD),
                    .idx_k_norm_b = try reqBf16Addr(try reqDense(&dense_map, "mtp_layers.0.attention.indexer.k_norm.bias", .{}), DSA_HD),
                    .idx_wq_b = try toLinChecked(try reqDense(&dense_map, "mtp_layers.0.attention.indexer.wq_b.weight", .{}), DSA_NH * DSA_HD, DIM),
                    .idx_wk = try toLinChecked(try reqDense(&dense_map, "mtp_layers.0.attention.indexer.wk.weight", .{}), DSA_HD, DIM),
                    .idx_weights_proj = try toLinChecked(try reqDense(&dense_map, "mtp_layers.0.attention.indexer.weights_proj.weight", .{}), DSA_NH, DIM),
                },
                .ffn_norm = try reqBf16Addr(try reqDense(&dense_map, "mtp_layers.0.ffn_norm.weight", .{}), DIM),
                .moe = .{
                    .shortcut_norm = try reqBf16Addr(try reqDense(&dense_map, "mtp_layers.0.shortcut_moe_pre_norm.weight", .{}), DIM),
                    .gate_w = try toLinChecked(try reqDense(&dense_map, "mtp_layers.0.gate.weight", .{}), MOE_NUM_EXPERTS, DIM),
                    .router_biases = mtp_rb.addr,
                    .down_proj = try toLinChecked(try reqDense(&dense_map, "mtp_layers.0.routed_expert_down_proj.weight", .{}), MOE_LATENT, DIM),
                    .up_proj = try toLinChecked(try reqDense(&dense_map, "mtp_layers.0.routed_expert_up_proj.weight", .{}), DIM, MOE_LATENT),
                    .routed_norm = try reqBf16Addr(try reqDense(&dense_map, "mtp_layers.0.routed_expert_norm.weight", .{}), MOE_LATENT),
                    .sh_w1 = try toLinChecked(try reqDense(&dense_map, "mtp_layers.0.shared_experts.w1.weight", .{}), MOE_SHARED_INTER, DIM),
                    .sh_w2 = try toLinChecked(try reqDense(&dense_map, "mtp_layers.0.shared_experts.w2.weight", .{}), DIM, MOE_SHARED_INTER),
                    .experts_base_va = mtp_expert_slab.gpu_va,
                },
                .final_norm = try reqBf16Addr(try reqDense(&dense_map, "mtp_norm.weight", .{}), DIM),
                .draft_output_weight = if (dense_map.get("output.weight.mtp_fp8")) |dt| try toLinChecked(dt, VOCAB, DIM) else try toLinChecked(out_w_t, VOCAB, DIM),
                .kv_slab = mtp_kv_slab,
                .kv_cache = .{
                    .k_va = kv_base,
                    .v_va = kv_base + mqa_k_bytes,
                    .k_idx_va = kv_base + mqa_k_bytes + mqa_v_bytes,
                    .k_off = 0,
                    .v_off = mqa_k_bytes,
                    .k_idx_off = mqa_k_bytes + mqa_v_bytes,
                },
                .expert_slab = mtp_expert_slab,
                .logits_buf = mtp_logits_buf,
                .kv_bytes = mqa_per_layer,
            };
        }

        var ane_rig: ?*m5_ane.M5AnePrefillRig = null;
        var ane_uma_reserved: u64 = 0;
        errdefer if (ane_rig) |rig| {
            const retained = rig.deinit(allocator);
            allocator.destroy(rig);
            dev.uma_allocated_bytes -|= (ane_uma_reserved -| retained);
        };
        if (want_ane) {
            // Validate all offloaded FP8 & BF16 norm host pointers upfront so mid-chunk fp8Mat/norm can never fail!
            var host_ptrs_ok = true;
            for (0..counts.num_layers) |li| {
                const lw = &layers[li];
                if (lw.desc.kind == .gdp_only) {
                    if (lw.gdp.wq.w_host == null or lw.gdp.wq.s_host == null or
                        lw.gdp.wk.w_host == null or lw.gdp.wk.s_host == null or
                        lw.gdp.wv.w_host == null or lw.gdp.wv.s_host == null or
                        lw.gdp.wo_gate.w_host == null or lw.gdp.wo_gate.s_host == null)
                    {
                        host_ptrs_ok = false;
                        break;
                    }
                } else if (lw.desc.kind == .gdp_moe) {
                    if (lw.gdp.wq.w_host == null or lw.gdp.wq.s_host == null or
                        lw.gdp.wk.w_host == null or lw.gdp.wk.s_host == null or
                        lw.gdp.wv.w_host == null or lw.gdp.wv.s_host == null or
                        lw.gdp.wo_gate.w_host == null or lw.gdp.wo_gate.s_host == null or
                        lw.gdp.wo.w_host == null or lw.gdp.wo.s_host == null or
                        lw.ffn_norm_host == null or
                        lw.moe.sh_w1.w_host == null or lw.moe.sh_w1.s_host == null or
                        lw.moe.sh_w2.w_host == null or lw.moe.sh_w2.s_host == null)
                    {
                        host_ptrs_ok = false;
                        break;
                    }
                } else if (lw.desc.kind == .mqa_moe) {
                    if (lw.mqa.wq.w_host == null or lw.mqa.wq.s_host == null or
                        lw.mqa.wo.w_host == null or lw.mqa.wo.s_host == null or
                        lw.ffn_norm_host == null or
                        lw.moe.sh_w1.w_host == null or lw.moe.sh_w1.s_host == null or
                        lw.moe.sh_w2.w_host == null or lw.moe.sh_w2.s_host == null)
                    {
                        host_ptrs_ok = false;
                        break;
                    }
                }
            }
            const need_ane = ane_tmpls.totalDualDieBytes();
            if (!host_ptrs_ok) {
                std.debug.print("Mistral5Agx: --ane-prefill missing FP8 host pointers; falling back to GPU-only\n", .{});
            } else if (dev.uma_allocated_bytes + need_ane > dev.uma_budget_bytes) {
                std.debug.print(
                    "Mistral5Agx: --ane-prefill needs {d} MiB but only {d} MiB UMA budget remains; falling back to GPU-only\n",
                    .{
                        need_ane / (1024 * 1024),
                        (dev.uma_budget_bytes -| dev.uma_allocated_bytes) / (1024 * 1024),
                    },
                );
            } else {
                const rig = try allocator.create(m5_ane.M5AnePrefillRig);
                if (rig.init(allocator)) |_| {
                    ane_rig = rig;
                    ane_uma_reserved = rig.total_bytes;
                    dev.uma_allocated_bytes += ane_uma_reserved;
                } else |err| {
                    allocator.destroy(rig);
                    std.debug.print(
                        "Mistral5Agx: --ane-prefill unavailable ({s}); falling back to GPU-only\n",
                        .{@errorName(err)},
                    );
                }
            }
        }

        capabilities.cpuStoreFence();
        const load_s = @as(f64, @floatFromInt(agx_dev.clockMonotonicNs() - t_load0)) / 1e9;
        std.debug.print(
            "Mistral5Agx loaded in {d:.1}s: {d} dense tensors ({d} MiB [{s}]) + {d} MXFP4 experts ({d} MiB, mtp={s}, ane_prefill={s}, 100% UMA resident, {d} BOs, ue8m0_zero={d}, ue8m0_ff={d})\n",
            .{
                load_s,
                n_dense,
                wstore.dense_bytes / (1024 * 1024),
                if (opts.fp8_dense) "FP8-E4M3" else "BF16",
                total_moe_slabs * MOE_NUM_EXPERTS,
                (wstore.expert_bytes + mtp_expert_slab.size) / (1024 * 1024),
                if (mtp_opt != null) "on" else "off",
                if (ane_rig != null) "on" else "off",
                dev.live_binds.items.len,
                wstore.ue8m0_zero_count,
                wstore.ue8m0_ff_count,
            },
        );

        var self = Mistral5Agx{
            .allocator = allocator,
            .dev = dev,
            .mod = mod,
            .kernels = kernels,
            .wstore = wstore,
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
            .layers = layers,
            .gdp_caches = gdp_caches,
            .mqa_caches = mqa_caches,
            .mtp = mtp_opt,
            .tok_embeddings = tok_emb_t.addr,
            .output_norm = output_norm,
            .output_weight = toLin(out_w_t),
            .lm_fp8_weight = if (dense_map.get("output.weight.mtp_fp8")) |dt| toLin(dt) else .{},
            .lm_err_coeff_va = if (dense_map.get("output.weight.err_coeff")) |et| et.addr else 0,
            .readout_read = readout_read,
            .max_ctx = max_ctx,
            .mtp_swap_eh = opts.mtp_swap_eh,
            .fp8_dense = opts.fp8_dense,
            .all_barriers = opts.all_barriers,
        };
        try self.resetState();
        return self;
    }

    /// Free all compiled replay graphs (allows toggling `all_barriers` without reloading weights).
    pub fn clearGraphs(self: *Mistral5Agx) void {
        for (0..4) |bi| {
            for (0..11) |p2| {
                for (0..2) |sp| {
                    for (0..3) |lg| {
                        if (self.graphs[bi][p2][sp][lg]) |*g| {
                            g.deinit(self.dev);
                            self.graphs[bi][p2][sp][lg] = null;
                        }
                    }
                }
            }
            for (0..2) |sp| {
                for (0..2) |ff| {
                    if (self.s2_verify_graphs[bi][sp][ff]) |*g| {
                        g.deinit(self.dev);
                        self.s2_verify_graphs[bi][sp][ff] = null;
                    }
                }
                if (self.s4_verify_graphs[bi][sp]) |*g| {
                    g.deinit(self.dev);
                    self.s4_verify_graphs[bi][sp] = null;
                }
            }
        }
        for (0..11) |p2| {
            for (0..2) |sp| {
                if (self.mtp_observe_graphs[p2][sp]) |*g| {
                    g.deinit(self.dev);
                    self.mtp_observe_graphs[p2][sp] = null;
                }
            }
        }
        for (0..2) |s_idx| {
            for (0..2) |sp| {
                if (self.mtp_draft_graphs[s_idx][sp]) |*g| {
                    g.deinit(self.dev);
                    self.mtp_draft_graphs[s_idx][sp] = null;
                }
            }
        }
        for (0..4) |oc| {
            for (0..2) |sp| {
                for (0..2) |dd| {
                    if (self.mtp_draft3_graphs[oc][sp][dd]) |*g| {
                        g.deinit(self.dev);
                        self.mtp_draft3_graphs[oc][sp][dd] = null;
                    }
                }
            }
        }
        for (&self.exact_graphs) |*slot| {
            if (slot.*) |*e| {
                e.graph.deinit(self.dev);
                slot.* = null;
            }
        }
        for (&self.exact_mtp_graphs) |*slot| {
            if (slot.*) |*e| {
                e.graph.deinit(self.dev);
                slot.* = null;
            }
        }
        if (self.ane_plan) |p| {
            p.deinit(self.dev);
            self.allocator.destroy(p);
            self.ane_plan = null;
        }
    }

    pub fn deinitChecked(self: *Mistral5Agx) !void {
        if (self.dev.quarantined) return error.DeviceQuarantined;
        for (0..4) |bi| {
            for (0..11) |p2| {
                for (0..2) |sp| {
                    for (0..3) |lg| {
                        if (self.graphs[bi][p2][sp][lg]) |*g| {
                            g.deinit(self.dev);
                            self.graphs[bi][p2][sp][lg] = null;
                        }
                    }
                }
            }
            for (0..2) |sp| {
                for (0..2) |ff| {
                    if (self.s2_verify_graphs[bi][sp][ff]) |*g| {
                        g.deinit(self.dev);
                        self.s2_verify_graphs[bi][sp][ff] = null;
                    }
                }
                if (self.s4_verify_graphs[bi][sp]) |*g| {
                    g.deinit(self.dev);
                    self.s4_verify_graphs[bi][sp] = null;
                }
            }
        }
        for (0..4) |obs| {
            for (0..2) |sp| {
                for (0..2) |dd| {
                    if (self.mtp_draft3_graphs[obs][sp][dd]) |*g| {
                        g.deinit(self.dev);
                        self.mtp_draft3_graphs[obs][sp][dd] = null;
                    }
                }
            }
        }
        for (0..2) |src| {
            for (0..2) |sp| {
                if (self.mtp_draft_graphs[src][sp]) |*g| {
                    g.deinit(self.dev);
                    self.mtp_draft_graphs[src][sp] = null;
                }
            }
        }
        for (0..11) |p2| {
            for (0..2) |sp| {
                if (self.mtp_observe_graphs[p2][sp]) |*g| {
                    g.deinit(self.dev);
                    self.mtp_observe_graphs[p2][sp] = null;
                }
            }
        }
        for (&self.exact_graphs) |*slot| {
            if (slot.*) |*e| {
                e.graph.deinit(self.dev);
                slot.* = null;
            }
        }
        for (&self.exact_mtp_graphs) |*slot| {
            if (slot.*) |*e| {
                e.graph.deinit(self.dev);
                slot.* = null;
            }
        }
        if (self.mtp_observe_tail_graph) |*g| {
            g.deinit(self.dev);
            self.mtp_observe_tail_graph = null;
        }
        if (self.save_tail_graph) |*g| {
            g.deinit(self.dev);
            self.save_tail_graph = null;
        }
        if (self.head_bf16_s1_graph) |*hg| {
            hg.deinit(self.dev);
            self.head_bf16_s1_graph = null;
        }
        if (self.head_bf16_s2_graph) |*hg| {
            hg.deinit(self.dev);
            self.head_bf16_s2_graph = null;
        }
        if (self.ane_plan) |p| {
            p.deinit(self.dev);
            self.allocator.destroy(p);
            self.ane_plan = null;
        }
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
        if (self.isDeviceFaulted() or self.poisoned) return;
        self.cand_delta = delta;
    }

    pub fn setLmForceFull(self: *Mistral5Agx, force: bool) void {
        if (self.isDeviceFaulted() or self.poisoned) return;
        self.lm_force_full = force;
    }

    pub fn isAnePrefillActive(self: *const Mistral5Agx) bool {
        if (self.num_moe == 0) return false;
        const rig = self.ane_rig orelse return false;
        return !rig.quarantined;
    }

    pub fn aneChunksExecuted(self: *const Mistral5Agx) u64 {
        const rig = self.ane_rig orelse return 0;
        return rig.chunks_executed;
    }

    pub fn aneStats(self: *const Mistral5Agx) AneStats {
        if (self.ane_rig) |rig| {
            return .{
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
        }
        return .{ .requested = self.ane_requested };
    }

    pub fn resetState(self: *Mistral5Agx) !void {
        if (self.isDeviceFaulted()) return error.DeviceFaulted;
        self.poisoned = true;
        self.gdp_bank_idx = 0;
        @memset(self.gdp_state_banks[0].hostSlice().?[0..@intCast(self.gdp_state_bytes)], 0);
        @memset(self.gdp_conv_banks[0].hostSlice().?[0..@intCast(self.gdp_conv_bytes)], 0);
        capabilities.cpuStoreFence();
        self.pos = 0;
        self.mtp_pos = 0;
        self.mtp_ready = false;
        self.mtp_pending_mode = .none;
        self.valid_logit_slots = 0;
        self.mtp_redraft_ready = false;
        self.mtp_expect_tok = null;
        self.poisoned = false;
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
        if (self.mtp) |*m| {
            std.crypto.secureZero(u8, m.kv_slab.hostSlice().?);
        }
        std.crypto.secureZero(u8, self.scratch_buf.hostSlice().?);
        std.crypto.secureZero(u8, self.logits_buf.hostSlice().?);
        std.crypto.secureZero(u8, self.io_buf.hostSlice().?);
        if (self.ane_rig) |rig| rig.scrubActivationBuffers();
        capabilities.cpuStoreFence();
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

    /// Direct UMA `GEM_WRITEBACK` PrefixSnapshot capture (<1 ms, zero staging DMA!).
    pub fn capturePrefixSnapshot(self: *Mistral5Agx, allocator: std.mem.Allocator, prefix_tokens: []const u32) !PrefixSnapshot {
        if (self.isDeviceFaulted()) return error.DeviceFaulted;
        if (self.poisoned) return error.ModelPoisoned;
        if (self.mtp_pending_mode != .none) return error.MtpVerifyPending;
        if (prefix_tokens.len != self.pos) return error.SnapshotLengthMismatch;
        capabilities.cpuLoadFence();

        const toks_copy = try allocator.dupe(u32, prefix_tokens);
        errdefer {
            std.crypto.secureZero(u32, toks_copy);
            allocator.free(toks_copy);
        }

        const gdp_s_len: usize = @intCast(self.gdp_state_bytes);
        const gdp_c_len: usize = @intCast(self.gdp_conv_bytes);
        const k_row_bytes: usize = @as(usize, self.pos) * MQA_KV_DIM * 2;
        const kidx_row_bytes: usize = @as(usize, self.pos) * DSA_HD * 2;
        const mqa_total_bytes: usize = self.num_mqa * (k_row_bytes * 2 + kidx_row_bytes);

        const gdp_state = try allocator.alloc(u8, gdp_s_len);
        errdefer {
            std.crypto.secureZero(u8, gdp_state);
            allocator.free(gdp_state);
        }
        const gdp_conv = try allocator.alloc(u8, gdp_c_len);
        errdefer {
            std.crypto.secureZero(u8, gdp_conv);
            allocator.free(gdp_conv);
        }
        const mqa_kv = try allocator.alloc(u8, mqa_total_bytes);
        errdefer {
            std.crypto.secureZero(u8, mqa_kv);
            allocator.free(mqa_kv);
        }

        const bank = self.gdp_bank_idx;
        @memcpy(gdp_state, self.gdp_state_banks[bank].hostSlice().?[0..gdp_s_len]);
        @memcpy(gdp_conv, self.gdp_conv_banks[bank].hostSlice().?[0..gdp_c_len]);

        if (self.pos > 0) {
            const kv_src = self.mqa_kv_slab.hostSlice().?;
            var dst_off: usize = 0;
            for (0..self.num_mqa) |ai| {
                const ac = &self.mqa_caches[ai];
                @memcpy(mqa_kv[dst_off .. dst_off + k_row_bytes], kv_src[@intCast(ac.k_off) .. @intCast(ac.k_off + k_row_bytes)]);
                dst_off += k_row_bytes;
                @memcpy(mqa_kv[dst_off .. dst_off + k_row_bytes], kv_src[@intCast(ac.v_off) .. @intCast(ac.v_off + k_row_bytes)]);
                dst_off += k_row_bytes;
                @memcpy(mqa_kv[dst_off .. dst_off + kidx_row_bytes], kv_src[@intCast(ac.k_idx_off) .. @intCast(ac.k_idx_off + kidx_row_bytes)]);
                dst_off += kidx_row_bytes;
            }
        }

        return .{
            .tokens = toks_copy,
            .pos = self.pos,
            .gdp_state = gdp_state,
            .gdp_conv = gdp_conv,
            .mqa_kv = mqa_kv,
        };
    }

    /// Direct UMA `GEM_WRITEBACK` PrefixSnapshot restore (<1 ms, leading 0x17f barrier ensures GPU coherency!).
    pub fn restorePrefixSnapshot(self: *Mistral5Agx, snap: *const PrefixSnapshot) !void {
        if (self.isDeviceFaulted()) return error.DeviceFaulted;
        if (snap.pos > self.max_ctx) return error.ContextOverflow;
        if (snap.tokens.len != snap.pos) return error.InvalidSnapshot;
        const gdp_s_len: usize = @intCast(self.gdp_state_bytes);
        const gdp_c_len: usize = @intCast(self.gdp_conv_bytes);
        const k_row_bytes: usize = @as(usize, snap.pos) * MQA_KV_DIM * 2;
        const kidx_row_bytes: usize = @as(usize, snap.pos) * DSA_HD * 2;
        const exp_mqa: usize = self.num_mqa * (k_row_bytes * 2 + kidx_row_bytes);
        if (snap.gdp_state.len != gdp_s_len or snap.gdp_conv.len != gdp_c_len or snap.mqa_kv.len != exp_mqa) {
            return error.InvalidSnapshot;
        }

        self.poisoned = true;
        self.gdp_bank_idx = 0;
        @memcpy(self.gdp_state_banks[0].hostSlice().?[0..gdp_s_len], snap.gdp_state);
        @memcpy(self.gdp_conv_banks[0].hostSlice().?[0..gdp_c_len], snap.gdp_conv);

        if (snap.pos > 0) {
            const kv_dst = self.mqa_kv_slab.hostSlice().?;
            var src_off: usize = 0;
            for (0..self.num_mqa) |ai| {
                const ac = &self.mqa_caches[ai];
                @memcpy(kv_dst[@intCast(ac.k_off) .. @intCast(ac.k_off + k_row_bytes)], snap.mqa_kv[src_off .. src_off + k_row_bytes]);
                src_off += k_row_bytes;
                @memcpy(kv_dst[@intCast(ac.v_off) .. @intCast(ac.v_off + k_row_bytes)], snap.mqa_kv[src_off .. src_off + k_row_bytes]);
                src_off += k_row_bytes;
                @memcpy(kv_dst[@intCast(ac.k_idx_off) .. @intCast(ac.k_idx_off + kidx_row_bytes)], snap.mqa_kv[src_off .. src_off + kidx_row_bytes]);
                src_off += kidx_row_bytes;
            }
        }
        capabilities.cpuStoreFence();
        self.pos = snap.pos;
        self.mtp_pos = 0;
        self.mtp_ready = false;
        self.mtp_pending_mode = .none;
        self.valid_logit_slots = 0;
        self.mtp_redraft_ready = false;
        self.mtp_expect_tok = null;
        self.poisoned = false;
    }

    /// Extended PrefixSnapshot capture that also preserves MTP KV cache & `mtp_h_tail`!
    pub fn captureAgxPrefixSnapshot(self: *Mistral5Agx, allocator: std.mem.Allocator, prefix_tokens: []const u32, observe_mtp: bool) !AgxPrefixSnapshot {
        const base = try self.capturePrefixSnapshot(allocator, prefix_tokens);
        var out = AgxPrefixSnapshot{
            .tokens = base.tokens,
            .pos = base.pos,
            .gdp_state = base.gdp_state,
            .gdp_conv = base.gdp_conv,
            .mqa_kv = base.mqa_kv,
        };
        errdefer out.deinit(allocator);

        if (observe_mtp and self.mtp != null and self.mtp_ready and self.pos > 0 and self.mtp_pos + 1 == self.pos) {
            const m = &self.mtp.?;
            const mpos = self.mtp_pos;
            const k_b: usize = @as(usize, mpos) * MQA_KV_DIM * 2;
            const ki_b: usize = @as(usize, mpos) * DSA_HD * 2;
            const mtp_kv = try allocator.alloc(u8, k_b * 2 + ki_b);
            errdefer allocator.free(mtp_kv);
            if (mpos > 0) {
                const src = m.kv_slab.hostSlice().?;
                @memcpy(mtp_kv[0..k_b], src[@intCast(m.kv_cache.k_off) .. @intCast(m.kv_cache.k_off + k_b)]);
                @memcpy(mtp_kv[k_b .. k_b * 2], src[@intCast(m.kv_cache.v_off) .. @intCast(m.kv_cache.v_off + k_b)]);
                @memcpy(mtp_kv[k_b * 2 .. k_b * 2 + ki_b], src[@intCast(m.kv_cache.k_idx_off) .. @intCast(m.kv_cache.k_idx_off + ki_b)]);
            }
            const tail_len: usize = DIM * 2;
            const tail = try allocator.alloc(u8, tail_len);
            @memcpy(tail, self.scratch_buf.hostSlice().?[@intCast(self.sl.mtp_h_tail) .. @intCast(self.sl.mtp_h_tail + tail_len)]);
            out.mtp_kv = mtp_kv;
            out.mtp_h_tail = tail;
            out.mtp_pos = mpos;
            out.mtp_ready = true;
        }
        return out;
    }

    pub fn restoreAgxPrefixSnapshot(self: *Mistral5Agx, snap: *const AgxPrefixSnapshot) !void {
        const base = PrefixSnapshot{
            .tokens = snap.tokens,
            .pos = snap.pos,
            .gdp_state = snap.gdp_state,
            .gdp_conv = snap.gdp_conv,
            .mqa_kv = snap.mqa_kv,
        };
        try self.restorePrefixSnapshot(&base);
        if (snap.mtp_ready and self.mtp != null and snap.mtp_pos + 1 == snap.pos and snap.mtp_h_tail.len == DIM * 2) {
            const m = &self.mtp.?;
            const mpos = snap.mtp_pos;
            const k_b: usize = @as(usize, mpos) * MQA_KV_DIM * 2;
            const ki_b: usize = @as(usize, mpos) * DSA_HD * 2;
            if (snap.mtp_kv.len == k_b * 2 + ki_b) {
                if (mpos > 0) {
                    const dst = m.kv_slab.hostSlice().?;
                    @memcpy(dst[@intCast(m.kv_cache.k_off) .. @intCast(m.kv_cache.k_off + k_b)], snap.mtp_kv[0..k_b]);
                    @memcpy(dst[@intCast(m.kv_cache.v_off) .. @intCast(m.kv_cache.v_off + k_b)], snap.mtp_kv[k_b .. k_b * 2]);
                    @memcpy(dst[@intCast(m.kv_cache.k_idx_off) .. @intCast(m.kv_cache.k_idx_off + ki_b)], snap.mtp_kv[k_b * 2 .. k_b * 2 + ki_b]);
                }
                @memcpy(self.scratch_buf.hostSlice().?[@intCast(self.sl.mtp_h_tail) .. @intCast(self.sl.mtp_h_tail + DIM * 2)], snap.mtp_h_tail);
                capabilities.cpuStoreFence();
                self.mtp_pos = mpos;
                self.mtp_ready = true;
                self.mtp_expect_tok = null;
            }
        }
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
            const tail_negligible = active_delta >= 11.5 * cfg.temperature or min_p_exact;
            if (cnt >= 1 and cnt <= MAX_CANDS and (tail_negligible or cnt >= cfg.top_k)) {
                const cids_all = self.ioPtr([4][MAX_CANDS]u32, self.io_layout.cand_ids);
                const cvals_all = self.ioPtr([4][MAX_CANDS]f32, self.io_layout.cand_vals);
                return sampler.buildFilteredDistFromCands(cids_all[slot][0..cnt], cvals_all[slot][0..cnt], cfg);
            }
        }

        // Ensure logits_buf[slot] contains exact BF16 logits (lazy head-only fallback if 2-stage ran!)
        if (!self.lm_full_logits_valid[slot]) {
            try self.materializeFullBf16LogitsForSlot(slot);
        }
        // Direct zero-copy read from GEM_WRITEBACK logits_buf[slot]!
        const f32_ptr: [*]const f32 = @ptrCast(@alignCast(self.logits_buf.hostSlice().?.ptr));
        const off = slot * VOCAB;
        return sampler.buildFilteredDistF32(f32_ptr[off .. off + VOCAB], cfg, seen_counts);
    }

    inline fn usesTwoStageLmHead(self: *const Mistral5Agx, n_logits: u32) bool {
        return (n_logits == 1 or n_logits == 2) and self.lm_err_coeff_va != 0 and self.lm_fp8_weight.scale_addr != 0;
    }

    fn materializeFullBf16LogitsForSlot(self: *Mistral5Agx, slot: usize) !void {
        if (slot >= 4) return error.InvalidLogitSlot;
        errdefer self.poisoned = true;
        if (self.lm_last_width == 2) {
            if (self.head_bf16_s2_graph == null) {
                var g = agx_replay.AgxReplayGraph.init(self.allocator);
                errdefer g.deinit(self.dev);
                g.leading_barrier = .g13x;
                // Uses m5_bf16_gemv_s4 (S=2) so bits match the in-graph S=2 rescore/fallback 0-ULP!
                try self.emitLinear(&g, self.dAddr(self.sl.lm_x_save), self.output_weight, self.logits_buf.gpu_va, 0, VOCAB, DIM, 2, 2, true);
                try g.compile(self.dev, &self.mod, false);
                self.head_bf16_s2_graph = g;
            }
            _ = try self.head_bf16_s2_graph.?.submitAndWait(self.dev, STEP_TIMEOUT_NS);
            capabilities.cpuLoadFence();
            self.lm_full_logits_valid[0] = true;
            self.lm_full_logits_valid[1] = true;
        } else {
            if (self.head_bf16_s1_graph == null) {
                var g = agx_replay.AgxReplayGraph.init(self.allocator);
                errdefer g.deinit(self.dev);
                g.leading_barrier = .g13x;
                // Uses m5_bf16_gemv (S=1) so bits match the in-graph S=1 rescore/fallback 0-ULP!
                try self.emitLinear(&g, self.dAddr(self.sl.lm_x_save), self.output_weight, self.logits_buf.gpu_va, 0, VOCAB, DIM, 1, 2, true);
                try g.compile(self.dev, &self.mod, false);
                self.head_bf16_s1_graph = g;
            }
            _ = try self.head_bf16_s1_graph.?.submitAndWait(self.dev, STEP_TIMEOUT_NS);
            capabilities.cpuLoadFence();
            self.lm_full_logits_valid[0] = true;
        }
    }

    /// Host-side exact full-BF16 LM head recovery when 2-stage Cauchy-Schwarz filter sets `lm_overflow != 0`
    /// (or when `lm_force_full` was requested). Computes exact lowest-ID argmax on `logits_buf[0..width]`,
    /// clears stale `cand_cnt` so `buildDistForSlot` reads exact full logits, and on S=2 repairs
    /// `mtp.kv_cache[pos0 + 1]` + `mtp_draft_tok` from `sl.mtp_h_slot1` + exact `out_tok[1]`!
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
            const row = f32_ptr[slot * VOCAB .. (slot + 1) * VOCAB];
            var best_i: u32 = 0;
            var best_v: f32 = -std.math.inf(f32);
            var have_any: bool = false;
            for (row, 0..) |v, idx| {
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
            const need_sparse = (pos0 + 2 > DSA_TOPK);
            self.ioPtr(u32, self.io_layout.mtp_tok_id).* = out_tok[1];
            self.ioPtr(u32, self.io_layout.mtp_pos).* = pos0 + 1;
            capabilities.cpuStoreFence();
            const dg = try self.getOrCompileMtpDraftGraph(true, need_sparse);
            _ = try dg.submitAndWait(self.dev, STEP_TIMEOUT_NS);
            capabilities.cpuLoadFence();
        }
    }

    inline fn dAddr(self: *const Mistral5Agx, off: u64) u64 {
        return self.scratch_buf.gpu_va + off;
    }

    inline fn ioAddr(self: *const Mistral5Agx, off: u64) u64 {
        return self.io_buf.gpu_va + off;
    }

    inline fn ioPtr(self: *Mistral5Agx, comptime T: type, off: u64) *T {
        const raw = self.io_buf.hostSlice().?;
        return @ptrCast(@alignCast(raw.ptr + @as(usize, @intCast(off))));
    }

    inline fn scratchBf16Ptr(self: *const Mistral5Agx, off: u64) [*]u16 {
        const raw = self.scratch_buf.hostSlice().?;
        return @ptrCast(@alignCast(raw.ptr + @as(usize, @intCast(off))));
    }

    fn fp8Mat(lin: DenseLinear) !m5_ane.Fp8HostMat {
        return .{
            .w = lin.w_host orelse return error.MissingFp8HostPtr,
            .s = lin.s_host orelse return error.MissingFp8HostPtr,
        };
    }

    inline fn bar(self: *const Mistral5Agx, want_barrier: bool) agx_replay.BarrierKind {
        return if (self.all_barriers or want_barrier) .g13x else .none;
    }

    fn emitLinear(
        self: *const Mistral5Agx,
        g: *agx_replay.AgxReplayGraph,
        x_va: u64,
        w: DenseLinear,
        y_va: u64,
        extra_va: u64,
        M: u32,
        K: u32,
        S: u32,
        out_mode: u32,
        barrier_after: bool,
    ) !void {
        const b = self.bar(barrier_after);
        if (w.scale_addr != 0) {
            const a = m5_abi.Fp8MatmulArgs{
                .x_addr = x_va,
                .w_addr = w.addr,
                .s_addr = w.scale_addr,
                .y_addr = y_va,
                .extra_addr = extra_va,
                .M = M,
                .K = K,
                .S = S,
                .out_mode = out_mode,
            };
            if ((S >= 448 and S < 768 and M >= 1536 and M <= 3072) or (S >= 768 and M >= 9216)) {
                try g.addDispatch(self.kernels.fp8_gemm_64x128, .{ (M + 63) / 64, (S + 127) / 128, 1 }, std.mem.asBytes(&a), b);
            } else if (S >= 64) {
                try g.addDispatch(self.kernels.fp8_gemm_64, .{ (M + 63) / 64, (S + 63) / 64, 1 }, std.mem.asBytes(&a), b);
            } else if (S >= 8) {
                try g.addDispatch(self.kernels.fp8_gemm, .{ (M + 63) / 64, (S + 31) / 32, 1 }, std.mem.asBytes(&a), b);
            } else if (S == 2) {
                try g.addDispatch(self.kernels.fp8_gemv_s2, .{ (M + 3) / 4, 1, 1 }, std.mem.asBytes(&a), b);
            } else if (S == 3 or S == 4) {
                try g.addDispatch(self.kernels.fp8_gemv_s4, .{ (M + 3) / 4, 1, 1 }, std.mem.asBytes(&a), b);
            } else {
                try g.addDispatch(self.kernels.fp8_gemv, .{ (M + 3) / 4, S, 1 }, std.mem.asBytes(&a), b);
            }
        } else {
            const a = m5_abi.Bf16MatmulArgs{
                .x_addr = x_va,
                .w_addr = w.addr,
                .y_addr = y_va,
                .extra_addr = extra_va,
                .M = M,
                .K = K,
                .S = S,
                .out_mode = out_mode,
            };
            if (S >= 8) {
                try g.addDispatch(self.kernels.bf16_gemm, .{ (M + 63) / 64, (S + 31) / 32, 1 }, std.mem.asBytes(&a), b);
            } else if (S >= 2 and S <= 4) {
                try g.addDispatch(self.kernels.bf16_gemv_s4, .{ (M + 3) / 4, 1, 1 }, std.mem.asBytes(&a), b);
            } else {
                try g.addDispatch(self.kernels.bf16_gemv, .{ (M + 3) / 4, S, 1 }, std.mem.asBytes(&a), b);
            }
        }
    }

    fn emitDsaScoreAndTopk(
        self: *const Mistral5Agx,
        g: *agx_replay.AgxReplayGraph,
        S: u32,
        k_idx_va: u64,
        pos_va: u64,
        dsa_wgs_x: u32,
    ) !void {
        var q0: u32 = 0;
        while (q0 < S) : (q0 += DSA_STRIPE) {
            const chunk_s: u32 = @min(DSA_STRIPE, S - q0);
            const sc_a = m5_abi.DsaScoreArgs{
                .q_idx_addr = self.dAddr(self.sl.dsa_q) + @as(u64, q0) * DSA_Q_DIM * 2,
                .k_idx_cache = k_idx_va,
                .w_idx_addr = self.dAddr(self.sl.dsa_w) + @as(u64, q0) * DSA_NH * 4,
                .scores_addr = self.dAddr(self.sl.dsa_scores),
                .pos_addr = pos_va,
                .pos0 = q0,
                .kv_stride = self.max_ctx,
                .S = chunk_s,
                .num_wgs_x = dsa_wgs_x,
            };
            if (S >= 8) {
                try g.addDispatch(self.kernels.dsa_score_cm, .{ dsa_wgs_x, (chunk_s + 7) / 8, 1 }, std.mem.asBytes(&sc_a), .g13x);
            } else {
                try g.addDispatch(self.kernels.dsa_score, .{ dsa_wgs_x, (chunk_s + 3) / 4, 1 }, std.mem.asBytes(&sc_a), .g13x);
            }

            const topk_dst = self.dAddr(self.sl.dsa_topk) + @as(u64, q0) * DSA_TOPK * 4;
            if (S <= 4) {
                const nw: u32 = 32;
                var a = m5_abi.DsaTopkArgs{
                    .scores_addr = self.dAddr(self.sl.dsa_scores),
                    .topk_addr = topk_dst,
                    .pos_addr = pos_va,
                    .tmp_addr = self.dAddr(self.sl.dsa_topk_tmp),
                    .pos0 = q0,
                    .kv_stride = self.max_ctx,
                    .topk = DSA_TOPK,
                    .num_wgs_x = nw,
                    .phase = 1,
                    .shift = 24,
                };
                // 5-dispatch zero-reduce zero-count 32-WG radix Top-K:
                // passes 1..3 reduce prev hist bank in-WG; phase 4 derives exact gt/eq from hist[0..3] & emits!
                inline for ([_]u32{ 24, 16, 8, 0 }) |sh| {
                    a.phase = 1;
                    a.shift = sh;
                    try g.addDispatch(self.kernels.dsa_topk, .{ nw, chunk_s, 1 }, std.mem.asBytes(&a), .g13x);
                }
                a.phase = 4;
                a.shift = 0;
                try g.addDispatch(self.kernels.dsa_topk, .{ nw, chunk_s, 1 }, std.mem.asBytes(&a), .g13x);
            } else {
                const tk_a = m5_abi.DsaTopkArgs{
                    .scores_addr = self.dAddr(self.sl.dsa_scores),
                    .topk_addr = topk_dst,
                    .pos_addr = pos_va,
                    .pos0 = q0,
                    .kv_stride = self.max_ctx,
                    .topk = DSA_TOPK,
                };
                try g.addDispatch(self.kernels.dsa_topk, .{ chunk_s, 1, 1 }, std.mem.asBytes(&tk_a), .g13x);
            }
        }
    }

    const LayerOpenNorm = struct {
        norm1_w: u64,
        out1: u64,
        r1: WideReadCoeff,
        norm2_w: u64 = 0,
        out2: u64 = 0,
        r2: WideReadCoeff = .{ .r = .{ 0.0, 0.0, 0.0 } },
    };

    fn layerOpenNorm(self: *const Mistral5Agx, li: usize) LayerOpenNorm {
        const lw = &self.layers[li];
        const d = lw.desc;
        if (d.kind == .dense_ffn_only) {
            return .{
                .norm1_w = lw.ffn_norm,
                .out1 = self.dAddr(self.sl.x_norm),
                .r1 = lw.ffn_read,
            };
        }
        const has_sc = (d.kind == .gdp_moe or d.kind == .mqa_moe);
        return .{
            .norm1_w = lw.attn_norm,
            .out1 = self.dAddr(self.sl.x_norm),
            .r1 = lw.attn_read,
            .norm2_w = if (has_sc) lw.moe.shortcut_norm else 0,
            .out2 = if (has_sc) self.dAddr(self.sl.shortcut) else 0,
            .r2 = if (has_sc) lw.moe.shortcut_read else .{ .r = .{ 0.0, 0.0, 0.0 } },
        };
    }

    fn emitWideWriteMaybeFuse(
        self: *const Mistral5Agx,
        g: *agx_replay.AgxReplayGraph,
        S: u32,
        update1_va: u64,
        update2_va: u64,
        wc: WideWriteCoeff,
        next_norm: ?LayerOpenNorm,
        barrier_after: bool,
    ) !void {
        const b = self.bar(barrier_after);
        if (next_norm) |nn| {
            const wwrn = m5_abi.WideWriteReadNormArgs{
                .streams_addr = self.dAddr(self.sl.streams),
                .update1_addr = update1_va,
                .update2_addr = update2_va,
                .norm1_w_addr = nn.norm1_w,
                .out1_addr = nn.out1,
                .norm2_w_addr = nn.norm2_w,
                .out2_addr = nn.out2,
                .w0 = wc.w[0],
                .w1 = wc.w[1],
                .w2 = wc.w[2],
                .ret0 = wc.ret[0],
                .ret1 = wc.ret[1],
                .ret2 = wc.ret[2],
                .r1_0 = nn.r1.r[0],
                .r1_1 = nn.r1.r[1],
                .r1_2 = nn.r1.r[2],
                .r2_0 = nn.r2.r[0],
                .r2_1 = nn.r2.r[1],
                .r2_2 = nn.r2.r[2],
                .eps = NORM_EPS,
                .dim = DIM,
            };
            try g.addDispatch(self.kernels.wide_write_read_norm, .{ S, 1, 1 }, std.mem.asBytes(&wwrn), b);
        } else {
            const ww = m5_abi.WideWriteArgs{
                .streams_addr = self.dAddr(self.sl.streams),
                .update1_addr = update1_va,
                .update2_addr = update2_va,
                .w0 = wc.w[0],
                .w1 = wc.w[1],
                .w2 = wc.w[2],
                .ret0 = wc.ret[0],
                .ret1 = wc.ret[1],
                .ret2 = wc.ret[2],
                .dim = DIM,
                .mode = 0,
            };
            try g.addDispatch(self.kernels.wide_write, .{ S, 1, 1 }, std.mem.asBytes(&ww), b);
        }
    }

    fn recordForwardGraph(
        self: *const Mistral5Agx,
        g: *agx_replay.AgxReplayGraph,
        S: u32,
        gdp_bank: u2,
        keep_banks: [3]?u2,
        out_bank: ?u2,
        need_sparse: bool,
        num_logits: u32,
        force_full_lm: bool,
    ) !void {
        const pos_va = self.ioAddr(self.io_layout.cur_pos);
        const tok_ids_va = self.ioAddr(self.io_layout.tok_ids);

        // Leading G13X barrier guarantees CPU writes to io_buf / PrefixSnapshot are coherent!
        g.leading_barrier = .g13x;

        // 1. Embedding lookup + 3-stream Wide Residual broadcast
        const emb = m5_abi.EmbedWideArgs{
            .w_addr = self.tok_embeddings,
            .out_bf16 = self.dAddr(self.sl.streams),
            .tok_ids_addr = tok_ids_va,
            .tok_id = 0,
            .dim = DIM,
            .vocab_size = VOCAB,
            .tile_count = NUM_STREAMS,
        };
        try g.addDispatch(self.kernels.embed_wide, .{ S, 1, 1 }, std.mem.asBytes(&emb), .g13x);

        const use_grouped = (S >= 8);
        // Provable tile upper bound: S <= 512 w/ T=16 => <= 800 <= 1024; 513..1024 w/ T=32 => <= 816 <= 1024!
        const moe_tile_t: u32 = if (S > 512) 32 else 16;
        std.debug.assert((S * MOE_TOP_K + MOE_NUM_EXPERTS * (moe_tile_t - 1)) / moe_tile_t <= MAX_MOE_TILES);
        const launch_tiles = @min(MAX_MOE_TILES, @min(S * MOE_TOP_K, (S * MOE_TOP_K + moe_tile_t - 1) / moe_tile_t + MOE_NUM_EXPERTS));
        const dsa_wgs_x: u32 = @max(@as(u32, 1), @min(@as(u32, 256), (self.max_ctx + 7) / 8));

        // When num_logits == S (S=1/2/4 decode & verify!), fuse the final layer's wide_write directly
        // with final readout RMSNorm (eliminates 72 barriered stages total across the 44-layer model!).
        const final_fuse_norm: ?LayerOpenNorm = if (num_logits > 0 and num_logits == S and self.num_layers > 0) .{
            .norm1_w = self.output_norm,
            .out1 = self.dAddr(self.sl.x_norm),
            .r1 = self.readout_read,
        } else null;

        // Opening wide_read_norm for layer 0; layers 1..num_layers-1 receive their opening norm fused
        // into the preceding sublayer's m5_wide_write_read_norm!
        if (self.num_layers > 0) {
            const l0 = self.layerOpenNorm(0);
            const rn0 = m5_abi.WideReadNormArgs{
                .streams_addr = self.dAddr(self.sl.streams),
                .norm1_w_addr = l0.norm1_w,
                .out1_addr = l0.out1,
                .norm2_w_addr = l0.norm2_w,
                .out2_addr = l0.out2,
                .r1_0 = l0.r1.r[0],
                .r1_1 = l0.r1.r[1],
                .r1_2 = l0.r1.r[2],
                .r2_0 = l0.r2.r[0],
                .r2_1 = l0.r2.r[1],
                .r2_2 = l0.r2.r[2],
                .eps = NORM_EPS,
                .dim = DIM,
                .num_streams = NUM_STREAMS,
            };
            try g.addDispatch(self.kernels.wide_read_norm, .{ S, 1, 1 }, std.mem.asBytes(&rn0), .g13x);
        }

        for (0..self.num_layers) |li| {
            const lw = &self.layers[li];
            const d = lw.desc;
            const next_layer_norm: ?LayerOpenNorm = if (li + 1 < self.num_layers)
                self.layerOpenNorm(li + 1)
            else
                final_fuse_norm;

            const interleave_moe = (S <= 4) and (d.kind == .gdp_moe or d.kind == .mqa_moe);

            // --- Mixer Sublayer (GDP or Sparse MQA) ---
            if (d.kind == .gdp_only or d.kind == .gdp_moe) {
                const gi: usize = @intCast(d.gdp_idx);
                const gc = &self.gdp_caches[gdp_bank][gi];
                const gc_k1: ?*const GdpCachePtrs = if (keep_banks[0]) |kb| &self.gdp_caches[kb][gi] else null;
                const gc_k2: ?*const GdpCachePtrs = if (keep_banks[1]) |kb| &self.gdp_caches[kb][gi] else null;
                const gc_k3: ?*const GdpCachePtrs = if (keep_banks[2]) |kb| &self.gdp_caches[kb][gi] else null;
                const gc_out: ?*const GdpCachePtrs = if (out_bank) |ob| &self.gdp_caches[ob][gi] else null;
                const gw = &lw.gdp;
                const moe = &lw.moe;

                // Stage 1: 6 independent GDP projections (+ routed MoE gate_w & down_proj when S <= 4!)
                try self.emitLinear(g, self.dAddr(self.sl.x_norm), gw.wq, self.dAddr(self.sl.q_buf), 0, GDP_Q_DIM, DIM, S, 0, false);
                try self.emitLinear(g, self.dAddr(self.sl.x_norm), gw.wk, self.dAddr(self.sl.k_buf), 0, GDP_K_DIM, DIM, S, 0, false);
                try self.emitLinear(g, self.dAddr(self.sl.x_norm), gw.wv, self.dAddr(self.sl.v_buf), 0, GDP_V_DIM, DIM, S, 0, false);
                try self.emitLinear(g, self.dAddr(self.sl.x_norm), gw.wo_gate, self.dAddr(self.sl.z_buf), 0, GDP_O_DIM, DIM, S, 0, false);
                try self.emitLinear(g, self.dAddr(self.sl.x_norm), gw.w_beta, self.dAddr(self.sl.beta_f32), 0, GDP_BETA_DIM, DIM, S, 2, false);
                try self.emitLinear(g, self.dAddr(self.sl.x_norm), gw.w_decay, self.dAddr(self.sl.decay_f32), 0, GDP_NH, DIM, S, 2, !interleave_moe);
                if (interleave_moe) {
                    try self.emitLinear(g, self.dAddr(self.sl.shortcut), moe.gate_w, self.dAddr(self.sl.dec_moe_logits), 0, MOE_NUM_EXPERTS, DIM, S, 2, false);
                    try self.emitLinear(g, self.dAddr(self.sl.shortcut), moe.down_proj, self.dAddr(self.sl.dec_lat_in), 0, MOE_LATENT, DIM, S, 0, true);
                }

                if (S <= 4) {
                    // Stage 2 (FUSED): moe_router (few-WG FIRST!) + fused Q/K/V conv1d + GDP delta_h3!
                    // Eliminates 32 G13X barriers + all 32x q/k/v conv scratch round-trips!
                    if (interleave_moe) {
                        const rt = m5_abi.MoeRouterArgs{
                            .logits_f32_addr = self.dAddr(self.sl.dec_moe_logits),
                            .bias_f32_addr = moe.router_biases,
                            .idx_out_addr = self.dAddr(self.sl.dec_moe_idx),
                            .w_out_addr = self.dAddr(self.sl.dec_moe_w),
                            .num_experts = MOE_NUM_EXPERTS,
                            .top_k = MOE_TOP_K,
                            .routed_scale = MOE_ROUTED_SCALE,
                        };
                        try g.addDispatch(self.kernels.moe_router, .{ S, 1, 1 }, std.mem.asBytes(&rt), self.bar(false));
                    }
                    const cda = m5_abi.GdpConvDeltaH3Args{
                        .q_addr = self.dAddr(self.sl.q_buf),
                        .k_addr = self.dAddr(self.sl.k_buf),
                        .v_addr = self.dAddr(self.sl.v_buf),
                        .beta_addr = self.dAddr(self.sl.beta_f32),
                        .decay_addr = self.dAddr(self.sl.decay_f32),
                        .neg_exp_a_addr = gw.neg_exp_a_va,
                        .dt_bias_addr = gw.dt_bias_va,
                        .z_addr = self.dAddr(self.sl.z_buf),
                        .o_norm_addr = gw.o_norm,
                        .state_addr = gc.state_va,
                        .out_addr = self.dAddr(self.sl.attn_mid),
                        .q_conv_w_addr = gw.q_conv1d,
                        .k_conv_w_addr = gw.k_conv1d,
                        .v_conv_w_addr = gw.v_conv1d,
                        .conv_state_addr = gc.q_conv_va,
                        .conv_out_addr = if (gc_out) |o| o.q_conv_va else 0,
                        .conv_keep1_addr = if (gc_k1) |k| k.q_conv_va else 0,
                        .conv_keep2_addr = if (gc_k2) |k| k.q_conv_va else 0,
                        .conv_keep3_addr = if (gc_k3) |k| k.q_conv_va else 0,
                        .state_out_addr = if (gc_out) |o| o.state_va else 0,
                        .state_keep1_addr = if (gc_k1) |k| k.state_va else 0,
                        .state_keep2_addr = if (gc_k2) |k| k.state_va else 0,
                        .state_keep3_addr = if (gc_k3) |k| k.state_va else 0,
                        .S = S,
                        .norm_eps = NORM_EPS,
                    };
                    try g.addDispatch(self.kernels.gdp_conv_delta_h3, .{ GDP_NH, 1, 1 }, std.mem.asBytes(&cda), .g13x);

                    // Stage 3: wo + mxfp4_moe_w1 (when gdp_moe)
                    try self.emitLinear(g, self.dAddr(self.sl.attn_mid), gw.wo, self.dAddr(self.sl.attn_out), 0, DIM, GDP_O_DIM, S, 0, !interleave_moe);
                    if (interleave_moe) {
                        const w1a = m5_abi.MoeW1Args{
                            .x_addr = self.dAddr(self.sl.dec_lat_in),
                            .experts_base_va = moe.experts_base_va,
                            .idx_addr = self.dAddr(self.sl.dec_moe_idx),
                            .out_addr = self.dAddr(self.sl.dec_moe_mid),
                            .H = MOE_INTER,
                            .K = MOE_LATENT,
                            .top_k = MOE_TOP_K,
                        };
                        try g.addDispatch(self.kernels.mxfp4_moe_w1, .{ MOE_INTER / 32, MOE_TOP_K, S }, std.mem.asBytes(&w1a), .g13x);
                    }

                    // Stage 4: wide_write_read_norm (S WGs FIRST!) + mxfp4_moe_w2 (when gdp_moe)
                    const mixer_next: ?LayerOpenNorm = if (d.kind == .gdp_moe) .{
                        .norm1_w = lw.ffn_norm,
                        .out1 = self.dAddr(self.sl.x_norm),
                        .r1 = lw.ffn_read,
                    } else next_layer_norm;
                    try self.emitWideWriteMaybeFuse(g, S, self.dAddr(self.sl.attn_out), 0, lw.attn_write, mixer_next, !interleave_moe);
                    if (interleave_moe) {
                        const w2a = m5_abi.MoeW2Args{
                            .mid_addr = self.dAddr(self.sl.dec_moe_mid),
                            .experts_base_va = moe.experts_base_va,
                            .idx_addr = self.dAddr(self.sl.dec_moe_idx),
                            .rw_addr = self.dAddr(self.sl.dec_moe_w),
                            .out_addr = self.dAddr(self.sl.dec_moe_w2_out),
                            .M = MOE_LATENT,
                            .K = MOE_INTER,
                            .top_k = MOE_TOP_K,
                            .out_f32 = 2,
                        };
                        try g.addDispatch(self.kernels.mxfp4_moe_w2, .{ MOE_LATENT / 4, MOE_TOP_K, S }, std.mem.asBytes(&w2a), .g13x);
                    }
                } else {
                    // Prefill (S >= 8): 3 independent causal conv1d + split 48-WG GDP + norm_out + wo + wide_write_read_norm
                    const cq = m5_abi.GdpConvArgs{
                        .x_addr = self.dAddr(self.sl.q_buf),
                        .state_addr = gc.q_conv_va,
                        .w_addr = gw.q_conv1d,
                        .out_addr = self.dAddr(self.sl.q_conv),
                        .C = GDP_Q_DIM,
                        .S = S,
                        .state_out_addr = if (gc_out) |o| o.q_conv_va else 0,
                        .state_keep1_addr = if (gc_k1) |k| k.q_conv_va else 0,
                        .state_keep2_addr = if (gc_k2) |k| k.q_conv_va else 0,
                        .state_keep3_addr = if (gc_k3) |k| k.q_conv_va else 0,
                    };
                    const ck = m5_abi.GdpConvArgs{
                        .x_addr = self.dAddr(self.sl.k_buf),
                        .state_addr = gc.k_conv_va,
                        .w_addr = gw.k_conv1d,
                        .out_addr = self.dAddr(self.sl.k_conv),
                        .C = GDP_K_DIM,
                        .S = S,
                        .state_out_addr = if (gc_out) |o| o.k_conv_va else 0,
                        .state_keep1_addr = if (gc_k1) |k| k.k_conv_va else 0,
                        .state_keep2_addr = if (gc_k2) |k| k.k_conv_va else 0,
                        .state_keep3_addr = if (gc_k3) |k| k.k_conv_va else 0,
                    };
                    const cv = m5_abi.GdpConvArgs{
                        .x_addr = self.dAddr(self.sl.v_buf),
                        .state_addr = gc.v_conv_va,
                        .w_addr = gw.v_conv1d,
                        .out_addr = self.dAddr(self.sl.v_conv),
                        .C = GDP_V_DIM,
                        .S = S,
                        .state_out_addr = if (gc_out) |o| o.v_conv_va else 0,
                        .state_keep1_addr = if (gc_k1) |k| k.v_conv_va else 0,
                        .state_keep2_addr = if (gc_k2) |k| k.v_conv_va else 0,
                        .state_keep3_addr = if (gc_k3) |k| k.v_conv_va else 0,
                    };
                    try g.addDispatch(self.kernels.gdp_conv, .{ (GDP_Q_DIM + 255) / 256, 1, 1 }, std.mem.asBytes(&cq), self.bar(false));
                    try g.addDispatch(self.kernels.gdp_conv, .{ (GDP_K_DIM + 255) / 256, 1, 1 }, std.mem.asBytes(&ck), self.bar(false));
                    try g.addDispatch(self.kernels.gdp_conv, .{ (GDP_V_DIM + 255) / 256, 1, 1 }, std.mem.asBytes(&cv), .g13x);

                    const use_split_gdp = (gc_k1 == null and gc_k2 == null and gc_k3 == null);
                    if (use_split_gdp) {
                        const da = m5_abi.GdpDeltaH3Args{
                            .q_addr = self.dAddr(self.sl.q_conv),
                            .k_addr = self.dAddr(self.sl.k_conv),
                            .v_addr = self.dAddr(self.sl.v_conv),
                            .beta_addr = self.dAddr(self.sl.beta_f32),
                            .decay_addr = self.dAddr(self.sl.decay_f32),
                            .neg_exp_a_addr = gw.neg_exp_a_va,
                            .dt_bias_addr = gw.dt_bias_va,
                            .z_addr = self.dAddr(self.sl.z_buf),
                            .o_norm_addr = gw.o_norm,
                            .state_addr = gc.state_va,
                            .out_addr = self.dAddr(self.sl.gdp_yg),
                            .S = S,
                            .norm_eps = NORM_EPS,
                            .state_out_addr = if (gc_out) |o| o.state_va else 0,
                            .state_keep1_addr = if (gc_k1) |k| k.state_va else 0,
                            .state_keep2_addr = if (gc_k2) |k| k.state_va else 0,
                            .state_keep3_addr = if (gc_k3) |k| k.state_va else 0,
                        };
                        try g.addDispatch(self.kernels.gdp_delta_h3_split, .{ GDP_NH, GDP_SPLIT_Y, 1 }, std.mem.asBytes(&da), .g13x);
                        const no = m5_abi.GdpNormOutArgs{
                            .yg_addr = self.dAddr(self.sl.gdp_yg),
                            .o_norm_addr = gw.o_norm,
                            .out_addr = self.dAddr(self.sl.attn_mid),
                            .S = S,
                            .norm_eps = NORM_EPS,
                        };
                        try g.addDispatch(self.kernels.gdp_norm_out, .{ 3, S, 1 }, std.mem.asBytes(&no), .g13x);
                    } else {
                        const da = m5_abi.GdpDeltaH3Args{
                            .q_addr = self.dAddr(self.sl.q_conv),
                            .k_addr = self.dAddr(self.sl.k_conv),
                            .v_addr = self.dAddr(self.sl.v_conv),
                            .beta_addr = self.dAddr(self.sl.beta_f32),
                            .decay_addr = self.dAddr(self.sl.decay_f32),
                            .neg_exp_a_addr = gw.neg_exp_a_va,
                            .dt_bias_addr = gw.dt_bias_va,
                            .z_addr = self.dAddr(self.sl.z_buf),
                            .o_norm_addr = gw.o_norm,
                            .state_addr = gc.state_va,
                            .out_addr = self.dAddr(self.sl.attn_mid),
                            .S = S,
                            .norm_eps = NORM_EPS,
                            .state_out_addr = if (gc_out) |o| o.state_va else 0,
                            .state_keep1_addr = if (gc_k1) |k| k.state_va else 0,
                            .state_keep2_addr = if (gc_k2) |k| k.state_va else 0,
                            .state_keep3_addr = if (gc_k3) |k| k.state_va else 0,
                        };
                        try g.addDispatch(self.kernels.gdp_delta_h3, .{ GDP_NH, 1, 1 }, std.mem.asBytes(&da), .g13x);
                    }

                    try self.emitLinear(g, self.dAddr(self.sl.attn_mid), gw.wo, self.dAddr(self.sl.attn_out), 0, DIM, GDP_O_DIM, S, 0, true);
                    const mixer_next: ?LayerOpenNorm = if (d.kind == .gdp_moe) .{
                        .norm1_w = lw.ffn_norm,
                        .out1 = self.dAddr(self.sl.x_norm),
                        .r1 = lw.ffn_read,
                    } else next_layer_norm;
                    try self.emitWideWriteMaybeFuse(g, S, self.dAddr(self.sl.attn_out), 0, lw.attn_write, mixer_next, true);
                }
            } else if (d.kind == .mqa_moe) {
                const ai: usize = @intCast(d.mqa_idx);
                const ac = &self.mqa_caches[ai];
                const mw = &lw.mqa;
                const moe = &lw.moe;

                // Stage 1: MQA projections (+ routed MoE gate_w & down_proj when S <= 4!)
                try self.emitLinear(g, self.dAddr(self.sl.x_norm), mw.wq, self.dAddr(self.sl.q_buf), 0, MQA_Q_DIM, DIM, S, 0, false);
                try self.emitLinear(g, self.dAddr(self.sl.x_norm), mw.wk, self.dAddr(self.sl.k_buf), 0, MQA_KV_DIM, DIM, S, 0, false);
                try self.emitLinear(g, self.dAddr(self.sl.x_norm), mw.wv, self.dAddr(self.sl.v_buf), 0, MQA_KV_DIM, DIM, S, 0, false);
                try self.emitLinear(g, self.dAddr(self.sl.x_norm), mw.idx_wk, self.dAddr(self.sl.dsa_k), 0, DSA_HD, DIM, S, 0, !need_sparse and !interleave_moe);

                if (need_sparse) {
                    const qln = m5_abi.LayerNormArgs{
                        .x_addr = self.dAddr(self.sl.x_norm),
                        .w_addr = mw.idx_q_norm_w,
                        .b_addr = mw.idx_q_norm_b,
                        .out_addr = self.dAddr(self.sl.dsa_q_norm),
                        .dim = DIM,
                        .dst_pos0 = 0,
                        .eps = DSA_EPS,
                    };
                    try g.addDispatch(self.kernels.layernorm, .{ S, 1, 1 }, std.mem.asBytes(&qln), self.bar(false));
                    try self.emitLinear(g, self.dAddr(self.sl.x_norm), mw.idx_weights_proj, self.dAddr(self.sl.dsa_w), 0, DSA_NH, DIM, S, 2, !interleave_moe);
                }
                if (interleave_moe) {
                    try self.emitLinear(g, self.dAddr(self.sl.shortcut), moe.gate_w, self.dAddr(self.sl.dec_moe_logits), 0, MOE_NUM_EXPERTS, DIM, S, 2, false);
                    try self.emitLinear(g, self.dAddr(self.sl.shortcut), moe.down_proj, self.dAddr(self.sl.dec_lat_in), 0, MOE_LATENT, DIM, S, 0, true);
                }

                // Stage 2: moe_router (few-WG FIRST!) + kv_store + kln + idx_wq_b (disjoint outputs!)
                if (interleave_moe) {
                    const rt = m5_abi.MoeRouterArgs{
                        .logits_f32_addr = self.dAddr(self.sl.dec_moe_logits),
                        .bias_f32_addr = moe.router_biases,
                        .idx_out_addr = self.dAddr(self.sl.dec_moe_idx),
                        .w_out_addr = self.dAddr(self.sl.dec_moe_w),
                        .num_experts = MOE_NUM_EXPERTS,
                        .top_k = MOE_TOP_K,
                        .routed_scale = MOE_ROUTED_SCALE,
                    };
                    try g.addDispatch(self.kernels.moe_router, .{ S, 1, 1 }, std.mem.asBytes(&rt), self.bar(false));
                }
                const kvs = m5_abi.KvStoreArgs{
                    .k_in_addr = self.dAddr(self.sl.k_buf),
                    .v_in_addr = self.dAddr(self.sl.v_buf),
                    .k_cache_addr = ac.k_va,
                    .v_cache_addr = ac.v_va,
                    .pos_addr = pos_va,
                    .pos0 = 0,
                    .S = S,
                };
                try g.addDispatch(self.kernels.kv_store, .{ S, 1, 1 }, std.mem.asBytes(&kvs), self.bar(false));

                const kln = m5_abi.LayerNormArgs{
                    .x_addr = self.dAddr(self.sl.dsa_k),
                    .w_addr = mw.idx_k_norm_w,
                    .b_addr = mw.idx_k_norm_b,
                    .out_addr = ac.k_idx_va,
                    .pos_addr = pos_va,
                    .dim = DSA_HD,
                    .dst_pos0 = 0,
                    .eps = DSA_EPS,
                };
                try g.addDispatch(self.kernels.layernorm, .{ S, 1, 1 }, std.mem.asBytes(&kln), self.bar(!need_sparse));

                if (need_sparse) {
                    try self.emitLinear(g, self.dAddr(self.sl.dsa_q_norm), mw.idx_wq_b, self.dAddr(self.sl.dsa_q), 0, DSA_Q_DIM, DIM, S, 0, true);
                    try self.emitDsaScoreAndTopk(g, S, ac.k_idx_va, pos_va, dsa_wgs_x);
                }

                if (S <= 4) {
                    // Stage 3: sdpa p0 (32*S WGs FIRST!) + mxfp4_moe_w1
                    var sdpa = m5_abi.SparseMqaSdpaArgs{
                        .q_addr = self.dAddr(self.sl.q_buf),
                        .k_cache_addr = ac.k_va,
                        .v_cache_addr = ac.v_va,
                        .topk_addr = if (need_sparse) self.dAddr(self.sl.dsa_topk) else 0,
                        .out_addr = self.dAddr(self.sl.attn_mid),
                        .pos_addr = pos_va,
                        .split_addr = self.dAddr(self.sl.sdpa_split),
                        .pos0 = 0,
                        .topk = DSA_TOPK,
                        .scale = MQA_SCALE,
                        .num_splits = SDPA_SPLITS,
                        .phase = 0,
                    };
                    // Keep 8 KiB SMEM scalar Split-K SDPA for S<=4 decode (4 WGs/core alongside sibling mxfp4_moe_w1;
                    // 30 KiB CM SDPA causes 1 WG/core SMEM contention and -2 tok/s at 31K-51K decode!).
                    try g.addDispatch(self.kernels.sparse_mqa_sdpa, .{ SDPA_SPLITS, S, 1 }, std.mem.asBytes(&sdpa), self.bar(false));
                    const w1a = m5_abi.MoeW1Args{
                        .x_addr = self.dAddr(self.sl.dec_lat_in),
                        .experts_base_va = moe.experts_base_va,
                        .idx_addr = self.dAddr(self.sl.dec_moe_idx),
                        .out_addr = self.dAddr(self.sl.dec_moe_mid),
                        .H = MOE_INTER,
                        .K = MOE_LATENT,
                        .top_k = MOE_TOP_K,
                    };
                    try g.addDispatch(self.kernels.mxfp4_moe_w1, .{ MOE_INTER / 32, MOE_TOP_K, S }, std.mem.asBytes(&w1a), .g13x);

                    // Stage 4: sdpa p1 (S WGs FIRST!) + mxfp4_moe_w2
                    sdpa.phase = 1;
                    try g.addDispatch(self.kernels.sparse_mqa_sdpa, .{ S, 1, 1 }, std.mem.asBytes(&sdpa), self.bar(false));
                    const w2a = m5_abi.MoeW2Args{
                        .mid_addr = self.dAddr(self.sl.dec_moe_mid),
                        .experts_base_va = moe.experts_base_va,
                        .idx_addr = self.dAddr(self.sl.dec_moe_idx),
                        .rw_addr = self.dAddr(self.sl.dec_moe_w),
                        .out_addr = self.dAddr(self.sl.dec_moe_w2_out),
                        .M = MOE_LATENT,
                        .K = MOE_INTER,
                        .top_k = MOE_TOP_K,
                        .out_f32 = 2,
                    };
                    try g.addDispatch(self.kernels.mxfp4_moe_w2, .{ MOE_LATENT / 4, MOE_TOP_K, S }, std.mem.asBytes(&w2a), .g13x);

                    // Stage 5: moe_combine_norm (S WGs FIRST -> dec_lat_norm!) + wo
                    const comb_n = m5_abi.MoeCombineNormArgs{
                        .moe_out_addr = self.dAddr(self.sl.dec_moe_w2_out),
                        .idx_addr = self.dAddr(self.sl.dec_moe_idx),
                        .rw_addr = self.dAddr(self.sl.dec_moe_w),
                        .norm_w_addr = moe.routed_norm,
                        .out_addr = self.dAddr(self.sl.dec_lat_norm),
                        .M = MOE_LATENT,
                        .top_k = MOE_TOP_K,
                        .eps = NORM_EPS,
                    };
                    try g.addDispatch(self.kernels.moe_combine_norm, .{ S, 1, 1 }, std.mem.asBytes(&comb_n), self.bar(false));
                    try self.emitLinear(g, self.dAddr(self.sl.attn_mid), mw.wo, self.dAddr(self.sl.attn_out), 0, DIM, MQA_Q_DIM, S, 0, true);

                    // Stage 6: wide_write_read_norm (attn_write + ffn_norm FIRST!) + up_proj
                    try self.emitWideWriteMaybeFuse(g, S, self.dAddr(self.sl.attn_out), 0, lw.attn_write, .{
                        .norm1_w = lw.ffn_norm,
                        .out1 = self.dAddr(self.sl.x_norm),
                        .r1 = lw.ffn_read,
                    }, false);
                    try self.emitLinear(g, self.dAddr(self.sl.dec_lat_norm), moe.up_proj, self.dAddr(self.sl.dec_routed_out), 0, DIM, MOE_LATENT, S, 0, true);
                } else {
                    const sdpa = m5_abi.SparseMqaSdpaArgs{
                        .q_addr = self.dAddr(self.sl.q_buf),
                        .k_cache_addr = ac.k_va,
                        .v_cache_addr = ac.v_va,
                        .topk_addr = if (need_sparse) self.dAddr(self.sl.dsa_topk) else 0,
                        .out_addr = self.dAddr(self.sl.attn_mid),
                        .pos_addr = pos_va,
                        .pos0 = 0,
                        .topk = DSA_TOPK,
                        .scale = MQA_SCALE,
                        .num_splits = 1,
                        .phase = 0,
                    };
                    try g.addDispatch(self.kernels.sparse_mqa_sdpa_cm, .{ S, 1, 1 }, std.mem.asBytes(&sdpa), .g13x);
                    try self.emitLinear(g, self.dAddr(self.sl.attn_mid), mw.wo, self.dAddr(self.sl.attn_out), 0, DIM, MQA_Q_DIM, S, 0, true);

                    // Fuse MQA wide_write with MoE ffn_norm -> x_norm (shortcut stays untouched!)
                    try self.emitWideWriteMaybeFuse(g, S, self.dAddr(self.sl.attn_out), 0, lw.attn_write, .{
                        .norm1_w = lw.ffn_norm,
                        .out1 = self.dAddr(self.sl.x_norm),
                        .r1 = lw.ffn_read,
                    }, true);
                }
            }

            // --- FFN / MoE Sublayer ---
            if (d.kind == .dense_ffn_only) {
                const fw = &lw.dense_ffn;
                try self.emitLinear(g, self.dAddr(self.sl.x_norm), fw.w1, self.dAddr(self.sl.ffn_mid), 0, DENSE_FFN_INTER, DIM, S, 1, true);
                try self.emitLinear(g, self.dAddr(self.sl.ffn_mid), fw.w2, self.dAddr(self.sl.sh_out), 0, DIM, DENSE_FFN_INTER, S, 0, true);

                try self.emitWideWriteMaybeFuse(g, S, self.dAddr(self.sl.sh_out), 0, lw.ffn_write, next_layer_norm, true);
            } else if (interleave_moe) {
                const mw = &lw.moe;
                if (d.kind == .gdp_moe) {
                    // Stage 5: moe_combine_norm (S WGs FIRST -> dec_lat_norm!) + sh_w1
                    const comb_n = m5_abi.MoeCombineNormArgs{
                        .moe_out_addr = self.dAddr(self.sl.dec_moe_w2_out),
                        .idx_addr = self.dAddr(self.sl.dec_moe_idx),
                        .rw_addr = self.dAddr(self.sl.dec_moe_w),
                        .norm_w_addr = mw.routed_norm,
                        .out_addr = self.dAddr(self.sl.dec_lat_norm),
                        .M = MOE_LATENT,
                        .top_k = MOE_TOP_K,
                        .eps = NORM_EPS,
                    };
                    try g.addDispatch(self.kernels.moe_combine_norm, .{ S, 1, 1 }, std.mem.asBytes(&comb_n), self.bar(false));
                    try self.emitLinear(g, self.dAddr(self.sl.x_norm), mw.sh_w1, self.dAddr(self.sl.ffn_mid), 0, MOE_SHARED_INTER, DIM, S, 1, true);

                    // Stage 6: up_proj + sh_w2
                    try self.emitLinear(g, self.dAddr(self.sl.dec_lat_norm), mw.up_proj, self.dAddr(self.sl.dec_routed_out), 0, DIM, MOE_LATENT, S, 0, false);
                    try self.emitLinear(g, self.dAddr(self.sl.ffn_mid), mw.sh_w2, self.dAddr(self.sl.sh_out), 0, DIM, MOE_SHARED_INTER, S, 0, true);
                } else {
                    // mqa_moe: moe_combine_norm + up_proj already finished in Stages 5-6!
                    // Stage 7: sh_w1
                    try self.emitLinear(g, self.dAddr(self.sl.x_norm), mw.sh_w1, self.dAddr(self.sl.ffn_mid), 0, MOE_SHARED_INTER, DIM, S, 1, true);

                    // Stage 8: sh_w2
                    try self.emitLinear(g, self.dAddr(self.sl.ffn_mid), mw.sh_w2, self.dAddr(self.sl.sh_out), 0, DIM, MOE_SHARED_INTER, S, 0, true);
                }

                // Final stage: wide_write_read_norm (sh_out + dec_routed_out -> streams + next_layer_norm)
                try self.emitWideWriteMaybeFuse(g, S, self.dAddr(self.sl.sh_out), self.dAddr(self.sl.dec_routed_out), lw.ffn_write, next_layer_norm, true);
            } else if (d.kind == .gdp_moe or d.kind == .mqa_moe) {
                const mw = &lw.moe;

                // x_norm (ffn_norm) was just fused into mixer's wide_write_read_norm; shortcut holds shortcut_moe_pre_norm!
                // 3 completely independent linears (disjoint outputs):
                //   gate_w(shortcut -> moe_logits), down_proj(shortcut -> lat_in), sh_w1(x_norm -> ffn_mid)
                try self.emitLinear(g, self.dAddr(self.sl.shortcut), mw.gate_w, self.dAddr(self.sl.moe_logits), 0, MOE_NUM_EXPERTS, DIM, S, 2, false);
                try self.emitLinear(g, self.dAddr(self.sl.shortcut), mw.down_proj, self.dAddr(self.sl.lat_in), 0, MOE_LATENT, DIM, S, 0, false);
                try self.emitLinear(g, self.dAddr(self.sl.x_norm), mw.sh_w1, self.dAddr(self.sl.ffn_mid), 0, MOE_SHARED_INTER, DIM, S, 1, true);

                // Independent pair: moe_router(moe_logits -> moe_idx/moe_w) & sh_w2(ffn_mid -> sh_out)!
                const rt = m5_abi.MoeRouterArgs{
                    .logits_f32_addr = self.dAddr(self.sl.moe_logits),
                    .bias_f32_addr = mw.router_biases,
                    .idx_out_addr = self.dAddr(self.sl.moe_idx),
                    .w_out_addr = self.dAddr(self.sl.moe_w),
                    .num_experts = MOE_NUM_EXPERTS,
                    .top_k = MOE_TOP_K,
                    .routed_scale = MOE_ROUTED_SCALE,
                };
                try g.addDispatch(self.kernels.moe_router, .{ S, 1, 1 }, std.mem.asBytes(&rt), self.bar(false));
                try self.emitLinear(g, self.dAddr(self.sl.ffn_mid), mw.sh_w2, self.dAddr(self.sl.sh_out), 0, DIM, MOE_SHARED_INTER, S, 0, true);

                if (use_grouped) {
                    const grp = m5_abi.MoeGroupArgs{
                        .idx_addr = self.dAddr(self.sl.moe_idx),
                        .tile_expert_addr = self.dAddr(self.sl.tile_expert),
                        .tile_count_addr = self.dAddr(self.sl.tile_count),
                        .tile_sk_addr = self.dAddr(self.sl.tile_sk),
                        .num_tiles_addr = self.dAddr(self.sl.num_tiles),
                        .total_pairs = S * MOE_TOP_K,
                        .max_tiles = MAX_MOE_TILES,
                        .tile_t = moe_tile_t,
                    };
                    try g.addDispatch(self.kernels.moe_group, .{ 1, 1, 1 }, std.mem.asBytes(&grp), .g13x);

                    const w1g = m5_abi.MoeW1GroupedArgs{
                        .x_addr = self.dAddr(self.sl.lat_in),
                        .experts_base_va = mw.experts_base_va,
                        .tile_expert_addr = self.dAddr(self.sl.tile_expert),
                        .tile_count_addr = self.dAddr(self.sl.tile_count),
                        .tile_sk_addr = self.dAddr(self.sl.tile_sk),
                        .num_tiles_addr = self.dAddr(self.sl.num_tiles),
                        .out_addr = self.dAddr(self.sl.moe_mid),
                        .H = MOE_INTER,
                        .K = MOE_LATENT,
                    };
                    const k_w1g = if (moe_tile_t == 32) self.kernels.mxfp4_moe_w1_grouped_t32 else self.kernels.mxfp4_moe_w1_grouped;
                    try g.addDispatch(k_w1g, .{ (MOE_INTER + 127) / 128, launch_tiles, 1 }, std.mem.asBytes(&w1g), .g13x);

                    const w2g = m5_abi.MoeW2GroupedArgs{
                        .mid_addr = self.dAddr(self.sl.moe_mid),
                        .experts_base_va = mw.experts_base_va,
                        .tile_expert_addr = self.dAddr(self.sl.tile_expert),
                        .tile_count_addr = self.dAddr(self.sl.tile_count),
                        .tile_sk_addr = self.dAddr(self.sl.tile_sk),
                        .num_tiles_addr = self.dAddr(self.sl.num_tiles),
                        .out_addr = self.dAddr(self.sl.moe_w2_out),
                        .M = MOE_LATENT,
                        .K = MOE_INTER,
                    };
                    const k_w2g = if (moe_tile_t == 32) self.kernels.mxfp4_moe_w2_grouped_t32 else self.kernels.mxfp4_moe_w2_grouped;
                    try g.addDispatch(k_w2g, .{ (MOE_LATENT + 127) / 128, launch_tiles, 1 }, std.mem.asBytes(&w2g), .g13x);
                } else {
                    const w1a = m5_abi.MoeW1Args{
                        .x_addr = self.dAddr(self.sl.lat_in),
                        .experts_base_va = mw.experts_base_va,
                        .idx_addr = self.dAddr(self.sl.moe_idx),
                        .out_addr = self.dAddr(self.sl.moe_mid),
                        .H = MOE_INTER,
                        .K = MOE_LATENT,
                        .top_k = MOE_TOP_K,
                    };
                    try g.addDispatch(self.kernels.mxfp4_moe_w1, .{ MOE_INTER / 32, MOE_TOP_K, S }, std.mem.asBytes(&w1a), .g13x);

                    const w2a = m5_abi.MoeW2Args{
                        .mid_addr = self.dAddr(self.sl.moe_mid),
                        .experts_base_va = mw.experts_base_va,
                        .idx_addr = self.dAddr(self.sl.moe_idx),
                        .rw_addr = self.dAddr(self.sl.moe_w),
                        .out_addr = self.dAddr(self.sl.moe_w2_out),
                        .M = MOE_LATENT,
                        .K = MOE_INTER,
                        .top_k = MOE_TOP_K,
                        .out_f32 = 2,
                    };
                    try g.addDispatch(self.kernels.mxfp4_moe_w2, .{ MOE_LATENT / 4, MOE_TOP_K, S }, std.mem.asBytes(&w2a), .g13x);
                }

                // Fused MoE Combine + Routed RMSNorm (-28 prefill barriers & -42 MiB lat_out traffic!) -> up_proj -> Wide Write
                const comb_n = m5_abi.MoeCombineNormArgs{
                    .moe_out_addr = self.dAddr(self.sl.moe_w2_out),
                    .idx_addr = self.dAddr(self.sl.moe_idx),
                    .rw_addr = self.dAddr(self.sl.moe_w),
                    .norm_w_addr = mw.routed_norm,
                    .out_addr = self.dAddr(self.sl.lat_norm),
                    .M = MOE_LATENT,
                    .top_k = MOE_TOP_K,
                    .eps = NORM_EPS,
                };
                try g.addDispatch(self.kernels.moe_combine_norm, .{ S, 1, 1 }, std.mem.asBytes(&comb_n), .g13x);
                try self.emitLinear(g, self.dAddr(self.sl.lat_norm), mw.up_proj, self.dAddr(self.sl.routed_out), 0, DIM, MOE_LATENT, S, 0, true);

                try self.emitWideWriteMaybeFuse(g, S, self.dAddr(self.sl.sh_out), self.dAddr(self.sl.routed_out), lw.ffn_write, next_layer_norm, true);
            }
        }

        if (num_logits == 0) return;

        // Final Wide Residual Readout + FP32 LM Head + 2-Stage Argmax (+ fused cand_compact)
        const n_logits: u32 = num_logits;
        if (final_fuse_norm == null) {
            const base_streams_va = if (n_logits > 1)
                self.dAddr(self.sl.streams)
            else
                self.dAddr(self.sl.streams) + @as(u64, S - 1) * NUM_STREAMS * DIM * 2;
            const rn_out = m5_abi.WideReadNormArgs{
                .streams_addr = base_streams_va,
                .norm1_w_addr = self.output_norm,
                .out1_addr = self.dAddr(self.sl.x_norm),
                .r1_0 = self.readout_read.r[0],
                .r1_1 = self.readout_read.r[1],
                .r1_2 = self.readout_read.r[2],
                .eps = NORM_EPS,
                .dim = DIM,
                .num_streams = NUM_STREAMS,
            };
            try g.addDispatch(self.kernels.wide_read_norm, .{ n_logits, 1, 1 }, std.mem.asBytes(&rn_out), .g13x);
        }

        if (self.usesTwoStageLmHead(n_logits) and !force_full_lm) {
            const ovf_va = self.ioAddr(self.io_layout.lm_overflow);
            const delta_va = self.ioAddr(self.io_layout.cand_delta);
            // Stage 0+1 (FUSED): upward ||x||_2 norm + x_save (1 WG, FIRST!) alongside Block-32 FP8
            // LM head (out_mode=5 skips FP8 on lm_force_full; decode FP8 GEMVs have 0 internal barriers).
            var csf = m5_abi.LmCsFilterArgs{
                .x_addr = self.dAddr(self.sl.x_norm),
                .x_save_addr = self.dAddr(self.sl.lm_x_save),
                .logits_fp8_addr = self.logits_buf.gpu_va,
                .err_coeff_addr = self.lm_err_coeff_va,
                .part_lb_addr = self.dAddr(self.sl.lm_part_lb),
                .max_lb_addr = self.dAddr(self.sl.lm_max_lb),
                .x_norm_addr = self.dAddr(self.sl.lm_x_norm),
                .rescore_cnt_addr = self.dAddr(self.sl.lm_rescore_cnt),
                .rescore_ids_addr = self.dAddr(self.sl.lm_rescore_ids),
                .overflow_addr = ovf_va,
                .delta_addr = delta_va,
                .vocab_size = VOCAB,
                .K = DIM,
                .max_rescore = MAX_RESCORE,
                .phase = 0,
                .num_wgs_x = 256,
                .delta = 0.0,
            };
            try g.addDispatch(self.kernels.lm_cs_filter, .{ 1, n_logits, 1 }, std.mem.asBytes(&csf), self.bar(false));
            try self.emitLinear(g, self.dAddr(self.sl.x_norm), self.lm_fp8_weight, self.logits_buf.gpu_va, ovf_va, VOCAB, DIM, n_logits, 5, true);

            // Stage 2: Cauchy-Schwarz lower/upper-bound filter (phase 2 max-reduce folded into phase 3!)
            csf.phase = 1;
            try g.addDispatch(self.kernels.lm_cs_filter, .{ 256, n_logits, 1 }, std.mem.asBytes(&csf), .g13x);
            csf.phase = 3;
            try g.addDispatch(self.kernels.lm_cs_filter, .{ 256, n_logits, 1 }, std.mem.asBytes(&csf), .g13x);

            // Stage 3: Bit-exact BF16 rescore of ONLY surviving candidates -> out_tok/out_val/cand_ids/cand_vals!
            // Rare lm_overflow != 0 fallback is handled host-side via recoverTwoStageOverflow (eliminates
            // 7 no-op barrier stages + 65,536 empty BF16 GEMV WGs on every S=2 decode round!).
            var rsc = m5_abi.LmBf16RescoreArgs{
                .x_addr = self.dAddr(self.sl.x_norm),
                .w_addr = self.output_weight.addr,
                .rescore_cnt_addr = self.dAddr(self.sl.lm_rescore_cnt),
                .rescore_ids_addr = self.dAddr(self.sl.lm_rescore_ids),
                .rescore_vals_addr = self.dAddr(self.sl.lm_rescore_vals),
                .out_tok_addr = self.ioAddr(self.io_layout.out_tok),
                .out_val_addr = self.ioAddr(self.io_layout.out_val),
                .cand_cnt_addr = self.ioAddr(self.io_layout.cand_cnt),
                .cand_ids_addr = self.ioAddr(self.io_layout.cand_ids),
                .cand_vals_addr = self.ioAddr(self.io_layout.cand_vals),
                .overflow_addr = ovf_va,
                .delta_addr = delta_va,
                .K = DIM,
                .S = n_logits,
                .max_rescore = MAX_RESCORE,
                .max_cands = MAX_CANDS,
                .phase = 0,
                .delta = 0.0,
            };
            try g.addDispatch(self.kernels.lm_bf16_rescore, .{ MAX_RESCORE / 4, n_logits, 1 }, std.mem.asBytes(&rsc), .g13x);
            rsc.phase = 1;
            try g.addDispatch(self.kernels.lm_bf16_rescore, .{ 1, n_logits, 1 }, std.mem.asBytes(&rsc), .g13x);
        } else {
            // Uses m5_bf16_gemv_s4 when n_logits in {2,3,4} (reads 1.5 GiB LM head ONCE for ALL slots!)
            try self.emitLinear(g, self.dAddr(self.sl.x_norm), self.output_weight, self.logits_buf.gpu_va, 0, VOCAB, DIM, n_logits, 2, true);

            for (0..n_logits) |slot| {
                const slot_logits_va = self.logits_buf.gpu_va + @as(u64, slot) * VOCAB * 4;
                const slot_tok_va = self.ioAddr(self.io_layout.out_tok) + @as(u64, slot) * 4;
                const slot_val_va = self.ioAddr(self.io_layout.out_val) + @as(u64, slot) * 4;
                const slot_cnt_va = self.ioAddr(self.io_layout.cand_cnt) + @as(u64, slot) * 4;
                const slot_ids_va = self.ioAddr(self.io_layout.cand_ids) + @as(u64, slot) * MAX_CANDS * 4;
                const slot_vals_va = self.ioAddr(self.io_layout.cand_vals) + @as(u64, slot) * MAX_CANDS * 4;

                var am = m5_abi.ArgmaxF32Args{
                    .logits_f32 = slot_logits_va,
                    .part_val_addr = self.dAddr(self.sl.argmax_part_v),
                    .part_idx_addr = self.dAddr(self.sl.argmax_part_i),
                    .out_tok_addr = slot_tok_va,
                    .out_val_addr = slot_val_va,
                    .cand_cnt_addr = slot_cnt_va,
                    .vocab_size = VOCAB,
                    .phase = 0,
                    .num_wgs_x = 256,
                };
                try g.addDispatch(self.kernels.argmax_f32, .{ 256, 1, 1 }, std.mem.asBytes(&am), .g13x);
                am.phase = 1;
                try g.addDispatch(self.kernels.argmax_f32, .{ 1, 1, 1 }, std.mem.asBytes(&am), .g13x);

                const cc = m5_abi.CandCompactF32Args{
                    .logits_f32 = slot_logits_va,
                    .out_val_addr = slot_val_va,
                    .cand_cnt_addr = slot_cnt_va,
                    .cand_ids_addr = slot_ids_va,
                    .cand_vals_addr = slot_vals_va,
                    .delta_addr = self.ioAddr(self.io_layout.cand_delta),
                    .vocab_size = VOCAB,
                    .max_cands = MAX_CANDS,
                    .delta = 0.0,
                    .num_wgs_x = 256,
                };
                try g.addDispatch(self.kernels.cand_compact_f32, .{ 256, 1, 1 }, std.mem.asBytes(&cc), .g13x);
            }
        }
    }

    /// Record the 1-layer Mistral 5 Native MTP Block (`mtp_linear` + `mtp_layers.0` DSA+ShortcutMoE + optional LM head draft).
    /// Expects `sl.mtp_eh` (`[S, 6144]` BF16) to already be populated by `m5_mtp_mix`!
    fn recordMtpCore(
        self: *const Mistral5Agx,
        g: *agx_replay.AgxReplayGraph,
        mtp: *const MtpWeights,
        S: u32,
        need_sparse: bool,
        compute_draft: bool,
    ) !void {
        return self.recordMtpCoreAt(
            g,
            mtp,
            S,
            self.ioAddr(self.io_layout.mtp_pos),
            need_sparse,
            compute_draft,
            self.ioAddr(self.io_layout.mtp_draft_tok),
            self.ioAddr(self.io_layout.mtp_draft_val),
        );
    }

    fn recordMtpCoreAt(
        self: *const Mistral5Agx,
        g: *agx_replay.AgxReplayGraph,
        mtp: *const MtpWeights,
        S: u32,
        mtp_pos_va: u64,
        need_sparse: bool,
        compute_draft: bool,
        out_tok_va: u64,
        out_val_va: u64,
    ) !void {
        const use_grouped = (S >= 8);
        // Provable tile upper bound: S <= 512 w/ T=16 => <= 800 <= 1024; 513..1024 w/ T=32 => <= 816 <= 1024!
        const moe_tile_t: u32 = if (S > 512) 32 else 16;
        std.debug.assert((S * MOE_TOP_K + MOE_NUM_EXPERTS * (moe_tile_t - 1)) / moe_tile_t <= MAX_MOE_TILES);
        const launch_tiles = @min(MAX_MOE_TILES, @min(S * MOE_TOP_K, (S * MOE_TOP_K + moe_tile_t - 1) / moe_tile_t + MOE_NUM_EXPERTS));
        const dsa_wgs_x: u32 = @max(@as(u32, 1), @min(@as(u32, 256), (self.max_ctx + 7) / 8));

        // 1. mtp_linear: [S, 6144] -> [S, 3072]
        try self.emitLinear(g, self.dAddr(self.sl.mtp_eh), mtp.eh_linear, self.dAddr(self.sl.mtp_x), 0, DIM, DIM * 2, S, 0, true);

        // 2. Dual 1-stream RMSNorm: attention_norm -> x_norm; shortcut_moe_pre_norm -> shortcut ONLY when drafting!
        const rn_pre = m5_abi.WideReadNormArgs{
            .streams_addr = self.dAddr(self.sl.mtp_x),
            .norm1_w_addr = mtp.attn_norm,
            .out1_addr = self.dAddr(self.sl.x_norm),
            .norm2_w_addr = if (compute_draft) mtp.moe.shortcut_norm else 0,
            .out2_addr = if (compute_draft) self.dAddr(self.sl.shortcut) else 0,
            .eps = NORM_EPS,
            .dim = DIM,
            .num_streams = 1,
        };
        try g.addDispatch(self.kernels.wide_read_norm, .{ S, 1, 1 }, std.mem.asBytes(&rn_pre), .g13x);

        // 3. DSA + MQA Attention on mtp_layers.0
        const mw = &mtp.mqa;
        const ac = &mtp.kv_cache;
        const moe = &mtp.moe;
        const interleave_mtp = (S <= 4) and compute_draft;
        const last_off = @as(u64, S - 1) * DIM * 2;
        const last_sc = self.dAddr(self.sl.shortcut) + last_off;
        // Observe-only prefill (compute_draft == false) ONLY needs wk, wv, idx_wk -> kv_store + k_idx layernorm!
        // Skipping wq/dsa_score/topk/sdpa/ffn/moe cuts MTP prefill overhead to <0.2% with 100% exact KV parity!
        if (compute_draft) {
            try self.emitLinear(g, self.dAddr(self.sl.x_norm), mw.wq, self.dAddr(self.sl.q_buf), 0, MQA_Q_DIM, DIM, S, 0, false);
        }
        try self.emitLinear(g, self.dAddr(self.sl.x_norm), mw.wk, self.dAddr(self.sl.k_buf), 0, MQA_KV_DIM, DIM, S, 0, false);
        try self.emitLinear(g, self.dAddr(self.sl.x_norm), mw.wv, self.dAddr(self.sl.v_buf), 0, MQA_KV_DIM, DIM, S, 0, false);
        try self.emitLinear(g, self.dAddr(self.sl.x_norm), mw.idx_wk, self.dAddr(self.sl.dsa_k), 0, DSA_HD, DIM, S, 0, !(compute_draft and need_sparse) and !interleave_mtp);

        if (compute_draft and need_sparse) {
            const qln = m5_abi.LayerNormArgs{
                .x_addr = self.dAddr(self.sl.x_norm),
                .w_addr = mw.idx_q_norm_w,
                .b_addr = mw.idx_q_norm_b,
                .out_addr = self.dAddr(self.sl.dsa_q_norm),
                .dim = DIM,
                .dst_pos0 = 0,
                .eps = DSA_EPS,
            };
            try g.addDispatch(self.kernels.layernorm, .{ S, 1, 1 }, std.mem.asBytes(&qln), self.bar(false));
            try self.emitLinear(g, self.dAddr(self.sl.x_norm), mw.idx_weights_proj, self.dAddr(self.sl.dsa_w), 0, DSA_NH, DIM, S, 2, !interleave_mtp);
        }
        if (interleave_mtp) {
            try self.emitLinear(g, last_sc, moe.gate_w, self.dAddr(self.sl.dec_moe_logits), 0, MOE_NUM_EXPERTS, DIM, 1, 2, false);
            try self.emitLinear(g, last_sc, moe.down_proj, self.dAddr(self.sl.dec_lat_in), 0, MOE_LATENT, DIM, 1, 0, true);
            const rt = m5_abi.MoeRouterArgs{
                .logits_f32_addr = self.dAddr(self.sl.dec_moe_logits),
                .bias_f32_addr = moe.router_biases,
                .idx_out_addr = self.dAddr(self.sl.dec_moe_idx),
                .w_out_addr = self.dAddr(self.sl.dec_moe_w),
                .num_experts = MOE_NUM_EXPERTS,
                .top_k = MOE_TOP_K,
                .routed_scale = MOE_ROUTED_SCALE,
            };
            try g.addDispatch(self.kernels.moe_router, .{ 1, 1, 1 }, std.mem.asBytes(&rt), self.bar(false));
        }

        const kvs = m5_abi.KvStoreArgs{
            .k_in_addr = self.dAddr(self.sl.k_buf),
            .v_in_addr = self.dAddr(self.sl.v_buf),
            .k_cache_addr = ac.k_va,
            .v_cache_addr = ac.v_va,
            .pos_addr = mtp_pos_va,
            .pos0 = 0,
            .S = S,
        };
        try g.addDispatch(self.kernels.kv_store, .{ S, 1, 1 }, std.mem.asBytes(&kvs), self.bar(false));

        const kln = m5_abi.LayerNormArgs{
            .x_addr = self.dAddr(self.sl.dsa_k),
            .w_addr = mw.idx_k_norm_w,
            .b_addr = mw.idx_k_norm_b,
            .out_addr = ac.k_idx_va,
            .pos_addr = mtp_pos_va,
            .dim = DSA_HD,
            .dst_pos0 = 0,
            .eps = DSA_EPS,
        };
        try g.addDispatch(self.kernels.layernorm, .{ S, 1, 1 }, std.mem.asBytes(&kln), self.bar(!(compute_draft and need_sparse)));

        if (!compute_draft) return;

        if (need_sparse) {
            try self.emitLinear(g, self.dAddr(self.sl.dsa_q_norm), mw.idx_wq_b, self.dAddr(self.sl.dsa_q), 0, DSA_Q_DIM, DIM, S, 0, true);
            try self.emitDsaScoreAndTopk(g, S, ac.k_idx_va, mtp_pos_va, dsa_wgs_x);
        }

        if (interleave_mtp) {
            // Interleaved MQA + Routed MoE (width 1 on shortcut[S-1], -5 barriers!)
            var sdpa = m5_abi.SparseMqaSdpaArgs{
                .q_addr = self.dAddr(self.sl.q_buf),
                .k_cache_addr = ac.k_va,
                .v_cache_addr = ac.v_va,
                .topk_addr = if (need_sparse) self.dAddr(self.sl.dsa_topk) else 0,
                .out_addr = self.dAddr(self.sl.attn_mid),
                .pos_addr = mtp_pos_va,
                .split_addr = self.dAddr(self.sl.sdpa_split),
                .pos0 = 0,
                .topk = DSA_TOPK,
                .scale = MQA_SCALE,
                .num_splits = SDPA_SPLITS,
                .phase = 0,
            };
            try g.addDispatch(self.kernels.sparse_mqa_sdpa, .{ SDPA_SPLITS, S, 1 }, std.mem.asBytes(&sdpa), self.bar(false));
            const w1a = m5_abi.MoeW1Args{
                .x_addr = self.dAddr(self.sl.dec_lat_in),
                .experts_base_va = moe.experts_base_va,
                .idx_addr = self.dAddr(self.sl.dec_moe_idx),
                .out_addr = self.dAddr(self.sl.dec_moe_mid),
                .H = MOE_INTER,
                .K = MOE_LATENT,
                .top_k = MOE_TOP_K,
            };
            try g.addDispatch(self.kernels.mxfp4_moe_w1, .{ MOE_INTER / 32, MOE_TOP_K, 1 }, std.mem.asBytes(&w1a), .g13x);

            sdpa.phase = 1;
            try g.addDispatch(self.kernels.sparse_mqa_sdpa, .{ S, 1, 1 }, std.mem.asBytes(&sdpa), self.bar(false));
            const w2a = m5_abi.MoeW2Args{
                .mid_addr = self.dAddr(self.sl.dec_moe_mid),
                .experts_base_va = moe.experts_base_va,
                .idx_addr = self.dAddr(self.sl.dec_moe_idx),
                .rw_addr = self.dAddr(self.sl.dec_moe_w),
                .out_addr = self.dAddr(self.sl.dec_moe_w2_out),
                .M = MOE_LATENT,
                .K = MOE_INTER,
                .top_k = MOE_TOP_K,
                .out_f32 = 2,
            };
            try g.addDispatch(self.kernels.mxfp4_moe_w2, .{ MOE_LATENT / 4, MOE_TOP_K, 1 }, std.mem.asBytes(&w2a), .g13x);

            const comb_n = m5_abi.MoeCombineNormArgs{
                .moe_out_addr = self.dAddr(self.sl.dec_moe_w2_out),
                .idx_addr = self.dAddr(self.sl.dec_moe_idx),
                .rw_addr = self.dAddr(self.sl.dec_moe_w),
                .norm_w_addr = moe.routed_norm,
                .out_addr = self.dAddr(self.sl.dec_lat_norm),
                .M = MOE_LATENT,
                .top_k = MOE_TOP_K,
                .eps = NORM_EPS,
            };
            try g.addDispatch(self.kernels.moe_combine_norm, .{ 1, 1, 1 }, std.mem.asBytes(&comb_n), self.bar(false));
            try self.emitLinear(g, self.dAddr(self.sl.attn_mid), mw.wo, self.dAddr(self.sl.attn_out), 0, DIM, MQA_Q_DIM, S, 0, true);

            const ww_a = m5_abi.WideWriteArgs{
                .streams_addr = self.dAddr(self.sl.mtp_x),
                .update1_addr = self.dAddr(self.sl.attn_out),
                .dim = DIM,
                .mode = 1,
            };
            try g.addDispatch(self.kernels.wide_write, .{ S, 1, 1 }, std.mem.asBytes(&ww_a), self.bar(false));
            try self.emitLinear(g, self.dAddr(self.sl.dec_lat_norm), moe.up_proj, self.dAddr(self.sl.dec_routed_out), 0, DIM, MOE_LATENT, 1, 0, true);

            const rn_ffn = m5_abi.WideReadNormArgs{
                .streams_addr = self.dAddr(self.sl.mtp_x) + last_off,
                .norm1_w_addr = mtp.ffn_norm,
                .out1_addr = self.dAddr(self.sl.x_norm),
                .eps = NORM_EPS,
                .dim = DIM,
                .num_streams = 1,
            };
            try g.addDispatch(self.kernels.wide_read_norm, .{ 1, 1, 1 }, std.mem.asBytes(&rn_ffn), .g13x);

            try self.emitLinear(g, self.dAddr(self.sl.x_norm), moe.sh_w1, self.dAddr(self.sl.ffn_mid), 0, MOE_SHARED_INTER, DIM, 1, 1, true);
            try self.emitLinear(g, self.dAddr(self.sl.ffn_mid), moe.sh_w2, self.dAddr(self.sl.sh_out), 0, DIM, MOE_SHARED_INTER, 1, 0, true);

            const ww_f = m5_abi.WideWriteArgs{
                .streams_addr = self.dAddr(self.sl.mtp_x) + last_off,
                .update1_addr = self.dAddr(self.sl.sh_out),
                .update2_addr = self.dAddr(self.sl.dec_routed_out),
                .dim = DIM,
                .mode = 1,
            };
            try g.addDispatch(self.kernels.wide_write, .{ 1, 1, 1 }, std.mem.asBytes(&ww_f), .g13x);
        } else {
            const sdpa = m5_abi.SparseMqaSdpaArgs{
                .q_addr = self.dAddr(self.sl.q_buf),
                .k_cache_addr = ac.k_va,
                .v_cache_addr = ac.v_va,
                .topk_addr = if (need_sparse) self.dAddr(self.sl.dsa_topk) else 0,
                .out_addr = self.dAddr(self.sl.attn_mid),
                .pos_addr = mtp_pos_va,
                .pos0 = 0,
                .topk = DSA_TOPK,
                .scale = MQA_SCALE,
                .num_splits = 1,
                .phase = 0,
            };
            try g.addDispatch(self.kernels.sparse_mqa_sdpa, .{ S, 1, 1 }, std.mem.asBytes(&sdpa), .g13x);

            try self.emitLinear(g, self.dAddr(self.sl.attn_mid), mw.wo, self.dAddr(self.sl.attn_out), 0, DIM, MQA_Q_DIM, S, 0, true);
            const ww_a = m5_abi.WideWriteArgs{
                .streams_addr = self.dAddr(self.sl.mtp_x),
                .update1_addr = self.dAddr(self.sl.attn_out),
                .dim = DIM,
                .mode = 1,
            };
            try g.addDispatch(self.kernels.wide_write, .{ S, 1, 1 }, std.mem.asBytes(&ww_a), .g13x);

            // 4. Shortcut MoE on mtp_layers.0 (for slot S-1 only when drafting!)
            const rn_ffn = m5_abi.WideReadNormArgs{
                .streams_addr = self.dAddr(self.sl.mtp_x) + last_off,
                .norm1_w_addr = mtp.ffn_norm,
                .out1_addr = self.dAddr(self.sl.x_norm),
                .eps = NORM_EPS,
                .dim = DIM,
                .num_streams = 1,
            };
            try g.addDispatch(self.kernels.wide_read_norm, .{ 1, 1, 1 }, std.mem.asBytes(&rn_ffn), .g13x);

            try self.emitLinear(g, last_sc, moe.gate_w, self.dAddr(self.sl.moe_logits), 0, MOE_NUM_EXPERTS, DIM, 1, 2, false);
            try self.emitLinear(g, last_sc, moe.down_proj, self.dAddr(self.sl.lat_in), 0, MOE_LATENT, DIM, 1, 0, false);
            try self.emitLinear(g, self.dAddr(self.sl.x_norm), moe.sh_w1, self.dAddr(self.sl.ffn_mid), 0, MOE_SHARED_INTER, DIM, 1, 1, true);

            const rt = m5_abi.MoeRouterArgs{
                .logits_f32_addr = self.dAddr(self.sl.moe_logits),
                .bias_f32_addr = moe.router_biases,
                .idx_out_addr = self.dAddr(self.sl.moe_idx),
                .w_out_addr = self.dAddr(self.sl.moe_w),
                .num_experts = MOE_NUM_EXPERTS,
                .top_k = MOE_TOP_K,
                .routed_scale = MOE_ROUTED_SCALE,
            };
            try g.addDispatch(self.kernels.moe_router, .{ 1, 1, 1 }, std.mem.asBytes(&rt), self.bar(false));
            try self.emitLinear(g, self.dAddr(self.sl.ffn_mid), moe.sh_w2, self.dAddr(self.sl.sh_out), 0, DIM, MOE_SHARED_INTER, 1, 0, true);

            const w1a = m5_abi.MoeW1Args{
                .x_addr = self.dAddr(self.sl.lat_in),
                .experts_base_va = moe.experts_base_va,
                .idx_addr = self.dAddr(self.sl.moe_idx),
                .out_addr = self.dAddr(self.sl.moe_mid),
                .H = MOE_INTER,
                .K = MOE_LATENT,
                .top_k = MOE_TOP_K,
            };
            try g.addDispatch(self.kernels.mxfp4_moe_w1, .{ MOE_INTER / 32, MOE_TOP_K, 1 }, std.mem.asBytes(&w1a), .g13x);

            const w2a = m5_abi.MoeW2Args{
                .mid_addr = self.dAddr(self.sl.moe_mid),
                .experts_base_va = moe.experts_base_va,
                .idx_addr = self.dAddr(self.sl.moe_idx),
                .rw_addr = self.dAddr(self.sl.moe_w),
                .out_addr = self.dAddr(self.sl.moe_w2_out),
                .M = MOE_LATENT,
                .K = MOE_INTER,
                .top_k = MOE_TOP_K,
                .out_f32 = 2,
            };
            try g.addDispatch(self.kernels.mxfp4_moe_w2, .{ MOE_LATENT / 4, MOE_TOP_K, 1 }, std.mem.asBytes(&w2a), .g13x);
            const comb_n = m5_abi.MoeCombineNormArgs{
                .moe_out_addr = self.dAddr(self.sl.moe_w2_out),
                .idx_addr = self.dAddr(self.sl.moe_idx),
                .rw_addr = self.dAddr(self.sl.moe_w),
                .norm_w_addr = moe.routed_norm,
                .out_addr = self.dAddr(self.sl.lat_norm),
                .M = MOE_LATENT,
                .top_k = MOE_TOP_K,
                .eps = NORM_EPS,
            };
            try g.addDispatch(self.kernels.moe_combine_norm, .{ 1, 1, 1 }, std.mem.asBytes(&comb_n), .g13x);
            try self.emitLinear(g, self.dAddr(self.sl.lat_norm), moe.up_proj, self.dAddr(self.sl.routed_out), 0, DIM, MOE_LATENT, 1, 0, true);

            const ww_f = m5_abi.WideWriteArgs{
                .streams_addr = self.dAddr(self.sl.mtp_x) + last_off,
                .update1_addr = self.dAddr(self.sl.sh_out),
                .update2_addr = self.dAddr(self.sl.routed_out),
                .dim = DIM,
                .mode = 1,
            };
            try g.addDispatch(self.kernels.wide_write, .{ 1, 1, 1 }, std.mem.asBytes(&ww_f), .g13x);
        }

        // 5. Final mtp_norm + shared LM Head -> dedicated mtp.logits_buf (preserves main logits_buf[0..1]!) + Argmax!
        const rn_out = m5_abi.WideReadNormArgs{
            .streams_addr = self.dAddr(self.sl.mtp_x) + last_off,
            .norm1_w_addr = mtp.final_norm,
            .out1_addr = self.dAddr(self.sl.x_norm),
            .eps = NORM_EPS,
            .dim = DIM,
            .num_streams = 1,
        };
        try g.addDispatch(self.kernels.wide_read_norm, .{ 1, 1, 1 }, std.mem.asBytes(&rn_out), .g13x);
        try self.emitLinear(g, self.dAddr(self.sl.x_norm), mtp.draft_output_weight, mtp.logits_buf.gpu_va, 0, VOCAB, DIM, 1, 2, true);

        var am = m5_abi.ArgmaxF32Args{
            .logits_f32 = mtp.logits_buf.gpu_va,
            .part_val_addr = self.dAddr(self.sl.argmax_part_v),
            .part_idx_addr = self.dAddr(self.sl.argmax_part_i),
            .out_tok_addr = out_tok_va,
            .out_val_addr = out_val_va,
            .cand_cnt_addr = 0,
            .vocab_size = VOCAB,
            .phase = 0,
            .num_wgs_x = 256,
        };
        try g.addDispatch(self.kernels.argmax_f32, .{ 256, 1, 1 }, std.mem.asBytes(&am), .g13x);
        am.phase = 1;
        try g.addDispatch(self.kernels.argmax_f32, .{ 1, 1, 1 }, std.mem.asBytes(&am), .g13x);

        _ = use_grouped;
        _ = launch_tiles;
    }

    fn getOrCompileGraph(self: *Mistral5Agx, gdp_bank: u2, p2: u4, need_sparse: bool, compute_logits: bool, force_full_lm: bool) !*agx_replay.AgxReplayGraph {
        const sp_idx: usize = @intFromBool(need_sparse);
        const lg_idx: usize = if (!compute_logits) 0 else if (force_full_lm) 2 else 1;
        if (self.graphs[gdp_bank][p2][sp_idx][lg_idx] == null) {
            const S: u32 = @as(u32, 1) << p2;
            var g = agx_replay.AgxReplayGraph.init(self.allocator);
            errdefer g.deinit(self.dev);
            try self.recordForwardGraph(&g, S, gdp_bank, .{ null, null, null }, null, need_sparse, if (compute_logits) 1 else 0, force_full_lm);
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
            const mix = m5_abi.MtpMixArgs{
                .emb_w_addr = self.tok_embeddings,
                .tok_ids_addr = self.ioAddr(self.io_layout.tok_ids),
                .h_addr = self.dAddr(self.sl.streams),
                .norm_e_addr = mtp.norm_e,
                .norm_h_addr = mtp.norm_h,
                .out_eh_addr = self.dAddr(self.sl.mtp_eh),
                .r0 = self.readout_read.r[0],
                .r1 = self.readout_read.r[1],
                .r2 = self.readout_read.r[2],
                .eps = NORM_EPS,
                .dim = DIM,
                .vocab_size = VOCAB,
                .num_streams = NUM_STREAMS,
                .flags = @intFromBool(self.mtp_swap_eh),
            };
            try g.addDispatch(self.kernels.mtp_mix, .{ S, 1, 1 }, std.mem.asBytes(&mix), .g13x);
            try self.recordMtpCore(&g, mtp, S, need_sparse, false);
            try g.compile(self.dev, &self.mod, true);
            self.mtp_observe_graphs[p2][sp_idx] = g;
        }
        return &self.mtp_observe_graphs[p2][sp_idx].?;
    }

    fn pow2Idx(S: u32) ?u4 {
        if (S == 0 or S > MAX_BATCH or (S & (S - 1)) != 0) return null;
        return @intCast(@ctz(S));
    }

    fn getOrCompileGraphExact(self: *Mistral5Agx, S: u32, gdp_bank: u2, need_sparse: bool, compute_logits: bool, force_full_lm: bool) !*agx_replay.AgxReplayGraph {
        if (pow2Idx(S)) |p2| {
            return self.getOrCompileGraph(gdp_bank, p2, need_sparse, compute_logits, force_full_lm);
        }
        if (S < 8 or S > MAX_BATCH) return error.InvalidBatchSize;
        const lg_idx: u2 = if (!compute_logits) 0 else if (force_full_lm) 2 else 1;
        const key = ExactGraphKey{ .S = S, .gdp_bank = gdp_bank, .need_sparse = need_sparse, .lg_idx = lg_idx };
        for (&self.exact_graphs) |*slot| {
            if (slot.*) |*e| {
                if (std.meta.eql(e.key, key)) {
                    self.exact_lru_clock +%= 1;
                    e.lru = self.exact_lru_clock;
                    return &e.graph;
                }
            }
        }
        var victim: usize = 0;
        var oldest_lru: u64 = std.math.maxInt(u64);
        for (self.exact_graphs, 0..) |slot, i| {
            if (slot == null) {
                victim = i;
                break;
            }
            if (slot.?.lru < oldest_lru) {
                oldest_lru = slot.?.lru;
                victim = i;
            }
        }
        // Release the completed LRU victim BEFORE compiling the replacement so peak UMA stays strictly <= 4 graphs!
        if (self.exact_graphs[victim]) |*old| {
            if (!self.isDeviceFaulted() and !self.poisoned) old.graph.deinit(self.dev);
            self.exact_graphs[victim] = null;
        }
        var g = agx_replay.AgxReplayGraph.init(self.allocator);
        errdefer g.deinit(self.dev);
        try self.recordForwardGraph(&g, S, gdp_bank, .{ null, null, null }, null, need_sparse, if (compute_logits) 1 else 0, force_full_lm);
        try g.compile(self.dev, &self.mod, true);

        self.exact_lru_clock +%= 1;
        self.exact_graphs[victim] = .{ .key = key, .lru = self.exact_lru_clock, .graph = g };
        return &self.exact_graphs[victim].?.graph;
    }

    fn getOrCompileMtpObserveExact(self: *Mistral5Agx, S_obs: u32, need_sparse: bool, save_tail_slot: ?u32) !*agx_replay.AgxReplayGraph {
        if (save_tail_slot == null) {
            if (pow2Idx(S_obs)) |p2| {
                return self.getOrCompileMtpObserveGraph(p2, need_sparse);
            }
        }
        const mtp = &(self.mtp orelse return error.MtpNotLoaded);
        const key = ExactMtpKey{ .S_obs = S_obs, .need_sparse = need_sparse, .save_tail_slot = save_tail_slot };
        for (&self.exact_mtp_graphs) |*slot| {
            if (slot.*) |*e| {
                if (std.meta.eql(e.key, key)) {
                    self.exact_lru_clock +%= 1;
                    e.lru = self.exact_lru_clock;
                    return &e.graph;
                }
            }
        }
        var victim: usize = 0;
        var oldest_lru: u64 = std.math.maxInt(u64);
        for (self.exact_mtp_graphs, 0..) |slot, i| {
            if (slot == null) {
                victim = i;
                break;
            }
            if (slot.?.lru < oldest_lru) {
                oldest_lru = slot.?.lru;
                victim = i;
            }
        }
        // Release the completed LRU victim BEFORE compiling the replacement so peak UMA stays strictly <= 4 graphs!
        if (self.exact_mtp_graphs[victim]) |*old| {
            if (!self.isDeviceFaulted() and !self.poisoned) old.graph.deinit(self.dev);
            self.exact_mtp_graphs[victim] = null;
        }
        var g = agx_replay.AgxReplayGraph.init(self.allocator);
        errdefer g.deinit(self.dev);
        g.leading_barrier = .g13x;
        const mix = m5_abi.MtpMixArgs{
            .emb_w_addr = self.tok_embeddings,
            .tok_ids_addr = self.ioAddr(self.io_layout.tok_ids),
            .h_addr = self.dAddr(self.sl.streams),
            .norm_e_addr = mtp.norm_e,
            .norm_h_addr = mtp.norm_h,
            .out_eh_addr = self.dAddr(self.sl.mtp_eh),
            .r0 = self.readout_read.r[0],
            .r1 = self.readout_read.r[1],
            .r2 = self.readout_read.r[2],
            .eps = NORM_EPS,
            .dim = DIM,
            .vocab_size = VOCAB,
            .num_streams = NUM_STREAMS,
            .flags = @intFromBool(self.mtp_swap_eh),
        };
        try g.addDispatch(self.kernels.mtp_mix, .{ S_obs, 1, 1 }, std.mem.asBytes(&mix), .g13x);
        try self.recordMtpCore(&g, mtp, S_obs, need_sparse, false);
        if (save_tail_slot) |tail_row| {
            // Save raw hidden state from streams[tail_row] into sl.mtp_h_tail AFTER recordMtpCore completes!
            const tail_mix = m5_abi.MtpMixArgs{
                .emb_w_addr = self.tok_embeddings,
                .tok_ids_addr = self.ioAddr(self.io_layout.tok_ids),
                .h_addr = self.dAddr(self.sl.streams) + @as(u64, tail_row) * NUM_STREAMS * DIM * 2,
                .norm_e_addr = mtp.norm_e,
                .norm_h_addr = mtp.norm_h,
                .out_eh_addr = self.dAddr(self.sl.mtp_eh),
                .h_save_addr = self.dAddr(self.sl.mtp_h_tail),
                .r0 = self.readout_read.r[0],
                .r1 = self.readout_read.r[1],
                .r2 = self.readout_read.r[2],
                .eps = NORM_EPS,
                .dim = DIM,
                .vocab_size = VOCAB,
                .num_streams = NUM_STREAMS,
                .flags = @intFromBool(self.mtp_swap_eh),
            };
            try g.addDispatch(self.kernels.mtp_mix, .{ 1, 1, 1 }, std.mem.asBytes(&tail_mix), .g13x);
        }
        try g.compile(self.dev, &self.mod, true);

        self.exact_lru_clock +%= 1;
        self.exact_mtp_graphs[victim] = .{ .key = key, .lru = self.exact_lru_clock, .graph = g };
        return &self.exact_mtp_graphs[victim].?.graph;
    }

    fn getOrCompileMtpDraftGraph(self: *Mistral5Agx, use_slot1: bool, need_sparse: bool) !*agx_replay.AgxReplayGraph {
        const mtp = &(self.mtp orelse return error.MtpNotLoaded);
        const s_idx: usize = @intFromBool(use_slot1);
        const sp_idx: usize = @intFromBool(need_sparse);
        if (self.mtp_draft_graphs[s_idx][sp_idx] == null) {
            var g = agx_replay.AgxReplayGraph.init(self.allocator);
            errdefer g.deinit(self.dev);
            g.leading_barrier = .g13x;
            const mix = m5_abi.MtpMixArgs{
                .emb_w_addr = self.tok_embeddings,
                .tok_ids_addr = self.ioAddr(self.io_layout.mtp_tok_id),
                .h_addr = self.dAddr(if (use_slot1) self.sl.mtp_h_slot1 else self.sl.mtp_h_tail),
                .norm_e_addr = mtp.norm_e,
                .norm_h_addr = mtp.norm_h,
                .out_eh_addr = self.dAddr(self.sl.mtp_eh),
                .eps = NORM_EPS,
                .dim = DIM,
                .vocab_size = VOCAB,
                .num_streams = 1,
                .flags = @intFromBool(self.mtp_swap_eh),
            };
            try g.addDispatch(self.kernels.mtp_mix, .{ 1, 1, 1 }, std.mem.asBytes(&mix), .g13x);
            try self.recordMtpCore(&g, mtp, 1, need_sparse, true);
            try g.compile(self.dev, &self.mod, true);
            self.mtp_draft_graphs[s_idx][sp_idx] = g;
        }
        return &self.mtp_draft_graphs[s_idx][sp_idx].?;
    }

    fn getOrCompileS2VerifyGraph(self: *Mistral5Agx, bank: u2, need_sparse: bool, force_full_lm: bool) !*agx_replay.AgxReplayGraph {
        const mtp = &(self.mtp orelse return error.MtpNotLoaded);
        const sp_idx: usize = @intFromBool(need_sparse);
        const ff_idx: usize = @intFromBool(force_full_lm);
        if (self.s2_verify_graphs[bank][sp_idx][ff_idx] == null) {
            const k1_bank: u2 = bank +% 1;
            const k2_bank: u2 = bank +% 2;
            var g = agx_replay.AgxReplayGraph.init(self.allocator);
            errdefer g.deinit(self.dev);

            // 1. Main model S=2 verify ([anchor, draft]) with zero-copy 4-bank GDP ping-pong + dual LM head!
            try self.recordForwardGraph(&g, 2, bank, .{ k1_bank, null, null }, k2_bank, need_sparse, 2, force_full_lm);

            // 2. Build MTP inputs for BOTH slots in parallel (disjoint output slices):
            //    - slot 0: (streams[0], tok_ids[1] = draft)   -> mtp_eh[0], saves raw h_pos0 -> mtp_h_tail
            //    - slot 1: (streams[1], out_tok[1] = tok1)    -> mtp_eh[1], saves raw h_pos1 -> mtp_h_slot1
            const mix0 = m5_abi.MtpMixArgs{
                .emb_w_addr = self.tok_embeddings,
                .tok_ids_addr = self.ioAddr(self.io_layout.tok_ids) + 4, // tok_ids[1] = draft
                .h_addr = self.dAddr(self.sl.streams),
                .norm_e_addr = mtp.norm_e,
                .norm_h_addr = mtp.norm_h,
                .out_eh_addr = self.dAddr(self.sl.mtp_eh),
                .h_save_addr = self.dAddr(self.sl.mtp_h_tail),
                .r0 = self.readout_read.r[0],
                .r1 = self.readout_read.r[1],
                .r2 = self.readout_read.r[2],
                .eps = NORM_EPS,
                .dim = DIM,
                .vocab_size = VOCAB,
                .num_streams = NUM_STREAMS,
                .flags = @intFromBool(self.mtp_swap_eh),
            };
            const mix1 = m5_abi.MtpMixArgs{
                .emb_w_addr = self.tok_embeddings,
                .tok_ids_addr = self.ioAddr(self.io_layout.out_tok) + 4, // out_tok[1] = greedy tok1
                .h_addr = self.dAddr(self.sl.streams) + @as(u64, NUM_STREAMS) * DIM * 2,
                .norm_e_addr = mtp.norm_e,
                .norm_h_addr = mtp.norm_h,
                .out_eh_addr = self.dAddr(self.sl.mtp_eh) + @as(u64, DIM) * 4,
                .h_save_addr = self.dAddr(self.sl.mtp_h_slot1),
                .r0 = self.readout_read.r[0],
                .r1 = self.readout_read.r[1],
                .r2 = self.readout_read.r[2],
                .eps = NORM_EPS,
                .dim = DIM,
                .vocab_size = VOCAB,
                .num_streams = NUM_STREAMS,
                .flags = @intFromBool(self.mtp_swap_eh),
            };
            try g.addDispatch(self.kernels.mtp_mix, .{ 1, 1, 1 }, std.mem.asBytes(&mix0), self.bar(false));
            try g.addDispatch(self.kernels.mtp_mix, .{ 1, 1, 1 }, std.mem.asBytes(&mix1), .g13x);

            // 3. Fused MTP S=2 observe(pos0, pos0+1) + draft(slot 1 -> mtp_draft_tok)!
            try self.recordMtpCore(&g, mtp, 2, need_sparse, true);
            try g.compile(self.dev, &self.mod, true);
            self.s2_verify_graphs[bank][sp_idx][ff_idx] = g;
        }
        return &self.s2_verify_graphs[bank][sp_idx][ff_idx].?;
    }

    fn getOrCompileS4VerifyGraph(self: *Mistral5Agx, bank: u2, need_sparse: bool) !*agx_replay.AgxReplayGraph {
        const mtp = &(self.mtp orelse return error.MtpNotLoaded);
        const sp_idx: usize = @intFromBool(need_sparse);
        if (self.s4_verify_graphs[bank][sp_idx] == null) {
            const k1_bank: u2 = bank +% 1;
            const k2_bank: u2 = bank +% 2;
            const k3_bank: u2 = bank +% 3;
            var g = agx_replay.AgxReplayGraph.init(self.allocator);
            errdefer g.deinit(self.dev);

            // 1. Main model S=4 verify ([anchor, d0, d1, d2]) with zero-copy 4-bank GDP + quad LM head!
            try self.recordForwardGraph(&g, 4, bank, .{ k1_bank, k2_bank, k3_bank }, bank, need_sparse, 4, true);

            // 2. Capture ALL 4 raw wide-residual readout hidden states into sl.mtp_h_slots[0..3]!
            const save_h = m5_abi.MtpMixArgs{
                .emb_w_addr = self.tok_embeddings,
                .tok_ids_addr = self.ioAddr(self.io_layout.tok_ids),
                .h_addr = self.dAddr(self.sl.streams),
                .norm_e_addr = mtp.norm_e,
                .norm_h_addr = mtp.norm_h,
                .out_eh_addr = self.dAddr(self.sl.mtp_eh),
                .h_save_addr = self.dAddr(self.sl.mtp_h_slots),
                .r0 = self.readout_read.r[0],
                .r1 = self.readout_read.r[1],
                .r2 = self.readout_read.r[2],
                .eps = NORM_EPS,
                .dim = DIM,
                .vocab_size = VOCAB,
                .num_streams = NUM_STREAMS,
                .flags = @intFromBool(self.mtp_swap_eh),
            };
            try g.addDispatch(self.kernels.mtp_mix, .{ 4, 1, 1 }, std.mem.asBytes(&save_h), .g13x);
            try g.compile(self.dev, &self.mod, true);
            self.s4_verify_graphs[bank][sp_idx] = g;
        }
        return &self.s4_verify_graphs[bank][sp_idx].?;
    }

    fn getOrCompileMtpDraft3Graph(self: *Mistral5Agx, obs_cnt: u32, need_sparse: bool, do_draft: bool) !*agx_replay.AgxReplayGraph {
        const mtp = &(self.mtp orelse return error.MtpNotLoaded);
        const sp_idx: usize = @intFromBool(need_sparse);
        const dd_idx: usize = @intFromBool(do_draft);
        if (self.mtp_draft3_graphs[obs_cnt][sp_idx][dd_idx] == null) {
            var g = agx_replay.AgxReplayGraph.init(self.allocator);
            errdefer g.deinit(self.dev);
            g.leading_barrier = .g13x;

            const pos_arr_va = self.ioAddr(self.io_layout.mtp_pos_arr);
            const draft_toks_va = self.ioAddr(self.io_layout.mtp_draft_toks);
            const draft_vals_va = self.ioAddr(self.io_layout.mtp_draft_vals);

            // 1. Observe obs_cnt (1..3) committed main-model tokens -> exact REAL KV at pos0..pos0+obs_cnt-1!
            if (obs_cnt > 0) {
                const mix_obs = m5_abi.MtpMixArgs{
                    .emb_w_addr = self.tok_embeddings,
                    .tok_ids_addr = self.ioAddr(self.io_layout.mtp_obs_toks),
                    .h_addr = self.dAddr(self.sl.mtp_h_slots),
                    .norm_e_addr = mtp.norm_e,
                    .norm_h_addr = mtp.norm_h,
                    .out_eh_addr = self.dAddr(self.sl.mtp_eh),
                    .eps = NORM_EPS,
                    .dim = DIM,
                    .vocab_size = VOCAB,
                    .num_streams = 1,
                    .flags = @intFromBool(self.mtp_swap_eh),
                };
                try g.addDispatch(self.kernels.mtp_mix, .{ obs_cnt, 1, 1 }, std.mem.asBytes(&mix_obs), .g13x);
                try self.recordMtpCoreAt(&g, mtp, obs_cnt, pos_arr_va, need_sparse, false, draft_toks_va, draft_vals_va);
            }

            // 2. Chained 3-token MTP draft (Draft 0 writes REAL KV; Draft 1 & 2 chain directly on GPU!)
            if (do_draft) {
                // Draft 0: (sl.mtp_h_tail, io.mtp_tok_id = bonus_tok) -> draft_toks[0], h_d0 in sl.mtp_x
                const mix_d0 = m5_abi.MtpMixArgs{
                    .emb_w_addr = self.tok_embeddings,
                    .tok_ids_addr = self.ioAddr(self.io_layout.mtp_tok_id),
                    .h_addr = self.dAddr(self.sl.mtp_h_tail),
                    .norm_e_addr = mtp.norm_e,
                    .norm_h_addr = mtp.norm_h,
                    .out_eh_addr = self.dAddr(self.sl.mtp_eh),
                    .eps = NORM_EPS,
                    .dim = DIM,
                    .vocab_size = VOCAB,
                    .num_streams = 1,
                    .flags = @intFromBool(self.mtp_swap_eh),
                };
                try g.addDispatch(self.kernels.mtp_mix, .{ 1, 1, 1 }, std.mem.asBytes(&mix_d0), .g13x);
                try self.recordMtpCoreAt(&g, mtp, 1, pos_arr_va + 4, need_sparse, true, draft_toks_va, draft_vals_va);

                // Draft 1: (sl.mtp_x = h_d0, draft_toks[0]) -> draft_toks[1], h_d1 in sl.mtp_x
                const mix_d1 = m5_abi.MtpMixArgs{
                    .emb_w_addr = self.tok_embeddings,
                    .tok_ids_addr = draft_toks_va,
                    .h_addr = self.dAddr(self.sl.mtp_x),
                    .norm_e_addr = mtp.norm_e,
                    .norm_h_addr = mtp.norm_h,
                    .out_eh_addr = self.dAddr(self.sl.mtp_eh),
                    .eps = NORM_EPS,
                    .dim = DIM,
                    .vocab_size = VOCAB,
                    .num_streams = 1,
                    .flags = @intFromBool(self.mtp_swap_eh),
                };
                try g.addDispatch(self.kernels.mtp_mix, .{ 1, 1, 1 }, std.mem.asBytes(&mix_d1), .g13x);
                try self.recordMtpCoreAt(&g, mtp, 1, pos_arr_va + 8, need_sparse, true, draft_toks_va + 4, draft_vals_va + 4);

                // Draft 2: (sl.mtp_x = h_d1, draft_toks[1]) -> draft_toks[2]
                const mix_d2 = m5_abi.MtpMixArgs{
                    .emb_w_addr = self.tok_embeddings,
                    .tok_ids_addr = draft_toks_va + 4,
                    .h_addr = self.dAddr(self.sl.mtp_x),
                    .norm_e_addr = mtp.norm_e,
                    .norm_h_addr = mtp.norm_h,
                    .out_eh_addr = self.dAddr(self.sl.mtp_eh),
                    .eps = NORM_EPS,
                    .dim = DIM,
                    .vocab_size = VOCAB,
                    .num_streams = 1,
                    .flags = @intFromBool(self.mtp_swap_eh),
                };
                try g.addDispatch(self.kernels.mtp_mix, .{ 1, 1, 1 }, std.mem.asBytes(&mix_d2), .g13x);
                try self.recordMtpCoreAt(&g, mtp, 1, pos_arr_va + 12, need_sparse, true, draft_toks_va + 8, draft_vals_va + 8);
            }

            try g.compile(self.dev, &self.mod, true);
            self.mtp_draft3_graphs[obs_cnt][sp_idx][dd_idx] = g;
        }
        return &self.mtp_draft3_graphs[obs_cnt][sp_idx][dd_idx].?;
    }

    fn getOrCompileAnePlan(self: *Mistral5Agx, need_sparse: bool) !*AneS1024Plan {
        const S: u32 = MAX_BATCH;
        const HALF_S: u32 = MAX_BATCH / 2;
        const gdp_bank: u2 = 0;
        const pos_va = self.ioAddr(self.io_layout.cur_pos);
        const tok_ids_va = self.ioAddr(self.io_layout.tok_ids);
        const moe_tile_t: u32 = 32;
        const launch_tiles = @min(MAX_MOE_TILES, @min(S * MOE_TOP_K, (S * MOE_TOP_K + moe_tile_t - 1) / moe_tile_t + MOE_NUM_EXPERTS));
        const dsa_wgs_x: u32 = @max(@as(u32, 1), @min(@as(u32, 256), (self.max_ctx + 7) / 8));

        var plan = self.ane_plan;
        if (plan == null) {
            const p = try self.allocator.create(AneS1024Plan);
            p.* = .{};
            errdefer {
                p.deinit(self.dev);
                self.allocator.destroy(p);
            }

            // 1. embed_g: embed_wide + open_norm(0) -> streams + x_norm (+ shortcut if layer 0 is MoE)
            {
                var g = agx_replay.AgxReplayGraph.init(self.allocator);
                errdefer g.deinit(self.dev);
                g.leading_barrier = .g13x;
                const emb = m5_abi.EmbedWideArgs{
                    .w_addr = self.tok_embeddings,
                    .out_bf16 = self.dAddr(self.sl.streams),
                    .tok_ids_addr = tok_ids_va,
                    .tok_id = 0,
                    .dim = DIM,
                    .vocab_size = VOCAB,
                    .tile_count = NUM_STREAMS,
                };
                try g.addDispatch(self.kernels.embed_wide, .{ S, 1, 1 }, std.mem.asBytes(&emb), .g13x);
                const l0 = self.layerOpenNorm(0);
                const rn0 = m5_abi.WideReadNormArgs{
                    .streams_addr = self.dAddr(self.sl.streams),
                    .norm1_w_addr = l0.norm1_w,
                    .out1_addr = l0.out1,
                    .norm2_w_addr = l0.norm2_w,
                    .out2_addr = l0.out2,
                    .r1_0 = l0.r1.r[0],
                    .r1_1 = l0.r1.r[1],
                    .r1_2 = l0.r1.r[2],
                    .r2_0 = l0.r2.r[0],
                    .r2_1 = l0.r2.r[1],
                    .r2_2 = l0.r2.r[2],
                    .eps = NORM_EPS,
                    .dim = DIM,
                    .num_streams = NUM_STREAMS,
                };
                try g.addDispatch(self.kernels.wide_read_norm, .{ S, 1, 1 }, std.mem.asBytes(&rn0), .g13x);
                try g.compile(self.dev, &self.mod, false);
                p.embed_g = g;
            }

            // 2. Per-layer static segments for all 44 layer entries (bank 0 only -> 1/4 plan BOs!)
            for (0..self.num_layers) |li| {
                const lw = &self.layers[li];
                const d = lw.desc;
                const next_norm: ?LayerOpenNorm = if (li + 1 < self.num_layers) self.layerOpenNorm(li + 1) else null;

                if (d.kind == .gdp_only) {
                    const gi: usize = @intCast(d.gdp_idx);
                    const gc = &self.gdp_caches[gdp_bank][gi];
                    const gw = &lw.gdp;

                    // 50/50 split: GPU handles tok 0..511 (wq/wk/wv/wo_gate) + full S=1024 w_beta/w_decay
                    {
                        var g = agx_replay.AgxReplayGraph.init(self.allocator);
                        errdefer g.deinit(self.dev);
                        g.leading_barrier = .g13x;
                        try self.emitLinear(&g, self.dAddr(self.sl.x_norm), gw.wq, self.dAddr(self.sl.q_buf), 0, GDP_Q_DIM, DIM, HALF_S, 0, false);
                        try self.emitLinear(&g, self.dAddr(self.sl.x_norm), gw.wk, self.dAddr(self.sl.k_buf), 0, GDP_K_DIM, DIM, HALF_S, 0, false);
                        try self.emitLinear(&g, self.dAddr(self.sl.x_norm), gw.wv, self.dAddr(self.sl.v_buf), 0, GDP_V_DIM, DIM, HALF_S, 0, false);
                        try self.emitLinear(&g, self.dAddr(self.sl.x_norm), gw.wo_gate, self.dAddr(self.sl.z_buf), 0, GDP_O_DIM, DIM, HALF_S, 0, false);
                        try self.emitLinear(&g, self.dAddr(self.sl.x_norm), gw.w_beta, self.dAddr(self.sl.beta_f32), 0, GDP_BETA_DIM, DIM, S, 2, false);
                        try self.emitLinear(&g, self.dAddr(self.sl.x_norm), gw.w_decay, self.dAddr(self.sl.decay_f32), 0, GDP_NH, DIM, S, 2, true);
                        try g.compile(self.dev, &self.mod, false);
                        p.gdp_proj_lo_g[li] = g;
                    }
                    // Precompiled fallback for tok 512..1023 on ANE fault/quarantine
                    {
                        var g = agx_replay.AgxReplayGraph.init(self.allocator);
                        errdefer g.deinit(self.dev);
                        g.leading_barrier = .g13x;
                        const x_hi = self.dAddr(self.sl.x_norm) + @as(u64, HALF_S) * DIM * 2;
                        const q_hi = self.dAddr(self.sl.q_buf) + @as(u64, HALF_S) * GDP_Q_DIM * 2;
                        const k_hi = self.dAddr(self.sl.k_buf) + @as(u64, HALF_S) * GDP_K_DIM * 2;
                        const v_hi = self.dAddr(self.sl.v_buf) + @as(u64, HALF_S) * GDP_V_DIM * 2;
                        const z_hi = self.dAddr(self.sl.z_buf) + @as(u64, HALF_S) * GDP_O_DIM * 2;
                        try self.emitLinear(&g, x_hi, gw.wq, q_hi, 0, GDP_Q_DIM, DIM, HALF_S, 0, false);
                        try self.emitLinear(&g, x_hi, gw.wk, k_hi, 0, GDP_K_DIM, DIM, HALF_S, 0, false);
                        try self.emitLinear(&g, x_hi, gw.wv, v_hi, 0, GDP_V_DIM, DIM, HALF_S, 0, false);
                        try self.emitLinear(&g, x_hi, gw.wo_gate, z_hi, 0, GDP_O_DIM, DIM, HALF_S, 0, true);
                        try g.compile(self.dev, &self.mod, false);
                        p.fb_gdp_hi_g[li] = g;
                    }
                    // GDP recurrence body + wo + wide_write_read_norm(next_norm)
                    {
                        var g = agx_replay.AgxReplayGraph.init(self.allocator);
                        errdefer g.deinit(self.dev);
                        g.leading_barrier = .g13x;
                        const cq = m5_abi.GdpConvArgs{
                            .x_addr = self.dAddr(self.sl.q_buf),
                            .state_addr = gc.q_conv_va,
                            .w_addr = gw.q_conv1d,
                            .out_addr = self.dAddr(self.sl.q_conv),
                            .C = GDP_Q_DIM,
                            .S = S,
                        };
                        const ck = m5_abi.GdpConvArgs{
                            .x_addr = self.dAddr(self.sl.k_buf),
                            .state_addr = gc.k_conv_va,
                            .w_addr = gw.k_conv1d,
                            .out_addr = self.dAddr(self.sl.k_conv),
                            .C = GDP_K_DIM,
                            .S = S,
                        };
                        const cv = m5_abi.GdpConvArgs{
                            .x_addr = self.dAddr(self.sl.v_buf),
                            .state_addr = gc.v_conv_va,
                            .w_addr = gw.v_conv1d,
                            .out_addr = self.dAddr(self.sl.v_conv),
                            .C = GDP_V_DIM,
                            .S = S,
                        };
                        try g.addDispatch(self.kernels.gdp_conv, .{ (GDP_Q_DIM + 255) / 256, 1, 1 }, std.mem.asBytes(&cq), self.bar(false));
                        try g.addDispatch(self.kernels.gdp_conv, .{ (GDP_K_DIM + 255) / 256, 1, 1 }, std.mem.asBytes(&ck), self.bar(false));
                        try g.addDispatch(self.kernels.gdp_conv, .{ (GDP_V_DIM + 255) / 256, 1, 1 }, std.mem.asBytes(&cv), .g13x);

                        const da = m5_abi.GdpDeltaH3Args{
                            .q_addr = self.dAddr(self.sl.q_conv),
                            .k_addr = self.dAddr(self.sl.k_conv),
                            .v_addr = self.dAddr(self.sl.v_conv),
                            .beta_addr = self.dAddr(self.sl.beta_f32),
                            .decay_addr = self.dAddr(self.sl.decay_f32),
                            .neg_exp_a_addr = gw.neg_exp_a_va,
                            .dt_bias_addr = gw.dt_bias_va,
                            .z_addr = self.dAddr(self.sl.z_buf),
                            .o_norm_addr = gw.o_norm,
                            .state_addr = gc.state_va,
                            .out_addr = self.dAddr(self.sl.gdp_yg),
                            .S = S,
                            .norm_eps = NORM_EPS,
                        };
                        try g.addDispatch(self.kernels.gdp_delta_h3_split, .{ GDP_NH, GDP_SPLIT_Y, 1 }, std.mem.asBytes(&da), .g13x);
                        const no = m5_abi.GdpNormOutArgs{
                            .yg_addr = self.dAddr(self.sl.gdp_yg),
                            .o_norm_addr = gw.o_norm,
                            .out_addr = self.dAddr(self.sl.attn_mid),
                            .S = S,
                            .norm_eps = NORM_EPS,
                        };
                        try g.addDispatch(self.kernels.gdp_norm_out, .{ 3, S, 1 }, std.mem.asBytes(&no), .g13x);
                        try self.emitLinear(&g, self.dAddr(self.sl.attn_mid), gw.wo, self.dAddr(self.sl.attn_out), 0, DIM, GDP_O_DIM, S, 0, true);
                        try self.emitWideWriteMaybeFuse(&g, S, self.dAddr(self.sl.attn_out), 0, lw.attn_write, next_norm, true);
                        try g.compile(self.dev, &self.mod, false);
                        p.gdp_body_g[li] = g;
                    }
                } else if (d.kind == .dense_ffn_only) {
                    const fw = &lw.dense_ffn;
                    var g = agx_replay.AgxReplayGraph.init(self.allocator);
                    errdefer g.deinit(self.dev);
                    g.leading_barrier = .g13x;
                    try self.emitLinear(&g, self.dAddr(self.sl.x_norm), fw.w1, self.dAddr(self.sl.ffn_mid), 0, DENSE_FFN_INTER, DIM, S, 1, true);
                    try self.emitLinear(&g, self.dAddr(self.sl.ffn_mid), fw.w2, self.dAddr(self.sl.sh_out), 0, DIM, DENSE_FFN_INTER, S, 0, true);
                    try self.emitWideWriteMaybeFuse(&g, S, self.dAddr(self.sl.sh_out), 0, lw.ffn_write, next_norm, true);
                    try g.compile(self.dev, &self.mod, false);
                    p.dense_ffn_g[li] = g;
                } else {
                    // gdp_moe or mqa_moe
                    const mi: usize = @intCast(d.moe_idx);
                    const mw = &lw.moe;

                    // moe_w1_g[mi]
                    {
                        var g = agx_replay.AgxReplayGraph.init(self.allocator);
                        errdefer g.deinit(self.dev);
                        g.leading_barrier = .g13x;
                        try self.emitLinear(&g, self.dAddr(self.sl.shortcut), mw.gate_w, self.dAddr(self.sl.moe_logits), 0, MOE_NUM_EXPERTS, DIM, S, 2, false);
                        try self.emitLinear(&g, self.dAddr(self.sl.shortcut), mw.down_proj, self.dAddr(self.sl.lat_in), 0, MOE_LATENT, DIM, S, 0, true);
                        const rt = m5_abi.MoeRouterArgs{
                            .logits_f32_addr = self.dAddr(self.sl.moe_logits),
                            .bias_f32_addr = mw.router_biases,
                            .idx_out_addr = self.dAddr(self.sl.moe_idx),
                            .w_out_addr = self.dAddr(self.sl.moe_w),
                            .num_experts = MOE_NUM_EXPERTS,
                            .top_k = MOE_TOP_K,
                            .routed_scale = MOE_ROUTED_SCALE,
                        };
                        try g.addDispatch(self.kernels.moe_router, .{ S, 1, 1 }, std.mem.asBytes(&rt), .g13x);
                        const grp = m5_abi.MoeGroupArgs{
                            .idx_addr = self.dAddr(self.sl.moe_idx),
                            .tile_expert_addr = self.dAddr(self.sl.tile_expert),
                            .tile_count_addr = self.dAddr(self.sl.tile_count),
                            .tile_sk_addr = self.dAddr(self.sl.tile_sk),
                            .num_tiles_addr = self.dAddr(self.sl.num_tiles),
                            .total_pairs = S * MOE_TOP_K,
                            .max_tiles = MAX_MOE_TILES,
                            .tile_t = moe_tile_t,
                        };
                        try g.addDispatch(self.kernels.moe_group, .{ 1, 1, 1 }, std.mem.asBytes(&grp), .g13x);
                        const w1g = m5_abi.MoeW1GroupedArgs{
                            .x_addr = self.dAddr(self.sl.lat_in),
                            .experts_base_va = mw.experts_base_va,
                            .tile_expert_addr = self.dAddr(self.sl.tile_expert),
                            .tile_count_addr = self.dAddr(self.sl.tile_count),
                            .tile_sk_addr = self.dAddr(self.sl.tile_sk),
                            .num_tiles_addr = self.dAddr(self.sl.num_tiles),
                            .out_addr = self.dAddr(self.sl.moe_mid),
                            .H = MOE_INTER,
                            .K = MOE_LATENT,
                        };
                        try g.addDispatch(self.kernels.mxfp4_moe_w1_grouped_t32, .{ (MOE_INTER + 127) / 128, launch_tiles, 1 }, std.mem.asBytes(&w1g), .g13x);
                        try g.compile(self.dev, &self.mod, false);
                        p.moe_w1_g[mi] = g;
                    }

                    // moe_w2_g[mi]
                    {
                        var g = agx_replay.AgxReplayGraph.init(self.allocator);
                        errdefer g.deinit(self.dev);
                        g.leading_barrier = .g13x;
                        const w2g = m5_abi.MoeW2GroupedArgs{
                            .mid_addr = self.dAddr(self.sl.moe_mid),
                            .experts_base_va = mw.experts_base_va,
                            .tile_expert_addr = self.dAddr(self.sl.tile_expert),
                            .tile_count_addr = self.dAddr(self.sl.tile_count),
                            .tile_sk_addr = self.dAddr(self.sl.tile_sk),
                            .num_tiles_addr = self.dAddr(self.sl.num_tiles),
                            .out_addr = self.dAddr(self.sl.moe_w2_out),
                            .M = MOE_LATENT,
                            .K = MOE_INTER,
                        };
                        try g.addDispatch(self.kernels.mxfp4_moe_w2_grouped_t32, .{ (MOE_LATENT + 127) / 128, launch_tiles, 1 }, std.mem.asBytes(&w2g), .g13x);
                        const comb_n = m5_abi.MoeCombineNormArgs{
                            .moe_out_addr = self.dAddr(self.sl.moe_w2_out),
                            .idx_addr = self.dAddr(self.sl.moe_idx),
                            .rw_addr = self.dAddr(self.sl.moe_w),
                            .norm_w_addr = mw.routed_norm,
                            .out_addr = self.dAddr(self.sl.lat_norm),
                            .M = MOE_LATENT,
                            .top_k = MOE_TOP_K,
                            .eps = NORM_EPS,
                        };
                        try g.addDispatch(self.kernels.moe_combine_norm, .{ S, 1, 1 }, std.mem.asBytes(&comb_n), .g13x);
                        try self.emitLinear(&g, self.dAddr(self.sl.lat_norm), mw.up_proj, self.dAddr(self.sl.routed_out), 0, DIM, MOE_LATENT, S, 0, true);
                        try g.compile(self.dev, &self.mod, false);
                        p.moe_w2_g[mi] = g;
                    }

                    // join_g[mi]: join(sh_out + routed_out -> streams + next_layer_norm)
                    {
                        var g = agx_replay.AgxReplayGraph.init(self.allocator);
                        errdefer g.deinit(self.dev);
                        g.leading_barrier = .g13x;
                        try self.emitWideWriteMaybeFuse(&g, S, self.dAddr(self.sl.sh_out), self.dAddr(self.sl.routed_out), lw.ffn_write, next_norm, true);
                        try g.compile(self.dev, &self.mod, false);
                        p.join_g[mi] = g;
                    }

                    // Precompiled GPU fallback graphs (zero allocation/compile on mid-chunk recovery!)
                    {
                        var g = agx_replay.AgxReplayGraph.init(self.allocator);
                        errdefer g.deinit(self.dev);
                        g.leading_barrier = .g13x;
                        if (d.kind == .gdp_moe) {
                            const gw = &lw.gdp;
                            try self.emitLinear(&g, self.dAddr(self.sl.x_norm), gw.wq, self.dAddr(self.sl.q_buf), 0, GDP_Q_DIM, DIM, S, 0, false);
                            try self.emitLinear(&g, self.dAddr(self.sl.x_norm), gw.wk, self.dAddr(self.sl.k_buf), 0, GDP_K_DIM, DIM, S, 0, false);
                            try self.emitLinear(&g, self.dAddr(self.sl.x_norm), gw.wv, self.dAddr(self.sl.v_buf), 0, GDP_V_DIM, DIM, S, 0, false);
                            try self.emitLinear(&g, self.dAddr(self.sl.x_norm), gw.wo_gate, self.dAddr(self.sl.z_buf), 0, GDP_O_DIM, DIM, S, 0, true);
                        } else {
                            try self.emitLinear(&g, self.dAddr(self.sl.x_norm), lw.mqa.wq, self.dAddr(self.sl.q_buf), 0, MQA_Q_DIM, DIM, S, 0, true);
                        }
                        try g.compile(self.dev, &self.mod, false);
                        p.fb_w1_g[mi] = g;
                    }
                    {
                        var g = agx_replay.AgxReplayGraph.init(self.allocator);
                        errdefer g.deinit(self.dev);
                        g.leading_barrier = .g13x;
                        if (d.kind == .gdp_moe) {
                            try self.emitLinear(&g, self.dAddr(self.sl.attn_mid), lw.gdp.wo, self.dAddr(self.sl.attn_out), 0, DIM, GDP_O_DIM, S, 0, true);
                        } else {
                            try self.emitLinear(&g, self.dAddr(self.sl.attn_mid), lw.mqa.wo, self.dAddr(self.sl.attn_out), 0, DIM, MQA_Q_DIM, S, 0, true);
                        }
                        try self.emitWideWriteMaybeFuse(&g, S, self.dAddr(self.sl.attn_out), 0, lw.attn_write, .{
                            .norm1_w = lw.ffn_norm,
                            .out1 = self.dAddr(self.sl.x_norm),
                            .r1 = lw.ffn_read,
                        }, true);
                        try g.compile(self.dev, &self.mod, false);
                        p.fb_wo_g[mi] = g;
                    }
                    {
                        var g = agx_replay.AgxReplayGraph.init(self.allocator);
                        errdefer g.deinit(self.dev);
                        g.leading_barrier = .g13x;
                        try self.emitLinear(&g, self.dAddr(self.sl.x_norm), mw.sh_w1, self.dAddr(self.sl.ffn_mid), 0, MOE_SHARED_INTER, DIM, S, 1, true);
                        try self.emitLinear(&g, self.dAddr(self.sl.ffn_mid), mw.sh_w2, self.dAddr(self.sl.sh_out), 0, DIM, MOE_SHARED_INTER, S, 0, true);
                        try g.compile(self.dev, &self.mod, false);
                        p.fb_w2_g[mi] = g;
                    }
                }
            }

            self.ane_plan = p;
            plan = p;
        }

        const p = plan.?;
        // 3. Lazily compile mid_g[mi][mid_sp] (WITHOUT wo or wide_write_read_norm — those moved to Window 2!)
        for (0..self.num_layers) |li| {
            const lw = &self.layers[li];
            const d = lw.desc;
            if (d.kind != .gdp_moe and d.kind != .mqa_moe) continue;
            const mi: usize = @intCast(d.moe_idx);
            const mid_sp: usize = if (d.kind == .mqa_moe) @intFromBool(need_sparse) else 0;
            if (p.mid_g[mi][mid_sp] != null) continue;

            var g = agx_replay.AgxReplayGraph.init(self.allocator);
            errdefer g.deinit(self.dev);
            g.leading_barrier = .g13x;

            if (d.kind == .gdp_moe) {
                const gi: usize = @intCast(d.gdp_idx);
                const gc = &self.gdp_caches[gdp_bank][gi];
                const gw = &lw.gdp;

                try self.emitLinear(&g, self.dAddr(self.sl.x_norm), gw.w_beta, self.dAddr(self.sl.beta_f32), 0, GDP_BETA_DIM, DIM, S, 2, false);
                try self.emitLinear(&g, self.dAddr(self.sl.x_norm), gw.w_decay, self.dAddr(self.sl.decay_f32), 0, GDP_NH, DIM, S, 2, false);
                const cq = m5_abi.GdpConvArgs{
                    .x_addr = self.dAddr(self.sl.q_buf),
                    .state_addr = gc.q_conv_va,
                    .w_addr = gw.q_conv1d,
                    .out_addr = self.dAddr(self.sl.q_conv),
                    .C = GDP_Q_DIM,
                    .S = S,
                };
                const ck = m5_abi.GdpConvArgs{
                    .x_addr = self.dAddr(self.sl.k_buf),
                    .state_addr = gc.k_conv_va,
                    .w_addr = gw.k_conv1d,
                    .out_addr = self.dAddr(self.sl.k_conv),
                    .C = GDP_K_DIM,
                    .S = S,
                };
                const cv = m5_abi.GdpConvArgs{
                    .x_addr = self.dAddr(self.sl.v_buf),
                    .state_addr = gc.v_conv_va,
                    .w_addr = gw.v_conv1d,
                    .out_addr = self.dAddr(self.sl.v_conv),
                    .C = GDP_V_DIM,
                    .S = S,
                };
                try g.addDispatch(self.kernels.gdp_conv, .{ (GDP_Q_DIM + 255) / 256, 1, 1 }, std.mem.asBytes(&cq), self.bar(false));
                try g.addDispatch(self.kernels.gdp_conv, .{ (GDP_K_DIM + 255) / 256, 1, 1 }, std.mem.asBytes(&ck), self.bar(false));
                try g.addDispatch(self.kernels.gdp_conv, .{ (GDP_V_DIM + 255) / 256, 1, 1 }, std.mem.asBytes(&cv), .g13x);

                const da = m5_abi.GdpDeltaH3Args{
                    .q_addr = self.dAddr(self.sl.q_conv),
                    .k_addr = self.dAddr(self.sl.k_conv),
                    .v_addr = self.dAddr(self.sl.v_conv),
                    .beta_addr = self.dAddr(self.sl.beta_f32),
                    .decay_addr = self.dAddr(self.sl.decay_f32),
                    .neg_exp_a_addr = gw.neg_exp_a_va,
                    .dt_bias_addr = gw.dt_bias_va,
                    .z_addr = self.dAddr(self.sl.z_buf),
                    .o_norm_addr = gw.o_norm,
                    .state_addr = gc.state_va,
                    .out_addr = self.dAddr(self.sl.gdp_yg),
                    .S = S,
                    .norm_eps = NORM_EPS,
                };
                try g.addDispatch(self.kernels.gdp_delta_h3_split, .{ GDP_NH, GDP_SPLIT_Y, 1 }, std.mem.asBytes(&da), .g13x);
                const no = m5_abi.GdpNormOutArgs{
                    .yg_addr = self.dAddr(self.sl.gdp_yg),
                    .o_norm_addr = gw.o_norm,
                    .out_addr = self.dAddr(self.sl.attn_mid),
                    .S = S,
                    .norm_eps = NORM_EPS,
                };
                try g.addDispatch(self.kernels.gdp_norm_out, .{ 3, S, 1 }, std.mem.asBytes(&no), .g13x);
            } else {
                const ai: usize = @intCast(d.mqa_idx);
                const ac = &self.mqa_caches[ai];
                const mw = &lw.mqa;

                try self.emitLinear(&g, self.dAddr(self.sl.x_norm), mw.wk, self.dAddr(self.sl.k_buf), 0, MQA_KV_DIM, DIM, S, 0, false);
                try self.emitLinear(&g, self.dAddr(self.sl.x_norm), mw.wv, self.dAddr(self.sl.v_buf), 0, MQA_KV_DIM, DIM, S, 0, false);
                try self.emitLinear(&g, self.dAddr(self.sl.x_norm), mw.idx_wk, self.dAddr(self.sl.dsa_k), 0, DSA_HD, DIM, S, 0, !need_sparse);
                if (need_sparse) {
                    const qln = m5_abi.LayerNormArgs{
                        .x_addr = self.dAddr(self.sl.x_norm),
                        .w_addr = mw.idx_q_norm_w,
                        .b_addr = mw.idx_q_norm_b,
                        .out_addr = self.dAddr(self.sl.dsa_q_norm),
                        .dim = DIM,
                        .dst_pos0 = 0,
                        .eps = DSA_EPS,
                    };
                    try g.addDispatch(self.kernels.layernorm, .{ S, 1, 1 }, std.mem.asBytes(&qln), self.bar(false));
                    try self.emitLinear(&g, self.dAddr(self.sl.x_norm), mw.idx_weights_proj, self.dAddr(self.sl.dsa_w), 0, DSA_NH, DIM, S, 2, true);
                }

                const kvs = m5_abi.KvStoreArgs{
                    .k_in_addr = self.dAddr(self.sl.k_buf),
                    .v_in_addr = self.dAddr(self.sl.v_buf),
                    .k_cache_addr = ac.k_va,
                    .v_cache_addr = ac.v_va,
                    .pos_addr = pos_va,
                    .pos0 = 0,
                    .S = S,
                };
                try g.addDispatch(self.kernels.kv_store, .{ S, 1, 1 }, std.mem.asBytes(&kvs), self.bar(false));
                const kln = m5_abi.LayerNormArgs{
                    .x_addr = self.dAddr(self.sl.dsa_k),
                    .w_addr = mw.idx_k_norm_w,
                    .b_addr = mw.idx_k_norm_b,
                    .out_addr = ac.k_idx_va,
                    .pos_addr = pos_va,
                    .dim = DSA_HD,
                    .dst_pos0 = 0,
                    .eps = DSA_EPS,
                };
                try g.addDispatch(self.kernels.layernorm, .{ S, 1, 1 }, std.mem.asBytes(&kln), self.bar(!need_sparse));
                if (need_sparse) {
                    try self.emitLinear(&g, self.dAddr(self.sl.dsa_q_norm), mw.idx_wq_b, self.dAddr(self.sl.dsa_q), 0, DSA_Q_DIM, DIM, S, 0, true);
                    try self.emitDsaScoreAndTopk(&g, S, ac.k_idx_va, pos_va, dsa_wgs_x);
                }

                const sdpa = m5_abi.SparseMqaSdpaArgs{
                    .q_addr = self.dAddr(self.sl.q_buf),
                    .k_cache_addr = ac.k_va,
                    .v_cache_addr = ac.v_va,
                    .topk_addr = if (need_sparse) self.dAddr(self.sl.dsa_topk) else 0,
                    .out_addr = self.dAddr(self.sl.attn_mid),
                    .pos_addr = pos_va,
                    .pos0 = 0,
                    .topk = DSA_TOPK,
                    .scale = MQA_SCALE,
                    .num_splits = 1,
                    .phase = 0,
                };
                try g.addDispatch(self.kernels.sparse_mqa_sdpa_cm, .{ S, 1, 1 }, std.mem.asBytes(&sdpa), .g13x);
            }

            try g.compile(self.dev, &self.mod, false);
            p.mid_g[mi][mid_sp] = g;
        }
        return p;
    }

    fn runAneFbGraph(self: *Mistral5Agx, g: *agx_replay.AgxReplayGraph) !u32 {
        _ = try g.submitAndWait(self.dev, STEP_TIMEOUT_NS);
        return @intCast(g.ops.items.len);
    }

    /// Execute one S=1024 bulk prefill chunk using v20 Dual-ANE Hybrid A+:
    ///   - 12 `gdp_only` layers: 50/50 GPU (tok 0..511) || Dual-ANE (tok 512..1023)
    ///   - 28 MoE layers: Window 1 (GPU MoE W1 || ANE Mixer Projs), Mid (GPU Mixer body || CPU prepack),
    ///     Window 2 (GPU MoE W2 || ANE wo -> NEON wide_write_read_norm -> ANE Shared Expert), Join.
    /// Guarantees zero double-GDP-advance, zero double-stream-update, and zero-alloc mid-chunk fallback.
    fn executeAneS1024Chunk(self: *Mistral5Agx, need_sparse: bool) !u32 {
        const rig = self.ane_rig orelse return error.AneQuarantined;

        // Normalize GDP bank to 0 so we only ever compile/retain ONE bank-0 ANE plan!
        if (self.gdp_bank_idx != 0) {
            const bank = self.gdp_bank_idx;
            const gdp_s_len: usize = @intCast(self.gdp_state_bytes);
            const gdp_c_len: usize = @intCast(self.gdp_conv_bytes);
            capabilities.cpuLoadFence();
            @memcpy(self.gdp_state_banks[0].hostSlice().?[0..gdp_s_len], self.gdp_state_banks[bank].hostSlice().?[0..gdp_s_len]);
            @memcpy(self.gdp_conv_banks[0].hostSlice().?[0..gdp_c_len], self.gdp_conv_banks[bank].hostSlice().?[0..gdp_c_len]);
            capabilities.cpuStoreFence();
            self.gdp_bank_idx = 0;
        }

        const plan = try self.getOrCompileAnePlan(need_sparse);

        rig.setHot(true);
        defer rig.setHot(false);
        defer rig.finishPrepackSharedW1();

        var dispatches: u32 = 0;

        // 1. Opening embed + wide_read_norm(0)
        {
            const to0 = agx_dev.clockMonotonicNs();
            const eg = &plan.embed_g.?;
            _ = try eg.submitAndWait(self.dev, STEP_TIMEOUT_NS);
            dispatches += @intCast(eg.ops.items.len);
            capabilities.cpuLoadFence();
            rig.prof_open_ns += agx_dev.clockMonotonicNs() -| to0;
        }

        const streams_ptr = self.scratchBf16Ptr(self.sl.streams);
        const x_norm_ptr = self.scratchBf16Ptr(self.sl.x_norm);
        const q_ptr = self.scratchBf16Ptr(self.sl.q_buf);
        const k_ptr = self.scratchBf16Ptr(self.sl.k_buf);
        const v_ptr = self.scratchBf16Ptr(self.sl.v_buf);
        const z_ptr = self.scratchBf16Ptr(self.sl.z_buf);
        const attn_mid_ptr = self.scratchBf16Ptr(self.sl.attn_mid);
        const attn_out_ptr = self.scratchBf16Ptr(self.sl.attn_out);
        const sh_out_ptr = self.scratchBf16Ptr(self.sl.sh_out);

        for (0..self.num_layers) |li| {
            const lw = &self.layers[li];
            const d = lw.desc;

            if (d.kind == .gdp_only) {
                // --- (B) 50/50 Token-Split: GPU tok 0..511 (+ w_beta/w_decay) || Dual-ANE tok 512..1023 ---
                const ts0 = agx_dev.clockMonotonicNs();
                const lo_g = &plan.gdp_proj_lo_g[li].?;
                if (!rig.quarantined) {
                    const gm = [4]m5_ane.Fp8HostMat{
                        try fp8Mat(lw.gdp.wq),
                        try fp8Mat(lw.gdp.wk),
                        try fp8Mat(lw.gdp.wv),
                        try fp8Mat(lw.gdp.wo_gate),
                    };
                    const t0 = try lo_g.submitAsync(self.dev);
                    const ta0 = agx_dev.clockMonotonicNs();
                    const ane_res = if (self.ane_inject_fault_stage == .gdp and self.ane_inject_fault_mi != null and self.ane_inject_fault_mi.? == li and rig.chunks_executed == 0)
                        @as(anyerror!m5_ane.WindowStats, error.AneInjectedFault)
                    else
                        rig.runGdpMixerProjsHalf(x_norm_ptr, gm[0], gm[1], gm[2], gm[3], q_ptr, k_ptr, v_ptr, z_ptr, 512);
                    rig.prof_gdp_ane_ns += agx_dev.clockMonotonicNs() -| ta0;

                    _ = try lo_g.wait(self.dev, t0, STEP_TIMEOUT_NS);
                    dispatches += @intCast(lo_g.ops.items.len);

                    if (ane_res) |_| {
                        capabilities.cpuStoreFence();
                    } else |err| {
                        rig.quarantined = true;
                        capabilities.cpuStoreFence();
                        std.debug.print("Mistral5Agx: ANE gdp_only fallback at layer {d} ({s}); quarantining ANE\n", .{ li, @errorName(err) });
                        dispatches += try self.runAneFbGraph(&plan.fb_gdp_hi_g[li].?);
                    }
                } else {
                    _ = try lo_g.submitAndWait(self.dev, STEP_TIMEOUT_NS);
                    dispatches += @intCast(lo_g.ops.items.len);
                    dispatches += try self.runAneFbGraph(&plan.fb_gdp_hi_g[li].?);
                }
                const bg = &plan.gdp_body_g[li].?;
                _ = try bg.submitAndWait(self.dev, STEP_TIMEOUT_NS);
                dispatches += @intCast(bg.ops.items.len);
                capabilities.cpuLoadFence();
                rig.prof_gdp_split_ns += agx_dev.clockMonotonicNs() -| ts0;
                continue;
            }

            if (d.kind == .dense_ffn_only) {
                const tp0 = agx_dev.clockMonotonicNs();
                const fg = &plan.dense_ffn_g[li].?;
                _ = try fg.submitAndWait(self.dev, STEP_TIMEOUT_NS);
                dispatches += @intCast(fg.ops.items.len);
                capabilities.cpuLoadFence();
                rig.prof_post_ns += agx_dev.clockMonotonicNs() -| tp0;
                continue;
            }

            // MoE layer (.gdp_moe or .mqa_moe)
            const mi: usize = @intCast(d.moe_idx);
            const mw = &lw.moe;
            const is_mqa = (d.kind == .mqa_moe);
            const mid_sp: usize = if (is_mqa) @intFromBool(need_sparse) else 0;

            const wo_mat = if (is_mqa) try fp8Mat(lw.mqa.wo) else try fp8Mat(lw.gdp.wo);
            const sh_w1_mat = try fp8Mat(mw.sh_w1);
            const sh_w2_mat = try fp8Mat(mw.sh_w2);

            // --- Window 1: GPU routed MoE W1 || Dual-ANE Mixer Projs ---
            {
                const w1g = &plan.moe_w1_g[mi].?;
                if (!rig.quarantined) {
                    const gdp_mats: ?[4]m5_ane.Fp8HostMat = if (!is_mqa) .{
                        try fp8Mat(lw.gdp.wq),
                        try fp8Mat(lw.gdp.wk),
                        try fp8Mat(lw.gdp.wv),
                        try fp8Mat(lw.gdp.wo_gate),
                    } else null;
                    const mqa_wq_mat: ?m5_ane.Fp8HostMat = if (is_mqa) try fp8Mat(lw.mqa.wq) else null;

                    const t0 = try w1g.submitAsync(self.dev);
                    const ta0 = agx_dev.clockMonotonicNs();
                    const ane_res = if (self.ane_inject_fault_stage == .w1 and self.ane_inject_fault_mi != null and self.ane_inject_fault_mi.? == mi and rig.chunks_executed == 0)
                        @as(anyerror!m5_ane.WindowStats, error.AneInjectedFault)
                    else if (gdp_mats) |gm|
                        rig.runGdpMixerProjs(x_norm_ptr, gm[0], gm[1], gm[2], gm[3], q_ptr, k_ptr, v_ptr, z_ptr)
                    else
                        rig.runMqaQProj(x_norm_ptr, mqa_wq_mat.?, q_ptr);
                    rig.prof_w1_ane_ns += agx_dev.clockMonotonicNs() -| ta0;

                    _ = try w1g.wait(self.dev, t0, STEP_TIMEOUT_NS);
                    rig.prof_w1_total_ns += agx_dev.clockMonotonicNs() -| t0;
                    dispatches += @intCast(w1g.ops.items.len);

                    if (ane_res) |_| {
                        capabilities.cpuStoreFence();
                    } else |err| {
                        rig.quarantined = true;
                        std.debug.print("Mistral5Agx: ANE W1 fallback at layer {d} ({s}); quarantining ANE\n", .{ li, @errorName(err) });
                        dispatches += try self.runAneFbGraph(&plan.fb_w1_g[mi].?);
                    }
                } else {
                    _ = try w1g.submitAndWait(self.dev, STEP_TIMEOUT_NS);
                    dispatches += @intCast(w1g.ops.items.len);
                    dispatches += try self.runAneFbGraph(&plan.fb_w1_g[mi].?);
                }
            }

            // --- Mid: GPU Mixer body (without wo/ffn_norm!) || CPU pre-pack wo + sh_w1 ---
            {
                const mg = &plan.mid_g[mi][mid_sp].?;
                const t0 = try mg.submitAsync(self.dev);
                if (!rig.quarantined) {
                    rig.prepackWindow2DuringMid(sh_w1_mat, wo_mat, is_mqa);
                }
                const wait_res = mg.wait(self.dev, t0, STEP_TIMEOUT_NS);
                rig.finishPrepackSharedW1();
                _ = try wait_res;
                rig.prof_mid_ns += agx_dev.clockMonotonicNs() -| t0;
                dispatches += @intCast(mg.ops.items.len);
                capabilities.cpuLoadFence();
            }

            // --- Window 2 (G_wo): GPU routed MoE W2 + combine + up_proj || ANE wo -> NEON wide_write_read_norm -> ANE Shared Expert ---
            {
                const w2g = &plan.moe_w2_g[mi].?;
                if (!rig.quarantined) {
                    const t0 = try w2g.submitAsync(self.dev);
                    const ta0 = agx_dev.clockMonotonicNs();
                    const wo_res = if (self.ane_inject_fault_stage == .wo and self.ane_inject_fault_mi != null and self.ane_inject_fault_mi.? == mi and rig.chunks_executed == 0)
                        @as(anyerror!m5_ane.WindowStats, error.AneInjectedFault)
                    else
                        rig.runWo(attn_mid_ptr, wo_mat, is_mqa, attn_out_ptr);
                    var sh_res: anyerror!m5_ane.WindowStats = error.AneQuarantined;
                    if (wo_res) |_| {
                        rig.runWideWriteReadNorm(
                            streams_ptr,
                            attn_out_ptr,
                            lw.ffn_norm_host.?,
                            x_norm_ptr,
                            lw.attn_write.w,
                            lw.attn_write.ret,
                            lw.ffn_read.r,
                            NORM_EPS,
                        );
                        sh_res = if (self.ane_inject_fault_stage == .sh and self.ane_inject_fault_mi != null and self.ane_inject_fault_mi.? == mi and rig.chunks_executed == 0)
                            @as(anyerror!m5_ane.WindowStats, error.AneInjectedFault)
                        else
                            rig.runSharedExpert(x_norm_ptr, sh_w1_mat, sh_w2_mat, sh_out_ptr);
                    } else |_| {}
                    rig.prof_w2_ane_ns += agx_dev.clockMonotonicNs() -| ta0;

                    // ALWAYS wait in-flight GPU submit before handling ANE result or fallback!
                    _ = try w2g.wait(self.dev, t0, STEP_TIMEOUT_NS);
                    rig.prof_w2_total_ns += agx_dev.clockMonotonicNs() -| t0;
                    dispatches += @intCast(w2g.ops.items.len);

                    if (wo_res) |_| {
                        if (sh_res) |_| {
                            capabilities.cpuStoreFence();
                        } else |err| {
                            // streams & x_norm were already updated ONCE by NEON; flush and replay ONLY sh_w1+sh_w2!
                            rig.quarantined = true;
                            capabilities.cpuStoreFence();
                            std.debug.print("Mistral5Agx: ANE W2 shared-expert fallback at layer {d} ({s}); quarantining ANE\n", .{ li, @errorName(err) });
                            dispatches += try self.runAneFbGraph(&plan.fb_w2_g[mi].?);
                        }
                    } else |err| {
                        // runWo never touched streams; replay BOTH wo+wide_write_read_norm and sh_w1+sh_w2!
                        rig.quarantined = true;
                        capabilities.cpuStoreFence();
                        std.debug.print("Mistral5Agx: ANE W2 wo fallback at layer {d} ({s}); quarantining ANE\n", .{ li, @errorName(err) });
                        dispatches += try self.runAneFbGraph(&plan.fb_wo_g[mi].?);
                        dispatches += try self.runAneFbGraph(&plan.fb_w2_g[mi].?);
                    }
                } else {
                    _ = try w2g.submitAndWait(self.dev, STEP_TIMEOUT_NS);
                    dispatches += @intCast(w2g.ops.items.len);
                    dispatches += try self.runAneFbGraph(&plan.fb_wo_g[mi].?);
                    dispatches += try self.runAneFbGraph(&plan.fb_w2_g[mi].?);
                }
            }

            // --- Join: GPU wide_write_read_norm(sh_out + routed_out -> streams + next_layer_norm) ---
            {
                const tp0 = agx_dev.clockMonotonicNs();
                const jg = &plan.join_g[mi].?;
                _ = try jg.submitAndWait(self.dev, STEP_TIMEOUT_NS);
                dispatches += @intCast(jg.ops.items.len);
                capabilities.cpuLoadFence();
                rig.prof_post_ns += agx_dev.clockMonotonicNs() -| tp0;
            }
        }

        rig.chunks_executed += 1;
        return dispatches;
    }

    /// Execute one batch (`S in {1,2,4}` or exact `S in [8..1024]`) in ONE single AGX submit!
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
                    if (cfg.min_p > 0.0 and cfg.min_p < 1.0 and cfg.top_p >= 1.0) {
                        d = @min(d, -@log(cfg.min_p) * cfg.temperature + 0.5);
                    }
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
        if (compute_logits) {
            self.ioPtr([4]u32, self.io_layout.out_tok)[0] = 0xffffffff;
        }
        capabilities.cpuStoreFence();

        errdefer self.poisoned = true;

        if (S == MAX_BATCH and !compute_logits and self.isAnePrefillActive()) {
            _ = try self.executeAneS1024Chunk(need_sparse);
        } else {
            const g = try self.getOrCompileGraphExact(S, self.gdp_bank_idx, need_sparse, compute_logits, force_full);
            _ = try g.submitAndWait(self.dev, STEP_TIMEOUT_NS);
        }
        capabilities.cpuLoadFence();

        self.pos += S;
        self.total_tokens += S;
        self.valid_logit_slots = if (compute_logits) 1 else 0;
        self.lm_last_width = if (compute_logits) 1 else 0;
        const ovf_out = self.ioPtr(u32, self.io_layout.lm_overflow).*;
        if (run_2stage) {
            if (!self.force_2stage_overflow) {
                self.lm_2stage_calls += 1;
                if (ovf_out != 0) self.lm_2stage_fallbacks += 1;
            }
            if (ovf_out != 0) {
                try self.recoverTwoStageOverflow(1, pos0, false);
            } else {
                self.lm_full_logits_valid = .{ false, false, false, false };
            }
        } else {
            self.lm_full_logits_valid = .{ compute_logits, false, false, false };
        }

        var tok: u32 = 0;
        if (compute_logits) {
            tok = self.ioPtr([4]u32, self.io_layout.out_tok)[0];
            if (tok >= VOCAB) return error.InvalidModelOutput;
            if (want_sample and rng != null) {
                const dist = try self.buildDistForSlot(0, samp_cfg.?, seen_counts);
                if (dist.len > 0) tok = dist.sample(rng.?);
            }
        }

        return .{
            .token_id = tok,
            .elapsed_ns = agx_dev.clockMonotonicNs() -| t0,
            .pos_after = self.pos,
        };
    }

    /// Execute any batch `1 <= tokens.len <= MAX_BATCH` using exact-`S` graphs for `S >= 8`
    /// (and cached pow2 graphs for `1..4`), splitting strictly at `DSA_TOPK` (`pos == 2048`) if crossed!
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
        for (tokens) |t| {
            if (t >= VOCAB) return error.TokenOutOfRange;
        }
        self.mtp_ready = false;
        self.mtp_expect_tok = null;

        const t0 = agx_dev.clockMonotonicNs();
        var off: usize = 0;
        var last_res: StepTiming = .{ .token_id = 0, .elapsed_ns = 0, .pos_after = self.pos };

        while (off < tokens.len) {
            var seg_rem = tokens.len - off;
            // Never mix dense (<2048) and sparse (>=2048) positions in a single dense graph
            if (self.pos < DSA_TOPK and self.pos + seg_rem > DSA_TOPK) {
                seg_rem = DSA_TOPK - self.pos;
            }
            const max_take = @min(@as(usize, MAX_BATCH), seg_rem);
            const take: usize = if (max_take >= 8) max_take else blk_p2: {
                var p2: u4 = 0;
                while (p2 < 2 and (@as(usize, 1) << (p2 + 1)) <= max_take) : (p2 += 1) {}
                break :blk_p2 @as(usize, 1) << p2;
            };
            const is_last = (off + take == tokens.len);

            last_res = try self.forwardSingle(
                tokens[off .. off + take],
                compute_logits and is_last,
                if (is_last) samp_cfg else null,
                if (is_last) rng else null,
                seen_counts,
            );
            off += take;
        }

        last_res.elapsed_ns = agx_dev.clockMonotonicNs() -| t0;
        return last_res;
    }

    pub fn prefillTokens(
        self: *Mistral5Agx,
        tokens: []const u32,
        samp_cfg: ?sampler.SampleConfig,
        rng: ?*std.Random.Xoshiro256,
        seen_counts: ?*const std.AutoHashMapUnmanaged(u32, u32),
    ) !StepTiming {
        return self.forwardBatch(tokens, true, samp_cfg, rng, seen_counts);
    }

    pub fn decodeOne(
        self: *Mistral5Agx,
        token: u32,
        samp_cfg: ?sampler.SampleConfig,
        rng: ?*std.Random.Xoshiro256,
        seen_counts: ?*const std.AutoHashMapUnmanaged(u32, u32),
    ) !StepTiming {
        const one = [_]u32{token};
        return self.forwardBatch(&one, true, samp_cfg, rng, seen_counts);
    }

    fn saveLastStreamToTailH(self: *Mistral5Agx) !void {
        const mtp = &(self.mtp orelse return error.MtpNotLoaded);
        if (self.save_tail_graph == null) {
            var g = agx_replay.AgxReplayGraph.init(self.allocator);
            errdefer g.deinit(self.dev);
            g.leading_barrier = .g13x;
            const mix = m5_abi.MtpMixArgs{
                .emb_w_addr = self.tok_embeddings,
                .tok_ids_addr = self.ioAddr(self.io_layout.tok_ids),
                .h_addr = self.dAddr(self.sl.streams),
                .norm_e_addr = mtp.norm_e,
                .norm_h_addr = mtp.norm_h,
                .out_eh_addr = self.dAddr(self.sl.mtp_eh),
                .h_save_addr = self.dAddr(self.sl.mtp_h_tail),
                .r0 = self.readout_read.r[0],
                .r1 = self.readout_read.r[1],
                .r2 = self.readout_read.r[2],
                .eps = NORM_EPS,
                .dim = DIM,
                .vocab_size = VOCAB,
                .num_streams = NUM_STREAMS,
                .flags = @intFromBool(self.mtp_swap_eh),
            };
            try g.addDispatch(self.kernels.mtp_mix, .{ 1, 1, 1 }, std.mem.asBytes(&mix), .g13x);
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
            const mix = m5_abi.MtpMixArgs{
                .emb_w_addr = self.tok_embeddings,
                .tok_ids_addr = self.ioAddr(self.io_layout.mtp_tok_id),
                .h_addr = self.dAddr(self.sl.mtp_h_tail),
                .norm_e_addr = mtp.norm_e,
                .norm_h_addr = mtp.norm_h,
                .out_eh_addr = self.dAddr(self.sl.mtp_eh),
                .eps = NORM_EPS,
                .dim = DIM,
                .vocab_size = VOCAB,
                .num_streams = 1,
                .flags = @intFromBool(self.mtp_swap_eh),
            };
            try g.addDispatch(self.kernels.mtp_mix, .{ 1, 1, 1 }, std.mem.asBytes(&mix), .g13x);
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

    /// Prefill `tokens` while keeping `mtp_layers.0` KV cache 100% aligned (<0.2% overhead!).
    /// Leaves `self.mtp_ready = true`, `self.mtp_pos = self.pos - 1`, and `sl.mtp_h_tail = h_{pos-1}`.
    pub fn prefillForMtp(self: *Mistral5Agx, tokens: []const u32) !MtpPrefillResult {
        return self.prefillForMtpChunk(tokens, true, null);
    }

    /// Chunked MTP prefill: when `compute_logits == false` and `next_tok_hint != null` (the first
    /// token of the NEXT chunk), processes ALL `tokens` (e.g. a full `S=256` batch!) without splitting
    /// off an `S=1` tail token! Final chunk (`next_tok_hint == null`) closes `mtp_ready = true`.
    pub fn prefillForMtpChunk(
        self: *Mistral5Agx,
        tokens: []const u32,
        compute_logits: bool,
        next_tok_hint: ?u32,
    ) !MtpPrefillResult {
        if (self.isDeviceFaulted()) return error.DeviceFaulted;
        if (self.poisoned) return error.ModelPoisoned;
        if (self.mtp == null) return error.MtpNotLoaded;
        if (self.mtp_pending_mode != .none) return error.MtpVerifyPending;
        if (tokens.len == 0) return error.InvalidBatchSize;
        if (self.pos + tokens.len > self.max_ctx) return error.ContextOverflow;
        for (tokens) |t| {
            if (t >= VOCAB) return error.TokenOutOfRange;
        }
        if (next_tok_hint) |nt| {
            if (nt >= VOCAB) return error.TokenOutOfRange;
        }

        // Handle boundary from previous chunk or restored snapshot:
        if (self.pos > 0) {
            if (self.mtp_ready and self.mtp_pos + 1 == self.pos) {
                try self.observeMtpTailToken(tokens[0]);
            } else if (!self.mtp_ready and self.mtp_pos == self.pos and self.mtp_expect_tok == tokens[0]) {
                // Previous intermediate chunk already observed (h_{pos-1}, tokens[0]) via next_tok_hint!
            } else {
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

        // Exact-S prefill with fused closed-chunk MTP tail-save:
        // - Intermediate / full_observe segments >= 8 run in ONE exact-S main + exact-S MTP observe sweep.
        // - Terminal closed (!compute_logits, !full_observe) segments >= 9 run in ONE exact-S main sweep
        //   followed by ONE exact-(S-1) MTP observe sweep with fused tail-save from streams[S-1] -> mtp_h_tail!
        // - Compute-logits or final <= 8 remainder falls cleanly through to the S=1 logits + saveLastStreamToTailH path.
        const full_observe = (!compute_logits and next_tok_hint != null);
        var off: usize = 0;
        if (full_observe) {
            while (off < tokens.len) {
                var seg_rem = tokens.len - off;
                if (self.pos < DSA_TOPK and self.pos + seg_rem > DSA_TOPK) {
                    seg_rem = DSA_TOPK - self.pos;
                }
                const max_take = @min(@as(usize, MAX_BATCH), seg_rem);
                const take: usize = if (max_take >= 8) max_take else blk_p2: {
                    var p2: u4 = 0;
                    while (p2 < 2 and (@as(usize, 1) << (p2 + 1)) <= max_take) : (p2 += 1) {}
                    break :blk_p2 @as(usize, 1) << p2;
                };

                const pos0 = self.pos;
                const need_sparse = (pos0 + take > DSA_TOPK);
                const tok_dst = self.ioPtr([MAX_BATCH]u32, self.io_layout.tok_ids);
                for (tokens[off .. off + take], 0..) |t, i| tok_dst[i] = t;
                self.ioPtr(u32, self.io_layout.cur_pos).* = pos0;
                self.ioPtr(f32, self.io_layout.cand_delta).* = 0.0;
                capabilities.cpuStoreFence();

                if (take == MAX_BATCH and self.isAnePrefillActive()) {
                    total_dispatches += try self.executeAneS1024Chunk(need_sparse);
                } else {
                    const g = try self.getOrCompileGraphExact(@intCast(take), self.gdp_bank_idx, need_sparse, false, false);
                    _ = try g.submitAndWait(self.dev, STEP_TIMEOUT_NS);
                    total_dispatches += @intCast(g.ops.items.len);
                }
                self.pos += @intCast(take);
                self.total_tokens += take;

                for (0..take) |i| {
                    const nxt_idx = off + 1 + i;
                    tok_dst[i] = if (nxt_idx < tokens.len) tokens[nxt_idx] else next_tok_hint.?;
                }
                self.ioPtr(u32, self.io_layout.mtp_pos).* = self.mtp_pos;
                capabilities.cpuStoreFence();
                const mg = try self.getOrCompileMtpObserveExact(@intCast(take), false, null);
                _ = try mg.submitAndWait(self.dev, STEP_TIMEOUT_NS);
                total_dispatches += @intCast(mg.ops.items.len);
                self.mtp_pos += @intCast(take);

                off += take;
            }
            self.mtp_expect_tok = next_tok_hint;
            self.valid_logit_slots = 0;
            return .{
                .next_tok = 0,
                .max_logit = 0.0,
                .dispatches = total_dispatches,
            };
        }

        // Non-full-observe mode: close mtp_ready=true at tokens[tokens.len - 1]
        while (off + 1 < tokens.len) {
            var seg_rem_full = tokens.len - off;
            if (self.pos < DSA_TOPK and self.pos + seg_rem_full > DSA_TOPK) {
                seg_rem_full = DSA_TOPK - self.pos;
            }
            const max_full = @min(@as(usize, MAX_BATCH), seg_rem_full);

            // Fast path: terminal closed checkpoint/penultimate chunk (!compute_logits, max_full >= 9)!
            // Runs ALL max_full tokens in ONE single main sweep + ONE (max_full-1) MTP observe w/ fused tail save!
            if (!compute_logits and off + max_full == tokens.len and max_full >= 9) {
                const take: u32 = @intCast(max_full);
                const obs_n: u32 = take - 1;
                const pos0 = self.pos;
                const need_sparse = (pos0 + take > DSA_TOPK);
                const tok_dst = self.ioPtr([MAX_BATCH]u32, self.io_layout.tok_ids);
                for (tokens[off .. off + max_full], 0..) |t, i| tok_dst[i] = t;
                self.ioPtr(u32, self.io_layout.cur_pos).* = pos0;
                self.ioPtr(f32, self.io_layout.cand_delta).* = 0.0;
                capabilities.cpuStoreFence();

                if (take == MAX_BATCH and self.isAnePrefillActive()) {
                    total_dispatches += try self.executeAneS1024Chunk(need_sparse);
                } else {
                    const g = try self.getOrCompileGraphExact(take, self.gdp_bank_idx, need_sparse, false, false);
                    _ = try g.submitAndWait(self.dev, STEP_TIMEOUT_NS);
                    total_dispatches += @intCast(g.ops.items.len);
                }
                self.pos += take;
                self.total_tokens += take;

                for (0..obs_n) |i| tok_dst[i] = tokens[off + 1 + i];
                self.ioPtr(u32, self.io_layout.mtp_pos).* = self.mtp_pos;
                capabilities.cpuStoreFence();
                const mg = try self.getOrCompileMtpObserveExact(obs_n, false, obs_n);
                _ = try mg.submitAndWait(self.dev, STEP_TIMEOUT_NS);
                total_dispatches += @intCast(mg.ops.items.len);
                self.mtp_pos += obs_n;

                self.mtp_ready = true;
                self.valid_logit_slots = 0;
                self.lm_last_width = 0;
                self.lm_full_logits_valid = .{ false, false, false, false };
                return .{
                    .next_tok = 0,
                    .max_logit = 0.0,
                    .dispatches = total_dispatches,
                };
            }

            // Intermediate segment (or prefix before final S=1 logits token): keep at least 1 token for closing!
            var prefix_rem = (tokens.len - 1) - off;
            if (self.pos < DSA_TOPK and self.pos + prefix_rem > DSA_TOPK) {
                prefix_rem = DSA_TOPK - self.pos;
            }
            const max_take = @min(@as(usize, MAX_BATCH), prefix_rem);
            const take: usize = if (max_take >= 8) max_take else blk_p2: {
                var p2: u4 = 0;
                while (p2 < 2 and (@as(usize, 1) << (p2 + 1)) <= max_take) : (p2 += 1) {}
                break :blk_p2 @as(usize, 1) << p2;
            };

            const pos0 = self.pos;
            const need_sparse = (pos0 + take > DSA_TOPK);
            const tok_dst = self.ioPtr([MAX_BATCH]u32, self.io_layout.tok_ids);
            for (tokens[off .. off + take], 0..) |t, i| tok_dst[i] = t;
            self.ioPtr(u32, self.io_layout.cur_pos).* = pos0;
            self.ioPtr(f32, self.io_layout.cand_delta).* = 0.0;
            capabilities.cpuStoreFence();

            if (take == MAX_BATCH and self.isAnePrefillActive()) {
                total_dispatches += try self.executeAneS1024Chunk(need_sparse);
            } else {
                const g = try self.getOrCompileGraphExact(@intCast(take), self.gdp_bank_idx, need_sparse, false, false);
                _ = try g.submitAndWait(self.dev, STEP_TIMEOUT_NS);
                total_dispatches += @intCast(g.ops.items.len);
            }
            self.pos += @intCast(take);
            self.total_tokens += take;

            for (0..take) |i| tok_dst[i] = tokens[off + 1 + i];
            self.ioPtr(u32, self.io_layout.mtp_pos).* = self.mtp_pos;
            capabilities.cpuStoreFence();
            const mg = try self.getOrCompileMtpObserveExact(@intCast(take), false, null);
            _ = try mg.submitAndWait(self.dev, STEP_TIMEOUT_NS);
            total_dispatches += @intCast(mg.ops.items.len);
            self.mtp_pos += @intCast(take);

            off += take;
        }

        // Final token (S=1, compute_logits) + save raw h_{pos-1} into sl.mtp_h_tail!
        const last_tok = tokens[tokens.len - 1];
        const pos_last = self.pos;
        const need_sparse_last = (pos_last + 1 > DSA_TOPK);
        const tok_dst = self.ioPtr([MAX_BATCH]u32, self.io_layout.tok_ids);
        tok_dst[0] = last_tok;
        self.ioPtr(u32, self.io_layout.cur_pos).* = pos_last;
        const force_full = self.lm_force_full;
        const run_2stage = compute_logits and self.usesTwoStageLmHead(1) and !force_full;
        self.ioPtr(f32, self.io_layout.cand_delta).* = if (compute_logits and self.cand_delta > 0.0) self.cand_delta else 0.0;
        self.ioPtr(u32, self.io_layout.lm_overflow).* = @intFromBool(run_2stage and self.force_2stage_overflow);
        if (compute_logits) {
            self.ioPtr([4]u32, self.io_layout.out_tok)[0] = 0xffffffff;
        }
        capabilities.cpuStoreFence();

        const g_last = try self.getOrCompileGraph(self.gdp_bank_idx, 0, need_sparse_last, compute_logits, force_full);
        _ = try g_last.submitAndWait(self.dev, STEP_TIMEOUT_NS);
        total_dispatches += @intCast(g_last.ops.items.len);
        self.pos += 1;
        self.total_tokens += 1;

        try self.saveLastStreamToTailH();
        capabilities.cpuLoadFence();

        self.mtp_ready = true;
        self.valid_logit_slots = if (compute_logits) 1 else 0;
        self.lm_last_width = if (compute_logits) 1 else 0;
        const ovf_out = self.ioPtr(u32, self.io_layout.lm_overflow).*;
        if (run_2stage) {
            if (!self.force_2stage_overflow) {
                self.lm_2stage_calls += 1;
                if (ovf_out != 0) self.lm_2stage_fallbacks += 1;
            }
            if (ovf_out != 0) {
                try self.recoverTwoStageOverflow(1, pos_last, false);
            } else {
                self.lm_full_logits_valid = .{ false, false, false, false };
            }
        } else {
            self.lm_full_logits_valid = .{ compute_logits, false, false, false };
        }

        var next_tok: u32 = 0;
        var max_logit: f32 = 0.0;
        if (compute_logits) {
            next_tok = self.ioPtr([4]u32, self.io_layout.out_tok)[0];
            max_logit = self.ioPtr([4]f32, self.io_layout.out_val)[0];
            if (next_tok >= VOCAB) return error.InvalidModelOutput;
        }
        return .{
            .next_tok = next_tok,
            .max_logit = max_logit,
            .dispatches = total_dispatches,
        };
    }

    /// Generate the initial MTP draft token after `prefillForMtp` using `(mtp_h_tail, anchor)`!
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

        const need_sparse = (self.mtp_pos + 1 > DSA_TOPK);
        self.ioPtr(u32, self.io_layout.mtp_tok_id).* = anchor;
        self.ioPtr(u32, self.io_layout.mtp_pos).* = self.mtp_pos;
        capabilities.cpuStoreFence();

        const dg = try self.getOrCompileMtpDraftGraph(false, need_sparse);
        _ = try dg.submitAndWait(self.dev, STEP_TIMEOUT_NS);
        capabilities.cpuLoadFence();

        const draft = self.ioPtr(u32, self.io_layout.mtp_draft_tok).*;
        if (draft >= VOCAB) return error.InvalidModelOutput;
        self.mtp_pos += 1;
        return draft;
    }

    /// 1-Submit Fused Speculative Verify (`[anchor, draft]`) + Next-Round MTP Draft!
    /// Uses 3-bank zero-copy GDP ping-pong (`cur -> keep1, keep2`) + weight-reusing `m5_fp8_gemv_s4` / `m5_bf16_gemv_s4`!
    /// Caller MUST call either `commitFastAccept(pos0)` (accept) OR `mtpRollbackAndDraft(pos0, bonus_tok, draft_next)` (reject)!
    pub fn stepVerifyAndDraft(self: *Mistral5Agx, anchor: u32, draft: u32) !VerifyDraftResult {
        if (self.isDeviceFaulted()) return error.DeviceFaulted;
        if (self.poisoned) return error.ModelPoisoned;
        if (self.mtp == null) return error.MtpNotLoaded;
        if (self.mtp_pending_mode != .none) return error.MtpVerifyAlreadyPending;
        if (self.mtp_pos != self.pos) return error.MtpPositionDesync;
        if (self.pos + 2 > self.max_ctx or self.mtp_pos + 2 > self.max_ctx) return error.ContextOverflow;
        if (anchor >= VOCAB or draft >= VOCAB) return error.TokenOutOfRange;

        self.mtp_redraft_ready = false;
        const pos0 = self.pos;
        const bank = self.gdp_bank_idx;
        const need_sparse = (pos0 + 2 > DSA_TOPK);

        const tok_dst = self.ioPtr([MAX_BATCH]u32, self.io_layout.tok_ids);
        tok_dst[0] = anchor;
        tok_dst[1] = draft;
        self.ioPtr(u32, self.io_layout.cur_pos).* = pos0;
        self.ioPtr(u32, self.io_layout.mtp_pos).* = self.mtp_pos;
        const force_full = self.lm_force_full;
        const run_2stage = self.usesTwoStageLmHead(2) and !force_full;
        self.ioPtr(f32, self.io_layout.cand_delta).* = if (self.cand_delta > 0.0) self.cand_delta else 0.0;
        self.ioPtr(u32, self.io_layout.lm_overflow).* = @intFromBool(run_2stage and self.force_2stage_overflow);
        {
            const ot = self.ioPtr([4]u32, self.io_layout.out_tok);
            ot[0] = 0xffffffff;
            ot[1] = 0xffffffff;
        }
        capabilities.cpuStoreFence();

        errdefer self.poisoned = true;
        const g = try self.getOrCompileS2VerifyGraph(bank, need_sparse, force_full);
        _ = try g.submitAndWait(self.dev, STEP_TIMEOUT_NS);
        capabilities.cpuLoadFence();

        self.valid_logit_slots = 2;
        self.lm_last_width = 2;
        const ovf_out = self.ioPtr(u32, self.io_layout.lm_overflow).*;
        if (run_2stage) {
            if (!self.force_2stage_overflow) {
                self.lm_2stage_calls += 1;
                if (ovf_out != 0) self.lm_2stage_fallbacks += 1;
            }
            if (ovf_out != 0) {
                // Recover exact full-BF16 logits for BOTH slots AND repair mtp.kv_cache[pos0+1] + spec_next_draft!
                try self.recoverTwoStageOverflow(2, pos0, true);
            } else {
                self.lm_full_logits_valid = .{ false, false, false, false };
            }
        } else {
            self.lm_full_logits_valid = .{ true, true, false, false };
        }

        const out_tok = self.ioPtr([4]u32, self.io_layout.out_tok);
        const out_val = self.ioPtr([4]f32, self.io_layout.out_val);
        const next_draft = self.ioPtr(u32, self.io_layout.mtp_draft_tok).*;
        if (out_tok[0] >= VOCAB or out_tok[1] >= VOCAB or next_draft >= VOCAB) return error.InvalidModelOutput;

        self.mtp_pending_mode = .s2;
        self.mtp_pending_pos0 = pos0;
        self.mtp_pending_bank = bank;
        self.mtp_pending_drafts = .{ draft, 0, 0 };
        return .{
            .tok0 = out_tok[0],
            .tok1 = out_tok[1],
            .logit0 = out_val[0],
            .logit1 = out_val[1],
            .spec_next_draft = next_draft,
            .dispatches = @intCast(g.ops.items.len),
        };
    }

    /// O(1) ZERO-COPY commit on speculative ACCEPT (`tok0 == draft`)!
    pub fn commitFastAccept(self: *Mistral5Agx, pos0: u32) void {
        if (self.mtp == null or self.mtp_pending_mode != .s2 or pos0 != self.mtp_pending_pos0 or self.gdp_bank_idx != self.mtp_pending_bank) {
            self.poisoned = true;
            return;
        }
        self.mtp_pending_mode = .none;
        self.gdp_bank_idx = self.gdp_bank_idx +% 2;
        self.pos = pos0 + 2;
        self.mtp_pos = pos0 + 2;
        self.total_tokens += 2;
        self.mtp_redraft_ready = true;
    }

    /// O(1) ZERO-COPY GDP rollback (`keep1` bank already written!) + 1 tiny MTP draft on REJECT (`tok0 != draft`)!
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

        // Instant zero-copy rollback to keep=1 bank (post-anchor state)!
        self.gdp_bank_idx = self.gdp_bank_idx +% 1;
        self.pos = pos0 + 1;
        self.mtp_pos = pos0;
        self.total_tokens += 1;

        if (!draft_next) {
            self.mtp_ready = true;
            return 0;
        }

        const need_sparse = (self.mtp_pos + 1 > DSA_TOPK);
        self.ioPtr(u32, self.io_layout.mtp_tok_id).* = bonus_tok;
        self.ioPtr(u32, self.io_layout.mtp_pos).* = self.mtp_pos;
        capabilities.cpuStoreFence();

        const dg = try self.getOrCompileMtpDraftGraph(false, need_sparse);
        _ = try dg.submitAndWait(self.dev, STEP_TIMEOUT_NS);
        capabilities.cpuLoadFence();

        const draft = self.ioPtr(u32, self.io_layout.mtp_draft_tok).*;
        if (draft >= VOCAB) return error.InvalidModelOutput;
        self.mtp_pos = pos0 + 1;
        return draft;
    }

    /// Re-draft from slot 1 (`sl.mtp_h_slot1`) when non-greedy temperature sampling picks `sampled_tok1 != greedy_tok1`!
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

        const need_sparse = (mtp_pos_target + 1 > DSA_TOPK);
        self.ioPtr(u32, self.io_layout.mtp_tok_id).* = sampled_tok1;
        self.ioPtr(u32, self.io_layout.mtp_pos).* = mtp_pos_target;
        capabilities.cpuStoreFence();

        const dg = try self.getOrCompileMtpDraftGraph(true, need_sparse);
        _ = try dg.submitAndWait(self.dev, STEP_TIMEOUT_NS);
        capabilities.cpuLoadFence();

        const draft = self.ioPtr(u32, self.io_layout.mtp_draft_tok).*;
        if (draft >= VOCAB) return error.InvalidModelOutput;
        return draft;
    }

    /// Depth-3 (`S = 4`) Initial Chained Draft after `prefillForMtp`:
    /// Generates 3 chained draft tokens `[d0, d1, d2]` in ONE GPU submit!
    /// Writes REAL MTP KV at `mtp_pos` (`pos - 1`), then advances `self.mtp_pos = pos`.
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
        const need_sparse = (mpos + 3 > DSA_TOPK);
        const pos_arr = self.ioPtr([4]u32, self.io_layout.mtp_pos_arr);
        pos_arr[0] = mpos;
        pos_arr[1] = mpos;
        pos_arr[2] = mpos + 1;
        pos_arr[3] = mpos + 2;
        self.ioPtr(u32, self.io_layout.mtp_tok_id).* = anchor;
        capabilities.cpuStoreFence();

        const dg = try self.getOrCompileMtpDraft3Graph(0, need_sparse, true);
        _ = try dg.submitAndWait(self.dev, STEP_TIMEOUT_NS);
        capabilities.cpuLoadFence();

        const dtoks = self.ioPtr([4]u32, self.io_layout.mtp_draft_toks);
        if (dtoks[0] >= VOCAB or dtoks[1] >= VOCAB or dtoks[2] >= VOCAB) return error.InvalidModelOutput;
        self.mtp_pos = mpos + 1; // Real MTP KV now covers 0..mpos (== pos)
        return .{
            .drafts = .{ dtoks[0], dtoks[1], dtoks[2] },
            .dispatches = @intCast(dg.ops.items.len),
        };
    }

    /// Depth-3 (`S = 4`) Main Model Speculative Verify (`[anchor, d0, d1, d2]`):
    /// - Single GPU submit with 4-bank zero-copy GDP snapshots (`keep1/2/3/4`)
    /// - Reads 1.5 GiB BF16 LM head ONCE via `m5_bf16_gemv_s4` (`~3.07 ms`) for all 4 slots
    /// - Populates `logits_buf[0..3]` for lossless temperature sampling + `sl.mtp_h_slots[0..3]`
    /// Caller MUST follow with `commitS4AndDraft3(...)`!
    pub fn stepVerifyS4(self: *Mistral5Agx, anchor: u32, drafts: [3]u32) !VerifyS4Result {
        if (self.isDeviceFaulted()) return error.DeviceFaulted;
        if (self.poisoned) return error.ModelPoisoned;
        if (self.mtp == null) return error.MtpNotLoaded;
        if (self.mtp_pending_mode != .none) return error.MtpVerifyAlreadyPending;
        if (self.mtp_pos != self.pos) return error.MtpPositionDesync;
        if (self.pos + 4 > self.max_ctx) return error.ContextOverflow;
        if (anchor >= VOCAB or drafts[0] >= VOCAB or drafts[1] >= VOCAB or drafts[2] >= VOCAB) return error.TokenOutOfRange;

        self.mtp_redraft_ready = false;
        const pos0 = self.pos;
        const bank = self.gdp_bank_idx;
        const need_sparse = (pos0 + 4 > DSA_TOPK);

        const tok_dst = self.ioPtr([MAX_BATCH]u32, self.io_layout.tok_ids);
        tok_dst[0] = anchor;
        tok_dst[1] = drafts[0];
        tok_dst[2] = drafts[1];
        tok_dst[3] = drafts[2];
        self.ioPtr(u32, self.io_layout.cur_pos).* = pos0;
        self.ioPtr(f32, self.io_layout.cand_delta).* = if (self.cand_delta > 0.0) self.cand_delta else 0.0;
        capabilities.cpuStoreFence();

        errdefer self.poisoned = true;
        const g = try self.getOrCompileS4VerifyGraph(bank, need_sparse);
        _ = try g.submitAndWait(self.dev, STEP_TIMEOUT_NS);
        capabilities.cpuLoadFence();

        const out_tok = self.ioPtr([4]u32, self.io_layout.out_tok);
        const out_val = self.ioPtr([4]f32, self.io_layout.out_val);
        for (0..4) |i| {
            if (out_tok[i] >= VOCAB) return error.InvalidModelOutput;
        }

        self.mtp_pending_mode = .s4;
        self.mtp_pending_pos0 = pos0;
        self.mtp_pending_bank = bank;
        self.mtp_pending_drafts = drafts;
        self.valid_logit_slots = 4;
        self.lm_last_width = 4;
        self.lm_full_logits_valid = .{ true, true, true, true };
        return .{
            .toks = .{ out_tok[0], out_tok[1], out_tok[2], out_tok[3] },
            .logits = .{ out_val[0], out_val[1], out_val[2], out_val[3] },
            .dispatches = @intCast(g.ops.items.len),
        };
    }

    /// O(1) ZERO-COPY 4-bank GDP commit for `accepted_k in {1,2,3,4}` + 1-submit exact MTP observe(k-1) + chained 3-draft!
    /// - `obs_toks` MUST match the verified `accepted_k - 1` draft tokens (`mtp_pending_drafts[0..k-1]`).
    /// - `bonus_tok` is the verified/sampled token at slot `accepted_k - 1` (becomes next round's `anchor`).
    /// - When `want_more == false`, skips drafting and leaves `mtp_ready = true, mtp_pos = pos - 1` (PrefixCache ready!).
    pub fn commitS4AndDraft3(
        self: *Mistral5Agx,
        pos0: u32,
        accepted_k: u32,
        obs_toks: []const u32,
        bonus_tok: u32,
        want_more: bool,
    ) !Draft3Result {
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

        // Instant O(1) zero-copy GDP bank flip for ANY k in {1,2,3,4}!
        self.gdp_bank_idx = self.gdp_bank_idx +% @as(u2, @truncate(accepted_k));
        self.pos = pos0 + accepted_k;
        self.total_tokens += accepted_k;

        // Copy raw main-model h_{pos0 + k - 1} -> sl.mtp_h_tail (6 KiB UMA memcpy, <1 us!)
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
        pos_arr[0] = pos0;
        pos_arr[1] = pos0 + obs_cnt;
        pos_arr[2] = pos0 + obs_cnt + 1;
        pos_arr[3] = pos0 + obs_cnt + 2;
        const obs_dst = self.ioPtr([4]u32, self.io_layout.mtp_obs_toks);
        for (obs_toks, 0..) |t, i| obs_dst[i] = t;
        self.ioPtr(u32, self.io_layout.mtp_tok_id).* = if (want_more) bonus_tok else 0;
        capabilities.cpuStoreFence();

        const max_mtp_pos = if (want_more) (pos0 + obs_cnt + 3) else (pos0 + obs_cnt);
        const need_sparse = (max_mtp_pos > DSA_TOPK);
        const dg = try self.getOrCompileMtpDraft3Graph(obs_cnt, need_sparse, want_more);
        _ = try dg.submitAndWait(self.dev, STEP_TIMEOUT_NS);
        capabilities.cpuLoadFence();

        if (!want_more) {
            self.mtp_pos = pos0 + obs_cnt; // == self.pos - 1
            self.mtp_ready = true;
            return .{ .drafts = .{ 0, 0, 0 }, .dispatches = @intCast(dg.ops.items.len) };
        }

        const dtoks = self.ioPtr([4]u32, self.io_layout.mtp_draft_toks);
        if (dtoks[0] >= VOCAB or dtoks[1] >= VOCAB or dtoks[2] >= VOCAB) return error.InvalidModelOutput;
        self.mtp_pos = pos0 + accepted_k; // Draft 0 already wrote real KV at pos0 + obs_cnt!
        self.mtp_ready = false;
        return .{
            .drafts = .{ dtoks[0], dtoks[1], dtoks[2] },
            .dispatches = @intCast(dg.ops.items.len),
        };
    }
};

/// Exact GPU-parity OCP FP8 E4M3FN byte -> f32 decode (matches m5_common.glsl).
fn fp8E4m3ToF32Gpu(b: u8) f32 {
    const sign: u32 = (@as(u32, b) & 0x80) << 24;
    const exp_v: u32 = (@as(u32, b) >> 3) & 0xf;
    const mant: u32 = @as(u32, b) & 7;
    if (exp_v != 0) {
        return @bitCast(sign | ((exp_v + 120) << 23) | (mant << 20));
    }
    const mag: f32 = @as(f32, @floatFromInt(mant)) * 0.001953125;
    const mag_bits: u32 = @bitCast(mag);
    return @bitCast(sign | mag_bits);
}

/// Exact GPU-parity OCP UE8M0 scale byte -> f32 decode (matches m5_common.glsl).
fn ue8m0ToF32Gpu(s: u8) f32 {
    const bits: u32 = if (s == 0) 0x0040_0000 else if (s < 255) (@as(u32, s) << 23) else 0;
    return @bitCast(bits);
}

fn nextUpPositiveF32(v: f32) f32 {
    if (!std.math.isFinite(v) or v <= 0.0) return v;
    const bits: u32 = @bitCast(v);
    return @bitCast(bits + 1);
}

/// Precompute strictly upward-rounded per-row Cauchy-Schwarz error bounds for lossless 2-stage LM head:
///   err_coeff[r] >= ||W_bf16[r] - W_fp8[r]||_2 + 2e-5 * (||W_bf16[r]||_2 + ||W_fp8[r]||_2)
/// Rounding slack justification for K = 3072 (u = 2^-24 = 5.96e-8):
///   - m5_bf16_gemv / m5_bf16_gemv_s4: each of 32 lanes accumulates 3072/32 = 96 terms via dot-8
///     (depth <= 12 blocks + 8 inner ops = 20) + 5-level subgroup tree => reduction depth d <= 104,
///     so Higham's worst-case FP32 dot bound gamma_d = d*u/(1 - d*u) < 6.2e-6 * ||x||_2 * ||W||_2.
///   - m5_fp8_gemv / m5_fp8_gemv_s2: each lane accumulates 96/24 blocks with block-scale FMA + 5-level
///     subgroupAdd => depth d <= 104, so gamma_d < 6.2e-6 * ||x||_2 * ||W_hat||_2.
///   - Summing both gives <= 6.2e-6 * (||W|| + ||W_hat||) << 2e-5 * (||W|| + ||W_hat||) (>3x margin!).
/// Computed directly from the in-memory BF16 and quantized FP8+UE8M0 bytes using exact GPU decode semantics!
pub fn computeLmErrCoeffs(
    bf16_bytes: []const u8,
    fp8_bytes: []const u8,
    scale_bytes: []const u8,
    err_out: []f32,
) !void {
    const n_rows = err_out.len;
    if (n_rows == 0) return;
    if (fp8_bytes.len == 0 or (fp8_bytes.len % n_rows) != 0) return error.InvalidLmErrShape;
    const k_dim = fp8_bytes.len / n_rows;
    if (k_dim == 0 or (k_dim & 31) != 0) return error.InvalidLmErrShape;
    const n_blk = k_dim >> 5;
    if (bf16_bytes.len != n_rows * k_dim * 2) return error.InvalidLmErrShape;
    if (scale_bytes.len != n_rows * n_blk) return error.InvalidLmErrShape;

    for (0..n_rows) |r| {
        const w_row = r * k_dim;
        const s_row = r * n_blk;
        var wn2: f64 = 0.0;
        var whn2: f64 = 0.0;
        var dn2: f64 = 0.0;
        for (0..n_blk) |blk| {
            const sc: f64 = @floatCast(ue8m0ToF32Gpu(scale_bytes[s_row + blk]));
            const base = w_row + blk * 32;
            for (0..32) |i| {
                const idx = base + i;
                const h_u16 = std.mem.readInt(u16, bf16_bytes[idx * 2 ..][0..2], .little);
                const w: f64 = @floatCast(weights_mod.bf16ToF32(h_u16));
                const wh: f64 = @as(f64, @floatCast(fp8E4m3ToF32Gpu(fp8_bytes[idx]))) * sc;
                const d = w - wh;
                wn2 += w * w;
                whn2 += wh * wh;
                dn2 += d * d;
            }
        }
        const wn = @sqrt(wn2);
        const whn = @sqrt(whn2);
        const dn = @sqrt(dn2);
        const bound_f64 = (dn + 2e-5 * (wn + whn)) * 1.0001;
        err_out[r] = nextUpPositiveF32(@as(f32, @floatCast(bound_f64)));
    }
}

test "Mistral5Agx ScratchLayout and IoLayout alignment invariants" {
    const sl = ScratchLayout.compute(65536, false);
    const io = IoLayout.compute();
    try std.testing.expect(sl.total_bytes > 0 and (sl.total_bytes & 255) == 0);
    // B=1024 + max_ctx=65536 with DSA_STRIPE=48, SDPA_SPLITS=32 & Phase A/B aliasing must stay < 220 MiB!
    try std.testing.expect(sl.total_bytes < 220 * 1024 * 1024);
    try std.testing.expect(io.total_bytes > 0 and (io.total_bytes & 255) == 0);
    try std.testing.expect((sl.streams & 255) == 0);
    try std.testing.expect((sl.dsa_scores & 255) == 0);
    try std.testing.expect((sl.gdp_yg & 255) == 0);
    // Persistent Region 1 (including non-aliased S<=4 decode routed-MoE scratch) must strictly precede Phase A/B!
    const dec_end = sl.dec_routed_out + 4 * @as(u64, DIM) * 2;
    try std.testing.expect(sl.dec_moe_logits >= sl.lm_rescore_vals + 4 * @as(u64, MAX_RESCORE) * 4);
    try std.testing.expect(sl.dec_moe_mid >= sl.dec_moe_w + 4 * @as(u64, MOE_TOP_K) * 4);
    try std.testing.expect(sl.dec_moe_w2_out >= sl.dec_moe_mid + 4 * @as(u64, MOE_TOP_K) * MOE_INTER * 2);
    try std.testing.expect(sl.dec_lat_out >= sl.dec_moe_w2_out + 4 * @as(u64, MOE_TOP_K) * MOE_LATENT * 4);
    try std.testing.expect(sl.q_buf >= dec_end);
    try std.testing.expect(sl.ffn_mid == sl.q_buf);
    // 5-dispatch 32-WG top-k scratch must hold 4 * 32784 * 4 bytes before sdpa_split!
    try std.testing.expect(sl.sdpa_split >= sl.dsa_topk_tmp + 4 * @as(u64, DSA_TOPK_TMP_SLOT_U32) * 4);
    // Common Phase A must strictly precede both A1 (GDP) and A2 (MQA/DSA)
    const common_a_end = sl.attn_out + @as(u64, MAX_BATCH) * DIM * 2;
    try std.testing.expect(sl.q_conv >= common_a_end);
    try std.testing.expect(sl.dsa_q_norm >= common_a_end);
    try std.testing.expect(sl.sh_out >= sl.ffn_mid + @as(u64, MAX_BATCH) * DENSE_FFN_INTER * 2);
    try std.testing.expect((io.cur_pos & 255) == 0);

    // Disjoint-MoE scratch mode (used by opt-in Dual-ANE Hybrid A+): Phase B MUST NOT alias Phase A!
    const sl_disj = ScratchLayout.compute(65536, true);
    const a1_end = sl_disj.gdp_yg + @as(u64, MAX_BATCH) * GDP_O_DIM * 4;
    const a2_end = sl_disj.sdpa_split + 4 * @as(u64, MQA_NQ) * SDPA_SPLITS * 258 * 4;
    try std.testing.expect(sl_disj.ffn_mid >= @max(a1_end, a2_end));
    try std.testing.expect(sl_disj.sh_out >= sl_disj.ffn_mid + @as(u64, MAX_BATCH) * DENSE_FFN_INTER * 2);
    try std.testing.expect(sl_disj.total_bytes < 360 * 1024 * 1024);
}
