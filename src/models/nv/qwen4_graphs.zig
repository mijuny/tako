//! Composable Bare-Metal NVIDIA (`sm_86`/`sm_120`) Qwen4-35B-A3B Graph & Dispatch Emitters.

const std = @import("std");
const kabi = @import("../../kernels/nv/abi.zig");
const sabi = @import("../../kernels/abi.zig");
const ql = @import("qwen4_layout.zig");
const q4_mod = @import("../qwen4_nv.zig");

const Qwen4Nv = q4_mod.Qwen4Nv;
const DispatchSink = ql.DispatchSink;
const QuantLinear = ql.QuantLinear;
const HcWeights = ql.HcWeights;
const LayerWeights = ql.LayerWeights;
const MtpWeights = ql.MtpWeights;
const AttnCacheEntry = ql.AttnCacheEntry;

const DIM = ql.DIM;
const HC_COUNT = ql.HC_COUNT;
const HC_DIM = ql.HC_DIM;
const HC_LOWRANK = ql.HC_LOWRANK;
const NUM_LAYERS = ql.NUM_LAYERS;
const GDN_NV = ql.GDN_NV;
const GDN_DK = ql.GDN_DK;
const GDN_DV = ql.GDN_DV;
const GDN_KEY_DIM = ql.GDN_KEY_DIM;
const GDN_VAL_DIM = ql.GDN_VAL_DIM;
const GDN_CONV_DIM = ql.GDN_CONV_DIM;
const ATTN_NH = ql.ATTN_NH;
const ATTN_NKV = ql.ATTN_NKV;
const ATTN_HD = ql.ATTN_HD;
const ATTN_Q_DIM = ql.ATTN_Q_DIM;
const ATTN_QG_DIM = ql.ATTN_QG_DIM;
const ATTN_KV_DIM = ql.ATTN_KV_DIM;
const NUM_EXPERTS = ql.NUM_EXPERTS;
const TOP_K = ql.TOP_K;
const MOE_INTER = ql.MOE_INTER;
const SHARED_INTER = ql.SHARED_INTER;
const VOCAB = ql.VOCAB;
const RMS_EPS = ql.RMS_EPS;
const ROPE_THETA = ql.ROPE_THETA;
const MAX_MOE_TILES = ql.MAX_MOE_TILES;
const GEMM_S_MIN = ql.GEMM_S_MIN;
const MAX_CANDS = ql.MAX_CANDS;
const MAX_SPLIT_SLOTS = ql.MAX_SPLIT_SLOTS;

pub fn recordHcMix(self: *const Qwen4Nv, sink: *DispatchSink, hc: HcWeights, hyper_addr: u64, S: u32) !void {
    const has_inj = (hc.inject.w != 0);
    if (S >= GEMM_S_MIN) {
        // NV-8 Tensor Core batched HC Mix: RMSNorm -> GEMM down (+ tiny inject) -> GEMM up -> sigmoid*normed mean4
        const norm_args = sabi.Qwen4HcFuseArgs{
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
        try sink.dispatch(&self.kernels.hc_fuse, .{ HC_COUNT, S, 1 }, .{ 128, 1, 1 }, &norm_args);
        sink.barrier();

        try recordQmm8(self, sink, hc.down, self.dAddr(self.sl.hc_normed), self.dAddr(self.sl.hc_down_act), 0, HC_LOWRANK, HC_DIM, 64, S, 2);
        if (has_inj) {
            try recordQmm8(self, sink, hc.inject, self.dAddr(self.sl.hc_normed), self.dAddr(self.sl.hc_inject), 0, HC_COUNT, HC_DIM, 64, S, 3);
        }
        sink.barrier();

        // Reuse gdn_qkv [S, 8192] (dead during recordHcMix!) as temporary hc_up output!
        try recordQmm8(self, sink, hc.up, self.dAddr(self.sl.hc_down_act), self.dAddr(self.sl.gdn_qkv), 0, HC_DIM, HC_LOWRANK, 64, S, 0);
        sink.barrier();

        const comb_args = sabi.Qwen4HcFuseArgs{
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
        try sink.dispatch(&self.kernels.hc_fuse, .{ (DIM + 127) / 128, S, 1 }, .{ 128, 1, 1 }, &comb_args);
        sink.barrier();
        return;
    }
    // Zero-atomic fused HC RMSNorm + Down-Proj + Inject-Proj:
    // hc_norm_down_d / hc_norm_down_s2_d compute RMSNorm in-register in the GDDR7 weight-load
    // latency shadow and wg==0 writes hc_normed for hc_up (eliminates 80+ barriers/token!).
    const nd = kabi.Qwen4HcNormDownArgs{
        .hyper_addr = hyper_addr,
        .hc_norm_addr = hc.hc_norm,
        .hc_normed_addr = self.dAddr(self.sl.hc_normed),
        .down_w_addr = hc.down.w,
        .down_s_addr = hc.down.s,
        .down_b_addr = hc.down.b,
        .down_out_addr = self.dAddr(self.sl.hc_down_act),
        .inj_w_addr = hc.inject.w,
        .inj_s_addr = hc.inject.s,
        .inj_b_addr = hc.inject.b,
        .inj_out_addr = self.dAddr(self.sl.hc_inject),
        .eps = RMS_EPS,
    };
    const even_s = (S >= 2 and (S & 1) == 0);
    if (even_s) {
        try sink.dispatch(&self.kernels.hc_norm_down_s2_d, .{ if (has_inj) 260 else 256, S / 2, 1 }, .{ 256, 1, 1 }, &nd);
    } else {
        try sink.dispatch(&self.kernels.hc_norm_down_d, .{ if (has_inj) 260 else 256, S, 1 }, .{ 256, 1, 1 }, &nd);
    }
    sink.barrier();

    const up = sabi.Qwen4HcFuseArgs{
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
    if (even_s) {
        try sink.dispatch(&self.kernels.hc_up_s2, .{ (DIM + 3) / 4, S / 2, 1 }, .{ 128, 1, 1 }, &up);
    } else {
        try sink.dispatch(&self.kernels.hc_fuse, .{ (DIM + 3) / 4, S, 1 }, .{ 128, 1, 1 }, &up);
    }
    sink.barrier();
}

pub fn recordQmm8(
    self: *const Qwen4Nv,
    sink: *DispatchSink,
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
    const args = sabi.Qwen4QmmAffine8Args{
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
    if (S >= GEMM_S_MIN and M >= 32 and K >= 64 and (K % 64) == 0 and (group_size == 64 or group_size == 128) and (out_mode == 0 or out_mode == 2 or out_mode == 4)) {
        try sink.dispatch(&self.kernels.qmm_affine8_gemm, .{ (M + 63) / 64, (S + 31) / 32, 1 }, .{ 128, 1, 1 }, &args);
    } else if (S == 2 and (out_mode == 0 or out_mode == 1 or out_mode == 4)) {
        try sink.dispatch(&self.kernels.qmm_affine8_s2, .{ (M + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, &args);
    } else {
        try sink.dispatch(&self.kernels.qmm_affine8, .{ (M + 3) / 4, S, 1 }, .{ 128, 1, 1 }, &args);
    }
}

pub fn recordAttnQkRope(
    self: *const Qwen4Nv,
    sink: *DispatchSink,
    ac: AttnCacheEntry,
    qg_in_addr: u64,
    k_in_addr: u64,
    v_in_addr: u64,
    q_norm: u64,
    k_norm: u64,
    q_out_addr: u64,
    pos0: u32,
    S: u32,
    pos_addr: u64,
) !void {
    if (self.kv_q8) {
        const qkr = sabi.Qwen4AttnQkRopeQ8Args{
            .qg_in_addr = qg_in_addr,
            .k_in_addr = k_in_addr,
            .v_in_addr = v_in_addr,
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
        try sink.dispatch(&self.kernels.attn_qk_rope_q8, .{ 20, S, 1 }, .{ 256, 1, 1 }, &qkr);
    } else {
        const qkr = kabi.Qwen4AttnQkRopeArgs{
            .qg_in_addr = qg_in_addr,
            .k_in_addr = k_in_addr,
            .v_in_addr = v_in_addr,
            .q_norm_addr = q_norm,
            .k_norm_addr = k_norm,
            .q_out_addr = q_out_addr,
            .k_cache_addr = ac.k_addr,
            .v_cache_addr = ac.v_addr,
            .pos0 = pos0,
            .kv_stride = ac.kv_stride,
            .rope_theta = ROPE_THETA,
            .eps = RMS_EPS,
            .pos_addr = pos_addr,
        };
        try sink.dispatch(&self.kernels.attn_qk_rope, .{ 20, S, 1 }, .{ 256, 1, 1 }, &qkr);
    }
}

pub fn recordAttnSdpa(
    self: *const Qwen4Nv,
    sink: *DispatchSink,
    ac: AttnCacheEntry,
    q_addr: u64,
    qg_addr: u64,
    out_addr: u64,
    pos0: u32,
    S: u32,
    bk: usize,
    pos_addr: u64,
) !void {
    const sdpa_scale: f32 = 1.0 / @sqrt(@as(f32, ATTN_HD));
    if (S >= GEMM_S_MIN) {
        // NV-9 FlashAttention-2 BF16 Tensor-Core Prefill SDPA (64 query rows x 32 KV tile, 4-way split at bk>=3)
        const num_splits = Qwen4Nv.prefillNumSplits(bk, S);
        const use_split = (num_splits > 1);
        const grid_y = (S + 7) / 8;
        if (self.kv_q8) {
            var sdpa = sabi.Qwen4AttnSdpaQ8Args{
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
                .scale = sdpa_scale,
                .num_splits = num_splits,
                .phase = if (use_split) 1 else 0,
                .seq_len = S,
                .pos_addr = pos_addr,
            };
            try sink.dispatch(&self.kernels.attn_prefill_q8, .{ ATTN_NKV, grid_y, num_splits }, .{ 128, 1, 1 }, &sdpa);
            if (use_split) {
                sink.barrier();
                sdpa.phase = 2;
                try sink.dispatch(&self.kernels.attn_sdpa_q8, .{ ATTN_NH, S, 1 }, .{ 256, 1, 1 }, &sdpa);
            }
        } else {
            var sdpa = kabi.Qwen4AttnSdpaArgs{
                .q_addr = q_addr,
                .qg_addr = qg_addr,
                .k_cache_addr = ac.k_addr,
                .v_cache_addr = ac.v_addr,
                .out_addr = out_addr,
                .split_addr = self.dAddr(self.sl.attn_split),
                .pos0 = pos0,
                .kv_stride = ac.kv_stride,
                .scale = sdpa_scale,
                .num_splits = num_splits,
                .phase = if (use_split) 1 else 0,
                .seq_len = S,
                .pos_addr = pos_addr,
            };
            try sink.dispatch(&self.kernels.attn_prefill_bf16, .{ ATTN_NKV, grid_y, num_splits }, .{ 128, 1, 1 }, &sdpa);
            if (use_split) {
                sink.barrier();
                sdpa.phase = 2;
                try sink.dispatch(&self.kernels.attn_sdpa, .{ ATTN_NH, S, 1 }, .{ 256, 1, 1 }, &sdpa);
            }
        }
        return;
    }

    const num_splits = Qwen4Nv.bucketNumSplits(bk, S);
    const use_split = (num_splits > 1);
    if (self.kv_q8) {
        var sdpa = sabi.Qwen4AttnSdpaQ8Args{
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
            .scale = sdpa_scale,
            .num_splits = num_splits,
            .phase = if (use_split) 1 else 0,
            .pos_addr = pos_addr,
        };
        if (use_split) {
            try sink.dispatch(&self.kernels.attn_sdpa_q8, .{ ATTN_NKV, S, num_splits }, .{ 256, 1, 1 }, &sdpa);
            sink.barrier();
            sdpa.phase = 2;
            try sink.dispatch(&self.kernels.attn_sdpa_q8, .{ ATTN_NH, S, 1 }, .{ 256, 1, 1 }, &sdpa);
        } else {
            try sink.dispatch(&self.kernels.attn_sdpa_q8, .{ ATTN_NH, S, 1 }, .{ 256, 1, 1 }, &sdpa);
        }
    } else {
        var sdpa = kabi.Qwen4AttnSdpaArgs{
            .q_addr = q_addr,
            .qg_addr = qg_addr,
            .k_cache_addr = ac.k_addr,
            .v_cache_addr = ac.v_addr,
            .out_addr = out_addr,
            .split_addr = self.dAddr(self.sl.attn_split),
            .pos0 = pos0,
            .kv_stride = ac.kv_stride,
            .scale = sdpa_scale,
            .num_splits = num_splits,
            .phase = if (use_split) 1 else 0,
            .pos_addr = pos_addr,
        };
        if (use_split) {
            try sink.dispatch(&self.kernels.attn_sdpa, .{ ATTN_NKV, S, num_splits }, .{ 256, 1, 1 }, &sdpa);
            sink.barrier();
            sdpa.phase = 2;
            try sink.dispatch(&self.kernels.attn_sdpa, .{ ATTN_NH, S, 1 }, .{ 256, 1, 1 }, &sdpa);
        } else {
            try sink.dispatch(&self.kernels.attn_sdpa, .{ ATTN_NH, S, 1 }, .{ 256, 1, 1 }, &sdpa);
        }
    }
}

/// Router + Shared Expert (Gate/Up + Expert-Gate + optional Shared-Down).
/// When `run_sh_down_now` is true, `sh_down` runs before returning (tiered & GEMM paths);
/// when false, caller overlaps `sh_down` concurrently with non-tiered `moe_gate_up`!
pub fn recordRouterAndShared(
    self: *const Qwen4Nv,
    sink: *DispatchSink,
    lw: LayerWeights,
    idx_dst: u64,
    S: u32,
    run_sh_down_now: bool,
) !void {
    if (S >= GEMM_S_MIN) {
        const rg = sabi.Qwen4MoeRouterArgs{
            .x_addr = self.dAddr(self.sl.mixed),
            .w_addr = lw.router_w,
            .idx_out_addr = self.dAddr(self.sl.router_logits),
            .w_out_addr = 0,
            .dim = DIM,
            .num_experts = NUM_EXPERTS,
            .top_k = TOP_K,
            .phase = S, // router_gemm reads total S from phase
            .logits_addr = 0,
            .sync_addr = 0,
        };
        try sink.dispatch(&self.kernels.moe_router_gemm, .{ (NUM_EXPERTS + 63) / 64, (S + 31) / 32, 1 }, .{ 128, 1, 1 }, &rg);

        const sh_gu = sabi.Qwen4ShGateUpGemmArgs{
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
        try sink.dispatch(&self.kernels.sh_gate_up_gemm, .{ (SHARED_INTER + 63) / 64, (S + 31) / 32, 1 }, .{ 128, 1, 1 }, &sh_gu);
        try recordQmm8(self, sink, lw.sh_expert_gate, self.dAddr(self.sl.mixed), self.dAddr(self.sl.sh_egate), 0, 1, DIM, 64, S, 0);
        sink.barrier();

        const rp1 = sabi.Qwen4MoeRouterArgs{
            .x_addr = self.dAddr(self.sl.router_logits),
            .w_addr = 0,
            .idx_out_addr = idx_dst,
            .w_out_addr = self.dAddr(self.sl.top8_w),
            .dim = S,
            .num_experts = NUM_EXPERTS,
            .top_k = TOP_K,
            .phase = 1,
            .logits_addr = 0,
            .sync_addr = 0,
        };
        try sink.dispatch(&self.kernels.moe_router, .{ (S + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, &rp1);
        try recordQmm8(self, sink, lw.sh_down, self.dAddr(self.sl.sh_mid), self.dAddr(self.sl.sh_out), 0, DIM, SHARED_INTER, 128, S, 0);
        sink.barrier();
        return;
    }
    const pair_s = (S >= 2 and (S & 1) == 0);
    const rp0 = sabi.Qwen4MoeRouterArgs{
        .x_addr = self.dAddr(self.sl.mixed),
        .w_addr = lw.router_w,
        .idx_out_addr = idx_dst,
        .w_out_addr = self.dAddr(self.sl.top8_w),
        .dim = DIM,
        .num_experts = NUM_EXPERTS,
        .top_k = TOP_K,
        .phase = if (pair_s) 2 else 0,
        .logits_addr = self.dAddr(self.sl.router_logits),
        .sync_addr = self.dAddr(self.sl.router_sync),
    };
    try sink.dispatch(&self.kernels.moe_router, .{ NUM_EXPERTS / 4, if (pair_s) (S / 2) else S, 1 }, .{ 128, 1, 1 }, &rp0);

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
    if (pair_s) {
        try sink.dispatch(&self.kernels.sh_gate_up_s2, .{ SHARED_INTER / 4, S / 2, 1 }, .{ 128, 1, 1 }, &sh_gu);
    } else {
        try sink.dispatch(&self.kernels.sh_gate_up, .{ SHARED_INTER / 4, S, 1 }, .{ 128, 1, 1 }, &sh_gu);
    }
    try recordQmm8(self, sink, lw.sh_expert_gate, self.dAddr(self.sl.mixed), self.dAddr(self.sl.sh_egate), 0, 1, DIM, 64, S, 0);
    sink.barrier();
    if (run_sh_down_now) {
        try recordQmm8(self, sink, lw.sh_down, self.dAddr(self.sl.sh_mid), self.dAddr(self.sl.sh_out), 0, DIM, SHARED_INTER, 128, S, 0);
    }
}

pub fn recordMoeBlock(self: *const Qwen4Nv, sink: *DispatchSink, lw: LayerWeights, hyper_addr: u64, S: u32) !void {
    if (lw.expert_table_va != 0 and S < GEMM_S_MIN) {
        // NV-7B Tiered VRAM+RAM Pointer-Table MoE for decode & small batches (S < GEMM_S_MIN)
        const record_telemetry = (S == 1 and lw.tier_layer_idx < NUM_LAYERS);
        const idx_dst = if (record_telemetry)
            self.ioAddr(self.io_layout.tier_top8_all) + @as(u64, lw.tier_layer_idx) * TOP_K * 4
        else
            self.dAddr(self.sl.top8_idx);
        try recordRouterAndShared(self, sink, lw, idx_dst, S, true);

        const gu_t = kabi.NvMoeGateUpTierArgs{
            .x_addr = self.dAddr(self.sl.mixed),
            .table_addr = lw.expert_table_va,
            .idx_addr = idx_dst,
            .out_addr = self.dAddr(self.sl.moe_mid),
            .H = MOE_INTER,
            .K = DIM,
            .top_k = TOP_K,
            .group_size = 64,
            .num_experts = NUM_EXPERTS,
            .skip_cold = 0,
        };
        try sink.dispatch(&self.kernels.moe_gate_up_tier, .{ MOE_INTER / 4, TOP_K, S }, .{ 128, 1, 1 }, &gu_t);
        sink.barrier();

        const dn_t = kabi.NvMoeDownFusedTierArgs{
            .mid_addr = self.dAddr(self.sl.moe_mid),
            .table_addr = lw.expert_table_va,
            .idx_addr = idx_dst,
            .rw_addr = self.dAddr(self.sl.top8_w),
            .sh_out_addr = self.dAddr(self.sl.sh_out),
            .sh_egate_addr = self.dAddr(self.sl.sh_egate),
            .hc_inject_addr = self.dAddr(self.sl.hc_inject),
            .hyper_addr = hyper_addr,
            .M = DIM,
            .K = MOE_INTER,
            .num_experts = NUM_EXPERTS,
            .cpu_out_addr = 0,
        };
        try sink.dispatch(&self.kernels.moe_down_fused_tier, .{ DIM / 4, S, 1 }, .{ 128, 1, 1 }, &dn_t);
        sink.barrier();
        return;
    }
    if (S >= GEMM_S_MIN) {
        // NV-8 Tensor Core Grouped MoE Prefill (BF16 mma.sync, TILE_T=16, exact fixed tile upper bound!)
        // Works for both classic full-VRAM (`table_addr == 0`) and tiered VRAM+RAM (`table_addr != 0`).
        try recordRouterAndShared(self, sink, lw, self.dAddr(self.sl.top8_idx), S, true);

        const total_pairs: u32 = S * TOP_K;
        const max_tiles: u32 = @min(MAX_MOE_TILES, @min(total_pairs, (total_pairs + 15 * NUM_EXPERTS) / 16));
        const grp = kabi.Qwen4MoeGroupArgs{
            .idx_addr = self.dAddr(self.sl.top8_idx),
            .tile_expert_addr = self.dAddr(self.sl.moe_tile_expert),
            .tile_count_addr = self.dAddr(self.sl.moe_tile_count),
            .tile_sk_addr = self.dAddr(self.sl.moe_tile_sk),
            .num_tiles_addr = self.dAddr(self.sl.moe_num_tiles),
            .total_pairs = total_pairs,
            .max_tiles = max_tiles,
        };
        try sink.dispatch(&self.kernels.moe_group, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &grp);
        sink.barrier();

        const tiered_num_experts: u32 = if (lw.expert_table_va != 0) NUM_EXPERTS else 0;
        const gu_g = kabi.Qwen4MoeGateUpGemmArgs{
            .x_addr = self.dAddr(self.sl.mixed),
            .gw_addr = lw.sw_gate.w,
            .gs_addr = lw.sw_gate.s,
            .gb_addr = lw.sw_gate.b,
            .uw_addr = lw.sw_up.w,
            .us_addr = lw.sw_up.s,
            .ub_addr = lw.sw_up.b,
            .tile_expert_addr = self.dAddr(self.sl.moe_tile_expert),
            .tile_count_addr = self.dAddr(self.sl.moe_tile_count),
            .tile_sk_addr = self.dAddr(self.sl.moe_tile_sk),
            .num_tiles_addr = self.dAddr(self.sl.moe_num_tiles),
            .out_addr = self.dAddr(self.sl.moe_mid),
            .H = MOE_INTER,
            .K = DIM,
            .table_addr = lw.expert_table_va,
            .num_experts = tiered_num_experts,
        };
        try sink.dispatch(&self.kernels.moe_gate_up_gemm, .{ (MOE_INTER + 63) / 64, max_tiles, 1 }, .{ 128, 1, 1 }, &gu_g);
        sink.barrier();

        const dn_g = kabi.Qwen4MoeDownGemmArgs{
            .mid_addr = self.dAddr(self.sl.moe_mid),
            .w_addr = lw.sw_down.w,
            .s_addr = lw.sw_down.s,
            .b_addr = lw.sw_down.b,
            .tile_expert_addr = self.dAddr(self.sl.moe_tile_expert),
            .tile_count_addr = self.dAddr(self.sl.moe_tile_count),
            .tile_sk_addr = self.dAddr(self.sl.moe_tile_sk),
            .num_tiles_addr = self.dAddr(self.sl.moe_num_tiles),
            .out_addr = self.dAddr(self.sl.moe_out),
            .M = DIM,
            .K = MOE_INTER,
            .table_addr = lw.expert_table_va,
            .num_experts = tiered_num_experts,
        };
        try sink.dispatch(&self.kernels.moe_down_gemm, .{ (DIM + 127) / 128, max_tiles, 1 }, .{ 256, 1, 1 }, &dn_g);
        sink.barrier();

        const comb = sabi.Qwen4MoeCombineArgs{
            .moe_out_addr = self.dAddr(self.sl.moe_out),
            .rw_addr = self.dAddr(self.sl.top8_w),
            .sh_out_addr = self.dAddr(self.sl.sh_out),
            .sh_egate_addr = self.dAddr(self.sl.sh_egate),
            .hc_inject_addr = self.dAddr(self.sl.hc_inject),
            .hyper_addr = hyper_addr,
            .M = DIM,
        };
        try sink.dispatch(&self.kernels.moe_combine_s, .{ (DIM + 255) / 256, S, 1 }, .{ 256, 1, 1 }, &comb);
        sink.barrier();
        return;
    }
    try recordRouterAndShared(self, sink, lw, self.dAddr(self.sl.top8_idx), S, false);

    // Stage 2 (4->3 stage fusion!): MoE Gate/Up + Shared Down run concurrently!
    const gu = sabi.Qwen4MoeGateUpArgs{
        .x_addr = self.dAddr(self.sl.mixed),
        .gw_addr = lw.sw_gate.w,
        .gs_addr = lw.sw_gate.s,
        .gb_addr = lw.sw_gate.b,
        .uw_addr = lw.sw_up.w,
        .us_addr = lw.sw_up.s,
        .ub_addr = lw.sw_up.b,
        .idx_addr = self.dAddr(self.sl.top8_idx),
        .out_addr = self.dAddr(self.sl.moe_mid),
        .H = MOE_INTER,
        .K = DIM,
        .top_k = TOP_K,
        .group_size = 64,
    };
    if (S >= 2 and S <= 8) {
        try sink.dispatch(&self.kernels.moe_gate_up_s2, .{ MOE_INTER / 4, S * TOP_K, 1 }, .{ 128, 1, 1 }, &gu);
    } else {
        try sink.dispatch(&self.kernels.moe_gate_up, .{ MOE_INTER / 4, TOP_K, S }, .{ 128, 1, 1 }, &gu);
    }
    try recordQmm8(self, sink, lw.sh_down, self.dAddr(self.sl.sh_mid), self.dAddr(self.sl.sh_out), 0, DIM, SHARED_INTER, 128, S, 0);
    sink.barrier();

    if (S >= 2 and S <= 8) {
        const dnf2 = kabi.Qwen4MoeDownFusedS2Args{
            .mid_addr = self.dAddr(self.sl.moe_mid),
            .w_addr = lw.sw_down.w,
            .s_addr = lw.sw_down.s,
            .b_addr = lw.sw_down.b,
            .idx_addr = self.dAddr(self.sl.top8_idx),
            .rw_addr = self.dAddr(self.sl.top8_w),
            .sh_out_addr = self.dAddr(self.sl.sh_out),
            .sh_egate_addr = self.dAddr(self.sl.sh_egate),
            .hc_inject_addr = self.dAddr(self.sl.hc_inject),
            .hyper_addr = hyper_addr,
            .M = DIM,
            .K = MOE_INTER,
            .S = S,
        };
        try sink.dispatch(&self.kernels.moe_down_fused_s2, .{ DIM / 4, 1, 1 }, .{ 128, 1, 1 }, &dnf2);
    } else {
        const dnf = sabi.Qwen4MoeDownFusedArgs{
            .mid_addr = self.dAddr(self.sl.moe_mid),
            .w_addr = lw.sw_down.w,
            .s_addr = lw.sw_down.s,
            .b_addr = lw.sw_down.b,
            .idx_addr = self.dAddr(self.sl.top8_idx),
            .rw_addr = self.dAddr(self.sl.top8_w),
            .sh_out_addr = self.dAddr(self.sl.sh_out),
            .sh_egate_addr = self.dAddr(self.sl.sh_egate),
            .hc_inject_addr = self.dAddr(self.sl.hc_inject),
            .hyper_addr = hyper_addr,
            .M = DIM,
            .K = MOE_INTER,
        };
        try sink.dispatch(&self.kernels.moe_down_fused, .{ DIM / 4, S, 1 }, .{ 128, 1, 1 }, &dnf);
    }
    sink.barrier();
}

pub fn recordMtpStep(
    self: *const Qwen4Nv,
    sink: *DispatchSink,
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
    // 1. Embed affine8 (tile_count=1) -> ple_emb_vram[S, 2048]
    const emb = sabi.Qwen4EmbedAffine8Args{
        .w_addr = self.embed_tokens.w,
        .s_addr = self.embed_tokens.s,
        .b_addr = self.embed_tokens.b,
        .out_bf16 = self.dAddr(self.sl.ple_emb_vram),
        .tok_ids_addr = tok_ids_addr,
        .tok_id = 0,
        .dim = DIM,
        .group_size = 64,
        .tile_count = 1,
    };
    try sink.dispatch(&self.kernels.embed_affine8, .{ S, 1, 1 }, .{ 256, 1, 1 }, &emb);
    sink.barrier();

    // 2. Concurrent pre_fc_norm_embedding & pre_fc_norm_hidden
    const ne = sabi.Qwen4MtpPrepArgs{ .a_addr = self.dAddr(self.sl.ple_emb_vram), .b_addr = mtp.pre_fc_norm_embedding, .c_addr = self.dAddr(self.sl.ple_val), .dim = DIM, .eps = RMS_EPS, .mode = 0 };
    const nh = sabi.Qwen4MtpPrepArgs{ .a_addr = hidden_in_addr, .b_addr = mtp.pre_fc_norm_hidden, .c_addr = self.dAddr(self.sl.hc_normed), .dim = HC_DIM, .eps = RMS_EPS, .mode = 0 };
    try sink.dispatch(&self.kernels.mtp_prep, .{ S, 1, 1 }, .{ 256, 1, 1 }, &ne);
    try sink.dispatch(&self.kernels.mtp_prep, .{ S, 1, 1 }, .{ 256, 1, 1 }, &nh);
    sink.barrier();

    // 3. Concurrent fc_embedding (S rows) & fc_hidden (S * 4 stream rows)
    try recordQmm8(self, sink, mtp.fc_embedding, self.dAddr(self.sl.ple_val), self.dAddr(self.sl.block_out), 0, DIM, DIM, 64, S, 0);
    try recordQmm8(self, sink, mtp.fc_hidden, self.dAddr(self.sl.hc_normed), self.dAddr(self.sl.ple_key), 0, DIM, DIM, 64, S * HC_COUNT, 0);
    sink.barrier();

    // 4. Unit-weight combine into 4 HC streams -> sl.hyper[S, 8192]
    const cb = sabi.Qwen4MtpPrepArgs{ .a_addr = self.dAddr(self.sl.ple_key), .b_addr = self.dAddr(self.sl.block_out), .c_addr = self.dAddr(self.sl.hyper), .dim = DIM, .eps = RMS_EPS, .mode = 1 };
    try sink.dispatch(&self.kernels.mtp_prep, .{ DIM / 256, S, 1 }, .{ 256, 1, 1 }, &cb);
    sink.barrier();

    // 5. MTP Full-Attention layer (mtp.layers.0)
    const lw = mtp.layer;
    const ac = self.mtp_kv_cache;
    try recordHcMix(self, sink, lw.attn_hc, self.dAddr(self.sl.hyper), S);
    if (compute_logits) {
        try recordQmm8(self, sink, lw.q_proj, self.dAddr(self.sl.mixed), self.dAddr(self.sl.attn_qg), 0, ATTN_QG_DIM, DIM, 64, S, 0);
    }
    try recordQmm8(self, sink, lw.k_proj, self.dAddr(self.sl.mixed), self.dAddr(self.sl.attn_k), 0, ATTN_KV_DIM, DIM, 64, S, 0);
    try recordQmm8(self, sink, lw.v_proj, self.dAddr(self.sl.mixed), self.dAddr(self.sl.attn_v), 0, ATTN_KV_DIM, DIM, 64, S, 0);
    sink.barrier();

    try recordAttnQkRope(
        self,
        sink,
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
    sink.barrier();

    if (!compute_logits) return;

    // Only the LAST token (S - 1) needs SDPA, o_proj, MoE, final_mixer, LM Head, and Argmax!
    const last_s: u64 = @as(u64, S - 1);
    const last_h_addr = self.dAddr(self.sl.hyper) + last_s * HC_DIM * 2;

    try recordAttnSdpa(
        self,
        sink,
        ac,
        self.dAddr(self.sl.attn_q) + last_s * ATTN_Q_DIM * 2,
        self.dAddr(self.sl.attn_qg) + last_s * ATTN_QG_DIM * 2,
        self.dAddr(self.sl.attn_out),
        pos0 + (S - 1),
        1,
        bk,
        pos_addr_sdpa,
    );
    sink.barrier();

    try recordQmm8(self, sink, lw.o_proj, self.dAddr(self.sl.attn_out), last_h_addr, self.dAddr(self.sl.hc_inject) + last_s * HC_COUNT * 4, DIM, ATTN_Q_DIM, 64, 1, 4);
    sink.barrier();

    try recordHcMix(self, sink, lw.mlp_hc, last_h_addr, 1);
    try recordMoeBlock(self, sink, lw, last_h_addr, 1);

    // 6. Final HC mixer + 6-bit LM head + 2-stage Argmax -> out_tok_addr
    try recordHcMix(self, sink, mtp.final_mixer, last_h_addr, 1);
    const lm = sabi.Qwen4QmmAffine6Args{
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
    try sink.dispatch(&self.kernels.qmm_affine6_s1, .{ (VOCAB + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, &lm);
    sink.barrier();

    const am0 = sabi.Qwen4ArgmaxFastArgs{
        .logits_bf16 = self.dAddr(self.sl.mtp_logits_bf16),
        .part_val_addr = self.dAddr(self.sl.argmax_part_val),
        .part_idx_addr = self.dAddr(self.sl.argmax_part_idx),
        .out_tok_addr = out_tok_addr,
        .out_val_addr = 0,
        .cand_cnt_addr = 0,
        .vocab_size = VOCAB,
        .phase = 0,
    };
    try sink.dispatch(&self.kernels.argmax_fast, .{ 64, 1, 1 }, .{ 256, 1, 1 }, &am0);
    sink.barrier();
    var am1 = am0;
    am1.phase = 1;
    try sink.dispatch(&self.kernels.argmax_fast, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &am1);
}

/// Final HC Mixer + 6-bit LM Head + 2-stage Argmax + CandCompact (`head_s` = 1 or 2).
/// When `for_spec_mtp` is true (`head_s == 2`), snapshots trunk `hyper[0..2]` concurrently
/// with LM Head and emits `mk_toks` concurrently with `cand_compact`.
pub fn recordLmHeadAndArgmax(
    self: *const Qwen4Nv,
    sink: *DispatchSink,
    hyper_addr: u64,
    head_s: u32,
    for_spec_mtp: bool,
) !void {
    try recordHcMix(self, sink, self.final_mixer, hyper_addr, head_s);

    const lm = sabi.Qwen4QmmAffine6Args{
        .x_addr = self.dAddr(self.sl.mixed),
        .w_addr = self.lm_head.w,
        .s_addr = self.lm_head.s,
        .b_addr = self.lm_head.b,
        .y_addr = self.dAddr(self.sl.logits_bf16),
        .M = VOCAB,
        .K = DIM,
        .group_size = 64,
        .S = head_s,
    };
    const lm_kern = if (head_s == 2) &self.kernels.qmm_affine6_s2 else &self.kernels.qmm_affine6_s1;
    try sink.dispatch(lm_kern, .{ (VOCAB + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, &lm);

    if (for_spec_mtp) {
        // Concurrently with LM Head, snapshot trunk hyper[0..2] -> mtp_hidden_in[0..2] (0.000 ms extra!)
        const cp_h = sabi.Qwen4MtpPrepArgs{
            .a_addr = hyper_addr,
            .b_addr = 0,
            .c_addr = self.dAddr(self.sl.mtp_hidden_in),
            .dim = HC_DIM * 2,
            .eps = 0.0,
            .mode = 2,
        };
        try sink.dispatch(&self.kernels.mtp_prep, .{ (HC_DIM * 2) / 256, 1, 1 }, .{ 256, 1, 1 }, &cp_h);
    }
    sink.barrier();

    const am0 = sabi.Qwen4ArgmaxFastArgs{
        .logits_bf16 = self.dAddr(self.sl.logits_bf16),
        .part_val_addr = self.dAddr(self.sl.argmax_part_val),
        .part_idx_addr = self.dAddr(self.sl.argmax_part_idx),
        .out_tok_addr = self.ioAddr(self.io_layout.out_tok),
        .out_val_addr = self.ioAddr(self.io_layout.out_val),
        .cand_cnt_addr = self.ioAddr(self.io_layout.cand_cnt),
        .vocab_size = VOCAB,
        .phase = 0,
    };
    try sink.dispatch(&self.kernels.argmax_fast, .{ 64, head_s, 1 }, .{ 256, 1, 1 }, &am0);
    sink.barrier();
    var am1 = am0;
    am1.phase = 1;
    try sink.dispatch(&self.kernels.argmax_fast, .{ 1, head_s, 1 }, .{ 256, 1, 1 }, &am1);
    sink.sysBarrier();

    if (for_spec_mtp) {
        const mk_toks = sabi.Qwen4MtpPrepArgs{
            .a_addr = self.ioAddr(self.io_layout.tok_ids),
            .b_addr = self.ioAddr(self.io_layout.out_tok),
            .c_addr = self.dAddr(self.sl.mtp_spec_toks),
            .dim = 2,
            .eps = 0.0,
            .mode = 3,
        };
        try sink.dispatch(&self.kernels.mtp_prep, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &mk_toks);
    }

    const cc = sabi.Qwen4CandCompactArgs{
        .logits_bf16 = self.dAddr(self.sl.logits_bf16),
        .out_val_addr = self.ioAddr(self.io_layout.out_val),
        .cand_cnt_addr = self.ioAddr(self.io_layout.cand_cnt),
        .cand_ids_addr = self.ioAddr(self.io_layout.cand_ids),
        .cand_vals_addr = self.ioAddr(self.io_layout.cand_vals),
        .vocab_size = VOCAB,
        .max_cands = MAX_CANDS,
        .delta = 0.0,
        .delta_addr = self.ioAddr(self.io_layout.cand_delta),
    };
    try sink.dispatch(&self.kernels.cand_compact, .{ 64, head_s, 1 }, .{ 256, 1, 1 }, &cc);
    if (for_spec_mtp) sink.sysBarrier();
}

pub fn recordForward(
    self: *const Qwen4Nv,
    sink: *DispatchSink,
    S: u32,
    bk: usize,
    gdn_bank: u1,
    compute_logits: bool,
    spec_verify_mtp: bool,
) !void {
    const pos_ctrl_addr = self.ioAddr(self.io_layout.step_ctrl);
    const mtp_pos_qk_addr = pos_ctrl_addr + 64;
    const mtp_pos_sdpa_addr = pos_ctrl_addr + 128;

    // 1. Embed affine8 (g=64) + 4x HC tile -> hyper[S, 8192] AND stage ple_emb into VRAM!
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
    try sink.dispatch(&self.kernels.embed_affine8, .{ S, 1, 1 }, .{ 256, 1, 1 }, &emb);
    sink.barrier();

    // 2. All 40 decoder layers
    for (0..NUM_LAYERS) |l| {
        try recordLayerPreMoe(self, sink, l, S, bk, gdn_bank, spec_verify_mtp);
        try recordMoeBlock(self, sink, self.layers[l], self.dAddr(self.sl.hyper), S);
    }

    if (!compute_logits) return;

    if (spec_verify_mtp and S == 2) {
        // 3a. Fused S=2 Verify + Speculative MTP Draft 1 (ONE SINGLE SUBMIT!)
        try recordLmHeadAndArgmax(self, sink, self.dAddr(self.sl.hyper), 2, true);
        if (self.mtp) |mtp| {
            try recordMtpStep(
                self,
                sink,
                mtp,
                self.dAddr(self.sl.mtp_spec_toks),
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

    // 3b. Plain S=1 (or last-token prefill) Final HC Mixer + 6-bit LM Head + 2-stage Argmax
    const last_hyper_addr = self.dAddr(self.sl.hyper) + @as(u64, S - 1) * HC_DIM * 2;
    try recordLmHeadAndArgmax(self, sink, last_hyper_addr, 1, false);
}

pub fn recordLayerPreMoe(
    self: *const Qwen4Nv,
    sink: *DispatchSink,
    l: usize,
    S: u32,
    bk: usize,
    gdn_bank: u1,
    spec_verify_mtp: bool,
) !void {
    const pos_ctrl_addr = self.ioAddr(self.io_layout.step_ctrl);
    const alt_bank: u1 = gdn_bank ^ 1;
    const lw = self.layers[l];

    if (lw.has_ple) {
        try recordQmm8(self, sink, self.ple.key_proj, self.dAddr(self.sl.ple_emb_vram), self.dAddr(self.sl.ple_key), 0, HC_DIM, DIM, 64, S, 0);
        try recordQmm8(self, sink, self.ple.value_proj, self.dAddr(self.sl.ple_emb_vram), self.dAddr(self.sl.ple_val), 0, DIM, DIM, 64, S, 0);
        sink.barrier();

        const pg = sabi.Qwen4PlePostArgs{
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
        try sink.dispatch(&self.kernels.ple_gate, .{ HC_COUNT, S, 1 }, .{ 256, 1, 1 }, &pg);
        sink.barrier();

        const pc = sabi.Qwen4PlePostArgs{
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
        try sink.dispatch(&self.kernels.ple_conv, .{ (HC_DIM + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, &pc);
        sink.barrier();
    }

    // A. Attention / GDN Hyper-Connection Mix
    try recordHcMix(self, sink, lw.attn_hc, self.dAddr(self.sl.hyper), S);

    // B. Token Mixer (GDN or FullAttention)
    if (!lw.is_full_attn) {
        const gc = self.gdn_caches[lw.gdn_idx];
        const qkv_silu_addr = if (spec_verify_mtp) gc.spec_qkv_addr else self.dAddr(self.sl.gdn_qkv_silu);
        const a_addr = if (spec_verify_mtp) gc.spec_a_addr else self.dAddr(self.sl.gdn_a);
        const b_addr = if (spec_verify_mtp) gc.spec_b_addr else self.dAddr(self.sl.gdn_b);

        const fuse_gdn_norm = (S <= 16);
        try recordQmm8(self, sink, lw.in_proj_qkv, self.dAddr(self.sl.mixed), self.dAddr(self.sl.gdn_qkv), 0, GDN_CONV_DIM, DIM, 64, S, 0);
        if (fuse_gdn_norm) {
            try recordQmm8(self, sink, lw.in_proj_z, self.dAddr(self.sl.mixed), self.dAddr(self.sl.gdn_z), 0, GDN_VAL_DIM, DIM, 64, S, 0);
        }
        try recordQmm8(self, sink, lw.in_proj_a, self.dAddr(self.sl.mixed), a_addr, 0, GDN_NV, DIM, 64, S, 0);
        try recordQmm8(self, sink, lw.in_proj_b, self.dAddr(self.sl.mixed), b_addr, 0, GDN_NV, DIM, 64, S, 0);
        sink.barrier();

        const cv = sabi.Qwen4GdnConvArgs{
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
        try sink.dispatch(&self.kernels.gdn_conv, .{ 64, 1, 1 }, .{ 128, 1, 1 }, &cv);
        sink.barrier();

        const cur_st = self.gdnStateAddrFor(gc, gdn_bank);
        const out_st = if (spec_verify_mtp) self.gdnStateAddrFor(gc, alt_bank) else cur_st;
        const dl = sabi.Qwen4GdnDeltaArgs{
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
            .flags = if (fuse_gdn_norm) 7 else 3,
            .eps = RMS_EPS,
        };
        try sink.dispatch(&self.kernels.gdn_delta, .{ GDN_DV / 16, GDN_NV, 1 }, .{ 128, 1, 1 }, &dl);
        if (!fuse_gdn_norm) {
            try recordQmm8(self, sink, lw.in_proj_z, self.dAddr(self.sl.mixed), self.dAddr(self.sl.gdn_z), 0, GDN_VAL_DIM, DIM, 64, S, 0);
        }
        sink.barrier();

        if (!fuse_gdn_norm) {
            const rn = sabi.Qwen4RmsNormGatedArgs{
                .x_addr = self.dAddr(self.sl.gdn_y),
                .z_addr = self.dAddr(self.sl.gdn_z),
                .w_addr = lw.gdn_norm_w,
                .out_addr = self.dAddr(self.sl.gdn_norm_out),
                .eps = RMS_EPS,
            };
            try sink.dispatch(&self.kernels.rmsnorm_gated, .{ GDN_NV, S, 1 }, .{ 32, 1, 1 }, &rn);
            sink.barrier();
        }

        try recordQmm8(self, sink, lw.out_proj_gdn, self.dAddr(self.sl.gdn_norm_out), self.dAddr(self.sl.hyper), self.dAddr(self.sl.hc_inject), DIM, GDN_VAL_DIM, 64, S, 4);
        sink.barrier();
    } else {
        const ac = self.attn_caches[lw.attn_idx];
        try recordQmm8(self, sink, lw.q_proj, self.dAddr(self.sl.mixed), self.dAddr(self.sl.attn_qg), 0, ATTN_QG_DIM, DIM, 64, S, 0);
        try recordQmm8(self, sink, lw.k_proj, self.dAddr(self.sl.mixed), self.dAddr(self.sl.attn_k), 0, ATTN_KV_DIM, DIM, 64, S, 0);
        try recordQmm8(self, sink, lw.v_proj, self.dAddr(self.sl.mixed), self.dAddr(self.sl.attn_v), 0, ATTN_KV_DIM, DIM, 64, S, 0);
        sink.barrier();

        try recordAttnQkRope(self, sink, ac, self.dAddr(self.sl.attn_qg), self.dAddr(self.sl.attn_k), self.dAddr(self.sl.attn_v), lw.q_norm, lw.k_norm, self.dAddr(self.sl.attn_q), 0, S, pos_ctrl_addr);
        sink.barrier();

        try recordAttnSdpa(self, sink, ac, self.dAddr(self.sl.attn_q), self.dAddr(self.sl.attn_qg), self.dAddr(self.sl.attn_out), 0, S, bk, pos_ctrl_addr);
        sink.barrier();

        try recordQmm8(self, sink, lw.o_proj, self.dAddr(self.sl.attn_out), self.dAddr(self.sl.hyper), self.dAddr(self.sl.hc_inject), DIM, ATTN_Q_DIM, 64, S, 4);
        sink.barrier();
    }

    // C. MLP Hyper-Connection Mix
    try recordHcMix(self, sink, lw.mlp_hc, self.dAddr(self.sl.hyper), S);
}

pub fn recordPrefillMtpObserve(
    self: *const Qwen4Nv,
    sink: *DispatchSink,
    S: u32,
    is_first: bool,
    bk: usize,
    is_last: bool,
    mtp_pos_addr: u64,
) !void {
    if (is_last) {
        sink.sysBarrier(); // Ensure argmax/cand_compact host-visible writes flush before MTP observe!
    } else {
        sink.barrier();
    }
    if (!is_first) {
        const cp_tail = sabi.Qwen4MtpPrepArgs{
            .a_addr = self.dAddr(self.sl.mtp_prev_tail),
            .b_addr = 0,
            .c_addr = self.dAddr(self.sl.mtp_hidden_in),
            .dim = HC_DIM,
            .eps = 0.0,
            .mode = 2,
        };
        try sink.dispatch(&self.kernels.mtp_prep, .{ HC_DIM / 256, 1, 1 }, .{ 256, 1, 1 }, &cp_tail);
    }
    if (S > 1) {
        const shift: u64 = if (!is_first) 1 else 0;
        const cp_mid = sabi.Qwen4MtpPrepArgs{
            .a_addr = self.dAddr(self.sl.hyper),
            .b_addr = 0,
            .c_addr = self.dAddr(self.sl.mtp_hidden_in) + shift * HC_DIM * 2,
            .dim = HC_DIM * (S - 1),
            .eps = 0.0,
            .mode = 2,
        };
        try sink.dispatch(&self.kernels.mtp_prep, .{ (HC_DIM * (S - 1)) / 256, 1, 1 }, .{ 256, 1, 1 }, &cp_mid);
    }
    sink.barrier();
    const cp_save = sabi.Qwen4MtpPrepArgs{
        .a_addr = self.dAddr(self.sl.hyper) + @as(u64, S - 1) * HC_DIM * 2,
        .b_addr = 0,
        .c_addr = self.dAddr(self.sl.mtp_prev_tail),
        .dim = HC_DIM,
        .eps = 0.0,
        .mode = 2,
    };
    try sink.dispatch(&self.kernels.mtp_prep, .{ HC_DIM / 256, 1, 1 }, .{ 256, 1, 1 }, &cp_save);

    const obs_count: u32 = if (is_first) (S - 1) else S;
    if (obs_count > 0) {
        const obs_tok_addr = self.ioAddr(self.io_layout.tok_ids) + (if (is_first) @as(u64, 4) else @as(u64, 0));
        try recordMtpStep(
            self,
            sink,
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
