//! Bare-Metal NVIDIA (`sm_86`/`sm_120`) Mistral 5 Nano Types, Kernels, Layouts, Pattern Parser & DispatchSink.

const std = @import("std");
const hal = @import("../../hal/device.zig");
const kabi = @import("../../kernels/abi.zig");
const nv_reg = @import("../../kernels/nv/registry.zig");
const weights_mod = @import("../../weights.zig");

pub const DIM: u32 = 3072;
pub const NUM_STREAMS: u32 = 3;
pub const DENSE_FFN_INTER: u32 = 12288;

pub const GDP_NH: u32 = 24;
pub const GDP_DK: u32 = 128;
pub const GDP_DV: u32 = 64;
pub const GDP_R: u32 = 3;
pub const GDP_Q_DIM: u32 = GDP_NH * GDP_DK; // 3072
pub const GDP_K_DIM: u32 = GDP_NH * GDP_R * GDP_DK; // 9216
pub const GDP_V_DIM: u32 = GDP_NH * GDP_R * GDP_DV; // 4608
pub const GDP_O_DIM: u32 = GDP_NH * GDP_DV; // 1536
pub const GDP_BETA_DIM: u32 = GDP_NH * GDP_R; // 72

pub const MQA_NH: u32 = 16;
pub const MQA_NKV: u32 = 1;
pub const MQA_HD: u32 = 256;
pub const MQA_Q_DIM: u32 = MQA_NH * MQA_HD; // 4096
pub const MQA_KV_DIM: u32 = MQA_NKV * MQA_HD; // 256

pub const DSA_NH: u32 = 4;
pub const DSA_HD: u32 = 128;
pub const DSA_Q_DIM: u32 = DSA_NH * DSA_HD; // 512
pub const DSA_TOPK: u32 = 2048;
pub const DSA_NORM_EPS: f32 = 1e-6;

pub const MOE_NUM_EXPERTS: u32 = 512;
pub const MOE_TOP_K: u32 = 10;
pub const MOE_LATENT: u32 = 768;
pub const MOE_INTER: u32 = 4096;
pub const MOE_SHARED_INTER: u32 = 4096;
pub const MOE_ROUTED_SCALE: f32 = 3.16;

pub const VOCAB: u32 = 262144;
pub const EOS_TOKEN_ID: u32 = 2; // Tekken v15 </s>
pub const NORM_EPS: f32 = 1e-5;
pub const MAX_FORGET: f32 = 0.1;
pub const MAX_BATCH: u32 = 1024;
pub const DSA_SCORE_BATCH: u32 = 128; // Bounds dsa_scores scratch to 32 MiB even at MAX_BATCH=1024 & max_ctx=65536!
pub const MAX_MOE_TILES: u32 = 832; // Exact provable upper bound for S=1024, top_k=10, TILE_T=32, E=512: (10240+31*512)/32 = 816
comptime {
    std.debug.assert((@as(usize, MAX_BATCH) * MOE_TOP_K + 31 * MOE_NUM_EXPERTS) / 32 <= MAX_MOE_TILES);
}
pub const GEMM_S_MIN: u32 = 8;
pub const MAX_CANDS: u32 = 2048;
pub const MAX_CS_RESCORE: u32 = 16384;

pub const MAX_LAYER_ENTRIES: usize = 48; // Exact for NemoChonk-Nano-95B: 44
pub const MAX_GDP_LAYERS: usize = 36; // Exact: 32
pub const MAX_MQA_LAYERS: usize = 12; // Exact: 8
pub const MAX_MOE_LAYERS: usize = 28; // Exact: 28

pub const STEP_TIMEOUT_NS: u64 = 120_000_000_000;

pub const InitOptions = struct {
    max_ctx: u32 = 16384,
    vram_budget_mb: u64 = 0, // 0 = auto (all free VRAM minus reserve)
    hybrid_moe: bool = true, // Overlap VRAM hot experts (GPU) with RAM cold experts (CPU AVX2)
    cpu_threads: usize = 0, // 0 = auto (capped at 16 on hybrid CPUs)
    enable_dma_promote: bool = true,
    fp8_dense: bool = true, // On-load block-32 FP8 E4M3FN dense quantization (~3.5 GiB VRAM saved!)
    use_mtp: bool = false, // Load native mtp_layers.0 + 3-bank GDP for S=2 lossless speculative decoding!
};

pub const StepTiming = struct {
    token_id: u32,
    elapsed_ns: u64,
    pos_after: u32,
};

pub const MtpVerifyResult = struct {
    accepted: bool,
    tok0: u32,
    tok1: u32,
    next_draft: u32,
    elapsed_ns: u64,
    pos_after: u32,
};

pub const ProfileStats = struct {
    dec_tokens: u64 = 0,
    dec_pre_wait_ns: u64 = 0,
    dec_cpu_cold_ns: u64 = 0,
    dec_tail_wait_ns: u64 = 0,
    dec_promote_ns: u64 = 0,
    dec_cold_hist: [MOE_TOP_K + 1]u64 = .{0} ** (MOE_TOP_K + 1),
    mtp_steps: u64 = 0,
    mtp_accepted: u64 = 0,
    mtp_draft_ns: u64 = 0,

    pref_chunks: u64 = 0,
    pref_tokens: u64 = 0,
    pref_gdp_ns: u64 = 0,
    pref_mqa_ns: u64 = 0,
    pref_dense_ffn_ns: u64 = 0,
    pref_moe_pre_ns: u64 = 0,
    pref_moe_shared_ns: u64 = 0,
    pref_moe_group_ns: u64 = 0,
    pref_moe_w1_ns: u64 = 0,
    pref_moe_w2_ns: u64 = 0,
    pref_moe_post_ns: u64 = 0,
    pref_lm_ns: u64 = 0,

    pub fn printReport(self: *const ProfileStats) void {
        if (self.pref_chunks > 0) {
            const ptok = @as(f64, @floatFromInt(@max(self.pref_tokens, 1)));
            const tot_ns = self.pref_gdp_ns + self.pref_mqa_ns + self.pref_dense_ffn_ns +
                self.pref_moe_pre_ns + self.pref_moe_shared_ns + self.pref_moe_group_ns +
                self.pref_moe_w1_ns + self.pref_moe_w2_ns + self.pref_moe_post_ns + self.pref_lm_ns;
            const tot_ms = @as(f64, @floatFromInt(tot_ns)) / 1e6;
            std.debug.print(
                "\n[PROFILE PREFILL] chunks={d} tok={d} sum={d:.1}ms ({d:.1} tok/s):\n" ++
                    "  gdp_mixer={d:.1}ms  mqa_mixer={d:.1}ms  dense_ffn={d:.1}ms\n" ++
                    "  moe_pre={d:.1}ms  moe_shared={d:.1}ms  moe_group={d:.1}ms\n" ++
                    "  moe_w1_grp={d:.1}ms  moe_w2_grp={d:.1}ms  moe_post={d:.1}ms  lm={d:.1}ms\n",
                .{
                    self.pref_chunks,
                    self.pref_tokens,
                    tot_ms,
                    ptok / (@as(f64, @floatFromInt(@max(tot_ns, 1))) / 1e9),
                    @as(f64, @floatFromInt(self.pref_gdp_ns)) / 1e6,
                    @as(f64, @floatFromInt(self.pref_mqa_ns)) / 1e6,
                    @as(f64, @floatFromInt(self.pref_dense_ffn_ns)) / 1e6,
                    @as(f64, @floatFromInt(self.pref_moe_pre_ns)) / 1e6,
                    @as(f64, @floatFromInt(self.pref_moe_shared_ns)) / 1e6,
                    @as(f64, @floatFromInt(self.pref_moe_group_ns)) / 1e6,
                    @as(f64, @floatFromInt(self.pref_moe_w1_ns)) / 1e6,
                    @as(f64, @floatFromInt(self.pref_moe_w2_ns)) / 1e6,
                    @as(f64, @floatFromInt(self.pref_moe_post_ns)) / 1e6,
                    @as(f64, @floatFromInt(self.pref_lm_ns)) / 1e6,
                },
            );
        }
        if (self.dec_tokens > 0) {
            const n = @as(f64, @floatFromInt(self.dec_tokens));
            const pre_ms = @as(f64, @floatFromInt(self.dec_pre_wait_ns)) / (n * 1e6);
            const cpu_ms = @as(f64, @floatFromInt(self.dec_cpu_cold_ns)) / (n * 1e6);
            const tail_ms = @as(f64, @floatFromInt(self.dec_tail_wait_ns)) / (n * 1e6);
            const pro_ms = @as(f64, @floatFromInt(self.dec_promote_ns)) / (n * 1e6);
            std.debug.print(
                "[PROFILE DECODE] tokens={d} avg/tok: pre_wait={d:.3}ms  cpu_cold={d:.3}ms  tail_wait={d:.3}ms  promote={d:.3}ms  sum={d:.3}ms\n  cold_cnt hist (0..10):",
                .{ self.dec_tokens, pre_ms, cpu_ms, tail_ms, pro_ms, pre_ms + cpu_ms + tail_ms + pro_ms },
            );
            for (0..MOE_TOP_K + 1) |c| {
                std.debug.print(" {d}:{d}", .{ c, self.dec_cold_hist[c] });
            }
            std.debug.print("\n", .{});
        }
        if (self.mtp_steps > 0) {
            const ms = @as(f64, @floatFromInt(self.mtp_steps));
            const acc_pct = 100.0 * @as(f64, @floatFromInt(self.mtp_accepted)) / ms;
            const draft_ms = @as(f64, @floatFromInt(self.mtp_draft_ns)) / (ms * 1e6);
            std.debug.print(
                "[PROFILE MTP] steps={d} accepted={d} ({d:.1}%) avg_draft={d:.3}ms/step\n",
                .{ self.mtp_steps, self.mtp_accepted, acc_pct, draft_ms },
            );
        }
    }
};

pub const LayerKind = enum {
    gdp_only,
    dense_ffn_only,
    gdp_moe,
    mqa_moe,
};

pub const LayerDesc = struct {
    st_layer: u32,
    kind: LayerKind,
    gdp_idx: i16 = -1,
    mqa_idx: i16 = -1,
    moe_idx: i16 = -1,
};

pub const DenseLinear = struct {
    w: u64 = 0,
    s: u64 = 0, // Non-zero => block-32 FP8 E4M3FN + UE8M0; 0 => native BF16

    pub fn fromTensor(t: weights_mod.TensorGpu) DenseLinear {
        return .{ .w = t.addr, .s = t.scale_addr };
    }

    pub fn fromTensorChecked(t: weights_mod.TensorGpu, out_dim: u64, in_dim: u64) !DenseLinear {
        const elems = out_dim * in_dim;
        if (t.scale_addr != 0) {
            const expected_packed = std.mem.alignForward(u64, elems, 256) + (elems >> 5);
            if (t.bytes != expected_packed) return error.InvalidTensorDtypeOrSize;
        } else {
            if (!std.mem.eql(u8, t.dtype, "BF16") or t.bytes != elems * 2) return error.InvalidTensorDtypeOrSize;
        }
        return .{ .w = t.addr, .s = t.scale_addr };
    }
};

pub fn requireBf16Addr(t: weights_mod.TensorGpu, elems: u64) !u64 {
    if (!std.mem.eql(u8, t.dtype, "BF16") or t.bytes != elems * 2) return error.InvalidTensorDtypeOrSize;
    return t.addr;
}

pub const WideReadCoeff = struct {
    r: [3]f32 = .{ 0.0, 0.0, 0.0 },
};

pub const WideWriteCoeff = struct {
    w: [3]f32 = .{ 0.0, 0.0, 0.0 },
    ret: [3]f32 = .{ 1.0, 1.0, 1.0 },
};

pub const GdpWeights = struct {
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

pub const MqaWeights = struct {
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

pub const DenseFfnWeights = struct {
    w1: DenseLinear = .{},
    w2: DenseLinear = .{},
};

pub const MoeWeights = struct {
    shortcut_norm: u64 = 0,
    shortcut_read: WideReadCoeff = .{},
    gate_w: DenseLinear = .{},
    router_biases: u64 = 0,
    down_proj: DenseLinear = .{},
    up_proj: DenseLinear = .{},
    routed_norm: u64 = 0,
    sh_w1: DenseLinear = .{},
    sh_w2: DenseLinear = .{},
    table_va: u64 = 0,
};

pub const LayerWeights = struct {
    desc: LayerDesc,
    attn_norm: u64 = 0,
    attn_read: WideReadCoeff = .{},
    attn_write: WideWriteCoeff = .{},
    gdp: GdpWeights = .{},
    mqa: MqaWeights = .{},

    ffn_norm: u64 = 0,
    ffn_read: WideReadCoeff = .{},
    ffn_write: WideWriteCoeff = .{},
    dense_ffn: DenseFfnWeights = .{},
    moe: MoeWeights = .{},
};

pub const MtpWeights = struct {
    norm_e: u64 = 0,
    norm_h: u64 = 0,
    eh_linear: DenseLinear = .{},
    attn_norm: u64 = 0,
    mqa: MqaWeights = .{},
    ffn_norm: u64 = 0,
    moe: MoeWeights = .{},
    final_norm: u64 = 0,
    kv_cache: MqaCachePtrs = .{},
};

pub const Kernels = struct {
    embed_wide: hal.nv_compute.LoadedKernel = .{},
    wide_read_norm: hal.nv_compute.LoadedKernel = .{},
    wide_write: hal.nv_compute.LoadedKernel = .{},
    bf16_gemv: hal.nv_compute.LoadedKernel = .{},
    bf16_gemv_s2: hal.nv_compute.LoadedKernel = .{},
    bf16_gemm: hal.nv_compute.LoadedKernel = .{},
    fp8_gemv: hal.nv_compute.LoadedKernel = .{},
    fp8_gemv_s2: hal.nv_compute.LoadedKernel = .{},
    fp8_gemm: hal.nv_compute.LoadedKernel = .{},
    gdp_conv: hal.nv_compute.LoadedKernel = .{},
    gdp_delta_h3: hal.nv_compute.LoadedKernel = .{},
    gdp_conv_delta_h3_s1: hal.nv_compute.LoadedKernel = .{},
    gdp_conv_delta_h3_s2: hal.nv_compute.LoadedKernel = .{},
    gdp_delta_h3_split: hal.nv_compute.LoadedKernel = .{},
    gdp_onorm: hal.nv_compute.LoadedKernel = .{},
    mtp_mix: hal.nv_compute.LoadedKernel = .{},
    layernorm: hal.nv_compute.LoadedKernel = .{},
    kv_store: hal.nv_compute.LoadedKernel = .{},
    dsa_score: hal.nv_compute.LoadedKernel = .{},
    dsa_topk: hal.nv_compute.LoadedKernel = .{},
    sparse_mqa_sdpa: hal.nv_compute.LoadedKernel = .{},
    moe_router: hal.nv_compute.LoadedKernel = .{},
    moe_group: hal.nv_compute.LoadedKernel = .{},
    mxfp4_moe_w1_tier: hal.nv_compute.LoadedKernel = .{},
    mxfp4_moe_w2_tier: hal.nv_compute.LoadedKernel = .{},
    mxfp4_moe_w1_grouped: hal.nv_compute.LoadedKernel = .{},
    mxfp4_moe_w2_grouped: hal.nv_compute.LoadedKernel = .{},
    moe_combine_s: hal.nv_compute.LoadedKernel = .{},
    wide_write_read_norm: hal.nv_compute.LoadedKernel = .{},
    moe_combine_norm: hal.nv_compute.LoadedKernel = .{},
    moe_group_t32: hal.nv_compute.LoadedKernel = .{},
    mxfp4_moe_w1_grouped_t32: hal.nv_compute.LoadedKernel = .{},
    mxfp4_moe_w2_grouped_t32: hal.nv_compute.LoadedKernel = .{},
    lm_cs_filter: hal.nv_compute.LoadedKernel = .{},
    lm_bf16_rescore: hal.nv_compute.LoadedKernel = .{},
    argmax_f32: hal.nv_compute.LoadedKernel = .{},
    cand_compact_f32: hal.nv_compute.LoadedKernel = .{},

    pub fn loadAll(dev: *hal.Device) !Kernels {
        return nv_reg.loadKernelStruct(Kernels, "m5_", dev);
    }

    pub fn unloadAll(self: *Kernels, dev: *hal.Device) void {
        nv_reg.unloadKernelStruct(self, dev);
    }
};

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
    moe_w2_out: u64 = 0, // BF16 [S, 10, 768] for grouped prefill combine
    tile_expert: u64 = 0,
    tile_count: u64 = 0,
    tile_sk: u64 = 0,
    num_tiles: u64 = 0,
    lat_out: u64 = 0,
    zero_lat: u64 = 0, // Zeroed BF16 [768] for all-cold hybrid merge
    lat_norm: u64 = 0,
    routed_out: u64 = 0,
    dsa_q_norm: u64 = 0,
    dsa_q: u64 = 0,
    dsa_k: u64 = 0,
    dsa_w: u64 = 0,
    dsa_scores: u64 = 0,
    dsa_topk: u64 = 0,
    logits_f32: u64 = 0,
    argmax_part_v: u64 = 0,
    argmax_part_i: u64 = 0,
    cs_x_norm: u64 = 0,
    cs_part_lb: u64 = 0,
    cs_max_lb: u64 = 0,
    cs_rescore_cnt: u64 = 0,
    cs_rescore_ids: u64 = 0,
    cs_rescore_vals: u64 = 0,
    mtp_prev_tail: u64 = 0, // BF16 [DIM]
    mtp_h_save: u64 = 0, // BF16 [2, DIM]
    mtp_eh: u64 = 0, // BF16 [MAX_BATCH, 2*DIM] (aliased in pool_base)
    mtp_x: u64 = 0, // BF16 [MAX_BATCH, DIM] (aliased in pool_base)
    total_bytes: u64 = 0,

    pub fn compute(max_ctx: u32) ScratchLayout {
        var s: ScratchLayout = .{};
        var cur: u64 = 0;
        const B: u64 = MAX_BATCH;
        const take = struct {
            fn f(c: *u64, bytes: u64) u64 {
                const off = c.*;
                c.* = std.mem.alignForward(u64, off + bytes, 256);
                return off;
            }
        }.f;
        // Always-live cross-sublayer buffers (~57 MiB at B=1024)
        s.streams = take(&cur, B * NUM_STREAMS * DIM * 2);
        s.x_norm = take(&cur, B * DIM * 2);
        s.shortcut = take(&cur, B * DIM * 2);
        s.attn_out = take(&cur, B * DIM * 2);
        s.sh_out = take(&cur, B * DIM * 2);
        s.routed_out = take(&cur, B * DIM * 2);
        s.lat_in = take(&cur, B * MOE_LATENT * 2);
        s.moe_idx = take(&cur, B * MOE_TOP_K * 4);
        s.moe_w = take(&cur, B * MOE_TOP_K * 4);
        s.lat_out = take(&cur, B * MOE_LATENT * 4);
        s.zero_lat = take(&cur, @as(u64, MOE_LATENT) * 4);
        s.lat_norm = take(&cur, B * MOE_LATENT * 2);
        s.logits_f32 = take(&cur, 2 * @as(u64, VOCAB) * 4); // 2 slots for S=2 verify!
        s.argmax_part_v = take(&cur, 256 * 4);
        s.argmax_part_i = take(&cur, 256 * 4);
        s.cs_x_norm = take(&cur, 2 * 4);
        s.cs_part_lb = take(&cur, 2 * 256 * 4);
        s.cs_max_lb = take(&cur, 2 * 4);
        s.cs_rescore_cnt = take(&cur, 2 * 4);
        s.cs_rescore_ids = take(&cur, 2 * @as(u64, MAX_CS_RESCORE) * 4);
        s.cs_rescore_vals = take(&cur, 2 * @as(u64, MAX_CS_RESCORE) * 4);
        s.mtp_prev_tail = take(&cur, @as(u64, DIM) * 2);
        s.mtp_h_save = take(&cur, 2 * @as(u64, DIM) * 2);
        s.mtp_x = take(&cur, B * DIM * 2); // Separate from mixer/ffn pool so MTP attention+MoE can use pool freely!

        // Aliased Union Pool: Mixer (GDP / MQA+DSA) vs Dense FFN / MoE temp (NEVER live concurrently!)
        const pool_base = cur;

        var mix_cur = pool_base;
        s.q_buf = take(&mix_cur, B * MQA_Q_DIM * 2);
        s.k_buf = take(&mix_cur, B * GDP_K_DIM * 2);
        s.v_buf = take(&mix_cur, B * GDP_V_DIM * 2);
        s.attn_mid = take(&mix_cur, B * MQA_Q_DIM * 2);

        var gdp_cur = mix_cur;
        s.q_conv = take(&gdp_cur, B * GDP_Q_DIM * 2);
        s.k_conv = take(&gdp_cur, B * GDP_K_DIM * 2);
        s.v_conv = take(&gdp_cur, B * GDP_V_DIM * 2);
        s.z_buf = take(&gdp_cur, B * GDP_O_DIM * 2);
        s.beta_f32 = take(&gdp_cur, B * GDP_BETA_DIM * 4);
        s.decay_f32 = take(&gdp_cur, B * GDP_NH * 4);

        var dsa_cur = mix_cur;
        s.dsa_q_norm = take(&dsa_cur, B * DIM * 2);
        s.dsa_q = take(&dsa_cur, B * DSA_Q_DIM * 2);
        s.dsa_k = take(&dsa_cur, B * DSA_HD * 2);
        s.dsa_w = take(&dsa_cur, B * DSA_NH * 4);
        s.dsa_scores = take(&dsa_cur, @as(u64, DSA_SCORE_BATCH) * @as(u64, max_ctx) * 4);
        s.dsa_topk = take(&dsa_cur, B * DSA_TOPK * 4);

        var ffn_cur = pool_base;
        s.ffn_mid = take(&ffn_cur, B * DENSE_FFN_INTER * 2);
        s.moe_logits = take(&ffn_cur, B * MOE_NUM_EXPERTS * 4);
        s.moe_mid = take(&ffn_cur, B * MOE_TOP_K * MOE_INTER * 2);
        s.moe_w2_out = take(&ffn_cur, B * MOE_TOP_K * MOE_LATENT * 4);
        s.tile_expert = take(&ffn_cur, @as(u64, MAX_MOE_TILES) * 4);
        s.tile_count = take(&ffn_cur, @as(u64, MAX_MOE_TILES) * 4);
        s.tile_sk = take(&ffn_cur, @as(u64, MAX_MOE_TILES) * 32 * 4);
        s.num_tiles = take(&ffn_cur, 4);

        var mtp_cur = pool_base;
        s.mtp_eh = take(&mtp_cur, B * 2 * DIM * 2);

        s.total_bytes = @max(@max(@max(gdp_cur, dsa_cur), ffn_cur), mtp_cur);
        return s;
    }
};

pub const IoLayout = struct {
    tok_ids: u64 = 0,
    cur_pos: u64 = 0,
    out_tok: u64 = 0,
    out_val: u64 = 0,
    cand_cnt: u64 = 0,
    cand_ids: u64 = 0,
    cand_vals: u64 = 0,
    hyb_idx: u64 = 0,
    hyb_w: u64 = 0,
    hyb_lat_in: u64 = 0,
    hyb_cpu_out: u64 = 0,
    lm_delta: u64 = 0,
    lm_overflow: u64 = 0,
    mtp_pos: u64 = 0,
    mtp_draft_tok: u64 = 0,
    mtp_tok_ids: u64 = 0,
    prefill_counts: u64 = 0, // U32 [MAX_MOE_LAYERS, 512] = 56 KiB prefill expert histogram
    total_bytes: u64 = 0,

    pub fn compute() IoLayout {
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
        io.out_tok = take(&cur, 2 * 4);
        io.out_val = take(&cur, 2 * 4);
        io.cand_cnt = take(&cur, 2 * 4);
        io.cand_ids = take(&cur, 2 * @as(u64, MAX_CANDS) * 4);
        io.cand_vals = take(&cur, 2 * @as(u64, MAX_CANDS) * 4);
        io.hyb_idx = take(&cur, 2 * @as(u64, MOE_TOP_K) * 4);
        io.hyb_w = take(&cur, 2 * @as(u64, MOE_TOP_K) * 4);
        io.hyb_lat_in = take(&cur, 2 * @as(u64, MOE_LATENT) * 2);
        io.hyb_cpu_out = take(&cur, 2 * @as(u64, MOE_LATENT) * 4);
        io.lm_delta = take(&cur, 4);
        io.lm_overflow = take(&cur, 2 * 4);
        io.mtp_pos = take(&cur, 4);
        io.mtp_draft_tok = take(&cur, 4);
        io.mtp_tok_ids = take(&cur, @as(u64, MAX_BATCH) * 4);
        io.prefill_counts = take(&cur, @as(u64, MAX_MOE_LAYERS) * MOE_NUM_EXPERTS * 4);
        io.total_bytes = cur;
        return io;
    }
};

pub const GdpCachePtrs = struct {
    state_va: u64 = 0,
    q_conv_va: u64 = 0,
    k_conv_va: u64 = 0,
    v_conv_va: u64 = 0,
};

pub const MqaCachePtrs = struct {
    k_va: u64 = 0,
    v_va: u64 = 0,
    k_idx_va: u64 = 0,
    k_off: u64 = 0,
    v_off: u64 = 0,
    k_idx_off: u64 = 0,
};

pub const DispatchSink = struct {
    dev: *hal.Device,
    graph: ?*hal.nv_replay.NvReplayGraph = null,
    last_comp: hal.completion.Completion = hal.completion.Completion.none,
    pending_ww: ?kabi.M5WideWriteArgs = null,
    pending_ww_S: u32 = 0,

    pub fn dispatch(self: *DispatchSink, kern: *const hal.nv_compute.LoadedKernel, grid: [3]u32, block: [3]u32, args: anytype) !void {
        const bytes = std.mem.asBytes(args);
        if (self.graph) |g| {
            _ = try g.addDispatch(kern, grid, block, bytes, 0);
        } else {
            self.last_comp = try self.dev.dispatchAsync(kern, grid, block, bytes, 0);
        }
    }

    pub fn barrier(self: *DispatchSink) void {
        if (self.graph) |g| g.addBarrier();
    }

    pub fn sysBarrier(self: *DispatchSink) void {
        if (self.graph) |g| g.addSysBarrier();
    }

    pub fn queueWideWrite(self: *DispatchSink, kernels: *const Kernels, ww: kabi.M5WideWriteArgs, S: u32) !void {
        if (self.pending_ww != null) try self.flushWideWrite(kernels);
        self.pending_ww = ww;
        self.pending_ww_S = S;
    }

    pub fn flushWideWrite(self: *DispatchSink, kernels: *const Kernels) !void {
        if (self.pending_ww) |ww| {
            self.pending_ww = null;
            try self.dispatch(&kernels.wide_write, .{ self.pending_ww_S, 1, 1 }, .{ 256, 1, 1 }, &ww);
            self.barrier();
        }
    }

    /// Automatically fuses a pending 3-stream `wide_write` with the next 3-stream `wide_read_norm`
    /// into ONE `m5_wide_write_read_norm` dispatch (-72 launches & -72 barriers/token, 0-ULP exact!).
    pub fn emitWideReadNorm(self: *DispatchSink, kernels: *const Kernels, rn: kabi.M5WideReadNormArgs, S: u32, do_barrier: bool) !void {
        if (self.pending_ww) |ww| {
            if (ww.mode == 0 and rn.num_streams == NUM_STREAMS and rn.in_f32 == 0 and rn.add_f32_addr == 0 and
                ww.streams_addr == rn.streams_addr and ww.dim == rn.dim and self.pending_ww_S == S)
            {
                self.pending_ww = null;
                const fused = kabi.M5WideWriteReadNormArgs{
                    .streams_addr = ww.streams_addr,
                    .update1_addr = ww.update1_addr,
                    .update2_addr = ww.update2_addr,
                    .norm1_w_addr = rn.norm1_w_addr,
                    .out1_addr = rn.out1_addr,
                    .norm2_w_addr = rn.norm2_w_addr,
                    .out2_addr = rn.out2_addr,
                    .w0 = ww.w0,
                    .w1 = ww.w1,
                    .w2 = ww.w2,
                    .ret0 = ww.ret0,
                    .ret1 = ww.ret1,
                    .ret2 = ww.ret2,
                    .r1_0 = rn.r1_0,
                    .r1_1 = rn.r1_1,
                    .r1_2 = rn.r1_2,
                    .r2_0 = rn.r2_0,
                    .r2_1 = rn.r2_1,
                    .r2_2 = rn.r2_2,
                    .eps = rn.eps,
                    .dim = rn.dim,
                };
                try self.dispatch(&kernels.wide_write_read_norm, .{ S, 1, 1 }, .{ 256, 1, 1 }, &fused);
                if (do_barrier) self.barrier();
                return;
            }
            try self.flushWideWrite(kernels);
        }
        try self.dispatch(&kernels.wide_read_norm, .{ S, 1, 1 }, .{ 256, 1, 1 }, &rn);
        if (do_barrier) self.barrier();
    }
};

/// Compact host snapshot of Mistral 5 recurrent GDP state + active Sparse MQA KV/indexer rows.
fn sigmoidF32(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}

fn readHostBf16Vec3(ws: *const weights_mod.WeightStore, name: []const u8) ![3]f32 {
    const t = try ws.require(name);
    if (t.is_vram or t.bytes != 6) return error.UnexpectedScalarTensor;
    const slab = ws.host_slabs.items[t.slab_idx].hostSlice().?;
    const off: usize = @intCast(t.slab_off);
    var out: [3]f32 = undefined;
    for (0..3) |i| {
        const raw = std.mem.readInt(u16, slab[off + i * 2 ..][0..2], .little);
        out[i] = weights_mod.bf16ToF32(raw);
    }
    return out;
}

pub fn readHostBf16Vec24(ws: *const weights_mod.WeightStore, name: []const u8) ![24]f32 {
    const t = try ws.require(name);
    if (t.is_vram or t.bytes != 48) return error.UnexpectedScalarTensor;
    const slab = ws.host_slabs.items[t.slab_idx].hostSlice().?;
    const off: usize = @intCast(t.slab_off);
    var out: [24]f32 = undefined;
    for (0..24) |i| {
        const raw = std.mem.readInt(u16, slab[off + i * 2 ..][0..2], .little);
        out[i] = weights_mod.bf16ToF32(raw);
    }
    return out;
}

pub fn readReadCoeff(ws: *const weights_mod.WeightStore, comptime fmt: []const u8, args: anytype) !WideReadCoeff {
    var buf: [256]u8 = undefined;
    const name = try std.fmt.bufPrint(&buf, fmt, args);
    const v = try readHostBf16Vec3(ws, name);
    return .{ .r = .{ sigmoidF32(v[0]), sigmoidF32(v[1]), sigmoidF32(v[2]) } };
}

pub fn readWriteCoeff(ws: *const weights_mod.WeightStore, comptime prefix_fmt: []const u8, args: anytype) !WideWriteCoeff {
    var pbuf: [200]u8 = undefined;
    const pref = try std.fmt.bufPrint(&pbuf, prefix_fmt, args);
    var wbuf: [256]u8 = undefined;
    var rbuf: [256]u8 = undefined;
    const w_name = try std.fmt.bufPrint(&wbuf, "{s}.writer.write_logit", .{pref});
    const r_name = try std.fmt.bufPrint(&rbuf, "{s}.writer.discount.retention_logit", .{pref});
    const wv = try readHostBf16Vec3(ws, w_name);
    const rv = try readHostBf16Vec3(ws, r_name);
    return .{
        .w = .{ 2.0 * sigmoidF32(wv[0]), 2.0 * sigmoidF32(wv[1]), 2.0 * sigmoidF32(wv[2]) },
        .ret = .{
            1.0 - MAX_FORGET * sigmoidF32(-rv[0]),
            1.0 - MAX_FORGET * sigmoidF32(-rv[1]),
            1.0 - MAX_FORGET * sigmoidF32(-rv[2]),
        },
    };
}

pub fn parseHybridPattern(pattern: []const u8, out_descs: []LayerDesc, out_moe_st_ids: []u32) !struct {
    num_layers: usize,
    num_gdp: usize,
    num_mqa: usize,
    num_moe: usize,
} {
    var nl: usize = 0;
    var ng: usize = 0;
    var na: usize = 0;
    var ne: usize = 0;
    var pos: usize = 0;
    while (pos < pattern.len) {
        if (nl >= out_descs.len) return error.TooManyLayers;
        const ch = pattern[pos];
        const next_is_e = (pos + 1 < pattern.len) and (pattern[pos + 1] == 'E');
        if (ch == 'M') {
            if (next_is_e) {
                if (ne >= out_moe_st_ids.len) return error.TooManyMoeLayers;
                out_descs[nl] = .{ .st_layer = @intCast(pos), .kind = .gdp_moe, .gdp_idx = @intCast(ng), .moe_idx = @intCast(ne) };
                out_moe_st_ids[ne] = @intCast(pos);
                ng += 1;
                ne += 1;
                pos += 2;
            } else {
                out_descs[nl] = .{ .st_layer = @intCast(pos), .kind = .gdp_only, .gdp_idx = @intCast(ng) };
                ng += 1;
                pos += 1;
            }
            nl += 1;
        } else if (ch == '*') {
            if (!next_is_e) return error.UnsupportedLayerPattern;
            if (ne >= out_moe_st_ids.len) return error.TooManyMoeLayers;
            out_descs[nl] = .{ .st_layer = @intCast(pos), .kind = .mqa_moe, .mqa_idx = @intCast(na), .moe_idx = @intCast(ne) };
            out_moe_st_ids[ne] = @intCast(pos);
            na += 1;
            ne += 1;
            pos += 2;
            nl += 1;
        } else if (ch == '-') {
            out_descs[nl] = .{ .st_layer = @intCast(pos), .kind = .dense_ffn_only };
            pos += 1;
            nl += 1;
        } else {
            return error.UnsupportedLayerPattern;
        }
    }
    return .{ .num_layers = nl, .num_gdp = ng, .num_mqa = na, .num_moe = ne };
}

pub fn mistral5HostOnlyPred(name: []const u8) bool {
    if (std.mem.eql(u8, name, "tok_embeddings.weight")) return true;
    // Exact BF16 LM head lives in pinned host RAM for Stage-2 Cauchy-Schwarz rescore (saves +743 MiB VRAM -> +233 hot experts!)
    if (std.mem.eql(u8, name, "output.weight")) return true;
    if (std.mem.endsWith(u8, name, ".read_logit")) return true;
    if (std.mem.endsWith(u8, name, ".write_logit")) return true;
    if (std.mem.endsWith(u8, name, ".retention_logit")) return true;
    if (std.mem.endsWith(u8, name, ".decay.A_log")) return true;
    if (std.mem.endsWith(u8, name, ".decay.dt_bias")) return true;
    return false;
}

/// Quantize large hidden dense projections to block-32 OCP FP8 E4M3FN + UE8M0 on load.
/// Keeps `output.weight` (LM head), `gate.weight` (router), `w_beta`, `w_decay`, `indexer.*`,
/// norms, and conv1d in exact BF16 for zero logit or routing drift!
pub fn mistral5Fp8Pred(name: []const u8) bool {
    if (std.mem.eql(u8, name, "mtp_linear.weight")) return true;
    if (!std.mem.startsWith(u8, name, "layers.") and !std.mem.startsWith(u8, name, "mtp_layers.")) return false;
    if (std.mem.endsWith(u8, name, ".attention.wq.weight")) return true;
    if (std.mem.endsWith(u8, name, ".attention.wk.weight")) return true;
    if (std.mem.endsWith(u8, name, ".attention.wv.weight")) return true;
    if (std.mem.endsWith(u8, name, ".attention.wo.weight")) return true;
    if (std.mem.endsWith(u8, name, ".attention.wo_gate.weight")) return true;
    if (std.mem.endsWith(u8, name, ".ffn.ffn.w1.weight")) return true;
    if (std.mem.endsWith(u8, name, ".ffn.ffn.w2.weight")) return true;
    if (std.mem.endsWith(u8, name, ".shared_experts.w1.weight")) return true;
    if (std.mem.endsWith(u8, name, ".shared_experts.w2.weight")) return true;
    if (std.mem.endsWith(u8, name, ".routed_expert_down_proj.weight")) return true;
    if (std.mem.endsWith(u8, name, ".routed_expert_up_proj.weight")) return true;
    return false;
}
