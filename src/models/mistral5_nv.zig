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

fn monoNs() u64 {
    var ts: linux.timespec = undefined;
    _ = linux.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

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

const STEP_TIMEOUT_NS: u64 = 120_000_000_000;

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

const DenseLinear = struct {
    w: u64 = 0,
    s: u64 = 0, // Non-zero => block-32 FP8 E4M3FN + UE8M0; 0 => native BF16

    fn fromTensor(t: weights_mod.TensorGpu) DenseLinear {
        return .{ .w = t.addr, .s = t.scale_addr };
    }

    fn fromTensorChecked(t: weights_mod.TensorGpu, out_dim: u64, in_dim: u64) !DenseLinear {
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

fn requireBf16Addr(t: weights_mod.TensorGpu, elems: u64) !u64 {
    if (!std.mem.eql(u8, t.dtype, "BF16") or t.bytes != elems * 2) return error.InvalidTensorDtypeOrSize;
    return t.addr;
}

const WideReadCoeff = struct {
    r: [3]f32 = .{ 0.0, 0.0, 0.0 },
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
    table_va: u64 = 0,
};

const LayerWeights = struct {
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

const MtpWeights = struct {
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

const Kernels = struct {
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

    fn loadAll(dev: *hal.Device) !Kernels {
        var k: Kernels = .{};
        errdefer k.unloadAll(dev);
        const isa = dev.caps.isa;
        const loadOne = struct {
            fn f(d: *hal.Device, i: hal.capabilities.ComputeIsa, id: nv_reg.KernelId) !hal.nv_compute.LoadedKernel {
                const art = try nv_reg.getKernel(i, id);
                return d.loadKernel(art.cubin, art.entry);
            }
        }.f;
        k.embed_wide = try loadOne(dev, isa, .m5_embed_wide);
        k.wide_read_norm = try loadOne(dev, isa, .m5_wide_read_norm);
        k.wide_write = try loadOne(dev, isa, .m5_wide_write);
        k.bf16_gemv = try loadOne(dev, isa, .m5_bf16_gemv);
        k.bf16_gemv_s2 = try loadOne(dev, isa, .m5_bf16_gemv_s2);
        k.bf16_gemm = try loadOne(dev, isa, .m5_bf16_gemm);
        k.fp8_gemv = try loadOne(dev, isa, .m5_fp8_gemv);
        k.fp8_gemv_s2 = try loadOne(dev, isa, .m5_fp8_gemv_s2);
        k.fp8_gemm = try loadOne(dev, isa, .m5_fp8_gemm);
        k.gdp_conv = try loadOne(dev, isa, .m5_gdp_conv);
        k.gdp_delta_h3 = try loadOne(dev, isa, .m5_gdp_delta_h3);
        k.gdp_conv_delta_h3_s1 = try loadOne(dev, isa, .m5_gdp_conv_delta_h3_s1);
        k.gdp_conv_delta_h3_s2 = try loadOne(dev, isa, .m5_gdp_conv_delta_h3_s2);
        k.gdp_delta_h3_split = try loadOne(dev, isa, .m5_gdp_delta_h3_split);
        k.gdp_onorm = try loadOne(dev, isa, .m5_gdp_onorm);
        k.mtp_mix = try loadOne(dev, isa, .m5_mtp_mix);
        k.layernorm = try loadOne(dev, isa, .m5_layernorm);
        k.kv_store = try loadOne(dev, isa, .m5_kv_store);
        k.dsa_score = try loadOne(dev, isa, .m5_dsa_score);
        k.dsa_topk = try loadOne(dev, isa, .m5_dsa_topk);
        k.sparse_mqa_sdpa = try loadOne(dev, isa, .m5_sparse_mqa_sdpa);
        k.moe_router = try loadOne(dev, isa, .m5_moe_router);
        k.moe_group = try loadOne(dev, isa, .m5_moe_group);
        k.mxfp4_moe_w1_tier = try loadOne(dev, isa, .m5_mxfp4_moe_w1_tier);
        k.mxfp4_moe_w2_tier = try loadOne(dev, isa, .m5_mxfp4_moe_w2_tier);
        k.mxfp4_moe_w1_grouped = try loadOne(dev, isa, .m5_mxfp4_moe_w1_grouped);
        k.mxfp4_moe_w2_grouped = try loadOne(dev, isa, .m5_mxfp4_moe_w2_grouped);
        k.moe_combine_s = try loadOne(dev, isa, .m5_moe_combine_s);
        k.wide_write_read_norm = try loadOne(dev, isa, .m5_wide_write_read_norm);
        k.moe_combine_norm = try loadOne(dev, isa, .m5_moe_combine_norm);
        k.moe_group_t32 = try loadOne(dev, isa, .m5_moe_group_t32);
        k.mxfp4_moe_w1_grouped_t32 = try loadOne(dev, isa, .m5_mxfp4_moe_w1_grouped_t32);
        k.mxfp4_moe_w2_grouped_t32 = try loadOne(dev, isa, .m5_mxfp4_moe_w2_grouped_t32);
        k.lm_cs_filter = try loadOne(dev, isa, .m5_lm_cs_filter);
        k.lm_bf16_rescore = try loadOne(dev, isa, .m5_lm_bf16_rescore);
        k.argmax_f32 = try loadOne(dev, isa, .m5_argmax_f32);
        k.cand_compact_f32 = try loadOne(dev, isa, .m5_cand_compact_f32);
        return k;
    }

    fn unloadAll(self: *Kernels, dev: *hal.Device) void {
        inline for (std.meta.fields(Kernels)) |fld| {
            const ptr = &@field(self, fld.name);
            if (ptr.code_buf.size > 0) dev.unloadKernel(ptr);
        }
    }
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
    mtp_h_save: u64 = 0,    // BF16 [2, DIM]
    mtp_eh: u64 = 0,        // BF16 [MAX_BATCH, 2*DIM] (aliased in pool_base)
    mtp_x: u64 = 0,         // BF16 [MAX_BATCH, DIM] (aliased in pool_base)
    total_bytes: u64 = 0,

    fn compute(max_ctx: u32) ScratchLayout {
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

const IoLayout = struct {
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

const DispatchSink = struct {
    dev: *hal.Device,
    graph: ?*hal.nv_replay.NvReplayGraph = null,
    last_comp: hal.completion.Completion = hal.completion.Completion.none,
    pending_ww: ?kabi.M5WideWriteArgs = null,
    pending_ww_S: u32 = 0,

    fn dispatch(self: *DispatchSink, kern: *const hal.nv_compute.LoadedKernel, grid: [3]u32, block: [3]u32, args: anytype) !void {
        const bytes = std.mem.asBytes(args);
        if (self.graph) |g| {
            _ = try g.addDispatch(kern, grid, block, bytes, 0);
        } else {
            self.last_comp = try self.dev.dispatchAsync(kern, grid, block, bytes, 0);
        }
    }

    fn barrier(self: *DispatchSink) void {
        if (self.graph) |g| g.addBarrier();
    }

    fn sysBarrier(self: *DispatchSink) void {
        if (self.graph) |g| g.addSysBarrier();
    }

    fn queueWideWrite(self: *DispatchSink, kernels: *const Kernels, ww: kabi.M5WideWriteArgs, S: u32) !void {
        if (self.pending_ww != null) try self.flushWideWrite(kernels);
        self.pending_ww = ww;
        self.pending_ww_S = S;
    }

    fn flushWideWrite(self: *DispatchSink, kernels: *const Kernels) !void {
        if (self.pending_ww) |ww| {
            self.pending_ww = null;
            try self.dispatch(&kernels.wide_write, .{ self.pending_ww_S, 1, 1 }, .{ 256, 1, 1 }, &ww);
            self.barrier();
        }
    }

    /// Automatically fuses a pending 3-stream `wide_write` with the next 3-stream `wide_read_norm`
    /// into ONE `m5_wide_write_read_norm` dispatch (-72 launches & -72 barriers/token, 0-ULP exact!).
        fn emitWideReadNorm(self: *DispatchSink, kernels: *const Kernels, rn: kabi.M5WideReadNormArgs, S: u32, do_barrier: bool) !void {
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
/// For a 4,096-token session, total size is only ~70 MiB (restores in ~1.5 ms via PCIe Gen5 DMA!).
pub const PrefixSnapshot = struct {
    tokens: []u32,
    pos: u32,
    gdp_state: []u8,
    gdp_conv: []u8,
    mqa_kv: []u8, // Packed 8 layers × (pos*512 K + pos*512 V + pos*256 K_idx)
    mtp_kv: []u8 = &.{}, // Optional MTP layer KV rows (`mtp_pos` rows)
    mtp_prev_tail: []u8 = &.{}, // Optional BF16 [DIM] readout tail for MTP resume
    mtp_pos: u32 = 0,
    mtp_ready: bool = false,

    pub fn deinit(self: *PrefixSnapshot, allocator: std.mem.Allocator) void {
        if (self.tokens.len > 0) std.crypto.secureZero(u32, self.tokens);
        if (self.gdp_state.len > 0) std.crypto.secureZero(u8, self.gdp_state);
        if (self.gdp_conv.len > 0) std.crypto.secureZero(u8, self.gdp_conv);
        if (self.mqa_kv.len > 0) std.crypto.secureZero(u8, self.mqa_kv);
        if (self.mtp_kv.len > 0) std.crypto.secureZero(u8, self.mtp_kv);
        if (self.mtp_prev_tail.len > 0) std.crypto.secureZero(u8, self.mtp_prev_tail);
        allocator.free(self.tokens);
        allocator.free(self.gdp_state);
        allocator.free(self.gdp_conv);
        allocator.free(self.mqa_kv);
        if (self.mtp_kv.len > 0) allocator.free(self.mtp_kv);
        if (self.mtp_prev_tail.len > 0) allocator.free(self.mtp_prev_tail);
    }
};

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

fn readHostBf16Vec24(ws: *const weights_mod.WeightStore, name: []const u8) ![24]f32 {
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

fn readReadCoeff(ws: *const weights_mod.WeightStore, comptime fmt: []const u8, args: anytype) !WideReadCoeff {
    var buf: [256]u8 = undefined;
    const name = try std.fmt.bufPrint(&buf, fmt, args);
    const v = try readHostBf16Vec3(ws, name);
    return .{ .r = .{ sigmoidF32(v[0]), sigmoidF32(v[1]), sigmoidF32(v[2]) } };
}

fn readWriteCoeff(ws: *const weights_mod.WeightStore, comptime prefix_fmt: []const u8, args: anytype) !WideWriteCoeff {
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

fn mistral5HostOnlyPred(name: []const u8) bool {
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
fn mistral5Fp8Pred(name: []const u8) bool {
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
        try self.zeroVramChunked(&self.gdp_state_slab, self.gdp_state_slab.requested_size);
        try self.zeroVramChunked(&self.gdp_conv_slab, self.gdp_conv_slab.requested_size);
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

    fn zeroVramRangeChunked(self: *Mistral5Nv, dst: *hal.buffer.Buffer, base_off: u64, total_bytes: u64) !void {
        const chunk_cap = self.zero_stg.requested_size;
        var off: u64 = 0;
        while (off < total_bytes) {
            const take = @min(total_bytes - off, chunk_cap);
            try self.dev.copySync(dst, base_off + off, &self.zero_stg, 0, take, STEP_TIMEOUT_NS);
            off += take;
        }
    }

    fn zeroVramChunked(self: *Mistral5Nv, dst: *hal.buffer.Buffer, total_bytes: u64) !void {
        return self.zeroVramRangeChunked(dst, 0, total_bytes);
    }

    /// Full cross-tenant / shutdown scrub: zeroes all VRAM slabs, host staging buffers,
    /// CPU pool state, AND expert tier routing history.
    pub fn scrubSessionMemoryChecked(self: *Mistral5Nv) !void {
        if (self.isDeviceFaulted()) return error.DeviceFaulted;
        self.poisoned = true;
        try self.dev.drainAll(STEP_TIMEOUT_NS);
        try self.zeroVramChunked(&self.gdp_state_slab, self.gdp_state_slab.requested_size);
        try self.zeroVramChunked(&self.gdp_conv_slab, self.gdp_conv_slab.requested_size);
        try self.zeroVramChunked(&self.mqa_kv_slab, self.mqa_kv_slab.requested_size);
        if (self.mtp_kv_slab.size > 0) try self.zeroVramChunked(&self.mtp_kv_slab, self.mtp_kv_slab.requested_size);
        try self.zeroVramChunked(&self.vram_scratch, self.vram_scratch.requested_size);
        if (self.io_buf.hostSlice()) |s| std.crypto.secureZero(u8, s);
        if (self.logits_host_stg.hostSlice()) |s| std.crypto.secureZero(u8, s);
        if (self.snap_stg.hostSlice()) |s| std.crypto.secureZero(u8, s);
        if (self.cpu_pool) |*cp| cp.scrubSensitiveState();
        self.tier.resetRoutingHistory();
        self.pos = 0;
        self.active_bank = 0;
        self.mtp_pos = 0;
        self.mtp_ready = false;
        self.last_mtp_routed = null;
        self.poisoned = false;
    }

    /// Same-owner per-request scrub (`--no-prefix-cache`): erases 100% of request/patient data
    /// (GDP state/conv, all written MQA KV/indexer rows, scratch, host staging, CPU pool) while
    /// preserving VRAM hot-expert routing warmth across batch items under the same API key owner!
    pub fn scrubRequestMemoryChecked(self: *Mistral5Nv) !void {
        if (self.isDeviceFaulted()) return error.DeviceFaulted;
        const was_poisoned = self.poisoned;
        const dirty_pos = self.pos;
        const dirty_mtp_pos = self.mtp_pos;
        self.poisoned = true;
        try self.dev.drainAll(STEP_TIMEOUT_NS);
        try self.zeroVramChunked(&self.gdp_state_slab, self.gdp_state_slab.requested_size);
        try self.zeroVramChunked(&self.gdp_conv_slab, self.gdp_conv_slab.requested_size);
        if (was_poisoned) {
            try self.zeroVramChunked(&self.mqa_kv_slab, self.mqa_kv_slab.requested_size);
            if (self.mtp_kv_slab.size > 0) try self.zeroVramChunked(&self.mtp_kv_slab, self.mtp_kv_slab.requested_size);
        } else {
            // Include +2 speculative rows so a final rejected S=2 MTP draft never leaves residual KV/index rows!
            if (dirty_pos > 0 or dirty_mtp_pos > 0) {
                const kv_rows = @min(dirty_pos + 2, self.max_ctx);
                const k_bytes: u64 = @as(u64, kv_rows) * MQA_KV_DIM * 2;
                const kidx_bytes: u64 = @as(u64, kv_rows) * DSA_HD * 2;
                for (0..self.num_mqa) |ai| {
                    const ac = &self.mqa_caches[ai];
                    try self.zeroVramRangeChunked(&self.mqa_kv_slab, ac.k_off, k_bytes);
                    try self.zeroVramRangeChunked(&self.mqa_kv_slab, ac.v_off, k_bytes);
                    try self.zeroVramRangeChunked(&self.mqa_kv_slab, ac.k_idx_off, kidx_bytes);
                }
            }
            if (self.mtp) |*mw| {
                const m_rows = if (dirty_pos > 0 or dirty_mtp_pos > 0) @min(@max(dirty_mtp_pos, dirty_pos) + 2, self.max_ctx) else 0;
                if (m_rows > 0) {
                    const k_bytes: u64 = @as(u64, m_rows) * MQA_KV_DIM * 2;
                    const kidx_bytes: u64 = @as(u64, m_rows) * DSA_HD * 2;
                    try self.zeroVramRangeChunked(&self.mtp_kv_slab, mw.kv_cache.k_off, k_bytes);
                    try self.zeroVramRangeChunked(&self.mtp_kv_slab, mw.kv_cache.v_off, k_bytes);
                    try self.zeroVramRangeChunked(&self.mtp_kv_slab, mw.kv_cache.k_idx_off, kidx_bytes);
                }
            }
        }
        try self.zeroVramChunked(&self.vram_scratch, self.vram_scratch.requested_size);
        if (self.io_buf.hostSlice()) |s| std.crypto.secureZero(u8, s);
        if (self.logits_host_stg.hostSlice()) |s| std.crypto.secureZero(u8, s);
        if (self.snap_stg.hostSlice()) |s| std.crypto.secureZero(u8, s);
        if (self.cpu_pool) |*cp| cp.scrubSensitiveState();
        self.pos = 0;
        self.active_bank = 0;
        self.mtp_pos = 0;
        self.mtp_ready = false;
        self.last_mtp_routed = null;
        self.poisoned = false;
    }

    /// Capture compact DMA snapshot of current recurrent GDP + active Sparse MQA KV/indexer state.
    pub fn capturePrefixSnapshot(self: *Mistral5Nv, allocator: std.mem.Allocator, prefix_tokens: []const u32) !PrefixSnapshot {
        if (self.isDeviceFaulted()) return error.DeviceFaulted;
        if (self.poisoned) return error.ModelPoisoned;
        if (prefix_tokens.len != self.pos) return error.SnapshotLengthMismatch;
        try self.dev.drainAll(STEP_TIMEOUT_NS);

        const gdp_s_len: usize = @intCast(self.gdp_state_bank_bytes);
        const gdp_c_len: usize = @intCast(self.gdp_conv_bank_bytes);
        const stg_slice = self.snap_stg.hostSlice().?;
        if (gdp_s_len > stg_slice.len or gdp_c_len > stg_slice.len) return error.SnapshotStagingTooSmall;

        const toks_copy = try allocator.dupe(u32, prefix_tokens);
        errdefer {
            std.crypto.secureZero(u32, toks_copy);
            allocator.free(toks_copy);
        }

        const k_row_bytes: usize = @as(usize, self.pos) * MQA_KV_DIM * 2;
        const kidx_row_bytes: usize = @as(usize, self.pos) * DSA_HD * 2;
        const mqa_layer_bytes: usize = k_row_bytes * 2 + kidx_row_bytes;
        const mqa_total_bytes: usize = self.num_mqa * mqa_layer_bytes;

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

        const bank_off_s: u64 = @as(u64, self.active_bank) * self.gdp_state_bank_bytes;
        const bank_off_c: u64 = @as(u64, self.active_bank) * self.gdp_conv_bank_bytes;

        // 1. GDP recurrent states (24 MiB <= 32 MiB snap_stg)
        try self.dev.copySync(&self.snap_stg, 0, &self.gdp_state_slab, bank_off_s, gdp_s_len, STEP_TIMEOUT_NS);
        hal.nv_memory.cpuFullFence();
        @memcpy(gdp_state, stg_slice[0..gdp_s_len]);

        // 2. GDP conv states (6.2 MiB)
        try self.dev.copySync(&self.snap_stg, 0, &self.gdp_conv_slab, bank_off_c, gdp_c_len, STEP_TIMEOUT_NS);
        hal.nv_memory.cpuFullFence();
        @memcpy(gdp_conv, stg_slice[0..gdp_c_len]);

        const copyChunkedD2H = struct {
            fn f(dev: *hal.Device, stg: *hal.buffer.Buffer, stg_s: []u8, src: *hal.buffer.Buffer, src_off: u64, dst: []u8) !void {
                var off: usize = 0;
                while (off < dst.len) {
                    const take = @min(dst.len - off, stg_s.len);
                    try dev.copySync(stg, 0, src, src_off + off, take, STEP_TIMEOUT_NS);
                    hal.nv_memory.cpuFullFence();
                    @memcpy(dst[off .. off + take], stg_s[0..take]);
                    off += take;
                }
            }
        }.f;

        // 3. Active MQA K, V, K_idx rows (`0..pos`) across 8 layers
        if (self.pos > 0) {
            var dst_off: usize = 0;
            for (0..self.num_mqa) |ai| {
                const ac = &self.mqa_caches[ai];
                try copyChunkedD2H(self.dev, &self.snap_stg, stg_slice, &self.mqa_kv_slab, ac.k_off, mqa_kv[dst_off .. dst_off + k_row_bytes]);
                dst_off += k_row_bytes;
                try copyChunkedD2H(self.dev, &self.snap_stg, stg_slice, &self.mqa_kv_slab, ac.v_off, mqa_kv[dst_off .. dst_off + k_row_bytes]);
                dst_off += k_row_bytes;
                try copyChunkedD2H(self.dev, &self.snap_stg, stg_slice, &self.mqa_kv_slab, ac.k_idx_off, mqa_kv[dst_off .. dst_off + kidx_row_bytes]);
                dst_off += kidx_row_bytes;
            }
        }

        // 4. Optional MTP layer KV rows (`0..pos-1`) + `mtp_prev_tail` readout vector
        var mtp_kv: []u8 = &.{};
        errdefer if (mtp_kv.len > 0) {
            std.crypto.secureZero(u8, mtp_kv);
            allocator.free(mtp_kv);
        };
        var mtp_prev_tail: []u8 = &.{};
        errdefer if (mtp_prev_tail.len > 0) {
            std.crypto.secureZero(u8, mtp_prev_tail);
            allocator.free(mtp_prev_tail);
        };
        var snap_mtp_pos: u32 = 0;
        var snap_mtp_ready: bool = false;
        if (self.mtp) |*mw| {
            if (self.mtp_ready and self.pos > 0 and self.mtp_pos >= self.pos - 1) {
                snap_mtp_pos = self.pos - 1;
                snap_mtp_ready = true;
                const mk_bytes: usize = @as(usize, snap_mtp_pos) * MQA_KV_DIM * 2;
                const mkidx_bytes: usize = @as(usize, snap_mtp_pos) * DSA_HD * 2;
                const m_total: usize = mk_bytes * 2 + mkidx_bytes;
                if (m_total > 0) {
                    mtp_kv = try allocator.alloc(u8, m_total);
                    try copyChunkedD2H(self.dev, &self.snap_stg, stg_slice, &self.mtp_kv_slab, mw.kv_cache.k_off, mtp_kv[0..mk_bytes]);
                    try copyChunkedD2H(self.dev, &self.snap_stg, stg_slice, &self.mtp_kv_slab, mw.kv_cache.v_off, mtp_kv[mk_bytes .. mk_bytes * 2]);
                    try copyChunkedD2H(self.dev, &self.snap_stg, stg_slice, &self.mtp_kv_slab, mw.kv_cache.k_idx_off, mtp_kv[mk_bytes * 2 .. m_total]);
                }
                const tail_bytes: usize = @as(usize, DIM) * 2;
                mtp_prev_tail = try allocator.alloc(u8, tail_bytes);
                try self.dev.copySync(&self.snap_stg, 0, &self.vram_scratch, self.sl.mtp_prev_tail, tail_bytes, STEP_TIMEOUT_NS);
                hal.nv_memory.cpuFullFence();
                @memcpy(mtp_prev_tail, stg_slice[0..tail_bytes]);
            }
        }

        return .{
            .tokens = toks_copy,
            .pos = self.pos,
            .gdp_state = gdp_state,
            .gdp_conv = gdp_conv,
            .mqa_kv = mqa_kv,
            .mtp_kv = mtp_kv,
            .mtp_prev_tail = mtp_prev_tail,
            .mtp_pos = snap_mtp_pos,
            .mtp_ready = snap_mtp_ready,
        };
    }

    /// Restore recurrent GDP + Sparse MQA KV/indexer state from a captured `PrefixSnapshot`.
    pub fn restorePrefixSnapshot(self: *Mistral5Nv, snap: *const PrefixSnapshot) !void {
        if (self.isDeviceFaulted()) return error.DeviceFaulted;
        if (snap.pos > self.max_ctx) return error.ContextOverflow;
        if (snap.tokens.len != snap.pos) return error.InvalidSnapshot;
        const exp_gdp_s: usize = @intCast(self.gdp_state_bank_bytes);
        const exp_gdp_c: usize = @intCast(self.gdp_conv_bank_bytes);
        const k_row_bytes: usize = @as(usize, snap.pos) * MQA_KV_DIM * 2;
        const kidx_row_bytes: usize = @as(usize, snap.pos) * DSA_HD * 2;
        const exp_mqa: usize = self.num_mqa * (k_row_bytes * 2 + kidx_row_bytes);
        const stg_slice = self.snap_stg.hostSlice().?;
        if (snap.gdp_state.len != exp_gdp_s or snap.gdp_conv.len != exp_gdp_c or snap.mqa_kv.len != exp_mqa) {
            return error.InvalidSnapshot;
        }
        if (exp_gdp_s > stg_slice.len or exp_gdp_c > stg_slice.len) return error.SnapshotStagingTooSmall;

        try self.dev.drainAll(STEP_TIMEOUT_NS);
        self.poisoned = true;

        // 1. GDP recurrent states -> Bank 0
        @memcpy(stg_slice[0..snap.gdp_state.len], snap.gdp_state);
        hal.nv_memory.cpuStoreFence();
        try self.dev.copySync(&self.gdp_state_slab, 0, &self.snap_stg, 0, snap.gdp_state.len, STEP_TIMEOUT_NS);

        // 2. GDP conv states -> Bank 0
        @memcpy(stg_slice[0..snap.gdp_conv.len], snap.gdp_conv);
        hal.nv_memory.cpuStoreFence();
        try self.dev.copySync(&self.gdp_conv_slab, 0, &self.snap_stg, 0, snap.gdp_conv.len, STEP_TIMEOUT_NS);

        const copyChunkedH2D = struct {
            fn f(dev: *hal.Device, stg: *hal.buffer.Buffer, stg_s: []u8, dst: *hal.buffer.Buffer, dst_off: u64, src: []const u8) !void {
                var off: usize = 0;
                while (off < src.len) {
                    const take = @min(src.len - off, stg_s.len);
                    @memcpy(stg_s[0..take], src[off .. off + take]);
                    hal.nv_memory.cpuStoreFence();
                    try dev.copySync(dst, dst_off + off, stg, 0, take, STEP_TIMEOUT_NS);
                    off += take;
                }
            }
        }.f;

        // 3. Active MQA K, V, K_idx rows
        if (snap.pos > 0) {
            var src_off: usize = 0;
            for (0..self.num_mqa) |ai| {
                const ac = &self.mqa_caches[ai];
                try copyChunkedH2D(self.dev, &self.snap_stg, stg_slice, &self.mqa_kv_slab, ac.k_off, snap.mqa_kv[src_off .. src_off + k_row_bytes]);
                src_off += k_row_bytes;
                try copyChunkedH2D(self.dev, &self.snap_stg, stg_slice, &self.mqa_kv_slab, ac.v_off, snap.mqa_kv[src_off .. src_off + k_row_bytes]);
                src_off += k_row_bytes;
                try copyChunkedH2D(self.dev, &self.snap_stg, stg_slice, &self.mqa_kv_slab, ac.k_idx_off, snap.mqa_kv[src_off .. src_off + kidx_row_bytes]);
                src_off += kidx_row_bytes;
            }
        }

        // 4. Optional MTP KV + readout tail restore
        self.mtp_pos = 0;
        self.mtp_ready = false;
        if (self.mtp) |*mw| {
            const tail_bytes: usize = @as(usize, DIM) * 2;
            const mk_bytes: usize = @as(usize, snap.mtp_pos) * MQA_KV_DIM * 2;
            const mkidx_bytes: usize = @as(usize, snap.mtp_pos) * DSA_HD * 2;
            const exp_mk: usize = mk_bytes * 2 + mkidx_bytes;
            if (snap.mtp_ready and snap.mtp_prev_tail.len == tail_bytes and snap.mtp_kv.len == exp_mk and snap.mtp_pos <= self.max_ctx) {
                if (exp_mk > 0) {
                    try copyChunkedH2D(self.dev, &self.snap_stg, stg_slice, &self.mtp_kv_slab, mw.kv_cache.k_off, snap.mtp_kv[0..mk_bytes]);
                    try copyChunkedH2D(self.dev, &self.snap_stg, stg_slice, &self.mtp_kv_slab, mw.kv_cache.v_off, snap.mtp_kv[mk_bytes .. mk_bytes * 2]);
                    try copyChunkedH2D(self.dev, &self.snap_stg, stg_slice, &self.mtp_kv_slab, mw.kv_cache.k_idx_off, snap.mtp_kv[mk_bytes * 2 .. exp_mk]);
                }
                @memcpy(stg_slice[0..tail_bytes], snap.mtp_prev_tail);
                hal.nv_memory.cpuStoreFence();
                try self.dev.copySync(&self.vram_scratch, self.sl.mtp_prev_tail, &self.snap_stg, 0, tail_bytes, STEP_TIMEOUT_NS);
                self.mtp_pos = snap.mtp_pos;
                self.mtp_ready = true;
            }
        }

        // Ensure zero_lat is zeroed in VRAM before clearing poisoned
        try self.dev.copySync(&self.vram_scratch, self.sl.zero_lat, &self.zero_stg, 0, @as(u64, MOE_LATENT) * 4, STEP_TIMEOUT_NS);
        self.pos = snap.pos;
        self.active_bank = 0;
        self.poisoned = false;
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
        try self.emitLinear(&sink, x_va, self.output_weight, lg_va, 0, VOCAB, DIM, 1, 2);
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

    fn emitLmHead(self: *Mistral5Nv, sink: *DispatchSink, is_graph: bool, S: u32) !void {
        if (self.lm_cs_err_va != 0) {
            // Lossless 2-stage Cauchy-Schwarz FP8 LM Head (0-ULP bit-identical to full BF16!)
            // For S == 2, m5_fp8_gemv_s2 reads the 768 MiB FP8 LM head ONCE for both tokens!
            try self.emitLinear(sink, self.dAddr(self.sl.x_norm), self.lm_cs_fp8, self.dAddr(self.sl.logits_f32), 0, VOCAB, DIM, S, 2);
            sink.barrier();

            for (0..S) |s_idx| {
                const su: u64 = s_idx;
                var f0 = kabi.M5LmCsFilterArgs{
                    .x_addr = self.dAddr(self.sl.x_norm) + su * DIM * 2,
                    .logits_fp8_addr = self.dAddr(self.sl.logits_f32) + su * VOCAB * 4,
                    .err_coeff_addr = self.lm_cs_err_va,
                    .x_norm_addr = self.dAddr(self.sl.cs_x_norm) + su * 4,
                    .part_lb_addr = self.dAddr(self.sl.cs_part_lb) + su * 256 * 4,
                    .max_lb_addr = self.dAddr(self.sl.cs_max_lb) + su * 4,
                    .rescore_cnt_addr = self.dAddr(self.sl.cs_rescore_cnt) + su * 4,
                    .rescore_ids_addr = self.dAddr(self.sl.cs_rescore_ids) + su * MAX_CS_RESCORE * 4,
                    .overflow_addr = self.ioAddr(self.io_layout.lm_overflow) + su * 4,
                    .delta_addr = self.ioAddr(self.io_layout.lm_delta),
                    .K = DIM,
                    .vocab_size = VOCAB,
                    .num_wgs_x = 256,
                    .max_rescore = MAX_CS_RESCORE,
                    .phase = 0,
                };
                try sink.dispatch(&self.kernels.lm_cs_filter, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &f0);
                sink.barrier();
                f0.phase = 1;
                try sink.dispatch(&self.kernels.lm_cs_filter, .{ 256, 1, 1 }, .{ 256, 1, 1 }, &f0);
                sink.barrier();
                f0.phase = 2;
                try sink.dispatch(&self.kernels.lm_cs_filter, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &f0);
                sink.barrier();
                f0.phase = 3;
                try sink.dispatch(&self.kernels.lm_cs_filter, .{ 256, 1, 1 }, .{ 256, 1, 1 }, &f0);
                sink.barrier();

                var r0 = kabi.M5LmBf16RescoreArgs{
                    .x_addr = self.dAddr(self.sl.x_norm) + su * DIM * 2,
                    .w_addr = self.output_weight.w,
                    .rescore_cnt_addr = self.dAddr(self.sl.cs_rescore_cnt) + su * 4,
                    .rescore_ids_addr = self.dAddr(self.sl.cs_rescore_ids) + su * MAX_CS_RESCORE * 4,
                    .rescore_vals_addr = self.dAddr(self.sl.cs_rescore_vals) + su * MAX_CS_RESCORE * 4,
                    .out_tok_addr = self.ioAddr(self.io_layout.out_tok) + su * 4,
                    .out_val_addr = self.ioAddr(self.io_layout.out_val) + su * 4,
                    .cand_cnt_addr = self.ioAddr(self.io_layout.cand_cnt) + su * 4,
                    .cand_ids_addr = self.ioAddr(self.io_layout.cand_ids) + su * MAX_CANDS * 4,
                    .cand_vals_addr = self.ioAddr(self.io_layout.cand_vals) + su * MAX_CANDS * 4,
                    .overflow_addr = self.ioAddr(self.io_layout.lm_overflow) + su * 4,
                    .delta_addr = self.ioAddr(self.io_layout.lm_delta),
                    .K = DIM,
                    .max_rescore = MAX_CS_RESCORE,
                    .max_cands = MAX_CANDS,
                    .phase = 0,
                };
                try sink.dispatch(&self.kernels.lm_bf16_rescore, .{ MAX_CS_RESCORE / 4, 1, 1 }, .{ 128, 1, 1 }, &r0);
                sink.barrier();
                r0.phase = 1;
                try sink.dispatch(&self.kernels.lm_bf16_rescore, .{ 1, 1, 1 }, .{ 128, 1, 1 }, &r0);
                if (s_idx + 1 < S) {
                    sink.barrier();
                } else {
                    if (is_graph) sink.sysBarrier() else sink.barrier();
                }
            }
            return;
        }

        try self.emitLinear(sink, self.dAddr(self.sl.x_norm), self.output_weight, self.dAddr(self.sl.logits_f32), 0, VOCAB, DIM, S, 2);
        sink.barrier();
        for (0..S) |s_idx| {
            const su: u64 = s_idx;
            const am0 = kabi.M5ArgmaxF32Args{
                .logits_f32 = self.dAddr(self.sl.logits_f32) + su * VOCAB * 4,
                .part_val_addr = self.dAddr(self.sl.argmax_part_v),
                .part_idx_addr = self.dAddr(self.sl.argmax_part_i),
                .out_tok_addr = self.ioAddr(self.io_layout.out_tok) + su * 4,
                .out_val_addr = self.ioAddr(self.io_layout.out_val) + su * 4,
                .cand_cnt_addr = self.ioAddr(self.io_layout.cand_cnt) + su * 4,
                .vocab_size = VOCAB,
                .phase = 0,
            };
            try sink.dispatch(&self.kernels.argmax_f32, .{ 256, 1, 1 }, .{ 256, 1, 1 }, &am0);
            sink.barrier();
            var am1 = am0;
            am1.phase = 1;
            try sink.dispatch(&self.kernels.argmax_f32, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &am1);
            if (s_idx + 1 < S) {
                sink.barrier();
            } else {
                if (is_graph) sink.sysBarrier() else sink.barrier();
            }
        }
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

    inline fn dAddr(self: *const Mistral5Nv, off: u64) u64 {
        return self.vram_scratch.gpu_va + off;
    }

    inline fn ioAddr(self: *const Mistral5Nv, off: u64) u64 {
        return self.io_buf.gpu_va + off;
    }

    inline fn ioPtr(self: *Mistral5Nv, comptime T: type, off: u64) *T {
        const raw = self.io_buf.hostSlice().?;
        return @ptrCast(@alignCast(raw.ptr + @as(usize, @intCast(off))));
    }

    fn emitLinear(
        self: *Mistral5Nv,
        sink: *DispatchSink,
        x_addr: u64,
        lin: DenseLinear,
        y_addr: u64,
        extra_addr: u64,
        M: u32,
        K: u32,
        S: u32,
        out_mode: u32,
    ) !void {
        if (lin.s != 0) {
            const a = kabi.M5Fp8MatmulArgs{
                .x_addr = x_addr,
                .w_addr = lin.w,
                .s_addr = lin.s,
                .y_addr = y_addr,
                .extra_addr = extra_addr,
                .M = M,
                .K = K,
                .S = S,
                .out_mode = out_mode,
            };
            if (S >= GEMM_S_MIN and (K % 32) == 0) {
                try sink.dispatch(&self.kernels.fp8_gemm, .{ (M + 63) / 64, (S + 31) / 32, 1 }, .{ 128, 1, 1 }, &a);
            } else if (S == 2 and (K % 32) == 0) {
                try sink.dispatch(&self.kernels.fp8_gemv_s2, .{ (M + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, &a);
            } else {
                try sink.dispatch(&self.kernels.fp8_gemv, .{ (M + 3) / 4, S, 1 }, .{ 128, 1, 1 }, &a);
            }
        } else {
            const a = kabi.M5Bf16MatmulArgs{
                .x_addr = x_addr,
                .w_addr = lin.w,
                .y_addr = y_addr,
                .extra_addr = extra_addr,
                .M = M,
                .K = K,
                .S = S,
                .out_mode = out_mode,
            };
            if (S >= GEMM_S_MIN and (K % 64) == 0) {
                try sink.dispatch(&self.kernels.bf16_gemm, .{ (M + 63) / 64, (S + 31) / 32, 1 }, .{ 128, 1, 1 }, &a);
            } else if (S == 2 and (K % 8) == 0) {
                try sink.dispatch(&self.kernels.bf16_gemv_s2, .{ (M + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, &a);
            } else {
                try sink.dispatch(&self.kernels.bf16_gemv, .{ (M + 3) / 4, S, 1 }, .{ 128, 1, 1 }, &a);
            }
        }
    }

    fn emitMixer(self: *Mistral5Nv, sink: *DispatchSink, lw: *const LayerWeights, S: u32, pos0: u32, pos_addr: u64, need_sparse: bool, src_bank: u2, use_3bank_s2: bool) !void {
        const d = lw.desc;
        const has_moe = (d.kind == .gdp_moe or d.kind == .mqa_moe);
        const rn = kabi.M5WideReadNormArgs{
            .streams_addr = self.dAddr(self.sl.streams),
            .norm1_w_addr = lw.attn_norm,
            .out1_addr = self.dAddr(self.sl.x_norm),
            .norm2_w_addr = if (has_moe) lw.moe.shortcut_norm else 0,
            .out2_addr = if (has_moe) self.dAddr(self.sl.shortcut) else 0,
            .r1_0 = lw.attn_read.r[0],
            .r1_1 = lw.attn_read.r[1],
            .r1_2 = lw.attn_read.r[2],
            .r2_0 = if (has_moe) lw.moe.shortcut_read.r[0] else 0.0,
            .r2_1 = if (has_moe) lw.moe.shortcut_read.r[1] else 0.0,
            .r2_2 = if (has_moe) lw.moe.shortcut_read.r[2] else 0.0,
            .eps = NORM_EPS,
            .dim = DIM,
            .num_streams = NUM_STREAMS,
        };
        try sink.emitWideReadNorm(&self.kernels, rn, S, true);

        if (d.kind == .gdp_only or d.kind == .gdp_moe) {
            const gi: usize = @intCast(d.gdp_idx);
            const gc = &self.gdp_caches[src_bank][gi];
            const gw = &lw.gdp;

            // 6 independent projections run CONCURRENTLY between barriers inside flat ReplayGraph!
            try self.emitLinear(sink, self.dAddr(self.sl.x_norm), gw.wq, self.dAddr(self.sl.q_buf), 0, GDP_Q_DIM, DIM, S, 0);
            try self.emitLinear(sink, self.dAddr(self.sl.x_norm), gw.wk, self.dAddr(self.sl.k_buf), 0, GDP_K_DIM, DIM, S, 0);
            try self.emitLinear(sink, self.dAddr(self.sl.x_norm), gw.wv, self.dAddr(self.sl.v_buf), 0, GDP_V_DIM, DIM, S, 0);
            try self.emitLinear(sink, self.dAddr(self.sl.x_norm), gw.wo_gate, self.dAddr(self.sl.z_buf), 0, GDP_O_DIM, DIM, S, 0);
            try self.emitLinear(sink, self.dAddr(self.sl.x_norm), gw.w_beta, self.dAddr(self.sl.beta_f32), 0, GDP_BETA_DIM, DIM, S, 2);
            try self.emitLinear(sink, self.dAddr(self.sl.x_norm), gw.w_decay, self.dAddr(self.sl.decay_f32), 0, GDP_NH, DIM, S, 2);
            sink.barrier();

            if (S == 1) {
                // Fused Conv1d + SiLU + DeltaProduct H3 for S==1 decode (-96 launches & -32 barriers/token, 0-ULP exact!)
                const cd = kabi.M5GdpConvDeltaS1Args{
                    .q_in_addr = self.dAddr(self.sl.q_buf),
                    .k_in_addr = self.dAddr(self.sl.k_buf),
                    .v_in_addr = self.dAddr(self.sl.v_buf),
                    .q_conv_st_addr = gc.q_conv_va,
                    .k_conv_st_addr = gc.k_conv_va,
                    .v_conv_st_addr = gc.v_conv_va,
                    .q_conv_w_addr = gw.q_conv1d,
                    .k_conv_w_addr = gw.k_conv1d,
                    .v_conv_w_addr = gw.v_conv1d,
                    .beta_addr = self.dAddr(self.sl.beta_f32),
                    .decay_addr = self.dAddr(self.sl.decay_f32),
                    .neg_exp_a_addr = gw.neg_exp_a_va,
                    .dt_bias_addr = gw.dt_bias_va,
                    .z_addr = self.dAddr(self.sl.z_buf),
                    .o_norm_addr = gw.o_norm,
                    .state_addr = gc.state_va,
                    .out_addr = self.dAddr(self.sl.attn_mid),
                    .norm_eps = NORM_EPS,
                };
                try sink.dispatch(&self.kernels.gdp_conv_delta_h3_s1, .{ GDP_NH, 1, 1 }, .{ 512, 1, 1 }, &cd);
                sink.barrier();
                try self.emitLinear(sink, self.dAddr(self.sl.attn_mid), gw.wo, self.dAddr(self.sl.attn_out), 0, DIM, GDP_O_DIM, S, 0);
                sink.barrier();
            } else if (S == 2 and use_3bank_s2) {
                // 3-Bank rollback-safe fused Conv1d + SiLU + DeltaProduct H3 for S==2 MTP verify!
                const mid_bank: usize = (@as(usize, src_bank) + 1) % 3;
                const dst_bank: usize = (@as(usize, src_bank) + 2) % 3;
                const gc_mid = &self.gdp_caches[mid_bank][gi];
                const gc_dst = &self.gdp_caches[dst_bank][gi];
                const cd2 = kabi.M5GdpConvDeltaS2Args{
                    .q_in_addr = self.dAddr(self.sl.q_buf),
                    .k_in_addr = self.dAddr(self.sl.k_buf),
                    .v_in_addr = self.dAddr(self.sl.v_buf),
                    .q_conv_src_addr = gc.q_conv_va,
                    .q_conv_mid_addr = gc_mid.q_conv_va,
                    .q_conv_dst_addr = gc_dst.q_conv_va,
                    .k_conv_src_addr = gc.k_conv_va,
                    .k_conv_mid_addr = gc_mid.k_conv_va,
                    .k_conv_dst_addr = gc_dst.k_conv_va,
                    .v_conv_src_addr = gc.v_conv_va,
                    .v_conv_mid_addr = gc_mid.v_conv_va,
                    .v_conv_dst_addr = gc_dst.v_conv_va,
                    .q_conv_w_addr = gw.q_conv1d,
                    .k_conv_w_addr = gw.k_conv1d,
                    .v_conv_w_addr = gw.v_conv1d,
                    .beta_addr = self.dAddr(self.sl.beta_f32),
                    .decay_addr = self.dAddr(self.sl.decay_f32),
                    .neg_exp_a_addr = gw.neg_exp_a_va,
                    .dt_bias_addr = gw.dt_bias_va,
                    .z_addr = self.dAddr(self.sl.z_buf),
                    .o_norm_addr = gw.o_norm,
                    .state_src_addr = gc.state_va,
                    .state_mid_addr = gc_mid.state_va,
                    .state_dst_addr = gc_dst.state_va,
                    .out_addr = self.dAddr(self.sl.attn_mid),
                    .norm_eps = NORM_EPS,
                };
                try sink.dispatch(&self.kernels.gdp_conv_delta_h3_s2, .{ GDP_NH, 1, 1 }, .{ 512, 1, 1 }, &cd2);
                sink.barrier();
                try self.emitLinear(sink, self.dAddr(self.sl.attn_mid), gw.wo, self.dAddr(self.sl.attn_out), 0, DIM, GDP_O_DIM, S, 0);
                sink.barrier();
            } else {
                // 3 independent causal depthwise convs run concurrently!
                const cq = kabi.M5GdpConvArgs{ .x_addr = self.dAddr(self.sl.q_buf), .state_addr = gc.q_conv_va, .w_addr = gw.q_conv1d, .out_addr = self.dAddr(self.sl.q_conv), .C = GDP_Q_DIM, .S = S };
                const ck = kabi.M5GdpConvArgs{ .x_addr = self.dAddr(self.sl.k_buf), .state_addr = gc.k_conv_va, .w_addr = gw.k_conv1d, .out_addr = self.dAddr(self.sl.k_conv), .C = GDP_K_DIM, .S = S };
                const cv = kabi.M5GdpConvArgs{ .x_addr = self.dAddr(self.sl.v_buf), .state_addr = gc.v_conv_va, .w_addr = gw.v_conv1d, .out_addr = self.dAddr(self.sl.v_conv), .C = GDP_V_DIM, .S = S };
                try sink.dispatch(&self.kernels.gdp_conv, .{ (GDP_Q_DIM + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, &cq);
                try sink.dispatch(&self.kernels.gdp_conv, .{ (GDP_K_DIM + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, &ck);
                try sink.dispatch(&self.kernels.gdp_conv, .{ (GDP_V_DIM + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, &cv);
                sink.barrier();

                if (S >= 8) {
                    // 96-block split GDP (4x more SMs active!) -> F32 gated out in attn_mid -> BF16 o_norm in z_buf -> wo!
                    const dg = kabi.M5GdpDeltaH3Args{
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
                    };
                    try sink.dispatch(&self.kernels.gdp_delta_h3_split, .{ GDP_NH, 4, 1 }, .{ 128, 1, 1 }, &dg);
                    sink.barrier();
                    const on = kabi.M5GdpOnormArgs{
                        .in_f32_addr = self.dAddr(self.sl.attn_mid),
                        .o_norm_addr = gw.o_norm,
                        .out_bf16_addr = self.dAddr(self.sl.z_buf),
                        .norm_eps = NORM_EPS,
                    };
                    try sink.dispatch(&self.kernels.gdp_onorm, .{ S, GDP_NH, 1 }, .{ 64, 1, 1 }, &on);
                    sink.barrier();
                    try self.emitLinear(sink, self.dAddr(self.sl.z_buf), gw.wo, self.dAddr(self.sl.attn_out), 0, DIM, GDP_O_DIM, S, 0);
                    sink.barrier();
                } else {
                    const dg = kabi.M5GdpDeltaH3Args{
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
                    };
                    try sink.dispatch(&self.kernels.gdp_delta_h3, .{ GDP_NH, 1, 1 }, .{ 512, 1, 1 }, &dg);
                    sink.barrier();
                    try self.emitLinear(sink, self.dAddr(self.sl.attn_mid), gw.wo, self.dAddr(self.sl.attn_out), 0, DIM, GDP_O_DIM, S, 0);
                    sink.barrier();
                }
            }
        } else {
            const ai: usize = @intCast(d.mqa_idx);
            const ac = &self.mqa_caches[ai];
            const aw = &lw.mqa;

            // Q, K, V, and DSA idx_wk run concurrently!
            try self.emitLinear(sink, self.dAddr(self.sl.x_norm), aw.wq, self.dAddr(self.sl.q_buf), 0, MQA_Q_DIM, DIM, S, 0);
            try self.emitLinear(sink, self.dAddr(self.sl.x_norm), aw.wk, self.dAddr(self.sl.k_buf), 0, MQA_KV_DIM, DIM, S, 0);
            try self.emitLinear(sink, self.dAddr(self.sl.x_norm), aw.wv, self.dAddr(self.sl.v_buf), 0, MQA_KV_DIM, DIM, S, 0);
            try self.emitLinear(sink, self.dAddr(self.sl.x_norm), aw.idx_wk, self.dAddr(self.sl.dsa_k), 0, DSA_HD, DIM, S, 0);
            sink.barrier();

            const kvs = kabi.M5KvStoreArgs{
                .k_in_addr = self.dAddr(self.sl.k_buf),
                .v_in_addr = self.dAddr(self.sl.v_buf),
                .k_cache_addr = ac.k_va,
                .v_cache_addr = ac.v_va,
                .pos_addr = pos_addr,
                .pos0 = pos0,
                .S = S,
            };
            const kn = kabi.M5LayerNormArgs{
                .x_addr = self.dAddr(self.sl.dsa_k),
                .w_addr = aw.idx_k_norm_w,
                .b_addr = aw.idx_k_norm_b,
                .out_addr = ac.k_idx_va,
                .pos_addr = pos_addr,
                .dim = DSA_HD,
                .dst_pos0 = pos0,
                .eps = DSA_NORM_EPS,
            };
            try sink.dispatch(&self.kernels.kv_store, .{ S, 1, 1 }, .{ 32, 1, 1 }, &kvs);
            try sink.dispatch(&self.kernels.layernorm, .{ S, 1, 1 }, .{ 256, 1, 1 }, &kn);
            sink.barrier();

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
                try sink.dispatch(&self.kernels.layernorm, .{ S, 1, 1 }, .{ 256, 1, 1 }, &qn);
                sink.barrier();
                try self.emitLinear(sink, self.dAddr(self.sl.dsa_q_norm), aw.idx_wq_b, self.dAddr(self.sl.dsa_q), 0, DSA_Q_DIM, DIM, S, 0);
                try self.emitLinear(sink, self.dAddr(self.sl.x_norm), aw.idx_weights_proj, self.dAddr(self.sl.dsa_w), 0, DSA_NH, DIM, S, 2);
                sink.barrier();

                // Process DSA score + topk in chunks of DSA_SCORE_BATCH (128) so dsa_scores stays fixed at 32 MiB!
                var dsa_off: u32 = 0;
                while (dsa_off < S) {
                    const sub_s: u32 = @min(DSA_SCORE_BATCH, S - dsa_off);
                    const sub_pos0: u32 = pos0 + dsa_off;
                    const sub_max_kv: u32 = sub_pos0 + sub_s;
                    const sc_a = kabi.M5DsaScoreArgs{
                        .q_idx_addr = self.dAddr(self.sl.dsa_q) + @as(u64, dsa_off) * DSA_Q_DIM * 2,
                        .k_idx_cache = ac.k_idx_va,
                        .w_idx_addr = self.dAddr(self.sl.dsa_w) + @as(u64, dsa_off) * DSA_NH * 4,
                        .scores_addr = self.dAddr(self.sl.dsa_scores),
                        .pos_addr = pos_addr,
                        .pos0 = sub_pos0,
                        .kv_stride = self.max_ctx,
                        .S = sub_s,
                    };
                    // Fixed 64-CTA grid-stride when recording ReplayGraph (pos_addr != 0) works for any ctx up to max_ctx!
                    const score_grid_x: u32 = if (pos_addr != 0) 64 else (sub_max_kv + 7) / 8;
                    try sink.dispatch(&self.kernels.dsa_score, .{ score_grid_x, sub_s, 1 }, .{ 256, 1, 1 }, &sc_a);
                    sink.barrier();

                    const tk_a = kabi.M5DsaTopkArgs{
                        .scores_addr = self.dAddr(self.sl.dsa_scores),
                        .topk_addr = self.dAddr(self.sl.dsa_topk) + @as(u64, dsa_off) * DSA_TOPK * 4,
                        .pos_addr = pos_addr,
                        .pos0 = sub_pos0,
                        .kv_stride = self.max_ctx,
                        .topk = DSA_TOPK,
                    };
                    try sink.dispatch(&self.kernels.dsa_topk, .{ sub_s, 1, 1 }, .{ 256, 1, 1 }, &tk_a);
                    sink.barrier();
                    dsa_off += sub_s;
                }
            }

            const sdpa_a = kabi.M5SparseMqaSdpaArgs{
                .q_addr = self.dAddr(self.sl.q_buf),
                .k_cache_addr = ac.k_va,
                .v_cache_addr = ac.v_va,
                .topk_addr = if (need_sparse) self.dAddr(self.sl.dsa_topk) else 0,
                .out_addr = self.dAddr(self.sl.attn_mid),
                .pos_addr = pos_addr,
                .pos0 = pos0,
                .topk = DSA_TOPK,
                .scale = 0.0625,
            };
            try sink.dispatch(&self.kernels.sparse_mqa_sdpa, .{ MQA_NH, S, 1 }, .{ 256, 1, 1 }, &sdpa_a);
            sink.barrier();

            try self.emitLinear(sink, self.dAddr(self.sl.attn_mid), aw.wo, self.dAddr(self.sl.attn_out), 0, DIM, MQA_Q_DIM, S, 0);
            sink.barrier();
        }

        const ww = kabi.M5WideWriteArgs{
            .streams_addr = self.dAddr(self.sl.streams),
            .update1_addr = self.dAddr(self.sl.attn_out),
            .w0 = lw.attn_write.w[0],
            .w1 = lw.attn_write.w[1],
            .w2 = lw.attn_write.w[2],
            .ret0 = lw.attn_write.ret[0],
            .ret1 = lw.attn_write.ret[1],
            .ret2 = lw.attn_write.ret[2],
            .dim = DIM,
            .mode = 0,
        };
        try sink.queueWideWrite(&self.kernels, ww, S);
    }

    fn emitDenseFfn(self: *Mistral5Nv, sink: *DispatchSink, lw: *const LayerWeights, S: u32) !void {
        const rn = kabi.M5WideReadNormArgs{
            .streams_addr = self.dAddr(self.sl.streams),
            .norm1_w_addr = lw.ffn_norm,
            .out1_addr = self.dAddr(self.sl.x_norm),
            .r1_0 = lw.ffn_read.r[0],
            .r1_1 = lw.ffn_read.r[1],
            .r1_2 = lw.ffn_read.r[2],
            .eps = NORM_EPS,
            .dim = DIM,
            .num_streams = NUM_STREAMS,
        };
        try sink.emitWideReadNorm(&self.kernels, rn, S, true);
        try self.emitLinear(sink, self.dAddr(self.sl.x_norm), lw.dense_ffn.w1, self.dAddr(self.sl.ffn_mid), 0, DENSE_FFN_INTER, DIM, S, 1);
        sink.barrier();
        try self.emitLinear(sink, self.dAddr(self.sl.ffn_mid), lw.dense_ffn.w2, self.dAddr(self.sl.sh_out), 0, DIM, DENSE_FFN_INTER, S, 0);
        sink.barrier();

        const ww = kabi.M5WideWriteArgs{
            .streams_addr = self.dAddr(self.sl.streams),
            .update1_addr = self.dAddr(self.sl.sh_out),
            .w0 = lw.ffn_write.w[0],
            .w1 = lw.ffn_write.w[1],
            .w2 = lw.ffn_write.w[2],
            .ret0 = lw.ffn_write.ret[0],
            .ret1 = lw.ffn_write.ret[1],
            .ret2 = lw.ffn_write.ret[2],
            .dim = DIM,
            .mode = 0,
        };
        try sink.queueWideWrite(&self.kernels, ww, S);
    }

    fn emitMoePre(self: *Mistral5Nv, sink: *DispatchSink, lw: *const LayerWeights, S: u32, use_hybrid: bool) !void {
        const mw = &lw.moe;
        // ALWAYS keep lat_in, moe_idx, and moe_w in 1.8 TB/s VRAM for hot GPU experts!
        // In hybrid decode, m5_moe_router mirrors lat_in + idx + w to host-mapped io_buf right before sysBarrier(),
        // eliminating 840 MiB/token of uncached PCIe reads by hot GPU experts & guaranteeing GPU->CPU visibility!
        const rn = kabi.M5WideReadNormArgs{
            .streams_addr = self.dAddr(self.sl.streams),
            .norm1_w_addr = lw.ffn_norm,
            .out1_addr = self.dAddr(self.sl.x_norm),
            .r1_0 = lw.ffn_read.r[0],
            .r1_1 = lw.ffn_read.r[1],
            .r1_2 = lw.ffn_read.r[2],
            .eps = NORM_EPS,
            .dim = DIM,
            .num_streams = NUM_STREAMS,
        };
        // Fused wide_write_read_norm runs CONCURRENTLY with shortcut gate_w & down_proj!
        try sink.emitWideReadNorm(&self.kernels, rn, S, false);
        try self.emitLinear(sink, self.dAddr(self.sl.shortcut), mw.gate_w, self.dAddr(self.sl.moe_logits), 0, MOE_NUM_EXPERTS, DIM, S, 2);
        try self.emitLinear(sink, self.dAddr(self.sl.shortcut), mw.down_proj, self.dAddr(self.sl.lat_in), 0, MOE_LATENT, DIM, S, 0);
        sink.barrier();

        const rtr = kabi.M5MoeRouterArgs{
            .logits_f32_addr = self.dAddr(self.sl.moe_logits),
            .bias_f32_addr = mw.router_biases,
            .idx_out_addr = self.dAddr(self.sl.moe_idx),
            .w_out_addr = self.dAddr(self.sl.moe_w),
            .hyb_idx_out_addr = if (use_hybrid) self.ioAddr(self.io_layout.hyb_idx) else 0,
            .hyb_w_out_addr = if (use_hybrid) self.ioAddr(self.io_layout.hyb_w) else 0,
            .hyb_lat_src_addr = if (use_hybrid) self.dAddr(self.sl.lat_in) else 0,
            .hyb_lat_dst_addr = if (use_hybrid) self.ioAddr(self.io_layout.hyb_lat_in) else 0,
            .num_experts = MOE_NUM_EXPERTS,
            .top_k = MOE_TOP_K,
            .routed_scale = MOE_ROUTED_SCALE,
            .lat_dim = MOE_LATENT,
        };
        try sink.dispatch(&self.kernels.moe_router, .{ S, 1, 1 }, .{ 256, 1, 1 }, &rtr);
        if (use_hybrid) {
            sink.sysBarrier();
        } else {
            sink.barrier();
        }
    }

    fn emitMoeUpAndWrite(self: *Mistral5Nv, sink: *DispatchSink, lw: *const LayerWeights, S: u32) !void {
        const mw = &lw.moe;
        try self.emitLinear(sink, self.dAddr(self.sl.lat_norm), mw.up_proj, self.dAddr(self.sl.routed_out), 0, DIM, MOE_LATENT, S, 0);
        sink.barrier();
        const ww = kabi.M5WideWriteArgs{
            .streams_addr = self.dAddr(self.sl.streams),
            .update1_addr = self.dAddr(self.sl.sh_out),
            .update2_addr = self.dAddr(self.sl.routed_out),
            .w0 = lw.ffn_write.w[0],
            .w1 = lw.ffn_write.w[1],
            .w2 = lw.ffn_write.w[2],
            .ret0 = lw.ffn_write.ret[0],
            .ret1 = lw.ffn_write.ret[1],
            .ret2 = lw.ffn_write.ret[2],
            .dim = DIM,
            .mode = 0,
        };
        try sink.queueWideWrite(&self.kernels, ww, S);
    }

    fn emitFoldedRoutedNorm(self: *Mistral5Nv, sink: *DispatchSink, mw: *const MoeWeights, S: u32) !void {
        // Exact FP32 merge + RMSNorm of GPU hot sum (`lat_out`) + CPU cold sum (`hyb_cpu_out`),
        // folded as Node 0 of the next pre/tail ReplayGraph -> zero extra compute kicks!
        const rn_lat = kabi.M5WideReadNormArgs{
            .streams_addr = self.dAddr(self.sl.lat_out),
            .norm1_w_addr = mw.routed_norm,
            .out1_addr = self.dAddr(self.sl.lat_norm),
            .add_f32_addr = self.ioAddr(self.io_layout.hyb_cpu_out),
            .eps = NORM_EPS,
            .dim = MOE_LATENT,
            .num_streams = 1,
            .in_f32 = 1,
        };
        try sink.dispatch(&self.kernels.wide_read_norm, .{ S, 1, 1 }, .{ 256, 1, 1 }, &rn_lat);
        sink.barrier();
    }

    fn recordHybridOvSegment(self: *Mistral5Nv, sink: *DispatchSink, mi: usize, S: u32) !void {
        const cur_li = self.moe_layer_idx[mi];
        const mw = &self.layers[cur_li].moe;

        // Shared W1 and Hot Routed W1 are 100% independent -> execute CONCURRENTLY on SMs!
        try self.emitLinear(sink, self.dAddr(self.sl.x_norm), mw.sh_w1, self.dAddr(self.sl.ffn_mid), 0, MOE_SHARED_INTER, DIM, S, 1);
        const w1_a = kabi.M5MoeW1TierArgs{
            .x_addr = self.dAddr(self.sl.lat_in),
            .table_addr = mw.table_va,
            .idx_addr = self.dAddr(self.sl.moe_idx),
            .out_addr = self.dAddr(self.sl.moe_mid),
            .H = MOE_INTER,
            .K = MOE_LATENT,
            .top_k = MOE_TOP_K,
            .skip_cold = 1,
        };
        try sink.dispatch(&self.kernels.mxfp4_moe_w1_tier, .{ MOE_INTER / 4, MOE_TOP_K, S }, .{ 128, 1, 1 }, &w1_a);
        sink.barrier();

        // Shared W2 and Hot Routed W2 (exact FP32 -> 0.0f when all cold!) execute CONCURRENTLY on SMs!
        try self.emitLinear(sink, self.dAddr(self.sl.ffn_mid), mw.sh_w2, self.dAddr(self.sl.sh_out), 0, DIM, MOE_SHARED_INTER, S, 0);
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
            .skip_cold = 1 | 2, // bit 0 = skip_cold, bit 1 = exact FP32 output
        };
        try sink.dispatch(&self.kernels.mxfp4_moe_w2_tier, .{ MOE_LATENT / 4, S, 1 }, .{ 128, 1, 1 }, &w2_a);
        sink.barrier();
    }

    fn recordHybridPreSegment(self: *Mistral5Nv, sink: *DispatchSink, mi: usize, S: u32, pos0: u32, pos_addr: u64, need_sparse: bool, src_bank: u2) !void {
        const cur_li = self.moe_layer_idx[mi];
        const use_3bank_s2 = (S == 2);
        if (mi == 0) {
            const emb_args = kabi.M5EmbedWideArgs{
                .w_addr = self.tok_embeddings,
                .out_bf16 = self.dAddr(self.sl.streams),
                .tok_ids_addr = self.ioAddr(self.io_layout.tok_ids),
                .tok_id = 0,
                .dim = DIM,
                .vocab_size = VOCAB,
                .tile_count = NUM_STREAMS,
            };
            try sink.dispatch(&self.kernels.embed_wide, .{ S, 1, 1 }, .{ 256, 1, 1 }, &emb_args);
            sink.barrier();
            for (0..cur_li) |li| {
                const lw = &self.layers[li];
                if (lw.desc.kind == .dense_ffn_only) {
                    try self.emitDenseFfn(sink, lw, S);
                } else {
                    try self.emitMixer(sink, lw, S, pos0, pos_addr, need_sparse, src_bank, use_3bank_s2);
                }
            }
        } else {
            const prev_li = self.moe_layer_idx[mi - 1];
            try self.emitFoldedRoutedNorm(sink, &self.layers[prev_li].moe, S);
            try self.emitMoeUpAndWrite(sink, &self.layers[prev_li], S);
            for (prev_li + 1 .. cur_li) |li| {
                const lw = &self.layers[li];
                if (lw.desc.kind == .dense_ffn_only) {
                    try self.emitDenseFfn(sink, lw, S);
                } else {
                    try self.emitMixer(sink, lw, S, pos0, pos_addr, need_sparse, src_bank, use_3bank_s2);
                }
            }
        }
        try self.emitMixer(sink, &self.layers[cur_li], S, pos0, pos_addr, need_sparse, src_bank, use_3bank_s2);
        try self.emitMoePre(sink, &self.layers[cur_li], S, true);
    }

    fn recordHybridTailSegment(self: *Mistral5Nv, sink: *DispatchSink, S: u32, src_bank: u2) !void {
        const last_li = self.moe_layer_idx[self.num_moe - 1];
        const use_3bank_s2 = (S == 2);
        try self.emitFoldedRoutedNorm(sink, &self.layers[last_li].moe, S);
        try self.emitMoeUpAndWrite(sink, &self.layers[last_li], S);
        for (last_li + 1 .. self.num_layers) |li| {
            const lw = &self.layers[li];
            if (lw.desc.kind == .dense_ffn_only) {
                try self.emitDenseFfn(sink, lw, S);
            } else {
                try self.emitMixer(sink, lw, S, 0, self.ioAddr(self.io_layout.cur_pos), false, src_bank, use_3bank_s2);
            }
        }
        const rn_out = kabi.M5WideReadNormArgs{
            .streams_addr = self.dAddr(self.sl.streams),
            .norm1_w_addr = self.output_norm,
            .out1_addr = self.dAddr(self.sl.x_norm),
            .r1_0 = self.readout_read.r[0],
            .r1_1 = self.readout_read.r[1],
            .r1_2 = self.readout_read.r[2],
            .eps = NORM_EPS,
            .dim = DIM,
            .num_streams = NUM_STREAMS,
        };
        try sink.emitWideReadNorm(&self.kernels, rn_out, S, true);
        if (S == 2) {
            if (self.mtp) |*mw| {
                // Save un-normalized wide-residual readout vectors `h_save[0..1]` for MTP observe/draft!
                const sv = kabi.M5MtpMixArgs{
                    .emb_w_addr = self.tok_embeddings,
                    .tok_ids_addr = self.ioAddr(self.io_layout.tok_ids),
                    .h_addr = self.dAddr(self.sl.streams),
                    .norm_e_addr = mw.norm_e,
                    .norm_h_addr = mw.norm_h,
                    .out_eh_addr = self.dAddr(self.sl.mtp_eh),
                    .h_save_addr = self.dAddr(self.sl.mtp_h_save),
                    .r0 = self.readout_read.r[0],
                    .r1 = self.readout_read.r[1],
                    .r2 = self.readout_read.r[2],
                    .eps = NORM_EPS,
                    .dim = DIM,
                    .vocab_size = VOCAB,
                    .num_streams = NUM_STREAMS,
                    .flags = 0,
                };
                try sink.dispatch(&self.kernels.mtp_mix, .{ 2, 1, 1 }, .{ 256, 1, 1 }, &sv);
                sink.barrier();
            }
        }
        try self.emitLmHead(sink, true, S);
    }

    fn ensureDecodeGraphs(self: *Mistral5Nv) !void {
        if (self.tail_graph != null) return;
        const pos_va = self.ioAddr(self.io_layout.cur_pos);
        for (0..self.num_moe) |mi| {
            const cur_li = self.moe_layer_idx[mi];
            const is_mqa = (self.layers[cur_li].desc.kind == .mqa_moe);
            self.pre_graph_has_mqa[mi] = is_mqa;
            if (self.pre_graphs[mi] == null) {
                var g = hal.nv_replay.NvReplayGraph.init(self.allocator);
                errdefer g.deinit(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, &self.dev.nv.compute);
                var sink = DispatchSink{ .dev = self.dev, .graph = &g };
                try self.recordHybridPreSegment(&sink, mi, 1, 0, pos_va, false, 0);
                try g.compileFlatVram(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, &self.dev.nv.copy);
                self.pre_graphs[mi] = g;
            }
            if (is_mqa and self.sparse_pre_graphs[mi] == null) {
                var sg = hal.nv_replay.NvReplayGraph.init(self.allocator);
                errdefer sg.deinit(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, &self.dev.nv.compute);
                var ssink = DispatchSink{ .dev = self.dev, .graph = &sg };
                try self.recordHybridPreSegment(&ssink, mi, 1, 0, pos_va, true, 0);
                try sg.compileFlatVram(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, &self.dev.nv.copy);
                self.sparse_pre_graphs[mi] = sg;
            }
            if (self.ov_graphs[mi] == null) {
                var og = hal.nv_replay.NvReplayGraph.init(self.allocator);
                errdefer og.deinit(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, &self.dev.nv.compute);
                var osink = DispatchSink{ .dev = self.dev, .graph = &og };
                try self.recordHybridOvSegment(&osink, mi, 1);
                try og.compileFlatVram(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, &self.dev.nv.copy);
                self.ov_graphs[mi] = og;
            }
        }
        if (self.tail_graph == null) {
            var tg = hal.nv_replay.NvReplayGraph.init(self.allocator);
            errdefer tg.deinit(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, &self.dev.nv.compute);
            var tsink = DispatchSink{ .dev = self.dev, .graph = &tg };
            try self.recordHybridTailSegment(&tsink, 1, 0);
            try tg.compileFlatVram(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, &self.dev.nv.copy);
            self.tail_graph = tg;
        }
    }

    fn ensureS2DecodeGraphs(self: *Mistral5Nv) !void {
        if (self.s2_graphs_ready) return;
        const pos_va = self.ioAddr(self.io_layout.cur_pos);
        for (0..self.num_moe) |mi| {
            const cur_li = self.moe_layer_idx[mi];
            const is_mqa = (self.layers[cur_li].desc.kind == .mqa_moe);
            self.pre_graph_has_mqa[mi] = is_mqa;
            if (self.s2_ov_graphs[mi] == null) {
                var og = hal.nv_replay.NvReplayGraph.init(self.allocator);
                errdefer og.deinit(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, &self.dev.nv.compute);
                var osink = DispatchSink{ .dev = self.dev, .graph = &og };
                try self.recordHybridOvSegment(&osink, mi, 2);
                try og.compileFlatVram(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, &self.dev.nv.copy);
                self.s2_ov_graphs[mi] = og;
            }
            for (0..3) |bi| {
                const bank: u2 = @intCast(bi);
                if (self.s2_pre_graphs[bi][mi] == null) {
                    var g = hal.nv_replay.NvReplayGraph.init(self.allocator);
                    errdefer g.deinit(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, &self.dev.nv.compute);
                    var sink = DispatchSink{ .dev = self.dev, .graph = &g };
                    try self.recordHybridPreSegment(&sink, mi, 2, 0, pos_va, false, bank);
                    try g.compileFlatVram(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, &self.dev.nv.copy);
                    self.s2_pre_graphs[bi][mi] = g;
                }
                if (is_mqa and self.s2_sparse_pre_graphs[bi][mi] == null) {
                    var sg = hal.nv_replay.NvReplayGraph.init(self.allocator);
                    errdefer sg.deinit(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, &self.dev.nv.compute);
                    var ssink = DispatchSink{ .dev = self.dev, .graph = &sg };
                    try self.recordHybridPreSegment(&ssink, mi, 2, 0, pos_va, true, bank);
                    try sg.compileFlatVram(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, &self.dev.nv.copy);
                    self.s2_sparse_pre_graphs[bi][mi] = sg;
                }
            }
        }
        for (0..3) |bi| {
            const bank: u2 = @intCast(bi);
            if (self.s2_tail_graphs[bi] == null) {
                var tg = hal.nv_replay.NvReplayGraph.init(self.allocator);
                errdefer tg.deinit(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, &self.dev.nv.compute);
                var tsink = DispatchSink{ .dev = self.dev, .graph = &tg };
                try self.recordHybridTailSegment(&tsink, 2, bank);
                try tg.compileFlatVram(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, &self.dev.nv.copy);
                self.s2_tail_graphs[bi] = tg;
            }
        }
        self.s2_graphs_ready = true;
    }

    /// Ultra-fast `S=1` Hybrid CPU+GPU decode:
    ///   - Only **57 VRAM ReplayGraph kicks** & **29 host waits** per token (down from 169 kicks / 57 waits!)
    ///   - Concurrent `(sh_w1 || hot_w1) -> (sh_w2 || hot_w2)` in `ov_graphs[mi]` overlapped with CPU cold!
    ///   - Zero CPU wait on `ov_graphs[mi]`: hardware WFI orders `ov_graphs[mi]` before folded `rn_lat` in `pre_graphs[mi+1]`!
    ///   - Global end-of-token top-4 admission-gated promotion across all 28 MoE layers!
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
        try self.ensureDecodeGraphs();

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
                try self.emitMixer(&sink, lw, S, pos0, 0, need_sparse, 0, false);
                if (do_prof) {
                    try self.dev.nv.compute.chan.wait(sink.last_comp, STEP_TIMEOUT_NS);
                    const dt = monoNs() -| tm0;
                    if (d.kind == .mqa_moe) self.profile.pref_mqa_ns += dt else self.profile.pref_gdp_ns += dt;
                }
            }

            if (d.kind == .dense_ffn_only) {
                const tf0 = if (do_prof) monoNs() else 0;
                try self.emitDenseFfn(&sink, lw, S);
                if (do_prof) {
                    try self.dev.nv.compute.chan.wait(sink.last_comp, STEP_TIMEOUT_NS);
                    self.profile.pref_dense_ffn_ns += monoNs() -| tf0;
                }
            } else if (d.kind == .gdp_moe or d.kind == .mqa_moe) {
                const mw = &lw.moe;
                const tmp0 = if (do_prof) monoNs() else 0;
                try self.emitMoePre(&sink, lw, S, false);
                if (do_prof) {
                    try self.dev.nv.compute.chan.wait(sink.last_comp, STEP_TIMEOUT_NS);
                    self.profile.pref_moe_pre_ns += monoNs() -| tmp0;
                }

                // Shared expert
                const tsh0 = if (do_prof) monoNs() else 0;
                try self.emitLinear(&sink, self.dAddr(self.sl.x_norm), mw.sh_w1, self.dAddr(self.sl.ffn_mid), 0, MOE_SHARED_INTER, DIM, S, 1);
                try self.emitLinear(&sink, self.dAddr(self.sl.ffn_mid), mw.sh_w2, self.dAddr(self.sl.sh_out), 0, DIM, MOE_SHARED_INTER, S, 0);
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
                    try self.emitMoeUpAndWrite(&sink, lw, S);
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
                    try self.emitMoeUpAndWrite(&sink, lw, S);
                    if (do_prof) {
                        try self.dev.nv.compute.chan.wait(sink.last_comp, STEP_TIMEOUT_NS);
                        self.profile.pref_moe_post_ns += monoNs() -| tpo1;
                    }
                }
            }
        }

        try sink.flushWideWrite(&self.kernels);
        if (self.mtp != null) {
            try self.observeMtpFromStreams(&sink, pos0, S);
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

        try self.emitLmHead(&sink, false, 1);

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
    fn emitMtpObserveOnly(
        self: *Mistral5Nv,
        sink: *DispatchSink,
        mw: *const MtpWeights,
        tok_ids_addr: u64,
        h_addr: u64,
        num_streams: u32,
        mtp_pos0: u32,
        S: u32,
    ) !void {
        const mix = kabi.M5MtpMixArgs{
            .emb_w_addr = self.tok_embeddings,
            .tok_ids_addr = tok_ids_addr,
            .h_addr = h_addr,
            .norm_e_addr = mw.norm_e,
            .norm_h_addr = mw.norm_h,
            .out_eh_addr = self.dAddr(self.sl.mtp_eh),
            .h_save_addr = 0,
            .r0 = self.readout_read.r[0],
            .r1 = self.readout_read.r[1],
            .r2 = self.readout_read.r[2],
            .eps = NORM_EPS,
            .dim = DIM,
            .vocab_size = VOCAB,
            .num_streams = num_streams,
            .flags = 0,
        };
        try sink.dispatch(&self.kernels.mtp_mix, .{ S, 1, 1 }, .{ 256, 1, 1 }, &mix);
        try self.emitLinear(sink, self.dAddr(self.sl.mtp_eh), mw.eh_linear, self.dAddr(self.sl.mtp_x), 0, DIM, DIM * 2, S, 0);

        const rn = kabi.M5WideReadNormArgs{
            .streams_addr = self.dAddr(self.sl.mtp_x),
            .norm1_w_addr = mw.attn_norm,
            .out1_addr = self.dAddr(self.sl.x_norm),
            .eps = NORM_EPS,
            .dim = DIM,
            .num_streams = 1,
        };
        try sink.dispatch(&self.kernels.wide_read_norm, .{ S, 1, 1 }, .{ 256, 1, 1 }, &rn);

        const aw = &mw.mqa;
        const ac = &mw.kv_cache;
        try self.emitLinear(sink, self.dAddr(self.sl.x_norm), aw.wk, self.dAddr(self.sl.k_buf), 0, MQA_KV_DIM, DIM, S, 0);
        try self.emitLinear(sink, self.dAddr(self.sl.x_norm), aw.wv, self.dAddr(self.sl.v_buf), 0, MQA_KV_DIM, DIM, S, 0);
        try self.emitLinear(sink, self.dAddr(self.sl.x_norm), aw.idx_wk, self.dAddr(self.sl.dsa_k), 0, DSA_HD, DIM, S, 0);

        const kvs = kabi.M5KvStoreArgs{
            .k_in_addr = self.dAddr(self.sl.k_buf),
            .v_in_addr = self.dAddr(self.sl.v_buf),
            .k_cache_addr = ac.k_va,
            .v_cache_addr = ac.v_va,
            .pos_addr = 0,
            .pos0 = mtp_pos0,
            .S = S,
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
        try sink.dispatch(&self.kernels.kv_store, .{ S, 1, 1 }, .{ 32, 1, 1 }, &kvs);
        try sink.dispatch(&self.kernels.layernorm, .{ S, 1, 1 }, .{ 256, 1, 1 }, &kn);
    }

    /// Observe all causal MTP `(token_{p+1}, h_p)` pairs from the current `forwardBatch` streams
    /// and save `h_{pos0+S-1}` into `sl.mtp_prev_tail` for subsequent chunks or `mtpDraftInitial`.
    fn observeMtpFromStreams(self: *Mistral5Nv, sink: *DispatchSink, pos0: u32, S: u32) !void {
        const mw = &(self.mtp orelse return);
        if (pos0 > 0 and !self.mtp_ready) return;

        // 1. Pair `tokens[0]` with previously saved `h_{pos0-1}` in `sl.mtp_prev_tail`
        if (pos0 > 0 and self.mtp_ready) {
            if (self.mtp_pos == pos0) self.mtp_pos = pos0 - 1;
            try self.emitMtpObserveOnly(
                sink,
                mw,
                self.ioAddr(self.io_layout.tok_ids),
                self.dAddr(self.sl.mtp_prev_tail),
                1,
                pos0 - 1,
                1,
            );
            self.mtp_pos = pos0;
        } else {
            self.mtp_pos = 0;
        }

        // 2. Pair `tokens[1..S-1]` with `sl.streams[0..S-2]`
        if (S > 1) {
            try self.emitMtpObserveOnly(
                sink,
                mw,
                self.ioAddr(self.io_layout.tok_ids) + 4,
                self.dAddr(self.sl.streams),
                NUM_STREAMS,
                pos0,
                S - 1,
            );
            self.mtp_pos = pos0 + S - 1;
        }

        // 3. Save `h_{pos0+S-1}` (un-normalized wide readout of `sl.streams[S-1]`) into `sl.mtp_prev_tail`
        const last_streams_va = self.dAddr(self.sl.streams) + @as(u64, S - 1) * NUM_STREAMS * DIM * 2;
        const sv = kabi.M5MtpMixArgs{
            .emb_w_addr = self.tok_embeddings,
            .tok_ids_addr = self.ioAddr(self.io_layout.tok_ids),
            .h_addr = last_streams_va,
            .norm_e_addr = mw.norm_e,
            .norm_h_addr = mw.norm_h,
            .out_eh_addr = self.dAddr(self.sl.mtp_eh),
            .h_save_addr = self.dAddr(self.sl.mtp_prev_tail),
            .r0 = self.readout_read.r[0],
            .r1 = self.readout_read.r[1],
            .r2 = self.readout_read.r[2],
            .eps = NORM_EPS,
            .dim = DIM,
            .vocab_size = VOCAB,
            .num_streams = NUM_STREAMS,
            .flags = 0,
        };
        try sink.dispatch(&self.kernels.mtp_mix, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &sv);
        self.mtp_ready = true;
    }

    /// Execute full 1-token `mtp_layers.0` forward + FP8 draft LM head at `mtp_pos0`,
    /// returning the drafted next token ID and updating `mtp_kv[mtp_pos0]` + `sl.mtp_prev_tail`.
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
        try self.emitLinear(&sink, self.dAddr(self.sl.mtp_eh), mw.eh_linear, self.dAddr(self.sl.mtp_x), 0, DIM, DIM * 2, 1, 0);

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
        try self.emitLinear(&sink, self.dAddr(self.sl.x_norm), aw.wq, self.dAddr(self.sl.q_buf), 0, MQA_Q_DIM, DIM, 1, 0);
        try self.emitLinear(&sink, self.dAddr(self.sl.x_norm), aw.wk, self.dAddr(self.sl.k_buf), 0, MQA_KV_DIM, DIM, 1, 0);
        try self.emitLinear(&sink, self.dAddr(self.sl.x_norm), aw.wv, self.dAddr(self.sl.v_buf), 0, MQA_KV_DIM, DIM, 1, 0);
        try self.emitLinear(&sink, self.dAddr(self.sl.x_norm), aw.idx_wk, self.dAddr(self.sl.dsa_k), 0, DSA_HD, DIM, 1, 0);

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
            try self.emitLinear(&sink, self.dAddr(self.sl.dsa_q_norm), aw.idx_wq_b, self.dAddr(self.sl.dsa_q), 0, DSA_Q_DIM, DIM, 1, 0);
            try self.emitLinear(&sink, self.dAddr(self.sl.x_norm), aw.idx_weights_proj, self.dAddr(self.sl.dsa_w), 0, DSA_NH, DIM, 1, 2);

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
        try self.emitLinear(&sink, self.dAddr(self.sl.attn_mid), aw.wo, self.dAddr(self.sl.attn_out), 0, DIM, MQA_Q_DIM, 1, 0);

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
        try self.emitLinear(&sink, self.dAddr(self.sl.shortcut), moe.gate_w, self.dAddr(self.sl.moe_logits), 0, MOE_NUM_EXPERTS, DIM, 1, 2);
        try self.emitLinear(&sink, self.dAddr(self.sl.shortcut), moe.down_proj, self.dAddr(self.sl.lat_in), 0, MOE_LATENT, DIM, 1, 0);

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
            try self.emitLinear(&sink, self.dAddr(self.sl.x_norm), moe.sh_w1, self.dAddr(self.sl.ffn_mid), 0, MOE_SHARED_INTER, DIM, 1, 1);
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
            try self.emitLinear(&sink, self.dAddr(self.sl.ffn_mid), moe.sh_w2, self.dAddr(self.sl.sh_out), 0, DIM, MOE_SHARED_INTER, 1, 0);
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

            try self.emitFoldedRoutedNorm(&sink, moe, 1);
        } else {
            try self.emitLinear(&sink, self.dAddr(self.sl.x_norm), moe.sh_w1, self.dAddr(self.sl.ffn_mid), 0, MOE_SHARED_INTER, DIM, 1, 1);
            try self.emitLinear(&sink, self.dAddr(self.sl.ffn_mid), moe.sh_w2, self.dAddr(self.sl.sh_out), 0, DIM, MOE_SHARED_INTER, 1, 0);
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

        try self.emitLinear(&sink, self.dAddr(self.sl.lat_norm), moe.up_proj, self.dAddr(self.sl.routed_out), 0, DIM, MOE_LATENT, 1, 0);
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
        try self.emitLinear(&sink, self.dAddr(self.sl.x_norm), draft_lm, self.dAddr(self.sl.logits_f32), 0, VOCAB, DIM, 1, 2);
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
        try self.ensureS2DecodeGraphs();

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
            try self.emitMtpObserveOnly(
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
