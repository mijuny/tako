//! Apple AGX (G13X/G13D) Mistral 5 Nano Kernel ABI & Embedded `.agxbin` Loader.
//!
//! All 23 kernels are compiled AOT from `src/kernels/apple/mistral5/*.comp` via
//! `./scripts/build_agx_bins.sh` and embedded statically into `tako` (zero libc,
//! zero libvulkan, zero libdrm, zero runtime shader compiler).

const std = @import("std");
const agxbin = @import("../../hal/apple/agxbin.zig");
const replay = @import("../../hal/apple/replay.zig");

pub const MISTRAL5_G13X_AGXBIN: []const u8 = @embedFile("agxbin/mistral5_g13x.agxbin");

pub const EXP_OFF_W1: u64 = 0;
pub const EXP_OFF_W1S: u64 = 1_572_864;
pub const EXP_OFF_W2: u64 = 1_671_168;
pub const EXP_OFF_W2S: u64 = 3_244_032;
pub const EXP_TOTAL_BYTES: u64 = 3_342_336; // 3.1875 MiB exact

pub const EmbedWideArgs = extern struct {
    w_addr: u64,
    out_bf16: u64,
    tok_ids_addr: u64,
    tok_id: u32,
    dim: u32,
    vocab_size: u32,
    tile_count: u32,
};

pub const WideReadNormArgs = extern struct {
    streams_addr: u64,
    norm1_w_addr: u64,
    out1_addr: u64,
    norm2_w_addr: u64 = 0,
    out2_addr: u64 = 0,
    add_f32_addr: u64 = 0,
    r1_0: f32 = 1.0,
    r1_1: f32 = 0.0,
    r1_2: f32 = 0.0,
    r2_0: f32 = 0.0,
    r2_1: f32 = 0.0,
    r2_2: f32 = 0.0,
    eps: f32 = 1e-5,
    dim: u32,
    num_streams: u32 = 3,
    in_f32: u32 = 0,
};

pub const WideWriteArgs = extern struct {
    streams_addr: u64,
    update1_addr: u64,
    update2_addr: u64 = 0,
    w0: f32 = 0.0,
    w1: f32 = 0.0,
    w2: f32 = 0.0,
    ret0: f32 = 1.0,
    ret1: f32 = 1.0,
    ret2: f32 = 1.0,
    dim: u32,
    mode: u32 = 0,
};

pub const Bf16MatmulArgs = extern struct {
    x_addr: u64,
    w_addr: u64,
    y_addr: u64,
    extra_addr: u64 = 0,
    M: u32,
    K: u32,
    S: u32,
    out_mode: u32 = 0,
};

pub const Fp8MatmulArgs = extern struct {
    x_addr: u64,
    w_addr: u64,
    s_addr: u64,
    y_addr: u64,
    extra_addr: u64 = 0,
    M: u32,
    K: u32,
    S: u32,
    out_mode: u32 = 0,
};

pub const GdpConvArgs = extern struct {
    x_addr: u64,
    state_addr: u64,
    w_addr: u64,
    out_addr: u64,
    C: u32,
    S: u32,
    state_out_addr: u64 = 0,
    state_keep1_addr: u64 = 0,
    state_keep2_addr: u64 = 0,
    state_keep3_addr: u64 = 0,
};

pub const GdpDeltaH3Args = extern struct {
    q_addr: u64,
    k_addr: u64,
    v_addr: u64,
    beta_addr: u64,
    decay_addr: u64,
    neg_exp_a_addr: u64,
    dt_bias_addr: u64,
    z_addr: u64,
    o_norm_addr: u64,
    state_addr: u64,
    out_addr: u64,
    S: u32,
    norm_eps: f32 = 1e-5,
    state_out_addr: u64 = 0,
    state_keep1_addr: u64 = 0,
    state_keep2_addr: u64 = 0,
    state_keep3_addr: u64 = 0,
};

pub const LayerNormArgs = extern struct {
    x_addr: u64,
    w_addr: u64,
    b_addr: u64,
    out_addr: u64,
    pos_addr: u64 = 0,
    dim: u32,
    dst_pos0: u32 = 0,
    eps: f32 = 1e-6,
    _pad0: u32 = 0,
};

pub const KvStoreArgs = extern struct {
    k_in_addr: u64,
    v_in_addr: u64,
    k_cache_addr: u64,
    v_cache_addr: u64,
    pos_addr: u64 = 0,
    pos0: u32,
    S: u32,
};

pub const DsaScoreArgs = extern struct {
    q_idx_addr: u64,
    k_idx_cache: u64,
    w_idx_addr: u64,
    scores_addr: u64,
    pos_addr: u64 = 0,
    pos0: u32,
    kv_stride: u32,
    S: u32,
    num_wgs_x: u32,
};

pub const DsaTopkArgs = extern struct {
    scores_addr: u64,
    topk_addr: u64,
    pos_addr: u64 = 0,
    tmp_addr: u64 = 0,
    pos0: u32,
    kv_stride: u32,
    topk: u32,
    num_wgs_x: u32 = 1,
    phase: u32 = 0,
    shift: u32 = 0,
};

pub const SparseMqaSdpaArgs = extern struct {
    q_addr: u64,
    k_cache_addr: u64,
    v_cache_addr: u64,
    topk_addr: u64 = 0,
    out_addr: u64,
    pos_addr: u64 = 0,
    split_addr: u64 = 0,
    pos0: u32,
    topk: u32 = 2048,
    scale: f32 = 0.0625,
    num_splits: u32 = 1,
    phase: u32 = 0,
    _pad0: u32 = 0,
};

pub const MoeRouterArgs = extern struct {
    logits_f32_addr: u64,
    bias_f32_addr: u64,
    idx_out_addr: u64,
    w_out_addr: u64,
    num_experts: u32 = 512,
    top_k: u32 = 10,
    routed_scale: f32 = 3.16,
    _pad0: u32 = 0,
};

pub const MoeW1Args = extern struct {
    x_addr: u64,
    experts_base_va: u64,
    idx_addr: u64,
    out_addr: u64,
    H: u32 = 4096,
    K: u32 = 768,
    top_k: u32 = 10,
    _pad0: u32 = 0,
};

pub const MoeW2Args = extern struct {
    mid_addr: u64,
    experts_base_va: u64,
    idx_addr: u64,
    rw_addr: u64,
    out_addr: u64,
    M: u32 = 768,
    K: u32 = 4096,
    top_k: u32 = 10,
    out_f32: u32 = 1,
};

pub const MoeGroupArgs = extern struct {
    idx_addr: u64,
    tile_expert_addr: u64,
    tile_count_addr: u64,
    tile_sk_addr: u64,
    num_tiles_addr: u64,
    total_pairs: u32,
    max_tiles: u32,
    tile_t: u32, // 16 (S <= 512) or 32 (S == 1024); explicit (no default)
    _pad: u32 = 0,
};

pub const MoeW1GroupedArgs = extern struct {
    x_addr: u64,
    experts_base_va: u64,
    tile_expert_addr: u64,
    tile_count_addr: u64,
    tile_sk_addr: u64,
    num_tiles_addr: u64,
    out_addr: u64,
    H: u32 = 4096,
    K: u32 = 768,
};

pub const MoeW2GroupedArgs = extern struct {
    mid_addr: u64,
    experts_base_va: u64,
    tile_expert_addr: u64,
    tile_count_addr: u64,
    tile_sk_addr: u64,
    num_tiles_addr: u64,
    out_addr: u64,
    M: u32 = 768,
    K: u32 = 4096,
};

pub const MoeCombineArgs = extern struct {
    moe_out_addr: u64,
    idx_addr: u64,
    rw_addr: u64,
    out_addr: u64,
    M: u32 = 768,
    top_k: u32 = 10,
};

pub const MoeCombineNormArgs = extern struct {
    moe_out_addr: u64,
    idx_addr: u64,
    rw_addr: u64,
    norm_w_addr: u64,
    out_addr: u64,
    M: u32 = 768,
    top_k: u32 = 10,
    eps: f32 = 1e-5,
    _pad0: u32 = 0,
};

pub const GdpConvDeltaH3Args = extern struct {
    q_addr: u64,
    k_addr: u64,
    v_addr: u64,
    beta_addr: u64,
    decay_addr: u64,
    neg_exp_a_addr: u64,
    dt_bias_addr: u64,
    z_addr: u64,
    o_norm_addr: u64,
    state_addr: u64,
    out_addr: u64,
    q_conv_w_addr: u64,
    k_conv_w_addr: u64,
    v_conv_w_addr: u64,
    conv_state_addr: u64,
    conv_out_addr: u64 = 0,
    conv_keep1_addr: u64 = 0,
    conv_keep2_addr: u64 = 0,
    conv_keep3_addr: u64 = 0,
    state_out_addr: u64 = 0,
    state_keep1_addr: u64 = 0,
    state_keep2_addr: u64 = 0,
    state_keep3_addr: u64 = 0,
    S: u32,
    norm_eps: f32 = 1e-5,
};

pub const ArgmaxF32Args = extern struct {
    logits_f32: u64,
    part_val_addr: u64,
    part_idx_addr: u64,
    out_tok_addr: u64,
    out_val_addr: u64,
    cand_cnt_addr: u64,
    guard_addr: u64 = 0,
    vocab_size: u32,
    phase: u32,
    num_wgs_x: u32,
    _pad0: u32 = 0,
};

pub const CandCompactF32Args = extern struct {
    logits_f32: u64,
    out_val_addr: u64,
    cand_cnt_addr: u64,
    cand_ids_addr: u64,
    cand_vals_addr: u64,
    delta_addr: u64 = 0,
    guard_addr: u64 = 0,
    vocab_size: u32,
    max_cands: u32,
    delta: f32,
    num_wgs_x: u32,
};

pub const LmCsFilterArgs = extern struct {
    x_addr: u64,
    x_save_addr: u64 = 0,
    logits_fp8_addr: u64,
    err_coeff_addr: u64,
    part_lb_addr: u64,
    max_lb_addr: u64,
    x_norm_addr: u64,
    rescore_cnt_addr: u64,
    rescore_ids_addr: u64,
    overflow_addr: u64,
    delta_addr: u64 = 0,
    vocab_size: u32 = 262144,
    K: u32 = 3072,
    max_rescore: u32 = 2048,
    phase: u32 = 0,
    num_wgs_x: u32 = 256,
    delta: f32 = 0.0,
    _pad0: u32 = 0,
};

pub const LmBf16RescoreArgs = extern struct {
    x_addr: u64,
    w_addr: u64,
    rescore_cnt_addr: u64,
    rescore_ids_addr: u64,
    rescore_vals_addr: u64,
    out_tok_addr: u64,
    out_val_addr: u64,
    cand_cnt_addr: u64,
    cand_ids_addr: u64,
    cand_vals_addr: u64,
    overflow_addr: u64,
    delta_addr: u64 = 0,
    K: u32 = 3072,
    S: u32 = 1,
    max_rescore: u32 = 2048,
    max_cands: u32 = 512,
    phase: u32 = 0,
    delta: f32 = 0.0,
};

pub const GdpNormOutArgs = extern struct {
    yg_addr: u64,
    o_norm_addr: u64,
    out_addr: u64,
    S: u32,
    norm_eps: f32 = 1e-5,
};

pub const WideWriteReadNormArgs = extern struct {
    streams_addr: u64,
    update1_addr: u64,
    update2_addr: u64 = 0,
    norm1_w_addr: u64,
    out1_addr: u64,
    norm2_w_addr: u64 = 0,
    out2_addr: u64 = 0,
    w0: f32 = 0.0,
    w1: f32 = 0.0,
    w2: f32 = 0.0,
    ret0: f32 = 1.0,
    ret1: f32 = 1.0,
    ret2: f32 = 1.0,
    r1_0: f32 = 1.0,
    r1_1: f32 = 0.0,
    r1_2: f32 = 0.0,
    r2_0: f32 = 0.0,
    r2_1: f32 = 0.0,
    r2_2: f32 = 0.0,
    eps: f32 = 1e-5,
    dim: u32 = 3072,
};

pub const MtpMixArgs = extern struct {
    emb_w_addr: u64,
    tok_ids_addr: u64,
    h_addr: u64,
    norm_e_addr: u64,
    norm_h_addr: u64,
    out_eh_addr: u64,
    h_save_addr: u64 = 0,
    r0: f32 = 1.0,
    r1: f32 = 0.0,
    r2: f32 = 0.0,
    eps: f32 = 1e-5,
    dim: u32 = 3072,
    vocab_size: u32 = 262144,
    num_streams: u32 = 3,
    flags: u32 = 0,
};

const TK = replay.TypedKernel;

pub const M5AgxKernels = struct {
    embed_wide: TK(EmbedWideArgs),
    wide_read_norm: TK(WideReadNormArgs),
    wide_write: TK(WideWriteArgs),
    bf16_gemv: TK(Bf16MatmulArgs),
    bf16_gemm: TK(Bf16MatmulArgs),
    fp8_gemv: TK(Fp8MatmulArgs),
    fp8_gemm: TK(Fp8MatmulArgs),
    gdp_conv: TK(GdpConvArgs),
    gdp_delta_h3: TK(GdpDeltaH3Args),
    layernorm: TK(LayerNormArgs),
    kv_store: TK(KvStoreArgs),
    dsa_score: TK(DsaScoreArgs),
    dsa_topk: TK(DsaTopkArgs),
    sparse_mqa_sdpa: TK(SparseMqaSdpaArgs),
    moe_router: TK(MoeRouterArgs),
    mxfp4_moe_w1: TK(MoeW1Args),
    mxfp4_moe_w2: TK(MoeW2Args),
    moe_group: TK(MoeGroupArgs),
    mxfp4_moe_w1_grouped: TK(MoeW1GroupedArgs),
    mxfp4_moe_w2_grouped: TK(MoeW2GroupedArgs),
    moe_combine_s: TK(MoeCombineArgs),
    argmax_f32: TK(ArgmaxF32Args),
    cand_compact_f32: TK(CandCompactF32Args),
    fp8_gemv_s2: TK(Fp8MatmulArgs),
    fp8_gemv_s4: TK(Fp8MatmulArgs),
    bf16_gemv_s4: TK(Bf16MatmulArgs),
    mtp_mix: TK(MtpMixArgs),
    fp8_gemm_64: TK(Fp8MatmulArgs),
    lm_cs_filter: TK(LmCsFilterArgs),
    lm_bf16_rescore: TK(LmBf16RescoreArgs),
    gdp_delta_h3_split: TK(GdpDeltaH3Args),
    gdp_norm_out: TK(GdpNormOutArgs),
    wide_write_read_norm: TK(WideWriteReadNormArgs),
    dsa_score_cm: TK(DsaScoreArgs),
    moe_combine_norm: TK(MoeCombineNormArgs),
    gdp_conv_delta_h3: TK(GdpConvDeltaH3Args),
    sparse_mqa_sdpa_cm: TK(SparseMqaSdpaArgs),
    fp8_gemm_64x128: TK(Fp8MatmulArgs),
    mxfp4_moe_w1_grouped_t32: TK(MoeW1GroupedArgs),
    mxfp4_moe_w2_grouped_t32: TK(MoeW2GroupedArgs),

    pub fn bind(mod: *const replay.AgxKernelModule) !M5AgxKernels {
        return mod.bindPrefixed(M5AgxKernels, "m5_");
    }
};

test "Embedded mistral5_g13x.agxbin validates offline with 40 zero-spill kernels & exact ABI sizes" {
    const bundle = try agxbin.AgxBundle.parseAndValidate(MISTRAL5_G13X_AGXBIN, .{
        .chip = .g13x,
        .has_soft_faults = true,
    });
    const fields = @typeInfo(M5AgxKernels).@"struct".fields;
    try std.testing.expectEqual(@as(usize, fields.len), bundle.kernelCount());

    inline for (fields) |f| {
        const k = try bundle.findKernel("m5_" ++ f.name);
        const entry = k.entry;
        try std.testing.expectEqual(@as(u32, 0), entry.spills);
        try std.testing.expectEqual(@as(u32, 0), entry.scratch_size);
        try std.testing.expectEqual(@as(u32, 0), entry.preamble_scratch_size);
        try std.testing.expect(@as(usize, entry.arg_halfs) * 2 <= @sizeOf(f.type.ArgsType));
    }
    const gpr_caps = .{
        .{ "m5_fp8_gemm_64", 96 },               .{ "m5_fp8_gemm_64x128", 96 },
        .{ "m5_mxfp4_moe_w1_grouped", 80 },      .{ "m5_mxfp4_moe_w2_grouped", 80 },
        .{ "m5_mxfp4_moe_w1_grouped_t32", 104 }, .{ "m5_mxfp4_moe_w2_grouped_t32", 104 },
        .{ "m5_sparse_mqa_sdpa", 96 },           .{ "m5_sparse_mqa_sdpa_cm", 96 },
        .{ "m5_gdp_delta_h3_split", 80 },        .{ "m5_wide_write_read_norm", 80 },
        .{ "m5_dsa_score_cm", 96 },              .{ "m5_moe_combine_norm", 64 },
        .{ "m5_gdp_conv_delta_h3", 96 },
    };
    inline for (gpr_caps) |c| {
        const k = try bundle.findKernel(c[0]);
        try std.testing.expect(k.entry.nr_gprs <= c[1]);
    }
    try std.testing.expectEqual(@as(usize, 56), @sizeOf(MoeGroupArgs));
}
