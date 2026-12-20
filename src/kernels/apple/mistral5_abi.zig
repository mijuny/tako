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

pub const M5AgxKernels = struct {
    embed_wide: replay.LoadedKernel,
    wide_read_norm: replay.LoadedKernel,
    wide_write: replay.LoadedKernel,
    bf16_gemv: replay.LoadedKernel,
    bf16_gemm: replay.LoadedKernel,
    fp8_gemv: replay.LoadedKernel,
    fp8_gemm: replay.LoadedKernel,
    gdp_conv: replay.LoadedKernel,
    gdp_delta_h3: replay.LoadedKernel,
    layernorm: replay.LoadedKernel,
    kv_store: replay.LoadedKernel,
    dsa_score: replay.LoadedKernel,
    dsa_topk: replay.LoadedKernel,
    sparse_mqa_sdpa: replay.LoadedKernel,
    moe_router: replay.LoadedKernel,
    mxfp4_moe_w1: replay.LoadedKernel,
    mxfp4_moe_w2: replay.LoadedKernel,
    moe_group: replay.LoadedKernel,
    mxfp4_moe_w1_grouped: replay.LoadedKernel,
    mxfp4_moe_w2_grouped: replay.LoadedKernel,
    moe_combine_s: replay.LoadedKernel,
    argmax_f32: replay.LoadedKernel,
    cand_compact_f32: replay.LoadedKernel,
    fp8_gemv_s2: replay.LoadedKernel,
    fp8_gemv_s4: replay.LoadedKernel,
    bf16_gemv_s4: replay.LoadedKernel,
    mtp_mix: replay.LoadedKernel,
    fp8_gemm_64: replay.LoadedKernel,
    lm_cs_filter: replay.LoadedKernel,
    lm_bf16_rescore: replay.LoadedKernel,
    gdp_delta_h3_split: replay.LoadedKernel,
    gdp_norm_out: replay.LoadedKernel,
    wide_write_read_norm: replay.LoadedKernel,
    dsa_score_cm: replay.LoadedKernel,
    moe_combine_norm: replay.LoadedKernel,
    gdp_conv_delta_h3: replay.LoadedKernel,
    sparse_mqa_sdpa_cm: replay.LoadedKernel,
    fp8_gemm_64x128: replay.LoadedKernel,
    mxfp4_moe_w1_grouped_t32: replay.LoadedKernel,
    mxfp4_moe_w2_grouped_t32: replay.LoadedKernel,

    pub fn bind(mod: *const replay.AgxKernelModule) !M5AgxKernels {
        return .{
            .embed_wide = try mod.findKernel("m5_embed_wide"),
            .wide_read_norm = try mod.findKernel("m5_wide_read_norm"),
            .wide_write = try mod.findKernel("m5_wide_write"),
            .bf16_gemv = try mod.findKernel("m5_bf16_gemv"),
            .bf16_gemm = try mod.findKernel("m5_bf16_gemm"),
            .fp8_gemv = try mod.findKernel("m5_fp8_gemv"),
            .fp8_gemm = try mod.findKernel("m5_fp8_gemm"),
            .gdp_conv = try mod.findKernel("m5_gdp_conv"),
            .gdp_delta_h3 = try mod.findKernel("m5_gdp_delta_h3"),
            .layernorm = try mod.findKernel("m5_layernorm"),
            .kv_store = try mod.findKernel("m5_kv_store"),
            .dsa_score = try mod.findKernel("m5_dsa_score"),
            .dsa_topk = try mod.findKernel("m5_dsa_topk"),
            .sparse_mqa_sdpa = try mod.findKernel("m5_sparse_mqa_sdpa"),
            .moe_router = try mod.findKernel("m5_moe_router"),
            .mxfp4_moe_w1 = try mod.findKernel("m5_mxfp4_moe_w1"),
            .mxfp4_moe_w2 = try mod.findKernel("m5_mxfp4_moe_w2"),
            .moe_group = try mod.findKernel("m5_moe_group"),
            .mxfp4_moe_w1_grouped = try mod.findKernel("m5_mxfp4_moe_w1_grouped"),
            .mxfp4_moe_w2_grouped = try mod.findKernel("m5_mxfp4_moe_w2_grouped"),
            .moe_combine_s = try mod.findKernel("m5_moe_combine_s"),
            .argmax_f32 = try mod.findKernel("m5_argmax_f32"),
            .cand_compact_f32 = try mod.findKernel("m5_cand_compact_f32"),
            .fp8_gemv_s2 = try mod.findKernel("m5_fp8_gemv_s2"),
            .fp8_gemv_s4 = try mod.findKernel("m5_fp8_gemv_s4"),
            .bf16_gemv_s4 = try mod.findKernel("m5_bf16_gemv_s4"),
            .mtp_mix = try mod.findKernel("m5_mtp_mix"),
            .fp8_gemm_64 = try mod.findKernel("m5_fp8_gemm_64"),
            .lm_cs_filter = try mod.findKernel("m5_lm_cs_filter"),
            .lm_bf16_rescore = try mod.findKernel("m5_lm_bf16_rescore"),
            .gdp_delta_h3_split = try mod.findKernel("m5_gdp_delta_h3_split"),
            .gdp_norm_out = try mod.findKernel("m5_gdp_norm_out"),
            .wide_write_read_norm = try mod.findKernel("m5_wide_write_read_norm"),
            .dsa_score_cm = try mod.findKernel("m5_dsa_score_cm"),
            .moe_combine_norm = try mod.findKernel("m5_moe_combine_norm"),
            .gdp_conv_delta_h3 = try mod.findKernel("m5_gdp_conv_delta_h3"),
            .sparse_mqa_sdpa_cm = try mod.findKernel("m5_sparse_mqa_sdpa_cm"),
            .fp8_gemm_64x128 = try mod.findKernel("m5_fp8_gemm_64x128"),
            .mxfp4_moe_w1_grouped_t32 = try mod.findKernel("m5_mxfp4_moe_w1_grouped_t32"),
            .mxfp4_moe_w2_grouped_t32 = try mod.findKernel("m5_mxfp4_moe_w2_grouped_t32"),
        };
    }
};

test "Embedded mistral5_g13x.agxbin validates offline with 40 zero-spill kernels & exact ABI sizes" {
    const bundle = try agxbin.AgxBundle.parseAndValidate(MISTRAL5_G13X_AGXBIN, .{
        .chip = .g13x,
        .has_soft_faults = true,
    });
    try std.testing.expectEqual(@as(usize, 40), bundle.kernelCount());

    const checks = .{
        .{ "m5_embed_wide", @sizeOf(EmbedWideArgs) },
        .{ "m5_wide_read_norm", @sizeOf(WideReadNormArgs) },
        .{ "m5_wide_write", @sizeOf(WideWriteArgs) },
        .{ "m5_bf16_gemv", @sizeOf(Bf16MatmulArgs) },
        .{ "m5_bf16_gemm", @sizeOf(Bf16MatmulArgs) },
        .{ "m5_fp8_gemv", @sizeOf(Fp8MatmulArgs) },
        .{ "m5_fp8_gemm", @sizeOf(Fp8MatmulArgs) },
        .{ "m5_gdp_conv", @sizeOf(GdpConvArgs) },
        .{ "m5_gdp_delta_h3", @sizeOf(GdpDeltaH3Args) },
        .{ "m5_layernorm", @sizeOf(LayerNormArgs) },
        .{ "m5_kv_store", @sizeOf(KvStoreArgs) },
        .{ "m5_dsa_score", @sizeOf(DsaScoreArgs) },
        .{ "m5_dsa_topk", @sizeOf(DsaTopkArgs) },
        .{ "m5_sparse_mqa_sdpa", @sizeOf(SparseMqaSdpaArgs) },
        .{ "m5_moe_router", @sizeOf(MoeRouterArgs) },
        .{ "m5_mxfp4_moe_w1", @sizeOf(MoeW1Args) },
        .{ "m5_mxfp4_moe_w2", @sizeOf(MoeW2Args) },
        .{ "m5_moe_group", @sizeOf(MoeGroupArgs) },
        .{ "m5_mxfp4_moe_w1_grouped", @sizeOf(MoeW1GroupedArgs) },
        .{ "m5_mxfp4_moe_w2_grouped", @sizeOf(MoeW2GroupedArgs) },
        .{ "m5_moe_combine_s", @sizeOf(MoeCombineArgs) },
        .{ "m5_argmax_f32", @sizeOf(ArgmaxF32Args) },
        .{ "m5_cand_compact_f32", @sizeOf(CandCompactF32Args) },
        .{ "m5_fp8_gemv_s2", @sizeOf(Fp8MatmulArgs) },
        .{ "m5_fp8_gemv_s4", @sizeOf(Fp8MatmulArgs) },
        .{ "m5_bf16_gemv_s4", @sizeOf(Bf16MatmulArgs) },
        .{ "m5_mtp_mix", @sizeOf(MtpMixArgs) },
        .{ "m5_fp8_gemm_64", @sizeOf(Fp8MatmulArgs) },
        .{ "m5_lm_cs_filter", @sizeOf(LmCsFilterArgs) },
        .{ "m5_lm_bf16_rescore", @sizeOf(LmBf16RescoreArgs) },
        .{ "m5_gdp_delta_h3_split", @sizeOf(GdpDeltaH3Args) },
        .{ "m5_gdp_norm_out", @sizeOf(GdpNormOutArgs) },
        .{ "m5_wide_write_read_norm", @sizeOf(WideWriteReadNormArgs) },
        .{ "m5_dsa_score_cm", @sizeOf(DsaScoreArgs) },
        .{ "m5_moe_combine_norm", @sizeOf(MoeCombineNormArgs) },
        .{ "m5_gdp_conv_delta_h3", @sizeOf(GdpConvDeltaH3Args) },
        .{ "m5_sparse_mqa_sdpa_cm", @sizeOf(SparseMqaSdpaArgs) },
        .{ "m5_fp8_gemm_64x128", @sizeOf(Fp8MatmulArgs) },
        .{ "m5_mxfp4_moe_w1_grouped_t32", @sizeOf(MoeW1GroupedArgs) },
        .{ "m5_mxfp4_moe_w2_grouped_t32", @sizeOf(MoeW2GroupedArgs) },
    };
    inline for (checks) |c| {
        const k = try bundle.findKernel(c[0]);
        const entry = k.entry;
        try std.testing.expectEqual(@as(u32, 0), entry.spills);
        try std.testing.expectEqual(@as(u32, 0), entry.scratch_size);
        try std.testing.expectEqual(@as(u32, 0), entry.preamble_scratch_size);
        try std.testing.expect(@as(usize, entry.arg_halfs) * 2 <= c[1]);
    }
    const g64 = try bundle.findKernel("m5_fp8_gemm_64");
    try std.testing.expect(g64.entry.nr_gprs <= 96);
    const w1g = try bundle.findKernel("m5_mxfp4_moe_w1_grouped");
    try std.testing.expect(w1g.entry.nr_gprs <= 96);
    const w2g = try bundle.findKernel("m5_mxfp4_moe_w2_grouped");
    try std.testing.expect(w2g.entry.nr_gprs <= 96);
    const sdpa = try bundle.findKernel("m5_sparse_mqa_sdpa");
    try std.testing.expect(sdpa.entry.nr_gprs <= 96);
    const gdp_sp = try bundle.findKernel("m5_gdp_delta_h3_split");
    try std.testing.expect(gdp_sp.entry.nr_gprs <= 96);
    const wwrn = try bundle.findKernel("m5_wide_write_read_norm");
    try std.testing.expect(wwrn.entry.nr_gprs <= 80);
    const dsa_cm = try bundle.findKernel("m5_dsa_score_cm");
    try std.testing.expect(dsa_cm.entry.nr_gprs <= 96);
    const mcn = try bundle.findKernel("m5_moe_combine_norm");
    try std.testing.expect(mcn.entry.nr_gprs <= 64);
    const gcd = try bundle.findKernel("m5_gdp_conv_delta_h3");
    try std.testing.expect(gcd.entry.nr_gprs <= 96);
    const sdpa_cm = try bundle.findKernel("m5_sparse_mqa_sdpa_cm");
    try std.testing.expect(sdpa_cm.entry.nr_gprs <= 96);
    try std.testing.expectEqual(@as(usize, 56), @sizeOf(MoeGroupArgs));
    const g128 = try bundle.findKernel("m5_fp8_gemm_64x128");
    try std.testing.expect(g128.entry.nr_gprs <= 96);
    try std.testing.expect(w1g.entry.nr_gprs <= 80);
    try std.testing.expect(w2g.entry.nr_gprs <= 80);
    const w1g32 = try bundle.findKernel("m5_mxfp4_moe_w1_grouped_t32");
    try std.testing.expect(w1g32.entry.nr_gprs <= 104);
    const w2g32 = try bundle.findKernel("m5_mxfp4_moe_w2_grouped_t32");
    try std.testing.expect(w2g32.entry.nr_gprs <= 104);
    try std.testing.expect(gdp_sp.entry.nr_gprs <= 80);
}
