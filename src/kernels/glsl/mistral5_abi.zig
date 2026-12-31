//! Shared GLSL/SPIR-V push-constant ABI (`extern struct` layouts) for mistral5.
//! Imported by both Apple AGX (`src/kernels/apple/mistral5_abi.zig`) and Intel Xe3 (`src/kernels/intel/mistral5_abi.zig`).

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
