//! Shared host/device logical kernel ABI structs (`comptime`-pinned sizes & offsets).

const std = @import("std");

pub const AddArgs = extern struct {
    a_addr: u64,
    b_addr: u64,
    out_addr: u64,
    n: u32,
    bias: u32,
};

pub const ReduceArgs = extern struct {
    in_addr: u64,
    out_addr: u64,
    n: u32,
    _pad0: u32 = 0,
};

pub const MembwArgs = extern struct {
    src_addr: u64,
    dst_addr: u64,
    num_vec4: u32,
    _pad0: u32 = 0,
};

pub const RmsNormArgs = extern struct {
    x_addr: u64,
    w_addr: u64,
    out_addr: u64,
    dim: u32,
    eps: f32,
    flags: u32,
    _pad0: u32 = 0,
};

pub const Affine8Args = extern struct {
    x_addr: u64,
    w_addr: u64,
    s_addr: u64,
    b_addr: u64,
    y_addr: u64,
    m: u32,
    k: u32,
    group_size: u32,
    out_f32: u32,
};

// -----------------------------------------------------------------------------
// Qwen4 35B-A3B bare-metal kernel ABI structs (100% matching qwen4_kernels.cu)
// -----------------------------------------------------------------------------

pub const Qwen4EmbedAffine8Args = extern struct {
    w_addr: u64,
    s_addr: u64,
    b_addr: u64,
    out_bf16: u64,
    tok_ids_addr: u64,
    tok_id: u32,
    dim: u32,
    group_size: u32,
    tile_count: u32,
    ple_src_addr: u64 = 0,
    ple_dst_addr: u64 = 0,
};

pub const Qwen4QmmAffine8Args = extern struct {
    x_addr: u64,
    w_addr: u64,
    s_addr: u64,
    b_addr: u64,
    y_addr: u64,
    extra_addr: u64 = 0,
    M: u32,
    K: u32,
    group_size: u32,
    S: u32,
    out_mode: u32,
    _pad0: u32 = 0,
};

pub const Qwen4PlePostArgs = extern struct {
    a_addr: u64,
    b_addr: u64,
    c_addr: u64,
    d_addr: u64,
    e_addr: u64,
    f_addr: u64,
    g_addr: u64,
    h_addr: u64,
    dim: u32,
    S: u32,
    eps: f32,
    mode: u32,
};

pub const Qwen4HcNormDownArgs = extern struct {
    hyper_addr: u64,
    hc_norm_addr: u64,
    hc_normed_addr: u64,
    down_w_addr: u64,
    down_s_addr: u64,
    down_b_addr: u64,
    down_out_addr: u64,
    inj_w_addr: u64,
    inj_s_addr: u64,
    inj_b_addr: u64,
    inj_out_addr: u64,
    eps: f32,
    _pad0: u32 = 0,
};

pub const Qwen4HcFuseArgs = extern struct {
    a_addr: u64,
    b_addr: u64,
    c_addr: u64,
    d_addr: u64,
    e_addr: u64,
    f_addr: u64,
    dim: u32,
    lowrank: u32,
    eps: f32,
    mode: u32,
};

pub const Qwen4GdnConvArgs = extern struct {
    x_addr: u64,
    state_addr: u64,
    w_addr: u64,
    out_addr: u64,
    hist_addr: u64,
    C: u32,
    key_dim: u32,
    S: u32,
    eps: f32,
    mode: u32,
    _pad0: u32 = 0,
};

pub const Qwen4GdnDeltaArgs = extern struct {
    qkv_addr: u64,
    a_addr: u64,
    b_addr: u64,
    A_log_addr: u64,
    dt_bias_addr: u64,
    state_addr: u64,
    state_out_addr: u64,
    y_addr: u64,
    z_addr: u64 = 0,
    norm_w_addr: u64 = 0,
    norm_out_addr: u64 = 0,
    sync_addr: u64 = 0,
    S: u32,
    flags: u32,
    eps: f32 = 1e-6,
    _pad0: u32 = 0,
};

pub const Qwen4RmsNormGatedArgs = extern struct {
    x_addr: u64,
    z_addr: u64,
    w_addr: u64,
    out_addr: u64,
    eps: f32,
    _pad0: u32 = 0,
};

pub const Qwen4AttnQkRopeArgs = extern struct {
    qg_in_addr: u64,
    k_in_addr: u64,
    v_in_addr: u64,
    q_norm_addr: u64,
    k_norm_addr: u64,
    q_out_addr: u64,
    k_cache_addr: u64,
    v_cache_addr: u64,
    pos0: u32,
    kv_stride: u32,
    rope_theta: f32,
    eps: f32,
    pos_addr: u64 = 0,
};

pub const Qwen4AttnSdpaArgs = extern struct {
    q_addr: u64,
    qg_addr: u64,
    k_cache_addr: u64,
    v_cache_addr: u64,
    out_addr: u64,
    split_addr: u64,
    pos0: u32,
    kv_stride: u32,
    scale: f32,
    num_splits: u32,
    phase: u32,
    seq_len: u32 = 0,
    pos_addr: u64 = 0,
};

pub const Qwen4MoeRouterArgs = extern struct {
    x_addr: u64,
    w_addr: u64,
    idx_out_addr: u64,
    w_out_addr: u64,
    dim: u32,
    num_experts: u32,
    top_k: u32,
    phase: u32,
    logits_addr: u64 = 0,
    sync_addr: u64 = 0,
};

pub const Qwen4ShGateUpArgs = extern struct {
    x_addr: u64,
    gw_addr: u64,
    gs_addr: u64,
    gb_addr: u64,
    uw_addr: u64,
    us_addr: u64,
    ub_addr: u64,
    out_addr: u64,
    H: u32,
    K: u32,
};

pub const Qwen4MoeGateUpArgs = extern struct {
    x_addr: u64,
    gw_addr: u64,
    gs_addr: u64,
    gb_addr: u64,
    uw_addr: u64,
    us_addr: u64,
    ub_addr: u64,
    idx_addr: u64,
    out_addr: u64,
    H: u32,
    K: u32,
    top_k: u32,
    group_size: u32,
};

pub const Qwen4MoeDownFusedArgs = extern struct {
    mid_addr: u64,
    w_addr: u64,
    s_addr: u64,
    b_addr: u64,
    idx_addr: u64,
    rw_addr: u64,
    sh_out_addr: u64,
    sh_egate_addr: u64,
    hc_inject_addr: u64,
    hyper_addr: u64,
    M: u32,
    K: u32,
};

pub const Qwen4QmmAffine6Args = extern struct {
    x_addr: u64,
    w_addr: u64,
    s_addr: u64,
    b_addr: u64,
    y_addr: u64,
    M: u32,
    K: u32,
    group_size: u32,
    S: u32,
};

pub const Qwen4ArgmaxFastArgs = extern struct {
    logits_bf16: u64,
    part_val_addr: u64,
    part_idx_addr: u64,
    out_tok_addr: u64,
    out_val_addr: u64,
    cand_cnt_addr: u64,
    vocab_size: u32,
    phase: u32,
};

pub const Qwen4MtpPrepArgs = extern struct {
    a_addr: u64,
    b_addr: u64,
    c_addr: u64,
    dim: u32,
    eps: f32,
    mode: u32,
    _pad0: u32 = 0,
};

pub const Qwen4AttnQkRopeQ8Args = extern struct {
    qg_in_addr: u64,
    k_in_addr: u64,
    v_in_addr: u64,
    q_norm_addr: u64,
    k_norm_addr: u64,
    q_out_addr: u64,
    k_cache_addr: u64,
    v_cache_addr: u64,
    k_scale_addr: u64,
    v_scale_addr: u64,
    pos0: u32,
    max_ctx: u32,
    rope_theta: f32,
    eps: f32,
    pos_addr: u64 = 0,
};

pub const Qwen4AttnSdpaQ8Args = extern struct {
    q_addr: u64,
    qg_addr: u64,
    k_cache_addr: u64,
    v_cache_addr: u64,
    k_scale_addr: u64,
    v_scale_addr: u64,
    out_addr: u64,
    split_addr: u64,
    pos0: u32,
    max_ctx: u32,
    scale: f32,
    num_splits: u32,
    phase: u32,
    seq_len: u32 = 0,
    pos_addr: u64 = 0,
};

pub const Qwen4MoeDownFusedS2Args = extern struct {
    mid_addr: u64,
    w_addr: u64,
    s_addr: u64,
    b_addr: u64,
    idx_addr: u64,
    rw_addr: u64,
    sh_out_addr: u64,
    sh_egate_addr: u64,
    hc_inject_addr: u64,
    hyper_addr: u64,
    M: u32,
    K: u32,
    S: u32,
    _pad0: u32 = 0,
};

pub const Qwen4CandCompactArgs = extern struct {
    logits_bf16: u64,
    out_val_addr: u64,
    cand_cnt_addr: u64,
    cand_ids_addr: u64,
    cand_vals_addr: u64,
    vocab_size: u32,
    max_cands: u32,
    delta: f32,
    _pad0: u32 = 0,
    delta_addr: u64 = 0,
};

pub const Qwen4ShGateUpGemmArgs = extern struct {
    x_addr: u64,
    gw_addr: u64,
    gs_addr: u64,
    gb_addr: u64,
    uw_addr: u64,
    us_addr: u64,
    ub_addr: u64,
    out_addr: u64,
    H: u32,
    K: u32,
    S: u32,
    _pad0: u32 = 0,
};

pub const Qwen4MoeGroupArgs = extern struct {
    idx_addr: u64,
    tile_expert_addr: u64,
    tile_count_addr: u64,
    tile_sk_addr: u64,
    num_tiles_addr: u64,
    total_pairs: u32,
    max_tiles: u32,
};

pub const Qwen4MoeGateUpGemmArgs = extern struct {
    x_addr: u64,
    gw_addr: u64,
    gs_addr: u64,
    gb_addr: u64,
    uw_addr: u64,
    us_addr: u64,
    ub_addr: u64,
    tile_expert_addr: u64,
    tile_count_addr: u64,
    tile_sk_addr: u64,
    num_tiles_addr: u64,
    out_addr: u64,
    H: u32,
    K: u32,
};

pub const Qwen4MoeDownGemmArgs = extern struct {
    mid_addr: u64,
    w_addr: u64,
    s_addr: u64,
    b_addr: u64,
    tile_expert_addr: u64,
    tile_count_addr: u64,
    tile_sk_addr: u64,
    num_tiles_addr: u64,
    out_addr: u64,
    M: u32,
    K: u32,
};

pub const Qwen4MoeCombineArgs = extern struct {
    moe_out_addr: u64,
    rw_addr: u64,
    sh_out_addr: u64,
    sh_egate_addr: u64,
    hc_inject_addr: u64,
    hyper_addr: u64,
    M: u32,
    _pad0: u32 = 0,
};

pub const AmdExpertTierEntry = extern struct {
    gw: u64 = 0,
    gs: u64 = 0,
    gb: u64 = 0,
    uw: u64 = 0,
    us: u64 = 0,
    ub: u64 = 0,
    flags: u64 = 0,
    _pad0: u64 = 0,
    dw: u64 = 0,
    ds: u64 = 0,
    db: u64 = 0,
    _pad1: [5]u64 = .{ 0, 0, 0, 0, 0 },
};

pub const AmdMoeGateUpTierArgs = extern struct {
    x_addr: u64,
    table_addr: u64,
    idx_addr: u64,
    out_addr: u64,
    H: u32,
    K: u32,
    top_k: u32,
    group_size: u32,
    num_experts: u32,
    _pad0: u32 = 0,
};

pub const AmdMoeDownFusedTierArgs = extern struct {
    mid_addr: u64,
    table_addr: u64,
    idx_addr: u64,
    rw_addr: u64,
    sh_out_addr: u64,
    sh_egate_addr: u64,
    hc_inject_addr: u64,
    hyper_addr: u64,
    M: u32,
    K: u32,
    num_experts: u32,
    _pad0: u32 = 0,
};

pub const AmdShGateUpWmmaArgs = extern struct {
    x_addr: u64,
    gw_addr: u64,
    gs_addr: u64,
    gb_addr: u64,
    uw_addr: u64,
    us_addr: u64,
    ub_addr: u64,
    out_addr: u64,
    H: u32,
    K: u32,
    S: u32,
    _pad0: u32 = 0,
};

pub const AmdMoeGateUpWmmaTierArgs = extern struct {
    x_addr: u64,
    table_addr: u64,
    tile_expert_addr: u64,
    tile_count_addr: u64,
    tile_sk_addr: u64,
    num_tiles_addr: u64,
    out_addr: u64,
    H: u32,
    K: u32,
    num_experts: u32,
    _pad0: u32 = 0,
};

pub const AmdMoeDownWmmaTierArgs = extern struct {
    mid_addr: u64,
    table_addr: u64,
    tile_expert_addr: u64,
    tile_count_addr: u64,
    tile_sk_addr: u64,
    num_tiles_addr: u64,
    out_addr: u64,
    M: u32,
    K: u32,
    num_experts: u32,
    _pad0: u32 = 0,
};

pub const AmdMoeRouterWmmaArgs = extern struct {
    x_addr: u64,
    w_addr: u64,
    out_addr: u64,
    dim: u32,
    num_experts: u32,
    S: u32,
    _pad0: u32 = 0,
};

pub const AmdMoeGroupArgs = extern struct {
    idx_addr: u64,
    tile_expert_addr: u64,
    tile_count_addr: u64,
    tile_sk_addr: u64,
    num_tiles_addr: u64,
    total_pairs: u32,
    max_tiles: u32,
    hist_addr: u64 = 0,
};

pub const NvExpertTierEntry = AmdExpertTierEntry;

pub const NvMoeGateUpTierArgs = extern struct {
    x_addr: u64,
    table_addr: u64,
    idx_addr: u64,
    out_addr: u64,
    H: u32,
    K: u32,
    top_k: u32,
    group_size: u32,
    num_experts: u32,
    skip_cold: u32 = 0, // 1 = skip experts with (flags & 1) == 0 (executed on CPU!)
};

pub const NvMoeDownFusedTierArgs = extern struct {
    mid_addr: u64,
    table_addr: u64,
    idx_addr: u64,
    rw_addr: u64,
    sh_out_addr: u64,
    sh_egate_addr: u64,
    hc_inject_addr: u64,
    hyper_addr: u64,
    M: u32,
    K: u32,
    num_experts: u32,
    _pad0: u32 = 0,
    cpu_out_addr: u64 = 0, // non-zero = skip cold experts and add cpu_out_f32[s*M + m]!
};

// -----------------------------------------------------------------------------
// Mistral 5 Nano (NemoChonk-Nano-95B-A7B) bare-metal kernel ABI structs
// (100% matching src/kernels/nv/mistral5_kernels.cu)
// -----------------------------------------------------------------------------

pub const M5EmbedWideArgs = extern struct {
    w_addr: u64,
    out_bf16: u64,
    tok_ids_addr: u64,
    tok_id: u32,
    dim: u32,
    vocab_size: u32,
    tile_count: u32,
};

pub const M5WideReadNormArgs = extern struct {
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

pub const M5WideWriteArgs = extern struct {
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

pub const M5Bf16MatmulArgs = extern struct {
    x_addr: u64,
    w_addr: u64,
    y_addr: u64,
    extra_addr: u64 = 0,
    M: u32,
    K: u32,
    S: u32,
    out_mode: u32 = 0,
};

pub const M5GdpConvArgs = extern struct {
    x_addr: u64,
    state_addr: u64,
    w_addr: u64,
    out_addr: u64,
    C: u32,
    S: u32,
};

pub const M5GdpDeltaH3Args = extern struct {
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
};

pub const M5GdpConvDeltaS1Args = extern struct {
    q_in_addr: u64,
    k_in_addr: u64,
    v_in_addr: u64,
    q_conv_st_addr: u64,
    k_conv_st_addr: u64,
    v_conv_st_addr: u64,
    q_conv_w_addr: u64,
    k_conv_w_addr: u64,
    v_conv_w_addr: u64,
    beta_addr: u64,
    decay_addr: u64,
    neg_exp_a_addr: u64,
    dt_bias_addr: u64,
    z_addr: u64,
    o_norm_addr: u64,
    state_addr: u64,
    out_addr: u64,
    norm_eps: f32 = 1e-5,
    _pad0: u32 = 0,
};

pub const M5GdpOnormArgs = extern struct {
    in_f32_addr: u64,
    o_norm_addr: u64,
    out_bf16_addr: u64,
    norm_eps: f32 = 1e-5,
    _pad0: u32 = 0,
};

pub const M5MtpMixArgs = extern struct {
    emb_w_addr: u64,
    tok_ids_addr: u64,
    h_addr: u64,
    norm_e_addr: u64,
    norm_h_addr: u64,
    out_eh_addr: u64,
    h_save_addr: u64 = 0,
    r0: f32 = 0.0,
    r1: f32 = 0.0,
    r2: f32 = 0.0,
    eps: f32 = 1e-5,
    dim: u32 = 3072,
    vocab_size: u32 = 262144,
    num_streams: u32 = 3,
    flags: u32 = 0,
};

pub const M5GdpConvDeltaS2Args = extern struct {
    q_in_addr: u64,
    k_in_addr: u64,
    v_in_addr: u64,
    q_conv_src_addr: u64,
    q_conv_mid_addr: u64,
    q_conv_dst_addr: u64,
    k_conv_src_addr: u64,
    k_conv_mid_addr: u64,
    k_conv_dst_addr: u64,
    v_conv_src_addr: u64,
    v_conv_mid_addr: u64,
    v_conv_dst_addr: u64,
    q_conv_w_addr: u64,
    k_conv_w_addr: u64,
    v_conv_w_addr: u64,
    beta_addr: u64,
    decay_addr: u64,
    neg_exp_a_addr: u64,
    dt_bias_addr: u64,
    z_addr: u64,
    o_norm_addr: u64,
    state_src_addr: u64,
    state_mid_addr: u64,
    state_dst_addr: u64,
    out_addr: u64,
    norm_eps: f32 = 1e-5,
    _pad0: u32 = 0,
};

pub const M5LayerNormArgs = extern struct {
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

pub const M5KvStoreArgs = extern struct {
    k_in_addr: u64,
    v_in_addr: u64,
    k_cache_addr: u64,
    v_cache_addr: u64,
    pos_addr: u64 = 0,
    pos0: u32,
    S: u32,
};

pub const M5DsaScoreArgs = extern struct {
    q_idx_addr: u64,
    k_idx_cache: u64,
    w_idx_addr: u64,
    scores_addr: u64,
    pos_addr: u64 = 0,
    pos0: u32,
    kv_stride: u32,
    S: u32,
    _pad0: u32 = 0,
};

pub const M5DsaTopkArgs = extern struct {
    scores_addr: u64,
    topk_addr: u64,
    pos_addr: u64 = 0,
    pos0: u32,
    kv_stride: u32,
    topk: u32,
    _pad0: u32 = 0,
};

pub const M5SparseMqaSdpaArgs = extern struct {
    q_addr: u64,
    k_cache_addr: u64,
    v_cache_addr: u64,
    topk_addr: u64 = 0,
    out_addr: u64,
    pos_addr: u64 = 0,
    pos0: u32,
    topk: u32 = 2048,
    scale: f32 = 0.0625,
    _pad0: u32 = 0,
};

pub const M5MoeRouterArgs = extern struct {
    logits_f32_addr: u64,
    bias_f32_addr: u64,
    idx_out_addr: u64,
    w_out_addr: u64,
    hyb_idx_out_addr: u64 = 0,
    hyb_w_out_addr: u64 = 0,
    hyb_lat_src_addr: u64 = 0,
    hyb_lat_dst_addr: u64 = 0,
    num_experts: u32 = 512,
    top_k: u32 = 10,
    routed_scale: f32 = 3.16,
    lat_dim: u32 = 768,
};

pub const M5ExpertTierEntry = extern struct {
    base_va: u64 = 0,
    flags: u64 = 0,
};

pub const M5_EXP_OFF_W1: u64 = 0;
pub const M5_EXP_OFF_W1S: u64 = 1_572_864;
pub const M5_EXP_OFF_W2: u64 = 1_671_168;
pub const M5_EXP_OFF_W2S: u64 = 3_244_032;
pub const M5_EXP_TOTAL_BYTES: u64 = 3_342_336; // 3.1875 MiB exact!

pub const M5MoeW1TierArgs = extern struct {
    x_addr: u64,
    table_addr: u64,
    idx_addr: u64,
    out_addr: u64,
    H: u32 = 4096,
    K: u32 = 768,
    top_k: u32 = 10,
    skip_cold: u32 = 0,
};

pub const M5MoeW2TierArgs = extern struct {
    mid_addr: u64,
    table_addr: u64,
    idx_addr: u64,
    rw_addr: u64,
    cpu_out_addr: u64 = 0,
    out_addr: u64,
    M: u32 = 768,
    K: u32 = 4096,
    top_k: u32 = 10,
    skip_cold: u32 = 0,
};

pub const M5Fp8MatmulArgs = extern struct {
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

pub const M5MoeGroupArgs = extern struct {
    idx_addr: u64,
    tile_expert_addr: u64,
    tile_count_addr: u64,
    tile_sk_addr: u64,
    num_tiles_addr: u64,
    total_pairs: u32,
    max_tiles: u32,
};

pub const M5MoeW1GroupedArgs = extern struct {
    x_addr: u64,
    table_addr: u64,
    tile_expert_addr: u64,
    tile_count_addr: u64,
    tile_sk_addr: u64,
    num_tiles_addr: u64,
    out_addr: u64,
    H: u32 = 4096,
    K: u32 = 768,
};

pub const M5MoeW2GroupedArgs = extern struct {
    mid_addr: u64,
    table_addr: u64,
    tile_expert_addr: u64,
    tile_count_addr: u64,
    tile_sk_addr: u64,
    num_tiles_addr: u64,
    out_addr: u64,
    M: u32 = 768,
    K: u32 = 4096,
};

pub const M5MoeCombineArgs = extern struct {
    moe_out_addr: u64,
    idx_addr: u64,
    rw_addr: u64,
    out_addr: u64,
    M: u32 = 768,
    top_k: u32 = 10,
};

pub const M5ArgmaxF32Args = extern struct {
    logits_f32: u64,
    part_val_addr: u64,
    part_idx_addr: u64,
    out_tok_addr: u64,
    out_val_addr: u64,
    cand_cnt_addr: u64,
    vocab_size: u32,
    phase: u32,
};

pub const M5CandCompactF32Args = extern struct {
    logits_f32: u64,
    out_val_addr: u64,
    cand_cnt_addr: u64,
    cand_ids_addr: u64,
    cand_vals_addr: u64,
    vocab_size: u32,
    max_cands: u32,
    delta: f32,
    _pad0: u32 = 0,
};

pub const M5MtpConcatNormArgs = extern struct {
    e_addr: u64,
    e_norm_addr: u64,
    h_addr: u64,
    h_norm_addr: u64,
    out_addr: u64,
    dim: u32,
    eps: f32 = 1e-5,
};

pub const M5WideWriteReadNormArgs = extern struct {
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
    r1_0: f32 = 0.0,
    r1_1: f32 = 0.0,
    r1_2: f32 = 0.0,
    r2_0: f32 = 0.0,
    r2_1: f32 = 0.0,
    r2_2: f32 = 0.0,
    eps: f32 = 1e-5,
    dim: u32 = 3072,
};

pub const M5MoeCombineNormArgs = extern struct {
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

pub const M5MoeGroupT32Args = extern struct {
    idx_addr: u64,
    tile_expert_addr: u64,
    tile_count_addr: u64,
    tile_sk_addr: u64,
    num_tiles_addr: u64,
    counts_out_addr: u64 = 0,
    total_pairs: u32,
    max_tiles: u32,
};

pub const M5LmCsFilterArgs = extern struct {
    x_addr: u64,
    logits_fp8_addr: u64,
    err_coeff_addr: u64,
    x_norm_addr: u64,
    part_lb_addr: u64,
    max_lb_addr: u64,
    rescore_cnt_addr: u64,
    rescore_ids_addr: u64,
    overflow_addr: u64,
    delta_addr: u64 = 0,
    K: u32 = 3072,
    vocab_size: u32 = 262144,
    num_wgs_x: u32 = 256,
    max_rescore: u32 = 4096,
    phase: u32 = 0,
    delta: f32 = 0.0,
};

pub const M5LmBf16RescoreArgs = extern struct {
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
    max_rescore: u32 = 4096,
    max_cands: u32 = 512,
    phase: u32 = 0,
    delta: f32 = 0.0,
    _pad0: u32 = 0,
};

test "Kernel ABI struct layouts" {
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(AddArgs));
    try std.testing.expectEqual(@as(usize, 24), @sizeOf(ReduceArgs));
    try std.testing.expectEqual(@as(usize, 24), @sizeOf(MembwArgs));
    try std.testing.expectEqual(@as(usize, 40), @sizeOf(RmsNormArgs));
    try std.testing.expectEqual(@as(usize, 56), @sizeOf(Affine8Args));
    try std.testing.expectEqual(@as(usize, 128), @sizeOf(AmdExpertTierEntry));
    try std.testing.expectEqual(@as(usize, 64), @offsetOf(AmdExpertTierEntry, "dw"));
    try std.testing.expectEqual(@as(usize, 56), @sizeOf(AmdMoeGateUpTierArgs));
    try std.testing.expectEqual(@as(usize, 80), @sizeOf(AmdMoeDownFusedTierArgs));
    try std.testing.expectEqual(@as(usize, 72), @sizeOf(AmdMoeGateUpWmmaTierArgs));
    try std.testing.expectEqual(@as(usize, 72), @sizeOf(AmdMoeDownWmmaTierArgs));
    try std.testing.expectEqual(@as(usize, 40), @sizeOf(AmdMoeRouterWmmaArgs));
    try std.testing.expectEqual(@as(usize, 56), @sizeOf(AmdMoeGroupArgs));
    try std.testing.expectEqual(@as(usize, 48), @sizeOf(Qwen4MoeGroupArgs));
    try std.testing.expectEqual(@as(usize, 56), @sizeOf(Qwen4MoeCombineArgs));
    try std.testing.expectEqual(@as(usize, 56), @sizeOf(NvMoeGateUpTierArgs));
    try std.testing.expectEqual(@as(usize, 88), @sizeOf(NvMoeDownFusedTierArgs));
    // Mistral 5 Nano ABI struct layout invariants
    try std.testing.expectEqual(@as(usize, 40), @sizeOf(M5EmbedWideArgs));
    try std.testing.expectEqual(@as(usize, 88), @sizeOf(M5WideReadNormArgs));
    try std.testing.expectEqual(@as(usize, 56), @sizeOf(M5WideWriteArgs));
    try std.testing.expectEqual(@as(usize, 48), @sizeOf(M5Bf16MatmulArgs));
    try std.testing.expectEqual(@as(usize, 40), @sizeOf(M5GdpConvArgs));
    try std.testing.expectEqual(@as(usize, 96), @sizeOf(M5GdpDeltaH3Args));
    try std.testing.expectEqual(@as(usize, 56), @sizeOf(M5LayerNormArgs));
    try std.testing.expectEqual(@as(usize, 48), @sizeOf(M5KvStoreArgs));
    try std.testing.expectEqual(@as(usize, 56), @sizeOf(M5DsaScoreArgs));
    try std.testing.expectEqual(@as(usize, 40), @sizeOf(M5DsaTopkArgs));
    try std.testing.expectEqual(@as(usize, 64), @sizeOf(M5SparseMqaSdpaArgs));
    try std.testing.expectEqual(@as(usize, 80), @sizeOf(M5MoeRouterArgs));
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(M5ExpertTierEntry));
    try std.testing.expectEqual(@as(usize, 48), @sizeOf(M5MoeW1TierArgs));
    try std.testing.expectEqual(@as(usize, 64), @sizeOf(M5MoeW2TierArgs));
    try std.testing.expectEqual(@as(usize, 56), @sizeOf(M5Fp8MatmulArgs));
    try std.testing.expectEqual(@as(usize, 48), @sizeOf(M5MoeGroupArgs));
    try std.testing.expectEqual(@as(usize, 64), @sizeOf(M5MoeW1GroupedArgs));
    try std.testing.expectEqual(@as(usize, 64), @sizeOf(M5MoeW2GroupedArgs));
    try std.testing.expectEqual(@as(usize, 40), @sizeOf(M5MoeCombineArgs));
    try std.testing.expectEqual(@as(usize, 56), @sizeOf(M5ArgmaxF32Args));
    try std.testing.expectEqual(@as(usize, 56), @sizeOf(M5CandCompactF32Args));
    try std.testing.expectEqual(@as(usize, 48), @sizeOf(M5MtpConcatNormArgs));
    try std.testing.expectEqual(@as(usize, 112), @sizeOf(M5WideWriteReadNormArgs));
    try std.testing.expectEqual(@as(usize, 56), @sizeOf(M5MoeCombineNormArgs));
    try std.testing.expectEqual(@as(usize, 56), @sizeOf(M5MoeGroupT32Args));
    try std.testing.expectEqual(@as(usize, 104), @sizeOf(M5LmCsFilterArgs));
    try std.testing.expectEqual(@as(usize, 120), @sizeOf(M5LmBf16RescoreArgs));
    try std.testing.expectEqual(@as(usize, 144), @sizeOf(M5GdpConvDeltaS1Args));
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(M5GdpOnormArgs));
    try std.testing.expectEqual(@as(usize, 88), @sizeOf(M5MtpMixArgs));
    try std.testing.expectEqual(@as(usize, 208), @sizeOf(M5GdpConvDeltaS2Args));
}
