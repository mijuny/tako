//! Shared GLSL/SPIR-V push-constant ABI (`extern struct` layouts) for qwen4.
//! Imported by both Apple AGX (`src/kernels/apple/qwen4_abi.zig`) and Intel Xe3 (`src/kernels/intel/qwen4_abi.zig`).

pub const EmbedAffine8Args = extern struct {
    w_addr: u64,
    s_addr: u64,
    b_addr: u64,
    out_bf16: u64,
    tok_ids_addr: u64,
    tok_id: u32 = 0,
    dim: u32 = 2048,
    group_size: u32 = 64,
    tile_count: u32 = 4,
};

pub const QmmAffine8Args = extern struct {
    x_addr: u64,
    w_addr: u64,
    s_addr: u64,
    b_addr: u64,
    y_addr: u64,
    extra_addr: u64 = 0,
    M: u32,
    K: u32,
    group_size: u32 = 64,
    S: u32 = 1,
    out_mode: u32 = 0,
    split_k: u32 = 1,
};

pub const QmmAffine6Args = extern struct {
    x_addr: u64,
    w_addr: u64,
    s_addr: u64,
    b_addr: u64,
    y_addr: u64,
    M: u32 = 248320,
    K: u32 = 2048,
    group_size: u32 = 64,
    S: u32 = 1,
};

pub const PlePostArgs = extern struct {
    a_addr: u64,
    b_addr: u64,
    c_addr: u64,
    d_addr: u64,
    e_addr: u64,
    f_addr: u64 = 0,
    g_addr: u64 = 0,
    h_addr: u64 = 0,
    dim: u32,
    S: u32,
    eps: f32 = 1e-6,
    mode: u32,
};

pub const HcFuseArgs = extern struct {
    a_addr: u64,
    b_addr: u64,
    c_addr: u64,
    d_addr: u64 = 0,
    e_addr: u64 = 0,
    f_addr: u64 = 0,
    dim: u32 = 2048,
    lowrank: u32 = 256,
    eps: f32 = 1e-6,
    mode: u32,
};

pub const HcNormDownArgs = extern struct {
    hyper_addr: u64,
    hc_norm_addr: u64,
    hc_normed_addr: u64,
    down_w_addr: u64,
    down_s_addr: u64,
    down_b_addr: u64,
    down_out_addr: u64,
    inj_w_addr: u64 = 0,
    inj_s_addr: u64 = 0,
    inj_b_addr: u64 = 0,
    inj_out_addr: u64 = 0,
    eps: f32 = 1e-6,
    _pad: u32 = 0,
};

pub const HcUpGemmArgs = extern struct {
    down_act_addr: u64,
    up_w_addr: u64,
    up_s_addr: u64,
    up_b_addr: u64,
    normed_addr: u64,
    mixed_addr: u64,
    dim: u32 = 2048,
    S: u32,
    eps: f32 = 1e-6,
    _pad: u32 = 0,
};

pub const GdnConvArgs = extern struct {
    x_addr: u64,
    state_addr: u64,
    w_addr: u64,
    out_addr: u64,
    hist_addr: u64 = 0,
    C: u32 = 8192,
    key_dim: u32 = 2048,
    S: u32 = 1,
    eps: f32 = 1e-6,
    mode: u32 = 0,
};

pub const GdnDeltaArgs = extern struct {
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
    S: u32 = 1,
    flags: u32 = 3,
    eps: f32 = 1e-6,
    _pad: u32 = 0,
};

pub const RmsNormGatedArgs = extern struct {
    x_addr: u64,
    z_addr: u64,
    w_addr: u64,
    out_addr: u64,
    eps: f32 = 1e-6,
    _pad: u32 = 0,
};

pub const GdnWyPrepArgs = extern struct {
    qkv_addr: u64,
    a_addr: u64,
    b_addr: u64,
    A_log_addr: u64,
    dt_bias_addr: u64,
    wy_addr: u64,
    S: u32,
    _pad: u32 = 0,
};

pub const GdnChunkArgs = extern struct {
    qkv_addr: u64,
    wy_addr: u64,
    state_addr: u64,
    state_out_addr: u64,
    y_addr: u64,
    S: u32,
    flags: u32 = 3,
};

pub const AttnQkRopeQ8Args = extern struct {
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
    pos0: u32 = 0,
    max_ctx: u32,
    rope_theta: f32 = 10_000_000.0,
    eps: f32 = 1e-6,
    pos_addr: u64 = 0,
};

pub const AttnSdpaQ8Args = extern struct {
    q_addr: u64,
    qg_addr: u64,
    k_cache_addr: u64,
    v_cache_addr: u64,
    k_scale_addr: u64,
    v_scale_addr: u64,
    out_addr: u64,
    split_addr: u64,
    pos0: u32 = 0,
    max_ctx: u32,
    scale: f32 = 0.0625,
    num_splits: u32 = 1,
    phase: u32 = 0,
    s_total: u32 = 1,
    pos_addr: u64 = 0,
};

pub const AttnFlashQ8Args = extern struct {
    q_addr: u64,
    qg_addr: u64,
    k_cache_addr: u64,
    v_cache_addr: u64,
    k_scale_addr: u64,
    v_scale_addr: u64,
    out_addr: u64,
    pos0: u32,
    max_ctx: u32,
    scale: f32 = 0.0625,
    S: u32,
};

pub const AttnQkGemmArgs = extern struct {
    q_addr: u64,
    k_cache_addr: u64,
    k_scale_addr: u64,
    scores_addr: u64,
    pos0: u32,
    max_ctx: u32,
    S: u32,
    k_start: u32,
    k_len: u32,
    k_stride: u32,
    scale: f32 = 0.0625,
    _pad: u32 = 0,
};

pub const AttnSoftmaxArgs = extern struct {
    scores_addr: u64,
    v_scale_addr: u64,
    p_addr: u64,
    ml_addr: u64,
    alpha_addr: u64,
    pos0: u32,
    max_ctx: u32,
    S: u32,
    k_start: u32,
    k_len: u32,
    k_stride: u32,
    _pad: u32 = 0,
};

pub const AttnPvGemmArgs = extern struct {
    p_addr: u64,
    v_cache_addr: u64,
    qg_addr: u64,
    o_acc_addr: u64,
    ml_addr: u64,
    alpha_addr: u64,
    out_addr: u64,
    pos0: u32,
    max_ctx: u32,
    S: u32,
    k_start: u32,
    k_len: u32,
    k_stride: u32,
    is_last: u32,
    _pad: u32 = 0,
};

pub const AttnQkDecArgs = extern struct {
    q_addr: u64,
    k_cache_addr: u64,
    k_scale_addr: u64,
    scores_addr: u64,
    tile_max_addr: u64,
    pos_addr: u64 = 0,
    pos0: u32 = 0,
    max_ctx: u32,
    S: u32,
    k_stride: u32,
    max_tiles: u32,
    scale: f32 = 0.0625,
};

pub const AttnSoftmaxDecArgs = extern struct {
    scores_addr: u64,
    tile_max_addr: u64,
    v_scale_addr: u64,
    p_addr: u64,
    l_part_addr: u64,
    pos_addr: u64 = 0,
    pos0: u32 = 0,
    max_ctx: u32,
    S: u32,
    k_stride: u32,
    max_tiles: u32,
    sm_splits: u32 = 16,
};

pub const AttnPvDecArgs = extern struct {
    p_addr: u64,
    v_cache_addr: u64,
    qg_addr: u64,
    l_part_addr: u64,
    split_addr: u64,
    out_addr: u64,
    pos_addr: u64 = 0,
    pos0: u32 = 0,
    max_ctx: u32,
    S: u32,
    k_stride: u32,
    num_splits: u32,
    sm_splits: u32 = 16,
    phase: u32,
    _pad: u32 = 0,
};

pub const MoeRouterArgs = extern struct {
    x_addr: u64,
    w_addr: u64,
    idx_out_addr: u64,
    w_out_addr: u64 = 0,
    dim: u32 = 2048,
    num_experts: u32 = 256,
    top_k: u32 = 8,
    phase: u32 = 0,
};

pub const MoeRouterGemmArgs = extern struct {
    x_addr: u64,
    w_addr: u64,
    out_addr: u64,
    dim: u32 = 2048,
    num_experts: u32 = 256,
    S: u32,
    _pad: u32 = 0,
};

pub const MoeGroupArgs = extern struct {
    idx_addr: u64,
    tile_expert_addr: u64,
    tile_count_addr: u64,
    tile_sk_addr: u64,
    num_tiles_addr: u64,
    total_pairs: u32,
    max_tiles: u32,
};

pub const ShGateUpArgs = extern struct {
    x_addr: u64,
    gw_addr: u64,
    gs_addr: u64,
    gb_addr: u64,
    uw_addr: u64,
    us_addr: u64,
    ub_addr: u64,
    out_addr: u64,
    H: u32 = 512,
    K: u32 = 2048,
};

pub const MoeGateUpArgs = extern struct {
    x_addr: u64,
    gw_addr: u64,
    gs_addr: u64,
    gb_addr: u64,
    uw_addr: u64,
    us_addr: u64,
    ub_addr: u64,
    idx_addr: u64,
    out_addr: u64,
    H: u32 = 512,
    K: u32 = 2048,
    top_k: u32 = 8,
    group_size: u32 = 64,
};

pub const MoeGateUpS2Args = extern struct {
    x_addr: u64,
    gw_addr: u64,
    gs_addr: u64,
    gb_addr: u64,
    uw_addr: u64,
    us_addr: u64,
    ub_addr: u64,
    idx_addr: u64,
    out_addr: u64,
    H: u32 = 512,
    K: u32 = 2048,
    top_k: u32 = 8,
    group_size: u32 = 64,
    cache_slot_addr: u64 = 0,
    cache_pool_addr: u64 = 0,
    S: u32 = 2,
    _pad0: u32 = 0,
};

pub const MoeGateUpGemmArgs = extern struct {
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
    H: u32 = 512,
    K: u32 = 2048,
};

pub const MoeDownFusedArgs = extern struct {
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
    M: u32 = 2048,
    K: u32 = 512,
};

pub const MoeDownFusedS2Args = extern struct {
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
    M: u32 = 2048,
    K: u32 = 512,
    S: u32 = 2,
    _pad: u32 = 0,
    cache_slot_addr: u64 = 0,
    cache_pool_addr: u64 = 0,
};

pub const MoeDownGemmArgs = extern struct {
    mid_addr: u64,
    w_addr: u64,
    s_addr: u64,
    b_addr: u64,
    tile_expert_addr: u64,
    tile_count_addr: u64,
    tile_sk_addr: u64,
    num_tiles_addr: u64,
    out_addr: u64,
    M: u32 = 2048,
    K: u32 = 512,
};

pub const MoeDownCombineArgs = extern struct {
    mid_addr: u64,
    w_addr: u64,
    s_addr: u64,
    b_addr: u64,
    idx_addr: u64,
    out_addr: u64,
    M: u32 = 2048,
    K: u32 = 512,
    top_k: u32 = 8,
    group_size: u32 = 64,
    phase: u32 = 1,
    _pad: u32 = 0,
};

pub const ArgmaxFastArgs = extern struct {
    logits_bf16: u64,
    part_val_addr: u64,
    part_idx_addr: u64,
    out_tok_addr: u64,
    out_val_addr: u64 = 0,
    cand_cnt_addr: u64 = 0,
    vocab_size: u32 = 248320,
    phase: u32 = 0,
};

pub const CandCompactArgs = extern struct {
    logits_bf16: u64,
    out_val_addr: u64,
    cand_cnt_addr: u64,
    cand_ids_addr: u64,
    cand_vals_addr: u64,
    vocab_size: u32 = 248320,
    max_cands: u32 = 512,
    delta: f32 = 0.0,
    _pad0: u32 = 0,
    delta_addr: u64 = 0,
};

pub const MtpPrepArgs = extern struct {
    a_addr: u64,
    b_addr: u64 = 0,
    c_addr: u64,
    dim: u32,
    eps: f32 = 1e-6,
    mode: u32,
    _pad: u32 = 0,
};
