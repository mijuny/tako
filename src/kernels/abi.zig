//! Shared kernel argument ABI (`extern struct` layouts) used by both NVIDIA RTX and AMD RDNA 4.
//! Vendor-only kernel structs live in `src/kernels/nv/abi.zig` and `src/kernels/amd/abi.zig`.

const std = @import("std");

pub const RmsNormArgs = extern struct {
    x_addr: u64,
    w_addr: u64,
    out_addr: u64,
    dim: u32,
    eps: f32,
    flags: u32,
    _pad0: u32 = 0,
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

pub const ExpertTierEntry = extern struct {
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

test "Shared NV+AMD kernel ABI struct layouts" {
    try std.testing.expectEqual(@as(usize, 40), @sizeOf(RmsNormArgs));
    try std.testing.expectEqual(@as(usize, 128), @sizeOf(ExpertTierEntry));
    try std.testing.expectEqual(@as(usize, 64), @offsetOf(ExpertTierEntry, "dw"));
    try std.testing.expectEqual(@as(usize, 56), @sizeOf(Qwen4MoeCombineArgs));
}
