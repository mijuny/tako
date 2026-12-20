//! Apple AGX G13X (`qwen4_g13x.agxbin`) bare-metal kernel ABI structs and offline bundle validator.
//!
//! Every struct layout is `extern struct` matching the exact GLSL 460 std430 `push_constant`
//! block of the corresponding `src/kernels/apple/qwen4/q4_*.comp` shader.

const std = @import("std");
const agxbin = @import("../../hal/apple/agxbin.zig");
const replay = @import("../../hal/apple/replay.zig");

pub const QWEN4_G13X_AGXBIN = @embedFile("agxbin/qwen4_g13x.agxbin");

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

pub const Q4AgxKernels = struct {
    embed_affine8: replay.LoadedKernel,
    qmm_affine8: replay.LoadedKernel,
    qmm_affine8_s2: replay.LoadedKernel,
    qmm_affine8_gemm: replay.LoadedKernel,
    qmm_affine8_gemm_m32: replay.LoadedKernel,
    qmm_affine8_small_m: replay.LoadedKernel,
    qmm_affine6: replay.LoadedKernel,
    qmm_affine6_s2: replay.LoadedKernel,
    ple_post: replay.LoadedKernel,
    hc_fuse: replay.LoadedKernel,
    hc_norm_down: replay.LoadedKernel,
    hc_norm_down_s2: replay.LoadedKernel,
    hc_up_s2: replay.LoadedKernel,
    hc_up_gemm: replay.LoadedKernel,
    gdn_conv: replay.LoadedKernel,
    gdn_delta: replay.LoadedKernel,
    rmsnorm_gated: replay.LoadedKernel,
    gdn_wy_prep: replay.LoadedKernel,
    gdn_chunk: replay.LoadedKernel,
    attn_qk_rope_q8: replay.LoadedKernel,
    attn_sdpa_q8: replay.LoadedKernel,
    attn_sdpa_q8_cm: replay.LoadedKernel,
    attn_flash_q8: replay.LoadedKernel,
    attn_qk_gemm: replay.LoadedKernel,
    attn_softmax: replay.LoadedKernel,
    attn_pv_gemm: replay.LoadedKernel,
    attn_qk_dec: replay.LoadedKernel,
    attn_softmax_dec: replay.LoadedKernel,
    attn_pv_dec: replay.LoadedKernel,
    moe_router: replay.LoadedKernel,
    moe_router_gemm: replay.LoadedKernel,
    moe_group: replay.LoadedKernel,
    sh_gate_up: replay.LoadedKernel,
    sh_gate_up_s2: replay.LoadedKernel,
    moe_gate_up: replay.LoadedKernel,
    moe_gate_up_s2: replay.LoadedKernel,
    moe_gate_up_gemm: replay.LoadedKernel,
    moe_down_fused: replay.LoadedKernel,
    moe_down_fused_s2: replay.LoadedKernel,
    moe_down_gemm: replay.LoadedKernel,
    moe_down_combine: replay.LoadedKernel,
    argmax_fast: replay.LoadedKernel,
    cand_compact: replay.LoadedKernel,
    mtp_prep: replay.LoadedKernel,

    pub fn bind(mod: *const replay.AgxKernelModule) !Q4AgxKernels {
        return .{
            .embed_affine8 = try mod.findKernel("q4_embed_affine8"),
            .qmm_affine8 = try mod.findKernel("q4_qmm_affine8"),
            .qmm_affine8_s2 = try mod.findKernel("q4_qmm_affine8_s2"),
            .qmm_affine8_gemm = try mod.findKernel("q4_qmm_affine8_gemm"),
            .qmm_affine8_gemm_m32 = try mod.findKernel("q4_qmm_affine8_gemm_m32"),
            .qmm_affine8_small_m = try mod.findKernel("q4_qmm_affine8_small_m"),
            .qmm_affine6 = try mod.findKernel("q4_qmm_affine6"),
            .qmm_affine6_s2 = try mod.findKernel("q4_qmm_affine6_s2"),
            .ple_post = try mod.findKernel("q4_ple_post"),
            .hc_fuse = try mod.findKernel("q4_hc_fuse"),
            .hc_norm_down = try mod.findKernel("q4_hc_norm_down"),
            .hc_norm_down_s2 = try mod.findKernel("q4_hc_norm_down_s2"),
            .hc_up_s2 = try mod.findKernel("q4_hc_up_s2"),
            .hc_up_gemm = try mod.findKernel("q4_hc_up_gemm"),
            .gdn_conv = try mod.findKernel("q4_gdn_conv"),
            .gdn_delta = try mod.findKernel("q4_gdn_delta"),
            .rmsnorm_gated = try mod.findKernel("q4_rmsnorm_gated"),
            .gdn_wy_prep = try mod.findKernel("q4_gdn_wy_prep"),
            .gdn_chunk = try mod.findKernel("q4_gdn_chunk"),
            .attn_qk_rope_q8 = try mod.findKernel("q4_attn_qk_rope_q8"),
            .attn_sdpa_q8 = try mod.findKernel("q4_attn_sdpa_q8"),
            .attn_sdpa_q8_cm = try mod.findKernel("q4_attn_sdpa_q8_cm"),
            .attn_flash_q8 = try mod.findKernel("q4_attn_flash_q8"),
            .attn_qk_gemm = try mod.findKernel("q4_attn_qk_gemm"),
            .attn_softmax = try mod.findKernel("q4_attn_softmax"),
            .attn_pv_gemm = try mod.findKernel("q4_attn_pv_gemm"),
            .attn_qk_dec = try mod.findKernel("q4_attn_qk_dec"),
            .attn_softmax_dec = try mod.findKernel("q4_attn_softmax_dec"),
            .attn_pv_dec = try mod.findKernel("q4_attn_pv_dec"),
            .moe_router = try mod.findKernel("q4_moe_router"),
            .moe_router_gemm = try mod.findKernel("q4_moe_router_gemm"),
            .moe_group = try mod.findKernel("q4_moe_group"),
            .sh_gate_up = try mod.findKernel("q4_sh_gate_up"),
            .sh_gate_up_s2 = try mod.findKernel("q4_sh_gate_up_s2"),
            .moe_gate_up = try mod.findKernel("q4_moe_gate_up"),
            .moe_gate_up_s2 = try mod.findKernel("q4_moe_gate_up_s2"),
            .moe_gate_up_gemm = try mod.findKernel("q4_moe_gate_up_gemm"),
            .moe_down_fused = try mod.findKernel("q4_moe_down_fused"),
            .moe_down_fused_s2 = try mod.findKernel("q4_moe_down_fused_s2"),
            .moe_down_gemm = try mod.findKernel("q4_moe_down_gemm"),
            .moe_down_combine = try mod.findKernel("q4_moe_down_combine"),
            .argmax_fast = try mod.findKernel("q4_argmax_fast"),
            .cand_compact = try mod.findKernel("q4_cand_compact"),
            .mtp_prep = try mod.findKernel("q4_mtp_prep"),
        };
    }
};

test "Embedded qwen4_g13x.agxbin validates offline with 44 zero-spill kernels & exact ABI sizes" {
    const bundle = try agxbin.AgxBundle.parseAndValidate(QWEN4_G13X_AGXBIN, .{
        .chip = .g13x,
        .has_soft_faults = true,
    });
    try std.testing.expectEqual(@as(usize, 44), bundle.kernelCount());

    const checks = .{
        .{ "q4_embed_affine8", @sizeOf(EmbedAffine8Args) },
        .{ "q4_qmm_affine8", @sizeOf(QmmAffine8Args) },
        .{ "q4_qmm_affine8_s2", @sizeOf(QmmAffine8Args) },
        .{ "q4_qmm_affine8_gemm", @sizeOf(QmmAffine8Args) },
        .{ "q4_qmm_affine8_gemm_m32", @sizeOf(QmmAffine8Args) },
        .{ "q4_qmm_affine8_small_m", @sizeOf(QmmAffine8Args) },
        .{ "q4_qmm_affine6", @sizeOf(QmmAffine6Args) },
        .{ "q4_qmm_affine6_s2", @sizeOf(QmmAffine6Args) },
        .{ "q4_ple_post", @sizeOf(PlePostArgs) },
        .{ "q4_hc_fuse", @sizeOf(HcFuseArgs) },
        .{ "q4_hc_norm_down", @sizeOf(HcNormDownArgs) },
        .{ "q4_hc_norm_down_s2", @sizeOf(HcNormDownArgs) },
        .{ "q4_hc_up_s2", @sizeOf(HcFuseArgs) },
        .{ "q4_hc_up_gemm", @sizeOf(HcUpGemmArgs) },
        .{ "q4_gdn_conv", @sizeOf(GdnConvArgs) },
        .{ "q4_gdn_delta", @sizeOf(GdnDeltaArgs) },
        .{ "q4_rmsnorm_gated", @sizeOf(RmsNormGatedArgs) },
        .{ "q4_gdn_wy_prep", @sizeOf(GdnWyPrepArgs) },
        .{ "q4_gdn_chunk", @sizeOf(GdnChunkArgs) },
        .{ "q4_attn_qk_rope_q8", @sizeOf(AttnQkRopeQ8Args) },
        .{ "q4_attn_sdpa_q8", @sizeOf(AttnSdpaQ8Args) },
        .{ "q4_attn_sdpa_q8_cm", @sizeOf(AttnSdpaQ8Args) },
        .{ "q4_attn_flash_q8", @sizeOf(AttnFlashQ8Args) },
        .{ "q4_attn_qk_gemm", @sizeOf(AttnQkGemmArgs) },
        .{ "q4_attn_softmax", @sizeOf(AttnSoftmaxArgs) },
        .{ "q4_attn_pv_gemm", @sizeOf(AttnPvGemmArgs) },
        .{ "q4_attn_qk_dec", @sizeOf(AttnQkDecArgs) },
        .{ "q4_attn_softmax_dec", @sizeOf(AttnSoftmaxDecArgs) },
        .{ "q4_attn_pv_dec", @sizeOf(AttnPvDecArgs) },
        .{ "q4_moe_router", @sizeOf(MoeRouterArgs) },
        .{ "q4_moe_router_gemm", @sizeOf(MoeRouterGemmArgs) },
        .{ "q4_moe_group", @sizeOf(MoeGroupArgs) },
        .{ "q4_sh_gate_up", @sizeOf(ShGateUpArgs) },
        .{ "q4_sh_gate_up_s2", @sizeOf(ShGateUpArgs) },
        .{ "q4_moe_gate_up", @sizeOf(MoeGateUpArgs) },
        .{ "q4_moe_gate_up_s2", @sizeOf(MoeGateUpS2Args) },
        .{ "q4_moe_gate_up_gemm", @sizeOf(MoeGateUpGemmArgs) },
        .{ "q4_moe_down_fused", @sizeOf(MoeDownFusedArgs) },
        .{ "q4_moe_down_fused_s2", @sizeOf(MoeDownFusedS2Args) },
        .{ "q4_moe_down_gemm", @sizeOf(MoeDownGemmArgs) },
        .{ "q4_moe_down_combine", @sizeOf(MoeDownCombineArgs) },
        .{ "q4_argmax_fast", @sizeOf(ArgmaxFastArgs) },
        .{ "q4_cand_compact", @sizeOf(CandCompactArgs) },
        .{ "q4_mtp_prep", @sizeOf(MtpPrepArgs) },
    };
    inline for (checks) |c| {
        const k = try bundle.findKernel(c[0]);
        const entry = k.entry;
        try std.testing.expectEqual(@as(u32, 0), entry.spills);
        try std.testing.expectEqual(@as(u32, 0), entry.scratch_size);
        try std.testing.expectEqual(@as(u32, 0), entry.preamble_scratch_size);
        try std.testing.expect(@as(usize, entry.arg_halfs) * 2 <= c[1]);
    }

    // Explicit std430 push-constant offset assertions for Gate 4 attention super-tile & dec ABI
    try std.testing.expectEqual(@as(usize, 24), @offsetOf(AttnQkGemmArgs, "scores_addr"));
    try std.testing.expectEqual(@as(usize, 44), @offsetOf(AttnQkGemmArgs, "k_start"));
    try std.testing.expectEqual(@as(usize, 52), @offsetOf(AttnQkGemmArgs, "k_stride"));
    try std.testing.expectEqual(@as(usize, 16), @offsetOf(AttnSoftmaxArgs, "p_addr"));
    try std.testing.expectEqual(@as(usize, 52), @offsetOf(AttnSoftmaxArgs, "k_start"));
    try std.testing.expectEqual(@as(usize, 60), @offsetOf(AttnSoftmaxArgs, "k_stride"));
    try std.testing.expectEqual(@as(usize, 68), @offsetOf(AttnPvGemmArgs, "k_start"));
    try std.testing.expectEqual(@as(usize, 76), @offsetOf(AttnPvGemmArgs, "k_stride"));
    try std.testing.expectEqual(@as(usize, 80), @offsetOf(AttnPvGemmArgs, "is_last"));
    try std.testing.expectEqual(@as(usize, 72), @sizeOf(AttnQkDecArgs));
    try std.testing.expectEqual(@as(usize, 32), @offsetOf(AttnQkDecArgs, "tile_max_addr"));
    try std.testing.expectEqual(@as(usize, 64), @offsetOf(AttnQkDecArgs, "max_tiles"));
    try std.testing.expectEqual(@as(usize, 68), @offsetOf(AttnQkDecArgs, "scale"));
    try std.testing.expectEqual(@as(usize, 72), @sizeOf(AttnSoftmaxDecArgs));
    try std.testing.expectEqual(@as(usize, 32), @offsetOf(AttnSoftmaxDecArgs, "l_part_addr"));
    try std.testing.expectEqual(@as(usize, 64), @offsetOf(AttnSoftmaxDecArgs, "max_tiles"));
    try std.testing.expectEqual(@as(usize, 68), @offsetOf(AttnSoftmaxDecArgs, "sm_splits"));
    try std.testing.expectEqual(@as(usize, 88), @sizeOf(AttnPvDecArgs));
    try std.testing.expectEqual(@as(usize, 24), @offsetOf(AttnPvDecArgs, "l_part_addr"));
    try std.testing.expectEqual(@as(usize, 72), @offsetOf(AttnPvDecArgs, "num_splits"));
    try std.testing.expectEqual(@as(usize, 76), @offsetOf(AttnPvDecArgs, "sm_splits"));
    try std.testing.expectEqual(@as(usize, 80), @offsetOf(AttnPvDecArgs, "phase"));
}
