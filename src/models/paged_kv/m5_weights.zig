//! Shared Mistral 5 Nano 95B-A7B UMA weight descriptors, geometry constants, and
//! dense/MoE/MQA weight binding helpers used by Apple AGX (`models/agx/`) and Intel Xe3 (`models/intel/`).

const std = @import("std");
const m5_common = @import("../mistral5_common.zig");
const weights_mod = @import("../../tensor_io.zig");

pub const DIM: u32 = m5_common.DIM;
pub const NUM_STREAMS: u32 = m5_common.NUM_STREAMS;
pub const VOCAB: u32 = m5_common.VOCAB;
pub const EOS_TOKEN_ID: u32 = m5_common.EOS_TOKEN_ID;
pub const NORM_EPS: f32 = m5_common.NORM_EPS;

pub const GDP_NH: u32 = m5_common.GDP_NH;
pub const GDP_DK: u32 = m5_common.GDP_DK;
pub const GDP_DV: u32 = m5_common.GDP_DV;
pub const GDP_Q_DIM: u32 = m5_common.GDP_Q_DIM;
pub const GDP_K_DIM: u32 = m5_common.GDP_K_DIM;
pub const GDP_V_DIM: u32 = m5_common.GDP_V_DIM;
pub const GDP_O_DIM: u32 = m5_common.GDP_O_DIM;
pub const GDP_BETA_DIM: u32 = m5_common.GDP_BETA_DIM;

pub const MQA_NQ: u32 = m5_common.MQA_NH;
pub const MQA_Q_DIM: u32 = m5_common.MQA_Q_DIM;
pub const MQA_KV_DIM: u32 = m5_common.MQA_KV_DIM;
pub const MQA_SCALE: f32 = 0.0625;

pub const DSA_NH: u32 = m5_common.DSA_NH;
pub const DSA_HD: u32 = m5_common.DSA_HD;
pub const DSA_Q_DIM: u32 = m5_common.DSA_Q_DIM;
pub const DSA_TOPK: u32 = m5_common.DSA_TOPK;
pub const DSA_EPS: f32 = m5_common.DSA_NORM_EPS;

pub const DENSE_FFN_INTER: u32 = m5_common.DENSE_FFN_INTER;
pub const MOE_NUM_EXPERTS: u32 = m5_common.MOE_NUM_EXPERTS;
pub const MOE_TOP_K: u32 = m5_common.MOE_TOP_K;
pub const MOE_LATENT: u32 = m5_common.MOE_LATENT;
pub const MOE_INTER: u32 = m5_common.MOE_INTER;
pub const MOE_SHARED_INTER: u32 = m5_common.MOE_SHARED_INTER;
pub const MOE_ROUTED_SCALE: f32 = m5_common.MOE_ROUTED_SCALE;

pub const MAX_LAYER_ENTRIES: usize = m5_common.MAX_LAYER_ENTRIES;
pub const MAX_GDP_LAYERS: usize = m5_common.MAX_GDP_LAYERS;
pub const MAX_MQA_LAYERS: usize = m5_common.MAX_MQA_LAYERS;
pub const MAX_MOE_LAYERS: usize = m5_common.MAX_MOE_LAYERS;

pub const MAX_BATCH: u32 = 1024;
pub const MAX_MOE_TILES: u32 = 1024;
pub const GDP_SPLIT_Y: u32 = 4;
pub const DSA_STRIPE: u32 = 48;
pub const MAX_CANDS: u32 = 4096;
pub const MAX_RESCORE: u32 = 16384;
pub const SDPA_SPLITS: u32 = 32;
pub const DSA_TOPK_TMP_SLOT_U32: u32 = 32784;

pub const DenseLinear = struct {
    addr: u64 = 0,
    scale_addr: u64 = 0,
    w_host: ?[*]const u8 = null,
    s_host: ?[*]const u8 = null,
};

pub const WideReadCoeff = struct { r: [3]f32 = .{ 1.0, 0.0, 0.0 } };
pub const WideWriteCoeff = struct { w: [3]f32 = .{ 0.0, 0.0, 0.0 }, ret: [3]f32 = .{ 1.0, 1.0, 1.0 } };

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

pub const DenseFfnWeights = struct { w1: DenseLinear = .{}, w2: DenseLinear = .{} };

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
    experts_base_va: u64 = 0,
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

pub const LayerWeights = struct {
    desc: m5_common.LayerDesc,
    attn_norm: u64 = 0,
    attn_read: WideReadCoeff = .{},
    attn_write: WideWriteCoeff = .{},
    gdp: GdpWeights = .{},
    mqa: MqaWeights = .{},
    ffn_norm: u64 = 0,
    ffn_norm_host: ?[*]const u16 = null,
    ffn_read: WideReadCoeff = .{},
    ffn_write: WideWriteCoeff = .{},
    dense_ffn: DenseFfnWeights = .{},
    moe: MoeWeights = .{},
};

pub const LoadedDenseTensor = struct {
    addr: u64 = 0,
    scale_addr: u64 = 0,
    w_host: ?[*]const u8 = null,
    s_host: ?[*]const u8 = null,
    bytes: u64 = 0,
    is_f32: bool = false,
    is_bf16: bool = false,
    ndim: u8 = 0,
    shape: [4]u64 = .{ 0, 0, 0, 0 },
};

pub fn shouldSkipTensor(name: []const u8, load_mtp: bool) bool {
    inline for (.{ "vision_encoder.", "patch_merger.", "pre_mm_projector_norm.", "vision_language_adapter." }) |p| {
        if (std.mem.startsWith(u8, name, p)) return true;
    }
    if (!load_mtp and (std.mem.startsWith(u8, name, "mtp_layers.") or std.mem.startsWith(u8, name, "mtp_linear.") or std.mem.startsWith(u8, name, "mtp_norm"))) return true;
    return std.mem.indexOf(u8, name, ".qscale_weight") != null;
}

pub fn isHostScalarTensor(name: []const u8) bool {
    inline for (.{ ".read_logit", ".write_logit", ".retention_logit", ".decay.A_log", ".decay.dt_bias" }) |sfx| {
        if (std.mem.endsWith(u8, name, sfx)) return true;
    }
    return false;
}

pub fn shouldQuantizeFp8(name: []const u8) bool {
    if (std.mem.eql(u8, name, "mtp_linear.weight")) return true;
    if (!std.mem.startsWith(u8, name, "layers.") and !std.mem.startsWith(u8, name, "mtp_layers.")) return false;
    inline for (.{
        ".attention.wq.weight",      ".attention.wk.weight",            ".attention.wv.weight",          ".attention.wo.weight",
        ".attention.wo_gate.weight", ".ffn.ffn.w1.weight",              ".ffn.ffn.w2.weight",            ".shared_experts.w1.weight",
        ".shared_experts.w2.weight", ".routed_expert_down_proj.weight", ".routed_expert_up_proj.weight",
    }) |sfx| {
        if (std.mem.endsWith(u8, name, sfx)) return true;
    }
    return false;
}

pub fn readHostBf16Vec(comptime N: usize, host_map: *const std.StringHashMap([]u8), name: []const u8) ![N]f32 {
    const raw = host_map.get(name) orelse return error.MissingTensor;
    if (raw.len != N * 2) return error.UnexpectedScalarTensor;
    var out: [N]f32 = undefined;
    for (0..N) |i| out[i] = weights_mod.bf16ToF32(std.mem.readInt(u16, raw[i * 2 ..][0..2], .little));
    return out;
}

pub fn readReadCoeff(host_map: *const std.StringHashMap([]u8), comptime fmt: []const u8, args: anytype) !WideReadCoeff {
    var buf: [256]u8 = undefined;
    const v = try readHostBf16Vec(3, host_map, try std.fmt.bufPrint(&buf, fmt, args));
    return .{ .r = m5_common.readCoeffFromLogits(v) };
}

pub fn readWriteCoeff(host_map: *const std.StringHashMap([]u8), comptime prefix_fmt: []const u8, args: anytype) !WideWriteCoeff {
    var pbuf: [200]u8 = undefined;
    const pref = try std.fmt.bufPrint(&pbuf, prefix_fmt, args);
    var wbuf: [256]u8 = undefined;
    var rbuf: [256]u8 = undefined;
    const wv = try readHostBf16Vec(3, host_map, try std.fmt.bufPrint(&wbuf, "{s}.writer.write_logit", .{pref}));
    const rv = try readHostBf16Vec(3, host_map, try std.fmt.bufPrint(&rbuf, "{s}.writer.discount.retention_logit", .{pref}));
    const c = m5_common.writeCoeffFromLogits(wv, rv);
    return .{ .w = c.w, .ret = c.ret };
}

pub fn reqDense(map: *const std.StringHashMap(LoadedDenseTensor), comptime fmt: []const u8, args: anytype) !LoadedDenseTensor {
    var buf: [256]u8 = undefined;
    const name = try std.fmt.bufPrint(&buf, fmt, args);
    return map.get(name) orelse {
        std.debug.print("Mistral5: missing tensor {s}\n", .{name});
        return error.MissingTensor;
    };
}

pub fn toLin(t: LoadedDenseTensor) DenseLinear {
    return .{ .addr = t.addr, .scale_addr = t.scale_addr, .w_host = t.w_host, .s_host = t.s_host };
}

pub fn toLinChecked(t: LoadedDenseTensor, out_dim: u64, in_dim: u64) !DenseLinear {
    const elems = out_dim * in_dim;
    if (!t.is_bf16 or t.is_f32 or t.ndim != 2 or t.shape[0] != out_dim or t.shape[1] != in_dim) return error.InvalidTensorDtypeOrSize;
    if (t.bytes != (if (t.scale_addr != 0) elems else elems * 2)) return error.InvalidTensorDtypeOrSize;
    return toLin(t);
}

pub fn reqBf16Addr(t: LoadedDenseTensor, elems: u64) !u64 {
    if (!t.is_bf16 or t.is_f32 or t.scale_addr != 0 or t.bytes != elems * 2 or t.ndim != 1 or t.shape[0] != elems) return error.InvalidTensorDtypeOrSize;
    return t.addr;
}

pub fn reqBf16ConvAddr(t: LoadedDenseTensor, rows: u64, kernel: u64) !u64 {
    if (!t.is_bf16 or t.is_f32 or t.scale_addr != 0 or t.bytes != rows * kernel * 2) return error.InvalidTensorDtypeOrSize;
    const ok_2d = (t.ndim == 2 and t.shape[0] == rows and t.shape[1] == kernel);
    const ok_3d = (t.ndim == 3 and t.shape[0] == rows and ((t.shape[1] == kernel and t.shape[2] == 1) or (t.shape[1] == 1 and t.shape[2] == kernel)));
    if (!ok_2d and !ok_3d) return error.InvalidTensorDtypeOrSize;
    return t.addr;
}

pub fn bindMqaWeights(map: *const std.StringHashMap(LoadedDenseTensor), comptime pref: []const u8, args: anytype) !MqaWeights {
    var pbuf: [64]u8 = undefined;
    const p = try std.fmt.bufPrint(&pbuf, pref, args);
    return .{
        .wq = try toLinChecked(try reqDense(map, "{s}.attention.wq.weight", .{p}), MQA_Q_DIM, DIM),
        .wk = try toLinChecked(try reqDense(map, "{s}.attention.wk.weight", .{p}), MQA_KV_DIM, DIM),
        .wv = try toLinChecked(try reqDense(map, "{s}.attention.wv.weight", .{p}), MQA_KV_DIM, DIM),
        .wo = try toLinChecked(try reqDense(map, "{s}.attention.wo.weight", .{p}), DIM, MQA_Q_DIM),
        .idx_q_norm_w = try reqBf16Addr(try reqDense(map, "{s}.attention.indexer.q_input_norm.weight", .{p}), DIM),
        .idx_q_norm_b = try reqBf16Addr(try reqDense(map, "{s}.attention.indexer.q_input_norm.bias", .{p}), DIM),
        .idx_k_norm_w = try reqBf16Addr(try reqDense(map, "{s}.attention.indexer.k_norm.weight", .{p}), DSA_HD),
        .idx_k_norm_b = try reqBf16Addr(try reqDense(map, "{s}.attention.indexer.k_norm.bias", .{p}), DSA_HD),
        .idx_wq_b = try toLinChecked(try reqDense(map, "{s}.attention.indexer.wq_b.weight", .{p}), DSA_NH * DSA_HD, DIM),
        .idx_wk = try toLinChecked(try reqDense(map, "{s}.attention.indexer.wk.weight", .{p}), DSA_HD, DIM),
        .idx_weights_proj = try toLinChecked(try reqDense(map, "{s}.attention.indexer.weights_proj.weight", .{p}), DSA_NH, DIM),
    };
}

pub fn bindMoeWeights(
    map: *const std.StringHashMap(LoadedDenseTensor),
    comptime pref: []const u8,
    args: anytype,
    experts_base_va: u64,
    shortcut_read: WideReadCoeff,
) !MoeWeights {
    var pbuf: [64]u8 = undefined;
    const p = try std.fmt.bufPrint(&pbuf, pref, args);
    const rb_t = try reqDense(map, "{s}.router_biases", .{p});
    if (!rb_t.is_f32 or rb_t.bytes != @as(u64, MOE_NUM_EXPERTS) * 4) return error.InvalidTensorDtypeOrSize;
    return .{
        .shortcut_norm = try reqBf16Addr(try reqDense(map, "{s}.shortcut_moe_pre_norm.weight", .{p}), DIM),
        .shortcut_read = shortcut_read,
        .gate_w = try toLinChecked(try reqDense(map, "{s}.gate.weight", .{p}), MOE_NUM_EXPERTS, DIM),
        .router_biases = rb_t.addr,
        .down_proj = try toLinChecked(try reqDense(map, "{s}.routed_expert_down_proj.weight", .{p}), MOE_LATENT, DIM),
        .up_proj = try toLinChecked(try reqDense(map, "{s}.routed_expert_up_proj.weight", .{p}), DIM, MOE_LATENT),
        .routed_norm = try reqBf16Addr(try reqDense(map, "{s}.routed_expert_norm.weight", .{p}), MOE_LATENT),
        .sh_w1 = try toLinChecked(try reqDense(map, "{s}.shared_experts.w1.weight", .{p}), MOE_SHARED_INTER, DIM),
        .sh_w2 = try toLinChecked(try reqDense(map, "{s}.shared_experts.w2.weight", .{p}), DIM, MOE_SHARED_INTER),
        .experts_base_va = experts_base_va,
    };
}
