//! Shared Qwen4-35B-A3B UMA weight descriptors, geometry constants, and safetensors
//! index helpers used by both Apple AGX (`models/agx/`) and Intel Xe3 (`models/intel/`).

const std = @import("std");
const tensor_io = @import("../../tensor_io.zig");
const q4c = @import("../qwen4_common.zig");

const weights_mod = tensor_io;

pub const DIM: u32 = 2048;
pub const HC_COUNT: u32 = 4;
pub const HC_DIM: u32 = DIM * HC_COUNT; // 8192
pub const HC_LOWRANK: u32 = 256;
pub const NUM_LAYERS: usize = 40;
pub const NUM_GDN_LAYERS: usize = 30;
pub const NUM_ATTN_LAYERS: usize = 10;

pub const GDN_NK: u32 = 16;
pub const GDN_NV: u32 = 32;
pub const GDN_DK: u32 = 128;
pub const GDN_DV: u32 = 128;
pub const GDN_KEY_DIM: u32 = GDN_NK * GDN_DK; // 2048
pub const GDN_VAL_DIM: u32 = GDN_NV * GDN_DV; // 4096
pub const GDN_CONV_DIM: u32 = GDN_KEY_DIM * 2 + GDN_VAL_DIM; // 8192

pub const ATTN_NH: u32 = 16;
pub const ATTN_NKV: u32 = 2;
pub const ATTN_HD: u32 = 256;
pub const ATTN_Q_DIM: u32 = ATTN_NH * ATTN_HD; // 4096
pub const ATTN_QG_DIM: u32 = ATTN_Q_DIM * 2; // 8192
pub const ATTN_KV_DIM: u32 = ATTN_NKV * ATTN_HD; // 512

pub const NUM_EXPERTS: u32 = 256;
pub const TOP_K: u32 = 8;
pub const MOE_INTER: u32 = 512;
pub const SHARED_INTER: u32 = 512;
pub const VOCAB: u32 = 248320;
pub const EOS_TOKEN_ID: u32 = 248044;
pub const RMS_EPS: f32 = 1e-6;
pub const ROPE_THETA: f32 = 10_000_000.0;
pub const MAX_SPLIT_SLOTS: u32 = 128;
pub const ATTN_K_SUPER: u32 = 1024;
pub const MAX_BATCH: u32 = 512;
pub const MAX_MOE_TILES: u32 = 512; // >= 256 + (512 * 8) / 16
pub const MAX_CANDS: u32 = 512;
pub const MAX_SUPPORTED_CTX: u32 = 131_072;

pub const PLE_SHARDS: usize = 128;
pub const PLE_ROWS_PER_SHARD: u64 = 1250028;
pub const PLE_HEADS: usize = 16;
pub const PLE_HEAD_DIM: usize = 128;

pub const QuantLinear = struct {
    w: u64 = 0,
    s: u64 = 0,
    b: u64 = 0,
    group_size: u32 = 64,
};

pub const HcWeights = struct {
    hc_norm: u64 = 0,
    down: QuantLinear = .{},
    up: QuantLinear = .{},
    inject: QuantLinear = .{},
};

pub const PleWeights = struct {
    key_proj: QuantLinear = .{},
    value_proj: QuantLinear = .{},
    norm_key: u64 = 0,
    norm_query: u64 = 0,
    norm_conv: u64 = 0,
    conv1d_w: u64 = 0,
};

pub const LayerWeights = struct {
    orig_idx: usize = 0,
    is_full_attn: bool = false,
    has_ple: bool = false,
    gdn_slot: usize = 0,
    attn_slot: usize = 0,

    attn_hc: HcWeights = .{},
    mlp_hc: HcWeights = .{},

    in_proj_qkv: QuantLinear = .{},
    in_proj_z: QuantLinear = .{},
    in_proj_a: QuantLinear = .{},
    in_proj_b: QuantLinear = .{},
    out_proj_gdn: QuantLinear = .{},
    gdn_conv_w: u64 = 0,
    gdn_A_log: u64 = 0,
    gdn_dt_bias: u64 = 0,
    gdn_norm_w: u64 = 0,

    q_proj: QuantLinear = .{},
    k_proj: QuantLinear = .{},
    v_proj: QuantLinear = .{},
    o_proj: QuantLinear = .{},
    q_norm: u64 = 0,
    k_norm: u64 = 0,

    router_w: u64 = 0,
    exp_gate: QuantLinear = .{},
    exp_up: QuantLinear = .{},
    exp_down: QuantLinear = .{},
    sh_gate: QuantLinear = .{},
    sh_up: QuantLinear = .{},
    sh_down: QuantLinear = .{},
    sh_expert_gate: QuantLinear = .{},
};

pub const MtpWeights = struct {
    pre_fc_norm_embedding: u64,
    pre_fc_norm_hidden: u64,
    fc_embedding: QuantLinear,
    fc_hidden: QuantLinear,
    layer: LayerWeights,
    final_mixer: HcWeights,
};

pub fn isFoldedOneNormTensor(name: []const u8) bool {
    inline for (.{
        ".hc_norm.weight",
        ".q_norm.weight",
        ".k_norm.weight",
        ".ple.norm_key.weight",
        ".ple.norm_query.weight",
        ".ple.norm_conv.weight",
        "mtp.pre_fc_norm_embedding.weight",
        "mtp.pre_fc_norm_hidden.weight",
    }) |sfx| {
        if (std.mem.endsWith(u8, name, sfx)) return true;
    }
    return false;
}

pub fn tensorWanted(name: []const u8, load_mtp: bool) bool {
    if (std.mem.startsWith(u8, name, "vision_tower.")) return false;
    if (std.mem.indexOf(u8, name, ".indexer.") != null) return false;
    if (std.mem.indexOf(u8, name, ".ngram_embedding.shards.") != null) return false;
    if (!load_mtp and std.mem.startsWith(u8, name, "mtp.")) return false;
    return true;
}

pub fn loadWeightMap(allocator: std.mem.Allocator, model_dir: []const u8) !std.json.Parsed(std.json.Value) {
    const idx_path = try std.fmt.allocPrint(allocator, "{s}/model.safetensors.index.json", .{model_dir});
    defer allocator.free(idx_path);
    const idx_bytes = try weights_mod.readAllFileLinux(allocator, idx_path);
    defer allocator.free(idx_bytes);
    return try std.json.parseFromSlice(std.json.Value, allocator, idx_bytes, .{});
}

pub fn extractWeightMap(root: std.json.Value) !std.json.ObjectMap {
    const root_obj = switch (root) {
        .object => |o| o,
        else => return error.InvalidModelIndex,
    };
    return switch (root_obj.get("weight_map") orelse return error.InvalidModelIndex) {
        .object => |o| o,
        else => return error.InvalidModelIndex,
    };
}

pub const TensorDtype = enum(u8) {
    bf16,
    u32,
    f32,
    other,

    pub fn fromSafetensors(s: []const u8) TensorDtype {
        if (std.mem.eql(u8, s, "BF16")) return .bf16;
        if (std.mem.eql(u8, s, "U32")) return .u32;
        if (std.mem.eql(u8, s, "F32")) return .f32;
        return .other;
    }
};

pub const TensorEntry = struct {
    va: u64,
    host_ptr: [*]u8,
    nbytes: u64,
    shape: [4]u64 = .{ 0, 0, 0, 0 },
    ndim: u8 = 0,
    dtype: TensorDtype = .other,
};

pub fn loadQuantChecked(
    store: anytype,
    comptime fmt: []const u8,
    args: anytype,
    M: u64,
    K: u64,
    bits: u64,
    expected_gs: u32,
) !QuantLinear {
    var name_buf: [256]u8 = undefined;
    const prefix = try std.fmt.bufPrint(&name_buf, fmt, args);
    const w = try store.requireFmt("{s}.weight", .{prefix});
    const s = try store.requireFmt("{s}.scales", .{prefix});
    const b = try store.requireFmt("{s}.biases", .{prefix});

    if (w.dtype != .u32 or s.dtype != .bf16 or b.dtype != .bf16) return error.InvalidTensorDtype;
    if ((K * bits) % 32 != 0) return error.InvalidTensorSize;
    const exp_w = M * (K * bits / 8);
    if (w.nbytes != exp_w) {
        std.debug.print("qwen4: {s}.weight size {d} != expected {d}\n", .{ prefix, w.nbytes, exp_w });
        return error.InvalidTensorSize;
    }
    if (s.nbytes != b.nbytes or s.nbytes == 0 or (s.nbytes & 1) != 0) return error.InvalidTensorSize;
    const groups_total = s.nbytes / 2;
    if (groups_total % M != 0) return error.InvalidTensorSize;
    const groups_per_row = groups_total / M;
    if (K % groups_per_row != 0) return error.InvalidTensorSize;
    const gs: u32 = @intCast(K / groups_per_row);
    if ((gs != 64 and gs != 128) or (expected_gs != 0 and gs != expected_gs)) return error.UnsupportedGroupSize;

    const w_cols = (K * bits) / 32;
    if (w.ndim != s.ndim or w.ndim != b.ndim) return error.InvalidTensorShape;
    if (w.ndim == 2) {
        if (w.shape[0] != M or s.shape[0] != M or b.shape[0] != M or
            w.shape[1] != w_cols or s.shape[1] != groups_per_row or b.shape[1] != groups_per_row) return error.InvalidTensorShape;
    } else if (w.ndim == 3) {
        const rows_3d = std.math.mul(u64, w.shape[0], w.shape[1]) catch return error.InvalidTensorShape;
        if (rows_3d != M or s.shape[0] != w.shape[0] or s.shape[1] != w.shape[1] or
            b.shape[0] != w.shape[0] or b.shape[1] != w.shape[1] or
            w.shape[2] != w_cols or s.shape[2] != groups_per_row or b.shape[2] != groups_per_row) return error.InvalidTensorShape;
    } else return error.InvalidTensorShape;
    return .{ .w = w.va, .s = s.va, .b = b.va, .group_size = gs };
}

pub fn loadNormChecked(store: anytype, comptime fmt: []const u8, args: anytype, elems: u64) !u64 {
    const t = try store.requireFmt(fmt, args);
    if (t.dtype != .bf16) return error.InvalidTensorDtype;
    if (t.nbytes != elems * 2) return error.InvalidTensorSize;
    if (t.ndim != 1 or t.shape[0] != elems) return error.InvalidTensorShape;
    return t.va;
}

pub fn loadConv1dChecked(store: anytype, comptime fmt: []const u8, args: anytype, channels: u64, kernel: u64) !u64 {
    const t = try store.requireFmt(fmt, args);
    if (t.dtype != .bf16) return error.InvalidTensorDtype;
    if (t.nbytes != channels * kernel * 2) return error.InvalidTensorSize;
    const ok_2d = (t.ndim == 2 and t.shape[0] == channels and t.shape[1] == kernel);
    const ok_3d = (t.ndim == 3 and t.shape[0] == channels and
        ((t.shape[1] == kernel and t.shape[2] == 1) or (t.shape[1] == 1 and t.shape[2] == kernel)));
    if (!ok_2d and !ok_3d) return error.InvalidTensorShape;
    return t.va;
}
