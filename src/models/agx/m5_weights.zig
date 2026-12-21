//! Mistral 5 Nano (`NemoChonk-Nano-95B-A7B`) Apple AGX geometry, UMA weight store,
//! safetensors streaming loader (with on-load Block-32 FP8 quantization), and Cauchy-Schwarz
//! lossless 2-stage LM-head error bound precomputation.

const std = @import("std");
const capabilities = @import("../../hal/capabilities.zig");
const agx_dev = @import("../../hal/apple/agx_device.zig");
const m5_abi = @import("../../kernels/apple/mistral5_abi.zig");
const m5_nv = @import("../mistral5_nv.zig");
const safetensors = @import("../../safetensors.zig");
const weights_mod = @import("../../weights.zig");

pub const DIM: u32 = m5_nv.DIM;
pub const NUM_STREAMS: u32 = m5_nv.NUM_STREAMS;
pub const VOCAB: u32 = m5_nv.VOCAB;
pub const EOS_TOKEN_ID: u32 = m5_nv.EOS_TOKEN_ID;
pub const NORM_EPS: f32 = m5_nv.NORM_EPS;
pub const MAX_FORGET: f32 = m5_nv.MAX_FORGET;

pub const GDP_NH: u32 = m5_nv.GDP_NH;
pub const GDP_DK: u32 = m5_nv.GDP_DK;
pub const GDP_DV: u32 = m5_nv.GDP_DV;
pub const GDP_R: u32 = m5_nv.GDP_R;
pub const GDP_Q_DIM: u32 = m5_nv.GDP_Q_DIM;
pub const GDP_K_DIM: u32 = m5_nv.GDP_K_DIM;
pub const GDP_V_DIM: u32 = m5_nv.GDP_V_DIM;
pub const GDP_O_DIM: u32 = m5_nv.GDP_O_DIM;
pub const GDP_BETA_DIM: u32 = m5_nv.GDP_BETA_DIM;

pub const MQA_NQ: u32 = m5_nv.MQA_NH;
pub const MQA_NKV: u32 = m5_nv.MQA_NKV;
pub const MQA_HD: u32 = m5_nv.MQA_HD;
pub const MQA_Q_DIM: u32 = m5_nv.MQA_Q_DIM;
pub const MQA_KV_DIM: u32 = m5_nv.MQA_KV_DIM;
pub const MQA_SCALE: f32 = 0.0625;

pub const DSA_NH: u32 = m5_nv.DSA_NH;
pub const DSA_HD: u32 = m5_nv.DSA_HD;
pub const DSA_Q_DIM: u32 = m5_nv.DSA_Q_DIM;
pub const DSA_TOPK: u32 = m5_nv.DSA_TOPK;
pub const DSA_EPS: f32 = m5_nv.DSA_NORM_EPS;

pub const DENSE_FFN_INTER: u32 = m5_nv.DENSE_FFN_INTER;
pub const MOE_NUM_EXPERTS: u32 = m5_nv.MOE_NUM_EXPERTS;
pub const MOE_TOP_K: u32 = m5_nv.MOE_TOP_K;
pub const MOE_LATENT: u32 = m5_nv.MOE_LATENT;
pub const MOE_INTER: u32 = m5_nv.MOE_INTER;
pub const MOE_SHARED_INTER: u32 = m5_nv.MOE_SHARED_INTER;
pub const MOE_ROUTED_SCALE: f32 = m5_nv.MOE_ROUTED_SCALE;

pub const MAX_LAYER_ENTRIES: usize = m5_nv.MAX_LAYER_ENTRIES;
pub const MAX_GDP_LAYERS: usize = m5_nv.MAX_GDP_LAYERS;
pub const MAX_MQA_LAYERS: usize = m5_nv.MAX_MQA_LAYERS;
pub const MAX_MOE_LAYERS: usize = m5_nv.MAX_MOE_LAYERS;

pub const MAX_BATCH: u32 = 1024;
pub const MAX_MOE_TILES: u32 = 1024;
pub const GDP_SPLIT_Y: u32 = 4;
pub const DSA_STRIPE: u32 = 48;
pub const MAX_CANDS: u32 = 4096;
pub const MAX_RESCORE: u32 = 16384;
pub const SDPA_SPLITS: u32 = 32;
pub const DSA_TOPK_TMP_SLOT_U32: u32 = 32784;

const EXP_W1_BYTES: u64 = 1_572_864;
const EXP_W1S_BYTES: u64 = 98_304;
const EXP_W2_BYTES: u64 = 1_572_864;
const EXP_W2S_BYTES: u64 = 98_304;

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

pub const MtpWeights = struct {
    norm_e: u64 = 0,
    norm_h: u64 = 0,
    eh_linear: DenseLinear = .{},
    attn_norm: u64 = 0,
    mqa: MqaWeights = .{},
    ffn_norm: u64 = 0,
    moe: MoeWeights = .{},
    final_norm: u64 = 0,
    draft_output_weight: DenseLinear = .{},
    kv_slab: agx_dev.AgxBuffer = .{},
    kv_cache: MqaCachePtrs = .{},
    expert_slab: agx_dev.AgxBuffer = .{},
    logits_buf: agx_dev.AgxBuffer = .{},
    kv_bytes: u64 = 0,
};

pub const LayerWeights = struct {
    desc: m5_nv.LayerDesc,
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

const LoadedDenseTensor = struct {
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

fn sigmoidF32(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}

fn shouldSkipTensor(name: []const u8, load_mtp: bool) bool {
    inline for (.{ "vision_encoder.", "patch_merger.", "pre_mm_projector_norm.", "vision_language_adapter." }) |p| {
        if (std.mem.startsWith(u8, name, p)) return true;
    }
    if (!load_mtp and (std.mem.startsWith(u8, name, "mtp_layers.") or std.mem.startsWith(u8, name, "mtp_linear.") or std.mem.startsWith(u8, name, "mtp_norm"))) return true;
    return std.mem.indexOf(u8, name, ".qscale_weight") != null;
}

fn isHostScalarTensor(name: []const u8) bool {
    inline for (.{ ".read_logit", ".write_logit", ".retention_logit", ".decay.A_log", ".decay.dt_bias" }) |sfx| {
        if (std.mem.endsWith(u8, name, sfx)) return true;
    }
    return false;
}

fn shouldQuantizeFp8(name: []const u8) bool {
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

pub const AgxM5Weights = struct {
    allocator: std.mem.Allocator,
    dev: *agx_dev.AgxDevice,
    dense_writeback: bool = false,
    dense_slabs: std.ArrayListUnmanaged(agx_dev.AgxBuffer) = .empty,
    slab_used: std.ArrayListUnmanaged(u64) = .empty,
    expert_slabs: [MAX_MOE_LAYERS]agx_dev.AgxBuffer = .{agx_dev.AgxBuffer{}} ** MAX_MOE_LAYERS,
    num_moe: usize = 0,
    dense_bytes: u64 = 0,
    expert_bytes: u64 = 0,
    ue8m0_zero_count: u64 = 0,
    ue8m0_ff_count: u64 = 0,

    pub const DENSE_SLAB_SIZE: u64 = 256 * 1024 * 1024;

    fn allocDenseSlice(self: *AgxM5Weights, byte_len: u64) !struct { va: u64, dst: []u8 } {
        const aligned = std.mem.alignForward(u64, byte_len, 256);
        if (aligned >= DENSE_SLAB_SIZE) {
            try self.dense_slabs.ensureUnusedCapacity(self.allocator, 1);
            try self.slab_used.ensureUnusedCapacity(self.allocator, 1);
            const bo = try self.dev.allocBuffer(aligned, false, false, false);
            self.dense_slabs.appendAssumeCapacity(bo);
            self.slab_used.appendAssumeCapacity(DENSE_SLAB_SIZE);
            self.dense_bytes += bo.size;
            return .{ .va = bo.gpu_va, .dst = bo.hostSlice().?[0..@intCast(byte_len)] };
        }
        var chosen: ?usize = null;
        for (self.slab_used.items, 0..) |used, idx| {
            if (used + aligned <= DENSE_SLAB_SIZE) {
                chosen = idx;
                break;
            }
        }
        if (chosen == null) {
            try self.dense_slabs.ensureUnusedCapacity(self.allocator, 1);
            try self.slab_used.ensureUnusedCapacity(self.allocator, 1);
            const bo = try self.dev.allocBuffer(DENSE_SLAB_SIZE, false, false, self.dense_writeback);
            chosen = self.dense_slabs.items.len;
            self.dense_slabs.appendAssumeCapacity(bo);
            self.slab_used.appendAssumeCapacity(0);
            self.dense_bytes += bo.size;
        }
        const idx = chosen.?;
        const bo = &self.dense_slabs.items[idx];
        const off = self.slab_used.items[idx];
        self.slab_used.items[idx] = off + aligned;
        return .{ .va = bo.gpu_va + off, .dst = bo.hostSlice().?[@intCast(off)..@intCast(off + byte_len)] };
    }

    pub fn deinit(self: *AgxM5Weights) void {
        for (0..self.num_moe) |i| self.dev.freeBuffer(&self.expert_slabs[i]);
        for (self.dense_slabs.items) |*s| self.dev.freeBuffer(s);
        self.dense_slabs.deinit(self.allocator);
        self.slab_used.deinit(self.allocator);
        self.num_moe = 0;
    }

    pub fn totalBytes(self: *const AgxM5Weights) u64 {
        return self.dense_bytes + self.expert_bytes;
    }
};

fn readHostBf16Vec(comptime N: usize, host_map: *const std.StringHashMap([]u8), name: []const u8) ![N]f32 {
    const raw = host_map.get(name) orelse return error.MissingTensor;
    if (raw.len != N * 2) return error.UnexpectedScalarTensor;
    var out: [N]f32 = undefined;
    for (0..N) |i| out[i] = weights_mod.bf16ToF32(std.mem.readInt(u16, raw[i * 2 ..][0..2], .little));
    return out;
}

fn readReadCoeff(host_map: *const std.StringHashMap([]u8), comptime fmt: []const u8, args: anytype) !WideReadCoeff {
    var buf: [256]u8 = undefined;
    const v = try readHostBf16Vec(3, host_map, try std.fmt.bufPrint(&buf, fmt, args));
    return .{ .r = .{ sigmoidF32(v[0]), sigmoidF32(v[1]), sigmoidF32(v[2]) } };
}

fn readWriteCoeff(host_map: *const std.StringHashMap([]u8), comptime prefix_fmt: []const u8, args: anytype) !WideWriteCoeff {
    var pbuf: [200]u8 = undefined;
    const pref = try std.fmt.bufPrint(&pbuf, prefix_fmt, args);
    var wbuf: [256]u8 = undefined;
    var rbuf: [256]u8 = undefined;
    const wv = try readHostBf16Vec(3, host_map, try std.fmt.bufPrint(&wbuf, "{s}.writer.write_logit", .{pref}));
    const rv = try readHostBf16Vec(3, host_map, try std.fmt.bufPrint(&rbuf, "{s}.writer.discount.retention_logit", .{pref}));
    return .{
        .w = .{ 2.0 * sigmoidF32(wv[0]), 2.0 * sigmoidF32(wv[1]), 2.0 * sigmoidF32(wv[2]) },
        .ret = .{ 1.0 - MAX_FORGET * sigmoidF32(-rv[0]), 1.0 - MAX_FORGET * sigmoidF32(-rv[1]), 1.0 - MAX_FORGET * sigmoidF32(-rv[2]) },
    };
}

fn reqDense(map: *const std.StringHashMap(LoadedDenseTensor), comptime fmt: []const u8, args: anytype) !LoadedDenseTensor {
    var buf: [256]u8 = undefined;
    const name = try std.fmt.bufPrint(&buf, fmt, args);
    return map.get(name) orelse {
        std.debug.print("Mistral5Agx: missing tensor {s}\n", .{name});
        return error.MissingTensor;
    };
}

fn toLin(t: LoadedDenseTensor) DenseLinear {
    return .{ .addr = t.addr, .scale_addr = t.scale_addr, .w_host = t.w_host, .s_host = t.s_host };
}

fn toLinChecked(t: LoadedDenseTensor, out_dim: u64, in_dim: u64) !DenseLinear {
    const elems = out_dim * in_dim;
    if (!t.is_bf16 or t.is_f32 or t.ndim != 2 or t.shape[0] != out_dim or t.shape[1] != in_dim) return error.InvalidTensorDtypeOrSize;
    if (t.bytes != (if (t.scale_addr != 0) elems else elems * 2)) return error.InvalidTensorDtypeOrSize;
    return toLin(t);
}

fn reqBf16Addr(t: LoadedDenseTensor, elems: u64) !u64 {
    if (!t.is_bf16 or t.is_f32 or t.scale_addr != 0 or t.bytes != elems * 2 or t.ndim != 1 or t.shape[0] != elems) return error.InvalidTensorDtypeOrSize;
    return t.addr;
}

fn reqBf16ConvAddr(t: LoadedDenseTensor, rows: u64, kernel: u64) !u64 {
    if (!t.is_bf16 or t.is_f32 or t.scale_addr != 0 or t.bytes != rows * kernel * 2) return error.InvalidTensorDtypeOrSize;
    const ok_2d = (t.ndim == 2 and t.shape[0] == rows and t.shape[1] == kernel);
    const ok_3d = (t.ndim == 3 and t.shape[0] == rows and ((t.shape[1] == kernel and t.shape[2] == 1) or (t.shape[1] == 1 and t.shape[2] == kernel)));
    if (!ok_2d and !ok_3d) return error.InvalidTensorDtypeOrSize;
    return t.addr;
}

fn bindMqaWeights(map: *const std.StringHashMap(LoadedDenseTensor), comptime pref: []const u8, args: anytype) !MqaWeights {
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

fn bindMoeWeights(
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

pub const LoadedModel = struct {
    wstore: AgxM5Weights,
    layers: [MAX_LAYER_ENTRIES]LayerWeights,
    gdp_caches: [4][MAX_GDP_LAYERS]GdpCachePtrs,
    mqa_caches: [MAX_MQA_LAYERS]MqaCachePtrs,
    mtp: ?MtpWeights,
    tok_embeddings: u64,
    output_norm: u64,
    output_weight: DenseLinear,
    lm_fp8_weight: DenseLinear,
    lm_err_coeff_va: u64,
    readout_read: WideReadCoeff,
    n_dense: usize,
    total_moe_slabs: usize,
    ane_host_ptrs_ok: bool,
};

fn hasFp8Host(lin: DenseLinear) bool {
    return lin.w_host != null and lin.s_host != null;
}

pub fn loadAllWeights(
    allocator: std.mem.Allocator,
    dev: *agx_dev.AgxDevice,
    model_dir: []const u8,
    wmap: std.json.ObjectMap,
    descs: *const [MAX_LAYER_ENTRIES]m5_nv.LayerDesc,
    moe_st_ids: *const [MAX_MOE_LAYERS]u32,
    counts: anytype,
    max_ctx: u32,
    fp8_dense: bool,
    load_mtp: bool,
    want_ane: bool,
    gdp_param_buf: *agx_dev.AgxBuffer,
    gdp_state_banks: *const [4]agx_dev.AgxBuffer,
    gdp_conv_banks: *const [4]agx_dev.AgxBuffer,
    mqa_kv_slab: *const agx_dev.AgxBuffer,
) !LoadedModel {
    const num_banks: usize = if (load_mtp) 4 else 1;
    const gdp_state_per_layer: u64 = @as(u64, GDP_NH) * GDP_DV * GDP_DK * 4;
    const gdp_conv_per_layer: u64 = @as(u64, GDP_Q_DIM + GDP_K_DIM + GDP_V_DIM) * 3 * 4;
    const mqa_k_bytes: u64 = @as(u64, max_ctx) * MQA_KV_DIM * 2;
    const mqa_kidx_bytes: u64 = @as(u64, max_ctx) * DSA_HD * 2;
    const mqa_per_layer: u64 = mqa_k_bytes * 2 + mqa_kidx_bytes;

    var wstore = AgxM5Weights{
        .allocator = allocator,
        .dev = dev,
        .dense_writeback = want_ane,
        .num_moe = counts.num_moe,
    };
    errdefer wstore.deinit();

    const layer_exp_bytes: u64 = @as(u64, MOE_NUM_EXPERTS) * m5_abi.EXP_TOTAL_BYTES;
    for (0..counts.num_moe) |mi| {
        wstore.expert_slabs[mi] = try dev.allocBuffer(layer_exp_bytes, false, false, false);
        wstore.expert_bytes += wstore.expert_slabs[mi].size;
    }

    var mtp_expert_slab: agx_dev.AgxBuffer = .{};
    var mtp_kv_slab: agx_dev.AgxBuffer = .{};
    var mtp_logits_buf: agx_dev.AgxBuffer = .{};
    errdefer {
        if (mtp_expert_slab.size > 0) dev.freeBuffer(&mtp_expert_slab);
        if (mtp_kv_slab.size > 0) dev.freeBuffer(&mtp_kv_slab);
        if (mtp_logits_buf.size > 0) dev.freeBuffer(&mtp_logits_buf);
    }
    if (load_mtp) {
        mtp_expert_slab = try dev.allocBuffer(layer_exp_bytes, false, false, false);
        mtp_kv_slab = try dev.allocBuffer(mqa_per_layer, false, true, true);
        mtp_logits_buf = try dev.allocBuffer(@as(u64, VOCAB) * 4, false, true, false);
    }

    var st_to_moe: [80]i8 = [_]i8{-1} ** 80;
    for (moe_st_ids[0..counts.num_moe], 0..) |st_id, mi| {
        if (st_id < st_to_moe.len) st_to_moe[st_id] = @intCast(mi);
    }

    var dense_map = std.StringHashMap(LoadedDenseTensor).init(allocator);
    defer dense_map.deinit();
    var host_map = std.StringHashMap([]u8).init(allocator);
    defer {
        var hit = host_map.valueIterator();
        while (hit.next()) |v| allocator.free(v.*);
        host_map.deinit();
    }
    var owned_keys: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (owned_keys.items) |k| allocator.free(k);
        owned_keys.deinit(allocator);
    }

    var seen_shards = std.StringHashMap(void).init(allocator);
    defer seen_shards.deinit();
    var shard_names: std.ArrayListUnmanaged([]const u8) = .empty;
    defer shard_names.deinit(allocator);
    var wit = wmap.iterator();
    while (wit.next()) |e| {
        const sname = switch (e.value_ptr.*) {
            .string => |s| s,
            else => return error.InvalidModelIndex,
        };
        if (!seen_shards.contains(sname)) {
            try seen_shards.put(sname, {});
            try shard_names.append(allocator, sname);
        }
    }
    std.mem.sort([]const u8, shard_names.items, {}, struct {
        fn lt(_: void, a: []const u8, b: []const u8) bool {
            return std.mem.order(u8, a, b) == .lt;
        }
    }.lt);

    const total_moe_slabs: usize = counts.num_moe + @as(usize, @intFromBool(load_mtp));
    const part_masks = try allocator.alloc(u8, total_moe_slabs * MOE_NUM_EXPERTS);
    defer allocator.free(part_masks);
    @memset(part_masks, 0);
    var loaded_exp_parts: usize = 0;
    var n_dense: usize = 0;

    var fp8_w_tmp: []u8 = &.{};
    defer if (fp8_w_tmp.len > 0) allocator.free(fp8_w_tmp);
    var fp8_s_tmp: []u8 = &.{};
    defer if (fp8_s_tmp.len > 0) allocator.free(fp8_s_tmp);

    for (shard_names.items) |sname| {
        const full = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ model_dir, sname });
        defer allocator.free(full);
        var sf = try safetensors.SafetensorsFile.open(allocator, full);
        defer sf.deinit();

        for (sf.tensors) |t| {
            defer sf.releaseTensorPages(t);
            if (shouldSkipTensor(t.name, load_mtp)) continue;

            if (std.mem.indexOf(u8, t.name, ".experts.") != null) {
                var moe_l: usize = 0;
                var is_mtp_exp = false;
                var rest: []const u8 = "";
                if (std.mem.startsWith(u8, t.name, "layers.")) {
                    const after_l = t.name["layers.".len..];
                    const dot1 = std.mem.indexOfScalar(u8, after_l, '.') orelse continue;
                    const st_l = std.fmt.parseInt(u32, after_l[0..dot1], 10) catch continue;
                    if (st_l >= st_to_moe.len or st_to_moe[st_l] < 0) continue;
                    moe_l = @intCast(st_to_moe[st_l]);
                    rest = after_l[dot1 + 1 ..];
                } else if (load_mtp and std.mem.startsWith(u8, t.name, "mtp_layers.0.")) {
                    moe_l = counts.num_moe;
                    is_mtp_exp = true;
                    rest = t.name["mtp_layers.0.".len..];
                } else continue;
                if (!std.mem.startsWith(u8, rest, "experts.")) continue;
                const after_e = rest["experts.".len..];
                const dot2 = std.mem.indexOfScalar(u8, after_e, '.') orelse continue;
                const eid = std.fmt.parseInt(usize, after_e[0..dot2], 10) catch continue;
                if (eid >= MOE_NUM_EXPERTS) continue;
                const leaf = after_e[dot2 + 1 ..];

                const PartSpec = struct { off: u64, len: u64, bit: u8, is_scale: bool };
                const ps: PartSpec = if (std.mem.eql(u8, leaf, "w1.weight"))
                    .{ .off = m5_abi.EXP_OFF_W1, .len = EXP_W1_BYTES, .bit = 1, .is_scale = false }
                else if (std.mem.eql(u8, leaf, "w1.weight_scale"))
                    .{ .off = m5_abi.EXP_OFF_W1S, .len = EXP_W1S_BYTES, .bit = 2, .is_scale = true }
                else if (std.mem.eql(u8, leaf, "w2.weight"))
                    .{ .off = m5_abi.EXP_OFF_W2, .len = EXP_W2_BYTES, .bit = 4, .is_scale = false }
                else if (std.mem.eql(u8, leaf, "w2.weight_scale"))
                    .{ .off = m5_abi.EXP_OFF_W2S, .len = EXP_W2S_BYTES, .bit = 8, .is_scale = true }
                else
                    continue;

                const mask_idx = moe_l * MOE_NUM_EXPERTS + eid;
                if ((part_masks[mask_idx] & ps.bit) != 0) return error.DuplicateExpertTensor;
                part_masks[mask_idx] |= ps.bit;

                const src = sf.tensorBytes(t);
                if (src.len != ps.len) return error.InvalidExpertTensorSize;
                if (ps.is_scale) {
                    for (src) |b| {
                        if (b == 0) wstore.ue8m0_zero_count += 1;
                        if (b == 255) wstore.ue8m0_ff_count += 1;
                    }
                }
                const dst_base = if (is_mtp_exp) mtp_expert_slab.hostSlice().? else wstore.expert_slabs[moe_l].hostSlice().?;
                const dst_off: usize = @intCast(@as(u64, eid) * m5_abi.EXP_TOTAL_BYTES + ps.off);
                @memcpy(dst_base[dst_off .. dst_off + src.len], src);
                loaded_exp_parts += 1;
                continue;
            }

            const src = sf.tensorBytes(t);
            const key_copy = try allocator.dupe(u8, t.name);
            try owned_keys.append(allocator, key_copy);

            if (isHostScalarTensor(t.name)) {
                try host_map.put(key_copy, try allocator.dupe(u8, src));
                continue;
            }

            var t_shape: [4]u64 = .{ 0, 0, 0, 0 };
            const t_ndim: u8 = @intCast(@min(t.shape.len, 4));
            for (0..t_ndim) |di| t_shape[di] = t.shape[di];
            const t_is_bf16 = std.mem.eql(u8, t.dtype, "BF16");

            if (fp8_dense and shouldQuantizeFp8(t.name) and t_is_bf16 and (src.len & 63) == 0) {
                const n_elems = src.len >> 1;
                const n_blocks = n_elems >> 5;
                if (fp8_w_tmp.len < n_elems) {
                    const nb = try allocator.alloc(u8, n_elems);
                    if (fp8_w_tmp.len > 0) allocator.free(fp8_w_tmp);
                    fp8_w_tmp = nb;
                }
                if (fp8_s_tmp.len < n_blocks) {
                    const nb = try allocator.alloc(u8, n_blocks);
                    if (fp8_s_tmp.len > 0) allocator.free(fp8_s_tmp);
                    fp8_s_tmp = nb;
                }
                try weights_mod.quantizeBf16ToFp8Block32(src, fp8_w_tmp[0..n_elems], fp8_s_tmp[0..n_blocks]);
                const w_slot = try wstore.allocDenseSlice(n_elems);
                @memcpy(w_slot.dst, fp8_w_tmp[0..n_elems]);
                const s_slot = try wstore.allocDenseSlice(n_blocks);
                @memcpy(s_slot.dst, fp8_s_tmp[0..n_blocks]);
                try dense_map.put(key_copy, .{
                    .addr = w_slot.va,
                    .scale_addr = s_slot.va,
                    .w_host = if (want_ane) w_slot.dst.ptr else null,
                    .s_host = if (want_ane) s_slot.dst.ptr else null,
                    .bytes = n_elems,
                    .is_bf16 = true,
                    .ndim = t_ndim,
                    .shape = t_shape,
                });
            } else {
                const slot = try wstore.allocDenseSlice(src.len);
                @memcpy(slot.dst, src);
                try dense_map.put(key_copy, .{
                    .addr = slot.va,
                    .w_host = if (want_ane and src.len < AgxM5Weights.DENSE_SLAB_SIZE) slot.dst.ptr else null,
                    .bytes = src.len,
                    .is_f32 = std.mem.eql(u8, t.dtype, "F32"),
                    .is_bf16 = t_is_bf16,
                    .ndim = t_ndim,
                    .shape = t_shape,
                });
                if (load_mtp and std.mem.eql(u8, t.name, "output.weight") and t_is_bf16 and (src.len & 63) == 0) {
                    const n_elems = src.len >> 1;
                    const n_blocks = n_elems >> 5;
                    const dw_tmp = try allocator.alloc(u8, n_elems);
                    defer allocator.free(dw_tmp);
                    const ds_tmp = try allocator.alloc(u8, n_blocks);
                    defer allocator.free(ds_tmp);
                    try weights_mod.quantizeBf16ToFp8Block32(src, dw_tmp, ds_tmp);
                    const dw_slot = try wstore.allocDenseSlice(n_elems);
                    @memcpy(dw_slot.dst, dw_tmp);
                    const ds_slot = try wstore.allocDenseSlice(n_blocks);
                    @memcpy(ds_slot.dst, ds_tmp);
                    const dk = try allocator.dupe(u8, "output.weight.mtp_fp8");
                    try owned_keys.append(allocator, dk);
                    try dense_map.put(dk, .{ .addr = dw_slot.va, .scale_addr = ds_slot.va, .bytes = n_elems, .is_bf16 = true, .ndim = t_ndim, .shape = t_shape });

                    if (src.len != @as(usize, VOCAB) * DIM * 2) return error.InvalidOutputWeightShape;
                    const err_slot = try wstore.allocDenseSlice(@as(usize, VOCAB) * 4);
                    const err_f32: [*]f32 = @ptrCast(@alignCast(err_slot.dst.ptr));
                    try computeLmErrCoeffs(src, dw_tmp, ds_tmp, err_f32[0..VOCAB]);
                    const ek = try allocator.dupe(u8, "output.weight.err_coeff");
                    try owned_keys.append(allocator, ek);
                    try dense_map.put(ek, .{ .addr = err_slot.va, .bytes = @as(usize, VOCAB) * 4, .is_f32 = true });
                }
            }
            n_dense += 1;
        }
    }

    if (loaded_exp_parts != total_moe_slabs * MOE_NUM_EXPERTS * 4) {
        std.debug.print("Mistral5Agx: loaded {d}/{d} MXFP4 expert parts\n", .{ loaded_exp_parts, total_moe_slabs * MOE_NUM_EXPERTS * 4 });
        return error.IncompleteMxfp4Experts;
    }

    var layers: [MAX_LAYER_ENTRIES]LayerWeights = undefined;
    var gdp_caches: [4][MAX_GDP_LAYERS]GdpCachePtrs = .{.{GdpCachePtrs{}} ** MAX_GDP_LAYERS} ** 4;
    var mqa_caches: [MAX_MQA_LAYERS]MqaCachePtrs = undefined;
    const gdp_param_f32: [*]f32 = @ptrCast(@alignCast(gdp_param_buf.hostSlice().?.ptr));

    for (0..counts.num_layers) |li| {
        const d = descs[li];
        const st = d.st_layer;
        var lw: LayerWeights = .{ .desc = d };

        if (d.kind == .gdp_only or d.kind == .gdp_moe) {
            const gi: usize = @intCast(d.gdp_idx);
            lw.attn_norm = try reqBf16Addr(try reqDense(&dense_map, "layers.{d}.attention_norm.weight", .{st}), DIM);
            lw.attn_read = try readReadCoeff(&host_map, "layers.{d}.attention_connection.reader.read_logit", .{st});
            lw.attn_write = try readWriteCoeff(&host_map, "layers.{d}.attention_connection", .{st});
            lw.gdp = .{
                .wq = try toLinChecked(try reqDense(&dense_map, "layers.{d}.attention.wq.weight", .{st}), GDP_Q_DIM, DIM),
                .wk = try toLinChecked(try reqDense(&dense_map, "layers.{d}.attention.wk.weight", .{st}), GDP_K_DIM, DIM),
                .wv = try toLinChecked(try reqDense(&dense_map, "layers.{d}.attention.wv.weight", .{st}), GDP_V_DIM, DIM),
                .wo = try toLinChecked(try reqDense(&dense_map, "layers.{d}.attention.wo.weight", .{st}), DIM, GDP_O_DIM),
                .wo_gate = try toLinChecked(try reqDense(&dense_map, "layers.{d}.attention.wo_gate.weight", .{st}), GDP_O_DIM, DIM),
                .w_beta = try toLinChecked(try reqDense(&dense_map, "layers.{d}.attention.w_beta.weight", .{st}), GDP_NH * 3, DIM),
                .w_decay = try toLinChecked(try reqDense(&dense_map, "layers.{d}.attention.w_decay.weight", .{st}), GDP_NH, DIM),
                .q_conv1d = try reqBf16ConvAddr(try reqDense(&dense_map, "layers.{d}.attention.q_conv1d.weight", .{st}), GDP_Q_DIM, 4),
                .k_conv1d = try reqBf16ConvAddr(try reqDense(&dense_map, "layers.{d}.attention.k_conv1d.weight", .{st}), GDP_K_DIM, 4),
                .v_conv1d = try reqBf16ConvAddr(try reqDense(&dense_map, "layers.{d}.attention.v_conv1d.weight", .{st}), GDP_V_DIM, 4),
                .o_norm = try reqBf16Addr(try reqDense(&dense_map, "layers.{d}.attention.o_norm.weight", .{st}), GDP_O_DIM),
            };
            var abuf: [128]u8 = undefined;
            var bbuf: [128]u8 = undefined;
            const a_log = try readHostBf16Vec(24, &host_map, try std.fmt.bufPrint(&abuf, "layers.{d}.attention.decay.A_log", .{st}));
            const dt_b = try readHostBf16Vec(24, &host_map, try std.fmt.bufPrint(&bbuf, "layers.{d}.attention.decay.dt_bias", .{st}));
            const base_f = gi * 48;
            for (0..24) |h| {
                gdp_param_f32[base_f + h] = -@exp(a_log[h]);
                gdp_param_f32[base_f + 24 + h] = dt_b[h];
            }
            lw.gdp.neg_exp_a_va = gdp_param_buf.gpu_va + @as(u64, base_f) * 4;
            lw.gdp.dt_bias_va = gdp_param_buf.gpu_va + @as(u64, base_f + 24) * 4;

            for (0..num_banks) |bi| {
                const conv_base = gdp_conv_banks[bi].gpu_va + @as(u64, gi) * gdp_conv_per_layer;
                gdp_caches[bi][gi] = .{
                    .state_va = gdp_state_banks[bi].gpu_va + @as(u64, gi) * gdp_state_per_layer,
                    .q_conv_va = conv_base,
                    .k_conv_va = conv_base + @as(u64, GDP_Q_DIM) * 3 * 4,
                    .v_conv_va = conv_base + @as(u64, GDP_Q_DIM + GDP_K_DIM) * 3 * 4,
                };
            }
        } else if (d.kind == .mqa_moe) {
            const ai: usize = @intCast(d.mqa_idx);
            lw.attn_norm = try reqBf16Addr(try reqDense(&dense_map, "layers.{d}.attention_norm.weight", .{st}), DIM);
            lw.attn_read = try readReadCoeff(&host_map, "layers.{d}.attention_connection.reader.read_logit", .{st});
            lw.attn_write = try readWriteCoeff(&host_map, "layers.{d}.attention_connection", .{st});
            lw.mqa = try bindMqaWeights(&dense_map, "layers.{d}", .{st});
            const layer_off = @as(u64, ai) * mqa_per_layer;
            const kv_base = mqa_kv_slab.gpu_va + layer_off;
            mqa_caches[ai] = .{
                .k_va = kv_base,
                .v_va = kv_base + mqa_k_bytes,
                .k_idx_va = kv_base + mqa_k_bytes * 2,
                .k_off = layer_off,
                .v_off = layer_off + mqa_k_bytes,
                .k_idx_off = layer_off + mqa_k_bytes * 2,
            };
        }

        if (d.kind == .dense_ffn_only) {
            lw.ffn_norm = try reqBf16Addr(try reqDense(&dense_map, "layers.{d}.ffn_norm.weight", .{st}), DIM);
            lw.ffn_read = try readReadCoeff(&host_map, "layers.{d}.ffn_connection.reader.read_logit", .{st});
            lw.ffn_write = try readWriteCoeff(&host_map, "layers.{d}.ffn_connection", .{st});
            lw.dense_ffn = .{
                .w1 = try toLinChecked(try reqDense(&dense_map, "layers.{d}.ffn.ffn.w1.weight", .{st}), DENSE_FFN_INTER, DIM),
                .w2 = try toLinChecked(try reqDense(&dense_map, "layers.{d}.ffn.ffn.w2.weight", .{st}), DIM, DENSE_FFN_INTER),
            };
        } else if (d.kind == .gdp_moe or d.kind == .mqa_moe) {
            const mi: usize = @intCast(d.moe_idx);
            const fn_t = try reqDense(&dense_map, "layers.{d}.ffn_norm.weight", .{st});
            lw.ffn_norm = try reqBf16Addr(fn_t, DIM);
            if (fn_t.w_host) |p| lw.ffn_norm_host = @ptrCast(@alignCast(p));
            lw.ffn_read = try readReadCoeff(&host_map, "layers.{d}.ffn_connection.reader.read_logit", .{st});
            lw.ffn_write = try readWriteCoeff(&host_map, "layers.{d}.ffn_connection", .{st});
            const sc_read = try readReadCoeff(&host_map, "layers.{d}.shortcut_moe_reader.read_logit", .{st});
            lw.moe = try bindMoeWeights(&dense_map, "layers.{d}", .{st}, wstore.expert_slabs[mi].gpu_va, sc_read);
        }
        layers[li] = lw;
    }

    const tok_emb_t = try reqDense(&dense_map, "tok_embeddings.weight", .{});
    if (tok_emb_t.scale_addr != 0) return error.InvalidTensorDtypeOrSize;
    _ = try toLinChecked(tok_emb_t, VOCAB, DIM);
    const output_norm = try reqBf16Addr(try reqDense(&dense_map, "norm.weight", .{}), DIM);
    const out_w_t = try reqDense(&dense_map, "output.weight", .{});
    if (out_w_t.scale_addr != 0) return error.InvalidTensorDtypeOrSize;
    _ = try toLinChecked(out_w_t, VOCAB, DIM);
    const readout_read = try readReadCoeff(&host_map, "wide_residual_readout.read_logit", .{});

    var mtp_opt: ?MtpWeights = null;
    if (load_mtp) {
        const kv_base = mtp_kv_slab.gpu_va;
        mtp_opt = .{
            .norm_e = try reqBf16Addr(try reqDense(&dense_map, "mtp_norm_e.weight", .{}), DIM),
            .norm_h = try reqBf16Addr(try reqDense(&dense_map, "mtp_norm_h.weight", .{}), DIM),
            .eh_linear = try toLinChecked(try reqDense(&dense_map, "mtp_linear.weight", .{}), DIM, DIM * 2),
            .attn_norm = try reqBf16Addr(try reqDense(&dense_map, "mtp_layers.0.attention_norm.weight", .{}), DIM),
            .mqa = try bindMqaWeights(&dense_map, "mtp_layers.0", .{}),
            .ffn_norm = try reqBf16Addr(try reqDense(&dense_map, "mtp_layers.0.ffn_norm.weight", .{}), DIM),
            .moe = try bindMoeWeights(&dense_map, "mtp_layers.0", .{}, mtp_expert_slab.gpu_va, .{}),
            .final_norm = try reqBf16Addr(try reqDense(&dense_map, "mtp_norm.weight", .{}), DIM),
            .draft_output_weight = if (dense_map.get("output.weight.mtp_fp8")) |dt| try toLinChecked(dt, VOCAB, DIM) else try toLinChecked(out_w_t, VOCAB, DIM),
            .kv_slab = mtp_kv_slab,
            .kv_cache = .{ .k_va = kv_base, .v_va = kv_base + mqa_k_bytes, .k_idx_va = kv_base + mqa_k_bytes * 2, .k_off = 0, .v_off = mqa_k_bytes, .k_idx_off = mqa_k_bytes * 2 },
            .expert_slab = mtp_expert_slab,
            .logits_buf = mtp_logits_buf,
            .kv_bytes = mqa_per_layer,
        };
    }

    var host_ptrs_ok = true;
    if (want_ane) {
        for (0..counts.num_layers) |li| {
            const lw = &layers[li];
            const ok = switch (lw.desc.kind) {
                .gdp_only => hasFp8Host(lw.gdp.wq) and hasFp8Host(lw.gdp.wk) and hasFp8Host(lw.gdp.wv) and hasFp8Host(lw.gdp.wo_gate),
                .gdp_moe => hasFp8Host(lw.gdp.wq) and hasFp8Host(lw.gdp.wk) and hasFp8Host(lw.gdp.wv) and hasFp8Host(lw.gdp.wo_gate) and hasFp8Host(lw.gdp.wo) and lw.ffn_norm_host != null and hasFp8Host(lw.moe.sh_w1) and hasFp8Host(lw.moe.sh_w2),
                .mqa_moe => hasFp8Host(lw.mqa.wq) and hasFp8Host(lw.mqa.wo) and lw.ffn_norm_host != null and hasFp8Host(lw.moe.sh_w1) and hasFp8Host(lw.moe.sh_w2),
                .dense_ffn_only => true,
            };
            if (!ok) {
                host_ptrs_ok = false;
                break;
            }
        }
    }

    capabilities.cpuStoreFence();
    return .{
        .wstore = wstore,
        .layers = layers,
        .gdp_caches = gdp_caches,
        .mqa_caches = mqa_caches,
        .mtp = mtp_opt,
        .tok_embeddings = tok_emb_t.addr,
        .output_norm = output_norm,
        .output_weight = toLin(out_w_t),
        .lm_fp8_weight = if (dense_map.get("output.weight.mtp_fp8")) |dt| toLin(dt) else .{},
        .lm_err_coeff_va = if (dense_map.get("output.weight.err_coeff")) |et| et.addr else 0,
        .readout_read = readout_read,
        .n_dense = n_dense,
        .total_moe_slabs = total_moe_slabs,
        .ane_host_ptrs_ok = host_ptrs_ok,
    };
}

fn fp8E4m3ToF32Gpu(b: u8) f32 {
    const sign: u32 = (@as(u32, b) & 0x80) << 24;
    const exp_v: u32 = (@as(u32, b) >> 3) & 0xf;
    const mant: u32 = @as(u32, b) & 7;
    if (exp_v != 0) return @bitCast(sign | ((exp_v + 120) << 23) | (mant << 20));
    const mag_bits: u32 = @bitCast(@as(f32, @floatFromInt(mant)) * 0.001953125);
    return @bitCast(sign | mag_bits);
}

fn ue8m0ToF32Gpu(s: u8) f32 {
    return @bitCast(if (s == 0) @as(u32, 0x0040_0000) else if (s < 255) (@as(u32, s) << 23) else @as(u32, 0));
}

fn nextUpPositiveF32(v: f32) f32 {
    if (!std.math.isFinite(v) or v <= 0.0) return v;
    return @bitCast(@as(u32, @bitCast(v)) + 1);
}

/// Strictly upward-rounded per-row Cauchy-Schwarz error bounds for lossless 2-stage LM head.
pub fn computeLmErrCoeffs(bf16_bytes: []const u8, fp8_bytes: []const u8, scale_bytes: []const u8, err_out: []f32) !void {
    const n_rows = err_out.len;
    if (n_rows == 0) return;
    if (fp8_bytes.len == 0 or (fp8_bytes.len % n_rows) != 0) return error.InvalidLmErrShape;
    const k_dim = fp8_bytes.len / n_rows;
    if (k_dim == 0 or (k_dim & 31) != 0) return error.InvalidLmErrShape;
    const n_blk = k_dim >> 5;
    if (bf16_bytes.len != n_rows * k_dim * 2 or scale_bytes.len != n_rows * n_blk) return error.InvalidLmErrShape;

    for (0..n_rows) |r| {
        const w_row = r * k_dim;
        const s_row = r * n_blk;
        var wn2: f64 = 0.0;
        var whn2: f64 = 0.0;
        var dn2: f64 = 0.0;
        for (0..n_blk) |blk| {
            const sc: f64 = @floatCast(ue8m0ToF32Gpu(scale_bytes[s_row + blk]));
            const base = w_row + blk * 32;
            for (0..32) |i| {
                const idx = base + i;
                const w: f64 = @floatCast(weights_mod.bf16ToF32(std.mem.readInt(u16, bf16_bytes[idx * 2 ..][0..2], .little)));
                const wh: f64 = @as(f64, @floatCast(fp8E4m3ToF32Gpu(fp8_bytes[idx]))) * sc;
                const d = w - wh;
                wn2 += w * w;
                whn2 += wh * wh;
                dn2 += d * d;
            }
        }
        const bound_f64 = (@sqrt(dn2) + 2e-5 * (@sqrt(wn2) + @sqrt(whn2))) * 1.0001;
        err_out[r] = nextUpPositiveF32(@as(f32, @floatCast(bound_f64)));
    }
}
