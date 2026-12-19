//! Bare-metal Mistral 5 Nano (`NemoChonk-Nano-95B-A7B`) inference engine over `hal.Device` + `NvReplayGraph`.
//!
//! Zero Vulkan, zero libcuda.so/libcudart.so, zero libc.
//! Executes the full 72-sublayer (44 checkpoint layer entries) Mistral 5 hybrid architecture on 1x RTX 5090:
//!   - Block-32 OCP FP8 E4M3FN + UE8M0 dense hidden weights (~3.5 GiB VRAM saved -> +1,100 hot experts!)
//!     with exact BF16 LM head (`output.weight`) & exact FP32 logits (`unemb_logits_in_fp32=true`)
//!   - 3-stream Wide Residual (`num_residuals=3`, `max_forget=0.1`, pre-folded sigmoid weights)
//!   - 32 × Gated DeltaProduct (`GDP`, `H=24`, `dk=128`, `dv=64`, `R=3` Householder updates/tok)
//!   - 8 × Sparse MQA (`16` Q heads, `1` KV head, `hd=256`, `NoPE`) + DSA Lightning Indexer (`topk=2048`)
//!   - 4 × Dense FFN (`12288`, `SquaredReLU(clamp=16)`)
//!   - 28 × Shortcut-Pos1 Latent OCP-MXFP4 MoE (`512` experts, `top-10`, `latent=768`, `inter=4096`)
//!   - Grouped MXFP4 MoE prefill (`MAX_BATCH=128`, `TILE_T=8`) + BF16/FP8 Tensor-Core GEMM
//!   - Full GPU+CPU MoE overlap (`Shared + Hot W1 + Hot W2` || `CpuMxfp4MoePool` cold experts)
//!   - Pre-compiled VRAM-resident `NvReplayGraph` segments for `S=1` decode (zero doorbell overhead + SM overlap!)
//!   - Compact DMA-backed `PrefixSnapshot` (`gdp_state` + `gdp_conv` + active MQA KV+indexer rows) for instant multi-turn caching.

const std = @import("std");
const linux = std.os.linux;
const hal = @import("../hal/device.zig");
const kabi = @import("../kernels/abi.zig");
const nv_reg = @import("../kernels/nv/registry.zig");
const weights_mod = @import("../weights.zig");
const m5_tier = @import("m5_expert_tier.zig");
const cpu_mxfp4 = @import("../kernels/cpu/moe_mxfp4_simd.zig");
const sampler = @import("../sampler.zig");

fn monoNs() u64 {
    var ts: linux.timespec = undefined;
    _ = linux.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

pub const DIM: u32 = 3072;
pub const NUM_STREAMS: u32 = 3;
pub const DENSE_FFN_INTER: u32 = 12288;

pub const GDP_NH: u32 = 24;
pub const GDP_DK: u32 = 128;
pub const GDP_DV: u32 = 64;
pub const GDP_R: u32 = 3;
pub const GDP_Q_DIM: u32 = GDP_NH * GDP_DK; // 3072
pub const GDP_K_DIM: u32 = GDP_NH * GDP_R * GDP_DK; // 9216
pub const GDP_V_DIM: u32 = GDP_NH * GDP_R * GDP_DV; // 4608
pub const GDP_O_DIM: u32 = GDP_NH * GDP_DV; // 1536
pub const GDP_BETA_DIM: u32 = GDP_NH * GDP_R; // 72

pub const MQA_NH: u32 = 16;
pub const MQA_NKV: u32 = 1;
pub const MQA_HD: u32 = 256;
pub const MQA_Q_DIM: u32 = MQA_NH * MQA_HD; // 4096
pub const MQA_KV_DIM: u32 = MQA_NKV * MQA_HD; // 256

pub const DSA_NH: u32 = 4;
pub const DSA_HD: u32 = 128;
pub const DSA_Q_DIM: u32 = DSA_NH * DSA_HD; // 512
pub const DSA_TOPK: u32 = 2048;
pub const DSA_NORM_EPS: f32 = 1e-6;

pub const MOE_NUM_EXPERTS: u32 = 512;
pub const MOE_TOP_K: u32 = 10;
pub const MOE_LATENT: u32 = 768;
pub const MOE_INTER: u32 = 4096;
pub const MOE_SHARED_INTER: u32 = 4096;
pub const MOE_ROUTED_SCALE: f32 = 3.16;

pub const VOCAB: u32 = 262144;
pub const EOS_TOKEN_ID: u32 = 2; // Tekken v15 </s>
pub const NORM_EPS: f32 = 1e-5;
pub const MAX_FORGET: f32 = 0.1;
pub const MAX_BATCH: u32 = 128;
pub const MAX_MOE_TILES: u32 = 640; // Provable upper bound for S=128, top_k=10, TILE_T=8, E=512: (1280+7*512)/8 = 608 <= 640
pub const GEMM_S_MIN: u32 = 8;
pub const MAX_CANDS: u32 = 512;

pub const MAX_LAYER_ENTRIES: usize = 48; // Exact for NemoChonk-Nano-95B: 44
pub const MAX_GDP_LAYERS: usize = 36; // Exact: 32
pub const MAX_MQA_LAYERS: usize = 12; // Exact: 8
pub const MAX_MOE_LAYERS: usize = 28; // Exact: 28

const STEP_TIMEOUT_NS: u64 = 120_000_000_000;

pub const InitOptions = struct {
    max_ctx: u32 = 16384,
    vram_budget_mb: u64 = 0, // 0 = auto (all free VRAM minus reserve)
    hybrid_moe: bool = true, // Overlap VRAM hot experts (GPU) with RAM cold experts (CPU AVX2)
    cpu_threads: usize = 0, // 0 = auto (capped at 16 on hybrid CPUs)
    enable_dma_promote: bool = true,
    fp8_dense: bool = true, // On-load block-32 FP8 E4M3FN dense quantization (~3.5 GiB VRAM saved!)
};

pub const StepTiming = struct {
    token_id: u32,
    elapsed_ns: u64,
    pos_after: u32,
};

pub const LayerKind = enum {
    gdp_only,
    dense_ffn_only,
    gdp_moe,
    mqa_moe,
};

pub const LayerDesc = struct {
    st_layer: u32,
    kind: LayerKind,
    gdp_idx: i16 = -1,
    mqa_idx: i16 = -1,
    moe_idx: i16 = -1,
};

const DenseLinear = struct {
    w: u64 = 0,
    s: u64 = 0, // Non-zero => block-32 FP8 E4M3FN + UE8M0; 0 => native BF16

    fn fromTensor(t: weights_mod.TensorGpu) DenseLinear {
        return .{ .w = t.addr, .s = t.scale_addr };
    }
};

const WideReadCoeff = struct {
    r: [3]f32 = .{ 0.0, 0.0, 0.0 },
};

const WideWriteCoeff = struct {
    w: [3]f32 = .{ 0.0, 0.0, 0.0 },
    ret: [3]f32 = .{ 1.0, 1.0, 1.0 },
};

const GdpWeights = struct {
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

const MqaWeights = struct {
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

const DenseFfnWeights = struct {
    w1: DenseLinear = .{},
    w2: DenseLinear = .{},
};

const MoeWeights = struct {
    shortcut_norm: u64 = 0,
    shortcut_read: WideReadCoeff = .{},
    gate_w: DenseLinear = .{},
    router_biases: u64 = 0,
    down_proj: DenseLinear = .{},
    up_proj: DenseLinear = .{},
    routed_norm: u64 = 0,
    sh_w1: DenseLinear = .{},
    sh_w2: DenseLinear = .{},
    table_va: u64 = 0,
};

const LayerWeights = struct {
    desc: LayerDesc,
    attn_norm: u64 = 0,
    attn_read: WideReadCoeff = .{},
    attn_write: WideWriteCoeff = .{},
    gdp: GdpWeights = .{},
    mqa: MqaWeights = .{},

    ffn_norm: u64 = 0,
    ffn_read: WideReadCoeff = .{},
    ffn_write: WideWriteCoeff = .{},
    dense_ffn: DenseFfnWeights = .{},
    moe: MoeWeights = .{},
};

const Kernels = struct {
    embed_wide: hal.nv_compute.LoadedKernel = .{},
    wide_read_norm: hal.nv_compute.LoadedKernel = .{},
    wide_write: hal.nv_compute.LoadedKernel = .{},
    bf16_gemv: hal.nv_compute.LoadedKernel = .{},
    bf16_gemm: hal.nv_compute.LoadedKernel = .{},
    fp8_gemv: hal.nv_compute.LoadedKernel = .{},
    fp8_gemm: hal.nv_compute.LoadedKernel = .{},
    gdp_conv: hal.nv_compute.LoadedKernel = .{},
    gdp_delta_h3: hal.nv_compute.LoadedKernel = .{},
    layernorm: hal.nv_compute.LoadedKernel = .{},
    kv_store: hal.nv_compute.LoadedKernel = .{},
    dsa_score: hal.nv_compute.LoadedKernel = .{},
    dsa_topk: hal.nv_compute.LoadedKernel = .{},
    sparse_mqa_sdpa: hal.nv_compute.LoadedKernel = .{},
    moe_router: hal.nv_compute.LoadedKernel = .{},
    moe_group: hal.nv_compute.LoadedKernel = .{},
    mxfp4_moe_w1_tier: hal.nv_compute.LoadedKernel = .{},
    mxfp4_moe_w2_tier: hal.nv_compute.LoadedKernel = .{},
    mxfp4_moe_w1_grouped: hal.nv_compute.LoadedKernel = .{},
    mxfp4_moe_w2_grouped: hal.nv_compute.LoadedKernel = .{},
    moe_combine_s: hal.nv_compute.LoadedKernel = .{},
    argmax_f32: hal.nv_compute.LoadedKernel = .{},
    cand_compact_f32: hal.nv_compute.LoadedKernel = .{},

    fn loadAll(dev: *hal.Device) !Kernels {
        var k: Kernels = .{};
        errdefer k.unloadAll(dev);
        const isa = dev.caps.isa;
        const loadOne = struct {
            fn f(d: *hal.Device, i: hal.capabilities.ComputeIsa, id: nv_reg.KernelId) !hal.nv_compute.LoadedKernel {
                const art = try nv_reg.getKernel(i, id);
                return d.loadKernel(art.cubin, art.entry);
            }
        }.f;
        k.embed_wide = try loadOne(dev, isa, .m5_embed_wide);
        k.wide_read_norm = try loadOne(dev, isa, .m5_wide_read_norm);
        k.wide_write = try loadOne(dev, isa, .m5_wide_write);
        k.bf16_gemv = try loadOne(dev, isa, .m5_bf16_gemv);
        k.bf16_gemm = try loadOne(dev, isa, .m5_bf16_gemm);
        k.fp8_gemv = try loadOne(dev, isa, .m5_fp8_gemv);
        k.fp8_gemm = try loadOne(dev, isa, .m5_fp8_gemm);
        k.gdp_conv = try loadOne(dev, isa, .m5_gdp_conv);
        k.gdp_delta_h3 = try loadOne(dev, isa, .m5_gdp_delta_h3);
        k.layernorm = try loadOne(dev, isa, .m5_layernorm);
        k.kv_store = try loadOne(dev, isa, .m5_kv_store);
        k.dsa_score = try loadOne(dev, isa, .m5_dsa_score);
        k.dsa_topk = try loadOne(dev, isa, .m5_dsa_topk);
        k.sparse_mqa_sdpa = try loadOne(dev, isa, .m5_sparse_mqa_sdpa);
        k.moe_router = try loadOne(dev, isa, .m5_moe_router);
        k.moe_group = try loadOne(dev, isa, .m5_moe_group);
        k.mxfp4_moe_w1_tier = try loadOne(dev, isa, .m5_mxfp4_moe_w1_tier);
        k.mxfp4_moe_w2_tier = try loadOne(dev, isa, .m5_mxfp4_moe_w2_tier);
        k.mxfp4_moe_w1_grouped = try loadOne(dev, isa, .m5_mxfp4_moe_w1_grouped);
        k.mxfp4_moe_w2_grouped = try loadOne(dev, isa, .m5_mxfp4_moe_w2_grouped);
        k.moe_combine_s = try loadOne(dev, isa, .m5_moe_combine_s);
        k.argmax_f32 = try loadOne(dev, isa, .m5_argmax_f32);
        k.cand_compact_f32 = try loadOne(dev, isa, .m5_cand_compact_f32);
        return k;
    }

    fn unloadAll(self: *Kernels, dev: *hal.Device) void {
        inline for (std.meta.fields(Kernels)) |fld| {
            const ptr = &@field(self, fld.name);
            if (ptr.code_buf.size > 0) dev.unloadKernel(ptr);
        }
    }
};

const ScratchLayout = struct {
    streams: u64 = 0,
    x_norm: u64 = 0,
    shortcut: u64 = 0,
    q_buf: u64 = 0,
    k_buf: u64 = 0,
    v_buf: u64 = 0,
    q_conv: u64 = 0,
    k_conv: u64 = 0,
    v_conv: u64 = 0,
    z_buf: u64 = 0,
    beta_f32: u64 = 0,
    decay_f32: u64 = 0,
    attn_mid: u64 = 0,
    attn_out: u64 = 0,
    ffn_mid: u64 = 0,
    sh_out: u64 = 0,
    lat_in: u64 = 0,
    moe_logits: u64 = 0,
    moe_idx: u64 = 0,
    moe_w: u64 = 0,
    moe_mid: u64 = 0,
    moe_w2_out: u64 = 0, // BF16 [S, 10, 768] for grouped prefill combine
    tile_expert: u64 = 0,
    tile_count: u64 = 0,
    tile_sk: u64 = 0,
    num_tiles: u64 = 0,
    lat_out: u64 = 0,
    zero_lat: u64 = 0, // Zeroed BF16 [768] for all-cold hybrid merge
    lat_norm: u64 = 0,
    routed_out: u64 = 0,
    dsa_q_norm: u64 = 0,
    dsa_q: u64 = 0,
    dsa_k: u64 = 0,
    dsa_w: u64 = 0,
    dsa_scores: u64 = 0,
    dsa_topk: u64 = 0,
    logits_f32: u64 = 0,
    argmax_part_v: u64 = 0,
    argmax_part_i: u64 = 0,
    total_bytes: u64 = 0,

    fn compute(max_ctx: u32) ScratchLayout {
        var s: ScratchLayout = .{};
        var cur: u64 = 0;
        const B: u64 = MAX_BATCH;
        const take = struct {
            fn f(c: *u64, bytes: u64) u64 {
                const off = c.*;
                c.* = std.mem.alignForward(u64, off + bytes, 256);
                return off;
            }
        }.f;
        s.streams = take(&cur, B * NUM_STREAMS * DIM * 2);
        s.x_norm = take(&cur, B * DIM * 2);
        s.shortcut = take(&cur, B * DIM * 2);
        s.q_buf = take(&cur, B * MQA_Q_DIM * 2);
        s.k_buf = take(&cur, B * GDP_K_DIM * 2);
        s.v_buf = take(&cur, B * GDP_V_DIM * 2);
        s.q_conv = take(&cur, B * GDP_Q_DIM * 2);
        s.k_conv = take(&cur, B * GDP_K_DIM * 2);
        s.v_conv = take(&cur, B * GDP_V_DIM * 2);
        s.z_buf = take(&cur, B * GDP_O_DIM * 2);
        s.beta_f32 = take(&cur, B * GDP_BETA_DIM * 4);
        s.decay_f32 = take(&cur, B * GDP_NH * 4);
        s.attn_mid = take(&cur, B * MQA_Q_DIM * 2);
        s.attn_out = take(&cur, B * DIM * 2);
        s.ffn_mid = take(&cur, B * DENSE_FFN_INTER * 2);
        s.sh_out = take(&cur, B * DIM * 2);
        s.lat_in = take(&cur, B * MOE_LATENT * 2);
        s.moe_logits = take(&cur, B * MOE_NUM_EXPERTS * 4);
        s.moe_idx = take(&cur, B * MOE_TOP_K * 4);
        s.moe_w = take(&cur, B * MOE_TOP_K * 4);
        s.moe_mid = take(&cur, B * MOE_TOP_K * MOE_INTER * 2);
        s.moe_w2_out = take(&cur, B * MOE_TOP_K * MOE_LATENT * 4); // FP32 per-route W2 output (zero BF16 double-rounding)
        s.tile_expert = take(&cur, @as(u64, MAX_MOE_TILES) * 4);
        s.tile_count = take(&cur, @as(u64, MAX_MOE_TILES) * 4);
        s.tile_sk = take(&cur, @as(u64, MAX_MOE_TILES) * 8 * 4);
        s.num_tiles = take(&cur, 4);
        s.lat_out = take(&cur, B * MOE_LATENT * 4); // FP32 routed sum before RMSNorm
        s.zero_lat = take(&cur, @as(u64, MOE_LATENT) * 4); // FP32 zeros for all-cold hybrid merge
        s.lat_norm = take(&cur, B * MOE_LATENT * 2);
        s.routed_out = take(&cur, B * DIM * 2);
        s.dsa_q_norm = take(&cur, B * DIM * 2);
        s.dsa_q = take(&cur, B * DSA_Q_DIM * 2);
        s.dsa_k = take(&cur, B * DSA_HD * 2);
        s.dsa_w = take(&cur, B * DSA_NH * 4);
        s.dsa_scores = take(&cur, B * @as(u64, max_ctx) * 4);
        s.dsa_topk = take(&cur, B * DSA_TOPK * 4);
        s.logits_f32 = take(&cur, @as(u64, VOCAB) * 4);
        s.argmax_part_v = take(&cur, 256 * 4);
        s.argmax_part_i = take(&cur, 256 * 4);
        s.total_bytes = cur;
        return s;
    }
};

const IoLayout = struct {
    tok_ids: u64 = 0,
    cur_pos: u64 = 0,
    out_tok: u64 = 0,
    out_val: u64 = 0,
    cand_cnt: u64 = 0,
    cand_ids: u64 = 0,
    cand_vals: u64 = 0,
    hyb_idx: u64 = 0,
    hyb_w: u64 = 0,
    hyb_lat_in: u64 = 0,
    hyb_cpu_out: u64 = 0,
    total_bytes: u64 = 0,

    fn compute() IoLayout {
        var io: IoLayout = .{};
        var cur: u64 = 0;
        const take = struct {
            fn f(c: *u64, bytes: u64) u64 {
                const off = c.*;
                c.* = std.mem.alignForward(u64, off + bytes, 256);
                return off;
            }
        }.f;
        io.tok_ids = take(&cur, @as(u64, MAX_BATCH) * 4);
        io.cur_pos = take(&cur, 4);
        io.out_tok = take(&cur, 4);
        io.out_val = take(&cur, 4);
        io.cand_cnt = take(&cur, 4);
        io.cand_ids = take(&cur, @as(u64, MAX_CANDS) * 4);
        io.cand_vals = take(&cur, @as(u64, MAX_CANDS) * 4);
        io.hyb_idx = take(&cur, @as(u64, MOE_TOP_K) * 4);
        io.hyb_w = take(&cur, @as(u64, MOE_TOP_K) * 4);
        io.hyb_lat_in = take(&cur, @as(u64, MOE_LATENT) * 2);
        io.hyb_cpu_out = take(&cur, @as(u64, MOE_LATENT) * 4);
        io.total_bytes = cur;
        return io;
    }
};

const GdpCachePtrs = struct {
    state_va: u64 = 0,
    q_conv_va: u64 = 0,
    k_conv_va: u64 = 0,
    v_conv_va: u64 = 0,
};

const MqaCachePtrs = struct {
    k_va: u64 = 0,
    v_va: u64 = 0,
    k_idx_va: u64 = 0,
    k_off: u64 = 0,
    v_off: u64 = 0,
    k_idx_off: u64 = 0,
};

const DispatchSink = struct {
    dev: *hal.Device,
    graph: ?*hal.nv_replay.NvReplayGraph = null,
    last_comp: hal.completion.Completion = hal.completion.Completion.none,

    fn dispatch(self: *DispatchSink, kern: *const hal.nv_compute.LoadedKernel, grid: [3]u32, block: [3]u32, args: anytype) !void {
        const bytes = std.mem.asBytes(args);
        if (self.graph) |g| {
            _ = try g.addDispatch(kern, grid, block, bytes, 0);
        } else {
            self.last_comp = try self.dev.dispatchAsync(kern, grid, block, bytes, 0);
        }
    }

    fn barrier(self: *DispatchSink) void {
        if (self.graph) |g| g.addBarrier();
    }

    fn sysBarrier(self: *DispatchSink) void {
        if (self.graph) |g| g.addSysBarrier();
    }
};

/// Compact host snapshot of Mistral 5 recurrent GDP state + active Sparse MQA KV/indexer rows.
/// For a 4,096-token session, total size is only ~70 MiB (restores in ~1.5 ms via PCIe Gen5 DMA!).
pub const PrefixSnapshot = struct {
    tokens: []u32,
    pos: u32,
    gdp_state: []u8,
    gdp_conv: []u8,
    mqa_kv: []u8, // Packed 8 layers × (pos*512 K + pos*512 V + pos*256 K_idx)

    pub fn deinit(self: *PrefixSnapshot, allocator: std.mem.Allocator) void {
        if (self.tokens.len > 0) std.crypto.secureZero(u32, self.tokens);
        if (self.gdp_state.len > 0) std.crypto.secureZero(u8, self.gdp_state);
        if (self.gdp_conv.len > 0) std.crypto.secureZero(u8, self.gdp_conv);
        if (self.mqa_kv.len > 0) std.crypto.secureZero(u8, self.mqa_kv);
        allocator.free(self.tokens);
        allocator.free(self.gdp_state);
        allocator.free(self.gdp_conv);
        allocator.free(self.mqa_kv);
    }
};

fn sigmoidF32(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}

fn readHostBf16Vec3(ws: *const weights_mod.WeightStore, name: []const u8) ![3]f32 {
    const t = try ws.require(name);
    if (t.is_vram or t.bytes != 6) return error.UnexpectedScalarTensor;
    const slab = ws.host_slabs.items[t.slab_idx].hostSlice().?;
    const off: usize = @intCast(t.slab_off);
    var out: [3]f32 = undefined;
    for (0..3) |i| {
        const raw = std.mem.readInt(u16, slab[off + i * 2 ..][0..2], .little);
        out[i] = weights_mod.bf16ToF32(raw);
    }
    return out;
}

fn readHostBf16Vec24(ws: *const weights_mod.WeightStore, name: []const u8) ![24]f32 {
    const t = try ws.require(name);
    if (t.is_vram or t.bytes != 48) return error.UnexpectedScalarTensor;
    const slab = ws.host_slabs.items[t.slab_idx].hostSlice().?;
    const off: usize = @intCast(t.slab_off);
    var out: [24]f32 = undefined;
    for (0..24) |i| {
        const raw = std.mem.readInt(u16, slab[off + i * 2 ..][0..2], .little);
        out[i] = weights_mod.bf16ToF32(raw);
    }
    return out;
}

fn readReadCoeff(ws: *const weights_mod.WeightStore, comptime fmt: []const u8, args: anytype) !WideReadCoeff {
    var buf: [256]u8 = undefined;
    const name = try std.fmt.bufPrint(&buf, fmt, args);
    const v = try readHostBf16Vec3(ws, name);
    return .{ .r = .{ sigmoidF32(v[0]), sigmoidF32(v[1]), sigmoidF32(v[2]) } };
}

fn readWriteCoeff(ws: *const weights_mod.WeightStore, comptime prefix_fmt: []const u8, args: anytype) !WideWriteCoeff {
    var pbuf: [200]u8 = undefined;
    const pref = try std.fmt.bufPrint(&pbuf, prefix_fmt, args);
    var wbuf: [256]u8 = undefined;
    var rbuf: [256]u8 = undefined;
    const w_name = try std.fmt.bufPrint(&wbuf, "{s}.writer.write_logit", .{pref});
    const r_name = try std.fmt.bufPrint(&rbuf, "{s}.writer.discount.retention_logit", .{pref});
    const wv = try readHostBf16Vec3(ws, w_name);
    const rv = try readHostBf16Vec3(ws, r_name);
    return .{
        .w = .{ 2.0 * sigmoidF32(wv[0]), 2.0 * sigmoidF32(wv[1]), 2.0 * sigmoidF32(wv[2]) },
        .ret = .{
            1.0 - MAX_FORGET * sigmoidF32(-rv[0]),
            1.0 - MAX_FORGET * sigmoidF32(-rv[1]),
            1.0 - MAX_FORGET * sigmoidF32(-rv[2]),
        },
    };
}

pub fn parseHybridPattern(pattern: []const u8, out_descs: []LayerDesc, out_moe_st_ids: []u32) !struct {
    num_layers: usize,
    num_gdp: usize,
    num_mqa: usize,
    num_moe: usize,
} {
    var nl: usize = 0;
    var ng: usize = 0;
    var na: usize = 0;
    var ne: usize = 0;
    var pos: usize = 0;
    while (pos < pattern.len) {
        if (nl >= out_descs.len) return error.TooManyLayers;
        const ch = pattern[pos];
        const next_is_e = (pos + 1 < pattern.len) and (pattern[pos + 1] == 'E');
        if (ch == 'M') {
            if (next_is_e) {
                if (ne >= out_moe_st_ids.len) return error.TooManyMoeLayers;
                out_descs[nl] = .{ .st_layer = @intCast(pos), .kind = .gdp_moe, .gdp_idx = @intCast(ng), .moe_idx = @intCast(ne) };
                out_moe_st_ids[ne] = @intCast(pos);
                ng += 1;
                ne += 1;
                pos += 2;
            } else {
                out_descs[nl] = .{ .st_layer = @intCast(pos), .kind = .gdp_only, .gdp_idx = @intCast(ng) };
                ng += 1;
                pos += 1;
            }
            nl += 1;
        } else if (ch == '*') {
            if (!next_is_e) return error.UnsupportedLayerPattern;
            if (ne >= out_moe_st_ids.len) return error.TooManyMoeLayers;
            out_descs[nl] = .{ .st_layer = @intCast(pos), .kind = .mqa_moe, .mqa_idx = @intCast(na), .moe_idx = @intCast(ne) };
            out_moe_st_ids[ne] = @intCast(pos);
            na += 1;
            ne += 1;
            pos += 2;
            nl += 1;
        } else if (ch == '-') {
            out_descs[nl] = .{ .st_layer = @intCast(pos), .kind = .dense_ffn_only };
            pos += 1;
            nl += 1;
        } else {
            return error.UnsupportedLayerPattern;
        }
    }
    return .{ .num_layers = nl, .num_gdp = ng, .num_mqa = na, .num_moe = ne };
}

fn mistral5HostOnlyPred(name: []const u8) bool {
    if (std.mem.eql(u8, name, "tok_embeddings.weight")) return true;
    if (std.mem.endsWith(u8, name, ".read_logit")) return true;
    if (std.mem.endsWith(u8, name, ".write_logit")) return true;
    if (std.mem.endsWith(u8, name, ".retention_logit")) return true;
    if (std.mem.endsWith(u8, name, ".decay.A_log")) return true;
    if (std.mem.endsWith(u8, name, ".decay.dt_bias")) return true;
    return false;
}

/// Quantize large hidden dense projections to block-32 OCP FP8 E4M3FN + UE8M0 on load.
/// Keeps `output.weight` (LM head), `gate.weight` (router), `w_beta`, `w_decay`, `indexer.*`,
/// norms, and conv1d in exact BF16 for zero logit or routing drift!
fn mistral5Fp8Pred(name: []const u8) bool {
    if (!std.mem.startsWith(u8, name, "layers.")) return false;
    if (std.mem.endsWith(u8, name, ".attention.wq.weight")) return true;
    if (std.mem.endsWith(u8, name, ".attention.wk.weight")) return true;
    if (std.mem.endsWith(u8, name, ".attention.wv.weight")) return true;
    if (std.mem.endsWith(u8, name, ".attention.wo.weight")) return true;
    if (std.mem.endsWith(u8, name, ".attention.wo_gate.weight")) return true;
    if (std.mem.endsWith(u8, name, ".ffn.ffn.w1.weight")) return true;
    if (std.mem.endsWith(u8, name, ".ffn.ffn.w2.weight")) return true;
    if (std.mem.endsWith(u8, name, ".shared_experts.w1.weight")) return true;
    if (std.mem.endsWith(u8, name, ".shared_experts.w2.weight")) return true;
    if (std.mem.endsWith(u8, name, ".routed_expert_down_proj.weight")) return true;
    if (std.mem.endsWith(u8, name, ".routed_expert_up_proj.weight")) return true;
    return false;
}

pub const Mistral5Nv = struct {
    allocator: std.mem.Allocator,
    dev: *hal.Device,
    ws: weights_mod.WeightStore,
    tier: m5_tier.M5ExpertTierManager,
    cpu_pool: ?cpu_mxfp4.CpuMxfp4MoePool = null,
    kernels: Kernels,

    sl: ScratchLayout,
    io_layout: IoLayout,
    vram_scratch: hal.buffer.Buffer,
    io_buf: hal.buffer.Buffer,
    gdp_param_buf: hal.buffer.Buffer,
    gdp_state_slab: hal.buffer.Buffer,
    gdp_conv_slab: hal.buffer.Buffer,
    mqa_kv_slab: hal.buffer.Buffer,
    zero_stg: hal.buffer.Buffer,
    snap_stg: hal.buffer.Buffer, // 32 MiB host_coherent DMA staging for fast PrefixSnapshot capture/restore
    logits_host_stg: hal.buffer.Buffer,

    // Pre-compiled VRAM ReplayGraphs for S=1 hybrid decode (28 pre-MoE segments + 1 tail segment)
    // Pre-compiled VRAM-resident ReplayGraphs for `S=1` hybrid decode:
    //   `pre_graphs[mi]`        : dense MQA (pos < 2048) & GDP segments
    //   `sparse_pre_graphs[mi]` : sparse DSA MQA (pos >= 2048, dynamic pos_addr + grid-stride score!)
    //   `tail_graph`            : final layers 66..71 + readout + LM head + 2-stage argmax
    pre_graphs: [MAX_MOE_LAYERS]?hal.nv_replay.NvReplayGraph = .{null} ** MAX_MOE_LAYERS,
    sparse_pre_graphs: [MAX_MOE_LAYERS]?hal.nv_replay.NvReplayGraph = .{null} ** MAX_MOE_LAYERS,
    pre_graph_has_mqa: [MAX_MOE_LAYERS]bool = .{false} ** MAX_MOE_LAYERS,
    tail_graph: ?hal.nv_replay.NvReplayGraph = null,
    moe_layer_idx: [MAX_MOE_LAYERS]usize = .{0} ** MAX_MOE_LAYERS,

    num_layers: usize,
    num_gdp: usize,
    num_mqa: usize,
    num_moe: usize,
    layers: [MAX_LAYER_ENTRIES]LayerWeights,
    gdp_caches: [MAX_GDP_LAYERS]GdpCachePtrs,
    mqa_caches: [MAX_MQA_LAYERS]MqaCachePtrs,

    tok_embeddings: u64,
    output_norm: u64,
    output_weight: DenseLinear,
    readout_read: WideReadCoeff,

    max_ctx: u32,
    pos: u32 = 0,
    hybrid_moe: bool = true,
    enable_dma_promote: bool = true,
    fp8_dense: bool = true,
    poisoned: bool = false,
    cand_delta: f32 = 0.0,
    total_tokens: u64 = 0,

    const SNAP_STG_BYTES: u64 = 32 * 1024 * 1024;

    pub fn init(allocator: std.mem.Allocator, dev: *hal.Device, model_dir: []const u8, opts: InitOptions) !Mistral5Nv {
        const params_path = try std.fmt.allocPrint(allocator, "{s}/params.json", .{model_dir});
        defer allocator.free(params_path);
        const params_bytes = try weights_mod.readAllFileLinux(allocator, params_path);
        defer allocator.free(params_bytes);

        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, params_bytes, .{});
        defer parsed.deinit();
        const root_obj = switch (parsed.value) {
            .object => |o| o,
            else => return error.InvalidHybridPattern,
        };
        const pat_val = root_obj.get("hybrid_layer_pattern") orelse return error.MissingHybridPattern;
        const pattern = switch (pat_val) {
            .string => |s| s,
            else => return error.InvalidHybridPattern,
        };

        var descs: [MAX_LAYER_ENTRIES]LayerDesc = undefined;
        var moe_st_ids: [MAX_MOE_LAYERS]u32 = undefined;
        const counts = try parseHybridPattern(pattern, &descs, &moe_st_ids);
        if (counts.num_gdp > MAX_GDP_LAYERS or counts.num_mqa > MAX_MQA_LAYERS or counts.num_moe > MAX_MOE_LAYERS) {
            return error.UnsupportedLayerCounts;
        }

        var kernels = try Kernels.loadAll(dev);
        errdefer kernels.unloadAll(dev);

        const max_ctx = opts.max_ctx;
        const sl = ScratchLayout.compute(max_ctx);
        const io_layout = IoLayout.compute();

        var vram_scratch = try dev.allocBuffer(sl.total_bytes, .vram_local, .bulk, false);
        errdefer dev.freeBuffer(&vram_scratch);

        var io_buf = try dev.allocBuffer(io_layout.total_bytes, .host_coherent, .bulk, true);
        errdefer dev.freeBuffer(&io_buf);
        @memset(io_buf.hostSlice().?, 0);

        const gdp_param_bytes: u64 = @as(u64, counts.num_gdp) * 48 * 4;
        var gdp_param_buf = try dev.allocBuffer(std.mem.alignForward(u64, gdp_param_bytes, 4096), .host_coherent, .bulk, true);
        errdefer dev.freeBuffer(&gdp_param_buf);

        const gdp_state_per_layer: u64 = @as(u64, GDP_NH) * GDP_DV * GDP_DK * 4;
        const gdp_state_bytes: u64 = @as(u64, counts.num_gdp) * gdp_state_per_layer;
        var gdp_state_slab = try dev.allocBuffer(gdp_state_bytes, .vram_local, .bulk, false);
        errdefer dev.freeBuffer(&gdp_state_slab);

        const gdp_conv_per_layer: u64 = @as(u64, GDP_Q_DIM + GDP_K_DIM + GDP_V_DIM) * 3 * 4;
        const gdp_conv_bytes: u64 = @as(u64, counts.num_gdp) * gdp_conv_per_layer;
        var gdp_conv_slab = try dev.allocBuffer(gdp_conv_bytes, .vram_local, .bulk, false);
        errdefer dev.freeBuffer(&gdp_conv_slab);

        const mqa_k_bytes: u64 = @as(u64, max_ctx) * MQA_KV_DIM * 2;
        const mqa_v_bytes: u64 = @as(u64, max_ctx) * MQA_KV_DIM * 2;
        const mqa_kidx_bytes: u64 = @as(u64, max_ctx) * DSA_HD * 2;
        const mqa_per_layer: u64 = mqa_k_bytes + mqa_v_bytes + mqa_kidx_bytes;
        var mqa_kv_slab = try dev.allocBuffer(@as(u64, counts.num_mqa) * mqa_per_layer, .vram_local, .bulk, false);
        errdefer dev.freeBuffer(&mqa_kv_slab);

        const zero_bytes = @max(gdp_state_bytes, gdp_conv_bytes);
        var zero_stg = try dev.allocBuffer(zero_bytes, .host_upload_wc, .bulk, true);
        errdefer dev.freeBuffer(&zero_stg);
        @memset(zero_stg.hostSlice().?, 0);

        // Zero `sl.zero_lat` once in VRAM so all-cold hybrid merges always read exact 0.0
        try dev.copySync(&vram_scratch, sl.zero_lat, &zero_stg, 0, @as(u64, MOE_LATENT) * 2, STEP_TIMEOUT_NS);

        var snap_stg = try dev.allocBuffer(SNAP_STG_BYTES, .host_coherent, .bulk, true);
        errdefer dev.freeBuffer(&snap_stg);

        var logits_host_stg = try dev.allocBuffer(@as(u64, VOCAB) * 4, .host_coherent, .bulk, true);
        errdefer dev.freeBuffer(&logits_host_stg);

        // Load dense weights (with block-32 OCP FP8 E4M3FN quantization when enabled -> ~3.4 GiB VRAM saved!)
        const vram_reserve: u64 = 512 * 1024 * 1024;
        const cap_opt: ?u64 = if (opts.vram_budget_mb > 0) opts.vram_budget_mb * 1024 * 1024 else null;
        var ws = try weights_mod.WeightStore.initWithBudget(allocator, dev, cap_opt, vram_reserve);
        errdefer ws.deinit();

        const skip_prefixes = [_][]const u8{
            "vision_encoder.",
            "patch_merger.",
            "pre_mm_projector_norm.",
            "vision_language_adapter.",
            "mtp_layers.",
            "mtp_linear.",
            "mtp_norm",
        };
        const skip_substrs = [_][]const u8{
            ".experts.",
            ".qscale_weight",
        };
        const n_dense = try ws.loadShardedDirEx(
            model_dir,
            &skip_prefixes,
            &skip_substrs,
            null,
            mistral5HostOnlyPred,
            if (opts.fp8_dense) mistral5Fp8Pred else null,
        );

        // Carve all remaining VRAM into hot 3.1875 MiB MXFP4 expert slots
        const free_after_dense = try dev.queryFreeVram();
        const tier_vram_avail: u64 = if (free_after_dense > vram_reserve) free_after_dense - vram_reserve else 0;
        const tier_budget: u64 = if (cap_opt) |cap|
            (if (cap > ws.vram_alloc_bytes + vram_reserve) @min(tier_vram_avail, cap - ws.vram_alloc_bytes - vram_reserve) else 0)
        else
            tier_vram_avail;

        var tier = try m5_tier.M5ExpertTierManager.init(
            allocator,
            dev,
            model_dir,
            moe_st_ids[0..counts.num_moe],
            false,
            tier_budget,
        );
        errdefer tier.deinit();

        var cpu_pool: ?cpu_mxfp4.CpuMxfp4MoePool = null;
        if (opts.hybrid_moe) {
            cpu_pool = try cpu_mxfp4.CpuMxfp4MoePool.init(allocator, opts.cpu_threads);
        }
        errdefer if (cpu_pool) |*cp| cp.deinit();

        var layers: [MAX_LAYER_ENTRIES]LayerWeights = undefined;
        var gdp_caches: [MAX_GDP_LAYERS]GdpCachePtrs = undefined;
        var mqa_caches: [MAX_MQA_LAYERS]MqaCachePtrs = undefined;
        var moe_layer_idx: [MAX_MOE_LAYERS]usize = .{0} ** MAX_MOE_LAYERS;
        const gdp_param_f32: [*]f32 = @ptrCast(@alignCast(gdp_param_buf.hostSlice().?.ptr));

        for (0..counts.num_layers) |li| {
            const d = descs[li];
            const st = d.st_layer;
            var lw: LayerWeights = .{ .desc = d };

            if (d.kind == .gdp_only or d.kind == .gdp_moe) {
                const gi: usize = @intCast(d.gdp_idx);
                lw.attn_norm = (try ws.requireFmt("layers.{d}.attention_norm.weight", .{st})).addr;
                lw.attn_read = try readReadCoeff(&ws, "layers.{d}.attention_connection.reader.read_logit", .{st});
                lw.attn_write = try readWriteCoeff(&ws, "layers.{d}.attention_connection", .{st});
                lw.gdp = .{
                    .wq = DenseLinear.fromTensor(try ws.requireFmt("layers.{d}.attention.wq.weight", .{st})),
                    .wk = DenseLinear.fromTensor(try ws.requireFmt("layers.{d}.attention.wk.weight", .{st})),
                    .wv = DenseLinear.fromTensor(try ws.requireFmt("layers.{d}.attention.wv.weight", .{st})),
                    .wo = DenseLinear.fromTensor(try ws.requireFmt("layers.{d}.attention.wo.weight", .{st})),
                    .wo_gate = DenseLinear.fromTensor(try ws.requireFmt("layers.{d}.attention.wo_gate.weight", .{st})),
                    .w_beta = DenseLinear.fromTensor(try ws.requireFmt("layers.{d}.attention.w_beta.weight", .{st})),
                    .w_decay = DenseLinear.fromTensor(try ws.requireFmt("layers.{d}.attention.w_decay.weight", .{st})),
                    .q_conv1d = (try ws.requireFmt("layers.{d}.attention.q_conv1d.weight", .{st})).addr,
                    .k_conv1d = (try ws.requireFmt("layers.{d}.attention.k_conv1d.weight", .{st})).addr,
                    .v_conv1d = (try ws.requireFmt("layers.{d}.attention.v_conv1d.weight", .{st})).addr,
                    .o_norm = (try ws.requireFmt("layers.{d}.attention.o_norm.weight", .{st})).addr,
                };
                var abuf: [128]u8 = undefined;
                var bbuf: [128]u8 = undefined;
                const a_log = try readHostBf16Vec24(&ws, try std.fmt.bufPrint(&abuf, "layers.{d}.attention.decay.A_log", .{st}));
                const dt_b = try readHostBf16Vec24(&ws, try std.fmt.bufPrint(&bbuf, "layers.{d}.attention.decay.dt_bias", .{st}));
                const base_f = gi * 48;
                for (0..24) |h| {
                    gdp_param_f32[base_f + h] = -@exp(a_log[h]);
                    gdp_param_f32[base_f + 24 + h] = dt_b[h];
                }
                lw.gdp.neg_exp_a_va = gdp_param_buf.gpu_va + @as(u64, base_f) * 4;
                lw.gdp.dt_bias_va = gdp_param_buf.gpu_va + @as(u64, base_f + 24) * 4;

                const conv_base = gdp_conv_slab.gpu_va + @as(u64, gi) * gdp_conv_per_layer;
                gdp_caches[gi] = .{
                    .state_va = gdp_state_slab.gpu_va + @as(u64, gi) * gdp_state_per_layer,
                    .q_conv_va = conv_base,
                    .k_conv_va = conv_base + @as(u64, GDP_Q_DIM) * 3 * 4,
                    .v_conv_va = conv_base + @as(u64, GDP_Q_DIM + GDP_K_DIM) * 3 * 4,
                };
            } else if (d.kind == .mqa_moe) {
                const ai: usize = @intCast(d.mqa_idx);
                lw.attn_norm = (try ws.requireFmt("layers.{d}.attention_norm.weight", .{st})).addr;
                lw.attn_read = try readReadCoeff(&ws, "layers.{d}.attention_connection.reader.read_logit", .{st});
                lw.attn_write = try readWriteCoeff(&ws, "layers.{d}.attention_connection", .{st});
                lw.mqa = .{
                    .wq = DenseLinear.fromTensor(try ws.requireFmt("layers.{d}.attention.wq.weight", .{st})),
                    .wk = DenseLinear.fromTensor(try ws.requireFmt("layers.{d}.attention.wk.weight", .{st})),
                    .wv = DenseLinear.fromTensor(try ws.requireFmt("layers.{d}.attention.wv.weight", .{st})),
                    .wo = DenseLinear.fromTensor(try ws.requireFmt("layers.{d}.attention.wo.weight", .{st})),
                    .idx_q_norm_w = (try ws.requireFmt("layers.{d}.attention.indexer.q_input_norm.weight", .{st})).addr,
                    .idx_q_norm_b = (try ws.requireFmt("layers.{d}.attention.indexer.q_input_norm.bias", .{st})).addr,
                    .idx_k_norm_w = (try ws.requireFmt("layers.{d}.attention.indexer.k_norm.weight", .{st})).addr,
                    .idx_k_norm_b = (try ws.requireFmt("layers.{d}.attention.indexer.k_norm.bias", .{st})).addr,
                    .idx_wq_b = DenseLinear.fromTensor(try ws.requireFmt("layers.{d}.attention.indexer.wq_b.weight", .{st})),
                    .idx_wk = DenseLinear.fromTensor(try ws.requireFmt("layers.{d}.attention.indexer.wk.weight", .{st})),
                    .idx_weights_proj = DenseLinear.fromTensor(try ws.requireFmt("layers.{d}.attention.indexer.weights_proj.weight", .{st})),
                };
                const layer_off = @as(u64, ai) * mqa_per_layer;
                const kv_base = mqa_kv_slab.gpu_va + layer_off;
                mqa_caches[ai] = .{
                    .k_va = kv_base,
                    .v_va = kv_base + mqa_k_bytes,
                    .k_idx_va = kv_base + mqa_k_bytes + mqa_v_bytes,
                    .k_off = layer_off,
                    .v_off = layer_off + mqa_k_bytes,
                    .k_idx_off = layer_off + mqa_k_bytes + mqa_v_bytes,
                };
            }

            if (d.kind == .dense_ffn_only) {
                lw.ffn_norm = (try ws.requireFmt("layers.{d}.ffn_norm.weight", .{st})).addr;
                lw.ffn_read = try readReadCoeff(&ws, "layers.{d}.ffn_connection.reader.read_logit", .{st});
                lw.ffn_write = try readWriteCoeff(&ws, "layers.{d}.ffn_connection", .{st});
                lw.dense_ffn = .{
                    .w1 = DenseLinear.fromTensor(try ws.requireFmt("layers.{d}.ffn.ffn.w1.weight", .{st})),
                    .w2 = DenseLinear.fromTensor(try ws.requireFmt("layers.{d}.ffn.ffn.w2.weight", .{st})),
                };
            } else if (d.kind == .gdp_moe or d.kind == .mqa_moe) {
                const mi: usize = @intCast(d.moe_idx);
                moe_layer_idx[mi] = li;
                lw.ffn_norm = (try ws.requireFmt("layers.{d}.ffn_norm.weight", .{st})).addr;
                lw.ffn_read = try readReadCoeff(&ws, "layers.{d}.ffn_connection.reader.read_logit", .{st});
                lw.ffn_write = try readWriteCoeff(&ws, "layers.{d}.ffn_connection", .{st});
                const rb_t = try ws.requireFmt("layers.{d}.router_biases", .{st});
                if (!std.mem.eql(u8, rb_t.dtype, "F32") or rb_t.bytes != @as(u64, MOE_NUM_EXPERTS) * 4) {
                    return error.InvalidTensorDtypeOrSize;
                }
                lw.moe = .{
                    .shortcut_norm = (try ws.requireFmt("layers.{d}.shortcut_moe_pre_norm.weight", .{st})).addr,
                    .shortcut_read = try readReadCoeff(&ws, "layers.{d}.shortcut_moe_reader.read_logit", .{st}),
                    .gate_w = DenseLinear.fromTensor(try ws.requireFmt("layers.{d}.gate.weight", .{st})),
                    .router_biases = rb_t.addr,
                    .down_proj = DenseLinear.fromTensor(try ws.requireFmt("layers.{d}.routed_expert_down_proj.weight", .{st})),
                    .up_proj = DenseLinear.fromTensor(try ws.requireFmt("layers.{d}.routed_expert_up_proj.weight", .{st})),
                    .routed_norm = (try ws.requireFmt("layers.{d}.routed_expert_norm.weight", .{st})).addr,
                    .sh_w1 = DenseLinear.fromTensor(try ws.requireFmt("layers.{d}.shared_experts.w1.weight", .{st})),
                    .sh_w2 = DenseLinear.fromTensor(try ws.requireFmt("layers.{d}.shared_experts.w2.weight", .{st})),
                    .table_va = tier.tableGpuVa(mi),
                };
            }
            layers[li] = lw;
        }
        hal.nv_memory.cpuStoreFence();

        const tok_emb_t = try ws.require("tok_embeddings.weight");
        if (!std.mem.eql(u8, tok_emb_t.dtype, "BF16") or tok_emb_t.bytes != @as(u64, VOCAB) * DIM * 2) {
            return error.InvalidTensorDtypeOrSize;
        }
        const tok_embeddings = tok_emb_t.addr;
        const output_norm = (try ws.require("norm.weight")).addr;
        const out_w_t = try ws.require("output.weight");
        if (!std.mem.eql(u8, out_w_t.dtype, "BF16") or out_w_t.bytes != @as(u64, VOCAB) * DIM * 2) {
            return error.InvalidTensorDtypeOrSize;
        }
        const output_weight = DenseLinear.fromTensor(out_w_t);
        const readout_read = try readReadCoeff(&ws, "wide_residual_readout.read_logit", .{});

        std.debug.print(
            "Mistral5Nv loaded: {d} dense tensors ({d} MiB VRAM [{s}], {d} MiB RAM) + {d} MXFP4 experts ({d}/{d} hot in {d} MiB VRAM, {d} MiB RAM, hybrid_moe={s}, cpu_threads={d})\n",
            .{
                n_dense,
                ws.vram_bytes / (1024 * 1024),
                if (opts.fp8_dense) "FP8-E4M3" else "BF16",
                ws.host_bytes / (1024 * 1024),
                tier.stats.total_experts,
                tier.stats.vram_slots,
                tier.stats.total_experts,
                tier.stats.vram_bytes / (1024 * 1024),
                tier.stats.host_bytes / (1024 * 1024),
                if (opts.hybrid_moe) "ON" else "OFF",
                if (cpu_pool) |cp| cp.num_threads else 0,
            },
        );

        var self = Mistral5Nv{
            .allocator = allocator,
            .dev = dev,
            .ws = ws,
            .tier = tier,
            .cpu_pool = cpu_pool,
            .kernels = kernels,
            .sl = sl,
            .io_layout = io_layout,
            .vram_scratch = vram_scratch,
            .io_buf = io_buf,
            .gdp_param_buf = gdp_param_buf,
            .gdp_state_slab = gdp_state_slab,
            .gdp_conv_slab = gdp_conv_slab,
            .mqa_kv_slab = mqa_kv_slab,
            .zero_stg = zero_stg,
            .snap_stg = snap_stg,
            .logits_host_stg = logits_host_stg,
            .moe_layer_idx = moe_layer_idx,
            .num_layers = counts.num_layers,
            .num_gdp = counts.num_gdp,
            .num_mqa = counts.num_mqa,
            .num_moe = counts.num_moe,
            .layers = layers,
            .gdp_caches = gdp_caches,
            .mqa_caches = mqa_caches,
            .tok_embeddings = tok_embeddings,
            .output_norm = output_norm,
            .output_weight = output_weight,
            .readout_read = readout_read,
            .max_ctx = max_ctx,
            .hybrid_moe = opts.hybrid_moe,
            .enable_dma_promote = opts.enable_dma_promote,
            .fp8_dense = opts.fp8_dense,
        };
        try self.resetState();
        return self;
    }

    pub fn deinitChecked(self: *Mistral5Nv) !void {
        if (self.cpu_pool) |*cp| {
            cp.deinit();
            self.cpu_pool = null;
        }
        if (self.dev.isDeviceFaulted()) return error.ModelTeardownFailed;
        self.dev.drainAll(STEP_TIMEOUT_NS) catch return error.ModelTeardownFailed;

        var had_err = false;
        const freeGraph = struct {
            fn f(dev: *hal.Device, g_opt: *?hal.nv_replay.NvReplayGraph, err_flag: *bool) void {
                if (g_opt.*) |*g| {
                    g.deinitChecked(&dev.nv.rm, &dev.nv.uvm, &dev.nv.mem, &dev.nv.compute) catch {
                        err_flag.* = true;
                        return;
                    };
                    g_opt.* = null;
                }
            }
        }.f;
        for (&self.pre_graphs) |*g_opt| freeGraph(self.dev, g_opt, &had_err);
        for (&self.sparse_pre_graphs) |*g_opt| freeGraph(self.dev, g_opt, &had_err);
        freeGraph(self.dev, &self.tail_graph, &had_err);

        const freeBuf = struct {
            fn f(dev: *hal.Device, b: *hal.buffer.Buffer, err_flag: *bool) void {
                if (b.size > 0) dev.freeBufferChecked(b) catch {
                    err_flag.* = true;
                };
            }
        }.f;
        freeBuf(self.dev, &self.logits_host_stg, &had_err);
        freeBuf(self.dev, &self.snap_stg, &had_err);
        freeBuf(self.dev, &self.zero_stg, &had_err);
        freeBuf(self.dev, &self.mqa_kv_slab, &had_err);
        freeBuf(self.dev, &self.gdp_conv_slab, &had_err);
        freeBuf(self.dev, &self.gdp_state_slab, &had_err);
        freeBuf(self.dev, &self.gdp_param_buf, &had_err);
        freeBuf(self.dev, &self.io_buf, &had_err);
        freeBuf(self.dev, &self.vram_scratch, &had_err);
        self.tier.deinitChecked() catch {
            had_err = true;
        };
        self.ws.deinitChecked() catch {
            had_err = true;
        };
        self.kernels.unloadAll(self.dev);
        if (had_err) return error.ModelTeardownFailed;
    }

    pub fn deinit(self: *Mistral5Nv) void {
        self.deinitChecked() catch {};
    }

    pub fn resetState(self: *Mistral5Nv) !void {
        if (self.isDeviceFaulted()) return error.DeviceFaulted;
        self.poisoned = true;
        try self.dev.drainAll(STEP_TIMEOUT_NS);
        try self.dev.copySync(&self.gdp_state_slab, 0, &self.zero_stg, 0, self.gdp_state_slab.requested_size, STEP_TIMEOUT_NS);
        try self.dev.copySync(&self.gdp_conv_slab, 0, &self.zero_stg, 0, self.gdp_conv_slab.requested_size, STEP_TIMEOUT_NS);
        try self.dev.copySync(&self.vram_scratch, self.sl.zero_lat, &self.zero_stg, 0, @as(u64, MOE_LATENT) * 4, STEP_TIMEOUT_NS);
        self.pos = 0;
        self.poisoned = false;
    }

    pub fn isDeviceFaulted(self: *const Mistral5Nv) bool {
        return self.dev.isDeviceFaulted();
    }

    pub fn setCandDelta(self: *Mistral5Nv, delta: f32) void {
        if (self.isDeviceFaulted() or self.poisoned) return;
        self.cand_delta = delta;
    }

    pub fn resetCache(self: *Mistral5Nv) !void {
        try self.resetState();
    }

    fn zeroVramChunked(self: *Mistral5Nv, dst: *hal.buffer.Buffer, total_bytes: u64) !void {
        const chunk_cap = self.zero_stg.requested_size;
        var off: u64 = 0;
        while (off < total_bytes) {
            const take = @min(total_bytes - off, chunk_cap);
            try self.dev.copySync(dst, off, &self.zero_stg, 0, take, STEP_TIMEOUT_NS);
            off += take;
        }
    }

    pub fn scrubSessionMemoryChecked(self: *Mistral5Nv) !void {
        if (self.isDeviceFaulted()) return error.DeviceFaulted;
        self.poisoned = true;
        try self.dev.drainAll(STEP_TIMEOUT_NS);
        try self.dev.copySync(&self.gdp_state_slab, 0, &self.zero_stg, 0, self.gdp_state_slab.requested_size, STEP_TIMEOUT_NS);
        try self.dev.copySync(&self.gdp_conv_slab, 0, &self.zero_stg, 0, self.gdp_conv_slab.requested_size, STEP_TIMEOUT_NS);
        try self.zeroVramChunked(&self.mqa_kv_slab, self.mqa_kv_slab.requested_size);
        try self.zeroVramChunked(&self.vram_scratch, self.vram_scratch.requested_size);
        if (self.io_buf.hostSlice()) |s| std.crypto.secureZero(u8, s);
        if (self.logits_host_stg.hostSlice()) |s| std.crypto.secureZero(u8, s);
        if (self.snap_stg.hostSlice()) |s| std.crypto.secureZero(u8, s);
        if (self.cpu_pool) |*cp| cp.scrubSensitiveState();
        self.tier.resetRoutingHistory();
        self.pos = 0;
        self.poisoned = false;
    }

    /// Capture compact DMA snapshot of current recurrent GDP + active Sparse MQA KV/indexer state.
    pub fn capturePrefixSnapshot(self: *Mistral5Nv, allocator: std.mem.Allocator, prefix_tokens: []const u32) !PrefixSnapshot {
        if (self.isDeviceFaulted()) return error.DeviceFaulted;
        if (self.poisoned) return error.ModelPoisoned;
        if (prefix_tokens.len != self.pos) return error.SnapshotLengthMismatch;
        try self.dev.drainAll(STEP_TIMEOUT_NS);

        const gdp_s_len: usize = @intCast(self.gdp_state_slab.requested_size);
        const gdp_c_len: usize = @intCast(self.gdp_conv_slab.requested_size);
        const stg_slice = self.snap_stg.hostSlice().?;
        if (gdp_s_len > stg_slice.len or gdp_c_len > stg_slice.len) return error.SnapshotStagingTooSmall;

        const toks_copy = try allocator.dupe(u32, prefix_tokens);
        errdefer {
            std.crypto.secureZero(u32, toks_copy);
            allocator.free(toks_copy);
        }

        const k_row_bytes: usize = @as(usize, self.pos) * MQA_KV_DIM * 2;
        const kidx_row_bytes: usize = @as(usize, self.pos) * DSA_HD * 2;
        const mqa_layer_bytes: usize = k_row_bytes * 2 + kidx_row_bytes;
        const mqa_total_bytes: usize = self.num_mqa * mqa_layer_bytes;

        const gdp_state = try allocator.alloc(u8, gdp_s_len);
        errdefer {
            std.crypto.secureZero(u8, gdp_state);
            allocator.free(gdp_state);
        }
        const gdp_conv = try allocator.alloc(u8, gdp_c_len);
        errdefer {
            std.crypto.secureZero(u8, gdp_conv);
            allocator.free(gdp_conv);
        }
        const mqa_kv = try allocator.alloc(u8, mqa_total_bytes);
        errdefer {
            std.crypto.secureZero(u8, mqa_kv);
            allocator.free(mqa_kv);
        }

        // 1. GDP recurrent states (24 MiB <= 32 MiB snap_stg)
        try self.dev.copySync(&self.snap_stg, 0, &self.gdp_state_slab, 0, gdp_s_len, STEP_TIMEOUT_NS);
        hal.nv_memory.cpuFullFence();
        @memcpy(gdp_state, stg_slice[0..gdp_s_len]);

        // 2. GDP conv states (6.2 MiB)
        try self.dev.copySync(&self.snap_stg, 0, &self.gdp_conv_slab, 0, gdp_c_len, STEP_TIMEOUT_NS);
        hal.nv_memory.cpuFullFence();
        @memcpy(gdp_conv, stg_slice[0..gdp_c_len]);

        // 3. Active MQA K, V, K_idx rows (`0..pos`) across 8 layers
        if (self.pos > 0) {
            const copyChunkedD2H = struct {
                fn f(dev: *hal.Device, stg: *hal.buffer.Buffer, stg_s: []u8, src: *hal.buffer.Buffer, src_off: u64, dst: []u8) !void {
                    var off: usize = 0;
                    while (off < dst.len) {
                        const take = @min(dst.len - off, stg_s.len);
                        try dev.copySync(stg, 0, src, src_off + off, take, STEP_TIMEOUT_NS);
                        hal.nv_memory.cpuFullFence();
                        @memcpy(dst[off .. off + take], stg_s[0..take]);
                        off += take;
                    }
                }
            }.f;

            var dst_off: usize = 0;
            for (0..self.num_mqa) |ai| {
                const ac = &self.mqa_caches[ai];
                try copyChunkedD2H(self.dev, &self.snap_stg, stg_slice, &self.mqa_kv_slab, ac.k_off, mqa_kv[dst_off .. dst_off + k_row_bytes]);
                dst_off += k_row_bytes;
                try copyChunkedD2H(self.dev, &self.snap_stg, stg_slice, &self.mqa_kv_slab, ac.v_off, mqa_kv[dst_off .. dst_off + k_row_bytes]);
                dst_off += k_row_bytes;
                try copyChunkedD2H(self.dev, &self.snap_stg, stg_slice, &self.mqa_kv_slab, ac.k_idx_off, mqa_kv[dst_off .. dst_off + kidx_row_bytes]);
                dst_off += kidx_row_bytes;
            }
        }

        return .{
            .tokens = toks_copy,
            .pos = self.pos,
            .gdp_state = gdp_state,
            .gdp_conv = gdp_conv,
            .mqa_kv = mqa_kv,
        };
    }

    /// Restore recurrent GDP + Sparse MQA KV/indexer state from a captured `PrefixSnapshot`.
    pub fn restorePrefixSnapshot(self: *Mistral5Nv, snap: *const PrefixSnapshot) !void {
        if (self.isDeviceFaulted()) return error.DeviceFaulted;
        if (snap.pos > self.max_ctx) return error.ContextOverflow;
        if (snap.tokens.len != snap.pos) return error.InvalidSnapshot;
        const exp_gdp_s: usize = @intCast(self.gdp_state_slab.requested_size);
        const exp_gdp_c: usize = @intCast(self.gdp_conv_slab.requested_size);
        const k_row_bytes: usize = @as(usize, snap.pos) * MQA_KV_DIM * 2;
        const kidx_row_bytes: usize = @as(usize, snap.pos) * DSA_HD * 2;
        const exp_mqa: usize = self.num_mqa * (k_row_bytes * 2 + kidx_row_bytes);
        const stg_slice = self.snap_stg.hostSlice().?;
        if (snap.gdp_state.len != exp_gdp_s or snap.gdp_conv.len != exp_gdp_c or snap.mqa_kv.len != exp_mqa) {
            return error.InvalidSnapshot;
        }
        if (exp_gdp_s > stg_slice.len or exp_gdp_c > stg_slice.len) return error.SnapshotStagingTooSmall;

        try self.dev.drainAll(STEP_TIMEOUT_NS);
        self.poisoned = true;

        // 1. GDP recurrent states
        @memcpy(stg_slice[0..snap.gdp_state.len], snap.gdp_state);
        hal.nv_memory.cpuStoreFence();
        try self.dev.copySync(&self.gdp_state_slab, 0, &self.snap_stg, 0, snap.gdp_state.len, STEP_TIMEOUT_NS);

        // 2. GDP conv states
        @memcpy(stg_slice[0..snap.gdp_conv.len], snap.gdp_conv);
        hal.nv_memory.cpuStoreFence();
        try self.dev.copySync(&self.gdp_conv_slab, 0, &self.snap_stg, 0, snap.gdp_conv.len, STEP_TIMEOUT_NS);

        // 3. Active MQA K, V, K_idx rows
        if (snap.pos > 0) {
            const copyChunkedH2D = struct {
                fn f(dev: *hal.Device, stg: *hal.buffer.Buffer, stg_s: []u8, dst: *hal.buffer.Buffer, dst_off: u64, src: []const u8) !void {
                    var off: usize = 0;
                    while (off < src.len) {
                        const take = @min(src.len - off, stg_s.len);
                        @memcpy(stg_s[0..take], src[off .. off + take]);
                        hal.nv_memory.cpuStoreFence();
                        try dev.copySync(dst, dst_off + off, stg, 0, take, STEP_TIMEOUT_NS);
                        off += take;
                    }
                }
            }.f;

            var src_off: usize = 0;
            for (0..self.num_mqa) |ai| {
                const ac = &self.mqa_caches[ai];
                try copyChunkedH2D(self.dev, &self.snap_stg, stg_slice, &self.mqa_kv_slab, ac.k_off, snap.mqa_kv[src_off .. src_off + k_row_bytes]);
                src_off += k_row_bytes;
                try copyChunkedH2D(self.dev, &self.snap_stg, stg_slice, &self.mqa_kv_slab, ac.v_off, snap.mqa_kv[src_off .. src_off + k_row_bytes]);
                src_off += k_row_bytes;
                try copyChunkedH2D(self.dev, &self.snap_stg, stg_slice, &self.mqa_kv_slab, ac.k_idx_off, snap.mqa_kv[src_off .. src_off + kidx_row_bytes]);
                src_off += kidx_row_bytes;
            }
        }
        // Ensure zero_lat is zeroed in VRAM before clearing poisoned
        try self.dev.copySync(&self.vram_scratch, self.sl.zero_lat, &self.zero_stg, 0, @as(u64, MOE_LATENT) * 4, STEP_TIMEOUT_NS);
        self.pos = snap.pos;
        self.poisoned = false;
    }

    pub fn lastMaxLogit(self: *Mistral5Nv) f32 {
        hal.nv_memory.cpuFullFence();
        return self.ioPtr(f32, self.io_layout.out_val).*;
    }

    pub fn buildDistForSlot(
        self: *Mistral5Nv,
        slot: usize,
        cfg: sampler.SampleConfig,
        seen_counts: ?*const std.AutoHashMapUnmanaged(u32, u32),
    ) !sampler.FilteredDist {
        if (slot != 0) return error.InvalidLogitSlot;
        if (self.isDeviceFaulted()) return error.DeviceFaulted;
        hal.nv_memory.cpuFullFence();

        if (self.cand_delta > 0.0 and !cfg.hasPenalties() and cfg.top_k >= 1 and cfg.top_k <= sampler.FilteredDist.MAX_CANDS) {
            const cnt = self.ioPtr(u32, self.io_layout.cand_cnt).*;
            if (cnt >= cfg.top_k and cnt <= MAX_CANDS) {
                const cids = self.ioPtr([MAX_CANDS]u32, self.io_layout.cand_ids)[0..cnt];
                const cvals = self.ioPtr([MAX_CANDS]f32, self.io_layout.cand_vals)[0..cnt];
                return sampler.buildFilteredDistFromCands(cids, cvals, cfg);
            }
        }

        try self.dev.copySync(&self.logits_host_stg, 0, &self.vram_scratch, self.sl.logits_f32, @as(u64, VOCAB) * 4, STEP_TIMEOUT_NS);
        hal.nv_memory.cpuFullFence();
        const f32_ptr: [*]const f32 = @ptrCast(@alignCast(self.logits_host_stg.hostSlice().?.ptr));
        return sampler.buildFilteredDistF32(f32_ptr[0..VOCAB], cfg, seen_counts);
    }

    inline fn dAddr(self: *const Mistral5Nv, off: u64) u64 {
        return self.vram_scratch.gpu_va + off;
    }

    inline fn ioAddr(self: *const Mistral5Nv, off: u64) u64 {
        return self.io_buf.gpu_va + off;
    }

    inline fn ioPtr(self: *Mistral5Nv, comptime T: type, off: u64) *T {
        const raw = self.io_buf.hostSlice().?;
        return @ptrCast(@alignCast(raw.ptr + @as(usize, @intCast(off))));
    }

    fn emitLinear(
        self: *Mistral5Nv,
        sink: *DispatchSink,
        x_addr: u64,
        lin: DenseLinear,
        y_addr: u64,
        extra_addr: u64,
        M: u32,
        K: u32,
        S: u32,
        out_mode: u32,
    ) !void {
        if (lin.s != 0) {
            const a = kabi.M5Fp8MatmulArgs{
                .x_addr = x_addr,
                .w_addr = lin.w,
                .s_addr = lin.s,
                .y_addr = y_addr,
                .extra_addr = extra_addr,
                .M = M,
                .K = K,
                .S = S,
                .out_mode = out_mode,
            };
            if (S >= GEMM_S_MIN and (K % 32) == 0) {
                try sink.dispatch(&self.kernels.fp8_gemm, .{ (M + 63) / 64, (S + 31) / 32, 1 }, .{ 128, 1, 1 }, &a);
            } else {
                try sink.dispatch(&self.kernels.fp8_gemv, .{ (M + 3) / 4, S, 1 }, .{ 128, 1, 1 }, &a);
            }
        } else {
            const a = kabi.M5Bf16MatmulArgs{
                .x_addr = x_addr,
                .w_addr = lin.w,
                .y_addr = y_addr,
                .extra_addr = extra_addr,
                .M = M,
                .K = K,
                .S = S,
                .out_mode = out_mode,
            };
            if (S >= GEMM_S_MIN and (K % 64) == 0) {
                try sink.dispatch(&self.kernels.bf16_gemm, .{ (M + 63) / 64, (S + 31) / 32, 1 }, .{ 128, 1, 1 }, &a);
            } else {
                try sink.dispatch(&self.kernels.bf16_gemv, .{ (M + 3) / 4, S, 1 }, .{ 128, 1, 1 }, &a);
            }
        }
    }

    fn emitMixer(self: *Mistral5Nv, sink: *DispatchSink, lw: *const LayerWeights, S: u32, pos0: u32, pos_addr: u64, need_sparse: bool) !void {
        const d = lw.desc;
        const has_moe = (d.kind == .gdp_moe or d.kind == .mqa_moe);
        const rn = kabi.M5WideReadNormArgs{
            .streams_addr = self.dAddr(self.sl.streams),
            .norm1_w_addr = lw.attn_norm,
            .out1_addr = self.dAddr(self.sl.x_norm),
            .norm2_w_addr = if (has_moe) lw.moe.shortcut_norm else 0,
            .out2_addr = if (has_moe) self.dAddr(self.sl.shortcut) else 0,
            .r1_0 = lw.attn_read.r[0],
            .r1_1 = lw.attn_read.r[1],
            .r1_2 = lw.attn_read.r[2],
            .r2_0 = if (has_moe) lw.moe.shortcut_read.r[0] else 0.0,
            .r2_1 = if (has_moe) lw.moe.shortcut_read.r[1] else 0.0,
            .r2_2 = if (has_moe) lw.moe.shortcut_read.r[2] else 0.0,
            .eps = NORM_EPS,
            .dim = DIM,
            .num_streams = NUM_STREAMS,
        };
        try sink.dispatch(&self.kernels.wide_read_norm, .{ S, 1, 1 }, .{ 256, 1, 1 }, &rn);
        sink.barrier();

        if (d.kind == .gdp_only or d.kind == .gdp_moe) {
            const gi: usize = @intCast(d.gdp_idx);
            const gc = &self.gdp_caches[gi];
            const gw = &lw.gdp;

            // 6 independent projections run CONCURRENTLY between barriers inside flat ReplayGraph!
            try self.emitLinear(sink, self.dAddr(self.sl.x_norm), gw.wq, self.dAddr(self.sl.q_buf), 0, GDP_Q_DIM, DIM, S, 0);
            try self.emitLinear(sink, self.dAddr(self.sl.x_norm), gw.wk, self.dAddr(self.sl.k_buf), 0, GDP_K_DIM, DIM, S, 0);
            try self.emitLinear(sink, self.dAddr(self.sl.x_norm), gw.wv, self.dAddr(self.sl.v_buf), 0, GDP_V_DIM, DIM, S, 0);
            try self.emitLinear(sink, self.dAddr(self.sl.x_norm), gw.wo_gate, self.dAddr(self.sl.z_buf), 0, GDP_O_DIM, DIM, S, 0);
            try self.emitLinear(sink, self.dAddr(self.sl.x_norm), gw.w_beta, self.dAddr(self.sl.beta_f32), 0, GDP_BETA_DIM, DIM, S, 2);
            try self.emitLinear(sink, self.dAddr(self.sl.x_norm), gw.w_decay, self.dAddr(self.sl.decay_f32), 0, GDP_NH, DIM, S, 2);
            sink.barrier();

            // 3 independent causal depthwise convs run concurrently!
            const cq = kabi.M5GdpConvArgs{ .x_addr = self.dAddr(self.sl.q_buf), .state_addr = gc.q_conv_va, .w_addr = gw.q_conv1d, .out_addr = self.dAddr(self.sl.q_conv), .C = GDP_Q_DIM, .S = S };
            const ck = kabi.M5GdpConvArgs{ .x_addr = self.dAddr(self.sl.k_buf), .state_addr = gc.k_conv_va, .w_addr = gw.k_conv1d, .out_addr = self.dAddr(self.sl.k_conv), .C = GDP_K_DIM, .S = S };
            const cv = kabi.M5GdpConvArgs{ .x_addr = self.dAddr(self.sl.v_buf), .state_addr = gc.v_conv_va, .w_addr = gw.v_conv1d, .out_addr = self.dAddr(self.sl.v_conv), .C = GDP_V_DIM, .S = S };
            try sink.dispatch(&self.kernels.gdp_conv, .{ (GDP_Q_DIM + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, &cq);
            try sink.dispatch(&self.kernels.gdp_conv, .{ (GDP_K_DIM + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, &ck);
            try sink.dispatch(&self.kernels.gdp_conv, .{ (GDP_V_DIM + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, &cv);
            sink.barrier();

            const dg = kabi.M5GdpDeltaH3Args{
                .q_addr = self.dAddr(self.sl.q_conv),
                .k_addr = self.dAddr(self.sl.k_conv),
                .v_addr = self.dAddr(self.sl.v_conv),
                .beta_addr = self.dAddr(self.sl.beta_f32),
                .decay_addr = self.dAddr(self.sl.decay_f32),
                .neg_exp_a_addr = gw.neg_exp_a_va,
                .dt_bias_addr = gw.dt_bias_va,
                .z_addr = self.dAddr(self.sl.z_buf),
                .o_norm_addr = gw.o_norm,
                .state_addr = gc.state_va,
                .out_addr = self.dAddr(self.sl.attn_mid),
                .S = S,
                .norm_eps = NORM_EPS,
            };
            try sink.dispatch(&self.kernels.gdp_delta_h3, .{ GDP_NH, 1, 1 }, .{ 512, 1, 1 }, &dg);
            sink.barrier();

            try self.emitLinear(sink, self.dAddr(self.sl.attn_mid), gw.wo, self.dAddr(self.sl.attn_out), 0, DIM, GDP_O_DIM, S, 0);
            sink.barrier();
        } else {
            const ai: usize = @intCast(d.mqa_idx);
            const ac = &self.mqa_caches[ai];
            const aw = &lw.mqa;

            // Q, K, V, and DSA idx_wk run concurrently!
            try self.emitLinear(sink, self.dAddr(self.sl.x_norm), aw.wq, self.dAddr(self.sl.q_buf), 0, MQA_Q_DIM, DIM, S, 0);
            try self.emitLinear(sink, self.dAddr(self.sl.x_norm), aw.wk, self.dAddr(self.sl.k_buf), 0, MQA_KV_DIM, DIM, S, 0);
            try self.emitLinear(sink, self.dAddr(self.sl.x_norm), aw.wv, self.dAddr(self.sl.v_buf), 0, MQA_KV_DIM, DIM, S, 0);
            try self.emitLinear(sink, self.dAddr(self.sl.x_norm), aw.idx_wk, self.dAddr(self.sl.dsa_k), 0, DSA_HD, DIM, S, 0);
            sink.barrier();

            const kvs = kabi.M5KvStoreArgs{
                .k_in_addr = self.dAddr(self.sl.k_buf),
                .v_in_addr = self.dAddr(self.sl.v_buf),
                .k_cache_addr = ac.k_va,
                .v_cache_addr = ac.v_va,
                .pos_addr = pos_addr,
                .pos0 = pos0,
                .S = S,
            };
            const kn = kabi.M5LayerNormArgs{
                .x_addr = self.dAddr(self.sl.dsa_k),
                .w_addr = aw.idx_k_norm_w,
                .b_addr = aw.idx_k_norm_b,
                .out_addr = ac.k_idx_va,
                .pos_addr = pos_addr,
                .dim = DSA_HD,
                .dst_pos0 = pos0,
                .eps = DSA_NORM_EPS,
            };
            try sink.dispatch(&self.kernels.kv_store, .{ S, 1, 1 }, .{ 32, 1, 1 }, &kvs);
            try sink.dispatch(&self.kernels.layernorm, .{ S, 1, 1 }, .{ 256, 1, 1 }, &kn);
            sink.barrier();

            if (need_sparse) {
                const max_kv_len = pos0 + S;
                const qn = kabi.M5LayerNormArgs{
                    .x_addr = self.dAddr(self.sl.x_norm),
                    .w_addr = aw.idx_q_norm_w,
                    .b_addr = aw.idx_q_norm_b,
                    .out_addr = self.dAddr(self.sl.dsa_q_norm),
                    .dim = DIM,
                    .dst_pos0 = 0,
                    .eps = DSA_NORM_EPS,
                };
                try sink.dispatch(&self.kernels.layernorm, .{ S, 1, 1 }, .{ 256, 1, 1 }, &qn);
                sink.barrier();
                try self.emitLinear(sink, self.dAddr(self.sl.dsa_q_norm), aw.idx_wq_b, self.dAddr(self.sl.dsa_q), 0, DSA_Q_DIM, DIM, S, 0);
                try self.emitLinear(sink, self.dAddr(self.sl.x_norm), aw.idx_weights_proj, self.dAddr(self.sl.dsa_w), 0, DSA_NH, DIM, S, 2);
                sink.barrier();

                const sc_a = kabi.M5DsaScoreArgs{
                    .q_idx_addr = self.dAddr(self.sl.dsa_q),
                    .k_idx_cache = ac.k_idx_va,
                    .w_idx_addr = self.dAddr(self.sl.dsa_w),
                    .scores_addr = self.dAddr(self.sl.dsa_scores),
                    .pos_addr = pos_addr,
                    .pos0 = pos0,
                    .kv_stride = self.max_ctx,
                    .S = S,
                };
                // Fixed 64-CTA grid-stride when recording ReplayGraph (pos_addr != 0) works for any ctx up to max_ctx!
                const score_grid_x: u32 = if (pos_addr != 0) 64 else (max_kv_len + 7) / 8;
                try sink.dispatch(&self.kernels.dsa_score, .{ score_grid_x, S, 1 }, .{ 256, 1, 1 }, &sc_a);
                sink.barrier();

                const tk_a = kabi.M5DsaTopkArgs{
                    .scores_addr = self.dAddr(self.sl.dsa_scores),
                    .topk_addr = self.dAddr(self.sl.dsa_topk),
                    .pos_addr = pos_addr,
                    .pos0 = pos0,
                    .kv_stride = self.max_ctx,
                    .topk = DSA_TOPK,
                };
                try sink.dispatch(&self.kernels.dsa_topk, .{ S, 1, 1 }, .{ 256, 1, 1 }, &tk_a);
                sink.barrier();
            }

            const sdpa_a = kabi.M5SparseMqaSdpaArgs{
                .q_addr = self.dAddr(self.sl.q_buf),
                .k_cache_addr = ac.k_va,
                .v_cache_addr = ac.v_va,
                .topk_addr = if (need_sparse) self.dAddr(self.sl.dsa_topk) else 0,
                .out_addr = self.dAddr(self.sl.attn_mid),
                .pos_addr = pos_addr,
                .pos0 = pos0,
                .topk = DSA_TOPK,
                .scale = 0.0625,
            };
            try sink.dispatch(&self.kernels.sparse_mqa_sdpa, .{ MQA_NH, S, 1 }, .{ 256, 1, 1 }, &sdpa_a);
            sink.barrier();

            try self.emitLinear(sink, self.dAddr(self.sl.attn_mid), aw.wo, self.dAddr(self.sl.attn_out), 0, DIM, MQA_Q_DIM, S, 0);
            sink.barrier();
        }

        const ww = kabi.M5WideWriteArgs{
            .streams_addr = self.dAddr(self.sl.streams),
            .update1_addr = self.dAddr(self.sl.attn_out),
            .w0 = lw.attn_write.w[0],
            .w1 = lw.attn_write.w[1],
            .w2 = lw.attn_write.w[2],
            .ret0 = lw.attn_write.ret[0],
            .ret1 = lw.attn_write.ret[1],
            .ret2 = lw.attn_write.ret[2],
            .dim = DIM,
            .mode = 0,
        };
        try sink.dispatch(&self.kernels.wide_write, .{ S, 1, 1 }, .{ 256, 1, 1 }, &ww);
        sink.barrier();
    }

    fn emitDenseFfn(self: *Mistral5Nv, sink: *DispatchSink, lw: *const LayerWeights, S: u32) !void {
        const rn = kabi.M5WideReadNormArgs{
            .streams_addr = self.dAddr(self.sl.streams),
            .norm1_w_addr = lw.ffn_norm,
            .out1_addr = self.dAddr(self.sl.x_norm),
            .r1_0 = lw.ffn_read.r[0],
            .r1_1 = lw.ffn_read.r[1],
            .r1_2 = lw.ffn_read.r[2],
            .eps = NORM_EPS,
            .dim = DIM,
            .num_streams = NUM_STREAMS,
        };
        try sink.dispatch(&self.kernels.wide_read_norm, .{ S, 1, 1 }, .{ 256, 1, 1 }, &rn);
        sink.barrier();
        try self.emitLinear(sink, self.dAddr(self.sl.x_norm), lw.dense_ffn.w1, self.dAddr(self.sl.ffn_mid), 0, DENSE_FFN_INTER, DIM, S, 1);
        sink.barrier();
        try self.emitLinear(sink, self.dAddr(self.sl.ffn_mid), lw.dense_ffn.w2, self.dAddr(self.sl.sh_out), 0, DIM, DENSE_FFN_INTER, S, 0);
        sink.barrier();

        const ww = kabi.M5WideWriteArgs{
            .streams_addr = self.dAddr(self.sl.streams),
            .update1_addr = self.dAddr(self.sl.sh_out),
            .w0 = lw.ffn_write.w[0],
            .w1 = lw.ffn_write.w[1],
            .w2 = lw.ffn_write.w[2],
            .ret0 = lw.ffn_write.ret[0],
            .ret1 = lw.ffn_write.ret[1],
            .ret2 = lw.ffn_write.ret[2],
            .dim = DIM,
            .mode = 0,
        };
        try sink.dispatch(&self.kernels.wide_write, .{ S, 1, 1 }, .{ 256, 1, 1 }, &ww);
        sink.barrier();
    }

    fn emitMoePre(self: *Mistral5Nv, sink: *DispatchSink, lw: *const LayerWeights, S: u32, use_hybrid: bool) !void {
        const mw = &lw.moe;
        // ALWAYS keep lat_in, moe_idx, and moe_w in 1.8 TB/s VRAM for hot GPU experts!
        // In hybrid decode, m5_moe_router mirrors lat_in + idx + w to host-mapped io_buf right before sysBarrier(),
        // eliminating 840 MiB/token of uncached PCIe reads by hot GPU experts & guaranteeing GPU->CPU visibility!
        const rn = kabi.M5WideReadNormArgs{
            .streams_addr = self.dAddr(self.sl.streams),
            .norm1_w_addr = lw.ffn_norm,
            .out1_addr = self.dAddr(self.sl.x_norm),
            .r1_0 = lw.ffn_read.r[0],
            .r1_1 = lw.ffn_read.r[1],
            .r1_2 = lw.ffn_read.r[2],
            .eps = NORM_EPS,
            .dim = DIM,
            .num_streams = NUM_STREAMS,
        };
        try sink.dispatch(&self.kernels.wide_read_norm, .{ S, 1, 1 }, .{ 256, 1, 1 }, &rn);
        try self.emitLinear(sink, self.dAddr(self.sl.shortcut), mw.gate_w, self.dAddr(self.sl.moe_logits), 0, MOE_NUM_EXPERTS, DIM, S, 2);
        try self.emitLinear(sink, self.dAddr(self.sl.shortcut), mw.down_proj, self.dAddr(self.sl.lat_in), 0, MOE_LATENT, DIM, S, 0);
        sink.barrier();

        const rtr = kabi.M5MoeRouterArgs{
            .logits_f32_addr = self.dAddr(self.sl.moe_logits),
            .bias_f32_addr = mw.router_biases,
            .idx_out_addr = self.dAddr(self.sl.moe_idx),
            .w_out_addr = self.dAddr(self.sl.moe_w),
            .hyb_idx_out_addr = if (use_hybrid) self.ioAddr(self.io_layout.hyb_idx) else 0,
            .hyb_w_out_addr = if (use_hybrid) self.ioAddr(self.io_layout.hyb_w) else 0,
            .hyb_lat_src_addr = if (use_hybrid) self.dAddr(self.sl.lat_in) else 0,
            .hyb_lat_dst_addr = if (use_hybrid) self.ioAddr(self.io_layout.hyb_lat_in) else 0,
            .num_experts = MOE_NUM_EXPERTS,
            .top_k = MOE_TOP_K,
            .routed_scale = MOE_ROUTED_SCALE,
            .lat_dim = MOE_LATENT,
        };
        try sink.dispatch(&self.kernels.moe_router, .{ S, 1, 1 }, .{ 256, 1, 1 }, &rtr);
        if (use_hybrid) {
            sink.sysBarrier();
        } else {
            sink.barrier();
        }
    }

    fn emitMoeUpAndWrite(self: *Mistral5Nv, sink: *DispatchSink, lw: *const LayerWeights, S: u32) !void {
        const mw = &lw.moe;
        try self.emitLinear(sink, self.dAddr(self.sl.lat_norm), mw.up_proj, self.dAddr(self.sl.routed_out), 0, DIM, MOE_LATENT, S, 0);
        sink.barrier();
        const ww = kabi.M5WideWriteArgs{
            .streams_addr = self.dAddr(self.sl.streams),
            .update1_addr = self.dAddr(self.sl.sh_out),
            .update2_addr = self.dAddr(self.sl.routed_out),
            .w0 = lw.ffn_write.w[0],
            .w1 = lw.ffn_write.w[1],
            .w2 = lw.ffn_write.w[2],
            .ret0 = lw.ffn_write.ret[0],
            .ret1 = lw.ffn_write.ret[1],
            .ret2 = lw.ffn_write.ret[2],
            .dim = DIM,
            .mode = 0,
        };
        try sink.dispatch(&self.kernels.wide_write, .{ S, 1, 1 }, .{ 256, 1, 1 }, &ww);
        sink.barrier();
    }

    fn recordHybridPreSegment(self: *Mistral5Nv, sink: *DispatchSink, mi: usize, pos0: u32, pos_addr: u64, need_sparse: bool) !void {
        const cur_li = self.moe_layer_idx[mi];
        if (mi == 0) {
            const emb_args = kabi.M5EmbedWideArgs{
                .w_addr = self.tok_embeddings,
                .out_bf16 = self.dAddr(self.sl.streams),
                .tok_ids_addr = self.ioAddr(self.io_layout.tok_ids),
                .tok_id = 0,
                .dim = DIM,
                .vocab_size = VOCAB,
                .tile_count = NUM_STREAMS,
            };
            try sink.dispatch(&self.kernels.embed_wide, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &emb_args);
            sink.barrier();
            for (0..cur_li) |li| {
                const lw = &self.layers[li];
                if (lw.desc.kind == .dense_ffn_only) {
                    try self.emitDenseFfn(sink, lw, 1);
                } else {
                    try self.emitMixer(sink, lw, 1, pos0, pos_addr, need_sparse);
                }
            }
        } else {
            const prev_li = self.moe_layer_idx[mi - 1];
            try self.emitMoeUpAndWrite(sink, &self.layers[prev_li], 1);
            for (prev_li + 1 .. cur_li) |li| {
                const lw = &self.layers[li];
                if (lw.desc.kind == .dense_ffn_only) {
                    try self.emitDenseFfn(sink, lw, 1);
                } else {
                    try self.emitMixer(sink, lw, 1, pos0, pos_addr, need_sparse);
                }
            }
        }
        try self.emitMixer(sink, &self.layers[cur_li], 1, pos0, pos_addr, need_sparse);
        try self.emitMoePre(sink, &self.layers[cur_li], 1, true);
    }

    fn recordHybridTailSegment(self: *Mistral5Nv, sink: *DispatchSink) !void {
        const last_li = self.moe_layer_idx[self.num_moe - 1];
        try self.emitMoeUpAndWrite(sink, &self.layers[last_li], 1);
        for (last_li + 1 .. self.num_layers) |li| {
            const lw = &self.layers[li];
            if (lw.desc.kind == .dense_ffn_only) {
                try self.emitDenseFfn(sink, lw, 1);
            } else {
                try self.emitMixer(sink, lw, 1, 0, self.ioAddr(self.io_layout.cur_pos), false);
            }
        }
        const rn_out = kabi.M5WideReadNormArgs{
            .streams_addr = self.dAddr(self.sl.streams),
            .norm1_w_addr = self.output_norm,
            .out1_addr = self.dAddr(self.sl.x_norm),
            .r1_0 = self.readout_read.r[0],
            .r1_1 = self.readout_read.r[1],
            .r1_2 = self.readout_read.r[2],
            .eps = NORM_EPS,
            .dim = DIM,
            .num_streams = NUM_STREAMS,
        };
        try sink.dispatch(&self.kernels.wide_read_norm, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &rn_out);
        sink.barrier();
        try self.emitLinear(sink, self.dAddr(self.sl.x_norm), self.output_weight, self.dAddr(self.sl.logits_f32), 0, VOCAB, DIM, 1, 2);
        sink.barrier();

        const am0 = kabi.M5ArgmaxF32Args{
            .logits_f32 = self.dAddr(self.sl.logits_f32),
            .part_val_addr = self.dAddr(self.sl.argmax_part_v),
            .part_idx_addr = self.dAddr(self.sl.argmax_part_i),
            .out_tok_addr = self.ioAddr(self.io_layout.out_tok),
            .out_val_addr = self.ioAddr(self.io_layout.out_val),
            .cand_cnt_addr = self.ioAddr(self.io_layout.cand_cnt),
            .vocab_size = VOCAB,
            .phase = 0,
        };
        try sink.dispatch(&self.kernels.argmax_f32, .{ 256, 1, 1 }, .{ 256, 1, 1 }, &am0);
        sink.barrier();
        var am1 = am0;
        am1.phase = 1;
        try sink.dispatch(&self.kernels.argmax_f32, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &am1);
        sink.sysBarrier();
    }

    fn ensureDecodeGraphs(self: *Mistral5Nv) !void {
        if (self.tail_graph != null) return;
        const pos_va = self.ioAddr(self.io_layout.cur_pos);
        for (0..self.num_moe) |mi| {
            const cur_li = self.moe_layer_idx[mi];
            const is_mqa = (self.layers[cur_li].desc.kind == .mqa_moe);
            self.pre_graph_has_mqa[mi] = is_mqa;
            if (self.pre_graphs[mi] == null) {
                var g = hal.nv_replay.NvReplayGraph.init(self.allocator);
                errdefer g.deinit(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, &self.dev.nv.compute);
                var sink = DispatchSink{ .dev = self.dev, .graph = &g };
                try self.recordHybridPreSegment(&sink, mi, 0, pos_va, false);
                try g.compileFlatVram(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, &self.dev.nv.copy);
                self.pre_graphs[mi] = g;
            }
            if (is_mqa and self.sparse_pre_graphs[mi] == null) {
                var sg = hal.nv_replay.NvReplayGraph.init(self.allocator);
                errdefer sg.deinit(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, &self.dev.nv.compute);
                var ssink = DispatchSink{ .dev = self.dev, .graph = &sg };
                try self.recordHybridPreSegment(&ssink, mi, 0, pos_va, true);
                try sg.compileFlatVram(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, &self.dev.nv.copy);
                self.sparse_pre_graphs[mi] = sg;
            }
        }
        if (self.tail_graph == null) {
            var tg = hal.nv_replay.NvReplayGraph.init(self.allocator);
            errdefer tg.deinit(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, &self.dev.nv.compute);
            var tsink = DispatchSink{ .dev = self.dev, .graph = &tg };
            try self.recordHybridTailSegment(&tsink);
            try tg.compileFlatVram(&self.dev.nv.rm, &self.dev.nv.uvm, &self.dev.nv.mem, &self.dev.nv.copy);
            self.tail_graph = tg;
        }
    }

    /// Ultra-fast `S=1` Hybrid CPU+GPU decode using pre-compiled VRAM `NvReplayGraph`s
    /// (including sparse DSA MQA graphs for `pos >= 2048`), VRAM-resident hot expert inputs,
    /// exact FP32 hot+cold merge, and FULL overlap of `Shared + Hot W1 + Hot W2` with CPU cold experts!
    fn forwardDecodeHybrid(
        self: *Mistral5Nv,
        token: u32,
        samp_cfg: ?sampler.SampleConfig,
        rng: ?*std.Random.Xoshiro256,
        seen_counts: ?*const std.AutoHashMapUnmanaged(u32, u32),
    ) !StepTiming {
        if (self.isDeviceFaulted()) return error.DeviceFaulted;
        if (self.poisoned) return error.ModelPoisoned;
        if (token >= VOCAB) return error.TokenOutOfRange;
        if (self.pos >= self.max_ctx) return error.ContextOverflow;

        const t0 = monoNs();
        const pos0 = self.pos;
        try self.ensureDecodeGraphs();

        self.ioPtr([MAX_BATCH]u32, self.io_layout.tok_ids)[0] = token;
        self.ioPtr(u32, self.io_layout.cur_pos).* = pos0;
        hal.nv_memory.cpuStoreFence();

        // Any failure after the first GPU kick mutates recurrent GDP/conv state -> poison engine until reset/restore!
        errdefer self.poisoned = true;

        const need_sparse = (pos0 + 1 > DSA_TOPK);
        var promos_this_step: u32 = 0;

        for (0..self.num_moe) |mi| {
            const cur_li = self.moe_layer_idx[mi];
            const mw = &self.layers[cur_li].moe;

            // 1. Run pre-MoE segment via single VRAM ReplayGraph kick (dense OR sparse DSA MQA!)
            const pg = if (need_sparse and self.pre_graph_has_mqa[mi])
                &self.sparse_pre_graphs[mi].?
            else
                &self.pre_graphs[mi].?;
            const pre_comp = try pg.submitAsync(&self.dev.nv.rm, &self.dev.nv.compute);
            try self.dev.nv.compute.chan.wait(pre_comp, STEP_TIMEOUT_NS);
            pg.in_flight = hal.completion.Completion.none;
            hal.nv_memory.cpuFullFence();

            const ids = self.ioPtr([MOE_TOP_K]u32, self.io_layout.hyb_idx).*;
            const ws_arr = self.ioPtr([MOE_TOP_K]f32, self.io_layout.hyb_w).*;

            var hot_cnt: usize = 0;
            var cold_jobs: [MOE_TOP_K]cpu_mxfp4.M5ExpertJob = undefined;
            var cold_cnt: usize = 0;
            for (0..MOE_TOP_K) |k| {
                const eid = ids[k];
                if (eid >= MOE_NUM_EXPERTS) return error.InvalidRouterOutput;
                if (self.tier.isResident(mi, eid)) {
                    hot_cnt += 1;
                } else {
                    cold_jobs[cold_cnt] = .{
                        .block_ptr = self.tier.hostExpertPtr(mi, eid),
                        .weight = ws_arr[k],
                    };
                    cold_cnt += 1;
                }
            }

            // 2. Launch Shared Expert + Hot W1 + Hot W2 ALL asynchronously on GPU reading 100% VRAM inputs!
            var ov_sink = DispatchSink{ .dev = self.dev };
            try self.emitLinear(&ov_sink, self.dAddr(self.sl.x_norm), mw.sh_w1, self.dAddr(self.sl.ffn_mid), 0, MOE_SHARED_INTER, DIM, 1, 1);
            try self.emitLinear(&ov_sink, self.dAddr(self.sl.ffn_mid), mw.sh_w2, self.dAddr(self.sl.sh_out), 0, DIM, MOE_SHARED_INTER, 1, 0);
            if (hot_cnt > 0) {
                const w1_a = kabi.M5MoeW1TierArgs{
                    .x_addr = self.dAddr(self.sl.lat_in),
                    .table_addr = mw.table_va,
                    .idx_addr = self.dAddr(self.sl.moe_idx),
                    .out_addr = self.dAddr(self.sl.moe_mid),
                    .H = MOE_INTER,
                    .K = MOE_LATENT,
                    .top_k = MOE_TOP_K,
                    .skip_cold = if (cold_cnt > 0) 1 else 0,
                };
                try ov_sink.dispatch(&self.kernels.mxfp4_moe_w1_tier, .{ MOE_INTER / 4, MOE_TOP_K, 1 }, .{ 128, 1, 1 }, &w1_a);

                const w2_a = kabi.M5MoeW2TierArgs{
                    .mid_addr = self.dAddr(self.sl.moe_mid),
                    .table_addr = mw.table_va,
                    .idx_addr = self.dAddr(self.sl.moe_idx),
                    .rw_addr = self.dAddr(self.sl.moe_w),
                    .cpu_out_addr = 0, // CPU cold result is merged in exact FP32 inside routed_norm right after!
                    .out_addr = self.dAddr(self.sl.lat_out),
                    .M = MOE_LATENT,
                    .K = MOE_INTER,
                    .top_k = MOE_TOP_K,
                    // bit 0 = skip_cold, bit 1 = exact FP32 output (zero BF16 double-rounding!)
                    .skip_cold = (if (cold_cnt > 0) @as(u32, 1) else 0) | 2,
                };
                try ov_sink.dispatch(&self.kernels.mxfp4_moe_w2_tier, .{ MOE_LATENT / 4, 1, 1 }, .{ 128, 1, 1 }, &w2_a);
            }

            // 3. Concurrently execute cold RAM experts on AVX2/FMA CPU thread pool!
            if (cold_cnt > 0) {
                const x_lat = self.ioPtr([MOE_LATENT]u16, self.io_layout.hyb_lat_in);
                const cpu_out = self.ioPtr([MOE_LATENT]f32, self.io_layout.hyb_cpu_out);
                self.cpu_pool.?.executeBatch(x_lat, cold_jobs[0..cold_cnt], cpu_out);
                self.tier.stats.cpu_experts += cold_cnt;
                hal.nv_memory.cpuStoreFence();
            }

            // 4. Wait for GPU overlap burst, then admission-gated promotion (non-fatal unless device faulted)
            try self.dev.nv.compute.chan.wait(ov_sink.last_comp, STEP_TIMEOUT_NS);
            const max_p: u32 = if (self.enable_dma_promote and promos_this_step < 4 and cold_cnt > 0) 1 else 0;
            const dp = self.tier.recordAndPromote(mi, &ids, max_p) catch |err| blk: {
                if (self.isDeviceFaulted()) return err;
                break :blk @as(u32, 0);
            };
            promos_this_step += dp;

            // 5. Exact FP32 merge + RMSNorm (`lat_out_f32 + hyb_cpu_out_f32`) -> next ReplayGraph starts with `up_proj`!
            const rn_lat = kabi.M5WideReadNormArgs{
                .streams_addr = if (hot_cnt > 0) self.dAddr(self.sl.lat_out) else self.dAddr(self.sl.zero_lat),
                .norm1_w_addr = mw.routed_norm,
                .out1_addr = self.dAddr(self.sl.lat_norm),
                .add_f32_addr = if (cold_cnt > 0) self.ioAddr(self.io_layout.hyb_cpu_out) else 0,
                .eps = NORM_EPS,
                .dim = MOE_LATENT,
                .num_streams = 1,
                .in_f32 = 1,
            };
            _ = try self.dev.dispatchAsync(&self.kernels.wide_read_norm, .{ 1, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&rn_lat), 0);
        }

        // 6. Final tail ReplayGraph (layer 66 up_proj..layer 71 + readout + FP32 LM head + 2-stage argmax!)
        const tg = &self.tail_graph.?;
        var final_comp = try tg.submitAsync(&self.dev.nv.rm, &self.dev.nv.compute);

        const want_sample = if (samp_cfg) |cfg| !cfg.isGreedy() else false;
        const can_compact = (self.cand_delta > 0.0) or (want_sample and blk: {
            const cfg = samp_cfg.?;
            break :blk !cfg.hasPenalties() and cfg.top_k >= 1 and cfg.top_k <= sampler.FilteredDist.MAX_CANDS;
        });
        if (can_compact) {
            try self.dev.nv.compute.chan.wait(final_comp, STEP_TIMEOUT_NS);
            tg.in_flight = hal.completion.Completion.none;
            const delta: f32 = if (self.cand_delta > 0.0)
                self.cand_delta
            else
                @max(8.0, samp_cfg.?.temperature * 12.0);
            const cc = kabi.M5CandCompactF32Args{
                .logits_f32 = self.dAddr(self.sl.logits_f32),
                .out_val_addr = self.ioAddr(self.io_layout.out_val),
                .cand_cnt_addr = self.ioAddr(self.io_layout.cand_cnt),
                .cand_ids_addr = self.ioAddr(self.io_layout.cand_ids),
                .cand_vals_addr = self.ioAddr(self.io_layout.cand_vals),
                .vocab_size = VOCAB,
                .max_cands = MAX_CANDS,
                .delta = delta,
            };
            final_comp = try self.dev.dispatchAsync(&self.kernels.cand_compact_f32, .{ 256, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&cc), 0);
            try self.dev.nv.compute.chan.wait(final_comp, STEP_TIMEOUT_NS);
        } else {
            try self.dev.nv.compute.chan.wait(final_comp, STEP_TIMEOUT_NS);
            tg.in_flight = hal.completion.Completion.none;
        }
        hal.nv_memory.cpuFullFence();

        self.pos += 1;
        self.total_tokens += 1;

        var tok = self.ioPtr(u32, self.io_layout.out_tok).*;
        if (want_sample and rng != null) {
            const dist = try self.buildDistForSlot(0, samp_cfg.?, seen_counts);
            if (dist.len > 0) tok = dist.sample(rng.?);
        }

        const t1 = monoNs();
        return .{
            .token_id = tok,
            .elapsed_ns = t1 -| t0,
            .pos_after = self.pos,
        };
    }

    /// Execute one batch of `tokens` (`1 <= tokens.len <= MAX_BATCH`).
    /// For `S == 1` with `hybrid_moe`, routes directly to the VRAM ReplayGraph + full overlap engine.
    /// For `S > 1` prefill, uses FP8/BF16 Tensor-Core GEMM + Grouped MXFP4 MoE (`TILE_T = 8`).
    pub fn forwardBatch(
        self: *Mistral5Nv,
        tokens: []const u32,
        compute_logits: bool,
        samp_cfg: ?sampler.SampleConfig,
        rng: ?*std.Random.Xoshiro256,
        seen_counts: ?*const std.AutoHashMapUnmanaged(u32, u32),
    ) !StepTiming {
        if (self.isDeviceFaulted()) return error.DeviceFaulted;
        if (self.poisoned) return error.ModelPoisoned;
        if (tokens.len == 0 or tokens.len > MAX_BATCH) return error.InvalidBatchSize;
        if (self.pos + tokens.len > self.max_ctx) return error.ContextOverflow;
        for (tokens) |t| {
            if (t >= VOCAB) return error.TokenOutOfRange;
        }

        if (tokens.len == 1 and compute_logits and self.hybrid_moe and self.cpu_pool != null) {
            return self.forwardDecodeHybrid(tokens[0], samp_cfg, rng, seen_counts);
        }

        const t0 = monoNs();
        const S: u32 = @intCast(tokens.len);
        const pos0: u32 = self.pos;

        const tok_dst = self.ioPtr([MAX_BATCH]u32, self.io_layout.tok_ids);
        for (tokens, 0..) |t, i| tok_dst[i] = t;
        hal.nv_memory.cpuStoreFence();

        // Any failure after dispatch leaves mutated recurrent GDP/conv state -> poison until reset/restore!
        errdefer self.poisoned = true;

        var sink = DispatchSink{ .dev = self.dev };
        const emb_args = kabi.M5EmbedWideArgs{
            .w_addr = self.tok_embeddings,
            .out_bf16 = self.dAddr(self.sl.streams),
            .tok_ids_addr = self.ioAddr(self.io_layout.tok_ids),
            .tok_id = tokens[0],
            .dim = DIM,
            .vocab_size = VOCAB,
            .tile_count = NUM_STREAMS,
        };
        try sink.dispatch(&self.kernels.embed_wide, .{ S, 1, 1 }, .{ 256, 1, 1 }, &emb_args);

        const need_sparse = (pos0 + S > DSA_TOPK);
        const use_grouped = (S >= 4);

        for (0..self.num_layers) |li| {
            const lw = &self.layers[li];
            const d = lw.desc;

            if (d.kind == .gdp_only or d.kind == .gdp_moe or d.kind == .mqa_moe) {
                try self.emitMixer(&sink, lw, S, pos0, 0, need_sparse);
            }

            if (d.kind == .dense_ffn_only) {
                try self.emitDenseFfn(&sink, lw, S);
            } else if (d.kind == .gdp_moe or d.kind == .mqa_moe) {
                const mw = &lw.moe;
                try self.emitMoePre(&sink, lw, S, false);

                // Shared expert
                try self.emitLinear(&sink, self.dAddr(self.sl.x_norm), mw.sh_w1, self.dAddr(self.sl.ffn_mid), 0, MOE_SHARED_INTER, DIM, S, 1);
                try self.emitLinear(&sink, self.dAddr(self.sl.ffn_mid), mw.sh_w2, self.dAddr(self.sl.sh_out), 0, DIM, MOE_SHARED_INTER, S, 0);

                if (use_grouped) {
                    // Grouped MXFP4 MoE Prefill: loads each expert weight ONCE per tile of up to 8 tokens!
                    const grp = kabi.M5MoeGroupArgs{
                        .idx_addr = self.dAddr(self.sl.moe_idx),
                        .tile_expert_addr = self.dAddr(self.sl.tile_expert),
                        .tile_count_addr = self.dAddr(self.sl.tile_count),
                        .tile_sk_addr = self.dAddr(self.sl.tile_sk),
                        .num_tiles_addr = self.dAddr(self.sl.num_tiles),
                        .total_pairs = S * MOE_TOP_K,
                        .max_tiles = MAX_MOE_TILES,
                    };
                    try sink.dispatch(&self.kernels.moe_group, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &grp);

                    const launch_tiles = @min(MAX_MOE_TILES, S * MOE_TOP_K);
                    const w1g = kabi.M5MoeW1GroupedArgs{
                        .x_addr = self.dAddr(self.sl.lat_in),
                        .table_addr = mw.table_va,
                        .tile_expert_addr = self.dAddr(self.sl.tile_expert),
                        .tile_count_addr = self.dAddr(self.sl.tile_count),
                        .tile_sk_addr = self.dAddr(self.sl.tile_sk),
                        .num_tiles_addr = self.dAddr(self.sl.num_tiles),
                        .out_addr = self.dAddr(self.sl.moe_mid),
                        .H = MOE_INTER,
                        .K = MOE_LATENT,
                    };
                    try sink.dispatch(&self.kernels.mxfp4_moe_w1_grouped, .{ MOE_INTER / 4, launch_tiles, 1 }, .{ 128, 1, 1 }, &w1g);

                    const w2g = kabi.M5MoeW2GroupedArgs{
                        .mid_addr = self.dAddr(self.sl.moe_mid),
                        .table_addr = mw.table_va,
                        .tile_expert_addr = self.dAddr(self.sl.tile_expert),
                        .tile_count_addr = self.dAddr(self.sl.tile_count),
                        .tile_sk_addr = self.dAddr(self.sl.tile_sk),
                        .num_tiles_addr = self.dAddr(self.sl.num_tiles),
                        .out_addr = self.dAddr(self.sl.moe_w2_out),
                        .M = MOE_LATENT,
                        .K = MOE_INTER,
                    };
                    try sink.dispatch(&self.kernels.mxfp4_moe_w2_grouped, .{ MOE_LATENT / 4, launch_tiles, 1 }, .{ 128, 1, 1 }, &w2g);

                    const comb = kabi.M5MoeCombineArgs{
                        .moe_out_addr = self.dAddr(self.sl.moe_w2_out),
                        .idx_addr = self.dAddr(self.sl.moe_idx),
                        .rw_addr = self.dAddr(self.sl.moe_w),
                        .out_addr = self.dAddr(self.sl.lat_out),
                        .M = MOE_LATENT,
                        .top_k = MOE_TOP_K,
                    };
                    try sink.dispatch(&self.kernels.moe_combine_s, .{ (MOE_LATENT + 255) / 256, S, 1 }, .{ 256, 1, 1 }, &comb);
                } else {
                    const w1_a = kabi.M5MoeW1TierArgs{
                        .x_addr = self.dAddr(self.sl.lat_in),
                        .table_addr = mw.table_va,
                        .idx_addr = self.dAddr(self.sl.moe_idx),
                        .out_addr = self.dAddr(self.sl.moe_mid),
                        .H = MOE_INTER,
                        .K = MOE_LATENT,
                        .top_k = MOE_TOP_K,
                        .skip_cold = 0,
                    };
                    try sink.dispatch(&self.kernels.mxfp4_moe_w1_tier, .{ MOE_INTER / 4, MOE_TOP_K, S }, .{ 128, 1, 1 }, &w1_a);

                    const w2_a = kabi.M5MoeW2TierArgs{
                        .mid_addr = self.dAddr(self.sl.moe_mid),
                        .table_addr = mw.table_va,
                        .idx_addr = self.dAddr(self.sl.moe_idx),
                        .rw_addr = self.dAddr(self.sl.moe_w),
                        .cpu_out_addr = 0,
                        .out_addr = self.dAddr(self.sl.lat_out),
                        .M = MOE_LATENT,
                        .K = MOE_INTER,
                        .top_k = MOE_TOP_K,
                        .skip_cold = 2, // bit 1 = exact FP32 output
                    };
                    try sink.dispatch(&self.kernels.mxfp4_moe_w2_tier, .{ MOE_LATENT / 4, S, 1 }, .{ 128, 1, 1 }, &w2_a);
                }

                const rn_lat = kabi.M5WideReadNormArgs{
                    .streams_addr = self.dAddr(self.sl.lat_out),
                    .norm1_w_addr = mw.routed_norm,
                    .out1_addr = self.dAddr(self.sl.lat_norm),
                    .eps = NORM_EPS,
                    .dim = MOE_LATENT,
                    .num_streams = 1,
                    .in_f32 = 1,
                };
                try sink.dispatch(&self.kernels.wide_read_norm, .{ S, 1, 1 }, .{ 256, 1, 1 }, &rn_lat);
                try self.emitMoeUpAndWrite(&sink, lw, S);
            }
        }

        if (!compute_logits) {
            try self.dev.nv.compute.chan.wait(sink.last_comp, STEP_TIMEOUT_NS);
            self.pos += S;
            self.total_tokens += S;
            const t1 = monoNs();
            return .{ .token_id = 0, .elapsed_ns = t1 -| t0, .pos_after = self.pos };
        }

        const last_streams_va = self.dAddr(self.sl.streams) + @as(u64, S - 1) * NUM_STREAMS * DIM * 2;
        const rn_out = kabi.M5WideReadNormArgs{
            .streams_addr = last_streams_va,
            .norm1_w_addr = self.output_norm,
            .out1_addr = self.dAddr(self.sl.x_norm),
            .r1_0 = self.readout_read.r[0],
            .r1_1 = self.readout_read.r[1],
            .r1_2 = self.readout_read.r[2],
            .eps = NORM_EPS,
            .dim = DIM,
            .num_streams = NUM_STREAMS,
        };
        try sink.dispatch(&self.kernels.wide_read_norm, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &rn_out);
        try self.emitLinear(&sink, self.dAddr(self.sl.x_norm), self.output_weight, self.dAddr(self.sl.logits_f32), 0, VOCAB, DIM, 1, 2);

        const am0 = kabi.M5ArgmaxF32Args{
            .logits_f32 = self.dAddr(self.sl.logits_f32),
            .part_val_addr = self.dAddr(self.sl.argmax_part_v),
            .part_idx_addr = self.dAddr(self.sl.argmax_part_i),
            .out_tok_addr = self.ioAddr(self.io_layout.out_tok),
            .out_val_addr = self.ioAddr(self.io_layout.out_val),
            .cand_cnt_addr = self.ioAddr(self.io_layout.cand_cnt),
            .vocab_size = VOCAB,
            .phase = 0,
        };
        try sink.dispatch(&self.kernels.argmax_f32, .{ 256, 1, 1 }, .{ 256, 1, 1 }, &am0);
        var am1 = am0;
        am1.phase = 1;
        try sink.dispatch(&self.kernels.argmax_f32, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &am1);

        const want_sample = if (samp_cfg) |cfg| !cfg.isGreedy() else false;
        const can_compact = (self.cand_delta > 0.0) or (want_sample and blk: {
            const cfg = samp_cfg.?;
            break :blk !cfg.hasPenalties() and cfg.top_k >= 1 and cfg.top_k <= sampler.FilteredDist.MAX_CANDS;
        });
        if (can_compact) {
            const delta: f32 = if (self.cand_delta > 0.0)
                self.cand_delta
            else
                @max(8.0, samp_cfg.?.temperature * 12.0);
            const cc = kabi.M5CandCompactF32Args{
                .logits_f32 = self.dAddr(self.sl.logits_f32),
                .out_val_addr = self.ioAddr(self.io_layout.out_val),
                .cand_cnt_addr = self.ioAddr(self.io_layout.cand_cnt),
                .cand_ids_addr = self.ioAddr(self.io_layout.cand_ids),
                .cand_vals_addr = self.ioAddr(self.io_layout.cand_vals),
                .vocab_size = VOCAB,
                .max_cands = MAX_CANDS,
                .delta = delta,
            };
            try sink.dispatch(&self.kernels.cand_compact_f32, .{ 256, 1, 1 }, .{ 256, 1, 1 }, &cc);
        }

        try self.dev.nv.compute.chan.wait(sink.last_comp, STEP_TIMEOUT_NS);
        hal.nv_memory.cpuFullFence();
        self.pos += S;
        self.total_tokens += S;

        var tok = self.ioPtr(u32, self.io_layout.out_tok).*;
        if (want_sample and rng != null) {
            const dist = try self.buildDistForSlot(0, samp_cfg.?, seen_counts);
            if (dist.len > 0) tok = dist.sample(rng.?);
        }

        const t1 = monoNs();
        return .{ .token_id = tok, .elapsed_ns = t1 -| t0, .pos_after = self.pos };
    }

    pub fn prefillTokens(
        self: *Mistral5Nv,
        tokens: []const u32,
        samp_cfg: ?sampler.SampleConfig,
        rng: ?*std.Random.Xoshiro256,
        seen_counts: ?*const std.AutoHashMapUnmanaged(u32, u32),
    ) !StepTiming {
        if (self.isDeviceFaulted()) return error.DeviceFaulted;
        if (self.poisoned) return error.ModelPoisoned;
        if (tokens.len == 0) return error.InvalidBatchSize;
        if (self.pos + tokens.len > self.max_ctx) return error.ContextOverflow;
        for (tokens) |t| {
            if (t >= VOCAB) return error.TokenOutOfRange;
        }
        const t0 = monoNs();
        var off: usize = 0;
        var last_res: StepTiming = .{ .token_id = 0, .elapsed_ns = 0, .pos_after = self.pos };
        while (off < tokens.len) {
            const take = @min(@as(usize, MAX_BATCH), tokens.len - off);
            const is_last = (off + take == tokens.len);
            last_res = try self.forwardBatch(
                tokens[off .. off + take],
                is_last,
                if (is_last) samp_cfg else null,
                if (is_last) rng else null,
                seen_counts,
            );
            off += take;
        }
        const t1 = monoNs();
        last_res.elapsed_ns = t1 -| t0;
        return last_res;
    }

    pub fn decodeOne(
        self: *Mistral5Nv,
        token: u32,
        samp_cfg: ?sampler.SampleConfig,
        rng: ?*std.Random.Xoshiro256,
        seen_counts: ?*const std.AutoHashMapUnmanaged(u32, u32),
    ) !StepTiming {
        const one = [_]u32{token};
        return self.forwardBatch(&one, true, samp_cfg, rng, seen_counts);
    }
};

test "Mistral 5 hybrid_layer_pattern parser matches NemoChonk-Nano-95B checkpoint layout" {
    const pat = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
    var descs: [MAX_LAYER_ENTRIES]LayerDesc = undefined;
    var moe_ids: [MAX_MOE_LAYERS]u32 = undefined;
    const c = try parseHybridPattern(pat, &descs, &moe_ids);
    try std.testing.expectEqual(@as(usize, 44), c.num_layers);
    try std.testing.expectEqual(@as(usize, 32), c.num_gdp);
    try std.testing.expectEqual(@as(usize, 8), c.num_mqa);
    try std.testing.expectEqual(@as(usize, 28), c.num_moe);

    try std.testing.expectEqual(@as(u32, 0), descs[0].st_layer);
    try std.testing.expectEqual(LayerKind.gdp_only, descs[0].kind);
    try std.testing.expectEqual(@as(u32, 1), descs[1].st_layer);
    try std.testing.expectEqual(LayerKind.dense_ffn_only, descs[1].kind);
    try std.testing.expectEqual(@as(u32, 5), descs[5].st_layer);
    try std.testing.expectEqual(LayerKind.mqa_moe, descs[5].kind);
    try std.testing.expectEqual(@as(u32, 7), descs[6].st_layer);
    try std.testing.expectEqual(LayerKind.gdp_moe, descs[6].kind);
    try std.testing.expectEqual(@as(u32, 71), descs[43].st_layer);
    try std.testing.expectEqual(LayerKind.dense_ffn_only, descs[43].kind);
}
