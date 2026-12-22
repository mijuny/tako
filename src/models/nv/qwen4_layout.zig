//! Bare-Metal NVIDIA (`sm_86`/`sm_120`) Qwen4-35B-A3B Types, Kernels, Scratch Layouts & DispatchSink.

const std = @import("std");
const hal = @import("../../hal/device.zig");
const nv_reg = @import("../../kernels/nv/registry.zig");
const kv_archive = @import("../kv_archive.zig");
const q4c = @import("../qwen4_common.zig");

pub const DIM: u32 = q4c.DIM;
pub const HC_COUNT: u32 = q4c.HC_COUNT;
pub const HC_DIM: u32 = q4c.HC_DIM;
pub const HC_LOWRANK: u32 = q4c.HC_LOWRANK;
pub const NUM_LAYERS: usize = q4c.NUM_LAYERS;
pub const NUM_GDN_LAYERS: usize = q4c.NUM_GDN_LAYERS;
pub const NUM_ATTN_LAYERS: usize = q4c.NUM_ATTN_LAYERS;
pub const GDN_NK: u32 = q4c.GDN_NK;
pub const GDN_NV: u32 = q4c.GDN_NV;
pub const GDN_DK: u32 = q4c.GDN_DK;
pub const GDN_DV: u32 = q4c.GDN_DV;
pub const GDN_KEY_DIM: u32 = q4c.GDN_KEY_DIM;
pub const GDN_VAL_DIM: u32 = q4c.GDN_VAL_DIM;
pub const GDN_CONV_DIM: u32 = q4c.GDN_CONV_DIM;
pub const ATTN_NH: u32 = q4c.ATTN_NH;
pub const ATTN_NKV: u32 = q4c.ATTN_NKV;
pub const ATTN_HD: u32 = q4c.ATTN_HD;
pub const ATTN_Q_DIM: u32 = q4c.ATTN_Q_DIM;
pub const ATTN_QG_DIM: u32 = q4c.ATTN_QG_DIM;
pub const ATTN_KV_DIM: u32 = q4c.ATTN_KV_DIM;
pub const NUM_EXPERTS: u32 = q4c.NUM_EXPERTS;
pub const TOP_K: u32 = q4c.TOP_K;
pub const MOE_INTER: u32 = q4c.MOE_INTER;
pub const SHARED_INTER: u32 = q4c.SHARED_INTER;
pub const VOCAB: u32 = q4c.VOCAB;
pub const EOS_TOKEN_ID: u32 = q4c.EOS_TOKEN_ID;
pub const RMS_EPS: f32 = q4c.RMS_EPS;
pub const ROPE_THETA: f32 = q4c.ROPE_THETA;
pub const MAX_BATCH: u32 = q4c.MAX_BATCH;
pub const MTP_SPEC_BATCH: u32 = q4c.MTP_SPEC_BATCH;
pub const MAX_MOE_TILES: u32 = 512;
pub const GEMM_S_MIN: u32 = 16;
pub const MAX_CANDS: u32 = q4c.MAX_CANDS;
pub const MAX_SPLIT_SLOTS: u32 = 2048;
pub const MAX_SUPPORTED_CTX: u32 = 1_048_576;

pub const ExecMode = enum {
    chained,
    flat,
    immediate,
};

pub const InitOptions = struct {
    max_ctx: u32 = 4096,
    kv_q8: bool = true,
    load_mtp: bool = false,
    skip_ple_madvise: bool = false,
    /// Optional pre-packed `.tako` v1 binary cache (verified against `model_dir` fingerprint).
    cache_path: ?[]const u8 = null,
    /// Optional VRAM cap in MiB (`0` = auto; triggers NV-7B tiered MoE when `< 21.5 GiB`).
    vram_budget_mb: u64 = 0,
    /// Enable CPU+GPU Hybrid MoE (VRAM hot experts on GPU || RAM cold experts on AVX2/FMA CPU pool).
    hybrid_moe: bool = false,
    /// Worker thread count for `CpuMoePool` (`0` = auto).
    cpu_threads: usize = 0,
    /// Enable live hardware `DMA_COPY` hot-expert promotion (`Cold -> Loading -> Resident -> Retiring -> Cold`).
    enable_dma_promote: bool = true,
    /// Number of multi-slot compact KV+GDN archive slots (`0` disables archiving).
    kv_archive_slots: usize = kv_archive.DEFAULT_SLOTS,
};

pub const QuantLinear = q4c.QuantLinear;
pub const HcWeights = q4c.HcWeights;
pub const PleWeights = q4c.PleWeights;
pub const PleMmapTable = q4c.PleMmapTable;

pub const LayerWeights = struct {
    is_full_attn: bool,
    has_ple: bool,
    gdn_idx: usize,
    attn_idx: usize,

    attn_hc: HcWeights,
    mlp_hc: HcWeights,

    in_proj_qkv: QuantLinear,
    in_proj_z: QuantLinear,
    in_proj_a: QuantLinear,
    in_proj_b: QuantLinear,
    out_proj_gdn: QuantLinear,
    gdn_conv_w: u64,
    gdn_A_log: u64,
    gdn_dt_bias: u64,
    gdn_norm_w: u64,

    q_proj: QuantLinear,
    k_proj: QuantLinear,
    v_proj: QuantLinear,
    o_proj: QuantLinear,
    q_norm: u64,
    k_norm: u64,

    router_w: u64,
    sw_gate: QuantLinear,
    sw_up: QuantLinear,
    sw_down: QuantLinear,
    expert_table_va: u64 = 0,
    tier_layer_idx: u16 = 0,
    sh_gate: QuantLinear,
    sh_up: QuantLinear,
    sh_down: QuantLinear,
    sh_expert_gate: QuantLinear,
};

pub const MtpWeights = struct {
    pre_fc_norm_embedding: u64,
    pre_fc_norm_hidden: u64,
    fc_embedding: QuantLinear,
    fc_hidden: QuantLinear,
    layer: LayerWeights,
    final_mixer: HcWeights,
};

pub const Qwen4Kernels = struct {
    embed_affine8: hal.nv_compute.LoadedKernel = .{},
    qmm_affine8: hal.nv_compute.LoadedKernel = .{},
    qmm_affine8_s2: hal.nv_compute.LoadedKernel = .{},
    ple_gate: hal.nv_compute.LoadedKernel = .{},
    ple_conv: hal.nv_compute.LoadedKernel = .{},
    hc_norm_down: hal.nv_compute.LoadedKernel = .{},
    hc_norm_down_d: hal.nv_compute.LoadedKernel = .{},
    hc_norm_down_s2_d: hal.nv_compute.LoadedKernel = .{},
    hc_fuse: hal.nv_compute.LoadedKernel = .{},
    hc_up_s2: hal.nv_compute.LoadedKernel = .{},
    gdn_conv: hal.nv_compute.LoadedKernel = .{},
    gdn_delta: hal.nv_compute.LoadedKernel = .{},
    rmsnorm_gated: hal.nv_compute.LoadedKernel = .{},
    attn_qk_rope: hal.nv_compute.LoadedKernel = .{},
    attn_sdpa: hal.nv_compute.LoadedKernel = .{},
    attn_qk_rope_q8: hal.nv_compute.LoadedKernel = .{},
    attn_sdpa_q8: hal.nv_compute.LoadedKernel = .{},
    moe_router: hal.nv_compute.LoadedKernel = .{},
    sh_gate_up: hal.nv_compute.LoadedKernel = .{},
    sh_gate_up_s2: hal.nv_compute.LoadedKernel = .{},
    moe_gate_up: hal.nv_compute.LoadedKernel = .{},
    moe_gate_up_s2: hal.nv_compute.LoadedKernel = .{},
    moe_down_fused: hal.nv_compute.LoadedKernel = .{},
    moe_down_fused_s2: hal.nv_compute.LoadedKernel = .{},
    qmm_affine6: hal.nv_compute.LoadedKernel = .{},
    qmm_affine6_s1: hal.nv_compute.LoadedKernel = .{},
    qmm_affine6_s2: hal.nv_compute.LoadedKernel = .{},
    argmax_fast: hal.nv_compute.LoadedKernel = .{},
    mtp_prep: hal.nv_compute.LoadedKernel = .{},
    cand_compact: hal.nv_compute.LoadedKernel = .{},
    qmm_affine8_gemm: hal.nv_compute.LoadedKernel = .{},
    sh_gate_up_gemm: hal.nv_compute.LoadedKernel = .{},
    moe_router_gemm: hal.nv_compute.LoadedKernel = .{},
    moe_group: hal.nv_compute.LoadedKernel = .{},
    moe_gate_up_gemm: hal.nv_compute.LoadedKernel = .{},
    moe_down_gemm: hal.nv_compute.LoadedKernel = .{},
    moe_combine_s: hal.nv_compute.LoadedKernel = .{},
    moe_gate_up_tier: hal.nv_compute.LoadedKernel = .{},
    moe_down_fused_tier: hal.nv_compute.LoadedKernel = .{},
    attn_prefill_q8: hal.nv_compute.LoadedKernel = .{},
    attn_prefill_bf16: hal.nv_compute.LoadedKernel = .{},

    pub fn loadAll(dev: *hal.Device) !Qwen4Kernels {
        return nv_reg.loadKernelStruct(Qwen4Kernels, "qwen4_", dev);
    }

    pub fn unloadAllChecked(self: *Qwen4Kernels, dev: *hal.Device) !void {
        return nv_reg.unloadKernelStructChecked(self, dev);
    }

    pub fn unloadAll(self: *Qwen4Kernels, dev: *hal.Device) void {
        nv_reg.unloadKernelStruct(self, dev);
    }
};

pub const IoLayout = struct {
    tok_ids: u64, // u32 [MAX_BATCH]
    step_ctrl: u64, // u32 [64]: +0=trunk_pos, +64B(u32[16])=mtp_pos_qk, +128B(u32[32])=mtp_pos_sdpa
    ple_emb: u64, // bf16 [MAX_BATCH, 2048]
    out_tok: u64, // u32 [MAX_BATCH]
    out_val: u64, // f32 [MAX_BATCH]
    mtp_draft_toks: u64, // u32 [MAX_BATCH]
    cand_delta: u64, // f32 [1]: dynamic delta (<=0 skips cand_compact)
    cand_cnt: u64, // u32 [2]
    cand_ids: u64, // u32 [2 * MAX_CANDS]
    cand_vals: u64, // f32 [2 * MAX_CANDS]
    tier_top8_all: u64, // u32 [NUM_LAYERS * TOP_K] (1280 B routing telemetry for DMA_COPY promotion)
    hybrid_mixed: u64, // bf16 [DIM] (4 KiB activation for CPU SIMD cold experts)
    hybrid_idx: u64, // u32 [TOP_K] (32 B)
    hybrid_w: u64, // f32 [TOP_K] (32 B)
    hybrid_cpu_out: u64, // f32 [DIM] (8 KiB CPU cold-expert weighted sum)
    total_size: u64,

    pub fn compute() IoLayout {
        var off: u64 = 0;
        const alloc = struct {
            fn next(cur: *u64, bytes: u64) u64 {
                const start = cur.*;
                cur.* = (start + bytes + 255) & ~@as(u64, 255);
                return start;
            }
        }.next;
        var l: IoLayout = undefined;
        l.tok_ids = alloc(&off, MAX_BATCH * 4);
        l.step_ctrl = alloc(&off, 256);
        l.ple_emb = alloc(&off, MAX_BATCH * DIM * 2);
        l.out_tok = alloc(&off, MAX_BATCH * 4);
        l.out_val = alloc(&off, MAX_BATCH * 4);
        l.mtp_draft_toks = alloc(&off, MAX_BATCH * 4);
        l.cand_delta = alloc(&off, 64);
        l.cand_cnt = alloc(&off, 2 * 4);
        l.cand_ids = alloc(&off, 2 * MAX_CANDS * 4);
        l.cand_vals = alloc(&off, 2 * MAX_CANDS * 4);
        l.tier_top8_all = alloc(&off, NUM_LAYERS * TOP_K * 4);
        l.hybrid_mixed = alloc(&off, DIM * 2);
        l.hybrid_idx = alloc(&off, TOP_K * 4);
        l.hybrid_w = alloc(&off, TOP_K * 4);
        l.hybrid_cpu_out = alloc(&off, DIM * 4);
        l.total_size = off;
        return l;
    }
};

pub const VramScratchLayout = struct {
    hyper: u64,
    hc_normed: u64,
    hc_down_act: u64,
    hc_inject: u64,
    mixed: u64,
    block_out: u64,

    ple_emb_vram: u64,
    ple_key: u64,
    ple_val: u64,
    ple_gated: u64,
    ple_conv_in: u64,
    ple_conv_state: u64,
    ple_conv_hist: u64,

    gdn_qkv: u64,
    gdn_qkv_silu: u64,
    gdn_z: u64,
    gdn_a: u64,
    gdn_b: u64,
    gdn_y: u64,
    gdn_norm_out: u64,
    gdn_sync: u64,

    attn_qg: u64,
    attn_q: u64,
    attn_k: u64,
    attn_v: u64,
    attn_out: u64,
    attn_split: u64,

    router_logits: u64,
    router_sync: u64,
    top8_idx: u64,
    top8_w: u64,
    moe_mid: u64,
    moe_out: u64,
    moe_tile_expert: u64,
    moe_tile_count: u64,
    moe_tile_sk: u64,
    moe_num_tiles: u64,
    sh_mid: u64,
    sh_out: u64,
    sh_egate: u64,

    mtp_hidden_in: u64,
    mtp_prev_tail: u64,
    mtp_own_hidden: u64,
    mtp_spec_toks: u64,

    logits_bf16: u64, // 2 * VOCAB * 2 (trunk S=1 or S=2 logits; preserved intact across MTP!)
    mtp_logits_bf16: u64, // 1 * VOCAB * 2 (dedicated MTP draft logits)
    argmax_part_val: u64, // 2 * 64 * 4
    argmax_part_idx: u64, // 2 * 64 * 4
    total_size: u64,

    pub fn compute() VramScratchLayout {
        const B: u64 = MAX_BATCH;
        var off: u64 = 0;
        const alloc = struct {
            fn next(cur: *u64, bytes: u64) u64 {
                const start = cur.*;
                cur.* = (start + bytes + 255) & ~@as(u64, 255);
                return start;
            }
        }.next;
        var l: VramScratchLayout = undefined;
        l.hyper = alloc(&off, B * HC_DIM * 2);
        l.hc_normed = alloc(&off, B * HC_DIM * 2);
        l.hc_down_act = alloc(&off, B * HC_LOWRANK * 2);
        l.hc_inject = alloc(&off, B * HC_COUNT * 4);
        l.mixed = alloc(&off, B * DIM * 2);
        l.block_out = alloc(&off, B * DIM * 2);

        l.ple_emb_vram = alloc(&off, B * DIM * 2);
        l.ple_key = alloc(&off, B * HC_DIM * 2);
        l.ple_val = alloc(&off, B * DIM * 2);
        l.ple_gated = alloc(&off, B * HC_DIM * 2);
        l.ple_conv_in = alloc(&off, B * HC_DIM * 2);
        l.ple_conv_state = alloc(&off, 9 * HC_DIM * 2);
        l.ple_conv_hist = alloc(&off, (9 + B) * HC_DIM * 2);

        l.gdn_qkv = alloc(&off, B * GDN_CONV_DIM * 2);
        l.gdn_qkv_silu = alloc(&off, B * GDN_CONV_DIM * 2);
        l.gdn_z = alloc(&off, B * GDN_VAL_DIM * 2);
        l.gdn_a = alloc(&off, B * GDN_NV * 2);
        l.gdn_b = alloc(&off, B * GDN_NV * 2);
        l.gdn_y = alloc(&off, B * GDN_VAL_DIM * 2);
        l.gdn_norm_out = alloc(&off, B * GDN_VAL_DIM * 2);
        l.gdn_sync = alloc(&off, 1024 + B * GDN_NV * 8 * 4);

        l.attn_qg = alloc(&off, B * ATTN_QG_DIM * 2);
        l.attn_q = alloc(&off, B * ATTN_Q_DIM * 2);
        l.attn_k = alloc(&off, B * ATTN_KV_DIM * 2);
        l.attn_v = alloc(&off, B * ATTN_KV_DIM * 2);
        l.attn_out = alloc(&off, B * ATTN_Q_DIM * 2);
        l.attn_split = alloc(&off, @as(u64, MAX_SPLIT_SLOTS) * ATTN_NH * 260 * 4);

        l.router_logits = alloc(&off, B * NUM_EXPERTS * 4);
        l.router_sync = alloc(&off, B * 128);
        l.top8_idx = alloc(&off, B * TOP_K * 4);
        l.top8_w = alloc(&off, B * TOP_K * 4);
        l.moe_mid = alloc(&off, B * TOP_K * MOE_INTER * 2);
        l.moe_out = alloc(&off, B * TOP_K * DIM * 2);
        l.moe_tile_expert = alloc(&off, @as(u64, MAX_MOE_TILES) * 4);
        l.moe_tile_count = alloc(&off, @as(u64, MAX_MOE_TILES) * 4);
        l.moe_tile_sk = alloc(&off, @as(u64, MAX_MOE_TILES) * 16 * 4);
        l.moe_num_tiles = alloc(&off, 32);
        l.sh_mid = alloc(&off, B * SHARED_INTER * 2);
        l.sh_out = alloc(&off, B * DIM * 2);
        l.sh_egate = alloc(&off, B * 2);

        l.mtp_hidden_in = alloc(&off, B * HC_DIM * 2);
        l.mtp_prev_tail = alloc(&off, HC_DIM * 2);
        l.mtp_own_hidden = alloc(&off, HC_DIM * 2);
        l.mtp_spec_toks = alloc(&off, B * 4);

        l.logits_bf16 = alloc(&off, 2 * VOCAB * 2);
        l.mtp_logits_bf16 = alloc(&off, VOCAB * 2);
        l.argmax_part_val = alloc(&off, 2 * 64 * 4);
        l.argmax_part_idx = alloc(&off, 2 * 64 * 4);
        l.total_size = off;
        return l;
    }
};

pub const GdnCacheEntry = struct {
    conv_addr: u64,
    hist_addr: u64,
    spec_qkv_addr: u64,
    spec_a_addr: u64,
    spec_b_addr: u64,
    state_off: u64, // offset inside one bank of gdn_state_slab
};

pub const AttnCacheEntry = struct {
    k_addr: u64,
    v_addr: u64,
    k_scale_addr: u64,
    v_scale_addr: u64,
    kv_stride: u32,
};

const shouldFoldOne = q4c.shouldFoldOne;

pub fn shouldKeepHostOnly(name: []const u8) bool {
    return std.mem.indexOf(u8, name, ".ple.ple_embedding.") != null;
}

pub fn shouldKeepHostOnlyTiered(name: []const u8) bool {
    return std.mem.indexOf(u8, name, ".ple.ple_embedding.") != null or
        std.mem.indexOf(u8, name, ".embed_tokens.") != null;
}

pub fn zeroVramBuf(dev: *hal.Device, dst: *hal.buffer.Buffer, zero_stg: *hal.buffer.Buffer, off: u64, len: u64) !void {
    const chunk = zero_stg.requested_size;
    var pos: u64 = 0;
    while (pos < len) {
        const take = @min(len - pos, chunk);
        try dev.copySync(dst, off + pos, zero_stg, 0, take, 10_000_000_000);
        pos += take;
    }
}

pub const StepResult = q4c.StepResult;
pub const VerifyDraftResult = q4c.VerifyDraftResult;

pub const DispatchSink = struct {
    target: union(enum) {
        graph: *hal.nv_replay.NvReplayGraph,
        immediate: *hal.Device,
    },
    count: u32 = 0,

    pub fn dispatch(self: *DispatchSink, kern: *const hal.nv_compute.LoadedKernel, grid: [3]u32, block: [3]u32, args_ptr: anytype) !void {
        const args_bytes = std.mem.asBytes(args_ptr);
        switch (self.target) {
            .graph => |g| {
                _ = try g.addDispatch(kern, grid, block, args_bytes, 0);
            },
            .immediate => |dev| {
                dev.dispatchSync(kern, grid, block, args_bytes, 0, 10_000_000_000) catch |e| {
                    std.debug.print("  [IMMEDIATE FAULT] dispatch #{d} grid=({d},{d},{d}) block=({d},{d},{d}) err={s}\n", .{
                        self.count, grid[0], grid[1], grid[2], block[0], block[1], block[2], @errorName(e),
                    });
                    return e;
                };
            },
        }
        self.count += 1;
    }

    pub fn barrier(self: *DispatchSink) void {
        switch (self.target) {
            .graph => |g| g.addBarrier(),
            .immediate => {},
        }
    }

    pub fn sysBarrier(self: *DispatchSink) void {
        switch (self.target) {
            .graph => |g| g.addSysBarrier(),
            .immediate => {},
        }
    }
};
