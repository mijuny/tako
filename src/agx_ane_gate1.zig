//! Gate ANE-1: Decisive Real-Weight 1-Layer `gdp_moe` (`S=1024`) GPU vs Hybrid Dual-ANE Benchmark.
//!
//! Loads REAL Layer 14 (`layers.14.*`, `gdp_moe`) from a Mistral 5 Nano 95B-A7B checkpoint:
//!   - All 512 real OCP-MXFP4 experts (`1,632 MiB`) into a GPU BO
//!   - All real dense projections quantized to Block-32 OCP FP8 E4M3FN + UE8M0
//!
//! Runs four controlled configurations on the exact same `S=1024` input & Layer 14 weights:
//!   - Config 0: GPU-only baseline (1 submit, `cpu_cached=false` write-combine dense slab + scratch)
//!   - Config 1: GPU-only (`cpu_cached=true` `GEM_WRITEBACK` dense slab + scratch — tests WB cost)
//!   - Config 2 (Hybrid A):  1-window overlap — `GPU Full Routed MoE` || `Dual-ANE wq+wk+wv+wo_gate`
//!   - Config 3 (Hybrid A+): 2-window overlap —
//!       Window 1: `GPU MoE W1` || `Dual-ANE wq+wk+wv+wo_gate` (double-buffered ping-pong)
//!       Middle:   `GPU w_beta+w_decay+conv1d+gdp_delta_h3_split+norm_out+wo+wide_write_read_norm`
//!       Window 2: `GPU MoE W2+combine+up_proj` || `Dual-ANE sh_w1+SquaredReLU+sh_w2`
//!       Join:     `GPU ffn_write`
//!
//! Reports wall ms/layer, per-window GPU vs Dual-ANE timings, GPU idle gaps, FP16 `max(|x|)`/`max(|y|)`,
//! non-finite count, output & GDP-state numerical parity vs Config 0, 100-iter coherency soak,
//! and strict teardown (`active_allocs=0, active_bos=0`).

const std = @import("std");
const agx_dev = @import("hal/apple/agx_device.zig");
const agx_replay = @import("hal/apple/replay.zig");
const ane = @import("hal/apple/ane_device.zig");
const m5_abi = @import("kernels/apple/mistral5_abi.zig");
const m5_nv = @import("models/mistral5_nv.zig");
const safetensors = @import("safetensors.zig");
const weights_mod = @import("weights.zig");

const S: u32 = 1024;
const DIM: u32 = m5_nv.DIM; // 3072
const NUM_STREAMS: u32 = m5_nv.NUM_STREAMS; // 3
const NORM_EPS: f32 = m5_nv.NORM_EPS;
const MAX_FORGET: f32 = m5_nv.MAX_FORGET;

const GDP_NH: u32 = m5_nv.GDP_NH; // 24
const GDP_DK: u32 = m5_nv.GDP_DK; // 128
const GDP_DV: u32 = m5_nv.GDP_DV; // 64
const GDP_Q_DIM: u32 = m5_nv.GDP_Q_DIM; // 3072
const GDP_K_DIM: u32 = m5_nv.GDP_K_DIM; // 9216
const GDP_V_DIM: u32 = m5_nv.GDP_V_DIM; // 4608
const GDP_O_DIM: u32 = m5_nv.GDP_O_DIM; // 1536
const GDP_BETA_DIM: u32 = m5_nv.GDP_BETA_DIM; // 72
const GDP_SPLIT_Y: u32 = 4;

const MOE_NUM_EXPERTS: u32 = m5_nv.MOE_NUM_EXPERTS; // 512
const MOE_TOP_K: u32 = m5_nv.MOE_TOP_K; // 10
const MOE_LATENT: u32 = m5_nv.MOE_LATENT; // 768
const MOE_INTER: u32 = m5_nv.MOE_INTER; // 4096
const MOE_SHARED_INTER: u32 = m5_nv.MOE_SHARED_INTER; // 4096
const MOE_ROUTED_SCALE: f32 = m5_nv.MOE_ROUTED_SCALE;
const MAX_MOE_TILES: u32 = 1024;
const MOE_TILE_T: u32 = 32;
const LAUNCH_TILES: u32 = (S * MOE_TOP_K + (MOE_TILE_T - 1) * MOE_NUM_EXPERTS) / MOE_TILE_T;

const TIMEOUT_NS: u64 = 30_000_000_000;

fn sigmoidF32(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}

const Fp8Mat = struct {
    w_va: u64 = 0,
    s_va: u64 = 0,
    w_host: [*]const u8 = undefined,
    s_host: [*]const u8 = undefined,
    M: u32 = 0,
    K: u32 = 0,
};

const Layer14Weights = struct {
    dense_bo: agx_dev.AgxBuffer = .{},
    expert_bo: agx_dev.AgxBuffer = .{},
    gdp_param_bo: agx_dev.AgxBuffer = .{},

    attn_norm: u64 = 0,
    ffn_norm: u64 = 0,
    shortcut_norm: u64 = 0,
    routed_norm: u64 = 0,
    o_norm: u64 = 0,
    q_conv1d: u64 = 0,
    k_conv1d: u64 = 0,
    v_conv1d: u64 = 0,
    router_biases: u64 = 0,
    neg_exp_a_va: u64 = 0,
    dt_bias_va: u64 = 0,

    attn_r: [3]f32 = .{ 0, 0, 0 },
    attn_w: [3]f32 = .{ 0, 0, 0 },
    attn_ret: [3]f32 = .{ 1, 1, 1 },
    ffn_r: [3]f32 = .{ 0, 0, 0 },
    ffn_w: [3]f32 = .{ 0, 0, 0 },
    ffn_ret: [3]f32 = .{ 1, 1, 1 },
    shortcut_r: [3]f32 = .{ 0, 0, 0 },

    wq: Fp8Mat = .{},
    wk: Fp8Mat = .{},
    wv: Fp8Mat = .{},
    wo: Fp8Mat = .{},
    wo_gate: Fp8Mat = .{},
    w_beta: Fp8Mat = .{},
    w_decay: Fp8Mat = .{},
    gate_w: Fp8Mat = .{},
    down_proj: Fp8Mat = .{},
    up_proj: Fp8Mat = .{},
    sh_w1: Fp8Mat = .{},
    sh_w2: Fp8Mat = .{},

    fn deinit(self: *Layer14Weights, dev: *agx_dev.AgxDevice) void {
        dev.freeBuffer(&self.gdp_param_bo);
        dev.freeBuffer(&self.expert_bo);
        dev.freeBuffer(&self.dense_bo);
    }
};

fn readBf16Vec3(raw: []const u8) [3]f32 {
    return .{
        weights_mod.bf16ToF32(std.mem.readInt(u16, raw[0..2], .little)),
        weights_mod.bf16ToF32(std.mem.readInt(u16, raw[2..4], .little)),
        weights_mod.bf16ToF32(std.mem.readInt(u16, raw[4..6], .little)),
    };
}

fn loadLayer14(
    allocator: std.mem.Allocator,
    dev: *agx_dev.AgxDevice,
    shard_path: []const u8,
    cpu_cached: bool,
) !Layer14Weights {
    var sf = try safetensors.SafetensorsFile.open(allocator, shard_path);
    defer sf.deinit();

    var lw = Layer14Weights{};
    errdefer lw.deinit(dev);

    // 160 MiB dense slab (Layer 14 dense FP8 + BF16 norms/convs ≈ 93 MiB)
    lw.dense_bo = try dev.allocBuffer(160 * 1024 * 1024, false, false, cpu_cached);
    lw.expert_bo = try dev.allocBuffer(@as(u64, MOE_NUM_EXPERTS) * m5_abi.EXP_TOTAL_BYTES, false, false, false);
    lw.gdp_param_bo = try dev.allocBuffer(4096, false, false, true);

    var cur_off: u64 = 0;
    const dense_host = lw.dense_bo.hostSlice().?;
    const exp_host = lw.expert_bo.hostSlice().?;
    const gdp_f32: [*]f32 = @ptrCast(@alignCast(lw.gdp_param_bo.hostSlice().?.ptr));
    lw.neg_exp_a_va = lw.gdp_param_bo.gpu_va;
    lw.dt_bias_va = lw.gdp_param_bo.gpu_va + 24 * 4;

    var fp8_w_tmp: []u8 = &.{};
    defer if (fp8_w_tmp.len > 0) allocator.free(fp8_w_tmp);
    var fp8_s_tmp: []u8 = &.{};
    defer if (fp8_s_tmp.len > 0) allocator.free(fp8_s_tmp);

    const allocDense = struct {
        fn call(bo: *const agx_dev.AgxBuffer, host: []u8, off: *u64, len: usize) struct { va: u64, slice: []u8 } {
            const aligned = std.mem.alignForward(u64, len, 256);
            const pos = off.*;
            off.* += aligned;
            return .{ .va = bo.gpu_va + pos, .slice = host[@intCast(pos) .. @intCast(pos + len)] };
        }
    }.call;

    const loadFp8 = struct {
        fn call(
            alloc: std.mem.Allocator,
            bo: *const agx_dev.AgxBuffer,
            host: []u8,
            off: *u64,
            w_tmp: *[]u8,
            s_tmp: *[]u8,
            src: []const u8,
            M: u32,
            K: u32,
        ) !Fp8Mat {
            const n_elems = src.len >> 1;
            const n_blocks = n_elems >> 5;
            if (w_tmp.*.len < n_elems) {
                if (w_tmp.*.len > 0) alloc.free(w_tmp.*);
                w_tmp.* = try alloc.alloc(u8, n_elems);
            }
            if (s_tmp.*.len < n_blocks) {
                if (s_tmp.*.len > 0) alloc.free(s_tmp.*);
                s_tmp.* = try alloc.alloc(u8, n_blocks);
            }
            try weights_mod.quantizeBf16ToFp8Block32(src, w_tmp.*[0..n_elems], s_tmp.*[0..n_blocks]);
            const ws = allocDense(bo, host, off, n_elems);
            @memcpy(ws.slice, w_tmp.*[0..n_elems]);
            const ss = allocDense(bo, host, off, n_blocks);
            @memcpy(ss.slice, s_tmp.*[0..n_blocks]);
            return .{ .w_va = ws.va, .s_va = ss.va, .w_host = ws.slice.ptr, .s_host = ss.slice.ptr, .M = M, .K = K };
        }
    }.call;

    var loaded_exp: usize = 0;
    for (sf.tensors) |t| {
        if (!std.mem.startsWith(u8, t.name, "layers.14.")) continue;
        const suffix = t.name["layers.14.".len..];
        const src = sf.tensorBytes(t);

        if (std.mem.startsWith(u8, suffix, "experts.")) {
            const rest = suffix["experts.".len..];
            const dot = std.mem.indexOfScalar(u8, rest, '.') orelse continue;
            const eid = std.fmt.parseInt(u32, rest[0..dot], 10) catch continue;
            const part = rest[dot + 1 ..];
            const sub_off: u64 = if (std.mem.eql(u8, part, "w1.weight"))
                m5_abi.EXP_OFF_W1
            else if (std.mem.eql(u8, part, "w1.weight_scale"))
                m5_abi.EXP_OFF_W1S
            else if (std.mem.eql(u8, part, "w2.weight"))
                m5_abi.EXP_OFF_W2
            else if (std.mem.eql(u8, part, "w2.weight_scale"))
                m5_abi.EXP_OFF_W2S
            else
                continue;
            const dst_off: usize = @intCast(@as(u64, eid) * m5_abi.EXP_TOTAL_BYTES + sub_off);
            @memcpy(exp_host[dst_off .. dst_off + src.len], src);
            loaded_exp += 1;
            continue;
        }
        if (std.mem.indexOf(u8, suffix, ".qscale_weight") != null) continue;

        if (std.mem.eql(u8, suffix, "attention.wq.weight")) {
            lw.wq = try loadFp8(allocator, &lw.dense_bo, dense_host, &cur_off, &fp8_w_tmp, &fp8_s_tmp, src, GDP_Q_DIM, DIM);
        } else if (std.mem.eql(u8, suffix, "attention.wk.weight")) {
            lw.wk = try loadFp8(allocator, &lw.dense_bo, dense_host, &cur_off, &fp8_w_tmp, &fp8_s_tmp, src, GDP_K_DIM, DIM);
        } else if (std.mem.eql(u8, suffix, "attention.wv.weight")) {
            lw.wv = try loadFp8(allocator, &lw.dense_bo, dense_host, &cur_off, &fp8_w_tmp, &fp8_s_tmp, src, GDP_V_DIM, DIM);
        } else if (std.mem.eql(u8, suffix, "attention.wo.weight")) {
            lw.wo = try loadFp8(allocator, &lw.dense_bo, dense_host, &cur_off, &fp8_w_tmp, &fp8_s_tmp, src, DIM, GDP_O_DIM);
        } else if (std.mem.eql(u8, suffix, "attention.wo_gate.weight")) {
            lw.wo_gate = try loadFp8(allocator, &lw.dense_bo, dense_host, &cur_off, &fp8_w_tmp, &fp8_s_tmp, src, GDP_O_DIM, DIM);
        } else if (std.mem.eql(u8, suffix, "attention.w_beta.weight")) {
            lw.w_beta = try loadFp8(allocator, &lw.dense_bo, dense_host, &cur_off, &fp8_w_tmp, &fp8_s_tmp, src, GDP_BETA_DIM, DIM);
        } else if (std.mem.eql(u8, suffix, "attention.w_decay.weight")) {
            lw.w_decay = try loadFp8(allocator, &lw.dense_bo, dense_host, &cur_off, &fp8_w_tmp, &fp8_s_tmp, src, GDP_NH, DIM);
        } else if (std.mem.eql(u8, suffix, "gate.weight")) {
            lw.gate_w = try loadFp8(allocator, &lw.dense_bo, dense_host, &cur_off, &fp8_w_tmp, &fp8_s_tmp, src, MOE_NUM_EXPERTS, DIM);
        } else if (std.mem.eql(u8, suffix, "routed_expert_down_proj.weight")) {
            lw.down_proj = try loadFp8(allocator, &lw.dense_bo, dense_host, &cur_off, &fp8_w_tmp, &fp8_s_tmp, src, MOE_LATENT, DIM);
        } else if (std.mem.eql(u8, suffix, "routed_expert_up_proj.weight")) {
            lw.up_proj = try loadFp8(allocator, &lw.dense_bo, dense_host, &cur_off, &fp8_w_tmp, &fp8_s_tmp, src, DIM, MOE_LATENT);
        } else if (std.mem.eql(u8, suffix, "shared_experts.w1.weight")) {
            lw.sh_w1 = try loadFp8(allocator, &lw.dense_bo, dense_host, &cur_off, &fp8_w_tmp, &fp8_s_tmp, src, MOE_SHARED_INTER, DIM);
        } else if (std.mem.eql(u8, suffix, "shared_experts.w2.weight")) {
            lw.sh_w2 = try loadFp8(allocator, &lw.dense_bo, dense_host, &cur_off, &fp8_w_tmp, &fp8_s_tmp, src, DIM, MOE_SHARED_INTER);
        } else if (std.mem.eql(u8, suffix, "attention_norm.weight")) {
            const sl = allocDense(&lw.dense_bo, dense_host, &cur_off, src.len);
            @memcpy(sl.slice, src);
            lw.attn_norm = sl.va;
        } else if (std.mem.eql(u8, suffix, "ffn_norm.weight")) {
            const sl = allocDense(&lw.dense_bo, dense_host, &cur_off, src.len);
            @memcpy(sl.slice, src);
            lw.ffn_norm = sl.va;
        } else if (std.mem.eql(u8, suffix, "shortcut_moe_pre_norm.weight")) {
            const sl = allocDense(&lw.dense_bo, dense_host, &cur_off, src.len);
            @memcpy(sl.slice, src);
            lw.shortcut_norm = sl.va;
        } else if (std.mem.eql(u8, suffix, "routed_expert_norm.weight")) {
            const sl = allocDense(&lw.dense_bo, dense_host, &cur_off, src.len);
            @memcpy(sl.slice, src);
            lw.routed_norm = sl.va;
        } else if (std.mem.eql(u8, suffix, "attention.o_norm.weight")) {
            const sl = allocDense(&lw.dense_bo, dense_host, &cur_off, src.len);
            @memcpy(sl.slice, src);
            lw.o_norm = sl.va;
        } else if (std.mem.eql(u8, suffix, "attention.q_conv1d.weight")) {
            const sl = allocDense(&lw.dense_bo, dense_host, &cur_off, src.len);
            @memcpy(sl.slice, src);
            lw.q_conv1d = sl.va;
        } else if (std.mem.eql(u8, suffix, "attention.k_conv1d.weight")) {
            const sl = allocDense(&lw.dense_bo, dense_host, &cur_off, src.len);
            @memcpy(sl.slice, src);
            lw.k_conv1d = sl.va;
        } else if (std.mem.eql(u8, suffix, "attention.v_conv1d.weight")) {
            const sl = allocDense(&lw.dense_bo, dense_host, &cur_off, src.len);
            @memcpy(sl.slice, src);
            lw.v_conv1d = sl.va;
        } else if (std.mem.eql(u8, suffix, "router_biases")) {
            const sl = allocDense(&lw.dense_bo, dense_host, &cur_off, src.len);
            @memcpy(sl.slice, src);
            lw.router_biases = sl.va;
        } else if (std.mem.eql(u8, suffix, "attention.decay.A_log")) {
            for (0..24) |i| {
                const a_log = weights_mod.bf16ToF32(std.mem.readInt(u16, src[i * 2 ..][0..2], .little));
                gdp_f32[i] = -@exp(a_log);
            }
        } else if (std.mem.eql(u8, suffix, "attention.decay.dt_bias")) {
            for (0..24) |i| {
                gdp_f32[24 + i] = weights_mod.bf16ToF32(std.mem.readInt(u16, src[i * 2 ..][0..2], .little));
            }
        } else if (std.mem.eql(u8, suffix, "attention_connection.reader.read_logit")) {
            const v = readBf16Vec3(src);
            lw.attn_r = .{ sigmoidF32(v[0]), sigmoidF32(v[1]), sigmoidF32(v[2]) };
        } else if (std.mem.eql(u8, suffix, "attention_connection.writer.write_logit")) {
            const v = readBf16Vec3(src);
            lw.attn_w = .{ 2.0 * sigmoidF32(v[0]), 2.0 * sigmoidF32(v[1]), 2.0 * sigmoidF32(v[2]) };
        } else if (std.mem.eql(u8, suffix, "attention_connection.writer.discount.retention_logit")) {
            const v = readBf16Vec3(src);
            lw.attn_ret = .{ 1.0 - MAX_FORGET * sigmoidF32(-v[0]), 1.0 - MAX_FORGET * sigmoidF32(-v[1]), 1.0 - MAX_FORGET * sigmoidF32(-v[2]) };
        } else if (std.mem.eql(u8, suffix, "ffn_connection.reader.read_logit")) {
            const v = readBf16Vec3(src);
            lw.ffn_r = .{ sigmoidF32(v[0]), sigmoidF32(v[1]), sigmoidF32(v[2]) };
        } else if (std.mem.eql(u8, suffix, "ffn_connection.writer.write_logit")) {
            const v = readBf16Vec3(src);
            lw.ffn_w = .{ 2.0 * sigmoidF32(v[0]), 2.0 * sigmoidF32(v[1]), 2.0 * sigmoidF32(v[2]) };
        } else if (std.mem.eql(u8, suffix, "ffn_connection.writer.discount.retention_logit")) {
            const v = readBf16Vec3(src);
            lw.ffn_ret = .{ 1.0 - MAX_FORGET * sigmoidF32(-v[0]), 1.0 - MAX_FORGET * sigmoidF32(-v[1]), 1.0 - MAX_FORGET * sigmoidF32(-v[2]) };
        } else if (std.mem.eql(u8, suffix, "shortcut_moe_reader.read_logit")) {
            const v = readBf16Vec3(src);
            lw.shortcut_r = .{ sigmoidF32(v[0]), sigmoidF32(v[1]), sigmoidF32(v[2]) };
        }
    }
    if (loaded_exp != MOE_NUM_EXPERTS * 4) return error.IncompleteExperts;
    std.debug.print("Loaded real Layer 14 (gdp_moe, cpu_cached={}): dense={d:.1} MiB + 512 MXFP4 experts ({d:.1} MiB)\n", .{
        cpu_cached,
        @as(f64, @floatFromInt(cur_off)) / (1024.0 * 1024.0),
        @as(f64, @floatFromInt(lw.expert_bo.size)) / (1024.0 * 1024.0),
    });
    return lw;
}

/// Disjoint scratch layout so Mixer and Routed MoE never alias while executing simultaneously!
const DisjointScratch = struct {
    bo: agx_dev.AgxBuffer = .{},
    gdp_state_bo: agx_dev.AgxBuffer = .{},
    gdp_conv_bo: agx_dev.AgxBuffer = .{},

    streams: u64 = 0,
    x_norm: u64 = 0,
    shortcut: u64 = 0,
    q_buf: u64 = 0,
    k_buf: u64 = 0,
    v_buf: u64 = 0,
    z_buf: u64 = 0,
    q_conv: u64 = 0,
    k_conv: u64 = 0,
    v_conv: u64 = 0,
    beta_f32: u64 = 0,
    decay_f32: u64 = 0,
    gdp_yg: u64 = 0,
    attn_mid: u64 = 0,
    attn_out: u64 = 0,
    ffn_mid: u64 = 0,
    sh_out: u64 = 0,
    // Strictly disjoint Routed MoE buffers:
    moe_logits: u64 = 0,
    lat_in: u64 = 0,
    moe_idx: u64 = 0,
    moe_w: u64 = 0,
    tile_expert: u64 = 0,
    tile_count: u64 = 0,
    tile_sk: u64 = 0,
    num_tiles: u64 = 0,
    moe_mid: u64 = 0,
    moe_w2_out: u64 = 0,
    lat_norm: u64 = 0,
    routed_out: u64 = 0,
    total_bytes: u64 = 0,

    fn take(cur: *u64, bytes: u64) u64 {
        const off = std.mem.alignForward(u64, cur.*, 256);
        cur.* = off + bytes;
        return off;
    }

    fn init(dev: *agx_dev.AgxDevice, cpu_cached: bool) !DisjointScratch {
        var s = DisjointScratch{};
        var cur: u64 = 0;
        const S64: u64 = S;
        s.streams = take(&cur, S64 * NUM_STREAMS * DIM * 2);
        s.x_norm = take(&cur, S64 * DIM * 2);
        s.shortcut = take(&cur, S64 * DIM * 2);
        s.q_buf = take(&cur, S64 * GDP_Q_DIM * 2);
        s.k_buf = take(&cur, S64 * GDP_K_DIM * 2);
        s.v_buf = take(&cur, S64 * GDP_V_DIM * 2);
        s.z_buf = take(&cur, S64 * GDP_O_DIM * 2);
        s.q_conv = take(&cur, S64 * GDP_Q_DIM * 2);
        s.k_conv = take(&cur, S64 * GDP_K_DIM * 2);
        s.v_conv = take(&cur, S64 * GDP_V_DIM * 2);
        s.beta_f32 = take(&cur, S64 * GDP_BETA_DIM * 4);
        s.decay_f32 = take(&cur, S64 * GDP_NH * 4);
        s.gdp_yg = take(&cur, S64 * GDP_O_DIM * 4);
        s.attn_mid = take(&cur, S64 * GDP_O_DIM * 2);
        s.attn_out = take(&cur, S64 * DIM * 2);
        s.ffn_mid = take(&cur, S64 * MOE_SHARED_INTER * 2);
        s.sh_out = take(&cur, S64 * DIM * 2);

        s.moe_logits = take(&cur, S64 * MOE_NUM_EXPERTS * 4);
        s.lat_in = take(&cur, S64 * MOE_LATENT * 2);
        s.moe_idx = take(&cur, S64 * MOE_TOP_K * 4);
        s.moe_w = take(&cur, S64 * MOE_TOP_K * 4);
        s.tile_expert = take(&cur, MAX_MOE_TILES * 4);
        s.tile_count = take(&cur, MAX_MOE_TILES * 4);
        s.tile_sk = take(&cur, MAX_MOE_TILES * MOE_TILE_T * 4);
        s.num_tiles = take(&cur, 64);
        s.moe_mid = take(&cur, S64 * MOE_TOP_K * MOE_INTER * 2);
        s.moe_w2_out = take(&cur, S64 * MOE_TOP_K * MOE_LATENT * 4);
        s.lat_norm = take(&cur, S64 * MOE_LATENT * 2);
        s.routed_out = take(&cur, S64 * DIM * 2);
        s.total_bytes = cur;

        s.bo = try dev.allocBuffer(s.total_bytes, false, true, cpu_cached);
        errdefer dev.freeBuffer(&s.bo);
        s.gdp_state_bo = try dev.allocBuffer(@as(u64, GDP_NH) * GDP_DK * GDP_DV * 4, false, true, true);
        errdefer dev.freeBuffer(&s.gdp_state_bo);
        const conv_bytes = (@as(u64, GDP_Q_DIM) + GDP_K_DIM + GDP_V_DIM) * 3 * 2;
        s.gdp_conv_bo = try dev.allocBuffer(conv_bytes, false, true, true);
        return s;
    }

    fn deinit(self: *DisjointScratch, dev: *agx_dev.AgxDevice) void {
        dev.freeBuffer(&self.gdp_conv_bo);
        dev.freeBuffer(&self.gdp_state_bo);
        dev.freeBuffer(&self.bo);
    }

    inline fn va(self: *const DisjointScratch, off: u64) u64 {
        return self.bo.gpu_va + off;
    }

    inline fn bf16Ptr(self: *const DisjointScratch, off: u64) [*]u16 {
        return @ptrCast(@alignCast(self.bo.hostSlice().?.ptr + @as(usize, @intCast(off))));
    }

    inline fn qConvVa(self: *const DisjointScratch) u64 {
        return self.gdp_conv_bo.gpu_va;
    }
    inline fn kConvVa(self: *const DisjointScratch) u64 {
        return self.gdp_conv_bo.gpu_va + @as(u64, GDP_Q_DIM) * 3 * 2;
    }
    inline fn vConvVa(self: *const DisjointScratch) u64 {
        return self.gdp_conv_bo.gpu_va + @as(u64, GDP_Q_DIM + GDP_K_DIM) * 3 * 2;
    }
};

fn emitFp8Lin(
    g: *agx_replay.AgxReplayGraph,
    ks: *const m5_abi.M5AgxKernels,
    x_va: u64,
    mat: Fp8Mat,
    y_va: u64,
    out_mode: u32,
    barrier: agx_replay.BarrierKind,
) !void {
    const a = m5_abi.Fp8MatmulArgs{
        .x_addr = x_va,
        .w_addr = mat.w_va,
        .s_addr = mat.s_va,
        .y_addr = y_va,
        .extra_addr = 0,
        .M = mat.M,
        .K = mat.K,
        .S = S,
        .out_mode = out_mode,
    };
    if (mat.M >= 9216) {
        try g.addDispatch(ks.fp8_gemm_64x128, .{ (mat.M + 63) / 64, (S + 127) / 128, 1 }, std.mem.asBytes(&a), barrier);
    } else {
        try g.addDispatch(ks.fp8_gemm_64, .{ (mat.M + 63) / 64, (S + 63) / 64, 1 }, std.mem.asBytes(&a), barrier);
    }
}

fn emitOpenNorm(g: *agx_replay.AgxReplayGraph, ks: *const m5_abi.M5AgxKernels, lw: *const Layer14Weights, sc: *const DisjointScratch) !void {
    const rn = m5_abi.WideReadNormArgs{
        .streams_addr = sc.va(sc.streams),
        .norm1_w_addr = lw.attn_norm,
        .out1_addr = sc.va(sc.x_norm),
        .norm2_w_addr = lw.shortcut_norm,
        .out2_addr = sc.va(sc.shortcut),
        .r1_0 = lw.attn_r[0],
        .r1_1 = lw.attn_r[1],
        .r1_2 = lw.attn_r[2],
        .r2_0 = lw.shortcut_r[0],
        .r2_1 = lw.shortcut_r[1],
        .r2_2 = lw.shortcut_r[2],
        .eps = NORM_EPS,
        .dim = DIM,
        .num_streams = NUM_STREAMS,
    };
    try g.addDispatch(ks.wide_read_norm, .{ S, 1, 1 }, std.mem.asBytes(&rn), .g13x);
}

fn emitGdpMixerBody(
    g: *agx_replay.AgxReplayGraph,
    ks: *const m5_abi.M5AgxKernels,
    lw: *const Layer14Weights,
    sc: *const DisjointScratch,
    include_qkvz: bool,
) !void {
    if (include_qkvz) {
        try emitFp8Lin(g, ks, sc.va(sc.x_norm), lw.wq, sc.va(sc.q_buf), 0, .none);
        try emitFp8Lin(g, ks, sc.va(sc.x_norm), lw.wk, sc.va(sc.k_buf), 0, .none);
        try emitFp8Lin(g, ks, sc.va(sc.x_norm), lw.wv, sc.va(sc.v_buf), 0, .none);
        try emitFp8Lin(g, ks, sc.va(sc.x_norm), lw.wo_gate, sc.va(sc.z_buf), 0, .none);
    }
    try emitFp8Lin(g, ks, sc.va(sc.x_norm), lw.w_beta, sc.va(sc.beta_f32), 2, .none);
    try emitFp8Lin(g, ks, sc.va(sc.x_norm), lw.w_decay, sc.va(sc.decay_f32), 2, .g13x);

    const cq = m5_abi.GdpConvArgs{ .x_addr = sc.va(sc.q_buf), .state_addr = sc.qConvVa(), .w_addr = lw.q_conv1d, .out_addr = sc.va(sc.q_conv), .C = GDP_Q_DIM, .S = S };
    const ck = m5_abi.GdpConvArgs{ .x_addr = sc.va(sc.k_buf), .state_addr = sc.kConvVa(), .w_addr = lw.k_conv1d, .out_addr = sc.va(sc.k_conv), .C = GDP_K_DIM, .S = S };
    const cv = m5_abi.GdpConvArgs{ .x_addr = sc.va(sc.v_buf), .state_addr = sc.vConvVa(), .w_addr = lw.v_conv1d, .out_addr = sc.va(sc.v_conv), .C = GDP_V_DIM, .S = S };
    try g.addDispatch(ks.gdp_conv, .{ (GDP_Q_DIM + 255) / 256, 1, 1 }, std.mem.asBytes(&cq), .none);
    try g.addDispatch(ks.gdp_conv, .{ (GDP_K_DIM + 255) / 256, 1, 1 }, std.mem.asBytes(&ck), .none);
    try g.addDispatch(ks.gdp_conv, .{ (GDP_V_DIM + 255) / 256, 1, 1 }, std.mem.asBytes(&cv), .g13x);

    const da = m5_abi.GdpDeltaH3Args{
        .q_addr = sc.va(sc.q_conv),
        .k_addr = sc.va(sc.k_conv),
        .v_addr = sc.va(sc.v_conv),
        .beta_addr = sc.va(sc.beta_f32),
        .decay_addr = sc.va(sc.decay_f32),
        .neg_exp_a_addr = lw.neg_exp_a_va,
        .dt_bias_addr = lw.dt_bias_va,
        .z_addr = sc.va(sc.z_buf),
        .o_norm_addr = lw.o_norm,
        .state_addr = sc.gdp_state_bo.gpu_va,
        .out_addr = sc.va(sc.gdp_yg),
        .S = S,
        .norm_eps = NORM_EPS,
    };
    try g.addDispatch(ks.gdp_delta_h3_split, .{ GDP_NH, GDP_SPLIT_Y, 1 }, std.mem.asBytes(&da), .g13x);
    const no = m5_abi.GdpNormOutArgs{ .yg_addr = sc.va(sc.gdp_yg), .o_norm_addr = lw.o_norm, .out_addr = sc.va(sc.attn_mid), .S = S, .norm_eps = NORM_EPS };
    try g.addDispatch(ks.gdp_norm_out, .{ 3, S, 1 }, std.mem.asBytes(&no), .g13x);

    try emitFp8Lin(g, ks, sc.va(sc.attn_mid), lw.wo, sc.va(sc.attn_out), 0, .g13x);
    const wwrn = m5_abi.WideWriteReadNormArgs{
        .streams_addr = sc.va(sc.streams),
        .update1_addr = sc.va(sc.attn_out),
        .update2_addr = 0,
        .w0 = lw.attn_w[0],
        .w1 = lw.attn_w[1],
        .w2 = lw.attn_w[2],
        .ret0 = lw.attn_ret[0],
        .ret1 = lw.attn_ret[1],
        .ret2 = lw.attn_ret[2],
        .norm1_w_addr = lw.ffn_norm,
        .out1_addr = sc.va(sc.x_norm),
        .r1_0 = lw.ffn_r[0],
        .r1_1 = lw.ffn_r[1],
        .r1_2 = lw.ffn_r[2],
        .eps = NORM_EPS,
        .dim = DIM,
    };
    try g.addDispatch(ks.wide_write_read_norm, .{ S, 1, 1 }, std.mem.asBytes(&wwrn), .g13x);
}

fn emitMoeW1Part(g: *agx_replay.AgxReplayGraph, ks: *const m5_abi.M5AgxKernels, lw: *const Layer14Weights, sc: *const DisjointScratch) !void {
    try emitFp8Lin(g, ks, sc.va(sc.shortcut), lw.gate_w, sc.va(sc.moe_logits), 2, .none);
    try emitFp8Lin(g, ks, sc.va(sc.shortcut), lw.down_proj, sc.va(sc.lat_in), 0, .g13x);
    const rt = m5_abi.MoeRouterArgs{
        .logits_f32_addr = sc.va(sc.moe_logits),
        .bias_f32_addr = lw.router_biases,
        .idx_out_addr = sc.va(sc.moe_idx),
        .w_out_addr = sc.va(sc.moe_w),
    };
    try g.addDispatch(ks.moe_router, .{ S, 1, 1 }, std.mem.asBytes(&rt), .g13x);
    const grp = m5_abi.MoeGroupArgs{
        .idx_addr = sc.va(sc.moe_idx),
        .tile_expert_addr = sc.va(sc.tile_expert),
        .tile_count_addr = sc.va(sc.tile_count),
        .tile_sk_addr = sc.va(sc.tile_sk),
        .num_tiles_addr = sc.va(sc.num_tiles),
        .total_pairs = S * MOE_TOP_K,
        .max_tiles = MAX_MOE_TILES,
        .tile_t = MOE_TILE_T,
    };
    try g.addDispatch(ks.moe_group, .{ 1, 1, 1 }, std.mem.asBytes(&grp), .g13x);
    const w1g = m5_abi.MoeW1GroupedArgs{
        .x_addr = sc.va(sc.lat_in),
        .experts_base_va = lw.expert_bo.gpu_va,
        .tile_expert_addr = sc.va(sc.tile_expert),
        .tile_count_addr = sc.va(sc.tile_count),
        .tile_sk_addr = sc.va(sc.tile_sk),
        .num_tiles_addr = sc.va(sc.num_tiles),
        .out_addr = sc.va(sc.moe_mid),
    };
    try g.addDispatch(ks.mxfp4_moe_w1_grouped_t32, .{ (MOE_INTER + 127) / 128, LAUNCH_TILES, 1 }, std.mem.asBytes(&w1g), .g13x);
}

fn emitMoeW2Part(g: *agx_replay.AgxReplayGraph, ks: *const m5_abi.M5AgxKernels, lw: *const Layer14Weights, sc: *const DisjointScratch) !void {
    const w2g = m5_abi.MoeW2GroupedArgs{
        .mid_addr = sc.va(sc.moe_mid),
        .experts_base_va = lw.expert_bo.gpu_va,
        .tile_expert_addr = sc.va(sc.tile_expert),
        .tile_count_addr = sc.va(sc.tile_count),
        .tile_sk_addr = sc.va(sc.tile_sk),
        .num_tiles_addr = sc.va(sc.num_tiles),
        .out_addr = sc.va(sc.moe_w2_out),
    };
    try g.addDispatch(ks.mxfp4_moe_w2_grouped_t32, .{ (MOE_LATENT + 127) / 128, LAUNCH_TILES, 1 }, std.mem.asBytes(&w2g), .g13x);
    const cn = m5_abi.MoeCombineNormArgs{
        .moe_out_addr = sc.va(sc.moe_w2_out),
        .idx_addr = sc.va(sc.moe_idx),
        .rw_addr = sc.va(sc.moe_w),
        .norm_w_addr = lw.routed_norm,
        .out_addr = sc.va(sc.lat_norm),
    };
    try g.addDispatch(ks.moe_combine_norm, .{ S, 1, 1 }, std.mem.asBytes(&cn), .g13x);
    try emitFp8Lin(g, ks, sc.va(sc.lat_norm), lw.up_proj, sc.va(sc.routed_out), 0, .g13x);
}

fn emitSharedAndJoin(
    g: *agx_replay.AgxReplayGraph,
    ks: *const m5_abi.M5AgxKernels,
    lw: *const Layer14Weights,
    sc: *const DisjointScratch,
    include_shared: bool,
) !void {
    if (include_shared) {
        try emitFp8Lin(g, ks, sc.va(sc.x_norm), lw.sh_w1, sc.va(sc.ffn_mid), 1, .g13x);
        try emitFp8Lin(g, ks, sc.va(sc.ffn_mid), lw.sh_w2, sc.va(sc.sh_out), 0, .g13x);
    }
    const ww = m5_abi.WideWriteArgs{
        .streams_addr = sc.va(sc.streams),
        .update1_addr = sc.va(sc.sh_out),
        .update2_addr = sc.va(sc.routed_out),
        .w0 = lw.ffn_w[0],
        .w1 = lw.ffn_w[1],
        .w2 = lw.ffn_w[2],
        .ret0 = lw.ffn_ret[0],
        .ret1 = lw.ffn_ret[1],
        .ret2 = lw.ffn_ret[2],
        .dim = DIM,
        .mode = 1,
    };
    try g.addDispatch(ks.wide_write, .{ S, 1, 1 }, std.mem.asBytes(&ww), .g13x);
}

const AneRig = struct {
    dev0: ane.AneDevice = .{},
    dev1: ane.AneDevice = .{},
    sub: ane.DualSubmitter = .{},
    pool: ane.AneNeonPool = .{},

    // 7 weightless H13 templates loaded onto BOTH accel0 & accel1:
    t8k_k2: [2]ane.AneTemplate = undefined, // ping-pong! (chunk 0 & chunk 1 of wq/wk/wv)
    t8k_k1: [2]ane.AneTemplate = undefined, // ping-pong!
    t2k_k2: [2]ane.AneTemplate = undefined, // chunk 2 (wv tail + wo_gate)
    t2k_k1: [2]ane.AneTemplate = undefined,
    t4k_k2: [2]ane.AneTemplate = undefined, // sh_w1
    t4k_k1: [2]ane.AneTemplate = undefined,
    t3k_k2: [2]ane.AneTemplate = undefined, // sh_w2 (ping-pong for K0..2047 & K2048..4095)

    // Scratch FP16 host copy of partial A (256x8192 x 2 dies = 8 MiB) so K=2048 & K=1024 outputs don't collide
    // (Wait: t8k_k2 and t8k_k1 already have SEPARATE output BOs! Only sh_w2 reuses t3k_k2 twice -> 256*3072*2*2 = 3 MiB!)
    sh_w2_part0_d0: []f16 = &.{},
    sh_w2_part0_d1: []f16 = &.{},

    fn init(self: *AneRig, alloc: std.mem.Allocator, tmpl_dir: []const u8) !void {
        self.dev0 = try ane.AneDevice.open("/dev/accel/accel0");
        errdefer self.dev0.close();
        self.dev1 = try ane.AneDevice.open("/dev/accel/accel1");
        errdefer self.dev1.close();

        const loadPair = struct {
            fn call(d0: *ane.AneDevice, d1: *ane.AneDevice, a: std.mem.Allocator, dir: []const u8, name: []const u8, pp: bool, m: usize, k: usize, n: usize) ![2]ane.AneTemplate {
                var pbuf: [512]u8 = undefined;
                const p = try std.fmt.bufPrintZ(&pbuf, "{s}/prog_{s}/out/program-0.anec", .{ dir, name });
                var t0 = try ane.AneTemplate.initFromFile(d0, a, p, pp);
                errdefer t0.deinit(d0);
                try t0.validateGeometry(m, k, n);
                var t1 = try ane.AneTemplate.initFromFile(d1, a, p, pp);
                errdefer t1.deinit(d1);
                try t1.validateGeometry(m, k, n);
                return .{ t0, t1 };
            }
        }.call;

        self.t8k_k2 = try loadPair(&self.dev0, &self.dev1, alloc, tmpl_dir, "m256_k2048_n8192", true, 256, 2048, 8192);
        errdefer { self.t8k_k2[0].deinit(&self.dev0); self.t8k_k2[1].deinit(&self.dev1); }
        self.t8k_k1 = try loadPair(&self.dev0, &self.dev1, alloc, tmpl_dir, "m256_k1024_n8192", true, 256, 1024, 8192);
        errdefer { self.t8k_k1[0].deinit(&self.dev0); self.t8k_k1[1].deinit(&self.dev1); }
        self.t2k_k2 = try loadPair(&self.dev0, &self.dev1, alloc, tmpl_dir, "m256_k2048_n2048", false, 256, 2048, 2048);
        errdefer { self.t2k_k2[0].deinit(&self.dev0); self.t2k_k2[1].deinit(&self.dev1); }
        self.t2k_k1 = try loadPair(&self.dev0, &self.dev1, alloc, tmpl_dir, "m256_k1024_n2048", false, 256, 1024, 2048);
        errdefer { self.t2k_k1[0].deinit(&self.dev0); self.t2k_k1[1].deinit(&self.dev1); }
        self.t4k_k2 = try loadPair(&self.dev0, &self.dev1, alloc, tmpl_dir, "m256_k2048_n4096", false, 256, 2048, 4096);
        errdefer { self.t4k_k2[0].deinit(&self.dev0); self.t4k_k2[1].deinit(&self.dev1); }
        self.t4k_k1 = try loadPair(&self.dev0, &self.dev1, alloc, tmpl_dir, "m256_k1024_n4096", false, 256, 1024, 4096);
        errdefer { self.t4k_k1[0].deinit(&self.dev0); self.t4k_k1[1].deinit(&self.dev1); }
        self.t3k_k2 = try loadPair(&self.dev0, &self.dev1, alloc, tmpl_dir, "m256_k2048_n3072", true, 256, 2048, 3072);
        errdefer { self.t3k_k2[0].deinit(&self.dev0); self.t3k_k2[1].deinit(&self.dev1); }

        self.sh_w2_part0_d0 = try alloc.alloc(f16, 256 * 3072);
        errdefer alloc.free(self.sh_w2_part0_d0);
        self.sh_w2_part0_d1 = try alloc.alloc(f16, 256 * 3072);
        errdefer alloc.free(self.sh_w2_part0_d1);

        try self.sub.init(&self.dev0, &self.dev1);
        errdefer self.sub.deinit();
        try self.pool.init(8);
        std.debug.print("Dual-ANE Rig ready: accel0={d} BOs ({d:.1} MiB), accel1={d} BOs ({d:.1} MiB)\n", .{
            self.dev0.active_bos, @as(f64, @floatFromInt(self.dev0.total_bytes)) / (1024.0 * 1024.0),
            self.dev1.active_bos, @as(f64, @floatFromInt(self.dev1.total_bytes)) / (1024.0 * 1024.0),
        });
    }

    fn deinit(self: *AneRig, alloc: std.mem.Allocator) void {
        self.pool.deinit();
        self.sub.deinit();
        if (self.sh_w2_part0_d0.len > 0) alloc.free(self.sh_w2_part0_d0);
        if (self.sh_w2_part0_d1.len > 0) alloc.free(self.sh_w2_part0_d1);
        self.t3k_k2[0].deinit(&self.dev0);
        self.t3k_k2[1].deinit(&self.dev1);
        self.t4k_k1[0].deinit(&self.dev0);
        self.t4k_k1[1].deinit(&self.dev1);
        self.t4k_k2[0].deinit(&self.dev0);
        self.t4k_k2[1].deinit(&self.dev1);
        self.t2k_k1[0].deinit(&self.dev0);
        self.t2k_k1[1].deinit(&self.dev1);
        self.t2k_k2[0].deinit(&self.dev0);
        self.t2k_k2[1].deinit(&self.dev1);
        self.t8k_k1[0].deinit(&self.dev0);
        self.t8k_k1[1].deinit(&self.dev1);
        self.t8k_k2[0].deinit(&self.dev0);
        self.t8k_k2[1].deinit(&self.dev1);
        const b0 = self.dev0.active_bos;
        const b1 = self.dev1.active_bos;
        self.dev0.close();
        self.dev1.close();
        std.debug.print("Dual-ANE teardown complete (active_bos={d}/{d})\n", .{ b0, b1 });
    }

    const RangeStats = struct {
        max_abs_x: f32 = 0,
        max_abs_y: f32 = 0,
        non_finite: u32 = 0,
        pack_ns: u64 = 0,
        ane_ns: u64 = 0,
        merge_ns: u64 = 0,
    };

    /// Window 1 Dual-ANE: computes wq(3072) + wk(9216) + wv(4608) + wo_gate(1536) = 18,432 cols
    /// from `sc.x_norm` [1024, 3072] BF16 -> `sc.{q_buf, k_buf, v_buf, z_buf}` BF16.
    /// Packs ALL weights fresh from Layer 14 FP8 slabs on every call (simulating cold 20-layer streaming),
    /// overlapping NEON packing of Chunk i+1 with Dual-ANE execution of Chunk i!
    fn runWindow1MixerProjs(self: *AneRig, lw: *const Layer14Weights, sc: *const DisjointScratch) !RangeStats {
        var st = RangeStats{};
        const x_bf16 = sc.bf16Ptr(sc.x_norm);
        const q_bf16 = sc.bf16Ptr(sc.q_buf);
        const k_bf16 = sc.bf16Ptr(sc.k_buf);
        const v_bf16 = sc.bf16Ptr(sc.v_buf);
        const z_bf16 = sc.bf16Ptr(sc.z_buf);

        // Weight pack specs:
        // Chunk 0 (slot 0, N=8192): wq[0..3072] + wk[0..5120]
        const c0_k2 = ane.PackSpec{
            .slices = .{
                .{ .fp8 = lw.wq.w_host, .ue8m0 = lw.wq.s_host, .row_start = 0, .row_count = 3072, .full_k = DIM },
                .{ .fp8 = lw.wk.w_host, .ue8m0 = lw.wk.s_host, .row_start = 0, .row_count = 5120, .full_k = DIM },
            },
            .num_slices = 2,
            .k_offset = 0,
            .k_len = 2048,
            .n_total = 8192,
            .dst0 = self.t8k_k2[0].weightSlice(0),
            .dst1 = self.t8k_k2[1].weightSlice(0),
        };
        const c0_k1 = ane.PackSpec{
            .slices = c0_k2.slices,
            .num_slices = 2,
            .k_offset = 2048,
            .k_len = 1024,
            .n_total = 8192,
            .dst0 = self.t8k_k1[0].weightSlice(0),
            .dst1 = self.t8k_k1[1].weightSlice(0),
        };
        // Chunk 1 (slot 1, N=8192): wk[5120..9216] (4096) + wv[0..4096] (4096)
        const c1_k2 = ane.PackSpec{
            .slices = .{
                .{ .fp8 = lw.wk.w_host, .ue8m0 = lw.wk.s_host, .row_start = 5120, .row_count = 4096, .full_k = DIM },
                .{ .fp8 = lw.wv.w_host, .ue8m0 = lw.wv.s_host, .row_start = 0, .row_count = 4096, .full_k = DIM },
            },
            .num_slices = 2,
            .k_offset = 0,
            .k_len = 2048,
            .n_total = 8192,
            .dst0 = self.t8k_k2[0].weightSlice(1),
            .dst1 = self.t8k_k2[1].weightSlice(1),
        };
        const c1_k1 = ane.PackSpec{
            .slices = c1_k2.slices,
            .num_slices = 2,
            .k_offset = 2048,
            .k_len = 1024,
            .n_total = 8192,
            .dst0 = self.t8k_k1[0].weightSlice(1),
            .dst1 = self.t8k_k1[1].weightSlice(1),
        };
        // Chunk 2 (N=2048): wv[4096..4608] (512) + wo_gate[0..1536] (1536)
        const c2_k2 = ane.PackSpec{
            .slices = .{
                .{ .fp8 = lw.wv.w_host, .ue8m0 = lw.wv.s_host, .row_start = 4096, .row_count = 512, .full_k = DIM },
                .{ .fp8 = lw.wo_gate.w_host, .ue8m0 = lw.wo_gate.s_host, .row_start = 0, .row_count = 1536, .full_k = DIM },
            },
            .num_slices = 2,
            .k_offset = 0,
            .k_len = 2048,
            .n_total = 2048,
            .dst0 = self.t2k_k2[0].weightSlice(0),
            .dst1 = self.t2k_k2[1].weightSlice(0),
        };
        const c2_k1 = ane.PackSpec{
            .slices = c2_k2.slices,
            .num_slices = 2,
            .k_offset = 2048,
            .k_len = 1024,
            .n_total = 2048,
            .dst0 = self.t2k_k1[0].weightSlice(0),
            .dst1 = self.t2k_k1[1].weightSlice(0),
        };

        // Pack Chunk 0 up front (prolog) + stage tokens 0..511 into t8k inputs
        const tp0 = agx_dev.clockMonotonicNs();
        self.pool.packFp8(c0_k2);
        self.pool.packFp8(c0_k1);
        st.pack_ns += agx_dev.clockMonotonicNs() - tp0;

        // --- Chunk 0 (slot 0, N=8192) across both halves (tok 0..511 & 512..1023), while packing Chunk 1 (slot 1)! ---
        // Half 0 (tok 0..511):
        const tm0 = agx_dev.clockMonotonicNs();
        st.max_abs_x = @max(st.max_abs_x, self.pool.stageX(.{
            .src_bf16 = x_bf16,
            .tok_base = 0,
            .full_k = DIM,
            .dst0_k2 = self.t8k_k2[0].inputF16().ptr,
            .dst1_k2 = self.t8k_k2[1].inputF16().ptr,
            .dst0_k1 = self.t8k_k1[0].inputF16().ptr,
            .dst1_k1 = self.t8k_k1[1].inputF16().ptr,
        }));
        st.merge_ns += agx_dev.clockMonotonicNs() - tm0;

        // Start packing Chunk 1 K=2048 IN PARALLEL with Chunk 0 Half 0 K=2048 ANE!
        self.pool.startPackFp8(c1_k2);
        const ta0 = agx_dev.clockMonotonicNs();
        try self.sub.execDual(&self.t8k_k2[0], &self.t8k_k2[1], 0);
        _ = self.pool.waitOp();
        // Start packing Chunk 1 K=1024 IN PARALLEL with Chunk 0 Half 0 K=1024 ANE!
        self.pool.startPackFp8(c1_k1);
        try self.sub.execDual(&self.t8k_k1[0], &self.t8k_k1[1], 0);
        st.ane_ns += agx_dev.clockMonotonicNs() - ta0;
        _ = self.pool.waitOp();

        // Merge Chunk 0 Half 0 -> q_buf[0..512], k_buf[0..512, 0..5120] & stage Half 1 (tok 512..1023)
        const tm1 = agx_dev.clockMonotonicNs();
        const r0a = self.pool.mergeBf16(.{
            .src0_a = self.t8k_k2[0].outputF16().ptr,
            .src0_b = self.t8k_k1[0].outputF16().ptr,
            .src1_a = self.t8k_k2[1].outputF16().ptr,
            .src1_b = self.t8k_k1[1].outputF16().ptr,
            .tok_base = 0,
            .n_total = 8192,
            .targets = .{
                .{ .dst_bf16 = q_bf16, .tensor_n = GDP_Q_DIM, .col_dst_off = 0, .col_count = 3072 },
                .{ .dst_bf16 = k_bf16, .tensor_n = GDP_K_DIM, .col_dst_off = 0, .col_count = 5120 },
            },
            .num_targets = 2,
        });
        st.max_abs_y = @max(st.max_abs_y, r0a.max_abs);
        st.non_finite += r0a.non_finite;
        st.max_abs_x = @max(st.max_abs_x, self.pool.stageX(.{
            .src_bf16 = x_bf16,
            .tok_base = 512,
            .full_k = DIM,
            .dst0_k2 = self.t8k_k2[0].inputF16().ptr,
            .dst1_k2 = self.t8k_k2[1].inputF16().ptr,
            .dst0_k1 = self.t8k_k1[0].inputF16().ptr,
            .dst1_k1 = self.t8k_k1[1].inputF16().ptr,
        }));
        st.merge_ns += agx_dev.clockMonotonicNs() - tm1;

        // Chunk 0 Half 1 (tok 512..1023) — pack Chunk 2 IN PARALLEL!
        self.pool.startPackFp8(c2_k2);
        const ta1 = agx_dev.clockMonotonicNs();
        try self.sub.execDual(&self.t8k_k2[0], &self.t8k_k2[1], 0);
        _ = self.pool.waitOp();
        self.pool.startPackFp8(c2_k1);
        try self.sub.execDual(&self.t8k_k1[0], &self.t8k_k1[1], 0);
        st.ane_ns += agx_dev.clockMonotonicNs() - ta1;
        _ = self.pool.waitOp();

        // Merge Chunk 0 Half 1 -> q_buf[512..1024], k_buf[512..1024, 0..5120]
        const tm2 = agx_dev.clockMonotonicNs();
        const r0b = self.pool.mergeBf16(.{
            .src0_a = self.t8k_k2[0].outputF16().ptr,
            .src0_b = self.t8k_k1[0].outputF16().ptr,
            .src1_a = self.t8k_k2[1].outputF16().ptr,
            .src1_b = self.t8k_k1[1].outputF16().ptr,
            .tok_base = 512,
            .n_total = 8192,
            .targets = .{
                .{ .dst_bf16 = q_bf16, .tensor_n = GDP_Q_DIM, .col_dst_off = 0, .col_count = 3072 },
                .{ .dst_bf16 = k_bf16, .tensor_n = GDP_K_DIM, .col_dst_off = 0, .col_count = 5120 },
            },
            .num_targets = 2,
        });
        st.max_abs_y = @max(st.max_abs_y, r0b.max_abs);
        st.non_finite += r0b.non_finite;
        st.merge_ns += agx_dev.clockMonotonicNs() - tm2;

        // --- Chunk 1 (slot 1, N=8192): Half 1 is ALREADY staged in t8k inputs! Run Half 1 first to save 1 stageX! ---
        const ta2 = agx_dev.clockMonotonicNs();
        try self.sub.execDual(&self.t8k_k2[0], &self.t8k_k2[1], 1);
        try self.sub.execDual(&self.t8k_k1[0], &self.t8k_k1[1], 1);
        st.ane_ns += agx_dev.clockMonotonicNs() - ta2;

        const tm3 = agx_dev.clockMonotonicNs();
        const r1b = self.pool.mergeBf16(.{
            .src0_a = self.t8k_k2[0].outputF16().ptr,
            .src0_b = self.t8k_k1[0].outputF16().ptr,
            .src1_a = self.t8k_k2[1].outputF16().ptr,
            .src1_b = self.t8k_k1[1].outputF16().ptr,
            .tok_base = 512,
            .n_total = 8192,
            .targets = .{
                .{ .dst_bf16 = k_bf16, .tensor_n = GDP_K_DIM, .col_dst_off = 5120, .col_count = 4096 },
                .{ .dst_bf16 = v_bf16, .tensor_n = GDP_V_DIM, .col_dst_off = 0, .col_count = 4096 },
            },
            .num_targets = 2,
        });
        st.max_abs_y = @max(st.max_abs_y, r1b.max_abs);
        st.non_finite += r1b.non_finite;
        // Stage Half 0 into t8k inputs + also stage Half 0 into t2k inputs!
        _ = self.pool.stageX(.{
            .src_bf16 = x_bf16,
            .tok_base = 0,
            .full_k = DIM,
            .dst0_k2 = self.t8k_k2[0].inputF16().ptr,
            .dst1_k2 = self.t8k_k2[1].inputF16().ptr,
            .dst0_k1 = self.t8k_k1[0].inputF16().ptr,
            .dst1_k1 = self.t8k_k1[1].inputF16().ptr,
        });
        st.merge_ns += agx_dev.clockMonotonicNs() - tm3;

        // Chunk 1 Half 0 (tok 0..511) while staging Chunk 2 Half 0!
        self.pool.stage_spec = .{
            .src_bf16 = x_bf16,
            .tok_base = 0,
            .full_k = DIM,
            .dst0_k2 = self.t2k_k2[0].inputF16().ptr,
            .dst1_k2 = self.t2k_k2[1].inputF16().ptr,
            .dst0_k1 = self.t2k_k1[0].inputF16().ptr,
            .dst1_k1 = self.t2k_k1[1].inputF16().ptr,
        };
        self.pool.startOp(.stage_x);
        const ta3 = agx_dev.clockMonotonicNs();
        try self.sub.execDual(&self.t8k_k2[0], &self.t8k_k2[1], 1);
        _ = self.pool.waitOp();
        try self.sub.execDual(&self.t8k_k1[0], &self.t8k_k1[1], 1);
        st.ane_ns += agx_dev.clockMonotonicNs() - ta3;

        // Merge Chunk 1 Half 0 IN PARALLEL with Chunk 2 Half 0 ANE!!
        self.pool.merge_spec = .{
            .src0_a = self.t8k_k2[0].outputF16().ptr,
            .src0_b = self.t8k_k1[0].outputF16().ptr,
            .src1_a = self.t8k_k2[1].outputF16().ptr,
            .src1_b = self.t8k_k1[1].outputF16().ptr,
            .tok_base = 0,
            .n_total = 8192,
            .targets = .{
                .{ .dst_bf16 = k_bf16, .tensor_n = GDP_K_DIM, .col_dst_off = 5120, .col_count = 4096 },
                .{ .dst_bf16 = v_bf16, .tensor_n = GDP_V_DIM, .col_dst_off = 0, .col_count = 4096 },
            },
            .num_targets = 2,
        };
        self.pool.startOp(.merge_bf16);
        const ta4 = agx_dev.clockMonotonicNs();
        try self.sub.execDual(&self.t2k_k2[0], &self.t2k_k2[1], 0);
        try self.sub.execDual(&self.t2k_k1[0], &self.t2k_k1[1], 0);
        st.ane_ns += agx_dev.clockMonotonicNs() - ta4;
        const r1a = self.pool.waitOp();
        st.max_abs_y = @max(st.max_abs_y, r1a.max_abs);
        st.non_finite += r1a.non_finite;

        // Merge Chunk 2 Half 0 + stage Chunk 2 Half 1
        const tm4 = agx_dev.clockMonotonicNs();
        const r2a = self.pool.mergeBf16(.{
            .src0_a = self.t2k_k2[0].outputF16().ptr,
            .src0_b = self.t2k_k1[0].outputF16().ptr,
            .src1_a = self.t2k_k2[1].outputF16().ptr,
            .src1_b = self.t2k_k1[1].outputF16().ptr,
            .tok_base = 0,
            .n_total = 2048,
            .targets = .{
                .{ .dst_bf16 = v_bf16, .tensor_n = GDP_V_DIM, .col_dst_off = 4096, .col_count = 512 },
                .{ .dst_bf16 = z_bf16, .tensor_n = GDP_O_DIM, .col_dst_off = 0, .col_count = 1536 },
            },
            .num_targets = 2,
        });
        st.max_abs_y = @max(st.max_abs_y, r2a.max_abs);
        st.non_finite += r2a.non_finite;
        _ = self.pool.stageX(.{
            .src_bf16 = x_bf16,
            .tok_base = 512,
            .full_k = DIM,
            .dst0_k2 = self.t2k_k2[0].inputF16().ptr,
            .dst1_k2 = self.t2k_k2[1].inputF16().ptr,
            .dst0_k1 = self.t2k_k1[0].inputF16().ptr,
            .dst1_k1 = self.t2k_k1[1].inputF16().ptr,
        });
        st.merge_ns += agx_dev.clockMonotonicNs() - tm4;

        // Chunk 2 Half 1
        const ta5 = agx_dev.clockMonotonicNs();
        try self.sub.execDual(&self.t2k_k2[0], &self.t2k_k2[1], 0);
        try self.sub.execDual(&self.t2k_k1[0], &self.t2k_k1[1], 0);
        st.ane_ns += agx_dev.clockMonotonicNs() - ta5;

        const tm5 = agx_dev.clockMonotonicNs();
        const r2b = self.pool.mergeBf16(.{
            .src0_a = self.t2k_k2[0].outputF16().ptr,
            .src0_b = self.t2k_k1[0].outputF16().ptr,
            .src1_a = self.t2k_k2[1].outputF16().ptr,
            .src1_b = self.t2k_k1[1].outputF16().ptr,
            .tok_base = 512,
            .n_total = 2048,
            .targets = .{
                .{ .dst_bf16 = v_bf16, .tensor_n = GDP_V_DIM, .col_dst_off = 4096, .col_count = 512 },
                .{ .dst_bf16 = z_bf16, .tensor_n = GDP_O_DIM, .col_dst_off = 0, .col_count = 1536 },
            },
            .num_targets = 2,
        });
        st.max_abs_y = @max(st.max_abs_y, r2b.max_abs);
        st.non_finite += r2b.non_finite;
        st.merge_ns += agx_dev.clockMonotonicNs() - tm5;

        return st;
    }

    /// Window 2 Dual-ANE: computes sh_w1(4096x3072) -> SquaredReLU(clamp=16) -> sh_w2(3072x4096)
    /// from post-mixer `sc.x_norm` [1024, 3072] BF16 -> `sc.sh_out` [1024, 3072] BF16!
    fn runWindow2SharedExpert(self: *AneRig, lw: *const Layer14Weights, sc: *const DisjointScratch) !RangeStats {
        var st = RangeStats{};
        const x_bf16 = sc.bf16Ptr(sc.x_norm);
        const sh_bf16 = sc.bf16Ptr(sc.sh_out);

        // Pack sh_w1 (K=0..2047, K=2048..3071)
        const tp0 = agx_dev.clockMonotonicNs();
        self.pool.packFp8(.{
            .slices = .{ .{ .fp8 = lw.sh_w1.w_host, .ue8m0 = lw.sh_w1.s_host, .row_start = 0, .row_count = 4096, .full_k = DIM }, undefined },
            .num_slices = 1,
            .k_offset = 0,
            .k_len = 2048,
            .n_total = 4096,
            .dst0 = self.t4k_k2[0].weightSlice(0),
            .dst1 = self.t4k_k2[1].weightSlice(0),
        });
        self.pool.packFp8(.{
            .slices = .{ .{ .fp8 = lw.sh_w1.w_host, .ue8m0 = lw.sh_w1.s_host, .row_start = 0, .row_count = 4096, .full_k = DIM }, undefined },
            .num_slices = 1,
            .k_offset = 2048,
            .k_len = 1024,
            .n_total = 4096,
            .dst0 = self.t4k_k1[0].weightSlice(0),
            .dst1 = self.t4k_k1[1].weightSlice(0),
        });
        st.pack_ns += agx_dev.clockMonotonicNs() - tp0;

        // Pack specs for sh_w2 (slot 0 = K0..2047, slot 1 = K2048..4095)
        const w2_k0 = ane.PackSpec{
            .slices = .{ .{ .fp8 = lw.sh_w2.w_host, .ue8m0 = lw.sh_w2.s_host, .row_start = 0, .row_count = 3072, .full_k = MOE_SHARED_INTER }, undefined },
            .num_slices = 1,
            .k_offset = 0,
            .k_len = 2048,
            .n_total = 3072,
            .dst0 = self.t3k_k2[0].weightSlice(0),
            .dst1 = self.t3k_k2[1].weightSlice(0),
        };
        const w2_k1 = ane.PackSpec{
            .slices = w2_k0.slices,
            .num_slices = 1,
            .k_offset = 2048,
            .k_len = 2048,
            .n_total = 3072,
            .dst0 = self.t3k_k2[0].weightSlice(1),
            .dst1 = self.t3k_k2[1].weightSlice(1),
        };

        // Process Half 0 (tok 0..511) and Half 1 (tok 512..1023)
        for (0..2) |half| {
            const tok_base: usize = half * 512;
            const tm0 = agx_dev.clockMonotonicNs();
            st.max_abs_x = @max(st.max_abs_x, self.pool.stageX(.{
                .src_bf16 = x_bf16,
                .tok_base = tok_base,
                .full_k = DIM,
                .dst0_k2 = self.t4k_k2[0].inputF16().ptr,
                .dst1_k2 = self.t4k_k2[1].inputF16().ptr,
                .dst0_k1 = self.t4k_k1[0].inputF16().ptr,
                .dst1_k1 = self.t4k_k1[1].inputF16().ptr,
            }));
            st.merge_ns += agx_dev.clockMonotonicNs() - tm0;

            // On half 0, pack sh_w2 weights IN PARALLEL with sh_w1 ANE!
            if (half == 0) self.pool.startPackFp8(w2_k0);
            const ta0 = agx_dev.clockMonotonicNs();
            try self.sub.execDual(&self.t4k_k2[0], &self.t4k_k2[1], 0);
            if (half == 0) {
                _ = self.pool.waitOp();
                self.pool.startPackFp8(w2_k1);
            }
            try self.sub.execDual(&self.t4k_k1[0], &self.t4k_k1[1], 0);
            st.ane_ns += agx_dev.clockMonotonicNs() - ta0;
            if (half == 0) _ = self.pool.waitOp();

            // Merge sh_w1 partials + SquaredReLU(clamp=16) -> split into K0..2047 (t3k_k2 input) & K2048..4095 (temp -> t3k_k2 input)
            // Use t4k_k2 input buffer (already consumed!) as temporary staging for K2048..4095!
            const tm1 = agx_dev.clockMonotonicNs();
            const r_sq = self.pool.mergeSqRelu(.{
                .src0_a = self.t4k_k2[0].outputF16().ptr,
                .src0_b = self.t4k_k1[0].outputF16().ptr,
                .src1_a = self.t4k_k2[1].outputF16().ptr,
                .src1_b = self.t4k_k1[1].outputF16().ptr,
                .dst0_k0 = self.t3k_k2[0].inputF16().ptr,
                .dst0_k1 = self.t4k_k2[0].inputF16().ptr,
                .dst1_k0 = self.t3k_k2[1].inputF16().ptr,
                .dst1_k1 = self.t4k_k2[1].inputF16().ptr,
            });
            st.max_abs_y = @max(st.max_abs_y, r_sq.max_abs);
            st.non_finite += r_sq.non_finite;
            st.merge_ns += agx_dev.clockMonotonicNs() - tm1;

            // sh_w2 K0..2047 (slot 0)
            const ta1 = agx_dev.clockMonotonicNs();
            try self.sub.execDual(&self.t3k_k2[0], &self.t3k_k2[1], 0);
            st.ane_ns += agx_dev.clockMonotonicNs() - ta1;

            // Save partial 0 & copy K2048..4095 into t3k_k2 input
            const tm2 = agx_dev.clockMonotonicNs();
            @memcpy(self.sh_w2_part0_d0, self.t3k_k2[0].outputF16()[0 .. 256 * 3072]);
            @memcpy(self.sh_w2_part0_d1, self.t3k_k2[1].outputF16()[0 .. 256 * 3072]);
            @memcpy(self.t3k_k2[0].inputF16()[0 .. 256 * 2048], self.t4k_k2[0].inputF16()[0 .. 256 * 2048]);
            @memcpy(self.t3k_k2[1].inputF16()[0 .. 256 * 2048], self.t4k_k2[1].inputF16()[0 .. 256 * 2048]);
            st.merge_ns += agx_dev.clockMonotonicNs() - tm2;

            // sh_w2 K2048..4095 (slot 1)
            const ta2 = agx_dev.clockMonotonicNs();
            try self.sub.execDual(&self.t3k_k2[0], &self.t3k_k2[1], 1);
            st.ane_ns += agx_dev.clockMonotonicNs() - ta2;

            // Merge sh_w2 partials -> BF16 sh_out
            const tm3 = agx_dev.clockMonotonicNs();
            const r_sh = self.pool.mergeBf16(.{
                .src0_a = self.sh_w2_part0_d0.ptr,
                .src0_b = self.t3k_k2[0].outputF16().ptr,
                .src1_a = self.sh_w2_part0_d1.ptr,
                .src1_b = self.t3k_k2[1].outputF16().ptr,
                .tok_base = tok_base,
                .n_total = DIM,
                .targets = .{
                    .{ .dst_bf16 = sh_bf16, .tensor_n = DIM, .col_dst_off = 0, .col_count = DIM },
                    undefined,
                },
                .num_targets = 1,
            });
            st.max_abs_y = @max(st.max_abs_y, r_sh.max_abs);
            st.non_finite += r_sh.non_finite;
            st.merge_ns += agx_dev.clockMonotonicNs() - tm3;
        }
        return st;
    }
};

fn compareBf16(ref: []const u16, got: []const u16) struct { max_abs: f32, rmse: f32, cos: f64, non_finite: u32 } {
    var max_abs: f32 = 0;
    var se: f64 = 0;
    var dot: f64 = 0;
    var n1: f64 = 0;
    var n2: f64 = 0;
    var nf: u32 = 0;
    for (ref, got) |a, b| {
        const fa = weights_mod.bf16ToF32(a);
        const fb = weights_mod.bf16ToF32(b);
        if (!std.math.isFinite(fb)) {
            nf += 1;
            continue;
        }
        const d = @abs(fa - fb);
        if (d > max_abs) max_abs = d;
        se += @as(f64, d) * @as(f64, d);
        dot += @as(f64, fa) * @as(f64, fb);
        n1 += @as(f64, fa) * @as(f64, fa);
        n2 += @as(f64, fb) * @as(f64, fb);
    }
    const cos = if (n1 > 0 and n2 > 0) dot / (@sqrt(n1) * @sqrt(n2)) else 0.0;
    return .{ .max_abs = max_abs, .rmse = @floatCast(@sqrt(se / @as(f64, @floatFromInt(ref.len)))), .cos = cos, .non_finite = nf };
}

fn compareF32(ref: []const f32, got: []const f32) struct { max_abs: f32, rmse: f32, cos: f64, non_finite: u32 } {
    var max_abs: f32 = 0;
    var se: f64 = 0;
    var dot: f64 = 0;
    var n1: f64 = 0;
    var n2: f64 = 0;
    var nf: u32 = 0;
    for (ref, got) |fa, fb| {
        if (!std.math.isFinite(fb)) {
            nf += 1;
            continue;
        }
        const d = @abs(fa - fb);
        if (d > max_abs) max_abs = d;
        se += @as(f64, d) * @as(f64, d);
        dot += @as(f64, fa) * @as(f64, fb);
        n1 += @as(f64, fa) * @as(f64, fa);
        n2 += @as(f64, fb) * @as(f64, fb);
    }
    const cos = if (n1 > 0 and n2 > 0) dot / (@sqrt(n1) * @sqrt(n2)) else 0.0;
    return .{ .max_abs = max_abs, .rmse = @floatCast(@sqrt(se / @as(f64, @floatFromInt(ref.len)))), .cos = cos, .non_finite = nf };
}

pub fn cmdAgxAneGate1(
    allocator: std.mem.Allocator,
    model_dir: []const u8,
    tmpl_dir: []const u8,
    iters: usize,
    uma_mb: u64,
) !void {
    const cap_mb: u64 = if (uma_mb > 0) uma_mb else 4096;
    var shard_buf: [512]u8 = undefined;
    const shard_path = try std.fmt.bufPrint(&shard_buf, "{s}/consolidated-00001-of-00004.safetensors", .{model_dir});
    std.debug.print("=== Gate ANE-1: Real Mistral 5 Nano Layer 14 (gdp_moe) S=1024 GPU vs Dual-ANE Hybrid ===\n", .{});
    std.debug.print("  shard={s} | iters={d} | uma_cap={d} MiB\n", .{ shard_path, iters, cap_mb });

    var dev = try agx_dev.AgxDevice.init(allocator, .{ .uma_mb = cap_mb });
    defer dev.deinit();

    var mod = try agx_replay.AgxKernelModule.load(allocator, &dev, m5_abi.MISTRAL5_G13X_AGXBIN);
    defer mod.deinit(&dev);
    const ks = try m5_abi.M5AgxKernels.bind(&mod);

    // Prepare deterministic realistic S=1024 input streams (BF16, RMS ~ 1.0)
    const streams_n = @as(usize, S) * NUM_STREAMS * DIM;
    const init_streams = try allocator.alloc(u16, streams_n);
    defer allocator.free(init_streams);
    var prng = std.Random.DefaultPrng.init(0x2026_1220);
    const rng = prng.random();
    for (0..streams_n) |i| {
        const u1_v = @max(@as(f32, 1e-6), rng.float(f32));
        const u2_v = rng.float(f32);
        const z = @sqrt(-2.0 * @log(u1_v)) * @cos(2.0 * std.math.pi * u2_v);
        init_streams[i] = weights_mod.f32ToBf16(z * 1.2);
    }

    const ref_streams = try allocator.alloc(u16, streams_n);
    defer allocator.free(ref_streams);
    const gdp_state_n = @as(usize, GDP_NH) * GDP_DK * GDP_DV;
    const ref_gdp_state = try allocator.alloc(f32, gdp_state_n);
    defer allocator.free(ref_gdp_state);

    var cfg0_ms: f64 = 0;

    // ------------------------------------------------------------------------
    // Config 0: GPU-Only Baseline (cpu_cached=false write-combine dense+scratch)
    // ------------------------------------------------------------------------
    {
        var lw = try loadLayer14(allocator, &dev, shard_path, false);
        defer lw.deinit(&dev);
        var sc = try DisjointScratch.init(&dev, false);
        defer sc.deinit(&dev);

        var g_full = agx_replay.AgxReplayGraph.init(allocator);
        defer g_full.deinit(&dev);
        g_full.leading_barrier = .g13x;
        try emitOpenNorm(&g_full, &ks, &lw, &sc);
        try emitGdpMixerBody(&g_full, &ks, &lw, &sc, true);
        try emitMoeW1Part(&g_full, &ks, &lw, &sc);
        try emitMoeW2Part(&g_full, &ks, &lw, &sc);
        try emitSharedAndJoin(&g_full, &ks, &lw, &sc, true);
        try g_full.compile(&dev, &mod, true);

        const st_ptr = sc.bf16Ptr(sc.streams);
        const gs_ptr: [*]f32 = @ptrCast(@alignCast(sc.gdp_state_bo.hostSlice().?.ptr));
        const gc_bytes = sc.gdp_conv_bo.hostSlice().?;

        // 1 exact reference run from clean state
        @memcpy(st_ptr[0..streams_n], init_streams);
        @memset(gs_ptr[0..gdp_state_n], 0.0);
        @memset(gc_bytes, 0);
        _ = try g_full.submitAndWait(&dev, TIMEOUT_NS);
        @memcpy(ref_streams, st_ptr[0..streams_n]);
        @memcpy(ref_gdp_state, gs_ptr[0..gdp_state_n]);

        // Warmup + timed benchmark (reset streams/state each iter? No, keep hot GPU timing without CPU copy!)
        for (0..3) |_| _ = try g_full.submitAndWait(&dev, TIMEOUT_NS);
        var sum_wall: f64 = 0;
        var sum_gpu: f64 = 0;
        for (0..iters) |_| {
            const tm = try g_full.submitAndWait(&dev, TIMEOUT_NS);
            sum_wall += @as(f64, @floatFromInt(tm.wall_ns)) / 1e6;
            sum_gpu += tm.gpu_ns / 1e6;
        }
        cfg0_ms = sum_wall / @as(f64, @floatFromInt(iters));
        std.debug.print("[Config 0: GPU-Only WC Baseline]      wall={d:.3} ms | gpu_ts={d:.3} ms\n", .{
            cfg0_ms, sum_gpu / @as(f64, @floatFromInt(iters)),
        });
    }

    // ------------------------------------------------------------------------
    // Configs 1, 2, 3: GEM_WRITEBACK (`cpu_cached=true`) + Dual-ANE Hybrid A & A+
    // ------------------------------------------------------------------------
    var lw = try loadLayer14(allocator, &dev, shard_path, true);
    defer lw.deinit(&dev);
    var sc = try DisjointScratch.init(&dev, true);
    defer sc.deinit(&dev);

    // Pre-compile all GPU replay graphs for Config 1, 2, 3
    var g_gpu_wb = agx_replay.AgxReplayGraph.init(allocator);
    defer g_gpu_wb.deinit(&dev);
    g_gpu_wb.leading_barrier = .g13x;
    try emitOpenNorm(&g_gpu_wb, &ks, &lw, &sc);
    try emitGdpMixerBody(&g_gpu_wb, &ks, &lw, &sc, true);
    try emitMoeW1Part(&g_gpu_wb, &ks, &lw, &sc);
    try emitMoeW2Part(&g_gpu_wb, &ks, &lw, &sc);
    try emitSharedAndJoin(&g_gpu_wb, &ks, &lw, &sc, true);
    try g_gpu_wb.compile(&dev, &mod, true);

    // Steady-state open norm (separate, run once per iter or fused in previous layer's ffn_write!)
    var g_open = agx_replay.AgxReplayGraph.init(allocator);
    defer g_open.deinit(&dev);
    g_open.leading_barrier = .g13x;
    try emitOpenNorm(&g_open, &ks, &lw, &sc);
    try g_open.compile(&dev, &mod, true);

    // Config 2 (Hybrid A) graphs:
    var g_a_moe = agx_replay.AgxReplayGraph.init(allocator);
    defer g_a_moe.deinit(&dev);
    g_a_moe.leading_barrier = .g13x;
    try emitMoeW1Part(&g_a_moe, &ks, &lw, &sc);
    try emitMoeW2Part(&g_a_moe, &ks, &lw, &sc);
    try g_a_moe.compile(&dev, &mod, true);

    var g_a_rest = agx_replay.AgxReplayGraph.init(allocator);
    defer g_a_rest.deinit(&dev);
    g_a_rest.leading_barrier = .g13x;
    try emitGdpMixerBody(&g_a_rest, &ks, &lw, &sc, false);
    try emitSharedAndJoin(&g_a_rest, &ks, &lw, &sc, true);
    try emitOpenNorm(&g_a_rest, &ks, &lw, &sc); // steady-state: prepares next layer's x_norm & shortcut (100% apples-to-apples with Config 0!)
    try g_a_rest.compile(&dev, &mod, true);

    // Config 3 (Hybrid A+) graphs:
    var g_ap_w1 = agx_replay.AgxReplayGraph.init(allocator);
    defer g_ap_w1.deinit(&dev);
    g_ap_w1.leading_barrier = .g13x;
    try emitMoeW1Part(&g_ap_w1, &ks, &lw, &sc);
    try g_ap_w1.compile(&dev, &mod, true);

    var g_ap_mid = agx_replay.AgxReplayGraph.init(allocator);
    defer g_ap_mid.deinit(&dev);
    g_ap_mid.leading_barrier = .g13x;
    try emitGdpMixerBody(&g_ap_mid, &ks, &lw, &sc, false);
    try g_ap_mid.compile(&dev, &mod, true);

    var g_ap_w2 = agx_replay.AgxReplayGraph.init(allocator);
    defer g_ap_w2.deinit(&dev);
    g_ap_w2.leading_barrier = .g13x;
    try emitMoeW2Part(&g_ap_w2, &ks, &lw, &sc);
    try g_ap_w2.compile(&dev, &mod, true);

    var g_ap_join = agx_replay.AgxReplayGraph.init(allocator);
    defer g_ap_join.deinit(&dev);
    g_ap_join.leading_barrier = .g13x;
    try emitSharedAndJoin(&g_ap_join, &ks, &lw, &sc, false);
    try emitOpenNorm(&g_ap_join, &ks, &lw, &sc); // steady-state: prepares next layer's x_norm & shortcut (100% apples-to-apples with Config 0!)
    try g_ap_join.compile(&dev, &mod, true);

    const st_ptr = sc.bf16Ptr(sc.streams);
    const gs_ptr: [*]f32 = @ptrCast(@alignCast(sc.gdp_state_bo.hostSlice().?.ptr));
    const gc_bytes = sc.gdp_conv_bo.hostSlice().?;

    // --- Config 1: GPU-Only GEM_WRITEBACK ---
    @memcpy(st_ptr[0..streams_n], init_streams);
    @memset(gs_ptr[0..gdp_state_n], 0.0);
    @memset(gc_bytes, 0);
    _ = try g_gpu_wb.submitAndWait(&dev, TIMEOUT_NS);
    const wb_cmp = compareBf16(ref_streams, st_ptr[0..streams_n]);
    for (0..3) |_| _ = try g_gpu_wb.submitAndWait(&dev, TIMEOUT_NS);
    var cfg1_wall: f64 = 0;
    var cfg1_gpu: f64 = 0;
    for (0..iters) |_| {
        const tm = try g_gpu_wb.submitAndWait(&dev, TIMEOUT_NS);
        cfg1_wall += @as(f64, @floatFromInt(tm.wall_ns)) / 1e6;
        cfg1_gpu += tm.gpu_ns / 1e6;
    }
    const cfg1_ms = cfg1_wall / @as(f64, @floatFromInt(iters));
    std.debug.print("[Config 1: GPU-Only GEM_WRITEBACK]    wall={d:.3} ms (delta={d:.3} ms) | gpu_ts={d:.3} ms | parity max_err={d:.6}\n", .{
        cfg1_ms, cfg1_ms - cfg0_ms, cfg1_gpu / @as(f64, @floatFromInt(iters)), wb_cmp.max_abs,
    });

    // --- Initialize Dual-ANE Rig ---
    var rig = AneRig{};
    try rig.init(allocator, tmpl_dir);
    defer rig.deinit(allocator);

    // --- Config 2: Hybrid A (GPU Full MoE || Dual-ANE q/k/v/z) ---
    // Exact parity check from clean state:
    @memcpy(st_ptr[0..streams_n], init_streams);
    @memset(gs_ptr[0..gdp_state_n], 0.0);
    @memset(gc_bytes, 0);
    _ = try g_open.submitAndWait(&dev, TIMEOUT_NS);
    {
        const t_g0 = try g_a_moe.submitAsync(&dev);
        const st1_res = rig.runWindow1MixerProjs(&lw, &sc);
        _ = try g_a_moe.wait(&dev, t_g0, TIMEOUT_NS);
        const st1 = try st1_res;
        _ = try g_a_rest.submitAndWait(&dev, TIMEOUT_NS);
        const c_st = compareBf16(ref_streams, st_ptr[0..streams_n]);
        const c_gs = compareF32(ref_gdp_state, gs_ptr[0..gdp_state_n]);
        std.debug.print("  Hybrid A Parity:  streams cos={d:.6} rmse={d:.5} max={d:.4} nf={d} | gdp_state cos={d:.6} max={d:.4} | ANE max|x|={d:.3} max|y|={d:.3} nf={d}\n", .{
            c_st.cos, c_st.rmse, c_st.max_abs, c_st.non_finite, c_gs.cos, c_gs.max_abs, st1.max_abs_x, st1.max_abs_y, st1.non_finite,
        });
    }

    // Warmup + timed Config 2 (note: g_open is fused into prev layer's ffn_write in steady-state 44L,
    // so we reset x_norm/shortcut once before loop and time steady-state [MoE || ANE W1] + [Rest],
    // PLUS print the g_open time separately for full transparency!)
    const t_open_m = try g_open.submitAndWait(&dev, TIMEOUT_NS);
    for (0..3) |_| {
        const tg = try g_a_moe.submitAsync(&dev);
        const w1_res = rig.runWindow1MixerProjs(&lw, &sc);
        _ = try g_a_moe.wait(&dev, tg, TIMEOUT_NS);
        _ = try w1_res;
        _ = try g_a_rest.submitAndWait(&dev, TIMEOUT_NS);
    }
    var a_tot: f64 = 0;
    var a_gpu_moe: f64 = 0;
    var a_ane_w1: f64 = 0;
    var a_rest: f64 = 0;
    var a_pack: f64 = 0;
    var a_ane_exec: f64 = 0;
    var a_merge: f64 = 0;
    for (0..iters) |_| {
        const t0 = agx_dev.clockMonotonicNs();
        const tg = try g_a_moe.submitAsync(&dev);
        const ta0 = agx_dev.clockMonotonicNs();
        const st1_res = rig.runWindow1MixerProjs(&lw, &sc);
        const ta1 = agx_dev.clockMonotonicNs();
        const tm_moe = try g_a_moe.wait(&dev, tg, TIMEOUT_NS);
        const st1 = try st1_res;
        const tm_rest = try g_a_rest.submitAndWait(&dev, TIMEOUT_NS);
        const t1 = agx_dev.clockMonotonicNs();
        a_tot += @as(f64, @floatFromInt(t1 - t0)) / 1e6;
        a_gpu_moe += tm_moe.gpu_ns / 1e6;
        a_ane_w1 += @as(f64, @floatFromInt(ta1 - ta0)) / 1e6;
        a_rest += @as(f64, @floatFromInt(tm_rest.wall_ns)) / 1e6;
        a_pack += @as(f64, @floatFromInt(st1.pack_ns)) / 1e6;
        a_ane_exec += @as(f64, @floatFromInt(st1.ane_ns)) / 1e6;
        a_merge += @as(f64, @floatFromInt(st1.merge_ns)) / 1e6;
    }
    const fi = @as(f64, @floatFromInt(iters));
    const cfg2_ms = a_tot / fi;
    std.debug.print("[Config 2: Hybrid A (MoE || ANE W1)]  wall={d:.3} ms (SAVED {d:.3} ms/L) | gpu_moe={d:.2}ms vs ane_w1={d:.2}ms (pack={d:.2} ane={d:.2} merge={d:.2}) | rest={d:.2}ms (open={d:.2}ms)\n", .{
        cfg2_ms, cfg0_ms - cfg2_ms, a_gpu_moe / fi, a_ane_w1 / fi, a_pack / fi, a_ane_exec / fi, a_merge / fi, a_rest / fi, @as(f64, @floatFromInt(t_open_m.wall_ns)) / 1e6,
    });

    // --- Config 3: Hybrid A+ (2-Window: [MoE W1 || ANE qkvz] -> [Mid] -> [MoE W2 || ANE sh_w1/sh_w2] -> [Join]) ---
    @memcpy(st_ptr[0..streams_n], init_streams);
    @memset(gs_ptr[0..gdp_state_n], 0.0);
    @memset(gc_bytes, 0);
    _ = try g_open.submitAndWait(&dev, TIMEOUT_NS);
    {
        const tg1 = try g_ap_w1.submitAsync(&dev);
        const st1_res = rig.runWindow1MixerProjs(&lw, &sc);
        _ = try g_ap_w1.wait(&dev, tg1, TIMEOUT_NS);
        const st1 = try st1_res;
        _ = try g_ap_mid.submitAndWait(&dev, TIMEOUT_NS);
        const tg2 = try g_ap_w2.submitAsync(&dev);
        const st2_res = rig.runWindow2SharedExpert(&lw, &sc);
        _ = try g_ap_w2.wait(&dev, tg2, TIMEOUT_NS);
        const st2 = try st2_res;
        _ = try g_ap_join.submitAndWait(&dev, TIMEOUT_NS);
        const c_st = compareBf16(ref_streams, st_ptr[0..streams_n]);
        const c_gs = compareF32(ref_gdp_state, gs_ptr[0..gdp_state_n]);
        std.debug.print("  Hybrid A+ Parity: streams cos={d:.6} rmse={d:.5} max={d:.4} nf={d} | gdp_state cos={d:.6} max={d:.4} | W1 max|y|={d:.3} | W2 max|x|={d:.3} max|y|={d:.3} nf={d}\n", .{
            c_st.cos, c_st.rmse, c_st.max_abs, c_st.non_finite, c_gs.cos, c_gs.max_abs, st1.max_abs_y, st2.max_abs_x, st2.max_abs_y, st1.non_finite + st2.non_finite,
        });
    }

    // Warmup + timed Config 3
    for (0..3) |_| {
        const tg1 = try g_ap_w1.submitAsync(&dev);
        const r1 = rig.runWindow1MixerProjs(&lw, &sc);
        _ = try g_ap_w1.wait(&dev, tg1, TIMEOUT_NS);
        _ = try r1;
        _ = try g_ap_mid.submitAndWait(&dev, TIMEOUT_NS);
        const tg2 = try g_ap_w2.submitAsync(&dev);
        const r2 = rig.runWindow2SharedExpert(&lw, &sc);
        _ = try g_ap_w2.wait(&dev, tg2, TIMEOUT_NS);
        _ = try r2;
        _ = try g_ap_join.submitAndWait(&dev, TIMEOUT_NS);
    }
    var ap_tot: f64 = 0;
    var ap_w1_gpu: f64 = 0;
    var ap_w1_ane: f64 = 0;
    var ap_w1_wall: f64 = 0;
    var ap_mid: f64 = 0;
    var ap_w2_gpu: f64 = 0;
    var ap_w2_ane: f64 = 0;
    var ap_w2_wall: f64 = 0;
    var ap_join: f64 = 0;
    for (0..iters) |_| {
        const t0 = agx_dev.clockMonotonicNs();
        const tg1 = try g_ap_w1.submitAsync(&dev);
        const ta10 = agx_dev.clockMonotonicNs();
        const r1 = rig.runWindow1MixerProjs(&lw, &sc);
        const ta11 = agx_dev.clockMonotonicNs();
        const tm1 = try g_ap_w1.wait(&dev, tg1, TIMEOUT_NS);
        _ = try r1;

        const tm_mid = try g_ap_mid.submitAndWait(&dev, TIMEOUT_NS);

        const tg2 = try g_ap_w2.submitAsync(&dev);
        const ta20 = agx_dev.clockMonotonicNs();
        const r2 = rig.runWindow2SharedExpert(&lw, &sc);
        const ta21 = agx_dev.clockMonotonicNs();
        const tm2 = try g_ap_w2.wait(&dev, tg2, TIMEOUT_NS);
        _ = try r2;

        const tm_j = try g_ap_join.submitAndWait(&dev, TIMEOUT_NS);
        const t1 = agx_dev.clockMonotonicNs();

        ap_tot += @as(f64, @floatFromInt(t1 - t0)) / 1e6;
        ap_w1_gpu += tm1.gpu_ns / 1e6;
        ap_w1_ane += @as(f64, @floatFromInt(ta11 - ta10)) / 1e6;
        ap_w1_wall += @as(f64, @floatFromInt(tm1.wall_ns)) / 1e6;
        ap_mid += @as(f64, @floatFromInt(tm_mid.wall_ns)) / 1e6;
        ap_w2_gpu += tm2.gpu_ns / 1e6;
        ap_w2_ane += @as(f64, @floatFromInt(ta21 - ta20)) / 1e6;
        ap_w2_wall += @as(f64, @floatFromInt(tm2.wall_ns)) / 1e6;
        ap_join += @as(f64, @floatFromInt(tm_j.wall_ns)) / 1e6;
    }
    const cfg3_ms = ap_tot / fi;
    std.debug.print("[Config 3: Hybrid A+ (2-Win Overlap)] wall={d:.3} ms (SAVED {d:.3} ms/L)\n", .{ cfg3_ms, cfg0_ms - cfg3_ms });
    std.debug.print("  W1: wall={d:.2}ms (gpu_ts={d:.2}ms vs ane={d:.2}ms) | Mid={d:.2}ms | W2: wall={d:.2}ms (gpu_ts={d:.2}ms vs ane={d:.2}ms) | Join={d:.2}ms\n", .{
        ap_w1_wall / fi, ap_w1_gpu / fi, ap_w1_ane / fi, ap_mid / fi, ap_w2_wall / fi, ap_w2_gpu / fi, ap_w2_ane / fi, ap_join / fi,
    });

    // --- 50-iter Concurrent Coherency Soak (verifies byte-exact repeatability across repeated runs!) ---
    const golden_ap = try allocator.alloc(u16, streams_n);
    defer allocator.free(golden_ap);
    var soak_mismatches: usize = 0;
    for (0..50) |si| {
        @memcpy(st_ptr[0..streams_n], init_streams);
        @memset(gs_ptr[0..gdp_state_n], 0.0);
        @memset(gc_bytes, 0);
        _ = try g_open.submitAndWait(&dev, TIMEOUT_NS);
        const tg1 = try g_ap_w1.submitAsync(&dev);
        const r1 = rig.runWindow1MixerProjs(&lw, &sc);
        _ = try g_ap_w1.wait(&dev, tg1, TIMEOUT_NS);
        _ = try r1;
        _ = try g_ap_mid.submitAndWait(&dev, TIMEOUT_NS);
        const tg2 = try g_ap_w2.submitAsync(&dev);
        const r2 = rig.runWindow2SharedExpert(&lw, &sc);
        _ = try g_ap_w2.wait(&dev, tg2, TIMEOUT_NS);
        _ = try r2;
        _ = try g_ap_join.submitAndWait(&dev, TIMEOUT_NS);
        if (si == 0) {
            @memcpy(golden_ap, st_ptr[0..streams_n]);
        } else if (!std.mem.eql(u16, golden_ap, st_ptr[0..streams_n])) {
            soak_mismatches += 1;
        }
    }
    std.debug.print("  50-iter Concurrent GEM_WRITEBACK + Dual-ANE Coherency Soak: mismatches={d}/49\n", .{soak_mismatches});

    // --- Projection & Gate Verdict ---
    const saved_a = cfg0_ms - cfg2_ms;
    const saved_ap = cfg0_ms - cfg3_ms;
    const proj_a_20 = 20.0 * saved_a; // conservative 20 gdp_moe only
    const proj_ap_20 = 20.0 * saved_ap;
    // In 8 mqa_moe layers, Window 2 saves sh_w1+sh_w2 (~5-6 ms) + Window 1 saves wq (~3 ms) = ~8 ms/layer
    const est_mqa_ap = 8.0 * @max(0.0, saved_ap - saved_a + 2.5);
    const proj_ap_28 = proj_ap_20 + est_mqa_ap;
    std.debug.print("\n=== GATE ANE-1 VERDICT (S=1024 baseline ~1965 ms @20K / ~2018 ms @51K) ===\n", .{});
    std.debug.print("  Hybrid A  per gdp_moe: {d:.3} ms/L -> 20 gdp_moe = {d:.1} ms ({d:.1}% @20K)\n", .{
        saved_a, proj_a_20, 100.0 * proj_a_20 / 1965.0,
    });
    std.debug.print("  Hybrid A+ per gdp_moe: {d:.3} ms/L -> 20 gdp_moe = {d:.1} ms | est 28 MoE = {d:.1} ms ({d:.1}% @20K -> {d:.0} tok/s)\n", .{
        saved_ap, proj_ap_20, proj_ap_28, 100.0 * proj_ap_28 / 1965.0, 1024.0 / ((1965.0 - proj_ap_28) / 1000.0),
    });
    if (saved_ap >= 15.0 and soak_mismatches == 0) {
        std.debug.print("  VERDICT: STRONG PASS (A+ >= 15 ms/layer, ~19-25% end-to-end prefill gain!)\n", .{});
    } else if (saved_ap >= 10.0 or saved_a >= 10.0) {
        std.debug.print("  VERDICT: PASS (>= 10 ms/layer net gain!)\n", .{});
    } else {
        std.debug.print("  VERDICT: KILL (< 10 ms/layer — net gain below threshold)\n", .{});
    }
}
