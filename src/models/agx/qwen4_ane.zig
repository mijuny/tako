//! Dual-ANE + Apple AGX S=512 overlapped prefill graph builder & chunk executor for Qwen4-35B-A3B.

const std = @import("std");
const agx_dev = @import("../../hal/apple/agx_device.zig");
const replay = @import("../../hal/apple/replay.zig");
const w = @import("qwen4_weights.zig");
const q4_sw = @import("../paged_kv/qwen4_weights.zig");

const PREFILL_TIMEOUT_NS: u64 = 180 * std.time.ns_per_s;

pub const AneLayerGraphs = struct {
    gdn_trunk_gpu: ?replay.AgxReplayGraph = null,
    gdn_qkv_lo_gpu: ?replay.AgxReplayGraph = null,
    gdn_core_gpu: ?replay.AgxReplayGraph = null,
    gdn_post_gpu: ?replay.AgxReplayGraph = null,
    gdn_qkv_hi_fb: ?replay.AgxReplayGraph = null,
    gdn_z_fb: ?replay.AgxReplayGraph = null,
    attn_pre_gpu: ?replay.AgxReplayGraph = null,
    attn_qkv_lo_gpu: ?replay.AgxReplayGraph = null,
    attn_post_gpu: ?replay.AgxReplayGraph = null,
    attn_pos0_tail_gpu: ?replay.AgxReplayGraph = null,
    attn_q_hi_fb: ?replay.AgxReplayGraph = null,
    moe_routed_gpu: replay.AgxReplayGraph,
    se_fb: ?replay.AgxReplayGraph = null,

    pub fn deinit(self: *AneLayerGraphs, dev: *agx_dev.AgxDevice) void {
        inline for (@typeInfo(AneLayerGraphs).@"struct".fields) |f| {
            replay.AgxReplayGraph.clearCache(dev, &@field(self, f.name));
        }
    }
};

pub const AneChunkGraphs = struct {
    layers: [q4_sw.NUM_LAYERS]AneLayerGraphs,
    final_combine: replay.AgxReplayGraph,
    inited_layers: usize = 0,
    final_inited: bool = false,

    pub fn deinit(self: *AneChunkGraphs, dev: *agx_dev.AgxDevice) void {
        if (self.final_inited) self.final_combine.deinit(dev);
        for (0..self.inited_layers) |l| self.layers[l].deinit(dev);
    }
};

pub fn getOrBuildChunkGraphs(model: anytype, bank: u1) !*AneChunkGraphs {
    if (model.ane_chunk_graphs[bank]) |cg| return cg;
    const S: u32 = q4_sw.MAX_BATCH;
    const HALF_S: u32 = S / 2;

    const cg = try model.allocator.create(AneChunkGraphs);
    errdefer model.allocator.destroy(cg);
    cg.inited_layers = 0;
    cg.final_inited = false;
    errdefer cg.deinit(model.dev);

    const full_dense = (model.ane_rig != null and model.ane_rig.?.mode == .full_dense);

    for (0..q4_sw.NUM_LAYERS) |l| {
        const lw = model.layers[l];
        var lg: AneLayerGraphs = .{ .moe_routed_gpu = replay.AgxReplayGraph.init(model.allocator) };
        errdefer lg.deinit(model.dev);

        if (!lw.is_full_attn) {
            const gc = model.gdn_caches[lw.gdn_slot];
            const cur_st = model.gdnStateAddr(gc, bank);

            lg.gdn_trunk_gpu = blk: {
                var gt = replay.AgxReplayGraph.init(model.allocator);
                errdefer gt.deinit(model.dev);
                if (l == 0) {
                    try model.recordEmbed(&gt, model.ioAddr(model.io_layout.tok_ids), model.dAddr(model.sl.hyper), S, q4_sw.HC_COUNT);
                } else {
                    try model.recordMoeCombine(&gt, model.dAddr(model.sl.hyper), S);
                }
                if (lw.has_ple) try model.recordPleLayer1(&gt, S, false);
                try model.recordHcMix(&gt, lw.attn_hc, model.dAddr(model.sl.hyper), S);
                if (!full_dense) {
                    try model.recordQmm8(&gt, lw.in_proj_qkv, model.dAddr(model.sl.mixed), model.dAddr(model.sl.gdn_qkv), 0, q4_sw.GDN_CONV_DIM, q4_sw.DIM, S, 0, .none);
                    try model.recordQmm8(&gt, lw.in_proj_a, model.dAddr(model.sl.mixed), model.dAddr(model.sl.gdn_a), 0, q4_sw.GDN_NV, q4_sw.DIM, S, 0, .none);
                    try model.recordQmm8(&gt, lw.in_proj_b, model.dAddr(model.sl.mixed), model.dAddr(model.sl.gdn_b), 0, q4_sw.GDN_NV, q4_sw.DIM, S, 0, .g13x);
                    try model.recordGdnPrefillCore(&gt, lw, gc, model.dAddr(model.sl.gdn_qkv_silu), model.dAddr(model.sl.gdn_a), model.dAddr(model.sl.gdn_b), cur_st, cur_st, S, true);
                    try gt.add(model.kernels.rmsnorm_gated, .{ q4_sw.GDN_NV, S, 1 }, .{
                        .x_addr = model.dAddr(model.sl.gdn_y),
                        .z_addr = model.dAddr(model.sl.gdn_z),
                        .w_addr = lw.gdn_norm_w,
                        .out_addr = model.dAddr(model.sl.gdn_norm_out),
                        .eps = q4_sw.RMS_EPS,
                    }, .g13x);
                    try model.recordQmm8(&gt, lw.out_proj_gdn, model.dAddr(model.sl.gdn_norm_out), model.dAddr(model.sl.hyper), model.dAddr(model.sl.hc_inject), q4_sw.DIM, q4_sw.GDN_VAL_DIM, S, 4, .g13x);
                    try model.recordHcMix(&gt, lw.mlp_hc, model.dAddr(model.sl.hyper), S);
                }
                try gt.compile(model.dev, &model.kmod, false);
                break :blk gt;
            };

            if (full_dense) {
                lg.gdn_qkv_lo_gpu = blk: {
                    var gq = replay.AgxReplayGraph.init(model.allocator);
                    errdefer gq.deinit(model.dev);
                    try model.recordQmm8(&gq, lw.in_proj_qkv, model.dAddr(model.sl.mixed), model.dAddr(model.sl.gdn_qkv), 0, q4_sw.GDN_CONV_DIM, q4_sw.DIM, HALF_S, 0, .none);
                    try model.recordQmm8(&gq, lw.in_proj_a, model.dAddr(model.sl.mixed), model.dAddr(model.sl.gdn_a), 0, q4_sw.GDN_NV, q4_sw.DIM, S, 0, .none);
                    try model.recordQmm8(&gq, lw.in_proj_b, model.dAddr(model.sl.mixed), model.dAddr(model.sl.gdn_b), 0, q4_sw.GDN_NV, q4_sw.DIM, S, 0, .g13x);
                    try gq.compile(model.dev, &model.kmod, false);
                    break :blk gq;
                };
                lg.gdn_core_gpu = blk: {
                    var gc_g = replay.AgxReplayGraph.init(model.allocator);
                    errdefer gc_g.deinit(model.dev);
                    try model.recordGdnPrefillCore(&gc_g, lw, gc, model.dAddr(model.sl.gdn_qkv_silu), model.dAddr(model.sl.gdn_a), model.dAddr(model.sl.gdn_b), cur_st, cur_st, S, false);
                    try gc_g.compile(model.dev, &model.kmod, false);
                    break :blk gc_g;
                };
                lg.gdn_post_gpu = blk: {
                    var gp_g = replay.AgxReplayGraph.init(model.allocator);
                    errdefer gp_g.deinit(model.dev);
                    try gp_g.add(model.kernels.rmsnorm_gated, .{ q4_sw.GDN_NV, S, 1 }, .{
                        .x_addr = model.dAddr(model.sl.gdn_y),
                        .z_addr = model.dAddr(model.sl.gdn_z),
                        .w_addr = lw.gdn_norm_w,
                        .out_addr = model.dAddr(model.sl.gdn_norm_out),
                        .eps = q4_sw.RMS_EPS,
                    }, .g13x);
                    try model.recordQmm8(&gp_g, lw.out_proj_gdn, model.dAddr(model.sl.gdn_norm_out), model.dAddr(model.sl.hyper), model.dAddr(model.sl.hc_inject), q4_sw.DIM, q4_sw.GDN_VAL_DIM, S, 4, .g13x);
                    try model.recordHcMix(&gp_g, lw.mlp_hc, model.dAddr(model.sl.hyper), S);
                    try gp_g.compile(model.dev, &model.kmod, false);
                    break :blk gp_g;
                };
            }
        } else {
            lg.attn_pre_gpu = blk: {
                var gp = replay.AgxReplayGraph.init(model.allocator);
                errdefer gp.deinit(model.dev);
                try model.recordMoeCombine(&gp, model.dAddr(model.sl.hyper), S);
                try model.recordHcMix(&gp, lw.attn_hc, model.dAddr(model.sl.hyper), S);
                if (!full_dense) {
                    try model.recordQmm8(&gp, lw.q_proj, model.dAddr(model.sl.mixed), model.dAddr(model.sl.attn_qg), 0, q4_sw.ATTN_QG_DIM, q4_sw.DIM, S, 0, .none);
                    try model.recordQmm8(&gp, lw.k_proj, model.dAddr(model.sl.mixed), model.dAddr(model.sl.attn_k), 0, q4_sw.ATTN_KV_DIM, q4_sw.DIM, S, 0, .none);
                    try model.recordQmm8(&gp, lw.v_proj, model.dAddr(model.sl.mixed), model.dAddr(model.sl.attn_v), 0, q4_sw.ATTN_KV_DIM, q4_sw.DIM, S, 0, .g13x);
                }
                try gp.compile(model.dev, &model.kmod, false);
                break :blk gp;
            };
            if (full_dense) {
                lg.attn_qkv_lo_gpu = blk: {
                    var gqkv = replay.AgxReplayGraph.init(model.allocator);
                    errdefer gqkv.deinit(model.dev);
                    try model.recordQmm8(&gqkv, lw.q_proj, model.dAddr(model.sl.mixed), model.dAddr(model.sl.attn_qg), 0, q4_sw.ATTN_QG_DIM, q4_sw.DIM, HALF_S, 0, .none);
                    try model.recordQmm8(&gqkv, lw.k_proj, model.dAddr(model.sl.mixed), model.dAddr(model.sl.attn_k), 0, q4_sw.ATTN_KV_DIM, q4_sw.DIM, S, 0, .none);
                    try model.recordQmm8(&gqkv, lw.v_proj, model.dAddr(model.sl.mixed), model.dAddr(model.sl.attn_v), 0, q4_sw.ATTN_KV_DIM, q4_sw.DIM, S, 0, .g13x);
                    try gqkv.compile(model.dev, &model.kmod, false);
                    break :blk gqkv;
                };
            }
            lg.attn_post_gpu = blk: {
                var gq = replay.AgxReplayGraph.init(model.allocator);
                errdefer gq.deinit(model.dev);
                try model.recordQmm8(&gq, lw.o_proj, model.dAddr(model.sl.attn_out), model.dAddr(model.sl.hyper), model.dAddr(model.sl.hc_inject), q4_sw.DIM, q4_sw.ATTN_Q_DIM, S, 4, .g13x);
                try model.recordHcMix(&gq, lw.mlp_hc, model.dAddr(model.sl.hyper), S);
                try gq.compile(model.dev, &model.kmod, false);
                break :blk gq;
            };
            lg.attn_pos0_tail_gpu = blk: {
                var gt0 = replay.AgxReplayGraph.init(model.allocator);
                errdefer gt0.deinit(model.dev);
                const ac = model.attn_caches[lw.attn_slot];
                const kv_base = model.attn_kv_buf.gpu_va;
                try model.recordAttnQkRope(&gt0, kv_base, ac, model.dAddr(model.sl.attn_qg), model.dAddr(model.sl.attn_k), model.dAddr(model.sl.attn_v), lw.q_norm, lw.k_norm, model.dAddr(model.sl.attn_q), 0, S, 0);
                try gt0.add(model.kernels.attn_flash_q8, .{ q4_sw.ATTN_NH, (S + 15) / 16, 1 }, .{
                    .q_addr = model.dAddr(model.sl.attn_q),
                    .qg_addr = model.dAddr(model.sl.attn_qg),
                    .k_cache_addr = kv_base + ac.k_off,
                    .v_cache_addr = kv_base + ac.v_off,
                    .k_scale_addr = kv_base + ac.ks_off,
                    .v_scale_addr = kv_base + ac.vs_off,
                    .out_addr = model.dAddr(model.sl.attn_out),
                    .pos0 = 0,
                    .max_ctx = model.max_ctx,
                    .scale = 1.0 / @sqrt(@as(f32, q4_sw.ATTN_HD)),
                    .S = S,
                }, .g13x);
                try model.recordQmm8(&gt0, lw.o_proj, model.dAddr(model.sl.attn_out), model.dAddr(model.sl.hyper), model.dAddr(model.sl.hc_inject), q4_sw.DIM, q4_sw.ATTN_Q_DIM, S, 4, .g13x);
                try model.recordHcMix(&gt0, lw.mlp_hc, model.dAddr(model.sl.hyper), S);
                try gt0.compile(model.dev, &model.kmod, false);
                break :blk gt0;
            };
        }

        // Routed 256-expert Q4 MoE + sh_expert_gate (overlaps Dual-ANE Shared Expert [0..511] 100%!)
        try lg.moe_routed_gpu.add(model.kernels.moe_router_gemm, .{ q4_sw.NUM_EXPERTS / 32, (S + 63) / 64, 1 }, .{
            .x_addr = model.dAddr(model.sl.mixed),
            .w_addr = lw.router_w,
            .out_addr = model.dAddr(model.sl.router_logits),
            .dim = q4_sw.DIM,
            .num_experts = q4_sw.NUM_EXPERTS,
            .S = S,
        }, .none);
        try model.recordQmm8(&lg.moe_routed_gpu, lw.sh_expert_gate, model.dAddr(model.sl.mixed), model.dAddr(model.sl.sh_egate), 0, 1, q4_sw.DIM, S, 0, .g13x);
        try lg.moe_routed_gpu.add(model.kernels.moe_router, .{ (S + 3) / 4, 1, 1 }, .{
            .x_addr = model.dAddr(model.sl.router_logits),
            .w_addr = 0,
            .idx_out_addr = model.dAddr(model.sl.top8_idx),
            .w_out_addr = model.dAddr(model.sl.top8_w),
            .dim = S,
            .num_experts = q4_sw.NUM_EXPERTS,
            .top_k = q4_sw.TOP_K,
            .phase = 1,
        }, .g13x);
        try model.recordRoutedMoePrefill(&lg.moe_routed_gpu, lw, S);
        try lg.moe_routed_gpu.compile(model.dev, &model.kmod, false);

        cg.layers[l] = lg;
        cg.inited_layers = l + 1;
    }

    cg.final_combine = blk: {
        var gf = replay.AgxReplayGraph.init(model.allocator);
        errdefer gf.deinit(model.dev);
        try model.recordMoeCombine(&gf, model.dAddr(model.sl.hyper), S);
        try gf.compile(model.dev, &model.kmod, false);
        break :blk gf;
    };
    cg.final_inited = true;

    model.ane_chunk_graphs[bank] = cg;
    return cg;
}

fn runLazySeFallback(model: anytype, slot: *?replay.AgxReplayGraph, lw: q4_sw.LayerWeights) !void {
    const S: u32 = q4_sw.MAX_BATCH;
    if (slot.* == null) {
        var g = replay.AgxReplayGraph.init(model.allocator);
        errdefer g.deinit(model.dev);
        try g.add(model.kernels.sh_gate_up_s2, .{ q4_sw.SHARED_INTER / 4, S / 2, 1 }, .{
            .x_addr = model.dAddr(model.sl.mixed),
            .gw_addr = lw.sh_gate.w,
            .gs_addr = lw.sh_gate.s,
            .gb_addr = lw.sh_gate.b,
            .uw_addr = lw.sh_up.w,
            .us_addr = lw.sh_up.s,
            .ub_addr = lw.sh_up.b,
            .out_addr = model.dAddr(model.sl.sh_mid),
            .H = q4_sw.SHARED_INTER,
            .K = q4_sw.DIM,
        }, .g13x);
        try model.recordQmm8(&g, lw.sh_down, model.dAddr(model.sl.sh_mid), model.dAddr(model.sl.sh_out), 0, q4_sw.DIM, q4_sw.SHARED_INTER, S, 0, .g13x);
        try g.compile(model.dev, &model.kmod, false);
        slot.* = g;
    }
    _ = try slot.*.?.submitAndWait(model.dev, PREFILL_TIMEOUT_NS);
}

fn runLazyQmmFallback(
    model: anytype,
    slot: *?replay.AgxReplayGraph,
    lin: q4_sw.QuantLinear,
    x_addr: u64,
    y_addr: u64,
    M: u32,
    K: u32,
    S: u32,
) !void {
    if (slot.* == null) {
        var g = replay.AgxReplayGraph.init(model.allocator);
        errdefer g.deinit(model.dev);
        try model.recordQmm8(&g, lin, x_addr, y_addr, 0, M, K, S, 0, .g13x);
        try g.compile(model.dev, &model.kmod, false);
        slot.* = g;
    }
    _ = try slot.*.?.submitAndWait(model.dev, PREFILL_TIMEOUT_NS);
}

pub fn runChunk512(
    model: anytype,
    bank: u1,
    pos0: u32,
    compute_head: bool,
    do_mtp_observe: bool,
    is_first_mtp: bool,
    mtp_pos0: u32,
) !u32 {
    const S: u32 = q4_sw.MAX_BATCH;
    const HALF_S: u32 = S / 2;
    const rig = model.ane_rig.?;
    const full_dense = (rig.mode == .full_dense);
    const cg = try getOrBuildChunkGraphs(model, bank);

    const sc_base = model.scratch_buf.hostSlice().?.ptr;
    const mixed_ptr: [*]const u16 = @ptrCast(@alignCast(sc_base + @as(usize, @intCast(model.sl.mixed))));
    const gdn_qkv_ptr: [*]u16 = @ptrCast(@alignCast(sc_base + @as(usize, @intCast(model.sl.gdn_qkv))));
    const gdn_z_ptr: [*]u16 = @ptrCast(@alignCast(sc_base + @as(usize, @intCast(model.sl.gdn_z))));
    const attn_qg_ptr: [*]u16 = @ptrCast(@alignCast(sc_base + @as(usize, @intCast(model.sl.attn_qg))));
    const sh_out_ptr: [*]u16 = @ptrCast(@alignCast(sc_base + @as(usize, @intCast(model.sl.sh_out))));

    for (0..q4_sw.NUM_LAYERS) |l| {
        const lw = model.layers[l];
        const lg = &cg.layers[l];

        if (!lw.is_full_attn) {
            _ = try lg.gdn_trunk_gpu.?.submitAndWait(model.dev, PREFILL_TIMEOUT_NS);
            if (full_dense) {
                const t_qkv = try lg.gdn_qkv_lo_gpu.?.submitAsync(model.dev);
                const qkv_ok = rig.isUsable() and (if (rig.runLinear256Hi8K(false, lw.gdn_slot, mixed_ptr, gdn_qkv_ptr)) true else |_| false);
                _ = try lg.gdn_qkv_lo_gpu.?.wait(model.dev, t_qkv, PREFILL_TIMEOUT_NS);
                if (!qkv_ok) {
                    try runLazyQmmFallback(model, &lg.gdn_qkv_hi_fb, lw.in_proj_qkv, model.dAddr(model.sl.mixed) + @as(u64, HALF_S) * q4_sw.DIM * 2, model.dAddr(model.sl.gdn_qkv) + @as(u64, HALF_S) * q4_sw.GDN_CONV_DIM * 2, q4_sw.GDN_CONV_DIM, q4_sw.DIM, HALF_S);
                }

                const t_core = try lg.gdn_core_gpu.?.submitAsync(model.dev);
                const z_ok = rig.isUsable() and (if (rig.runGdnZ512(lw.gdn_slot, mixed_ptr, gdn_z_ptr)) true else |_| false);
                _ = try lg.gdn_core_gpu.?.wait(model.dev, t_core, PREFILL_TIMEOUT_NS);
                if (!z_ok) {
                    try runLazyQmmFallback(model, &lg.gdn_z_fb, lw.in_proj_z, model.dAddr(model.sl.mixed), model.dAddr(model.sl.gdn_z), q4_sw.GDN_VAL_DIM, q4_sw.DIM, S);
                }

                _ = try lg.gdn_post_gpu.?.submitAndWait(model.dev, PREFILL_TIMEOUT_NS);
            }
        } else {
            _ = try lg.attn_pre_gpu.?.submitAndWait(model.dev, PREFILL_TIMEOUT_NS);
            if (full_dense) {
                const t_qg = try lg.attn_qkv_lo_gpu.?.submitAsync(model.dev);
                const qg_ok = rig.isUsable() and (if (rig.runLinear256Hi8K(true, lw.attn_slot, mixed_ptr, attn_qg_ptr)) true else |_| false);
                _ = try lg.attn_qkv_lo_gpu.?.wait(model.dev, t_qg, PREFILL_TIMEOUT_NS);
                if (!qg_ok) {
                    try runLazyQmmFallback(model, &lg.attn_q_hi_fb, lw.q_proj, model.dAddr(model.sl.mixed) + @as(u64, HALF_S) * q4_sw.DIM * 2, model.dAddr(model.sl.attn_qg) + @as(u64, HALF_S) * q4_sw.ATTN_QG_DIM * 2, q4_sw.ATTN_QG_DIM, q4_sw.DIM, HALF_S);
                }
            }
            if (pos0 == 0) {
                _ = try lg.attn_pos0_tail_gpu.?.submitAndWait(model.dev, PREFILL_TIMEOUT_NS);
            } else {
                model.releaseScratchGraph();
                model.scratch_graph = blk: {
                    var ga = replay.AgxReplayGraph.init(model.allocator);
                    errdefer ga.deinit(model.dev);
                    const ac = model.attn_caches[lw.attn_slot];
                    const kv_base = model.attn_kv_buf.gpu_va;
                    try model.recordAttnQkRope(&ga, kv_base, ac, model.dAddr(model.sl.attn_qg), model.dAddr(model.sl.attn_k), model.dAddr(model.sl.attn_v), lw.q_norm, lw.k_norm, model.dAddr(model.sl.attn_q), pos0, S, 0);
                    try model.recordAttnSdpaOrFlash(&ga, kv_base, ac, model.dAddr(model.sl.attn_q), model.dAddr(model.sl.attn_qg), model.dAddr(model.sl.attn_out), pos0, S, 0, 0);
                    try ga.compile(model.dev, &model.kmod, false);
                    break :blk ga;
                };
                _ = try model.scratch_graph.?.submitAndWait(model.dev, PREFILL_TIMEOUT_NS);
                _ = try lg.attn_post_gpu.?.submitAndWait(model.dev, PREFILL_TIMEOUT_NS);
            }
        }

        const t_moe = try lg.moe_routed_gpu.submitAsync(model.dev);
        const se_ok = rig.isUsable() and (if (rig.runSharedExpert512(l, mixed_ptr, sh_out_ptr)) true else |_| false);
        _ = try lg.moe_routed_gpu.wait(model.dev, t_moe, PREFILL_TIMEOUT_NS);
        if (!se_ok) try runLazySeFallback(model, &lg.se_fb, lw);
    }

    if (compute_head or do_mtp_observe) {
        model.releaseScratchGraph();
        model.scratch_graph = blk: {
            var gt = replay.AgxReplayGraph.init(model.allocator);
            errdefer gt.deinit(model.dev);
            try model.recordMoeCombine(&gt, model.dAddr(model.sl.hyper), S);
            if (compute_head) try model.recordStandardHead(&gt, S);
            if (do_mtp_observe) try model.recordPrefillMtpObserve(&gt, S, is_first_mtp, mtp_pos0);
            try gt.compile(model.dev, &model.kmod, false);
            break :blk gt;
        };
        _ = try model.scratch_graph.?.submitAndWait(model.dev, PREFILL_TIMEOUT_NS);
    } else {
        _ = try cg.final_combine.submitAndWait(model.dev, PREFILL_TIMEOUT_NS);
    }

    if (rig.isUsable()) model.ane_chunks += 1;
    return 400;
}
