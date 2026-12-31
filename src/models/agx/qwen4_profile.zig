//! Hardware micro-breakdown profiler for Apple AGX Qwen4-35B-A3B (`--profile`).

const std = @import("std");
const agx_dev = @import("../../hal/apple/agx_device.zig");
const replay = @import("../../hal/apple/replay.zig");
const q4_glsl = @import("../../kernels/glsl/qwen4_abi.zig");
const w = @import("qwen4_weights.zig");
const q4_sw = @import("../paged_kv/qwen4_weights.zig");
const q4_ane_graph = @import("qwen4_ane.zig");

const PREFILL_TIMEOUT_NS: u64 = 180 * std.time.ns_per_s;

fn timeGraph(dev: *agx_dev.AgxDevice, g: *replay.AgxReplayGraph, iters: usize) !f64 {
    _ = try g.submitAndWait(dev, PREFILL_TIMEOUT_NS);
    const t0 = agx_dev.clockMonotonicNs();
    for (0..iters) |_| _ = try g.submitAndWait(dev, PREFILL_TIMEOUT_NS);
    return @as(f64, @floatFromInt(agx_dev.clockMonotonicNs() - t0)) / @as(f64, @floatFromInt(iters)) / 1e6;
}

fn compileAndTime(model: anytype, g: *replay.AgxReplayGraph, iters: usize) !f64 {
    try g.compile(model.dev, &model.kmod, false);
    return timeGraph(model.dev, g, iters);
}

pub fn run(model: anytype) !void {
    if (model.max_ctx < 66) return error.ContextFull;
    model.live_kv_blocks.clear();
    model.live_mtp_blocks.clear();
    defer {
        model.live_kv_blocks.clear();
        model.live_mtp_blocks.clear();
    }
    const seed_toks = [_]u32{ 100, 200, 300, 400 };
    _ = try model.prefillForMtp(&seed_toks);

    std.debug.print("\n=== QWEN4 AGX DECODE BREAKDOWN (S=1 vs S=2 MTP, 40 layers) ===\n", .{});
    inline for (.{ @as(u32, 1), @as(u32, 2) }) |S| {
        const GIdx = enum(usize) { hc, gdn_in, gdn_cd, gdn_out, attn_qkv, sdpa0, sdpa50k, moe_sh, moe_gu, moe_dn, head };
        var gs: [11]replay.AgxReplayGraph = undefined;
        for (&gs) |*g| g.* = replay.AgxReplayGraph.init(model.allocator);
        defer for (&gs) |*g| g.deinit(model.dev);

        for (model.layers) |lw| {
            try model.recordHcMix(&gs[@intFromEnum(GIdx.hc)], lw.attn_hc, model.dAddr(model.sl.hyper), S);
            try model.recordHcMix(&gs[@intFromEnum(GIdx.hc)], lw.mlp_hc, model.dAddr(model.sl.hyper), S);
            if (!lw.is_full_attn) {
                const gc = model.gdn_caches[lw.gdn_slot];
                try model.recordQmm8(&gs[@intFromEnum(GIdx.gdn_in)], lw.in_proj_qkv, model.dAddr(model.sl.mixed), model.dAddr(model.sl.gdn_qkv), 0, q4_sw.GDN_CONV_DIM, q4_sw.DIM, S, 0, .none);
                try model.recordQmm8(&gs[@intFromEnum(GIdx.gdn_in)], lw.in_proj_z, model.dAddr(model.sl.mixed), model.dAddr(model.sl.gdn_z), 0, q4_sw.GDN_VAL_DIM, q4_sw.DIM, S, 0, .none);
                try model.recordQmm8(&gs[@intFromEnum(GIdx.gdn_in)], lw.in_proj_a, model.dAddr(model.sl.mixed), model.dAddr(model.sl.gdn_a), 0, q4_sw.GDN_NV, q4_sw.DIM, S, 0, .none);
                try model.recordQmm8(&gs[@intFromEnum(GIdx.gdn_in)], lw.in_proj_b, model.dAddr(model.sl.mixed), model.dAddr(model.sl.gdn_b), 0, q4_sw.GDN_NV, q4_sw.DIM, S, 0, .g13x);

                try gs[@intFromEnum(GIdx.gdn_cd)].add(model.kernels.gdn_conv, .{ 64, 1, 1 }, .{
                    .x_addr = model.dAddr(model.sl.gdn_qkv),
                    .state_addr = model.gdnAddr(gc.conv_off),
                    .w_addr = lw.gdn_conv_w,
                    .out_addr = model.dAddr(model.sl.gdn_qkv_silu),
                    .C = q4_sw.GDN_CONV_DIM,
                    .key_dim = q4_sw.GDN_KEY_DIM,
                    .S = S,
                    .eps = q4_sw.RMS_EPS,
                    .mode = 2,
                }, .g13x);
                try gs[@intFromEnum(GIdx.gdn_cd)].add(model.kernels.gdn_delta, .{ q4_sw.GDN_DV / 16, q4_sw.GDN_NV, 1 }, .{
                    .qkv_addr = model.dAddr(model.sl.gdn_qkv_silu),
                    .a_addr = model.dAddr(model.sl.gdn_a),
                    .b_addr = model.dAddr(model.sl.gdn_b),
                    .A_log_addr = lw.gdn_A_log,
                    .dt_bias_addr = lw.gdn_dt_bias,
                    .state_addr = model.gdnStateAddr(gc, 0),
                    .state_out_addr = model.gdnStateAddr(gc, 0),
                    .y_addr = model.dAddr(model.sl.gdn_y),
                    .z_addr = model.dAddr(model.sl.gdn_z),
                    .norm_w_addr = lw.gdn_norm_w,
                    .norm_out_addr = model.dAddr(model.sl.gdn_norm_out),
                    .sync_addr = model.dAddr(model.sl.gdn_sync),
                    .S = S,
                    .flags = 7,
                    .eps = q4_sw.RMS_EPS,
                }, .g13x);
                try model.recordQmm8(&gs[@intFromEnum(GIdx.gdn_out)], lw.out_proj_gdn, model.dAddr(model.sl.gdn_norm_out), model.dAddr(model.sl.hyper), model.dAddr(model.sl.hc_inject), q4_sw.DIM, q4_sw.GDN_VAL_DIM, S, 4, .g13x);
            } else {
                const ac = model.attn_caches[lw.attn_slot];
                const kv_base = model.attn_kv_buf.gpu_va;
                try model.recordQmm8(&gs[@intFromEnum(GIdx.attn_qkv)], lw.q_proj, model.dAddr(model.sl.mixed), model.dAddr(model.sl.attn_qg), 0, q4_sw.ATTN_QG_DIM, q4_sw.DIM, S, 0, .none);
                try model.recordQmm8(&gs[@intFromEnum(GIdx.attn_qkv)], lw.k_proj, model.dAddr(model.sl.mixed), model.dAddr(model.sl.attn_k), 0, q4_sw.ATTN_KV_DIM, q4_sw.DIM, S, 0, .none);
                try model.recordQmm8(&gs[@intFromEnum(GIdx.attn_qkv)], lw.v_proj, model.dAddr(model.sl.mixed), model.dAddr(model.sl.attn_v), 0, q4_sw.ATTN_KV_DIM, q4_sw.DIM, S, 0, .g13x);
                try model.recordAttnQkRope(&gs[@intFromEnum(GIdx.attn_qkv)], kv_base, ac, model.dAddr(model.sl.attn_qg), model.dAddr(model.sl.attn_k), model.dAddr(model.sl.attn_v), lw.q_norm, lw.k_norm, model.dAddr(model.sl.attn_q), 64, S, 0);
                try model.recordQmm8(&gs[@intFromEnum(GIdx.attn_qkv)], lw.o_proj, model.dAddr(model.sl.attn_out), model.dAddr(model.sl.hyper), model.dAddr(model.sl.hc_inject), q4_sw.DIM, q4_sw.ATTN_Q_DIM, S, 4, .g13x);

                try model.recordAttnSdpaOrFlash(&gs[@intFromEnum(GIdx.sdpa0)], kv_base, ac, model.dAddr(model.sl.attn_q), model.dAddr(model.sl.attn_qg), model.dAddr(model.sl.attn_out), 64, S, 0, 0);
                if (model.max_ctx > 52000) {
                    try model.recordAttnSdpaOrFlash(&gs[@intFromEnum(GIdx.sdpa50k)], kv_base, ac, model.dAddr(model.sl.attn_q), model.dAddr(model.sl.attn_qg), model.dAddr(model.sl.attn_out), 51200, S, @TypeOf(model.*).splitBucket(51200), 0);
                }
            }
            const gsh = &gs[@intFromEnum(GIdx.moe_sh)];
            try gsh.add(model.kernels.moe_router, .{ q4_sw.NUM_EXPERTS / 4, if (S == 2) 1 else S, 1 }, .{
                .x_addr = model.dAddr(model.sl.mixed),
                .w_addr = lw.router_w,
                .idx_out_addr = model.dAddr(model.sl.router_logits),
                .dim = q4_sw.DIM,
                .num_experts = q4_sw.NUM_EXPERTS,
                .top_k = q4_sw.TOP_K,
                .phase = if (S == 2) 2 else 0,
            }, .none);
            const sh_args: q4_glsl.ShGateUpArgs = .{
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
            };
            if (S == 2) try gsh.add(model.kernels.sh_gate_up_s2, .{ q4_sw.SHARED_INTER / 4, 1, 1 }, sh_args, .none) else try gsh.add(model.kernels.sh_gate_up, .{ q4_sw.SHARED_INTER / 4, 1, 1 }, sh_args, .none);
            try model.recordQmm8(gsh, lw.sh_expert_gate, model.dAddr(model.sl.mixed), model.dAddr(model.sl.sh_egate), 0, 1, q4_sw.DIM, S, 0, .g13x);
            try gsh.add(model.kernels.moe_router, .{ 1, 1, 1 }, .{
                .x_addr = model.dAddr(model.sl.router_logits),
                .w_addr = 0,
                .idx_out_addr = model.dAddr(model.sl.top8_idx),
                .w_out_addr = model.dAddr(model.sl.top8_w),
                .dim = S,
                .num_experts = q4_sw.NUM_EXPERTS,
                .top_k = q4_sw.TOP_K,
                .phase = 1,
            }, .none);
            try model.recordQmm8(gsh, lw.sh_down, model.dAddr(model.sl.sh_mid), model.dAddr(model.sl.sh_out), 0, q4_sw.DIM, q4_sw.SHARED_INTER, S, 0, .g13x);

            if (S == 2) {
                try gs[@intFromEnum(GIdx.moe_gu)].add(model.kernels.moe_gate_up_s2, .{ q4_sw.MOE_INTER / 4, 16, 1 }, .{
                    .x_addr = model.dAddr(model.sl.mixed),
                    .gw_addr = lw.exp_gate.w,
                    .gs_addr = lw.exp_gate.s,
                    .gb_addr = lw.exp_gate.b,
                    .uw_addr = lw.exp_up.w,
                    .us_addr = lw.exp_up.s,
                    .ub_addr = lw.exp_up.b,
                    .idx_addr = model.dAddr(model.sl.top8_idx),
                    .out_addr = model.dAddr(model.sl.moe_mid),
                    .H = q4_sw.MOE_INTER,
                    .K = q4_sw.DIM,
                    .top_k = q4_sw.TOP_K,
                    .group_size = 64,
                    .S = 2,
                }, .g13x);
            } else {
                try gs[@intFromEnum(GIdx.moe_gu)].add(model.kernels.moe_gate_up, .{ q4_sw.MOE_INTER / 4, q4_sw.TOP_K, 1 }, .{
                    .x_addr = model.dAddr(model.sl.mixed),
                    .gw_addr = lw.exp_gate.w,
                    .gs_addr = lw.exp_gate.s,
                    .gb_addr = lw.exp_gate.b,
                    .uw_addr = lw.exp_up.w,
                    .us_addr = lw.exp_up.s,
                    .ub_addr = lw.exp_up.b,
                    .idx_addr = model.dAddr(model.sl.top8_idx),
                    .out_addr = model.dAddr(model.sl.moe_mid),
                    .H = q4_sw.MOE_INTER,
                    .K = q4_sw.DIM,
                    .top_k = q4_sw.TOP_K,
                    .group_size = 64,
                }, .g13x);
            }
            try gs[@intFromEnum(GIdx.moe_dn)].add(model.kernels.moe_down_fused, .{ q4_sw.DIM / 4, S, 1 }, .{
                .mid_addr = model.dAddr(model.sl.moe_mid),
                .w_addr = lw.exp_down.w,
                .s_addr = lw.exp_down.s,
                .b_addr = lw.exp_down.b,
                .idx_addr = model.dAddr(model.sl.top8_idx),
                .rw_addr = model.dAddr(model.sl.top8_w),
                .sh_out_addr = model.dAddr(model.sl.sh_out),
                .sh_egate_addr = model.dAddr(model.sl.sh_egate),
                .hc_inject_addr = model.dAddr(model.sl.hc_inject),
                .hyper_addr = model.dAddr(model.sl.hyper),
                .M = q4_sw.DIM,
                .K = q4_sw.MOE_INTER,
            }, .g13x);
        }
        try gs[@intFromEnum(GIdx.head)].add(if (S == 2) model.kernels.qmm_affine6_s2 else model.kernels.qmm_affine6, .{ (q4_sw.VOCAB + 3) / 4, 1, 1 }, .{
            .x_addr = model.dAddr(model.sl.mixed),
            .w_addr = model.lm_head.w,
            .s_addr = model.lm_head.s,
            .b_addr = model.lm_head.b,
            .y_addr = model.dAddr(model.sl.logits_bf16),
            .M = q4_sw.VOCAB,
            .K = q4_sw.DIM,
            .group_size = model.lm_head.group_size,
            .S = S,
        }, .g13x);

        for (&gs, 0..) |*g, idx| {
            if (idx == @intFromEnum(GIdx.sdpa50k) and model.max_ctx <= 52000) continue;
            try g.compile(model.dev, &model.kmod, false);
        }
        _ = try gs[@intFromEnum(GIdx.moe_sh)].submitAndWait(model.dev, PREFILL_TIMEOUT_NS);

        var t: [11]f64 = .{0.0} ** 11;
        for (&gs, 0..) |*g, idx| {
            if (idx == @intFromEnum(GIdx.sdpa50k) and model.max_ctx <= 52000) continue;
            t[idx] = try timeGraph(model.dev, g, 5);
        }

        var t_sdpa50k_sc: f64 = 0.0;
        if (model.max_ctx > 52000) {
            const kv_base = model.attn_kv_buf.gpu_va;
            const nsp = @TypeOf(model.*).bucketNumSplits(@TypeOf(model.*).splitBucket(51200), S);
            var g_sc = replay.AgxReplayGraph.init(model.allocator);
            defer g_sc.deinit(model.dev);
            var g_dec: [4]replay.AgxReplayGraph = undefined;
            for (&g_dec) |*g| g.* = replay.AgxReplayGraph.init(model.allocator);
            defer for (&g_dec) |*g| g.deinit(model.dev);

            const k_stride: u32 = (model.max_ctx + 31) & ~@as(u32, 31);
            const max_tiles: u32 = (model.max_ctx + 127) / 128;
            const scale: f32 = 1.0 / @sqrt(@as(f32, q4_sw.ATTN_HD));
            for (model.layers) |lw| {
                if (!lw.is_full_attn) continue;
                const ac = model.attn_caches[lw.attn_slot];
                try g_sc.add(model.kernels.attn_sdpa_q8, .{ q4_sw.ATTN_NKV, S, nsp }, .{
                    .q_addr = model.dAddr(model.sl.attn_q),
                    .qg_addr = model.dAddr(model.sl.attn_qg),
                    .k_cache_addr = kv_base + ac.k_off,
                    .v_cache_addr = kv_base + ac.v_off,
                    .k_scale_addr = kv_base + ac.ks_off,
                    .v_scale_addr = kv_base + ac.vs_off,
                    .out_addr = model.dAddr(model.sl.attn_out),
                    .split_addr = model.dAddr(model.sl.attn_split),
                    .pos0 = 51200,
                    .max_ctx = model.max_ctx,
                    .scale = scale,
                    .num_splits = nsp,
                    .phase = 1,
                    .s_total = S,
                }, .g13x);
                try g_sc.add(model.kernels.attn_sdpa_q8, .{ q4_sw.ATTN_NH, S, 1 }, .{
                    .q_addr = model.dAddr(model.sl.attn_q),
                    .qg_addr = model.dAddr(model.sl.attn_qg),
                    .k_cache_addr = kv_base + ac.k_off,
                    .v_cache_addr = kv_base + ac.v_off,
                    .k_scale_addr = kv_base + ac.ks_off,
                    .v_scale_addr = kv_base + ac.vs_off,
                    .out_addr = model.dAddr(model.sl.attn_out),
                    .split_addr = model.dAddr(model.sl.attn_split),
                    .pos0 = 51200,
                    .max_ctx = model.max_ctx,
                    .scale = scale,
                    .num_splits = nsp,
                    .phase = 2,
                    .s_total = S,
                }, .g13x);

                try g_dec[0].add(model.kernels.attn_qk_dec, .{ (51200 + S + 127) / 128, q4_sw.ATTN_NKV, 1 }, .{
                    .q_addr = model.dAddr(model.sl.attn_q),
                    .k_cache_addr = kv_base + ac.k_off,
                    .k_scale_addr = kv_base + ac.ks_off,
                    .scores_addr = model.dAddr(model.sl.attn_scores),
                    .tile_max_addr = model.dAddr(model.sl.attn_o_acc),
                    .pos0 = 51200,
                    .max_ctx = model.max_ctx,
                    .S = S,
                    .k_stride = k_stride,
                    .max_tiles = max_tiles,
                    .scale = scale,
                }, .g13x);
                try g_dec[1].add(model.kernels.attn_softmax_dec, .{ S * 8, q4_sw.ATTN_NKV, 16 }, .{
                    .scores_addr = model.dAddr(model.sl.attn_scores),
                    .tile_max_addr = model.dAddr(model.sl.attn_o_acc),
                    .v_scale_addr = kv_base + ac.vs_off,
                    .p_addr = model.dAddr(model.sl.attn_p),
                    .l_part_addr = model.dAddr(model.sl.attn_ml),
                    .pos0 = 51200,
                    .max_ctx = model.max_ctx,
                    .S = S,
                    .k_stride = k_stride,
                    .max_tiles = max_tiles,
                    .sm_splits = 16,
                }, .g13x);
                try g_dec[2].add(model.kernels.attn_pv_dec, .{ 1, q4_sw.ATTN_NKV, 72 }, .{
                    .p_addr = model.dAddr(model.sl.attn_p),
                    .v_cache_addr = kv_base + ac.v_off,
                    .qg_addr = model.dAddr(model.sl.attn_qg),
                    .l_part_addr = model.dAddr(model.sl.attn_ml),
                    .split_addr = model.dAddr(model.sl.attn_split),
                    .out_addr = model.dAddr(model.sl.attn_out),
                    .pos0 = 51200,
                    .max_ctx = model.max_ctx,
                    .S = S,
                    .k_stride = k_stride,
                    .num_splits = 72,
                    .sm_splits = 16,
                    .phase = 0,
                }, .g13x);
                try g_dec[3].add(model.kernels.attn_pv_dec, .{ q4_sw.ATTN_NH, S, 1 }, .{
                    .p_addr = model.dAddr(model.sl.attn_p),
                    .v_cache_addr = kv_base + ac.v_off,
                    .qg_addr = model.dAddr(model.sl.attn_qg),
                    .l_part_addr = model.dAddr(model.sl.attn_ml),
                    .split_addr = model.dAddr(model.sl.attn_split),
                    .out_addr = model.dAddr(model.sl.attn_out),
                    .pos0 = 51200,
                    .max_ctx = model.max_ctx,
                    .S = S,
                    .k_stride = k_stride,
                    .num_splits = 72,
                    .sm_splits = 16,
                    .phase = 1,
                }, .g13x);
            }
            t_sdpa50k_sc = try compileAndTime(model, &g_sc, 5);
            var td: [4]f64 = undefined;
            for (&g_dec, 0..) |*g, i| td[i] = try compileAndTime(model, g, 5);
            std.debug.print("  SDPA@51K S={d} 3-pass split: QK={d:.2} SM={d:.2} PV0={d:.2} PV1={d:.2} (sum={d:.2} ms)\n", .{ S, td[0], td[1], td[2], td[3], td[0] + td[1] + td[2] + td[3] });
        }

        var t_mtp: f64 = 0.0;
        if (S == 2 and model.mtp != null) {
            var g_mtp = replay.AgxReplayGraph.init(model.allocator);
            defer g_mtp.deinit(model.dev);
            try model.recordMtpStep(&g_mtp, model.mtp.?, model.dAddr(model.sl.mtp_tok_ids), model.dAddr(model.sl.mtp_hidden_in), 2, 64, 0, model.ioAddr(model.io_layout.mtp_draft_toks), true, 0, 0);
            t_mtp = try compileAndTime(model, &g_mtp, 5);
        }
        const sum = t[0] + t[1] + t[2] + t[3] + t[4] + t[5] + t[7] + t[8] + t[9] + t[10] + t_mtp;
        std.debug.print(
            "S={d}: HC={d:.2} GDN_in={d:.2} GDN_cd={d:.2} GDN_out={d:.2} ATTN_qkv={d:.2} SDPA@64={d:.2} SDPA@51K(cm={d:.2}/sc={d:.2}) MOE_sh={d:.2} MOE_gu={d:.2} MOE_dn={d:.2} LM_head={d:.2} MTP={d:.2} | SUM={d:.2} ms\n",
            .{ S, t[0], t[1], t[2], t[3], t[4], t[5], t[6], t_sdpa50k_sc, t[7], t[8], t[9], t[10], t_mtp, sum },
        );
    }

    std.debug.print("\n=== QWEN4 AGX PREFILL S=512 BREAKDOWN ===\n", .{});
    const S: u32 = q4_sw.MAX_BATCH;
    if (model.ane_rig) |rig| {
        const cg = try q4_ane_graph.getOrBuildChunkGraphs(model, 0);
        const full_dense = (rig.mode == .full_dense);
        const sc_base = model.scratch_buf.hostSlice().?.ptr;
        const mixed_ptr: [*]const u16 = @ptrCast(@alignCast(sc_base + @as(usize, @intCast(model.sl.mixed))));
        const gdn_qkv_ptr: [*]u16 = @ptrCast(@alignCast(sc_base + @as(usize, @intCast(model.sl.gdn_qkv))));
        const gdn_z_ptr: [*]u16 = @ptrCast(@alignCast(sc_base + @as(usize, @intCast(model.sl.gdn_z))));
        const attn_qg_ptr: [*]u16 = @ptrCast(@alignCast(sc_base + @as(usize, @intCast(model.sl.attn_qg))));
        const sh_out_ptr: [*]u16 = @ptrCast(@alignCast(sc_base + @as(usize, @intCast(model.sl.sh_out))));

        var t_gdn: [5]f64 = .{0} ** 5; // total, pre, qkv, core, post
        var t_apre: f64 = 0;
        var t_apost: f64 = 0;
        var t_moe: f64 = 0;
        for (0..q4_sw.NUM_LAYERS) |l| {
            const lw = model.layers[l];
            const lg = &cg.layers[l];
            if (!lw.is_full_attn) {
                const t0 = agx_dev.clockMonotonicNs();
                _ = try lg.gdn_trunk_gpu.?.submitAndWait(model.dev, PREFILL_TIMEOUT_NS);
                const t1 = agx_dev.clockMonotonicNs();
                if (full_dense) {
                    const tq = try lg.gdn_qkv_lo_gpu.?.submitAsync(model.dev);
                    if (rig.isUsable()) rig.runLinear256Hi8K(false, lw.gdn_slot, mixed_ptr, gdn_qkv_ptr) catch {};
                    _ = try lg.gdn_qkv_lo_gpu.?.wait(model.dev, tq, PREFILL_TIMEOUT_NS);
                    const t2 = agx_dev.clockMonotonicNs();
                    const tc = try lg.gdn_core_gpu.?.submitAsync(model.dev);
                    if (rig.isUsable()) rig.runGdnZ512(lw.gdn_slot, mixed_ptr, gdn_z_ptr) catch {};
                    _ = try lg.gdn_core_gpu.?.wait(model.dev, tc, PREFILL_TIMEOUT_NS);
                    const t3 = agx_dev.clockMonotonicNs();
                    _ = try lg.gdn_post_gpu.?.submitAndWait(model.dev, PREFILL_TIMEOUT_NS);
                    const t4 = agx_dev.clockMonotonicNs();
                    t_gdn[1] += @as(f64, @floatFromInt(t1 - t0)) / 1e6;
                    t_gdn[2] += @as(f64, @floatFromInt(t2 - t1)) / 1e6;
                    t_gdn[3] += @as(f64, @floatFromInt(t3 - t2)) / 1e6;
                    t_gdn[4] += @as(f64, @floatFromInt(t4 - t3)) / 1e6;
                    t_gdn[0] += @as(f64, @floatFromInt(t4 - t0)) / 1e6;
                } else {
                    t_gdn[0] += @as(f64, @floatFromInt(t1 - t0)) / 1e6;
                }
            } else {
                const t0 = agx_dev.clockMonotonicNs();
                _ = try lg.attn_pre_gpu.?.submitAndWait(model.dev, PREFILL_TIMEOUT_NS);
                if (full_dense) {
                    const tq = try lg.attn_qkv_lo_gpu.?.submitAsync(model.dev);
                    if (rig.isUsable()) rig.runLinear256Hi8K(true, lw.attn_slot, mixed_ptr, attn_qg_ptr) catch {};
                    _ = try lg.attn_qkv_lo_gpu.?.wait(model.dev, tq, PREFILL_TIMEOUT_NS);
                }
                const t1 = agx_dev.clockMonotonicNs();
                _ = try lg.attn_post_gpu.?.submitAndWait(model.dev, PREFILL_TIMEOUT_NS);
                const t2 = agx_dev.clockMonotonicNs();
                t_apre += @as(f64, @floatFromInt(t1 - t0)) / 1e6;
                t_apost += @as(f64, @floatFromInt(t2 - t1)) / 1e6;
            }
            const tm0 = agx_dev.clockMonotonicNs();
            const tm = try lg.moe_routed_gpu.submitAsync(model.dev);
            if (rig.isUsable()) rig.runSharedExpert512(l, mixed_ptr, sh_out_ptr) catch {};
            _ = try lg.moe_routed_gpu.wait(model.dev, tm, PREFILL_TIMEOUT_NS);
            t_moe += @as(f64, @floatFromInt(agx_dev.clockMonotonicNs() - tm0)) / 1e6;
        }
        const fixed_sum = t_gdn[0] + t_apre + t_apost + t_moe;
        std.debug.print("Fixed S=512 (40L, ane={s}): GDN_30L={d:.1}ms ATTN_pre_10L={d:.1}ms ATTN_post_10L={d:.1}ms MOE_40L={d:.1}ms | fixed_sum={d:.1}ms ({d:.1} tok/s ceiling)\n", .{
            @tagName(rig.mode), t_gdn[0], t_apre, t_apost, t_moe, fixed_sum, 512000.0 / fixed_sum,
        });
        if (full_dense) {
            std.debug.print("  GDN_30L full_dense split: pre(hc)={d:.1}ms qkv50={d:.1}ms core||z={d:.1}ms post(rn+out+hc)={d:.1}ms | ane_usable={} ops={d} nf={d} max={d:.1}\n", .{
                t_gdn[1], t_gdn[2], t_gdn[3], t_gdn[4], rig.isUsable(), rig.ops_executed, rig.total_non_finite, rig.max_abs_val,
            });
            var a: [3]f64 = .{ 0, 0, 0 };
            const prev_dis = rig.num_disabled;
            rig.num_disabled = false;
            @memset(model.scratch_buf.hostSlice().?, 0);
            for (0..5) |_| {
                var t0 = agx_dev.clockMonotonicNs();
                rig.runSharedExpert512(0, mixed_ptr, sh_out_ptr) catch {};
                a[0] += @as(f64, @floatFromInt(agx_dev.clockMonotonicNs() - t0)) / 1e6;
                t0 = agx_dev.clockMonotonicNs();
                rig.runGdnZ512(0, mixed_ptr, gdn_z_ptr) catch {};
                a[1] += @as(f64, @floatFromInt(agx_dev.clockMonotonicNs() - t0)) / 1e6;
                t0 = agx_dev.clockMonotonicNs();
                rig.runLinear256Hi8K(false, 0, mixed_ptr, gdn_qkv_ptr) catch {};
                a[2] += @as(f64, @floatFromInt(agx_dev.clockMonotonicNs() - t0)) / 1e6;
            }
            rig.num_disabled = prev_dis;
            std.debug.print("  Standalone ANE (avg/call): SE512={d:.2}ms GDN_Z512={d:.2}ms LIN_256x8K={d:.2}ms\n", .{ a[0] / 5.0, a[1] / 5.0, a[2] / 5.0 });
            std.debug.print("  Standalone GPU (1L): gdn_qkv_lo={d:.2}ms gdn_core={d:.2}ms gdn_post={d:.2}ms | attn_qkv_lo={d:.2}ms attn_post={d:.2}ms\n", .{
                try timeGraph(model.dev, &cg.layers[0].gdn_qkv_lo_gpu.?, 5),
                try timeGraph(model.dev, &cg.layers[0].gdn_core_gpu.?, 5),
                try timeGraph(model.dev, &cg.layers[0].gdn_post_gpu.?, 5),
                try timeGraph(model.dev, &cg.layers[3].attn_qkv_lo_gpu.?, 5),
                try timeGraph(model.dev, &cg.layers[3].attn_post_gpu.?, 5),
            });
            rig.profileSingleDieSubTimings(mixed_ptr, gdn_qkv_ptr);
        }

        // Sub-breakdowns for 1 HC (x80), 1 MoE (x40), and 1 GDN (x30)
        const lw0 = model.layers[0];
        const gc0 = model.gdn_caches[lw0.gdn_slot];
        var sub: [12]replay.AgxReplayGraph = undefined;
        for (&sub) |*g| g.* = replay.AgxReplayGraph.init(model.allocator);
        defer for (&sub) |*g| g.deinit(model.dev);

        try sub[0].add(model.kernels.hc_fuse, .{ q4_sw.HC_COUNT, S, 1 }, .{ .a_addr = model.dAddr(model.sl.hyper), .b_addr = lw0.attn_hc.hc_norm, .c_addr = model.dAddr(model.sl.hc_normed), .dim = q4_sw.DIM, .lowrank = q4_sw.HC_LOWRANK, .eps = q4_sw.RMS_EPS, .mode = 0 }, .g13x);
        try model.recordQmm8(&sub[1], lw0.attn_hc.down, model.dAddr(model.sl.hc_normed), model.dAddr(model.sl.hc_down), 0, q4_sw.HC_LOWRANK, q4_sw.HC_DIM, S, 2, .g13x);
        try model.recordQmm8(&sub[2], lw0.attn_hc.inject, model.dAddr(model.sl.hc_normed), model.dAddr(model.sl.hc_inject), 0, q4_sw.HC_COUNT, q4_sw.HC_DIM, S, 3, .g13x);
        try sub[3].add(model.kernels.hc_up_gemm, .{ (q4_sw.DIM + 63) / 64, (S + 63) / 64, 1 }, .{ .down_act_addr = model.dAddr(model.sl.hc_down), .up_w_addr = lw0.attn_hc.up.w, .up_s_addr = lw0.attn_hc.up.s, .up_b_addr = lw0.attn_hc.up.b, .normed_addr = model.dAddr(model.sl.hc_normed), .mixed_addr = model.dAddr(model.sl.mixed), .dim = q4_sw.DIM, .S = S, .eps = q4_sw.RMS_EPS }, .g13x);

        const max_tiles: u32 = q4_sw.NUM_EXPERTS + (S * q4_sw.TOP_K) / 32;
        try sub[4].add(model.kernels.moe_router_gemm, .{ q4_sw.NUM_EXPERTS / 32, (S + 63) / 64, 1 }, .{ .x_addr = model.dAddr(model.sl.mixed), .w_addr = lw0.router_w, .out_addr = model.dAddr(model.sl.router_logits), .dim = q4_sw.DIM, .num_experts = q4_sw.NUM_EXPERTS, .S = S }, .none);
        try model.recordQmm8(&sub[4], lw0.sh_expert_gate, model.dAddr(model.sl.mixed), model.dAddr(model.sl.sh_egate), 0, 1, q4_sw.DIM, S, 0, .g13x);
        try sub[4].add(model.kernels.moe_router, .{ (S + 3) / 4, 1, 1 }, .{ .x_addr = model.dAddr(model.sl.router_logits), .w_addr = 0, .idx_out_addr = model.dAddr(model.sl.top8_idx), .w_out_addr = model.dAddr(model.sl.top8_w), .dim = S, .num_experts = q4_sw.NUM_EXPERTS, .top_k = q4_sw.TOP_K, .phase = 1 }, .g13x);
        try sub[4].add(model.kernels.moe_group, .{ 1, 1, 1 }, .{ .idx_addr = model.dAddr(model.sl.top8_idx), .tile_expert_addr = model.dAddr(model.sl.tile_expert), .tile_count_addr = model.dAddr(model.sl.tile_count), .tile_sk_addr = model.dAddr(model.sl.tile_sk), .num_tiles_addr = model.dAddr(model.sl.num_tiles), .total_pairs = S * q4_sw.TOP_K, .max_tiles = max_tiles }, .g13x);
        try sub[5].add(model.kernels.moe_gate_up_gemm, .{ q4_sw.MOE_INTER / 64, max_tiles, 1 }, .{ .x_addr = model.dAddr(model.sl.mixed), .gw_addr = lw0.exp_gate.w, .gs_addr = lw0.exp_gate.s, .gb_addr = lw0.exp_gate.b, .uw_addr = lw0.exp_up.w, .us_addr = lw0.exp_up.s, .ub_addr = lw0.exp_up.b, .tile_expert_addr = model.dAddr(model.sl.tile_expert), .tile_count_addr = model.dAddr(model.sl.tile_count), .tile_sk_addr = model.dAddr(model.sl.tile_sk), .num_tiles_addr = model.dAddr(model.sl.num_tiles), .out_addr = model.dAddr(model.sl.moe_mid), .H = q4_sw.MOE_INTER, .K = q4_sw.DIM }, .g13x);
        try sub[6].add(model.kernels.moe_down_gemm, .{ q4_sw.DIM / 128, max_tiles, 1 }, .{ .mid_addr = model.dAddr(model.sl.moe_mid), .w_addr = lw0.exp_down.w, .s_addr = lw0.exp_down.s, .b_addr = lw0.exp_down.b, .tile_expert_addr = model.dAddr(model.sl.tile_expert), .tile_count_addr = model.dAddr(model.sl.tile_count), .tile_sk_addr = model.dAddr(model.sl.tile_sk), .num_tiles_addr = model.dAddr(model.sl.num_tiles), .out_addr = model.dAddr(model.sl.moe_down_tmp), .M = q4_sw.DIM, .K = q4_sw.MOE_INTER }, .g13x);

        try model.recordHcMix(&sub[7], lw0.attn_hc, model.dAddr(model.sl.hyper), S);
        try model.recordHcMix(&sub[7], lw0.mlp_hc, model.dAddr(model.sl.hyper), S);
        try model.recordQmm8(&sub[8], lw0.in_proj_qkv, model.dAddr(model.sl.mixed), model.dAddr(model.sl.gdn_qkv), 0, q4_sw.GDN_CONV_DIM, q4_sw.DIM, S, 0, .none);
        try model.recordQmm8(&sub[8], lw0.in_proj_z, model.dAddr(model.sl.mixed), model.dAddr(model.sl.gdn_z), 0, q4_sw.GDN_VAL_DIM, q4_sw.DIM, S, 0, .none);
        try model.recordQmm8(&sub[8], lw0.in_proj_a, model.dAddr(model.sl.mixed), model.dAddr(model.sl.gdn_a), 0, q4_sw.GDN_NV, q4_sw.DIM, S, 0, .none);
        try model.recordQmm8(&sub[8], lw0.in_proj_b, model.dAddr(model.sl.mixed), model.dAddr(model.sl.gdn_b), 0, q4_sw.GDN_NV, q4_sw.DIM, S, 0, .g13x);
        try model.recordQmm8(&sub[8], lw0.out_proj_gdn, model.dAddr(model.sl.gdn_norm_out), model.dAddr(model.sl.hyper), model.dAddr(model.sl.hc_inject), q4_sw.DIM, q4_sw.GDN_VAL_DIM, S, 4, .g13x);
        try sub[9].add(model.kernels.gdn_conv, .{ 64, (S + 7) / 8, 1 }, .{ .x_addr = model.dAddr(model.sl.gdn_qkv), .state_addr = model.gdnAddr(gc0.conv_off), .w_addr = lw0.gdn_conv_w, .out_addr = model.dAddr(model.sl.gdn_qkv_silu), .C = q4_sw.GDN_CONV_DIM, .key_dim = q4_sw.GDN_KEY_DIM, .S = S, .eps = q4_sw.RMS_EPS, .mode = 3 }, .g13x);
        try sub[10].add(model.kernels.gdn_wy_prep, .{ (S + 15) / 16, q4_sw.GDN_NV, 1 }, .{ .qkv_addr = model.dAddr(model.sl.gdn_qkv_silu), .a_addr = model.dAddr(model.sl.gdn_a), .b_addr = model.dAddr(model.sl.gdn_b), .A_log_addr = lw0.gdn_A_log, .dt_bias_addr = lw0.gdn_dt_bias, .wy_addr = model.dAddr(model.sl.gdn_wy), .S = S }, .g13x);
        try sub[11].add(model.kernels.gdn_chunk, .{ q4_sw.GDN_DV / 16, q4_sw.GDN_NV, 1 }, .{ .qkv_addr = model.dAddr(model.sl.gdn_qkv_silu), .wy_addr = model.dAddr(model.sl.gdn_wy), .state_addr = model.gdnStateAddr(gc0, 0), .state_out_addr = model.gdnStateAddr(gc0, 0), .y_addr = model.dAddr(model.sl.gdn_y), .S = S, .flags = 3 }, .g13x);

        _ = try timeGraph(model.dev, &cg.layers[0].moe_routed_gpu, 3);
        var ts: [12]f64 = undefined;
        for (&sub, 0..) |*g, i| ts[i] = try compileAndTime(model, g, if (i < 7) 5 else 3);
        std.debug.print("HC sub (x80 across 40L): norm={d:.1}ms down={d:.1}ms inject={d:.1}ms up={d:.1}ms\n", .{ ts[0] * 80, ts[1] * 80, ts[2] * 80, ts[3] * 80 });
        std.debug.print("MoE sub (x40): rtr+egate+grp={d:.1}ms gate_up={d:.1}ms down={d:.1}ms\n", .{ ts[4] * 40, ts[5] * 40, ts[6] * 40 });
        std.debug.print("GDN_30L sub (x30): 2xHC={d:.1}ms GEMMs(in+out)={d:.1}ms conv={d:.1}ms wy_prep={d:.1}ms gdn_chunk={d:.1}ms\n", .{ ts[7] * 30, ts[8] * 30, ts[9] * 30, ts[10] * 30, ts[11] * 30 });
    }

    const kv_base = model.attn_kv_buf.gpu_va;
    const ac = model.attn_caches[0];
    const scale: f32 = 1.0 / @sqrt(@as(f32, q4_sw.ATTN_HD));
    for ([_]u32{ 0, 20480, 51200 }) |p0| {
        if (p0 + S > model.max_ctx) continue;
        const total_keys: u32 = p0 + S;
        const q_rows_total: u32 = S * 8;
        var ag: [4]replay.AgxReplayGraph = undefined;
        for (&ag) |*g| g.* = replay.AgxReplayGraph.init(model.allocator);
        defer for (&ag) |*g| g.deinit(model.dev);

        const tc0 = agx_dev.clockMonotonicNs();
        var ks: u32 = 0;
        while (ks < total_keys) {
            const kl = @min(q4_sw.ATTN_K_SUPER, total_keys - ks);
            try ag[0].add(model.kernels.attn_qk_gemm, .{ (kl + 63) / 64, (q_rows_total + 127) / 128, q4_sw.ATTN_NKV }, .{ .q_addr = model.dAddr(model.sl.attn_q), .k_cache_addr = kv_base + ac.k_off, .k_scale_addr = kv_base + ac.ks_off, .scores_addr = model.dAddr(model.sl.attn_scores), .pos0 = p0, .max_ctx = model.max_ctx, .S = S, .k_start = ks, .k_len = kl, .k_stride = q4_sw.ATTN_K_SUPER, .scale = scale }, .g13x);
            try ag[1].add(model.kernels.attn_softmax, .{ (q_rows_total + 7) / 8, q4_sw.ATTN_NKV, 1 }, .{ .scores_addr = model.dAddr(model.sl.attn_scores), .v_scale_addr = kv_base + ac.vs_off, .p_addr = model.dAddr(model.sl.attn_p), .ml_addr = model.dAddr(model.sl.attn_ml), .alpha_addr = model.dAddr(model.sl.attn_alpha), .pos0 = p0, .max_ctx = model.max_ctx, .S = S, .k_start = ks, .k_len = kl, .k_stride = q4_sw.ATTN_K_SUPER }, .g13x);
            try ag[2].add(model.kernels.attn_pv_gemm, .{ q4_sw.ATTN_HD / 64, (q_rows_total + 127) / 128, q4_sw.ATTN_NKV }, .{ .p_addr = model.dAddr(model.sl.attn_p), .v_cache_addr = kv_base + ac.v_off, .qg_addr = model.dAddr(model.sl.attn_qg), .o_acc_addr = model.dAddr(model.sl.attn_o_acc), .ml_addr = model.dAddr(model.sl.attn_ml), .alpha_addr = model.dAddr(model.sl.attn_alpha), .out_addr = model.dAddr(model.sl.attn_out), .pos0 = p0, .max_ctx = model.max_ctx, .S = S, .k_start = ks, .k_len = kl, .k_stride = q4_sw.ATTN_K_SUPER, .is_last = if (ks + kl >= total_keys) 1 else 0 }, .g13x);
            ks += kl;
        }
        for (0..3) |i| try ag[i].compile(model.dev, &model.kmod, false);
        const t_compile_10l = @as(f64, @floatFromInt(agx_dev.clockMonotonicNs() - tc0)) / 1e6 * 10.0;

        try ag[3].add(model.kernels.attn_flash_q8, .{ q4_sw.ATTN_NH, (S + 15) / 16, 1 }, .{ .q_addr = model.dAddr(model.sl.attn_q), .qg_addr = model.dAddr(model.sl.attn_qg), .k_cache_addr = kv_base + ac.k_off, .v_cache_addr = kv_base + ac.v_off, .k_scale_addr = kv_base + ac.ks_off, .v_scale_addr = kv_base + ac.vs_off, .out_addr = model.dAddr(model.sl.attn_out), .pos0 = p0, .max_ctx = model.max_ctx, .scale = scale, .S = S }, .g13x);
        try ag[3].compile(model.dev, &model.kmod, false);

        var ta: [4]f64 = undefined;
        for (&ag, 0..) |*g, i| ta[i] = (try timeGraph(model.dev, g, 2)) * 10.0;
        std.debug.print("Attn 10L @ pos0={d}: QK={d:.1}ms SM={d:.1}ms PV={d:.1}ms (SUM={d:.1}ms) compile_10L={d:.1}ms | old_FLASH_Q8={d:.1}ms\n", .{
            p0, ta[0], ta[1], ta[2], ta[0] + ta[1] + ta[2], t_compile_10l, ta[3],
        });
    }
}
