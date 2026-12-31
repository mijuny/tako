//! Dual-ANE Hybrid A+ `S=1024` prefill plan & chunk executor for Apple AGX Mistral 5 Nano.

const std = @import("std");
const capabilities = @import("../../hal/capabilities.zig");
const agx_dev = @import("../../hal/apple/agx_device.zig");
const agx_replay = @import("../../hal/apple/replay.zig");
const m5_ane = @import("m5_ane_prefill.zig");
const m5_sw = @import("../paged_kv/m5_weights.zig");

const STEP_TIMEOUT_NS: u64 = 120_000_000_000;

pub const AneS1024Plan = struct {
    embed_g: ?agx_replay.AgxReplayGraph = null,
    gdp_proj_lo_g: [m5_sw.MAX_LAYER_ENTRIES]?agx_replay.AgxReplayGraph = .{null} ** m5_sw.MAX_LAYER_ENTRIES,
    fb_gdp_hi_g: [m5_sw.MAX_LAYER_ENTRIES]?agx_replay.AgxReplayGraph = .{null} ** m5_sw.MAX_LAYER_ENTRIES,
    gdp_body_g: [m5_sw.MAX_LAYER_ENTRIES]?agx_replay.AgxReplayGraph = .{null} ** m5_sw.MAX_LAYER_ENTRIES,
    dense_ffn_g: [m5_sw.MAX_LAYER_ENTRIES]?agx_replay.AgxReplayGraph = .{null} ** m5_sw.MAX_LAYER_ENTRIES,
    moe_w1_g: [m5_sw.MAX_MOE_LAYERS]?agx_replay.AgxReplayGraph = .{null} ** m5_sw.MAX_MOE_LAYERS,
    mid_g: [m5_sw.MAX_MOE_LAYERS][2]?agx_replay.AgxReplayGraph = .{.{ null, null }} ** m5_sw.MAX_MOE_LAYERS,
    moe_w2_g: [m5_sw.MAX_MOE_LAYERS]?agx_replay.AgxReplayGraph = .{null} ** m5_sw.MAX_MOE_LAYERS,
    join_g: [m5_sw.MAX_MOE_LAYERS]?agx_replay.AgxReplayGraph = .{null} ** m5_sw.MAX_MOE_LAYERS,
    fb_w1_g: [m5_sw.MAX_MOE_LAYERS]?agx_replay.AgxReplayGraph = .{null} ** m5_sw.MAX_MOE_LAYERS,
    fb_wo_g: [m5_sw.MAX_MOE_LAYERS]?agx_replay.AgxReplayGraph = .{null} ** m5_sw.MAX_MOE_LAYERS,
    fb_w2_g: [m5_sw.MAX_MOE_LAYERS]?agx_replay.AgxReplayGraph = .{null} ** m5_sw.MAX_MOE_LAYERS,

    pub fn deinit(self: *AneS1024Plan, dev: *agx_dev.AgxDevice) void {
        inline for (@typeInfo(AneS1024Plan).@"struct".fields) |f| {
            agx_replay.AgxReplayGraph.clearCache(dev, &@field(self, f.name));
        }
    }
};

fn fp8Mat(lin: m5_sw.DenseLinear) !m5_ane.Fp8HostMat {
    return .{
        .w = lin.w_host orelse return error.MissingFp8HostPtr,
        .s = lin.s_host orelse return error.MissingFp8HostPtr,
    };
}

fn runFb(model: anytype, g: *agx_replay.AgxReplayGraph) !u32 {
    _ = try g.submitAndWait(model.dev, STEP_TIMEOUT_NS);
    return @intCast(g.ops.items.len);
}

pub fn getOrCompile(model: anytype, need_sparse: bool) !*AneS1024Plan {
    const S: u32 = m5_sw.MAX_BATCH;
    const HALF_S: u32 = m5_sw.MAX_BATCH / 2;
    const pos_va = model.ioAddr(model.io_layout.cur_pos);
    const launch_tiles = @min(m5_sw.MAX_MOE_TILES, @min(S * m5_sw.MOE_TOP_K, (S * m5_sw.MOE_TOP_K + 31) / 32 + m5_sw.MOE_NUM_EXPERTS));
    const dsa_wgs_x: u32 = @max(@as(u32, 1), @min(@as(u32, 256), (model.max_ctx + 7) / 8));

    if (model.ane_plan == null) {
        const p = try model.allocator.create(AneS1024Plan);
        p.* = .{};
        errdefer {
            p.deinit(model.dev);
            model.allocator.destroy(p);
        }

        p.embed_g = blk: {
            var g = agx_replay.AgxReplayGraph.init(model.allocator);
            errdefer g.deinit(model.dev);
            g.leading_barrier = .g13x;
            try g.add(model.kernels.embed_wide, .{ S, 1, 1 }, .{
                .w_addr = model.tok_embeddings,
                .out_bf16 = model.dAddr(model.sl.streams),
                .tok_ids_addr = model.ioAddr(model.io_layout.tok_ids),
                .tok_id = 0,
                .dim = m5_sw.DIM,
                .vocab_size = m5_sw.VOCAB,
                .tile_count = m5_sw.NUM_STREAMS,
            }, .g13x);
            try model.emitOpenNorm(&g, S, model.layerOpenNorm(0));
            try g.compile(model.dev, &model.mod, false);
            break :blk g;
        };

        for (0..model.num_layers) |li| {
            const lw = &model.layers[li];
            const d = lw.desc;
            const next_norm = if (li + 1 < model.num_layers) model.layerOpenNorm(li + 1) else null;

            if (d.kind == .gdp_only) {
                const gc = &model.gdp_caches[0][@intCast(d.gdp_idx)];
                const gw = &lw.gdp;

                p.gdp_proj_lo_g[li] = blk: {
                    var g = agx_replay.AgxReplayGraph.init(model.allocator);
                    errdefer g.deinit(model.dev);
                    g.leading_barrier = .g13x;
                    try model.emitLinear(&g, model.dAddr(model.sl.x_norm), gw.wq, model.dAddr(model.sl.q_buf), 0, m5_sw.GDP_Q_DIM, m5_sw.DIM, HALF_S, 0, false);
                    try model.emitLinear(&g, model.dAddr(model.sl.x_norm), gw.wk, model.dAddr(model.sl.k_buf), 0, m5_sw.GDP_K_DIM, m5_sw.DIM, HALF_S, 0, false);
                    try model.emitLinear(&g, model.dAddr(model.sl.x_norm), gw.wv, model.dAddr(model.sl.v_buf), 0, m5_sw.GDP_V_DIM, m5_sw.DIM, HALF_S, 0, false);
                    try model.emitLinear(&g, model.dAddr(model.sl.x_norm), gw.wo_gate, model.dAddr(model.sl.z_buf), 0, m5_sw.GDP_O_DIM, m5_sw.DIM, HALF_S, 0, false);
                    try model.emitLinear(&g, model.dAddr(model.sl.x_norm), gw.w_beta, model.dAddr(model.sl.beta_f32), 0, m5_sw.GDP_BETA_DIM, m5_sw.DIM, S, 2, false);
                    try model.emitLinear(&g, model.dAddr(model.sl.x_norm), gw.w_decay, model.dAddr(model.sl.decay_f32), 0, m5_sw.GDP_NH, m5_sw.DIM, S, 2, true);
                    try g.compile(model.dev, &model.mod, false);
                    break :blk g;
                };
                p.fb_gdp_hi_g[li] = blk: {
                    var g = agx_replay.AgxReplayGraph.init(model.allocator);
                    errdefer g.deinit(model.dev);
                    g.leading_barrier = .g13x;
                    const x_hi = model.dAddr(model.sl.x_norm) + @as(u64, HALF_S) * m5_sw.DIM * 2;
                    try model.emitLinear(&g, x_hi, gw.wq, model.dAddr(model.sl.q_buf) + @as(u64, HALF_S) * m5_sw.GDP_Q_DIM * 2, 0, m5_sw.GDP_Q_DIM, m5_sw.DIM, HALF_S, 0, false);
                    try model.emitLinear(&g, x_hi, gw.wk, model.dAddr(model.sl.k_buf) + @as(u64, HALF_S) * m5_sw.GDP_K_DIM * 2, 0, m5_sw.GDP_K_DIM, m5_sw.DIM, HALF_S, 0, false);
                    try model.emitLinear(&g, x_hi, gw.wv, model.dAddr(model.sl.v_buf) + @as(u64, HALF_S) * m5_sw.GDP_V_DIM * 2, 0, m5_sw.GDP_V_DIM, m5_sw.DIM, HALF_S, 0, false);
                    try model.emitLinear(&g, x_hi, gw.wo_gate, model.dAddr(model.sl.z_buf) + @as(u64, HALF_S) * m5_sw.GDP_O_DIM * 2, 0, m5_sw.GDP_O_DIM, m5_sw.DIM, HALF_S, 0, true);
                    try g.compile(model.dev, &model.mod, false);
                    break :blk g;
                };
                p.gdp_body_g[li] = blk: {
                    var g = agx_replay.AgxReplayGraph.init(model.allocator);
                    errdefer g.deinit(model.dev);
                    g.leading_barrier = .g13x;
                    try model.emitGdpPrefillBody(&g, gw, gc, null, null, null, null, S);
                    try model.emitLinear(&g, model.dAddr(model.sl.attn_mid), gw.wo, model.dAddr(model.sl.attn_out), 0, m5_sw.DIM, m5_sw.GDP_O_DIM, S, 0, true);
                    try model.emitWideWriteMaybeFuse(&g, S, model.dAddr(model.sl.attn_out), 0, lw.attn_write, next_norm, true);
                    try g.compile(model.dev, &model.mod, false);
                    break :blk g;
                };
            } else if (d.kind == .dense_ffn_only) {
                p.dense_ffn_g[li] = blk: {
                    var g = agx_replay.AgxReplayGraph.init(model.allocator);
                    errdefer g.deinit(model.dev);
                    g.leading_barrier = .g13x;
                    try model.emitLinear(&g, model.dAddr(model.sl.x_norm), lw.dense_ffn.w1, model.dAddr(model.sl.ffn_mid), 0, m5_sw.DENSE_FFN_INTER, m5_sw.DIM, S, 1, true);
                    try model.emitLinear(&g, model.dAddr(model.sl.ffn_mid), lw.dense_ffn.w2, model.dAddr(model.sl.sh_out), 0, m5_sw.DIM, m5_sw.DENSE_FFN_INTER, S, 0, true);
                    try model.emitWideWriteMaybeFuse(&g, S, model.dAddr(model.sl.sh_out), 0, lw.ffn_write, next_norm, true);
                    try g.compile(model.dev, &model.mod, false);
                    break :blk g;
                };
            } else {
                const mi: usize = @intCast(d.moe_idx);
                const moe = &lw.moe;

                p.moe_w1_g[mi] = blk: {
                    var g = agx_replay.AgxReplayGraph.init(model.allocator);
                    errdefer g.deinit(model.dev);
                    g.leading_barrier = .g13x;
                    try model.emitLinear(&g, model.dAddr(model.sl.shortcut), moe.gate_w, model.dAddr(model.sl.moe_logits), 0, m5_sw.MOE_NUM_EXPERTS, m5_sw.DIM, S, 2, false);
                    try model.emitLinear(&g, model.dAddr(model.sl.shortcut), moe.down_proj, model.dAddr(model.sl.lat_in), 0, m5_sw.MOE_LATENT, m5_sw.DIM, S, 0, true);
                    try model.emitMoeRouter(&g, S, model.dAddr(model.sl.moe_logits), moe.router_biases, model.dAddr(model.sl.moe_idx), model.dAddr(model.sl.moe_w), true);
                    try g.add(model.kernels.moe_group, .{ 1, 1, 1 }, .{
                        .idx_addr = model.dAddr(model.sl.moe_idx),
                        .tile_expert_addr = model.dAddr(model.sl.tile_expert),
                        .tile_count_addr = model.dAddr(model.sl.tile_count),
                        .tile_sk_addr = model.dAddr(model.sl.tile_sk),
                        .num_tiles_addr = model.dAddr(model.sl.num_tiles),
                        .total_pairs = S * m5_sw.MOE_TOP_K,
                        .max_tiles = m5_sw.MAX_MOE_TILES,
                        .tile_t = 32,
                    }, .g13x);
                    try g.add(model.kernels.mxfp4_moe_w1_grouped_t32, .{ (m5_sw.MOE_INTER + 127) / 128, launch_tiles, 1 }, .{
                        .x_addr = model.dAddr(model.sl.lat_in),
                        .experts_base_va = moe.experts_base_va,
                        .tile_expert_addr = model.dAddr(model.sl.tile_expert),
                        .tile_count_addr = model.dAddr(model.sl.tile_count),
                        .tile_sk_addr = model.dAddr(model.sl.tile_sk),
                        .num_tiles_addr = model.dAddr(model.sl.num_tiles),
                        .out_addr = model.dAddr(model.sl.moe_mid),
                        .H = m5_sw.MOE_INTER,
                        .K = m5_sw.MOE_LATENT,
                    }, .g13x);
                    try g.compile(model.dev, &model.mod, false);
                    break :blk g;
                };
                p.moe_w2_g[mi] = blk: {
                    var g = agx_replay.AgxReplayGraph.init(model.allocator);
                    errdefer g.deinit(model.dev);
                    g.leading_barrier = .g13x;
                    try g.add(model.kernels.mxfp4_moe_w2_grouped_t32, .{ (m5_sw.MOE_LATENT + 127) / 128, launch_tiles, 1 }, .{
                        .mid_addr = model.dAddr(model.sl.moe_mid),
                        .experts_base_va = moe.experts_base_va,
                        .tile_expert_addr = model.dAddr(model.sl.tile_expert),
                        .tile_count_addr = model.dAddr(model.sl.tile_count),
                        .tile_sk_addr = model.dAddr(model.sl.tile_sk),
                        .num_tiles_addr = model.dAddr(model.sl.num_tiles),
                        .out_addr = model.dAddr(model.sl.moe_w2_out),
                        .M = m5_sw.MOE_LATENT,
                        .K = m5_sw.MOE_INTER,
                    }, .g13x);
                    try model.emitMoeCombineNorm(&g, S, model.dAddr(model.sl.moe_w2_out), model.dAddr(model.sl.moe_idx), model.dAddr(model.sl.moe_w), moe.routed_norm, model.dAddr(model.sl.lat_norm), true);
                    try model.emitLinear(&g, model.dAddr(model.sl.lat_norm), moe.up_proj, model.dAddr(model.sl.routed_out), 0, m5_sw.DIM, m5_sw.MOE_LATENT, S, 0, true);
                    try g.compile(model.dev, &model.mod, false);
                    break :blk g;
                };
                p.join_g[mi] = blk: {
                    var g = agx_replay.AgxReplayGraph.init(model.allocator);
                    errdefer g.deinit(model.dev);
                    g.leading_barrier = .g13x;
                    try model.emitWideWriteMaybeFuse(&g, S, model.dAddr(model.sl.sh_out), model.dAddr(model.sl.routed_out), lw.ffn_write, next_norm, true);
                    try g.compile(model.dev, &model.mod, false);
                    break :blk g;
                };
                p.fb_w1_g[mi] = blk: {
                    var g = agx_replay.AgxReplayGraph.init(model.allocator);
                    errdefer g.deinit(model.dev);
                    g.leading_barrier = .g13x;
                    if (d.kind == .gdp_moe) {
                        const gw = &lw.gdp;
                        try model.emitLinear(&g, model.dAddr(model.sl.x_norm), gw.wq, model.dAddr(model.sl.q_buf), 0, m5_sw.GDP_Q_DIM, m5_sw.DIM, S, 0, false);
                        try model.emitLinear(&g, model.dAddr(model.sl.x_norm), gw.wk, model.dAddr(model.sl.k_buf), 0, m5_sw.GDP_K_DIM, m5_sw.DIM, S, 0, false);
                        try model.emitLinear(&g, model.dAddr(model.sl.x_norm), gw.wv, model.dAddr(model.sl.v_buf), 0, m5_sw.GDP_V_DIM, m5_sw.DIM, S, 0, false);
                        try model.emitLinear(&g, model.dAddr(model.sl.x_norm), gw.wo_gate, model.dAddr(model.sl.z_buf), 0, m5_sw.GDP_O_DIM, m5_sw.DIM, S, 0, true);
                    } else {
                        try model.emitLinear(&g, model.dAddr(model.sl.x_norm), lw.mqa.wq, model.dAddr(model.sl.q_buf), 0, m5_sw.MQA_Q_DIM, m5_sw.DIM, S, 0, true);
                    }
                    try g.compile(model.dev, &model.mod, false);
                    break :blk g;
                };
                p.fb_wo_g[mi] = blk: {
                    var g = agx_replay.AgxReplayGraph.init(model.allocator);
                    errdefer g.deinit(model.dev);
                    g.leading_barrier = .g13x;
                    if (d.kind == .gdp_moe) {
                        try model.emitLinear(&g, model.dAddr(model.sl.attn_mid), lw.gdp.wo, model.dAddr(model.sl.attn_out), 0, m5_sw.DIM, m5_sw.GDP_O_DIM, S, 0, true);
                    } else {
                        try model.emitLinear(&g, model.dAddr(model.sl.attn_mid), lw.mqa.wo, model.dAddr(model.sl.attn_out), 0, m5_sw.DIM, m5_sw.MQA_Q_DIM, S, 0, true);
                    }
                    try model.emitWideWriteMaybeFuse(&g, S, model.dAddr(model.sl.attn_out), 0, lw.attn_write, .{
                        .norm1_w = lw.ffn_norm,
                        .out1 = model.dAddr(model.sl.x_norm),
                        .r1 = lw.ffn_read,
                    }, true);
                    try g.compile(model.dev, &model.mod, false);
                    break :blk g;
                };
                p.fb_w2_g[mi] = blk: {
                    var g = agx_replay.AgxReplayGraph.init(model.allocator);
                    errdefer g.deinit(model.dev);
                    g.leading_barrier = .g13x;
                    try model.emitLinear(&g, model.dAddr(model.sl.x_norm), moe.sh_w1, model.dAddr(model.sl.ffn_mid), 0, m5_sw.MOE_SHARED_INTER, m5_sw.DIM, S, 1, true);
                    try model.emitLinear(&g, model.dAddr(model.sl.ffn_mid), moe.sh_w2, model.dAddr(model.sl.sh_out), 0, m5_sw.DIM, m5_sw.MOE_SHARED_INTER, S, 0, true);
                    try g.compile(model.dev, &model.mod, false);
                    break :blk g;
                };
            }
        }
        model.ane_plan = p;
    }

    const p = model.ane_plan.?;
    for (0..model.num_layers) |li| {
        const lw = &model.layers[li];
        const d = lw.desc;
        if (d.kind != .gdp_moe and d.kind != .mqa_moe) continue;
        const mi: usize = @intCast(d.moe_idx);
        const mid_sp: usize = if (d.kind == .mqa_moe) @intFromBool(need_sparse) else 0;
        if (p.mid_g[mi][mid_sp] != null) continue;

        p.mid_g[mi][mid_sp] = blk: {
            var g = agx_replay.AgxReplayGraph.init(model.allocator);
            errdefer g.deinit(model.dev);
            g.leading_barrier = .g13x;
            if (d.kind == .gdp_moe) {
                const gc = &model.gdp_caches[0][@intCast(d.gdp_idx)];
                const gw = &lw.gdp;
                try model.emitLinear(&g, model.dAddr(model.sl.x_norm), gw.w_beta, model.dAddr(model.sl.beta_f32), 0, m5_sw.GDP_BETA_DIM, m5_sw.DIM, S, 2, false);
                try model.emitLinear(&g, model.dAddr(model.sl.x_norm), gw.w_decay, model.dAddr(model.sl.decay_f32), 0, m5_sw.GDP_NH, m5_sw.DIM, S, 2, false);
                try model.emitGdpPrefillBody(&g, gw, gc, null, null, null, null, S);
            } else {
                const ac = &model.mqa_caches[@intCast(d.mqa_idx)];
                const mqa = &lw.mqa;
                try model.emitLinear(&g, model.dAddr(model.sl.x_norm), mqa.wk, model.dAddr(model.sl.k_buf), 0, m5_sw.MQA_KV_DIM, m5_sw.DIM, S, 0, false);
                try model.emitLinear(&g, model.dAddr(model.sl.x_norm), mqa.wv, model.dAddr(model.sl.v_buf), 0, m5_sw.MQA_KV_DIM, m5_sw.DIM, S, 0, false);
                try model.emitLinear(&g, model.dAddr(model.sl.x_norm), mqa.idx_wk, model.dAddr(model.sl.dsa_k), 0, m5_sw.DSA_HD, m5_sw.DIM, S, 0, !need_sparse);
                if (need_sparse) {
                    try g.add(model.kernels.layernorm, .{ S, 1, 1 }, .{ .x_addr = model.dAddr(model.sl.x_norm), .w_addr = mqa.idx_q_norm_w, .b_addr = mqa.idx_q_norm_b, .out_addr = model.dAddr(model.sl.dsa_q_norm), .dim = m5_sw.DIM, .dst_pos0 = 0, .eps = m5_sw.DSA_EPS }, model.bar(false));
                    try model.emitLinear(&g, model.dAddr(model.sl.x_norm), mqa.idx_weights_proj, model.dAddr(model.sl.dsa_w), 0, m5_sw.DSA_NH, m5_sw.DIM, S, 2, true);
                }
                try model.emitMqaKvAndDsa(&g, mqa, ac, S, pos_va, need_sparse, dsa_wgs_x);
                try g.add(model.kernels.sparse_mqa_sdpa_cm, .{ S, 1, 1 }, .{
                    .q_addr = model.dAddr(model.sl.q_buf),
                    .k_cache_addr = ac.k_va,
                    .v_cache_addr = ac.v_va,
                    .topk_addr = if (need_sparse) model.dAddr(model.sl.dsa_topk) else 0,
                    .out_addr = model.dAddr(model.sl.attn_mid),
                    .pos_addr = pos_va,
                    .pos0 = 0,
                    .topk = m5_sw.DSA_TOPK,
                    .scale = m5_sw.MQA_SCALE,
                    .num_splits = 1,
                    .phase = 0,
                }, .g13x);
            }
            try g.compile(model.dev, &model.mod, false);
            break :blk g;
        };
    }
    return p;
}

pub fn executeS1024Chunk(model: anytype, need_sparse: bool) !u32 {
    const rig = model.ane_rig orelse return error.AneQuarantined;

    if (model.gdp_bank_idx != 0) {
        const bank = model.gdp_bank_idx;
        const gdp_s_len: usize = @intCast(model.gdp_state_bytes);
        const gdp_c_len: usize = @intCast(model.gdp_conv_bytes);
        capabilities.cpuLoadFence();
        @memcpy(model.gdp_state_banks[0].hostSlice().?[0..gdp_s_len], model.gdp_state_banks[bank].hostSlice().?[0..gdp_s_len]);
        @memcpy(model.gdp_conv_banks[0].hostSlice().?[0..gdp_c_len], model.gdp_conv_banks[bank].hostSlice().?[0..gdp_c_len]);
        capabilities.cpuStoreFence();
        model.gdp_bank_idx = 0;
    }

    const plan = try getOrCompile(model, need_sparse);
    rig.setHot(true);
    defer rig.setHot(false);
    defer rig.finishPrepackSharedW1();

    var dispatches: u32 = 0;
    {
        const to0 = agx_dev.clockMonotonicNs();
        dispatches += try runFb(model, &plan.embed_g.?);
        capabilities.cpuLoadFence();
        rig.prof_open_ns += agx_dev.clockMonotonicNs() -| to0;
    }

    const streams_ptr = model.scratchBf16Ptr(model.sl.streams);
    const x_norm_ptr = model.scratchBf16Ptr(model.sl.x_norm);
    const q_ptr = model.scratchBf16Ptr(model.sl.q_buf);
    const k_ptr = model.scratchBf16Ptr(model.sl.k_buf);
    const v_ptr = model.scratchBf16Ptr(model.sl.v_buf);
    const z_ptr = model.scratchBf16Ptr(model.sl.z_buf);
    const attn_mid_ptr = model.scratchBf16Ptr(model.sl.attn_mid);
    const attn_out_ptr = model.scratchBf16Ptr(model.sl.attn_out);
    const sh_out_ptr = model.scratchBf16Ptr(model.sl.sh_out);

    for (0..model.num_layers) |li| {
        const lw = &model.layers[li];
        const d = lw.desc;

        if (d.kind == .gdp_only) {
            const ts0 = agx_dev.clockMonotonicNs();
            const lo_g = &plan.gdp_proj_lo_g[li].?;
            if (!rig.quarantined) {
                const gm = [4]m5_ane.Fp8HostMat{ try fp8Mat(lw.gdp.wq), try fp8Mat(lw.gdp.wk), try fp8Mat(lw.gdp.wv), try fp8Mat(lw.gdp.wo_gate) };
                const t0 = try lo_g.submitAsync(model.dev);
                const ta0 = agx_dev.clockMonotonicNs();
                const ane_res = if (model.ane_inject_fault_stage == .gdp and model.ane_inject_fault_mi == li and rig.chunks_executed == 0)
                    @as(anyerror!m5_ane.WindowStats, error.AneInjectedFault)
                else
                    rig.runGdpMixerProjsHalf(x_norm_ptr, gm[0], gm[1], gm[2], gm[3], q_ptr, k_ptr, v_ptr, z_ptr, 512);
                rig.prof_gdp_ane_ns += agx_dev.clockMonotonicNs() -| ta0;
                _ = try lo_g.wait(model.dev, t0, STEP_TIMEOUT_NS);
                dispatches += @intCast(lo_g.ops.items.len);
                if (ane_res) |_| {
                    capabilities.cpuStoreFence();
                } else |err| {
                    rig.quarantined = true;
                    capabilities.cpuStoreFence();
                    std.debug.print("Mistral5Agx: ANE gdp_only fallback at layer {d} ({s}); quarantining ANE\n", .{ li, @errorName(err) });
                    dispatches += try runFb(model, &plan.fb_gdp_hi_g[li].?);
                }
            } else {
                dispatches += try runFb(model, lo_g);
                dispatches += try runFb(model, &plan.fb_gdp_hi_g[li].?);
            }
            dispatches += try runFb(model, &plan.gdp_body_g[li].?);
            capabilities.cpuLoadFence();
            rig.prof_gdp_split_ns += agx_dev.clockMonotonicNs() -| ts0;
            continue;
        }

        if (d.kind == .dense_ffn_only) {
            const tp0 = agx_dev.clockMonotonicNs();
            dispatches += try runFb(model, &plan.dense_ffn_g[li].?);
            capabilities.cpuLoadFence();
            rig.prof_post_ns += agx_dev.clockMonotonicNs() -| tp0;
            continue;
        }

        const mi: usize = @intCast(d.moe_idx);
        const moe = &lw.moe;
        const is_mqa = (d.kind == .mqa_moe);
        const mid_sp: usize = if (is_mqa) @intFromBool(need_sparse) else 0;
        const wo_mat = if (is_mqa) try fp8Mat(lw.mqa.wo) else try fp8Mat(lw.gdp.wo);
        const sh_w1_mat = try fp8Mat(moe.sh_w1);
        const sh_w2_mat = try fp8Mat(moe.sh_w2);

        // Window 1: GPU routed MoE W1 || Dual-ANE Mixer Projs
        {
            const w1g = &plan.moe_w1_g[mi].?;
            if (!rig.quarantined) {
                const gdp_mats: ?[4]m5_ane.Fp8HostMat = if (!is_mqa) .{ try fp8Mat(lw.gdp.wq), try fp8Mat(lw.gdp.wk), try fp8Mat(lw.gdp.wv), try fp8Mat(lw.gdp.wo_gate) } else null;
                const mqa_wq_mat: ?m5_ane.Fp8HostMat = if (is_mqa) try fp8Mat(lw.mqa.wq) else null;
                const t0 = try w1g.submitAsync(model.dev);
                const ta0 = agx_dev.clockMonotonicNs();
                const ane_res = if (model.ane_inject_fault_stage == .w1 and model.ane_inject_fault_mi == mi and rig.chunks_executed == 0)
                    @as(anyerror!m5_ane.WindowStats, error.AneInjectedFault)
                else if (gdp_mats) |gm|
                    rig.runGdpMixerProjs(x_norm_ptr, gm[0], gm[1], gm[2], gm[3], q_ptr, k_ptr, v_ptr, z_ptr)
                else
                    rig.runMqaQProj(x_norm_ptr, mqa_wq_mat.?, q_ptr);
                rig.prof_w1_ane_ns += agx_dev.clockMonotonicNs() -| ta0;
                _ = try w1g.wait(model.dev, t0, STEP_TIMEOUT_NS);
                rig.prof_w1_total_ns += agx_dev.clockMonotonicNs() -| t0;
                dispatches += @intCast(w1g.ops.items.len);
                if (ane_res) |_| {
                    capabilities.cpuStoreFence();
                } else |err| {
                    rig.quarantined = true;
                    std.debug.print("Mistral5Agx: ANE W1 fallback at layer {d} ({s}); quarantining ANE\n", .{ li, @errorName(err) });
                    dispatches += try runFb(model, &plan.fb_w1_g[mi].?);
                }
            } else {
                dispatches += try runFb(model, w1g);
                dispatches += try runFb(model, &plan.fb_w1_g[mi].?);
            }
        }

        // Mid: GPU Mixer body || CPU pre-pack wo + sh_w1
        {
            const mg = &plan.mid_g[mi][mid_sp].?;
            const t0 = try mg.submitAsync(model.dev);
            if (!rig.quarantined) rig.prepackWindow2DuringMid(sh_w1_mat, wo_mat, is_mqa);
            const wait_res = mg.wait(model.dev, t0, STEP_TIMEOUT_NS);
            rig.finishPrepackSharedW1();
            _ = try wait_res;
            rig.prof_mid_ns += agx_dev.clockMonotonicNs() -| t0;
            dispatches += @intCast(mg.ops.items.len);
            capabilities.cpuLoadFence();
        }

        // Window 2: GPU routed MoE W2 + combine + up_proj || ANE wo -> NEON wide_write_read_norm -> ANE Shared Expert
        {
            const w2g = &plan.moe_w2_g[mi].?;
            if (!rig.quarantined) {
                const t0 = try w2g.submitAsync(model.dev);
                const ta0 = agx_dev.clockMonotonicNs();
                const wo_res = if (model.ane_inject_fault_stage == .wo and model.ane_inject_fault_mi == mi and rig.chunks_executed == 0)
                    @as(anyerror!m5_ane.WindowStats, error.AneInjectedFault)
                else
                    rig.runWo(attn_mid_ptr, wo_mat, is_mqa, attn_out_ptr);
                var sh_res: anyerror!m5_ane.WindowStats = error.AneQuarantined;
                if (wo_res) |_| {
                    rig.runWideWriteReadNorm(streams_ptr, attn_out_ptr, lw.ffn_norm_host.?, x_norm_ptr, lw.attn_write.w, lw.attn_write.ret, lw.ffn_read.r, m5_sw.NORM_EPS);
                    sh_res = if (model.ane_inject_fault_stage == .sh and model.ane_inject_fault_mi == mi and rig.chunks_executed == 0)
                        @as(anyerror!m5_ane.WindowStats, error.AneInjectedFault)
                    else
                        rig.runSharedExpert(x_norm_ptr, sh_w1_mat, sh_w2_mat, sh_out_ptr);
                } else |_| {}
                rig.prof_w2_ane_ns += agx_dev.clockMonotonicNs() -| ta0;
                _ = try w2g.wait(model.dev, t0, STEP_TIMEOUT_NS);
                rig.prof_w2_total_ns += agx_dev.clockMonotonicNs() -| t0;
                dispatches += @intCast(w2g.ops.items.len);

                if (wo_res) |_| {
                    if (sh_res) |_| {
                        capabilities.cpuStoreFence();
                    } else |err| {
                        rig.quarantined = true;
                        capabilities.cpuStoreFence();
                        std.debug.print("Mistral5Agx: ANE W2 shared-expert fallback at layer {d} ({s}); quarantining ANE\n", .{ li, @errorName(err) });
                        dispatches += try runFb(model, &plan.fb_w2_g[mi].?);
                    }
                } else |err| {
                    rig.quarantined = true;
                    capabilities.cpuStoreFence();
                    std.debug.print("Mistral5Agx: ANE W2 wo fallback at layer {d} ({s}); quarantining ANE\n", .{ li, @errorName(err) });
                    dispatches += try runFb(model, &plan.fb_wo_g[mi].?);
                    dispatches += try runFb(model, &plan.fb_w2_g[mi].?);
                }
            } else {
                dispatches += try runFb(model, w2g);
                dispatches += try runFb(model, &plan.fb_wo_g[mi].?);
                dispatches += try runFb(model, &plan.fb_w2_g[mi].?);
            }
        }

        // Join
        {
            const tp0 = agx_dev.clockMonotonicNs();
            dispatches += try runFb(model, &plan.join_g[mi].?);
            capabilities.cpuLoadFence();
            rig.prof_post_ns += agx_dev.clockMonotonicNs() -| tp0;
        }
    }

    rig.chunks_executed += 1;
    return dispatches;
}
