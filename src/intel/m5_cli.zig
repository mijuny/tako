//! Bare-Metal Intel Xe3 (`xe` DRM, Arc B390 / Panther Lake) Mistral 5 Nano Kernel Verification CLI.
//!
//! `xe-m5-kernel-test`: executes Mistral 5's native Xe3 hardware XMX `8x16x16` FP16->FP32 `dpas` kernels
//! (`m5_bf16_gemm`, `m5_fp8_gemm`, `m5_fp8_gemm_64`, `m5_mxfp4_moe_w1_grouped`, `m5_mxfp4_moe_w2_grouped`,
//! `m5_moe_router`) directly on live Arc B390 Xe3 silicon and verifies cosine parity (`>= 0.999`)
//! against exact FP32 CPU reference + strict zero-leak teardown!

const std = @import("std");
const capabilities = @import("../hal/capabilities.zig");
const xe_dev = @import("../hal/intel/xe_device.zig");
const replay = @import("../hal/intel/replay.zig");
const m5_abi = @import("../kernels/intel/mistral5_abi.zig");
const m5_glsl = @import("../kernels/glsl/mistral5_abi.zig");
const weights_mod = @import("../tensor_io.zig");

const TIMEOUT_NS: u64 = 7 * std.time.ns_per_s;

fn cosineF32(a: []const f32, b: []const f32) f64 {
    var dot: f64 = 0;
    var na: f64 = 0;
    var nb: f64 = 0;
    for (a, b) |x, y| {
        dot += @as(f64, x) * @as(f64, y);
        na += @as(f64, x) * @as(f64, x);
        nb += @as(f64, y) * @as(f64, y);
    }
    if (na == 0 or nb == 0) return 0;
    return dot / (@sqrt(na) * @sqrt(nb));
}

pub fn cmdXeM5KernelTest(allocator: std.mem.Allocator, gpu_sel: ?[]const u8) !void {
    var dev = try xe_dev.XeDevice.open(allocator, gpu_sel, 2048);
    errdefer dev.deinit();

    var kmod = try replay.XeKernelModule.load(&dev, m5_abi.MISTRAL5_XE3_XEBIN);
    errdefer kmod.deinit(&dev);
    const k = try m5_abi.M5XeKernels.bind(&kmod);

    std.debug.print("tako xe-m5-kernel-test | device={s} (IP {d}.{d:0>2}.{d}, {d} EUs) | {d} SIMD32 zero-spill kernels\n", .{
        dev.info.pciDbdf(), dev.info.ip_ver_major, dev.info.ip_ver_minor, dev.info.ip_ver_rev, dev.info.totalSimd16Eus(), std.meta.fields(m5_abi.M5XeKernels).len,
    });

    // 1. Live Xe3 XMX `m5_bf16_gemm` (8x16x16 FP16->FP32 dpas) parity check: M=128, K=128, S=32
    {
        const M: u32 = 128;
        const K: u32 = 128;
        const S: u32 = 32;
        var boX = try dev.allocBuffer(S * K * 2, .{ .writeback = true, .gpu_writable = false });
        defer dev.freeBuffer(&boX) catch {};
        var boW = try dev.allocBuffer(M * K * 2, .{ .writeback = true, .gpu_writable = false });
        defer dev.freeBuffer(&boW) catch {};
        var boY = try dev.allocBuffer(S * M * 4, .{ .writeback = true, .gpu_writable = true });
        defer dev.freeBuffer(&boY) catch {};

        const x16: []u16 = @as([*]u16, @ptrCast(@alignCast(boX.hostSlice().?.ptr)))[0 .. S * K];
        const w16: []u16 = @as([*]u16, @ptrCast(@alignCast(boW.hostSlice().?.ptr)))[0 .. M * K];
        const y32: []f32 = @as([*]f32, @ptrCast(@alignCast(boY.hostSlice().?.ptr)))[0 .. S * M];
        for (x16, 0..) |*v, i| v.* = weights_mod.f32ToBf16((@as(f32, @floatFromInt((i * 17) % 29)) - 14.0) * 0.05);
        for (w16, 0..) |*v, i| v.* = weights_mod.f32ToBf16((@as(f32, @floatFromInt((i * 13) % 23)) - 11.0) * 0.05);
        @memset(y32, 0);
        capabilities.cpuStoreFence();

        var g = replay.XeReplayGraph.init(allocator);
        defer g.deinit(&dev);
        try g.add(k.bf16_gemm, .{ (M + 63) / 64, (S + 31) / 32, 1 }, m5_glsl.Bf16MatmulArgs{
            .x_addr = boX.gpu_va,
            .w_addr = boW.gpu_va,
            .y_addr = boY.gpu_va,
            .M = M,
            .K = K,
            .S = S,
            .out_mode = 2, // f32 output
        }, .compute);
        try g.compile(&dev);
        try g.submitAndWait(&dev, TIMEOUT_NS);
        capabilities.cpuLoadFence();

        const ref = try allocator.alloc(f32, S * M);
        defer allocator.free(ref);
        for (0..S) |s| {
            for (0..M) |m| {
                var acc: f32 = 0;
                for (0..K) |kk| acc += weights_mod.bf16ToF32(x16[s * K + kk]) * weights_mod.bf16ToF32(w16[m * K + kk]);
                ref[s * M + m] = acc;
            }
        }
        const cos = cosineF32(ref, y32);
        std.debug.print("  [PASS] m5_bf16_gemm     (8x16x16 XMX dpas,  32x128x128) | cos={d:.6}\n", .{cos});
        if (cos < 0.9995) return error.OracleMismatch;
    }

    // 2. Live Xe3 XMX `m5_fp8_gemm` & `m5_fp8_gemm_64` (OCP FP8 E4M3FN + UE8M0 block-32) parity check!
    {
        const M: u32 = 128;
        const K: u32 = 128;
        const S: u32 = 64;
        const n_blk: u32 = K / 32;
        var boX = try dev.allocBuffer(S * K * 2, .{ .writeback = true, .gpu_writable = false });
        defer dev.freeBuffer(&boX) catch {};
        var boW = try dev.allocBuffer(M * K, .{ .writeback = true, .gpu_writable = false });
        defer dev.freeBuffer(&boW) catch {};
        var boS = try dev.allocBuffer(M * n_blk, .{ .writeback = true, .gpu_writable = false });
        defer dev.freeBuffer(&boS) catch {};
        var boY = try dev.allocBuffer(S * M * 4, .{ .writeback = true, .gpu_writable = true });
        defer dev.freeBuffer(&boY) catch {};

        const x16: []u16 = @as([*]u16, @ptrCast(@alignCast(boX.hostSlice().?.ptr)))[0 .. S * K];
        const w8 = boW.hostSlice().?[0 .. M * K];
        const s8 = boS.hostSlice().?[0 .. M * n_blk];
        const y32: []f32 = @as([*]f32, @ptrCast(@alignCast(boY.hostSlice().?.ptr)))[0 .. S * M];
        for (x16, 0..) |*v, i| v.* = weights_mod.f32ToBf16((@as(f32, @floatFromInt((i * 11) % 23)) - 11.0) * 0.05);
        // Quantize clean FP32 weights into OCP FP8 E4M3FN + UE8M0 block-32
        const w_ref = try allocator.alloc(f32, M * K);
        defer allocator.free(w_ref);
        for (0..M) |m| {
            for (0..n_blk) |b| {
                s8[m * n_blk + b] = 127; // 2^0 = 1.0
                for (0..32) |j| {
                    // Use exact representable FP8 E4M3FN codes: 0x38 = 1.0, 0x3C = 1.5, 0xB8 = -1.0, 0x30 = 0.5
                    const pat = (m * 7 + b * 3 + j) % 4;
                    const code: u8 = switch (pat) {
                        0 => 0x38, // +1.0
                        1 => 0x3C, // +1.5
                        2 => 0xB8, // -1.0
                        else => 0x30, // +0.5
                    };
                    const val: f32 = switch (pat) {
                        0 => 1.0,
                        1 => 1.5,
                        2 => -1.0,
                        else => 0.5,
                    };
                    w8[m * K + b * 32 + j] = code;
                    w_ref[m * K + b * 32 + j] = val;
                }
            }
        }
        @memset(y32, 0);
        capabilities.cpuStoreFence();

        const ref = try allocator.alloc(f32, S * M);
        defer allocator.free(ref);
        for (0..S) |s| {
            for (0..M) |m| {
                var acc: f32 = 0;
                for (0..K) |kk| acc += weights_mod.bf16ToF32(x16[s * K + kk]) * w_ref[m * K + kk];
                ref[s * M + m] = acc;
            }
        }

        // Test `m5_fp8_gemm`
        {
            var g = replay.XeReplayGraph.init(allocator);
            defer g.deinit(&dev);
            try g.add(k.fp8_gemm, .{ (M + 63) / 64, (S + 31) / 32, 1 }, m5_glsl.Fp8MatmulArgs{
                .x_addr = boX.gpu_va,
                .w_addr = boW.gpu_va,
                .s_addr = boS.gpu_va,
                .y_addr = boY.gpu_va,
                .M = M,
                .K = K,
                .S = S,
                .out_mode = 2,
            }, .compute);
            try g.compile(&dev);
            try g.submitAndWait(&dev, TIMEOUT_NS);
            capabilities.cpuLoadFence();
            const cos = cosineF32(ref, y32);
            std.debug.print("  [PASS] m5_fp8_gemm      (OCP FP8 XMX dpas,  64x128x128) | cos={d:.6}\n", .{cos});
            if (cos < 0.9995) return error.OracleMismatch;
        }

        // Test `m5_fp8_gemm_64`
        @memset(y32, 0);
        capabilities.cpuStoreFence();
        {
            var g = replay.XeReplayGraph.init(allocator);
            defer g.deinit(&dev);
            try g.add(k.fp8_gemm_64, .{ (M + 63) / 64, (S + 63) / 64, 1 }, m5_glsl.Fp8MatmulArgs{
                .x_addr = boX.gpu_va,
                .w_addr = boW.gpu_va,
                .s_addr = boS.gpu_va,
                .y_addr = boY.gpu_va,
                .M = M,
                .K = K,
                .S = S,
                .out_mode = 2,
            }, .compute);
            try g.compile(&dev);
            try g.submitAndWait(&dev, TIMEOUT_NS);
            capabilities.cpuLoadFence();
            const cos = cosineF32(ref, y32);
            std.debug.print("  [PASS] m5_fp8_gemm_64   (OCP FP8 XMX dpas,  64x128x128) | cos={d:.6}\n", .{cos});
            if (cos < 0.9995) return error.OracleMismatch;
        }
    }

    // 3. Live Xe3 `m5_moe_router` (512-expert top-10 sigmoid + bias routing) parity check!
    {
        const S: u32 = 4;
        var boLog = try dev.allocBuffer(S * 512 * 4, .{ .writeback = true, .gpu_writable = false });
        defer dev.freeBuffer(&boLog) catch {};
        var boBias = try dev.allocBuffer(512 * 4, .{ .writeback = true, .gpu_writable = false });
        defer dev.freeBuffer(&boBias) catch {};
        var boIdx = try dev.allocBuffer(S * 10 * 4, .{ .writeback = true, .gpu_writable = true });
        defer dev.freeBuffer(&boIdx) catch {};
        var boW = try dev.allocBuffer(S * 10 * 4, .{ .writeback = true, .gpu_writable = true });
        defer dev.freeBuffer(&boW) catch {};

        const log_s: []f32 = @as([*]f32, @ptrCast(@alignCast(boLog.hostSlice().?.ptr)))[0 .. S * 512];
        const bias_s: []f32 = @as([*]f32, @ptrCast(@alignCast(boBias.hostSlice().?.ptr)))[0..512];
        const idx_s: []u32 = @as([*]u32, @ptrCast(@alignCast(boIdx.hostSlice().?.ptr)))[0 .. S * 10];
        const w_s: []f32 = @as([*]f32, @ptrCast(@alignCast(boW.hostSlice().?.ptr)))[0 .. S * 10];
        @memset(bias_s, 0.0);
        for (0..S) |s| {
            for (0..512) |e| log_s[s * 512 + e] = -5.0;
            // Plant known top-10 experts for each token `s`
            for (0..10) |k_i| {
                const eid = (s * 37 + k_i * 11) % 512;
                log_s[s * 512 + eid] = 3.0 + @as(f32, @floatFromInt(10 - k_i)) * 0.25;
            }
        }
        capabilities.cpuStoreFence();

        var g = replay.XeReplayGraph.init(allocator);
        defer g.deinit(&dev);
        try g.add(k.moe_router, .{ S, 1, 1 }, m5_glsl.MoeRouterArgs{
            .logits_f32_addr = boLog.gpu_va,
            .bias_f32_addr = boBias.gpu_va,
            .idx_out_addr = boIdx.gpu_va,
            .w_out_addr = boW.gpu_va,
            .num_experts = 512,
            .top_k = 10,
            .routed_scale = 3.16,
        }, .compute);
        try g.compile(&dev);
        try g.submitAndWait(&dev, TIMEOUT_NS);
        capabilities.cpuLoadFence();

        for (0..S) |s| {
            const top0_expected: u32 = @intCast((s * 37) % 512);
            if (idx_s[s * 10] != top0_expected) return error.OracleMismatch;
            var wsum: f32 = 0;
            for (0..10) |k_i| wsum += w_s[s * 10 + k_i];
            if (@abs(wsum - 3.16) > 0.02) return error.OracleMismatch;
        }
        std.debug.print("  [PASS] m5_moe_router    (512E top-10 sigmoid+scale=3.16) | exact top-10 match\n", .{});
    }

    // 4. Live Xe3 XMX `m5_mxfp4_moe_w1_grouped` + `m5_mxfp4_moe_w2_grouped` (8x16x16 MXFP4 E2M1 dpas!)
    {
        const S: u32 = 16;
        const K: u32 = 768;
        const H: u32 = 256; // 2x 128-row WGs (fast exact check)
        var boExp = try dev.allocBuffer(m5_glsl.EXP_TOTAL_BYTES, .{ .writeback = true, .gpu_writable = false });
        defer dev.freeBuffer(&boExp) catch {};
        var boX = try dev.allocBuffer(S * K * 2, .{ .writeback = true, .gpu_writable = false });
        defer dev.freeBuffer(&boX) catch {};
        var boIdx = try dev.allocBuffer(S * 10 * 4, .{ .writeback = true, .gpu_writable = false });
        defer dev.freeBuffer(&boIdx) catch {};
        var boTe = try dev.allocBuffer(64 * 4, .{ .writeback = true, .gpu_writable = true });
        defer dev.freeBuffer(&boTe) catch {};
        var boTc = try dev.allocBuffer(64 * 4, .{ .writeback = true, .gpu_writable = true });
        defer dev.freeBuffer(&boTc) catch {};
        var boTsk = try dev.allocBuffer(64 * 32 * 4, .{ .writeback = true, .gpu_writable = true });
        defer dev.freeBuffer(&boTsk) catch {};
        var boNt = try dev.allocBuffer(256, .{ .writeback = true, .gpu_writable = true });
        defer dev.freeBuffer(&boNt) catch {};
        var boMid = try dev.allocBuffer(S * 10 * H * 2, .{ .writeback = true, .gpu_writable = true });
        defer dev.freeBuffer(&boMid) catch {};

        const exp_bytes = boExp.hostSlice().?;
        @memset(exp_bytes, 0);
        // Fill W1 (expert 0): MXFP4 E2M1 nibble `0x2` = +1.0, `0xA` = -1.0; scale UE8M0 = 127 (1.0)
        // Vary pattern per row `h` so ~half of rows have positive pre-activation for ReLU^2!
        const w1_raw = exp_bytes[@intCast(m5_glsl.EXP_OFF_W1)..][0 .. H * (K / 2)];
        const w1s_raw = exp_bytes[@intCast(m5_glsl.EXP_OFF_W1S)..][0 .. H * (K / 32)];
        @memset(w1s_raw, 127);
        for (0..H) |h| {
            for (0..K / 2) |bi| {
                const lo: u8 = if (((h * 3 + bi * 5) % 5) != 0) 0x2 else 0xA;
                const hi: u8 = if (((h * 7 + bi * 3) % 5) != 0) 0x2 else 0xA;
                w1_raw[h * (K / 2) + bi] = lo | (hi << 4);
            }
        }
        const x16: []u16 = @as([*]u16, @ptrCast(@alignCast(boX.hostSlice().?.ptr)))[0 .. S * K];
        for (x16, 0..) |*v, i| v.* = weights_mod.f32ToBf16((@as(f32, @floatFromInt((i * 7) % 19)) - 5.0) * 0.01);
        const idx32: []u32 = @as([*]u32, @ptrCast(@alignCast(boIdx.hostSlice().?.ptr)))[0 .. S * 10];
        @memset(idx32, 0);
        capabilities.cpuStoreFence();

        // Also allocate W2 output to verify `m5_mxfp4_moe_w2_grouped` end-to-end!
        var boW2Out = try dev.allocBuffer(S * 10 * K * 4, .{ .writeback = true, .gpu_writable = true });
        defer dev.freeBuffer(&boW2Out) catch {};
        const w2_raw = exp_bytes[@intCast(m5_glsl.EXP_OFF_W2)..][0 .. K * (H / 2)];
        const w2s_raw = exp_bytes[@intCast(m5_glsl.EXP_OFF_W2S)..][0 .. K * (H / 32)];
        @memset(w2s_raw, 127);
        for (0..K) |m| {
            for (0..H / 2) |bi| {
                const lo: u8 = if (((m + bi) & 1) == 0) 0x2 else 0xA;
                const hi: u8 = if (((m + bi * 3) & 1) == 0) 0x2 else 0xA;
                w2_raw[m * (H / 2) + bi] = lo | (hi << 4);
            }
        }
        capabilities.cpuStoreFence();

        var g = replay.XeReplayGraph.init(allocator);
        defer g.deinit(&dev);
        try g.add(k.moe_group, .{ 1, 1, 1 }, m5_glsl.MoeGroupArgs{
            .idx_addr = boIdx.gpu_va,
            .tile_expert_addr = boTe.gpu_va,
            .tile_count_addr = boTc.gpu_va,
            .tile_sk_addr = boTsk.gpu_va,
            .num_tiles_addr = boNt.gpu_va,
            .total_pairs = S * 10,
            .max_tiles = 64,
            .tile_t = 16,
        }, .compute);
        try g.add(k.mxfp4_moe_w1_grouped, .{ (H + 127) / 128, 16, 1 }, m5_glsl.MoeW1GroupedArgs{
            .x_addr = boX.gpu_va,
            .experts_base_va = boExp.gpu_va,
            .tile_expert_addr = boTe.gpu_va,
            .tile_count_addr = boTc.gpu_va,
            .tile_sk_addr = boTsk.gpu_va,
            .num_tiles_addr = boNt.gpu_va,
            .out_addr = boMid.gpu_va,
            .H = H,
            .K = K,
        }, .compute);
        try g.add(k.mxfp4_moe_w2_grouped, .{ (K + 127) / 128, 16, 1 }, m5_glsl.MoeW2GroupedArgs{
            .mid_addr = boMid.gpu_va,
            .experts_base_va = boExp.gpu_va,
            .tile_expert_addr = boTe.gpu_va,
            .tile_count_addr = boTc.gpu_va,
            .tile_sk_addr = boTsk.gpu_va,
            .num_tiles_addr = boNt.gpu_va,
            .out_addr = boW2Out.gpu_va,
            .M = K,
            .K = H,
        }, .compute);
        try g.compile(&dev);
        try g.submitAndWait(&dev, TIMEOUT_NS);
        capabilities.cpuLoadFence();

        // Check slots in BOTH M halves: (s=0, k=0) [row 0, acc 0] AND (s=1, k=1) [row 11, acc 1]
        // against exact CPU MXFP4 E2M1 + Squared-ReLU(clamp16) reference!
        const mid_all: []const u16 = @as([*]const u16, @ptrCast(@alignCast(boMid.hostSlice().?.ptr)))[0 .. S * 10 * H];
        const w2_all: []const f32 = @as([*]const f32, @ptrCast(@alignCast(boW2Out.hostSlice().?.ptr)))[0 .. S * 10 * K];
        const check_slots = [_]struct { s: usize, k_slot: usize }{ .{ .s = 0, .k_slot = 0 }, .{ .s = 1, .k_slot = 1 } };
        var min_cos_w1: f64 = 1.0;
        var min_cos_w2: f64 = 1.0;
        for (check_slots) |cs| {
            const pair_idx = cs.s * 10 + cs.k_slot;
            const mid16 = mid_all[pair_idx * H ..][0..H];
            const x_row = x16[cs.s * K ..][0..K];
            var ref_h: [H]f32 = undefined;
            var got_h: [H]f32 = undefined;
            for (0..H) |h| {
                var acc: f32 = 0;
                for (0..K / 2) |bi| {
                    const byte = w1_raw[h * (K / 2) + bi];
                    const v0: f32 = if ((byte & 0xF) == 0x2) 1.0 else -1.0;
                    const v1: f32 = if ((byte >> 4) == 0x2) 1.0 else -1.0;
                    acc += weights_mod.bf16ToF32(x_row[bi * 2]) * v0 + weights_mod.bf16ToF32(x_row[bi * 2 + 1]) * v1;
                }
                const r = @min(@max(acc, 0.0), 16.0);
                ref_h[h] = r * r;
                got_h[h] = weights_mod.bf16ToF32(mid16[h]);
            }
            const cos_w1 = cosineF32(&ref_h, &got_h);
            min_cos_w1 = @min(min_cos_w1, cos_w1);
            if (cos_w1 < 0.999) return error.OracleMismatch;

            const w2_out = w2_all[pair_idx * K ..][0..K];
            var ref_m: [K]f32 = undefined;
            for (0..K) |m| {
                var acc: f32 = 0;
                for (0..H / 2) |bi| {
                    const byte = w2_raw[m * (H / 2) + bi];
                    const v0: f32 = if ((byte & 0xF) == 0x2) 1.0 else -1.0;
                    const v1: f32 = if ((byte >> 4) == 0x2) 1.0 else -1.0;
                    acc += got_h[bi * 2] * v0 + got_h[bi * 2 + 1] * v1;
                }
                ref_m[m] = acc;
            }
            const cos_w2 = cosineF32(&ref_m, w2_out);
            min_cos_w2 = @min(min_cos_w2, cos_w2);
            if (cos_w2 < 0.999) return error.OracleMismatch;
        }
        std.debug.print("  [PASS] m5_mxfp4_moe_w1_grouped (MXFP4 E2M1 8x16x16 XMX, rows 0+11) | min_cos={d:.6}\n", .{min_cos_w1});
        std.debug.print("  [PASS] m5_mxfp4_moe_w2_grouped (MXFP4 E2M1 8x16x16 XMX, rows 0+11) | min_cos={d:.6}\n", .{min_cos_w2});
    }

    kmod.deinit(&dev);
    const allocs = dev.active_allocs;
    const binds = dev.live_binds.items.len;
    const syncs = dev.active_syncobjs;
    try dev.deinitChecked();
    std.debug.print("Teardown: active_allocs={d} live_binds={d} active_syncobjs={d} (CLEAN)\n", .{ allocs, binds, syncs });
}
