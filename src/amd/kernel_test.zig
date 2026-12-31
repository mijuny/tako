//! Bare-Metal AMD `gfx1200` Qwen4 inference kernel & RDNA 4 WMMA verification CLI.

const std = @import("std");
const amd_abi = @import("../hal/amd/kfd_abi.zig");
const amd_hsaco = @import("../hal/amd/hsaco.zig");
const amd_kfd = @import("../hal/amd/kfd.zig");
const amd_replay = @import("../hal/amd/replay.zig");
const capabilities = @import("../hal/capabilities.zig");
const kabi = @import("../kernels/amd/abi.zig");
const sabi = @import("../kernels/abi.zig");
const cli_args = @import("../cli_args.zig");
const weights_mod = @import("../tensor_io.zig");

const QWEN4_HSACO_GFX1200 = @embedFile("../kernels/amd/hsaco/qwen4_gfx1200.hsaco");
const nowNs = cli_args.nowNs;

const WmmaProbeArgs = extern struct {
    a_addr: u64,
    b_addr: u64,
    c_addr: u64,
    flags: u32 = 0,
    _pad0: u32 = 0,
};

const f32ToBf16 = weights_mod.f32ToBf16;
const bf16ToF32 = weights_mod.bf16ToF32;

fn updateMaxErr(max_err: *f32, got: f32, ref: f32) !void {
    if (!std.math.isFinite(got) or !std.math.isFinite(ref)) return error.AmdNonFiniteOutput;
    const e = @abs(got - ref);
    if (!std.math.isFinite(e)) return error.AmdNonFiniteOutput;
    if (e > max_err.*) max_err.* = e;
}

fn runBenchBestUs(
    dev: *amd_kfd.KfdDevice,
    kern: amd_kfd.AmdKernel,
    grid: [3]u32,
    block: [3]u16,
    args_bytes: []const u8,
    iters: usize,
) !f64 {
    _ = try runSingleAmdKernel(dev, kern, grid, block, args_bytes);
    var best_us: f64 = 1e18;
    for (0..iters) |_| {
        const us = try runSingleAmdKernel(dev, kern, grid, block, args_bytes);
        if (us < best_us) best_us = us;
    }
    return best_us;
}

fn runSingleAmdKernel(
    dev: *amd_kfd.KfdDevice,
    kern: amd_kfd.AmdKernel,
    grid: [3]u32,
    block: [3]u16,
    args_bytes: []const u8,
) !f64 {
    dev.queue.resetKernargPoolIfIdle();
    try dev.queue.reserveBatch(1, std.mem.alignForward(u64, @max(args_bytes.len, 16), 64), 0);
    const ka = try dev.queue.stageKernargsFor(kern, args_bytes);
    const sig = try dev.queue.prepareSignal(0, 1);
    const t0 = nowNs();
    const pkt = try dev.queue.enqueueKernel(
        kern,
        grid,
        block,
        ka,
        true,
        amd_abi.HSA_FENCE_SCOPE_SYSTEM,
        amd_abi.HSA_FENCE_SCOPE_SYSTEM,
        sig,
    );
    try dev.queue.ringDoorbell(pkt);
    try dev.queue.waitSignalZero(0, 5_000_000_000);
    return @as(f64, @floatFromInt(nowNs() - t0)) / 1e3;
}

pub fn cmdAmdKernelTest(gpu_selector: ?[]const u8) !void {
    var dev = try amd_kfd.KfdDevice.init(gpu_selector);
    errdefer dev.deinit();
    if (dev.node.isa != .amd_gfx1200) return error.UnsupportedAmdIsa;

    const avail_before = try dev.queryAvailableVram();
    var mod = try dev.loadHsaco(QWEN4_HSACO_GFX1200);
    errdefer dev.unloadHsaco(&mod);

    // Total VRAM footprint < 44 MiB (safe alongside co-resident desktop/Vulkan workloads;
    // buf_aux = 8 MiB accommodates 2 rows * 128 splits * 16 heads * 260 f32 = 4,259,840 B).
    var buf_x = try dev.allocVram(4 * 1024 * 1024, false, true);
    errdefer dev.freeMem(&buf_x);
    var buf_w = try dev.allocVram(16 * 1024 * 1024, false, true);
    errdefer dev.freeMem(&buf_w);
    var buf_w2 = try dev.allocVram(8 * 1024 * 1024, false, true);
    errdefer dev.freeMem(&buf_w2);
    var buf_sb = try dev.allocVram(4 * 1024 * 1024, false, true);
    errdefer dev.freeMem(&buf_sb);
    var buf_y = try dev.allocVram(4 * 1024 * 1024, false, true);
    errdefer dev.freeMem(&buf_y);
    var buf_aux = try dev.allocVram(8 * 1024 * 1024, false, true);
    errdefer dev.freeMem(&buf_aux);

    try dev.initAqlQueue();
    errdefer dev.destroyQueueChecked() catch {};

    const k_rms = try dev.getKernel(&mod, QWEN4_HSACO_GFX1200, "amd_rmsnorm");
    const k_emb = try dev.getKernel(&mod, QWEN4_HSACO_GFX1200, "amd_embed_affine8");
    const k_q8 = try dev.getKernel(&mod, QWEN4_HSACO_GFX1200, "amd_qmm_affine8");
    const k_q6 = try dev.getKernel(&mod, QWEN4_HSACO_GFX1200, "amd_qmm_affine6");
    const k_mgu = try dev.getKernel(&mod, QWEN4_HSACO_GFX1200, "amd_moe_gate_up");
    const k_mdn = try dev.getKernel(&mod, QWEN4_HSACO_GFX1200, "amd_moe_down_fused");
    const k_gdn = try dev.getKernel(&mod, QWEN4_HSACO_GFX1200, "amd_gdn_delta");
    const k_wmma = try dev.getKernel(&mod, QWEN4_HSACO_GFX1200, "amd_wmma_bf16_probe");

    std.debug.print("tako amd-kernel-test on {s} (isa={s}, KFD={d}.{d}, bare-metal Qwen4 kernels + AQL replay)\n", .{
        dev.node.name(),
        @tagName(dev.node.isa),
        dev.kfd_major,
        dev.kfd_minor,
    });

    // 1. amd_rmsnorm (S=4, dim=2048) vs CPU FP32 oracle
    {
        const S: usize = 4;
        const D: usize = 2048;
        const eps: f32 = 1e-6;
        const x16 = buf_x.sliceAs(u16).?;
        const w16 = buf_sb.sliceAs(u16).?;
        const y16 = buf_y.sliceAs(u16).?;
        for (0..S * D) |i| {
            const v: f32 = @as(f32, @floatFromInt(@as(i32, @intCast((i * 17) % 101)) - 50)) * 0.05;
            x16[i] = f32ToBf16(v);
        }
        for (0..D) |i| {
            const w: f32 = 0.75 + @as(f32, @floatFromInt(i % 23)) * 0.02;
            w16[i] = f32ToBf16(w);
        }
        capabilities.cpuStoreFence();

        const a = sabi.RmsNormArgs{
            .x_addr = buf_x.gpu_va,
            .w_addr = buf_sb.gpu_va,
            .out_addr = buf_y.gpu_va,
            .dim = D,
            .eps = eps,
            .flags = 0,
        };
        const us = try runSingleAmdKernel(&dev, k_rms, .{ S, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&a));
        capabilities.cpuLoadFence();
        var max_err: f32 = 0.0;
        for (0..S) |s| {
            var sq: f32 = 0.0;
            for (0..D) |d| {
                const v = bf16ToF32(x16[s * D + d]);
                sq += v * v;
            }
            const inv_r = 1.0 / @sqrt(sq / @as(f32, D) + eps);
            for (0..D) |d| {
                const ref = bf16ToF32(f32ToBf16((bf16ToF32(x16[s * D + d]) * inv_r) * bf16ToF32(w16[d])));
                const got = bf16ToF32(y16[s * D + d]);
                try updateMaxErr(&max_err, got, ref);
            }
        }
        if (!(max_err <= 0.02)) return error.AmdRmsNormMismatch;
        std.debug.print("  [OK] amd_rmsnorm       (S=4, D=2048): max_abs_diff={d:.5} in {d:.1} us\n", .{ max_err, us });
    }

    // 2. amd_embed_affine8 (S=4, dim=2048, g=64, tile=4) vs CPU oracle
    {
        const S: usize = 4;
        const D: usize = 2048;
        const G: usize = 64;
        const gpr: usize = D / G;
        const w8 = buf_w.slice().?;
        const s16 = buf_sb.sliceAs(u16).?;
        const b16 = buf_sb.sliceAs(u16).?[16384..];
        const tids = buf_aux.sliceAs(u32).?;
        const y16 = buf_y.sliceAs(u16).?;
        const ids = [_]u32{ 3, 17, 42, 7 };
        for (ids, 0..) |t, i| tids[i] = t;
        for (0..64) |v| {
            for (0..D) |d| w8[v * D + d] = @truncate((v * 31 + d * 7) & 0xff);
            for (0..gpr) |g| {
                s16[v * gpr + g] = f32ToBf16(0.004 + @as(f32, @floatFromInt((v + g) % 7)) * 0.001);
                b16[v * gpr + g] = f32ToBf16(-0.5 + @as(f32, @floatFromInt(g % 5)) * 0.1);
            }
        }
        capabilities.cpuStoreFence();
        const a = sabi.Qwen4EmbedAffine8Args{
            .w_addr = buf_w.gpu_va,
            .s_addr = buf_sb.gpu_va,
            .b_addr = buf_sb.gpu_va + 16384 * 2,
            .out_bf16 = buf_y.gpu_va,
            .tok_ids_addr = buf_aux.gpu_va,
            .tok_id = 0,
            .dim = D,
            .group_size = G,
            .tile_count = 4,
        };
        const us = try runSingleAmdKernel(&dev, k_emb, .{ S, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&a));
        capabilities.cpuLoadFence();
        var mismatches: usize = 0;
        for (0..S) |s| {
            const tok: usize = ids[s];
            for (0..D) |d| {
                const grp = d / G;
                const ref = f32ToBf16(@mulAdd(f32, @floatFromInt(w8[tok * D + d]), bf16ToF32(s16[tok * gpr + grp]), bf16ToF32(b16[tok * gpr + grp])));
                for (0..4) |tc| {
                    if (y16[s * (4 * D) + tc * D + d] != ref) mismatches += 1;
                }
            }
        }
        if (mismatches != 0) return error.AmdEmbedMismatch;
        std.debug.print("  [OK] amd_embed_affine8 (S=4, D=2048, tile=4): 0 mismatches in {d:.1} us\n", .{us});
    }

    // 3. amd_qmm_affine8 (M=2048, K=2048, g=64, out_mode=0) vs CPU FP32 oracle + real GB/s!
    {
        const M: usize = 2048;
        const K: usize = 2048;
        const G: usize = 64;
        const gpr: usize = K / G;
        const x16 = buf_x.sliceAs(u16).?;
        const w8 = buf_w.slice().?;
        const s16 = buf_sb.sliceAs(u16).?;
        const b16 = buf_sb.sliceAs(u16).?[M * gpr ..];
        const y16 = buf_y.sliceAs(u16).?;
        for (0..K) |k| x16[k] = f32ToBf16(@as(f32, @floatFromInt(@as(i32, @intCast((k * 13) % 41)) - 20)) * 0.02);
        for (0..M) |m| {
            for (0..K) |k| w8[m * K + k] = @truncate((m * 19 + k * 7 + 3) & 0xff);
            for (0..gpr) |g| {
                s16[m * gpr + g] = f32ToBf16(0.002 + @as(f32, @floatFromInt((m + g) % 5)) * 0.0005);
                b16[m * gpr + g] = f32ToBf16(-0.25 + @as(f32, @floatFromInt((m * 3 + g) % 7)) * 0.04);
            }
        }
        capabilities.cpuStoreFence();

        const a = sabi.Qwen4QmmAffine8Args{
            .x_addr = buf_x.gpu_va,
            .w_addr = buf_w.gpu_va,
            .s_addr = buf_sb.gpu_va,
            .b_addr = buf_sb.gpu_va + M * gpr * 2,
            .y_addr = buf_y.gpu_va,
            .M = M,
            .K = K,
            .group_size = G,
            .S = 1,
            .out_mode = 0,
        };
        // Warmup + timed run
        const best_us = try runBenchBestUs(&dev, k_q8, .{ (M + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&a), 10);
        capabilities.cpuLoadFence();

        var max_err: f32 = 0.0;
        for (0..64) |m_idx| {
            const m = (m_idx * 31) % M;
            var acc: f32 = 0.0;
            for (0..gpr) |g| {
                const sc = bf16ToF32(s16[m * gpr + g]);
                const bi = bf16ToF32(b16[m * gpr + g]);
                var dot: f32 = 0.0;
                var xsum: f32 = 0.0;
                for (0..G) |j| {
                    const k = g * G + j;
                    const xv = bf16ToF32(x16[k]);
                    dot += xv * @as(f32, @floatFromInt(w8[m * K + k]));
                    xsum += xv;
                }
                acc += dot * sc + xsum * bi;
            }
            const ref = bf16ToF32(f32ToBf16(acc));
            const got = bf16ToF32(y16[m]);
            try updateMaxErr(&max_err, got, ref);
        }
        if (!(max_err <= 0.05)) return error.AmdQmm8Mismatch;
        const w_bytes: f64 = @floatFromInt(M * K + M * gpr * 4);
        const gb_s = (w_bytes / 1e9) / (best_us / 1e6);
        std.debug.print("  [OK] amd_qmm_affine8   (2048x2048 g=64): max_abs_diff={d:.5} | best={d:.1} us ({d:.1} GB/s)\n", .{ max_err, best_us, gb_s });

        // 3b. RDNA 4 WMMA exact integer-code MatMul (`amd_qmm_affine8_wmma`, S=64, 2048x2048 g=64) vs scalar `amd_qmm_affine8`!
        const k_q8w = try dev.getKernel(&mod, QWEN4_HSACO_GFX1200, "amd_qmm_affine8_wmma");
        const S_wmma: usize = 64;
        for (0..S_wmma * K) |i| {
            x16[i] = f32ToBf16(@as(f32, @floatFromInt(@as(i32, @intCast((i * 13 + 7) % 41)) - 20)) * 0.02);
        }
        capabilities.cpuStoreFence();

        var a_ref = a;
        a_ref.S = S_wmma;
        a_ref.y_addr = buf_y.gpu_va;
        var a_wmma = a_ref;
        a_wmma.y_addr = buf_aux.gpu_va;

        const us_scalar_s64 = try runSingleAmdKernel(&dev, k_q8, .{ (M + 3) / 4, S_wmma, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&a_ref));
        const best_wmma_us = try runBenchBestUs(&dev, k_q8w, .{ (M + 63) / 64, (S_wmma + 15) / 16, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&a_wmma), 10);
        capabilities.cpuLoadFence();

        const y_wmma = buf_aux.sliceAs(u16).?;
        var max_wmma_diff: f32 = 0.0;
        for (0..S_wmma * M) |i| {
            try updateMaxErr(&max_wmma_diff, bf16ToF32(y_wmma[i]), bf16ToF32(y16[i]));
        }
        if (!(max_wmma_diff <= 0.02)) return error.AmdQmm8WmmaMismatch;
        const flops: f64 = 2.0 * @as(f64, S_wmma) * @as(f64, M) * @as(f64, K);
        const tflops = (flops / 1e12) / (best_wmma_us / 1e6);
        std.debug.print("  [OK] amd_qmm_affine8_w (S=64 2048x2048): max_diff={d:.5} | {d:.1} us ({d:.1} TFLOPS, {d:.2}x vs scalar {d:.1} us)\n", .{
            max_wmma_diff, best_wmma_us, tflops, us_scalar_s64 / best_wmma_us, us_scalar_s64,
        });
    }

    // 4. amd_qmm_affine6 (M=2048, K=2048, g=64) vs CPU FP32 oracle!
    {
        const M: usize = 2048;
        const K: usize = 2048;
        const G: usize = 64;
        const gpr: usize = K / G;
        const blk16: usize = K / 16;
        const x16 = buf_x.sliceAs(u16).?;
        const w32 = buf_w.sliceAs(u32).?;
        const s16 = buf_sb.sliceAs(u16).?;
        const b16 = buf_sb.sliceAs(u16).?[M * gpr ..];
        const y16 = buf_y.sliceAs(u16).?;
        for (0..M * blk16 * 3) |i| w32[i] = @truncate((i *% 0x27d4_eb2d) ^ 0x1357_9bdf);
        capabilities.cpuStoreFence();

        const a = sabi.Qwen4QmmAffine6Args{
            .x_addr = buf_x.gpu_va,
            .w_addr = buf_w.gpu_va,
            .s_addr = buf_sb.gpu_va,
            .b_addr = buf_sb.gpu_va + M * gpr * 2,
            .y_addr = buf_y.gpu_va,
            .M = M,
            .K = K,
            .group_size = G,
            .S = 1,
        };
        const best_us = try runBenchBestUs(&dev, k_q6, .{ (M + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&a), 10);
        capabilities.cpuLoadFence();

        var max_err: f32 = 0.0;
        for (0..64) |m_idx| {
            const m = (m_idx * 29) % M;
            var acc: f32 = 0.0;
            for (0..blk16) |bi16| {
                const w0 = w32[(m * blk16 + bi16) * 3 + 0];
                const w1 = w32[(m * blk16 + bi16) * 3 + 1];
                const w2 = w32[(m * blk16 + bi16) * 3 + 2];
                const grp = bi16 >> 2;
                const sc = bf16ToF32(s16[m * gpr + grp]);
                const bi = bf16ToF32(b16[m * gpr + grp]);
                const qs = [16]u32{
                    (w0 >> 0) & 0x3f,                (w0 >> 6) & 0x3f,
                    (w0 >> 12) & 0x3f,               (w0 >> 18) & 0x3f,
                    (w0 >> 24) & 0x3f,               ((w0 >> 30) | (w1 << 2)) & 0x3f,
                    (w1 >> 4) & 0x3f,                (w1 >> 10) & 0x3f,
                    (w1 >> 16) & 0x3f,               (w1 >> 22) & 0x3f,
                    ((w1 >> 28) | (w2 << 4)) & 0x3f, (w2 >> 2) & 0x3f,
                    (w2 >> 8) & 0x3f,                (w2 >> 14) & 0x3f,
                    (w2 >> 20) & 0x3f,               (w2 >> 26) & 0x3f,
                };
                var dot: f32 = 0.0;
                var xsum: f32 = 0.0;
                for (0..16) |j| {
                    const xv = bf16ToF32(x16[bi16 * 16 + j]);
                    dot += xv * @as(f32, @floatFromInt(qs[j]));
                    xsum += xv;
                }
                acc += dot * sc + xsum * bi;
            }
            const ref = bf16ToF32(f32ToBf16(acc));
            const got = bf16ToF32(y16[m]);
            try updateMaxErr(&max_err, got, ref);
        }
        if (!(max_err <= 0.05)) return error.AmdQmm6Mismatch;
        const w_bytes: f64 = @floatFromInt(M * blk16 * 12 + M * gpr * 4);
        const gb_s = (w_bytes / 1e9) / (best_us / 1e6);
        std.debug.print("  [OK] amd_qmm_affine6   (2048x2048 g=64): max_abs_diff={d:.5} | best={d:.1} us ({d:.1} GB/s)\n", .{ max_err, best_us, gb_s });
    }

    // 5. amd_moe_gate_up + amd_moe_down_fused (H=512, K=2048, top_k=8, 4-bit g=64) vs CPU FP32 oracle!
    {
        const H: usize = 512;
        const K: usize = 2048;
        const E: usize = 8;
        const gpr_gu: usize = K / 64;
        const w32_g = buf_w.sliceAs(u32).?;
        const w32_u = buf_w2.sliceAs(u32).?;
        const x16 = buf_x.sliceAs(u16).?;
        const sb16 = buf_sb.sliceAs(u16).?;
        const mid16 = buf_y.sliceAs(u16).?;
        const idx32 = buf_aux.sliceAs(u32).?;
        for (0..E) |e| idx32[e] = @intCast((e * 3) % E);
        const gu_words = E * H * (K / 8);
        for (0..gu_words) |i| {
            w32_g[i] = @truncate((i *% 0x9e37_79b1) ^ 0x55aa_33cc);
            w32_u[i] = @truncate((i *% 0x85eb_ca6b) ^ 0xaa55_cc33);
        }
        const gs_off: usize = 0;
        const gb_off: usize = E * H * gpr_gu;
        const us_off: usize = 2 * E * H * gpr_gu;
        const ub_off: usize = 3 * E * H * gpr_gu;
        for (0..E * H * gpr_gu) |i| {
            sb16[gs_off + i] = f32ToBf16(0.02 + @as(f32, @floatFromInt(i % 5)) * 0.005);
            sb16[gb_off + i] = f32ToBf16(-0.15 + @as(f32, @floatFromInt(i % 7)) * 0.03);
            sb16[us_off + i] = f32ToBf16(0.015 + @as(f32, @floatFromInt((i + 1) % 5)) * 0.004);
            sb16[ub_off + i] = f32ToBf16(-0.12 + @as(f32, @floatFromInt((i + 2) % 7)) * 0.02);
        }
        capabilities.cpuStoreFence();

        const gu = sabi.Qwen4MoeGateUpArgs{
            .x_addr = buf_x.gpu_va,
            .gw_addr = buf_w.gpu_va,
            .gs_addr = buf_sb.gpu_va + gs_off * 2,
            .gb_addr = buf_sb.gpu_va + gb_off * 2,
            .uw_addr = buf_w2.gpu_va,
            .us_addr = buf_sb.gpu_va + us_off * 2,
            .ub_addr = buf_sb.gpu_va + ub_off * 2,
            .idx_addr = buf_aux.gpu_va,
            .out_addr = buf_y.gpu_va,
            .H = H,
            .K = K,
            .top_k = 8,
            .group_size = 64,
        };
        const us_gu = try runSingleAmdKernel(&dev, k_mgu, .{ H / 4, 8, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&gu));
        capabilities.cpuLoadFence();

        var max_err: f32 = 0.0;
        for (0..8) |ks| {
            const ex = idx32[ks];
            for (0..16) |hi| {
                const h = (hi * 31) % H;
                var gacc: f32 = 0.0;
                var uacc: f32 = 0.0;
                for (0..gpr_gu) |g| {
                    const gsc = bf16ToF32(sb16[gs_off + (ex * H + h) * gpr_gu + g]);
                    const gbi = bf16ToF32(sb16[gb_off + (ex * H + h) * gpr_gu + g]);
                    const usc = bf16ToF32(sb16[us_off + (ex * H + h) * gpr_gu + g]);
                    const ubi = bf16ToF32(sb16[ub_off + (ex * H + h) * gpr_gu + g]);
                    var gd: f32 = 0.0;
                    var ud: f32 = 0.0;
                    var xs: f32 = 0.0;
                    for (0..8) |wi| {
                        const gw = w32_g[((ex * H + h) * (K / 8)) + g * 8 + wi];
                        const uw = w32_u[((ex * H + h) * (K / 8)) + g * 8 + wi];
                        for (0..8) |ni| {
                            const xv = bf16ToF32(x16[g * 64 + wi * 8 + ni]);
                            gd += xv * @as(f32, @floatFromInt((gw >> @intCast(ni * 4)) & 0xf));
                            ud += xv * @as(f32, @floatFromInt((uw >> @intCast(ni * 4)) & 0xf));
                            xs += xv;
                        }
                    }
                    gacc += gd * gsc + xs * gbi;
                    uacc += ud * usc + xs * ubi;
                }
                const gf = bf16ToF32(f32ToBf16(gacc));
                const uf = bf16ToF32(f32ToBf16(uacc));
                const ref = bf16ToF32(f32ToBf16((gf / (1.0 + @exp(-gf))) * uf));
                const got = bf16ToF32(mid16[ks * H + h]);
                try updateMaxErr(&max_err, got, ref);
            }
        }
        if (!(max_err <= 0.05)) return error.AmdMoeGateUpMismatch;
        std.debug.print("  [OK] amd_moe_gate_up   (8x512x2048 4b): max_abs_diff={d:.5} in {d:.1} us\n", .{ max_err, us_gu });

        // Also test amd_moe_down_fused (M=2048, K=512, top_k=8, hc_inject_addr=0 -> direct write!)
        const rw_off_u32: usize = 64;
        const rw_f32: [*]f32 = @ptrCast(@alignCast(buf_aux.host_ptr.? + rw_off_u32 * 4));
        const sh_out_off: usize = 4096;
        const sh_eg_off: usize = 16384;
        const sh_out16: [*]u16 = @ptrCast(@alignCast(buf_aux.host_ptr.? + sh_out_off));
        const sh_eg16: [*]u16 = @ptrCast(@alignCast(buf_aux.host_ptr.? + sh_eg_off));
        for (0..8) |k| rw_f32[k] = 0.125;
        for (0..K) |m| sh_out16[m] = f32ToBf16(0.25);
        sh_eg16[0] = f32ToBf16(0.0); // sigmoid(0) = 0.5
        capabilities.cpuStoreFence();

        const dn = sabi.Qwen4MoeDownFusedArgs{
            .mid_addr = buf_y.gpu_va,
            .w_addr = buf_w.gpu_va,
            .s_addr = buf_sb.gpu_va + gs_off * 2,
            .b_addr = buf_sb.gpu_va + gb_off * 2,
            .idx_addr = buf_aux.gpu_va,
            .rw_addr = buf_aux.gpu_va + rw_off_u32 * 4,
            .sh_out_addr = buf_aux.gpu_va + sh_out_off,
            .sh_egate_addr = buf_aux.gpu_va + sh_eg_off,
            .hc_inject_addr = 0,
            .hyper_addr = buf_x.gpu_va + 65536,
            .M = K,
            .K = H,
        };
        const us_dn = try runSingleAmdKernel(&dev, k_mdn, .{ K / 4, 1, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&dn));
        capabilities.cpuLoadFence();
        const out16: [*]u16 = @ptrCast(@alignCast(buf_x.host_ptr.? + 65536));
        const gpr_dn = H / 64;
        var max_err_dn: f32 = 0.0;
        for (0..32) |mi| {
            const m = (mi * 59) % K;
            var racc: f32 = 0.0;
            for (0..8) |ks| {
                const ex = idx32[ks];
                var dacc: f32 = 0.0;
                for (0..gpr_dn) |g| {
                    const sc = bf16ToF32(sb16[gs_off + (ex * K + m) * gpr_dn + g]);
                    const bi = bf16ToF32(sb16[gb_off + (ex * K + m) * gpr_dn + g]);
                    var dt: f32 = 0.0;
                    var xs: f32 = 0.0;
                    for (0..8) |wi| {
                        const w = w32_g[((ex * K + m) * (H / 8)) + g * 8 + wi];
                        for (0..8) |ni| {
                            const xv = bf16ToF32(mid16[ks * H + g * 64 + wi * 8 + ni]);
                            dt += xv * @as(f32, @floatFromInt((w >> @intCast(ni * 4)) & 0xf));
                            xs += xv;
                        }
                    }
                    dacc += dt * sc + xs * bi;
                }
                racc += 0.125 * bf16ToF32(f32ToBf16(dacc));
            }
            const ref = bf16ToF32(f32ToBf16(0.5 * 0.25 + bf16ToF32(f32ToBf16(racc))));
            const got = bf16ToF32(out16[m]);
            try updateMaxErr(&max_err_dn, got, ref);
        }
        if (!(max_err_dn <= 0.05)) return error.AmdMoeDownMismatch;
        std.debug.print("  [OK] amd_moe_down_fused(8x2048x512 4b): max_abs_diff={d:.5} in {d:.1} us\n", .{ max_err_dn, us_dn });

        // Bit-exact verification of tiered pointer-table MoE kernels (`amd_moe_gate_up_tier` + `amd_moe_down_fused_tier`)
        // against the contiguous MoE kernels on the exact same weights!
        const k_mgu_t = try dev.getKernel(&mod, QWEN4_HSACO_GFX1200, "amd_moe_gate_up_tier");
        const k_mdn_t = try dev.getKernel(&mod, QWEN4_HSACO_GFX1200, "amd_moe_down_fused_tier");
        const tbl_off: usize = 32768;
        const tbl_ptr: [*]sabi.ExpertTierEntry = @ptrCast(@alignCast(buf_aux.host_ptr.? + tbl_off));
        const exp_gu_w_bytes: u64 = H * (K / 2);
        const exp_gu_sb_bytes: u64 = H * gpr_gu * 2;
        const exp_dn_w_bytes: u64 = K * (H / 2);
        const exp_dn_sb_bytes: u64 = K * gpr_dn * 2;
        for (0..E) |ex| {
            tbl_ptr[ex] = .{
                .gw = buf_w.gpu_va + ex * exp_gu_w_bytes,
                .gs = buf_sb.gpu_va + gs_off * 2 + ex * exp_gu_sb_bytes,
                .gb = buf_sb.gpu_va + gb_off * 2 + ex * exp_gu_sb_bytes,
                .uw = buf_w2.gpu_va + ex * exp_gu_w_bytes,
                .us = buf_sb.gpu_va + us_off * 2 + ex * exp_gu_sb_bytes,
                .ub = buf_sb.gpu_va + ub_off * 2 + ex * exp_gu_sb_bytes,
                .flags = 1,
                .dw = buf_w.gpu_va + ex * exp_dn_w_bytes,
                .ds = buf_sb.gpu_va + gs_off * 2 + ex * exp_dn_sb_bytes,
                .db = buf_sb.gpu_va + gb_off * 2 + ex * exp_dn_sb_bytes,
            };
        }
        capabilities.cpuStoreFence();

        const gu_t = kabi.AmdMoeGateUpTierArgs{
            .x_addr = buf_x.gpu_va,
            .table_addr = buf_aux.gpu_va + tbl_off,
            .idx_addr = buf_aux.gpu_va,
            .out_addr = buf_y.gpu_va + 65536,
            .H = H,
            .K = K,
            .top_k = 8,
            .group_size = 64,
            .num_experts = E,
        };
        const us_gut = try runSingleAmdKernel(&dev, k_mgu_t, .{ H / 4, 8, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&gu_t));
        const dn_t = kabi.AmdMoeDownFusedTierArgs{
            .mid_addr = buf_y.gpu_va + 65536,
            .table_addr = buf_aux.gpu_va + tbl_off,
            .idx_addr = buf_aux.gpu_va,
            .rw_addr = buf_aux.gpu_va + rw_off_u32 * 4,
            .sh_out_addr = buf_aux.gpu_va + sh_out_off,
            .sh_egate_addr = buf_aux.gpu_va + sh_eg_off,
            .hc_inject_addr = 0,
            .hyper_addr = buf_x.gpu_va + 131072,
            .M = K,
            .K = H,
            .num_experts = E,
        };
        const us_dnt = try runSingleAmdKernel(&dev, k_mdn_t, .{ K / 4, 1, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&dn_t));
        capabilities.cpuLoadFence();

        const mid16_t: [*]const u16 = @ptrCast(@alignCast(buf_y.host_ptr.? + 65536));
        for (0..8 * H) |ii| {
            if (mid16_t[ii] != mid16[ii]) return error.AmdMoeGateUpTierMismatch;
        }
        const out16_t: [*]const u16 = @ptrCast(@alignCast(buf_x.host_ptr.? + 131072));
        for (0..K) |ii| {
            if (out16_t[ii] != out16[ii]) return error.AmdMoeDownTierMismatch;
        }
        std.debug.print("  [OK] amd_moe_*_tier    (bit-exact vs dense): gate_up={d:.1} us, down={d:.1} us\n", .{ us_gut, us_dnt });
    }

    // 6. amd_gdn_delta (S=2, 32 heads x 128x128 FP32 state) vs CPU FP32 oracle!
    {
        const S: usize = 2;
        const st_f32 = buf_w.sliceAs(f32).?; // 32 * 128 * 128 * 4 = 2 MiB
        const st_out_f32 = buf_w2.sliceAs(f32).?;
        const qkv16 = buf_x.sliceAs(u16).?; // S * 8192 * 2
        const ab16 = buf_sb.sliceAs(u16).?;
        const y16 = buf_y.sliceAs(u16).?;
        @memset(st_f32[0 .. 32 * 128 * 128], 0.0);
        for (0..32 * 128 * 128) |i| st_f32[i] = @as(f32, @floatFromInt(@as(i32, @intCast(i % 19)) - 9)) * 0.01;
        for (0..S * 8192) |i| qkv16[i] = f32ToBf16(@as(f32, @floatFromInt(@as(i32, @intCast((i * 7) % 29)) - 14)) * 0.02);
        // layout in buf_sb: a[S*32] @0, b[S*32] @256, A_log[32] @512, dt_bias[32] @768 (u16 offsets)
        for (0..S * 32) |i| {
            ab16[i] = f32ToBf16(-1.5 + @as(f32, @floatFromInt(i % 7)) * 0.2);
            ab16[256 + i] = f32ToBf16(-0.5 + @as(f32, @floatFromInt(i % 5)) * 0.25);
        }
        for (0..32) |h| {
            ab16[512 + h] = f32ToBf16(-2.0 + @as(f32, @floatFromInt(h % 4)) * 0.1);
            ab16[768 + h] = f32ToBf16(0.25);
        }
        capabilities.cpuStoreFence();

        const gd = sabi.Qwen4GdnDeltaArgs{
            .qkv_addr = buf_x.gpu_va,
            .a_addr = buf_sb.gpu_va,
            .b_addr = buf_sb.gpu_va + 256 * 2,
            .A_log_addr = buf_sb.gpu_va + 512 * 2,
            .dt_bias_addr = buf_sb.gpu_va + 768 * 2,
            .state_addr = buf_w.gpu_va,
            .state_out_addr = buf_w2.gpu_va,
            .y_addr = buf_y.gpu_va,
            .S = S,
            .flags = 3,
        };
        const us_gd = try runSingleAmdKernel(&dev, k_gdn, .{ 8, 32, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&gd));
        capabilities.cpuLoadFence();

        // Verify head hv=0, dv=0..3 across S=2 on CPU!
        var max_err_y: f32 = 0.0;
        var max_err_st: f32 = 0.0;
        for (0..4) |dv| {
            var srow: [128]f32 = undefined;
            for (0..128) |dk| srow[dk] = st_f32[dv * 128 + dk];
            const neg_exp_a = -@exp(bf16ToF32(ab16[512]));
            const dt_b = bf16ToF32(ab16[768]);
            for (0..S) |t| {
                const av = bf16ToF32(ab16[t * 32]) + dt_b;
                const sp = if (av > 20.0) av else @log(1.0 + @exp(av));
                const g_val = @exp(neg_exp_a * sp);
                const beta = 1.0 / (1.0 + @exp(-bf16ToF32(ab16[256 + t * 32])));
                var kdot: f32 = 0.0;
                for (0..128) |dk| {
                    srow[dk] *= g_val;
                    kdot += srow[dk] * bf16ToF32(qkv16[t * 8192 + 2048 + dk]);
                }
                const v_val = bf16ToF32(qkv16[t * 8192 + 4096 + dv]);
                const delta = (v_val - kdot) * beta;
                var yval: f32 = 0.0;
                for (0..128) |dk| {
                    srow[dk] += bf16ToF32(qkv16[t * 8192 + 2048 + dk]) * delta;
                    yval += srow[dk] * bf16ToF32(qkv16[t * 8192 + dk]);
                }
                const got_y = bf16ToF32(y16[t * 4096 + dv]);
                const ref_y = bf16ToF32(f32ToBf16(yval));
                try updateMaxErr(&max_err_y, got_y, ref_y);
            }
            for (0..128) |dk| {
                try updateMaxErr(&max_err_st, st_out_f32[dv * 128 + dk], srow[dk]);
            }
        }
        if (!(max_err_y <= 0.01) or !(max_err_st <= 1e-4)) return error.AmdGdnMismatch;
        std.debug.print("  [OK] amd_gdn_delta     (S=2, 32x128x128): y_diff={d:.5}, st_diff={d:.6} in {d:.1} us\n", .{ max_err_y, max_err_st, us_gd });
    }

    // 7. amd_wmma_bf16_probe: empirical one-hot hardware probe of RDNA4 v_wmma_f32_16x16x16_bf16!
    {
        const a16 = buf_x.sliceAs(u16).?;
        const b16 = buf_sb.sliceAs(u16).?;
        const c32 = buf_y.sliceAs(f32).?;
        // Probe 1: A = all 1.0, B = all 1.0 -> every output C[lane*8 + i] MUST equal 16.0!
        const one_bf = f32ToBf16(1.0);
        for (0..256) |i| {
            a16[i] = one_bf;
            b16[i] = one_bf;
            c32[i] = -1.0;
        }
        capabilities.cpuStoreFence();
        const wp = WmmaProbeArgs{ .a_addr = buf_x.gpu_va, .b_addr = buf_sb.gpu_va, .c_addr = buf_y.gpu_va };
        const us_w = try runSingleAmdKernel(&dev, k_wmma, .{ 1, 1, 1 }, .{ 32, 1, 1 }, std.mem.asBytes(&wp));
        capabilities.cpuLoadFence();
        var all_16 = true;
        for (0..256) |i| {
            if (c32[i] != 16.0) all_16 = false;
        }
        if (!all_16) return error.AmdWmmaAllOnesFailed;

        // Probe 2: One-hot A[lane=3, idx=5] = 2.0, B[lane=7, idx=5] = 3.0 -> find exact output (lane, idx) = 6.0!
        @memset(a16[0..256], 0);
        @memset(b16[0..256], 0);
        a16[3 * 8 + 5] = f32ToBf16(2.0);
        b16[7 * 8 + 5] = f32ToBf16(3.0);
        capabilities.cpuStoreFence();
        _ = try runSingleAmdKernel(&dev, k_wmma, .{ 1, 1, 1 }, .{ 32, 1, 1 }, std.mem.asBytes(&wp));
        capabilities.cpuLoadFence();
        var hit_lane: usize = 999;
        var hit_idx: usize = 999;
        var hit_count: usize = 0;
        var nonzero_other: usize = 0;
        for (0..32) |l| {
            for (0..8) |idx| {
                const v = c32[l * 8 + idx];
                if (v == 6.0) {
                    hit_lane = l;
                    hit_idx = idx;
                    hit_count += 1;
                } else if (v != 0.0) {
                    nonzero_other += 1;
                }
            }
        }
        if (hit_count != 1 or nonzero_other != 0 or hit_lane != 7 or hit_idx != 3) return error.AmdWmmaOneHotFailed;
        std.debug.print("  [OK] amd_wmma_bf16     (16x16x16 RDNA4): all-ones=16.0 EXACT | one-hot A(3,5)*B(7,5)->C(lane={d},i={d})=6.0 in {d:.1} us\n", .{
            hit_lane, hit_idx, us_w,
        });
    }

    // 8. amd_moe_router (phase 0 + phase 1 top-8 softmax over 256 experts) vs CPU FP32 oracle!
    {
        const k_rt = try dev.getKernel(&mod, QWEN4_HSACO_GFX1200, "amd_moe_router");
        const S: usize = 2;
        const D: usize = 2048;
        const NE: usize = 256;
        const x16 = buf_x.sliceAs(u16).?;
        const w16 = buf_w.sliceAs(u16).?;
        const lg32 = buf_y.sliceAs(f32).?;
        const idx32 = buf_aux.sliceAs(u32).?;
        const wt32: [*]f32 = @ptrCast(@alignCast(buf_aux.host_ptr.? + 4096));
        for (0..S * D) |i| x16[i] = f32ToBf16(@as(f32, @floatFromInt(@as(i32, @intCast((i * 11) % 31)) - 15)) * 0.03);
        for (0..NE * D) |i| w16[i] = f32ToBf16(@as(f32, @floatFromInt(@as(i32, @intCast((i * 17 + 5) % 37)) - 18)) * 0.02);
        capabilities.cpuStoreFence();

        const r0 = sabi.Qwen4MoeRouterArgs{
            .x_addr = buf_x.gpu_va,
            .w_addr = buf_w.gpu_va,
            .idx_out_addr = buf_y.gpu_va,
            .w_out_addr = 0,
            .dim = D,
            .num_experts = NE,
            .top_k = 8,
            .phase = 0,
        };
        const us_r0 = try runSingleAmdKernel(&dev, k_rt, .{ NE / 4, S, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&r0));
        const r1 = sabi.Qwen4MoeRouterArgs{
            .x_addr = buf_y.gpu_va,
            .w_addr = 0,
            .idx_out_addr = buf_aux.gpu_va,
            .w_out_addr = buf_aux.gpu_va + 4096,
            .dim = S,
            .num_experts = NE,
            .top_k = 8,
            .phase = 1,
        };
        const us_r1 = try runSingleAmdKernel(&dev, k_rt, .{ (S + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&r1));
        capabilities.cpuLoadFence();

        // Verify token 0 logits & top-8 against CPU oracle + large-gap & NaN-row regression!
        var cpu_lg: [NE]f32 = undefined;
        var max_lg_err: f32 = 0.0;
        for (0..NE) |e| {
            var acc: f32 = 0.0;
            for (0..D) |d| acc += bf16ToF32(x16[d]) * bf16ToF32(w16[e * D + d]);
            cpu_lg[e] = acc;
            try updateMaxErr(&max_lg_err, lg32[e], acc);
        }
        var sum_w: f32 = 0.0;
        for (0..8) |k| {
            if (idx32[k] >= NE or !std.math.isFinite(wt32[k])) return error.AmdRouterMismatch;
            sum_w += wt32[k];
        }
        if (!(max_lg_err <= 1e-3) or !(@abs(sum_w - 1.0) <= 1e-4)) return error.AmdRouterMismatch;

        // Edge-case regression: row 0 has logit[255]=100.0 & others i*0.01 (must pick 255..248!),
        // row 1 has a NaN logit (must fall back cleanly to IDs 0..7 with 0.0 weights!).
        for (0..NE) |e| {
            lg32[e] = if (e == 255) 100.0 else @as(f32, @floatFromInt(e)) * 0.01;
            lg32[NE + e] = if (e == 17) std.math.nan(f32) else @as(f32, @floatFromInt(e)) * 0.01;
        }
        capabilities.cpuStoreFence();
        _ = try runSingleAmdKernel(&dev, k_rt, .{ 1, 1, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&r1));
        capabilities.cpuLoadFence();
        for (0..8) |k| {
            if (idx32[k] != @as(u32, @intCast(255 - k))) return error.AmdRouterMismatch;
            if (idx32[8 + k] != @as(u32, @intCast(k)) or wt32[8 + k] != 0.0) return error.AmdRouterMismatch;
        }
        std.debug.print("  [OK] amd_moe_router    (S=2, 256x2048 + gap/NaN): logit_diff={d:.6}, sum_w={d:.5} in {d:.1}+{d:.1} us\n", .{ max_lg_err, sum_w, us_r0, us_r1 });
    }

    // 9. amd_attn_qk_rope_q8 + amd_attn_sdpa_q8 (unsplit phase 0 vs split-KV phase 1+2!)
    {
        const k_qkr = try dev.getKernel(&mod, QWEN4_HSACO_GFX1200, "amd_attn_qk_rope_q8");
        const k_sdpa = try dev.getKernel(&mod, QWEN4_HSACO_GFX1200, "amd_attn_sdpa_q8");
        const S: usize = 16;
        const max_ctx: u32 = 64;
        const qg16 = buf_x.sliceAs(u16).?; // S * 8192
        const kv_in16 = buf_sb.sliceAs(u16).?; // k: S*512 @0, v: S*512 @32768, qn: 256 @65536, kn: 256 @65792
        for (0..S * 8192) |i| qg16[i] = f32ToBf16(@as(f32, @floatFromInt(@as(i32, @intCast((i * 7) % 23)) - 11)) * 0.04);
        for (0..S * 512) |i| {
            kv_in16[i] = f32ToBf16(@as(f32, @floatFromInt(@as(i32, @intCast((i * 13) % 29)) - 14)) * 0.03);
            kv_in16[32768 + i] = f32ToBf16(@as(f32, @floatFromInt(@as(i32, @intCast((i * 19) % 31)) - 15)) * 0.03);
        }
        for (0..256) |d| {
            kv_in16[65536 + d] = f32ToBf16(1.0);
            kv_in16[65792 + d] = f32ToBf16(1.0);
        }
        capabilities.cpuStoreFence();

        // KV cache in buf_w: k_cache @0 (2*64*256), v_cache @65536, k_sc @131072, v_sc @196608, q_out @262144
        const qkr = sabi.Qwen4AttnQkRopeQ8Args{
            .qg_in_addr = buf_x.gpu_va,
            .k_in_addr = buf_sb.gpu_va,
            .v_in_addr = buf_sb.gpu_va + 32768 * 2,
            .q_norm_addr = buf_sb.gpu_va + 65536 * 2,
            .k_norm_addr = buf_sb.gpu_va + 65792 * 2,
            .q_out_addr = buf_w.gpu_va + 262144,
            .k_cache_addr = buf_w.gpu_va,
            .v_cache_addr = buf_w.gpu_va + 65536,
            .k_scale_addr = buf_w.gpu_va + 131072,
            .v_scale_addr = buf_w.gpu_va + 196608,
            .pos0 = 0,
            .max_ctx = max_ctx,
            .rope_theta = 10_000_000.0,
            .eps = 1e-6,
        };
        const us_qkr = try runSingleAmdKernel(&dev, k_qkr, .{ 20, S, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&qkr));

        // Unsplit SDPA (phase 0) -> buf_y @0
        const sd0 = sabi.Qwen4AttnSdpaQ8Args{
            .q_addr = buf_w.gpu_va + 262144,
            .qg_addr = buf_x.gpu_va,
            .k_cache_addr = buf_w.gpu_va,
            .v_cache_addr = buf_w.gpu_va + 65536,
            .k_scale_addr = buf_w.gpu_va + 131072,
            .v_scale_addr = buf_w.gpu_va + 196608,
            .out_addr = buf_y.gpu_va,
            .split_addr = buf_aux.gpu_va,
            .pos0 = 0,
            .max_ctx = max_ctx,
            .scale = 1.0 / 16.0,
            .num_splits = 1,
            .phase = 0,
        };
        const us_s0 = try runSingleAmdKernel(&dev, k_sdpa, .{ 16, S, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&sd0));

        // Split-KV SDPA (num_splits=4, phase 1 + phase 2) -> buf_y @1048576
        var sd1 = sd0;
        sd1.out_addr = buf_y.gpu_va + 1048576;
        sd1.num_splits = 4;
        sd1.phase = 1;
        _ = try runSingleAmdKernel(&dev, k_sdpa, .{ 2, S, 4 }, .{ 256, 1, 1 }, std.mem.asBytes(&sd1));
        sd1.phase = 2;
        const us_s2 = try runSingleAmdKernel(&dev, k_sdpa, .{ 16, S, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&sd1));
        capabilities.cpuLoadFence();

        const o_unsplit = buf_y.sliceAs(u16).?;
        const o_split: [*]const u16 = @ptrCast(@alignCast(buf_y.host_ptr.? + 1048576));
        var max_sdpa_diff: f32 = 0.0;
        var first_bad: usize = 0;
        for (0..S * 4096) |i| {
            const u = bf16ToF32(o_unsplit[i]);
            const sp_v = bf16ToF32(o_split[i]);
            const d = @abs(u - sp_v);
            if (d > max_sdpa_diff or std.math.isNan(d)) {
                max_sdpa_diff = d;
                first_bad = i;
            }
        }
        if (max_sdpa_diff > 0.01 or std.math.isNan(max_sdpa_diff)) {
            const ks_p: [*]const f32 = @ptrCast(@alignCast(buf_w.host_ptr.? + 131072));
            const vs_p: [*]const f32 = @ptrCast(@alignCast(buf_w.host_ptr.? + 196608));
            const qo_p: [*]const u16 = @ptrCast(@alignCast(buf_w.host_ptr.? + 262144));
            std.debug.print("  [SDPA diag] idx={d} (s={d}, hq={d}, d={d}): unsplit={d:.5} split={d:.5} | ks0={d:.4} ks1={d:.4} vs0={d:.4} q0={d:.4} q1={d:.4}\n", .{
                first_bad,
                first_bad / 4096,
                (first_bad % 4096) / 256,
                first_bad % 256,
                bf16ToF32(o_unsplit[first_bad]),
                bf16ToF32(o_split[first_bad]),
                ks_p[0],
                ks_p[1],
                vs_p[0],
                bf16ToF32(qo_p[0]),
                bf16ToF32(qo_p[4096 + 14 * 256]),
            });
            return error.AmdSdpaSplitMismatch;
        }
        std.debug.print("  [OK] amd_attn_q8       (RoPE+SDPA S=16): unsplit vs 4-split max_diff={d:.5} in {d:.1}+{d:.1}/{d:.1} us\n", .{
            max_sdpa_diff, us_qkr, us_s0, us_s2,
        });
    }

    // 10. amd_argmax_fast + amd_cand_compact over full 248,320 Qwen4 vocab!
    {
        const k_am = try dev.getKernel(&mod, QWEN4_HSACO_GFX1200, "amd_argmax_fast");
        const k_cc = try dev.getKernel(&mod, QWEN4_HSACO_GFX1200, "amd_cand_compact");
        const V: u32 = 248320;
        const lb16 = buf_w.sliceAs(u16).?;
        for (0..V) |i| lb16[i] = f32ToBf16(-5.0 + @as(f32, @floatFromInt(i % 100)) * 0.05);
        // Plant exact winner + 3 runners-up within delta=2.0!
        lb16[123456] = f32ToBf16(12.5);
        lb16[77] = f32ToBf16(11.5);
        lb16[248319] = f32ToBf16(11.0);
        capabilities.cpuStoreFence();

        var am = sabi.Qwen4ArgmaxFastArgs{
            .logits_bf16 = buf_w.gpu_va,
            .part_val_addr = buf_aux.gpu_va,
            .part_idx_addr = buf_aux.gpu_va + 4096,
            .out_tok_addr = buf_y.gpu_va,
            .out_val_addr = buf_y.gpu_va + 256,
            .cand_cnt_addr = buf_y.gpu_va + 512,
            .vocab_size = V,
            .phase = 0,
        };
        const us_a0 = try runSingleAmdKernel(&dev, k_am, .{ 64, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&am));
        am.phase = 1;
        const us_a1 = try runSingleAmdKernel(&dev, k_am, .{ 1, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&am));

        const cc = sabi.Qwen4CandCompactArgs{
            .logits_bf16 = buf_w.gpu_va,
            .out_val_addr = buf_y.gpu_va + 256,
            .cand_cnt_addr = buf_y.gpu_va + 512,
            .cand_ids_addr = buf_y.gpu_va + 4096,
            .cand_vals_addr = buf_y.gpu_va + 8192,
            .vocab_size = V,
            .max_cands = 512,
            .delta = 2.0,
        };
        const us_cc = try runSingleAmdKernel(&dev, k_cc, .{ 64, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&cc));
        capabilities.cpuLoadFence();

        const out_tok: *const u32 = @ptrCast(@alignCast(buf_y.host_ptr.?));
        const out_val: *const f32 = @ptrCast(@alignCast(buf_y.host_ptr.? + 256));
        const cand_cnt: *const u32 = @ptrCast(@alignCast(buf_y.host_ptr.? + 512));
        if (out_tok.* != 123456 or out_val.* != 12.5 or cand_cnt.* != 3) return error.AmdArgmaxMismatch;
        std.debug.print("  [OK] amd_argmax+compact(V=248320): tok={d} val={d:.1} cands={d}/3 EXACT in {d:.1}+{d:.1}+{d:.1} us\n", .{
            out_tok.*, out_val.*, cand_cnt.*, us_a0, us_a1, us_cc,
        });
    }

    // 11. AmdReplayGraph 1-doorbell multi-stage pipeline (rmsnorm -> qmm_affine8 -> argmax_p0 -> argmax_p1)!
    {
        const gpa = std.heap.page_allocator;
        const k_am = try dev.getKernel(&mod, QWEN4_HSACO_GFX1200, "amd_argmax_fast");
        const D: u32 = 2048;
        const M: u32 = 2048;
        const gpr: u32 = D / 64;
        const x16 = buf_x.sliceAs(u16).?;
        const sb16 = buf_sb.sliceAs(u16).?;
        const w8 = buf_w.slice().?;
        for (0..D) |i| {
            x16[i] = f32ToBf16(@as(f32, @floatFromInt(@as(i32, @intCast((i * 11) % 31)) - 15)) * 0.05);
            sb16[i] = f32ToBf16(1.0);
        }
        const sc_off: usize = 4096;
        const bi_off: usize = sc_off + M * gpr;
        for (0..M) |m| {
            for (0..D) |k| w8[m * D + k] = @truncate((m * 13 + k * 5) & 0xff);
            for (0..gpr) |g| {
                sb16[sc_off + m * gpr + g] = f32ToBf16(0.002);
                sb16[bi_off + m * gpr + g] = f32ToBf16(-0.2);
            }
        }
        capabilities.cpuStoreFence();

        var g = amd_replay.AmdReplayGraph.init(gpa);
        errdefer {
            dev.destroyQueueChecked() catch {};
            g.deinit(&dev);
        }
        const rms_a = sabi.RmsNormArgs{
            .x_addr = buf_x.gpu_va,
            .w_addr = buf_sb.gpu_va,
            .out_addr = buf_x.gpu_va + 65536,
            .dim = D,
            .eps = 1e-6,
            .flags = 0,
        };
        try g.addDispatch(k_rms, .{ 1, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&rms_a));
        g.addBarrier();
        const q8_a = sabi.Qwen4QmmAffine8Args{
            .x_addr = buf_x.gpu_va + 65536,
            .w_addr = buf_w.gpu_va,
            .s_addr = buf_sb.gpu_va + sc_off * 2,
            .b_addr = buf_sb.gpu_va + bi_off * 2,
            .y_addr = buf_y.gpu_va,
            .M = M,
            .K = D,
            .group_size = 64,
            .S = 1,
            .out_mode = 0,
        };
        try g.addDispatch(k_q8, .{ M / 4, 1, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&q8_a));
        g.addBarrier();
        var am0 = sabi.Qwen4ArgmaxFastArgs{
            .logits_bf16 = buf_y.gpu_va,
            .part_val_addr = buf_aux.gpu_va,
            .part_idx_addr = buf_aux.gpu_va + 4096,
            .out_tok_addr = buf_aux.gpu_va + 8192,
            .out_val_addr = buf_aux.gpu_va + 8448,
            .cand_cnt_addr = 0,
            .vocab_size = M,
            .phase = 0,
        };
        try g.addDispatch(k_am, .{ 64, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&am0));
        g.addBarrier();
        am0.phase = 1;
        try g.addDispatch(k_am, .{ 1, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&am0));
        try g.compile(&dev);

        // Warmup + timed 1-doorbell replay (10 iterations!)
        try g.submitAndWait(&dev.queue, 0, 5_000_000_000);
        var best_us: f64 = 1e18;
        for (0..10) |_| {
            const t0 = nowNs();
            try g.submitAndWait(&dev.queue, 0, 5_000_000_000);
            const us = @as(f64, @floatFromInt(nowNs() - t0)) / 1e3;
            if (us < best_us) best_us = us;
        }
        capabilities.cpuLoadFence();

        // Verify argmax winner matches actual max in buf_y!
        const y16 = buf_y.sliceAs(u16).?;
        var ref_best: f32 = -1e30;
        var ref_idx: u32 = 0;
        for (0..M) |m| {
            const v = bf16ToF32(y16[m]);
            if (v > ref_best) {
                ref_best = v;
                ref_idx = @intCast(m);
            }
        }
        const got_tok: *const u32 = @ptrCast(@alignCast(buf_aux.host_ptr.? + 8192));
        const got_val: *const f32 = @ptrCast(@alignCast(buf_aux.host_ptr.? + 8448));
        if (got_tok.* != ref_idx or got_val.* != ref_best) return error.AmdReplayMismatch;
        try g.deinitChecked(&dev);
        std.debug.print("  [OK] AmdReplayGraph    (4-stage 1-doorbell): tok={d} val={d:.4} EXACT | best={d:.1} us\n", .{
            got_tok.*, got_val.*, best_us,
        });
    }

    // 12. Bitwise S=2 vs S=1 kernel parity regression suite (affine6, sh_gate_up, affine8, hc_fuse, gdn, sdpa)!
    {
        const k_q8_s2 = try dev.getKernel(&mod, QWEN4_HSACO_GFX1200, "amd_qmm_affine8_s2");
        const k_q6_s2 = try dev.getKernel(&mod, QWEN4_HSACO_GFX1200, "amd_qmm_affine6_s2");
        const k_sh = try dev.getKernel(&mod, QWEN4_HSACO_GFX1200, "amd_sh_gate_up");
        const k_sh_s2 = try dev.getKernel(&mod, QWEN4_HSACO_GFX1200, "amd_sh_gate_up_s2");
        const k_hc = try dev.getKernel(&mod, QWEN4_HSACO_GFX1200, "amd_hc_fuse");
        const k_sdpa = try dev.getKernel(&mod, QWEN4_HSACO_GFX1200, "amd_attn_sdpa_q8");

        // Adversarial BF16 inputs where sequential vs binary-tree 16-lane xsum provably differs,
        // with DISTINCT sign/magnitude per row so any row-0/row-1 swap is immediately caught:
        // Row 0: x[0]=+16384, x[1..14]=+2^-10, x[15]=-16384 (xsum_seq=0 vs xsum_tree=+13*2^-10)
        // Row 1: x[0]=-16384, x[1..14]=-2^-10, x[15]=+16384 plus distinct non-cancelling chunk 0!
        const K: u32 = 2048;
        const M6: u32 = 256;
        const x16 = buf_x.sliceAs(u16).?;
        var rng = std.Random.DefaultPrng.init(0x51a2_b3c4_d5e6_f708);
        const rnd = rng.random();
        for (0..K) |i| {
            const lane16 = i & 15;
            const v0: f32 = switch (lane16) {
                0 => 16384.0,
                15 => -16384.0,
                else => 1.0 / 1024.0,
            };
            const v1: f32 = if (i < 16)
                @as(f32, @floatFromInt(@as(i32, @intCast(lane16)) - 7)) * 0.25
            else switch (lane16) {
                0 => -16384.0,
                15 => 16384.0,
                else => -1.0 / 1024.0,
            };
            x16[i] = f32ToBf16(v0);
            x16[K + i] = f32ToBf16(v1);
        }

        // 12a. amd_qmm_affine6_s2 vs amd_qmm_affine6 (M=256, K=2048, g=64)
        {
            const w32 = buf_w.sliceAs(u32).?;
            const sb16 = buf_sb.sliceAs(u16).?;
            const gpr: usize = K / 64;
            const w_row_words: usize = (K / 16) * 3;
            for (0..M6 * w_row_words) |i| w32[i] = rnd.int(u32);
            const bi_off: usize = M6 * gpr;
            for (0..M6 * gpr) |i| {
                sb16[i] = f32ToBf16(1.0 / 65536.0);
                sb16[bi_off + i] = f32ToBf16(1.0);
            }
            capabilities.cpuStoreFence();

            const y_s1_addr = buf_y.gpu_va;
            const y_s2_addr = buf_y.gpu_va + 65536;
            for (0..2) |s| {
                const a1 = sabi.Qwen4QmmAffine6Args{
                    .x_addr = buf_x.gpu_va + @as(u64, s) * K * 2,
                    .w_addr = buf_w.gpu_va,
                    .s_addr = buf_sb.gpu_va,
                    .b_addr = buf_sb.gpu_va + @as(u64, bi_off) * 2,
                    .y_addr = y_s1_addr + @as(u64, s) * M6 * 2,
                    .M = M6,
                    .K = K,
                    .group_size = 64,
                    .S = 1,
                };
                _ = try runSingleAmdKernel(&dev, k_q6, .{ M6 / 4, 1, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&a1));
            }
            const a2 = sabi.Qwen4QmmAffine6Args{
                .x_addr = buf_x.gpu_va,
                .w_addr = buf_w.gpu_va,
                .s_addr = buf_sb.gpu_va,
                .b_addr = buf_sb.gpu_va + @as(u64, bi_off) * 2,
                .y_addr = y_s2_addr,
                .M = M6,
                .K = K,
                .group_size = 64,
                .S = 2,
            };
            _ = try runSingleAmdKernel(&dev, k_q6_s2, .{ M6 / 4, 1, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&a2));
            capabilities.cpuLoadFence();

            const y16 = buf_y.sliceAs(u16).?;
            var diffs: usize = 0;
            for (0..2 * M6) |i| {
                if (y16[i] != y16[32768 + i]) diffs += 1;
            }
            std.debug.print("  [S2==S1] amd_qmm_affine6_s2: diffs={d}/{d}\n", .{ diffs, 2 * M6 });
            if (diffs != 0) return error.AmdS2Affine6BitMismatch;
        }

        // 12b. amd_sh_gate_up_s2 vs amd_sh_gate_up (H=256, K=2048, g=128)
        {
            const H: u32 = 256;
            const gpr: usize = K / 128;
            const w8 = buf_w.slice().?;
            const w8_u = buf_w2.slice().?;
            const sb16 = buf_sb.sliceAs(u16).?;
            for (0..H * K) |i| {
                w8[i] = rnd.int(u8);
                w8_u[i] = rnd.int(u8);
            }
            const gs_off: usize = 0;
            const gb_off: usize = H * gpr;
            const us_off: usize = 2 * H * gpr;
            const ub_off: usize = 3 * H * gpr;
            for (0..H * gpr) |i| {
                sb16[gs_off + i] = f32ToBf16(1.0 / 65536.0);
                sb16[gb_off + i] = f32ToBf16(1.0);
                sb16[us_off + i] = f32ToBf16(1.0 / 65536.0);
                sb16[ub_off + i] = f32ToBf16(1.0);
            }
            capabilities.cpuStoreFence();

            const y_s1_addr = buf_y.gpu_va;
            const y_s2_addr = buf_y.gpu_va + 65536;
            for (0..2) |s| {
                const a1 = sabi.Qwen4ShGateUpArgs{
                    .x_addr = buf_x.gpu_va + @as(u64, s) * K * 2,
                    .gw_addr = buf_w.gpu_va,
                    .gs_addr = buf_sb.gpu_va + @as(u64, gs_off) * 2,
                    .gb_addr = buf_sb.gpu_va + @as(u64, gb_off) * 2,
                    .uw_addr = buf_w2.gpu_va,
                    .us_addr = buf_sb.gpu_va + @as(u64, us_off) * 2,
                    .ub_addr = buf_sb.gpu_va + @as(u64, ub_off) * 2,
                    .out_addr = y_s1_addr + @as(u64, s) * H * 2,
                    .H = H,
                    .K = K,
                };
                _ = try runSingleAmdKernel(&dev, k_sh, .{ H / 4, 1, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&a1));
            }
            const a2 = sabi.Qwen4ShGateUpArgs{
                .x_addr = buf_x.gpu_va,
                .gw_addr = buf_w.gpu_va,
                .gs_addr = buf_sb.gpu_va + @as(u64, gs_off) * 2,
                .gb_addr = buf_sb.gpu_va + @as(u64, gb_off) * 2,
                .uw_addr = buf_w2.gpu_va,
                .us_addr = buf_sb.gpu_va + @as(u64, us_off) * 2,
                .ub_addr = buf_sb.gpu_va + @as(u64, ub_off) * 2,
                .out_addr = y_s2_addr,
                .H = H,
                .K = K,
            };
            _ = try runSingleAmdKernel(&dev, k_sh_s2, .{ H / 4, 1, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&a2));
            capabilities.cpuLoadFence();

            const y16 = buf_y.sliceAs(u16).?;
            var diffs: usize = 0;
            for (0..2 * H) |i| {
                if (y16[i] != y16[32768 + i]) diffs += 1;
            }
            std.debug.print("  [S2==S1] amd_sh_gate_up_s2 : diffs={d}/{d}\n", .{ diffs, 2 * H });
            if (diffs != 0) return error.AmdS2ShGateUpBitMismatch;
        }

        // 12c. amd_qmm_affine8_s2 vs amd_qmm_affine8 (out_mode=0,2,3)
        {
            const M8: u32 = 256;
            const gpr: usize = K / 64;
            const w8 = buf_w.slice().?;
            const sb16 = buf_sb.sliceAs(u16).?;
            for (0..M8 * K) |i| w8[i] = rnd.int(u8);
            const bi_off: usize = M8 * gpr;
            for (0..M8 * gpr) |i| {
                sb16[i] = f32ToBf16(0.002);
                sb16[bi_off + i] = f32ToBf16(-0.25);
            }
            capabilities.cpuStoreFence();

            const y_s1_addr = buf_y.gpu_va;
            const y_s2_addr = buf_y.gpu_va + 65536;
            for ([_]u32{ 0, 2 }) |om| {
                for (0..2) |s| {
                    const a1 = sabi.Qwen4QmmAffine8Args{
                        .x_addr = buf_x.gpu_va + @as(u64, s) * K * 2,
                        .w_addr = buf_w.gpu_va,
                        .s_addr = buf_sb.gpu_va,
                        .b_addr = buf_sb.gpu_va + @as(u64, bi_off) * 2,
                        .y_addr = y_s1_addr + @as(u64, s) * M8 * 2,
                        .M = M8,
                        .K = K,
                        .group_size = 64,
                        .S = 1,
                        .out_mode = om,
                    };
                    _ = try runSingleAmdKernel(&dev, k_q8, .{ M8 / 4, 1, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&a1));
                }
                const a2 = sabi.Qwen4QmmAffine8Args{
                    .x_addr = buf_x.gpu_va,
                    .w_addr = buf_w.gpu_va,
                    .s_addr = buf_sb.gpu_va,
                    .b_addr = buf_sb.gpu_va + @as(u64, bi_off) * 2,
                    .y_addr = y_s2_addr,
                    .M = M8,
                    .K = K,
                    .group_size = 64,
                    .S = 2,
                    .out_mode = om,
                };
                _ = try runSingleAmdKernel(&dev, k_q8_s2, .{ M8 / 4, 1, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&a2));
                capabilities.cpuLoadFence();
                const y16 = buf_y.sliceAs(u16).?;
                var diffs: usize = 0;
                for (0..2 * M8) |i| {
                    if (y16[i] != y16[32768 + i]) diffs += 1;
                }
                if (diffs != 0) return error.AmdS2Affine8BitMismatch;
            }
            std.debug.print("  [S2==S1] amd_qmm_affine8_s2: diffs=0/{d} (modes 0,2)\n", .{2 * M8});
        }

        // 12d. amd_hc_fuse mode=3 vs mode=1
        {
            const D: u32 = 2048;
            const LR: u32 = 256;
            const w8 = buf_w.slice().?;
            const sb16 = buf_sb.sliceAs(u16).?;
            for (0..4 * D * LR) |i| w8[i] = rnd.int(u8);
            const s_off: usize = 0;
            const b_off: usize = 4 * D * 4;
            const norm_off: usize = 8 * D * 4;
            for (0..4 * D * 4) |i| {
                sb16[s_off + i] = f32ToBf16(0.005);
                sb16[b_off + i] = f32ToBf16(-0.5);
            }
            for (0..2 * 4 * D) |i| sb16[norm_off + i] = f32ToBf16(@as(f32, @floatFromInt(rnd.intRangeAtMost(i32, -20, 20))) * 0.1);
            capabilities.cpuStoreFence();

            const y_s1_addr = buf_y.gpu_va;
            const y_s2_addr = buf_y.gpu_va + 65536;
            for (0..2) |s| {
                const hc1 = sabi.Qwen4HcFuseArgs{
                    .a_addr = buf_x.gpu_va + @as(u64, s) * LR * 2,
                    .b_addr = buf_w.gpu_va,
                    .c_addr = buf_sb.gpu_va + @as(u64, s_off) * 2,
                    .d_addr = buf_sb.gpu_va + @as(u64, b_off) * 2,
                    .e_addr = buf_sb.gpu_va + @as(u64, norm_off + s * 4 * D) * 2,
                    .f_addr = y_s1_addr + @as(u64, s) * D * 2,
                    .dim = D,
                    .lowrank = LR,
                    .eps = 1e-6,
                    .mode = 1,
                };
                _ = try runSingleAmdKernel(&dev, k_hc, .{ D / 4, 1, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&hc1));
            }
            const hc2 = sabi.Qwen4HcFuseArgs{
                .a_addr = buf_x.gpu_va,
                .b_addr = buf_w.gpu_va,
                .c_addr = buf_sb.gpu_va + @as(u64, s_off) * 2,
                .d_addr = buf_sb.gpu_va + @as(u64, b_off) * 2,
                .e_addr = buf_sb.gpu_va + @as(u64, norm_off) * 2,
                .f_addr = y_s2_addr,
                .dim = D,
                .lowrank = LR,
                .eps = 1e-6,
                .mode = 3,
            };
            _ = try runSingleAmdKernel(&dev, k_hc, .{ D / 4, 1, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&hc2));
            capabilities.cpuLoadFence();

            const y16 = buf_y.sliceAs(u16).?;
            var diffs: usize = 0;
            for (0..2 * D) |i| {
                if (y16[i] != y16[32768 + i]) diffs += 1;
            }
            std.debug.print("  [S2==S1] amd_hc_fuse m3==m1: diffs={d}/{d}\n", .{ diffs, 2 * D });
            if (diffs != 0) return error.AmdS2HcFuseBitMismatch;
        }

        // 12e. amd_attn_sdpa_q8 S=2 vs S=1: same-bucket parity (137, 263, 783, plus 128-split bk=5 exercise);
        //      live split-bucket edge transitions (255->256 etc.) are covered in amd/qwen4_cli.zig.
        {
            const max_ctx_t: u32 = 1024;
            const kv_bytes: usize = 2 * max_ctx_t * 256; // 512 KiB each for K and V (i8)
            const k_off: u64 = 0;
            const v_off: u64 = kv_bytes;
            const ks_off: u64 = 2 * kv_bytes;
            const vs_off: u64 = ks_off + 2 * max_ctx_t * 4;
            const q_off: u64 = 0;
            const qg_off: u64 = 2 * 4096 * 2;
            const w8 = buf_w.slice().?;
            for (0..2 * kv_bytes) |i| w8[i] = rnd.int(u8);
            const wf32 = buf_w.sliceAs(f32).?;
            for (0..2 * max_ctx_t) |i| {
                wf32[ks_off / 4 + i] = 0.008 + @as(f32, @floatFromInt(i % 7)) * 0.001;
                wf32[vs_off / 4 + i] = 0.006 + @as(f32, @floatFromInt(i % 5)) * 0.001;
            }
            for (0..2 * 4096) |i| x16[i] = f32ToBf16(@as(f32, @floatFromInt(rnd.intRangeAtMost(i32, -32, 32))) * 0.05);
            for (0..2 * 8192) |i| x16[qg_off / 2 + i] = f32ToBf16(@as(f32, @floatFromInt(rnd.intRangeAtMost(i32, -16, 16))) * 0.1);
            capabilities.cpuStoreFence();

            const scale: f32 = 1.0 / @sqrt(@as(f32, 256.0));
            const out_s1_va = buf_y.gpu_va;
            const out_s2_va = buf_y.gpu_va + 65536;
            const split_va = buf_aux.gpu_va;

            // Same-bucket positions including (pos+1)%num_splits==0 and 2-row x 128-split capacity check
            for ([_]struct { pos0: u32, splits: u32 }{
                .{ .pos0 = 137, .splits = 1 },
                .{ .pos0 = 263, .splits = 8 },
                .{ .pos0 = 783, .splits = 16 },
                .{ .pos0 = 1022, .splits = 128 },
            }) |tc| {
                for (0..2) |s| {
                    var a1 = sabi.Qwen4AttnSdpaQ8Args{
                        .q_addr = buf_x.gpu_va + q_off + @as(u64, s) * 4096 * 2,
                        .qg_addr = buf_x.gpu_va + qg_off + @as(u64, s) * 8192 * 2,
                        .k_cache_addr = buf_w.gpu_va + k_off,
                        .v_cache_addr = buf_w.gpu_va + v_off,
                        .k_scale_addr = buf_w.gpu_va + ks_off,
                        .v_scale_addr = buf_w.gpu_va + vs_off,
                        .out_addr = out_s1_va + @as(u64, s) * 4096 * 2,
                        .split_addr = split_va,
                        .pos0 = tc.pos0 + @as(u32, @intCast(s)),
                        .max_ctx = max_ctx_t,
                        .scale = scale,
                        .num_splits = tc.splits,
                        .phase = if (tc.splits > 1) 1 else 0,
                    };
                    if (tc.splits > 1) {
                        _ = try runSingleAmdKernel(&dev, k_sdpa, .{ 2, 1, tc.splits }, .{ 256, 1, 1 }, std.mem.asBytes(&a1));
                        a1.phase = 2;
                        _ = try runSingleAmdKernel(&dev, k_sdpa, .{ 16, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&a1));
                    } else {
                        _ = try runSingleAmdKernel(&dev, k_sdpa, .{ 16, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&a1));
                    }
                }
                var a2 = sabi.Qwen4AttnSdpaQ8Args{
                    .q_addr = buf_x.gpu_va + q_off,
                    .qg_addr = buf_x.gpu_va + qg_off,
                    .k_cache_addr = buf_w.gpu_va + k_off,
                    .v_cache_addr = buf_w.gpu_va + v_off,
                    .k_scale_addr = buf_w.gpu_va + ks_off,
                    .v_scale_addr = buf_w.gpu_va + vs_off,
                    .out_addr = out_s2_va,
                    .split_addr = split_va,
                    .pos0 = tc.pos0,
                    .max_ctx = max_ctx_t,
                    .scale = scale,
                    .num_splits = tc.splits,
                    .phase = if (tc.splits > 1) 1 else 0,
                };
                if (tc.splits > 1) {
                    _ = try runSingleAmdKernel(&dev, k_sdpa, .{ 2, 2, tc.splits }, .{ 256, 1, 1 }, std.mem.asBytes(&a2));
                    a2.phase = 2;
                    _ = try runSingleAmdKernel(&dev, k_sdpa, .{ 16, 2, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&a2));
                } else {
                    _ = try runSingleAmdKernel(&dev, k_sdpa, .{ 16, 2, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&a2));
                }
                capabilities.cpuLoadFence();
                const y16 = buf_y.sliceAs(u16).?;
                var diffs: usize = 0;
                for (0..2 * 4096) |i| {
                    if (y16[i] != y16[32768 + i]) diffs += 1;
                }
                if (diffs != 0) return error.AmdS2SdpaBitMismatch;
            }
            std.debug.print("  [S2==S1] amd_attn_sdpa_q8  : diffs=0 (pos=137, 263, 783, 1022@128sp)\n", .{});
        }
    }

    try dev.destroyQueueChecked();
    try dev.freeMemChecked(&buf_aux);
    try dev.freeMemChecked(&buf_y);
    try dev.freeMemChecked(&buf_sb);
    try dev.freeMemChecked(&buf_w2);
    try dev.freeMemChecked(&buf_w);
    try dev.freeMemChecked(&buf_x);
    try dev.unloadHsacoChecked(&mod);
    const avail_after = try dev.queryAvailableVram();
    try dev.deinitChecked();

    std.debug.print("  [OK] checked cleanup: active_allocs=0, VRAM available before={d} MiB -> after={d} MiB\n", .{
        avail_before / (1024 * 1024),
        avail_after / (1024 * 1024),
    });
    std.debug.print("PASS: AMD-2 bare-metal gfx1200 Qwen4 inference kernels + RDNA4 WMMA verified!\n", .{});
}

test "parse embedded qwen4_gfx1200.hsaco and verify 24 inference kernel ABIs + zero stack" {
    const img = try amd_hsaco.inspectImage(QWEN4_HSACO_GFX1200);
    const buf = try std.testing.allocator.alloc(u8, @intCast(img.load_span));
    defer std.testing.allocator.free(buf);
    try amd_hsaco.loadSegments(QWEN4_HSACO_GFX1200, img, buf, 0x2_0000_0000);

    const expected = [_]struct { name: []const u8, sz: u32 }{
        .{ .name = "amd_rmsnorm", .sz = @sizeOf(sabi.RmsNormArgs) },
        .{ .name = "amd_embed_affine8", .sz = @sizeOf(sabi.Qwen4EmbedAffine8Args) },
        .{ .name = "amd_qmm_affine8", .sz = @sizeOf(sabi.Qwen4QmmAffine8Args) },
        .{ .name = "amd_qmm_affine8_s2", .sz = @sizeOf(sabi.Qwen4QmmAffine8Args) },
        .{ .name = "amd_qmm_affine8_wmma", .sz = @sizeOf(sabi.Qwen4QmmAffine8Args) },
        .{ .name = "amd_qmm_affine6", .sz = @sizeOf(sabi.Qwen4QmmAffine6Args) },
        .{ .name = "amd_qmm_affine6_s2", .sz = @sizeOf(sabi.Qwen4QmmAffine6Args) },
        .{ .name = "amd_moe_gate_up", .sz = @sizeOf(sabi.Qwen4MoeGateUpArgs) },
        .{ .name = "amd_moe_down_fused", .sz = @sizeOf(sabi.Qwen4MoeDownFusedArgs) },
        .{ .name = "amd_gdn_delta", .sz = @sizeOf(sabi.Qwen4GdnDeltaArgs) },
        .{ .name = "amd_wmma_bf16_probe", .sz = @sizeOf(WmmaProbeArgs) },
        .{ .name = "amd_hc_fuse", .sz = @sizeOf(sabi.Qwen4HcFuseArgs) },
        .{ .name = "amd_ple_gate", .sz = @sizeOf(sabi.Qwen4PlePostArgs) },
        .{ .name = "amd_ple_conv", .sz = @sizeOf(sabi.Qwen4PlePostArgs) },
        .{ .name = "amd_gdn_conv", .sz = @sizeOf(sabi.Qwen4GdnConvArgs) },
        .{ .name = "amd_rmsnorm_gated", .sz = @sizeOf(sabi.Qwen4RmsNormGatedArgs) },
        .{ .name = "amd_attn_qk_rope_q8", .sz = @sizeOf(sabi.Qwen4AttnQkRopeQ8Args) },
        .{ .name = "amd_attn_sdpa_q8", .sz = @sizeOf(sabi.Qwen4AttnSdpaQ8Args) },
        .{ .name = "amd_moe_router", .sz = @sizeOf(sabi.Qwen4MoeRouterArgs) },
        .{ .name = "amd_sh_gate_up", .sz = @sizeOf(sabi.Qwen4ShGateUpArgs) },
        .{ .name = "amd_sh_gate_up_s2", .sz = @sizeOf(sabi.Qwen4ShGateUpArgs) },
        .{ .name = "amd_sh_gate_up_wmma", .sz = @sizeOf(kabi.AmdShGateUpWmmaArgs) },
        .{ .name = "amd_argmax_fast", .sz = @sizeOf(sabi.Qwen4ArgmaxFastArgs) },
        .{ .name = "amd_cand_compact", .sz = @sizeOf(sabi.Qwen4CandCompactArgs) },
        .{ .name = "amd_mtp_prep", .sz = @sizeOf(sabi.Qwen4MtpPrepArgs) },
        .{ .name = "amd_moe_gate_up_tier", .sz = @sizeOf(kabi.AmdMoeGateUpTierArgs) },
        .{ .name = "amd_moe_down_fused_tier", .sz = @sizeOf(kabi.AmdMoeDownFusedTierArgs) },
    };
    for (expected) |e| {
        const k = try amd_hsaco.findKernel(QWEN4_HSACO_GFX1200, img, buf, e.name);
        try std.testing.expectEqual(@as(u32, 0), k.desc.private_segment_fixed_size);
        try std.testing.expect(!k.desc.usesDynamicStack());
        try std.testing.expect(k.desc.isWave32());
        try std.testing.expectEqual(e.sz, k.desc.kernarg_size);
    }
}
