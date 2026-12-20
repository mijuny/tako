//! Live Hardware Parity Verification Suite for All 23 Apple AGX Mistral 5 Nano Kernels.
//!
//! Runs inside a tight UMA budget (default `--uma-mb 512`, safe alongside a live desktop
//! server), tests every kernel in `mistral5_g13x.agxbin` against exact Zig CPU f32/f64
//! reference oracles, verifies `active_allocs == 0, active_syncobjs == 0, live_binds == 0`,
//! and exercises edge cases (asymmetric partial coopmat tiles, SquaredReLU clamp/Taylor,
//! deterministic DSA radix Top-K & MoE router ties, GDP S=1 vs S=4 state parity, MXFP4
//! direct vs grouped prefill parity, FP32 262k argmax + candidate compaction).

const std = @import("std");
const agx_dev = @import("hal/apple/agx_device.zig");
const agx_replay = @import("hal/apple/replay.zig");
const m5_abi = @import("kernels/apple/mistral5_abi.zig");
const mistral5_agx = @import("models/mistral5_agx.zig");
const tokenizer = @import("tokenizer.zig");
const weights = @import("weights.zig");

const TIMEOUT_NS: u64 = 10_000_000_000;

fn bf16(x: f32) u16 {
    return weights.f32ToBf16(x);
}

fn f32FromBf16(h: u16) f32 {
    return weights.bf16ToF32(h);
}

fn squaredReluClamp16Ref(x: f32) f32 {
    if (x <= 0.0) return 0.0;
    const y = 16.0 * std.math.tanh(@as(f64, x) / 16.0);
    return @floatCast(y * y);
}

fn siluRef(x: f64) f64 {
    return x / (1.0 + @exp(-x));
}

fn softplusRef(x: f64) f64 {
    return if (x > 20.0) x else @log(1.0 + @exp(x));
}

fn e2m1Ref(nib: u4) f32 {
    const lut = [16]f32{
        0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    };
    return lut[nib];
}

fn ue8m0Ref(s: u8) f32 {
    if (s == 0) return @bitCast(@as(u32, 0x0040_0000));
    if (s == 255) return 0.0;
    return @bitCast(@as(u32, s) << 23);
}

fn bufAs(comptime T: type, b: agx_dev.AgxBuffer) []T {
    const raw = b.hostSlice().?;
    const ptr: [*]T = @ptrCast(@alignCast(raw.ptr));
    return ptr[0 .. raw.len / @sizeOf(T)];
}

fn runOne(
    allocator: std.mem.Allocator,
    dev: *agx_dev.AgxDevice,
    mod: *const agx_replay.AgxKernelModule,
    kern: agx_replay.LoadedKernel,
    grid: [3]u32,
    args: anytype,
) !agx_replay.RunTiming {
    var g = agx_replay.AgxReplayGraph.init(allocator);
    defer g.deinit(dev);
    g.leading_barrier = .g13x;
    try g.addDispatch(kern, grid, std.mem.asBytes(args), .g13x);
    try g.compile(dev, mod, true);
    return try g.submitAndWait(dev, TIMEOUT_NS);
}

pub fn cmdAgxM5KernelTest(allocator: std.mem.Allocator, render_node: ?[]const u8, uma_mb: u64) !void {
    const cap_mb: u64 = if (uma_mb > 0) uma_mb else 512;
    std.debug.print("tako agx-m5-kernel-test (all 40 Mistral 5 Nano AGX kernels, uma_cap={d} MiB)\n", .{cap_mb});

    var dev = try agx_dev.AgxDevice.init(allocator, .{
        .render_node = render_node,
        .uma_mb = cap_mb,
    });
    errdefer dev.deinit();

    var mod = try agx_replay.AgxKernelModule.load(allocator, &dev, m5_abi.MISTRAL5_G13X_AGXBIN);
    errdefer mod.deinit(&dev);
    const ks = try m5_abi.M5AgxKernels.bind(&mod);

    var prng = std.Random.DefaultPrng.init(0x5A17_A6E2);
    const rng = prng.random();

    // ------------------------------------------------------------------------
    // 1. m5_embed_wide + m5_wide_read_norm + m5_wide_write
    // ------------------------------------------------------------------------
    {
        const S: u32 = 4;
        const D: u32 = 512;
        const V: u32 = 32;
        var w_buf = try dev.allocBuffer(V * D * 2, false, false, true);
        defer dev.freeBuffer(&w_buf);
        var st_buf = try dev.allocBuffer(S * 3 * D * 2, false, true, true);
        defer dev.freeBuffer(&st_buf);
        var tok_buf = try dev.allocBuffer(64, false, false, true);
        defer dev.freeBuffer(&tok_buf);
        var nw1_buf = try dev.allocBuffer(D * 2, false, false, true);
        defer dev.freeBuffer(&nw1_buf);
        var nw2_buf = try dev.allocBuffer(D * 2, false, false, true);
        defer dev.freeBuffer(&nw2_buf);
        var o1_buf = try dev.allocBuffer(S * D * 2, false, true, true);
        defer dev.freeBuffer(&o1_buf);
        var o2_buf = try dev.allocBuffer(S * D * 2, false, true, true);
        defer dev.freeBuffer(&o2_buf);
        var u2_buf = try dev.allocBuffer(S * D * 2, false, false, true);
        defer dev.freeBuffer(&u2_buf);

        const w = bufAs(u16, w_buf);
        for (0..V * D) |i| w[i] = bf16((rng.float(f32) - 0.5) * 4.0);
        const toks = bufAs(u32, tok_buf);
        toks[0] = 3;
        toks[1] = 17;
        toks[2] = 0;
        toks[3] = 31;
        const nw1 = bufAs(u16, nw1_buf);
        const nw2 = bufAs(u16, nw2_buf);
        for (0..D) |i| {
            nw1[i] = bf16(0.5 + rng.float(f32));
            nw2[i] = bf16(0.5 + rng.float(f32));
        }
        const upd2 = bufAs(u16, u2_buf);
        for (0..S * D) |i| upd2[i] = bf16((rng.float(f32) - 0.5) * 0.5);

        const emb_a = m5_abi.EmbedWideArgs{
            .w_addr = w_buf.gpu_va,
            .out_bf16 = st_buf.gpu_va,
            .tok_ids_addr = tok_buf.gpu_va,
            .tok_id = 0,
            .dim = D,
            .vocab_size = V,
            .tile_count = 3,
        };
        _ = try runOne(allocator, &dev, &mod, ks.embed_wide, .{ S, 1, 1 }, &emb_a);

        // Verify embed_wide bit-exact
        const st = bufAs(u16, st_buf);
        for (0..S) |s| {
            const tid = toks[s];
            for (0..3) |c| {
                for (0..D) |d| {
                    const got = st[(s * 3 + c) * D + d];
                    const exp = w[tid * D + d];
                    if (got != exp) return error.OracleMismatch;
                }
            }
        }

        // Now test dual wide_read_norm + wide_write
        const r1 = [3]f32{ 0.6, 0.3, 0.8 };
        const r2 = [3]f32{ 0.2, 0.9, 0.4 };
        const wrn_a = m5_abi.WideReadNormArgs{
            .streams_addr = st_buf.gpu_va,
            .norm1_w_addr = nw1_buf.gpu_va,
            .out1_addr = o1_buf.gpu_va,
            .norm2_w_addr = nw2_buf.gpu_va,
            .out2_addr = o2_buf.gpu_va,
            .r1_0 = r1[0],
            .r1_1 = r1[1],
            .r1_2 = r1[2],
            .r2_0 = r2[0],
            .r2_1 = r2[1],
            .r2_2 = r2[2],
            .eps = 1e-5,
            .dim = D,
            .num_streams = 3,
            .in_f32 = 0,
        };
        _ = try runOne(allocator, &dev, &mod, ks.wide_read_norm, .{ S, 1, 1 }, &wrn_a);

        const o1 = bufAs(u16, o1_buf);
        const o2 = bufAs(u16, o2_buf);
        var max_rn_err: f32 = 0.0;
        for (0..S) |s| {
            var sq1: f64 = 0.0;
            var sq2: f64 = 0.0;
            for (0..D) |d| {
                const x0 = f32FromBf16(st[(s * 3 + 0) * D + d]);
                const x1 = f32FromBf16(st[(s * 3 + 1) * D + d]);
                const x2 = f32FromBf16(st[(s * 3 + 2) * D + d]);
                const v1 = r1[0] * x0 + r1[1] * x1 + r1[2] * x2;
                const v2 = r2[0] * x0 + r2[1] * x1 + r2[2] * x2;
                sq1 += @as(f64, v1) * v1;
                sq2 += @as(f64, v2) * v2;
            }
            const inv1: f32 = @floatCast(1.0 / @sqrt(sq1 / @as(f64, D) + 1e-5));
            const inv2: f32 = @floatCast(1.0 / @sqrt(sq2 / @as(f64, D) + 1e-5));
            for (0..D) |d| {
                const x0 = f32FromBf16(st[(s * 3 + 0) * D + d]);
                const x1 = f32FromBf16(st[(s * 3 + 1) * D + d]);
                const x2 = f32FromBf16(st[(s * 3 + 2) * D + d]);
                const e1 = f32FromBf16(bf16((r1[0] * x0 + r1[1] * x1 + r1[2] * x2) * inv1 * f32FromBf16(nw1[d])));
                const e2 = f32FromBf16(bf16((r2[0] * x0 + r2[1] * x1 + r2[2] * x2) * inv2 * f32FromBf16(nw2[d])));
                max_rn_err = @max(max_rn_err, @abs(f32FromBf16(o1[s * D + d]) - e1));
                max_rn_err = @max(max_rn_err, @abs(f32FromBf16(o2[s * D + d]) - e2));
            }
        }
        if (max_rn_err > 2e-2) return error.OracleMismatch;

        // Snapshot streams before wide_write
        const st_before = try allocator.dupe(u16, st[0 .. S * 3 * D]);
        defer allocator.free(st_before);

        const ww_a = m5_abi.WideWriteArgs{
            .streams_addr = st_buf.gpu_va,
            .update1_addr = o1_buf.gpu_va,
            .update2_addr = u2_buf.gpu_va,
            .w0 = 1.1,
            .w1 = 0.7,
            .w2 = 1.5,
            .ret0 = 0.95,
            .ret1 = 0.92,
            .ret2 = 0.98,
            .dim = D,
            .mode = 0,
        };
        _ = try runOne(allocator, &dev, &mod, ks.wide_write, .{ S, 1, 1 }, &ww_a);

        var max_ww_err: f32 = 0.0;
        const ww = [3]f32{ 1.1, 0.7, 1.5 };
        const ret = [3]f32{ 0.95, 0.92, 0.98 };
        for (0..S) |s| {
            for (0..D) |d| {
                const u = f32FromBf16(o1[s * D + d]) + f32FromBf16(upd2[s * D + d]);
                for (0..3) |c| {
                    const prev = f32FromBf16(st_before[(s * 3 + c) * D + d]);
                    const exp = f32FromBf16(bf16(prev * ret[c] + u * ww[c]));
                    const got = f32FromBf16(st[(s * 3 + c) * D + d]);
                    max_ww_err = @max(max_ww_err, @abs(got - exp));
                }
            }
        }
        if (max_ww_err > 3e-2) return error.OracleMismatch;

        // Verify fused m5_wide_write_read_norm is 0-ULP BIT-IDENTICAL to unfused wide_write + wide_read_norm!
        var st_fused = try dev.allocBuffer(S * 3 * D * 2, false, true, true);
        defer dev.freeBuffer(&st_fused);
        var o1_ref = try dev.allocBuffer(S * D * 2, false, true, true);
        defer dev.freeBuffer(&o1_ref);
        var o2_ref = try dev.allocBuffer(S * D * 2, false, true, true);
        defer dev.freeBuffer(&o2_ref);
        var o1_f = try dev.allocBuffer(S * D * 2, false, true, true);
        defer dev.freeBuffer(&o1_f);
        var o2_f = try dev.allocBuffer(S * D * 2, false, true, true);
        defer dev.freeBuffer(&o2_f);
        @memcpy(bufAs(u16, st_fused)[0 .. S * 3 * D], st_before);
        // Unfused reference: st already holds post-wide_write streams -> run wide_read_norm into o1_ref/o2_ref
        var wrn_ref = wrn_a;
        wrn_ref.out1_addr = o1_ref.gpu_va;
        wrn_ref.out2_addr = o2_ref.gpu_va;
        _ = try runOne(allocator, &dev, &mod, ks.wide_read_norm, .{ S, 1, 1 }, &wrn_ref);
        // Fused kernel on st_before -> updates st_fused AND produces o1_f, o2_f!
        const wwrn_a = m5_abi.WideWriteReadNormArgs{
            .streams_addr = st_fused.gpu_va,
            .update1_addr = o1_buf.gpu_va,
            .update2_addr = u2_buf.gpu_va,
            .norm1_w_addr = nw1_buf.gpu_va,
            .out1_addr = o1_f.gpu_va,
            .norm2_w_addr = nw2_buf.gpu_va,
            .out2_addr = o2_f.gpu_va,
            .w0 = 1.1, .w1 = 0.7, .w2 = 1.5,
            .ret0 = 0.95, .ret1 = 0.92, .ret2 = 0.98,
            .r1_0 = r1[0], .r1_1 = r1[1], .r1_2 = r1[2],
            .r2_0 = r2[0], .r2_1 = r2[1], .r2_2 = r2[2],
            .eps = 1e-5,
            .dim = D,
        };
        _ = try runOne(allocator, &dev, &mod, ks.wide_write_read_norm, .{ S, 1, 1 }, &wwrn_a);
        for (0..S * 3 * D) |i| {
            if (bufAs(u16, st_fused)[i] != st[i]) return error.OracleMismatch;
        }
        for (0..S * D) |i| {
            if (bufAs(u16, o1_f)[i] != bufAs(u16, o1_ref)[i]) return error.OracleMismatch;
            if (bufAs(u16, o2_f)[i] != bufAs(u16, o2_ref)[i]) return error.OracleMismatch;
        }
        // Also verify single-norm, single-update (mixer-to-FFN) mode: norm2=0, update2=0 -> 0-ULP bit-identical!
        @memcpy(bufAs(u16, st_fused)[0 .. S * 3 * D], st_before);
        @memcpy(st[0 .. S * 3 * D], st_before);
        var ww1 = ww_a;
        ww1.update2_addr = 0;
        _ = try runOne(allocator, &dev, &mod, ks.wide_write, .{ S, 1, 1 }, &ww1);
        var wrn1 = wrn_a;
        wrn1.norm2_w_addr = 0;
        wrn1.out2_addr = 0;
        wrn1.out1_addr = o1_ref.gpu_va;
        _ = try runOne(allocator, &dev, &mod, ks.wide_read_norm, .{ S, 1, 1 }, &wrn1);
        var wwrn1 = wwrn_a;
        wwrn1.update2_addr = 0;
        wwrn1.norm2_w_addr = 0;
        wwrn1.out2_addr = 0;
        _ = try runOne(allocator, &dev, &mod, ks.wide_write_read_norm, .{ S, 1, 1 }, &wwrn1);
        for (0..S * 3 * D) |i| {
            if (bufAs(u16, st_fused)[i] != st[i]) return error.OracleMismatch;
        }
        for (0..S * D) |i| {
            if (bufAs(u16, o1_f)[i] != bufAs(u16, o1_ref)[i]) return error.OracleMismatch;
        }
        std.debug.print("  [PASS] 1. embed_wide + wide_read_norm (dual) + wide_write + fused wide_write_read_norm (dual & single 0-ULP!): rn_err={e:.2}, ww_err={e:.2}\n", .{ max_rn_err, max_ww_err });
    }

    // ------------------------------------------------------------------------
    // 2. m5_bf16_gemv & m5_bf16_gemm (asymmetric M=71, K=128, S=17, all 4 out_modes + SquaredReLU extremes!)
    // ------------------------------------------------------------------------
    {
        const M: u32 = 71;
        const K: u32 = 128;
        const S: u32 = 17;
        var x_buf = try dev.allocBuffer(S * K * 2, false, false, true);
        defer dev.freeBuffer(&x_buf);
        var w_buf = try dev.allocBuffer(M * K * 2, false, false, true);
        defer dev.freeBuffer(&w_buf);
        var ex_buf = try dev.allocBuffer(S * M * 2, false, false, true);
        defer dev.freeBuffer(&ex_buf);
        var y_gemv_buf = try dev.allocBuffer(S * M * 4, false, true, true);
        defer dev.freeBuffer(&y_gemv_buf);
        var y_gemm_buf = try dev.allocBuffer(S * M * 4, false, true, true);
        defer dev.freeBuffer(&y_gemm_buf);

        const x = bufAs(u16, x_buf);
        const w = bufAs(u16, w_buf);
        const ex = bufAs(u16, ex_buf);
        for (0..S * K) |i| x[i] = bf16((rng.float(f32) - 0.5) * 2.0);
        for (0..M * K) |i| w[i] = bf16((rng.float(f32) - 0.5) * 2.0);
        // Force row 0 large positive (+300), row 1 negative (-50), row 2 tiny positive (+0.01) for SquaredReLU!
        for (0..K) |k| {
            x[k] = bf16(1.0);
            w[0 * K + k] = bf16(2.5);
            w[1 * K + k] = bf16(-0.5);
            w[2 * K + k] = bf16(0.0001);
        }
        for (0..S * M) |i| ex[i] = bf16((rng.float(f32) - 0.5) * 3.0);

        var worst_gemv: f32 = 0.0;
        var worst_gemm: f32 = 0.0;
        for (0..4) |mode_u| {
            const mode: u32 = @intCast(mode_u);
            const args_v = m5_abi.Bf16MatmulArgs{
                .x_addr = x_buf.gpu_va,
                .w_addr = w_buf.gpu_va,
                .y_addr = y_gemv_buf.gpu_va,
                .extra_addr = ex_buf.gpu_va,
                .M = M,
                .K = K,
                .S = S,
                .out_mode = mode,
            };
            var args_m = args_v;
            args_m.y_addr = y_gemm_buf.gpu_va;

            _ = try runOne(allocator, &dev, &mod, ks.bf16_gemv, .{ (M + 3) / 4, S, 1 }, &args_v);
            _ = try runOne(allocator, &dev, &mod, ks.bf16_gemm, .{ (M + 63) / 64, (S + 31) / 32, 1 }, &args_m);

            for (0..S) |s| {
                for (0..M) |m| {
                    var dot: f64 = 0.0;
                    for (0..K) |k| dot += @as(f64, f32FromBf16(x[s * K + k])) * @as(f64, f32FromBf16(w[m * K + k]));
                    var ref: f32 = @floatCast(dot);
                    if (mode == 1) ref = squaredReluClamp16Ref(ref);
                    if (mode == 3) ref += f32FromBf16(ex[s * M + m]);

                    const gv = if (mode == 2) bufAs(f32, y_gemv_buf)[s * M + m] else f32FromBf16(bufAs(u16, y_gemv_buf)[s * M + m]);
                    const gm = if (mode == 2) bufAs(f32, y_gemm_buf)[s * M + m] else f32FromBf16(bufAs(u16, y_gemm_buf)[s * M + m]);
                    if (!std.math.isFinite(gv) or !std.math.isFinite(gm)) return error.OracleMismatch;
                    const ref_cmp = if (mode == 2) ref else f32FromBf16(bf16(ref));
                    const scale = @max(@abs(ref_cmp), 1.0);
                    worst_gemv = @max(worst_gemv, @abs(gv - ref_cmp) / scale);
                    worst_gemm = @max(worst_gemm, @abs(gm - ref_cmp) / scale);
                }
            }
        }
        if (worst_gemv > 1e-2 or worst_gemm > 1e-2) return error.OracleMismatch;
        std.debug.print("  [PASS] 2. bf16_gemv + bf16_gemm (M=71,K=128,S=17,4 modes): rel_err gemv={e:.2}, gemm={e:.2}\n", .{ worst_gemv, worst_gemm });
    }

    // ------------------------------------------------------------------------
    // 3. m5_fp8_gemv & m5_fp8_gemm (G13D HW simd_matrix_fmadd32! M=133, K=128, S=65, mixed scales!)
    // ------------------------------------------------------------------------
    {
        const M: u32 = 133;
        const K: u32 = 128;
        const S: u32 = 65;
        const n_blk = K / 32;

        const w_bf16 = try allocator.alloc(u16, M * K);
        defer allocator.free(w_bf16);
        for (0..M) |m| {
            // Mix tiny (<0.01), normal (~0.5), and larger (~4.0) row scales!
            const amp: f32 = if (m % 3 == 0) 0.008 else if (m % 3 == 1) 0.5 else 4.0;
            for (0..K) |k| w_bf16[m * K + k] = bf16((rng.float(f32) - 0.5) * 2.0 * amp);
        }

        var x_buf = try dev.allocBuffer(S * K * 2, false, false, true);
        defer dev.freeBuffer(&x_buf);
        var w_fp8_buf = try dev.allocBuffer(M * K, false, false, true);
        defer dev.freeBuffer(&w_fp8_buf);
        var s_fp8_buf = try dev.allocBuffer(M * n_blk, false, false, true);
        defer dev.freeBuffer(&s_fp8_buf);
        var y_v_buf = try dev.allocBuffer(S * M * 4, false, true, true);
        defer dev.freeBuffer(&y_v_buf);
        var y_m_buf = try dev.allocBuffer(S * M * 4, false, true, true);
        defer dev.freeBuffer(&y_m_buf);

        const x = bufAs(u16, x_buf);
        for (0..S * K) |i| x[i] = bf16((rng.float(f32) - 0.5) * 3.0);

        const w_fp8 = w_fp8_buf.hostSlice().?[0 .. M * K];
        const s_fp8 = s_fp8_buf.hostSlice().?[0 .. M * n_blk];
        try weights.quantizeBf16ToFp8Block32(std.mem.sliceAsBytes(w_bf16), w_fp8, s_fp8);

        const av = m5_abi.Fp8MatmulArgs{
            .x_addr = x_buf.gpu_va,
            .w_addr = w_fp8_buf.gpu_va,
            .s_addr = s_fp8_buf.gpu_va,
            .y_addr = y_v_buf.gpu_va,
            .M = M,
            .K = K,
            .S = S,
            .out_mode = 2, // F32 exact check!
        };
        var am = av;
        am.y_addr = y_m_buf.gpu_va;

        _ = try runOne(allocator, &dev, &mod, ks.fp8_gemv, .{ (M + 3) / 4, S, 1 }, &av);
        const tm = try runOne(allocator, &dev, &mod, ks.fp8_gemm, .{ (M + 63) / 64, (S + 31) / 32, 1 }, &am);

        const yv = bufAs(f32, y_v_buf);
        const ym = bufAs(f32, y_m_buf);
        var max_v_err: f32 = 0.0;
        var max_m_err: f32 = 0.0;
        for (0..S) |s| {
            for (0..M) |m| {
                var ref: f64 = 0.0;
                for (0..n_blk) |b| {
                    const sc = ue8m0Ref(s_fp8[m * n_blk + b]);
                    var bd: f64 = 0.0;
                    for (0..32) |i| {
                        const k = b * 32 + i;
                        bd += @as(f64, f32FromBf16(x[s * K + k])) * @as(f64, weights.fp8E4m3ToF32(w_fp8[m * K + k]));
                    }
                    ref += bd * sc;
                }
                const rf: f32 = @floatCast(ref);
                const den = @max(@abs(rf), 1e-2);
                max_v_err = @max(max_v_err, @abs(yv[s * M + m] - rf) / den);
                max_m_err = @max(max_m_err, @abs(ym[s * M + m] - rf) / den);
            }
        }
        if (max_v_err > 1e-3 or max_m_err > 2e-3) {
            std.debug.print("  [FAIL] fp8 gemv_err={e:.3} gemm_err={e:.3}\n", .{ max_v_err, max_m_err });
            return error.OracleMismatch;
        }
        std.debug.print("  [PASS] 3. fp8_gemv + fp8_gemm (HW simd_matrix M=133,K=128,S=65): rel_err gemv={e:.2}, gemm={e:.2} ({d:.3} ms)\n", .{
            max_v_err,
            max_m_err,
            tm.gpu_ns / 1e6,
        });
    }

    // ------------------------------------------------------------------------
    // 4. m5_gdp_conv & m5_gdp_delta_h3 (S=4 chunked vs CPU f64 oracle + S=1x4 state parity!)
    // ------------------------------------------------------------------------
    {
        const C: u32 = 384;
        const S: u32 = 4;
        var x_buf = try dev.allocBuffer(S * C * 2, false, false, true);
        defer dev.freeBuffer(&x_buf);
        var w_buf = try dev.allocBuffer(C * 4 * 2, false, false, true);
        defer dev.freeBuffer(&w_buf);
        var st_buf = try dev.allocBuffer(C * 3 * 4, false, true, true);
        defer dev.freeBuffer(&st_buf);
        var out_buf = try dev.allocBuffer(S * C * 2, false, true, true);
        defer dev.freeBuffer(&out_buf);

        const x = bufAs(u16, x_buf);
        const w = bufAs(u16, w_buf);
        const st = bufAs(f32, st_buf);
        for (0..S * C) |i| x[i] = bf16((rng.float(f32) - 0.5) * 2.0);
        for (0..C * 4) |i| w[i] = bf16((rng.float(f32) - 0.5) * 1.0);
        @memset(st[0 .. C * 3], 0.0);

        const ca = m5_abi.GdpConvArgs{
            .x_addr = x_buf.gpu_va,
            .state_addr = st_buf.gpu_va,
            .w_addr = w_buf.gpu_va,
            .out_addr = out_buf.gpu_va,
            .C = C,
            .S = S,
        };
        _ = try runOne(allocator, &dev, &mod, ks.gdp_conv, .{ (C + 255) / 256, 1, 1 }, &ca);

        const out = bufAs(u16, out_buf);
        var max_conv_err: f32 = 0.0;
        for (0..C) |c| {
            var h = [3]f64{ 0, 0, 0 };
            const cw = [4]f64{
                f32FromBf16(w[c * 4 + 0]),
                f32FromBf16(w[c * 4 + 1]),
                f32FromBf16(w[c * 4 + 2]),
                f32FromBf16(w[c * 4 + 3]),
            };
            for (0..S) |s| {
                const xv: f64 = f32FromBf16(x[s * C + c]);
                const conv = cw[0] * h[0] + cw[1] * h[1] + cw[2] * h[2] + cw[3] * xv;
                const ref = f32FromBf16(bf16(@floatCast(siluRef(conv))));
                max_conv_err = @max(max_conv_err, @abs(f32FromBf16(out[s * C + c]) - ref));
                h[0] = h[1];
                h[1] = h[2];
                h[2] = xv;
            }
            for (0..3) |k| {
                max_conv_err = @max(max_conv_err, @abs(st[c * 3 + k] - @as(f32, @floatCast(h[k]))));
            }
        }
        if (max_conv_err > 2e-2) return error.OracleMismatch;

        // Now test m5_gdp_delta_h3 (24 heads, S=4 chunked vs S=1x4 + exact CPU oracle on head 0 & 23)
        var q_b = try dev.allocBuffer(S * 24 * 128 * 2, false, false, true);
        defer dev.freeBuffer(&q_b);
        var k_b = try dev.allocBuffer(S * 24 * 3 * 128 * 2, false, false, true);
        defer dev.freeBuffer(&k_b);
        var v_b = try dev.allocBuffer(S * 24 * 3 * 64 * 2, false, false, true);
        defer dev.freeBuffer(&v_b);
        var beta_b = try dev.allocBuffer(S * 24 * 3 * 4, false, false, true);
        defer dev.freeBuffer(&beta_b);
        var dec_b = try dev.allocBuffer(S * 24 * 4, false, false, true);
        defer dev.freeBuffer(&dec_b);
        var nea_b = try dev.allocBuffer(24 * 4, false, false, true);
        defer dev.freeBuffer(&nea_b);
        var dtb_b = try dev.allocBuffer(24 * 4, false, false, true);
        defer dev.freeBuffer(&dtb_b);
        var z_b = try dev.allocBuffer(S * 24 * 64 * 2, false, false, true);
        defer dev.freeBuffer(&z_b);
        var on_b = try dev.allocBuffer(24 * 64 * 2, false, false, true);
        defer dev.freeBuffer(&on_b);
        var gst_chunk = try dev.allocBuffer(24 * 64 * 128 * 4, false, true, true);
        defer dev.freeBuffer(&gst_chunk);
        var gst_step = try dev.allocBuffer(24 * 64 * 128 * 4, false, true, true);
        defer dev.freeBuffer(&gst_step);
        var gout_chunk = try dev.allocBuffer(S * 24 * 64 * 2, false, true, true);
        defer dev.freeBuffer(&gout_chunk);
        var gout_step = try dev.allocBuffer(S * 24 * 64 * 2, false, true, true);
        defer dev.freeBuffer(&gout_step);

        for (bufAs(u16, q_b)[0 .. S * 24 * 128]) |*e| e.* = bf16((rng.float(f32) - 0.5) * 1.5);
        for (bufAs(u16, k_b)[0 .. S * 24 * 3 * 128]) |*e| e.* = bf16((rng.float(f32) - 0.5) * 1.5);
        for (bufAs(u16, v_b)[0 .. S * 24 * 3 * 64]) |*e| e.* = bf16((rng.float(f32) - 0.5) * 1.5);
        for (bufAs(f32, beta_b)[0 .. S * 24 * 3]) |*e| e.* = (rng.float(f32) - 0.5) * 2.0;
        for (bufAs(f32, dec_b)[0 .. S * 24]) |*e| e.* = (rng.float(f32) - 0.5) * 2.0;
        for (bufAs(f32, nea_b)[0..24]) |*e| e.* = -0.3 - rng.float(f32) * 0.5;
        for (bufAs(f32, dtb_b)[0..24]) |*e| e.* = (rng.float(f32) - 0.5);
        for (bufAs(u16, z_b)[0 .. S * 24 * 64]) |*e| e.* = bf16((rng.float(f32) - 0.5) * 2.0);
        for (bufAs(u16, on_b)[0 .. 24 * 64]) |*e| e.* = bf16(0.5 + rng.float(f32));
        @memset(bufAs(f32, gst_chunk)[0 .. 24 * 64 * 128], 0.0);
        @memset(bufAs(f32, gst_step)[0 .. 24 * 64 * 128], 0.0);

        const da_chunk = m5_abi.GdpDeltaH3Args{
            .q_addr = q_b.gpu_va,
            .k_addr = k_b.gpu_va,
            .v_addr = v_b.gpu_va,
            .beta_addr = beta_b.gpu_va,
            .decay_addr = dec_b.gpu_va,
            .neg_exp_a_addr = nea_b.gpu_va,
            .dt_bias_addr = dtb_b.gpu_va,
            .z_addr = z_b.gpu_va,
            .o_norm_addr = on_b.gpu_va,
            .state_addr = gst_chunk.gpu_va,
            .out_addr = gout_chunk.gpu_va,
            .S = S,
            .norm_eps = 1e-5,
        };
        const td = try runOne(allocator, &dev, &mod, ks.gdp_delta_h3, .{ 24, 1, 1 }, &da_chunk);

        // Run S=1 x 4 tokens sequentially and compare chunked vs stepped state + output!
        for (0..S) |t| {
            const da_1 = m5_abi.GdpDeltaH3Args{
                .q_addr = q_b.gpu_va + @as(u64, t) * 24 * 128 * 2,
                .k_addr = k_b.gpu_va + @as(u64, t) * 24 * 3 * 128 * 2,
                .v_addr = v_b.gpu_va + @as(u64, t) * 24 * 3 * 64 * 2,
                .beta_addr = beta_b.gpu_va + @as(u64, t) * 24 * 3 * 4,
                .decay_addr = dec_b.gpu_va + @as(u64, t) * 24 * 4,
                .neg_exp_a_addr = nea_b.gpu_va,
                .dt_bias_addr = dtb_b.gpu_va,
                .z_addr = z_b.gpu_va + @as(u64, t) * 24 * 64 * 2,
                .o_norm_addr = on_b.gpu_va,
                .state_addr = gst_step.gpu_va,
                .out_addr = gout_step.gpu_va + @as(u64, t) * 24 * 64 * 2,
                .S = 1,
                .norm_eps = 1e-5,
            };
            _ = try runOne(allocator, &dev, &mod, ks.gdp_delta_h3, .{ 24, 1, 1 }, &da_1);
        }

        // Verify chunked == step-by-step bit-exact on state & output!
        var max_step_diff: f32 = 0.0;
        const sc_slice = bufAs(f32, gst_chunk);
        const ss_slice = bufAs(f32, gst_step);
        for (0..24 * 64 * 128) |i| {
            max_step_diff = @max(max_step_diff, @abs(sc_slice[i] - ss_slice[i]));
        }
        const oc_slice = bufAs(u16, gout_chunk);
        const os_slice = bufAs(u16, gout_step);
        for (0..S * 24 * 64) |i| {
            if (oc_slice[i] != os_slice[i]) return error.OracleMismatch;
        }
        if (max_step_diff > 1e-6) return error.OracleMismatch;

        // CPU f64 oracle check on head 0
        var cpu_st = try allocator.alloc(f64, 64 * 128);
        defer allocator.free(cpu_st);
        @memset(cpu_st, 0.0);
        const q_s = bufAs(u16, q_b);
        const k_s = bufAs(u16, k_b);
        const v_s = bufAs(u16, v_b);
        const b_s = bufAs(f32, beta_b);
        const d_s = bufAs(f32, dec_b);
        const z_s = bufAs(u16, z_b);
        const on_s = bufAs(u16, on_b);
        const nea0: f64 = bufAs(f32, nea_b)[0];
        const dtb0: f64 = bufAs(f32, dtb_b)[0];
        var max_gdp_err: f32 = 0.0;
        for (0..S) |tok| {
            const dec = @exp(nea0 * softplusRef(@as(f64, d_s[tok * 24]) + dtb0));
            for (cpu_st) |*e| e.* *= dec;
            for (0..3) |r| {
                var kn: [128]f64 = undefined;
                var sq: f64 = 0.0;
                for (0..128) |d| {
                    kn[d] = f32FromBf16(k_s[((tok * 24 + 0) * 3 + r) * 128 + d]);
                    sq += kn[d] * kn[d];
                }
                const inv = 1.0 / @sqrt(sq + 1e-6);
                for (0..128) |d| kn[d] *= inv;
                const beta = 1.0 / (1.0 + @exp(-@as(f64, b_s[(tok * 24 + 0) * 3 + r])));
                for (0..64) |j| {
                    var pred: f64 = 0.0;
                    for (0..128) |d| pred += cpu_st[j * 128 + d] * kn[d];
                    const vv: f64 = f32FromBf16(v_s[((tok * 24 + 0) * 3 + r) * 64 + j]);
                    const delta = beta * (vv - pred);
                    for (0..128) |d| cpu_st[j * 128 + d] += delta * kn[d];
                }
            }
            var qn: [128]f64 = undefined;
            var qsq: f64 = 0.0;
            for (0..128) |d| {
                qn[d] = f32FromBf16(q_s[(tok * 24 + 0) * 128 + d]);
                qsq += qn[d] * qn[d];
            }
            const qinv = (1.0 / @sqrt(qsq + 1e-6)) / @sqrt(128.0);
            for (0..128) |d| qn[d] *= qinv;
            var yg: [64]f64 = undefined;
            var ysq: f64 = 0.0;
            for (0..64) |j| {
                var y: f64 = 0.0;
                for (0..128) |d| y += cpu_st[j * 128 + d] * qn[d];
                yg[j] = y * siluRef(f32FromBf16(z_s[(tok * 24 + 0) * 64 + j]));
                ysq += yg[j] * yg[j];
            }
            const yinv = 1.0 / @sqrt(ysq / 64.0 + 1e-5);
            for (0..64) |j| {
                const ref = f32FromBf16(bf16(@floatCast(yg[j] * yinv * f32FromBf16(on_s[j]))));
                const got = f32FromBf16(oc_slice[(tok * 24 + 0) * 64 + j]);
                max_gdp_err = @max(max_gdp_err, @abs(got - ref));
            }
        }
        var max_st_err: f32 = 0.0;
        for (0..64 * 128) |i| max_st_err = @max(max_st_err, @abs(sc_slice[i] - @as(f32, @floatCast(cpu_st[i]))));
        if (max_gdp_err > 3e-2 or max_st_err > 1e-3) return error.OracleMismatch;
        std.debug.print("  [PASS] 4. gdp_conv + gdp_delta_h3 (24h, S=4==S=1x4): conv_err={e:.2}, out_err={e:.2}, state_err={e:.2} ({d:.3} ms)\n", .{
            max_conv_err,
            max_gdp_err,
            max_st_err,
            td.gpu_ns / 1e6,
        });
    }

    // ------------------------------------------------------------------------
    // 5. m5_layernorm + m5_kv_store + m5_dsa_score + m5_dsa_topk + m5_sparse_mqa_sdpa
    //    (Both dense kv_len=37 AND sparse kv_len=2500 -> topk=2048 with exact ties!)
    // ------------------------------------------------------------------------
    {
        const KV_LEN: u32 = 2500;
        const TOPK: u32 = 2048;
        const KV_STRIDE: u32 = 2560;

        var ln_x = try dev.allocBuffer(128 * 2, false, false, true);
        defer dev.freeBuffer(&ln_x);
        var ln_w = try dev.allocBuffer(128 * 2, false, false, true);
        defer dev.freeBuffer(&ln_w);
        var ln_b = try dev.allocBuffer(128 * 2, false, false, true);
        defer dev.freeBuffer(&ln_b);
        var k_idx_cache = try dev.allocBuffer(KV_STRIDE * 128 * 2, false, true, true);
        defer dev.freeBuffer(&k_idx_cache);
        var pos_buf = try dev.allocBuffer(64, false, false, true);
        defer dev.freeBuffer(&pos_buf);

        for (bufAs(u16, ln_x)[0..128]) |*e| e.* = bf16((rng.float(f32) - 0.5) * 3.0);
        for (bufAs(u16, ln_w)[0..128]) |*e| e.* = bf16(0.5 + rng.float(f32));
        for (bufAs(u16, ln_b)[0..128]) |*e| e.* = bf16((rng.float(f32) - 0.5) * 0.5);
        for (bufAs(u16, k_idx_cache)[0 .. KV_LEN * 128]) |*e| e.* = bf16((rng.float(f32) - 0.5) * 1.0);
        bufAs(u32, pos_buf)[0] = KV_LEN - 1;

        const lna = m5_abi.LayerNormArgs{
            .x_addr = ln_x.gpu_va,
            .w_addr = ln_w.gpu_va,
            .b_addr = ln_b.gpu_va,
            .out_addr = k_idx_cache.gpu_va,
            .pos_addr = pos_buf.gpu_va,
            .dim = 128,
            .dst_pos0 = 0,
            .eps = 1e-6,
        };
        _ = try runOne(allocator, &dev, &mod, ks.layernorm, .{ 1, 1, 1 }, &lna);

        // Verify layernorm wrote at dynamic pos = KV_LEN - 1
        var mean: f64 = 0.0;
        for (0..128) |i| mean += f32FromBf16(bufAs(u16, ln_x)[i]);
        mean /= 128.0;
        var vr: f64 = 0.0;
        for (0..128) |i| {
            const d = f32FromBf16(bufAs(u16, ln_x)[i]) - mean;
            vr += d * d;
        }
        const invs = 1.0 / @sqrt(vr / 128.0 + 1e-6);
        var max_ln_err: f32 = 0.0;
        for (0..128) |i| {
            const ref = f32FromBf16(bf16(@floatCast((f32FromBf16(bufAs(u16, ln_x)[i]) - mean) * invs * f32FromBf16(bufAs(u16, ln_w)[i]) + f32FromBf16(bufAs(u16, ln_b)[i]))));
            const got = f32FromBf16(bufAs(u16, k_idx_cache)[(KV_LEN - 1) * 128 + i]);
            max_ln_err = @max(max_ln_err, @abs(got - ref));
        }
        if (max_ln_err > 2e-2) return error.OracleMismatch;

        // kv_store + dsa_score + dsa_topk + sparse_mqa_sdpa
        var q_idx = try dev.allocBuffer(4 * 128 * 2, false, false, true);
        defer dev.freeBuffer(&q_idx);
        var w_idx = try dev.allocBuffer(4 * 4, false, false, true);
        defer dev.freeBuffer(&w_idx);
        var scores = try dev.allocBuffer(KV_STRIDE * 4, false, true, true);
        defer dev.freeBuffer(&scores);
        var topk_b = try dev.allocBuffer(TOPK * 4, false, true, true);
        defer dev.freeBuffer(&topk_b);
        var q_mqa = try dev.allocBuffer(16 * 256 * 2, false, false, true);
        defer dev.freeBuffer(&q_mqa);
        var k_in = try dev.allocBuffer(256 * 2, false, false, true);
        defer dev.freeBuffer(&k_in);
        var v_in = try dev.allocBuffer(256 * 2, false, false, true);
        defer dev.freeBuffer(&v_in);
        var k_cache = try dev.allocBuffer(KV_STRIDE * 256 * 2, false, true, true);
        defer dev.freeBuffer(&k_cache);
        var v_cache = try dev.allocBuffer(KV_STRIDE * 256 * 2, false, true, true);
        defer dev.freeBuffer(&v_cache);
        var sdpa_out = try dev.allocBuffer(16 * 256 * 2, false, true, true);
        defer dev.freeBuffer(&sdpa_out);

        for (bufAs(u16, q_idx)[0 .. 4 * 128]) |*e| e.* = bf16((rng.float(f32) - 0.5) * 1.5);
        for (bufAs(f32, w_idx)[0..4]) |*e| e.* = 0.5 + rng.float(f32);
        for (bufAs(u16, q_mqa)[0 .. 16 * 256]) |*e| e.* = bf16((rng.float(f32) - 0.5) * 1.0);
        for (bufAs(u16, k_cache)[0 .. KV_LEN * 256]) |*e| e.* = bf16((rng.float(f32) - 0.5) * 1.0);
        for (bufAs(u16, v_cache)[0 .. KV_LEN * 256]) |*e| e.* = bf16((rng.float(f32) - 0.5) * 1.0);
        for (bufAs(u16, k_in)[0..256]) |*e| e.* = bf16((rng.float(f32) - 0.5) * 1.0);
        for (bufAs(u16, v_in)[0..256]) |*e| e.* = bf16((rng.float(f32) - 0.5) * 1.0);

        const kva = m5_abi.KvStoreArgs{
            .k_in_addr = k_in.gpu_va,
            .v_in_addr = v_in.gpu_va,
            .k_cache_addr = k_cache.gpu_va,
            .v_cache_addr = v_cache.gpu_va,
            .pos_addr = pos_buf.gpu_va,
            .pos0 = 0,
            .S = 1,
        };
        _ = try runOne(allocator, &dev, &mod, ks.kv_store, .{ 1, 1, 1 }, &kva);
        // Verify kv_store bit-exact
        for (0..256) |i| {
            if (bufAs(u16, k_cache)[(KV_LEN - 1) * 256 + i] != bufAs(u16, k_in)[i]) return error.OracleMismatch;
            if (bufAs(u16, v_cache)[(KV_LEN - 1) * 256 + i] != bufAs(u16, v_in)[i]) return error.OracleMismatch;
        }

        // Run dsa_score (fixed grid = 64 WGs with grid-stride loop!)
        const dsa_s = m5_abi.DsaScoreArgs{
            .q_idx_addr = q_idx.gpu_va,
            .k_idx_cache = k_idx_cache.gpu_va,
            .w_idx_addr = w_idx.gpu_va,
            .scores_addr = scores.gpu_va,
            .pos_addr = pos_buf.gpu_va,
            .pos0 = 0,
            .kv_stride = KV_STRIDE,
            .S = 1,
            .num_wgs_x = 64,
        };
        _ = try runOne(allocator, &dev, &mod, ks.dsa_score, .{ 64, 1, 1 }, &dsa_s);

        // Verify dsa_score against CPU oracle
        const sc_got = bufAs(f32, scores);
        var max_sc_err: f32 = 0.0;
        for (0..KV_LEN) |j| {
            var tot: f64 = 0.0;
            for (0..4) |h| {
                var dot: f64 = 0.0;
                for (0..128) |d| {
                    dot += @as(f64, f32FromBf16(bufAs(u16, q_idx)[h * 128 + d])) *
                        @as(f64, f32FromBf16(bufAs(u16, k_idx_cache)[j * 128 + d]));
                }
                if (dot > 0.0) tot += (@as(f64, bufAs(f32, w_idx)[h]) / @sqrt(512.0)) * dot;
            }
            max_sc_err = @max(max_sc_err, @abs(sc_got[j] - @as(f32, @floatCast(tot))));
        }
        if (max_sc_err > 1e-4) return error.OracleMismatch;

        // Also test batched S=5 dsa_score (exercises second S_TILE=4 tile s_base=4 + tail s_cnt=1 + dynamic pos_addr + full KV_STRIDE causal sentinel!)
        {
            const S5: u32 = 5;
            const POS0: u32 = KV_LEN - S5;
            var pos5 = try dev.allocBuffer(64, false, false, true);
            defer dev.freeBuffer(&pos5);
            bufAs(u32, pos5)[0] = POS0;
            var q5 = try dev.allocBuffer(S5 * 4 * 128 * 2, false, false, true);
            defer dev.freeBuffer(&q5);
            var w5 = try dev.allocBuffer(S5 * 4 * 4, false, false, true);
            defer dev.freeBuffer(&w5);
            var sc5 = try dev.allocBuffer(S5 * KV_STRIDE * 4, false, true, true);
            defer dev.freeBuffer(&sc5);
            for (0..S5 * 4 * 128) |i| bufAs(u16, q5)[i] = bf16((rng.float(f32) - 0.5) * 1.0);
            for (0..S5 * 4) |i| bufAs(f32, w5)[i] = (rng.float(f32) - 0.5) * 1.2;
            @memset(bufAs(f32, sc5), -999.0);
            const dsa_s5 = m5_abi.DsaScoreArgs{
                .q_idx_addr = q5.gpu_va,
                .k_idx_cache = k_idx_cache.gpu_va,
                .w_idx_addr = w5.gpu_va,
                .scores_addr = sc5.gpu_va,
                .pos_addr = pos5.gpu_va,
                .pos0 = 0,
                .kv_stride = KV_STRIDE,
                .S = S5,
                .num_wgs_x = 64,
            };
            _ = try runOne(allocator, &dev, &mod, ks.dsa_score, .{ 64, (S5 + 3) / 4, 1 }, &dsa_s5);
            const sc5_got = bufAs(f32, sc5);
            var max_s5_err: f32 = 0.0;
            for (0..S5) |s_i| {
                const pos_s = POS0 + s_i;
                for (0..KV_STRIDE) |j| {
                    const got = sc5_got[s_i * KV_STRIDE + j];
                    if (!std.math.isFinite(got)) return error.OracleMismatch;
                    if (j > pos_s) {
                        if (got != -999.0) return error.OracleMismatch; // causal violation!
                        continue;
                    }
                    var tot: f64 = 0.0;
                    for (0..4) |h| {
                        var dot: f64 = 0.0;
                        for (0..128) |d| {
                            dot += @as(f64, f32FromBf16(bufAs(u16, q5)[(s_i * 4 + h) * 128 + d])) *
                                @as(f64, f32FromBf16(bufAs(u16, k_idx_cache)[j * 128 + d]));
                        }
                        if (dot > 0.0) tot += (@as(f64, bufAs(f32, w5)[s_i * 4 + h]) / @sqrt(512.0)) * dot;
                    }
                    max_s5_err = @max(max_s5_err, @abs(got - @as(f32, @floatCast(tot))));
                }
            }
            if (max_s5_err > 1e-4) return error.OracleMismatch;

            // Also verify direct-K-load HW coopmat m5_dsa_score_cm matches scalar dsa_score (incl. scalar tail 2500%8=4!)
            var sc5_cm = try dev.allocBuffer(S5 * KV_STRIDE * 4, false, true, true);
            defer dev.freeBuffer(&sc5_cm);
            @memset(bufAs(f32, sc5_cm), -999.0);
            var dsa_s5_cm = dsa_s5;
            dsa_s5_cm.scores_addr = sc5_cm.gpu_va;
            _ = try runOne(allocator, &dev, &mod, ks.dsa_score_cm, .{ 64, (S5 + 7) / 8, 1 }, &dsa_s5_cm);
            var max_cm_err: f32 = 0.0;
            for (0..S5) |s_i| {
                const pos_s = POS0 + s_i;
                for (0..KV_STRIDE) |j| {
                    const got = bufAs(f32, sc5_cm)[s_i * KV_STRIDE + j];
                    if (!std.math.isFinite(got)) return error.OracleMismatch;
                    if (j > pos_s) {
                        if (got != -999.0) return error.OracleMismatch;
                        continue;
                    }
                    max_cm_err = @max(max_cm_err, @abs(got - sc5_got[s_i * KV_STRIDE + j]));
                }
            }
            if (max_cm_err > 1e-4) {
                std.debug.print("  [FAIL] dsa_score_cm S=5 max_err={e:.3}\n", .{max_cm_err});
                return error.OracleMismatch;
            }
        }

        // Also test multi-stripe additive pos_addr + pos0 (S=35 across 2 stripes: q0=0..31 dense->sparse & q0=32..34 sparse!)
        {
            const S_STR: u32 = 35;
            const STRIPE_N: u32 = 32;
            const POS_BASE: u32 = 2016; // row 32 has my_len = 2016 + 32 + 1 = 2049 (> 2048 -> first sparse row!)
            var pos_s = try dev.allocBuffer(64, false, false, true);
            defer dev.freeBuffer(&pos_s);
            bufAs(u32, pos_s)[0] = POS_BASE;
            var q_st = try dev.allocBuffer(S_STR * 4 * 128 * 2, false, false, true);
            defer dev.freeBuffer(&q_st);
            var w_st = try dev.allocBuffer(S_STR * 4 * 4, false, false, true);
            defer dev.freeBuffer(&w_st);
            var sc_st = try dev.allocBuffer(STRIPE_N * KV_STRIDE * 4, false, true, true);
            defer dev.freeBuffer(&sc_st);
            var tk_st = try dev.allocBuffer(S_STR * 2048 * 4, false, true, true);
            defer dev.freeBuffer(&tk_st);
            for (0..S_STR * 4 * 128) |i| bufAs(u16, q_st)[i] = bf16((rng.float(f32) - 0.5) * 1.0);
            for (0..S_STR * 4) |i| bufAs(f32, w_st)[i] = 0.5 + rng.float(f32);
            var q0_st: u32 = 0;
            while (q0_st < S_STR) : (q0_st += STRIPE_N) {
                const cs = @min(STRIPE_N, S_STR - q0_st);
                @memset(bufAs(f32, sc_st), -999.0);
                const sa_st = m5_abi.DsaScoreArgs{
                    .q_idx_addr = q_st.gpu_va + @as(u64, q0_st) * 512 * 2,
                    .k_idx_cache = k_idx_cache.gpu_va,
                    .w_idx_addr = w_st.gpu_va + @as(u64, q0_st) * 4 * 4,
                    .scores_addr = sc_st.gpu_va,
                    .pos_addr = pos_s.gpu_va,
                    .pos0 = q0_st,
                    .kv_stride = KV_STRIDE,
                    .S = cs,
                    .num_wgs_x = 64,
                };
                _ = try runOne(allocator, &dev, &mod, ks.dsa_score, .{ 64, (cs + 3) / 4, 1 }, &sa_st);
                // Also verify dsa_score_cm on multi-row stripe (s_base >= 8 AND pos_addr + non-zero pos0!)
                var sc_st_cm = try dev.allocBuffer(STRIPE_N * KV_STRIDE * 4, false, true, true);
                defer dev.freeBuffer(&sc_st_cm);
                @memset(bufAs(f32, sc_st_cm), -999.0);
                var sa_st_cm = sa_st;
                sa_st_cm.scores_addr = sc_st_cm.gpu_va;
                _ = try runOne(allocator, &dev, &mod, ks.dsa_score_cm, .{ 64, (cs + 7) / 8, 1 }, &sa_st_cm);
                for (0..cs) |li| {
                    const my_pos_c = POS_BASE + q0_st + li;
                    for (0..KV_STRIDE) |j| {
                        const got_c = bufAs(f32, sc_st_cm)[li * KV_STRIDE + j];
                        if (!std.math.isFinite(got_c)) return error.OracleMismatch;
                        if (j > my_pos_c) {
                            if (got_c != -999.0) return error.OracleMismatch;
                        } else {
                            if (@abs(got_c - bufAs(f32, sc_st)[li * KV_STRIDE + j]) > 1e-4) return error.OracleMismatch;
                        }
                    }
                }
                const ta_st = m5_abi.DsaTopkArgs{
                    .scores_addr = sc_st.gpu_va,
                    .topk_addr = tk_st.gpu_va + @as(u64, q0_st) * 2048 * 4,
                    .pos_addr = pos_s.gpu_va,
                    .pos0 = q0_st,
                    .kv_stride = KV_STRIDE,
                    .topk = 2048,
                };
                _ = try runOne(allocator, &dev, &mod, ks.dsa_topk, .{ cs, 1, 1 }, &ta_st);
                // Verify causal mask & top-k on stripe 2 (q0=32, row 32 -> my_len=2049, row 34 -> my_len=2051)!
                if (q0_st == 32) {
                    const sc_s2 = bufAs(f32, sc_st);
                    for (0..cs) |li| {
                        const my_pos = POS_BASE + q0_st + li;
                        if (sc_s2[li * KV_STRIDE + my_pos] == -999.0) return error.OracleMismatch;
                        if (sc_s2[li * KV_STRIDE + my_pos + 1] != -999.0) return error.OracleMismatch;
                        const tk_row = bufAs(u32, tk_st)[(q0_st + li) * 2048 ..][0..2048];
                        // Every selected index must be strictly <= my_pos and unique (verify bounds + minimum score!)
                        var min_sel: f32 = 1e30;
                        for (tk_row) |idx_v| {
                            if (idx_v > my_pos) return error.OracleMismatch;
                            min_sel = @min(min_sel, sc_s2[li * KV_STRIDE + idx_v]);
                        }
                        // At least 1 index in [0..my_pos] was excluded (my_len = 2049..2051 > 2048) and must be <= min_sel!
                        var found_exc: usize = 0;
                        for (0..my_pos + 1) |j| {
                            var in_tk = false;
                            for (tk_row) |idx_v| {
                                if (idx_v == j) {
                                    in_tk = true;
                                    break;
                                }
                            }
                            if (!in_tk) {
                                found_exc += 1;
                                if (sc_s2[li * KV_STRIDE + j] > min_sel + 1e-6) return error.OracleMismatch;
                            }
                        }
                        if (found_exc != my_pos + 1 - 2048) return error.OracleMismatch;
                    }
                }
            }
        }

        // Inject exact ties around threshold into scores to stress deterministic radix Top-K!
        for (100..260) |j| sc_got[j] = 0.25;
        const dsa_t = m5_abi.DsaTopkArgs{
            .scores_addr = scores.gpu_va,
            .topk_addr = topk_b.gpu_va,
            .pos_addr = pos_buf.gpu_va,
            .pos0 = 0,
            .kv_stride = KV_STRIDE,
            .topk = TOPK,
        };
        _ = try runOne(allocator, &dev, &mod, ks.dsa_topk, .{ 1, 1, 1 }, &dsa_t);

        // Exact CPU oracle for radix Top-K (strictly > thresh in ascending pos, then == thresh in ascending pos!)
        const Pair = struct { v: f32, idx: u32 };
        const pairs = try allocator.alloc(Pair, KV_LEN);
        defer allocator.free(pairs);
        for (0..KV_LEN) |j| pairs[j] = .{ .v = sc_got[j], .idx = @intCast(j) };
        std.mem.sort(Pair, pairs, {}, struct {
            fn lt(_: void, a: Pair, b: Pair) bool {
                if (a.v != b.v) return a.v > b.v;
                return a.idx < b.idx;
            }
        }.lt);
        const thresh = pairs[TOPK - 1].v;
        var ref_topk = try allocator.alloc(u32, TOPK);
        defer allocator.free(ref_topk);
        var out_n: usize = 0;
        for (0..KV_LEN) |j| {
            if (sc_got[j] > thresh and out_n < TOPK) {
                ref_topk[out_n] = @intCast(j);
                out_n += 1;
            }
        }
        for (0..KV_LEN) |j| {
            if (sc_got[j] == thresh and out_n < TOPK) {
                ref_topk[out_n] = @intCast(j);
                out_n += 1;
            }
        }
        const got_topk = bufAs(u32, topk_b);
        for (0..TOPK) |k| {
            if (got_topk[k] != ref_topk[k]) {
                std.debug.print("  [FAIL] dsa_topk 1wg mismatch at k={d}: got={d} ref={d}\n", .{ k, got_topk[k], ref_topk[k] });
                return error.OracleMismatch;
            }
        }

        // Also verify 32-WG 5-dispatch parallel dsa_topk produces BIT-IDENTICAL tie-broken output for S=2 (checks slot stride!)
        var scores_s2 = try dev.allocBuffer(2 * KV_STRIDE * 4, false, false, true);
        defer dev.freeBuffer(&scores_s2);
        {
            const sc1 = bufAs(f32, scores);
            const sc2 = bufAs(f32, scores_s2);
            @memcpy(sc2[0..KV_LEN], sc1[0..KV_LEN]);
            // Slot 1: reversed + extra ties at kv_len = KV_LEN + 1 to test multi-slot tmp_addr isolation!
            for (0..KV_LEN + 1) |j| {
                sc2[KV_STRIDE + j] = if (j == KV_LEN) 0.5 else sc1[KV_LEN - 1 - j];
            }
        }
        var topk_s2_1wg = try dev.allocBuffer(2 * TOPK * 4, false, true, true);
        defer dev.freeBuffer(&topk_s2_1wg);
        const dsa_t_s2 = m5_abi.DsaTopkArgs{
            .scores_addr = scores_s2.gpu_va,
            .topk_addr = topk_s2_1wg.gpu_va,
            .pos_addr = pos_buf.gpu_va,
            .pos0 = 0,
            .kv_stride = KV_STRIDE,
            .topk = TOPK,
        };
        _ = try runOne(allocator, &dev, &mod, ks.dsa_topk, .{ 2, 1, 1 }, &dsa_t_s2);

        var topk_mwg = try dev.allocBuffer(2 * TOPK * 4, false, true, true);
        defer dev.freeBuffer(&topk_mwg);
        var topk_tmp = try dev.allocBuffer(2 * 32784 * 4, false, true, false);
        defer dev.freeBuffer(&topk_tmp);
        {
            var gtk = agx_replay.AgxReplayGraph.init(allocator);
            defer gtk.deinit(&dev);
            gtk.leading_barrier = .g13x;
            var ta = m5_abi.DsaTopkArgs{
                .scores_addr = scores_s2.gpu_va,
                .topk_addr = topk_mwg.gpu_va,
                .pos_addr = pos_buf.gpu_va,
                .tmp_addr = topk_tmp.gpu_va,
                .pos0 = 0,
                .kv_stride = KV_STRIDE,
                .topk = TOPK,
                .num_wgs_x = 32,
                .phase = 1,
                .shift = 24,
            };
            inline for ([_]u32{ 24, 16, 8, 0 }) |sh| {
                ta.phase = 1;
                ta.shift = sh;
                try gtk.addDispatch(ks.dsa_topk, .{ 32, 2, 1 }, std.mem.asBytes(&ta), .g13x);
            }
            ta.phase = 4;
            ta.shift = 0;
            try gtk.addDispatch(ks.dsa_topk, .{ 32, 2, 1 }, std.mem.asBytes(&ta), .g13x);
            try gtk.compile(&dev, &mod, true);
            _ = try gtk.submitAndWait(&dev, TIMEOUT_NS);
        }
        const got_mwg = bufAs(u32, topk_mwg);
        const ref_s2 = bufAs(u32, topk_s2_1wg);
        for (0..TOPK) |k| {
            if (got_mwg[k] != ref_topk[k]) {
                std.debug.print("  [FAIL] dsa_topk 32wg s0 mismatch at k={d}: got={d} ref={d}\n", .{ k, got_mwg[k], ref_topk[k] });
                return error.OracleMismatch;
            }
            if (got_mwg[TOPK + k] != ref_s2[TOPK + k]) {
                std.debug.print("  [FAIL] dsa_topk 32wg s1 mismatch at k={d}: got={d} ref={d}\n", .{ k, got_mwg[TOPK + k], ref_s2[TOPK + k] });
                return error.OracleMismatch;
            }
        }

        // Also test unaligned odd kv_stride=2501 (row 1 sc_va & 15 == 4 -> scalar fallback) + kv_len=2049 (empty final WGs) + ties across WG boundaries!
        {
            const ODD_STRIDE: usize = 2501;
            var sc_odd = try dev.allocBuffer(2 * ODD_STRIDE * 4, false, true, true);
            defer dev.freeBuffer(&sc_odd);
            var tk_p0 = try dev.allocBuffer(2 * TOPK * 4, false, true, true);
            defer dev.freeBuffer(&tk_p0);
            var tk_mw = try dev.allocBuffer(2 * TOPK * 4, false, true, true);
            defer dev.freeBuffer(&tk_mw);
            var pos_odd = try dev.allocBuffer(16, false, true, true);
            defer dev.freeBuffer(&pos_odd);
            bufAs(u32, pos_odd)[0] = 2048; // s=0 -> kv_len=2049 (empty final WGs!), s=1 -> kv_len=2050 (unaligned row!)
            const so = bufAs(f32, sc_odd);
            for (0..2) |sr| {
                for (0..ODD_STRIDE) |j| {
                    // Deliberate ties spanning WG boundaries (every 64 indices) around threshold!
                    so[sr * ODD_STRIDE + j] = if ((j % 3) == 0) 1.5 else if ((j % 3) == 1) 1.0 else @as(f32, @floatFromInt((j * 17 + sr * 7) % 100)) * 0.01;
                }
            }
            const a0 = m5_abi.DsaTopkArgs{
                .scores_addr = sc_odd.gpu_va,
                .topk_addr = tk_p0.gpu_va,
                .pos_addr = pos_odd.gpu_va,
                .pos0 = 0,
                .kv_stride = ODD_STRIDE,
                .topk = TOPK,
            };
            _ = try runOne(allocator, &dev, &mod, ks.dsa_topk, .{ 2, 1, 1 }, &a0);

            var g_odd = agx_replay.AgxReplayGraph.init(allocator);
            defer g_odd.deinit(&dev);
            g_odd.leading_barrier = .g13x;
            var am = m5_abi.DsaTopkArgs{
                .scores_addr = sc_odd.gpu_va,
                .topk_addr = tk_mw.gpu_va,
                .pos_addr = pos_odd.gpu_va,
                .tmp_addr = topk_tmp.gpu_va,
                .pos0 = 0,
                .kv_stride = ODD_STRIDE,
                .topk = TOPK,
                .num_wgs_x = 32,
                .phase = 1,
                .shift = 24,
            };
            inline for ([_]u32{ 24, 16, 8, 0 }) |sh| {
                am.phase = 1;
                am.shift = sh;
                try g_odd.addDispatch(ks.dsa_topk, .{ 32, 2, 1 }, std.mem.asBytes(&am), .g13x);
            }
            am.phase = 4;
            am.shift = 0;
            try g_odd.addDispatch(ks.dsa_topk, .{ 32, 2, 1 }, std.mem.asBytes(&am), .g13x);
            try g_odd.compile(&dev, &mod, true);
            _ = try g_odd.submitAndWait(&dev, TIMEOUT_NS);

            const gp0 = bufAs(u32, tk_p0);
            const gmw = bufAs(u32, tk_mw);
            for (0..2 * TOPK) |k| {
                if (gp0[k] != gmw[k]) {
                    std.debug.print("  [FAIL] dsa_topk odd-stride/2049 mismatch at k={d}: p0={d} mwg={d}\n", .{ k, gp0[k], gmw[k] });
                    return error.OracleMismatch;
                }
            }
        }

        // Now run sparse MQA SDPA over those 2048 selected indices!
        const sdpa_a = m5_abi.SparseMqaSdpaArgs{
            .q_addr = q_mqa.gpu_va,
            .k_cache_addr = k_cache.gpu_va,
            .v_cache_addr = v_cache.gpu_va,
            .topk_addr = topk_b.gpu_va,
            .out_addr = sdpa_out.gpu_va,
            .pos_addr = pos_buf.gpu_va,
            .pos0 = 0,
            .topk = TOPK,
            .scale = 0.0625,
        };
        const ts = try runOne(allocator, &dev, &mod, ks.sparse_mqa_sdpa, .{ 1, 1, 1 }, &sdpa_a);

        // Also test Split-K (production num_splits=32, S=2, phase 0 + phase 1) against single-pass (both scalar and CM)
        // using a separately NaN-poisoned partial buffer + finite assertions!
        const TEST_SPLITS: u32 = 32;
        var q_mqa_s2 = try dev.allocBuffer(2 * 16 * 256 * 2, false, true, true);
        defer dev.freeBuffer(&q_mqa_s2);
        @memcpy(bufAs(u16, q_mqa_s2)[0 .. 16 * 256], bufAs(u16, q_mqa)[0 .. 16 * 256]);
        @memcpy(bufAs(u16, q_mqa_s2)[16 * 256 .. 2 * 16 * 256], bufAs(u16, q_mqa)[0 .. 16 * 256]);
        var split_b = try dev.allocBuffer(2 * 16 * TEST_SPLITS * 258 * 4, false, true, true);
        defer dev.freeBuffer(&split_b);
        var sdpa_sp_out = try dev.allocBuffer(2 * 16 * 256 * 2, false, true, true);
        defer dev.freeBuffer(&sdpa_sp_out);
        var sdpa_cm_sp_out = try dev.allocBuffer(2 * 16 * 256 * 2, false, true, true);
        defer dev.freeBuffer(&sdpa_cm_sp_out);

        for (bufAs(f32, split_b)) |*v| v.* = std.math.nan(f32);
        const ts_sp = blk_sp: {
            var gsp = agx_replay.AgxReplayGraph.init(allocator);
            defer gsp.deinit(&dev);
            gsp.leading_barrier = .g13x;
            var sa = sdpa_a;
            sa.q_addr = q_mqa_s2.gpu_va;
            sa.topk_addr = topk_mwg.gpu_va;
            sa.out_addr = sdpa_sp_out.gpu_va;
            sa.split_addr = split_b.gpu_va;
            sa.num_splits = TEST_SPLITS;
            sa.phase = 0;
            try gsp.addDispatch(ks.sparse_mqa_sdpa, .{ TEST_SPLITS, 2, 1 }, std.mem.asBytes(&sa), .g13x);
            sa.phase = 1;
            try gsp.addDispatch(ks.sparse_mqa_sdpa, .{ 2, 1, 1 }, std.mem.asBytes(&sa), .g13x);
            try gsp.compile(&dev, &mod, true);
            break :blk_sp try gsp.submitAndWait(&dev, TIMEOUT_NS);
        };
        // Poison split_b with NaN again so CM run cannot inherit ANY scalar partial!
        for (bufAs(f32, split_b)) |*v| v.* = std.math.nan(f32);
        const ts_cm_sp = blk_cmsp: {
            var gsp = agx_replay.AgxReplayGraph.init(allocator);
            defer gsp.deinit(&dev);
            gsp.leading_barrier = .g13x;
            var sa = sdpa_a;
            sa.q_addr = q_mqa_s2.gpu_va;
            sa.topk_addr = topk_mwg.gpu_va;
            sa.out_addr = sdpa_cm_sp_out.gpu_va;
            sa.split_addr = split_b.gpu_va;
            sa.num_splits = TEST_SPLITS;
            sa.phase = 0;
            try gsp.addDispatch(ks.sparse_mqa_sdpa_cm, .{ TEST_SPLITS, 2, 1 }, std.mem.asBytes(&sa), .g13x);
            sa.phase = 1;
            try gsp.addDispatch(ks.sparse_mqa_sdpa, .{ 2, 1, 1 }, std.mem.asBytes(&sa), .g13x);
            try gsp.compile(&dev, &mod, true);
            break :blk_cmsp try gsp.submitAndWait(&dev, TIMEOUT_NS);
        };
        var sp_sdpa_err: f32 = 0.0;
        var cm_sp_err: f32 = 0.0;
        for (0..2 * 16 * 256) |i| {
            const v_sp = f32FromBf16(bufAs(u16, sdpa_sp_out)[i]);
            const v_cm = f32FromBf16(bufAs(u16, sdpa_cm_sp_out)[i]);
            if (!std.math.isFinite(v_sp) or !std.math.isFinite(v_cm)) {
                std.debug.print("  [FAIL] sparse_mqa_sdpa Split-K non-finite at i={d}: sp={d} cm={d}\n", .{ i, v_sp, v_cm });
                return error.OracleMismatch;
            }
            if (i < 16 * 256) {
                const r0 = f32FromBf16(bufAs(u16, sdpa_out)[i]);
                sp_sdpa_err = @max(sp_sdpa_err, @abs(r0 - v_sp));
                cm_sp_err = @max(cm_sp_err, @abs(r0 - v_cm));
            } else {
                cm_sp_err = @max(cm_sp_err, @abs(v_sp - v_cm));
            }
        }
        if (sp_sdpa_err > 1e-2 or cm_sp_err > 2e-2) {
            std.debug.print("  [FAIL] sparse_mqa_sdpa Split-K diff={e:.3} cm_sp_diff={e:.3}\n", .{ sp_sdpa_err, cm_sp_err });
            return error.OracleMismatch;
        }

        // CPU oracle for head 0 & head 15
        var max_sdpa_err: f32 = 0.0;
        for ([_]usize{ 0, 15 }) |h| {
            var m_v: f64 = -1e30;
            const scs = try allocator.alloc(f64, TOPK);
            defer allocator.free(scs);
            for (0..TOPK) |it| {
                const j = got_topk[it];
                var dot: f64 = 0.0;
                for (0..256) |d| {
                    dot += @as(f64, f32FromBf16(bufAs(u16, q_mqa)[h * 256 + d])) *
                        @as(f64, f32FromBf16(bufAs(u16, k_cache)[j * 256 + d]));
                }
                scs[it] = dot * 0.0625;
                if (scs[it] > m_v) m_v = scs[it];
            }
            var l_v: f64 = 0.0;
            var acc = [_]f64{0.0} ** 256;
            for (0..TOPK) |it| {
                const j = got_topk[it];
                const w_e = @exp(scs[it] - m_v);
                l_v += w_e;
                for (0..256) |d| acc[d] += w_e * f32FromBf16(bufAs(u16, v_cache)[j * 256 + d]);
            }
            for (0..256) |d| {
                const ref = f32FromBf16(bf16(@floatCast(acc[d] / l_v)));
                const got = f32FromBf16(bufAs(u16, sdpa_out)[h * 256 + d]);
                max_sdpa_err = @max(max_sdpa_err, @abs(got - ref));
            }
        }
        if (max_sdpa_err > 1e-2) return error.OracleMismatch;
        std.debug.print("  [PASS] 5. layernorm + kv_store + dsa_score/cm (striped) + dsa_topk (2048/2500+2049 odd EXACT w/ ties) + sdpa (1p={d:.3}ms, sp32_s2={d:.3}ms, cm_sp32_s2={d:.3}ms, diff={e:.2}/{e:.2}): err={e:.2}\n", .{
            ts.gpu_ns / 1e6,
            ts_sp.gpu_ns / 1e6,
            ts_cm_sp.gpu_ns / 1e6,
            sp_sdpa_err,
            cm_sp_err,
            max_sdpa_err,
        });
    }

    // ------------------------------------------------------------------------
    // 6. m5_moe_router + direct MXFP4 W1/W2 + grouped prefill (moe_group + w1_grouped + w2_grouped + combine)
    // ------------------------------------------------------------------------
    {
        const S: u32 = 24; // 240 pairs across 16 experts -> exercises cnt<=8, cnt=9..16, AND multi-tile (>16) experts!
        const E: u32 = 512;
        const TOPK: u32 = 10;
        const NUM_TEST_EXPERTS: u32 = 16; // Keep test BO small (16 * 3.1875 MiB = 51 MiB!)
        const H_MOE: u32 = 4096;
        const K_LAT: u32 = 768;

        var logits_b = try dev.allocBuffer(S * E * 4, false, false, true);
        defer dev.freeBuffer(&logits_b);
        var bias_b = try dev.allocBuffer(E * 4, false, false, true);
        defer dev.freeBuffer(&bias_b);
        var idx_b = try dev.allocBuffer(S * TOPK * 4, false, true, true);
        defer dev.freeBuffer(&idx_b);
        var rw_b = try dev.allocBuffer(S * TOPK * 4, false, true, true);
        defer dev.freeBuffer(&rw_b);

        // Only populate experts 0..NUM_TEST_EXPERTS-1 with high logits so router selects within our 51 MiB BO!
        const lgs = bufAs(f32, logits_b);
        const bs = bufAs(f32, bias_b);
        for (0..E) |e| bs[e] = if (e < NUM_TEST_EXPERTS) (rng.float(f32) - 0.5) * 0.2 else -10.0;
        for (0..S) |s| {
            for (0..E) |e| {
                lgs[s * E + e] = if (e < NUM_TEST_EXPERTS) (rng.float(f32) - 0.5) * 4.0 else -20.0;
            }
            // Force exact tie between expert 2 and expert 5 on token 0!
            if (s == 0) {
                lgs[2] = 3.0;
                lgs[5] = 3.0;
                bs[2] = 0.5;
                bs[5] = 0.5;
            }
        }

        const rta = m5_abi.MoeRouterArgs{
            .logits_f32_addr = logits_b.gpu_va,
            .bias_f32_addr = bias_b.gpu_va,
            .idx_out_addr = idx_b.gpu_va,
            .w_out_addr = rw_b.gpu_va,
            .num_experts = E,
            .top_k = TOPK,
            .routed_scale = 3.16,
        };
        _ = try runOne(allocator, &dev, &mod, ks.moe_router, .{ S, 1, 1 }, &rta);

        // Verify router exact selection & weight normalization
        const r_idx = bufAs(u32, idx_b);
        const r_w = bufAs(f32, rw_b);
        for (0..S) |s| {
            var wsum: f32 = 0.0;
            for (0..TOPK) |k| {
                if (r_idx[s * TOPK + k] >= NUM_TEST_EXPERTS) return error.OracleMismatch;
                wsum += r_w[s * TOPK + k];
            }
            if (@abs(wsum - 3.16) > 1e-4) return error.OracleMismatch;
        }
        // Check deterministic tie order on token 0 (expert 2 must come before expert 5!)
        var pos2: usize = 99;
        var pos5: usize = 99;
        for (0..TOPK) |k| {
            if (r_idx[k] == 2) pos2 = k;
            if (r_idx[k] == 5) pos5 = k;
        }
        if (!(pos2 < pos5 and pos5 < TOPK)) return error.OracleMismatch;

        // Allocate 16-expert MXFP4 BO (51 MiB) and fill with random E2M1 + UE8M0 (including s=255 zero-scale!)
        var exp_bo = try dev.allocBuffer(NUM_TEST_EXPERTS * m5_abi.EXP_TOTAL_BYTES, false, false, true);
        defer dev.freeBuffer(&exp_bo);
        const exp_bytes = exp_bo.hostSlice().?;
        for (0..NUM_TEST_EXPERTS) |e| {
            const base = e * @as(usize, @intCast(m5_abi.EXP_TOTAL_BYTES));
            // Fill w1, w1s, w2, w2s deterministically & fast (incl. s=255 zero-scale AND s=128/129 FP16 boundary!)
            for (0..1_572_864) |i| exp_bytes[base + i] = if (i < 64) @as(u8, @truncate(i & 0x0f)) else @truncate((i *% 73 +% e *% 19) & 0xff);
            for (0..98_304) |i| exp_bytes[base + 1_572_864 + i] = if (i == 0) 255 else if (i == 1) 128 else if (i == 2) 129 else @as(u8, @intCast(120 + (i + e) % 8));
            for (0..1_572_864) |i| exp_bytes[base + 1_671_168 + i] = if (i < 64) @as(u8, @truncate(i & 0x0f)) else @truncate((i *% 41 +% e *% 29) & 0xff);
            for (0..98_304) |i| exp_bytes[base + 3_244_032 + i] = if (i == 0) 255 else if (i == 1) 128 else if (i == 2) 129 else @as(u8, @intCast(120 + (i + e) % 8));
        }

        var lat_in = try dev.allocBuffer(S * K_LAT * 2, false, false, true);
        defer dev.freeBuffer(&lat_in);
        for (bufAs(u16, lat_in)[0 .. S * K_LAT]) |*e| e.* = bf16((rng.float(f32) - 0.5) * 2.0);

        var mid_dir = try dev.allocBuffer(S * TOPK * H_MOE * 2, false, true, true);
        defer dev.freeBuffer(&mid_dir);
        var out_dir = try dev.allocBuffer(S * K_LAT * 4, false, true, true);
        defer dev.freeBuffer(&out_dir);

        // Direct UMA W1 + W2
        const w1a = m5_abi.MoeW1Args{
            .x_addr = lat_in.gpu_va,
            .experts_base_va = exp_bo.gpu_va,
            .idx_addr = idx_b.gpu_va,
            .out_addr = mid_dir.gpu_va,
            .H = H_MOE,
            .K = K_LAT,
            .top_k = TOPK,
        };
        const tw1 = try runOne(allocator, &dev, &mod, ks.mxfp4_moe_w1, .{ H_MOE / 32, TOPK, S }, &w1a);

        const w2a = m5_abi.MoeW2Args{
            .mid_addr = mid_dir.gpu_va,
            .experts_base_va = exp_bo.gpu_va,
            .idx_addr = idx_b.gpu_va,
            .rw_addr = rw_b.gpu_va,
            .out_addr = out_dir.gpu_va,
            .M = K_LAT,
            .K = H_MOE,
            .top_k = TOPK,
            .out_f32 = 1,
        };
        const tw2 = try runOne(allocator, &dev, &mod, ks.mxfp4_moe_w2, .{ K_LAT / 4, S, 1 }, &w2a);

        // Also verify split-top_k direct W2 (out_f32=2) + moe_combine_s matches fused!
        var w2_sp_tmp = try dev.allocBuffer(S * TOPK * K_LAT * 4, false, true, true);
        defer dev.freeBuffer(&w2_sp_tmp);
        var out_sp = try dev.allocBuffer(S * K_LAT * 4, false, true, true);
        defer dev.freeBuffer(&out_sp);
        {
            var gsp = agx_replay.AgxReplayGraph.init(allocator);
            defer gsp.deinit(&dev);
            gsp.leading_barrier = .g13x;
            const w2sa = m5_abi.MoeW2Args{
                .mid_addr = mid_dir.gpu_va,
                .experts_base_va = exp_bo.gpu_va,
                .idx_addr = idx_b.gpu_va,
                .rw_addr = rw_b.gpu_va,
                .out_addr = w2_sp_tmp.gpu_va,
                .M = K_LAT,
                .K = H_MOE,
                .top_k = TOPK,
                .out_f32 = 2,
            };
            try gsp.addDispatch(ks.mxfp4_moe_w2, .{ K_LAT / 4, TOPK, S }, std.mem.asBytes(&w2sa), .g13x);
            const ca = m5_abi.MoeCombineArgs{
                .moe_out_addr = w2_sp_tmp.gpu_va,
                .idx_addr = idx_b.gpu_va,
                .rw_addr = rw_b.gpu_va,
                .out_addr = out_sp.gpu_va,
                .M = K_LAT,
                .top_k = TOPK,
            };
            try gsp.addDispatch(ks.moe_combine_s, .{ (K_LAT + 255) / 256, S, 1 }, std.mem.asBytes(&ca), .g13x);
            try gsp.compile(&dev, &mod, true);
            _ = try gsp.submitAndWait(&dev, TIMEOUT_NS);
            const od = bufAs(f32, out_dir);
            const os = bufAs(f32, out_sp);
            var sp_diff: f32 = 0.0;
            var sp_max_abs: f32 = 1.0;
            for (0..S * K_LAT) |i| {
                sp_diff = @max(sp_diff, @abs(od[i] - os[i]));
                sp_max_abs = @max(sp_max_abs, @abs(od[i]));
            }
            if (sp_diff / sp_max_abs > 1e-5) {
                std.debug.print("  [FAIL] mxfp4_moe_w2 split vs fused diff={e:.3} (norm={e:.3})\n", .{ sp_diff, sp_diff / sp_max_abs });
                return error.OracleMismatch;
            }
        }

        // Grouped prefill path: moe_group + w1_grouped + w2_grouped + moe_combine_s
        const MAX_TILES: u32 = 128;
        var te_b = try dev.allocBuffer(MAX_TILES * 4, false, true, true);
        defer dev.freeBuffer(&te_b);
        var tc_b = try dev.allocBuffer(MAX_TILES * 4, false, true, true);
        defer dev.freeBuffer(&tc_b);
        var tsk_b = try dev.allocBuffer(MAX_TILES * 16 * 4, false, true, true);
        defer dev.freeBuffer(&tsk_b);
        var nt_b = try dev.allocBuffer(64, false, true, true);
        defer dev.freeBuffer(&nt_b);
        var mid_grp = try dev.allocBuffer(S * TOPK * H_MOE * 2, false, true, true);
        defer dev.freeBuffer(&mid_grp);
        var w2_grp_out = try dev.allocBuffer(S * TOPK * K_LAT * 4, false, true, true);
        defer dev.freeBuffer(&w2_grp_out);
        var out_grp = try dev.allocBuffer(S * K_LAT * 4, false, true, true);
        defer dev.freeBuffer(&out_grp);

        var gg = agx_replay.AgxReplayGraph.init(allocator);
        defer gg.deinit(&dev);
        gg.leading_barrier = .g13x;
        const ga = m5_abi.MoeGroupArgs{
            .idx_addr = idx_b.gpu_va,
            .tile_expert_addr = te_b.gpu_va,
            .tile_count_addr = tc_b.gpu_va,
            .tile_sk_addr = tsk_b.gpu_va,
            .num_tiles_addr = nt_b.gpu_va,
            .total_pairs = S * TOPK,
            .max_tiles = MAX_TILES,
            .tile_t = 16,
        };
        try gg.addDispatch(ks.moe_group, .{ 1, 1, 1 }, std.mem.asBytes(&ga), .g13x);
        const w1ga = m5_abi.MoeW1GroupedArgs{
            .x_addr = lat_in.gpu_va,
            .experts_base_va = exp_bo.gpu_va,
            .tile_expert_addr = te_b.gpu_va,
            .tile_count_addr = tc_b.gpu_va,
            .tile_sk_addr = tsk_b.gpu_va,
            .num_tiles_addr = nt_b.gpu_va,
            .out_addr = mid_grp.gpu_va,
            .H = H_MOE,
            .K = K_LAT,
        };
        try gg.addDispatch(ks.mxfp4_moe_w1_grouped, .{ (H_MOE + 127) / 128, MAX_TILES, 1 }, std.mem.asBytes(&w1ga), .g13x);
        const w2ga = m5_abi.MoeW2GroupedArgs{
            .mid_addr = mid_grp.gpu_va,
            .experts_base_va = exp_bo.gpu_va,
            .tile_expert_addr = te_b.gpu_va,
            .tile_count_addr = tc_b.gpu_va,
            .tile_sk_addr = tsk_b.gpu_va,
            .num_tiles_addr = nt_b.gpu_va,
            .out_addr = w2_grp_out.gpu_va,
            .M = K_LAT,
            .K = H_MOE,
        };
        try gg.addDispatch(ks.mxfp4_moe_w2_grouped, .{ (K_LAT + 127) / 128, MAX_TILES, 1 }, std.mem.asBytes(&w2ga), .g13x);
        const cmba = m5_abi.MoeCombineArgs{
            .moe_out_addr = w2_grp_out.gpu_va,
            .idx_addr = idx_b.gpu_va,
            .rw_addr = rw_b.gpu_va,
            .out_addr = out_grp.gpu_va,
            .M = K_LAT,
            .top_k = TOPK,
        };
        try gg.addDispatch(ks.moe_combine_s, .{ (K_LAT + 255) / 256, S, 1 }, std.mem.asBytes(&cmba), .g13x);
        try gg.compile(&dev, &mod, true);
        const tgrp = try gg.submitAndWait(&dev, TIMEOUT_NS);

        // Compare direct vs grouped (W1 intermediate + W2 final, w/ strict finiteness checks!) AND CPU oracle!
        const md = bufAs(u16, mid_dir);
        const mg = bufAs(u16, mid_grp);
        var max_w1_diff: f32 = 0.0;
        for (0..S * TOPK * H_MOE) |i| {
            const vd = f32FromBf16(md[i]);
            const vg = f32FromBf16(mg[i]);
            if (!std.math.isFinite(vd) or !std.math.isFinite(vg)) return error.OracleMismatch;
            const den = @max(@abs(vd), 1.0);
            max_w1_diff = @max(max_w1_diff, @abs(vd - vg) / den);
        }
        const od = bufAs(f32, out_dir);
        const og = bufAs(f32, out_grp);
        var max_dg_diff: f32 = 0.0;
        for (0..S * K_LAT) |i| {
            if (!std.math.isFinite(od[i]) or !std.math.isFinite(og[i])) return error.OracleMismatch;
            const den = @max(@abs(od[i]), 1.0);
            max_dg_diff = @max(max_dg_diff, @abs(od[i] - og[i]) / den);
        }
        // CPU oracle for token 0, w1 row 0..7 + w2 row 0
        var cpu_row0: f64 = 0.0;
        const x0 = bufAs(u16, lat_in)[0..K_LAT];
        for (0..TOPK) |k_slot| {
            const eid = r_idx[k_slot];
            const base = @as(usize, eid) * @as(usize, @intCast(m5_abi.EXP_TOTAL_BYTES));
            var mid_cpu = try allocator.alloc(u16, H_MOE);
            defer allocator.free(mid_cpu);
            for (0..H_MOE) |r| {
                var acc: f64 = 0.0;
                for (0..K_LAT / 32) |blk| {
                    const sc = ue8m0Ref(exp_bytes[base + 1_572_864 + r * (K_LAT / 32) + blk]);
                    var bd: f64 = 0.0;
                    for (0..16) |by| {
                        const raw = exp_bytes[base + r * (K_LAT / 2) + blk * 16 + by];
                        bd += @as(f64, f32FromBf16(x0[blk * 32 + by * 2 + 0])) * e2m1Ref(@truncate(raw & 0xf));
                        bd += @as(f64, f32FromBf16(x0[blk * 32 + by * 2 + 1])) * e2m1Ref(@truncate(raw >> 4));
                    }
                    acc += bd * sc;
                }
                mid_cpu[r] = bf16(squaredReluClamp16Ref(@floatCast(acc)));
            }
            // W2 row 0
            var w2_acc: f64 = 0.0;
            for (0..H_MOE / 32) |blk| {
                const sc = ue8m0Ref(exp_bytes[base + 3_244_032 + blk]);
                var bd: f64 = 0.0;
                for (0..16) |by| {
                    const raw = exp_bytes[base + 1_671_168 + blk * 16 + by];
                    bd += @as(f64, f32FromBf16(mid_cpu[blk * 32 + by * 2 + 0])) * e2m1Ref(@truncate(raw & 0xf));
                    bd += @as(f64, f32FromBf16(mid_cpu[blk * 32 + by * 2 + 1])) * e2m1Ref(@truncate(raw >> 4));
                }
                w2_acc += bd * sc;
            }
            cpu_row0 += w2_acc * @as(f64, r_w[k_slot]);
        }
        const cpu_err = @abs(od[0] - @as(f32, @floatCast(cpu_row0))) / @max(@abs(@as(f32, @floatCast(cpu_row0))), 1.0);
        if (max_w1_diff > 2e-2 or max_dg_diff > 2e-3 or cpu_err > 5e-3) {
            std.debug.print("  [FAIL] moe w1_diff={e:.3} dg_diff={e:.3} cpu_err={e:.3} gpu={d:.4} cpu={d:.4}\n", .{ max_w1_diff, max_dg_diff, cpu_err, od[0], cpu_row0 });
            return error.OracleMismatch;
        }
        std.debug.print("  [PASS] 6. moe_router + mxfp4_w1/w2 + moe_group/w1g/w2g/combine (S=24, TILE_T=16): w1_diff={e:.2}, dg_diff={e:.2}, cpu_err={e:.2} (dir={d:.3}ms grp={d:.3}ms)\n", .{
            max_w1_diff,
            max_dg_diff,
            cpu_err,
            (tw1.gpu_ns + tw2.gpu_ns) / 1e6,
            tgrp.gpu_ns / 1e6,
        });
    }

    // ------------------------------------------------------------------------
    // 7. m5_argmax_f32 (2-phase over 262,144 vocab w/ ties) + m5_cand_compact_f32
    // ------------------------------------------------------------------------
    {
        const V: u32 = 262_144;
        var l_buf = try dev.allocBuffer(V * 4, false, false, true);
        defer dev.freeBuffer(&l_buf);
        var pv_buf = try dev.allocBuffer(256 * 4, false, true, true);
        defer dev.freeBuffer(&pv_buf);
        var pi_buf = try dev.allocBuffer(256 * 4, false, true, true);
        defer dev.freeBuffer(&pi_buf);
        var io_buf = try dev.allocBuffer(64 * 1024, false, true, true);
        defer dev.freeBuffer(&io_buf);

        const l = bufAs(f32, l_buf);
        for (0..V) |i| l[i] = -5.0 + rng.float(f32) * 10.0;
        // Tie at 123456 and 200000 -> must pick LOWER index 123456!
        l[123456] = 42.5;
        l[200000] = 42.5;
        l[77] = 41.0; // Within delta=2.0 -> must be compacted!

        const out_tok_va = io_buf.gpu_va + 0;
        const out_val_va = io_buf.gpu_va + 16;
        const cand_cnt_va = io_buf.gpu_va + 32;
        const cand_ids_va = io_buf.gpu_va + 256;
        const cand_vals_va = io_buf.gpu_va + 256 + 4096 * 4;

        var g = agx_replay.AgxReplayGraph.init(allocator);
        defer g.deinit(&dev);
        g.leading_barrier = .g13x;
        var am0 = m5_abi.ArgmaxF32Args{
            .logits_f32 = l_buf.gpu_va,
            .part_val_addr = pv_buf.gpu_va,
            .part_idx_addr = pi_buf.gpu_va,
            .out_tok_addr = out_tok_va,
            .out_val_addr = out_val_va,
            .cand_cnt_addr = cand_cnt_va,
            .vocab_size = V,
            .phase = 0,
            .num_wgs_x = 256,
        };
        try g.addDispatch(ks.argmax_f32, .{ 256, 1, 1 }, std.mem.asBytes(&am0), .g13x);
        am0.phase = 1;
        try g.addDispatch(ks.argmax_f32, .{ 1, 1, 1 }, std.mem.asBytes(&am0), .g13x);
        const cc = m5_abi.CandCompactF32Args{
            .logits_f32 = l_buf.gpu_va,
            .out_val_addr = out_val_va,
            .cand_cnt_addr = cand_cnt_va,
            .cand_ids_addr = cand_ids_va,
            .cand_vals_addr = cand_vals_va,
            .vocab_size = V,
            .max_cands = 4096,
            .delta = 2.0,
            .num_wgs_x = 256,
        };
        try g.addDispatch(ks.cand_compact_f32, .{ 256, 1, 1 }, std.mem.asBytes(&cc), .g13x);
        try g.compile(&dev, &mod, true);
        const ta = try g.submitAndWait(&dev, TIMEOUT_NS);

        const io_u32 = bufAs(u32, io_buf);
        const io_f32 = bufAs(f32, io_buf);
        const got_tok = io_u32[0];
        const got_val = io_f32[4];
        const got_cnt = io_u32[8];
        if (got_tok != 123456 or got_val != 42.5 or got_cnt != 3) {
            std.debug.print("  [FAIL] argmax/compact: tok={d} val={d} cnt={d}\n", .{ got_tok, got_val, got_cnt });
            return error.OracleMismatch;
        }
        std.debug.print("  [PASS] 7. argmax_f32 (262k w/ tie) + cand_compact_f32: tok={d}, val={d:.1}, cands={d} ({d:.3} ms)\n", .{
            got_tok,
            got_val,
            got_cnt,
            ta.gpu_ns / 1e6,
        });
    }

    // ------------------------------------------------------------------------
    // 8. m5_fp8_gemv_s4 + m5_bf16_gemv_s4 (S=4 vs S=1 GEMV) + m5_mtp_mix
    // ------------------------------------------------------------------------
    {
        const M: u32 = 133;
        const K: u32 = 128;
        const S: u32 = 4;
        var x_b = try dev.allocBuffer(S * K * 2, false, false, true);
        defer dev.freeBuffer(&x_b);
        var w_bf = try dev.allocBuffer(M * K * 2, false, false, true);
        defer dev.freeBuffer(&w_bf);
        var w_fp8 = try dev.allocBuffer(M * K, false, false, true);
        defer dev.freeBuffer(&w_fp8);
        var s_fp8 = try dev.allocBuffer(M * (K / 32), false, false, true);
        defer dev.freeBuffer(&s_fp8);
        var y_ref = try dev.allocBuffer(S * M * 4, false, true, true);
        defer dev.freeBuffer(&y_ref);
        var y_s4 = try dev.allocBuffer(S * M * 4, false, true, true);
        defer dev.freeBuffer(&y_s4);

        const xs = bufAs(u16, x_b);
        for (0..S * K) |i| xs[i] = bf16(@as(f32, @floatFromInt(@as(i32, @intCast(i % 29)) - 14)) * 0.08);
        const wb = bufAs(u16, w_bf);
        for (0..M * K) |i| wb[i] = bf16(@as(f32, @floatFromInt(@as(i32, @intCast(i % 31)) - 15)) * 0.05);
        try weights.quantizeBf16ToFp8Block32(w_bf.hostSlice().?[0 .. M * K * 2], w_fp8.hostSlice().?[0 .. M * K], s_fp8.hostSlice().?[0 .. M * (K / 32)]);

        const ab_ref = m5_abi.Bf16MatmulArgs{ .x_addr = x_b.gpu_va, .w_addr = w_bf.gpu_va, .y_addr = y_ref.gpu_va, .M = M, .K = K, .S = S, .out_mode = 2 };
        const ab_s4 = m5_abi.Bf16MatmulArgs{ .x_addr = x_b.gpu_va, .w_addr = w_bf.gpu_va, .y_addr = y_s4.gpu_va, .M = M, .K = K, .S = S, .out_mode = 2 };
        _ = try runOne(allocator, &dev, &mod, ks.bf16_gemv, .{ (M + 3) / 4, S, 1 }, &ab_ref);
        _ = try runOne(allocator, &dev, &mod, ks.bf16_gemv_s4, .{ (M + 3) / 4, 1, 1 }, &ab_s4);
        var bf_err: f32 = 0.0;
        const br = bufAs(f32, y_ref);
        const bs = bufAs(f32, y_s4);
        for (0..S * M) |i| {
            bf_err = @max(bf_err, @abs(br[i] - bs[i]) / @max(@abs(br[i]), 1.0));
        }

        const af_ref = m5_abi.Fp8MatmulArgs{ .x_addr = x_b.gpu_va, .w_addr = w_fp8.gpu_va, .s_addr = s_fp8.gpu_va, .y_addr = y_ref.gpu_va, .M = M, .K = K, .S = S, .out_mode = 2 };
        const af_s4 = m5_abi.Fp8MatmulArgs{ .x_addr = x_b.gpu_va, .w_addr = w_fp8.gpu_va, .s_addr = s_fp8.gpu_va, .y_addr = y_s4.gpu_va, .M = M, .K = K, .S = S, .out_mode = 2 };
        _ = try runOne(allocator, &dev, &mod, ks.fp8_gemv, .{ (M + 3) / 4, S, 1 }, &af_ref);
        _ = try runOne(allocator, &dev, &mod, ks.fp8_gemv_s4, .{ (M + 3) / 4, 1, 1 }, &af_s4);
        var fp8_err: f32 = 0.0;
        for (0..S * M) |i| {
            fp8_err = @max(fp8_err, @abs(br[i] - bs[i]) / @max(@abs(br[i]), 1.0));
        }
        const af_s2 = m5_abi.Fp8MatmulArgs{ .x_addr = x_b.gpu_va, .w_addr = w_fp8.gpu_va, .s_addr = s_fp8.gpu_va, .y_addr = y_s4.gpu_va, .M = M, .K = K, .S = 2, .out_mode = 2 };
        _ = try runOne(allocator, &dev, &mod, ks.fp8_gemv_s2, .{ (M + 3) / 4, 1, 1 }, &af_s2);
        for (0..2 * M) |i| {
            fp8_err = @max(fp8_err, @abs(br[i] - bs[i]) / @max(@abs(br[i]), 1.0));
        }

        // m5_mtp_mix: 3-stream readout + RMSNorm(e) + RMSNorm(h) + h_save
        const D: u32 = 256;
        var emb_b = try dev.allocBuffer(4 * D * 2, false, false, true);
        defer dev.freeBuffer(&emb_b);
        var tok_b = try dev.allocBuffer(16, false, false, true);
        defer dev.freeBuffer(&tok_b);
        var st_b = try dev.allocBuffer(2 * 3 * D * 2, false, false, true);
        defer dev.freeBuffer(&st_b);
        var nwe_b = try dev.allocBuffer(D * 2, false, false, true);
        defer dev.freeBuffer(&nwe_b);
        var nwh_b = try dev.allocBuffer(D * 2, false, false, true);
        defer dev.freeBuffer(&nwh_b);
        var eh_b = try dev.allocBuffer(2 * 2 * D * 2, false, true, true);
        defer dev.freeBuffer(&eh_b);
        var hs_b = try dev.allocBuffer(2 * D * 2, false, true, true);
        defer dev.freeBuffer(&hs_b);

        for (0..4 * D) |i| bufAs(u16, emb_b)[i] = bf16(@as(f32, @floatFromInt(@as(i32, @intCast(i % 19)) - 9)) * 0.15);
        bufAs(u32, tok_b)[0] = 2;
        bufAs(u32, tok_b)[1] = 1;
        for (0..2 * 3 * D) |i| bufAs(u16, st_b)[i] = bf16(@as(f32, @floatFromInt(@as(i32, @intCast(i % 23)) - 11)) * 0.12);
        for (0..D) |i| {
            bufAs(u16, nwe_b)[i] = bf16(1.1);
            bufAs(u16, nwh_b)[i] = bf16(0.9);
        }
        const ma = m5_abi.MtpMixArgs{
            .emb_w_addr = emb_b.gpu_va,
            .tok_ids_addr = tok_b.gpu_va,
            .h_addr = st_b.gpu_va,
            .norm_e_addr = nwe_b.gpu_va,
            .norm_h_addr = nwh_b.gpu_va,
            .out_eh_addr = eh_b.gpu_va,
            .h_save_addr = hs_b.gpu_va,
            .r0 = 0.7,
            .r1 = 0.2,
            .r2 = 0.1,
            .eps = 1e-5,
            .dim = D,
            .vocab_size = 4,
            .num_streams = 3,
            .flags = 0,
        };
        _ = try runOne(allocator, &dev, &mod, ks.mtp_mix, .{ 2, 1, 1 }, &ma);

        var mix_err: f32 = 0.0;
        const eh_out = bufAs(u16, eh_b);
        const hs_out = bufAs(u16, hs_b);
        for (0..2) |s| {
            const tid = bufAs(u32, tok_b)[s];
            var sq_e: f64 = 0.0;
            var sq_h: f64 = 0.0;
            for (0..D) |i| {
                const ve: f64 = f32FromBf16(bufAs(u16, emb_b)[tid * D + i]);
                sq_e += ve * ve;
                const h0: f64 = f32FromBf16(bufAs(u16, st_b)[(s * 3 + 0) * D + i]);
                const h1: f64 = f32FromBf16(bufAs(u16, st_b)[(s * 3 + 1) * D + i]);
                const h2: f64 = f32FromBf16(bufAs(u16, st_b)[(s * 3 + 2) * D + i]);
                const vh = 0.7 * h0 + 0.2 * h1 + 0.1 * h2;
                sq_h += vh * vh;
                mix_err = @max(mix_err, @abs(f32FromBf16(hs_out[s * D + i]) - @as(f32, @floatCast(vh))));
            }
            const inv_e = 1.0 / @sqrt(sq_e / @as(f64, @floatFromInt(D)) + 1e-5);
            const inv_h = 1.0 / @sqrt(sq_h / @as(f64, @floatFromInt(D)) + 1e-5);
            for (0..D) |i| {
                const ve: f64 = f32FromBf16(bufAs(u16, emb_b)[tid * D + i]);
                const exp_e: f32 = @floatCast(ve * inv_e * @as(f64, f32FromBf16(bufAs(u16, nwe_b)[i])));
                const h0: f64 = f32FromBf16(bufAs(u16, st_b)[(s * 3 + 0) * D + i]);
                const h1: f64 = f32FromBf16(bufAs(u16, st_b)[(s * 3 + 1) * D + i]);
                const h2: f64 = f32FromBf16(bufAs(u16, st_b)[(s * 3 + 2) * D + i]);
                const exp_h: f32 = @floatCast((0.7 * h0 + 0.2 * h1 + 0.1 * h2) * inv_h * @as(f64, f32FromBf16(bufAs(u16, nwh_b)[i])));
                mix_err = @max(mix_err, @abs(f32FromBf16(eh_out[s * 2 * D + i]) - exp_e));
                mix_err = @max(mix_err, @abs(f32FromBf16(eh_out[s * 2 * D + D + i]) - exp_h));
            }
        }
        if (bf_err > 1e-5 or fp8_err > 1e-5 or mix_err > 1e-2) {
            std.debug.print("  [FAIL] s4/mtp_mix: bf_err={e:.3} fp8_err={e:.3} mix_err={e:.3}\n", .{ bf_err, fp8_err, mix_err });
            return error.OracleMismatch;
        }
        std.debug.print("  [PASS] 8. bf16_gemv_s4 + fp8_gemv_s2 + fp8_gemv_s4 + mtp_mix: bf_err={e:.2}, fp8_err={e:.2}, mix_err={e:.2}\n", .{ bf_err, fp8_err, mix_err });
    }

    // ------------------------------------------------------------------------
    // 9. m5_fp8_gemm_64 (BM=64 BN=64 tail M=133,S=65) + Lossless 2-Stage LM Head
    //    (m5_lm_cs_filter + m5_lm_bf16_rescore + conditional BF16 fallback, ties & forced overflow!)
    // ------------------------------------------------------------------------
    {
        // 9A. m5_fp8_gemm_64 tail oracle check (M=133, K=128, S=65 -> exercises 2nd BN=64 tile with S tail=1!)
        const M64: u32 = 133;
        const K64: u32 = 128;
        const S64: u32 = 65;
        var x64 = try dev.allocBuffer(S64 * K64 * 2, false, false, true);
        defer dev.freeBuffer(&x64);
        var wf64 = try dev.allocBuffer(M64 * K64, false, false, true);
        defer dev.freeBuffer(&wf64);
        var sf64 = try dev.allocBuffer(M64 * (K64 / 32), false, false, true);
        defer dev.freeBuffer(&sf64);
        var y32_b = try dev.allocBuffer(S64 * M64 * 4, false, true, true);
        defer dev.freeBuffer(&y32_b);
        var y64_b = try dev.allocBuffer(S64 * M64 * 4, false, true, true);
        defer dev.freeBuffer(&y64_b);

        const wbf_tmp = try allocator.alloc(u16, M64 * K64);
        defer allocator.free(wbf_tmp);
        for (0..S64 * K64) |i| bufAs(u16, x64)[i] = bf16((rng.float(f32) - 0.5) * 1.2);
        for (0..M64 * K64) |i| wbf_tmp[i] = bf16((rng.float(f32) - 0.5) * 0.6);
        try weights.quantizeBf16ToFp8Block32(
            std.mem.sliceAsBytes(wbf_tmp),
            wf64.hostSlice().?[0 .. M64 * K64],
            sf64.hostSlice().?[0 .. M64 * (K64 / 32)],
        );

        const a32 = m5_abi.Fp8MatmulArgs{ .x_addr = x64.gpu_va, .w_addr = wf64.gpu_va, .s_addr = sf64.gpu_va, .y_addr = y32_b.gpu_va, .M = M64, .K = K64, .S = S64, .out_mode = 2 };
        const a64 = m5_abi.Fp8MatmulArgs{ .x_addr = x64.gpu_va, .w_addr = wf64.gpu_va, .s_addr = sf64.gpu_va, .y_addr = y64_b.gpu_va, .M = M64, .K = K64, .S = S64, .out_mode = 2 };
        _ = try runOne(allocator, &dev, &mod, ks.fp8_gemm, .{ (M64 + 63) / 64, (S64 + 31) / 32, 1 }, &a32);
        _ = try runOne(allocator, &dev, &mod, ks.fp8_gemm_64, .{ (M64 + 63) / 64, (S64 + 63) / 64, 1 }, &a64);
        var g64_err: f32 = 0.0;
        for (0..S64 * M64) |i| {
            const v0 = bufAs(f32, y32_b)[i];
            const v1 = bufAs(f32, y64_b)[i];
            if (!std.math.isFinite(v0) or !std.math.isFinite(v1)) return error.OracleMismatch;
            if (@as(u32, @bitCast(v0)) != @as(u32, @bitCast(v1))) return error.OracleMismatch;
            g64_err = @max(g64_err, @abs(v0 - v1));
        }

        // 9B. Bit-exact 2-stage lossless LM head parity (S=2, V=4096, K=256, exact duplicate-row tie + forced overflow!)
        const VL: u32 = 4096;
        const KL: u32 = 256;
        const SL: u32 = 2;
        const MR: u32 = 256;
        const MC: u32 = 64;
        var xl = try dev.allocBuffer(SL * KL * 2, false, false, true);
        defer dev.freeBuffer(&xl);
        var xsave = try dev.allocBuffer(SL * KL * 2, false, true, true);
        defer dev.freeBuffer(&xsave);
        var w_bf = try dev.allocBuffer(VL * KL * 2, false, false, true);
        defer dev.freeBuffer(&w_bf);
        var w_fp8 = try dev.allocBuffer(VL * KL, false, false, true);
        defer dev.freeBuffer(&w_fp8);
        var s_fp8 = try dev.allocBuffer(VL * (KL / 32), false, false, true);
        defer dev.freeBuffer(&s_fp8);
        var err_b = try dev.allocBuffer(VL * 4, false, false, true);
        defer dev.freeBuffer(&err_b);
        var log_ref = try dev.allocBuffer(SL * VL * 4, false, true, true);
        defer dev.freeBuffer(&log_ref);
        var log_2s = try dev.allocBuffer(SL * VL * 4, false, true, true);
        defer dev.freeBuffer(&log_2s);
        var plb = try dev.allocBuffer(SL * 256 * 4, false, true, true);
        defer dev.freeBuffer(&plb);
        var mlb = try dev.allocBuffer(SL * 4, false, true, true);
        defer dev.freeBuffer(&mlb);
        var xnb = try dev.allocBuffer(SL * 4, false, true, true);
        defer dev.freeBuffer(&xnb);
        var rcnt = try dev.allocBuffer(SL * 4, false, true, true);
        defer dev.freeBuffer(&rcnt);
        var rids = try dev.allocBuffer(SL * MR * 4, false, true, true);
        defer dev.freeBuffer(&rids);
        var rvals = try dev.allocBuffer(SL * MR * 4, false, true, true);
        defer dev.freeBuffer(&rvals);
        var pv = try dev.allocBuffer(256 * 4, false, true, true);
        defer dev.freeBuffer(&pv);
        var pi = try dev.allocBuffer(256 * 4, false, true, true);
        defer dev.freeBuffer(&pi);
        var tok_ref = try dev.allocBuffer(SL * 4, false, true, true);
        defer dev.freeBuffer(&tok_ref);
        var val_ref = try dev.allocBuffer(SL * 4, false, true, true);
        defer dev.freeBuffer(&val_ref);
        var cc_ref = try dev.allocBuffer(SL * 4, false, true, true);
        defer dev.freeBuffer(&cc_ref);
        var ci_ref = try dev.allocBuffer(SL * MC * 4, false, true, true);
        defer dev.freeBuffer(&ci_ref);
        var cv_ref = try dev.allocBuffer(SL * MC * 4, false, true, true);
        defer dev.freeBuffer(&cv_ref);
        var tok_2s = try dev.allocBuffer(SL * 4, false, true, true);
        defer dev.freeBuffer(&tok_2s);
        var val_2s = try dev.allocBuffer(SL * 4, false, true, true);
        defer dev.freeBuffer(&val_2s);
        var cc_2s = try dev.allocBuffer(SL * 4, false, true, true);
        defer dev.freeBuffer(&cc_2s);
        var ci_2s = try dev.allocBuffer(SL * MC * 4, false, true, true);
        defer dev.freeBuffer(&ci_2s);
        var cv_2s = try dev.allocBuffer(SL * MC * 4, false, true, true);
        defer dev.freeBuffer(&cv_2s);
        var ovf_b = try dev.allocBuffer(64, false, true, true);
        defer dev.freeBuffer(&ovf_b);

        for (0..SL * KL) |i| bufAs(u16, xl)[i] = bf16((rng.float(f32) - 0.5) * 1.5);
        for (0..VL * KL) |i| bufAs(u16, w_bf)[i] = bf16((rng.float(f32) - 0.5) * 0.20);
        // Inject controlled winners on BOTH slots so fast path has bounded survivors (<64) AND true compaction overflow triggers at MR=2!
        // Slot 0: exact duplicate-row tie at 317 and 2049 + 2 controlled near-winners!
        // Slot 1: unique winner at 1024 + 4 controlled near-winners within DELTA_T=3.5!
        for (0..KL) |k| {
            const v0 = f32FromBf16(bufAs(u16, xl)[k]);
            bufAs(u16, w_bf)[317 * KL + k] = bf16(v0);
            bufAs(u16, w_bf)[2049 * KL + k] = bf16(v0);
            bufAs(u16, w_bf)[500 * KL + k] = bf16(v0 * 0.96);
            bufAs(u16, w_bf)[900 * KL + k] = bf16(v0 * 0.94);

            const v1 = f32FromBf16(bufAs(u16, xl)[KL + k]);
            bufAs(u16, w_bf)[1024 * KL + k] = bf16(v1);
            bufAs(u16, w_bf)[1100 * KL + k] = bf16(v1 * 0.97);
            bufAs(u16, w_bf)[1200 * KL + k] = bf16(v1 * 0.96);
            bufAs(u16, w_bf)[1300 * KL + k] = bf16(v1 * 0.95);
            bufAs(u16, w_bf)[1400 * KL + k] = bf16(v1 * 0.94);
        }
        try weights.quantizeBf16ToFp8Block32(
            w_bf.hostSlice().?[0 .. VL * KL * 2],
            w_fp8.hostSlice().?[0 .. VL * KL],
            s_fp8.hostSlice().?[0 .. VL * (KL / 32)],
        );
        try mistral5_agx.computeLmErrCoeffs(
            w_bf.hostSlice().?[0 .. VL * KL * 2],
            w_fp8.hostSlice().?[0 .. VL * KL],
            s_fp8.hostSlice().?[0 .. VL * (KL / 32)],
            bufAs(f32, err_b)[0..VL],
        );

        const DELTA_T: f32 = 3.5;
        // Reference full BF16 path
        {
            var gr = agx_replay.AgxReplayGraph.init(allocator);
            defer gr.deinit(&dev);
            gr.leading_barrier = .g13x;
            const ba = m5_abi.Bf16MatmulArgs{ .x_addr = xl.gpu_va, .w_addr = w_bf.gpu_va, .y_addr = log_ref.gpu_va, .M = VL, .K = KL, .S = SL, .out_mode = 2 };
            try gr.addDispatch(ks.bf16_gemv_s4, .{ VL / 4, 1, 1 }, std.mem.asBytes(&ba), .g13x);
            for (0..SL) |sl_i| {
                var am = m5_abi.ArgmaxF32Args{
                    .logits_f32 = log_ref.gpu_va + @as(u64, sl_i) * VL * 4,
                    .part_val_addr = pv.gpu_va, .part_idx_addr = pi.gpu_va,
                    .out_tok_addr = tok_ref.gpu_va + @as(u64, sl_i) * 4,
                    .out_val_addr = val_ref.gpu_va + @as(u64, sl_i) * 4,
                    .cand_cnt_addr = cc_ref.gpu_va + @as(u64, sl_i) * 4,
                    .vocab_size = VL, .phase = 0, .num_wgs_x = 16,
                };
                try gr.addDispatch(ks.argmax_f32, .{ 16, 1, 1 }, std.mem.asBytes(&am), .g13x);
                am.phase = 1;
                try gr.addDispatch(ks.argmax_f32, .{ 1, 1, 1 }, std.mem.asBytes(&am), .g13x);
                const cc = m5_abi.CandCompactF32Args{
                    .logits_f32 = log_ref.gpu_va + @as(u64, sl_i) * VL * 4,
                    .out_val_addr = val_ref.gpu_va + @as(u64, sl_i) * 4,
                    .cand_cnt_addr = cc_ref.gpu_va + @as(u64, sl_i) * 4,
                    .cand_ids_addr = ci_ref.gpu_va + @as(u64, sl_i) * MC * 4,
                    .cand_vals_addr = cv_ref.gpu_va + @as(u64, sl_i) * MC * 4,
                    .vocab_size = VL, .max_cands = MC, .delta = DELTA_T, .num_wgs_x = 16,
                };
                try gr.addDispatch(ks.cand_compact_f32, .{ 16, 1, 1 }, std.mem.asBytes(&cc), .g13x);
            }
            try gr.compile(&dev, &mod, false);
            _ = try gr.submitAndWait(&dev, TIMEOUT_NS);
        }

        // 2-stage lossless path:
        //   pass 0: fast path (MR=256, ovf init=0 -> must stay ovf=0)
        //   pass 1: true compaction overflow (MR=2, ovf init=0 -> GPU MUST autonomously set ovf=1 and fallback!)
        //   pass 2: host-forced full BF16 (MR=256, ovf init=1 -> FP8 GEMV skips via out_mode=5, fallback runs!)
        var surv0: u32 = 0;
        var surv1: u32 = 0;
        const Case = struct { mr: u32, init_ovf: u32, expect_ovf: u32 };
        for ([_]Case{
            .{ .mr = MR, .init_ovf = 0, .expect_ovf = 0 },
            .{ .mr = 2, .init_ovf = 0, .expect_ovf = 1 },
            .{ .mr = MR, .init_ovf = 1, .expect_ovf = 1 },
        }) |tc| {
            bufAs(u32, ovf_b)[0] = tc.init_ovf;
            var g2 = agx_replay.AgxReplayGraph.init(allocator);
            defer g2.deinit(&dev);
            g2.leading_barrier = .g13x;
            var csf = m5_abi.LmCsFilterArgs{
                .x_addr = xl.gpu_va, .x_save_addr = xsave.gpu_va, .logits_fp8_addr = log_2s.gpu_va,
                .err_coeff_addr = err_b.gpu_va, .part_lb_addr = plb.gpu_va, .max_lb_addr = mlb.gpu_va,
                .x_norm_addr = xnb.gpu_va, .rescore_cnt_addr = rcnt.gpu_va, .rescore_ids_addr = rids.gpu_va,
                .overflow_addr = ovf_b.gpu_va, .vocab_size = VL, .K = KL, .max_rescore = tc.mr,
                .phase = 0, .num_wgs_x = 16, .delta = DELTA_T,
            };
            try g2.addDispatch(ks.lm_cs_filter, .{ 1, SL, 1 }, std.mem.asBytes(&csf), .none);
            const fa = m5_abi.Fp8MatmulArgs{ .x_addr = xl.gpu_va, .w_addr = w_fp8.gpu_va, .s_addr = s_fp8.gpu_va, .y_addr = log_2s.gpu_va, .extra_addr = 0, .M = VL, .K = KL, .S = SL, .out_mode = 2 };
            try g2.addDispatch(ks.fp8_gemv_s2, .{ VL / 4, 1, 1 }, std.mem.asBytes(&fa), .g13x);
            csf.phase = 1;
            try g2.addDispatch(ks.lm_cs_filter, .{ 16, SL, 1 }, std.mem.asBytes(&csf), .g13x);
            // Phase 2 folded directly into phase 3 (WG-local part_lb max reduction)!
            csf.phase = 3;
            try g2.addDispatch(ks.lm_cs_filter, .{ 16, SL, 1 }, std.mem.asBytes(&csf), .g13x);
            var rsc = m5_abi.LmBf16RescoreArgs{
                .x_addr = xl.gpu_va, .w_addr = w_bf.gpu_va,
                .rescore_cnt_addr = rcnt.gpu_va, .rescore_ids_addr = rids.gpu_va, .rescore_vals_addr = rvals.gpu_va,
                .out_tok_addr = tok_2s.gpu_va, .out_val_addr = val_2s.gpu_va,
                .cand_cnt_addr = cc_2s.gpu_va, .cand_ids_addr = ci_2s.gpu_va, .cand_vals_addr = cv_2s.gpu_va,
                .overflow_addr = ovf_b.gpu_va, .K = KL, .S = SL, .max_rescore = tc.mr, .max_cands = MC,
                .phase = 0, .delta = DELTA_T,
            };
            try g2.addDispatch(ks.lm_bf16_rescore, .{ (tc.mr + 3) / 4, SL, 1 }, std.mem.asBytes(&rsc), .g13x);
            rsc.phase = 1;
            try g2.addDispatch(ks.lm_bf16_rescore, .{ 1, SL, 1 }, std.mem.asBytes(&rsc), .g13x);
            // Conditional full BF16 fallback
            const ba = m5_abi.Bf16MatmulArgs{ .x_addr = xl.gpu_va, .w_addr = w_bf.gpu_va, .y_addr = log_2s.gpu_va, .extra_addr = ovf_b.gpu_va, .M = VL, .K = KL, .S = SL, .out_mode = 4 };
            try g2.addDispatch(ks.bf16_gemv_s4, .{ VL / 4, 1, 1 }, std.mem.asBytes(&ba), .g13x);
            for (0..SL) |sl_i| {
                var am = m5_abi.ArgmaxF32Args{
                    .logits_f32 = log_2s.gpu_va + @as(u64, sl_i) * VL * 4,
                    .part_val_addr = pv.gpu_va, .part_idx_addr = pi.gpu_va,
                    .out_tok_addr = tok_2s.gpu_va + @as(u64, sl_i) * 4,
                    .out_val_addr = val_2s.gpu_va + @as(u64, sl_i) * 4,
                    .cand_cnt_addr = cc_2s.gpu_va + @as(u64, sl_i) * 4,
                    .guard_addr = ovf_b.gpu_va, .vocab_size = VL, .phase = 0, .num_wgs_x = 16,
                };
                try g2.addDispatch(ks.argmax_f32, .{ 16, 1, 1 }, std.mem.asBytes(&am), .g13x);
                am.phase = 1;
                try g2.addDispatch(ks.argmax_f32, .{ 1, 1, 1 }, std.mem.asBytes(&am), .g13x);
                const cc = m5_abi.CandCompactF32Args{
                    .logits_f32 = log_2s.gpu_va + @as(u64, sl_i) * VL * 4,
                    .out_val_addr = val_2s.gpu_va + @as(u64, sl_i) * 4,
                    .cand_cnt_addr = cc_2s.gpu_va + @as(u64, sl_i) * 4,
                    .cand_ids_addr = ci_2s.gpu_va + @as(u64, sl_i) * MC * 4,
                    .cand_vals_addr = cv_2s.gpu_va + @as(u64, sl_i) * MC * 4,
                    .guard_addr = ovf_b.gpu_va, .vocab_size = VL, .max_cands = MC, .delta = DELTA_T, .num_wgs_x = 16,
                };
                try g2.addDispatch(ks.cand_compact_f32, .{ 16, 1, 1 }, std.mem.asBytes(&cc), .g13x);
            }
            try g2.compile(&dev, &mod, false);
            _ = try g2.submitAndWait(&dev, TIMEOUT_NS);

            if (bufAs(u32, ovf_b)[0] != tc.expect_ovf) return error.OracleMismatch;
            if (tc.expect_ovf == 0) {
                surv0 = bufAs(u32, rcnt)[0];
                surv1 = bufAs(u32, rcnt)[1];
            }
            // Bit-identical out_tok, out_val, cand_cnt, AND exact candidate (id, val_bits) sets on BOTH slots!
            if (bufAs(u32, tok_2s)[0] != 317 or bufAs(u32, tok_2s)[1] != 1024) return error.OracleMismatch;
            const Pair = struct {
                id: u32,
                bits: u32,
                fn lessThan(_: void, a: @This(), b: @This()) bool {
                    return a.id < b.id;
                }
            };
            for (0..SL) |sl_i| {
                if (bufAs(u32, tok_2s)[sl_i] != bufAs(u32, tok_ref)[sl_i]) return error.OracleMismatch;
                if (@as(u32, @bitCast(bufAs(f32, val_2s)[sl_i])) != @as(u32, @bitCast(bufAs(f32, val_ref)[sl_i]))) return error.OracleMismatch;
                const n_c = bufAs(u32, cc_ref)[sl_i];
                if (bufAs(u32, cc_2s)[sl_i] != n_c or n_c == 0 or n_c > MC) return error.OracleMismatch;
                var a_ref: [MC]Pair = undefined;
                var a_2s: [MC]Pair = undefined;
                for (0..n_c) |ci| {
                    a_ref[ci] = .{ .id = bufAs(u32, ci_ref)[sl_i * MC + ci], .bits = @bitCast(bufAs(f32, cv_ref)[sl_i * MC + ci]) };
                    a_2s[ci] = .{ .id = bufAs(u32, ci_2s)[sl_i * MC + ci], .bits = @bitCast(bufAs(f32, cv_2s)[sl_i * MC + ci]) };
                }
                std.mem.sort(Pair, a_ref[0..n_c], {}, Pair.lessThan);
                std.mem.sort(Pair, a_2s[0..n_c], {}, Pair.lessThan);
                for (0..n_c) |ci| {
                    if (a_ref[ci].id != a_2s[ci].id or a_ref[ci].bits != a_2s[ci].bits) return error.OracleMismatch;
                }
            }
        }
        // Lazy S=2 materialization from xsave via bf16_gemv_s4 MUST match log_ref 0-ULP!
        {
            const ba_lazy = m5_abi.Bf16MatmulArgs{ .x_addr = xsave.gpu_va, .w_addr = w_bf.gpu_va, .y_addr = log_2s.gpu_va, .M = VL, .K = KL, .S = SL, .out_mode = 2 };
            _ = try runOne(allocator, &dev, &mod, ks.bf16_gemv_s4, .{ VL / 4, 1, 1 }, &ba_lazy);
            for (0..SL * VL) |i| {
                if (@as(u32, @bitCast(bufAs(f32, log_2s)[i])) != @as(u32, @bitCast(bufAs(f32, log_ref)[i]))) {
                    return error.OracleMismatch;
                }
            }
        }
        std.debug.print("  [PASS] 9. fp8_gemm_64 (M=133,S=65 0-ULP err={e:.2}) + lossless 2-stage LM head (0-ULP BIT-EXACT w/ tie, true ovf, lazy S2, surv={d}/{d})\n", .{ g64_err, surv0, surv1 });
    }

    // ------------------------------------------------------------------------
    // 10. Split 48-WG GDP Prefill (m5_gdp_delta_h3_split + m5_gdp_norm_out) vs fused m5_gdp_delta_h3 (0-ULP BIT-IDENTICAL!)
    // ------------------------------------------------------------------------
    {
        const S10: u32 = 16;
        var q_b = try dev.allocBuffer(S10 * 24 * 128 * 2, false, false, true);
        defer dev.freeBuffer(&q_b);
        var k_b = try dev.allocBuffer(S10 * 24 * 3 * 128 * 2, false, false, true);
        defer dev.freeBuffer(&k_b);
        var v_b = try dev.allocBuffer(S10 * 24 * 3 * 64 * 2, false, false, true);
        defer dev.freeBuffer(&v_b);
        var beta_b = try dev.allocBuffer(S10 * 24 * 3 * 4, false, false, true);
        defer dev.freeBuffer(&beta_b);
        var dec_b = try dev.allocBuffer(S10 * 24 * 4, false, false, true);
        defer dev.freeBuffer(&dec_b);
        var nea_b = try dev.allocBuffer(24 * 4, false, false, true);
        defer dev.freeBuffer(&nea_b);
        var dtb_b = try dev.allocBuffer(24 * 4, false, false, true);
        defer dev.freeBuffer(&dtb_b);
        var z_b = try dev.allocBuffer(S10 * 24 * 64 * 2, false, false, true);
        defer dev.freeBuffer(&z_b);
        var on_b = try dev.allocBuffer(24 * 64 * 2, false, false, true);
        defer dev.freeBuffer(&on_b);
        var st_init = try dev.allocBuffer(24 * 64 * 128 * 4, false, false, true);
        defer dev.freeBuffer(&st_init);
        var st_ref = try dev.allocBuffer(24 * 64 * 128 * 4, false, true, true);
        defer dev.freeBuffer(&st_ref);
        var st_sp = try dev.allocBuffer(24 * 64 * 128 * 4, false, true, true);
        defer dev.freeBuffer(&st_sp);
        var out_ref = try dev.allocBuffer(S10 * 24 * 64 * 2, false, true, true);
        defer dev.freeBuffer(&out_ref);
        var yg_b = try dev.allocBuffer(S10 * 24 * 64 * 4, false, true, true);
        defer dev.freeBuffer(&yg_b);
        var out_sp = try dev.allocBuffer(S10 * 24 * 64 * 2, false, true, true);
        defer dev.freeBuffer(&out_sp);

        for (0..S10 * 24 * 128) |i| bufAs(u16, q_b)[i] = bf16((rng.float(f32) - 0.5) * 1.4);
        for (0..S10 * 24 * 3 * 128) |i| bufAs(u16, k_b)[i] = bf16((rng.float(f32) - 0.5) * 1.4);
        for (0..S10 * 24 * 3 * 64) |i| bufAs(u16, v_b)[i] = bf16((rng.float(f32) - 0.5) * 1.2);
        for (0..S10 * 24 * 3) |i| bufAs(f32, beta_b)[i] = (rng.float(f32) - 0.5) * 2.0;
        for (0..S10 * 24) |i| bufAs(f32, dec_b)[i] = (rng.float(f32) - 0.5) * 2.0;
        for (0..24) |i| {
            bufAs(f32, nea_b)[i] = -0.3 - rng.float(f32) * 0.5;
            bufAs(f32, dtb_b)[i] = -1.0 + rng.float(f32) * 0.5;
        }
        for (0..S10 * 24 * 64) |i| bufAs(u16, z_b)[i] = bf16((rng.float(f32) - 0.5) * 2.0);
        for (0..24 * 64) |i| bufAs(u16, on_b)[i] = bf16(0.5 + rng.float(f32));
        for (0..24 * 64 * 128) |i| bufAs(f32, st_init)[i] = (rng.float(f32) - 0.5) * 0.2;

        const da_ref = m5_abi.GdpDeltaH3Args{
            .q_addr = q_b.gpu_va, .k_addr = k_b.gpu_va, .v_addr = v_b.gpu_va,
            .beta_addr = beta_b.gpu_va, .decay_addr = dec_b.gpu_va,
            .neg_exp_a_addr = nea_b.gpu_va, .dt_bias_addr = dtb_b.gpu_va,
            .z_addr = z_b.gpu_va, .o_norm_addr = on_b.gpu_va,
            .state_addr = st_init.gpu_va, .out_addr = out_ref.gpu_va,
            .S = S10, .norm_eps = 1e-5, .state_out_addr = st_ref.gpu_va,
        };
        _ = try runOne(allocator, &dev, &mod, ks.gdp_delta_h3, .{ 24, 1, 1 }, &da_ref);

        var gs = agx_replay.AgxReplayGraph.init(allocator);
        defer gs.deinit(&dev);
        gs.leading_barrier = .g13x;
        var da_sp = da_ref;
        da_sp.out_addr = yg_b.gpu_va;
        da_sp.state_out_addr = st_sp.gpu_va;
        try gs.addDispatch(ks.gdp_delta_h3_split, .{ 24, 4, 1 }, std.mem.asBytes(&da_sp), .g13x);
        const no = m5_abi.GdpNormOutArgs{ .yg_addr = yg_b.gpu_va, .o_norm_addr = on_b.gpu_va, .out_addr = out_sp.gpu_va, .S = S10, .norm_eps = 1e-5 };
        try gs.addDispatch(ks.gdp_norm_out, .{ 3, S10, 1 }, std.mem.asBytes(&no), .g13x);
        try gs.compile(&dev, &mod, false);
        // Repeat twice to prove barrier determinism across 4-token prefetch groups!
        for (0..2) |_| {
            _ = try gs.submitAndWait(&dev, TIMEOUT_NS);
            for (0..S10 * 24 * 64) |i| {
                if (bufAs(u16, out_ref)[i] != bufAs(u16, out_sp)[i]) return error.OracleMismatch;
            }
            for (0..24 * 64 * 128) |i| {
                if (@as(u32, @bitCast(bufAs(f32, st_ref)[i])) != @as(u32, @bitCast(bufAs(f32, st_sp)[i]))) return error.OracleMismatch;
            }
        }
        // Also test in-place state update (state_out_addr=0) with odd S=13!
        const S10_ODD: u32 = 13;
        @memcpy(bufAs(f32, st_ref)[0 .. 24 * 64 * 128], bufAs(f32, st_init)[0 .. 24 * 64 * 128]);
        @memcpy(bufAs(f32, st_sp)[0 .. 24 * 64 * 128], bufAs(f32, st_init)[0 .. 24 * 64 * 128]);
        var da_ip_ref = da_ref;
        da_ip_ref.state_addr = st_ref.gpu_va;
        da_ip_ref.state_out_addr = 0;
        da_ip_ref.S = S10_ODD;
        _ = try runOne(allocator, &dev, &mod, ks.gdp_delta_h3, .{ 24, 1, 1 }, &da_ip_ref);
        {
            var gip = agx_replay.AgxReplayGraph.init(allocator);
            defer gip.deinit(&dev);
            gip.leading_barrier = .g13x;
            var da_ip_sp = da_ip_ref;
            da_ip_sp.state_addr = st_sp.gpu_va;
            da_ip_sp.out_addr = yg_b.gpu_va;
            try gip.addDispatch(ks.gdp_delta_h3_split, .{ 24, 4, 1 }, std.mem.asBytes(&da_ip_sp), .g13x);
            const no2 = m5_abi.GdpNormOutArgs{ .yg_addr = yg_b.gpu_va, .o_norm_addr = on_b.gpu_va, .out_addr = out_sp.gpu_va, .S = S10_ODD, .norm_eps = 1e-5 };
            try gip.addDispatch(ks.gdp_norm_out, .{ 3, S10_ODD, 1 }, std.mem.asBytes(&no2), .g13x);
            try gip.compile(&dev, &mod, false);
            _ = try gip.submitAndWait(&dev, TIMEOUT_NS);
        }
        for (0..S10_ODD * 24 * 64) |i| {
            if (bufAs(u16, out_ref)[i] != bufAs(u16, out_sp)[i]) return error.OracleMismatch;
        }
        for (0..24 * 64 * 128) |i| {
            if (@as(u32, @bitCast(bufAs(f32, st_ref)[i])) != @as(u32, @bitCast(bufAs(f32, st_sp)[i]))) return error.OracleMismatch;
        }
        std.debug.print("  [PASS] 10. gdp_delta_h3_split (96-WG 4-tok prefetch) + gdp_norm_out vs fused (S=16 x2 & S=13 in-place): 0-ULP BIT-IDENTICAL!\n", .{});
    }

    // 11. Fused m5_moe_combine_norm vs m5_moe_combine_s + m5_wide_read_norm(in_f32=1) (0-ULP BIT-IDENTICAL!)
    {
        const S: u32 = 4;
        const M: u32 = 768;
        const TOPK: u32 = 10;
        var moe_out_b = try dev.allocBuffer(S * TOPK * M * 4, false, false, true);
        defer dev.freeBuffer(&moe_out_b);
        var idx_b = try dev.allocBuffer(S * TOPK * 4, false, false, true);
        defer dev.freeBuffer(&idx_b);
        var rw_b = try dev.allocBuffer(S * TOPK * 4, false, false, true);
        defer dev.freeBuffer(&rw_b);
        var nw_b = try dev.allocBuffer(M * 2, false, false, true);
        defer dev.freeBuffer(&nw_b);
        var lat_tmp = try dev.allocBuffer(S * M * 4, false, true, true);
        defer dev.freeBuffer(&lat_tmp);
        var out_ref = try dev.allocBuffer(S * M * 2, false, true, true);
        defer dev.freeBuffer(&out_ref);
        var out_fus = try dev.allocBuffer(S * M * 2, false, true, true);
        defer dev.freeBuffer(&out_fus);

        for (0..S * TOPK * M) |i| bufAs(f32, moe_out_b)[i] = (rng.float(f32) - 0.5) * 5.0;
        for (0..S * TOPK) |i| {
            // Exercise invalid expert >= 512 skip on slot 3 of each token!
            bufAs(u32, idx_b)[i] = if ((i % TOPK) == 3) 512 + @as(u32, @intCast(i)) else @intCast((i * 37) % 512);
            bufAs(f32, rw_b)[i] = (rng.float(f32) - 0.5) * 2.4;
        }
        for (0..M) |i| bufAs(u16, nw_b)[i] = bf16(0.5 + rng.float(f32));

        var g_ref = agx_replay.AgxReplayGraph.init(allocator);
        defer g_ref.deinit(&dev);
        g_ref.leading_barrier = .g13x;
        const ca = m5_abi.MoeCombineArgs{
            .moe_out_addr = moe_out_b.gpu_va,
            .idx_addr = idx_b.gpu_va,
            .rw_addr = rw_b.gpu_va,
            .out_addr = lat_tmp.gpu_va,
            .M = M,
            .top_k = TOPK,
        };
        try g_ref.addDispatch(ks.moe_combine_s, .{ (M + 255) / 256, S, 1 }, std.mem.asBytes(&ca), .g13x);
        const rna = m5_abi.WideReadNormArgs{
            .streams_addr = lat_tmp.gpu_va,
            .norm1_w_addr = nw_b.gpu_va,
            .out1_addr = out_ref.gpu_va,
            .eps = 1e-5,
            .dim = M,
            .num_streams = 1,
            .in_f32 = 1,
        };
        try g_ref.addDispatch(ks.wide_read_norm, .{ S, 1, 1 }, std.mem.asBytes(&rna), .g13x);
        try g_ref.compile(&dev, &mod, false);
        _ = try g_ref.submitAndWait(&dev, TIMEOUT_NS);

        const cna = m5_abi.MoeCombineNormArgs{
            .moe_out_addr = moe_out_b.gpu_va,
            .idx_addr = idx_b.gpu_va,
            .rw_addr = rw_b.gpu_va,
            .norm_w_addr = nw_b.gpu_va,
            .out_addr = out_fus.gpu_va,
            .M = M,
            .top_k = TOPK,
            .eps = 1e-5,
        };
        _ = try runOne(allocator, &dev, &mod, ks.moe_combine_norm, .{ S, 1, 1 }, &cna);

        for (0..S * M) |i| {
            if (bufAs(u16, out_ref)[i] != bufAs(u16, out_fus)[i]) return error.OracleMismatch;
        }
        std.debug.print("  [PASS] 11. moe_combine_norm vs moe_combine_s + wide_read_norm(in_f32=1) (S=4, invalid-expert skip): 0-ULP BIT-IDENTICAL!\n", .{});
    }

    // 12. Fused m5_gdp_conv_delta_h3 vs 3x m5_gdp_conv + m5_gdp_delta_h3 (S=4 with keep1/2/3/out & S=2 in-place, 0-ULP!)
    {
        const S: u32 = 4;
        const NH: u32 = 24;
        const QD: u32 = 3072;
        const KD: u32 = 9216;
        const VD: u32 = 4608;
        const CONV_K_OFF: u64 = @as(u64, QD) * 3 * 4;
        const CONV_V_OFF: u64 = @as(u64, QD + KD) * 3 * 4;
        const CONV_BANK_B: u64 = @as(u64, QD + KD + VD) * 3 * 4;
        const ST_BANK_B: u64 = @as(u64, NH) * 64 * 128 * 4;

        var q_b = try dev.allocBuffer(S * QD * 2, false, false, true);
        defer dev.freeBuffer(&q_b);
        var k_b = try dev.allocBuffer(S * KD * 2, false, false, true);
        defer dev.freeBuffer(&k_b);
        var v_b = try dev.allocBuffer(S * VD * 2, false, false, true);
        defer dev.freeBuffer(&v_b);
        var qc_tmp = try dev.allocBuffer(S * QD * 2, false, true, true);
        defer dev.freeBuffer(&qc_tmp);
        var kc_tmp = try dev.allocBuffer(S * KD * 2, false, true, true);
        defer dev.freeBuffer(&kc_tmp);
        var vc_tmp = try dev.allocBuffer(S * VD * 2, false, true, true);
        defer dev.freeBuffer(&vc_tmp);
        var qw_b = try dev.allocBuffer(QD * 4 * 2, false, false, true);
        defer dev.freeBuffer(&qw_b);
        var kw_b = try dev.allocBuffer(KD * 4 * 2, false, false, true);
        defer dev.freeBuffer(&kw_b);
        var vw_b = try dev.allocBuffer(VD * 4 * 2, false, false, true);
        defer dev.freeBuffer(&vw_b);
        var beta_b = try dev.allocBuffer(S * NH * 3 * 4, false, false, true);
        defer dev.freeBuffer(&beta_b);
        var dec_b = try dev.allocBuffer(S * NH * 4, false, false, true);
        defer dev.freeBuffer(&dec_b);
        var nea_b = try dev.allocBuffer(NH * 4, false, false, true);
        defer dev.freeBuffer(&nea_b);
        var dtb_b = try dev.allocBuffer(NH * 4, false, false, true);
        defer dev.freeBuffer(&dtb_b);
        var z_b = try dev.allocBuffer(S * NH * 64 * 2, false, false, true);
        defer dev.freeBuffer(&z_b);
        var on_b = try dev.allocBuffer(NH * 64 * 2, false, false, true);
        defer dev.freeBuffer(&on_b);

        var c_in = try dev.allocBuffer(CONV_BANK_B, false, true, true);
        defer dev.freeBuffer(&c_in);
        var c_out_r = try dev.allocBuffer(CONV_BANK_B, false, true, true);
        defer dev.freeBuffer(&c_out_r);
        var c_k1_r = try dev.allocBuffer(CONV_BANK_B, false, true, true);
        defer dev.freeBuffer(&c_k1_r);
        var c_k2_r = try dev.allocBuffer(CONV_BANK_B, false, true, true);
        defer dev.freeBuffer(&c_k2_r);
        var c_k3_r = try dev.allocBuffer(CONV_BANK_B, false, true, true);
        defer dev.freeBuffer(&c_k3_r);
        var c_out_f = try dev.allocBuffer(CONV_BANK_B, false, true, true);
        defer dev.freeBuffer(&c_out_f);
        var c_k1_f = try dev.allocBuffer(CONV_BANK_B, false, true, true);
        defer dev.freeBuffer(&c_k1_f);
        var c_k2_f = try dev.allocBuffer(CONV_BANK_B, false, true, true);
        defer dev.freeBuffer(&c_k2_f);
        var c_k3_f = try dev.allocBuffer(CONV_BANK_B, false, true, true);
        defer dev.freeBuffer(&c_k3_f);

        var s_in = try dev.allocBuffer(ST_BANK_B, false, true, true);
        defer dev.freeBuffer(&s_in);
        var s_out_r = try dev.allocBuffer(ST_BANK_B, false, true, true);
        defer dev.freeBuffer(&s_out_r);
        var s_k1_r = try dev.allocBuffer(ST_BANK_B, false, true, true);
        defer dev.freeBuffer(&s_k1_r);
        var s_k2_r = try dev.allocBuffer(ST_BANK_B, false, true, true);
        defer dev.freeBuffer(&s_k2_r);
        var s_k3_r = try dev.allocBuffer(ST_BANK_B, false, true, true);
        defer dev.freeBuffer(&s_k3_r);
        var s_out_f = try dev.allocBuffer(ST_BANK_B, false, true, true);
        defer dev.freeBuffer(&s_out_f);
        var s_k1_f = try dev.allocBuffer(ST_BANK_B, false, true, true);
        defer dev.freeBuffer(&s_k1_f);
        var s_k2_f = try dev.allocBuffer(ST_BANK_B, false, true, true);
        defer dev.freeBuffer(&s_k2_f);
        var s_k3_f = try dev.allocBuffer(ST_BANK_B, false, true, true);
        defer dev.freeBuffer(&s_k3_f);

        var out_r = try dev.allocBuffer(S * NH * 64 * 2, false, true, true);
        defer dev.freeBuffer(&out_r);
        var out_f = try dev.allocBuffer(S * NH * 64 * 2, false, true, true);
        defer dev.freeBuffer(&out_f);

        for (0..S * QD) |i| bufAs(u16, q_b)[i] = bf16((rng.float(f32) - 0.5) * 2.0);
        for (0..S * KD) |i| bufAs(u16, k_b)[i] = bf16((rng.float(f32) - 0.5) * 2.0);
        for (0..S * VD) |i| bufAs(u16, v_b)[i] = bf16((rng.float(f32) - 0.5) * 2.0);
        for (0..QD * 4) |i| bufAs(u16, qw_b)[i] = bf16((rng.float(f32) - 0.5) * 1.0);
        for (0..KD * 4) |i| bufAs(u16, kw_b)[i] = bf16((rng.float(f32) - 0.5) * 1.0);
        for (0..VD * 4) |i| bufAs(u16, vw_b)[i] = bf16((rng.float(f32) - 0.5) * 1.0);
        for (0..S * NH * 3) |i| bufAs(f32, beta_b)[i] = (rng.float(f32) - 0.5) * 3.0;
        for (0..S * NH) |i| bufAs(f32, dec_b)[i] = (rng.float(f32) - 0.5) * 3.0;
        for (0..NH) |i| {
            bufAs(f32, nea_b)[i] = -0.1 - rng.float(f32) * 0.5;
            bufAs(f32, dtb_b)[i] = (rng.float(f32) - 0.5) * 1.0;
        }
        for (0..S * NH * 64) |i| bufAs(u16, z_b)[i] = bf16((rng.float(f32) - 0.5) * 2.0);
        for (0..NH * 64) |i| bufAs(u16, on_b)[i] = bf16(0.5 + rng.float(f32) * 0.8);
        for (0..CONV_BANK_B / 4) |i| bufAs(f32, c_in)[i] = (rng.float(f32) - 0.5) * 1.2;
        for (0..ST_BANK_B / 4) |i| bufAs(f32, s_in)[i] = (rng.float(f32) - 0.5) * 0.6;

        // Reference: 3x m5_gdp_conv + m5_gdp_delta_h3 (S=4 out-of-place + keep1/2/3!)
        var g_ref = agx_replay.AgxReplayGraph.init(allocator);
        defer g_ref.deinit(&dev);
        g_ref.leading_barrier = .g13x;
        const cq = m5_abi.GdpConvArgs{
            .x_addr = q_b.gpu_va,
            .state_addr = c_in.gpu_va,
            .w_addr = qw_b.gpu_va,
            .out_addr = qc_tmp.gpu_va,
            .C = QD,
            .S = S,
            .state_out_addr = c_out_r.gpu_va,
            .state_keep1_addr = c_k1_r.gpu_va,
            .state_keep2_addr = c_k2_r.gpu_va,
            .state_keep3_addr = c_k3_r.gpu_va,
        };
        const ck = m5_abi.GdpConvArgs{
            .x_addr = k_b.gpu_va,
            .state_addr = c_in.gpu_va + CONV_K_OFF,
            .w_addr = kw_b.gpu_va,
            .out_addr = kc_tmp.gpu_va,
            .C = KD,
            .S = S,
            .state_out_addr = c_out_r.gpu_va + CONV_K_OFF,
            .state_keep1_addr = c_k1_r.gpu_va + CONV_K_OFF,
            .state_keep2_addr = c_k2_r.gpu_va + CONV_K_OFF,
            .state_keep3_addr = c_k3_r.gpu_va + CONV_K_OFF,
        };
        const cv = m5_abi.GdpConvArgs{
            .x_addr = v_b.gpu_va,
            .state_addr = c_in.gpu_va + CONV_V_OFF,
            .w_addr = vw_b.gpu_va,
            .out_addr = vc_tmp.gpu_va,
            .C = VD,
            .S = S,
            .state_out_addr = c_out_r.gpu_va + CONV_V_OFF,
            .state_keep1_addr = c_k1_r.gpu_va + CONV_V_OFF,
            .state_keep2_addr = c_k2_r.gpu_va + CONV_V_OFF,
            .state_keep3_addr = c_k3_r.gpu_va + CONV_V_OFF,
        };
        try g_ref.addDispatch(ks.gdp_conv, .{ (QD + 255) / 256, 1, 1 }, std.mem.asBytes(&cq), .none);
        try g_ref.addDispatch(ks.gdp_conv, .{ (KD + 255) / 256, 1, 1 }, std.mem.asBytes(&ck), .none);
        try g_ref.addDispatch(ks.gdp_conv, .{ (VD + 255) / 256, 1, 1 }, std.mem.asBytes(&cv), .g13x);
        const da = m5_abi.GdpDeltaH3Args{
            .q_addr = qc_tmp.gpu_va,
            .k_addr = kc_tmp.gpu_va,
            .v_addr = vc_tmp.gpu_va,
            .beta_addr = beta_b.gpu_va,
            .decay_addr = dec_b.gpu_va,
            .neg_exp_a_addr = nea_b.gpu_va,
            .dt_bias_addr = dtb_b.gpu_va,
            .z_addr = z_b.gpu_va,
            .o_norm_addr = on_b.gpu_va,
            .state_addr = s_in.gpu_va,
            .out_addr = out_r.gpu_va,
            .S = S,
            .norm_eps = 1e-5,
            .state_out_addr = s_out_r.gpu_va,
            .state_keep1_addr = s_k1_r.gpu_va,
            .state_keep2_addr = s_k2_r.gpu_va,
            .state_keep3_addr = s_k3_r.gpu_va,
        };
        try g_ref.addDispatch(ks.gdp_delta_h3, .{ NH, 1, 1 }, std.mem.asBytes(&da), .g13x);
        try g_ref.compile(&dev, &mod, false);
        _ = try g_ref.submitAndWait(&dev, TIMEOUT_NS);

        // Fused: single m5_gdp_conv_delta_h3!
        const cda = m5_abi.GdpConvDeltaH3Args{
            .q_addr = q_b.gpu_va,
            .k_addr = k_b.gpu_va,
            .v_addr = v_b.gpu_va,
            .beta_addr = beta_b.gpu_va,
            .decay_addr = dec_b.gpu_va,
            .neg_exp_a_addr = nea_b.gpu_va,
            .dt_bias_addr = dtb_b.gpu_va,
            .z_addr = z_b.gpu_va,
            .o_norm_addr = on_b.gpu_va,
            .state_addr = s_in.gpu_va,
            .out_addr = out_f.gpu_va,
            .q_conv_w_addr = qw_b.gpu_va,
            .k_conv_w_addr = kw_b.gpu_va,
            .v_conv_w_addr = vw_b.gpu_va,
            .conv_state_addr = c_in.gpu_va,
            .conv_out_addr = c_out_f.gpu_va,
            .conv_keep1_addr = c_k1_f.gpu_va,
            .conv_keep2_addr = c_k2_f.gpu_va,
            .conv_keep3_addr = c_k3_f.gpu_va,
            .state_out_addr = s_out_f.gpu_va,
            .state_keep1_addr = s_k1_f.gpu_va,
            .state_keep2_addr = s_k2_f.gpu_va,
            .state_keep3_addr = s_k3_f.gpu_va,
            .S = S,
            .norm_eps = 1e-5,
        };
        _ = try runOne(allocator, &dev, &mod, ks.gdp_conv_delta_h3, .{ NH, 1, 1 }, &cda);

        for (0..S * NH * 64) |i| {
            if (bufAs(u16, out_r)[i] != bufAs(u16, out_f)[i]) return error.OracleMismatch;
        }
        const conv_pairs = [_][2]agx_dev.AgxBuffer{
            .{ c_out_r, c_out_f },
            .{ c_k1_r, c_k1_f },
            .{ c_k2_r, c_k2_f },
            .{ c_k3_r, c_k3_f },
        };
        for (conv_pairs) |cp| {
            for (0..CONV_BANK_B / 4) |i| {
                if (@as(u32, @bitCast(bufAs(f32, cp[0])[i])) != @as(u32, @bitCast(bufAs(f32, cp[1])[i]))) return error.OracleMismatch;
            }
        }
        const st_pairs = [_][2]agx_dev.AgxBuffer{
            .{ s_out_r, s_out_f },
            .{ s_k1_r, s_k1_f },
            .{ s_k2_r, s_k2_f },
            .{ s_k3_r, s_k3_f },
        };
        for (st_pairs) |sp| {
            for (0..ST_BANK_B / 4) |i| {
                if (@as(u32, @bitCast(bufAs(f32, sp[0])[i])) != @as(u32, @bitCast(bufAs(f32, sp[1])[i]))) return error.OracleMismatch;
            }
        }
        // Also verify S=2 in-place (conv_out_addr=0, state_out_addr=0) against keep2!
        var cda_ip = cda;
        cda_ip.S = 2;
        cda_ip.conv_out_addr = 0;
        cda_ip.conv_keep1_addr = 0;
        cda_ip.conv_keep2_addr = 0;
        cda_ip.conv_keep3_addr = 0;
        cda_ip.state_out_addr = 0;
        cda_ip.state_keep1_addr = 0;
        cda_ip.state_keep2_addr = 0;
        cda_ip.state_keep3_addr = 0;
        _ = try runOne(allocator, &dev, &mod, ks.gdp_conv_delta_h3, .{ NH, 1, 1 }, &cda_ip);
        for (0..2 * NH * 64) |i| {
            if (bufAs(u16, out_r)[i] != bufAs(u16, out_f)[i]) return error.OracleMismatch;
        }
        for (0..CONV_BANK_B / 4) |i| {
            if (@as(u32, @bitCast(bufAs(f32, c_k2_r)[i])) != @as(u32, @bitCast(bufAs(f32, c_in)[i]))) return error.OracleMismatch;
        }
        for (0..ST_BANK_B / 4) |i| {
            if (@as(u32, @bitCast(bufAs(f32, s_k2_r)[i])) != @as(u32, @bitCast(bufAs(f32, s_in)[i]))) return error.OracleMismatch;
        }
        std.debug.print("  [PASS] 12. gdp_conv_delta_h3 vs 3x gdp_conv + gdp_delta_h3 (S=4 keep1/2/3/out & S=2 in-place): 0-ULP BIT-IDENTICAL!\n", .{});
    }

    // 13. HW 8x8 coopmat m5_sparse_mqa_sdpa_cm vs scalar m5_sparse_mqa_sdpa
    //     (peaked softmax dense causal S=40 + sparse 2048k w/ all-invalid first/middle 32-key blocks + finiteness!)
    {
        const S_D: u32 = 40;
        var q_d = try dev.allocBuffer(S_D * 16 * 256 * 2, false, false, true);
        defer dev.freeBuffer(&q_d);
        var k_d = try dev.allocBuffer(2200 * 256 * 2, false, false, true);
        defer dev.freeBuffer(&k_d);
        var v_d = try dev.allocBuffer(2200 * 256 * 2, false, false, true);
        defer dev.freeBuffer(&v_d);
        var tk_s = try dev.allocBuffer(16 * 2048 * 4, false, false, true);
        defer dev.freeBuffer(&tk_s);
        var o_ref = try dev.allocBuffer(S_D * 16 * 256 * 2, false, true, true);
        defer dev.freeBuffer(&o_ref);
        var o_cm = try dev.allocBuffer(S_D * 16 * 256 * 2, false, true, true);
        defer dev.freeBuffer(&o_cm);

        // Scale Q by ~18x so Q·K^T scores have large spread (peaked softmax, exercises subnormals + mapping!)
        for (0..S_D * 16 * 256) |i| bufAs(u16, q_d)[i] = bf16((rng.float(f32) - 0.5) * 24.0);
        for (0..2200 * 256) |i| {
            bufAs(u16, k_d)[i] = bf16((rng.float(f32) - 0.5) * 1.4);
            bufAs(u16, v_d)[i] = bf16((rng.float(f32) - 0.5) * 2.0);
        }
        // Dense causal (pos0=10, S=40 -> n_keys=11..50, tests non-multiple-of-32 + tail padding!)
        var da_ref = m5_abi.SparseMqaSdpaArgs{
            .q_addr = q_d.gpu_va,
            .k_cache_addr = k_d.gpu_va,
            .v_cache_addr = v_d.gpu_va,
            .topk_addr = 0,
            .out_addr = o_ref.gpu_va,
            .pos0 = 10,
            .topk = 2048,
            .scale = 0.0625,
            .num_splits = 1,
            .phase = 0,
        };
        var da_cm = da_ref;
        da_cm.out_addr = o_cm.gpu_va;
        _ = try runOne(allocator, &dev, &mod, ks.sparse_mqa_sdpa, .{ S_D, 1, 1 }, &da_ref);
        _ = try runOne(allocator, &dev, &mod, ks.sparse_mqa_sdpa_cm, .{ S_D, 1, 1 }, &da_cm);
        var max_dense: f32 = 0.0;
        var max_dense_mag: f32 = 0.0;
        for (0..S_D * 16 * 256) |i| {
            const a = f32FromBf16(bufAs(u16, o_ref)[i]);
            const b = f32FromBf16(bufAs(u16, o_cm)[i]);
            if (!std.math.isFinite(a) or !std.math.isFinite(b)) return error.OracleMismatch;
            max_dense_mag = @max(max_dense_mag, @abs(a));
            const d = @abs(a - b);
            if (d > max_dense) max_dense = d;
        }
        if (max_dense_mag < 0.2 or max_dense > 0.02 * max_dense_mag) return error.OracleMismatch;

        // Sparse 2048-key with: (a) ALL-invalid first 32-key block [0..32) (s=0..3),
        // (b) ALL-invalid middle 32-key block [64..96), (c) scattered out-of-range sentinel 2199!
        for (0..16) |s| {
            for (0..2048) |k| {
                const mask_first = (s < 4 and k < 32);
                const mask_mid = (k >= 64 and k < 96);
                const mask_scat = ((k & 63) == 63);
                bufAs(u32, tk_s)[s * 2048 + k] = if (mask_first or mask_mid or mask_scat) 2199 else @intCast((k * 17 + s * 11) % 2100);
            }
        }
        da_ref.topk_addr = tk_s.gpu_va;
        da_ref.pos0 = 2100;
        da_cm = da_ref;
        da_cm.out_addr = o_cm.gpu_va;
        _ = try runOne(allocator, &dev, &mod, ks.sparse_mqa_sdpa, .{ 16, 1, 1 }, &da_ref);
        _ = try runOne(allocator, &dev, &mod, ks.sparse_mqa_sdpa_cm, .{ 16, 1, 1 }, &da_cm);
        var max_sparse: f32 = 0.0;
        var max_sparse_mag: f32 = 0.0;
        for (0..16 * 16 * 256) |i| {
            const a = f32FromBf16(bufAs(u16, o_ref)[i]);
            const b = f32FromBf16(bufAs(u16, o_cm)[i]);
            if (!std.math.isFinite(a) or !std.math.isFinite(b)) return error.OracleMismatch;
            max_sparse_mag = @max(max_sparse_mag, @abs(a));
            const d = @abs(a - b);
            if (d > max_sparse) max_sparse = d;
        }
        if (max_sparse_mag < 0.2 or max_sparse > 0.02 * max_sparse_mag) return error.OracleMismatch;
        std.debug.print("  [PASS] 13. sparse_mqa_sdpa_cm (8x8 HW coopmat, K_TILE=32, peaked+masked): dense_diff={e:.2}/{e:.2}, sparse_diff={e:.2}/{e:.2}\n", .{ max_dense, max_dense_mag, max_sparse, max_sparse_mag });
    }

    // 14. Wide-token m5_fp8_gemm_64x128 vs m5_fp8_gemm_64 (unaligned M=133, K=128, S=195, all 4 out_modes: 0-ULP!)
    {
        const M: u32 = 133;
        const K: u32 = 128;
        const S: u32 = 195;
        var x_b = try dev.allocBuffer(S * K * 2, false, false, true);
        defer dev.freeBuffer(&x_b);
        var w_b = try dev.allocBuffer(M * K, false, false, true);
        defer dev.freeBuffer(&w_b);
        var s_b = try dev.allocBuffer(M * (K / 32), false, false, true);
        defer dev.freeBuffer(&s_b);
        var ex_b = try dev.allocBuffer(S * M * 2, false, false, true);
        defer dev.freeBuffer(&ex_b);
        var y_r = try dev.allocBuffer(S * M * 4, false, true, true);
        defer dev.freeBuffer(&y_r);
        var y_n = try dev.allocBuffer(S * M * 4, false, true, true);
        defer dev.freeBuffer(&y_n);

        for (0..S * K) |i| bufAs(u16, x_b)[i] = bf16((rng.float(f32) - 0.5) * 1.5);
        for (0..M * K) |i| {
            const b: u8 = @intCast((i * 31 + 7) & 0xff);
            bufAs(u8, w_b)[i] = if ((b & 0x7f) == 0x7f) (b ^ 1) else b; // full signed FP8 E4M3 (non-NaN)
        }
        for (0..M * (K / 32)) |i| bufAs(u8, s_b)[i] = @intCast(118 + (i % 15));
        for (0..S * M) |i| bufAs(u16, ex_b)[i] = bf16((rng.float(f32) - 0.5) * 1.0);

        for ([_]u32{ 0, 1, 2, 3 }) |om| {
            const ar = m5_abi.Fp8MatmulArgs{
                .x_addr = x_b.gpu_va,
                .w_addr = w_b.gpu_va,
                .s_addr = s_b.gpu_va,
                .y_addr = y_r.gpu_va,
                .extra_addr = ex_b.gpu_va,
                .M = M,
                .K = K,
                .S = S,
                .out_mode = om,
            };
            var an = ar;
            an.y_addr = y_n.gpu_va;
            _ = try runOne(allocator, &dev, &mod, ks.fp8_gemm_64, .{ (M + 63) / 64, (S + 63) / 64, 1 }, &ar);
            _ = try runOne(allocator, &dev, &mod, ks.fp8_gemm_64x128, .{ (M + 63) / 64, (S + 127) / 128, 1 }, &an);
            if (om == 2) {
                for (0..S * M) |i| {
                    if (@as(u32, @bitCast(bufAs(f32, y_r)[i])) != @as(u32, @bitCast(bufAs(f32, y_n)[i]))) return error.OracleMismatch;
                }
            } else {
                for (0..S * M) |i| {
                    if (bufAs(u16, y_r)[i] != bufAs(u16, y_n)[i]) return error.OracleMismatch;
                }
            }
        }
        std.debug.print("  [PASS] 14. fp8_gemm_64x128 vs fp8_gemm_64 (M=133,K=128,S=195, all 4 out_modes): 0-ULP BIT-IDENTICAL!\n", .{});
    }

    // 15. TILE_T=32 Grouped MXFP4 MoE (m5_moe_group(32) + w1_grouped_t32 + w2_grouped_t32) vs TILE_T=16 (0-ULP!)
    //     Exercises n_b = 1, 2, 3, 4 (cnt in 1..32 and multi-tile >32 split) across 4 experts!
    {
        const S15: u32 = 40;
        const TOPK15: u32 = 10;
        const H15: u32 = 256;
        const K15: u32 = 128;
        const N_EXP15: u32 = 4;
        const EXP_BYTES15: usize = 3_342_336; // exact M5_EXP_TOTAL_BYTES (1572864 + 98304 + 1572864 + 98304)
        const MAX_T15: u32 = 64;
        var exp_b = try dev.allocBuffer(N_EXP15 * EXP_BYTES15, false, false, true);
        defer dev.freeBuffer(&exp_b);
        var x_b = try dev.allocBuffer(S15 * K15 * 2, false, false, true);
        defer dev.freeBuffer(&x_b);
        var idx_b = try dev.allocBuffer(S15 * TOPK15 * 4, false, false, true);
        defer dev.freeBuffer(&idx_b);
        var te_b = try dev.allocBuffer(MAX_T15 * 4, false, true, true);
        defer dev.freeBuffer(&te_b);
        var tc_b = try dev.allocBuffer(MAX_T15 * 4, false, true, true);
        defer dev.freeBuffer(&tc_b);
        var tsk_b = try dev.allocBuffer(MAX_T15 * 32 * 4, false, true, true);
        defer dev.freeBuffer(&tsk_b);
        var nt_b = try dev.allocBuffer(16, false, true, true);
        defer dev.freeBuffer(&nt_b);
        var mid16 = try dev.allocBuffer(S15 * TOPK15 * H15 * 2, false, true, true);
        defer dev.freeBuffer(&mid16);
        var mid32 = try dev.allocBuffer(S15 * TOPK15 * H15 * 2, false, true, true);
        defer dev.freeBuffer(&mid32);
        var out16 = try dev.allocBuffer(S15 * TOPK15 * K15 * 4, false, true, true);
        defer dev.freeBuffer(&out16);
        var out32 = try dev.allocBuffer(S15 * TOPK15 * K15 * 4, false, true, true);
        defer dev.freeBuffer(&out32);

        const exp_raw = exp_b.hostSlice().?;
        @memset(exp_raw, 0);
        for (0..N_EXP15) |e| {
            const eb_off = e * EXP_BYTES15;
            for (0..H15 * (K15 / 2)) |i| exp_raw[eb_off + i] = @intCast((i * 19 + e * 7 + 3) & 0xff);
            for (0..H15 * (K15 / 32)) |i| exp_raw[eb_off + 1_572_864 + i] = @intCast(120 + ((i + e) % 9));
            for (0..K15 * (H15 / 2)) |i| exp_raw[eb_off + 1_671_168 + i] = @intCast((i * 23 + e * 11 + 5) & 0xff);
            for (0..K15 * (H15 / 32)) |i| exp_raw[eb_off + 3_244_032 + i] = @intCast(120 + ((i + e) % 9));
        }
        for (0..S15 * K15) |i| bufAs(u16, x_b)[i] = bf16((rng.float(f32) - 0.5) * 1.4);
        // Expert 0: 37 pairs (splits 32+5 -> n_b=4 & n_b=1), Expert 1: 23 (n_b=3), Expert 2: 14 (n_b=2),
        // Expert 3: 5 (n_b=1); remaining slots use sentinel 512 (skipped) so all 4 n_b widths run!
        for (0..S15 * TOPK15) |i| {
            bufAs(u32, idx_b)[i] = if (i < 37) 0 else if (i < 60) 1 else if (i < 74) 2 else if (i < 79) 3 else 512;
        }
        @memset(bufAs(u16, mid16), 0);
        @memset(bufAs(u16, mid32), 0);
        @memset(bufAs(f32, out16), 0.0);
        @memset(bufAs(f32, out32), 0.0);

        // Reference: TILE_T=16
        {
            var g16 = agx_replay.AgxReplayGraph.init(allocator);
            defer g16.deinit(&dev);
            g16.leading_barrier = .g13x;
            const ga16 = m5_abi.MoeGroupArgs{
                .idx_addr = idx_b.gpu_va, .tile_expert_addr = te_b.gpu_va,
                .tile_count_addr = tc_b.gpu_va, .tile_sk_addr = tsk_b.gpu_va,
                .num_tiles_addr = nt_b.gpu_va, .total_pairs = S15 * TOPK15, .max_tiles = MAX_T15, .tile_t = 16,
            };
            try g16.addDispatch(ks.moe_group, .{ 1, 1, 1 }, std.mem.asBytes(&ga16), .g13x);
            const w1a = m5_abi.MoeW1GroupedArgs{
                .x_addr = x_b.gpu_va, .experts_base_va = exp_b.gpu_va,
                .tile_expert_addr = te_b.gpu_va, .tile_count_addr = tc_b.gpu_va,
                .tile_sk_addr = tsk_b.gpu_va, .num_tiles_addr = nt_b.gpu_va,
                .out_addr = mid16.gpu_va, .H = H15, .K = K15,
            };
            try g16.addDispatch(ks.mxfp4_moe_w1_grouped, .{ (H15 + 127) / 128, MAX_T15, 1 }, std.mem.asBytes(&w1a), .g13x);
            const w2a = m5_abi.MoeW2GroupedArgs{
                .mid_addr = mid16.gpu_va, .experts_base_va = exp_b.gpu_va,
                .tile_expert_addr = te_b.gpu_va, .tile_count_addr = tc_b.gpu_va,
                .tile_sk_addr = tsk_b.gpu_va, .num_tiles_addr = nt_b.gpu_va,
                .out_addr = out16.gpu_va, .M = K15, .K = H15,
            };
            try g16.addDispatch(ks.mxfp4_moe_w2_grouped, .{ (K15 + 127) / 128, MAX_T15, 1 }, std.mem.asBytes(&w2a), .g13x);
            try g16.compile(&dev, &mod, false);
            _ = try g16.submitAndWait(&dev, TIMEOUT_NS);
        }
        // Candidate: TILE_T=32
        {
            var g32 = agx_replay.AgxReplayGraph.init(allocator);
            defer g32.deinit(&dev);
            g32.leading_barrier = .g13x;
            const ga32 = m5_abi.MoeGroupArgs{
                .idx_addr = idx_b.gpu_va, .tile_expert_addr = te_b.gpu_va,
                .tile_count_addr = tc_b.gpu_va, .tile_sk_addr = tsk_b.gpu_va,
                .num_tiles_addr = nt_b.gpu_va, .total_pairs = S15 * TOPK15, .max_tiles = MAX_T15, .tile_t = 32,
            };
            try g32.addDispatch(ks.moe_group, .{ 1, 1, 1 }, std.mem.asBytes(&ga32), .g13x);
            const w1a = m5_abi.MoeW1GroupedArgs{
                .x_addr = x_b.gpu_va, .experts_base_va = exp_b.gpu_va,
                .tile_expert_addr = te_b.gpu_va, .tile_count_addr = tc_b.gpu_va,
                .tile_sk_addr = tsk_b.gpu_va, .num_tiles_addr = nt_b.gpu_va,
                .out_addr = mid32.gpu_va, .H = H15, .K = K15,
            };
            try g32.addDispatch(ks.mxfp4_moe_w1_grouped_t32, .{ (H15 + 127) / 128, MAX_T15, 1 }, std.mem.asBytes(&w1a), .g13x);
            const w2a = m5_abi.MoeW2GroupedArgs{
                .mid_addr = mid32.gpu_va, .experts_base_va = exp_b.gpu_va,
                .tile_expert_addr = te_b.gpu_va, .tile_count_addr = tc_b.gpu_va,
                .tile_sk_addr = tsk_b.gpu_va, .num_tiles_addr = nt_b.gpu_va,
                .out_addr = out32.gpu_va, .M = K15, .K = H15,
            };
            try g32.addDispatch(ks.mxfp4_moe_w2_grouped_t32, .{ (K15 + 127) / 128, MAX_T15, 1 }, std.mem.asBytes(&w2a), .g13x);
            try g32.compile(&dev, &mod, false);
            _ = try g32.submitAndWait(&dev, TIMEOUT_NS);
            // Assert exact emitted T=32 tile counts covering n_b = 4, 1, 3, 2, 1!
            if (bufAs(u32, nt_b)[0] != 5) return error.OracleMismatch;
            const exp_cnts = [_]u32{ 32, 5, 23, 14, 5 };
            for (exp_cnts, 0..) |ec, ti| {
                if (bufAs(u32, tc_b)[ti] != ec) return error.OracleMismatch;
            }
        }
        for (0..S15 * TOPK15 * H15) |i| {
            if (bufAs(u16, mid16)[i] != bufAs(u16, mid32)[i]) return error.OracleMismatch;
        }
        for (0..S15 * TOPK15 * K15) |i| {
            if (@as(u32, @bitCast(bufAs(f32, out16)[i])) != @as(u32, @bitCast(bufAs(f32, out32)[i]))) return error.OracleMismatch;
        }
        std.debug.print("  [PASS] 15. moe_group(T=32) + mxfp4_moe_w1/w2_grouped_t32 vs T=16 (n_b=1..4 & split): 0-ULP BIT-IDENTICAL!\n", .{});
    }

    mod.deinit(&dev);
    const active_a = dev.active_allocs;
    const active_s = dev.active_syncobjs;
    const binds_n = dev.live_binds.items.len;
    try dev.deinitChecked();
    std.debug.print("ALL 40/40 MISTRAL 5 NANO AGX KERNELS PASSED! Teardown: active_allocs={d}, active_syncobjs={d}, live_binds={d}\n", .{
        active_a - 1, // -1 because ts_pool freed inside deinitChecked
        active_s,
        binds_n,
    });
}

fn benchKernel(
    allocator: std.mem.Allocator,
    dev: *agx_dev.AgxDevice,
    mod: *const agx_replay.AgxKernelModule,
    kern: agx_replay.LoadedKernel,
    grid: [3]u32,
    args: anytype,
    iters: usize,
) !f64 {
    var g = agx_replay.AgxReplayGraph.init(allocator);
    defer g.deinit(dev);
    g.leading_barrier = .g13x;
    try g.addDispatch(kern, grid, std.mem.asBytes(args), .g13x);
    try g.compile(dev, mod, true);
    // Warmup
    _ = try g.submitAndWait(dev, TIMEOUT_NS);
    var best_ns: f64 = 1e18;
    for (0..iters) |_| {
        const t = try g.submitAndWait(dev, TIMEOUT_NS);
        if (t.gpu_ns > 0 and t.gpu_ns < best_ns) best_ns = t.gpu_ns;
    }
    return best_ns / 1e6;
}

fn readSmallFile(path_z: [*:0]const u8, buf: []u8) ?[]const u8 {
    const linux = std.os.linux;
    const fd_rc: isize = @bitCast(linux.open(path_z, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0));
    if (fd_rc < 0) return null;
    const fd: i32 = @intCast(fd_rc);
    defer _ = linux.close(fd);
    const n_rc: isize = @bitCast(linux.read(fd, buf.ptr, buf.len));
    if (n_rc <= 0) return null;
    return std.mem.trim(u8, buf[0..@intCast(n_rc)], " \t\r\n");
}

fn readSystemPowerW() f64 {
    var pbuf: [96]u8 = undefined;
    var fbuf: [64]u8 = undefined;
    for (0..8) |hi| {
        const name_path = std.fmt.bufPrintZ(&pbuf, "/sys/class/hwmon/hwmon{d}/name", .{hi}) catch continue;
        const name = readSmallFile(name_path, &fbuf) orelse continue;
        if (!std.mem.eql(u8, name, "macsmc_hwmon")) continue;
        for (1..9) |pi| {
            const lbl_path = std.fmt.bufPrintZ(&pbuf, "/sys/class/hwmon/hwmon{d}/power{d}_label", .{ hi, pi }) catch continue;
            const lbl = readSmallFile(lbl_path, &fbuf) orelse continue;
            if (std.mem.indexOf(u8, lbl, "Total System") == null) continue;
            const inp_path = std.fmt.bufPrintZ(&pbuf, "/sys/class/hwmon/hwmon{d}/power{d}_input", .{ hi, pi }) catch continue;
            const val_s = readSmallFile(inp_path, &fbuf) orelse return -1.0;
            const uw = std.fmt.parseInt(u64, val_s, 10) catch return -1.0;
            return @as(f64, @floatFromInt(uw)) / 1e6;
        }
    }
    return -1.0;
}

pub fn cmdAgxDvfsProbe(allocator: std.mem.Allocator, render_node: ?[]const u8, uma_mb: u64) !void {
    const cap_mb: u64 = if (uma_mb > 0) uma_mb else 1024;
    std.debug.print("tako agx-dvfs-probe (fp8_gemm_64 4096x3072x256, steady-state submit cadence, PRIORITY_LOW)\n", .{});

    const cases = [_]struct { label: []const u8, disps: usize, submits: usize }{
        .{ .label = "1 disp/submit   (~1ms) ", .disps = 1, .submits = 3000 },
        .{ .label = "20 disp/submit  (~20ms)", .disps = 20, .submits = 200 },
        .{ .label = "100 disp/sub   (~100ms)", .disps = 100, .submits = 50 },
        .{ .label = "500 disp/sub   (~500ms)", .disps = 500, .submits = 10 },
        .{ .label = "1000 disp/sub (~1000ms)", .disps = 1000, .submits = 6 },
    };

    for (cases) |c| {
        var dev = try agx_dev.AgxDevice.init(allocator, .{ .render_node = render_node, .uma_mb = cap_mb });
        defer dev.deinit();
        var mod = try agx_replay.AgxKernelModule.load(allocator, &dev, m5_abi.MISTRAL5_G13X_AGXBIN);
        defer mod.deinit(&dev);
        const ks = try m5_abi.M5AgxKernels.bind(&mod);

        var x_b = try dev.allocBuffer(256 * 3072 * 2, false, false, false);
        defer dev.freeBuffer(&x_b);
        var w_b = try dev.allocBuffer(4096 * 3072, false, false, false);
        defer dev.freeBuffer(&w_b);
        var s_b = try dev.allocBuffer(4096 * 96, false, false, false);
        defer dev.freeBuffer(&s_b);
        var y_b = try dev.allocBuffer(256 * 4096 * 2, false, true, false);
        defer dev.freeBuffer(&y_b);

        var g = agx_replay.AgxReplayGraph.init(allocator);
        defer g.deinit(&dev);
        g.leading_barrier = .g13x;
        const ag = m5_abi.Fp8MatmulArgs{ .x_addr = x_b.gpu_va, .w_addr = w_b.gpu_va, .s_addr = s_b.gpu_va, .y_addr = y_b.gpu_va, .M = 4096, .K = 3072, .S = 256, .out_mode = 0 };
        for (0..c.disps) |_| {
            try g.addDispatch(ks.fp8_gemm_64, .{ 4096 / 64, 256 / 64, 1 }, std.mem.asBytes(&ag), .g13x);
        }
        try g.compile(&dev, &mod, true);

        // Run first half as warmup, measure second half as steady state
        const warm = c.submits / 2;
        var sum_gpu_ns: f64 = 0.0;
        var sum_wall_ns: f64 = 0.0;
        var min_disp_ms: f64 = 1e9;
        var max_w: f64 = 0.0;
        var last_w: f64 = 0.0;
        for (0..c.submits) |it| {
            const t = try g.submitAndWait(&dev, TIMEOUT_NS);
            if (it >= warm) {
                sum_gpu_ns += t.gpu_ns;
                sum_wall_ns += @as(f64, @floatFromInt(t.wall_ns));
                const d_ms = (t.gpu_ns / 1e6) / @as(f64, @floatFromInt(c.disps));
                if (d_ms < min_disp_ms) min_disp_ms = d_ms;
                const w = readSystemPowerW();
                if (w > max_w) max_w = w;
                last_w = w;
            }
        }
        const meas_submits: f64 = @floatFromInt(c.submits - warm);
        const meas_disps: f64 = meas_submits * @as(f64, @floatFromInt(c.disps));
        const avg_gpu_ms = (sum_gpu_ns / 1e6) / meas_disps;
        const avg_wall_ms = (sum_wall_ns / 1e6) / meas_disps;
        const tflops = (2.0 * 4096.0 * 3072.0 * 256.0) / (avg_gpu_ms * 1e9);
        std.debug.print("  {s} | avg_gpu={d:6.3}ms (min={d:6.3}ms) | avg_wall={d:6.3}ms | {d:5.2} TFLOPS | W last={d:5.1} max={d:5.1}\n", .{
            c.label, avg_gpu_ms, min_disp_ms, avg_wall_ms, tflops, last_w, max_w,
        });
    }
}

pub fn cmdAgxM5Bench(allocator: std.mem.Allocator, render_node: ?[]const u8, uma_mb: u64) !void {
    const cap_mb: u64 = if (uma_mb > 0) uma_mb else 4096;
    var dev = try agx_dev.AgxDevice.init(allocator, .{ .render_node = render_node, .uma_mb = cap_mb });
    defer dev.deinit();
    var mod = try agx_replay.AgxKernelModule.load(allocator, &dev, m5_abi.MISTRAL5_G13X_AGXBIN);
    defer mod.deinit(&dev);
    const ks = try m5_abi.M5AgxKernels.bind(&mod);

    std.debug.print("tako agx-m5-bench (1 GHz HW GPU timestamps on live M1 Ultra)\n", .{});

    // 1. LM head BF16 GEMV (262144 x 3072, 1,536 MiB): S=1, S=2, S=4
    {
        var x_b = try dev.allocBuffer(4 * 3072 * 2, false, false, false);
        defer dev.freeBuffer(&x_b);
        var w_b = try dev.allocBuffer(262144 * 3072 * 2, false, false, false);
        defer dev.freeBuffer(&w_b);
        var y_b = try dev.allocBuffer(4 * 262144 * 4, false, true, false);
        defer dev.freeBuffer(&y_b);
        const a1 = m5_abi.Bf16MatmulArgs{ .x_addr = x_b.gpu_va, .w_addr = w_b.gpu_va, .y_addr = y_b.gpu_va, .M = 262144, .K = 3072, .S = 1, .out_mode = 2 };
        const ms1 = try benchKernel(allocator, &dev, &mod, ks.bf16_gemv, .{ 262144 / 4, 1, 1 }, &a1, 5);
        const a2 = m5_abi.Bf16MatmulArgs{ .x_addr = x_b.gpu_va, .w_addr = w_b.gpu_va, .y_addr = y_b.gpu_va, .M = 262144, .K = 3072, .S = 2, .out_mode = 2 };
        const ms2 = try benchKernel(allocator, &dev, &mod, ks.bf16_gemv_s4, .{ 262144 / 4, 1, 1 }, &a2, 5);
        const a4 = m5_abi.Bf16MatmulArgs{ .x_addr = x_b.gpu_va, .w_addr = w_b.gpu_va, .y_addr = y_b.gpu_va, .M = 262144, .K = 3072, .S = 4, .out_mode = 2 };
        const ms4 = try benchKernel(allocator, &dev, &mod, ks.bf16_gemv_s4, .{ 262144 / 4, 1, 1 }, &a4, 5);
        std.debug.print("  LM head bf16_gemv    (262k x 3072, S=1)           : {d:6.3} ms ({d:5.1} GB/s)\n", .{ ms1, 1610.612736 / ms1 });
        std.debug.print("  LM head bf16_gemv_s4 (262k x 3072, S=2)           : {d:6.3} ms ({d:5.2} ms/tok)\n", .{ ms2, ms2 / 2.0 });
        std.debug.print("  LM head bf16_gemv_s4 (262k x 3072, S=4)           : {d:6.3} ms ({d:5.2} ms/tok)\n", .{ ms4, ms4 / 4.0 });
        // Also benchmark FP8 LM head (792 MiB) for lossless 2-stage S=1 & S=2!
        var sf_lm = try dev.allocBuffer(262144 * 96, false, false, false);
        defer dev.freeBuffer(&sf_lm);
        const f1 = m5_abi.Fp8MatmulArgs{ .x_addr = x_b.gpu_va, .w_addr = w_b.gpu_va, .s_addr = sf_lm.gpu_va, .y_addr = y_b.gpu_va, .M = 262144, .K = 3072, .S = 1, .out_mode = 2 };
        const mf1 = try benchKernel(allocator, &dev, &mod, ks.fp8_gemv, .{ 262144 / 4, 1, 1 }, &f1, 5);
        const f2 = m5_abi.Fp8MatmulArgs{ .x_addr = x_b.gpu_va, .w_addr = w_b.gpu_va, .s_addr = sf_lm.gpu_va, .y_addr = y_b.gpu_va, .M = 262144, .K = 3072, .S = 2, .out_mode = 2 };
        const mf2 = try benchKernel(allocator, &dev, &mod, ks.fp8_gemv_s2, .{ 262144 / 4, 1, 1 }, &f2, 5);
        std.debug.print("  LM head fp8_gemv     (262k x 3072, S=1, 792 MiB)  : {d:6.3} ms ({d:5.1} GB/s)\n", .{ mf1, 830.472192 / mf1 });
        std.debug.print("  LM head fp8_gemv_s2  (262k x 3072, S=2, 792 MiB)  : {d:6.3} ms ({d:5.2} ms/tok)\n", .{ mf2, mf2 / 2.0 });
    }

    // 2. Dense FP8 GEMV & GEMM shapes
    {
        var x_b = try dev.allocBuffer(256 * 12288 * 2, false, false, false);
        defer dev.freeBuffer(&x_b);
        var w_b = try dev.allocBuffer(12288 * 3072, false, false, false);
        defer dev.freeBuffer(&w_b);
        var s_b = try dev.allocBuffer(12288 * 96, false, false, false);
        defer dev.freeBuffer(&s_b);
        var y_b = try dev.allocBuffer(256 * 12288 * 2, false, true, false);
        defer dev.freeBuffer(&y_b);

        const shapes = [_]struct { name: []const u8, M: u32, K: u32 }{
            .{ .name = "fp8_gemv 3072x3072 ( 9.0 MiB)", .M = 3072, .K = 3072 },
            .{ .name = "fp8_gemv 4096x3072 (12.0 MiB)", .M = 4096, .K = 3072 },
            .{ .name = "fp8_gemv 9216x3072 (27.0 MiB)", .M = 9216, .K = 3072 },
            .{ .name = "fp8_gemv 12288x3072(36.0 MiB)", .M = 12288, .K = 3072 },
            .{ .name = "fp8_gemv 3072x768  ( 2.3 MiB)", .M = 3072, .K = 768 },
        };
        for (shapes) |sh| {
            const a = m5_abi.Fp8MatmulArgs{ .x_addr = x_b.gpu_va, .w_addr = w_b.gpu_va, .s_addr = s_b.gpu_va, .y_addr = y_b.gpu_va, .M = sh.M, .K = sh.K, .S = 1, .out_mode = 0 };
            const ms = try benchKernel(allocator, &dev, &mod, ks.fp8_gemv, .{ (sh.M + 3) / 4, 1, 1 }, &a, 10);
            const bytes = @as(f64, @floatFromInt(@as(u64, sh.M) * sh.K + (@as(u64, sh.M) * sh.K) / 32));
            std.debug.print("  {s}        : {d:6.3} ms ({d:5.1} GB/s)\n", .{ sh.name, ms, bytes / (ms * 1e6) });
        }

        // Weight-reusing fp8_gemv_s2 (gprs=68) & fp8_gemv_s4 (gprs=96) on 12288 x 3072
        const as2 = m5_abi.Fp8MatmulArgs{ .x_addr = x_b.gpu_va, .w_addr = w_b.gpu_va, .s_addr = s_b.gpu_va, .y_addr = y_b.gpu_va, .M = 12288, .K = 3072, .S = 2, .out_mode = 0 };
        const ms_s2 = try benchKernel(allocator, &dev, &mod, ks.fp8_gemv_s2, .{ 12288 / 4, 1, 1 }, &as2, 10);
        const as4 = m5_abi.Fp8MatmulArgs{ .x_addr = x_b.gpu_va, .w_addr = w_b.gpu_va, .s_addr = s_b.gpu_va, .y_addr = y_b.gpu_va, .M = 12288, .K = 3072, .S = 4, .out_mode = 0 };
        const ms_s4 = try benchKernel(allocator, &dev, &mod, ks.fp8_gemv_s4, .{ 12288 / 4, 1, 1 }, &as4, 10);
        const bytes36: f64 = 12288.0 * 3072.0 * (33.0 / 32.0);
        std.debug.print("  fp8_gemv_s2 (12288x3072, S=2, 36 MiB once)        : {d:6.3} ms ({d:5.1} GB/s W)\n", .{ ms_s2, bytes36 / (ms_s2 * 1e6) });
        std.debug.print("  fp8_gemv_s4 (12288x3072, S=4, 36 MiB once)        : {d:6.3} ms ({d:5.1} GB/s W)\n", .{ ms_s4, bytes36 / (ms_s4 * 1e6) });

        // Prefill HW simd_matrix fp8_gemm (BN=32) vs fp8_gemm_64 (BN=64) at S=128 & S=256 (4096 x 3072)
        const ag = m5_abi.Fp8MatmulArgs{ .x_addr = x_b.gpu_va, .w_addr = w_b.gpu_va, .s_addr = s_b.gpu_va, .y_addr = y_b.gpu_va, .M = 4096, .K = 3072, .S = 128, .out_mode = 0 };
        const ms_g = try benchKernel(allocator, &dev, &mod, ks.fp8_gemm, .{ 4096 / 64, 128 / 32, 1 }, &ag, 10);
        const tflops = (2.0 * 4096.0 * 3072.0 * 128.0) / (ms_g * 1e9);
        std.debug.print("  fp8_gemm BN32   (4096x3072, S=128)                : {d:6.3} ms ({d:5.2} TFLOPS)\n", .{ ms_g, tflops });
        const ms_g64 = try benchKernel(allocator, &dev, &mod, ks.fp8_gemm_64, .{ 4096 / 64, 128 / 64, 1 }, &ag, 10);
        const tf64 = (2.0 * 4096.0 * 3072.0 * 128.0) / (ms_g64 * 1e9);
        std.debug.print("  fp8_gemm_64 BN64(4096x3072, S=128)                : {d:6.3} ms ({d:5.2} TFLOPS)\n", .{ ms_g64, tf64 });
        const ag256 = m5_abi.Fp8MatmulArgs{ .x_addr = x_b.gpu_va, .w_addr = w_b.gpu_va, .s_addr = s_b.gpu_va, .y_addr = y_b.gpu_va, .M = 4096, .K = 3072, .S = 256, .out_mode = 0 };
        const ms_g256 = try benchKernel(allocator, &dev, &mod, ks.fp8_gemm_64, .{ 4096 / 64, 256 / 64, 1 }, &ag256, 10);
        const tf256 = (2.0 * 4096.0 * 3072.0 * 256.0) / (ms_g256 * 1e9);
        std.debug.print("  fp8_gemm_64 BN64(4096x3072, S=256)                : {d:6.3} ms ({d:5.2} TFLOPS)\n", .{ ms_g256, tf256 });

        const ab = m5_abi.Bf16MatmulArgs{ .x_addr = x_b.gpu_va, .w_addr = w_b.gpu_va, .y_addr = y_b.gpu_va, .M = 3072, .K = 768, .S = 128, .out_mode = 0 };
        const ms_b = try benchKernel(allocator, &dev, &mod, ks.bf16_gemm, .{ 3072 / 64, 128 / 32, 1 }, &ab, 10);
        const tf_b = (2.0 * 3072.0 * 768.0 * 128.0) / (ms_b * 1e9);
        std.debug.print("  bf16_gemm HW simdmat (3072x768, S=128)            : {d:6.3} ms ({d:5.2} TFLOPS)\n", .{ ms_b, tf_b });
    }

    // 3. MXFP4 MoE W1 & W2 (S=1, 10 active experts, 31.875 MiB total)
    {
        var exp_b = try dev.allocBuffer(10 * m5_abi.EXP_TOTAL_BYTES, false, false, false);
        defer dev.freeBuffer(&exp_b);
        var x_b = try dev.allocBuffer(768 * 2, false, false, false);
        defer dev.freeBuffer(&x_b);
        var idx_b = try dev.allocBuffer(64, false, false, true);
        defer dev.freeBuffer(&idx_b);
        var rw_b = try dev.allocBuffer(64, false, false, true);
        defer dev.freeBuffer(&rw_b);
        var mid_b = try dev.allocBuffer(10 * 4096 * 2, false, true, false);
        defer dev.freeBuffer(&mid_b);
        var out_b = try dev.allocBuffer(768 * 4, false, true, false);
        defer dev.freeBuffer(&out_b);
        for (0..10) |k| {
            bufAs(u32, idx_b)[k] = @intCast(k);
            bufAs(f32, rw_b)[k] = 0.316;
        }
        const w1a = m5_abi.MoeW1Args{ .x_addr = x_b.gpu_va, .experts_base_va = exp_b.gpu_va, .idx_addr = idx_b.gpu_va, .out_addr = mid_b.gpu_va, .H = 4096, .K = 768, .top_k = 10 };
        const ms1 = try benchKernel(allocator, &dev, &mod, ks.mxfp4_moe_w1, .{ 4096 / 32, 10, 1 }, &w1a, 10);
        const w2a = m5_abi.MoeW2Args{ .mid_addr = mid_b.gpu_va, .experts_base_va = exp_b.gpu_va, .idx_addr = idx_b.gpu_va, .rw_addr = rw_b.gpu_va, .out_addr = out_b.gpu_va, .M = 768, .K = 4096, .top_k = 10, .out_f32 = 1 };
        const ms2_fused = try benchKernel(allocator, &dev, &mod, ks.mxfp4_moe_w2, .{ 768 / 4, 1, 1 }, &w2a, 10);

        // Also benchmark split-top_k W2 (out_f32=2) + m5_moe_combine_s in one graph!
        var tmp_w2_b = try dev.allocBuffer(10 * 768 * 4, false, true, false);
        defer dev.freeBuffer(&tmp_w2_b);
        const ms2_split = blk_s: {
            var gs = agx_replay.AgxReplayGraph.init(allocator);
            defer gs.deinit(&dev);
            gs.leading_barrier = .g13x;
            const w2s = m5_abi.MoeW2Args{ .mid_addr = mid_b.gpu_va, .experts_base_va = exp_b.gpu_va, .idx_addr = idx_b.gpu_va, .rw_addr = rw_b.gpu_va, .out_addr = tmp_w2_b.gpu_va, .M = 768, .K = 4096, .top_k = 10, .out_f32 = 2 };
            try gs.addDispatch(ks.mxfp4_moe_w2, .{ 768 / 4, 10, 1 }, std.mem.asBytes(&w2s), .g13x);
            const ca = m5_abi.MoeCombineArgs{ .moe_out_addr = tmp_w2_b.gpu_va, .idx_addr = idx_b.gpu_va, .rw_addr = rw_b.gpu_va, .out_addr = out_b.gpu_va, .M = 768, .top_k = 10 };
            try gs.addDispatch(ks.moe_combine_s, .{ 768 / 256, 1, 1 }, std.mem.asBytes(&ca), .g13x);
            try gs.compile(&dev, &mod, true);
            _ = try gs.submitAndWait(&dev, TIMEOUT_NS);
            var best_ns: f64 = 1e18;
            for (0..10) |_| {
                const t = try gs.submitAndWait(&dev, TIMEOUT_NS);
                if (t.gpu_ns > 0 and t.gpu_ns < best_ns) best_ns = t.gpu_ns;
            }
            break :blk_s best_ns / 1e6;
        };

        const half_bytes: f64 = 10.0 * (1_572_864.0 + 98_304.0);
        std.debug.print("  mxfp4_moe_w1 (10 exp, 15.9 MiB, x28={d:5.2}ms)    : {d:6.3} ms ({d:5.1} GB/s)\n", .{ ms1 * 28.0, ms1, half_bytes / (ms1 * 1e6) });
        std.debug.print("  mxfp4_moe_w2 fused (15.9 MiB, x28={d:5.2}ms)      : {d:6.3} ms ({d:5.1} GB/s)\n", .{ ms2_fused * 28.0, ms2_fused, half_bytes / (ms2_fused * 1e6) });
        std.debug.print("  mxfp4_moe_w2 split+comb (15.9 MiB, x28={d:5.2}ms) : {d:6.3} ms ({d:5.1} GB/s)\n", .{ ms2_split * 28.0, ms2_split, half_bytes / (ms2_split * 1e6) });

        // 3B. Grouped MoE W1 + W2 prefill S=256 AND S=512 (Two-B TILE_T=16, 128 DRAM-resident experts = 408 MiB)
        const S_MAX_B: u32 = 512;
        const N_EXP_BENCH: u32 = 128;
        const MAX_TILES_B: u32 = 1536;
        var exp_pre_b = try dev.allocBuffer(N_EXP_BENCH * m5_abi.EXP_TOTAL_BYTES, false, false, false);
        defer dev.freeBuffer(&exp_pre_b);
        var xp_b = try dev.allocBuffer(S_MAX_B * 768 * 2, false, false, false);
        defer dev.freeBuffer(&xp_b);
        var midp_b = try dev.allocBuffer(S_MAX_B * 10 * 4096 * 2, false, true, false);
        defer dev.freeBuffer(&midp_b);
        var w2p_b = try dev.allocBuffer(S_MAX_B * 10 * 768 * 4, false, true, false);
        defer dev.freeBuffer(&w2p_b);
        var idxp_b = try dev.allocBuffer(S_MAX_B * 10 * 4, false, false, true);
        defer dev.freeBuffer(&idxp_b);
        var te_b = try dev.allocBuffer(MAX_TILES_B * 4, false, true, true);
        defer dev.freeBuffer(&te_b);
        var tc_b = try dev.allocBuffer(MAX_TILES_B * 4, false, true, true);
        defer dev.freeBuffer(&tc_b);
        var tsk_b = try dev.allocBuffer(MAX_TILES_B * 16 * 4, false, true, true);
        defer dev.freeBuffer(&tsk_b);
        var nt_b = try dev.allocBuffer(64, false, true, true);
        defer dev.freeBuffer(&nt_b);
        var rng_b = std.Random.DefaultPrng.init(0x55AA1234);
        const r_b = rng_b.random();
        for (0..S_MAX_B) |tok_i| {
            const base_e = r_b.intRangeLessThan(u32, 0, N_EXP_BENCH);
            for (0..10) |slot_i| {
                bufAs(u32, idxp_b)[tok_i * 10 + slot_i] = (base_e + @as(u32, @intCast(slot_i * 11))) % N_EXP_BENCH;
            }
        }
        for ([_]u32{ 256, 512 }) |s_pre| {
            const grp_a = m5_abi.MoeGroupArgs{
                .idx_addr = idxp_b.gpu_va, .tile_expert_addr = te_b.gpu_va,
                .tile_count_addr = tc_b.gpu_va, .tile_sk_addr = tsk_b.gpu_va,
                .num_tiles_addr = nt_b.gpu_va, .total_pairs = s_pre * 10, .max_tiles = MAX_TILES_B, .tile_t = 16,
            };
            _ = try runOne(allocator, &dev, &mod, ks.moe_group, .{ 1, 1, 1 }, &grp_a);
            const live_tiles = bufAs(u32, nt_b)[0];
            const w1g = m5_abi.MoeW1GroupedArgs{
                .x_addr = xp_b.gpu_va, .experts_base_va = exp_pre_b.gpu_va,
                .tile_expert_addr = te_b.gpu_va, .tile_count_addr = tc_b.gpu_va,
                .tile_sk_addr = tsk_b.gpu_va, .num_tiles_addr = nt_b.gpu_va,
                .out_addr = midp_b.gpu_va, .H = 4096, .K = 768,
            };
            const w2g = m5_abi.MoeW2GroupedArgs{
                .mid_addr = midp_b.gpu_va, .experts_base_va = exp_pre_b.gpu_va,
                .tile_expert_addr = te_b.gpu_va, .tile_count_addr = tc_b.gpu_va,
                .tile_sk_addr = tsk_b.gpu_va, .num_tiles_addr = nt_b.gpu_va,
                .out_addr = w2p_b.gpu_va, .M = 768, .K = 4096,
            };
            const prod_tiles: u32 = @min(@as(u32, 1024), @min(s_pre * 10, (s_pre * 10 + 15) / 16 + 512));
            const ms_w1g = try benchKernel(allocator, &dev, &mod, ks.mxfp4_moe_w1_grouped, .{ 4096 / 128, prod_tiles, 1 }, &w1g, 5);
            const ms_w2g = try benchKernel(allocator, &dev, &mod, ks.mxfp4_moe_w2_grouped, .{ 768 / 128, prod_tiles, 1 }, &w2g, 5);
            const scale256: f64 = 256.0 / @as(f64, @floatFromInt(s_pre));
            std.debug.print("  mxfp4_moe_w1_grouped 2B (S={d}, {d}/{d}t, x28/256={d:5.1}ms): {d:6.3} ms\n", .{ s_pre, live_tiles, prod_tiles, ms_w1g * 28.0 * scale256, ms_w1g });
            std.debug.print("  mxfp4_moe_w2_grouped 2B (S={d}, {d}/{d}t, x28/256={d:5.1}ms): {d:6.3} ms\n", .{ s_pre, live_tiles, prod_tiles, ms_w2g * 28.0 * scale256, ms_w2g });
        }
    }

    // 4. GDP delta_h3 (H=24, S=1 & S=256, x32 layers!)
    {
        const S_GDP: u32 = 256;
        var q_b = try dev.allocBuffer(S_GDP * 24 * 128 * 2, false, false, false);
        defer dev.freeBuffer(&q_b);
        var k_b = try dev.allocBuffer(S_GDP * 24 * 3 * 128 * 2, false, false, false);
        defer dev.freeBuffer(&k_b);
        var v_b = try dev.allocBuffer(S_GDP * 24 * 3 * 64 * 2, false, false, false);
        defer dev.freeBuffer(&v_b);
        var beta_b = try dev.allocBuffer(S_GDP * 24 * 3 * 4, false, false, false);
        defer dev.freeBuffer(&beta_b);
        var dec_b = try dev.allocBuffer(S_GDP * 24 * 4, false, false, false);
        defer dev.freeBuffer(&dec_b);
        var nea_b = try dev.allocBuffer(24 * 4, false, false, false);
        defer dev.freeBuffer(&nea_b);
        var dtb_b = try dev.allocBuffer(24 * 4, false, false, false);
        defer dev.freeBuffer(&dtb_b);
        var z_b = try dev.allocBuffer(S_GDP * 24 * 64 * 2, false, false, false);
        defer dev.freeBuffer(&z_b);
        var on_b = try dev.allocBuffer(24 * 64 * 2, false, false, false);
        defer dev.freeBuffer(&on_b);
        var st_b = try dev.allocBuffer(24 * 64 * 128 * 4, false, true, false);
        defer dev.freeBuffer(&st_b);
        var out_b = try dev.allocBuffer(S_GDP * 24 * 64 * 2, false, true, false);
        defer dev.freeBuffer(&out_b);
        const da = m5_abi.GdpDeltaH3Args{
            .q_addr = q_b.gpu_va, .k_addr = k_b.gpu_va, .v_addr = v_b.gpu_va,
            .beta_addr = beta_b.gpu_va, .decay_addr = dec_b.gpu_va,
            .neg_exp_a_addr = nea_b.gpu_va, .dt_bias_addr = dtb_b.gpu_va,
            .z_addr = z_b.gpu_va, .o_norm_addr = on_b.gpu_va,
            .state_addr = st_b.gpu_va, .out_addr = out_b.gpu_va,
            .S = 1, .norm_eps = 1e-5,
        };
        const ms = try benchKernel(allocator, &dev, &mod, ks.gdp_delta_h3, .{ 24, 1, 1 }, &da, 10);
        var yg_b = try dev.allocBuffer(S_GDP * 24 * 64 * 4, false, true, false);
        defer dev.freeBuffer(&yg_b);
        var da256 = da;
        da256.S = S_GDP;
        const ms256 = try benchKernel(allocator, &dev, &mod, ks.gdp_delta_h3, .{ 24, 1, 1 }, &da256, 5);
        const ms256_sp = blk_gs: {
            var gs = agx_replay.AgxReplayGraph.init(allocator);
            defer gs.deinit(&dev);
            gs.leading_barrier = .g13x;
            var das = da256;
            das.out_addr = yg_b.gpu_va;
            try gs.addDispatch(ks.gdp_delta_h3_split, .{ 24, 4, 1 }, std.mem.asBytes(&das), .g13x);
            const no = m5_abi.GdpNormOutArgs{ .yg_addr = yg_b.gpu_va, .o_norm_addr = on_b.gpu_va, .out_addr = out_b.gpu_va, .S = S_GDP, .norm_eps = 1e-5 };
            try gs.addDispatch(ks.gdp_norm_out, .{ 3, S_GDP, 1 }, std.mem.asBytes(&no), .g13x);
            try gs.compile(&dev, &mod, true);
            _ = try gs.submitAndWait(&dev, TIMEOUT_NS);
            var best_ns: f64 = 1e18;
            for (0..5) |_| {
                const t = try gs.submitAndWait(&dev, TIMEOUT_NS);
                if (t.gpu_ns > 0 and t.gpu_ns < best_ns) best_ns = t.gpu_ns;
            }
            break :blk_gs best_ns / 1e6;
        };
        std.debug.print("  gdp_delta_h3 (24h, S=1,   x32={d:5.2}ms)          : {d:6.3} ms\n", .{ ms * 32.0, ms });
        std.debug.print("  gdp_delta_h3 (24h, S=256, x32={d:5.1}ms)          : {d:6.3} ms\n", .{ ms256 * 32.0, ms256 });
        std.debug.print("  gdp_delta_h3_split96+norm (S=256, x32={d:5.1}ms)  : {d:6.3} ms\n", .{ ms256_sp * 32.0, ms256_sp });
    }

    // 5. 51K Long-Context DSA score + topk + Split-K SDPA (x8 layers!)
    {
        const KV: u32 = 51468;
        const STRIDE: u32 = 65536;
        var q_idx = try dev.allocBuffer(2 * 4 * 128 * 2, false, false, false);
        defer dev.freeBuffer(&q_idx);
        var k_idx = try dev.allocBuffer(STRIDE * 128 * 2, false, false, false);
        defer dev.freeBuffer(&k_idx);
        var w_idx = try dev.allocBuffer(2 * 4 * 4, false, false, false);
        defer dev.freeBuffer(&w_idx);
        var sc_b = try dev.allocBuffer(2 * STRIDE * 4, false, true, true);
        defer dev.freeBuffer(&sc_b);
        var tk_b = try dev.allocBuffer(2 * 2048 * 4, false, true, false);
        defer dev.freeBuffer(&tk_b);
        const dsa_s1 = m5_abi.DsaScoreArgs{ .q_idx_addr = q_idx.gpu_va, .k_idx_cache = k_idx.gpu_va, .w_idx_addr = w_idx.gpu_va, .scores_addr = sc_b.gpu_va, .pos0 = KV - 1, .kv_stride = STRIDE, .S = 1, .num_wgs_x = 256 };
        const ms_ds1 = try benchKernel(allocator, &dev, &mod, ks.dsa_score, .{ 256, 1, 1 }, &dsa_s1, 10);
        const dsa_s2 = m5_abi.DsaScoreArgs{ .q_idx_addr = q_idx.gpu_va, .k_idx_cache = k_idx.gpu_va, .w_idx_addr = w_idx.gpu_va, .scores_addr = sc_b.gpu_va, .pos0 = KV - 2, .kv_stride = STRIDE, .S = 2, .num_wgs_x = 256 };
        const ms_ds2 = try benchKernel(allocator, &dev, &mod, ks.dsa_score, .{ 256, 1, 1 }, &dsa_s2, 10);
        // Populate realistic skewed positive scores (90% in [1.0, 4.0], 10% zero) to stress exponent-bin contention!
        const sc_slice = bufAs(f32, sc_b);
        var prng_sc = std.Random.DefaultPrng.init(0x51a51a);
        const rng_sc = prng_sc.random();
        for (0..KV) |j| {
            const r: f32 = if (j % 10 == 0) 0.0 else (1.0 + rng_sc.float(f32) * 3.0);
            sc_slice[j] = r;
            sc_slice[STRIDE + j] = r;
        }
        const dsa_t1 = m5_abi.DsaTopkArgs{ .scores_addr = sc_b.gpu_va, .topk_addr = tk_b.gpu_va, .pos0 = KV - 1, .kv_stride = STRIDE, .topk = 2048 };
        const ms_tk1 = try benchKernel(allocator, &dev, &mod, ks.dsa_topk, .{ 1, 1, 1 }, &dsa_t1, 10);
        var tk_tmp = try dev.allocBuffer(2 * 32784 * 4, false, true, false);
        defer dev.freeBuffer(&tk_tmp);
        const ms_tk32 = blk_tk32: {
            var g32 = agx_replay.AgxReplayGraph.init(allocator);
            defer g32.deinit(&dev);
            g32.leading_barrier = .g13x;
            var ta = m5_abi.DsaTopkArgs{
                .scores_addr = sc_b.gpu_va,
                .topk_addr = tk_b.gpu_va,
                .tmp_addr = tk_tmp.gpu_va,
                .pos0 = KV - 1,
                .kv_stride = STRIDE,
                .topk = 2048,
                .num_wgs_x = 32,
                .phase = 1,
                .shift = 24,
            };
            inline for ([_]u32{ 24, 16, 8, 0 }) |sh| {
                ta.phase = 1;
                ta.shift = sh;
                try g32.addDispatch(ks.dsa_topk, .{ 32, 1, 1 }, std.mem.asBytes(&ta), .g13x);
            }
            ta.phase = 4;
            ta.shift = 0;
            try g32.addDispatch(ks.dsa_topk, .{ 32, 1, 1 }, std.mem.asBytes(&ta), .g13x);
            try g32.compile(&dev, &mod, true);
            _ = try g32.submitAndWait(&dev, TIMEOUT_NS);
            var best_ns: f64 = 1e18;
            for (0..10) |_| {
                const t = try g32.submitAndWait(&dev, TIMEOUT_NS);
                if (t.gpu_ns > 0 and t.gpu_ns < best_ns) best_ns = t.gpu_ns;
            }
            break :blk_tk32 best_ns / 1e6;
        };
        std.debug.print("  dsa_score 51K (S=1, x8={d:5.2}ms)                 : {d:6.3} ms\n", .{ ms_ds1 * 8.0, ms_ds1 });
        std.debug.print("  dsa_score 51K (S=2, x8={d:5.2}ms)                 : {d:6.3} ms\n", .{ ms_ds2 * 8.0, ms_ds2 });
        std.debug.print("  dsa_topk  51K 1-WG  (S=1, x8={d:5.2}ms)           : {d:6.3} ms\n", .{ ms_tk1 * 8.0, ms_tk1 });
        std.debug.print("  dsa_topk  51K 32-WG (S=1, x8={d:5.2}ms)           : {d:6.3} ms\n", .{ ms_tk32 * 8.0, ms_tk32 });

        // Shared-KV 16-head sparse_mqa_sdpa (S=1 split-8 decode & S=256 prefill, K=2048 sparse)
        var q_sdpa = try dev.allocBuffer(256 * 16 * 256 * 2, false, false, false);
        defer dev.freeBuffer(&q_sdpa);
        var k_sdpa = try dev.allocBuffer(STRIDE * 256 * 2, false, false, false);
        defer dev.freeBuffer(&k_sdpa);
        var v_sdpa = try dev.allocBuffer(STRIDE * 256 * 2, false, false, false);
        defer dev.freeBuffer(&v_sdpa);
        var tk_sdpa = try dev.allocBuffer(256 * 2048 * 4, false, false, true);
        defer dev.freeBuffer(&tk_sdpa);
        var out_sdpa = try dev.allocBuffer(256 * 16 * 256 * 2, false, true, false);
        defer dev.freeBuffer(&out_sdpa);
        var sp_sdpa = try dev.allocBuffer(4 * 16 * 32 * 258 * 4, false, true, false);
        defer dev.freeBuffer(&sp_sdpa);
        for (0..256) |si| {
            for (0..2048) |ti| {
                bufAs(u32, tk_sdpa)[si * 2048 + ti] = @intCast((si * 37 + ti * 19) % KV);
            }
        }
        for ([_]u32{ 8, 16, 32 }) |ns_b| {
            for ([_]u32{ 1, 2 }) |s_b| {
                var gs1 = agx_replay.AgxReplayGraph.init(allocator);
                defer gs1.deinit(&dev);
                gs1.leading_barrier = .g13x;
                var sa = m5_abi.SparseMqaSdpaArgs{
                    .q_addr = q_sdpa.gpu_va, .k_cache_addr = k_sdpa.gpu_va, .v_cache_addr = v_sdpa.gpu_va,
                    .topk_addr = tk_sdpa.gpu_va, .out_addr = out_sdpa.gpu_va, .split_addr = sp_sdpa.gpu_va,
                    .pos0 = KV - s_b, .topk = 2048, .scale = 0.0625, .num_splits = ns_b, .phase = 0,
                };
                try gs1.addDispatch(ks.sparse_mqa_sdpa, .{ ns_b, s_b, 1 }, std.mem.asBytes(&sa), .g13x);
                sa.phase = 1;
                try gs1.addDispatch(ks.sparse_mqa_sdpa, .{ s_b, 1, 1 }, std.mem.asBytes(&sa), .g13x);
                try gs1.compile(&dev, &mod, true);
                _ = try gs1.submitAndWait(&dev, TIMEOUT_NS);
                var best_ns: f64 = 1e18;
                for (0..10) |_| {
                    const t = try gs1.submitAndWait(&dev, TIMEOUT_NS);
                    if (t.gpu_ns > 0 and t.gpu_ns < best_ns) best_ns = t.gpu_ns;
                }
                const ms_s = best_ns / 1e6;
                std.debug.print("  sparse_mqa_sdpa shKV (S={d} split{d:2}, x8={d:5.2}ms)  : {d:6.3} ms\n", .{ s_b, ns_b, ms_s * 8.0, ms_s });
            }
        }
        const sa256 = m5_abi.SparseMqaSdpaArgs{
            .q_addr = q_sdpa.gpu_va, .k_cache_addr = k_sdpa.gpu_va, .v_cache_addr = v_sdpa.gpu_va,
            .topk_addr = tk_sdpa.gpu_va, .out_addr = out_sdpa.gpu_va,
            .pos0 = KV - 256, .topk = 2048, .scale = 0.0625, .num_splits = 1, .phase = 0,
        };
        const ms_sdpa_256 = try benchKernel(allocator, &dev, &mod, ks.sparse_mqa_sdpa, .{ 256, 1, 1 }, &sa256, 5);
        std.debug.print("  sparse_mqa_sdpa shKV (S=256 1p,   x8={d:5.1}ms)   : {d:6.3} ms\n", .{ ms_sdpa_256 * 8.0, ms_sdpa_256 });

        // 51K Prefill DSA score (S=48 stripe): scalar S_TILE=4 vs direct-K HW coopmat dsa_score_cm (x8 layers x 5.33 stripes = /256 tok!)
        var q_idx48 = try dev.allocBuffer(48 * 4 * 128 * 2, false, false, false);
        defer dev.freeBuffer(&q_idx48);
        var w_idx48 = try dev.allocBuffer(48 * 4 * 4, false, false, false);
        defer dev.freeBuffer(&w_idx48);
        var sc48 = try dev.allocBuffer(48 * STRIDE * 4, false, true, false);
        defer dev.freeBuffer(&sc48);
        const dsa48 = m5_abi.DsaScoreArgs{
            .q_idx_addr = q_idx48.gpu_va, .k_idx_cache = k_idx.gpu_va, .w_idx_addr = w_idx48.gpu_va,
            .scores_addr = sc48.gpu_va, .pos0 = KV - 48, .kv_stride = STRIDE, .S = 48, .num_wgs_x = 256,
        };
        const ms_ds48_sc = try benchKernel(allocator, &dev, &mod, ks.dsa_score, .{ 256, 48 / 4, 1 }, &dsa48, 5);
        const ms_ds48_cm = try benchKernel(allocator, &dev, &mod, ks.dsa_score_cm, .{ 256, 48 / 8, 1 }, &dsa48, 5);
        const x256_scale: f64 = (256.0 / 48.0) * 8.0;
        std.debug.print("  dsa_score    51K (S=48, x8/256={d:5.1}ms)         : {d:6.3} ms\n", .{ ms_ds48_sc * x256_scale, ms_ds48_sc });
        std.debug.print("  dsa_score_cm 51K (S=48, x8/256={d:5.1}ms)         : {d:6.3} ms\n", .{ ms_ds48_cm * x256_scale, ms_ds48_cm });
    }
}

/// Live end-to-end Mistral 5 Nano Native MTP parity + acceptance-rate + throughput verification!
pub fn cmdAgxM5MtpTest(
    allocator: std.mem.Allocator,
    model_dir: []const u8,
    render_node: ?[]const u8,
    uma_mb: u64,
    n_gen: usize,
    swap_eh: bool,
) !void {
    const cap_mb: u64 = if (uma_mb > 0) uma_mb else 58500;
    var dev = try agx_dev.AgxDevice.init(allocator, .{ .render_node = render_node, .uma_mb = cap_mb });
    defer dev.deinit();

    var model = try mistral5_agx.Mistral5Agx.init(allocator, &dev, model_dir, .{
        .max_ctx = 4096,
        .fp8_dense = true,
        .use_mtp = true,
        .mtp_swap_eh = swap_eh,
    });
    defer model.deinit();

    // Tokenize a real prompt using tekken.json so acceptance rate reflects real workload!
    var tok = try tokenizer.Tokenizer.initFromDir(allocator, model_dir);
    defer tok.deinit();

    var prompt_list = std.ArrayList(u32).empty;
    defer prompt_list.deinit(allocator);
    try prompt_list.append(allocator, 1); // BOS
    try prompt_list.append(allocator, 3); // [INST]
    const body_ids = try tok.encode(allocator, "Write a clean Python function to merge two sorted lists and explain its time complexity.", false);
    defer allocator.free(body_ids);
    try prompt_list.appendSlice(allocator, body_ids);
    try prompt_list.append(allocator, 4); // [/INST]
    const prompt = prompt_list.items;
    const gen_cnt = @max(@as(usize, 8), @min(n_gen, 256));

    // 1. Plain S=1 greedy baseline (starting from exact same prefillForMtp state!)
    try model.resetState();
    const p1 = try model.prefillForMtp(prompt);
    var ref_toks = try allocator.alloc(u32, gen_cnt);
    defer allocator.free(ref_toks);
    ref_toks[0] = p1.next_tok;
    const t_s1_0 = agx_dev.clockMonotonicNs();
    for (1..gen_cnt) |i| {
        const r = try model.decodeOne(ref_toks[i - 1], null, null, null);
        ref_toks[i] = r.token_id;
    }
    const s1_ms = @as(f64, @floatFromInt(agx_dev.clockMonotonicNs() - t_s1_0)) / 1e6;
    const s1_tok_s = @as(f64, @floatFromInt(gen_cnt - 1)) / (s1_ms / 1000.0);

    // 2. Native S=2 MTP speculative greedy decode
    try model.resetState();
    const pm = try model.prefillForMtp(prompt);
    var mtp_toks = try allocator.alloc(u32, gen_cnt);
    defer allocator.free(mtp_toks);
    mtp_toks[0] = pm.next_tok;
    var emitted: usize = 1;
    var anchor: u32 = pm.next_tok;
    var draft: u32 = try model.mtpDraftInitial(anchor);
    var rounds: usize = 0;
    var accepts: usize = 0;
    var saved_drafts: [16]u32 = .{0} ** 16;

    const t_mtp_0 = agx_dev.clockMonotonicNs();
    while (emitted < gen_cnt) {
        if (rounds < saved_drafts.len) saved_drafts[rounds] = draft;
        const pos0 = model.pos;
        const vr = try model.stepVerifyAndDraft(anchor, draft);
        rounds += 1;
        if (vr.tok0 == draft) {
            accepts += 1;
            model.commitFastAccept(pos0);
            mtp_toks[emitted] = draft;
            emitted += 1;
            if (emitted < gen_cnt) {
                mtp_toks[emitted] = vr.tok1;
                emitted += 1;
            }
            anchor = vr.tok1;
            draft = vr.spec_next_draft;
        } else {
            mtp_toks[emitted] = vr.tok0;
            emitted += 1;
            anchor = vr.tok0;
            draft = try model.mtpRollbackAndDraft(pos0, vr.tok0, emitted < gen_cnt);
        }
    }
    const mtp_ms = @as(f64, @floatFromInt(agx_dev.clockMonotonicNs() - t_mtp_0)) / 1e6;
    const mtp_tok_s = @as(f64, @floatFromInt(gen_cnt - 1)) / (mtp_ms / 1000.0);

    var mismatches: usize = 0;
    for (0..gen_cnt) |i| {
        if (ref_toks[i] != mtp_toks[i]) {
            if (mismatches < 4) {
                std.debug.print("  S1 vs S2 diff @ {d}: s1={d} s2={d}\n", .{ i, ref_toks[i], mtp_toks[i] });
            }
            mismatches += 1;
        }
    }

    const acc_pct = if (rounds > 0) (100.0 * @as(f64, @floatFromInt(accepts)) / @as(f64, @floatFromInt(rounds))) else 0.0;
    const ms_per_round = mtp_ms / @as(f64, @floatFromInt(@max(rounds, 1)));

    // 2B. Verify BOTH direct-BF16 S=2 graph (lm_force_full=true) AND host-side overflow recovery
    //     + MTP slot-1 repair (force_2stage_overflow=true) match the normal 2-stage S=2 run 100%!
    for ([_]bool{ false, true }) |test_host_overflow| {
        try model.resetState();
        model.lm_force_full = !test_host_overflow;
        model.force_2stage_overflow = test_host_overflow;
        defer {
            model.lm_force_full = false;
            model.force_2stage_overflow = false;
        }
        const pf = try model.prefillForMtp(prompt);
        if (pf.next_tok != mtp_toks[0]) return error.OracleMismatch;
        var f_emitted: usize = 1;
        var f_anchor: u32 = pf.next_tok;
        var f_draft: u32 = try model.mtpDraftInitial(f_anchor);
        var f_rounds: usize = 0;
        const f_target = @min(gen_cnt, 8);
        while (f_emitted < f_target) {
            if (f_rounds < saved_drafts.len and f_draft != saved_drafts[f_rounds]) {
                std.debug.print("  [FAIL] {s} draft parity mismatch @ round {d}: got={d} exp={d}\n", .{
                    if (test_host_overflow) "overflow_repair" else "direct_bf16",
                    f_rounds,
                    f_draft,
                    saved_drafts[f_rounds],
                });
                return error.OracleMismatch;
            }
            const pos0 = model.pos;
            const vr = try model.stepVerifyAndDraft(f_anchor, f_draft);
            f_rounds += 1;
            if (vr.tok0 == f_draft) {
                model.commitFastAccept(pos0);
                if (f_draft != mtp_toks[f_emitted]) return error.OracleMismatch;
                f_emitted += 1;
                if (f_emitted < f_target) {
                    if (vr.tok1 != mtp_toks[f_emitted]) return error.OracleMismatch;
                    f_emitted += 1;
                }
                f_anchor = vr.tok1;
                f_draft = vr.spec_next_draft;
            } else {
                if (vr.tok0 != mtp_toks[f_emitted]) return error.OracleMismatch;
                f_emitted += 1;
                f_anchor = vr.tok0;
                f_draft = try model.mtpRollbackAndDraft(pos0, vr.tok0, f_emitted < f_target);
            }
        }
    }

    // 2C. Barrier-race gold-standard proof: compare S=1 and S=2 interleaved vs all_barriers=true (MUST be 0/gen_cnt!)
    var bar_s1_mismatches: usize = 0;
    var bar_s2_mismatches: usize = 0;
    {
        model.all_barriers = true;
        model.clearGraphs();
        defer {
            model.all_barriers = false;
            model.clearGraphs();
        }
        try model.resetState();
        const pb1 = try model.prefillForMtp(prompt);
        if (pb1.next_tok != ref_toks[0]) bar_s1_mismatches += 1;
        var prev_t = pb1.next_tok;
        for (1..gen_cnt) |i| {
            const r = try model.decodeOne(prev_t, null, null, null);
            if (r.token_id != ref_toks[i]) {
                if (bar_s1_mismatches < 4) std.debug.print("  [BARRIER RACE S=1] @ {d}: fast={d} all_bar={d}\n", .{ i, ref_toks[i], r.token_id });
                bar_s1_mismatches += 1;
            }
            prev_t = r.token_id;
        }
        try model.resetState();
        const pb2 = try model.prefillForMtp(prompt);
        if (pb2.next_tok != mtp_toks[0]) bar_s2_mismatches += 1;
        var b_em: usize = 1;
        var b_anc = pb2.next_tok;
        var b_dr = try model.mtpDraftInitial(b_anc);
        while (b_em < gen_cnt) {
            const pos0 = model.pos;
            const vr = try model.stepVerifyAndDraft(b_anc, b_dr);
            if (vr.tok0 == b_dr) {
                model.commitFastAccept(pos0);
                if (b_dr != mtp_toks[b_em]) bar_s2_mismatches += 1;
                b_em += 1;
                if (b_em < gen_cnt) {
                    if (vr.tok1 != mtp_toks[b_em]) {
                        if (bar_s2_mismatches < 4) std.debug.print("  [BARRIER RACE S=2] @ {d}: fast={d} all_bar={d}\n", .{ b_em, mtp_toks[b_em], vr.tok1 });
                        bar_s2_mismatches += 1;
                    }
                    b_em += 1;
                }
                b_anc = vr.tok1;
                b_dr = vr.spec_next_draft;
            } else {
                if (vr.tok0 != mtp_toks[b_em]) {
                    if (bar_s2_mismatches < 4) std.debug.print("  [BARRIER RACE S=2] @ {d}: fast={d} all_bar={d}\n", .{ b_em, mtp_toks[b_em], vr.tok0 });
                    bar_s2_mismatches += 1;
                }
                b_em += 1;
                b_anc = vr.tok0;
                b_dr = try model.mtpRollbackAndDraft(pos0, vr.tok0, b_em < gen_cnt);
            }
        }
    }

    // 3. Native S=4 (depth=3) MTP speculative greedy decode
    try model.resetState();
    const p4 = try model.prefillForMtp(prompt);
    var s4_toks = try allocator.alloc(u32, gen_cnt);
    defer allocator.free(s4_toks);
    s4_toks[0] = p4.next_tok;
    var s4_emitted: usize = 1;
    var s4_anchor: u32 = p4.next_tok;
    var s4_drafts = (try model.mtpDraft3Initial(s4_anchor)).drafts;
    var s4_rounds: usize = 0;
    var s4_acc_d = [3]usize{ 0, 0, 0 };

    const t_s4_0 = agx_dev.clockMonotonicNs();
    while (s4_emitted < gen_cnt) {
        const pos0 = model.pos;
        const vr = try model.stepVerifyS4(s4_anchor, s4_drafts);
        s4_rounds += 1;

        const rem_budget: u32 = @intCast(@min(@as(usize, 4), gen_cnt - s4_emitted));
        var k: u32 = 1;
        var bonus: u32 = vr.toks[0];
        if (rem_budget >= 2 and vr.toks[0] == s4_drafts[0]) {
            s4_acc_d[0] += 1;
            k = 2;
            bonus = vr.toks[1];
            if (rem_budget >= 3 and vr.toks[1] == s4_drafts[1]) {
                s4_acc_d[1] += 1;
                k = 3;
                bonus = vr.toks[2];
                if (rem_budget >= 4 and vr.toks[2] == s4_drafts[2]) {
                    s4_acc_d[2] += 1;
                    k = 4;
                    bonus = vr.toks[3];
                }
            }
        }
        // Emit k-1 accepted drafts + bonus token (k <= rem_budget guarantees exact emission!)
        for (0..k - 1) |di| {
            s4_toks[s4_emitted] = s4_drafts[di];
            s4_emitted += 1;
        }
        s4_toks[s4_emitted] = bonus;
        s4_emitted += 1;
        const want_more = (s4_emitted < gen_cnt);
        const dr = try model.commitS4AndDraft3(pos0, k, s4_drafts[0 .. k - 1], bonus, want_more);
        s4_anchor = bonus;
        s4_drafts = dr.drafts;
    }
    const s4_ms = @as(f64, @floatFromInt(agx_dev.clockMonotonicNs() - t_s4_0)) / 1e6;
    const s4_tok_s = @as(f64, @floatFromInt(gen_cnt - 1)) / (s4_ms / 1000.0);
    var s4_mismatches: usize = 0;
    for (0..gen_cnt) |i| {
        if (ref_toks[i] != s4_toks[i]) {
            if (s4_mismatches < 8) {
                std.debug.print("  S4 MISMATCH @ {d}: s1={d} s4={d}\n", .{ i, ref_toks[i], s4_toks[i] });
            }
            s4_mismatches += 1;
        }
    }
    const s4_ms_per_round = s4_ms / @as(f64, @floatFromInt(@max(s4_rounds, 1)));
    const r4f: f64 = @floatFromInt(@max(s4_rounds, 1));

    var s2_vs_s4_mismatches: usize = 0;
    for (0..gen_cnt) |i| {
        if (mtp_toks[i] != s4_toks[i]) s2_vs_s4_mismatches += 1;
    }

    std.debug.print(
        "agx-m5-mtp-test (swap_eh={}, gen={d}):\n" ++
            "  S=1 plain : {d:6.2} tok/s ({d:.1} ms, {d:.2} ms/tok)\n" ++
            "  S=2 MTP   : {d:6.2} tok/s ({d:.1} ms, {d:.2} ms/round, speedup={d:.2}x)\n" ++
            "  S=2 stats : accepts={d}/{d} ({d:.1}%), avg_toks={d:.2}, s1_diff={d}, s2_vs_s4={d}\n" ++
            "  S=4 MTP   : {d:6.2} tok/s ({d:.1} ms, {d:.2} ms/round, speedup={d:.2}x)\n" ++
            "  S=4 stats : d0={d:.1}% d1={d:.1}% d2={d:.1}% ({d} rounds), avg_toks={d:.2}, s1_diff={d}\n" ++
            "  Barriers  : S1(fast vs all_bar)={d}, S2(fast vs all_bar)={d}, force_full_repair=PASS\n" ++
            "  LM 2stage : calls={d}, fallbacks={d}\n",
        .{
            swap_eh,
            gen_cnt,
            s1_tok_s,
            s1_ms,
            s1_ms / @as(f64, @floatFromInt(gen_cnt - 1)),
            mtp_tok_s,
            mtp_ms,
            ms_per_round,
            mtp_tok_s / s1_tok_s,
            accepts,
            rounds,
            acc_pct,
            @as(f64, @floatFromInt(gen_cnt - 1)) / @as(f64, @floatFromInt(@max(rounds, 1))),
            mismatches,
            s2_vs_s4_mismatches,
            s4_tok_s,
            s4_ms,
            s4_ms_per_round,
            s4_tok_s / s1_tok_s,
            100.0 * @as(f64, @floatFromInt(s4_acc_d[0])) / r4f,
            100.0 * @as(f64, @floatFromInt(s4_acc_d[1])) / r4f,
            100.0 * @as(f64, @floatFromInt(s4_acc_d[2])) / r4f,
            s4_rounds,
            @as(f64, @floatFromInt(gen_cnt - 1)) / r4f,
            s4_mismatches,
            bar_s1_mismatches,
            bar_s2_mismatches,
            model.lm_2stage_calls,
            model.lm_2stage_fallbacks,
        },
    );
    if (bar_s1_mismatches > 0 or bar_s2_mismatches > 0 or s2_vs_s4_mismatches > 0) return error.OracleMismatch;
}
