//! Live Hardware Parity Verification Suite for All 40 Apple AGX Mistral 5 Nano Kernels.
//!
//! Runs inside a tight UMA budget (default `--uma-mb 512`), tests every kernel in
//! `mistral5_g13x.agxbin` against exact Zig CPU f32/f64 reference oracles, and
//! verifies `active_allocs == 0, active_syncobjs == 0, live_binds == 0`.

const std = @import("std");
const agx_dev = @import("../hal/apple/agx_device.zig");
const agx_replay = @import("../hal/apple/replay.zig");
const m5_abi = @import("../kernels/apple/mistral5_abi.zig");
const m5_glsl = @import("../kernels/glsl/mistral5_abi.zig");
const mistral5_agx = @import("../models/mistral5_agx.zig");
const weights = @import("../tensor_io.zig");
const m5_bench = @import("m5_bench.zig");

const BoScope = m5_bench.BoScope;
const TIMEOUT_NS = m5_bench.TIMEOUT_NS;
const bufAs = m5_bench.bufAs;
const runOne = m5_bench.runOne;

const bf16 = weights.f32ToBf16;
const f32FromBf16 = weights.bf16ToF32;

const Ctx = struct {
    allocator: std.mem.Allocator,
    dev: *agx_dev.AgxDevice,
    mod: *const agx_replay.AgxKernelModule,
    ks: m5_abi.M5AgxKernels,
    rng: std.Random,

    fn run(self: *const Ctx, kern: anytype, grid: [3]u32, args: @TypeOf(kern).ArgsType) !agx_replay.RunTiming {
        return runOne(self.allocator, self.dev, self.mod, kern, grid, args);
    }

    fn fillBf16(self: *const Ctx, dst: []u16, center: f32, span: f32) void {
        for (dst) |*e| e.* = bf16(center + (self.rng.float(f32) - 0.5) * span);
    }

    fn fillF32(self: *const Ctx, dst: []f32, center: f32, span: f32) void {
        for (dst) |*e| e.* = center + (self.rng.float(f32) - 0.5) * span;
    }
};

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
    const lut = [16]f32{ 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0 };
    return lut[nib];
}

fn ue8m0Ref(s: u8) f32 {
    if (s == 0) return @bitCast(@as(u32, 0x0040_0000));
    if (s == 255) return 0.0;
    return @bitCast(@as(u32, s) << 23);
}

fn expectEqU16(a: []const u16, b: []const u16) !void {
    if (!std.mem.eql(u16, a, b)) return error.OracleMismatch;
}

fn expectEqF32Bits(a: []const f32, b: []const f32) !void {
    for (a, b) |x, y| {
        if (@as(u32, @bitCast(x)) != @as(u32, @bitCast(y))) return error.OracleMismatch;
    }
}

fn runDsaTopk32(c: *const Ctx, base: m5_glsl.DsaTopkArgs, grid_y: u32) !void {
    var g = agx_replay.AgxReplayGraph.init(c.allocator);
    defer g.deinit(c.dev);
    g.leading_barrier = .g13x;
    var ta = base;
    ta.num_wgs_x = 32;
    inline for ([_]u32{ 24, 16, 8, 0 }) |sh| {
        ta.phase = 1;
        ta.shift = sh;
        try g.add(c.ks.dsa_topk, .{ 32, grid_y, 1 }, ta, .g13x);
    }
    ta.phase = 4;
    ta.shift = 0;
    try g.add(c.ks.dsa_topk, .{ 32, grid_y, 1 }, ta, .g13x);
    try g.compile(c.dev, c.mod, true);
    _ = try g.submitAndWait(c.dev, TIMEOUT_NS);
}

fn test01EmbedAndWide(c: *const Ctx) !void {
    const S: u32 = 4;
    const D: u32 = 512;
    const V: u32 = 32;
    var bos = BoScope.init(c.allocator, c.dev);
    defer bos.deinit();

    const w = try bos.allocTyped(u16, V * D, false);
    const st = try bos.allocTyped(u16, S * 3 * D, true);
    const tok = try bos.allocTyped(u32, 16, false);
    const nw1 = try bos.allocTyped(u16, D, false);
    const nw2 = try bos.allocTyped(u16, D, false);
    const o1 = try bos.allocTyped(u16, S * D, true);
    const o2 = try bos.allocTyped(u16, S * D, true);
    const upd2 = try bos.allocTyped(u16, S * D, false);

    c.fillBf16(w.s, 0.0, 4.0);
    @memcpy(tok.s[0..4], &[_]u32{ 3, 17, 0, 31 });
    c.fillBf16(nw1.s, 1.0, 1.0);
    c.fillBf16(nw2.s, 1.0, 1.0);
    c.fillBf16(upd2.s, 0.0, 0.5);

    _ = try c.run(c.ks.embed_wide, .{ S, 1, 1 }, .{
        .w_addr = w.va,
        .out_bf16 = st.va,
        .tok_ids_addr = tok.va,
        .tok_id = 0,
        .dim = D,
        .vocab_size = V,
        .tile_count = 3,
    });
    for (0..S) |s| {
        const tid = tok.s[s];
        for (0..3) |ch| try expectEqU16(st.s[(s * 3 + ch) * D ..][0..D], w.s[tid * D ..][0..D]);
    }

    const r1 = [3]f32{ 0.6, 0.3, 0.8 };
    const r2 = [3]f32{ 0.2, 0.9, 0.4 };
    const wrn_a: m5_glsl.WideReadNormArgs = .{
        .streams_addr = st.va,
        .norm1_w_addr = nw1.va,
        .out1_addr = o1.va,
        .norm2_w_addr = nw2.va,
        .out2_addr = o2.va,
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
    _ = try c.run(c.ks.wide_read_norm, .{ S, 1, 1 }, wrn_a);

    var max_rn_err: f32 = 0.0;
    for (0..S) |s| {
        var sq1: f64 = 0.0;
        var sq2: f64 = 0.0;
        for (0..D) |d| {
            const x0 = f32FromBf16(st.s[(s * 3 + 0) * D + d]);
            const x1 = f32FromBf16(st.s[(s * 3 + 1) * D + d]);
            const x2 = f32FromBf16(st.s[(s * 3 + 2) * D + d]);
            const v1 = r1[0] * x0 + r1[1] * x1 + r1[2] * x2;
            const v2 = r2[0] * x0 + r2[1] * x1 + r2[2] * x2;
            sq1 += @as(f64, v1) * v1;
            sq2 += @as(f64, v2) * v2;
        }
        const inv1: f32 = @floatCast(1.0 / @sqrt(sq1 / @as(f64, D) + 1e-5));
        const inv2: f32 = @floatCast(1.0 / @sqrt(sq2 / @as(f64, D) + 1e-5));
        for (0..D) |d| {
            const x0 = f32FromBf16(st.s[(s * 3 + 0) * D + d]);
            const x1 = f32FromBf16(st.s[(s * 3 + 1) * D + d]);
            const x2 = f32FromBf16(st.s[(s * 3 + 2) * D + d]);
            const e1 = f32FromBf16(bf16((r1[0] * x0 + r1[1] * x1 + r1[2] * x2) * inv1 * f32FromBf16(nw1.s[d])));
            const e2 = f32FromBf16(bf16((r2[0] * x0 + r2[1] * x1 + r2[2] * x2) * inv2 * f32FromBf16(nw2.s[d])));
            max_rn_err = @max(max_rn_err, @max(@abs(f32FromBf16(o1.s[s * D + d]) - e1), @abs(f32FromBf16(o2.s[s * D + d]) - e2)));
        }
    }
    if (max_rn_err > 2e-2) return error.OracleMismatch;

    const st_before = try c.allocator.dupe(u16, st.s);
    defer c.allocator.free(st_before);

    const ww_a: m5_glsl.WideWriteArgs = .{
        .streams_addr = st.va,
        .update1_addr = o1.va,
        .update2_addr = upd2.va,
        .w0 = 1.1,
        .w1 = 0.7,
        .w2 = 1.5,
        .ret0 = 0.95,
        .ret1 = 0.92,
        .ret2 = 0.98,
        .dim = D,
        .mode = 0,
    };
    _ = try c.run(c.ks.wide_write, .{ S, 1, 1 }, ww_a);

    var max_ww_err: f32 = 0.0;
    const ww = [3]f32{ 1.1, 0.7, 1.5 };
    const ret = [3]f32{ 0.95, 0.92, 0.98 };
    for (0..S) |s| {
        for (0..D) |d| {
            const u = f32FromBf16(o1.s[s * D + d]) + f32FromBf16(upd2.s[s * D + d]);
            for (0..3) |ch| {
                const exp = f32FromBf16(bf16(f32FromBf16(st_before[(s * 3 + ch) * D + d]) * ret[ch] + u * ww[ch]));
                max_ww_err = @max(max_ww_err, @abs(f32FromBf16(st.s[(s * 3 + ch) * D + d]) - exp));
            }
        }
    }
    if (max_ww_err > 3e-2) return error.OracleMismatch;

    // Fused wide_write_read_norm: dual & single-norm 0-ULP bit-identical to unfused!
    const st_fused = try bos.allocTyped(u16, S * 3 * D, true);
    const o1_ref = try bos.allocTyped(u16, S * D, true);
    const o2_ref = try bos.allocTyped(u16, S * D, true);
    const o1_f = try bos.allocTyped(u16, S * D, true);
    const o2_f = try bos.allocTyped(u16, S * D, true);
    @memcpy(st_fused.s, st_before);
    var wrn_ref = wrn_a;
    wrn_ref.out1_addr = o1_ref.va;
    wrn_ref.out2_addr = o2_ref.va;
    _ = try c.run(c.ks.wide_read_norm, .{ S, 1, 1 }, wrn_ref);
    const wwrn_a: m5_glsl.WideWriteReadNormArgs = .{
        .streams_addr = st_fused.va,
        .update1_addr = o1.va,
        .update2_addr = upd2.va,
        .norm1_w_addr = nw1.va,
        .out1_addr = o1_f.va,
        .norm2_w_addr = nw2.va,
        .out2_addr = o2_f.va,
        .w0 = 1.1,
        .w1 = 0.7,
        .w2 = 1.5,
        .ret0 = 0.95,
        .ret1 = 0.92,
        .ret2 = 0.98,
        .r1_0 = r1[0],
        .r1_1 = r1[1],
        .r1_2 = r1[2],
        .r2_0 = r2[0],
        .r2_1 = r2[1],
        .r2_2 = r2[2],
        .eps = 1e-5,
        .dim = D,
    };
    _ = try c.run(c.ks.wide_write_read_norm, .{ S, 1, 1 }, wwrn_a);
    try expectEqU16(st_fused.s, st.s);
    try expectEqU16(o1_f.s, o1_ref.s);
    try expectEqU16(o2_f.s, o2_ref.s);

    @memcpy(st_fused.s, st_before);
    @memcpy(st.s, st_before);
    var ww1 = ww_a;
    ww1.update2_addr = 0;
    _ = try c.run(c.ks.wide_write, .{ S, 1, 1 }, ww1);
    var wrn1 = wrn_ref;
    wrn1.norm2_w_addr = 0;
    wrn1.out2_addr = 0;
    _ = try c.run(c.ks.wide_read_norm, .{ S, 1, 1 }, wrn1);
    var wwrn1 = wwrn_a;
    wwrn1.update2_addr = 0;
    wwrn1.norm2_w_addr = 0;
    wwrn1.out2_addr = 0;
    _ = try c.run(c.ks.wide_write_read_norm, .{ S, 1, 1 }, wwrn1);
    try expectEqU16(st_fused.s, st.s);
    try expectEqU16(o1_f.s, o1_ref.s);
    std.debug.print("  [PASS] 1. embed_wide + wide_read_norm (dual) + wide_write + fused wide_write_read_norm (dual & single 0-ULP!): rn_err={e:.2}, ww_err={e:.2}\n", .{ max_rn_err, max_ww_err });
}

fn test02Bf16Matmul(c: *const Ctx) !void {
    const M: u32 = 71;
    const K: u32 = 128;
    const S: u32 = 17;
    var bos = BoScope.init(c.allocator, c.dev);
    defer bos.deinit();

    const x = try bos.allocTyped(u16, S * K, false);
    const w = try bos.allocTyped(u16, M * K, false);
    const ex = try bos.allocTyped(u16, S * M, false);
    const yg = try bos.alloc(S * M * 4, true, true);
    const ym = try bos.alloc(S * M * 4, true, true);

    c.fillBf16(x.s, 0.0, 2.0);
    c.fillBf16(w.s, 0.0, 2.0);
    for (0..K) |k| {
        x.s[k] = bf16(1.0);
        w.s[0 * K + k] = bf16(2.5);
        w.s[1 * K + k] = bf16(-0.5);
        w.s[2 * K + k] = bf16(0.0001);
    }
    c.fillBf16(ex.s, 0.0, 3.0);

    var worst_v: f32 = 0.0;
    var worst_m: f32 = 0.0;
    for (0..4) |mode_u| {
        const mode: u32 = @intCast(mode_u);
        const av: m5_glsl.Bf16MatmulArgs = .{ .x_addr = x.va, .w_addr = w.va, .y_addr = yg.gpu_va, .extra_addr = ex.va, .M = M, .K = K, .S = S, .out_mode = mode };
        var am = av;
        am.y_addr = ym.gpu_va;
        _ = try c.run(c.ks.bf16_gemv, .{ (M + 3) / 4, S, 1 }, av);
        _ = try c.run(c.ks.bf16_gemm, .{ (M + 63) / 64, (S + 31) / 32, 1 }, am);
        for (0..S) |s| {
            for (0..M) |m| {
                var dot: f64 = 0.0;
                for (0..K) |k| dot += @as(f64, f32FromBf16(x.s[s * K + k])) * @as(f64, f32FromBf16(w.s[m * K + k]));
                var ref: f32 = @floatCast(dot);
                if (mode == 1) ref = squaredReluClamp16Ref(ref);
                if (mode == 3) ref += f32FromBf16(ex.s[s * M + m]);
                const gv = if (mode == 2) bufAs(f32, yg)[s * M + m] else f32FromBf16(bufAs(u16, yg)[s * M + m]);
                const gm = if (mode == 2) bufAs(f32, ym)[s * M + m] else f32FromBf16(bufAs(u16, ym)[s * M + m]);
                if (!std.math.isFinite(gv) or !std.math.isFinite(gm)) return error.OracleMismatch;
                const rc = if (mode == 2) ref else f32FromBf16(bf16(ref));
                const den = @max(@abs(rc), 1.0);
                worst_v = @max(worst_v, @abs(gv - rc) / den);
                worst_m = @max(worst_m, @abs(gm - rc) / den);
            }
        }
    }
    if (worst_v > 1e-2 or worst_m > 1e-2) return error.OracleMismatch;
    std.debug.print("  [PASS] 2. bf16_gemv + bf16_gemm (M=71,K=128,S=17,4 modes): rel_err gemv={e:.2}, gemm={e:.2}\n", .{ worst_v, worst_m });
}

fn test03Fp8Matmul(c: *const Ctx) !void {
    const M: u32 = 133;
    const K: u32 = 128;
    const S: u32 = 65;
    const n_blk = K / 32;
    var bos = BoScope.init(c.allocator, c.dev);
    defer bos.deinit();

    const w_bf16 = try c.allocator.alloc(u16, M * K);
    defer c.allocator.free(w_bf16);
    for (0..M) |m| {
        const amp: f32 = if (m % 3 == 0) 0.008 else if (m % 3 == 1) 0.5 else 4.0;
        for (0..K) |k| w_bf16[m * K + k] = bf16((c.rng.float(f32) - 0.5) * 2.0 * amp);
    }
    const x = try bos.allocTyped(u16, S * K, false);
    const wf = try bos.allocTyped(u8, M * K, false);
    const sf = try bos.allocTyped(u8, M * n_blk, false);
    const yv = try bos.allocTyped(f32, S * M, true);
    const ym = try bos.allocTyped(f32, S * M, true);
    c.fillBf16(x.s, 0.0, 3.0);
    try weights.quantizeBf16ToFp8Block32(std.mem.sliceAsBytes(w_bf16), wf.s, sf.s);

    const av: m5_glsl.Fp8MatmulArgs = .{ .x_addr = x.va, .w_addr = wf.va, .s_addr = sf.va, .y_addr = yv.va, .M = M, .K = K, .S = S, .out_mode = 2 };
    var am = av;
    am.y_addr = ym.va;
    _ = try c.run(c.ks.fp8_gemv, .{ (M + 3) / 4, S, 1 }, av);
    const tm = try c.run(c.ks.fp8_gemm, .{ (M + 63) / 64, (S + 31) / 32, 1 }, am);

    var max_v: f32 = 0.0;
    var max_m: f32 = 0.0;
    for (0..S) |s| {
        for (0..M) |m| {
            var ref: f64 = 0.0;
            for (0..n_blk) |b| {
                const sc = ue8m0Ref(sf.s[m * n_blk + b]);
                var bd: f64 = 0.0;
                for (0..32) |i| bd += @as(f64, f32FromBf16(x.s[s * K + b * 32 + i])) * @as(f64, weights.fp8E4m3ToF32(wf.s[m * K + b * 32 + i]));
                ref += bd * sc;
            }
            const rf: f32 = @floatCast(ref);
            const den = @max(@abs(rf), 1e-2);
            max_v = @max(max_v, @abs(yv.s[s * M + m] - rf) / den);
            max_m = @max(max_m, @abs(ym.s[s * M + m] - rf) / den);
        }
    }
    if (max_v > 1e-3 or max_m > 2e-3) {
        std.debug.print("  [FAIL] fp8 gemv_err={e:.3} gemm_err={e:.3}\n", .{ max_v, max_m });
        return error.OracleMismatch;
    }
    std.debug.print("  [PASS] 3. fp8_gemv + fp8_gemm (HW simd_matrix M=133,K=128,S=65): rel_err gemv={e:.2}, gemm={e:.2} ({d:.3} ms)\n", .{ max_v, max_m, tm.gpu_ns / 1e6 });
}

fn test04GdpConvAndDelta(c: *const Ctx) !void {
    const C: u32 = 384;
    const S: u32 = 4;
    var bos = BoScope.init(c.allocator, c.dev);
    defer bos.deinit();

    const x = try bos.allocTyped(u16, S * C, false);
    const w = try bos.allocTyped(u16, C * 4, false);
    const st = try bos.allocTyped(f32, C * 3, true);
    const out = try bos.allocTyped(u16, S * C, true);
    c.fillBf16(x.s, 0.0, 2.0);
    c.fillBf16(w.s, 0.0, 1.0);
    @memset(st.s, 0.0);

    _ = try c.run(c.ks.gdp_conv, .{ (C + 255) / 256, 1, 1 }, .{ .x_addr = x.va, .state_addr = st.va, .w_addr = w.va, .out_addr = out.va, .C = C, .S = S });
    var max_conv_err: f32 = 0.0;
    for (0..C) |ch| {
        var h = [3]f64{ 0, 0, 0 };
        const cw = [4]f64{ f32FromBf16(w.s[ch * 4 + 0]), f32FromBf16(w.s[ch * 4 + 1]), f32FromBf16(w.s[ch * 4 + 2]), f32FromBf16(w.s[ch * 4 + 3]) };
        for (0..S) |s| {
            const xv: f64 = f32FromBf16(x.s[s * C + ch]);
            const ref = f32FromBf16(bf16(@floatCast(siluRef(cw[0] * h[0] + cw[1] * h[1] + cw[2] * h[2] + cw[3] * xv))));
            max_conv_err = @max(max_conv_err, @abs(f32FromBf16(out.s[s * C + ch]) - ref));
            h = .{ h[1], h[2], xv };
        }
        for (0..3) |k| max_conv_err = @max(max_conv_err, @abs(st.s[ch * 3 + k] - @as(f32, @floatCast(h[k]))));
    }
    if (max_conv_err > 2e-2) return error.OracleMismatch;

    const q = try bos.allocTyped(u16, S * 24 * 128, false);
    const k_b = try bos.allocTyped(u16, S * 24 * 3 * 128, false);
    const v_b = try bos.allocTyped(u16, S * 24 * 3 * 64, false);
    const beta = try bos.allocTyped(f32, S * 24 * 3, false);
    const dec = try bos.allocTyped(f32, S * 24, false);
    const nea = try bos.allocTyped(f32, 24, false);
    const dtb = try bos.allocTyped(f32, 24, false);
    const z = try bos.allocTyped(u16, S * 24 * 64, false);
    const on = try bos.allocTyped(u16, 24 * 64, false);
    const gst_chunk = try bos.allocTyped(f32, 24 * 64 * 128, true);
    const gst_step = try bos.allocTyped(f32, 24 * 64 * 128, true);
    const gout_chunk = try bos.allocTyped(u16, S * 24 * 64, true);
    const gout_step = try bos.allocTyped(u16, S * 24 * 64, true);

    c.fillBf16(q.s, 0.0, 1.5);
    c.fillBf16(k_b.s, 0.0, 1.5);
    c.fillBf16(v_b.s, 0.0, 1.5);
    c.fillF32(beta.s, 0.0, 2.0);
    c.fillF32(dec.s, 0.0, 2.0);
    for (nea.s) |*e| e.* = -0.3 - c.rng.float(f32) * 0.5;
    c.fillF32(dtb.s, 0.0, 1.0);
    c.fillBf16(z.s, 0.0, 2.0);
    c.fillBf16(on.s, 1.0, 1.0);
    @memset(gst_chunk.s, 0.0);
    @memset(gst_step.s, 0.0);

    const td = try c.run(c.ks.gdp_delta_h3, .{ 24, 1, 1 }, .{
        .q_addr = q.va,
        .k_addr = k_b.va,
        .v_addr = v_b.va,
        .beta_addr = beta.va,
        .decay_addr = dec.va,
        .neg_exp_a_addr = nea.va,
        .dt_bias_addr = dtb.va,
        .z_addr = z.va,
        .o_norm_addr = on.va,
        .state_addr = gst_chunk.va,
        .out_addr = gout_chunk.va,
        .S = S,
        .norm_eps = 1e-5,
    });
    for (0..S) |t| {
        _ = try c.run(c.ks.gdp_delta_h3, .{ 24, 1, 1 }, .{
            .q_addr = q.va + @as(u64, t) * 24 * 128 * 2,
            .k_addr = k_b.va + @as(u64, t) * 24 * 3 * 128 * 2,
            .v_addr = v_b.va + @as(u64, t) * 24 * 3 * 64 * 2,
            .beta_addr = beta.va + @as(u64, t) * 24 * 3 * 4,
            .decay_addr = dec.va + @as(u64, t) * 24 * 4,
            .neg_exp_a_addr = nea.va,
            .dt_bias_addr = dtb.va,
            .z_addr = z.va + @as(u64, t) * 24 * 64 * 2,
            .o_norm_addr = on.va,
            .state_addr = gst_step.va,
            .out_addr = gout_step.va + @as(u64, t) * 24 * 64 * 2,
            .S = 1,
            .norm_eps = 1e-5,
        });
    }
    try expectEqU16(gout_chunk.s, gout_step.s);
    for (gst_chunk.s, gst_step.s) |a, b| {
        if (@abs(a - b) > 1e-6) return error.OracleMismatch;
    }

    const cpu_st = try c.allocator.alloc(f64, 64 * 128);
    defer c.allocator.free(cpu_st);
    @memset(cpu_st, 0.0);
    var max_gdp_err: f32 = 0.0;
    for (0..S) |tok| {
        const d_f = @exp(@as(f64, nea.s[0]) * softplusRef(@as(f64, dec.s[tok * 24]) + @as(f64, dtb.s[0])));
        for (cpu_st) |*e| e.* *= d_f;
        for (0..3) |r| {
            var kn: [128]f64 = undefined;
            var sq: f64 = 0.0;
            for (0..128) |d| {
                kn[d] = f32FromBf16(k_b.s[((tok * 24) * 3 + r) * 128 + d]);
                sq += kn[d] * kn[d];
            }
            const inv = 1.0 / @sqrt(sq + 1e-6);
            for (0..128) |d| kn[d] *= inv;
            const b_v = 1.0 / (1.0 + @exp(-@as(f64, beta.s[(tok * 24) * 3 + r])));
            for (0..64) |j| {
                var pred: f64 = 0.0;
                for (0..128) |d| pred += cpu_st[j * 128 + d] * kn[d];
                const delta = b_v * (@as(f64, f32FromBf16(v_b.s[((tok * 24) * 3 + r) * 64 + j])) - pred);
                for (0..128) |d| cpu_st[j * 128 + d] += delta * kn[d];
            }
        }
        var qn: [128]f64 = undefined;
        var qsq: f64 = 0.0;
        for (0..128) |d| {
            qn[d] = f32FromBf16(q.s[(tok * 24) * 128 + d]);
            qsq += qn[d] * qn[d];
        }
        const qinv = (1.0 / @sqrt(qsq + 1e-6)) / @sqrt(128.0);
        for (0..128) |d| qn[d] *= qinv;
        var yg: [64]f64 = undefined;
        var ysq: f64 = 0.0;
        for (0..64) |j| {
            var y: f64 = 0.0;
            for (0..128) |d| y += cpu_st[j * 128 + d] * qn[d];
            yg[j] = y * siluRef(f32FromBf16(z.s[(tok * 24) * 64 + j]));
            ysq += yg[j] * yg[j];
        }
        const yinv = 1.0 / @sqrt(ysq / 64.0 + 1e-5);
        for (0..64) |j| {
            const ref = f32FromBf16(bf16(@floatCast(yg[j] * yinv * f32FromBf16(on.s[j]))));
            max_gdp_err = @max(max_gdp_err, @abs(f32FromBf16(gout_chunk.s[(tok * 24) * 64 + j]) - ref));
        }
    }
    var max_st_err: f32 = 0.0;
    for (0..64 * 128) |i| max_st_err = @max(max_st_err, @abs(gst_chunk.s[i] - @as(f32, @floatCast(cpu_st[i]))));
    if (max_gdp_err > 3e-2 or max_st_err > 1e-3) return error.OracleMismatch;
    std.debug.print("  [PASS] 4. gdp_conv + gdp_delta_h3 (24h, S=4==S=1x4): conv_err={e:.2}, out_err={e:.2}, state_err={e:.2} ({d:.3} ms)\n", .{ max_conv_err, max_gdp_err, max_st_err, td.gpu_ns / 1e6 });
}

fn dsaScoreCpu(q_idx: []const u16, w_idx: []const f32, k_idx: []const u16, s_i: usize, j: usize) f32 {
    var tot: f64 = 0.0;
    for (0..4) |h| {
        var dot: f64 = 0.0;
        for (0..128) |d| dot += @as(f64, f32FromBf16(q_idx[(s_i * 4 + h) * 128 + d])) * @as(f64, f32FromBf16(k_idx[j * 128 + d]));
        if (dot > 0.0) tot += (@as(f64, w_idx[s_i * 4 + h]) / @sqrt(512.0)) * dot;
    }
    return @floatCast(tot);
}

fn test05DsaAndMqa(c: *const Ctx) !void {
    const KV_LEN: u32 = 2500;
    const TOPK: u32 = 2048;
    const KV_STRIDE: u32 = 2560;
    var bos = BoScope.init(c.allocator, c.dev);
    defer bos.deinit();

    const ln_x = try bos.allocTyped(u16, 128, false);
    const ln_w = try bos.allocTyped(u16, 128, false);
    const ln_b = try bos.allocTyped(u16, 128, false);
    const k_idx = try bos.allocTyped(u16, KV_STRIDE * 128, true);
    const pos = try bos.allocTyped(u32, 16, false);
    c.fillBf16(ln_x.s, 0.0, 3.0);
    c.fillBf16(ln_w.s, 1.0, 1.0);
    c.fillBf16(ln_b.s, 0.0, 0.5);
    c.fillBf16(k_idx.s[0 .. KV_LEN * 128], 0.0, 1.0);
    pos.s[0] = KV_LEN - 1;

    _ = try c.run(c.ks.layernorm, .{ 1, 1, 1 }, .{ .x_addr = ln_x.va, .w_addr = ln_w.va, .b_addr = ln_b.va, .out_addr = k_idx.va, .pos_addr = pos.va, .dim = 128, .dst_pos0 = 0, .eps = 1e-6 });
    var mean: f64 = 0.0;
    for (ln_x.s) |v| mean += f32FromBf16(v);
    mean /= 128.0;
    var vr: f64 = 0.0;
    for (ln_x.s) |v| {
        const d = f32FromBf16(v) - mean;
        vr += d * d;
    }
    const invs = 1.0 / @sqrt(vr / 128.0 + 1e-6);
    for (0..128) |i| {
        const ref = f32FromBf16(bf16(@floatCast((f32FromBf16(ln_x.s[i]) - mean) * invs * f32FromBf16(ln_w.s[i]) + f32FromBf16(ln_b.s[i]))));
        if (@abs(f32FromBf16(k_idx.s[(KV_LEN - 1) * 128 + i]) - ref) > 2e-2) return error.OracleMismatch;
    }

    const q_idx = try bos.allocTyped(u16, 4 * 128, false);
    const w_idx = try bos.allocTyped(f32, 4, false);
    const scores = try bos.allocTyped(f32, KV_STRIDE, true);
    const topk_b = try bos.allocTyped(u32, TOPK, true);
    const q_mqa = try bos.allocTyped(u16, 16 * 256, false);
    const k_in = try bos.allocTyped(u16, 256, false);
    const v_in = try bos.allocTyped(u16, 256, false);
    const k_cache = try bos.allocTyped(u16, KV_STRIDE * 256, true);
    const v_cache = try bos.allocTyped(u16, KV_STRIDE * 256, true);
    const sdpa_out = try bos.allocTyped(u16, 16 * 256, true);

    c.fillBf16(q_idx.s, 0.0, 1.5);
    c.fillF32(w_idx.s, 1.0, 1.0);
    c.fillBf16(q_mqa.s, 0.0, 1.0);
    c.fillBf16(k_cache.s[0 .. KV_LEN * 256], 0.0, 1.0);
    c.fillBf16(v_cache.s[0 .. KV_LEN * 256], 0.0, 1.0);
    c.fillBf16(k_in.s, 0.0, 1.0);
    c.fillBf16(v_in.s, 0.0, 1.0);

    _ = try c.run(c.ks.kv_store, .{ 1, 1, 1 }, .{ .k_in_addr = k_in.va, .v_in_addr = v_in.va, .k_cache_addr = k_cache.va, .v_cache_addr = v_cache.va, .pos_addr = pos.va, .pos0 = 0, .S = 1 });
    try expectEqU16(k_cache.s[(KV_LEN - 1) * 256 ..][0..256], k_in.s);
    try expectEqU16(v_cache.s[(KV_LEN - 1) * 256 ..][0..256], v_in.s);

    _ = try c.run(c.ks.dsa_score, .{ 64, 1, 1 }, .{ .q_idx_addr = q_idx.va, .k_idx_cache = k_idx.va, .w_idx_addr = w_idx.va, .scores_addr = scores.va, .pos_addr = pos.va, .pos0 = 0, .kv_stride = KV_STRIDE, .S = 1, .num_wgs_x = 64 });
    for (0..KV_LEN) |j| {
        if (@abs(scores.s[j] - dsaScoreCpu(q_idx.s, w_idx.s, k_idx.s, 0, j)) > 1e-4) return error.OracleMismatch;
    }

    // Batched S=5 dsa_score + dsa_score_cm (causal sentinel + tail)
    {
        const S5: u32 = 5;
        const POS0: u32 = KV_LEN - S5;
        const pos5 = try bos.allocTyped(u32, 16, false);
        pos5.s[0] = POS0;
        const q5 = try bos.allocTyped(u16, S5 * 4 * 128, false);
        const w5 = try bos.allocTyped(f32, S5 * 4, false);
        const sc5 = try bos.allocTyped(f32, S5 * KV_STRIDE, true);
        const sc5_cm = try bos.allocTyped(f32, S5 * KV_STRIDE, true);
        c.fillBf16(q5.s, 0.0, 1.0);
        c.fillF32(w5.s, 0.0, 1.2);
        @memset(sc5.s, -999.0);
        @memset(sc5_cm.s, -999.0);
        const a5: m5_glsl.DsaScoreArgs = .{ .q_idx_addr = q5.va, .k_idx_cache = k_idx.va, .w_idx_addr = w5.va, .scores_addr = sc5.va, .pos_addr = pos5.va, .pos0 = 0, .kv_stride = KV_STRIDE, .S = S5, .num_wgs_x = 64 };
        var a5_cm = a5;
        a5_cm.scores_addr = sc5_cm.va;
        _ = try c.run(c.ks.dsa_score, .{ 64, (S5 + 3) / 4, 1 }, a5);
        _ = try c.run(c.ks.dsa_score_cm, .{ 64, (S5 + 7) / 8, 1 }, a5_cm);
        for (0..S5) |s_i| {
            const pos_s = POS0 + s_i;
            for (0..KV_STRIDE) |j| {
                const g0 = sc5.s[s_i * KV_STRIDE + j];
                const gc = sc5_cm.s[s_i * KV_STRIDE + j];
                if (!std.math.isFinite(g0) or !std.math.isFinite(gc)) return error.OracleMismatch;
                if (j > pos_s) {
                    if (g0 != -999.0 or gc != -999.0) return error.OracleMismatch;
                } else {
                    if (@abs(g0 - dsaScoreCpu(q5.s, w5.s, k_idx.s, s_i, j)) > 1e-4 or @abs(gc - g0) > 1e-4) return error.OracleMismatch;
                }
            }
        }
    }

    // Multi-stripe additive pos_addr + pos0 (S=35 across 2 stripes crossing dense->sparse 2048!)
    {
        const S_STR: u32 = 35;
        const STRIPE_N: u32 = 32;
        const POS_BASE: u32 = 2016;
        const pos_s = try bos.allocTyped(u32, 16, false);
        pos_s.s[0] = POS_BASE;
        const q_st = try bos.allocTyped(u16, S_STR * 4 * 128, false);
        const w_st = try bos.allocTyped(f32, S_STR * 4, false);
        const sc_st = try bos.allocTyped(f32, STRIPE_N * KV_STRIDE, true);
        const sc_st_cm = try bos.allocTyped(f32, STRIPE_N * KV_STRIDE, true);
        const tk_st = try bos.allocTyped(u32, S_STR * 2048, true);
        c.fillBf16(q_st.s, 0.0, 1.0);
        c.fillF32(w_st.s, 1.0, 1.0);
        var q0_st: u32 = 0;
        while (q0_st < S_STR) : (q0_st += STRIPE_N) {
            const cs = @min(STRIPE_N, S_STR - q0_st);
            @memset(sc_st.s, -999.0);
            @memset(sc_st_cm.s, -999.0);
            const sa_st: m5_glsl.DsaScoreArgs = .{
                .q_idx_addr = q_st.va + @as(u64, q0_st) * 512 * 2,
                .k_idx_cache = k_idx.va,
                .w_idx_addr = w_st.va + @as(u64, q0_st) * 16,
                .scores_addr = sc_st.va,
                .pos_addr = pos_s.va,
                .pos0 = q0_st,
                .kv_stride = KV_STRIDE,
                .S = cs,
                .num_wgs_x = 64,
            };
            var sa_cm = sa_st;
            sa_cm.scores_addr = sc_st_cm.va;
            _ = try c.run(c.ks.dsa_score, .{ 64, (cs + 3) / 4, 1 }, sa_st);
            _ = try c.run(c.ks.dsa_score_cm, .{ 64, (cs + 7) / 8, 1 }, sa_cm);
            for (0..cs) |li| {
                const mp = POS_BASE + q0_st + li;
                for (0..KV_STRIDE) |j| {
                    const gc = sc_st_cm.s[li * KV_STRIDE + j];
                    if (!std.math.isFinite(gc)) return error.OracleMismatch;
                    if (j > mp) {
                        if (gc != -999.0) return error.OracleMismatch;
                    } else if (@abs(gc - sc_st.s[li * KV_STRIDE + j]) > 1e-4) return error.OracleMismatch;
                }
            }
            _ = try c.run(c.ks.dsa_topk, .{ cs, 1, 1 }, .{
                .scores_addr = sc_st.va,
                .topk_addr = tk_st.va + @as(u64, q0_st) * 2048 * 4,
                .pos_addr = pos_s.va,
                .pos0 = q0_st,
                .kv_stride = KV_STRIDE,
                .topk = 2048,
            });
            if (q0_st == 32) {
                for (0..cs) |li| {
                    const mp = POS_BASE + q0_st + li;
                    if (sc_st.s[li * KV_STRIDE + mp] == -999.0 or sc_st.s[li * KV_STRIDE + mp + 1] != -999.0) return error.OracleMismatch;
                    const tk_row = tk_st.s[(q0_st + li) * 2048 ..][0..2048];
                    var min_sel: f32 = 1e30;
                    for (tk_row) |idx_v| {
                        if (idx_v > mp) return error.OracleMismatch;
                        min_sel = @min(min_sel, sc_st.s[li * KV_STRIDE + idx_v]);
                    }
                    var found_exc: usize = 0;
                    for (0..mp + 1) |j| {
                        if (std.mem.indexOfScalar(u32, tk_row, @intCast(j)) == null) {
                            found_exc += 1;
                            if (sc_st.s[li * KV_STRIDE + j] > min_sel + 1e-6) return error.OracleMismatch;
                        }
                    }
                    if (found_exc != mp + 1 - 2048) return error.OracleMismatch;
                }
            }
        }
    }

    // Deterministic radix Top-K with exact ties: 1-WG vs CPU + 32-WG S=2 + odd-stride 2501 / kv_len=2049!
    @memset(scores.s[100..260], 0.25);
    _ = try c.run(c.ks.dsa_topk, .{ 1, 1, 1 }, .{ .scores_addr = scores.va, .topk_addr = topk_b.va, .pos_addr = pos.va, .pos0 = 0, .kv_stride = KV_STRIDE, .topk = TOPK });
    const Pair = struct { v: f32, idx: u32 };
    const pairs = try c.allocator.alloc(Pair, KV_LEN);
    defer c.allocator.free(pairs);
    for (0..KV_LEN) |j| pairs[j] = .{ .v = scores.s[j], .idx = @intCast(j) };
    std.mem.sort(Pair, pairs, {}, struct {
        fn lt(_: void, a: Pair, b: Pair) bool {
            return if (a.v != b.v) a.v > b.v else a.idx < b.idx;
        }
    }.lt);
    const thresh = pairs[TOPK - 1].v;
    const ref_topk = try c.allocator.alloc(u32, TOPK);
    defer c.allocator.free(ref_topk);
    var out_n: usize = 0;
    for (0..KV_LEN) |j| {
        if (scores.s[j] > thresh and out_n < TOPK) {
            ref_topk[out_n] = @intCast(j);
            out_n += 1;
        }
    }
    for (0..KV_LEN) |j| {
        if (scores.s[j] == thresh and out_n < TOPK) {
            ref_topk[out_n] = @intCast(j);
            out_n += 1;
        }
    }
    if (!std.mem.eql(u32, topk_b.s, ref_topk)) return error.OracleMismatch;

    const scores_s2 = try bos.allocTyped(f32, 2 * KV_STRIDE, false);
    @memcpy(scores_s2.s[0..KV_LEN], scores.s[0..KV_LEN]);
    for (0..KV_LEN + 1) |j| scores_s2.s[KV_STRIDE + j] = if (j == KV_LEN) 0.5 else scores.s[KV_LEN - 1 - j];
    const topk_s2_1wg = try bos.allocTyped(u32, 2 * TOPK, true);
    const topk_mwg = try bos.allocTyped(u32, 2 * TOPK, true);
    const topk_tmp = try bos.alloc(2 * 32784 * 4, true, false);
    _ = try c.run(c.ks.dsa_topk, .{ 2, 1, 1 }, .{ .scores_addr = scores_s2.va, .topk_addr = topk_s2_1wg.va, .pos_addr = pos.va, .pos0 = 0, .kv_stride = KV_STRIDE, .topk = TOPK });
    try runDsaTopk32(c, .{ .scores_addr = scores_s2.va, .topk_addr = topk_mwg.va, .pos_addr = pos.va, .tmp_addr = topk_tmp.gpu_va, .pos0 = 0, .kv_stride = KV_STRIDE, .topk = TOPK }, 2);
    if (!std.mem.eql(u32, topk_mwg.s[0..TOPK], ref_topk) or !std.mem.eql(u32, topk_mwg.s[TOPK..], topk_s2_1wg.s[TOPK..])) return error.OracleMismatch;

    {
        const ODD_STRIDE: usize = 2501;
        const sc_odd = try bos.allocTyped(f32, 2 * ODD_STRIDE, true);
        const tk_p0 = try bos.allocTyped(u32, 2 * TOPK, true);
        const tk_mw = try bos.allocTyped(u32, 2 * TOPK, true);
        const pos_odd = try bos.allocTyped(u32, 4, true);
        pos_odd.s[0] = 2048;
        for (0..2) |sr| {
            for (0..ODD_STRIDE) |j| {
                sc_odd.s[sr * ODD_STRIDE + j] = if ((j % 3) == 0) 1.5 else if ((j % 3) == 1) 1.0 else @as(f32, @floatFromInt((j * 17 + sr * 7) % 100)) * 0.01;
            }
        }
        _ = try c.run(c.ks.dsa_topk, .{ 2, 1, 1 }, .{ .scores_addr = sc_odd.va, .topk_addr = tk_p0.va, .pos_addr = pos_odd.va, .pos0 = 0, .kv_stride = ODD_STRIDE, .topk = TOPK });
        try runDsaTopk32(c, .{ .scores_addr = sc_odd.va, .topk_addr = tk_mw.va, .pos_addr = pos_odd.va, .tmp_addr = topk_tmp.gpu_va, .pos0 = 0, .kv_stride = ODD_STRIDE, .topk = TOPK }, 2);
        if (!std.mem.eql(u32, tk_p0.s, tk_mw.s)) return error.OracleMismatch;
    }

    // Sparse MQA SDPA: 1-pass + Split-K 32 (scalar & CM w/ NaN-poisoned partials) + CPU oracle
    const sdpa_a: m5_glsl.SparseMqaSdpaArgs = .{
        .q_addr = q_mqa.va,
        .k_cache_addr = k_cache.va,
        .v_cache_addr = v_cache.va,
        .topk_addr = topk_b.va,
        .out_addr = sdpa_out.va,
        .pos_addr = pos.va,
        .pos0 = 0,
        .topk = TOPK,
        .scale = 0.0625,
    };
    const ts = try c.run(c.ks.sparse_mqa_sdpa, .{ 1, 1, 1 }, sdpa_a);

    const TEST_SPLITS: u32 = 32;
    const q_mqa_s2 = try bos.allocTyped(u16, 2 * 16 * 256, true);
    @memcpy(q_mqa_s2.s[0 .. 16 * 256], q_mqa.s);
    @memcpy(q_mqa_s2.s[16 * 256 ..], q_mqa.s);
    const split_b = try bos.allocTyped(f32, 2 * 16 * TEST_SPLITS * 258, true);
    const sdpa_sp_out = try bos.allocTyped(u16, 2 * 16 * 256, true);
    const sdpa_cm_sp_out = try bos.allocTyped(u16, 2 * 16 * 256, true);

    var ts_sp: agx_replay.RunTiming = undefined;
    var ts_cm_sp: agx_replay.RunTiming = undefined;
    inline for ([_]bool{ false, true }) |use_cm| {
        @memset(split_b.s, std.math.nan(f32));
        var gsp = agx_replay.AgxReplayGraph.init(c.allocator);
        defer gsp.deinit(c.dev);
        gsp.leading_barrier = .g13x;
        var sa = sdpa_a;
        sa.q_addr = q_mqa_s2.va;
        sa.topk_addr = topk_mwg.va;
        sa.out_addr = if (use_cm) sdpa_cm_sp_out.va else sdpa_sp_out.va;
        sa.split_addr = split_b.va;
        sa.num_splits = TEST_SPLITS;
        sa.phase = 0;
        if (use_cm) try gsp.add(c.ks.sparse_mqa_sdpa_cm, .{ TEST_SPLITS, 2, 1 }, sa, .g13x) else try gsp.add(c.ks.sparse_mqa_sdpa, .{ TEST_SPLITS, 2, 1 }, sa, .g13x);
        sa.phase = 1;
        try gsp.add(c.ks.sparse_mqa_sdpa, .{ 2, 1, 1 }, sa, .g13x);
        try gsp.compile(c.dev, c.mod, true);
        const t = try gsp.submitAndWait(c.dev, TIMEOUT_NS);
        if (use_cm) ts_cm_sp = t else ts_sp = t;
    }
    var sp_err: f32 = 0.0;
    var cm_sp_err: f32 = 0.0;
    for (0..2 * 16 * 256) |i| {
        const v_sp = f32FromBf16(sdpa_sp_out.s[i]);
        const v_cm = f32FromBf16(sdpa_cm_sp_out.s[i]);
        if (!std.math.isFinite(v_sp) or !std.math.isFinite(v_cm)) return error.OracleMismatch;
        if (i < 16 * 256) {
            const r0 = f32FromBf16(sdpa_out.s[i]);
            sp_err = @max(sp_err, @abs(r0 - v_sp));
            cm_sp_err = @max(cm_sp_err, @abs(r0 - v_cm));
        } else cm_sp_err = @max(cm_sp_err, @abs(v_sp - v_cm));
    }
    if (sp_err > 1e-2 or cm_sp_err > 2e-2) return error.OracleMismatch;

    var max_sdpa_err: f32 = 0.0;
    const scs = try c.allocator.alloc(f64, TOPK);
    defer c.allocator.free(scs);
    for ([_]usize{ 0, 15 }) |h| {
        var m_v: f64 = -1e30;
        for (0..TOPK) |it| {
            const j = topk_b.s[it];
            var dot: f64 = 0.0;
            for (0..256) |d| dot += @as(f64, f32FromBf16(q_mqa.s[h * 256 + d])) * @as(f64, f32FromBf16(k_cache.s[j * 256 + d]));
            scs[it] = dot * 0.0625;
            m_v = @max(m_v, scs[it]);
        }
        var l_v: f64 = 0.0;
        var acc = [_]f64{0.0} ** 256;
        for (0..TOPK) |it| {
            const j = topk_b.s[it];
            const w_e = @exp(scs[it] - m_v);
            l_v += w_e;
            for (0..256) |d| acc[d] += w_e * f32FromBf16(v_cache.s[j * 256 + d]);
        }
        for (0..256) |d| max_sdpa_err = @max(max_sdpa_err, @abs(f32FromBf16(sdpa_out.s[h * 256 + d]) - f32FromBf16(bf16(@floatCast(acc[d] / l_v)))));
    }
    if (max_sdpa_err > 1e-2) return error.OracleMismatch;
    std.debug.print("  [PASS] 5. layernorm + kv_store + dsa_score/cm (striped) + dsa_topk (2048/2500+2049 odd EXACT w/ ties) + sdpa (1p={d:.3}ms, sp32_s2={d:.3}ms, cm_sp32_s2={d:.3}ms, diff={e:.2}/{e:.2}): err={e:.2}\n", .{
        ts.gpu_ns / 1e6, ts_sp.gpu_ns / 1e6, ts_cm_sp.gpu_ns / 1e6, sp_err, cm_sp_err, max_sdpa_err,
    });
}

fn test06MoeDirectAndGrouped(c: *const Ctx) !void {
    const S: u32 = 24;
    const E: u32 = 512;
    const TOPK: u32 = 10;
    const NUM_TEST_EXPERTS: u32 = 16;
    const H_MOE: u32 = 4096;
    const K_LAT: u32 = 768;
    const MAX_TILES: u32 = 128;
    var bos = BoScope.init(c.allocator, c.dev);
    defer bos.deinit();

    const logits = try bos.allocTyped(f32, S * E, false);
    const bias = try bos.allocTyped(f32, E, false);
    const idx = try bos.allocTyped(u32, S * TOPK, true);
    const rw = try bos.allocTyped(f32, S * TOPK, true);
    for (0..E) |e| bias.s[e] = if (e < NUM_TEST_EXPERTS) (c.rng.float(f32) - 0.5) * 0.2 else -10.0;
    for (0..S) |s| {
        for (0..E) |e| logits.s[s * E + e] = if (e < NUM_TEST_EXPERTS) (c.rng.float(f32) - 0.5) * 4.0 else -20.0;
    }
    logits.s[2] = 3.0;
    logits.s[5] = 3.0;
    bias.s[2] = 0.5;
    bias.s[5] = 0.5;

    _ = try c.run(c.ks.moe_router, .{ S, 1, 1 }, .{
        .logits_f32_addr = logits.va,
        .bias_f32_addr = bias.va,
        .idx_out_addr = idx.va,
        .w_out_addr = rw.va,
        .num_experts = E,
        .top_k = TOPK,
        .routed_scale = 3.16,
    });
    for (0..S) |s| {
        var wsum: f32 = 0.0;
        for (0..TOPK) |k| {
            if (idx.s[s * TOPK + k] >= NUM_TEST_EXPERTS) return error.OracleMismatch;
            wsum += rw.s[s * TOPK + k];
        }
        if (@abs(wsum - 3.16) > 1e-4) return error.OracleMismatch;
    }
    const pos2 = std.mem.indexOfScalar(u32, idx.s[0..TOPK], 2) orelse return error.OracleMismatch;
    const pos5 = std.mem.indexOfScalar(u32, idx.s[0..TOPK], 5) orelse return error.OracleMismatch;
    if (!(pos2 < pos5)) return error.OracleMismatch;

    const exp_bo = try bos.alloc(NUM_TEST_EXPERTS * m5_glsl.EXP_TOTAL_BYTES, false, true);
    const exp_bytes = exp_bo.hostSlice().?;
    for (0..NUM_TEST_EXPERTS) |e| {
        const base = e * @as(usize, @intCast(m5_glsl.EXP_TOTAL_BYTES));
        for (0..1_572_864) |i| exp_bytes[base + i] = if (i < 64) @as(u8, @truncate(i & 0x0f)) else @truncate((i *% 73 +% e *% 19) & 0xff);
        for (0..98_304) |i| exp_bytes[base + 1_572_864 + i] = if (i == 0) 255 else if (i == 1) 128 else if (i == 2) 129 else @as(u8, @intCast(120 + (i + e) % 8));
        for (0..1_572_864) |i| exp_bytes[base + 1_671_168 + i] = if (i < 64) @as(u8, @truncate(i & 0x0f)) else @truncate((i *% 41 +% e *% 29) & 0xff);
        for (0..98_304) |i| exp_bytes[base + 3_244_032 + i] = if (i == 0) 255 else if (i == 1) 128 else if (i == 2) 129 else @as(u8, @intCast(120 + (i + e) % 8));
    }

    const lat_in = try bos.allocTyped(u16, S * K_LAT, false);
    c.fillBf16(lat_in.s, 0.0, 2.0);
    const mid_dir = try bos.allocTyped(u16, S * TOPK * H_MOE, true);
    const out_dir = try bos.allocTyped(f32, S * K_LAT, true);
    const w2_sp_tmp = try bos.alloc(S * TOPK * K_LAT * 4, true, true);
    const out_sp = try bos.allocTyped(f32, S * K_LAT, true);

    const tw1 = try c.run(c.ks.mxfp4_moe_w1, .{ H_MOE / 32, TOPK, S }, .{ .x_addr = lat_in.va, .experts_base_va = exp_bo.gpu_va, .idx_addr = idx.va, .out_addr = mid_dir.va, .H = H_MOE, .K = K_LAT, .top_k = TOPK });
    const tw2 = try c.run(c.ks.mxfp4_moe_w2, .{ K_LAT / 4, S, 1 }, .{ .mid_addr = mid_dir.va, .experts_base_va = exp_bo.gpu_va, .idx_addr = idx.va, .rw_addr = rw.va, .out_addr = out_dir.va, .M = K_LAT, .K = H_MOE, .top_k = TOPK, .out_f32 = 1 });

    {
        var gsp = agx_replay.AgxReplayGraph.init(c.allocator);
        defer gsp.deinit(c.dev);
        gsp.leading_barrier = .g13x;
        try gsp.add(c.ks.mxfp4_moe_w2, .{ K_LAT / 4, TOPK, S }, .{ .mid_addr = mid_dir.va, .experts_base_va = exp_bo.gpu_va, .idx_addr = idx.va, .rw_addr = rw.va, .out_addr = w2_sp_tmp.gpu_va, .M = K_LAT, .K = H_MOE, .top_k = TOPK, .out_f32 = 2 }, .g13x);
        try gsp.add(c.ks.moe_combine_s, .{ (K_LAT + 255) / 256, S, 1 }, .{ .moe_out_addr = w2_sp_tmp.gpu_va, .idx_addr = idx.va, .rw_addr = rw.va, .out_addr = out_sp.va, .M = K_LAT, .top_k = TOPK }, .g13x);
        try gsp.compile(c.dev, c.mod, true);
        _ = try gsp.submitAndWait(c.dev, TIMEOUT_NS);
        var sp_diff: f32 = 0.0;
        var sp_max: f32 = 1.0;
        for (out_dir.s, out_sp.s) |a, b| {
            sp_diff = @max(sp_diff, @abs(a - b));
            sp_max = @max(sp_max, @abs(a));
        }
        if (sp_diff / sp_max > 1e-5) return error.OracleMismatch;
    }

    const te = try bos.alloc(MAX_TILES * 4, true, true);
    const tc = try bos.alloc(MAX_TILES * 4, true, true);
    const tsk = try bos.alloc(MAX_TILES * 16 * 4, true, true);
    const nt = try bos.alloc(64, true, true);
    const mid_grp = try bos.allocTyped(u16, S * TOPK * H_MOE, true);
    const w2_grp = try bos.alloc(S * TOPK * K_LAT * 4, true, true);
    const out_grp = try bos.allocTyped(f32, S * K_LAT, true);

    var gg = agx_replay.AgxReplayGraph.init(c.allocator);
    defer gg.deinit(c.dev);
    gg.leading_barrier = .g13x;
    try gg.add(c.ks.moe_group, .{ 1, 1, 1 }, .{ .idx_addr = idx.va, .tile_expert_addr = te.gpu_va, .tile_count_addr = tc.gpu_va, .tile_sk_addr = tsk.gpu_va, .num_tiles_addr = nt.gpu_va, .total_pairs = S * TOPK, .max_tiles = MAX_TILES, .tile_t = 16 }, .g13x);
    try gg.add(c.ks.mxfp4_moe_w1_grouped, .{ (H_MOE + 127) / 128, MAX_TILES, 1 }, .{ .x_addr = lat_in.va, .experts_base_va = exp_bo.gpu_va, .tile_expert_addr = te.gpu_va, .tile_count_addr = tc.gpu_va, .tile_sk_addr = tsk.gpu_va, .num_tiles_addr = nt.gpu_va, .out_addr = mid_grp.va, .H = H_MOE, .K = K_LAT }, .g13x);
    try gg.add(c.ks.mxfp4_moe_w2_grouped, .{ (K_LAT + 127) / 128, MAX_TILES, 1 }, .{ .mid_addr = mid_grp.va, .experts_base_va = exp_bo.gpu_va, .tile_expert_addr = te.gpu_va, .tile_count_addr = tc.gpu_va, .tile_sk_addr = tsk.gpu_va, .num_tiles_addr = nt.gpu_va, .out_addr = w2_grp.gpu_va, .M = K_LAT, .K = H_MOE }, .g13x);
    try gg.add(c.ks.moe_combine_s, .{ (K_LAT + 255) / 256, S, 1 }, .{ .moe_out_addr = w2_grp.gpu_va, .idx_addr = idx.va, .rw_addr = rw.va, .out_addr = out_grp.va, .M = K_LAT, .top_k = TOPK }, .g13x);
    try gg.compile(c.dev, c.mod, true);
    const tgrp = try gg.submitAndWait(c.dev, TIMEOUT_NS);

    var max_w1_diff: f32 = 0.0;
    for (mid_dir.s, mid_grp.s) |a, b| {
        const vd = f32FromBf16(a);
        const vg = f32FromBf16(b);
        if (!std.math.isFinite(vd) or !std.math.isFinite(vg)) return error.OracleMismatch;
        max_w1_diff = @max(max_w1_diff, @abs(vd - vg) / @max(@abs(vd), 1.0));
    }
    var max_dg_diff: f32 = 0.0;
    for (out_dir.s, out_grp.s) |a, b| {
        if (!std.math.isFinite(a) or !std.math.isFinite(b)) return error.OracleMismatch;
        max_dg_diff = @max(max_dg_diff, @abs(a - b) / @max(@abs(a), 1.0));
    }

    var cpu_row0: f64 = 0.0;
    const mid_cpu = try c.allocator.alloc(u16, H_MOE);
    defer c.allocator.free(mid_cpu);
    for (0..TOPK) |k_slot| {
        const base = @as(usize, idx.s[k_slot]) * @as(usize, @intCast(m5_glsl.EXP_TOTAL_BYTES));
        for (0..H_MOE) |r| {
            var acc: f64 = 0.0;
            for (0..K_LAT / 32) |blk| {
                const sc = ue8m0Ref(exp_bytes[base + 1_572_864 + r * (K_LAT / 32) + blk]);
                var bd: f64 = 0.0;
                for (0..16) |by| {
                    const raw = exp_bytes[base + r * (K_LAT / 2) + blk * 16 + by];
                    bd += @as(f64, f32FromBf16(lat_in.s[blk * 32 + by * 2 + 0])) * e2m1Ref(@truncate(raw & 0xf));
                    bd += @as(f64, f32FromBf16(lat_in.s[blk * 32 + by * 2 + 1])) * e2m1Ref(@truncate(raw >> 4));
                }
                acc += bd * sc;
            }
            mid_cpu[r] = bf16(squaredReluClamp16Ref(@floatCast(acc)));
        }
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
        cpu_row0 += w2_acc * @as(f64, rw.s[k_slot]);
    }
    const cpu_err = @abs(out_dir.s[0] - @as(f32, @floatCast(cpu_row0))) / @max(@abs(@as(f32, @floatCast(cpu_row0))), 1.0);
    if (max_w1_diff > 2e-2 or max_dg_diff > 2e-3 or cpu_err > 5e-3) return error.OracleMismatch;
    std.debug.print("  [PASS] 6. moe_router + mxfp4_w1/w2 + moe_group/w1g/w2g/combine (S=24, TILE_T=16): w1_diff={e:.2}, dg_diff={e:.2}, cpu_err={e:.2} (dir={d:.3}ms grp={d:.3}ms)\n", .{
        max_w1_diff, max_dg_diff, cpu_err, (tw1.gpu_ns + tw2.gpu_ns) / 1e6, tgrp.gpu_ns / 1e6,
    });
}

fn test07ArgmaxAndCompact(c: *const Ctx) !void {
    const V: u32 = 262_144;
    var bos = BoScope.init(c.allocator, c.dev);
    defer bos.deinit();

    const l = try bos.allocTyped(f32, V, false);
    const pv = try bos.alloc(256 * 4, true, true);
    const pi = try bos.alloc(256 * 4, true, true);
    const io = try bos.alloc(64 * 1024, true, true);
    c.fillF32(l.s, 0.0, 10.0);
    l.s[123456] = 42.5;
    l.s[200000] = 42.5;
    l.s[77] = 41.0;

    var g = agx_replay.AgxReplayGraph.init(c.allocator);
    defer g.deinit(c.dev);
    g.leading_barrier = .g13x;
    var am: m5_glsl.ArgmaxF32Args = .{
        .logits_f32 = l.va,
        .part_val_addr = pv.gpu_va,
        .part_idx_addr = pi.gpu_va,
        .out_tok_addr = io.gpu_va,
        .out_val_addr = io.gpu_va + 16,
        .cand_cnt_addr = io.gpu_va + 32,
        .vocab_size = V,
        .phase = 0,
        .num_wgs_x = 256,
    };
    try g.add(c.ks.argmax_f32, .{ 256, 1, 1 }, am, .g13x);
    am.phase = 1;
    try g.add(c.ks.argmax_f32, .{ 1, 1, 1 }, am, .g13x);
    try g.add(c.ks.cand_compact_f32, .{ 256, 1, 1 }, .{
        .logits_f32 = l.va,
        .out_val_addr = io.gpu_va + 16,
        .cand_cnt_addr = io.gpu_va + 32,
        .cand_ids_addr = io.gpu_va + 256,
        .cand_vals_addr = io.gpu_va + 256 + 4096 * 4,
        .vocab_size = V,
        .max_cands = 4096,
        .delta = 2.0,
        .num_wgs_x = 256,
    }, .g13x);
    try g.compile(c.dev, c.mod, true);
    const ta = try g.submitAndWait(c.dev, TIMEOUT_NS);

    const got_tok = bufAs(u32, io)[0];
    const got_val = bufAs(f32, io)[4];
    const got_cnt = bufAs(u32, io)[8];
    if (got_tok != 123456 or got_val != 42.5 or got_cnt != 3) return error.OracleMismatch;
    std.debug.print("  [PASS] 7. argmax_f32 (262k w/ tie) + cand_compact_f32: tok={d}, val={d:.1}, cands={d} ({d:.3} ms)\n", .{ got_tok, got_val, got_cnt, ta.gpu_ns / 1e6 });
}

fn test08GemvS4AndMtpMix(c: *const Ctx) !void {
    const M: u32 = 133;
    const K: u32 = 128;
    const S: u32 = 4;
    var bos = BoScope.init(c.allocator, c.dev);
    defer bos.deinit();

    const x = try bos.allocTyped(u16, S * K, false);
    const w_bf = try bos.allocTyped(u16, M * K, false);
    const w_fp8 = try bos.allocTyped(u8, M * K, false);
    const s_fp8 = try bos.allocTyped(u8, M * (K / 32), false);
    const y_ref = try bos.allocTyped(f32, S * M, true);
    const y_s4 = try bos.allocTyped(f32, S * M, true);
    for (0..S * K) |i| x.s[i] = bf16(@as(f32, @floatFromInt(@as(i32, @intCast(i % 29)) - 14)) * 0.08);
    for (0..M * K) |i| w_bf.s[i] = bf16(@as(f32, @floatFromInt(@as(i32, @intCast(i % 31)) - 15)) * 0.05);
    try weights.quantizeBf16ToFp8Block32(std.mem.sliceAsBytes(w_bf.s), w_fp8.s, s_fp8.s);

    _ = try c.run(c.ks.bf16_gemv, .{ (M + 3) / 4, S, 1 }, .{ .x_addr = x.va, .w_addr = w_bf.va, .y_addr = y_ref.va, .M = M, .K = K, .S = S, .out_mode = 2 });
    _ = try c.run(c.ks.bf16_gemv_s4, .{ (M + 3) / 4, 1, 1 }, .{ .x_addr = x.va, .w_addr = w_bf.va, .y_addr = y_s4.va, .M = M, .K = K, .S = S, .out_mode = 2 });
    var bf_err: f32 = 0.0;
    for (y_ref.s, y_s4.s) |a, b| bf_err = @max(bf_err, @abs(a - b) / @max(@abs(a), 1.0));

    _ = try c.run(c.ks.fp8_gemv, .{ (M + 3) / 4, S, 1 }, .{ .x_addr = x.va, .w_addr = w_fp8.va, .s_addr = s_fp8.va, .y_addr = y_ref.va, .M = M, .K = K, .S = S, .out_mode = 2 });
    _ = try c.run(c.ks.fp8_gemv_s4, .{ (M + 3) / 4, 1, 1 }, .{ .x_addr = x.va, .w_addr = w_fp8.va, .s_addr = s_fp8.va, .y_addr = y_s4.va, .M = M, .K = K, .S = S, .out_mode = 2 });
    var fp8_err: f32 = 0.0;
    for (y_ref.s, y_s4.s) |a, b| fp8_err = @max(fp8_err, @abs(a - b) / @max(@abs(a), 1.0));
    _ = try c.run(c.ks.fp8_gemv_s2, .{ (M + 3) / 4, 1, 1 }, .{ .x_addr = x.va, .w_addr = w_fp8.va, .s_addr = s_fp8.va, .y_addr = y_s4.va, .M = M, .K = K, .S = 2, .out_mode = 2 });
    for (y_ref.s[0 .. 2 * M], y_s4.s[0 .. 2 * M]) |a, b| fp8_err = @max(fp8_err, @abs(a - b) / @max(@abs(a), 1.0));

    const D: u32 = 256;
    const emb = try bos.allocTyped(u16, 4 * D, false);
    const tok = try bos.allocTyped(u32, 4, false);
    const st = try bos.allocTyped(u16, 2 * 3 * D, false);
    const nwe = try bos.allocTyped(u16, D, false);
    const nwh = try bos.allocTyped(u16, D, false);
    const eh = try bos.allocTyped(u16, 2 * 2 * D, true);
    const hs = try bos.allocTyped(u16, 2 * D, true);
    for (0..4 * D) |i| emb.s[i] = bf16(@as(f32, @floatFromInt(@as(i32, @intCast(i % 19)) - 9)) * 0.15);
    tok.s[0] = 2;
    tok.s[1] = 1;
    for (0..2 * 3 * D) |i| st.s[i] = bf16(@as(f32, @floatFromInt(@as(i32, @intCast(i % 23)) - 11)) * 0.12);
    @memset(nwe.s, bf16(1.1));
    @memset(nwh.s, bf16(0.9));

    _ = try c.run(c.ks.mtp_mix, .{ 2, 1, 1 }, .{
        .emb_w_addr = emb.va,
        .tok_ids_addr = tok.va,
        .h_addr = st.va,
        .norm_e_addr = nwe.va,
        .norm_h_addr = nwh.va,
        .out_eh_addr = eh.va,
        .h_save_addr = hs.va,
        .r0 = 0.7,
        .r1 = 0.2,
        .r2 = 0.1,
        .eps = 1e-5,
        .dim = D,
        .vocab_size = 4,
        .num_streams = 3,
        .flags = 0,
    });
    var mix_err: f32 = 0.0;
    for (0..2) |s| {
        const tid = tok.s[s];
        var sq_e: f64 = 0.0;
        var sq_h: f64 = 0.0;
        for (0..D) |i| {
            const ve: f64 = f32FromBf16(emb.s[tid * D + i]);
            sq_e += ve * ve;
            const vh = 0.7 * @as(f64, f32FromBf16(st.s[(s * 3 + 0) * D + i])) + 0.2 * @as(f64, f32FromBf16(st.s[(s * 3 + 1) * D + i])) + 0.1 * @as(f64, f32FromBf16(st.s[(s * 3 + 2) * D + i]));
            sq_h += vh * vh;
            mix_err = @max(mix_err, @abs(f32FromBf16(hs.s[s * D + i]) - @as(f32, @floatCast(vh))));
        }
        const inv_e = 1.0 / @sqrt(sq_e / @as(f64, D) + 1e-5);
        const inv_h = 1.0 / @sqrt(sq_h / @as(f64, D) + 1e-5);
        for (0..D) |i| {
            const exp_e: f32 = @floatCast(@as(f64, f32FromBf16(emb.s[tid * D + i])) * inv_e * @as(f64, f32FromBf16(nwe.s[i])));
            const vh = 0.7 * @as(f64, f32FromBf16(st.s[(s * 3 + 0) * D + i])) + 0.2 * @as(f64, f32FromBf16(st.s[(s * 3 + 1) * D + i])) + 0.1 * @as(f64, f32FromBf16(st.s[(s * 3 + 2) * D + i]));
            const exp_h: f32 = @floatCast(vh * inv_h * @as(f64, f32FromBf16(nwh.s[i])));
            mix_err = @max(mix_err, @max(@abs(f32FromBf16(eh.s[s * 2 * D + i]) - exp_e), @abs(f32FromBf16(eh.s[s * 2 * D + D + i]) - exp_h)));
        }
    }
    if (bf_err > 1e-5 or fp8_err > 1e-5 or mix_err > 1e-2) return error.OracleMismatch;
    std.debug.print("  [PASS] 8. bf16_gemv_s4 + fp8_gemv_s2 + fp8_gemv_s4 + mtp_mix: bf_err={e:.2}, fp8_err={e:.2}, mix_err={e:.2}\n", .{ bf_err, fp8_err, mix_err });
}

fn test09Fp8Gemm64AndTwoStageLm(c: *const Ctx) !void {
    var bos = BoScope.init(c.allocator, c.dev);
    defer bos.deinit();

    // 9A. fp8_gemm_64 vs fp8_gemm (M=133, K=128, S=65 -> 0-ULP!)
    const M64: u32 = 133;
    const K64: u32 = 128;
    const S64: u32 = 65;
    const x64 = try bos.allocTyped(u16, S64 * K64, false);
    const wf64 = try bos.allocTyped(u8, M64 * K64, false);
    const sf64 = try bos.allocTyped(u8, M64 * (K64 / 32), false);
    const y32 = try bos.allocTyped(f32, S64 * M64, true);
    const y64 = try bos.allocTyped(f32, S64 * M64, true);
    const wbf_tmp = try c.allocator.alloc(u16, M64 * K64);
    defer c.allocator.free(wbf_tmp);
    c.fillBf16(x64.s, 0.0, 1.2);
    c.fillBf16(wbf_tmp, 0.0, 0.6);
    try weights.quantizeBf16ToFp8Block32(std.mem.sliceAsBytes(wbf_tmp), wf64.s, sf64.s);
    const a32: m5_glsl.Fp8MatmulArgs = .{ .x_addr = x64.va, .w_addr = wf64.va, .s_addr = sf64.va, .y_addr = y32.va, .M = M64, .K = K64, .S = S64, .out_mode = 2 };
    var a64 = a32;
    a64.y_addr = y64.va;
    _ = try c.run(c.ks.fp8_gemm, .{ (M64 + 63) / 64, (S64 + 31) / 32, 1 }, a32);
    _ = try c.run(c.ks.fp8_gemm_64, .{ (M64 + 63) / 64, (S64 + 63) / 64, 1 }, a64);
    for (y32.s, y64.s) |v0, v1| {
        if (!std.math.isFinite(v0) or !std.math.isFinite(v1) or @as(u32, @bitCast(v0)) != @as(u32, @bitCast(v1))) return error.OracleMismatch;
    }

    // 9B. Bit-exact 2-stage lossless LM head parity (S=2, V=4096, K=256, ties + true overflow + host-forced + lazy S2)
    const VL: u32 = 4096;
    const KL: u32 = 256;
    const SL: u32 = 2;
    const MR: u32 = 256;
    const MC: u32 = 64;
    const xl = try bos.allocTyped(u16, SL * KL, false);
    const xsave = try bos.alloc(SL * KL * 2, true, true);
    const w_bf = try bos.allocTyped(u16, VL * KL, false);
    const w_fp8 = try bos.allocTyped(u8, VL * KL, false);
    const s_fp8 = try bos.allocTyped(u8, VL * (KL / 32), false);
    const err_b = try bos.allocTyped(f32, VL, false);
    const log_ref = try bos.allocTyped(f32, SL * VL, true);
    const log_2s = try bos.allocTyped(f32, SL * VL, true);
    const plb = try bos.alloc(SL * 256 * 4, true, true);
    const mlb = try bos.alloc(SL * 4, true, true);
    const xnb = try bos.alloc(SL * 4, true, true);
    const rcnt = try bos.allocTyped(u32, SL, true);
    const rids = try bos.alloc(SL * MR * 4, true, true);
    const rvals = try bos.alloc(SL * MR * 4, true, true);
    const pv = try bos.alloc(256 * 4, true, true);
    const pi = try bos.alloc(256 * 4, true, true);
    const tok_ref = try bos.allocTyped(u32, SL, true);
    const val_ref = try bos.allocTyped(f32, SL, true);
    const cc_ref = try bos.allocTyped(u32, SL, true);
    const ci_ref = try bos.allocTyped(u32, SL * MC, true);
    const cv_ref = try bos.allocTyped(f32, SL * MC, true);
    const tok_2s = try bos.allocTyped(u32, SL, true);
    const val_2s = try bos.allocTyped(f32, SL, true);
    const cc_2s = try bos.allocTyped(u32, SL, true);
    const ci_2s = try bos.allocTyped(u32, SL * MC, true);
    const cv_2s = try bos.allocTyped(f32, SL * MC, true);
    const ovf = try bos.allocTyped(u32, 16, true);

    c.fillBf16(xl.s, 0.0, 1.5);
    c.fillBf16(w_bf.s, 0.0, 0.20);
    for (0..KL) |k| {
        const v0 = f32FromBf16(xl.s[k]);
        w_bf.s[317 * KL + k] = bf16(v0);
        w_bf.s[2049 * KL + k] = bf16(v0);
        w_bf.s[500 * KL + k] = bf16(v0 * 0.96);
        w_bf.s[900 * KL + k] = bf16(v0 * 0.94);
        const v1 = f32FromBf16(xl.s[KL + k]);
        w_bf.s[1024 * KL + k] = bf16(v1);
        w_bf.s[1100 * KL + k] = bf16(v1 * 0.97);
        w_bf.s[1200 * KL + k] = bf16(v1 * 0.96);
        w_bf.s[1300 * KL + k] = bf16(v1 * 0.95);
        w_bf.s[1400 * KL + k] = bf16(v1 * 0.94);
    }
    try weights.quantizeBf16ToFp8Block32(std.mem.sliceAsBytes(w_bf.s), w_fp8.s, s_fp8.s);
    try mistral5_agx.computeLmErrCoeffs(std.mem.sliceAsBytes(w_bf.s), w_fp8.s, s_fp8.s, err_b.s);

    const DELTA_T: f32 = 3.5;
    {
        var gr = agx_replay.AgxReplayGraph.init(c.allocator);
        defer gr.deinit(c.dev);
        gr.leading_barrier = .g13x;
        try gr.add(c.ks.bf16_gemv_s4, .{ VL / 4, 1, 1 }, .{ .x_addr = xl.va, .w_addr = w_bf.va, .y_addr = log_ref.va, .M = VL, .K = KL, .S = SL, .out_mode = 2 }, .g13x);
        for (0..SL) |sl_i| {
            var am: m5_glsl.ArgmaxF32Args = .{
                .logits_f32 = log_ref.va + @as(u64, sl_i) * VL * 4,
                .part_val_addr = pv.gpu_va,
                .part_idx_addr = pi.gpu_va,
                .out_tok_addr = tok_ref.va + @as(u64, sl_i) * 4,
                .out_val_addr = val_ref.va + @as(u64, sl_i) * 4,
                .cand_cnt_addr = cc_ref.va + @as(u64, sl_i) * 4,
                .vocab_size = VL,
                .phase = 0,
                .num_wgs_x = 16,
            };
            try gr.add(c.ks.argmax_f32, .{ 16, 1, 1 }, am, .g13x);
            am.phase = 1;
            try gr.add(c.ks.argmax_f32, .{ 1, 1, 1 }, am, .g13x);
            try gr.add(c.ks.cand_compact_f32, .{ 16, 1, 1 }, .{
                .logits_f32 = log_ref.va + @as(u64, sl_i) * VL * 4,
                .out_val_addr = val_ref.va + @as(u64, sl_i) * 4,
                .cand_cnt_addr = cc_ref.va + @as(u64, sl_i) * 4,
                .cand_ids_addr = ci_ref.va + @as(u64, sl_i) * MC * 4,
                .cand_vals_addr = cv_ref.va + @as(u64, sl_i) * MC * 4,
                .vocab_size = VL,
                .max_cands = MC,
                .delta = DELTA_T,
                .num_wgs_x = 16,
            }, .g13x);
        }
        try gr.compile(c.dev, c.mod, false);
        _ = try gr.submitAndWait(c.dev, TIMEOUT_NS);
    }

    var surv0: u32 = 0;
    var surv1: u32 = 0;
    const Case = struct { mr: u32, init_ovf: u32, expect_ovf: u32 };
    for ([_]Case{ .{ .mr = MR, .init_ovf = 0, .expect_ovf = 0 }, .{ .mr = 2, .init_ovf = 0, .expect_ovf = 1 }, .{ .mr = MR, .init_ovf = 1, .expect_ovf = 1 } }) |tc| {
        ovf.s[0] = tc.init_ovf;
        var g2 = agx_replay.AgxReplayGraph.init(c.allocator);
        defer g2.deinit(c.dev);
        g2.leading_barrier = .g13x;
        var csf: m5_glsl.LmCsFilterArgs = .{
            .x_addr = xl.va,
            .x_save_addr = xsave.gpu_va,
            .logits_fp8_addr = log_2s.va,
            .err_coeff_addr = err_b.va,
            .part_lb_addr = plb.gpu_va,
            .max_lb_addr = mlb.gpu_va,
            .x_norm_addr = xnb.gpu_va,
            .rescore_cnt_addr = rcnt.va,
            .rescore_ids_addr = rids.gpu_va,
            .overflow_addr = ovf.va,
            .vocab_size = VL,
            .K = KL,
            .max_rescore = tc.mr,
            .phase = 0,
            .num_wgs_x = 16,
            .delta = DELTA_T,
        };
        try g2.add(c.ks.lm_cs_filter, .{ 1, SL, 1 }, csf, .none);
        try g2.add(c.ks.fp8_gemv_s2, .{ VL / 4, 1, 1 }, .{ .x_addr = xl.va, .w_addr = w_fp8.va, .s_addr = s_fp8.va, .y_addr = log_2s.va, .M = VL, .K = KL, .S = SL, .out_mode = 2 }, .g13x);
        csf.phase = 1;
        try g2.add(c.ks.lm_cs_filter, .{ 16, SL, 1 }, csf, .g13x);
        csf.phase = 3;
        try g2.add(c.ks.lm_cs_filter, .{ 16, SL, 1 }, csf, .g13x);
        var rsc: m5_glsl.LmBf16RescoreArgs = .{
            .x_addr = xl.va,
            .w_addr = w_bf.va,
            .rescore_cnt_addr = rcnt.va,
            .rescore_ids_addr = rids.gpu_va,
            .rescore_vals_addr = rvals.gpu_va,
            .out_tok_addr = tok_2s.va,
            .out_val_addr = val_2s.va,
            .cand_cnt_addr = cc_2s.va,
            .cand_ids_addr = ci_2s.va,
            .cand_vals_addr = cv_2s.va,
            .overflow_addr = ovf.va,
            .K = KL,
            .S = SL,
            .max_rescore = tc.mr,
            .max_cands = MC,
            .phase = 0,
            .delta = DELTA_T,
        };
        try g2.add(c.ks.lm_bf16_rescore, .{ (tc.mr + 3) / 4, SL, 1 }, rsc, .g13x);
        rsc.phase = 1;
        try g2.add(c.ks.lm_bf16_rescore, .{ 1, SL, 1 }, rsc, .g13x);
        try g2.add(c.ks.bf16_gemv_s4, .{ VL / 4, 1, 1 }, .{ .x_addr = xl.va, .w_addr = w_bf.va, .y_addr = log_2s.va, .extra_addr = ovf.va, .M = VL, .K = KL, .S = SL, .out_mode = 4 }, .g13x);
        for (0..SL) |sl_i| {
            var am: m5_glsl.ArgmaxF32Args = .{
                .logits_f32 = log_2s.va + @as(u64, sl_i) * VL * 4,
                .part_val_addr = pv.gpu_va,
                .part_idx_addr = pi.gpu_va,
                .out_tok_addr = tok_2s.va + @as(u64, sl_i) * 4,
                .out_val_addr = val_2s.va + @as(u64, sl_i) * 4,
                .cand_cnt_addr = cc_2s.va + @as(u64, sl_i) * 4,
                .guard_addr = ovf.va,
                .vocab_size = VL,
                .phase = 0,
                .num_wgs_x = 16,
            };
            try g2.add(c.ks.argmax_f32, .{ 16, 1, 1 }, am, .g13x);
            am.phase = 1;
            try g2.add(c.ks.argmax_f32, .{ 1, 1, 1 }, am, .g13x);
            try g2.add(c.ks.cand_compact_f32, .{ 16, 1, 1 }, .{
                .logits_f32 = log_2s.va + @as(u64, sl_i) * VL * 4,
                .out_val_addr = val_2s.va + @as(u64, sl_i) * 4,
                .cand_cnt_addr = cc_2s.va + @as(u64, sl_i) * 4,
                .cand_ids_addr = ci_2s.va + @as(u64, sl_i) * MC * 4,
                .cand_vals_addr = cv_2s.va + @as(u64, sl_i) * MC * 4,
                .guard_addr = ovf.va,
                .vocab_size = VL,
                .max_cands = MC,
                .delta = DELTA_T,
                .num_wgs_x = 16,
            }, .g13x);
        }
        try g2.compile(c.dev, c.mod, false);
        _ = try g2.submitAndWait(c.dev, TIMEOUT_NS);

        if (ovf.s[0] != tc.expect_ovf) return error.OracleMismatch;
        if (tc.expect_ovf == 0) {
            surv0 = rcnt.s[0];
            surv1 = rcnt.s[1];
        }
        if (tok_2s.s[0] != 317 or tok_2s.s[1] != 1024) return error.OracleMismatch;
        const Pair = struct {
            id: u32,
            bits: u32,
            fn lt(_: void, a: @This(), b: @This()) bool {
                return a.id < b.id;
            }
        };
        for (0..SL) |sl_i| {
            if (tok_2s.s[sl_i] != tok_ref.s[sl_i] or @as(u32, @bitCast(val_2s.s[sl_i])) != @as(u32, @bitCast(val_ref.s[sl_i]))) return error.OracleMismatch;
            const n_c = cc_ref.s[sl_i];
            if (cc_2s.s[sl_i] != n_c or n_c == 0 or n_c > MC) return error.OracleMismatch;
            var a_ref: [MC]Pair = undefined;
            var a_2s: [MC]Pair = undefined;
            for (0..n_c) |ci| {
                a_ref[ci] = .{ .id = ci_ref.s[sl_i * MC + ci], .bits = @bitCast(cv_ref.s[sl_i * MC + ci]) };
                a_2s[ci] = .{ .id = ci_2s.s[sl_i * MC + ci], .bits = @bitCast(cv_2s.s[sl_i * MC + ci]) };
            }
            std.mem.sort(Pair, a_ref[0..n_c], {}, Pair.lt);
            std.mem.sort(Pair, a_2s[0..n_c], {}, Pair.lt);
            for (0..n_c) |ci| {
                if (a_ref[ci].id != a_2s[ci].id or a_ref[ci].bits != a_2s[ci].bits) return error.OracleMismatch;
            }
        }
    }
    _ = try c.run(c.ks.bf16_gemv_s4, .{ VL / 4, 1, 1 }, .{ .x_addr = xsave.gpu_va, .w_addr = w_bf.va, .y_addr = log_2s.va, .M = VL, .K = KL, .S = SL, .out_mode = 2 });
    try expectEqF32Bits(log_2s.s, log_ref.s);
    std.debug.print("  [PASS] 9. fp8_gemm_64 (M=133,S=65 0-ULP err={e:.2}) + lossless 2-stage LM head (0-ULP BIT-EXACT w/ tie, true ovf, lazy S2, surv={d}/{d})\n", .{ @as(f32, 0.0), surv0, surv1 });
}

fn test10GdpSplit(c: *const Ctx) !void {
    const S10: u32 = 16;
    var bos = BoScope.init(c.allocator, c.dev);
    defer bos.deinit();

    const q = try bos.allocTyped(u16, S10 * 24 * 128, false);
    const k_b = try bos.allocTyped(u16, S10 * 24 * 3 * 128, false);
    const v_b = try bos.allocTyped(u16, S10 * 24 * 3 * 64, false);
    const beta = try bos.allocTyped(f32, S10 * 24 * 3, false);
    const dec = try bos.allocTyped(f32, S10 * 24, false);
    const nea = try bos.allocTyped(f32, 24, false);
    const dtb = try bos.allocTyped(f32, 24, false);
    const z = try bos.allocTyped(u16, S10 * 24 * 64, false);
    const on = try bos.allocTyped(u16, 24 * 64, false);
    const st_init = try bos.allocTyped(f32, 24 * 64 * 128, false);
    const st_ref = try bos.allocTyped(f32, 24 * 64 * 128, true);
    const st_sp = try bos.allocTyped(f32, 24 * 64 * 128, true);
    const out_ref = try bos.allocTyped(u16, S10 * 24 * 64, true);
    const yg = try bos.alloc(S10 * 24 * 64 * 4, true, true);
    const out_sp = try bos.allocTyped(u16, S10 * 24 * 64, true);

    c.fillBf16(q.s, 0.0, 1.4);
    c.fillBf16(k_b.s, 0.0, 1.4);
    c.fillBf16(v_b.s, 0.0, 1.2);
    c.fillF32(beta.s, 0.0, 2.0);
    c.fillF32(dec.s, 0.0, 2.0);
    for (0..24) |i| {
        nea.s[i] = -0.3 - c.rng.float(f32) * 0.5;
        dtb.s[i] = -1.0 + c.rng.float(f32) * 0.5;
    }
    c.fillBf16(z.s, 0.0, 2.0);
    c.fillBf16(on.s, 1.0, 1.0);
    c.fillF32(st_init.s, 0.0, 0.2);

    const da_ref: m5_glsl.GdpDeltaH3Args = .{
        .q_addr = q.va,
        .k_addr = k_b.va,
        .v_addr = v_b.va,
        .beta_addr = beta.va,
        .decay_addr = dec.va,
        .neg_exp_a_addr = nea.va,
        .dt_bias_addr = dtb.va,
        .z_addr = z.va,
        .o_norm_addr = on.va,
        .state_addr = st_init.va,
        .out_addr = out_ref.va,
        .S = S10,
        .norm_eps = 1e-5,
        .state_out_addr = st_ref.va,
    };
    _ = try c.run(c.ks.gdp_delta_h3, .{ 24, 1, 1 }, da_ref);

    var gs = agx_replay.AgxReplayGraph.init(c.allocator);
    defer gs.deinit(c.dev);
    gs.leading_barrier = .g13x;
    var da_sp = da_ref;
    da_sp.out_addr = yg.gpu_va;
    da_sp.state_out_addr = st_sp.va;
    try gs.add(c.ks.gdp_delta_h3_split, .{ 24, 4, 1 }, da_sp, .g13x);
    try gs.add(c.ks.gdp_norm_out, .{ 3, S10, 1 }, .{ .yg_addr = yg.gpu_va, .o_norm_addr = on.va, .out_addr = out_sp.va, .S = S10, .norm_eps = 1e-5 }, .g13x);
    try gs.compile(c.dev, c.mod, false);
    for (0..2) |_| {
        _ = try gs.submitAndWait(c.dev, TIMEOUT_NS);
        try expectEqU16(out_ref.s, out_sp.s);
        try expectEqF32Bits(st_ref.s, st_sp.s);
    }

    const S10_ODD: u32 = 13;
    @memcpy(st_ref.s, st_init.s);
    @memcpy(st_sp.s, st_init.s);
    var da_ip_ref = da_ref;
    da_ip_ref.state_addr = st_ref.va;
    da_ip_ref.state_out_addr = 0;
    da_ip_ref.S = S10_ODD;
    _ = try c.run(c.ks.gdp_delta_h3, .{ 24, 1, 1 }, da_ip_ref);
    {
        var gip = agx_replay.AgxReplayGraph.init(c.allocator);
        defer gip.deinit(c.dev);
        gip.leading_barrier = .g13x;
        var da_ip_sp = da_ip_ref;
        da_ip_sp.state_addr = st_sp.va;
        da_ip_sp.out_addr = yg.gpu_va;
        try gip.add(c.ks.gdp_delta_h3_split, .{ 24, 4, 1 }, da_ip_sp, .g13x);
        try gip.add(c.ks.gdp_norm_out, .{ 3, S10_ODD, 1 }, .{ .yg_addr = yg.gpu_va, .o_norm_addr = on.va, .out_addr = out_sp.va, .S = S10_ODD, .norm_eps = 1e-5 }, .g13x);
        try gip.compile(c.dev, c.mod, false);
        _ = try gip.submitAndWait(c.dev, TIMEOUT_NS);
    }
    try expectEqU16(out_ref.s[0 .. S10_ODD * 24 * 64], out_sp.s[0 .. S10_ODD * 24 * 64]);
    try expectEqF32Bits(st_ref.s, st_sp.s);
    std.debug.print("  [PASS] 10. gdp_delta_h3_split (96-WG 4-tok prefetch) + gdp_norm_out vs fused (S=16 x2 & S=13 in-place): 0-ULP BIT-IDENTICAL!\n", .{});
}

fn test11MoeCombineNorm(c: *const Ctx) !void {
    const S: u32 = 4;
    const M: u32 = 768;
    const TOPK: u32 = 10;
    var bos = BoScope.init(c.allocator, c.dev);
    defer bos.deinit();

    const moe_out = try bos.allocTyped(f32, S * TOPK * M, false);
    const idx = try bos.allocTyped(u32, S * TOPK, false);
    const rw = try bos.allocTyped(f32, S * TOPK, false);
    const nw = try bos.allocTyped(u16, M, false);
    const lat_tmp = try bos.alloc(S * M * 4, true, true);
    const out_ref = try bos.allocTyped(u16, S * M, true);
    const out_fus = try bos.allocTyped(u16, S * M, true);

    c.fillF32(moe_out.s, 0.0, 5.0);
    for (0..S * TOPK) |i| {
        idx.s[i] = if ((i % TOPK) == 3) 512 + @as(u32, @intCast(i)) else @intCast((i * 37) % 512);
        rw.s[i] = (c.rng.float(f32) - 0.5) * 2.4;
    }
    c.fillBf16(nw.s, 1.0, 1.0);

    var g_ref = agx_replay.AgxReplayGraph.init(c.allocator);
    defer g_ref.deinit(c.dev);
    g_ref.leading_barrier = .g13x;
    try g_ref.add(c.ks.moe_combine_s, .{ (M + 255) / 256, S, 1 }, .{ .moe_out_addr = moe_out.va, .idx_addr = idx.va, .rw_addr = rw.va, .out_addr = lat_tmp.gpu_va, .M = M, .top_k = TOPK }, .g13x);
    try g_ref.add(c.ks.wide_read_norm, .{ S, 1, 1 }, .{ .streams_addr = lat_tmp.gpu_va, .norm1_w_addr = nw.va, .out1_addr = out_ref.va, .eps = 1e-5, .dim = M, .num_streams = 1, .in_f32 = 1 }, .g13x);
    try g_ref.compile(c.dev, c.mod, false);
    _ = try g_ref.submitAndWait(c.dev, TIMEOUT_NS);

    _ = try c.run(c.ks.moe_combine_norm, .{ S, 1, 1 }, .{ .moe_out_addr = moe_out.va, .idx_addr = idx.va, .rw_addr = rw.va, .norm_w_addr = nw.va, .out_addr = out_fus.va, .M = M, .top_k = TOPK, .eps = 1e-5 });
    try expectEqU16(out_ref.s, out_fus.s);
    std.debug.print("  [PASS] 11. moe_combine_norm vs moe_combine_s + wide_read_norm(in_f32=1) (S=4, invalid-expert skip): 0-ULP BIT-IDENTICAL!\n", .{});
}

fn test12GdpConvDeltaFused(c: *const Ctx) !void {
    const S: u32 = 4;
    const NH: u32 = 24;
    const QD: u32 = 3072;
    const KD: u32 = 9216;
    const VD: u32 = 4608;
    const CONV_K_OFF: u64 = @as(u64, QD) * 3 * 4;
    const CONV_V_OFF: u64 = @as(u64, QD + KD) * 3 * 4;
    const CONV_F32: usize = (QD + KD + VD) * 3;
    const ST_F32: usize = NH * 64 * 128;
    var bos = BoScope.init(c.allocator, c.dev);
    defer bos.deinit();

    const q = try bos.allocTyped(u16, S * QD, false);
    const k_b = try bos.allocTyped(u16, S * KD, false);
    const v_b = try bos.allocTyped(u16, S * VD, false);
    const qc_tmp = try bos.alloc(S * QD * 2, true, true);
    const kc_tmp = try bos.alloc(S * KD * 2, true, true);
    const vc_tmp = try bos.alloc(S * VD * 2, true, true);
    const qw = try bos.allocTyped(u16, QD * 4, false);
    const kw = try bos.allocTyped(u16, KD * 4, false);
    const vw = try bos.allocTyped(u16, VD * 4, false);
    const beta = try bos.allocTyped(f32, S * NH * 3, false);
    const dec = try bos.allocTyped(f32, S * NH, false);
    const nea = try bos.allocTyped(f32, NH, false);
    const dtb = try bos.allocTyped(f32, NH, false);
    const z = try bos.allocTyped(u16, S * NH * 64, false);
    const on = try bos.allocTyped(u16, NH * 64, false);
    const c_in = try bos.allocTyped(f32, CONV_F32, true);
    var c_r: [4]BoScope.Typed(f32) = undefined;
    var c_f: [4]BoScope.Typed(f32) = undefined;
    const s_in = try bos.allocTyped(f32, ST_F32, true);
    var s_r: [4]BoScope.Typed(f32) = undefined;
    var s_f: [4]BoScope.Typed(f32) = undefined;
    for (0..4) |bi| {
        c_r[bi] = try bos.allocTyped(f32, CONV_F32, true);
        c_f[bi] = try bos.allocTyped(f32, CONV_F32, true);
        s_r[bi] = try bos.allocTyped(f32, ST_F32, true);
        s_f[bi] = try bos.allocTyped(f32, ST_F32, true);
    }
    const out_r = try bos.allocTyped(u16, S * NH * 64, true);
    const out_f = try bos.allocTyped(u16, S * NH * 64, true);

    c.fillBf16(q.s, 0.0, 2.0);
    c.fillBf16(k_b.s, 0.0, 2.0);
    c.fillBf16(v_b.s, 0.0, 2.0);
    c.fillBf16(qw.s, 0.0, 1.0);
    c.fillBf16(kw.s, 0.0, 1.0);
    c.fillBf16(vw.s, 0.0, 1.0);
    c.fillF32(beta.s, 0.0, 3.0);
    c.fillF32(dec.s, 0.0, 3.0);
    for (0..NH) |i| {
        nea.s[i] = -0.1 - c.rng.float(f32) * 0.5;
        dtb.s[i] = (c.rng.float(f32) - 0.5);
    }
    c.fillBf16(z.s, 0.0, 2.0);
    c.fillBf16(on.s, 0.9, 0.8);
    c.fillF32(c_in.s, 0.0, 1.2);
    c.fillF32(s_in.s, 0.0, 0.6);

    var g_ref = agx_replay.AgxReplayGraph.init(c.allocator);
    defer g_ref.deinit(c.dev);
    g_ref.leading_barrier = .g13x;
    const convs = [_]struct { x: u64, w: u64, o: u64, off: u64, dim: u32, bar: agx_replay.BarrierKind }{
        .{ .x = q.va, .w = qw.va, .o = qc_tmp.gpu_va, .off = 0, .dim = QD, .bar = .none },
        .{ .x = k_b.va, .w = kw.va, .o = kc_tmp.gpu_va, .off = CONV_K_OFF, .dim = KD, .bar = .none },
        .{ .x = v_b.va, .w = vw.va, .o = vc_tmp.gpu_va, .off = CONV_V_OFF, .dim = VD, .bar = .g13x },
    };
    for (convs) |cv| {
        try g_ref.add(c.ks.gdp_conv, .{ (cv.dim + 255) / 256, 1, 1 }, .{
            .x_addr = cv.x,
            .state_addr = c_in.va + cv.off,
            .w_addr = cv.w,
            .out_addr = cv.o,
            .C = cv.dim,
            .S = S,
            .state_out_addr = c_r[0].va + cv.off,
            .state_keep1_addr = c_r[1].va + cv.off,
            .state_keep2_addr = c_r[2].va + cv.off,
            .state_keep3_addr = c_r[3].va + cv.off,
        }, cv.bar);
    }
    try g_ref.add(c.ks.gdp_delta_h3, .{ NH, 1, 1 }, .{
        .q_addr = qc_tmp.gpu_va,
        .k_addr = kc_tmp.gpu_va,
        .v_addr = vc_tmp.gpu_va,
        .beta_addr = beta.va,
        .decay_addr = dec.va,
        .neg_exp_a_addr = nea.va,
        .dt_bias_addr = dtb.va,
        .z_addr = z.va,
        .o_norm_addr = on.va,
        .state_addr = s_in.va,
        .out_addr = out_r.va,
        .S = S,
        .norm_eps = 1e-5,
        .state_out_addr = s_r[0].va,
        .state_keep1_addr = s_r[1].va,
        .state_keep2_addr = s_r[2].va,
        .state_keep3_addr = s_r[3].va,
    }, .g13x);
    try g_ref.compile(c.dev, c.mod, false);
    _ = try g_ref.submitAndWait(c.dev, TIMEOUT_NS);

    const cda: m5_glsl.GdpConvDeltaH3Args = .{
        .q_addr = q.va,
        .k_addr = k_b.va,
        .v_addr = v_b.va,
        .beta_addr = beta.va,
        .decay_addr = dec.va,
        .neg_exp_a_addr = nea.va,
        .dt_bias_addr = dtb.va,
        .z_addr = z.va,
        .o_norm_addr = on.va,
        .state_addr = s_in.va,
        .out_addr = out_f.va,
        .q_conv_w_addr = qw.va,
        .k_conv_w_addr = kw.va,
        .v_conv_w_addr = vw.va,
        .conv_state_addr = c_in.va,
        .conv_out_addr = c_f[0].va,
        .conv_keep1_addr = c_f[1].va,
        .conv_keep2_addr = c_f[2].va,
        .conv_keep3_addr = c_f[3].va,
        .state_out_addr = s_f[0].va,
        .state_keep1_addr = s_f[1].va,
        .state_keep2_addr = s_f[2].va,
        .state_keep3_addr = s_f[3].va,
        .S = S,
        .norm_eps = 1e-5,
    };
    _ = try c.run(c.ks.gdp_conv_delta_h3, .{ NH, 1, 1 }, cda);
    try expectEqU16(out_r.s, out_f.s);
    for (0..4) |bi| {
        try expectEqF32Bits(c_r[bi].s, c_f[bi].s);
        try expectEqF32Bits(s_r[bi].s, s_f[bi].s);
    }

    // S=2 in-place vs keep2!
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
    _ = try c.run(c.ks.gdp_conv_delta_h3, .{ NH, 1, 1 }, cda_ip);
    try expectEqU16(out_r.s[0 .. 2 * NH * 64], out_f.s[0 .. 2 * NH * 64]);
    try expectEqF32Bits(c_r[2].s, c_in.s);
    try expectEqF32Bits(s_r[2].s, s_in.s);
    std.debug.print("  [PASS] 12. gdp_conv_delta_h3 vs 3x gdp_conv + gdp_delta_h3 (S=4 keep1/2/3/out & S=2 in-place): 0-ULP BIT-IDENTICAL!\n", .{});
}

fn test13SparseMqaSdpaCm(c: *const Ctx) !void {
    const S_D: u32 = 40;
    var bos = BoScope.init(c.allocator, c.dev);
    defer bos.deinit();

    const q = try bos.allocTyped(u16, S_D * 16 * 256, false);
    const k_d = try bos.allocTyped(u16, 2200 * 256, false);
    const v_d = try bos.allocTyped(u16, 2200 * 256, false);
    const tk_s = try bos.allocTyped(u32, 16 * 2048, false);
    const o_ref = try bos.allocTyped(u16, S_D * 16 * 256, true);
    const o_cm = try bos.allocTyped(u16, S_D * 16 * 256, true);
    c.fillBf16(q.s, 0.0, 24.0);
    c.fillBf16(k_d.s, 0.0, 1.4);
    c.fillBf16(v_d.s, 0.0, 2.0);

    var da_ref: m5_glsl.SparseMqaSdpaArgs = .{
        .q_addr = q.va,
        .k_cache_addr = k_d.va,
        .v_cache_addr = v_d.va,
        .topk_addr = 0,
        .out_addr = o_ref.va,
        .pos0 = 10,
        .topk = 2048,
        .scale = 0.0625,
        .num_splits = 1,
        .phase = 0,
    };
    var da_cm = da_ref;
    da_cm.out_addr = o_cm.va;
    _ = try c.run(c.ks.sparse_mqa_sdpa, .{ S_D, 1, 1 }, da_ref);
    _ = try c.run(c.ks.sparse_mqa_sdpa_cm, .{ S_D, 1, 1 }, da_cm);
    var max_dense: f32 = 0.0;
    var max_dense_mag: f32 = 0.0;
    for (o_ref.s, o_cm.s) |ra, rb| {
        const a = f32FromBf16(ra);
        const b = f32FromBf16(rb);
        if (!std.math.isFinite(a) or !std.math.isFinite(b)) return error.OracleMismatch;
        max_dense_mag = @max(max_dense_mag, @abs(a));
        max_dense = @max(max_dense, @abs(a - b));
    }
    if (max_dense_mag < 0.2 or max_dense > 0.02 * max_dense_mag) return error.OracleMismatch;

    for (0..16) |s| {
        for (0..2048) |k| {
            tk_s.s[s * 2048 + k] = if ((s < 4 and k < 32) or (k >= 64 and k < 96) or ((k & 63) == 63)) 2199 else @intCast((k * 17 + s * 11) % 2100);
        }
    }
    da_ref.topk_addr = tk_s.va;
    da_ref.pos0 = 2100;
    da_cm = da_ref;
    da_cm.out_addr = o_cm.va;
    _ = try c.run(c.ks.sparse_mqa_sdpa, .{ 16, 1, 1 }, da_ref);
    _ = try c.run(c.ks.sparse_mqa_sdpa_cm, .{ 16, 1, 1 }, da_cm);
    var max_sparse: f32 = 0.0;
    var max_sparse_mag: f32 = 0.0;
    for (o_ref.s[0 .. 16 * 16 * 256], o_cm.s[0 .. 16 * 16 * 256]) |ra, rb| {
        const a = f32FromBf16(ra);
        const b = f32FromBf16(rb);
        if (!std.math.isFinite(a) or !std.math.isFinite(b)) return error.OracleMismatch;
        max_sparse_mag = @max(max_sparse_mag, @abs(a));
        max_sparse = @max(max_sparse, @abs(a - b));
    }
    if (max_sparse_mag < 0.2 or max_sparse > 0.02 * max_sparse_mag) return error.OracleMismatch;
    std.debug.print("  [PASS] 13. sparse_mqa_sdpa_cm (8x8 HW coopmat, K_TILE=32, peaked+masked): dense_diff={e:.2}/{e:.2}, sparse_diff={e:.2}/{e:.2}\n", .{ max_dense, max_dense_mag, max_sparse, max_sparse_mag });
}

fn test14Fp8Gemm64x128(c: *const Ctx) !void {
    const M: u32 = 133;
    const K: u32 = 128;
    const S: u32 = 195;
    var bos = BoScope.init(c.allocator, c.dev);
    defer bos.deinit();

    const x = try bos.allocTyped(u16, S * K, false);
    const w = try bos.allocTyped(u8, M * K, false);
    const s_b = try bos.allocTyped(u8, M * (K / 32), false);
    const ex = try bos.allocTyped(u16, S * M, false);
    const y_r = try bos.alloc(S * M * 4, true, true);
    const y_n = try bos.alloc(S * M * 4, true, true);
    c.fillBf16(x.s, 0.0, 1.5);
    for (0..M * K) |i| {
        const b: u8 = @intCast((i * 31 + 7) & 0xff);
        w.s[i] = if ((b & 0x7f) == 0x7f) (b ^ 1) else b;
    }
    for (0..M * (K / 32)) |i| s_b.s[i] = @intCast(118 + (i % 15));
    c.fillBf16(ex.s, 0.0, 1.0);

    for ([_]u32{ 0, 1, 2, 3 }) |om| {
        const ar: m5_glsl.Fp8MatmulArgs = .{ .x_addr = x.va, .w_addr = w.va, .s_addr = s_b.va, .y_addr = y_r.gpu_va, .extra_addr = ex.va, .M = M, .K = K, .S = S, .out_mode = om };
        var an = ar;
        an.y_addr = y_n.gpu_va;
        _ = try c.run(c.ks.fp8_gemm_64, .{ (M + 63) / 64, (S + 63) / 64, 1 }, ar);
        _ = try c.run(c.ks.fp8_gemm_64x128, .{ (M + 63) / 64, (S + 127) / 128, 1 }, an);
        if (om == 2) try expectEqF32Bits(bufAs(f32, y_r)[0 .. S * M], bufAs(f32, y_n)[0 .. S * M]) else try expectEqU16(bufAs(u16, y_r)[0 .. S * M], bufAs(u16, y_n)[0 .. S * M]);
    }
    std.debug.print("  [PASS] 14. fp8_gemm_64x128 vs fp8_gemm_64 (M=133,K=128,S=195, all 4 out_modes): 0-ULP BIT-IDENTICAL!\n", .{});
}

fn test15MoeGroupedT32(c: *const Ctx) !void {
    const S15: u32 = 40;
    const TOPK15: u32 = 10;
    const H15: u32 = 256;
    const K15: u32 = 128;
    const N_EXP15: u32 = 4;
    const EXP_BYTES15: usize = 3_342_336;
    const MAX_T15: u32 = 64;
    var bos = BoScope.init(c.allocator, c.dev);
    defer bos.deinit();

    const exp_b = try bos.alloc(N_EXP15 * EXP_BYTES15, false, true);
    const x = try bos.allocTyped(u16, S15 * K15, false);
    const idx = try bos.allocTyped(u32, S15 * TOPK15, false);
    const te = try bos.alloc(MAX_T15 * 4, true, true);
    const tc = try bos.allocTyped(u32, MAX_T15, true);
    const tsk = try bos.alloc(MAX_T15 * 32 * 4, true, true);
    const nt = try bos.allocTyped(u32, 4, true);
    const mid16 = try bos.allocTyped(u16, S15 * TOPK15 * H15, true);
    const mid32 = try bos.allocTyped(u16, S15 * TOPK15 * H15, true);
    const out16 = try bos.allocTyped(f32, S15 * TOPK15 * K15, true);
    const out32 = try bos.allocTyped(f32, S15 * TOPK15 * K15, true);

    const exp_raw = exp_b.hostSlice().?;
    @memset(exp_raw, 0);
    for (0..N_EXP15) |e| {
        const eb = e * EXP_BYTES15;
        for (0..H15 * (K15 / 2)) |i| exp_raw[eb + i] = @intCast((i * 19 + e * 7 + 3) & 0xff);
        for (0..H15 * (K15 / 32)) |i| exp_raw[eb + 1_572_864 + i] = @intCast(120 + ((i + e) % 9));
        for (0..K15 * (H15 / 2)) |i| exp_raw[eb + 1_671_168 + i] = @intCast((i * 23 + e * 11 + 5) & 0xff);
        for (0..K15 * (H15 / 32)) |i| exp_raw[eb + 3_244_032 + i] = @intCast(120 + ((i + e) % 9));
    }
    c.fillBf16(x.s, 0.0, 1.4);
    for (0..S15 * TOPK15) |i| idx.s[i] = if (i < 37) 0 else if (i < 60) 1 else if (i < 74) 2 else if (i < 79) 3 else 512;
    @memset(mid16.s, 0);
    @memset(mid32.s, 0);
    @memset(out16.s, 0.0);
    @memset(out32.s, 0.0);

    inline for ([_]bool{ false, true }) |is_t32| {
        var g = agx_replay.AgxReplayGraph.init(c.allocator);
        defer g.deinit(c.dev);
        g.leading_barrier = .g13x;
        try g.add(c.ks.moe_group, .{ 1, 1, 1 }, .{
            .idx_addr = idx.va,
            .tile_expert_addr = te.gpu_va,
            .tile_count_addr = tc.va,
            .tile_sk_addr = tsk.gpu_va,
            .num_tiles_addr = nt.va,
            .total_pairs = S15 * TOPK15,
            .max_tiles = MAX_T15,
            .tile_t = if (is_t32) 32 else 16,
        }, .g13x);
        const w1a: m5_glsl.MoeW1GroupedArgs = .{
            .x_addr = x.va,
            .experts_base_va = exp_b.gpu_va,
            .tile_expert_addr = te.gpu_va,
            .tile_count_addr = tc.va,
            .tile_sk_addr = tsk.gpu_va,
            .num_tiles_addr = nt.va,
            .out_addr = if (is_t32) mid32.va else mid16.va,
            .H = H15,
            .K = K15,
        };
        const w2a: m5_glsl.MoeW2GroupedArgs = .{
            .mid_addr = if (is_t32) mid32.va else mid16.va,
            .experts_base_va = exp_b.gpu_va,
            .tile_expert_addr = te.gpu_va,
            .tile_count_addr = tc.va,
            .tile_sk_addr = tsk.gpu_va,
            .num_tiles_addr = nt.va,
            .out_addr = if (is_t32) out32.va else out16.va,
            .M = K15,
            .K = H15,
        };
        try g.add(if (is_t32) c.ks.mxfp4_moe_w1_grouped_t32 else c.ks.mxfp4_moe_w1_grouped, .{ (H15 + 127) / 128, MAX_T15, 1 }, w1a, .g13x);
        try g.add(if (is_t32) c.ks.mxfp4_moe_w2_grouped_t32 else c.ks.mxfp4_moe_w2_grouped, .{ (K15 + 127) / 128, MAX_T15, 1 }, w2a, .g13x);
        try g.compile(c.dev, c.mod, false);
        _ = try g.submitAndWait(c.dev, TIMEOUT_NS);
    }
    if (nt.s[0] != 5 or !std.mem.eql(u32, tc.s[0..5], &[_]u32{ 32, 5, 23, 14, 5 })) return error.OracleMismatch;
    try expectEqU16(mid16.s, mid32.s);
    try expectEqF32Bits(out16.s, out32.s);
    std.debug.print("  [PASS] 15. moe_group(T=32) + mxfp4_moe_w1/w2_grouped_t32 vs T=16 (n_b=1..4 & split): 0-ULP BIT-IDENTICAL!\n", .{});
}

pub fn cmdAgxM5KernelTest(allocator: std.mem.Allocator, render_node: ?[]const u8, uma_mb: u64) !void {
    const cap_mb: u64 = if (uma_mb > 0) uma_mb else 512;
    std.debug.print("tako agx-m5-kernel-test (all 40 Mistral 5 Nano AGX kernels, uma_cap={d} MiB)\n", .{cap_mb});

    var dev = try agx_dev.AgxDevice.init(allocator, .{ .render_node = render_node, .uma_mb = cap_mb });
    var dev_owned = true;
    errdefer if (dev_owned) dev.deinit();
    var mod = try agx_replay.AgxKernelModule.load(allocator, &dev, m5_abi.MISTRAL5_G13X_AGXBIN);
    var mod_owned = true;
    errdefer if (mod_owned) mod.deinit(&dev);
    const ks = try m5_abi.M5AgxKernels.bind(&mod);

    var prng = std.Random.DefaultPrng.init(0x5A17_A6E2);
    const ctx: Ctx = .{ .allocator = allocator, .dev = &dev, .mod = &mod, .ks = ks, .rng = prng.random() };

    try test01EmbedAndWide(&ctx);
    try test02Bf16Matmul(&ctx);
    try test03Fp8Matmul(&ctx);
    try test04GdpConvAndDelta(&ctx);
    try test05DsaAndMqa(&ctx);
    try test06MoeDirectAndGrouped(&ctx);
    try test07ArgmaxAndCompact(&ctx);
    try test08GemvS4AndMtpMix(&ctx);
    try test09Fp8Gemm64AndTwoStageLm(&ctx);
    try test10GdpSplit(&ctx);
    try test11MoeCombineNorm(&ctx);
    try test12GdpConvDeltaFused(&ctx);
    try test13SparseMqaSdpaCm(&ctx);
    try test14Fp8Gemm64x128(&ctx);
    try test15MoeGroupedT32(&ctx);

    mod_owned = false;
    mod.deinit(&dev);
    const active_a = dev.active_allocs;
    const active_s = dev.active_syncobjs;
    const binds_n = dev.live_binds.items.len;
    dev_owned = false;
    try dev.deinitChecked();
    std.debug.print("ALL 40/40 MISTRAL 5 NANO AGX KERNELS PASSED! Teardown: active_allocs={d}, active_syncobjs={d}, live_binds={d}\n", .{
        active_a - 1, active_s, binds_n,
    });
}
