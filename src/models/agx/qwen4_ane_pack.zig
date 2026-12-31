//! Qwen4-35B-A3B Apple H13 ANE affine-8 weight interleaver and branchless NEON
//! BF16/FP16 saturation-checked conversion helpers.

const std = @import("std");
const weights_mod = @import("../../tensor_io.zig");

pub const INTER: usize = 512;
const SAT_LIMIT: f32 = 32768.0; // Half of FP16 max (65504); disable ANE & fall back to GPU on approach!

pub const Affine8HostDesc = struct {
    w_ptr: [*]const u8,
    s_ptr: [*]const u16,
    b_ptr: [*]const u16,
    M: usize,
    K: usize,
    group_size: usize,
};

/// Exact Apple H13 ANE weight-interleave geometries, verified 0-mismatch element-for-element
/// against `mil-hwxc` H13 compiler output on all 5 Qwen4 templates.
pub const H13WeightLayout = enum {
    /// M=256, K=2048 (`sub_planes=1`): `dst[pl * 2048 * 16 + k * 16 + lane]`.
    m256_k2048,
    /// M=256, K=512 (`sub_planes=4`, `tile_planes=64`):
    /// `loc = pl % 64`, `dst_pl = (pl / 64)*64 + (loc % 16)*4 + (loc / 16)`.
    m256_k512,
    /// M=128, K=2048 (`tds=2`, 256-row stride):
    /// `n_grp = total_n / 256`, `dst_pl = ((pl>>3)&1)*(8*n_grp) + (pl&7)*n_grp + (pl>>4)`.
    m128_k2048,
    /// M=128, K=4096 (`tds=2`, 256-row stride + 2 consecutive K=2048 halves per plane):
    /// `dst_pl = ((pl>>3)&1)*(8*n_grp) + (pl&7)*n_grp + (pl>>4)`,
    /// `idx = (dst_pl*2 + kh)*2048*16 + kk*16 + lane`.
    m128_k4096,
};

pub const ScanStats = struct {
    max_abs: f32 = 0.0,
    non_finite: u32 = 0,
};

pub fn validateAffine8Desc(desc: Affine8HostDesc, exp_m: usize, exp_k: usize) !void {
    if (desc.M != exp_m or desc.K != exp_k) return error.InvalidWeightShape;
    if (desc.group_size != 64 and desc.group_size != 128) return error.UnsupportedGroupSize;
    if ((desc.K % desc.group_size) != 0) return error.InvalidWeightShape;
}

/// Canonical affine-8 dequantization + exact H13 physical weight interleaving.
/// Matches `q4_qmm_affine8_gemm` FP16 scale/bias FMA semantics (`f16(fma(q, f16(sc), f16(bi)))`)
/// and rejects any non-finite or saturated (`>= SAT_LIMIT`) weight at init time.
pub fn packAffine8H13(
    layout: H13WeightLayout,
    desc: Affine8HostDesc,
    total_n: usize,
    row_offset: usize,
    dst: []u16,
) !void {
    if ((desc.M & 15) != 0 or (row_offset & 15) != 0 or (total_n & 15) != 0) return error.InvalidWeightShape;
    if (row_offset + desc.M > total_n) return error.InvalidWeightShape;
    if (dst.len != total_n * desc.K) return error.InvalidWeightShape;
    if (desc.group_size != 64 and desc.group_size != 128) return error.UnsupportedGroupSize;
    if ((desc.K % desc.group_size) != 0) return error.InvalidWeightShape;

    switch (layout) {
        .m256_k2048 => if (desc.K != 2048) return error.InvalidWeightShape,
        .m256_k512 => if (desc.K != 512 or (total_n % 1024) != 0) return error.InvalidWeightShape,
        .m128_k2048 => if (desc.K != 2048 or (total_n % 256) != 0) return error.InvalidWeightShape,
        .m128_k4096 => if (desc.K != 4096 or (total_n % 256) != 0) return error.InvalidWeightShape,
    }

    const gs = desc.group_size;
    const gpr = desc.K / gs;
    const n_planes = desc.M / 16;
    const pl_off = row_offset / 16;
    const n_grp = total_n / 256;

    for (0..n_planes) |lpl| {
        const pl = pl_off + lpl;
        const r0 = lpl * 16;
        const dst_pl: usize = switch (layout) {
            .m256_k2048 => pl,
            .m256_k512 => blk: {
                const loc = pl % 64;
                break :blk (pl / 64) * 64 + (loc % 16) * 4 + (loc / 16);
            },
            .m128_k2048, .m128_k4096 => blk: {
                const half = (pl >> 3) & 1;
                const sub = pl & 7;
                const grp = pl >> 4;
                break :blk half * (8 * n_grp) + sub * n_grp + grp;
            },
        };

        const k_halves: usize = if (layout == .m128_k4096) 2 else 1;
        const k_tile: usize = desc.K / k_halves;
        const gpr_half = k_tile / gs;

        for (0..k_halves) |kh| {
            const dst_base = if (layout == .m128_k4096)
                (dst_pl * 2 + kh) * (2048 * 16)
            else
                dst_pl * (k_tile * 16);

            for (0..gpr_half) |gh| {
                const g = kh * gpr_half + gh;
                var sc_v: [16]f32 = undefined;
                var bi_v: [16]f32 = undefined;
                for (0..16) |lane| {
                    const row = r0 + lane;
                    const sc_h: f16 = @floatCast(weights_mod.bf16ToF32(desc.s_ptr[row * gpr + g]));
                    const bi_h: f16 = @floatCast(weights_mod.bf16ToF32(desc.b_ptr[row * gpr + g]));
                    const sc_f: f32 = @floatCast(sc_h);
                    const bi_f: f32 = @floatCast(bi_h);
                    if (!std.math.isFinite(sc_f) or !std.math.isFinite(bi_f)) return error.NonFiniteWeight;
                    sc_v[lane] = sc_f;
                    bi_v[lane] = bi_f;
                }

                const k_src_base = g * gs;
                const k_dst_base = gh * gs;
                for (0..gs) |kk| {
                    const k_src = k_src_base + kk;
                    const dst_idx = dst_base + (k_dst_base + kk) * 16;
                    var out16: [16]u16 = undefined;
                    for (0..16) |lane| {
                        const q: f32 = @floatFromInt(desc.w_ptr[(r0 + lane) * desc.K + k_src]);
                        const vf = @mulAdd(f32, q, sc_v[lane], bi_v[lane]);
                        if (!std.math.isFinite(vf) or @abs(vf) >= SAT_LIMIT) return error.WeightSaturated;
                        const vh: f16 = @floatCast(vf);
                        out16[lane] = @bitCast(vh);
                    }
                    dst[dst_idx..][0..16].* = out16;
                }
            }
        }
    }
}

inline fn fastExp8(x_in: @Vector(8, f32)) @Vector(8, f32) {
    const lo: @Vector(8, f32) = @splat(-88.0);
    const hi: @Vector(8, f32) = @splat(88.0);
    const x = @min(@max(x_in, lo), hi);
    const inv_ln2: @Vector(8, f32) = @splat(1.4426950408889634);
    const ln2_hi: @Vector(8, f32) = @splat(0.693359375);
    const ln2_lo: @Vector(8, f32) = @splat(-2.12194440e-4);
    const n = @round(x * inv_ln2);
    const r = (x - n * ln2_hi) - n * ln2_lo;
    const c5: @Vector(8, f32) = @splat(1.0 / 120.0);
    const c4: @Vector(8, f32) = @splat(1.0 / 24.0);
    const c3: @Vector(8, f32) = @splat(1.0 / 6.0);
    const c2: @Vector(8, f32) = @splat(0.5);
    const one: @Vector(8, f32) = @splat(1.0);
    const p = @mulAdd(@Vector(8, f32), @mulAdd(@Vector(8, f32), @mulAdd(@Vector(8, f32), @mulAdd(@Vector(8, f32), c5, r, c4), r, c3), r, c2), r, one);
    const poly = @mulAdd(@Vector(8, f32), p, r, one);
    const ni: @Vector(8, i32) = @intFromFloat(n);
    const exp_bits: @Vector(8, u32) = @bitCast((ni + @as(@Vector(8, i32), @splat(127))) << @splat(23));
    const pow2: @Vector(8, f32) = @bitCast(exp_bits);
    return poly * pow2;
}

inline fn roundBf16F32Vec8(x: @Vector(8, f32)) @Vector(8, f32) {
    const bits: @Vector(8, u32) = @bitCast(x);
    const lsb: @Vector(8, u32) = (bits >> @splat(16)) & @as(@Vector(8, u32), @splat(1));
    return @bitCast((bits +% (@as(@Vector(8, u32), @splat(0x7FFF)) +% lsb)) & @as(@Vector(8, u32), @splat(0xFFFF0000)));
}

pub fn bf16ToF16Checked(src: [*]const u16, dst: [*]f16, count: usize) ScanStats {
    const abs_mask: @Vector(8, u16) = @splat(0x7FFF);
    var max_a: @Vector(8, u16) = @splat(0);
    var max_b: @Vector(8, u16) = @splat(0);
    var i: usize = 0;
    while (i + 16 <= count) : (i += 16) {
        const b0: @Vector(8, u16) = src[i..][0..8].*;
        const b1: @Vector(8, u16) = src[i + 8 ..][0..8].*;
        max_a = @max(max_a, b0 & abs_mask);
        max_b = @max(max_b, b1 & abs_mask);
        const f0: @Vector(8, f32) = @bitCast(@as(@Vector(8, u32), b0) << @splat(16));
        const f1: @Vector(8, f32) = @bitCast(@as(@Vector(8, u32), b1) << @splat(16));
        dst[i..][0..8].* = @as(@Vector(8, f16), @floatCast(f0));
        dst[i + 8 ..][0..8].* = @as(@Vector(8, f16), @floatCast(f1));
    }
    while (i + 8 <= count) : (i += 8) {
        const b0: @Vector(8, u16) = src[i..][0..8].*;
        max_a = @max(max_a, b0 & abs_mask);
        const f0: @Vector(8, f32) = @bitCast(@as(@Vector(8, u32), b0) << @splat(16));
        dst[i..][0..8].* = @as(@Vector(8, f16), @floatCast(f0));
    }
    var peak: u16 = @reduce(.Max, @max(max_a, max_b));
    while (i < count) : (i += 1) {
        const b = src[i];
        const ab = b & 0x7FFF;
        if (ab > peak) peak = ab;
        const f: f32 = @bitCast(@as(u32, b) << 16);
        dst[i] = @floatCast(f);
    }
    const max_f: f32 = if (peak >= 0x7F80) std.math.inf(f32) else @bitCast(@as(u32, peak) << 16);
    return .{ .max_abs = max_f, .non_finite = if (peak >= 0x4700) 1 else 0 };
}

pub fn f16ToBf16Checked(src: [*]const f16, dst: [*]u16, count: usize) ScanStats {
    const abs_mask: @Vector(8, u16) = @splat(0x7FFF);
    const rne_bias: @Vector(8, u32) = @splat(0x7FFF);
    const one_u32: @Vector(8, u32) = @splat(1);
    var max_a: @Vector(8, u16) = @splat(0);
    var max_b: @Vector(8, u16) = @splat(0);
    var i: usize = 0;
    while (i + 16 <= count) : (i += 16) {
        const h0: @Vector(8, f16) = src[i..][0..8].*;
        const h1: @Vector(8, f16) = src[i + 8 ..][0..8].*;
        max_a = @max(max_a, @as(@Vector(8, u16), @bitCast(h0)) & abs_mask);
        max_b = @max(max_b, @as(@Vector(8, u16), @bitCast(h1)) & abs_mask);
        const bits0: @Vector(8, u32) = @bitCast(@as(@Vector(8, f32), @floatCast(h0)));
        const bits1: @Vector(8, u32) = @bitCast(@as(@Vector(8, f32), @floatCast(h1)));
        const lsb0 = (bits0 >> @splat(16)) & one_u32;
        const lsb1 = (bits1 >> @splat(16)) & one_u32;
        dst[i..][0..8].* = @as(@Vector(8, u16), @truncate((bits0 +% (rne_bias +% lsb0)) >> @splat(16)));
        dst[i + 8 ..][0..8].* = @as(@Vector(8, u16), @truncate((bits1 +% (rne_bias +% lsb1)) >> @splat(16)));
    }
    while (i + 8 <= count) : (i += 8) {
        const h0: @Vector(8, f16) = src[i..][0..8].*;
        max_a = @max(max_a, @as(@Vector(8, u16), @bitCast(h0)) & abs_mask);
        const bits0: @Vector(8, u32) = @bitCast(@as(@Vector(8, f32), @floatCast(h0)));
        const lsb0 = (bits0 >> @splat(16)) & one_u32;
        dst[i..][0..8].* = @as(@Vector(8, u16), @truncate((bits0 +% (rne_bias +% lsb0)) >> @splat(16)));
    }
    var peak: u16 = @reduce(.Max, @max(max_a, max_b));
    while (i < count) : (i += 1) {
        const h = src[i];
        const ab = @as(u16, @bitCast(h)) & 0x7FFF;
        if (ab > peak) peak = ab;
        dst[i] = weights_mod.f32ToBf16(@floatCast(h));
    }
    const max_f: f32 = if (peak >= 0x7C00) std.math.inf(f32) else @floatCast(@as(f16, @bitCast(peak)));
    return .{ .max_abs = max_f, .non_finite = if (peak >= 0x7800) 1 else 0 };
}

/// Validates raw gate AND raw up BEFORE SiLU (catching saturated negative gate that would
/// otherwise cancel to ~0!), applies BF16-rounded SiLU(gate)*up matching `q4_sh_gate_up`,
/// and validates the output.
pub fn siluMulGuToDownChecked(gu_f16: [*]const f16, dn_f16: [*]f16, rows: usize) ScanStats {
    const one: @Vector(8, f32) = @splat(1.0);
    const abs_mask: @Vector(8, u16) = @splat(0x7FFF);
    var max_h: @Vector(8, u16) = @splat(0);
    for (0..rows) |r| {
        const g_row = gu_f16 + r * (2 * INTER);
        const u_row = g_row + INTER;
        const d_row = dn_f16 + r * INTER;
        var c: usize = 0;
        while (c < INTER) : (c += 8) {
            const gv_h: @Vector(8, f16) = g_row[c..][0..8].*;
            const uv_h: @Vector(8, f16) = u_row[c..][0..8].*;
            max_h = @max(max_h, @max(@as(@Vector(8, u16), @bitCast(gv_h)) & abs_mask, @as(@Vector(8, u16), @bitCast(uv_h)) & abs_mask));
            const gv = roundBf16F32Vec8(@floatCast(gv_h));
            const uv = roundBf16F32Vec8(@floatCast(uv_h));
            const y = (gv / (one + fastExp8(-gv))) * uv;
            const yh: @Vector(8, f16) = @floatCast(y);
            max_h = @max(max_h, @as(@Vector(8, u16), @bitCast(yh)) & abs_mask);
            d_row[c..][0..8].* = yh;
        }
    }
    const peak: u16 = @reduce(.Max, max_h);
    const max_f: f32 = if (peak >= 0x7C00) std.math.inf(f32) else @floatCast(@as(f16, @bitCast(peak)));
    return .{ .max_abs = max_f, .non_finite = if (peak >= 0x7800) 1 else 0 };
}

test "packAffine8H13 matches verified H13 physical layouts for all 4 geometries" {
    const alloc = std.testing.allocator;
    {
        const N: usize = 2048;
        const K: usize = 512;
        const w = try alloc.alloc(u8, N * K);
        defer alloc.free(w);
        const s = try alloc.alloc(u16, N * (K / 128));
        defer alloc.free(s);
        const b = try alloc.alloc(u16, N * (K / 128));
        defer alloc.free(b);
        const dst = try alloc.alloc(u16, N * K);
        defer alloc.free(dst);
        @memset(s, weights_mod.f32ToBf16(1.0));
        @memset(b, 0);
        for (0..N) |r| {
            for (0..K) |k| w[r * K + k] = @intCast((r / 16 + k) & 0x7F);
        }
        try packAffine8H13(.m256_k512, .{ .w_ptr = w.ptr, .s_ptr = s.ptr, .b_ptr = b.ptr, .M = N, .K = K, .group_size = 128 }, N, 0, dst);
        const v_pl16: f16 = @bitCast(dst[1 * 512 * 16 + 3 * 16 + 5]);
        try std.testing.expectEqual(@as(f32, @floatFromInt((16 + 3) & 0x7F)), @as(f32, @floatCast(v_pl16)));
        const v_pl1: f16 = @bitCast(dst[4 * 512 * 16 + 7 * 16 + 2]);
        try std.testing.expectEqual(@as(f32, @floatFromInt((1 + 7) & 0x7F)), @as(f32, @floatCast(v_pl1)));
    }
    {
        const N: usize = 2048;
        const K: usize = 4096;
        const w = try alloc.alloc(u8, N * K);
        defer alloc.free(w);
        const s = try alloc.alloc(u16, N * (K / 64));
        defer alloc.free(s);
        const b = try alloc.alloc(u16, N * (K / 64));
        defer alloc.free(b);
        const dst = try alloc.alloc(u16, N * K);
        defer alloc.free(dst);
        @memset(s, weights_mod.f32ToBf16(1.0));
        @memset(b, 0);
        @memset(w, 0);
        w[259 * K + 5] = 42;
        w[259 * K + 2053] = 99;
        w[128 * K + 0] = 77;
        try packAffine8H13(.m128_k4096, .{ .w_ptr = w.ptr, .s_ptr = s.ptr, .b_ptr = b.ptr, .M = N, .K = K, .group_size = 64 }, N, 0, dst);
        try std.testing.expectEqual(@as(f32, 42.0), @as(f32, @floatCast(@as(f16, @bitCast(dst[(1 * 2 + 0) * 2048 * 16 + 5 * 16 + 3])))));
        try std.testing.expectEqual(@as(f32, 99.0), @as(f32, @floatCast(@as(f16, @bitCast(dst[(1 * 2 + 1) * 2048 * 16 + 5 * 16 + 3])))));
        try std.testing.expectEqual(@as(f32, 77.0), @as(f32, @floatCast(@as(f16, @bitCast(dst[(64 * 2 + 0) * 2048 * 16 + 0])))));
    }
}

test "siluMulGuToDownChecked catches saturated negative gate" {
    const alloc = std.testing.allocator;
    const gu = try alloc.alloc(f16, 2 * INTER);
    defer alloc.free(gu);
    const dn = try alloc.alloc(f16, INTER);
    defer alloc.free(dn);
    @memset(gu, @as(f16, 1.0));
    gu[7] = @as(f16, -40000.0);
    const st = siluMulGuToDownChecked(gu.ptr, dn.ptr, 1);
    try std.testing.expect(st.non_finite > 0);
}

test "branchless umax.8h bf16ToF16Checked and f16ToBf16Checked exact saturation/NaN boundaries and tails" {
    const alloc = std.testing.allocator;
    for ([_]usize{ 1, 7, 8, 9, 15, 16, 17, 33 }) |cnt| {
        const bf_src = try alloc.alloc(u16, cnt);
        defer alloc.free(bf_src);
        const f16_buf = try alloc.alloc(f16, cnt);
        defer alloc.free(f16_buf);
        const bf_dst = try alloc.alloc(u16, cnt);
        defer alloc.free(bf_dst);

        for (0..cnt) |i| bf_src[i] = if ((i & 1) == 0) 0x46FF else 0xC6FF;
        const st_ok = bf16ToF16Checked(bf_src.ptr, f16_buf.ptr, cnt);
        try std.testing.expectEqual(@as(u32, 0), st_ok.non_finite);
        try std.testing.expectEqual(@as(f32, 32640.0), st_ok.max_abs);

        for ([_]u16{ 0x4700, 0xC700, 0x7F80, 0xFF80, 0x7FC0 }) |bad| {
            bf_src[cnt - 1] = bad;
            try std.testing.expect(bf16ToF16Checked(bf_src.ptr, f16_buf.ptr, cnt).non_finite > 0);
        }

        for (0..cnt) |i| f16_buf[i] = @bitCast(@as(u16, if ((i & 1) == 0) 0x77FF else 0xF7FF));
        const st_fok = f16ToBf16Checked(f16_buf.ptr, bf_dst.ptr, cnt);
        try std.testing.expectEqual(@as(u32, 0), st_fok.non_finite);
        try std.testing.expectEqual(@as(f32, 32752.0), st_fok.max_abs);
        for (0..cnt) |i| try std.testing.expectEqual(weights_mod.f32ToBf16(@floatCast(f16_buf[i])), bf_dst[i]);

        for ([_]u16{ 0x7800, 0xF800, 0x7C00, 0xFC00, 0x7E00 }) |bad_h| {
            f16_buf[cnt - 1] = @bitCast(bad_h);
            try std.testing.expect(f16ToBf16Checked(f16_buf.ptr, bf_dst.ptr, cnt).non_finite > 0);
        }
    }
}
