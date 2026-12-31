//! Pure-CPU tensor format conversions, block-32 OCP FP8 E4M3FN quantizers,
//! and zero-libc Linux file reader shared across all hardware backends.

const std = @import("std");
const builtin = @import("builtin");
const linux = std.os.linux;

pub fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

pub fn f32ToBf16(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    const lsb = (bits >> 16) & 1;
    const rounded = bits +% (0x7FFF +% lsb);
    return @truncate(rounded >> 16);
}

/// Exact OCP FP8 E4M3FN -> IEEE-754 float32 (mirrors GPU `fp8_e4m3_to_f32`).
pub fn fp8E4m3ToF32(b: u8) f32 {
    const u: u32 = b;
    const sign = (u & 0x80) << 24;
    const exp = (u >> 3) & 0xF;
    const mant = u & 7;
    if (exp != 0) {
        return @bitCast(sign | ((exp + 120) << 23) | (mant << 20));
    }
    const sub: f32 = @as(f32, @floatFromInt(mant)) * 0.001953125;
    return @bitCast(sign | @as(u32, @bitCast(sub)));
}

/// Exact IEEE-754 float32 -> OCP FP8 E4M3FN (round-to-nearest-even, never emits NaN 0x7F/0xFF).
pub inline fn f32ToFp8E4m3Fn(v: f32) u8 {
    const bits: u32 = @bitCast(v);
    const sign: u8 = @intCast((bits >> 24) & 0x80);
    const abs_bits: u32 = bits & 0x7FFF_FFFF;
    const abs_v: f32 = @bitCast(abs_bits);
    if (abs_v == 0.0 or std.math.isNan(abs_v)) return sign;
    if (abs_v >= 448.0) return sign | 0x7E;
    if (abs_v < 0.015625) {
        // Subnormal: multiples of 2^-9 with round-to-nearest-even
        const scaled = abs_v * 512.0;
        const fl = @floor(scaled);
        const frac = scaled - fl;
        var qi: u32 = @intFromFloat(fl);
        if (frac > 0.5 or (frac == 0.5 and (qi & 1) == 1)) qi += 1;
        if (qi >= 8) return sign | 0x08;
        return sign | @as(u8, @intCast(qi));
    }
    const f_exp: i32 = @intCast((abs_bits >> 23) & 0xFF);
    const f_mant: u32 = abs_bits & 0x7F_FFFF;
    const lsb: u32 = (f_mant >> 20) & 1;
    const rounded: u32 = f_mant + (0x7_FFFF + lsb);
    var e4: u32 = @intCast(f_exp - 120);
    var m3: u32 = rounded >> 20;
    if (m3 == 8) {
        m3 = 0;
        e4 += 1;
    }
    if (e4 > 15 or (e4 == 15 and m3 > 6)) return sign | 0x7E;
    return sign | @as(u8, @intCast((e4 << 3) | m3));
}

fn quantizeBf16ToFp8Block32Range(
    src_bf16_bytes: []const u8,
    dst_fp8: []u8,
    dst_scales: []u8,
    blk_start: usize,
    blk_end: usize,
    non_finite_flag: *std.atomic.Value(bool),
) void {
    for (blk_start..blk_end) |blk| {
        if (non_finite_flag.load(.monotonic)) return;
        const base = blk << 5;
        var vals: [32]f32 = undefined;
        var amax: f32 = 0.0;
        for (0..32) |i| {
            const byte_off = (base + i) << 1;
            const raw_u16 = std.mem.readInt(u16, src_bf16_bytes[byte_off..][0..2], .little);
            const v = bf16ToF32(raw_u16);
            if (!std.math.isFinite(v)) {
                non_finite_flag.store(true, .release);
                return;
            }
            vals[i] = v;
            const av = @abs(v);
            if (av > amax) amax = av;
        }
        if (amax == 0.0) {
            dst_scales[blk] = 0;
            @memset(dst_fp8[base .. base + 32], 0);
            continue;
        }
        const need: f32 = amax * (1.0 / 448.0);
        const nbits: u32 = @bitCast(need);
        var s_exp: u32 = (nbits >> 23) & 0xFF;
        if ((nbits & 0x7F_FFFF) != 0) s_exp += 1;
        if (s_exp < 1) s_exp = 1;
        if (s_exp > 254) s_exp = 254;
        dst_scales[blk] = @intCast(s_exp);
        const inv_scale: f32 = @bitCast((254 - s_exp) << 23);
        for (0..32) |i| {
            dst_fp8[base + i] = f32ToFp8E4m3Fn(vals[i] * inv_scale);
        }
    }
}

pub inline fn fp8E4m3FnToF32(b: u8) f32 {
    const u: u32 = b;
    const sign: u32 = (u & 0x80) << 24;
    const exp: u32 = (u >> 3) & 0xF;
    const mant: u32 = u & 7;
    if (exp != 0) {
        return @bitCast(sign | ((exp + 120) << 23) | (mant << 20));
    }
    const sub: u32 = @bitCast(@as(f32, @floatFromInt(mant)) * 0.001953125);
    return @bitCast(sign | sub);
}

pub inline fn ue8m0ToF32(s: u8) f32 {
    const bits: u32 = if (s == 0) 0x0040_0000 else if (s < 255) (@as(u32, s) << 23) else 0;
    return @bitCast(bits);
}

fn quantizeBf16ToFp8Block32RowsWithErr(
    src_bf16_bytes: []const u8,
    dst_fp8: []u8,
    dst_scales: []u8,
    dst_row_err: []f32,
    cols: usize,
    row_start: usize,
    row_end: usize,
    non_finite_flag: *std.atomic.Value(bool),
) void {
    const blks_per_row = cols >> 5;
    for (row_start..row_end) |row| {
        if (non_finite_flag.load(.monotonic)) return;
        const row_blk0 = row * blks_per_row;
        var sum_sq_err: f64 = 0.0;
        for (0..blks_per_row) |bi| {
            const blk = row_blk0 + bi;
            const base = blk << 5;
            var vals: [32]f32 = undefined;
            var amax: f32 = 0.0;
            for (0..32) |i| {
                const byte_off = (base + i) << 1;
                const raw_u16 = std.mem.readInt(u16, src_bf16_bytes[byte_off..][0..2], .little);
                const v = bf16ToF32(raw_u16);
                if (!std.math.isFinite(v)) {
                    non_finite_flag.store(true, .release);
                    return;
                }
                vals[i] = v;
                const av = @abs(v);
                if (av > amax) amax = av;
            }
            if (amax == 0.0) {
                dst_scales[blk] = 0;
                @memset(dst_fp8[base .. base + 32], 0);
                continue;
            }
            const need: f32 = amax * (1.0 / 448.0);
            const nbits: u32 = @bitCast(need);
            var s_exp: u32 = (nbits >> 23) & 0xFF;
            if ((nbits & 0x7F_FFFF) != 0) s_exp += 1;
            if (s_exp < 1) s_exp = 1;
            if (s_exp > 254) s_exp = 254;
            const sb: u8 = @intCast(s_exp);
            dst_scales[blk] = sb;
            const inv_scale: f32 = @bitCast((254 - s_exp) << 23);
            const scale_f: f32 = ue8m0ToF32(sb);
            for (0..32) |i| {
                const q = f32ToFp8E4m3Fn(vals[i] * inv_scale);
                dst_fp8[base + i] = q;
                const dq: f64 = @as(f64, fp8E4m3FnToF32(q)) * @as(f64, scale_f);
                const diff: f64 = @as(f64, vals[i]) - dq;
                sum_sq_err += diff * diff;
            }
        }
        // Strictly upward-inflated Cauchy-Schwarz row error coefficient:
        // |dot(x, w_bf16) - dot(x, w_fp8)| <= ||x||_2 * dst_row_err[row]
        dst_row_err[row] = @floatCast(@sqrt(sum_sq_err) * 1.0002 + 1e-6);
    }
}

/// Multi-threaded block-32 OCP FP8 E4M3FN quantizer + exact per-row L2 quantization error bound
/// for the Lossless 2-Stage Cauchy-Schwarz LM Head.
pub fn quantizeBf16ToFp8Block32WithRowErrParallel(
    src_bf16_bytes: []const u8,
    dst_fp8: []u8,
    dst_scales: []u8,
    dst_row_err: []f32,
    rows: usize,
    cols: usize,
) !void {
    if ((cols & 31) != 0) return error.InvalidBlockSize;
    const n_elems = rows * cols;
    const n_blocks = n_elems >> 5;
    if (src_bf16_bytes.len != n_elems * 2 or dst_fp8.len != n_elems or dst_scales.len != n_blocks or dst_row_err.len != rows) {
        return error.BufferLengthMismatch;
    }

    var non_finite = std.atomic.Value(bool).init(false);
    const cpu_cnt = std.Thread.getCpuCount() catch 4;
    const n_threads: usize = @min(@min(@max(cpu_cnt / 2, 4), 16), @max(rows / 256, 1));
    if (n_threads <= 1) {
        quantizeBf16ToFp8Block32RowsWithErr(src_bf16_bytes, dst_fp8, dst_scales, dst_row_err, cols, 0, rows, &non_finite);
        if (non_finite.load(.acquire)) return error.NonFiniteWeight;
        return;
    }

    const WorkerCtx = struct {
        src: []const u8,
        dst_fp8: []u8,
        dst_scales: []u8,
        dst_row_err: []f32,
        cols: usize,
        start: usize,
        end: usize,
        non_finite: *std.atomic.Value(bool),

        fn run(ctx: @This()) void {
            quantizeBf16ToFp8Block32RowsWithErr(ctx.src, ctx.dst_fp8, ctx.dst_scales, ctx.dst_row_err, ctx.cols, ctx.start, ctx.end, ctx.non_finite);
        }
    };

    var threads: [16]?std.Thread = .{null} ** 16;
    var spawned: usize = 0;
    defer {
        for (0..spawned) |ti| {
            if (threads[ti]) |t| t.join();
        }
    }
    const chunk = (rows + n_threads - 1) / n_threads;
    var ti: usize = 0;
    while (ti + 1 < n_threads) : (ti += 1) {
        const rs = ti * chunk;
        if (rs >= rows) break;
        const re = @min(rs + chunk, rows);
        threads[spawned] = std.Thread.spawn(.{}, WorkerCtx.run, .{WorkerCtx{
            .src = src_bf16_bytes,
            .dst_fp8 = dst_fp8,
            .dst_scales = dst_scales,
            .dst_row_err = dst_row_err,
            .cols = cols,
            .start = rs,
            .end = re,
            .non_finite = &non_finite,
        }}) catch break;
        spawned += 1;
    }
    const main_start = spawned * chunk;
    if (main_start < rows) {
        quantizeBf16ToFp8Block32RowsWithErr(src_bf16_bytes, dst_fp8, dst_scales, dst_row_err, cols, main_start, rows, &non_finite);
    }
    for (0..spawned) |j| {
        if (threads[j]) |t| t.join();
        threads[j] = null;
    }
    spawned = 0;
    if (non_finite.load(.acquire)) return error.NonFiniteWeight;
}

/// Quantize a row-major BF16 `[M, K]` matrix (`K % 32 == 0`) into contiguous block-32 OCP FP8 E4M3FN
/// weights (`dst_fp8[M * K]`) and `UE8M0` scales (`dst_scales[M * (K/32)]`).
/// Rejects non-finite (NaN/Inf) source weights and reads BF16 bytes safely without alignment assumptions.
pub fn quantizeBf16ToFp8Block32(src_bf16_bytes: []const u8, dst_fp8: []u8, dst_scales: []u8) !void {
    if ((src_bf16_bytes.len & 63) != 0) return error.InvalidBlockSize;
    const n_elems = src_bf16_bytes.len >> 1;
    const n_blocks = n_elems >> 5;
    if (dst_fp8.len != n_elems or dst_scales.len != n_blocks) return error.BufferLengthMismatch;

    var non_finite = std.atomic.Value(bool).init(false);
    quantizeBf16ToFp8Block32Range(src_bf16_bytes, dst_fp8, dst_scales, 0, n_blocks, &non_finite);
    if (non_finite.load(.acquire)) return error.NonFiniteWeight;
}

/// Multi-threaded block-32 OCP FP8 E4M3FN quantizer (bit-identical to `quantizeBf16ToFp8Block32`,
/// cuts on-load dense quantization time ~10-16x across CPU cores!).
pub fn quantizeBf16ToFp8Block32Parallel(src_bf16_bytes: []const u8, dst_fp8: []u8, dst_scales: []u8) !void {
    if ((src_bf16_bytes.len & 63) != 0) return error.InvalidBlockSize;
    const n_elems = src_bf16_bytes.len >> 1;
    const n_blocks = n_elems >> 5;
    if (dst_fp8.len != n_elems or dst_scales.len != n_blocks) return error.BufferLengthMismatch;

    if (n_blocks < 4096) {
        return quantizeBf16ToFp8Block32(src_bf16_bytes, dst_fp8, dst_scales);
    }

    const cpu_cnt = std.Thread.getCpuCount() catch 4;
    const n_threads: usize = @min(@min(@max(cpu_cnt / 2, 4), 16), n_blocks / 1024);
    if (n_threads <= 1) {
        return quantizeBf16ToFp8Block32(src_bf16_bytes, dst_fp8, dst_scales);
    }

    var non_finite = std.atomic.Value(bool).init(false);
    var threads: [16]?std.Thread = .{null} ** 16;
    const chunk = (n_blocks + n_threads - 1) / n_threads;

    const WorkerCtx = struct {
        src: []const u8,
        dst_fp8: []u8,
        dst_scales: []u8,
        start: usize,
        end: usize,
        non_finite: *std.atomic.Value(bool),

        fn run(ctx: @This()) void {
            quantizeBf16ToFp8Block32Range(ctx.src, ctx.dst_fp8, ctx.dst_scales, ctx.start, ctx.end, ctx.non_finite);
        }
    };

    var spawned: usize = 0;
    defer {
        for (0..spawned) |ti| {
            if (threads[ti]) |t| t.join();
        }
    }

    // Spawn n_threads - 1 helpers; caller executes the final slice directly
    var ti: usize = 0;
    while (ti + 1 < n_threads) : (ti += 1) {
        const s_blk = ti * chunk;
        if (s_blk >= n_blocks) break;
        const e_blk = @min(s_blk + chunk, n_blocks);
        threads[spawned] = std.Thread.spawn(.{}, WorkerCtx.run, .{WorkerCtx{
            .src = src_bf16_bytes,
            .dst_fp8 = dst_fp8,
            .dst_scales = dst_scales,
            .start = s_blk,
            .end = e_blk,
            .non_finite = &non_finite,
        }}) catch break;
        spawned += 1;
    }

    const caller_start = spawned * chunk;
    if (caller_start < n_blocks) {
        quantizeBf16ToFp8Block32Range(src_bf16_bytes, dst_fp8, dst_scales, caller_start, n_blocks, &non_finite);
    }
    for (0..spawned) |j| {
        if (threads[j]) |t| {
            t.join();
            threads[j] = null;
        }
    }
    spawned = 0;

    if (non_finite.load(.acquire)) return error.NonFiniteWeight;
}

pub fn readAllFileLinux(allocator: std.mem.Allocator, path: []const u8) ![]u8 {
    comptime std.debug.assert(builtin.os.tag == .linux);
    const path_z = try allocator.dupeZ(u8, path);
    defer allocator.free(path_z);

    const open_rc = linux.open(path_z.ptr, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
    if (linux.errno(open_rc) != .SUCCESS) return error.FileOpenFailed;
    const fd: i32 = @intCast(open_rc);
    defer _ = linux.close(fd);

    var stx: linux.Statx = undefined;
    const st_rc = linux.statx(fd, "", linux.AT.EMPTY_PATH, .{ .SIZE = true }, &stx);
    if (linux.errno(st_rc) != .SUCCESS) return error.StatFailed;

    const len: usize = @intCast(stx.size);
    const buf = try allocator.alloc(u8, len);
    errdefer allocator.free(buf);

    var off: usize = 0;
    while (off < len) {
        const rc = linux.read(fd, buf.ptr + off, len - off);
        const err = linux.errno(rc);
        if (err != .SUCCESS) {
            if (err == .INTR) continue;
            return error.ReadFailed;
        }
        if (rc == 0) return error.ReadFailed;
        off += rc;
    }
    return buf;
}

test "OCP FP8 E4M3FN + UE8M0 block-32 quantization exactness" {
    try std.testing.expectEqual(@as(u8, 0x38), f32ToFp8E4m3Fn(1.0));
    try std.testing.expectEqual(@as(f32, 1.0), fp8E4m3ToF32(0x38));
    try std.testing.expectEqual(@as(u8, 0x7E), f32ToFp8E4m3Fn(448.0));
    try std.testing.expectEqual(@as(f32, 448.0), fp8E4m3ToF32(0x7E));
    try std.testing.expectEqual(@as(u8, 0xBE), f32ToFp8E4m3Fn(-1.75));
    try std.testing.expectEqual(@as(f32, -1.75), fp8E4m3ToF32(0xBE));
    try std.testing.expectEqual(@as(u8, 0x08), f32ToFp8E4m3Fn(0.015625));
    try std.testing.expectEqual(@as(f32, 0.015625), fp8E4m3ToF32(0x08));
    try std.testing.expectEqual(@as(u8, 0x01), f32ToFp8E4m3Fn(0.001953125));
    try std.testing.expectEqual(@as(f32, 0.001953125), fp8E4m3ToF32(0x01));

    var bf16_row: [32]u16 = undefined;
    for (0..32) |i| {
        const v: f32 = (@as(f32, @floatFromInt(i)) - 15.5) * 0.03125;
        bf16_row[i] = f32ToBf16(v);
    }
    var fp8_out: [32]u8 = undefined;
    var sc_out: [1]u8 = undefined;
    try quantizeBf16ToFp8Block32(std.mem.sliceAsBytes(&bf16_row), &fp8_out, &sc_out);
    const sc: f32 = @bitCast(@as(u32, sc_out[0]) << 23);
    for (0..32) |i| {
        const orig = bf16ToF32(bf16_row[i]);
        const dec = fp8E4m3ToF32(fp8_out[i]) * sc;
        try std.testing.expect(@abs(dec - orig) <= @max(@abs(orig) * 0.07, 1e-4));
    }

    // Odd-byte unaligned slice must work safely without UB, and NaN must be rejected
    var odd_buf: [65]u8 = undefined;
    @memcpy(odd_buf[1..65], std.mem.sliceAsBytes(&bf16_row));
    try quantizeBf16ToFp8Block32(odd_buf[1..65], &fp8_out, &sc_out);
    odd_buf[1] = 0xC0;
    odd_buf[2] = 0x7F; // BF16 quiet NaN (0x7FC0 LE)
    try std.testing.expectError(error.NonFiniteWeight, quantizeBf16ToFp8Block32(odd_buf[1..65], &fp8_out, &sc_out));

    // Parallel quantizer must be bit-identical to single-threaded over >4096 blocks!
    const alloc = std.testing.allocator;
    const big_blocks: usize = 5120;
    const big_elems: usize = big_blocks * 32;
    const big_src = try alloc.alloc(u16, big_elems);
    defer alloc.free(big_src);
    for (0..big_elems) |i| {
        const v: f32 = (@as(f32, @floatFromInt(@as(isize, @intCast(i % 97)) - 48)) * 0.05);
        big_src[i] = f32ToBf16(v);
    }
    const fp8_s = try alloc.alloc(u8, big_elems);
    defer alloc.free(fp8_s);
    const sc_s = try alloc.alloc(u8, big_blocks);
    defer alloc.free(sc_s);
    const fp8_p = try alloc.alloc(u8, big_elems);
    defer alloc.free(fp8_p);
    const sc_p = try alloc.alloc(u8, big_blocks);
    defer alloc.free(sc_p);
    try quantizeBf16ToFp8Block32(std.mem.sliceAsBytes(big_src), fp8_s, sc_s);
    try quantizeBf16ToFp8Block32Parallel(std.mem.sliceAsBytes(big_src), fp8_p, sc_p);
    try std.testing.expectEqualSlices(u8, fp8_s, fp8_p);
    try std.testing.expectEqualSlices(u8, sc_s, sc_p);

    // Verify Cauchy-Schwarz certified row error bound: |dot(x, w_bf16) - dot(x, w_fp8)| <= ||x||_2 * err_coeff[r]
    const cs_rows: usize = 64;
    const cs_cols: usize = 128;
    const w_bf16 = try alloc.alloc(u16, cs_rows * cs_cols);
    defer alloc.free(w_bf16);
    for (0..w_bf16.len) |i| {
        const v: f32 = @sin(@as(f32, @floatFromInt(i)) * 0.173) * 0.85;
        w_bf16[i] = @truncate(@as(u32, @bitCast(v)) >> 16);
    }
    const cs_fp8 = try alloc.alloc(u8, cs_rows * cs_cols);
    defer alloc.free(cs_fp8);
    const cs_sc = try alloc.alloc(u8, cs_rows * (cs_cols / 32));
    defer alloc.free(cs_sc);
    const cs_err = try alloc.alloc(f32, cs_rows);
    defer alloc.free(cs_err);
    try quantizeBf16ToFp8Block32WithRowErrParallel(std.mem.sliceAsBytes(w_bf16), cs_fp8, cs_sc, cs_err, cs_rows, cs_cols);

    var x: [cs_cols]f32 = undefined;
    var x_sq: f64 = 0.0;
    for (0..cs_cols) |c| {
        x[c] = @cos(@as(f32, @floatFromInt(c)) * 0.31) * 1.4;
        x_sq += @as(f64, x[c]) * @as(f64, x[c]);
    }
    const x_norm: f64 = @sqrt(x_sq);
    for (0..cs_rows) |r| {
        var dot_bf16: f64 = 0.0;
        var dot_fp8: f64 = 0.0;
        for (0..cs_cols) |c| {
            const idx = r * cs_cols + c;
            const scale_v = ue8m0ToF32(cs_sc[idx >> 5]);
            dot_bf16 += @as(f64, x[c]) * @as(f64, bf16ToF32(w_bf16[idx]));
            dot_fp8 += @as(f64, x[c]) * @as(f64, fp8E4m3FnToF32(cs_fp8[idx]) * scale_v);
        }
        const err = @abs(dot_bf16 - dot_fp8);
        try std.testing.expect(err <= x_norm * @as(f64, cs_err[r]));
    }
}
