//! Zero-Libc Persistent-Pool AVX2/FMA SIMD OCP-MXFP4 MoE Kernel for Mistral 5 Nano.
//!
//! Directly executes Mistral 5 routed experts (`w1 [4096, 768]` + `SquaredReLU(clamp=16)` + `w2 [768, 4096]`)
//! from contiguous `3,342,336 B` (`3.1875 MiB`) RAM-resident MXFP4 expert blocks (`w1|w1_scale|w2|w2_scale`)
//! with zero PCIe weight traffic. Designed for CPU+GPU Hybrid MoE on 1x RTX 5090 (32 GiB):
//! GPU executes VRAM-resident hot experts while this pool executes RAM-resident cold experts
//! concurrently, exchanging only 1.5 KiB BF16 latent inputs and 3 KiB FP32 latent outputs!

const std = @import("std");
const builtin = @import("builtin");
const linux = std.os.linux;
const kabi = @import("../abi.zig");

pub const LATENT_DIM: usize = 768;
pub const MOE_INTER: usize = 4096;
pub const BLOCK_SIZE: usize = 32;
pub const BLOCKS_LATENT: usize = LATENT_DIM / BLOCK_SIZE; // 24
pub const BLOCKS_INTER: usize = MOE_INTER / BLOCK_SIZE; // 128
pub const MAX_ACTIVE_EXPERTS: usize = 10;
pub const MAX_S2_JOBS: usize = 20;

const Vec8f = @Vector(8, f32);
const Vec8u = @Vector(8, u32);
const SHIFTS: @Vector(8, u5) = .{ 0, 4, 8, 12, 16, 20, 24, 28 };
const NIBBLE_MASK: Vec8u = @splat(0xF);
const MAG_MASK: Vec8u = @splat(7);
const SIGN_MASK: Vec8u = @splat(8);
const SIGN_SHIFT: @Vector(8, u5) = @splat(28);
const EXP_SHIFT: @Vector(8, u5) = @splat(22);
const E2M1_MAG_LUT: Vec8f = .{ 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0 };

const HAS_HW_FMA: bool = switch (builtin.cpu.arch) {
    .x86_64, .x86 => std.Target.x86.featureSetHas(builtin.cpu.features, .fma),
    .aarch64 => std.Target.aarch64.featureSetHas(builtin.cpu.features, .neon),
    else => false,
};

const HAS_AVX2: bool = switch (builtin.cpu.arch) {
    .x86_64 => std.Target.x86.featureSetHas(builtin.cpu.features, .avx2),
    else => false,
};

inline fn fmaVec(a: Vec8f, b: Vec8f, c: Vec8f) Vec8f {
    return if (HAS_HW_FMA) @mulAdd(Vec8f, a, b, c) else a * b + c;
}

pub inline fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

pub inline fn f32ToBf16(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    const lsb = (bits >> 16) & 1;
    const rounded = bits +% (0x7FFF +% lsb);
    return @truncate(rounded >> 16);
}

/// Bit-exact OCP UE8M0 scale byte -> IEEE-754 float32 power-of-two (`2^(s - 127)`).
pub inline fn ue8m0ToF32(s: u8) f32 {
    const bits: u32 = if (s == 0) 0x0040_0000 else if (s < 255) (@as(u32, s) << 23) else 0;
    return @bitCast(bits);
}

/// Bit-exact branchless AVX2 SIMD decode of 8 packed OCP FP4 E2M1 nibbles -> 8 float32 values.
/// Uses single-instruction `vpermps` LUT on x86_64+AVX2; portable branchless fallback elsewhere.
/// Even element = low nibble (`raw & 0xF`), odd element = high nibble (`raw >> 4`).
pub inline fn e2m1Vec8(w: u32) Vec8f {
    const wv: Vec8u = @splat(w);
    const nibs: Vec8u = (wv >> SHIFTS) & NIBBLE_MASK;
    const mag: Vec8u = nibs & MAG_MASK;
    const sign: Vec8u = (nibs & SIGN_MASK) << SIGN_SHIFT;
    if (comptime HAS_AVX2) {
        const lut_val = E2M1_MAG_LUT;
        const mag_f: Vec8f = asm ("vpermps %[lut], %[idx], %[out]"
            : [out] "=x" (-> Vec8f),
            : [idx] "x" (mag),
              [lut] "x" (lut_val),
        );
        const mag_u: Vec8u = @bitCast(mag_f);
        return @bitCast(mag_u | sign);
    }
    const ge2 = mag >= @as(Vec8u, @splat(2));
    const is1 = mag == @as(Vec8u, @splat(1));
    const hi_bits: Vec8u = (mag +% @as(Vec8u, @splat(0xFC))) << EXP_SHIFT;
    const lo_bits: Vec8u = @select(u32, is1, @as(Vec8u, @splat(0x3F00_0000)), @as(Vec8u, @splat(0)));
    const bits: Vec8u = @select(u32, ge2, hi_bits, lo_bits) | sign;
    return @bitCast(bits);
}

/// Exact Mistral 5 SquaredReLU with tanh clamp scale = 16.0:
/// `y = 16 * tanh(x / 16)` for `x > 0`, `out = y * y`; `0` for `x <= 0`.
pub inline fn squaredReluClamp16(x: f32) f32 {
    if (x <= 0.0) return 0.0;
    const y = 16.0 * std.math.tanh(x * 0.0625);
    return y * y;
}

/// 4-row tiled vectorized OCP-MXFP4 dot product (`B` blocks of 32 elements) against pre-unpacked `x_f32`.
/// Loads each 32-element `x_f32` block ONCE for all 4 rows and defers horizontal reduction to the end of the row!
/// Optional `nz_mask` skips all-zero 32-element blocks (exploits SquaredReLU activation sparsity in W2!).
inline fn dot4RowsMxfp4(
    comptime B: usize,
    x_f32: *const [B * BLOCK_SIZE]f32,
    w_base_ptr: [*]const u32,
    s_base_ptr: [*]const u8,
    nz_mask: ?*const [B]u8,
) [4]f32 {
    const row_w_stride = B * 4;
    const w0 = w_base_ptr;
    const w1 = w_base_ptr + row_w_stride;
    const w2 = w_base_ptr + row_w_stride * 2;
    const w3 = w_base_ptr + row_w_stride * 3;
    const s0 = s_base_ptr;
    const s1 = s_base_ptr + B;
    const s2 = s_base_ptr + B * 2;
    const s3 = s_base_ptr + B * 3;

    var tot0: Vec8f = @splat(0.0);
    var tot1: Vec8f = @splat(0.0);
    var tot2: Vec8f = @splat(0.0);
    var tot3: Vec8f = @splat(0.0);

    for (0..B) |blk| {
        if (nz_mask) |nz| {
            if (nz[blk] == 0) continue;
        }
        const wb = blk * 4;
        const xb = blk * 32;

        const xv0: Vec8f = x_f32[xb + 0 ..][0..8].*;
        const xv1: Vec8f = x_f32[xb + 8 ..][0..8].*;
        const xv2: Vec8f = x_f32[xb + 16 ..][0..8].*;
        const xv3: Vec8f = x_f32[xb + 24 ..][0..8].*;

        // Row 0
        {
            var a = xv0 * e2m1Vec8(w0[wb + 0]);
            var b = xv1 * e2m1Vec8(w0[wb + 1]);
            a = fmaVec(xv2, e2m1Vec8(w0[wb + 2]), a);
            b = fmaVec(xv3, e2m1Vec8(w0[wb + 3]), b);
            tot0 = fmaVec(a + b, @splat(ue8m0ToF32(s0[blk])), tot0);
        }
        // Row 1
        {
            var a = xv0 * e2m1Vec8(w1[wb + 0]);
            var b = xv1 * e2m1Vec8(w1[wb + 1]);
            a = fmaVec(xv2, e2m1Vec8(w1[wb + 2]), a);
            b = fmaVec(xv3, e2m1Vec8(w1[wb + 3]), b);
            tot1 = fmaVec(a + b, @splat(ue8m0ToF32(s1[blk])), tot1);
        }
        // Row 2
        {
            var a = xv0 * e2m1Vec8(w2[wb + 0]);
            var b = xv1 * e2m1Vec8(w2[wb + 1]);
            a = fmaVec(xv2, e2m1Vec8(w2[wb + 2]), a);
            b = fmaVec(xv3, e2m1Vec8(w2[wb + 3]), b);
            tot2 = fmaVec(a + b, @splat(ue8m0ToF32(s2[blk])), tot2);
        }
        // Row 3
        {
            var a = xv0 * e2m1Vec8(w3[wb + 0]);
            var b = xv1 * e2m1Vec8(w3[wb + 1]);
            a = fmaVec(xv2, e2m1Vec8(w3[wb + 2]), a);
            b = fmaVec(xv3, e2m1Vec8(w3[wb + 3]), b);
            tot3 = fmaVec(a + b, @splat(ue8m0ToF32(s3[blk])), tot3);
        }
    }
    return .{
        @reduce(.Add, tot0),
        @reduce(.Add, tot1),
        @reduce(.Add, tot2),
        @reduce(.Add, tot3),
    };
}

/// 4-row dual-token (`S=2`) MXFP4 dot product: reads each weight word ONCE from DDR5
/// and computes both token 0 and token 1 outputs simultaneously (~2x DDR5 savings on shared experts!).
inline fn dot4RowsMxfp4S2(
    comptime B: usize,
    x0_f32: *const [B * BLOCK_SIZE]f32,
    x1_f32: *const [B * BLOCK_SIZE]f32,
    w_base_ptr: [*]const u32,
    s_base_ptr: [*]const u8,
    nz0: ?*const [B]u8,
    nz1: ?*const [B]u8,
) struct { v0: [4]f32, v1: [4]f32 } {
    const row_w_stride = B * 4;
    const w0 = w_base_ptr;
    const w1 = w_base_ptr + row_w_stride;
    const w2 = w_base_ptr + row_w_stride * 2;
    const w3 = w_base_ptr + row_w_stride * 3;
    const s0 = s_base_ptr;
    const s1 = s_base_ptr + B;
    const s2 = s_base_ptr + B * 2;
    const s3 = s_base_ptr + B * 3;

    var a0: Vec8f = @splat(0.0);
    var a1: Vec8f = @splat(0.0);
    var a2: Vec8f = @splat(0.0);
    var a3: Vec8f = @splat(0.0);
    var b0: Vec8f = @splat(0.0);
    var b1: Vec8f = @splat(0.0);
    var b2: Vec8f = @splat(0.0);
    var b3: Vec8f = @splat(0.0);

    for (0..B) |blk| {
        const do0 = if (nz0) |m| (m[blk] != 0) else true;
        const do1 = if (nz1) |m| (m[blk] != 0) else true;
        if (!do0 and !do1) continue;

        const wb = blk * 4;
        const xb = blk * 32;
        const x0_0: Vec8f = if (do0) x0_f32[xb + 0 ..][0..8].* else @splat(0.0);
        const x0_1: Vec8f = if (do0) x0_f32[xb + 8 ..][0..8].* else @splat(0.0);
        const x0_2: Vec8f = if (do0) x0_f32[xb + 16 ..][0..8].* else @splat(0.0);
        const x0_3: Vec8f = if (do0) x0_f32[xb + 24 ..][0..8].* else @splat(0.0);
        const x1_0: Vec8f = if (do1) x1_f32[xb + 0 ..][0..8].* else @splat(0.0);
        const x1_1: Vec8f = if (do1) x1_f32[xb + 8 ..][0..8].* else @splat(0.0);
        const x1_2: Vec8f = if (do1) x1_f32[xb + 16 ..][0..8].* else @splat(0.0);
        const x1_3: Vec8f = if (do1) x1_f32[xb + 24 ..][0..8].* else @splat(0.0);

        inline for (0..4) |ri| {
            const wp = switch (ri) {
                0 => w0,
                1 => w1,
                2 => w2,
                else => w3,
            };
            const sp = switch (ri) {
                0 => s0,
                1 => s1,
                2 => s2,
                else => s3,
            };
            const q0 = e2m1Vec8(wp[wb + 0]);
            const q1 = e2m1Vec8(wp[wb + 1]);
            const q2 = e2m1Vec8(wp[wb + 2]);
            const q3 = e2m1Vec8(wp[wb + 3]);
            const sc: Vec8f = @splat(ue8m0ToF32(sp[blk]));
            if (do0) {
                var p0 = x0_0 * q0;
                var p1 = x0_1 * q1;
                p0 = fmaVec(x0_2, q2, p0);
                p1 = fmaVec(x0_3, q3, p1);
                switch (ri) {
                    0 => a0 = fmaVec(p0 + p1, sc, a0),
                    1 => a1 = fmaVec(p0 + p1, sc, a1),
                    2 => a2 = fmaVec(p0 + p1, sc, a2),
                    else => a3 = fmaVec(p0 + p1, sc, a3),
                }
            }
            if (do1) {
                var p0 = x1_0 * q0;
                var p1 = x1_1 * q1;
                p0 = fmaVec(x1_2, q2, p0);
                p1 = fmaVec(x1_3, q3, p1);
                switch (ri) {
                    0 => b0 = fmaVec(p0 + p1, sc, b0),
                    1 => b1 = fmaVec(p0 + p1, sc, b1),
                    2 => b2 = fmaVec(p0 + p1, sc, b2),
                    else => b3 = fmaVec(p0 + p1, sc, b3),
                }
            }
        }
    }
    return .{
        .v0 = .{ @reduce(.Add, a0), @reduce(.Add, a1), @reduce(.Add, a2), @reduce(.Add, a3) },
        .v1 = .{ @reduce(.Add, b0), @reduce(.Add, b1), @reduce(.Add, b2), @reduce(.Add, b3) },
    };
}

/// Pointer to one contiguous `3,342,336 B` (`3.1875 MiB`) MXFP4 expert block in RAM.
pub const M5ExpertJob = struct {
    block_ptr: [*]const u8,
    weight: f32,
};

/// Deduplicated `S=2` expert job (`mask` bit 0 = token 0, bit 1 = token 1).
pub const M5ExpertJobS2 = struct {
    block_ptr: [*]const u8,
    w0: f32 = 0.0,
    w1: f32 = 0.0,
    mask: u8 = 0, // 1=tok0, 2=tok1, 3=both (1 DDR5 read for 2 tokens!)
};

const PcoreMask = struct {
    cpus: [64]u16 = .{0} ** 64,
    count: usize = 0,
};

/// Zero-libc Linux sysfs reader for hybrid Intel P-cores (`/sys/devices/cpu_core/cpus`).
/// Returns empty mask on homogeneous CPUs or non-Linux platforms (safe no-op).
fn detectPcores() PcoreMask {
    var mask: PcoreMask = .{};
    if (builtin.os.tag != .linux) return mask;
    const fd_rc = linux.open("/sys/devices/cpu_core/cpus", .{ .ACCMODE = .RDONLY }, 0);
    if (linux.errno(fd_rc) != .SUCCESS) return mask;
    const fd: i32 = @intCast(fd_rc);
    defer _ = linux.close(fd);

    var buf: [256]u8 = undefined;
    const n_rc = linux.read(fd, &buf, buf.len);
    if (linux.errno(n_rc) != .SUCCESS or n_rc == 0) return mask;
    const text = std.mem.trim(u8, buf[0..n_rc], " \t\r\n");

    var it = std.mem.splitScalar(u8, text, ',');
    while (it.next()) |part| {
        const p = std.mem.trim(u8, part, " \t");
        if (p.len == 0) continue;
        if (std.mem.indexOfScalar(u8, p, '-')) |dash| {
            const lo = std.fmt.parseInt(u16, p[0..dash], 10) catch continue;
            const hi = std.fmt.parseInt(u16, p[dash + 1 ..], 10) catch continue;
            var c: u16 = lo;
            while (c <= hi and mask.count < mask.cpus.len) : (c += 1) {
                mask.cpus[mask.count] = c;
                mask.count += 1;
            }
        } else {
            const c = std.fmt.parseInt(u16, p, 10) catch continue;
            if (mask.count < mask.cpus.len) {
                mask.cpus[mask.count] = c;
                mask.count += 1;
            }
        }
    }
    return mask;
}

/// Pin calling thread to a specific CPU ID via raw `sched_setaffinity` syscall (zero libc!).
fn pinCurrentThreadToCpu(cpu_id: u16) void {
    if (builtin.os.tag != .linux or cpu_id >= 1024) return;
    var cpu_set: [16]u64 = .{0} ** 16; // 1024-bit cpu_set_t
    cpu_set[cpu_id / 64] = @as(u64, 1) << @intCast(cpu_id % 64);
    _ = linux.syscall3(.sched_setaffinity, 0, @sizeOf(@TypeOf(cpu_set)), @intFromPtr(&cpu_set));
}

const JobState = struct {
    s2_mode: bool = false,
    n_experts: usize = 0,
    jobs: [MAX_ACTIVE_EXPERTS]M5ExpertJob = undefined,
    jobs_s2: [MAX_S2_JOBS]M5ExpertJobS2 = undefined,
    x_f32: [LATENT_DIM]f32 align(64) = [_]f32{0.0} ** LATENT_DIM,
    x1_f32: [LATENT_DIM]f32 align(64) = [_]f32{0.0} ** LATENT_DIM,
    mid_f32: [MAX_S2_JOBS][MOE_INTER]f32 align(64) = undefined,
    mid1_f32: [MAX_S2_JOBS][MOE_INTER]f32 align(64) = undefined,
    mid_nz: [MAX_S2_JOBS][BLOCKS_INTER]u8 align(64) = undefined,
    mid1_nz: [MAX_S2_JOBS][BLOCKS_INTER]u8 align(64) = undefined,
    exp_out: [MAX_S2_JOBS][LATENT_DIM]f32 align(64) = undefined,
    exp1_out: [MAX_S2_JOBS][LATENT_DIM]f32 align(64) = undefined,

    p1_cursor: std.atomic.Value(u32) align(64) = .init(0),
    p1_done: std.atomic.Value(u32) align(64) = .init(0),
    p1_waiter_sleeping: std.atomic.Value(u32) = .init(0),

    p2_cursor: std.atomic.Value(u32) align(64) = .init(0),
    p2_done: std.atomic.Value(u32) align(64) = .init(0),
    p2_waiter_sleeping: std.atomic.Value(u32) = .init(0),

    epoch: std.atomic.Value(u32) align(64) = .init(0),
    epoch_sleeping: std.atomic.Value(u32) = .init(0),

    phase2_epoch: std.atomic.Value(u32) align(64) = .init(0),
    p2_epoch_sleeping: std.atomic.Value(u32) = .init(0),

    shutdown: std.atomic.Value(u32) align(64) = .init(0),
    num_workers: u32 = 0,
};

fn runPhase1Work(st: *JobState) void {
    const CHUNK: u32 = 32; // Exact 1 W2 block (32 W1 rows) -> crisp 1-expert balance across 16 threads!
    const chunks_per_exp: u32 = MOE_INTER / CHUNK; // 128
    const total_chunks: u32 = @as(u32, @intCast(st.n_experts)) * chunks_per_exp;

    while (true) {
        const idx = st.p1_cursor.fetchAdd(1, .monotonic);
        if (idx >= total_chunks) break;
        const e: usize = idx / chunks_per_exp;
        const blk_idx: usize = idx % chunks_per_exp;
        const r0: usize = blk_idx * CHUNK;

        if (!st.s2_mode) {
            const blk = st.jobs[e].block_ptr;
            const w1: [*]const u32 = @ptrCast(@alignCast(blk + kabi.M5_EXP_OFF_W1));
            const w1s: [*]const u8 = blk + kabi.M5_EXP_OFF_W1S;

            var any_nz: bool = false;
            var h: usize = r0;
            while (h < r0 + CHUNK) : (h += 4) {
                const vals = dot4RowsMxfp4(
                    BLOCKS_LATENT,
                    &st.x_f32,
                    w1 + h * (BLOCKS_LATENT * 4),
                    w1s + h * BLOCKS_LATENT,
                    null,
                );
                inline for (0..4) |j| {
                    const act = squaredReluClamp16(vals[j]);
                    const q = bf16ToF32(f32ToBf16(act));
                    st.mid_f32[e][h + j] = q;
                    if (q != 0.0) any_nz = true;
                }
            }
            st.mid_nz[e][blk_idx] = @intFromBool(any_nz);
        } else {
            const job = st.jobs_s2[e];
            const w1: [*]const u32 = @ptrCast(@alignCast(job.block_ptr + kabi.M5_EXP_OFF_W1));
            const w1s: [*]const u8 = job.block_ptr + kabi.M5_EXP_OFF_W1S;
            if (job.mask == 3) {
                var nz0: bool = false;
                var nz1: bool = false;
                var h: usize = r0;
                while (h < r0 + CHUNK) : (h += 4) {
                    const res = dot4RowsMxfp4S2(
                        BLOCKS_LATENT,
                        &st.x_f32,
                        &st.x1_f32,
                        w1 + h * (BLOCKS_LATENT * 4),
                        w1s + h * BLOCKS_LATENT,
                        null,
                        null,
                    );
                    inline for (0..4) |j| {
                        const q0 = bf16ToF32(f32ToBf16(squaredReluClamp16(res.v0[j])));
                        const q1 = bf16ToF32(f32ToBf16(squaredReluClamp16(res.v1[j])));
                        st.mid_f32[e][h + j] = q0;
                        st.mid1_f32[e][h + j] = q1;
                        if (q0 != 0.0) nz0 = true;
                        if (q1 != 0.0) nz1 = true;
                    }
                }
                st.mid_nz[e][blk_idx] = @intFromBool(nz0);
                st.mid1_nz[e][blk_idx] = @intFromBool(nz1);
            } else {
                const is_s1 = (job.mask == 2);
                const xp = if (is_s1) &st.x1_f32 else &st.x_f32;
                const mp = if (is_s1) &st.mid1_f32[e] else &st.mid_f32[e];
                const np = if (is_s1) &st.mid1_nz[e] else &st.mid_nz[e];
                var any_nz: bool = false;
                var h: usize = r0;
                while (h < r0 + CHUNK) : (h += 4) {
                    const vals = dot4RowsMxfp4(
                        BLOCKS_LATENT,
                        xp,
                        w1 + h * (BLOCKS_LATENT * 4),
                        w1s + h * BLOCKS_LATENT,
                        null,
                    );
                    inline for (0..4) |j| {
                        const q = bf16ToF32(f32ToBf16(squaredReluClamp16(vals[j])));
                        mp[h + j] = q;
                        if (q != 0.0) any_nz = true;
                    }
                }
                np[blk_idx] = @intFromBool(any_nz);
            }
        }
    }
}

fn runPhase2Work(st: *JobState) void {
    const CHUNK: u32 = 8; // 8 W2 rows per steal unit (2× 4-row tiles -> 96 chunks/expert for 16 threads!)
    const chunks_per_exp: u32 = LATENT_DIM / CHUNK; // 96
    const total_chunks: u32 = @as(u32, @intCast(st.n_experts)) * chunks_per_exp;

    while (true) {
        const idx = st.p2_cursor.fetchAdd(1, .monotonic);
        if (idx >= total_chunks) break;
        const e: usize = idx / chunks_per_exp;
        const m0: usize = (idx % chunks_per_exp) * CHUNK;

        if (!st.s2_mode) {
            const blk = st.jobs[e].block_ptr;
            const w2: [*]const u32 = @ptrCast(@alignCast(blk + kabi.M5_EXP_OFF_W2));
            const w2s: [*]const u8 = blk + kabi.M5_EXP_OFF_W2S;

            var m: usize = m0;
            while (m < m0 + CHUNK) : (m += 4) {
                const vals = dot4RowsMxfp4(
                    BLOCKS_INTER,
                    &st.mid_f32[e],
                    w2 + m * (BLOCKS_INTER * 4),
                    w2s + m * BLOCKS_INTER,
                    &st.mid_nz[e],
                );
                inline for (0..4) |j| {
                    st.exp_out[e][m + j] = vals[j];
                }
            }
        } else {
            const job = st.jobs_s2[e];
            const w2: [*]const u32 = @ptrCast(@alignCast(job.block_ptr + kabi.M5_EXP_OFF_W2));
            const w2s: [*]const u8 = job.block_ptr + kabi.M5_EXP_OFF_W2S;
            if (job.mask == 3) {
                var m: usize = m0;
                while (m < m0 + CHUNK) : (m += 4) {
                    const res = dot4RowsMxfp4S2(
                        BLOCKS_INTER,
                        &st.mid_f32[e],
                        &st.mid1_f32[e],
                        w2 + m * (BLOCKS_INTER * 4),
                        w2s + m * BLOCKS_INTER,
                        &st.mid_nz[e],
                        &st.mid1_nz[e],
                    );
                    inline for (0..4) |j| {
                        st.exp_out[e][m + j] = res.v0[j];
                        st.exp1_out[e][m + j] = res.v1[j];
                    }
                }
            } else {
                const is_s1 = (job.mask == 2);
                const mp = if (is_s1) &st.mid1_f32[e] else &st.mid_f32[e];
                const np = if (is_s1) &st.mid1_nz[e] else &st.mid_nz[e];
                const op = if (is_s1) &st.exp1_out[e] else &st.exp_out[e];
                var m: usize = m0;
                while (m < m0 + CHUNK) : (m += 4) {
                    const vals = dot4RowsMxfp4(
                        BLOCKS_INTER,
                        mp,
                        w2 + m * (BLOCKS_INTER * 4),
                        w2s + m * BLOCKS_INTER,
                        np,
                    );
                    inline for (0..4) |j| {
                        op[m + j] = vals[j];
                    }
                }
            }
        }
    }
}

const FUTEX_WAIT_PRIVATE: usize = 128;
const FUTEX_WAKE_PRIVATE: usize = 129;

inline fn futexWait(addr: *const std.atomic.Value(u32), expected: u32) void {
    _ = linux.syscall4(.futex, @intFromPtr(&addr.raw), FUTEX_WAIT_PRIVATE, expected, 0);
}

inline fn futexWake(addr: *const std.atomic.Value(u32), count: u32) void {
    _ = linux.syscall3(.futex, @intFromPtr(&addr.raw), FUTEX_WAKE_PRIVATE, count);
}

const WorkerArg = struct {
    st: *JobState,
    pin_cpu: ?u16,
};

// Adaptive spin counts:
// - Between layers (~150-300 us gap during active decode): spin ~1.2 ms (~60k pause hints)
//   so ALL 28 layers/token execute with ZERO kernel futex sleep/wake overhead!
// - Idle server (>1.2 ms after last layer): cleanly sleeps in futexWait -> 0% idle CPU!
const INTER_LAYER_SPINS: u32 = 60_000;
const BARRIER_SPINS: u32 = 30_000;

fn workerMain(arg: WorkerArg) void {
    if (arg.pin_cpu) |cpu| pinCurrentThreadToCpu(cpu);
    const st = arg.st;
    var last_epoch: u32 = 0;

    while (true) {
        // Wait for next epoch with adaptive hot spin before sleeping in futexWait
        var spins: u32 = 0;
        while (true) {
            const cur = st.epoch.load(.acquire);
            if (cur != last_epoch) {
                last_epoch = cur;
                break;
            }
            if (st.shutdown.load(.acquire) != 0) return;
            if (spins < INTER_LAYER_SPINS) {
                spins += 1;
                std.atomic.spinLoopHint();
            } else {
                _ = st.epoch_sleeping.fetchAdd(1, .seq_cst);
                const cur2 = st.epoch.load(.seq_cst);
                if (cur2 == last_epoch and st.shutdown.load(.acquire) == 0) {
                    futexWait(&st.epoch, cur2);
                }
                _ = st.epoch_sleeping.fetchSub(1, .seq_cst);
                spins = 0;
            }
        }
        if (st.shutdown.load(.acquire) != 0) return;

        runPhase1Work(st);
        const d1 = st.p1_done.fetchAdd(1, .seq_cst) + 1;
        if (d1 == st.num_workers and st.p1_waiter_sleeping.load(.seq_cst) != 0) {
            futexWake(&st.p1_done, 1);
        }

        // Wait for Phase 2 release
        var p2_spins: u32 = 0;
        while (st.phase2_epoch.load(.acquire) != last_epoch) {
            if (st.shutdown.load(.acquire) != 0) return;
            if (p2_spins < BARRIER_SPINS) {
                p2_spins += 1;
                std.atomic.spinLoopHint();
            } else {
                _ = st.p2_epoch_sleeping.fetchAdd(1, .seq_cst);
                const cur_p2 = st.phase2_epoch.load(.seq_cst);
                if (cur_p2 != last_epoch and st.shutdown.load(.acquire) == 0) {
                    futexWait(&st.phase2_epoch, cur_p2);
                }
                _ = st.p2_epoch_sleeping.fetchSub(1, .seq_cst);
                p2_spins = 0;
            }
        }

        runPhase2Work(st);
        const d2 = st.p2_done.fetchAdd(1, .seq_cst) + 1;
        if (d2 == st.num_workers and st.p2_waiter_sleeping.load(.seq_cst) != 0) {
            futexWake(&st.p2_done, 1);
        }
    }
}

pub const CpuMxfp4MoePool = struct {
    allocator: std.mem.Allocator,
    state: *JobState,
    threads: []std.Thread,
    num_threads: usize,

    pub fn init(allocator: std.mem.Allocator, requested_threads: usize) !CpuMxfp4MoePool {
        const cpu_cnt = std.Thread.getCpuCount() catch 4;
        const pcores = detectPcores();
        // On hybrid P+E desktop CPUs (e.g. 16 P-threads + 16 E-cores), auto-select P-core threads
        // and pin workers strictly to P-cores so E-core stragglers never stall per-layer barriers!
        const auto_threads = if (pcores.count >= 4)
            @min(pcores.count, 16)
        else
            @min(@max(cpu_cnt / 2, 4), 16);
        const n_total: usize = @max(1, @min(32, if (requested_threads == 0) auto_threads else requested_threads));
        const n_workers: usize = n_total - 1;

        const st = try allocator.create(JobState);
        errdefer allocator.destroy(st);
        st.* = .{ .num_workers = @intCast(n_workers) };

        const threads = try allocator.alloc(std.Thread, n_workers);
        errdefer allocator.free(threads);

        var spawned: usize = 0;
        errdefer {
            st.shutdown.store(1, .release);
            _ = st.epoch.fetchAdd(1, .acq_rel);
            futexWake(&st.epoch, @intCast(std.math.maxInt(i32)));
            _ = st.phase2_epoch.fetchAdd(1, .acq_rel);
            futexWake(&st.phase2_epoch, @intCast(std.math.maxInt(i32)));
            for (0..spawned) |i| threads[i].join();
        }
        for (0..n_workers) |i| {
            // Pin workers to P-cores 1..pcores.count-1 (leaving P-core 0 for the main thread) when hybrid detected
            const pin_cpu: ?u16 = if (pcores.count > 1 and n_total <= pcores.count)
                pcores.cpus[(i + 1) % pcores.count]
            else
                null;
            threads[i] = try std.Thread.spawn(.{}, workerMain, .{WorkerArg{ .st = st, .pin_cpu = pin_cpu }});
            spawned += 1;
        }

        return .{
            .allocator = allocator,
            .state = st,
            .threads = threads,
            .num_threads = n_total,
        };
    }

    pub fn deinit(self: *CpuMxfp4MoePool) void {
        self.state.shutdown.store(1, .release);
        _ = self.state.epoch.fetchAdd(1, .acq_rel);
        futexWake(&self.state.epoch, @intCast(std.math.maxInt(i32)));
        _ = self.state.phase2_epoch.fetchAdd(1, .acq_rel);
        futexWake(&self.state.phase2_epoch, @intCast(std.math.maxInt(i32)));
        for (self.threads) |t| t.join();
        self.scrubSensitiveState();
        self.allocator.free(self.threads);
        self.allocator.destroy(self.state);
    }

    pub fn scrubSensitiveState(self: *CpuMxfp4MoePool) void {
        const st = self.state;
        std.crypto.secureZero(u8, std.mem.sliceAsBytes(&st.x_f32));
        std.crypto.secureZero(u8, std.mem.sliceAsBytes(&st.x1_f32));
        std.crypto.secureZero(u8, std.mem.sliceAsBytes(&st.mid_f32));
        std.crypto.secureZero(u8, std.mem.sliceAsBytes(&st.mid1_f32));
        std.crypto.secureZero(u8, std.mem.sliceAsBytes(&st.mid_nz));
        std.crypto.secureZero(u8, std.mem.sliceAsBytes(&st.mid1_nz));
        std.crypto.secureZero(u8, std.mem.sliceAsBytes(&st.exp_out));
        std.crypto.secureZero(u8, std.mem.sliceAsBytes(&st.exp1_out));
        std.crypto.secureZero(u8, std.mem.sliceAsBytes(&st.jobs));
        std.crypto.secureZero(u8, std.mem.sliceAsBytes(&st.jobs_s2));
        st.n_experts = 0;
        st.s2_mode = false;
    }

    fn dispatchPhases(st: *JobState) void {
        st.p1_cursor.store(0, .monotonic);
        st.p1_done.store(0, .monotonic);
        st.p2_cursor.store(0, .monotonic);
        st.p2_done.store(0, .monotonic);

        const next_epoch = st.epoch.load(.monotonic) +% 1;
        if (st.num_workers > 0) {
            st.epoch.store(next_epoch, .seq_cst);
            if (st.epoch_sleeping.load(.seq_cst) != 0) {
                futexWake(&st.epoch, st.num_workers);
            }
        }

        runPhase1Work(st);
        if (st.num_workers > 0) {
            var spins: u32 = 0;
            while (st.p1_done.load(.acquire) < st.num_workers) {
                if (spins < BARRIER_SPINS) {
                    spins += 1;
                    std.atomic.spinLoopHint();
                } else {
                    st.p1_waiter_sleeping.store(1, .seq_cst);
                    const cur = st.p1_done.load(.seq_cst);
                    if (cur < st.num_workers) futexWait(&st.p1_done, cur);
                    st.p1_waiter_sleeping.store(0, .seq_cst);
                    spins = 0;
                }
            }
            st.phase2_epoch.store(next_epoch, .seq_cst);
            if (st.p2_epoch_sleeping.load(.seq_cst) != 0) {
                futexWake(&st.phase2_epoch, st.num_workers);
            }
        }

        runPhase2Work(st);
        if (st.num_workers > 0) {
            var spins: u32 = 0;
            while (st.p2_done.load(.acquire) < st.num_workers) {
                if (spins < BARRIER_SPINS) {
                    spins += 1;
                    std.atomic.spinLoopHint();
                } else {
                    st.p2_waiter_sleeping.store(1, .seq_cst);
                    const cur = st.p2_done.load(.seq_cst);
                    if (cur < st.num_workers) futexWait(&st.p2_done, cur);
                    st.p2_waiter_sleeping.store(0, .seq_cst);
                    spins = 0;
                }
            }
        }
    }

    /// Execute `jobs[0..jobs.len]` (1..10 cold experts) for one token's BF16 latent input `x_bf16[768]`,
    /// writing the weighted FP32 sum into `out_f32[768]`.
    pub fn executeBatch(
        self: *CpuMxfp4MoePool,
        x_bf16: *const [LATENT_DIM]u16,
        jobs: []const M5ExpertJob,
        out_f32: *[LATENT_DIM]f32,
    ) void {
        if (jobs.len == 0) {
            @memset(out_f32, 0.0);
            return;
        }
        const st = self.state;
        const n = @min(jobs.len, MAX_ACTIVE_EXPERTS);
        st.s2_mode = false;
        st.n_experts = n;
        for (0..n) |i| st.jobs[i] = jobs[i];
        for (0..LATENT_DIM) |i| st.x_f32[i] = bf16ToF32(x_bf16[i]);

        dispatchPhases(st);

        const w0: Vec8f = @splat(st.jobs[0].weight);
        var m: usize = 0;
        while (m < LATENT_DIM) : (m += 8) {
            var acc: Vec8f = @as(Vec8f, st.exp_out[0][m..][0..8].*) * w0;
            for (1..n) |e| {
                const we: Vec8f = @splat(st.jobs[e].weight);
                acc = fmaVec(st.exp_out[e][m..][0..8].*, we, acc);
            }
            out_f32[m..][0..8].* = acc;
        }
    }

    /// Execute deduplicated `S=2` cold experts (`jobs[0..jobs.len]`) for two tokens simultaneously!
    /// Shared experts (`mask == 3`) read DDR5 ONCE for both tokens!
    pub fn executeBatchS2(
        self: *CpuMxfp4MoePool,
        x0_bf16: *const [LATENT_DIM]u16,
        x1_bf16: *const [LATENT_DIM]u16,
        jobs: []const M5ExpertJobS2,
        out0_f32: *[LATENT_DIM]f32,
        out1_f32: *[LATENT_DIM]f32,
    ) void {
        if (jobs.len == 0) {
            @memset(out0_f32, 0.0);
            @memset(out1_f32, 0.0);
            return;
        }
        const st = self.state;
        const n = @min(jobs.len, MAX_S2_JOBS);
        st.s2_mode = true;
        st.n_experts = n;
        for (0..n) |i| st.jobs_s2[i] = jobs[i];
        for (0..LATENT_DIM) |i| {
            st.x_f32[i] = bf16ToF32(x0_bf16[i]);
            st.x1_f32[i] = bf16ToF32(x1_bf16[i]);
        }

        dispatchPhases(st);

        var m: usize = 0;
        while (m < LATENT_DIM) : (m += 8) {
            var acc0: Vec8f = @splat(0.0);
            var acc1: Vec8f = @splat(0.0);
            for (0..n) |e| {
                const mk = st.jobs_s2[e].mask;
                if ((mk & 1) != 0) {
                    acc0 = fmaVec(st.exp_out[e][m..][0..8].*, @splat(st.jobs_s2[e].w0), acc0);
                }
                if ((mk & 2) != 0) {
                    acc1 = fmaVec(st.exp1_out[e][m..][0..8].*, @splat(st.jobs_s2[e].w1), acc1);
                }
            }
            out0_f32[m..][0..8].* = acc0;
            out1_f32[m..][0..8].* = acc1;
        }
    }
};

test "OCP FP4 E2M1 + UE8M0 + SquaredReLU(clamp=16) bit-exactness" {
    const expected = [16]f32{
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    };
    const w_lo: u32 = 0x76543210;
    const w_hi: u32 = 0xFEDCBA98;
    const v_lo: [8]f32 = e2m1Vec8(w_lo);
    const v_hi: [8]f32 = e2m1Vec8(w_hi);
    for (0..8) |i| {
        try std.testing.expectEqual(@as(u32, @bitCast(expected[i])), @as(u32, @bitCast(v_lo[i])));
        try std.testing.expectEqual(@as(u32, @bitCast(expected[8 + i])), @as(u32, @bitCast(v_hi[i])));
    }
    try std.testing.expectEqual(@as(f32, 1.0), ue8m0ToF32(127));
    try std.testing.expectEqual(@as(f32, 2.0), ue8m0ToF32(128));
    try std.testing.expectEqual(@as(f32, 0.5), ue8m0ToF32(126));
    try std.testing.expectEqual(@as(f32, 0.0), squaredReluClamp16(-3.5));
    try std.testing.expectApproxEqRel(@as(f32, 15.356198), squaredReluClamp16(4.0), 1e-5);
}

test "CpuMxfp4MoePool exact parity against scalar reference" {
    const alloc = std.testing.allocator;
    const blk = try alloc.alignedAlloc(u8, .fromByteUnits(64), @intCast(kabi.M5_EXP_TOTAL_BYTES));
    defer alloc.free(blk);

    // Deterministic synthetic MXFP4 expert
    var prng = std.Random.DefaultPrng.init(0x55AA1234);
    const rng = prng.random();
    const w1_slice = blk[kabi.M5_EXP_OFF_W1..kabi.M5_EXP_OFF_W1S];
    const w1s_slice = blk[kabi.M5_EXP_OFF_W1S..kabi.M5_EXP_OFF_W2];
    const w2_slice = blk[kabi.M5_EXP_OFF_W2..kabi.M5_EXP_OFF_W2S];
    const w2s_slice = blk[kabi.M5_EXP_OFF_W2S..kabi.M5_EXP_TOTAL_BYTES];
    rng.bytes(w1_slice);
    rng.bytes(w2_slice);
    for (w1s_slice) |*s| s.* = 123 + rng.uintLessThan(u8, 6);
    for (w2s_slice) |*s| s.* = 122 + rng.uintLessThan(u8, 6);

    var x_bf16: [LATENT_DIM]u16 = undefined;
    for (0..LATENT_DIM) |i| {
        const v: f32 = (@as(f32, @floatFromInt(i % 17)) - 8.0) * 0.05;
        x_bf16[i] = f32ToBf16(v);
    }

    const weight: f32 = 0.73;
    var pool = try CpuMxfp4MoePool.init(alloc, 4);
    defer pool.deinit();

    var out_pool: [LATENT_DIM]f32 = undefined;
    pool.executeBatch(&x_bf16, &.{.{ .block_ptr = blk.ptr, .weight = weight }}, &out_pool);

    // Scalar reference
    const lut = [16]f32{ 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0 };
    const mid = try alloc.alloc(f32, MOE_INTER);
    defer alloc.free(mid);
    for (0..MOE_INTER) |h| {
        var acc: f32 = 0.0;
        for (0..BLOCKS_LATENT) |b| {
            var dot: f32 = 0.0;
            const sc = ue8m0ToF32(w1s_slice[h * BLOCKS_LATENT + b]);
            for (0..16) |byte_i| {
                const raw = w1_slice[h * (LATENT_DIM / 2) + b * 16 + byte_i];
                dot += bf16ToF32(x_bf16[b * 32 + byte_i * 2 + 0]) * lut[raw & 0xF];
                dot += bf16ToF32(x_bf16[b * 32 + byte_i * 2 + 1]) * lut[raw >> 4];
            }
            acc += dot * sc;
        }
        mid[h] = bf16ToF32(f32ToBf16(squaredReluClamp16(acc)));
    }
    var max_err: f32 = 0.0;
    for (0..LATENT_DIM) |m| {
        var acc: f32 = 0.0;
        for (0..BLOCKS_INTER) |b| {
            var dot: f32 = 0.0;
            const sc = ue8m0ToF32(w2s_slice[m * BLOCKS_INTER + b]);
            for (0..16) |byte_i| {
                const raw = w2_slice[m * (MOE_INTER / 2) + b * 16 + byte_i];
                dot += mid[b * 32 + byte_i * 2 + 0] * lut[raw & 0xF];
                dot += mid[b * 32 + byte_i * 2 + 1] * lut[raw >> 4];
            }
            acc += dot * sc;
        }
        const ref = acc * weight;
        const denom = @max(@abs(ref), 1.0);
        const rel = @abs(out_pool[m] - ref) / denom;
        if (rel > max_err) max_err = rel;
    }
    try std.testing.expect(max_err < 1e-4);

    // Also verify deduplicated S=2 executeBatchS2 matches two independent S=1 calls
    var x1_bf16: [LATENT_DIM]u16 = undefined;
    for (0..LATENT_DIM) |i| {
        const v: f32 = (@as(f32, @floatFromInt((i * 5 + 3) % 19)) - 9.0) * 0.04;
        x1_bf16[i] = f32ToBf16(v);
    }
    var ref_s1: [LATENT_DIM]f32 = undefined;
    pool.executeBatch(&x1_bf16, &.{.{ .block_ptr = blk.ptr, .weight = 0.41 }}, &ref_s1);

    var s2_o0: [LATENT_DIM]f32 = undefined;
    var s2_o1: [LATENT_DIM]f32 = undefined;
    pool.executeBatchS2(&x_bf16, &x1_bf16, &.{.{ .block_ptr = blk.ptr, .w0 = weight, .w1 = 0.41, .mask = 3 }}, &s2_o0, &s2_o1);
    for (0..LATENT_DIM) |m| {
        try std.testing.expectApproxEqAbs(out_pool[m], s2_o0[m], 1e-4);
        try std.testing.expectApproxEqAbs(ref_s1[m], s2_o1[m], 1e-4);
    }
}
