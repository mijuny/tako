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

const Vec8f = @Vector(8, f32);
const Vec8u = @Vector(8, u32);
const SHIFTS: @Vector(8, u5) = .{ 0, 4, 8, 12, 16, 20, 24, 28 };
const NIBBLE_MASK: Vec8u = @splat(0xF);
const MAG_MASK: Vec8u = @splat(7);
const SIGN_MASK: Vec8u = @splat(8);
const SIGN_SHIFT: @Vector(8, u5) = @splat(28);
const EXP_SHIFT: @Vector(8, u5) = @splat(22);

const HAS_HW_FMA: bool = switch (builtin.cpu.arch) {
    .x86_64, .x86 => std.Target.x86.featureSetHas(builtin.cpu.features, .fma),
    .aarch64 => std.Target.aarch64.featureSetHas(builtin.cpu.features, .neon),
    else => false,
};

inline fn fmaVec(a: Vec8f, b: Vec8f, c: Vec8f) Vec8f {
    return if (HAS_HW_FMA) @mulAdd(Vec8f, a, b, c) else a * b + c;
}

inline fn fmaScalar(a: f32, b: f32, c: f32) f32 {
    return if (HAS_HW_FMA) @mulAdd(f32, a, b, c) else a * b + c;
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
/// Even element = low nibble (`raw & 0xF`), odd element = high nibble (`raw >> 4`).
pub inline fn e2m1Vec8(w: u32) Vec8f {
    const wv: Vec8u = @splat(w);
    const nibs: Vec8u = (wv >> SHIFTS) & NIBBLE_MASK;
    const mag: Vec8u = nibs & MAG_MASK;
    const sign: Vec8u = (nibs & SIGN_MASK) << SIGN_SHIFT;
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

/// Vectorized OCP-MXFP4 dot product of one row (`B` blocks of 32 elements) against pre-unpacked `x_f32`.
inline fn dotRowMxfp4(
    comptime B: usize,
    x_f32: *const [B * BLOCK_SIZE]f32,
    w_row: [*]const u32,
    s_row: [*]const u8,
) f32 {
    var total: f32 = 0.0;
    for (0..B) |blk| {
        const w_base = blk * 4;
        const x_base = blk * 32;
        var acc0: Vec8f = @splat(0.0);
        var acc1: Vec8f = @splat(0.0);

        const q0 = e2m1Vec8(w_row[w_base + 0]);
        const q1 = e2m1Vec8(w_row[w_base + 1]);
        const q2 = e2m1Vec8(w_row[w_base + 2]);
        const q3 = e2m1Vec8(w_row[w_base + 3]);

        const xv0: Vec8f = x_f32[x_base + 0 ..][0..8].*;
        const xv1: Vec8f = x_f32[x_base + 8 ..][0..8].*;
        const xv2: Vec8f = x_f32[x_base + 16 ..][0..8].*;
        const xv3: Vec8f = x_f32[x_base + 24 ..][0..8].*;

        acc0 = fmaVec(xv0, q0, acc0);
        acc1 = fmaVec(xv1, q1, acc1);
        acc0 = fmaVec(xv2, q2, acc0);
        acc1 = fmaVec(xv3, q3, acc1);

        const dot = @reduce(.Add, acc0 + acc1);
        total = fmaScalar(dot, ue8m0ToF32(s_row[blk]), total);
    }
    return total;
}

/// Pointer to one contiguous `3,342,336 B` (`3.1875 MiB`) MXFP4 expert block in RAM.
pub const M5ExpertJob = struct {
    block_ptr: [*]const u8,
    weight: f32,
};

const JobState = struct {
    n_experts: usize = 0,
    jobs: [MAX_ACTIVE_EXPERTS]M5ExpertJob = undefined,
    x_f32: [LATENT_DIM]f32 align(64) = [_]f32{0.0} ** LATENT_DIM,
    mid_f32: [MAX_ACTIVE_EXPERTS][MOE_INTER]f32 align(64) = undefined,
    exp_out: [MAX_ACTIVE_EXPERTS][LATENT_DIM]f32 align(64) = undefined,

    p1_cursor: std.atomic.Value(u32) = .init(0),
    p1_done: std.atomic.Value(u32) = .init(0),
    p2_cursor: std.atomic.Value(u32) = .init(0),
    p2_done: std.atomic.Value(u32) = .init(0),

    epoch: std.atomic.Value(u32) = .init(0),
    phase2_epoch: std.atomic.Value(u32) = .init(0),
    shutdown: std.atomic.Value(u32) = .init(0),
    num_workers: u32 = 0,
};

fn runPhase1Work(st: *JobState) void {
    const CHUNK: u32 = 64; // 64 W1 rows per steal unit (~26 KiB weight read)
    const chunks_per_exp: u32 = MOE_INTER / CHUNK; // 64
    const total_chunks: u32 = @as(u32, @intCast(st.n_experts)) * chunks_per_exp;

    while (true) {
        const idx = st.p1_cursor.fetchAdd(1, .monotonic);
        if (idx >= total_chunks) break;
        const e: usize = idx / chunks_per_exp;
        const r0: usize = (idx % chunks_per_exp) * CHUNK;
        const blk = st.jobs[e].block_ptr;

        const w1: [*]const u32 = @ptrCast(@alignCast(blk + kabi.M5_EXP_OFF_W1));
        const w1s: [*]const u8 = blk + kabi.M5_EXP_OFF_W1S;

        for (r0 .. r0 + CHUNK) |h| {
            const v = dotRowMxfp4(BLOCKS_LATENT, &st.x_f32, w1 + h * (BLOCKS_LATENT * 4), w1s + h * BLOCKS_LATENT);
            // Match GPU BF16 intermediate precision bit-for-bit!
            st.mid_f32[e][h] = bf16ToF32(f32ToBf16(squaredReluClamp16(v)));
        }
    }
}

fn runPhase2Work(st: *JobState) void {
    const CHUNK: u32 = 16; // 16 W2 rows per steal unit (~34 KiB weight read)
    const chunks_per_exp: u32 = LATENT_DIM / CHUNK; // 48
    const total_chunks: u32 = @as(u32, @intCast(st.n_experts)) * chunks_per_exp;

    while (true) {
        const idx = st.p2_cursor.fetchAdd(1, .monotonic);
        if (idx >= total_chunks) break;
        const e: usize = idx / chunks_per_exp;
        const m0: usize = (idx % chunks_per_exp) * CHUNK;
        const blk = st.jobs[e].block_ptr;

        const w2: [*]const u32 = @ptrCast(@alignCast(blk + kabi.M5_EXP_OFF_W2));
        const w2s: [*]const u8 = blk + kabi.M5_EXP_OFF_W2S;

        for (m0 .. m0 + CHUNK) |m| {
            st.exp_out[e][m] = dotRowMxfp4(BLOCKS_INTER, &st.mid_f32[e], w2 + m * (BLOCKS_INTER * 4), w2s + m * BLOCKS_INTER);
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

fn workerMain(st: *JobState) void {
    var last_epoch: u32 = 0;
    while (true) {
        while (true) {
            const cur = st.epoch.load(.acquire);
            if (cur != last_epoch) {
                last_epoch = cur;
                break;
            }
            if (st.shutdown.load(.acquire) != 0) return;
            futexWait(&st.epoch, cur);
        }
        if (st.shutdown.load(.acquire) != 0) return;

        runPhase1Work(st);
        const d1 = st.p1_done.fetchAdd(1, .acq_rel) + 1;
        if (d1 == st.num_workers) futexWake(&st.p1_done, 1);

        var spins: u32 = 0;
        while (st.phase2_epoch.load(.acquire) != last_epoch) {
            if (st.shutdown.load(.acquire) != 0) return;
            if (spins < 128) {
                spins += 1;
                std.atomic.spinLoopHint();
            } else {
                const cur_p2 = st.phase2_epoch.load(.acquire);
                if (cur_p2 == last_epoch) break;
                futexWait(&st.phase2_epoch, cur_p2);
            }
        }

        runPhase2Work(st);
        const d2 = st.p2_done.fetchAdd(1, .acq_rel) + 1;
        if (d2 == st.num_workers) futexWake(&st.p2_done, 1);
    }
}

pub const CpuMxfp4MoePool = struct {
    allocator: std.mem.Allocator,
    state: *JobState,
    threads: []std.Thread,
    num_threads: usize,

    pub fn init(allocator: std.mem.Allocator, requested_threads: usize) !CpuMxfp4MoePool {
        const cpu_cnt = std.Thread.getCpuCount() catch 4;
        // On hybrid P+E desktop CPUs (e.g. 32 logical CPUs), cap auto threads at 16 so we
        // saturate DDR5 bandwidth without E-core straggler latency at per-layer barriers.
        const auto_threads = @min(@max(cpu_cnt / 2, 4), 16);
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
            threads[i] = try std.Thread.spawn(.{}, workerMain, .{st});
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
        std.crypto.secureZero(u8, std.mem.sliceAsBytes(&st.mid_f32));
        std.crypto.secureZero(u8, std.mem.sliceAsBytes(&st.exp_out));
        std.crypto.secureZero(u8, std.mem.sliceAsBytes(&st.jobs));
        st.n_experts = 0;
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
        st.n_experts = n;
        for (0..n) |i| st.jobs[i] = jobs[i];

        for (0..LATENT_DIM) |i| st.x_f32[i] = bf16ToF32(x_bf16[i]);

        st.p1_cursor.store(0, .monotonic);
        st.p1_done.store(0, .monotonic);
        st.p2_cursor.store(0, .monotonic);
        st.p2_done.store(0, .monotonic);

        const next_epoch = st.epoch.load(.monotonic) +% 1;
        if (st.num_workers > 0) {
            st.epoch.store(next_epoch, .release);
            futexWake(&st.epoch, st.num_workers);
        }

        // Main thread participates in Phase 1
        runPhase1Work(st);
        if (st.num_workers > 0) {
            var spins: u32 = 0;
            while (st.p1_done.load(.acquire) < st.num_workers) {
                if (spins < 128) {
                    spins += 1;
                    std.atomic.spinLoopHint();
                } else {
                    const cur = st.p1_done.load(.acquire);
                    if (cur >= st.num_workers) break;
                    futexWait(&st.p1_done, cur);
                }
            }
            st.phase2_epoch.store(next_epoch, .release);
            futexWake(&st.phase2_epoch, st.num_workers);
        }

        // Main thread participates in Phase 2
        runPhase2Work(st);
        if (st.num_workers > 0) {
            var spins: u32 = 0;
            while (st.p2_done.load(.acquire) < st.num_workers) {
                if (spins < 128) {
                    spins += 1;
                    std.atomic.spinLoopHint();
                } else {
                    const cur = st.p2_done.load(.acquire);
                    if (cur >= st.num_workers) break;
                    futexWait(&st.p2_done, cur);
                }
            }
        }

        // Weighted accumulation across all executed cold experts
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
};

test "OCP FP4 E2M1 + UE8M0 + SquaredReLU(clamp=16) bit-exactness" {
    const expected = [16]f32{
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    };
    const w_lo: u32 = 0x76543210;
    const w_hi: u32 = 0xFEDCBA98;
    const v_lo = e2m1Vec8(w_lo);
    const v_hi = e2m1Vec8(w_hi);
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
}
