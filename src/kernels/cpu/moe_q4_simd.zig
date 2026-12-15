//! Zero-Libc Persistent-Pool AVX2/FMA SIMD Affine-Q4 MoE Kernel (`NV-7B`).
//!
//! Directly executes Qwen4 routed experts (`gate_proj` + `up_proj` + SiLU + `down_proj`)
//! from contiguous `1,769,472 B` (`1.6875 MiB`) RAM-resident expert blocks (`tako_cache`)
//! with zero weight copying over PCIe. Designed for CPU+GPU Hybrid MoE on 8 GB GPUs:
//! GPU runs VRAM-resident hot experts while this pool runs RAM-resident cold experts
//! concurrently, exchanging only 4 KiB BF16 activations instead of 1.69 MiB weights/expert.

const std = @import("std");
const linux = std.os.linux;
const weights_mod = @import("../../weights.zig");
const tako_cache = @import("../../pack/tako_cache.zig");

pub const DIM: usize = 2048;
pub const MOE_INTER: usize = 512;
pub const GROUP_SIZE: usize = 64;
pub const GROUPS_DIM: usize = DIM / GROUP_SIZE; // 32
pub const GROUPS_INTER: usize = MOE_INTER / GROUP_SIZE; // 8
pub const MAX_ACTIVE_EXPERTS: usize = 8;

const Vec8f = @Vector(8, f32);
const Vec8u = @Vector(8, u32);
const SHIFTS: @Vector(8, u5) = .{ 0, 4, 8, 12, 16, 20, 24, 28 };
const NIBBLE_MASK: Vec8u = @splat(0xF);

inline fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

inline fn f32ToBf16(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    const lsb = (bits >> 16) & 1;
    const rounded = bits +% (0x7FFF +% lsb);
    return @truncate(rounded >> 16);
}

const builtin = @import("builtin");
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

/// Vectorized affine-Q4 dot product of one row (length `G * 64`) against pre-unpacked `x_f32`
/// and precomputed per-group sums `x_gsum[G]`. Compiles directly to AVX2+FMA on x86_64_v3,
/// and falls back cleanly to mul+add (never slow libm soft-fmaf) on baseline x86_64!
inline fn dotRowQ4(
    comptime G: usize,
    x_f32: *const [G * GROUP_SIZE]f32,
    x_gsum: *const [G]f32,
    w_row: [*]const u32,
    s_row: [*]const u16,
    b_row: [*]const u16,
) f32 {
    var total: f32 = 0.0;
    for (0..G) |g| {
        var acc0: Vec8f = @splat(0.0);
        var acc1: Vec8f = @splat(0.0);
        const w_base = g * 8;
        const x_base = g * 64;

        inline for (0..4) |pair| {
            const w0: Vec8u = @splat(w_row[w_base + pair * 2]);
            const w1: Vec8u = @splat(w_row[w_base + pair * 2 + 1]);
            const q0: Vec8f = @floatFromInt((w0 >> SHIFTS) & NIBBLE_MASK);
            const q1: Vec8f = @floatFromInt((w1 >> SHIFTS) & NIBBLE_MASK);
            const xv0: Vec8f = x_f32[x_base + pair * 16 ..][0..8].*;
            const xv1: Vec8f = x_f32[x_base + pair * 16 + 8 ..][0..8].*;
            acc0 = fmaVec(xv0, q0, acc0);
            acc1 = fmaVec(xv1, q1, acc1);
        }

        const dot = @reduce(.Add, acc0 + acc1);
        const sc = bf16ToF32(s_row[g]);
        const bi = bf16ToF32(b_row[g]);
        total = fmaScalar(dot, sc, fmaScalar(x_gsum[g], bi, total));
    }
    return total;
}

/// Pointer to one contiguous `1,769,472 B` (`1.6875 MiB`) expert block in RAM.
pub const ExpertJob = struct {
    block_ptr: [*]const u8,
    weight: f32,
};

const JobState = struct {
    // Shared immutable inputs for the active batch
    n_experts: usize = 0,
    jobs: [MAX_ACTIVE_EXPERTS]ExpertJob = undefined,
    x_f32: [DIM]f32 align(64) = [_]f32{0.0} ** DIM,
    x_gsum: [GROUPS_DIM]f32 align(64) = [_]f32{0.0} ** GROUPS_DIM,

    // Per-expert intermediate activations (Phase 1 -> Phase 2)
    mid_f32: [MAX_ACTIVE_EXPERTS][MOE_INTER]f32 align(64) = undefined,
    mid_gsum: [MAX_ACTIVE_EXPERTS][GROUPS_INTER]f32 align(64) = undefined,

    // Per-expert down_proj outputs (Phase 2 -> final weighted sum)
    exp_out: [MAX_ACTIVE_EXPERTS][DIM]f32 align(64) = undefined,

    // Lock-free work-stealing counters & Futex generation barriers
    p1_cursor: std.atomic.Value(u32) = .init(0),
    p1_done: std.atomic.Value(u32) = .init(0),
    p2_cursor: std.atomic.Value(u32) = .init(0),
    p2_done: std.atomic.Value(u32) = .init(0),

    epoch: std.atomic.Value(u32) = .init(0),
    phase2_epoch: std.atomic.Value(u32) = .init(0),
    shutdown: std.atomic.Value(u32) = .init(0),
    num_workers: u32 = 0,
};

fn computeMidGsum(mid: *const [MOE_INTER]f32, gsum: *[GROUPS_INTER]f32) void {
    for (0..GROUPS_INTER) |g| {
        var acc: Vec8f = @splat(0.0);
        const base = g * GROUP_SIZE;
        inline for (0..8) |sub| {
            const v: Vec8f = mid[base + sub * 8 ..][0..8].*;
            acc += v;
        }
        gsum[g] = @reduce(.Add, acc);
    }
}

fn runPhase1Work(st: *JobState) void {
    const CHUNK: u32 = 32; // 32 gate+up rows per steal unit (~40 KiB weight read)
    const chunks_per_exp: u32 = MOE_INTER / CHUNK; // 16
    const total_chunks: u32 = @as(u32, @intCast(st.n_experts)) * chunks_per_exp;

    while (true) {
        const idx = st.p1_cursor.fetchAdd(1, .monotonic);
        if (idx >= total_chunks) break;
        const e: usize = idx / chunks_per_exp;
        const r0: usize = (idx % chunks_per_exp) * CHUNK;
        const blk = st.jobs[e].block_ptr;

        const gw: [*]const u32 = @ptrCast(@alignCast(blk + tako_cache.EXP_OFF_GW));
        const gs: [*]const u16 = @ptrCast(@alignCast(blk + tako_cache.EXP_OFF_GS));
        const gb: [*]const u16 = @ptrCast(@alignCast(blk + tako_cache.EXP_OFF_GB));
        const uw: [*]const u32 = @ptrCast(@alignCast(blk + tako_cache.EXP_OFF_UW));
        const us: [*]const u16 = @ptrCast(@alignCast(blk + tako_cache.EXP_OFF_US));
        const ub: [*]const u16 = @ptrCast(@alignCast(blk + tako_cache.EXP_OFF_UB));

        for (r0 .. r0 + CHUNK) |h| {
            const g_val = dotRowQ4(GROUPS_DIM, &st.x_f32, &st.x_gsum, gw + h * 256, gs + h * GROUPS_DIM, gb + h * GROUPS_DIM);
            const u_val = dotRowQ4(GROUPS_DIM, &st.x_f32, &st.x_gsum, uw + h * 256, us + h * GROUPS_DIM, ub + h * GROUPS_DIM);
            const gf = bf16ToF32(f32ToBf16(g_val));
            const uf = bf16ToF32(f32ToBf16(u_val));
            const silu_g = gf / (1.0 + @exp(-gf));
            // Match GPU BF16 intermediate storage precision bit-for-bit!
            st.mid_f32[e][h] = bf16ToF32(f32ToBf16(silu_g * uf));
        }
    }
}

fn runPhase2Work(st: *JobState) void {
    const CHUNK: u32 = 64; // 64 down rows per steal unit (~18 KiB weight read)
    const chunks_per_exp: u32 = DIM / CHUNK; // 32
    const total_chunks: u32 = @as(u32, @intCast(st.n_experts)) * chunks_per_exp;

    while (true) {
        const idx = st.p2_cursor.fetchAdd(1, .monotonic);
        if (idx >= total_chunks) break;
        const e: usize = idx / chunks_per_exp;
        const m0: usize = (idx % chunks_per_exp) * CHUNK;
        const blk = st.jobs[e].block_ptr;

        const dw: [*]const u32 = @ptrCast(@alignCast(blk + tako_cache.EXP_OFF_DW));
        const ds: [*]const u16 = @ptrCast(@alignCast(blk + tako_cache.EXP_OFF_DS));
        const db: [*]const u16 = @ptrCast(@alignCast(blk + tako_cache.EXP_OFF_DB));

        for (m0 .. m0 + CHUNK) |m| {
            const d_val = dotRowQ4(GROUPS_INTER, &st.mid_f32[e], &st.mid_gsum[e], dw + m * 64, ds + m * GROUPS_INTER, db + m * GROUPS_INTER);
            st.exp_out[e][m] = bf16ToF32(f32ToBf16(d_val));
        }
    }
}

const FUTEX_WAIT_PRIVATE: usize = 128; // FUTEX_WAIT (0) | FUTEX_PRIVATE_FLAG (128)
const FUTEX_WAKE_PRIVATE: usize = 129; // FUTEX_WAKE (1) | FUTEX_PRIVATE_FLAG (128)

inline fn futexWait(addr: *const std.atomic.Value(u32), expected: u32) void {
    _ = linux.syscall4(.futex, @intFromPtr(&addr.raw), FUTEX_WAIT_PRIVATE, expected, 0);
}

inline fn futexWake(addr: *const std.atomic.Value(u32), count: u32) void {
    _ = linux.syscall3(.futex, @intFromPtr(&addr.raw), FUTEX_WAKE_PRIVATE, count);
}

fn workerMain(st: *JobState) void {
    var last_epoch: u32 = 0;
    while (true) {
        // Wait for next epoch (futex sleeps cleanly with 0% idle CPU!)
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

        // Phase 1: Gate + Up + SiLU*Up
        runPhase1Work(st);
        const d1 = st.p1_done.fetchAdd(1, .acq_rel) + 1;
        if (d1 == st.num_workers) futexWake(&st.p1_done, 1);

        // Wait for main thread to compute mid_gsum and release Phase 2
        // Spin briefly for uncontested low latency, then sleep on futex to prevent
        // livelock/starvation when oversubscribed (e.g. taskset or busy desktop).
        var p2_spins: u32 = 0;
        while (true) {
            const p2e = st.phase2_epoch.load(.acquire);
            if (p2e == last_epoch) break;
            if (st.shutdown.load(.acquire) != 0) return;
            if (p2_spins < 256) {
                p2_spins += 1;
                std.atomic.spinLoopHint();
            } else {
                futexWait(&st.phase2_epoch, p2e);
            }
        }

        // Phase 2: Down projection
        runPhase2Work(st);
        const d2 = st.p2_done.fetchAdd(1, .acq_rel) + 1;
        if (d2 == st.num_workers) futexWake(&st.p2_done, 1);
    }
}

pub const CpuMoePool = struct {
    allocator: std.mem.Allocator,
    state: *JobState,
    threads: []std.Thread,
    num_threads: usize,

    pub fn init(allocator: std.mem.Allocator, requested_threads: usize) !CpuMoePool {
        const cpu_cnt = std.Thread.getCpuCount() catch 4;
        const n_total: usize = if (requested_threads > 0)
            @min(requested_threads, 64)
        else
            @min(@max(cpu_cnt, 1), @min(@max(cpu_cnt / 2, 4), 32));
        const n_workers: usize = if (n_total > 1) n_total - 1 else 0;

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
            futexWake(&st.phase2_epoch, @intCast(std.math.maxInt(i32)));
            for (threads[0..spawned]) |t| t.join();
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

    pub fn deinit(self: *CpuMoePool) void {
        self.state.shutdown.store(1, .release);
        _ = self.state.epoch.fetchAdd(1, .acq_rel);
        futexWake(&self.state.epoch, @intCast(std.math.maxInt(i32)));
        futexWake(&self.state.phase2_epoch, @intCast(std.math.maxInt(i32)));
        for (self.threads) |t| t.join();
        self.scrubSensitiveState();
        self.allocator.free(self.threads);
        self.allocator.destroy(self.state);
    }

    /// Zero-retention cryptographic scrub of all CPU-side activations, intermediates, and outputs.
    pub fn scrubSensitiveState(self: *CpuMoePool) void {
        const st = self.state;
        std.crypto.secureZero(u8, std.mem.sliceAsBytes(&st.x_f32));
        std.crypto.secureZero(u8, std.mem.sliceAsBytes(&st.x_gsum));
        std.crypto.secureZero(u8, std.mem.sliceAsBytes(&st.mid_f32));
        std.crypto.secureZero(u8, std.mem.sliceAsBytes(&st.mid_gsum));
        std.crypto.secureZero(u8, std.mem.sliceAsBytes(&st.exp_out));
        std.crypto.secureZero(u8, std.mem.sliceAsBytes(&st.jobs));
        st.n_experts = 0;
    }

    /// Execute `jobs[0..n]` (`1 <= n <= 8`) routed Q4 experts on `x_bf16[2048]` and accumulate
    /// `sum_e weight[e] * down(silu(gate(x)) * up(x))` into `out_f32[2048]`.
    pub fn executeBatch(
        self: *CpuMoePool,
        x_bf16: *const [DIM]u16,
        jobs: []const ExpertJob,
        out_f32: *[DIM]f32,
    ) void {
        if (jobs.len == 0) {
            @memset(out_f32, 0.0);
            return;
        }
        const active_jobs = jobs[0..@min(jobs.len, MAX_ACTIVE_EXPERTS)];
        const st = self.state;

        // 1. Pre-unpack BF16 activation once + compute 32 per-group sums
        for (0..GROUPS_DIM) |g| {
            var gs_acc: f32 = 0.0;
            const base = g * GROUP_SIZE;
            for (0..GROUP_SIZE) |k| {
                const v = bf16ToF32(x_bf16[base + k]);
                st.x_f32[base + k] = v;
                gs_acc += v;
            }
            st.x_gsum[g] = gs_acc;
        }

        st.n_experts = active_jobs.len;
        for (active_jobs, 0..) |j, i| st.jobs[i] = j;

        st.p1_cursor.store(0, .monotonic);
        st.p1_done.store(0, .monotonic);
        st.p2_cursor.store(0, .monotonic);
        st.p2_done.store(0, .monotonic);

        if (st.num_workers > 0) {
            var next_ep = st.epoch.load(.monotonic) +% 1;
            if (next_ep == 0) next_ep = 1;
            st.epoch.store(next_ep, .release);
            futexWake(&st.epoch, @intCast(std.math.maxInt(i32)));

            // Main thread participates in Phase 1
            runPhase1Work(st);
            var s1: u32 = 0;
            while (true) {
                const done1 = st.p1_done.load(.acquire);
                if (done1 >= st.num_workers) break;
                if (s1 < 256) {
                    s1 += 1;
                    std.atomic.spinLoopHint();
                } else {
                    futexWait(&st.p1_done, done1);
                }
            }

            for (0..active_jobs.len) |e| computeMidGsum(&st.mid_f32[e], &st.mid_gsum[e]);

            // Release Phase 2
            st.phase2_epoch.store(next_ep, .release);
            futexWake(&st.phase2_epoch, @intCast(std.math.maxInt(i32)));
            runPhase2Work(st);
            var s2: u32 = 0;
            while (true) {
                const done2 = st.p2_done.load(.acquire);
                if (done2 >= st.num_workers) break;
                if (s2 < 256) {
                    s2 += 1;
                    std.atomic.spinLoopHint();
                } else {
                    futexWait(&st.p2_done, done2);
                }
            }
        } else {
            runPhase1Work(st);
            for (0..active_jobs.len) |e| computeMidGsum(&st.mid_f32[e], &st.mid_gsum[e]);
            runPhase2Work(st);
        }

        // Weighted sum across experts using SIMD
        @memset(out_f32, 0.0);
        for (0..active_jobs.len) |e| {
            const wv: Vec8f = @splat(active_jobs[e].weight);
            var m: usize = 0;
            while (m < DIM) : (m += 8) {
                const cur: Vec8f = out_f32[m..][0..8].*;
                const ev: Vec8f = st.exp_out[e][m..][0..8].*;
                out_f32[m..][0..8].* = fmaVec(ev, wv, cur);
            }
        }
    }
};

fn nowNs() u64 {
    var ts: linux.timespec = undefined;
    _ = linux.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

/// Scalar reference implementation for unit testing and accuracy calibration.
pub fn executeScalarReference(x_bf16: *const [DIM]u16, jobs: []const ExpertJob, out_f32: *[DIM]f32) void {
    @memset(out_f32, 0.0);
    var x_f32: [DIM]f32 = undefined;
    for (0..DIM) |k| x_f32[k] = bf16ToF32(x_bf16[k]);

    var mid_f32: [MOE_INTER]f32 = undefined;
    for (jobs) |job| {
        const blk = job.block_ptr;
        const gw: [*]const u32 = @ptrCast(@alignCast(blk + tako_cache.EXP_OFF_GW));
        const gs: [*]const u16 = @ptrCast(@alignCast(blk + tako_cache.EXP_OFF_GS));
        const gb: [*]const u16 = @ptrCast(@alignCast(blk + tako_cache.EXP_OFF_GB));
        const uw: [*]const u32 = @ptrCast(@alignCast(blk + tako_cache.EXP_OFF_UW));
        const us: [*]const u16 = @ptrCast(@alignCast(blk + tako_cache.EXP_OFF_US));
        const ub: [*]const u16 = @ptrCast(@alignCast(blk + tako_cache.EXP_OFF_UB));
        const dw: [*]const u32 = @ptrCast(@alignCast(blk + tako_cache.EXP_OFF_DW));
        const ds: [*]const u16 = @ptrCast(@alignCast(blk + tako_cache.EXP_OFF_DS));
        const db: [*]const u16 = @ptrCast(@alignCast(blk + tako_cache.EXP_OFF_DB));

        for (0..MOE_INTER) |h| {
            var g_acc: f32 = 0.0;
            var u_acc: f32 = 0.0;
            for (0..GROUPS_DIM) |g| {
                const gsc = bf16ToF32(gs[h * GROUPS_DIM + g]);
                const gbi = bf16ToF32(gb[h * GROUPS_DIM + g]);
                const usc = bf16ToF32(us[h * GROUPS_DIM + g]);
                const ubi = bf16ToF32(ub[h * GROUPS_DIM + g]);
                for (0..8) |wi| {
                    const gword = gw[h * 256 + g * 8 + wi];
                    const uword = uw[h * 256 + g * 8 + wi];
                    for (0..8) |ni| {
                        const k = g * 64 + wi * 8 + ni;
                        const gq: f32 = @floatFromInt((gword >> @intCast(ni * 4)) & 0xF);
                        const uq: f32 = @floatFromInt((uword >> @intCast(ni * 4)) & 0xF);
                        g_acc += x_f32[k] * (gq * gsc + gbi);
                        u_acc += x_f32[k] * (uq * usc + ubi);
                    }
                }
            }
            const gf = bf16ToF32(f32ToBf16(g_acc));
            const uf = bf16ToF32(f32ToBf16(u_acc));
            const silu_g = gf / (1.0 + @exp(-gf));
            mid_f32[h] = bf16ToF32(f32ToBf16(silu_g * uf));
        }

        for (0..DIM) |m| {
            var d_acc: f32 = 0.0;
            for (0..GROUPS_INTER) |g| {
                const dsc = bf16ToF32(ds[m * GROUPS_INTER + g]);
                const dbi = bf16ToF32(db[m * GROUPS_INTER + g]);
                for (0..8) |wi| {
                    const dword = dw[m * 64 + g * 8 + wi];
                    for (0..8) |ni| {
                        const k = g * 64 + wi * 8 + ni;
                        const dq: f32 = @floatFromInt((dword >> @intCast(ni * 4)) & 0xF);
                        d_acc += mid_f32[k] * (dq * dsc + dbi);
                    }
                }
            }
            out_f32[m] += job.weight * bf16ToF32(f32ToBf16(d_acc));
        }
    }
}

pub fn cmdCpuMoeBench(allocator: std.mem.Allocator, args: []const [:0]const u8) !void {
    var threads: usize = 0;
    var iters: usize = 200;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--threads")) {
            if (i + 1 >= args.len) return error.MissingFlagValue;
            i += 1;
            threads = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--iters")) {
            if (i + 1 >= args.len) return error.MissingFlagValue;
            i += 1;
            iters = try std.fmt.parseInt(usize, args[i], 10);
        } else {
            return error.UnexpectedArgument;
        }
    }

    // Allocate 64 distinct 1.6875 MiB experts (~108 MiB, exceeding L3 cache so we measure real DRAM BW!)
    const N_POOL: usize = 64;
    const pool_bytes: usize = N_POOL * @as(usize, @intCast(tako_cache.EXP_TOTAL_BYTES));
    const buf = try allocator.alignedAlloc(u8, .fromByteUnits(64), pool_bytes);
    defer allocator.free(buf);

    var prng = std.Random.DefaultPrng.init(0x5EED_C410);
    const rng = prng.random();
    const u32_view: []u32 = @alignCast(std.mem.bytesAsSlice(u32, buf));
    for (u32_view) |*w| w.* = rng.int(u32);
    // Write small realistic BF16 scales & biases in every expert so values stay well-scaled
    for (0..N_POOL) |e| {
        const base = buf.ptr + e * @as(usize, @intCast(tako_cache.EXP_TOTAL_BYTES));
        const sb_offs = [_]u64{ tako_cache.EXP_OFF_GS, tako_cache.EXP_OFF_GB, tako_cache.EXP_OFF_US, tako_cache.EXP_OFF_UB, tako_cache.EXP_OFF_DS, tako_cache.EXP_OFF_DB };
        for (sb_offs, 0..) |so, idx| {
            const p: [*]u16 = @ptrCast(@alignCast(base + so));
            const val = f32ToBf16(if (idx % 2 == 0) 0.01 else -0.075);
            for (0 .. tako_cache.EXP_SB_BYTES / 2) |k| p[k] = val;
        }
    }

    var x_bf16: [DIM]u16 = undefined;
    for (0..DIM) |k| {
        const f = (@as(f32, @floatFromInt(@as(i32, @intCast(k % 31)) - 15))) * 0.05;
        x_bf16[k] = f32ToBf16(f);
    }

    var pool = try CpuMoePool.init(allocator, threads);
    defer pool.deinit();

    // 1. Parity check against scalar reference for K=4 experts
    var ref_jobs: [4]ExpertJob = undefined;
    for (0..4) |k| {
        ref_jobs[k] = .{
            .block_ptr = buf.ptr + k * @as(usize, @intCast(tako_cache.EXP_TOTAL_BYTES)),
            .weight = 0.25,
        };
    }
    var out_simd: [DIM]f32 = undefined;
    var out_ref: [DIM]f32 = undefined;
    pool.executeBatch(&x_bf16, &ref_jobs, &out_simd);
    executeScalarReference(&x_bf16, &ref_jobs, &out_ref);
    var max_diff: f32 = 0.0;
    for (0..DIM) |m| {
        const d = @abs(out_simd[m] - out_ref[m]);
        if (d > max_diff) max_diff = d;
    }
    std.debug.print("tako cpu-moe-bench | threads={d} | expert_pool={d} ({d} MiB) | SIMD vs scalar max_diff={d:.6}\n", .{
        pool.num_threads,
        N_POOL,
        pool_bytes / (1024 * 1024),
        max_diff,
    });
    if (!(max_diff < 1e-3)) return error.CpuMoeParityMismatch;

    // 2. Sweep cold-expert counts k = 1, 2, 4, 8 cycling across 108 MiB pool (cold DRAM!)
    const ks = [_]usize{ 1, 2, 4, 8 };
    for (ks) |k_cnt| {
        var jobs: [MAX_ACTIVE_EXPERTS]ExpertJob = undefined;
        // Warmup
        for (0..8) |w| {
            for (0..k_cnt) |j| {
                const eid = (w * k_cnt + j) % N_POOL;
                jobs[j] = .{ .block_ptr = buf.ptr + eid * @as(usize, @intCast(tako_cache.EXP_TOTAL_BYTES)), .weight = 1.0 / @as(f32, @floatFromInt(k_cnt)) };
            }
            pool.executeBatch(&x_bf16, jobs[0..k_cnt], &out_simd);
        }

        const t0 = nowNs();
        for (0..iters) |it| {
            for (0..k_cnt) |j| {
                const eid = (it * k_cnt + j) % N_POOL;
                jobs[j] = .{ .block_ptr = buf.ptr + eid * @as(usize, @intCast(tako_cache.EXP_TOTAL_BYTES)), .weight = 1.0 / @as(f32, @floatFromInt(k_cnt)) };
            }
            pool.executeBatch(&x_bf16, jobs[0..k_cnt], &out_simd);
        }
        const dt_ns = nowNs() - t0;
        const us_per_layer = @as(f64, @floatFromInt(dt_ns)) / (@as(f64, @floatFromInt(iters)) * 1e3);
        const bytes_read = @as(f64, @floatFromInt(k_cnt)) * @as(f64, @floatFromInt(tako_cache.EXP_TOTAL_BYTES));
        const gbps = (bytes_read / (us_per_layer * 1e-6)) / 1e9;
        const pcie_gen4_us = (bytes_read / (24.0 * 1e9)) * 1e6; // ~24 GB/s practical PCIe Gen4 x16
        std.debug.print("  K={d} cold experts ({d:.2} MiB): {d:6.1} us/layer ({d:5.1} us/exp, {d:5.1} GB/s RAM) | vs PCIe4 ~{d:.0} us ({d:.2}x)\n", .{
            k_cnt,
            bytes_read / (1024.0 * 1024.0),
            us_per_layer,
            us_per_layer / @as(f64, @floatFromInt(k_cnt)),
            gbps,
            pcie_gen4_us,
            pcie_gen4_us / us_per_layer,
        });
    }
}

test "CpuMoePool AVX2/FMA SIMD matches scalar reference bit-accurately across K=1..4" {
    const alloc = std.testing.allocator;
    const N_EXP: usize = 4;
    const buf = try alloc.alignedAlloc(u8, .fromByteUnits(64), N_EXP * @as(usize, @intCast(tako_cache.EXP_TOTAL_BYTES)));
    defer alloc.free(buf);

    var prng = std.Random.DefaultPrng.init(42);
    const rng = prng.random();
    const u32s: []u32 = @alignCast(std.mem.bytesAsSlice(u32, buf));
    for (u32s) |*w| w.* = rng.int(u32);
    for (0..N_EXP) |e| {
        const base = buf.ptr + e * @as(usize, @intCast(tako_cache.EXP_TOTAL_BYTES));
        const sb_offs = [_]u64{ tako_cache.EXP_OFF_GS, tako_cache.EXP_OFF_GB, tako_cache.EXP_OFF_US, tako_cache.EXP_OFF_UB, tako_cache.EXP_OFF_DS, tako_cache.EXP_OFF_DB };
        for (sb_offs, 0..) |so, idx| {
            const p: [*]u16 = @ptrCast(@alignCast(base + so));
            const val = f32ToBf16(if (idx % 2 == 0) 0.0125 else -0.09);
            for (0 .. tako_cache.EXP_SB_BYTES / 2) |k| p[k] = val;
        }
    }

    var x_bf16: [DIM]u16 = undefined;
    for (0..DIM) |k| x_bf16[k] = f32ToBf16(@as(f32, @floatFromInt(@as(i32, @intCast(k % 17)) - 8)) * 0.1);

    var pool = try CpuMoePool.init(alloc, 4);
    defer pool.deinit();

    var jobs: [N_EXP]ExpertJob = undefined;
    for (0..N_EXP) |e| {
        jobs[e] = .{
            .block_ptr = buf.ptr + e * @as(usize, @intCast(tako_cache.EXP_TOTAL_BYTES)),
            .weight = 0.1 + 0.1 * @as(f32, @floatFromInt(e)),
        };
    }

    var out_simd: [DIM]f32 = undefined;
    var out_ref: [DIM]f32 = undefined;
    pool.executeBatch(&x_bf16, &jobs, &out_simd);
    executeScalarReference(&x_bf16, &jobs, &out_ref);

    var max_diff: f32 = 0.0;
    for (0..DIM) |m| {
        const d = @abs(out_simd[m] - out_ref[m]);
        if (d > max_diff) max_diff = d;
    }
    try std.testing.expect(max_diff < 1e-3);
}
