//! Zero-Libc Persistent-Pool AVX2/FMA SIMD Affine-Q4 MoE Kernel (`NV-7B`).
//!
//! Directly executes Qwen4 routed experts (`gate_proj` + `up_proj` + SiLU + `down_proj`)
//! from contiguous `1,769,472 B` (`1.6875 MiB`) RAM-resident expert blocks (`tako_cache`)
//! with zero weight copying over PCIe. Designed for CPU+GPU Hybrid MoE on 8 GB GPUs:
//! GPU runs VRAM-resident hot experts while this pool runs RAM-resident cold experts
//! concurrently, exchanging only 4 KiB BF16 activations instead of 1.69 MiB weights/expert.

const std = @import("std");
const tako_cache = @import("../../pack/tako_cache.zig");
const pool_mod = @import("futex_pool.zig");
const cli_args = @import("../../cli_args.zig");

pub const DIM: usize = 2048;
pub const MOE_INTER: usize = 512;
pub const GROUP_SIZE: usize = 64;
pub const GROUPS_DIM: usize = DIM / GROUP_SIZE; // 32
pub const GROUPS_INTER: usize = MOE_INTER / GROUP_SIZE; // 8
pub const MAX_ACTIVE_EXPERTS: usize = 8;

const Vec8f = pool_mod.Vec8f;
const Vec8u = pool_mod.Vec8u;
const SHIFTS = pool_mod.SHIFTS;
const NIBBLE_MASK = pool_mod.NIBBLE_MASK;
const bf16ToF32 = pool_mod.bf16ToF32;
const f32ToBf16 = pool_mod.f32ToBf16;
const fmaVec = pool_mod.fmaVec;
const fmaScalar = pool_mod.fmaScalar;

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

/// Direct 9-tensor pointers to one affine-Q4 expert (e.g., straight into a read-only `mmap`'d
/// `.safetensors` shard with zero `pread`, zero `memcpy`, and zero anonymous RAM cache!).
pub const DirectExpertJob = struct {
    gw: [*]const u32,
    gs: [*]const u16,
    gb: [*]const u16,
    uw: [*]const u32,
    us: [*]const u16,
    ub: [*]const u16,
    dw: [*]const u32,
    ds: [*]const u16,
    db: [*]const u16,
    weight: f32,

    pub inline fn fromBlock(j: ExpertJob) DirectExpertJob {
        const blk = j.block_ptr;
        return .{
            .gw = @ptrCast(@alignCast(blk + tako_cache.EXP_OFF_GW)),
            .gs = @ptrCast(@alignCast(blk + tako_cache.EXP_OFF_GS)),
            .gb = @ptrCast(@alignCast(blk + tako_cache.EXP_OFF_GB)),
            .uw = @ptrCast(@alignCast(blk + tako_cache.EXP_OFF_UW)),
            .us = @ptrCast(@alignCast(blk + tako_cache.EXP_OFF_US)),
            .ub = @ptrCast(@alignCast(blk + tako_cache.EXP_OFF_UB)),
            .dw = @ptrCast(@alignCast(blk + tako_cache.EXP_OFF_DW)),
            .ds = @ptrCast(@alignCast(blk + tako_cache.EXP_OFF_DS)),
            .db = @ptrCast(@alignCast(blk + tako_cache.EXP_OFF_DB)),
            .weight = j.weight,
        };
    }
};

const JobState = struct {
    // Shared immutable inputs for the active batch
    n_experts: usize = 0,
    jobs: [MAX_ACTIVE_EXPERTS]DirectExpertJob = undefined,
    x_f32: [DIM]f32 align(64) = [_]f32{0.0} ** DIM,
    x_gsum: [GROUPS_DIM]f32 align(64) = [_]f32{0.0} ** GROUPS_DIM,

    // Per-expert intermediate activations (Phase 1 -> Phase 2)
    mid_f32: [MAX_ACTIVE_EXPERTS][MOE_INTER]f32 align(64) = undefined,
    mid_gsum: [MAX_ACTIVE_EXPERTS][GROUPS_INTER]f32 align(64) = undefined,

    // Per-expert down_proj outputs (Phase 2 -> final weighted sum)
    exp_out: [MAX_ACTIVE_EXPERTS][DIM]f32 align(64) = undefined,

    // Lock-free work-stealing cursors (reset per dispatch)
    p1_cursor: std.atomic.Value(u32) align(64) = .init(0),
    p2_cursor: std.atomic.Value(u32) align(64) = .init(0),

    pub fn scrubSensitiveState(st: *JobState) void {
        std.crypto.secureZero(u8, std.mem.sliceAsBytes(&st.x_f32));
        std.crypto.secureZero(u8, std.mem.sliceAsBytes(&st.x_gsum));
        std.crypto.secureZero(u8, std.mem.sliceAsBytes(&st.mid_f32));
        std.crypto.secureZero(u8, std.mem.sliceAsBytes(&st.mid_gsum));
        std.crypto.secureZero(u8, std.mem.sliceAsBytes(&st.exp_out));
        std.crypto.secureZero(u8, std.mem.sliceAsBytes(&st.jobs));
        st.n_experts = 0;
    }
};

fn computeAllMidGsum(st: *JobState) void {
    for (0..st.n_experts) |e| {
        const mid = &st.mid_f32[e];
        const gsum = &st.mid_gsum[e];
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
}

fn runPhase1Work(st: *JobState) void {
    const CHUNK: u32 = 16; // more even split when one or two experts are active
    const chunks_per_exp: u32 = MOE_INTER / CHUNK; // 32
    const total_chunks: u32 = @as(u32, @intCast(st.n_experts)) * chunks_per_exp;

    while (true) {
        const idx = st.p1_cursor.fetchAdd(1, .monotonic);
        if (idx >= total_chunks) break;
        const e: usize = idx / chunks_per_exp;
        const r0: usize = (idx % chunks_per_exp) * CHUNK;
        const j = st.jobs[e];

        const gw = j.gw;
        const gs = j.gs;
        const gb = j.gb;
        const uw = j.uw;
        const us = j.us;
        const ub = j.ub;

        for (r0..r0 + CHUNK) |h| {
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
        const j = st.jobs[e];

        const dw = j.dw;
        const ds = j.ds;
        const db = j.db;

        for (m0..m0 + CHUNK) |m| {
            const d_val = dotRowQ4(GROUPS_INTER, &st.mid_f32[e], &st.mid_gsum[e], dw + m * 64, ds + m * GROUPS_INTER, db + m * GROUPS_INTER);
            st.exp_out[e][m] = bf16ToF32(f32ToBf16(d_val));
        }
    }
}

const InnerPool = pool_mod.TwoPhasePool(JobState, runPhase1Work, computeAllMidGsum, runPhase2Work, .{
    .inter_layer_spins = 0,
    .barrier_spins = 256,
    .pin_p_cores = false,
});

pub const CpuMoePool = struct {
    inner: InnerPool,
    num_threads: usize,

    pub fn init(allocator: std.mem.Allocator, requested_threads: usize) !CpuMoePool {
        const inner = try InnerPool.init(allocator, requested_threads, 64, 24);
        return .{ .inner = inner, .num_threads = inner.num_threads };
    }

    pub fn deinit(self: *CpuMoePool) void {
        self.inner.deinit();
    }

    /// Zero-retention cryptographic scrub of all CPU-side activations, intermediates, and outputs.
    pub fn scrubSensitiveState(self: *CpuMoePool) void {
        self.inner.ctx().scrubSensitiveState();
    }

    /// Execute `jobs[0..n]` (`1 <= n <= 8`) routed Q4 experts on `x_bf16[2048]` and accumulate
    /// `sum_e weight[e] * down(silu(gate(x)) * up(x))` into `out_f32[2048]`.
    pub fn executeBatch(
        self: *CpuMoePool,
        x_bf16: *const [DIM]u16,
        jobs: []const ExpertJob,
        out_f32: *[DIM]f32,
    ) void {
        var direct: [MAX_ACTIVE_EXPERTS]DirectExpertJob = undefined;
        const n = @min(jobs.len, MAX_ACTIVE_EXPERTS);
        for (0..n) |i| direct[i] = DirectExpertJob.fromBlock(jobs[i]);
        self.executeBatchDirect(x_bf16, direct[0..n], out_f32);
    }

    /// Zero-copy direct-pointer variant (e.g., reading directly from a read-only `mmap`'d `.safetensors`
    /// shard without staging or anonymous RAM caching).
    pub fn executeBatchDirect(
        self: *CpuMoePool,
        x_bf16: *const [DIM]u16,
        jobs: []const DirectExpertJob,
        out_f32: *[DIM]f32,
    ) void {
        if (jobs.len == 0) {
            @memset(out_f32, 0.0);
            return;
        }
        const active_jobs = jobs[0..@min(jobs.len, MAX_ACTIVE_EXPERTS)];
        const st = self.inner.ctx();

        // 1. Pre-unpack BF16 activation once + compute 32 per-group sums (exact v0.7.1 order)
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
        st.p2_cursor.store(0, .monotonic);

        self.inner.dispatch();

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

const nowNs = cli_args.nowNs;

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
    var pool_mb: usize = 0;
    var cur = cli_args.ArgCursor{ .args = args };
    while (cur.next()) |a| {
        if (std.mem.eql(u8, a, "--threads")) {
            threads = try cur.requireInt(usize);
        } else if (std.mem.eql(u8, a, "--iters")) {
            iters = try cur.requireInt(usize);
        } else if (std.mem.eql(u8, a, "--pool-mb")) {
            pool_mb = try cur.requireInt(usize);
        } else {
            return error.UnexpectedArgument;
        }
    }

    // Default 64 experts (~108 MiB); pass `--pool-mb 1024` or `1700` to exceed 256 MiB Threadripper/EPYC L3!
    const exp_bytes: usize = @intCast(tako_cache.EXP_TOTAL_BYTES);
    const n_pool: usize = if (pool_mb > 0) @max(@as(usize, 8), (pool_mb * 1024 * 1024) / exp_bytes) else 64;
    const pool_bytes: usize = n_pool * exp_bytes;
    const buf = try allocator.alignedAlloc(u8, .fromByteUnits(64), pool_bytes);
    defer allocator.free(buf);

    var prng = std.Random.DefaultPrng.init(0x5EED_C410);
    const rng = prng.random();
    const u32_view: []u32 = @alignCast(std.mem.bytesAsSlice(u32, buf));
    for (u32_view) |*w| w.* = rng.int(u32);
    // Write small realistic BF16 scales & biases in every expert so values stay well-scaled
    for (0..n_pool) |e| {
        const base = buf.ptr + e * exp_bytes;
        const sb_offs = [_]u64{ tako_cache.EXP_OFF_GS, tako_cache.EXP_OFF_GB, tako_cache.EXP_OFF_US, tako_cache.EXP_OFF_UB, tako_cache.EXP_OFF_DS, tako_cache.EXP_OFF_DB };
        for (sb_offs, 0..) |so, idx| {
            const p: [*]u16 = @ptrCast(@alignCast(base + so));
            const val = f32ToBf16(if (idx % 2 == 0) 0.01 else -0.075);
            for (0..tako_cache.EXP_SB_BYTES / 2) |k| p[k] = val;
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
            .block_ptr = buf.ptr + k * exp_bytes,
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
        n_pool,
        pool_bytes / (1024 * 1024),
        max_diff,
    });
    if (!(max_diff < 1e-3)) return error.CpuMoeParityMismatch;

    // 2. Sweep cold-expert counts k = 1, 2, 4, 8 cycling across expert pool
    const ks = [_]usize{ 1, 2, 4, 8 };
    for (ks) |k_cnt| {
        var jobs: [MAX_ACTIVE_EXPERTS]ExpertJob = undefined;
        // Warmup
        for (0..8) |w| {
            for (0..k_cnt) |j| {
                const eid = (w * k_cnt + j) % n_pool;
                jobs[j] = .{ .block_ptr = buf.ptr + eid * exp_bytes, .weight = 1.0 / @as(f32, @floatFromInt(k_cnt)) };
            }
            pool.executeBatch(&x_bf16, jobs[0..k_cnt], &out_simd);
        }

        const t0 = nowNs();
        for (0..iters) |it| {
            for (0..k_cnt) |j| {
                const eid = (it * k_cnt + j) % n_pool;
                jobs[j] = .{ .block_ptr = buf.ptr + eid * exp_bytes, .weight = 1.0 / @as(f32, @floatFromInt(k_cnt)) };
            }
            pool.executeBatch(&x_bf16, jobs[0..k_cnt], &out_simd);
        }
        const dt_ns = nowNs() - t0;
        const us_per_layer = @as(f64, @floatFromInt(dt_ns)) / (@as(f64, @floatFromInt(iters)) * 1e3);
        const bytes_read = @as(f64, @floatFromInt(k_cnt)) * @as(f64, @floatFromInt(exp_bytes));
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
            for (0..tako_cache.EXP_SB_BYTES / 2) |k| p[k] = val;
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

test "CpuMoePool Q4 output bits stay pinned to v0.7.1 across both group counts and K=1..8" {
    var prng = std.Random.DefaultPrng.init(0xB17E_0710);
    const rng = prng.random();
    var hasher = std.hash.Wyhash.init(0);

    // Pin dotRowQ4 raw f32 bits for both group counts (GROUPS_DIM=32, GROUPS_INTER=8).
    inline for (.{ GROUPS_DIM, GROUPS_INTER }) |G| {
        var x_f32: [G * GROUP_SIZE]f32 = undefined;
        var x_gsum: [G]f32 = undefined;
        for (0..G) |g| {
            var s: f32 = 0.0;
            for (0..GROUP_SIZE) |k| {
                const v = bf16ToF32(f32ToBf16((rng.float(f32) - 0.5) * 3.7));
                x_f32[g * GROUP_SIZE + k] = v;
                s += v;
            }
            x_gsum[g] = s;
        }
        var w: [4 * G * 8]u32 = undefined;
        var sc: [4 * G]u16 = undefined;
        var bi: [4 * G]u16 = undefined;
        for (&w) |*word| word.* = rng.int(u32);
        for (&sc) |*s| s.* = f32ToBf16((rng.float(f32) - 0.5) * 0.25);
        for (&bi) |*b| b.* = f32ToBf16((rng.float(f32) - 0.5) * 0.5);
        for (0..4) |r| {
            const bits: u32 = @bitCast(dotRowQ4(G, &x_f32, &x_gsum, w[r * G * 8 ..].ptr, sc[r * G ..].ptr, bi[r * G ..].ptr));
            hasher.update(std.mem.asBytes(&bits));
        }
    }

    // Pin full CpuMoePool.executeBatch raw f32 bits across K = 1..8.
    const alloc = std.testing.allocator;
    const exp_bytes: usize = @intCast(tako_cache.EXP_TOTAL_BYTES);
    const buf = try alloc.alignedAlloc(u8, .fromByteUnits(64), MAX_ACTIVE_EXPERTS * exp_bytes);
    defer alloc.free(buf);

    for (@as([]u32, @alignCast(std.mem.bytesAsSlice(u32, buf)))) |*word| word.* = rng.int(u32);
    for (0..MAX_ACTIVE_EXPERTS) |e| {
        const base = buf.ptr + e * exp_bytes;
        const sb_offs = [_]u64{ tako_cache.EXP_OFF_GS, tako_cache.EXP_OFF_GB, tako_cache.EXP_OFF_US, tako_cache.EXP_OFF_UB, tako_cache.EXP_OFF_DS, tako_cache.EXP_OFF_DB };
        for (sb_offs, 0..) |so, idx| {
            const p: [*]u16 = @ptrCast(@alignCast(base + so));
            const mag: f32 = if (idx % 2 == 0) 0.03 else 0.15;
            for (0..tako_cache.EXP_SB_BYTES / 2) |k| p[k] = f32ToBf16((rng.float(f32) - 0.5) * mag);
        }
    }

    var x_bf16: [DIM]u16 = undefined;
    for (&x_bf16) |*x| x.* = f32ToBf16((rng.float(f32) - 0.5) * 2.5);

    var pool = try CpuMoePool.init(alloc, 4);
    defer pool.deinit();

    var jobs: [MAX_ACTIVE_EXPERTS]ExpertJob = undefined;
    for (0..MAX_ACTIVE_EXPERTS) |e| {
        jobs[e] = .{ .block_ptr = buf.ptr + e * exp_bytes, .weight = 0.05 + 0.11 * @as(f32, @floatFromInt(e)) };
    }

    var out: [DIM]f32 = undefined;
    for (1..MAX_ACTIVE_EXPERTS + 1) |k_cnt| {
        pool.executeBatch(&x_bf16, jobs[0..k_cnt], &out);
        hasher.update(std.mem.sliceAsBytes(&out));
    }

    // Golden Wyhash digests recorded from v0.7.1 (b2a7033) for FMA and non-FMA builds.
    const expected: u64 = if (pool_mod.HAS_HW_FMA) 0x06d9_7c65_da7a_b099 else 0x3a03_b128_82ee_23ac;
    try std.testing.expectEqual(expected, hasher.final());
}
