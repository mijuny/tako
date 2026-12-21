//! Shared Zero-Libc Persistent Two-Phase Futex Thread Pool & SIMD Primitives.
//!
//! Used by both Qwen4 affine-Q4 (`moe_q4_simd.zig`) and Mistral 5 OCP-MXFP4
//! (`moe_mxfp4_simd.zig`) CPU+GPU hybrid MoE pools:
//!   - Direct Linux `futex` wait/wake & `sched_setaffinity` syscalls (zero libc)
//!   - Hybrid Intel P-core auto-detection & worker pinning (`/sys/devices/cpu_core/cpus`)
//!   - Adaptive hot-spin between layers (zero futex overhead during active decode) with
//!     clean sleep when idle (0% idle CPU)
//!   - Comptime-specialized two-phase barrier (`phase1 -> optional betweenFn -> phase2`)

const std = @import("std");
const builtin = @import("builtin");
const linux = std.os.linux;

pub const Vec8f = @Vector(8, f32);
pub const Vec8u = @Vector(8, u32);
pub const SHIFTS: @Vector(8, u5) = .{ 0, 4, 8, 12, 16, 20, 24, 28 };
pub const NIBBLE_MASK: Vec8u = @splat(0xF);

pub const HAS_HW_FMA: bool = switch (builtin.cpu.arch) {
    .x86_64, .x86 => std.Target.x86.featureSetHas(builtin.cpu.features, .fma),
    .aarch64 => std.Target.aarch64.featureSetHas(builtin.cpu.features, .neon),
    else => false,
};

pub const HAS_AVX2: bool = switch (builtin.cpu.arch) {
    .x86_64 => std.Target.x86.featureSetHas(builtin.cpu.features, .avx2),
    else => false,
};

pub inline fn fmaVec(a: Vec8f, b: Vec8f, c: Vec8f) Vec8f {
    return if (HAS_HW_FMA) @mulAdd(Vec8f, a, b, c) else a * b + c;
}

pub inline fn fmaScalar(a: f32, b: f32, c: f32) f32 {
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

const FUTEX_WAIT_PRIVATE: usize = 128; // FUTEX_WAIT (0) | FUTEX_PRIVATE_FLAG (128)
const FUTEX_WAKE_PRIVATE: usize = 129; // FUTEX_WAKE (1) | FUTEX_PRIVATE_FLAG (128)

pub inline fn futexWait(addr: *const std.atomic.Value(u32), expected: u32) void {
    _ = linux.syscall4(.futex, @intFromPtr(&addr.raw), FUTEX_WAIT_PRIVATE, expected, 0);
}

pub inline fn futexWake(addr: *const std.atomic.Value(u32), count: u32) void {
    _ = linux.syscall3(.futex, @intFromPtr(&addr.raw), FUTEX_WAKE_PRIVATE, count);
}

pub const PcoreMask = struct {
    cpus: [64]u16 = .{0} ** 64,
    count: usize = 0,
};

/// Zero-libc Linux sysfs reader for hybrid Intel P-cores (`/sys/devices/cpu_core/cpus`).
/// Returns empty mask on homogeneous CPUs or non-Linux platforms (safe no-op).
pub fn detectPcores() PcoreMask {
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

/// Pin calling thread to a specific CPU ID via raw `sched_setaffinity` syscall (zero libc).
pub fn pinCurrentThreadToCpu(cpu_id: u16) void {
    if (builtin.os.tag != .linux or cpu_id >= 1024) return;
    var cpu_set: [16]u64 = .{0} ** 16; // 1024-bit cpu_set_t
    cpu_set[cpu_id / 64] = @as(u64, 1) << @intCast(cpu_id % 64);
    _ = linux.syscall3(.sched_setaffinity, 0, @sizeOf(@TypeOf(cpu_set)), @intFromPtr(&cpu_set));
}

/// Comptime tuning profile for `TwoPhasePool`.
/// - Qwen4 Q4 (`moe_q4_simd.zig`): immediate futex sleep (`inter_layer_spins = 0`), short
///   phase-2 spin (`barrier_spins = 256`), unpinned threads (`pin_p_cores = false`) for 0% idle CPU.
/// - Mistral 5 MXFP4 (`moe_mxfp4_simd.zig`): adaptive inter-layer hot-spin (`60_000`) +
///   long barrier spin (`30_000`) + Intel hybrid P-core pinning (`pin_p_cores = true`).
pub const TwoPhasePoolConfig = struct {
    inter_layer_spins: u32 = 0,
    barrier_spins: u32 = 256,
    pin_p_cores: bool = false,
};

/// Persistent two-phase worker pool parameterized over a workload `Ctx`, its
/// `phase1Fn` / optional main-thread `betweenFn` / `phase2Fn` callbacks, and a
/// comptime `TwoPhasePoolConfig`.
pub fn TwoPhasePool(
    comptime Ctx: type,
    comptime phase1Fn: fn (*Ctx) void,
    comptime betweenFn: ?fn (*Ctx) void,
    comptime phase2Fn: fn (*Ctx) void,
    comptime cfg: TwoPhasePoolConfig,
) type {
    return struct {
        const Self = @This();

        const SyncState = struct {
            ctx: Ctx = .{},
            p1_done: std.atomic.Value(u32) align(64) = .init(0),
            p1_waiter_sleeping: std.atomic.Value(u32) = .init(0),
            p2_done: std.atomic.Value(u32) align(64) = .init(0),
            p2_waiter_sleeping: std.atomic.Value(u32) = .init(0),
            epoch: std.atomic.Value(u32) align(64) = .init(0),
            epoch_sleeping: std.atomic.Value(u32) = .init(0),
            phase2_epoch: std.atomic.Value(u32) align(64) = .init(0),
            p2_epoch_sleeping: std.atomic.Value(u32) = .init(0),
            shutdown: std.atomic.Value(u32) align(64) = .init(0),
            num_workers: u32 = 0,
        };

        const WorkerArg = struct {
            sync: *SyncState,
            pin_cpu: ?u16,
        };

        allocator: std.mem.Allocator,
        sync: *SyncState,
        threads: []std.Thread,
        num_threads: usize,

        pub fn ctx(self: *Self) *Ctx {
            return &self.sync.ctx;
        }

        fn wakeAllForShutdown(sync: *SyncState) void {
            sync.shutdown.store(1, .release);
            _ = sync.epoch.fetchAdd(1, .acq_rel);
            futexWake(&sync.epoch, @intCast(std.math.maxInt(i32)));
            _ = sync.phase2_epoch.fetchAdd(1, .acq_rel);
            futexWake(&sync.phase2_epoch, @intCast(std.math.maxInt(i32)));
        }

        fn waitWorkersDone(done_counter: *std.atomic.Value(u32), sleeping_flag: *std.atomic.Value(u32), target: u32) void {
            var spins: u32 = 0;
            while (done_counter.load(.acquire) < target) {
                if (cfg.barrier_spins > 0 and spins < cfg.barrier_spins) {
                    spins += 1;
                    std.atomic.spinLoopHint();
                } else {
                    sleeping_flag.store(1, .seq_cst);
                    const cur = done_counter.load(.seq_cst);
                    if (cur < target) futexWait(done_counter, cur);
                    sleeping_flag.store(0, .seq_cst);
                    spins = 0;
                }
            }
        }

        fn workerMain(arg: WorkerArg) void {
            if (cfg.pin_p_cores) {
                if (arg.pin_cpu) |cpu| pinCurrentThreadToCpu(cpu);
            }
            const sync = arg.sync;
            var last_epoch: u32 = 0;

            while (true) {
                var spins: u32 = 0;
                while (true) {
                    const cur = sync.epoch.load(.acquire);
                    if (cur != last_epoch) {
                        last_epoch = cur;
                        break;
                    }
                    if (sync.shutdown.load(.acquire) != 0) return;
                    if (cfg.inter_layer_spins > 0 and spins < cfg.inter_layer_spins) {
                        spins += 1;
                        std.atomic.spinLoopHint();
                    } else {
                        _ = sync.epoch_sleeping.fetchAdd(1, .seq_cst);
                        const cur2 = sync.epoch.load(.seq_cst);
                        if (cur2 == last_epoch and sync.shutdown.load(.acquire) == 0) {
                            futexWait(&sync.epoch, cur2);
                        }
                        _ = sync.epoch_sleeping.fetchSub(1, .seq_cst);
                        spins = 0;
                    }
                }
                if (sync.shutdown.load(.acquire) != 0) return;

                phase1Fn(&sync.ctx);
                const d1 = sync.p1_done.fetchAdd(1, .seq_cst) + 1;
                if (d1 == sync.num_workers and sync.p1_waiter_sleeping.load(.seq_cst) != 0) {
                    futexWake(&sync.p1_done, 1);
                }

                var p2_spins: u32 = 0;
                while (sync.phase2_epoch.load(.acquire) != last_epoch) {
                    if (sync.shutdown.load(.acquire) != 0) return;
                    if (cfg.barrier_spins > 0 and p2_spins < cfg.barrier_spins) {
                        p2_spins += 1;
                        std.atomic.spinLoopHint();
                    } else {
                        _ = sync.p2_epoch_sleeping.fetchAdd(1, .seq_cst);
                        const cur_p2 = sync.phase2_epoch.load(.seq_cst);
                        if (cur_p2 != last_epoch and sync.shutdown.load(.acquire) == 0) {
                            futexWait(&sync.phase2_epoch, cur_p2);
                        }
                        _ = sync.p2_epoch_sleeping.fetchSub(1, .seq_cst);
                        p2_spins = 0;
                    }
                }

                phase2Fn(&sync.ctx);
                const d2 = sync.p2_done.fetchAdd(1, .seq_cst) + 1;
                if (d2 == sync.num_workers and sync.p2_waiter_sleeping.load(.seq_cst) != 0) {
                    futexWake(&sync.p2_done, 1);
                }
            }
        }

        pub fn init(allocator: std.mem.Allocator, requested_threads: usize, max_threads: usize, auto_cap: usize) !Self {
            const cpu_cnt = std.Thread.getCpuCount() catch 4;
            const pcores: PcoreMask = if (cfg.pin_p_cores) detectPcores() else .{};
            const auto_threads = if (cfg.pin_p_cores and pcores.count >= 4)
                @min(pcores.count, auto_cap)
            else
                @min(@max(cpu_cnt, 1), @min(@max(cpu_cnt / 2, 4), auto_cap));
            const n_total: usize = @max(1, @min(max_threads, if (requested_threads == 0) auto_threads else requested_threads));
            const n_workers: usize = n_total - 1;

            const sync = try allocator.create(SyncState);
            errdefer allocator.destroy(sync);
            sync.* = .{ .num_workers = @intCast(n_workers) };

            const threads = try allocator.alloc(std.Thread, n_workers);
            errdefer allocator.free(threads);

            var spawned: usize = 0;
            errdefer {
                wakeAllForShutdown(sync);
                for (threads[0..spawned]) |t| t.join();
            }
            for (0..n_workers) |i| {
                const pin_cpu: ?u16 = if (cfg.pin_p_cores and pcores.count > 1 and n_total <= pcores.count)
                    pcores.cpus[(i + 1) % pcores.count]
                else
                    null;
                threads[i] = try std.Thread.spawn(.{}, workerMain, .{WorkerArg{ .sync = sync, .pin_cpu = pin_cpu }});
                spawned += 1;
            }

            return .{
                .allocator = allocator,
                .sync = sync,
                .threads = threads,
                .num_threads = n_total,
            };
        }

        pub fn deinit(self: *Self) void {
            wakeAllForShutdown(self.sync);
            for (self.threads) |t| t.join();
            if (@hasDecl(Ctx, "scrubSensitiveState")) {
                self.sync.ctx.scrubSensitiveState();
            }
            self.allocator.free(self.threads);
            self.allocator.destroy(self.sync);
        }

        pub fn dispatch(self: *Self) void {
            const sync = self.sync;
            sync.p1_done.store(0, .monotonic);
            sync.p2_done.store(0, .monotonic);

            var next_epoch = sync.epoch.load(.monotonic) +% 1;
            if (next_epoch == 0) next_epoch = 1;

            if (sync.num_workers > 0) {
                sync.epoch.store(next_epoch, .seq_cst);
                if (sync.epoch_sleeping.load(.seq_cst) != 0) {
                    futexWake(&sync.epoch, sync.num_workers);
                }
            }

            phase1Fn(&sync.ctx);
            if (sync.num_workers > 0) {
                waitWorkersDone(&sync.p1_done, &sync.p1_waiter_sleeping, sync.num_workers);
            }

            if (betweenFn) |bf| bf(&sync.ctx);

            if (sync.num_workers > 0) {
                sync.phase2_epoch.store(next_epoch, .seq_cst);
                if (sync.p2_epoch_sleeping.load(.seq_cst) != 0) {
                    futexWake(&sync.phase2_epoch, sync.num_workers);
                }
            }

            phase2Fn(&sync.ctx);
            if (sync.num_workers > 0) {
                waitWorkersDone(&sync.p2_done, &sync.p2_waiter_sleeping, sync.num_workers);
            }
        }
    };
}
