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
    cpus: [128]u16 = .{0} ** 128,
    count: usize = 0,

    fn push(self: *PcoreMask, cpu: u16) void {
        if (self.count < self.cpus.len) {
            self.cpus[self.count] = cpu;
            self.count += 1;
        }
    }
};

pub const TopologyPlan = struct {
    cpus: [128]u16 = .{0} ** 128,
    count: usize = 0,
    avail_cpus: usize = 0,
    pcore_count: usize = 0,
    lpe_count: usize = 0,
};

/// 3-tier Linux CPU topology (Intel hybrid P/E/LP-E, AMD CCD/L3 homogeneous hosts, and ARM64).
///   - `p_cores`: Performance cores (`/sys/devices/cpu_core/cpus` or ARM64 `cpu_capacity == max`)
///   - `e_cores`: Efficiency cores with shared L3 cache (`cache/index3/level == "3"`)
///   - `lpe_cores`: Low-power island cores without L3 cache (kept for NVMe I/O off compute pools)
///   - `compute_cores`: `p_cores ++ e_cores`
pub const CpuTopology = struct {
    p_cores: PcoreMask = .{},
    e_cores: PcoreMask = .{},
    lpe_cores: PcoreMask = .{},
    compute_cores: PcoreMask = .{},
    total_cpus: usize = 0,
    is_hybrid: bool = false,
};

fn readSysfsText(path: [*:0]const u8, out: []u8) ?[]const u8 {
    if (builtin.os.tag != .linux) return null;
    const fd_rc = linux.open(path, .{ .ACCMODE = .RDONLY }, 0);
    if (linux.errno(fd_rc) != .SUCCESS) return null;
    const fd: i32 = @intCast(fd_rc);
    defer _ = linux.close(fd);
    const n_rc = linux.read(fd, out.ptr, out.len);
    if (linux.errno(n_rc) != .SUCCESS or n_rc == 0) return null;
    return std.mem.trim(u8, out[0..n_rc], " \t\r\n");
}

fn readFirstIntSysfs(path_z: [*:0]const u8) ?u16 {
    var buf: [64]u8 = undefined;
    const txt = readSysfsText(path_z, &buf) orelse return null;
    var end: usize = 0;
    while (end < txt.len and txt[end] >= '0' and txt[end] <= '9') : (end += 1) {}
    if (end == 0) return null;
    return std.fmt.parseInt(u16, txt[0..end], 10) catch null;
}

fn parseCpuListInto(text: []const u8, mask: *PcoreMask) void {
    var it = std.mem.splitScalar(u8, text, ',');
    while (it.next()) |part| {
        const p = std.mem.trim(u8, part, " \t");
        if (p.len == 0) continue;
        if (std.mem.indexOfScalar(u8, p, '-')) |dash| {
            const lo = std.fmt.parseInt(u16, p[0..dash], 10) catch continue;
            const hi = std.fmt.parseInt(u16, p[dash + 1 ..], 10) catch continue;
            var c: u16 = lo;
            while (c <= hi and mask.count < mask.cpus.len) : (c += 1) mask.push(c);
        } else {
            const c = std.fmt.parseInt(u16, p, 10) catch continue;
            mask.push(c);
        }
    }
}

fn cpuHasL3Cache(cpu_id: u16) bool {
    if (builtin.os.tag != .linux) return true;
    var pbuf: [96]u8 = undefined;
    const p = std.fmt.bufPrintZ(&pbuf, "/sys/devices/system/cpu/cpu{d}/cache/index3/level", .{cpu_id}) catch return true;
    var vbuf: [16]u8 = undefined;
    const txt = readSysfsText(p.ptr, &vbuf) orelse return false;
    return std.mem.eql(u8, txt, "3");
}

/// Zero-libc 3-tier Linux CPU topology discovery:
///   - `p_cores`: `/sys/devices/cpu_core/cpus` (Intel hybrid) or ARM64 `cpu_capacity == max_cap`
///   - `e_cores`: `/sys/devices/cpu_atom/cpus` entries with L3 cache
///   - `lpe_cores`: `/sys/devices/cpu_atom/cpus` entries without L3 cache
///   - `compute_cores`: `p_cores ++ e_cores` (or all CPUs on homogeneous hosts)
pub fn detectCpuTopology() CpuTopology {
    var topo: CpuTopology = .{};
    topo.total_cpus = std.Thread.getCpuCount() catch 1;
    if (builtin.os.tag != .linux) return topo;

    // 1. P-cores: Intel hybrid PMU mask, falling through to heterogeneous ARM64 `cpu_capacity`
    //    if `/sys/devices/cpu_core/cpus` is absent, empty, or unparsable.
    var buf: [256]u8 = undefined;
    if (readSysfsText("/sys/devices/cpu_core/cpus", &buf)) |text| {
        parseCpuListInto(text, &topo.p_cores);
    }
    if (topo.p_cores.count == 0) {
        var caps: [128]u32 = .{0} ** 128;
        var found: usize = 0;
        var min_cap: u32 = std.math.maxInt(u32);
        var max_cap: u32 = 0;
        for (0..caps.len) |cpu| {
            var path_buf: [64]u8 = undefined;
            const path = std.fmt.bufPrintZ(&path_buf, "/sys/devices/system/cpu/cpu{d}/cpu_capacity", .{cpu}) catch continue;
            var cbuf: [32]u8 = undefined;
            const ctxt = readSysfsText(path.ptr, &cbuf) orelse {
                if (found > 0 and cpu > found + 8) break;
                continue;
            };
            const cap = std.fmt.parseInt(u32, ctxt, 10) catch continue;
            if (cap == 0) continue;
            caps[cpu] = cap;
            found += 1;
            min_cap = @min(min_cap, cap);
            max_cap = @max(max_cap, cap);
        }
        if (found > 0 and min_cap < max_cap) {
            for (caps, 0..) |cap, cpu| {
                if (cap == max_cap) topo.p_cores.push(@intCast(cpu));
            }
        }
    }

    // 2. Atom cores: split L3-backed E-cores from L3-less LP-E island cores
    var atom_buf: [256]u8 = undefined;
    if (readSysfsText("/sys/devices/cpu_atom/cpus", &atom_buf)) |atom_text| {
        var atom_mask: PcoreMask = .{};
        parseCpuListInto(atom_text, &atom_mask);
        topo.is_hybrid = topo.p_cores.count > 0 and atom_mask.count > 0;
        for (atom_mask.cpus[0..atom_mask.count]) |cid| {
            if (cpuHasL3Cache(cid)) topo.e_cores.push(cid) else topo.lpe_cores.push(cid);
        }
    }

    if (topo.is_hybrid) {
        for (topo.p_cores.cpus[0..topo.p_cores.count]) |cid| topo.compute_cores.push(cid);
        for (topo.e_cores.cpus[0..topo.e_cores.count]) |cid| topo.compute_cores.push(cid);
    } else {
        for (0..@min(topo.total_cpus, topo.compute_cores.cpus.len)) |i| topo.compute_cores.push(@intCast(i));
    }
    return topo;
}

/// Topology-aware CPU ordering built on `detectCpuTopology()` + Linux `sched_getaffinity`:
///   1. Primary physical cores first (SMT siblings second): P-cores -> L3 E-cores -> LP-E cores.
///   2. Round-robin across L3/CCX domains (`cache/index3/shared_cpu_list`) so multi-CCD/multi-CCX
///      CPUs spread memory reads across all memory controllers & L3 slices.
pub fn detectTopologyPlan() TopologyPlan {
    var plan: TopologyPlan = .{};
    if (builtin.os.tag != .linux) {
        plan.avail_cpus = @max(std.Thread.getCpuCount() catch 4, 1);
        return plan;
    }

    var aff_set: [16]u64 = .{0} ** 16;
    const rc = linux.syscall3(.sched_getaffinity, 0, @sizeOf(@TypeOf(aff_set)), @intFromPtr(&aff_set));
    const have_aff = (linux.errno(rc) == .SUCCESS);

    const topo = detectCpuTopology();
    var is_pcore: [256]bool = .{false} ** 256;
    for (topo.p_cores.cpus[0..topo.p_cores.count]) |c| {
        if (c < is_pcore.len) is_pcore[c] = true;
    }
    var is_lpe: [256]bool = .{false} ** 256;
    for (topo.lpe_cores.cpus[0..topo.lpe_cores.count]) |c| {
        if (c < is_lpe.len) is_lpe[c] = true;
    }

    const CpuInfo = struct {
        cpu: u16 = 0,
        l3_id: u16 = 0,
        core_id: u16 = 0,
        pcore: bool = false,
        lpe: bool = false,
        primary: bool = true,
        used: bool = false,
    };
    var infos: [128]CpuInfo = undefined;
    var n_infos: usize = 0;
    var seen_core: [256]bool = .{false} ** 256;

    const max_scan: usize = if (have_aff) 256 else @min(@as(usize, 256), topo.total_cpus);
    for (0..max_scan) |cpu| {
        if (have_aff and (aff_set[cpu / 64] & (@as(u64, 1) << @intCast(cpu % 64))) == 0) continue;
        plan.avail_cpus += 1;
        if (n_infos >= infos.len) continue;

        var sib_buf: [80]u8 = undefined;
        const sib_path = std.fmt.bufPrintZ(&sib_buf, "/sys/devices/system/cpu/cpu{d}/topology/thread_siblings_list", .{cpu}) catch null;
        const core_id: u16 = if (sib_path) |p| (readFirstIntSysfs(p.ptr) orelse @intCast(cpu)) else @intCast(cpu);

        var l3_buf: [80]u8 = undefined;
        const l3_path = std.fmt.bufPrintZ(&l3_buf, "/sys/devices/system/cpu/cpu{d}/cache/index3/shared_cpu_list", .{cpu}) catch null;
        const l3_id: u16 = if (l3_path) |p| (readFirstIntSysfs(p.ptr) orelse 0) else 0;

        const is_prim = if (core_id < seen_core.len) blk: {
            const first = !seen_core[core_id];
            seen_core[core_id] = true;
            break :blk first;
        } else true;

        const pc = if (topo.p_cores.count > 0) (cpu < is_pcore.len and is_pcore[cpu]) else true;
        const lp = (cpu < is_lpe.len and is_lpe[cpu]);
        if (topo.p_cores.count > 0 and pc) plan.pcore_count += 1;
        if (lp) plan.lpe_count += 1;

        infos[n_infos] = .{ .cpu = @intCast(cpu), .l3_id = l3_id, .core_id = core_id, .pcore = pc, .lpe = lp, .primary = is_prim };
        n_infos += 1;
    }
    if (plan.avail_cpus == 0) plan.avail_cpus = @max(topo.total_cpus, 1);

    var l3_groups: [128]u16 = undefined;
    var n_l3: usize = 0;
    for (infos[0..n_infos]) |inf| {
        if (std.mem.indexOfScalar(u16, l3_groups[0..n_l3], inf.l3_id) == null and n_l3 < l3_groups.len) {
            l3_groups[n_l3] = inf.l3_id;
            n_l3 += 1;
        }
    }

    const tiers = [_]struct { pcore: bool, lpe: bool, primary: bool }{
        .{ .pcore = true, .lpe = false, .primary = true },
        .{ .pcore = true, .lpe = false, .primary = false },
        .{ .pcore = false, .lpe = false, .primary = true },
        .{ .pcore = false, .lpe = false, .primary = false },
        .{ .pcore = false, .lpe = true, .primary = true },
        .{ .pcore = false, .lpe = true, .primary = false },
    };
    for (tiers) |tier| {
        while (plan.count < plan.cpus.len) {
            var progressed = false;
            for (l3_groups[0..n_l3]) |g| {
                for (infos[0..n_infos]) |*inf| {
                    if (!inf.used and inf.l3_id == g and inf.pcore == tier.pcore and inf.lpe == tier.lpe and inf.primary == tier.primary) {
                        inf.used = true;
                        plan.cpus[plan.count] = inf.cpu;
                        plan.count += 1;
                        progressed = true;
                        break;
                    }
                }
                if (plan.count >= plan.cpus.len) break;
            }
            if (!progressed) break;
        }
    }
    return plan;
}

/// Pin calling thread to a specific CPU ID via raw `sched_setaffinity` syscall (zero libc).
pub fn pinCurrentThreadToCpu(cpu_id: u16) void {
    if (builtin.os.tag != .linux or cpu_id >= 1024) return;
    var cpu_set: [16]u64 = .{0} ** 16; // 1024-bit cpu_set_t
    cpu_set[cpu_id / 64] = @as(u64, 1) << @intCast(cpu_id % 64);
    _ = linux.syscall3(.sched_setaffinity, 0, @sizeOf(@TypeOf(cpu_set)), @intFromPtr(&cpu_set));
}

/// Automatic thread count for unpinned pools: 3/4 of available logical CPUs rounded to the
/// nearest multiple of 4 (so work splits evenly), at least 4 when available, at most `auto_cap`.
pub fn autoUnpinnedThreads(avail_cpus: usize, auto_cap: usize) usize {
    const cap = @max(auto_cap, 1);
    if (avail_cpus < 4) return @min(@max(avail_cpus, 1), cap);
    const rounded = ((avail_cpus * 3 + 8) / 16) * 4;
    return @min(@max(rounded, 4), @min(avail_cpus, cap));
}

/// Comptime tuning profile for `TwoPhasePool`.
/// Mistral 5 MXFP4 (`moe_mxfp4_simd.zig`) uses topology-aware worker pinning
/// (`detectTopologyPlan()` respecting `sched_getaffinity`), while Qwen4 Q4
/// (`moe_q4_simd.zig`) runs unpinned (`pin_p_cores = false`, `autoUnpinnedThreads`).
/// Both use oversubscription-safe adaptive hot-spin (`n_total < avail_cpus`, falling
/// back to clean futex sleep when idle or affinity-constrained).
pub const TwoPhasePoolConfig = struct {
    inter_layer_spins: u32 = 0,
    barrier_spins: u32 = 256,
    pin_p_cores: bool = false,
};

/// Persistent one- or two-phase worker pool parameterized over a workload `Ctx`, its
/// `phase1Fn` / optional main-thread `betweenFn` / optional `phase2Fn` callbacks, and a
/// comptime `TwoPhasePoolConfig`. Passing `phase2Fn = null` compiles a single-phase barrier.
pub fn TwoPhasePool(
    comptime Ctx: type,
    comptime phase1Fn: fn (*Ctx) void,
    comptime betweenFn: ?fn (*Ctx) void,
    comptime phase2Fn: ?fn (*Ctx) void,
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
            eff_inter_spins: u32 = cfg.inter_layer_spins,
            eff_barrier_spins: u32 = cfg.barrier_spins,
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
            if (phase2Fn != null) {
                _ = sync.phase2_epoch.fetchAdd(1, .acq_rel);
                futexWake(&sync.phase2_epoch, @intCast(std.math.maxInt(i32)));
            }
        }

        fn waitWorkersDone(done_counter: *std.atomic.Value(u32), sleeping_flag: *std.atomic.Value(u32), target: u32, max_spins: u32) void {
            var spins: u32 = 0;
            while (done_counter.load(.acquire) < target) {
                if (max_spins > 0 and spins < max_spins) {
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
            const inter_spins = sync.eff_inter_spins;
            const barrier_spins = sync.eff_barrier_spins;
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
                    if (inter_spins > 0 and spins < inter_spins) {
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

                if (phase2Fn) |p2| {
                    var p2_spins: u32 = 0;
                    while (sync.phase2_epoch.load(.acquire) != last_epoch) {
                        if (sync.shutdown.load(.acquire) != 0) return;
                        if (barrier_spins > 0 and p2_spins < barrier_spins) {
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

                    p2(&sync.ctx);
                    const d2 = sync.p2_done.fetchAdd(1, .seq_cst) + 1;
                    if (d2 == sync.num_workers and sync.p2_waiter_sleeping.load(.seq_cst) != 0) {
                        futexWake(&sync.p2_done, 1);
                    }
                }
            }
        }

        pub fn init(allocator: std.mem.Allocator, requested_threads: usize, max_threads: usize, auto_cap: usize) !Self {
            const topo = detectTopologyPlan();
            const cpu_cnt = topo.avail_cpus;
            const auto_threads = if (cfg.pin_p_cores and topo.pcore_count >= 4)
                @min(topo.pcore_count, auto_cap)
            else
                autoUnpinnedThreads(cpu_cnt, auto_cap);
            const n_total: usize = @max(1, @min(max_threads, if (requested_threads == 0) auto_threads else requested_threads));
            const n_workers: usize = n_total - 1;

            // Oversubscription-safe spin: only use long hot-spins when workers cannot contend
            // for cores with each other or the main thread (strictly fewer threads than allowed CPUs).
            const can_pin = cfg.pin_p_cores and topo.count >= n_total;
            const safe_spin = (n_total < topo.avail_cpus);
            const eff_inter: u32 = if (safe_spin) cfg.inter_layer_spins else 0;
            const eff_barrier: u32 = if (safe_spin) cfg.barrier_spins else @min(cfg.barrier_spins, 64);

            const sync = try allocator.create(SyncState);
            errdefer allocator.destroy(sync);
            sync.* = .{
                .num_workers = @intCast(n_workers),
                .eff_inter_spins = eff_inter,
                .eff_barrier_spins = eff_barrier,
            };

            const threads = try allocator.alloc(std.Thread, n_workers);
            errdefer allocator.free(threads);

            var spawned: usize = 0;
            errdefer {
                wakeAllForShutdown(sync);
                for (threads[0..spawned]) |t| t.join();
            }
            for (0..n_workers) |i| {
                const pin_cpu: ?u16 = if (can_pin) topo.cpus[i + 1] else null;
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
            if (phase2Fn != null) {
                sync.p2_done.store(0, .monotonic);
            }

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
                waitWorkersDone(&sync.p1_done, &sync.p1_waiter_sleeping, sync.num_workers, sync.eff_barrier_spins);
            }

            if (betweenFn) |bf| bf(&sync.ctx);

            if (phase2Fn) |p2| {
                if (sync.num_workers > 0) {
                    sync.phase2_epoch.store(next_epoch, .seq_cst);
                    if (sync.p2_epoch_sleeping.load(.seq_cst) != 0) {
                        futexWake(&sync.phase2_epoch, sync.num_workers);
                    }
                }

                p2(&sync.ctx);
                if (sync.num_workers > 0) {
                    waitWorkersDone(&sync.p2_done, &sync.p2_waiter_sleeping, sync.num_workers, sync.eff_barrier_spins);
                }
            }
        }
    };
}

test "detectTopologyPlan respects affinity and produces unique valid CPUs" {
    const plan = detectTopologyPlan();
    try std.testing.expect(plan.avail_cpus >= 1);
    if (builtin.os.tag == .linux) {
        try std.testing.expect(plan.count >= 1);
        try std.testing.expect(plan.count <= plan.avail_cpus);
        for (plan.cpus[0..plan.count], 0..) |c, i| {
            for (plan.cpus[i + 1 .. plan.count]) |other| {
                try std.testing.expect(c != other);
            }
        }
    }
}

test "parseCpuListInto leaves empty/unparsable masks at count 0 so P-core detection falls through" {
    var empty: PcoreMask = .{};
    parseCpuListInto("", &empty);
    parseCpuListInto(" , \t ", &empty);
    parseCpuListInto("invalid,a-b", &empty);
    try std.testing.expectEqual(@as(usize, 0), empty.count);

    var valid: PcoreMask = .{};
    parseCpuListInto("0-2,4", &valid);
    try std.testing.expectEqualSlices(u16, &.{ 0, 1, 2, 4 }, valid.cpus[0..valid.count]);
}

test "autoUnpinnedThreads rounds 3/4 of CPUs to nearest multiple of 4 within [4, cap]" {
    try std.testing.expectEqual(@as(usize, 1), autoUnpinnedThreads(1, 24));
    try std.testing.expectEqual(@as(usize, 2), autoUnpinnedThreads(2, 24));
    try std.testing.expectEqual(@as(usize, 3), autoUnpinnedThreads(3, 24));
    try std.testing.expect(autoUnpinnedThreads(8, 24) >= 4 and autoUnpinnedThreads(8, 24) <= 8);
    try std.testing.expectEqual(@as(usize, 12), autoUnpinnedThreads(16, 24));
    try std.testing.expectEqual(@as(usize, 16), autoUnpinnedThreads(20, 24));
    try std.testing.expectEqual(@as(usize, 24), autoUnpinnedThreads(32, 24));
    try std.testing.expectEqual(@as(usize, 24), autoUnpinnedThreads(128, 24));
}
