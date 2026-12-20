//! Bare-Metal Apple AGX (G13D / Asahi Linux) Gate 1 verification & benchmark CLI.
//! Zero libc, zero libdrm, zero libvulkan.
//!
//! Subcommands:
//!   - `agx-probe`:       Query-only DRM/Asahi hardware probe + offline .agxbin check
//!   - `agx-launch-test`: Progressive 1-WG -> full-grid `add_f32` CPU-oracle + canary + timestamp check
//!   - `agx-membw`:       128-bit `membw_read` (preamble + rodata + SMEM) XOR-oracle + UMA BW sweep
//!   - `agx-chain-bench`: 10 -> 1,000 dependent `chain_step` single-submit `AgxReplayGraph` benchmark

const std = @import("std");
const capabilities = @import("hal/capabilities.zig");
const abi = @import("hal/apple/asahi_abi.zig");
const agxbin = @import("hal/apple/agxbin.zig");
const cdm = @import("hal/apple/cdm.zig");
const agx_dev = @import("hal/apple/agx_device.zig");
const agx_replay = @import("hal/apple/replay.zig");
const agx_m5_test = @import("agx_m5_test.zig");
const mistral5_agx = @import("models/mistral5_agx.zig");
const qwen4_agx = @import("models/qwen4_agx.zig");
const tok_mod = @import("tokenizer.zig");
const m5_tpl = @import("mistral_chat_template.zig");
const sampler = @import("sampler.zig");

const GATE1_AGXBIN_G13X = @embedFile("kernels/apple/agxbin/gate1_g13x.agxbin");

const AddF32Args = extern struct {
    a_addr: u64,
    b_addr: u64,
    dst_addr: u64,
    scale: f32,
    n: u32,
};

const ChainStepArgs = extern struct {
    buf_addr: u64,
    add_val: u32,
    pad0: u32 = 0,
};

const MembwReadArgs = extern struct {
    src_addr: u64,
    dst_addr: u64,
    num_vec4: u32,
    stride_vec4: u32,
    num_wgs: u32,
    pad0: u32 = 0,
};

pub const AgxCliError = error{
    OracleMismatch,
    CanaryCorrupted,
    TimestampNotWritten,
    InvalidCliArg,
};

const CommonArgs = struct {
    render_node: ?[]const u8 = null,
    uma_mb: u64 = 0,
};

fn parseCommonArgs(args: []const [:0]const u8) !CommonArgs {
    var out: CommonArgs = .{};
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a: []const u8 = args[i];
        if (std.mem.eql(u8, a, "--render-node") and i + 1 < args.len) {
            i += 1;
            out.render_node = args[i];
        } else if (std.mem.eql(u8, a, "--uma-mb") and i + 1 < args.len) {
            i += 1;
            out.uma_mb = std.fmt.parseInt(u64, args[i], 10) catch return AgxCliError.InvalidCliArg;
        }
    }
    return out;
}

/// Query-only probe (ZERO VM creation, ZERO BO allocations, ZERO GPU submits).
pub fn cmdAgxProbe(args: []const [:0]const u8) !void {
    const cfg = try parseCommonArgs(args);
    const info = try agx_dev.findAsahiNode(cfg.render_node);
    const p = info.params;
    const layout = try abi.planVaLayout(&p, abi.UAT_PAGE_SIZE);
    const mem_avail = agx_dev.readMemAvailableBytes() orelse 0;
    const variant_ch: u8 = @truncate(p.gpu_variant);

    std.debug.print("tako Apple AGX Bare-Metal Probe (query-only, zero libvulkan/libdrm/libc)\n", .{});
    std.debug.print("  render node    : {s} (driver={s} v{d}.{d}.{d})\n", .{
        info.path(), info.driverName(), info.drm_major, info.drm_minor, info.drm_patch,
    });
    std.debug.print("  GPU            : G{d}{c} rev 0x{x:0>2}, chip_id=0x{x:0>4}, dies={d}, clusters={d}, active_cores={d}\n", .{
        p.gpu_generation, variant_ch, p.gpu_revision, p.chip_id, p.num_dies, p.num_clusters_total, p.activeCoreCount(),
    });
    std.debug.print("  clock / ts_hz  : {d} kHz / {d} Hz | max_cmds={d}, max_attachments={d}\n", .{
        p.max_frequency_khz, p.command_timestamp_frequency_hz, p.max_commands_per_submission, p.max_attachments,
    });
    std.debug.print("  features       : 0x{x} (SOFT_FAULTS={})\n", .{ p.features, p.hasSoftFaults() });
    std.debug.print("  host page size : {d} B (UAT={d} B) | MemAvailable={d:.2} GiB\n", .{
        capabilities.hostPageSize(), abi.UAT_PAGE_SIZE, @as(f64, @floatFromInt(mem_avail)) / (1024.0 * 1024.0 * 1024.0),
    });
    std.debug.print("  VA layout      : vm=[0x{x}..0x{x}) usc=[0x{x}..0x{x}) data=[0x{x}..0x{x}) kernel=[0x{x}..0x{x})\n", .{
        layout.vm.start, layout.vm.end, layout.usc.start, layout.usc.end,
        layout.data.start, layout.data.end, layout.kernel.start, layout.kernel.end,
    });

    const chip: agxbin.AgxChip = if (p.gpu_generation == 13)
        (if (p.gpu_variant == 'G') .g13g else .g13x)
    else
        (if (p.gpu_variant == 'G') .g14g else .g14x);
    const bundle = try agxbin.AgxBundle.parseAndValidate(GATE1_AGXBIN_G13X, .{
        .chip = chip,
        .has_soft_faults = p.hasSoftFaults(),
    });
    std.debug.print("  gate1 .agxbin  : OK ({d} kernels, crc32=0x{x:0>8}, chip={s})\n", .{
        bundle.kernelCount(), bundle.header.bundle_crc32, @tagName(bundle.chip()),
    });
}

fn runAddStage(
    allocator: std.mem.Allocator,
    dev: *agx_dev.AgxDevice,
    mod: *const agx_replay.AgxKernelModule,
    kern: agx_replay.LoadedKernel,
    label: []const u8,
    n: u32,
    enable_ts_start: bool,
) !void {
    const canary: u32 = 0xDEAD_BEEF;
    const lead_canaries: usize = 4; // 16 B aligned prefix canary
    const trail_canaries: usize = 4;
    const total_u32 = lead_canaries + n + trail_canaries;
    const byte_sz: u64 = @as(u64, total_u32) * 4;

    var buf_a = try dev.allocBuffer(byte_sz, false, false, true);
    defer dev.freeBuffer(&buf_a);
    var buf_b = try dev.allocBuffer(byte_sz, false, false, true);
    defer dev.freeBuffer(&buf_b);
    var buf_dst = try dev.allocBuffer(byte_sz, false, true, true);
    defer dev.freeBuffer(&buf_dst);

    const a_f32: [*]f32 = @ptrCast(@alignCast(buf_a.host_ptr.?));
    const b_f32: [*]f32 = @ptrCast(@alignCast(buf_b.host_ptr.?));
    const dst_u32: [*]u32 = @ptrCast(@alignCast(buf_dst.host_ptr.?));
    const dst_f32: [*]f32 = @ptrCast(@alignCast(buf_dst.host_ptr.?));

    for (0..total_u32) |i| {
        dst_u32[i] = canary;
    }
    for (0..n) |i| {
        a_f32[lead_canaries + i] = @as(f32, @floatFromInt(i)) * 0.25 - 1.5;
        b_f32[lead_canaries + i] = @as(f32, @floatFromInt(i % 97)) * 0.5 + 0.125;
    }

    const scale: f32 = 3.5;
    const wg_x = kern.entry.workgroup_size[0];
    const grid_x = (n + wg_x - 1) / wg_x;

    // Static bounds check (SOFT_FAULTS guard!)
    try cdm.validateGridBounds(.{ grid_x, 1, 1 }, kern.entry.workgroup_size, 1, 4, @as(u64, n) * 4, n);

    const kargs: AddF32Args = .{
        .a_addr = buf_a.gpu_va + lead_canaries * 4,
        .b_addr = buf_b.gpu_va + lead_canaries * 4,
        .dst_addr = buf_dst.gpu_va + lead_canaries * 4,
        .scale = scale,
        .n = n,
    };

    var graph = agx_replay.AgxReplayGraph.init(allocator);
    defer graph.deinit(dev);
    try graph.addDispatch(kern, .{ grid_x, 1, 1 }, std.mem.asBytes(&kargs), .g13x);
    try graph.compile(dev, mod, enable_ts_start);

    const timing = try graph.submitAndWait(dev, 5_000_000_000);
    capabilities.cpuLoadFence();

    // Verify prefix & suffix canaries untouched
    for (0..lead_canaries) |c| {
        if (dst_u32[c] != canary) return AgxCliError.CanaryCorrupted;
    }
    for (0..trail_canaries) |c| {
        if (dst_u32[lead_canaries + n + c] != canary) return AgxCliError.CanaryCorrupted;
    }

    // Exact CPU oracle comparison
    var max_err: f32 = 0.0;
    for (0..n) |i| {
        const expected = a_f32[lead_canaries + i] + b_f32[lead_canaries + i] + scale;
        const got = dst_f32[lead_canaries + i];
        const diff = @abs(got - expected);
        if (diff > max_err) max_err = diff;
        if (diff > 1e-6 or std.math.isNan(got)) {
            std.debug.print("  FAIL [{s}] idx={d}: got={d} expected={d}\n", .{ label, i, got, expected });
            return AgxCliError.OracleMismatch;
        }
    }

    if (timing.ts_end_ticks == 0) {
        std.debug.print("  FAIL [{s}]: ts_end_ticks == 0!\n", .{label});
        return AgxCliError.TimestampNotWritten;
    }
    if (enable_ts_start and (timing.ts_start_ticks == 0 or timing.ts_end_ticks < timing.ts_start_ticks)) {
        std.debug.print("  FAIL [{s}]: invalid ts_start={d} ts_end={d}\n", .{ label, timing.ts_start_ticks, timing.ts_end_ticks });
        return AgxCliError.TimestampNotWritten;
    }

    std.debug.print("  PASS [{s}] n={d} (grid={d}x{d}) | max_err={e:.2} | wall={d:.3} ms | gpu_ts={d:.3} ms (start={d}, end={d}) | canaries=OK\n", .{
        label, n, grid_x, wg_x, max_err,
        @as(f64, @floatFromInt(timing.wall_ns)) / 1e6,
        timing.gpu_ns / 1e6,
        timing.ts_start_ticks,
        timing.ts_end_ticks,
    });
}

pub fn cmdAgxLaunchTest(allocator: std.mem.Allocator, args: []const [:0]const u8) !void {
    const cfg = try parseCommonArgs(args);
    var dev = try agx_dev.AgxDevice.init(allocator, .{ .render_node = cfg.render_node, .uma_mb = cfg.uma_mb });
    errdefer dev.deinit();

    var mod = try agx_replay.AgxKernelModule.load(allocator, &dev, GATE1_AGXBIN_G13X);
    const kern = try mod.findKernel("add_f32");

    std.debug.print("tako AGX Gate 1 Launch Test (device=G{d}{c}, PRIORITY_LOW)\n", .{
        dev.probe.params.gpu_generation, @as(u8, @truncate(dev.probe.params.gpu_variant)),
    });

    // Progressive bring-up: 1 workgroup (ts_end only) -> full grid (ts_start + ts_end)
    try runAddStage(allocator, &dev, &mod, kern, "1-WG (ts_end)", 29, false);
    try runAddStage(allocator, &dev, &mod, kern, "1-WG (ts_start+end)", 29, true);
    try runAddStage(allocator, &dev, &mod, kern, "Full-Grid 256-WG", 8173, true);

    mod.deinit(&dev);
    try dev.deinitChecked();
    std.debug.print("  Teardown: active_allocs=0, active_syncobjs=0, live_binds=0 (CLEAN)\n", .{});
}

pub fn cmdAgxMembw(allocator: std.mem.Allocator, args: []const [:0]const u8) !void {
    const cfg = try parseCommonArgs(args);
    var single_mb: u64 = 0;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a: []const u8 = args[i];
        if (std.mem.eql(u8, a, "--mb") and i + 1 < args.len) {
            i += 1;
            single_mb = std.fmt.parseInt(u64, args[i], 10) catch return AgxCliError.InvalidCliArg;
        }
    }

    var dev = try agx_dev.AgxDevice.init(allocator, .{ .render_node = cfg.render_node, .uma_mb = cfg.uma_mb });
    errdefer dev.deinit();

    var mod = try agx_replay.AgxKernelModule.load(allocator, &dev, GATE1_AGXBIN_G13X);
    const kern = try mod.findKernel("membw_read");

    std.debug.print("tako AGX Gate 1 UMA Memory Bandwidth (bare-metal CDM + preamble + rodata + SMEM)\n", .{});

    // Step 1: 1 MiB exact XOR-oracle verification (proves preamble, rodata, SMEM reduction, and tail predicate!)
    {
        const verify_bytes: u64 = 1024 * 1024;
        const num_vec4: u32 = @intCast(verify_bytes / 16);
        const num_wgs: u32 = 64;
        var src = try dev.allocBuffer(verify_bytes, false, false, true);
        defer dev.freeBuffer(&src);
        var dst = try dev.allocBuffer(@as(u64, num_wgs) * 4, false, true, true);
        defer dev.freeBuffer(&dst);

        const src_u32: [*]u32 = @ptrCast(@alignCast(src.host_ptr.?));
        const dst_u32: [*]u32 = @ptrCast(@alignCast(dst.host_ptr.?));
        var cpu_xor: u32 = 0;
        for (0..(verify_bytes / 4)) |w| {
            const val: u32 = @truncate((w *% 2654435761) ^ 0xA5A5_5A5A);
            src_u32[w] = val;
            cpu_xor ^= val;
        }
        @memset(dst_u32[0..num_wgs], 0);

        const kargs: MembwReadArgs = .{
            .src_addr = src.gpu_va,
            .dst_addr = dst.gpu_va,
            .num_vec4 = num_vec4,
            .stride_vec4 = 1,
            .num_wgs = num_wgs,
        };
        var graph = agx_replay.AgxReplayGraph.init(allocator);
        defer graph.deinit(&dev);
        try graph.addDispatch(kern, .{ num_wgs, 1, 1 }, std.mem.asBytes(&kargs), .g13x);
        try graph.compile(&dev, &mod, true);
        const t = try graph.submitAndWait(&dev, 5_000_000_000);
        capabilities.cpuLoadFence();

        var gpu_xor: u32 = 0;
        for (0..num_wgs) |w| gpu_xor ^= dst_u32[w];
        if (gpu_xor != cpu_xor) {
            std.debug.print("  FAIL [membw XOR oracle]: gpu=0x{x:0>8} cpu=0x{x:0>8}\n", .{ gpu_xor, cpu_xor });
            return AgxCliError.OracleMismatch;
        }
        std.debug.print("  PASS [1 MiB XOR oracle]: checksum=0x{x:0>8} (exact match, gpu_ts={d:.3} ms)\n", .{
            gpu_xor, t.gpu_ns / 1e6,
        });
    }

    // Step 2: Bandwidth sweep
    const default_sizes = [_]u64{ 16, 64, 128, 256, 512 };
    const single_arr = [_]u64{single_mb};
    const sizes: []const u64 = if (single_mb > 0) &single_arr else &default_sizes;

    for (sizes) |mb| {
        const bytes: u64 = mb * 1024 * 1024;
        const num_vec4: u32 = @intCast(bytes / 16);
        const num_wgs: u32 = 4096;
        const iters: u32 = if (mb <= 32) 100 else if (mb <= 128) 40 else 20;

        var src = try dev.allocBuffer(bytes, false, false, false);
        defer dev.freeBuffer(&src);
        var dst = try dev.allocBuffer(@as(u64, num_wgs) * 4, false, true, true);
        defer dev.freeBuffer(&dst);

        // Touch pages sequentially (WC write-only, never read back)
        const src_p = src.host_ptr.?;
        var off: usize = 0;
        while (off < bytes) : (off += abi.UAT_PAGE_SIZE) {
            src_p[off] = @truncate(off >> 14);
        }

        const kargs: MembwReadArgs = .{
            .src_addr = src.gpu_va,
            .dst_addr = dst.gpu_va,
            .num_vec4 = num_vec4,
            .stride_vec4 = 1,
            .num_wgs = num_wgs,
        };

        // Chain `iters` dispatches in ONE single submit to amortize round-trip
        var graph = agx_replay.AgxReplayGraph.init(allocator);
        defer graph.deinit(&dev);
        for (0..iters) |it| {
            try graph.addDispatch(
                kern,
                .{ num_wgs, 1, 1 },
                std.mem.asBytes(&kargs),
                if (it + 1 < iters) .g13x else .none,
            );
        }
        try graph.compile(&dev, &mod, true);

        // Warmup GPU clocks
        for (0..4) |_| {
            _ = try graph.submitAndWait(&dev, 5_000_000_000);
        }

        var best_wall_gbps: f64 = 0;
        var best_gpu_gbps: f64 = 0;
        var sum_gpu_gbps: f64 = 0;
        const runs: usize = 5;
        const total_bytes: f64 = @as(f64, @floatFromInt(bytes)) * @as(f64, @floatFromInt(iters));

        for (0..runs) |_| {
            const t = try graph.submitAndWait(&dev, 5_000_000_000);
            const wall_gbps = total_bytes / @as(f64, @floatFromInt(t.wall_ns));
            const gpu_gbps = if (t.gpu_ns > 0.0) total_bytes / t.gpu_ns else 0.0;
            if (wall_gbps > best_wall_gbps) best_wall_gbps = wall_gbps;
            if (gpu_gbps > best_gpu_gbps) best_gpu_gbps = gpu_gbps;
            sum_gpu_gbps += gpu_gbps;
        }
        std.debug.print("  {d:3} MiB x {d:3} | wall_peak={d:6.1} GB/s | gpu_ts_peak={d:6.1} GB/s (mean={d:6.1} GB/s)\n", .{
            mb, iters, best_wall_gbps, best_gpu_gbps, sum_gpu_gbps / @as(f64, @floatFromInt(runs)),
        });
    }

    mod.deinit(&dev);
    try dev.deinitChecked();
    std.debug.print("  Teardown: active_allocs=0, active_syncobjs=0, live_binds=0 (CLEAN)\n", .{});
}

fn runChainStage(
    allocator: std.mem.Allocator,
    dev: *agx_dev.AgxDevice,
    mod: *const agx_replay.AgxKernelModule,
    kern: agx_replay.LoadedKernel,
    label: []const u8,
    n_dispatches: u32,
    barrier: agx_replay.BarrierKind,
    add_val: u32,
    require_exact: bool,
    iters: usize,
) !void {
    var buf = try dev.allocBuffer(abi.UAT_PAGE_SIZE, false, true, true);
    defer dev.freeBuffer(&buf);
    const val_ptr: *volatile u32 = @ptrCast(@alignCast(buf.host_ptr.?));

    const kargs: ChainStepArgs = .{
        .buf_addr = buf.gpu_va,
        .add_val = add_val,
    };

    var graph = agx_replay.AgxReplayGraph.init(allocator);
    defer graph.deinit(dev);
    for (0..n_dispatches) |d| {
        try graph.addDispatch(
            kern,
            .{ 1, 1, 1 },
            std.mem.asBytes(&kargs),
            if (d + 1 < n_dispatches) barrier else .none,
        );
    }
    try graph.compile(dev, mod, true);

    // Warmup
    for (0..3) |_| {
        val_ptr.* = 0;
        _ = try graph.submitAndWait(dev, 5_000_000_000);
    }

    var min_wall_ms: f64 = 1e9;
    var sum_wall_ms: f64 = 0.0;
    var min_gpu_ms: f64 = 1e9;
    var sum_gpu_ms: f64 = 0.0;
    var last_val: u32 = 0;
    const init_val: u32 = 42;
    const expected: u32 = init_val + n_dispatches * add_val;

    for (0..iters) |_| {
        val_ptr.* = init_val;
        capabilities.cpuStoreFence();
        const t = try graph.submitAndWait(dev, 5_000_000_000);
        capabilities.cpuLoadFence();
        last_val = val_ptr.*;
        if (require_exact and last_val != expected) {
            std.debug.print("  FAIL [{s}]: got={d} expected={d}\n", .{ label, last_val, expected });
            return AgxCliError.OracleMismatch;
        }
        const wms = @as(f64, @floatFromInt(t.wall_ns)) / 1e6;
        const gms = t.gpu_ns / 1e6;
        if (wms < min_wall_ms) min_wall_ms = wms;
        if (gms < min_gpu_ms) min_gpu_ms = gms;
        sum_wall_ms += wms;
        sum_gpu_ms += gms;
    }

    const mean_wall = sum_wall_ms / @as(f64, @floatFromInt(iters));
    const mean_gpu = sum_gpu_ms / @as(f64, @floatFromInt(iters));
    std.debug.print("  {s:28} | n={d:4} | val={d}/{d} ({s}) | wall={d:.3}/{d:.3} ms | gpu_ts={d:.3}/{d:.3} ms ({d:.3} us/disp)\n", .{
        label,
        n_dispatches,
        last_val,
        expected,
        if (last_val == expected) "EXACT" else "DRIFT",
        min_wall_ms,
        mean_wall,
        min_gpu_ms,
        mean_gpu,
        (mean_gpu * 1000.0) / @as(f64, @floatFromInt(n_dispatches)),
    });
}

pub fn cmdAgxChainBench(allocator: std.mem.Allocator, args: []const [:0]const u8) !void {
    const cfg = try parseCommonArgs(args);
    var dev = try agx_dev.AgxDevice.init(allocator, .{ .render_node = cfg.render_node, .uma_mb = cfg.uma_mb });
    errdefer dev.deinit();

    var mod = try agx_replay.AgxKernelModule.load(allocator, &dev, GATE1_AGXBIN_G13X);
    const kern = try mod.findKernel("chain_step");

    std.debug.print("tako AGX Gate 1 Single-Submit AgxReplayGraph Chain Bench (1 GHz FW timestamps)\n", .{});
    // Progressive: 10 dependent -> 1000 dependent G13X -> 1000 USC-only -> 1000 unbarriered -> 1 baseline
    try runChainStage(allocator, &dev, &mod, kern, "1 disp baseline", 1, .none, 1, true, 20);
    try runChainStage(allocator, &dev, &mod, kern, "10 dep (G13X 0x17f)", 10, .g13x, 1, true, 10);
    try runChainStage(allocator, &dev, &mod, kern, "1000 dep (G13X 0x17f)", 1000, .g13x, 1, true, 20);
    try runChainStage(allocator, &dev, &mod, kern, "1000 dep (USC 0x008)", 1000, .usc_only, 1, false, 20);
    try runChainStage(allocator, &dev, &mod, kern, "1000 unbarriered (add=0)", 1000, .none, 0, true, 20);

    mod.deinit(&dev);
    try dev.deinitChecked();
    std.debug.print("  Teardown: active_allocs=0, active_syncobjs=0, live_binds=0 (CLEAN)\n", .{});
}

pub fn cmdAgxM5KernelTest(allocator: std.mem.Allocator, args: []const [:0]const u8) !void {
    const common = try parseCommonArgs(args);
    try agx_m5_test.cmdAgxM5KernelTest(allocator, common.render_node, common.uma_mb);
}

pub fn cmdAgxM5Bench(allocator: std.mem.Allocator, args: []const [:0]const u8) !void {
    const common = try parseCommonArgs(args);
    var dvfs_only = false;
    for (args) |a| {
        if (std.mem.eql(u8, a, "--dvfs")) dvfs_only = true;
    }
    if (dvfs_only) {
        try agx_m5_test.cmdAgxDvfsProbe(allocator, common.render_node, common.uma_mb);
        return;
    }
    try agx_m5_test.cmdAgxM5Bench(allocator, common.render_node, common.uma_mb);
}

pub fn cmdAgxM5MtpTest(allocator: std.mem.Allocator, args: []const [:0]const u8) !void {
    var render_node: ?[]const u8 = null;
    var model_dir: []const u8 = "";
    var uma_mb: u64 = 0;
    var n_gen: usize = 64;
    var swap_eh: bool = false;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--render") and i + 1 < args.len) {
            i += 1;
            render_node = args[i];
        } else if (std.mem.eql(u8, a, "--uma-mb") and i + 1 < args.len) {
            i += 1;
            uma_mb = try std.fmt.parseInt(u64, args[i], 10);
        } else if ((std.mem.eql(u8, a, "--tokens") or std.mem.eql(u8, a, "-n")) and i + 1 < args.len) {
            i += 1;
            n_gen = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, a, "--swap-eh")) {
            swap_eh = true;
        } else if (!std.mem.startsWith(u8, a, "--") and model_dir.len == 0) {
            model_dir = a;
        }
    }
    if (model_dir.len == 0) return error.MissingModelPath;
    try agx_m5_test.cmdAgxM5MtpTest(allocator, model_dir, render_node, uma_mb, n_gen, swap_eh);
}

pub fn cmdAgxMistral5Gen(allocator: std.mem.Allocator, args: []const [:0]const u8) !void {
    var render_node: ?[]const u8 = null;
    var model_dir: []const u8 = "/data/models/mistral5-nano-95b-a7b";
    var prompt: []const u8 = "Kerro lyhyesti suomeksi, mikä on Apple M1 Ultra.";
    var max_tokens: usize = 64;
    var max_ctx: u32 = 8192;
    var uma_mb: u64 = 0;
    var fp8_dense: bool = true;
    var all_barriers: bool = false;
    var ane_prefill: bool = false;
    var ane_fault_mi: ?usize = null;
    var ane_fault_stage: mistral5_agx.Mistral5Agx.AneFaultStage = .w1;
    var raw_mode: bool = false;
    var effort: m5_tpl.MistralEffort = .low;
    var temperature: f32 = 0.0;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a: []const u8 = args[i];
        if (std.mem.eql(u8, a, "--render-node") and i + 1 < args.len) {
            i += 1;
            render_node = args[i];
        } else if (std.mem.eql(u8, a, "--model") and i + 1 < args.len) {
            i += 1;
            model_dir = args[i];
        } else if (std.mem.eql(u8, a, "--prompt") and i + 1 < args.len) {
            i += 1;
            prompt = args[i];
        } else if (std.mem.eql(u8, a, "--max-tokens") and i + 1 < args.len) {
            i += 1;
            max_tokens = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, a, "--max-ctx") and i + 1 < args.len) {
            i += 1;
            max_ctx = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, a, "--uma-mb") and i + 1 < args.len) {
            i += 1;
            uma_mb = try std.fmt.parseInt(u64, args[i], 10);
        } else if (std.mem.eql(u8, a, "--no-fp8-dense")) {
            fp8_dense = false;
        } else if (std.mem.eql(u8, a, "--all-barriers")) {
            all_barriers = true;
        } else if (std.mem.eql(u8, a, "--ane-prefill")) {
            ane_prefill = true;
        } else if (std.mem.eql(u8, a, "--ane-fault-mi") and i + 1 < args.len) {
            i += 1;
            ane_fault_mi = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, a, "--ane-fault-stage") and i + 1 < args.len) {
            i += 1;
            if (std.mem.eql(u8, args[i], "gdp")) {
                ane_fault_stage = .gdp;
            } else if (std.mem.eql(u8, args[i], "w1")) {
                ane_fault_stage = .w1;
            } else if (std.mem.eql(u8, args[i], "wo")) {
                ane_fault_stage = .wo;
            } else if (std.mem.eql(u8, args[i], "sh")) {
                ane_fault_stage = .sh;
            } else {
                std.debug.print("unknown --ane-fault-stage: {s} (expected gdp|w1|wo|sh)\n", .{args[i]});
                return AgxCliError.InvalidCliArg;
            }
        } else if (std.mem.eql(u8, a, "--raw")) {
            raw_mode = true;
        } else if (std.mem.eql(u8, a, "--effort") and i + 1 < args.len) {
            i += 1;
            effort = try m5_tpl.MistralEffort.parse(args[i]);
        } else if (std.mem.eql(u8, a, "--temp") and i + 1 < args.len) {
            i += 1;
            temperature = try std.fmt.parseFloat(f32, args[i]);
        } else {
            std.debug.print("unknown flag: {s}\n", .{a});
            return AgxCliError.InvalidCliArg;
        }
    }

    std.debug.print("Loading Tekken v15 tokenizer from {s}...\n", .{model_dir});
    var tokenizer = try tok_mod.Tokenizer.initFromDir(allocator, model_dir);
    defer tokenizer.deinit();
    if (tokenizer.vocab_size != mistral5_agx.VOCAB) {
        std.debug.print("Mistral 5 tokenizer vocab_size mismatch: got {d}, expected {d}\n", .{ tokenizer.vocab_size, mistral5_agx.VOCAB });
        return error.TokenizerVocabMismatch;
    }

    const prompt_ids: []u32 = if (raw_mode)
        try tokenizer.encode(allocator, prompt, true)
    else blk: {
        var ids: std.ArrayList(u32) = .empty;
        errdefer ids.deinit(allocator);
        try ids.append(allocator, tok_mod.TEKKEN_BOS);
        try ids.append(allocator, tok_mod.TEKKEN_MODEL_SETTINGS);
        var cfg_buf: [64]u8 = undefined;
        const cfg_str = try std.fmt.bufPrint(&cfg_buf, "{{\"reasoning_effort\": \"{s}\"}}", .{effort.str()});
        try tokenizer.encodeAppend(cfg_str, false, &ids, allocator);
        try ids.append(allocator, tok_mod.TEKKEN_MODEL_SETTINGS_END);
        try ids.append(allocator, tok_mod.TEKKEN_INST);
        try tokenizer.encodeAppend(prompt, false, &ids, allocator);
        try ids.append(allocator, tok_mod.TEKKEN_INST_END);
        break :blk try ids.toOwnedSlice(allocator);
    };
    defer allocator.free(prompt_ids);

    var dev = try agx_dev.AgxDevice.init(allocator, .{
        .render_node = render_node,
        .uma_mb = uma_mb,
    });
    errdefer dev.deinit();
    std.debug.print("AGX ready: {s} (chip={s}, cores={d}, uma_budget={d} MiB)\n", .{
        dev.probe.path(),
        @tagName(dev.chip),
        dev.probe.params.activeCoreCount(),
        dev.uma_budget_bytes / (1024 * 1024),
    });

    {
        var model = try mistral5_agx.Mistral5Agx.init(allocator, &dev, model_dir, .{
            .max_ctx = max_ctx,
            .fp8_dense = fp8_dense,
            .all_barriers = all_barriers,
            .ane_prefill = ane_prefill,
        });
        model.ane_inject_fault_mi = ane_fault_mi;
        model.ane_inject_fault_stage = ane_fault_stage;
        defer {
            model.deinitChecked() catch |e| {
                std.debug.print("Mistral5Agx teardown error: {}\n", .{e});
            };
        }

        const samp_cfg: ?sampler.SampleConfig = if (temperature > 0.0) .{
            .temperature = temperature,
            .top_p = 0.95,
            .top_k = 40,
        } else null;
        var rng = std.Random.Xoshiro256.init(0x5A17_0005);

        const pf = try model.prefillTokens(prompt_ids, samp_cfg, &rng, null);
        const pf_ms = @as(f64, @floatFromInt(pf.elapsed_ns)) / 1e6;
        const pf_tps = @as(f64, @floatFromInt(prompt_ids.len)) / (@as(f64, @floatFromInt(@max(pf.elapsed_ns, 1))) / 1e9);
        std.debug.print("\nPrefill: {d} tok in {d:.1} ms ({d:.1} tok/s), first_tok={d}\n", .{
            prompt_ids.len,
            pf_ms,
            pf_tps,
            pf.token_id,
        });

        std.debug.print("--- OUTPUT ---\n", .{});
        var cur = pf.token_id;
        var gen_count: usize = 0;
        var dec_steps: usize = 0;
        var decode_ns: u64 = 0;

        while (gen_count < max_tokens) {
            if (cur == mistral5_agx.EOS_TOKEN_ID) break;
            const piece = tokenizer.tokenBytes(cur);
            if (piece.len > 0) std.debug.print("{s}", .{piece});
            gen_count += 1;
            if (gen_count >= max_tokens) break;

            const st = try model.decodeOne(cur, samp_cfg, &rng, null);
            dec_steps += 1;
            decode_ns += st.elapsed_ns;
            cur = st.token_id;
        }
        std.debug.print("\n--- END ---\n", .{});

        const dec_ms = @as(f64, @floatFromInt(decode_ns)) / 1e6;
        const dec_tps = if (dec_steps > 0 and decode_ns > 0)
            @as(f64, @floatFromInt(dec_steps)) / (@as(f64, @floatFromInt(decode_ns)) / 1e9)
        else
            0.0;
        std.debug.print("Decode: {d} tok in {d:.1} ms ({d:.2} tok/s) | UMA allocated={d} MiB\n", .{
            dec_steps,
            dec_ms,
            dec_tps,
            dev.uma_allocated_bytes / (1024 * 1024),
        });
        const ast = model.aneStats();
        if (ast.requested) {
            const c_f: f64 = @floatFromInt(@max(ast.chunks_executed, 1));
            std.debug.print(
                "ANE Prefill: active={} quarantined={} chunks={d} max|x|={d:.3} max|y|={d:.3} nf={d} ane_mib={d} active_bos={d}\n",
                .{
                    ast.active,
                    ast.quarantined,
                    ast.chunks_executed,
                    ast.max_abs_x,
                    ast.max_abs_y,
                    ast.total_non_finite,
                    ast.ane_bytes / (1024 * 1024),
                    ast.active_bos,
                },
            );
            std.debug.print(
                "ANE Phase ms/chunk: open={d:.1} gdp_split={d:.1} (ane={d:.1}) w1_tot={d:.1} (ane={d:.1}) mid={d:.1} w2_tot={d:.1} (ane={d:.1}) post={d:.1}\n",
                .{
                    @as(f64, @floatFromInt(ast.prof_open_ns)) / (1e6 * c_f),
                    @as(f64, @floatFromInt(ast.prof_gdp_split_ns)) / (1e6 * c_f),
                    @as(f64, @floatFromInt(ast.prof_gdp_ane_ns)) / (1e6 * c_f),
                    @as(f64, @floatFromInt(ast.prof_w1_total_ns)) / (1e6 * c_f),
                    @as(f64, @floatFromInt(ast.prof_w1_ane_ns)) / (1e6 * c_f),
                    @as(f64, @floatFromInt(ast.prof_mid_ns)) / (1e6 * c_f),
                    @as(f64, @floatFromInt(ast.prof_w2_total_ns)) / (1e6 * c_f),
                    @as(f64, @floatFromInt(ast.prof_w2_ane_ns)) / (1e6 * c_f),
                    @as(f64, @floatFromInt(ast.prof_post_ns)) / (1e6 * c_f),
                },
            );
        }
    }

    try dev.deinitChecked();
    std.debug.print("AGX teardown: active_allocs=0, active_syncobjs=0, live_binds=0 (CLEAN)\n", .{});
}

/// Gate 1/2 bare-metal Qwen4-35B-A3B inference, S=2 MTP & snapshot parity verifier on Apple AGX.
pub fn cmdAgxQwen4Gen(allocator: std.mem.Allocator, args: []const [:0]const u8) !void {
    var model_dir: ?[]const u8 = null;
    var render_node: ?[]const u8 = null;
    var prompt: []const u8 = "What is 2 + 2? Answer in one short sentence.";
    var max_tokens: usize = 64;
    var max_ctx: u32 = 8192;
    var uma_mb: u64 = 48000;
    var use_mtp: bool = false;
    var check_parity: bool = false;
    var do_profile: bool = false;
    var enable_ane: bool = false;
    var ane_fault_at: u64 = 0;
    var repeat_prompt: usize = 1;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a: []const u8 = args[i];
        if (std.mem.eql(u8, a, "--model") and i + 1 < args.len) {
            i += 1;
            model_dir = args[i];
        } else if (std.mem.eql(u8, a, "--render") and i + 1 < args.len) {
            i += 1;
            render_node = args[i];
        } else if (std.mem.eql(u8, a, "--prompt") and i + 1 < args.len) {
            i += 1;
            prompt = args[i];
        } else if (std.mem.eql(u8, a, "--max-tokens") and i + 1 < args.len) {
            i += 1;
            max_tokens = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, a, "--max-ctx") and i + 1 < args.len) {
            i += 1;
            max_ctx = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, a, "--uma-mb") and i + 1 < args.len) {
            i += 1;
            uma_mb = try std.fmt.parseInt(u64, args[i], 10);
        } else if (std.mem.eql(u8, a, "--repeat") and i + 1 < args.len) {
            i += 1;
            repeat_prompt = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, a, "--mtp")) {
            use_mtp = true;
        } else if (std.mem.eql(u8, a, "--ane-prefill")) {
            enable_ane = true;
        } else if (std.mem.eql(u8, a, "--ane-fault-at") and i + 1 < args.len) {
            i += 1;
            ane_fault_at = try std.fmt.parseInt(u64, args[i], 10);
            enable_ane = true;
        } else if (std.mem.eql(u8, a, "--parity")) {
            check_parity = true;
            use_mtp = true;
        } else if (std.mem.eql(u8, a, "--profile")) {
            do_profile = true;
            use_mtp = true;
        } else if (model_dir == null and !std.mem.startsWith(u8, a, "--")) {
            model_dir = a;
        }
    }

    const dir = model_dir orelse {
        std.debug.print("Usage: tako agx-qwen4-gen --model <dir> [--prompt <text>] [--max-tokens N] [--max-ctx N] [--uma-mb N] [--mtp] [--parity] [--repeat N]\n", .{});
        return error.InvalidArg;
    };

    var tok = try tok_mod.Tokenizer.initFromDir(allocator, dir);
    defer tok.deinit();

    var prompt_buf: std.ArrayListUnmanaged(u8) = .empty;
    defer prompt_buf.deinit(allocator);
    for (0..@max(repeat_prompt, 1)) |ri| {
        if (ri > 0) try prompt_buf.append(allocator, '\n');
        try prompt_buf.appendSlice(allocator, prompt);
    }

    const formatted = try std.fmt.allocPrint(
        allocator,
        "<|im_start|>user\n{s}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        .{prompt_buf.items},
    );
    defer allocator.free(formatted);
    const prompt_ids = try tok.encode(allocator, formatted, true);
    defer allocator.free(prompt_ids);

    var dev = try agx_dev.AgxDevice.init(allocator, .{
        .render_node = render_node,
        .uma_mb = uma_mb,
    });
    errdefer dev.deinit();
    std.debug.print("AGX ready: {s} (chip={s}, cores={d}, uma_budget={d} MiB)\n", .{
        dev.probe.path(),
        @tagName(dev.chip),
        dev.probe.params.activeCoreCount(),
        dev.uma_budget_bytes / (1024 * 1024),
    });

    {
        const t_load0 = agx_dev.clockMonotonicNs();
        var model = try qwen4_agx.Qwen4Agx.init(allocator, &dev, dir, .{
            .max_ctx = max_ctx,
            .load_mtp = use_mtp or check_parity,
            .enable_ane_prefill = enable_ane,
        });
        defer {
            model.deinitChecked() catch |e| {
                std.debug.print("Qwen4Agx teardown error: {}\n", .{e});
            };
        }
        if (ane_fault_at != 0) model.setAneFaultInjectAt(ane_fault_at);
        const load_s = @as(f64, @floatFromInt(agx_dev.clockMonotonicNs() - t_load0)) / 1e9;
        std.debug.print("Qwen4Agx loaded in {d:.2} s | weights={d} MiB | UMA total={d} MiB | mtp={} | ane={}\n", .{
            load_s,
            model.wstore.totalBytes() / (1024 * 1024),
            dev.uma_allocated_bytes / (1024 * 1024),
            model.mtp != null,
            model.isAnePrefillActive(),
        });

        if (do_profile) {
            try model.profileBreakdown();
            return;
        }

        var s1_out: std.ArrayListUnmanaged(u32) = .empty;
        defer s1_out.deinit(allocator);

        if (!use_mtp or check_parity) {
            const t0 = agx_dev.clockMonotonicNs();
            const pf = try model.prefillBatch(prompt_ids, true);
            const pf_ns = agx_dev.clockMonotonicNs() - t0;
            std.debug.print("S=1 Prefill: {d} tok in {d:.1} ms ({d:.1} tok/s), first_tok={d} (max_logit={d:.3})\n", .{
                prompt_ids.len,
                @as(f64, @floatFromInt(pf_ns)) / 1e6,
                @as(f64, @floatFromInt(prompt_ids.len)) / (@as(f64, @floatFromInt(@max(pf_ns, 1))) / 1e9),
                pf.next_tok,
                pf.max_logit,
            });

            var cur = pf.next_tok;
            const td0 = agx_dev.clockMonotonicNs();
            var steps: usize = 0;
            std.debug.print("--- S=1 OUTPUT ---\n", .{});
            while (s1_out.items.len < max_tokens) {
                if (cur == qwen4_agx.EOS_TOKEN_ID) break;
                try s1_out.append(allocator, cur);
                const piece = tok.tokenBytes(cur);
                if (piece.len > 0) std.debug.print("{s}", .{piece});
                if (s1_out.items.len >= max_tokens) break;
                const st = try model.stepOne(cur);
                steps += 1;
                cur = st.next_tok;
            }
            const td_ns = agx_dev.clockMonotonicNs() - td0;
            std.debug.print("\n--- END ---\nS=1 Decode: {d} tok in {d:.1} ms ({d:.2} tok/s)\n", .{
                steps,
                @as(f64, @floatFromInt(td_ns)) / 1e6,
                if (steps > 0 and td_ns > 0) @as(f64, @floatFromInt(steps)) / (@as(f64, @floatFromInt(td_ns)) / 1e9) else 0.0,
            });
        }

        if (use_mtp) {
            model.resetCache();
            const t0 = agx_dev.clockMonotonicNs();
            const pf = try model.prefillForMtp(prompt_ids);
            const pf_ns = agx_dev.clockMonotonicNs() - t0;
            std.debug.print("MTP Prefill: {d} tok in {d:.1} ms ({d:.1} tok/s), first_tok={d} (max_logit={d:.3})\n", .{
                prompt_ids.len,
                @as(f64, @floatFromInt(pf_ns)) / 1e6,
                @as(f64, @floatFromInt(prompt_ids.len)) / (@as(f64, @floatFromInt(@max(pf_ns, 1))) / 1e9),
                pf.next_tok,
                pf.max_logit,
            });

            // Capture snapshot right after prefill to test snapshot round-trip if --parity!
            var snap_opt: ?qwen4_agx.AgxQwen4PrefixSnapshot = if (check_parity)
                try model.captureAgxPrefixSnapshot(allocator, prompt_ids, true)
            else
                null;
            defer if (snap_opt) |*s| s.deinit(allocator);

            var mtp_out: std.ArrayListUnmanaged(u32) = .empty;
            defer mtp_out.deinit(allocator);
            var cur = pf.next_tok;
            var draft = try model.mtpDraftInitial(cur);
            var accepts: usize = 0;
            var rounds: usize = 0;

            const td0 = agx_dev.clockMonotonicNs();
            if (!check_parity) std.debug.print("--- MTP OUTPUT ---\n", .{});
            while (mtp_out.items.len < max_tokens) {
                if (cur == qwen4_agx.EOS_TOKEN_ID) break;
                try mtp_out.append(allocator, cur);
                if (!check_parity) {
                    const piece = tok.tokenBytes(cur);
                    if (piece.len > 0) std.debug.print("{s}", .{piece});
                }
                if (mtp_out.items.len >= max_tokens) break;

                const pos0 = model.pos;
                const vr = try model.stepVerifyAndDraft(cur, draft);
                rounds += 1;
                if (vr.tok0 == draft) {
                    accepts += 1;
                    model.commitFastAccept(pos0);
                    if (draft == qwen4_agx.EOS_TOKEN_ID) break;
                    try mtp_out.append(allocator, draft);
                    if (!check_parity) {
                        const piece = tok.tokenBytes(draft);
                        if (piece.len > 0) std.debug.print("{s}", .{piece});
                    }
                    cur = vr.tok1;
                    draft = vr.spec_next_draft;
                } else {
                    const need_more = (mtp_out.items.len + 1 < max_tokens and vr.tok0 != qwen4_agx.EOS_TOKEN_ID);
                    const next_d = try model.mtpRollbackAndDraft(pos0, vr.tok0, need_more);
                    cur = vr.tok0;
                    draft = next_d;
                }
            }
            const td_ns = agx_dev.clockMonotonicNs() - td0;
            const gen_n = if (mtp_out.items.len > 1) mtp_out.items.len - 1 else 0;
            std.debug.print("\nMTP Decode: {d} tok in {d:.1} ms ({d:.2} tok/s, acc={d}/{d} = {d:.1}%)\n", .{
                gen_n,
                @as(f64, @floatFromInt(td_ns)) / 1e6,
                if (gen_n > 0 and td_ns > 0) @as(f64, @floatFromInt(gen_n)) / (@as(f64, @floatFromInt(td_ns)) / 1e9) else 0.0,
                accepts,
                rounds,
                if (rounds > 0) 100.0 * @as(f64, @floatFromInt(accepts)) / @as(f64, @floatFromInt(rounds)) else 0.0,
            });

            if (check_parity) {
                var mismatches: usize = 0;
                const n_cmp = @min(s1_out.items.len, mtp_out.items.len);
                for (0..n_cmp) |idx| {
                    if (s1_out.items[idx] != mtp_out.items[idx]) {
                        std.debug.print("MTP PARITY MISMATCH at idx={d}: s1={d} mtp={d}\n", .{ idx, s1_out.items[idx], mtp_out.items[idx] });
                        mismatches += 1;
                    }
                }
                if (s1_out.items.len != mtp_out.items.len) {
                    std.debug.print("MTP LENGTH MISMATCH: s1={d} mtp={d}\n", .{ s1_out.items.len, mtp_out.items.len });
                    mismatches += 1;
                }

                // Also verify restoreAgxPrefixSnapshot -> continue matches S=1!
                model.resetCache();
                try model.restoreAgxPrefixSnapshot(&snap_opt.?);
                var r_tok = pf.next_tok;
                var snap_mismatches: usize = 0;
                const check_k = @min(@as(usize, 16), s1_out.items.len);
                for (0..check_k) |idx| {
                    if (r_tok != s1_out.items[idx]) {
                        std.debug.print("SNAPSHOT PARITY MISMATCH at idx={d}: s1={d} snap={d}\n", .{ idx, s1_out.items[idx], r_tok });
                        snap_mismatches += 1;
                    }
                    if (idx + 1 < check_k) {
                        const st = try model.stepOne(r_tok);
                        r_tok = st.next_tok;
                    }
                }
                std.debug.print("PARITY CHECK: mtp_mismatches={d}/{d} snap_mismatches={d}/{d} snap_mib={d:.1}\n", .{
                    mismatches,
                    n_cmp,
                    snap_mismatches,
                    check_k,
                    @as(f64, @floatFromInt(snap_opt.?.byteSize())) / (1024.0 * 1024.0),
                });
                if (mismatches != 0 or snap_mismatches != 0) return error.ParityMismatch;
            }
        }
    }

    try dev.deinitChecked();
    std.debug.print("AGX teardown: active_allocs=0, active_syncobjs=0, live_binds=0 (CLEAN)\n", .{});
}

// ---------------------------------------------------------------------------
// Offline unit test: validates real embedded gate1_g13x.agxbin on ALL hosts!
// ---------------------------------------------------------------------------

test "Embedded gate1_g13x.agxbin passes full offline validation and kernel metadata checks" {
    const bundle = try agxbin.AgxBundle.parseAndValidate(GATE1_AGXBIN_G13X, .{
        .chip = .g13x,
        .has_soft_faults = true,
    });
    try std.testing.expectEqual(@as(usize, 3), bundle.kernelCount());

    const k_add = try bundle.findKernel("add_f32");
    try std.testing.expectEqual(@as(u32, 32), k_add.entry.workgroup_size[0]);
    try std.testing.expectEqual(@as(u16, 16), k_add.entry.arg_halfs);
    try std.testing.expect(!k_add.entry.hasPreamble());

    const k_chain = try bundle.findKernel("chain_step");
    try std.testing.expectEqual(@as(u32, 32), k_chain.entry.workgroup_size[0]);
    try std.testing.expect(k_chain.entry.binary_size > 0 and (k_chain.entry.binary_size & 1) == 0);

    const k_membw = try bundle.findKernel("membw_read");
    try std.testing.expectEqual(@as(u32, 256), k_membw.entry.workgroup_size[0]);
    try std.testing.expectEqual(@as(u32, 1024), k_membw.entry.local_size_bytes);
    try std.testing.expect(k_membw.entry.hasPreamble());
    try std.testing.expect(k_membw.entry.nr_preamble_gprs > 0);
    try std.testing.expect(k_membw.entry.rodata_size_16 > 0);
}
