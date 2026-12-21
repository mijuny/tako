//! Bare-Metal Apple AGX Gate 1 bring-up & micro-benchmark commands:
//!   - `agx-probe`:       Query-only DRM/Asahi hardware probe + offline .agxbin check
//!   - `agx-launch-test`: Progressive 1-WG -> full-grid `add_f32` CPU-oracle + canary + timestamp check
//!   - `agx-membw`:       128-bit `membw_read` (preamble + rodata + SMEM) XOR-oracle + UMA BW sweep
//!   - `agx-chain-bench`: 10 -> 1,000 dependent `chain_step` single-submit `AgxReplayGraph` benchmark

const std = @import("std");
const capabilities = @import("../hal/capabilities.zig");
const abi = @import("../hal/apple/asahi_abi.zig");
const agxbin = @import("../hal/apple/agxbin.zig");
const cdm = @import("../hal/apple/cdm.zig");
const agx_dev = @import("../hal/apple/agx_device.zig");
const agx_replay = @import("../hal/apple/replay.zig");

const GATE1_AGXBIN_G13X = @embedFile("../kernels/apple/agxbin/gate1_g13x.agxbin");

const AddF32Args = extern struct { a_addr: u64, b_addr: u64, dst_addr: u64, scale: f32, n: u32 };
const ChainStepArgs = extern struct { buf_addr: u64, add_val: u32, pad0: u32 = 0 };
const MembwReadArgs = extern struct { src_addr: u64, dst_addr: u64, num_vec4: u32, stride_vec4: u32, num_wgs: u32, pad0: u32 = 0 };

pub const AgxCliError = error{
    OracleMismatch,
    CanaryCorrupted,
    TimestampNotWritten,
    InvalidCliArg,
};

pub const CommonArgs = struct {
    render_node: ?[]const u8 = null,
    uma_mb: u64 = 0,
};

pub fn parseCommonArgs(args: []const [:0]const u8) !CommonArgs {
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

    std.debug.print(
        "tako Apple AGX Bare-Metal Probe (query-only, zero libvulkan/libdrm/libc)\n" ++
            "  render node    : {s} (driver={s} v{d}.{d}.{d})\n" ++
            "  GPU            : G{d}{c} rev 0x{x:0>2}, chip_id=0x{x:0>4}, dies={d}, clusters={d}, active_cores={d}\n" ++
            "  clock / ts_hz  : {d} kHz / {d} Hz | max_cmds={d}, max_attachments={d}\n" ++
            "  features       : 0x{x} (SOFT_FAULTS={})\n" ++
            "  host page size : {d} B (UAT={d} B) | MemAvailable={d:.2} GiB\n" ++
            "  VA layout      : vm=[0x{x}..0x{x}) usc=[0x{x}..0x{x}) data=[0x{x}..0x{x}) kernel=[0x{x}..0x{x})\n",
        .{
            info.path(),                                                     info.driverName(),   info.drm_major,      info.drm_minor,                   info.drm_patch,
            p.gpu_generation,                                                variant_ch,          p.gpu_revision,      p.chip_id,                        p.num_dies,
            p.num_clusters_total,                                            p.activeCoreCount(), p.max_frequency_khz, p.command_timestamp_frequency_hz, p.max_commands_per_submission,
            p.max_attachments,                                               p.features,          p.hasSoftFaults(),   capabilities.hostPageSize(),      abi.UAT_PAGE_SIZE,
            @as(f64, @floatFromInt(mem_avail)) / (1024.0 * 1024.0 * 1024.0), layout.vm.start,     layout.vm.end,       layout.usc.start,                 layout.usc.end,
            layout.data.start,                                               layout.data.end,     layout.kernel.start, layout.kernel.end,
        },
    );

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
    const pad: usize = 4; // 16 B aligned prefix & suffix canary
    const total_u32 = pad + n + pad;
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

    @memset(dst_u32[0..total_u32], canary);
    for (0..n) |i| {
        a_f32[pad + i] = @as(f32, @floatFromInt(i)) * 0.25 - 1.5;
        b_f32[pad + i] = @as(f32, @floatFromInt(i % 97)) * 0.5 + 0.125;
    }

    const scale: f32 = 3.5;
    const wg_x = kern.entry.workgroup_size[0];
    const grid_x = (n + wg_x - 1) / wg_x;
    try cdm.validateGridBounds(.{ grid_x, 1, 1 }, kern.entry.workgroup_size, 1, 4, @as(u64, n) * 4, n);

    var graph = agx_replay.AgxReplayGraph.init(allocator);
    defer graph.deinit(dev);
    try graph.dispatch(kern, .{ grid_x, 1, 1 }, AddF32Args{
        .a_addr = buf_a.gpu_va + pad * 4,
        .b_addr = buf_b.gpu_va + pad * 4,
        .dst_addr = buf_dst.gpu_va + pad * 4,
        .scale = scale,
        .n = n,
    }, .g13x);
    try graph.compile(dev, mod, enable_ts_start);

    const timing = try graph.submitAndWait(dev, 5_000_000_000);
    capabilities.cpuLoadFence();

    for (0..pad) |c| {
        if (dst_u32[c] != canary or dst_u32[pad + n + c] != canary) return AgxCliError.CanaryCorrupted;
    }

    var max_err: f32 = 0.0;
    for (0..n) |i| {
        const expected = a_f32[pad + i] + b_f32[pad + i] + scale;
        const got = dst_f32[pad + i];
        const diff = @abs(got - expected);
        max_err = @max(max_err, diff);
        if (diff > 1e-6 or std.math.isNan(got)) {
            std.debug.print("  FAIL [{s}] idx={d}: got={d} expected={d}\n", .{ label, i, got, expected });
            return AgxCliError.OracleMismatch;
        }
    }

    if (timing.ts_end_ticks == 0 or (enable_ts_start and (timing.ts_start_ticks == 0 or timing.ts_end_ticks < timing.ts_start_ticks))) {
        std.debug.print("  FAIL [{s}]: invalid ts_start={d} ts_end={d}\n", .{ label, timing.ts_start_ticks, timing.ts_end_ticks });
        return AgxCliError.TimestampNotWritten;
    }

    std.debug.print("  PASS [{s}] n={d} (grid={d}x{d}) | max_err={e:.2} | wall={d:.3} ms | gpu_ts={d:.3} ms (start={d}, end={d}) | canaries=OK\n", .{
        label,                                         n,                   grid_x,                wg_x,                max_err,
        @as(f64, @floatFromInt(timing.wall_ns)) / 1e6, timing.gpu_ns / 1e6, timing.ts_start_ticks, timing.ts_end_ticks,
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
        if (std.mem.eql(u8, args[i], "--mb") and i + 1 < args.len) {
            i += 1;
            single_mb = std.fmt.parseInt(u64, args[i], 10) catch return AgxCliError.InvalidCliArg;
        }
    }

    var dev = try agx_dev.AgxDevice.init(allocator, .{ .render_node = cfg.render_node, .uma_mb = cfg.uma_mb });
    errdefer dev.deinit();
    var mod = try agx_replay.AgxKernelModule.load(allocator, &dev, GATE1_AGXBIN_G13X);
    const kern = try mod.findKernel("membw_read");

    std.debug.print("tako AGX Gate 1 UMA Memory Bandwidth (bare-metal CDM + preamble + rodata + SMEM)\n", .{});

    // Step 1: 1 MiB exact XOR-oracle verification
    {
        const verify_bytes: u64 = 1024 * 1024;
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

        var graph = agx_replay.AgxReplayGraph.init(allocator);
        defer graph.deinit(&dev);
        try graph.dispatch(kern, .{ num_wgs, 1, 1 }, MembwReadArgs{
            .src_addr = src.gpu_va,
            .dst_addr = dst.gpu_va,
            .num_vec4 = @intCast(verify_bytes / 16),
            .stride_vec4 = 1,
            .num_wgs = num_wgs,
        }, .g13x);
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
        const num_wgs: u32 = 4096;
        const iters: u32 = if (mb <= 32) 100 else if (mb <= 128) 40 else 20;

        var src = try dev.allocBuffer(bytes, false, false, false);
        defer dev.freeBuffer(&src);
        var dst = try dev.allocBuffer(@as(u64, num_wgs) * 4, false, true, true);
        defer dev.freeBuffer(&dst);

        const src_p = src.host_ptr.?;
        var off: usize = 0;
        while (off < bytes) : (off += abi.UAT_PAGE_SIZE) src_p[off] = @truncate(off >> 14);

        const kargs = MembwReadArgs{
            .src_addr = src.gpu_va,
            .dst_addr = dst.gpu_va,
            .num_vec4 = @intCast(bytes / 16),
            .stride_vec4 = 1,
            .num_wgs = num_wgs,
        };
        var graph = agx_replay.AgxReplayGraph.init(allocator);
        defer graph.deinit(&dev);
        for (0..iters) |it| {
            try graph.dispatch(kern, .{ num_wgs, 1, 1 }, kargs, if (it + 1 < iters) .g13x else .none);
        }
        try graph.compile(&dev, &mod, true);
        for (0..4) |_| _ = try graph.submitAndWait(&dev, 5_000_000_000);

        var best_wall_gbps: f64 = 0;
        var best_gpu_gbps: f64 = 0;
        var sum_gpu_gbps: f64 = 0;
        const runs: usize = 5;
        const total_bytes: f64 = @as(f64, @floatFromInt(bytes)) * @as(f64, @floatFromInt(iters));
        for (0..runs) |_| {
            const t = try graph.submitAndWait(&dev, 5_000_000_000);
            const wall_gbps = total_bytes / @as(f64, @floatFromInt(t.wall_ns));
            const gpu_gbps = if (t.gpu_ns > 0.0) total_bytes / t.gpu_ns else 0.0;
            best_wall_gbps = @max(best_wall_gbps, wall_gbps);
            best_gpu_gbps = @max(best_gpu_gbps, gpu_gbps);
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
    const kargs = ChainStepArgs{ .buf_addr = buf.gpu_va, .add_val = add_val };

    var graph = agx_replay.AgxReplayGraph.init(allocator);
    defer graph.deinit(dev);
    for (0..n_dispatches) |d| {
        try graph.dispatch(kern, .{ 1, 1, 1 }, kargs, if (d + 1 < n_dispatches) barrier else .none);
    }
    try graph.compile(dev, mod, true);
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
        min_wall_ms = @min(min_wall_ms, wms);
        min_gpu_ms = @min(min_gpu_ms, gms);
        sum_wall_ms += wms;
        sum_gpu_ms += gms;
    }

    const mean_gpu = sum_gpu_ms / @as(f64, @floatFromInt(iters));
    std.debug.print("  {s:28} | n={d:4} | val={d}/{d} ({s}) | wall={d:.3}/{d:.3} ms | gpu_ts={d:.3}/{d:.3} ms ({d:.3} us/disp)\n", .{
        label,                                          n_dispatches,                                                last_val,                                     expected,
        if (last_val == expected) "EXACT" else "DRIFT", min_wall_ms,                                                 sum_wall_ms / @as(f64, @floatFromInt(iters)), min_gpu_ms,
        mean_gpu,                                       (mean_gpu * 1000.0) / @as(f64, @floatFromInt(n_dispatches)),
    });
}

pub fn cmdAgxChainBench(allocator: std.mem.Allocator, args: []const [:0]const u8) !void {
    const cfg = try parseCommonArgs(args);
    var dev = try agx_dev.AgxDevice.init(allocator, .{ .render_node = cfg.render_node, .uma_mb = cfg.uma_mb });
    errdefer dev.deinit();
    var mod = try agx_replay.AgxKernelModule.load(allocator, &dev, GATE1_AGXBIN_G13X);
    const kern = try mod.findKernel("chain_step");

    std.debug.print("tako AGX Gate 1 Single-Submit AgxReplayGraph Chain Bench (1 GHz FW timestamps)\n", .{});
    try runChainStage(allocator, &dev, &mod, kern, "1 disp baseline", 1, .none, 1, true, 20);
    try runChainStage(allocator, &dev, &mod, kern, "10 dep (G13X 0x17f)", 10, .g13x, 1, true, 10);
    try runChainStage(allocator, &dev, &mod, kern, "1000 dep (G13X 0x17f)", 1000, .g13x, 1, true, 20);
    try runChainStage(allocator, &dev, &mod, kern, "1000 dep (USC 0x008)", 1000, .usc_only, 1, false, 20);
    try runChainStage(allocator, &dev, &mod, kern, "1000 unbarriered (add=0)", 1000, .none, 0, true, 20);

    mod.deinit(&dev);
    try dev.deinitChecked();
    std.debug.print("  Teardown: active_allocs=0, active_syncobjs=0, live_binds=0 (CLEAN)\n", .{});
}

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
