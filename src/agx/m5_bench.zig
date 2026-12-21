//! Apple AGX Mistral 5 Nano micro-benchmarks, DVFS probe, live MTP parity suite,
//! and shared BO-arena / dispatch helpers used by `m5_kernel_test.zig`.

const std = @import("std");
const agx_dev = @import("../hal/apple/agx_device.zig");
const agx_replay = @import("../hal/apple/replay.zig");
const m5_abi = @import("../kernels/apple/mistral5_abi.zig");
const mistral5_agx = @import("../models/mistral5_agx.zig");
const tokenizer = @import("../tokenizer.zig");

pub const TIMEOUT_NS: u64 = 10_000_000_000;

pub fn bufAs(comptime T: type, b: agx_dev.AgxBuffer) []T {
    const raw = b.hostSlice().?;
    const ptr: [*]T = @ptrCast(@alignCast(raw.ptr));
    return ptr[0 .. raw.len / @sizeOf(T)];
}

/// Scoped GPU BO arena that frees allocations in reverse order on `deinit`.
pub const BoScope = struct {
    allocator: std.mem.Allocator,
    dev: *agx_dev.AgxDevice,
    bufs: std.ArrayList(agx_dev.AgxBuffer) = .empty,

    pub fn init(allocator: std.mem.Allocator, dev: *agx_dev.AgxDevice) BoScope {
        return .{ .allocator = allocator, .dev = dev };
    }

    pub fn deinit(self: *BoScope) void {
        var i = self.bufs.items.len;
        while (i > 0) {
            i -= 1;
            self.dev.freeBuffer(&self.bufs.items[i]);
        }
        self.bufs.deinit(self.allocator);
    }

    pub fn alloc(self: *BoScope, bytes: u64, write_gpu: bool, host_map: bool) !agx_dev.AgxBuffer {
        var b = try self.dev.allocBuffer(bytes, false, write_gpu, host_map);
        errdefer self.dev.freeBuffer(&b);
        try self.bufs.append(self.allocator, b);
        return b;
    }

    pub fn Typed(comptime T: type) type {
        return struct {
            buf: agx_dev.AgxBuffer,
            va: u64,
            s: []T,
        };
    }

    pub fn allocTyped(self: *BoScope, comptime T: type, count: usize, write_gpu: bool) !Typed(T) {
        const b = try self.alloc(@as(u64, count) * @sizeOf(T), write_gpu, true);
        return .{ .buf = b, .va = b.gpu_va, .s = bufAs(T, b)[0..count] };
    }
};

pub fn runOne(
    allocator: std.mem.Allocator,
    dev: *agx_dev.AgxDevice,
    mod: *const agx_replay.AgxKernelModule,
    kern: anytype,
    grid: [3]u32,
    args: @TypeOf(kern).ArgsType,
) !agx_replay.RunTiming {
    var g = agx_replay.AgxReplayGraph.init(allocator);
    defer g.deinit(dev);
    g.leading_barrier = .g13x;
    try g.add(kern, grid, args, .g13x);
    try g.compile(dev, mod, true);
    return try g.submitAndWait(dev, TIMEOUT_NS);
}

pub fn benchGraph(dev: *agx_dev.AgxDevice, g: *agx_replay.AgxReplayGraph, iters: usize) !f64 {
    _ = try g.submitAndWait(dev, TIMEOUT_NS);
    var best_ns: f64 = 1e18;
    for (0..iters) |_| {
        const t = try g.submitAndWait(dev, TIMEOUT_NS);
        if (t.gpu_ns > 0 and t.gpu_ns < best_ns) best_ns = t.gpu_ns;
    }
    return best_ns / 1e6;
}

pub fn benchKernel(
    allocator: std.mem.Allocator,
    dev: *agx_dev.AgxDevice,
    mod: *const agx_replay.AgxKernelModule,
    kern: anytype,
    grid: [3]u32,
    args: @TypeOf(kern).ArgsType,
    iters: usize,
) !f64 {
    var g = agx_replay.AgxReplayGraph.init(allocator);
    defer g.deinit(dev);
    g.leading_barrier = .g13x;
    try g.add(kern, grid, args, .g13x);
    try g.compile(dev, mod, true);
    return benchGraph(dev, &g, iters);
}

fn readSmallFile(path_z: [*:0]const u8, buf: []u8) ?[]const u8 {
    const linux = std.os.linux;
    const fd_rc: isize = @bitCast(linux.open(path_z, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0));
    if (fd_rc < 0) return null;
    const fd: i32 = @intCast(fd_rc);
    defer _ = linux.close(fd);
    const n_rc: isize = @bitCast(linux.read(fd, buf.ptr, buf.len));
    if (n_rc <= 0) return null;
    return std.mem.trim(u8, buf[0..@intCast(n_rc)], " \t\r\n");
}

fn readSystemPowerW() f64 {
    var pbuf: [96]u8 = undefined;
    var fbuf: [64]u8 = undefined;
    for (0..8) |hi| {
        const name_path = std.fmt.bufPrintZ(&pbuf, "/sys/class/hwmon/hwmon{d}/name", .{hi}) catch continue;
        const name = readSmallFile(name_path, &fbuf) orelse continue;
        if (!std.mem.eql(u8, name, "macsmc_hwmon")) continue;
        for (1..9) |pi| {
            const lbl_path = std.fmt.bufPrintZ(&pbuf, "/sys/class/hwmon/hwmon{d}/power{d}_label", .{ hi, pi }) catch continue;
            const lbl = readSmallFile(lbl_path, &fbuf) orelse continue;
            if (std.mem.indexOf(u8, lbl, "Total System") == null) continue;
            const inp_path = std.fmt.bufPrintZ(&pbuf, "/sys/class/hwmon/hwmon{d}/power{d}_input", .{ hi, pi }) catch continue;
            const val_s = readSmallFile(inp_path, &fbuf) orelse return -1.0;
            const uw = std.fmt.parseInt(u64, val_s, 10) catch return -1.0;
            return @as(f64, @floatFromInt(uw)) / 1e6;
        }
    }
    return -1.0;
}

pub fn cmdAgxDvfsProbe(allocator: std.mem.Allocator, render_node: ?[]const u8, uma_mb: u64) !void {
    const cap_mb: u64 = if (uma_mb > 0) uma_mb else 1024;
    std.debug.print("tako agx-dvfs-probe (fp8_gemm_64 4096x3072x256, steady-state submit cadence, PRIORITY_LOW)\n", .{});

    const cases = [_]struct { label: []const u8, disps: usize, submits: usize }{
        .{ .label = "1 disp/submit   (~1ms) ", .disps = 1, .submits = 3000 },
        .{ .label = "20 disp/submit  (~20ms)", .disps = 20, .submits = 200 },
        .{ .label = "100 disp/sub   (~100ms)", .disps = 100, .submits = 50 },
        .{ .label = "500 disp/sub   (~500ms)", .disps = 500, .submits = 10 },
        .{ .label = "1000 disp/sub (~1000ms)", .disps = 1000, .submits = 6 },
    };

    for (cases) |c| {
        var dev = try agx_dev.AgxDevice.init(allocator, .{ .render_node = render_node, .uma_mb = cap_mb });
        defer dev.deinit();
        var mod = try agx_replay.AgxKernelModule.load(allocator, &dev, m5_abi.MISTRAL5_G13X_AGXBIN);
        defer mod.deinit(&dev);
        const ks = try m5_abi.M5AgxKernels.bind(&mod);

        var bos = BoScope.init(allocator, &dev);
        defer bos.deinit();
        const x_b = try bos.alloc(256 * 3072 * 2, false, false);
        const w_b = try bos.alloc(4096 * 3072, false, false);
        const s_b = try bos.alloc(4096 * 96, false, false);
        const y_b = try bos.alloc(256 * 4096 * 2, true, false);

        var g = agx_replay.AgxReplayGraph.init(allocator);
        defer g.deinit(&dev);
        g.leading_barrier = .g13x;
        const ag: m5_abi.Fp8MatmulArgs = .{
            .x_addr = x_b.gpu_va,
            .w_addr = w_b.gpu_va,
            .s_addr = s_b.gpu_va,
            .y_addr = y_b.gpu_va,
            .M = 4096,
            .K = 3072,
            .S = 256,
            .out_mode = 0,
        };
        for (0..c.disps) |_| try g.add(ks.fp8_gemm_64, .{ 4096 / 64, 256 / 64, 1 }, ag, .g13x);
        try g.compile(&dev, &mod, true);

        const warm = c.submits / 2;
        var sum_gpu_ns: f64 = 0.0;
        var sum_wall_ns: f64 = 0.0;
        var min_disp_ms: f64 = 1e9;
        var max_w: f64 = 0.0;
        var last_w: f64 = 0.0;
        for (0..c.submits) |it| {
            const t = try g.submitAndWait(&dev, TIMEOUT_NS);
            if (it >= warm) {
                sum_gpu_ns += t.gpu_ns;
                sum_wall_ns += @as(f64, @floatFromInt(t.wall_ns));
                min_disp_ms = @min(min_disp_ms, (t.gpu_ns / 1e6) / @as(f64, @floatFromInt(c.disps)));
                last_w = readSystemPowerW();
                max_w = @max(max_w, last_w);
            }
        }
        const meas_disps = @as(f64, @floatFromInt((c.submits - warm) * c.disps));
        const avg_gpu_ms = (sum_gpu_ns / 1e6) / meas_disps;
        const avg_wall_ms = (sum_wall_ns / 1e6) / meas_disps;
        const tflops = (2.0 * 4096.0 * 3072.0 * 256.0) / (avg_gpu_ms * 1e9);
        std.debug.print("  {s} | avg_gpu={d:6.3}ms (min={d:6.3}ms) | avg_wall={d:6.3}ms | {d:5.2} TFLOPS | W last={d:5.1} max={d:5.1}\n", .{
            c.label, avg_gpu_ms, min_disp_ms, avg_wall_ms, tflops, last_w, max_w,
        });
    }
}

pub fn cmdAgxM5Bench(allocator: std.mem.Allocator, render_node: ?[]const u8, uma_mb: u64) !void {
    const cap_mb: u64 = if (uma_mb > 0) uma_mb else 4096;
    var dev = try agx_dev.AgxDevice.init(allocator, .{ .render_node = render_node, .uma_mb = cap_mb });
    defer dev.deinit();
    var mod = try agx_replay.AgxKernelModule.load(allocator, &dev, m5_abi.MISTRAL5_G13X_AGXBIN);
    defer mod.deinit(&dev);
    const ks = try m5_abi.M5AgxKernels.bind(&mod);

    std.debug.print("tako agx-m5-bench (1 GHz HW GPU timestamps on live M1 Ultra)\n", .{});

    // 1. LM head BF16 + FP8 GEMV (262144 x 3072)
    {
        var bos = BoScope.init(allocator, &dev);
        defer bos.deinit();
        const x_b = try bos.alloc(4 * 3072 * 2, false, false);
        const w_b = try bos.alloc(262144 * 3072 * 2, false, false);
        const y_b = try bos.alloc(4 * 262144 * 4, true, false);
        const sf_lm = try bos.alloc(262144 * 96, false, false);
        const ms1 = try benchKernel(allocator, &dev, &mod, ks.bf16_gemv, .{ 262144 / 4, 1, 1 }, .{ .x_addr = x_b.gpu_va, .w_addr = w_b.gpu_va, .y_addr = y_b.gpu_va, .M = 262144, .K = 3072, .S = 1, .out_mode = 2 }, 5);
        const ms2 = try benchKernel(allocator, &dev, &mod, ks.bf16_gemv_s4, .{ 262144 / 4, 1, 1 }, .{ .x_addr = x_b.gpu_va, .w_addr = w_b.gpu_va, .y_addr = y_b.gpu_va, .M = 262144, .K = 3072, .S = 2, .out_mode = 2 }, 5);
        const ms4 = try benchKernel(allocator, &dev, &mod, ks.bf16_gemv_s4, .{ 262144 / 4, 1, 1 }, .{ .x_addr = x_b.gpu_va, .w_addr = w_b.gpu_va, .y_addr = y_b.gpu_va, .M = 262144, .K = 3072, .S = 4, .out_mode = 2 }, 5);
        const mf1 = try benchKernel(allocator, &dev, &mod, ks.fp8_gemv, .{ 262144 / 4, 1, 1 }, .{ .x_addr = x_b.gpu_va, .w_addr = w_b.gpu_va, .s_addr = sf_lm.gpu_va, .y_addr = y_b.gpu_va, .M = 262144, .K = 3072, .S = 1, .out_mode = 2 }, 5);
        const mf2 = try benchKernel(allocator, &dev, &mod, ks.fp8_gemv_s2, .{ 262144 / 4, 1, 1 }, .{ .x_addr = x_b.gpu_va, .w_addr = w_b.gpu_va, .s_addr = sf_lm.gpu_va, .y_addr = y_b.gpu_va, .M = 262144, .K = 3072, .S = 2, .out_mode = 2 }, 5);
        std.debug.print("  LM head bf16_gemv    (262k x 3072, S=1)           : {d:6.3} ms ({d:5.1} GB/s)\n", .{ ms1, 1610.612736 / ms1 });
        std.debug.print("  LM head bf16_gemv_s4 (262k x 3072, S=2)           : {d:6.3} ms ({d:5.2} ms/tok)\n", .{ ms2, ms2 / 2.0 });
        std.debug.print("  LM head bf16_gemv_s4 (262k x 3072, S=4)           : {d:6.3} ms ({d:5.2} ms/tok)\n", .{ ms4, ms4 / 4.0 });
        std.debug.print("  LM head fp8_gemv     (262k x 3072, S=1, 792 MiB)  : {d:6.3} ms ({d:5.1} GB/s)\n", .{ mf1, 830.472192 / mf1 });
        std.debug.print("  LM head fp8_gemv_s2  (262k x 3072, S=2, 792 MiB)  : {d:6.3} ms ({d:5.2} ms/tok)\n", .{ mf2, mf2 / 2.0 });
    }

    // 2. Dense FP8 GEMV & GEMM shapes
    {
        var bos = BoScope.init(allocator, &dev);
        defer bos.deinit();
        const x_b = try bos.alloc(256 * 12288 * 2, false, false);
        const w_b = try bos.alloc(12288 * 3072, false, false);
        const s_b = try bos.alloc(12288 * 96, false, false);
        const y_b = try bos.alloc(256 * 12288 * 2, true, false);

        const shapes = [_]struct { name: []const u8, M: u32, K: u32 }{
            .{ .name = "fp8_gemv 3072x3072 ( 9.0 MiB)", .M = 3072, .K = 3072 },
            .{ .name = "fp8_gemv 4096x3072 (12.0 MiB)", .M = 4096, .K = 3072 },
            .{ .name = "fp8_gemv 9216x3072 (27.0 MiB)", .M = 9216, .K = 3072 },
            .{ .name = "fp8_gemv 12288x3072(36.0 MiB)", .M = 12288, .K = 3072 },
            .{ .name = "fp8_gemv 3072x768  ( 2.3 MiB)", .M = 3072, .K = 768 },
        };
        for (shapes) |sh| {
            const ms = try benchKernel(allocator, &dev, &mod, ks.fp8_gemv, .{ (sh.M + 3) / 4, 1, 1 }, .{ .x_addr = x_b.gpu_va, .w_addr = w_b.gpu_va, .s_addr = s_b.gpu_va, .y_addr = y_b.gpu_va, .M = sh.M, .K = sh.K, .S = 1, .out_mode = 0 }, 10);
            const bytes = @as(f64, @floatFromInt(@as(u64, sh.M) * sh.K + (@as(u64, sh.M) * sh.K) / 32));
            std.debug.print("  {s}        : {d:6.3} ms ({d:5.1} GB/s)\n", .{ sh.name, ms, bytes / (ms * 1e6) });
        }
        const bytes36: f64 = 12288.0 * 3072.0 * (33.0 / 32.0);
        const ms_s2 = try benchKernel(allocator, &dev, &mod, ks.fp8_gemv_s2, .{ 12288 / 4, 1, 1 }, .{ .x_addr = x_b.gpu_va, .w_addr = w_b.gpu_va, .s_addr = s_b.gpu_va, .y_addr = y_b.gpu_va, .M = 12288, .K = 3072, .S = 2, .out_mode = 0 }, 10);
        const ms_s4 = try benchKernel(allocator, &dev, &mod, ks.fp8_gemv_s4, .{ 12288 / 4, 1, 1 }, .{ .x_addr = x_b.gpu_va, .w_addr = w_b.gpu_va, .s_addr = s_b.gpu_va, .y_addr = y_b.gpu_va, .M = 12288, .K = 3072, .S = 4, .out_mode = 0 }, 10);
        std.debug.print("  fp8_gemv_s2 (12288x3072, S=2, 36 MiB once)        : {d:6.3} ms ({d:5.1} GB/s W)\n", .{ ms_s2, bytes36 / (ms_s2 * 1e6) });
        std.debug.print("  fp8_gemv_s4 (12288x3072, S=4, 36 MiB once)        : {d:6.3} ms ({d:5.1} GB/s W)\n", .{ ms_s4, bytes36 / (ms_s4 * 1e6) });

        const ag128: m5_abi.Fp8MatmulArgs = .{ .x_addr = x_b.gpu_va, .w_addr = w_b.gpu_va, .s_addr = s_b.gpu_va, .y_addr = y_b.gpu_va, .M = 4096, .K = 3072, .S = 128, .out_mode = 0 };
        const ms_g = try benchKernel(allocator, &dev, &mod, ks.fp8_gemm, .{ 4096 / 64, 128 / 32, 1 }, ag128, 10);
        const ms_g64 = try benchKernel(allocator, &dev, &mod, ks.fp8_gemm_64, .{ 4096 / 64, 128 / 64, 1 }, ag128, 10);
        var ag256 = ag128;
        ag256.S = 256;
        const ms_g256 = try benchKernel(allocator, &dev, &mod, ks.fp8_gemm_64, .{ 4096 / 64, 256 / 64, 1 }, ag256, 10);
        const ms_b = try benchKernel(allocator, &dev, &mod, ks.bf16_gemm, .{ 3072 / 64, 128 / 32, 1 }, .{ .x_addr = x_b.gpu_va, .w_addr = w_b.gpu_va, .y_addr = y_b.gpu_va, .M = 3072, .K = 768, .S = 128, .out_mode = 0 }, 10);
        std.debug.print("  fp8_gemm BN32   (4096x3072, S=128)                : {d:6.3} ms ({d:5.2} TFLOPS)\n", .{ ms_g, (2.0 * 4096.0 * 3072.0 * 128.0) / (ms_g * 1e9) });
        std.debug.print("  fp8_gemm_64 BN64(4096x3072, S=128)                : {d:6.3} ms ({d:5.2} TFLOPS)\n", .{ ms_g64, (2.0 * 4096.0 * 3072.0 * 128.0) / (ms_g64 * 1e9) });
        std.debug.print("  fp8_gemm_64 BN64(4096x3072, S=256)                : {d:6.3} ms ({d:5.2} TFLOPS)\n", .{ ms_g256, (2.0 * 4096.0 * 3072.0 * 256.0) / (ms_g256 * 1e9) });
        std.debug.print("  bf16_gemm HW simdmat (3072x768, S=128)            : {d:6.3} ms ({d:5.2} TFLOPS)\n", .{ ms_b, (2.0 * 3072.0 * 768.0 * 128.0) / (ms_b * 1e9) });
    }

    // 3. MXFP4 MoE W1 & W2 (direct S=1 + grouped S=256/512)
    {
        var bos = BoScope.init(allocator, &dev);
        defer bos.deinit();
        const exp_b = try bos.alloc(10 * m5_abi.EXP_TOTAL_BYTES, false, false);
        const x_b = try bos.alloc(768 * 2, false, false);
        const idx_b = try bos.allocTyped(u32, 16, false);
        const rw_b = try bos.allocTyped(f32, 16, false);
        const mid_b = try bos.alloc(10 * 4096 * 2, true, false);
        const out_b = try bos.alloc(768 * 4, true, false);
        const tmp_w2_b = try bos.alloc(10 * 768 * 4, true, false);
        for (0..10) |k| {
            idx_b.s[k] = @intCast(k);
            rw_b.s[k] = 0.316;
        }
        const ms1 = try benchKernel(allocator, &dev, &mod, ks.mxfp4_moe_w1, .{ 4096 / 32, 10, 1 }, .{ .x_addr = x_b.gpu_va, .experts_base_va = exp_b.gpu_va, .idx_addr = idx_b.va, .out_addr = mid_b.gpu_va, .H = 4096, .K = 768, .top_k = 10 }, 10);
        const ms2_fused = try benchKernel(allocator, &dev, &mod, ks.mxfp4_moe_w2, .{ 768 / 4, 1, 1 }, .{ .mid_addr = mid_b.gpu_va, .experts_base_va = exp_b.gpu_va, .idx_addr = idx_b.va, .rw_addr = rw_b.va, .out_addr = out_b.gpu_va, .M = 768, .K = 4096, .top_k = 10, .out_f32 = 1 }, 10);
        const ms2_split = blk: {
            var gs = agx_replay.AgxReplayGraph.init(allocator);
            defer gs.deinit(&dev);
            gs.leading_barrier = .g13x;
            try gs.add(ks.mxfp4_moe_w2, .{ 768 / 4, 10, 1 }, .{ .mid_addr = mid_b.gpu_va, .experts_base_va = exp_b.gpu_va, .idx_addr = idx_b.va, .rw_addr = rw_b.va, .out_addr = tmp_w2_b.gpu_va, .M = 768, .K = 4096, .top_k = 10, .out_f32 = 2 }, .g13x);
            try gs.add(ks.moe_combine_s, .{ 768 / 256, 1, 1 }, .{ .moe_out_addr = tmp_w2_b.gpu_va, .idx_addr = idx_b.va, .rw_addr = rw_b.va, .out_addr = out_b.gpu_va, .M = 768, .top_k = 10 }, .g13x);
            try gs.compile(&dev, &mod, true);
            break :blk try benchGraph(&dev, &gs, 10);
        };
        const half_bytes: f64 = 10.0 * (1_572_864.0 + 98_304.0);
        std.debug.print("  mxfp4_moe_w1 (10 exp, 15.9 MiB, x28={d:5.2}ms)    : {d:6.3} ms ({d:5.1} GB/s)\n", .{ ms1 * 28.0, ms1, half_bytes / (ms1 * 1e6) });
        std.debug.print("  mxfp4_moe_w2 fused (15.9 MiB, x28={d:5.2}ms)      : {d:6.3} ms ({d:5.1} GB/s)\n", .{ ms2_fused * 28.0, ms2_fused, half_bytes / (ms2_fused * 1e6) });
        std.debug.print("  mxfp4_moe_w2 split+comb (15.9 MiB, x28={d:5.2}ms) : {d:6.3} ms ({d:5.1} GB/s)\n", .{ ms2_split * 28.0, ms2_split, half_bytes / (ms2_split * 1e6) });

        const S_MAX_B: u32 = 512;
        const N_EXP_BENCH: u32 = 128;
        const MAX_TILES_B: u32 = 1536;
        const exp_pre_b = try bos.alloc(N_EXP_BENCH * m5_abi.EXP_TOTAL_BYTES, false, false);
        const xp_b = try bos.alloc(S_MAX_B * 768 * 2, false, false);
        const midp_b = try bos.alloc(S_MAX_B * 10 * 4096 * 2, true, false);
        const w2p_b = try bos.alloc(S_MAX_B * 10 * 768 * 4, true, false);
        const idxp_b = try bos.allocTyped(u32, S_MAX_B * 10, false);
        const te_b = try bos.alloc(MAX_TILES_B * 4, true, true);
        const tc_b = try bos.alloc(MAX_TILES_B * 4, true, true);
        const tsk_b = try bos.alloc(MAX_TILES_B * 16 * 4, true, true);
        const nt_b = try bos.allocTyped(u32, 16, true);
        var rng_b = std.Random.DefaultPrng.init(0x55AA1234);
        const r_b = rng_b.random();
        for (0..S_MAX_B) |tok_i| {
            const base_e = r_b.intRangeLessThan(u32, 0, N_EXP_BENCH);
            for (0..10) |slot_i| idxp_b.s[tok_i * 10 + slot_i] = (base_e + @as(u32, @intCast(slot_i * 11))) % N_EXP_BENCH;
        }
        for ([_]u32{ 256, 512 }) |s_pre| {
            _ = try runOne(allocator, &dev, &mod, ks.moe_group, .{ 1, 1, 1 }, .{
                .idx_addr = idxp_b.va,
                .tile_expert_addr = te_b.gpu_va,
                .tile_count_addr = tc_b.gpu_va,
                .tile_sk_addr = tsk_b.gpu_va,
                .num_tiles_addr = nt_b.va,
                .total_pairs = s_pre * 10,
                .max_tiles = MAX_TILES_B,
                .tile_t = 16,
            });
            const live_tiles = nt_b.s[0];
            const prod_tiles: u32 = @min(@as(u32, 1024), @min(s_pre * 10, (s_pre * 10 + 15) / 16 + 512));
            const ms_w1g = try benchKernel(allocator, &dev, &mod, ks.mxfp4_moe_w1_grouped, .{ 4096 / 128, prod_tiles, 1 }, .{
                .x_addr = xp_b.gpu_va,
                .experts_base_va = exp_pre_b.gpu_va,
                .tile_expert_addr = te_b.gpu_va,
                .tile_count_addr = tc_b.gpu_va,
                .tile_sk_addr = tsk_b.gpu_va,
                .num_tiles_addr = nt_b.va,
                .out_addr = midp_b.gpu_va,
                .H = 4096,
                .K = 768,
            }, 5);
            const ms_w2g = try benchKernel(allocator, &dev, &mod, ks.mxfp4_moe_w2_grouped, .{ 768 / 128, prod_tiles, 1 }, .{
                .mid_addr = midp_b.gpu_va,
                .experts_base_va = exp_pre_b.gpu_va,
                .tile_expert_addr = te_b.gpu_va,
                .tile_count_addr = tc_b.gpu_va,
                .tile_sk_addr = tsk_b.gpu_va,
                .num_tiles_addr = nt_b.va,
                .out_addr = w2p_b.gpu_va,
                .M = 768,
                .K = 4096,
            }, 5);
            const scale256: f64 = 256.0 / @as(f64, @floatFromInt(s_pre));
            std.debug.print("  mxfp4_moe_w1_grouped 2B (S={d}, {d}/{d}t, x28/256={d:5.1}ms): {d:6.3} ms\n", .{ s_pre, live_tiles, prod_tiles, ms_w1g * 28.0 * scale256, ms_w1g });
            std.debug.print("  mxfp4_moe_w2_grouped 2B (S={d}, {d}/{d}t, x28/256={d:5.1}ms): {d:6.3} ms\n", .{ s_pre, live_tiles, prod_tiles, ms_w2g * 28.0 * scale256, ms_w2g });
        }
    }

    // 4. GDP delta_h3 (H=24, S=1 & S=256)
    {
        const S_GDP: u32 = 256;
        var bos = BoScope.init(allocator, &dev);
        defer bos.deinit();
        const q_b = try bos.alloc(S_GDP * 24 * 128 * 2, false, false);
        const k_b = try bos.alloc(S_GDP * 24 * 3 * 128 * 2, false, false);
        const v_b = try bos.alloc(S_GDP * 24 * 3 * 64 * 2, false, false);
        const beta_b = try bos.alloc(S_GDP * 24 * 3 * 4, false, false);
        const dec_b = try bos.alloc(S_GDP * 24 * 4, false, false);
        const nea_b = try bos.alloc(24 * 4, false, false);
        const dtb_b = try bos.alloc(24 * 4, false, false);
        const z_b = try bos.alloc(S_GDP * 24 * 64 * 2, false, false);
        const on_b = try bos.alloc(24 * 64 * 2, false, false);
        const st_b = try bos.alloc(24 * 64 * 128 * 4, true, false);
        const out_b = try bos.alloc(S_GDP * 24 * 64 * 2, true, false);
        const yg_b = try bos.alloc(S_GDP * 24 * 64 * 4, true, false);
        const da: m5_abi.GdpDeltaH3Args = .{
            .q_addr = q_b.gpu_va,
            .k_addr = k_b.gpu_va,
            .v_addr = v_b.gpu_va,
            .beta_addr = beta_b.gpu_va,
            .decay_addr = dec_b.gpu_va,
            .neg_exp_a_addr = nea_b.gpu_va,
            .dt_bias_addr = dtb_b.gpu_va,
            .z_addr = z_b.gpu_va,
            .o_norm_addr = on_b.gpu_va,
            .state_addr = st_b.gpu_va,
            .out_addr = out_b.gpu_va,
            .S = 1,
            .norm_eps = 1e-5,
        };
        const ms = try benchKernel(allocator, &dev, &mod, ks.gdp_delta_h3, .{ 24, 1, 1 }, da, 10);
        var da256 = da;
        da256.S = S_GDP;
        const ms256 = try benchKernel(allocator, &dev, &mod, ks.gdp_delta_h3, .{ 24, 1, 1 }, da256, 5);
        const ms256_sp = blk: {
            var gs = agx_replay.AgxReplayGraph.init(allocator);
            defer gs.deinit(&dev);
            gs.leading_barrier = .g13x;
            var das = da256;
            das.out_addr = yg_b.gpu_va;
            try gs.add(ks.gdp_delta_h3_split, .{ 24, 4, 1 }, das, .g13x);
            try gs.add(ks.gdp_norm_out, .{ 3, S_GDP, 1 }, .{ .yg_addr = yg_b.gpu_va, .o_norm_addr = on_b.gpu_va, .out_addr = out_b.gpu_va, .S = S_GDP, .norm_eps = 1e-5 }, .g13x);
            try gs.compile(&dev, &mod, true);
            break :blk try benchGraph(&dev, &gs, 5);
        };
        std.debug.print("  gdp_delta_h3 (24h, S=1,   x32={d:5.2}ms)          : {d:6.3} ms\n", .{ ms * 32.0, ms });
        std.debug.print("  gdp_delta_h3 (24h, S=256, x32={d:5.1}ms)          : {d:6.3} ms\n", .{ ms256 * 32.0, ms256 });
        std.debug.print("  gdp_delta_h3_split96+norm (S=256, x32={d:5.1}ms)  : {d:6.3} ms\n", .{ ms256_sp * 32.0, ms256_sp });
    }

    // 5. 51K Long-Context DSA score + topk + Split-K SDPA
    {
        const KV: u32 = 51468;
        const STRIDE: u32 = 65536;
        var bos = BoScope.init(allocator, &dev);
        defer bos.deinit();
        const q_idx = try bos.alloc(2 * 4 * 128 * 2, false, false);
        const k_idx = try bos.alloc(STRIDE * 128 * 2, false, false);
        const w_idx = try bos.alloc(2 * 4 * 4, false, false);
        const sc_b = try bos.allocTyped(f32, 2 * STRIDE, true);
        const tk_b = try bos.alloc(2 * 2048 * 4, true, false);
        const tk_tmp = try bos.alloc(2 * 32784 * 4, true, false);

        const ms_ds1 = try benchKernel(allocator, &dev, &mod, ks.dsa_score, .{ 256, 1, 1 }, .{ .q_idx_addr = q_idx.gpu_va, .k_idx_cache = k_idx.gpu_va, .w_idx_addr = w_idx.gpu_va, .scores_addr = sc_b.va, .pos0 = KV - 1, .kv_stride = STRIDE, .S = 1, .num_wgs_x = 256 }, 10);
        const ms_ds2 = try benchKernel(allocator, &dev, &mod, ks.dsa_score, .{ 256, 1, 1 }, .{ .q_idx_addr = q_idx.gpu_va, .k_idx_cache = k_idx.gpu_va, .w_idx_addr = w_idx.gpu_va, .scores_addr = sc_b.va, .pos0 = KV - 2, .kv_stride = STRIDE, .S = 2, .num_wgs_x = 256 }, 10);
        var prng_sc = std.Random.DefaultPrng.init(0x51a51a);
        const rng_sc = prng_sc.random();
        for (0..KV) |j| {
            const r: f32 = if (j % 10 == 0) 0.0 else (1.0 + rng_sc.float(f32) * 3.0);
            sc_b.s[j] = r;
            sc_b.s[STRIDE + j] = r;
        }
        const ms_tk1 = try benchKernel(allocator, &dev, &mod, ks.dsa_topk, .{ 1, 1, 1 }, .{ .scores_addr = sc_b.va, .topk_addr = tk_b.gpu_va, .pos0 = KV - 1, .kv_stride = STRIDE, .topk = 2048 }, 10);
        const ms_tk32 = blk: {
            var g32 = agx_replay.AgxReplayGraph.init(allocator);
            defer g32.deinit(&dev);
            g32.leading_barrier = .g13x;
            var ta: m5_abi.DsaTopkArgs = .{
                .scores_addr = sc_b.va,
                .topk_addr = tk_b.gpu_va,
                .tmp_addr = tk_tmp.gpu_va,
                .pos0 = KV - 1,
                .kv_stride = STRIDE,
                .topk = 2048,
                .num_wgs_x = 32,
                .phase = 1,
                .shift = 24,
            };
            inline for ([_]u32{ 24, 16, 8, 0 }) |sh| {
                ta.shift = sh;
                try g32.add(ks.dsa_topk, .{ 32, 1, 1 }, ta, .g13x);
            }
            ta.phase = 4;
            ta.shift = 0;
            try g32.add(ks.dsa_topk, .{ 32, 1, 1 }, ta, .g13x);
            try g32.compile(&dev, &mod, true);
            break :blk try benchGraph(&dev, &g32, 10);
        };
        std.debug.print("  dsa_score 51K (S=1, x8={d:5.2}ms)                 : {d:6.3} ms\n", .{ ms_ds1 * 8.0, ms_ds1 });
        std.debug.print("  dsa_score 51K (S=2, x8={d:5.2}ms)                 : {d:6.3} ms\n", .{ ms_ds2 * 8.0, ms_ds2 });
        std.debug.print("  dsa_topk  51K 1-WG  (S=1, x8={d:5.2}ms)           : {d:6.3} ms\n", .{ ms_tk1 * 8.0, ms_tk1 });
        std.debug.print("  dsa_topk  51K 32-WG (S=1, x8={d:5.2}ms)           : {d:6.3} ms\n", .{ ms_tk32 * 8.0, ms_tk32 });

        const q_sdpa = try bos.alloc(256 * 16 * 256 * 2, false, false);
        const k_sdpa = try bos.alloc(STRIDE * 256 * 2, false, false);
        const v_sdpa = try bos.alloc(STRIDE * 256 * 2, false, false);
        const tk_sdpa = try bos.allocTyped(u32, 256 * 2048, false);
        const out_sdpa = try bos.alloc(256 * 16 * 256 * 2, true, false);
        const sp_sdpa = try bos.alloc(4 * 16 * 32 * 258 * 4, true, false);
        for (0..256) |si| {
            for (0..2048) |ti| tk_sdpa.s[si * 2048 + ti] = @intCast((si * 37 + ti * 19) % KV);
        }
        for ([_]u32{ 8, 16, 32 }) |ns_b| {
            for ([_]u32{ 1, 2 }) |s_b| {
                var gs1 = agx_replay.AgxReplayGraph.init(allocator);
                defer gs1.deinit(&dev);
                gs1.leading_barrier = .g13x;
                var sa: m5_abi.SparseMqaSdpaArgs = .{
                    .q_addr = q_sdpa.gpu_va,
                    .k_cache_addr = k_sdpa.gpu_va,
                    .v_cache_addr = v_sdpa.gpu_va,
                    .topk_addr = tk_sdpa.va,
                    .out_addr = out_sdpa.gpu_va,
                    .split_addr = sp_sdpa.gpu_va,
                    .pos0 = KV - s_b,
                    .topk = 2048,
                    .scale = 0.0625,
                    .num_splits = ns_b,
                    .phase = 0,
                };
                try gs1.add(ks.sparse_mqa_sdpa, .{ ns_b, s_b, 1 }, sa, .g13x);
                sa.phase = 1;
                try gs1.add(ks.sparse_mqa_sdpa, .{ s_b, 1, 1 }, sa, .g13x);
                try gs1.compile(&dev, &mod, true);
                const ms_s = try benchGraph(&dev, &gs1, 10);
                std.debug.print("  sparse_mqa_sdpa shKV (S={d} split{d:2}, x8={d:5.2}ms)  : {d:6.3} ms\n", .{ s_b, ns_b, ms_s * 8.0, ms_s });
            }
        }
        const ms_sdpa_256 = try benchKernel(allocator, &dev, &mod, ks.sparse_mqa_sdpa, .{ 256, 1, 1 }, .{
            .q_addr = q_sdpa.gpu_va,
            .k_cache_addr = k_sdpa.gpu_va,
            .v_cache_addr = v_sdpa.gpu_va,
            .topk_addr = tk_sdpa.va,
            .out_addr = out_sdpa.gpu_va,
            .pos0 = KV - 256,
            .topk = 2048,
            .scale = 0.0625,
            .num_splits = 1,
            .phase = 0,
        }, 5);
        std.debug.print("  sparse_mqa_sdpa shKV (S=256 1p,   x8={d:5.1}ms)   : {d:6.3} ms\n", .{ ms_sdpa_256 * 8.0, ms_sdpa_256 });

        const q_idx48 = try bos.alloc(48 * 4 * 128 * 2, false, false);
        const w_idx48 = try bos.alloc(48 * 4 * 4, false, false);
        const sc48 = try bos.alloc(48 * STRIDE * 4, true, false);
        const dsa48: m5_abi.DsaScoreArgs = .{
            .q_idx_addr = q_idx48.gpu_va,
            .k_idx_cache = k_idx.gpu_va,
            .w_idx_addr = w_idx48.gpu_va,
            .scores_addr = sc48.gpu_va,
            .pos0 = KV - 48,
            .kv_stride = STRIDE,
            .S = 48,
            .num_wgs_x = 256,
        };
        const ms_ds48_sc = try benchKernel(allocator, &dev, &mod, ks.dsa_score, .{ 256, 48 / 4, 1 }, dsa48, 5);
        const ms_ds48_cm = try benchKernel(allocator, &dev, &mod, ks.dsa_score_cm, .{ 256, 48 / 8, 1 }, dsa48, 5);
        const x256_scale: f64 = (256.0 / 48.0) * 8.0;
        std.debug.print("  dsa_score    51K (S=48, x8/256={d:5.1}ms)         : {d:6.3} ms\n", .{ ms_ds48_sc * x256_scale, ms_ds48_sc });
        std.debug.print("  dsa_score_cm 51K (S=48, x8/256={d:5.1}ms)         : {d:6.3} ms\n", .{ ms_ds48_cm * x256_scale, ms_ds48_cm });
    }
}

const S2RunStats = struct {
    rounds: usize = 0,
    accepts: usize = 0,
    wall_ms: f64 = 0.0,
};

fn runS2MtpLoop(
    model: *mistral5_agx.Mistral5Agx,
    prompt: []const u32,
    out_toks: []u32,
    save_drafts: ?[]u32,
    expect_drafts: ?[]const u32,
    check_label: ?[]const u8,
) !S2RunStats {
    try model.resetState();
    const pm = try model.prefillForMtp(prompt);
    out_toks[0] = pm.next_tok;
    var emitted: usize = 1;
    var anchor: u32 = pm.next_tok;
    var draft: u32 = try model.mtpDraftInitial(anchor);
    var stats: S2RunStats = .{};

    const t0 = agx_dev.clockMonotonicNs();
    while (emitted < out_toks.len) {
        if (save_drafts) |sd| {
            if (stats.rounds < sd.len) sd[stats.rounds] = draft;
        }
        if (expect_drafts) |ed| {
            if (stats.rounds < ed.len and draft != ed[stats.rounds]) {
                std.debug.print("  [FAIL] {s} draft parity mismatch @ round {d}: got={d} exp={d}\n", .{
                    check_label orelse "s2", stats.rounds, draft, ed[stats.rounds],
                });
                return error.OracleMismatch;
            }
        }
        const pos0 = model.pos;
        const vr = try model.stepVerifyAndDraft(anchor, draft);
        stats.rounds += 1;
        if (vr.tok0 == draft) {
            stats.accepts += 1;
            model.commitFastAccept(pos0);
            out_toks[emitted] = draft;
            emitted += 1;
            if (emitted < out_toks.len) {
                out_toks[emitted] = vr.tok1;
                emitted += 1;
            }
            anchor = vr.tok1;
            draft = vr.spec_next_draft;
        } else {
            out_toks[emitted] = vr.tok0;
            emitted += 1;
            anchor = vr.tok0;
            draft = try model.mtpRollbackAndDraft(pos0, vr.tok0, emitted < out_toks.len);
        }
    }
    stats.wall_ms = @as(f64, @floatFromInt(agx_dev.clockMonotonicNs() - t0)) / 1e6;
    return stats;
}

/// Live end-to-end Mistral 5 Nano Native MTP parity + acceptance-rate + throughput verification!
pub fn cmdAgxM5MtpTest(
    allocator: std.mem.Allocator,
    model_dir: []const u8,
    render_node: ?[]const u8,
    uma_mb: u64,
    n_gen: usize,
    swap_eh: bool,
) !void {
    const cap_mb: u64 = if (uma_mb > 0) uma_mb else 58500;
    var dev = try agx_dev.AgxDevice.init(allocator, .{ .render_node = render_node, .uma_mb = cap_mb });
    defer dev.deinit();

    var model = try mistral5_agx.Mistral5Agx.init(allocator, &dev, model_dir, .{
        .max_ctx = 4096,
        .fp8_dense = true,
        .use_mtp = true,
        .mtp_swap_eh = swap_eh,
    });
    defer model.deinit();

    var tok = try tokenizer.Tokenizer.initFromDir(allocator, model_dir);
    defer tok.deinit();

    var prompt_list = std.ArrayList(u32).empty;
    defer prompt_list.deinit(allocator);
    try prompt_list.appendSlice(allocator, &.{ 1, 3 }); // BOS, [INST]
    const body_ids = try tok.encode(allocator, "Write a clean Python function to merge two sorted lists and explain its time complexity.", false);
    defer allocator.free(body_ids);
    try prompt_list.appendSlice(allocator, body_ids);
    try prompt_list.append(allocator, 4); // [/INST]
    const prompt = prompt_list.items;
    const gen_cnt = @max(@as(usize, 8), @min(n_gen, 256));

    // 1. Plain S=1 greedy baseline
    try model.resetState();
    const p1 = try model.prefillForMtp(prompt);
    const ref_toks = try allocator.alloc(u32, gen_cnt);
    defer allocator.free(ref_toks);
    ref_toks[0] = p1.next_tok;
    const t_s1_0 = agx_dev.clockMonotonicNs();
    for (1..gen_cnt) |i| ref_toks[i] = (try model.decodeOne(ref_toks[i - 1], null, null, null)).token_id;
    const s1_ms = @as(f64, @floatFromInt(agx_dev.clockMonotonicNs() - t_s1_0)) / 1e6;
    const s1_tok_s = @as(f64, @floatFromInt(gen_cnt - 1)) / (s1_ms / 1000.0);

    // 2. Native S=2 MTP speculative greedy decode
    const mtp_toks = try allocator.alloc(u32, gen_cnt);
    defer allocator.free(mtp_toks);
    var saved_drafts: [16]u32 = .{0} ** 16;
    const s2 = try runS2MtpLoop(&model, prompt, mtp_toks, &saved_drafts, null, null);
    const mtp_tok_s = @as(f64, @floatFromInt(gen_cnt - 1)) / (s2.wall_ms / 1000.0);

    var mismatches: usize = 0;
    for (0..gen_cnt) |i| {
        if (ref_toks[i] != mtp_toks[i]) {
            if (mismatches < 4) std.debug.print("  S1 vs S2 diff @ {d}: s1={d} s2={d}\n", .{ i, ref_toks[i], mtp_toks[i] });
            mismatches += 1;
        }
    }

    // 2B. Verify direct-BF16 S=2 (lm_force_full) AND overflow recovery + slot-1 repair (force_2stage_overflow)
    var chk_toks: [8]u32 = undefined;
    const f_target = @min(gen_cnt, 8);
    for ([_]bool{ false, true }) |test_host_overflow| {
        model.lm_force_full = !test_host_overflow;
        model.force_2stage_overflow = test_host_overflow;
        defer {
            model.lm_force_full = false;
            model.force_2stage_overflow = false;
        }
        _ = try runS2MtpLoop(
            &model,
            prompt,
            chk_toks[0..f_target],
            null,
            &saved_drafts,
            if (test_host_overflow) "overflow_repair" else "direct_bf16",
        );
        if (!std.mem.eql(u32, chk_toks[0..f_target], mtp_toks[0..f_target])) return error.OracleMismatch;
    }

    // 2C. Barrier-race gold-standard proof: compare S=1 and S=2 interleaved vs all_barriers=true (MUST be 0!)
    var bar_s1_mismatches: usize = 0;
    var bar_s2_mismatches: usize = 0;
    {
        model.all_barriers = true;
        model.clearGraphs();
        defer {
            model.all_barriers = false;
            model.clearGraphs();
        }
        try model.resetState();
        const pb1 = try model.prefillForMtp(prompt);
        if (pb1.next_tok != ref_toks[0]) bar_s1_mismatches += 1;
        var prev_t = pb1.next_tok;
        for (1..gen_cnt) |i| {
            const r = try model.decodeOne(prev_t, null, null, null);
            if (r.token_id != ref_toks[i]) {
                if (bar_s1_mismatches < 4) std.debug.print("  [BARRIER RACE S=1] @ {d}: fast={d} all_bar={d}\n", .{ i, ref_toks[i], r.token_id });
                bar_s1_mismatches += 1;
            }
            prev_t = r.token_id;
        }
        const bar_s2_toks = try allocator.alloc(u32, gen_cnt);
        defer allocator.free(bar_s2_toks);
        _ = try runS2MtpLoop(&model, prompt, bar_s2_toks, null, null, null);
        for (0..gen_cnt) |i| {
            if (bar_s2_toks[i] != mtp_toks[i]) {
                if (bar_s2_mismatches < 4) std.debug.print("  [BARRIER RACE S=2] @ {d}: fast={d} all_bar={d}\n", .{ i, mtp_toks[i], bar_s2_toks[i] });
                bar_s2_mismatches += 1;
            }
        }
    }

    // 3. Native S=4 (depth=3) MTP speculative greedy decode
    try model.resetState();
    const p4 = try model.prefillForMtp(prompt);
    const s4_toks = try allocator.alloc(u32, gen_cnt);
    defer allocator.free(s4_toks);
    s4_toks[0] = p4.next_tok;
    var s4_emitted: usize = 1;
    var s4_anchor: u32 = p4.next_tok;
    var s4_drafts = (try model.mtpDraft3Initial(s4_anchor)).drafts;
    var s4_rounds: usize = 0;
    var s4_acc_d = [3]usize{ 0, 0, 0 };

    const t_s4_0 = agx_dev.clockMonotonicNs();
    while (s4_emitted < gen_cnt) {
        const pos0 = model.pos;
        const vr = try model.stepVerifyS4(s4_anchor, s4_drafts);
        s4_rounds += 1;

        const rem_budget: u32 = @intCast(@min(@as(usize, 4), gen_cnt - s4_emitted));
        var k: u32 = 1;
        var bonus: u32 = vr.toks[0];
        for (0..3) |d| {
            if (rem_budget >= d + 2 and vr.toks[d] == s4_drafts[d]) {
                s4_acc_d[d] += 1;
                k = @intCast(d + 2);
                bonus = vr.toks[d + 1];
            } else break;
        }
        for (0..k - 1) |di| {
            s4_toks[s4_emitted] = s4_drafts[di];
            s4_emitted += 1;
        }
        s4_toks[s4_emitted] = bonus;
        s4_emitted += 1;
        const dr = try model.commitS4AndDraft3(pos0, k, s4_drafts[0 .. k - 1], bonus, s4_emitted < gen_cnt);
        s4_anchor = bonus;
        s4_drafts = dr.drafts;
    }
    const s4_ms = @as(f64, @floatFromInt(agx_dev.clockMonotonicNs() - t_s4_0)) / 1e6;
    const s4_tok_s = @as(f64, @floatFromInt(gen_cnt - 1)) / (s4_ms / 1000.0);
    var s4_mismatches: usize = 0;
    var s2_vs_s4_mismatches: usize = 0;
    for (0..gen_cnt) |i| {
        if (ref_toks[i] != s4_toks[i]) {
            if (s4_mismatches < 8) std.debug.print("  S4 MISMATCH @ {d}: s1={d} s4={d}\n", .{ i, ref_toks[i], s4_toks[i] });
            s4_mismatches += 1;
        }
        if (mtp_toks[i] != s4_toks[i]) s2_vs_s4_mismatches += 1;
    }

    const r2f: f64 = @floatFromInt(@max(s2.rounds, 1));
    const r4f: f64 = @floatFromInt(@max(s4_rounds, 1));
    std.debug.print(
        "agx-m5-mtp-test (swap_eh={}, gen={d}):\n" ++
            "  S=1 plain : {d:6.2} tok/s ({d:.1} ms, {d:.2} ms/tok)\n" ++
            "  S=2 MTP   : {d:6.2} tok/s ({d:.1} ms, {d:.2} ms/round, speedup={d:.2}x)\n" ++
            "  S=2 stats : accepts={d}/{d} ({d:.1}%), avg_toks={d:.2}, s1_diff={d}, s2_vs_s4={d}\n" ++
            "  S=4 MTP   : {d:6.2} tok/s ({d:.1} ms, {d:.2} ms/round, speedup={d:.2}x)\n" ++
            "  S=4 stats : d0={d:.1}% d1={d:.1}% d2={d:.1}% ({d} rounds), avg_toks={d:.2}, s1_diff={d}\n" ++
            "  Barriers  : S1(fast vs all_bar)={d}, S2(fast vs all_bar)={d}, force_full_repair=PASS\n" ++
            "  LM 2stage : calls={d}, fallbacks={d}\n",
        .{
            swap_eh,                                            gen_cnt,                                            s1_tok_s,                                   s1_ms,                                      s1_ms / @as(f64, @floatFromInt(gen_cnt - 1)),
            mtp_tok_s,                                          s2.wall_ms,                                         s2.wall_ms / r2f,                           mtp_tok_s / s1_tok_s,                       s2.accepts,
            s2.rounds,                                          100.0 * @as(f64, @floatFromInt(s2.accepts)) / r2f,  @as(f64, @floatFromInt(gen_cnt - 1)) / r2f, mismatches,                                 s2_vs_s4_mismatches,
            s4_tok_s,                                           s4_ms,                                              s4_ms / r4f,                                s4_tok_s / s1_tok_s,                        100.0 * @as(f64, @floatFromInt(s4_acc_d[0])) / r4f,
            100.0 * @as(f64, @floatFromInt(s4_acc_d[1])) / r4f, 100.0 * @as(f64, @floatFromInt(s4_acc_d[2])) / r4f, s4_rounds,                                  @as(f64, @floatFromInt(gen_cnt - 1)) / r4f, s4_mismatches,
            bar_s1_mismatches,                                  bar_s2_mismatches,                                  model.lm_2stage_calls,                      model.lm_2stage_fallbacks,
        },
    );
    if (mismatches > 0 or s4_mismatches > 0 or bar_s1_mismatches > 0 or bar_s2_mismatches > 0 or s2_vs_s4_mismatches > 0) return error.OracleMismatch;
}
