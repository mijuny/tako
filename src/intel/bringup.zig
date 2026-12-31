//! Intel Xe3 (`xe` DRM) Live Fault / Ban / Recovery Safety Verification (`xe-ban-test`).
//!
//! Deliberately dispatches a production kernel (`q4_bf16_f16_cast`) to an unmapped VA
//! (`0x0000_000f_dead_0000`) to prove `ExecQueueBanned` + `DRM_XE_VM_GET_PROPERTY_FAULTS`
//! fail-closed quarantine, then opens a fresh `XeDevice` and verifies exact BF16->FP16 cast
//! parity and zero-leak teardown.

const std = @import("std");
const capabilities = @import("../hal/capabilities.zig");
const xe_dev = @import("../hal/intel/xe_device.zig");
const replay = @import("../hal/intel/replay.zig");
const q4_abi = @import("../kernels/intel/qwen4_abi.zig");
const weights_mod = @import("../tensor_io.zig");

fn runCastRecoveryParity(dev: *xe_dev.XeDevice, k: *const q4_abi.Q4XeKernels, allocator: std.mem.Allocator) !void {
    const N: u32 = 1024;
    var src_bo = try dev.allocBuffer(@as(u64, N) * 2, .{ .writeback = true, .gpu_writable = false });
    defer dev.freeBuffer(&src_bo) catch {};
    var dst_bo = try dev.allocBuffer(@as(u64, N) * 2, .{ .writeback = true, .gpu_writable = true });
    defer dev.freeBuffer(&dst_bo) catch {};
    var flag_bo = try dev.allocBuffer(4096, .{ .writeback = true, .gpu_writable = true });
    defer dev.freeBuffer(&flag_bo) catch {};

    const src_bf: []u16 = @alignCast(std.mem.bytesAsSlice(u16, src_bo.hostSlice().?[0 .. N * 2]));
    const dst_f16: []u16 = @alignCast(std.mem.bytesAsSlice(u16, dst_bo.hostSlice().?[0 .. N * 2]));
    for (0..N) |i| {
        const v: f32 = (@as(f32, @floatFromInt(i % 64)) - 32.0) * 0.25;
        src_bf[i] = weights_mod.f32ToBf16(v);
        dst_f16[i] = 0;
    }
    @as(*volatile u32, @ptrCast(@alignCast(flag_bo.hostSlice().?.ptr))).* = 0;
    capabilities.cpuStoreFence();

    var g = replay.XeReplayGraph.init(allocator);
    defer g.deinit(dev);
    try g.add(k.bf16_f16_cast, .{ (N + 255) / 256, 1, 1 }, q4_abi.Bf16F16CastArgs{
        .src_addr = src_bo.gpu_va,
        .dst_addr = dst_bo.gpu_va,
        .flag_addr = flag_bo.gpu_va,
        .count = N,
        .mode = 0,
    }, .end_of_batch);
    try g.compile(dev);
    try g.submitAndWait(dev, xe_dev.XeDevice.DEFAULT_WAIT_TIMEOUT_NS);
    capabilities.cpuLoadFence();

    if (@as(*const volatile u32, @ptrCast(@alignCast(flag_bo.hostSlice().?.ptr))).* != 0) return error.UnexpectedSaturation;
    for (0..N) |i| {
        const exp: u16 = @bitCast(@as(f16, @floatCast(weights_mod.bf16ToF32(src_bf[i]))));
        if (dst_f16[i] != exp) return error.ParityMismatch;
    }
}

pub fn cmdXeBanTest(allocator: std.mem.Allocator, gpu_sel: ?[]const u8) !void {
    std.debug.print("Intel Xe3 Fault / Ban / Recovery Torture Test\n", .{});
    const bad_va: u64 = 0x0000_000f_dead_0000;

    {
        var dev = try xe_dev.XeDevice.open(allocator, gpu_sel, 1024);
        defer dev.deinit();

        var mod = try replay.XeKernelModule.load(&dev, q4_abi.QWEN4_XE3_XEBIN);
        defer mod.deinit(&dev);
        const k = try q4_abi.Q4XeKernels.bind(&mod);

        var a_bo = try dev.allocBuffer(4096, .{ .writeback = true, .gpu_writable = false });
        defer dev.freeBuffer(&a_bo) catch {};

        var g = replay.XeReplayGraph.init(allocator);
        defer g.deinit(&dev);
        try g.add(k.bf16_f16_cast, .{ 1, 1, 1 }, q4_abi.Bf16F16CastArgs{
            .src_addr = a_bo.gpu_va,
            .dst_addr = bad_va, // Deliberately unmapped VA!
            .flag_addr = 0,
            .count = 256,
            .mode = 0,
        }, .end_of_batch);
        try g.compile(&dev);

        const res = g.submitAndWait(&dev, xe_dev.XeDevice.DEFAULT_WAIT_TIMEOUT_NS);
        // Submit 1 may detect ban in waitSyncobj immediately; if not, submit 2 must return ExecQueueBanned.
        if (res) |_| {
            const res2 = g.submitAndWait(&dev, xe_dev.XeDevice.DEFAULT_WAIT_TIMEOUT_NS);
            if (res2) |_| {
                std.debug.print("  [FAIL] Bad-VA dispatch did NOT trigger queue ban!\n", .{});
                return error.ExpectedQueueBan;
            } else |err2| {
                std.debug.print("  [PASS] Bad-VA caught on 2nd submit: err={s}, quarantined={}, banned={}, faults={d}, fault_addr=0x{x}\n", .{
                    @errorName(err2), dev.quarantined, dev.last_queue_banned, dev.last_fault_count, dev.last_fault.address,
                });
            }
        } else |err1| {
            std.debug.print("  [PASS] Bad-VA caught immediately: err={s}, quarantined={}, banned={}, faults={d}, fault_addr=0x{x}\n", .{
                @errorName(err1), dev.quarantined, dev.last_queue_banned, dev.last_fault_count, dev.last_fault.address,
            });
        }
        if (!dev.quarantined) return error.ExpectedQuarantine;
        // Cleanly close quarantined fd and verify fail-closed DeviceQuarantined teardown contract
        if (dev.deinitChecked()) |_| return error.ExpectedQuarantine else |err| {
            if (err != xe_dev.XeError.DeviceQuarantined) return err;
        }
    }

    // Recovery: open a brand-new XeDevice and confirm production q4_bf16_f16_cast passes cleanly!
    var dev2 = try xe_dev.XeDevice.open(allocator, gpu_sel, 1024);
    var cleaned2 = false;
    defer if (!cleaned2) dev2.deinit();

    var mod2 = try replay.XeKernelModule.load(&dev2, q4_abi.QWEN4_XE3_XEBIN);
    const k2 = try q4_abi.Q4XeKernels.bind(&mod2);
    try runCastRecoveryParity(&dev2, &k2, allocator);
    mod2.deinit(&dev2);
    try dev2.deinitChecked();
    cleaned2 = true;
    std.debug.print("  [PASS] Recovery: fresh XeDevice opened, passed q4_bf16_f16_cast parity, clean zero-leak teardown!\n", .{});
}
