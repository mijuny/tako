//! Intel Xe3 (`xe` DRM) Pre-Baked Compute Replay Graph (`XeReplayGraph`) & Kernel Module.
//!
//! Mirrors `src/hal/apple/replay.zig` (`AgxReplayGraph`) so UMA model graph recorders
//! share the exact same dispatch/barrier/compile/submit surface across Apple AGX and Intel Xe3:
//!   - `XeKernelModule`: uploads an embedded `.xebin` bundle into the 4 GiB Instruction
//!     Base window (`0x2_0000_0000`), verifying 0-spill & 64-byte alignment.
//!   - `XeReplayGraph`: records dispatches + explicit `BarrierKind`s + immutable per-dispatch
//!     push-constant structs into a single pre-baked Xe3 batch buffer + push-constant BO,
//!     validates all offline batch invariants (`validateEncodedBatch` + `Wyhash` digest),
//!     and executes in ONE `DRM_IOCTL_XE_EXEC`.

const std = @import("std");
const xe_abi = @import("xe_abi.zig");
const xe_dev = @import("xe_device.zig");
const xe_cmd = @import("xe_cmd.zig");
const xebin = @import("xebin.zig");

pub const BarrierKind = xe_cmd.BarrierKind;

pub const XeKernelModule = struct {
    parsed: xebin.ParsedXebin,
    code_bo: xe_dev.XeBuffer = .{},
    base_ksp: u32 = 0,

    pub fn load(dev: *xe_dev.XeDevice, raw_xebin: []const u8) !XeKernelModule {
        const parsed = try xebin.ParsedXebin.parse(raw_xebin);
        if (parsed.header.ip_ver_major != dev.info.ip_ver_major) return xe_dev.XeError.UnsupportedGpu;

        // Allocate in the 4 GiB Instruction Base window with >= 4 KiB trailing prefetch padding
        // (Xe3 instruction prefetcher reads past the last kernel; without SCRATCH_PAGE it faults).
        const alloc_sz = xe_abi.alignUp(parsed.code.len + xe_abi.PAGE_SIZE, xe_abi.PAGE_SIZE);
        var code_bo = try dev.allocBuffer(alloc_sz, .{
            .writeback = true,
            .in_instr_window = true,
            .gpu_writable = false,
            .map_host = true,
            .vm_private = true,
        });
        errdefer dev.freeBuffer(&code_bo) catch {};

        const dst = code_bo.hostSlice().?;
        @memset(dst, 0);
        @memcpy(dst[0..parsed.code.len], parsed.code);

        const base_ksp = try code_bo.instrOffset();
        return .{
            .parsed = parsed,
            .code_bo = code_bo,
            .base_ksp = base_ksp,
        };
    }

    pub fn deinit(self: *XeKernelModule, dev: *xe_dev.XeDevice) void {
        dev.freeBuffer(&self.code_bo) catch {};
    }

    pub fn getKernel(self: *const XeKernelModule, name: []const u8) !ResolvedKernel {
        const entry = try self.parsed.find(name);
        return .{
            .entry = entry,
            .ksp = self.base_ksp + entry.code_off + entry.prog_offset,
        };
    }

    /// Bind every `ResolvedKernel` or `TypedKernel(Args)` field of `T` from `<prefix><field_name>`.
    pub fn bindPrefixed(self: *const XeKernelModule, comptime T: type, comptime prefix: []const u8) !T {
        var out: T = undefined;
        inline for (std.meta.fields(T)) |f| {
            const rk = try self.getKernel(prefix ++ f.name);
            if (comptime f.type == ResolvedKernel) {
                @field(out, f.name) = rk;
            } else {
                @field(out, f.name) = .{ .raw = rk };
            }
        }
        return out;
    }
};

pub const ResolvedKernel = struct {
    entry: xebin.XebinKernelEntry,
    ksp: u32,
};

/// Compile-time typed kernel handle pairing a `ResolvedKernel` with its exact GLSL `push_constant`
/// `extern struct` (mirrors `AgxReplayGraph`'s `TypedKernel`, preventing mismatched argument structs
/// from ever reaching the display GPU).
pub fn TypedKernel(comptime Args: type) type {
    return struct {
        raw: ResolvedKernel,
        pub const ArgsType = Args;
    };
}

pub const RecordedDispatch = struct {
    kernel: ResolvedKernel,
    grid: [3]u32,
    push_off: u32,
    push_len: u32,
    barrier_after: BarrierKind,
};

pub const XeReplayGraph = struct {
    allocator: std.mem.Allocator,
    dispatches: std.ArrayListUnmanaged(RecordedDispatch) = .empty,
    push_staging: std.ArrayListUnmanaged(u8) = .empty,

    batch_bo: xe_dev.XeBuffer = .{},
    push_bo: xe_dev.XeBuffer = .{},
    syncobj: u32 = 0,
    compiled_dwords: usize = 0,
    batch_digest: u64 = 0,
    compiled: bool = false,

    pub fn init(allocator: std.mem.Allocator) XeReplayGraph {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *XeReplayGraph, dev: *xe_dev.XeDevice) void {
        if (self.syncobj != 0) {
            dev.destroySyncobj(self.syncobj);
            self.syncobj = 0;
        }
        dev.freeBuffer(&self.batch_bo) catch {};
        dev.freeBuffer(&self.push_bo) catch {};
        self.dispatches.deinit(self.allocator);
        self.push_staging.deinit(self.allocator);
        self.compiled = false;
    }

    pub fn addDispatch(
        self: *XeReplayGraph,
        kernel: ResolvedKernel,
        grid: [3]u32,
        push_bytes: []const u8,
        barrier_after: BarrierKind,
    ) !void {
        if (self.compiled) return xe_dev.XeError.InvalidArg;
        // 64-byte align each push-constant block for clean L1/L3 cacheline fetches
        const aligned_off: u32 = @intCast((self.push_staging.items.len + 63) & ~@as(usize, 63));
        if (aligned_off > self.push_staging.items.len) {
            try self.push_staging.appendNTimes(self.allocator, 0, aligned_off - self.push_staging.items.len);
        }
        if (push_bytes.len > 0) {
            try self.push_staging.appendSlice(self.allocator, push_bytes);
        }
        try self.dispatches.append(self.allocator, .{
            .kernel = kernel,
            .grid = grid,
            .push_off = aligned_off,
            .push_len = @intCast(push_bytes.len),
            .barrier_after = barrier_after,
        });
    }

    /// Typed dispatch wrapper matching `AgxReplayGraph.add`:
    ///   - For `TypedKernel(Args)`: enforces `args` is strictly `Args` at compile time.
    ///   - For raw `ResolvedKernel`: accepts any `extern struct` and checks size >= `push_bytes`.
    pub fn add(
        self: *XeReplayGraph,
        kernel: anytype,
        grid: [3]u32,
        args: anytype,
        barrier_after: BarrierKind,
    ) !void {
        _ = try self.addTracked(kernel, grid, args, barrier_after);
    }

    /// Same as `add`, returning the byte offset of this dispatch's push constants inside `push_bo`
    /// so reusable pre-compiled graphs can patch scalar fields (e.g. `pos0`) when idle.
    pub fn addTracked(
        self: *XeReplayGraph,
        kernel: anytype,
        grid: [3]u32,
        args: anytype,
        barrier_after: BarrierKind,
    ) !u32 {
        const KT = @TypeOf(kernel);
        const AT = @TypeOf(args);
        if (KT != ResolvedKernel) {
            if (AT != KT.ArgsType) {
                @compileError("XeReplayGraph.add argument type mismatch: expected " ++ @typeName(KT.ArgsType) ++ ", got " ++ @typeName(AT));
            }
        }
        const rk: ResolvedKernel = if (KT == ResolvedKernel) kernel else kernel.raw;
        // Serialize field-by-field into a zeroed buffer so `extern struct` alignment
        // padding bytes are always deterministically 0 (never stack garbage!).
        var packed_buf: [@sizeOf(AT)]u8 = .{0} ** @sizeOf(AT);
        inline for (std.meta.fields(AT)) |f| {
            const off = @offsetOf(AT, f.name);
            const val = @field(args, f.name);
            @memcpy(packed_buf[off .. off + @sizeOf(f.type)], std.mem.asBytes(&val));
        }
        if (packed_buf.len < rk.entry.push_bytes) return xe_dev.XeError.InvalidArg;
        const push_off: u32 = @intCast((self.push_staging.items.len + 63) & ~@as(usize, 63));
        try self.addDispatch(rk, grid, &packed_buf, barrier_after);
        return push_off;
    }

    /// Patch a `u32` push-constant field inside an already-compiled, IDLE graph's `push_bo`.
    /// Validates compiled state, non-sentinel offset, and bounds in ALL build modes (including ReleaseFast).
    /// `push_bo` is bound with PAT 5 (`L3:UC, COH:1WAY`), so GPU always fetches fresh patched bytes
    /// after `capabilities.cpuStoreFence()` with zero stale GPU L3 cachelines.
    pub fn patchPushU32(self: *XeReplayGraph, byte_off: u32, val: u32) xe_dev.XeError!void {
        if (!self.compiled or byte_off == std.math.maxInt(u32)) return xe_dev.XeError.InvalidArg;
        const ps = self.push_bo.hostSlice() orelse return xe_dev.XeError.InvalidArg;
        const end = std.math.add(usize, byte_off, 4) catch return xe_dev.XeError.InvalidArg;
        if (end > ps.len) return xe_dev.XeError.InvalidArg;
        std.mem.writeInt(u32, ps[byte_off..][0..4], val, .little);
    }

    pub fn numDispatches(self: *const XeReplayGraph) usize {
        return self.dispatches.items.len;
    }

    pub fn compile(self: *XeReplayGraph, dev: *xe_dev.XeDevice) !void {
        if (self.compiled) return;
        if (self.dispatches.items.len == 0) return xe_dev.XeError.InvalidArg;

        // 1. Allocate push-constant BO with PAT 5 (`L3:UC, COH:1WAY`) so in-place `patchPushU32`
        //    updates on reused graphs are always visible to Xe3 without stale GPU L3 shadowing!
        const push_sz = @max(@as(u64, xe_abi.PAGE_SIZE), xe_abi.alignUp(self.push_staging.items.len, xe_abi.PAGE_SIZE));
        self.push_bo = try dev.allocBuffer(push_sz, .{
            .writeback = true,
            .gpu_l3_uncached = true,
            .in_instr_window = false,
            .gpu_writable = false,
            .map_host = true,
            .vm_private = true,
        });
        errdefer dev.freeBuffer(&self.push_bo) catch {};
        const pdst = self.push_bo.hostSlice().?;
        @memset(pdst, 0);
        if (self.push_staging.items.len > 0) {
            @memcpy(pdst[0..self.push_staging.items.len], self.push_staging.items);
        }

        // 2. Allocate batch BO: preamble (34 dw) + 46 dw/dispatch + finish (8 dw) + >= 4 KiB CS prefetch pad
        const max_dwords: usize = 64 + self.dispatches.items.len * 48;
        const batch_sz = xe_abi.alignUp(@as(u64, max_dwords) * 4 + xe_abi.PAGE_SIZE, xe_abi.PAGE_SIZE);
        self.batch_bo = try dev.allocBuffer(batch_sz, .{
            .writeback = true,
            .in_instr_window = false,
            .gpu_writable = false,
            .map_host = true,
            .vm_private = true,
        });
        errdefer dev.freeBuffer(&self.batch_bo) catch {};

        const bdst = self.batch_bo.hostSlice().?;
        @memset(bdst, 0);
        const dw_slice: []u32 = @alignCast(std.mem.bytesAsSlice(u32, bdst));

        // 3. Encode Xe3 command stream
        var builder = try xe_cmd.BatchBuilder.init(dw_slice, dev.info.ip_ver_major);
        const max_threads: u16 = @intCast(@min(@as(u32, 4096), @max(@as(u32, 64), dev.info.totalSimd16Eus() * 10)));
        try builder.emitComputePreamble(xe_abi.INSTR_WINDOW_BASE, max_threads);

        for (self.dispatches.items, 0..) |d, idx| {
            const is_last = (idx + 1 == self.dispatches.items.len);
            const barrier: BarrierKind = if (is_last) .end_of_batch else d.barrier_after;
            const pva: u64 = if (d.push_len > 0) self.push_bo.gpu_va + d.push_off else 0;
            try builder.emitComputeWalker(.{
                .kernel = d.kernel.entry,
                .kernel_start_pointer = d.kernel.ksp,
                .grid = d.grid,
                .push_va = pva,
                .barrier_after = barrier,
            });
        }
        try builder.finish();
        try xe_cmd.validateEncodedBatch(builder.slice());

        self.compiled_dwords = builder.len;
        self.batch_digest = builder.digest();
        self.syncobj = try dev.createSyncobj(false);
        self.compiled = true;
    }

    pub fn submitAsync(self: *XeReplayGraph, dev: *xe_dev.XeDevice) !void {
        if (!self.compiled) return xe_dev.XeError.InvalidArg;
        try dev.resetSyncobj(self.syncobj);
        try dev.submitBatchAsync(self.batch_bo.gpu_va, self.syncobj);
    }

    pub fn wait(self: *XeReplayGraph, dev: *xe_dev.XeDevice, timeout_ns: u64) !void {
        if (!self.compiled) return xe_dev.XeError.InvalidArg;
        try dev.waitSyncobj(self.syncobj, timeout_ns);
    }

    pub fn submitAndWait(self: *XeReplayGraph, dev: *xe_dev.XeDevice, timeout_ns: u64) !void {
        try self.submitAsync(dev);
        try self.wait(dev, timeout_ns);
    }
};

test "XeReplayGraph.patchPushU32 enforces compiled state, sentinel, and bounds in all build modes" {
    var g = XeReplayGraph.init(std.testing.allocator);
    defer g.dispatches.deinit(std.testing.allocator);
    // Uncompiled graph fails closed
    try std.testing.expectError(xe_dev.XeError.InvalidArg, g.patchPushU32(0, 42));

    var fake_push: [64]u8 align(4096) = .{0} ** 64;
    g.compiled = true;
    g.push_bo = .{ .host_ptr = &fake_push, .size = fake_push.len };
    // Sentinel and OOB fail closed
    try std.testing.expectError(xe_dev.XeError.InvalidArg, g.patchPushU32(std.math.maxInt(u32), 42));
    try std.testing.expectError(xe_dev.XeError.InvalidArg, g.patchPushU32(62, 42));
    // Valid patch writes exact little-endian u32
    try g.patchPushU32(16, 0x1234_5678);
    try std.testing.expectEqual(@as(u32, 0x1234_5678), std.mem.readInt(u32, fake_push[16..20], .little));
}
