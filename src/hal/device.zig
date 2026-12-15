//! Stable, uniquely-owned HAL Device facade.
//!
//! Lifetime rule: initialize `Device` in place (`initNvidiaInPlace`) at its final
//! stable memory location before passing `*Device` to weight stores, models,
//! or servers. Never copy a `Device` by value after initialization.

const std = @import("std");
pub const capabilities = @import("capabilities.zig");
pub const completion = @import("completion.zig");
pub const buffer = @import("buffer.zig");
pub const kernel = @import("kernel.zig");
pub const command = @import("command.zig");

pub const nv_abi = @import("nv/abi.zig");
pub const nv_discovery = @import("nv/discovery.zig");
pub const nv_rm = @import("nv/rm.zig");
pub const nv_uvm = @import("nv/uvm.zig");
pub const nv_memory = @import("nv/memory.zig");
pub const nv_channel = @import("nv/channel.zig");
pub const nv_copy = @import("nv/copy.zig");
pub const nv_cubin = @import("nv/cubin.zig");
pub const nv_qmd = @import("nv/qmd.zig");
pub const nv_compute = @import("nv/compute.zig");
pub const nv_replay = @import("nv/replay.zig");

var global_session_counter: std.atomic.Value(u64) = std.atomic.Value(u64).init(1);

pub const NvDeviceState = struct {
    rm: nv_rm.RmSession = .{},
    uvm: nv_uvm.UvmSession = .{},
    mem: nv_memory.NvMemoryManager = .{},
    copy: nv_copy.NvCopyEngine = .{},
    copy_ready: bool = false,
    compute: nv_compute.NvComputeEngine = .{},
    compute_ready: bool = false,
};

pub const Device = struct {
    initialized: bool = false,
    caps: capabilities.DeviceCaps = .{ .backend = .nv_bare },
    nv: NvDeviceState = .{},

    /// Initialize an NVIDIA bare-metal device directly in place.
    /// Touches ONLY the explicitly selected GPU (never initializes unrelated GPUs).
    pub fn initNvidiaInPlace(self: *Device, gpu_selector: ?[]const u8) !void {
        std.debug.assert(!self.initialized);
        self.* = .{};
        self.nv.mem.session_id = global_session_counter.fetchAdd(1, .monotonic);

        const disc = try nv_discovery.discover();
        const selected = try disc.selectGpu(gpu_selector);

        try self.nv.rm.init(selected);
        errdefer self.nv.rm.deinit();

        try self.nv.uvm.init(&self.nv.rm);
        errdefer self.nv.uvm.deinit();

        const budget = try self.nv.rm.queryVramBudget();
        self.caps = self.nv.rm.populateCaps(budget);
        self.initialized = true;
    }

    /// Initialize the dedicated hardware Copy Engine channel on demand.
    pub fn initCopyEngine(self: *Device, gp_entries: u32) !void {
        std.debug.assert(self.initialized);
        if (self.nv.copy_ready) return;
        try self.nv.copy.init(&self.nv.rm, &self.nv.uvm, &self.nv.mem, gp_entries);
        self.nv.copy_ready = true;
    }

    /// Initialize the dedicated bare-metal GR0 Compute Engine channel on demand (also brings up Copy Engine).
    pub fn initComputeEngine(self: *Device, gp_entries: u32) !void {
        std.debug.assert(self.initialized);
        try self.initCopyEngine(gp_entries);
        if (self.nv.compute_ready) return;
        try self.nv.compute.init(&self.nv.rm, &self.nv.uvm, &self.nv.mem, gp_entries);
        self.nv.compute_ready = true;
    }

    pub fn enablePerfBoost(self: *Device) bool {
        std.debug.assert(self.initialized);
        return self.nv.rm.enablePerfBoost();
    }

    pub fn isDeviceFaulted(self: *const Device) bool {
        if (!self.initialized) return false;
        if (self.nv.compute_ready and self.nv.compute.chan.isFaultedOrUncertain()) return true;
        if (self.nv.copy_ready and self.nv.copy.chan.isFaultedOrUncertain()) return true;
        return false;
    }

    pub fn drainAll(self: *Device, timeout_ns: u64) !void {
        if (!self.initialized) return;
        if (self.nv.compute_ready) {
            if (self.nv.compute.chan.faulted) return error.ChannelFaulted;
            try self.nv.compute.chan.drain(timeout_ns);
        }
        if (self.nv.copy_ready) {
            if (self.nv.copy.chan.faulted) return error.ChannelFaulted;
            try self.nv.copy.chan.drain(timeout_ns);
        }
    }

    pub fn deinitChecked(self: *Device) !void {
        if (!self.initialized) return;
        var had_err = false;
        // Drain ALL participating queues BEFORE destroying any channel/semaphore!
        if (self.nv.compute_ready and !self.nv.compute.chan.faulted) {
            self.nv.compute.chan.drain(2_000_000_000) catch {
                self.nv.compute.chan.faulted = true;
                had_err = true;
            };
        }
        if (self.nv.copy_ready and !self.nv.copy.chan.faulted) {
            self.nv.copy.chan.drain(2_000_000_000) catch {
                self.nv.copy.chan.faulted = true;
                had_err = true;
            };
        }
        if (self.nv.compute_ready) {
            self.nv.compute.deinitChecked(&self.nv.rm, &self.nv.uvm, &self.nv.mem) catch {
                had_err = true;
            };
            self.nv.compute_ready = false;
        }
        if (self.nv.copy_ready) {
            self.nv.copy.deinitChecked(&self.nv.rm, &self.nv.uvm, &self.nv.mem) catch {
                had_err = true;
            };
            self.nv.copy_ready = false;
        }
        if (self.nv.mem.active_allocations != 0) {
            std.debug.print("Device teardown warning: {d} active buffer allocations leaked\n", .{self.nv.mem.active_allocations});
            had_err = true;
        }
        self.nv.uvm.deinitChecked() catch {
            had_err = true;
        };
        self.nv.rm.deinitChecked() catch {
            had_err = true;
        };
        self.initialized = false;
        if (had_err) return error.DeviceTeardownFailed;
    }

    pub fn deinit(self: *Device) void {
        self.deinitChecked() catch {};
    }

    pub fn queryFreeVram(self: *const Device) !u64 {
        std.debug.assert(self.initialized);
        const budget = try self.nv.rm.queryVramBudget();
        return budget.heap_free_bytes;
    }

    pub fn allocBuffer(
        self: *Device,
        size: u64,
        mem_class: buffer.MemClass,
        va_domain: buffer.VaDomain,
        map_cpu: bool,
    ) !buffer.Buffer {
        std.debug.assert(self.initialized);
        return self.nv.mem.allocBuffer(&self.nv.rm, &self.nv.uvm, size, mem_class, va_domain, map_cpu);
    }

    pub fn freeBufferChecked(self: *Device, buf: *buffer.Buffer) !void {
        if (buf.size == 0 and buf.gpu_va == 0) return;
        std.debug.assert(self.initialized);
        // Never unmap or recycle VAs if any hardware queue is faulted or has uncertain retirement!
        if (self.isDeviceFaulted()) return error.DeviceFaulted;
        // Enforce execution completion before freeing any buffer still referenced by a queue!
        // Compute kernels access raw GPU VAs without per-buffer noteUse, so require compute idleness too!
        const comp_use = buf.last_use_per_queue[@intFromEnum(completion.QueueKind.compute)];
        if (self.nv.compute_ready) {
            try self.nv.compute.chan.refreshAndReclaim();
            if (comp_use > 0 and self.nv.compute.chan.completed_seq < comp_use) return error.BufferStillInUse;
            if (!self.nv.compute.chan.isIdle()) return error.BufferStillInUse;
        }
        const copy_use = buf.last_use_per_queue[@intFromEnum(completion.QueueKind.copy)];
        if (copy_use > 0 and self.nv.copy_ready) {
            try self.nv.copy.chan.refreshAndReclaim();
            if (self.nv.copy.chan.completed_seq < copy_use) return error.BufferStillInUse;
        }
        try self.nv.mem.freeBufferChecked(&self.nv.rm, &self.nv.uvm, buf);
    }

    pub fn freeBuffer(self: *Device, buf: *buffer.Buffer) void {
        if (!self.initialized) return;
        self.freeBufferChecked(buf) catch {};
    }

    pub fn copyAsync(
        self: *Device,
        dst: *buffer.Buffer,
        dst_off: u64,
        src: *buffer.Buffer,
        src_off: u64,
        size: u64,
    ) !completion.Completion {
        std.debug.assert(self.initialized and self.nv.copy_ready);
        return self.nv.copy.copyAsync(&self.nv.rm, dst, dst_off, src, src_off, size);
    }

    pub fn copySync(
        self: *Device,
        dst: *buffer.Buffer,
        dst_off: u64,
        src: *buffer.Buffer,
        src_off: u64,
        size: u64,
        timeout_ns: u64,
    ) !void {
        std.debug.assert(self.initialized and self.nv.copy_ready);
        try self.nv.copy.copySync(&self.nv.rm, dst, dst_off, src, src_off, size, timeout_ns);
    }

    pub fn loadKernel(self: *Device, cubin_bytes: []const u8, entry_name: []const u8) !nv_compute.LoadedKernel {
        std.debug.assert(self.initialized and self.nv.compute_ready and self.nv.copy_ready);
        return self.nv.compute.loadKernel(
            &self.nv.rm,
            &self.nv.uvm,
            &self.nv.mem,
            &self.nv.copy,
            self.caps.isa,
            cubin_bytes,
            entry_name,
        );
    }

    pub fn unloadKernelChecked(self: *Device, kern: *nv_compute.LoadedKernel) !void {
        std.debug.assert(self.initialized);
        try self.nv.compute.unloadKernel(&self.nv.rm, &self.nv.uvm, &self.nv.mem, kern);
    }

    pub fn unloadKernel(self: *Device, kern: *nv_compute.LoadedKernel) void {
        self.unloadKernelChecked(kern) catch {};
    }

    pub fn dispatchAsync(
        self: *Device,
        kern: *const nv_compute.LoadedKernel,
        grid: [3]u32,
        block: [3]u32,
        args_bytes: []const u8,
        dynamic_shared_bytes: u32,
    ) !completion.Completion {
        std.debug.assert(self.initialized and self.nv.compute_ready);
        return self.nv.compute.dispatchAsync(&self.nv.rm, kern, grid, block, args_bytes, dynamic_shared_bytes);
    }

    pub fn dispatchSync(
        self: *Device,
        kern: *const nv_compute.LoadedKernel,
        grid: [3]u32,
        block: [3]u32,
        args_bytes: []const u8,
        dynamic_shared_bytes: u32,
        timeout_ns: u64,
    ) !void {
        std.debug.assert(self.initialized and self.nv.compute_ready);
        try self.nv.compute.dispatchSync(&self.nv.rm, kern, grid, block, args_bytes, dynamic_shared_bytes, timeout_ns);
    }
};

test {
    _ = capabilities;
    _ = completion;
    _ = buffer;
    _ = kernel;
    _ = command;
    _ = nv_abi;
    _ = nv_discovery;
    _ = nv_rm;
    _ = nv_uvm;
    _ = nv_memory;
    _ = nv_channel;
    _ = nv_copy;
    _ = nv_cubin;
    _ = nv_qmd;
    _ = nv_compute;
    _ = nv_replay;
    _ = @import("../kernels/abi.zig");
}
