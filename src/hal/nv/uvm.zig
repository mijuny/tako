//! NVIDIA Linux kernel UVM interface (/dev/nvidia-uvm) for GPU VASpace,
//! channel registration, and external RM allocation mapping (zero user-space CUDA).

const std = @import("std");
const abi = @import("abi.zig");
const discovery = @import("discovery.zig");
const rm = @import("rm.zig");

pub const UvmError = error{
    UvmOpenFailed,
    UvmInitFailed,
    UvmRegisterGpuFailed,
    UvmRegisterVaSpaceFailed,
    UvmRegisterChannelFailed,
    UvmUnregisterChannelFailed,
    UvmCreateRangeFailed,
    UvmMapExternalFailed,
    UvmFreeFailed,
    UvmTeardownFailed,
};

pub const UvmSession = struct {
    uvm_fd: i32 = -1,
    uvm_mm_fd: i32 = -1,
    gpu_uuid: [16]u8 = .{0} ** 16,
    gpu_registered: bool = false,
    vaspace_registered: bool = false,
    numa_enabled: bool = false,
    numa_node_id: i32 = -1,

    pub fn init(self: *UvmSession, rm_sess: *const rm.RmSession) !void {
        self.* = .{ .gpu_uuid = rm_sess.uuid };
        errdefer self.deinit();

        self.uvm_fd = discovery.openDeviceRw("/dev/nvidia-uvm") catch return UvmError.UvmOpenFailed;

        // 1. UVM_INITIALIZE (must be first ioctl on the primary fd).
        var init_p: abi.UvmInitializeParams = .{ .flags = 0 };
        try discovery.ioctlRaw(self.uvm_fd, abi.UVM_INITIALIZE, @intFromPtr(&init_p));
        if (init_p.rm_status != abi.NV_OK) {
            std.debug.print("UVM_INITIALIZE failed: 0x{x} ({s})\n", .{ init_p.rm_status, abi.statusName(init_p.rm_status) });
            return UvmError.UvmInitFailed;
        }

        // 1b. Open secondary /dev/nvidia-uvm fd for UVM_MM_INITIALIZE (binds current process mm_struct).
        self.uvm_mm_fd = discovery.openDeviceRw("/dev/nvidia-uvm") catch return UvmError.UvmOpenFailed;
        var mm_p: abi.UvmMmInitializeParams = .{ .uvm_fd = self.uvm_fd };
        try discovery.ioctlRaw(self.uvm_mm_fd, abi.UVM_MM_INITIALIZE, @intFromPtr(&mm_p));
        if (mm_p.rm_status == abi.NV_WARN_NOTHING_TO_DO) {
            discovery.closeFd(self.uvm_mm_fd);
            self.uvm_mm_fd = -1;
        } else if (mm_p.rm_status != abi.NV_OK) {
            std.debug.print("UVM_MM_INITIALIZE failed: 0x{x} ({s})\n", .{ mm_p.rm_status, abi.statusName(mm_p.rm_status) });
            return UvmError.UvmInitFailed;
        }

        // 2. UVM_REGISTER_GPU.
        var reg_gpu: abi.UvmRegisterGpuParams = .{
            .gpu_uuid = rm_sess.uuid,
            .rm_ctrl_fd = rm_sess.ctl_fd,
            .h_client = rm_sess.h_client,
            .h_smc_part_ref = 0,
        };
        try discovery.ioctlRaw(self.uvm_fd, abi.UVM_REGISTER_GPU, @intFromPtr(&reg_gpu));
        if (reg_gpu.rm_status != abi.NV_OK) {
            std.debug.print("UVM_REGISTER_GPU failed: 0x{x} ({s})\n", .{ reg_gpu.rm_status, abi.statusName(reg_gpu.rm_status) });
            return UvmError.UvmRegisterGpuFailed;
        }
        self.gpu_registered = true;
        self.numa_enabled = reg_gpu.numa_enabled != 0;
        self.numa_node_id = reg_gpu.numa_node_id;

        // 3. UVM_REGISTER_GPU_VASPACE.
        var reg_va: abi.UvmRegisterGpuVaspaceParams = .{
            .gpu_uuid = rm_sess.uuid,
            .rm_ctrl_fd = rm_sess.ctl_fd,
            .h_client = rm_sess.h_client,
            .h_va_space = rm_sess.h_vaspace,
        };
        try discovery.ioctlRaw(self.uvm_fd, abi.UVM_REGISTER_GPU_VASPACE, @intFromPtr(&reg_va));
        if (reg_va.rm_status != abi.NV_OK) {
            std.debug.print("UVM_REGISTER_GPU_VASPACE failed: 0x{x} ({s})\n", .{ reg_va.rm_status, abi.statusName(reg_va.rm_status) });
            return UvmError.UvmRegisterVaSpaceFailed;
        }
        self.vaspace_registered = true;
    }

    pub fn deinitChecked(self: *UvmSession) !void {
        var had_err = false;
        if (self.vaspace_registered and self.uvm_fd >= 0) {
            var p: abi.UvmUnregisterGpuVaspaceParams = .{ .gpu_uuid = self.gpu_uuid };
            if (discovery.ioctlRaw(self.uvm_fd, abi.UVM_UNREGISTER_GPU_VASPACE, @intFromPtr(&p))) |_| {
                if (p.rm_status != abi.NV_OK) {
                    std.debug.print("UVM_UNREGISTER_GPU_VASPACE failed: 0x{x} ({s})\n", .{ p.rm_status, abi.statusName(p.rm_status) });
                    had_err = true;
                }
            } else |_| {
                had_err = true;
            }
            self.vaspace_registered = false;
        }
        if (self.gpu_registered and self.uvm_fd >= 0) {
            var p: abi.UvmUnregisterGpuParams = .{ .gpu_uuid = self.gpu_uuid };
            if (discovery.ioctlRaw(self.uvm_fd, abi.UVM_UNREGISTER_GPU, @intFromPtr(&p))) |_| {
                if (p.rm_status != abi.NV_OK) {
                    std.debug.print("UVM_UNREGISTER_GPU failed: 0x{x} ({s})\n", .{ p.rm_status, abi.statusName(p.rm_status) });
                    had_err = true;
                }
            } else |_| {
                had_err = true;
            }
            self.gpu_registered = false;
        }
        discovery.closeFd(self.uvm_mm_fd);
        self.uvm_mm_fd = -1;
        discovery.closeFd(self.uvm_fd);
        self.uvm_fd = -1;
        if (had_err) return UvmError.UvmTeardownFailed;
    }

    pub fn deinit(self: *UvmSession) void {
        self.deinitChecked() catch {};
    }

    pub fn registerChannel(
        self: *const UvmSession,
        rm_sess: *const rm.RmSession,
        h_channel: u32,
        resource_va_base: u64,
        resource_va_len: u64,
    ) !void {
        return self.registerChannelOpt(rm_sess, h_channel, resource_va_base, resource_va_len, false);
    }

    pub fn registerChannelQuiet(
        self: *const UvmSession,
        rm_sess: *const rm.RmSession,
        h_channel: u32,
        resource_va_base: u64,
        resource_va_len: u64,
    ) !void {
        return self.registerChannelOpt(rm_sess, h_channel, resource_va_base, resource_va_len, true);
    }

    fn registerChannelOpt(
        self: *const UvmSession,
        rm_sess: *const rm.RmSession,
        h_channel: u32,
        resource_va_base: u64,
        resource_va_len: u64,
        quiet: bool,
    ) !void {
        var p: abi.UvmRegisterChannelParams = .{
            .gpu_uuid = self.gpu_uuid,
            .rm_ctrl_fd = rm_sess.ctl_fd,
            .h_client = rm_sess.h_client,
            .h_channel = h_channel,
            .base = resource_va_base,
            .length = resource_va_len,
        };
        try discovery.ioctlRaw(self.uvm_fd, abi.UVM_REGISTER_CHANNEL, @intFromPtr(&p));
        if (p.rm_status != abi.NV_OK) {
            if (!quiet) {
                std.debug.print("UVM_REGISTER_CHANNEL(h=0x{x}, va=0x{x}, len=0x{x}) failed: 0x{x} ({s})\n", .{
                    h_channel, resource_va_base, resource_va_len, p.rm_status, abi.statusName(p.rm_status),
                });
            }
            return UvmError.UvmRegisterChannelFailed;
        }
    }

    /// Note: caller MUST drain the channel before calling unregisterChannel because
    /// UVM_UNREGISTER_CHANNEL resets the channel in kernel space.
    pub fn unregisterChannel(self: *const UvmSession, rm_sess: *const rm.RmSession, h_channel: u32) !void {
        var p: abi.UvmUnregisterChannelParams = .{
            .h_client = rm_sess.h_client,
            .h_channel = h_channel,
        };
        try discovery.ioctlRaw(self.uvm_fd, abi.UVM_UNREGISTER_CHANNEL, @intFromPtr(&p));
        if (p.rm_status != abi.NV_OK) {
            std.debug.print("UVM_UNREGISTER_CHANNEL(h=0x{x}) failed: 0x{x} ({s})\n", .{
                h_channel, p.rm_status, abi.statusName(p.rm_status),
            });
            return UvmError.UvmUnregisterChannelFailed;
        }
    }

    pub fn mapExternal(
        self: *const UvmSession,
        rm_sess: *const rm.RmSession,
        va_base: u64,
        length: u64,
        h_memory: u32,
        caching: u32,
    ) !void {
        var range_p: abi.UvmCreateExternalRangeParams = .{
            .base = va_base,
            .length = length,
        };
        try discovery.ioctlRaw(self.uvm_fd, abi.UVM_CREATE_EXTERNAL_RANGE, @intFromPtr(&range_p));
        if (range_p.rm_status != abi.NV_OK) {
            std.debug.print("UVM_CREATE_EXTERNAL_RANGE(va=0x{x}, len={d}) failed: 0x{x} ({s})\n", .{
                va_base, length, range_p.rm_status, abi.statusName(range_p.rm_status),
            });
            return UvmError.UvmCreateRangeFailed;
        }
        errdefer self.freeRangeQuiet(va_base);

        var map_p: abi.UvmMapExternalAllocationParams = .{
            .base = va_base,
            .length = length,
            .offset = 0,
            .gpu_attributes_count = 1,
            .rm_ctrl_fd = rm_sess.ctl_fd,
            .h_client = rm_sess.h_client,
            .h_memory = h_memory,
        };
        map_p.per_gpu_attributes[0] = .{
            .gpu_uuid = self.gpu_uuid,
            .gpu_mapping_type = abi.UvmGpuMappingTypeReadWriteAtomic,
            .gpu_caching_type = caching,
            .gpu_format_type = abi.UvmGpuFormatTypeDefault,
            .gpu_element_bits = abi.UvmGpuFormatElementBitsDefault,
            .gpu_compression_type = abi.UvmGpuCompressionTypeDefault,
        };

        try discovery.ioctlRaw(self.uvm_fd, abi.UVM_MAP_EXTERNAL_ALLOCATION, @intFromPtr(&map_p));
        if (map_p.rm_status != abi.NV_OK) {
            std.debug.print("UVM_MAP_EXTERNAL_ALLOCATION(va=0x{x}, h_mem=0x{x}) failed: 0x{x} ({s})\n", .{
                va_base, h_memory, map_p.rm_status, abi.statusName(map_p.rm_status),
            });
            return UvmError.UvmMapExternalFailed;
        }
    }

    pub fn freeRange(self: *const UvmSession, va_base: u64) !void {
        var free_p: abi.UvmFreeParams = .{ .base = va_base };
        try discovery.ioctlRaw(self.uvm_fd, abi.UVM_FREE, @intFromPtr(&free_p));
        if (free_p.rm_status != abi.NV_OK) {
            std.debug.print("UVM_FREE(va=0x{x}) failed: 0x{x} ({s})\n", .{
                va_base, free_p.rm_status, abi.statusName(free_p.rm_status),
            });
            return UvmError.UvmFreeFailed;
        }
    }

    pub fn freeRangeQuiet(self: *const UvmSession, va_base: u64) void {
        if (self.uvm_fd < 0 or va_base == 0) return;
        var free_p: abi.UvmFreeParams = .{ .base = va_base };
        discovery.ioctlRaw(self.uvm_fd, abi.UVM_FREE, @intFromPtr(&free_p)) catch {};
    }
};
