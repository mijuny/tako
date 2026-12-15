//! NVIDIA Linux kernel device discovery via /dev/nvidiactl (zero user-space CUDA).

const std = @import("std");
const linux = std.os.linux;
const abi = @import("abi.zig");
const caps = @import("../capabilities.zig");

pub const DiscoveryError = error{
    OpenCtlFailed,
    IoctlFailed,
    VersionQueryFailed,
    NoNvidiaGpuFound,
    RequestedGpuNotFound,
    AmbiguousGpuSelector,
};

pub const DiscoveredGpu = struct {
    index: usize,
    gpu_id: u32,
    minor_number: u32,
    pci: caps.PciDbdf,
    vendor_id: u16,
    device_id: u16,
    fb_size_bytes: u64,
    reg_size_bytes: u64,
};

pub const DiscoveryResult = struct {
    driver_version_buf: [64]u8 = .{0} ** 64,
    driver_version_len: usize = 0,
    gpus: [abi.NV_MAX_DEVICES]DiscoveredGpu = undefined,
    gpu_count: usize = 0,

    pub fn driverVersion(self: *const DiscoveryResult) []const u8 {
        return self.driver_version_buf[0..self.driver_version_len];
    }

    pub fn gpuSlice(self: *const DiscoveryResult) []const DiscoveredGpu {
        return self.gpus[0..self.gpu_count];
    }

    pub fn selectGpu(self: *const DiscoveryResult, selector: ?[]const u8) DiscoveryError!DiscoveredGpu {
        if (self.gpu_count == 0) return DiscoveryError.NoNvidiaGpuFound;
        const sel = selector orelse return self.gpus[0];

        // Try decimal index first.
        if (std.fmt.parseInt(usize, sel, 10)) |idx| {
            if (idx < self.gpu_count) return self.gpus[idx];
            return DiscoveryError.RequestedGpuNotFound;
        } else |_| {}

        // Match PCI DBDF string (0000:02:00.0, 02:00.0, or 00000000:02:00.0).
        // Reject ambiguous matches if multiple GPUs match a short selector.
        var matched: ?DiscoveredGpu = null;
        for (self.gpus[0..self.gpu_count]) |g| {
            if (g.pci.matchesStr(sel)) {
                if (matched != null) return DiscoveryError.AmbiguousGpuSelector;
                matched = g;
            }
        }
        return matched orelse DiscoveryError.RequestedGpuNotFound;
    }
};

pub fn ioctlRaw(fd: i32, req: u32, arg: usize) !void {
    while (true) {
        const rc = linux.ioctl(fd, req, arg);
        switch (linux.errno(rc)) {
            .SUCCESS => return,
            .INTR => continue,
            else => |e| {
                std.debug.print("nv ioctl(fd={d}, req=0x{x}) failed: errno={s}\n", .{ fd, req, @tagName(e) });
                return DiscoveryError.IoctlFailed;
            },
        }
    }
}

pub fn openDeviceRw(path_z: [*:0]const u8) !i32 {
    const rc = linux.open(path_z, .{ .ACCMODE = .RDWR, .CLOEXEC = true }, 0);
    switch (linux.errno(rc)) {
        .SUCCESS => return @intCast(rc),
        else => |e| {
            std.debug.print("open({s}) failed: errno={s}\n", .{ std.mem.span(path_z), @tagName(e) });
            return DiscoveryError.OpenCtlFailed;
        },
    }
}

pub fn closeFd(fd: i32) void {
    if (fd >= 0) {
        _ = linux.close(fd);
    }
}

/// Query driver version string directly from /dev/nvidiactl without libcuda.
pub fn queryDriverVersion(ctl_fd: i32, out_buf: *[64]u8) !usize {
    var ver: abi.NvIoctlRmApiVersion = .{
        .cmd = abi.NV_RM_API_VERSION_CMD_QUERY,
    };
    try ioctlRaw(ctl_fd, abi.nvIowr(abi.NV_ESC_CHECK_VERSION_STR, abi.NvIoctlRmApiVersion), @intFromPtr(&ver));
    if (ver.reply != abi.NV_RM_API_VERSION_REPLY_RECOGNIZED) {
        return DiscoveryError.VersionQueryFailed;
    }
    const len = std.mem.indexOfScalar(u8, &ver.version_string, 0) orelse ver.version_string.len;
    @memcpy(out_buf[0..len], ver.version_string[0..len]);
    return len;
}

/// Enumerate all NVIDIA GPUs visible through /dev/nvidiactl without initializing any GPU.
pub fn discover() !DiscoveryResult {
    const ctl_fd = try openDeviceRw("/dev/nvidiactl");
    defer closeFd(ctl_fd);

    var res: DiscoveryResult = .{};
    res.driver_version_len = try queryDriverVersion(ctl_fd, &res.driver_version_buf);

    var cards: [abi.NV_MAX_DEVICES]abi.NvIoctlCardInfo = .{abi.NvIoctlCardInfo{}} ** abi.NV_MAX_DEVICES;
    try ioctlRaw(ctl_fd, abi.nvIowr(abi.NV_ESC_CARD_INFO, [abi.NV_MAX_DEVICES]abi.NvIoctlCardInfo), @intFromPtr(&cards));

    for (cards) |c| {
        if (c.valid == 0) continue;
        res.gpus[res.gpu_count] = .{
            .index = res.gpu_count,
            .gpu_id = c.gpu_id,
            .minor_number = c.minor_number,
            .pci = .{
                .domain = c.pci_info.domain,
                .bus = c.pci_info.bus,
                .device = c.pci_info.slot,
                .function = c.pci_info.function,
                .valid = true,
            },
            .vendor_id = c.pci_info.vendor_id,
            .device_id = c.pci_info.device_id,
            .fb_size_bytes = c.fb_size,
            .reg_size_bytes = c.reg_size,
        };
        res.gpu_count += 1;
    }
    return res;
}
